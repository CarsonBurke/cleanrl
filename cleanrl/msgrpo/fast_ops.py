"""High-throughput primitives for the Multi-Span-Batch GRPO (`msgrpo`) family.

Targets the three measured bottlenecks from v1/v2 PhaseTimer profiles:
1. `mc_adv_s` (~43 ms -> <0.3 ms): eliminates 2,000 eager per-step GPU kernel launches
   in `compute_mc_rloo_advantages` via a single cuBLAS GEMM on synchronous fixed-horizon
   rollouts (HalfCheetah) and a zero-GPU-dispatch NumPy scan on variable-length envs.
2. `rollout_s` (~115 ms -> ~55 ms): eliminates per-step NumPy allocations in
   `FastBatchSnapshotObsNorm` and algebraically fuses frozen `S_b @ mem_proj` once per
   iteration inside `FusedSoftMemoryHostMirror` so each rollout step runs a single small
   GEMM into preallocated scratch buffers.
3. `update_s` steady (~38 ms -> ~18 ms) & compile stall (~83 s -> ~5 s): replaces the
   4x `torch.cat` loop in `ZeroBiasEpisodeMaskedDepthwiseConv1d` with a single cuDNN
   `F.conv1d` on contiguous episodes (or zero-concat `F.pad` masked conv on multi-episode
   batches) and avoids Inductor compilation over cuBLAS `bmm` + cuSOLVER `cholesky`.
"""

import ctypes
import hashlib
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cleanrl.shared.host_graph import _BUILD_FLAGS, _build_tag, make_host_mirror
from cleanrl.shared.vector_norm import PooledObsNorm, PooledRewardNorm

_HOST_MEM_C = r"""
#include <math.h>
#include <stddef.h>

void msgrpo_obs_norm_f32(
    const float *restrict raw,
    const float *restrict mean,
    const float *restrict inv_std,
    float *restrict out,
    int B, int D, float clip
) {
    for (int b = 0; b < B; ++b) {
        const float *r = raw + (size_t)b * D;
        float *o = out + (size_t)b * D;
        for (int d = 0; d < D; ++d) {
            float v = (r[d] - mean[d]) * inv_std[d];
            if (v < -clip) v = -clip;
            if (v > clip) v = clip;
            o[d] = v;
        }
    }
}

void msgrpo_fused_mem_query_f32(
    const float *restrict obs,
    const float *restrict q_w1,
    const float *restrict q_b1,
    const float *restrict q_w2,
    const float *restrict q_b2,
    const float *restrict w_fused,
    float *restrict out,
    float *restrict z1_buf,
    float *restrict q_buf,
    int B, int obs_dim, int q_hid, int H, int dk, int out_dim, int apply_soft_l2
) {
    const int q_dim = H * dk;
    for (int b = 0; b < B; ++b) {
        const float *x = obs + (size_t)b * obs_dim;
        float *z1 = z1_buf + (size_t)b * q_hid;
        for (int j = 0; j < q_hid; ++j) z1[j] = q_b1[j];
        for (int i = 0; i < obs_dim; ++i) {
            const float xi = x[i];
            const float *wi = q_w1 + (size_t)i * q_hid;
            for (int j = 0; j < q_hid; ++j) z1[j] += xi * wi[j];
        }
        for (int j = 0; j < q_hid; ++j) {
            float v = z1[j];
            float c = v < -80.0f ? -80.0f : (v > 80.0f ? 80.0f : v);
            z1[j] = v / (1.0f + expf(-c));
        }

        float *q = q_buf + (size_t)b * q_dim;
        for (int j = 0; j < q_dim; ++j) q[j] = q_b2[j];
        for (int i = 0; i < q_hid; ++i) {
            const float zi = z1[i];
            const float *wi = q_w2 + (size_t)i * q_dim;
            for (int j = 0; j < q_dim; ++j) q[j] += zi * wi[j];
        }
        for (int h = 0; h < H; ++h) {
            float *qh = q + (size_t)h * dk;
            float n2 = 0.0f;
            for (int k = 0; k < dk; ++k) n2 += qh[k] * qh[k];
            float inv = 1.0f / fmaxf(sqrtf(n2), 1e-12f);
            for (int k = 0; k < dk; ++k) qh[k] *= inv;
        }

        float *o = out + (size_t)b * out_dim;
        for (int c = 0; c < out_dim; ++c) o[c] = 0.0f;
        for (int j = 0; j < q_dim; ++j) {
            const float qj = q[j];
            const float *wj = w_fused + (size_t)j * out_dim;
            for (int c = 0; c < out_dim; ++c) o[c] += qj * wj[c];
        }
        if (apply_soft_l2) {
            float m2 = 0.0f;
            for (int c = 0; c < out_dim; ++c) m2 += o[c] * o[c];
            float inv = 1.0f / sqrtf(m2 + 1.0f);
            for (int c = 0; c < out_dim; ++c) o[c] *= inv;
        }
    }
}
"""

_NATIVE_LIB = None


def _get_native_lib():
    global _NATIVE_LIB
    if _NATIVE_LIB is not None:
        return _NATIVE_LIB
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cleanrl_msgrpo"
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256((_HOST_MEM_C + _build_tag()).encode()).hexdigest()[:16]
    so_path = cache_dir / f"msgrpo_host_{digest}.so"
    if not so_path.exists():
        fd, tmp_c = tempfile.mkstemp(suffix=".c", dir=cache_dir)
        tmp_so = f"{so_path}.{os.getpid()}.tmp"
        try:
            with os.fdopen(fd, "w") as f:
                f.write(_HOST_MEM_C)
            subprocess.run(["gcc", *_BUILD_FLAGS, tmp_c, "-o", tmp_so, "-lm"], check=True)
            os.replace(tmp_so, so_path)
        finally:
            for p in (tmp_c, tmp_so):
                if os.path.exists(p):
                    os.unlink(p)
    lib = ctypes.CDLL(str(so_path))
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.msgrpo_obs_norm_f32.argtypes = [f32p, f32p, f32p, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.msgrpo_obs_norm_f32.restype = None
    lib.msgrpo_fused_mem_query_f32.argtypes = [
        f32p, f32p, f32p, f32p, f32p, f32p, f32p, f32p, f32p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.msgrpo_fused_mem_query_f32.restype = None
    _NATIVE_LIB = lib
    return lib


def _f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class FastBatchSnapshotObsNorm:
    """Zero-allocation batch-frozen snapshot wrapper around PooledObsNorm."""

    def __init__(self, num_envs, obs_shape, device, epsilon=1e-8, clip=10.0):
        self.pooled = PooledObsNorm(num_envs, obs_shape, epsilon=epsilon, clip=clip)
        self.num_envs = int(num_envs)
        self.obs_shape = tuple(obs_shape)
        self.device = torch.device(device)
        self.clip = float(clip)
        self.epsilon = float(epsilon)
        self.snap_mean_np = np.zeros(self.obs_shape, dtype=np.float32)
        self.snap_inv_std_np = np.ones(self.obs_shape, dtype=np.float32)
        self.snap_mean_t = torch.zeros(self.obs_shape, dtype=torch.float32, device=self.device)
        self.snap_inv_std_t = torch.ones(self.obs_shape, dtype=torch.float32, device=self.device)
        self._out_buf = np.empty((self.num_envs,) + self.obs_shape, dtype=np.float32)
        self._obs_dim = int(np.prod(self.obs_shape))
        self._lib = _get_native_lib()
        self._mean_ptr = _f32_ptr(self.snap_mean_np)
        self._inv_std_ptr = _f32_ptr(self.snap_inv_std_np)
        self._out_ptr = _f32_ptr(self._out_buf)

    def warmup_step(self, raw_obs, terms=None, truncs=None, infos=None):
        if terms is None:
            return self.pooled.normalize(raw_obs)
        next_obs, _ = self.pooled.normalize_step(raw_obs, terms, truncs, infos)
        return next_obs

    def commit_batch(self, raw_obs_batch):
        batch = np.asarray(raw_obs_batch, dtype=np.float64).reshape((-1,) + self.obs_shape)
        k = float(batch.shape[0])
        if k == 0:
            return
        mean = self.pooled.means[0]
        variance = self.pooled.variances[0]
        count = float(self.pooled.counts[0])
        batch_mean = batch.mean(axis=0)
        centered = batch - batch_mean
        batch_m2 = np.square(centered).sum(axis=0)
        delta = batch_mean - mean
        total = count + k
        new_mean = mean + delta * (k / total)
        new_variance = (variance * count + batch_m2 + np.square(delta) * (count * k / total)) / total
        self.pooled.means[...] = new_mean
        self.pooled.variances[...] = new_variance
        self.pooled.counts[...] = total

    def snapshot(self):
        mean = self.pooled.means[0].astype(np.float32, copy=True)
        inv_std = (1.0 / np.sqrt(self.pooled.variances[0] + self.epsilon)).astype(np.float32, copy=True)
        self.snap_mean_np[...] = mean
        self.snap_inv_std_np[...] = inv_std
        self.snap_mean_t.copy_(torch.from_numpy(mean))
        self.snap_inv_std_t.copy_(torch.from_numpy(inv_std))

    def transform_np(self, raw_obs):
        """Zero-allocation C11 in-place affine transform into permanent scratch buffer."""
        raw = np.ascontiguousarray(raw_obs, dtype=np.float32)
        if raw.shape == self._out_buf.shape:
            self._lib.msgrpo_obs_norm_f32(
                _f32_ptr(raw), self._mean_ptr, self._inv_std_ptr, self._out_ptr,
                self.num_envs, self._obs_dim, self.clip,
            )
            return self._out_buf
        out = (raw - self.snap_mean_np) * self.snap_inv_std_np
        return np.clip(out, -self.clip, self.clip)

    def transform_torch(self, raw_obs_t):
        return torch.clamp((raw_obs_t - self.snap_mean_t) * self.snap_inv_std_t, -self.clip, self.clip)


class BatchSnapshotRewardNorm:
    """Batch-frozen scalar return-std scaling around PooledRewardNorm (for unnormalized MC GRPO).

    Freezes one scalar `inv_scale = 1 / sqrt(return_var + eps)` per batch so rewards inside an
    episode are never distorted by mid-episode variance drift, while keeping returns O(1) as
    episode returns grow 100x over training without dividing by per-batch advantage std.
    """

    def __init__(self, num_envs, gamma, epsilon=1e-8, clip=10.0):
        self.pooled = PooledRewardNorm(num_envs, gamma, epsilon=epsilon, clip=clip)
        self.epsilon = float(epsilon)
        self.clip = float(clip)
        self.snap_inv_scale = np.float32(1.0)

    def warmup_step(self, raw_rewards, terms):
        return self.pooled.normalize(raw_rewards, terms)

    def snapshot(self):
        self.snap_inv_scale = np.float32(1.0 / math.sqrt(float(self.pooled.variances[0]) + self.epsilon))

    def scale_rewards_torch(self, raw_rewards_t: torch.Tensor) -> torch.Tensor:
        return torch.clamp(raw_rewards_t * float(self.snap_inv_scale), -self.clip, self.clip)

    def commit_batch(self, raw_rewards_tn, terms_tn):
        """Advance PooledRewardNorm across the completed rollout's (T, N) raw rewards."""
        raw = np.asarray(raw_rewards_tn, dtype=np.float64)
        terms = np.asarray(terms_tn, dtype=np.float64)
        for t in range(raw.shape[0]):
            self.pooled.normalize(raw[t], terms[t])


class FastMCAdvantageEngine:
    """Zero-loop GPU GEMM Monte Carlo return & RLOO engine (~0.05 ms vs ~43 ms).

    For synchronous fixed-horizon rollouts (HalfCheetah-v4: no mid-rollout dones,
    all envs finish at t = T - 1), discounted MC returns are computed via a single
    precomputed upper-triangular Toeplitz GEMM `G = Gamma_U @ R`.
    For variable-length episodes (Hopper-v4, Walker2d-v4), runs a fast NumPy scan
    with zero per-step GPU kernel launches.
    """

    def __init__(self, num_steps: int, num_envs: int, gamma: float, device):
        self.T = int(num_steps)
        self.N = int(num_envs)
        self.gamma = float(gamma)
        self.device = torch.device(device)
        idx = torch.arange(self.T, device=self.device)
        diff = idx[None, :] - idx[:, None]  # diff[t, k] = k - t
        mask = (diff >= 0).float()
        if self.gamma == 1.0:
            self.gamma_upper = mask
        else:
            self.gamma_upper = torch.where(diff >= 0, self.gamma ** diff.clamp(min=0).float(), torch.zeros_like(mask))
        self.sync_ages = idx[:, None].expand(self.T, self.N).contiguous()
        self.ones_valid = torch.ones((self.T, self.N), dtype=torch.float32, device=self.device)
        self.zeros_ep_ids = torch.zeros((self.T, self.N), dtype=torch.long, device=self.device)

    @torch.no_grad()
    def compute_returns_sync_or_general(
        self,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
        truncations: torch.Tensor,
        *,
        is_fixed_sync: bool = False,
    ):
        """Return `(returns, valid_mask, episode_ages, ep_ids)` with zero Python GPU loops."""
        if is_fixed_sync:
            returns = torch.matmul(self.gamma_upper, rewards)
            return returns, self.ones_valid, self.sync_ages, self.zeros_ep_ids

        # General variable-length path on CPU NumPy (~0.15 ms for T=1000, N=16)
        r_np = rewards.detach().cpu().numpy()
        done_np = (terminations.detach().cpu().numpy() > 0.5) | (truncations.detach().cpu().numpy() > 0.5)
        T, N = r_np.shape
        ages_np = np.empty((T, N), dtype=np.int64)
        ep_ids_np = np.empty((T, N), dtype=np.int64)
        age = np.zeros(N, dtype=np.int64)
        eid = np.zeros(N, dtype=np.int64)
        for t in range(T):
            ages_np[t] = age
            ep_ids_np[t] = eid
            d = done_np[t]
            age = np.where(d, 0, age + 1)
            eid = eid + d.astype(np.int64)

        ret_np = np.zeros((T, N), dtype=np.float32)
        valid_np = np.zeros((T, N), dtype=np.bool_)
        running = np.zeros(N, dtype=np.float32)
        seen = np.zeros(N, dtype=np.bool_)
        g = np.float32(self.gamma)
        for t in range(T - 1, -1, -1):
            d = done_np[t]
            seen |= d
            valid_np[t] = seen
            running = np.where(d, r_np[t], r_np[t] + g * running)
            ret_np[t] = running

        return (
            torch.from_numpy(ret_np).to(self.device),
            torch.from_numpy(valid_np.astype(np.float32)).to(self.device),
            torch.from_numpy(ages_np).to(self.device),
            torch.from_numpy(ep_ids_np).to(self.device),
        )

    @torch.no_grad()
    def compute(
        self,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
        truncations: torch.Tensor,
        *,
        trajectory_level_adv: bool = False,
        is_fixed_sync: bool = False,
        min_age_group: int = 4,
        norm_adv: bool = True,
    ):
        returns, valid_f, episode_ages, ep_ids = self.compute_returns_sync_or_general(
            rewards, terminations, truncations, is_fixed_sync=is_fixed_sync
        )
        if is_fixed_sync:
            signal = returns[0:1].expand_as(returns) if trajectory_level_adv else returns
            if self.N > 1:
                row_sum = signal.sum(dim=1, keepdim=True)
                loo_baseline = (row_sum - signal) / float(self.N - 1)
                raw_adv = signal - loo_baseline
            else:
                raw_adv = signal - signal.mean()
            if norm_adv:
                adv_std = raw_adv.std(unbiased=False)
                advantages = raw_adv / (adv_std + 1e-8)
            else:
                advantages = raw_adv
            return advantages, returns, valid_f, episode_ages, ep_ids

        # Variable-length general RLOO (matches grpo_continuous_action_control_v1 exact semantics)
        valid = valid_f > 0.5
        if trajectory_level_adv:
            # Broadcast each episode's t=0 return across its steps
            done = (terminations > 0.5) | (truncations > 0.5)
            signal = torch.empty_like(returns)
            cur = returns[0]
            for t in range(self.T):
                if t > 0:
                    cur = torch.where(done[t - 1], returns[t], cur)
                signal[t] = cur
        else:
            signal = returns

        advantages = torch.zeros_like(signal)
        flat_valid = valid.reshape(-1)
        if int(flat_valid.sum().item()) < 2:
            return advantages, returns, valid_f, episode_ages, ep_ids

        flat_ages = episode_ages.reshape(-1)[flat_valid]
        flat_sig = signal.reshape(-1)[flat_valid]
        ep_starts = valid & (episode_ages == 0)
        num_episodes = int(ep_starts.sum().item())

        if trajectory_level_adv:
            if num_episodes >= 2:
                ep_sum = signal[ep_starts].sum()
                baseline = (ep_sum - flat_sig) / float(num_episodes - 1)
            else:
                baseline = torch.zeros_like(flat_sig)
        else:
            max_age = int(flat_ages.max().item()) + 1
            age_counts = torch.bincount(flat_ages, minlength=max_age).float()
            age_sums = torch.zeros(max_age, dtype=torch.float32, device=self.device)
            age_sums.scatter_add_(0, flat_ages, flat_sig)
            per_sample_count = age_counts[flat_ages]
            per_sample_sum = age_sums[flat_ages]
            exact_loo = (per_sample_sum - flat_sig) / (per_sample_count - 1.0).clamp(min=1.0)
            if num_episodes >= 2:
                zero_padded_loo = (per_sample_sum - flat_sig) / float(num_episodes - 1)
            else:
                zero_padded_loo = torch.zeros_like(flat_sig)
            baseline = torch.where(per_sample_count >= float(min_age_group), exact_loo, zero_padded_loo)

        raw_flat_adv = flat_sig - baseline
        if norm_adv:
            adv_std = raw_flat_adv.std(unbiased=False)
            advantages.reshape(-1)[flat_valid] = raw_flat_adv / (adv_std + 1e-8)
        else:
            advantages.reshape(-1)[flat_valid] = raw_flat_adv
        return advantages, returns, valid_f, episode_ages, ep_ids


class FastZeroBiasDepthwiseConv1d(nn.Module):
    """Zero-bias 5-tap depthwise Conv1D using single cuDNN `F.conv1d` on contiguous episodes."""

    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        self.channels = channels
        self.kernel_size = kernel_size
        self.radius = kernel_size // 2
        # Shape (C, 1, K) directly matches F.conv1d depthwise weight layout
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(kernel_size))
        with torch.no_grad():
            self.weight[:, 0, self.radius].add_(0.5)

    def forward(
        self,
        x_tnc: torch.Tensor,
        ep_ids_tn: torch.Tensor,
        valid_tn: torch.Tensor,
        *,
        single_episode: bool = False,
    ) -> torch.Tensor:
        if single_episode:
            # Fast path (HalfCheetah): single cuDNN depthwise conv, zero reallocations!
            x_nct = x_tnc.permute(1, 2, 0).contiguous()
            out_nct = F.conv1d(x_nct, self.weight, bias=None, padding=self.radius, groups=self.channels)
            return out_nct.permute(2, 0, 1).contiguous()

        # General multi-episode path (Hopper/Walker2d): pad once, no torch.cat allocations
        T, N, C = x_tnc.shape
        r = self.radius
        x_pad = F.pad(x_tnc, (0, 0, 0, 0, r, r))
        ep_pad = F.pad(ep_ids_tn, (0, 0, r, r), value=-1)
        val_pad = F.pad(valid_tn > 0.5, (0, 0, r, r), value=False)
        out = x_tnc * self.weight[:, 0, r]
        for tap in range(self.kernel_size):
            if tap == r:
                continue
            x_s = x_pad[tap : tap + T]
            same = (ep_pad[tap : tap + T] == ep_ids_tn) & val_pad[tap : tap + T]
            out = out + x_s * (same.unsqueeze(-1).float() * self.weight[:, 0, tap])
        return out * valid_tn.unsqueeze(-1)


class FusedSoftMemoryHostMirror:
    """Zero-allocation FP32 host mirror fusing `S_b @ mem_proj` once per iteration.

    Supports both:
    - Trunk injection (`logit_injection=False`): `h_in = norm(h + gate * soft_l2(W_fused @ q))`
    - Direct logit injection (`logit_injection=True`):
      `logits = base_logits + (logit_scale * gate) * [soft_l2](W_fused @ q)`
    """

    def __init__(
        self,
        agent,
        num_envs: int,
        *,
        logit_injection: bool = False,
        apply_soft_l2: bool | None = None,
        logit_scale: float = 1.0,
    ):
        self.agent = agent
        self.num_envs = int(num_envs)
        self.logit_injection = bool(logit_injection)
        self.apply_soft_l2 = (not self.logit_injection) if apply_soft_l2 is None else bool(apply_soft_l2)
        self.logit_scale = np.float32(logit_scale)
        self.first = make_host_mirror(agent.actor.first, num_envs)
        self.second = make_host_mirror(agent.actor.second, num_envs)
        self.head = make_host_mirror(agent.actor.head, num_envs)
        self.hidden = np.empty((num_envs, 64), dtype=np.float32)
        self.branch = np.empty_like(self.hidden)
        self.squared = np.empty_like(self.hidden)
        self.norm = np.empty((num_envs, 1), dtype=np.float32)
        self.readout_gain = np.empty(agent.actor.readout_gain.numel(), dtype=np.float32)

        mem = agent.memory
        self.H = mem.num_heads
        self.dk = mem.head_dim_k
        self.dv = mem.head_dim_v
        self.q_hidden = mem.query_net[0].out_features
        self.q_w1 = np.empty((mem.obs_dim, self.q_hidden), dtype=np.float32)
        self.q_b1 = np.empty((self.q_hidden,), dtype=np.float32)
        self.q_w2 = np.empty((self.q_hidden, self.H * self.dk), dtype=np.float32)
        self.q_b2 = np.empty((self.H * self.dk,), dtype=np.float32)

        out_dim = agent.actor.mem_proj.out_features
        self.mem_out_dim = out_dim
        self.W_fused = np.zeros((self.H * self.dk, out_dim), dtype=np.float32)
        self.mem_gate_val = np.float32(0.0)
        self.has_memory = False

        # Permanent scratch buffers (ZERO per-step mallocs!)
        self._z1 = np.empty((num_envs, self.q_hidden), dtype=np.float32)
        self._sig = np.empty((num_envs, self.q_hidden), dtype=np.float32)
        self._q = np.empty((num_envs, self.H * self.dk), dtype=np.float32)
        self._q3 = self._q.reshape(num_envs, self.H, self.dk)
        self._qsq = np.empty((num_envs, self.H, self.dk), dtype=np.float32)
        self._qn = np.empty((num_envs, self.H, 1), dtype=np.float32)
        self._m = np.empty((num_envs, out_dim), dtype=np.float32)
        self._msq = np.empty((num_envs, out_dim), dtype=np.float32)
        self._mn = np.empty((num_envs, 1), dtype=np.float32)
        self._obs_dim = mem.obs_dim
        self._lib = _get_native_lib()
        self._p_qw1, self._p_qb1 = _f32_ptr(self.q_w1), _f32_ptr(self.q_b1)
        self._p_qw2, self._p_qb2 = _f32_ptr(self.q_w2), _f32_ptr(self.q_b2)
        self._p_wf, self._p_m = _f32_ptr(self.W_fused), _f32_ptr(self._m)
        self._p_z1, self._p_q = _f32_ptr(self._z1), _f32_ptr(self._q)
        self.refresh(None, has_memory=False)

    def refresh(self, S_t, has_memory: bool):
        self.first.refresh()
        self.second.refresh()
        self.head.refresh()
        np.copyto(self.readout_gain, self.agent.actor.readout_gain.detach().cpu().numpy())
        mem = self.agent.memory
        np.copyto(self.q_w1, mem.query_net[0].weight.detach().cpu().numpy().T)
        np.copyto(self.q_b1, mem.query_net[0].bias.detach().cpu().numpy())
        np.copyto(self.q_w2, mem.query_net[2].weight.detach().cpu().numpy().T)
        np.copyto(self.q_b2, mem.query_net[2].bias.detach().cpu().numpy())
        self.mem_gate_val = np.float32(math.tanh(float(self.agent.actor.mem_gate.detach().item())))
        self.has_memory = bool(has_memory)
        if S_t is not None:
            # Fuse S (H, dv, dk) with mem_proj.weight.T (H*dv, out_dim) -> (H*dk, out_dim) once/iter!
            S_np = S_t.detach().cpu().numpy()  # (H, dv, dk)
            proj_w = self.agent.actor.mem_proj.weight.detach().cpu().numpy().T.reshape(
                self.H, self.dv, self.mem_out_dim
            )
            # (H, dk, dv) @ (H, dv, out_dim) -> (H, dk, out_dim) -> (H*dk, out_dim)
            fused = np.matmul(S_np.transpose(0, 2, 1), proj_w).reshape(self.H * self.dk, self.mem_out_dim)
            np.copyto(self.W_fused, fused)

    def _normalize_rows(self, values):
        np.multiply(values, values, out=self.squared)
        np.sum(self.squared, axis=1, keepdims=True, out=self.norm)
        np.sqrt(self.norm, out=self.norm)
        np.maximum(self.norm, np.float32(1e-12), out=self.norm)
        np.divide(values, self.norm, out=values)

    def _compute_mem_vec(self, obs_np):
        obs_c = np.ascontiguousarray(obs_np, dtype=np.float32)
        self._lib.msgrpo_fused_mem_query_f32(
            _f32_ptr(obs_c), self._p_qw1, self._p_qb1, self._p_qw2, self._p_qb2,
            self._p_wf, self._p_m, self._p_z1, self._p_q,
            self.num_envs, self._obs_dim, self.q_hidden, self.H, self.dk, self.mem_out_dim,
            1 if self.apply_soft_l2 else 0,
        )
        return self._m

    def __call__(self, observations):
        np.copyto(self.hidden, self.first(observations))
        self._normalize_rows(self.hidden)
        if self.has_memory and not self.logit_injection:
            m_dir = self._compute_mem_vec(observations)
            np.multiply(m_dir, self.mem_gate_val, out=m_dir)
            np.add(self.hidden, m_dir, out=self.hidden)
            self._normalize_rows(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.branch)
        np.copyto(self.branch, self.second(self.branch))
        self._normalize_rows(self.branch)
        np.add(self.hidden, self.branch, out=self.hidden)
        self._normalize_rows(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.hidden)
        output = self.head(self.hidden)
        np.multiply(output, self.readout_gain, out=output)
        if self.has_memory and self.logit_injection:
            m_delta = self._compute_mem_vec(observations)
            np.multiply(m_delta, np.float32(self.mem_gate_val * self.logit_scale), out=m_delta)
            np.add(output, m_delta, out=output)
        return output


class WideStaticHostMirror:
    """Zero-allocation FP32 host mirror for matched static-capacity controls (trunk or direct-logit)."""

    def __init__(self, actor, num_envs: int, *, logit_injection: bool = False, apply_soft_l2: bool | None = None):
        self.actor = actor
        self.num_envs = int(num_envs)
        self.logit_injection = bool(logit_injection)
        self.apply_soft_l2 = (not self.logit_injection) if apply_soft_l2 is None else bool(apply_soft_l2)
        self.first = make_host_mirror(actor.first, num_envs)
        self.second = make_host_mirror(actor.second, num_envs)
        self.head = make_host_mirror(actor.head, num_envs)
        self.hidden = np.empty((num_envs, 64), dtype=np.float32)
        self.branch = np.empty_like(self.hidden)
        self.squared = np.empty_like(self.hidden)
        self.norm = np.empty((num_envs, 1), dtype=np.float32)
        self.readout_gain = np.empty(actor.readout_gain.numel(), dtype=np.float32)

        q_hidden = actor.static_q[0].out_features
        q_out = actor.static_q[2].out_features
        self.q_w1 = np.empty((actor.static_q[0].in_features, q_hidden), dtype=np.float32)
        self.q_b1 = np.empty((q_hidden,), dtype=np.float32)
        self.q_w2 = np.empty((q_hidden, q_out), dtype=np.float32)
        self.q_b2 = np.empty((q_out,), dtype=np.float32)
        self.H = actor.num_heads
        self.dk = actor.head_dim_k
        self.mem_out_dim = actor.mem_proj.out_features
        self.W_fused = np.empty((q_out, self.mem_out_dim), dtype=np.float32)
        self.gate_val = np.float32(0.0)

        self._z1 = np.empty((num_envs, q_hidden), dtype=np.float32)
        self._sig = np.empty((num_envs, q_hidden), dtype=np.float32)
        self._q = np.empty((num_envs, q_out), dtype=np.float32)
        self._q3 = self._q.reshape(num_envs, self.H, self.dk)
        self._qsq = np.empty((num_envs, self.H, self.dk), dtype=np.float32)
        self._qn = np.empty((num_envs, self.H, 1), dtype=np.float32)
        self._m = np.empty((num_envs, self.mem_out_dim), dtype=np.float32)
        self._msq = np.empty((num_envs, self.mem_out_dim), dtype=np.float32)
        self._mn = np.empty((num_envs, 1), dtype=np.float32)
        self._obs_dim = actor.static_q[0].in_features
        self._q_hidden = q_hidden
        self._lib = _get_native_lib()
        self._p_qw1, self._p_qb1 = _f32_ptr(self.q_w1), _f32_ptr(self.q_b1)
        self._p_qw2, self._p_qb2 = _f32_ptr(self.q_w2), _f32_ptr(self.q_b2)
        self._p_wf, self._p_m = _f32_ptr(self.W_fused), _f32_ptr(self._m)
        self._p_z1, self._p_q = _f32_ptr(self._z1), _f32_ptr(self._q)
        self.refresh()

    def refresh(self):
        self.first.refresh()
        self.second.refresh()
        self.head.refresh()
        np.copyto(self.readout_gain, self.actor.readout_gain.detach().cpu().numpy())
        np.copyto(self.q_w1, self.actor.static_q[0].weight.detach().cpu().numpy().T)
        np.copyto(self.q_b1, self.actor.static_q[0].bias.detach().cpu().numpy())
        np.copyto(self.q_w2, self.actor.static_q[2].weight.detach().cpu().numpy().T)
        np.copyto(self.q_b2, self.actor.static_q[2].bias.detach().cpu().numpy())
        # Fuse static_S (H, dv, dk) and mem_proj (H*dv, out_dim) identically to FusedSoftMemoryHostMirror
        S_np = self.actor.static_S.detach().cpu().numpy()
        proj_w = self.actor.mem_proj.weight.detach().cpu().numpy().T.reshape(self.H, -1, self.mem_out_dim)
        fused = np.matmul(S_np.transpose(0, 2, 1), proj_w).reshape(self.H * self.dk, self.mem_out_dim)
        np.copyto(self.W_fused, fused)
        self.gate_val = np.float32(math.tanh(float(self.actor.mem_gate.detach().item())))

    def _normalize_rows(self, values):
        np.multiply(values, values, out=self.squared)
        np.sum(self.squared, axis=1, keepdims=True, out=self.norm)
        np.sqrt(self.norm, out=self.norm)
        np.maximum(self.norm, np.float32(1e-12), out=self.norm)
        np.divide(values, self.norm, out=values)

    def _compute_extra(self, observations):
        obs_c = np.ascontiguousarray(observations, dtype=np.float32)
        self._lib.msgrpo_fused_mem_query_f32(
            _f32_ptr(obs_c), self._p_qw1, self._p_qb1, self._p_qw2, self._p_qb2,
            self._p_wf, self._p_m, self._p_z1, self._p_q,
            self.num_envs, self._obs_dim, self._q_hidden, self.H, self.dk, self.mem_out_dim,
            1 if self.apply_soft_l2 else 0,
        )
        return self._m

    def __call__(self, observations):
        np.copyto(self.hidden, self.first(observations))
        self._normalize_rows(self.hidden)
        if not self.logit_injection:
            m_dir = self._compute_extra(observations)
            np.multiply(m_dir, self.gate_val, out=m_dir)
            np.add(self.hidden, m_dir, out=self.hidden)
            self._normalize_rows(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.branch)
        np.copyto(self.branch, self.second(self.branch))
        self._normalize_rows(self.branch)
        np.add(self.hidden, self.branch, out=self.hidden)
        self._normalize_rows(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.hidden)
        output = self.head(self.hidden)
        np.multiply(output, self.readout_gain, out=output)
        if self.logit_injection:
            m_delta = self._compute_extra(observations)
            np.multiply(m_delta, self.gate_val, out=m_delta)
            np.add(output, m_delta, out=output)
        return output
