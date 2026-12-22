# qsd_rlsvi_v3: qsd_rlsvi_v2 with a head that cannot die, plus a TD decomposition for the prior feedback.
# - v2's index head stopped moving after ~1M steps in every arm. Cause (probe of v2 at 1.5M): its ReLU units all died. The
#   pre-activation h = x(joint) drifted from mean 0.01 (std 0.5) to -15 (std 7) while |u| = |z(e_m)| stayed O(1). The
#   active fraction went 0.69 -> 0.02 (0.3M) -> 0.00 (0.9M). From then on every index gradient was exactly 0 (shift 0,
#   KL 1e-14, lin gain 0). No external overwrite (params unchanged between trainings) and no units/state mismatch
#   (the target stayed 0.13-0.18 sigma). "Off on every state" is absorbing (no gradient returns), and Adam turns the
#   last tiny gradients of near-dead units into lr-sized steps. With one 96-step fit per rollout, every unit
#   eventually lands there. v3: h = LayerNorm(x(joint)) (no affine) before the even nonlinearity. Per state the units
#   have mean 0 and unit RMS, so about half are active on every state and the absorbing region is gone. Odd in z, zero at z = 0,
#   parameter names and RNG streams unchanged. The C rollout v4 mirrors the norm. --no-index-norm restores v2's head.
#   Logged: index/pre_active_frac, index/pre_dead_unit_frac.
# - v2's --prior-coef 0 "hang" is not a code path. The run was host-memory throttled by mlq's elastic memory.high:
#   the newest job is throttled first, at its 2 GiB default charge. 43677 never passed 2.56G against the ~3.3-3.6G
#   a v2 run needs: 7.5M MemoryHigh reclaim events vs <= 0.41M for the other arms, and no stdout in 29 min. Three
#   later prior-0 reruns (blocking launches, phase-synced, plain) ran 300k steps cleanly. v3 prints a start line
#   (a stall before it is visible), and its runs should be submitted with --memory 6G.
# - critic/td_stale_prior_rms_pair{m}: the part of the per-pair TD that is due to prior_scale changing since the
#   cached targets were refreshed. The pair prior is shared by both twins, so it factors out of the twin minimum:
#   y = y_net + gamma (1 - d) s_r P'_m, where P'_m = E_draws p_m(s', a'_m) is cached at refresh time. Rescoring the
#   target at the live scale s gives td = td_consistent + gamma (1 - d)(s - s_r) P'_m. Logged next to it:
#   critic/td_rest_rms_pair{m} (TD minus that part), critic/prior_resid_rms_pair{m} = rms s (p_m - gamma (1 - d) P'_m)
#   (the prior-shaped residual the network itself must fit, growing with s = prior_coef sqrt(td_ms)), and
#   critic/prior_scale_at_refresh.
# Hypothesis: with a head that keeps tracking its tilt target, vertex envs act on posterior draws for the whole run;
#   the decomposition tells stale-target error (fixable by refreshing) from the prior-residual feedback (needs a fixed
#   prior scale).
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
import copy
import math
import random
import signal
import time
import types
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v1 import FastAgent
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import _base_validate_args, _sample_block_tree_kernel
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    ZsActor,
    beta_shapes,
    canonical_observation_pairs,
    exact_beta_kl_dimensions,
    lap_huber,
    make_gae_fn,
    make_training_env,
    normalize_rows,
    normalized_gae_inputs,
)
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import (
    CRITIC_KERNEL_LAUNCH,
    INDEXED_ACTOR_PARAMETERS,
    PRIORITY_ROWS,
    PRIORITY_WARPS,
    Args as SpeedArgs,
    FastEnsActorV1,
    FastEnsCriticV1,
    HindsightTrust,
    IndexHead,
    PackedEnsembleCritic,
    _critic_bwd_dx_fused_kernel,
    _critic_dw_adam_fused_kernel,
    eval_heads_from_terms,
    fast_diagnostic_values_ens,
    precompute_ensemble_state_terms,
    probe_trust_step,
    resolve_rollout_threads,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.fast_fused_rollout_indexed_v4 import FusedCheetahRolloutIndexed
from cleanrl.shared.fast_zs_host_actor import FastZsHostActor
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(SpeedArgs):
    exp_name: str = Path(__file__).stem
    actor_width: int = 256
    num_steps: int = 512
    history_span: int = 8
    history_decay: float = 0.7071
    critic_updates_per_rollout: int = 2048
    target: Literal["pair_rlsvi"] = "pair_rlsvi"
    """per-pair self-bootstrapped targets (speed_v1's twin_min / ens_pess are gone)"""
    indexed: bool = False
    """speed_v1's joint 2N-row indexed actor; must stay off (the index head is trained by IndexTrainer)"""
    control_envs: int = 4
    """envs acting at z = 0 (pi_0); the rest are fixed round-robin on the M posterior vertices"""
    boot_weights: bool = True
    """Bayesian-bootstrap weights on the per-pair Huber gradient (off: w = 1, same priority rule)"""
    td_ms_mode: Literal["unweighted", "weighted"] = "unweighted"
    """which td_ms EMA drives prior_scale: v1's unweighted, or the bootstrap-weighted loss the heads fit"""
    index_steps: int = 96
    """Adam steps on the index head per rollout (after the mean rounds), deterministic linearized objective"""
    index_lr: float = 1e-3
    index_batch: int = 8192
    """rollout states per index step (each x all M vertices); = batch_size is full-batch"""
    index_samples: int = 4
    """pi_0 draws per (state, vertex) for gbar = E[grad_a min Q_pair] and the sampled-objective diagnostic"""
    index_kl_max: float = 0.1
    """alpha floor: Gaussian estimate of the tilt optimum's mean KL(pi_m || pi_0) stays <= this (nats)"""
    calib_horizon: int = 450
    """MC calibration rows need >= this many remaining rollout steps (gamma^450 ~ 1% tail omitted)"""
    index_capture: bool = True
    """replay one captured CUDA graph per index Adam step"""
    diag_states: int = 1024
    """subsample size for voi_bonus / pair_grad_cos / index-shift diagnostics"""
    index_norm: bool = True
    """LayerNorm (no affine) on the index pre-activation x(joint); off = v2's head (its ReLU units die)"""


# =============================================================================
# PAIRED POSTERIOR CRITIC, VERTICES, PAIR EVALUATION
# =============================================================================
class PackedPairCritic(PackedEnsembleCritic):
    """PackedEnsembleCritic (same head init stream as speed_v1) whose frozen prior is shared within twin pairs:
    p_k = p_{k // 2}, sum_m p_m = 0 (zero-sum over the M pairs, so Qbar is prior-free), unit RMS per pair."""

    def __init__(self, twin, state_dim, action_dim, zs_dim, hdim, heads, prior_coef, prior_width, seed):
        if heads < 4 or heads % 2:
            raise ValueError("paired posterior needs an even ensemble_heads >= 4 (M = K / 2 >= 2 pairs)")
        super().__init__(twin, state_dim, action_dim, zs_dim, hdim, heads, prior_coef, prior_width, seed)
        self.pairs = heads // 2
        device = self.q0_w.device
        del self.prior_readout  # speed_v1's per-head readout; replaced by the per-pair one
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(seed + 100057)
            readout = torch.randn(self.pairs, prior_width)
            readout -= readout.mean(0)
            self.register_buffer("pair_readout", readout.to(device))
            probe = self._pair_raw(torch.randn(4096, state_dim).to(device), (2 * torch.rand(4096, action_dim) - 1).to(device))
            self.pair_readout /= (probe - probe.mean(-1, keepdim=True)).square().mean().sqrt().clamp_min(1e-12)

    def _features(self, state, action):
        mixed = (state @ self.prior_s.T + action @ self.prior_a.T) * 2**-0.5 + (state @ self.prior_ms.T) * (action @ self.prior_ma.T)
        return torch.tanh(mixed)

    def _pair_raw(self, state, action):
        return self._features(state, action) @ self.pair_readout.T

    def prior_pairs(self, state, action):
        """Unit-RMS zero-sum p_m(s, a) on shared (broadcastable) inputs: (..., M)."""
        p = self._pair_raw(state, action)
        return p - p.mean(-1, keepdim=True)

    def prior(self, state, action):
        """(..., K): head k carries its pair's prior p_{k // 2}."""
        if "pair_readout" not in self._buffers:  # speed_v1's __init__ normalizing its own per-head readout
            return super().prior(state, action)
        return self.prior_pairs(state, action).repeat_interleave(2, -1)

    def pair_prior(self, state, actions_m):
        """p_m(s, a_m) with a per-pair action: state (N, s) [or broadcastable], actions_m (..., N, M, d) -> (..., N, M).
        Exactly prior_pairs(s, a_m)[..., m] (the zero-sum centering is over pairs at the SAME action)."""
        full = self.prior_pairs(state.unsqueeze(-2), actions_m)  # (..., N, M_action, M_pair)
        return torch.diagonal(full, dim1=-2, dim2=-1)


def pair_vertices(pairs, *, device, dtype=torch.float32):
    """One-hot vertices z_m = e_m (norm 1): f(0) = 0 for the control envs, and each pair reads its own output block
    of the IndexHead, logits_j(e_m) = out(even(x, e_m))_jm."""
    return torch.eye(pairs, device=device, dtype=dtype)


def env_vertex_assignment(num_envs, control_envs, pairs):
    """-1 for control envs (interleaved: e % (num_envs / control_envs) == 0), else round-robin pair index."""
    out = np.empty(num_envs, dtype=np.int64)
    stride = num_envs // control_envs if control_envs else num_envs + 1
    m = 0
    for e in range(num_envs):
        if control_envs and e % stride == 0:
            out[e] = -1
        else:
            out[e] = m % pairs
            m += 1
    return out


def vertex_logits(actor, joint, logits0, vertices):
    """Logits at every vertex: logits0 (..., 2d) + index(joint, z_m) -> (..., M, 2d)."""
    m = vertices.shape[0]
    jm = joint.unsqueeze(-2).expand(*joint.shape[:-1], m, joint.shape[-1])
    zm = vertices.expand(*joint.shape[:-1], m, m)
    return logits0.unsqueeze(-2) + actor.index(jm, zm)


def actor_features(agent, observations):
    """Frozen trunk features of the mean head: joint = [stem(s), zs], logits0 = head(trunk(joint))."""
    actor = agent.actor
    joint = torch.cat((actor.stem(observations), agent.actor_encoder.zs(observations)), -1)
    return joint, actor.head(actor.trunk(joint))


def beta_kl_elementwise(a, b, c, d):
    """KL(Beta(a, b) || Beta(c, d)) per element, differentiable in all four."""
    return (
        torch.lgamma(c) + torch.lgamma(d) - torch.lgamma(c + d)
        - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(a + b)
        + (a - c) * torch.digamma(a) + (b - d) * torch.digamma(b) + (c - a + d - b) * torch.digamma(a + b)
    )


def beta_moments(alpha, beta):
    """Physical mean and std on the [-1, 1] box."""
    total = alpha + beta
    return 2.0 * alpha / total - 1.0, 2.0 * (alpha * beta / (total.square() * (total + 1.0))).sqrt()


def eval_pair_heads_from_terms(encoder, critic, actions_m, zsa1_base, q0_s, q1_zs, *, state_dim, zs_dim, dtype):
    """eval_heads_from_terms with a per-pair action: head k is evaluated at actions_m[..., k // 2, :].

    actions_m (D, N, M, d) -> (D, N, K) (no prior). The SALE zsa runs once per (draw, state, pair); every head
    runs on D x N rows, as in the shared-action path."""
    D, N, M, d = actions_m.shape
    H = q0_s.shape[0]
    a_dt = actions_m.to(dtype)
    hz1 = F.elu(zsa1_base[None, :, None, :] + F.linear(a_dt, encoder.zsa1.weight[:, zs_dim:].to(dtype)))
    hz2 = F.elu(F.linear(hz1, encoder.zsa2.weight.to(dtype), encoder.zsa2.bias.to(dtype)))
    zsa = F.linear(hz2, encoder.zsa3.weight.to(dtype), encoder.zsa3.bias.to(dtype))  # [D, N, M, zs]

    def per_head(x):  # [D, N, M, c] -> [H, D*N, c], head k <- pair k // 2
        x = x.permute(2, 0, 1, 3).reshape(M, 1, D * N, x.shape[-1])
        return x.expand(M, H // M, D * N, x.shape[-1]).reshape(H, D * N, x.shape[-1])

    h0_a = torch.bmm(per_head(a_dt), critic.q0_w[:, state_dim:, :].to(dtype)).view(H, D, N, -1)
    h0_f = (q0_s.unsqueeze(1) + h0_a).reshape(H, D * N, -1).float()
    h0 = (h0_f / h0_f.abs().mean(-1, keepdim=True).clamp_min(1e-8)).to(dtype)
    q1_w = critic.q1_w
    h1_part = (
        torch.bmm(h0, q1_w[:, :zs_dim, :].to(dtype)) + torch.bmm(per_head(zsa), q1_w[:, zs_dim : 2 * zs_dim, :].to(dtype))
    ).view(H, D, N, -1)
    h1 = F.elu(q1_zs.unsqueeze(1) + h1_part).reshape(H, D * N, -1)
    h2 = F.elu(torch.bmm(h1, critic.q2_w.to(dtype)) + critic.q2_b.to(dtype))
    out = ((h2.float() * critic.q3_w.float().transpose(1, 2)).sum(-1, keepdim=True) + critic.q3_b.float()).squeeze(-1)
    return out.view(H, D, N).permute(1, 2, 0)


class NormIndexHead(IndexHead):
    """speed_v1's IndexHead with h = layer_norm(x(joint)) (no affine, eps 1e-5) when norm: every state keeps about
    half its units active, so the head cannot settle where it is off everywhere and gets no gradient (v2). Same
    parameters, same init stream, still exactly 0 at z = 0 and odd in z (h does not depend on z)."""

    def __init__(self, in_dim, d_z, width, out_dim, norm: bool):
        super().__init__(in_dim, d_z, width, out_dim)
        self.norm = norm

    def even(self, x, z):
        h = self.x(x)
        if self.norm:
            h = F.layer_norm(h, h.shape[-1:], eps=1e-5)
        u = self.z(z)
        return 0.5 * (F.relu(h + u) + F.relu(h - u))

    def forward(self, x, z):
        return (self.out(self.even(x, z)).unflatten(-1, (self.out_dim, self.d_z)) * z.unsqueeze(-2)).sum(-1)


class PairIndexedZsActor(ZsActor):
    """ZsActor plus an odd NormIndexHead on [stem(s), zs] with d_z = M (speed_v1's IndexedZsActor at d_z = M)."""

    def __init__(self, state_dim, action_dim, args, d_z):
        super().__init__(state_dim, action_dim, args)
        self.index = NormIndexHead(args.actor_width + args.zs_dim, d_z, args.index_width, 2 * action_dim, args.index_norm)

    def forward(self, observations, zs, z=None):
        joint = torch.cat((self.stem(observations), zs), -1)
        logits = self.head(self.trunk(joint))
        return logits if z is None else logits + self.index(joint, z)


class RlsviAgent(FastAgent):
    """FastAgent with the paired posterior critic/target and the d_z = M indexed actor (index head from
    speed_v1's RNG stream seed + 100019; base weights transferred)."""

    def __init__(self, envs, args):
        super().__init__(envs, args)
        self.pairs = args.ensemble_heads // 2
        self.critic = PackedPairCritic(
            self.critic, self.state_dim, self.action_dim, args.zs_dim, args.hidden_dim,
            args.ensemble_heads, args.prior_coef, args.prior_width, args.seed,
        )
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        if args.actor_arch != "tanh":
            raise ValueError("the indexed fast actor supports actor_arch='tanh'")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed + 100019)
            actor = PairIndexedZsActor(self.state_dim, self.action_dim, args, self.pairs)
        missing, unexpected = actor.load_state_dict(self.actor.state_dict(), strict=False)
        if unexpected or any(not name.startswith("index.") for name in missing):
            raise RuntimeError(f"indexed actor weight transfer mismatch: {missing} {unexpected}")
        self.actor = actor
        if tuple(name for name, _ in self.actor.named_parameters()) != INDEXED_ACTOR_PARAMETERS:
            raise RuntimeError("unexpected indexed actor parameter order")

    def policy(self, observations, zs=None, z=None):
        zs = self.actor_encoder.zs(observations) if zs is None else zs
        return beta_shapes(self.actor(observations, zs, z), self.actor.beta_head)


# =============================================================================
# KERNELS: speed_v1's fused critic forward with per-pair targets + bootstrap-weighted Huber gradient,
# and its row-parallel LAP priority with rule mean_m w_im max(|td_2m|, |td_2m+1|).
# =============================================================================
@triton.jit
def _rlsvi_critic_fwd_kernel(
    sa_emb_ptr,
    idx_ptr,
    tgt_ptr,
    boot_ptr,
    prior_ptr,
    td_ms_ptr,
    q0w_ptr,
    q0b_ptr,
    q1w_ptr,
    q1b_ptr,
    q2w_ptr,
    q2b_ptr,
    q3w_ptr,
    q3b_ptr,
    sa_out_ptr,
    p0_out_ptr,
    d0inv_out_ptr,
    h0_out_ptr,
    in1_out_ptr,
    p1_out_ptr,
    h1_out_ptr,
    p2_out_ptr,
    h2_out_ptr,
    dpred_out_ptr,
    td_out_ptr,
    pred_out_ptr,
    tgt_out_ptr,
    inv_b,
    min_prio,
    prior_coef,
    SA_DIM: tl.constexpr,
    SA_EMB_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
    NH: tl.constexpr,
    NM: tl.constexpr,
    HAS_PRIOR: tl.constexpr,
):
    """speed_v1's _ens_critic_fwd_fused_kernel (identical body) for M = NH / 2 pairs: head k regresses
    y[idx, k // 2] [cap, NM] and its Huber gradient is scaled by w[idx, k // 2] [cap, NM]; |TD| (td_out, hence
    td_ms and LAP) stays unweighted. The even head of each pair writes the gathered target to tgt_out [B, NM]."""
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    idx = tl.load(idx_ptr + rb)
    r256 = tl.arange(0, 256)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)

    sa_mask = r32[None, :] < SA_DIM
    sa = tl.load(sa_emb_ptr + idx[:, None] * SA_EMB_DIM + r32[None, :], mask=sa_mask, other=0.0)
    if twin == 0:
        tl.store(sa_out_ptr + rb[:, None] * SA_DIM + r32[None, :], sa, mask=sa_mask)

    q0w = tl.load(q0w_ptr + twin * (SA_DIM * 256) + r32[:, None] * 256 + r256[None, :], mask=r32[:, None] < SA_DIM, other=0.0)
    q0b = tl.load(q0b_ptr + twin * 256 + r256).to(tl.float32)
    p0 = tl.dot(sa, q0w) + q0b[None, :]
    d0 = tl.maximum(tl.sum(tl.abs(p0), axis=1) * (1.0 / 256.0), 1e-8)
    d0inv = 1.0 / d0
    h0 = (p0 * d0inv[:, None]).to(tl.bfloat16)

    base256 = twin * (256 * 256) + rb[:, None] * 256 + r256[None, :]
    tl.store(p0_out_ptr + base256, p0)
    tl.store(d0inv_out_ptr + twin * 256 + rb, d0inv)
    tl.store(h0_out_ptr + base256, h0)
    base768 = twin * (256 * 768) + rb[:, None] * 768
    tl.store(in1_out_ptr + base768 + r256[None, :], h0)
    tl.debug_barrier()

    q1b = tl.load(q1b_ptr + twin * 256 + r256).to(tl.float32)
    p1_acc = q1b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h0_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q1_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p1_acc += tl.dot(hk, wk)
    for k in tl.range(0, 8):
        ko = k * 64
        ek = tl.load(sa_emb_ptr + idx[:, None] * SA_EMB_DIM + (SA_DIM + ko + r64[None, :]))
        tl.store(in1_out_ptr + base768 + (256 + ko + r64[None, :]), ek)
        wk = tl.load(q1_twin + (256 + ko + r64[:, None]) * 256 + r256[None, :])
        p1_acc += tl.dot(ek, wk)

    h1 = tl.where(p1_acc > 0.0, p1_acc, tl.exp(p1_acc) - 1.0).to(tl.bfloat16)
    tl.store(p1_out_ptr + base256, p1_acc.to(tl.bfloat16))
    tl.store(h1_out_ptr + base256, h1)
    tl.debug_barrier()

    q2b = tl.load(q2b_ptr + twin * 256 + r256).to(tl.float32)
    p2_acc = q2b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (256 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h1_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q2_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p2_acc += tl.dot(hk, wk)

    h2 = tl.where(p2_acc > 0.0, p2_acc, tl.exp(p2_acc) - 1.0).to(tl.bfloat16)
    tl.store(p2_out_ptr + base256, p2_acc.to(tl.bfloat16))
    tl.store(h2_out_ptr + base256, h2)

    q3w = tl.load(q3w_ptr + twin * 256 + r256).to(tl.float32)
    q3b = tl.load(q3b_ptr + twin).to(tl.float32)
    pred = tl.sum(h2.to(tl.float32) * q3w[None, :], axis=1) + q3b
    if HAS_PRIOR:
        pred += (prior_coef * tl.sqrt(tl.load(td_ms_ptr))) * tl.load(prior_ptr + idx * NH + twin)
    pair = twin // 2
    tgt = tl.load(tgt_ptr + idx * NM + pair)
    if twin % 2 == 0:
        tl.store(tgt_out_ptr + rb * NM + pair, tgt)
    diff = pred - tgt
    abs_td = tl.abs(diff)
    weight = tl.load(boot_ptr + idx * NM + pair)
    dpred = ((tl.minimum(tl.maximum(diff, -min_prio), min_prio) * inv_b) * weight).to(tl.bfloat16)
    tl.store(dpred_out_ptr + twin * 256 + rb, dpred)
    tl.store(td_out_ptr + rb * NH + twin, abs_td)
    tl.store(pred_out_ptr + rb * NH + twin, pred)


@triton.jit
def _rlsvi_update_priorities_kernel(
    idx_ptr,
    td_ptr,
    tgt_ptr,
    boot_ptr,
    raw_i32_ptr,
    eff_i32_ptr,
    rec_ptr,
    bsum_ptr,
    rmin_ptr,
    rmax_ptr,
    td_ms_ptr,
    td_ms_alt_ptr,
    min_prio,
    lap_alpha,
    td_ms_weight,
    B: tl.constexpr,
    NH: tl.constexpr,
    NHP: tl.constexpr,
    NM: tl.constexpr,
    NMP: tl.constexpr,
    ROWS: tl.constexpr,
    WEIGHTED_MS: tl.constexpr,
):
    """speed_v1's row-parallel LAP OVERWRITE (duplicate max, lowest-lane leader, signed block-sum deltas) with
    |td|_i = (1/M) sum_m w_im max(|td_i,2m|, |td_i,2m+1|); program 0 folds the running min/max over all pair
    targets [B, NM] and the td_ms EMAs over all NH heads: the driving one (td_ms_ptr; unweighted mean td^2, or
    with WEIGHTED_MS sum_ik w_{i,k//2} td_ik^2 / sum_ik w_{i,k//2}) and the other form into td_ms_alt_ptr."""
    pid = tl.program_id(0)
    offs = tl.arange(0, B)
    idx = tl.load(idx_ptr + offs)
    acc = tl.zeros((B,), dtype=tl.float32)
    for m in tl.static_range(NM):
        pair_td = tl.maximum(tl.load(td_ptr + offs * NH + 2 * m), tl.load(td_ptr + offs * NH + 2 * m + 1))
        acc += tl.load(boot_ptr + idx * NM + m) * pair_td
    abs_td = acc * (1.0 / NM)
    p_all = tl.exp(tl.log(tl.maximum(abs_td, min_prio)) * lap_alpha)  # > 0
    rows = pid * ROWS + tl.arange(0, ROWS)
    idx_r = tl.load(idx_ptr + rows)
    same = idx_r[:, None] == idx[None, :]
    p = tl.max(tl.where(same, p_all[None, :], 0.0), axis=1)
    leader = tl.min(tl.where(same, offs[None, :], B), axis=1) == rows
    eff = p * tl.load(rec_ptr + idx_r, mask=leader, other=0.0)
    old_eff = tl.load(eff_i32_ptr + idx_r, mask=leader, other=0).to(tl.float32, bitcast=True)
    tl.store(raw_i32_ptr + idx_r, p.to(tl.int32, bitcast=True), mask=leader)
    tl.store(eff_i32_ptr + idx_r, eff.to(tl.int32, bitcast=True), mask=leader)
    tl.atomic_add(bsum_ptr + (idx_r >> 8), eff - old_eff, mask=leader)
    if pid == 0:
        rm = tl.arange(0, NMP)
        tmask = rm[None, :] < NM
        tgts = tl.load(tgt_ptr + offs[:, None] * NM + rm[None, :], mask=tmask, other=0.0)
        tmin = tl.min(tl.min(tl.where(tmask, tgts, float("inf")), axis=1), axis=0)
        tmax = tl.max(tl.max(tl.where(tmask, tgts, float("-inf")), axis=1), axis=0)
        tl.store(rmin_ptr, tl.minimum(tl.load(rmin_ptr), tmin))
        tl.store(rmax_ptr, tl.maximum(tl.load(rmax_ptr), tmax))
        rh = tl.arange(0, NHP)
        hmask = rh[None, :] < NH
        tile = tl.load(td_ptr + offs[:, None] * NH + rh[None, :], mask=hmask, other=0.0)
        wt = tl.load(boot_ptr + idx[:, None] * NM + rh[None, :] // 2, mask=hmask, other=0.0)  # w_{i, k // 2}
        sq = tile * tile
        msq_u = tl.sum(tl.sum(sq, axis=1), axis=0) * (1.0 / (B * NH))
        msq_w = tl.sum(tl.sum(wt * sq, axis=1), axis=0) / tl.maximum(tl.sum(tl.sum(wt, axis=1), axis=0), 1e-12)
        if WEIGHTED_MS:
            drive, alt = msq_w, msq_u
        else:
            drive, alt = msq_u, msq_w
        old = tl.load(td_ms_ptr)
        tl.store(td_ms_ptr, old + td_ms_weight * (drive - old))  # td_ms.lerp_(mean td^2, 1 - decay)
        old_alt = tl.load(td_ms_alt_ptr)
        tl.store(td_ms_alt_ptr, old_alt + td_ms_weight * (alt - old_alt))


# =============================================================================
# CRITIC TRAINER: speed_v1's engine with per-pair targets [cap, M], per-vertex cached next-policy laws
# [cap, M, d] and Bayesian-bootstrap weights [cap, M]
# =============================================================================
class FastRlsviCritic(FastEnsCriticV1):
    def __init__(self, agent: RlsviAgent, buffer: RecencyLAPBuffer, args: Args, device):
        self.pairs = M = agent.pairs
        self.metric_names = (
            "encoder_loss", "critic_loss", "q_mean", "target_mean", "absolute_td", "priority_floor_fraction",
            "huber_linear_fraction", "target_clip_fraction", "encoder_pre_norm", "critic_pre_norm", "td_rms",
            "head_pred_std", "twin_gap", "q_pair_spread", "target_pair_spread", "priority_td", "td_rms_weighted",
            "prior_scale", "prior_scale_at_refresh",
        ) + tuple(f"q_mean_pair{m}" for m in range(M)) + tuple(f"td_rms_pair{m}" for m in range(M)) + tuple(
            f"{kind}_pair{m}" for kind in ("td_stale_prior_rms", "td_rest_rms", "prior_resid_rms") for m in range(M)
        )
        super().__init__(agent, buffer, args, device)
        cap, d = buffer.capacity, agent.action_dim
        self.vertices = pair_vertices(M, device=device)
        self.cached_targets = torch.zeros(cap, M, device=device, dtype=torch.float32)
        self.cached_alpha = torch.empty(cap, M, d, device=device, dtype=torch.float32)
        self.cached_beta = torch.empty(cap, M, d, device=device, dtype=torch.float32)
        self.boot_w = torch.ones(cap, M, device=device, dtype=torch.float32)
        self.boot_generator = torch.Generator(device=device).manual_seed(args.seed + 4241)
        self.tgt_s = torch.zeros(256, M, device=device, dtype=torch.float32)
        self.cached_target_spread = torch.zeros((), device=device, dtype=torch.float32)
        # TD decomposition: P'_m = E_draws p_m(s', a'_m) and the target prior scale s_r of the last refresh
        self.cached_next_prior = torch.zeros(cap, M, device=device, dtype=torch.float32)
        self.refresh_prior_scale = torch.zeros((), device=device, dtype=torch.float32)
        self.fwd_td_ms = torch.zeros((), device=device, dtype=torch.float32)  # td_ms the forward's pred used
        self.cache_policy_fn = graph_compile(self._vertex_policy) if args.compile else self._vertex_policy
        # the td_ms form that does not drive prior_scale, tracked by the same EMA in the priority kernel
        self.td_ms_alt = agent.critic.td_ms.detach().clone()
        weighted = args.td_ms_mode == "weighted"
        self.td_ms_unweighted = self.td_ms_alt if weighted else agent.critic.td_ms
        self.td_ms_weighted = agent.critic.td_ms if weighted else self.td_ms_alt

    def capture(self):
        """speed_v1's capture restores the state it knows (incl. critic.td_ms) after ~99 warmup joint steps;
        the logged-only td_ms_alt EMA is restored here too."""
        saved = self.td_ms_alt.clone()
        super().capture()
        self.td_ms_alt.copy_(saved)

    @torch.no_grad()
    def add_bootstrap(self, start: int, count: int):
        """w_i = M Dirichlet(1, ..., 1) = M e / sum e, e ~ Exp(1): mean 1 per slot, in [0, M] (--no-boot-weights:
        w stays 1)."""
        if not self.args.boot_weights:
            return
        e = torch.empty(count, self.pairs, device=self.device).exponential_(generator=self.boot_generator)
        self.boot_w[start : start + count].copy_(self.pairs * e / e.sum(-1, keepdim=True))

    def _vertex_policy(self, observations):
        joint, logits0 = actor_features(self.agent, observations)
        return beta_shapes(vertex_logits(self.agent.actor, joint, logits0, self.vertices), self.agent.actor.beta_head)

    def _eval_target_chunk(self, next_obs_bf, target_zs_bf, alpha, beta, rew, term):
        """y_m = r + gamma (1 - d) clip(mean_draws min(Q^targ_2m, Q^targ_2m+1)(s', a'_m)), a'_m ~ cached pi(. | s', z_m)."""
        agent, args = self.agent, self.args
        dt = torch.float16
        enc_t, crit_t = agent.fixed_encoder_target, agent.critic_target
        sd, zd, M = self.s_dim, self.z_dim, self.pairs
        no_dt = next_obs_bf.to(dt)
        tzs_dt = target_zs_bf.to(dt)
        zsa1_base = F.linear(tzs_dt, enc_t.zsa1.weight[:, :zd].to(dt), enc_t.zsa1.bias.to(dt))
        q0_s = torch.bmm(no_dt.unsqueeze(0).expand(self.heads, -1, -1), crit_t.q0_w[:, :sd, :].to(dt)) + crit_t.q0_b.to(dt)
        q1_zs = torch.bmm(tzs_dt.unsqueeze(0).expand(self.heads, -1, -1), crit_t.q1_w[:, 2 * zd :, :].to(dt)) + crit_t.q1_b.to(dt)

        native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1.0 - 1e-6)
        physical = 2.0 * native - 1.0  # [D, n, M, d]
        q = eval_pair_heads_from_terms(enc_t, crit_t, physical, zsa1_base, q0_s, q1_zs, state_dim=sd, zs_dim=zd, dtype=dt)
        if crit_t.prior_coef:
            next_prior = crit_t.pair_prior(next_obs_bf.float(), physical)  # [D, n, M]
            q = q + crit_t.prior_scale() * next_prior.repeat_interleave(2, -1)
            next_prior = next_prior.mean(0)
        else:
            next_prior = torch.zeros(rew.shape[0], M, device=rew.device, dtype=torch.float32)
        pairs = q.unflatten(-1, (M, 2))  # [D, n, M, 2]
        twin_gap = 0.5 * (pairs[..., 0] - pairs[..., 1]).abs().mean()
        base = pairs.amin(-1).mean(0)  # [n, M]
        if args.target_range:
            clipped = base.clamp(self.min_target, self.max_target)
            clip_frac = (clipped != base).float().mean()
        else:
            clipped, clip_frac = base, torch.zeros((), device=base.device)
        targets = rew + args.gamma * (1.0 - term) * clipped  # [n, M]
        return targets, torch.stack((clip_frac, twin_gap, targets.std(-1).mean())), next_prior

    def _refresh_body(self, *, refresh_policy: bool, refresh_norm: bool, need_features: bool | None = None):
        if need_features is None:
            need_features = refresh_norm or (self._cached_enc_version != self.target_version)
        chunk = self.buffer.batch_size
        n_chunks = self.buffer.size // chunk
        stat_sum = None
        for start in range(0, self.buffer.size, chunk):
            end = start + chunk
            if refresh_norm:
                obs, act, next_obs, rew, term = normalize_rows(
                    self.buffer.data[start:end], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales
                )
                oano_bf = torch.cat((obs.bfloat16(), act.bfloat16(), next_obs.bfloat16()), -1)
                self.cached_oano[start:end].copy_(oano_bf)
                self.cached_sa_emb[start:end, : self.sa_dim].copy_(oano_bf[:, : self.sa_dim])
                self.cached_rew[start:end].copy_(rew)
                self.cached_term[start:end].copy_(term)
                self.cached_prior[start:end].copy_(self.agent.critic.prior(obs, act))
                next_obs_f32 = next_obs
            else:
                oano_bf = self.cached_oano[start:end]
                next_obs_f32 = oano_bf[:, self.sa_dim :].float() if refresh_policy else None
            if need_features:
                emb_bf, tzs_bf = self.cache_feature_fn(oano_bf)
                self.cached_sa_emb[start:end, self.sa_dim :].copy_(emb_bf)
                self.cached_target_zs[start:end].copy_(tzs_bf)
            if refresh_policy:
                alpha, beta = self.cache_policy_fn(next_obs_f32)
                self.cached_alpha[start:end].copy_(alpha)
                self.cached_beta[start:end].copy_(beta)
            tgt, stats, next_prior = self.target_chunk_fn(
                oano_bf[:, self.sa_dim :], self.cached_target_zs[start:end],
                self.cached_alpha[start:end], self.cached_beta[start:end],
                self.cached_rew[start:end], self.cached_term[start:end],
            )
            self.cached_targets[start:end].copy_(tgt)
            self.cached_next_prior[start:end].copy_(next_prior)
            stat_sum = stats if stat_sum is None else stat_sum + stats
        if stat_sum is not None:
            stat_sum = stat_sum * (1.0 / float(n_chunks))
            for dst, value in zip((self.cached_clip_frac, self.cached_twin_gap, self.cached_target_spread), stat_sum.unbind(0)):
                dst.copy_(value)
        self.refresh_prior_scale.copy_(self.agent.critic_target.prior_scale())  # s_r baked into cached_targets
        if need_features:
            self._cached_enc_version = self.target_version
        self.cache_generation += 1

    @torch.no_grad()
    def _log_critic_metrics(self):
        td, M = self.td_s, self.pairs
        pair_td = td.unflatten(-1, (M, 2)).amax(-1)
        boot = self.boot_w[self.crit_idx]  # [B, M]
        priority_td = (boot * pair_td).mean(-1)
        pred_pairs = self.pred_s.unflatten(-1, (M, 2)).mean(-1)
        pair_sq = td.square().unflatten(-1, (M, 2)).mean(-1)  # [B, M]
        pair_rms_w = ((boot * pair_sq).sum(0) / boot.sum(0).clamp_min(1e-12)).sqrt()
        critic = self.agent.critic
        # TD decomposition (signed td = pred - cached target; the pair prior is shared by both twins)
        idx = self.crit_idx
        live_scale = critic.prior_coef * self.fwd_td_ms.sqrt()  # pred's scale (the priority kernel then moves td_ms)
        disc = self.args.gamma * (1.0 - self.cached_term[idx])  # [B, 1]
        next_prior = self.cached_next_prior[idx]  # [B, M]
        stale = disc * (live_scale - self.refresh_prior_scale) * next_prior  # [B, M]
        signed = (self.pred_s - self.tgt_s.repeat_interleave(2, -1)).unflatten(-1, (M, 2))  # [B, M, 2]
        rest = signed - stale.unsqueeze(-1)
        resid = live_scale * (self.cached_prior[idx, ::2] - disc * next_prior)
        self.metrics.copy_(torch.cat((
            torch.stack((
                torch.zeros((), device=td.device),
                lap_huber(td, self.args.min_priority),  # unweighted, summed over heads
                self.pred_s.mean(),
                self.tgt_s.mean(),
                td.mean(),
                (priority_td <= self.args.min_priority).float().mean(),
                (td >= self.args.min_priority).float().mean(),
                self.cached_clip_frac,
                self.last_enc_norm,
                self.last_crit_norm,
                self.td_ms_unweighted.sqrt(),
                self.pred_s.std(-1).mean(),
                self.cached_twin_gap,
                pred_pairs.std(-1).mean(),
                self.cached_target_spread,
                priority_td.mean(),
                self.td_ms_weighted.sqrt(),
                live_scale,
                self.refresh_prior_scale,
            )),
            pred_pairs.mean(0),
            pair_rms_w,
            stale.square().mean(0).sqrt(),
            rest.square().mean((0, 2)).sqrt(),
            resid.square().mean(0).sqrt(),
        )))
        self.metrics_accumulator.add_(self.metrics)

    def _crit_step_5k(self, step_off: int, *, log_metrics: bool):
        c = self.agent.critic
        oc = self.critic_opt
        om = oc.offsets
        u = torch.rand(256, device=self.device)
        _sample_block_tree_kernel[(256,)](
            self.buffer.eff_priority, self.block_sums, u, self.last_scalar, self.crit_idx,
            N_BLK=self.n_blocks, BLK_SZ=256,
        )
        K, M = self.heads, self.pairs
        _rlsvi_critic_fwd_kernel[(K, 16)](
            self.cached_sa_emb, self.crit_idx, self.cached_targets, self.boot_w, self.cached_prior, c.td_ms,
            c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b,
            self.sa_s, self.p0_s, self.d0i_s, self.h0_s, self.in1_s,
            self.p1_s, self.h1_s, self.p2_s, self.h2_s,
            self.dpred_s, self.td_s, self.pred_s, self.tgt_s,
            1.0 / 256.0, float(self.args.min_priority), float(c.prior_coef),
            SA_DIM=self.sa_dim, SA_EMB_DIM=self.sa_emb_dim, BLOCK_B=16, NH=K, NM=M, HAS_PRIOR=bool(c.prior_coef),
            **CRITIC_KERNEL_LAUNCH["crit_fwd"],
        )
        _critic_bwd_dx_fused_kernel[(K, 16)](
            c.q1_w, c.q2_w, c.q3_w,
            self.p0_s, self.d0i_s, self.h0_s, self.p1_s, self.h1_s, self.p2_s, self.h2_s, self.dpred_s,
            self.dp2_s, self.dp1_s, self.dp0_s, BLOCK_B=16, **CRITIC_KERNEL_LAUNCH["crit_bwd"],
        )
        _critic_dw_adam_fused_kernel[(K, 72)](
            self.sa_s, self.in1_s, self.h1_s, self.h2_s,
            self.dp0_s, self.dp1_s, self.dp2_s, self.dpred_s,
            oc.master, oc.shadow, oc.m, oc.v, oc.step_t,
            step_off, oc.lr, oc.beta1, oc.beta2, oc.eps,
            OFF_Q0W=om["q0_w"], OFF_Q0B=om["q0_b"], OFF_Q1W=om["q1_w"], OFF_Q1B=om["q1_b"],
            OFF_Q2W=om["q2_w"], OFF_Q2B=om["q2_b"], OFF_Q3W=om["q3_w"], OFF_Q3B=om["q3_b"],
            SA_DIM=self.sa_dim,
        )
        self.fwd_td_ms.copy_(c.td_ms)
        _rlsvi_update_priorities_kernel[(256 // PRIORITY_ROWS,)](
            self.crit_idx, self.td_s, self.tgt_s, self.boot_w,
            self.raw_i32, self.eff_i32, self.buffer.recency_weight, self.block_sums,
            self.running_min, self.running_max, c.td_ms, self.td_ms_alt,
            float(self.args.min_priority), float(self.args.lap_alpha), 1.0 - float(self.args.td_rms_decay),
            B=256, NH=K, NHP=triton.next_power_of_2(K), NM=M, NMP=triton.next_power_of_2(M),
            ROWS=PRIORITY_ROWS, WEIGHTED_MS=self.args.td_ms_mode == "weighted", num_warps=PRIORITY_WARPS,
        )
        if log_metrics:
            self.log_crit_fn()


# =============================================================================
# MEAN ACTOR: speed_v1's engine on the N mean rows (z = 0); the index head is a zero-gradient passenger
# =============================================================================
class MeanRowActor(FastEnsActorV1):
    """FastEnsActorV1 with indexed=False (N = N0 rows, Qbar weights) and a d_z = M zero index z on every row:
    the index head adds exactly 0 logits, its pathwise gradient, Fisher pullback (_no_index_pullback) and hence
    CG coordinates are exactly 0, so every accepted step leaves the index parameters bitwise unchanged."""

    def __init__(self, agent: RlsviAgent, args: Args, device):
        if args.indexed:
            raise ValueError("MeanRowActor runs the mean rows only (indexed must be False)")
        super().__init__(agent, args, device)
        self.state_z = torch.zeros(self.N, agent.pairs, device=device)


# =============================================================================
# DECOUPLED INDEX HEAD TRAINER
# =============================================================================
class IndexTrainer:
    """Thompson index head on one-hot vertices: Adam on the index parameters only (frozen trunk features) maximizing
    the deterministic linearized tilt objective
        L = mean_(s, m) gbar_m(s) . (mu_m(s) - mu_0(s)) - alpha KL(pi(.|s, e_m) || sg pi_0(.|s)),
    gbar_m(s) = E_{a ~ pi_0}[grad_a min(Q_2m, Q_2m+1)(s, a)] (current critic incl. priors, weights detached),
    computed once per rollout on common draws across pairs. alpha = max(alpha_t, alpha_floor), where alpha_floor
    caps the Gaussian estimate mean_(s,m) sum_j (sigma_j gbar_mj)^2 / (2 alpha^2) of the optimum's KL at
    --index-kl-max."""

    def __init__(self, agent: RlsviAgent, args: Args, device):
        self.agent, self.args, self.device = agent, args, device
        self.M, self.K = agent.pairs, args.ensemble_heads
        self.n, self.B, self.S = args.batch_size, args.index_batch, args.index_samples
        self.q_dtype = torch.float16 if args.actor_q_dtype == "fp16" else torch.bfloat16
        self.vertices = pair_vertices(self.M, device=device)
        self.params = list(agent.actor.index.parameters())
        for p in self.params:
            p.grad = torch.zeros_like(p)
        self.opt = torch.optim.Adam(self.params, lr=args.index_lr, fused=True)
        w, zs, h, s, d = args.actor_width, args.zs_dim, args.hidden_dim, agent.state_dim, agent.action_dim
        n, K, M = self.n, self.K, self.M
        self.joint = torch.zeros(n, w + zs, device=device)
        self.logits0 = torch.zeros(n, 2 * d, device=device)
        self.states = torch.zeros(n, s, device=device)
        self.zsa1 = torch.zeros(n, h, device=device, dtype=self.q_dtype)
        self.q0_s = torch.zeros(K, n, h, device=device, dtype=self.q_dtype)
        self.q1_zs = torch.zeros(K, n, h, device=device, dtype=self.q_dtype)
        self.gbar = torch.zeros(n, M, d, device=device)
        self.mu0 = torch.zeros(n, d, device=device)
        self.alpha_t = torch.zeros((), device=device)  # the alpha the last training used
        self.alpha_floor = torch.zeros((), device=device)
        self.stats = torch.zeros(3, device=device)  # lin objective, lin Q term, KL of the last step
        self.all_idx = torch.arange(n, device=device)
        self.diag_generator = torch.Generator(device=device).manual_seed(args.seed + 6007)
        self.diag_idx = torch.zeros(min(args.diag_states, n), device=device, dtype=torch.long)
        self.objective_fn = graph_compile(self._lin_objective) if args.compile else self._lin_objective
        self.graph = None
        self.report = {}

    @torch.no_grad()
    def prepare(self, actor_observations, critic_observations):
        """Snapshot the post-mean-step trunk features and the current critic's state terms for this rollout."""
        joint, logits0 = actor_features(self.agent, actor_observations)
        self.joint.copy_(joint)
        self.logits0.copy_(logits0)
        self.states.copy_(critic_observations)
        _, zsa1, q0_s, q1_zs = precompute_ensemble_state_terms(
            self.agent.fixed_encoder, self.agent.critic, critic_observations, dtype=self.q_dtype
        )
        self.zsa1.copy_(zsa1)
        self.q0_s.copy_(q0_s)
        self.q1_zs.copy_(q1_zs)
        self.diag_idx.copy_(torch.randperm(self.n, device=self.device, generator=self.diag_generator)[: self.diag_idx.numel()])

    def _shapes(self, idx):
        actor = self.agent.actor
        logits0 = self.logits0[idx]
        alpha, beta = beta_shapes(vertex_logits(actor, self.joint[idx], logits0, self.vertices), actor.beta_head)
        a0, b0 = (x.unsqueeze(-2) for x in beta_shapes(logits0, actor.beta_head))
        return alpha, beta, beta_kl_elementwise(alpha, beta, a0, b0).sum(-1)  # [B, M, d] x2, [B, M]

    def _detached_nets(self):
        """Weight-detached views of the fixed encoder / critic: autograd (and a compiled backward) never builds
        weight gradients for the index objective."""
        enc, c = self.agent.fixed_encoder, self.agent.critic
        lin = lambda m: types.SimpleNamespace(weight=m.weight.detach(), bias=None if m.bias is None else m.bias.detach())  # noqa: E731
        encoder = types.SimpleNamespace(zsa1=lin(enc.zsa1), zsa2=lin(enc.zsa2), zsa3=lin(enc.zsa3))
        critic = types.SimpleNamespace(**{k: getattr(c, k).detach() for k in ("q0_w", "q1_w", "q2_w", "q2_b", "q3_w", "q3_b")})
        return encoder, critic

    def _pair_min_q(self, actions, idx):
        """min(Q_2m, Q_2m+1)(s, a_m) incl. the pair prior: actions [S, B, M, d] -> [S, B, M] (weights detached)."""
        agent, critic = self.agent, self.agent.critic
        encoder, weights = self._detached_nets()
        q = eval_pair_heads_from_terms(
            encoder, weights, actions, self.zsa1[idx], self.q0_s[:, idx], self.q1_zs[:, idx],
            state_dim=agent.state_dim, zs_dim=self.args.zs_dim, dtype=self.q_dtype,
        )
        if critic.prior_coef:
            q = q + critic.prior_scale() * critic.pair_prior(self.states[idx], actions).repeat_interleave(2, -1)
        # elementwise minimum, not amin: a compiled amin backward recomputes q, the recomputation is not bitwise
        # the saved min, the tie count hits 0 and the gradient is 0 / 0 = NaN (qsd_rlsvi_v1's index NaN)
        twins = q.unflatten(-1, (self.M, 2))
        return torch.minimum(twins[..., 0], twins[..., 1])

    def _lin_objective(self, idx):
        alpha, beta, kl = self._shapes(idx)
        mu = 2.0 * alpha / (alpha + beta) - 1.0
        lin = (self.gbar[idx] * (mu - self.mu0[idx].unsqueeze(-2))).sum(-1).mean()
        kl = kl.mean()
        return lin - self.alpha_t * kl, lin, kl

    @torch.no_grad()
    def sampled_objective(self, idx, seed):
        """mean_(s, m) E_{pi_m}[min Q_pair m] - alpha KL on a fixed draw stream (common random numbers)."""
        alpha, beta, kl = self._shapes(idx)
        with torch.random.fork_rng(devices=[self.device]):
            torch.manual_seed(seed)
            native = Beta(alpha, beta, validate_args=False).sample((self.S,)).clamp(1e-6, 1.0 - 1e-6)
        return self._pair_min_q(2.0 * native - 1.0, idx).mean() - self.alpha_t * kl.mean()

    def _compute_gbar(self, alpha_t: float):
        actor = self.agent.actor
        a0, b0 = beta_shapes(self.logits0, actor.beta_head)
        mu0, std0 = beta_moments(a0, b0)
        self.mu0.copy_(mu0)
        native = Beta(a0, b0, validate_args=False).sample((self.S,)).clamp(1e-6, 1.0 - 1e-6)
        actions = (2.0 * native - 1.0).unsqueeze(-2).expand(-1, -1, self.M, -1).contiguous().requires_grad_(True)
        with torch.enable_grad():
            q = self._pair_min_q(actions, self.all_idx)  # [S, n, M], common draws across pairs
            (grad,) = torch.autograd.grad(q.sum(), actions)
        self.gbar.copy_(grad.float().mean(0))
        scaled = std0.unsqueeze(-2) * self.gbar  # sigma_j gbar_mj  [n, M, d]
        self.alpha_floor.copy_((scaled.square().sum(-1).mean() / (2.0 * self.args.index_kl_max)).sqrt())
        self.alpha_t.copy_(torch.clamp_min(self.alpha_floor, alpha_t))
        target = scaled / self.alpha_t  # Gaussian-approx optimal shift in sigma units
        common = target.mean(-2, keepdim=True)
        rms = lambda x: x.square().mean().sqrt()  # noqa: E731
        return {
            "index/tilt_target_over_std": rms(target),
            "index/tilt_target_common_over_std": rms(common),
            "index/tilt_target_diff_over_std": rms(target - common),
            "index/gbar_sigma_rms": rms(scaled),
        }

    def _step(self):
        idx = self.all_idx if self.B >= self.n else torch.randint(0, self.n, (self.B,), device=self.device)
        objective, lin, kl = self.objective_fn(idx)
        grads = torch.autograd.grad(-objective, self.params)
        for p, g in zip(self.params, grads):
            p.grad.copy_(g)
        self.opt.step()
        self.stats.copy_(torch.stack((objective, lin, kl)).detach())

    def run_steps(self):
        """--index-steps Adam steps on the current gbar / mu0 / alpha_t buffers (one captured graph per step)."""
        if not self.args.index_capture:
            for _ in range(self.args.index_steps):
                self._step()
            return
        if self.graph is None:
            self.graph = capture_steps([self._step], optimizers=[self.opt], state_tensors=[self.stats])[0]
        for _ in range(self.args.index_steps):
            self.graph.replay()

    def train(self, alpha_t: float, seed: int):
        """gbar and alpha for this rollout, then --index-steps Adam steps; reports the objective gains (device)."""
        report = self._compute_gbar(alpha_t)
        with torch.no_grad():
            lin_before = self.objective_fn(self.all_idx)[0]
            sampled_before = self.sampled_objective(self.diag_idx, seed)
        self.run_steps()
        with torch.no_grad():
            lin_after, lin_q, lin_kl = self.objective_fn(self.all_idx)
            sampled_after = self.sampled_objective(self.diag_idx, seed)
        report.update({
            "index/lin_objective": lin_after,
            "index/lin_q_term": lin_q,
            "index/lin_kl_term": lin_kl,
            "index/lin_obj_gain_per_rollout": lin_after - lin_before,
            "index/obj_gain_per_rollout": sampled_after - sampled_before,
            "index/alpha_floor": self.alpha_floor.clone(),
        })
        self.report = report
        return report

    @torch.no_grad()
    def measure(self, prefix: str):
        """Index-shift / KL diagnostics on this rollout's diagnostic subset (device tensors, no sync)."""
        actor, idx = self.agent.actor, self.diag_idx
        logits0 = self.logits0[idx]
        a_m, b_m = (x.double() for x in beta_shapes(vertex_logits(actor, self.joint[idx], logits0, self.vertices), actor.beta_head))
        a0, b0 = (x.double().unsqueeze(-2) for x in beta_shapes(logits0, actor.beta_head))
        kl = beta_kl_elementwise(a_m, b_m, a0, b0).sum(-1).clamp_min(0.0).flatten()  # [n_diag * M]
        mu_m, std_m = beta_moments(a_m, b_m)
        mu_0, std_0 = beta_moments(a0, b0)
        common = mu_m.mean(-2, keepdim=True)
        rms = lambda x: x.square().mean().sqrt()  # noqa: E731
        m = self.vertices.shape[0]
        joint = self.joint[idx]
        active = actor.index.even(joint.unsqueeze(-2).expand(-1, m, -1), self.vertices.expand(len(idx), m, m)) > 0
        return {
            f"{prefix}active_frac": active.float().mean(),
            f"{prefix}dead_unit_frac": (~active.flatten(0, 1).any(0)).float().mean(),
            f"{prefix}kl_mean": kl.mean(),
            f"{prefix}kl_p90": torch.quantile(kl, 0.9),
            f"{prefix}shift_over_std": rms((mu_m - mu_0) / std_0),
            f"{prefix}shift_common_over_std": rms((common - mu_0) / std_0),
            f"{prefix}shift_diff_over_std": rms((mu_m - common) / std_0),
            f"{prefix}std_ratio": (std_m / std_0).mean(),
        }


# =============================================================================
# HINDSIGHT TRUST over the M pair means, plus the index temperature alpha_t = a_t max(kf_B, 1)
# =============================================================================
class PairHindsightTrust(HindsightTrust):
    """speed_v1's HindsightTrust with c_cal / sigma_Delta over the M pair means Q_m = (Q_2m + Q_2m+1) / 2
    (c_cal is diagnostic only: the mean actor uses Qbar, the index head the vertices). No ens_pess."""

    def __init__(self, args):
        super().__init__(args)
        self.index_alpha = None  # Q per nat; None until the first successful hindsight update

    @staticmethod
    def _pairs(heads):
        return heads.unflatten(-1, (heads.shape[-1] // 2, 2)).mean(-1)

    @torch.no_grad()
    def update(self, actor_trainer, critic_trainer, target_sigma=None):
        if self.pending is None:
            return
        raw_obs, env_ids, old, half, new, divergences, g_hat, seed, predicted_heads, joint_div = self.pending
        self.pending = None
        states, _ = canonical_observation_pairs(raw_obs, raw_obs, env_ids, critic_trainer.obs_means, critic_trainer.obs_scales)
        terms = actor_trainer.state_terms(states)
        reference = actor_trainer.head_draw_means(states, terms, *old, seed)
        d_half = self._pairs(actor_trainer.head_draw_means(states, terms, *half, seed) - reference)
        d_full = self._pairs(actor_trainer.head_draw_means(states, terms, *new, seed) - reference)
        predicted = self._pairs(predicted_heads.double())
        sigma_delta = d_full.var(-1, unbiased=True).mean().sqrt()
        delta = predicted.mean(-1) - d_full.mean(-1)
        ccal_num = (delta - delta.mean()).square().mean().sqrt()
        ccal_den = predicted.var(-1, unbiased=True).mean().sqrt()
        scalars = torch.stack((
            d_half.mean(), d_full.mean(), divergences[0].double(), divergences[1].double(), sigma_delta, ccal_num, ccal_den,
        ))
        g_half, g_full, e_half, e_full, sigma_delta, ccal_num, ccal_den = scalars.tolist()  # the one host sync
        if not (math.isfinite(e_full) and e_full > 1.5 * e_half > 0 and math.isfinite(g_half) and math.isfinite(g_full)):
            return
        r1, rh = math.sqrt(e_full), math.sqrt(e_half)
        for history, value in zip(self.probes, (g_full / g_hat, (r1 / rh) * g_half / g_hat, r1, rh)):
            history.append(value)
        state = {} if self.kf_state is None else self.kf_state
        state["eps"] = self.epsilon
        target, self.kf_state = probe_trust_step(
            *map(np.asarray, self.probes), state,
            eps_min=self.args.trust_min_kl, eps_max=self.args.trust_max_kl, growth=self.args.trust_growth,
        )
        if self.adapt:  # mean rows only: the radius is the Kalman eps (share 1)
            self.epsilon = target
            self.args.actor_kl_target = target
            self.args.zs_distill_budget = self.base_distill_ratio * target
        decay = self.args.trust_ema
        a_t = g_hat / r1
        if math.isfinite(ccal_num) and math.isfinite(ccal_den):
            self.ccal_num = decay * self.ccal_num + (1 - decay) * ccal_num / a_t
            self.ccal_den = decay * self.ccal_den + (1 - decay) * ccal_den / a_t
            self.ccal_raw = self.ccal_num / self.ccal_den if self.ccal_den > 0 else 1.0
        kf = self.kf_state
        kf_b = float(kf["mu"][1])
        if math.isfinite(a_t) and a_t > 0 and math.isfinite(kf_b):
            self.index_alpha = a_t * max(kf_b, 1.0)
        z1, z2 = self.probes[0][-1], self.probes[1][-1]
        a_two_point = (r1 * z2 - rh * z1) / (r1 - rh)
        self.a2_ema = decay * self.a2_ema + (1 - decay) * a_two_point
        self.a2_weight = decay * self.a2_weight + (1 - decay)
        self.slope = float(kf["mu"][0]) if self.adapt else self.a2_ema / self.a2_weight
        self.pess_updates += 1
        self.report = {
            "trust/g_hat": g_hat,
            "trust/g_real": g_full,
            "trust/g_real_half": g_half,
            "trust/rho": g_full / g_hat,
            "trust/kf_A": float(kf["mu"][0]),
            "trust/kf_B": kf_b,
            "trust/kf_sB": math.sqrt(float(kf["P"][1, 1])),
            "trust/kf_qA": float(kf["Q"][0, 0]),
            "trust/kf_qB": float(kf["Q"][1, 1]),
            "trust/kf_raw_eps": kf["raw_eps"],
            "trust/kf_nis": kf["nis"],
            "trust/round_kl": e_full,
            "trust/half_kl": e_half,
            "trust/sigma_delta": sigma_delta,
            "trust/sigma_delta_ratio": sigma_delta / g_hat,
            "trust/one_minus_kfA": 1.0 - self.slope,
            "trust/a_two_point": a_two_point,
            "trust/a_t": a_t,
            "trust/mean_div_share": 1.0,  # mean rows only: share is 1 by construction
            "trust/mean_div_share_ema": 1.0,
            "trust/joint_div": joint_div,
            "trust/epsilon": self.epsilon,
            "calib/c_cal_raw": self.ccal_raw,
            "calib/c_cal": self.c_cal,
            "calib/ens_sigma_rms": ccal_den,
            "calib/gain_err_rms_centered": ccal_num,
            "index/alpha_t": math.nan if self.index_alpha is None else self.index_alpha,
        }


# =============================================================================
# POSTERIOR DIAGNOSTICS (subsampled, device tensors only)
# =============================================================================
@torch.no_grad()
def posterior_diagnostics(agent: RlsviAgent, trainer: FastRlsviCritic, critic_obs, critic_next_obs, sel, *, samples, q_dtype):
    """voi_bonus = mean_m[minQ^targ_m(s', a'_m) - minQ^targ_m(s', a'_0)] (target nets, a' ~ the current laws), and
    pair_grad_cos = mean over states and pairs m < m' of cos(sigma_0 . grad_a Q_m, sigma_0 . grad_a Q_m') at
    pi_0's mean action (current critic, fixed encoder, priors included)."""
    M, sd, zd = agent.pairs, agent.state_dim, trainer.z_dim
    vertices = trainer.vertices
    s_next = critic_next_obs[sel]
    joint, logits0 = actor_features(agent, s_next)
    a_m, b_m = beta_shapes(vertex_logits(agent.actor, joint, logits0, vertices), agent.actor.beta_head)
    a_0, b_0 = beta_shapes(logits0, agent.actor.beta_head)
    act_m = 2.0 * Beta(a_m, b_m, validate_args=False).sample((samples,)).clamp(1e-6, 1.0 - 1e-6) - 1.0
    act_0 = 2.0 * Beta(a_0, b_0, validate_args=False).sample((samples,)).clamp(1e-6, 1.0 - 1e-6) - 1.0
    enc_t, crit_t = agent.fixed_encoder_target, agent.critic_target
    _, zsa1, q0_s, q1_zs = precompute_ensemble_state_terms(enc_t, crit_t, s_next, dtype=q_dtype)
    q_m = eval_pair_heads_from_terms(enc_t, crit_t, act_m, zsa1, q0_s, q1_zs, state_dim=sd, zs_dim=zd, dtype=q_dtype)
    q_0 = eval_heads_from_terms(enc_t, crit_t, act_0, zsa1, q0_s, q1_zs, state_dim=sd, zs_dim=zd, dtype=q_dtype)
    if crit_t.prior_coef:
        q_m = q_m + crit_t.prior_scale() * crit_t.pair_prior(s_next, act_m).repeat_interleave(2, -1)
        q_0 = q_0 + crit_t.prior_scale() * crit_t.prior(s_next, act_0)
    voi = (q_m.unflatten(-1, (M, 2)).amin(-1) - q_0.unflatten(-1, (M, 2)).amin(-1)).mean()

    s = critic_obs[sel]
    joint, logits0 = actor_features(agent, s)
    mu_0, std_0 = beta_moments(*beta_shapes(logits0, agent.actor.beta_head))
    _, zsa1, q0_s, q1_zs = precompute_ensemble_state_terms(agent.fixed_encoder, agent.critic, s, dtype=torch.float32)
    with torch.enable_grad():
        action = mu_0.clamp(-1.0 + 1e-6, 1.0 - 1e-6).detach().requires_grad_(True)
        q = eval_heads_from_terms(agent.fixed_encoder, agent.critic, action.unsqueeze(0), zsa1, q0_s, q1_zs,
                                  state_dim=sd, zs_dim=zd, dtype=torch.float32)[0]
        if agent.critic.prior_coef:
            q = q + agent.critic.prior_scale() * agent.critic.prior(s, action)
        q_pairs = q.unflatten(-1, (M, 2)).mean(-1)  # [n, M]
        grads = torch.stack([torch.autograd.grad(q_pairs[:, m].sum(), action, retain_graph=m < M - 1)[0] for m in range(M)])
    g = F.normalize(grads * std_0, dim=-1)  # [M, n, d]
    cos = torch.einsum("mnd,knd->nmk", g, g)
    off = ~torch.eye(M, dtype=torch.bool, device=cos.device)
    return {"critic/voi_bonus": voi, "calib/pair_grad_cos": cos[:, off].mean()}


@torch.no_grad()
def mc_calibration(agent: RlsviAgent, critic_obs, native_actions, raw_rewards, terminations, truncations, groups, *,
                   gamma, horizon, num_steps, num_envs, zs_dim):
    """Q minus the realized discounted return per behavior group: rows t < T - horizon whose env has no episode
    end in [t, T) (G_t = sum_{t' >= t} gamma^(t'-t) r_t' misses <= gamma^horizon of the tail). Pair-m envs use the
    pair mean (Q_2m + Q_2m+1) / 2 incl. the prior, control envs Qbar. groups: [E] long, -1 = control."""
    T, E, M = num_steps, num_envs, agent.pairs
    rows = T - horizon
    device = critic_obs.device
    r = raw_rewards.reshape(T, E).double()
    done = (terminations.reshape(T, E).float() + truncations.reshape(T, E).float()) > 0
    disc = gamma ** torch.arange(T, device=device, dtype=torch.float64)
    tail = (disc[:, None] * r).flip(0).cumsum(0).flip(0)
    returns = (tail[:rows] / disc[:rows, None]).float()  # [rows, E]
    valid = done.int().flip(0).cumsum(0).flip(0)[:rows] == 0
    states = critic_obs.view(T, E, -1)[:rows].reshape(rows * E, -1)
    actions = (2.0 * native_actions.view(T, E, -1)[:rows] - 1.0).reshape(rows * E, -1)
    critic = agent.critic
    _, zsa1, q0_s, q1_zs = precompute_ensemble_state_terms(agent.fixed_encoder, critic, states, dtype=torch.float32)
    q = eval_heads_from_terms(agent.fixed_encoder, critic, actions.unsqueeze(0), zsa1, q0_s, q1_zs,
                              state_dim=agent.state_dim, zs_dim=zs_dim, dtype=torch.float32)[0]
    if critic.prior_coef:
        q = q + critic.prior_scale() * critic.prior(states, actions)
    pairs = q.unflatten(-1, (M, 2)).mean(-1).view(rows, E, M)
    own = torch.where(groups[None, :, None] >= 0, pairs.gather(-1, groups.clamp_min(0)[None, :, None].expand(rows, E, 1)),
                      pairs.mean(-1, keepdim=True))[..., 0]  # [rows, E]
    err = (own - returns) * valid
    out = {}
    for g, name in [(-1, "control")] + [(m, f"pair{m}") for m in range(M)]:
        mask = (groups == g)[None, :] & valid
        count = mask.sum()
        out[f"calib/q_minus_mc_{name}"] = torch.where(count > 0, (err * mask).sum() / count.clamp_min(1), torch.nan)
        if g == -1:
            out["calib/mc_return_control"] = torch.where(count > 0, (returns * mask).sum() / count.clamp_min(1), torch.nan)
    out["calib/mc_rows"] = valid.sum().float()
    return out


def validate_rlsvi_args(args):
    if args.estimator != "pathwise_fisher":
        raise ValueError("qsd_rlsvi_v3 implements the pathwise_fisher estimator only")
    if args.ensemble_heads < 4 or args.ensemble_heads % 2:
        raise ValueError("ensemble_heads must be even and >= 4 (M = K / 2 twin pairs)")
    if args.indexed:
        raise ValueError("--indexed is speed_v1's joint-row actor; qsd_rlsvi_v3 trains the index head separately")
    if args.rank_credit:
        raise ValueError("rank_credit is not defined for per-pair targets")
    if not (0 < args.trust_min_kl <= args.actor_kl_target <= args.trust_max_kl and args.trust_growth >= 1.0):
        raise ValueError("need 0 < trust_min_kl <= actor_kl_target <= trust_max_kl and trust_growth >= 1")
    if not args.critic_feature_cache or args.next_policy_samples < 1:
        raise ValueError("per-pair targets need cached features and next_policy_samples >= 1")
    if args.batch_size % args.fisher_chunks != 0:
        raise ValueError("batch_size must be divisible by fisher_chunks")
    if not (args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4"):
        raise ValueError("the fixed-vertex behavior runs in the fused C rollout (HalfCheetah-v4 only)")
    if not (0 <= args.control_envs < args.num_envs) or (args.control_envs and args.num_envs % args.control_envs):
        raise ValueError("need 0 <= control_envs < num_envs with control_envs dividing num_envs")
    if not (1 <= args.index_batch <= args.batch_size and args.index_samples >= 1 and args.index_steps >= 0):
        raise ValueError("need 1 <= index_batch <= batch_size, index_samples >= 1, index_steps >= 0")
    if not (args.index_kl_max > 0 and 1 <= args.calib_horizon < args.num_steps and args.prior_coef >= 0):
        raise ValueError("need index_kl_max > 0, 1 <= calib_horizon < num_steps, prior_coef >= 0")
    return args


def main():
    args = validate_rlsvi_args(_base_validate_args(tyro.cli(Args)))
    if args.rollout_threads <= 0:
        args.rollout_threads = resolve_rollout_threads(args.num_envs)
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="high" if not args.torch_deterministic else "highest",
        allow_tf32=not args.torch_deterministic,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and at least one full rollout")

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs") / run_name
    print(f"start {run_name}: {args.num_iterations} iterations", flush=True)
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {number: signal.signal(number, request_stop) for number in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for number, handler in previous_handlers.items():
            resources.callback(signal.signal, number, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        if not hasattr(envs, "_models"):
            raise ValueError("the fixed-vertex fused rollout needs the native MuJoCo vector env")
        agent = RlsviAgent(envs, args).to(device)
        M = agent.pairs
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = FastRlsviCritic(agent, buffer, args, device)
        actor_trainer = MeanRowActor(agent, args, device)
        index_trainer = IndexTrainer(agent, args, device)
        trust = PairHindsightTrust(args)
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        diagnostic_generator = torch.Generator(device=device).manual_seed(args.seed + 7919)
        zero = torch.zeros((), device=device)

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        host_actor = FastZsHostActor(
            agent.actor, agent.actor_encoder, args.num_envs, low, high,
            beta_head=args.beta_head, seed=args.seed, num_threads=args.host_actor_threads,
        )
        resources.callback(host_actor.close)

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device,
            store_transition_observations=True, non_blocking=args.non_blocking_transfers,
            fields={
                "observations": obs_shape, "native_actions": (d,), "behavior_alpha": (d,), "behavior_beta": (d,),
                "raw_observations": obs_shape, "raw_next": obs_shape, "raw_rewards": (1,), "env_ids": (1,),
            },
        )
        resources.callback(transfer.close)
        obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            # The index head's output weight starts at zero: the warmup's base-actor draws are every group's law.
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm,
                act_fn=lambda obs: host_actor.act(obs)[1].reshape((args.num_envs,) + agent.action_shape),
                horizon=horizon, phase_offsets=phases, seed=args.seed,
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        assignment = env_vertex_assignment(args.num_envs, args.control_envs, M)
        vertices_np = pair_vertices(M, device="cpu").numpy()
        fixed_z = np.zeros((args.num_envs, M), dtype=np.float32)
        fixed_z[assignment >= 0] = vertices_np[assignment[assignment >= 0]]
        writer.add_text("env_vertex_assignment", ",".join(map(str, assignment.tolist())))
        groups_t = torch.as_tensor(assignment, device=device)
        fused_rollout = FusedCheetahRolloutIndexed(
            envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer,
            next_obs_np, suppress, low, high,
            beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
            heads=M, index_width=args.index_width, z_seed=args.seed + 31, fixed_z=fixed_z,
            index_norm=args.index_norm,
        )
        resources.callback(fused_rollout.close)

        interval_start, interval_step = time.perf_counter(), global_step
        steps_per_round = args.critic_updates_per_rollout // args.num_rounds
        group_names = ["control"] + [f"vertex{m}" for m in range(M)]

        @torch.no_grad()
        def trust_record(rnd, b_obs, b_critic_obs, batch):
            """speed_v1's: the accepted last-round move's old/half/new mean-head laws, G_hat and its draw seed."""
            policy_obs = b_critic_obs if rnd else b_obs
            current = tuple(p.detach().clone() for p in actor_trainer.parameters)
            points = []
            for weight in (0.0, 0.5, 1.0):
                for parameter, base, moved in zip(actor_trainer.parameters, actor_trainer.rollback_weights, current):
                    parameter.copy_(torch.lerp(base, moved, weight))
                points.append(tuple(x.clone() for x in policy_statistics(policy_obs)))
            for parameter, moved in zip(actor_trainer.parameters, current):
                parameter.copy_(moved)
            seed = args.seed + 1700003 + 1009 * (actor_trainer.burst_number - 1)
            trust.record(
                batch.fields["raw_observations"].flatten(0, 1).clone(),
                batch.fields["env_ids"].flatten(0, 1).clone(),
                *points,
                actor_trainer.last_report.get("estimated_q_gain", math.nan),
                seed,
                actor_trainer.predicted_head_gains(points[0], points[2], seed),
                actor_trainer.last_report.get("joint_kl", math.nan),
            )

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            with timer.span("rollout", use_cuda=False):
                fused_rollout.refresh_weights()
            with timer.span("env", use_cuda=False):
                n_eps, ep_steps, ep_envs, ep_rets, ep_lens = fused_rollout.run(args.num_steps)
            base_step = global_step
            global_step += args.num_steps * args.num_envs
            group_returns = [[] for _ in group_names]
            for k in range(n_eps):
                ep_gstep = base_step + (int(ep_steps[k]) + 1) * args.num_envs
                val = float(ep_rets[k])
                group = int(assignment[int(ep_envs[k])]) + 1
                group_returns[group].append(val)
                if group == 0:  # the headline (score_runs / autocull) judges pi_0
                    writer.add_scalar("charts/episodic_return", val, ep_gstep)
                writer.add_scalar("charts/episodic_return_all", val, ep_gstep)
                writer.add_scalar(f"charts/episodic_return_{group_names[group]}", val, ep_gstep)
                writer.add_scalar("charts/episodic_length", float(ep_lens[k]), ep_gstep)
                print(f"global_step={ep_gstep}, episodic_return={val}, group={group_names[group]}")
            vertex_returns = [v for g in group_returns[1:] for v in g]
            if vertex_returns:
                writer.add_scalar("charts/episodic_return_vertex_mean", float(np.mean(vertex_returns)), global_step)

            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1).clone()
                b_native = batch.fields["native_actions"].flatten(0, 1).clone()
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                trainer.set_normalizers(obs_norm, rew_norm)
                b_critic_obs, b_critic_next_obs = canonical_observation_pairs(
                    batch.fields["raw_observations"].flatten(0, 1), batch.fields["raw_next"].flatten(0, 1),
                    batch.fields["env_ids"].flatten(0, 1), trainer.obs_means, trainer.obs_scales,
                )
                b_values, next_values = fast_diagnostic_values_ens(
                    agent, actor_trainer.q_diag_fn, actor_trainer.diag_chunk, b_obs, b_critic_obs,
                    batch.transition_observations.flatten(0, 1), b_critic_next_obs,
                    batch.terminations, batch.truncations,
                    baseline_samples=args.baseline_samples, dtype=actor_trainer.q_dtype,
                )
                reward_scale_snapshot = torch.as_tensor(np.sqrt(rew_norm.variances + rew_norm.epsilon), device=device, dtype=torch.float32)
                b_gae_values, b_gae_next_values, b_gae_rewards, _, _ = normalized_gae_inputs(
                    b_values, next_values, batch.fields["raw_rewards"], batch.fields["env_ids"], reward_scale_snapshot
                )
                _, returns = gae_fn(
                    b_gae_rewards.view(args.num_steps, args.num_envs), b_gae_values.view(args.num_steps, args.num_envs),
                    batch.terminations, batch.truncations, b_gae_next_values.view(args.num_steps, args.num_envs),
                    args.gamma, args.gae_lambda,
                )
                b_returns = returns.flatten().clone()
                buffer.add(batch.fields, batch.terminations, batch.truncations)
                trainer.add_bootstrap(buffer.last_slot_start, args.batch_size)
            if stopping["signal"] is not None:
                break

            with torch.no_grad():  # behavior (12 vertex envs, 4 control) vs the mean head at the same pre-update weights
                behavior_kl_from_mean = exact_beta_kl_dimensions(b_alpha, b_beta, *policy_statistics(b_obs)).sum(-1).mean()
            actor_ready = trainer.updates > 0
            total_actor_updates = 0
            total_round_kl = 0.0
            round_kls = [0.0] * args.num_rounds
            round_gains = [0.0] * args.num_rounds
            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True, refresh_norm=(rnd == 0))
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    last_round = rnd == args.num_rounds - 1
                    if last_round:
                        trust.update(actor_trainer, trainer)
                    if actor_ready:
                        actor_trainer.c_cal = trust.c_cal
                        policy_obs = b_critic_obs if rnd else b_obs
                        with torch.no_grad():  # anchor: pi_0's own pre-step law (12 envs acted at z != 0)
                            r_alpha, r_beta = (x.clone() for x in policy_statistics(policy_obs))
                            r_logprobs = (Beta(r_alpha, r_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale).sum(-1)
                        acc = actor_trainer.train_rollout(
                            policy_obs, b_native, r_logprobs, critic_observations=b_critic_obs,
                            old_alpha=r_alpha, old_beta=r_beta, encoder_version=trainer.target_version,
                            skip_distill=rnd > 0,
                        )
                        total_actor_updates += acc
                        if last_round and acc:
                            trust_record(rnd, b_obs, b_critic_obs, batch)
                        r_kl = actor_trainer.last_report.get("joint_kl", 0.0)
                        total_round_kl += r_kl
                        round_kls[rnd] = r_kl
                        round_gains[rnd] = actor_trainer.last_report.get("estimated_q_gain", 0.0)

            with timer.span("index"):
                index_trainer.prepare(b_critic_obs, b_critic_obs)
                index_pre = index_trainer.measure("index/pre_")
                index_trained = actor_ready and trust.index_alpha is not None and args.index_steps > 0
                index_report = {}
                if index_trained:
                    index_report = index_trainer.train(trust.index_alpha, args.seed + 7000003 + iteration)

            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta).sum()
                total_conc = alpha + beta
                physical_std = 2.0 * (alpha * beta / (total_conc.square() * (total_conc + 1.0))).sqrt()
                selection = b_obs[:: max(1, args.batch_size // 1024)]
                latent = agent.encoder.zs(selection.bfloat16()).float()
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent - latent.mean(0)
                gram = centered.T @ centered / max(1, latent.shape[0] - 1)
                latent_rank = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
                eff_p = buffer.eff_priority[: buffer.size]
                priority_ess = eff_p.sum().square() / eff_p.square().sum().clamp_min(1e-12)
                sel = torch.randperm(args.batch_size, device=device, generator=diagnostic_generator)[: args.diag_states]
                posterior = posterior_diagnostics(
                    agent, trainer, b_critic_obs, b_critic_next_obs, sel,
                    samples=args.next_policy_samples, q_dtype=actor_trainer.q_dtype,
                )
                index_stats = index_trainer.stats if index_trained else torch.full((3,), math.nan, device=device)
                calibration = mc_calibration(
                    agent, b_critic_obs, b_native, batch.fields["raw_rewards"], batch.terminations, batch.truncations,
                    groups_t, gamma=args.gamma, horizon=args.calib_horizon, num_steps=args.num_steps,
                    num_envs=args.num_envs, zs_dim=args.zs_dim,
                )
                logged = gather_metrics({
                    "policy/behavior_kl_from_mean": behavior_kl_from_mean,
                    **{f"critic/{name}": value for name, value in zip(trainer.metric_names, critic_metrics_acc)},
                    **posterior,
                    **index_pre,
                    **index_trainer.measure("index/"),
                    "index/objective": index_stats[0],
                    "index/q_min_mean": index_stats[1],
                    "index/kl_objective": index_stats[2],
                    "index/alpha_t_used": index_trainer.alpha_t,
                    **index_report,
                    **calibration,
                    "losses/entropy": (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean(),
                    "losses/post_update_kl": post_kl,
                    "losses/explained_variance": explained_variance(b_gae_values, b_returns),
                    "policy/std_mean": physical_std.mean(),
                    "policy/concentration_mean": total_conc.mean(),
                    "sale/latent_participation_rank": latent_rank,
                    "sale/fixed_encoder_lag": (latent - fixed_latent).square().mean(),
                    "sale/actor_encoder_lag": (fixed_latent - actor_latent).square().mean(),
                    "history/k0_mass_fraction": buffer.k0_mass_fraction(),
                    "history/priority_ess": priority_ess,
                    "critic/boot_weight_mean": trainer.boot_w[: buffer.size].mean() if buffer.size else zero,
                })
            for name, value in logged.items():
                if name in ("index/objective", "index/q_min_mean", "index/kl_objective") or name.startswith("calib/q_minus_mc_") \
                        or name == "calib/mc_return_control":
                    if not np.isfinite(value):
                        continue
                elif name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("index/trained", float(index_trained), global_step)
            writer.add_scalar("trust/eps", args.actor_kl_target, global_step)
            writer.add_scalar("trust/zs_distill_budget", args.zs_distill_budget, global_step)
            for name, value in trust.report.items():
                if math.isfinite(value):
                    writer.add_scalar(name, value, global_step)
            trust.report = {}
            writer.add_scalar("training/actor_updates", total_actor_updates, global_step)
            writer.add_scalar("training/total_round_kl", total_round_kl, global_step)
            for rnd in range(min(args.num_rounds, 3)):
                writer.add_scalar(f"actor_trust/r{rnd + 1}_kl", round_kls[rnd], global_step)
                writer.add_scalar(f"actor_trust/r{rnd + 1}_gain", round_gains[rnd], global_step)
            writer.add_scalar("actor/zs_distill_tau", actor_trainer._last_distill_tau, global_step)
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            for name, value in actor_trainer.zs_report.items():
                if math.isfinite(value):
                    writer.add_scalar(f"actor/{name}", value, global_step)
            for name, value in actor_trainer.last_report.items():
                if isinstance(value, (float, int)) and math.isfinite(value):
                    writer.add_scalar(f"actor_trust/{name}", value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", global_step / (now - start_time), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (now - start_time))}", flush=True)
            interval_start, interval_step = time.perf_counter(), global_step


if __name__ == "__main__":
    main()
