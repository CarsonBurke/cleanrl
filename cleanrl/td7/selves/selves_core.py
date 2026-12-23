"""Fast GPU core for the `td7_selves` research program (v4+).

Provides shared, modular building blocks engineered for high RTX 5090 throughput,
exact O(d) rotational equivariance, clean multi-self decoupling, and zero privilege assumptions:

- `HierarchicalLAPBuffer`: exact O(sqrt(N)) 2-level block-sum GPU LAP priority buffer
  (CUDA-graph safe, zero host syncs, zero float/duplicate-index drift).
- `OnlineSPDWhitener` + `HostWhitener`: exact O(d)-equivariant SPD trust-region
  log-Euclidean EMA whitener (via symmetric `eigh`, guaranteeing singular values of
  `M = W_new @ W_old^{-1}` in `[exp(-0.5*delta_max), exp(+0.5*delta_max)]`) returning
  `(M, d_shift)` for exact Matrix PopArt.
- `apply_matrix_popart_`: exact in-place Matrix PopArt for `nn.Linear` and `EnsembleLinear`
  output heads, with optional survival-horizon `h_idx` affine shift preservation.
- `ObsEncoder` + `HostObsEncoder`: privilege-free observation lifts (`raw`, `sincos_pitch`,
  `perdim_fourier`, `rotinv_fourier`, `zca`, `zca_fourier`), with `.fourier_parameters()` /
  `.non_fourier_parameters()` separation.
- `Encoder`, `Actor`, `TwinCritic`, `EnsembleLinear`, `EnsembleActor`, `EnsembleCritic`:
  fused `baddbmm` networks for K=1..8 decoupled selves, optional `isotropic_init` on layer-0
  (`N(0, 1/fan_in)`, zero bias) for O(d)-equivariant init, and 1-kernel coalesced Triton
  `Encoder.zs_fast` inference for frozen target encoders (`hdim == zs_dim == 256`).
- `HostPolicy`, `HostEnsemblePolicy`, `HostGPIPolicy`: single-D2H-refresh NumPy mirrors
  with fast 1D single-step and 2D batched paths.
- `StationaryFeatureScaler`, `PerComponentTargetBounds`, `RadialTargetBounds`,
  `RewardOrthogonalizer`, `project_orthogonal_to_reward`: stationary target normalization,
  per-component and O(d)-invariant radial value clipping, and basis-invariant reward
  orthogonalization.
- `policy_side_gpi`, `evaluate_policy_side_gpi`: exact Policy-Side GPI over K decoupled
  selves without `become` switching bias.
- `MultiStepGraphRunner`: multi-step CUDA graph capture and burst execution preserving
  exact `policy_freq` and `target_update_rate` schedules (and restoring target modules
  after warmup).
"""

from __future__ import annotations

import math
from typing import Callable, NamedTuple, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cleanrl.shared.graph_step import ReplayWindow, capture_steps

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


# Log-std bounds of the state-dependent Gaussian: sigma in [~6.7e-3, 1] for actions in [-1, 1].
LOG_STD_MIN = -5.0
LOG_STD_MAX = 0.0

OBS_MODES = ("raw", "sincos_pitch", "perdim_fourier", "rotinv_fourier", "zca", "zca_fourier", "drift_fourier")


# ---------------------------------------------------------------------------
# Basic math & orthogonal utilities
# ---------------------------------------------------------------------------
def avg_l1_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symlog_np(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def radial_soft_clip(x: torch.Tensor, r_max: float) -> torch.Tensor:
    """Smooth O(d)-equivariant radial soft-clip: `x * (r_max * tanh(||x|| / r_max) / ||x||)`."""
    r = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    r_safe = r.clamp(min=1e-6)
    scale = torch.where(r > 1e-6, (r_max * torch.tanh(r_safe / r_max)) / r_safe, torch.ones_like(r))
    return x * scale


def radial_soft_clip_np(x: np.ndarray, r_max: float) -> np.ndarray:
    r = np.linalg.norm(x, axis=-1, keepdims=True)
    r_safe = np.maximum(r, 1e-6)
    scale = np.where(r > 1e-6, (r_max * np.tanh(r_safe / r_max)) / r_safe, 1.0)
    return (x * scale).astype(np.float32, copy=False)


def lap_huber(td_loss: torch.Tensor, min_priority: float = 1.0) -> torch.Tensor:
    return torch.where(td_loss < min_priority, 0.5 * td_loss.pow(2), min_priority * td_loss).sum(1).mean()


def expand_self_wants(wants: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Expand per-self constant wants `(K, W)` to `(K, B, W)` without B==K ambiguity."""
    if wants.ndim != 2:
        raise ValueError(f"Expected (K, W), got {tuple(wants.shape)}")
    return wants.unsqueeze(1).expand(-1, batch_size, -1)


def expand_self_wants_np(wants: np.ndarray, batch_size: int) -> np.ndarray:
    """NumPy twin of `expand_self_wants`: `(K, W)` -> `(K, B, W)`."""
    w = np.asarray(wants, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected (K, W), got {tuple(w.shape)}")
    return np.broadcast_to(w[:, None, :], (w.shape[0], batch_size, w.shape[1]))


def judge(psi: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """Dot successor features ``psi`` with want vector(s) ``want``.

    Unambiguous shape convention (safe even when ``B == K``):
      - ``psi`` `(B, C, D)`, ``want`` `(B, D)` -> `(B, C)`
      - ``psi`` `(K, B, C, D)`:
          - ``want`` `(D,)` -> broadcast across `(K, B)` -> `(K, B, C)`
          - ``want`` `(B, D)` -> per-row want broadcast across `K` -> `(K, B, C)`
          - ``want`` `(K, B, D)` -> per-self per-row want -> `(K, B, C)`
        (For per-self constant wants `(K, D)`, pass `expand_self_wants(wants, B)`.)
    """
    if psi.ndim == 3:
        if want.ndim == 1:
            return (psi * want.view(1, 1, -1)).sum(-1)
        if want.ndim == 2:
            return torch.bmm(psi, want.unsqueeze(2)).squeeze(2)
    elif psi.ndim == 4:
        if want.ndim == 1:
            return (psi * want.view(1, 1, 1, -1)).sum(-1)
        if want.ndim == 2:
            if want.shape[0] != psi.shape[1]:
                raise ValueError(
                    f"2D want for 4D psi must have shape (B={psi.shape[1]}, D={psi.shape[3]}), "
                    f"got {tuple(want.shape)}; use expand_self_wants(wants, B) for per-self (K, D) wants"
                )
            return (psi * want[None, :, None, :]).sum(-1)
        if want.ndim == 3:
            return (psi * want.unsqueeze(2)).sum(-1)
    raise ValueError(f"Unsupported shapes for judge: psi={tuple(psi.shape)}, want={tuple(want.shape)}")


def make_orthogonal_matrix(dim: int, seed: int, dtype: np.dtype = np.float32) -> np.ndarray:
    """Draw an exact Haar-distributed orthogonal matrix Q in O(dim) (Q @ Q.T == I)."""
    rng = np.random.default_rng(int(seed))
    mat = rng.standard_normal((dim, dim), dtype=np.float64)
    q, r = np.linalg.qr(mat)
    diag_sign = np.sign(np.diag(r))
    diag_sign[diag_sign == 0.0] = 1.0
    q = q * diag_sign[None, :]
    return np.ascontiguousarray(q, dtype=dtype)


def _haar_orthogonal_rows(n_rows: int, dim: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Stack Haar-random orthogonal blocks of shape (dim, dim) to produce (n_rows, dim) unit rows."""
    blocks = []
    remaining = n_rows
    while remaining > 0:
        g = torch.randn((dim, dim), dtype=torch.float64, generator=generator)
        q, r = torch.linalg.qr(g)
        s = torch.sign(torch.diag(r))
        s = torch.where(s == 0.0, torch.ones_like(s), s)
        q = q * s.unsqueeze(0)
        take = min(remaining, dim)
        blocks.append(q[:take])
        remaining -= take
    return torch.cat(blocks, dim=0).to(torch.float32)


def _init_linear_isotropic_(layer: nn.Linear, fan_in: Optional[int] = None) -> None:
    d_in = int(layer.in_features if fan_in is None else fan_in)
    nn.init.normal_(layer.weight, mean=0.0, std=d_in**-0.5)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def _next_pow2(n: int) -> int:
    return 1 << max(0, (n - 1).bit_length())


# ---------------------------------------------------------------------------
# 1. Exact O(sqrt(N)) 2-level hierarchical block-sum GPU LAP priority buffer
# ---------------------------------------------------------------------------
if _HAS_TRITON:

    @triton.jit
    def _lap_block_prefix_kernel(
        block_sums_ptr,
        last_block_ptr,
        b_csum_ptr,
        b_total_ptr,
        NUM_BLOCKS_PAD: tl.constexpr,
    ):
        last_block = tl.load(last_block_ptr)
        offs_b = tl.arange(0, NUM_BLOCKS_PAD)
        b_mask = offs_b <= last_block
        b_vals = tl.load(block_sums_ptr + offs_b, mask=b_mask, other=0.0)
        b_csum = tl.cumsum(b_vals, axis=0)
        total = tl.max(b_csum, axis=0)
        tl.store(b_csum_ptr + offs_b, b_csum)
        tl.store(b_total_ptr, total)

    @triton.jit
    def _lap_sample_2lvl_kernel(
        b_csum_ptr,
        b_total_ptr,
        priorities_ptr,
        u1_ptr,
        u2_ptr,
        last_ptr,
        last_block_ptr,
        out_ind_ptr,
        BLOCK_SIZE: tl.constexpr,
        NUM_BLOCKS_PAD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        last = tl.load(last_ptr)
        last_block = tl.load(last_block_ptr)
        total = tl.load(b_total_ptr)

        offs_b = tl.arange(0, NUM_BLOCKS_PAD)
        b_mask = offs_b <= last_block
        b_csum = tl.load(b_csum_ptr + offs_b, mask=b_mask, other=1e38)

        u1 = tl.load(u1_ptr + pid) * total
        b_idx = tl.sum((b_csum <= u1).to(tl.int32) * b_mask.to(tl.int32), axis=0)
        b_idx = tl.minimum(b_idx, last_block)

        offs_i = tl.arange(0, BLOCK_SIZE)
        row_vals = tl.load(priorities_ptr + b_idx * BLOCK_SIZE + offs_i)
        r_csum = tl.cumsum(row_vals, axis=0)
        r_total = tl.max(r_csum, axis=0)

        u2 = tl.load(u2_ptr + pid) * r_total
        in_idx = tl.sum((r_csum <= u2).to(tl.int32), axis=0)
        in_idx = tl.minimum(in_idx, BLOCK_SIZE - 1)

        ind = tl.minimum(b_idx * BLOCK_SIZE + in_idx, last)
        tl.store(out_ind_ptr + pid, ind)

    @triton.jit
    def _lap_recompute_blocks_kernel(
        priorities_ptr,
        ind_ptr,
        block_sums_ptr,
        block_maxs_ptr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        ind = tl.load(ind_ptr + pid)
        b_idx = ind // BLOCK_SIZE
        offs = tl.arange(0, BLOCK_SIZE)
        row = tl.load(priorities_ptr + b_idx * BLOCK_SIZE + offs)
        tl.store(block_sums_ptr + b_idx, tl.sum(row, axis=0))
        tl.store(block_maxs_ptr + b_idx, tl.max(row, axis=0))

    @triton.jit
    def _triton_elu(x):
        return tl.where(x > 0.0, x, tl.exp(tl.minimum(x, 0.0)) - 1.0)

    @triton.jit
    def _matmul_256_256_t(h0, h1, h2, h3, wt_ptr, b_ptr, BLOCK_M: tl.constexpr):
        offs = tl.arange(0, 64)
        y0 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
        y1 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
        y2 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
        y3 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)

        y0 = tl.dot(h0, tl.load(wt_ptr + (0 + offs)[:, None] * 256 + (0 + offs)[None, :]), acc=y0, input_precision="tf32")
        y1 = tl.dot(h0, tl.load(wt_ptr + (0 + offs)[:, None] * 256 + (64 + offs)[None, :]), acc=y1, input_precision="tf32")
        y2 = tl.dot(h0, tl.load(wt_ptr + (0 + offs)[:, None] * 256 + (128 + offs)[None, :]), acc=y2, input_precision="tf32")
        y3 = tl.dot(h0, tl.load(wt_ptr + (0 + offs)[:, None] * 256 + (192 + offs)[None, :]), acc=y3, input_precision="tf32")

        y0 = tl.dot(h1, tl.load(wt_ptr + (64 + offs)[:, None] * 256 + (0 + offs)[None, :]), acc=y0, input_precision="tf32")
        y1 = tl.dot(h1, tl.load(wt_ptr + (64 + offs)[:, None] * 256 + (64 + offs)[None, :]), acc=y1, input_precision="tf32")
        y2 = tl.dot(h1, tl.load(wt_ptr + (64 + offs)[:, None] * 256 + (128 + offs)[None, :]), acc=y2, input_precision="tf32")
        y3 = tl.dot(h1, tl.load(wt_ptr + (64 + offs)[:, None] * 256 + (192 + offs)[None, :]), acc=y3, input_precision="tf32")

        y0 = tl.dot(h2, tl.load(wt_ptr + (128 + offs)[:, None] * 256 + (0 + offs)[None, :]), acc=y0, input_precision="tf32")
        y1 = tl.dot(h2, tl.load(wt_ptr + (128 + offs)[:, None] * 256 + (64 + offs)[None, :]), acc=y1, input_precision="tf32")
        y2 = tl.dot(h2, tl.load(wt_ptr + (128 + offs)[:, None] * 256 + (128 + offs)[None, :]), acc=y2, input_precision="tf32")
        y3 = tl.dot(h2, tl.load(wt_ptr + (128 + offs)[:, None] * 256 + (192 + offs)[None, :]), acc=y3, input_precision="tf32")

        y0 = tl.dot(h3, tl.load(wt_ptr + (192 + offs)[:, None] * 256 + (0 + offs)[None, :]), acc=y0, input_precision="tf32")
        y1 = tl.dot(h3, tl.load(wt_ptr + (192 + offs)[:, None] * 256 + (64 + offs)[None, :]), acc=y1, input_precision="tf32")
        y2 = tl.dot(h3, tl.load(wt_ptr + (192 + offs)[:, None] * 256 + (128 + offs)[None, :]), acc=y2, input_precision="tf32")
        y3 = tl.dot(h3, tl.load(wt_ptr + (192 + offs)[:, None] * 256 + (192 + offs)[None, :]), acc=y3, input_precision="tf32")

        return (
            y0 + tl.load(b_ptr + 0 + offs)[None, :],
            y1 + tl.load(b_ptr + 64 + offs)[None, :],
            y2 + tl.load(b_ptr + 128 + offs)[None, :],
            y3 + tl.load(b_ptr + 192 + offs)[None, :],
        )

    @triton.jit
    def _fused_zs_256_kernel(
        x_ptr, w1t_ptr, b1_ptr, w2t_ptr, b2_ptr, w3t_ptr, b3_ptr, out_ptr,
        M, IN_DIM: tl.constexpr, IN_PAD: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        """1-kernel coalesced fused `Encoder.zs` for `hdim == zs_dim == 256`."""
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_64 = tl.arange(0, 64)

        h0 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
        h1 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
        h2 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
        h3 = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
        for k_start in tl.static_range(0, IN_PAD, 64):
            offs_k = k_start + offs_64
            mask_k = offs_k < IN_DIM
            xt = tl.load(x_ptr + offs_m[:, None] * IN_DIM + offs_k[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            h0 = tl.dot(xt, tl.load(w1t_ptr + offs_k[:, None] * 256 + (0 + offs_64)[None, :], mask=mask_k[:, None], other=0.0), acc=h0, input_precision="tf32")
            h1 = tl.dot(xt, tl.load(w1t_ptr + offs_k[:, None] * 256 + (64 + offs_64)[None, :], mask=mask_k[:, None], other=0.0), acc=h1, input_precision="tf32")
            h2 = tl.dot(xt, tl.load(w1t_ptr + offs_k[:, None] * 256 + (128 + offs_64)[None, :], mask=mask_k[:, None], other=0.0), acc=h2, input_precision="tf32")
            h3 = tl.dot(xt, tl.load(w1t_ptr + offs_k[:, None] * 256 + (192 + offs_64)[None, :], mask=mask_k[:, None], other=0.0), acc=h3, input_precision="tf32")

        h0 = _triton_elu(h0 + tl.load(b1_ptr + 0 + offs_64)[None, :])
        h1 = _triton_elu(h1 + tl.load(b1_ptr + 64 + offs_64)[None, :])
        h2 = _triton_elu(h2 + tl.load(b1_ptr + 128 + offs_64)[None, :])
        h3 = _triton_elu(h3 + tl.load(b1_ptr + 192 + offs_64)[None, :])

        g0, g1, g2, g3 = _matmul_256_256_t(h0, h1, h2, h3, w2t_ptr, b2_ptr, BLOCK_M=BLOCK_M)
        g0, g1, g2, g3 = _triton_elu(g0), _triton_elu(g1), _triton_elu(g2), _triton_elu(g3)

        o0, o1, o2, o3 = _matmul_256_256_t(g0, g1, g2, g3, w3t_ptr, b3_ptr, BLOCK_M=BLOCK_M)
        l1 = (tl.sum(tl.abs(o0), axis=1) + tl.sum(tl.abs(o1), axis=1) + tl.sum(tl.abs(o2), axis=1) + tl.sum(tl.abs(o3), axis=1)) / 256.0
        inv = 1.0 / tl.maximum(l1, 1e-8)
        tl.store(out_ptr + offs_m[:, None] * 256 + (0 + offs_64)[None, :], o0 * inv[:, None], mask=mask_m[:, None])
        tl.store(out_ptr + offs_m[:, None] * 256 + (64 + offs_64)[None, :], o1 * inv[:, None], mask=mask_m[:, None])
        tl.store(out_ptr + offs_m[:, None] * 256 + (128 + offs_64)[None, :], o2 * inv[:, None], mask=mask_m[:, None])
        tl.store(out_ptr + offs_m[:, None] * 256 + (192 + offs_64)[None, :], o3 * inv[:, None], mask=mask_m[:, None])


class HierarchicalLAPBuffer:
    """Exact O(sqrt(N)) 2-level hierarchical block-sum LAP replay buffer."""

    def __init__(
        self,
        capacity: int,
        row_dim: int,
        max_episode_steps: int,
        *,
        device: torch.device | str = "cuda",
        block_size: int = 1024,
        min_priority: float = 1.0,
        lap_alpha: float = 0.4,
    ):
        if block_size < 16 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size must be a power of 2 >= 16, got {block_size}")
        self.capacity = int(capacity)
        self.row_dim = int(row_dim)
        self.device = torch.device(device)
        self.block_size = int(block_size)
        self.min_priority = float(min_priority)
        self.lap_alpha = float(lap_alpha)

        self.num_blocks = (self.capacity + self.block_size - 1) // self.block_size
        self.num_blocks_pad = max(16, _next_pow2(self.num_blocks))
        self._use_triton = (
            self.device.type == "cuda"
            and _HAS_TRITON
            and self.block_size <= 4096
            and self.num_blocks_pad <= 4096
        )

        self.storage = torch.zeros(self.capacity, self.row_dim, dtype=torch.float32, device=self.device)
        self.priorities = torch.zeros(self.num_blocks_pad, self.block_size, dtype=torch.float32, device=self.device)
        self.block_sums = torch.zeros(self.num_blocks_pad, dtype=torch.float32, device=self.device)
        self.block_maxs = torch.zeros(self.num_blocks_pad, dtype=torch.float32, device=self.device)

        self.max_priority = torch.full((), self.min_priority, dtype=torch.float32, device=self.device)
        self.last = torch.zeros((), dtype=torch.int64, device=self.device)
        self.last_block = torch.zeros((), dtype=torch.int64, device=self.device)

        self._b_csum = torch.zeros(self.num_blocks_pad, dtype=torch.float32, device=self.device)
        self._b_total = torch.zeros((), dtype=torch.float32, device=self.device)
        self._out_ind_cache: dict[int, torch.Tensor] = {}

        pin = self.device.type == "cuda"
        self.staging = torch.zeros(max_episode_steps, self.row_dim, dtype=torch.float32, pin_memory=pin)
        self.staging_np = self.staging.numpy()
        self.staged = 0
        self.ptr = 0
        self.size = 0

    def state_tensors(self) -> list[torch.Tensor]:
        return [
            self.priorities,
            self.block_sums,
            self.block_maxs,
            self.max_priority,
            self._b_csum,
            self._b_total,
        ]

    def stage(self, state: np.ndarray, action: np.ndarray, next_state: np.ndarray, reward: float, done: float) -> None:
        row = self.staging_np[self.staged]
        s = state.shape[0]
        a = action.shape[0]
        row[:s] = state
        row[s : s + a] = action
        row[s + a : 2 * s + a] = next_state
        row[-2] = reward
        row[-1] = 1.0 - done
        self.staged += 1

    def flush(self) -> torch.Tensor:
        n = self.staged
        if n == 0:
            return self.storage[:0]
        uploaded = self.staging[:n].to(self.device, non_blocking=False)
        index = (self.ptr + torch.arange(n, device=self.device, dtype=torch.int64)) % self.capacity
        self.storage.index_copy_(0, index, uploaded)
        self.priorities.view(-1).scatter_(0, index, self.max_priority.expand(n))

        if n >= self.capacity:
            touched = torch.arange(0, self.num_blocks, device=self.device, dtype=torch.int64)
        else:
            b0 = self.ptr // self.block_size
            end = self.ptr + n - 1
            if end < self.capacity:
                b1 = end // self.block_size
                touched = torch.arange(b0, b1 + 1, device=self.device, dtype=torch.int64)
            else:
                b1 = (end % self.capacity) // self.block_size
                if b1 >= b0:
                    touched = torch.arange(0, self.num_blocks, device=self.device, dtype=torch.int64)
                else:
                    touched = torch.cat(
                        [
                            torch.arange(b0, self.num_blocks, device=self.device, dtype=torch.int64),
                            torch.arange(0, b1 + 1, device=self.device, dtype=torch.int64),
                        ]
                    )
        rows = self.priorities.index_select(0, touched)
        self.block_sums.scatter_(0, touched, rows.sum(dim=1))
        self.block_maxs.scatter_(0, touched, rows.amax(dim=1))

        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)
        self.last.fill_(self.size - 1)
        self.last_block.fill_((self.size - 1) // self.block_size)
        self.staged = 0
        return uploaded

    def set_all_priorities(self, priorities_1d: torch.Tensor) -> None:
        n = int(priorities_1d.numel())
        if n <= 0 or n > self.capacity:
            raise ValueError(f"Expected 1 <= len <= {self.capacity}, got {n}")
        self.priorities.zero_()
        self.priorities.view(-1)[:n].copy_(priorities_1d.to(self.device, dtype=torch.float32))
        self.block_sums.copy_(self.priorities.sum(dim=1))
        self.block_maxs.copy_(self.priorities.amax(dim=1))
        self.size = n
        self.ptr = n % self.capacity
        self.last.fill_(n - 1)
        self.last_block.fill_((n - 1) // self.block_size)
        self.max_priority.copy_(self.block_maxs.amax().clamp(min=self.min_priority))

    def _get_out_ind(self, batch_size: int) -> torch.Tensor:
        buf = self._out_ind_cache.get(batch_size)
        if buf is None:
            buf = torch.empty(batch_size, dtype=torch.int64, device=self.device)
            self._out_ind_cache[batch_size] = buf
        return buf

    def sample_indices(self, batch_size: int) -> torch.Tensor:
        u = torch.rand(2, batch_size, device=self.device, dtype=torch.float32) * (1.0 - 1e-6)
        if self._use_triton:
            out_ind = self._get_out_ind(batch_size)
            _lap_block_prefix_kernel[(1,)](
                self.block_sums,
                self.last_block,
                self._b_csum,
                self._b_total,
                NUM_BLOCKS_PAD=self.num_blocks_pad,
            )
            _lap_sample_2lvl_kernel[(batch_size,)](
                self._b_csum,
                self._b_total,
                self.priorities,
                u[0],
                u[1],
                self.last,
                self.last_block,
                out_ind,
                BLOCK_SIZE=self.block_size,
                NUM_BLOCKS_PAD=self.num_blocks_pad,
            )
            return out_ind

        b_csum = torch.cumsum(self.block_sums, dim=0)
        total = b_csum.gather(0, self.last_block.view(1))
        b_idx = torch.searchsorted(b_csum, u[0] * total, right=True)
        b_idx = torch.minimum(b_idx, self.last_block)
        rows = self.priorities.index_select(0, b_idx)
        r_csum = torch.cumsum(rows, dim=1)
        r_total = r_csum[:, -1:]
        in_idx = torch.searchsorted(r_csum, (u[1].unsqueeze(1) * r_total), right=True).squeeze(1)
        in_idx = in_idx.clamp(max=self.block_size - 1)
        return torch.minimum(b_idx * self.block_size + in_idx, self.last)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        ind = self.sample_indices(batch_size)
        return self.storage.index_select(0, ind), ind

    def update_priorities(self, ind: torch.Tensor, new_priorities: torch.Tensor) -> None:
        self.priorities.view(-1).scatter_(0, ind, new_priorities)
        if self._use_triton:
            _lap_recompute_blocks_kernel[(ind.numel(),)](
                self.priorities,
                ind,
                self.block_sums,
                self.block_maxs,
                BLOCK_SIZE=self.block_size,
            )
        else:
            b_idx = torch.div(ind, self.block_size, rounding_mode="floor")
            rows = self.priorities.index_select(0, b_idx)
            self.block_sums.scatter_(0, b_idx, rows.sum(dim=1))
            self.block_maxs.scatter_(0, b_idx, rows.amax(dim=1))
        torch.maximum(self.max_priority, new_priorities.max(), out=self.max_priority)

    def refresh_max_priority(self) -> None:
        self.max_priority.copy_(self.block_maxs.amax().clamp(min=self.min_priority))


# ---------------------------------------------------------------------------
# 2. Exact O(d)-equivariant SPD Trust-Region Whitener & Matrix PopArt
# ---------------------------------------------------------------------------
class OnlineSPDWhitener:
    """Exact O(d)-equivariant SPD trust-region log-Euclidean EMA whitener (via symmetric `eigh`).

    Tracks symmetric SPD covariance `Sigma`, `W = Sigma^{-1/2}`, `W_inv = Sigma^{1/2}`, and
    mean `mu`. On each `.update(Sigma_obs, mu_obs=None)`:
      - Computes `S_rel = W_old @ Sigma_obs @ W_old` (symmetrized)
      - Steps along the SPD affine-invariant geodesic with trust-region log-eigenvalue clamp:
        `log_eigs = (tau_log * log(eig(S_rel))).clamp(-delta_max, +delta_max)`
      - Guarantees every singular value of `M = W_new @ W_inv_old` lies strictly inside
        `[exp(-0.5 * delta_max), exp(+0.5 * delta_max)]` even under 1000x variance shocks!
      - Returns `(M, d_shift)` such that `u_new = M @ u_old + d_shift` (for row vectors:
        `u_new = u_old @ M.T + d_shift`) holds algebraically for Matrix PopArt.

    For `dim <= 256`, float64 covariance/geodesic/`eigh` math runs on CPU (~0.2-2ms) while
    mirroring float32 (`mu`, `Sigma`, `W`, `W_inv`) and float64 (`_mu64`, `_sigma64`, `_w64`,
    `_w_inv64`) state on `self.device`. This avoids lazily loading ~260 MB of CUDA FP64
    cuBLAS + `libcusolver.so` into host RAM (which caused cgroup `MemoryHigh` stalls).
    """

    def __init__(
        self,
        dim: int,
        device: torch.device | str = "cuda",
        *,
        delta_max: float = 0.10,
        tau_log: float = 0.10,
        reg: float = 1e-4,
        center: bool = True,
        mu_tau: float = 0.05,
    ):
        self.dim = int(dim)
        self.device = torch.device(device)
        self.delta_max = float(delta_max)
        self.tau_log = float(tau_log)
        self.reg = float(reg)
        self.center = bool(center)
        self.mu_tau = float(mu_tau)
        self.initialized = False
        self._math_device = torch.device("cpu") if (self.device.type == "cuda" and self.dim <= 256) else self.device

        # Authoritative float64 SPD state on `_math_device` (CPU for d<=256 on CUDA).
        self._mu64_m = torch.zeros(self.dim, dtype=torch.float64, device=self._math_device)
        self._sigma64_m = torch.eye(self.dim, dtype=torch.float64, device=self._math_device)
        self._w64_m = torch.eye(self.dim, dtype=torch.float64, device=self._math_device)
        self._w_inv64_m = torch.eye(self.dim, dtype=torch.float64, device=self._math_device)
        self._eye64_m = torch.eye(self.dim, dtype=torch.float64, device=self._math_device)

        # Device mirrors (pure copy_, zero CUDA FP64 compute kernels; preserves v5/v6/v7 compat).
        if self._math_device == self.device:
            self._mu64 = self._mu64_m
            self._sigma64 = self._sigma64_m
            self._w64 = self._w64_m
            self._w_inv64 = self._w_inv64_m
            self._eye64 = self._eye64_m
        else:
            self._mu64 = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
            self._sigma64 = torch.eye(self.dim, dtype=torch.float64, device=self.device)
            self._w64 = torch.eye(self.dim, dtype=torch.float64, device=self.device)
            self._w_inv64 = torch.eye(self.dim, dtype=torch.float64, device=self.device)
            self._eye64 = torch.eye(self.dim, dtype=torch.float64, device=self.device)

        # Persistent float32 buffers on `self.device` for CUDA-graph safe inference.
        self.mu = torch.zeros(self.dim, dtype=torch.float32, device=self.device)
        self.Sigma = torch.eye(self.dim, dtype=torch.float32, device=self.device)
        self.W = torch.eye(self.dim, dtype=torch.float32, device=self.device)
        self.W_inv = torch.eye(self.dim, dtype=torch.float32, device=self.device)

    def _sync_device_(self) -> None:
        if self._math_device != self.device:
            self._mu64.copy_(self._mu64_m)
            self._sigma64.copy_(self._sigma64_m)
            self._w64.copy_(self._w64_m)
            self._w_inv64.copy_(self._w_inv64_m)
        self.mu.copy_(self._mu64_m.to(torch.float32))
        self.Sigma.copy_(self._sigma64_m.to(torch.float32))
        self.W.copy_(self._w64_m.to(torch.float32))
        self.W_inv.copy_(self._w_inv64_m.to(torch.float32))

    def _factorize_spd_(self, sigma64: torch.Tensor) -> None:
        sym = 0.5 * (sigma64 + sigma64.T)
        evals, evecs = torch.linalg.eigh(sym)
        evals = evals.clamp(min=self.reg)
        inv_sqrt = torch.rsqrt(evals)
        sqrt_ev = torch.sqrt(evals)
        s_clean = (evecs * evals.unsqueeze(0)) @ evecs.T
        w_clean = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.T
        wi_clean = (evecs * sqrt_ev.unsqueeze(0)) @ evecs.T
        self._sigma64_m.copy_(0.5 * (s_clean + s_clean.T))
        self._w64_m.copy_(0.5 * (w_clean + w_clean.T))
        self._w_inv64_m.copy_(0.5 * (wi_clean + wi_clean.T))

    @torch.no_grad()
    def init_from_samples(self, x: torch.Tensor) -> None:
        """Exact symmetric ZCA initialization from a batch of samples `(N, dim)`."""
        # Cast to float64 AFTER moving to `_math_device` so CUDA never allocates/runs float64.
        x64 = x.detach().to(device=self._math_device).to(dtype=torch.float64)
        n = x64.shape[0]
        if n < 2:
            raise ValueError(f"init_from_samples requires at least 2 samples, got {n}")
        if self.center:
            self._mu64_m.copy_(x64.mean(dim=0))
            xc = x64 - self._mu64_m
        else:
            self._mu64_m.zero_()
            xc = x64
        cov = (xc.T @ xc) / (n - 1) + self.reg * self._eye64_m
        self._factorize_spd_(cov)
        self._sync_device_()
        self.initialized = True

    @torch.no_grad()
    def update(
        self,
        Sigma_obs: torch.Tensor,
        mu_obs: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Trust-region SPD geodesic update; returns `(M, d_shift)` in float32 for Matrix PopArt."""
        s_obs = Sigma_obs.detach().to(device=self._math_device).to(dtype=torch.float64)
        s_obs = 0.5 * (s_obs + s_obs.T) + self.reg * self._eye64_m

        w_old = self._w64_m.clone()
        w_inv_old = self._w_inv64_m.clone()
        mu_old = self._mu64_m.clone()

        # Geodesic step in whitened tangent space: exact O(d) equivariance!
        s_rel = w_old @ s_obs @ w_old
        s_rel = 0.5 * (s_rel + s_rel.T)
        evals, evecs = torch.linalg.eigh(s_rel)
        log_eigs = (self.tau_log * torch.log(evals.clamp(min=1e-6))).clamp(-self.delta_max, self.delta_max)
        g_step = (evecs * torch.exp(log_eigs).unsqueeze(0)) @ evecs.T
        g_step = 0.5 * (g_step + g_step.T)

        sigma_new = w_inv_old @ g_step @ w_inv_old
        self._factorize_spd_(sigma_new)

        if self.center and mu_obs is not None:
            m_obs = mu_obs.detach().to(device=self._math_device).to(dtype=torch.float64)
            self._mu64_m.lerp_(m_obs, self.mu_tau)

        m_mat = self._w64_m @ w_inv_old
        if self.center and mu_obs is not None:
            d_shift = self._w64_m @ (mu_old - self._mu64_m)
        else:
            d_shift = torch.zeros(self.dim, dtype=torch.float64, device=self._math_device)

        self._sync_device_()
        self.initialized = True
        return (
            m_mat.to(dtype=torch.float32).to(device=self.device),
            d_shift.to(dtype=torch.float32).to(device=self.device),
        )

    @torch.no_grad()
    def update_from_samples(
        self,
        x: torch.Tensor,
        *,
        update_mu: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute sample covariance (and optional mean) from `(N, dim)` and run trust-region update."""
        x64 = x.detach().to(device=self._math_device).to(dtype=torch.float64)
        n = x64.shape[0]
        if n < 2:
            return (
                torch.eye(self.dim, dtype=torch.float32, device=self.device),
                torch.zeros(self.dim, dtype=torch.float32, device=self.device),
            )
        if not self.initialized:
            self.init_from_samples(x64)
            return (
                torch.eye(self.dim, dtype=torch.float32, device=self.device),
                torch.zeros(self.dim, dtype=torch.float32, device=self.device),
            )
        sample_mu = x64.mean(dim=0)
        xc = (x64 - sample_mu) if self.center else x64
        cov = (xc.T @ xc) / (n - 1)
        return self.update(cov, mu_obs=(sample_mu if (self.center and update_mu) else None))

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """Apply symmetric ZCA whitening `u = (x - mu) @ W.T` (CUDA-graph safe)."""
        xc = (x - self.mu) if self.center else x
        return F.linear(xc, self.W)

    def state_dict_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "mu": self._mu64.detach().clone(),
            "Sigma": self._sigma64.detach().clone(),
            "W": self._w64.detach().clone(),
            "W_inv": self._w_inv64.detach().clone(),
            "initialized": torch.tensor(int(self.initialized), dtype=torch.int64, device=self.device),
        }

    @torch.no_grad()
    def load_state_dict_tensors(self, state: dict[str, torch.Tensor]) -> None:
        self._mu64_m.copy_(state["mu"].detach().to(device=self._math_device).to(dtype=torch.float64))
        self._sigma64_m.copy_(state["Sigma"].detach().to(device=self._math_device).to(dtype=torch.float64))
        self._w64_m.copy_(state["W"].detach().to(device=self._math_device).to(dtype=torch.float64))
        self._w_inv64_m.copy_(state["W_inv"].detach().to(device=self._math_device).to(dtype=torch.float64))
        self.initialized = bool(int(state.get("initialized", 1)))
        self._sync_device_()


class HostWhitener:
    """Fast NumPy mirror of `OnlineSPDWhitener`."""

    def __init__(self, whitener: OnlineSPDWhitener):
        self._whitener = whitener
        self.dim = whitener.dim
        self.center = whitener.center
        self.mu = np.zeros(self.dim, dtype=np.float32)
        self.W = np.eye(self.dim, dtype=np.float32)
        self.refresh()

    def refresh(self) -> None:
        flat = torch.cat([self._whitener.mu.detach().reshape(-1), self._whitener.W.detach().reshape(-1)]).cpu().numpy()
        self.mu[:] = flat[: self.dim]
        self.W[:] = flat[self.dim :].reshape(self.dim, self.dim)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        xc = (arr - self.mu) if self.center else arr
        if xc.ndim == 1:
            return np.dot(self.W, xc)
        return xc @ self.W.T


@torch.no_grad()
def apply_matrix_popart_(
    q3_layer: nn.Module,
    M: torch.Tensor,
    d_shift: Optional[torch.Tensor] = None,
    *,
    vec_slice: slice = slice(None),
    h_idx: Optional[int] = None,
    shift_scale: float = 1.0,
) -> None:
    """Exact in-place Matrix PopArt for `nn.Linear` or `EnsembleLinear` output layers.

    Preserves exact predictions across whitener transformation `u_new = M @ u_old + d_shift`:
      - Updates `W_vec <- M @ W_vec` (or `W_vec @ M.T` for `EnsembleLinear`) and `b_vec <- M @ b_vec`.
      - If `d_shift is not None` and `h_idx is not None`: adds `d_shift` multiplied by the
        survival-horizon output row `H = W_H @ h + b_H` (`W_vec += outer(d_shift, W_H)`,
        `b_vec += d_shift * b_H`), so discounted successor features stay exact even on
        terminating tasks (Hopper / Walker2d)!
      - If `d_shift is not None` and `h_idx is None`: adds `shift_scale * d_shift` to `b_vec`.
    """
    m = M.to(device=q3_layer.weight.device, dtype=q3_layer.weight.dtype)
    d = None if d_shift is None else d_shift.to(device=q3_layer.weight.device, dtype=q3_layer.weight.dtype)

    if isinstance(q3_layer, nn.Linear):
        # weight: (out, h), bias: (out,)
        w = q3_layer.weight
        b = q3_layer.bias
        w_h = w[h_idx, :].clone() if (d is not None and h_idx is not None) else None
        b_h = b[h_idx].clone() if (b is not None and d is not None and h_idx is not None) else None

        w_new = m @ w[vec_slice, :]
        if d is not None and h_idx is not None:
            w_new = w_new + torch.outer(d, w_h)
        w[vec_slice, :].copy_(w_new)

        if b is not None:
            b_new = m @ b[vec_slice]
            if d is not None:
                if h_idx is not None:
                    b_new = b_new + d * b_h
                else:
                    b_new = b_new + shift_scale * d
            b[vec_slice].copy_(b_new)
        return

    if isinstance(q3_layer, EnsembleLinear):
        # weight: (M_ens, h, out), bias: (M_ens, 1, out)
        w = q3_layer.weight
        b = q3_layer.bias
        w_h = w[:, :, h_idx].clone() if (d is not None and h_idx is not None) else None
        b_h = b[:, 0, h_idx].clone() if (d is not None and h_idx is not None) else None

        w_new = torch.matmul(w[:, :, vec_slice], m.T)
        if d is not None and h_idx is not None:
            w_new = w_new + w_h.unsqueeze(2) * d.view(1, 1, -1)
        w[:, :, vec_slice].copy_(w_new)

        b_new = torch.matmul(b[:, 0, vec_slice], m.T)
        if d is not None:
            if h_idx is not None:
                b_new = b_new + b_h.unsqueeze(1) * d.view(1, -1)
            else:
                b_new = b_new + shift_scale * d.view(1, -1)
        b[:, 0, vec_slice].copy_(b_new)
        return

    raise TypeError(f"apply_matrix_popart_ supports nn.Linear and EnsembleLinear, got {type(q3_layer).__name__}")


# ---------------------------------------------------------------------------
# 2b. Privilege-free O(d)-equivariant Hurst Ballistic Drift Detector
# ---------------------------------------------------------------------------
class OnlineDriftDetector:
    """Strictly O(d)-equivariant multi-step Hurst ballistic scaling SFA (`S_long v = lam S_short v`).

    100% CPU `float64` math (zero CUDA FP64 kernels). Evaluates on post-transient trajectory slices
    `ep[t_skip:]` (only updating when `T > t_skip + lag_long`), tracking matched per-episode second
    moments `S_short = E[(x_{t+L1} - x_t)(x_{t+L1} - x_t)^T]` and
    `S_long = E[(x_{t+L2} - x_t)(x_{t+L2} - x_t)^T]` via EMA (`ema_tau`, cumulative average for
    the first `1/ema_tau` episodes).

    Hurst ballistic scaling separation (`L1=50, L2=250, t_skip=100` => `(L2/L1)^2 = 25`):
      - Bounded / stationary coords (even with smooth `t=0..100` startup transients like `vx: 0->14`):
        `S_250 / S_50 ~ 1.0` (Hurst H=0) -> ZERO false trigger on `vx`!
      - Diffusive / random walk coords (H=0.5): `S_250 / S_50 ~ 5.0` -> safely below `lam_lo=12.0`.
      - Ballistic secular drift (pitch rolling, H=1.0): `S_250 / S_50 ~ 25.0` -> immediate lock-on!

    Extracts top `max_modes` orthonormalized primal directions `p_k = normalize(S_long v_k)` and
    gates on `eff_lam_k = min(lam_k, r_k)` where `r_k = (p_k^T S_long p_k) / (p_k^T S_short p_k + 1e-8)`:
      - Smooth log-scale gate `g_k = clip((log(eff_lam_k) - log(lam_lo)) / (log(lam_hi) - log(lam_lo)), 0, 1)`
      - O(d)-equivariant initial sign alignment (`dot(p_k, mean_dL) > 0`) on activation from 0
      - Continuous sign tracking (`dot(p_k, prev_P[k]) >= 0`) while active
      - `strip_drift(x)` removing secular linear drift along active modes before `OnlineSPDWhitener`
    """

    def __init__(
        self,
        dim: int,
        *,
        lag_short: int = 50,
        lag_long: int = 250,
        t_skip: int = 100,
        max_modes: int = 2,
        ema_tau: float = 0.05,
        lam_lo: float = 12.0,
        lam_hi: float = 20.0,
        reg: float = 1e-6,
    ):
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if lag_short < 1 or lag_long <= lag_short:
            raise ValueError(f"Require 1 <= lag_short < lag_long, got {lag_short}, {lag_long}")
        if t_skip < 0:
            raise ValueError(f"t_skip must be >= 0, got {t_skip}")
        if max_modes < 1:
            raise ValueError(f"max_modes must be >= 1, got {max_modes}")
        if not (0.0 < ema_tau <= 1.0):
            raise ValueError(f"ema_tau must be in (0, 1], got {ema_tau}")
        if not (0.0 < lam_lo < lam_hi):
            raise ValueError(f"Require 0 < lam_lo < lam_hi, got {lam_lo}, {lam_hi}")

        self.dim = int(dim)
        self.lag_short = int(lag_short)
        self.lag_long = int(lag_long)
        self.t_skip = int(t_skip)
        self.max_modes = int(max_modes)
        self.ema_tau = float(ema_tau)
        self.lam_lo = float(lam_lo)
        self.lam_hi = float(lam_hi)
        self.reg = float(reg)
        self._log_lo = math.log(self.lam_lo)
        self._log_span = math.log(self.lam_hi) - self._log_lo

        # 100% CPU float64 matched statistics (strictly O(d)-equivariant under x' = Q x).
        self.S_short = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.S_long = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.mean_dL = np.zeros(self.dim, dtype=np.float64)
        self.n_eps: int = 0

        # Current primal mode directions, smooth gates, and Hurst scaling diagnostics.
        self._P_f64 = np.zeros((self.max_modes, self.dim), dtype=np.float64)
        self._g_f64 = np.zeros(self.max_modes, dtype=np.float64)
        self.lambdas = np.zeros(self.max_modes, dtype=np.float64)  # gated eff_lam = min(raw_lam, ratio)
        self.raw_lambdas = np.zeros(self.max_modes, dtype=np.float64)
        self.ratios = np.zeros(self.max_modes, dtype=np.float64)
        self.P = torch.zeros(self.max_modes, self.dim, dtype=torch.float32)
        self.g = torch.zeros(self.max_modes, dtype=torch.float32)

    @property
    def lam0(self) -> float:
        return float(self.lambdas[0])

    @property
    def g0(self) -> float:
        return float(self._g_f64[0])

    def _solve_modes_(self, last_mean_dL: Optional[np.ndarray] = None) -> None:
        if self.n_eps == 0:
            return
        s_short = 0.5 * (self.S_short + self.S_short.T)
        s_long = 0.5 * (self.S_long + self.S_long.T)

        # Strictly O(d)-invariant isotropic regularization floor on S_short.
        reg_eff = max(self.reg, 1e-9 * float(np.trace(s_short)) / self.dim)
        evals_s, u_s = np.linalg.eigh(s_short)
        evals_s = np.maximum(evals_s, reg_eff)
        s_inv_sqrt = (u_s * (1.0 / np.sqrt(evals_s))[None, :]) @ u_s.T
        s_inv_sqrt = 0.5 * (s_inv_sqrt + s_inv_sqrt.T)

        # Symmetric generalized eigenproblem: A z = lam z, v = S_short^{-1/2} z => S_long v = lam S_short v.
        a_sym = s_inv_sqrt @ s_long @ s_inv_sqrt
        a_sym = 0.5 * (a_sym + a_sym.T)
        lams_asc, z_asc = np.linalg.eigh(a_sym)

        k_solve = min(self.max_modes, self.dim)
        top_lams = np.maximum(lams_asc[::-1][:k_solve], 0.0)
        top_z = z_asc[:, ::-1][:, :k_solve]
        top_v = s_inv_sqrt @ top_z  # (d, k_solve)

        prev_P = self._P_f64.copy()
        prev_g = self._g_f64.copy()
        new_P = np.zeros_like(self._P_f64)
        new_g = np.zeros_like(self._g_f64)
        self.lambdas.fill(0.0)
        self.raw_lambdas.fill(0.0)
        self.ratios.fill(0.0)

        for k in range(k_solve):
            lam_k = float(top_lams[k])
            self.raw_lambdas[k] = lam_k

            # Primal drift direction p_k = normalize(S_long v_k) (+ Gram-Schmidt against accepted modes j < k).
            p = s_long @ top_v[:, k]
            for j in range(k):
                if new_g[j] > 0.0:
                    p = p - float(np.dot(p, new_P[j])) * new_P[j]
            norm_p = float(np.linalg.norm(p))
            if norm_p <= 1e-12:
                continue
            p = p / norm_p

            # Directional Hurst scaling ratio along primal p_k (strictly O(d)-invariant).
            num = float(p @ s_long @ p)
            den = float(p @ s_short @ p) + 1e-8
            r_k = max(num / den, 0.0)
            eff_lam = min(lam_k, r_k)
            self.ratios[k] = r_k
            self.lambdas[k] = eff_lam

            g_k = float(np.clip((math.log(max(eff_lam, 1e-12)) - self._log_lo) / self._log_span, 0.0, 1.0))
            if g_k <= 0.0:
                continue

            # Sign continuity while active; O(d)-equivariant canonical sign on activation from 0.
            if prev_g[k] > 0.0 and float(np.linalg.norm(prev_P[k])) > 0.5:
                if float(np.dot(p, prev_P[k])) < 0.0:
                    p = -p
            else:
                align = float(np.dot(p, self.mean_dL))
                if abs(align) <= 1e-8 and last_mean_dL is not None:
                    align = float(np.dot(p, last_mean_dL))
                if align < 0.0:
                    p = -p

            new_P[k] = p
            new_g[k] = g_k

        self._P_f64[:] = new_P
        self._g_f64[:] = new_g
        self.P.copy_(torch.from_numpy(new_P.astype(np.float32)))
        self.g.copy_(torch.from_numpy(new_g.astype(np.float32)))

    @torch.no_grad()
    def update_episode(self, ep_obs: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Update `(S_short, S_long)` on `ep_obs[t_skip:]` when `T > t_skip + lag_long` (CPU float64)."""
        if isinstance(ep_obs, torch.Tensor):
            ep = ep_obs.detach().to(device="cpu").numpy().astype(np.float64, copy=False)
        else:
            ep = np.asarray(ep_obs, dtype=np.float64)
        if ep.ndim != 2 or ep.shape[1] != self.dim:
            raise ValueError(f"Expected episode obs of shape (T, {self.dim}), got {tuple(ep.shape)}")
        t_len = int(ep.shape[0])
        if t_len <= self.t_skip + self.lag_long:
            return self.lambdas.copy(), self._g_f64.copy()

        ep_post = ep[self.t_skip :]
        d_short = ep_post[self.lag_short :] - ep_post[: -self.lag_short]
        d_long = ep_post[self.lag_long :] - ep_post[: -self.lag_long]
        s_short_ep = (d_short.T @ d_short) / d_short.shape[0]
        s_long_ep = (d_long.T @ d_long) / d_long.shape[0]
        last_mean_dL = d_long.mean(axis=0)

        alpha = max(self.ema_tau, 1.0 / (self.n_eps + 1))
        if self.n_eps == 0:
            self.S_short[:] = s_short_ep
            self.S_long[:] = s_long_ep
            self.mean_dL[:] = last_mean_dL
        else:
            self.S_short[:] = (1.0 - alpha) * self.S_short + alpha * s_short_ep
            self.S_long[:] = (1.0 - alpha) * self.S_long + alpha * s_long_ep
            self.mean_dL[:] = (1.0 - alpha) * self.mean_dL + alpha * last_mean_dL
        self.n_eps += 1

        self._solve_modes_(last_mean_dL=last_mean_dL)
        return self.lambdas.copy(), self._g_f64.copy()

    @torch.no_grad()
    def strip_drift(self, x: np.ndarray | torch.Tensor):
        """Remove gated secular linear drift `x_stat = x - sum_k g_k (x . p_k) p_k` (preserves type/device)."""
        if float(self._g_f64.max()) <= 0.0:
            return x
        if isinstance(x, torch.Tensor):
            p_t = self.P.to(device=x.device, dtype=x.dtype)
            g_t = self.g.to(device=x.device, dtype=x.dtype)
            proj = F.linear(x, p_t)
            return x - F.linear(proj * g_t, p_t.T)
        arr = np.asarray(x, dtype=np.float32)
        p_np = self.P.numpy()
        g_np = self.g.numpy()
        if arr.ndim == 1:
            proj = np.dot(p_np, arr)
            return (arr - np.dot(proj * g_np, p_np)).astype(np.float32, copy=False)
        proj = arr @ p_np.T
        return (arr - (proj * g_np) @ p_np).astype(np.float32, copy=False)

    def state_dict_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "S_short": torch.from_numpy(self.S_short.copy()),
            "S_long": torch.from_numpy(self.S_long.copy()),
            "mean_dL": torch.from_numpy(self.mean_dL.copy()),
            "P": torch.from_numpy(self._P_f64.copy()),
            "g": torch.from_numpy(self._g_f64.copy()),
            "lambdas": torch.from_numpy(self.lambdas.copy()),
            "raw_lambdas": torch.from_numpy(self.raw_lambdas.copy()),
            "ratios": torch.from_numpy(self.ratios.copy()),
            "n_eps": torch.tensor(self.n_eps, dtype=torch.int64),
        }

    def load_state_dict_tensors(self, state: dict[str, torch.Tensor]) -> None:
        self.S_short[:] = state["S_short"].detach().cpu().numpy().astype(np.float64)
        self.S_long[:] = state["S_long"].detach().cpu().numpy().astype(np.float64)
        self.mean_dL[:] = state["mean_dL"].detach().cpu().numpy().astype(np.float64)
        self._P_f64[:] = state["P"].detach().cpu().numpy().astype(np.float64)
        self._g_f64[:] = state["g"].detach().cpu().numpy().astype(np.float64)
        self.lambdas[:] = state["lambdas"].detach().cpu().numpy().astype(np.float64)
        if "raw_lambdas" in state:
            self.raw_lambdas[:] = state["raw_lambdas"].detach().cpu().numpy().astype(np.float64)
        if "ratios" in state:
            self.ratios[:] = state["ratios"].detach().cpu().numpy().astype(np.float64)
        self.n_eps = int(state["n_eps"].detach().cpu().item())
        self.P.copy_(torch.from_numpy(self._P_f64.astype(np.float32)))
        self.g.copy_(torch.from_numpy(self._g_f64.astype(np.float32)))


# ---------------------------------------------------------------------------
# 3. Generic privilege-free observation encoder (+ exact NumPy host mirror)
# ---------------------------------------------------------------------------
class ObsEncoder(nn.Module):
    """Observation feature lift supporting raw, oracle, per-dim, rotinv, ZCA, ZCA+Fourier, and Drift-Fourier modes.

    Modes:
      - ``raw``: identity ``x`` (dim = obs_dim).
      - ``sincos_pitch``: legacy oracle ONLY — replaces ``x[..., pitch_idx]`` with ``[sin, cos]`` (dim = obs_dim + 1).
      - ``perdim_fourier``: uniform per-dim ``LayerNorm([symlog(x), sin(x), cos(x)])`` (dim = 3 * obs_dim).
      - ``rotinv_fourier``: O(d) rotation-invariant ``[LayerNorm(symlog(W_lin @ x + b_lin)), sin(W_f @ x + b_f), cos(W_f @ x + b_f)]``
        (dim = lin_dim + 2 * n_fourier).
      - ``zca``: exact O(d)-equivariant SPD ZCA whitening (stored as persistent buffers ``zca_mu``,
        ``zca_W`` so snapshot ``load_state_dict`` / hard-update copies stay locked!) + smooth radial
        soft-clip at ``r_max = 25 * sqrt(obs_dim)`` (dim = obs_dim).
      - ``zca_fourier``: concatenates ``[x_zca, sin(W_f @ raw_x + b_f), cos(W_f @ raw_x + b_f)]``
        where ``W_f`` operates on ``raw_x`` for exact 2*pi wrapping while ``x_zca`` keeps orthogonal
        sensors at exact O(1) precision without symlog compression (dim = obs_dim + 2 * n_fourier).
      - ``drift_fourier``: strictly O(d)-equivariant, zero-parameter ballistic drift-SFA + ZCA lift.
        Strips detected secular drift modes from ``(x - zca_mu)`` before ZCA whitening and appends
        gated ``[g * sin(x @ P.T), g * cos(x @ P.T)]`` (dim = obs_dim + 2 * drift_max_modes).
    """

    def __init__(
        self,
        obs_dim: int,
        mode: str = "rotinv_fourier",
        *,
        lin_dim: int = 64,
        n_fourier: int = 64,
        fourier_scales: Sequence[float] = (0.1, 0.3, 1.0, 2.0),
        learnable_fourier: bool = True,
        pitch_idx: int = 1,
        zca_rmax: Optional[float] = None,
        drift_max_modes: int = 2,
        init_seed: Optional[int] = None,
    ):
        super().__init__()
        if mode not in OBS_MODES:
            raise ValueError(f"Unknown obs mode {mode!r}; expected one of {OBS_MODES}")
        self.obs_dim = int(obs_dim)
        self.mode = str(mode)
        self.lin_dim = int(lin_dim)
        self.n_fourier = int(n_fourier)
        self.fourier_scales = tuple(float(s) for s in fourier_scales)
        self.learnable_fourier = bool(learnable_fourier)
        self.pitch_idx = int(pitch_idx)
        self.zca_rmax = float(25.0 * math.sqrt(self.obs_dim) if zca_rmax is None else zca_rmax)
        self.drift_max_modes = int(drift_max_modes)
        if self.drift_max_modes < 1:
            raise ValueError(f"drift_max_modes must be >= 1, got {self.drift_max_modes}")

        gen = None
        if init_seed is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(init_seed))

        def _build_fourier_proj() -> nn.Linear:
            if self.n_fourier < 1:
                raise ValueError(f"n_fourier must be >= 1, got {self.n_fourier}")
            if not self.fourier_scales:
                raise ValueError("fourier_scales must be non-empty")
            proj = nn.Linear(self.obs_dim, self.n_fourier)
            with torch.no_grad():
                n_bands = len(self.fourier_scales)
                rows = []
                base = self.n_fourier // n_bands
                rem = self.n_fourier % n_bands
                for bi, scale in enumerate(self.fourier_scales):
                    cnt = base + (1 if bi < rem else 0)
                    if cnt > 0:
                        rows.append(_haar_orthogonal_rows(cnt, self.obs_dim, generator=gen) * scale)
                proj.weight.copy_(torch.cat(rows, dim=0))
                proj.bias.zero_()
            if not self.learnable_fourier:
                proj.requires_grad_(False)
            return proj

        if self.mode == "raw":
            self.out_dim = self.obs_dim
        elif self.mode == "sincos_pitch":
            if not (0 <= self.pitch_idx < self.obs_dim):
                raise ValueError(f"pitch_idx={self.pitch_idx} out of range [0, {self.obs_dim})")
            self.out_dim = self.obs_dim + 1
        elif self.mode == "perdim_fourier":
            self.out_dim = 3 * self.obs_dim
            self.ln = nn.LayerNorm(self.out_dim)
        elif self.mode == "rotinv_fourier":
            if self.lin_dim < 1:
                raise ValueError(f"lin_dim must be >= 1, got {self.lin_dim}")
            self.out_dim = self.lin_dim + 2 * self.n_fourier
            self.lin_proj = nn.Linear(self.obs_dim, self.lin_dim)
            self.lin_ln = nn.LayerNorm(self.lin_dim)
            self.fourier_proj = _build_fourier_proj()
            with torch.no_grad():
                self.lin_proj.weight.copy_(_haar_orthogonal_rows(self.lin_dim, self.obs_dim, generator=gen))
                self.lin_proj.bias.zero_()
        elif self.mode == "zca":
            self.out_dim = self.obs_dim
            self.register_buffer("zca_mu", torch.zeros(self.obs_dim, dtype=torch.float32))
            self.register_buffer("zca_W", torch.eye(self.obs_dim, dtype=torch.float32))
        elif self.mode == "zca_fourier":
            self.out_dim = self.obs_dim + 2 * self.n_fourier
            self.register_buffer("zca_mu", torch.zeros(self.obs_dim, dtype=torch.float32))
            self.register_buffer("zca_W", torch.eye(self.obs_dim, dtype=torch.float32))
            self.fourier_proj = _build_fourier_proj()
        elif self.mode == "drift_fourier":
            self.out_dim = self.obs_dim + 2 * self.drift_max_modes
            self.register_buffer("zca_mu", torch.zeros(self.obs_dim, dtype=torch.float32))
            self.register_buffer("zca_W", torch.eye(self.obs_dim, dtype=torch.float32))
            self.register_buffer("drift_P", torch.zeros(self.drift_max_modes, self.obs_dim, dtype=torch.float32))
            self.register_buffer("drift_g", torch.zeros(self.drift_max_modes, dtype=torch.float32))

    @property
    def has_params(self) -> bool:
        return any(p.requires_grad for p in self.parameters())

    @property
    def uses_zca(self) -> bool:
        return self.mode in ("zca", "zca_fourier", "drift_fourier")

    @property
    def uses_drift(self) -> bool:
        return self.mode == "drift_fourier"

    @property
    def has_state(self) -> bool:
        """True if this ObsEncoder has trainable params OR mutable ZCA/drift buffers needing snapshots."""
        return self.has_params or self.uses_zca or self.uses_drift

    def fourier_parameters(self) -> list[nn.Parameter]:
        """Trainable parameters of `fourier_proj` (use low LR ~5e-5 + grad clipping)."""
        if not hasattr(self, "fourier_proj"):
            return []
        return [p for p in self.fourier_proj.parameters() if p.requires_grad]

    def non_fourier_parameters(self) -> list[nn.Parameter]:
        """All trainable parameters excluding `fourier_proj`."""
        f_ids = {id(p) for p in self.fourier_parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in f_ids]

    def state_tensors_for_sync(self) -> list[torch.Tensor]:
        """All trainable params + ZCA/drift buffers copied during snapshot hard-updates."""
        tensors = list(self.parameters())
        if self.uses_zca:
            tensors.extend([self.zca_mu, self.zca_W])
        if self.uses_drift:
            tensors.extend([self.drift_P, self.drift_g])
        return tensors

    @torch.no_grad()
    def sync_zca_from_(self, whitener: OnlineSPDWhitener) -> None:
        if not self.uses_zca:
            raise ValueError(f"sync_zca_from_ is only valid for zca/zca_fourier/drift_fourier, got mode={self.mode!r}")
        self.zca_mu.copy_(whitener.mu.to(device=self.zca_mu.device, dtype=self.zca_mu.dtype))
        self.zca_W.copy_(whitener.W.to(device=self.zca_W.device, dtype=self.zca_W.dtype))

    @torch.no_grad()
    def sync_drift_from_(self, detector: OnlineDriftDetector) -> None:
        if not self.uses_drift:
            raise ValueError(f"sync_drift_from_ is only valid for drift_fourier, got mode={self.mode!r}")
        self.drift_P.copy_(detector.P.to(device=self.drift_P.device, dtype=self.drift_P.dtype))
        self.drift_g.copy_(detector.g.to(device=self.drift_g.device, dtype=self.drift_g.dtype))

    def config_dict(self) -> dict:
        return {
            "obs_dim": self.obs_dim,
            "mode": self.mode,
            "lin_dim": self.lin_dim,
            "n_fourier": self.n_fourier,
            "fourier_scales": list(self.fourier_scales),
            "learnable_fourier": self.learnable_fourier,
            "pitch_idx": self.pitch_idx,
            "zca_rmax": self.zca_rmax,
            "drift_max_modes": self.drift_max_modes,
        }

    @torch.no_grad()
    def apply_orthogonal_transform_(self, q: torch.Tensor) -> None:
        """Transform input projections/buffers by Q for testing O(d) invariance/equivariance."""
        if self.mode == "rotinv_fourier":
            q_t = q.to(device=self.lin_proj.weight.device, dtype=self.lin_proj.weight.dtype)
            self.lin_proj.weight.copy_(self.lin_proj.weight @ q_t.T)
            self.fourier_proj.weight.copy_(self.fourier_proj.weight @ q_t.T)
        elif self.mode == "zca":
            q_t = q.to(device=self.zca_W.device, dtype=self.zca_W.dtype)
            self.zca_mu.copy_(q_t @ self.zca_mu)
            self.zca_W.copy_(q_t @ self.zca_W @ q_t.T)
        elif self.mode == "zca_fourier":
            q_t = q.to(device=self.zca_W.device, dtype=self.zca_W.dtype)
            self.zca_mu.copy_(q_t @ self.zca_mu)
            self.zca_W.copy_(q_t @ self.zca_W @ q_t.T)
            self.fourier_proj.weight.copy_(self.fourier_proj.weight @ q_t.T)
        elif self.mode == "drift_fourier":
            q_t = q.to(device=self.zca_W.device, dtype=self.zca_W.dtype)
            self.zca_mu.copy_(q_t @ self.zca_mu)
            self.zca_W.copy_(q_t @ self.zca_W @ q_t.T)
            self.drift_P.copy_(self.drift_P @ q_t.T)
        else:
            raise ValueError(f"apply_orthogonal_transform_ not defined for mode={self.mode!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "raw":
            return x
        if self.mode == "sincos_pitch":
            p = x[..., self.pitch_idx : self.pitch_idx + 1]
            return torch.cat([x[..., : self.pitch_idx], torch.sin(p), torch.cos(p), x[..., self.pitch_idx + 1 :]], dim=-1)
        if self.mode == "perdim_fourier":
            feat = torch.cat([symlog(x), torch.sin(x), torch.cos(x)], dim=-1)
            return self.ln(feat)
        if self.mode == "rotinv_fourier":
            lin_feat = self.lin_ln(symlog(self.lin_proj(x)))
            phase = self.fourier_proj(x)
            return torch.cat([lin_feat, torch.sin(phase), torch.cos(phase)], dim=-1)
        if self.mode == "zca":
            return radial_soft_clip(F.linear(x - self.zca_mu, self.zca_W), self.zca_rmax)
        if self.mode == "drift_fourier":
            proj = F.linear(x, self.drift_P)
            xc = x - self.zca_mu
            xc_proj = F.linear(xc, self.drift_P)
            xc_stat = xc - F.linear(xc_proj * self.drift_g, self.drift_P.T)
            z = F.linear(xc_stat, self.zca_W)
            # Also project out drift_P after zca_W so large W eigenvalues along stripped modes
            # cannot amplify float32 cancellation error at huge pitch (e.g. |pitch| = 600 rad).
            z_proj = F.linear(z, self.drift_P)
            z = z - F.linear(z_proj * self.drift_g, self.drift_P.T)
            x_zca = radial_soft_clip(z, self.zca_rmax)
            per = torch.cat([self.drift_g * torch.sin(proj), self.drift_g * torch.cos(proj)], dim=-1)
            return torch.cat([x_zca, per], dim=-1)
        # zca_fourier
        x_zca = radial_soft_clip(F.linear(x - self.zca_mu, self.zca_W), self.zca_rmax)
        phase = self.fourier_proj(x)
        return torch.cat([x_zca, torch.sin(phase), torch.cos(phase)], dim=-1)


class HostObsEncoder:
    """Fast NumPy mirror of `ObsEncoder` supporting all 7 modes on 1D and 2D inputs."""

    def __init__(self, module: ObsEncoder):
        self.module = module
        self.mode = module.mode
        self.obs_dim = module.obs_dim
        self.out_dim = module.out_dim
        self.pitch_idx = module.pitch_idx
        self.zca_rmax = module.zca_rmax
        self._sources: list[torch.Tensor] = []
        if self.mode == "perdim_fourier":
            self._sources = [module.ln.weight, module.ln.bias]
            self.eps = float(module.ln.eps)
        elif self.mode == "rotinv_fourier":
            self._sources = [
                module.lin_proj.weight,
                module.lin_proj.bias,
                module.lin_ln.weight,
                module.lin_ln.bias,
                module.fourier_proj.weight,
                module.fourier_proj.bias,
            ]
            self.eps = float(module.lin_ln.eps)
        elif self.mode == "zca":
            self._sources = [module.zca_mu, module.zca_W]
            self.eps = 1e-5
        elif self.mode == "zca_fourier":
            self._sources = [module.zca_mu, module.zca_W, module.fourier_proj.weight, module.fourier_proj.bias]
            self.eps = 1e-5
        elif self.mode == "drift_fourier":
            self._sources = [module.zca_mu, module.zca_W, module.drift_P, module.drift_g]
            self.eps = 1e-5
        else:
            self.eps = 1e-5
        self._shapes = [tuple(t.shape) for t in self._sources]
        self._flat = np.zeros(sum(int(np.prod(s)) for s in self._shapes), dtype=np.float32)
        self._views: list[np.ndarray] = []
        offset = 0
        for shape in self._shapes:
            size = int(np.prod(shape))
            self._views.append(self._flat[offset : offset + size].reshape(shape))
            offset += size
        if self._sources:
            self.refresh()

    def refresh(self) -> None:
        if not self._sources:
            return
        flat = torch.cat([t.detach().reshape(-1) for t in self._sources])
        self._flat[:] = flat.cpu().numpy()

    def _layer_norm(self, y: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
        mean = y.mean(axis=-1, keepdims=True)
        diff = y - mean
        var = (diff * diff).mean(axis=-1, keepdims=True)
        return (diff / np.sqrt(var + self.eps)) * weight + bias

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.mode == "raw":
            return x
        if self.mode == "sincos_pitch":
            p = x[..., self.pitch_idx : self.pitch_idx + 1]
            return np.concatenate(
                [x[..., : self.pitch_idx], np.sin(p), np.cos(p), x[..., self.pitch_idx + 1 :]], axis=-1
            ).astype(np.float32, copy=False)
        if self.mode == "perdim_fourier":
            ln_w, ln_b = self._views
            feat = np.concatenate([symlog_np(x), np.sin(x), np.cos(x)], axis=-1).astype(np.float32, copy=False)
            return self._layer_norm(feat, ln_w, ln_b).astype(np.float32, copy=False)
        if self.mode == "rotinv_fourier":
            lin_w, lin_b, ln_w, ln_b, f_w, f_b = self._views
            if x.ndim == 1:
                lin = np.dot(lin_w, x) + lin_b
                phase = np.dot(f_w, x) + f_b
            else:
                lin = x @ lin_w.T + lin_b
                phase = x @ f_w.T + f_b
            lin_feat = self._layer_norm(symlog_np(lin), ln_w, ln_b)
            return np.concatenate([lin_feat, np.sin(phase), np.cos(phase)], axis=-1).astype(np.float32, copy=False)
        if self.mode == "zca":
            mu, w = self._views
            xc = x - mu
            z = np.dot(w, xc) if x.ndim == 1 else (xc @ w.T)
            return radial_soft_clip_np(z, self.zca_rmax)
        if self.mode == "drift_fourier":
            mu, w, drift_p, drift_g = self._views
            xc = x - mu
            if x.ndim == 1:
                proj = np.dot(drift_p, x)
                xc_proj = np.dot(drift_p, xc)
                xc_stat = xc - np.dot(xc_proj * drift_g, drift_p)
                z = np.dot(w, xc_stat)
                z_proj = np.dot(drift_p, z)
                z = z - np.dot(z_proj * drift_g, drift_p)
            else:
                proj = x @ drift_p.T
                xc_proj = xc @ drift_p.T
                xc_stat = xc - (xc_proj * drift_g) @ drift_p
                z = xc_stat @ w.T
                z_proj = z @ drift_p.T
                z = z - (z_proj * drift_g) @ drift_p
            x_zca = radial_soft_clip_np(z, self.zca_rmax)
            per = np.concatenate([drift_g * np.sin(proj), drift_g * np.cos(proj)], axis=-1)
            return np.concatenate([x_zca, per], axis=-1).astype(np.float32, copy=False)
        # zca_fourier
        mu, w, f_w, f_b = self._views
        xc = x - mu
        if x.ndim == 1:
            z = np.dot(w, xc)
            phase = np.dot(f_w, x) + f_b
        else:
            z = xc @ w.T
            phase = x @ f_w.T + f_b
        x_zca = radial_soft_clip_np(z, self.zca_rmax)
        return np.concatenate([x_zca, np.sin(phase), np.cos(phase)], axis=-1).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# 4. Networks: Encoder, Actor, TwinCritic, EnsembleLinear, EnsembleActor, EnsembleCritic
# ---------------------------------------------------------------------------
class Encoder(nn.Module):
    """TD7 SALE encoder (shared environment dynamics model across all selves)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        zs_dim: int = 256,
        hdim: int = 256,
        *,
        isotropic_init: bool = False,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)
        if isotropic_init:
            _init_linear_isotropic_(self.zs1)

        self._zs_t_ready = False
        self.register_buffer("_zs1_wt", torch.empty(0), persistent=False)
        self.register_buffer("_zs2_wt", torch.empty(0), persistent=False)
        self.register_buffer("_zs3_wt", torch.empty(0), persistent=False)

    def refresh_fast_cache_(self) -> None:
        if not (self.hdim == 256 and self.zs_dim == 256 and _HAS_TRITON and self.zs1.weight.is_cuda):
            return
        if self._zs1_wt.numel() == 0:
            self._zs1_wt = self.zs1.weight.detach().T.contiguous()
            self._zs2_wt = self.zs2.weight.detach().T.contiguous()
            self._zs3_wt = self.zs3.weight.detach().T.contiguous()
        else:
            self._zs1_wt.copy_(self.zs1.weight.detach().T)
            self._zs2_wt.copy_(self.zs2.weight.detach().T)
            self._zs3_wt.copy_(self.zs3.weight.detach().T)
        self._zs_t_ready = True

    def zs(self, state: torch.Tensor) -> torch.Tensor:
        zs = F.elu(self.zs1(state))
        zs = F.elu(self.zs2(zs))
        return avg_l1_norm(self.zs3(zs))

    def zs_fast(self, state: torch.Tensor) -> torch.Tensor:
        if not (self._zs_t_ready and state.is_cuda and not torch.is_grad_enabled()):
            return self.zs(state)
        x = state.contiguous()
        m, d = x.shape
        out = torch.empty((m, 256), device=x.device, dtype=torch.float32)
        in_pad = ((d + 63) // 64) * 64
        bm = 32 if m >= 512 else 16
        _fused_zs_256_kernel[(triton.cdiv(m, bm),)](
            x,
            self._zs1_wt,
            self.zs1.bias,
            self._zs2_wt,
            self.zs2.bias,
            self._zs3_wt,
            self.zs3.bias,
            out,
            m,
            IN_DIM=d,
            IN_PAD=in_pad,
            BLOCK_M=bm,
            num_warps=4,
            num_stages=2,
        )
        return out

    def zs_pair(self, state: torch.Tensor, next_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        both = self.zs(torch.cat([state, next_state], dim=0))
        zs_s, zs_next = both.chunk(2, dim=0)
        return zs_s, zs_next.detach()

    def zsa(self, zs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        zsa = F.elu(self.zsa1(torch.cat([zs, action], dim=-1)))
        zsa = F.elu(self.zsa2(zsa))
        return self.zsa3(zsa)


class Actor(nn.Module):
    """Single-self (or continuous want-conditioned) TD7 Actor, compatible with v2 checkpoints."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        want_dim: int = 0,
        zs_dim: int = 256,
        hdim: int = 256,
        state_dependent: bool = True,
        *,
        isotropic_init: bool = False,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.want_dim = int(want_dim)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)
        self.state_dependent = bool(state_dependent)
        self.l0 = nn.Linear(state_dim + want_dim, hdim)
        self.l1 = nn.Linear(zs_dim + hdim + want_dim, hdim)
        self.l2 = nn.Linear(hdim, hdim)
        self.l3 = nn.Linear(hdim, action_dim)
        if state_dependent:
            self.l3_logstd = nn.Linear(hdim, action_dim)
        if isotropic_init:
            _init_linear_isotropic_(self.l0)

    def _trunk(self, state: torch.Tensor, zs: torch.Tensor, want: Optional[torch.Tensor]) -> torch.Tensor:
        if self.want_dim > 0:
            if want is None:
                raise ValueError("want tensor required when want_dim > 0")
            a = avg_l1_norm(self.l0(torch.cat([state, want], dim=1)))
            a = torch.cat([a, zs, want], dim=1)
        else:
            a = avg_l1_norm(self.l0(state))
            a = torch.cat([a, zs], dim=1)
        a = F.relu(self.l1(a))
        return F.relu(self.l2(a))

    def mu_only(self, state: torch.Tensor, zs: torch.Tensor, want: Optional[torch.Tensor] = None) -> torch.Tensor:
        return torch.tanh(self.l3(self._trunk(state, zs, want)))

    def forward(
        self, state: torch.Tensor, zs: torch.Tensor, want: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        a = self._trunk(state, zs, want)
        mu = torch.tanh(self.l3(a))
        if not self.state_dependent:
            return mu, None
        log_std = torch.tanh(self.l3_logstd(a))
        return mu, LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1.0)


class EnsembleLinear(nn.Module):
    """`members` independent Linear layers applied to `(members, batch, in)` as one `baddbmm`."""

    def __init__(self, members: int, in_features: int, out_features: int, *, isotropic_init: bool = False):
        super().__init__()
        self.members = int(members)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        bound = in_features**-0.5
        if isotropic_init:
            self.weight = nn.Parameter(torch.empty(members, in_features, out_features).normal_(0.0, bound))
            self.bias = nn.Parameter(torch.zeros(members, 1, out_features))
        else:
            self.weight = nn.Parameter(torch.empty(members, in_features, out_features).uniform_(-bound, bound))
            self.bias = nn.Parameter(torch.empty(members, 1, out_features).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class TwinCritic(nn.Module):
    """Fused twin critic outputting successor features `psi` of shape `(B, 2, out_dim)`."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        out_dim: int,
        zs_dim: int = 256,
        hdim: int = 256,
        *,
        want_dim: Optional[int] = None,
        isotropic_init: bool = False,
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.want_dim = int(out_dim if want_dim is None else want_dim)
        self.hdim = int(hdim)
        in0 = state_dim + action_dim + self.want_dim
        self.q0 = nn.Linear(in0, 2 * hdim)
        self.q1 = EnsembleLinear(2, 2 * zs_dim + hdim + self.want_dim, hdim)
        self.q2 = EnsembleLinear(2, hdim, hdim)
        self.q3 = EnsembleLinear(2, hdim, self.out_dim)
        if isotropic_init:
            _init_linear_isotropic_(self.q0, fan_in=in0)
        else:
            bound = in0**-0.5
            nn.init.uniform_(self.q0.weight, -bound, bound)
            nn.init.uniform_(self.q0.bias, -bound, bound)

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        want: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch = state.shape[0]
        if self.want_dim > 0:
            if want is None:
                raise ValueError("want tensor required when want_dim > 0")
            q0_in = torch.cat([state, action, want], dim=1)
            emb = torch.cat([zsa, zs, want], dim=1).expand(2, batch, -1)
        else:
            q0_in = torch.cat([state, action], dim=1)
            emb = torch.cat([zsa, zs], dim=1).expand(2, batch, -1)
        h = avg_l1_norm(self.q0(q0_in).view(batch, 2, self.hdim)).transpose(0, 1)
        h = F.elu(self.q1(torch.cat([h, emb], dim=2)))
        h = F.elu(self.q2(h))
        return self.q3(h).transpose(0, 1)


def _expand_selves(x: torch.Tensor, num_selves: int) -> torch.Tensor:
    if x.ndim == 2:
        return x.unsqueeze(0).expand(num_selves, -1, -1)
    if x.ndim == 3:
        if x.shape[0] != num_selves:
            raise ValueError(f"Expected dim 0 == {num_selves}, got {tuple(x.shape)}")
        return x
    raise ValueError(f"Expected 2D (B, D) or 3D (K, B, D) tensor, got {tuple(x.shape)}")


class EnsembleActor(nn.Module):
    """K completely decoupled actors executed in parallel via `baddbmm`."""

    def __init__(
        self,
        num_selves: int,
        state_dim: int,
        action_dim: int,
        want_dim: int = 0,
        zs_dim: int = 256,
        hdim: int = 256,
        state_dependent: bool = True,
        *,
        isotropic_init: bool = False,
    ):
        super().__init__()
        self.num_selves = int(num_selves)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.want_dim = int(want_dim)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)
        self.state_dependent = bool(state_dependent)

        self.l0 = EnsembleLinear(self.num_selves, state_dim + want_dim, hdim, isotropic_init=isotropic_init)
        self.l1 = EnsembleLinear(self.num_selves, zs_dim + hdim + want_dim, hdim)
        self.l2 = EnsembleLinear(self.num_selves, hdim, hdim)
        out_dim = 2 * action_dim if state_dependent else action_dim
        self.l3 = EnsembleLinear(self.num_selves, hdim, out_dim)

    def forward(
        self,
        state: torch.Tensor,
        zs: torch.Tensor,
        want: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        s = _expand_selves(state, self.num_selves)
        z = _expand_selves(zs, self.num_selves)
        if self.want_dim > 0:
            if want is None:
                raise ValueError("want tensor required when want_dim > 0")
            w = _expand_selves(want, self.num_selves)
            a = avg_l1_norm(self.l0(torch.cat([s, w], dim=-1)))
            a = torch.cat([a, z, w], dim=-1)
        else:
            a = avg_l1_norm(self.l0(s))
            a = torch.cat([a, z], dim=-1)
        a = F.relu(self.l1(a))
        a = F.relu(self.l2(a))
        out = torch.tanh(self.l3(a))
        if not self.state_dependent:
            return out, None
        mu = out[..., : self.action_dim]
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (out[..., self.action_dim :] + 1.0)
        return mu, log_std


class EnsembleCritic(nn.Module):
    """K completely decoupled twin critics fused into ONE `baddbmm` over `K * num_critics`."""

    def __init__(
        self,
        num_selves: int,
        state_dim: int,
        action_dim: int,
        out_dim: int,
        want_dim: int = 0,
        zs_dim: int = 256,
        hdim: int = 256,
        num_critics: int = 2,
        *,
        isotropic_init: bool = False,
    ):
        super().__init__()
        self.num_selves = int(num_selves)
        self.num_critics = int(num_critics)
        self.total_members = self.num_selves * self.num_critics
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.out_dim = int(out_dim)
        self.want_dim = int(want_dim)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)

        self.q0 = EnsembleLinear(
            self.total_members, state_dim + action_dim + want_dim, hdim, isotropic_init=isotropic_init
        )
        self.q1 = EnsembleLinear(self.total_members, 2 * zs_dim + hdim + want_dim, hdim)
        self.q2 = EnsembleLinear(self.total_members, hdim, hdim)
        self.q3 = EnsembleLinear(self.total_members, hdim, out_dim)

    def _tile_critics(self, x: torch.Tensor) -> torch.Tensor:
        k, b, d = x.shape
        return x.unsqueeze(1).expand(k, self.num_critics, b, d).reshape(self.total_members, b, d)

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        want: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s = _expand_selves(state, self.num_selves)
        a = _expand_selves(action, self.num_selves)
        za = _expand_selves(zsa, self.num_selves)
        z = _expand_selves(zs, self.num_selves)
        b = s.shape[1]

        if self.want_dim > 0:
            if want is None:
                raise ValueError("want tensor required when want_dim > 0")
            w = _expand_selves(want, self.num_selves)
            q0_in = self._tile_critics(torch.cat([s, a, w], dim=-1))
            emb = self._tile_critics(torch.cat([za, z, w], dim=-1))
        else:
            q0_in = self._tile_critics(torch.cat([s, a], dim=-1))
            emb = self._tile_critics(torch.cat([za, z], dim=-1))

        h = avg_l1_norm(self.q0(q0_in))
        h = F.elu(self.q1(torch.cat([h, emb], dim=-1)))
        h = F.elu(self.q2(h))
        psi = self.q3(h)
        return psi.view(self.num_selves, self.num_critics, b, self.out_dim).transpose(1, 2)


# ---------------------------------------------------------------------------
# 5. Fast NumPy host mirrors (single flat D2H copy per refresh)
# ---------------------------------------------------------------------------
def _elu_inplace(x: np.ndarray) -> np.ndarray:
    m = x < 0.0
    if m.any():
        x[m] = np.expm1(x[m])
    return x


def _expand_selves_np(x: np.ndarray, num_selves: int, batch_size: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        return np.broadcast_to(arr[None, None, :], (num_selves, batch_size, arr.shape[0]))
    if arr.ndim == 2:
        if arr.shape[0] != batch_size:
            raise ValueError(
                f"2D array must have shape (B={batch_size}, D), got {tuple(arr.shape)}; "
                f"use expand_self_wants_np(wants, B) for per-self (K, D) wants"
            )
        return np.broadcast_to(arr[None, :, :], (num_selves, batch_size, arr.shape[1]))
    if arr.ndim == 3:
        if arr.shape[0] != num_selves or arr.shape[1] != batch_size:
            raise ValueError(f"Expected (K={num_selves}, B={batch_size}, D), got {tuple(arr.shape)}")
        return arr
    raise ValueError(f"Unsupported ndim={arr.ndim}")


class HostPolicy:
    """Fast NumPy mirror of `[obs_encoder +] fixed_encoder.zs + Actor`."""

    def __init__(self, encoder: Encoder, actor: Actor, obs_encoder: Optional[ObsEncoder] = None):
        self.state_dependent = actor.state_dependent
        self.want_dim = actor.want_dim
        self.state_dim = encoder.zs1.in_features
        self.hdim = encoder.zs1.out_features
        self.zs_dim = encoder.zs3.out_features
        self.action_dim = actor.action_dim
        self.obs_host = HostObsEncoder(obs_encoder) if obs_encoder is not None else None

        head_w = [actor.l3.weight] + ([actor.l3_logstd.weight] if self.state_dependent else [])
        head_b = [actor.l3.bias] + ([actor.l3_logstd.bias] if self.state_dependent else [])
        self._sources = [
            (encoder.zs1.weight,),
            (encoder.zs1.bias,),
            (encoder.zs2.weight,),
            (encoder.zs2.bias,),
            (encoder.zs3.weight,),
            (encoder.zs3.bias,),
            (actor.l0.weight,),
            (actor.l0.bias,),
            (actor.l1.weight,),
            (actor.l1.bias,),
            (actor.l2.weight,),
            (actor.l2.bias,),
            tuple(head_w),
            tuple(head_b),
        ]
        shapes = [(sum(t.shape[0] for t in group),) + tuple(group[0].shape[1:]) for group in self._sources]
        self._flat = np.zeros(sum(int(np.prod(s)) for s in shapes), dtype=np.float32)
        self._views_c: list[np.ndarray] = []
        self._views_t: list[np.ndarray] = []
        offset = 0
        for shape in shapes:
            size = int(np.prod(shape))
            view = self._flat[offset : offset + size].reshape(shape)
            self._views_c.append(view)
            self._views_t.append(view.T if view.ndim == 2 else view)
            offset += size

        self._z1 = np.empty(self.hdim, dtype=np.float32)
        self._z2 = np.empty(self.hdim, dtype=np.float32)
        self._zs = np.empty(self.zs_dim, dtype=np.float32)
        self._a0 = np.empty(self.hdim, dtype=np.float32)
        self._a1 = np.empty(self.hdim, dtype=np.float32)
        self._a2 = np.empty(self.hdim, dtype=np.float32)
        self._in0 = np.empty(self.state_dim + self.want_dim, dtype=np.float32)
        self._in1 = np.empty(self.hdim + self.zs_dim + self.want_dim, dtype=np.float32)
        out_cols = 2 * self.action_dim if self.state_dependent else self.action_dim
        self._out = np.empty(out_cols, dtype=np.float32)

        self.refresh()

    def refresh(self) -> None:
        tensors = [t.detach().reshape(-1) for group in self._sources for t in group]
        if self.obs_host is not None and self.obs_host._sources:
            obs_tensors = [t.detach().reshape(-1) for t in self.obs_host._sources]
            obs_n = self.obs_host._flat.size
            flat = torch.cat(tensors + obs_tensors).cpu().numpy()
            self._flat[:] = flat[:-obs_n]
            self.obs_host._flat[:] = flat[-obs_n:]
        else:
            self._flat[:] = torch.cat(tensors).cpu().numpy()

    def act_1d(self, state: np.ndarray, want: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[np.ndarray]]:
        state = np.asarray(state, dtype=np.float32)
        w1, b1, w2, b2, w3, b3, w0, b0, wl1, bl1, wl2, bl2, wh, bh = self._views_c
        np.dot(w1, state, out=self._z1)
        np.add(self._z1, b1, out=self._z1)
        _elu_inplace(self._z1)
        np.dot(w2, self._z1, out=self._z2)
        np.add(self._z2, b2, out=self._z2)
        _elu_inplace(self._z2)
        np.dot(w3, self._z2, out=self._zs)
        np.add(self._zs, b3, out=self._zs)
        self._zs /= max(float(np.abs(self._zs).mean()), 1e-8)

        if self.want_dim > 0:
            want_f = np.asarray(want, dtype=np.float32)
            self._in0[: self.state_dim] = state
            self._in0[self.state_dim :] = want_f
            np.dot(w0, self._in0, out=self._a0)
        else:
            np.dot(w0, state, out=self._a0)
        np.add(self._a0, b0, out=self._a0)
        self._a0 /= max(float(np.abs(self._a0).mean()), 1e-8)

        self._in1[: self.hdim] = self._a0
        self._in1[self.hdim : self.hdim + self.zs_dim] = self._zs
        if self.want_dim > 0:
            self._in1[self.hdim + self.zs_dim :] = want_f
        np.dot(wl1, self._in1, out=self._a1)
        np.add(self._a1, bl1, out=self._a1)
        np.maximum(self._a1, 0.0, out=self._a1)
        np.dot(wl2, self._a1, out=self._a2)
        np.add(self._a2, bl2, out=self._a2)
        np.maximum(self._a2, 0.0, out=self._a2)
        np.dot(wh, self._a2, out=self._out)
        np.add(self._out, bh, out=self._out)
        np.tanh(self._out, out=self._out)
        mu = self._out[: self.action_dim].copy()
        if not self.state_dependent:
            return mu, None
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (self._out[self.action_dim :] + 1.0)
        return mu, log_std.copy()

    def act_raw_1d(self, raw_obs: np.ndarray, want: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[np.ndarray]]:
        state = self.obs_host(raw_obs) if self.obs_host is not None else np.asarray(raw_obs, dtype=np.float32)
        return self.act_1d(state, want)

    def __call__(self, state: np.ndarray, want: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[np.ndarray]]:
        state = np.asarray(state, dtype=np.float32)
        if state.ndim == 1:
            mu, ls = self.act_1d(state, want)
            return mu[None], (None if ls is None else ls[None])
        w1, b1, w2, b2, w3, b3, w0, b0, wl1, bl1, wl2, bl2, wh, bh = self._views_t
        zs = _elu_inplace(state @ w1 + b1)
        zs = _elu_inplace(zs @ w2 + b2)
        zs = zs @ w3 + b3
        zs /= np.maximum(np.abs(zs).mean(-1, keepdims=True), 1e-8)

        if self.want_dim > 0:
            want = np.asarray(want, dtype=np.float32)
            a = np.concatenate([state, want], axis=1) @ w0 + b0
            a /= np.maximum(np.abs(a).mean(-1, keepdims=True), 1e-8)
            a = np.maximum(np.concatenate([a, zs, want], axis=1) @ wl1 + bl1, 0.0)
        else:
            a = state @ w0 + b0
            a /= np.maximum(np.abs(a).mean(-1, keepdims=True), 1e-8)
            a = np.maximum(np.concatenate([a, zs], axis=1) @ wl1 + bl1, 0.0)
        a = np.maximum(a @ wl2 + bl2, 0.0)
        out = np.tanh(a @ wh + bh)
        mu = out[:, : self.action_dim]
        if not self.state_dependent:
            return mu, None
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (out[:, self.action_dim :] + 1.0)
        return mu, log_std

    def call_raw(self, raw_obs: np.ndarray, want: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[np.ndarray]]:
        state = self.obs_host(raw_obs) if self.obs_host is not None else np.asarray(raw_obs, dtype=np.float32)
        return self(state, want)


class HostEnsemblePolicy:
    """Fast NumPy mirror of `[obs_encoder +] fixed_encoder.zs + EnsembleActor` (K decoupled selves)."""

    def __init__(self, encoder: Encoder, actor: EnsembleActor, obs_encoder: Optional[ObsEncoder] = None):
        self.num_selves = actor.num_selves
        self.state_dependent = actor.state_dependent
        self.want_dim = actor.want_dim
        self.action_dim = actor.action_dim
        self.obs_host = HostObsEncoder(obs_encoder) if obs_encoder is not None else None

        self._sources = [
            encoder.zs1.weight,
            encoder.zs1.bias,
            encoder.zs2.weight,
            encoder.zs2.bias,
            encoder.zs3.weight,
            encoder.zs3.bias,
            actor.l0.weight,
            actor.l0.bias,
            actor.l1.weight,
            actor.l1.bias,
            actor.l2.weight,
            actor.l2.bias,
            actor.l3.weight,
            actor.l3.bias,
        ]
        shapes = [tuple(t.shape) for t in self._sources]
        self._flat = np.zeros(sum(int(np.prod(s)) for s in shapes), dtype=np.float32)
        self._views: list[np.ndarray] = []
        offset = 0
        for shape in shapes:
            size = int(np.prod(shape))
            self._views.append(self._flat[offset : offset + size].reshape(shape))
            offset += size
        self.refresh()

    def refresh(self) -> None:
        tensors = [t.detach().reshape(-1) for t in self._sources]
        if self.obs_host is not None and self.obs_host._sources:
            obs_tensors = [t.detach().reshape(-1) for t in self.obs_host._sources]
            obs_n = self.obs_host._flat.size
            flat = torch.cat(tensors + obs_tensors).cpu().numpy()
            self._flat[:] = flat[:-obs_n]
            self.obs_host._flat[:] = flat[-obs_n:]
        else:
            self._flat[:] = torch.cat(tensors).cpu().numpy()

    def _encode_zs(self, state: np.ndarray) -> np.ndarray:
        w1, b1, w2, b2, w3, b3 = self._views[:6]
        zs = _elu_inplace(state @ w1.T + b1)
        zs = _elu_inplace(zs @ w2.T + b2)
        zs = zs @ w3.T + b3
        zs /= np.maximum(np.abs(zs).mean(-1, keepdims=True), 1e-8)
        return zs

    def act_self(
        self,
        obs: np.ndarray,
        self_idx: int,
        want: Optional[np.ndarray] = None,
        *,
        raw: bool = True,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        arr = np.asarray(obs, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[None]
        state = self.obs_host(arr) if (raw and self.obs_host is not None) else arr
        zs = self._encode_zs(state)
        wl0, bl0, wl1, bl1, wl2, bl2, wl3, bl3 = self._views[6:]
        k = int(self_idx)
        if self.want_dim > 0:
            w = np.asarray(want, dtype=np.float32)
            if w.ndim == 1:
                w = np.broadcast_to(w[None], (state.shape[0], self.want_dim))
            a = np.concatenate([state, w], axis=1) @ wl0[k] + bl0[k, 0]
            a /= np.maximum(np.abs(a).mean(-1, keepdims=True), 1e-8)
            a = np.maximum(np.concatenate([a, zs, w], axis=1) @ wl1[k] + bl1[k, 0], 0.0)
        else:
            a = state @ wl0[k] + bl0[k, 0]
            a /= np.maximum(np.abs(a).mean(-1, keepdims=True), 1e-8)
            a = np.maximum(np.concatenate([a, zs], axis=1) @ wl1[k] + bl1[k, 0], 0.0)
        a = np.maximum(a @ wl2[k] + bl2[k, 0], 0.0)
        out = np.tanh(a @ wl3[k] + bl3[k, 0])
        mu = out[:, : self.action_dim]
        ls = (
            None
            if not self.state_dependent
            else LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (out[:, self.action_dim :] + 1.0)
        )
        if squeeze:
            return mu[0], (None if ls is None else ls[0])
        return mu, ls

    def act_all(
        self,
        obs: np.ndarray,
        wants: Optional[np.ndarray] = None,
        *,
        raw: bool = True,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None]
        state = self.obs_host(arr) if (raw and self.obs_host is not None) else arr
        zs = self._encode_zs(state)
        b = state.shape[0]
        wl0, bl0, wl1, bl1, wl2, bl2, wl3, bl3 = self._views[6:]

        s_k = np.broadcast_to(state[None], (self.num_selves, b, state.shape[1]))
        z_k = np.broadcast_to(zs[None], (self.num_selves, b, zs.shape[1]))
        if self.want_dim > 0:
            if wants is None:
                raise ValueError("wants required when want_dim > 0")
            w_k = _expand_selves_np(wants, self.num_selves, b)
            a = np.matmul(np.concatenate([s_k, w_k], axis=-1), wl0) + bl0
            a /= np.maximum(np.abs(a).mean(-1, keepdims=True), 1e-8)
            a = np.maximum(np.matmul(np.concatenate([a, z_k, w_k], axis=-1), wl1) + bl1, 0.0)
        else:
            a = np.matmul(s_k, wl0) + bl0
            a /= np.maximum(np.abs(a).mean(-1, keepdims=True), 1e-8)
            a = np.maximum(np.matmul(np.concatenate([a, z_k], axis=-1), wl1) + bl1, 0.0)
        a = np.maximum(np.matmul(a, wl2) + bl2, 0.0)
        out = np.tanh(np.matmul(a, wl3) + bl3)
        mu = out[..., : self.action_dim]
        if not self.state_dependent:
            return mu, None
        ls = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (out[..., self.action_dim :] + 1.0)
        return mu, ls


class HostGPIPolicy:
    """CPU NumPy mirror for exact Policy-Side GPI over K decoupled selves (1 flat D2H sync)."""

    def __init__(
        self,
        encoder: Encoder,
        actor: EnsembleActor,
        critic: EnsembleCritic,
        obs_encoder: Optional[ObsEncoder] = None,
        *,
        critic_reduce: str = "min",
    ):
        self.actor_host = HostEnsemblePolicy(encoder, actor, obs_encoder)
        self.num_selves = critic.num_selves
        self.num_critics = critic.num_critics
        self.critic_want_dim = critic.want_dim
        self.critic_reduce = critic_reduce
        self._sources = [
            encoder.zsa1.weight,
            encoder.zsa1.bias,
            encoder.zsa2.weight,
            encoder.zsa2.bias,
            encoder.zsa3.weight,
            encoder.zsa3.bias,
            critic.q0.weight,
            critic.q0.bias,
            critic.q1.weight,
            critic.q1.bias,
            critic.q2.weight,
            critic.q2.bias,
            critic.q3.weight,
            critic.q3.bias,
        ]
        shapes = [tuple(t.shape) for t in self._sources]
        self._flat = np.zeros(sum(int(np.prod(s)) for s in shapes), dtype=np.float32)
        self._views: list[np.ndarray] = []
        offset = 0
        for shape in shapes:
            size = int(np.prod(shape))
            self._views.append(self._flat[offset : offset + size].reshape(shape))
            offset += size
        self.refresh()

    def refresh(self) -> None:
        act_t = [t.detach().reshape(-1) for t in self.actor_host._sources]
        obs_t = (
            [t.detach().reshape(-1) for t in self.actor_host.obs_host._sources]
            if (self.actor_host.obs_host is not None and self.actor_host.obs_host._sources)
            else []
        )
        crit_t = [t.detach().reshape(-1) for t in self._sources]
        flat = torch.cat(act_t + obs_t + crit_t).cpu().numpy()
        n_act = self.actor_host._flat.size
        n_obs = self.actor_host.obs_host._flat.size if obs_t else 0
        self.actor_host._flat[:] = flat[:n_act]
        if obs_t:
            self.actor_host.obs_host._flat[:] = flat[n_act : n_act + n_obs]
        self._flat[:] = flat[n_act + n_obs :]

    def __call__(
        self,
        obs: np.ndarray,
        target_want: Optional[np.ndarray] = None,
        *,
        actor_wants: Optional[np.ndarray] = None,
        critic_wants: Optional[np.ndarray] = None,
        raw: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(obs, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[None]
        state = self.actor_host.obs_host(arr) if (raw and self.actor_host.obs_host is not None) else arr
        zs = self.actor_host._encode_zs(state)
        actions, _ = self.actor_host.act_all(state, wants=actor_wants, raw=False)
        k, b, _ = actions.shape

        wz1, bz1, wz2, bz2, wz3, bz3, wq0, bq0, wq1, bq1, wq2, bq2, wq3, bq3 = self._views
        z_k = np.broadcast_to(zs[None], (k, b, zs.shape[1]))
        zsa = _elu_inplace(np.concatenate([z_k, actions], axis=-1) @ wz1.T + bz1)
        zsa = _elu_inplace(zsa @ wz2.T + bz2)
        zsa = zsa @ wz3.T + bz3

        s_k = np.broadcast_to(state[None], (k, b, state.shape[1]))
        if self.critic_want_dim > 0:
            if critic_wants is None:
                raise ValueError("critic_wants required when critic.want_dim > 0")
            cw = _expand_selves_np(critic_wants, k, b)
            q0_in = np.concatenate([s_k, actions, cw], axis=-1)
            emb = np.concatenate([zsa, z_k, cw], axis=-1)
        else:
            q0_in = np.concatenate([s_k, actions], axis=-1)
            emb = np.concatenate([zsa, z_k], axis=-1)

        c = self.num_critics
        q0_t = np.repeat(q0_in, c, axis=0)
        emb_t = np.repeat(emb, c, axis=0)
        h = np.matmul(q0_t, wq0) + bq0
        h /= np.maximum(np.abs(h).mean(-1, keepdims=True), 1e-8)
        h = _elu_inplace(np.matmul(np.concatenate([h, emb_t], axis=-1), wq1) + bq1)
        h = _elu_inplace(np.matmul(h, wq2) + bq2)
        psi = (np.matmul(h, wq3) + bq3).reshape(k, c, b, -1).transpose(0, 2, 1, 3)

        if target_want is None:
            q_c = psi[..., 0]
        else:
            tw = np.asarray(target_want, dtype=np.float32)
            if tw.ndim == 1:
                q_c = (psi * tw[None, None, None, :]).sum(-1)
            elif tw.ndim == 2:
                q_c = (psi * tw[None, :, None, :]).sum(-1)
            elif tw.ndim == 3:
                q_c = (psi * tw[:, :, None, :]).sum(-1)
            else:
                raise ValueError(f"Unsupported target_want ndim={tw.ndim}")

        all_q = q_c.min(axis=-1) if self.critic_reduce == "min" else q_c.mean(axis=-1)
        best_k = np.argmax(all_q, axis=0)
        best_action = actions[best_k, np.arange(b)]
        if squeeze:
            return best_action[0], best_k[0], all_q[:, 0]
        return best_action, best_k, all_q


# ---------------------------------------------------------------------------
# 6. Stationary scaling, per-component & radial bounds, reward orthogonalization, GPI
# ---------------------------------------------------------------------------
class StationaryFeatureScaler:
    """O(episode_len) Welford feature/reward scaler that freezes after warmup."""

    def __init__(
        self,
        feat_dim: int,
        device: torch.device | str = "cuda",
        *,
        eps: float = 1e-3,
        unit_scale: bool = False,
    ):
        self.feat_dim = int(feat_dim)
        self.device = torch.device(device)
        self.eps = float(eps)
        self.unit_scale = bool(unit_scale)
        self.frozen = False

        self.count = 0
        # Keep float64 Welford accumulators on CPU when on CUDA (avoids ~100MB CUDA FP64 kernel load).
        self._math_device = torch.device("cpu") if (self.device.type == "cuda" and self.feat_dim <= 1024) else self.device
        self._mean_f64 = torch.zeros(self.feat_dim, dtype=torch.float64, device=self._math_device)
        self._m2_f64 = torch.zeros(self.feat_dim, dtype=torch.float64, device=self._math_device)
        self._r_mean_f64 = torch.zeros((), dtype=torch.float64, device=self._math_device)
        self._r_m2_f64 = torch.zeros((), dtype=torch.float64, device=self._math_device)

        self.mean = torch.zeros(self.feat_dim, dtype=torch.float32, device=self.device)
        self.std = torch.ones(self.feat_dim, dtype=torch.float32, device=self.device)
        self.reward_std = torch.ones((), dtype=torch.float32, device=self.device)
        self.scale = torch.ones(self.feat_dim, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def update(self, feats: torch.Tensor, rewards: torch.Tensor) -> None:
        if self.frozen or feats.shape[0] == 0:
            return
        x = feats.detach().to(device=self._math_device).to(dtype=torch.float64)
        r = rewards.detach().reshape(-1).to(device=self._math_device).to(dtype=torch.float64)
        nb = x.shape[0]
        na = self.count
        ntot = na + nb

        xb_mean = x.mean(dim=0)
        xb_m2 = ((x - xb_mean) ** 2).sum(dim=0)
        rb_mean = r.mean()
        rb_m2 = ((r - rb_mean) ** 2).sum()

        if na == 0:
            self._mean_f64.copy_(xb_mean)
            self._m2_f64.copy_(xb_m2)
            self._r_mean_f64.copy_(rb_mean)
            self._r_m2_f64.copy_(rb_m2)
        else:
            delta_x = xb_mean - self._mean_f64
            self._mean_f64.add_(delta_x * (nb / ntot))
            self._m2_f64.add_(xb_m2 + delta_x.pow(2) * (na * nb / ntot))

            delta_r = rb_mean - self._r_mean_f64
            self._r_mean_f64.add_(delta_r * (nb / ntot))
            self._r_m2_f64.add_(rb_m2 + delta_r * delta_r * (na * nb / ntot))

        self.count = ntot
        denom = max(ntot - 1, 1)
        std_x = torch.sqrt((self._m2_f64 / denom).clamp(min=0.0)).to(torch.float32).clamp(min=self.eps)
        std_r = torch.sqrt((self._r_m2_f64 / denom).clamp(min=0.0)).to(torch.float32).clamp(min=self.eps)
        scale_val = (1.0 / std_x) if self.unit_scale else (std_r / std_x)
        self.mean.copy_(self._mean_f64.to(torch.float32))
        self.std.copy_(std_x)
        self.reward_std.copy_(std_r)
        self.scale.copy_(scale_val)

    def freeze(self) -> None:
        self.frozen = True

    def transform(self, feats: torch.Tensor) -> torch.Tensor:
        return (feats - self.mean) * self.scale

    def make_felt(self, reward: torch.Tensor, next_feats: torch.Tensor) -> torch.Tensor:
        if reward.ndim == 1:
            reward = reward.unsqueeze(-1)
        return torch.cat([reward, self.transform(next_feats)], dim=-1)


class PerComponentTargetBounds:
    """Per-component (and optionally per-self `(K, D)`) value-clipping bounds (CUDA-graph safe)."""

    def __init__(self, shape: int | Sequence[int], device: torch.device | str = "cuda"):
        self.shape = (int(shape),) if isinstance(shape, int) else tuple(int(s) for s in shape)
        self.device = torch.device(device)
        self.running_min = torch.full(self.shape, 1e8, dtype=torch.float32, device=self.device)
        self.running_max = torch.full(self.shape, -1e8, dtype=torch.float32, device=self.device)
        self.min_target = torch.zeros(self.shape, dtype=torch.float32, device=self.device)
        self.max_target = torch.zeros(self.shape, dtype=torch.float32, device=self.device)

    def state_tensors(self) -> list[torch.Tensor]:
        return [self.running_min, self.running_max, self.min_target, self.max_target]

    def _view_for(self, bound: torch.Tensor, target_ndim: int) -> torch.Tensor:
        if len(self.shape) == 2 and target_ndim > 2:
            return bound.view(self.shape[0], *([1] * (target_ndim - 2)), self.shape[1])
        return bound

    @torch.no_grad()
    def update(self, targets: torch.Tensor, reduce_dims: int | Sequence[int] = 0) -> None:
        dims = (reduce_dims,) if isinstance(reduce_dims, int) else tuple(reduce_dims)
        t_min = targets.amin(dim=dims)
        t_max = targets.amax(dim=dims)
        torch.minimum(self.running_min, t_min, out=self.running_min)
        torch.maximum(self.running_max, t_max, out=self.running_max)

    @torch.no_grad()
    def sync(self) -> None:
        self.min_target.copy_(self.running_min)
        self.max_target.copy_(self.running_max)

    def clamp(self, x: torch.Tensor) -> torch.Tensor:
        lo = self._view_for(self.min_target, x.ndim)
        hi = self._view_for(self.max_target, x.ndim)
        return torch.clamp(x, min=lo, max=hi)

    def bound_for_want(self, want: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lo = self._view_for(self.min_target, want.ndim)
        hi = self._view_for(self.max_target, want.ndim)
        w_pos = want.clamp(min=0.0)
        w_neg = want.clamp(max=0.0)
        q_lo = (w_pos * lo + w_neg * hi).sum(dim=-1)
        q_hi = (w_pos * hi + w_neg * lo).sum(dim=-1)
        return q_lo, q_hi


class RadialTargetBounds:
    """Exact O(d)-invariant running max L2-norm value clipper (CUDA-graph safe).

    Tracks `running_max_norm` over successor feature vectors (either global scalar when
    `num_selves is None` or per-self `(K,)` when `num_selves=K`), syncs to `max_norm` on
    `sync()`, and scales down only vectors whose L2 norm exceeds `max_norm`.
    """

    def __init__(
        self,
        num_selves: Optional[int] = None,
        device: torch.device | str = "cuda",
        *,
        init_bound: float = 10.0,
        eps: float = 1e-8,
    ):
        self.num_selves = None if num_selves is None else int(num_selves)
        self.shape = () if self.num_selves is None else (self.num_selves,)
        self.device = torch.device(device)
        self.init_bound = float(init_bound)
        self.eps = float(eps)

        self.running_max_norm = torch.full(self.shape, self.init_bound, dtype=torch.float32, device=self.device)
        self.max_norm = torch.full(self.shape, self.init_bound, dtype=torch.float32, device=self.device)

    def state_tensors(self) -> list[torch.Tensor]:
        return [self.running_max_norm, self.max_norm]

    @torch.no_grad()
    def update(self, psi_vec: torch.Tensor, reduce_dims: Optional[int | Sequence[int]] = None) -> None:
        norms = torch.linalg.vector_norm(psi_vec, dim=-1)
        if reduce_dims is not None:
            dims = (reduce_dims,) if isinstance(reduce_dims, int) else tuple(reduce_dims)
            batch_max = norms.amax(dim=dims)
        elif self.num_selves is None:
            batch_max = norms.amax()
        else:
            if norms.ndim < 2 or norms.shape[0] != self.num_selves:
                raise ValueError(f"Expected leading dim K={self.num_selves}, got psi_vec={tuple(psi_vec.shape)}")
            dims = tuple(range(1, norms.ndim))
            batch_max = norms.amax(dim=dims)
        torch.maximum(self.running_max_norm, batch_max, out=self.running_max_norm)

    @torch.no_grad()
    def sync(self) -> None:
        self.max_norm.copy_(self.running_max_norm)

    def clamp(self, psi_vec: torch.Tensor) -> torch.Tensor:
        norms = torch.linalg.vector_norm(psi_vec, dim=-1, keepdim=True)
        if self.num_selves is None:
            bound = self.max_norm
        else:
            if psi_vec.shape[0] != self.num_selves:
                raise ValueError(f"Expected leading dim K={self.num_selves}, got {tuple(psi_vec.shape)}")
            bound = self.max_norm.view(self.num_selves, *([1] * (psi_vec.ndim - 1)))
        scale = torch.clamp(bound / norms.clamp(min=self.eps), max=1.0)
        return psi_vec * scale


def project_orthogonal_to_reward(
    phi: torch.Tensor,
    reward: torch.Tensor,
    *,
    ridge: float = 1e-6,
    center: bool = True,
    return_beta: bool = False,
):
    r = reward.reshape(-1, 1).to(phi.dtype)
    if center:
        phi_c = phi - phi.mean(dim=0, keepdim=True)
        r_c = r - r.mean(dim=0, keepdim=True)
    else:
        phi_c = phi
        r_c = r
    var_r = (r_c * r_c).mean()
    cov_pr = (phi_c * r_c).mean(dim=0)
    beta = cov_pr / (var_r + ridge)
    phi_perp = phi_c - r_c * beta.unsqueeze(0)
    if return_beta:
        return phi_perp, beta
    return phi_perp


class RewardOrthogonalizer:
    """Online/frozen basis-invariant projection of features `phi` orthogonal to reward `r`."""

    def __init__(
        self,
        feat_dim: int,
        device: torch.device | str = "cuda",
        *,
        ridge: float = 1e-6,
        track_cov: bool = False,
    ):
        self.feat_dim = int(feat_dim)
        self.device = torch.device(device)
        self.ridge = float(ridge)
        self.track_cov = bool(track_cov)
        self.frozen = False

        self.count = 0
        self._math_device = torch.device("cpu") if (self.device.type == "cuda" and self.feat_dim <= 256) else self.device
        self._mean_phi = torch.zeros(self.feat_dim, dtype=torch.float64, device=self._math_device)
        self._mean_r = torch.zeros((), dtype=torch.float64, device=self._math_device)
        self._m2_r = torch.zeros((), dtype=torch.float64, device=self._math_device)
        self._c_pr = torch.zeros(self.feat_dim, dtype=torch.float64, device=self._math_device)
        self._c_pp = (
            torch.zeros(self.feat_dim, self.feat_dim, dtype=torch.float64, device=self._math_device)
            if self.track_cov
            else None
        )

        self.mean_phi = torch.zeros(self.feat_dim, dtype=torch.float32, device=self.device)
        self.mean_r = torch.zeros((), dtype=torch.float32, device=self.device)
        self.beta = torch.zeros(self.feat_dim, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def update(self, phi: torch.Tensor, reward: torch.Tensor) -> None:
        if self.frozen or phi.shape[0] == 0:
            return
        x = phi.detach().to(device=self._math_device).to(dtype=torch.float64)
        r = reward.detach().reshape(-1).to(device=self._math_device).to(dtype=torch.float64)
        nb = x.shape[0]
        na = self.count
        ntot = na + nb

        xb_mean = x.mean(dim=0)
        rb_mean = r.mean()
        dx_b = x - xb_mean
        dr_b = r - rb_mean
        rb_m2 = (dr_b * dr_b).sum()
        cb_pr = (dx_b * dr_b.unsqueeze(1)).sum(dim=0)
        cb_pp = (dx_b.T @ dx_b) if self.track_cov else None

        if na == 0:
            self._mean_phi.copy_(xb_mean)
            self._mean_r.copy_(rb_mean)
            self._m2_r.copy_(rb_m2)
            self._c_pr.copy_(cb_pr)
            if self.track_cov:
                self._c_pp.copy_(cb_pp)
        else:
            delta_x = xb_mean - self._mean_phi
            delta_r = rb_mean - self._mean_r
            factor = na * nb / ntot
            self._mean_phi.add_(delta_x * (nb / ntot))
            self._mean_r.add_(delta_r * (nb / ntot))
            self._m2_r.add_(rb_m2 + delta_r * delta_r * factor)
            self._c_pr.add_(cb_pr + delta_x * delta_r * factor)
            if self.track_cov:
                self._c_pp.add_(cb_pp + torch.outer(delta_x, delta_x) * factor)

        self.count = ntot
        denom = max(ntot, 1)
        var_r = self._m2_r / denom
        cov_pr = self._c_pr / denom
        beta_f64 = cov_pr / (var_r + self.ridge)
        self.mean_phi.copy_(self._mean_phi.to(torch.float32))
        self.mean_r.copy_(self._mean_r.to(torch.float32))
        self.beta.copy_(beta_f64.to(torch.float32))

    def freeze(self) -> None:
        self.frozen = True

    def project(self, phi: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
        if reward.ndim == 1:
            r = reward.view(*([1] * (phi.ndim - 2)), reward.shape[0], 1)
        elif reward.ndim == 2 and reward.shape[-1] == 1 and phi.ndim >= 2:
            r = reward.view(*([1] * (phi.ndim - 2)), reward.shape[0], 1)
        elif reward.ndim == phi.ndim - 1:
            r = reward.unsqueeze(-1)
        elif reward.ndim == phi.ndim:
            r = reward
        else:
            raise ValueError(f"Incompatible shapes: phi={tuple(phi.shape)}, reward={tuple(reward.shape)}")
        return (phi - self.mean_phi) - (r - self.mean_r) * self.beta

    @torch.no_grad()
    def reward_direction(self, ridge: float = 1e-4) -> torch.Tensor:
        if not self.track_cov:
            raise RuntimeError("reward_direction requires track_cov=True")
        denom = max(self.count, 1)
        cov_pp = self._c_pp / denom
        cov_pr = self._c_pr / denom
        eye = torch.eye(self.feat_dim, dtype=torch.float64, device=self._math_device)
        w_r = torch.linalg.solve(cov_pp + ridge * eye, cov_pr)
        return w_r.to(dtype=torch.float32).to(device=self.device)


class GPIResult(NamedTuple):
    best_k: torch.Tensor
    best_action: torch.Tensor
    best_q: torch.Tensor
    all_q: torch.Tensor
    best_psi: torch.Tensor


def policy_side_gpi(
    psi: torch.Tensor,
    actions: torch.Tensor,
    want: Optional[torch.Tensor] = None,
    *,
    critic_reduce: str = "min",
) -> GPIResult:
    if psi.ndim != 4:
        raise ValueError(f"Expected psi (K, B, C, D), got {tuple(psi.shape)}")
    if actions.ndim != 3:
        raise ValueError(f"Expected actions (K, B, A), got {tuple(actions.shape)}")
    k, b, c, d = psi.shape
    a_dim = actions.shape[2]

    if want is None:
        q_c = psi[..., 0]
    elif want.ndim == 1:
        q_c = (psi * want.view(1, 1, 1, d)).sum(-1)
    elif want.ndim == 2:
        if want.shape != (b, d):
            raise ValueError(f"2D want must have shape (B={b}, D={d}), got {tuple(want.shape)}")
        q_c = (psi * want.view(1, b, 1, d)).sum(-1)
    else:
        raise ValueError(f"Expected want (D,) or (B, D), got {tuple(want.shape)}")

    if critic_reduce == "min":
        all_q = q_c.amin(dim=-1)
    elif critic_reduce == "mean":
        all_q = q_c.mean(dim=-1)
    else:
        raise ValueError(f"critic_reduce must be 'min' or 'mean', got {critic_reduce!r}")

    best_k = all_q.argmax(dim=0)
    best_q = all_q.gather(0, best_k.unsqueeze(0)).squeeze(0)
    best_action = actions.gather(0, best_k.view(1, b, 1).expand(1, b, a_dim)).squeeze(0)
    best_psi = psi.gather(0, best_k.view(1, b, 1, 1).expand(1, b, c, d)).squeeze(0)
    return GPIResult(best_k=best_k, best_action=best_action, best_q=best_q, all_q=all_q, best_psi=best_psi)


@torch.no_grad()
def evaluate_policy_side_gpi(
    encoder: Encoder,
    ensemble_actor: EnsembleActor,
    ensemble_critic: EnsembleCritic,
    state: torch.Tensor,
    *,
    obs_encoder: Optional[ObsEncoder] = None,
    want: Optional[torch.Tensor] = None,
    critic_reduce: str = "min",
    actor_wants: Optional[torch.Tensor] = None,
    critic_wants: Optional[torch.Tensor] = None,
) -> GPIResult:
    enc_s = obs_encoder(state) if obs_encoder is not None else state
    zs = encoder.zs(enc_s)
    actions, _ = ensemble_actor(enc_s, zs, actor_wants)
    k, b, _ = actions.shape
    zs_k = zs.unsqueeze(0).expand(k, b, -1)
    zsa = encoder.zsa(zs_k.reshape(k * b, -1), actions.reshape(k * b, -1)).view(k, b, -1)
    psi = ensemble_critic(enc_s, actions, zsa, zs_k, critic_wants)
    return policy_side_gpi(psi, actions, want=want, critic_reduce=critic_reduce)


# ---------------------------------------------------------------------------
# 7. Multi-step CUDA graph capture & burst runner
# ---------------------------------------------------------------------------
class MultiStepGraphRunner:
    """Captures single-step, multi-step unrolled block, and hard-update CUDA graphs."""

    def __init__(
        self,
        critic_step_fn: Callable[[], None],
        full_step_fn: Callable[[], None],
        hard_update_fn: Callable[[], None],
        *,
        optimizers: Sequence[torch.optim.Optimizer],
        state_tensors: Sequence[torch.Tensor] = (),
        target_modules: Sequence[nn.Module] = (),
        policy_freq: int = 2,
        target_update_rate: int = 250,
        block_steps: int = 10,
        warmup: int = 3,
    ):
        self.policy_freq = int(policy_freq)
        self.target_update_rate = int(target_update_rate)
        self.block_steps = int(block_steps)
        if self.block_steps < 1 or self.block_steps % self.policy_freq != 0:
            raise ValueError(f"block_steps ({self.block_steps}) must be a positive multiple of policy_freq ({self.policy_freq})")
        if self.target_update_rate % self.policy_freq != 0:
            raise ValueError("target_update_rate must be a multiple of policy_freq")

        all_state = list(state_tensors)
        for mod in target_modules:
            all_state.extend(mod.parameters())
            all_state.extend(b for b in mod.buffers() if b.numel() > 0)

        step_fns = [critic_step_fn, full_step_fn, hard_update_fn]
        self._has_block = self.block_steps > self.policy_freq
        if self._has_block:
            n_cycles = self.block_steps // self.policy_freq

            def block_fn():
                for _ in range(n_cycles):
                    for _ in range(self.policy_freq - 1):
                        critic_step_fn()
                    full_step_fn()

            step_fns.append(block_fn)

        graphs = capture_steps(step_fns, optimizers=list(optimizers), state_tensors=all_state, warmup=warmup)
        self.g_critic = graphs[0]
        self.g_full = graphs[1]
        self.g_hard_update = graphs[2]
        self.g_block = graphs[3] if self._has_block else None
        self._window = ReplayWindow(depth=2) if getattr(torch.version, "hip", None) is not None else None
        self.training_steps = 0

    def _replay(self, graph: torch.cuda.CUDAGraph) -> None:
        if self._window is not None:
            self._window.replay(graph)
        else:
            graph.replay()

    def run_burst(self, steps: int) -> int:
        rem = int(steps)
        pf = self.policy_freq
        tur = self.target_update_rate
        bs = self.block_steps
        while rem > 0:
            until_hard = tur - (self.training_steps % tur)
            if self._has_block and (self.training_steps % pf == 0) and rem >= bs and until_hard >= bs:
                self._replay(self.g_block)
                self.training_steps += bs
                rem -= bs
            else:
                self.training_steps += 1
                rem -= 1
                if self.training_steps % pf == 0:
                    self._replay(self.g_full)
                else:
                    self._replay(self.g_critic)
            if self.training_steps % tur == 0:
                self._replay(self.g_hard_update)
        return self.training_steps


__all__ = [
    "LOG_STD_MIN",
    "LOG_STD_MAX",
    "OBS_MODES",
    "avg_l1_norm",
    "symlog",
    "symlog_np",
    "radial_soft_clip",
    "radial_soft_clip_np",
    "lap_huber",
    "expand_self_wants",
    "expand_self_wants_np",
    "judge",
    "make_orthogonal_matrix",
    "HierarchicalLAPBuffer",
    "OnlineSPDWhitener",
    "OnlineDriftDetector",
    "HostWhitener",
    "apply_matrix_popart_",
    "ObsEncoder",
    "HostObsEncoder",
    "Encoder",
    "Actor",
    "EnsembleLinear",
    "TwinCritic",
    "EnsembleActor",
    "EnsembleCritic",
    "HostPolicy",
    "HostEnsemblePolicy",
    "HostGPIPolicy",
    "StationaryFeatureScaler",
    "PerComponentTargetBounds",
    "RadialTargetBounds",
    "project_orthogonal_to_reward",
    "RewardOrthogonalizer",
    "GPIResult",
    "policy_side_gpi",
    "evaluate_policy_side_gpi",
    "MultiStepGraphRunner",
]
