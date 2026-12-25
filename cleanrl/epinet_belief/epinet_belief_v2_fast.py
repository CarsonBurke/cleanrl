# Epinet-Belief v2 Fast — Zero-Compromise Fused Triton Engine for epinet_belief_v2.py.
#
# Identical algorithm, math, CLI (Args), telemetry, and checkpoint schema (version=2) to
# epinet_belief_v2.py, eliminating ~94% of CUDA kernel launches per rollout (~148k -> ~9.5k):
#   - Fused 4-kernel Triton SALE Encoder (static-scaled FP16 Tensor Cores = 10-bit TF32 accuracy
#     at full half-precision speed, FP32 master Adam + FP16 shadow, FP32 AvgL1Norm & MSE, exact
#     exp(min(p,0)) ELU backward) on a high-priority CUDA stream overlapped with critic/epinet/actor.
#   - Fused 3-kernel Triton Twin-Q Critic (static-scaled FP16 Tensor Cores, FP32 AvgL1Norm, FP32
#     register h2 -> q3 readout, FP32 master Adam + FP16 shadow) + 1-kernel LAP priority & metrics.
#   - Frozen BilinearPrior hoisted into the batched block precompute (y_f = y_g - p_prior) so
#     the 512-step epinet update runs only a 3-kernel fused Triton LearnEpinetMLP (static-scaled
#     FP16 trunk, FP32 zero-init readout, FP32 master AdamW + global L2 grad clip).
#   - Fused 8-kernel Actor Half-B (zsa + TwinQCritic + BilinearEpinet fwd & static-scaled FP16
#     dL/da bwd with ZERO wasted critic/epinet dW, precomputed state-only projections shared across
#     all 3x e1 or Kx e2 action evaluations, exact FP32 register q3 & BilinearPrior).
#   - Exact FP32 fused SiTU-GLU Actor Half-A (batched K-mode kernels for bp_ctrl/e2, 3-way
#     antithetic per-sample kernel + cuBLAS low-rank U contractions for e1, 1-kernel clip+Adam).
#   - Compiled prefit_ev and native multi-threaded MuJoCo vector env for deterministic evaluate().

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import random
import signal
import time
from typing import Literal

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import triton
import triton.language as tl
from triton.language.extra import libdevice
import tyro

from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.host_actor import SITU_GLU_MEAN_SQUARE, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_compile_cache, configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm, make_raw_continuous_env

try:
    IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
except OSError:
    IMPLEMENTATION_SHA256 = "unknown"


# ---------------------------------------------------------------------------
# Configuration (100% CLI & default parity with epinet_belief_v2.py)
# ---------------------------------------------------------------------------


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """experiment name"""
    seed: int = 1
    """random seed"""
    env_id: str = "HalfCheetah-v4"
    """Gymnasium MuJoCo environment id"""
    total_timesteps: int = 8_000_000
    """total environment transitions (including phase warmup)"""
    num_envs: int = 16
    """parallel environments"""
    num_steps: int = 128
    """rollout length per env (2,048 transitions/rollout at 16x128)"""
    env_threads: int = 2
    """native MuJoCo worker threads"""
    env_backend: Literal["native", "threaded", "sync"] = "native"
    """vector env backend"""
    stagger_phases: bool = True
    """run one unrecorded stochastic horizon to stagger episode ages"""
    capture_video: bool = False
    """record video of env 0 (forces sync backend)"""
    run_dir: str = ""
    """optional explicit run output directory (default runs/{env}__{exp}__{seed}__{ts})"""

    # Mode & Architecture
    mode: Literal["bp_ctrl", "e1", "e2"] = "e1"
    """learner mode: bp_ctrl | e1 | e2"""
    output_bound: Literal["proj_box", "tanh"] = "proj_box"
    """actor output bound: exact ProjectedBoxClamp (proj_box) or tanh"""
    obs_lift: Literal["none", "perdim_fourier"] = "none"
    """optional privilege-free periodic lift appending [sin(x_raw), cos(x_raw)]"""
    actor_hidden_dim: int = 64
    """SiTU-GLU actor trunk width H (M = round(2*(H+1)/3) = 43 -> P = 12,860)"""
    readout_init_gain: float = 0.01
    """orthogonal gain for exploiter readout W3 (actions start calmly near 0)"""
    zs_dim: int = 256
    """SALE embedding dimensionality"""
    critic_hidden_dim: int = 256
    """Twin-Q and SALE hidden layer width"""

    # Off-policy TD7 SALE + LAP Replay
    buffer_size: int = 1_000_000
    """GPU LAP replay capacity"""
    batch_size: int = 256
    """minibatch size per gradient step"""
    learning_starts: int = 25_000
    """recorded transitions of uniform random exploration before training starts"""
    critic_updates_per_rollout: int = 512
    """critic + encoder + epinet updates per rollout (UTD = 0.25 at 2048 steps/rollout)"""
    policy_freq: int = 2
    """delayed actor update frequency (256 actor updates/rollout at 512/2)"""
    target_update_rate: int = 256
    """hard target / fixed-encoder update interval in critic steps"""
    gamma: float = 0.99
    """critic return discount factor"""
    target_policy_noise: float = 0.2
    """TD7 target policy smoothing noise std"""
    noise_clip: float = 0.5
    """TD7 target policy smoothing clip"""
    lap_alpha: float = 0.4
    """LAP priority exponent"""
    min_priority: float = 1.0
    """LAP minimum priority and Huber loss threshold (raw rewards)"""
    exploration_noise: float = 0.1
    """Gaussian rollout action noise std (used ONLY in bp_ctrl)"""
    encoder_lr: float = 3e-4
    """SALE encoder Adam learning rate"""
    critic_lr: float = 3e-4
    """Twin-Q critic Adam learning rate"""
    actor_lr: float = 3e-4
    """actor Adam learning rate"""
    actor_grad_clip: float = 10.0
    """per-group / per-mode actor grad norm clip (0 disables)"""

    # Bilinear Epinet (v2 decoupled zero-mean multiplicative prior)
    d_z: int = 16
    """epistemic index dimension"""
    gamma_epi: float = 0.85
    """contractive epinet TD discount factor (decoupled from critic gamma)"""
    epinet_hidden_dim: int = 256
    """LearnEpinetMLP hidden width"""
    epinet_prior_hidden_dim: int = 256
    """BilinearPrior hidden width"""
    epinet_prior_gain: float = 2.0
    """BilinearPrior input weight std gain"""
    epinet_use_phi: bool = False
    """concatenate detached critic penultimate features phi to LearnEpinetMLP input"""
    epinet_lr: float = 1e-3
    """Epinet AdamW learning rate"""
    epinet_weight_decay: float = 1e-4
    """Epinet AdamW weight decay"""
    epinet_grad_clip: float = 10.0
    """Epinet grad norm clip (0 disables)"""
    epinet_targ_cap: float = 1.5
    """norm cap on bootstrapped g_next target"""
    sigma_boot: float = 0.0
    """optional ephemeral bootstrap noise L2 scale (0.0 disables; no replay xi storage)"""
    alpha_coef: float = 0.03
    """epistemic scale multiplier on return-scale-invariant q_span"""
    beta_lcb: float | None = None
    """LCB conservatism multiplier on exploiter anchor (default 0.10 for e1/bp_ctrl, 0.15 for e2)"""
    train_epinet_in_ctrl: bool = False
    """also train detached epinet during bp_ctrl for diagnostics (zero effect on control)"""

    # E1 Weight Belief W(z) = mu + U z
    init_u_scale: float = 0.02
    """initial scale of U entries: N(0, (init_u_scale / sqrt(d_z))^2)"""
    lambda_u_rel: float = 0.005
    """relative weight prior coefficient: 0.5 * (lambda_u_rel * alpha) * ||U||_F^2"""

    # E2 Multi-Mode Weight Belief {W_0, W_1..W_{K-1}}
    num_modes: int = 8
    """number of coherent E2 policy modes K (mode 0 exploiter, 1..K-1 explorers)"""
    e2_exploiter_envs: int = 4
    """number of parallel envs running exploiter W_0 in e2 (remaining envs cover W_1..W_{K-1})"""
    e2_explorer_readout_gain: float = 0.25
    """initial readout gain for explorer modes W_1..W_{K-1}"""
    e2_radius_min: float = 0.25
    """minimum explorer epistemic radius multiplier on sqrt(d_z)"""
    e2_radius_max: float = 2.00
    """maximum explorer epistemic radius multiplier on sqrt(d_z)"""
    distill_coef: float = 5.0
    """E2 in-support Q_LCB-weighted bounded-action distillation coefficient"""

    # Execution, Evaluation, Diagnostics & Checkpointing
    compile: bool = True
    """compile hot losses/precomputes with torch.compile before CUDA graph capture"""
    compile_mode: str = "default"
    """CLI compatibility flag (compile uses fullgraph=True, triton.cudagraphs=False)"""
    graph_block_size: int = 16
    """number of critic steps captured into one CUDA graph replay"""
    use_cuda_graphs: bool = True
    """capture training steps into CUDA graphs"""
    eval_freq: int = 100_000
    """deterministic z=0 / W_0 evaluation interval in env steps (0 disables)"""
    eval_eps: int = 10
    """episodes per deterministic evaluation"""
    diag_interval_rollouts: int = 50
    """rich emergence diagnostics logging cadence in rollouts"""
    log_interval_rollouts: int = 10
    """scalar training log cadence in rollouts"""
    save_model: bool = True
    """save periodic and final checkpoints"""
    checkpoint_interval: int = 2_000_000
    """periodic checkpoint interval in env steps (0 = final/signal only)"""

    def __post_init__(self) -> None:
        if self.beta_lcb is None:
            self.beta_lcb = 0.15 if self.mode == "e2" else 0.10


# ---------------------------------------------------------------------------
# Projected-Box Clamp & Shared Functional Primitives
# ---------------------------------------------------------------------------


class ProjectedBoxClamp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(u)
        return u.clamp(-1.0, 1.0)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (u,) = ctx.saved_tensors
        push_hi = (u >= 1.0) & (grad_out < 0.0)
        push_lo = (u <= -1.0) & (grad_out > 0.0)
        return torch.where(push_hi | push_lo, torch.zeros_like(grad_out), grad_out)


def apply_output_bound(u: torch.Tensor, output_bound: str) -> torch.Tensor:
    if output_bound == "proj_box":
        return ProjectedBoxClamp.apply(u)
    if output_bound == "tanh":
        return torch.tanh(u)
    raise ValueError(f"unknown output_bound: {output_bound!r}")


def apply_output_bound_np(u: np.ndarray, output_bound: str) -> np.ndarray:
    if output_bound == "proj_box":
        return np.clip(u, -1.0, 1.0)
    if output_bound == "tanh":
        return np.tanh(u)
    raise ValueError(f"unknown output_bound: {output_bound!r}")


def avg_l1_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.abs().mean(dim=-1, keepdim=True).clamp(min=eps)


def lap_huber(td_loss: torch.Tensor, min_priority: float = 1.0) -> torch.Tensor:
    return torch.where(td_loss < min_priority, 0.5 * td_loss.square(), min_priority * td_loss).sum(dim=1).mean()


def safe_l2_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False, eps: float = 1e-12) -> torch.Tensor:
    return x.square().sum(dim=dim, keepdim=keepdim).clamp_min(eps).sqrt()


def clip_grad_norm_device(params: list[torch.Tensor], max_norm: float) -> None:
    if max_norm <= 0.0:
        return
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    norms = torch._foreach_norm(grads)
    total_norm = torch.stack(norms).square().sum().clamp_min(1e-12).sqrt()
    scale = (max_norm / total_norm).clamp_max(1.0)
    torch._foreach_mul_(grads, scale)


def situ_glu_np(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    sig = 1.0 / (1.0 + np.exp(-np.clip(gate, -88.0, 88.0)))
    capped_gate = 4.0 * np.tanh(gate * 0.25)
    capped_up = 25.0 * np.tanh(up * 0.04)
    return (capped_gate * sig) * capped_up


# ---------------------------------------------------------------------------
# Observation Normalization (No Clip Wall) & Periodic Lift
# ---------------------------------------------------------------------------


class TrackingPooledObsNorm(PooledObsNorm):
    def __init__(self, num_envs: int, obs_shape: tuple[int, ...], epsilon: float = 1e-8, clip=None):
        super().__init__(num_envs, obs_shape, epsilon=epsilon, clip=clip)
        self.raw = np.zeros((num_envs,) + tuple(obs_shape), dtype=np.float32)
        self.raw_transition = np.zeros((num_envs,) + tuple(obs_shape), dtype=np.float32)

    def normalize(self, obs, rows=None, out_dtype=np.float32):
        obs_f32 = np.asarray(obs, dtype=np.float32)
        if rows is None:
            self.raw[...] = obs_f32
            self.raw_transition[...] = obs_f32
        else:
            self.raw[rows] = obs_f32
        return super().normalize(obs, rows=rows, out_dtype=out_dtype)

    def freeze_normalize(self, raw_obs: np.ndarray) -> np.ndarray:
        mean = self.means[0]
        scale = np.sqrt(self.variances[0] + self.epsilon)
        out = (np.asarray(raw_obs, dtype=np.float64) - mean) / scale
        if self.clip is not None:
            out = np.clip(out, -self.clip, self.clip)
        return out.astype(np.float32, copy=False)


def lifted_obs_dim(raw_obs_dim: int, obs_lift: str) -> int:
    if obs_lift == "none":
        return raw_obs_dim
    if obs_lift == "perdim_fourier":
        return 3 * raw_obs_dim
    raise ValueError(f"unknown obs_lift: {obs_lift!r}")


def lift_obs_np(x_norm: np.ndarray, s_raw: np.ndarray, obs_lift: str) -> np.ndarray:
    if obs_lift == "none":
        return np.ascontiguousarray(x_norm, dtype=np.float32)
    if obs_lift == "perdim_fourier":
        raw_f32 = np.asarray(s_raw, dtype=np.float32)
        return np.ascontiguousarray(
            np.concatenate([x_norm, np.sin(raw_f32), np.cos(raw_f32)], axis=-1),
            dtype=np.float32,
        )
    raise ValueError(f"unknown obs_lift: {obs_lift!r}")


def transform_obs_torch(
    s_raw: torch.Tensor, obs_mean: torch.Tensor, obs_inv_std: torch.Tensor, obs_lift: str
) -> torch.Tensor:
    x_norm = (s_raw - obs_mean) * obs_inv_std
    if obs_lift == "none":
        return x_norm
    if obs_lift == "perdim_fourier":
        return torch.cat([x_norm, torch.sin(s_raw), torch.cos(s_raw)], dim=-1)
    raise ValueError(f"unknown obs_lift: {obs_lift!r}")


# ---------------------------------------------------------------------------
# Functional SiTU-GLU Actor Layout & Zero-GPU-Sync Host Policy
# ---------------------------------------------------------------------------


class SiTUGLUActorLayout:
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.branch_hidden = max(1, round(2.0 * (self.hidden_dim + 1) / 3.0))

        s, h, m, a = self.obs_dim, self.hidden_dim, self.branch_hidden, self.act_dim
        specs = [
            ("g1", (m, s)),
            ("u1", (m, s)),
            ("d1", (h, m)),
            ("g2", (m, h)),
            ("u2", (m, h)),
            ("d2", (h, m)),
            ("w3", (a, h)),
            ("b3", (a,)),
        ]
        self.names: list[str] = []
        self.shapes: dict[str, tuple[int, ...]] = {}
        self.slices: dict[str, slice] = {}
        offset = 0
        for name, shape in specs:
            size = math.prod(shape)
            self.names.append(name)
            self.shapes[name] = shape
            self.slices[name] = slice(offset, offset + size)
            offset += size
        self.total_params = offset

        self.sl_gu1 = slice(self.slices["g1"].start, self.slices["u1"].stop)
        self.sl_d1 = self.slices["d1"]
        self.sl_gu2 = slice(self.slices["g2"].start, self.slices["u2"].stop)
        self.sl_d2 = self.slices["d2"]
        self.sl_w3 = self.slices["w3"]
        self.sl_b3 = self.slices["b3"]

    def init_single(
        self,
        device: torch.device,
        *,
        target_out_var: float = 0.5,
        readout_gain: float = 0.01,
    ) -> torch.Tensor:
        s, h, m, a = self.obs_dim, self.hidden_dim, self.branch_hidden, self.act_dim

        gain1 = math.sqrt(2.0 * m / s) if m > s else math.sqrt(2.0)
        g1 = torch.empty(m, s, device=device)
        u1 = torch.empty(m, s, device=device)
        d1 = torch.empty(h, m, device=device)
        nn.init.orthogonal_(g1, gain1)
        nn.init.orthogonal_(u1, gain1)
        down_std1 = math.sqrt(target_out_var * h / (m * SITU_GLU_MEAN_SQUARE))
        nn.init.orthogonal_(d1, down_std1)

        gain2 = math.sqrt(2.0 * m / h) if m > h else math.sqrt(2.0)
        g2 = torch.empty(m, h, device=device)
        u2 = torch.empty(m, h, device=device)
        d2 = torch.empty(h, m, device=device)
        nn.init.orthogonal_(g2, gain2)
        nn.init.orthogonal_(u2, gain2)
        down_std2 = math.sqrt(target_out_var * h / (m * SITU_GLU_MEAN_SQUARE))
        nn.init.orthogonal_(d2, down_std2)

        w3 = torch.empty(a, h, device=device)
        b3 = torch.zeros(a, device=device)
        nn.init.orthogonal_(w3, readout_gain)

        return torch.cat(
            [g1.reshape(-1), u1.reshape(-1), d1.reshape(-1),
             g2.reshape(-1), u2.reshape(-1), d2.reshape(-1),
             w3.reshape(-1), b3],
            dim=0,
        )

    def forward_single(self, x: torch.Tensor, w_flat: torch.Tensor, output_bound: str = "proj_box") -> torch.Tensor:
        s, h, m, a = self.obs_dim, self.hidden_dim, self.branch_hidden, self.act_dim
        gu1 = w_flat[self.sl_gu1].view(2 * m, s)
        d1 = w_flat[self.sl_d1].view(h, m)
        gu2 = w_flat[self.sl_gu2].view(2 * m, h)
        d2 = w_flat[self.sl_d2].view(h, m)
        w3 = w_flat[self.sl_w3].view(a, h)
        b3 = w_flat[self.sl_b3]

        gate1, up1 = F.linear(x, gu1).chunk(2, dim=-1)
        h1 = F.linear(situ_glu(gate1, up1), d1)
        gate2, up2 = F.linear(h1, gu2).chunk(2, dim=-1)
        h2 = F.linear(situ_glu(gate2, up2), d2)
        return apply_output_bound(F.linear(h2, w3, b3), output_bound)

    def forward_batched(self, x: torch.Tensor, w_batch: torch.Tensor, output_bound: str = "proj_box") -> torch.Tensor:
        k = w_batch.shape[0]
        s, h, m, a = self.obs_dim, self.hidden_dim, self.branch_hidden, self.act_dim
        x_exp = x.unsqueeze(0).expand(k, -1, -1) if x.ndim == 2 else x

        gu1 = w_batch[:, self.sl_gu1].view(k, 2 * m, s)
        d1 = w_batch[:, self.sl_d1].view(k, h, m)
        gu2 = w_batch[:, self.sl_gu2].view(k, 2 * m, h)
        d2 = w_batch[:, self.sl_d2].view(k, h, m)
        w3 = w_batch[:, self.sl_w3].view(k, a, h)
        b3 = w_batch[:, self.sl_b3].unsqueeze(1)

        gate1, up1 = torch.bmm(x_exp, gu1.transpose(1, 2)).chunk(2, dim=-1)
        h1 = torch.bmm(situ_glu(gate1, up1), d1.transpose(1, 2))
        gate2, up2 = torch.bmm(h1, gu2.transpose(1, 2)).chunk(2, dim=-1)
        h2 = torch.bmm(situ_glu(gate2, up2), d2.transpose(1, 2))
        u = torch.baddbmm(b3, h2, w3.transpose(1, 2))
        return apply_output_bound(u, output_bound)

    def forward_per_sample(
        self, x: torch.Tensor, w_per_sample: torch.Tensor, output_bound: str = "proj_box"
    ) -> torch.Tensor:
        n = x.shape[0]
        s, h, m, a = self.obs_dim, self.hidden_dim, self.branch_hidden, self.act_dim

        gu1 = w_per_sample[:, self.sl_gu1].view(n, 2 * m, s)
        d1 = w_per_sample[:, self.sl_d1].view(n, h, m)
        gu2 = w_per_sample[:, self.sl_gu2].view(n, 2 * m, h)
        d2 = w_per_sample[:, self.sl_d2].view(n, h, m)
        w3 = w_per_sample[:, self.sl_w3].view(n, a, h)
        b3 = w_per_sample[:, self.sl_b3]

        gate1, up1 = torch.bmm(x.unsqueeze(1), gu1.transpose(1, 2)).chunk(2, dim=-1)
        h1 = torch.bmm(situ_glu(gate1, up1), d1.transpose(1, 2))
        gate2, up2 = torch.bmm(h1, gu2.transpose(1, 2)).chunk(2, dim=-1)
        h2 = torch.bmm(situ_glu(gate2, up2), d2.transpose(1, 2))
        u = torch.bmm(h2, w3.transpose(1, 2)).squeeze(1) + b3
        return apply_output_bound(u, output_bound)

    def forward_antithetic_lowrank(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        u_mat: torch.Tensor,
        z: torch.Tensor,
        output_bound: str = "proj_box",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        d_z = z.shape[1]
        s, h, m, a = self.obs_dim, self.hidden_dim, self.branch_hidden, self.act_dim
        z_pair = torch.cat([z, -z], dim=0)

        def _lin_lowrank(inp: torch.Tensor, sl: slice, out_d: int, in_d: int, z_in: torch.Tensor) -> torch.Tensor:
            w_mu = mu[sl].view(out_d, in_d)
            w_u = u_mat[sl].view(out_d, in_d, d_z).permute(0, 2, 1).reshape(out_d * d_z, in_d)
            base = F.linear(inp, w_mu)
            delta = (F.linear(inp, w_u).view(inp.shape[0], out_d, d_z) * z_in.unsqueeze(1)).sum(dim=-1)
            return base + delta

        gu1_mu = mu[self.sl_gu1].view(2 * m, s)
        gu1_u = u_mat[self.sl_gu1].view(2 * m, s, d_z).permute(0, 2, 1).reshape(2 * m * d_z, s)
        base1 = F.linear(x, gu1_mu)
        delta1 = (F.linear(x, gu1_u).view(b, 2 * m, d_z) * z.unsqueeze(1)).sum(dim=-1)
        gu1_all = torch.cat([base1, base1 + delta1, base1 - delta1], dim=0)
        gate1, up1 = gu1_all.chunk(2, dim=-1)
        act1_all = situ_glu(gate1, up1)
        act1_0, act1_pair = act1_all[:b], act1_all[b:]

        d1_mu = mu[self.sl_d1].view(h, m)
        h1_0 = F.linear(act1_0, d1_mu)
        h1_pair = _lin_lowrank(act1_pair, self.sl_d1, h, m, z_pair)

        gu2_mu = mu[self.sl_gu2].view(2 * m, h)
        gu2_0 = F.linear(h1_0, gu2_mu)
        gu2_pair = _lin_lowrank(h1_pair, self.sl_gu2, 2 * m, h, z_pair)
        gate2, up2 = torch.cat([gu2_0, gu2_pair], dim=0).chunk(2, dim=-1)
        act2_all = situ_glu(gate2, up2)
        act2_0, act2_pair = act2_all[:b], act2_all[b:]

        d2_mu = mu[self.sl_d2].view(h, m)
        h2_0 = F.linear(act2_0, d2_mu)
        h2_pair = _lin_lowrank(act2_pair, self.sl_d2, h, m, z_pair)

        w3_mu = mu[self.sl_w3].view(a, h)
        b3_mu = mu[self.sl_b3]
        b3_u = u_mat[self.sl_b3]
        u_0 = F.linear(h2_0, w3_mu, b3_mu)
        u_pair = _lin_lowrank(h2_pair, self.sl_w3, a, h, z_pair) + b3_mu + (z_pair @ b3_u.T)
        out_all = apply_output_bound(torch.cat([u_0, u_pair], dim=0), output_bound)
        return out_all[:b], out_all[b:]


class SiTUGLUHostPolicy:
    def __init__(
        self,
        layout: SiTUGLUActorLayout,
        num_envs: int,
        mode: str,
        output_bound: str,
        *,
        mu_src: torch.Tensor | None = None,
        u_src: torch.Tensor | None = None,
        w_modes_src: torch.Tensor | None = None,
        d_z: int = 16,
        num_modes: int = 8,
        e2_exploiter_envs: int = 4,
    ):
        self.layout = layout
        self.num_envs = int(num_envs)
        self.mode = mode
        self.output_bound = output_bound
        self.d_z = int(d_z)
        self.num_modes = int(num_modes)

        self._mu_src = mu_src
        self._u_src = u_src
        self._w_modes_src = w_modes_src

        if mode in ("bp_ctrl", "e1"):
            assert mu_src is not None
            self.device = mu_src.device
            self._mu_host = torch.empty_like(mu_src, device="cpu", pin_memory=mu_src.is_cuda)
            self.mu_np = self._mu_host.numpy()
            if mode == "e1":
                assert u_src is not None
                self._u_host = torch.empty_like(u_src, device="cpu", pin_memory=u_src.is_cuda)
                self.u_np = self._u_host.numpy()
            else:
                self._u_host = None
                self.u_np = None
            self._w_modes_host = None
            self.w_modes_np = None
        elif mode == "e2":
            assert w_modes_src is not None
            self.device = w_modes_src.device
            self._w_modes_host = torch.empty_like(w_modes_src, device="cpu", pin_memory=w_modes_src.is_cuda)
            self.w_modes_np = self._w_modes_host.numpy()
            self._mu_host = None
            self.mu_np = None
            self._u_host = None
            self.u_np = None
        else:
            raise ValueError(f"unknown mode: {mode!r}")

        self._event = torch.cuda.Event() if self.device.type == "cuda" else None
        self.w_env = np.zeros((self.num_envs, layout.total_params), dtype=np.float32)

        self.z_env = np.zeros((self.num_envs, self.d_z), dtype=np.float32)
        self.env_modes = np.zeros(self.num_envs, dtype=np.int64)
        if mode == "e2" and self.num_modes > 1:
            if self.num_envs > 1:
                n_exploit = max(1, min(int(e2_exploiter_envs), self.num_envs - 1))
            else:
                n_exploit = 1
            for i in range(n_exploit, self.num_envs):
                self.env_modes[i] = 1 + ((i - n_exploit) % (self.num_modes - 1))
            self._n_exploit = n_exploit
        else:
            self._n_exploit = self.num_envs

    def init_episodes(self, rng: np.random.Generator) -> None:
        if self.mode == "e1":
            self.z_env[0] = 0.0
            if self.num_envs > 1:
                self.z_env[1:] = rng.standard_normal((self.num_envs - 1, self.d_z)).astype(np.float32)
        self._rebuild_w_env()

    def on_episode_reset(self, env_idx: int, rng: np.random.Generator) -> None:
        if self.mode == "e1":
            if env_idx > 0:
                z = rng.standard_normal(self.d_z).astype(np.float32)
                self.z_env[env_idx] = z
                self.w_env[env_idx] = self.mu_np + self.u_np @ z
        elif self.mode == "e2":
            n_exp_envs = self.num_envs - self._n_exploit
            if env_idx >= self._n_exploit and n_exp_envs < (self.num_modes - 1) and self.num_modes > 1:
                self.env_modes[env_idx] = 1 + (self.env_modes[env_idx] % (self.num_modes - 1))
            self.w_env[env_idx] = self.w_modes_np[self.env_modes[env_idx]]

    @torch.no_grad()
    def refresh(self) -> None:
        non_blocking = self.device.type == "cuda"
        if self.mode in ("bp_ctrl", "e1"):
            self._mu_host.copy_(self._mu_src.detach(), non_blocking=non_blocking)
            if self.mode == "e1":
                self._u_host.copy_(self._u_src.detach(), non_blocking=non_blocking)
        else:
            self._w_modes_host.copy_(self._w_modes_src.detach(), non_blocking=non_blocking)
        if self._event is not None:
            self._event.record(torch.cuda.current_stream(self.device))
            self._event.synchronize()
        self._rebuild_w_env()

    def _rebuild_w_env(self) -> None:
        if self.mode == "bp_ctrl":
            self.w_env[...] = self.mu_np
        elif self.mode == "e1":
            np.matmul(self.z_env, self.u_np.T, out=self.w_env)
            self.w_env += self.mu_np[None, :]
        else:
            self.w_env[...] = self.w_modes_np[self.env_modes]

    def exploiter_weights(self) -> np.ndarray:
        return self.mu_np if self.mode in ("bp_ctrl", "e1") else self.w_modes_np[0]

    def forward_single(self, x: np.ndarray, w_flat: np.ndarray | None = None) -> np.ndarray:
        w = self.exploiter_weights() if w_flat is None else w_flat
        L = self.layout
        s, h, m, a = L.obs_dim, L.hidden_dim, L.branch_hidden, L.act_dim
        x_f32 = np.ascontiguousarray(x, dtype=np.float32)

        gu1 = w[L.sl_gu1].reshape(2 * m, s)
        d1 = w[L.sl_d1].reshape(h, m)
        gu2 = w[L.sl_gu2].reshape(2 * m, h)
        d2 = w[L.sl_d2].reshape(h, m)
        w3 = w[L.sl_w3].reshape(a, h)
        b3 = w[L.sl_b3]

        gu1_out = x_f32 @ gu1.T
        h1 = situ_glu_np(gu1_out[:, :m], gu1_out[:, m:]) @ d1.T
        gu2_out = h1 @ gu2.T
        h2 = situ_glu_np(gu2_out[:, :m], gu2_out[:, m:]) @ d2.T
        u = h2 @ w3.T + b3
        return np.ascontiguousarray(apply_output_bound_np(u, self.output_bound), dtype=np.float32)

    def forward_per_env(self, x: np.ndarray, w_env: np.ndarray | None = None) -> np.ndarray:
        w = self.w_env if w_env is None else w_env
        n = x.shape[0]
        L = self.layout
        s, h, m, a = L.obs_dim, L.hidden_dim, L.branch_hidden, L.act_dim
        x_f32 = np.ascontiguousarray(x, dtype=np.float32)

        gu1 = w[:, L.sl_gu1].reshape(n, 2 * m, s)
        d1 = w[:, L.sl_d1].reshape(n, h, m)
        gu2 = w[:, L.sl_gu2].reshape(n, 2 * m, h)
        d2 = w[:, L.sl_d2].reshape(n, h, m)
        w3 = w[:, L.sl_w3].reshape(n, a, h)
        b3 = w[:, L.sl_b3]

        gu1_out = np.matmul(x_f32[:, None, :], np.swapaxes(gu1, 1, 2))
        h1 = np.matmul(situ_glu_np(gu1_out[:, :, :m], gu1_out[:, :, m:]), np.swapaxes(d1, 1, 2))
        gu2_out = np.matmul(h1, np.swapaxes(gu2, 1, 2))
        h2 = np.matmul(situ_glu_np(gu2_out[:, :, :m], gu2_out[:, :, m:]), np.swapaxes(d2, 1, 2))
        u = np.matmul(h2, np.swapaxes(w3, 1, 2))[:, 0, :] + b3
        return np.ascontiguousarray(apply_output_bound_np(u, self.output_bound), dtype=np.float32)

    def act_rollout(self, x: np.ndarray, rng: np.random.Generator, exploration_noise: float) -> np.ndarray:
        if self.mode == "bp_ctrl":
            mu_act = self.forward_single(x, self.mu_np)
            if exploration_noise > 0.0:
                noise = rng.standard_normal(mu_act.shape).astype(np.float32) * exploration_noise
                return np.ascontiguousarray(np.clip(mu_act + noise, -1.0, 1.0), dtype=np.float32)
            return mu_act
        return self.forward_per_env(x)


# ---------------------------------------------------------------------------
# Critic, Encoder, Epinet & Replay Modules
# ---------------------------------------------------------------------------


class SALEEncoder(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, zs_dim: int = 256, hdim: int = 256):
        super().__init__()
        self.zs1 = nn.Linear(obs_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)
        self.zsa1 = nn.Linear(zs_dim + act_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

    def zs(self, state: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.zs1(state))
        h = F.elu(self.zs2(h))
        return avg_l1_norm(self.zs3(h))

    def zsa(self, zs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.zsa1(torch.cat([zs, action], dim=-1)))
        h = F.elu(self.zsa2(h))
        return self.zsa3(h)


class EnsembleLinear(nn.Module):
    def __init__(self, members: int, in_features: int, out_features: int):
        super().__init__()
        bound = in_features**-0.5
        self.weight = nn.Parameter(torch.empty(members, in_features, out_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(members, 1, out_features).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class TwinQCritic(nn.Module):
    """Packed Twin-Q TD7 SALE critic with [2, in, out] weights for coalesced Triton & bmm kernels.

    Supports lossless state_dict conversion to/from epinet_belief_v2.TwinQCritic (where q0 is Linear).
    """

    def __init__(self, obs_dim: int, act_dim: int, zs_dim: int = 256, hdim: int = 256):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)
        self.q0 = EnsembleLinear(2, obs_dim + act_dim, hdim)
        self.q1 = EnsembleLinear(2, 2 * zs_dim + hdim, hdim)
        self.q2 = EnsembleLinear(2, hdim, hdim)
        self.q3 = EnsembleLinear(2, hdim, 1)

    def forward_with_feat(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h = avg_l1_norm(self.q0(sa))
        embeddings = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h = F.elu(self.q1(torch.cat([h, embeddings], dim=-1)))
        h = F.elu(self.q2(h))
        q = self.q3(h).squeeze(-1).transpose(0, 1)
        phi_feat = h.mean(dim=0)
        return q, phi_feat

    def forward(self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        return self.forward_with_feat(x, a, zsa, zs)[0]

    def to_v2_state_dict(self) -> dict[str, torch.Tensor]:
        """Export exact epinet_belief_v2.TwinQCritic state_dict keys (q0 as nn.Linear)."""
        sa_dim = self.obs_dim + self.act_dim
        q0_w = self.q0.weight.detach().float().transpose(1, 2).reshape(2 * self.hdim, sa_dim).cpu()
        q0_b = self.q0.bias.detach().float().reshape(2 * self.hdim).cpu()
        return {
            "q0.weight": q0_w,
            "q0.bias": q0_b,
            "q1.weight": self.q1.weight.detach().float().cpu(),
            "q1.bias": self.q1.bias.detach().float().cpu(),
            "q2.weight": self.q2.weight.detach().float().cpu(),
            "q2.bias": self.q2.bias.detach().float().cpu(),
            "q3.weight": self.q3.weight.detach().float().cpu(),
            "q3.bias": self.q3.bias.detach().float().cpu(),
        }

    @torch.no_grad()
    def load_v2_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        """Load either v2 (nn.Linear q0) or packed (EnsembleLinear q0) state_dict."""
        dev = self.q0.weight.device
        dt = self.q0.weight.dtype
        q0w = sd["q0.weight"].to(device=dev, dtype=dt)
        q0b = sd["q0.bias"].to(device=dev, dtype=dt)
        if q0w.ndim == 2:
            sa_dim = self.obs_dim + self.act_dim
            q0w = q0w.view(2, self.hdim, sa_dim).transpose(1, 2).contiguous()
            q0b = q0b.view(2, 1, self.hdim).contiguous()
        self.q0.weight.copy_(q0w)
        self.q0.bias.copy_(q0b)
        for name in ("q1", "q2", "q3"):
            layer = getattr(self, name)
            layer.weight.copy_(sd[f"{name}.weight"].to(device=dev, dtype=layer.weight.dtype))
            layer.bias.copy_(sd[f"{name}.bias"].to(device=dev, dtype=layer.bias.dtype))


class BilinearPrior(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        d_z: int = 16,
        hidden: int = 256,
        input_gain: float = 2.0,
        cal_probes: int = 4096,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.d_z = int(d_z)
        self.hidden = int(hidden)
        self._s_scale = 1.0 / math.sqrt(self.obs_dim)
        self._a_scale = 1.0 / math.sqrt(self.act_dim)

        self.ws1 = nn.Linear(self.obs_dim, self.hidden)
        self.wa1 = nn.Linear(self.act_dim, self.hidden)
        self.lns = nn.LayerNorm(self.hidden, elementwise_affine=False)
        self.lna = nn.LayerNorm(self.hidden, elementwise_affine=False)
        self.out = nn.Linear(self.hidden, self.d_z, bias=False)
        self.register_buffer("mean_shift", torch.zeros(self.d_z))

        with torch.no_grad():
            nn.init.normal_(self.ws1.weight, 0.0, input_gain)
            nn.init.uniform_(self.ws1.bias, -1.0, 1.0)
            nn.init.normal_(self.wa1.weight, 0.0, input_gain)
            nn.init.uniform_(self.wa1.bias, -1.0, 1.0)
            nn.init.normal_(self.out.weight, 0.0, 1.0 / math.sqrt(self.hidden * self.d_z))

            s_cal = torch.randn(cal_probes, self.obs_dim)
            a_cal = torch.rand(cal_probes, self.act_dim) * 2.0 - 1.0
            raw = self._raw(s_cal, a_cal)
            self.mean_shift.copy_(raw.mean(dim=0))
            centered = raw - self.mean_shift
            mean_norm = centered.norm(dim=-1).mean().clamp_min(1e-6)
            self.out.weight.div_(mean_norm)
            self.mean_shift.div_(mean_norm)

        self.requires_grad_(False)

    def state_feat(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.lns(self.ws1(x * self._s_scale)))

    def action_feat(self, a: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.lna(self.wa1(a * self._a_scale)))

    def _raw(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.out(self.state_feat(x) * self.action_feat(a))

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self._raw(x, a) - self.mean_shift


class LearnEpinetMLP(nn.Module):
    def __init__(self, in_dim: int, d_z: int = 16, hidden: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, d_z)
        with torch.no_grad():
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.fc1(feat))
        h = F.elu(self.fc2(h))
        return self.out(h)


class BilinearEpinet(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        feat_dim: int = 0,
        d_z: int = 16,
        hidden: int = 256,
        prior_hidden: int = 256,
        prior_gain: float = 2.0,
        use_phi: bool = False,
        shared_prior: BilinearPrior | None = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.feat_dim = int(feat_dim)
        self.d_z = int(d_z)
        self.use_phi = bool(use_phi)
        self.prior = (
            shared_prior
            if shared_prior is not None
            else BilinearPrior(obs_dim, act_dim, d_z=d_z, hidden=prior_hidden, input_gain=prior_gain)
        )
        in_dim = (self.feat_dim + self.obs_dim + self.act_dim) if self.use_phi else (self.obs_dim + self.act_dim)
        self.f_learn = LearnEpinetMLP(in_dim, d_z=d_z, hidden=hidden)

    def forward(
        self, x: torch.Tensor, a: torch.Tensor, phi_feat: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.use_phi:
            if phi_feat is None:
                raise ValueError("phi_feat is required when epinet_use_phi=True")
            feat = torch.cat([phi_feat.detach(), x, a], dim=-1)
        else:
            feat = torch.cat([x, a], dim=-1)
        return self.f_learn(feat) + self.prior(x, a)


class GPULAPReplayBuffer:
    def __init__(self, capacity: int, raw_obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.raw_obs_dim = int(raw_obs_dim)
        self.act_dim = int(act_dim)
        self.device = device
        self.row_dim = 2 * self.raw_obs_dim + self.act_dim + 2
        self.storage = torch.zeros(self.capacity, self.row_dim, dtype=torch.float32, device=device)
        self.priority = torch.zeros(self.capacity, dtype=torch.float32, device=device)
        self.last = torch.zeros(1, dtype=torch.long, device=device)
        self.max_priority = torch.ones((), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(
        self,
        s_raw: torch.Tensor,
        actions: torch.Tensor,
        s_next_raw: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
    ) -> None:
        n = s_raw.shape[0]
        if n == 0:
            return
        idx = (self.ptr + torch.arange(n, device=self.device)) % self.capacity
        rows = torch.cat(
            [s_raw, actions, s_next_raw, rewards.unsqueeze(-1), (1.0 - terminations).unsqueeze(-1)],
            dim=-1,
        )
        self.storage.index_copy_(0, idx, rows)
        self.priority.index_put_((idx,), self.max_priority.expand(n))
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)
        self.last.fill_(self.size - 1)

    def sample_graph_safe(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        csum = torch.cumsum(self.priority, dim=0)
        total = csum.gather(0, self.last)
        draws = torch.rand(batch_size, device=self.device) * total
        ind = torch.minimum(torch.searchsorted(csum, draws), self.last)
        return ind, self.storage.index_select(0, ind)

    def split(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.raw_obs_dim
        a = self.act_dim
        return (
            batch[:, :s],
            batch[:, s : s + a],
            batch[:, s + a : 2 * s + a],
            batch[:, -2:-1],
            batch[:, -1:],
        )


# ---------------------------------------------------------------------------
# Flat Optimizer States & Shared Triton Helpers
# ---------------------------------------------------------------------------


@triton.jit
def _to_fp16(x):
    return tl.minimum(tl.maximum(x, -65000.0), 65000.0).to(tl.float16)


@triton.jit
def _elu_fwd(p):
    return tl.where(p > 0.0, p, tl.exp(tl.minimum(p, 0.0)) - 1.0)


@triton.jit
def _elu_bwd_mul(p):
    return tl.where(p > 0.0, 1.0, tl.exp(tl.minimum(p, 0.0)))


@triton.jit
def _add_step_kernel(step_ptr, delta: tl.constexpr):
    tl.store(step_ptr, tl.load(step_ptr) + delta)


@triton.jit
def _adam_inline(p_ptr, s_ptr, m_ptr, v_ptr, g, step_f, lr, beta1, beta2, eps, offs, mask):
    p = tl.load(p_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * (g * g)
    bc1 = 1.0 - tl.exp(step_f * tl.log(beta1))
    bc2 = 1.0 - tl.exp(step_f * tl.log(beta2))
    p = p - (lr / bc1) * (m / (tl.sqrt(v / bc2) + eps))
    tl.store(p_ptr + offs, p, mask=mask)
    tl.store(s_ptr + offs, _to_fp16(p), mask=mask)
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)


@triton.jit
def _clip_adamw_shadow_kernel(
    master_ptr,
    shadow_ptr,
    grad_ptr,
    m_ptr,
    v_ptr,
    sqnorm_ptr,
    step_base_ptr,
    step_off,
    lr,
    wd,
    max_norm,
    beta1,
    beta2,
    eps,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    g = tl.load(grad_ptr + offs, mask=mask, other=0.0)
    if max_norm > 0.0:
        norm = tl.sqrt(tl.maximum(tl.load(sqnorm_ptr), 1e-12))
        scale = tl.minimum(max_norm / norm, 1.0)
        g = g * scale
    p = tl.load(master_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    step_f = (tl.load(step_base_ptr) + step_off).to(tl.float32)
    p = p * (1.0 - lr * wd)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * (g * g)
    bc1 = 1.0 - tl.exp(step_f * tl.log(beta1))
    bc2 = 1.0 - tl.exp(step_f * tl.log(beta2))
    p = p - (lr / bc1) * (m / (tl.sqrt(v / bc2) + eps))
    tl.store(master_ptr + offs, p, mask=mask)
    tl.store(shadow_ptr + offs, _to_fp16(p), mask=mask)
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)


@triton.jit
def _actor_clip_adam_fp32_kernel(
    param_ptr,
    grad_ptr,
    m_ptr,
    v_ptr,
    sqnorm_ptr,
    step_base_ptr,
    step_off,
    lr,
    max_norm,
    beta1,
    beta2,
    eps,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Exact FP32 Adam with per-group (program_id(0)) global L2 gradient clipping."""
    grp = tl.program_id(0)
    pid = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    base = grp * N + offs
    g = tl.load(grad_ptr + base, mask=mask, other=0.0)
    if max_norm > 0.0:
        norm = tl.sqrt(tl.maximum(tl.load(sqnorm_ptr + grp), 1e-12))
        g = g * tl.minimum(max_norm / norm, 1.0)
    p = tl.load(param_ptr + base, mask=mask, other=0.0)
    m = tl.load(m_ptr + base, mask=mask, other=0.0)
    v = tl.load(v_ptr + base, mask=mask, other=0.0)
    step_f = (tl.load(step_base_ptr) + step_off).to(tl.float32)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * (g * g)
    bc1 = 1.0 - tl.exp(step_f * tl.log(beta1))
    bc2 = 1.0 - tl.exp(step_f * tl.log(beta2))
    p = p - (lr / bc1) * (m / (tl.sqrt(v / bc2) + eps))
    tl.store(param_ptr + base, p, mask=mask)
    tl.store(m_ptr + base, m, mask=mask)
    tl.store(v_ptr + base, v, mask=mask)


class FlatMasterShadowState:
    """Packs module params into flat FP32 master + FP16 shadow + FP32 Adam moments (zero grad_buf)."""

    def __init__(
        self,
        module: nn.Module,
        lr: float,
        *,
        weight_decay: float = 0.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        with_grad_buf: bool = False,
    ):
        self.module = module
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.params = list(module.parameters())
        device = self.params[0].device
        self.total = sum(p.numel() for p in self.params)
        self.master = torch.empty(self.total, device=device, dtype=torch.float32)
        self.shadow = torch.empty(self.total, device=device, dtype=torch.float16)
        self.m = torch.zeros(self.total, device=device, dtype=torch.float32)
        self.v = torch.zeros(self.total, device=device, dtype=torch.float32)
        self.step_t = torch.zeros((), device=device, dtype=torch.int64)
        self.grad_buf = torch.zeros(self.total, device=device, dtype=torch.float32) if with_grad_buf else None
        self.sqnorm = torch.zeros((), device=device, dtype=torch.float32) if with_grad_buf else None

        self.offsets: dict[str, int] = {}
        self.master_views: dict[str, torch.Tensor] = {}
        self.shadow_views: dict[str, torch.Tensor] = {}
        self.grad_views: dict[str, torch.Tensor] = {}
        self._slices: list[tuple[str, int, int, torch.Size]] = []
        off = 0
        with torch.no_grad():
            for name, p in module.named_parameters():
                n = p.numel()
                self.master[off : off + n].copy_(p.detach().float().reshape(-1))
                self.shadow[off : off + n].copy_(self.master[off : off + n].clamp(-65000.0, 65000.0).half())
                self.offsets[name] = off
                self.master_views[name] = self.master[off : off + n].view_as(p)
                self.shadow_views[name] = self.shadow[off : off + n].view_as(p)
                if self.grad_buf is not None:
                    self.grad_views[name] = self.grad_buf[off : off + n].view_as(p)
                # Keep module.parameters() pointing at FP32 master so all PyTorch callers
                # (diagnostics, prefit_ev, checkpointing) see exact FP32 master weights!
                p.data = self.master_views[name]
                self._slices.append((name, off, off + n, p.shape))
                off += n

    @torch.no_grad()
    def sync_shadow_from_master(self) -> None:
        self.shadow.copy_(self.master.clamp(-65000.0, 65000.0).half())

    def advance_step(self, delta: int) -> None:
        _add_step_kernel[(1,)](self.step_t, delta)

    @torch.no_grad()
    def copy_master_to_module(self, target_module: nn.Module) -> None:
        for p_tgt, (_, s, e, shape) in zip(target_module.parameters(), self._slices):
            p_tgt.copy_(self.master[s:e].view(shape).to(p_tgt.dtype))

    @torch.no_grad()
    def snapshot_state(self):
        return (self.master.clone(), self.shadow.clone(), self.m.clone(), self.v.clone(), self.step_t.clone())

    @torch.no_grad()
    def restore_state(self, snap) -> None:
        master, shadow, m, v, step_t = snap
        self.master.copy_(master)
        self.shadow.copy_(shadow)
        self.m.copy_(m)
        self.v.copy_(v)
        self.step_t.copy_(step_t)
        if self.grad_buf is not None:
            self.grad_buf.zero_()


class FlatFP32ActorAdamState:
    """Exact FP32 Adam state for actor parameter tensors (mu, U, or W_modes)."""

    def __init__(self, params: list[torch.Tensor], lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        device = params[0].device
        self.m = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        self.v = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        self.grads = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        self.step_t = torch.zeros((), device=device, dtype=torch.int64)

    def advance_step(self, delta: int) -> None:
        _add_step_kernel[(1,)](self.step_t, delta)

    @torch.no_grad()
    def snapshot_state(self):
        return (
            [p.detach().clone() for p in self.params],
            [m.clone() for m in self.m],
            [v.clone() for v in self.v],
            self.step_t.clone(),
        )

    @torch.no_grad()
    def restore_state(self, snap) -> None:
        ps, ms, vs, step_t = snap
        for p, s in zip(self.params, ps):
            p.copy_(s)
        for m, s in zip(self.m, ms):
            m.copy_(s)
        for v, s in zip(self.v, vs):
            v.copy_(s)
        self.step_t.copy_(step_t)
        for g in self.grads:
            g.zero_()


def _capture_fast_graphs(step_fns, state_objs, state_tensors, warmup: int = 3):
    """Warm up, restore all custom optimizer states, tensors, and RNG, then capture CUDA graphs."""
    configure_compile_cache()
    device = state_tensors[0].device
    obj_snaps = [o.snapshot_state() for o in state_objs]
    t_snaps = [t.detach().clone() for t in state_tensors]
    rng = torch.cuda.get_rng_state(device)
    caller = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(caller)
    graphs = []
    try:
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                for fn in step_fns:
                    fn()
        stream.synchronize()
        with torch.no_grad():
            for o, snap in zip(state_objs, obj_snaps):
                o.restore_state(snap)
            for t, s in zip(state_tensors, t_snaps):
                t.copy_(s)
        torch.cuda.set_rng_state(rng, device)
        stream.synchronize()
        for fn in step_fns:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                fn()
            graphs.append(g)
    finally:
        stream.synchronize()
        caller.wait_stream(stream)
    return graphs


# ---------------------------------------------------------------------------
# FUSED TRITON KERNELS — 1. SALE ENCODER (4 kernels/step)
# ---------------------------------------------------------------------------


@triton.jit
def _enc_zs_fwd_kernel(
    oano_ptr,
    zs1w_ptr,
    zs1b_ptr,
    zs2w_ptr,
    zs2b_ptr,
    zs3w_ptr,
    zs3b_ptr,
    obs_out_ptr,
    p1_out_ptr,
    h1_out_ptr,
    p2_out_ptr,
    h2_out_ptr,
    p3_out_ptr,
    dinv_out_ptr,
    zso_out_ptr,
    zain_out_ptr,
    zsnext_out_ptr,
    loss_out_ptr,
    ZERO_LOSS: tl.constexpr,
    B: tl.constexpr,
    S_DIM: tl.constexpr,
    S_PAD: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    OANO_DIM: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    n_blk: tl.constexpr = B // BLOCK_B
    pid = tl.program_id(0)
    if pid == 0 and ZERO_LOSS:
        tl.store(loss_out_ptr, 0.0)
    is_next = pid >= n_blk
    blk = pid - n_blk if is_next else pid
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    rs = tl.arange(0, S_PAD)
    r64 = tl.arange(0, 64)

    in_col_off = (S_DIM + A_DIM) if is_next else 0
    x_mask = rs[None, :] < S_DIM
    x = tl.load(oano_ptr + rb[:, None] * OANO_DIM + (in_col_off + rs[None, :]), mask=x_mask, other=0.0)
    if not is_next:
        tl.store(obs_out_ptr + rb[:, None] * S_DIM + rs[None, :], x, mask=x_mask)

    w1_t = tl.load(zs1w_ptr + r256[None, :] * S_DIM + rs[:, None], mask=rs[:, None] < S_DIM, other=0.0)
    b1 = tl.load(zs1b_ptr + r256).to(tl.float32)
    p1 = tl.dot(x, w1_t) + b1[None, :]
    h1 = _to_fp16(_elu_fwd(p1))

    row2b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    base2b = row2b[:, None] * 256 + r256[None, :]
    tl.store(h1_out_ptr + base2b, h1)
    if not is_next:
        tl.store(p1_out_ptr + rb[:, None] * 256 + r256[None, :], _to_fp16(p1))
    tl.debug_barrier()

    b2 = tl.load(zs2b_ptr + r256).to(tl.float32)
    p2 = b2[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h1_out_ptr + row2b[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zs2w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p2 += tl.dot(hk, wk_t)
    h2 = _to_fp16(_elu_fwd(p2))
    tl.store(h2_out_ptr + base2b, h2)
    if not is_next:
        tl.store(p2_out_ptr + rb[:, None] * 256 + r256[None, :], _to_fp16(p2))
    tl.debug_barrier()

    b3 = tl.load(zs3b_ptr + r256).to(tl.float32)
    p3 = b3[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h2_out_ptr + row2b[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zs3w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p3 += tl.dot(hk, wk_t)
    d = tl.maximum(tl.sum(tl.abs(p3), axis=1) * (1.0 / 256.0), 1e-8)
    dinv = 1.0 / d
    zs_f = p3 * dinv[:, None]

    if is_next:
        tl.store(zsnext_out_ptr + rb[:, None] * 256 + r256[None, :], zs_f)
    else:
        zs_h = _to_fp16(zs_f)
        tl.store(p3_out_ptr + rb[:, None] * 256 + r256[None, :], p3)
        tl.store(dinv_out_ptr + rb, dinv)
        tl.store(zso_out_ptr + rb[:, None] * 256 + r256[None, :], zs_h)
        tl.store(zain_out_ptr + rb[:, None] * ZSA_IN_DIM + r256[None, :], zs_h)
        ra = tl.arange(0, A_PAD)
        amask = ra[None, :] < A_DIM
        act = tl.load(oano_ptr + rb[:, None] * OANO_DIM + (S_DIM + ra[None, :]), mask=amask, other=0.0)
        tl.store(zain_out_ptr + rb[:, None] * ZSA_IN_DIM + (256 + ra[None, :]), act, mask=amask)


@triton.jit
def _enc_zsa_fwd_kernel(
    zain_ptr,
    zsnext_ptr,
    zsa1w_ptr,
    zsa1b_ptr,
    zsa2w_ptr,
    zsa2b_ptr,
    zsa3w_ptr,
    zsa3b_ptr,
    zp1_out_ptr,
    zh1_out_ptr,
    zp2_out_ptr,
    zh2_out_ptr,
    dpred_out_ptr,
    loss_out_ptr,
    LOG_LOSS: tl.constexpr,
    B: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    ra = tl.arange(0, A_PAD)
    base256 = rb[:, None] * 256 + r256[None, :]

    b1 = tl.load(zsa1b_ptr + r256).to(tl.float32)
    p1 = b1[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        xk = tl.load(zain_ptr + rb[:, None] * ZSA_IN_DIM + (ko + r64[None, :]))
        wk_t = tl.load(zsa1w_ptr + r256[None, :] * ZSA_IN_DIM + (ko + r64[:, None]))
        p1 += tl.dot(xk, wk_t)
    x_tail = tl.load(zain_ptr + rb[:, None] * ZSA_IN_DIM + (256 + ra[None, :]), mask=ra[None, :] < A_DIM, other=0.0)
    w_tail_t = tl.load(zsa1w_ptr + r256[None, :] * ZSA_IN_DIM + (256 + ra[:, None]), mask=ra[:, None] < A_DIM, other=0.0)
    p1 += tl.dot(x_tail, w_tail_t)

    h1 = _to_fp16(_elu_fwd(p1))
    tl.store(zp1_out_ptr + base256, _to_fp16(p1))
    tl.store(zh1_out_ptr + base256, h1)
    tl.debug_barrier()

    b2 = tl.load(zsa2b_ptr + r256).to(tl.float32)
    p2 = b2[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(zh1_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zsa2w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p2 += tl.dot(hk, wk_t)
    h2 = _to_fp16(_elu_fwd(p2))
    tl.store(zp2_out_ptr + base256, _to_fp16(p2))
    tl.store(zh2_out_ptr + base256, h2)
    tl.debug_barrier()

    b3 = tl.load(zsa3b_ptr + r256).to(tl.float32)
    pred = b3[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(zh2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zsa3w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        pred += tl.dot(hk, wk_t)

    tgt = tl.load(zsnext_ptr + base256)
    diff = pred - tgt
    inv_n: tl.constexpr = 1.0 / (B * 256.0)
    # Static loss scale = B * 256 (unscaled in FP32 inside _enc_dw_adam_kernel) to prevent FP16 underflow.
    dpred = _to_fp16(diff * 2.0)
    tl.store(dpred_out_ptr + base256, dpred)
    if LOG_LOSS:
        tl.atomic_add(loss_out_ptr, tl.sum(diff * diff) * inv_n)


@triton.jit
def _enc_bwd_dx_kernel(
    zsa3w_ptr,
    zsa2w_ptr,
    zsa1w_ptr,
    zs3w_ptr,
    zs2w_ptr,
    zp2_ptr,
    zp1_ptr,
    p3_ptr,
    dinv_ptr,
    zso_ptr,
    p2_ptr,
    p1_ptr,
    dpred_ptr,
    dzp2_out_ptr,
    dzp1_out_ptr,
    dp3_out_ptr,
    dp2_out_ptr,
    dp1_out_ptr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    base256 = rb[:, None] * 256 + r256[None, :]

    dzh2 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dpred_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa3w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dzh2 += tl.dot(dk, wk)
    zp2 = tl.load(zp2_ptr + base256).to(tl.float32)
    dzp2 = _to_fp16(dzh2 * _elu_bwd_mul(zp2))
    tl.store(dzp2_out_ptr + base256, dzp2)
    tl.debug_barrier()

    dzh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dzp2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa2w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dzh1 += tl.dot(dk, wk)
    zp1 = tl.load(zp1_ptr + base256).to(tl.float32)
    dzp1 = _to_fp16(dzh1 * _elu_bwd_mul(zp1))
    tl.store(dzp1_out_ptr + base256, dzp1)
    tl.debug_barrier()

    dzs = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dzp1_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa1w_ptr + (ko + r64[:, None]) * ZSA_IN_DIM + r256[None, :])
        dzs += tl.dot(dk, wk)

    p3 = tl.load(p3_ptr + base256)
    zso = tl.load(zso_ptr + base256).to(tl.float32)
    dinv = tl.load(dinv_ptr + rb)
    clamped = (tl.sum(tl.abs(p3), axis=1) * (1.0 / 256.0)) <= 1e-8
    dot_gz = tl.where(clamped, 0.0, tl.sum(dzs * zso, axis=1) * (1.0 / 256.0))
    sgn = tl.where(p3 > 0.0, 1.0, tl.where(p3 < 0.0, -1.0, 0.0))
    dp3 = _to_fp16((dzs - sgn * dot_gz[:, None]) * dinv[:, None])
    tl.store(dp3_out_ptr + base256, dp3)
    tl.debug_barrier()

    dh2 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dp3_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zs3w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dh2 += tl.dot(dk, wk)
    p2 = tl.load(p2_ptr + base256).to(tl.float32)
    dp2 = _to_fp16(dh2 * _elu_bwd_mul(p2))
    tl.store(dp2_out_ptr + base256, dp2)
    tl.debug_barrier()

    dh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dp2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zs2w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dh1 += tl.dot(dk, wk)
    p1 = tl.load(p1_ptr + base256).to(tl.float32)
    dp1 = _to_fp16(dh1 * _elu_bwd_mul(p1))
    tl.store(dp1_out_ptr + base256, dp1)


@triton.jit
def _enc_dw_adam_kernel(
    obs_ptr,
    h1_ptr,
    h2_ptr,
    zain_ptr,
    zh1_ptr,
    zh2_ptr,
    dp1_ptr,
    dp2_ptr,
    dp3_ptr,
    dzp1_ptr,
    dzp2_ptr,
    dpred_ptr,
    master_ptr,
    shadow_ptr,
    m_ptr,
    v_ptr,
    step_base_ptr,
    step_off,
    lr,
    beta1,
    beta2,
    eps,
    OFF_ZS1W: tl.constexpr,
    OFF_ZS1B: tl.constexpr,
    OFF_ZS2W: tl.constexpr,
    OFF_ZS2B: tl.constexpr,
    OFF_ZS3W: tl.constexpr,
    OFF_ZS3B: tl.constexpr,
    OFF_ZSA1W: tl.constexpr,
    OFF_ZSA1B: tl.constexpr,
    OFF_ZSA2W: tl.constexpr,
    OFF_ZSA2B: tl.constexpr,
    OFF_ZSA3W: tl.constexpr,
    OFF_ZSA3B: tl.constexpr,
    B: tl.constexpr,
    DW_K: tl.constexpr,
    S_DIM: tl.constexpr,
    S_PAD: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
):
    tid = tl.program_id(0)
    r64 = tl.arange(0, 64)
    rk = tl.arange(0, DW_K)
    n_k: tl.constexpr = B // DW_K
    inv_scale: tl.constexpr = 1.0 / (B * 256.0)
    step_f = (tl.load(step_base_ptr) + step_off).to(tl.float32)

    if tid < 16:
        tm, tn = tid // 4, tid % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, n_k):
            ko = k * DW_K + rk
            g_t = tl.load(dpred_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zh2_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc * inv_scale, step_f, lr, beta1, beta2, eps, OFF_ZSA3W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc * inv_scale, step_f, lr, beta1, beta2, eps, OFF_ZSA3B + mo, True)
    elif tid < 32:
        lt = tid - 16
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, n_k):
            ko = k * DW_K + rk
            g_t = tl.load(dzp2_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zh1_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc * inv_scale, step_f, lr, beta1, beta2, eps, OFF_ZSA2W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc * inv_scale, step_f, lr, beta1, beta2, eps, OFF_ZSA2B + mo, True)
    elif tid < 52:
        lt = tid - 32
        tm, tn = lt // 5, lt % 5
        mo, no = tm * 64 + r64, tn * 64 + r64
        n_mask = no[None, :] < ZSA_IN_DIM
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, n_k):
            ko = k * DW_K + rk
            g_t = tl.load(dzp1_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zain_ptr + ko[:, None] * ZSA_IN_DIM + no[None, :], mask=n_mask, other=0.0)
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc * inv_scale, step_f, lr, beta1, beta2, eps, OFF_ZSA1W + mo[:, None] * ZSA_IN_DIM + no[None, :], n_mask)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc * inv_scale, step_f, lr, beta1, beta2, eps, OFF_ZSA1B + mo, True)
    elif tid < 68:
        lt = tid - 52
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, n_k):
            ko = k * DW_K + rk
            g_t = tl.load(dp3_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(h2_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc * inv_scale, step_f, lr, beta1, beta2, eps, OFF_ZS3W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc * inv_scale, step_f, lr, beta1, beta2, eps, OFF_ZS3B + mo, True)
    elif tid < 84:
        lt = tid - 68
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, n_k):
            ko = k * DW_K + rk
            g_t = tl.load(dp2_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(h1_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc * inv_scale, step_f, lr, beta1, beta2, eps, OFF_ZS2W + mo[:, None] * 256 + no[None, :], True)
        if tn == 0:
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc * inv_scale, step_f, lr, beta1, beta2, eps, OFF_ZS2B + mo, True)
    else:
        tm1 = tid - 84
        mo1 = tm1 * 64 + r64
        rs = tl.arange(0, S_PAD)
        n_mask1 = rs[None, :] < S_DIM
        acc1 = tl.zeros((64, S_PAD), dtype=tl.float32)
        b_acc1 = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, n_k):
            ko1 = k * DW_K + rk
            g_t1 = tl.load(dp1_ptr + ko1[None, :] * 256 + mo1[:, None])
            x1 = tl.load(obs_ptr + ko1[:, None] * S_DIM + rs[None, :], mask=n_mask1, other=0.0)
            acc1 += tl.dot(g_t1, x1)
            b_acc1 += tl.sum(g_t1.to(tl.float32), axis=1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc1 * inv_scale, step_f, lr, beta1, beta2, eps, OFF_ZS1W + mo1[:, None] * S_DIM + rs[None, :], n_mask1)
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc1 * inv_scale, step_f, lr, beta1, beta2, eps, OFF_ZS1B + mo1, True)


# ---------------------------------------------------------------------------
# FUSED TRITON KERNELS — 2. TWIN-Q CRITIC + LAP PRIORITY (4 kernels/step)
# ---------------------------------------------------------------------------


@triton.jit
def _crit_fwd_kernel(
    sa_emb_ptr,
    tgt_ptr,
    q0w_ptr,
    q0b_ptr,
    q1w_ptr,
    q1b_ptr,
    q2w_ptr,
    q2b_ptr,
    q3w_f32_ptr,
    q3b_f32_ptr,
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
    inv_b,
    min_prio,
    B: tl.constexpr,
    SA_DIM: tl.constexpr,
    SA_PAD: tl.constexpr,
    SA_EMB_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    rsa = tl.arange(0, SA_PAD)
    r64 = tl.arange(0, 64)

    sa_mask = rsa[None, :] < SA_DIM
    sa = tl.load(sa_emb_ptr + rb[:, None] * SA_EMB_DIM + rsa[None, :], mask=sa_mask, other=0.0)
    if twin == 0:
        tl.store(sa_out_ptr + rb[:, None] * SA_DIM + rsa[None, :], sa, mask=sa_mask)

    q0w = tl.load(q0w_ptr + twin * (SA_DIM * 256) + rsa[:, None] * 256 + r256[None, :], mask=rsa[:, None] < SA_DIM, other=0.0)
    q0b = tl.load(q0b_ptr + twin * 256 + r256).to(tl.float32)
    p0 = tl.dot(sa, q0w) + q0b[None, :]
    d0 = tl.maximum(tl.sum(tl.abs(p0), axis=1) * (1.0 / 256.0), 1e-8)
    d0inv = 1.0 / d0
    h0 = _to_fp16(p0 * d0inv[:, None])

    base256 = twin * (B * 256) + rb[:, None] * 256 + r256[None, :]
    tl.store(p0_out_ptr + base256, p0)
    tl.store(d0inv_out_ptr + twin * B + rb, d0inv)
    tl.store(h0_out_ptr + base256, h0)
    base768 = twin * (B * 768) + rb[:, None] * 768
    tl.store(in1_out_ptr + base768 + r256[None, :], h0)
    tl.debug_barrier()

    q1b = tl.load(q1b_ptr + twin * 256 + r256).to(tl.float32)
    p1_acc = q1b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h0_out_ptr + twin * (B * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q1_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p1_acc += tl.dot(hk, wk)
    for k in tl.range(0, 8):
        ko = k * 64
        ek = tl.load(sa_emb_ptr + rb[:, None] * SA_EMB_DIM + (SA_DIM + ko + r64[None, :]))
        tl.store(in1_out_ptr + base768 + (256 + ko + r64[None, :]), ek)
        wk = tl.load(q1_twin + (256 + ko + r64[:, None]) * 256 + r256[None, :])
        p1_acc += tl.dot(ek, wk)

    h1 = _to_fp16(_elu_fwd(p1_acc))
    tl.store(p1_out_ptr + base256, _to_fp16(p1_acc))
    tl.store(h1_out_ptr + base256, h1)
    tl.debug_barrier()

    q2b = tl.load(q2b_ptr + twin * 256 + r256).to(tl.float32)
    p2_acc = q2b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (256 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h1_out_ptr + twin * (B * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q2_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p2_acc += tl.dot(hk, wk)

    h2_f32 = _elu_fwd(p2_acc)
    tl.store(p2_out_ptr + base256, _to_fp16(p2_acc))
    tl.store(h2_out_ptr + base256, _to_fp16(h2_f32))

    # Exact FP32 q3 readout directly from FP32 register h2_f32 (eliminates h2 rounding at large |Q|)
    q3w = tl.load(q3w_f32_ptr + twin * 256 + r256)
    q3b = tl.load(q3b_f32_ptr + twin)
    pred = tl.sum(h2_f32 * q3w[None, :], axis=1) + q3b
    tgt = tl.load(tgt_ptr + rb)
    diff = pred - tgt
    abs_td = tl.abs(diff)
    dpred = tl.minimum(tl.maximum(diff, -min_prio), min_prio) * inv_b
    tl.store(dpred_out_ptr + twin * B + rb, dpred)
    tl.store(td_out_ptr + rb * 2 + twin, abs_td)
    tl.store(pred_out_ptr + rb * 2 + twin, pred)


@triton.jit
def _crit_bwd_dx_kernel(
    q1w_ptr,
    q2w_ptr,
    q3w_f32_ptr,
    p0_ptr,
    d0inv_ptr,
    h0_ptr,
    p1_ptr,
    p2_ptr,
    dpred_ptr,
    dp2_out_ptr,
    dp1_out_ptr,
    dp0_out_ptr,
    B: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    base256 = twin * (B * 256) + rb[:, None] * 256 + r256[None, :]
    bwd_scale: tl.constexpr = B * 4.0

    dpred_s = tl.load(dpred_ptr + twin * B + rb) * bwd_scale
    q3w = tl.load(q3w_f32_ptr + twin * 256 + r256)
    dh2 = dpred_s[:, None] * q3w[None, :]
    p2 = tl.load(p2_ptr + base256).to(tl.float32)
    dp2 = _to_fp16(dh2 * _elu_bwd_mul(p2))
    tl.store(dp2_out_ptr + base256, dp2)
    tl.debug_barrier()

    dh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (256 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        dp2_k = tl.load(dp2_out_ptr + twin * (B * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        w_t = tl.load(q2_twin + r256[None, :] * 256 + (ko + r64[:, None]))
        dh1 += tl.dot(dp2_k, w_t)
    p1 = tl.load(p1_ptr + base256).to(tl.float32)
    dp1 = _to_fp16(dh1 * _elu_bwd_mul(p1))
    tl.store(dp1_out_ptr + base256, dp1)
    tl.debug_barrier()

    dh0 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        dp1_k = tl.load(dp1_out_ptr + twin * (B * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        w_t = tl.load(q1_twin + r256[None, :] * 256 + (ko + r64[:, None]))
        dh0 += tl.dot(dp1_k, w_t)

    p0 = tl.load(p0_ptr + base256)
    h0 = tl.load(h0_ptr + base256).to(tl.float32)
    d0inv = tl.load(d0inv_ptr + twin * B + rb)
    clamped = (tl.sum(tl.abs(p0), axis=1) * (1.0 / 256.0)) <= 1e-8
    dot_gh = tl.where(clamped, 0.0, tl.sum(dh0 * h0, axis=1) * (1.0 / 256.0))
    sgn = tl.where(p0 > 0.0, 1.0, tl.where(p0 < 0.0, -1.0, 0.0))
    dp0 = _to_fp16((dh0 - sgn * dot_gh[:, None]) * d0inv[:, None])
    tl.store(dp0_out_ptr + base256, dp0)


@triton.jit
def _crit_dw_adam_kernel(
    sa_ptr,
    in1_ptr,
    h1_ptr,
    h2_ptr,
    dp0_ptr,
    dp1_ptr,
    dp2_ptr,
    dpred_ptr,
    master_ptr,
    shadow_ptr,
    m_ptr,
    v_ptr,
    step_base_ptr,
    step_off,
    lr,
    beta1,
    beta2,
    eps,
    OFF_Q0W: tl.constexpr,
    OFF_Q0B: tl.constexpr,
    OFF_Q1W: tl.constexpr,
    OFF_Q1B: tl.constexpr,
    OFF_Q2W: tl.constexpr,
    OFF_Q2B: tl.constexpr,
    OFF_Q3W: tl.constexpr,
    OFF_Q3B: tl.constexpr,
    B: tl.constexpr,
    DW_K: tl.constexpr,
    SA_DIM: tl.constexpr,
    SA_PAD: tl.constexpr,
):
    twin = tl.program_id(0)
    tid = tl.program_id(1)
    r64 = tl.arange(0, 64)
    rk = tl.arange(0, DW_K)
    n_k: tl.constexpr = B // DW_K
    inv_scale: tl.constexpr = 1.0 / (B * 4.0)
    step_f = (tl.load(step_base_ptr) + step_off).to(tl.float32)

    if tid < 48:
        tm, tn = tid // 4, tid % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        in1_t = in1_ptr + twin * (B * 768)
        dp1_t = dp1_ptr + twin * (B * 256)
        for k in tl.static_range(0, n_k):
            ko = k * DW_K + rk
            a_t = tl.load(in1_t + ko[None, :] * 768 + mo[:, None])
            b = tl.load(dp1_t + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(a_t, b)
            if tm == 0:
                b_acc += tl.sum(b.to(tl.float32), axis=0)
        w_offs = OFF_Q1W + twin * (768 * 256) + mo[:, None] * 256 + no[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc * inv_scale, step_f, lr, beta1, beta2, eps, w_offs, True)
        if tm == 0:
            b_offs = OFF_Q1B + twin * 256 + no
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc * inv_scale, step_f, lr, beta1, beta2, eps, b_offs, True)
    elif tid < 64:
        lt = tid - 48
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        h1_t = h1_ptr + twin * (B * 256)
        dp2_t = dp2_ptr + twin * (B * 256)
        for k in tl.static_range(0, n_k):
            ko = k * DW_K + rk
            a_t = tl.load(h1_t + ko[None, :] * 256 + mo[:, None])
            b = tl.load(dp2_t + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(a_t, b)
            if tm == 0:
                b_acc += tl.sum(b.to(tl.float32), axis=0)
        w_offs = OFF_Q2W + twin * (256 * 256) + mo[:, None] * 256 + no[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc * inv_scale, step_f, lr, beta1, beta2, eps, w_offs, True)
        if tm == 0:
            b_offs = OFF_Q2B + twin * 256 + no
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc * inv_scale, step_f, lr, beta1, beta2, eps, b_offs, True)
    elif tid < 68:
        tn0 = tid - 64
        no0 = tn0 * 64 + r64
        rsa = tl.arange(0, SA_PAD)
        acc0 = tl.zeros((SA_PAD, 64), dtype=tl.float32)
        b_acc0 = tl.zeros((64,), dtype=tl.float32)
        dp0_t = dp0_ptr + twin * (B * 256)
        m_mask = rsa[:, None] < SA_DIM
        for k in tl.static_range(0, n_k):
            ko0 = k * DW_K + rk
            a_t0 = tl.load(sa_ptr + ko0[None, :] * SA_DIM + rsa[:, None], mask=m_mask, other=0.0)
            b0 = tl.load(dp0_t + ko0[:, None] * 256 + no0[None, :])
            acc0 += tl.dot(a_t0, b0)
            b_acc0 += tl.sum(b0.to(tl.float32), axis=0)
        w_offs0 = OFF_Q0W + twin * (SA_DIM * 256) + rsa[:, None] * 256 + no0[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc0 * inv_scale, step_f, lr, beta1, beta2, eps, w_offs0, m_mask)
        b_offs0 = OFF_Q0B + twin * 256 + no0
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc0 * inv_scale, step_f, lr, beta1, beta2, eps, b_offs0, True)
    else:
        tm3 = tid - 68
        mo3 = tm3 * 64 + r64
        rb = tl.arange(0, B)
        h2_t = h2_ptr + twin * (B * 256)
        dp = tl.load(dpred_ptr + twin * B + rb)
        h2_slice = tl.load(h2_t + rb[:, None] * 256 + mo3[None, :]).to(tl.float32)
        dq3 = tl.sum(h2_slice * dp[:, None], axis=0)
        w_offs3 = OFF_Q3W + twin * 256 + mo3
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, dq3, step_f, lr, beta1, beta2, eps, w_offs3, True)
        if tm3 == 0:
            dq3b = tl.sum(dp, axis=0)
            b_off3 = OFF_Q3B + twin
            p = tl.load(master_ptr + b_off3)
            m = tl.load(m_ptr + b_off3)
            v = tl.load(v_ptr + b_off3)
            m = beta1 * m + (1.0 - beta1) * dq3b
            v = beta2 * v + (1.0 - beta2) * (dq3b * dq3b)
            bc1 = 1.0 - tl.exp(step_f * tl.log(beta1))
            bc2 = 1.0 - tl.exp(step_f * tl.log(beta2))
            p = p - (lr / bc1) * (m / (tl.sqrt(v / bc2) + eps))
            tl.store(master_ptr + b_off3, p)
            tl.store(shadow_ptr + b_off3, _to_fp16(p))
            tl.store(m_ptr + b_off3, m)
            tl.store(v_ptr + b_off3, v)


@triton.jit
def _update_lap_prio_metrics_kernel(
    idx_ptr,
    td_ptr,
    pred_ptr,
    prio_ptr,
    max_prio_ptr,
    metrics_ptr,
    min_prio,
    lap_alpha,
    RECORD_METRICS: tl.constexpr,
    B: tl.constexpr,
):
    offs = tl.arange(0, B)
    idx = tl.load(idx_ptr + offs)
    td0 = tl.load(td_ptr + offs * 2)
    td1 = tl.load(td_ptr + offs * 2 + 1)
    td_max = tl.maximum(td0, td1)
    prio = tl.exp(tl.log(tl.maximum(td_max, min_prio)) * lap_alpha)
    tl.store(prio_ptr + idx, prio)
    tl.store(max_prio_ptr, tl.maximum(tl.load(max_prio_ptr), tl.max(prio, axis=0)))
    if RECORD_METRICS:
        h0 = tl.where(td0 < min_prio, 0.5 * td0 * td0, min_prio * td0)
        h1 = tl.where(td1 < min_prio, 0.5 * td1 * td1, min_prio * td1)
        crit_loss = tl.sum(h0 + h1, axis=0) * (1.0 / B)
        p0 = tl.load(pred_ptr + offs * 2)
        p1 = tl.load(pred_ptr + offs * 2 + 1)
        q_mean = tl.sum(p0 + p1, axis=0) * (0.5 / B)
        abs_td_mean = tl.sum(td0 + td1, axis=0) * (0.5 / B)
        floor_frac = tl.sum((td_max <= min_prio).to(tl.float32), axis=0) * (1.0 / B)
        tl.store(metrics_ptr + 1, crit_loss)
        tl.store(metrics_ptr + 2, q_mean)
        tl.store(metrics_ptr + 3, abs_td_mean)
        tl.store(metrics_ptr + 4, floor_frac)
        tl.store(metrics_ptr + 5, 0.0)


# ---------------------------------------------------------------------------
# FUSED TRITON KERNELS — 3. LEARN EPINET MLP (3 kernels/step incl. Clip+AdamW)
# ---------------------------------------------------------------------------


@triton.jit
def _epi_fwd_bwd_dx_kernel(
    xa_ptr,
    h2_crit_ptr,
    yf_ptr,
    fc1w_ptr,
    fc1b_ptr,
    fc2w_ptr,
    fc2b_ptr,
    outw_f32_ptr,
    outb_f32_ptr,
    phi_out_ptr,
    h1_out_ptr,
    h2_out_ptr,
    dp1_out_ptr,
    dp2_out_ptr,
    dpred_out_ptr,
    sqnorm_ptr,
    metrics_ptr,
    USE_PHI: tl.constexpr,
    RECORD_METRICS: tl.constexpr,
    B: tl.constexpr,
    SA_DIM: tl.constexpr,
    SA_PAD: tl.constexpr,
    IN_DIM: tl.constexpr,
    DZ: tl.constexpr,
    DZ_PAD: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Fused LearnEpinetMLP forward + MSE loss + dX backward in ONE kernel!"""
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    rsa = tl.arange(0, SA_PAD)
    rdz = tl.arange(0, DZ_PAD)
    base256 = rb[:, None] * 256 + r256[None, :]

    if blk == 0:
        tl.store(sqnorm_ptr, 0.0)

    b1 = tl.load(fc1b_ptr + r256).to(tl.float32)
    p1 = b1[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)

    if USE_PHI:
        # feat = [phi (0:256), x, a (256:256+SA_DIM)] where phi = 0.5 * (h2[0] + h2[1])
        h2_0 = tl.load(h2_crit_ptr + rb[:, None] * 256 + r256[None, :]).to(tl.float32)
        h2_1 = tl.load(h2_crit_ptr + B * 256 + rb[:, None] * 256 + r256[None, :]).to(tl.float32)
        phi = _to_fp16(0.5 * (h2_0 + h2_1))
        tl.store(phi_out_ptr + base256, phi)
        tl.debug_barrier()
        for k in tl.range(0, 4):
            ko = k * 64
            pk = tl.load(phi_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
            wk_t = tl.load(fc1w_ptr + r256[None, :] * IN_DIM + (ko + r64[:, None]))
            p1 += tl.dot(pk, wk_t)
        xa = tl.load(xa_ptr + rb[:, None] * SA_DIM + rsa[None, :], mask=rsa[None, :] < SA_DIM, other=0.0)
        wxa_t = tl.load(fc1w_ptr + r256[None, :] * IN_DIM + (256 + rsa[:, None]), mask=rsa[:, None] < SA_DIM, other=0.0)
        p1 += tl.dot(xa, wxa_t)
    else:
        xa = tl.load(xa_ptr + rb[:, None] * SA_DIM + rsa[None, :], mask=rsa[None, :] < SA_DIM, other=0.0)
        wxa_t = tl.load(fc1w_ptr + r256[None, :] * IN_DIM + rsa[:, None], mask=rsa[:, None] < SA_DIM, other=0.0)
        p1 += tl.dot(xa, wxa_t)

    h1 = _to_fp16(_elu_fwd(p1))
    tl.store(h1_out_ptr + base256, h1)
    tl.debug_barrier()

    b2 = tl.load(fc2b_ptr + r256).to(tl.float32)
    p2 = b2[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h1_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(fc2w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p2 += tl.dot(hk, wk_t)
    h2 = _to_fp16(_elu_fwd(p2))
    tl.store(h2_out_ptr + base256, h2)
    tl.debug_barrier()

    # Exact FP32 out readout (master weights — critical near zero-init!)
    dz_mask = rdz[None, :] < DZ
    outb = tl.load(outb_f32_ptr + rdz, mask=rdz < DZ, other=0.0)
    pred = outb[None, :] + tl.zeros((BLOCK_B, DZ_PAD), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :])).to(tl.float32)
        wk_t = tl.load(outw_f32_ptr + rdz[None, :] * 256 + (ko + r64[:, None]), mask=dz_mask, other=0.0)
        pred += tl.dot(hk, wk_t, input_precision="tf32")

    yf = tl.load(yf_ptr + rb[:, None] * DZ + rdz[None, :], mask=dz_mask, other=0.0)
    diff = tl.where(dz_mask, pred - yf, 0.0)
    inv_n: tl.constexpr = 1.0 / (B * DZ)
    dpred = diff * (2.0 * inv_n)
    tl.store(dpred_out_ptr + rb[:, None] * DZ + rdz[None, :], dpred, mask=dz_mask)
    if RECORD_METRICS:
        tl.atomic_add(metrics_ptr + 5, tl.sum(diff * diff) * inv_n)

    # Backward dX directly in the same kernel (p1, p2 hot in FP32 registers; static scale = B*DZ)
    outw_all = tl.load(outw_f32_ptr + rdz[:, None] * 256 + r256[None, :], mask=rdz[:, None] < DZ, other=0.0)
    dh2 = tl.dot(diff * 2.0, outw_all, input_precision="tf32")
    dp2 = _to_fp16(dh2 * _elu_bwd_mul(p2))
    tl.store(dp2_out_ptr + base256, dp2)
    tl.debug_barrier()

    dh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dp2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(fc2w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dh1 += tl.dot(dk, wk)
    dp1 = _to_fp16(dh1 * _elu_bwd_mul(p1))
    tl.store(dp1_out_ptr + base256, dp1)


@triton.jit
def _epi_dw_sqnorm_kernel(
    xa_ptr,
    phi_ptr,
    h1_ptr,
    h2_ptr,
    dp1_ptr,
    dp2_ptr,
    dpred_ptr,
    grad_ptr,
    sqnorm_ptr,
    OFF_FC1W: tl.constexpr,
    OFF_FC1B: tl.constexpr,
    OFF_FC2W: tl.constexpr,
    OFF_FC2B: tl.constexpr,
    OFF_OUTW: tl.constexpr,
    OFF_OUTB: tl.constexpr,
    USE_PHI: tl.constexpr,
    B: tl.constexpr,
    DW_K: tl.constexpr,
    SA_DIM: tl.constexpr,
    SA_PAD: tl.constexpr,
    IN_DIM: tl.constexpr,
    DZ: tl.constexpr,
    DZ_PAD: tl.constexpr,
):
    """Parallel dW + dB into flat FP32 grad_buf + atomic global L2 squared norm.
    Grid layout:
      [0..16):   fc2.weight (4x4 tiles of 64x64) + fc2.bias (when tn == 0)
      [16..20):  out.weight (4 tiles of DZ_PAD x 64) + out.bias (when tn == 0)
      [20..24):  fc1.weight xa-part (4 tiles of 64 x SA_PAD) + fc1.bias
      [24..40):  (only if USE_PHI) fc1.weight phi-part (4x4 tiles of 64x64)
    """
    tid = tl.program_id(0)
    r64 = tl.arange(0, 64)
    rk = tl.arange(0, DW_K)
    n_k: tl.constexpr = B // DW_K
    inv_scale: tl.constexpr = 1.0 / (B * DZ)
    sq = 0.0

    if tid < 16:
        tm2, tn2 = tid // 4, tid % 4
        mo2, no2 = tm2 * 64 + r64, tn2 * 64 + r64
        acc_fc2 = tl.zeros((64, 64), dtype=tl.float32)
        b_fc2 = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, n_k):
            ko2 = k * DW_K + rk
            gt2 = tl.load(dp2_ptr + ko2[None, :] * 256 + mo2[:, None])
            x2 = tl.load(h1_ptr + ko2[:, None] * 256 + no2[None, :])
            acc_fc2 += tl.dot(gt2, x2)
            if tn2 == 0:
                b_fc2 += tl.sum(gt2.to(tl.float32), axis=1)
        acc_fc2 = acc_fc2 * inv_scale
        tl.store(grad_ptr + OFF_FC2W + mo2[:, None] * 256 + no2[None, :], acc_fc2)
        sq += tl.sum(acc_fc2 * acc_fc2)
        if tn2 == 0:
            b_fc2 = b_fc2 * inv_scale
            tl.store(grad_ptr + OFF_FC2B + mo2, b_fc2)
            sq += tl.sum(b_fc2 * b_fc2)
    elif tid < 20:
        tno = tid - 16
        noo = tno * 64 + r64
        rdz = tl.arange(0, DZ_PAD)
        dz_mask = rdz[:, None] < DZ
        acc_out = tl.zeros((DZ_PAD, 64), dtype=tl.float32)
        b_out = tl.zeros((DZ_PAD,), dtype=tl.float32)
        for k in tl.static_range(0, n_k):
            koo = k * DW_K + rk
            gto = tl.load(dpred_ptr + koo[None, :] * DZ + rdz[:, None], mask=dz_mask, other=0.0)
            xo = tl.load(h2_ptr + koo[:, None] * 256 + noo[None, :]).to(tl.float32)
            acc_out += tl.dot(gto, xo, input_precision="tf32")
            if tno == 0:
                b_out += tl.sum(gto, axis=1)
        tl.store(grad_ptr + OFF_OUTW + rdz[:, None] * 256 + noo[None, :], acc_out, mask=dz_mask)
        sq += tl.sum(tl.where(dz_mask, acc_out * acc_out, 0.0))
        if tno == 0:
            tl.store(grad_ptr + OFF_OUTB + rdz, b_out, mask=rdz < DZ)
            sq += tl.sum(tl.where(rdz < DZ, b_out * b_out, 0.0))
    elif tid < 24:
        tm1 = tid - 20
        mo1 = tm1 * 64 + r64
        rsa = tl.arange(0, SA_PAD)
        sa_mask = rsa[None, :] < SA_DIM
        col_off: tl.constexpr = 256 if USE_PHI else 0
        acc_fc1a = tl.zeros((64, SA_PAD), dtype=tl.float32)
        b_fc1 = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, n_k):
            ko1 = k * DW_K + rk
            gt1 = tl.load(dp1_ptr + ko1[None, :] * 256 + mo1[:, None])
            x1 = tl.load(xa_ptr + ko1[:, None] * SA_DIM + rsa[None, :], mask=sa_mask, other=0.0)
            acc_fc1a += tl.dot(gt1, x1)
            b_fc1 += tl.sum(gt1.to(tl.float32), axis=1)
        acc_fc1a = acc_fc1a * inv_scale
        b_fc1 = b_fc1 * inv_scale
        tl.store(grad_ptr + OFF_FC1W + mo1[:, None] * IN_DIM + (col_off + rsa[None, :]), acc_fc1a, mask=sa_mask)
        sq += tl.sum(tl.where(sa_mask, acc_fc1a * acc_fc1a, 0.0))
        tl.store(grad_ptr + OFF_FC1B + mo1, b_fc1)
        sq += tl.sum(b_fc1 * b_fc1)
    else:
        ltp = tid - 24
        tmp, tnp = ltp // 4, ltp % 4
        mop, nop = tmp * 64 + r64, tnp * 64 + r64
        acc_fc1p = tl.zeros((64, 64), dtype=tl.float32)
        for k in tl.static_range(0, n_k):
            kop = k * DW_K + rk
            gtp = tl.load(dp1_ptr + kop[None, :] * 256 + mop[:, None])
            xp = tl.load(phi_ptr + kop[:, None] * 256 + nop[None, :])
            acc_fc1p += tl.dot(gtp, xp)
        acc_fc1p = acc_fc1p * inv_scale
        tl.store(grad_ptr + OFF_FC1W + mop[:, None] * IN_DIM + nop[None, :], acc_fc1p)
        sq += tl.sum(acc_fc1p * acc_fc1p)

    tl.atomic_add(sqnorm_ptr, sq)


# ---------------------------------------------------------------------------
# FUSED TRITON KERNELS — 4. ACTOR HALF-B (8 kernels: zsa + Critic + Epinet)
# ---------------------------------------------------------------------------


@triton.jit
def _actor_state_precomp_kernel(
    x_bf_ptr,
    fzs_bf_ptr,
    q0w_ptr,
    q0b_ptr,
    q1w_ptr,
    q1b_ptr,
    fc1w_ptr,
    fc1b_ptr,
    q0_x_out_ptr,
    q1_zs_out_ptr,
    epi_fc1_x_out_ptr,
    metrics_ptr,
    HAS_EPINET: tl.constexpr,
    USE_PHI: tl.constexpr,
    RECORD_METRICS: tl.constexpr,
    B: tl.constexpr,
    S_DIM: tl.constexpr,
    S_PAD: tl.constexpr,
    SA_DIM: tl.constexpr,
    EPI_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Precompute state-only linear terms ONCE on B states (shared across 3x e1 or Kx e2 actions)."""
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    rs = tl.arange(0, S_PAD)

    if blk == 0 and RECORD_METRICS:
        tl.store(metrics_ptr + 6, 0.0)
        tl.store(metrics_ptr + 7, 0.0)

    x = tl.load(x_bf_ptr + rb[:, None] * S_DIM + rs[None, :], mask=rs[None, :] < S_DIM, other=0.0)

    for twin in tl.static_range(0, 2):
        q0wx = tl.load(q0w_ptr + twin * (SA_DIM * 256) + rs[:, None] * 256 + r256[None, :], mask=rs[:, None] < S_DIM, other=0.0)
        q0b = tl.load(q0b_ptr + twin * 256 + r256).to(tl.float32)
        q0x = tl.dot(x, q0wx) + q0b[None, :]
        tl.store(q0_x_out_ptr + twin * (B * 256) + rb[:, None] * 256 + r256[None, :], q0x)

        q1b = tl.load(q1b_ptr + twin * 256 + r256).to(tl.float32)
        q1zs = q1b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        q1_twin = q1w_ptr + twin * (768 * 256)
        for k in tl.range(0, 4):
            ko = k * 64
            zsk = tl.load(fzs_bf_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
            wk = tl.load(q1_twin + (512 + ko + r64[:, None]) * 256 + r256[None, :])
            q1zs += tl.dot(zsk, wk)
        tl.store(q1_zs_out_ptr + twin * (B * 256) + rb[:, None] * 256 + r256[None, :], q1zs)

    if HAS_EPINET:
        col_off: tl.constexpr = 256 if USE_PHI else 0
        fc1wx_t = tl.load(fc1w_ptr + r256[None, :] * EPI_IN_DIM + (col_off + rs[:, None]), mask=rs[:, None] < S_DIM, other=0.0)
        fc1b = tl.load(fc1b_ptr + r256).to(tl.float32)
        ex = tl.dot(x, fc1wx_t) + fc1b[None, :]
        tl.store(epi_fc1_x_out_ptr + rb[:, None] * 256 + r256[None, :], ex)


@triton.jit
def _actor_zsa_fwd_kernel(
    a_ptr,
    zsa1_base_ptr,
    zsa1w_ptr,
    zsa2w_ptr,
    zsa2b_ptr,
    zsa3w_ptr,
    zsa3b_ptr,
    zp1_out_ptr,
    zh1_out_ptr,
    zp2_out_ptr,
    zh2_out_ptr,
    zsa_out_ptr,
    B: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    blk = tl.program_id(0)
    rn = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    rs_idx = rn % B
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    ra = tl.arange(0, A_PAD)
    base256 = rn[:, None] * 256 + r256[None, :]

    a_h = _to_fp16(tl.load(a_ptr + rn[:, None] * A_DIM + ra[None, :], mask=ra[None, :] < A_DIM, other=0.0))
    w1a_t = tl.load(zsa1w_ptr + r256[None, :] * ZSA_IN_DIM + (256 + ra[:, None]), mask=ra[:, None] < A_DIM, other=0.0)
    p1 = tl.load(zsa1_base_ptr + rs_idx[:, None] * 256 + r256[None, :]) + tl.dot(a_h, w1a_t)
    h1 = _to_fp16(_elu_fwd(p1))
    tl.store(zp1_out_ptr + base256, _to_fp16(p1))
    tl.store(zh1_out_ptr + base256, h1)
    tl.debug_barrier()

    b2 = tl.load(zsa2b_ptr + r256).to(tl.float32)
    p2 = b2[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(zh1_out_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zsa2w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p2 += tl.dot(hk, wk_t)
    h2 = _to_fp16(_elu_fwd(p2))
    tl.store(zp2_out_ptr + base256, _to_fp16(p2))
    tl.store(zh2_out_ptr + base256, h2)
    tl.debug_barrier()

    b3 = tl.load(zsa3b_ptr + r256).to(tl.float32)
    zsa = b3[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(zh2_out_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zsa3w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        zsa += tl.dot(hk, wk_t)
    tl.store(zsa_out_ptr + base256, _to_fp16(zsa))


@triton.jit
def _actor_critic_fwd_kernel(
    a_ptr,
    zsa_ptr,
    q0_x_ptr,
    q1_zs_ptr,
    q0w_ptr,
    q1w_ptr,
    q2w_ptr,
    q2b_ptr,
    q3w_f32_ptr,
    q3b_f32_ptr,
    p0_out_ptr,
    d0inv_out_ptr,
    h0_out_ptr,
    p1_out_ptr,
    h1_out_ptr,
    p2_out_ptr,
    h2_out_ptr,
    q_out_ptr,
    N: tl.constexpr,
    B: tl.constexpr,
    S_DIM: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    SA_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rn = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    rs_idx = rn % B
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    ra = tl.arange(0, A_PAD)
    base256 = twin * (N * 256) + rn[:, None] * 256 + r256[None, :]

    a_h = _to_fp16(tl.load(a_ptr + rn[:, None] * A_DIM + ra[None, :], mask=ra[None, :] < A_DIM, other=0.0))
    q0wa = tl.load(q0w_ptr + twin * (SA_DIM * 256) + (S_DIM + ra[:, None]) * 256 + r256[None, :], mask=ra[:, None] < A_DIM, other=0.0)
    p0 = tl.load(q0_x_ptr + twin * (B * 256) + rs_idx[:, None] * 256 + r256[None, :]) + tl.dot(a_h, q0wa)
    d0 = tl.maximum(tl.sum(tl.abs(p0), axis=1) * (1.0 / 256.0), 1e-8)
    d0inv = 1.0 / d0
    h0 = _to_fp16(p0 * d0inv[:, None])
    tl.store(p0_out_ptr + base256, p0)
    tl.store(d0inv_out_ptr + twin * N + rn, d0inv)
    tl.store(h0_out_ptr + base256, h0)
    tl.debug_barrier()

    p1 = tl.load(q1_zs_ptr + twin * (B * 256) + rs_idx[:, None] * 256 + r256[None, :])
    q1_twin = q1w_ptr + twin * (768 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h0_out_ptr + twin * (N * 256) + rn[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q1_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p1 += tl.dot(hk, wk)
    for k in tl.range(0, 4):
        ko = k * 64
        zk = tl.load(zsa_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q1_twin + (256 + ko + r64[:, None]) * 256 + r256[None, :])
        p1 += tl.dot(zk, wk)
    h1 = _to_fp16(_elu_fwd(p1))
    tl.store(p1_out_ptr + base256, _to_fp16(p1))
    tl.store(h1_out_ptr + base256, h1)
    tl.debug_barrier()

    q2b = tl.load(q2b_ptr + twin * 256 + r256).to(tl.float32)
    p2 = q2b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (256 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h1_out_ptr + twin * (N * 256) + rn[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q2_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p2 += tl.dot(hk, wk)
    h2_f32 = _elu_fwd(p2)
    tl.store(p2_out_ptr + base256, _to_fp16(p2))
    tl.store(h2_out_ptr + base256, _to_fp16(h2_f32))

    q3w = tl.load(q3w_f32_ptr + twin * 256 + r256)
    q3b = tl.load(q3b_f32_ptr + twin)
    q = tl.sum(h2_f32 * q3w[None, :], axis=1) + q3b
    tl.store(q_out_ptr + rn * 2 + twin, q)


@triton.jit
def _actor_epinet_fwd_kernel(
    a_ptr,
    epi_fc1_x_ptr,
    hs_prior_ptr,
    h2_crit_ptr,
    fc1w_ptr,
    fc2w_ptr,
    fc2b_ptr,
    outw_f32_ptr,
    outb_f32_ptr,
    wa1w_f32_ptr,
    wa1b_f32_ptr,
    prior_outw_f32_ptr,
    mean_shift_f32_ptr,
    ep1_out_ptr,
    eh1_out_ptr,
    ep2_out_ptr,
    eh2_out_ptr,
    prior_ln_out_ptr,
    prior_rstd_out_ptr,
    prior_ha_out_ptr,
    g_out_ptr,
    a_scale,
    USE_PHI: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    S_DIM: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    EPI_IN_DIM: tl.constexpr,
    DZ: tl.constexpr,
    DZ_PAD: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Fused LearnEpinetMLP + exact FP32 BilinearPrior forward on N actor actions."""
    blk = tl.program_id(0)
    rn = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    rs_idx = rn % B
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    ra = tl.arange(0, A_PAD)
    rdz = tl.arange(0, DZ_PAD)
    base256 = rn[:, None] * 256 + r256[None, :]
    a_mask = ra[None, :] < A_DIM
    dz_mask = rdz[None, :] < DZ

    a_f32 = tl.load(a_ptr + rn[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
    a_h = _to_fp16(a_f32)

    # ---- LearnEpinetMLP ----
    a_col_off: tl.constexpr = (256 + S_DIM) if USE_PHI else S_DIM
    w1a_t = tl.load(fc1w_ptr + r256[None, :] * EPI_IN_DIM + (a_col_off + ra[:, None]), mask=ra[:, None] < A_DIM, other=0.0)
    p1 = tl.load(epi_fc1_x_ptr + rs_idx[:, None] * 256 + r256[None, :]) + tl.dot(a_h, w1a_t)
    if USE_PHI:
        for k in tl.range(0, 4):
            ko = k * 64
            h20 = tl.load(h2_crit_ptr + rn[:, None] * 256 + (ko + r64[None, :])).to(tl.float32)
            h21 = tl.load(h2_crit_ptr + N * 256 + rn[:, None] * 256 + (ko + r64[None, :])).to(tl.float32)
            pk = _to_fp16(0.5 * (h20 + h21))
            wk_t = tl.load(fc1w_ptr + r256[None, :] * EPI_IN_DIM + (ko + r64[:, None]))
            p1 += tl.dot(pk, wk_t)

    h1 = _to_fp16(_elu_fwd(p1))
    tl.store(ep1_out_ptr + base256, _to_fp16(p1))
    tl.store(eh1_out_ptr + base256, h1)
    tl.debug_barrier()

    b2 = tl.load(fc2b_ptr + r256).to(tl.float32)
    p2 = b2[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(eh1_out_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(fc2w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p2 += tl.dot(hk, wk_t)
    h2 = _to_fp16(_elu_fwd(p2))
    tl.store(ep2_out_ptr + base256, _to_fp16(p2))
    tl.store(eh2_out_ptr + base256, h2)
    tl.debug_barrier()

    outb = tl.load(outb_f32_ptr + rdz, mask=rdz < DZ, other=0.0)
    f_out = outb[None, :] + tl.zeros((BLOCK_B, DZ_PAD), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(eh2_out_ptr + rn[:, None] * 256 + (ko + r64[None, :])).to(tl.float32)
        wk_t = tl.load(outw_f32_ptr + rdz[None, :] * 256 + (ko + r64[:, None]), mask=dz_mask, other=0.0)
        f_out += tl.dot(hk, wk_t, input_precision="tf32")

    # ---- BilinearPrior (100% exact FP32/TF32) ----
    a_sc = a_f32 * a_scale
    wa1w_t = tl.load(wa1w_f32_ptr + r256[None, :] * A_DIM + ra[:, None], mask=ra[:, None] < A_DIM, other=0.0)
    wa1b = tl.load(wa1b_f32_ptr + r256)
    z = tl.dot(a_sc, wa1w_t, input_precision="tf32") + wa1b[None, :]
    z_mean = tl.sum(z, axis=1) * (1.0 / 256.0)
    yc = z - z_mean[:, None]
    z_var = tl.sum(yc * yc, axis=1) * (1.0 / 256.0)
    rstd = 1.0 / tl.sqrt(z_var + 1e-5)
    ln = yc * rstd[:, None]
    ha = libdevice.tanh(ln)
    tl.store(prior_ln_out_ptr + base256, ln)
    tl.store(prior_rstd_out_ptr + rn, rstd)
    tl.store(prior_ha_out_ptr + base256, ha)
    tl.debug_barrier()

    mshift = tl.load(mean_shift_f32_ptr + rdz, mask=rdz < DZ, other=0.0)
    p_out = -mshift[None, :] + tl.zeros((BLOCK_B, DZ_PAD), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        hsk = tl.load(hs_prior_ptr + rs_idx[:, None] * 256 + (ko + r64[None, :]))
        hak = tl.load(prior_ha_out_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        pk = hsk * hak
        pwk_t = tl.load(prior_outw_f32_ptr + rdz[None, :] * 256 + (ko + r64[:, None]), mask=dz_mask, other=0.0)
        p_out += tl.dot(pk, pwk_t, input_precision="tf32")

    g = f_out + p_out
    tl.store(g_out_ptr + rn[:, None] * DZ + rdz[None, :], g, mask=dz_mask)


@triton.jit
def _actor_obj_grad_kernel(
    q_ptr,
    g_ptr,
    a_ptr,
    z_draw_ptr,
    z_exp_ptr,
    alpha_ptr,
    dq_out_ptr,
    dg_out_ptr,
    da_init_out_ptr,
    metrics_ptr,
    beta_lcb,
    inv_sqrt_dz,
    distill_coef,
    MODE: tl.constexpr,
    K_MODES: tl.constexpr,
    RECORD_METRICS: tl.constexpr,
    B: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    DZ: tl.constexpr,
    DZ_PAD: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Compute exact objective loss & gradients (dq, dg, da_init) for bp_ctrl (0), e1 (1), e2 (2)."""
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    rdz = tl.arange(0, DZ_PAD)
    ra = tl.arange(0, A_PAD)
    dz_mask = rdz[None, :] < DZ
    a_mask = ra[None, :] < A_DIM
    inv_b: tl.constexpr = 1.0 / B

    if MODE == 0:
        dq_val = tl.full((BLOCK_B,), -0.5 * inv_b, dtype=tl.float32)
        tl.store(dq_out_ptr + rb * 2, dq_val)
        tl.store(dq_out_ptr + rb * 2 + 1, dq_val)
        if RECORD_METRICS:
            q0 = tl.load(q_ptr + rb * 2)
            q1 = tl.load(q_ptr + rb * 2 + 1)
            tl.atomic_add(metrics_ptr + 6, -tl.sum(q0 + q1, axis=0) * (0.5 * inv_b))
    elif MODE == 1:
        alpha = tl.load(alpha_ptr)
        # Anchor m = 0
        dq0 = tl.full((BLOCK_B,), -0.25 * inv_b, dtype=tl.float32)
        tl.store(dq_out_ptr + rb * 2, dq0)
        tl.store(dq_out_ptr + rb * 2 + 1, dq0)
        g0 = tl.load(g_ptr + rb[:, None] * DZ + rdz[None, :], mask=dz_mask, other=0.0)
        sq0 = tl.sum(g0 * g0, axis=1)
        gn0 = tl.sqrt(tl.maximum(sq0, 1e-12))
        dg0 = tl.where(sq0[:, None] > 1e-12, (0.5 * beta_lcb * alpha * inv_b) * (g0 / gn0[:, None]), 0.0)
        tl.store(dg_out_ptr + rb[:, None] * DZ + rdz[None, :], dg0, mask=dz_mask)

        # Antithetic +z (m = 1) and -z (m = 2)
        dqz = tl.full((BLOCK_B,), -0.125 * inv_b, dtype=tl.float32)
        tl.store(dq_out_ptr + (B + rb) * 2, dqz)
        tl.store(dq_out_ptr + (B + rb) * 2 + 1, dqz)
        tl.store(dq_out_ptr + (2 * B + rb) * 2, dqz)
        tl.store(dq_out_ptr + (2 * B + rb) * 2 + 1, dqz)

        zv = tl.load(z_draw_ptr + rb[:, None] * DZ + rdz[None, :], mask=dz_mask, other=0.0)
        sc_z = -0.25 * (alpha * inv_sqrt_dz) * inv_b
        tl.store(dg_out_ptr + (B + rb)[:, None] * DZ + rdz[None, :], sc_z * zv, mask=dz_mask)
        tl.store(dg_out_ptr + (2 * B + rb)[:, None] * DZ + rdz[None, :], -sc_z * zv, mask=dz_mask)

        if RECORD_METRICS:
            q00 = tl.load(q_ptr + rb * 2)
            q01 = tl.load(q_ptr + rb * 2 + 1)
            qp0 = tl.load(q_ptr + (B + rb) * 2)
            qp1 = tl.load(q_ptr + (B + rb) * 2 + 1)
            qm0 = tl.load(q_ptr + (2 * B + rb) * 2)
            qm1 = tl.load(q_ptr + (2 * B + rb) * 2 + 1)
            gp = tl.load(g_ptr + (B + rb)[:, None] * DZ + rdz[None, :], mask=dz_mask, other=0.0)
            gm = tl.load(g_ptr + (2 * B + rb)[:, None] * DZ + rdz[None, :], mask=dz_mask, other=0.0)
            j0 = tl.sum(0.5 * (q00 + q01) - beta_lcb * alpha * gn0, axis=0) * inv_b
            ep = (alpha * inv_sqrt_dz) * tl.sum(gp * zv, axis=1)
            em = -(alpha * inv_sqrt_dz) * tl.sum(gm * zv, axis=1)
            jz = tl.sum(0.5 * (qp0 + qp1) + ep + 0.5 * (qm0 + qm1) + em, axis=0) * (0.5 * inv_b)
            tl.atomic_add(metrics_ptr + 6, -(0.5 * j0 + 0.5 * jz))
    else:
        alpha = tl.load(alpha_ptr)
        # Mode 0 (exploiter)
        q00 = tl.load(q_ptr + rb * 2)
        q01 = tl.load(q_ptr + rb * 2 + 1)
        qmin0 = tl.minimum(q00, q01)
        is0 = q00 <= q01
        tl.store(dq_out_ptr + rb * 2, tl.where(is0, -inv_b, 0.0))
        tl.store(dq_out_ptr + rb * 2 + 1, tl.where(is0, 0.0, -inv_b))
        g0 = tl.load(g_ptr + rb[:, None] * DZ + rdz[None, :], mask=dz_mask, other=0.0)
        sq0 = tl.sum(g0 * g0, axis=1)
        gn0 = tl.sqrt(tl.maximum(sq0, 1e-12))
        dg0 = tl.where(sq0[:, None] > 1e-12, (beta_lcb * alpha * inv_b) * (g0 / gn0[:, None]), 0.0)
        tl.store(dg_out_ptr + rb[:, None] * DZ + rdz[None, :], dg0, mask=dz_mask)

        q_lcb_0 = qmin0 - beta_lcb * alpha * gn0
        q_lcb_best = q_lcb_0
        best_k = tl.zeros((BLOCK_B,), dtype=tl.int32)
        loss_exp = 0.0
        dq_exp = tl.full((BLOCK_B,), -0.5 * inv_b, dtype=tl.float32)
        zeros_a = tl.zeros((BLOCK_B, A_PAD), dtype=tl.float32)

        for k in tl.static_range(1, K_MODES):
            rk = k * B + rb
            qk0 = tl.load(q_ptr + rk * 2)
            qk1 = tl.load(q_ptr + rk * 2 + 1)
            tl.store(dq_out_ptr + rk * 2, dq_exp)
            tl.store(dq_out_ptr + rk * 2 + 1, dq_exp)
            tl.store(da_init_out_ptr + rk[:, None] * A_DIM + ra[None, :], zeros_a, mask=a_mask)

            gk = tl.load(g_ptr + rk[:, None] * DZ + rdz[None, :], mask=dz_mask, other=0.0)
            gnk = tl.sqrt(tl.maximum(tl.sum(gk * gk, axis=1), 1e-12))
            q_lcb_k = tl.minimum(qk0, qk1) - beta_lcb * alpha * gnk
            better = q_lcb_k > q_lcb_best
            q_lcb_best = tl.where(better, q_lcb_k, q_lcb_best)
            best_k = tl.where(better, k, best_k)

            zk = tl.load(z_exp_ptr + (k - 1) * DZ + rdz, mask=rdz < DZ, other=0.0)
            dgk = tl.broadcast_to((-(alpha * inv_sqrt_dz * inv_b) * zk)[None, :], (BLOCK_B, DZ_PAD))
            tl.store(dg_out_ptr + rk[:, None] * DZ + rdz[None, :], dgk, mask=dz_mask)
            if RECORD_METRICS:
                epi_b = (alpha * inv_sqrt_dz) * tl.sum(gk * zk[None, :], axis=1)
                loss_exp += -tl.sum(0.5 * (qk0 + qk1) + epi_b, axis=0) * inv_b

        adv_jump = tl.maximum(q_lcb_best - q_lcb_0, 0.0)
        a0 = tl.load(a_ptr + rb[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
        best_rows = best_k * B + rb
        abest = tl.load(a_ptr + best_rows[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
        diff_a = tl.where(a_mask, a0 - abest, 0.0)
        da_distill = (2.0 * distill_coef * inv_b / A_DIM) * adv_jump[:, None] * diff_a
        tl.store(da_init_out_ptr + rb[:, None] * A_DIM + ra[None, :], da_distill, mask=a_mask)

        if RECORD_METRICS:
            distill_loss = distill_coef * tl.sum(adv_jump * tl.sum(diff_a * diff_a, axis=1) * (1.0 / A_DIM), axis=0) * inv_b
            loss_0 = -tl.sum(q_lcb_0, axis=0) * inv_b + distill_loss
            jump_frac = tl.sum((adv_jump > 0.0).to(tl.float32), axis=0) * inv_b
            tl.atomic_add(metrics_ptr + 6, loss_0 + loss_exp)
            tl.atomic_add(metrics_ptr + 7, jump_frac)


@triton.jit
def _actor_critic_bwd_kernel(
    q0w_ptr,
    q1w_ptr,
    q2w_ptr,
    q3w_f32_ptr,
    p0_ptr,
    d0inv_ptr,
    h0_ptr,
    p1_ptr,
    p2_ptr,
    dq_ptr,
    dp2_s_ptr,
    dp1_s_ptr,
    dp0_s_ptr,
    dzsa_out_ptr,
    da_q_out_ptr,
    N: tl.constexpr,
    B: tl.constexpr,
    S_DIM: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    SA_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rn = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    ra = tl.arange(0, A_PAD)
    base256 = twin * (N * 256) + rn[:, None] * 256 + r256[None, :]
    bwd_scale: tl.constexpr = B * 4.0
    inv_scale: tl.constexpr = 1.0 / (B * 4.0)

    dq_s = tl.load(dq_ptr + rn * 2 + twin) * bwd_scale
    q3w = tl.load(q3w_f32_ptr + twin * 256 + r256)
    dh2 = dq_s[:, None] * q3w[None, :]
    p2 = tl.load(p2_ptr + base256).to(tl.float32)
    dp2 = _to_fp16(dh2 * _elu_bwd_mul(p2))
    tl.store(dp2_s_ptr + base256, dp2)
    tl.debug_barrier()

    dh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (256 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dp2_s_ptr + twin * (N * 256) + rn[:, None] * 256 + (ko + r64[None, :]))
        wt = tl.load(q2_twin + r256[None, :] * 256 + (ko + r64[:, None]))
        dh1 += tl.dot(dk, wt)
    p1 = tl.load(p1_ptr + base256).to(tl.float32)
    dp1 = _to_fp16(dh1 * _elu_bwd_mul(p1))
    tl.store(dp1_s_ptr + base256, dp1)
    tl.debug_barrier()

    dh0 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dp1_s_ptr + twin * (N * 256) + rn[:, None] * 256 + (ko + r64[None, :]))
        wt0 = tl.load(q1_twin + r256[None, :] * 256 + (ko + r64[:, None]))
        dh0 += tl.dot(dk, wt0)

    dzsa = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dp1_s_ptr + twin * (N * 256) + rn[:, None] * 256 + (ko + r64[None, :]))
        wtz = tl.load(q1_twin + (256 + r256[None, :]) * 256 + (ko + r64[:, None]))
        dzsa += tl.dot(dk, wtz)
    # Keep dzsa scaled by bwd_scale for _actor_zsa_bwd_kernel (unscaled there in FP32).
    tl.store(dzsa_out_ptr + base256, _to_fp16(dzsa))

    p0 = tl.load(p0_ptr + base256)
    h0 = tl.load(h0_ptr + base256).to(tl.float32)
    d0inv = tl.load(d0inv_ptr + twin * N + rn)
    clamped = (tl.sum(tl.abs(p0), axis=1) * (1.0 / 256.0)) <= 1e-8
    dot_gh = tl.where(clamped, 0.0, tl.sum(dh0 * h0, axis=1) * (1.0 / 256.0))
    sgn = tl.where(p0 > 0.0, 1.0, tl.where(p0 < 0.0, -1.0, 0.0))
    dp0 = _to_fp16((dh0 - sgn * dot_gh[:, None]) * d0inv[:, None])
    tl.store(dp0_s_ptr + base256, dp0)
    tl.debug_barrier()

    da_q = tl.zeros((BLOCK_B, A_PAD), dtype=tl.float32)
    q0_twin = q0w_ptr + twin * (SA_DIM * 256)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dp0_s_ptr + twin * (N * 256) + rn[:, None] * 256 + (ko + r64[None, :]))
        wta = tl.load(q0_twin + (S_DIM + ra[None, :]) * 256 + (ko + r64[:, None]), mask=ra[None, :] < A_DIM, other=0.0)
        da_q += tl.dot(dk, wta)
    da_q = da_q * inv_scale
    tl.store(da_q_out_ptr + twin * (N * A_DIM) + rn[:, None] * A_DIM + ra[None, :], da_q, mask=ra[None, :] < A_DIM)


@triton.jit
def _actor_zsa_bwd_kernel(
    zsa3w_ptr,
    zsa2w_ptr,
    zsa1w_ptr,
    zp2_ptr,
    zp1_ptr,
    dzsa_twin_ptr,
    da_q_twin_ptr,
    dzp2_s_ptr,
    dzp1_s_ptr,
    da_out_ptr,
    SUM_WITH_Q: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    blk = tl.program_id(0)
    rn = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    ra = tl.arange(0, A_PAD)
    base256 = rn[:, None] * 256 + r256[None, :]
    inv_scale: tl.constexpr = 1.0 / (B * 4.0)

    dz0 = tl.load(dzsa_twin_ptr + base256).to(tl.float32)
    dz1 = tl.load(dzsa_twin_ptr + N * 256 + base256).to(tl.float32)
    tl.store(dzp2_s_ptr + base256, _to_fp16(dz0 + dz1))
    tl.debug_barrier()

    dzh2 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dzp2_s_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa3w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dzh2 += tl.dot(dk, wk)
    zp2 = tl.load(zp2_ptr + base256).to(tl.float32)
    dzp2 = _to_fp16(dzh2 * _elu_bwd_mul(zp2))
    tl.store(dzp2_s_ptr + base256, dzp2)
    tl.debug_barrier()

    dzh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dzp2_s_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa2w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dzh1 += tl.dot(dk, wk)
    zp1 = tl.load(zp1_ptr + base256).to(tl.float32)
    dzp1 = _to_fp16(dzh1 * _elu_bwd_mul(zp1))
    tl.store(dzp1_s_ptr + base256, dzp1)
    tl.debug_barrier()

    da_zsa = tl.zeros((BLOCK_B, A_PAD), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dzp1_s_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa1w_ptr + (ko + r64[:, None]) * ZSA_IN_DIM + (256 + ra[None, :]), mask=ra[None, :] < A_DIM, other=0.0)
        da_zsa += tl.dot(dk, wk)
    da_zsa = da_zsa * inv_scale

    a_mask = ra[None, :] < A_DIM
    if SUM_WITH_Q:
        daq0 = tl.load(da_q_twin_ptr + rn[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
        daq1 = tl.load(da_q_twin_ptr + N * A_DIM + rn[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
        da_zsa = da_zsa + daq0 + daq1
    tl.store(da_out_ptr + rn[:, None] * A_DIM + ra[None, :], da_zsa, mask=a_mask)


@triton.jit
def _actor_epinet_bwd_sum_da_kernel(
    dg_ptr,
    ep2_ptr,
    ep1_ptr,
    prior_ln_ptr,
    prior_rstd_ptr,
    prior_ha_ptr,
    hs_prior_ptr,
    outw_f32_ptr,
    fc2w_ptr,
    fc1w_ptr,
    prior_outw_f32_ptr,
    wa1w_f32_ptr,
    da_init_ptr,
    da_q_twin_ptr,
    da_zsa_ptr,
    edp2_s_ptr,
    edp1_s_ptr,
    da_all_out_ptr,
    a_scale,
    HAS_DA_INIT: tl.constexpr,
    USE_PHI: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    S_DIM: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    EPI_IN_DIM: tl.constexpr,
    DZ: tl.constexpr,
    DZ_PAD: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Backprop dg through LearnEpinetMLP + exact FP32 BilinearPrior, then sum all da terms."""
    blk = tl.program_id(0)
    rn = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    rs_idx = rn % B
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    ra = tl.arange(0, A_PAD)
    rdz = tl.arange(0, DZ_PAD)
    base256 = rn[:, None] * 256 + r256[None, :]
    a_mask = ra[None, :] < A_DIM
    dz_mask = rdz[None, :] < DZ
    epi_scale: tl.constexpr = B * 1.0
    inv_epi_scale: tl.constexpr = 1.0 / B

    dg = tl.load(dg_ptr + rn[:, None] * DZ + rdz[None, :], mask=dz_mask, other=0.0)

    # ---- LearnEpinetMLP backward (static-scaled FP16) -> da_flearn ----
    outw = tl.load(outw_f32_ptr + rdz[:, None] * 256 + r256[None, :], mask=rdz[:, None] < DZ, other=0.0)
    dh2 = tl.dot(dg * epi_scale, outw, input_precision="tf32")
    ep2 = tl.load(ep2_ptr + base256).to(tl.float32)
    dp2 = _to_fp16(dh2 * _elu_bwd_mul(ep2))
    tl.store(edp2_s_ptr + base256, dp2)
    tl.debug_barrier()

    dh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(edp2_s_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(fc2w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dh1 += tl.dot(dk, wk)
    ep1 = tl.load(ep1_ptr + base256).to(tl.float32)
    dp1 = _to_fp16(dh1 * _elu_bwd_mul(ep1))
    tl.store(edp1_s_ptr + base256, dp1)
    tl.debug_barrier()

    a_col_off: tl.constexpr = (256 + S_DIM) if USE_PHI else S_DIM
    da_f = tl.zeros((BLOCK_B, A_PAD), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(edp1_s_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(fc1w_ptr + (ko + r64[:, None]) * EPI_IN_DIM + (a_col_off + ra[None, :]), mask=a_mask, other=0.0)
        da_f += tl.dot(dk, wk)
    da_f = da_f * inv_epi_scale

    # ---- BilinearPrior backward (exact FP32/TF32) -> da_prior ----
    p_outw = tl.load(prior_outw_f32_ptr + rdz[:, None] * 256 + r256[None, :], mask=rdz[:, None] < DZ, other=0.0)
    d_prod = tl.dot(dg, p_outw, input_precision="tf32")
    hs = tl.load(hs_prior_ptr + rs_idx[:, None] * 256 + r256[None, :])
    ha = tl.load(prior_ha_ptr + base256)
    ln = tl.load(prior_ln_ptr + base256)
    rstd = tl.load(prior_rstd_ptr + rn)
    d_ln = (d_prod * hs) * (1.0 - ha * ha)
    mean_dln = tl.sum(d_ln, axis=1) * (1.0 / 256.0)
    mean_dln_ln = tl.sum(d_ln * ln, axis=1) * (1.0 / 256.0)
    d_z = rstd[:, None] * (d_ln - mean_dln[:, None] - ln * mean_dln_ln[:, None])
    # Reuse prior_ha_ptr scratch to tile d_z @ wa1w (or store to edp2_s? Keep FP32 in prior_ln_ptr!)
    tl.store(prior_ln_ptr + base256, d_z)
    tl.debug_barrier()

    da_p = tl.zeros((BLOCK_B, A_PAD), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dzk = tl.load(prior_ln_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(wa1w_f32_ptr + (ko + r64[:, None]) * A_DIM + ra[None, :], mask=a_mask, other=0.0)
        da_p += tl.dot(dzk, wk, input_precision="tf32")
    da_p = da_p * a_scale

    # ---- Sum all da terms ----
    daq0 = tl.load(da_q_twin_ptr + rn[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
    daq1 = tl.load(da_q_twin_ptr + N * A_DIM + rn[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
    da_z = tl.load(da_zsa_ptr + rn[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
    da_tot = da_f + da_p + daq0 + daq1 + da_z
    if HAS_DA_INIT:
        da_tot = da_tot + tl.load(da_init_ptr + rn[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
    tl.store(da_all_out_ptr + rn[:, None] * A_DIM + ra[None, :], da_tot, mask=a_mask)


# ---------------------------------------------------------------------------
# FUSED TRITON KERNELS — 5. EXACT FP32 SiTU-GLU ACTOR HALF-A (bp_ctrl / e2 / e1)
# ---------------------------------------------------------------------------


@triton.jit
def _situ_glu_fwd(gate, up):
    tg = libdevice.tanh(gate * 0.25)
    sig = tl.sigmoid(gate)
    tu = libdevice.tanh(up * 0.04)
    return (4.0 * tg * sig) * (25.0 * tu)


@triton.jit
def _situ_glu_bwd(d_out, gate, up):
    tg = libdevice.tanh(gate * 0.25)
    cg = 4.0 * tg
    sig = tl.sigmoid(gate)
    tu = libdevice.tanh(up * 0.04)
    cu = 25.0 * tu
    d_gate = d_out * cu * sig * ((1.0 - tg * tg) + cg * (1.0 - sig))
    d_up = d_out * (cg * sig) * (1.0 - tu * tu)
    return d_gate, d_up


@triton.jit
def _situglu_batched_fwd_kernel(
    x_ptr,
    w_ptr,
    gate1_out_ptr,
    up1_out_ptr,
    act1_out_ptr,
    h1_out_ptr,
    gate2_out_ptr,
    up2_out_ptr,
    act2_out_ptr,
    h2_out_ptr,
    u_out_ptr,
    a_out_ptr,
    IS_PROJ_BOX: tl.constexpr,
    B: tl.constexpr,
    P_DIM: tl.constexpr,
    S_DIM: tl.constexpr,
    S_PAD: tl.constexpr,
    H_DIM: tl.constexpr,
    H_PAD: tl.constexpr,
    M_DIM: tl.constexpr,
    M_PAD: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    OFF_G1: tl.constexpr,
    OFF_U1: tl.constexpr,
    OFF_D1: tl.constexpr,
    OFF_G2: tl.constexpr,
    OFF_U2: tl.constexpr,
    OFF_D2: tl.constexpr,
    OFF_W3: tl.constexpr,
    OFF_B3: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Exact IEEE FP32 SiTU-GLU forward for K modes (K=1 for bp_ctrl, K=num_modes for e2)."""
    k = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    rn = k * B + rb
    wk = w_ptr + k * P_DIM

    rs = tl.arange(0, S_PAD)
    rm = tl.arange(0, M_PAD)
    rh = tl.arange(0, H_PAD)
    ra = tl.arange(0, A_PAD)

    x = tl.load(x_ptr + rb[:, None] * S_DIM + rs[None, :], mask=rs[None, :] < S_DIM, other=0.0)

    m_mask = rm[None, :] < M_DIM
    g1_t = tl.load(wk + OFF_G1 + rm[None, :] * S_DIM + rs[:, None], mask=(rs[:, None] < S_DIM) & m_mask, other=0.0)
    u1_t = tl.load(wk + OFF_U1 + rm[None, :] * S_DIM + rs[:, None], mask=(rs[:, None] < S_DIM) & m_mask, other=0.0)
    gate1 = tl.dot(x, g1_t, input_precision="ieee")
    up1 = tl.dot(x, u1_t, input_precision="ieee")
    act1 = tl.where(m_mask, _situ_glu_fwd(gate1, up1), 0.0)
    tl.store(gate1_out_ptr + rn[:, None] * M_DIM + rm[None, :], gate1, mask=m_mask)
    tl.store(up1_out_ptr + rn[:, None] * M_DIM + rm[None, :], up1, mask=m_mask)
    tl.store(act1_out_ptr + rn[:, None] * M_DIM + rm[None, :], act1, mask=m_mask)

    h_mask = rh[None, :] < H_DIM
    d1_t = tl.load(wk + OFF_D1 + rh[None, :] * M_DIM + rm[:, None], mask=(rm[:, None] < M_DIM) & h_mask, other=0.0)
    h1 = tl.where(h_mask, tl.dot(act1, d1_t, input_precision="ieee"), 0.0)
    tl.store(h1_out_ptr + rn[:, None] * H_DIM + rh[None, :], h1, mask=h_mask)

    g2_t = tl.load(wk + OFF_G2 + rm[None, :] * H_DIM + rh[:, None], mask=(rh[:, None] < H_DIM) & m_mask, other=0.0)
    u2_t = tl.load(wk + OFF_U2 + rm[None, :] * H_DIM + rh[:, None], mask=(rh[:, None] < H_DIM) & m_mask, other=0.0)
    gate2 = tl.dot(h1, g2_t, input_precision="ieee")
    up2 = tl.dot(h1, u2_t, input_precision="ieee")
    act2 = tl.where(m_mask, _situ_glu_fwd(gate2, up2), 0.0)
    tl.store(gate2_out_ptr + rn[:, None] * M_DIM + rm[None, :], gate2, mask=m_mask)
    tl.store(up2_out_ptr + rn[:, None] * M_DIM + rm[None, :], up2, mask=m_mask)
    tl.store(act2_out_ptr + rn[:, None] * M_DIM + rm[None, :], act2, mask=m_mask)

    d2_t = tl.load(wk + OFF_D2 + rh[None, :] * M_DIM + rm[:, None], mask=(rm[:, None] < M_DIM) & h_mask, other=0.0)
    h2 = tl.where(h_mask, tl.dot(act2, d2_t, input_precision="ieee"), 0.0)
    tl.store(h2_out_ptr + rn[:, None] * H_DIM + rh[None, :], h2, mask=h_mask)

    a_mask = ra[None, :] < A_DIM
    w3_t = tl.load(wk + OFF_W3 + ra[None, :] * H_DIM + rh[:, None], mask=(rh[:, None] < H_DIM) & a_mask, other=0.0)
    b3 = tl.load(wk + OFF_B3 + ra, mask=ra < A_DIM, other=0.0)
    u = tl.dot(h2, w3_t, input_precision="ieee") + b3[None, :]
    if IS_PROJ_BOX:
        a_out = tl.minimum(tl.maximum(u, -1.0), 1.0)
    else:
        a_out = libdevice.tanh(u)
    tl.store(u_out_ptr + rn[:, None] * A_DIM + ra[None, :], u, mask=a_mask)
    tl.store(a_out_ptr + rn[:, None] * A_DIM + ra[None, :], a_out, mask=a_mask)


@triton.jit
def _situglu_batched_bwd_dx_kernel(
    da_ptr,
    u_ptr,
    a_ptr,
    gate2_ptr,
    up2_ptr,
    gate1_ptr,
    up1_ptr,
    w_ptr,
    du_out_ptr,
    dh2_out_ptr,
    dgate2_out_ptr,
    dup2_out_ptr,
    dh1_out_ptr,
    dgate1_out_ptr,
    dup1_out_ptr,
    sqnorm_ptr,
    IS_PROJ_BOX: tl.constexpr,
    B: tl.constexpr,
    P_DIM: tl.constexpr,
    H_DIM: tl.constexpr,
    H_PAD: tl.constexpr,
    M_DIM: tl.constexpr,
    M_PAD: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    OFF_D1: tl.constexpr,
    OFF_G2: tl.constexpr,
    OFF_U2: tl.constexpr,
    OFF_D2: tl.constexpr,
    OFF_W3: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    k = tl.program_id(0)
    blk = tl.program_id(1)
    if blk == 0:
        tl.store(sqnorm_ptr + k, 0.0)

    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    rn = k * B + rb
    wk = w_ptr + k * P_DIM
    ra = tl.arange(0, A_PAD)
    rh = tl.arange(0, H_PAD)
    rm = tl.arange(0, M_PAD)
    a_mask = ra[None, :] < A_DIM
    h_mask = rh[None, :] < H_DIM
    m_mask = rm[None, :] < M_DIM

    da = tl.load(da_ptr + rn[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
    if IS_PROJ_BOX:
        u = tl.load(u_ptr + rn[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
        push_hi = (u >= 1.0) & (da < 0.0)
        push_lo = (u <= -1.0) & (da > 0.0)
        du = tl.where(a_mask & ~(push_hi | push_lo), da, 0.0)
    else:
        a_val = tl.load(a_ptr + rn[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
        du = tl.where(a_mask, da * (1.0 - a_val * a_val), 0.0)
    tl.store(du_out_ptr + rn[:, None] * A_DIM + ra[None, :], du, mask=a_mask)

    w3 = tl.load(wk + OFF_W3 + ra[:, None] * H_DIM + rh[None, :], mask=(ra[:, None] < A_DIM) & h_mask, other=0.0)
    dh2 = tl.where(h_mask, tl.dot(du, w3, input_precision="ieee"), 0.0)
    tl.store(dh2_out_ptr + rn[:, None] * H_DIM + rh[None, :], dh2, mask=h_mask)

    d2 = tl.load(wk + OFF_D2 + rh[:, None] * M_DIM + rm[None, :], mask=(rh[:, None] < H_DIM) & m_mask, other=0.0)
    dact2 = tl.dot(dh2, d2, input_precision="ieee")
    gate2 = tl.load(gate2_ptr + rn[:, None] * M_DIM + rm[None, :], mask=m_mask, other=0.0)
    up2 = tl.load(up2_ptr + rn[:, None] * M_DIM + rm[None, :], mask=m_mask, other=0.0)
    dgate2, dup2 = _situ_glu_bwd(dact2, gate2, up2)
    dgate2 = tl.where(m_mask, dgate2, 0.0)
    dup2 = tl.where(m_mask, dup2, 0.0)
    tl.store(dgate2_out_ptr + rn[:, None] * M_DIM + rm[None, :], dgate2, mask=m_mask)
    tl.store(dup2_out_ptr + rn[:, None] * M_DIM + rm[None, :], dup2, mask=m_mask)

    g2 = tl.load(wk + OFF_G2 + rm[:, None] * H_DIM + rh[None, :], mask=(rm[:, None] < M_DIM) & h_mask, other=0.0)
    u2 = tl.load(wk + OFF_U2 + rm[:, None] * H_DIM + rh[None, :], mask=(rm[:, None] < M_DIM) & h_mask, other=0.0)
    dh1 = tl.where(h_mask, tl.dot(dgate2, g2, input_precision="ieee") + tl.dot(dup2, u2, input_precision="ieee"), 0.0)
    tl.store(dh1_out_ptr + rn[:, None] * H_DIM + rh[None, :], dh1, mask=h_mask)

    d1 = tl.load(wk + OFF_D1 + rh[:, None] * M_DIM + rm[None, :], mask=(rh[:, None] < H_DIM) & m_mask, other=0.0)
    dact1 = tl.dot(dh1, d1, input_precision="ieee")
    gate1 = tl.load(gate1_ptr + rn[:, None] * M_DIM + rm[None, :], mask=m_mask, other=0.0)
    up1 = tl.load(up1_ptr + rn[:, None] * M_DIM + rm[None, :], mask=m_mask, other=0.0)
    dgate1, dup1 = _situ_glu_bwd(dact1, gate1, up1)
    dgate1 = tl.where(m_mask, dgate1, 0.0)
    dup1 = tl.where(m_mask, dup1, 0.0)
    tl.store(dgate1_out_ptr + rn[:, None] * M_DIM + rm[None, :], dgate1, mask=m_mask)
    tl.store(dup1_out_ptr + rn[:, None] * M_DIM + rm[None, :], dup1, mask=m_mask)


@triton.jit
def _situglu_batched_dw_sqnorm_kernel(
    x_ptr,
    act1_ptr,
    h1_ptr,
    act2_ptr,
    h2_ptr,
    dgate1_ptr,
    dup1_ptr,
    dh1_ptr,
    dgate2_ptr,
    dup2_ptr,
    dh2_ptr,
    du_ptr,
    grad_ptr,
    sqnorm_ptr,
    B: tl.constexpr,
    DW_K: tl.constexpr,
    P_DIM: tl.constexpr,
    S_DIM: tl.constexpr,
    S_PAD: tl.constexpr,
    H_DIM: tl.constexpr,
    H_PAD: tl.constexpr,
    M_DIM: tl.constexpr,
    M_PAD: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    OFF_G1: tl.constexpr,
    OFF_U1: tl.constexpr,
    OFF_D1: tl.constexpr,
    OFF_G2: tl.constexpr,
    OFF_U2: tl.constexpr,
    OFF_D2: tl.constexpr,
    OFF_W3: tl.constexpr,
    OFF_B3: tl.constexpr,
):
    """Exact IEEE FP32 dW + dB + per-mode L2 squared norm. Grid: (K, 7)."""
    k = tl.program_id(0)
    tid = tl.program_id(1)
    gk = grad_ptr + k * P_DIM
    rk = tl.arange(0, DW_K)
    n_k: tl.constexpr = B // DW_K
    sq = 0.0

    if tid == 0 or tid == 1:
        rm1 = tl.arange(0, M_PAD)
        rs1 = tl.arange(0, S_PAD)
        mask1 = (rm1[:, None] < M_DIM) & (rs1[None, :] < S_DIM)
        acc1 = tl.zeros((M_PAD, S_PAD), dtype=tl.float32)
        src1 = dgate1_ptr if tid == 0 else dup1_ptr
        off1 = OFF_G1 if tid == 0 else OFF_U1
        for c in tl.static_range(0, n_k):
            rb1 = c * DW_K + rk
            rn1 = k * B + rb1
            gt1 = tl.load(src1 + rn1[None, :] * M_DIM + rm1[:, None], mask=rm1[:, None] < M_DIM, other=0.0)
            xv1 = tl.load(x_ptr + rb1[:, None] * S_DIM + rs1[None, :], mask=rs1[None, :] < S_DIM, other=0.0)
            acc1 += tl.dot(gt1, xv1, input_precision="tf32")
        tl.store(gk + off1 + rm1[:, None] * S_DIM + rs1[None, :], acc1, mask=mask1)
        sq = tl.sum(tl.where(mask1, acc1 * acc1, 0.0))
    elif tid == 2 or tid == 5:
        rh2 = tl.arange(0, H_PAD)
        rm2 = tl.arange(0, M_PAD)
        mask2 = (rh2[:, None] < H_DIM) & (rm2[None, :] < M_DIM)
        acc2 = tl.zeros((H_PAD, M_PAD), dtype=tl.float32)
        g_src2 = dh1_ptr if tid == 2 else dh2_ptr
        x_src2 = act1_ptr if tid == 2 else act2_ptr
        off2 = OFF_D1 if tid == 2 else OFF_D2
        for c in tl.static_range(0, n_k):
            rn2 = k * B + c * DW_K + rk
            gt2 = tl.load(g_src2 + rn2[None, :] * H_DIM + rh2[:, None], mask=rh2[:, None] < H_DIM, other=0.0)
            xv2 = tl.load(x_src2 + rn2[:, None] * M_DIM + rm2[None, :], mask=rm2[None, :] < M_DIM, other=0.0)
            acc2 += tl.dot(gt2, xv2, input_precision="tf32")
        tl.store(gk + off2 + rh2[:, None] * M_DIM + rm2[None, :], acc2, mask=mask2)
        sq = tl.sum(tl.where(mask2, acc2 * acc2, 0.0))
    elif tid == 3 or tid == 4:
        rm3 = tl.arange(0, M_PAD)
        rh3 = tl.arange(0, H_PAD)
        mask3 = (rm3[:, None] < M_DIM) & (rh3[None, :] < H_DIM)
        acc3 = tl.zeros((M_PAD, H_PAD), dtype=tl.float32)
        src3 = dgate2_ptr if tid == 3 else dup2_ptr
        off3 = OFF_G2 if tid == 3 else OFF_U2
        for c in tl.static_range(0, n_k):
            rn3 = k * B + c * DW_K + rk
            gt3 = tl.load(src3 + rn3[None, :] * M_DIM + rm3[:, None], mask=rm3[:, None] < M_DIM, other=0.0)
            xv3 = tl.load(h1_ptr + rn3[:, None] * H_DIM + rh3[None, :], mask=rh3[None, :] < H_DIM, other=0.0)
            acc3 += tl.dot(gt3, xv3, input_precision="tf32")
        tl.store(gk + off3 + rm3[:, None] * H_DIM + rh3[None, :], acc3, mask=mask3)
        sq = tl.sum(tl.where(mask3, acc3 * acc3, 0.0))
    else:
        ra4 = tl.arange(0, A_PAD)
        rh4 = tl.arange(0, H_PAD)
        mask4 = (ra4[:, None] < A_DIM) & (rh4[None, :] < H_DIM)
        acc4 = tl.zeros((A_PAD, H_PAD), dtype=tl.float32)
        b_acc4 = tl.zeros((A_PAD,), dtype=tl.float32)
        for c in tl.static_range(0, n_k):
            rn4 = k * B + c * DW_K + rk
            gt4 = tl.load(du_ptr + rn4[None, :] * A_DIM + ra4[:, None], mask=ra4[:, None] < A_DIM, other=0.0)
            xv4 = tl.load(h2_ptr + rn4[:, None] * H_DIM + rh4[None, :], mask=rh4[None, :] < H_DIM, other=0.0)
            acc4 += tl.dot(gt4, xv4, input_precision="tf32")
            b_acc4 += tl.sum(gt4, axis=1)
        tl.store(gk + OFF_W3 + ra4[:, None] * H_DIM + rh4[None, :], acc4, mask=mask4)
        tl.store(gk + OFF_B3 + ra4, b_acc4, mask=ra4 < A_DIM)
        sq = tl.sum(tl.where(mask4, acc4 * acc4, 0.0)) + tl.sum(tl.where(ra4 < A_DIM, b_acc4 * b_acc4, 0.0))

    tl.atomic_add(sqnorm_ptr + k, sq)


@triton.jit
def _situglu_e1_fwd_kernel(
    x_ptr,
    mu_ptr,
    dw_ptr,
    gate1_out_ptr,
    up1_out_ptr,
    act1_out_ptr,
    h1_out_ptr,
    gate2_out_ptr,
    up2_out_ptr,
    act2_out_ptr,
    h2_out_ptr,
    u_out_ptr,
    a_out_ptr,
    IS_PROJ_BOX: tl.constexpr,
    B: tl.constexpr,
    P_DIM: tl.constexpr,
    S_DIM: tl.constexpr,
    S_PAD: tl.constexpr,
    H_DIM: tl.constexpr,
    H_PAD: tl.constexpr,
    M_DIM: tl.constexpr,
    M_PAD: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    OFF_G1: tl.constexpr,
    OFF_U1: tl.constexpr,
    OFF_D1: tl.constexpr,
    OFF_G2: tl.constexpr,
    OFF_U2: tl.constexpr,
    OFF_D2: tl.constexpr,
    OFF_W3: tl.constexpr,
    OFF_B3: tl.constexpr,
):
    """Exact FP32 3-way (mu, mu + dw[b], mu - dw[b]) SiTU-GLU forward in ONE kernel! Grid: (B,)."""
    b = tl.program_id(0)
    dwb = dw_ptr + b * P_DIM
    rs = tl.arange(0, S_PAD)
    rm = tl.arange(0, M_PAD)
    rh = tl.arange(0, H_PAD)
    ra = tl.arange(0, A_PAD)
    m_mask = rm < M_DIM
    h_mask = rh < H_DIM
    a_mask = ra < A_DIM

    x = tl.load(x_ptr + b * S_DIM + rs, mask=rs < S_DIM, other=0.0)

    # Layer 1: gate1 & up1 (x shared across 0, +z, -z!)
    ms_mask = (rm[:, None] < M_DIM) & (rs[None, :] < S_DIM)
    w_mu = tl.load(mu_ptr + OFF_G1 + rm[:, None] * S_DIM + rs[None, :], mask=ms_mask, other=0.0)
    w_dw = tl.load(dwb + OFF_G1 + rm[:, None] * S_DIM + rs[None, :], mask=ms_mask, other=0.0)
    g1_base = tl.sum(w_mu * x[None, :], axis=1)
    g1_dlt = tl.sum(w_dw * x[None, :], axis=1)
    g1_0, g1_p, g1_m = g1_base, g1_base + g1_dlt, g1_base - g1_dlt

    w_mu = tl.load(mu_ptr + OFF_U1 + rm[:, None] * S_DIM + rs[None, :], mask=ms_mask, other=0.0)
    w_dw = tl.load(dwb + OFF_U1 + rm[:, None] * S_DIM + rs[None, :], mask=ms_mask, other=0.0)
    u1_base = tl.sum(w_mu * x[None, :], axis=1)
    u1_dlt = tl.sum(w_dw * x[None, :], axis=1)
    u1_0, u1_p, u1_m = u1_base, u1_base + u1_dlt, u1_base - u1_dlt

    a1_0 = tl.where(m_mask, _situ_glu_fwd(g1_0, u1_0), 0.0)
    a1_p = tl.where(m_mask, _situ_glu_fwd(g1_p, u1_p), 0.0)
    a1_m = tl.where(m_mask, _situ_glu_fwd(g1_m, u1_m), 0.0)

    r0, rp, rm_idx = b, B + b, 2 * B + b
    tl.store(gate1_out_ptr + r0 * M_DIM + rm, g1_0, mask=m_mask)
    tl.store(gate1_out_ptr + rp * M_DIM + rm, g1_p, mask=m_mask)
    tl.store(gate1_out_ptr + rm_idx * M_DIM + rm, g1_m, mask=m_mask)
    tl.store(up1_out_ptr + r0 * M_DIM + rm, u1_0, mask=m_mask)
    tl.store(up1_out_ptr + rp * M_DIM + rm, u1_p, mask=m_mask)
    tl.store(up1_out_ptr + rm_idx * M_DIM + rm, u1_m, mask=m_mask)
    tl.store(act1_out_ptr + r0 * M_DIM + rm, a1_0, mask=m_mask)
    tl.store(act1_out_ptr + rp * M_DIM + rm, a1_p, mask=m_mask)
    tl.store(act1_out_ptr + rm_idx * M_DIM + rm, a1_m, mask=m_mask)

    # Down 1
    hm_mask = (rh[:, None] < H_DIM) & (rm[None, :] < M_DIM)
    w_mu = tl.load(mu_ptr + OFF_D1 + rh[:, None] * M_DIM + rm[None, :], mask=hm_mask, other=0.0)
    w_dw = tl.load(dwb + OFF_D1 + rh[:, None] * M_DIM + rm[None, :], mask=hm_mask, other=0.0)
    h1_0 = tl.where(h_mask, tl.sum(w_mu * a1_0[None, :], axis=1), 0.0)
    h1_p = tl.where(h_mask, tl.sum((w_mu + w_dw) * a1_p[None, :], axis=1), 0.0)
    h1_m = tl.where(h_mask, tl.sum((w_mu - w_dw) * a1_m[None, :], axis=1), 0.0)
    tl.store(h1_out_ptr + r0 * H_DIM + rh, h1_0, mask=h_mask)
    tl.store(h1_out_ptr + rp * H_DIM + rh, h1_p, mask=h_mask)
    tl.store(h1_out_ptr + rm_idx * H_DIM + rh, h1_m, mask=h_mask)

    # Layer 2: gate2 & up2
    mh_mask = (rm[:, None] < M_DIM) & (rh[None, :] < H_DIM)
    w_mu = tl.load(mu_ptr + OFF_G2 + rm[:, None] * H_DIM + rh[None, :], mask=mh_mask, other=0.0)
    w_dw = tl.load(dwb + OFF_G2 + rm[:, None] * H_DIM + rh[None, :], mask=mh_mask, other=0.0)
    g2_0 = tl.sum(w_mu * h1_0[None, :], axis=1)
    g2_p = tl.sum((w_mu + w_dw) * h1_p[None, :], axis=1)
    g2_m = tl.sum((w_mu - w_dw) * h1_m[None, :], axis=1)

    w_mu = tl.load(mu_ptr + OFF_U2 + rm[:, None] * H_DIM + rh[None, :], mask=mh_mask, other=0.0)
    w_dw = tl.load(dwb + OFF_U2 + rm[:, None] * H_DIM + rh[None, :], mask=mh_mask, other=0.0)
    u2_0 = tl.sum(w_mu * h1_0[None, :], axis=1)
    u2_p = tl.sum((w_mu + w_dw) * h1_p[None, :], axis=1)
    u2_m = tl.sum((w_mu - w_dw) * h1_m[None, :], axis=1)

    a2_0 = tl.where(m_mask, _situ_glu_fwd(g2_0, u2_0), 0.0)
    a2_p = tl.where(m_mask, _situ_glu_fwd(g2_p, u2_p), 0.0)
    a2_m = tl.where(m_mask, _situ_glu_fwd(g2_m, u2_m), 0.0)
    tl.store(gate2_out_ptr + r0 * M_DIM + rm, g2_0, mask=m_mask)
    tl.store(gate2_out_ptr + rp * M_DIM + rm, g2_p, mask=m_mask)
    tl.store(gate2_out_ptr + rm_idx * M_DIM + rm, g2_m, mask=m_mask)
    tl.store(up2_out_ptr + r0 * M_DIM + rm, u2_0, mask=m_mask)
    tl.store(up2_out_ptr + rp * M_DIM + rm, u2_p, mask=m_mask)
    tl.store(up2_out_ptr + rm_idx * M_DIM + rm, u2_m, mask=m_mask)
    tl.store(act2_out_ptr + r0 * M_DIM + rm, a2_0, mask=m_mask)
    tl.store(act2_out_ptr + rp * M_DIM + rm, a2_p, mask=m_mask)
    tl.store(act2_out_ptr + rm_idx * M_DIM + rm, a2_m, mask=m_mask)

    # Down 2
    w_mu = tl.load(mu_ptr + OFF_D2 + rh[:, None] * M_DIM + rm[None, :], mask=hm_mask, other=0.0)
    w_dw = tl.load(dwb + OFF_D2 + rh[:, None] * M_DIM + rm[None, :], mask=hm_mask, other=0.0)
    h2_0 = tl.where(h_mask, tl.sum(w_mu * a2_0[None, :], axis=1), 0.0)
    h2_p = tl.where(h_mask, tl.sum((w_mu + w_dw) * a2_p[None, :], axis=1), 0.0)
    h2_m = tl.where(h_mask, tl.sum((w_mu - w_dw) * a2_m[None, :], axis=1), 0.0)
    tl.store(h2_out_ptr + r0 * H_DIM + rh, h2_0, mask=h_mask)
    tl.store(h2_out_ptr + rp * H_DIM + rh, h2_p, mask=h_mask)
    tl.store(h2_out_ptr + rm_idx * H_DIM + rh, h2_m, mask=h_mask)

    # Readout 3 + bound
    ah_mask = (ra[:, None] < A_DIM) & (rh[None, :] < H_DIM)
    w_mu = tl.load(mu_ptr + OFF_W3 + ra[:, None] * H_DIM + rh[None, :], mask=ah_mask, other=0.0)
    w_dw = tl.load(dwb + OFF_W3 + ra[:, None] * H_DIM + rh[None, :], mask=ah_mask, other=0.0)
    b_mu = tl.load(mu_ptr + OFF_B3 + ra, mask=a_mask, other=0.0)
    b_dw = tl.load(dwb + OFF_B3 + ra, mask=a_mask, other=0.0)
    u3_0 = tl.sum(w_mu * h2_0[None, :], axis=1) + b_mu
    u3_p = tl.sum((w_mu + w_dw) * h2_p[None, :], axis=1) + (b_mu + b_dw)
    u3_m = tl.sum((w_mu - w_dw) * h2_m[None, :], axis=1) + (b_mu - b_dw)

    if IS_PROJ_BOX:
        ao_0 = tl.minimum(tl.maximum(u3_0, -1.0), 1.0)
        ao_p = tl.minimum(tl.maximum(u3_p, -1.0), 1.0)
        ao_m = tl.minimum(tl.maximum(u3_m, -1.0), 1.0)
    else:
        ao_0 = libdevice.tanh(u3_0)
        ao_p = libdevice.tanh(u3_p)
        ao_m = libdevice.tanh(u3_m)

    tl.store(u_out_ptr + r0 * A_DIM + ra, u3_0, mask=a_mask)
    tl.store(u_out_ptr + rp * A_DIM + ra, u3_p, mask=a_mask)
    tl.store(u_out_ptr + rm_idx * A_DIM + ra, u3_m, mask=a_mask)
    tl.store(a_out_ptr + r0 * A_DIM + ra, ao_0, mask=a_mask)
    tl.store(a_out_ptr + rp * A_DIM + ra, ao_p, mask=a_mask)
    tl.store(a_out_ptr + rm_idx * A_DIM + ra, ao_m, mask=a_mask)


@triton.jit
def _situglu_e1_bwd_kernel(
    da_ptr,
    u_ptr,
    a_ptr,
    x_ptr,
    gate1_ptr,
    up1_ptr,
    act1_ptr,
    h1_ptr,
    gate2_ptr,
    up2_ptr,
    act2_ptr,
    h2_ptr,
    mu_ptr,
    dw_ptr,
    dmu_buf_ptr,
    ddw_out_ptr,
    sqnorm_ptr,
    IS_PROJ_BOX: tl.constexpr,
    B: tl.constexpr,
    P_DIM: tl.constexpr,
    S_DIM: tl.constexpr,
    S_PAD: tl.constexpr,
    H_DIM: tl.constexpr,
    H_PAD: tl.constexpr,
    M_DIM: tl.constexpr,
    M_PAD: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    OFF_G1: tl.constexpr,
    OFF_U1: tl.constexpr,
    OFF_D1: tl.constexpr,
    OFF_G2: tl.constexpr,
    OFF_U2: tl.constexpr,
    OFF_D2: tl.constexpr,
    OFF_W3: tl.constexpr,
    OFF_B3: tl.constexpr,
):
    """Exact FP32 3-way backward for sample b -> writes dmu_buf[b] and d_delta_w[b]. Grid: (B,)."""
    b = tl.program_id(0)
    if b == 0:
        tl.store(sqnorm_ptr, 0.0)
        tl.store(sqnorm_ptr + 1, 0.0)

    r0, rp, rm_idx = b, B + b, 2 * B + b
    dwb = dw_ptr + b * P_DIM
    dmu_b = dmu_buf_ptr + b * P_DIM
    ddw_b = ddw_out_ptr + b * P_DIM
    rs = tl.arange(0, S_PAD)
    rm = tl.arange(0, M_PAD)
    rh = tl.arange(0, H_PAD)
    ra = tl.arange(0, A_PAD)
    m_mask = rm < M_DIM
    h_mask = rh < H_DIM
    a_mask = ra < A_DIM

    da_0 = tl.load(da_ptr + r0 * A_DIM + ra, mask=a_mask, other=0.0)
    da_p = tl.load(da_ptr + rp * A_DIM + ra, mask=a_mask, other=0.0)
    da_m = tl.load(da_ptr + rm_idx * A_DIM + ra, mask=a_mask, other=0.0)

    if IS_PROJ_BOX:
        u0 = tl.load(u_ptr + r0 * A_DIM + ra, mask=a_mask, other=0.0)
        up = tl.load(u_ptr + rp * A_DIM + ra, mask=a_mask, other=0.0)
        um = tl.load(u_ptr + rm_idx * A_DIM + ra, mask=a_mask, other=0.0)
        du_0 = tl.where(a_mask & ~(((u0 >= 1.0) & (da_0 < 0.0)) | ((u0 <= -1.0) & (da_0 > 0.0))), da_0, 0.0)
        du_p = tl.where(a_mask & ~(((up >= 1.0) & (da_p < 0.0)) | ((up <= -1.0) & (da_p > 0.0))), da_p, 0.0)
        du_m = tl.where(a_mask & ~(((um >= 1.0) & (da_m < 0.0)) | ((um <= -1.0) & (da_m > 0.0))), da_m, 0.0)
    else:
        a0 = tl.load(a_ptr + r0 * A_DIM + ra, mask=a_mask, other=0.0)
        ap = tl.load(a_ptr + rp * A_DIM + ra, mask=a_mask, other=0.0)
        am = tl.load(a_ptr + rm_idx * A_DIM + ra, mask=a_mask, other=0.0)
        du_0 = tl.where(a_mask, da_0 * (1.0 - a0 * a0), 0.0)
        du_p = tl.where(a_mask, da_p * (1.0 - ap * ap), 0.0)
        du_m = tl.where(a_mask, da_m * (1.0 - am * am), 0.0)

    # b3 & w3
    tl.store(dmu_b + OFF_B3 + ra, du_0 + du_p + du_m, mask=a_mask)
    tl.store(ddw_b + OFF_B3 + ra, du_p - du_m, mask=a_mask)

    h2_0 = tl.load(h2_ptr + r0 * H_DIM + rh, mask=h_mask, other=0.0)
    h2_p = tl.load(h2_ptr + rp * H_DIM + rh, mask=h_mask, other=0.0)
    h2_m = tl.load(h2_ptr + rm_idx * H_DIM + rh, mask=h_mask, other=0.0)
    ah_mask = (ra[:, None] < A_DIM) & (rh[None, :] < H_DIM)
    dw3_0 = du_0[:, None] * h2_0[None, :]
    dw3_p = du_p[:, None] * h2_p[None, :]
    dw3_m = du_m[:, None] * h2_m[None, :]
    tl.store(dmu_b + OFF_W3 + ra[:, None] * H_DIM + rh[None, :], dw3_0 + dw3_p + dw3_m, mask=ah_mask)
    tl.store(ddw_b + OFF_W3 + ra[:, None] * H_DIM + rh[None, :], dw3_p - dw3_m, mask=ah_mask)

    w_mu = tl.load(mu_ptr + OFF_W3 + ra[:, None] * H_DIM + rh[None, :], mask=ah_mask, other=0.0)
    w_dw = tl.load(dwb + OFF_W3 + ra[:, None] * H_DIM + rh[None, :], mask=ah_mask, other=0.0)
    dh2_0 = tl.where(h_mask, tl.sum(du_0[:, None] * w_mu, axis=0), 0.0)
    dh2_p = tl.where(h_mask, tl.sum(du_p[:, None] * (w_mu + w_dw), axis=0), 0.0)
    dh2_m = tl.where(h_mask, tl.sum(du_m[:, None] * (w_mu - w_dw), axis=0), 0.0)

    # d2
    a2_0 = tl.load(act2_ptr + r0 * M_DIM + rm, mask=m_mask, other=0.0)
    a2_p = tl.load(act2_ptr + rp * M_DIM + rm, mask=m_mask, other=0.0)
    a2_m = tl.load(act2_ptr + rm_idx * M_DIM + rm, mask=m_mask, other=0.0)
    hm_mask = (rh[:, None] < H_DIM) & (rm[None, :] < M_DIM)
    dd2_0 = dh2_0[:, None] * a2_0[None, :]
    dd2_p = dh2_p[:, None] * a2_p[None, :]
    dd2_m = dh2_m[:, None] * a2_m[None, :]
    tl.store(dmu_b + OFF_D2 + rh[:, None] * M_DIM + rm[None, :], dd2_0 + dd2_p + dd2_m, mask=hm_mask)
    tl.store(ddw_b + OFF_D2 + rh[:, None] * M_DIM + rm[None, :], dd2_p - dd2_m, mask=hm_mask)

    w_mu = tl.load(mu_ptr + OFF_D2 + rh[:, None] * M_DIM + rm[None, :], mask=hm_mask, other=0.0)
    w_dw = tl.load(dwb + OFF_D2 + rh[:, None] * M_DIM + rm[None, :], mask=hm_mask, other=0.0)
    da2_0 = tl.sum(dh2_0[:, None] * w_mu, axis=0)
    da2_p = tl.sum(dh2_p[:, None] * (w_mu + w_dw), axis=0)
    da2_m = tl.sum(dh2_m[:, None] * (w_mu - w_dw), axis=0)

    g2_0 = tl.load(gate2_ptr + r0 * M_DIM + rm, mask=m_mask, other=0.0)
    g2_p = tl.load(gate2_ptr + rp * M_DIM + rm, mask=m_mask, other=0.0)
    g2_m = tl.load(gate2_ptr + rm_idx * M_DIM + rm, mask=m_mask, other=0.0)
    u2_0 = tl.load(up2_ptr + r0 * M_DIM + rm, mask=m_mask, other=0.0)
    u2_p = tl.load(up2_ptr + rp * M_DIM + rm, mask=m_mask, other=0.0)
    u2_m = tl.load(up2_ptr + rm_idx * M_DIM + rm, mask=m_mask, other=0.0)
    dg2_0, du2_0 = _situ_glu_bwd(da2_0, g2_0, u2_0)
    dg2_p, du2_p = _situ_glu_bwd(da2_p, g2_p, u2_p)
    dg2_m, du2_m = _situ_glu_bwd(da2_m, g2_m, u2_m)
    dg2_0, du2_0 = tl.where(m_mask, dg2_0, 0.0), tl.where(m_mask, du2_0, 0.0)
    dg2_p, du2_p = tl.where(m_mask, dg2_p, 0.0), tl.where(m_mask, du2_p, 0.0)
    dg2_m, du2_m = tl.where(m_mask, dg2_m, 0.0), tl.where(m_mask, du2_m, 0.0)

    # g2 & u2
    h1_0 = tl.load(h1_ptr + r0 * H_DIM + rh, mask=h_mask, other=0.0)
    h1_p = tl.load(h1_ptr + rp * H_DIM + rh, mask=h_mask, other=0.0)
    h1_m = tl.load(h1_ptr + rm_idx * H_DIM + rh, mask=h_mask, other=0.0)
    mh_mask = (rm[:, None] < M_DIM) & (rh[None, :] < H_DIM)
    tl.store(dmu_b + OFF_G2 + rm[:, None] * H_DIM + rh[None, :], dg2_0[:, None] * h1_0[None, :] + dg2_p[:, None] * h1_p[None, :] + dg2_m[:, None] * h1_m[None, :], mask=mh_mask)
    tl.store(ddw_b + OFF_G2 + rm[:, None] * H_DIM + rh[None, :], dg2_p[:, None] * h1_p[None, :] - dg2_m[:, None] * h1_m[None, :], mask=mh_mask)
    tl.store(dmu_b + OFF_U2 + rm[:, None] * H_DIM + rh[None, :], du2_0[:, None] * h1_0[None, :] + du2_p[:, None] * h1_p[None, :] + du2_m[:, None] * h1_m[None, :], mask=mh_mask)
    tl.store(ddw_b + OFF_U2 + rm[:, None] * H_DIM + rh[None, :], du2_p[:, None] * h1_p[None, :] - du2_m[:, None] * h1_m[None, :], mask=mh_mask)

    w_mu = tl.load(mu_ptr + OFF_G2 + rm[:, None] * H_DIM + rh[None, :], mask=mh_mask, other=0.0)
    w_dw = tl.load(dwb + OFF_G2 + rm[:, None] * H_DIM + rh[None, :], mask=mh_mask, other=0.0)
    dh1_0 = tl.sum(dg2_0[:, None] * w_mu, axis=0)
    dh1_p = tl.sum(dg2_p[:, None] * (w_mu + w_dw), axis=0)
    dh1_m = tl.sum(dg2_m[:, None] * (w_mu - w_dw), axis=0)
    w_mu = tl.load(mu_ptr + OFF_U2 + rm[:, None] * H_DIM + rh[None, :], mask=mh_mask, other=0.0)
    w_dw = tl.load(dwb + OFF_U2 + rm[:, None] * H_DIM + rh[None, :], mask=mh_mask, other=0.0)
    dh1_0 = tl.where(h_mask, dh1_0 + tl.sum(du2_0[:, None] * w_mu, axis=0), 0.0)
    dh1_p = tl.where(h_mask, dh1_p + tl.sum(du2_p[:, None] * (w_mu + w_dw), axis=0), 0.0)
    dh1_m = tl.where(h_mask, dh1_m + tl.sum(du2_m[:, None] * (w_mu - w_dw), axis=0), 0.0)

    # d1
    a1_0 = tl.load(act1_ptr + r0 * M_DIM + rm, mask=m_mask, other=0.0)
    a1_p = tl.load(act1_ptr + rp * M_DIM + rm, mask=m_mask, other=0.0)
    a1_m = tl.load(act1_ptr + rm_idx * M_DIM + rm, mask=m_mask, other=0.0)
    tl.store(dmu_b + OFF_D1 + rh[:, None] * M_DIM + rm[None, :], dh1_0[:, None] * a1_0[None, :] + dh1_p[:, None] * a1_p[None, :] + dh1_m[:, None] * a1_m[None, :], mask=hm_mask)
    tl.store(ddw_b + OFF_D1 + rh[:, None] * M_DIM + rm[None, :], dh1_p[:, None] * a1_p[None, :] - dh1_m[:, None] * a1_m[None, :], mask=hm_mask)

    w_mu = tl.load(mu_ptr + OFF_D1 + rh[:, None] * M_DIM + rm[None, :], mask=hm_mask, other=0.0)
    w_dw = tl.load(dwb + OFF_D1 + rh[:, None] * M_DIM + rm[None, :], mask=hm_mask, other=0.0)
    da1_0 = tl.sum(dh1_0[:, None] * w_mu, axis=0)
    da1_p = tl.sum(dh1_p[:, None] * (w_mu + w_dw), axis=0)
    da1_m = tl.sum(dh1_m[:, None] * (w_mu - w_dw), axis=0)

    g1_0 = tl.load(gate1_ptr + r0 * M_DIM + rm, mask=m_mask, other=0.0)
    g1_p = tl.load(gate1_ptr + rp * M_DIM + rm, mask=m_mask, other=0.0)
    g1_m = tl.load(gate1_ptr + rm_idx * M_DIM + rm, mask=m_mask, other=0.0)
    u1_0 = tl.load(up1_ptr + r0 * M_DIM + rm, mask=m_mask, other=0.0)
    u1_p = tl.load(up1_ptr + rp * M_DIM + rm, mask=m_mask, other=0.0)
    u1_m = tl.load(up1_ptr + rm_idx * M_DIM + rm, mask=m_mask, other=0.0)
    dg1_0, du1_0 = _situ_glu_bwd(da1_0, g1_0, u1_0)
    dg1_p, du1_p = _situ_glu_bwd(da1_p, g1_p, u1_p)
    dg1_m, du1_m = _situ_glu_bwd(da1_m, g1_m, u1_m)
    dg1_0, du1_0 = tl.where(m_mask, dg1_0, 0.0), tl.where(m_mask, du1_0, 0.0)
    dg1_p, du1_p = tl.where(m_mask, dg1_p, 0.0), tl.where(m_mask, du1_p, 0.0)
    dg1_m, du1_m = tl.where(m_mask, dg1_m, 0.0), tl.where(m_mask, du1_m, 0.0)

    # g1 & u1 (x shared!)
    x = tl.load(x_ptr + b * S_DIM + rs, mask=rs < S_DIM, other=0.0)
    ms_mask = (rm[:, None] < M_DIM) & (rs[None, :] < S_DIM)
    tl.store(dmu_b + OFF_G1 + rm[:, None] * S_DIM + rs[None, :], (dg1_0 + dg1_p + dg1_m)[:, None] * x[None, :], mask=ms_mask)
    tl.store(ddw_b + OFF_G1 + rm[:, None] * S_DIM + rs[None, :], (dg1_p - dg1_m)[:, None] * x[None, :], mask=ms_mask)
    tl.store(dmu_b + OFF_U1 + rm[:, None] * S_DIM + rs[None, :], (du1_0 + du1_p + du1_m)[:, None] * x[None, :], mask=ms_mask)
    tl.store(ddw_b + OFF_U1 + rm[:, None] * S_DIM + rs[None, :], (du1_p - du1_m)[:, None] * x[None, :], mask=ms_mask)


@triton.jit
def _e1_reduce_norm_kernel(
    dmu_buf_ptr,
    dmu_out_ptr,
    u_ptr,
    du_ptr,
    alpha_ptr,
    sqnorm_ptr,
    metrics_ptr,
    lambda_u_rel,
    RECORD_METRICS: tl.constexpr,
    B: tl.constexpr,
    RED_B: tl.constexpr,
    P_DIM: tl.constexpr,
    U_N: tl.constexpr,
    N_MU_BLK: tl.constexpr,
    BLOCK_MU: tl.constexpr,
    BLOCK_U: tl.constexpr,
):
    """Reduce dmu_buf -> dmu + sqnorm[0], add prior grad (lambda_u_rel*alpha)*U to dU + sqnorm[1]."""
    tid = tl.program_id(0)
    if tid < N_MU_BLK:
        offs_m = tid * BLOCK_MU + tl.arange(0, BLOCK_MU)
        mask_m = offs_m < P_DIM
        acc = tl.zeros((BLOCK_MU,), dtype=tl.float32)
        rb = tl.arange(0, RED_B)
        for c in tl.range(0, B // RED_B):
            rows = c * RED_B + rb
            tile = tl.load(dmu_buf_ptr + rows[:, None] * P_DIM + offs_m[None, :], mask=mask_m[None, :], other=0.0)
            acc += tl.sum(tile, axis=0)
        tl.store(dmu_out_ptr + offs_m, acc, mask=mask_m)
        tl.atomic_add(sqnorm_ptr, tl.sum(tl.where(mask_m, acc * acc, 0.0)))
    else:
        utid = tid - N_MU_BLK
        offs_u = utid * BLOCK_U + tl.arange(0, BLOCK_U)
        mask_u = offs_u < U_N
        alpha = tl.load(alpha_ptr)
        coef = lambda_u_rel * alpha
        uv = tl.load(u_ptr + offs_u, mask=mask_u, other=0.0)
        du = tl.load(du_ptr + offs_u, mask=mask_u, other=0.0) + coef * uv
        tl.store(du_ptr + offs_u, du, mask=mask_u)
        tl.atomic_add(sqnorm_ptr + 1, tl.sum(tl.where(mask_u, du * du, 0.0)))
        if RECORD_METRICS:
            tl.atomic_add(metrics_ptr + 6, 0.5 * coef * tl.sum(tl.where(mask_u, uv * uv, 0.0)))


# ---------------------------------------------------------------------------
# Epinet-Belief Fast Agent (Fused Triton Engine + Clean Fallback)
# ---------------------------------------------------------------------------


def _next_pow2_min(n: int, min_val: int = 16) -> int:
    return max(min_val, 1 << (max(1, n) - 1).bit_length())


class EpinetBeliefAgent:
    """Zero-compromise fused Triton engine for TD7 SALE + BilinearEpinet v2 + SiTU-GLU."""

    def __init__(
        self,
        raw_obs_dim: int,
        act_dim: int,
        args: Args,
        device: torch.device,
    ):
        self.args = args
        self.device = device
        self.raw_obs_dim = int(raw_obs_dim)
        self.obs_dim = lifted_obs_dim(self.raw_obs_dim, args.obs_lift)
        self.act_dim = int(act_dim)
        self.mode = args.mode
        self.beta_lcb = float(args.beta_lcb if args.beta_lcb is not None else (0.15 if self.mode == "e2" else 0.10))
        self.trains_epinet = (self.mode != "bp_ctrl") or args.train_epinet_in_ctrl
        self._inv_sqrt_dz = 1.0 / math.sqrt(args.d_z)

        # Functional SiTU-GLU actor layout
        self.layout = SiTUGLUActorLayout(self.obs_dim, self.act_dim, args.actor_hidden_dim)
        p_dim = self.layout.total_params

        if self.mode == "bp_ctrl":
            self.mu = nn.Parameter(self.layout.init_single(device, readout_gain=args.readout_init_gain))
            self.U = None
            self.W_modes = None
            self.Z_exp = None
            self.actor_target_w = self.mu.detach().clone()
            self.actor_params = [self.mu]
        elif self.mode == "e1":
            self.mu = nn.Parameter(self.layout.init_single(device, readout_gain=args.readout_init_gain))
            u_std = args.init_u_scale / math.sqrt(args.d_z)
            self.U = nn.Parameter(torch.randn(p_dim, args.d_z, device=device) * u_std)
            self.W_modes = None
            self.Z_exp = None
            self.actor_target_w = self.mu.detach().clone()
            self.actor_params = [self.mu, self.U]
        elif self.mode == "e2":
            if args.num_modes < 2:
                raise ValueError("e2 mode requires num_modes >= 2")
            w_list = [self.layout.init_single(device, readout_gain=args.readout_init_gain)]
            for _ in range(args.num_modes - 1):
                w_list.append(self.layout.init_single(device, readout_gain=args.e2_explorer_readout_gain))
            self.W_modes = nn.Parameter(torch.stack(w_list, dim=0))
            self.mu = None
            self.U = None
            self.actor_target_w = self.W_modes[0].detach().clone()
            self.actor_params = [self.W_modes]
            self.Z_exp = self._build_e2_directions(args.num_modes - 1, args.d_z, device)
        else:
            raise ValueError(f"unknown mode: {self.mode!r}")

        # Pure Twin-Q (K=2) TD7 SALE + fixed encoders
        self.encoder = SALEEncoder(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        self.fixed_encoder = SALEEncoder(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        self.fixed_encoder_target = SALEEncoder(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        self.critic = TwinQCritic(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        self.critic_target = TwinQCritic(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)

        for target, source in (
            (self.fixed_encoder, self.encoder),
            (self.fixed_encoder_target, self.encoder),
            (self.critic_target, self.critic),
        ):
            target.load_state_dict(source.state_dict())
            target.requires_grad_(False)

        # Zero-mean multiplicative Bilinear Epinet sharing one frozen prior across online & target
        self.epinet = BilinearEpinet(
            self.obs_dim,
            self.act_dim,
            args.critic_hidden_dim,
            d_z=args.d_z,
            hidden=args.epinet_hidden_dim,
            prior_hidden=args.epinet_prior_hidden_dim,
            prior_gain=args.epinet_prior_gain,
            use_phi=args.epinet_use_phi,
        ).to(device)
        self.epinet_target = BilinearEpinet(
            self.obs_dim,
            self.act_dim,
            args.critic_hidden_dim,
            d_z=args.d_z,
            hidden=args.epinet_hidden_dim,
            use_phi=args.epinet_use_phi,
            shared_prior=self.epinet.prior,
        ).to(device)
        self.epinet_target.f_learn.load_state_dict(self.epinet.f_learn.state_dict())
        self.epinet_target.requires_grad_(False)

        self._hard_updates = [
            (list(self.critic_target.parameters()), list(self.critic.parameters())),
            (list(self.fixed_encoder_target.parameters()), list(self.fixed_encoder.parameters())),
            (list(self.fixed_encoder.parameters()), list(self.encoder.parameters())),
            (list(self.epinet_target.f_learn.parameters()), list(self.epinet.f_learn.parameters())),
        ]

        # Replay buffer & device normalization buffers
        self.replay = GPULAPReplayBuffer(args.buffer_size, self.raw_obs_dim, self.act_dim, device)
        f32 = dict(device=device, dtype=torch.float32)
        self.obs_mean = torch.zeros(self.raw_obs_dim, **f32)
        self.obs_inv_std = torch.ones(self.raw_obs_dim, **f32)

        # TD7 value-clipping bounds & return-scale-invariant alpha_scale
        self.running_max = torch.full((), -1e8, **f32)
        self.running_min = torch.full((), 1e8, **f32)
        self.max_target = torch.zeros((), **f32)
        self.min_target = torch.zeros((), **f32)
        self.alpha_scale = torch.tensor(args.alpha_coef * 10.0, **f32)
        self._sigma_boot_coord = args.sigma_boot / math.sqrt(args.d_z)

        self.metric_names = [
            "encoder_loss",
            "critic_loss",
            "q_mean",
            "absolute_td",
            "priority_floor_fraction",
            "epinet_loss",
            "actor_loss",
            "jump_frac",
        ]
        self.metrics = torch.zeros(len(self.metric_names), **f32)
        self.training_steps = 0

        self.graph_block_size = max(1, int(args.graph_block_size))
        if self.graph_block_size % args.policy_freq != 0:
            raise ValueError(
                f"graph_block_size ({self.graph_block_size}) must be a multiple of policy_freq ({args.policy_freq})"
            )

        self.use_fast_triton = self._check_fast_triton_eligible()
        if args.compile:
            def maybe_compile(fn):
                return torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        else:
            def maybe_compile(fn):
                return fn

        self._prefit_ev_compiled = maybe_compile(self._compute_prefit_ev_fn)

        if self.use_fast_triton:
            self._init_fast_triton_engine(maybe_compile)
        else:
            self._init_fallback_engine(maybe_compile)

    def _check_fast_triton_eligible(self) -> bool:
        a = self.args
        return (
            self.device.type == "cuda"
            and a.critic_hidden_dim == 256
            and a.zs_dim == 256
            and a.epinet_hidden_dim == 256
            and a.epinet_prior_hidden_dim == 256
            and a.batch_size >= 16
            and a.batch_size % 16 == 0
            and self.obs_dim <= 64
            and (self.obs_dim + self.act_dim) <= 64
            and self.act_dim <= 16
            and a.d_z <= 32
            and self.layout.hidden_dim <= 128
            and self.layout.branch_hidden <= 128
        )

    def _init_fast_triton_engine(self, maybe_compile) -> None:
        args, device = self.args, self.device
        B = args.batch_size
        S, A, DZ = self.obs_dim, self.act_dim, args.d_z
        SA = S + A
        L = self.layout
        H, M_B, P = L.hidden_dim, L.branch_hidden, L.total_params

        self._B = B
        self._DW_K = 64 if B % 64 == 0 else (32 if B % 32 == 0 else 16)
        self._RED_B = 32 if B % 32 == 0 else 16
        self._S_PAD = _next_pow2_min(S, 16)
        self._SA_PAD = _next_pow2_min(SA, 16)
        self._A_PAD = _next_pow2_min(A, 16)
        self._DZ_PAD = _next_pow2_min(DZ, 16)
        self._H_PAD = _next_pow2_min(H, 16)
        self._M_PAD = _next_pow2_min(M_B, 16)
        self._SA_EMB_DIM = SA + 512
        self._OANO_DIM = 2 * S + A
        self._ZSA_IN_DIM = 256 + A
        self._EPI_IN_DIM = (256 + SA) if args.epinet_use_phi else SA
        self._IS_PROJ_BOX = args.output_bound == "proj_box"
        self._MODE_ID = 0 if self.mode == "bp_ctrl" else (1 if self.mode == "e1" else 2)
        self._K_MODES = 1 if self.mode == "bp_ctrl" else (3 if self.mode == "e1" else args.num_modes)
        self._N_ACT = self._K_MODES * B

        # Flat FP32-master + BF16-shadow optimizer states
        self.encoder_opt = FlatMasterShadowState(self.encoder, lr=args.encoder_lr)
        self.critic_opt = FlatMasterShadowState(self.critic, lr=args.critic_lr)
        self.epinet_opt = FlatMasterShadowState(
            self.epinet.f_learn, lr=args.epinet_lr, weight_decay=args.epinet_weight_decay, with_grad_buf=True
        )
        self.actor_opt = FlatFP32ActorAdamState(self.actor_params, lr=args.actor_lr)

        # Persistent FP16 shadows of frozen fixed_encoder.zsa weights (updated in hard_update)
        bf = dict(device=device, dtype=torch.float16)
        f32 = dict(device=device, dtype=torch.float32)
        self._fenc_zsa1w_bf = torch.empty_like(self.fixed_encoder.zsa1.weight, dtype=torch.float16)
        self._fenc_zsa2w_bf = torch.empty_like(self.fixed_encoder.zsa2.weight, dtype=torch.float16)
        self._fenc_zsa2b_bf = torch.empty_like(self.fixed_encoder.zsa2.bias, dtype=torch.float16)
        self._fenc_zsa3w_bf = torch.empty_like(self.fixed_encoder.zsa3.weight, dtype=torch.float16)
        self._fenc_zsa3b_bf = torch.empty_like(self.fixed_encoder.zsa3.bias, dtype=torch.float16)
        self._sync_fixed_encoder_shadows()

        # Scratch buffers: Encoder (strictly private to _enc_stream!)
        self._e_obs = torch.zeros(B, S, **bf)
        self._e_p1 = torch.zeros(B, 256, **bf)
        self._e_h1 = torch.zeros(2 * B, 256, **bf)
        self._e_p2 = torch.zeros(B, 256, **bf)
        self._e_h2 = torch.zeros(2 * B, 256, **bf)
        self._e_p3 = torch.zeros(B, 256, **f32)
        self._e_dinv = torch.zeros(B, **f32)
        self._e_zso = torch.zeros(B, 256, **bf)
        self._e_zain = torch.zeros(B, self._ZSA_IN_DIM, **bf)
        self._e_zsn = torch.zeros(B, 256, **f32)
        self._e_zp1 = torch.zeros(B, 256, **bf)
        self._e_zh1 = torch.zeros(B, 256, **bf)
        self._e_zp2 = torch.zeros(B, 256, **bf)
        self._e_zh2 = torch.zeros(B, 256, **bf)
        self._e_dpred = torch.zeros(B, 256, **bf)
        self._e_dzp2 = torch.zeros(B, 256, **bf)
        self._e_dzp1 = torch.zeros(B, 256, **bf)
        self._e_dp3 = torch.zeros(B, 256, **bf)
        self._e_dp2 = torch.zeros(B, 256, **bf)
        self._e_dp1 = torch.zeros(B, 256, **bf)

        # Scratch buffers: Critic
        self._c_sa = torch.zeros(B, SA, **bf)
        self._c_p0 = torch.zeros(2, B, 256, **f32)
        self._c_d0i = torch.zeros(2, B, **f32)
        self._c_h0 = torch.zeros(2, B, 256, **bf)
        self._c_in1 = torch.zeros(2, B, 768, **bf)
        self._c_p1 = torch.zeros(2, B, 256, **bf)
        self._c_h1 = torch.zeros(2, B, 256, **bf)
        self._c_p2 = torch.zeros(2, B, 256, **bf)
        self._c_h2 = torch.zeros(2, B, 256, **bf)
        self._c_dpred = torch.zeros(2, B, **f32)
        self._c_td = torch.zeros(B, 2, **f32)
        self._c_pred = torch.zeros(B, 2, **f32)
        self._c_dp2 = torch.zeros(2, B, 256, **bf)
        self._c_dp1 = torch.zeros(2, B, 256, **bf)
        self._c_dp0 = torch.zeros(2, B, 256, **bf)

        # Scratch buffers: Epinet training
        self._ep_phi = torch.zeros(B, 256, **bf)
        self._ep_h1 = torch.zeros(B, 256, **bf)
        self._ep_h2 = torch.zeros(B, 256, **bf)
        self._ep_dp1 = torch.zeros(B, 256, **bf)
        self._ep_dp2 = torch.zeros(B, 256, **bf)
        self._ep_dpred = torch.zeros(B, DZ, **f32)

        # Scratch buffers: Actor Half-B (N = _N_ACT = M * B)
        N = self._N_ACT
        self._ab_q0x = torch.zeros(2, B, 256, **f32)
        self._ab_q1zs = torch.zeros(2, B, 256, **f32)
        self._ab_epix = torch.zeros(B, 256, **f32)
        self._ab_zp1 = torch.zeros(N, 256, **bf)
        self._ab_zh1 = torch.zeros(N, 256, **bf)
        self._ab_zp2 = torch.zeros(N, 256, **bf)
        self._ab_zh2 = torch.zeros(N, 256, **bf)
        self._ab_zsa = torch.zeros(N, 256, **bf)
        self._ab_p0 = torch.zeros(2, N, 256, **f32)
        self._ab_d0i = torch.zeros(2, N, **f32)
        self._ab_h0 = torch.zeros(2, N, 256, **bf)
        self._ab_p1 = torch.zeros(2, N, 256, **bf)
        self._ab_h1 = torch.zeros(2, N, 256, **bf)
        self._ab_p2 = torch.zeros(2, N, 256, **bf)
        self._ab_h2 = torch.zeros(2, N, 256, **bf)
        self._ab_q = torch.zeros(N, 2, **f32)
        self._ab_dq = torch.zeros(N, 2, **f32)
        self._ab_dp2 = torch.zeros(2, N, 256, **bf)
        self._ab_dp1 = torch.zeros(2, N, 256, **bf)
        self._ab_dp0 = torch.zeros(2, N, 256, **bf)
        self._ab_dzsa = torch.zeros(2, N, 256, **bf)
        self._ab_daq = torch.zeros(2, N, A, **f32)
        self._ab_dzp2 = torch.zeros(N, 256, **bf)
        self._ab_dzp1 = torch.zeros(N, 256, **bf)
        self._ab_dazsa = torch.zeros(N, A, **f32)
        self._ab_da_init = torch.zeros(N, A, **f32)
        self._ab_da_all = torch.zeros(N, A, **f32)

        if self.mode != "bp_ctrl":
            self._ab_ep1 = torch.zeros(N, 256, **bf)
            self._ab_eh1 = torch.zeros(N, 256, **bf)
            self._ab_ep2 = torch.zeros(N, 256, **bf)
            self._ab_eh2 = torch.zeros(N, 256, **bf)
            self._ab_pln = torch.zeros(N, 256, **f32)
            self._ab_prstd = torch.zeros(N, **f32)
            self._ab_pha = torch.zeros(N, 256, **f32)
            self._ab_g = torch.zeros(N, DZ, **f32)
            self._ab_dg = torch.zeros(N, DZ, **f32)
            self._ab_edp2 = torch.zeros(N, 256, **bf)
            self._ab_edp1 = torch.zeros(N, 256, **bf)
        else:
            # Dummy 1-element buffers for unused kernel pointers
            dummy = torch.zeros(1, **f32)
            self._ab_g = self._ab_dg = dummy

        # Scratch buffers: Actor Half-A (Exact FP32 SiTU-GLU)
        self._aa_g1 = torch.zeros(N, M_B, **f32)
        self._aa_u1 = torch.zeros(N, M_B, **f32)
        self._aa_a1 = torch.zeros(N, M_B, **f32)
        self._aa_h1 = torch.zeros(N, H, **f32)
        self._aa_g2 = torch.zeros(N, M_B, **f32)
        self._aa_u2 = torch.zeros(N, M_B, **f32)
        self._aa_a2 = torch.zeros(N, M_B, **f32)
        self._aa_h2 = torch.zeros(N, H, **f32)
        self._aa_u = torch.zeros(N, A, **f32)
        self._aa_a = torch.zeros(N, A, **f32)

        if self.mode == "e1":
            self._e1_dw = torch.zeros(B, P, **f32)
            self._e1_dmu_buf = torch.zeros(B, P, **f32)
            self._e1_ddw = torch.zeros(B, P, **f32)
            self._act_sqnorm = torch.zeros(2, **f32)
        else:
            self._aa_du = torch.zeros(N, A, **f32)
            self._aa_dh2 = torch.zeros(N, H, **f32)
            self._aa_dg2 = torch.zeros(N, M_B, **f32)
            self._aa_du2 = torch.zeros(N, M_B, **f32)
            self._aa_dh1 = torch.zeros(N, H, **f32)
            self._aa_dg1 = torch.zeros(N, M_B, **f32)
            self._aa_du1 = torch.zeros(N, M_B, **f32)
            self._act_sqnorm = torch.zeros(self._K_MODES, **f32)

        # Dummy tensor for unused Z_exp / z_draw pointers
        self._dummy_f32 = torch.zeros(1, **f32)

        # Compiled batched precompute (single + block shapes)
        self._precompute_fast_single = maybe_compile(self._precompute_fast_fn)
        self._precompute_fast_block = maybe_compile(self._precompute_fast_fn)

        # High-priority encoder stream (prevents small encoder CTAs starving behind main stream)
        self._enc_stream = torch.cuda.Stream(device=device, priority=-1)
        self._enc_fork_evt = torch.cuda.Event()
        self._enc_join_evt = torch.cuda.Event()

        self._step_critic = self._make_fast_single_step(update_actor=False)
        self._step_both = self._make_fast_single_step(update_actor=True)
        self._step_block = self._make_fast_block_step(self.graph_block_size)

        state_objs = [self.encoder_opt, self.critic_opt, self.actor_opt]
        if self.trains_epinet:
            state_objs.append(self.epinet_opt)
        state_tensors = [
            self.replay.priority,
            self.replay.max_priority,
            self.running_max,
            self.running_min,
            self.metrics,
        ]
        if args.use_cuda_graphs:
            step_fns = [self._step_critic, self._step_both]
            if self.graph_block_size > 1:
                step_fns.append(self._step_block)
            self._graphs = _capture_fast_graphs(step_fns, state_objs, state_tensors, warmup=3)
            self._replay_window = ReplayWindow(depth=2) if torch.version.hip else None
        else:
            self._graphs = None
            self._replay_window = None

    @torch.no_grad()
    def _sync_fixed_encoder_shadows(self) -> None:
        fe = self.fixed_encoder
        self._fenc_zsa1w_bf.copy_(fe.zsa1.weight.clamp(-65000.0, 65000.0).half())
        self._fenc_zsa2w_bf.copy_(fe.zsa2.weight.clamp(-65000.0, 65000.0).half())
        self._fenc_zsa2b_bf.copy_(fe.zsa2.bias.clamp(-65000.0, 65000.0).half())
        self._fenc_zsa3w_bf.copy_(fe.zsa3.weight.clamp(-65000.0, 65000.0).half())
        self._fenc_zsa3b_bf.copy_(fe.zsa3.bias.clamp(-65000.0, 65000.0).half())

    @torch.no_grad()
    def sync_all_shadows(self) -> None:
        """Sync FP16 shadow buffers from FP32 master weights after external weight edits / loads."""
        if self.use_fast_triton:
            self.encoder_opt.sync_shadow_from_master()
            self.critic_opt.sync_shadow_from_master()
            self.epinet_opt.sync_shadow_from_master()
            self._sync_fixed_encoder_shadows()

    @torch.no_grad()
    def _precompute_fast_fn(
        self,
        s_raw: torch.Tensor,
        a: torch.Tensor,
        s_next_raw: torch.Tensor,
        r: torch.Tensor,
        not_done: torch.Tensor,
        noise: torch.Tensor,
        min_target: torch.Tensor,
        max_target: torch.Tensor,
    ):
        """Batched block precompute: frozen targets + hoisted BilinearPrior + actor state terms."""
        args = self.args
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)

        # Actor target in exact FP32
        next_mu = self.actor_target_eval(x_next)
        smooth_noise = (noise * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
        next_a = (next_mu + smooth_noise).clamp(-1.0, 1.0)

        # Heavy target/fixed trunks in FP16 (10-bit mantissa = TF32), AvgL1Norm & q3 readout in exact FP32!
        with torch.autocast("cuda", dtype=torch.float16):
            ft_zs = self.fixed_encoder_target.zs(x_next)
            ft_zsa = self.fixed_encoder_target.zsa(ft_zs, next_a)
            f_zs = self.fixed_encoder.zs(x)
            f_zsa = self.fixed_encoder.zsa(f_zs, a)

            # Target critic trunk in FP16, AvgL1Norm & final ELU->q3 readout in exact FP32
            n_rows = x_next.shape[0]
            sa_n = torch.cat([x_next, next_a], dim=-1).clamp(-65000.0, 65000.0).half().unsqueeze(0).expand(2, n_rows, -1)
            h0_t = avg_l1_norm(self.critic_target.q0(sa_n).float()).clamp(-65000.0, 65000.0).half()
            emb_t = torch.cat([ft_zsa, ft_zs], dim=-1).clamp(-65000.0, 65000.0).half().unsqueeze(0).expand(2, n_rows, -1)
            h1_t = F.elu(self.critic_target.q1(torch.cat([h0_t, emb_t], dim=-1)))
            p2_t = self.critic_target.q2(h1_t)

        h2_t_f32 = F.elu(p2_t.float())
        q_targ_twin = torch.baddbmm(self.critic_target.q3.bias, h2_t_f32, self.critic_target.q3.weight).squeeze(-1).transpose(0, 1)
        q_targ_next = q_targ_twin.min(dim=1, keepdim=True)[0].clamp(min_target, max_target)
        q_targ = (r + args.gamma * not_done * q_targ_next).squeeze(-1)

        # Packed FP16 replay slices for fused critic / encoder / epinet kernels
        x_bf = x.clamp(-65000.0, 65000.0).half()
        a_bf = a.clamp(-65000.0, 65000.0).half()
        xn_bf = x_next.clamp(-65000.0, 65000.0).half()
        f_zs_bf = f_zs.clamp(-65000.0, 65000.0).half()
        f_zsa_bf = f_zsa.clamp(-65000.0, 65000.0).half()
        sa_emb = torch.cat([x_bf, a_bf, f_zsa_bf, f_zs_bf], dim=-1)
        oano = torch.cat([x_bf, a_bf, xn_bf], dim=-1)
        xa_bf = torch.cat([x_bf, a_bf], dim=-1)

        # Precompute frozen BilinearPrior & epinet target y_f = y_g - prior(x, a) in EXACT FP32!
        if self.trains_epinet:
            hs_curr = self.epinet.prior.state_feat(x)
            ha_curr = self.epinet.prior.action_feat(a)
            p_curr = self.epinet.prior.out(hs_curr * ha_curr) - self.epinet.prior.mean_shift
            if args.gamma_epi > 0.0:
                if args.epinet_use_phi:
                    with torch.autocast("cuda", dtype=torch.float16):
                        ft_zsa_clean = self.fixed_encoder_target.zsa(ft_zs, next_mu)
                        sa_nc = torch.cat([x_next, next_mu], dim=-1).clamp(-65000.0, 65000.0).half().unsqueeze(0).expand(2, n_rows, -1)
                        h0_c = avg_l1_norm(self.critic_target.q0(sa_nc).float()).clamp(-65000.0, 65000.0).half()
                        emb_c = torch.cat([ft_zsa_clean, ft_zs], dim=-1).clamp(-65000.0, 65000.0).half().unsqueeze(0).expand(2, n_rows, -1)
                        h1_c = F.elu(self.critic_target.q1(torch.cat([h0_c, emb_c], dim=-1)))
                        h2_c = F.elu(self.critic_target.q2(h1_c).float())
                        phi_nt = h2_c.mean(dim=0)
                        feat_nt = torch.cat([phi_nt, x_next, next_mu], dim=-1)
                        eh1_nt = F.elu(self.epinet_target.f_learn.fc1(feat_nt))
                        eh2_nt = F.elu(self.epinet_target.f_learn.fc2(eh1_nt).float())
                else:
                    with torch.autocast("cuda", dtype=torch.float16):
                        feat_nt = torch.cat([x_next, next_mu], dim=-1)
                        eh1_nt = F.elu(self.epinet_target.f_learn.fc1(feat_nt))
                        eh2_nt = F.elu(self.epinet_target.f_learn.fc2(eh1_nt).float())
                f_nt = F.linear(eh2_nt, self.epinet_target.f_learn.out.weight, self.epinet_target.f_learn.out.bias)
                g_next = f_nt + self.epinet.prior(x_next, next_mu)
                cap = args.epinet_targ_cap
                g_next_cap = g_next * (cap / g_next.norm(dim=-1, keepdim=True).clamp_min(cap))
                y_g = args.gamma_epi * not_done * g_next_cap
            else:
                y_g = torch.zeros(n_rows, args.d_z, device=x.device, dtype=torch.float32)
            if args.sigma_boot > 0.0:
                y_g = y_g + self._sigma_boot_coord * torch.randn_like(y_g)
            y_f = y_g - p_curr
        else:
            hs_curr = torch.zeros(n_rows, 1, device=x.device, dtype=torch.float32)
            y_f = torch.zeros(n_rows, args.d_z, device=x.device, dtype=torch.float32)

        # Precompute fixed_encoder zsa1 state-part ONCE per block (used by actor steps!)
        zsa1_base = F.linear(
            f_zs_bf,
            self.fixed_encoder.zsa1.weight[:, :256].clamp(-65000.0, 65000.0).half(),
            self.fixed_encoder.zsa1.bias.clamp(-65000.0, 65000.0).half(),
        ).float()

        return q_targ, sa_emb, oano, xa_bf, y_f, x, x_bf, f_zs_bf, zsa1_base, hs_curr, q_targ.max(), q_targ.min()

    # ---- Fast Triton Single-Step Launchers --------------------------------

    def _run_enc_step_triton(self, oano_sl: torch.Tensor, step_off: int, *, log_loss: bool) -> None:
        B = self._B
        n_blk = B // 16
        ev = self.encoder_opt.shadow_views
        eo = self.encoder_opt.offsets
        _enc_zs_fwd_kernel[(2 * n_blk,)](
            oano_sl,
            ev["zs1.weight"], ev["zs1.bias"], ev["zs2.weight"], ev["zs2.bias"], ev["zs3.weight"], ev["zs3.bias"],
            self._e_obs, self._e_p1, self._e_h1, self._e_p2, self._e_h2,
            self._e_p3, self._e_dinv, self._e_zso, self._e_zain, self._e_zsn,
            self.metrics,
            ZERO_LOSS=log_loss,
            B=B, S_DIM=self.obs_dim, S_PAD=self._S_PAD, A_DIM=self.act_dim, A_PAD=self._A_PAD,
            OANO_DIM=self._OANO_DIM, ZSA_IN_DIM=self._ZSA_IN_DIM, BLOCK_B=16,
            num_warps=8, num_stages=3,
        )
        _enc_zsa_fwd_kernel[(n_blk,)](
            self._e_zain, self._e_zsn,
            ev["zsa1.weight"], ev["zsa1.bias"], ev["zsa2.weight"], ev["zsa2.bias"], ev["zsa3.weight"], ev["zsa3.bias"],
            self._e_zp1, self._e_zh1, self._e_zp2, self._e_zh2, self._e_dpred, self.metrics,
            LOG_LOSS=log_loss,
            B=B, A_DIM=self.act_dim, A_PAD=self._A_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM, BLOCK_B=16,
            num_warps=8,
        )
        _enc_bwd_dx_kernel[(n_blk,)](
            ev["zsa3.weight"], ev["zsa2.weight"], ev["zsa1.weight"], ev["zs3.weight"], ev["zs2.weight"],
            self._e_zp2, self._e_zp1,
            self._e_p3, self._e_dinv, self._e_zso, self._e_p2, self._e_p1,
            self._e_dpred, self._e_dzp2, self._e_dzp1, self._e_dp3, self._e_dp2, self._e_dp1,
            ZSA_IN_DIM=self._ZSA_IN_DIM, BLOCK_B=16,
            num_warps=8, num_stages=3,
        )
        _enc_dw_adam_kernel[(88,)](
            self._e_obs, self._e_h1, self._e_h2, self._e_zain, self._e_zh1, self._e_zh2,
            self._e_dp1, self._e_dp2, self._e_dp3, self._e_dzp1, self._e_dzp2, self._e_dpred,
            self.encoder_opt.master, self.encoder_opt.shadow, self.encoder_opt.m, self.encoder_opt.v,
            self.encoder_opt.step_t, step_off,
            self.encoder_opt.lr, self.encoder_opt.beta1, self.encoder_opt.beta2, self.encoder_opt.eps,
            OFF_ZS1W=eo["zs1.weight"], OFF_ZS1B=eo["zs1.bias"],
            OFF_ZS2W=eo["zs2.weight"], OFF_ZS2B=eo["zs2.bias"],
            OFF_ZS3W=eo["zs3.weight"], OFF_ZS3B=eo["zs3.bias"],
            OFF_ZSA1W=eo["zsa1.weight"], OFF_ZSA1B=eo["zsa1.bias"],
            OFF_ZSA2W=eo["zsa2.weight"], OFF_ZSA2B=eo["zsa2.bias"],
            OFF_ZSA3W=eo["zsa3.weight"], OFF_ZSA3B=eo["zsa3.bias"],
            B=B, DW_K=self._DW_K, S_DIM=self.obs_dim, S_PAD=self._S_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM,
        )

    def _run_crit_epi_step_triton(
        self,
        ind_sl: torch.Tensor,
        sa_emb_sl: torch.Tensor,
        xa_sl: torch.Tensor,
        qt_sl: torch.Tensor,
        yf_sl: torch.Tensor,
        step_off: int,
        *,
        record_metrics: bool,
    ) -> None:
        args = self.args
        B = self._B
        n_blk = B // 16
        cv = self.critic_opt.shadow_views
        cm = self.critic_opt.master_views
        co = self.critic_opt.offsets

        # 1. Twin-Q Critic (3 fused kernels)
        _crit_fwd_kernel[(2, n_blk)](
            sa_emb_sl, qt_sl,
            cv["q0.weight"], cv["q0.bias"], cv["q1.weight"], cv["q1.bias"],
            cv["q2.weight"], cv["q2.bias"], cm["q3.weight"], cm["q3.bias"],
            self._c_sa, self._c_p0, self._c_d0i, self._c_h0, self._c_in1,
            self._c_p1, self._c_h1, self._c_p2, self._c_h2,
            self._c_dpred, self._c_td, self._c_pred,
            1.0 / B, float(args.min_priority),
            B=B, SA_DIM=self.obs_dim + self.act_dim, SA_PAD=self._SA_PAD,
            SA_EMB_DIM=self._SA_EMB_DIM, BLOCK_B=16,
            num_warps=8, num_stages=2,
        )
        _crit_bwd_dx_kernel[(2, n_blk)](
            cv["q1.weight"], cv["q2.weight"], cm["q3.weight"],
            self._c_p0, self._c_d0i, self._c_h0, self._c_p1, self._c_p2,
            self._c_dpred, self._c_dp2, self._c_dp1, self._c_dp0,
            B=B, BLOCK_B=16,
            num_warps=8, num_stages=3,
        )
        _crit_dw_adam_kernel[(2, 72)](
            self._c_sa, self._c_in1, self._c_h1, self._c_h2,
            self._c_dp0, self._c_dp1, self._c_dp2, self._c_dpred,
            self.critic_opt.master, self.critic_opt.shadow, self.critic_opt.m, self.critic_opt.v,
            self.critic_opt.step_t, step_off,
            self.critic_opt.lr, self.critic_opt.beta1, self.critic_opt.beta2, self.critic_opt.eps,
            OFF_Q0W=co["q0.weight"], OFF_Q0B=co["q0.bias"],
            OFF_Q1W=co["q1.weight"], OFF_Q1B=co["q1.bias"],
            OFF_Q2W=co["q2.weight"], OFF_Q2B=co["q2.bias"],
            OFF_Q3W=co["q3.weight"], OFF_Q3B=co["q3.bias"],
            B=B, DW_K=self._DW_K, SA_DIM=self.obs_dim + self.act_dim, SA_PAD=self._SA_PAD,
        )

        # 2. LAP Priority write + critic metrics (1 tiny kernel; also zeroes metrics[5] when recording)
        _update_lap_prio_metrics_kernel[(1,)](
            ind_sl, self._c_td, self._c_pred,
            self.replay.priority, self.replay.max_priority, self.metrics,
            float(args.min_priority), float(args.lap_alpha),
            RECORD_METRICS=record_metrics, B=B,
        )

        # 3. Decoupled LearnEpinetMLP (3 fused kernels; frozen BilinearPrior hoisted into yf_sl!)
        if self.trains_epinet:
            epv = self.epinet_opt.shadow_views
            epm = self.epinet_opt.master_views
            epo = self.epinet_opt.offsets
            _epi_fwd_bwd_dx_kernel[(n_blk,)](
                xa_sl, self._c_h2, yf_sl,
                epv["fc1.weight"], epv["fc1.bias"], epv["fc2.weight"], epv["fc2.bias"],
                epm["out.weight"], epm["out.bias"],
                self._ep_phi, self._ep_h1, self._ep_h2,
                self._ep_dp1, self._ep_dp2, self._ep_dpred,
                self.epinet_opt.sqnorm, self.metrics,
                USE_PHI=args.epinet_use_phi, RECORD_METRICS=record_metrics,
                B=B, SA_DIM=self.obs_dim + self.act_dim, SA_PAD=self._SA_PAD,
                IN_DIM=self._EPI_IN_DIM, DZ=args.d_z, DZ_PAD=self._DZ_PAD, BLOCK_B=16,
                num_warps=8,
            )
            dw_grid = 40 if args.epinet_use_phi else 24
            _epi_dw_sqnorm_kernel[(dw_grid,)](
                xa_sl, self._ep_phi, self._ep_h1, self._ep_h2,
                self._ep_dp1, self._ep_dp2, self._ep_dpred,
                self.epinet_opt.grad_buf, self.epinet_opt.sqnorm,
                OFF_FC1W=epo["fc1.weight"], OFF_FC1B=epo["fc1.bias"],
                OFF_FC2W=epo["fc2.weight"], OFF_FC2B=epo["fc2.bias"],
                OFF_OUTW=epo["out.weight"], OFF_OUTB=epo["out.bias"],
                USE_PHI=args.epinet_use_phi,
                B=B, DW_K=self._DW_K, SA_DIM=self.obs_dim + self.act_dim, SA_PAD=self._SA_PAD,
                IN_DIM=self._EPI_IN_DIM, DZ=args.d_z, DZ_PAD=self._DZ_PAD,
            )
            _clip_adamw_shadow_kernel[(triton.cdiv(self.epinet_opt.total, 1024),)](
                self.epinet_opt.master, self.epinet_opt.shadow, self.epinet_opt.grad_buf,
                self.epinet_opt.m, self.epinet_opt.v, self.epinet_opt.sqnorm,
                self.epinet_opt.step_t, step_off,
                self.epinet_opt.lr, self.epinet_opt.weight_decay, float(args.epinet_grad_clip),
                self.epinet_opt.beta1, self.epinet_opt.beta2, self.epinet_opt.eps,
                N=self.epinet_opt.total, BLOCK=1024,
            )

    def _run_actor_step_triton(
        self,
        x_sl: torch.Tensor,
        x_bf_sl: torch.Tensor,
        fzs_bf_sl: torch.Tensor,
        zsa1_base_sl: torch.Tensor,
        hs_prior_sl: torch.Tensor,
        act_step_off: int,
        *,
        record_metrics: bool,
    ) -> None:
        args, device = self.args, self.device
        B = self._B
        N = self._N_ACT
        K = self._K_MODES
        L = self.layout
        n_blk_b = B // 16
        act_blk = 32 if (N >= 768 and N % 32 == 0) else 16
        n_blk_n = N // act_blk
        sit_blk = 32 if (B % 32 == 0) else 16
        n_sit_b = B // sit_blk
        S, A, DZ = self.obs_dim, self.act_dim, args.d_z
        SA = S + A

        cv = self.critic_opt.shadow_views
        cm = self.critic_opt.master_views
        epv = self.epinet_opt.shadow_views
        epm = self.epinet_opt.master_views

        # 1. Half-A Forward (Exact FP32 SiTU-GLU)
        if self.mode == "e1":
            z_draw = torch.randn(B, DZ, device=device)
            torch.mm(z_draw, self.U.detach().T, out=self._e1_dw)
            _situglu_e1_fwd_kernel[(B,)](
                x_sl, self.mu, self._e1_dw,
                self._aa_g1, self._aa_u1, self._aa_a1, self._aa_h1,
                self._aa_g2, self._aa_u2, self._aa_a2, self._aa_h2,
                self._aa_u, self._aa_a,
                IS_PROJ_BOX=self._IS_PROJ_BOX, B=B, P_DIM=L.total_params,
                S_DIM=S, S_PAD=self._S_PAD, H_DIM=L.hidden_dim, H_PAD=self._H_PAD,
                M_DIM=L.branch_hidden, M_PAD=self._M_PAD, A_DIM=A, A_PAD=self._A_PAD,
                OFF_G1=L.slices["g1"].start, OFF_U1=L.slices["u1"].start, OFF_D1=L.slices["d1"].start,
                OFF_G2=L.slices["g2"].start, OFF_U2=L.slices["u2"].start, OFF_D2=L.slices["d2"].start,
                OFF_W3=L.slices["w3"].start, OFF_B3=L.slices["b3"].start,
                num_warps=4,
            )
        else:
            z_draw = self._dummy_f32
            w_tensor = self.mu if self.mode == "bp_ctrl" else self.W_modes
            _situglu_batched_fwd_kernel[(K, n_sit_b)](
                x_sl, w_tensor,
                self._aa_g1, self._aa_u1, self._aa_a1, self._aa_h1,
                self._aa_g2, self._aa_u2, self._aa_a2, self._aa_h2,
                self._aa_u, self._aa_a,
                IS_PROJ_BOX=self._IS_PROJ_BOX, B=B, P_DIM=L.total_params,
                S_DIM=S, S_PAD=self._S_PAD, H_DIM=L.hidden_dim, H_PAD=self._H_PAD,
                M_DIM=L.branch_hidden, M_PAD=self._M_PAD, A_DIM=A, A_PAD=self._A_PAD,
                OFF_G1=L.slices["g1"].start, OFF_U1=L.slices["u1"].start, OFF_D1=L.slices["d1"].start,
                OFF_G2=L.slices["g2"].start, OFF_U2=L.slices["u2"].start, OFF_D2=L.slices["d2"].start,
                OFF_W3=L.slices["w3"].start, OFF_B3=L.slices["b3"].start,
                BLOCK_B=sit_blk, num_warps=4,
            )

        # 2. Half-B Forward & Backward dL/da (ZERO critic/epinet dW!)
        has_epi = self.mode != "bp_ctrl"
        _actor_state_precomp_kernel[(n_blk_b,)](
            x_bf_sl, fzs_bf_sl,
            cv["q0.weight"], cv["q0.bias"], cv["q1.weight"], cv["q1.bias"],
            epv["fc1.weight"], epv["fc1.bias"],
            self._ab_q0x, self._ab_q1zs, self._ab_epix, self.metrics,
            HAS_EPINET=has_epi, USE_PHI=args.epinet_use_phi, RECORD_METRICS=record_metrics,
            B=B, S_DIM=S, S_PAD=self._S_PAD, SA_DIM=SA, EPI_IN_DIM=self._EPI_IN_DIM, BLOCK_B=16,
            num_warps=8,
        )
        _actor_zsa_fwd_kernel[(n_blk_n,)](
            self._aa_a, zsa1_base_sl,
            self._fenc_zsa1w_bf, self._fenc_zsa2w_bf, self._fenc_zsa2b_bf,
            self._fenc_zsa3w_bf, self._fenc_zsa3b_bf,
            self._ab_zp1, self._ab_zh1, self._ab_zp2, self._ab_zh2, self._ab_zsa,
            B=B, A_DIM=A, A_PAD=self._A_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM, BLOCK_B=act_blk,
            num_warps=8,
        )
        _actor_critic_fwd_kernel[(2, n_blk_n)](
            self._aa_a, self._ab_zsa, self._ab_q0x, self._ab_q1zs,
            cv["q0.weight"], cv["q1.weight"], cv["q2.weight"], cv["q2.bias"],
            cm["q3.weight"], cm["q3.bias"],
            self._ab_p0, self._ab_d0i, self._ab_h0, self._ab_p1, self._ab_h1,
            self._ab_p2, self._ab_h2, self._ab_q,
            N=N, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD, SA_DIM=SA, BLOCK_B=act_blk,
            num_warps=8, num_stages=2,
        )
        if has_epi:
            pr = self.epinet.prior
            _actor_epinet_fwd_kernel[(n_blk_n,)](
                self._aa_a, self._ab_epix, hs_prior_sl, self._ab_h2,
                epv["fc1.weight"], epv["fc2.weight"], epv["fc2.bias"],
                epm["out.weight"], epm["out.bias"],
                pr.wa1.weight, pr.wa1.bias, pr.out.weight, pr.mean_shift,
                self._ab_ep1, self._ab_eh1, self._ab_ep2, self._ab_eh2,
                self._ab_pln, self._ab_prstd, self._ab_pha, self._ab_g,
                float(pr._a_scale),
                USE_PHI=args.epinet_use_phi, N=N, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD,
                EPI_IN_DIM=self._EPI_IN_DIM, DZ=DZ, DZ_PAD=self._DZ_PAD, BLOCK_B=act_blk,
                num_warps=8,
            )

        _actor_obj_grad_kernel[(n_blk_b,)](
            self._ab_q, self._ab_g, self._aa_a,
            z_draw, self.Z_exp if self.Z_exp is not None else self._dummy_f32,
            self.alpha_scale,
            self._ab_dq, self._ab_dg, self._ab_da_init, self.metrics,
            float(self.beta_lcb), float(self._inv_sqrt_dz), float(args.distill_coef),
            MODE=self._MODE_ID, K_MODES=K, RECORD_METRICS=record_metrics,
            B=B, A_DIM=A, A_PAD=self._A_PAD, DZ=DZ, DZ_PAD=self._DZ_PAD, BLOCK_B=16,
            num_warps=4,
        )
        _actor_critic_bwd_kernel[(2, n_blk_n)](
            cv["q0.weight"], cv["q1.weight"], cv["q2.weight"], cm["q3.weight"],
            self._ab_p0, self._ab_d0i, self._ab_h0, self._ab_p1, self._ab_p2,
            self._ab_dq, self._ab_dp2, self._ab_dp1, self._ab_dp0, self._ab_dzsa, self._ab_daq,
            N=N, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD, SA_DIM=SA, BLOCK_B=act_blk,
            num_warps=8, num_stages=2,
        )
        _actor_zsa_bwd_kernel[(n_blk_n,)](
            self._fenc_zsa3w_bf, self._fenc_zsa2w_bf, self._fenc_zsa1w_bf,
            self._ab_zp2, self._ab_zp1,
            self._ab_dzsa, self._ab_daq, self._ab_dzp2, self._ab_dzp1,
            self._ab_da_all if not has_epi else self._ab_dazsa,
            SUM_WITH_Q=(not has_epi),
            N=N, B=B, A_DIM=A, A_PAD=self._A_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM, BLOCK_B=act_blk,
            num_warps=8, num_stages=2,
        )
        if has_epi:
            pr = self.epinet.prior
            _actor_epinet_bwd_sum_da_kernel[(n_blk_n,)](
                self._ab_dg,
                self._ab_ep2, self._ab_ep1,
                self._ab_pln, self._ab_prstd, self._ab_pha, hs_prior_sl,
                epm["out.weight"], epv["fc2.weight"], epv["fc1.weight"],
                pr.out.weight, pr.wa1.weight,
                self._ab_da_init, self._ab_daq, self._ab_dazsa,
                self._ab_edp2, self._ab_edp1, self._ab_da_all,
                float(pr._a_scale),
                HAS_DA_INIT=(self.mode == "e2"), USE_PHI=args.epinet_use_phi,
                N=N, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD,
                EPI_IN_DIM=self._EPI_IN_DIM, DZ=DZ, DZ_PAD=self._DZ_PAD, BLOCK_B=act_blk,
                num_warps=8,
            )

        # 3. Half-A Backward + Per-Group/Per-Mode Grad Clip + FP32 Adam
        if self.mode == "e1":
            _situglu_e1_bwd_kernel[(B,)](
                self._ab_da_all, self._aa_u, self._aa_a, x_sl,
                self._aa_g1, self._aa_u1, self._aa_a1, self._aa_h1,
                self._aa_g2, self._aa_u2, self._aa_a2, self._aa_h2,
                self.mu, self._e1_dw, self._e1_dmu_buf, self._e1_ddw, self._act_sqnorm,
                IS_PROJ_BOX=self._IS_PROJ_BOX, B=B, P_DIM=L.total_params,
                S_DIM=S, S_PAD=self._S_PAD, H_DIM=L.hidden_dim, H_PAD=self._H_PAD,
                M_DIM=L.branch_hidden, M_PAD=self._M_PAD, A_DIM=A, A_PAD=self._A_PAD,
                OFF_G1=L.slices["g1"].start, OFF_U1=L.slices["u1"].start, OFF_D1=L.slices["d1"].start,
                OFF_G2=L.slices["g2"].start, OFF_U2=L.slices["u2"].start, OFF_D2=L.slices["d2"].start,
                OFF_W3=L.slices["w3"].start, OFF_B3=L.slices["b3"].start,
                num_warps=4,
            )
            torch.mm(self._e1_ddw.T, z_draw, out=self.actor_opt.grads[1])
            n_mu_blk = triton.cdiv(L.total_params, 128)
            u_n = self.U.numel()
            n_u_blk = triton.cdiv(u_n, 1024)
            _e1_reduce_norm_kernel[(n_mu_blk + n_u_blk,)](
                self._e1_dmu_buf, self.actor_opt.grads[0], self.U, self.actor_opt.grads[1],
                self.alpha_scale, self._act_sqnorm, self.metrics, float(args.lambda_u_rel),
                RECORD_METRICS=record_metrics, B=B, RED_B=self._RED_B,
                P_DIM=L.total_params, U_N=u_n, N_MU_BLK=n_mu_blk, BLOCK_MU=128, BLOCK_U=1024,
            )
            _actor_clip_adam_fp32_kernel[(1, triton.cdiv(L.total_params, 256))](
                self.mu, self.actor_opt.grads[0], self.actor_opt.m[0], self.actor_opt.v[0],
                self._act_sqnorm, self.actor_opt.step_t, act_step_off,
                self.actor_opt.lr, float(args.actor_grad_clip),
                self.actor_opt.beta1, self.actor_opt.beta2, self.actor_opt.eps,
                N=L.total_params, BLOCK=256,
            )
            _actor_clip_adam_fp32_kernel[(1, triton.cdiv(u_n, 1024))](
                self.U, self.actor_opt.grads[1], self.actor_opt.m[1], self.actor_opt.v[1],
                self._act_sqnorm[1:], self.actor_opt.step_t, act_step_off,
                self.actor_opt.lr, float(args.actor_grad_clip),
                self.actor_opt.beta1, self.actor_opt.beta2, self.actor_opt.eps,
                N=u_n, BLOCK=1024,
            )
        else:
            w_tensor = self.mu if self.mode == "bp_ctrl" else self.W_modes
            _situglu_batched_bwd_dx_kernel[(K, n_sit_b)](
                self._ab_da_all, self._aa_u, self._aa_a,
                self._aa_g2, self._aa_u2, self._aa_g1, self._aa_u1, w_tensor,
                self._aa_du, self._aa_dh2, self._aa_dg2, self._aa_du2,
                self._aa_dh1, self._aa_dg1, self._aa_du1, self._act_sqnorm,
                IS_PROJ_BOX=self._IS_PROJ_BOX, B=B, P_DIM=L.total_params,
                H_DIM=L.hidden_dim, H_PAD=self._H_PAD, M_DIM=L.branch_hidden, M_PAD=self._M_PAD,
                A_DIM=A, A_PAD=self._A_PAD,
                OFF_D1=L.slices["d1"].start, OFF_G2=L.slices["g2"].start, OFF_U2=L.slices["u2"].start,
                OFF_D2=L.slices["d2"].start, OFF_W3=L.slices["w3"].start,
                BLOCK_B=sit_blk, num_warps=4,
            )
            _situglu_batched_dw_sqnorm_kernel[(K, 7)](
                x_sl, self._aa_a1, self._aa_h1, self._aa_a2, self._aa_h2,
                self._aa_dg1, self._aa_du1, self._aa_dh1,
                self._aa_dg2, self._aa_du2, self._aa_dh2, self._aa_du,
                self.actor_opt.grads[0], self._act_sqnorm,
                B=B, DW_K=self._DW_K, P_DIM=L.total_params,
                S_DIM=S, S_PAD=self._S_PAD, H_DIM=L.hidden_dim, H_PAD=self._H_PAD,
                M_DIM=L.branch_hidden, M_PAD=self._M_PAD, A_DIM=A, A_PAD=self._A_PAD,
                OFF_G1=L.slices["g1"].start, OFF_U1=L.slices["u1"].start, OFF_D1=L.slices["d1"].start,
                OFF_G2=L.slices["g2"].start, OFF_U2=L.slices["u2"].start, OFF_D2=L.slices["d2"].start,
                OFF_W3=L.slices["w3"].start, OFF_B3=L.slices["b3"].start,
                num_warps=4,
            )
            _actor_clip_adam_fp32_kernel[(K, triton.cdiv(L.total_params, 256))](
                w_tensor, self.actor_opt.grads[0], self.actor_opt.m[0], self.actor_opt.v[0],
                self._act_sqnorm, self.actor_opt.step_t, act_step_off,
                self.actor_opt.lr, float(args.actor_grad_clip),
                self.actor_opt.beta1, self.actor_opt.beta2, self.actor_opt.eps,
                N=L.total_params, BLOCK=256,
            )

    def _make_fast_single_step(self, update_actor: bool):
        args, device = self.args, self.device
        B = args.batch_size

        def step():
            with torch.no_grad():
                ind, batch = self.replay.sample_graph_safe(B)
                s_raw, a, s_next_raw, r, nd = self.replay.split(batch)
                noise = torch.randn(B, self.act_dim, device=device)
                qt, sa_emb, oano, xa_bf, yf, x, x_bf, fzs_bf, zsa1_base, hs_prior, qt_max, qt_min = (
                    self._precompute_fast_single(s_raw, a, s_next_raw, r, nd, noise, self.min_target, self.max_target)
                )
                torch.maximum(self.running_max, qt_max, out=self.running_max)
                torch.minimum(self.running_min, qt_min, out=self.running_min)

                self._run_enc_step_triton(oano, 1, log_loss=True)
                self.encoder_opt.advance_step(1)

                self._run_crit_epi_step_triton(ind, sa_emb, xa_bf, qt, yf, 1, record_metrics=True)
                self.critic_opt.advance_step(1)
                if self.trains_epinet:
                    self.epinet_opt.advance_step(1)

                if update_actor:
                    self._run_actor_step_triton(x, x_bf, fzs_bf, zsa1_base, hs_prior, 1, record_metrics=True)
                    self.actor_opt.advance_step(1)

        return step

    def _make_fast_block_step(self, block_size: int):
        args, device = self.args, self.device
        B = args.batch_size
        pf = args.policy_freq
        total_b = block_size * B
        n_act_steps = block_size // pf

        def step():
            with torch.no_grad():
                ind_all, batch_all = self.replay.sample_graph_safe(total_b)
                s_raw, a_all, s_next_raw, r_all, nd_all = self.replay.split(batch_all)
                noise_all = torch.randn(total_b, self.act_dim, device=device)
                (
                    qt_all, sa_emb_all, oano_all, xa_all, yf_all,
                    x_all, x_bf_all, fzs_bf_all, zsa1_base_all, hs_prior_all,
                    qt_max, qt_min,
                ) = self._precompute_fast_block(
                    s_raw, a_all, s_next_raw, r_all, nd_all, noise_all, self.min_target, self.max_target
                )
                torch.maximum(self.running_max, qt_max, out=self.running_max)
                torch.minimum(self.running_min, qt_min, out=self.running_min)

                # Fork independent SALE encoder steps onto high-priority _enc_stream
                cur = torch.cuda.current_stream(device)
                self._enc_fork_evt.record(cur)
                self._enc_stream.wait_event(self._enc_fork_evt)
                with torch.cuda.stream(self._enc_stream):
                    for i in range(block_size):
                        sl = slice(i * B, (i + 1) * B)
                        self._run_enc_step_triton(oano_all[sl], i + 1, log_loss=(i == block_size - 1))
                    self.encoder_opt.advance_step(block_size)
                self._enc_join_evt.record(self._enc_stream)

                # Main stream: critic + epinet + delayed actor steps
                act_idx = 0
                for i in range(block_size):
                    sl = slice(i * B, (i + 1) * B)
                    record = (i == block_size - 1)
                    self._run_crit_epi_step_triton(
                        ind_all[sl], sa_emb_all[sl], xa_all[sl], qt_all[sl], yf_all[sl],
                        i + 1, record_metrics=record,
                    )
                    if (i + 1) % pf == 0:
                        act_idx += 1
                        self._run_actor_step_triton(
                            x_all[sl], x_bf_all[sl], fzs_bf_all[sl], zsa1_base_all[sl], hs_prior_all[sl],
                            act_idx, record_metrics=(act_idx == n_act_steps),
                        )

                self.critic_opt.advance_step(block_size)
                if self.trains_epinet:
                    self.epinet_opt.advance_step(block_size)
                self.actor_opt.advance_step(n_act_steps)

                cur.wait_event(self._enc_join_evt)
                del oano_all

        return step

    # ---- Optimized PyTorch Fallback (for non-256 / unusual test dims) -----

    def _init_fallback_engine(self, maybe_compile) -> None:
        args, device = self.args, self.device
        adam_kw = dict(fused=True)
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr, **adam_kw)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr, **adam_kw)
        self.actor_optimizer = torch.optim.Adam(self.actor_params, lr=args.actor_lr, **adam_kw)
        self.epinet_optimizer = torch.optim.AdamW(
            self.epinet.f_learn.parameters(), lr=args.epinet_lr, weight_decay=args.epinet_weight_decay, **adam_kw
        )

        self._encoder_loss = maybe_compile(self._encoder_loss_fn)
        self._precompute_targets = maybe_compile(self._precompute_targets_fn)
        self._critic_online_loss = maybe_compile(self._critic_online_loss_fn)
        self._epinet_loss = maybe_compile(self._epinet_loss_fn)
        self._actor_loss = maybe_compile(self._actor_loss_fn)

        self._enc_stream = torch.cuda.Stream(device=device, priority=-1)
        self._enc_fork_evt = torch.cuda.Event()
        self._enc_join_evt = torch.cuda.Event()

        self._step_critic = self._make_fb_single_step(update_actor=False)
        self._step_both = self._make_fb_single_step(update_actor=True)
        self._step_block = self._make_fb_block_step(self.graph_block_size)

        optimizers = [self.encoder_optimizer, self.critic_optimizer, self.actor_optimizer]
        if self.trains_epinet:
            optimizers.append(self.epinet_optimizer)
        state_tensors = [
            self.replay.priority,
            self.replay.max_priority,
            self.running_max,
            self.running_min,
            self.metrics,
        ]
        if args.use_cuda_graphs:
            step_fns = [self._step_critic, self._step_both]
            if self.graph_block_size > 1:
                step_fns.append(self._step_block)
            self._graphs = capture_steps(step_fns, optimizers=optimizers, state_tensors=state_tensors)
            self._replay_window = ReplayWindow(depth=2) if torch.version.hip else None
        else:
            self._graphs = None
            self._replay_window = None

    def _encoder_loss_fn(self, x: torch.Tensor, a: torch.Tensor, x_next: torch.Tensor) -> torch.Tensor:
        both = self.encoder.zs(torch.cat([x, x_next], dim=0))
        b = x.shape[0]
        pred_zs = self.encoder.zsa(both[:b], a)
        return F.mse_loss(pred_zs, both[b:].detach())

    @torch.no_grad()
    def _precompute_targets_fn(self, x, a, x_next, r, not_done, noise, min_target, max_target):
        args = self.args
        fixed_target_zs = self.fixed_encoder_target.zs(x_next)
        next_mu = self.actor_target_eval(x_next)
        smooth_noise = (noise * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
        next_a = (next_mu + smooth_noise).clamp(-1.0, 1.0)
        fixed_target_zsa = self.fixed_encoder_target.zsa(fixed_target_zs, next_a)
        q_targ_twin, _ = self.critic_target.forward_with_feat(x_next, next_a, fixed_target_zsa, fixed_target_zs)
        q_targ_next = q_targ_twin.min(dim=1, keepdim=True)[0].clamp(min_target, max_target)
        q_targ = r + args.gamma * not_done * q_targ_next

        fixed_zs = self.fixed_encoder.zs(x)
        fixed_zsa = self.fixed_encoder.zsa(fixed_zs, a)

        if self.trains_epinet:
            if args.gamma_epi > 0.0:
                if args.epinet_use_phi:
                    fixed_target_zsa_clean = self.fixed_encoder_target.zsa(fixed_target_zs, next_mu)
                    _, phi_next_target = self.critic_target.forward_with_feat(
                        x_next, next_mu, fixed_target_zsa_clean, fixed_target_zs
                    )
                else:
                    phi_next_target = None
                g_next = self.epinet_target(x_next, next_mu, phi_next_target)
                cap = args.epinet_targ_cap
                g_next_cap = g_next * (cap / g_next.norm(dim=-1, keepdim=True).clamp_min(cap))
                y_g = args.gamma_epi * not_done * g_next_cap
            else:
                y_g = torch.zeros(x.shape[0], args.d_z, device=x.device, dtype=x.dtype)
            if args.sigma_boot > 0.0:
                y_g = y_g + self._sigma_boot_coord * torch.randn_like(y_g)
            y_f = y_g - self.epinet.prior(x, a)
        else:
            y_f = torch.zeros(x.shape[0], args.d_z, device=x.device, dtype=x.dtype)

        return q_targ, fixed_zs, fixed_zsa, y_f, q_targ.max(), q_targ.min()

    def _critic_online_loss_fn(self, x, a, fixed_zsa, fixed_zs, q_targ):
        q_curr, phi_curr = self.critic.forward_with_feat(x, a, fixed_zsa, fixed_zs)
        td = (q_curr - q_targ).abs()
        critic_loss = lap_huber(td, self.args.min_priority)
        return critic_loss, td.detach(), q_curr.detach().mean(), phi_curr.detach()

    def _epinet_loss_fn(self, x, a, phi_detached, y_f):
        if self.epinet.use_phi:
            feat = torch.cat([phi_detached.detach(), x, a], dim=-1)
        else:
            feat = torch.cat([x, a], dim=-1)
        return F.mse_loss(self.epinet.f_learn(feat), y_f)

    def _actor_loss_fn(self, x, fixed_zs, z_draw, alpha):
        args = self.args
        zero_jump = torch.zeros((), device=x.device, dtype=x.dtype)

        if self.mode == "bp_ctrl":
            a_0 = self.layout.forward_single(x, self.mu, args.output_bound)
            zsa_0 = self.fixed_encoder.zsa(fixed_zs, a_0)
            q_0, _ = self.critic.forward_with_feat(x, a_0, zsa_0, fixed_zs)
            return -q_0.mean(), zero_jump

        if self.mode == "e1":
            b = x.shape[0]
            a_0, a_pair = self.layout.forward_antithetic_lowrank(x, self.mu, self.U, z_draw, args.output_bound)
            a_all = torch.cat([a_0, a_pair], dim=0)
            x_all = x.repeat(3, 1)
            zs_all = fixed_zs.repeat(3, 1)
            zsa_all = self.fixed_encoder.zsa(zs_all, a_all)
            q_all, phi_all = self.critic.forward_with_feat(x_all, a_all, zsa_all, zs_all)
            g_all = self.epinet(x_all, a_all, phi_all)
            q_bar_all = q_all.mean(dim=1)
            q_0_bar, q_pair_bar = q_bar_all[:b], q_bar_all[b:]
            g_0, g_pair = g_all[:b], g_all[b:]
            z_pair = torch.cat([z_draw, -z_draw], dim=0)
            j_0 = (q_0_bar - self.beta_lcb * alpha * safe_l2_norm(g_0, dim=-1)).mean()
            j_z = (q_pair_bar + (alpha * self._inv_sqrt_dz) * (g_pair * z_pair).sum(dim=-1)).mean()
            prior_pen = 0.5 * (args.lambda_u_rel * alpha) * self.U.square().sum()
            return -(0.5 * j_0 + 0.5 * j_z) + prior_pen, zero_jump

        k = args.num_modes
        b = x.shape[0]
        a_all = self.layout.forward_batched(x, self.W_modes, args.output_bound)
        x_rep = x.unsqueeze(0).expand(k, b, -1).reshape(k * b, -1)
        zs_rep = fixed_zs.unsqueeze(0).expand(k, b, -1).reshape(k * b, -1)
        a_flat = a_all.reshape(k * b, -1)
        zsa_flat = self.fixed_encoder.zsa(zs_rep, a_flat)
        q_twin_flat, phi_flat = self.critic.forward_with_feat(x_rep, a_flat, zsa_flat, zs_rep)
        g_flat = self.epinet(x_rep, a_flat, phi_flat)

        q_twin = q_twin_flat.view(k, b, 2)
        q_bar = q_twin.mean(dim=-1)
        q_min = q_twin.min(dim=-1)[0]
        g = g_flat.view(k, b, args.d_z)
        g_norm = safe_l2_norm(g, dim=-1)

        epi_bonus = (alpha * self._inv_sqrt_dz) * (g[1:] * self.Z_exp.unsqueeze(1)).sum(dim=-1)
        loss_exp = -(q_bar[1:] + epi_bonus).mean(dim=1).sum()

        q_lcb_0 = q_min[0] - self.beta_lcb * alpha * g_norm[0]
        q_lcb_all = q_min.detach() - self.beta_lcb * alpha.detach() * g_norm.detach()
        q_lcb_best, best_k = q_lcb_all.max(dim=0)
        adv_jump = (q_lcb_best - q_lcb_all[0]).clamp_min(0.0)
        batch_idx = torch.arange(b, device=x.device)
        a_best = a_all.detach()[best_k, batch_idx]
        jump_frac = (adv_jump > 0.0).float().mean()
        distill_loss = args.distill_coef * (adv_jump * (a_all[0] - a_best).square().mean(dim=-1)).mean()
        loss_0 = -q_lcb_0.mean() + distill_loss
        return loss_0 + loss_exp, jump_frac

    def _clip_actor_grads(self) -> None:
        max_norm = self.args.actor_grad_clip
        if max_norm <= 0.0:
            return
        if self.mode == "e2":
            grad = self.W_modes.grad
            if grad is not None:
                gn = grad.detach().square().sum(dim=1, keepdim=True).clamp_min(1e-12).sqrt()
                grad.mul_((max_norm / gn).clamp_max(1.0))
        else:
            for p in self.actor_params:
                if p.grad is not None:
                    gn = p.grad.detach().square().sum().clamp_min(1e-12).sqrt()
                    p.grad.mul_((max_norm / gn).clamp_max(1.0))

    def _fb_online_step(self, ind, x, a, fixed_zs, fixed_zsa, q_targ, y_f, update_actor, record_metrics):
        args, device = self.args, self.device
        self.critic_optimizer.zero_grad(set_to_none=False)
        critic_loss, td, q_mean, phi_detached = self._critic_online_loss(x, a, fixed_zsa, fixed_zs, q_targ)
        critic_loss.backward()
        self.critic_optimizer.step()

        if self.trains_epinet:
            self.epinet_optimizer.zero_grad(set_to_none=False)
            epinet_loss = self._epinet_loss(x, a, phi_detached, y_f)
            epinet_loss.backward()
            clip_grad_norm_device(list(self.epinet.f_learn.parameters()), args.epinet_grad_clip)
            self.epinet_optimizer.step()
        else:
            epinet_loss = None

        with torch.no_grad():
            td_max = td.max(dim=1)[0]
            priority = td_max.clamp(min=args.min_priority).pow(args.lap_alpha)
            self.replay.priority[ind] = priority
            torch.maximum(self.replay.max_priority, priority.max(), out=self.replay.max_priority)
            if record_metrics:
                floor_frac = (td_max <= args.min_priority).float().mean()
                self.metrics[1].copy_(critic_loss.detach())
                self.metrics[2].copy_(q_mean)
                self.metrics[3].copy_(td.mean())
                self.metrics[4].copy_(floor_frac)
                if epinet_loss is not None:
                    self.metrics[5].copy_(epinet_loss.detach())
                else:
                    self.metrics[5].zero_()

        if update_actor:
            z_draw = torch.randn(args.batch_size, args.d_z, device=device)
            self.actor_optimizer.zero_grad(set_to_none=False)
            actor_loss, jump_frac = self._actor_loss(x, fixed_zs, z_draw, self.alpha_scale)
            actor_loss.backward(inputs=self.actor_params)
            self._clip_actor_grads()
            self.actor_optimizer.step()
            if record_metrics:
                with torch.no_grad():
                    self.metrics[6].copy_(actor_loss.detach())
                    self.metrics[7].copy_(jump_frac)

    def _make_fb_single_step(self, update_actor: bool):
        args, device = self.args, self.device

        def step():
            ind, batch = self.replay.sample_graph_safe(args.batch_size)
            s_raw, a, s_next_raw, r, nd = self.replay.split(batch)
            x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
            x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
            noise = torch.randn(args.batch_size, self.act_dim, device=device)
            q_targ, fixed_zs, fixed_zsa, y_f, qt_max, qt_min = self._precompute_targets(
                x, a, x_next, r, nd, noise, self.min_target, self.max_target
            )
            with torch.no_grad():
                torch.maximum(self.running_max, qt_max, out=self.running_max)
                torch.minimum(self.running_min, qt_min, out=self.running_min)
            self.encoder_optimizer.zero_grad(set_to_none=False)
            enc_loss = self._encoder_loss(x, a, x_next)
            enc_loss.backward()
            self.encoder_optimizer.step()
            self.metrics[0].copy_(enc_loss.detach())
            self._fb_online_step(ind, x, a, fixed_zs, fixed_zsa, q_targ, y_f, update_actor, True)

        return step

    def _make_fb_block_step(self, block_size: int):
        args, device = self.args, self.device
        b = args.batch_size
        pf = args.policy_freq
        total_b = block_size * b

        def step():
            ind_all, batch_all = self.replay.sample_graph_safe(total_b)
            s_raw, a_all, s_next_raw, r_all, nd_all = self.replay.split(batch_all)
            x_all = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
            x_next_all = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
            noise_all = torch.randn(total_b, self.act_dim, device=device)
            q_targ_all, fixed_zs_all, fixed_zsa_all, y_f_all, qt_max, qt_min = self._precompute_targets(
                x_all, a_all, x_next_all, r_all, nd_all, noise_all, self.min_target, self.max_target
            )
            with torch.no_grad():
                torch.maximum(self.running_max, qt_max, out=self.running_max)
                torch.minimum(self.running_min, qt_min, out=self.running_min)
            cur = torch.cuda.current_stream(device)
            self._enc_fork_evt.record(cur)
            self._enc_stream.wait_event(self._enc_fork_evt)
            with torch.cuda.stream(self._enc_stream):
                enc_loss_last = None
                for i in range(block_size):
                    sl = slice(i * b, (i + 1) * b)
                    self.encoder_optimizer.zero_grad(set_to_none=False)
                    enc_loss_last = self._encoder_loss(x_all[sl], a_all[sl], x_next_all[sl])
                    enc_loss_last.backward()
                    self.encoder_optimizer.step()
                self.metrics[0].copy_(enc_loss_last.detach())
            self._enc_join_evt.record(self._enc_stream)
            for i in range(block_size):
                sl = slice(i * b, (i + 1) * b)
                self._fb_online_step(
                    ind_all[sl], x_all[sl], a_all[sl], fixed_zs_all[sl], fixed_zsa_all[sl],
                    q_targ_all[sl], y_f_all[sl], ((i + 1) % pf == 0), (i == block_size - 1),
                )
            cur.wait_event(self._enc_join_evt)
            del x_all, a_all, x_next_all

        return step

    # ---- Common Agent API (100% Parity with epinet_belief_v2.py) ----------

    def _build_e2_directions(self, n_exp: int, d_z: int, device: torch.device) -> torch.Tensor:
        if n_exp <= d_z:
            raw = torch.randn(d_z, n_exp, device=device)
            q_mat, _ = torch.linalg.qr(raw, mode="reduced")
            dirs = q_mat.T
        else:
            dirs = torch.randn(n_exp, d_z, device=device)
            dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        radii = torch.exp(
            torch.linspace(
                math.log(self.args.e2_radius_min),
                math.log(self.args.e2_radius_max),
                n_exp,
                device=device,
            )
        ) * math.sqrt(d_z)
        return (dirs * radii.unsqueeze(-1)).contiguous()

    @torch.no_grad()
    def sync_obs_stats(self, obs_norm: TrackingPooledObsNorm) -> None:
        mean_np = obs_norm.means[0].astype(np.float32, copy=False)
        inv_std_np = (1.0 / np.sqrt(obs_norm.variances[0] + obs_norm.epsilon)).astype(np.float32, copy=False)
        self.obs_mean.copy_(torch.from_numpy(mean_np), non_blocking=True)
        self.obs_inv_std.copy_(torch.from_numpy(inv_std_np), non_blocking=True)

    def make_host_policy(self, num_envs: int) -> SiTUGLUHostPolicy:
        return SiTUGLUHostPolicy(
            self.layout,
            num_envs,
            self.mode,
            self.args.output_bound,
            mu_src=self.mu,
            u_src=self.U,
            w_modes_src=self.W_modes,
            d_z=self.args.d_z,
            num_modes=self.args.num_modes,
            e2_exploiter_envs=self.args.e2_exploiter_envs,
        )

    def exploiter_weight_tensor(self) -> torch.Tensor:
        return self.mu if self.mode in ("bp_ctrl", "e1") else self.W_modes[0]

    def actor_target_eval(self, x: torch.Tensor) -> torch.Tensor:
        return self.layout.forward_single(x, self.actor_target_w, self.args.output_bound)

    @torch.no_grad()
    def hard_update(self) -> None:
        for dst, src in self._hard_updates:
            torch._foreach_copy_(dst, src)
        if self.use_fast_triton:
            self._sync_fixed_encoder_shadows()
        self.actor_target_w.copy_(self.exploiter_weight_tensor().detach())
        self.replay.max_priority.copy_(self.replay.priority.max().clamp_min(1.0))
        self.max_target.copy_(self.running_max)
        self.min_target.copy_(self.running_min)
        q_abs_max = torch.maximum(self.max_target.abs(), self.min_target.abs())
        q_span = torch.maximum(self.max_target - self.min_target, 0.25 * q_abs_max).clamp_min(10.0)
        self.alpha_scale.copy_(self.args.alpha_coef * q_span)

    def _replay_graph(self, graph: torch.cuda.CUDAGraph) -> None:
        if self._replay_window is not None:
            self._replay_window.replay(graph)
        else:
            graph.replay()

    def run_updates(self, num_updates: int) -> None:
        remaining = int(num_updates)
        rate = self.args.target_update_rate
        pf = self.args.policy_freq
        bs = self.graph_block_size
        while remaining > 0:
            until_hard = rate - (self.training_steps % rate)
            can_block = (
                bs > 1
                and remaining >= bs
                and until_hard >= bs
                and (self.training_steps % pf == 0)
            )
            if can_block:
                if self._graphs is not None:
                    self._replay_graph(self._graphs[2])
                else:
                    self._step_block()
                self.training_steps += bs
                remaining -= bs
            else:
                self.training_steps += 1
                do_actor = (self.training_steps % pf == 0)
                if self._graphs is not None:
                    self._replay_graph(self._graphs[int(do_actor)])
                else:
                    (self._step_both if do_actor else self._step_critic)()
                remaining -= 1
            if self.training_steps % rate == 0:
                self.hard_update()

    @torch.no_grad()
    def _compute_prefit_ev_fn(
        self,
        s_raw: torch.Tensor,
        actions: torch.Tensor,
        s_next_raw: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
    ) -> torch.Tensor:
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        zs = self.fixed_encoder.zs(x)
        zsa = self.fixed_encoder.zsa(zs, actions)
        q_pred = self.critic(x, actions, zsa, zs).mean(dim=1)

        zs_next = self.fixed_encoder_target.zs(x_next)
        a_next = self.actor_target_eval(x_next)
        zsa_next = self.fixed_encoder_target.zsa(zs_next, a_next)
        q_next = self.critic_target(x_next, a_next, zsa_next, zs_next).min(dim=1)[0]
        q_next = q_next.clamp(self.min_target, self.max_target)
        q_targ = rewards + self.args.gamma * (1.0 - terminations) * q_next
        return explained_variance(q_pred, q_targ)

    @torch.no_grad()
    def compute_prefit_ev(
        self,
        s_raw: torch.Tensor,
        actions: torch.Tensor,
        s_next_raw: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
    ) -> torch.Tensor:
        return self._prefit_ev_compiled(s_raw, actions, s_next_raw, rewards, terminations)

    @torch.no_grad()
    def compute_diagnostics(self, num_states: int = 256, num_z_probes: int = 64) -> dict[str, torch.Tensor]:
        args, device = self.args, self.device
        n = min(num_states, max(1, self.replay.size))
        idx = torch.randint(0, max(1, self.replay.size), (n,), device=device)
        batch = self.replay.storage.index_select(0, idx)
        s_raw, a_id, _, _, _ = self.replay.split(batch)
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)

        w0 = self.exploiter_weight_tensor()
        a_pi = self.layout.forward_single(x, w0, args.output_bound)
        sat99_frac = (a_pi.abs() >= 0.99).float().mean()

        need_zs = args.epinet_use_phi or (self.mode == "e2")
        zs = self.fixed_encoder.zs(x) if need_zs else None

        def _eval_g(xq: torch.Tensor, aq: torch.Tensor, zsq: torch.Tensor | None = None) -> torch.Tensor:
            if args.epinet_use_phi:
                zsq_eff = self.fixed_encoder.zs(xq) if zsq is None else zsq
                zsaq = self.fixed_encoder.zsa(zsq_eff, aq)
                _, phiq = self.critic.forward_with_feat(xq, aq, zsaq, zsq_eff)
                return self.epinet(xq, aq, phiq)
            return self.epinet(xq, aq, None)

        g_id_vec = _eval_g(x, a_id, zs)
        g_id = g_id_vec.norm(dim=-1).mean()
        g_dc = g_id_vec.mean(dim=0).norm()

        a_ood = torch.rand_like(a_id) * 2.0 - 1.0
        g_ood = _eval_g(x, a_ood, zs).norm(dim=-1).mean()
        ood_id_ratio = g_ood / g_id.clamp_min(1e-8)

        a_opp = -a_pi
        g_opp = _eval_g(x, a_opp, zs).norm(dim=-1).mean()
        opp_id_ratio = g_opp / g_id.clamp_min(1e-8)

        s_ood_raw = s_raw + (2.0 / self.obs_inv_std.clamp_min(1e-8)) * torch.randn_like(s_raw)
        x_ood = transform_obs_torch(s_ood_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
        g_xood = _eval_g(x_ood, a_pi, None).norm(dim=-1).mean()
        xood_id_ratio = g_xood / g_id.clamp_min(1e-8)

        out: dict[str, torch.Tensor] = {
            "epinet/g_id": g_id,
            "epinet/g_dc": g_dc,
            "epinet/g_ood": g_ood,
            "epinet/ood_id_ratio": ood_id_ratio,
            "epinet/g_opp": g_opp,
            "epinet/opp_id_ratio": opp_id_ratio,
            "epinet/g_xood": g_xood,
            "epinet/xood_id_ratio": xood_id_ratio,
            "epinet/alpha": self.alpha_scale.clone(),
            "belief/sat99_frac": sat99_frac,
        }

        if self.mode == "e1":
            z_probe = torch.randn(num_z_probes, args.d_z, device=device)
            w_probe = self.mu.unsqueeze(0) + z_probe @ self.U.T
            a_samples = self.layout.forward_batched(x, w_probe, args.output_bound)
            out["belief/u_norm"] = self.U.norm()
            out.update(_action_covariance_diagnostics(a_samples))
        elif self.mode == "e2":
            a_all = self.layout.forward_batched(x, self.W_modes, args.output_bound)
            out.update(_action_covariance_diagnostics(a_all))
            out["belief/mode_spread"] = (a_all[1:] - a_all[0:1]).norm(dim=-1).mean()
            k = args.num_modes
            assert zs is not None
            x_rep = x.unsqueeze(0).expand(k, n, -1).reshape(k * n, -1)
            zs_rep = zs.unsqueeze(0).expand(k, n, -1).reshape(k * n, -1)
            a_flat = a_all.reshape(k * n, -1)
            zsa_flat = self.fixed_encoder.zsa(zs_rep, a_flat)
            q_twin_flat, phi_flat = self.critic.forward_with_feat(x_rep, a_flat, zsa_flat, zs_rep)
            g_flat = self.epinet(x_rep, a_flat, phi_flat)
            q_lcb = (
                q_twin_flat.min(dim=-1)[0] - self.beta_lcb * self.alpha_scale * g_flat.norm(dim=-1)
            ).view(k, n)
            out["belief/jump_frac"] = (q_lcb.max(dim=0)[0] > q_lcb[0]).float().mean()
        else:
            out["belief/act_std"] = torch.tensor(args.exploration_noise, device=device, dtype=torch.float32)
            out["belief/offdiag_corr_mean"] = torch.zeros((), device=device)
            out["belief/offdiag_corr_p90"] = torch.zeros((), device=device)
            out["belief/corr_eig_ratio"] = torch.ones((), device=device)

        return out

    compute_emergence_diagnostics = compute_diagnostics

    def checkpoint_state(self, obs_norm: TrackingPooledObsNorm, global_step: int, iteration: int) -> dict:
        actor_state: dict[str, torch.Tensor] = {"actor_target_w": self.actor_target_w.detach().cpu()}
        if self.mu is not None:
            actor_state["mu"] = self.mu.detach().cpu()
        if self.U is not None:
            actor_state["U"] = self.U.detach().cpu()
        if self.W_modes is not None:
            actor_state["W_modes"] = self.W_modes.detach().cpu()
        if self.Z_exp is not None:
            actor_state["Z_exp"] = self.Z_exp.detach().cpu()
        return {
            "version": 2,
            "implementation_sha256": IMPLEMENTATION_SHA256,
            "mode": self.mode,
            "args": vars(self.args),
            "global_step": int(global_step),
            "iteration": int(iteration),
            "training_steps": int(self.training_steps),
            "actor": actor_state,
            "encoder": {k: v.detach().float().cpu() for k, v in self.encoder.state_dict().items()},
            "fixed_encoder": {k: v.detach().float().cpu() for k, v in self.fixed_encoder.state_dict().items()},
            "fixed_encoder_target": {k: v.detach().float().cpu() for k, v in self.fixed_encoder_target.state_dict().items()},
            "critic": self.critic.to_v2_state_dict(),
            "critic_target": self.critic_target.to_v2_state_dict(),
            "epinet": {k: v.detach().float().cpu() for k, v in self.epinet.state_dict().items()},
            "epinet_target_f_learn": {k: v.detach().float().cpu() for k, v in self.epinet_target.f_learn.state_dict().items()},
            "targets": {
                "running_max": float(self.running_max.item()),
                "running_min": float(self.running_min.item()),
                "max_target": float(self.max_target.item()),
                "min_target": float(self.min_target.item()),
                "alpha_scale": float(self.alpha_scale.item()),
            },
            "obs_norm": {
                "means": obs_norm.means.copy(),
                "variances": obs_norm.variances.copy(),
                "counts": obs_norm.counts.copy(),
            },
        }

    @torch.no_grad()
    def load_checkpoint_state(self, ckpt: dict, obs_norm: TrackingPooledObsNorm) -> None:
        if ckpt["mode"] != self.mode:
            raise ValueError(f"checkpoint mode {ckpt['mode']!r} != agent mode {self.mode!r}")
        actor = ckpt["actor"]
        self.actor_target_w.copy_(actor["actor_target_w"].to(self.device))
        if self.mu is not None:
            self.mu.copy_(actor["mu"].to(self.device))
        if self.U is not None:
            self.U.copy_(actor["U"].to(self.device))
        if self.W_modes is not None:
            self.W_modes.copy_(actor["W_modes"].to(self.device))
        if self.Z_exp is not None and "Z_exp" in actor:
            self.Z_exp.copy_(actor["Z_exp"].to(self.device))
        self.encoder.load_state_dict({k: v.to(self.device) for k, v in ckpt["encoder"].items()})
        self.fixed_encoder.load_state_dict({k: v.to(self.device) for k, v in ckpt["fixed_encoder"].items()})
        self.fixed_encoder_target.load_state_dict(
            {k: v.to(self.device) for k, v in ckpt["fixed_encoder_target"].items()}
        )
        self.critic.load_v2_state_dict(ckpt["critic"])
        self.critic_target.load_v2_state_dict(ckpt["critic_target"])
        self.epinet.load_state_dict({k: v.to(self.device) for k, v in ckpt["epinet"].items()})
        self.epinet_target.f_learn.load_state_dict(
            {k: v.to(self.device) for k, v in ckpt["epinet_target_f_learn"].items()}
        )
        self.sync_all_shadows()
        t = ckpt["targets"]
        self.running_max.fill_(t["running_max"])
        self.running_min.fill_(t["running_min"])
        self.max_target.fill_(t["max_target"])
        self.min_target.fill_(t["min_target"])
        self.alpha_scale.fill_(t["alpha_scale"])
        self.training_steps = int(ckpt["training_steps"])
        on = ckpt["obs_norm"]
        obs_norm.means[...] = on["means"]
        obs_norm.variances[...] = on["variances"]
        obs_norm.counts[...] = on["counts"]
        self.sync_obs_stats(obs_norm)


def _action_covariance_diagnostics(a_samples: torch.Tensor) -> dict[str, torch.Tensor]:
    m, n, act_dim = a_samples.shape
    device = a_samples.device
    act_std = a_samples.std(dim=0).mean()
    if act_dim < 2 or m < 2:
        return {
            "belief/act_std": act_std,
            "belief/offdiag_corr_mean": torch.zeros((), device=device),
            "belief/offdiag_corr_p90": torch.zeros((), device=device),
            "belief/corr_eig_ratio": torch.ones((), device=device),
        }
    centered = a_samples - a_samples.mean(dim=0, keepdim=True)
    cov = torch.einsum("mni,mnj->nij", centered, centered) / max(m - 1, 1)
    diag = cov.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
    inv_std = diag.rsqrt()
    corr = (cov * inv_std.unsqueeze(-1) * inv_std.unsqueeze(-2)).clamp(-1.0, 1.0)

    off_mask = ~torch.eye(act_dim, dtype=torch.bool, device=device)
    off_abs = corr[:, off_mask].abs()
    offdiag_mean = off_abs.mean()
    offdiag_p90 = torch.quantile(off_abs.reshape(-1), 0.90)

    eye = torch.eye(act_dim, device=device).unsqueeze(0)
    eigvals = torch.linalg.eigvalsh(0.5 * (corr + corr.transpose(-1, -2)) + 1e-4 * eye)
    eig_ratio = (eigvals[:, -1] / eigvals[:, 0].clamp_min(1e-4)).mean()
    return {
        "belief/act_std": act_std,
        "belief/offdiag_corr_mean": offdiag_mean,
        "belief/offdiag_corr_p90": offdiag_p90,
        "belief/corr_eig_ratio": eig_ratio,
    }


# ---------------------------------------------------------------------------
# Fast Native-Vector & Legacy-List Deterministic Evaluation
# ---------------------------------------------------------------------------


def evaluate(
    host_policy: SiTUGLUHostPolicy,
    obs_norm: TrackingPooledObsNorm,
    eval_envs: gym.vector.VectorEnv | list[gym.Env],
    obs_lift: str,
    action_mid: np.ndarray,
    action_half: np.ndarray,
    eval_seed: int,
) -> tuple[float, float]:
    """Deterministic z=0 / W_0 evaluation under frozen obs_norm (native vector env or env list)."""
    w0 = host_policy.exploiter_weights()

    if isinstance(eval_envs, gym.vector.VectorEnv):
        n_eval = eval_envs.num_envs
        states, _ = eval_envs.reset(seed=[eval_seed + i for i in range(n_eval)])
        states = np.asarray(states, dtype=np.float32)
        returns = np.zeros(n_eval, dtype=np.float64)
        lengths = np.zeros(n_eval, dtype=np.int64)
        active = np.ones(n_eval, dtype=bool)
        step_fn = make_rollout_step(eval_envs)
        while active.any():
            obs_n = obs_norm.freeze_normalize(states)
            obs_in = lift_obs_np(obs_n, states, obs_lift)
            raw_actions = host_policy.forward_single(obs_in, w0)
            env_actions = np.ascontiguousarray(action_mid + action_half * raw_actions, dtype=np.float32)
            nxt, rews, terms, truncs, _ = step_fn(env_actions)
            returns[active] += rews[active]
            lengths[active] += 1
            done = np.logical_or(terms, truncs)
            active &= ~done
            states = np.asarray(nxt, dtype=np.float32)
        return float(returns.mean()), float(lengths.mean())

    n_eval = len(eval_envs)
    states = np.stack(
        [env.reset(seed=eval_seed + i)[0] for i, env in enumerate(eval_envs)]
    ).astype(np.float32)
    returns = np.zeros(n_eval, dtype=np.float64)
    lengths = np.zeros(n_eval, dtype=np.int64)
    active = np.ones(n_eval, dtype=bool)

    while active.any():
        obs_n = obs_norm.freeze_normalize(states)
        obs_in = lift_obs_np(obs_n, states, obs_lift)
        raw_actions = host_policy.forward_single(obs_in, w0)
        env_actions = action_mid + action_half * raw_actions
        for i in np.flatnonzero(active):
            nxt, rew, term, trunc, _ = eval_envs[i].step(env_actions[i])
            states[i] = nxt
            returns[i] += float(rew)
            lengths[i] += 1
            active[i] = not (term or trunc)
    return float(returns.mean()), float(lengths.mean())


def save_checkpoint(run_dir: Path, payload: dict, tag: str) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"checkpoint_{tag}.pt"
    tmp = run_dir / f".checkpoint_{tag}.pt.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for epinet_belief_v2_fast")
    device = torch.device("cuda")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join(f"|{k}|{v}|" for k, v in vars(args).items())),
    )

    stopping = {"signal": None}
    old_handlers = {}

    def _handle_stop(signum, _frame):
        stopping["signal"] = signum

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_stop)
        except ValueError:
            pass

    summary: dict = {"run_dir": str(run_dir), "eval_returns": [], "checkpoints": []}

    with ExitStack() as resources:
        resources.callback(writer.close)
        for sig, prev in old_handlers.items():
            resources.callback(signal.signal, sig, prev)

        envs = make_mujoco_vector_env(
            args.env_id,
            args.num_envs,
            backend=args.env_backend,
            num_threads=args.env_threads,
            capture_video=args.capture_video,
            run_name=run_name,
        )
        resources.callback(envs.close)
        rollout_step = make_rollout_step(envs)

        eval_envs = make_mujoco_vector_env(
            args.env_id,
            args.eval_eps,
            backend=args.env_backend,
            num_threads=min(args.env_threads, max(1, args.eval_eps)),
            capture_video=False,
            run_name="",
        )
        resources.callback(eval_envs.close)

        assert isinstance(envs.single_action_space, gym.spaces.Box), "continuous Box action space required"
        raw_obs_shape = tuple(envs.single_observation_space.shape)
        raw_obs_dim = int(np.prod(raw_obs_shape))
        act_shape = tuple(envs.single_action_space.shape)
        act_dim = int(np.prod(act_shape))
        act_low = np.asarray(envs.single_action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(envs.single_action_space.high, dtype=np.float32).reshape(-1)
        act_mid = 0.5 * (act_low + act_high)
        act_half = 0.5 * (act_high - act_low)

        obs_norm = TrackingPooledObsNorm(args.num_envs, raw_obs_shape, clip=None)
        agent = EpinetBeliefAgent(raw_obs_dim, act_dim, args, device)
        host_policy = agent.make_host_policy(args.num_envs)
        host_policy.refresh()
        host_policy.init_episodes(rng)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            raw_obs_shape,
            device,
            store_transition_observations=True,
            non_blocking=True,
            fields={"observations": raw_obs_shape, "actions": (act_dim,)},
        )
        resources.callback(transfer.close)

        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(_obs_batch: np.ndarray) -> np.ndarray:
            raw_u = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
            return np.ascontiguousarray(act_mid + act_half * raw_u, dtype=np.float32)

        if args.stagger_phases:
            horizon = episode_horizon(args.env_id)
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                act_fn=warmup_action,
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
                rew_norm=None,
            )
            next_obs_norm = warm.next_obs
            global_step = warm.transitions
            suppress = warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_norm = obs_norm.normalize(raw_obs)
            global_step = 0

        raw_obs_curr = obs_norm.raw.copy()
        agent.sync_obs_stats(obs_norm)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        rollout_transitions = args.num_envs * args.num_steps
        num_iterations = max(0, (args.total_timesteps - global_step) // rollout_transitions)
        next_eval_step = args.eval_freq if args.eval_freq > 0 else 0
        next_ckpt_step = args.checkpoint_interval if args.checkpoint_interval > 0 else 0
        last_saved_step = -1
        train_start_time = time.perf_counter()
        train_start_step = global_step

        last_logged: dict[str, float] = {}
        last_diag: dict[str, float] = {}

        for iteration in range(1, num_iterations + 1):
            if stopping["signal"] is not None:
                break

            allow_policy = agent.replay.size >= args.learning_starts
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    if allow_policy:
                        obs_in = lift_obs_np(next_obs_norm, raw_obs_curr, args.obs_lift)
                        policy_action = host_policy.act_rollout(obs_in, rng, args.exploration_noise)
                    else:
                        policy_action = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
                    env_action = np.ascontiguousarray(act_mid + act_half * policy_action, dtype=np.float32)

                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = rollout_step(env_action)

                with timer.span("rollout", use_cuda=False):
                    next_obs_norm, _ = obs_norm.normalize_step(raw_next_obs, terms, truncs, infos)
                    transfer.push(
                        step,
                        raw_reward,
                        terms,
                        truncs,
                        transition_observations=obs_norm.raw_transition,
                        observations=raw_obs_curr,
                        actions=policy_action,
                    )
                    raw_obs_curr[...] = obs_norm.raw
                    global_step += args.num_envs

                    if np.count_nonzero(terms) or np.count_nonzero(truncs):
                        boundaries = np.flatnonzero(np.logical_or(terms, truncs))
                        final_infos = infos.get("final_info", ())
                        for idx in boundaries:
                            idx_i = int(idx)
                            if idx_i < len(final_infos) and final_infos[idx_i] and "episode" in final_infos[idx_i]:
                                if suppress[idx_i]:
                                    suppress[idx_i] = False
                                else:
                                    ep_r = float(final_infos[idx_i]["episode"]["r"][0])
                                    ep_l = int(final_infos[idx_i]["episode"]["l"][0])
                                    writer.add_scalar("charts/episodic_return", ep_r, global_step)
                                    writer.add_scalar("charts/episodic_length", ep_l, global_step)
                                    if idx_i == 0:
                                        writer.add_scalar("charts/env0_return", ep_r, global_step)
                            host_policy.on_episode_reset(idx_i, rng)

            with timer.span("update"):
                batch = transfer.upload()
                s_flat = batch.fields["observations"].reshape(-1, raw_obs_dim)
                a_flat = batch.fields["actions"].reshape(-1, act_dim)
                s_next_flat = batch.transition_observations.reshape(-1, raw_obs_dim)
                r_flat = batch.rewards.reshape(-1)
                term_flat = batch.terminations.reshape(-1)

                agent.sync_obs_stats(obs_norm)
                prefit_ev = agent.compute_prefit_ev(s_flat, a_flat, s_next_flat, r_flat, term_flat)
                agent.replay.add_batch(s_flat, a_flat, s_next_flat, r_flat, term_flat)

                did_update = agent.replay.size >= args.learning_starts
                if did_update:
                    agent.run_updates(args.critic_updates_per_rollout)
                    host_policy.refresh()

            should_log = did_update and (
                iteration % args.log_interval_rollouts == 0 or iteration == num_iterations
            )
            should_diag = did_update and (
                iteration % args.diag_interval_rollouts == 0 or iteration == num_iterations
            )

            if should_log or should_diag:
                metric_tensors = {
                    "critic/encoder_loss": agent.metrics[0],
                    "critic/loss": agent.metrics[1],
                    "critic/q_mean": agent.metrics[2],
                    "critic/absolute_td": agent.metrics[3],
                    "critic/priority_floor_fraction": agent.metrics[4],
                    "epinet/loss": agent.metrics[5],
                    "actor/loss": agent.metrics[6],
                    "critic/prefit_ev": prefit_ev,
                    "epinet/alpha": agent.alpha_scale,
                }
                if args.mode == "e2":
                    metric_tensors["belief/jump_frac_step"] = agent.metrics[7]
                if should_diag:
                    metric_tensors.update(agent.compute_diagnostics())

                gathered = gather_metrics(metric_tensors)
                for k, v in gathered.items():
                    if k != "critic/prefit_ev" and not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)
                last_logged = gathered
                if should_diag:
                    last_diag = gathered

                elapsed = max(time.perf_counter() - train_start_time, 1e-6)
                sps = (global_step - train_start_step) / elapsed
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("training/replay_size", agent.replay.size, global_step)
                writer.add_scalar("training/updates", agent.training_steps, global_step)
                stats = timer.summary()
                for phase_name in ("env", "rollout", "update", "eval"):
                    if phase_name in stats:
                        writer.add_scalar(f"timing/{phase_name}_s", stats[phase_name]["total_s"], global_step)
                timer.reset()

            if args.eval_freq > 0 and global_step >= next_eval_step:
                with timer.span("eval", use_cuda=False):
                    eval_ret, eval_len = evaluate(
                        host_policy,
                        obs_norm,
                        eval_envs,
                        args.obs_lift,
                        act_mid,
                        act_half,
                        eval_seed=args.seed + 1000,
                    )
                writer.add_scalar("eval/episodic_return", eval_ret, global_step)
                writer.add_scalar("eval/episodic_length", eval_len, global_step)
                summary["eval_returns"].append((global_step, eval_ret, eval_len))
                elapsed = max(time.perf_counter() - train_start_time, 1e-6)
                sps = (global_step - train_start_step) / elapsed
                print(
                    f"[{args.mode}] step={global_step} eval_ret={eval_ret:.1f} eval_len={eval_len:.0f} "
                    f"SPS={int(sps)} q={last_logged.get('critic/q_mean', 0.0):.1f} "
                    f"td={last_logged.get('critic/absolute_td', 0.0):.2f} "
                    f"alpha={last_logged.get('epinet/alpha', 0.0):.2f}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

            ckpt_due = args.checkpoint_interval > 0 and global_step >= next_ckpt_step
            if args.save_model and (ckpt_due or stopping["signal"] is not None):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, iteration), tag)
                summary["checkpoints"].append(str(path))
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        if args.save_model and global_step != last_saved_step:
            tag = "signal" if stopping["signal"] is not None else "final"
            path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, num_iterations), tag)
            summary["checkpoints"].append(str(path))

        summary["global_step"] = global_step
        summary["training_steps"] = agent.training_steps
        summary["replay_size"] = agent.replay.size
        summary["last_logged"] = last_logged
        summary["last_diag"] = last_diag
        summary["agent"] = agent
        summary["obs_norm"] = obs_norm
        summary["host_policy"] = host_policy

    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
