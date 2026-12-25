# Epinet-Belief v2 — Anti-Delusion Bilinear-Prior Epinet-Belief Learner.
#
# Key ideas & novelty (surgical upgrades over frozen epinet_belief_v1.py):
#   - Zero-Mean Multiplicative BilinearPrior: tanh(LN(Ws x)) * tanh(LN(Wa a)) -> Linear(256, d_z),
#     empirically zero-centered and unit-norm calibrated on 4,096 probes. Eliminates additive
#     zero-shot action leakage across states and cuts DC bias (~6x lower g_dc, 3x-6x OOD/ID).
#   - Clean Decoupled Epinet TD: gamma_epi=0.85, sigma_boot=0.0 (no replay xi storage),
#     epinet_hidden_dim=256, epinet_lr=1e-3, zero-init readout, and epinet_use_phi=False default
#     (pure (x, a) input eliminates critic-feature drift and skips phi_next_target precompute).
#   - Dimension-Invariant 1/sqrt(d_z) Epistemic Scaling: E(x, a, z) = (alpha / sqrt(d_z)) * (g . z)
#     in both e1 and e2, with alpha_coef=0.03, lambda_u_rel=0.005, beta_lcb=0.10 (e1) / 0.15 (e2),
#     e2 log-spaced radii [0.25 .. 2.00] * sqrt(d_z), and e2_exploiter_envs=4 for stronger
#     on-manifold critic support alongside 12 multi-mode explorer envs.
#   - Full Anti-Delusion Epinet Telemetry: g_id, g_dc, g_ood/ood_id_ratio, g_opp/opp_id_ratio,
#     g_xood/xood_id_ratio, alpha, plus all belief/*, critic/*, eval/*, timing/*, charts/* metrics.
#
# Hypothesis:
#   Fixing additive prior leakage, non-terminating DC accumulation, and sqrt(d_z) over-scaling
#   produces sharp state-action epistemic contrast and calibrated weight-space exploration without
#   pinning action spread or destabilizing high-speed exploitation.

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
import tyro

from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.host_actor import SITU_GLU_MEAN_SQUARE, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm, make_raw_continuous_env

try:
    IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
except OSError:
    IMPLEMENTATION_SHA256 = "unknown"


# ---------------------------------------------------------------------------
# Configuration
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
    """compile hot losses with torch.compile before CUDA graph capture"""
    compile_mode: str = "default"
    """CLI compatibility flag (compile uses fullgraph=True, triton.cudagraphs=False)"""
    graph_block_size: int = 16
    """number of critic steps captured into one CUDA graph replay"""
    use_cuda_graphs: bool = True
    """capture training steps into CUDA graphs via capture_steps"""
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
    """Exact projected-box KKT clamp on [-1, 1].

    Forward:  u.clamp(-1.0, 1.0)
    Backward: blocks outward pushes at the boundary, passes inward pulls & interior gradients.
    """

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
    """Graph-safe device-only global L2 grad norm clip using foreach ops (no host sync)."""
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
    """PooledObsNorm with clip=None that tracks exact raw current & transition obs."""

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
        """Normalize raw observations using current stats without mutating them."""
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
    """Flat functional parameterization of two SiTU-GLU branches + Linear readout.

    Architecture:
        obs_dim -> SiTUGLUBranch(obs_dim, H, M) -> SiTUGLUBranch(H, H, M) -> Linear(H, act_dim)
    where M = max(1, round(2 * (H + 1) / 3)).
    For obs_dim=17, H=64, M=43, act_dim=6: P = 12,860 floats total.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.branch_hidden = max(1, round(2.0 * (self.hidden_dim + 1) / 3.0))

        s, h, m, a = self.obs_dim, self.hidden_dim, self.branch_hidden, self.act_dim
        # Packing order keeps (g1, u1) contiguous and (g2, u2) contiguous for fused GEMMs.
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
        """Shape-aware orthogonal init matching cleanrl.shared.host_actor.init_situglu_branch."""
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
        """(N, S) and (P,) -> (N, A)."""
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
        """((K, N, S) or (N, S)) and (K, P) -> (K, N, A)."""
        k = w_batch.shape[0]
        s, h, m, a = self.obs_dim, self.hidden_dim, self.branch_hidden, self.act_dim
        x_exp = x.unsqueeze(0).expand(k, -1, -1) if x.ndim == 2 else x

        gu1 = w_batch[:, self.sl_gu1].view(k, 2 * m, s)
        d1 = w_batch[:, self.sl_d1].view(k, h, m)
        gu2 = w_batch[:, self.sl_gu2].view(k, 2 * m, h)
        d2 = w_batch[:, self.sl_d2].view(k, h, m)
        w3 = w_batch[:, self.sl_w3].view(k, a, h)
        b3 = w_batch[:, self.sl_b3].unsqueeze(1)  # (K, 1, A)

        gate1, up1 = torch.bmm(x_exp, gu1.transpose(1, 2)).chunk(2, dim=-1)
        h1 = torch.bmm(situ_glu(gate1, up1), d1.transpose(1, 2))
        gate2, up2 = torch.bmm(h1, gu2.transpose(1, 2)).chunk(2, dim=-1)
        h2 = torch.bmm(situ_glu(gate2, up2), d2.transpose(1, 2))
        u = torch.baddbmm(b3, h2, w3.transpose(1, 2))
        return apply_output_bound(u, output_bound)

    def forward_per_sample(
        self, x: torch.Tensor, w_per_sample: torch.Tensor, output_bound: str = "proj_box"
    ) -> torch.Tensor:
        """(N, S) and (N, P) -> (N, A) where sample n uses its own weights w_per_sample[n]."""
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
        """Exact factored dense-GEMM forward for z=0 anchor + antithetic (+z, -z) weight draws.

        Mathematically identical to calling forward_single(x, mu) and
        forward_per_sample(cat([x, x]), cat([mu + z @ U.T, mu - z @ U.T])), without
        materializing (2B, P) weight tensors or launching 2B tiny batched GEMVs.
        Returns (a_0 (B, A), a_pair (2B, A)).
        """
        b = x.shape[0]
        d_z = z.shape[1]
        s, h, m, a = self.obs_dim, self.hidden_dim, self.branch_hidden, self.act_dim
        z_pair = torch.cat([z, -z], dim=0)  # (2B, d_z)

        def _lin_lowrank(inp: torch.Tensor, sl: slice, out_d: int, in_d: int, z_in: torch.Tensor) -> torch.Tensor:
            w_mu = mu[sl].view(out_d, in_d)
            w_u = u_mat[sl].view(out_d, in_d, d_z).permute(0, 2, 1).reshape(out_d * d_z, in_d)
            base = F.linear(inp, w_mu)
            delta = (F.linear(inp, w_u).view(inp.shape[0], out_d, d_z) * z_in.unsqueeze(1)).sum(dim=-1)
            return base + delta

        # Layer 1: x is shared across anchor, +z, and -z!
        gu1_mu = mu[self.sl_gu1].view(2 * m, s)
        gu1_u = u_mat[self.sl_gu1].view(2 * m, s, d_z).permute(0, 2, 1).reshape(2 * m * d_z, s)
        base1 = F.linear(x, gu1_mu)  # (B, 2*M) — reused by anchor AND (+z, -z)
        delta1 = (F.linear(x, gu1_u).view(b, 2 * m, d_z) * z.unsqueeze(1)).sum(dim=-1)
        gu1_all = torch.cat([base1, base1 + delta1, base1 - delta1], dim=0)  # (3B, 2*M)
        gate1, up1 = gu1_all.chunk(2, dim=-1)
        act1_all = situ_glu(gate1, up1)
        act1_0, act1_pair = act1_all[:b], act1_all[b:]

        # Down 1
        d1_mu = mu[self.sl_d1].view(h, m)
        h1_0 = F.linear(act1_0, d1_mu)
        h1_pair = _lin_lowrank(act1_pair, self.sl_d1, h, m, z_pair)

        # Gate/Up 2
        gu2_mu = mu[self.sl_gu2].view(2 * m, h)
        gu2_0 = F.linear(h1_0, gu2_mu)
        gu2_pair = _lin_lowrank(h1_pair, self.sl_gu2, 2 * m, h, z_pair)
        gate2, up2 = torch.cat([gu2_0, gu2_pair], dim=0).chunk(2, dim=-1)
        act2_all = situ_glu(gate2, up2)
        act2_0, act2_pair = act2_all[:b], act2_all[b:]

        # Down 2
        d2_mu = mu[self.sl_d2].view(h, m)
        h2_0 = F.linear(act2_0, d2_mu)
        h2_pair = _lin_lowrank(act2_pair, self.sl_d2, h, m, z_pair)

        # Readout 3 + bias
        w3_mu = mu[self.sl_w3].view(a, h)
        b3_mu = mu[self.sl_b3]
        b3_u = u_mat[self.sl_b3]  # (A, d_z)
        u_0 = F.linear(h2_0, w3_mu, b3_mu)
        u_pair = _lin_lowrank(h2_pair, self.sl_w3, a, h, z_pair) + b3_mu + (z_pair @ b3_u.T)
        out_all = apply_output_bound(torch.cat([u_0, u_pair], dim=0), output_bound)
        return out_all[:b], out_all[b:]


class SiTUGLUHostPolicy:
    """Zero-GPU-sync NumPy CPU mirror holding (num_envs, P) active episode weights W_env."""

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

        # Persistent per-env epistemic latent (E1) and mode assignment (E2)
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
        """Draw initial episode z_e (for E1 envs 1..N-1) and populate w_env."""
        if self.mode == "e1":
            self.z_env[0] = 0.0
            if self.num_envs > 1:
                self.z_env[1:] = rng.standard_normal((self.num_envs - 1, self.d_z)).astype(np.float32)
        self._rebuild_w_env()

    def on_episode_reset(self, env_idx: int, rng: np.random.Generator) -> None:
        """Resample episode-coherent epistemic weight on episode boundary (zero GPU sync)."""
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
        """Pull latest device policy weights once per rollout and update active W_env."""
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
            # w_env[0] uses z=0 (exact mu_np); explorers keep their episode z_env[e]
            self.w_env[...] = self.mu_np[None, :] + self.z_env @ self.u_np.T
        else:
            self.w_env[...] = self.w_modes_np[self.env_modes]

    def exploiter_weights(self) -> np.ndarray:
        return self.mu_np if self.mode in ("bp_ctrl", "e1") else self.w_modes_np[0]

    def forward_single(self, x: np.ndarray, w_flat: np.ndarray | None = None) -> np.ndarray:
        """(N, S) with shared flat weight (P,) -> (N, A) float32."""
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
        """(N, S) with per-env weights (N, P) -> (N, A) float32."""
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

        gu1_out = np.matmul(x_f32[:, None, :], np.swapaxes(gu1, 1, 2))  # (N, 1, 2*M)
        h1 = np.matmul(situ_glu_np(gu1_out[:, :, :m], gu1_out[:, :, m:]), np.swapaxes(d1, 1, 2))
        gu2_out = np.matmul(h1, np.swapaxes(gu2, 1, 2))
        h2 = np.matmul(situ_glu_np(gu2_out[:, :, :m], gu2_out[:, :, m:]), np.swapaxes(d2, 1, 2))
        u = np.matmul(h2, np.swapaxes(w3, 1, 2))[:, 0, :] + b3
        return np.ascontiguousarray(apply_output_bound_np(u, self.output_bound), dtype=np.float32)

    def act_rollout(self, x: np.ndarray, rng: np.random.Generator, exploration_noise: float) -> np.ndarray:
        """Zero-sync host rollout action selection for all three modes."""
        if self.mode == "bp_ctrl":
            mu_act = self.forward_single(x, self.mu_np)
            if exploration_noise > 0.0:
                noise = rng.standard_normal(mu_act.shape).astype(np.float32) * exploration_noise
                return np.ascontiguousarray(np.clip(mu_act + noise, -1.0, 1.0), dtype=np.float32)
            return mu_act
        # E1 & E2: 100% deterministic weight-space exploration, ZERO action noise!
        return self.forward_per_env(x)


# ---------------------------------------------------------------------------
# Critic: Pure Twin-Q (K=2) TD7 SALE + Zero-Mean Multiplicative Bilinear Epinet
# ---------------------------------------------------------------------------


class SALEEncoder(nn.Module):
    """Exact TD7 SALE state / state-action encoder."""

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
    """K independent nn.Linear layers applied to (K, B, in) via one baddbmm."""

    def __init__(self, members: int, in_features: int, out_features: int):
        super().__init__()
        bound = in_features**-0.5
        self.weight = nn.Parameter(torch.empty(members, in_features, out_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(members, 1, out_features).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class TwinQCritic(nn.Module):
    """Fused Twin-Q TD7 SALE critic returning both Q-values (B, 2) and mean penultimate feature (B, H)."""

    def __init__(self, obs_dim: int, act_dim: int, zs_dim: int = 256, hdim: int = 256):
        super().__init__()
        self.hdim = int(hdim)
        self.q0 = nn.Linear(obs_dim + act_dim, 2 * hdim)
        self.q1 = EnsembleLinear(2, 2 * zs_dim + hdim, hdim)
        self.q2 = EnsembleLinear(2, hdim, hdim)
        self.q3 = EnsembleLinear(2, hdim, 1)
        bound = (obs_dim + act_dim) ** -0.5
        nn.init.uniform_(self.q0.weight, -bound, bound)
        nn.init.uniform_(self.q0.bias, -bound, bound)

    def forward_with_feat(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = x.shape[0]
        h = avg_l1_norm(self.q0(torch.cat([x, a], dim=-1)).view(batch, 2, self.hdim)).transpose(0, 1)
        embeddings = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h = F.elu(self.q1(torch.cat([h, embeddings], dim=-1)))
        h = F.elu(self.q2(h))  # (2, B, hdim)
        q = self.q3(h).squeeze(-1).transpose(0, 1)  # (B, 2)
        phi_feat = h.mean(dim=0)  # (B, hdim)
        return q, phi_feat

    def forward(self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        return self.forward_with_feat(x, a, zsa, zs)[0]


class BilinearPrior(nn.Module):
    """Frozen zero-mean, unit-norm multiplicative bilinear prior p_prior(x, a) -> R^{d_z}.

    hs = tanh(LN(ws1(x / sqrt(obs_dim))))
    ha = tanh(LN(wa1(a / sqrt(act_dim))))
    p(x, a) = out(hs * ha) - mean_shift
    Because state and action features interact multiplicatively, fitting f_learn on (x_warm, a_ood)
    cannot zero-shot cancel p(x_gait, a_ood).
    """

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

    def _raw(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        hs = torch.tanh(self.lns(self.ws1(x * self._s_scale)))
        ha = torch.tanh(self.lna(self.wa1(a * self._a_scale)))
        return self.out(hs * ha)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self._raw(x, a) - self.mean_shift


class LearnEpinetMLP(nn.Module):
    """Learnable epinet residual f_learn(feat) -> R^{d_z} with zero-initialized readout."""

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
    """Decoupled epistemic vector g(x, a) = f_learn(feat) + p_prior(x, a).

    When use_phi=False (default): feat = [x, a] (stationary inputs, zero critic-feature drift).
    When use_phi=True:            feat = [sg(phi_feat), x, a].
    """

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
            # Stop-gradient on phi_feat guarantees strict isolation between epinet and critic/encoder.
            feat = torch.cat([phi_feat.detach(), x, a], dim=-1)
        else:
            feat = torch.cat([x, a], dim=-1)
        return self.f_learn(feat) + self.prior(x, a)


# ---------------------------------------------------------------------------
# GPU LAP Replay Buffer (Raw Obs Only; Zero Bootstrap Noise Storage)
# ---------------------------------------------------------------------------


class GPULAPReplayBuffer:
    """Device-resident TD7 LAP replay storing raw obs transitions."""

    def __init__(self, capacity: int, raw_obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.raw_obs_dim = int(raw_obs_dim)
        self.act_dim = int(act_dim)
        self.device = device
        # Row layout: [s_raw | a | s_next_raw | reward | not_done]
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
        """LAP prioritized sampling with zero host sync (CUDA-graph safe)."""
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
# Epinet-Belief Agent (bp_ctrl, e1, e2 + CUDA-Graphed Block Trainer)
# ---------------------------------------------------------------------------


class EpinetBeliefAgent:
    """Unified TD7 SALE + BilinearEpinet v2 + SiTU-GLU agent supporting bp_ctrl, e1, and e2."""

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

        # Fused optimizers (capturable=True configured by capture_steps)
        adam_kw = dict(fused=True)
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr, **adam_kw)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr, **adam_kw)
        self.actor_optimizer = torch.optim.Adam(self.actor_params, lr=args.actor_lr, **adam_kw)
        self.epinet_optimizer = torch.optim.AdamW(
            self.epinet.f_learn.parameters(),
            lr=args.epinet_lr,
            weight_decay=args.epinet_weight_decay,
            **adam_kw,
        )

        # Hard-update parameter pairs in exact TD7 order (target before fixed)
        self._hard_updates = [
            (list(self.critic_target.parameters()), list(self.critic.parameters())),
            (list(self.fixed_encoder_target.parameters()), list(self.fixed_encoder.parameters())),
            (list(self.fixed_encoder.parameters()), list(self.encoder.parameters())),
            (list(self.epinet_target.f_learn.parameters()), list(self.epinet.f_learn.parameters())),
        ]

        # Replay buffer & device normalization buffers (read inside CUDA graphs)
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

        # Persistent metric slots updated in-place by training steps (zero host syncs)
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

        # Compile hot loss kernels (triton.cudagraphs=False so outer capture_steps owns graphs)
        if args.compile:
            def maybe_compile(fn):
                return torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        else:
            def maybe_compile(fn):
                return fn

        self._encoder_loss = maybe_compile(self._encoder_loss_fn)
        self._precompute_targets = maybe_compile(self._precompute_targets_fn)
        self._critic_online_loss = maybe_compile(self._critic_online_loss_fn)
        self._epinet_loss = maybe_compile(self._epinet_loss_fn)
        self._actor_loss = maybe_compile(self._actor_loss_fn)

        # Parallel stream + fork/join events for overlapping independent SALE encoder updates inside CUDA graphs
        self._enc_stream = torch.cuda.Stream(device=device)
        self._enc_fork_evt = torch.cuda.Event()
        self._enc_join_evt = torch.cuda.Event()

        # Build step closures & capture CUDA graphs
        self.graph_block_size = max(1, int(args.graph_block_size))
        if self.graph_block_size % args.policy_freq != 0:
            raise ValueError(
                f"graph_block_size ({self.graph_block_size}) must be a multiple of policy_freq ({args.policy_freq})"
            )
        self._step_critic = self._make_single_step(update_actor=False)
        self._step_both = self._make_single_step(update_actor=True)
        self._step_block = self._make_block_step(self.graph_block_size)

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
            self._replay_window = ReplayWindow(depth=2)
        else:
            self._graphs = None
            self._replay_window = None

    def _build_e2_directions(self, n_exp: int, d_z: int, device: torch.device) -> torch.Tensor:
        """Orthogonal unit vectors scaled by log-spaced radii r_k * sqrt(d_z).

        With E(x, a, z) = (alpha / sqrt(d_z)) * (g . z), row k yields exact max magnitude
        r_k * alpha * ||g|| with r_k log-spaced in [e2_radius_min, e2_radius_max].
        """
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

    # ---- Losses -----------------------------------------------------------

    def _encoder_loss_fn(self, x: torch.Tensor, a: torch.Tensor, x_next: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            next_zs = self.encoder.zs(x_next)
        pred_zs = self.encoder.zsa(self.encoder.zs(x), a)
        return F.mse_loss(pred_zs, next_zs)

    @torch.no_grad()
    def _precompute_targets_fn(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        x_next: torch.Tensor,
        r: torch.Tensor,
        not_done: torch.Tensor,
        noise: torch.Tensor,
        min_target: torch.Tensor,
        max_target: torch.Tensor,
    ):
        """Frozen target networks evaluated once per batch/block (100% read-only between hard updates)."""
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
        else:
            y_g = torch.zeros(x.shape[0], args.d_z, device=x.device, dtype=x.dtype)

        return q_targ, fixed_zs, fixed_zsa, y_g, q_targ.max(), q_targ.min()

    def _critic_online_loss_fn(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        fixed_zsa: torch.Tensor,
        fixed_zs: torch.Tensor,
        q_targ: torch.Tensor,
    ):
        q_curr, phi_curr = self.critic.forward_with_feat(x, a, fixed_zsa, fixed_zs)
        td = (q_curr - q_targ).abs()
        critic_loss = lap_huber(td, self.args.min_priority)
        return critic_loss, td.detach(), q_curr.detach().mean(), phi_curr.detach()

    def _epinet_loss_fn(
        self, x: torch.Tensor, a: torch.Tensor, phi_detached: torch.Tensor, y_g: torch.Tensor
    ) -> torch.Tensor:
        g_curr = self.epinet(x, a, phi_detached)
        return F.mse_loss(g_curr, y_g)

    def _actor_loss_fn(
        self,
        x: torch.Tensor,
        fixed_zs: torch.Tensor,
        z_draw: torch.Tensor,
        alpha: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        args = self.args
        zero_jump = torch.zeros((), device=x.device, dtype=x.dtype)

        if self.mode == "bp_ctrl":
            a_0 = self.layout.forward_single(x, self.mu, args.output_bound)
            zsa_0 = self.fixed_encoder.zsa(fixed_zs, a_0)
            q_0, _ = self.critic.forward_with_feat(x, a_0, zsa_0, fixed_zs)
            return -q_0.mean(), zero_jump

        if self.mode == "e1":
            b = x.shape[0]
            # Exact factored low-rank dense GEMMs for anchor + antithetic (+z, -z), then ONE (3B) critic+epinet pass!
            a_0, a_pair = self.layout.forward_antithetic_lowrank(x, self.mu, self.U, z_draw, args.output_bound)
            a_all = torch.cat([a_0, a_pair], dim=0)            # (3B, A)
            x_all = x.repeat(3, 1)                             # (3B, obs_dim)
            zs_all = fixed_zs.repeat(3, 1)                     # (3B, zs_dim)

            zsa_all = self.fixed_encoder.zsa(zs_all, a_all)
            q_all, phi_all = self.critic.forward_with_feat(x_all, a_all, zsa_all, zs_all)
            g_all = self.epinet(x_all, a_all, phi_all)

            q_bar_all = q_all.mean(dim=1)
            q_0_bar, q_pair_bar = q_bar_all[:b], q_bar_all[b:]
            g_0, g_pair = g_all[:b], g_all[b:]
            z_pair = torch.cat([z_draw, -z_draw], dim=0)

            # Dimension-invariant E(x, a, z) = (alpha / sqrt(d_z)) * (g . z)
            j_0 = (q_0_bar - self.beta_lcb * alpha * safe_l2_norm(g_0, dim=-1)).mean()
            j_z = (q_pair_bar + (alpha * self._inv_sqrt_dz) * (g_pair * z_pair).sum(dim=-1)).mean()
            prior_pen = 0.5 * (args.lambda_u_rel * alpha) * self.U.square().sum()
            return -(0.5 * j_0 + 0.5 * j_z) + prior_pen, zero_jump

        # Mode e2: K coherent modes in ONE batched pass + in-support Q_LCB non-local jump.
        k = args.num_modes
        b = x.shape[0]
        a_all = self.layout.forward_batched(x, self.W_modes, args.output_bound)  # (K, B, A)
        x_rep = x.unsqueeze(0).expand(k, b, -1).reshape(k * b, -1)
        zs_rep = fixed_zs.unsqueeze(0).expand(k, b, -1).reshape(k * b, -1)
        a_flat = a_all.reshape(k * b, -1)

        zsa_flat = self.fixed_encoder.zsa(zs_rep, a_flat)
        q_twin_flat, phi_flat = self.critic.forward_with_feat(x_rep, a_flat, zsa_flat, zs_rep)
        g_flat = self.epinet(x_rep, a_flat, phi_flat)

        q_twin = q_twin_flat.view(k, b, 2)
        q_bar = q_twin.mean(dim=-1)          # (K, B)
        q_min = q_twin.min(dim=-1)[0]        # (K, B)
        g = g_flat.view(k, b, args.d_z)      # (K, B, d_z)
        g_norm = safe_l2_norm(g, dim=-1)     # (K, B)

        # Explorers k = 1..K-1 maximize Q_bar + (alpha / sqrt(d_z)) * (g . Z_exp[k-1]).
        epi_bonus = (alpha * self._inv_sqrt_dz) * (g[1:] * self.Z_exp.unsqueeze(1)).sum(dim=-1)
        loss_exp = -(q_bar[1:] + epi_bonus).mean(dim=1).sum()

        # Exploiter k = 0 maximizes Q_LCB plus Q_LCB-gain-weighted in-support distillation.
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

    # ---- Step Closures & Graph Execution ----------------------------------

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

    def _online_step_from_targets(
        self,
        ind: torch.Tensor,
        x: torch.Tensor,
        a: torch.Tensor,
        fixed_zs: torch.Tensor,
        fixed_zsa: torch.Tensor,
        q_targ: torch.Tensor,
        y_g: torch.Tensor,
        update_actor: bool,
        record_metrics: bool,
    ) -> None:
        args, device = self.args, self.device

        # 1. Twin-Q Critic online step
        self.critic_optimizer.zero_grad(set_to_none=False)
        critic_loss, td, q_mean, phi_detached = self._critic_online_loss(x, a, fixed_zsa, fixed_zs, q_targ)
        critic_loss.backward()
        self.critic_optimizer.step()

        # 2. Decoupled Bilinear Epinet step (strictly isolated from critic/encoder)
        if self.trains_epinet:
            self.epinet_optimizer.zero_grad(set_to_none=False)
            epinet_loss = self._epinet_loss(x, a, phi_detached, y_g)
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

        # 3. Delayed Actor step (backprop into actor_params only; critic/epinet grads untouched)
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

    def _one_step_impl(self, update_actor: bool) -> None:
        args, device = self.args, self.device
        ind, batch = self.replay.sample_graph_safe(args.batch_size)
        s_raw, a, s_next_raw, r, not_done = self.replay.split(batch)
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
        noise = torch.randn(args.batch_size, self.act_dim, device=device)

        q_targ, fixed_zs, fixed_zsa, y_g, qt_max, qt_min = self._precompute_targets(
            x, a, x_next, r, not_done, noise, self.min_target, self.max_target
        )
        with torch.no_grad():
            torch.maximum(self.running_max, qt_max, out=self.running_max)
            torch.minimum(self.running_min, qt_min, out=self.running_min)

        self.encoder_optimizer.zero_grad(set_to_none=False)
        enc_loss = self._encoder_loss(x, a, x_next)
        enc_loss.backward()
        self.encoder_optimizer.step()
        self.metrics[0].copy_(enc_loss.detach())

        self._online_step_from_targets(ind, x, a, fixed_zs, fixed_zsa, q_targ, y_g, update_actor, record_metrics=True)

    def _make_single_step(self, update_actor: bool):
        def step():
            self._one_step_impl(update_actor=update_actor)
        return step

    def _make_block_step(self, block_size: int):
        args, device = self.args, self.device
        b = args.batch_size
        policy_freq = args.policy_freq
        total_b = block_size * b

        def step():
            # 1. Sample all block_size minibatches with ONE cumsum+searchsorted and precompute all
            #    frozen targets (fixed_encoder, target critic/actor/epinet) in ONE large batched pass.
            ind_all, batch_all = self.replay.sample_graph_safe(total_b)
            s_raw, a_all, s_next_raw, r_all, nd_all = self.replay.split(batch_all)
            x_all = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
            x_next_all = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
            noise_all = torch.randn(total_b, self.act_dim, device=device)

            q_targ_all, fixed_zs_all, fixed_zsa_all, y_g_all, qt_max, qt_min = self._precompute_targets(
                x_all, a_all, x_next_all, r_all, nd_all, noise_all, self.min_target, self.max_target
            )
            with torch.no_grad():
                torch.maximum(self.running_max, qt_max, out=self.running_max)
                torch.minimum(self.running_min, qt_min, out=self.running_min)

            # 2. Fork independent SALE encoder updates onto _enc_stream to overlap in hardware
            #    with online critic + epinet + actor updates (zero data dependency between hard updates).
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

            # 3. Online critic + epinet + delayed actor steps on main stream
            for i in range(block_size):
                sl = slice(i * b, (i + 1) * b)
                do_actor = ((i + 1) % policy_freq == 0)
                record = (i == block_size - 1)
                self._online_step_from_targets(
                    ind_all[sl],
                    x_all[sl],
                    a_all[sl],
                    fixed_zs_all[sl],
                    fixed_zsa_all[sl],
                    q_targ_all[sl],
                    y_g_all[sl],
                    update_actor=do_actor,
                    record_metrics=record,
                )

            # Join encoder stream before exiting capture/replay; keep shared inputs alive past join.
            cur.wait_event(self._enc_join_evt)
            del x_all, a_all, x_next_all

        return step

    @torch.no_grad()
    def hard_update(self) -> None:
        for dst, src in self._hard_updates:
            torch._foreach_copy_(dst, src)
        self.actor_target_w.copy_(self.exploiter_weight_tensor().detach())
        self.replay.max_priority.copy_(self.replay.priority.max().clamp_min(1.0))
        self.max_target.copy_(self.running_max)
        self.min_target.copy_(self.running_min)
        q_abs_max = torch.maximum(self.max_target.abs(), self.min_target.abs())
        q_span = torch.maximum(self.max_target - self.min_target, 0.25 * q_abs_max).clamp_min(10.0)
        self.alpha_scale.copy_(self.args.alpha_coef * q_span)

    def run_updates(self, num_updates: int) -> None:
        """Execute num_updates critic steps using block CUDA graphs when aligned."""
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
                    self._replay_window.replay(self._graphs[2])
                else:
                    self._step_block()
                self.training_steps += bs
                remaining -= bs
            else:
                self.training_steps += 1
                do_actor = (self.training_steps % pf == 0)
                if self._graphs is not None:
                    self._replay_window.replay(self._graphs[int(do_actor)])
                else:
                    (self._step_both if do_actor else self._step_critic)()
                remaining -= 1
            if self.training_steps % rate == 0:
                self.hard_update()

    # ---- Diagnostics & Checkpointing --------------------------------------

    @torch.no_grad()
    def compute_prefit_ev(
        self,
        s_raw: torch.Tensor,
        actions: torch.Tensor,
        s_next_raw: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
    ) -> torch.Tensor:
        """Prefit TD explained variance on fresh rollout transitions before updating critic."""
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
    def compute_diagnostics(self, num_states: int = 256, num_z_probes: int = 64) -> dict[str, torch.Tensor]:
        """Full anti-delusion epinet & action-covariance emergence diagnostics."""
        args, device = self.args, self.device
        n = min(num_states, max(1, self.replay.size))
        idx = torch.randint(0, max(1, self.replay.size), (n,), device=device)
        batch = self.replay.storage.index_select(0, idx)
        s_raw, a_id, _, _, _ = self.replay.split(batch)
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)

        # Exploiter policy actions & saturation fraction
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

        # Anti-delusion epinet telemetry: ID, DC, uniform OOD, opposite-action OOD, state OOD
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
            w_probe = self.mu.unsqueeze(0) + z_probe @ self.U.T  # (M, P)
            a_samples = self.layout.forward_batched(x, w_probe, args.output_bound)  # (M, N, A)
            out["belief/u_norm"] = self.U.norm()
            out.update(_action_covariance_diagnostics(a_samples))
        elif self.mode == "e2":
            a_all = self.layout.forward_batched(x, self.W_modes, args.output_bound)  # (K, N, A)
            out.update(_action_covariance_diagnostics(a_all))
            out["belief/mode_spread"] = (a_all[1:] - a_all[0:1]).norm(dim=-1).mean()
            # Re-evaluate jump_frac cleanly on diagnostic batch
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
            "encoder": {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()},
            "fixed_encoder": {k: v.detach().cpu() for k, v in self.fixed_encoder.state_dict().items()},
            "fixed_encoder_target": {k: v.detach().cpu() for k, v in self.fixed_encoder_target.state_dict().items()},
            "critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()},
            "critic_target": {k: v.detach().cpu() for k, v in self.critic_target.state_dict().items()},
            "epinet": {k: v.detach().cpu() for k, v in self.epinet.state_dict().items()},
            "epinet_target_f_learn": {k: v.detach().cpu() for k, v in self.epinet_target.f_learn.state_dict().items()},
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
        self.critic.load_state_dict({k: v.to(self.device) for k, v in ckpt["critic"].items()})
        self.critic_target.load_state_dict({k: v.to(self.device) for k, v in ckpt["critic_target"].items()})
        self.epinet.load_state_dict({k: v.to(self.device) for k, v in ckpt["epinet"].items()})
        self.epinet_target.f_learn.load_state_dict(
            {k: v.to(self.device) for k, v in ckpt["epinet_target_f_learn"].items()}
        )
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
    """Compute act_std, offdiag_corr_mean, offdiag_corr_p90, and corr_eig_ratio from (M, N, A)."""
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
    centered = a_samples - a_samples.mean(dim=0, keepdim=True)  # (M, N, A)
    cov = torch.einsum("mni,mnj->nij", centered, centered) / max(m - 1, 1)  # (N, A, A)
    diag = cov.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
    inv_std = diag.rsqrt()
    corr = (cov * inv_std.unsqueeze(-1) * inv_std.unsqueeze(-2)).clamp(-1.0, 1.0)

    off_mask = ~torch.eye(act_dim, dtype=torch.bool, device=device)
    off_abs = corr[:, off_mask].abs()  # (N, A*(A-1))
    offdiag_mean = off_abs.mean()
    offdiag_p90 = torch.quantile(off_abs.reshape(-1), 0.90)

    # Regularize diagonal slightly so eigenvalue ratio stays finite even on degenerate dims.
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
# Batched Lockstep Deterministic Evaluation & Checkpointing
# ---------------------------------------------------------------------------


def evaluate(
    host_policy: SiTUGLUHostPolicy,
    obs_norm: TrackingPooledObsNorm,
    eval_envs: list[gym.Env],
    obs_lift: str,
    action_mid: np.ndarray,
    action_half: np.ndarray,
    eval_seed: int,
) -> tuple[float, float]:
    """Deterministic z=0 / W_0 evaluation under frozen obs_norm (lockstep CPU rollout)."""
    n_eval = len(eval_envs)
    states = np.stack(
        [env.reset(seed=eval_seed + i)[0] for i, env in enumerate(eval_envs)]
    ).astype(np.float32)
    returns = np.zeros(n_eval, dtype=np.float64)
    lengths = np.zeros(n_eval, dtype=np.int64)
    active = np.ones(n_eval, dtype=bool)
    w0 = host_policy.exploiter_weights()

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
        raise RuntimeError("CUDA is required for epinet_belief_v2")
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

        eval_envs = [make_raw_continuous_env(args.env_id, i, False, "")() for i in range(args.eval_eps)]
        for ev in eval_envs:
            resources.callback(ev.close)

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

            # Upload rollout once & append to GPU LAP replay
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

            # Periodic logging (single device-to-host sync via gather_metrics)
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

            # Periodic clean deterministic evaluation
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

            # Periodic / signal checkpointing
            ckpt_due = args.checkpoint_interval > 0 and global_step >= next_ckpt_step
            if args.save_model and (ckpt_due or stopping["signal"] is not None):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, iteration), tag)
                summary["checkpoints"].append(str(path))
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        # Final checkpoint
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
