"""NeuronGraphOpt-v1: K=1 Zero-EMA Bayesian Critic + Online Learned Update Operator (U_psi).

Key ideas & novelty:
- Strictly K=1 Zero-EMA Bayesian Kalman critic (K1ZeroEMAKalmanCritic) with zero Twin-Q,
  zero ensembles, zero V(s) head, zero Polyak targets, zero Adam/AdamW, and zero EMAs anywhere.
- Breaks the 6D dQ/da bottleneck via V(s)-cancelled critic action-effect cross-covariance
  (C_node_critic = zscore(node_acts)^T @ rms_norm(phi(s, pi(s)) - phi(s, a_data))) projected
  through learned P_c inside a 2-layer Pre-RMSNorm SiLU-GLU Cross-Layer Neuron-Graph Transformer
  (d_model=48, ~46k params) over all 237 actor nodes + 8 FIFO realized-outcome history tokens.
- Dual-path factored weight synthesis: Path 1 cold-start-safe per-neuron row/col braking &
  5-channel gradient mixing (G_Q, G_U, G_safe, 4-chunk G_snr, Delta_prev), Path 2 true
  non-gradient rank-4 cross-layer leaps (U_m @ V_m^T), plus global brake gate.
- Online reality-grounded meta-learning over parallel 16-env x 16-step MuJoCo waves scored by
  base-bootstrapped realized H-step advantage Y_safe, distilled over an 8-wave FIFO meta-buffer
  with exact unbiased cross-wave James-Stein SNR gating and 5-iter Newton-Schulz orthogonalized
  steepest descent (EMA-free Muon). Strictly 1 actor forward pass during acting and evaluation.

Hypothesis:
- Learning U_psi online from real-physics wave outcomes enables proactive OOD-cliff braking,
  non-gradient cross-layer leaps, and faster/higher HalfCheetah-v4 returns than frozen-psi
  control (bng_v9_k1_zeroema_ctrl vs bng_v10_ngo_v1) without any EMA or critic ensemble.
"""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import random
import signal
import time
from typing import Any, Literal

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad_and_value, vjp, vmap
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.ngo.k1_zeroema_critic_v1 import (
    K1CriticConfig,
    K1PureQCritic,
    K1ZeroEMAKalmanCritic,
    rms_norm_inv,
)
from cleanrl.ngo.k1_zeroema_muon_critic_v1 import (
    K1MuonCriticConfig,
    K1ZeroEMAMuonCritic,
    functional_clean_q,
    zeropower_via_newtonschulz5_bf16,
)
from cleanrl.shared.host_actor import SITU_GLU_MEAN_SQUARE, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm

try:
    IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
except OSError:
    IMPLEMENTATION_SHA256 = "unknown"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Args:
    exp_name: str = "bng_v10_ngo_v1"
    """experiment name (e.g. bng_v9_k1_zeroema_ctrl or bng_v10_ngo_v1)"""
    seed: int = 1
    """random seed"""
    env_id: str = "HalfCheetah-v4"
    """Gymnasium MuJoCo environment id"""
    total_timesteps: int = 8_000_000
    """total environment transitions (including phase warmup)"""
    num_envs: int = 32
    """parallel environments (candidate wave width E)"""
    wave_horizon: int = 32
    """real-physics wave horizon H (1,024 transitions/wave at 32x32)"""
    env_threads: int = 4
    """native MuJoCo worker threads"""
    env_backend: Literal["native", "threaded", "sync"] = "native"
    """vector env backend"""
    stagger_phases: bool = True
    """run one unrecorded stochastic horizon to stagger episode ages"""
    capture_video: bool = False
    """record video of env 0 (forces sync backend)"""
    run_dir: str = ""
    """optional explicit run output directory (default runs/{env}__{exp}__{seed}__{ts})"""

    # Actor & Observation Normalization
    obs_lift: Literal["none", "perdim_fourier"] = "none"
    """optional periodic lift appending [sin(x_raw), cos(x_raw)]"""
    actor_hidden_dim: int = 64
    """SiTU-GLU actor trunk width H (m = 43 -> P = 12,860 for HalfCheetah)"""
    readout_init_gain: float = 0.01
    """orthogonal gain for actor readout w3"""

    # K=1 Zero-EMA Bayesian Critic
    critic_type: Literal["muon_lip", "kalman_v1"] = "muon_lip"
    """K=1 Zero-EMA critic backend ('muon_lip': Muon+Lipschitz+Riccati-Bayes, 'kalman_v1': full-trunk Kalman)"""
    critic_hidden_dim: int = 256
    """K=1 Pure-Q critic hidden dimension"""
    critic_situglu_dim: int = 256
    """K1PureQCritic SiTU-GLU dimension (used by kalman_v1)"""
    critic_trunk_rank: int = 64
    """K1ZeroEMAKalmanCritic low-rank trunk curvature rank (used by kalman_v1)"""
    gamma: float = 0.99
    """discount factor"""
    beta_lcb: float = 0.25
    """critic Bellman LCB conservatism multiplier"""
    beta_score: float = 0.0
    """post-reality Delta_Q_post scoring LCB multiplier (0.0 avoids no-op home-field freeze)"""
    critic_hard_copy_every: int = 64
    """zero-EMA periodic hard-copy target snapshot interval for muon_lip (TD7-style, 2 waves at U=32)"""
    critic_muon_lr: float = 3.0e-3
    """memoryless Newton-Schulz Muon step size for critic trunk"""
    critic_q3_eta: float = 0.08
    """exact Lipschitz-normalized readout step size for critic q3 (Lipschitz stability limit = 2.0)"""
    critic_prior_var_phi: float = 4.0
    """feature-space Riccati-Bayesian prior variance for sigma_Q"""
    critic_riccati_drift_frac: float = 1e-3
    """zero-EMA state-space Riccati covariance predict rate per update"""
    critic_belief_every: int = 64
    """update FP64 feature-space precision M_phi every N critic updates (accumulates all F_gram with zero data loss)"""
    critic_ns_steps: int = 3
    """Newton-Schulz iterations for critic Muon (3-iter BF16 = 0.26 ms/upd)"""
    compile_fast: bool = True
    """compile & CUDA-graph critic wave block, u_psi inference, and batched vmap(grad) meta-update"""
    prior_var_head: float = 100.0
    """Kalman prior variance on critic head (kalman_v1)"""
    prior_var_trunk: float = 0.25
    """Kalman prior variance on critic trunk (kalman_v1)"""
    q_max: float = 1e-2
    """Kalman process noise cap (kalman_v1)"""
    nu_student: float = 5.0
    """Student-t observation degrees of freedom"""
    bocpd_hazard: float = 1e-3
    """BOCPD changepoint hazard rate"""
    action_rank_weight: float = 0.02
    """conditional action-rank auxiliary loss weight"""
    lyapunov_guard: bool = False
    """optional critic Lyapunov guard (kalman_v1)"""
    drop_conservative: bool = True
    """conservative drop behavior in K1 critic (kalman_v1)"""

    # Replay & Wave Schedule
    buffer_size: int = 200_000
    """GPU uniform replay buffer capacity (keeps N-step targets fresh & on-manifold at high SPS)"""
    learning_starts: int = 10_000
    """recorded random transitions before wave learning starts"""
    n_step: int = 5
    """in-wave N-step Bellman return horizon (5x faster Bellman contraction at high SPS; 1 = standard 1-step TD)"""
    critic_updates_per_wave: int = 32
    """K1 critic updates per wave (at B=1024 -> 32,768 transition-updates/wave, RR=32, CUDA-graphed)"""
    critic_batch_size: int = 1024
    """minibatch size per K1 critic update (RTX 5090 latency-bound up to B=1024)"""
    critic_fresh_frac: float = 0.25
    """fraction of critic minibatch drawn from the latest wave transitions (grounds Delta_Q_post in current wave!)"""
    action_rank_every: int = 16
    """apply conditional action-rank auxiliary loss every N critic updates (single-step mode)"""
    score_batch_size: int = 64
    """paired state batch size for zero-state-noise post-reality Delta_Q_post scoring"""
    context_batch_size: int = 256
    """replay batch size B for extract_operator_context (divisible by 4)"""

    # NeuronGraphOpt (U_psi) & Online Meta-Optimization
    freeze_psi: bool = False
    """Control A (--freeze-psi) vs Treatment (--no-freeze-psi)"""
    d_model: int = 48
    """NeuronGraphOpt Transformer width"""
    n_heads: int = 4
    """NeuronGraphOpt attention heads"""
    ffn_m: int = 32
    """NeuronGraphOpt SiLU-GLU FFN inner width"""
    leap_rank: int = 4
    """Path 2 low-rank cross-layer leap rank r"""
    z_dim: int = 8
    """proposal latent dimension"""
    hist_len: int = 8
    """FIFO outcome history token length L"""
    meta_window: int = 8
    """FIFO meta-buffer length K_win for unbiased cross-wave SNR gating"""
    inner_steps: int = 4
    """inner U_psi steps M used to form curved Delta_anchor per wave"""
    init_rel_step: float = 0.010
    """initial ||Delta_theta|| / ||theta|| per inner step (~0.04 composed over M=4 curved steps)"""
    max_rel_step: float = 0.25
    """hard NaN-safety ceiling ||Delta_theta|| <= max_rel_step * ||theta||"""
    z_prior_scale: float = 0.35
    """scale of structured zero-mean-in-z exploration basis (0 when z=0)"""
    leap_probe_scale: float = 0.35
    """relative scale of rank-2 non-gradient leap probes on candidates e=11..14"""
    distill_temp: float = 0.50
    """softmax temperature over positive-winner candidates for reality distillation target Delta_star"""
    commit_temp: float = 0.75
    """softmax temperature for positive-over-noop commit blend"""
    lambda_path: float = 0.0
    """weight on g_real-gated pathwise critic ascent L_path(Q_{k+1}) (0.0 = pure reality-grounded)"""
    lambda_prop: float = 0.25
    """weight on winning exploratory proposal distillation L_prop"""
    lambda_wd: float = 1e-3
    """L2 weight decay on U_psi residual heads"""
    psi_lr: float = 1e-3
    """EMA-free Muon step size for U_psi"""
    psi_lr_1d_mult: float = 0.25
    """relative step size multiplier for 1D parameters of U_psi"""

    # Evaluation, Logging & Checkpointing
    eval_freq: int = 100_000
    """deterministic anchor evaluation interval in env steps (0 disables)"""
    eval_eps: int = 10
    """episodes per deterministic evaluation"""
    log_interval_waves: int = 25
    """logging cadence in waves"""
    save_model: bool = True
    """save periodic and final checkpoints"""
    checkpoint_interval: int = 2_000_000
    """periodic checkpoint interval in env steps (0 = final/signal only)"""


# ---------------------------------------------------------------------------
# Projected-Box Clamp & Shared Primitives (ZERO tanh/ELU in operator/head)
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


def situ_glu_np(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Host-side exact NumPy mirror of cleanrl.shared.host_actor.situ_glu."""
    sig = 1.0 / (1.0 + np.exp(-np.clip(gate, -88.0, 88.0)))
    # Rational/hyperbolic exact match to cleanrl.shared.host_actor.situ_glu caps.
    g_q = np.clip(gate * 0.25, -20.0, 20.0)
    u_q = np.clip(up * 0.04, -20.0, 20.0)
    eg = np.exp(-2.0 * np.abs(g_q))
    eu = np.exp(-2.0 * np.abs(u_q))
    capped_gate = 4.0 * np.sign(g_q) * ((1.0 - eg) / (1.0 + eg))
    capped_up = 25.0 * np.sign(u_q) * ((1.0 - eu) / (1.0 + eu))
    return (capped_gate * sig) * capped_up


def rms_norm_unit(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Scale-invariant RMS normalization with floor clamping (exact degree-0)."""
    rms = x.square().mean(dim=-1, keepdim=True).clamp_min(eps).sqrt()
    return x / rms


def unit_norm_flat(x: torch.Tensor, eps: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (x / ||x||_2, ||x||_2) with exact degree-0 homogeneity above eps."""
    norm = x.norm(p=2)
    if norm.detach().item() <= eps:
        return torch.zeros_like(x), norm
    return x / norm, norm


def unit_norm_flat_nosync(x: torch.Tensor, eps: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor]:
    """Device-only zero-sync unit normalization: exact x / ||x|| when ||x|| > eps, else 0."""
    norm = x.square().sum().sqrt()
    inv = torch.where(norm > eps, norm.clamp_min(eps).reciprocal(), torch.zeros_like(norm))
    return x * inv, norm


# ---------------------------------------------------------------------------
# Exact Welford Observation Normalization (Zero-EMA) & Periodic Lift
# ---------------------------------------------------------------------------


class TrackingPooledObsNorm(PooledObsNorm):
    """Exact Welford running mean/variance (ZERO EMA) tracking pre-reset raw transitions."""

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
# SiTU-GLU Actor Layout (64x64, m=43, P=12,860, 8 tensors) & Node Graph
# ---------------------------------------------------------------------------


class SiTUGLUActorLayout:
    """Flat parameter layout and 6-group neuron graph for a 2-block SiTU-GLU actor."""

    MATRIX_NAMES: tuple[str, ...] = ("g1", "u1", "d1", "g2", "u2", "d2", "w3")
    ALL_NAMES: tuple[str, ...] = ("g1", "u1", "d1", "g2", "u2", "d2", "w3", "b3")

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

        # 6 node groups: V_0(obs), V_1(b1), V_2(h1), V_3(b2), V_4(h2), V_5(act)
        self.group_sizes: tuple[int, ...] = (s, m, h, m, h, a)
        self.num_nodes = sum(self.group_sizes)
        self.group_slices: list[slice] = []
        node_off = 0
        for sz in self.group_sizes:
            self.group_slices.append(slice(node_off, node_off + sz))
            node_off += sz

        # (out_group_idx, in_group_idx) for each of the 7 weight matrices
        self.matrix_groups: dict[str, tuple[int, int]] = {
            "g1": (1, 0),
            "u1": (1, 0),
            "d1": (2, 1),
            "g2": (3, 2),
            "u2": (3, 2),
            "d2": (4, 3),
            "w3": (5, 4),
        }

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
            [
                g1.reshape(-1),
                u1.reshape(-1),
                d1.reshape(-1),
                g2.reshape(-1),
                u2.reshape(-1),
                d2.reshape(-1),
                w3.reshape(-1),
                b3,
            ],
            dim=0,
        )

    def unpack(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        return {name: flat[..., self.slices[name]].view(*flat.shape[:-1], *self.shapes[name]) for name in self.names}

    def layer_rms(self, theta_flat: torch.Tensor) -> torch.Tensor:
        """Per-tensor RMS floored at natural muP scale 1/sqrt(fan_in) so near-zero init
        readouts (w3, b3) move at full natural step size from wave 1 while staying Q-affine invariant.
        """
        vals = []
        for name in self.names:
            t = theta_flat[self.slices[name]]
            r = t.square().mean().sqrt()
            shape = self.shapes[name]
            fan_in = shape[1] if len(shape) == 2 else self.hidden_dim
            mup_floor = 1.0 / math.sqrt(float(fan_in))
            vals.append(r.clamp_min(mup_floor))
        return torch.stack(vals, dim=0)

    def forward_single(self, x: torch.Tensor, theta_flat: torch.Tensor) -> torch.Tensor:
        s, h, m, a = self.obs_dim, self.hidden_dim, self.branch_hidden, self.act_dim
        gu1 = theta_flat[self.sl_gu1].view(2 * m, s)
        d1 = theta_flat[self.sl_d1].view(h, m)
        gu2 = theta_flat[self.sl_gu2].view(2 * m, h)
        d2 = theta_flat[self.sl_d2].view(h, m)
        w3 = theta_flat[self.sl_w3].view(a, h)
        b3 = theta_flat[self.sl_b3]

        gate1, up1 = F.linear(x, gu1).chunk(2, dim=-1)
        h1 = F.linear(situ_glu(gate1, up1), d1)
        gate2, up2 = F.linear(h1, gu2).chunk(2, dim=-1)
        h2 = F.linear(situ_glu(gate2, up2), d2)
        u_pre = F.linear(h2, w3, b3)
        return ProjectedBoxClamp.apply(u_pre)

    def forward_single_fast(self, x: torch.Tensor, theta_flat: torch.Tensor) -> torch.Tensor:
        """Pure-functional clamp actor forward for fullgraph CUDA-graphed target action evaluation."""
        s, h, m, a = self.obs_dim, self.hidden_dim, self.branch_hidden, self.act_dim
        gu1 = theta_flat[self.sl_gu1].view(2 * m, s)
        d1 = theta_flat[self.sl_d1].view(h, m)
        gu2 = theta_flat[self.sl_gu2].view(2 * m, h)
        d2 = theta_flat[self.sl_d2].view(h, m)
        w3 = theta_flat[self.sl_w3].view(a, h)
        b3 = theta_flat[self.sl_b3]

        gate1, up1 = F.linear(x, gu1).chunk(2, dim=-1)
        h1 = F.linear(situ_glu(gate1, up1), d1)
        gate2, up2 = F.linear(h1, gu2).chunk(2, dim=-1)
        h2 = F.linear(situ_glu(gate2, up2), d2)
        return F.linear(h2, w3, b3).clamp(-1.0, 1.0)

    @torch.no_grad()
    def forward_multi(self, x: torch.Tensor, theta_batch: torch.Tensor) -> torch.Tensor:
        """Evaluate E candidate parameter vectors on shared states x [B, S] -> [E, B, A]."""
        e = theta_batch.shape[0]
        s, h, m, a = self.obs_dim, self.hidden_dim, self.branch_hidden, self.act_dim
        gu1 = theta_batch[:, self.sl_gu1].view(e, 2 * m, s)
        d1 = theta_batch[:, self.sl_d1].view(e, h, m)
        gu2 = theta_batch[:, self.sl_gu2].view(e, 2 * m, h)
        d2 = theta_batch[:, self.sl_d2].view(e, h, m)
        w3 = theta_batch[:, self.sl_w3].view(e, a, h)
        b3 = theta_batch[:, self.sl_b3]

        xb = x.unsqueeze(0).expand(e, -1, -1)
        gu1_out = torch.bmm(xb, gu1.transpose(1, 2))
        gate1, up1 = gu1_out.chunk(2, dim=-1)
        h1 = torch.bmm(situ_glu(gate1, up1), d1.transpose(1, 2))
        gu2_out = torch.bmm(h1, gu2.transpose(1, 2))
        gate2, up2 = gu2_out.chunk(2, dim=-1)
        h2 = torch.bmm(situ_glu(gate2, up2), d2.transpose(1, 2))
        u_pre = torch.bmm(h2, w3.transpose(1, 2)) + b3.unsqueeze(1)
        return u_pre.clamp(-1.0, 1.0)


def forward_actor_with_nodes(
    layout: SiTUGLUActorLayout,
    x: torch.Tensor,
    theta_flat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Differentiable actor forward returning (a, u_pre, node_acts [B, N_nodes], gate_stats)."""
    s, h, m, a_dim = layout.obs_dim, layout.hidden_dim, layout.branch_hidden, layout.act_dim
    gu1 = theta_flat[layout.sl_gu1].view(2 * m, s)
    d1 = theta_flat[layout.sl_d1].view(h, m)
    gu2 = theta_flat[layout.sl_gu2].view(2 * m, h)
    d2 = theta_flat[layout.sl_d2].view(h, m)
    w3 = theta_flat[layout.sl_w3].view(a_dim, h)
    b3 = theta_flat[layout.sl_b3]

    gate1, up1 = F.linear(x, gu1).chunk(2, dim=-1)
    b1 = situ_glu(gate1, up1)
    h1 = F.linear(b1, d1)

    gate2, up2 = F.linear(h1, gu2).chunk(2, dim=-1)
    b2 = situ_glu(gate2, up2)
    h2 = F.linear(b2, d2)

    u_pre = F.linear(h2, w3, b3)
    a = ProjectedBoxClamp.apply(u_pre)

    # Exact 6 node groups: V_0(obs) -> V_1(b1) -> V_2(h1) -> V_3(b2) -> V_4(h2) -> V_5(actions)
    node_acts = torch.cat([x, b1, h1, b2, h2, a], dim=-1)
    gate_stats = {
        "gate1_sig": torch.sigmoid(gate1.detach()),
        "gate1_cap": (gate1.detach().abs() * 0.25).clamp_max(2.0),
        "up1_cap": (up1.detach().abs() * 0.04).clamp_max(2.0),
        "gate2_sig": torch.sigmoid(gate2.detach()),
        "gate2_cap": (gate2.detach().abs() * 0.25).clamp_max(2.0),
        "up2_cap": (up2.detach().abs() * 0.04).clamp_max(2.0),
        "act_sat": (u_pre.detach().abs() >= 1.0).float(),
    }
    return a, u_pre, node_acts, gate_stats


class NGOMultiEnvHostPolicy:
    """Zero-GPU-sync host rollout policy storing E independent candidate actors w_env[0..E-1].

    Strictly ONE actor forward pass per step during acting and deterministic evaluation.
    """

    def __init__(self, layout: SiTUGLUActorLayout, num_envs: int, device: torch.device):
        self.layout = layout
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        pinned = self.device.type == "cuda"
        self._cand_host = torch.empty((self.num_envs, layout.total_params), dtype=torch.float32, pin_memory=pinned)
        self._anchor_host = torch.empty((layout.total_params,), dtype=torch.float32, pin_memory=pinned)
        self.w_env = self._cand_host.numpy()
        self.w_anchor = self._anchor_host.numpy()
        self._event = torch.cuda.Event() if pinned else None

    @torch.no_grad()
    def set_candidates(self, w_batch: torch.Tensor) -> None:
        assert w_batch.shape == (self.num_envs, self.layout.total_params)
        self._cand_host.copy_(w_batch.detach(), non_blocking=self._event is not None)
        if self._event is not None:
            self._event.record(torch.cuda.current_stream(self.device))
            self._event.synchronize()

    @torch.no_grad()
    def set_anchor(self, theta: torch.Tensor) -> None:
        assert theta.shape == (self.layout.total_params,)
        self._anchor_host.copy_(theta.detach(), non_blocking=self._event is not None)
        if self._event is not None:
            self._event.record(torch.cuda.current_stream(self.device))
            self._event.synchronize()

    def forward_single(self, x: np.ndarray, w_flat: np.ndarray | None = None) -> np.ndarray:
        w = self.w_anchor if w_flat is None else w_flat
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
        return np.ascontiguousarray(np.clip(u, -1.0, 1.0), dtype=np.float32)

    def forward_per_env(self, x: np.ndarray) -> np.ndarray:
        w = self.w_env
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
        return np.ascontiguousarray(np.clip(u, -1.0, 1.0), dtype=np.float32)


# ---------------------------------------------------------------------------
# Context Extractor: Strictly Q -> c*Q + b Invariant, V(s)-Free, ZERO EMAs
# ---------------------------------------------------------------------------


@dataclass
class OperatorContext:
    """Dimensionless, Q->c*Q+b invariant graph context extracted for NeuronGraphOpt."""

    channels: torch.Tensor  # [5, P]: (G_Q, G_U, G_safe, G_snr, Delta_prev)
    c_node_critic: torch.Tensor  # [N_nodes, D_c]: V(s)-cancelled action-effect cross-covariance
    node_stats: torch.Tensor  # [N_nodes, 16]: per-neuron dimensionless stats
    c_glob_base: torch.Tensor  # [24]: dimensionless global context (concat with z_e [8] -> [32])
    theta_norm: torch.Tensor  # scalar ||theta||_F
    layer_rms: torch.Tensor  # [8]: per-tensor RMS of theta
    theta_anchor: torch.Tensor  # [P]: detached actor weights where context was extracted
    log_grad_ratio: torch.Tensor  # scalar log(rms(d sigma_Q/da) / rms(dQ/da))
    cos_gq_gu: torch.Tensor  # scalar cos(G_Q, G_U)
    cos_gq_gsafe: torch.Tensor  # scalar cos(G_Q, G_safe)


def _node_incident_stats(
    layout: SiTUGLUActorLayout,
    theta_flat: torch.Tensor,
    g_q: torch.Tensor,
    g_u: torch.Tensor,
    g_safe: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute per-node incoming/outgoing row & col RMS of (G_Q, G_U, G_safe), cosines, and weight RMS."""
    device = theta_flat.device
    dtype = theta_flat.dtype
    n_nodes = layout.num_nodes
    scale = math.sqrt(float(layout.total_params))

    row_q = torch.zeros(n_nodes, device=device, dtype=dtype)
    col_q = torch.zeros(n_nodes, device=device, dtype=dtype)
    row_u = torch.zeros(n_nodes, device=device, dtype=dtype)
    col_u = torch.zeros(n_nodes, device=device, dtype=dtype)
    row_s = torch.zeros(n_nodes, device=device, dtype=dtype)
    col_s = torch.zeros(n_nodes, device=device, dtype=dtype)
    dot_qu = torch.zeros(n_nodes, device=device, dtype=dtype)
    n2_q = torch.zeros(n_nodes, device=device, dtype=dtype)
    n2_u = torch.zeros(n_nodes, device=device, dtype=dtype)
    dot_qs = torch.zeros(n_nodes, device=device, dtype=dtype)
    n2_s = torch.zeros(n_nodes, device=device, dtype=dtype)
    w_sq_sum = torch.zeros(n_nodes, device=device, dtype=dtype)
    w_cnt = torch.zeros(n_nodes, device=device, dtype=dtype)
    row_cnt = torch.zeros(n_nodes, device=device, dtype=dtype)
    col_cnt = torch.zeros(n_nodes, device=device, dtype=dtype)

    for name in layout.MATRIX_NAMES:
        sl = layout.slices[name]
        out_dim, in_dim = layout.shapes[name]
        out_g, in_g = layout.matrix_groups[name]
        out_sl = layout.group_slices[out_g]
        in_sl = layout.group_slices[in_g]

        wq = g_q[sl].view(out_dim, in_dim) * scale
        wu = g_u[sl].view(out_dim, in_dim) * scale
        ws = g_safe[sl].view(out_dim, in_dim) * scale
        wt = theta_flat[sl].view(out_dim, in_dim)

        # Incoming to out_group (row stats)
        row_q[out_sl] += wq.square().mean(dim=1)
        row_u[out_sl] += wu.square().mean(dim=1)
        row_s[out_sl] += ws.square().mean(dim=1)
        row_cnt[out_sl] += 1.0

        # Outgoing from in_group (col stats)
        col_q[in_sl] += wq.square().mean(dim=0)
        col_u[in_sl] += wu.square().mean(dim=0)
        col_s[in_sl] += ws.square().mean(dim=0)
        col_cnt[in_sl] += 1.0

        # Incident dot products & norms (summed over both incoming & outgoing edges)
        dot_qu[out_sl] += (wq * wu).sum(dim=1)
        dot_qu[in_sl] += (wq * wu).sum(dim=0)
        dot_qs[out_sl] += (wq * ws).sum(dim=1)
        dot_qs[in_sl] += (wq * ws).sum(dim=0)

        n2_q[out_sl] += wq.square().sum(dim=1)
        n2_q[in_sl] += wq.square().sum(dim=0)
        n2_u[out_sl] += wu.square().sum(dim=1)
        n2_u[in_sl] += wu.square().sum(dim=0)
        n2_s[out_sl] += ws.square().sum(dim=1)
        n2_s[in_sl] += ws.square().sum(dim=0)

        w_sq_sum[out_sl] += wt.square().sum(dim=1)
        w_cnt[out_sl] += float(in_dim)
        w_sq_sum[in_sl] += wt.square().sum(dim=0)
        w_cnt[in_sl] += float(out_dim)

    # Bias b3 incident to V_5 (actions)
    b_sl = layout.group_slices[5]
    bq = g_q[layout.sl_b3] * scale
    bu = g_u[layout.sl_b3] * scale
    bs = g_safe[layout.sl_b3] * scale
    bt = theta_flat[layout.sl_b3]
    dot_qu[b_sl] += bq * bu
    dot_qs[b_sl] += bq * bs
    n2_q[b_sl] += bq.square()
    n2_u[b_sl] += bu.square()
    n2_s[b_sl] += bs.square()
    w_sq_sum[b_sl] += bt.square()
    w_cnt[b_sl] += 1.0

    row_q = (row_q / row_cnt.clamp_min(1.0)).sqrt()
    col_q = (col_q / col_cnt.clamp_min(1.0)).sqrt()
    row_u = (row_u / row_cnt.clamp_min(1.0)).sqrt()
    col_u = (col_u / col_cnt.clamp_min(1.0)).sqrt()
    row_s = (row_s / row_cnt.clamp_min(1.0)).sqrt()
    col_s = (col_s / col_cnt.clamp_min(1.0)).sqrt()

    denom_qu = (n2_q * n2_u).sqrt()
    cos_qu = torch.where(denom_qu > 1e-12, dot_qu / denom_qu.clamp_min(1e-12), torch.zeros_like(dot_qu))
    denom_qs = (n2_q * n2_s).sqrt()
    cos_qs = torch.where(denom_qs > 1e-12, dot_qs / denom_qs.clamp_min(1e-12), torch.zeros_like(dot_qs))
    w_rms = (w_sq_sum / w_cnt.clamp_min(1.0)).sqrt()

    return row_q, col_q, row_u, col_u, row_s, col_s, cos_qu, cos_qs, w_rms


def extract_operator_context(
    layout: SiTUGLUActorLayout,
    critic: Any,
    theta_flat: torch.Tensor,
    x: torch.Tensor,
    a_data: torch.Tensor,
    delta_prev: torch.Tensor,
    *,
    global_step: int = 0,
    last_wave_stats: dict[str, float] | None = None,
    last_wave_vec: torch.Tensor | None = None,
    n_snr_chunks: int = 4,
) -> OperatorContext:
    """Extract strictly Q -> c*Q + b affine-invariant, V(s)-free, zero-EMA operator context.

    Uses 2 critic VJP passes (dQ/da and d sigma_Q/da) plus fast actor-only VJPs for the
    5 normalized parameter-space channels (G_Q, G_U, G_safe, 4-chunk G_snr, Delta_prev).
    """
    device = theta_flat.device
    dtype = theta_flat.dtype
    batch_size = x.shape[0]
    theta_det = theta_flat.detach()
    theta_var = theta_det.clone().requires_grad_(True)

    with torch.enable_grad():
        a_pi, _u_pre, node_acts, gate_stats = forward_actor_with_nodes(layout, x, theta_var)
        a_leaf = a_pi.detach().requires_grad_(True)
        # Two critic VJPs w.r.t. action a_leaf (create_graph=True enables autograd through a_leaf)
        q_pi, sigma_pi, phi_pi = critic.predict_q_and_std(x, a_leaf, create_graph=True)

        dq_da = torch.autograd.grad(q_pi.sum(), a_leaf, retain_graph=True)[0].detach()
        dsig_da = torch.autograd.grad(sigma_pi.sum(), a_leaf, retain_graph=False)[0].detach()

        # Safe half mask: lowest B // 2 by sigma_Q (order is strictly invariant to Q -> c*Q + b, c > 0)
        half_b = max(1, batch_size // 2)
        safe_idx = torch.topk(sigma_pi.detach(), k=half_b, largest=False, sorted=False).indices
        safe_mask = torch.zeros(batch_size, device=device, dtype=dtype)
        safe_mask.scatter_(0, safe_idx, 1.0)

        # 4-chunk actor VJPs give BOTH exact mean g_Q AND zero-EMA 4-chunk SNR!
        # NOTE: ProjectedBoxClamp.backward expects a MINIMIZATION gradient (grad_out = d(-Q)/da = -dq_da)
        # so it blocks outward wall-pushing (u >= 1 & dQ/da > 0) while ALWAYS allowing inward pullback!
        n_chunks = min(n_snr_chunks, batch_size)
        chunk_grads = []
        chunk_bounds = [
            (c * batch_size // n_chunks, (c + 1) * batch_size // n_chunks) for c in range(n_chunks)
        ]
        for s_idx, e_idx in chunk_bounds:
            c_len = float(e_idx - s_idx)
            surr_c = -(a_pi[s_idx:e_idx] * dq_da[s_idx:e_idx]).sum() / c_len
            g_c = -torch.autograd.grad(surr_c, theta_var, retain_graph=True)[0]
            chunk_grads.append(g_c)

        # Uncertainty gradient g_U and safe-half Q gradient g_safe (same ProjectedBoxClamp sign!)
        surr_u = -(a_pi * dsig_da).sum() / float(batch_size)
        g_u_raw = -torch.autograd.grad(surr_u, theta_var, retain_graph=True)[0]

        surr_safe = -(a_pi * (safe_mask.unsqueeze(-1) * dq_da)).sum() / float(half_b)
        g_safe_raw = -torch.autograd.grad(surr_safe, theta_var, retain_graph=False)[0]

    with torch.no_grad():
        g_stack = torch.stack(chunk_grads, dim=0)  # [C, P]
        # Weighted average across chunks equals exact (1/B) sum_b g_b
        weights = torch.tensor(
            [(e_idx - s_idx) / float(batch_size) for s_idx, e_idx in chunk_bounds],
            device=device,
            dtype=dtype,
        )
        g_q_raw = (g_stack * weights.unsqueeze(-1)).sum(dim=0)

        # Exact scale-invariant per-weight 4-chunk SNR in [-1, 1]
        g_mean_c = g_stack.mean(dim=0)
        g_rms_c = g_stack.square().mean(dim=0).sqrt()
        # Relative floor scales linearly with c under Q -> c*Q + b -> exact invariance!
        rel_floor = (1e-6 * g_rms_c.mean()).clamp_min(1e-12)
        g_snr_raw = torch.where(g_rms_c > 0.0, g_mean_c / (g_rms_c + rel_floor), torch.zeros_like(g_mean_c))
        g_snr_mean_abs = g_snr_raw.abs().mean()

        g_q, _ = unit_norm_flat_nosync(g_q_raw)
        g_u, _ = unit_norm_flat_nosync(g_u_raw)
        g_safe, _ = unit_norm_flat_nosync(g_safe_raw)
        g_snr, _ = unit_norm_flat_nosync(g_snr_raw)
        d_prev, d_prev_norm = unit_norm_flat_nosync(delta_prev.detach())

        channels = torch.stack([g_q, g_u, g_safe, g_snr, d_prev], dim=0)  # [5, P]

        # V(s)-cancelled critic action-effect cross-covariance [N_nodes, D_c]
        q_data, sigma_data, phi_data = critic.predict_q_and_std(x, a_data, create_graph=False)
        delta_phi_c = rms_norm_unit(phi_pi.detach() - phi_data.detach())  # [B, D_c]

        node_acts_det = node_acts.detach()
        node_mean = node_acts_det.mean(dim=0)
        node_std = node_acts_det.std(dim=0, unbiased=False)
        node_rms = node_acts_det.square().mean(dim=0).sqrt()
        z_nodes = (node_acts_det - node_mean.unsqueeze(0)) / node_std.unsqueeze(0).clamp_min(1e-6)
        c_node_critic = (z_nodes.T @ delta_phi_c) / float(batch_size)  # [N_nodes, D_c]

        # Per-neuron dimensionless stats [N_nodes, 16]
        n_nodes = layout.num_nodes
        gate_act_col = torch.zeros(n_nodes, device=device, dtype=dtype)
        gate_cap_col = torch.zeros(n_nodes, device=device, dtype=dtype)
        up_cap_col = torch.zeros(n_nodes, device=device, dtype=dtype)
        act_sat_col = torch.zeros(n_nodes, device=device, dtype=dtype)

        gate_act_col[layout.group_slices[1]] = gate_stats["gate1_sig"].mean(dim=0)
        gate_act_col[layout.group_slices[3]] = gate_stats["gate2_sig"].mean(dim=0)
        gate_cap_col[layout.group_slices[1]] = gate_stats["gate1_cap"].mean(dim=0)
        gate_cap_col[layout.group_slices[3]] = gate_stats["gate2_cap"].mean(dim=0)
        up_cap_col[layout.group_slices[1]] = gate_stats["up1_cap"].mean(dim=0)
        up_cap_col[layout.group_slices[3]] = gate_stats["up2_cap"].mean(dim=0)
        act_sat_col[layout.group_slices[5]] = gate_stats["act_sat"].mean(dim=0)

        row_q, col_q, row_u, col_u, row_s, col_s, cos_qu_n, cos_qs_n, w_rms_n = _node_incident_stats(
            layout, theta_det, g_q, g_u, g_safe
        )

        node_stats = torch.stack(
            [
                node_mean,
                node_std,
                node_rms,
                gate_act_col,
                gate_cap_col,
                up_cap_col,
                act_sat_col,
                row_q,
                col_q,
                row_u,
                col_u,
                row_s,
                col_s,
                cos_qu_n,
                cos_qs_n,
                w_rms_n,
            ],
            dim=-1,
        )  # [N_nodes, 16]

        # Global dimensionless context [24] (all strictly Q -> c*Q + b invariant!)
        rms_dq_da = dq_da.square().mean().sqrt()
        rms_dsig_da = dsig_da.square().mean().sqrt()
        has_both_grads = (rms_dq_da > 1e-12) & (rms_dsig_da > 1e-12)
        log_grad_ratio = torch.where(
            has_both_grads,
            torch.log(rms_dsig_da.clamp_min(1e-12) / rms_dq_da.clamp_min(1e-12)).clamp(-10.0, 10.0),
            torch.zeros((), device=device, dtype=dtype),
        )

        cos_gq_gu = (g_q * g_u).sum().clamp(-1.0, 1.0)
        cos_gq_gsafe = (g_q * g_safe).sum().clamp(-1.0, 1.0)
        cos_gq_gsnr = (g_q * g_snr).sum().clamp(-1.0, 1.0)
        cos_gq_dprev = (g_q * d_prev).sum().clamp(-1.0, 1.0)
        cos_gu_gsafe = (g_u * g_safe).sum().clamp(-1.0, 1.0)
        cos_gu_dprev = (g_u * d_prev).sum().clamp(-1.0, 1.0)

        theta_norm = theta_det.norm(p=2).clamp_min(1e-12)
        layer_rms = layout.layer_rms(theta_det)
        rel_prev = (d_prev_norm / theta_norm).clamp_max(2.0)

        q_pi_det = q_pi.detach()
        sig_pi_det = sigma_pi.detach()
        q_pi_std = q_pi_det.std(unbiased=False)
        sig_pi_mean = sig_pi_det.mean()
        sig_data_mean = sigma_data.detach().mean()

        has_q_std = q_pi_std > 1e-12
        log_sig_over_qstd = torch.where(
            has_q_std & (sig_pi_mean > 1e-12),
            torch.log(sig_pi_mean.clamp_min(1e-12) / q_pi_std.clamp_min(1e-12)).clamp(-10.0, 10.0),
            torch.zeros((), device=device, dtype=dtype),
        )

        sig_p50 = torch.quantile(sig_pi_det, 0.50)
        sig_p90 = torch.quantile(sig_pi_det, 0.90)
        log_sig_tail = torch.where(
            (sig_p50 > 1e-12) & (sig_p90 > 1e-12),
            torch.log(sig_p90.clamp_min(1e-12) / sig_p50.clamp_min(1e-12)).clamp(-10.0, 10.0),
            torch.zeros((), device=device, dtype=dtype),
        )

        q_adv_over_std = torch.where(
            has_q_std,
            ((q_pi_det.mean() - q_data.detach().mean()) / q_pi_std.clamp_min(1e-12)).clamp(-10.0, 10.0),
            torch.zeros((), device=device, dtype=dtype),
        )

        log_sig_pi_over_data = torch.where(
            (sig_pi_mean > 1e-12) & (sig_data_mean > 1e-12),
            torch.log(sig_pi_mean.clamp_min(1e-12) / sig_data_mean.clamp_min(1e-12)).clamp(-10.0, 10.0),
            torch.zeros((), device=device, dtype=dtype),
        )

        act_sat_frac = gate_stats["act_sat"].mean()
        log_step = torch.tensor(math.log1p(float(global_step) / 1e4), device=device, dtype=dtype)

        if last_wave_vec is not None:
            lw_v = last_wave_vec
        else:
            lw = last_wave_stats or {}
            lw_v = torch.tensor(
                [
                    float(lw.get("y_anchor_minus_noop_norm", 0.0)),
                    float(lw.get("y_best_minus_anchor_norm", 0.0)),
                    float(lw.get("y_std_norm", 0.0)),
                    float(lw.get("beat_noop_frac", 0.0)),
                    float(lw.get("critic_reality_shock", 0.0)),
                    float(lw.get("last_leap_win_rate", 0.0)),
                    float(lw.get("last_anchor_gate", 1.0)),
                    float(lw.get("last_commit_rel_norm", 0.0)),
                    float(lw.get("last_g_real", 0.0)),
                ],
                device=device,
                dtype=dtype,
            )
        c_glob_base = torch.stack(
            [
                lw_v[0],
                lw_v[1],
                lw_v[2],
                lw_v[3],
                lw_v[4],
                log_grad_ratio,
                cos_gq_gu,
                cos_gq_gsafe,
                cos_gq_gsnr,
                cos_gq_dprev,
                cos_gu_gsafe,
                cos_gu_dprev,
                log_step,
                rel_prev,
                log_sig_over_qstd,
                log_sig_tail,
                q_adv_over_std,
                log_sig_pi_over_data,
                act_sat_frac,
                g_snr_mean_abs,
                lw_v[5],
                lw_v[6],
                lw_v[7],
                lw_v[8],
            ],
            dim=0,
        )  # [24]

    return OperatorContext(
        channels=channels,
        c_node_critic=c_node_critic,
        node_stats=node_stats,
        c_glob_base=c_glob_base,
        theta_norm=theta_norm,
        layer_rms=layer_rms,
        theta_anchor=theta_det,
        log_grad_ratio=log_grad_ratio,
        cos_gq_gu=cos_gq_gu,
        cos_gq_gsafe=cos_gq_gsafe,
    )


# ---------------------------------------------------------------------------
# NeuronGraphOpt (U_psi): Pre-RMSNorm SiLU-GLU Cross-Layer Transformer (~46k)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = (x.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return x * inv_rms * self.weight


class PreRMSNormSiLUGLUBlock(nn.Module):
    """Pre-RMSNorm Multi-Head Self-Attention + SiLU-GLU FFN (ZERO tanh/ELU)."""

    def __init__(self, d_model: int = 48, n_heads: int = 4, ffn_m: int = 32):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.ffn_m = int(ffn_m)

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.ffn_gate_up = nn.Linear(d_model, 2 * ffn_m, bias=False)
        self.ffn_down = nn.Linear(ffn_m, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, T, H, Dh]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        # Pure matmul attention: exact SDPA with native vmap(grad) batching + full Inductor Triton fusion!
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.head_dim)))
        attn = torch.matmul(F.softmax(scores, dim=-1), v)
        attn = attn.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.out_proj(attn)

        h2 = self.norm2(x)
        gate, up = self.ffn_gate_up(h2).chunk(2, dim=-1)
        x = x + self.ffn_down(F.silu(gate) * up)
        return x


class NeuronGraphOpt(nn.Module):
    """Online Learned Neuron-Graph Update Operator U_psi (~46k params, ZERO EMAs, NO tanh/ELU).

    Properties guaranteed by construction:
    - Exact zero-init identity: at step 0 with z=0, U_psi(ctx, 0) == eta_0 * G_Q identically.
    - Exact Q -> c*Q + b affine invariance: all inputs and projections are degree-0 homogeneous.
    - Immediate gradient flow to every head on step 0 via symmetric (1+L)(1+R)-1 Path 1 and
      split-rank Path 2 (U[:, :r/2]=0, V[:, r/2:]=0 -> product 0 at init, both U and V get grad!).
    """

    def __init__(
        self,
        layout: SiTUGLUActorLayout,
        critic_feat_dim: int = 128,
        *,
        d_model: int = 48,
        n_heads: int = 4,
        ffn_m: int = 32,
        leap_rank: int = 4,
        z_dim: int = 8,
        hist_len: int = 8,
        init_rel_step: float = 0.015,
        max_rel_step: float = 0.25,
        z_prior_scale: float = 0.35,
    ):
        super().__init__()
        assert leap_rank >= 2 and leap_rank % 2 == 0
        self.layout = layout
        self.critic_feat_dim = int(critic_feat_dim)
        self.d_model = int(d_model)
        self.leap_rank = int(leap_rank)
        self.z_dim = int(z_dim)
        self.hist_len = int(hist_len)
        self.max_rel_step = float(max_rel_step)
        self.z_prior_scale = float(z_prior_scale)
        self.sqrt_p = math.sqrt(float(layout.total_params))

        # Node type indices [N_nodes] in {0..5}
        node_types = []
        for g_idx, sz in enumerate(layout.group_sizes):
            node_types.extend([g_idx] * sz)
        self.register_buffer("node_type_ids", torch.tensor(node_types, dtype=torch.long), persistent=False)

        # Critic cross-covariance projection P_c: D_c -> 16
        self.p_c = nn.Linear(self.critic_feat_dim, 16, bias=False)
        nn.init.orthogonal_(self.p_c.weight, gain=0.5)

        self.node_in_proj = nn.Linear(32, d_model)
        self.layer_type_embed = nn.Embedding(6, d_model)
        nn.init.normal_(self.layer_type_embed.weight, std=0.02)

        # FiLM conditioning from (c_glob_base [24], z_e [8]) -> [32]
        self.film_mlp = nn.Sequential(
            nn.Linear(24 + z_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model),
        )
        nn.init.normal_(self.film_mlp[2].weight, std=0.05)
        nn.init.zeros_(self.film_mlp[2].bias)

        # FIFO realized outcome history tokens [L=8, 24] -> [L, d_model]
        self.hist_in_proj = nn.Linear(24, d_model)
        self.hist_pos_embed = nn.Parameter(torch.randn(hist_len, d_model) * 0.02)

        # 2-layer Pre-RMSNorm SiLU-GLU Cross-Layer Transformer
        self.blocks = nn.ModuleList(
            [PreRMSNormSiLUGLUBlock(d_model=d_model, n_heads=n_heads, ffn_m=ffn_m) for _ in range(2)]
        )
        self.final_norm = RMSNorm(d_model)

        # Dual-Path Factored Weight Synthesis heads for all 7 weight matrices + b3
        self.l_heads = nn.ModuleDict()
        self.r_heads = nn.ModuleDict()
        self.u_heads = nn.ModuleDict()
        self.v_heads = nn.ModuleDict()
        half_r = leap_rank // 2

        for name in layout.MATRIX_NAMES:
            l_head = nn.Linear(d_model, 5, bias=True)
            r_head = nn.Linear(d_model, 5, bias=True)
            nn.init.zeros_(l_head.weight)
            nn.init.zeros_(l_head.bias)
            nn.init.zeros_(r_head.weight)
            nn.init.zeros_(r_head.bias)
            self.l_heads[name] = l_head
            self.r_heads[name] = r_head

            # Split-rank zero-init: U[:, :r/2]=0, V[:, r/2:]=0 -> U @ V^T == 0 at init,
            # while BOTH U_head and V_head receive immediate non-zero gradients on step 0!
            u_head = nn.Linear(d_model, leap_rank, bias=False)
            v_head = nn.Linear(d_model, leap_rank, bias=False)
            with torch.no_grad():
                nn.init.orthogonal_(u_head.weight, gain=0.1)
                nn.init.orthogonal_(v_head.weight, gain=0.1)
                u_head.weight[:half_r].zero_()
                v_head.weight[half_r:].zero_()
            self.u_heads[name] = u_head
            self.v_heads[name] = v_head

        self.b3_l_head = nn.Linear(d_model, 5, bias=True)
        nn.init.zeros_(self.b3_l_head.weight)
        nn.init.zeros_(self.b3_l_head.bias)
        self.b3_leap_head = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.b3_leap_head.weight)
        nn.init.zeros_(self.b3_leap_head.bias)

        # Global brake gate MLP with direct c_glob skip (zero-init readout -> 2*sigmoid(0) = 1.0 at step 0)
        # 2-layer MLP lets Muon orthogonalize [h_glob, c_glob] features & learn nonlinear OOD-cliff rules!
        self.gate_head = nn.Sequential(
            nn.Linear(d_model + 24 + z_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.orthogonal_(self.gate_head[0].weight, gain=1.0)
        nn.init.zeros_(self.gate_head[0].bias)
        nn.init.zeros_(self.gate_head[2].weight)
        nn.init.zeros_(self.gate_head[2].bias)

        # Base step size alpha_0 so F.softplus(alpha_0) == init_rel_step
        alpha_init = math.log(math.expm1(max(init_rel_step, 1e-6)))
        self.alpha_0 = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))

    def residual_head_parameters(self) -> list[nn.Parameter]:
        """Residual synthesis head parameters subject to L2 regularization."""
        params: list[nn.Parameter] = []
        for mod in (
            self.l_heads,
            self.r_heads,
            self.u_heads,
            self.v_heads,
            self.b3_l_head,
            self.b3_leap_head,
            self.gate_head,
        ):
            params.extend(mod.parameters())
        return params

    def forward_tensors(
        self,
        channels: torch.Tensor,
        c_node_critic: torch.Tensor,
        node_stats: torch.Tensor,
        c_glob_base: torch.Tensor,
        theta_norm: torch.Tensor,
        layer_rms: torch.Tensor,
        z_e: torch.Tensor,
        s_hist: torch.Tensor,
        is_explore: bool | torch.Tensor = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """vmap-safe pure-tensor forward of NeuronGraphOpt."""
        device = channels.device
        dtype = channels.dtype
        if z_e.ndim == 1:
            z_e = z_e.unsqueeze(0)
        e_cand = z_e.shape[0]

        m_v = self.p_c(c_node_critic)
        node_in = torch.cat([m_v, node_stats], dim=-1)
        h_nodes_base = self.node_in_proj(node_in) + self.layer_type_embed(self.node_type_ids)

        c_glob = torch.cat([c_glob_base.unsqueeze(0).expand(e_cand, -1), z_e], dim=-1)
        film_gamma, film_beta = self.film_mlp(c_glob).chunk(2, dim=-1)
        h_nodes = (1.0 + film_gamma.unsqueeze(1)) * h_nodes_base.unsqueeze(0) + film_beta.unsqueeze(1)

        h_hist = (self.hist_in_proj(s_hist) + self.hist_pos_embed).unsqueeze(0).expand(e_cand, -1, -1)
        tokens = torch.cat([h_nodes, h_hist], dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.final_norm(tokens)

        h_out_nodes = tokens[:, : self.layout.num_nodes, :]
        h_glob = tokens.mean(dim=1)
        group_h = [h_out_nodes[:, sl, :] for sl in self.layout.group_slices]

        gate_in = torch.cat([h_glob, c_glob], dim=-1)
        gate_logit = self.gate_head(gate_in).squeeze(-1)
        sig_gate = torch.sigmoid(gate_logit)
        if isinstance(is_explore, bool):
            gate = (0.05 + 1.95 * sig_gate) if is_explore else (2.0 * sig_gate)
        else:
            exp_mask = is_explore.to(device=device, dtype=torch.bool)
            gate = torch.where(exp_mask, 0.05 + 1.95 * sig_gate, 2.0 * sig_gate)

        base_alpha = F.softplus(self.alpha_0)
        inv_sqrt_r = 1.0 / math.sqrt(float(self.leap_rank))
        z_ch = self.z_prior_scale * z_e[:, :5]

        name_to_idx = {name: i for i, name in enumerate(self.layout.names)}
        raw_q_sq = torch.zeros((), device=device, dtype=dtype)
        for idx, name in enumerate(self.layout.names):
            g_q_slice = channels[0, self.layout.slices[name]]
            raw_q_sq = raw_q_sq + (layer_rms[idx] * g_q_slice).square().sum()
        raw_q_norm = raw_q_sq.sqrt()
        rms_scale = torch.where(
            raw_q_norm > 1e-12,
            theta_norm / raw_q_norm.clamp_min(1e-12),
            torch.full_like(raw_q_norm, self.sqrt_p),
        )

        mix_parts: list[torch.Tensor] = []
        leap_parts: list[torch.Tensor] = []

        for name in self.layout.MATRIX_NAMES:
            sl = self.layout.slices[name]
            out_dim, in_dim = self.layout.shapes[name]
            out_g, in_g = self.layout.matrix_groups[name]
            rms_m = layer_rms[name_to_idx[name]]
            eta_0_m = base_alpha * rms_m * rms_scale

            g_m = channels[:, sl].view(5, out_dim, in_dim)
            g_q_m = g_m[0]

            l_m = F.softsign(self.l_heads[name](group_h[out_g]))
            r_m = F.softsign(self.r_heads[name](group_h[in_g]))
            f_m = (1.0 + l_m.permute(0, 2, 1).unsqueeze(-1)) * (1.0 + r_m.permute(0, 2, 1).unsqueeze(-2)) - 1.0
            f_m = f_m + z_ch.unsqueeze(-1).unsqueeze(-1)
            delta_mix_m = eta_0_m * (g_q_m.unsqueeze(0) + (f_m * g_m.unsqueeze(0)).sum(dim=1))

            u_m = F.softsign(self.u_heads[name](group_h[out_g]))
            v_m = F.softsign(self.v_heads[name](group_h[in_g]))
            delta_leap_m = base_alpha * inv_sqrt_r * torch.bmm(u_m, v_m.transpose(1, 2)) * rms_m

            mix_parts.append(delta_mix_m.reshape(e_cand, -1))
            leap_parts.append(delta_leap_m.reshape(e_cand, -1))

        rms_b3 = layer_rms[name_to_idx["b3"]]
        eta_0_b3 = base_alpha * rms_b3 * rms_scale
        g_b3 = channels[:, self.layout.sl_b3]
        l_b3 = F.softsign(self.b3_l_head(group_h[5])).transpose(1, 2) + z_ch.unsqueeze(-1)
        delta_mix_b3 = eta_0_b3 * (g_b3[0].unsqueeze(0) + (l_b3 * g_b3.unsqueeze(0)).sum(dim=1))
        delta_leap_b3 = base_alpha * F.softsign(self.b3_leap_head(group_h[5]).squeeze(-1)) * rms_b3
        mix_parts.append(delta_mix_b3)
        leap_parts.append(delta_leap_b3)

        delta_mix = torch.cat(mix_parts, dim=-1)
        delta_leap = torch.cat(leap_parts, dim=-1)
        delta_raw = gate.unsqueeze(-1) * (delta_mix + delta_leap)

        max_norm = self.max_rel_step * theta_norm
        d_norm = delta_raw.square().sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        scale_cap = (max_norm / d_norm).clamp_max(1.0)
        delta_out = delta_raw * scale_cap

        mix_norm = delta_mix.detach().square().sum(dim=-1).sqrt()
        leap_norm = delta_leap.detach().square().sum(dim=-1).sqrt()
        leap_ratio = leap_norm / mix_norm.clamp_min(1e-12)
        return delta_out, {
            "gate": gate,
            "mix_norm": mix_norm,
            "leap_norm": leap_norm,
            "leap_norm_ratio": leap_ratio,
        }

    def forward(
        self,
        ctx: OperatorContext | torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Synthesize batched weight updates Delta_theta [E_cand, P] (supports OperatorContext or raw tensors for vmap)."""
        if isinstance(ctx, torch.Tensor):
            return self.forward_tensors(ctx, *args, **kwargs)
        z_e = args[0] if len(args) > 0 else kwargs.get("z_e", None)
        s_hist = args[1] if len(args) > 1 else kwargs.get("s_hist", None)
        is_explore = kwargs.get("is_explore", False)
        device = ctx.channels.device
        dtype = ctx.channels.dtype
        if z_e is None:
            z_e = torch.zeros((1, self.z_dim), device=device, dtype=dtype)
        if s_hist is None:
            s_hist = torch.zeros((self.hist_len, 24), device=device, dtype=dtype)
        return self.forward_tensors(
            ctx.channels,
            ctx.c_node_critic,
            ctx.node_stats,
            ctx.c_glob_base,
            ctx.theta_norm,
            ctx.layer_rms,
            z_e,
            s_hist,
            is_explore=is_explore,
        )


# ---------------------------------------------------------------------------
# Unbiased Cross-Wave SNR Gate & 5-Iter Newton-Schulz EMA-Free Muon
# ---------------------------------------------------------------------------


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-iteration quintic Newton-Schulz orthogonalization (exact, memoryless, ZERO EMA)."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = x.norm(p=2)
    inv_norm = torch.where(norm > 1e-12, norm.clamp_min(1e-12).reciprocal(), torch.zeros_like(norm))
    x = x * inv_norm
    for _ in range(steps):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x.to(dtype=g.dtype)


def compute_unbiased_snr_gates(
    per_wave_grads: list[list[torch.Tensor]],
    eps: float = 1e-12,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Compute sample-mean gradients and exact unbiased James-Stein cross-wave SNR gates in [0, 1].

    Given K independent wave gradient lists g_{w, j}:
        g_bar_j = (1/K) sum_w g_{w, j}
        S2_j    = (1/(K-1)) sum_w ||g_{w, j} - g_bar_j||_F^2
        snr_gate_j = clamp(1 - (S2_j / K) / (||g_bar_j||_F^2 + eps), 0, 1)

    On pure zero-mean noise: E[||g_bar_j||^2] == E[S2_j / K] => snr_gate_j -> 0.
    On consistent signal:    S2_j / K << ||g_bar_j||^2       => snr_gate_j -> 1.
    STRICTLY ZERO EMA!
    """
    k_waves = len(per_wave_grads)
    assert k_waves >= 1
    n_params = len(per_wave_grads[0])
    mean_grads: list[torch.Tensor] = []
    snr_gates: list[torch.Tensor] = []

    for j in range(n_params):
        stacked = torch.stack([per_wave_grads[w][j] for w in range(k_waves)], dim=0)  # [K, ...]
        g_bar = stacked.mean(dim=0)
        mean_grads.append(g_bar)
        if k_waves == 1:
            snr_gates.append(torch.tensor(0.5, device=g_bar.device, dtype=g_bar.dtype))
            continue
        diffs = stacked - g_bar.unsqueeze(0)
        # Unbiased per-wave variance S2_j summed over coordinates (works for 0D, 1D, 2D, ND!)
        s2 = diffs.square().sum() / float(k_waves - 1)
        mean_sq_norm = g_bar.square().sum()
        noise_power = s2 / float(k_waves)
        gate = torch.where(
            mean_sq_norm > eps,
            (1.0 - noise_power / mean_sq_norm.clamp_min(eps)).clamp(0.0, 1.0),
            torch.zeros_like(mean_sq_norm),
        )
        snr_gates.append(gate)

    return mean_grads, snr_gates


@torch.no_grad()
def ema_free_muon_step(
    params: list[nn.Parameter],
    mean_grads: list[torch.Tensor],
    snr_gates: list[torch.Tensor],
    *,
    lr: float,
    lr_1d_mult: float = 0.25,
    ns_steps: int = 5,
) -> torch.Tensor:
    """Memoryless 5-iter Newton-Schulz orthogonalized steepest descent (ZERO EMA, ZERO Adam).

    Zero .item() host syncs inside the optimizer path.
    Returns the mean snr_gate scalar tensor across active parameters.
    """
    active_gates = []
    for p, g_bar, snr_gate in zip(params, mean_grads, snr_gates):
        g_norm = g_bar.norm(p=2)
        active = g_norm > 1e-12
        active_gates.append(torch.where(active, snr_gate, torch.zeros_like(snr_gate)))
        if p.ndim == 2 and min(p.shape) >= 2:
            orth = zeropower_via_newtonschulz5(g_bar, steps=ns_steps)
            aspect = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
            step_scale = torch.where(active, -(lr * aspect) * snr_gate, torch.zeros_like(snr_gate))
            p.add_(orth * step_scale)
        else:
            step_dir = g_bar / g_norm.clamp_min(1e-12)
            step_scale = torch.where(active, -(lr * lr_1d_mult) * snr_gate, torch.zeros_like(snr_gate))
            p.add_(step_dir * step_scale)

    if not active_gates:
        dev = params[0].device if params else torch.device("cpu")
        return torch.zeros((), device=dev)
    return torch.stack(active_gates).mean()


# ---------------------------------------------------------------------------
# GPU Uniform Replay Buffer & FIFO Meta-Wave Buffer (ZERO EMAs)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_n_step_wave_batch(
    s: torch.Tensor,
    a: torch.Tensor,
    s_next: torch.Tensor,
    r: torch.Tensor,
    term: torch.Tensor,
    trunc: torch.Tensor,
    *,
    gamma: float,
    n_step: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact vectorized in-wave N-step Bellman targets respecting both termination and truncation boundaries."""
    h, e = r.shape
    if n_step <= 1 or h <= 1:
        gam_eff = gamma * (1.0 - term)
        return (
            s.reshape(-1, s.shape[-1]),
            a.reshape(-1, a.shape[-1]),
            s_next.reshape(-1, s_next.shape[-1]),
            r.reshape(-1),
            gam_eff.reshape(-1),
        )
    r_n = r.clone()
    g_pow = torch.full_like(r, gamma)
    end_idx = torch.arange(h, device=r.device).unsqueeze(1).expand(h, e).clone()
    end_term = term.clone()
    done = (term > 0.5) | (trunc > 0.5)
    alive = ~done
    max_k = min(int(n_step), h)
    for k in range(1, max_k):
        valid = alive[:-k].clone()
        r_n[:-k] = torch.where(valid, r_n[:-k] + g_pow[:-k] * r[k:], r_n[:-k])
        end_idx[:-k] = torch.where(valid, end_idx[:-k] + 1, end_idx[:-k])
        end_term[:-k] = torch.where(valid, term[k:], end_term[:-k])
        g_pow[:-k] = torch.where(valid, g_pow[:-k] * gamma, g_pow[:-k])
        alive[:-k] = valid & (~done[k:])
    gam_n = g_pow * (1.0 - end_term)
    env_idx = torch.arange(e, device=r.device).unsqueeze(0).expand(h, e)
    sn_n = s_next[end_idx, env_idx]
    return (
        s.reshape(-1, s.shape[-1]),
        a.reshape(-1, a.shape[-1]),
        sn_n.reshape(-1, sn_n.shape[-1]),
        r_n.reshape(-1),
        gam_n.reshape(-1),
    )


class UniformReplayBuffer:
    """Flat GPU ring buffer storing raw observations, actions, N-step next obs, N-step returns, effective gamma."""

    def __init__(self, capacity: int, raw_obs_dim: int, act_dim: int, device: torch.device, gamma: float = 0.99):
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.s = torch.empty((self.capacity, raw_obs_dim), dtype=torch.float32, device=self.device)
        self.a = torch.empty((self.capacity, act_dim), dtype=torch.float32, device=self.device)
        self.s_next = torch.empty((self.capacity, raw_obs_dim), dtype=torch.float32, device=self.device)
        self.r = torch.empty((self.capacity,), dtype=torch.float32, device=self.device)
        self.nd = torch.empty((self.capacity,), dtype=torch.float32, device=self.device)
        self.ptr = 0
        self.size = 0
        self.last_batch_len = 0

    @torch.no_grad()
    def add_batch(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        s_next: torch.Tensor,
        r: torch.Tensor,
        term: torch.Tensor,
        *,
        gamma_eff: torch.Tensor | None = None,
    ) -> None:
        n = s.shape[0]
        nd = gamma_eff if gamma_eff is not None else (self.gamma * (1.0 - term))
        if n >= self.capacity:
            self.s.copy_(s[-self.capacity :])
            self.a.copy_(a[-self.capacity :])
            self.s_next.copy_(s_next[-self.capacity :])
            self.r.copy_(r[-self.capacity :])
            self.nd.copy_(nd[-self.capacity :])
            self.ptr = 0
            self.size = self.capacity
            self.last_batch_len = self.capacity
            return

        end = self.ptr + n
        if end <= self.capacity:
            self.s[self.ptr : end].copy_(s)
            self.a[self.ptr : end].copy_(a)
            self.s_next[self.ptr : end].copy_(s_next)
            self.r[self.ptr : end].copy_(r)
            self.nd[self.ptr : end].copy_(nd)
        else:
            first = self.capacity - self.ptr
            second = n - first
            self.s[self.ptr :].copy_(s[:first])
            self.a[self.ptr :].copy_(a[:first])
            self.s_next[self.ptr :].copy_(s_next[:first])
            self.r[self.ptr :].copy_(r[:first])
            self.nd[self.ptr :].copy_(nd[:first])
            self.s[:second].copy_(s[first:])
            self.a[:second].copy_(a[first:])
            self.s_next[:second].copy_(s_next[first:])
            self.r[:second].copy_(r[first:])
            self.nd[:second].copy_(nd[first:])

        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)
        self.last_batch_len = n

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        *,
        fresh_frac: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.size > 0
        n_fresh = 0
        if fresh_frac > 0.0 and self.last_batch_len > 0:
            n_fresh = min(int(round(batch_size * fresh_frac)), self.last_batch_len, batch_size)
        n_unif = batch_size - n_fresh

        idx_parts = []
        if n_unif > 0:
            idx_parts.append(torch.randint(0, self.size, (n_unif,), device=self.device))
        if n_fresh > 0:
            offsets = torch.randint(0, self.last_batch_len, (n_fresh,), device=self.device)
            fresh_idx = (self.ptr - 1 - offsets) % self.capacity
            idx_parts.append(fresh_idx)
        idx = idx_parts[0] if len(idx_parts) == 1 else torch.cat(idx_parts, dim=0)
        return self.s[idx], self.a[idx], self.s_next[idx], self.r[idx], self.nd[idx]


@dataclass
class MetaWaveRecord:
    ctx: OperatorContext
    s_hist: torch.Tensor  # [L, 24]
    d_step_star: torch.Tensor  # [P]
    d_step_scale: torch.Tensor  # scalar
    g_real: float | torch.Tensor
    x_eval: torch.Tensor  # [B_eval, S]
    z_best: torch.Tensor  # [z_dim]
    d_step_best: torch.Tensor  # [P]
    best_beat_anchor: float | torch.Tensor


def compute_wave_meta_loss(
    u_psi: NeuronGraphOpt,
    layout: SiTUGLUActorLayout,
    critic: Any,
    rec: MetaWaveRecord,
    *,
    beta_lcb: float,
    lambda_path: float,
    lambda_prop: float,
    lambda_wd: float,
) -> torch.Tensor:
    """Exact per-wave meta-loss L_w(psi) = L_distill + lam_path*g_real*L_path + lam_prop*L_prop + lam_wd*L_wd."""
    device = rec.d_step_star.device
    dtype = rec.d_step_star.dtype
    z_zero = torch.zeros((1, u_psi.z_dim), device=device, dtype=dtype)
    d_pred, _ = u_psi(rec.ctx, z_e=z_zero, s_hist=rec.s_hist, is_explore=False)
    d_anchor = d_pred[0]

    scale_sq = rec.d_step_scale.square().clamp_min(1e-8)
    l_distill = (d_anchor - rec.d_step_star).square().sum() / scale_sq

    total = l_distill
    g_real_val = float(rec.g_real.item()) if isinstance(rec.g_real, torch.Tensor) else float(rec.g_real)
    beat_val = (
        float(rec.best_beat_anchor.item())
        if isinstance(rec.best_beat_anchor, torch.Tensor)
        else float(rec.best_beat_anchor)
    )

    if lambda_path > 0.0 and g_real_val > 0.0 and critic is not None:
        theta_next = rec.ctx.theta_anchor + d_anchor
        a_next = layout.forward_single(rec.x_eval, theta_next)
        q_next, sig_next, _ = critic.predict_q_and_std(
            rec.x_eval, a_next, create_graph=True, include_trunk_var=False
        )
        q_scale = q_next.detach().std(unbiased=False).clamp_min(1.0)
        l_path = -(q_next - beta_lcb * sig_next).mean() / q_scale
        total = total + (lambda_path * g_real_val) * l_path

    if lambda_prop > 0.0 and beat_val > 0.0:
        d_prop, _ = u_psi(rec.ctx, z_e=rec.z_best.unsqueeze(0), s_hist=rec.s_hist, is_explore=True)
        l_prop = (d_prop[0] - rec.d_step_best).square().sum() / scale_sq
        total = total + lambda_prop * l_prop

    if lambda_wd > 0.0:
        wd = sum(p.square().sum() for p in u_psi.residual_head_parameters())
        total = total + lambda_wd * wd

    return total


def sample_structured_leap_probes(
    layout: SiTUGLUActorLayout,
    ctx: OperatorContext,
    num_pairs: int,
    base_step_norm: torch.Tensor,
    probe_scale: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate antithetic low-rank non-gradient leap probes orthogonal to G_Q (fully batched, zero pair loop)."""
    device = ctx.channels.device
    dtype = ctx.channels.dtype
    g_q = ctx.channels[0]  # [P], unit norm
    parts = []
    for name in layout.MATRIX_NAMES:
        out_dim, in_dim = layout.shapes[name]
        u = torch.randn((num_pairs, out_dim, 2), device=device, dtype=dtype, generator=generator)
        v = torch.randn((num_pairs, in_dim, 2), device=device, dtype=dtype, generator=generator)
        mat = torch.bmm(u, v.transpose(1, 2)) / math.sqrt(2.0 * float(out_dim * in_dim))
        parts.append(mat.reshape(num_pairs, -1))
    parts.append(torch.randn((num_pairs, layout.act_dim), device=device, dtype=dtype, generator=generator) * 0.1)
    raw = torch.cat(parts, dim=1)  # [num_pairs, P]
    # Project orthogonal to G_Q so it explores strictly outside gradient ascent
    proj = (raw * g_q.unsqueeze(0)).sum(dim=1, keepdim=True)
    raw = raw - proj * g_q.unsqueeze(0)
    norms = raw.square().sum(dim=1, keepdim=True).sqrt()
    inv = torch.where(norms > 1e-12, norms.clamp_min(1e-12).reciprocal(), torch.zeros_like(norms))
    scaled = raw * inv * (probe_scale * base_step_norm)  # [num_pairs, P]
    # Interleave (+scaled, -scaled) -> [2 * num_pairs, P]
    return torch.stack([scaled, -scaled], dim=1).reshape(2 * num_pairs, -1)


# ---------------------------------------------------------------------------
# NGOAgent: Full K=1 Zero-EMA Critic + NeuronGraphOpt Controller
# ---------------------------------------------------------------------------


class NGOAgent:
    """Unified K=1 Zero-EMA Bayesian Critic + Online Learned NeuronGraphOpt agent."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        self.args = args
        self.device = torch.device(device)
        self.raw_obs_dim = int(raw_obs_dim)
        self.obs_dim = lifted_obs_dim(raw_obs_dim, args.obs_lift)
        self.act_dim = int(act_dim)

        # Actor layout & flat parameter vector theta_k
        self.layout = SiTUGLUActorLayout(self.obs_dim, self.act_dim, hidden_dim=args.actor_hidden_dim)
        self.theta = self.layout.init_single(self.device, readout_gain=args.readout_init_gain)
        self.delta_prev = torch.zeros_like(self.theta)

        # Strictly K=1 Zero-EMA Bayesian Critic
        if args.critic_type == "muon_lip":
            self.k1_cfg = K1MuonCriticConfig(
                obs_dim=self.obs_dim,
                act_dim=self.act_dim,
                hidden_dim=args.critic_hidden_dim,
                gamma=args.gamma,
                beta_lcb=args.beta_lcb,
                hard_copy_every=args.critic_hard_copy_every,
                muon_lr=args.critic_muon_lr,
                q3_eta=args.critic_q3_eta,
                prior_var_phi=args.critic_prior_var_phi,
                riccati_drift_frac=args.critic_riccati_drift_frac,
                belief_every=args.critic_belief_every,
                bocpd_hazard=args.bocpd_hazard,
                action_rank_weight=args.action_rank_weight,
                ns_steps=args.critic_ns_steps,
                compile_graph=args.compile_fast,
            )
            self.k1: Any = K1ZeroEMAMuonCritic(self.k1_cfg, device=self.device)
        else:
            self.k1_cfg = K1CriticConfig(
                obs_dim=self.obs_dim,
                act_dim=self.act_dim,
                hidden_dim=args.critic_hidden_dim,
                situglu_dim=args.critic_situglu_dim,
                trunk_rank=args.critic_trunk_rank,
                gamma=args.gamma,
                beta_lcb=args.beta_lcb,
                prior_var_head=args.prior_var_head,
                prior_var_trunk=args.prior_var_trunk,
                q_max=args.q_max,
                nu_student=args.nu_student,
                bocpd_hazard=args.bocpd_hazard,
                action_rank_weight=args.action_rank_weight,
                lyapunov_guard=args.lyapunov_guard,
                drop_conservative=args.drop_conservative,
            )
            critic_net = K1PureQCritic(self.k1_cfg).to(self.device)
            self.k1 = K1ZeroEMAKalmanCritic(critic_net, self.k1_cfg, device=self.device)

        # Infer exact critic feature dimension D_c dynamically
        with torch.no_grad():
            dummy_x = torch.zeros((2, self.obs_dim), device=self.device)
            dummy_a = torch.zeros((2, self.act_dim), device=self.device)
            dummy_phi = self.k1.critic.forward_features(dummy_x, dummy_a, detached=False)
            critic_feat_dim = int(dummy_phi.shape[-1])

        # Online Learned Update Operator U_psi
        self.u_psi = NeuronGraphOpt(
            self.layout,
            critic_feat_dim=critic_feat_dim,
            d_model=args.d_model,
            n_heads=args.n_heads,
            ffn_m=args.ffn_m,
            leap_rank=args.leap_rank,
            z_dim=args.z_dim,
            hist_len=args.hist_len,
            init_rel_step=args.init_rel_step,
            max_rel_step=args.max_rel_step,
            z_prior_scale=args.z_prior_scale,
        ).to(self.device)
        self.psi_params = list(self.u_psi.parameters())
        self.psi_named = list(self.u_psi.named_parameters())
        self._res_head_names = {
            n for n, _ in self.u_psi.named_parameters()
            if n.startswith(("l_heads.", "r_heads.", "u_heads.", "v_heads.", "b3_l_head.", "b3_leap_head.", "gate_head."))
        }
        self._u_psi_fwd = (
            torch.compile(self.u_psi.forward_tensors, mode="default")
            if (args.compile_fast and self.device.type == "cuda")
            else self.u_psi.forward_tensors
        )
        self._compiled_batched_meta_fn: Any = None
        self._graphed_meta_entry: Any = None
        if not args.freeze_psi and args.lambda_path == 0.0:
            self._build_batched_meta_step()
        self._fast_ctx_cache: dict[int, Any] = {}
        self._graphed_ctx_cache: dict[int, Any] = {}
        self._graphed_upsi_cache: dict[tuple[int, bool], Any] = {}
        self._graphed_score_cache: dict[tuple[int, int], Any] = {}

        # Pre-allocated pinned/GPU scratch buffers (ZERO per-wave torch.tensor(..., device="cuda") syncs!)
        pinned = self.device.type == "cuda"
        self._z_zero_1 = torch.zeros((1, args.z_dim), device=self.device, dtype=torch.float32)
        z_cons_list = [-0.3, -1.0, 0.8, 0.5] + [0.0] * max(0, args.z_dim - 4)
        self._z_cons_proto = torch.tensor(z_cons_list[: args.z_dim], device=self.device, dtype=torch.float32)
        # 7-point geometric multi-scale ladder: [0.0, 0.125, 0.25, 0.5, 1.0, 1.5, 2.0] (16x dynamic range!)
        # Prevents both noop_w=0.95 overshoot stalls on sharp ridges AND downward-only gate collapse!
        self._ladder_scales: tuple[float, ...] = (0.0, 0.125, 0.25, 0.5, 1.0, 1.5, 2.0)
        self._exp_offset = min(len(self._ladder_scales), args.num_envs)
        self._anchor_idx = 4 if self._exp_offset > 4 else max(0, self._exp_offset - 1)
        self._half_idx = 3 if self._exp_offset > 3 else max(0, self._exp_offset - 1)
        self._n_exp = max(0, args.num_envs - self._exp_offset)
        self._n_antithetic_pairs = min(max(2, (self._n_exp * 3) // 10), max(0, (self._n_exp - 1) // 2)) if self._n_exp > 0 else 0
        rem_exp = self._n_exp - 2 * self._n_antithetic_pairs
        self._n_leap_pairs = (
            min(max(2, rem_exp // 2 - 1) if rem_exp >= 4 else (rem_exp // 2), max(0, (rem_exp - 1) // 2) if rem_exp >= 3 else rem_exp // 2)
            if self._n_exp > 0 else 0
        )
        l_start = self._exp_offset + 2 * self._n_antithetic_pairs
        self._leap_indices: list[int] = list(range(l_start, l_start + 2 * self._n_leap_pairs)) if self._n_leap_pairs > 0 else []
        self._leap_idx_t = torch.tensor(self._leap_indices, device=self.device, dtype=torch.long) if self._leap_indices else None
        self._is_exp_mask_all = torch.ones((1 + self._n_exp,), device=self.device, dtype=torch.bool)
        self._is_exp_mask_all[0] = False
        self._is_exp_mask_1 = torch.zeros((1,), device=self.device, dtype=torch.bool)
        self._log_step_pin = torch.zeros((), dtype=torch.float32, pin_memory=pinned)
        self._log_step_gpu = torch.zeros((), device=self.device, dtype=torch.float32)
        self._valid_frac_pin = torch.zeros((), dtype=torch.float32, pin_memory=pinned)
        self._valid_frac_gpu = torch.zeros((), device=self.device, dtype=torch.float32)
        self._obs_stats_pin = torch.empty((2, raw_obs_dim), dtype=torch.float32, pin_memory=pinned)
        self._obs_stats_gpu = torch.empty((2, raw_obs_dim), device=self.device, dtype=torch.float32)

        # GPU Replay & FIFO buffers (ZERO EMAs!)
        self.replay = UniformReplayBuffer(args.buffer_size, raw_obs_dim, act_dim, self.device, gamma=args.gamma)
        self.s_hist = torch.zeros((args.hist_len, 24), dtype=torch.float32, device=self.device)
        self.meta_buffer: deque[MetaWaveRecord] = deque(maxlen=args.meta_window)

        # Exact FIFO GPU ring buffers for zero-sync diagnostics (ZERO EMAs!)
        self._diag_cap = 64
        self._diag_ptr = 0
        self._diag_len = 0
        self._diag_risk = torch.zeros(self._diag_cap, dtype=torch.float32, device=self.device)
        self._diag_gate = torch.zeros(self._diag_cap, dtype=torch.float32, device=self.device)
        self._diag_noop_win = torch.zeros(self._diag_cap, dtype=torch.float32, device=self.device)
        self._diag_leap_win = torch.zeros(self._diag_cap, dtype=torch.float32, device=self.device)
        self._last_wave_vec = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=self.device
        )

        self.obs_mean = torch.zeros(raw_obs_dim, dtype=torch.float32, device=self.device)
        self.obs_inv_std = torch.ones(raw_obs_dim, dtype=torch.float32, device=self.device)
        self.last_wave_stats: dict[str, float] = {}
        self.critic_steps = 0
        self.meta_steps = 0
        self.wave_count = 0

        self._torch_gen = torch.Generator(device=self.device)
        self._torch_gen.manual_seed(args.seed + 1337)

    def _build_batched_meta_step(self) -> None:
        """Build compiled parallel vmap(grad) K_win meta-update + BF16 NS5 EMA-free Muon (zero sequential wave loop!)."""
        args = self.args
        u_psi = self.u_psi
        psi_names = [n for n, _ in self.psi_named]
        psi_params = [p for _, p in self.psi_named]
        res_head_mask = [n in self._res_head_names for n in psi_names]
        z_dim = int(u_psi.z_dim)
        lam_prop = float(args.lambda_prop)
        lam_wd = float(args.lambda_wd)
        lr = float(args.psi_lr)
        lr_1d_mult = float(args.psi_lr_1d_mult)
        aspects = [
            math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1]))) if (p.ndim == 2 and min(p.shape) >= 2) else 0.0
            for p in psi_params
        ]
        buffers = dict(u_psi.named_buffers())
        z_zero_1 = torch.zeros((1, z_dim), device=self.device, dtype=torch.float32)

        def _single_wave_loss(
            p_tuple: tuple[torch.Tensor, ...],
            channels: torch.Tensor,
            c_node_critic: torch.Tensor,
            node_stats: torch.Tensor,
            c_glob_base: torch.Tensor,
            theta_norm: torch.Tensor,
            layer_rms: torch.Tensor,
            s_hist: torch.Tensor,
            d_step_star: torch.Tensor,
            d_step_scale: torch.Tensor,
            z_best: torch.Tensor,
            d_step_best: torch.Tensor,
            best_beat: torch.Tensor,
        ) -> torch.Tensor:
            p_and_b = {n: t for n, t in zip(psi_names, p_tuple)}
            p_and_b.update(buffers)
            d_pred, _ = functional_call(
                u_psi,
                p_and_b,
                (channels, c_node_critic, node_stats, c_glob_base, theta_norm, layer_rms, z_zero_1, s_hist),
                {"is_explore": False},
                strict=False,
            )
            scale_sq = d_step_scale.square().clamp_min(1e-8)
            total = (d_pred[0] - d_step_star).square().sum() / scale_sq
            if lam_prop > 0.0:
                d_prop, _ = functional_call(
                    u_psi,
                    p_and_b,
                    (channels, c_node_critic, node_stats, c_glob_base, theta_norm, layer_rms, z_best.unsqueeze(0), s_hist),
                    {"is_explore": True},
                    strict=False,
                )
                l_prop = (d_prop[0] - d_step_best).square().sum() / scale_sq
                total = total + (lam_prop * best_beat) * l_prop
            if lam_wd > 0.0:
                wd_sum = torch.zeros((), device=channels.device, dtype=channels.dtype)
                for p_t, is_res in zip(p_tuple, res_head_mask):
                    if is_res:
                        wd_sum = wd_sum + p_t.square().sum()
                total = total + lam_wd * wd_sum
            return total

        gv_single = grad_and_value(_single_wave_loss)
        vmapped_gv = vmap(gv_single, in_dims=(None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))

        def _batched_step(
            channels_b: torch.Tensor,
            c_node_b: torch.Tensor,
            node_st_b: torch.Tensor,
            c_glob_b: torch.Tensor,
            th_norm_b: torch.Tensor,
            l_rms_b: torch.Tensor,
            s_hist_b: torch.Tensor,
            d_star_b: torch.Tensor,
            d_scale_b: torch.Tensor,
            z_best_b: torch.Tensor,
            d_best_b: torch.Tensor,
            beat_b: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            p_tuple = tuple(psi_params)
            k_waves = channels_b.shape[0]
            grads_b, losses_b = vmapped_gv(
                p_tuple, channels_b, c_node_b, node_st_b, c_glob_b, th_norm_b, l_rms_b,
                s_hist_b, d_star_b, d_scale_b, z_best_b, d_best_b, beat_b,
            )
            active_gates = []
            for p, g_stack, asp in zip(psi_params, grads_b, aspects):
                g_bar = g_stack.mean(dim=0)
                g_norm = g_bar.norm(p=2)
                active = g_norm > 1e-12
                diffs = g_stack - g_bar.unsqueeze(0)
                s2 = diffs.square().sum() / float(max(k_waves - 1, 1))
                mean_sq = g_bar.square().sum()
                snr_gate = torch.where(
                    mean_sq > 1e-12,
                    (1.0 - (s2 / float(k_waves)) / mean_sq.clamp_min(1e-12)).clamp(0.0, 1.0),
                    torch.zeros_like(mean_sq),
                )
                active_gates.append(torch.where(active, snr_gate, torch.zeros_like(snr_gate)))
                if asp > 0.0:
                    orth = zeropower_via_newtonschulz5_bf16(g_bar, steps=5)
                    step_sc = torch.where(active, -(lr * asp) * snr_gate, torch.zeros_like(snr_gate))
                    p.add_(orth * step_sc)
                else:
                    step_dir = g_bar / g_norm.clamp_min(1e-12)
                    step_sc = torch.where(active, -(lr * lr_1d_mult) * snr_gate, torch.zeros_like(snr_gate))
                    p.add_(step_dir * step_sc)
            return torch.stack(active_gates).mean(), losses_b.mean()

        if args.compile_fast and self.device.type == "cuda":
            self._compiled_batched_meta_fn = torch.compile(_batched_step, mode="default", fullgraph=True)
        else:
            self._compiled_batched_meta_fn = _batched_step

    @torch.no_grad()
    def _run_graphed_meta_step(self, *args_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run compiled K_win vmap(grad) + BF16 NS5 Muon inside an explicit state-neutral CUDA Graph."""
        fn = self._compiled_batched_meta_fn
        if not (self.args.compile_fast and self.device.type == "cuda"):
            return fn(*args_in)
        if self._graphed_meta_entry is None:
            bufs = tuple(t.detach().clone() for t in args_in)
            saved_psi = [p.detach().clone() for p in self.psi_params]
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    fn(*bufs)
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_snr, out_loss = fn(*bufs)
            torch.cuda.synchronize(self.device)
            torch._foreach_copy_(self.psi_params, saved_psi)
            self._graphed_meta_entry = (g, bufs, out_snr, out_loss)
        else:
            g, bufs, out_snr, out_loss = self._graphed_meta_entry
            for b, src in zip(bufs, args_in):
                b.copy_(src)
        g.replay()
        return out_snr.clone(), out_loss.clone()

    @torch.no_grad()
    def sync_obs_stats(self, obs_norm: TrackingPooledObsNorm) -> None:
        self._obs_stats_pin[0].copy_(torch.from_numpy(np.asarray(obs_norm.means[0], dtype=np.float32)))
        self._obs_stats_pin[1].copy_(
            torch.from_numpy(np.asarray(1.0 / np.sqrt(obs_norm.variances[0] + obs_norm.epsilon), dtype=np.float32))
        )
        self._obs_stats_gpu.copy_(self._obs_stats_pin, non_blocking=(self.device.type == "cuda"))
        self.obs_mean.copy_(self._obs_stats_gpu[0])
        self.obs_inv_std.copy_(self._obs_stats_gpu[1])

    @torch.no_grad()
    def _run_graphed_u_psi(
        self,
        ctx: OperatorContext,
        z_e: torch.Tensor,
        s_hist: torch.Tensor,
        is_explore_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run compiled NeuronGraphOpt forward inside an explicit CUDA Graph (zero launch overhead!)."""
        e_sz = int(z_e.shape[0])
        is_multi = e_sz > 1
        if not (self.args.compile_fast and self.device.type == "cuda"):
            d_out, info = self._u_psi_fwd(
                ctx.channels, ctx.c_node_critic, ctx.node_stats, ctx.c_glob_base,
                ctx.theta_norm, ctx.layer_rms, z_e, s_hist, is_explore_mask,
            )
            return d_out, info["gate"], info["leap_norm_ratio"]

        key = (e_sz, is_multi)
        entry = self._graphed_upsi_cache.get(key)
        if entry is None:
            bufs = (
                ctx.channels.detach().clone(),
                ctx.c_node_critic.detach().clone(),
                ctx.node_stats.detach().clone(),
                ctx.c_glob_base.detach().clone(),
                ctx.theta_norm.detach().clone(),
                ctx.layer_rms.detach().clone(),
                z_e.detach().clone(),
                s_hist.detach().clone(),
                is_explore_mask.detach().clone(),
            )

            def _wrapped(*b):
                d_o, inf = self._u_psi_fwd(*b)
                return d_o, inf["gate"], inf["leap_norm_ratio"]

            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    _wrapped(*bufs)
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_d, out_g, out_lr = _wrapped(*bufs)
            torch.cuda.synchronize(self.device)
            entry = (g, bufs, out_d, out_g, out_lr)
            self._graphed_upsi_cache[key] = entry
        else:
            g, bufs, out_d, out_g, out_lr = entry
            bufs[0].copy_(ctx.channels)
            bufs[1].copy_(ctx.c_node_critic)
            bufs[2].copy_(ctx.node_stats)
            bufs[3].copy_(ctx.c_glob_base)
            bufs[4].copy_(ctx.theta_norm)
            bufs[5].copy_(ctx.layer_rms)
            bufs[6].copy_(z_e)
            bufs[7].copy_(s_hist)
            bufs[8].copy_(is_explore_mask)
        g.replay()
        return out_d.clone(), out_g.clone(), out_lr.clone()

    @torch.no_grad()
    def _run_graphed_score_candidates(
        self, x_score: torch.Tensor, w_cand: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Delta_Q_post paired candidate scoring in ONE compiled CUDA Graph (~0.25 ms!)."""
        e_total = int(w_cand.shape[0])
        b_score = int(x_score.shape[0])
        if not (isinstance(self.k1, K1ZeroEMAMuonCritic) and self.args.compile_fast and self.device.type == "cuda"):
            a_cand = self.layout.forward_multi(x_score, w_cand)
            x_rep = x_score.unsqueeze(0).expand(e_total, -1, -1).reshape(e_total * b_score, -1)
            a_rep = a_cand.reshape(e_total * b_score, -1)
            q_post, sig_post, _ = self.k1.predict_q_and_std(x_rep, a_rep, create_graph=False)
            lcb_post = (q_post - self.args.beta_score * sig_post).view(e_total, b_score)
            return lcb_post.mean(dim=1), lcb_post[0].std(unbiased=False).clamp_min(1.0)

        key = (e_total, b_score)
        entry = self._graphed_score_cache.get(key)
        if entry is None:
            layout = self.layout
            k1 = self.k1
            c_params = k1._params
            beta_sc = float(self.args.beta_score)

            def _score_fn(xs: torch.Tensor, wc: torch.Tensor):
                ac = layout.forward_multi(xs, wc)
                xr = xs.unsqueeze(0).expand(e_total, -1, -1).reshape(e_total * b_score, -1)
                ar = ac.reshape(e_total * b_score, -1)
                qp, phi_p = functional_clean_q(c_params, xr, ar)
                if beta_sc != 0.0:
                    phi_n, _ = rms_norm_inv(phi_p)
                    sig_p = torch.sqrt(
                        (k1.R_t * (phi_n @ k1.L_phi_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * k1.scale_var)
                    )
                    lcb = (qp - beta_sc * sig_p).view(e_total, b_score)
                else:
                    lcb = qp.view(e_total, b_score)
                return lcb.mean(dim=1), lcb[0].std(unbiased=False).clamp_min(1.0)

            compiled_score = torch.compile(_score_fn, mode="default", fullgraph=True)
            bufs = (x_score.detach().clone(), w_cand.detach().clone())
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    compiled_score(*bufs)
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_j, out_qsc = compiled_score(*bufs)
            torch.cuda.synchronize(self.device)
            entry = (g, bufs, out_j, out_qsc)
            self._graphed_score_cache[key] = entry
        else:
            g, bufs, out_j, out_qsc = entry
            bufs[0].copy_(x_score)
            bufs[1].copy_(w_cand)
        g.replay()
        return out_j.clone(), out_qsc.clone()

    def _transform_obs(self, s_raw: torch.Tensor) -> torch.Tensor:
        return transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)

    def update_critic(self, n_updates: int, *, collect_metrics: bool = True) -> dict[str, float]:
        """Run n_updates on the K=1 Zero-EMA Bayesian Critic (fast CUDA-graphed step_wave when available)."""
        if self.replay.size < self.args.critic_batch_size:
            return {}
        replay_ratio = float(n_updates * self.args.critic_batch_size) / float(
            max(self.args.num_envs * self.args.wave_horizon, 1)
        )
        if hasattr(self.k1, "step_wave"):
            last_info = self.k1.step_wave(
                self.replay,
                self._transform_obs,
                self.layout.forward_single_fast,
                self.theta,
                n_updates=n_updates,
                batch_size=self.args.critic_batch_size,
                fresh_frac=self.args.critic_fresh_frac,
                replay_ratio_M=replay_ratio,
                generator=self._torch_gen,
            )
            self.critic_steps += n_updates
        else:
            last_info = {}
            rank_every = max(1, int(self.args.action_rank_every))
            for u_idx in range(n_updates):
                with torch.no_grad():
                    s_raw, a, s_next_raw, r, nd = self.replay.sample(
                        self.args.critic_batch_size, fresh_frac=self.args.critic_fresh_frac
                    )
                    x = self._transform_obs(s_raw)
                    x_next = self._transform_obs(s_next_raw)
                    a_next = self.layout.forward_single(x_next, self.theta)
                    if u_idx % rank_every == 0:
                        a_pi = self.layout.forward_single(x, self.theta)
                        noise = torch.randn(a_pi.shape, device=self.device, generator=self._torch_gen) * 0.1
                        a_alt = (a_pi + noise).clamp(-1.0, 1.0)
                    else:
                        a_alt = None
                last_info = self.k1.step(
                    x, a, r, nd, x_next, a_next, replay_ratio_M=replay_ratio, a_alt=a_alt, gamma=1.0
                )
                self.critic_steps += 1

        if not collect_metrics or not last_info:
            return {}
        tensor_info = {k: v for k, v in last_info.items() if isinstance(v, torch.Tensor)}
        out = gather_metrics(tensor_info) if tensor_info else {}
        for k, v in last_info.items():
            if not isinstance(v, torch.Tensor) and isinstance(v, (int, float)):
                out[k] = float(v)
        return out

    def _get_fast_ctx_fn(self, batch_size: int):
        """Compiled fullgraph torch.func vjp+vmap operator context extractor for K1ZeroEMAMuonCritic."""
        fn = self._fast_ctx_cache.get(batch_size)
        if fn is not None:
            return fn

        layout = self.layout
        k1 = self.k1
        c_params = k1._params
        s_dim, h_dim, m_dim, a_dim = layout.obs_dim, layout.hidden_dim, layout.branch_hidden, layout.act_dim
        sl_gu1, sl_d1, sl_gu2, sl_d2, sl_w3, sl_b3 = (
            layout.sl_gu1, layout.sl_d1, layout.sl_gu2, layout.sl_d2, layout.sl_w3, layout.sl_b3
        )
        n_nodes = layout.num_nodes
        g_sl_1, g_sl_3, g_sl_5 = layout.group_slices[1], layout.group_slices[3], layout.group_slices[5]
        half_b = max(1, batch_size // 2)
        n_chunks = min(4, batch_size)
        chunk_bounds = [
            (c * batch_size // n_chunks, (c + 1) * batch_size // n_chunks) for c in range(n_chunks)
        ]
        # Static [4, B, 1] chunk weights for exact 1/c_len per chunk and exact (1/B) weighted mean
        c_mask = torch.zeros((n_chunks, batch_size, 1), device=self.device, dtype=torch.float32)
        c_weights = torch.zeros((n_chunks, 1), device=self.device, dtype=torch.float32)
        for ci, (s_i, e_i) in enumerate(chunk_bounds):
            c_len = float(e_i - s_i)
            c_mask[ci, s_i:e_i, 0] = 1.0 / c_len
            c_weights[ci, 0] = c_len / float(batch_size)
        p50_idx = int(0.50 * (batch_size - 1))
        p90_idx = int(0.90 * (batch_size - 1))
        one_s = torch.ones((), device=self.device, dtype=torch.float32)
        zero_s = torch.zeros((), device=self.device, dtype=torch.float32)

        def _extract_fn(
            theta_det: torch.Tensor,
            x: torch.Tensor,
            a_data: torch.Tensor,
            delta_prev: torch.Tensor,
            lw_v: torch.Tensor,
            log_step: torch.Tensor,
        ):
            # 1. Pure-tensor actor forward + VJP handle (zero custom autograd!)
            def _actor_u_pre(th: torch.Tensor):
                gu1 = th[sl_gu1].view(2 * m_dim, s_dim)
                d1 = th[sl_d1].view(h_dim, m_dim)
                gu2 = th[sl_gu2].view(2 * m_dim, h_dim)
                d2 = th[sl_d2].view(h_dim, m_dim)
                w3 = th[sl_w3].view(a_dim, h_dim)
                b3 = th[sl_b3]
                gate1, up1 = F.linear(x, gu1).chunk(2, dim=-1)
                b1 = situ_glu(gate1, up1)
                h1 = F.linear(b1, d1)
                gate2, up2 = F.linear(h1, gu2).chunk(2, dim=-1)
                b2 = situ_glu(gate2, up2)
                h2 = F.linear(b2, d2)
                u_pre = F.linear(h2, w3, b3)
                a = u_pre.clamp(-1.0, 1.0)
                node_acts = torch.cat([x, b1, h1, b2, h2, a], dim=-1)
                return u_pre, (a, node_acts, gate1, up1, gate2, up2)

            u_pre, actor_vjp, (a_pi, node_acts, gate1, up1, gate2, up2) = vjp(_actor_u_pre, theta_det, has_aux=True)

            # 2. Pure-tensor critic forward + 2-cotangent VJP for (dq_da, dsig_da)
            l_inv = k1.L_phi_inv
            r_t = k1.R_t
            scale_var = k1.scale_var

            def _critic_q_sig(a_in: torch.Tensor):
                q, phi = functional_clean_q(c_params, x, a_in)
                phi_n, _ = rms_norm_inv(phi)
                sig = torch.sqrt((r_t * (phi_n @ l_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * scale_var))
                return (q.sum(), sig.sum()), (q, sig, phi_n)

            _, critic_vjp, (q_pi, sigma_pi, phi_pi) = vjp(_critic_q_sig, a_pi, has_aux=True)
            dq_da = critic_vjp((one_s, zero_s))[0]
            dsig_da = critic_vjp((zero_s, one_s))[0]

            # 3. Safe half mask + exact ProjectedBoxClamp tangents for all 6 actor gradients in ONE vmap(vjp)!
            safe_idx = torch.topk(sigma_pi, k=half_b, largest=False, sorted=False).indices
            safe_mask = torch.zeros(batch_size, device=x.device, dtype=x.dtype)
            safe_mask.scatter_(0, safe_idx, 1.0)

            # Tangents [n_chunks + 2, B, A]: 4 chunks of dq_da, dsig_da/B, safe_mask*dq_da/half_b
            t_chunks = dq_da.unsqueeze(0) * c_mask  # [C, B, A]
            t_u = (dsig_da / float(batch_size)).unsqueeze(0)
            t_safe = (safe_mask.unsqueeze(-1) * dq_da / float(half_b)).unsqueeze(0)
            t_all = torch.cat([t_chunks, t_u, t_safe], dim=0)
            blocked = ((u_pre.unsqueeze(0) >= 1.0) & (t_all > 0.0)) | ((u_pre.unsqueeze(0) <= -1.0) & (t_all < 0.0))
            t_proj = torch.where(blocked, torch.zeros_like(t_all), t_all)

            grads_all = vmap(lambda t_i: actor_vjp(t_i)[0])(t_proj)  # [C + 2, P]
            g_stack = grads_all[:n_chunks]
            g_u_raw = grads_all[n_chunks]
            g_safe_raw = grads_all[n_chunks + 1]

            g_q_raw = (g_stack * c_weights).sum(dim=0)
            g_mean_c = g_stack.mean(dim=0)
            g_rms_c = g_stack.square().mean(dim=0).sqrt()
            rel_floor = (1e-6 * g_rms_c.mean()).clamp_min(1e-12)
            g_snr_raw = torch.where(g_rms_c > 0.0, g_mean_c / (g_rms_c + rel_floor), torch.zeros_like(g_mean_c))
            g_snr_mean_abs = g_snr_raw.abs().mean()

            g_q, _ = unit_norm_flat_nosync(g_q_raw)
            g_u, _ = unit_norm_flat_nosync(g_u_raw)
            g_safe, _ = unit_norm_flat_nosync(g_safe_raw)
            g_snr, _ = unit_norm_flat_nosync(g_snr_raw)
            d_prev, d_prev_norm = unit_norm_flat_nosync(delta_prev)
            channels = torch.stack([g_q, g_u, g_safe, g_snr, d_prev], dim=0)

            # 4. V(s)-cancelled critic action-effect cross-covariance
            q_data, phi_data_raw = functional_clean_q(c_params, x, a_data)
            phi_data, _ = rms_norm_inv(phi_data_raw)
            sigma_data = torch.sqrt((r_t * (phi_data @ l_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * scale_var))
            delta_phi_c = rms_norm_unit(phi_pi - phi_data)

            node_mean = node_acts.mean(dim=0)
            node_std = node_acts.std(dim=0, unbiased=False)
            node_rms = node_acts.square().mean(dim=0).sqrt()
            z_nodes = (node_acts - node_mean.unsqueeze(0)) / node_std.unsqueeze(0).clamp_min(1e-6)
            c_node_critic = (z_nodes.T @ delta_phi_c) / float(batch_size)

            gate_act_col = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)
            gate_cap_col = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)
            up_cap_col = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)
            act_sat_col = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)

            act_sat = (u_pre.abs() >= 1.0).float()
            gate_act_col[g_sl_1] = torch.sigmoid(gate1).mean(dim=0)
            gate_act_col[g_sl_3] = torch.sigmoid(gate2).mean(dim=0)
            gate_cap_col[g_sl_1] = (gate1.abs() * 0.25).clamp_max(2.0).mean(dim=0)
            gate_cap_col[g_sl_3] = (gate2.abs() * 0.25).clamp_max(2.0).mean(dim=0)
            up_cap_col[g_sl_1] = (up1.abs() * 0.04).clamp_max(2.0).mean(dim=0)
            up_cap_col[g_sl_3] = (up2.abs() * 0.04).clamp_max(2.0).mean(dim=0)
            act_sat_col[g_sl_5] = act_sat.mean(dim=0)

            row_q, col_q, row_u, col_u, row_s, col_s, cos_qu_n, cos_qs_n, w_rms_n = _node_incident_stats(
                layout, theta_det, g_q, g_u, g_safe
            )
            node_stats = torch.stack(
                [
                    node_mean, node_std, node_rms, gate_act_col, gate_cap_col, up_cap_col, act_sat_col,
                    row_q, col_q, row_u, col_u, row_s, col_s, cos_qu_n, cos_qs_n, w_rms_n,
                ],
                dim=-1,
            )

            rms_dq_da = dq_da.square().mean().sqrt()
            rms_dsig_da = dsig_da.square().mean().sqrt()
            has_both = (rms_dq_da > 1e-12) & (rms_dsig_da > 1e-12)
            log_grad_ratio = torch.where(
                has_both,
                torch.log(rms_dsig_da.clamp_min(1e-12) / rms_dq_da.clamp_min(1e-12)).clamp(-10.0, 10.0),
                zero_s,
            )
            cos_gq_gu = (g_q * g_u).sum().clamp(-1.0, 1.0)
            cos_gq_gsafe = (g_q * g_safe).sum().clamp(-1.0, 1.0)
            cos_gq_gsnr = (g_q * g_snr).sum().clamp(-1.0, 1.0)
            cos_gq_dprev = (g_q * d_prev).sum().clamp(-1.0, 1.0)
            cos_gu_gsafe = (g_u * g_safe).sum().clamp(-1.0, 1.0)
            cos_gu_dprev = (g_u * d_prev).sum().clamp(-1.0, 1.0)

            theta_norm = theta_det.norm(p=2).clamp_min(1e-12)
            layer_rms = layout.layer_rms(theta_det)
            rel_prev = (d_prev_norm / theta_norm).clamp_max(2.0)

            q_pi_std = q_pi.std(unbiased=False)
            sig_pi_mean = sigma_pi.mean()
            sig_data_mean = sigma_data.mean()
            has_q_std = q_pi_std > 1e-12
            log_sig_over_qstd = torch.where(
                has_q_std & (sig_pi_mean > 1e-12),
                torch.log(sig_pi_mean.clamp_min(1e-12) / q_pi_std.clamp_min(1e-12)).clamp(-10.0, 10.0),
                zero_s,
            )
            sig_sorted = torch.sort(sigma_pi).values
            sig_p50 = sig_sorted[p50_idx]
            sig_p90 = sig_sorted[p90_idx]
            log_sig_tail = torch.where(
                (sig_p50 > 1e-12) & (sig_p90 > 1e-12),
                torch.log(sig_p90.clamp_min(1e-12) / sig_p50.clamp_min(1e-12)).clamp(-10.0, 10.0),
                zero_s,
            )
            q_adv_over_std = torch.where(
                has_q_std,
                ((q_pi.mean() - q_data.mean()) / q_pi_std.clamp_min(1e-12)).clamp(-10.0, 10.0),
                zero_s,
            )
            log_sig_pi_over_data = torch.where(
                (sig_pi_mean > 1e-12) & (sig_data_mean > 1e-12),
                torch.log(sig_pi_mean.clamp_min(1e-12) / sig_data_mean.clamp_min(1e-12)).clamp(-10.0, 10.0),
                zero_s,
            )
            act_sat_frac = act_sat.mean()
            c_glob_base = torch.stack(
                [
                    lw_v[0], lw_v[1], lw_v[2], lw_v[3], lw_v[4],
                    log_grad_ratio, cos_gq_gu, cos_gq_gsafe, cos_gq_gsnr, cos_gq_dprev, cos_gu_gsafe, cos_gu_dprev,
                    log_step, rel_prev, log_sig_over_qstd, log_sig_tail, q_adv_over_std, log_sig_pi_over_data,
                    act_sat_frac, g_snr_mean_abs, lw_v[5], lw_v[6], lw_v[7], lw_v[8],
                ],
                dim=0,
            )
            return (
                channels, c_node_critic, node_stats, c_glob_base, theta_norm, layer_rms,
                log_grad_ratio, cos_gq_gu, cos_gq_gsafe,
            )

        if self.args.compile_fast and self.device.type == "cuda":
            fn = torch.compile(_extract_fn, mode="default", fullgraph=True)
        else:
            fn = _extract_fn
        self._fast_ctx_cache[batch_size] = fn
        return fn

    def _extract_context(
        self,
        theta_flat: torch.Tensor,
        x: torch.Tensor,
        a_data: torch.Tensor,
        delta_prev: torch.Tensor,
        global_step: int,
    ) -> OperatorContext:
        if isinstance(self.k1, K1ZeroEMAMuonCritic):
            bsz = int(x.shape[0])
            fn = self._get_fast_ctx_fn(bsz)
            self._log_step_pin.fill_(math.log1p(float(global_step) / 1e4))
            self._log_step_gpu.copy_(self._log_step_pin, non_blocking=(self.device.type == "cuda"))
            log_step = self._log_step_gpu
            with torch.no_grad():
                if self.args.compile_fast and self.device.type == "cuda":
                    entry = self._graphed_ctx_cache.get(bsz)
                    if entry is None:
                        bufs = (
                            theta_flat.detach().clone(),
                            x.detach().clone(),
                            a_data.detach().clone(),
                            delta_prev.detach().clone(),
                            self._last_wave_vec.detach().clone(),
                            log_step.clone(),
                        )
                        s = torch.cuda.Stream(device=self.device)
                        s.wait_stream(torch.cuda.current_stream(self.device))
                        with torch.cuda.stream(s):
                            for _ in range(3):
                                fn(*bufs)
                        torch.cuda.current_stream(self.device).wait_stream(s)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            outs = fn(*bufs)
                        torch.cuda.synchronize(self.device)
                        entry = (g, bufs, outs)
                        self._graphed_ctx_cache[bsz] = entry
                    else:
                        g, bufs, outs = entry
                        bufs[0].copy_(theta_flat.detach())
                        bufs[1].copy_(x)
                        bufs[2].copy_(a_data)
                        bufs[3].copy_(delta_prev.detach())
                        bufs[4].copy_(self._last_wave_vec)
                        bufs[5].copy_(log_step)
                    g.replay()
                    (
                        channels, c_node_critic, node_stats, c_glob_base, theta_norm, layer_rms,
                        log_grad_ratio, cos_gq_gu, cos_gq_gsafe,
                    ) = tuple(t.clone() for t in outs)
                else:
                    (
                        channels, c_node_critic, node_stats, c_glob_base, theta_norm, layer_rms,
                        log_grad_ratio, cos_gq_gu, cos_gq_gsafe,
                    ) = fn(theta_flat.detach(), x, a_data, delta_prev.detach(), self._last_wave_vec, log_step)
            return OperatorContext(
                channels=channels,
                c_node_critic=c_node_critic,
                node_stats=node_stats,
                c_glob_base=c_glob_base,
                theta_norm=theta_norm,
                layer_rms=layer_rms,
                theta_anchor=theta_flat.detach(),
                log_grad_ratio=log_grad_ratio,
                cos_gq_gu=cos_gq_gu,
                cos_gq_gsafe=cos_gq_gsafe,
            )
        return extract_operator_context(
            self.layout,
            self.k1,
            theta_flat,
            x,
            a_data,
            delta_prev,
            global_step=global_step,
            last_wave_vec=self._last_wave_vec,
        )

    def propose_wave_candidates(self, global_step: int) -> dict[str, Any]:
        """Build Delta_anchor via M inner U_psi steps and fan out E candidates (symmetric [0, 0.5, 1.0, 1.5] ladder)."""
        args = self.args
        e_total = args.num_envs
        b_ctx = min(args.context_batch_size, self.replay.size)
        if b_ctx >= 4:
            b_ctx = (b_ctx // 4) * 4

        theta_tmp = self.theta.detach().clone()
        delta_prev_inner = self.delta_prev.detach().clone()

        for _ in range(max(0, args.inner_steps - 1)):
            s_raw, a_data, _, _, _ = self.replay.sample(b_ctx, fresh_frac=0.0)
            x_m = self._transform_obs(s_raw)
            ctx_m = self._extract_context(theta_tmp, x_m, a_data, delta_prev_inner, global_step)
            with torch.no_grad():
                d_m, _, _ = self._run_graphed_u_psi(ctx_m, self._z_zero_1, self.s_hist, self._is_exp_mask_1)
                theta_tmp = theta_tmp + d_m[0]
                delta_prev_inner = d_m[0]

        delta_anchor_prev = theta_tmp - self.theta

        # Final inner step M: extract ctx_M
        s_raw_m, a_data_m, _, _, _ = self.replay.sample(b_ctx, fresh_frac=0.0)
        x_m = self._transform_obs(s_raw_m)
        ctx_m = self._extract_context(theta_tmp, x_m, a_data_m, delta_prev_inner, global_step)

        # Symmetric step-size ladder: e=0 (0.0), e=1 (0.5x), e=2 (1.0x), e=3 (1.5x); e=4..E-1 exploratory!
        exp_offset = self._exp_offset
        n_exp = self._n_exp
        leap_indices = self._leap_indices

        if n_exp > 0:
            z_exp = torch.zeros((n_exp, args.z_dim), device=self.device, dtype=torch.float32)
            total_pairs = self._n_antithetic_pairs + self._n_leap_pairs
            idx = 2 * total_pairs
            if total_pairs > 0:
                z_pairs = torch.randn((total_pairs, args.z_dim), device=self.device, generator=self._torch_gen)
                z_exp[:idx] = torch.stack([z_pairs, -z_pairs], dim=1).reshape(idx, args.z_dim)
            if idx < n_exp:
                z_exp[idx:] = self._z_cons_proto
            z_all = torch.cat([self._z_zero_1, z_exp], dim=0)
        else:
            z_all = self._z_zero_1

        with torch.no_grad():
            d_all, gate_all, leap_ratio_all = self._run_graphed_u_psi(
                ctx_m, z_all, self.s_hist, self._is_exp_mask_all
            )
            d_m_anchor = d_all[0]
            d_m_exp = d_all[1:]

            base_step_norm = d_m_anchor.norm(p=2).clamp_min(1e-4 * ctx_m.theta_norm)
            if leap_indices:
                n_leap_pairs_actual = len(leap_indices) // 2
                leap_probes = sample_structured_leap_probes(
                    self.layout,
                    ctx_m,
                    n_leap_pairs_actual,
                    base_step_norm,
                    args.leap_probe_scale,
                    generator=self._torch_gen,
                )
                l_rel0 = leap_indices[0] - exp_offset
                d_m_exp = d_m_exp.clone()
                d_m_exp[l_rel0 : l_rel0 + len(leap_indices)].add_(leap_probes)

            delta_anchor = delta_anchor_prev + d_m_anchor
            delta_cand = torch.zeros((e_total, self.layout.total_params), device=self.device, dtype=torch.float32)
            d_step_cand = torch.zeros_like(delta_cand)

            for l_i in range(1, exp_offset):
                sc = self._ladder_scales[l_i]
                delta_cand[l_i] = sc * delta_anchor
                d_step_cand[l_i] = sc * d_m_anchor
            if n_exp > 0:
                delta_cand[exp_offset:] = delta_anchor_prev.unsqueeze(0) + d_m_exp
                d_step_cand[exp_offset:] = d_m_exp

            max_norm = args.max_rel_step * self.theta.norm(p=2).clamp_min(1e-12)
            c_norms = delta_cand.square().sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
            delta_cand = delta_cand * (max_norm / c_norms).clamp_max(1.0)
            w_cand = self.theta.unsqueeze(0) + delta_cand

        return {
            "w_cand": w_cand,
            "delta_cand": delta_cand,
            "d_step_cand": d_step_cand,
            "d_step_scale": base_step_norm.detach(),
            "ctx_m": ctx_m,
            "s_hist_snap": self.s_hist.detach().clone(),
            "x_eval": x_m[: min(64, x_m.shape[0])].detach(),
            "z_exp": z_all[1:].detach() if n_exp > 0 else torch.zeros((0, args.z_dim), device=self.device),
            "exp_offset": exp_offset,
            "leap_indices": leap_indices,
            "anchor_gate_t": gate_all[0].detach(),
            "leap_norm_ratio_t": leap_ratio_all[0].detach(),
        }

    def finish_wave(
        self,
        proposal: dict[str, Any],
        s_0_raw: np.ndarray,
        s_end_raw: np.ndarray,
        r_disc: np.ndarray,
        gamma_end: np.ndarray,
        nd_end: np.ndarray,
        *,
        critic_metrics: dict[str, float],
        collect_metrics: bool = True,
    ) -> dict[str, float]:
        """Score all E candidates via paired post-reality Delta_Q_post (zero state noise, zero sync on non-log waves)."""
        args = self.args
        self.wave_count += 1

        with torch.no_grad():
            b_score = min(args.score_batch_size, self.replay.size)
            s_score_raw, _, _, _, _ = self.replay.sample(b_score, fresh_frac=0.50)
            x_score = self._transform_obs(s_score_raw)
            w_cand = proposal["w_cand"]
            j_post, q_scale = self._run_graphed_score_candidates(x_score, w_cand)
            delta_q_post = j_post - j_post[0]

            y_score = delta_q_post
            y_noop = y_score[0]
            y_half = y_score[self._half_idx]
            y_anchor = y_score[self._anchor_idx]
            y_best, best_idx = y_score.max(dim=0)

            y_std = y_score.std(unbiased=False)
            tau_y = y_std.clamp_min(1e-6)
            tau_q = torch.maximum(y_std, q_scale).clamp_min(1e-6)

            adv = (y_score - y_noop) / tau_y
            adv_clamped = adv.clamp(-10.0, 10.0)

            d_step_cand = proposal["d_step_cand"]
            delta_cand = proposal["delta_cand"]
            pos_mask = y_score > y_noop
            any_pos = pos_mask.any()

            distill_logits = torch.where(
                pos_mask, adv_clamped / max(args.distill_temp, 1e-4), torch.full_like(adv_clamped, -1e9)
            )
            w_distill = F.softmax(distill_logits, dim=0) * pos_mask.float()
            w_distill = w_distill / w_distill.sum().clamp_min(1e-12)
            d_step_star = torch.where(any_pos, (w_distill.unsqueeze(-1) * d_step_cand).sum(dim=0), torch.zeros_like(self.theta))

            pos_logits = torch.where(
                pos_mask, adv_clamped / max(args.commit_temp, 1e-4), torch.full_like(adv_clamped, -1e9)
            )
            w_pos = F.softmax(pos_logits, dim=0) * pos_mask.float()
            w_pos = w_pos / w_pos.sum().clamp_min(1e-12)
            delta_commit = torch.where(any_pos, (w_pos.unsqueeze(-1) * delta_cand).sum(dim=0), torch.zeros_like(self.theta))

            self.theta = self.theta + delta_commit
            self.delta_prev = delta_commit.detach()

            g_real_t = ((y_anchor - y_noop) / tau_y).clamp(0.0, 1.0)

            exp_offset = int(proposal.get("exp_offset", 3))
            z_exp = proposal["z_exp"]
            if z_exp.shape[0] > 0:
                y_exp = y_score[exp_offset:]
                best_exp_val, best_exp_rel = y_exp.max(dim=0)
                z_best = z_exp[best_exp_rel]
                d_step_best = d_step_cand[exp_offset + best_exp_rel]
                best_beat_t = (best_exp_val > torch.maximum(y_noop, y_anchor)).float()
            else:
                z_best = torch.zeros((args.z_dim,), device=self.device, dtype=torch.float32)
                d_step_best = torch.zeros_like(self.theta)
                best_beat_t = torch.zeros((), device=self.device, dtype=torch.float32)

            beat_noop_t = (y_score[1:] > y_noop).float().mean() if y_score.numel() > 1 else torch.zeros((), device=self.device)
            noop_won_t = (best_idx == 0).float()
            if self._leap_idx_t is not None:
                leap_won_t = (y_score[self._leap_idx_t].max() > torch.maximum(y_noop, y_anchor)).float()
            else:
                leap_won_t = torch.zeros((), device=self.device, dtype=torch.float32)

            commit_rel_t = delta_commit.norm(p=2) / self.theta.norm(p=2).clamp_min(1e-12)

        # Push wave summary into FIFO meta-buffer (K_win = 8)
        rec = MetaWaveRecord(
            ctx=proposal["ctx_m"],
            s_hist=proposal["s_hist_snap"],
            d_step_star=d_step_star.detach(),
            d_step_scale=proposal["d_step_scale"].detach(),
            g_real=g_real_t.detach(),
            x_eval=proposal["x_eval"],
            z_best=z_best.detach(),
            d_step_best=d_step_best.detach(),
            best_beat_anchor=best_beat_t.detach(),
        )
        self.meta_buffer.append(rec)

        # Meta-update psi via batched compiled vmap(grad) (60x faster!) or fallback loop for warmup/lambda_path>0
        psi_snr_t = torch.zeros((), device=self.device, dtype=torch.float32)
        meta_loss_t = torch.zeros((), device=self.device, dtype=torch.float32)
        if not args.freeze_psi and len(self.meta_buffer) >= 1:
            if self._compiled_batched_meta_fn is not None and len(self.meta_buffer) == args.meta_window:
                recs = list(self.meta_buffer)
                with torch.no_grad():
                    psi_snr_t, meta_loss_t = self._run_graphed_meta_step(
                        torch.stack([r.ctx.channels for r in recs], dim=0),
                        torch.stack([r.ctx.c_node_critic for r in recs], dim=0),
                        torch.stack([r.ctx.node_stats for r in recs], dim=0),
                        torch.stack([r.ctx.c_glob_base for r in recs], dim=0),
                        torch.stack([r.ctx.theta_norm for r in recs], dim=0),
                        torch.stack([r.ctx.layer_rms for r in recs], dim=0),
                        torch.stack([r.s_hist for r in recs], dim=0),
                        torch.stack([r.d_step_star for r in recs], dim=0),
                        torch.stack([r.d_step_scale for r in recs], dim=0),
                        torch.stack([r.z_best for r in recs], dim=0),
                        torch.stack([r.d_step_best for r in recs], dim=0),
                        torch.stack([r.best_beat_anchor for r in recs], dim=0),
                    )
                self.meta_steps += 1
            else:
                per_wave_grads: list[list[torch.Tensor]] = []
                wave_losses: list[torch.Tensor] = []
                for w_rec in self.meta_buffer:
                    loss_w = compute_wave_meta_loss(
                        self.u_psi,
                        self.layout,
                        self.k1,
                        w_rec,
                        beta_lcb=args.beta_lcb,
                        lambda_path=args.lambda_path,
                        lambda_prop=args.lambda_prop,
                        lambda_wd=args.lambda_wd,
                    )
                    grads_w = torch.autograd.grad(loss_w, self.psi_params, allow_unused=True)
                    clean_grads = [
                        (g.detach() if g is not None else torch.zeros_like(p))
                        for g, p in zip(grads_w, self.psi_params)
                    ]
                    per_wave_grads.append(clean_grads)
                    wave_losses.append(loss_w.detach())

                mean_grads, snr_gates = compute_unbiased_snr_gates(per_wave_grads)
                psi_snr_t = ema_free_muon_step(
                    self.psi_params,
                    mean_grads,
                    snr_gates,
                    lr=args.psi_lr,
                    lr_1d_mult=args.psi_lr_1d_mult,
                ).detach()
                meta_loss_t = torch.stack(wave_losses).mean()
                self.meta_steps += 1

        # Pure-GPU FIFO diagnostic ring & s_hist token update (ZERO .item() syncs!)
        ctx_m: OperatorContext = proposal["ctx_m"]
        risk_t = ctx_m.log_grad_ratio.detach()
        anchor_gate_t = proposal["anchor_gate_t"]
        leap_ratio_t = proposal["leap_norm_ratio_t"]

        with torch.no_grad():
            self._diag_risk[self._diag_ptr] = risk_t
            self._diag_gate[self._diag_ptr] = anchor_gate_t
            self._diag_noop_win[self._diag_ptr] = noop_won_t
            self._diag_leap_win[self._diag_ptr] = leap_won_t
            self._diag_ptr = (self._diag_ptr + 1) % self._diag_cap
            self._diag_len = min(self._diag_len + 1, self._diag_cap)

            k1_diag_raw = self.k1.diagnostics()
            shock_raw = k1_diag_raw.get("k1/p_reset", torch.zeros((), device=self.device))
            critic_shock_t = (
                shock_raw.detach().clamp(-10.0, 10.0)
                if isinstance(shock_raw, torch.Tensor)
                else torch.tensor(max(-10.0, min(10.0, float(shock_raw))), device=self.device)
            )
            self._valid_frac_pin.fill_(float(np.mean(nd_end)))
            self._valid_frac_gpu.copy_(self._valid_frac_pin, non_blocking=(self.device.type == "cuda"))
            valid_frac_t = self._valid_frac_gpu

            y_anc_n = ((y_anchor - y_noop) / tau_q).clamp(-10.0, 10.0)
            y_best_n = ((y_best - y_anchor) / tau_q).clamp(-10.0, 10.0)
            y_half_n = ((y_half - y_noop) / tau_q).clamp(-10.0, 10.0)
            y_std_n = (y_std / tau_q).clamp(-10.0, 10.0)

            token = torch.stack(
                [
                    y_anc_n,
                    y_best_n,
                    y_half_n,
                    beat_noop_t,
                    noop_won_t,
                    leap_won_t,
                    anchor_gate_t,
                    leap_ratio_t.clamp_max(10.0),
                    commit_rel_t.clamp_max(2.0),
                    g_real_t,
                    ctx_m.cos_gq_gu.detach(),
                    ctx_m.cos_gq_gsafe.detach(),
                    risk_t,
                    critic_shock_t,
                    psi_snr_t,
                    adv_clamped.mean(),
                    adv_clamped.max(),
                    adv_clamped.min(),
                    y_std_n,
                    valid_frac_t,
                    ctx_m.c_glob_base[14].detach(),
                    ctx_m.c_glob_base[16].detach(),
                    ctx_m.c_glob_base[18].detach(),
                    ctx_m.c_glob_base[19].detach(),
                ],
                dim=0,
            )
            self.s_hist = torch.cat([self.s_hist[1:], token.unsqueeze(0)], dim=0)
            leap_win_rate_t = self._diag_leap_win[: self._diag_len].mean()
            self._last_wave_vec = torch.stack(
                [
                    y_anc_n,
                    y_best_n,
                    y_std_n,
                    beat_noop_t,
                    critic_shock_t,
                    leap_win_rate_t,
                    anchor_gate_t,
                    commit_rel_t,
                    g_real_t,
                ],
                dim=0,
            )

        if not collect_metrics:
            return {}

        # Single packed GPU->CPU metrics sync ONLY on log waves!
        with torch.no_grad():
            n_d = self._diag_len
            if n_d >= 4:
                rx = self._diag_risk[:n_d]
                gy = -self._diag_gate[:n_d]
                rx_c = rx - rx.mean()
                gy_c = gy - gy.mean()
                denom = (rx_c.square().sum() * gy_c.square().sum()).sqrt()
                brake_corr_t = torch.where(denom > 1e-12, (rx_c * gy_c).sum() / denom.clamp_min(1e-12), torch.zeros_like(denom))
            else:
                brake_corr_t = torch.zeros((), device=self.device)

            noop_win_frac_t = self._diag_noop_win[:n_d].mean()
            metrics_tensors: dict[str, torch.Tensor] = {
                "ngo/proactive_brake_corr": brake_corr_t,
                "ngo/anchor_gate": anchor_gate_t,
                "ngo/noop_win_frac": noop_win_frac_t,
                "ngo/nonlocal_leap_win_rate": leap_win_rate_t,
                "ngo/leap_norm_ratio": leap_ratio_t,
                "ngo/psi_snr_gate": psi_snr_t,
                "ngo/y_anchor_minus_noop": y_anchor - y_noop,
                "ngo/y_best_minus_anchor": y_best - y_anchor,
                "ngo/beat_noop_frac": beat_noop_t,
                "ngo/commit_rel_norm": commit_rel_t,
                "ngo/g_real": g_real_t,
                "ngo/meta_loss": meta_loss_t,
                "ngo/alpha_0": F.softplus(self.u_psi.alpha_0),
                "ngo/log_grad_ratio": risk_t,
                "ngo/cos_gq_gu": ctx_m.cos_gq_gu.detach(),
                "ngo/cos_gq_gsafe": ctx_m.cos_gq_gsafe.detach(),
            }
            for k, v in k1_diag_raw.items():
                if isinstance(v, torch.Tensor):
                    metrics_tensors[k] = v
            out = gather_metrics(metrics_tensors)
            for k, v in k1_diag_raw.items():
                if not isinstance(v, torch.Tensor) and isinstance(v, (int, float)):
                    out[k] = float(v)
            for k, v in critic_metrics.items():
                if k not in out:
                    out[k] = float(v)
        return out

    def checkpoint_state(self, obs_norm: TrackingPooledObsNorm, global_step: int) -> dict[str, Any]:
        return {
            "version": 1,
            "implementation_sha256": IMPLEMENTATION_SHA256,
            "args": vars(self.args),
            "global_step": int(global_step),
            "wave_count": int(self.wave_count),
            "critic_steps": int(self.critic_steps),
            "meta_steps": int(self.meta_steps),
            "theta": self.theta.detach().cpu(),
            "delta_prev": self.delta_prev.detach().cpu(),
            "u_psi": {k: v.detach().float().cpu() for k, v in self.u_psi.state_dict().items()},
            "critic": {k: v.detach().float().cpu() for k, v in self.k1.critic.state_dict().items()},
            "s_hist": self.s_hist.detach().cpu(),
            "obs_norm": {
                "means": obs_norm.means.copy(),
                "variances": obs_norm.variances.copy(),
                "counts": obs_norm.counts.copy(),
            },
        }


# ---------------------------------------------------------------------------
# Deterministic Anchor Evaluation (Strictly 1 Forward Pass) & Checkpointing
# ---------------------------------------------------------------------------


def evaluate(
    host_policy: NGOMultiEnvHostPolicy,
    obs_norm: TrackingPooledObsNorm,
    eval_envs: gym.vector.VectorEnv,
    obs_lift: str,
    action_mid: np.ndarray,
    action_half: np.ndarray,
    eval_seed: int,
) -> tuple[float, float]:
    """Deterministic evaluation of anchor theta_k under frozen obs_norm (1 forward pass/step)."""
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
        raw_actions = host_policy.forward_single(obs_in)
        env_actions = np.ascontiguousarray(action_mid + action_half * raw_actions, dtype=np.float32)
        nxt, rews, terms, truncs, _ = step_fn(env_actions)
        returns[active] += rews[active]
        lengths[active] += 1
        done = np.logical_or(terms, truncs)
        active &= ~done
        states = np.asarray(nxt, dtype=np.float32)
    return float(returns.mean()), float(lengths.mean())


def save_checkpoint(run_dir: Path, payload: dict[str, Any], tag: str) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"checkpoint_{tag}.pt"
    tmp = run_dir / f".checkpoint_{tag}.pt.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------
# Main Online Reality-Grounded Training Loop
# ---------------------------------------------------------------------------


def train(args: Args) -> dict[str, Any]:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for neuron_graph_opt_v1")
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

    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "eval_returns": [],
        "checkpoints": [],
        "episode_returns": [],
    }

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
        act_dim = int(np.prod(envs.single_action_space.shape))
        act_low = np.asarray(envs.single_action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(envs.single_action_space.high, dtype=np.float32).reshape(-1)
        act_mid = 0.5 * (act_low + act_high)
        act_half = 0.5 * (act_high - act_low)

        obs_norm = TrackingPooledObsNorm(args.num_envs, raw_obs_shape, clip=None)
        agent = NGOAgent(raw_obs_dim, act_dim, args, device)
        host_policy = NGOMultiEnvHostPolicy(agent.layout, args.num_envs, device)
        host_policy.set_anchor(agent.theta)
        host_policy.set_candidates(agent.theta.unsqueeze(0).expand(args.num_envs, -1))

        transfer = RolloutTransfer(
            args.wave_horizon,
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

        wave_transitions = args.num_envs * args.wave_horizon
        num_waves = max(0, (args.total_timesteps - global_step) // wave_transitions)
        next_eval_step = args.eval_freq if args.eval_freq > 0 else 0
        next_ckpt_step = args.checkpoint_interval if args.checkpoint_interval > 0 else 0
        last_saved_step = -1
        train_start_time = time.perf_counter()
        train_start_step = global_step
        last_log_time = train_start_time
        last_log_step = global_step

        last_metrics: dict[str, float] = {}
        mode_tag = "ctrl_freeze_psi" if args.freeze_psi else "ngo_v1"

        for wave in range(1, num_waves + 1):
            if stopping["signal"] is not None:
                break

            ready = agent.replay.size >= args.learning_starts
            proposal: dict[str, Any] | None = None

            if ready:
                with timer.span("update", use_cuda=False):
                    proposal = agent.propose_wave_candidates(global_step)
                    host_policy.set_candidates(proposal["w_cand"])

            # Per-env clean prefix tracking for Y_safe (never mixes two episodes across mid-wave resets)
            s_0_raw = raw_obs_curr.copy()
            s_end_raw = raw_obs_curr.copy()
            r_disc = np.zeros(args.num_envs, dtype=np.float64)
            gamma_pow = np.ones(args.num_envs, dtype=np.float64)
            nd_end = np.ones(args.num_envs, dtype=np.float64)
            alive = np.ones(args.num_envs, dtype=bool)

            for step in range(args.wave_horizon):
                with timer.span("rollout", use_cuda=False):
                    if ready:
                        obs_in = lift_obs_np(next_obs_norm, raw_obs_curr, args.obs_lift)
                        policy_action = host_policy.forward_per_env(obs_in)
                    else:
                        policy_action = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
                    env_action = np.ascontiguousarray(act_mid + act_half * policy_action, dtype=np.float32)

                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = rollout_step(env_action)

                with timer.span("rollout", use_cuda=False):
                    next_obs_norm, _ = obs_norm.normalize_step(raw_next_obs, terms, truncs, infos)
                    raw_trans = obs_norm.raw_transition

                    # Update clean single-episode prefix for Y_safe
                    if alive.any():
                        r_disc[alive] += gamma_pow[alive] * raw_reward[alive]
                        gamma_pow[alive] *= args.gamma
                        s_end_raw[alive] = raw_trans[alive]
                        term_alive = alive & terms
                        trunc_alive = alive & (~terms) & truncs
                        if term_alive.any():
                            nd_end[term_alive] = 0.0
                            alive[term_alive] = False
                        if trunc_alive.any():
                            nd_end[trunc_alive] = 1.0
                            alive[trunc_alive] = False

                    transfer.push(
                        step,
                        raw_reward,
                        terms,
                        truncs,
                        transition_observations=raw_trans,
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
                                    summary["episode_returns"].append((global_step, ep_r))
                                    writer.add_scalar("charts/episodic_return", ep_r, global_step)
                                    writer.add_scalar("charts/episodic_length", ep_l, global_step)
                                    if idx_i == 0:
                                        writer.add_scalar("charts/env0_return", ep_r, global_step)

            with timer.span("update", use_cuda=False):
                batch = transfer.upload()
                s_flat, a_flat, s_next_flat, r_flat, gam_flat = compute_n_step_wave_batch(
                    batch.fields["observations"],
                    batch.fields["actions"],
                    batch.transition_observations,
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
                    gamma=args.gamma,
                    n_step=args.n_step,
                )
                agent.replay.add_batch(s_flat, a_flat, s_next_flat, r_flat, batch.terminations.reshape(-1), gamma_eff=gam_flat)
                agent.sync_obs_stats(obs_norm)

                did_update = agent.replay.size >= args.learning_starts
                should_log_wave = did_update and (wave % args.log_interval_waves == 0 or wave == num_waves)
                if did_update:
                    critic_metrics = agent.update_critic(
                        args.critic_updates_per_wave, collect_metrics=should_log_wave
                    )
                    if proposal is not None:
                        m_wave = agent.finish_wave(
                            proposal,
                            s_0_raw,
                            s_end_raw,
                            r_disc,
                            gamma_pow,
                            nd_end,
                            critic_metrics=critic_metrics,
                            collect_metrics=should_log_wave,
                        )
                        if m_wave:
                            last_metrics = m_wave

            should_log = should_log_wave and bool(last_metrics)
            if should_log:
                for k, v in last_metrics.items():
                    if not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)

                now_t = time.perf_counter()
                elapsed = max(now_t - train_start_time, 1e-6)
                sps = (global_step - train_start_step) / elapsed
                inst_sps = (global_step - last_log_step) / max(now_t - last_log_time, 1e-6)
                last_log_time = now_t
                last_log_step = global_step
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("charts/inst_SPS", inst_sps, global_step)
                writer.add_scalar("training/replay_size", agent.replay.size, global_step)
                writer.add_scalar("training/critic_steps", agent.critic_steps, global_step)
                writer.add_scalar("training/meta_steps", agent.meta_steps, global_step)
                stats = timer.summary()
                for phase_name in ("env", "rollout", "update", "eval"):
                    if phase_name in stats:
                        writer.add_scalar(f"timing/{phase_name}_s", stats[phase_name]["total_s"], global_step)
                timer.reset()

                print(
                    f"[{mode_tag}] step={global_step} wave={agent.wave_count} SPS={int(sps)} ({int(inst_sps)} inst) "
                    f"gate={last_metrics.get('ngo/anchor_gate', 0.0):.3f} "
                    f"brake_r={last_metrics.get('ngo/proactive_brake_corr', 0.0):.3f} "
                    f"noop_w={last_metrics.get('ngo/noop_win_frac', 0.0):.2f} "
                    f"leap_w={last_metrics.get('ngo/nonlocal_leap_win_rate', 0.0):.2f} "
                    f"leap_r={last_metrics.get('ngo/leap_norm_ratio', 0.0):.3f} "
                    f"snr={last_metrics.get('ngo/psi_snr_gate', 0.0):.3f} "
                    f"y_anc={last_metrics.get('ngo/y_anchor_minus_noop', 0.0):.2f} "
                    f"y_bst={last_metrics.get('ngo/y_best_minus_anchor', 0.0):.2f}",
                    flush=True,
                )

            if args.eval_freq > 0 and global_step >= next_eval_step:
                host_policy.set_anchor(agent.theta)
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
                    f"[{mode_tag} EVAL] step={global_step} eval_ret={eval_ret:.1f} "
                    f"eval_len={eval_len:.0f} SPS={int(sps)}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

            ckpt_due = args.checkpoint_interval > 0 and global_step >= next_ckpt_step
            if args.save_model and (ckpt_due or stopping["signal"] is not None):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step), tag)
                summary["checkpoints"].append(str(path))
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        if args.save_model and global_step != last_saved_step:
            tag = "signal" if stopping["signal"] is not None else "final"
            path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step), tag)
            summary["checkpoints"].append(str(path))

        elapsed_total = max(time.perf_counter() - train_start_time, 1e-6)
        summary["global_step"] = global_step
        summary["sps"] = (global_step - train_start_step) / elapsed_total
        summary["wave_count"] = agent.wave_count
        summary["critic_steps"] = agent.critic_steps
        summary["meta_steps"] = agent.meta_steps
        summary["replay_size"] = agent.replay.size
        summary["last_metrics"] = last_metrics
        summary["agent"] = agent
        summary["obs_norm"] = obs_norm
        summary["host_policy"] = host_policy

    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
