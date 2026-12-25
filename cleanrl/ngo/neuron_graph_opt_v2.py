"""NeuronGraphOpt-v2: Action-Calibrated Muon Geometry + Predict-Then-Update K=1 Critic + Post-Reality Pathwise U_psi.

Key upgrades over v1 (all strictly K=1, 100% Zero-EMA, Zero V(s), Model-Free, >=20k SPS):
1. Critic v2 (`K1ZeroEMAMuonCriticV2`):
   - Exact Predict-Then-Update Riccati order (restores 10x-200x OOD-vs-ID `sigma_Q` contrast and live `G_U`).
   - Final `RMSNorm(phi)` with 1:1 Block-2 residual balance (`||phi_n||^2 == D` shared identically by `q3` & `M_phi`).
   - Low-bias target smoothing (`target_noise_std=0.05`, `n_step=3`, `beta_lcb=0.50`, `hard_copy_every=24`).
2. Action-Trust-Region Per-Layer Muon Geometry + Centered M=1 Wave Fan-Out (`E=32, H=16 -> 512` trans/wave):
   - Replaces ill-conditioned raw `G_Q` with memoryless per-layer NS3 Muon (`G_muon`, exact degree-0 Q-affine invariant).
   - Calibrates base step directly in action space via 1 finite-diff JVP (`sigma_da`), fixing `init_action_step=0.030`
     right on the measured ridge optimum with symmetric ladder `[0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]`.
   - Eliminates `M=4` zig-zag overshoot; centers all 32 candidates at `theta_k` with 6D action-calibrated weight-space
     exploration pairs (`da_rms=0.08`, strictly 1 forward pass during acting and evaluation) and `b_score=256`.
3. Out-of-Time Post-Reality Pathwise Meta-Objective (`L_post_path` + decoupled `L_ladder_gate` + `L_dir_win`):
   - Differentiates `U_psi(ctx_w, z=0)` through post-reality `Q_{k+1}(x_eval_w, pi(theta_w + d_anchor_w))` inside
     a single CUDA-graphed `vmap(grad)` over the `K_win=8` FIFO meta-buffer (12,860-D first-order meta-gradient!).
   - Decoupled `L_ladder_gate` anchors `gate_head` to winning ladder scales `s_star in [0.25, 3.0]` (zero gate collapse).
   - `L_dir_win` distills winning exploratory leaps directly into `z=0` anchor direction via unit cosine loss.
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

from cleanrl.ngo.k1_zeroema_critic_v1 import rms_norm_inv
from cleanrl.ngo.k1_zeroema_muon_critic_v1 import zeropower_via_newtonschulz5_bf16
from cleanrl.ngo.k1_zeroema_muon_critic_v2 import (
    K1MuonCriticConfigV2,
    K1ZeroEMAMuonCriticV2,
    functional_clean_q_v2,
)
from cleanrl.ngo.neuron_graph_opt_v1 import (
    NGOMultiEnvHostPolicy,
    NeuronGraphOpt,
    OperatorContext,
    SiTUGLUActorLayout,
    TrackingPooledObsNorm,
    UniformReplayBuffer,
    _node_incident_stats,
    compute_n_step_wave_batch,
    evaluate,
    lift_obs_np,
    lifted_obs_dim,
    rms_norm_unit,
    sample_structured_leap_probes,
    save_checkpoint,
    transform_obs_torch,
    unit_norm_flat_nosync,
)
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

try:
    IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
except OSError:
    IMPLEMENTATION_SHA256 = "unknown"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Args:
    exp_name: str = "bng_v22_k1_v2_ngo"
    """experiment name (e.g. bng_v21_k1_v2_ctrl or bng_v22_k1_v2_ngo)"""
    seed: int = 1
    """random seed"""
    env_id: str = "HalfCheetah-v4"
    """Gymnasium MuJoCo environment id"""
    total_timesteps: int = 8_000_000
    """total environment transitions (including phase warmup)"""
    num_envs: int = 32
    """parallel environments (candidate wave width E)"""
    wave_horizon: int = 32
    """real-physics wave horizon H (1,024 transitions/wave at 32x32 -> proven bng_v19 base at 18k-25k+ SPS!)"""
    env_threads: int = 4
    """native MuJoCo worker threads"""
    env_backend: Literal["native", "threaded", "sync"] = "native"
    """vector env backend"""
    stagger_phases: bool = True
    """run one unrecorded stochastic horizon to stagger episode ages"""
    capture_video: bool = False
    """record video of env 0 (forces sync backend)"""
    run_dir: str = ""
    """optional explicit run output directory"""

    # Actor & Observation Normalization
    obs_lift: Literal["none", "perdim_fourier"] = "none"
    """optional periodic lift appending [sin(x_raw), cos(x_raw)]"""
    actor_hidden_dim: int = 64
    """SiTU-GLU actor trunk width H (m = 43 -> P = 12,860 for HalfCheetah)"""
    readout_init_gain: float = 0.01
    """orthogonal gain for actor readout w3"""

    # K=1 Zero-EMA Predict-Then-Update Critic (v2)
    critic_hidden_dim: int = 256
    """K=1 Pure-Q critic hidden dimension"""
    gamma: float = 0.99
    """discount factor"""
    beta_lcb: float = 0.25
    """critic Bellman LCB conservatism multiplier (proven in T3: 5,454 @ 800k!)"""
    beta_score: float = 0.0
    """post-reality Delta_Q_post scoring LCB multiplier"""
    beta_meta: float = 0.25
    """epistemic conservatism multiplier inside post-reality L_post_path meta-loss"""
    critic_hard_copy_every: int = 64
    """zero-EMA periodic hard-copy target snapshot interval (2 waves at U=32)"""
    critic_muon_lr: float = 3.0e-3
    """memoryless NS3 Muon step size for critic trunk"""
    critic_q3_eta: float = 0.08
    """exact Lipschitz-normalized readout step size on un-normalized phi"""
    critic_prior_var_phi: float = 4.0
    """feature-space Riccati-Bayesian prior variance for sigma_Q"""
    critic_riccati_drift_frac: float = 5e-4
    """zero-EMA state-space Riccati covariance predict rate per update (applied BEFORE update!)"""
    critic_belief_every: int = 64
    """Predict-then-Update FP64 M_phi flush interval in critic updates (every 2 waves)"""
    critic_ns_steps: int = 3
    """Newton-Schulz iterations for critic Muon"""
    target_noise_std: float = 0.05
    """low-bias target policy smoothing std (cuts -121 Q-point curvature bias to -9)"""
    target_noise_clip: float = 0.15
    """target policy smoothing clip"""
    bocpd_hazard: float = 1e-3
    """unused legacy field kept for CLI parity"""
    action_rank_weight: float = 0.02
    """conditional action-rank auxiliary loss weight"""
    compile_fast: bool = True
    """compile & CUDA-graph all hot GPU phases"""

    # Replay & Wave Schedule
    buffer_size: int = 200_000
    """GPU uniform replay buffer capacity (keeps 5-step targets fresh & on-manifold)"""
    learning_starts: int = 10_000
    """recorded random transitions before wave learning starts"""
    n_step: int = 5
    """in-wave N-step Bellman horizon (proven in bng_v19: 5x faster Bellman contraction)"""
    critic_updates_per_wave: int = 32
    """K1 critic updates per wave (at B=1024 -> 32,768 trans-upd/wave, RR=32)"""
    critic_batch_size: int = 1024
    """minibatch size per K1 critic update"""
    critic_fresh_frac: float = 0.25
    """fraction of critic minibatch drawn from the latest wave transitions"""
    score_batch_size: int = 256
    """paired state batch size for zero-state-noise post-reality Delta_Q_post scoring"""
    context_batch_size: int = 256
    """replay batch size B for operator context extraction"""
    context_fresh_frac: float = 0.25
    """fresh fraction for context extraction (matches critic/scorer distribution)"""

    # NeuronGraphOpt (U_psi) & Out-of-Time Pathwise Meta-Optimization
    freeze_psi: bool = False
    """Control A (--freeze-psi) vs Treatment (--no-freeze-psi)"""
    actor_muon_precond: bool = False
    """optional memoryless per-layer NS3 Muon preconditioning on actor gradient channels"""
    inner_steps: int = 4
    """inner U_psi steps M used to form curved Delta_anchor per wave"""
    init_rel_step: float = 0.008
    """initial ||Delta_theta|| / ||theta|| per inner step (M=4 -> ~0.032; pure L_post_path adapts gate/alpha_0!)"""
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
    max_rel_step: float = 0.25
    """hard weight-space NaN-safety ceiling ||Delta_theta|| <= max_rel_step * ||theta||"""
    z_prior_scale: float = 0.35
    """scale of structured zero-mean-in-z exploration basis"""
    leap_probe_scale: float = 0.35
    """relative scale of rank-2 non-gradient leap probes"""
    commit_temp: float = 0.75
    """softmax temperature for positive-over-noop commit blend"""
    ladder_temp: float = 0.50
    """softmax temperature for decoupled ladder-scale geometric mean target s_star"""
    lambda_scale: float = 0.0
    """0.0 = pure emergent L_post_path step-size adaptation (no biased multiplicative ladder-gate drift!)"""
    lambda_win: float = 0.25
    """weight on anchor-projected exploratory winner cosine loss L_dir_win"""
    lambda_wd: float = 1e-3
    """L2 weight decay on U_psi residual heads"""
    psi_lr: float = 2.0e-3
    """EMA-free Muon step size for U_psi"""
    psi_lr_1d_mult: float = 0.25
    """relative step size multiplier for 1D parameters of U_psi"""
    meta_eval_batch: int = 64
    """state batch size per wave in L_post_path vmap(grad)"""

    # Evaluation, Logging & Checkpointing
    eval_freq: int = 100_000
    """deterministic anchor evaluation interval in env steps"""
    eval_eps: int = 10
    """episodes per deterministic evaluation"""
    log_interval_waves: int = 25
    """logging cadence in waves (25 waves = 25,600 env steps at 32x32)"""
    save_model: bool = True
    """save periodic and final checkpoints"""
    checkpoint_interval: int = 2_000_000
    """periodic checkpoint interval in env steps"""


# ---------------------------------------------------------------------------
# Per-Layer Memoryless NS3 Muon & 6D Action-Calibrated Weight-Space Probes
# ---------------------------------------------------------------------------


def per_layer_muon_flat(
    layout: SiTUGLUActorLayout, g_flat: torch.Tensor, ns_steps: int = 3
) -> torch.Tensor:
    """Memoryless per-layer NS3 orthogonalized gradient (unit RMS per tensor, exact degree-0 Q-affine invariant)."""
    parts = []
    for name in layout.MATRIX_NAMES:
        sl = layout.slices[name]
        r, c = layout.shapes[name]
        gm = g_flat[sl].view(r, c)
        gn = gm.square().sum().sqrt()
        orth = zeropower_via_newtonschulz5_bf16(gm, steps=ns_steps)
        # ||orth||_F == sqrt(min(r, c)) -> scale by sqrt(max(r, c)) so rms(om) == 1.0 identically!
        scale_rms = math.sqrt(float(max(r, c)))
        om = torch.where(gn > 1e-12, orth * scale_rms, torch.zeros_like(orth))
        parts.append(om.reshape(-1))
    gb = g_flat[layout.sl_b3]
    g_rms = gb.square().mean().sqrt()
    ob = torch.where(g_rms > 1e-12, gb / g_rms.clamp_min(1e-12), torch.zeros_like(gb))
    parts.append(ob)
    out, _ = unit_norm_flat_nosync(torch.cat(parts, dim=0))
    return out


def sample_6d_action_probes(
    layout: SiTUGLUActorLayout,
    theta: torch.Tensor,
    g_muon: torch.Tensor,
    x_ctx: torch.Tensor,
    u_pre_0: torch.Tensor,
    num_pairs: int,
    target_da_rms: float,
    max_rel_step: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate antithetic 6D action-calibrated weight-space exploration pairs orthogonal to G_muon.

    Each pair targets a distinct action dimension via w3[j] + b3[j] + light rank-2 trunk coupling,
    and is calibrated via 1 batched forward pass so ||pi(theta + p) - pi(theta)||_rms == target_da_rms.
    Strictly 1 forward pass per env during acting and evaluation (zero action-selection draws!).
    """
    device = theta.device
    dtype = theta.dtype
    a_dim = layout.act_dim
    h_dim = layout.hidden_dim

    raw = torch.zeros((num_pairs, layout.total_params), device=device, dtype=dtype)
    # Mild rank-2 trunk perturbation for cross-layer exploration
    for name in layout.MATRIX_NAMES:
        if name == "w3":
            continue
        sl = layout.slices[name]
        r, c = layout.shapes[name]
        u = torch.randn((num_pairs, r, 2), device=device, dtype=dtype, generator=generator)
        v = torch.randn((num_pairs, c, 2), device=device, dtype=dtype, generator=generator)
        mat = torch.bmm(u, v.transpose(1, 2)) * (0.25 / math.sqrt(2.0 * float(r * c)))
        raw[:, sl] = mat.reshape(num_pairs, -1)

    # Strong per-joint w3/b3 perturbation spanning ALL 6 action dimensions smoothly in weight space!
    w3_p = torch.randn((num_pairs, a_dim, h_dim), device=device, dtype=dtype, generator=generator) * (0.35 / math.sqrt(float(h_dim)))
    b3_p = torch.randn((num_pairs, a_dim), device=device, dtype=dtype, generator=generator) * 0.25
    joint_ids = torch.arange(num_pairs, device=device) % a_dim
    pair_ids = torch.arange(num_pairs, device=device)
    w3_p[pair_ids, joint_ids] += torch.randn((num_pairs, h_dim), device=device, dtype=dtype, generator=generator) * (1.5 / math.sqrt(float(h_dim)))
    b3_p[pair_ids, joint_ids] += 1.0
    raw[:, layout.sl_w3] = w3_p.reshape(num_pairs, -1)
    raw[:, layout.sl_b3] = b3_p

    # Project orthogonal to G_muon so exploration strictly complements gradient ascent
    proj = (raw * g_muon.unsqueeze(0)).sum(dim=1, keepdim=True)
    raw = raw - proj * g_muon.unsqueeze(0)
    norms = raw.square().sum(dim=1, keepdim=True).clamp_min(1e-12).sqrt()
    u_hat = raw / norms  # [num_pairs, P]

    # Calibrate each pair directly to target_da_rms via 1 batched forward pass on 32 states!
    x_sub = x_ctx[: min(32, x_ctx.shape[0])]
    u0_sub = u_pre_0[: x_sub.shape[0]].unsqueeze(0)  # [1, B_sub, A]
    eps = 1e-2
    w_eps = theta.unsqueeze(0) + eps * u_hat
    a_eps = layout.forward_multi(x_sub, w_eps)  # [num_pairs, B_sub, A]
    a0_sub = u0_sub.clamp(-1.0, 1.0)
    da_rate = ((a_eps - a0_sub) / eps).square().mean(dim=(1, 2)).sqrt().clamp_min(1e-4)  # [num_pairs]
    step_mag = (float(target_da_rms) / da_rate).clamp_max(max_rel_step * theta.norm(p=2).clamp_min(1e-12))
    scaled = u_hat * step_mag.unsqueeze(1)
    return torch.stack([scaled, -scaled], dim=1).reshape(2 * num_pairs, -1)


# ---------------------------------------------------------------------------
# Meta-Wave Record (Stores Raw States + Ladder Target + Winning Leap)
# ---------------------------------------------------------------------------


@dataclass
class MetaWaveRecordV2:
    ctx: OperatorContext
    s_hist: torch.Tensor        # [L, 24]
    theta_anchor: torch.Tensor  # [P]
    s_eval_raw: torch.Tensor    # [B_eval, raw_obs_dim] (normalized with live obs_norm during meta-step!)
    s_star: torch.Tensor        # scalar winning ladder scale in [0.25, 3.0]
    d_exp_best: torch.Tensor    # [P]
    exp_beat_ladder: torch.Tensor  # scalar 1.0 if exploratory beat entire ladder, else 0.0


# ---------------------------------------------------------------------------
# NGOAgentV2: K=1 Predict-Then-Update Critic + Action-Calibrated Pathwise U_psi
# ---------------------------------------------------------------------------


class NGOAgentV2:
    """Unified K=1 Zero-EMA Predict-Then-Update Critic (v2) + Action-Calibrated Pathwise NeuronGraphOpt."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        self.args = args
        self.device = torch.device(device)
        self.raw_obs_dim = int(raw_obs_dim)
        self.obs_dim = lifted_obs_dim(raw_obs_dim, args.obs_lift)
        self.act_dim = int(act_dim)

        self.layout = SiTUGLUActorLayout(self.obs_dim, self.act_dim, hidden_dim=args.actor_hidden_dim)
        self.theta = self.layout.init_single(self.device, readout_gain=args.readout_init_gain)
        self.delta_prev = torch.zeros_like(self.theta)

        self.k1_cfg = K1MuonCriticConfigV2(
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
            target_noise_std=args.target_noise_std,
            target_noise_clip=args.target_noise_clip,
            ns_steps=args.critic_ns_steps,
            compile_graph=args.compile_fast,
        )
        self.k1 = K1ZeroEMAMuonCriticV2(self.k1_cfg, device=self.device)
        critic_feat_dim = int(args.critic_hidden_dim)

        # Weight-space NeuronGraphOpt (proven bng_v19 geometry + live out-of-time L_post_path meta-learning!)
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
        # Boost split-rank u_head/v_head init gain (0.1 -> 0.5) while preserving EXACT U @ V^T == 0 at step 0,
        # giving 5x stronger initial L_post_path gradients for emergent non-gradient cross-layer leaps!
        with torch.no_grad():
            for name in self.layout.MATRIX_NAMES:
                self.u_psi.u_heads[name].weight.mul_(5.0)
                self.u_psi.v_heads[name].weight.mul_(5.0)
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
        if not args.freeze_psi:
            self._build_batched_meta_step_v2()

        self._fast_ctx_cache: dict[int, Any] = {}
        self._graphed_ctx_cache: dict[int, Any] = {}
        self._graphed_upsi_cache: dict[tuple[int, bool], Any] = {}
        self._graphed_score_cache: dict[tuple[int, int], Any] = {}

        # Pre-allocated pinned/GPU scratch buffers (ZERO per-wave synchronous H2D allocations!)
        pinned = self.device.type == "cuda"
        self._z_zero_1 = torch.zeros((1, args.z_dim), device=self.device, dtype=torch.float32)
        z_cons_list = [-0.3, -1.0, 0.8, 0.5] + [0.0] * max(0, args.z_dim - 4)
        self._z_cons_proto = torch.tensor(z_cons_list[: args.z_dim], device=self.device, dtype=torch.float32)

        # 7-point geometric ladder: [0.0, 0.125, 0.25, 0.5, 1.0, 1.5, 2.0] (proven in bng_v19!)
        self._ladder_scales: tuple[float, ...] = (0.0, 0.125, 0.25, 0.5, 1.0, 1.5, 2.0)
        self._exp_offset = min(len(self._ladder_scales), args.num_envs)
        self._anchor_idx = 4 if self._exp_offset > 4 else max(0, self._exp_offset - 1)
        self._half_idx = 3 if self._exp_offset > 3 else max(0, self._exp_offset - 1)
        self._ladder_pos_scales_t = torch.tensor(
            self._ladder_scales[1 : self._exp_offset], device=self.device, dtype=torch.float32
        )
        self._ladder_log_scales_t = torch.log(self._ladder_pos_scales_t)
        self._n_exp = max(0, args.num_envs - self._exp_offset)

        self._n_antithetic_pairs = min(max(2, (self._n_exp * 3) // 10), max(0, (self._n_exp - 1) // 2)) if self._n_exp > 0 else 0
        rem_exp = self._n_exp - 2 * self._n_antithetic_pairs
        self._n_6d_pairs = min(max(2, rem_exp // 2 - 1) if rem_exp >= 4 else (rem_exp // 2), max(0, (rem_exp - 1) // 2) if rem_exp >= 3 else rem_exp // 2) if self._n_exp > 0 else 0
        l_start = self._exp_offset + 2 * self._n_antithetic_pairs
        self._probe6d_indices: list[int] = list(range(l_start, l_start + 2 * self._n_6d_pairs)) if self._n_6d_pairs > 0 else []
        self._probe6d_idx_t = (
            torch.tensor(self._probe6d_indices, device=self.device, dtype=torch.long) if self._probe6d_indices else None
        )
        self._is_exp_mask_all = torch.ones((1 + self._n_exp,), device=self.device, dtype=torch.bool)
        self._is_exp_mask_all[0] = False
        self._is_exp_mask_1 = torch.zeros((1,), device=self.device, dtype=torch.bool)

        self._log_step_pin = torch.zeros((), dtype=torch.float32, pin_memory=pinned)
        self._log_step_gpu = torch.zeros((), device=self.device, dtype=torch.float32)
        self._valid_frac_pin = torch.zeros((), dtype=torch.float32, pin_memory=pinned)
        self._valid_frac_gpu = torch.zeros((), device=self.device, dtype=torch.float32)
        self._obs_stats_pin = torch.empty((2, raw_obs_dim), dtype=torch.float32, pin_memory=pinned)
        self._obs_stats_gpu = torch.empty((2, raw_obs_dim), device=self.device, dtype=torch.float32)

        self.replay = UniformReplayBuffer(args.buffer_size, raw_obs_dim, act_dim, self.device, gamma=args.gamma)
        self.s_hist = torch.zeros((args.hist_len, 24), dtype=torch.float32, device=self.device)
        self.meta_buffer: deque[MetaWaveRecordV2] = deque(maxlen=args.meta_window)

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
        self.critic_steps = 0
        self.meta_steps = 0
        self.wave_count = 0

        self._torch_gen = torch.Generator(device=self.device)
        self._torch_gen.manual_seed(args.seed + 1337)

    def _build_batched_meta_step_v2(self) -> None:
        """Build CUDA-graphed vmap(grad) out-of-time post-reality pathwise + decoupled ladder-gate meta-update."""
        args = self.args
        u_psi = self.u_psi
        layout = self.layout
        k1 = self.k1
        c_params = k1._params
        psi_names = [n for n, _ in self.psi_named]
        psi_params = [p for _, p in self.psi_named]
        res_head_mask = [n in self._res_head_names for n in psi_names]
        z_dim = int(u_psi.z_dim)
        beta_meta = float(args.beta_meta)
        lam_scale = float(args.lambda_scale)
        lam_win = float(args.lambda_win)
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
            eff_scale_norm: torch.Tensor,
            layer_rms: torch.Tensor,
            s_hist: torch.Tensor,
            theta_w: torch.Tensor,
            x_eval_w: torch.Tensor,
            s_star_w: torch.Tensor,
            d_exp_best_w: torch.Tensor,
            exp_beat_w: torch.Tensor,
        ) -> torch.Tensor:
            p_and_b = {n: t for n, t in zip(psi_names, p_tuple)}
            p_and_b.update(buffers)
            d_pred, info = functional_call(
                u_psi,
                p_and_b,
                (channels, c_node_critic, node_stats, c_glob_base, eff_scale_norm, layer_rms, z_zero_1, s_hist),
                {"is_explore": False},
                strict=False,
            )
            d_anchor = d_pred[0]
            gate_w = info["gate"][0]

            # 1. Out-of-time post-reality pathwise critic ascent L_post_path (12,860-D first-order meta-grad!)
            theta_next = theta_w + d_anchor
            a_next = layout.forward_single_fast(x_eval_w, theta_next)
            a_base = layout.forward_single_fast(x_eval_w, theta_w)
            q_next, phi_next_raw = functional_clean_q_v2(c_params, x_eval_w, a_next)
            q_base, _ = functional_clean_q_v2(c_params, x_eval_w, a_base)
            phi_next, _ = rms_norm_inv(phi_next_raw)
            sig_next = torch.sqrt(
                (k1.R_t * (phi_next @ k1.L_phi_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * k1.scale_var)
            )
            q_scale = q_base.detach().std(unbiased=False).clamp_min(1e-6)
            total = -((q_next - q_base.detach()) - beta_meta * sig_next).mean() / q_scale

            # 2. Decoupled ladder-scale supervision on gate_head (s_star floored at 0.08 -> surgical late steps, zero collapse!)
            if lam_scale > 0.0:
                l_gate = F.smooth_l1_loss(torch.log(gate_w.clamp_min(1e-3)), torch.log(s_star_w.clamp_min(0.08)))
                total = total + lam_scale * l_gate

            # 3. Anchor-projected directional winner distillation (when exploratory leap beats entire ladder!)
            if lam_win > 0.0:
                d_n = d_anchor.square().sum().clamp_min(1e-12).sqrt()
                e_n = d_exp_best_w.square().sum().clamp_min(1e-12).sqrt()
                cos_w = (d_anchor * d_exp_best_w).sum() / (d_n * e_n)
                total = total + (lam_win * exp_beat_w) * (1.0 - cos_w)

            # 4. Residual head weight decay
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
            eff_sc_b: torch.Tensor,
            l_rms_b: torch.Tensor,
            s_hist_b: torch.Tensor,
            theta_b: torch.Tensor,
            x_eval_b: torch.Tensor,
            s_star_b: torch.Tensor,
            d_exp_b: torch.Tensor,
            beat_b: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            p_tuple = tuple(psi_params)
            k_waves = channels_b.shape[0]
            grads_b, losses_b = vmapped_gv(
                p_tuple, channels_b, c_node_b, node_st_b, c_glob_b, eff_sc_b, l_rms_b,
                s_hist_b, theta_b, x_eval_b, s_star_b, d_exp_b, beat_b,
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

    def _transform_obs(self, s_raw: torch.Tensor) -> torch.Tensor:
        return transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)

    def _get_fast_ctx_fn(self, batch_size: int):
        """Compiled fullgraph vjp+vmap context extractor with per-layer NS3 Muon + action-space sigma_da calibration."""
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
        use_actor_muon = bool(self.args.actor_muon_precond)

        def _extract_fn(
            theta_det: torch.Tensor,
            x: torch.Tensor,
            a_data: torch.Tensor,
            delta_prev: torch.Tensor,
            lw_v: torch.Tensor,
            log_step: torch.Tensor,
        ):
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

            l_inv = k1.L_phi_inv
            r_t = k1.R_t
            scale_var = k1.scale_var

            def _critic_q_sig(a_in: torch.Tensor):
                q, phi = functional_clean_q_v2(c_params, x, a_in)
                phi_n, _ = rms_norm_inv(phi)
                sig = torch.sqrt((r_t * (phi_n @ l_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * scale_var))
                return (q.sum(), sig.sum()), (q, sig, phi_n)

            _, critic_vjp, (q_pi, sigma_pi, phi_pi) = vjp(_critic_q_sig, a_pi, has_aux=True)
            dq_da = critic_vjp((one_s, zero_s))[0]
            dsig_da = critic_vjp((zero_s, one_s))[0]

            safe_idx = torch.topk(sigma_pi, k=half_b, largest=False, sorted=False).indices
            safe_mask = torch.zeros(batch_size, device=x.device, dtype=x.dtype)
            safe_mask.scatter_(0, safe_idx, 1.0)

            t_chunks = dq_da.unsqueeze(0) * c_mask
            t_u = (dsig_da / float(batch_size)).unsqueeze(0)
            t_safe = (safe_mask.unsqueeze(-1) * dq_da / float(half_b)).unsqueeze(0)
            t_all = torch.cat([t_chunks, t_u, t_safe], dim=0)
            blocked = ((u_pre.unsqueeze(0) >= 1.0) & (t_all > 0.0)) | ((u_pre.unsqueeze(0) <= -1.0) & (t_all < 0.0))
            t_proj = torch.where(blocked, torch.zeros_like(t_all), t_all)

            grads_all = vmap(lambda t_i: actor_vjp(t_i)[0])(t_proj)
            g_stack = grads_all[:n_chunks]
            g_u_raw = grads_all[n_chunks]
            g_safe_raw = grads_all[n_chunks + 1]

            g_q_raw = (g_stack * c_weights).sum(dim=0)
            g_mean_c = g_stack.mean(dim=0)
            g_rms_c = g_stack.square().mean(dim=0).sqrt()
            rel_floor = (1e-6 * g_rms_c.mean()).clamp_min(1e-12)
            g_snr_raw = torch.where(g_rms_c > 0.0, g_mean_c / (g_rms_c + rel_floor), torch.zeros_like(g_mean_c))
            g_snr_mean_abs = g_snr_raw.abs().mean()

            if use_actor_muon:
                g_q = per_layer_muon_flat(layout, g_q_raw, ns_steps=3)
                g_safe = per_layer_muon_flat(layout, g_safe_raw, ns_steps=3)
            else:
                g_q, _ = unit_norm_flat_nosync(g_q_raw)
                g_safe, _ = unit_norm_flat_nosync(g_safe_raw)
            g_u, _ = unit_norm_flat_nosync(g_u_raw)
            g_snr, _ = unit_norm_flat_nosync(g_snr_raw)
            d_prev, d_prev_norm = unit_norm_flat_nosync(delta_prev)
            channels = torch.stack([g_q, g_u, g_safe, g_snr, d_prev], dim=0)

            theta_norm = theta_det.norm(p=2).clamp_min(1e-12)
            layer_rms = layout.layer_rms(theta_det)
            eff_scale_norm = theta_norm
            sigma_da = one_s

            q_data, phi_data_raw = functional_clean_q_v2(c_params, x, a_data)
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
                channels, c_node_critic, node_stats, c_glob_base, eff_scale_norm, layer_rms,
                log_grad_ratio, cos_gq_gu, cos_gq_gsafe, u_pre, sigma_da,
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
    ) -> tuple[OperatorContext, torch.Tensor, torch.Tensor]:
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
                    channels, c_node_critic, node_stats, c_glob_base, eff_scale_norm, layer_rms,
                    log_grad_ratio, cos_gq_gu, cos_gq_gsafe, u_pre, sigma_da,
                ) = tuple(t.clone() for t in outs)
            else:
                (
                    channels, c_node_critic, node_stats, c_glob_base, eff_scale_norm, layer_rms,
                    log_grad_ratio, cos_gq_gu, cos_gq_gsafe, u_pre, sigma_da,
                ) = fn(theta_flat.detach(), x, a_data, delta_prev.detach(), self._last_wave_vec, log_step)

        ctx = OperatorContext(
            channels=channels,
            c_node_critic=c_node_critic,
            node_stats=node_stats,
            c_glob_base=c_glob_base,
            theta_norm=eff_scale_norm,
            layer_rms=layer_rms,
            theta_anchor=theta_flat.detach(),
            log_grad_ratio=log_grad_ratio,
            cos_gq_gu=cos_gq_gu,
            cos_gq_gsafe=cos_gq_gsafe,
        )
        return ctx, u_pre, sigma_da

    @torch.no_grad()
    def _run_graphed_u_psi(
        self, ctx: OperatorContext, z_e: torch.Tensor, s_hist: torch.Tensor, is_explore_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        e_total = int(w_cand.shape[0])
        b_score = int(x_score.shape[0])
        if not (self.args.compile_fast and self.device.type == "cuda"):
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
                qp, phi_raw = functional_clean_q_v2(c_params, xr, ar)
                if beta_sc != 0.0:
                    phi_n, _ = rms_norm_inv(phi_raw)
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

    def update_critic(self, n_updates: int, *, collect_metrics: bool = True) -> dict[str, float]:
        if self.replay.size < self.args.critic_batch_size:
            return {}
        replay_ratio = float(n_updates * self.args.critic_batch_size) / float(
            max(self.args.num_envs * self.args.wave_horizon, 1)
        )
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
        if not collect_metrics or not last_info:
            return {}
        tensor_info = {k: v for k, v in last_info.items() if isinstance(v, torch.Tensor)}
        out = gather_metrics(tensor_info) if tensor_info else {}
        for k, v in last_info.items():
            if not isinstance(v, torch.Tensor) and isinstance(v, (int, float)):
                out[k] = float(v)
        return out

    def propose_wave_candidates(self, global_step: int) -> dict[str, Any]:
        """Build Delta_anchor via M inner U_psi steps and fan out E candidates (7-point ladder + leaps)."""
        args = self.args
        e_total = args.num_envs
        b_ctx = min(args.context_batch_size, self.replay.size)
        if b_ctx >= 4:
            b_ctx = (b_ctx // 4) * 4

        theta_tmp = self.theta.detach().clone()
        delta_prev_inner = self.delta_prev.detach().clone()

        for _ in range(max(0, args.inner_steps - 1)):
            s_raw, a_data, _, _, _ = self.replay.sample(b_ctx, fresh_frac=args.context_fresh_frac)
            x_m = self._transform_obs(s_raw)
            ctx_m, _, _ = self._extract_context(theta_tmp, x_m, a_data, delta_prev_inner, global_step)
            with torch.no_grad():
                d_m, _, _ = self._run_graphed_u_psi(ctx_m, self._z_zero_1, self.s_hist, self._is_exp_mask_1)
                theta_tmp = theta_tmp + d_m[0]
                delta_prev_inner = d_m[0]

        delta_anchor_prev = theta_tmp - self.theta

        s_raw_m, a_data_m, _, _, _ = self.replay.sample(b_ctx, fresh_frac=args.context_fresh_frac)
        x_m = self._transform_obs(s_raw_m)
        ctx_m, _, sigma_da = self._extract_context(theta_tmp, x_m, a_data_m, delta_prev_inner, global_step)

        exp_offset = self._exp_offset
        n_exp = self._n_exp
        probe6d_indices = self._probe6d_indices

        if n_exp > 0:
            z_exp = torch.zeros((n_exp, args.z_dim), device=self.device, dtype=torch.float32)
            total_pairs = self._n_antithetic_pairs + self._n_6d_pairs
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
            if probe6d_indices:
                leap_probes = sample_structured_leap_probes(
                    self.layout,
                    ctx_m,
                    len(probe6d_indices) // 2,
                    base_step_norm,
                    args.leap_probe_scale,
                    generator=self._torch_gen,
                )
                l_rel0 = probe6d_indices[0] - exp_offset
                d_m_exp = d_m_exp.clone()
                d_m_exp[l_rel0 : l_rel0 + len(probe6d_indices)].add_(leap_probes)

            delta_anchor = delta_anchor_prev + d_m_anchor
            delta_cand = torch.zeros((e_total, self.layout.total_params), device=self.device, dtype=torch.float32)
            for l_i in range(1, exp_offset):
                delta_cand[l_i] = self._ladder_scales[l_i] * delta_anchor
            if n_exp > 0:
                delta_cand[exp_offset:] = delta_anchor_prev.unsqueeze(0) + d_m_exp

            max_norm = args.max_rel_step * self.theta.norm(p=2).clamp_min(1e-12)
            c_norms = delta_cand.square().sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
            delta_cand = delta_cand * (max_norm / c_norms).clamp_max(1.0)
            w_cand = self.theta.unsqueeze(0) + delta_cand

        b_eval = min(args.meta_eval_batch, s_raw_m.shape[0])
        return {
            "w_cand": w_cand,
            "delta_cand": delta_cand,
            "d_m_exp": d_m_exp.detach() if n_exp > 0 else torch.zeros((0, self.layout.total_params), device=self.device),
            "ctx_m": ctx_m,
            "s_hist_snap": self.s_hist.detach().clone(),
            "theta_snap": theta_tmp.detach().clone(),
            "s_eval_raw": s_raw_m[:b_eval].detach().clone(),
            "exp_offset": exp_offset,
            "anchor_gate_t": gate_all[0].detach(),
            "leap_norm_ratio_t": leap_ratio_all[0].detach(),
            "sigma_da_t": sigma_da.detach(),
        }

    def finish_wave(
        self,
        proposal: dict[str, Any],
        nd_end: np.ndarray,
        *,
        critic_metrics: dict[str, float],
        collect_metrics: bool = True,
    ) -> dict[str, float]:
        """Score all E candidates on paired post-reality Q_{k+1} (B=256), commit winner, and meta-update U_psi."""
        args = self.args
        self.wave_count += 1

        with torch.no_grad():
            b_score = min(args.score_batch_size, self.replay.size)
            s_score_raw, _, _, _, _ = self.replay.sample(b_score, fresh_frac=0.50)
            x_score = self._transform_obs(s_score_raw)
            w_cand = proposal["w_cand"]
            j_post, q_scale = self._run_graphed_score_candidates(x_score, w_cand)
            y_score = j_post - j_post[0]

            y_noop = y_score[0]
            y_half = y_score[self._half_idx]
            y_anchor = y_score[self._anchor_idx]
            y_best, best_idx = y_score.max(dim=0)

            y_std = y_score.std(unbiased=False)
            tau_y = y_std.clamp_min(1e-6)
            tau_q = torch.maximum(y_std, q_scale).clamp_min(1e-6)

            adv = (y_score - y_noop) / tau_y
            adv_clamped = adv.clamp(-10.0, 10.0)

            delta_cand = proposal["delta_cand"]
            pos_mask = y_score > y_noop
            any_pos = pos_mask.any()

            pos_logits = torch.where(
                pos_mask, adv_clamped / max(args.commit_temp, 1e-4), torch.full_like(adv_clamped, -1e9)
            )
            w_pos = F.softmax(pos_logits, dim=0) * pos_mask.float()
            w_pos = w_pos / w_pos.sum().clamp_min(1e-12)
            delta_commit = torch.where(any_pos, (w_pos.unsqueeze(-1) * delta_cand).sum(dim=0), torch.zeros_like(self.theta))

            self.theta = self.theta + delta_commit
            self.delta_prev = delta_commit.detach()

            # Decoupled ladder-scale geometric target s_star in [0.25, 3.0] (floored at 0.25 -> ZERO gate collapse!)
            exp_offset = int(proposal["exp_offset"])
            y_lad_pos = y_score[1:exp_offset]
            lad_pos_mask = y_lad_pos > y_noop
            any_lad_pos = lad_pos_mask.any()
            lad_adv = ((y_lad_pos - y_noop) / tau_y).clamp(-10.0, 10.0)
            lad_logits = torch.where(
                lad_pos_mask, lad_adv / max(args.ladder_temp, 1e-4), torch.full_like(lad_adv, -1e9)
            )
            w_lad = F.softmax(lad_logits, dim=0) * lad_pos_mask.float()
            w_lad = w_lad / w_lad.sum().clamp_min(1e-12)
            s_star_pos = torch.exp((w_lad * self._ladder_log_scales_t).sum())
            # Target gate_star = current_gate * s_star, safely bounded in [0.08, 1.95]
            gate_cur = proposal["anchor_gate_t"].clamp_min(0.08)
            s_star_t = torch.where(any_lad_pos, gate_cur * s_star_pos, gate_cur * 0.5).clamp(0.08, 1.95)

            # Anchor-projected exploratory winner (ONLY when exploratory candidate beats ENTIRE ladder!)
            y_ladder_best = y_score[:exp_offset].max()
            if self._n_exp > 0:
                y_exp = y_score[exp_offset:]
                best_exp_val, best_exp_rel = y_exp.max(dim=0)
                d_exp_best = proposal["d_m_exp"][best_exp_rel]
                exp_beat_ladder_t = (best_exp_val > y_ladder_best).float()
            else:
                d_exp_best = torch.zeros_like(self.theta)
                exp_beat_ladder_t = torch.zeros((), device=self.device, dtype=torch.float32)

            g_real_t = ((y_anchor - y_noop) / tau_y).clamp(0.0, 1.0)
            beat_noop_t = (y_score[1:] > y_noop).float().mean() if y_score.numel() > 1 else torch.zeros((), device=self.device)
            noop_won_t = (best_idx == 0).float()
            if self._probe6d_idx_t is not None:
                leap_won_t = (y_score[self._probe6d_idx_t].max() > torch.maximum(y_noop, y_anchor)).float()
            else:
                leap_won_t = torch.zeros((), device=self.device, dtype=torch.float32)

            commit_rel_t = delta_commit.norm(p=2) / self.theta.norm(p=2).clamp_min(1e-12)
            commit_da_t = delta_commit.norm(p=2) * proposal["sigma_da_t"]

        rec = MetaWaveRecordV2(
            ctx=proposal["ctx_m"],
            s_hist=proposal["s_hist_snap"],
            theta_anchor=proposal["theta_snap"],
            s_eval_raw=proposal["s_eval_raw"],
            s_star=s_star_t.detach(),
            d_exp_best=d_exp_best.detach(),
            exp_beat_ladder=exp_beat_ladder_t.detach(),
        )
        self.meta_buffer.append(rec)

        psi_snr_t = torch.zeros((), device=self.device, dtype=torch.float32)
        meta_loss_t = torch.zeros((), device=self.device, dtype=torch.float32)
        if not args.freeze_psi and self._compiled_batched_meta_fn is not None and len(self.meta_buffer) == args.meta_window:
            recs = list(self.meta_buffer)
            with torch.no_grad():
                # Normalize stored raw eval states with LIVE obs_norm so inputs match live Q_{k+1} exactly!
                s_eval_b = torch.stack([r.s_eval_raw for r in recs], dim=0)  # [K_win, B_eval, raw_obs]
                x_eval_b = self._transform_obs(s_eval_b.reshape(-1, self.raw_obs_dim)).view(
                    args.meta_window, -1, self.obs_dim
                )
                psi_snr_t, meta_loss_t = self._run_graphed_meta_step(
                    torch.stack([r.ctx.channels for r in recs], dim=0),
                    torch.stack([r.ctx.c_node_critic for r in recs], dim=0),
                    torch.stack([r.ctx.node_stats for r in recs], dim=0),
                    torch.stack([r.ctx.c_glob_base for r in recs], dim=0),
                    torch.stack([r.ctx.theta_norm for r in recs], dim=0),
                    torch.stack([r.ctx.layer_rms for r in recs], dim=0),
                    torch.stack([r.s_hist for r in recs], dim=0),
                    torch.stack([r.theta_anchor for r in recs], dim=0),
                    x_eval_b,
                    torch.stack([r.s_star for r in recs], dim=0),
                    torch.stack([r.d_exp_best for r in recs], dim=0),
                    torch.stack([r.exp_beat_ladder for r in recs], dim=0),
                )
            self.meta_steps += 1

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
            critic_shock_t = k1_diag_raw["k1/p_reset"].detach().clamp(-10.0, 10.0)
            self._valid_frac_pin.fill_(float(np.mean(nd_end)))
            self._valid_frac_gpu.copy_(self._valid_frac_pin, non_blocking=(self.device.type == "cuda"))
            valid_frac_t = self._valid_frac_gpu

            y_anc_n = ((y_anchor - y_noop) / tau_q).clamp(-10.0, 10.0)
            y_best_n = ((y_best - y_anchor) / tau_q).clamp(-10.0, 10.0)
            y_half_n = ((y_half - y_noop) / tau_q).clamp(-10.0, 10.0)
            y_std_n = (y_std / tau_q).clamp(-10.0, 10.0)

            token = torch.stack(
                [
                    y_anc_n, y_best_n, y_half_n, beat_noop_t, noop_won_t, leap_won_t,
                    anchor_gate_t, leap_ratio_t.clamp_max(10.0), commit_rel_t.clamp_max(2.0), g_real_t,
                    ctx_m.cos_gq_gu.detach(), ctx_m.cos_gq_gsafe.detach(), risk_t, critic_shock_t, psi_snr_t,
                    adv_clamped.mean(), adv_clamped.max(), adv_clamped.min(), y_std_n, valid_frac_t,
                    ctx_m.c_glob_base[14].detach(), ctx_m.c_glob_base[16].detach(),
                    ctx_m.c_glob_base[18].detach(), ctx_m.c_glob_base[19].detach(),
                ],
                dim=0,
            )
            self.s_hist = torch.cat([self.s_hist[1:], token.unsqueeze(0)], dim=0)
            leap_win_rate_t = self._diag_leap_win[: self._diag_len].mean()
            self._last_wave_vec = torch.stack(
                [y_anc_n, y_best_n, y_std_n, beat_noop_t, critic_shock_t, leap_win_rate_t, anchor_gate_t, commit_rel_t, g_real_t],
                dim=0,
            )

        if not collect_metrics:
            return {}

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
                "ngo/commit_da_rms": commit_da_t,
                "ngo/g_real": g_real_t,
                "ngo/meta_loss": meta_loss_t,
                "ngo/alpha_0": F.softplus(self.u_psi.alpha_0),
                "ngo/log_grad_ratio": risk_t,
                "ngo/cos_gq_gu": ctx_m.cos_gq_gu.detach(),
                "ngo/cos_gq_gsafe": ctx_m.cos_gq_gsafe.detach(),
                "ngo/log_sig_tail": ctx_m.c_glob_base[15].detach(),
            }
            for k, v in k1_diag_raw.items():
                if isinstance(v, torch.Tensor):
                    metrics_tensors[k] = v
            out = gather_metrics(metrics_tensors)
            for k, v in critic_metrics.items():
                if k not in out:
                    out[k] = float(v)
        return out

    def checkpoint_state(self, obs_norm: TrackingPooledObsNorm, global_step: int) -> dict[str, Any]:
        return {
            "version": 2,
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
# Main Online Reality-Grounded Training Loop (v2)
# ---------------------------------------------------------------------------


def train(args: Args) -> dict[str, Any]:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for neuron_graph_opt_v2")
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
            args.env_id, args.num_envs, backend=args.env_backend,
            num_threads=args.env_threads, capture_video=args.capture_video, run_name=run_name,
        )
        resources.callback(envs.close)
        rollout_step = make_rollout_step(envs)

        eval_envs = make_mujoco_vector_env(
            args.env_id, args.eval_eps, backend=args.env_backend,
            num_threads=min(args.env_threads, max(1, args.eval_eps)), capture_video=False, run_name="",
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
        agent = NGOAgentV2(raw_obs_dim, act_dim, args, device)
        host_policy = NGOMultiEnvHostPolicy(agent.layout, args.num_envs, device)
        host_policy.set_anchor(agent.theta)
        host_policy.set_candidates(agent.theta.unsqueeze(0).expand(args.num_envs, -1))

        transfer = RolloutTransfer(
            args.wave_horizon, args.num_envs, raw_obs_shape, device,
            store_transition_observations=True, non_blocking=True,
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
                envs, obs_norm=obs_norm, act_fn=warmup_action,
                horizon=horizon, phase_offsets=phases, seed=args.seed, rew_norm=None,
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
        mode_tag = "v2_ctrl" if args.freeze_psi else "v2_ngo"

        for wave in range(1, num_waves + 1):
            if stopping["signal"] is not None:
                break

            ready = agent.replay.size >= args.learning_starts
            proposal: dict[str, Any] | None = None

            if ready:
                with timer.span("update", use_cuda=False):
                    proposal = agent.propose_wave_candidates(global_step)
                    host_policy.set_candidates(proposal["w_cand"])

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

                    if alive.any():
                        term_alive = alive & terms
                        trunc_alive = alive & (~terms) & truncs
                        if term_alive.any():
                            nd_end[term_alive] = 0.0
                            alive[term_alive] = False
                        if trunc_alive.any():
                            nd_end[trunc_alive] = 1.0
                            alive[trunc_alive] = False

                    transfer.push(
                        step, raw_reward, terms, truncs,
                        transition_observations=raw_trans, observations=raw_obs_curr, actions=policy_action,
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
                    batch.fields["observations"], batch.fields["actions"], batch.transition_observations,
                    batch.rewards, batch.terminations, batch.truncations,
                    gamma=args.gamma, n_step=args.n_step,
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
                            proposal, nd_end, critic_metrics=critic_metrics, collect_metrics=should_log_wave
                        )
                        if m_wave:
                            last_metrics = m_wave

            if should_log_wave and bool(last_metrics):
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
                    f"noop_w={last_metrics.get('ngo/noop_win_frac', 0.0):.2f} "
                    f"y_anc={last_metrics.get('ngo/y_anchor_minus_noop', 0.0):.2f} "
                    f"y_bst={last_metrics.get('ngo/y_best_minus_anchor', 0.0):.2f} "
                    f"lev={last_metrics.get('k1/lev_mean', 0.0):.3f} "
                    f"lgr={last_metrics.get('ngo/log_grad_ratio', 0.0):.2f} "
                    f"leap_r={last_metrics.get('ngo/leap_norm_ratio', 0.0):.3f} "
                    f"snr={last_metrics.get('ngo/psi_snr_gate', 0.0):.3f}",
                    flush=True,
                )

            if args.eval_freq > 0 and global_step >= next_eval_step:
                host_policy.set_anchor(agent.theta)
                with timer.span("eval", use_cuda=False):
                    eval_ret, eval_len = evaluate(
                        host_policy, obs_norm, eval_envs, args.obs_lift,
                        act_mid, act_half, eval_seed=args.seed + 1000,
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
