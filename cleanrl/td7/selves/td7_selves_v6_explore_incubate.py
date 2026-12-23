# TD7 SELVES v6 (Route 2 — Decoupled Unsupervised Mode Discovery + Protected Niche Incubation):
#
# Architecture & hypothesis:
#   HalfCheetah's rolling basin is a skill-maturity valley (~5-10k worse than upright running initially,
#   needing ~100k focused steps to cross). v1 failed via 36-way dilution + premature `become` abortion;
#   v3 failed via anti-reward `-vx` hijacking (69% of play) + static joint-angle cold-start dominance.
#   v6 cleanly decouples discovery, protected incubation, and transfer with ZERO privileged info
#   (no `--sensor 11`, no `PITCH = 1`), exact O(d) orthogonal-rotation invariance, and Hopper/Walker2d safety:
#
#   Stage 0 (O(d)-Equivariant Geometry & Causal Reward Orthogonalization):
#     - `OnlineSPDWhitener` (`delta_max <= 0.05`) tracks state covariance `Sigma_s` -> `x = W_s (s - mu_s)`
#       and uncentered 1-step increment second moment `Sigma_delta` -> `e_t = ||W_delta(s' - s)|| / sqrt(d)`.
#     - Causal OLS reward direction `g_raw = Sigma_s^{-1} Cov(s', r)` projected out of `x` ONLY (NO `s'-s`
#       inside `phi_perp` or `h_t` — eliminates the unwrapped-coordinate telescoping cheat!).
#     - Exact affine `phi_perp(s') = A_perp @ s' + b_perp` makes 20-step EMA `h_t = A_perp @ h_raw_t + w_t b_perp`
#       zero-staleness and strictly Markov. `Q_pay` targets stay in raw unscaled reward (100% stationary, zero
#       PopArt needed), while live `live_rms_r = rms_replay(r)` balances `Q_pay / live_rms_r` vs `M^{(k)}` ONLY
#       inside the actor loss (fixing v4's 15x frozen-scale imbalance!).
#
#   Stage A (Gated Macroscopic Occupancy Explorer `pi_exp`):
#     - Optimizes reward-blind `r_exp = c_surv + tanh(e_t / 0.5) * u / (1 + 0.1 u)` with `c_surv = 0.5` and
#       `u = d_kNN(h_{t+1}; H_ref) / sigma_0` against a 50/50 global+recent 2048-pt GPU reservoir `H_ref`.
#     - 20-step EMA (`beta = 0.05`) attenuates chaotic thrashing 1,600x in power; activity gate `tanh(e_t/0.5)`
#       kills static yoga-pose corners; `phi_perp` kills `-vx`; `c_surv = 0.5` prevents Hopper/Walker2d suicide.
#
#   Stage B (Pay-Anchored Mode Extraction + Half-Space Protected Dual-Ascent Incubation):
#     - Phase 1 (`learning_starts..seed_step`): 50% `pi_0` / 50% `pi_exp` builds baseline `p_0` & discovers basins.
#     - At `seed_step`: Pay-Anchored 16-NN Denoised Farthest-Point Selection over surviving, active replay states
#       (`C_active`, filtering out short episodes & pre-termination frames) extracts K=6 reachable niches.
#     - Sticky slots (`T_protect = 120k`) with covariant PopArt-scaled `M^{(k)}` and gated single-slot recycling.
#     - Non-negative mode reward `r_mode,k = clamp(u_k^T (phi_perp - p_0_k), min=-0.25) + 0.25` (strictly >= +0.25
#       at `p_0_k`, eliminating Hopper/Walker2d suicide while remaining linearly unbounded along `+u_k`!).
#     - Decomposed 2-head scalar twin critic `(Q^{(k)}_pay, M^{(k)})` in fused `EnsembleCritic` / `EnsembleActor`
#       so slow empirical dual ascent on `theta_k in [10, 80 deg]` causes zero critic non-stationarity.
#
#   Stage C (Exact Verified Basin Promotion — Zero `become` Bias):
#     - Pure on-self Bellman backups for every self `0..K` (no `become`).
#     - Tier 2 Verified Promotion: when `R_eval(pi_{k*}) > 1.03 * R_eval(pi_0)` on 2 consecutive evals, copy
#       `(actor[k*], critic[k*], targets, log_alpha[k*], pay bounds)` -> slot 0 and zero slot-0 Adam moments in place.
#
# charts/episodic_return is the deterministic pay self (slot 0). life/mixed_return is the rollout episode return.
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Optional

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer
from cleanrl.td7.selves.selves_core import (
    OBS_MODES,
    Actor,
    Encoder,
    EnsembleActor,
    EnsembleCritic,
    HierarchicalLAPBuffer,
    HostEnsemblePolicy,
    HostPolicy,
    MultiStepGraphRunner,
    ObsEncoder,
    OnlineDriftDetector,
    OnlineSPDWhitener,
    PerComponentTargetBounds,
    TwinCritic,
    lap_huber,
    make_orthogonal_matrix,
)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    save_model: bool = True
    """whether to save model checkpoints into `runs/{run_name}`"""
    checkpoint_steps: str = "400000,800000"
    """comma-separated env steps at which to save intermediate checkpoints"""
    compile: bool = True
    """compile loss functions with Inductor before capturing CUDA graphs"""

    # Observation encoding & invariance
    obs_mode: str = "zca_fourier"
    """observation lift: raw | sincos_pitch | perdim_fourier | rotinv_fourier | zca | zca_fourier"""
    obs_rotation_seed: int = -1
    """if >= 0, apply a fixed Haar-random orthogonal matrix Q to raw obs before the agent sees it"""
    isotropic_init: bool = True
    """use isotropic Gaussian N(0, 1/fan_in) + zero bias on input layers for exact O(d) init"""
    lin_dim: int = 64
    """linear-branch width for rotinv_fourier"""
    n_fourier: int = 64
    """number of Fourier frequencies (2*n_fourier sin/cos dims) for rotinv_fourier / zca_fourier"""
    learnable_fourier: bool = True
    """whether W_f, b_f in rotinv_fourier / zca_fourier are updated by critic gradients"""
    fourier_lr: float = 5e-5
    """low learning rate for obs_encoder.fourier_proj"""
    obs_grad_clip: float = 1.0
    """max L2 grad norm for obs_encoder parameters (0 disables)"""
    zca_delta_max: float = 0.05
    """trust-region log-eigenvalue clamp per flush for OnlineSPDWhitener (must be <= 0.10)"""
    zca_tau_log: float = 0.10
    """log-Euclidean EMA rate for OnlineSPDWhitener"""

    # Core TD7 / environment parameters
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 2000000
    """total timesteps of the experiment"""
    learning_starts: int = 25000
    """timesteps of uniform-random actions before training starts"""
    seed_step: int = 75000
    """env step at which Phase 1 ends and the initial K niche prototypes are extracted"""
    eval_freq: int = 10000
    """evaluate pay self and niches every N env steps"""
    eval_eps: int = 5
    """number of deterministic evaluation episodes for pi_0"""
    eval_niche_eps: int = 3
    """number of deterministic evaluation episodes per niche (same initial seeds as pi_0)"""
    sweep_freq: int = 50000
    """append detailed per-niche telemetry to selves.jsonl every N env steps"""
    buffer_size: int = 1000000
    """replay memory buffer capacity"""
    lap_block_size: int = 1024
    """block size for the 2-level O(sqrt(N)) hierarchical LAP buffer"""
    graph_block_steps: int = 10
    """steps unrolled per multi-step CUDA graph replay (multiple of policy_freq)"""
    batch_size: int = 256
    """batch size sampled from replay"""
    gamma: float = 0.99
    """discount factor gamma"""
    target_update_rate: int = 250
    """hard-update target networks and fixed encoders every N training steps"""
    exploration_noise: float = 0.1
    """fixed action noise std (used only when sd_noise=False)"""
    sd_noise: bool = True
    """use SAC-style state-dependent Gaussian noise with autotuned alpha"""
    target_sigma: float = 0.1
    """target per-dim exploration std for pay & incubator selves"""
    target_sigma_exp: float = 0.2
    """target per-dim exploration std for the Stage A mode explorer"""
    alpha_lr: float = 1e-3
    """learning rate of alpha autotuner"""
    target_policy_noise: float = 0.2
    """scale of target policy smoothing noise"""
    noise_clip: float = 0.5
    """clip bound on target policy smoothing noise"""
    policy_freq: int = 2
    """delayed actor update frequency"""
    lap_alpha: float = 0.4
    """LAP prioritization exponent"""
    min_priority: float = 1.0
    """LAP minimum priority and Huber threshold"""
    zs_dim: int = 256
    """SALE embedding dimension"""
    hidden_dim: int = 256
    """hidden width of all networks"""
    encoder_lr: float = 3e-4
    """SALE encoder learning rate"""
    critic_lr: float = 3e-4
    """critic (and non-Fourier obs_encoder) learning rate"""
    actor_lr: float = 3e-4
    """actor learning rate"""

    # Stage A: Unsupervised Mode Explorer
    ema_beta: float = 0.05
    """20-step EMA decay rate for macroscopic trajectory occupancy h_t"""
    exp_c_surv: float = 0.5
    """domain-agnostic survival baseline in r_exp (0.5 avoids standing still on Hopper/Walker2d)"""
    exp_gate_e0: float = 0.5
    """dynamical activity gate scale tanh(e_t / e0) suppressing static yoga poses"""
    exp_ref_size: int = 2048
    """number of reference embeddings in H_ref (50/50 global + recent)"""
    exp_knn_k: int = 16
    """k-NN count for non-parametric novelty in h_t space"""
    exp_recent_window: int = 50000
    """window size for the recent half of H_ref and explorer sampling"""
    reward_ortho_ridge: float = 1e-2
    """ridge regularization for OLS causal reward predictor g_r"""

    # Stage B: Prototype Extraction & Protected Dual-Ascent Incubation
    num_niches: int = 6
    """number of decoupled incubator niches K (total ensemble selves = 1 + K)"""
    cand_pool_size: int = 4096
    """max surviving active replay candidates sampled for prototype extraction"""
    denoise_knn_k: int = 16
    """local k-NN mean denoising count for guaranteed-reachable prototypes"""
    mode_margin_frac: float = 0.5
    """half-space constraint threshold delta_k = mode_margin_frac * ||p_k - p_0||"""
    mode_floor: float = 0.25
    """non-negative floor shift: r_mode,k = clamp(u_k^T (phi_perp - p_0), min=-floor) + floor"""
    theta_init_deg: float = 60.0
    """initial protection angle (degrees) at niche birth"""
    theta_min_deg: float = 10.0
    """minimum protection angle (degrees) once mode constraint is slack"""
    theta_max_deg: float = 80.0
    """maximum protection angle (degrees) when mode constraint is violated"""
    dual_lr: float = 0.05
    """slow empirical dual-ascent step size on log(tan(theta_k)) per niche episode"""
    protect_steps: int = 120000
    """minimum uninterrupted incubation lifespan before a niche slot can be recycled"""
    recycle_freq: int = 50000
    """check for late-discovery single-slot recycling every N steps after seed_step"""
    recycle_novelty_ratio: float = 1.25
    """novelty threshold (multiple of median inter-prototype distance) to trigger recycling"""

    # Stage C: Tier 2 Verified Basin Promotion
    promote_ratio: float = 1.03
    """required eval return ratio R_eval(pi_k) / R_eval(pi_0) to promote slot k -> slot 0"""
    promote_streak: int = 2
    """number of consecutive evals exceeding promote_ratio required for Tier 2 promotion"""
    promote_min_abs_gain: float = 10.0
    """minimum absolute return gain for promotion (handles near-zero/negative early returns)"""


def _exact_fp32_linear(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Full 23-bit IEEE-754 FP32 matvec for tiny (d x d) geometric projections.

    Avoids 10-bit TF32 mantissa cancellation (~0.04 error) when high-condition-number
    whitening matrices `A_perp` / `delta_W` act on orthogonally rotated observations `Q @ s`.
    """
    y = (x.unsqueeze(-2) * w).sum(dim=-1)
    return y if b is None else y + b


def _reinit_ensemble_actor_slot_(actor: EnsembleActor, slot: int, *, isotropic_init: bool) -> None:
    """In-place re-initialization of a single decoupled slot `slot` in EnsembleActor."""
    with torch.no_grad():
        for idx, layer in enumerate((actor.l0, actor.l1, actor.l2, actor.l3)):
            bound = layer.in_features**-0.5
            if idx == 0 and isotropic_init:
                layer.weight[slot].normal_(0.0, bound)
                layer.bias[slot].zero_()
            else:
                layer.weight[slot].uniform_(-bound, bound)
                layer.bias[slot].uniform_(-bound, bound)


def _reinit_ensemble_critic_slot_(critic: EnsembleCritic, slot: int, *, isotropic_init: bool) -> None:
    """In-place re-initialization of twin-critic members `[c*slot : c*(slot+1)]` in EnsembleCritic."""
    c = critic.num_critics
    sl = slice(c * slot, c * (slot + 1))
    with torch.no_grad():
        for idx, layer in enumerate((critic.q0, critic.q1, critic.q2, critic.q3)):
            bound = layer.in_features**-0.5
            if idx == 0 and isotropic_init:
                layer.weight[sl].normal_(0.0, bound)
                layer.bias[sl].zero_()
            else:
                layer.weight[sl].uniform_(-bound, bound)
                layer.bias[sl].uniform_(-bound, bound)


def _zero_adam_slice_(optimizer: torch.optim.Optimizer, param: torch.Tensor, sl) -> None:
    """Zero Adam exp_avg / exp_avg_sq slices IN PLACE (preserves CUDA-graph tensor pointers!)."""
    st = optimizer.state.get(param)
    if not st:
        return
    with torch.no_grad():
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            buf = st.get(key)
            if isinstance(buf, torch.Tensor):
                buf[sl].zero_()


def _pitch_qpos_index(env: gym.Env) -> Optional[int]:
    """Diagnostic-only helper (never seen by the agent!) to read rooty turns on MuJoCo envs."""
    try:
        model = env.unwrapped.model
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rooty")
        if jid >= 0:
            return int(model.jnt_qposadr[jid])
    except Exception:
        pass
    return None


def _joint_qvel_slice(env: gym.Env) -> slice:
    try:
        model = env.unwrapped.model
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "" for i in range(model.njnt)]
        if model.nv > 3 and len(names) >= 3 and all(n.startswith("root") for n in names[:3]):
            return slice(3, None)
    except Exception:
        pass
    return slice(0, None)


class ExploreIncubateAgent:
    """Route 2 TD7 Selves v6 agent: decoupled Stage A explorer + Stage B dual-ascent incubators + Stage C Tier 2 promotion."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        max_episode_steps: int,
        args: Args,
        device: torch.device,
        writer: Optional[SummaryWriter] = None,
        obs_rotation: Optional[np.ndarray] = None,
    ):
        if args.obs_mode not in OBS_MODES:
            raise ValueError(f"Unknown obs_mode {args.obs_mode!r}; expected {OBS_MODES}")
        if args.obs_mode == "sincos_pitch" and (obs_rotation is not None or args.obs_rotation_seed >= 0):
            raise ValueError("obs_rotation_seed is incompatible with legacy obs_mode='sincos_pitch'")
        if args.num_niches < 1:
            raise ValueError(f"num_niches must be >= 1, got {args.num_niches}")
        if args.zca_delta_max > 0.10 + 1e-9:
            raise ValueError(f"zca_delta_max must be <= 0.10, got {args.zca_delta_max}")

        self.args = args
        self.device = device
        self.writer = writer
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.max_episode_steps = int(max_episode_steps)
        self.obs_rotation = obs_rotation
        self.num_niches = int(args.num_niches)
        self.num_selves = 1 + self.num_niches  # 0 = pure pay, 1..K = protected niche incubators
        self.exp_owner_id = self.num_selves  # K + 1 = Stage A explorer
        self.self_names = ["pay"] + [f"niche_{k}" for k in range(1, self.num_selves)]

        def _make_obs_enc() -> ObsEncoder:
            return ObsEncoder(
                obs_dim,
                mode=args.obs_mode,
                lin_dim=args.lin_dim,
                n_fourier=args.n_fourier,
                learnable_fourier=args.learnable_fourier,
                init_seed=args.seed + 777,
            ).to(device)

        # Live obs_encoder + exact 3-snapshot shift register (matching v4):
        #   obs_snap1 <- obs_encoder (critic_target & online encoder)
        #   obs_snap2 <- obs_snap1   (fixed_encoder, online actors, Host policies, checkpoints)
        #   obs_snap3 <- obs_snap2   (fixed_encoder_target & target actors)
        self.obs_encoder = _make_obs_enc()
        self.obs_snap1 = _make_obs_enc()
        self.obs_snap2 = _make_obs_enc()
        self.obs_snap3 = _make_obs_enc()
        self.state_dim = self.obs_encoder.out_dim

        # Stage 0: exact O(d)-equivariant SPD whiteners (NEVER arithmetic EMA!)
        self.drift_detector: Optional[OnlineDriftDetector] = (
            OnlineDriftDetector(obs_dim) if self.obs_encoder.uses_drift else None
        )
        self.drift_obs_whitener: Optional[OnlineSPDWhitener] = (
            OnlineSPDWhitener(
                obs_dim,
                device=device,
                delta_max=args.zca_delta_max,
                tau_log=args.zca_tau_log,
                reg=1e-4,
                center=True,
                mu_tau=0.02,
            )
            if self.obs_encoder.uses_drift
            else None
        )
        self.state_whitener = OnlineSPDWhitener(
            obs_dim,
            device=device,
            delta_max=args.zca_delta_max,
            tau_log=args.zca_tau_log,
            reg=1e-4,
            center=True,
            mu_tau=0.02,
        )
        self.delta_whitener = OnlineSPDWhitener(
            obs_dim,
            device=device,
            delta_max=args.zca_delta_max,
            tau_log=args.zca_tau_log,
            reg=1e-4,
            center=False,
        )

        # Persistent Stage 0 / A / B GPU state tensors (read inside CUDA graphs, mutated ONLY outside!).
        f32 = dict(dtype=torch.float32, device=device)
        i64 = dict(dtype=torch.int64, device=device)
        self.A_perp = torch.eye(obs_dim, **f32)
        self.b_perp = torch.zeros(obs_dim, **f32)
        self.delta_W = torch.eye(obs_dim, **f32)
        self.g_raw_r = torch.zeros(obs_dim, **f32)
        self.alpha_r = 0.0
        self.reward_ortho_frozen = False

        # Live positive RMS reward scale (NEVER frozen at random warmup!) applied ONLY in actor loss & LAP priority.
        # `Q_pay` itself trains on raw unscaled `r_env` (100% stationary, zero PopArt needed!).
        self.live_rms_r = torch.ones((), **f32)

        # Stage A reference cloud & scale
        self.H_ref = torch.zeros(args.exp_ref_size, obs_dim, **f32)
        self.sigma_0 = torch.ones((), **f32)
        self.sigma_0_frozen = False

        # Stage B prototype tensors (slot 0 unused; slots 1..K active after seed_step)
        self.p_raw_anchor = torch.zeros(self.num_selves, obs_dim, **f32)
        self.p_raw_target = torch.zeros(self.num_selves, obs_dim, **f32)
        self.p0_modes = torch.zeros(self.num_selves, obs_dim, **f32)
        self.u_modes = torch.zeros(self.num_selves, obs_dim, **f32)
        self.delta_modes = torch.full((self.num_selves,), 0.5, **f32)
        self._mode_norms = torch.ones(self.num_selves, **f32)

        self.slot_mask = torch.zeros(self.num_selves, **f32)
        self.slot_mask[0] = 1.0  # Phase 1: only pi_0 active; slots 1..K activate at seed_step
        self.mode_active_mask = torch.zeros(self.num_selves, **f32)
        self.actor_weights = torch.zeros(self.num_selves, 2, **f32)
        self.actor_weights[0, 0] = 1.0

        # Dual ascent & niche lifecycle bookkeeping (host-side)
        self.seeded = False
        self.log_lambda = np.full(
            self.num_selves, math.log(math.tan(math.radians(args.theta_init_deg))), dtype=np.float64
        )
        self.theta_deg = np.full(self.num_selves, args.theta_init_deg, dtype=np.float64)
        self.theta_deg[0] = 0.0
        self.slot_birth_step = np.zeros(self.num_selves, dtype=np.int64)
        self.slot_pay_eval = np.zeros(self.num_selves, dtype=np.float64)
        self.slot_pay_prev = np.zeros(self.num_selves, dtype=np.float64)
        self.slot_pay_best = np.full(self.num_selves, -1e9, dtype=np.float64)
        self.slot_pay_50k = np.zeros(self.num_selves, dtype=np.float64)
        self.slot_margin = np.zeros(self.num_selves, dtype=np.float64)
        self.slot_h_raw_ema: list[Optional[np.ndarray]] = [None] * self.num_selves
        self.promote_streaks = np.zeros(self.num_selves, dtype=np.int64)
        self.total_promotions = 0
        self.total_recycles = 0
        self._next_recycle_step = args.seed_step + args.recycle_freq
        self._next_50k_snap_step = args.seed_step + 50000

        # ---- Networks -------------------------------------------------------------------------
        iso = bool(args.isotropic_init)
        self.encoder = Encoder(self.state_dim, action_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso).to(device)
        self.fixed_encoder = Encoder(self.state_dim, action_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso).to(
            device
        )
        self.fixed_encoder_target = Encoder(
            self.state_dim, action_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso
        ).to(device)

        # Fused decoupled pay + K incubator ensemble (want_dim=0, out_dim=2: [Q_pay, M_mode]).
        self.actor = EnsembleActor(
            self.num_selves,
            self.state_dim,
            action_dim,
            want_dim=0,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            state_dependent=args.sd_noise,
            isotropic_init=iso,
        ).to(device)
        self.actor_target = EnsembleActor(
            self.num_selves,
            self.state_dim,
            action_dim,
            want_dim=0,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            state_dependent=args.sd_noise,
            isotropic_init=iso,
        ).to(device)
        self.critic = EnsembleCritic(
            self.num_selves,
            self.state_dim,
            action_dim,
            out_dim=2,
            want_dim=0,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            num_critics=2,
            isotropic_init=iso,
        ).to(device)
        self.critic_target = EnsembleCritic(
            self.num_selves,
            self.state_dim,
            action_dim,
            out_dim=2,
            want_dim=0,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            num_critics=2,
            isotropic_init=iso,
        ).to(device)

        # Stage A Explorer (`want` carries Markov h_t in R^{obs_dim}).
        self.actor_exp = Actor(
            self.state_dim,
            action_dim,
            want_dim=obs_dim,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            state_dependent=args.sd_noise,
            isotropic_init=iso,
        ).to(device)
        self.actor_exp_target = Actor(
            self.state_dim,
            action_dim,
            want_dim=obs_dim,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            state_dependent=args.sd_noise,
            isotropic_init=iso,
        ).to(device)
        self.critic_exp = TwinCritic(
            self.state_dim,
            action_dim,
            out_dim=1,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            want_dim=obs_dim,
            isotropic_init=iso,
        ).to(device)
        self.critic_exp_target = TwinCritic(
            self.state_dim,
            action_dim,
            out_dim=1,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            want_dim=obs_dim,
            isotropic_init=iso,
        ).to(device)

        if iso:
            # Ensure h_t skip-connection columns in l1 / q1 are also isotropically initialized.
            with torch.no_grad():
                self.actor_exp.l1.weight[:, -obs_dim:].normal_(0.0, float(self.actor_exp.l1.in_features) ** -0.5)
                self.critic_exp.q1.weight[:, -obs_dim:, :].normal_(
                    0.0, float(self.critic_exp.q1.in_features) ** -0.5
                )

        for target, source in (
            (self.fixed_encoder, self.encoder),
            (self.fixed_encoder_target, self.encoder),
            (self.actor_target, self.actor),
            (self.critic_target, self.critic),
            (self.actor_exp_target, self.actor_exp),
            (self.critic_exp_target, self.critic_exp),
            (self.obs_snap1, self.obs_encoder),
            (self.obs_snap2, self.obs_encoder),
            (self.obs_snap3, self.obs_encoder),
        ):
            target.load_state_dict(source.state_dict())
            target.requires_grad_(False)

        self.fixed_encoder.refresh_fast_cache_()
        self.fixed_encoder_target.refresh_fast_cache_()

        # ---- Optimizers -----------------------------------------------------------------------
        self.enc_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr, fused=True)

        crit_groups = [{"params": list(self.critic.parameters()), "lr": args.critic_lr}]
        obs_non_f = self.obs_encoder.non_fourier_parameters()
        obs_f = self.obs_encoder.fourier_parameters()
        if obs_non_f:
            crit_groups.append({"params": obs_non_f, "lr": args.critic_lr})
        if obs_f:
            crit_groups.append({"params": obs_f, "lr": args.fourier_lr})
        self._obs_grad_params = obs_non_f + obs_f
        self.crit_optimizer = torch.optim.Adam(crit_groups, fused=True)

        aa_groups = [{"params": list(self.actor.parameters()), "lr": args.actor_lr}]
        self._actor_grad_params = list(self.actor.parameters())
        if args.sd_noise:
            self.target_entropy = action_dim * float(np.log(args.target_sigma))
            self.log_alpha = torch.zeros(self.num_selves, device=device, requires_grad=True)
            aa_groups.append({"params": [self.log_alpha], "lr": args.alpha_lr})
            self._actor_grad_params.append(self.log_alpha)
        else:
            self.log_alpha = None
        self.aa_optimizer = torch.optim.Adam(aa_groups, fused=True)

        self.exp_crit_optimizer = torch.optim.Adam(self.critic_exp.parameters(), lr=args.critic_lr, fused=True)
        exp_aa_groups = [{"params": list(self.actor_exp.parameters()), "lr": args.actor_lr}]
        self._exp_actor_grad_params = list(self.actor_exp.parameters())
        if args.sd_noise:
            self.target_entropy_exp = action_dim * float(np.log(args.target_sigma_exp))
            self.log_alpha_exp = torch.zeros((), device=device, requires_grad=True)
            exp_aa_groups.append({"params": [self.log_alpha_exp], "lr": args.alpha_lr})
            self._exp_actor_grad_params.append(self.log_alpha_exp)
        else:
            self.log_alpha_exp = None
        self.exp_aa_optimizer = torch.optim.Adam(exp_aa_groups, fused=True)

        # Hard-update copy pairs in exact TD7 + 3-snapshot shift-register order (oldest first!).
        self._hard_updates = [
            (list(self.actor_target.parameters()), list(self.actor.parameters())),
            (list(self.critic_target.parameters()), list(self.critic.parameters())),
            (list(self.actor_exp_target.parameters()), list(self.actor_exp.parameters())),
            (list(self.critic_exp_target.parameters()), list(self.critic_exp.parameters())),
            (list(self.fixed_encoder_target.parameters()), list(self.fixed_encoder.parameters())),
            (list(self.fixed_encoder.parameters()), list(self.encoder.parameters())),
        ]
        target_modules: list[nn.Module] = [
            self.actor_target,
            self.critic_target,
            self.actor_exp_target,
            self.critic_exp_target,
            self.fixed_encoder,
            self.fixed_encoder_target,
        ]
        if self.obs_encoder.has_state:
            self._hard_updates.extend(
                [
                    (self.obs_snap3.state_tensors_for_sync(), self.obs_snap2.state_tensors_for_sync()),
                    (self.obs_snap2.state_tensors_for_sync(), self.obs_snap1.state_tensors_for_sync()),
                    (self.obs_snap1.state_tensors_for_sync(), self.obs_encoder.state_tensors_for_sync()),
                ]
            )
            target_modules.extend([self.obs_snap1, self.obs_snap2, self.obs_snap3])

        # ---- Replay Buffer + Parallel Metadata Buffers ----------------------------------------
        row_dim = 2 * obs_dim + action_dim + 2
        self.buffer = HierarchicalLAPBuffer(
            args.buffer_size,
            row_dim,
            max_episode_steps,
            device=device,
            block_size=args.lap_block_size,
            min_priority=args.min_priority,
            lap_alpha=args.lap_alpha,
        )
        cap = args.buffer_size
        self.buf_h_raw = torch.zeros(cap, obs_dim, **f32)
        self.buf_h_raw_next = torch.zeros(cap, obs_dim, **f32)
        self.buf_w_ema = torch.zeros(cap, 1, **f32)
        self.buf_w_ema_next = torch.zeros(cap, 1, **f32)
        self.buf_ep_step = torch.zeros(cap, dtype=torch.int32, device=device)
        self.buf_ep_len = torch.zeros(cap, dtype=torch.int32, device=device)
        self.buf_steps_before_term = torch.zeros(cap, dtype=torch.int32, device=device)
        self.buf_owner = torch.full((cap,), -1, dtype=torch.int16, device=device)

        pin = device.type == "cuda"
        self._stg_h_raw = torch.zeros(max_episode_steps, obs_dim, dtype=torch.float32, pin_memory=pin)
        self._stg_h_raw_next = torch.zeros(max_episode_steps, obs_dim, dtype=torch.float32, pin_memory=pin)
        self._stg_w_ema = torch.zeros(max_episode_steps, 1, dtype=torch.float32, pin_memory=pin)
        self._stg_w_ema_next = torch.zeros(max_episode_steps, 1, dtype=torch.float32, pin_memory=pin)
        self._stg_h_raw_np = self._stg_h_raw.numpy()
        self._stg_h_raw_next_np = self._stg_h_raw_next.numpy()
        self._stg_w_ema_np = self._stg_w_ema.numpy()
        self._stg_w_ema_next_np = self._stg_w_ema_next.numpy()

        # Safe non-zero initial values for CUDA-graph warmup when size == 0.
        self.buf_size_t = torch.ones((), **i64)
        self.buf_ptr_t = torch.ones((), **i64)
        self.buf_recent_len_t = torch.ones((), **i64)

        self.bounds = PerComponentTargetBounds((self.num_selves, 2), device=device)
        self.bounds_exp = PerComponentTargetBounds((), device=device)

        self.metric_names = [
            "encoder_loss",
            "critic_loss",
            "pay_q_mean",
            "mode_q_mean",
            "actor_loss",
            "sigma_mean",
            "sigma_min",
            "sigma_max",
            "exp_critic_loss",
            "exp_actor_loss",
            "exp_r_mean",
            "exp_e_mean",
            "exp_knn_mean",
        ]
        self.metrics = torch.zeros(len(self.metric_names), **f32)

        # ---- Compiled Losses & Multi-Stream CUDA Graph Capture --------------------------------
        maybe_compile = (
            (lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
            if args.compile
            else (lambda fn: fn)
        )
        self._enc_loss = maybe_compile(self._enc_loss_fn)
        self._fixed_zsa_fn = maybe_compile(self._fixed_zsa_raw_fn)
        self._crit_target = maybe_compile(self._crit_target_fn)
        self._crit_online = maybe_compile(self._crit_online_fn)
        self._aa_loss = maybe_compile(self._aa_loss_fn)
        self._exp_crit = maybe_compile(self._exp_crit_fn)
        self._exp_aa = maybe_compile(self._exp_aa_fn)

        self._s_enc = torch.cuda.Stream(device=device)
        self._s_fxs = torch.cuda.Stream(device=device)
        self._ev_fork = torch.cuda.Event()
        self._ev_fxs_done = torch.cuda.Event()
        self._ev_crit_done = torch.cuda.Event()
        self._ev_post_done = torch.cuda.Event()
        self._ev_enc_done = torch.cuda.Event()

        state_tensors = [
            *self.buffer.state_tensors(),
            *self.bounds.state_tensors(),
            *self.bounds_exp.state_tensors(),
            self.metrics,
        ]
        self.runner = MultiStepGraphRunner(
            self._make_step(update_actor=False),
            self._make_step(update_actor=True),
            self._hard_update_device,
            optimizers=[
                self.enc_optimizer,
                self.crit_optimizer,
                self.aa_optimizer,
                self.exp_crit_optimizer,
                self.exp_aa_optimizer,
            ],
            state_tensors=state_tensors,
            target_modules=target_modules,
            policy_freq=args.policy_freq,
            target_update_rate=args.target_update_rate,
            block_steps=args.graph_block_steps,
        )

        # Host mirrors for CPU rollout stepping (obs_snap2 + fixed_encoder + actors).
        self.ens_policy = HostEnsemblePolicy(self.fixed_encoder, self.actor, obs_encoder=self.obs_snap2)
        self.exp_policy = HostPolicy(self.fixed_encoder, self.actor_exp, obs_encoder=self.obs_snap2)
        self._host_A_perp = np.eye(obs_dim, dtype=np.float32)
        self._host_b_perp = np.zeros(obs_dim, dtype=np.float32)
        self.refresh_host()

    @property
    def training_steps(self) -> int:
        return self.runner.training_steps

    def refresh_host(self) -> None:
        self.ens_policy.refresh()
        self.exp_policy.refresh()
        self._host_A_perp[:] = self.A_perp.detach().cpu().numpy()
        self._host_b_perp[:] = self.b_perp.detach().cpu().numpy()

    def compute_host_h(self, h_raw: np.ndarray, w_ema: float) -> np.ndarray:
        return (self._host_A_perp @ h_raw + float(w_ema) * self._host_b_perp).astype(np.float32, copy=False)

    # ---- Stage 0: Replay Staging, Flushing, SPD Whitening & Causal Reward Ortho ---------------
    def stage(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        reward: float,
        done: float,
        h_raw: np.ndarray,
        w_ema: float,
        h_raw_next: np.ndarray,
        w_ema_next: float,
    ) -> None:
        idx = self.buffer.staged
        self.buffer.stage(obs, action, next_obs, reward, done)
        self._stg_h_raw_np[idx] = h_raw
        self._stg_h_raw_next_np[idx] = h_raw_next
        self._stg_w_ema_np[idx, 0] = w_ema
        self._stg_w_ema_next_np[idx, 0] = w_ema_next

    @torch.no_grad()
    def _recompute_phi_perp_transform_(self, s_next_samples: torch.Tensor, r_samples: torch.Tensor) -> None:
        """Update exact O(d)-equivariant `A_perp = P_perp @ W_s`, `b_perp = -A_perp @ mu_s` in CPU float64
        (avoiding CUDA FP64/cuBLAS-FP64/cuSOLVER lazy context RSS bloat), and apply covariant PopArt to `M^{(k)}`."""
        d = self.obs_dim
        w64 = self.state_whitener._w64_m.detach().cpu()
        wi64 = self.state_whitener._w_inv64_m.detach().cpu()
        mu64 = self.state_whitener._mu64_m.detach().cpu()
        eye = self.state_whitener._eye64_m.detach().cpu()

        if not self.reward_ortho_frozen and s_next_samples.shape[0] >= max(d + 4, 32):
            # Move to CPU BEFORE casting to float64 so CUDA never allocates or runs float64 kernels!
            s64 = s_next_samples.detach().cpu().to(torch.float64)
            r64 = r_samples.detach().reshape(-1).cpu().to(torch.float64)
            sc = s64 - s64.mean(dim=0, keepdim=True)
            rc = r64 - r64.mean()
            n = s64.shape[0]
            # Fit ridge OLS in already-whitened coordinates for exact scale/rotation equivariance!
            x64 = sc @ w64.T
            cov_xx = (x64.T @ x64) / max(n - 1, 1) + self.args.reward_ortho_ridge * eye
            c_xr = (x64.T @ rc) / max(n - 1, 1)
            g_x = torch.linalg.solve(cov_xx, c_xr)
            r_var = (rc * rc).sum() / max(n - 1, 1)
            r2 = float(((c_xr @ g_x) / (r_var + 1e-8)).clamp(0.0, 1.0).item())
            # Store causal linear predictor in raw state space: g_raw = W_s @ g_x (so g_raw^T (s-mu) == g_x^T x).
            g_raw = w64 @ g_x
            self.g_raw_r.copy_(g_raw.to(torch.float32).to(self.device))
            self.alpha_r = min(1.0, max(0.0, r2 / 0.1))

        # Project `x = W_s (s' - mu_s)` orthogonally to `g_x_cur = W_s^{-1} g_raw_r` purely on CPU float64!
        g_raw64 = self.g_raw_r.detach().cpu().to(torch.float64)
        g_x_cur = wi64 @ g_raw64
        g_norm = torch.linalg.vector_norm(g_x_cur)
        if g_norm.item() > 1e-8 and self.alpha_r > 0.0:
            g_hat = g_x_cur / g_norm
            p_perp = eye - float(self.alpha_r) * torch.outer(g_hat, g_hat)
        else:
            p_perp = eye

        a_new = (p_perp @ w64).to(torch.float32).to(self.device)
        b_new = (-(p_perp @ (w64 @ mu64))).to(torch.float32).to(self.device)
        self.A_perp.copy_(a_new)
        self.b_perp.copy_(b_new)

        if self.seeded:
            self._update_covariant_modes_and_popart_()

    @torch.no_grad()
    def _update_covariant_modes_and_popart_(self) -> None:
        """Keep `p0_modes, u_modes, delta_modes` covariant with `A_perp` and apply scalar PopArt to `M^{(k)}`."""
        for k in range(1, self.num_selves):
            p0_k = _exact_fp32_linear(self.p_raw_anchor[k], self.A_perp, self.b_perp)
            pk = _exact_fp32_linear(self.p_raw_target[k], self.A_perp, self.b_perp)
            diff = pk - p0_k
            new_norm = float(torch.linalg.vector_norm(diff).item())
            old_norm = float(self._mode_norms[k].item())
            if new_norm > 1e-6:
                self.p0_modes[k].copy_(p0_k)
                self.u_modes[k].copy_(diff / new_norm)
                self.delta_modes[k] = self.args.mode_margin_frac * new_norm
                self._mode_norms[k] = new_norm
                if old_norm > 1e-6:
                    scale_k = float(np.clip(new_norm / old_norm, 0.85, 1.18))
                    c = self.critic.num_critics
                    sl = slice(c * k, c * (k + 1))
                    self.critic.q3.weight[sl, :, 1].mul_(scale_k)
                    self.critic.q3.bias[sl, 0, 1].mul_(scale_k)
                    self.critic_target.q3.weight[sl, :, 1].mul_(scale_k)
                    self.critic_target.q3.bias[sl, 0, 1].mul_(scale_k)
                    self.bounds.running_min[k, 1].mul_(scale_k)
                    self.bounds.running_max[k, 1].mul_(scale_k)
                    self.bounds.min_target[k, 1].mul_(scale_k)
                    self.bounds.max_target[k, 1].mul_(scale_k)

    @torch.no_grad()
    def _refresh_h_ref_(self) -> None:
        """Refresh the 50/50 global + recent 2048-pt GPU reservoir `H_ref` in current `phi_perp` coords."""
        size = self.buffer.size
        if size == 0:
            return
        n_ref = self.args.exp_ref_size
        n_global = n_ref // 2
        n_recent = n_ref - n_global
        idx_global = torch.randint(0, size, (n_global,), device=self.device, dtype=torch.int64)
        recent_len = min(size, self.args.exp_recent_window)
        offs = torch.randint(0, recent_len, (n_recent,), device=self.device, dtype=torch.int64)
        idx_recent = (self.buffer.ptr + self.args.buffer_size - 1 - offs) % self.args.buffer_size
        idx = torch.cat([idx_global, idx_recent], dim=0)
        h_raw = self.buf_h_raw_next.index_select(0, idx)
        w = self.buf_w_ema_next.index_select(0, idx)
        h_ref = _exact_fp32_linear(h_raw, self.A_perp) + w * self.b_perp
        self.H_ref.copy_(h_ref)

        if not self.sigma_0_frozen and size >= self.args.learning_starts:
            probe = h_ref[: min(512, n_ref)]
            dists = torch.cdist(probe, h_ref, compute_mode="donot_use_mm_for_euclid_dist")
            k_eff = min(self.args.exp_knn_k + 1, n_ref)
            # Exclude self-distance (0) at col 0 when probe is a subset of h_ref.
            knn_d = torch.topk(dists, k=k_eff, dim=1, largest=False).values[:, 1:].mean(dim=1)
            med = float(torch.median(knn_d).item())
            self.sigma_0.fill_(max(med, 1e-3))
            self.sigma_0_frozen = True

    @torch.no_grad()
    def flush(self, *, owner: int, terminated: bool, global_step: int = 0) -> None:
        """Upload staged episode + metadata, update SPD whiteners, `H_ref`, and dual ascent."""
        n = self.buffer.staged
        if n == 0:
            return
        start_ptr = self.buffer.ptr
        uploaded = self.buffer.flush()
        cap = self.args.buffer_size
        index = (start_ptr + torch.arange(n, device=self.device, dtype=torch.int64)) % cap

        self.buf_h_raw.index_copy_(0, index, self._stg_h_raw[:n].to(self.device))
        self.buf_h_raw_next.index_copy_(0, index, self._stg_h_raw_next[:n].to(self.device))
        self.buf_w_ema.index_copy_(0, index, self._stg_w_ema[:n].to(self.device))
        self.buf_w_ema_next.index_copy_(0, index, self._stg_w_ema_next[:n].to(self.device))

        steps = torch.arange(n, device=self.device, dtype=torch.int32)
        self.buf_ep_step.index_copy_(0, index, steps)
        self.buf_ep_len.index_fill_(0, index, int(n))
        if terminated:
            sbt = (n - 1) - steps
            self.buf_steps_before_term.index_copy_(0, index, sbt)
        else:
            # Truncated / timeout: never a true death, so give infinite survival margin.
            self.buf_steps_before_term.index_fill_(0, index, 10000)
        self.buf_owner.index_fill_(0, index, int(owner))

        self.buf_size_t.fill_(self.buffer.size)
        self.buf_ptr_t.fill_(self.buffer.ptr)
        self.buf_recent_len_t.fill_(min(self.buffer.size, self.args.exp_recent_window))

        s, a = self.obs_dim, self.action_dim
        s_ep = uploaded[:, :s]
        s_next_ep = uploaded[:, s + a : 2 * s + a]
        r_ep = uploaded[:, -2]

        # Live positive RMS reward scale over recent+global replay (tracks rising returns 0.6 -> 12 -> 30!).
        # Never frozen and never mean-subtracted (preserves positive sign on terminating tasks).
        recent_len = min(self.buffer.size, self.args.exp_recent_window)
        n_rms = min(recent_len, 4096)
        offs_rms = torch.randint(0, recent_len, (n_rms,), device=self.device, dtype=torch.int64)
        idx_rms = (self.buffer.ptr + cap - 1 - offs_rms) % cap
        r_sample = self.buffer.storage.index_select(0, idx_rms)[:, -2].detach().cpu().to(torch.float64)
        rms_val = math.sqrt(float(r_sample.pow(2).mean().item()))
        self.live_rms_r.fill_(max(rms_val, 1e-3))

        if self.drift_detector is not None:
            self.drift_detector.update_episode(s_ep)
            self.obs_encoder.sync_drift_from_(self.drift_detector)

        # OnlineSPDWhitener maintenance (exact O(d) geodesic trust-region updates).
        if not self.state_whitener.initialized:
            if self.buffer.size >= self.args.learning_starts:
                all_s = self.buffer.storage[: self.buffer.size, :s]
                all_s2 = self.buffer.storage[: self.buffer.size, s + a : 2 * s + a]
                all_r = self.buffer.storage[: self.buffer.size, -2]
                self.state_whitener.init_from_samples(all_s)
                self.delta_whitener.init_from_samples(all_s2 - all_s)
                self.delta_W.copy_(self.delta_whitener.W)
                if self.drift_obs_whitener is not None:
                    self.drift_obs_whitener.init_from_samples(self.drift_detector.strip_drift(all_s))
                    for mod in (self.obs_encoder, self.obs_snap1, self.obs_snap2, self.obs_snap3):
                        mod.sync_zca_from_(self.drift_obs_whitener)
                        mod.sync_drift_from_(self.drift_detector)
                elif self.obs_encoder.uses_zca:
                    for mod in (self.obs_encoder, self.obs_snap1, self.obs_snap2, self.obs_snap3):
                        mod.sync_zca_from_(self.state_whitener)
                self._recompute_phi_perp_transform_(all_s2, all_r)
                self._refresh_h_ref_()
                self.refresh_host()
        else:
            self.state_whitener.update_from_samples(s_ep, update_mu=True)
            self.delta_whitener.update_from_samples(s_next_ep - s_ep, update_mu=False)
            self.delta_W.copy_(self.delta_whitener.W)
            if self.drift_obs_whitener is not None:
                self.drift_obs_whitener.update_from_samples(self.drift_detector.strip_drift(s_ep), update_mu=False)
                self.obs_encoder.sync_zca_from_(self.drift_obs_whitener)
            elif self.obs_encoder.uses_zca:
                self.obs_encoder.sync_zca_from_(self.state_whitener)
            # Refresh causal reward projection on a large recent+global sample until seed_step (then freeze g_raw_r!).
            if not self.reward_ortho_frozen:
                sample_n = min(self.buffer.size, 8192)
                ridx = torch.randint(0, self.buffer.size, (sample_n,), device=self.device)
                sub = self.buffer.storage.index_select(0, ridx)
                self._recompute_phi_perp_transform_(sub[:, s + a : 2 * s + a], sub[:, -2])
            else:
                self._recompute_phi_perp_transform_(s_next_ep, r_ep)
            self._refresh_h_ref_()

        # Empirical rollout dual ascent for niche owner `k in 1..K`.
        if self.seeded and 1 <= owner < self.num_selves:
            start_i = min(20, n // 2)
            raw_h_ep = (self._stg_h_raw_next_np[start_i:n] / np.maximum(self._stg_w_ema_next_np[start_i:n], 1e-6)).mean(
                axis=0
            )
            if self.slot_h_raw_ema[owner] is None:
                self.slot_h_raw_ema[owner] = raw_h_ep.copy()
            else:
                self.slot_h_raw_ema[owner] = 0.8 * self.slot_h_raw_ema[owner] + 0.2 * raw_h_ep
            self._update_dual_angle_(owner)

    @torch.no_grad()
    def _update_dual_angle_(self, k: int) -> None:
        h_raw_k = self.slot_h_raw_ema[k]
        if h_raw_k is None:
            return
        h_k = _exact_fp32_linear(torch.tensor(h_raw_k, dtype=torch.float32, device=self.device), self.A_perp, self.b_perp)
        proj = float(torch.dot(self.u_modes[k], h_k - self.p0_modes[k]).item())
        delta_k = float(self.delta_modes[k].item())
        margin = proj - delta_k
        self.slot_margin[k] = margin

        lo = math.log(math.tan(math.radians(self.args.theta_min_deg)))
        hi = math.log(math.tan(math.radians(self.args.theta_max_deg)))
        self.log_lambda[k] = float(
            np.clip(self.log_lambda[k] - self.args.dual_lr * math.tanh(margin / max(delta_k, 1e-4)), lo, hi)
        )
        theta = math.atan(math.exp(self.log_lambda[k]))
        self.theta_deg[k] = math.degrees(theta)
        self.actor_weights[k, 0] = math.cos(theta)
        self.actor_weights[k, 1] = math.sin(theta)

    # ---- Stage B: Candidate Filtering, Pay-Anchored Farthest-Point Seeding & Recycling --------
    @torch.no_grad()
    def _collect_denoised_candidates(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(p_raw_denoised, h_denoised, p_raw_pay_anchor)` from surviving, active replay states."""
        size = self.buffer.size
        ep_len = self.buf_ep_len[:size]
        ep_step = self.buf_ep_step[:size]
        sbt = self.buf_steps_before_term[:size]

        ep_len_med = int(torch.median(ep_len.to(torch.float32)).item())
        min_step = torch.minimum(torch.full_like(ep_len, 20), torch.div(ep_len, 2, rounding_mode="floor"))
        valid_mask = (ep_len >= max(4, ep_len_med)) & (ep_step >= min_step) & (sbt >= 10)
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
        if valid_idx.numel() < 64:
            valid_mask = (ep_step >= min_step) & (sbt >= 3)
            valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
        if valid_idx.numel() < 16:
            valid_idx = torch.arange(size, device=self.device, dtype=torch.int64)

        n_cand = min(self.args.cand_pool_size, int(valid_idx.numel()))
        perm = torch.randperm(valid_idx.numel(), device=self.device)[:n_cand]
        cand_idx = valid_idx.index_select(0, perm)

        # Activity filter: keep top 75% by 1-step whitened dynamical activity e_t.
        s, a = self.obs_dim, self.action_dim
        rows = self.buffer.storage.index_select(0, cand_idx)
        v_delta = _exact_fp32_linear(rows[:, s + a : 2 * s + a] - rows[:, :s], self.delta_W)
        e_cand = torch.linalg.vector_norm(v_delta, dim=-1) / math.sqrt(s)
        if cand_idx.numel() >= 32:
            k_keep = max(16, int(0.75 * int(cand_idx.numel())))
            top_rel = torch.topk(e_cand, k=k_keep, largest=True).indices
            cand_idx = cand_idx.index_select(0, top_rel)

        # Bias-corrected raw state EMA.
        raw_h = self.buf_h_raw_next.index_select(0, cand_idx) / self.buf_w_ema_next.index_select(0, cand_idx).clamp(
            min=1e-6
        )
        h_cand = _exact_fp32_linear(raw_h, self.A_perp, self.b_perp)

        # 16-NN local-mean denoising (exact O(d)-equivariant!).
        k_nn = min(self.args.denoise_knn_k, int(h_cand.shape[0]))
        dists = torch.cdist(h_cand, h_cand, compute_mode="donot_use_mm_for_euclid_dist")
        nn_idx = torch.topk(dists, k=k_nn, dim=1, largest=False).indices  # (M, k_nn)
        p_raw_denoised = raw_h[nn_idx].mean(dim=1)
        h_denoised = _exact_fp32_linear(p_raw_denoised, self.A_perp, self.b_perp)

        # Pay anchor p_raw_0 from pi_0 surviving transitions (fallback to C_active mean).
        pay_mask = valid_mask & (self.buf_owner[:size] == 0)
        pay_idx = torch.nonzero(pay_mask, as_tuple=False).squeeze(1)
        if pay_idx.numel() >= 16:
            if pay_idx.numel() > 4096:
                pay_idx = pay_idx[torch.randperm(pay_idx.numel(), device=self.device)[:4096]]
            p_raw_0 = (
                self.buf_h_raw_next.index_select(0, pay_idx)
                / self.buf_w_ema_next.index_select(0, pay_idx).clamp(min=1e-6)
            ).mean(dim=0)
        else:
            p_raw_0 = raw_h.mean(dim=0)

        return p_raw_denoised, h_denoised, p_raw_0

    @torch.no_grad()
    def _install_slot_prototype_(self, k: int, p_raw_0: torch.Tensor, p_raw_target: torch.Tensor, step: int) -> None:
        self.p_raw_anchor[k].copy_(p_raw_0)
        self.p_raw_target[k].copy_(p_raw_target)
        p0_k = _exact_fp32_linear(p_raw_0, self.A_perp, self.b_perp)
        pk = _exact_fp32_linear(p_raw_target, self.A_perp, self.b_perp)
        diff = pk - p0_k
        norm = float(torch.linalg.vector_norm(diff).item())
        self.p0_modes[k].copy_(p0_k)
        if norm > 1e-6:
            self.u_modes[k].copy_(diff / norm)
            self.delta_modes[k] = self.args.mode_margin_frac * norm
            self._mode_norms[k] = norm
        else:
            # Degenerate fallback: random unit vector in phi_perp subspace.
            rand_v = F.linear(torch.randn(self.obs_dim, device=self.device), self.A_perp)
            rv_norm = float(torch.linalg.vector_norm(rand_v).item())
            self.u_modes[k].copy_(rand_v / max(rv_norm, 1e-6))
            self.delta_modes[k] = 0.5
            self._mode_norms[k] = 1.0

        self._reset_niche_slot_(k, step)

    @torch.no_grad()
    def _reset_niche_slot_(self, k: int, step: int) -> None:
        iso = bool(self.args.isotropic_init)
        _reinit_ensemble_actor_slot_(self.actor, k, isotropic_init=iso)
        _reinit_ensemble_critic_slot_(self.critic, k, isotropic_init=iso)
        # Copy initialized slot to targets.
        for dst, src in zip(self.actor_target.parameters(), self.actor.parameters()):
            dst[k].copy_(src[k])
        c = self.critic.num_critics
        sl = slice(c * k, c * (k + 1))
        for dst, src in zip(self.critic_target.parameters(), self.critic.parameters()):
            dst[sl].copy_(src[sl])

        if self.log_alpha is not None:
            self.log_alpha.data[k] = 0.0
            _zero_adam_slice_(self.aa_optimizer, self.log_alpha, k)
        for p in self.actor.parameters():
            _zero_adam_slice_(self.aa_optimizer, p, k)
        for p in self.critic.parameters():
            _zero_adam_slice_(self.crit_optimizer, p, sl)

        self.bounds.running_min[k].fill_(1e8)
        self.bounds.running_max[k].fill_(-1e8)
        self.bounds.min_target[k].zero_()
        self.bounds.max_target[k].zero_()

        theta_rad = math.radians(self.args.theta_init_deg)
        self.log_lambda[k] = math.log(math.tan(theta_rad))
        self.theta_deg[k] = self.args.theta_init_deg
        self.actor_weights[k, 0] = math.cos(theta_rad)
        self.actor_weights[k, 1] = math.sin(theta_rad)
        self.slot_mask[k] = 1.0
        self.mode_active_mask[k] = 1.0

        self.slot_birth_step[k] = int(step)
        self.slot_pay_eval[k] = 0.0
        self.slot_pay_prev[k] = 0.0
        self.slot_pay_best[k] = -1e9
        self.slot_pay_50k[k] = 0.0
        self.slot_margin[k] = 0.0
        self.slot_h_raw_ema[k] = None
        self.promote_streaks[k] = 0

    @torch.no_grad()
    def seed_prototypes(self, global_step: int) -> dict:
        """Extract initial K guaranteed-reachable macroscopic prototypes via Pay-Anchored Farthest-Point Selection."""
        # Freeze causal linear reward direction g_raw_r at seed_step so future rolling/pay correlation never erases it!
        self.reward_ortho_frozen = True
        p_raw_den, h_den, p_raw_0 = self._collect_denoised_candidates()
        p_0 = _exact_fp32_linear(p_raw_0, self.A_perp, self.b_perp)
        self.p_raw_anchor[0].copy_(p_raw_0)
        self.p_raw_target[0].copy_(p_raw_0)
        self.p0_modes[0].copy_(p_0)

        min_dist = torch.linalg.vector_norm(h_den - p_0.unsqueeze(0), dim=-1)
        chosen_dists = []
        for k in range(1, self.num_selves):
            best_i = int(torch.argmax(min_dist).item())
            chosen_dists.append(float(min_dist[best_i].item()))
            self._install_slot_prototype_(k, p_raw_0, p_raw_den[best_i], global_step)
            d_new = torch.linalg.vector_norm(h_den - h_den[best_i].unsqueeze(0), dim=-1)
            min_dist = torch.minimum(min_dist, d_new)

        self.seeded = True
        self._next_recycle_step = global_step + self.args.recycle_freq
        self._next_50k_snap_step = global_step + 50000
        self.refresh_host()
        return {"chosen_dists": chosen_dists, "num_candidates": int(h_den.shape[0])}

    @torch.no_grad()
    def maybe_recycle_slot(self, global_step: int) -> Optional[dict]:
        """Gated single-slot recycling: admit a genuinely novel late discovery into the worst expired non-leading slot."""
        if not self.seeded or global_step < self._next_recycle_step:
            return None
        self._next_recycle_step = global_step + self.args.recycle_freq

        p_raw_den, h_den, p_raw_0 = self._collect_denoised_candidates()
        p_0 = _exact_fp32_linear(p_raw_0, self.A_perp, self.b_perp)
        existing = [p_0] + [
            _exact_fp32_linear(self.p_raw_target[k], self.A_perp, self.b_perp) for k in range(1, self.num_selves)
        ]
        existing_mat = torch.stack(existing, dim=0)  # (K+1, d)

        # Pairwise median distance among existing prototypes (excluding diagonal).
        pdist = torch.cdist(existing_mat, existing_mat, compute_mode="donot_use_mm_for_euclid_dist")
        triu = pdist[torch.triu(torch.ones_like(pdist, dtype=torch.bool), diagonal=1)]
        med_dist = float(torch.median(triu).item()) if triu.numel() > 0 else 1.0

        # Distance from each candidate to nearest existing prototype.
        d_to_exist = torch.cdist(h_den, existing_mat, compute_mode="donot_use_mm_for_euclid_dist").amin(dim=1)
        best_i = int(torch.argmax(d_to_exist).item())
        max_new_dist = float(d_to_exist[best_i].item())
        novelty_ratio = max_new_dist / max(med_dist, 1e-6)

        if self.writer is not None:
            self.writer.add_scalar("proto/novelty_ratio", novelty_ratio, global_step)
            self.writer.add_scalar("proto/median_pairwise_dist", med_dist, global_step)

        if novelty_ratio <= self.args.recycle_novelty_ratio:
            return None

        # Eligible slots: age >= protect_steps AND not the current highest-pay niche!
        best_niche = 1 + int(np.argmax(self.slot_pay_eval[1:]))
        eligible = [
            k
            for k in range(1, self.num_selves)
            if (global_step - int(self.slot_birth_step[k]) >= self.args.protect_steps) and (k != best_niche)
        ]
        if not eligible:
            return None

        def _slot_score(k: int) -> float:
            growth_50k = max(0.0, float(self.slot_pay_eval[k] - self.slot_pay_50k[k]))
            return float(self.slot_pay_best[k]) + 2.0 * growth_50k

        worst_k = min(eligible, key=_slot_score)
        self._install_slot_prototype_(worst_k, p_raw_0, p_raw_den[best_i], global_step)
        self.total_recycles += 1
        self.refresh_host()
        return {"recycled_slot": worst_k, "novelty_ratio": novelty_ratio, "new_dist": max_new_dist}

    # ---- Stage C: Exact Tier 2 Verified Basin Promotion ---------------------------------------
    @torch.no_grad()
    def promote_slot_to_pay(self, k: int) -> None:
        """Zero-valley-drop promotion: copy slot `k` actor, critic, targets, log_alpha, pay bounds -> slot 0
        and zero slot-0 Adam state IN PLACE (CUDA-graph safe!)."""
        if not (1 <= k < self.num_selves):
            raise ValueError(f"promote_slot_to_pay expects 1 <= k < {self.num_selves}, got {k}")
        for p in self.actor.parameters():
            p[0].copy_(p[k])
        for p in self.actor_target.parameters():
            p[0].copy_(p[k])

        c = self.critic.num_critics
        sl_dst = slice(0, c)
        sl_src = slice(c * k, c * (k + 1))
        for p in self.critic.parameters():
            p[sl_dst].copy_(p[sl_src])
        for p in self.critic_target.parameters():
            p[sl_dst].copy_(p[sl_src])

        if self.log_alpha is not None:
            self.log_alpha.data[0].copy_(self.log_alpha.data[k])
            _zero_adam_slice_(self.aa_optimizer, self.log_alpha, 0)
        for p in self.actor.parameters():
            _zero_adam_slice_(self.aa_optimizer, p, 0)
        for p in self.critic.parameters():
            _zero_adam_slice_(self.crit_optimizer, p, sl_dst)

        # Copy pay value bounds (column 0) from slot k -> slot 0.
        self.bounds.running_min[0, 0].copy_(self.bounds.running_min[k, 0])
        self.bounds.running_max[0, 0].copy_(self.bounds.running_max[k, 0])
        self.bounds.min_target[0, 0].copy_(self.bounds.min_target[k, 0])
        self.bounds.max_target[0, 0].copy_(self.bounds.max_target[k, 0])

        self.total_promotions += 1
        self.promote_streaks[:] = 0
        self.refresh_host()

    def check_and_apply_promotion(self, eval_pays: np.ndarray, global_step: int) -> Optional[int]:
        """Update per-niche eval stats and apply Tier 2 promotion if a niche beats pi_0 for `promote_streak` evals."""
        self.slot_pay_prev[:] = self.slot_pay_eval
        self.slot_pay_eval[:] = eval_pays
        self.slot_pay_best[:] = np.maximum(self.slot_pay_best, eval_pays)
        if global_step >= self._next_50k_snap_step:
            self.slot_pay_50k[:] = eval_pays
            self._next_50k_snap_step = global_step + 50000

        if not self.seeded:
            return None

        pay0 = float(eval_pays[0])
        thresh = max(pay0 * self.args.promote_ratio, pay0 + self.args.promote_min_abs_gain)
        for k in range(1, self.num_selves):
            if float(eval_pays[k]) > thresh:
                self.promote_streaks[k] += 1
            else:
                self.promote_streaks[k] = 0

        qualified = [k for k in range(1, self.num_selves) if self.promote_streaks[k] >= self.args.promote_streak]
        if not qualified:
            return None
        best_k = max(qualified, key=lambda k: float(eval_pays[k]))
        self.promote_slot_to_pay(best_k)
        return best_k

    # ---- Rollout Allocation Schedule (25% pi_0, 15% pi_exp, 60% niches 50/50 uni+growth) ------
    def choose_rollout_self(self, global_step: int, rng: np.random.Generator) -> int:
        if global_step < self.args.learning_starts:
            return -1
        if not self.seeded:
            return 0 if rng.random() < 0.5 else self.exp_owner_id
        u = float(rng.random())
        if u < 0.25:
            return 0
        if u < 0.40:
            return self.exp_owner_id
        if u < 0.70:
            return int(rng.integers(1, self.num_selves))
        # Growth-weighted 30% bonus across niches 1..K.
        pays = self.slot_pay_eval[1:]
        growth = pays - self.slot_pay_prev[1:]
        z_g = (growth - growth.mean()) / (growth.std() + 1e-4)
        z_p = (pays - pays.mean()) / (pays.std() + 1e-4)
        fresh = ((global_step - self.slot_birth_step[1:]) < 60000).astype(np.float64)
        logits = z_g + 0.5 * z_p + fresh
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        return 1 + int(rng.choice(self.num_niches, p=probs))

    # ---- Compiled Loss Functions (Graph-Safe!) ------------------------------------------------
    def _enc_loss_fn(self, raw_s: torch.Tensor, raw_s2: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            enc_s = self.obs_snap1(raw_s)
            enc_s2 = self.obs_snap1(raw_s2)
        zs_s, next_zs = self.encoder.zs_pair(enc_s, enc_s2)
        return F.mse_loss(self.encoder.zsa(zs_s, action), next_zs)

    def _fixed_zsa_raw_fn(self, fzs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.fixed_encoder.zsa(fzs, action)

    def _crit_target_fn(
        self,
        raw_s2: torch.Tensor,
        enc_s2_snap1: torch.Tensor,
        enc_s2_snap3: torch.Tensor,
        zs2: torch.Tensor,
        reward: torch.Tensor,
        not_done: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        args = self.args
        k_tot, b = self.num_selves, raw_s2.shape[0]
        with torch.no_grad():
            # Raw unscaled reward for Q_pay (100% stationary, zero PopArt needed!).
            r_pay = reward.squeeze(1)  # (B,)
            phi_perp_s2 = _exact_fp32_linear(raw_s2, self.A_perp, self.b_perp)  # (B, obs_dim)
            diff = phi_perp_s2.unsqueeze(0) - self.p0_modes.unsqueeze(1)  # (K+1, B, obs_dim)
            proj = (diff * self.u_modes.unsqueeze(1)).sum(dim=-1)  # (K+1, B)
            # Non-negative mode reward: >= +mode_floor at p_0, linearly unbounded along +u_k!
            r_mode = (proj.clamp(min=-args.mode_floor) + args.mode_floor) * self.mode_active_mask.unsqueeze(1)
            r_both = torch.stack([r_pay.unsqueeze(0).expand(k_tot, b), r_mode], dim=-1)  # (K+1, B, 2)

            n_clip = (noise * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
            next_mu, _ = self.actor_target(enc_s2_snap3, zs2)  # (K+1, B, A)
            next_action = (next_mu + n_clip).clamp(-1.0, 1.0)
            zs2_k = zs2.unsqueeze(0).expand(k_tot, b, -1)
            zsa2 = self.fixed_encoder_target.zsa(
                zs2_k.reshape(k_tot * b, -1), next_action.reshape(k_tot * b, -1)
            ).view(k_tot, b, -1)
            q2 = self.critic_target(enc_s2_snap1, next_action, zsa2, zs2_k)  # (K+1, B, 2_crit, 2_out)
            q2_min = q2.amin(dim=2)  # (K+1, B, 2_out)
            q2_clamped = self.bounds.clamp(q2_min)
            return r_both + not_done.unsqueeze(0) * args.gamma * q2_clamped  # (K+1, B, 2_out)

    def _crit_online_fn(
        self,
        raw_s: torch.Tensor,
        action: torch.Tensor,
        fixed_zsa: torch.Tensor,
        fixed_zs: torch.Tensor,
        q_target: torch.Tensor,
    ):
        enc_s_live = self.obs_encoder(raw_s)
        q_pred = self.critic(enc_s_live, action, fixed_zsa, fixed_zs)  # (K+1, B, 2_crit, 2_out)
        td = (q_pred - q_target.unsqueeze(2)).abs()
        min_p = self.args.min_priority
        huber = torch.where(td < min_p, 0.5 * td.pow(2), min_p * td)  # (K+1, B, 2_crit, 2_out)
        # Sum across disjoint towers (exact TD7 per-tower LR scaling); average [pay, mode] within each niche.
        loss_pay = huber[:, :, :, 0].sum(dim=2).mean(dim=1)  # (K+1,)
        loss_mode = huber[:, :, :, 1].sum(dim=2).mean(dim=1)  # (K+1,)
        per_slot_loss = torch.where(
            self.mode_active_mask > 0.5, 0.5 * (loss_pay + loss_mode), loss_pay
        ) * self.slot_mask
        critic_loss = per_slot_loss.sum()

        out_mask = torch.stack([self.slot_mask, self.mode_active_mask * self.slot_mask], dim=1)  # (K+1, 2)
        # Put td_mode on live_rms_r scale inside LAP priority so mode TD errors aren't drowned out by raw pay TD.
        td_for_prio = torch.stack([td.detach()[..., 0], td.detach()[..., 1] * self.live_rms_r], dim=-1)
        td_masked = td_for_prio * out_mask[:, None, None, :]
        prio = td_masked.amax(dim=(0, 2, 3)).clamp(min=min_p).pow(self.args.lap_alpha)

        pay_q_mean = q_pred[0, :, :, 0].detach().mean()
        mode_denom = self.mode_active_mask.sum().clamp(min=1.0)
        mode_q_mean = (q_pred[:, :, :, 1].detach().mean(dim=(1, 2)) * self.mode_active_mask).sum() / mode_denom
        return critic_loss, prio, pay_q_mean, mode_q_mean, enc_s_live.detach()

    def _aa_loss_fn(
        self,
        enc_s_snap2: torch.Tensor,
        enc_s_for_crit: torch.Tensor,
        fixed_zs: torch.Tensor,
        eps: torch.Tensor,
    ):
        k_tot, b = self.num_selves, enc_s_snap2.shape[0]
        mu, log_std = self.actor(enc_s_snap2, fixed_zs)  # (K+1, B, A)
        action = mu + log_std.exp() * eps if self.args.sd_noise else mu
        zs_k = fixed_zs.unsqueeze(0).expand(k_tot, b, -1)
        zsa = self.fixed_encoder.zsa(zs_k.reshape(k_tot * b, -1), action.reshape(k_tot * b, -1)).view(k_tot, b, -1)
        q_vals = self.critic(enc_s_for_crit, action, zsa, zs_k).mean(dim=2)  # (K+1, B, 2)
        # Divide Q_pay by live_rms_r ONLY inside the actor loss -> exact 1:1 pay-vs-mode parity at all steps!
        q_balanced = torch.stack([q_vals[..., 0] / self.live_rms_r, q_vals[..., 1]], dim=-1)
        slot_obj = (q_balanced * self.actor_weights[:, None, :]).sum(dim=-1)  # (K+1, B)
        actor_loss_k = -slot_obj.mean(dim=1)  # (K+1,)
        if self.args.sd_noise:
            alpha = self.log_alpha.detach().exp()  # (K+1,)
            ent_k = log_std.sum(dim=-1).mean(dim=1)  # (K+1,)
            actor_loss_k = actor_loss_k - alpha * ent_k
            alpha_loss_k = -(self.log_alpha.exp() * (self.target_entropy - ent_k.detach()))
            total_loss = ((actor_loss_k + alpha_loss_k) * self.slot_mask).sum()
            sigma0 = log_std[0].detach().exp()
            sigma_stats = torch.stack([sigma0.mean(), sigma0.amin(), sigma0.amax()])
        else:
            total_loss = (actor_loss_k * self.slot_mask).sum()
            sigma_stats = torch.zeros(3, device=self.device)
        return total_loss, actor_loss_k[0].detach(), sigma_stats

    def _exp_crit_fn(
        self,
        raw_s: torch.Tensor,
        action: torch.Tensor,
        raw_s2: torch.Tensor,
        not_done: torch.Tensor,
        h_raw_s: torch.Tensor,
        w_s: torch.Tensor,
        h_raw_s2: torch.Tensor,
        w_s2: torch.Tensor,
        enc_s: torch.Tensor,
        enc_s2_snap3: torch.Tensor,
        enc_s2_crit: torch.Tensor,
        fzs: torch.Tensor,
        zs2: torch.Tensor,
        noise: torch.Tensor,
    ):
        args = self.args
        with torch.no_grad():
            h_s = _exact_fp32_linear(h_raw_s, self.A_perp) + w_s * self.b_perp
            h_s2 = _exact_fp32_linear(h_raw_s2, self.A_perp) + w_s2 * self.b_perp
            v_delta = _exact_fp32_linear(raw_s2 - raw_s, self.delta_W)
            e_t = torch.linalg.vector_norm(v_delta, dim=-1) / math.sqrt(self.obs_dim)
            dists = torch.cdist(h_s2, self.H_ref, compute_mode="donot_use_mm_for_euclid_dist")
            knn_d = torch.topk(dists, k=args.exp_knn_k, dim=1, largest=False).values.mean(dim=1)
            u_nov = knn_d / (self.sigma_0 + 1e-6)
            nov = u_nov / (1.0 + 0.1 * u_nov)
            r_exp = (args.exp_c_surv + torch.tanh(e_t / args.exp_gate_e0) * nov).unsqueeze(1)

            fzsa = self.fixed_encoder.zsa(fzs, action)
            n_clip = (noise * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
            next_mu = self.actor_exp_target.mu_only(enc_s2_snap3, zs2, h_s2)
            next_action = (next_mu + n_clip).clamp(-1.0, 1.0)
            zsa2 = self.fixed_encoder_target.zsa(zs2, next_action)
            q2 = self.critic_exp_target(enc_s2_crit, next_action, zsa2, zs2, h_s2).squeeze(-1).amin(dim=1, keepdim=True)
            q2_c = self.bounds_exp.clamp(q2)
            q_target = r_exp + not_done * args.gamma * q2_c

        q_pred = self.critic_exp(enc_s, action, fzsa, fzs, h_s).squeeze(-1)  # (B, 2)
        td = (q_pred - q_target).abs()
        loss = lap_huber(td, args.min_priority)
        return (
            loss,
            q_target.detach(),
            h_s.detach(),
            r_exp.detach().mean(),
            e_t.detach().mean(),
            knn_d.detach().mean(),
        )

    def _exp_aa_fn(self, enc_s: torch.Tensor, fzs: torch.Tensor, h_s: torch.Tensor, eps: torch.Tensor):
        mu, log_std = self.actor_exp(enc_s, fzs, h_s)
        action = mu + log_std.exp() * eps if self.args.sd_noise else mu
        q_val = self.critic_exp(enc_s, action, self.fixed_encoder.zsa(fzs, action), fzs, h_s).mean()
        act_loss = -q_val
        if self.args.sd_noise:
            alpha = self.log_alpha_exp.detach().exp()
            ent = log_std.sum(dim=-1).mean()
            act_loss = act_loss - alpha * ent
            alpha_loss = -(self.log_alpha_exp.exp() * (self.target_entropy_exp - ent.detach()))
            total = act_loss + alpha_loss
        else:
            total = act_loss
        return total, act_loss.detach()

    def _hard_update_device(self) -> None:
        with torch.no_grad():
            for destination, source in self._hard_updates:
                torch._foreach_copy_(destination, source)
            self.fixed_encoder.refresh_fast_cache_()
            self.fixed_encoder_target.refresh_fast_cache_()
            self.buffer.refresh_max_priority()
            self.bounds.sync()
            self.bounds_exp.sync()

    def _sample_exp_indices(self, batch_size: int) -> torch.Tensor:
        b_uni = batch_size // 2
        b_rec = batch_size - b_uni
        u_uni = (torch.rand(b_uni, device=self.device) * self.buf_size_t.to(torch.float32)).long()
        u_uni = torch.minimum(u_uni, self.buffer.last)
        offs = (torch.rand(b_rec, device=self.device) * self.buf_recent_len_t.to(torch.float32)).long()
        offs = torch.minimum(offs, self.buf_recent_len_t - 1)
        u_rec = (self.buf_ptr_t + self.args.buffer_size - 1 - offs) % self.args.buffer_size
        return torch.cat([u_uni, u_rec], dim=0)

    def _make_step(self, update_actor: bool):
        args, device = self.args, self.device
        s_dim, a_dim = self.obs_dim, self.action_dim
        has_state = self.obs_encoder.has_state
        clip_obs = bool(self._obs_grad_params) and args.obs_grad_clip > 0.0

        def step():
            s0 = torch.cuda.current_stream(device)
            batch, ind = self.buffer.sample(args.batch_size)
            raw_s = batch[:, :s_dim]
            action = batch[:, s_dim : s_dim + a_dim]
            raw_s2 = batch[:, s_dim + a_dim : 2 * s_dim + a_dim]
            reward = batch[:, -2:-1]
            not_done = batch[:, -1:]
            noise = torch.randn(self.num_selves, args.batch_size, a_dim, device=device)

            ind_exp = self._sample_exp_indices(args.batch_size)
            exp_batch = self.buffer.storage.index_select(0, ind_exp)
            exp_raw_s = exp_batch[:, :s_dim]
            exp_act = exp_batch[:, s_dim : s_dim + a_dim]
            exp_raw_s2 = exp_batch[:, s_dim + a_dim : 2 * s_dim + a_dim]
            exp_nd = exp_batch[:, -1:]
            h_raw_s = self.buf_h_raw.index_select(0, ind_exp)
            w_s = self.buf_w_ema.index_select(0, ind_exp)
            h_raw_s2 = self.buf_h_raw_next.index_select(0, ind_exp)
            w_s2 = self.buf_w_ema_next.index_select(0, ind_exp)
            exp_noise = torch.randn(args.batch_size, a_dim, device=device)
            eps_e = torch.randn(args.batch_size, a_dim, device=device) if update_actor else None

            self._ev_fork.record(s0)
            self._s_enc.wait_event(self._ev_fork)
            self._s_fxs.wait_event(self._ev_fork)

            # Branch 1 (s_enc): shared SALE encoder + Stage A Explorer (overlapped with Ensemble on s0!).
            with torch.cuda.stream(self._s_enc):
                self.enc_optimizer.zero_grad(set_to_none=False)
                enc_loss = self._enc_loss(raw_s, raw_s2, action)
                enc_loss.backward()
                self.enc_optimizer.step()

                with torch.no_grad():
                    exp_enc_s = self.obs_snap2(exp_raw_s)
                    exp_enc_s2_snap3 = self.obs_snap3(exp_raw_s2)
                    exp_fzs = self.fixed_encoder.zs_fast(exp_enc_s)
                    exp_zs2 = self.fixed_encoder_target.zs_fast(exp_enc_s2_snap3)

                self.exp_crit_optimizer.zero_grad(set_to_none=False)
                exp_closs, exp_qt, exp_h_s, exp_rm, exp_em, exp_km = self._exp_crit(
                    exp_raw_s,
                    exp_act,
                    exp_raw_s2,
                    exp_nd,
                    h_raw_s,
                    w_s,
                    h_raw_s2,
                    w_s2,
                    exp_enc_s,
                    exp_enc_s2_snap3,
                    exp_enc_s2_snap3,
                    exp_fzs,
                    exp_zs2,
                    exp_noise,
                )
                exp_closs.backward()
                self.exp_crit_optimizer.step()

                with torch.no_grad():
                    self.bounds_exp.update(exp_qt, reduce_dims=(0, 1))
                    self.metrics[0].copy_(enc_loss.detach())
                    self.metrics[8].copy_(exp_closs.detach())
                    self.metrics[10].copy_(exp_rm)
                    self.metrics[11].copy_(exp_em)
                    self.metrics[12].copy_(exp_km)

                if update_actor:
                    self.exp_aa_optimizer.zero_grad(set_to_none=False)
                    total_exp_aa, exp_aloss = self._exp_aa(exp_enc_s, exp_fzs, exp_h_s, eps_e)
                    total_exp_aa.backward(inputs=self._exp_actor_grad_params)
                    self.exp_aa_optimizer.step()
                    with torch.no_grad():
                        self.metrics[9].copy_(exp_aloss)

                self._ev_enc_done.record(self._s_enc)

            # Branch 2 (s_fxs): fixed_encoder on obs_snap2.
            with torch.cuda.stream(self._s_fxs):
                with torch.no_grad():
                    enc_s_snap2 = self.obs_snap2(raw_s)
                    fixed_zs = self.fixed_encoder.zs_fast(enc_s_snap2)
                fixed_zsa = self._fixed_zsa_fn(fixed_zs, action)
                self._ev_fxs_done.record(self._s_fxs)

            # Main stream (s0): ensemble target evaluation.
            with torch.no_grad():
                enc_s2_snap3 = self.obs_snap3(raw_s2)
                enc_s2_snap1 = self.obs_snap1(raw_s2) if has_state else enc_s2_snap3
                zs2 = self.fixed_encoder_target.zs_fast(enc_s2_snap3)
            q_target = self._crit_target(raw_s2, enc_s2_snap1, enc_s2_snap3, zs2, reward, not_done, noise)

            s0.wait_event(self._ev_fxs_done)
            self.crit_optimizer.zero_grad(set_to_none=False)
            crit_loss, prio, pay_q_mean, mode_q_mean, enc_s_live = self._crit_online(
                raw_s, action, fixed_zsa, fixed_zs, q_target
            )
            crit_loss.backward()
            if clip_obs:
                torch.nn.utils.clip_grad_norm_(self._obs_grad_params, args.obs_grad_clip)
            self.crit_optimizer.step()

            # Offload LAP update + masked per-slot bounds + metrics onto s_fxs.
            self._ev_crit_done.record(s0)
            self._s_fxs.wait_event(self._ev_crit_done)
            with torch.cuda.stream(self._s_fxs):
                with torch.no_grad():
                    qt_min = q_target.amin(dim=1)
                    qt_max = q_target.amax(dim=1)
                    mask2 = self.slot_mask[:, None] > 0.5
                    self.bounds.running_min.copy_(
                        torch.where(mask2, torch.minimum(self.bounds.running_min, qt_min), self.bounds.running_min)
                    )
                    self.bounds.running_max.copy_(
                        torch.where(mask2, torch.maximum(self.bounds.running_max, qt_max), self.bounds.running_max)
                    )
                    self.buffer.update_priorities(ind, prio)
                    self.metrics[1].copy_(crit_loss.detach())
                    self.metrics[2].copy_(pay_q_mean)
                    self.metrics[3].copy_(mode_q_mean)
                self._ev_post_done.record(self._s_fxs)

            if update_actor:
                eps = torch.randn(self.num_selves, args.batch_size, a_dim, device=device)
                enc_s_for_crit = self.obs_encoder(raw_s).detach() if self.obs_encoder.has_params else enc_s_live
                self.aa_optimizer.zero_grad(set_to_none=False)
                total_aa, act_loss0, sigma_stats = self._aa_loss(enc_s_snap2, enc_s_for_crit, fixed_zs, eps)
                total_aa.backward(inputs=self._actor_grad_params)
                self.aa_optimizer.step()
                with torch.no_grad():
                    self.metrics[4].copy_(act_loss0)
                    self.metrics[5:8].copy_(sigma_stats)

            s0.wait_event(self._ev_post_done)
            s0.wait_event(self._ev_enc_done)

        return step

    # ---- Acting & Burst Training --------------------------------------------------------------
    def select_action(
        self,
        obs: np.ndarray,
        owner: int,
        rng: np.random.Generator,
        h_raw: Optional[np.ndarray] = None,
        w_ema: float = 0.0,
    ) -> np.ndarray:
        if owner == self.exp_owner_id:
            h_cur = self.compute_host_h(h_raw, w_ema)
            mu, log_std = self.exp_policy.act_raw_1d(obs, h_cur)
            sigma = np.exp(log_std) if self.args.sd_noise else self.args.exploration_noise
        else:
            mu, log_std = self.ens_policy.act_self(obs, owner, raw=True)
            sigma = np.exp(log_std) if self.args.sd_noise else self.args.exploration_noise
        return np.clip(mu + sigma * rng.standard_normal(mu.shape, dtype=np.float32), -1.0, 1.0)

    def train_burst(self, steps: int) -> None:
        self.runner.run_burst(steps)
        self.refresh_host()
        if self.writer is not None:
            t = self.training_steps
            vals = dict(zip(self.metric_names, self.metrics.tolist()))
            for name in ("encoder_loss", "critic_loss", "pay_q_mean", "mode_q_mean", "actor_loss"):
                self.writer.add_scalar(f"losses/{name}", vals[name], t)
            for name in ("exp_critic_loss", "exp_actor_loss", "exp_r_mean", "exp_e_mean", "exp_knn_mean"):
                self.writer.add_scalar(f"explorer/{name}", vals[name], t)
            self.writer.add_scalar("charts/pay_max_target", float(self.bounds.max_target[0, 0].item()), t)
            self.writer.add_scalar("charts/pay_min_target", float(self.bounds.min_target[0, 0].item()), t)
            self.writer.add_scalar("charts/live_rms_r", float(self.live_rms_r.item()), t)
            if self.args.sd_noise:
                for name in ("sigma_mean", "sigma_min", "sigma_max"):
                    self.writer.add_scalar(f"charts/{name}", vals[name], t)
                self.writer.add_scalar("losses/alpha_pay", float(self.log_alpha.detach()[0].exp().item()), t)
                self.writer.add_scalar("losses/alpha_exp", float(self.log_alpha_exp.detach().exp().item()), t)

    def checkpoint_dict(self, global_step: int) -> dict:
        """Save checkpoint directly compatible with `benchmarks/td7_selves/audit_suite.py` Path B."""
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "encoder": self.encoder.state_dict(),
            "fixed_encoder": self.fixed_encoder.state_dict(),
            "actor_exp": self.actor_exp.state_dict(),
            "critic_exp": self.critic_exp.state_dict(),
            "obs_encoder": self.obs_encoder.state_dict(),
            "obs_snap1": self.obs_snap1.state_dict(),
            "obs_snap2": self.obs_snap2.state_dict(),
            "obs_snap3": self.obs_snap3.state_dict(),
            "fixed_obs_encoder": self.obs_snap2.state_dict(),
            "obs_encoder_config": self.obs_encoder.config_dict(),
            "obs_mode": self.args.obs_mode,
            "obs_rotation": self.obs_rotation,
            "obs_rotation_seed": self.args.obs_rotation_seed,
            "env_id": self.args.env_id,
            "pay_index": 0,
            "self_names": list(self.self_names),
            "obs_dim": self.obs_dim,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "zs_dim": self.args.zs_dim,
            "hidden_dim": self.args.hidden_dim,
            "sd_noise": self.args.sd_noise,
            "num_selves": self.num_selves,
            "num_niches": self.num_niches,
            "state_whitener": self.state_whitener.state_dict_tensors(),
            "delta_whitener": self.delta_whitener.state_dict_tensors(),
            "A_perp": self.A_perp.detach().cpu(),
            "b_perp": self.b_perp.detach().cpu(),
            "p0_modes": self.p0_modes.detach().cpu(),
            "u_modes": self.u_modes.detach().cpu(),
            "delta_modes": self.delta_modes.detach().cpu(),
            "theta_deg": self.theta_deg.tolist(),
            "live_rms_r": float(self.live_rms_r.item()),
            "sigma_0": float(self.sigma_0.item()),
            "total_promotions": int(self.total_promotions),
            "total_recycles": int(self.total_recycles),
            "global_step": int(global_step),
            "args": vars(self.args),
        }


def evaluate_self(
    ens_policy: HostEnsemblePolicy,
    eval_envs: list,
    self_idx: int,
    max_action: float,
    obs_rotation: Optional[np.ndarray] = None,
    seed_base: int = 100,
) -> tuple[float, float, float, float]:
    """Deterministic lockstep evaluation of decoupled self `self_idx` across `eval_envs`."""
    n = len(eval_envs)
    raw = np.stack([env.reset(seed=seed_base + i)[0] for i, env in enumerate(eval_envs)]).astype(np.float32)
    pitch_idx = _pitch_qpos_index(eval_envs[0])
    qvel_sl = _joint_qvel_slice(eval_envs[0])
    start_p = np.array(
        [float(e.unwrapped.data.qpos[pitch_idx]) if pitch_idx is not None else 0.0 for e in eval_envs],
        dtype=np.float64,
    )
    end_p = start_p.copy()
    returns = np.zeros(n, dtype=np.float64)
    speeds = np.zeros(n, dtype=np.float64)
    lengths = np.zeros(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    while active.any():
        obs_in = raw @ obs_rotation.T if obs_rotation is not None else raw
        actions, _ = ens_policy.act_self(obs_in, self_idx, raw=True)
        for i in np.flatnonzero(active):
            raw[i], reward, terminated, truncated, _ = eval_envs[i].step(actions[i] * max_action)
            returns[i] += float(reward)
            lengths[i] += 1.0
            if pitch_idx is not None:
                end_p[i] = float(eval_envs[i].unwrapped.data.qpos[pitch_idx])
            speeds[i] = max(speeds[i], float(np.abs(eval_envs[i].unwrapped.data.qvel[qvel_sl]).max()))
            active[i] = not (terminated or truncated)
    turns = (end_p - start_p) / (2.0 * math.pi)
    return float(returns.mean()), float(turns.mean()), float(speeds.max()), float(lengths.mean())


def _parse_checkpoint_steps(spec: str) -> list[int]:
    if not spec.strip():
        return []
    return sorted({int(tok.strip()) for tok in spec.split(",") if tok.strip()})


if __name__ == "__main__":
    args = tyro.cli(Args)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    configure_runtime()
    assert torch.cuda.is_available(), "CUDA is required"
    device = torch.device("cuda")

    env = gym.make(args.env_id)
    env.action_space.seed(args.seed)
    assert isinstance(env.action_space, gym.spaces.Box), "only continuous action space is supported"
    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    max_action = float(env.action_space.high[0])

    obs_rotation = make_orthogonal_matrix(obs_dim, args.obs_rotation_seed) if args.obs_rotation_seed >= 0 else None
    agent = ExploreIncubateAgent(obs_dim, action_dim, env.spec.max_episode_steps, args, device, writer, obs_rotation)

    print(
        f"[v6_explore_incubate] env={args.env_id} obs_mode={args.obs_mode} obs_dim={obs_dim} "
        f"enc_dim={agent.state_dim} niches={args.num_niches} rot_seed={args.obs_rotation_seed} "
        f"isotropic_init={args.isotropic_init} seed_step={args.seed_step} c_surv={args.exp_c_surv}",
        flush=True,
    )

    eval_envs = [gym.make(args.env_id) for _ in range(max(args.eval_eps, args.eval_niche_eps))]
    timer = PhaseTimer()
    ckpt_steps = _parse_checkpoint_steps(args.checkpoint_steps)
    saved_ckpts: set[int] = set()

    def maybe_rotate_obs(raw_obs: np.ndarray) -> np.ndarray:
        x = np.asarray(raw_obs, dtype=np.float32)
        return x @ obs_rotation.T if obs_rotation is not None else x

    start_time = time.time()
    allow_train = False
    obs_raw, _ = env.reset(seed=args.seed)
    obs = maybe_rotate_obs(obs_raw)
    h_raw = np.zeros(obs_dim, dtype=np.float32)
    w_ema = 0.0
    owner = agent.choose_rollout_self(0, rng)
    pitch_idx = _pitch_qpos_index(env)
    ep_start_pitch = float(env.unwrapped.data.qpos[pitch_idx]) if pitch_idx is not None else 0.0
    ep_return, ep_length = 0.0, 0
    exp_max_turns = 0.0
    next_timing_log = 10000

    for global_step in range(args.total_timesteps + 1):
        if global_step % args.eval_freq == 0:
            with timer.span("eval", use_cuda=False):
                eval_pays = np.zeros(agent.num_selves, dtype=np.float64)
                eval_turns = np.zeros(agent.num_selves, dtype=np.float64)
                eval_speeds = np.zeros(agent.num_selves, dtype=np.float64)
                eval_lens = np.zeros(agent.num_selves, dtype=np.float64)
                eval_pays[0], eval_turns[0], eval_speeds[0], eval_lens[0] = evaluate_self(
                    agent.ens_policy, eval_envs[: args.eval_eps], 0, max_action, obs_rotation, seed_base=args.seed + 100
                )
                if agent.seeded:
                    for k in range(1, agent.num_selves):
                        eval_pays[k], eval_turns[k], eval_speeds[k], eval_lens[k] = evaluate_self(
                            agent.ens_policy,
                            eval_envs[: args.eval_niche_eps],
                            k,
                            max_action,
                            obs_rotation,
                            seed_base=args.seed + 100,
                        )
            promoted_k = agent.check_and_apply_promotion(eval_pays, global_step)
            writer.add_scalar("charts/episodic_return", eval_pays[0], global_step)
            writer.add_scalar("charts/pay_turns", abs(eval_turns[0]), global_step)
            writer.add_scalar("explorer/max_rollout_turns", exp_max_turns, global_step)
            if agent.seeded:
                best_k = 1 + int(np.argmax(eval_pays[1:]))
                most_rot_k = 1 + int(np.argmax(np.abs(eval_turns[1:])))
                rotating = np.abs(eval_turns[1:]) > 10.0
                best_rot_pay = float(eval_pays[1:][rotating].max()) if rotating.any() else 0.0
                writer.add_scalar("selves/best_other_pay", eval_pays[best_k], global_step)
                writer.add_scalar("selves/max_rotations", abs(eval_turns[most_rot_k]), global_step)
                writer.add_scalar("selves/count_rotating", int(rotating.sum()), global_step)
                writer.add_scalar("selves/best_rotating_pay", best_rot_pay, global_step)
                writer.add_scalar("selves/promotions", agent.total_promotions, global_step)
                writer.add_scalar("selves/recycles", agent.total_recycles, global_step)
                promo_msg = f" | PROMOTED niche_{promoted_k} -> pay!" if promoted_k is not None else ""
                print(
                    f"global_step={global_step}, pay={eval_pays[0]:.1f} (t={eval_turns[0]:.1f}) | "
                    f"best=niche_{best_k}:{eval_pays[best_k]:.0f} (t={eval_turns[best_k]:.1f}, th={agent.theta_deg[best_k]:.0f}d) | "
                    f"most_rot=niche_{most_rot_k}:{eval_turns[most_rot_k]:.1f}t pay={eval_pays[most_rot_k]:.0f}{promo_msg}",
                    flush=True,
                )
            else:
                print(
                    f"global_step={global_step}, pay={eval_pays[0]:.1f} (phase=1, exp_max_turns={exp_max_turns:.1f})",
                    flush=True,
                )

            if global_step and global_step % args.sweep_freq == 0:
                for k in range(1, agent.num_selves):
                    writer.add_scalar(f"niches/pay_{k}", eval_pays[k], global_step)
                    writer.add_scalar(f"niches/turns_{k}", abs(eval_turns[k]), global_step)
                    writer.add_scalar(f"niches/theta_{k}", agent.theta_deg[k], global_step)
                    writer.add_scalar(f"niches/margin_{k}", agent.slot_margin[k], global_step)
                with open(f"runs/{run_name}/selves.jsonl", "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "step": global_step,
                                "names": agent.self_names,
                                "pay": np.round(eval_pays, 1).tolist(),
                                "turns": np.round(eval_turns, 2).tolist(),
                                "joint_speed": np.round(eval_speeds, 1).tolist(),
                                "ep_len": np.round(eval_lens, 1).tolist(),
                                "margin": np.round(agent.slot_margin, 3).tolist(),
                                "theta_deg": np.round(agent.theta_deg, 1).tolist(),
                                "delta": np.round(agent.delta_modes.detach().cpu().numpy(), 3).tolist(),
                                "age": (global_step - agent.slot_birth_step).tolist(),
                                "promotions": int(agent.total_promotions),
                                "recycles": int(agent.total_recycles),
                            }
                        )
                        + "\n"
                    )

        if args.save_model:
            for cs in ckpt_steps:
                if global_step >= cs and cs not in saved_ckpts:
                    ckpt_path = f"runs/{run_name}/{args.exp_name}_step{cs}.cleanrl_model"
                    torch.save(agent.checkpoint_dict(global_step), ckpt_path)
                    saved_ckpts.add(cs)
                    print(f"checkpoint saved to {ckpt_path}", flush=True)

        if global_step == args.total_timesteps:
            break

        with timer.span("rollout", use_cuda=False):
            if allow_train and owner >= 0:
                action = agent.select_action(obs, owner, rng, h_raw=h_raw, w_ema=w_ema)
            else:
                action = (env.action_space.sample() / max_action).astype(np.float32)

        with timer.span("env", use_cuda=False):
            next_raw, reward, terminated, truncated, _ = env.step(action * max_action)
        next_obs = maybe_rotate_obs(next_raw)
        h_raw_next = (1.0 - args.ema_beta) * h_raw + args.ema_beta * next_obs
        w_ema_next = (1.0 - args.ema_beta) * w_ema + args.ema_beta
        true_done = bool(terminated and not truncated)
        agent.stage(obs, action, next_obs, float(reward), float(true_done), h_raw, w_ema, h_raw_next, w_ema_next)

        obs = next_obs
        h_raw = h_raw_next
        w_ema = w_ema_next
        ep_return += float(reward)
        ep_length += 1

        if terminated or truncated:
            if owner == agent.exp_owner_id and pitch_idx is not None:
                ep_turns = abs((float(env.unwrapped.data.qpos[pitch_idx]) - ep_start_pitch) / (2.0 * math.pi))
                exp_max_turns = max(exp_max_turns, ep_turns)
                writer.add_scalar("explorer/ep_len", ep_length, global_step)
                writer.add_scalar("explorer/ep_turns", ep_turns, global_step)
            writer.add_scalar("life/mixed_return", ep_return, global_step)
            writer.add_scalar("charts/episodic_length", ep_length, global_step)
            writer.add_scalar("charts/SPS", int(global_step / max(time.time() - start_time, 1e-6)), global_step)

            with timer.span("update"):
                agent.flush(owner=owner, terminated=true_done, global_step=global_step)
                if not agent.seeded and global_step >= args.seed_step and agent.state_whitener.initialized:
                    seed_info = agent.seed_prototypes(global_step)
                    print(
                        f"  [seed_prototypes @ {global_step}] K={args.num_niches} cand={seed_info['num_candidates']} "
                        f"dists={[round(d, 2) for d in seed_info['chosen_dists']]}",
                        flush=True,
                    )
                elif agent.seeded:
                    rec = agent.maybe_recycle_slot(global_step)
                    if rec is not None:
                        print(
                            f"  [recycle @ {global_step}] slot niche_{rec['recycled_slot']} "
                            f"novelty_ratio={rec['novelty_ratio']:.2f} dist={rec['new_dist']:.2f}",
                            flush=True,
                        )
                if allow_train:
                    agent.train_burst(ep_length)

            if global_step >= args.learning_starts:
                allow_train = True
            if global_step >= next_timing_log:
                next_timing_log += 10000
                for name, stats in timer.summary().items():
                    writer.add_scalar(f"time/{name}_s", stats["total_s"], global_step)
                timer.reset()

            obs_raw, _ = env.reset()
            obs = maybe_rotate_obs(obs_raw)
            h_raw = np.zeros(obs_dim, dtype=np.float32)
            w_ema = 0.0
            owner = agent.choose_rollout_self(global_step, rng)
            ep_start_pitch = float(env.unwrapped.data.qpos[pitch_idx]) if pitch_idx is not None else 0.0
            ep_return, ep_length = 0.0, 0

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save(agent.checkpoint_dict(args.total_timesteps), model_path)
        print(f"model saved to {model_path}", flush=True)

    env.close()
    for eval_env in eval_envs:
        eval_env.close()
    writer.close()
