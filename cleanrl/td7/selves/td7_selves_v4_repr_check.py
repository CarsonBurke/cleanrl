# TD7 SELVES v4 (Representation Isolation): fast 3-stream GPU engine (`selves_core`) isolating observation encoding.
#
# Purpose: test whether the 37k rotating gait in v2 (`--sensor 11`, pitch rate) survives removing the
# privileged `PITCH = 1` sin/cos hardcoding in favor of generic observation lifts:
#   - `--obs-mode sincos_pitch --oracle-raw-sensor 10`: fast reproduction of v2_pitch_oracle (+ checkpoints).
#   - `--obs-mode perdim_fourier --oracle-raw-sensor 10`: uniform per-dim [symlog(x), sin(x), cos(x)] + LN.
#   - `--obs-mode zca --oracle-raw-sensor 10`: exact O(d)-equivariant OnlineSPDWhitener + radial soft-clip.
#   - `--obs-mode zca_fourier --oracle-raw-sensor 10`: [x_zca, sin(W_f @ raw_x + b_f), cos(W_f @ raw_x + b_f)].
#   - `--obs-mode rotinv_fourier --oracle-raw-sensor 10`: [LN(symlog(W_lin @ x)), sin(W_f @ x), cos(W_f @ x)].
#   - `--obs-rotation-seed S`: applies a fixed Haar-random orthogonal matrix Q to raw obs before the agent
#     ever sees it, verifying exact rotational invariance/equivariance (use `--isotropic-init` for step-0 O(d) init).
#
# 3-snapshot alignment (fixes 1-hop obs_encoder mismatch):
#   - `obs_snap1 <- obs_encoder`: paired with `critic_target` and online `encoder`.
#   - `obs_snap2 <- obs_snap1`:   paired with `fixed_encoder`, online `actor`, `HostPolicy`, and checkpoints.
#   - `obs_snap3 <- obs_snap2`:   paired with `fixed_encoder_target` and `actor_target`.
#
# Note on sensor indexing (HalfCheetah-v4): raw obs has 17 dims with `rooty_vel` (pitch rate) at raw[10]
# and `bthigh_vel` at raw[11]. Use `--oracle-raw-sensor 10` to target `rooty_vel` identically across ALL
# obs modes and orthogonal rotations Q.
import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer
from cleanrl.td7.selves.selves_core import (
    OBS_MODES,
    Actor,
    Encoder,
    HierarchicalLAPBuffer,
    HostPolicy,
    MultiStepGraphRunner,
    ObsEncoder,
    OnlineDriftDetector,
    OnlineSPDWhitener,
    PerComponentTargetBounds,
    StationaryFeatureScaler,
    TwinCritic,
    judge,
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
    """comma-separated env steps at which to save intermediate checkpoints for physics_check.py"""
    compile: bool = True
    """compile loss functions with Inductor before capturing CUDA graphs"""

    # Representation isolation arguments
    obs_mode: str = "sincos_pitch"
    """observation lift: raw | sincos_pitch | perdim_fourier | rotinv_fourier | zca | zca_fourier | drift_fourier"""
    obs_rotation_seed: int = -1
    """if >= 0, apply a fixed Haar-random orthogonal matrix Q to raw obs before the agent sees it"""
    isotropic_init: bool = False
    """use isotropic Gaussian N(0, 1/fan_in) + zero bias on layer-0 of Encoder/Actor/Critic for O(d) init"""
    lin_dim: int = 64
    """linear-branch width for rotinv_fourier"""
    n_fourier: int = 64
    """number of learned Fourier frequencies (produces 2*n_fourier sin/cos dims) for rotinv_fourier / zca_fourier"""
    learnable_fourier: bool = True
    """whether W_f, b_f in rotinv_fourier / zca_fourier are updated by critic gradients"""
    fourier_lr: float = 5e-5
    """low learning rate for obs_encoder.fourier_proj to keep periodic phase updates smooth"""
    obs_grad_clip: float = 1.0
    """max L2 grad norm for obs_encoder parameters (0 disables)"""
    zca_delta_max: float = 0.05
    """trust-region log-eigenvalue clamp per flush for OnlineSPDWhitener in zca/zca_fourier/drift_fourier modes"""
    zca_tau_log: float = 0.10
    """log-Euclidean EMA rate for OnlineSPDWhitener in zca/zca_fourier/drift_fourier modes"""
    drift_lag_short: int = 50
    """short lag L1 for OnlineDriftDetector Hurst scaling SFA (S_long v = lam S_short v)"""
    drift_lag_long: int = 250
    """long lag L2 for OnlineDriftDetector Hurst scaling SFA (ballistic ratio = (L2/L1)^2 = 25)"""
    drift_t_skip: int = 100
    """initial startup transient steps skipped per episode before computing S_short / S_long"""
    drift_max_modes: int = 2
    """max number of secular drift modes extracted by OnlineDriftDetector (adds 2*drift_max_modes sin/cos dims)"""
    drift_ema_tau: float = 0.05
    """per-episode EMA rate for OnlineDriftDetector (S_short, S_long)"""
    drift_lam_lo: float = 12.0
    """lower log-scale gate threshold on min(lam, r_p) for OnlineDriftDetector (g=0 below)"""
    drift_lam_hi: float = 20.0
    """upper log-scale gate threshold on min(lam, r_p) for OnlineDriftDetector (g=1 above)"""
    stationary_scale: bool = True
    """freeze feature/reward scaling after learning_starts (fixes v2 non-stationary sense_scale)"""
    per_component_bounds: bool = True
    """track per-component target bounds instead of one shared scalar [min_target, max_target]"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 2000000
    """total timesteps of the experiments"""
    learning_starts: int = 25000
    """timesteps of uniform-random actions before training starts"""
    eval_freq: int = 10000
    """evaluate every N env steps"""
    eval_eps: int = 5
    """number of evaluation episodes (run as one batched rollout)"""
    buffer_size: int = 1000000
    """the replay memory buffer size"""
    lap_block_size: int = 1024
    """block size for the 2-level O(sqrt(N)) hierarchical LAP buffer"""
    graph_block_steps: int = 10
    """steps unrolled per multi-step CUDA graph replay (multiple of policy_freq)"""
    batch_size: int = 256
    """the batch size of sample from the replay memory"""
    gamma: float = 0.99
    """the discount factor gamma"""
    target_update_rate: int = 250
    """hard-update the target networks and fixed encoders every N training steps"""
    exploration_noise: float = 0.1
    """the scale of exploration noise (used only when sd_noise=False)"""
    sd_noise: bool = True
    """use SAC-style state-dependent Gaussian noise (learned log_std head)"""
    target_sigma: float = 0.1
    """target per-dim exploration std for the alpha autotuner"""
    alpha_lr: float = 1e-3
    """learning rate of the alpha (log_alpha) optimizer"""
    target_policy_noise: float = 0.2
    """the scale of target policy smoothing noise"""
    noise_clip: float = 0.5
    """noise clip parameter of Target Policy Smoothing Regularization"""
    policy_freq: int = 2
    """the frequency of training the policy (delayed)"""
    lap_alpha: float = 0.4
    """LAP prioritization exponent"""
    min_priority: float = 1.0
    """LAP minimum priority (and Huber loss threshold)"""
    play: bool = True
    """draw wants from D; False makes every want the real pay (TD7 control)"""
    become: bool = True
    """a backup may continue as the other drawn self when that is worth more to this one"""
    sensor: int = -1
    """practise only this sensor index in the mode's sensor vector (-1 practises all)"""
    oracle_raw_sensor: int = -1
    """if >= 0, practise raw_obs[oracle_raw_sensor] across ANY obs_mode / obs_rotation_seed (e.g. 10 = pitch rate)"""
    sweep_freq: int = 100000
    """evaluate named selves every N env steps"""
    zs_dim: int = 256
    """dimensionality of the SALE embeddings"""
    hidden_dim: int = 256
    """hidden layer width of all networks"""
    encoder_lr: float = 3e-4
    """learning rate of the SALE encoder"""
    critic_lr: float = 3e-4
    """learning rate of the critic (and non-Fourier obs_encoder params)"""
    actor_lr: float = 3e-4
    """learning rate of the actor"""


PITCH = 1  # Legacy constant ONLY for `sense()` / `sincos_pitch` compatibility with unmodified physics_check.py.


def sense(obs: np.ndarray) -> np.ndarray:
    """Legacy v2 pitch sin/cos lift (kept ONLY for `sincos_pitch` & unmodified physics_check.py)."""
    pitch = obs[..., PITCH : PITCH + 1]
    return np.concatenate([obs[..., :PITCH], np.sin(pitch), np.cos(pitch), obs[..., PITCH + 1 :]], axis=-1).astype(
        np.float32
    )


def _describe_hc_sensors(obs_dim: int, mode: str) -> list[str]:
    hc_raw = [
        "rootz", "rooty", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot",
        "rootx_vel", "rootz_vel", "rooty_vel", "bthigh_vel", "bshin_vel", "bfoot_vel",
        "fthigh_vel", "fshin_vel", "ffoot_vel",
    ]
    if obs_dim != 17:
        return [f"s{i}" for i in range(obs_dim + (1 if mode == "sincos_pitch" else 0))]
    if mode == "sincos_pitch":
        return ["rootz", "sin_rooty", "cos_rooty"] + hc_raw[2:]
    return hc_raw


def load_checkpoint_policy(saved: dict):
    """Reconstruct a deterministic CPU pay-self callable `raw_obs (B, obs_dim) -> action (B, act_dim)`.

    Loads `obs_snap2` (falling back to `fixed_obs_encoder` for older checkpoints), matching the
    exact observation representation `fixed_encoder` and `actor` were trained on across all 6
    obs modes (`raw`, `sincos_pitch`, `perdim_fourier`, `rotinv_fourier`, `zca`, `zca_fourier`)
    and optional `obs_rotation` matrices for `benchmarks/td7_selves/physics_check.py`.
    """
    obs_cfg = saved["obs_encoder_config"]
    obs_enc = ObsEncoder(**obs_cfg)
    obs_state = saved.get("obs_snap2") or saved.get("fixed_obs_encoder")
    if obs_state:
        obs_enc.load_state_dict(obs_state)
    enc = Encoder(saved["state_dim"], saved["action_dim"], saved["zs_dim"], saved["hidden_dim"])
    enc.load_state_dict(saved["fixed_encoder"])
    act = Actor(
        saved["state_dim"],
        saved["action_dim"],
        saved["want_dim"],
        saved["zs_dim"],
        saved["hidden_dim"],
        state_dependent=saved["sd_noise"],
    )
    act.load_state_dict(saved["actor"])
    host = HostPolicy(enc, act, obs_encoder=obs_enc)
    host.refresh()
    obs_rot = saved.get("obs_rotation")
    if isinstance(obs_rot, torch.Tensor):
        obs_rot = obs_rot.cpu().numpy().astype(np.float32)
    pay_want_base = np.zeros(saved["want_dim"], dtype=np.float32)
    pay_want_base[0] = 1.0

    def policy_fn(raw_obs: np.ndarray) -> np.ndarray:
        x = np.asarray(raw_obs, dtype=np.float32)
        if obs_rot is not None:
            x = x @ obs_rot.T
        if x.ndim == 1:
            return host.act_raw_1d(x, pay_want_base)[0]
        wants = np.broadcast_to(pay_want_base[None], (x.shape[0], saved["want_dim"]))
        return host.call_raw(x, wants)[0]

    return policy_fn


class FastSelvesAgent:
    """High-throughput 3-stream CUDA-graph TD7 Selves agent with 3-snapshot obs_encoder alignment."""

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
        if args.sensor >= 0 and args.oracle_raw_sensor >= 0:
            raise ValueError("Pass only one of --sensor or --oracle-raw-sensor, not both")

        self.args = args
        self.device = device
        self.writer = writer
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.obs_rotation = obs_rotation

        def _make_obs_enc() -> ObsEncoder:
            return ObsEncoder(
                obs_dim,
                mode=args.obs_mode,
                lin_dim=args.lin_dim,
                n_fourier=args.n_fourier,
                learnable_fourier=args.learnable_fourier,
                drift_max_modes=args.drift_max_modes,
                init_seed=args.seed + 777,
            ).to(device)

        # Live obs_encoder + 3 matched shift-register snapshots:
        #   obs_snap1 <- obs_encoder (critic_target & online encoder)
        #   obs_snap2 <- obs_snap1   (fixed_encoder, online actor, HostPolicy, checkpoints)
        #   obs_snap3 <- obs_snap2   (fixed_encoder_target & actor_target)
        self.obs_encoder = _make_obs_enc()
        self.obs_snap1 = _make_obs_enc()
        self.obs_snap2 = _make_obs_enc()
        self.obs_snap3 = _make_obs_enc()
        self.state_dim = self.obs_encoder.out_dim
        self.sensor_dim = obs_dim + 1 if args.obs_mode == "sincos_pitch" else obs_dim
        self.want_dim = 1 + self.sensor_dim

        self.drift_detector: Optional[OnlineDriftDetector] = (
            OnlineDriftDetector(
                obs_dim,
                lag_short=args.drift_lag_short,
                lag_long=args.drift_lag_long,
                t_skip=args.drift_t_skip,
                max_modes=args.drift_max_modes,
                ema_tau=args.drift_ema_tau,
                lam_lo=args.drift_lam_lo,
                lam_hi=args.drift_lam_hi,
            )
            if self.obs_encoder.uses_drift
            else None
        )

        self.obs_whitener: Optional[OnlineSPDWhitener] = (
            OnlineSPDWhitener(
                obs_dim,
                device=device,
                delta_max=args.zca_delta_max,
                tau_log=args.zca_tau_log,
                reg=1e-4,
                center=True,
            )
            if self.obs_encoder.uses_zca
            else None
        )

        # Validate & resolve oracle want direction.
        if not (-1 <= args.sensor < self.sensor_dim):
            raise ValueError(f"sensor={args.sensor} out of range [-1, {self.sensor_dim})")

        self.fixed_sensor_dir: Optional[torch.Tensor] = None
        self.fixed_sensor_dir_np: Optional[np.ndarray] = None
        self.oracle_scaler: Optional[StationaryFeatureScaler] = None
        self.effective_sensor_idx: int = int(args.sensor)

        if args.oracle_raw_sensor >= 0:
            raw_i = int(args.oracle_raw_sensor)
            if not (0 <= raw_i < obs_dim):
                raise ValueError(f"oracle_raw_sensor={raw_i} out of range [0, {obs_dim})")
            if args.obs_mode == "sincos_pitch":
                if raw_i == PITCH:
                    raise ValueError(
                        "oracle_raw_sensor=1 (pitch) is split into (sin, cos) in sincos_pitch; specify --sensor 1 or 2"
                    )
                self.effective_sensor_idx = raw_i + (1 if raw_i >= 2 else 0)
            elif obs_rotation is None:
                self.effective_sensor_idx = raw_i
            else:
                self.effective_sensor_idx = -1
                q_col = obs_rotation[:, raw_i].astype(np.float32)
                q_col = q_col / max(float(np.linalg.norm(q_col)), 1e-8)
                self.fixed_sensor_dir_np = q_col
                self.fixed_sensor_dir = torch.tensor(q_col, dtype=torch.float32, device=device)
                self.oracle_scaler = StationaryFeatureScaler(1, device=device, unit_scale=args.stationary_scale)

        iso = bool(args.isotropic_init)
        self.actor = Actor(
            self.state_dim, action_dim, self.want_dim, args.zs_dim, args.hidden_dim, args.sd_noise, isotropic_init=iso
        ).to(device)
        self.actor_target = Actor(
            self.state_dim, action_dim, self.want_dim, args.zs_dim, args.hidden_dim, args.sd_noise, isotropic_init=iso
        ).to(device)
        self.critic = TwinCritic(
            self.state_dim, action_dim, self.want_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso
        ).to(device)
        self.critic_target = TwinCritic(
            self.state_dim, action_dim, self.want_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso
        ).to(device)
        self.encoder = Encoder(self.state_dim, action_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso).to(device)
        self.fixed_encoder = Encoder(self.state_dim, action_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso).to(
            device
        )
        self.fixed_encoder_target = Encoder(
            self.state_dim, action_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso
        ).to(device)

        for target, source in (
            (self.actor_target, self.actor),
            (self.critic_target, self.critic),
            (self.fixed_encoder, self.encoder),
            (self.fixed_encoder_target, self.encoder),
            (self.obs_snap1, self.obs_encoder),
            (self.obs_snap2, self.obs_encoder),
            (self.obs_snap3, self.obs_encoder),
        ):
            target.load_state_dict(source.state_dict())
            target.requires_grad_(False)

        self.fixed_encoder.refresh_fast_cache_()
        self.fixed_encoder_target.refresh_fast_cache_()

        # 3 independent fused Adam optimizers; fourier_proj gets its own low-LR group + grad clip!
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
            self.log_alpha = torch.zeros((), device=device, requires_grad=True)
            aa_groups.append({"params": [self.log_alpha], "lr": args.alpha_lr})
            self._actor_grad_params.append(self.log_alpha)
        else:
            self.log_alpha = None
        self.aa_optimizer = torch.optim.Adam(aa_groups, fused=True)

        # Hard-update copy list in exact TD7 + 3-snapshot shift-register order (oldest first!).
        self._hard_updates = [
            (list(self.actor_target.parameters()), list(self.actor.parameters())),
            (list(self.critic_target.parameters()), list(self.critic.parameters())),
            (list(self.fixed_encoder_target.parameters()), list(self.fixed_encoder.parameters())),
            (list(self.fixed_encoder.parameters()), list(self.encoder.parameters())),
        ]
        target_modules = [
            self.actor_target,
            self.critic_target,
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

        row_dim = 2 * self.obs_dim + self.action_dim + 2
        self.buffer = HierarchicalLAPBuffer(
            args.buffer_size,
            row_dim,
            max_episode_steps,
            device=device,
            block_size=args.lap_block_size,
            min_priority=args.min_priority,
            lap_alpha=args.lap_alpha,
        )
        # Stationary psi scaling:
        #   - When stationary_scale=True: psi[:, 0] predicts raw reward r, psi[:, 1:] predicts
        #     warmup-standardized sensors (s' - mu_0) / std_0 (100% stationary Bellman fixed point!),
        #     and live_r_scale = std(reward) enters ONLY via effective want weights w_eff = [w_0, w_{1:} * live_r_scale]
        #     inside judge/targets/actor so pay vs aux stays 1:1 on current reward scale without shifting psi*!
        #   - When stationary_scale=False: legacy v2 moving sense_scale = std(r)/std(s) with live_r_scale = 1.0.
        self.scaler = StationaryFeatureScaler(self.sensor_dim, device=device, unit_scale=args.stationary_scale)
        self.live_r_scale = torch.ones((), dtype=torch.float32, device=device)
        if not args.per_component_bounds:
            bounds_shape = ()
        elif self.fixed_sensor_dir is not None:
            bounds_shape = (2,)
        else:
            bounds_shape = (self.want_dim,)
        self.bounds = PerComponentTargetBounds(bounds_shape, device=device)

        self.metric_names = [
            "encoder_loss",
            "critic_loss",
            "q_values",
            "actor_loss",
            "sigma_mean",
            "sigma_min",
            "sigma_max",
            "pay_became",
            "pay_gain",
        ]
        self.metrics = torch.zeros(len(self.metric_names), dtype=torch.float32, device=device)

        maybe_compile = (
            (lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
            if args.compile
            else (lambda fn: fn)
        )
        self._enc_loss = maybe_compile(self._enc_loss_fn)
        self._fixed_s_fn = maybe_compile(self._fixed_s_raw_fn)
        self._crit_target = maybe_compile(self._crit_target_fn)
        self._crit_online = maybe_compile(self._crit_online_fn)
        self._aa_loss = maybe_compile(self._aa_loss_fn)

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
            self.metrics,
        ]
        self.runner = MultiStepGraphRunner(
            self._make_step(update_actor=False),
            self._make_step(update_actor=True),
            self._hard_update_device,
            optimizers=[self.enc_optimizer, self.crit_optimizer, self.aa_optimizer],
            state_tensors=state_tensors,
            target_modules=target_modules,
            policy_freq=args.policy_freq,
            target_update_rate=args.target_update_rate,
            block_steps=args.graph_block_steps,
        )

        # HostPolicy mirrors obs_snap2 + fixed_encoder + actor (exact snapshot match!).
        self.policy = HostPolicy(self.fixed_encoder, self.actor, obs_encoder=self.obs_snap2)
        self.policy.refresh()

    @property
    def training_steps(self) -> int:
        return self.runner.training_steps

    # ---- replay -------------------------------------------------------------------------------
    def stage(self, obs: np.ndarray, action: np.ndarray, next_obs: np.ndarray, reward: float, done: float) -> None:
        self.buffer.stage(obs, action, next_obs, reward, done)

    def flush(self) -> None:
        uploaded = self.buffer.flush()
        if uploaded.shape[0] == 0:
            return
        s, a = self.obs_dim, self.action_dim
        if not self.scaler.frozen:
            next_raw = uploaded[:, s + a : 2 * s + a]
            rewards = uploaded[:, -2]
            next_sensors = self.obs_encoder(next_raw) if self.args.obs_mode == "sincos_pitch" else next_raw
            self.scaler.update(next_sensors, rewards)
            if self.oracle_scaler is not None:
                oracle_1d = (next_raw @ self.fixed_sensor_dir).unsqueeze(1)
                self.oracle_scaler.update(oracle_1d, rewards)
            if self.args.stationary_scale and self.scaler.count >= self.args.learning_starts:
                self.scaler.freeze()
                if self.oracle_scaler is not None:
                    self.oracle_scaler.freeze()

        if self.args.stationary_scale and self.buffer.size >= 2:
            r_std = self.buffer.storage[: self.buffer.size, -2].std().clamp(min=1e-3)
            self.live_r_scale.copy_(r_std)

        # OnlineDriftDetector + OnlineSPDWhitener maintenance for zca / zca_fourier / drift_fourier modes.
        if self.drift_detector is not None:
            self.drift_detector.update_episode(uploaded[:, :s])
            self.obs_encoder.sync_drift_from_(self.drift_detector)

        if self.obs_whitener is not None:
            if not self.obs_whitener.initialized:
                if self.buffer.size >= self.args.learning_starts:
                    obs_init = self.buffer.storage[: self.buffer.size, :s]
                    if self.drift_detector is not None:
                        obs_init = self.drift_detector.strip_drift(obs_init)
                    self.obs_whitener.init_from_samples(obs_init)
                    for mod in (self.obs_encoder, self.obs_snap1, self.obs_snap2, self.obs_snap3):
                        mod.sync_zca_from_(self.obs_whitener)
                        if self.drift_detector is not None:
                            mod.sync_drift_from_(self.drift_detector)
                    self.policy.refresh()
            else:
                obs_ep = uploaded[:, :s]
                if self.drift_detector is not None:
                    obs_ep = self.drift_detector.strip_drift(obs_ep)
                self.obs_whitener.update_from_samples(obs_ep, update_mu=False)
                self.obs_encoder.sync_zca_from_(self.obs_whitener)

    # ---- compiled step components -------------------------------------------------------------
    def _eff_want(self, w: torch.Tensor) -> torch.Tensor:
        """Apply `live_r_scale` to aux components inside judge/targets/actor while keeping `psi` stationary."""
        return torch.cat([w[:, :1], w[:, 1:] * self.live_r_scale], dim=1)

    def _draw_wants_3(self, n: int):
        m = 3 * n
        u = torch.rand(4, m, device=self.device)
        angle = (u[0] < 0.5).float() * u[1] * (math.pi / 2) if self.args.play else torch.zeros_like(u[0])
        sign = torch.where(u[3] < 0.5, -1.0, 1.0)
        cos_a = angle.cos()
        sin_a = angle.sin() * sign
        want = torch.zeros(m, self.want_dim, device=self.device)
        want[:, 0] = cos_a
        if self.fixed_sensor_dir is not None:
            want[:, 1:] = sin_a.unsqueeze(1) * self.fixed_sensor_dir.unsqueeze(0)
            w2 = torch.stack([cos_a, sin_a], dim=1)
            return want[:n], want[n : 2 * n], want[2 * n :], w2[:n], w2[2 * n :]
        if self.effective_sensor_idx >= 0:
            sensor = torch.full((m,), 1 + self.effective_sensor_idx, dtype=torch.long, device=self.device)
        else:
            sensor = 1 + (u[2] * self.sensor_dim).long().clamp(max=self.sensor_dim - 1)
        want = want.scatter(1, sensor.unsqueeze(1), sin_a.unsqueeze(1))
        return want[:n], want[n : 2 * n], want[2 * n :], None, None

    def _enc_loss_fn(self, raw_s: torch.Tensor, raw_s2: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        # Online encoder trains on obs_snap1 (which shifts -> obs_snap2 when encoder -> fixed_encoder!).
        with torch.no_grad():
            enc_s = self.obs_snap1(raw_s)
            enc_s2 = self.obs_snap1(raw_s2)
        zs_s, next_zs = self.encoder.zs_pair(enc_s, enc_s2)
        return F.mse_loss(self.encoder.zsa(zs_s, action), next_zs)

    def _fixed_s_raw_fn(self, fzs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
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
    ):
        args, n = self.args, raw_s2.shape[0]
        with torch.no_grad():
            p, o, q, p2, q2 = self._draw_wants_3(n)
            p_eff = self._eff_want(p)
            q_eff = self._eff_want(q)
            n_clip = (noise * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)

            if args.become:
                selves = torch.cat([p, o], dim=0)
                s2_act_rep = enc_s2_snap3.repeat(2, 1)
                s2_crit_rep = enc_s2_snap1.repeat(2, 1) if self.obs_encoder.has_state else s2_act_rep
                z2_rep = zs2.repeat(2, 1)
                next_mu = self.actor_target.mu_only(s2_act_rep, z2_rep, selves)
                next_action = (next_mu + n_clip.repeat(2, 1)).clamp(-1.0, 1.0)
                zsa2 = self.fixed_encoder_target.zsa(z2_rep, next_action)
                psi2_both = self.critic_target(s2_crit_rep, next_action, zsa2, z2_rep, selves)
                stay = judge(psi2_both[:n], p_eff).amin(dim=1)
                turn = judge(psi2_both[n:], p_eff).amin(dim=1)
                become = turn > stay
                psi2 = torch.where(become[:, None, None], psi2_both[n:], psi2_both[:n])
                pay = (p[:, 0] > 0.99999).float()
                count = pay.sum().clamp(min=1.0)
                became = (become * pay).sum() / count
                gain = ((turn - stay).clamp(min=0.0) * pay).sum() / count
            else:
                next_mu = self.actor_target.mu_only(enc_s2_snap3, zs2, p)
                next_action = (next_mu + n_clip).clamp(-1.0, 1.0)
                zsa2 = self.fixed_encoder_target.zsa(zs2, next_action)
                psi2 = self.critic_target(enc_s2_snap1, next_action, zsa2, zs2, p)
                became = torch.zeros((), device=self.device)
                gain = torch.zeros((), device=self.device)

            if self.fixed_sensor_dir is not None:
                p2_eff = self._eff_want(p2)
                q2_eff = self._eff_want(q2)
                oracle_1d = (raw_s2 @ self.fixed_sensor_dir).unsqueeze(1)
                felt_2d = self.oracle_scaler.make_felt(reward, oracle_1d)
                psi2_2d = torch.stack(
                    [psi2[..., 0], (psi2[..., 1:] * self.fixed_sensor_dir).sum(dim=-1)], dim=-1
                )
                if args.per_component_bounds:
                    psi2_c = self.bounds.clamp(psi2_2d)
                    q_next = torch.stack([judge(psi2_c, p2_eff).amin(dim=1), judge(psi2_c, q2_eff).amin(dim=1)], dim=1)
                    bound_sample = felt_2d + not_done * args.gamma * psi2_c.mean(dim=1)
                else:
                    q_next = torch.stack(
                        [judge(psi2_2d, p2_eff).amin(dim=1), judge(psi2_2d, q2_eff).amin(dim=1)], dim=1
                    ).clamp(self.bounds.min_target, self.bounds.max_target)
                    bound_sample = None
                felt_pq = torch.stack([(felt_2d * p2_eff).sum(dim=1), (felt_2d * q2_eff).sum(dim=1)], dim=1)
                q_target = felt_pq + not_done * args.gamma * q_next
                if bound_sample is None:
                    bound_sample = q_target
            else:
                next_sensors = enc_s2_snap1 if args.obs_mode == "sincos_pitch" else raw_s2
                felt = self.scaler.make_felt(reward, next_sensors)
                if args.per_component_bounds:
                    psi2_c = self.bounds.clamp(psi2)
                    q_next = torch.stack([judge(psi2_c, p_eff).amin(dim=1), judge(psi2_c, q_eff).amin(dim=1)], dim=1)
                    bound_sample = felt + not_done * args.gamma * psi2_c.mean(dim=1)
                else:
                    q_next = torch.stack(
                        [judge(psi2, p_eff).amin(dim=1), judge(psi2, q_eff).amin(dim=1)], dim=1
                    ).clamp(self.bounds.min_target, self.bounds.max_target)
                    bound_sample = None
                felt_pq = torch.stack([(felt * p_eff).sum(dim=1), (felt * q_eff).sum(dim=1)], dim=1)
                q_target = felt_pq + not_done * args.gamma * q_next
                if bound_sample is None:
                    bound_sample = q_target

            return p, q, q_target, bound_sample, became, gain

    def _crit_online_fn(
        self,
        raw_s: torch.Tensor,
        action: torch.Tensor,
        fixed_zsa: torch.Tensor,
        fixed_zs: torch.Tensor,
        p: torch.Tensor,
        q: torch.Tensor,
        q_target: torch.Tensor,
    ):
        enc_s_live = self.obs_encoder(raw_s)
        psi = self.critic(enc_s_live, action, fixed_zsa, fixed_zs, p)
        p_eff = self._eff_want(p)
        q_eff = self._eff_want(q)
        value = torch.stack([judge(psi, p_eff), judge(psi, q_eff)], dim=1)
        td = (value - q_target.unsqueeze(2)).abs()
        critic_loss = 0.5 * (lap_huber(td[:, 0], self.args.min_priority) + lap_huber(td[:, 1], self.args.min_priority))
        prio = td.detach().flatten(1).amax(dim=1).clamp(min=self.args.min_priority).pow(self.args.lap_alpha)
        return critic_loss, prio, value[:, 0].detach().mean(), enc_s_live.detach()

    def _aa_loss_fn(
        self,
        enc_s_snap2: torch.Tensor,
        enc_s_live: torch.Tensor,
        fixed_zs: torch.Tensor,
        p: torch.Tensor,
        eps: torch.Tensor,
    ):
        # Online actor ALWAYS receives obs_snap2 (matching fixed_encoder & HostPolicy!).
        mu, log_std = self.actor(enc_s_snap2, fixed_zs, p)
        action = mu + log_std.exp() * eps if self.args.sd_noise else mu
        psi = self.critic(enc_s_live, action, self.fixed_encoder.zsa(fixed_zs, action), fixed_zs, p)
        actor_loss = -judge(psi, self._eff_want(p)).mean()
        if self.args.sd_noise:
            alpha = self.log_alpha.detach().exp()
            actor_loss = actor_loss - alpha * log_std.sum(-1).mean()
            entropy = log_std.detach().sum(-1)
            alpha_loss = -(self.log_alpha.exp() * (self.target_entropy - entropy)).mean()
            total_loss = actor_loss + alpha_loss
            sigma = log_std.detach().exp()
            sigma_stats = torch.stack([sigma.mean(), sigma.amin(), sigma.amax()])
        else:
            total_loss = actor_loss
            sigma_stats = torch.zeros(3, device=self.device)
        return total_loss, actor_loss.detach(), sigma_stats

    def _hard_update_device(self) -> None:
        with torch.no_grad():
            for destination, source in self._hard_updates:
                torch._foreach_copy_(destination, source)
            self.fixed_encoder.refresh_fast_cache_()
            self.fixed_encoder_target.refresh_fast_cache_()
            self.buffer.refresh_max_priority()
            self.bounds.sync()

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
            noise = torch.randn(args.batch_size, a_dim, device=device)

            self._ev_fork.record(s0)
            self._s_enc.wait_event(self._ev_fork)
            self._s_fxs.wait_event(self._ev_fork)

            # Branch 1 (s_enc): SALE encoder on obs_snap1 (zero race with live obs_encoder!).
            with torch.cuda.stream(self._s_enc):
                self.enc_optimizer.zero_grad(set_to_none=False)
                enc_loss = self._enc_loss(raw_s, raw_s2, action)
                enc_loss.backward()
                self.enc_optimizer.step()
                with torch.no_grad():
                    self.metrics[0].copy_(enc_loss.detach())
                self._ev_enc_done.record(self._s_enc)

            # Branch 2 (s_fxs): fixed_encoder on obs_snap2 (matching actor & HostPolicy!).
            with torch.cuda.stream(self._s_fxs):
                with torch.no_grad():
                    enc_s_snap2 = self.obs_snap2(raw_s)
                    fixed_zs = self.fixed_encoder.zs_fast(enc_s_snap2)
                fixed_zsa = self._fixed_s_fn(fixed_zs, action)
                self._ev_fxs_done.record(self._s_fxs)

            # Main stream (s0): target evaluation — obs_snap3 for actor_target/fixed_encoder_target,
            # obs_snap1 for critic_target!
            with torch.no_grad():
                enc_s2_snap3 = self.obs_snap3(raw_s2)
                enc_s2_snap1 = self.obs_snap1(raw_s2) if has_state else enc_s2_snap3
                zs2 = self.fixed_encoder_target.zs_fast(enc_s2_snap3)
            p, q, q_target, bound_sample, became, gain = self._crit_target(
                raw_s2, enc_s2_snap1, enc_s2_snap3, zs2, reward, not_done, noise
            )

            s0.wait_event(self._ev_fxs_done)
            self.crit_optimizer.zero_grad(set_to_none=False)
            crit_loss, prio, q_mean, enc_s_live = self._crit_online(
                raw_s, action, fixed_zsa, fixed_zs, p, q, q_target
            )
            crit_loss.backward()
            if clip_obs:
                torch.nn.utils.clip_grad_norm_(self._obs_grad_params, args.obs_grad_clip)
            self.crit_optimizer.step()

            # Offload LAP update + target bounds + metrics onto s_fxs (overlaps with actor!).
            self._ev_crit_done.record(s0)
            self._s_fxs.wait_event(self._ev_crit_done)
            with torch.cuda.stream(self._s_fxs):
                with torch.no_grad():
                    if args.per_component_bounds:
                        self.bounds.update(bound_sample, reduce_dims=0)
                    else:
                        self.bounds.update(bound_sample, reduce_dims=(0, 1))
                    self.buffer.update_priorities(ind, prio)
                    self.metrics[1].copy_(crit_loss.detach())
                    self.metrics[2].copy_(q_mean)
                    self.metrics[7].copy_(became)
                    self.metrics[8].copy_(gain)
                self._ev_post_done.record(self._s_fxs)

            if update_actor:
                eps = torch.randn(args.batch_size, a_dim, device=device)
                enc_s_for_crit = self.obs_encoder(raw_s).detach() if self.obs_encoder.has_params else enc_s_live
                self.aa_optimizer.zero_grad(set_to_none=False)
                total_aa_loss, act_loss, sigma_stats = self._aa_loss(enc_s_snap2, enc_s_for_crit, fixed_zs, p, eps)
                total_aa_loss.backward(inputs=self._actor_grad_params)
                self.aa_optimizer.step()
                with torch.no_grad():
                    self.metrics[3].copy_(act_loss)
                    self.metrics[4:7].copy_(sigma_stats)

            s0.wait_event(self._ev_post_done)
            s0.wait_event(self._ev_enc_done)

        return step

    # ---- acting & burst training --------------------------------------------------------------
    def select_action(self, obs: np.ndarray, want: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mu, log_std = self.policy.act_raw_1d(obs, want)
        sigma = np.exp(log_std) if self.args.sd_noise else self.args.exploration_noise
        return np.clip(mu + sigma * rng.standard_normal(mu.shape, dtype=np.float32), -1.0, 1.0)

    def train_burst(self, steps: int) -> None:
        self.runner.run_burst(steps)
        self.policy.refresh()
        if self.writer is not None:
            t = self.training_steps
            vals = dict(zip(self.metric_names, self.metrics.tolist()))
            for name in ("encoder_loss", "critic_loss", "q_values", "actor_loss", "pay_became", "pay_gain"):
                self.writer.add_scalar(f"losses/{name}", vals[name], t)
            max_t = self.bounds.max_target.reshape(-1)
            min_t = self.bounds.min_target.reshape(-1)
            self.writer.add_scalar("charts/max_target", float(max_t.max().item()), t)
            self.writer.add_scalar("charts/min_target", float(min_t.min().item()), t)
            self.writer.add_scalar("charts/pay_max_target", float(max_t[0].item()), t)
            self.writer.add_scalar("charts/pay_min_target", float(min_t[0].item()), t)
            self.writer.add_scalar("charts/live_r_scale", float(self.live_r_scale.item()), t)
            if self.drift_detector is not None:
                self.writer.add_scalar("charts/drift_lam0", self.drift_detector.lam0, t)
                self.writer.add_scalar("charts/drift_g0", self.drift_detector.g0, t)
                if self.drift_detector.max_modes >= 2:
                    self.writer.add_scalar("charts/drift_lam1", float(self.drift_detector.lambdas[1]), t)
                    self.writer.add_scalar("charts/drift_g1", float(self.drift_detector.g[1].item()), t)
            if self.args.sd_noise:
                for name in ("sigma_mean", "sigma_min", "sigma_max"):
                    self.writer.add_scalar(f"charts/{name}", vals[name], t)
                self.writer.add_scalar("losses/alpha", float(self.log_alpha.detach().exp().item()), t)

    def checkpoint_dict(self, global_step: int) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "encoder": self.encoder.state_dict(),
            "fixed_encoder": self.fixed_encoder.state_dict(),
            "critic": self.critic.state_dict(),
            "obs_encoder": self.obs_encoder.state_dict(),
            "obs_snap1": self.obs_snap1.state_dict(),
            "obs_snap2": self.obs_snap2.state_dict(),
            "obs_snap3": self.obs_snap3.state_dict(),
            "fixed_obs_encoder": self.obs_snap2.state_dict(),  # backward-compat alias matching fixed_encoder+actor
            "obs_encoder_config": self.obs_encoder.config_dict(),
            "obs_mode": self.args.obs_mode,
            "obs_dim": self.obs_dim,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "sensor_dim": self.sensor_dim,
            "want_dim": self.want_dim,
            "zs_dim": self.args.zs_dim,
            "hidden_dim": self.args.hidden_dim,
            "sd_noise": self.args.sd_noise,
            "obs_rotation": self.obs_rotation,
            "sense_mean": self.scaler.mean.cpu(),
            "sense_scale": self.scaler.scale.cpu(),
            "live_r_scale": self.live_r_scale.cpu(),
            "min_target": self.bounds.min_target.cpu(),
            "max_target": self.bounds.max_target.cpu(),
            "global_step": int(global_step),
            "args": vars(self.args),
        }


def draw_want_host(
    rng: np.random.Generator,
    want_dim: int,
    play: bool,
    sensor_idx: int,
    fixed_sensor_dir: Optional[np.ndarray] = None,
) -> np.ndarray:
    want = np.zeros(want_dim, dtype=np.float32)
    angle = rng.random() * np.pi / 2 if play and rng.random() < 0.5 else 0.0
    want[0] = np.cos(angle)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    if fixed_sensor_dir is not None:
        want[1:] = np.sin(angle) * sign * fixed_sensor_dir
    else:
        idx = 1 + sensor_idx if sensor_idx >= 0 else int(rng.integers(1, want_dim))
        want[idx] = np.sin(angle) * sign
    return want


def named_wants(want_dim: int, only_idx: int, fixed_sensor_dir: Optional[np.ndarray] = None):
    wants, names = [np.eye(want_dim, dtype=np.float32)[0]], ["pay"]
    if fixed_sensor_dir is not None:
        for sign in (1, -1):
            for degrees in (15, 30, 45, 60, 75, 90):
                want = np.zeros(want_dim, dtype=np.float32)
                want[0] = np.cos(np.radians(degrees))
                want[1:] = sign * np.sin(np.radians(degrees)) * fixed_sensor_dir
                wants.append(want)
                names.append(f"{'+' if sign > 0 else '-'}oracle@{degrees}")
        return np.stack(wants), names
    for sensor in range(1, want_dim) if only_idx < 0 else (1 + only_idx,):
        for sign in (1, -1):
            for degrees in (45, 90) if only_idx < 0 else (15, 30, 45, 60, 75, 90):
                want = np.zeros(want_dim, dtype=np.float32)
                want[0], want[sensor] = np.cos(np.radians(degrees)), sign * np.sin(np.radians(degrees))
                wants.append(want)
                names.append(f"{'+' if sign > 0 else '-'}{sensor - 1}@{degrees}")
    return np.stack(wants), names


def evaluate(
    policy: HostPolicy,
    eval_envs: list,
    wants: np.ndarray,
    max_action: float,
    obs_rotation: Optional[np.ndarray] = None,
):
    raw = np.stack([env.reset()[0] for env in eval_envs]).astype(np.float32)
    start, pitch = raw[:, PITCH].copy(), raw[:, PITCH].copy()
    returns, speed = np.zeros(len(eval_envs)), np.zeros(len(eval_envs))
    active = np.ones(len(eval_envs), dtype=bool)
    while active.any():
        obs_in = raw @ obs_rotation.T if obs_rotation is not None else raw
        actions, _ = policy.call_raw(obs_in, wants)
        for i in np.flatnonzero(active):
            raw[i], reward, terminated, truncated, _ = eval_envs[i].step(actions[i] * max_action)
            returns[i] += reward
            pitch[i] = raw[i, PITCH]
            speed[i] = max(speed[i], float(np.abs(eval_envs[i].unwrapped.data.qvel[3:]).max()))
            active[i] = not (terminated or truncated)
    return returns, (pitch - start) / (2 * np.pi), speed


def _parse_checkpoint_steps(spec: str) -> set[int]:
    if not spec.strip():
        return set()
    return {int(tok.strip()) for tok in spec.split(",") if tok.strip()}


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

    obs_rotation = (
        make_orthogonal_matrix(obs_dim, args.obs_rotation_seed) if args.obs_rotation_seed >= 0 else None
    )
    agent = FastSelvesAgent(obs_dim, action_dim, env.spec.max_episode_steps, args, device, writer, obs_rotation)

    sensor_names = _describe_hc_sensors(obs_dim, args.obs_mode)
    if args.oracle_raw_sensor >= 0:
        target_desc = (
            f"oracle_raw_sensor={args.oracle_raw_sensor} ({_describe_hc_sensors(obs_dim, 'raw')[args.oracle_raw_sensor]})"
        )
    elif agent.effective_sensor_idx >= 0:
        sname = sensor_names[agent.effective_sensor_idx]
        target_desc = f"sensor={agent.effective_sensor_idx} ({sname})"
        if args.obs_mode != "sincos_pitch" and obs_dim == 17 and agent.effective_sensor_idx == 11:
            print(
                "WARNING: in 17-dim raw sensor space, sensor=11 is 'bthigh_vel', NOT 'rooty_vel' (index 10). "
                "Use --oracle-raw-sensor 10 (or --sensor 10) to match v2's pitch-rate oracle!",
                flush=True,
            )
    else:
        target_desc = "all sensors"
    print(
        f"[v4_repr_check] obs_mode={args.obs_mode} obs_dim={obs_dim} enc_dim={agent.state_dim} "
        f"sensor_dim={agent.sensor_dim} want_dim={agent.want_dim} rot_seed={args.obs_rotation_seed} "
        f"isotropic_init={args.isotropic_init} target={target_desc} fourier_lr={args.fourier_lr} "
        f"obs_grad_clip={args.obs_grad_clip}",
        flush=True,
    )

    wants, want_names = named_wants(agent.want_dim, agent.effective_sensor_idx, agent.fixed_sensor_dir_np)
    eval_envs = [gym.make(args.env_id) for _ in range(max(args.eval_eps, len(wants)))]
    for i, eval_env in enumerate(eval_envs):
        eval_env.reset(seed=args.seed + 100 + i)

    timer = PhaseTimer()
    ckpt_steps = sorted(_parse_checkpoint_steps(args.checkpoint_steps))
    saved_ckpts: set[int] = set()

    def maybe_transform_obs(raw_obs: np.ndarray) -> np.ndarray:
        x = np.asarray(raw_obs, dtype=np.float32)
        return x @ obs_rotation.T if obs_rotation is not None else x

    start_time = time.time()
    allow_train = False
    want = draw_want_host(rng, agent.want_dim, args.play, agent.effective_sensor_idx, agent.fixed_sensor_dir_np)
    pay_wants = np.repeat(wants[:1], args.eval_eps, axis=0)
    obs, _ = env.reset(seed=args.seed)
    obs = maybe_transform_obs(obs)
    ep_return, ep_length = 0.0, 0
    next_timing_log = 10000

    for global_step in range(args.total_timesteps + 1):
        if global_step % args.eval_freq == 0:
            with timer.span("eval", use_cuda=False):
                eval_return = evaluate(agent.policy, eval_envs[: args.eval_eps], pay_wants, max_action, obs_rotation)[
                    0
                ].mean()
            writer.add_scalar("charts/episodic_return", eval_return, global_step)
            print(f"global_step={global_step}, pay_self={eval_return:.1f}", flush=True)

        if args.play and global_step and global_step % args.sweep_freq == 0:
            with timer.span("eval", use_cuda=False):
                pays, turns, speeds = evaluate(agent.policy, eval_envs[: len(wants)], wants, max_action, obs_rotation)
            rotating = np.abs(turns) > 10
            best, most = int(pays[1:].argmax()) + 1, int(np.abs(turns).argmax())
            best_rotating = pays[rotating].max() if rotating.any() else 0.0
            for name, x in (
                ("best_other_pay", pays[best]),
                ("max_rotations", abs(turns[most])),
                ("count_rotating", rotating.sum()),
                ("best_rotating_pay", best_rotating),
            ):
                writer.add_scalar(f"selves/{name}", x, global_step)
            print(
                f"  selves: best other {want_names[best]} pay={pays[best]:.0f} | most rotating {want_names[most]} "
                f"turns={turns[most]:.1f} pay={pays[most]:.0f} | rotating {rotating.sum()} best pay {best_rotating:.0f}",
                flush=True,
            )
            with open(f"runs/{run_name}/selves.jsonl", "a") as f:
                f.write(
                    json.dumps(
                        {
                            "step": global_step,
                            "names": want_names,
                            "pay": pays.round(1).tolist(),
                            "turns": turns.round(2).tolist(),
                            "joint_speed": speeds.round(1).tolist(),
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
            if rng.random() < 1.0 - args.gamma:
                want = draw_want_host(
                    rng, agent.want_dim, args.play, agent.effective_sensor_idx, agent.fixed_sensor_dir_np
                )
            if allow_train:
                action = agent.select_action(obs, want, rng)
            else:
                action = (env.action_space.sample() / max_action).astype(np.float32)

        with timer.span("env", use_cuda=False):
            next_raw, reward, terminated, truncated, _ = env.step(action * max_action)
        next_obs = maybe_transform_obs(next_raw)
        agent.stage(obs, action, next_obs, float(reward), float(terminated and not truncated))
        obs = next_obs
        ep_return += float(reward)
        ep_length += 1

        if terminated or truncated:
            writer.add_scalar("life/mixed_return", ep_return, global_step)
            writer.add_scalar("charts/episodic_length", ep_length, global_step)
            writer.add_scalar("charts/SPS", int(global_step / max(time.time() - start_time, 1e-6)), global_step)
            with timer.span("update"):
                agent.flush()
                if allow_train:
                    agent.train_burst(ep_length)
            if global_step >= args.learning_starts:
                allow_train = True
            if global_step >= next_timing_log:
                next_timing_log += 10000
                for name, stats in timer.summary().items():
                    writer.add_scalar(f"time/{name}_s", stats["total_s"], global_step)
                timer.reset()
            obs, _ = env.reset()
            obs = maybe_transform_obs(obs)
            ep_return, ep_length = 0.0, 0

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save(agent.checkpoint_dict(args.total_timesteps), model_path)
        print(f"model saved to {model_path}", flush=True)

    env.close()
    for eval_env in eval_envs:
        eval_env.close()
    writer.close()
