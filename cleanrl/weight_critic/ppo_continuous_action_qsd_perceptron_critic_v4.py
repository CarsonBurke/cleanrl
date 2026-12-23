# QSD Per-Perceptron Activation-Predictive Critic v4: pure weight-sampled exploration
# (zero action noise) with Epistemic Optimism for per-perceptron sigma and Zero-Sync Rollouts.
#
# Key upgrades from v3 (9,286 @ 2.1M bp / 7,265 @ 2.1M zero-backprop local) -> v4:
# 1. Epistemic Optimism for Exploration std (fixes v3's 800k sigma floor collapse):
#    - Exploitation mean mu maximizes pessimistic J_mu = Q_bar - beta * sigma_ens (beta
#      calibrated by smoothed HindsightTrust so mu never chases OOD hallucinations).
#    - Exploration std sigma (134 per-perceptron scalars) maximizes optimistic
#      J_sigma = Q_bar + c_opt * sigma_ens (UCB in weight space, default c_opt=1.5):
#      widens sigma_i specifically on perceptrons where the K=8 critic heads disagree, and
#      smoothly sharpens sigma_i once all K=8 heads converge and agree (zero schedules/hacks).
# 2. Zero-GPU-Sync Rollout Engine (cuts rollout_s from 1.92s -> ~0.02s, ~3x higher SPS):
#    - For rho=0.0: exact CPU Local Reparameterization (mathematically identical distribution
#      to sampling all 5,702 weights every step; ~15 us/step, zero GPU syncs).
#    - For rho>0.0: pre-generates full rollout OU trajectories + termination reset pool on GPU
#      in one <1 ms batch, copies once D2H, then runs 16-env 64x64 batched NumPy matmuls on CPU
#      with zero per-step GPU syncs (immune to concurrent GPU workloads).
# 3. Improved local-mode layer balance: caps hidden layers L1/L2 at 0.25 KL share each so
#    output layer L3 retains >=50% share (matching analytical backprop's natural layer split),
#    and enables clean rho=0.0 testing for zero-backprop local mode (10x higher N_eff).
#
# Hypothesis: epistemic optimism (+c_opt * sigma_ens on sigma) prevents v3's 800k exploration
# collapse (keeping astd ~0.12-0.25 and prefit_ev > 0.80) and lifts pure weight-sampled
# HalfCheetah-v4 from ~9-11k into the 15k-17k QSD regime at ~3x higher wall-clock SPS.
import copy
import hashlib
import math
import os
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm

from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v3 import (
    NATIVE_TASKS,
    ActivationSALEEncoder,
    ActorLayoutV3,
    InvariantRecencyLAPBuffer,
    PackedEnsembleCritic,
    PerceptronAgentV3,
    QSDPerceptronCriticTrainerV3,
    SmoothedHindsightTrustV3,
    TrackingPooledObsNorm,
    compute_mc_returns_np,
    make_training_env,
    raw_transition_observations,
    save_checkpoint,
)

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = False
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    num_envs: int = 16
    num_steps: int = 512
    gamma: float = 0.99

    # Pure weight-space exploration (zero action noise)
    rho: float = 0.0
    """OU weight correlation in [0, 1); 0.0 uses exact CPU Local Reparam, >0 uses pre-gen GPU OU + CPU matmul"""
    actor_hidden_dim: int = 64
    init_w3_gain: float = 0.45
    init_sigma_hidden: float = 0.60
    init_sigma_out: float = 0.35
    sigma_mode: Literal["per_perceptron", "per_layer", "fixed"] = "per_perceptron"
    sigma_min_ratio: float = 0.10
    sigma_max_ratio: float = 2.5
    sigma_optimism: float = 1.5
    """epistemic optimism c_opt on sigma objective: J_sigma = Q_bar + c_opt * sigma_ens"""

    # Credit mode & QSD Activation-Predictive Critic
    credit_mode: Literal["backprop", "local"] = "backprop"
    ensemble_heads: int = 8
    prior_coef: float = 0.1
    hidden_dim: int = 256
    zs_dim: int = 256
    act_pred_coef: float = 0.25
    encoder_lr: float = 3e-4
    critic_lr: float = 3e-4
    critic_batch_size: int = 256
    num_rounds: int = 2
    critic_updates_per_rollout: int = 512
    critic_graph_block_size: int = 8
    target_update_samples: int = 65536
    trace_lambda: float = 0.90
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    history_span: int = 8
    history_decay: float = 0.70710678
    next_policy_samples: int = 2

    # Per-Perceptron Activation-Space K-FAC Optimizer & Smoothed HindsightTrust
    actor_warmup_rollouts: int = 2
    actor_grad_states: int = 4096
    actor_grad_pairs: int = 2
    actor_val_states: int = 4096
    actor_val_pairs: int = 2
    kfac_damp: float = 0.05
    local_layer_balance: bool = True
    local_hidden_kl_cap: float = 0.25
    """cap L1 and L2 KL share in local mode so L3 retains >=50% share"""
    delta_kl_mu: float = 0.08
    trust_adapt: bool = True
    trust_min_kl: float = 0.02
    trust_max_kl: float = 0.50
    trust_growth: float = 1.15
    trust_shrink: float = 0.85
    trust_ema: float = 0.75
    pess_beta_max: float = 2.0
    delta_kl_sigma: float = 0.02
    max_dls_step: float = 0.015
    ent_coef: float = 0.0
    actor_gain_se_mu: float = 1.0
    actor_gain_se_sigma: float = 1.0

    # Environment & runtime
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "default"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    checkpoint_interval: int = 2000000
    save_model: bool = True
    batch_size: int = 0
    num_iterations: int = 0


class ZeroSyncRolloutEngineV4:
    """Zero-per-step-GPU-sync weight-sampled rollout engine (~15 us/step on CPU, immune to GPU contention).

    - rho == 0.0: exact Local Reparameterization in NumPy float32 (exact marginal match to 5,702D N(mu, sigma^2)).
    - rho > 0.0: pre-generates OU weight trajectories on GPU in one <1 ms batch, copies once D2H to pinned host
      memory, and runs batched 16-env 64x64 NumPy matmuls per step (with a pre-gen reset pool for terminations).
    """

    def __init__(self, agent: PerceptronAgentV3, args: Args, device: torch.device):
        self.agent = agent
        self.layout = agent.layout
        self.args = args
        self.device = device
        self.num_envs = args.num_envs
        self.num_steps = args.num_steps
        self.rho = float(args.rho)
        self.innov_scale = math.sqrt(max(0.0, 1.0 - self.rho * self.rho))
        self.rng = np.random.default_rng(args.seed + 101)

        self.obs_mean_np = np.zeros(agent.state_dim, dtype=np.float32)
        self.obs_std_np = np.ones(agent.state_dim, dtype=np.float32)
        self.act_mid_np = agent.action_mid.detach().cpu().numpy()
        self.act_half_np = agent.action_half.detach().cpu().numpy()

        # Host copies of mu and per-perceptron sigma (refreshed once per rollout, ~23 KB)
        self.w1_np = np.empty((self.layout.hidden_dim, agent.state_dim), dtype=np.float32)
        self.b1_np = np.empty((self.layout.hidden_dim,), dtype=np.float32)
        self.w2_np = np.empty((self.layout.hidden_dim, self.layout.hidden_dim), dtype=np.float32)
        self.b2_np = np.empty((self.layout.hidden_dim,), dtype=np.float32)
        self.w3_np = np.empty((agent.action_dim, self.layout.hidden_dim), dtype=np.float32)
        self.b3_np = np.empty((agent.action_dim,), dtype=np.float32)
        self.sig1_np = np.empty((1, self.layout.hidden_dim), dtype=np.float32)
        self.sig2_np = np.empty((1, self.layout.hidden_dim), dtype=np.float32)
        self.sig3_np = np.empty((1, agent.action_dim), dtype=np.float32)
        self.inv_d1 = 1.0 / float(agent.state_dim + 1)
        self.inv_d2 = 1.0 / float(self.layout.hidden_dim + 1)
        self.inv_d3 = 1.0 / float(self.layout.hidden_dim + 1)

        # Pinned host staging for rollout u_exec (134d) & a_unit (6d) -> uploaded once at end of rollout (<5 MB)
        self._u_host = torch.empty(
            self.num_steps, self.num_envs, self.layout.act_total_dim, dtype=torch.float32, pin_memory=True
        )
        self._a_host = torch.empty(
            self.num_steps, self.num_envs, agent.action_dim, dtype=torch.float32, pin_memory=True
        )
        self._u_np = self._u_host.numpy()
        self._a_np = self._a_host.numpy()
        self.rollout_u_exec = torch.empty(
            self.num_steps, self.num_envs, self.layout.act_total_dim, dtype=torch.float32, device=device
        )
        self.rollout_a_unit = torch.empty(
            self.num_steps, self.num_envs, agent.action_dim, dtype=torch.float32, device=device
        )

        # OU-only pre-generated GPU->pinned-CPU buffers (allocated ONLY when rho > 0)
        self.z_env_gpu = None
        self._theta_gpu = None
        self._theta_host = None
        self._theta_np = None
        self._reset_pool_np = None
        self._reset_ptr = 0
        self._active_z_np = None
        self._env_dirty = np.zeros(self.num_envs, dtype=bool)
        if self.rho > 0.0:
            pdim = self.layout.param_dim
            self.z_env_gpu = torch.randn(self.num_envs, pdim, dtype=torch.float32, device=device)
            self._theta_gpu = torch.empty(self.num_steps, self.num_envs, pdim, dtype=torch.float32, device=device)
            self._theta_host = torch.empty(self.num_steps, self.num_envs, pdim, dtype=torch.float32, pin_memory=True)
            self._theta_np = self._theta_host.numpy()
            self._reset_pool_host = torch.empty(256, pdim, dtype=torch.float32, pin_memory=True)
            self._reset_pool_np = self._reset_pool_host.numpy()
            self._mu_np = np.empty(pdim, dtype=np.float32)
            self._sig_full_np = np.empty(pdim, dtype=np.float32)
        self.refresh_policy_host()

    @torch.no_grad()
    def set_obs_frame(self, mean: np.ndarray, std: np.ndarray):
        self.obs_mean_np[...] = mean
        self.obs_std_np[...] = std

    @torch.no_grad()
    def refresh_policy_host(self):
        w1, b1, w2, b2, w3, b3 = self.layout.split_mu(self.agent.mu)
        self.w1_np[...] = w1.detach().cpu().numpy()
        self.b1_np[...] = b1.detach().cpu().numpy()
        self.w2_np[...] = w2.detach().cpu().numpy()
        self.b2_np[...] = b2.detach().cpu().numpy()
        self.w3_np[...] = w3.detach().cpu().numpy()
        self.b3_np[...] = b3.detach().cpu().numpy()
        sn = self.agent.sigma_node.detach().cpu().numpy()
        self.sig1_np[0] = sn[self.layout.u1_sl]
        self.sig2_np[0] = sn[self.layout.u2_sl]
        self.sig3_np[0] = sn[self.layout.u3_sl]
        if self.rho > 0.0:
            self._mu_np[...] = self.agent.mu.detach().cpu().numpy()
            self._sig_full_np[...] = self.agent.sigma_full.detach().cpu().numpy()

    @torch.no_grad()
    def begin_rollout(self):
        self.refresh_policy_host()
        if self.rho > 0.0:
            # Generate entire (T, N, P) OU trajectory on GPU in ~0.5 ms and copy once D2H (~4 ms)
            mu = self.agent.mu.unsqueeze(0)
            sig = self.agent.sigma_full.unsqueeze(0)
            z = self.z_env_gpu
            eps_all = torch.randn(self.num_steps, self.num_envs, self.layout.param_dim, dtype=torch.float32, device=self.device)
            for t in range(self.num_steps):
                z.mul_(self.rho).add_(eps_all[t], alpha=self.innov_scale)
                self._theta_gpu[t].copy_(mu + sig * z)
            self._theta_host.copy_(self._theta_gpu, non_blocking=False)
            self._reset_pool_host.copy_(
                torch.randn(256, self.layout.param_dim, dtype=torch.float32, device=self.device), non_blocking=False
            )
            self._reset_ptr = 0
            self._env_dirty.fill(False)
            self._active_z_np = None

    def _draw_reset_z(self) -> np.ndarray:
        if self._reset_ptr < 256:
            z = self._reset_pool_np[self._reset_ptr].copy()
            self._reset_ptr += 1
            return z
        return self.rng.standard_normal(self.layout.param_dim, dtype=np.float32)

    def step_act(self, step: int, raw_obs_np: np.ndarray, prev_term_np: np.ndarray) -> np.ndarray:
        x = np.clip((raw_obs_np - self.obs_mean_np) / self.obs_std_np, -10.0, 10.0).astype(np.float32, copy=False)
        if self.rho == 0.0:
            # Exact Local Reparameterization in NumPy float32 (~15 us, ZERO GPU sync!)
            e = self.rng.standard_normal((self.num_envs, self.layout.act_total_dim), dtype=np.float32)
            r1 = np.sqrt((np.sum(x * x, axis=-1, keepdims=True) + 1.0) * self.inv_d1)
            u1 = x @ self.w1_np.T + self.b1_np + (self.sig1_np * r1) * e[:, self.layout.u1_sl]
            h1 = np.tanh(u1)

            r2 = np.sqrt((np.sum(h1 * h1, axis=-1, keepdims=True) + 1.0) * self.inv_d2)
            u2 = h1 @ self.w2_np.T + self.b2_np + (self.sig2_np * r2) * e[:, self.layout.u2_sl]
            h2 = np.tanh(u2)

            r3 = np.sqrt((np.sum(h2 * h2, axis=-1, keepdims=True) + 1.0) * self.inv_d3)
            u3 = h2 @ self.w3_np.T + self.b3_np + (self.sig3_np * r3) * e[:, self.layout.u3_sl]
            a_unit = np.tanh(u3)
        else:
            theta = self._theta_np[step]
            # Handle any terminating env exactly using pre-generated reset pool (0 cost on HalfCheetah)
            term_idx = np.flatnonzero(prev_term_np > 0.5)
            if term_idx.size > 0 or np.any(self._env_dirty):
                if self._active_z_np is None:
                    self._active_z_np = np.zeros((self.num_envs, self.layout.param_dim), dtype=np.float32)
                theta = theta.copy()
                for idx in np.flatnonzero(self._env_dirty):
                    if prev_term_np[idx] <= 0.5:
                        self._active_z_np[idx] = (
                            self.rho * self._active_z_np[idx]
                            + self.innov_scale * self._draw_reset_z()
                        )
                        theta[idx] = self._mu_np + self._sig_full_np * self._active_z_np[idx]
                for idx in term_idx:
                    self._active_z_np[idx] = self._draw_reset_z()
                    self._env_dirty[idx] = True
                    theta[idx] = self._mu_np + self._sig_full_np * self._active_z_np[idx]

            hdim = self.layout.hidden_dim
            w1 = theta[:, self.layout.w1_sl].reshape(self.num_envs, hdim, self.agent.state_dim)
            b1 = theta[:, self.layout.b1_sl]
            w2 = theta[:, self.layout.w2_sl].reshape(self.num_envs, hdim, hdim)
            b2 = theta[:, self.layout.b2_sl]
            w3 = theta[:, self.layout.w3_sl].reshape(self.num_envs, self.agent.action_dim, hdim)
            b3 = theta[:, self.layout.b3_sl]

            u1 = (w1 @ x[..., None])[..., 0] + b1
            h1 = np.tanh(u1)
            u2 = (w2 @ h1[..., None])[..., 0] + b2
            h2 = np.tanh(u2)
            u3 = (w3 @ h2[..., None])[..., 0] + b3
            a_unit = np.tanh(u3)

        self._u_np[step, :, self.layout.u1_sl] = u1
        self._u_np[step, :, self.layout.u2_sl] = u2
        self._u_np[step, :, self.layout.u3_sl] = u3
        self._a_np[step] = a_unit
        a_env = self.act_mid_np + self.act_half_np * a_unit
        if not np.isfinite(a_env).all():
            raise FloatingPointError("weight-sampled actor produced nonfinite actions")
        return a_env.reshape((self.num_envs,) + self.agent.action_shape)

    @torch.no_grad()
    def upload_rollout(self):
        """One fast pinned H2D upload (~4.5 MB total) at rollout end."""
        if self.rho > 0.0 and np.any(self._env_dirty):
            dirty = np.flatnonzero(self._env_dirty)
            self.z_env_gpu[dirty].copy_(torch.as_tensor(self._active_z_np[dirty], device=self.device))
        self.rollout_u_exec.copy_(self._u_host, non_blocking=False)
        self.rollout_a_unit.copy_(self._a_host, non_blocking=False)

    def act_warmup(self, norm_obs_np: np.ndarray) -> np.ndarray:
        x = np.asarray(norm_obs_np, dtype=np.float32)
        e = self.rng.standard_normal((self.num_envs, self.layout.act_total_dim), dtype=np.float32)
        r1 = np.sqrt((np.sum(x * x, axis=-1, keepdims=True) + 1.0) * self.inv_d1)
        h1 = np.tanh(x @ self.w1_np.T + self.b1_np + (self.sig1_np * r1) * e[:, self.layout.u1_sl])
        r2 = np.sqrt((np.sum(h1 * h1, axis=-1, keepdims=True) + 1.0) * self.inv_d2)
        h2 = np.tanh(h1 @ self.w2_np.T + self.b2_np + (self.sig2_np * r2) * e[:, self.layout.u2_sl])
        r3 = np.sqrt((np.sum(h2 * h2, axis=-1, keepdims=True) + 1.0) * self.inv_d3)
        a_unit = np.tanh(h2 @ self.w3_np.T + self.b3_np + (self.sig3_np * r3) * e[:, self.layout.u3_sl])
        return (self.act_mid_np + self.act_half_np * a_unit).reshape((self.num_envs,) + self.agent.action_shape)


class PerceptronKFACActorTrainerV4:
    """Activation K-FAC with Epistemic Optimism (+c_opt * sigma_ens) on per-perceptron sigma."""

    def __init__(self, agent: PerceptronAgentV3, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.layout = agent.layout

    @torch.no_grad()
    def sample_actor_states(self, buffer: InvariantRecencyLAPBuffer, count: int, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        idx = torch.randint(0, buffer.size, (count,), device=self.device)
        raw = buffer.raw_obs.index_select(0, idx)
        x = ((raw - obs_mean) / obs_std).clamp(-10.0, 10.0)
        return raw, x

    def _eval_heads_for_policy(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma_node: torch.Tensor,
        eps_pairs: torch.Tensor,
    ) -> torch.Tensor:
        p_pairs, n, _ = eps_pairs.shape
        agent = self.agent
        q_acc = torch.zeros(agent.critic.heads, n, dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            for sign in (1.0, -1.0):
                e_cur = sign * e_base
                if self.args.credit_mode == "backprop":
                    a_unit, _, _, _ = self.layout.forward_local_reparam(x, mu, sigma_node, e_cur)
                    q_draw = agent.q_values(x, a_unit, target=False)
                else:
                    _, (u1, u2, u3), _, _ = self.layout.forward_local_reparam(x, mu, sigma_node, e_cur)
                    u_cand = torch.cat((u1, u2, u3), dim=-1)
                    e_eff = self.layout.reconstruct_e_node(x, u_cand, agent.mu, agent.sigma_node)
                    q_draw = agent.q_values(x, e_eff, target=False)
                q_acc.add_(q_draw)
        return q_acc / float(2 * p_pairs)

    def _mu_objective(self, q_heads: torch.Tensor, beta: float, gate: float) -> torch.Tensor:
        q_bar = q_heads.mean(dim=0)
        if beta > 0.0 and gate > 0.0:
            return q_bar - (beta * gate) * q_heads.std(dim=0, unbiased=True)
        return q_bar

    def _sigma_objective(self, q_heads: torch.Tensor) -> torch.Tensor:
        """Optimism in the face of epistemic uncertainty: Q_bar + c_opt * sigma_ens."""
        q_bar = q_heads.mean(dim=0)
        if self.args.sigma_optimism != 0.0:
            return q_bar + self.args.sigma_optimism * q_heads.std(dim=0, unbiased=True)
        return q_bar

    def update(
        self,
        buffer: InvariantRecencyLAPBuffer,
        critic_trainer: QSDPerceptronCriticTrainerV3,
        hindsight: SmoothedHindsightTrustV3,
        *,
        run_hindsight: bool,
        record_hindsight: bool,
    ) -> dict[str, torch.Tensor]:
        args = self.args
        agent = self.agent
        layout = self.layout
        obs_mean, obs_std = critic_trainer.obs_mean, critic_trainer.obs_std

        if run_hindsight:
            hindsight.update(self._eval_heads_for_policy, obs_mean, obs_std)
        beta_pess, pess_gate = hindsight.pessimism()
        critic_trainer.set_pessimism(beta_pess, pess_gate)
        delta_kl_mu = hindsight.delta_kl

        _, x = self.sample_actor_states(buffer, args.actor_grad_states, obs_mean, obs_std)
        n = x.shape[0]
        p_pairs = args.actor_grad_pairs
        mu_old = agent.mu.clone()
        sigma_node_old = agent.sigma_node.clone()
        log_sigma_old = agent.log_sigma_param.clone()

        frozen_params = list(agent.critic.parameters()) + list(agent.fixed_encoder.parameters())
        prev_req = [p.requires_grad for p in frozen_params]
        for p in frozen_params:
            p.requires_grad_(False)

        G_acc = [
            torch.zeros(layout.hidden_dim, layout.state_dim + 1, dtype=torch.float32, device=self.device),
            torch.zeros(layout.hidden_dim, layout.hidden_dim + 1, dtype=torch.float32, device=self.device),
            torch.zeros(layout.action_dim, layout.hidden_dim + 1, dtype=torch.float32, device=self.device),
        ]
        A_acc = [
            torch.zeros(layout.state_dim + 1, layout.state_dim + 1, dtype=torch.float32, device=self.device),
            torch.zeros(layout.hidden_dim + 1, layout.hidden_dim + 1, dtype=torch.float32, device=self.device),
            torch.zeros(layout.hidden_dim + 1, layout.hidden_dim + 1, dtype=torch.float32, device=self.device),
        ]
        g_ls_acc = torch.zeros_like(log_sigma_old)
        local_bp_cos = [torch.ones((), dtype=torch.float32, device=self.device) for _ in range(3)]
        total_draws = 2 * p_pairs
        ones_col = torch.ones(n, 1, dtype=torch.float32, device=self.device)

        try:
            for p_idx in range(p_pairs):
                eps = torch.randn(n, layout.act_total_dim, dtype=torch.float32, device=self.device)
                for sign in (1.0, -1.0):
                    e_cur = sign * eps
                    ls_var = log_sigma_old.detach().clone().requires_grad_(True)
                    sig_node_var = agent.expand_log_sigma_to_node(ls_var)

                    if args.credit_mode == "backprop":
                        w1, b1, w2, b2, w3, b3 = layout.split_mu(mu_old)
                        e1, e2, e3 = e_cur[:, layout.u1_sl], e_cur[:, layout.u2_sl], e_cur[:, layout.u3_sl]
                        s1_n = sig_node_var[layout.u1_sl].unsqueeze(0)
                        s2_n = sig_node_var[layout.u2_sl].unsqueeze(0)
                        s3_n = sig_node_var[layout.u3_sl].unsqueeze(0)

                        r1 = layout.r_scale(x, 0)
                        u1 = (F.linear(x, w1, b1) + (s1_n * r1) * e1).requires_grad_(True)
                        h1 = torch.tanh(u1)
                        r2 = layout.r_scale(h1, 1)
                        u2 = (F.linear(h1, w2, b2) + (s2_n * r2) * e2).requires_grad_(True)
                        h2 = torch.tanh(u2)
                        r3 = layout.r_scale(h2, 2)
                        u3 = (F.linear(h2, w3, b3) + (s3_n * r3) * e3).requires_grad_(True)
                        a_unit = torch.tanh(u3)

                        q_heads = agent.q_values(x, a_unit, target=False)
                        j_mu = self._mu_objective(q_heads, beta_pess, pess_gate)
                        deltas = torch.autograd.grad(j_mu.sum(), (u1, u2, u3), retain_graph=(args.sigma_mode != "fixed"))
                        if args.sigma_mode != "fixed":
                            j_sig = self._sigma_objective(q_heads)
                            g_ls_draw = torch.autograd.grad(j_sig.sum(), ls_var)[0]
                            g_ls_acc.add_(g_ls_draw / float(n))
                        hs = (x, h1.detach(), h2.detach())
                        rs = (r1.detach(), r2.detach(), r3.detach())
                    else:
                        with torch.no_grad():
                            _, _, (h0_d, h1_d, h2_d), (r1_d, r2_d, r3_d) = layout.forward_local_reparam(
                                x, mu_old, sigma_node_old, e_cur
                            )
                        e_var = e_cur.detach().clone().requires_grad_(True)
                        q_heads = agent.q_values(x, e_var, target=False)
                        j_mu = self._mu_objective(q_heads, beta_pess, pess_gate)
                        g_e = torch.autograd.grad(j_mu.sum(), e_var, retain_graph=(args.sigma_mode != "fixed"))[0]
                        d1 = g_e[:, layout.u1_sl] / (sigma_node_old[layout.u1_sl].unsqueeze(0) * r1_d)
                        d2 = g_e[:, layout.u2_sl] / (sigma_node_old[layout.u2_sl].unsqueeze(0) * r2_d)
                        d3 = g_e[:, layout.u3_sl] / (sigma_node_old[layout.u3_sl].unsqueeze(0) * r3_d)
                        deltas = (d1, d2, d3)
                        if p_idx == 0 and sign > 0:
                            with torch.no_grad():
                                _, _, w2_m, _, w3_m, _ = layout.split_mu(mu_old)
                                d2_bp = (1.0 - h2_d.square()) * (d3 @ w3_m)
                                d1_bp = (1.0 - h1_d.square()) * (d2_bp @ w2_m)
                                local_bp_cos[1] = F.cosine_similarity(d2.flatten()[None], d2_bp.flatten()[None], eps=1e-12).squeeze(0)
                                local_bp_cos[0] = F.cosine_similarity(d1.flatten()[None], d1_bp.flatten()[None], eps=1e-12).squeeze(0)
                        if args.sigma_mode != "fixed":
                            j_sig = self._sigma_objective(q_heads)
                            g_e_sig = torch.autograd.grad(j_sig.sum(), e_var)[0]
                            g_node = (g_e_sig * e_cur).mean(dim=0)
                            if args.sigma_mode == "per_perceptron":
                                g_ls_acc.add_(g_node)
                            else:
                                g_ls_acc.add_(torch.stack([g_node[sl].sum() for sl in layout.u_slices]))
                        hs = (h0_d, h1_d, h2_d)
                        rs = (r1_d, r2_d, r3_d)

                    with torch.no_grad():
                        for li in range(3):
                            h_aug = torch.cat((hs[li], ones_col), dim=-1)
                            G_acc[li].add_(deltas[li].T @ h_aug, alpha=1.0 / float(n * total_draws))
                            h_norm = h_aug / rs[li]
                            A_acc[li].add_(h_norm.T @ h_norm, alpha=1.0 / float(n * total_draws))
        finally:
            for p, r in zip(frozen_params, prev_req):
                p.requires_grad_(r)

        g_ls = g_ls_acc / float(total_draws)

        D_layers = []
        layer_kls = []
        with torch.no_grad():
            for li, sl_u in enumerate(layout.u_slices):
                d_aug = A_acc[li].shape[0]
                A_reg = A_acc[li] + args.kfac_damp * torch.eye(d_aug, dtype=torch.float32, device=self.device)
                L = torch.linalg.cholesky(A_reg)
                sig_l = sigma_node_old[sl_u]
                inv_G = torch.cholesky_solve(G_acc[li].T, L).T
                D_l = sig_l.square().unsqueeze(1) * inv_G
                kl_l = 0.5 * ((D_l / sig_l.square().unsqueeze(1)) * (D_l @ A_reg)).sum().clamp_min(0.0)
                D_layers.append(D_l)
                layer_kls.append(kl_l)

            if args.credit_mode == "local" and args.local_layer_balance:
                kl_raw = sum(layer_kls).clamp_min(1e-24)
                cap = args.local_hidden_kl_cap
                for li in (0, 1):
                    share = layer_kls[li] / kl_raw
                    if float(share) > cap:
                        scale = math.sqrt(cap / float(share))
                        D_layers[li].mul_(scale)
                        layer_kls[li] = layer_kls[li] * (scale * scale)

            total_quad_kl = sum(layer_kls).clamp_min(1e-24)
            kl_shares = [kl / total_quad_kl for kl in layer_kls]

            step_parts = []
            for D_l in D_layers:
                step_parts.append(D_l[:, :-1].reshape(-1))
                step_parts.append(D_l[:, -1].reshape(-1))
            d_flat = torch.cat(step_parts, dim=0)
            eta_full = math.sqrt(delta_kl_mu / float(total_quad_kl)) if float(total_quad_kl) > 1e-18 else 0.0
            step_mu_full = eta_full * d_flat

            # Exact 3-layer forward CRN line search for mu
            raw_val, x_val = self.sample_actor_states(buffer, args.actor_val_states, obs_mean, obs_std)
            eps_val = torch.randn(args.actor_val_pairs, x_val.shape[0], layout.act_total_dim, dtype=torch.float32, device=self.device)
            q_base_heads = self._eval_heads_for_policy(x_val, mu_old, sigma_node_old, eps_val)
            j_base = self._mu_objective(q_base_heads, beta_pess, pess_gate)
            qbar_base = q_base_heads.mean(dim=0)

            best_alpha_mu = 0.0
            best_score_mu = -float("inf")
            best_gain_j = 0.0
            best_gain_qbar = 0.0
            if eta_full > 0.0:
                for alpha in (1.0, 0.5, 0.25, 0.125):
                    mu_cand = mu_old + alpha * step_mu_full
                    q_cand_heads = self._eval_heads_for_policy(x_val, mu_cand, sigma_node_old, eps_val)
                    j_cand = self._mu_objective(q_cand_heads, beta_pess, pess_gate)
                    qbar_cand = q_cand_heads.mean(dim=0)
                    diff_j = j_cand - j_base
                    diff_qbar = qbar_cand - qbar_base
                    mean_j = float(diff_j.mean())
                    se_j = float(diff_j.std(unbiased=True)) / math.sqrt(float(diff_j.numel()))
                    mean_qbar = float(diff_qbar.mean())
                    if (mean_j > args.actor_gain_se_mu * se_j) and (mean_qbar > 0.0) and (mean_j > best_score_mu):
                        best_score_mu = mean_j
                        best_alpha_mu = alpha
                        best_gain_j = mean_j
                        best_gain_qbar = mean_qbar

            mu_new = mu_old + best_alpha_mu * step_mu_full
            kl_mu_used = (best_alpha_mu * best_alpha_mu) * delta_kl_mu

            if record_hindsight and best_alpha_mu > 0.0:
                mu_half = 0.5 * (mu_old + mu_new)
                hindsight.record(raw_val, mu_old, mu_half, mu_new, sigma_node_old, best_gain_qbar, eps_val)

            # Optimistic J_sigma = Q_bar + c_opt * sigma_ens update for 134 per-perceptron log_sigma
            best_alpha_sigma = 0.0
            best_gain_sigma = 0.0
            log_sigma_new = log_sigma_old.clone()
            if args.sigma_mode != "fixed" and args.delta_kl_sigma > 0.0:
                if args.sigma_mode == "per_perceptron":
                    d_ls = 0.5 * (g_ls + args.ent_coef)
                    f_norm = float(d_ls.square().sum().sqrt())
                else:
                    d_ls = (g_ls + args.ent_coef * layout.layer_node_counts) / (2.0 * layout.layer_node_counts)
                    f_norm = float((layout.layer_node_counts * d_ls.square()).sum().sqrt())

                if f_norm > 1e-12:
                    step_ls_full = (math.sqrt(args.delta_kl_sigma) / f_norm) * d_ls
                    step_ls_full = step_ls_full.clamp(-args.max_dls_step, args.max_dls_step)
                    q_base_s_heads = self._eval_heads_for_policy(x_val, mu_new, sigma_node_old, eps_val)
                    jsig_base = self._sigma_objective(q_base_s_heads)
                    best_score_s = -float("inf")
                    for alpha in (1.0, 0.5, 0.25):
                        ls_cand = (log_sigma_old + alpha * step_ls_full).clamp(agent.log_sigma_min, agent.log_sigma_max)
                        sig_cand = agent.expand_log_sigma_to_node(ls_cand)
                        q_cand_s_heads = self._eval_heads_for_policy(x_val, mu_new, sig_cand, eps_val)
                        jsig_cand = self._sigma_objective(q_cand_s_heads)
                        diff_s = jsig_cand - jsig_base
                        ent_gain = args.ent_coef * float((sig_cand.log() - sigma_node_old.log()).sum())
                        mean_s = float(diff_s.mean()) + ent_gain
                        se_s = float(diff_s.std(unbiased=True)) / math.sqrt(float(diff_s.numel()))
                        if mean_s > args.actor_gain_se_sigma * se_s and mean_s > best_score_s:
                            best_score_s = mean_s
                            best_alpha_sigma = alpha
                            best_gain_sigma = mean_s
                            log_sigma_new = ls_cand

            agent.mu.copy_(mu_new)
            agent.log_sigma_param.copy_(log_sigma_new)
            agent.sync_sigma()
            sigma_node_new = agent.sigma_node
            kl_sigma = 0.5 * (
                (sigma_node_old / sigma_node_new).square() - 1.0 + 2.0 * (sigma_node_new.log() - sigma_node_old.log())
            ).sum()

            a_p, _, _, _ = layout.forward_local_reparam(x_val, agent.mu, agent.sigma_node, eps_val[0])
            a_m, _, _, _ = layout.forward_local_reparam(x_val, agent.mu, agent.sigma_node, -eps_val[0])
            action_std_induced = (0.5 * (a_p - a_m).square().mean()).sqrt()
            a_old_0, _, _, _ = layout.forward_local_reparam(x_val, mu_old, sigma_node_old, eps_val[0])
            da_rms = (a_p - a_old_0).square().mean().sqrt()

        return {
            "actor/kl_mu": torch.tensor(kl_mu_used, dtype=torch.float32, device=self.device),
            "actor/delta_kl_target": torch.tensor(delta_kl_mu, dtype=torch.float32, device=self.device),
            "actor/kl_sigma": kl_sigma,
            "actor/alpha_mu": torch.tensor(best_alpha_mu, dtype=torch.float32, device=self.device),
            "actor/alpha_sigma": torch.tensor(best_alpha_sigma, dtype=torch.float32, device=self.device),
            "actor/val_gain_j": torch.tensor(best_gain_j, dtype=torch.float32, device=self.device),
            "actor/val_gain_qbar": torch.tensor(best_gain_qbar, dtype=torch.float32, device=self.device),
            "actor/val_gain_sigma": torch.tensor(best_gain_sigma, dtype=torch.float32, device=self.device),
            "actor/da_rms": da_rms,
            "actor/kfac_kl_share_1": kl_shares[0],
            "actor/kfac_kl_share_2": kl_shares[1],
            "actor/kfac_kl_share_3": kl_shares[2],
            "actor/local_bp_cos_1": local_bp_cos[0],
            "actor/local_bp_cos_2": local_bp_cos[1],
            "actor/action_std_induced": action_std_induced,
            "hindsight/a_last": torch.tensor(hindsight.last_a, dtype=torch.float32, device=self.device),
            "hindsight/z1_last": torch.tensor(hindsight.last_z1, dtype=torch.float32, device=self.device),
            "hindsight/g_real": torch.tensor(hindsight.last_g_real, dtype=torch.float32, device=self.device),
            "hindsight/g_hat": torch.tensor(hindsight.last_g_hat, dtype=torch.float32, device=self.device),
            "hindsight/pess_beta": torch.tensor(beta_pess, dtype=torch.float32, device=self.device),
        }


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("qsd_perceptron_critic_v4 requires CUDA")
    if not (0.0 <= args.rho < 1.0):
        raise ValueError("rho must lie in [0, 1)")
    if not (0.0 <= args.trace_lambda <= 1.0):
        raise ValueError("trace_lambda must lie in [0, 1]")
    if args.env_backend not in {"auto", "native", "threaded", "sync"}:
        raise ValueError("invalid env_backend")
    if args.ensemble_heads < 2:
        raise ValueError("ensemble_heads must be >= 2")
    if args.num_rounds < 1 or args.critic_updates_per_rollout % args.num_rounds != 0:
        raise ValueError("critic_updates_per_rollout must be divisible by num_rounds")
    round_upd = args.critic_updates_per_rollout // args.num_rounds
    if round_upd % args.critic_graph_block_size != 0:
        raise ValueError("per-round critic updates must be divisible by critic_graph_block_size")
    if args.next_policy_samples < 2 or args.next_policy_samples % 2 != 0:
        raise ValueError("next_policy_samples must be an even integer >= 2")
    if args.actor_val_states < 2:
        raise ValueError("actor_val_states must be >= 2")
    args.batch_size = args.num_envs * args.num_steps
    return args


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="highest" if args.torch_deterministic else "high",
        allow_tf32=not args.torch_deterministic,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and at least one rollout")

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs") / run_name
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {num: signal.signal(num, request_stop) for num in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for num, handler in previous_handlers.items():
            resources.callback(signal.signal, num, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()),
        )

        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        obs_shape = envs.single_observation_space.shape
        if len(obs_shape) != 1:
            raise ValueError("qsd_perceptron_critic_v4 expects flat observations")

        agent = PerceptronAgentV3(envs, args, device)
        rollout_engine = ZeroSyncRolloutEngineV4(agent, args, device)
        buffer = InvariantRecencyLAPBuffer(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            agent.state_dim,
            agent.layout.act_total_dim,
            agent.action_dim,
            device,
        )
        critic_trainer = QSDPerceptronCriticTrainerV3(agent, buffer, args, device)
        actor_trainer = PerceptronKFACActorTrainerV4(agent, args, device)
        hindsight = SmoothedHindsightTrustV3(args)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=False,
            non_blocking=args.non_blocking_transfers,
            fields={"raw_obs": obs_shape, "raw_next": obs_shape},
        )
        resources.callback(transfer.close)

        obs_norm = TrackingPooledObsNorm(args.num_envs, obs_shape)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=None,
                act_fn=rollout_engine.act_warmup,
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
            )
            global_step, suppress = warm.transitions, warm.suppress_mask
            raw_obs_np = obs_norm.raw.copy()
        else:
            raw, _ = envs.reset(seed=args.seed)
            raw_obs_np = np.asarray(raw, dtype=np.float32).copy()
            obs_norm.normalize(raw_obs_np)
            global_step = 0

        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        print(
            f"initialized QSD PerceptronCritic v4: P={agent.layout.param_dim}, credit={args.credit_mode}, "
            f"rho={args.rho}, sigma_opt={args.sigma_optimism}, steps={args.num_steps}, rounds={args.num_rounds}",
            flush=True,
        )

        frame_mean = obs_norm.means[0].astype(np.float32).copy()
        frame_std = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32).copy()
        rollout_engine.set_obs_frame(frame_mean, frame_std)
        critic_trainer.set_obs_frame(frame_mean, frame_std)

        prev_term_np = np.zeros(args.num_envs, dtype=np.float32)
        rew_cpu = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
        term_cpu = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
        trunc_cpu = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
        round_updates = args.critic_updates_per_rollout // args.num_rounds
        next_checkpoint = args.checkpoint_interval
        interval_start, interval_step = time.perf_counter(), global_step
        last_saved_step = -1

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break

            with timer.span("rollout", use_cuda=False):
                rollout_engine.begin_rollout()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    cur_raw_obs = raw_obs_np
                    actions = rollout_engine.step_act(step, cur_raw_obs, prev_term_np)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_trans = raw_transition_observations(raw_next, terminated, truncated, infos)
                    obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    rew_f = np.asarray(raw_rewards, dtype=np.float32)
                    term_f = np.asarray(terminated, dtype=np.float32)
                    trunc_f = np.asarray(truncated, dtype=np.float32)
                    rew_cpu[step] = rew_f
                    term_cpu[step] = term_f
                    trunc_cpu[step] = trunc_f
                    transfer.push(step, rew_f, term_f, trunc_f, raw_obs=cur_raw_obs, raw_next=raw_trans)
                    raw_obs_np = np.asarray(raw_next, dtype=np.float32)
                    prev_term_np = term_f
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        val = float(info["episode"]["r"])
                        writer.add_scalar("charts/episodic_return", val, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        print(f"global_step={global_step}, episodic_return={val}", flush=True)

            with timer.span("targets"), torch.no_grad():
                rollout_engine.upload_rollout()
                batch = transfer.upload()
                b_x = ((batch.fields["raw_obs"].flatten(0, 1) - critic_trainer.obs_mean) / critic_trainer.obs_std).clamp(-10.0, 10.0)
                if args.credit_mode == "backprop":
                    b_ctrl = rollout_engine.rollout_a_unit.reshape(args.batch_size, -1)
                else:
                    b_ctrl = agent.layout.reconstruct_e_node(
                        b_x, rollout_engine.rollout_u_exec.reshape(args.batch_size, -1), agent.mu, agent.sigma_node
                    )
                prefit_chunks = []
                for s0 in range(0, args.batch_size, 1024):
                    q_out = agent.q_values(b_x[s0 : s0 + 1024], b_ctrl[s0 : s0 + 1024], target=False)
                    prefit_chunks.append(q_out.mean(dim=0))
                prefit_v_np = torch.cat(prefit_chunks, dim=0).view(args.num_steps, args.num_envs).cpu().numpy()
                boot_np = np.concatenate((prefit_v_np[1:], prefit_v_np[-1:]), axis=0)
                mc_ret_np = compute_mc_returns_np(rew_cpu, term_cpu, trunc_cpu, boot_np, args.gamma)
                prefit_ev = explained_variance(
                    torch.as_tensor(prefit_v_np.reshape(-1), device=device),
                    torch.as_tensor(mc_ret_np.reshape(-1), device=device),
                )

                frame_mean = obs_norm.means[0].astype(np.float32).copy()
                frame_std = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32).copy()
                rollout_engine.set_obs_frame(frame_mean, frame_std)
                critic_trainer.set_obs_frame(frame_mean, frame_std)

                buffer.add_rollout(
                    batch.fields["raw_obs"],
                    batch.fields["raw_next"],
                    rollout_engine.rollout_u_exec,
                    rollout_engine.rollout_a_unit,
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
                )

            if stopping["signal"] is not None:
                break

            critic_metrics_acc = torch.zeros_like(critic_trainer.block_metrics)
            critic_updates_iter = 0
            actor_metrics = {}
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    cm_rnd, n_upd = critic_trainer.train_round(round_updates)
                    critic_metrics_acc.add_(cm_rnd / float(args.num_rounds))
                    critic_updates_iter += n_upd
                with timer.span("update"):
                    if iteration >= args.actor_warmup_rollouts:
                        actor_metrics = actor_trainer.update(
                            buffer,
                            critic_trainer,
                            hindsight,
                            run_hindsight=(rnd == 0),
                            record_hindsight=(rnd == args.num_rounds - 1),
                        )

            with timer.span("diagnostics"), torch.no_grad():
                sn = agent.sigma_node
                layout = agent.layout
                diag = {
                    **{f"critic/{name}": val for name, val in zip(critic_trainer.metric_names, critic_metrics_acc)},
                    "critic/prefit_ev": prefit_ev,
                    "critic/trace_mean": critic_trainer.cached_trace_mean,
                    "sigma/l1_mean": sn[layout.u1_sl].mean(),
                    "sigma/l2_mean": sn[layout.u2_sl].mean(),
                    "sigma/l3_mean": sn[layout.u3_sl].mean(),
                    "sigma/l3_min": sn[layout.u3_sl].min(),
                    "sigma/l3_max": sn[layout.u3_sl].max(),
                    "policy/mu_rms": agent.mu.square().mean().sqrt(),
                    "targets/minimum": critic_trainer.min_target,
                    "targets/maximum": critic_trainer.max_target,
                    **actor_metrics,
                }
                logged = gather_metrics(diag)

            for name, value in logged.items():
                if name != "critic/prefit_ev" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}: {value}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("training/critic_updates_iter", critic_updates_iter, global_step)
            writer.add_scalar("training/critic_updates_total", critic_trainer.updates, global_step)
            writer.add_scalar("training/target_version", critic_trainer.target_version, global_step)
            now = time.perf_counter()
            sps = global_step / (now - start_time)
            interval_sps = (global_step - interval_step) / max(now - interval_start, 1e-6)
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("charts/interval_SPS", interval_sps, global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            if iteration % 2 == 0 or iteration <= 5:
                print(
                    f"iter={iteration} step={global_step} SPS={int(sps)} intSPS={int(interval_sps)} "
                    f"ev={logged['critic/prefit_ev']:.3f} td={logged['critic/absolute_td']:.2f} "
                    f"kl={logged.get('actor/delta_kl_target', 0.0):.4f} da={logged.get('actor/da_rms', 0.0):.4f} "
                    f"beta={logged.get('hindsight/pess_beta', 0.0):.2f} astd={logged.get('actor/action_std_induced', 0.0):.3f} "
                    f"s3={logged['sigma/l3_mean']:.3f}",
                    flush=True,
                )
            interval_start, interval_step = time.perf_counter(), global_step

            checkpoint_due = bool(args.checkpoint_interval and global_step >= next_checkpoint)
            if args.save_model and (checkpoint_due or stopping["signal"] is not None):
                reason = "signal" if stopping["signal"] is not None else "periodic"
                save_checkpoint(
                    run_dir,
                    {
                        "version": 4,
                        "implementation_sha256": IMPLEMENTATION_SHA256,
                        "args": vars(args),
                        "global_step": global_step,
                        "iteration": iteration,
                        "agent": {k: v.detach().cpu() for k, v in agent.state_dict().items()},
                        "obs_norm": {
                            "means": obs_norm.means.copy(),
                            "variances": obs_norm.variances.copy(),
                            "counts": obs_norm.counts.copy(),
                        },
                    },
                    reason,
                )
                last_saved_step = global_step
                while args.checkpoint_interval and next_checkpoint <= global_step:
                    next_checkpoint += args.checkpoint_interval
            if stopping["signal"] is not None:
                break

        if args.save_model and global_step != last_saved_step:
            reason = "signal" if stopping["signal"] is not None else "final"
            save_checkpoint(
                run_dir,
                {
                    "version": 4,
                    "implementation_sha256": IMPLEMENTATION_SHA256,
                    "args": vars(args),
                    "global_step": global_step,
                    "iteration": iteration,
                    "agent": {k: v.detach().cpu() for k, v in agent.state_dict().items()},
                    "obs_norm": {
                        "means": obs_norm.means.copy(),
                        "variances": obs_norm.variances.copy(),
                        "counts": obs_norm.counts.copy(),
                    },
                },
                reason,
            )


if __name__ == "__main__":
    main()
