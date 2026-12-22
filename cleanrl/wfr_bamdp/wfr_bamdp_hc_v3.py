"""Pure Self-Referential WFR-BAMDP v3 on GPU HalfCheetah-v4 (Manual CUDAGraphs + True-Scale VFE + Multi-Temp BAMDP).

Zero RL bag-of-tricks (ZERO SALE, ZERO AvgL1Norm, ZERO LAP/TD7, ZERO backprop, ZERO external Adam).
Fixes all 5 measured root causes from the v2 autopsy (`44393`..`44396`):
  1. True Data-Scale VFE Temperature (`vfe_tau = 1e-6 ~ 1 / buffer_size`):
     Eliminates v2's 690x hidden-layer prior spring freeze, restores 60%-99% true H_GGN
     dominance on every hidden layer, and lets K=8 Woodbury latents capture cross-layer covariance.
  2. Symmetric SPD K-Latent Woodbury Preconditioner `P_sym = D^{-1/4}(I - U^T C U)D^{-1/4}`
     (and `--no-use-sqrt-precond` ablates exact contravariant natural gradient `Pi_tilde^{-1}`
     which is balanced within 2.5x at `vfe_tau = 1e-6`).
  3. Unthrottled Exact-JVP Trust Region + High UTD (`U = 8`: 250k critic / 125k actor updates):
     `actor_kl_max = 6e-3, actor_lr = 10.0` (fixes v2's `kl_a = 0.0006` flat-basin throttle),
     `critic_kl_max = 5e-2, critic_lr = 0.8`, `polyak = 0.005` (625 target time constants).
  4. Multi-Temperature Correlated BAMDP Thompson Ladder + Scale-Aware Macro-WFR:
     Slots g=0..3 run calibrated pre-tanh logit RMS `(0.0, 0.25, 0.55, 1.00)` along exact
     Woodbury posterior eigenvectors B_post @ z; Macro-WFR uses `ret_scale_floor = 200.0`,
     `macro_tau_func = 0.50`, adaptive median KDE bandwidth, BAMDP posterior-support fitness
     `0.5 * ret[:, 0] + 0.5 * ret.max(1)`, and `macro_split_logit_rms = 0.45` (eliminates
     passive `-100` basin cloning).
  5. Real Manual `torch.cuda.CUDAGraph()` + `torch.compile(options={"triton.cudagraphs": False})`:
     Captures BOTH a 4-step GPU `rollout_graph` AND a 4-pair (8 critic + 4 actor)
     `update_block_graph` with zero mutated-input skips -> ~35-50s for 250k updates @ 8M steps!
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cleanrl.shared.hc_newton_v1 import HalfCheetahVector
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.wfr_bamdp.vfe_core import (
    DyadicWavePCNet,
    WhitenedWoodburyVFE,
    macro_wfr_step,
    micro_wfr_step,
)


@dataclass
class Args:
    exp_name: str = "wfr_bamdp_hc_v3"
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    total_timesteps: int = 8_000_000

    # Population & GPU physics layout (P * envs_per_particle = 256 envs -> 31.25 eps/lane @ 8M)
    num_particles: int = 8
    envs_per_particle: int = 32
    thompson_groups: int = 4  # G=4 multi-temp BAMDP slots (8 envs/slot/particle)
    learning_starts: int = 25_600
    rollout_chunk: int = 4  # 4 env steps captured in rollout_graph
    updates_per_env_step: int = 8  # U=8 -> 250k critic / 125k actor updates/particle @ 8M!
    pairs_per_graph: int = 4  # 4 pairs (8 critic + 4 actor) captured in ONE update_block_graph!

    # Plain minimal off-policy Bellman setup (1M uniform ring buffer, standard MSE, Polyak targets)
    buffer_size: int = 1_048_576  # 4096 slots x 256 envs
    batch_size: int = 256
    gamma: float = 0.99
    polyak: float = 0.005  # 625 target time constants over 125k actor steps
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5
    obs_clip: float = 10.0

    # Plain 2-hidden-layer DyadicWavePCNet
    hidden_dim: int = 256
    num_hidden: int = 2
    num_modules: int = 8

    # Fixed-Point WhitenedWoodburyVFE + Exact JVP (ZERO external Adam by default)
    woodbury_rank: int = 8  # set 0 for diagonal VFE ablation
    use_sqrt_precond: bool = True  # True: symmetric SPD P_sym; False: exact contravariant Pi_tilde^{-1}
    ggn_sketches: int = 4
    ggn_freq: int = 128  # critic updates between eager GGN+Micro-WFR refreshes (~1,953 refreshes @ U=8)
    vfe_tau: float = 1e-6  # true 1 / N_eff (~1 / buffer_size), eliminates hidden-layer prior freeze!
    vfe_alpha_pi: float = 0.15
    vfe_beta1: float = 0.9
    critic_lr: float = 0.8
    critic_kl_max: float = 5e-2
    actor_lr: float = 10.0  # unthrottled: exact JVP trust region governs every step!
    actor_kl_max: float = 6e-3  # per-dim pre-tanh logit RMS = 0.045
    anchor_ema: float = 1e-3
    sigma_y_ema: float = 0.02

    # Multi-Temperature Correlated BAMDP Thompson Ladder (g=0,1,2,3)
    ts_rms_g1: float = 0.25
    ts_rms_g2: float = 0.55
    ts_rms_g3: float = 1.00
    ts_enabled: bool = True  # False for no-Thompson ablation
    act_noise_g1: float = 0.05
    act_noise_g2: float = 0.10
    act_noise_g3: float = 0.15

    # Micro-WFR (Exact Potential Game local sub-module replicator)
    micro_wfr: bool = True
    micro_eta: float = 0.02
    micro_tau_rep: float = 0.05
    micro_min_mass: float = 0.02
    micro_split_noise: float = 0.05

    # Macro-WFR (Scale-Aware Gauge-Invariant Function-Space Particle Swarm)
    macro_wfr: bool = True
    macro_interval_steps: int = 1_000
    macro_eta: float = 0.35
    macro_tau_func: float = 0.50
    macro_bandwidth: float = 0.0  # <= 0 triggers adaptive median distance heuristic (min=0.25)
    macro_ret_scale_floor: float = 200.0  # prevents cloning passive -100 basin on tiny std!
    macro_ess_frac: float = 0.55
    macro_split_logit_rms: float = 0.45

    # Falsifiable external-Adam baseline control on the exact same plain DyadicWavePCNet
    use_adam: bool = False
    adam_lr: float = 3e-4

    # Compilation, CUDA Graphs & evaluation
    compile: bool = True
    use_cudagraph: bool = True
    log_interval_loops: int = 256
    eval_episodes: int = 32
    eval_threads: int = 8
    paired_audit_episodes: int = 16


class GPURunningObsNorm:
    """Zero-sync, 100% in-place CUDA-graph-safe GPU running observation normalizer."""

    def __init__(self, obs_dim: int, clip: float = 10.0, device: torch.device | str = "cuda"):
        self.obs_dim = obs_dim
        self.clip = clip
        self.device = torch.device(device)
        self.mean = torch.zeros((obs_dim,), device=self.device, dtype=torch.float32)
        self.var = torch.ones((obs_dim,), device=self.device, dtype=torch.float32)
        self.count = torch.tensor(1e-4, device=self.device, dtype=torch.float64)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, self.obs_dim)
        batch_count = float(flat.shape[0])
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count).to(torch.float32)
        m_a = self.var * self.count.to(torch.float32)
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * (self.count * batch_count / tot_count).to(torch.float32)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot_count.to(torch.float32)).clamp(min=1e-4))
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        inv_std = torch.rsqrt(self.var + 1e-8)
        return ((x - self.mean) * inv_std).clamp(-self.clip, self.clip)

    def snapshot_cpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        inv_std = torch.rsqrt(self.var + 1e-8)
        return self.mean.detach().cpu().clone(), inv_std.detach().cpu().clone()


class CUDAGraphRingBuffer:
    """Branchless, static-address GPU ring buffer safe inside manual torch.cuda.CUDAGraph().

    Stores transitions in (num_slots, num_envs, D) with 0-d GPU tensor `slot_ptr` & `size_t`.
    Zero Python control flow during add_batch or sample_pair!
    """

    def __init__(self, capacity: int, num_envs: int, obs_dim: int, act_dim: int, device: torch.device | str = "cuda"):
        assert capacity % num_envs == 0, "buffer_size must be divisible by num_envs"
        self.capacity = capacity
        self.num_envs = num_envs
        self.num_slots = capacity // num_envs
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = torch.device(device)

        self.obs = torch.empty((self.num_slots, num_envs, obs_dim), device=self.device, dtype=torch.float32)
        self.act = torch.empty((self.num_slots, num_envs, act_dim), device=self.device, dtype=torch.float32)
        self.rew = torch.empty((self.num_slots, num_envs), device=self.device, dtype=torch.float32)
        self.next_obs = torch.empty((self.num_slots, num_envs, obs_dim), device=self.device, dtype=torch.float32)
        self.slot_ptr = torch.zeros((1,), device=self.device, dtype=torch.int64)
        self.size_t = torch.zeros((), device=self.device, dtype=torch.int64)

    @torch.no_grad()
    def add_batch(self, obs: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, next_obs: torch.Tensor) -> None:
        self.obs.index_copy_(0, self.slot_ptr, obs.unsqueeze(0))
        self.act.index_copy_(0, self.slot_ptr, act.unsqueeze(0))
        self.rew.index_copy_(0, self.slot_ptr, rew.unsqueeze(0))
        self.next_obs.index_copy_(0, self.slot_ptr, next_obs.unsqueeze(0))
        self.slot_ptr.add_(1).remainder_(self.num_slots)
        self.size_t.add_(self.num_envs).clamp_(max=self.capacity)

    @torch.no_grad()
    def sample_pair_graph(self, num_particles: int, batch_size: int) -> tuple[torch.Tensor, ...]:
        """Graph-safe sampling using default CUDA Philox RNG + modulo by 0-d GPU tensor size_t."""
        half = num_particles * batch_size
        idx = torch.randint(0, 1 << 62, (2 * half,), device=self.device, dtype=torch.int64).remainder_(self.size_t)
        i1, i2 = idx[:half], idx[half:]
        obs_f = self.obs.view(self.capacity, self.obs_dim)
        act_f = self.act.view(self.capacity, self.act_dim)
        rew_f = self.rew.view(self.capacity)
        nob_f = self.next_obs.view(self.capacity, self.obs_dim)
        return (
            obs_f.index_select(0, i1).view(num_particles, batch_size, self.obs_dim),
            act_f.index_select(0, i1).view(num_particles, batch_size, self.act_dim),
            rew_f.index_select(0, i1).view(num_particles, batch_size),
            nob_f.index_select(0, i1).view(num_particles, batch_size, self.obs_dim),
            obs_f.index_select(0, i2).view(num_particles, batch_size, self.obs_dim),
            act_f.index_select(0, i2).view(num_particles, batch_size, self.act_dim),
            rew_f.index_select(0, i2).view(num_particles, batch_size),
            nob_f.index_select(0, i2).view(num_particles, batch_size, self.obs_dim),
        )

    @torch.no_grad()
    def sample_eager(self, num_particles: int, batch_size: int) -> tuple[torch.Tensor, ...]:
        n = num_particles * batch_size
        idx = torch.randint(0, 1 << 62, (n,), device=self.device, dtype=torch.int64).remainder_(self.size_t)
        return (
            self.obs.view(self.capacity, self.obs_dim).index_select(0, idx).view(num_particles, batch_size, self.obs_dim),
            self.act.view(self.capacity, self.act_dim).index_select(0, idx).view(num_particles, batch_size, self.act_dim),
            self.rew.view(self.capacity).index_select(0, idx).view(num_particles, batch_size),
            self.next_obs.view(self.capacity, self.obs_dim).index_select(0, idx).view(num_particles, batch_size, self.obs_dim),
        )


class FlatAdamControl:
    """External Adam baseline on packed (P, N) tensors (100% CUDA-graph safe)."""

    def __init__(self, num_particles: int, num_params: int, lr: float = 3e-4, device="cuda", dtype=torch.float32):
        self.lr = lr
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8
        self.m = torch.zeros((num_particles, num_params), device=device, dtype=dtype)
        self.v = torch.zeros((num_particles, num_params), device=device, dtype=dtype)
        self.beta1_pow = torch.ones((), device=device, dtype=dtype)
        self.beta2_pow = torch.ones((), device=device, dtype=dtype)

    @torch.no_grad()
    def step_direct(self, theta: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        self.beta1_pow.mul_(self.beta1)
        self.beta2_pow.mul_(self.beta2)
        self.m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
        self.v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
        m_hat = self.m / (1.0 - self.beta1_pow)
        v_hat = self.v / (1.0 - self.beta2_pow)
        theta.add_(m_hat / (torch.sqrt(v_hat) + self.eps), alpha=-self.lr)
        return torch.zeros((), device=theta.device, dtype=theta.dtype)

    @torch.no_grad()
    def apply_sigma_sqrt(self, z: torch.Tensor, posterior_scale: bool = False) -> torch.Tensor:
        return torch.zeros_like(z)

    @torch.no_grad()
    def gather_particles_(self, ancestors: torch.Tensor) -> None:
        self.m.copy_(self.m.index_select(0, ancestors))
        self.v.copy_(self.v.index_select(0, ancestors))


class WFRBAMDPAgentV3:
    """Pure Self-Referential WFR-BAMDP v3 Agent (Manual CUDAGraphs + True-Scale VFE + Multi-Temp BAMDP)."""

    def __init__(self, args: Args, obs_dim: int = 17, act_dim: int = 6, device: torch.device | str = "cuda"):
        self.args = args
        self.P = args.num_particles
        self.G = args.thompson_groups
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = torch.device(device)
        # Keep eager RNG for init/GGN/Macro-WFR; graphed loops use default CUDA Philox RNG!
        self.gen = torch.Generator(device=self.device).manual_seed(args.seed + 101)

        # 1. Plain Double-Fused Per-Particle Twin-Q Critic (2*P, in=23 -> 256 -> 256 -> 1)
        self.crit_in_dim = obs_dim + act_dim
        self.critic = DyadicWavePCNet(
            2 * self.P, self.crit_in_dim, args.hidden_dim, 1,
            num_hidden=args.num_hidden, num_modules=args.num_modules,
            tanh_out=False, device=self.device, generator=self.gen,
        )
        self.critic_targ = DyadicWavePCNet(
            2 * self.P, self.crit_in_dim, args.hidden_dim, 1,
            num_hidden=args.num_hidden, num_modules=args.num_modules,
            tanh_out=False, device=self.device, generator=self.gen,
        )
        self.critic_targ.copy_from_(self.critic)

        # 2. Plain Per-Particle Actor (P, in=17 -> 256 -> 256 -> 6, tanh)
        self.actor = DyadicWavePCNet(
            self.P, obs_dim, args.hidden_dim, act_dim,
            num_hidden=args.num_hidden, num_modules=args.num_modules,
            tanh_out=True, device=self.device, generator=self.gen,
        )
        self.actor_targ = DyadicWavePCNet(
            self.P, obs_dim, args.hidden_dim, act_dim,
            num_hidden=args.num_hidden, num_modules=args.num_modules,
            tanh_out=True, device=self.device, generator=self.gen,
        )
        self.actor_targ.copy_from_(self.actor)

        # 3. Fixed-Point VFE Engines (ZERO External Adam unless --use-adam control!)
        if args.use_adam:
            self.critic_opt = FlatAdamControl(2 * self.P, self.critic.num_params, lr=args.adam_lr, device=self.device)
            self.actor_opt = FlatAdamControl(self.P, self.actor.num_params, lr=args.adam_lr, device=self.device)
        else:
            self.critic_opt = WhitenedWoodburyVFE(
                2 * self.P, self.critic.num_params, self.critic.prior_diag,
                rank=args.woodbury_rank, tau=args.vfe_tau, alpha_pi=args.vfe_alpha_pi,
                beta1=args.vfe_beta1, lr=args.critic_lr, kl_max=args.critic_kl_max,
                anchor_ema=args.anchor_ema, init_theta=self.critic.theta, device=self.device,
            )
            self.actor_opt = WhitenedWoodburyVFE(
                self.P, self.actor.num_params, self.actor.prior_diag,
                rank=args.woodbury_rank, tau=args.vfe_tau, alpha_pi=args.vfe_alpha_pi,
                beta1=args.vfe_beta1, lr=args.actor_lr, kl_max=args.actor_kl_max,
                anchor_ema=args.anchor_ema, init_theta=self.actor.theta, device=self.device,
            )
            self.crit_b1_pow = torch.ones((), device=self.device, dtype=torch.float32)
            self.act_b1_pow = torch.ones((), device=self.device, dtype=torch.float32)

        # 4. Type-II MLE noise variance sigma_y^2 (per twin critic: 2*P)
        self.sigma_y_sq = torch.ones((2 * self.P,), device=self.device, dtype=torch.float32)

        # 5. Multi-Temperature Episode-Coherent Correlated Thompson Actors (P, G, N_act)
        self.ts_delta = torch.zeros((self.P, self.G, self.actor.num_params), device=self.device, dtype=torch.float32)
        self.ts_rms_ladder = (0.0, args.ts_rms_g1, args.ts_rms_g2, args.ts_rms_g3)[: self.G]
        noise_vals = [0.0, args.act_noise_g1, args.act_noise_g2, args.act_noise_g3][: self.G]
        self.slot_noise_std = torch.tensor(noise_vals, device=self.device, dtype=torch.float32).view(1, self.G, 1, 1)

        self._rollout_actor = DyadicWavePCNet(
            self.P * self.G, obs_dim, args.hidden_dim, act_dim,
            num_hidden=args.num_hidden, num_modules=args.num_modules,
            tanh_out=True, device=self.device, generator=self.gen,
        )
        self._sync_rollout_actor()

        # Preallocated static buffers for CUDA-graph-safe logging & constants
        self._scale_1b_p = torch.full((self.P, args.batch_size), 1.0 / float(args.batch_size), device=self.device, dtype=torch.float32)
        self._ones_crit_out = torch.ones((2 * self.P, args.batch_size, 1), device=self.device, dtype=torch.float32)
        self.log_critic_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        self.log_actor_q = torch.zeros((), device=self.device, dtype=torch.float32)
        self.log_critic_kl = torch.zeros((), device=self.device, dtype=torch.float32)
        self.log_actor_kl = torch.zeros((), device=self.device, dtype=torch.float32)

        # 6. Macro-WFR particle weights
        self.particle_weights = torch.full((self.P,), 1.0 / self.P, device=self.device, dtype=torch.float32)
        self.total_updates = 0

    @torch.no_grad()
    def _sync_rollout_actor(self) -> None:
        self.ts_delta[:, 0, :].zero_()
        combined = self.actor.theta.unsqueeze(1) + self.ts_delta
        self._rollout_actor.theta.copy_(combined.reshape(self.P * self.G, -1))
        for m_dst, m_src in zip(self._rollout_actor.masses, self.actor.masses):
            m_dst.copy_(m_src.unsqueeze(1).expand(self.P, self.G, -1).reshape(self.P * self.G, -1))

    @torch.no_grad()
    def _calibrate_actor_delta_jvp(
        self, probe_obs_norm: torch.Tensor, raw_delta: torch.Tensor, target_logit_rms: float
    ) -> torch.Tensor:
        s_p = probe_obs_norm.unsqueeze(0).expand(self.P, -1, -1)
        _, c_probe = self.actor.forward(s_p, return_cache=True)
        dz = self.actor.forward_jvp_theta(c_probe, raw_delta, pre_tanh=True)
        cur_rms = torch.sqrt(dz.pow(2).mean(dim=(1, 2)).clamp(min=1e-12))
        scale = (target_logit_rms / cur_rms).clamp(max=20.0)
        return raw_delta * scale[:, None]

    @torch.no_grad()
    def resample_thompson_slots(self, probe_obs_norm: torch.Tensor) -> None:
        """Draw multi-temperature correlated posterior samples phi = mu + B_post @ z calibrated in exact pre-tanh logit space."""
        if (not self.args.ts_enabled) or self.G <= 1 or self.args.use_adam:
            self.ts_delta.zero_()
            self._sync_rollout_actor()
            return
        s_p = probe_obs_norm.unsqueeze(0).expand(self.P, -1, -1)
        _, c_probe = self.actor.forward(s_p, return_cache=True)
        z = torch.empty((self.P, self.G - 1, self.actor.num_params), device=self.device, dtype=torch.float32)
        z.normal_(0.0, 1.0, generator=self.gen)
        draws = self.actor_opt.apply_sigma_sqrt(z, posterior_scale=True)  # (P, G-1, N)
        for g_idx in range(self.G - 1):
            target_rms = self.ts_rms_ladder[g_idx + 1]
            if target_rms <= 0.0:
                self.ts_delta[:, g_idx + 1, :].zero_()
                continue
            d_g = draws[:, g_idx, :]
            dz = self.actor.forward_jvp_theta(c_probe, d_g, pre_tanh=True)
            cur_rms = torch.sqrt(dz.pow(2).mean(dim=(1, 2)).clamp(min=1e-12))
            scale = (target_rms / cur_rms).clamp(max=20.0)
            self.ts_delta[:, g_idx + 1, :].copy_(d_g * scale[:, None])
        self._sync_rollout_actor()

    def _vfe_propose_graph(
        self, opt: WhitenedWoodburyVFE, b1_pow: torch.Tensor, theta: torch.Tensor, grad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CUDA-graph-safe VFE direction proposal (Symmetric SPD P_sym or exact contravariant Pi_tilde^{-1})."""
        g_vfe = grad + opt.tau_pi0 * (theta - opt.mu0)
        b1_pow.mul_(opt.beta1)
        opt.m.mul_(opt.beta1).add_(g_vfe, alpha=1.0 - opt.beta1)
        m_hat = opt.m / (1.0 - b1_pow)
        inv_sqrt_D = torch.rsqrt(opt.D.clamp(min=1e-18))
        if self.args.use_sqrt_precond:
            # EXACT symmetric SPD P_sym = D^{-1/4} (I - U^T C U) D^{-1/4} -> guaranteed m^T p > 0!
            inv_q_D = inv_sqrt_D.sqrt()
            if opt.K == 0:
                p = m_hat * inv_sqrt_D
            else:
                mw = m_hat * inv_q_D
                proj = torch.bmm(mw.unsqueeze(1), opt._U.transpose(1, 2)).squeeze(1)
                coeff = (1.0 - torch.rsqrt(1.0 + opt._eigvals)).to(opt.dtype)
                corr = torch.bmm((proj * coeff).unsqueeze(1), opt._U).squeeze(1)
                p = (mw - corr) * inv_q_D
        else:
            # EXACT contravariant natural gradient Pi_tilde^{-1} @ m_hat
            if opt.K == 0:
                p = m_hat / opt.D.clamp(min=1e-18)
            else:
                vw = m_hat * inv_sqrt_D
                z = torch.bmm(opt._U, vw.unsqueeze(-1)).squeeze(-1)
                shrink = (opt._eigvals / (1.0 + opt._eigvals)).to(opt.dtype)
                corr = torch.bmm((z * shrink).unsqueeze(1), opt._U).squeeze(1)
                p = (vw - corr) * inv_sqrt_D
        return g_vfe, p

    def _critic_step_core(
        self,
        s_norm: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        sn_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        P, B, _ = s_norm.shape
        args = self.args
        noise = (torch.randn_like(act) * args.target_policy_noise).clamp(-args.target_noise_clip, args.target_noise_clip)
        next_act = (self.actor_targ.forward(sn_norm) + noise).clamp(-1.0, 1.0)
        crit_next_in = torch.cat([sn_norm, next_act], dim=-1).repeat(2, 1, 1)
        q_next_2p = self.critic_targ.forward(crit_next_in).view(2, P, B)
        y_targ = rew + args.gamma * torch.minimum(q_next_2p[0], q_next_2p[1])

        crit_in = torch.cat([s_norm, act], dim=-1).repeat(2, 1, 1)
        q_pred_2p, c_crit = self.critic.forward(crit_in, return_cache=True)
        td = q_pred_2p.squeeze(-1) - y_targ.repeat(2, 1)
        critic_loss = 0.5 * td.pow(2).mean()

        batch_td_var = td.pow(2).mean(dim=-1).clamp(min=1e-2, max=1e6)
        self.sigma_y_sq.lerp_(batch_td_var, args.sigma_y_ema)

        eq_crit = self.critic.relax_tangent_wave(c_crit, self._ones_crit_out)
        g_crit, _ = self.critic.local_hebbian_grads(c_crit, eq_crit, -td / float(B), compute_micro_psi=False)

        if args.use_adam:
            crit_kl = self.critic_opt.step_direct(self.critic.theta, g_crit)
        else:
            g_vfe, p_crit = self._vfe_propose_graph(self.critic_opt, self.crit_b1_pow, self.critic.theta, g_crit)
            dq = self.critic.forward_jvp_theta(c_crit, p_crit, pre_tanh=False)
            c_info = self.critic_opt.step_with_exact_jvp(
                self.critic.theta, g_vfe, p_crit, dq, kl_scale=self.sigma_y_sq, use_gn_line_search=True
            )
            crit_kl = c_info["kl"].mean()
        return critic_loss, crit_kl

    def update_pair_graph_body(self, replay: CUDAGraphRingBuffer, obs_norm: GPURunningObsNorm) -> None:
        """One branchless update pair (2 critic + 1 actor + Polyak) writing metrics into static device scalars."""
        args = self.args
        P, B = self.P, args.batch_size
        ob1, a1, r1, nob1, ob2, a2, r2, nob2 = replay.sample_pair_graph(P, B)
        s1, sn1 = obs_norm.normalize(ob1), obs_norm.normalize(nob1)
        s2, sn2 = obs_norm.normalize(ob2), obs_norm.normalize(nob2)

        self._critic_step_core(s1, a1, r1, sn1)
        critic_loss, crit_kl = self._critic_step_core(s2, a2, r2, sn2)

        # Actor step (strictly local dQ/da + exact pre-tanh logit JVP trust region)
        pi_act, c_act = self.actor.forward(s2, return_cache=True)
        crit_in_2p = torch.cat([s2, pi_act], dim=-1).repeat(2, 1, 1)
        q_2p, c_crit = self.critic.forward(crit_in_2p, return_cache=True)
        eq_q = self.critic.relax_tangent_wave(c_crit, self._ones_crit_out)
        dq_da = eq_q["grad_x0"].view(2, P, B, self.crit_in_dim).mean(dim=0)[:, :, self.obs_dim :]
        actor_q = q_2p.mean()

        eq_act = self.actor.relax_tangent_wave(c_act, dq_da)
        g_act, _ = self.actor.local_hebbian_grads(c_act, eq_act, self._scale_1b_p, compute_micro_psi=False)

        if args.use_adam:
            actor_kl = self.actor_opt.step_direct(self.actor.theta, g_act)
        else:
            g_vfe_a, p_act = self._vfe_propose_graph(self.actor_opt, self.act_b1_pow, self.actor.theta, g_act)
            dz_act = self.actor.forward_jvp_theta(c_act, p_act, pre_tanh=True)
            a_info = self.actor_opt.step_with_exact_jvp(
                self.actor.theta, g_vfe_a, p_act, dz_act, kl_scale=None, use_gn_line_search=False
            )
            actor_kl = a_info["kl"].mean()

        self._sync_rollout_actor()
        rho = args.polyak
        self.critic_targ.theta.lerp_(self.critic.theta, rho)
        for md, ms in zip(self.critic_targ.masses, self.critic.masses):
            md.lerp_(ms, rho)
        self.actor_targ.theta.lerp_(self.actor.theta, rho)
        for md, ms in zip(self.actor_targ.masses, self.actor.masses):
            md.lerp_(ms, rho)

        self.log_critic_loss.copy_(critic_loss)
        self.log_actor_q.copy_(actor_q)
        self.log_critic_kl.copy_(crit_kl)
        self.log_actor_kl.copy_(actor_kl)

    @torch.no_grad()
    def init_sigma_y_from_batch(self, s_norm: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, sn_norm: torch.Tensor) -> None:
        B = s_norm.shape[1]
        next_act = self.actor_targ.forward(sn_norm)
        q_next = self.critic_targ.forward(torch.cat([sn_norm, next_act], dim=-1).repeat(2, 1, 1)).view(2, self.P, B)
        y0 = rew + self.args.gamma * torch.minimum(q_next[0], q_next[1])
        q0 = self.critic.forward(torch.cat([s_norm, act], dim=-1).repeat(2, 1, 1)).squeeze(-1)
        self.sigma_y_sq.copy_((q0 - y0.repeat(2, 1)).pow(2).mean(dim=-1).clamp(min=1e-2, max=1e6))

    @torch.no_grad()
    def refresh_ggn_and_micro_wfr(
        self, s_norm: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, sn_norm: torch.Tensor
    ) -> torch.Tensor:
        """Periodic eager GGN precision refresh + Micro-WFR (100% pointer-preserving for captured graphs!)."""
        args = self.args
        P, B, _ = s_norm.shape
        births = torch.zeros((), device=self.device, dtype=torch.float32)

        next_act = self.actor_targ.forward(sn_norm)
        noise = torch.empty_like(next_act).normal_(0.0, args.target_policy_noise, generator=self.gen).clamp_(
            -args.target_noise_clip, args.target_noise_clip
        )
        next_act = (next_act + noise).clamp(-1.0, 1.0)
        q_next = self.critic_targ.forward(torch.cat([sn_norm, next_act], dim=-1).repeat(2, 1, 1)).view(2, P, B)
        y_targ = rew + args.gamma * torch.minimum(q_next[0], q_next[1])

        crit_in = torch.cat([s_norm, act], dim=-1).repeat(2, 1, 1)
        q_pred, c_crit = self.critic.forward(crit_in, return_cache=True)
        td = q_pred.squeeze(-1) - y_targ.repeat(2, 1)
        eq_crit = self.critic.relax_tangent_wave(c_crit, self._ones_crit_out)

        if not args.use_adam:
            xi = torch.where(
                torch.randint(0, 2, (2 * P, args.ggn_sketches, B), device=self.device, generator=self.gen) == 0,
                -1.0, 1.0,
            )
            ones_2p = torch.ones((2 * P,), device=self.device, dtype=torch.float32)
            sk_crit = self.critic.local_ggn_sketches(c_crit, eq_crit, xi, ones_2p)
            diag_crit = self.critic.local_exact_diag_ggn(c_crit, eq_crit)
            self.critic_opt.update_precision(sk_crit, exact_diag=diag_crit)
            self.critic_opt._ensure_spectral_cache()

        if args.micro_wfr:
            _, psi_crit = self.critic.local_hebbian_grads(c_crit, eq_crit, -td / float(B), compute_micro_psi=True)
            mc = micro_wfr_step(
                self.critic, c_crit, psi_crit,
                eta_m=args.micro_eta, tau_rep=args.micro_tau_rep,
                min_mass=args.micro_min_mass, split_noise=args.micro_split_noise,
                normalize_task_psi=True,
                vfe=(None if args.use_adam else self.critic_opt), generator=self.gen,
            )
            births = births + mc["births"]
            if not args.use_adam:
                self.critic_opt._ensure_spectral_cache()

        pi_act, c_act = self.actor.forward(s_norm, return_cache=True)
        if not args.use_adam:
            S = args.ggn_sketches
            inv_sqrt_b = 1.0 / math.sqrt(float(B))
            probe_scale = torch.full((P, B), -inv_sqrt_b, device=self.device, dtype=torch.float32)
            sk_list = []
            diag_acc = torch.zeros((P, self.actor.num_params), device=self.device, dtype=torch.float32)
            for _ in range(S):
                u_a = torch.where(
                    torch.randint(0, 2, (P, B, self.act_dim), device=self.device, generator=self.gen) == 0,
                    -1.0, 1.0,
                )
                eq_pa = self.actor.relax_tangent_wave(c_act, u_a, pre_tanh=True)
                gpa, _ = self.actor.local_hebbian_grads(c_act, eq_pa, probe_scale, compute_micro_psi=False)
                sk_list.append(gpa)
                diag_acc.add_(self.actor.local_exact_diag_ggn(c_act, eq_pa), alpha=1.0 / float(S))
            self.actor_opt.update_precision(torch.stack(sk_list, dim=1), exact_diag=diag_acc)
            self.actor_opt._ensure_spectral_cache()

        if args.micro_wfr:
            crit_in_a = torch.cat([s_norm, pi_act], dim=-1).repeat(2, 1, 1)
            _, c_ca = self.critic.forward(crit_in_a, return_cache=True)
            eq_ca = self.critic.relax_tangent_wave(c_ca, self._ones_crit_out)
            dq_da = eq_ca["grad_x0"].view(2, P, B, self.crit_in_dim).mean(dim=0)[:, :, self.obs_dim :]
            eq_act = self.actor.relax_tangent_wave(c_act, dq_da)
            _, psi_act = self.actor.local_hebbian_grads(c_act, eq_act, self._scale_1b_p, compute_micro_psi=True)
            ma = micro_wfr_step(
                self.actor, c_act, psi_act,
                eta_m=args.micro_eta, tau_rep=args.micro_tau_rep,
                min_mass=args.micro_min_mass, split_noise=args.micro_split_noise,
                normalize_task_psi=True,
                vfe=(None if args.use_adam else self.actor_opt), generator=self.gen,
            )
            births = births + ma["births"]
            if not args.use_adam:
                self.actor_opt._ensure_spectral_cache()
            self._sync_rollout_actor()

        return births

    @torch.no_grad()
    def maybe_macro_wfr(
        self, particle_group_ret: torch.Tensor, probe_obs_norm: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Scale-aware Macro-WFR using BAMDP posterior-support fitness 0.5*ret[:,0] + 0.5*max_g(ret)."""
        if not self.args.macro_wfr or self.P <= 1:
            return {
                "ess": torch.tensor(float(self.P), device=self.device),
                "resampled": torch.tensor(0.0, device=self.device),
                "func_dist": torch.tensor(0.0, device=self.device),
                "ancestors": torch.arange(self.P, device=self.device),
            }
        # BAMDP fitness: rewards both posterior mode performance and posterior-support discoveries!
        fitness = 0.5 * particle_group_ret[:, 0] + 0.5 * particle_group_ret.amax(dim=1)
        s_p = probe_obs_norm.unsqueeze(0).expand(self.P, -1, -1)
        pi_actions = self.actor.forward(s_p)
        anc, did_res, info = macro_wfr_step(
            self.particle_weights,
            fitness,
            pi_actions,
            eta_w=self.args.macro_eta,
            tau_func=self.args.macro_tau_func,
            bandwidth=self.args.macro_bandwidth,
            ess_frac=self.args.macro_ess_frac,
            ret_scale_floor=self.args.macro_ret_scale_floor,
            generator=self.gen,
        )
        if bool(did_res.item()):
            anc_2p = torch.cat([anc, anc + self.P], dim=0)
            self.actor.gather_particles_(anc)
            self.actor_targ.gather_particles_(anc)
            self.critic.gather_particles_(anc_2p)
            self.critic_targ.gather_particles_(anc_2p)
            self.actor_opt.gather_particles_(anc)
            self.critic_opt.gather_particles_(anc_2p)
            self.sigma_y_sq.copy_(self.sigma_y_sq.index_select(0, anc_2p))
            if not self.args.use_adam:
                self.actor_opt._ensure_spectral_cache()
                self.critic_opt._ensure_spectral_cache()

            if self.args.macro_split_logit_rms > 0.0 and not self.args.use_adam:
                seen = set()
                dup_mask = torch.zeros((self.P,), device=self.device, dtype=torch.bool)
                for i, a_id in enumerate(anc.tolist()):
                    if a_id in seen:
                        dup_mask[i] = True
                    else:
                        seen.add(a_id)
                if dup_mask.any():
                    z_sp = torch.empty_like(self.actor.theta).normal_(0.0, 1.0, generator=self.gen)
                    raw_sp = self.actor_opt.apply_sigma_sqrt(z_sp, posterior_scale=True)
                    delta_sp = self._calibrate_actor_delta_jvp(probe_obs_norm, raw_sp, self.args.macro_split_logit_rms)
                    self.actor.theta.copy_(torch.where(dup_mask[:, None], self.actor.theta + delta_sp, self.actor.theta))
            self.resample_thompson_slots(probe_obs_norm)

        return {
            "ess": info["ess"],
            "resampled": did_res.float(),
            "func_dist": info["func_dist"],
            "ancestors": anc,
        }

    def snapshot_eval_cpu(self, obs_norm: GPURunningObsNorm, particle_indices: list[int]) -> dict:
        idx = torch.tensor(particle_indices, device=self.device, dtype=torch.long)
        mean_cpu, inv_std_cpu = obs_norm.snapshot_cpu()
        return {
            "actor_theta": self.actor.theta.index_select(0, idx).detach().cpu().clone(),
            "actor_masses": [m.index_select(0, idx).detach().cpu().clone() for m in self.actor.masses],
            "obs_mean": mean_cpu,
            "obs_inv_std": inv_std_cpu,
            "obs_clip": self.args.obs_clip,
        }


def _capture_graph(fn, state_tensors: list[torch.Tensor], warmup: int = 3) -> torch.cuda.CUDAGraph:
    """Proven repo manual CUDAGraph capture: warmup on private stream, restore state+RNG, capture."""
    device = torch.cuda.current_device()
    rng_saved = torch.cuda.get_rng_state(device)
    backups = [t.clone() for t in state_tensors]

    caller = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    caller.wait_stream(stream)
    torch.cuda.synchronize()

    # Restore exact pre-warmup state & RNG before capture
    for dst, src in zip(state_tensors, backups):
        dst.copy_(src)
    torch.cuda.set_rng_state(rng_saved, device)

    g = torch.cuda.CUDAGraph()
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        with torch.cuda.graph(g, stream=stream):
            fn()
    caller.wait_stream(stream)
    torch.cuda.synchronize()

    # Restore again so capture side-effects don't pollute step 0
    for dst, src in zip(state_tensors, backups):
        dst.copy_(src)
    torch.cuda.set_rng_state(rng_saved, device)
    return g


@torch.no_grad()
def evaluate_native_mujoco(
    args: Args, snap: dict, episodes_per_policy: int, seed_base: int = 10_000
) -> np.ndarray:
    K = snap["actor_theta"].shape[0]
    total_envs = K * episodes_per_policy
    act_cpu = DyadicWavePCNet(
        K, 17, args.hidden_dim, 6,
        num_hidden=args.num_hidden, num_modules=args.num_modules,
        tanh_out=True, device="cpu", dtype=torch.float32,
    )
    act_cpu.theta.copy_(snap["actor_theta"])
    for md, ms in zip(act_cpu.masses, snap["actor_masses"]):
        md.copy_(ms)
    obs_mean, obs_inv_std, obs_clip = snap["obs_mean"], snap["obs_inv_std"], snap["obs_clip"]

    env = make_mujoco_vector_env(args.env_id, total_envs, num_threads=args.eval_threads, max_episode_steps=1001)
    try:
        obs_np, _ = env.reset(seed=seed_base)
        returns = np.zeros(total_envs, dtype=np.float64)
        for _ in range(1000):
            obs_t = torch.from_numpy(np.asarray(obs_np, dtype=np.float32))
            obs_n = ((obs_t - obs_mean) * obs_inv_std).clamp(-obs_clip, obs_clip).view(K, episodes_per_policy, 17)
            act = act_cpu.forward(obs_n).reshape(total_envs, 6).numpy()
            obs_np, rew, _, _, _ = env.step(act)
            returns += rew
        return returns.reshape(K, episodes_per_policy)
    finally:
        env.close()


@torch.no_grad()
def paired_gpu_vs_native_audit(
    args: Args, agent: WFRBAMDPAgentV3, obs_norm: GPURunningObsNorm, best_idx: int, n_episodes: int = 16
) -> dict[str, float]:
    with gym.make(args.env_id) as ref:
        gpu_env = HalfCheetahVector(ref.unwrapped.model, n_episodes, dtype=torch.float32, seed=999)
        qpos_list, qvel_list = [], []
        native_env = make_mujoco_vector_env(
            args.env_id, n_episodes, num_threads=min(args.eval_threads, n_episodes), max_episode_steps=1001
        )
        try:
            obs_np, _ = native_env.reset(seed=20_000)
            for i in range(n_episodes):
                sub = native_env.envs[i].unwrapped
                qpos_list.append(sub.data.qpos.copy())
                qvel_list.append(sub.data.qvel.copy())

            init_state = np.zeros((n_episodes, 27), dtype=np.float32)
            init_state[:, :9] = np.stack(qpos_list)
            init_state[:, 9:18] = np.stack(qvel_list)
            gpu_env.state.copy_(torch.from_numpy(init_state).to(agent.device))
            gpu_env.ages.zero_()
            gpu_env.obs.copy_(gpu_env.state[:, 1:18])

            idx_t = torch.tensor([best_idx], device=agent.device, dtype=torch.long)
            act_1 = DyadicWavePCNet(
                1, 17, args.hidden_dim, 6,
                num_hidden=args.num_hidden, num_modules=args.num_modules,
                tanh_out=True, device=agent.device,
            )
            act_1.theta.copy_(agent.actor.theta.index_select(0, idx_t))
            for md, ms in zip(act_1.masses, agent.actor.masses):
                md.copy_(ms.index_select(0, idx_t))

            gpu_ret = torch.zeros((n_episodes,), device=agent.device, dtype=torch.float64)
            for _ in range(1000):
                on = obs_norm.normalize(gpu_env.obs).unsqueeze(0)
                a = act_1.forward(on).squeeze(0).contiguous()
                _, r, _, _ = gpu_env.step(a)
                gpu_ret.add_(r.double())

            snap = agent.snapshot_eval_cpu(obs_norm, [best_idx])
            obs_mean, obs_inv_std, obs_clip = snap["obs_mean"], snap["obs_inv_std"], snap["obs_clip"]
            act_c = DyadicWavePCNet(
                1, 17, args.hidden_dim, 6,
                num_hidden=args.num_hidden, num_modules=args.num_modules,
                tanh_out=True, device="cpu",
            )
            act_c.theta.copy_(snap["actor_theta"])
            for md, ms in zip(act_c.masses, snap["actor_masses"]):
                md.copy_(ms)

            nat_ret = np.zeros(n_episodes, dtype=np.float64)
            for _ in range(1000):
                on = ((torch.from_numpy(np.asarray(obs_np, dtype=np.float32)) - obs_mean) * obs_inv_std).clamp(
                    -obs_clip, obs_clip
                ).unsqueeze(0)
                a = act_c.forward(on).squeeze(0).numpy()
                obs_np, r, _, _, _ = native_env.step(a)
                nat_ret += r

            gpu_np = gpu_ret.cpu().numpy()
            delta = gpu_np - nat_ret
            return {
                "gpu_mean": float(gpu_np.mean()),
                "native_mean": float(nat_ret.mean()),
                "gpu_minus_native": float(delta.mean()),
                "gpu_minus_native_se": float(delta.std(ddof=1) / math.sqrt(n_episodes)),
            }
        finally:
            native_env.close()


def main():
    args = tyro.cli(Args)
    assert args.envs_per_particle % args.thompson_groups == 0
    total_pairs_per_chunk = (args.rollout_chunk * args.updates_per_env_step) // 2
    assert (args.rollout_chunk * args.updates_per_env_step) % 2 == 0
    assert total_pairs_per_chunk % args.pairs_per_graph == 0, "pairs per chunk must be divisible by pairs_per_graph"
    replays_per_chunk = total_pairs_per_chunk // args.pairs_per_graph
    updates_per_replay = 2 * args.pairs_per_graph

    configure_runtime()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda")
    P = args.num_particles
    E_per = args.envs_per_particle
    G = args.thompson_groups
    E_g = E_per // G
    num_envs = P * E_per

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    log_dir = Path("runs") / run_name
    writer = SummaryWriter(str(log_dir))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()),
    )
    print(
        f"[start] {run_name} | device={torch.cuda.get_device_name()} | "
        f"P={P}x{E_per}={num_envs} | U={args.updates_per_env_step} (replays={replays_per_chunk}x{updates_per_replay}u) | "
        f"K={args.woodbury_rank} sym_sqrt={args.use_sqrt_precond} tau={args.vfe_tau} | "
        f"micro={args.micro_wfr} macro={args.macro_wfr} ts={args.ts_enabled} adam={args.use_adam} cg={args.use_cudagraph}",
        flush=True,
    )

    with gym.make(args.env_id) as ref:
        gpu_env = HalfCheetahVector(ref.unwrapped.model, num_envs, dtype=torch.float32, seed=args.seed)

    obs_norm = GPURunningObsNorm(17, clip=args.obs_clip, device=device)
    replay = CUDAGraphRingBuffer(args.buffer_size, num_envs, 17, 6, device=device)
    agent = WFRBAMDPAgentV3(args, obs_dim=17, act_dim=6, device=device)
    rollout_gen = torch.Generator(device=device).manual_seed(args.seed + 7)

    # Persistent static buffers for manual CUDAGraph rollout
    obs_t_buf = torch.empty((num_envs, 17), device=device, dtype=torch.float32)
    act_buf = torch.empty((num_envs, 6), device=device, dtype=torch.float32)
    ep_ret = torch.zeros((P, G, E_g), device=device, dtype=torch.float32)
    particle_group_ret = torch.zeros((P, G), device=device, dtype=torch.float32)
    particle_group_eps = torch.zeros((P, G), device=device, dtype=torch.float32)
    total_micro_births = torch.zeros((), device=device, dtype=torch.float32)

    global_step = 0
    vec_steps = 0
    next_macro_step = args.macro_interval_steps
    next_ggn_update = 0
    t_start = time.perf_counter()
    t_env = 0.0
    t_upd = 0.0
    t_ggn = 0.0

    # =========================================================================
    # Phase 1: Random Warmup + Initial sigma_y + Initial GGN + Multi-Temp TS
    # =========================================================================
    warmup_vec_steps = max(1, (args.learning_starts + num_envs - 1) // num_envs)
    with torch.no_grad():
        for _ in range(warmup_vec_steps):
            obs_t_buf.copy_(gpu_env.obs)
            obs_norm.update(obs_t_buf)
            act_buf.uniform_(-1.0, 1.0, generator=rollout_gen)
            obs_next_raw, rew, trunc, terminal = gpu_env.step(act_buf)
            true_next = torch.where(trunc[:, None], terminal, obs_next_raw)
            replay.add_batch(obs_t_buf, act_buf, rew, true_next)
            ep_ret.add_(rew.view(P, G, E_g))
            ep_ret.masked_fill_(trunc.view(P, G, E_g), 0.0)
            global_step += num_envs
            vec_steps += 1

        ob0, ac0, rw0, nob0 = replay.sample_eager(P, args.batch_size)
        s0, sn0 = obs_norm.normalize(ob0), obs_norm.normalize(nob0)
        agent.init_sigma_y_from_batch(s0, ac0, rw0, sn0)
        agent.refresh_ggn_and_micro_wfr(s0, ac0, rw0, sn0)
        next_ggn_update = args.ggn_freq
        probe_ob, _, _, _ = replay.sample_eager(1, 64)
        agent.resample_thompson_slots(obs_norm.normalize(probe_ob.squeeze(0)))

    # =========================================================================
    # Phase 1.5: Compile (triton.cudagraphs=False) & Capture Manual CUDAGraphs!
    # =========================================================================
    def _rollout_actor_step(obs_raw: torch.Tensor) -> None:
        obs_norm.update(obs_raw)
        on = obs_norm.normalize(obs_raw).view(P * G, E_g, 17)
        a_pg = agent._rollout_actor.forward(on).view(P, G, E_g, 6)
        noise = torch.randn_like(a_pg) * agent.slot_noise_std
        act_buf.copy_((a_pg + noise).clamp(-1.0, 1.0).reshape(num_envs, 6))

    def _rollout_post_step(obs_next_raw: torch.Tensor, rew: torch.Tensor, trunc: torch.Tensor, terminal: torch.Tensor) -> None:
        true_next = torch.where(trunc[:, None], terminal, obs_next_raw)
        replay.add_batch(obs_t_buf, act_buf, rew, true_next)
        r_pge = rew.view(P, G, E_g)
        tr_pge = trunc.view(P, G, E_g)
        ep_ret.add_(r_pge)
        tr_f = tr_pge.float()
        done_counts = tr_f.sum(dim=-1)  # (P, G)
        done_sums = (ep_ret * tr_f).sum(dim=-1)
        has_done = done_counts > 0
        batch_mean = done_sums / done_counts.clamp(min=1.0)
        first = (particle_group_eps == 0) & has_done
        particle_group_ret.copy_(
            torch.where(first, batch_mean, torch.where(has_done, 0.5 * particle_group_ret + 0.5 * batch_mean, particle_group_ret))
        )
        particle_group_eps.add_(done_counts)
        ep_ret.masked_fill_(tr_pge, 0.0)

    def _update_pair_fn() -> None:
        agent.update_pair_graph_body(replay, obs_norm)

    if args.compile:
        _rollout_actor_compiled = torch.compile(_rollout_actor_step, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        _rollout_post_compiled = torch.compile(_rollout_post_step, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        _update_pair_compiled = torch.compile(_update_pair_fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    else:
        _rollout_actor_compiled = _rollout_actor_step
        _rollout_post_compiled = _rollout_post_step
        _update_pair_compiled = _update_pair_fn

    def _rollout_chunk_body() -> None:
        for _ in range(args.rollout_chunk):
            obs_t_buf.copy_(gpu_env.obs)
            _rollout_actor_compiled(obs_t_buf)
            obs_next_raw, rew, trunc, terminal = gpu_env.step(act_buf)
            _rollout_post_compiled(obs_next_raw, rew, trunc, terminal)

    def _update_block_body() -> None:
        for _ in range(args.pairs_per_graph):
            _update_pair_compiled()

    rollout_graph: Optional[torch.cuda.CUDAGraph] = None
    update_graph: Optional[torch.cuda.CUDAGraph] = None
    if args.use_cudagraph:
        t_cap = time.perf_counter()
        rollout_state = [
            gpu_env.state, gpu_env.ages, gpu_env.obs, gpu_env.reward, gpu_env.truncated, gpu_env.terminal,
            obs_norm.mean, obs_norm.var, obs_norm.count,
            replay.slot_ptr, replay.size_t,
            obs_t_buf, act_buf, ep_ret, particle_group_ret, particle_group_eps,
        ]
        # Note: replay ring slots overwritten during warmup are harmless since size_t/slot_ptr are restored!
        rollout_graph = _capture_graph(_rollout_chunk_body, rollout_state, warmup=3)

        update_state = [
            agent.critic.theta, agent.critic_targ.theta, agent.actor.theta, agent.actor_targ.theta,
            agent._rollout_actor.theta, agent.sigma_y_sq,
            agent.critic_opt.m, agent.actor_opt.m,
            agent.log_critic_loss, agent.log_actor_q, agent.log_critic_kl, agent.log_actor_kl,
            *agent.critic_targ.masses, *agent.actor_targ.masses, *agent._rollout_actor.masses,
        ]
        if args.use_adam:
            update_state.extend([
                agent.critic_opt.v, agent.critic_opt.beta1_pow, agent.critic_opt.beta2_pow,
                agent.actor_opt.v, agent.actor_opt.beta1_pow, agent.actor_opt.beta2_pow,
            ])
        else:
            update_state.extend([
                agent.critic_opt.mu0, agent.actor_opt.mu0, agent.crit_b1_pow, agent.act_b1_pow,
            ])
        update_graph = _capture_graph(_update_block_body, update_state, warmup=3)
        print(f"[graphs captured] in {time.perf_counter() - t_cap:.2f}s (zero mutated-input skips!)", flush=True)

    # =========================================================================
    # Phase 2: Main Training Loop (Pure CUDAGraph Replays, Zero Hot-Loop Syncs!)
    # =========================================================================
    loop_idx = 0
    macro_resamples = 0
    chunk_env_steps = args.rollout_chunk * num_envs

    with torch.no_grad():
        while global_step < args.total_timesteps:
            loop_idx += 1

            # --- 1. Rollout Chunk (1 CUDAGraph replay = 4 GPU env steps) ---
            t0 = time.perf_counter()
            if rollout_graph is not None:
                rollout_graph.replay()
            else:
                _rollout_chunk_body()
            global_step += chunk_env_steps
            prev_ep_bucket = vec_steps // 1000
            vec_steps += args.rollout_chunk
            if (vec_steps // 1000) > prev_ep_bucket:
                probe_ob, _, _, _ = replay.sample_eager(1, 64)
                agent.resample_thompson_slots(obs_norm.normalize(probe_ob.squeeze(0)))
            t_env += time.perf_counter() - t0

            # --- 2. Update Chunk (replays_per_chunk x update_block_graph = 4*U critic updates) ---
            t1 = time.perf_counter()
            for _ in range(replays_per_chunk):
                if update_graph is not None:
                    update_graph.replay()
                else:
                    _update_block_body()
                agent.total_updates += updates_per_replay
                if agent.total_updates >= next_ggn_update:
                    next_ggn_update = agent.total_updates + args.ggn_freq
                    tg0 = time.perf_counter()
                    ob_g, ac_g, rw_g, nob_g = replay.sample_eager(P, args.batch_size)
                    births = agent.refresh_ggn_and_micro_wfr(
                        obs_norm.normalize(ob_g), ac_g, rw_g, obs_norm.normalize(nob_g)
                    )
                    total_micro_births.add_(births)
                    t_ggn += time.perf_counter() - tg0
            t_upd += time.perf_counter() - t1

            # --- 3. Macro-WFR Particle Swarm Selection (every 1000 vec steps) ---
            if vec_steps >= next_macro_step:
                next_macro_step = vec_steps + args.macro_interval_steps
                if bool((particle_group_eps[:, 0] > 0).all().item()):
                    probe_ob, _, _, _ = replay.sample_eager(1, 128)
                    probe_sn = obs_norm.normalize(probe_ob.squeeze(0))
                    mw_info = agent.maybe_macro_wfr(particle_group_ret, probe_sn)
                    if mw_info["resampled"].item() > 0.5:
                        macro_resamples += 1
                        particle_group_ret.copy_(particle_group_ret.index_select(0, mw_info["ancestors"]))
                    writer.add_scalar("wfr/macro_ess", mw_info["ess"].item(), global_step)
                    writer.add_scalar("wfr/macro_func_dist", mw_info["func_dist"].item(), global_step)
                    writer.add_scalar("wfr/macro_resamples", macro_resamples, global_step)

            # --- 4. Periodic Logging ---
            if loop_idx % args.log_interval_loops == 0 or global_step >= args.total_timesteps:
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t_start
                sps = global_step / max(elapsed, 1e-6)
                has_eps = bool((particle_group_eps[:, 0] > 0).any().item())
                best_p_ret = float(particle_group_ret[:, 0].max().item()) if has_eps else 0.0
                mean_p_ret = float(particle_group_ret[:, 0].mean().item()) if has_eps else 0.0
                best_ts_ret = float(particle_group_ret.max().item()) if has_eps else 0.0
                births_val = float(total_micro_births.item())

                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("charts/gpu_best_particle_return", best_p_ret, global_step)
                writer.add_scalar("charts/gpu_pop_mean_return", mean_p_ret, global_step)
                writer.add_scalar("charts/gpu_best_ts_return", best_ts_ret, global_step)
                writer.add_scalar("charts/episodic_return", best_p_ret, global_step)
                writer.add_scalar("losses/critic_loss", agent.log_critic_loss.item(), global_step)
                writer.add_scalar("losses/actor_q", agent.log_actor_q.item(), global_step)
                writer.add_scalar("vfe/critic_kl", agent.log_critic_kl.item(), global_step)
                writer.add_scalar("vfe/actor_kl", agent.log_actor_kl.item(), global_step)
                writer.add_scalar("vfe/sigma_y_mean", float(agent.sigma_y_sq.sqrt().mean().item()), global_step)
                writer.add_scalar("wfr/micro_births_total", births_val, global_step)
                writer.add_scalar("timing/env_s", t_env, global_step)
                writer.add_scalar("timing/update_s", t_upd, global_step)
                writer.add_scalar("timing/ggn_s", t_ggn, global_step)

                print(
                    f"step={global_step:>8d} | sps={sps:>8.0f} | wall={elapsed:>5.1f}s (env={t_env:.1f}s upd={t_upd:.1f}s ggn={t_ggn:.1f}s) | "
                    f"best={best_p_ret:>7.1f} pop={mean_p_ret:>7.1f} ts_max={best_ts_ret:>7.1f} | "
                    f"q={agent.log_actor_q.item():>7.1f} sig_y={agent.sigma_y_sq.sqrt().mean().item():>5.2f} "
                    f"kl_c={agent.log_critic_kl.item():.2e} kl_a={agent.log_actor_kl.item():.2e} "
                    f"b={int(births_val)} res={macro_resamples}",
                    flush=True,
                )

    torch.cuda.synchronize()
    train_wall = time.perf_counter() - t_start

    # =========================================================================
    # Phase 3: Mandatory Native CPU MuJoCo 2.3.3 Validation + Paired Audit
    # =========================================================================
    t_eval = time.perf_counter()
    best_idx = int(particle_group_ret[:, 0].argmax().item()) if bool((particle_group_eps[:, 0] > 0).any().item()) else 0
    snap_best = agent.snapshot_eval_cpu(obs_norm, [best_idx])
    native_best = evaluate_native_mujoco(args, snap_best, episodes_per_policy=args.eval_episodes, seed_base=10_000)[0]

    snap_pop = agent.snapshot_eval_cpu(obs_norm, list(range(P)))
    eps_per_p = max(2, args.eval_episodes // P)
    native_pop = evaluate_native_mujoco(args, snap_pop, episodes_per_policy=eps_per_p, seed_base=15_000)
    native_pop_means = native_pop.mean(axis=1)

    audit = paired_gpu_vs_native_audit(args, agent, obs_norm, best_idx, n_episodes=args.paired_audit_episodes)
    eval_wall = time.perf_counter() - t_eval

    summary = {
        "exp_name": args.exp_name,
        "seed": args.seed,
        "total_timesteps": global_step,
        "total_updates_per_particle": agent.total_updates,
        "train_wall_s": round(train_wall, 3),
        "train_sps": round(global_step / max(train_wall, 1e-6), 1),
        "eval_wall_s": round(eval_wall, 3),
        "env_s": round(t_env, 3),
        "update_s": round(t_upd, 3),
        "ggn_s": round(t_ggn, 3),
        "best_particle_idx": best_idx,
        "native_best_mean": float(native_best.mean()),
        "native_best_std": float(native_best.std(ddof=1)),
        "native_best_min": float(native_best.min()),
        "native_best_max": float(native_best.max()),
        "native_pop_mean": float(native_pop_means.mean()),
        "native_pop_max": float(native_pop_means.max()),
        "native_pop_min": float(native_pop_means.min()),
        "paired_audit": audit,
        "macro_resamples": macro_resamples,
        "micro_births_total": int(total_micro_births.item()),
        "woodbury_rank": args.woodbury_rank,
        "use_sqrt_precond": args.use_sqrt_precond,
        "vfe_tau": args.vfe_tau,
        "micro_wfr": args.micro_wfr,
        "macro_wfr": args.macro_wfr,
        "ts_enabled": args.ts_enabled,
        "use_adam": args.use_adam,
    }
    writer.add_scalar("eval/native_best_return", summary["native_best_mean"], global_step)
    writer.add_scalar("eval/native_pop_mean", summary["native_pop_mean"], global_step)
    writer.add_scalar("eval/native_pop_max", summary["native_pop_max"], global_step)
    writer.add_scalar("eval/gpu_minus_native_delta", audit["gpu_minus_native"], global_step)
    writer.flush()
    writer.close()

    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[FINAL NATIVE MUJOCO 2.3.3] {args.exp_name} | "
        f"best={summary['native_best_mean']:.1f} +/- {summary['native_best_std']:.1f} "
        f"(pop_mean={summary['native_pop_mean']:.1f}, pop_max={summary['native_pop_max']:.1f}) | "
        f"paired_delta={audit['gpu_minus_native']:+.1f} +/- {audit['gpu_minus_native_se']:.1f} | "
        f"train={train_wall:.1f}s ({summary['train_sps']:.0f} SPS) eval={eval_wall:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
