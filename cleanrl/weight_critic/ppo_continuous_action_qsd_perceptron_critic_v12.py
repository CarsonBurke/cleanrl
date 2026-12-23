# QSD Bayesian Per-Weight Readout v12:
# 64x64 Pure Weight-Sampled ZsActor + Exact Fisher-Metric Gauss-Newton zs_distill +
# Precision-Linear Self-Braking Variance + sigma0-Scaled Nullspace-Safe Trunk/M0 Damping.
#
# Built directly on v11 (which hit 16,798 live / 16,902 det @ 8M on HalfCheetah-v4 state-only 64x64
# with 1x UTD, beating every 64x64 action-noise baseline in the repo without ZsActor).
# Key algorithmic innovations in v12 (each verified by red-team math & checkpoint benchmarks):
# 1. Pure Weight-Sampled ZsActor: injects frozen SALE dynamics latent zs = actor_encoder.zs(x) (256D)
#    at Layer 2 (joint = [h1, zs] in R^{320} -> h2 in R^{64} -> Bayesian Readout W_3), keeping
#    100% pure weight-sampled exploration (zero action noise, zero IndexHead MLP, 64x64 hidden width).
# 2. Balanced Block-Orthogonal W_2 Init: W2_h = orth(gain=1.0), W2_z = orth(gain=0.45) eliminates
#    raw ZsActor's 22.4:1 zs:h1 variance imbalance at width=64 (keeping E[h2^2] ~ 0.31, e_feat=0.30,
#    v_sd(0) ~ 0.50, and cutting iter-2 encoder shock 12x).
# 3. Exact Fisher-Metric Gauss-Newton zs_distill (`gn_logv`): Gaussian forward KL is non-convex in
#    (m, log v) whenever R^2 > v (naive -grad KL_fwd stalls 50-1150x and inflates variance). Solving
#    (F_joint + D) d = J_f^T M(phi) (f_old - f) for f=(m, log v, d) with sigma0-scaled d_trunk and
#    strict FP64 forward-KL backtracking drops KL 1.08 -> 0.0007 in 3 steps with zero sigma0 drift.
# 4. FP64 Rank-Deficient A_2 (321x321) + Pure Post-Distill HindsightTrust + Strict IEEE-FP32 zs/law:
#    computes A_2 in FP64 + symmetrized (handles 206/321 near-nullspace eigs cleanly), runs all
#    actor_encoder.zs & forward_law inside exact_fp32_matmul(), and records pure post-distill deltas
#    in HindsightTrust so ef/eh === 4.00 with zero distill bias.
#
# Hypothesis: adding SALE dynamics features zs with exact Gauss-Newton distillation lifts pure
# weight-sampled 64x64 HalfCheetah-v4 cleanly past the 256-wide action-noise SOTA (17,254) to 17.5k-18.5k+.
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

from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v3 import (
    ActivationSALEEncoder,
    TrackingPooledObsNorm,
    compute_mc_returns_np,
    make_training_env,
    raw_transition_observations,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import (
    PackedEnsembleCriticV6,
    exact_fp32_matmul,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v8 import (
    SimpleRecencyLAPBufferV8,
    exact_behavior_kl_from_mean_fp64,
    exact_joint_sphere_kl_fp64,
    helmert_basis,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v9 import (
    PureSALECriticTrainerV9,
    squash_np,
    squash_torch,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v10 import (
    ExactQSDHindsightTrustV10,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v11 import (
    Args as V11Args,
)

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
ERF_SCALE = math.sqrt(math.pi) * 0.5


@dataclass
class Args(V11Args):
    exp_name: str = os.path.basename(__file__)[:-3]
    # ZsActor + Exact Gauss-Newton zs_distill parameters (matched to qsd_fast_ens_v7)
    zs_snapshot: Literal["distill", "frozen_init"] = "distill"
    """distill: sync actor_encoder to fixed_encoder via Fisher-metric GN distillation; frozen_init: ablation"""
    zs_distill_budget: float = 0.008
    """base distill KL budget at actor_kl_target=0.03 (scales proportionally with hindsight.radius)"""
    zs_distill_max_kl: float = 5.0
    """skip tau if initial switch KL exceeds this threshold"""
    zs_distill_steps: int = 3
    """max Fisher-metric Gauss-Newton distillation steps per tau"""
    zs_distill_cg_iterations: int = 20
    """PCG iterations per distillation step"""
    zs_polyak_taus: bool = True
    """try tau in (1.0, 0.5, 0.25, 0.125, 0.0625) before falling back"""
    w2_h_init_gain: float = 1.0
    """orthogonal init gain for h1 slice of W2 (64x64) to balance 50/50 with zs"""
    w2_z_init_gain: float = 0.45
    """orthogonal init gain for zs slice of W2 (64x256) to prevent width=64 saturation"""


class ExactQSDHindsightTrustV12(ExactQSDHindsightTrustV10):
    """ExactQSDHindsightTrustV10 with proportional zs_distill_budget scaling (qsd_fast_ens_v7 parity)."""

    def __init__(self, args: Args):
        super().__init__(args)
        self.base_distill_ratio = float(args.zs_distill_budget) / max(float(args.actor_kl_target), 1e-8)

    @property
    def distill_budget(self) -> float:
        return self.base_distill_ratio * self.radius


class BayesianZsReadoutLayoutV12:
    """Flat parameter layout for phi = (w1, b1, w2=[w2_h, w2_z], b2, m0, theta_p, theta_r, [delta])."""

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int,
        zs_dim: int,
        action_dim: int,
        heads: int,
        indexed: bool,
        device: torch.device,
    ):
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.zs_dim = int(zs_dim)
        self.joint_dim = self.hidden_dim + self.zs_dim
        self.action_dim = int(action_dim)
        self.heads = int(heads)
        self.k_orth = heads - 1
        self.indexed = bool(indexed)
        self.h_aug_dim = self.hidden_dim + 1
        self.device = device

        specs = [
            ("w1", (self.hidden_dim, self.state_dim)),
            ("b1", (self.hidden_dim,)),
            ("w2", (self.hidden_dim, self.joint_dim)),
            ("b2", (self.hidden_dim,)),
            ("m0", (self.action_dim, self.h_aug_dim)),
            ("theta_p", (self.action_dim,)),
            ("theta_r", (self.action_dim, self.h_aug_dim)),
        ]
        if self.indexed:
            specs.append(("delta", (self.k_orth, self.action_dim, self.h_aug_dim)))

        self.names = tuple(s[0] for s in specs)
        self.shapes = tuple(s[1] for s in specs)
        slices = []
        off = 0
        for _, shape in specs:
            sz = int(math.prod(shape))
            slices.append(slice(off, off + sz))
            off += sz
        self.slices = tuple(slices)
        self.param_dim = off
        (
            self.w1_sl,
            self.b1_sl,
            self.w2_sl,
            self.b2_sl,
            self.m0_sl,
            self.tp_sl,
            self.tr_sl,
        ) = self.slices[:7]
        self.delta_sl = self.slices[7] if self.indexed else slice(off, off)
        self.helmert_Q = helmert_basis(heads, device)

    def split(self, phi: torch.Tensor):
        h, s, j, a = self.hidden_dim, self.state_dim, self.joint_dim, self.action_dim
        w1 = phi[self.w1_sl].view(h, s)
        b1 = phi[self.b1_sl]
        w2 = phi[self.w2_sl].view(h, j)
        b2 = phi[self.b2_sl]
        m0 = phi[self.m0_sl].view(a, h + 1)
        tp = phi[self.tp_sl]
        tr = phi[self.tr_sl].view(a, h + 1)
        delta = phi[self.delta_sl].view(self.k_orth, a, h + 1) if self.indexed else None
        return w1, b1, w2, b2, m0, tp, tr, delta

    def pack(self, w1, b1, w2, b2, m0, tp, tr, delta=None) -> torch.Tensor:
        parts = [
            w1.reshape(-1),
            b1.reshape(-1),
            w2.reshape(-1),
            b2.reshape(-1),
            m0.reshape(-1),
            tp.reshape(-1),
            tr.reshape(-1),
        ]
        if self.indexed:
            parts.append(delta.reshape(-1))
        return torch.cat(parts, dim=0)

    def init_phi(self, args: Args, device: torch.device) -> torch.Tensor:
        h, s, z, a = self.hidden_dim, self.state_dim, self.zs_dim, self.action_dim
        w1 = torch.empty(h, s, dtype=torch.float32, device=device)
        nn.init.orthogonal_(w1, gain=math.sqrt(2.0))
        b1 = torch.zeros(h, dtype=torch.float32, device=device)

        # Balanced block-orthogonal W2 init: equal pre-activation variance from h1 (64) and zs (256)
        w2_h = torch.empty(h, h, dtype=torch.float32, device=device)
        nn.init.orthogonal_(w2_h, gain=float(args.w2_h_init_gain))
        w2_z = torch.empty(h, z, dtype=torch.float32, device=device)
        nn.init.orthogonal_(w2_z, gain=float(args.w2_z_init_gain))
        w2 = torch.cat((w2_h, w2_z), dim=1).contiguous()
        b2 = torch.zeros(h, dtype=torch.float32, device=device)

        m0 = torch.zeros(a, h + 1, dtype=torch.float32, device=device)
        tp = torch.zeros(a, dtype=torch.float32, device=device)
        tr = torch.zeros(a, h + 1, dtype=torch.float32, device=device)
        bf = min(max(float(args.init_bias_alpha_frac), 1e-4), 1.0 - 1e-4)
        tr[:, -1].fill_(math.log((bf * float(h)) / (1.0 - bf)))
        delta = torch.zeros(self.k_orth, a, h + 1, dtype=torch.float32, device=device) if self.indexed else None
        return self.pack(w1, b1, w2, b2, m0, tp, tr, delta)


class BayesianZsReadoutAgentV12(nn.Module):
    """64x64 Pure Weight-Sampled ZsActor + K=8 QSD SALE Critic."""

    def __init__(self, envs, args: Args, device: torch.device):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("BayesianZsReadoutAgentV12 requires a Box action space")
        low = np.asarray(space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(space.high, dtype=np.float32).reshape(-1)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("action bounds must be finite and strictly ordered")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.state_dim = int(np.prod(envs.single_observation_space.shape))
        self.zs_dim = int(args.zs_dim)
        self.ensemble_heads = int(args.ensemble_heads)
        self.indexed = bool(args.indexed)
        self.squash = args.squash
        self.var_mode = args.var_mode
        self.init_v0 = float(args.init_v0)
        self.init_s0 = float(args.init_s0)
        self.rho_min = float(args.rho_min)
        self.e_feat = float(args.e_feat)

        self.layout = BayesianZsReadoutLayoutV12(
            self.state_dim,
            args.actor_hidden_dim,
            self.zs_dim,
            self.action_dim,
            self.ensemble_heads,
            self.indexed,
            device,
        )

        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_mid", 0.5 * (self.action_low + self.action_high))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))
        e_vec = torch.full((args.actor_hidden_dim + 1,), self.e_feat, dtype=torch.float32, device=device)
        e_vec[-1] = 1.0
        self.register_buffer("e_vec", e_vec)
        self.register_buffer("inv_e_vec", 1.0 / e_vec)
        self.register_buffer("phi", self.layout.init_phi(args, device))

        self.encoder = ActivationSALEEncoder(
            self.state_dim, self.action_dim, self.action_dim, args.zs_dim, args.hidden_dim
        ).to(device)
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)
        # Dedicated frozen actor encoder updated ONLY through _distill_switch (never in enc_optimizer)
        self.actor_encoder = copy.deepcopy(self.encoder).requires_grad_(False)

        self.critic = PackedEnsembleCriticV6(
            args.ensemble_heads,
            self.state_dim,
            self.action_dim,
            args.zs_dim,
            args.hidden_dim,
            args.prior_coef,
            args.prior_width,
            args.seed,
        ).to(device)
        self.critic.td_ms.zero_()
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)

    def variance_weights(self, tp: torch.Tensor, tr: torch.Tensor):
        p = 1.0 + F.softplus(tp)
        sig_p = torch.sigmoid(tp)
        if self.var_mode == "prec_linear":
            sigma0_sq_1d = self.init_v0 / p
            sigma0 = sigma0_sq_1d.sqrt()
        else:
            sigma0 = self.init_s0 / p
            sigma0_sq_1d = sigma0.square()
        alpha = torch.softmax(tr, dim=-1)
        sigma0_sq = sigma0_sq_1d.unsqueeze(-1)
        one_m_rho = 1.0 - self.rho_min
        w_eff = sigma0_sq * (one_m_rho * alpha * self.inv_e_vec.unsqueeze(0))
        bias_add = torch.zeros_like(w_eff)
        bias_add[:, -1] = sigma0_sq_1d * self.rho_min
        w_eff = w_eff + bias_add
        return p, sig_p, sigma0, alpha, w_eff

    def c_p_from_p(self, p: torch.Tensor, sig_p: torch.Tensor) -> torch.Tensor:
        if self.var_mode == "prec_linear":
            return -0.5 * sig_p / p
        return -sig_p / p

    def forward_law(
        self,
        x: torch.Tensor,
        phi: torch.Tensor | None = None,
        zs: torch.Tensor | None = None,
    ):
        """Returns (m_out, v_out, d_orth, u_orth, S_val, h1, dh1, joint, h2, dh2, h_aug, q_feat, p, sig_p, sigma0, alpha)."""
        p_flat = self.phi if phi is None else phi
        if zs is None:
            with torch.no_grad():
                zs = self.actor_encoder.zs(x)
        w1, b1, w2, b2, m0, tp, tr, delta = self.layout.split(p_flat)
        u1 = F.linear(x, w1, b1)
        h1 = torch.tanh(u1)
        dh1 = 1.0 - h1.square()
        joint = torch.cat((h1, zs), dim=-1)
        u2 = F.linear(joint, w2, b2)
        h2 = torch.tanh(u2)
        dh2 = 1.0 - h2.square()
        ones = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
        h_aug = torch.cat((h2, ones), dim=-1)
        q_feat = h_aug.square() * self.inv_e_vec.unsqueeze(0)

        p, sig_p, sigma0, alpha, _ = self.variance_weights(tp, tr)
        q_bar = F.linear(q_feat, alpha)
        S_val = self.rho_min + (1.0 - self.rho_min) * q_bar
        v_out = (sigma0.square().unsqueeze(0) * S_val).clamp_min(1e-12)
        m_out = F.linear(h_aug, m0)

        if self.indexed and delta is not None:
            u_orth = torch.einsum("nh,rah->nra", h_aug, delta)
            d_orth = u_orth * sigma0.view(1, 1, -1)
        else:
            u_orth = None
            d_orth = None
        return m_out, v_out, d_orth, u_orth, S_val, h1, dh1, joint, h2, dh2, h_aug, q_feat, p, sig_p, sigma0, alpha

    def q_values(self, x: torch.Tensor, a_unit: torch.Tensor, *, target: bool = False) -> torch.Tensor:
        enc = self.fixed_encoder_target if target else self.fixed_encoder
        crit = self.critic_target if target else self.critic
        zs = enc.zs(x)
        zsa = enc.zsa(zs, a_unit)
        return crit(x, a_unit, zsa, zs)


class BayesianZsReadoutRolloutEngineV12:
    """Zero-GPU-sync CPU rollout engine with exact FP32 actor_encoder.zs(x) + episode-persistent readout M(z)."""

    def __init__(self, agent: BayesianZsReadoutAgentV12, args: Args, device: torch.device):
        self.agent = agent
        self.layout = agent.layout
        self.args = args
        self.device = device
        self.num_envs = args.num_envs
        self.num_steps = args.num_steps
        self.k_orth = self.layout.k_orth
        self.inv_sqrt_km1 = 1.0 / math.sqrt(float(self.k_orth))
        self.indexed = agent.indexed
        self.squash = args.squash
        self.rng = np.random.default_rng(args.seed + 101)

        self.obs_mean_np = np.zeros(agent.state_dim, dtype=np.float32)
        self.obs_std_np = np.ones(agent.state_dim, dtype=np.float32)
        self.act_mid_np = agent.action_mid.detach().cpu().numpy()
        self.act_half_np = agent.action_half.detach().cpu().numpy()

        h, s, j, a = self.layout.hidden_dim, agent.state_dim, self.layout.joint_dim, agent.action_dim
        eh, zd = args.hidden_dim, args.zs_dim
        # Pre-transposed contiguous numpy buffers for fast OpenBLAS SGEMM
        self.zs1_wt = np.empty((s, eh), dtype=np.float32)
        self.zs1_b = np.empty((eh,), dtype=np.float32)
        self.zs2_wt = np.empty((eh, eh), dtype=np.float32)
        self.zs2_b = np.empty((eh,), dtype=np.float32)
        self.zs3_wt = np.empty((eh, zd), dtype=np.float32)
        self.zs3_b = np.empty((zd,), dtype=np.float32)

        self.w1_wt = np.empty((s, h), dtype=np.float32)
        self.b1_np = np.empty((h,), dtype=np.float32)
        self.w2_wt = np.empty((j, h), dtype=np.float32)
        self.b2_np = np.empty((h,), dtype=np.float32)
        self.m0_np = np.empty((a, h + 1), dtype=np.float32)
        self.w_eff_np = np.empty((a, h + 1), dtype=np.float32)
        self.delta_scaled_np = np.zeros((self.k_orth, a, h + 1), dtype=np.float32)

        self.z_orth_env = self._sample_sphere(self.num_envs)
        self.m_env_np = np.empty((self.num_envs, a, h + 1), dtype=np.float32)
        self._joint_buf = np.empty((self.num_envs, j), dtype=np.float32)
        self._h_aug_buf = np.ones((self.num_envs, h + 1), dtype=np.float32)

        self._a_host = torch.empty(self.num_steps, self.num_envs, a, dtype=torch.float32, pin_memory=True)
        self._a_np = self._a_host.numpy()
        self.rollout_a_unit = torch.empty(self.num_steps, self.num_envs, a, dtype=torch.float32, device=device)
        self.refresh_policy_host()

    def _sample_sphere(self, count: int) -> np.ndarray:
        u = self.rng.standard_normal((count, self.k_orth), dtype=np.float32)
        nrm = np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        return (u * (math.sqrt(float(self.k_orth)) / nrm)).astype(np.float32)

    def _rebuild_env_readouts(self, env_idx=None):
        if not self.indexed:
            if env_idx is None:
                self.m_env_np[...] = self.m0_np[None, :, :]
            else:
                self.m_env_np[env_idx] = self.m0_np[None, :, :]
            return
        if env_idx is None:
            self.m_env_np[...] = self.m0_np[None] + self.inv_sqrt_km1 * np.einsum(
                "er,rah->eah", self.z_orth_env, self.delta_scaled_np
            )
        else:
            self.m_env_np[env_idx] = self.m0_np[None] + self.inv_sqrt_km1 * np.einsum(
                "er,rah->eah", self.z_orth_env[env_idx], self.delta_scaled_np
            )

    @torch.no_grad()
    def set_obs_frame(self, mean: np.ndarray, std: np.ndarray):
        self.obs_mean_np[...] = mean
        self.obs_std_np[...] = std

    @torch.no_grad()
    def refresh_policy_host(self):
        enc = self.agent.actor_encoder
        self.zs1_wt[...] = enc.zs1.weight.detach().T.contiguous().cpu().numpy()
        self.zs1_b[...] = enc.zs1.bias.detach().cpu().numpy()
        self.zs2_wt[...] = enc.zs2.weight.detach().T.contiguous().cpu().numpy()
        self.zs2_b[...] = enc.zs2.bias.detach().cpu().numpy()
        self.zs3_wt[...] = enc.zs3.weight.detach().T.contiguous().cpu().numpy()
        self.zs3_b[...] = enc.zs3.bias.detach().cpu().numpy()

        w1, b1, w2, b2, m0, tp, tr, delta = self.layout.split(self.agent.phi)
        _, _, sigma0, _, w_eff = self.agent.variance_weights(tp, tr)
        self.w1_wt[...] = w1.detach().T.contiguous().cpu().numpy()
        self.b1_np[...] = b1.detach().cpu().numpy()
        self.w2_wt[...] = w2.detach().T.contiguous().cpu().numpy()
        self.b2_np[...] = b2.detach().cpu().numpy()
        self.m0_np[...] = m0.detach().cpu().numpy()
        self.w_eff_np[...] = w_eff.detach().cpu().numpy()
        if self.indexed and delta is not None:
            self.delta_scaled_np[...] = (delta * sigma0.view(1, -1, 1)).detach().cpu().numpy()
        self._rebuild_env_readouts()

    @torch.no_grad()
    def begin_rollout(self):
        self.refresh_policy_host()

    @staticmethod
    def _elu_np(z: np.ndarray) -> np.ndarray:
        return np.where(z > 0.0, z, np.expm1(np.minimum(z, 0.0)))

    def compute_zs_np(self, x: np.ndarray) -> np.ndarray:
        z = self._elu_np(x @ self.zs1_wt + self.zs1_b)
        z = self._elu_np(z @ self.zs2_wt + self.zs2_b)
        z = z @ self.zs3_wt + self.zs3_b
        denom = np.maximum(np.mean(np.abs(z), axis=-1, keepdims=True), 1e-8)
        return (z / denom).astype(np.float32, copy=False)

    def _forward_numpy(self, x: np.ndarray) -> np.ndarray:
        h = self.layout.hidden_dim
        h1 = np.tanh(x @ self.w1_wt + self.b1_np)
        zs = self.compute_zs_np(x)
        if x.shape[0] == self.num_envs:
            self._joint_buf[:, :h] = h1
            self._joint_buf[:, h:] = zs
            joint = self._joint_buf
        else:
            joint = np.concatenate((h1, zs), axis=-1)
        h2 = np.tanh(joint @ self.w2_wt + self.b2_np)
        if x.shape[0] == self.num_envs:
            self._h_aug_buf[:, :-1] = h2
            h_aug = self._h_aug_buf
        else:
            h_aug = np.concatenate((h2, np.ones((x.shape[0], 1), dtype=np.float32)), axis=-1)

        if self.indexed and x.shape[0] == self.num_envs:
            m = np.einsum("eah,eh->ea", self.m_env_np, h_aug)
        else:
            m = h_aug @ self.m0_np.T
        v = np.maximum((h_aug * h_aug) @ self.w_eff_np.T, 1e-12)
        eps = self.rng.standard_normal(m.shape, dtype=np.float32)
        return squash_np(m + np.sqrt(v) * eps, self.squash)

    def step_act(self, step: int, raw_obs_np: np.ndarray, prev_done_np: np.ndarray) -> np.ndarray:
        done_idx = np.flatnonzero(prev_done_np > 0.5)
        if done_idx.size > 0 and self.indexed:
            self.z_orth_env[done_idx] = self._sample_sphere(done_idx.size)
            self._rebuild_env_readouts(done_idx)
        x = np.clip((raw_obs_np - self.obs_mean_np) / self.obs_std_np, -10.0, 10.0).astype(np.float32, copy=False)
        a_unit = self._forward_numpy(x)
        self._a_np[step] = a_unit
        a_env = self.act_mid_np + self.act_half_np * a_unit
        if not np.isfinite(a_env).all():
            raise FloatingPointError("Bayesian Zs readout actor produced nonfinite actions")
        return a_env.reshape((self.num_envs,) + self.agent.action_shape).copy()

    def act_warmup(self, norm_obs_np: np.ndarray) -> np.ndarray:
        a_unit = self._forward_numpy(np.asarray(norm_obs_np, dtype=np.float32))
        a_env = self.act_mid_np + self.act_half_np * a_unit
        if not np.isfinite(a_env).all():
            raise FloatingPointError("warmup actor produced nonfinite actions")
        return a_env.reshape((self.num_envs,) + self.agent.action_shape)

    @torch.no_grad()
    def upload_rollout(self):
        self.rollout_a_unit.copy_(self._a_host, non_blocking=self.args.non_blocking_transfers)


# =============================================================================
# Compiled Zero-Sync Exact ZsActor Fisher-Vector Product Core (IEEE FP32 + FP64 VJP)
# =============================================================================
def _fvp_core_v12(
    v: torch.Tensor,
    x: torch.Tensor,
    w2_h: torch.Tensor,
    m0_w: torch.Tensor,
    alpha: torch.Tensor,
    alpha_w_scaled: torch.Tensor,
    c_p: torch.Tensor,
    joint: torch.Tensor,
    dh1: torch.Tensor,
    h2: torch.Tensor,
    dh2: torch.Tensor,
    h_aug: torch.Tensor,
    q_feat: torch.Tensor,
    inv_v: torch.Tensor,
    inv_S: torch.Tensor,
    delta_w: torch.Tensor | None,
    u_orth: torch.Tensor | None,
    *,
    w1_sl: slice,
    b1_sl: slice,
    w2_sl: slice,
    b2_sl: slice,
    m0_sl: slice,
    tp_sl: slice,
    tr_sl: slice,
    delta_sl: slice,
    hidden_dim: int,
    joint_dim: int,
    state_dim: int,
    action_dim: int,
    k_orth: int,
    one_m_rho: float,
    delta_scale: float,
    n_chunks: int,
    indexed: bool,
    freeze_theta_r: bool,
) -> torch.Tensor:
    """Zero-host-sync exact F_joint @ v in FP64 for joint = [h1, zs] (call under exact_fp32_matmul())."""
    n = x.shape[0]
    inv_n = 1.0 / float(n)
    cs = n // n_chunks
    h, j, s, a, ha = hidden_dim, joint_dim, state_dim, action_dim, hidden_dim + 1

    scale = v.abs().amax().clamp_min(1e-30)
    u32 = (v / scale).float()

    vw1 = u32[w1_sl].view(h, s)
    vb1 = u32[b1_sl]
    vw2 = u32[w2_sl].view(h, j)
    vb2 = u32[b2_sl]
    vm0 = u32[m0_sl].view(a, ha)
    vtp = u32[tp_sl]
    vtr = torch.zeros(a, ha, dtype=u32.dtype, device=u32.device) if freeze_theta_r else u32[tr_sl].view(a, ha)

    # 1. Forward JVP through deterministic stem -> joint=[h1, zs] -> h2 (d(zs)=0)
    du1 = F.linear(x, vw1, vb1)
    dh1_v = du1 * dh1
    du2 = F.linear(joint, vw2, vb2) + F.linear(dh1_v, w2_h)
    dh2_v = du2 * dh2

    # 2. Mean tangent dm0 (N, A)
    dm0 = F.linear(h_aug, vm0) + F.linear(dh2_v, m0_w)

    # 3. Log-variance tangent dlogv = dv / v (N, A)
    a_dot_vtr = (alpha * vtr).sum(dim=-1, keepdim=True)
    vtr_eff = alpha * (vtr - a_dot_vtr)
    dS_from_r = one_m_rho * F.linear(q_feat, vtr_eff)
    dS_from_h2 = F.linear(2.0 * h2 * dh2_v, alpha_w_scaled)
    dlogv = (2.0 * c_p * vtp).unsqueeze(0) + (dS_from_r + dS_from_h2) * inv_S

    # 4. Gaussian action-space Fisher metric multiply
    g_m0 = (dm0 * inv_v) * inv_n
    g_logv = (0.5 * dlogv) * inv_n
    g_S = g_logv * inv_S

    # 5. Chunked FP64 VJP accumulation
    h_aug_c = h_aug.view(n_chunks, cs, ha)
    q_feat_c = q_feat.view(n_chunks, cs, ha)
    gm0_c = g_m0.view(n_chunks, cs, a)
    gS_c = g_S.view(n_chunks, cs, a)

    out_m0 = torch.bmm(gm0_c.transpose(1, 2), h_aug_c).double().sum(dim=0)
    out_tp = (2.0 * c_p.double()) * g_logv.double().sum(dim=0)

    if freeze_theta_r:
        out_tr = torch.zeros(a, ha, dtype=torch.float64, device=v.device)
    else:
        g_vtr_eff = one_m_rho * torch.bmm(gS_c.transpose(1, 2), q_feat_c).double().sum(dim=0)
        alpha64 = alpha.double()
        alpha_g = alpha64 * g_vtr_eff
        out_tr = alpha_g - alpha64 * alpha_g.sum(dim=-1, keepdim=True)

    g_h2 = F.linear(g_m0, m0_w.T) + (2.0 * h2) * F.linear(g_S, alpha_w_scaled.T)

    if indexed and delta_w is not None and u_orth is not None:
        vdelta = u32[delta_sl].view(k_orth, a, ha)
        dd_s = (
            (c_p * vtp).view(1, 1, a) * u_orth
            + torch.einsum("nh,rah->nra", h_aug, vdelta)
            + torch.einsum("nh,rah->nra", dh2_v, delta_w)
        )
        g_u = (delta_scale * inv_n) * dd_s * inv_S.unsqueeze(1)
        gu_flat = g_u.view(n_chunks, cs, k_orth * a)
        out_delta = torch.bmm(gu_flat.transpose(1, 2), h_aug_c).double().sum(dim=0).view(k_orth, a, ha)
        out_tp = out_tp + c_p.double() * (g_u.double() * u_orth.double()).sum(dim=(0, 1))
        g_h2 = g_h2 + torch.einsum("nra,rah->nh", g_u, delta_w)
    else:
        out_delta = None

    g_u2 = g_h2 * dh2
    gu2_c = g_u2.view(n_chunks, cs, h)
    joint_c = joint.view(n_chunks, cs, j)
    out_w2 = torch.bmm(gu2_c.transpose(1, 2), joint_c).double().sum(dim=0)
    out_b2 = gu2_c.double().sum(dim=(0, 1))

    g_u1 = F.linear(g_u2, w2_h.T) * dh1
    gu1_c = g_u1.view(n_chunks, cs, h)
    x_c = x.view(n_chunks, cs, s)
    out_w1 = torch.bmm(gu1_c.transpose(1, 2), x_c).double().sum(dim=0)
    out_b1 = gu1_c.double().sum(dim=(0, 1))

    parts = [
        out_w1.reshape(-1),
        out_b1.reshape(-1),
        out_w2.reshape(-1),
        out_b2.reshape(-1),
        out_m0.reshape(-1),
        out_tp.reshape(-1),
        out_tr.reshape(-1),
    ]
    if indexed and out_delta is not None:
        parts.append(out_delta.reshape(-1))
    return torch.cat(parts, dim=0) * scale


class JointBayesianFisherOperatorV12:
    """Exact Joint Sphere Fisher + Full-B K-FAC (FP64 A2 321x321) + sigma0-Scaled Trunk Damping."""

    def __init__(
        self,
        agent: BayesianZsReadoutAgentV12,
        x: torch.Tensor,
        zs: torch.Tensor,
        phi: torch.Tensor,
        *,
        damp: float = 1e-3,
        trunk_damp_scale: bool = True,
        trunk_damp_mult: float = 1.0,
        damp_ref_sigma: float = 0.50,
        freeze_theta_r: bool = False,
        fvp_fn=None,
    ):
        self.agent = agent
        self.layout = agent.layout
        self.x = x
        self.zs = zs
        self.n = x.shape[0]
        self.device = x.device
        self.indexed = agent.indexed
        self.k_orth = self.layout.k_orth
        self.delta_scale = 0.5 / float(self.k_orth)
        self.damp = float(damp)
        self.freeze_theta_r = bool(freeze_theta_r)
        self.one_m_rho = 1.0 - agent.rho_min
        self.n_chunks = 8 if (self.n >= 64 and self.n % 8 == 0) else 1
        self._fvp_fn = _fvp_core_v12 if fvp_fn is None else fvp_fn

        with torch.no_grad(), exact_fp32_matmul():
            w1, b1, w2, b2, m0, tp, tr, delta = self.layout.split(phi)
            hdim = self.layout.hidden_dim
            self.w2 = w2
            self.w2_h = w2[:, :hdim].contiguous()
            self.m0_w = m0[:, :-1]
            self.delta_w = delta[:, :, :-1] if (self.indexed and delta is not None) else None

            (
                m_out,
                v_out,
                d_orth,
                u_orth,
                S_val,
                h1,
                dh1,
                joint,
                h2,
                dh2,
                h_aug,
                q_feat,
                p,
                sig_p,
                sigma0,
                alpha,
            ) = agent.forward_law(x, phi, zs=zs)
            self.m_out = m_out
            self.v_out = v_out
            self.d_orth = d_orth
            self.u_orth = u_orth
            self.S_val = S_val
            self.h1 = h1
            self.dh1 = dh1
            self.joint = joint.contiguous()
            self.h2 = h2
            self.dh2 = dh2
            self.h_aug = h_aug
            self.q_feat = q_feat
            self.p = p
            self.sig_p = sig_p
            self.sigma0 = sigma0
            self.alpha = alpha
            self.c_p = agent.c_p_from_p(p, sig_p)
            self.alpha_w_scaled = (self.one_m_rho * alpha[:, :-1]) * agent.inv_e_vec[:-1].unsqueeze(0)
            self.inv_v = 1.0 / v_out
            self.inv_S = 1.0 / S_val

            adim, h_aug_d = self.layout.action_dim, self.layout.h_aug_dim
            inv_n = 1.0 / float(self.n)
            eye_h = torch.eye(h_aug_d, dtype=torch.float64, device=self.device)
            eye_66 = torch.eye(h_aug_d + 1, dtype=torch.float64, device=self.device)

            if trunk_damp_scale:
                scales = (float(damp_ref_sigma) / sigma0.double().clamp_min(1e-6)).square().clamp_min(1.0)
                d_m0_vec = (self.damp * float(trunk_damp_mult)) * scales
                d_trunk = float(d_m0_vec.mean())
            else:
                d_m0_vec = torch.full((adim,), self.damp, dtype=torch.float64, device=self.device)
                d_trunk = self.damp
            d_var = self.damp
            self.d_trunk = d_trunk
            self.d_m0_vec = d_m0_vec
            self.d_var = d_var

            damp_vec = torch.full((self.layout.param_dim,), d_var, dtype=torch.float64, device=self.device)
            damp_vec[self.layout.w1_sl].fill_(d_trunk)
            damp_vec[self.layout.b1_sl].fill_(d_trunk)
            damp_vec[self.layout.w2_sl].fill_(d_trunk)
            damp_vec[self.layout.b2_sl].fill_(d_trunk)
            damp_vec[self.layout.m0_sl].copy_(d_m0_vec.unsqueeze(-1).expand(adim, h_aug_d).reshape(-1))
            self.damp_vec = damp_vec

            # 1. Exact M0 Cholesky blocks with per-joint d_m0_j
            F_m0 = torch.einsum("na,ni,nj->aij", self.inv_v, h_aug, h_aug).double() * inv_n
            F_m0 = 0.5 * (F_m0 + F_m0.transpose(-1, -2))
            self.L_m0 = torch.linalg.cholesky(F_m0 + d_m0_vec.view(adim, 1, 1) * eye_h.unsqueeze(0))

            # 2. Exact Delta Cholesky blocks with untouched d_var
            if self.indexed and u_orth is not None:
                F_d = self.delta_scale * torch.einsum("na,ni,nj->aij", self.inv_S, h_aug, h_aug).double() * inv_n
                F_d = 0.5 * (F_d + F_d.transpose(-1, -2))
                self.L_delta = torch.linalg.cholesky(F_d + d_var * eye_h.unsqueeze(0))
                beh_kl_per_a = (self.delta_scale * inv_n) * (
                    u_orth.double().square().sum(dim=1) * self.inv_S.double()
                ).sum(dim=0)
            else:
                self.L_delta = None
                beh_kl_per_a = torch.zeros(adim, dtype=torch.float64, device=self.device)

            # 3. Exact 66x66 Batched Cholesky for coupled (theta_p, theta_r)
            if self.freeze_theta_r:
                F_pp_diag = (2.0 * self.c_p.double().square()) + self.c_p.double().square() * beh_kl_per_a
                self.inv_F_tp = 1.0 / (F_pp_diag + d_var)
                self.L_pr = None
            else:
                q_bar = (S_val - agent.rho_min) / self.one_m_rho
                J_r = (
                    (self.one_m_rho * self.inv_S).unsqueeze(-1)
                    * alpha.unsqueeze(0)
                    * (q_feat.unsqueeze(1) - q_bar.unsqueeze(-1))
                )
                c2_col = (2.0 * self.c_p).view(1, adim, 1).expand(self.n, adim, 1)
                J_pr = torch.cat((c2_col, J_r), dim=-1).permute(1, 0, 2).contiguous()
                F_pr = torch.zeros(adim, h_aug_d + 1, h_aug_d + 1, dtype=torch.float64, device=self.device)
                cs = self.n // self.n_chunks
                for c in range(self.n_chunks):
                    jc = J_pr[:, c * cs : (c + 1) * cs, :]
                    F_pr.add_(torch.bmm(jc.transpose(1, 2), jc).double())
                F_pr.mul_(0.5 * inv_n)
                F_pr[:, 0, 0].add_(self.c_p.double().square() * beh_kl_per_a)
                F_pr = 0.5 * (F_pr + F_pr.transpose(-1, -2))
                self.L_pr = torch.linalg.cholesky(F_pr + d_var * eye_66.unsqueeze(0))
                self.inv_F_tp = None

            # 4. Exact Full-B K-FAC with FP64 rank-deficient-safe A2 (321x321) and W2_h-projected B1
            ones = torch.ones(self.n, 1, dtype=torch.float32, device=self.device)
            x_aug = torch.cat((x, ones), dim=-1).double()
            A1 = (x_aug.T @ x_aug) * inv_n
            A1 = 0.5 * (A1 + A1.T)

            # Compute A2 strictly in FP64 (chunked to keep peak memory tiny) to eliminate FP32 negative eigs
            j_aug_dim = self.layout.joint_dim + 1
            A2 = torch.zeros(j_aug_dim, j_aug_dim, dtype=torch.float64, device=self.device)
            cs_a2 = max(1, min(self.n, 4096))
            for s0 in range(0, self.n, cs_a2):
                s1 = min(s0 + cs_a2, self.n)
                ja = torch.cat((self.joint[s0:s1], ones[s0:s1]), dim=-1).double()
                A2.addmm_(ja.T, ja)
            A2.mul_(inv_n)
            A2 = 0.5 * (A2 + A2.T)

            B2 = torch.zeros(hdim, hdim, dtype=torch.float64, device=self.device)
            two_h2_dh2 = 2.0 * h2 * dh2
            inv_S2 = self.inv_S.square()
            for j_idx in range(adim):
                dh2_v = dh2 * self.inv_v[:, j_idx : j_idx + 1]
                cov_dh2_v = (dh2_v.T @ dh2).double() * inv_n
                m_j = self.m0_w[j_idx].double()
                B2.add_(cov_dh2_v * torch.outer(m_j, m_j))

                if self.indexed and self.delta_w is not None:
                    dh2_s = dh2 * self.inv_S[:, j_idx : j_idx + 1]
                    cov_dh2_s = (dh2_s.T @ dh2).double() * inv_n
                    dw_j = self.delta_w[:, j_idx, :].double()
                    B2.add_((self.delta_scale * cov_dh2_s) * (dw_j.T @ dw_j))

                h2d_s = two_h2_dh2 * inv_S2[:, j_idx : j_idx + 1]
                cov_v = (h2d_s.T @ two_h2_dh2).double() * inv_n
                aw_j = self.alpha_w_scaled[j_idx].double()
                B2.add_((0.5 * cov_v) * torch.outer(aw_j, aw_j))

            B2 = 0.5 * (B2 + B2.T)
            cov_dh1 = (dh1.T @ dh1).double() * inv_n
            w2_h_64 = self.w2_h.double()
            B1 = cov_dh1 * (w2_h_64.T @ B2 @ w2_h_64)
            B1 = 0.5 * (B1 + B1.T)

            def make_full_kfac_chol(A_m: torch.Tensor, B_m: torch.Tensor, d_val: float):
                sd = math.sqrt(d_val)
                ma = float(A_m.trace()) / float(A_m.shape[0])
                mb = float(B_m.trace()) / float(B_m.shape[0])
                pi_l = math.sqrt(max(mb, 1e-12) / max(ma, 1e-12))
                pi_l = min(max(pi_l, 1e-3), 1e3)
                d_a = max(sd / pi_l, 1e-6)
                d_b = max(sd * pi_l, 1e-6)
                L_a = torch.linalg.cholesky(A_m + d_a * torch.eye(A_m.shape[0], dtype=torch.float64, device=self.device))
                L_b = torch.linalg.cholesky(B_m + d_b * torch.eye(B_m.shape[0], dtype=torch.float64, device=self.device))
                return L_a, L_b

            self.L_a1, self.L_b1 = make_full_kfac_chol(A1, B1, d_trunk)
            self.L_a2, self.L_b2 = make_full_kfac_chol(A2, B2, d_trunk)

    @torch.no_grad()
    def fvp(self, v: torch.Tensor, *, include_damp: bool = True) -> torch.Tensor:
        lay = self.layout
        with exact_fp32_matmul():
            out = self._fvp_fn(
                v,
                self.x,
                self.w2_h,
                self.m0_w,
                self.alpha,
                self.alpha_w_scaled,
                self.c_p,
                self.joint,
                self.dh1,
                self.h2,
                self.dh2,
                self.h_aug,
                self.q_feat,
                self.inv_v,
                self.inv_S,
                self.delta_w,
                self.u_orth,
                w1_sl=lay.w1_sl,
                b1_sl=lay.b1_sl,
                w2_sl=lay.w2_sl,
                b2_sl=lay.b2_sl,
                m0_sl=lay.m0_sl,
                tp_sl=lay.tp_sl,
                tr_sl=lay.tr_sl,
                delta_sl=lay.delta_sl,
                hidden_dim=lay.hidden_dim,
                joint_dim=lay.joint_dim,
                state_dim=lay.state_dim,
                action_dim=lay.action_dim,
                k_orth=lay.k_orth,
                one_m_rho=self.one_m_rho,
                delta_scale=self.delta_scale,
                n_chunks=self.n_chunks,
                indexed=self.indexed,
                freeze_theta_r=self.freeze_theta_r,
            )
        if include_damp:
            out = out + self.damp_vec * v
        if self.freeze_theta_r:
            out[lay.tr_sl].zero_()
        return out

    @torch.no_grad()
    def precond(self, r: torch.Tensor) -> torch.Tensor:
        lay = self.layout
        rw1, rb1, rw2, rb2, rm0, rtp, rtr, rdelta = lay.split(r)
        R1 = torch.cat((rw1, rb1.unsqueeze(-1)), dim=-1)
        Y1 = torch.cholesky_solve(torch.cholesky_solve(R1, self.L_b1).T, self.L_a1).T
        R2 = torch.cat((rw2, rb2.unsqueeze(-1)), dim=-1)
        Y2 = torch.cholesky_solve(torch.cholesky_solve(R2, self.L_b2).T, self.L_a2).T
        Ym0 = torch.cholesky_solve(rm0.unsqueeze(-1), self.L_m0).squeeze(-1)
        if self.freeze_theta_r:
            Ytp = rtp * self.inv_F_tp
            Ytr = torch.zeros_like(rtr)
        else:
            R_pr = torch.cat((rtp.unsqueeze(-1), rtr), dim=-1).unsqueeze(-1)
            Y_pr = torch.cholesky_solve(R_pr, self.L_pr).squeeze(-1)
            Ytp = Y_pr[:, 0]
            Ytr = Y_pr[:, 1:]
        if self.indexed and rdelta is not None and self.L_delta is not None:
            Ydelta = torch.cholesky_solve(rdelta.permute(1, 2, 0), self.L_delta).permute(2, 0, 1)
        else:
            Ydelta = None
        return lay.pack(Y1[:, :-1], Y1[:, -1], Y2[:, :-1], Y2[:, -1], Ym0, Ytp, Ytr, Ydelta)

    @torch.no_grad()
    def solve_pcg(
        self,
        b: torch.Tensor,
        *,
        max_iters: int = 80,
        tol: float = 1e-5,
        check_interval: int = 8,
    ) -> tuple[torch.Tensor, int, float]:
        b64 = b.double().clone()
        if self.freeze_theta_r:
            b64[self.layout.tr_sl].zero_()
        bn = float(b64.norm())
        if bn < 1e-24:
            return torch.zeros_like(b64), 0, 0.0
        tol_sq = (tol * bn) ** 2
        x_cg = torch.zeros_like(b64)
        r = b64.clone()
        z = self.precond(r)
        p = z.clone()
        rz = torch.dot(r, z)
        iters = 0
        with exact_fp32_matmul():
            for it in range(1, max_iters + 1):
                iters = it
                Ap = self.fvp(p, include_damp=True)
                pAp = torch.dot(p, Ap)
                valid = (pAp > 1e-30) & torch.isfinite(pAp)
                alpha = torch.where(valid, rz / pAp.clamp_min(1e-30), torch.zeros_like(pAp))
                x_cg.add_(p * alpha)
                r.sub_(Ap * alpha)
                z = self.precond(r)
                rz_new = torch.dot(r, z)
                beta = torch.where(valid, rz_new / rz.clamp_min(1e-30), torch.zeros_like(rz))
                p = z + beta * p
                rz = rz_new
                if it % check_interval == 0 or it == max_iters:
                    r_sq = float(torch.dot(r, r))
                    if (not math.isfinite(r_sq)) or r_sq <= tol_sq or (not bool(valid)):
                        break
        rel_res = float(r.norm()) / bn
        return x_cg, iters, rel_res


def _exact_var_kl_fp64(v_old: torch.Tensor, v_new: torch.Tensor) -> float:
    vo = v_old.double().clamp_min(1e-12)
    vn = v_new.double().clamp_min(1e-12)
    return float((0.5 * (vo / vn - 1.0 + (vn / vo).log())).sum(dim=-1).mean())


class BayesianZsReadoutActorTrainerV12:
    """Exact IEEE-FP32 ZsActor Trainer with Fisher-Metric GN zs_distill + Pure Post-Distill HindsightTrust."""

    def __init__(self, agent: BayesianZsReadoutAgentV12, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.layout = agent.layout
        self.inv_sqrt_km1 = 1.0 / math.sqrt(float(self.layout.k_orth))
        self._compiled_fvp = graph_compile(_fvp_core_v12) if args.compile else _fvp_core_v12
        self.snapshot_exact_version = 0
        self.last_distill_report = {
            "zs_distill_kl_before": 0.0,
            "zs_distill_kl_after": 0.0,
            "zs_distill_kl_m": 0.0,
            "zs_distill_kl_v": 0.0,
            "zs_distill_steps": 0.0,
            "zs_distill_tau": 0.0,
            "zs_distill_fallback": 0.0,
            "zs_switch_accepted": 0.0,
        }

    @torch.no_grad()
    def _eval_mv_heads(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        eps_pairs: torch.Tensor,
        *,
        terms: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        p_pairs, n, _ = eps_pairs.shape
        agent = self.agent
        if terms is None:
            terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
        sd = v.clamp_min(1e-12).sqrt()
        q_acc = torch.zeros(agent.critic.heads, n, dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            for sign in (1.0, -1.0):
                a_unit = squash_torch(m + (sign * sd) * e_base, self.args.squash)
                q_acc.add_(agent.critic.forward_from_terms(agent.fixed_encoder, x, a_unit, terms))
        return q_acc / float(2 * p_pairs)

    @torch.no_grad()
    def _eval_mv_pair_means(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        eps_pairs: torch.Tensor,
        terms: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p_pairs, n, _ = eps_pairs.shape
        agent = self.agent
        sd = v.clamp_min(1e-12).sqrt()
        pair_qbar = torch.empty(p_pairs, n, dtype=torch.float32, device=self.device)
        q_heads_acc = torch.zeros(agent.critic.heads, n, dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            q_p = agent.critic.forward_from_terms(
                agent.fixed_encoder, x, squash_torch(m + sd * e_base, self.args.squash), terms
            )
            q_m = agent.critic.forward_from_terms(
                agent.fixed_encoder, x, squash_torch(m - sd * e_base, self.args.squash), terms
            )
            q_pair = 0.5 * (q_p + q_m)
            pair_qbar[p_idx].copy_(q_pair.mean(dim=0))
            q_heads_acc.add_(q_pair)
        return pair_qbar, q_heads_acc / float(p_pairs)

    def _compute_gn_distill_rhs(
        self,
        x: torch.Tensor,
        zs_cand: torch.Tensor,
        phi_cand: torch.Tensor,
        m_old: torch.Tensor,
        v_old: torch.Tensor,
        d_old: torch.Tensor | None,
    ) -> torch.Tensor:
        """Exact Fisher-metric Gauss-Newton RHS J_f^T M(phi) (f_old - f) for f=(m, log v, d)."""
        lay = self.layout
        n0 = x.shape[0]
        inv_n = 1.0 / float(n0)
        phi_v = phi_cand.detach().clone().requires_grad_(True)
        with exact_fp32_matmul():
            m_f, v_f, d_f, *_ = self.agent.forward_law(x, phi_v, zs=zs_cand)
            v_det = v_f.detach().clamp_min(1e-12)
            gm = ((m_old - m_f.detach()) / v_det) * inv_n
            gl = (0.5 * (v_old.clamp_min(1e-12).log() - v_det.log())) * inv_n
            if self.args.indexed and d_f is not None and d_old is not None:
                gd = (0.5 / float(lay.k_orth * n0)) * ((d_old - d_f.detach()) / v_det.unsqueeze(1))
                rhs = torch.autograd.grad((m_f, v_f.log(), d_f), phi_v, (gm, gl, gd))[0].detach()
            else:
                rhs = torch.autograd.grad((m_f, v_f.log()), phi_v, (gm, gl))[0].detach()
        if self.args.freeze_theta_r:
            rhs[lay.tr_sl].zero_()
        return rhs

    def _distill_switch(
        self,
        x: torch.Tensor,
        phi_behavior: torch.Tensor,
        enc_behavior: tuple[torch.Tensor, ...],
        zs_behavior: torch.Tensor,
        m_old: torch.Tensor,
        v_old: torch.Tensor,
        d_old: torch.Tensor | None,
        distill_limit: float,
    ) -> tuple[bool, float, torch.Tensor, torch.Tensor, float, dict[str, float]]:
        """Adaptive Polyak-tau exact Fisher-metric GN distillation (`gn_logv`) onto fixed_encoder."""
        args = self.args
        agent = self.agent
        lay = self.layout
        all_taus = (1.0, 0.5, 0.25, 0.125, 0.0625) if args.zs_polyak_taus else (1.0,)
        act_enc_params = tuple(agent.actor_encoder.parameters())
        fix_enc_params = tuple(agent.fixed_encoder.parameters())

        first_before = math.nan
        last_after = math.nan
        last_kl_m = math.nan
        last_kl_v = math.nan
        last_steps = 0

        for tau in all_taus:
            phi_cand = phi_behavior.clone()
            with torch.no_grad():
                for p_act, p_old, p_fix in zip(act_enc_params, enc_behavior, fix_enc_params):
                    if tau == 1.0:
                        p_act.copy_(p_fix)
                    else:
                        p_act.copy_(p_old).lerp_(p_fix, tau)
                with exact_fp32_matmul():
                    zs_cand = agent.actor_encoder.zs(x)
                    m_c, v_c, d_c, *_ = agent.forward_law(x, phi_cand, zs=zs_cand)
                kl_j, kl_m, _ = exact_joint_sphere_kl_fp64(m_old, v_old, d_old, m_c, v_c, d_c, lay.k_orth)
                before = current = float(kl_j)
                cur_m = float(kl_m)
                cur_v = _exact_var_kl_fp64(v_old, v_c)

            if math.isnan(first_before):
                first_before = before
            last_after, last_kl_m, last_kl_v = current, cur_m, cur_v
            if (not math.isfinite(before)) or before > args.zs_distill_max_kl:
                continue

            steps = 0
            for _ in range(args.zs_distill_steps):
                if current <= 0.25 * distill_limit:
                    break
                rhs = self._compute_gn_distill_rhs(x, zs_cand, phi_cand, m_old, v_old, d_old)
                op_d = JointBayesianFisherOperatorV12(
                    agent,
                    x,
                    zs_cand,
                    phi_cand,
                    damp=args.actor_fisher_damping,
                    trunk_damp_scale=args.trunk_damp_scale,
                    trunk_damp_mult=args.trunk_damp_mult,
                    damp_ref_sigma=args.damp_ref_sigma,
                    freeze_theta_r=args.freeze_theta_r,
                    fvp_fn=self._compiled_fvp,
                )
                d_dist64, _, _ = op_d.solve_pcg(
                    rhs, max_iters=args.zs_distill_cg_iterations, tol=1e-4, check_interval=5
                )
                d_dist = d_dist64.float()
                improved = False
                scale = 1.0
                with torch.no_grad():
                    for _ in range(6):
                        phi_try = phi_cand + scale * d_dist
                        with exact_fp32_matmul():
                            m_t, v_t, d_t, *_ = agent.forward_law(x, phi_try, zs=zs_cand)
                        kl_t, kl_mt, _ = exact_joint_sphere_kl_fp64(m_old, v_old, d_old, m_t, v_t, d_t, lay.k_orth)
                        kl_tf = float(kl_t)
                        if math.isfinite(kl_tf) and kl_tf < current:
                            phi_cand = phi_try
                            current = kl_tf
                            cur_m = float(kl_mt)
                            cur_v = _exact_var_kl_fp64(v_old, v_t)
                            improved = True
                            break
                        scale *= 0.5
                if not improved:
                    break
                steps += 1

            last_after, last_kl_m, last_kl_v, last_steps = current, cur_m, cur_v, steps
            if math.isfinite(current) and current <= distill_limit:
                with torch.no_grad():
                    agent.phi.copy_(phi_cand)
                rep = {
                    "zs_distill_kl_before": float(first_before),
                    "zs_distill_kl_after": float(current),
                    "zs_distill_kl_m": float(cur_m),
                    "zs_distill_kl_v": float(cur_v),
                    "zs_distill_steps": float(steps),
                    "zs_distill_tau": float(tau),
                    "zs_distill_fallback": 0.0,
                    "zs_switch_accepted": 1.0,
                }
                return True, float(tau), zs_cand, phi_cand, float(current), rep

        # All taus failed -> exact rollback to behavior actor & encoder
        with torch.no_grad():
            agent.phi.copy_(phi_behavior)
            for p_act, p_old in zip(act_enc_params, enc_behavior):
                p_act.copy_(p_old)
        rep = {
            "zs_distill_kl_before": 0.0 if math.isnan(first_before) else float(first_before),
            "zs_distill_kl_after": 0.0 if math.isnan(last_after) else float(last_after),
            "zs_distill_kl_m": 0.0 if math.isnan(last_kl_m) else float(last_kl_m),
            "zs_distill_kl_v": 0.0 if math.isnan(last_kl_v) else float(last_kl_v),
            "zs_distill_steps": float(last_steps),
            "zs_distill_tau": 0.0,
            "zs_distill_fallback": 1.0,
            "zs_switch_accepted": 0.0,
        }
        return False, 0.0, zs_behavior, phi_behavior, 0.0, rep

    def _compute_double_antithetic_grad(
        self,
        x: torch.Tensor,
        zs: torch.Tensor,
        phi: torch.Tensor,
        terms: tuple[torch.Tensor, ...],
        c_cal: float,
    ) -> torch.Tensor:
        args = self.args
        agent = self.agent
        lay = self.layout
        n = x.shape[0]
        adim = lay.action_dim
        k_orth = lay.k_orth
        chunk_sz = max(1, min(n, args.actor_grad_chunk_size))

        phi_var = phi.detach().clone().requires_grad_(True)
        with exact_fp32_matmul():
            m0_full, v_full, d_full, *_ = agent.forward_law(x, phi_var, zs=zs)

        gm_acc = torch.zeros_like(m0_full)
        gv_acc = torch.zeros_like(v_full)
        gd_acc = torch.zeros_like(d_full) if (args.indexed and d_full is not None) else None

        w_mean = 0.5 if args.indexed else 1.0
        mean_scale = w_mean / float(2 * args.actor_mean_pairs * n)
        idx_scale = 0.25 / float(2 * args.actor_indexed_pairs * n)

        for s0 in range(0, n, chunk_sz):
            s1 = min(s0 + chunk_sz, n)
            cn = s1 - s0
            xc = x[s0:s1]
            c_terms = tuple(t.narrow(t.dim() - 2, s0, cn) for t in terms)
            m0_c = m0_full[s0:s1].detach()
            v_c = v_full[s0:s1].detach()

            for _ in range(args.actor_mean_pairs):
                eps = torch.randn(cn, adim, dtype=torch.float32, device=self.device)
                for sign in (1.0, -1.0):
                    ml = m0_c.detach().requires_grad_(True)
                    vl = v_c.detach().requires_grad_(True)
                    u3 = ml + (sign * vl.sqrt()) * eps
                    a_unit = squash_torch(u3, args.squash)
                    q_bar = agent.critic.forward_from_terms(agent.fixed_encoder, xc, a_unit, c_terms).mean(dim=0)
                    if args.ent_coef_act != 0.0:
                        if args.squash == "tanh":
                            log_jac = (1.0 - a_unit.square()).clamp_min(1e-6).log().sum(dim=-1)
                        else:
                            log_jac = (-((ERF_SCALE * u3).square())).sum(dim=-1)
                        q_bar = q_bar + args.ent_coef_act * (log_jac + 0.5 * vl.log().sum(dim=-1))
                    gm, gv = torch.autograd.grad(q_bar.sum() * mean_scale, (ml, vl))
                    gm_acc[s0:s1].add_(gm)
                    gv_acc[s0:s1].add_(gv)

            if args.indexed and d_full is not None and gd_acc is not None:
                d_c = d_full[s0:s1].detach()
                for _ in range(args.actor_indexed_pairs):
                    z_raw = torch.randn(cn, k_orth, dtype=torch.float32, device=self.device)
                    z_orth = z_raw * (math.sqrt(float(k_orth)) / z_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                    z_heads = z_orth @ lay.helmert_Q.T
                    w_pos = (1.0 / float(lay.heads)) + (c_cal * self.inv_sqrt_km1) * z_heads
                    w_neg = (1.0 / float(lay.heads)) - (c_cal * self.inv_sqrt_km1) * z_heads
                    eps = torch.randn(cn, adim, dtype=torch.float32, device=self.device)
                    for sign in (1.0, -1.0):
                        for z_sign, w_use in ((1.0, w_pos), (-1.0, w_neg)):
                            ml = m0_c.detach().requires_grad_(True)
                            dl = d_c.detach().requires_grad_(True)
                            if args.var_grad_source == "mean_only":
                                vl = v_c.detach()
                                delta_m = (z_sign * self.inv_sqrt_km1) * torch.einsum("nr,nra->na", z_orth, dl)
                                a_z = squash_torch(ml + delta_m + (sign * vl.sqrt()) * eps, args.squash)
                                q_z = agent.critic.forward_from_terms(agent.fixed_encoder, xc, a_z, c_terms)
                                j_z = (w_use.T * q_z).sum() * idx_scale
                                gm, gd = torch.autograd.grad(j_z, (ml, dl))
                                gm_acc[s0:s1].add_(gm)
                                gd_acc[s0:s1].add_(gd)
                            else:
                                vl = v_c.detach().requires_grad_(True)
                                delta_m = (z_sign * self.inv_sqrt_km1) * torch.einsum("nr,nra->na", z_orth, dl)
                                a_z = squash_torch(ml + delta_m + (sign * vl.sqrt()) * eps, args.squash)
                                q_z = agent.critic.forward_from_terms(agent.fixed_encoder, xc, a_z, c_terms)
                                j_z = (w_use.T * q_z).sum() * idx_scale
                                gm, gv, gd = torch.autograd.grad(j_z, (ml, vl, dl))
                                gm_acc[s0:s1].add_(gm)
                                gv_acc[s0:s1].add_(gv)
                                gd_acc[s0:s1].add_(gd)

        if args.indexed and d_full is not None and gd_acc is not None:
            g_phi = torch.autograd.grad((m0_full, v_full, d_full), phi_var, (gm_acc, gv_acc, gd_acc))[0].detach()
        else:
            g_phi = torch.autograd.grad((m0_full, v_full), phi_var, (gm_acc, gv_acc))[0].detach()
        if args.freeze_theta_r:
            g_phi[lay.tr_sl].zero_()
        return g_phi

    def update(
        self,
        buffer: SimpleRecencyLAPBufferV8,
        critic_trainer: PureSALECriticTrainerV9,
        hindsight: ExactQSDHindsightTrustV12,
        *,
        record_hindsight: bool,
        skip_distill: bool = False,
    ) -> dict[str, torch.Tensor]:
        args = self.args
        agent = self.agent
        lay = self.layout
        obs_mean, obs_std = critic_trainer.obs_mean, critic_trainer.obs_std

        kl_budget = hindsight.radius
        kl_limit = max(1e-8, kl_budget - args.actor_kl_margin)
        c_cal = hindsight.c_cal
        encoder_version = int(critic_trainer.target_version)

        raw_obs = buffer.current_rollout_raw_obs()
        n0 = raw_obs.shape[0]
        x = ((raw_obs - obs_mean) / obs_std).clamp(-10.0, 10.0)

        val_n = min(n0, args.actor_val_states)
        stride = max(1, n0 // val_n)
        val_idx = torch.arange(0, n0, stride, device=self.device)[:val_n]
        x_val = x.index_select(0, val_idx)
        raw_obs_val = raw_obs.index_select(0, val_idx)

        frozen_params = (
            list(agent.critic.parameters())
            + list(agent.fixed_encoder.parameters())
            + list(agent.actor_encoder.parameters())
        )
        prev_req = [p.requires_grad for p in frozen_params]
        for p in frozen_params:
            p.requires_grad_(False)

        try:
            with torch.no_grad():
                terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
                val_terms = tuple(t.index_select(t.dim() - 2, val_idx).contiguous() for t in terms)

                phi_behavior = agent.phi.clone()
                enc_behavior = tuple(p.detach().clone() for p in agent.actor_encoder.parameters())
                with exact_fp32_matmul():
                    zs_behavior = agent.actor_encoder.zs(x)
                    m_old, v_old, d_old, *_ = agent.forward_law(x, phi_behavior, zs=zs_behavior)

            # 1. Adaptive Polyak-tau Fisher-metric GN distillation onto fixed_encoder
            should_distill = (
                (not skip_distill)
                and (args.zs_snapshot == "distill")
                and (encoder_version != self.snapshot_exact_version)
            )
            if should_distill:
                distill_limit = min(kl_limit, hindsight.distill_budget) if args.zs_distill_budget > 0.0 else kl_limit
                switched, distill_tau, zs_active, phi_post, start_kl, distill_rep = self._distill_switch(
                    x,
                    phi_behavior,
                    enc_behavior,
                    zs_behavior,
                    m_old,
                    v_old,
                    d_old,
                    distill_limit,
                )
                self.last_distill_report = distill_rep
            else:
                switched, distill_tau, zs_active, phi_post, start_kl = False, 0.0, zs_behavior, phi_behavior, 0.0

            budget = max(0.0, kl_limit - start_kl)
            zs_active_val = zs_active.index_select(0, val_idx)

            # 2. Policy gradient and exact Fisher/PCG at post-distill (phi_post, zs_active)
            g_phi = self._compute_double_antithetic_grad(x, zs_active, phi_post, terms, c_cal)
            raw_grad_norm = float(g_phi.norm())
            if args.max_grad_norm > 0.0 and raw_grad_norm > args.max_grad_norm:
                g_phi = g_phi * (args.max_grad_norm / (raw_grad_norm + 1e-6))

            op = JointBayesianFisherOperatorV12(
                agent,
                x,
                zs_active,
                phi_post,
                damp=args.actor_fisher_damping,
                trunk_damp_scale=args.trunk_damp_scale,
                trunk_damp_mult=args.trunk_damp_mult,
                damp_ref_sigma=args.damp_ref_sigma,
                freeze_theta_r=args.freeze_theta_r,
                fvp_fn=self._compiled_fvp,
            )
            d_phi64, pcg_iters, pcg_res = op.solve_pcg(
                g_phi, max_iters=args.pcg_iters, tol=args.pcg_tol, check_interval=args.pcg_check_interval
            )

            with torch.no_grad():
                Fd64 = op.fvp(d_phi64, include_damp=False)
                kl_quad = max(0.0, 0.5 * float(torch.dot(d_phi64, Fd64)))
                lin_gain = float(torch.dot(g_phi.double(), d_phi64))
                eta_quad = math.sqrt(budget / kl_quad) if (budget > 0.0 and kl_quad > 1e-18 and lin_gain > 0.0) else 0.0
                d_phi = d_phi64.float()

                m_post, v_post, d_post = op.m_out, op.v_out, op.d_orth

                def eval_cand_law_kl(eta_val: float):
                    phi_c = phi_post + eta_val * d_phi
                    with exact_fp32_matmul():
                        m_c, v_c, d_c, *_ = agent.forward_law(x, phi_c, zs=zs_active)
                    kl_j, kl_m, kl_d = exact_joint_sphere_kl_fp64(m_old, v_old, d_old, m_c, v_c, d_c, lay.k_orth)
                    return phi_c, m_c, v_c, d_c, float(kl_j), float(kl_m), float(kl_d)

                feasible = None
                upper = None
                if eta_quad > 0.0:
                    proposed = eta_quad
                    for _ in range(12):
                        _, _, _, _, kl_p, _, _ = eval_cand_law_kl(proposed)
                        if math.isfinite(kl_p) and kl_p <= kl_limit:
                            feasible = proposed
                            break
                        upper = proposed
                        excess = kl_p - start_kl
                        if math.isfinite(kl_p) and excess > 0.0:
                            proposed *= min(0.9, math.sqrt(budget / excess))
                        else:
                            proposed *= 0.5
                    if feasible is not None and upper is None:
                        for _ in range(4):
                            proposed = feasible * 2.0
                            _, _, _, _, kl_p, _, _ = eval_cand_law_kl(proposed)
                            if not math.isfinite(kl_p) or kl_p > kl_limit:
                                upper = proposed
                                break
                            feasible = proposed
                    if feasible is not None and upper is not None:
                        lo, hi = feasible, upper
                        for _ in range(8):
                            mid = 0.5 * (lo + hi)
                            _, _, _, _, kl_m_val, _, _ = eval_cand_law_kl(mid)
                            if math.isfinite(kl_m_val) and kl_m_val <= kl_limit:
                                lo = mid
                            else:
                                hi = mid
                        feasible = lo

                eps_val = torch.randn(args.actor_val_pairs, val_n, lay.action_dim, dtype=torch.float32, device=self.device)
                m_old_val = m_old.index_select(0, val_idx)
                v_old_val = v_old.index_select(0, val_idx)
                base_pairs, base_heads = self._eval_mv_pair_means(x_val, m_old_val, v_old_val, eps_val, val_terms)

                accepted_alpha = 0.0
                accepted_gain = 0.0
                accepted_sem = 0.0
                best_phi = phi_post
                best_m, best_v, best_d = m_post, v_post, d_post
                best_kl_j, best_kl_m, best_kl_d = start_kl, 0.0, 0.0
                best_cand_pairs = None
                best_cand_heads = None

                if feasible is not None and feasible > 0.0:
                    for alpha in (1.0, 0.5, 0.25, 0.125):
                        phi_c, m_c, v_c, d_c, kl_j, kl_m, kl_d = eval_cand_law_kl(alpha * feasible)
                        kl_ok = math.isfinite(kl_j) and kl_j <= kl_budget * 1.005
                        if not kl_ok:
                            continue
                        m_c_val = m_c.index_select(0, val_idx)
                        v_c_val = v_c.index_select(0, val_idx)
                        cand_pairs, cand_heads = self._eval_mv_pair_means(x_val, m_c_val, v_c_val, eps_val, val_terms)
                        pair_diff = cand_pairs - base_pairs
                        gain_val = float(pair_diff.mean())
                        sem_val = float(
                            (pair_diff.double().var(dim=0, unbiased=True).sum() / float(args.actor_val_pairs)).sqrt()
                        ) / float(val_n)
                        if math.isfinite(gain_val) and math.isfinite(sem_val) and gain_val >= -args.actor_gain_se_mult * sem_val:
                            accepted_alpha = alpha
                            accepted_gain = gain_val
                            accepted_sem = sem_val
                            best_phi = phi_c
                            best_m, best_v, best_d = m_c, v_c, d_c
                            best_kl_j, best_kl_m, best_kl_d = kl_j, kl_m, kl_d
                            best_cand_pairs = cand_pairs
                            best_cand_heads = cand_heads
                            break

                # Exact qsd_fast_ens_v7 rollback safety if policy step was rejected
                if accepted_alpha == 0.0:
                    if switched:
                        m_post_val = m_post.index_select(0, val_idx)
                        v_post_val = v_post.index_select(0, val_idx)
                        post_pairs, _ = self._eval_mv_pair_means(x_val, m_post_val, v_post_val, eps_val, val_terms)
                        pdiff = post_pairs - base_pairs
                        g_post = float(pdiff.mean())
                        s_post = float(
                            (pdiff.double().var(dim=0, unbiased=True).sum() / float(args.actor_val_pairs)).sqrt()
                        ) / float(val_n)
                        if math.isfinite(g_post) and math.isfinite(s_post) and g_post >= -args.actor_gain_se_mult * s_post:
                            accepted_gain, accepted_sem = g_post, s_post
                            kl_pj, kl_pm, kl_pd = exact_joint_sphere_kl_fp64(
                                m_old, v_old, d_old, m_post, v_post, d_post, lay.k_orth
                            )
                            best_kl_j, best_kl_m, best_kl_d = float(kl_pj), float(kl_pm), float(kl_pd)
                        else:
                            # Even distill lost value -> rollback BOTH phi and actor_encoder to behavior
                            best_phi = phi_behavior
                            best_m, best_v, best_d = m_old, v_old, d_old
                            best_kl_j, best_kl_m, best_kl_d = 0.0, 0.0, 0.0
                            for p_act, p_old in zip(agent.actor_encoder.parameters(), enc_behavior):
                                p_act.copy_(p_old)
                            switched = False
                            distill_tau = 0.0
                            if should_distill:
                                self.last_distill_report["zs_switch_accepted"] = 0.0
                                self.last_distill_report["zs_distill_fallback"] = 1.0
                                self.last_distill_report["zs_distill_tau"] = 0.0
                    else:
                        best_kl_j, best_kl_m, best_kl_d = 0.0, 0.0, 0.0

                agent.phi.copy_(best_phi)
                if switched and distill_tau >= 1.0 - 1e-9:
                    self.snapshot_exact_version = encoder_version

                # 3. Pure post-distill HindsightTrust recording (zero distill bias, exact ef/eh === 4.00)
                if record_hindsight and accepted_alpha > 0.0 and best_cand_pairs is not None and best_cand_heads is not None:
                    m_post_val = m_post.index_select(0, val_idx)
                    v_post_val = v_post.index_select(0, val_idx)
                    if switched:
                        post_pairs_h, post_heads_h = self._eval_mv_pair_means(x_val, m_post_val, v_post_val, eps_val, val_terms)
                        g_hat_step = float((best_cand_pairs - post_pairs_h).mean())
                        diff_heads_step = best_cand_heads - post_heads_h
                        kl_j_step_t, _, _ = exact_joint_sphere_kl_fp64(
                            m_post, v_post, d_post, best_m, best_v, best_d, lay.k_orth
                        )
                        kl_j_step = float(kl_j_step_t)
                    else:
                        g_hat_step = accepted_gain
                        diff_heads_step = best_cand_heads - base_heads
                        kl_j_step = best_kl_j

                    if g_hat_step > 0.0:
                        phi_half = 0.5 * (phi_post + best_phi)
                        with exact_fp32_matmul():
                            m_h_val, v_h_val, *_ = agent.forward_law(x_val, phi_half, zs=zs_active_val)
                        best_m_val = best_m.index_select(0, val_idx)
                        best_v_val = best_v.index_select(0, val_idx)
                        _, kl_m_half_val, _ = exact_joint_sphere_kl_fp64(
                            m_post_val, v_post_val, None, m_h_val, v_h_val, None, lay.k_orth
                        )
                        _, kl_m_full_val, _ = exact_joint_sphere_kl_fp64(
                            m_post_val, v_post_val, None, best_m_val, best_v_val, None, lay.k_orth
                        )
                        hindsight.record(
                            raw_obs_val,
                            (m_post_val, v_post_val),
                            (m_h_val, v_h_val),
                            (best_m_val, best_v_val),
                            float(kl_m_half_val),
                            float(kl_m_full_val),
                            kl_j_step,
                            g_hat_step,
                            eps_val,
                            diff_heads_step,
                        )

                # Diagnostics
                best_m_v = best_m.index_select(0, val_idx)
                best_v_v = best_v.index_select(0, val_idx)
                sd_new = best_v_v.sqrt()
                a_p = squash_torch(best_m_v + sd_new * eps_val[0], args.squash)
                a_m = squash_torch(best_m_v - sd_new * eps_val[0], args.squash)
                action_std_induced = (0.5 * (a_p - a_m).square().mean()).sqrt()
                a_old_0 = squash_torch(m_old_val + v_old_val.sqrt() * eps_val[0], args.squash)
                da_rms = (a_p - a_old_0).square().mean().sqrt()

                beh_kl = exact_behavior_kl_from_mean_fp64(best_v, best_d, lay.k_orth)
                w1_n, _, w2_n, _, m0_n, tp_n, tr_n, delta_n = lay.split(best_phi)
                w2_h_norm = w2_n[:, : lay.hidden_dim].norm()
                w2_z_norm = w2_n[:, lay.hidden_dim :].norm()
                p_n, _, sigma0_n, alpha_n, _ = agent.variance_weights(tp_n, tr_n)
                v_cv = (best_v.std(dim=0) / best_v.mean(dim=0).clamp_min(1e-12)).mean()
                S_new = best_v / sigma0_n.square().unsqueeze(0).clamp_min(1e-12)
                m_abs = best_m.abs()
                m_p95 = torch.quantile(m_abs.reshape(-1), 0.95)
                sat99_frac = (squash_torch(best_m, args.squash).abs() > 0.99).float().mean()
                with exact_fp32_matmul():
                    zs_fix_val = agent.fixed_encoder.zs(x_val)
                    zs_act_val_now = agent.actor_encoder.zs(x_val)
                actor_enc_lag = (zs_fix_val - zs_act_val_now).square().mean()
        finally:
            for p, r in zip(frozen_params, prev_req):
                p.requires_grad_(r)

        drep = self.last_distill_report
        return {
            "actor/kl_joint": torch.tensor(best_kl_j, dtype=torch.float32, device=self.device),
            "actor/kl_mean": torch.tensor(best_kl_m, dtype=torch.float32, device=self.device),
            "actor/kl_delta": torch.tensor(best_kl_d, dtype=torch.float32, device=self.device),
            "actor/kl_radius": torch.tensor(kl_budget, dtype=torch.float32, device=self.device),
            "actor/kl_eps": torch.tensor(hindsight.epsilon, dtype=torch.float32, device=self.device),
            "actor/alpha": torch.tensor(accepted_alpha, dtype=torch.float32, device=self.device),
            "actor/val_gain_qbar": torch.tensor(accepted_gain, dtype=torch.float32, device=self.device),
            "actor/val_sem": torch.tensor(accepted_sem, dtype=torch.float32, device=self.device),
            "actor/raw_grad_norm": torch.tensor(raw_grad_norm, dtype=torch.float32, device=self.device),
            "actor/d_trunk": torch.tensor(op.d_trunk, dtype=torch.float32, device=self.device),
            "actor/da_rms": da_rms,
            "actor/pcg_iters": torch.tensor(float(pcg_iters), dtype=torch.float32, device=self.device),
            "actor/pcg_res": torch.tensor(pcg_res, dtype=torch.float32, device=self.device),
            "actor/action_std_induced": action_std_induced,
            "actor/zs_distill_kl_before": torch.tensor(drep["zs_distill_kl_before"], dtype=torch.float32, device=self.device),
            "actor/zs_distill_kl_after": torch.tensor(drep["zs_distill_kl_after"], dtype=torch.float32, device=self.device),
            "actor/zs_distill_kl_m": torch.tensor(drep["zs_distill_kl_m"], dtype=torch.float32, device=self.device),
            "actor/zs_distill_kl_v": torch.tensor(drep["zs_distill_kl_v"], dtype=torch.float32, device=self.device),
            "actor/zs_distill_steps": torch.tensor(drep["zs_distill_steps"], dtype=torch.float32, device=self.device),
            "actor/zs_distill_tau": torch.tensor(drep["zs_distill_tau"], dtype=torch.float32, device=self.device),
            "actor/zs_distill_fallback": torch.tensor(drep["zs_distill_fallback"], dtype=torch.float32, device=self.device),
            "actor/zs_switch_accepted": torch.tensor(drep["zs_switch_accepted"], dtype=torch.float32, device=self.device),
            "sale/actor_encoder_lag": actor_enc_lag,
            "trust/zs_distill_budget": torch.tensor(hindsight.distill_budget, dtype=torch.float32, device=self.device),
            "policy/behavior_kl_from_mean": beh_kl.float(),
            "policy/v_sqrt_mean": best_v.sqrt().mean(),
            "policy/v_sqrt_min": best_v.sqrt().min(),
            "policy/v_sqrt_max": best_v.sqrt().max(),
            "policy/v_cv": v_cv,
            "policy/p_mean": p_n.mean(),
            "policy/sigma0_mean": sigma0_n.mean(),
            "policy/S_mean": S_new.mean(),
            "policy/S_min": S_new.min(),
            "policy/S_max": S_new.max(),
            "policy/alpha_bias_mean": alpha_n[:, -1].mean(),
            "policy/alpha_max_mean": alpha_n.max(dim=-1).values.mean(),
            "policy/m_p95": m_p95,
            "policy/m_max": m_abs.max(),
            "policy/sat99_frac": sat99_frac,
            "policy/w1_norm": w1_n.norm(),
            "policy/w2_norm": w2_n.norm(),
            "policy/w2_h_norm": w2_h_norm,
            "policy/w2_z_norm": w2_z_norm,
            "policy/m0_norm": m0_n.norm(),
            "policy/delta_norm": delta_n.norm() if delta_n is not None else torch.zeros((), device=self.device),
            "hindsight/a_last": torch.tensor(hindsight.last_a, dtype=torch.float32, device=self.device),
            "hindsight/b_last": torch.tensor(hindsight.last_b, dtype=torch.float32, device=self.device),
            "hindsight/z1_last": torch.tensor(hindsight.last_z1, dtype=torch.float32, device=self.device),
            "hindsight/z2_last": torch.tensor(hindsight.last_z2, dtype=torch.float32, device=self.device),
            "hindsight/g_real": torch.tensor(hindsight.last_g_real, dtype=torch.float32, device=self.device),
            "hindsight/g_half": torch.tensor(hindsight.last_g_half, dtype=torch.float32, device=self.device),
            "hindsight/g_hat": torch.tensor(hindsight.last_g_hat, dtype=torch.float32, device=self.device),
            "hindsight/e_full": torch.tensor(hindsight.last_e_full, dtype=torch.float32, device=self.device),
            "hindsight/e_half": torch.tensor(hindsight.last_e_half, dtype=torch.float32, device=self.device),
            "hindsight/kl_ratio": torch.tensor(hindsight.last_kl_ratio, dtype=torch.float32, device=self.device),
            "hindsight/pess_beta": torch.tensor(critic_trainer.pess_beta, dtype=torch.float32, device=self.device),
            "hindsight/c_cal": torch.tensor(c_cal, dtype=torch.float32, device=self.device),
            "hindsight/share_ema": torch.tensor(
                1.0 if hindsight.share_ema is None else hindsight.share_ema, dtype=torch.float32, device=self.device
            ),
            "hindsight/dropped_probes": torch.tensor(float(hindsight.dropped_probes), dtype=torch.float32, device=self.device),
        }


def save_checkpoint(
    path: Path,
    args: Args,
    global_step: int,
    iteration: int,
    agent: BayesianZsReadoutAgentV12,
    obs_norm: TrackingPooledObsNorm,
    reason: str,
):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "version": 12,
            "implementation_sha256": IMPLEMENTATION_SHA256,
            "args": vars(args),
            "global_step": int(global_step),
            "iteration": int(iteration),
            "agent": agent.state_dict(),
            "obs_norm": {
                "means": obs_norm.means.copy(),
                "variances": obs_norm.variances.copy(),
                "counts": obs_norm.counts.copy(),
            },
            "checkpoint_reason": reason,
        },
        tmp,
    )
    os.replace(tmp, path)


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("qsd_perceptron_critic_v12 requires CUDA")
    if not (0.0 <= args.trace_lambda <= 1.0):
        raise ValueError("trace_lambda must lie in [0, 1]")
    if not (0.0 < args.rho_min < 1.0):
        raise ValueError("rho_min must lie in (0, 1)")
    if args.init_v0 <= 0.0:
        raise ValueError("init_v0 must be > 0")
    if args.trunk_damp_mult <= 0.0:
        raise ValueError("trunk_damp_mult must be > 0")
    if args.zs_distill_steps < 1 or args.zs_distill_cg_iterations < 1:
        raise ValueError("zs_distill_steps and zs_distill_cg_iterations must be >= 1")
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
    if args.actor_val_pairs < 2:
        raise ValueError("actor_val_pairs must be >= 2 for paired-MC SE")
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
            raise ValueError("qsd_perceptron_critic_v12 expects flat observations")

        agent = BayesianZsReadoutAgentV12(envs, args, device)
        rollout_engine = BayesianZsReadoutRolloutEngineV12(agent, args, device)
        buffer = SimpleRecencyLAPBufferV8(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            agent.state_dim,
            agent.action_dim,
            device,
        )
        critic_trainer = PureSALECriticTrainerV9(agent, buffer, args, device)
        actor_trainer = BayesianZsReadoutActorTrainerV12(agent, args, device)
        hindsight = ExactQSDHindsightTrustV12(args)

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
            f"initialized QSD BayesianZsReadout v12: P={agent.layout.param_dim}, joint_dim={agent.layout.joint_dim}, "
            f"var_mode={args.var_mode}(v0={args.init_v0}), trunk_damp_scale={args.trunk_damp_scale}(x{args.trunk_damp_mult}), "
            f"zs_snapshot={args.zs_snapshot}(b={args.zs_distill_budget}), indexed={args.indexed}, "
            f"num_steps={args.num_steps}, hist={args.history_span}, critic_upd={args.critic_updates_per_rollout}",
            flush=True,
        )

        frame_mean = obs_norm.means[0].astype(np.float32).copy()
        frame_std = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32).copy()
        rollout_engine.set_obs_frame(frame_mean, frame_std)
        critic_trainer.set_obs_frame(frame_mean, frame_std)

        prev_done_np = np.zeros(args.num_envs, dtype=np.float32)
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
                    actions = rollout_engine.step_act(step, cur_raw_obs, prev_done_np)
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
                    prev_done_np = np.maximum(term_f, trunc_f)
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
                b_x = ((batch.fields["raw_obs"].flatten(0, 1) - critic_trainer.obs_mean) / critic_trainer.obs_std).clamp(
                    -10.0, 10.0
                )
                b_act = rollout_engine.rollout_a_unit.reshape(args.batch_size, -1)
                prefit_chunks = []
                for s0 in range(0, args.batch_size, 1024):
                    q_out = agent.q_values(b_x[s0 : s0 + 1024], b_act[s0 : s0 + 1024], target=False)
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
                    rollout_engine.rollout_a_unit,
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
                )

            if stopping["signal"] is not None:
                break

            actor_ready = critic_trainer.updates > 0
            critic_metrics_acc = torch.zeros_like(critic_trainer.block_metrics)
            actor_metrics = {}
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    cm_rnd, _ = critic_trainer.train_round(round_updates)
                    critic_metrics_acc.add_(cm_rnd / float(args.num_rounds))
                with timer.span("update"):
                    last_round = rnd == (args.num_rounds - 1)
                    if last_round:
                        hindsight.update(actor_trainer._eval_mv_heads, critic_trainer.obs_mean, critic_trainer.obs_std)
                        beta_pess, pess_gate = hindsight.pessimism()
                        critic_trainer.set_pessimism(beta_pess, pess_gate)
                    if actor_ready:
                        actor_metrics = actor_trainer.update(
                            buffer,
                            critic_trainer,
                            hindsight,
                            record_hindsight=last_round,
                            skip_distill=(rnd > 0),
                        )

            with timer.span("diagnostics"), torch.no_grad():
                diag = {
                    **{f"critic/{name}": val for name, val in zip(critic_trainer.metric_names, critic_metrics_acc)},
                    "critic/prefit_ev": prefit_ev,
                    **actor_metrics,
                }
                scalars = gather_metrics(diag)

            now = time.perf_counter()
            sps = int((global_step - interval_step) / max(now - interval_start, 1e-6))
            interval_start, interval_step = now, global_step
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("training/critic_updates", critic_trainer.updates, global_step)
            writer.add_scalar("training/target_version", critic_trainer.target_version, global_step)
            for tag, val in scalars.items():
                writer.add_scalar(tag, val, global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()

            if iteration <= 6 or iteration % 10 == 0:
                print(
                    f"iter={iteration} step={global_step} sps={sps} "
                    f"kl={scalars.get('actor/kl_joint', 0.0):.4f}(m={scalars.get('actor/kl_mean', 0.0):.3f},d={scalars.get('actor/kl_delta', 0.0):.3f})/{scalars.get('actor/kl_radius', 0.0):.3f} "
                    f"eps={scalars.get('actor/kl_eps', 0.0):.3f} ef/eh={scalars.get('hindsight/kl_ratio', 4.0):.2f} "
                    f"dist={scalars.get('actor/zs_distill_kl_before', 0.0):.2f}->{scalars.get('actor/zs_distill_kl_after', 0.0):.4f}(t={scalars.get('actor/zs_distill_tau', 0.0):.2f},s={scalars.get('actor/zs_distill_steps', 0.0):.0f}) "
                    f"lag={scalars.get('sale/actor_encoder_lag', 0.0):.3f} "
                    f"beh_kl={scalars.get('policy/behavior_kl_from_mean', 0.0):.2f} "
                    f"pcg={scalars.get('actor/pcg_iters', 0.0):.0f}({scalars.get('actor/pcg_res', 0.0):.1e}) "
                    f"v_sd={scalars.get('policy/v_sqrt_mean', 0.0):.3f}(cv={scalars.get('policy/v_cv', 0.0):.2f}) "
                    f"astd={scalars.get('actor/action_std_induced', 0.0):.3f} "
                    f"w1={scalars.get('policy/w1_norm', 0.0):.1f} w2h={scalars.get('policy/w2_h_norm', 0.0):.1f} w2z={scalars.get('policy/w2_z_norm', 0.0):.1f} "
                    f"dtr={scalars.get('actor/d_trunk', 0.0):.2e} td={scalars['critic/absolute_td']:.2f} "
                    f"B={scalars.get('hindsight/b_last', 0.5):.2f} beta={scalars.get('hindsight/pess_beta', 0.0):.2f} "
                    f"ccal={scalars.get('hindsight/c_cal', 1.0):.2f}",
                    flush=True,
                )

            if args.save_model and args.checkpoint_interval > 0 and global_step >= next_checkpoint:
                save_checkpoint(
                    run_dir / f"checkpoint_{global_step}.pt", args, global_step, iteration, agent, obs_norm, "periodic"
                )
                last_saved_step = global_step
                next_checkpoint += args.checkpoint_interval

        if args.save_model and global_step > 0:
            reason = "signal" if stopping["signal"] is not None else "final"
            if last_saved_step != global_step:
                save_checkpoint(run_dir / f"checkpoint_{global_step}.pt", args, global_step, iteration, agent, obs_norm, reason)
            save_checkpoint(run_dir / "checkpoint.pt", args, global_step, iteration, agent, obs_norm, reason)
            print(f"saved final checkpoint ({reason}) at global_step={global_step}", flush=True)


if __name__ == "__main__":
    main()
