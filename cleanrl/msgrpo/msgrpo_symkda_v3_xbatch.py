# Multi-Span-Batch GRPO v3 Cross-Batch Recurrence (Coupled S_R Return-Progress + S_pi Logit Memory).
#
# Solves ALL FOUR bottlenecks diagnosed from v1/v2 (cleanrl/msgrpo/FAMILY.md):
# 1. Cross-Batch Blindness -> Coupled critic-free Closed-Form KDA State-Return Memory S_{R,b}
#    and Prior-Policy Memory S_{mu,b} over a fixed nonlinear random-feature basis phi_r(obs, age_norm):
#      * R_prev(s, t) = S_{R,b-1} @ phi_r(obs, age_norm): strictly causal expected MC return
#        from prior batches -> delta_R_xbatch = (G_b - R_prev) / std_G measures TRUE cross-batch
#        progress (positive iff Batch b beat prior batches at state s!).
#      * mu_prev(s, t) = S_{mu,b-1} @ phi_r(obs, age_norm) -> delta_mu = mu_b - mu_prev measures
#        how the policy actually moved at state s since prior batches!
#      * Optional --use-sr-baseline: uses strictly unbiased Leave-One-Episode-Out + prior S_{R,b-1}
#        ridge prediction as the state-conditioned critic-free GRPO baseline (eliminating
#        Var(V(s_{e,t})) without adding an SGD critic network!).
# 2. Static DC Shortcut -> Strictly odd torch.tanh + explicit batch-mean centering (E[V] == 0).
# 3. Rotating Hidden-Trunk Bottleneck -> Direct additive policy-logit injection
#    (delta_logit_alpha, delta_logit_beta) via LogitMemoryResidualActor + FusedSoftMemoryHostMirror.
# 4. Throughput -> Built on cleanrl/msgrpo/fast_ops.py (~50k+ SPS, ~2.5 min per 8M run).
import math
import os
import random
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.msgrpo.fast_ops import (
    FastBatchSnapshotObsNorm,
    FastMCAdvantageEngine,
    FastZeroBiasDepthwiseConv1d,
    FusedSoftMemoryHostMirror,
)
from cleanrl.msgrpo.grpo_continuous_action_control_v1 import (
    compute_clip_bounds,
    layer_init,
    make_training_env,
)
from cleanrl.msgrpo.msgrpo_continuous_action_symkda_v1 import (
    beta_kl_mean,
    beta_mean_and_log_std,
    pearson_corr,
)
from cleanrl.msgrpo.msgrpo_continuous_action_symkda_v2 import soft_rms_squash
from cleanrl.msgrpo.msgrpo_symkda_v3_strict import LogitMemoryResidualActor
from cleanrl.shared.ppo_loop import device_minibatches, explained_variance, gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import episode_horizon
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    capture_video: bool = False
    save_model: bool = False

    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    learning_rate: float = 0.0024
    memory_lr: float = 0.0012
    num_envs: int = 16
    num_steps: int = 1000
    anneal_lr: bool = True
    gamma: float = 0.99
    trajectory_level_adv: bool = False
    num_minibatches: int = 1
    update_epochs: int = 10
    writer_epochs: int = 2
    clip_mode: str = "ripo_upper"
    isometric_rms: float = 0.3
    ripo_max_ratio: float = 1.6
    clip_coef: float = 0.2
    clip_coef_upper: float = 0.28
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    # Cross-batch KDA Return & Policy-Delta State (S_R, S_mu)
    sr_dim: int = 128
    """fixed nonlinear basis dimension for closed-form cross-batch return/policy memory"""
    sr_decay: float = 0.65
    """inter-batch exponential decay for S_R / S_mu (~3-batch memory window)"""
    sr_lambda: float = 1.0
    """ridge anchor precision for S_R / S_mu"""
    use_sr_baseline: bool = False
    """if True, use strictly unbiased Leave-One-Episode-Out + prior S_{R,b-1} as GRPO baseline"""

    # Cross-batch Policy/Exploration KDA Memory (S_pi)
    span_len: int = 4
    mem_heads: int = 4
    mem_dk: int = 32
    mem_dv: int = 32
    mem_encoder_dim: int = 128
    forget_bias_init: float = 1.5
    lambda_floor: float = 1e-2
    salience_tau: float = 1e-2
    mem_gate_init: float = 0.05

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


class CrossBatchReturnPolicyTracker(nn.Module):
    """Critic-free closed-form Batch-Symmetric KDA tracking expected MC return S_R and policy S_mu.

    Uses a fixed (non-SGD) nonlinear orthogonal+tanh+Fourier basis phi_r(obs, age_norm) so there is
    zero SGD value network and zero coordinate drift across batches.
    """

    def __init__(self, obs_dim: int, act_dim: int, basis_dim: int = 128, decay: float = 0.65, ridge_lam: float = 1.0):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.basis_dim = basis_dim
        self.decay = float(decay)
        self.ridge_lam = float(ridge_lam)
        in_dim = obs_dim + 1  # (obs, age_norm)
        # Fixed orthogonal random nonlinear features (half tanh, half sin/cos RFF + constant 1)
        half = (basis_dim - 1) // 2
        rem = basis_dim - 1 - half
        W_tanh = torch.empty(in_dim, half)
        nn.init.orthogonal_(W_tanh, gain=1.0)
        b_tanh = torch.linspace(-0.5, 0.5, half)
        W_rff = torch.randn(in_dim, rem) * (0.5 / math.sqrt(in_dim))
        b_rff = torch.rand(rem) * (2.0 * math.pi)
        self.register_buffer("W_tanh", W_tanh)
        self.register_buffer("b_tanh", b_tanh)
        self.register_buffer("W_rff", W_rff)
        self.register_buffer("b_rff", b_rff)
        self.register_buffer("eye_r", torch.eye(basis_dim, dtype=torch.float32))
        # Persistent recurrent KDA state across batches (1 + act_dim targets: [G, mu_1..mu_d])
        self.register_buffer("S_rmu", torch.zeros(1 + act_dim, basis_dim, dtype=torch.float32))
        self.register_buffer("C_r", torch.zeros(basis_dim, basis_dim, dtype=torch.float32))
        self.initialized = False

    @torch.no_grad()
    def features(self, obs_tn: torch.Tensor, age_norm_tn: torch.Tensor) -> torch.Tensor:
        """Compute normalized basis phi_r(obs, age_norm) of shape (T, N, D)."""
        x = torch.cat((obs_tn, age_norm_tn.unsqueeze(-1)), dim=-1)
        f1 = torch.tanh(x @ self.W_tanh + self.b_tanh)
        f2 = torch.cos(x @ self.W_rff + self.b_rff)
        ones = torch.ones_like(age_norm_tn).unsqueeze(-1)
        phi = torch.cat((ones, f1, f2), dim=-1)
        return phi / math.sqrt(float(self.basis_dim))

    @torch.no_grad()
    def predict_prior(self, phi_tn: torch.Tensor):
        """Strictly causal prior-batch prediction (R_prev, mu_prev) from S_{b-1}."""
        pred = torch.einsum("cd,tnd->tnc", self.S_rmu, phi_tn)
        return pred[..., 0], pred[..., 1:]

    @torch.no_grad()
    def compute_loo_return_baseline(
        self, phi_tn: torch.Tensor, returns_tn: torch.Tensor, valid_tn: torch.Tensor
    ) -> torch.Tensor:
        """Strictly unbiased Leave-One-Episode-Out ridge baseline anchored to prior S_{R,b-1}.

        For each env e in 0..N-1, fits S_R^{(-e)} on prior S_{R,b-1} plus all OTHER envs e' != e,
        then predicts b_{e,t} = S_R^{(-e)} @ phi_{e,t}. Zero data leakage from env e!
        """
        T, N, D = phi_tn.shape
        v_tn = valid_tn.float()
        # Per-env Gram G_e (N, D, D) and cross-moment m_e (N, D)
        phi_n = phi_tn.permute(1, 0, 2)  # (N, T, D)
        v_n = v_tn.permute(1, 0)         # (N, T)
        r_n = returns_tn.permute(1, 0)   # (N, T)

        scale = float(D) / v_tn.sum().clamp(min=1.0)
        phi_w = phi_n * (v_n * scale).unsqueeze(-1)
        G_env = torch.bmm(phi_n.transpose(1, 2), phi_w)              # (N, D, D)
        m_env = torch.bmm(phi_w.transpose(1, 2), r_n.unsqueeze(-1)).squeeze(-1)  # (N, D)

        # Compute leave-one-env-out sums in float64 to prevent catastrophic cancellation
        G_env64 = G_env.double()
        m_env64 = m_env.double()
        G_all = G_env64.sum(dim=0, keepdim=True)  # (1, D, D)
        m_all = m_env64.sum(dim=0, keepdim=True)  # (1, D)
        G_loo = ((G_all - G_env64) * (float(N) / max(float(N - 1), 1.0))).float()
        m_loo = ((m_all - m_env64) * (float(N) / max(float(N - 1), 1.0))).float()

        # Anchor to decayed prior S_{R,b-1} (strictly independent of env e!)
        S_r_prior = self.S_rmu[0]  # (D,)
        lam = self.ridge_lam
        A_loo = lam * self.eye_r.unsqueeze(0) + G_loo  # (N, D, D)
        rhs_loo = (lam * S_r_prior.unsqueeze(0) + m_loo).unsqueeze(-1)  # (N, D, 1)
        L_chol = torch.linalg.cholesky(A_loo)
        S_r_loo = torch.cholesky_solve(rhs_loo, L_chol).squeeze(-1)  # (N, D)
        return torch.einsum("nd,ntd->tn", S_r_loo, phi_n)

    @torch.no_grad()
    def update(self, phi_tn: torch.Tensor, returns_tn: torch.Tensor, mu_tn: torch.Tensor, valid_tn: torch.Tensor):
        """One closed-form Batch-Symmetric KDA update of (S_R, S_mu)."""
        T, N, D = phi_tn.shape
        L = T * N
        phi_flat = phi_tn.reshape(L, D)
        v_flat = valid_tn.reshape(L)
        targets = torch.cat((returns_tn.reshape(L, 1), mu_tn.reshape(L, self.act_dim)), dim=-1)  # (L, 1+A)

        scale = float(D) / v_flat.sum().clamp(min=1.0)
        phi_w = phi_flat * (v_flat * scale).unsqueeze(-1)
        G_b = phi_flat.T @ phi_w     # (D, D)
        M_b = targets.T @ phi_w      # (1+A, D)

        if not self.initialized:
            A_mat = self.ridge_lam * self.eye_r + G_b
            L_chol = torch.linalg.cholesky(A_mat)
            self.S_rmu.copy_(torch.cholesky_solve(M_b.T, L_chol).T)
            self.C_r.copy_(G_b)
            self.initialized = True
        else:
            # Exact exponentially-weighted RLS anchored to prior S_rmu: C_b = decay * C_{b-1} + G_b
            lam = self.ridge_lam
            A_mat = lam * self.eye_r + self.decay * self.C_r + G_b
            RHS = (lam * self.eye_r + self.decay * self.C_r) @ self.S_rmu.T + M_b.T
            L_chol = torch.linalg.cholesky(A_mat)
            self.S_rmu.copy_(torch.cholesky_solve(RHS, L_chol).T)
            self.C_r.mul_(self.decay).add_(G_b)


class CrossBatchSymKDAMemory(nn.Module):
    """Strictly odd, zero-mean Batch-Symmetric KDA over TRUE cross-batch progress & policy deltas."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_heads: int = 4,
        head_dim_k: int = 32,
        head_dim_v: int = 32,
        encoder_dim: int = 128,
        forget_bias_init: float = 1.5,
        lambda_floor: float = 1e-2,
        salience_tau: float = 1e-2,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_heads = num_heads
        self.head_dim_k = head_dim_k
        self.head_dim_v = head_dim_v
        self.encoder_dim = encoder_dim
        self.lambda_floor = float(lambda_floor)
        self.salience_tau = float(salience_tau)

        # Cross-batch outcome features:
        # delta_mu (A) + z (A) + tanh(0.5*z*dR) (A) + tanh(0.25*(z^2-1)*dR) (A) + tanh(0.5*delta_mu*dR) (A) + tanh(0.5*dR) (1)
        d_out = 5 * act_dim + 1
        self.val_in = layer_init(nn.Linear(d_out, encoder_dim, bias=False), std=math.sqrt(2.0))
        self.temp_conv = FastZeroBiasDepthwiseConv1d(encoder_dim, kernel_size=5)
        self.val_proj = layer_init(nn.Linear(encoder_dim, num_heads * head_dim_v, bias=False), std=1.0)

        d_sal = d_out + 1
        self.beta_net = nn.Sequential(
            layer_init(nn.Linear(d_sal, 64), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(64, num_heads), std=0.1, bias_const=0.0),
        )

        self.key_net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(64, num_heads * head_dim_k), std=1.0),
        )
        self.query_net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(64, num_heads * head_dim_k), std=1.0),
        )
        with torch.no_grad():
            for qp, kp in zip(self.query_net.parameters(), self.key_net.parameters()):
                qp.copy_(kp)

        self.forget_proj = layer_init(nn.Linear(2 * encoder_dim, num_heads * head_dim_k), std=0.05, bias_const=0.0)
        self.forget_bias = nn.Parameter(torch.full((num_heads, head_dim_k), float(forget_bias_init)))
        self.lambda_proj = layer_init(nn.Linear(2 * encoder_dim, num_heads), std=0.05, bias_const=0.0)
        self.lambda_bias = nn.Parameter(torch.zeros(num_heads))
        self.read_dim = num_heads * head_dim_v
        self.register_buffer("eye_k", torch.eye(head_dim_k, dtype=torch.float32).unsqueeze(0))

    def initial_state(self, device):
        return torch.zeros((self.num_heads, self.head_dim_v, self.head_dim_k), dtype=torch.float32, device=device)

    def encode_keys(self, obs_flat: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.key_net(obs_flat).view(-1, self.num_heads, self.head_dim_k), p=2, dim=-1)

    def encode_queries(self, obs_flat: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.query_net(obs_flat).view(-1, self.num_heads, self.head_dim_k), p=2, dim=-1)

    def read(self, obs_flat: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        q = self.encode_queries(obs_flat)
        return torch.einsum("hvk,bhk->bhv", S, q).reshape(obs_flat.shape[0], self.read_dim)

    def step_batch(
        self, S_prev, obs_tn, a_native_tn, mu_tn, log_std_tn, delta_mu_tn, delta_r_tn, valid_tn, ep_ids_tn, *, single_episode: bool = False
    ):
        T, N, _ = obs_tn.shape
        L = T * N
        H, dk, dv = self.num_heads, self.head_dim_k, self.head_dim_v

        sigma_tn = torch.exp(log_std_tn).clamp(min=1e-4)
        z_tn = ((a_native_tn - mu_tn) / sigma_tn).clamp(-5.0, 5.0)
        dmu_s = (delta_mu_tn / sigma_tn).clamp(-5.0, 5.0)
        dr_u = delta_r_tn.unsqueeze(-1)

        grad_mu_sig = torch.tanh(0.5 * z_tn * dr_u)
        grad_var_sig = torch.tanh(0.25 * (z_tn * z_tn - 1.0) * dr_u)
        xbatch_mom = torch.tanh(0.5 * dmu_s * dr_u)  # Cross-batch line-search momentum!
        dr_sig = torch.tanh(0.5 * dr_u)
        x_out = torch.cat((dmu_s, z_tn, grad_mu_sig, grad_var_sig, xbatch_mom, dr_sig), dim=-1)

        h0 = torch.tanh(self.val_in(x_out))
        h_conv = self.temp_conv(h0, ep_ids_tn, valid_tn, single_episode=single_episode)
        u_tnc = torch.tanh(soft_rms_squash(h_conv))

        u_flat = u_tnc.reshape(L, self.encoder_dim)
        obs_flat = obs_tn.reshape(L, self.obs_dim)
        valid_flat = valid_tn.reshape(L)
        v_denom = valid_flat.sum().clamp(min=1.0)

        u_mean = (u_flat * valid_flat.unsqueeze(-1)).sum(dim=0) / v_denom
        u_var = (((u_flat - u_mean) ** 2) * valid_flat.unsqueeze(-1)).sum(dim=0) / v_denom
        c_b = torch.cat((u_mean, torch.sqrt(u_var + 1e-6)), dim=0)

        a_b = torch.sigmoid(self.forget_proj(c_b).view(H, dk) + self.forget_bias)
        lambda_b = F.softplus(self.lambda_proj(c_b) + self.lambda_bias) + self.lambda_floor

        K = self.encode_keys(obs_flat)
        V = soft_rms_squash(self.val_proj(u_flat).view(L, H, dv))
        V_mean = (V * valid_flat[:, None, None]).sum(dim=0, keepdim=True) / v_denom
        V = (V - V_mean) * valid_flat[:, None, None]

        x_sal = torch.cat((x_out.reshape(L, -1), delta_r_tn.abs().reshape(L, 1)), dim=-1)
        beta = F.softplus(self.beta_net(x_sal)) * valid_flat.unsqueeze(-1)
        w = (float(dk) * beta) / (beta.sum(dim=0, keepdim=True) + self.salience_tau)

        K_h = K.permute(1, 0, 2).float()
        V_h = V.permute(1, 0, 2).float()
        w_h = w.permute(1, 0).float()
        Kw = K_h * w_h.unsqueeze(-1)

        G_b = torch.bmm(K_h.transpose(1, 2), Kw)
        M_b = torch.bmm(V_h.transpose(1, 2), Kw)

        S_bar = S_prev.float() * a_b.float()[:, None, :]
        lam = lambda_b.float()[:, None, None]
        L_chol = torch.linalg.cholesky(lam * self.eye_k + G_b)
        S_next = torch.cholesky_solve((lam * S_bar + M_b).transpose(-1, -2), L_chol).transpose(-1, -2)
        return S_next, (a_b.detach(), lambda_b.detach(), beta.detach())


class XBatchSymKDAGRPOAgent(nn.Module):
    def __init__(self, envs, args: Args):
        super().__init__()
        space = envs.single_action_space
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        self.register_buffer("log_action_scale", self.action_scale.log())

        self.memory = CrossBatchSymKDAMemory(
            obs_dim=self.obs_dim, act_dim=self.action_dim,
            num_heads=args.mem_heads, head_dim_k=args.mem_dk, head_dim_v=args.mem_dv,
            encoder_dim=args.mem_encoder_dim, forget_bias_init=args.forget_bias_init,
            lambda_floor=args.lambda_floor, salience_tau=args.salience_tau,
        )
        self.actor = LogitMemoryResidualActor(
            observation_dim=self.obs_dim, output_dim=2 * self.action_dim,
            read_dim=self.memory.read_dim, output_std=0.01, mem_gate_init=args.mem_gate_init,
        )

    def actor_trunk_parameters(self):
        return (
            list(self.actor.first.parameters())
            + list(self.actor.second.parameters())
            + list(self.actor.head.parameters())
            + [self.actor.readout_gain]
        )

    def memory_system_parameters(self):
        return (
            list(self.memory.parameters())
            + list(self.actor.mem_proj.parameters())
            + [self.actor.mem_gate]
        )

    @torch.no_grad()
    def normalize_matrices(self):
        for stage in (self.actor.first, self.actor.second):
            branch = stage[0]
            for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
        weight = self.actor.head[0].weight
        weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_policy_logits(self, x: torch.Tensor, S: torch.Tensor, has_memory: float = 1.0):
        if has_memory == 0.0:
            return self.actor(x, None, 0.0), None
        m_val = self.memory.read(x, S)
        return self.actor(x, m_val, has_memory), m_val

    def get_policy(self, x: torch.Tensor, S: torch.Tensor, has_memory: float = 1.0):
        logits, m_val = self.get_policy_logits(x, S, has_memory)
        alpha, beta = (F.softplus(logits) + 1.0).chunk(2, dim=-1)
        return alpha, beta, m_val

    def action_logprob(self, alpha, beta, native_action):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)


def unroll_xbatch_span(memory: CrossBatchSymKDAMemory, S_anchor, ring_buf, obs_norm, *, single_episode: bool = False):
    S = S_anchor
    last_stats = None
    for rec in ring_buf:
        obs_tn = obs_norm.transform_torch(rec["raw_obs"])
        S, last_stats = memory.step_batch(
            S, obs_tn, rec["a_native"], rec["mu"], rec["log_std"],
            rec["delta_mu"], rec["delta_r"], rec["valid"], rec["ep_ids"], single_episode=single_episode,
        )
    return S, last_stats


def xbatch_grpo_loss(agent, observations, native_actions, old_logprobs, lo, hi, advantages, valid_mask, S, has_memory: float, args: Args):
    alpha, beta, _ = agent.get_policy(observations, S, has_memory)
    distribution = Beta(alpha, beta, validate_args=False)
    newlogprob = (distribution.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    clipped_ratio = torch.clamp(logratio, lo, hi).exp()
    per_sample_pg = torch.max(-advantages * ratio, -advantages * clipped_ratio)
    denom = valid_mask.sum().clamp(min=1.0)
    pg_loss = (per_sample_pg * valid_mask).sum() / denom
    entropy_loss = (entropy * valid_mask).sum() / denom
    loss = pg_loss - args.ent_coef * entropy_loss
    with torch.no_grad():
        old_approx_kl = ((-logratio) * valid_mask).sum() / denom
        approx_kl = (((ratio - 1.0) - logratio) * valid_mask).sum() / denom
        clipfrac = (((logratio < lo) | (logratio > hi)).float() * valid_mask).sum() / denom
    return loss, torch.stack((pg_loss.detach(), entropy_loss.detach(), old_approx_kl, approx_kl, clipfrac))


def validate_args(args: Args) -> Args:
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0 or args.span_len <= 0 or args.writer_epochs < 0 or not args.cuda:
        raise ValueError("invalid arguments")
    if args.env_id == "HalfCheetah-v4" and args.num_steps < episode_horizon(args.env_id):
        raise ValueError("HalfCheetah-v4 full-MC MS-GRPO requires num_steps >= 1000")
    return args


def main():
    args = validate_args(tyro.cli(Args))
    configure_runtime(cudnn_deterministic=args.torch_deterministic,
                      matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id)
    warmup_transitions = args.num_envs * horizon
    args.num_iterations = (args.total_timesteps - warmup_transitions) // args.batch_size

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = XBatchSymKDAGRPOAgent(envs, args).to(device)
        sr_tracker = CrossBatchReturnPolicyTracker(
            obs_dim=agent.obs_dim, act_dim=agent.action_dim,
            basis_dim=args.sr_dim, decay=args.sr_decay, ridge_lam=args.sr_lambda,
        ).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()

        actor_params = tuple(agent.actor_trunk_parameters())
        mem_params = tuple(agent.memory_system_parameters())
        optimizer = optim.Adam(
            [{"params": actor_params, "lr": args.learning_rate}, {"params": mem_params, "lr": args.memory_lr}],
            eps=1e-5, fused=True,
        )

        def loss_fn_mem(obs, nat, old_lp, lo, hi, adv, valid, S):
            return xbatch_grpo_loss(agent, obs, nat, old_lp, lo, hi, adv, valid, S, 1.0, args)

        def loss_fn_nomem(obs, nat, old_lp, lo, hi, adv, valid, S):
            return xbatch_grpo_loss(agent, obs, nat, old_lp, lo, hi, adv, valid, S, 0.0, args)

        if args.compile:
            loss_fn_mem_frozen = torch.compile(loss_fn_mem, mode=args.compile_mode, fullgraph=True, dynamic=False)
            loss_fn_nomem_compiled = torch.compile(loss_fn_nomem, mode=args.compile_mode, fullgraph=True, dynamic=False)
        else:
            loss_fn_mem_frozen = loss_fn_mem
            loss_fn_nomem_compiled = loss_fn_nomem

        obs_shape = envs.single_observation_space.shape
        host_actor = FusedSoftMemoryHostMirror(agent, args.num_envs, logit_injection=True)
        action_low, action_high = (b.cpu().numpy() for b in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device,
            non_blocking=args.non_blocking_transfers,
            fields={"raw_observations": obs_shape, "native_actions": (agent.action_dim,)},
        )
        resources.callback(transfer.close)
        obs_norm = FastBatchSnapshotObsNorm(args.num_envs, obs_shape, device)
        mc_engine = FastMCAdvantageEngine(args.num_steps, args.num_envs, args.gamma, device)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 5), device=device)
        grad_norms = torch.empty((max_updates, 2), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()

        raw_obs, _ = envs.reset(seed=args.seed)
        warm_obs = obs_norm.warmup_step(raw_obs)
        for _ in range(horizon):
            _, warm_action = act(warm_obs)
            raw_obs, _, terms, truncs, infos = envs.step(warm_action)
            warm_obs = obs_norm.warmup_step(raw_obs, terms, truncs, infos)
        obs_norm.snapshot()
        global_step = warmup_transitions
        raw_next_obs, _ = envs.reset(seed=args.seed + 1)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        fixed_horizon_sync = args.env_id == "HalfCheetah-v4" and args.num_steps == horizon
        S_anchor = agent.memory.initial_state(device)
        ring_buf = deque()
        zero_scalar = torch.zeros((), dtype=torch.float32, device=device)

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / args.num_iterations
                optimizer.param_groups[0]["lr"] = frac * args.learning_rate
                optimizer.param_groups[1]["lr"] = frac * args.memory_lr

            has_mem = len(ring_buf) > 0
            with timer.span("mem_unroll"), torch.no_grad():
                S_rollout = unroll_xbatch_span(agent.memory, S_anchor, ring_buf, obs_norm, single_episode=fixed_horizon_sync)[0] if has_mem else S_anchor
            host_actor.refresh(S_rollout, has_memory=has_mem)

            if not fixed_horizon_sync and iteration > 1:
                raw_next_obs, _ = envs.reset(seed=args.seed + iteration)

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    raw_step = raw_next_obs
                    obs_step = obs_norm.transform_np(raw_step)
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    transfer.push(step, raw_reward, terms, truncs, raw_observations=raw_step, native_actions=native)
                global_step += args.num_envs
                for info in infos.get("final_info", ()):
                    if info and "episode" in info:
                        ep_r = float(info["episode"]["r"])
                        print(f"global_step={global_step}, episodic_return={ep_r}")
                        writer.add_scalar("charts/episodic_return", ep_r, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            with timer.span("mc_adv"), torch.no_grad():
                batch = transfer.upload()
                raw_obs_tn = batch.fields["raw_observations"].clone()
                native_tn = batch.fields["native_actions"].clone()
                obs_tn = obs_norm.transform_torch(raw_obs_tn)
                b_obs = obs_tn.flatten(0, 1)
                b_native = native_tn.flatten(0, 1)
                if has_mem:
                    b_alpha, b_beta, b_mval = agent.get_policy(b_obs, S_rollout, 1.0)
                    b_logprobs = agent.action_logprob(b_alpha, b_beta, b_native)
                    a0, b0, _ = agent.get_policy(b_obs, S_anchor, 0.0)
                    ablation_kl = beta_kl_mean(b_alpha, b_beta, a0, b0)
                    read_norm = torch.linalg.vector_norm(b_mval, dim=-1).mean()
                else:
                    b_alpha, b_beta, _ = agent.get_policy(b_obs, S_anchor, 0.0)
                    b_logprobs = agent.action_logprob(b_alpha, b_beta, b_native)
                    ablation_kl = zero_scalar
                    read_norm = zero_scalar
                b_lo, b_hi = compute_clip_bounds(b_alpha, b_beta, b_native, args)
                rloo_adv, returns, valid_mask, ep_ages, ep_ids_tn = mc_engine.compute(
                    batch.rewards, batch.terminations, batch.truncations,
                    trajectory_level_adv=args.trajectory_level_adv, is_fixed_sync=fixed_horizon_sync,
                )
                age_norm_tn = ep_ages.float() / float(horizon)
                mu_tn, log_std_tn = beta_mean_and_log_std(
                    b_alpha.view(args.num_steps, args.num_envs, agent.action_dim),
                    b_beta.view(args.num_steps, args.num_envs, agent.action_dim),
                )

                # Cross-batch return-progress & policy-delta computation (strictly causal!)
                phi_r = sr_tracker.features(obs_tn, age_norm_tn)
                if sr_tracker.initialized:
                    r_prev, mu_prev = sr_tracker.predict_prior(phi_r)
                    ev_prev = explained_variance(r_prev.flatten(), returns.flatten())
                    raw_dr = returns - r_prev
                    dr_scale = returns.std(unbiased=False) + 1e-8
                    delta_r_xbatch = (raw_dr / dr_scale) * valid_mask
                    delta_mu_tn = (mu_tn - mu_prev) * valid_mask.unsqueeze(-1)
                    xbatch_progress_mean = (raw_dr * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
                else:
                    ev_prev = zero_scalar
                    delta_r_xbatch = rloo_adv
                    delta_mu_tn = torch.zeros_like(mu_tn)
                    xbatch_progress_mean = zero_scalar

                r_loo = sr_tracker.compute_loo_return_baseline(phi_r, returns, valid_mask)
                ev_loo = explained_variance(r_loo.flatten(), returns.flatten())
                if args.use_sr_baseline:
                    raw_sr_adv = (returns - r_loo) * valid_mask
                    # Center & scale globally (Dr. GRPO style, zero-mean across batch)
                    v_cnt = valid_mask.sum().clamp(min=1.0)
                    sr_mean = raw_sr_adv.sum() / v_cnt
                    sr_centered = (raw_sr_adv - sr_mean) * valid_mask
                    sr_std = torch.sqrt((sr_centered ** 2).sum() / v_cnt) + 1e-8
                    advantages = sr_centered / sr_std
                else:
                    advantages = rloo_adv

                b_advantages = advantages.flatten().clone()
                b_valid = valid_mask.flatten().clone()
                b_delta_r = delta_r_xbatch.flatten().clone()

            updates = 0
            S_frozen = S_rollout
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    train_writer = has_mem and (epoch < args.writer_epochs)
                    if has_mem and args.writer_epochs > 0 and epoch == args.writer_epochs:
                        with torch.no_grad():
                            S_frozen = unroll_xbatch_span(agent.memory, S_anchor, ring_buf, obs_norm, single_episode=fixed_horizon_sync)[0]
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if train_writer:
                            S_cur, _ = unroll_xbatch_span(agent.memory, S_anchor, ring_buf, obs_norm, single_episode=fixed_horizon_sync)
                            loss, metrics = loss_fn_mem(
                                b_obs[indices], b_native[indices], b_logprobs[indices],
                                b_lo[indices], b_hi[indices], b_advantages[indices], b_valid[indices], S_cur,
                            )
                        else:
                            if args.compile:
                                torch.compiler.cudagraph_mark_step_begin()
                            fn = loss_fn_mem_frozen if has_mem else loss_fn_nomem_compiled
                            loss, metrics = fn(
                                b_obs[indices], b_native[indices], b_logprobs[indices],
                                b_lo[indices], b_hi[indices], b_advantages[indices], b_valid[indices], S_frozen,
                            )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(mem_params, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1

            with timer.span("mem_commit"), torch.no_grad():
                # Update S_R / S_mu tracker with batch b's outcomes
                sr_tracker.update(phi_r, returns, mu_tn, valid_mask)
                if has_mem:
                    S_before, _ = unroll_xbatch_span(agent.memory, S_anchor, ring_buf, obs_norm, single_episode=fixed_horizon_sync)
                    a_pre, b_pre, _ = agent.get_policy(b_obs, S_before, 1.0)
                else:
                    S_before = S_anchor
                    a_pre, b_pre, _ = agent.get_policy(b_obs, S_anchor, 0.0)
                cur_rec = {
                    "raw_obs": raw_obs_tn, "a_native": native_tn, "mu": mu_tn, "log_std": log_std_tn,
                    "delta_mu": delta_mu_tn.clone(), "delta_r": delta_r_xbatch.clone(),
                    "valid": valid_mask.clone(), "ep_ids": ep_ids_tn.clone(),
                }
                S_after, push_stats = agent.memory.step_batch(
                    S_before, obs_tn,
                    cur_rec["a_native"], cur_rec["mu"], cur_rec["log_std"],
                    cur_rec["delta_mu"], cur_rec["delta_r"], cur_rec["valid"], cur_rec["ep_ids"],
                    single_episode=fixed_horizon_sync,
                )
                a_post, b_post, _ = agent.get_policy(b_obs, S_after, 1.0)
                inter_batch_kl = beta_kl_mean(a_pre, b_pre, a_post, b_post)
                a_b_stat, lam_stat, beta_stat = push_stats
                beta_step = beta_stat.mean(dim=-1)
                beta_dr_corr = pearson_corr(beta_step, b_delta_r, b_valid)
                beta_abs_dr_corr = pearson_corr(beta_step, b_delta_r.abs(), b_valid)
                state_norm = torch.linalg.vector_norm(S_after)
                ring_buf.append(cur_rec)

            obs_norm.commit_batch(transfer._host_extra["raw_observations"])
            obs_norm.snapshot()

            if len(ring_buf) > args.span_len:
                with timer.span("mem_commit"), torch.no_grad():
                    oldest = ring_buf.popleft()
                    S_anchor, _ = agent.memory.step_batch(
                        S_anchor, obs_norm.transform_torch(oldest["raw_obs"]),
                        oldest["a_native"], oldest["mu"], oldest["log_std"],
                        oldest["delta_mu"], oldest["delta_r"], oldest["valid"], oldest["ep_ids"],
                        single_episode=fixed_horizon_sync,
                    )
                    S_anchor = S_anchor.detach()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/entropy": last[1],
                "losses/old_approx_kl": last[2],
                "losses/approx_kl": last[3],
                "losses/clipfrac": update_metrics[:updates, 4].mean(),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/memory_preclip_norm": grad_norms[:updates, 1].mean(),
                "sr/explained_variance_prev": ev_prev,
                "sr/explained_variance_loo": ev_loo,
                "sr/xbatch_progress_mean": xbatch_progress_mean,
                "mem/ablation_kl": ablation_kl,
                "mem/inter_batch_kl": inter_batch_kl,
                "mem/read_norm": read_norm,
                "mem/state_norm": state_norm,
                "mem/mem_gate": torch.tanh(agent.actor.mem_gate.detach()),
                "mem/forget_gate_mean": a_b_stat.mean(),
                "mem/forget_gate_std": a_b_stat.std(unbiased=False),
                "mem/lambda_mean": lam_stat.mean(),
                "mem/beta_dr_corr": beta_dr_corr,
                "mem/beta_abs_dr_corr": beta_abs_dr_corr,
            })
            if any(not np.isfinite(val) for name, val in logged.items() if not name.startswith("sr/explained")):
                raise FloatingPointError("nonfinite v3_xbatch learner metrics")
            for name, val in logged.items():
                writer.add_scalar(name, val, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
            interval_start, interval_step = time.perf_counter(), global_step

        transfer.close()
        envs.close()
    finally:
        resources.close()


if __name__ == "__main__":
    main()
