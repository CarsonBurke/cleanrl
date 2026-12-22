# Multi-Span-Batch GRPO Fork 2B/2C: Deep-Kernel Batch-Symmetric KDA-LSTD(lambda) + Precision-Matrix UCB.
#
# Replaces PPO's SGD critic MLP entirely with an inter-batch closed-form Batch-Symmetric KDA-LSTD(lambda)
# value memory over a learned Deep-Kernel feature encoder phi_theta(obs) = [1, unit_rms(MLP(obs))] -> R^D:
# 1. Zero SGD critic lag & zero value-epoch overfitting: every iteration solves the exact multi-batch
#    Leave-One-Episode-Out (LOO) LSTD(lambda) Bellman fixed point across the span-M (M=4) ring buffer
#    re-encoded in the current phi_theta basis (zero coordinate drift, float64 LOO subtraction -> zero leak).
# 2. Zero DC shrinkage: ridge penalty is 1e-6 on DC channel 0 and `lstd_lambda` on non-DC channels 1..D-1,
#    normalized by W_tot = 1 + sum a^k. Truncations bootstrap via exact LOO w_V^{(-e)} on final observations
#    while resetting eligibility traces; eligibility traces run via zero-loop GPU bmm (~0.25 ms).
# 3. Strictly causal Option (ii) representation learning: phi_theta updates *after* batch b's advantages
#    and actor updates, minimizing SPD Cholesky LOO ridge MSE on extrinsic GAE returns (3-4 grad steps).
# 4. Optional Fork 2C decoupled precision-matrix exploration (`--epistemic-coef > 0`): reuses the exact
#    prior-batch feature Gram G_prior to compute causal GP-UCB novelty u_b(s) = phi(s)^T (lam_u I + G_prior)^-1 phi(s),
#    scaled to `epistemic_coef * std(r_norm)` and baselined by a free second RHS column V_int in batch b's LSTD!
import math
import os
import random
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.awr.ppo_continuous_action_ppo_sepclip_control_v1 import (
    ResidualHostMirror,
    ResidualMLP,
    layer_init,
)
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
    device_minibatches,
    explained_variance,
    gather_metrics,
    get_gae_fn,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm, PooledRewardNorm

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    capture_video: bool = False
    save_model: bool = False

    # Matched apples-to-apples to sepclip_control_rerun_1110 (~9,008 HalfCheetah-v4)
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    learning_rate: float = 0.0024
    phi_lr: float = 0.001
    num_envs: int = 16
    num_steps: int = 1024
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 1
    update_epochs: int = 10
    norm_adv: bool = False
    clip_coef: float = 0.2
    clip_coef_upper: float = 0.2
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    # Deep-Kernel Batch-Symmetric KDA-LSTD(lambda) Value Memory
    kda_dim: int = 128
    """total basis dimension D (1 DC channel + D-1 learned unit-RMS features)"""
    kda_hidden: int = 128
    """hidden width of phi_theta MLP"""
    kda_span: int = 4
    """span-M prior batches re-encoded in current phi_theta basis"""
    kda_decay: float = 0.5
    """exponential inter-batch decay a for prior LSTD sufficient statistics"""
    lstd_lambda: float = 0.02
    """ridge regularization on non-DC channels 1..D-1 for LSTD solve (DC channel uses 1e-6)"""
    phi_ridge_lambda: float = 0.1
    """ridge regularization on non-DC channels 1..D-1 for Option (ii) Cholesky phi_theta training"""
    phi_steps: int = 4
    """strictly causal Option (ii) meta-LOO gradient steps on phi_theta after actor update"""

    # Fork 2C: Precision-Matrix Elliptical Epistemic Exploration u_b(s)
    epistemic_coef: float = 0.0
    """if > 0, adds z-scored sqrt(u_b(s)) scaled to epistemic_coef * std(r_norm), baselined via V_int"""
    epistemic_lambda: float = 0.1
    """prior ridge anchor for P_{b-1} = (lam_u I + G_prior)^-1"""

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


class ActorOnlyAgent(nn.Module):
    """Exact ResidualMLP Beta actor from sepclip_control_v1 (NO SGD critic network)."""

    def __init__(self, envs):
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
        self.actor = ResidualMLP(self.obs_dim, 2 * self.action_dim, output_std=0.01)

    @torch.no_grad()
    def normalize_matrices(self):
        for stage in (self.actor.first, self.actor.second):
            branch = stage[0]
            for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
        weight = self.actor.head[0].weight
        weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_policy(self, x: torch.Tensor):
        alpha, beta = (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)
        return alpha, beta

    def action_logprob(self, alpha: torch.Tensor, beta: torch.Tensor, native_action: torch.Tensor):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)


class DeepKernelKDALSTD(nn.Module):
    """Deep-Kernel Batch-Symmetric KDA-LSTD(lambda) value memory + causal elliptical uncertainty."""

    def __init__(
        self,
        obs_dim: int,
        num_steps: int,
        gamma: float,
        gae_lambda: float,
        feat_dim: int = 128,
        hidden_dim: int = 128,
        lstd_lambda: float = 0.02,
        phi_ridge_lambda: float = 0.1,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.num_steps = int(num_steps)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.feat_dim = int(feat_dim)
        self.lstd_lambda = float(lstd_lambda)
        self.phi_ridge_lambda = float(phi_ridge_lambda)

        # Learned basis: channel 0 is exact DC constant 1.0; channels 1..D-1 are unit-RMS MLP features.
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, feat_dim - 1), std=1.0),
        )
        # Precompute lower-triangular trace decay matrix P_lower[t, s] = (gamma * lam)^{t - s} for t >= s
        idx = torch.arange(num_steps)
        diff = idx[:, None] - idx[None, :]  # diff[t, s] = t - s
        gl = float(gamma * gae_lambda)
        p_lower = torch.where(diff >= 0, (gl ** diff.clamp(min=0).float()), torch.zeros((num_steps, num_steps)))
        self.register_buffer("p_lower", p_lower)

        # Diagonal ridge matrices with 1e-6 on DC channel 0 (ZERO DC value shrinkage!)
        lstd_diag = torch.full((feat_dim,), float(lstd_lambda), dtype=torch.float32)
        lstd_diag[0] = 1e-6
        self.register_buffer("lstd_reg", torch.diag(lstd_diag))

        phi_diag = torch.full((feat_dim,), float(phi_ridge_lambda), dtype=torch.float32)
        phi_diag[0] = 1e-6
        self.register_buffer("phi_reg", torch.diag(phi_diag))
        self.register_buffer("eye_d", torch.eye(feat_dim, dtype=torch.float32))

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observations (..., obs_dim) -> (..., D) with [1.0, unit_rms(MLP(obs))]."""
        h = self.net(obs)
        rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ones = torch.ones(obs.shape[:-1] + (1,), dtype=h.dtype, device=h.device)
        return torch.cat((ones, h / rms), dim=-1)

    def _build_phi_and_traces(
        self,
        obs_tn: torch.Tensor,
        tail_obs_n: torch.Tensor,
        trunc_obs: torch.Tensor,
        trunc_slots: torch.Tensor,
        terminations_tn: torch.Tensor,
        truncations_tn: torch.Tensor,
    ):
        """Compute Phi_n (N,T,D), Phi_diff_n (N,T,D), Z_n (N,T,D), phi_tail (N,D), phi_trunc (K,D)."""
        T, N, _ = obs_tn.shape
        D = self.feat_dim
        phi_tn = self.encode(obs_tn)        # (T, N, D)
        phi_tail = self.encode(tail_obs_n)  # (N, D)

        phi_next_tn = torch.empty_like(phi_tn)
        phi_next_tn[:-1] = phi_tn[1:]
        phi_next_tn[-1] = phi_tail
        if trunc_slots.numel() > 0:
            phi_trunc = self.encode(trunc_obs)
            phi_next_tn.view(T * N, D)[trunc_slots] = phi_trunc
        else:
            phi_trunc = torch.empty((0, D), dtype=phi_tn.dtype, device=phi_tn.device)

        # Zero-loop GPU episode-masked eligibility trace: z_t = gamma*lam*trace_nonterm_{t-1}*z_{t-1} + phi_t
        trace_done = (terminations_tn > 0.5) | (truncations_tn > 0.5)  # (T, N)
        ep_id = torch.zeros((T, N), dtype=torch.int32, device=obs_tn.device)
        if T > 1:
            ep_id[1:] = torch.cumsum(trace_done[:-1].to(torch.int32), dim=0)
        ep_n = ep_id.transpose(0, 1)  # (N, T)
        p_sub = self.p_lower[:T, :T]
        L_trace = p_sub.unsqueeze(0) * (ep_n[:, :, None] == ep_n[:, None, :]).float()  # (N, T, T)

        Phi_n = phi_tn.permute(1, 0, 2)  # (N, T, D)
        Z_n = torch.bmm(L_trace, Phi_n)  # (N, T, D)

        boot_nonterm_n = (1.0 - terminations_tn).transpose(0, 1).unsqueeze(-1)  # (N, T, 1)
        Phi_diff_n = Phi_n - self.gamma * boot_nonterm_n * phi_next_tn.permute(1, 0, 2)
        return Phi_n, Phi_diff_n, Z_n, phi_tail, phi_trunc, phi_next_tn

    @torch.no_grad()
    def solve_loo_lstd(
        self,
        obs_tn: torch.Tensor,
        tail_obs_n: torch.Tensor,
        trunc_obs: torch.Tensor,
        trunc_slots: torch.Tensor,
        rewards_tn: torch.Tensor,
        terminations_tn: torch.Tensor,
        truncations_tn: torch.Tensor,
        ring_buf: deque,
        decay: float,
        cur_rew_inv_std: float,
        *,
        epistemic_coef: float = 0.0,
        epistemic_lambda: float = 0.1,
    ):
        """Exact closed-form Leave-One-Episode-Out KDA-LSTD(lambda) + optional causal UCB V_int."""
        T, N, _ = obs_tn.shape
        D = self.feat_dim
        device = obs_tn.device
        scale_loo = 1.0 / float(T * (N - 1))

        # 1. Re-encode span-M prior batches in current phi_theta basis (zero basis drift)
        A_prior = torch.zeros((D, D), dtype=torch.float32, device=device)
        d_prior = torch.zeros((D,), dtype=torch.float32, device=device)
        G_prior = torch.zeros((D, D), dtype=torch.float32, device=device)
        w_prior = 0.0
        n_hist = len(ring_buf)
        for idx, rec in enumerate(ring_buf):
            wt = float(decay ** (n_hist - idx))
            Phi_p, Phi_diff_p, Z_p, _, _, _ = self._build_phi_and_traces(
                rec["obs"], rec["tail_obs"], rec["trunc_obs"], rec["trunc_slots"],
                rec["terms"], rec["truncs"],
            )
            Lp = float(rec["obs"].shape[0] * rec["obs"].shape[1])
            scale_p = 1.0 / Lp
            # Align prior batch pooled reward units to current PooledRewardNorm scale
            r_ratio = float(cur_rew_inv_std / max(rec["rew_inv_std"], 1e-8))
            r_p = (rec["rewards"] * r_ratio).transpose(0, 1)  # (N, T)
            A_k = torch.einsum("ntd,nte->de", Z_p, Phi_diff_p) * scale_p
            d_k = torch.einsum("ntd,nt->d", Z_p, r_p) * scale_p
            G_k = torch.einsum("ntd,nte->de", Phi_p, Phi_p) * scale_p
            A_prior = A_prior + wt * A_k
            d_prior = d_prior + wt * d_k
            G_prior = G_prior + wt * G_k
            w_prior += wt

        # 2. Current batch per-env LSTD stats + exact float64 LOO subtraction (zero leakage!)
        Phi_n, Phi_diff_n, Z_n, phi_tail, phi_trunc, phi_next_tn = self._build_phi_and_traces(
            obs_tn, tail_obs_n, trunc_obs, trunc_slots, terminations_tn, truncations_tn
        )
        r_n = rewards_tn.transpose(0, 1)  # (N, T)
        A_env64 = torch.bmm(Z_n.transpose(1, 2), Phi_diff_n).double()  # (N, D, D)
        d_env64 = torch.bmm(Z_n.transpose(1, 2), r_n.unsqueeze(-1)).squeeze(-1).double()  # (N, D)
        A_loo = ((A_env64.sum(dim=0, keepdim=True) - A_env64) * scale_loo).float()  # (N, D, D)
        d_loo = ((d_env64.sum(dim=0, keepdim=True) - d_env64) * scale_loo).float()    # (N, D)

        inv_w_tot = 1.0 / (1.0 + w_prior)
        A_sys = self.lstd_reg.unsqueeze(0) + (A_prior.unsqueeze(0) + A_loo) * inv_w_tot  # (N, D, D)
        d_sys = (d_prior.unsqueeze(0) + d_loo) * inv_w_tot  # (N, D)

        # LU solve (non-symmetric Bellman matrix); compute diagnostic min singular value
        w_loo = torch.linalg.solve(A_sys, d_sys.unsqueeze(-1)).squeeze(-1)  # (N, D)
        min_sv = torch.linalg.svdvals(A_sys[0]).min()

        # .contiguous() required so Triton _gae_kernel dispatches cleanly instead of falling back
        values_tn = torch.einsum("nd,ntd->tn", w_loo, Phi_n).contiguous()
        tail_val_n = (w_loo * phi_tail).sum(dim=-1).contiguous()
        trunc_vals_tn = torch.zeros((T, N), dtype=torch.float32, device=device)
        if trunc_slots.numel() > 0:
            env_idx = trunc_slots % N
            trunc_vals_tn.view(T * N)[trunc_slots] = (w_loo[env_idx] * phi_trunc).sum(dim=-1)

        # 3. Optional Fork 2C: Causal next-state elliptical novelty u_b(s_{t+1}) + free V_int baseline
        r_int_tn = None
        v_int_pack = None
        u_mean = torch.zeros((), device=device)
        u_std = torch.zeros((), device=device)
        if epistemic_coef > 0.0 and w_prior > 0.0:
            G_p_norm = G_prior / w_prior
            P_chol = torch.linalg.cholesky(epistemic_lambda * self.eye_d + G_p_norm)
            # Evaluate novelty on post-action next state s_{t+1} (including final_obs & tail_obs!)
            phi_next_flat = phi_next_tn.reshape(T * N, D)
            Y = torch.linalg.solve_triangular(P_chol, phi_next_flat.T, upper=False)
            u_tn = Y.pow(2).sum(dim=0).view(T, N)
            s_u = torch.sqrt(u_tn.clamp(min=1e-12))
            u_mean = s_u.mean()
            u_std = s_u.std(unbiased=False)
            r_scale = rewards_tn.std(unbiased=False)
            r_int_tn = (epistemic_coef * r_scale * (s_u - u_mean) / (u_std + 1e-6)).contiguous()

            # Free LOO V_int baseline on batch b's A_loo only (r_int is non-stationary across batches)
            d_int_env64 = torch.bmm(Z_n.transpose(1, 2), r_int_tn.transpose(0, 1).unsqueeze(-1)).squeeze(-1).double()
            d_int_loo = ((d_int_env64.sum(dim=0, keepdim=True) - d_int_env64) * scale_loo).float()
            w_int_loo = torch.linalg.solve(self.lstd_reg.unsqueeze(0) + A_loo, d_int_loo.unsqueeze(-1)).squeeze(-1)
            v_int_tn = torch.einsum("nd,ntd->tn", w_int_loo, Phi_n).contiguous()
            v_int_tail = (w_int_loo * phi_tail).sum(dim=-1).contiguous()
            v_int_trunc = torch.zeros((T, N), dtype=torch.float32, device=device)
            if trunc_slots.numel() > 0:
                env_idx = trunc_slots % N
                v_int_trunc.view(T * N)[trunc_slots] = (w_int_loo[env_idx] * phi_trunc).sum(dim=-1)
            v_int_pack = (v_int_tn, v_int_trunc, v_int_tail)

        return (values_tn, trunc_vals_tn, tail_val_n, w_loo, min_sv), (r_int_tn, v_int_pack, u_mean, u_std)

    def meta_loo_ridge_loss(
        self,
        obs_tn: torch.Tensor,
        gae_returns_tn: torch.Tensor,
        ring_buf: deque,
        decay: float,
        cur_rew_inv_std: float,
    ) -> torch.Tensor:
        """Strictly causal Option (ii) SPD Cholesky LOO ridge MSE on extrinsic GAE returns.

        Differentiates through guaranteed-SPD Cholesky solves (zero non-symmetric LU instability,
        zero 1024-step trace autograd) to minimize the Tsitsiklis-Van Roy projection error ||Pi V - V||.
        """
        T, N, _ = obs_tn.shape
        D = self.feat_dim
        device = obs_tn.device
        scale_loo = 1.0 / float(T * (N - 1))

        # Scale targets to O(1) std so phi_theta gradients stay invariant across training
        y_std = gae_returns_tn.std(unbiased=False).detach().clamp(min=1e-6)
        inv_y_std = 1.0 / y_std

        G_prior = torch.zeros((D, D), dtype=torch.float32, device=device)
        m_prior = torch.zeros((D,), dtype=torch.float32, device=device)
        w_prior = 0.0
        n_hist = len(ring_buf)
        for idx, rec in enumerate(ring_buf):
            wt = float(decay ** (n_hist - idx))
            phi_p = self.encode(rec["obs"])  # (T, N, D)
            Lp = float(phi_p.shape[0] * phi_p.shape[1])
            scale_p = 1.0 / Lp
            r_ratio = float(cur_rew_inv_std / max(rec["rew_inv_std"], 1e-8))
            y_p = rec["gae_returns"] * (r_ratio * inv_y_std)
            phi_flat = phi_p.reshape(-1, D)
            y_flat = y_p.reshape(-1)
            G_prior = G_prior + wt * ((phi_flat.T @ phi_flat) * scale_p)
            m_prior = m_prior + wt * ((phi_flat.T @ y_flat) * scale_p)
            w_prior += wt

        phi_tn = self.encode(obs_tn)  # (T, N, D)
        Phi_n = phi_tn.permute(1, 0, 2)  # (N, T, D)
        y_n = (gae_returns_tn * inv_y_std).transpose(0, 1)  # (N, T)

        # Float64 LOO sum subtraction avoids precision loss on O(20-50) scaled returns
        G_env64 = torch.bmm(Phi_n.transpose(1, 2), Phi_n).double()  # (N, D, D)
        m_env64 = torch.bmm(Phi_n.transpose(1, 2), y_n.unsqueeze(-1)).squeeze(-1).double()  # (N, D)
        G_loo = ((G_env64.sum(dim=0, keepdim=True) - G_env64) * scale_loo).float()
        m_loo = ((m_env64.sum(dim=0, keepdim=True) - m_env64) * scale_loo).float()

        inv_w_tot = 1.0 / (1.0 + w_prior)
        A_spd = self.phi_reg.unsqueeze(0) + (G_prior.unsqueeze(0) + G_loo) * inv_w_tot
        rhs = ((m_prior.unsqueeze(0) + m_loo) * inv_w_tot).unsqueeze(-1)
        L_chol = torch.linalg.cholesky(A_spd)
        w_ridge = torch.cholesky_solve(rhs, L_chol).squeeze(-1)  # (N, D)
        pred_n = torch.einsum("nd,ntd->nt", w_ridge, Phi_n)
        return F.mse_loss(pred_n, y_n)


def ppo_actor_loss(agent: ActorOnlyAgent, observations, native_actions, old_logprobs, advantages, args: Args):
    alpha, beta = agent.get_policy(observations)
    distribution = Beta(alpha, beta, validate_args=False)
    newlogprob = (distribution.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1.0) - logratio).mean()
        clipfrac = ((ratio < 1.0 - args.clip_coef) | (ratio > 1.0 + args.clip_coef_upper)).float().mean()
    mb_adv = advantages
    if args.norm_adv:
        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
    pg_loss1 = -mb_adv * ratio
    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef_upper)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss
    metrics = torch.stack((pg_loss, entropy_loss, old_approx_kl, approx_kl, clipfrac)).detach()
    return loss, metrics


def make_training_env(args: Args):
    if args.env_backend not in ("auto", "native"):
        raise ValueError(f"msgrpo_kda_lstd_v1 requires env_backend in ('auto', 'native'), got {args.env_backend}")
    if args.env_id not in NATIVE_TASKS:
        raise ValueError(f"msgrpo_kda_lstd_v1 targets native MuJoCo tasks ({sorted(NATIVE_TASKS)})")
    return make_mujoco_vector_env(args.env_id, args.num_envs, num_threads=min(args.env_threads, args.num_envs))


def validate_args(args: Args) -> Args:
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0 or not args.cuda:
        raise ValueError("invalid batch/cuda configuration")
    if args.num_envs < 2:
        raise ValueError("LOO LSTD requires num_envs >= 2")
    return args


def main():
    args = validate_args(tyro.cli(Args))
    configure_runtime(cudnn_deterministic=args.torch_deterministic,
                      matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts else 0
    warmup_transitions = args.num_envs * horizon
    args.num_iterations = (args.total_timesteps - warmup_transitions) // args.batch_size

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
        envs = make_training_env(args)
        resources.callback(envs.close)
        agent = ActorOnlyAgent(envs).to(device)
        kda_lstd = DeepKernelKDALSTD(
            obs_dim=agent.obs_dim,
            num_steps=args.num_steps,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            feat_dim=args.kda_dim,
            hidden_dim=args.kda_hidden,
            lstd_lambda=args.lstd_lambda,
            phi_ridge_lambda=args.phi_ridge_lambda,
        ).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()

        actor_params = tuple(agent.parameters())
        phi_params = tuple(kda_lstd.parameters())
        actor_opt = optim.Adam(actor_params, lr=args.learning_rate, eps=1e-5, fused=True)
        phi_opt = optim.Adam(phi_params, lr=args.phi_lr, eps=1e-5, fused=True)

        def rollout_logprobs(observations, native):
            alpha, beta = agent.get_policy(observations)
            return agent.action_logprob(alpha, beta, native)

        def loss_model(observations, native, old_logprobs, advantages):
            return ppo_actor_loss(agent, observations, native, old_logprobs, advantages, args)

        if args.compile:
            rollout_logprobs = graph_compile(rollout_logprobs)
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)

        obs_shape = envs.single_observation_space.shape
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)
        action_low, action_high = (b.cpu().numpy() for b in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device,
            non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "native_actions": (agent.action_dim,)},
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        # Pooled norm guarantees ALL 16 envs share the exact same obs frame & reward unit for LOO LSTD!
        obs_norm = PooledObsNorm(args.num_envs, obs_shape)
        rew_norm = PooledRewardNorm(args.num_envs, args.gamma)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 5), device=device)
        grad_norms = torch.empty((max_updates,), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(observations)[1]

        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm,
                act_fn=warmup_action, horizon=horizon, phase_offsets=phases, seed=args.seed,
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step
        ring_buf: deque = deque()

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / args.num_iterations
                actor_opt.param_groups[0]["lr"] = frac * args.learning_rate
                phi_opt.param_groups[0]["lr"] = frac * args.phi_lr
            bootstraps.reset()
            host_actor.refresh()

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    transfer.push(step, reward, terms, truncs, observations=obs_step, native_actions=native)
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        episode_return = float(info["episode"]["r"])
                        print(f"global_step={global_step}, episodic_return={episode_return}")
                        writer.add_scalar("charts/episodic_return", episode_return, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            # 1. Strictly CAUSAL KDA-LSTD(lambda) solve under frozen phi_{theta_{b-1}}
            with timer.span("kda_lstd"), torch.no_grad():
                batch = transfer.upload()
                obs_tn = batch.fields["observations"].clone()
                b_obs = obs_tn.flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                b_logprobs = rollout_logprobs(b_obs, b_native)
                tail_obs = transfer.observation(next_obs_np).clone()
                trunc_obs, trunc_slots = bootstraps.entries(device)
                trunc_obs = trunc_obs.clone()
                trunc_slots = trunc_slots.clone()
                cur_rew_inv_std = float(1.0 / math.sqrt(float(rew_norm.variances[0]) + rew_norm.epsilon))

                lstd_out, ucb_out = kda_lstd.solve_loo_lstd(
                    obs_tn, tail_obs, trunc_obs, trunc_slots,
                    batch.rewards, batch.terminations, batch.truncations,
                    ring_buf, args.kda_decay, cur_rew_inv_std,
                    epistemic_coef=args.epistemic_coef, epistemic_lambda=args.epistemic_lambda,
                )
                values, trunc_vals, tail_val, w_loo, min_sv = lstd_out
                r_int_tn, v_int_pack, u_mean, u_std = ucb_out

                if args.compile:
                    torch.compiler.cudagraph_mark_step_begin()
                advantages_ext, gae_returns_ext = gae_fn(
                    batch.rewards, values, batch.terminations, batch.truncations,
                    trunc_vals, tail_val, args.gamma, args.gae_lambda,
                )
                advantages_ext = advantages_ext.clone()
                gae_returns_ext = gae_returns_ext.clone()
                if r_int_tn is not None and v_int_pack is not None:
                    v_int_tn, v_int_trunc, v_int_tail = v_int_pack
                    if args.compile:
                        torch.compiler.cudagraph_mark_step_begin()
                    advantages_int, _ = gae_fn(
                        r_int_tn, v_int_tn, batch.terminations, batch.truncations,
                        v_int_trunc, v_int_tail, args.gamma, args.gae_lambda,
                    )
                    advantages_int = advantages_int.clone()
                    advantages = advantages_ext + advantages_int
                    int_adv_std = advantages_int.std(unbiased=False)
                else:
                    advantages = advantages_ext
                    int_adv_std = torch.zeros((), device=device)

                b_advantages = advantages.flatten().clone()
                ev_ext = explained_variance(values.flatten(), gae_returns_ext.flatten())
                w_norm = torch.linalg.vector_norm(w_loo, dim=-1).mean()
                ext_adv_std = advantages_ext.std(unbiased=False)

            # 2. Actor update (exact sepclip_control PPO loop)
            updates = 0
            with timer.span("update"):
                for _ in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices], b_advantages[indices]
                        )
                        actor_opt.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates] = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm, foreach=True)
                        actor_opt.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    if args.target_kl is not None and update_metrics[updates - 1, 3] > args.target_kl:
                        break

            # 3. Strictly CAUSAL Option (ii) phi_theta update on pure extrinsic GAE returns (affects batch b+1+)
            with timer.span("phi_update"):
                phi_loss_last = torch.zeros((), device=device)
                phi_grad_last = torch.zeros((), device=device)
                for _ in range(args.phi_steps):
                    phi_loss = kda_lstd.meta_loo_ridge_loss(
                        obs_tn, gae_returns_ext, ring_buf, args.kda_decay, cur_rew_inv_std
                    )
                    phi_opt.zero_grad(set_to_none=True)
                    phi_loss.backward()
                    phi_grad_last = nn.utils.clip_grad_norm_(phi_params, args.max_grad_norm, foreach=True)
                    phi_opt.step()
                    phi_loss_last = phi_loss.detach()

            ring_buf.append({
                "obs": obs_tn,
                "tail_obs": tail_obs,
                "trunc_obs": trunc_obs,
                "trunc_slots": trunc_slots,
                "rewards": batch.rewards.clone(),
                "terms": batch.terminations.clone(),
                "truncs": batch.truncations.clone(),
                "gae_returns": gae_returns_ext.clone(),
                "rew_inv_std": cur_rew_inv_std,
            })
            if len(ring_buf) > args.kda_span:
                ring_buf.popleft()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/entropy": last[1],
                "losses/old_approx_kl": last[2],
                "losses/approx_kl": last[3],
                "losses/clipfrac": update_metrics[:updates, 4].mean(),
                "losses/explained_variance": ev_ext,
                "grad/actor_preclip_norm": grad_norms[:updates].mean(),
                "grad/phi_preclip_norm": phi_grad_last,
                "kda/w_norm": w_norm,
                "kda/lstd_min_sv": min_sv,
                "kda/phi_loss": phi_loss_last,
                "kda/ext_adv_std": ext_adv_std,
                "kda/int_adv_std": int_adv_std,
                "kda/u_mean": u_mean,
                "kda/u_std": u_std,
            })
            if any(not np.isfinite(val) for name, val in logged.items() if name != "losses/explained_variance"):
                raise FloatingPointError("nonfinite kda_lstd learner metrics")
            for name, val in logged.items():
                writer.add_scalar(name, val, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/learning_rate", actor_opt.param_groups[0]["lr"], global_step)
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
