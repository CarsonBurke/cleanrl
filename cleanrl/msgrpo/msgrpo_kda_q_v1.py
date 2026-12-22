# Multi-Span-Batch GRPO Fork 2B: Closed-Form Inter-Batch Local Quadratic Q(s, a) + Soft-Q-Prop.
#
# Built directly on `msgrpo_kda_lstd_v1.py` (8,755 ± 65 / 6,307 AUC on HalfCheetah-v4 at 63.7k SPS):
# 1. Keeps exact closed-form Deep-Kernel Batch-Symmetric KDA-LSTD(lambda) V(s) + causal elliptical
#    novelty u_b(s_{t+1}) + free LOO V_int baseline, PooledObsNorm + PooledRewardNorm, norm_adv=False.
# 2. Adds a Closed-Form Multi-Batch Local Quadratic Advantage Memory S_Q over span M=4:
#      A_Q(s, a) = sum_j [ g_j(s) * f_lin_j(s, a; pi_k) + h_j(s) * f_quad_feat_j(s, a; pi_k) ]
#    with exact policy-centered coordinates in the CURRENT policy frame (mu_cur, sigma_cur):
#      f_lin       = (a_k - mu_k) / sigma_cur
#      f_quad_feat = 0.5 * ((a_k - mu_cur)^2 - ((mu_k - mu_cur)^2 + sigma_k^2)) / sigma_cur^2
#    Guarantees E_{pi_k}[f_lin] == 0 and E_{pi_k}[f_quad_feat] == 0 identically (even for skewed Beta!)
#    and exact Taylor curvature transport across batches k=1..M, weighted by state-only leverage weight
#    w_k(s) = exp(-0.5 * d_shift) / m2_cap^2 (strictly O(1) Gram bound, zero action-conditioned bias).
# 3. Fits S_Q via float64 LOO SPD Cholesky onto lower-variance A_GAE(q_gae_lambda=0.80) (4.5x less
#    N_future noise than lambda=0.95) over a strictly causal decoupled state basis u_psi(s) -> (u_g, u_h).
# 4. Actor consumes S_Q via unified Soft-Q-Prop with joint-dim smooth pessimistic trust region (c_tr=0.20)
#    and concave-only Newton mean brake:
#      beta_eff = q_blend_beta * eta_loo,   eta_cv = (1 - beta_eff) * eta_loo
#      A_res    = (1 - beta_eff) * A_GAE_ext - eta_cv * A_Q_loo + A_GAE_int
#      L_actor  = L_PPO_clip(A_res) - ((beta_eff + eta_cv) * q_ana).mean()
#    * q_blend_beta = 0.0 -> 100% unbiased analytical Q-Prop at theta = theta_old.
#    * q_blend_beta = 0.35 -> breaks the ~15% N_future variance ceiling via gated analytical gradient.
#    * q_quad_dim = 0 vs 12 -> clean linear g(s) vs quadratic (g(s), h(s)) ablation.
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
    layer_init,
)
from cleanrl.msgrpo.msgrpo_kda_lstd_v1 import (
    ActorOnlyAgent,
    DeepKernelKDALSTD,
    NATIVE_TASKS,
)
from cleanrl.shared.gae import gae_cuda_or_reference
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


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    capture_video: bool = False
    save_model: bool = False

    # Base matched to msgrpo_kda_lstd_ucb_v1 (8,755 ± 65 / 6,307 AUC)
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    learning_rate: float = 0.0024
    phi_lr: float = 0.001
    q_phi_lr: float = 0.001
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

    # Fork 2B Value Memory: Deep-Kernel KDA-LSTD(lambda)
    kda_dim: int = 128
    kda_hidden: int = 128
    kda_span: int = 4
    kda_decay: float = 0.5
    lstd_lambda: float = 0.02
    phi_ridge_lambda: float = 0.1
    phi_steps: int = 4

    # Fork 2C Precision-Matrix Elliptical Exploration u_b(s_{t+1})
    epistemic_coef: float = 0.05
    epistemic_lambda: float = 0.1

    # Fork 2B Action-Value Memory: Closed-Form Local Quadratic Q(s, a) + Soft-Q-Prop
    q_lin_dim: int = 24
    """state basis dimension r_g per action dim for linear slope g(s) (1 DC + r_g-1 learned)"""
    q_quad_dim: int = 0
    """state basis dimension r_h per action dim for diagonal curvature h(s); 0 = linear g(s) only"""
    q_hidden: int = 64
    """hidden width of decoupled u_psi(obs) state trunk"""
    q_decay: float = 0.5
    """exponential inter-batch decay for prior batches in S_Q"""
    q_gae_lambda: float = 0.80
    """lower GAE lambda for S_Q regression target (cuts N_future variance ~4.5x)"""
    q_lam_g: float = 0.05
    """ridge regularization for linear slope g(s) channels (DC uses 0.25 * q_lam_g)"""
    q_lam_h: float = 0.20
    """ridge regularization for quadratic curvature h(s) channels (4x stronger shrinkage)"""
    q_phi_lam_g: float = 0.10
    q_phi_lam_h: float = 0.40
    q_phi_steps: int = 4
    """strictly causal meta-LOO gradient steps on u_psi after actor update"""
    q_blend_beta: float = 0.0
    """0.0 = exact unbiased Q-Prop; 0.35 = Soft-Q-Prop (gated by eta_loo)"""
    q_c_tr: float = 0.20
    """joint-dim smooth pessimistic trust-region radius (matches clip_coef=0.20 => KL ~ 0.02)"""

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def beta_moments(alpha: torch.Tensor, beta: torch.Tensor):
    """Overflow-safe exact mean, variance, and std of Beta(alpha, beta) on (0, 1)."""
    s_ab = alpha + beta
    mu = alpha / s_ab
    var = (mu * (1.0 - mu) / (s_ab + 1.0)).clamp(min=1e-10)
    sigma = torch.sqrt(var)
    return mu, var, sigma


def compute_policy_centered_action_features(
    a_native: torch.Tensor,
    mu_k: torch.Tensor,
    sigma_k: torch.Tensor,
    mu_cur: torch.Tensor,
    sigma_cur: torch.Tensor,
    *,
    include_quad: bool,
    compute_weight: bool,
):
    """Exact zero-mean action features in current-policy frame (mu_cur, sigma_cur) + state-only w_k(s).

    For any batch k (current or historical):
      f_lin       = (a_k - mu_k) / sigma_cur
      f_quad_feat = 0.5 * ((a_k - mu_cur)^2 - ((mu_k - mu_cur)^2 + sigma_k^2)) / sigma_cur^2
    Both have EXACT zero expectation under a_k ~ pi_k(.|s), even for skewed Beta distributions!
    When compute_weight=True (prior batches), returns strictly state-only w_k(s) in (0, 1]
    that algebraically bounds w_k(s) * E[||f||^2] = O(1) without breaking E_{pi_k}[w_k * f | s] == 0.
    """
    sig_cur = sigma_cur.clamp(min=1e-4)
    f_lin = (a_native - mu_k) / sig_cur
    if include_quad:
        diff_cur = a_native - mu_cur
        mu_shift = mu_k - mu_cur
        f_quad_feat = 0.5 * (diff_cur.pow(2) - (mu_shift.pow(2) + sigma_k.pow(2))) / sig_cur.pow(2)
    else:
        f_quad_feat = None

    if compute_weight:
        delta = (mu_k - mu_cur) / sig_cur
        r = sigma_k / sig_cur
        m2 = delta.pow(2) + r.pow(2)
        d_shift = (delta.pow(2) + (r - 1.0).pow(2) + (1.0 / r.clamp(min=1e-3) - 1.0).pow(2)).sum(dim=-1)
        m2_cap = m2.max(dim=-1).values.clamp(min=1.0)
        if include_quad:
            w_k = torch.exp(-0.5 * d_shift) / m2_cap.pow(2)
        else:
            w_k = torch.exp(-0.5 * d_shift) / m2_cap
    else:
        w_k = None
    return f_lin, f_quad_feat, w_k


class DeepKernelKDAQ(nn.Module):
    """Closed-Form Inter-Batch Local Quadratic State-Action Advantage Memory S_Q."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        lin_dim: int = 24,
        quad_dim: int = 0,
        hidden_dim: int = 64,
        lam_g: float = 0.05,
        lam_h: float = 0.20,
        phi_lam_g: float = 0.10,
        phi_lam_h: float = 0.40,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.lin_dim = int(lin_dim)
        self.quad_dim = int(quad_dim)
        self.has_quad = self.quad_dim > 0
        self.d_lin = self.act_dim * self.lin_dim
        self.d_quad = self.act_dim * self.quad_dim
        self.feat_dim = self.d_lin + self.d_quad

        # Shared small state trunk -> DECOUPLED unit-RMS heads for u_g and u_h
        self.trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim), std=math.sqrt(2.0)),
            nn.SiLU(),
        )
        self.head_g = layer_init(nn.Linear(hidden_dim, lin_dim - 1), std=1.0)
        if self.has_quad:
            self.head_h = layer_init(nn.Linear(hidden_dim, quad_dim - 1), std=1.0)
        else:
            self.head_h = None

        self.register_buffer("reg_solve", self._build_reg_diag(lam_g, lam_h))
        self.register_buffer("reg_phi", self._build_reg_diag(phi_lam_g, phi_lam_h))

    def _build_reg_diag(self, lam_g: float, lam_h: float) -> torch.Tensor:
        """Build asymmetric ridge diagonal (0.25x on DC channel 0 of each action block)."""
        diag = torch.empty((self.feat_dim,), dtype=torch.float32)
        g_block = torch.full((self.lin_dim,), float(lam_g), dtype=torch.float32)
        g_block[0] = 0.25 * float(lam_g)
        diag[: self.d_lin] = g_block.repeat(self.act_dim)
        if self.has_quad:
            h_block = torch.full((self.quad_dim,), float(lam_h), dtype=torch.float32)
            h_block[0] = 0.25 * float(lam_h)
            diag[self.d_lin :] = h_block.repeat(self.act_dim)
        return torch.diag(diag)

    def encode_state(self, obs: torch.Tensor):
        """Encode obs (..., obs_dim) -> (u_g (..., r_g), u_h (..., r_h) or None)."""
        h = self.trunk(obs)
        ones = torch.ones(obs.shape[:-1] + (1,), dtype=h.dtype, device=h.device)
        raw_g = self.head_g(h)
        u_g = torch.cat((ones, raw_g / torch.sqrt(raw_g.pow(2).mean(dim=-1, keepdim=True) + 1e-6)), dim=-1)
        if self.has_quad:
            raw_h = self.head_h(h)
            u_h = torch.cat((ones, raw_h / torch.sqrt(raw_h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)), dim=-1)
        else:
            u_h = None
        return u_g, u_h

    def build_phi_q(
        self,
        u_g: torch.Tensor,
        u_h: torch.Tensor | None,
        f_lin: torch.Tensor,
        f_quad_feat: torch.Tensor | None,
    ) -> torch.Tensor:
        """Kronecker state-action features (..., D_Q): [f_lin_j * u_g,  f_quad_j * u_h]."""
        # u_g: (..., r_g), f_lin: (..., A) -> (..., A, r_g) -> (..., A*r_g)
        lead = u_g.shape[:-1]
        phi_g = (f_lin.unsqueeze(-1) * u_g.unsqueeze(-2)).reshape(lead + (self.d_lin,))
        if self.has_quad:
            phi_h = (f_quad_feat.unsqueeze(-1) * u_h.unsqueeze(-2)).reshape(lead + (self.d_quad,))
            return torch.cat((phi_g, phi_h), dim=-1)
        return phi_g

    @torch.no_grad()
    def prepare_span_cache(
        self,
        agent: ActorOnlyAgent,
        obs_tn: torch.Tensor,
        native_tn: torch.Tensor,
        mu_cur_tn: torch.Tensor,
        sigma_cur_tn: torch.Tensor,
        adv_q_tn: torch.Tensor,
        ring_buf: deque,
        decay: float,
        cur_rew_inv_std: float,
    ) -> dict:
        """Precompute policy-centered action features, state-only w_k(s), and aligned targets ONCE/iter.

        Batches all M prior batches into ONE actor forward so neither solve_loo_q nor the 4 u_psi
        Adam steps repeat actor forwards or recompute (f_lin, f_quad_feat, sqrt_w_k).
        """
        T, N, _ = obs_tn.shape
        f_lin_cur, f_quad_cur, _ = compute_policy_centered_action_features(
            native_tn, mu_cur_tn, sigma_cur_tn, mu_cur_tn, sigma_cur_tn,
            include_quad=self.has_quad, compute_weight=False,
        )
        cache = {
            "obs_cur": obs_tn,
            "f_lin_cur": f_lin_cur,
            "f_quad_cur": f_quad_cur,
            "adv_q_cur": adv_q_tn,
            "has_prior": len(ring_buf) > 0,
            "w_prior_eff": torch.zeros((), dtype=torch.float32, device=obs_tn.device),
            "w_k_mean": torch.ones((), dtype=torch.float32, device=obs_tn.device),
        }
        if len(ring_buf) == 0:
            return cache

        # Concatenate all M prior batches for ONE batched actor forward & ONE u_psi forward!
        n_hist = len(ring_buf)
        obs_list, nat_list, muk_list, sigk_list, tgt_list, dec_list = [], [], [], [], [], []
        for idx, rec in enumerate(ring_buf):
            wt = float(decay ** (n_hist - idx))
            r_ratio = float(cur_rew_inv_std / max(rec["rew_inv_std"], 1e-8))
            obs_p = rec["obs"].reshape(-1, self.obs_dim)
            Lp = obs_p.shape[0]
            obs_list.append(obs_p)
            nat_list.append(rec["native_actions"].reshape(Lp, self.act_dim))
            muk_list.append(rec["mu"].reshape(Lp, self.act_dim))
            sigk_list.append(rec["sigma"].reshape(Lp, self.act_dim))
            tgt_list.append(rec["adv_q"].reshape(Lp) * r_ratio)
            # Sample weight includes wt / Lp so a single matmul sums wt * (1/Lp) * Phi_w^T Phi_w!
            dec_list.append(torch.full((Lp,), wt, dtype=torch.float32, device=obs_tn.device))

        obs_prior = torch.cat(obs_list, dim=0)     # (L_tot, obs_dim)
        nat_prior = torch.cat(nat_list, dim=0)     # (L_tot, A)
        muk_prior = torch.cat(muk_list, dim=0)     # (L_tot, A)
        sigk_prior = torch.cat(sigk_list, dim=0)   # (L_tot, A)
        tgt_prior = torch.cat(tgt_list, dim=0)     # (L_tot,)
        wt_prior = torch.cat(dec_list, dim=0)      # (L_tot,)

        alpha_p, beta_p = agent.get_policy(obs_prior)
        mu_cur_p, _, sig_cur_p = beta_moments(alpha_p, beta_p)
        f_lin_p, f_quad_p, w_k_p = compute_policy_centered_action_features(
            nat_prior, muk_prior, sigk_prior, mu_cur_p, sig_cur_p,
            include_quad=self.has_quad, compute_weight=True,
        )
        # Keep effective weights as 0-d GPU tensors (zero mid-pipeline CUDA syncs!)
        Lp_single = float(T * N)
        sample_w = wt_prior * w_k_p / Lp_single
        w_prior_eff = (wt_prior * w_k_p).sum() / Lp_single

        cache.update({
            "obs_prior": obs_prior,
            "f_lin_prior": f_lin_p,
            "f_quad_prior": f_quad_p,
            "tgt_prior": tgt_prior,
            "sqrt_sw_prior": torch.sqrt(sample_w.clamp(min=0.0)),
            "w_prior_eff": w_prior_eff,
            "w_k_mean": w_k_p.mean(),
        })
        return cache

    def _solve_loo_from_cache(self, cache: dict, reg_mat: torch.Tensor, target_scale: torch.Tensor | float = 1.0):
        """Shared exact float64-LOO SPD Cholesky solver for both inference and meta_loo_q_loss."""
        obs_cur = cache["obs_cur"]
        T, N, _ = obs_cur.shape
        D = self.feat_dim
        scale_loo = 1.0 / float(T * (N - 1))

        # 1. Prior Gram & cross-moment (single batched u_psi forward over all M prior batches)
        w_prior_eff = cache["w_prior_eff"]
        if cache["has_prior"]:
            ug_p, uh_p = self.encode_state(cache["obs_prior"])
            phi_p = self.build_phi_q(ug_p, uh_p, cache["f_lin_prior"], cache["f_quad_prior"])
            sw = cache["sqrt_sw_prior"]
            phi_pw = phi_p * sw.unsqueeze(-1)
            tgt_pw = (cache["tgt_prior"] * target_scale) * sw
            G_prior = phi_pw.T @ phi_pw   # (D, D)
            m_prior = phi_pw.T @ tgt_pw   # (D,)
        else:
            G_prior = torch.zeros((D, D), dtype=torch.float32, device=obs_cur.device)
            m_prior = torch.zeros((D,), dtype=torch.float32, device=obs_cur.device)

        # 2. Current batch per-env stats + exact float64 LOO subtraction (zero leakage!)
        ug_c, uh_c = self.encode_state(obs_cur)  # (T, N, r_g), (T, N, r_h)
        phi_c = self.build_phi_q(ug_c, uh_c, cache["f_lin_cur"], cache["f_quad_cur"])  # (T, N, D)
        Phi_n = phi_c.permute(1, 0, 2)  # (N, T, D)
        y_n = (cache["adv_q_cur"] * target_scale).transpose(0, 1)  # (N, T)

        G_env64 = torch.bmm(Phi_n.transpose(1, 2), Phi_n).double()
        m_env64 = torch.bmm(Phi_n.transpose(1, 2), y_n.unsqueeze(-1)).squeeze(-1).double()
        G_loo = ((G_env64.sum(dim=0, keepdim=True) - G_env64) * scale_loo).float()
        m_loo = ((m_env64.sum(dim=0, keepdim=True) - m_env64) * scale_loo).float()

        inv_w_tot = 1.0 / (1.0 + w_prior_eff)
        A_spd = reg_mat.unsqueeze(0) + (G_prior.unsqueeze(0) + G_loo) * inv_w_tot
        rhs = ((m_prior.unsqueeze(0) + m_loo) * inv_w_tot).unsqueeze(-1)
        L_chol = torch.linalg.cholesky(A_spd)
        w_loo = torch.cholesky_solve(rhs, L_chol).squeeze(-1)  # (N, D)
        return w_loo, ug_c, uh_c, Phi_n, y_n

    @torch.no_grad()
    def solve_loo_q(self, cache: dict, adv_ext_tn: torch.Tensor):
        """Exact LOO Q(s, a) coefficients (g, h), denoised A_Q_loo, and per-env LOO eta_loo."""
        w_loo, ug_c, uh_c, Phi_n, _ = self._solve_loo_from_cache(cache, self.reg_solve, target_scale=1.0)
        T, N, _ = ug_c.shape
        A = self.act_dim

        # Extract g^{(-e)}(s) (T, N, A) and h^{(-e)}(s) (T, N, A)
        w_g = w_loo[:, : self.d_lin].view(N, A, self.lin_dim)
        g_tn = torch.einsum("nar,tnr->tna", w_g, ug_c).contiguous()
        if self.has_quad:
            w_h = w_loo[:, self.d_lin :].view(N, A, self.quad_dim)
            h_tn = torch.einsum("nar,tnr->tna", w_h, uh_c).contiguous()
        else:
            h_tn = torch.zeros_like(g_tn)

        a_q_loo_tn = torch.einsum("nd,ntd->tn", w_loo, Phi_n).contiguous()

        # Per-env LOO optimal control-variate coefficient eta_loo[e] against A_GAE_ext(0.95)
        c_env = (adv_ext_tn * a_q_loo_tn).double().sum(dim=0)        # (N,)
        v_env = a_q_loo_tn.double().pow(2).sum(dim=0)                # (N,)
        eta_loo = ((c_env.sum() - c_env) / (v_env.sum() - v_env + 1e-8)).clamp(0.0, 1.0).float()  # (N,)
        w_q_norm = torch.linalg.vector_norm(w_loo, dim=-1).mean()
        return a_q_loo_tn, g_tn, h_tn, eta_loo, w_q_norm

    def meta_loo_q_loss(self, cache: dict) -> torch.Tensor:
        """Strictly causal SPD Cholesky LOO ridge MSE training u_psi on scale-normalized A_GAE_q."""
        y_std = cache["adv_q_cur"].std(unbiased=False).detach().clamp(min=1e-6)
        inv_y_std = 1.0 / y_std
        w_loo, _, _, Phi_n, y_n = self._solve_loo_from_cache(cache, self.reg_phi, target_scale=inv_y_std)
        pred_n = torch.einsum("nd,ntd->nt", w_loo, Phi_n)
        return F.mse_loss(pred_n, y_n)


def ppo_qprop_actor_loss(
    agent: ActorOnlyAgent,
    observations: torch.Tensor,
    native_actions: torch.Tensor,
    old_logprobs: torch.Tensor,
    adv_res: torch.Tensor,
    w_ana: torch.Tensor,
    mu_old: torch.Tensor,
    var_old: torch.Tensor,
    sigma_old: torch.Tensor,
    g_q: torch.Tensor,
    h_q: torch.Tensor,
    args: Args,
):
    """Unified PPO + Soft-Q-Prop actor loss with joint-dim smooth pessimistic trust region."""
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

    pg_loss1 = -adv_res * ratio
    pg_loss2 = -adv_res * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef_upper)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

    # Exact analytical Beta expectation E_{pi_theta}[A_Q] with joint-dim pessimistic trust region
    mu, var, _ = beta_moments(alpha, beta)
    d_mu = (mu - mu_old) / sigma_old.clamp(min=1e-4)
    d_var_pure = (var - var_old) / var_old.clamp(min=1e-8)

    # Joint KL-norm across all action dims: 0.5 * rho^2 ~= KL(pi_theta || pi_old)
    rho_sq = d_mu.pow(2).sum(dim=-1) + 0.5 * d_var_pure.pow(2).sum(dim=-1)
    rho = torch.sqrt(rho_sq + 1e-12)
    x = rho / float(args.q_c_tr)
    # Exact Taylor branch prevents 0/0 NaN gradient at epoch 0 (x == 0)
    s_tr = torch.where(x > 1e-4, torch.tanh(x) / x.clamp(min=1e-4), 1.0 - x.pow(2) / 3.0)

    q_raw = (g_q * d_mu).sum(dim=-1) + 0.5 * (h_q * d_var_pure).sum(dim=-1)
    # Pessimistic trust region: capped when q_raw > 0, full unclipped restoring slope when q_raw < 0
    q_ana = torch.minimum(q_raw, q_raw * s_tr)
    # Concave-only damped Newton mean brake (zero 1st-order grad at theta_old; prevents h > 0 runaway)
    q_ana = q_ana + 0.5 * (h_q.clamp(max=0.0) * (d_mu * s_tr.unsqueeze(-1)).pow(2)).sum(dim=-1)
    q_loss = -(w_ana * q_ana).mean()

    entropy_loss = entropy.mean()
    loss = pg_loss + q_loss - args.ent_coef * entropy_loss
    metrics = torch.stack((pg_loss, q_loss, entropy_loss, old_approx_kl, approx_kl, clipfrac)).detach()
    return loss, metrics


def make_training_env(args: Args):
    if args.env_backend not in ("auto", "native"):
        raise ValueError(f"msgrpo_kda_q_v1 requires env_backend in ('auto', 'native'), got {args.env_backend}")
    if args.env_id not in NATIVE_TASKS:
        raise ValueError(f"msgrpo_kda_q_v1 targets native MuJoCo tasks ({sorted(NATIVE_TASKS)})")
    return make_mujoco_vector_env(args.env_id, args.num_envs, num_threads=min(args.env_threads, args.num_envs))


def validate_args(args: Args) -> Args:
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0 or not args.cuda:
        raise ValueError("invalid batch/cuda configuration")
    if args.num_envs < 2:
        raise ValueError("LOO LSTD/Q requires num_envs >= 2")
    if args.norm_adv:
        raise ValueError("msgrpo_kda_q_v1 requires --no-norm-adv so A_res and analytical q_ana share exact reward units")
    if not (0.0 <= args.q_blend_beta < 1.0):
        raise ValueError("q_blend_beta must be in [0, 1)")
    if args.q_lin_dim < 2:
        raise ValueError("q_lin_dim must be >= 2 (1 DC + >=1 learned feature)")
    if args.q_quad_dim < 0 or args.q_quad_dim == 1:
        raise ValueError("q_quad_dim must be 0 (disabled) or >= 2")
    if args.q_c_tr <= 0.0:
        raise ValueError("q_c_tr must be > 0")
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
        kda_q = DeepKernelKDAQ(
            obs_dim=agent.obs_dim,
            act_dim=agent.action_dim,
            lin_dim=args.q_lin_dim,
            quad_dim=args.q_quad_dim,
            hidden_dim=args.q_hidden,
            lam_g=args.q_lam_g,
            lam_h=args.q_lam_h,
            phi_lam_g=args.q_phi_lam_g,
            phi_lam_h=args.q_phi_lam_h,
        ).to(device)

        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()

        actor_params = tuple(agent.parameters())
        phi_params = tuple(kda_lstd.parameters())
        q_phi_params = tuple(kda_q.parameters())
        actor_opt = optim.Adam(actor_params, lr=args.learning_rate, eps=1e-5, fused=True)
        phi_opt = optim.Adam(phi_params, lr=args.phi_lr, eps=1e-5, fused=True)
        q_phi_opt = optim.Adam(q_phi_params, lr=args.q_phi_lr, eps=1e-5, fused=True)

        def rollout_stats(observations, native):
            alpha, beta = agent.get_policy(observations)
            mu, var, sigma = beta_moments(alpha, beta)
            return agent.action_logprob(alpha, beta, native), mu, var, sigma

        def loss_model(obs, nat, old_lp, adv_res, w_ana, mu_old, var_old, sig_old, g_q, h_q):
            return ppo_qprop_actor_loss(
                agent, obs, nat, old_lp, adv_res, w_ana, mu_old, var_old, sig_old, g_q, h_q, args
            )

        if args.compile:
            rollout_stats = graph_compile(rollout_stats)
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
        obs_norm = PooledObsNorm(args.num_envs, obs_shape)
        rew_norm = PooledRewardNorm(args.num_envs, args.gamma)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 6), device=device)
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
                q_phi_opt.param_groups[0]["lr"] = frac * args.q_phi_lr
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

            # 1. Strictly CAUSAL KDA-LSTD(lambda) V(s) + Closed-Form Multi-Batch S_Q under frozen (phi, u_psi)
            with timer.span("kda_lstd"), torch.no_grad():
                batch = transfer.upload()
                obs_tn = batch.fields["observations"].clone()
                native_tn = batch.fields["native_actions"].clone()
                b_obs = obs_tn.flatten(0, 1)
                b_native = native_tn.flatten(0, 1)
                b_logprobs, b_mu_old, b_var_old, b_sig_old = rollout_stats(b_obs, b_native)
                b_logprobs = b_logprobs.clone()
                b_mu_old = b_mu_old.clone()
                b_var_old = b_var_old.clone()
                b_sig_old = b_sig_old.clone()
                mu_cur_tn = b_mu_old.view(args.num_steps, args.num_envs, agent.action_dim)
                sig_cur_tn = b_sig_old.view(args.num_steps, args.num_envs, agent.action_dim)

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

                # Lower-lambda GAE target for S_Q (direct Triton kernel, zero CUDAGraph/symbolic recompile!)
                if abs(args.q_gae_lambda - args.gae_lambda) > 1e-6:
                    advantages_q, _ = gae_cuda_or_reference(
                        batch.rewards, values, batch.terminations, batch.truncations,
                        trunc_vals, tail_val, args.gamma, args.q_gae_lambda,
                    )
                else:
                    advantages_q = advantages_ext

                if r_int_tn is not None and v_int_pack is not None:
                    v_int_tn, v_int_trunc, v_int_tail = v_int_pack
                    if args.compile:
                        torch.compiler.cudagraph_mark_step_begin()
                    advantages_int, _ = gae_fn(
                        r_int_tn, v_int_tn, batch.terminations, batch.truncations,
                        v_int_trunc, v_int_tail, args.gamma, args.gae_lambda,
                    )
                    advantages_int = advantages_int.clone()
                    int_adv_std = advantages_int.std(unbiased=False)
                else:
                    advantages_int = torch.zeros_like(advantages_ext)
                    int_adv_std = torch.zeros((), device=device)

            with timer.span("kda_q"), torch.no_grad():
                q_cache = kda_q.prepare_span_cache(
                    agent, obs_tn, native_tn, mu_cur_tn, sig_cur_tn, advantages_q,
                    ring_buf, args.q_decay, cur_rew_inv_std,
                )
                a_q_loo_tn, g_tn, h_tn, eta_loo, w_q_norm = kda_q.solve_loo_q(q_cache, advantages_ext)

                # Unified Soft-Q-Prop weighting (auto-gates to 0 whenever S_Q has R^2 <= 0!)
                eta_row = eta_loo.unsqueeze(0)  # (1, N)
                beta_eff = args.q_blend_beta * eta_row
                eta_cv = (1.0 - beta_eff) * eta_row
                w_ana_tn = (beta_eff + eta_cv).expand(args.num_steps, args.num_envs).contiguous()
                adv_res_tn = ((1.0 - beta_eff) * advantages_ext - eta_cv * a_q_loo_tn + advantages_int).contiguous()

                b_adv_res = adv_res_tn.flatten().clone()
                b_w_ana = w_ana_tn.flatten().clone()
                b_g_q = g_tn.flatten(0, 1).clone()
                b_h_q = h_tn.flatten(0, 1).clone()

                ev_ext = explained_variance(values.flatten(), gae_returns_ext.flatten())
                r2_q_ext = explained_variance(a_q_loo_tn.flatten(), advantages_ext.flatten())
                r2_q_tgt = explained_variance(a_q_loo_tn.flatten(), advantages_q.flatten())
                w_norm = torch.linalg.vector_norm(w_loo, dim=-1).mean()
                ext_adv_std = advantages_ext.std(unbiased=False)
                res_adv_std = adv_res_tn.std(unbiased=False)

            # 2. Actor update (PPO residual clip + analytical Soft-Q-Prop)
            updates = 0
            with timer.span("update"):
                for _ in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices],
                            b_adv_res[indices], b_w_ana[indices],
                            b_mu_old[indices], b_var_old[indices], b_sig_old[indices],
                            b_g_q[indices], b_h_q[indices],
                        )
                        actor_opt.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates] = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm, foreach=True)
                        actor_opt.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            # 3. Strictly CAUSAL representation updates for BOTH phi_theta (V) and u_psi (Q)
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

                q_phi_loss_last = torch.zeros((), device=device)
                q_phi_grad_last = torch.zeros((), device=device)
                for _ in range(args.q_phi_steps):
                    q_phi_loss = kda_q.meta_loo_q_loss(q_cache)
                    q_phi_opt.zero_grad(set_to_none=True)
                    q_phi_loss.backward()
                    q_phi_grad_last = nn.utils.clip_grad_norm_(q_phi_params, args.max_grad_norm, foreach=True)
                    q_phi_opt.step()
                    q_phi_loss_last = q_phi_loss.detach()

            ring_buf.append({
                "obs": obs_tn,
                "tail_obs": tail_obs,
                "trunc_obs": trunc_obs,
                "trunc_slots": trunc_slots,
                "rewards": batch.rewards.clone(),
                "terms": batch.terminations.clone(),
                "truncs": batch.truncations.clone(),
                "gae_returns": gae_returns_ext.clone(),
                "native_actions": native_tn,
                "mu": mu_cur_tn.clone(),
                "sigma": sig_cur_tn.clone(),
                "adv_q": advantages_q.clone(),
                "rew_inv_std": cur_rew_inv_std,
            })
            if len(ring_buf) > args.kda_span:
                ring_buf.popleft()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/q_loss": last[1],
                "losses/entropy": last[2],
                "losses/old_approx_kl": last[3],
                "losses/approx_kl": last[4],
                "losses/clipfrac": update_metrics[:updates, 5].mean(),
                "losses/explained_variance": ev_ext,
                "grad/actor_preclip_norm": grad_norms[:updates].mean(),
                "grad/phi_preclip_norm": phi_grad_last,
                "grad/q_phi_preclip_norm": q_phi_grad_last,
                "kda/w_norm": w_norm,
                "kda/lstd_min_sv": min_sv,
                "kda/phi_loss": phi_loss_last,
                "kda/ext_adv_std": ext_adv_std,
                "kda/res_adv_std": res_adv_std,
                "kda/int_adv_std": int_adv_std,
                "kda/u_mean": u_mean,
                "kda/u_std": u_std,
                "q/r2_ext": r2_q_ext,
                "q/r2_tgt": r2_q_tgt,
                "q/eta_mean": eta_loo.mean(),
                "q/w_ana_mean": w_ana_tn.mean(),
                "q/w_q_norm": w_q_norm,
                "q/g_rms": torch.sqrt(g_tn.pow(2).mean()),
                "q/h_mean": h_tn.mean(),
                "q/h_neg_frac": (h_tn < 0.0).float().mean(),
                "q/phi_loss": q_phi_loss_last,
                "q/w_prior_eff": q_cache["w_prior_eff"],
                "q/w_k_mean": q_cache["w_k_mean"],
            })
            del q_cache
            if any(not np.isfinite(val) for name, val in logged.items()
                   if not (name == "losses/explained_variance" or name.startswith("q/r2"))):
                raise FloatingPointError("nonfinite kda_q learner metrics")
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
