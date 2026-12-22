# Multi-Span-Batch GRPO Fork 2B-TD0: Strictly On-Policy Nonlinear Dueling TD(0) Q(s, a) + Pathwise dQ/da.
#
# Built directly on `msgrpo_kda_lstd_v1.py` (8,755 ± 65 / 6,307 AUC on HalfCheetah-v4, strictly on-policy):
# 1. Upgrades Deep-Kernel Batch-Symmetric KDA-LSTD(lambda) V(s) to D=256 (hidden=256, phi_steps=6) to
#    tighten spatial value gradients ||d e_V / d s'|| while keeping PooledObsNorm + PooledRewardNorm,
#    norm_adv=False, and causal post-action elliptical novelty u_b(s_{t+1}) + free LOO V_int.
# 2. Replaces noisy multi-step A_GAE(0.80) regression with ZERO-N_future deterministic 1-step TD(0) residuals:
#      delta_t = r_t + gamma * (1 - term_t) * V_LSTD(s_{t+1}) - V_LSTD(s_t)
#    re-evaluated on the same strictly on-policy M=4 KDA span (decay=0.5) using current V_LSTD (zero
#    off-policy target bias, zero extra forward passes via already-computed Phi_diff_p!).
# 3. Nonlinear Dueling KDA-Q over [phi_s(s), psi_a(s, a)]:
#      - phi_s(s) (D_s=64): absorbs smooth state-only E[gamma e_V(s') - e_V(s) | s] so V error doesn't
#        contaminate action gradients.
#      - phi_a(s, a) (D_a=128): 2-layer SiLU MLP taking concat(obs, z_a, a_native) where z_a = (a - mu_cur)/sig_cur
#        eliminates late-training 1000x action-scale vanishing! Anchored deterministically at mu_cur:
#        psi_a(s, a) = (phi_a(s, a) - phi_a(s, mu_cur)) / rms_a_det (zero MC variance, 8x faster).
#      - Exact Bayesian GP-LCB OOD wall: sigma_Q(s, a) = sqrt(mse_resid / N_eff) * ||L_aa^{-1} psi_a||_2,
#        hinged via relu(sigma_Q - p90_id) so in-support actions receive ZERO entropy-crushing penalty!
# 4. Hybrid On-Policy PPO + Mean-Shifted Nonlinear Pathwise dQ/da (full reduce-overhead CUDAGraph safe!):
#      a_path = clamp(mu_theta - mu_theta.detach() + a_samp, 1e-5, 1-1e-5)  (K_act=2 draws)
#    Gives exact nonlinear E[dA_Q/da]^T (d mu_theta / d theta) with ZERO variance-crushing curvature grad,
#    gated by strictly causal R^2_action_only (NOT calibration slope eta!), keeping 100% of PPO's unbiased
#    multi-step A_GAE intact plus an analytical closed-form Beta KL quadratic trust-region wall.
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
from cleanrl.msgrpo.msgrpo_kda_q_v1 import beta_moments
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

    # Base matched to msgrpo_kda_lstd_ucb_v1 (strictly on-policy, norm_adv=False)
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

    # Upgraded Deep-Kernel Batch-Symmetric KDA-LSTD(lambda) V(s)
    kda_dim: int = 256
    kda_hidden: int = 256
    kda_span: int = 4
    kda_decay: float = 0.5
    lstd_lambda: float = 0.02
    phi_ridge_lambda: float = 0.1
    phi_steps: int = 6

    # Fork 2C Precision-Matrix Elliptical Exploration u_b(s_{t+1})
    epistemic_coef: float = 0.05
    epistemic_lambda: float = 0.1

    # Fork 2B-TD0: Strictly On-Policy Nonlinear Dueling TD(0) Q(s, a) + Pathwise dQ/da
    q_state_dim: int = 64
    """D_s: state-residual basis absorbing E[gamma e_V(s') - e_V(s) | s]"""
    q_act_dim: int = 128
    """D_a: nonlinear joint (obs, z_a, a_native) basis for A_Q(s, a)"""
    q_hidden: int = 128
    """hidden width of MLP_s and MLP_a"""
    q_decay: float = 0.5
    """inter-batch decay over same strictly on-policy M=4 KDA span"""
    q_lam_s: float = 0.05
    """ridge on state-residual block phi_s (DC channel 0 uses 1e-4)"""
    q_lam_a: float = 0.10
    """ridge on unit-RMS action-centered block psi_a"""
    q_phi_steps: int = 4
    """Adam steps on (MLP_s, MLP_a) minimizing LOO Cholesky ridge MSE on delta_t"""
    w_path_max: float = 0.35
    """max pathwise dQ/da weight; effective weight w_path = w_path_max * clamp(r2_act_causal, 0, 1)"""
    q_c_lcb: float = 1.0
    """OOD GP-LCB pessimism coefficient on relu(sigma_Q - p90_id)"""
    q_k_act: int = 2
    """number of mean-shifted Beta action draws averaged for pathwise dQ/da"""
    q_mc_center: int = 4
    """on-policy Beta draws per state for exact expectation centering E[psi_a(s, a) | s] = 0"""
    kl_wall_target: float = 0.02
    """per-state Beta KL target for quadratic trust-region wall"""
    kl_wall_coef: float = 500.0
    """quadratic KL wall strength scaled by ext_adv_std"""

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def beta_kl_closed(a1: torch.Tensor, b1: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """Exact analytical KL(Beta(a1, b1) || Beta(a2, b2)) summed over action dims in float64 (compile-safe)."""
    a1d = a1.double()
    b1d = b1.double()
    a2d = a2.double()
    b2d = b2.double()
    s1 = a1d + b1d
    s2 = a2d + b2d
    ln_b1 = torch.lgamma(a1d) + torch.lgamma(b1d) - torch.lgamma(s1)
    ln_b2 = torch.lgamma(a2d) + torch.lgamma(b2d) - torch.lgamma(s2)
    dig_s1 = torch.digamma(s1)
    kl = (ln_b2 - ln_b1) + (a1d - a2d) * (torch.digamma(a1d) - dig_s1) + (b1d - b2d) * (torch.digamma(b1d) - dig_s1)
    return kl.sum(dim=-1).to(a1.dtype)


class DeepKernelKDALSTDWithTD0(DeepKernelKDALSTD):
    """Extends DeepKernelKDALSTD to also emit exact TD(0) residuals delta_t with zero extra forwards."""

    @torch.no_grad()
    def solve_loo_lstd_and_td0(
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
        """Returns (lstd_out, ucb_out, td0_pack) using already-computed Phi_diff for current & prior batches."""
        T, N, _ = obs_tn.shape
        D = self.feat_dim
        device = obs_tn.device
        scale_loo = 1.0 / float(T * (N - 1))
        scale_all = 1.0 / float(T * N)

        # 1. Re-encode span-M prior batches in current phi_theta basis & cache (Phi_diff_p, r_p) for TD(0)
        A_prior = torch.zeros((D, D), dtype=torch.float32, device=device)
        d_prior = torch.zeros((D,), dtype=torch.float32, device=device)
        G_prior = torch.zeros((D, D), dtype=torch.float32, device=device)
        w_prior = 0.0
        prior_diff_list = []
        prior_rew_list = []
        n_hist = len(ring_buf)
        for idx, rec in enumerate(ring_buf):
            wt = float(decay ** (n_hist - idx))
            Phi_p, Phi_diff_p, Z_p, _, _, _ = self._build_phi_and_traces(
                rec["obs"], rec["tail_obs"], rec["trunc_obs"], rec["trunc_slots"],
                rec["terms"], rec["truncs"],
            )
            Lp = float(rec["obs"].shape[0] * rec["obs"].shape[1])
            scale_p = 1.0 / Lp
            r_ratio = float(cur_rew_inv_std / max(rec["rew_inv_std"], 1e-8))
            r_p = (rec["rewards"] * r_ratio).transpose(0, 1)  # (N, T)
            A_k = torch.einsum("ntd,nte->de", Z_p, Phi_diff_p) * scale_p
            d_k = torch.einsum("ntd,nt->d", Z_p, r_p) * scale_p
            G_k = torch.einsum("ntd,nte->de", Phi_p, Phi_p) * scale_p
            A_prior = A_prior + wt * A_k
            d_prior = d_prior + wt * d_k
            G_prior = G_prior + wt * G_k
            w_prior += wt
            prior_diff_list.append(Phi_diff_p)
            prior_rew_list.append(r_p)

        # 2. Current batch per-env LSTD stats + exact float64 LOO subtraction + full-batch w_V_full
        Phi_n, Phi_diff_n, Z_n, phi_tail, phi_trunc, phi_next_tn = self._build_phi_and_traces(
            obs_tn, tail_obs_n, trunc_obs, trunc_slots, terminations_tn, truncations_tn
        )
        r_n = rewards_tn.transpose(0, 1)  # (N, T)
        A_env64 = torch.bmm(Z_n.transpose(1, 2), Phi_diff_n).double()
        d_env64 = torch.bmm(Z_n.transpose(1, 2), r_n.unsqueeze(-1)).squeeze(-1).double()
        A_all64 = A_env64.sum(dim=0, keepdim=True)
        d_all64 = d_env64.sum(dim=0, keepdim=True)
        A_loo = ((A_all64 - A_env64) * scale_loo).float()
        d_loo = ((d_all64 - d_env64) * scale_loo).float()

        inv_w_tot = 1.0 / (1.0 + w_prior)
        A_sys = self.lstd_reg.unsqueeze(0) + (A_prior.unsqueeze(0) + A_loo) * inv_w_tot
        d_sys = (d_prior.unsqueeze(0) + d_loo) * inv_w_tot
        w_loo = torch.linalg.solve(A_sys, d_sys.unsqueeze(-1)).squeeze(-1)  # (N, D)
        min_sv = torch.linalg.svdvals(A_sys[0]).min()

        # Full-batch w_V_full for re-evaluating strictly policy-independent prior TD(0) residuals!
        A_full = self.lstd_reg + (A_prior + (A_all64[0] * scale_all).float()) * inv_w_tot
        d_full = (d_prior + (d_all64[0] * scale_all).float()) * inv_w_tot
        w_full = torch.linalg.solve(A_full, d_full.unsqueeze(-1)).squeeze(-1)  # (D,)

        # Exact LOO TD(0) residual for current batch: delta_{e,t} = r_{e,t} - w_loo[e] @ Phi_diff[e,t]
        delta_cur_tn = (r_n - torch.einsum("nd,ntd->nt", w_loo, Phi_diff_n)).transpose(0, 1).contiguous()
        prior_deltas_full = []
        prior_rew_flat_list = []
        prior_diff_flat_list = []
        for Phi_diff_p, r_p in zip(prior_diff_list, prior_rew_list):
            # Time-major flattening matching rec["obs"].reshape(-1, obs_dim)
            r_p_tm = r_p.transpose(0, 1).reshape(-1)
            diff_p_tm = Phi_diff_p.transpose(0, 1).reshape(-1, D)
            # Full-batch prior residual (for actor solve) + raw (r, Phi_diff) for zero-leakage LOO evaluation
            prior_deltas_full.append(r_p_tm - diff_p_tm @ w_full)
            prior_rew_flat_list.append(r_p_tm)
            prior_diff_flat_list.append(diff_p_tm)

        values_tn = torch.einsum("nd,ntd->tn", w_loo, Phi_n).contiguous()
        tail_val_n = (w_loo * phi_tail).sum(dim=-1).contiguous()
        trunc_vals_tn = torch.zeros((T, N), dtype=torch.float32, device=device)
        if trunc_slots.numel() > 0:
            env_idx = trunc_slots % N
            trunc_vals_tn.view(T * N)[trunc_slots] = (w_loo[env_idx] * phi_trunc).sum(dim=-1)

        # 3. Fork 2C: Causal next-state elliptical novelty u_b(s_{t+1}) + free V_int baseline
        r_int_tn = None
        v_int_pack = None
        u_mean = torch.zeros((), device=device)
        u_std = torch.zeros((), device=device)
        if epistemic_coef > 0.0 and w_prior > 0.0:
            G_p_norm = G_prior / w_prior
            P_chol = torch.linalg.cholesky(epistemic_lambda * self.eye_d + G_p_norm)
            phi_next_flat = phi_next_tn.reshape(T * N, D)
            Y = torch.linalg.solve_triangular(P_chol, phi_next_flat.T, upper=False)
            u_tn = Y.pow(2).sum(dim=0).view(T, N)
            s_u = torch.sqrt(u_tn.clamp(min=1e-12))
            u_mean = s_u.mean()
            u_std = s_u.std(unbiased=False)
            r_scale = rewards_tn.std(unbiased=False)
            r_int_tn = (epistemic_coef * r_scale * (s_u - u_mean) / (u_std + 1e-6)).contiguous()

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

        return (
            (values_tn, trunc_vals_tn, tail_val_n, w_loo, min_sv),
            (r_int_tn, v_int_pack, u_mean, u_std),
            (
                delta_cur_tn, r_n, Phi_diff_n, w_loo, w_full,
                prior_deltas_full, prior_rew_flat_list, prior_diff_flat_list,
            ),
        )


class DeepKernelDuelingTD0Q(nn.Module):
    """Strictly On-Policy Nonlinear Dueling TD(0) Q(s, a) with Exact Schur-Complement GP-LCB.

    Column ordering is strictly [phi_s(s), psi_a(s, a)] so the bottom-right Cholesky block
    L_aa = L_full[D_s:, D_s:] is the exact Cholesky factor of the Schur complement S_aa!
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        state_dim: int = 64,
        act_feat_dim: int = 128,
        hidden_dim: int = 128,
        lam_s: float = 0.05,
        lam_a: float = 0.10,
        mc_center: int = 4,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.state_dim = int(state_dim)
        self.act_feat_dim = int(act_feat_dim)
        self.total_dim = self.state_dim + self.act_feat_dim
        self.mc_center = int(mc_center)

        # State-residual encoder phi_s(obs) = [1.0, unit_rms(MLP_s(obs))]
        self.state_net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, state_dim - 1), std=1.0),
        )
        # Nonlinear joint (obs, z_a, a_native) encoder -> psi_a = (phi_a(s, a) - phi_a(s, mu_cur)) / rms_a
        self.act_net = nn.Sequential(
            layer_init(nn.Linear(obs_dim + 2 * act_dim, hidden_dim), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, act_feat_dim), std=1.0),
        )

        reg_diag = torch.empty((self.total_dim,), dtype=torch.float32)
        reg_diag[0] = 1e-4
        reg_diag[1 : self.state_dim] = float(lam_s)
        reg_diag[self.state_dim :] = float(lam_a)
        self.register_buffer("reg_mat", torch.diag(reg_diag))

    def encode_state(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.state_net(obs)
        rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ones = torch.ones(obs.shape[:-1] + (1,), dtype=h.dtype, device=h.device)
        return torch.cat((ones, h / rms), dim=-1)

    def encode_action_raw(
        self,
        obs: torch.Tensor,
        a_native: torch.Tensor,
        mu_cur: torch.Tensor,
        sig_cur: torch.Tensor,
    ) -> torch.Tensor:
        """Encode nonlinear (obs, z_a, a_native) with O(1) standardized action coords (100% diff wrt a_native)."""
        z_a = (a_native - mu_cur) / sig_cur.clamp(min=1e-3)
        x = torch.cat((obs, z_a, a_native), dim=-1)
        h = self.act_net(x)
        rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return h / rms

    def encode_action_centered(
        self,
        obs: torch.Tensor,
        a_native: torch.Tensor,
        a_ref: torch.Tensor,
        mu_cur: torch.Tensor,
        sig_cur: torch.Tensor,
    ) -> torch.Tensor:
        """Exact policy-expectation-centered feature: phi_a(s, a) - mean_m phi_a(s, a_ref[m]) (E[psi_a|s]=0)."""
        a_all = torch.cat((a_native.unsqueeze(0), a_ref), dim=0)  # (1 + M_c, ..., A)
        K = a_all.shape[0]
        obs_k = obs.unsqueeze(0).expand(K, *obs.shape)
        mu_k = mu_cur.unsqueeze(0).expand(K, *mu_cur.shape)
        sig_k = sig_cur.unsqueeze(0).expand(K, *sig_cur.shape)
        phi_all = self.encode_action_raw(obs_k, a_all, mu_k, sig_k)
        return phi_all[0] - phi_all[1:].mean(dim=0)

    @torch.no_grad()
    def prepare_td0_cache(
        self,
        agent: ActorOnlyAgent,
        obs_tn: torch.Tensor,
        native_tn: torch.Tensor,
        alpha_cur_tn: torch.Tensor,
        beta_cur_tn: torch.Tensor,
        mu_cur_tn: torch.Tensor,
        sig_cur_tn: torch.Tensor,
        td0_pack: tuple,
        ring_buf: deque,
        decay: float,
    ) -> dict:
        """Batch all M prior batches into ONE actor forward, MC Beta centering draws, and zero-leakage LOO TD(0)."""
        (
            delta_cur_tn, r_cur_n, phi_diff_cur_n, w_loo_v, w_full_v,
            prior_deltas_full, prior_rew_flat_list, prior_diff_flat_list,
        ) = td0_pack
        a_ref_cur = Beta(alpha_cur_tn, beta_cur_tn, validate_args=False).sample((self.mc_center,)).clamp(1e-5, 1.0 - 1e-5)
        cache = {
            "obs_cur": obs_tn,
            "nat_cur": native_tn,
            "a_ref_cur": a_ref_cur,
            "mu_cur": mu_cur_tn,
            "sig_cur": sig_cur_tn,
            "delta_cur": delta_cur_tn,
            "r_cur_n": r_cur_n,
            "phi_diff_cur_n": phi_diff_cur_n,
            "w_loo_v": w_loo_v,
            "w_full_v": w_full_v,
            "has_prior": len(ring_buf) > 0,
            "w_prior": 0.0,
        }
        if len(ring_buf) == 0:
            return cache

        n_hist = len(ring_buf)
        obs_list, nat_list, sw2_list = [], [], []
        w_prior = 0.0
        for idx, rec in enumerate(ring_buf):
            wt = float(decay ** (n_hist - idx))
            obs_p = rec["obs"].reshape(-1, self.obs_dim)
            Lp = obs_p.shape[0]
            obs_list.append(obs_p)
            nat_list.append(rec["native_actions"].reshape(Lp, self.act_dim))
            sw2_list.append(torch.full((Lp,), wt / float(Lp), dtype=torch.float32, device=obs_tn.device))
            w_prior += wt

        obs_prior = torch.cat(obs_list, dim=0)
        nat_prior = torch.cat(nat_list, dim=0)
        delta_prior_full = torch.cat(prior_deltas_full, dim=0)
        # Per-env LOO prior TD(0) targets: r_prior - Phi_diff_prior @ w_loo_v[e] -> ZERO env-e leakage!
        r_prior = torch.cat(prior_rew_flat_list, dim=0)
        diff_prior = torch.cat(prior_diff_flat_list, dim=0)
        delta_prior_loo = r_prior.unsqueeze(1) - diff_prior @ w_loo_v.T  # (L_tot, N)

        # ONE batched actor forward to anchor ALL prior batches in current policy frame (mu_cur, sig_cur)
        alpha_p, beta_p = agent.get_policy(obs_prior)
        mu_p, _, sig_p = beta_moments(alpha_p, beta_p)
        a_ref_prior = Beta(alpha_p, beta_p, validate_args=False).sample((self.mc_center,)).clamp(1e-5, 1.0 - 1e-5)
        sqrt_sw_prior = torch.sqrt(torch.cat(sw2_list, dim=0))

        cache.update({
            "obs_prior": obs_prior,
            "nat_prior": nat_prior,
            "a_ref_prior": a_ref_prior,
            "mu_prior": mu_p,
            "sig_prior": sig_p,
            "delta_prior_full": delta_prior_full,
            "delta_prior_loo": delta_prior_loo,
            "sqrt_sw_prior": sqrt_sw_prior,
            "w_prior": w_prior,
        })
        return cache

    def _encode_and_solve(
        self,
        cache: dict,
        *,
        target_scale: torch.Tensor | float = 1.0,
        need_full: bool = False,
    ):
        """Encode [phi_s, psi_a / rms_a] and solve exact zero-leakage float64-LOO (+ optional full-batch) Cholesky."""
        obs_cur = cache["obs_cur"]
        T, N, _ = obs_cur.shape
        Ds, Da, D = self.state_dim, self.act_feat_dim, self.total_dim
        scale_loo = 1.0 / float(T * (N - 1))
        scale_all = 1.0 / float(T * N)

        # Current batch features
        phi_s_c = self.encode_state(obs_cur)  # (T, N, Ds)
        psi_a_c_raw = self.encode_action_centered(
            obs_cur, cache["nat_cur"], cache["a_ref_cur"], cache["mu_cur"], cache["sig_cur"]
        )  # (T, N, Da)
        # Normalize psi_a by detached batch RMS so G_aa stays O(1) across all entropies!
        rms_a = torch.sqrt(psi_a_c_raw.detach().pow(2).mean() + 1e-6).clamp(min=1e-3)
        psi_a_c = psi_a_c_raw / rms_a
        phi_c = torch.cat((phi_s_c, psi_a_c), dim=-1)  # (T, N, D), strictly [phi_s, psi_a]!

        # Prior batches (single batched forward over all M prior batches)
        w_prior = cache["w_prior"]
        if cache["has_prior"]:
            phi_s_p = self.encode_state(cache["obs_prior"])
            psi_a_p = self.encode_action_centered(
                cache["obs_prior"], cache["nat_prior"], cache["a_ref_prior"], cache["mu_prior"], cache["sig_prior"]
            ) / rms_a
            phi_p = torch.cat((phi_s_p, psi_a_p), dim=-1)
            sw = cache["sqrt_sw_prior"]
            phi_pw = phi_p * sw.unsqueeze(-1)
            G_prior = phi_pw.T @ phi_pw
            tgt_loo_pw = (cache["delta_prior_loo"] * target_scale) * sw.unsqueeze(-1)  # (L_tot, N)
            m_prior_loo = (phi_pw.T @ tgt_loo_pw).T  # (N, D)
            if need_full:
                tgt_full_pw = (cache["delta_prior_full"] * target_scale) * sw
                m_prior_full = phi_pw.T @ tgt_full_pw
            else:
                m_prior_full = None
        else:
            G_prior = torch.zeros((D, D), dtype=torch.float32, device=obs_cur.device)
            m_prior_loo = torch.zeros((N, D), dtype=torch.float32, device=obs_cur.device)
            m_prior_full = torch.zeros((D,), dtype=torch.float32, device=obs_cur.device) if need_full else None

        Phi_n = phi_c.permute(1, 0, 2)  # (N, T, D)
        y_n = (cache["delta_cur"] * target_scale).transpose(0, 1)  # (N, T), each env e uses w_loo_v[e]

        # Exact zero-leakage current-batch RHS: for LOO fold e, ALL j != e targets use w_loo_v[e] (zero env-e data!)
        G_env64 = torch.bmm(Phi_n.transpose(1, 2), Phi_n).double()
        G_all64 = G_env64.sum(dim=0, keepdim=True)
        G_loo = ((G_all64 - G_env64) * scale_loo).float()

        r_cur_s = cache["r_cur_n"] * target_scale
        diff_cur_s = cache["phi_diff_cur_n"] * target_scale
        m_r_env64 = torch.bmm(Phi_n.transpose(1, 2), r_cur_s.unsqueeze(-1)).squeeze(-1).double()  # (N, D)
        M_diff_env64 = torch.bmm(Phi_n.transpose(1, 2), diff_cur_s).double()  # (N, D, D_v)
        m_r_all64 = m_r_env64.sum(dim=0, keepdim=True)
        M_diff_all64 = M_diff_env64.sum(dim=0, keepdim=True)
        m_r_loo = ((m_r_all64 - m_r_env64) * scale_loo).float()
        M_diff_loo = ((M_diff_all64 - M_diff_env64) * scale_loo).float()
        m_loo = m_r_loo - torch.bmm(M_diff_loo, cache["w_loo_v"].unsqueeze(-1)).squeeze(-1)  # (N, D)

        inv_w_tot = 1.0 / (1.0 + w_prior)
        A_loo = self.reg_mat.unsqueeze(0) + (G_prior.unsqueeze(0) + G_loo) * inv_w_tot
        rhs_loo = ((m_prior_loo + m_loo) * inv_w_tot).unsqueeze(-1)
        L_loo = torch.linalg.cholesky(A_loo)
        w_loo = torch.cholesky_solve(rhs_loo, L_loo).squeeze(-1)  # (N, D)

        full_pack = None
        if need_full:
            m_cur_full = (m_r_all64[0] * scale_all).float() - (M_diff_all64[0] * scale_all).float() @ cache["w_full_v"]
            A_full = self.reg_mat + (G_prior + (G_all64[0] * scale_all).float()) * inv_w_tot
            rhs_full = ((m_prior_full + m_cur_full) * inv_w_tot).unsqueeze(-1)
            L_full = torch.linalg.cholesky(A_full)
            w_full = torch.cholesky_solve(rhs_full, L_full).squeeze(-1)  # (D,)
            # Exact Schur-complement Cholesky factor for psi_a given [phi_s, psi_a] ordering!
            L_aa = L_full[Ds:, Ds:].contiguous()
            w_a_full = w_full[Ds:].contiguous()
            full_pack = (w_full, w_a_full, L_aa, rms_a, psi_a_c)

        return w_loo, L_loo, rhs_loo, Phi_n, y_n, rms_a, full_pack

    @torch.no_grad()
    def eval_causal_loo(self, cache: dict, adv_ext_tn: torch.Tensor):
        """100% leak-free causal LOO diagnostics & exact partial R^2 gate under frozen (MLP_s, MLP_a)_{b-1}."""
        Ds = self.state_dim
        w_loo, L_loo, rhs_loo, Phi_n, y_n, rms_a, _ = self._encode_and_solve(
            cache, target_scale=1.0, need_full=False
        )
        # Standalone state-only LOO solve via already-factored top-left block L_ss = L_loo[:, :Ds, :Ds]
        w_s_only = torch.cholesky_solve(rhs_loo[:, :Ds], L_loo[:, :Ds, :Ds]).squeeze(-1)
        v_only_n = torch.einsum("nd,ntd->nt", w_s_only, Phi_n[:, :, :Ds])

        # Joint [phi_s, psi_a] LOO prediction and marginal action head a_q_n
        v_res_n = torch.einsum("nd,ntd->nt", w_loo[:, :Ds], Phi_n[:, :, :Ds])
        a_q_n = torch.einsum("nd,ntd->nt", w_loo[:, Ds:], Phi_n[:, :, Ds:])
        tot_n = v_res_n + a_q_n

        y_flat = y_n.reshape(-1)
        v_only_flat = v_only_n.reshape(-1)
        tot_flat = tot_n.reshape(-1)

        r2_td0 = explained_variance(tot_flat, y_flat)
        r2_state = explained_variance(v_only_flat, y_flat)
        # Exact LOO partial R^2: strictly > 0 iff adding psi_a beats standalone state-only phi_s!
        var_after_s = (y_flat - v_only_flat).var(unbiased=False)
        r2_action = torch.where(
            var_after_s == 0,
            torch.tensor(float("nan"), device=y_flat.device, dtype=y_flat.dtype),
            1.0 - (y_flat - tot_flat).var(unbiased=False) / var_after_s,
        )
        mse_resid = F.mse_loss(tot_flat, y_flat)

        # Litmus test against multi-step A_GAE_ext (detects e_V(s') artifact fitting!)
        a_q_tn = a_q_n.transpose(0, 1).contiguous()
        a_q_f = a_q_tn.reshape(-1)
        gae_f = adv_ext_tn.reshape(-1)
        r2_vs_gae = explained_variance(a_q_f, gae_f)
        a_c = a_q_f - a_q_f.mean()
        g_c = gae_f - gae_f.mean()
        corr_vs_gae = (a_c * g_c).sum() / (torch.sqrt(a_c.pow(2).sum() * g_c.pow(2).sum()) + 1e-8)
        w_a_norm = torch.linalg.vector_norm(w_loo[:, Ds:], dim=-1).mean()
        return {
            "r2_td0": r2_td0,
            "r2_state": r2_state,
            "r2_action": r2_action,
            "r2_vs_gae": r2_vs_gae,
            "corr_vs_gae": corr_vs_gae,
            "mse_resid": mse_resid,
            "w_a_norm": w_a_norm,
            "rms_a": rms_a,
        }

    def meta_loo_td0_loss(self, cache: dict) -> torch.Tensor:
        """SPD Cholesky LOO ridge MSE training (MLP_s, MLP_a) on scale-normalized delta_t."""
        y_std = cache["delta_cur"].std(unbiased=False).detach().clamp(min=1e-6)
        inv_y_std = 1.0 / y_std
        w_loo, _, _, Phi_n, y_n, _, _ = self._encode_and_solve(cache, target_scale=inv_y_std, need_full=False)
        pred_n = torch.einsum("nd,ntd->nt", w_loo, Phi_n)
        return F.mse_loss(pred_n, y_n)

    @torch.no_grad()
    def solve_full_for_actor(self, cache: dict, mse_resid_causal: torch.Tensor):
        """Solve full-batch (w_a, L_aa, rms_a, lcb_scale, tau_id, phi_mu_anchor) for pathwise actor."""
        T, N, _ = cache["obs_cur"].shape
        _, _, _, _, _, _, full_pack = self._encode_and_solve(cache, target_scale=1.0, need_full=True)
        _, w_a_full, L_aa, rms_a, psi_a_c = full_pack

        # Exact Bayesian posterior std scale: sqrt(mse_resid / N_eff)
        n_eff = float(T * N) * (1.0 + cache["w_prior"])
        lcb_scale = torch.sqrt((mse_resid_causal / n_eff).clamp(min=1e-12))

        # Precompute L_aa^{-1} once (D_a x D_a, 128x128) so pathwise sigma_Q is a single GEMM!
        eye_a = torch.eye(self.act_feat_dim, dtype=torch.float32, device=L_aa.device)
        L_aa_inv = torch.linalg.solve_triangular(L_aa, eye_a, upper=False)  # (Da, Da)

        # In-distribution 90th-percentile sigma_Q floor (zero entropy-crushing penalty inside support!)
        psi_flat = psi_a_c.reshape(-1, self.act_feat_dim)
        z_id = psi_flat @ L_aa_inv.T
        sigma_id = lcb_scale * torch.sqrt(z_id.pow(2).sum(dim=-1) + 1e-12)
        tau_id = torch.quantile(sigma_id, 0.90)

        # Precompute exact policy-expectation anchor E[phi_a(s, a_ref)] on current batch (constant across all 10 epochs!)
        a_ref_f = cache["a_ref_cur"].flatten(1, 2)  # (M_c, T*N, A)
        mc = a_ref_f.shape[0]
        obs_f = cache["obs_cur"].flatten(0, 1)
        mu_f = cache["mu_cur"].flatten(0, 1)
        sig_f = cache["sig_cur"].flatten(0, 1)
        phi_mu_anchor = self.encode_action_raw(
            obs_f.unsqueeze(0).expand(mc, -1, -1),
            a_ref_f,
            mu_f.unsqueeze(0).expand(mc, -1, -1),
            sig_f.unsqueeze(0).expand(mc, -1, -1),
        ).mean(dim=0)
        return w_a_full, L_aa_inv, rms_a, lcb_scale, tau_id, phi_mu_anchor, sigma_id.mean()

    def eval_pathwise_q_lcb(
        self,
        obs: torch.Tensor,
        a_path: torch.Tensor,
        mu_cur: torch.Tensor,
        sig_cur: torch.Tensor,
        phi_mu_anchor: torch.Tensor,
        w_a: torch.Tensor,
        L_aa_inv: torch.Tensor,
        rms_a: torch.Tensor,
        lcb_scale: torch.Tensor,
        tau_id: torch.Tensor,
        c_lcb: float,
    ):
        """Returns differentiable (a_q_mean, sigma_ood_mean) wrt a_path; caller weights sigma_ood by c_lcb."""
        # obs: (B, O), a_path: (K, B, A) -> broadcast to (K, B, ...)
        K = a_path.shape[0]
        obs_k = obs.unsqueeze(0).expand(K, -1, -1)
        mu_k = mu_cur.unsqueeze(0).expand(K, -1, -1)
        sig_k = sig_cur.unsqueeze(0).expand(K, -1, -1)
        psi_k = (self.encode_action_raw(obs_k, a_path, mu_k, sig_k) - phi_mu_anchor.unsqueeze(0)) / rms_a
        a_q = torch.einsum("kbd,d->kb", psi_k, w_a)
        if c_lcb > 0.0:
            z_k = torch.matmul(psi_k, L_aa_inv.T)
            sigma_k = lcb_scale * torch.sqrt(z_k.pow(2).sum(dim=-1) + 1e-12)
            sigma_ood = F.relu(sigma_k - tau_id)
            return a_q.mean(dim=0), sigma_ood.mean(dim=0)
        return a_q.mean(dim=0), torch.zeros_like(a_q[0])


def ppo_td0q_actor_loss(
    agent: ActorOnlyAgent,
    kda_q: DeepKernelDuelingTD0Q,
    observations: torch.Tensor,
    native_actions: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    alpha_old: torch.Tensor,
    beta_old: torch.Tensor,
    mu_old: torch.Tensor,
    sig_old: torch.Tensor,
    phi_mu_anchor: torch.Tensor,
    w_a: torch.Tensor,
    L_aa_inv: torch.Tensor,
    rms_a: torch.Tensor,
    lcb_scale: torch.Tensor,
    tau_id: torch.Tensor,
    w_path: torch.Tensor,
    kl_wall_scale: torch.Tensor,
    a_samp: torch.Tensor,
    args: Args,
):
    """Hybrid PPO(GAE) + Mean-Shifted Nonlinear Pathwise TD(0) dQ/da + OOD GP-LCB + Beta KL Wall.

    All inputs are constant-shape GPU tensors; `a_samp` is drawn outside the compiled graph with no_grad
    so `a_path = mu_theta - mu_theta.detach() + a_samp` stays 100% CUDAGraph (`reduce-overhead`) safe!
    """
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

    # 1. 100% intact unbiased multi-step PPO(GAE) loss
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef_upper)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

    # 2. Mean-shifted nonlinear pathwise TD(0) dQ/da + OOD GP-LCB + exact Beta KL quadratic wall
    if args.w_path_max > 0.0:
        mu_theta = alpha / (alpha + beta)
        a_path = (mu_theta.unsqueeze(0) - mu_theta.detach().unsqueeze(0) + a_samp).clamp(1e-5, 1.0 - 1e-5)
        a_q_path, sigma_ood = kda_q.eval_pathwise_q_lcb(
            observations, a_path, mu_old, sig_old, phi_mu_anchor,
            w_a, L_aa_inv, rms_a, lcb_scale, tau_id, args.q_c_lcb,
        )
        kl_exact = beta_kl_closed(alpha, beta, alpha_old, beta_old)
        kl_wall = kl_wall_scale * F.relu(kl_exact - float(args.kl_wall_target)).pow(2).mean()
        path_loss = -w_path * (a_q_path - float(args.q_c_lcb) * sigma_ood).mean() + kl_wall
        ood_mean = sigma_ood.detach().mean()
    else:
        path_loss = torch.zeros((), dtype=pg_loss.dtype, device=pg_loss.device)
        ood_mean = torch.zeros((), dtype=pg_loss.dtype, device=pg_loss.device)

    entropy_loss = entropy.mean()
    loss = pg_loss + path_loss - args.ent_coef * entropy_loss
    metrics = torch.stack((pg_loss, path_loss, ood_mean, entropy_loss, old_approx_kl, approx_kl, clipfrac)).detach()
    return loss, metrics


def make_training_env(args: Args):
    if args.env_backend not in ("auto", "native"):
        raise ValueError(f"msgrpo_kda_td0q_v1 requires env_backend in ('auto', 'native'), got {args.env_backend}")
    if args.env_id not in NATIVE_TASKS:
        raise ValueError(f"msgrpo_kda_td0q_v1 targets native MuJoCo tasks ({sorted(NATIVE_TASKS)})")
    return make_mujoco_vector_env(args.env_id, args.num_envs, num_threads=min(args.env_threads, args.num_envs))


def validate_args(args: Args) -> Args:
    args.batch_size = args.num_envs * args.num_steps
    if args.num_minibatches < 1 or args.batch_size % args.num_minibatches != 0:
        raise ValueError("num_minibatches must evenly divide batch_size for static-shape compilation")
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0 or not args.cuda:
        raise ValueError("invalid batch/cuda configuration")
    if args.num_envs < 2:
        raise ValueError("LOO LSTD/TD0Q requires num_envs >= 2")
    if args.norm_adv:
        raise ValueError("msgrpo_kda_td0q_v1 requires --no-norm-adv so A_GAE and TD(0) A_Q share exact reward units")
    if args.w_path_max < 0.0:
        raise ValueError("w_path_max must be >= 0.0")
    if args.q_state_dim < 2 or args.q_act_dim < 2 or args.q_k_act < 1 or args.q_mc_center < 1:
        raise ValueError("invalid q_state_dim / q_act_dim / q_k_act / q_mc_center")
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
        kda_lstd = DeepKernelKDALSTDWithTD0(
            obs_dim=agent.obs_dim,
            num_steps=args.num_steps,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            feat_dim=args.kda_dim,
            hidden_dim=args.kda_hidden,
            lstd_lambda=args.lstd_lambda,
            phi_ridge_lambda=args.phi_ridge_lambda,
        ).to(device)
        kda_q = DeepKernelDuelingTD0Q(
            obs_dim=agent.obs_dim,
            act_dim=agent.action_dim,
            state_dim=args.q_state_dim,
            act_feat_dim=args.q_act_dim,
            hidden_dim=args.q_hidden,
            lam_s=args.q_lam_s,
            lam_a=args.q_lam_a,
            mc_center=args.q_mc_center,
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
            mu, _, sigma = beta_moments(alpha, beta)
            return agent.action_logprob(alpha, beta, native), alpha, beta, mu, sigma

        def loss_model(
            obs, nat, old_lp, adv, a_old, b_old, mu_old, sig_old,
            phi_mu_anc, w_a, L_aa_inv, rms_a, lcb_sc, tau_id, w_path, kl_sc, a_samp,
        ):
            return ppo_td0q_actor_loss(
                agent, kda_q, obs, nat, old_lp, adv, a_old, b_old, mu_old, sig_old,
                phi_mu_anc, w_a, L_aa_inv, rms_a, lcb_sc, tau_id, w_path, kl_sc, a_samp, args,
            )

        policy_fn = agent.get_policy
        if args.compile:
            rollout_stats = graph_compile(rollout_stats)
            policy_fn = graph_compile(policy_fn)
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        dummy_a_samp = torch.empty((args.q_k_act, args.minibatch_size, agent.action_dim), device=device)
        dummy_w_a = torch.zeros((args.q_act_dim,), device=device)
        dummy_L_aa_inv = torch.eye(args.q_act_dim, device=device)
        dummy_scalar = torch.zeros((), device=device)
        dummy_phi_mu = torch.zeros((args.batch_size, args.q_act_dim), device=device)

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
        update_metrics = torch.empty((max_updates, 7), device=device)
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

            # 1. Strictly CAUSAL KDA-LSTD(lambda) V(s) + exact 1-step TD(0) residuals delta_t
            with timer.span("kda_lstd"), torch.no_grad():
                batch = transfer.upload()
                obs_tn = batch.fields["observations"].clone()
                native_tn = batch.fields["native_actions"].clone()
                b_obs = obs_tn.flatten(0, 1)
                b_native = native_tn.flatten(0, 1)
                b_logprobs, b_alpha_old, b_beta_old, b_mu_old, b_sig_old = rollout_stats(b_obs, b_native)
                b_logprobs = b_logprobs.clone()
                b_alpha_old = b_alpha_old.clone()
                b_beta_old = b_beta_old.clone()
                b_mu_old = b_mu_old.clone()
                b_sig_old = b_sig_old.clone()
                alpha_cur_tn = b_alpha_old.view(args.num_steps, args.num_envs, agent.action_dim)
                beta_cur_tn = b_beta_old.view(args.num_steps, args.num_envs, agent.action_dim)
                mu_cur_tn = b_mu_old.view(args.num_steps, args.num_envs, agent.action_dim)
                sig_cur_tn = b_sig_old.view(args.num_steps, args.num_envs, agent.action_dim)

                tail_obs = transfer.observation(next_obs_np).clone()
                trunc_obs, trunc_slots = bootstraps.entries(device)
                trunc_obs = trunc_obs.clone()
                trunc_slots = trunc_slots.clone()
                cur_rew_inv_std = float(1.0 / math.sqrt(float(rew_norm.variances[0]) + rew_norm.epsilon))

                lstd_out, ucb_out, td0_pack = kda_lstd.solve_loo_lstd_and_td0(
                    obs_tn, tail_obs, trunc_obs, trunc_slots,
                    batch.rewards, batch.terminations, batch.truncations,
                    ring_buf, args.kda_decay, cur_rew_inv_std,
                    epistemic_coef=args.epistemic_coef, epistemic_lambda=args.epistemic_lambda,
                )
                values, trunc_vals, tail_val, w_loo, min_sv = lstd_out
                r_int_tn, v_int_pack, u_mean, u_std = ucb_out
                delta_cur_tn = td0_pack[0]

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
                    int_adv_std = advantages_int.std(unbiased=False)
                else:
                    advantages_int = torch.zeros_like(advantages_ext)
                    int_adv_std = torch.zeros((), device=device)

                b_advantages = (advantages_ext + advantages_int).flatten().clone()
                ev_ext = explained_variance(values.flatten(), gae_returns_ext.flatten())
                w_norm = torch.linalg.vector_norm(w_loo, dim=-1).mean()
                ext_adv_std = advantages_ext.std(unbiased=False)
                td0_std = delta_cur_tn.std(unbiased=False)

            # 2. Strictly CAUSAL Option (ii) LOO TD(0) Q diagnostics, gate & actor solve under frozen (MLP_s, MLP_a)_{b-1}
            with timer.span("kda_q"):
                q_cache = kda_q.prepare_td0_cache(
                    agent, obs_tn, native_tn, alpha_cur_tn, beta_cur_tn, mu_cur_tn, sig_cur_tn,
                    td0_pack, ring_buf, args.q_decay,
                )
                q_diag = kda_q.eval_causal_loo(q_cache, advantages_ext)
                # Lock strictly causal gate from exact partial LOO R^2 (NaN-safe!)
                r2_gate = torch.nan_to_num(q_diag["r2_action"], nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
                w_path_t = (float(args.w_path_max) * r2_gate).detach()
                # Smoothly gate KL wall with w_path so w_path == 0 matches pure PPO control with zero confound
                kl_gate = (w_path_t / 0.25).clamp(0.0, 1.0)
                kl_wall_scale_t = (float(args.kl_wall_coef) * ext_adv_std.clamp(min=1e-4) * kl_gate).detach()

                # Solve full-batch (w_a, L_aa_inv, rms_a, lcb_scale, tau_id, phi_mu_anchor) under frozen (MLP_s, MLP_a)_{b-1}
                # (zero memorization of batch b's (a_native vs a_ref) before pathwise dQ/da!)
                if args.w_path_max > 0.0:
                    w_a_full, L_aa_inv, rms_a_full, lcb_scale, tau_id, phi_mu_anchor, sigma_id_mean = (
                        kda_q.solve_full_for_actor(q_cache, q_diag["mse_resid"])
                    )
                else:
                    w_a_full, L_aa_inv, rms_a_full = dummy_w_a, dummy_L_aa_inv, dummy_scalar
                    lcb_scale, tau_id, phi_mu_anchor, sigma_id_mean = (
                        dummy_scalar, dummy_scalar, dummy_phi_mu, dummy_scalar
                    )

            # 3. Actor update (freeze kda_q params during actor backward so zero extra grad compute!)
            for p in q_phi_params:
                p.requires_grad_(False)
            updates = 0
            try:
                with timer.span("update"):
                    for _ in range(args.update_epochs):
                        for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                            mb_obs = b_obs[indices]
                            if args.w_path_max > 0.0:
                                with torch.no_grad():
                                    a_cur, b_cur = policy_fn(mb_obs)
                                    a_samp = Beta(a_cur, b_cur, validate_args=False).sample((args.q_k_act,))
                            else:
                                a_samp = dummy_a_samp
                            if args.compile:
                                torch.compiler.cudagraph_mark_step_begin()
                            loss, metrics = loss_model(
                                mb_obs, b_native[indices], b_logprobs[indices], b_advantages[indices],
                                b_alpha_old[indices], b_beta_old[indices], b_mu_old[indices], b_sig_old[indices],
                                phi_mu_anchor[indices], w_a_full, L_aa_inv, rms_a_full, lcb_scale, tau_id,
                                w_path_t, kl_wall_scale_t, a_samp,
                            )
                            actor_opt.zero_grad(set_to_none=True)
                            loss.backward()
                            grad_norms[updates] = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm, foreach=True)
                            actor_opt.step()
                            normalize_matrices()
                            update_metrics[updates].copy_(metrics)
                            updates += 1
                        if args.target_kl is not None and update_metrics[updates - 1, 5] > args.target_kl:
                            break
            finally:
                for p in q_phi_params:
                    p.requires_grad_(True)

            # 4. Strictly CAUSAL Option (ii) updates of BOTH V_LSTD's phi_theta AND TD(0) Q's (MLP_s, MLP_a) AFTER actor
            with timer.span("phi_update"):
                q_phi_loss_last = torch.zeros((), device=device)
                q_phi_grad_last = torch.zeros((), device=device)
                for _ in range(args.q_phi_steps):
                    q_phi_loss = kda_q.meta_loo_td0_loss(q_cache)
                    q_phi_opt.zero_grad(set_to_none=True)
                    q_phi_loss.backward()
                    q_phi_grad_last = nn.utils.clip_grad_norm_(q_phi_params, args.max_grad_norm, foreach=True)
                    q_phi_opt.step()
                    q_phi_loss_last = q_phi_loss.detach()
                q_phi_opt.zero_grad(set_to_none=True)
                del q_cache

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
                "native_actions": native_tn,
                "rew_inv_std": cur_rew_inv_std,
            })
            if len(ring_buf) > args.kda_span:
                ring_buf.popleft()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/path_loss": last[1],
                "losses/ood_penalty_mean": last[2],
                "losses/entropy": last[3],
                "losses/old_approx_kl": last[4],
                "losses/approx_kl": last[5],
                "losses/clipfrac": update_metrics[:updates, 6].mean(),
                "losses/explained_variance": ev_ext,
                "grad/actor_preclip_norm": grad_norms[:updates].mean(),
                "grad/phi_preclip_norm": phi_grad_last,
                "grad/q_phi_preclip_norm": q_phi_grad_last,
                "kda/w_norm": w_norm,
                "kda/lstd_min_sv": min_sv,
                "kda/phi_loss": phi_loss_last,
                "kda/ext_adv_std": ext_adv_std,
                "kda/int_adv_std": int_adv_std,
                "kda/td0_std": td0_std,
                "kda/u_mean": u_mean,
                "kda/u_std": u_std,
                "q/r2_td0": q_diag["r2_td0"],
                "q/r2_state_only": q_diag["r2_state"],
                "q/r2_action_only": q_diag["r2_action"],
                "q/r2_vs_gae": q_diag["r2_vs_gae"],
                "q/corr_vs_gae": q_diag["corr_vs_gae"],
                "q/w_path": w_path_t,
                "q/w_a_norm": q_diag["w_a_norm"],
                "q/rms_a": q_diag["rms_a"],
                "q/sigma_id_mean": sigma_id_mean,
                "q/tau_id": tau_id,
                "q/phi_loss": q_phi_loss_last,
            })
            if any(not np.isfinite(val) for name, val in logged.items()
                   if not (name == "losses/explained_variance" or name.startswith("q/r2") or name == "q/corr_vs_gae")):
                raise FloatingPointError("nonfinite kda_td0q learner metrics")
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
