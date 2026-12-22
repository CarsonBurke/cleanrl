# Multi-Span-Batch GRPO Fork 2D: Batch-History Deep Expected-SARSA LSTDQ + All-Actions Beta PPO.
#
# Core hypothesis: V-LSTD(lambda=0.95) bakes stale policies pi_{b-k} into prior-batch traces, limiting batch-history
# leverage. Dueling Expected-SARSA LSTDQ solves Q^{pi_b}(s, a) = w_s^T phi_s(s) + w_a^T psi_a(s, a) directly across
# the M=4 batch history with ZERO target-policy staleness bias and ZERO importance sampling:
# 1. Factorized policy-centered action basis psi_a(s, a) = h_s(s) * (g(z_in, a) - E_{pi_b}[g(z_in, a') | s]) / rms_a
#    guarantees E_{pi_b}[psi_a(s', a') | s'] = 0 identically (so Phi_bar(s') = [phi_s(s'), 0], zero s' MC draws,
#    strictly SPD action block A_aa = Psi_a^T Psi_a + lam_a I, and exact zero-IS off-policy cross-block Z_s^T Psi_a).
# 2. Mixed-Trace LSTDQ (trace_k0=0.95 on current on-policy batch k=0, pure TD(0) on prior batches k=1..M; or pure
#    TD(0) LSTDQ(0) with trace_k0=0.0): ONE 224x224 16-env LOO LU solve (~0.6 ms) with O(1) trace scaling.
# 3. Fast strictly causal Option (ii) basis learning (ZERO Cholesky backprop): 32 compiled minibatch steps after actor
#    update with variance-normalized decoupled losses L_s(y_td0) + L_a(delta_td0), avoiding 100:1 V/A variance drowning.
# 4. Beta-native All-Actions PPO (K=8 draws a_k ~ pi_b(.|s_t), RLOO-centered A_k, standard clip 0.2, ZERO kl_wall,
#    ZERO dQ/da exploitation): supports both `pure_all_actions` and exact zero-bias `unbiased_cv` (All-Actions CV-PPO).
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

from cleanrl.awr.ppo_continuous_action_ppo_sepclip_control_v1 import ResidualHostMirror, layer_init
from cleanrl.msgrpo.msgrpo_kda_lstd_v1 import ActorOnlyAgent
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

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    capture_video: bool = False
    save_model: bool = False

    # Base matched apples-to-apples to msgrpo_kda_lstd_ucb_v1 (8,755 / 6,307 AUC / 63.7k SPS)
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

    # Batch-History Deep Expected-SARSA LSTDQ Critic
    state_dim: int = 128
    """D_s: 1 DC channel + D_s-1 learned unit-RMS state features phi_s(s)"""
    act_feat_dim: int = 96
    """D_a: factorized bilinear policy-centered action features psi_a(s, a) = h_s(s) * g_c(z_in, a)"""
    state_hidden: int = 128
    """hidden width of state encoder phi_s(s) and h_s(s)"""
    act_hidden: int = 64
    """hidden width of lightweight action encoder g(z_in, a_native)"""
    kda_span: int = 4
    """span-M prior batches leveraged via exact zero-IS TD(0) Expected-SARSA LSTDQ"""
    kda_decay: float = 0.5
    """exponential inter-batch decay across span-M history"""
    trace_k0: float = 0.95
    """eligibility trace lambda on current on-policy batch k=0 (0.0 = pure LSTDQ(0); 0.95 = Mixed-Trace LSTDQ)"""
    lam_s: float = 0.002
    """O(1)-normalized ridge on non-DC state channels 1..D_s-1 (matches lstd_lambda=0.02*(1-gl) in kda_lstd_v1)"""
    lam_a: float = 0.10
    """ridge on unit-RMS action channels Psi_a^T Psi_a"""
    q_mc_center: int = 16
    """on-policy Beta draws per state for g_bar(s) = E_{pi_b}[g(z_in, a')] (fast: only 12->64->96 MLP!)"""
    rep_steps: int = 32
    """compiled minibatch Option (ii) representation steps after actor update (zero Cholesky backprop!)"""
    rep_mb_size: int = 2048
    """minibatch size for compiled representation steps"""
    rep_mc_center: int = 8
    """on-policy Beta draws per minibatch state during representation training"""
    rep_weight_decay: float = 1e-4

    # Fork 2C Precision-Matrix Elliptical Exploration u_b(s_{t+1}) from G_{s,prior}
    epistemic_coef: float = 0.05
    epistemic_lambda: float = 0.1

    # Beta-Native All-Actions PPO Actor (ZERO kl_wall, ZERO dQ/da exploitation)
    actor_mode: str = "unbiased_cv"
    """'pure_all_actions' (zero A_GAE in actor) or 'unbiased_cv' (exact zero-bias All-Actions CV-PPO)"""
    k_actions: int = 8
    """number of fresh on-policy actions a_k ~ pi_b(.|s_t) evaluated per state in All-Actions PPO"""

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


class DeepKernelLSTDQ(nn.Module):
    """Dueling Expected-SARSA LSTDQ with factorized bilinear policy-centered action basis psi_a(s, a).

    Q(s, a) = w_s^T phi_s(s) + w_a^T psi_a(s, a), where:
      - phi_s(s) = [1.0, unit_rms(MLP_s(s))] in R^{D_s}
      - psi_a(s, a) = h_s(s) * (g(z_in, a_native) - E_{a'~pi_b}[g(z_in', a')]) / rms_a in R^{D_a}
    Because E_{pi_b}[psi_a(s', a') | s'] = 0 identically, Phi_bar(s') = [phi_s(s'), 0] with zero s' MC draws!
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_steps: int,
        gamma: float,
        trace_k0: float = 0.95,
        state_dim: int = 128,
        act_feat_dim: int = 96,
        state_hidden: int = 128,
        act_hidden: int = 64,
        lam_s: float = 0.002,
        lam_a: float = 0.05,
        mc_center: int = 16,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.num_steps = int(num_steps)
        self.gamma = float(gamma)
        self.trace_k0 = float(trace_k0)
        self.state_dim = int(state_dim)
        self.act_feat_dim = int(act_feat_dim)
        self.total_dim = self.state_dim + self.act_feat_dim
        self.mc_center = int(mc_center)

        # State basis phi_s(s) -> R^{D_s - 1} (prepended with DC 1.0)
        self.state_net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, state_hidden), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(state_hidden, state_hidden), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(state_hidden, state_dim - 1), std=1.0),
        )
        # Factorized state modulation h_s(s) = [ones(Da_const), unit_rms(MLP_hs(s))] -> R^{D_a}
        # Constant channels capture state-independent torque costs (-0.1 ||a||^2) with zero state overfitting!
        self.hs_const_dim = max(1, act_feat_dim // 4)
        self.hs_mod_dim = act_feat_dim - self.hs_const_dim
        self.hs_net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, state_hidden), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(state_hidden, self.hs_mod_dim), std=1.0),
        )
        # Lightweight action feature g(z_in, a_native) -> R^{D_a} (runs on J=16 draws in <0.5 ms!)
        self.g_net = nn.Sequential(
            layer_init(nn.Linear(2 * act_dim, act_hidden), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(act_hidden, act_hidden), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(act_hidden, act_feat_dim), std=1.0),
        )
        # Temporary linear heads for fast Option (ii) minibatch representation training (discarded at LSTDQ solve!)
        self.u_s = nn.Linear(state_dim, 1, bias=False)
        self.u_a = nn.Linear(act_feat_dim, 1, bias=False)
        nn.init.normal_(self.u_s.weight, mean=0.0, std=1.0 / math.sqrt(state_dim))
        self.u_s.weight.data[0, 0] = 0.0
        nn.init.normal_(self.u_a.weight, mean=0.0, std=1.0 / math.sqrt(act_feat_dim))

        # Diagonal ridge: DC channel 0 uses 1e-6, non-DC state uses lam_s, action uses lam_a
        reg_diag = torch.empty((self.total_dim,), dtype=torch.float32)
        reg_diag[0] = 1e-6
        reg_diag[1 : self.state_dim] = float(lam_s)
        reg_diag[self.state_dim :] = float(lam_a)
        self.register_buffer("reg_mat", torch.diag(reg_diag))
        self.register_buffer("reg_s_mat", torch.diag(reg_diag[: self.state_dim].clone()))
        self.register_buffer("eye_s", torch.eye(self.state_dim, dtype=torch.float32))

        # Precompute lower-triangular trace decay matrix L[t, k] = (gamma * trace_k0)^(t - k) for t >= k
        t_idx = torch.arange(num_steps, dtype=torch.float32)
        diff = t_idx.unsqueeze(1) - t_idx.unsqueeze(0)
        gl = self.gamma * self.trace_k0
        if gl > 0.0:
            L_pow = torch.where(diff >= 0, torch.pow(gl, diff.clamp(min=0)), torch.zeros_like(diff))
        else:
            L_pow = torch.eye(num_steps, dtype=torch.float32)
        self.register_buffer("L_pow", L_pow)

    def encode_state(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (..., O) -> (..., D_s) with exact DC channel 0 = 1.0 and unit-RMS channels 1..D_s-1."""
        h = self.state_net(obs)
        rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ones = torch.ones(obs.shape[:-1] + (1,), dtype=h.dtype, device=h.device)
        return torch.cat((ones, h / rms), dim=-1)

    def encode_hs(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (..., O) -> [1_const, unit_rms(MLP_hs(obs))] in R^{D_a}."""
        h = self.hs_net(obs)
        rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ones = torch.ones(obs.shape[:-1] + (self.hs_const_dim,), dtype=h.dtype, device=h.device)
        return torch.cat((ones, h / rms), dim=-1)

    def encode_g(self, a_native: torch.Tensor, mu: torch.Tensor, sig: torch.Tensor) -> torch.Tensor:
        """Lightweight action encoder g(z_in, a_native) with bounded scale-invariant z_in."""
        z_in = 3.0 * torch.tanh(((a_native - mu) / (sig + 1e-4)) / 3.0)
        return self.g_net(torch.cat((z_in, a_native), dim=-1))

    def _build_state_diff_and_trace(
        self,
        obs_tn: torch.Tensor,
        tail_obs_n: torch.Tensor,
        trunc_obs: torch.Tensor,
        trunc_slots: torch.Tensor,
        terms_tn: torch.Tensor,
        truncs_tn: torch.Tensor,
        *,
        use_trace: bool,
    ):
        """Build state basis Phi_s_n (N, T, Ds), Bellman diff Phi_s_diff_n (N, T, Ds), and trace Z_s_n (N, T, Ds)."""
        T, N, _ = obs_tn.shape
        Ds = self.state_dim
        phi_tn = self.encode_state(obs_tn)  # (T, N, Ds)
        phi_tail = self.encode_state(tail_obs_n)  # (N, Ds)
        phi_next = torch.empty_like(phi_tn)
        if T > 1:
            phi_next[:-1] = phi_tn[1:]
        phi_next[-1] = phi_tail
        if trunc_slots.numel() > 0:
            phi_trunc = self.encode_state(trunc_obs)
            phi_next.view(T * N, Ds)[trunc_slots] = phi_trunc
        else:
            phi_trunc = torch.empty((0, Ds), dtype=phi_tn.dtype, device=phi_tn.device)

        not_term = (1.0 - terms_tn).unsqueeze(-1)
        phi_diff_tn = phi_tn - self.gamma * not_term * phi_next

        Phi_s_n = phi_tn.permute(1, 0, 2).contiguous()  # (N, T, Ds)
        Phi_s_diff_n = phi_diff_tn.permute(1, 0, 2).contiguous()  # (N, T, Ds)

        if use_trace and self.trace_k0 > 0.0:
            done_tn = ((terms_tn > 0.5) | (truncs_tn > 0.5)).to(torch.int32)
            seg_tn = torch.zeros_like(done_tn)
            if T > 1:
                seg_tn[1:] = torch.cumsum(done_tn[:-1], dim=0)
            seg_n = seg_tn.transpose(0, 1)  # (N, T)
            same_seg = (seg_n.unsqueeze(2) == seg_n.unsqueeze(1)).to(phi_tn.dtype)  # (N, T, T)
            L_mat = self.L_pow[:T, :T].unsqueeze(0) * same_seg
            # O(1) norm scaling (1 - gamma * trace_k0) matches prior TD(0) batches on both DC & non-DC channels!
            Z_s_n = (1.0 - self.gamma * self.trace_k0) * torch.bmm(L_mat, Phi_s_n)
        else:
            Z_s_n = Phi_s_n

        return Phi_s_n, Phi_s_diff_n, Z_s_n, phi_tail, phi_trunc, phi_next

    @torch.no_grad()
    def _encode_centered_psi_a(
        self,
        obs: torch.Tensor,
        a_native: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        mu: torch.Tensor,
        sig: torch.Tensor,
        *,
        rms_a: torch.Tensor | None = None,
    ):
        """Encode factorized policy-centered psi_a = h_s(s) * (g(a) - mean_J g(a_ref)) / rms_a."""
        hs = self.encode_hs(obs)  # (..., Da)
        g_real = self.encode_g(a_native, mu, sig)  # (..., Da)
        a_ref = Beta(alpha, beta, validate_args=False).sample((self.mc_center,)).clamp(1e-6, 1.0 - 1e-6)
        mu_j = mu.unsqueeze(0).expand_as(a_ref)
        sig_j = sig.unsqueeze(0).expand_as(a_ref)
        g_bar = self.encode_g(a_ref, mu_j, sig_j).mean(dim=0)  # (..., Da)
        psi_raw = hs * (g_real - g_bar)
        if rms_a is None:
            rms_a = torch.sqrt(psi_raw.pow(2).mean() + 1e-6).clamp(min=1e-3)
        psi_a = psi_raw / rms_a
        return psi_a, hs, rms_a

    @torch.no_grad()
    def solve_loo_lstdq(
        self,
        agent: ActorOnlyAgent,
        obs_tn: torch.Tensor,
        native_tn: torch.Tensor,
        alpha_cur_tn: torch.Tensor,
        beta_cur_tn: torch.Tensor,
        mu_cur_tn: torch.Tensor,
        sig_cur_tn: torch.Tensor,
        tail_obs_n: torch.Tensor,
        trunc_obs: torch.Tensor,
        trunc_slots: torch.Tensor,
        rewards_tn: torch.Tensor,
        terms_tn: torch.Tensor,
        truncs_tn: torch.Tensor,
        ring_buf: deque,
        decay: float,
        cur_rew_inv_std: float,
        *,
        epistemic_coef: float = 0.0,
        epistemic_lambda: float = 0.1,
    ):
        """Exact 16-env float64-LOO Dueling Expected-SARSA LSTDQ solve over current + M prior batches."""
        T, N, _ = obs_tn.shape
        Ds, Da, D = self.state_dim, self.act_feat_dim, self.total_dim
        device = obs_tn.device
        scale_loo = 1.0 / float(T * (N - 1))
        scale_all = 1.0 / float(T * N)

        # 1. Current batch state & policy-centered action features (determines global scalar rms_a)
        Phi_s_n, Phi_s_diff_n, Z_s_n, phi_tail, phi_trunc, phi_next_tn = self._build_state_diff_and_trace(
            obs_tn, tail_obs_n, trunc_obs, trunc_slots, terms_tn, truncs_tn, use_trace=True
        )
        psi_a_cur_tn, hs_cur_tn, rms_a = self._encode_centered_psi_a(
            obs_tn, native_tn, alpha_cur_tn, beta_cur_tn, mu_cur_tn, sig_cur_tn, rms_a=None
        )
        Psi_a_n = psi_a_cur_tn.permute(1, 0, 2).contiguous()  # (N, T, Da)

        Z_cur_n = torch.cat((Z_s_n, Psi_a_n), dim=-1)  # (N, T, D)
        Phi_diff_cur_n = torch.cat((Phi_s_diff_n, Psi_a_n), dim=-1)  # (N, T, D)
        r_n = rewards_tn.transpose(0, 1)  # (N, T)

        # 2. Prior batches (strictly pure TD(0) Z_p = [Phi_s_p, Psi_a_p] centered under CURRENT pi_b!)
        A_prior = torch.zeros((D, D), dtype=torch.float32, device=device)
        d_prior = torch.zeros((D,), dtype=torch.float32, device=device)
        G_s_prior = torch.zeros((Ds, Ds), dtype=torch.float32, device=device)
        w_prior = 0.0
        prior_rep_cache = []
        n_hist = len(ring_buf)
        for idx, rec in enumerate(ring_buf):
            wt = float(decay ** (n_hist - idx))
            Phi_s_p, Phi_s_diff_p, _, _, _, phi_next_p_tn = self._build_state_diff_and_trace(
                rec["obs"], rec["tail_obs"], rec["trunc_obs"], rec["trunc_slots"],
                rec["terms"], rec["truncs"], use_trace=False,
            )
            Tp, Np, _ = rec["obs"].shape
            Lp = float(Tp * Np)
            scale_p = 1.0 / Lp

            # ONE batched actor forward to center prior batch actions under CURRENT pi_b!
            obs_p_f = rec["obs"].flatten(0, 1)
            alpha_p, beta_p = agent.get_policy(obs_p_f)
            mu_p, _, sig_p = beta_moments(alpha_p, beta_p)
            alpha_p_tn = alpha_p.view(Tp, Np, self.act_dim)
            beta_p_tn = beta_p.view(Tp, Np, self.act_dim)
            mu_p_tn = mu_p.view(Tp, Np, self.act_dim)
            sig_p_tn = sig_p.view(Tp, Np, self.act_dim)

            psi_a_p_tn, _, _ = self._encode_centered_psi_a(
                rec["obs"], rec["native_actions"], alpha_p_tn, beta_p_tn, mu_p_tn, sig_p_tn, rms_a=rms_a
            )
            Psi_a_p = psi_a_p_tn.permute(1, 0, 2).contiguous()
            Z_p = torch.cat((Phi_s_p, Psi_a_p), dim=-1)
            Phi_diff_p = torch.cat((Phi_s_diff_p, Psi_a_p), dim=-1)

            r_ratio = float(cur_rew_inv_std / max(rec["rew_inv_std"], 1e-8))
            r_p_tn = rec["rewards"] * r_ratio
            r_p = r_p_tn.transpose(0, 1)  # (Np, Tp)

            A_k = torch.einsum("ntd,nte->de", Z_p, Phi_diff_p) * scale_p
            d_k = torch.einsum("ntd,nt->d", Z_p, r_p) * scale_p
            G_s_k = torch.einsum("ntd,nte->de", Phi_s_p, Phi_s_p) * scale_p
            A_prior = A_prior + wt * A_k
            d_prior = d_prior + wt * d_k
            G_s_prior = G_s_prior + wt * G_s_k
            w_prior += wt

            prior_rep_cache.append({
                "obs": obs_p_f,
                "native": rec["native_actions"].flatten(0, 1),
                "alpha": alpha_p,
                "beta": beta_p,
                "mu": mu_p,
                "sig": sig_p,
                "r": r_p_tn.reshape(-1),
                "not_term": (1.0 - rec["terms"]).reshape(-1),
                "phi_s": Phi_s_p.permute(1, 0, 2).reshape(-1, Ds),
                "phi_s_next": phi_next_p_tn.reshape(-1, Ds),
                "wt": wt,
            })

        # 3. Exact float64 LOO subtraction on current batch -> ONE (16, D, D) LU solve!
        A_env64 = torch.bmm(Z_cur_n.transpose(1, 2), Phi_diff_cur_n).double()
        d_env64 = torch.bmm(Z_cur_n.transpose(1, 2), r_n.unsqueeze(-1)).squeeze(-1).double()
        A_all64 = A_env64.sum(dim=0, keepdim=True)
        d_all64 = d_env64.sum(dim=0, keepdim=True)
        A_loo = ((A_all64 - A_env64) * scale_loo).float()
        d_loo = ((d_all64 - d_env64) * scale_loo).float()

        inv_w_tot = 1.0 / (1.0 + w_prior)
        A_sys = self.reg_mat.unsqueeze(0) + (A_prior.unsqueeze(0) + A_loo) * inv_w_tot
        d_sys = (d_prior.unsqueeze(0) + d_loo) * inv_w_tot
        w_loo = torch.linalg.solve(A_sys, d_sys.unsqueeze(-1)).squeeze(-1)  # (N, D)
        w_s_loo = w_loo[:, :Ds].contiguous()
        w_a_loo = w_loo[:, Ds:].contiguous()

        # Full-batch weights for prior-batch Option (ii) TD(0) targets
        A_full = self.reg_mat + (A_prior + (A_all64[0] * scale_all).float()) * inv_w_tot
        d_full = (d_prior + (d_all64[0] * scale_all).float()) * inv_w_tot
        w_full = torch.linalg.solve(A_full, d_full.unsqueeze(-1)).squeeze(-1)
        w_s_full = w_full[:Ds].contiguous()

        # Conditioning diagnostics (monitors off-policy Baird non-contraction & feature collapse)
        min_sv_A = torch.linalg.svdvals(A_sys[0]).min()
        min_sym_eig_A = torch.linalg.eigvalsh(0.5 * (A_sys[0] + A_sys[0].T)).min()
        G_aa = (Psi_a_n.reshape(-1, Da).T @ Psi_a_n.reshape(-1, Da)) * scale_all
        eig_a = torch.linalg.eigvalsh(G_aa).clamp(min=1e-12)
        p_a = eig_a / eig_a.sum()
        eff_rank_a = torch.exp(-(p_a * torch.log(p_a)).sum())

        # Exact LOO V_Q(s) = w_s_loo^T phi_s(s) and LOO A_Q(s, a) = w_a_loo^T psi_a(s, a)
        values_tn = torch.einsum("nd,ntd->tn", w_s_loo, Phi_s_n).contiguous()
        tail_val_n = (w_s_loo * phi_tail).sum(dim=-1).contiguous()
        trunc_vals_tn = torch.zeros((T, N), dtype=torch.float32, device=device)
        if trunc_slots.numel() > 0:
            env_idx = trunc_slots % N
            trunc_vals_tn.view(T * N)[trunc_slots] = (w_s_loo[env_idx] * phi_trunc).sum(dim=-1)
        a_q_loo_tn = torch.einsum("nd,ntd->tn", w_a_loo, Psi_a_n).contiguous()

        # Exact LOO 1-step TD(0) targets & residuals for diagnostics + Option (ii) rep learning
        v_next_tn = torch.einsum("nd,tnd->tn", w_s_loo, phi_next_tn)
        y_td0_cur_tn = rewards_tn + self.gamma * (1.0 - terms_tn) * v_next_tn
        delta_td0_cur_tn = y_td0_cur_tn - values_tn
        r2_td0_act = explained_variance(a_q_loo_tn.reshape(-1), delta_td0_cur_tn.reshape(-1))

        # Populate prior-batch Option (ii) TD(0) targets under current w_s_full
        for pr in prior_rep_cache:
            v_p = pr["phi_s"] @ w_s_full
            v_pn = pr["phi_s_next"] @ w_s_full
            y_p = pr["r"] + self.gamma * pr["not_term"] * v_pn
            pr["y_td0"] = y_p
            pr["delta_td0"] = y_p - v_p
            del pr["phi_s"], pr["phi_s_next"], pr["r"], pr["not_term"]

        # 4. Fork 2C: Causal next-state elliptical novelty u_b(s_{t+1}) + free V_int from state block
        r_int_tn = None
        v_int_pack = None
        u_mean = torch.zeros((), device=device)
        u_std = torch.zeros((), device=device)
        if epistemic_coef > 0.0 and w_prior > 0.0:
            G_p_norm = G_s_prior / w_prior
            P_chol = torch.linalg.cholesky(epistemic_lambda * self.eye_s + G_p_norm)
            phi_next_flat = phi_next_tn.reshape(T * N, Ds)
            Y = torch.linalg.solve_triangular(P_chol, phi_next_flat.T, upper=False)
            u_tn = Y.pow(2).sum(dim=0).view(T, N)
            s_u = torch.sqrt(u_tn.clamp(min=1e-12))
            u_mean = s_u.mean()
            u_std = s_u.std(unbiased=False)
            r_scale = rewards_tn.std(unbiased=False)
            r_int_tn = (epistemic_coef * r_scale * (s_u - u_mean) / (u_std + 1e-6)).contiguous()

            A_ss_loo = A_loo[:, :Ds, :Ds]
            d_int_env64 = torch.bmm(Z_s_n.transpose(1, 2), r_int_tn.transpose(0, 1).unsqueeze(-1)).squeeze(-1).double()
            d_int_loo = ((d_int_env64.sum(dim=0, keepdim=True) - d_int_env64) * scale_loo).float()
            w_int_loo = torch.linalg.solve(self.reg_s_mat.unsqueeze(0) + A_ss_loo, d_int_loo.unsqueeze(-1)).squeeze(-1)
            v_int_tn = torch.einsum("nd,ntd->tn", w_int_loo, Phi_s_n).contiguous()
            v_int_tail = (w_int_loo * phi_tail).sum(dim=-1).contiguous()
            v_int_trunc = torch.zeros((T, N), dtype=torch.float32, device=device)
            if trunc_slots.numel() > 0:
                env_idx = trunc_slots % N
                v_int_trunc.view(T * N)[trunc_slots] = (w_int_loo[env_idx] * phi_trunc).sum(dim=-1)
            v_int_pack = (v_int_tn, v_int_trunc, v_int_tail)

        q_pack = {
            "w_s_loo": w_s_loo,
            "w_a_loo": w_a_loo,
            "hs_cur_tn": hs_cur_tn,
            "rms_a": rms_a,
            "a_q_loo_tn": a_q_loo_tn,
            "y_td0_cur_tn": y_td0_cur_tn,
            "delta_td0_cur_tn": delta_td0_cur_tn,
            "prior_rep_cache": prior_rep_cache,
            "r2_td0_act": r2_td0_act,
            "min_sv_A": min_sv_A,
            "min_sym_eig_A": min_sym_eig_A,
            "eff_rank_a": eff_rank_a,
            "w_s_norm": torch.linalg.vector_norm(w_s_loo, dim=-1).mean(),
            "w_a_norm": torch.linalg.vector_norm(w_a_loo, dim=-1).mean(),
        }
        return (values_tn, trunc_vals_tn, tail_val_n), (r_int_tn, v_int_pack, u_mean, u_std), q_pack

    @torch.no_grad()
    def sample_all_actions_advantages(
        self,
        alpha_cur_tn: torch.Tensor,
        beta_cur_tn: torch.Tensor,
        mu_cur_tn: torch.Tensor,
        sig_cur_tn: torch.Tensor,
        w_a_loo: torch.Tensor,
        hs_cur_tn: torch.Tensor,
        rms_a: torch.Tensor,
        k_actions: int,
    ):
        """Sample K fresh on-policy actions a_k ~ pi_b(.|s_t) & compute exact RLOO-centered A_k under LOO w_a_loo!"""
        # Output shapes: a_k_flat (K, B, A), adv_k_flat (K, B)
        T, N, act_dim = mu_cur_tn.shape
        K = int(k_actions)
        a_k_tn = Beta(alpha_cur_tn, beta_cur_tn, validate_args=False).sample((K,)).clamp(1e-6, 1.0 - 1e-6)  # (K, T, N, A)
        mu_k = mu_cur_tn.unsqueeze(0).expand_as(a_k_tn)
        sig_k = sig_cur_tn.unsqueeze(0).expand_as(a_k_tn)
        g_k = self.encode_g(a_k_tn, mu_k, sig_k)  # (K, T, N, Da)
        # Subtract exact sample mean across K draws (RLOO Bessel factor K/(K-1) gives exact 1.0x unbiased gradient!)
        g_k_c = g_k - g_k.mean(dim=0, keepdim=True)
        # Note: (w_a_loo[e] * (hs_cur_tn[t, e] / rms_a)) dotted with g_k_c[k, t, e]
        coeff_tn = (hs_cur_tn / rms_a) * w_a_loo.unsqueeze(0)  # (T, N, Da)
        a_k_raw = torch.einsum("ktnd,tnd->ktn", g_k_c, coeff_tn)  # (K, T, N)
        bessel = float(K) / float(max(K - 1, 1))
        adv_k_flat = (bessel * a_k_raw).reshape(K, T * N).contiguous()
        a_k_flat = a_k_tn.reshape(K, T * N, act_dim).contiguous()
        return a_k_flat, adv_k_flat

    def rep_loss_step(
        self,
        obs_mb: torch.Tensor,
        act_mb: torch.Tensor,
        mu_mb: torch.Tensor,
        sig_mb: torch.Tensor,
        a_ref_mb: torch.Tensor,
        y_norm_mb: torch.Tensor,
        d_norm_mb: torch.Tensor,
    ) -> torch.Tensor:
        """Compiled decoupled standardized Option (ii) basis loss L_s(y_norm) + L_a(d_norm) — both O(1) from step 0!"""
        phi_s = self.encode_state(obs_mb)  # (B, Ds)
        pred_s = self.u_s(phi_s).squeeze(-1)
        loss_s = (pred_s - y_norm_mb).pow(2).mean()

        hs = self.encode_hs(obs_mb)  # (B, Da)
        g_real = self.encode_g(act_mb, mu_mb, sig_mb)  # (B, Da)
        mu_j = mu_mb.unsqueeze(0).expand_as(a_ref_mb)
        sig_j = sig_mb.unsqueeze(0).expand_as(a_ref_mb)
        g_bar = self.encode_g(a_ref_mb, mu_j, sig_j).mean(dim=0)
        psi_raw = hs * (g_real - g_bar)
        # Keep rms_mb differentiable so g_net/hs_net are scale-invariant (zero spurious radial grad!)
        rms_mb = torch.sqrt(psi_raw.pow(2).mean() + 1e-6).clamp(min=1e-3)
        pred_a = self.u_a(psi_raw / rms_mb).squeeze(-1)
        loss_a = (pred_a - d_norm_mb).pow(2).mean()
        return loss_s + loss_a


def ppo_all_actions_actor_loss(
    agent: ActorOnlyAgent,
    observations: torch.Tensor,
    native_actions: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages_real: torch.Tensor,
    a_k_actions: torch.Tensor,
    old_logprobs_k: torch.Tensor,
    advantages_k: torch.Tensor,
    eta_k: torch.Tensor,
    args: Args,
):
    """Beta-native All-Actions PPO / Exact Unbiased All-Actions CV-PPO (ZERO kl_wall, ZERO dQ/da!).

    actor(obs) runs ONCE per state; Beta.log_prob + PPO clip run cleanly over both realized a_t and K draws a_k.
    """
    alpha, beta = agent.get_policy(observations)
    dist = Beta(alpha, beta, validate_args=False)
    entropy = (dist.entropy() + agent.log_action_scale).sum(-1)

    # 1. Realized action PPO term (pure_all_actions: A_GAE_int; unbiased_cv: A_GAE_ext - eta*A_Q_loo + A_GAE_int)
    newlp_real = (dist.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    logratio_real = newlp_real - old_logprobs
    ratio_real = logratio_real.exp()
    pg_real_1 = -advantages_real * ratio_real
    pg_real_2 = -advantages_real * torch.clamp(ratio_real, 1.0 - args.clip_coef, 1.0 + args.clip_coef_upper)
    pg_real = torch.max(pg_real_1, pg_real_2).mean()

    # 2. All-Actions K-draw PPO term (a_k_actions: (K, B, A), advantages_k: (K, B))
    # Broadcast Beta(alpha, beta) over leading K dim: (1, B, A) vs (K, B, A)
    dist_k = Beta(alpha.unsqueeze(0), beta.unsqueeze(0), validate_args=False)
    newlp_k = (dist_k.log_prob(a_k_actions) - agent.log_action_scale).sum(-1)  # (K, B)
    logratio_k = newlp_k - old_logprobs_k
    ratio_k = logratio_k.exp()
    pg_k_1 = -advantages_k * ratio_k
    pg_k_2 = -advantages_k * torch.clamp(ratio_k, 1.0 - args.clip_coef, 1.0 + args.clip_coef_upper)
    pg_k = torch.max(pg_k_1, pg_k_2).mean()

    with torch.no_grad():
        old_approx_kl = (-logratio_real).mean()
        approx_kl = ((ratio_real - 1.0) - logratio_real).mean()
        clipfrac_real = ((ratio_real < 1.0 - args.clip_coef) | (ratio_real > 1.0 + args.clip_coef_upper)).float().mean()
        clipfrac_k = ((ratio_k < 1.0 - args.clip_coef) | (ratio_k > 1.0 + args.clip_coef_upper)).float().mean()

    pg_loss = pg_real + eta_k * pg_k
    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss
    metrics = torch.stack((pg_loss, pg_real, pg_k, entropy_loss, old_approx_kl, approx_kl, clipfrac_real, clipfrac_k)).detach()
    return loss, metrics


def make_training_env(args: Args):
    if args.env_backend not in ("auto", "native"):
        raise ValueError(f"msgrpo_kda_lstdq_v1 requires env_backend in ('auto', 'native'), got {args.env_backend}")
    if args.env_id not in NATIVE_TASKS:
        raise ValueError(f"msgrpo_kda_lstdq_v1 targets native MuJoCo tasks ({sorted(NATIVE_TASKS)})")
    return make_mujoco_vector_env(args.env_id, args.num_envs, num_threads=min(args.env_threads, args.num_envs))


def validate_args(args: Args) -> Args:
    args.batch_size = args.num_envs * args.num_steps
    if args.num_minibatches < 1 or args.batch_size % args.num_minibatches != 0:
        raise ValueError("num_minibatches must evenly divide batch_size")
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0 or not args.cuda:
        raise ValueError("invalid batch/cuda configuration")
    if args.num_envs < 2:
        raise ValueError("LOO LSTDQ requires num_envs >= 2")
    if args.norm_adv:
        raise ValueError("msgrpo_kda_lstdq_v1 requires --no-norm-adv")
    if args.actor_mode not in ("pure_all_actions", "unbiased_cv"):
        raise ValueError(f"actor_mode must be 'pure_all_actions' or 'unbiased_cv', got {args.actor_mode}")
    if args.k_actions < 2 or args.q_mc_center < 2 or args.rep_mc_center < 2 or args.rep_steps < 1:
        raise ValueError("invalid k_actions / q_mc_center / rep_mc_center / rep_steps")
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
        lstdq = DeepKernelLSTDQ(
            obs_dim=agent.obs_dim,
            act_dim=agent.action_dim,
            num_steps=args.num_steps,
            gamma=args.gamma,
            trace_k0=args.trace_k0,
            state_dim=args.state_dim,
            act_feat_dim=args.act_feat_dim,
            state_hidden=args.state_hidden,
            act_hidden=args.act_hidden,
            lam_s=args.lam_s,
            lam_a=args.lam_a,
            mc_center=args.q_mc_center,
        ).to(device)

        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()

        actor_params = tuple(agent.parameters())
        phi_params = tuple(lstdq.parameters())
        actor_opt = optim.Adam(actor_params, lr=args.learning_rate, eps=1e-5, fused=True)
        phi_opt = optim.AdamW(phi_params, lr=args.phi_lr, weight_decay=args.rep_weight_decay, eps=1e-5, fused=True)

        def rollout_stats(observations, native):
            alpha, beta = agent.get_policy(observations)
            mu, _, sigma = beta_moments(alpha, beta)
            return agent.action_logprob(alpha, beta, native), alpha, beta, mu, sigma

        def actor_loss_model(obs, nat, old_lp, adv_r, ak, old_lpk, adv_k, eta_k):
            return ppo_all_actions_actor_loss(agent, obs, nat, old_lp, adv_r, ak, old_lpk, adv_k, eta_k, args)

        def rep_loss_model(obs_mb, act_mb, mu_mb, sig_mb, a_ref_mb, y_norm_mb, d_norm_mb):
            return lstdq.rep_loss_step(obs_mb, act_mb, mu_mb, sig_mb, a_ref_mb, y_norm_mb, d_norm_mb)

        if args.compile:
            rollout_stats = graph_compile(rollout_stats)
            actor_loss_model = torch.compile(actor_loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
            rep_loss_model = torch.compile(rep_loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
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
        rep_rng = torch.Generator(device=device).manual_seed(args.seed + 2027)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 8), device=device)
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
                phi_opt.param_groups[0]["lr"] = max(0.1, frac) * args.phi_lr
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

            # 1. Strictly CAUSAL Closed-Form Batch-History Expected-SARSA LSTDQ Solve (~0.6-2 ms!)
            with timer.span("lstdq"), torch.no_grad():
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

                v_pack, ucb_out, q_pack = lstdq.solve_loo_lstdq(
                    agent, obs_tn, native_tn, alpha_cur_tn, beta_cur_tn, mu_cur_tn, sig_cur_tn,
                    tail_obs, trunc_obs, trunc_slots, batch.rewards, batch.terminations, batch.truncations,
                    ring_buf, args.kda_decay, cur_rew_inv_std,
                    epistemic_coef=args.epistemic_coef, epistemic_lambda=args.epistemic_lambda,
                )
                values, trunc_vals, tail_val = v_pack
                r_int_tn, v_int_pack, u_mean, u_std = ucb_out

                # Compute GAE on V_Q for diagnostic ev_gae_ret (and exact unbiased CV-PPO if actor_mode=='unbiased_cv')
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

                # Sample K fresh on-policy actions a_k ~ pi_b(.|s_t) & compute exact RLOO-centered A_k
                b_a_k, b_adv_k = lstdq.sample_all_actions_advantages(
                    alpha_cur_tn, beta_cur_tn, mu_cur_tn, sig_cur_tn,
                    q_pack["w_a_loo"], q_pack["hs_cur_tn"], q_pack["rms_a"], args.k_actions,
                )
                dist_old_k = Beta(b_alpha_old.unsqueeze(0), b_beta_old.unsqueeze(0), validate_args=False)
                b_old_lp_k = (dist_old_k.log_prob(b_a_k) - agent.log_action_scale).sum(-1).contiguous()

                # Diagnostics: V_Q EV vs GAE returns + A_Q correlation vs A_GAE + optimal CV eta
                ev_gae_ret = explained_variance(values.flatten(), gae_returns_ext.flatten())
                aq_f = q_pack["a_q_loo_tn"].reshape(-1)
                gae_f = advantages_ext.reshape(-1)
                ac = aq_f - aq_f.mean()
                gc = gae_f - gae_f.mean()
                cov_aq_gae = (ac * gc).mean()
                var_aq = ac.pow(2).mean()
                corr_aq_gae = cov_aq_gae / (torch.sqrt(var_aq * gc.pow(2).mean()) + 1e-8)
                # Exact variance-minimizing CV coeff for K-draw control variate: (K / (K + 1)) * Cov / Var
                k_cv_scale = float(args.k_actions) / float(args.k_actions + 1)
                eta_opt = torch.nan_to_num(k_cv_scale * cov_aq_gae / (var_aq + 1e-6), nan=0.0).clamp(0.0, 1.0)
                ext_adv_std = advantages_ext.std(unbiased=False)
                aq_std = aq_f.std(unbiased=False)

                if args.actor_mode == "pure_all_actions":
                    b_adv_real = advantages_int.flatten().clone()
                    eta_k_t = torch.ones((), dtype=torch.float32, device=device)
                else:
                    b_adv_real = (advantages_ext - eta_opt * q_pack["a_q_loo_tn"] + advantages_int).flatten().clone()
                    eta_k_t = eta_opt.detach()

            # 2. Actor update (Beta-native All-Actions PPO — ZERO kl_wall, ZERO dQ/da!)
            updates = 0
            with timer.span("update"):
                for _ in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = actor_loss_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices], b_adv_real[indices],
                            b_a_k[:, indices], b_old_lp_k[:, indices], b_adv_k[:, indices], eta_k_t,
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

            # 3. Strictly CAUSAL Option (ii) fast compiled minibatch basis update (32 steps, ~3 ms, ZERO Cholesky bwd!)
            with timer.span("phi_update"):
                y_cur_f = q_pack["y_td0_cur_tn"].reshape(-1)
                d_cur_f = q_pack["delta_td0_cur_tn"].reshape(-1)
                # Standardize y (zero mean, unit std) and scale delta (unit std) so L_s and L_a are both O(1) from step 0!
                y_mean = y_cur_f.mean().detach()
                inv_y_std = torch.rsqrt(y_cur_f.var(unbiased=False) + 1e-6).detach()
                inv_d_std = torch.rsqrt(d_cur_f.var(unbiased=False) + 1e-6).detach()
                y_cur_norm = (y_cur_f - y_mean) * inv_y_std
                d_cur_norm = d_cur_f * inv_d_std

                prior_rc = q_pack["prior_rep_cache"]
                L_cur = b_obs.shape[0]
                mb = args.rep_mb_size
                if len(prior_rc) > 0:
                    assert all(p["obs"].shape[0] == L_cur for p in prior_rc)
                    obs_p_all = torch.cat([p["obs"] for p in prior_rc], dim=0)
                    nat_p_all = torch.cat([p["native"] for p in prior_rc], dim=0)
                    alp_p_all = torch.cat([p["alpha"] for p in prior_rc], dim=0)
                    bet_p_all = torch.cat([p["beta"] for p in prior_rc], dim=0)
                    mu_p_all = torch.cat([p["mu"] for p in prior_rc], dim=0)
                    sig_p_all = torch.cat([p["sig"] for p in prior_rc], dim=0)
                    y_p_norm = (torch.cat([p["y_td0"] for p in prior_rc], dim=0) - y_mean) * inv_y_std
                    d_p_norm = torch.cat([p["delta_td0"] for p in prior_rc], dim=0) * inv_d_std
                    wt_p = torch.tensor([p["wt"] for p in prior_rc], dtype=torch.float32, device=device)
                    wt_p = wt_p / wt_p.sum()
                    n_cur = mb // 2
                    n_pri = mb - n_cur
                    idx_cur_all = torch.randint(0, L_cur, (args.rep_steps, n_cur), generator=rep_rng, device=device)
                    b_sel = torch.multinomial(
                        wt_p, args.rep_steps * n_pri, replacement=True, generator=rep_rng
                    ).view(args.rep_steps, n_pri)
                    off_p = torch.randint(0, L_cur, (args.rep_steps, n_pri), generator=rep_rng, device=device)
                    idx_pri_all = b_sel * L_cur + off_p
                else:
                    idx_cur_all = torch.randint(0, L_cur, (args.rep_steps, mb), generator=rep_rng, device=device)
                    idx_pri_all = None

                phi_loss_acc = torch.zeros((), device=device)
                phi_grad_last = torch.zeros((), device=device)
                for r_step in range(args.rep_steps):
                    ic = idx_cur_all[r_step]
                    if idx_pri_all is not None:
                        ip = idx_pri_all[r_step]
                        obs_mb = torch.cat((b_obs[ic], obs_p_all[ip]), dim=0)
                        act_mb = torch.cat((b_native[ic], nat_p_all[ip]), dim=0)
                        alp_mb = torch.cat((b_alpha_old[ic], alp_p_all[ip]), dim=0)
                        bet_mb = torch.cat((b_beta_old[ic], bet_p_all[ip]), dim=0)
                        mu_mb = torch.cat((b_mu_old[ic], mu_p_all[ip]), dim=0)
                        sig_mb = torch.cat((b_sig_old[ic], sig_p_all[ip]), dim=0)
                        y_mb = torch.cat((y_cur_norm[ic], y_p_norm[ip]), dim=0)
                        d_mb = torch.cat((d_cur_norm[ic], d_p_norm[ip]), dim=0)
                    else:
                        obs_mb, act_mb = b_obs[ic], b_native[ic]
                        alp_mb, bet_mb = b_alpha_old[ic], b_beta_old[ic]
                        mu_mb, sig_mb = b_mu_old[ic], b_sig_old[ic]
                        y_mb, d_mb = y_cur_norm[ic], d_cur_norm[ic]

                    with torch.no_grad():
                        a_ref_mb = Beta(alp_mb, bet_mb, validate_args=False).sample((args.rep_mc_center,)).clamp(1e-6, 1.0 - 1e-6)
                    if args.compile:
                        torch.compiler.cudagraph_mark_step_begin()
                    phi_loss = rep_loss_model(obs_mb, act_mb, mu_mb, sig_mb, a_ref_mb, y_mb, d_mb)
                    phi_opt.zero_grad(set_to_none=True)
                    phi_loss.backward()
                    phi_grad_last = nn.utils.clip_grad_norm_(phi_params, args.max_grad_norm, foreach=True)
                    phi_opt.step()
                    phi_loss_acc = phi_loss_acc + phi_loss.detach()
                phi_opt.zero_grad(set_to_none=True)
                phi_loss_mean = phi_loss_acc / float(args.rep_steps)

            ring_buf.append({
                "obs": obs_tn,
                "tail_obs": tail_obs,
                "trunc_obs": trunc_obs,
                "trunc_slots": trunc_slots,
                "rewards": batch.rewards.clone(),
                "terms": batch.terminations.clone(),
                "truncs": batch.truncations.clone(),
                "native_actions": native_tn,
                "rew_inv_std": cur_rew_inv_std,
            })
            if len(ring_buf) > args.kda_span:
                ring_buf.popleft()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/pg_real": last[1],
                "losses/pg_k": last[2],
                "losses/entropy": last[3],
                "losses/old_approx_kl": last[4],
                "losses/approx_kl": last[5],
                "losses/clipfrac": update_metrics[:updates, 6].mean(),
                "losses/clipfrac_k": update_metrics[:updates, 7].mean(),
                "losses/explained_variance": ev_gae_ret,
                "grad/actor_preclip_norm": grad_norms[:updates].mean(),
                "grad/phi_preclip_norm": phi_grad_last,
                "q/ev_gae_ret": ev_gae_ret,
                "q/r2_td0_act": q_pack["r2_td0_act"],
                "q/corr_aq_gae": corr_aq_gae,
                "q/eta_opt": eta_opt,
                "q/eta_k": eta_k_t,
                "q/aq_std": aq_std,
                "q/ext_adv_std": ext_adv_std,
                "q/int_adv_std": int_adv_std,
                "q/min_sv_A": q_pack["min_sv_A"],
                "q/min_sym_eig_A": q_pack["min_sym_eig_A"],
                "q/eff_rank_a": q_pack["eff_rank_a"],
                "q/w_s_norm": q_pack["w_s_norm"],
                "q/w_a_norm": q_pack["w_a_norm"],
                "q/rms_a": q_pack["rms_a"],
                "q/phi_loss": phi_loss_mean,
                "kda/u_mean": u_mean,
                "kda/u_std": u_std,
            })
            if any(not np.isfinite(val) for name, val in logged.items()
                   if not (name in ("losses/explained_variance", "q/ev_gae_ret", "q/r2_td0_act", "q/corr_aq_gae"))):
                raise FloatingPointError("nonfinite kda_lstdq learner metrics")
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
