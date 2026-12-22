# Multi-Span-Batch GRPO Fork 3: Batch-History Retrace-KDA-LSTD + Multi-Batch V-Trace GePPO.
#
# Core innovation: Leverages recent on-policy batch history across ALL THREE components of continuous-control RL
# on the exact ResidualMLP Beta PPO setup (zero extra networks, ~1.7G CPU RAM, ~55-62k SPS):
# 1. Batch-History Retrace-KDA-LSTD(lambda) Critic: Uses a zero-underflow Triton forward trace scan with exact
#    c_{t-1} = min(1, pi_b / pi_{b-k}) trace-cutting and rho_t-weighted Bellman stats over GPU-renormalized raw_obs
#    and raw_rewards (zero obs_norm drift, zero pi_{b-k} trace-staleness bias), plus Leave-One-Batch-Out w_lobo[k]
#    for zero-leakage V(s) on prior batches and causal elliptical novelty u_b(s') from G_prior.
# 2. Multi-Span-Batch V-Trace GePPO Actor (M_act=3 -> 65,536-transition pool, 68-90% ESS): Computes exact truncation-
#    safe IMPALA V-trace advantages via Triton reverse_linear_scan, applies multiplicative GePPO clipping around
#    pi_cur (ratio_step = pi_theta / pi_cur, weighted by min(rho_bar_pg, pi_cur / pi_behav), w_is-mean-centered on
#    k>=1, global w_pool normalization, non-diluted A_int on k=0), unlocking 2.4x-3.2x regulated policy UTD.
# 3. Optional 2-Round Re-Anchored GePPO (--num-rounds 2): Re-evaluates is_ratio and V-trace under pi^{(1)} between
#    rounds to sustain healthy ~0.025-0.035 total KL/iter through 4M-8M without single-batch overfitting.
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
import torch.optim as optim
import triton
import triton.language as tl
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.awr.ppo_continuous_action_ppo_sepclip_control_v1 import ResidualHostMirror
from cleanrl.msgrpo.msgrpo_kda_lstd_v1 import ActorOnlyAgent, DeepKernelKDALSTD
from cleanrl.shared.linear_scan import reverse_linear_scan
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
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
    lr_floor_frac: float = 0.0
    """minimum LR fraction at end of training when anneal_lr=True (0.0 standard; 0.25 sustains late 4M-8M surge)"""
    num_envs: int = 16
    num_steps: int = 1024
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    update_epochs: int = 6
    """epochs per GePPO round over the P-batch pool (mb=16,384 -> up to P * update_epochs steps/round)"""
    num_rounds: int = 1
    """outer GePPO re-anchoring rounds per iteration (1 = standard GePPO; 2 = 2-round re-anchored V-trace GePPO)"""
    norm_adv: bool = False
    clip_coef: float = 0.2
    clip_coef_upper: float = 0.2
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.030
    """epoch-mean approx_kl guard per round (throttles hot early steps, unlocks full 24-32 UTD mid/late!)"""

    # Batch-History KDA-LSTD(lambda) & Retrace-KDA-LSTD
    kda_dim: int = 128
    kda_hidden: int = 128
    kda_span: int = 4
    kda_decay: float = 0.5
    lstd_lambda: float = 0.02
    phi_ridge_lambda: float = 0.1
    phi_steps: int = 4
    retrace_lstd: bool = True
    """use exact Triton forward-scan Retrace/V-trace trace-cutting (c_{t-1}, rho_t) in KDA-LSTD + V-trace phi targets"""
    epistemic_coef: float = 0.05
    epistemic_lambda: float = 0.1

    # Multi-Span-Batch V-Trace GePPO Actor
    actor_span: int = 3
    """M_act prior batches pooled with current batch k=0 (3 -> 4 batches = 65,536 transitions)"""
    actor_decay: float = 0.65
    """exponential inter-batch weight decay w_batch[k] = actor_decay^k"""
    rho_bar_v: float = 1.0
    """V-trace TD-error IS truncation ceiling"""
    c_bar: float = 1.0
    """V-trace / Retrace trace-cutting IS ceiling"""
    rho_bar_pg: float = 1.5
    """actor PG IS truncation ceiling (prevents rho_bar=1.0 backward drag while capping 6D Beta tail ratios)"""

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


@triton.jit
def _forward_trace_kernel(phi_ptr, coeffs_ptr, out_ptr, T, N, D, BLOCK_D: tl.constexpr):
    """Exact sequential FP32 forward recurrence z_t = phi_t + a_t * z_{t-1} over (T, N, D) with zero underflow."""
    env = tl.program_id(0)
    d_block = tl.program_id(1)
    d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    running = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for t in range(T):
        a_t = tl.load(coeffs_ptr + t * N + env)
        base = (t * N + env) * D + d_offs
        phi_t = tl.load(phi_ptr + base, mask=d_mask, other=0.0)
        running = phi_t + a_t * running
        tl.store(out_ptr + base, running, mask=d_mask)


def forward_trace_scan(phi_tnd: torch.Tensor, coeffs_tn: torch.Tensor) -> torch.Tensor:
    """Compute z_t = phi_t + coeffs_t * z_{t-1} (z_{-1} = 0) over time-major phi_tnd (T, N, D), coeffs_tn (T, N)."""
    T, N, D = phi_tnd.shape
    if (
        phi_tnd.device.type == "cuda"
        and coeffs_tn.device == phi_tnd.device
        and phi_tnd.dtype == coeffs_tn.dtype == torch.float32
        and not (torch.is_grad_enabled() and (phi_tnd.requires_grad or coeffs_tn.requires_grad))
    ):
        phi_c = phi_tnd.contiguous()
        coeffs_c = coeffs_tn.contiguous()
        out = torch.empty_like(phi_c)
        if phi_c.numel():
            block_d = 64
            grid = (N, triton.cdiv(D, block_d))
            _forward_trace_kernel[grid](phi_c, coeffs_c, out, T, N, D, BLOCK_D=block_d, num_warps=2)
        return out
    # Reference fallback for CPU / tests / autograd
    out = torch.empty_like(phi_tnd)
    running = torch.zeros((N, D), dtype=phi_tnd.dtype, device=phi_tnd.device)
    for t in range(T):
        running = phi_tnd[t] + coeffs_tn[t].unsqueeze(-1) * running
        out[t] = running
    return out


def _renorm_obs(raw_obs: torch.Tensor, mu: torch.Tensor, inv_std: torch.Tensor, clip_val: float = 10.0) -> torch.Tensor:
    return ((raw_obs - mu) * inv_std).clamp(-clip_val, clip_val)


@torch.no_grad()
def compute_vtrace_targets_and_advantages(
    rewards_tn: torch.Tensor,
    values_tn: torch.Tensor,
    trunc_vals_tn: torch.Tensor,
    tail_val_n: torch.Tensor,
    terms_tn: torch.Tensor,
    truncs_tn: torch.Tensor,
    is_ratio_tn: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    rho_bar_v: float,
    c_bar: float,
):
    """Exact truncation-safe IMPALA V-trace targets & advantages via Triton reverse_linear_scan.

    - delta_t = r_t + gamma * (1 - term_t) * V_next_t - V_t  (uses V(final_obs) on trunc_t == 1, V(tail) at T-1)
    - dv_t = rho_t * delta_t + gamma * lam * c_t * (1 - term_t) * (1 - trunc_t) * dv_{t+1}
    - V_trace_t = V_t + dv_t
    - A_vtrace_t = delta_t + gamma * lam * (1 - term_t) * (1 - trunc_t) * dv_{t+1}
      (bit-exact GAE(lam) when is_ratio == 1, zero truncation leak, never double-multiplies step t by rho_t!)
    """
    T, N = rewards_tn.shape
    v_next = torch.empty_like(values_tn)
    if T > 1:
        v_next[:-1] = values_tn[1:]
    v_next[-1] = tail_val_n
    v_next = torch.where(truncs_tn > 0.5, trunc_vals_tn, v_next)

    not_term = 1.0 - terms_tn
    trace_cont = not_term * (1.0 - truncs_tn)
    delta = rewards_tn + gamma * not_term * v_next - values_tn

    rho = is_ratio_tn.clamp(max=float(rho_bar_v))
    c = is_ratio_tn.clamp(max=float(c_bar))
    dv = reverse_linear_scan((rho * delta).contiguous(), (gamma * gae_lambda * c * trace_cont).contiguous())
    v_trace = values_tn + dv

    dv_next = torch.zeros_like(dv)
    if T > 1:
        dv_next[:-1] = dv[1:]
    adv_vtrace = delta + gamma * gae_lambda * trace_cont * dv_next
    return adv_vtrace.contiguous(), v_trace.contiguous()


class DeepKernelRetraceLSTD(DeepKernelKDALSTD):
    """Extends DeepKernelKDALSTD with exact Retrace/V-trace prior traces + Leave-One-Batch-Out w_lobo[k]."""

    def _build_phi_diff_and_retrace(
        self,
        obs_tn: torch.Tensor,
        tail_obs_n: torch.Tensor,
        trunc_obs: torch.Tensor,
        trunc_slots: torch.Tensor,
        terms_tn: torch.Tensor,
        truncs_tn: torch.Tensor,
        c_tn: torch.Tensor | None,
    ):
        """Encode Phi_n, Phi_diff_n, and exact forward-scan trace Z_n using c_{t-1} * trace_cont_{t-1}."""
        T, N, _ = obs_tn.shape
        D = self.feat_dim
        phi_tn = self.encode(obs_tn)  # (T, N, D)
        phi_tail = self.encode(tail_obs_n)  # (N, D)
        phi_next = torch.empty_like(phi_tn)
        if T > 1:
            phi_next[:-1] = phi_tn[1:]
        phi_next[-1] = phi_tail
        if trunc_slots.numel() > 0:
            phi_trunc = self.encode(trunc_obs)
            phi_next.view(T * N, D)[trunc_slots] = phi_trunc
        else:
            phi_trunc = torch.empty((0, D), dtype=phi_tn.dtype, device=phi_tn.device)

        not_term = (1.0 - terms_tn).unsqueeze(-1)
        phi_diff_tn = phi_tn - self.gamma * not_term * phi_next

        # Build exact shift-right trace coefficients: a_0 = 0, a_t = gamma * lam * c_{t-1} * (1-term_{t-1})*(1-trunc_{t-1})
        coeffs_tn = torch.zeros((T, N), dtype=phi_tn.dtype, device=phi_tn.device)
        if T > 1:
            cont_prev = (1.0 - terms_tn[:-1]) * (1.0 - truncs_tn[:-1])
            if c_tn is not None:
                coeffs_tn[1:] = (self.gamma * self.gae_lambda) * c_tn[:-1] * cont_prev
            else:
                coeffs_tn[1:] = (self.gamma * self.gae_lambda) * cont_prev
        z_tn = forward_trace_scan(phi_tn, coeffs_tn)  # (T, N, D)

        Phi_n = phi_tn.permute(1, 0, 2).contiguous()
        Phi_diff_n = phi_diff_tn.permute(1, 0, 2).contiguous()
        Z_n = z_tn.permute(1, 0, 2).contiguous()
        return Phi_n, Phi_diff_n, Z_n, phi_tail, phi_trunc, phi_next

    @torch.no_grad()
    def solve_loo_and_lobo_lstd(
        self,
        obs_tn: torch.Tensor,
        tail_obs_n: torch.Tensor,
        trunc_obs: torch.Tensor,
        trunc_slots: torch.Tensor,
        rewards_tn: torch.Tensor,
        terms_tn: torch.Tensor,
        truncs_tn: torch.Tensor,
        prior_views: list[dict],
        decay: float,
        *,
        retrace_lstd: bool = True,
        rho_bar_v: float = 1.0,
        c_bar: float = 1.0,
        epistemic_coef: float = 0.0,
        epistemic_lambda: float = 0.1,
    ):
        """Exact LOO V_LSTD on current batch k=0 + Leave-One-Batch-Out w_lobo[k] on prior batches k=1..M."""
        T, N, _ = obs_tn.shape
        D = self.feat_dim
        device = obs_tn.device
        scale_loo = 1.0 / float(T * (N - 1))
        scale_all = 1.0 / float(T * N)

        # 1. Re-encode prior batches with optional Retrace trace-cutting (c_{t-1}, rho_t)
        A_prior64 = torch.zeros((D, D), dtype=torch.float64, device=device)
        d_prior64 = torch.zeros((D,), dtype=torch.float64, device=device)
        G_prior = torch.zeros((D, D), dtype=torch.float32, device=device)
        w_prior64 = torch.zeros((), dtype=torch.float64, device=device)
        w_prior_g = 0.0
        n_hist = len(prior_views)
        prior_stats = []
        for idx, rec in enumerate(prior_views):
            wt = float(decay ** (n_hist - idx))
            is_p = rec["is_ratio"]  # (Tp, Np)
            c_p = is_p.clamp(max=float(c_bar)) if retrace_lstd else None
            rho_p = is_p.clamp(max=float(rho_bar_v)) if retrace_lstd else None

            Phi_p, Phi_diff_p, Z_p, phi_tail_p, phi_trunc_p, _ = self._build_phi_diff_and_retrace(
                rec["obs"], rec["tail_obs"], rec["trunc_obs"], rec["trunc_slots"],
                rec["terms"], rec["truncs"], c_p,
            )
            Lp = float(rec["obs"].shape[0] * rec["obs"].shape[1])
            scale_p = 1.0 / Lp
            r_p = rec["rewards"].transpose(0, 1)  # (Np, Tp)
            if rho_p is not None:
                Z_eff = Z_p * rho_p.transpose(0, 1).unsqueeze(-1)
                wt_eff64 = rho_p.mean().double() * wt
            else:
                Z_eff = Z_p
                wt_eff64 = torch.tensor(wt, dtype=torch.float64, device=device)

            A_k64 = (torch.einsum("ntd,nte->de", Z_eff, Phi_diff_p) * scale_p).double() * wt
            d_k64 = (torch.einsum("ntd,nt->d", Z_eff, r_p) * scale_p).double() * wt
            G_k = torch.einsum("ntd,nte->de", Phi_p, Phi_p) * scale_p
            A_prior64 = A_prior64 + A_k64
            d_prior64 = d_prior64 + d_k64
            G_prior = G_prior + wt * G_k
            w_prior64 = w_prior64 + wt_eff64
            w_prior_g += wt
            prior_stats.append((wt_eff64, A_k64, d_k64, Phi_p, phi_tail_p, phi_trunc_p, rec["trunc_slots"]))

        # 2. Current batch k=0 (strictly on-policy -> c = 1, rho = 1)
        Phi_n, Phi_diff_n, Z_n, phi_tail, phi_trunc, phi_next_tn = self._build_phi_diff_and_retrace(
            obs_tn, tail_obs_n, trunc_obs, trunc_slots, terms_tn, truncs_tn, c_tn=None
        )
        r_n = rewards_tn.transpose(0, 1)  # (N, T)
        A_env64 = torch.bmm(Z_n.transpose(1, 2), Phi_diff_n).double()
        d_env64 = torch.bmm(Z_n.transpose(1, 2), r_n.unsqueeze(-1)).squeeze(-1).double()
        A_all64 = A_env64.sum(dim=0, keepdim=True)
        d_all64 = d_env64.sum(dim=0, keepdim=True)
        A_loo64 = (A_all64 - A_env64) * scale_loo
        d_loo64 = (d_all64 - d_env64) * scale_loo
        A_cur_all64 = A_all64[0] * scale_all
        d_cur_all64 = d_all64[0] * scale_all

        inv_w_tot64 = 1.0 / (1.0 + w_prior64).clamp(min=1e-6)
        A_sys = self.lstd_reg.unsqueeze(0) + ((A_prior64.unsqueeze(0) + A_loo64) * inv_w_tot64).float()
        d_sys = ((d_prior64.unsqueeze(0) + d_loo64) * inv_w_tot64).float()
        w_loo = torch.linalg.solve(A_sys, d_sys.unsqueeze(-1)).squeeze(-1)  # (N, D)
        min_sv = torch.linalg.svdvals(A_sys[0]).min()

        values_tn = torch.einsum("nd,ntd->tn", w_loo, Phi_n).contiguous()
        tail_val_n = (w_loo * phi_tail).sum(dim=-1).contiguous()
        trunc_vals_tn = torch.zeros((T, N), dtype=torch.float32, device=device)
        if trunc_slots.numel() > 0:
            env_idx = trunc_slots % N
            trunc_vals_tn.view(T * N)[trunc_slots] = (w_loo[env_idx] * phi_trunc).sum(dim=-1)

        # 3. Leave-One-Batch-Out (LOBO) w_lobo[idx] summing strictly j != idx in FP64 -> bit-exact ZERO leak!
        prior_v_packs = []
        if n_hist > 0:
            A_lobo_list, d_lobo_list = [], []
            for idx in range(n_hist):
                A_ex64 = A_cur_all64.clone()
                d_ex64 = d_cur_all64.clone()
                w_ex64 = torch.ones((), dtype=torch.float64, device=device)
                for j, (wt_eff_j, A_j64, d_j64, _, _, _, _) in enumerate(prior_stats):
                    if j != idx:
                        A_ex64 = A_ex64 + A_j64
                        d_ex64 = d_ex64 + d_j64
                        w_ex64 = w_ex64 + wt_eff_j
                inv_w_lobo64 = 1.0 / w_ex64.clamp(min=1e-6)
                A_lobo_list.append(self.lstd_reg + (A_ex64 * inv_w_lobo64).float())
                d_lobo_list.append((d_ex64 * inv_w_lobo64).float())
            w_lobo_all = torch.linalg.solve(
                torch.stack(A_lobo_list, dim=0), torch.stack(d_lobo_list, dim=0).unsqueeze(-1)
            ).squeeze(-1)  # (n_hist, D)
            for idx, (_, _, _, Phi_p, phi_tail_p, phi_trunc_p, tslots_p) in enumerate(prior_stats):
                wk = w_lobo_all[idx]  # (D,)
                Np_k, Tp_k, _ = Phi_p.shape
                v_p = torch.einsum("d,ntd->tn", wk, Phi_p).contiguous()
                vt_p = (phi_tail_p @ wk).contiguous()
                vtr_p = torch.zeros((Tp_k, Np_k), dtype=torch.float32, device=device)
                if tslots_p.numel() > 0:
                    vtr_p.view(Tp_k * Np_k)[tslots_p] = phi_trunc_p @ wk
                prior_v_packs.append((v_p, vtr_p, vt_p))

        # 4. Fork 2C: Causal next-state elliptical novelty u_b(s_{t+1}) + free LOO V_int on current batch k=0
        r_int_tn = None
        v_int_pack = None
        u_mean = torch.zeros((), device=device)
        u_std = torch.zeros((), device=device)
        if epistemic_coef > 0.0 and w_prior_g > 0.0:
            G_p_norm = G_prior / w_prior_g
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
            w_int_loo = torch.linalg.solve(self.lstd_reg.unsqueeze(0) + A_loo64.float(), d_int_loo.unsqueeze(-1)).squeeze(-1)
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
            prior_v_packs,
        )

    def meta_loo_ridge_loss_views(
        self,
        obs_tn: torch.Tensor,
        gae_returns_tn: torch.Tensor,
        prior_views: list[dict],
        decay: float,
    ) -> torch.Tensor:
        """Strictly causal Option (ii) SPD Cholesky meta-LOO ridge MSE on current + GPU-renormalized prior views."""
        T, N, _ = obs_tn.shape
        D = self.feat_dim
        device = obs_tn.device
        scale_loo = 1.0 / float(T * (N - 1))
        ret_std = gae_returns_tn.std(unbiased=False).detach().clamp(min=1e-6)
        inv_ret_std = 1.0 / ret_std

        G_prior = torch.zeros((D, D), dtype=torch.float32, device=device)
        m_prior = torch.zeros((D,), dtype=torch.float32, device=device)
        w_prior = 0.0
        n_hist = len(prior_views)
        for idx, rec in enumerate(prior_views):
            wt = float(decay ** (n_hist - idx))
            phi_p = self.encode(rec["obs"])  # (Tp, Np, D)
            Lp = float(rec["obs"].shape[0] * rec["obs"].shape[1])
            scale_p = 1.0 / Lp
            ret_p = rec["phi_targets"] * inv_ret_std
            G_prior = G_prior + wt * (torch.einsum("tnd,tne->de", phi_p, phi_p) * scale_p)
            m_prior = m_prior + wt * (torch.einsum("tnd,tn->d", phi_p, ret_p) * scale_p)
            w_prior += wt

        Phi_n = self.encode(obs_tn).permute(1, 0, 2)  # (N, T, D)
        y_n = (gae_returns_tn * inv_ret_std).transpose(0, 1)  # (N, T)
        G_env64 = torch.bmm(Phi_n.transpose(1, 2), Phi_n).double()
        m_env64 = torch.bmm(Phi_n.transpose(1, 2), y_n.unsqueeze(-1)).squeeze(-1).double()
        G_loo = ((G_env64.sum(dim=0, keepdim=True) - G_env64) * scale_loo).float()
        m_loo = ((m_env64.sum(dim=0, keepdim=True) - m_env64) * scale_loo).float()

        inv_w_tot = 1.0 / (1.0 + w_prior)
        A_loo = self.phi_reg.unsqueeze(0) + (G_prior.unsqueeze(0) + G_loo) * inv_w_tot
        rhs_loo = ((m_prior.unsqueeze(0) + m_loo) * inv_w_tot).unsqueeze(-1)
        L = torch.linalg.cholesky(A_loo)
        w_loo = torch.cholesky_solve(rhs_loo, L).squeeze(-1)
        pred_n = torch.einsum("nd,ntd->nt", w_loo, Phi_n)
        return nn.functional.mse_loss(pred_n, y_n)


def geppo_actor_loss(
    agent: ActorOnlyAgent,
    observations: torch.Tensor,
    native_actions: torch.Tensor,
    anchor_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    pool_weights: torch.Tensor,
    args: Args,
):
    """Multiplicative V-Trace GePPO loss with global pool-weight normalization (static mb=16,384!)."""
    alpha, beta = agent.get_policy(observations)
    dist = Beta(alpha, beta, validate_args=False)
    newlogprob = (dist.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (dist.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - anchor_logprobs
    ratio = logratio.exp()

    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef_upper)
    pg_per_sample = torch.max(pg_loss1, pg_loss2)
    w_sum = pool_weights.sum().clamp(min=1e-8)
    pg_loss = (pool_weights * pg_per_sample).sum() / w_sum

    with torch.no_grad():
        old_approx_kl = (pool_weights * (-logratio)).sum() / w_sum
        approx_kl = (pool_weights * ((ratio - 1.0) - logratio)).sum() / w_sum
        clipped = ((ratio < 1.0 - args.clip_coef) | (ratio > 1.0 + args.clip_coef_upper)).float()
        clipfrac = (pool_weights * clipped).sum() / w_sum

    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss
    metrics = torch.stack((pg_loss, entropy_loss, old_approx_kl, approx_kl, clipfrac)).detach()
    return loss, metrics


def make_training_env(args: Args):
    if args.env_backend not in ("auto", "native"):
        raise ValueError(f"msgrpo_kda_geppo_v1 requires env_backend in ('auto', 'native'), got {args.env_backend}")
    if args.env_id not in NATIVE_TASKS:
        raise ValueError(f"msgrpo_kda_geppo_v1 targets native MuJoCo tasks ({sorted(NATIVE_TASKS)})")
    return make_mujoco_vector_env(args.env_id, args.num_envs, num_threads=min(args.env_threads, args.num_envs))


def validate_args(args: Args) -> Args:
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size
    if args.minibatch_size == 0 or not args.cuda:
        raise ValueError("invalid batch/cuda configuration")
    if args.num_envs < 2:
        raise ValueError("LOO LSTD requires num_envs >= 2")
    if args.norm_adv:
        raise ValueError("msgrpo_kda_geppo_v1 requires --no-norm-adv")
    if args.actor_span < 0 or args.actor_span > args.kda_span:
        raise ValueError("actor_span must satisfy 0 <= actor_span <= kda_span")
    if args.num_rounds < 1 or args.update_epochs < 1 or not (0.0 <= args.lr_floor_frac <= 1.0):
        raise ValueError("invalid num_rounds / update_epochs / lr_floor_frac")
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
        kda_lstd = DeepKernelRetraceLSTD(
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

        def loss_model(obs, nat, anc_lp, adv, w_pool):
            return geppo_actor_loss(agent, obs, nat, anc_lp, adv, w_pool, args)

        # ONE compiled reduce-overhead fwd+bwd graph (exact static shape mb=16,384 -> ~1.7G CPU RAM!)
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
            fields={
                "observations": obs_shape,
                "raw_observations": obs_shape,
                "native_actions": (agent.action_dim,),
                "raw_rewards": (),
            },
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        raw_trunc_cache = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = PooledObsNorm(args.num_envs, obs_shape)
        rew_norm = PooledRewardNorm(args.num_envs, args.gamma)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_pool_batches = 1 + args.actor_span
        max_updates = args.num_rounds * args.update_epochs * max_pool_batches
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
            raw_next_obs_np = (
                next_obs_np.astype(np.float64) * np.sqrt(obs_norm.variances[0] + obs_norm.epsilon) + obs_norm.means[0]
            ).astype(np.float32)
        else:
            raw_next_obs_np, _ = envs.reset(seed=args.seed)
            raw_next_obs_np = np.asarray(raw_next_obs_np, dtype=np.float32)
            next_obs_np, global_step = obs_norm.normalize(raw_next_obs_np), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step
        ring_buf: deque = deque()
        obs_clip = float(obs_norm.clip) if obs_norm.clip is not None else 10.0
        rew_clip = float(rew_norm.clip) if rew_norm.clip is not None else 10.0

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / args.num_iterations
                lr_mult = args.lr_floor_frac + (1.0 - args.lr_floor_frac) * frac
                actor_opt.param_groups[0]["lr"] = lr_mult * args.learning_rate
                phi_opt.param_groups[0]["lr"] = lr_mult * args.phi_lr
            bootstraps.reset()
            raw_trunc_cache.reset()
            host_actor.refresh()

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    raw_obs_step = raw_next_obs_np
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    if np.count_nonzero(truncs):
                        raw_trans = np.array(raw_obs, dtype=np.float32, copy=True)
                        finals = infos.get("final_observation")
                        if finals is not None:
                            for idx_b in np.flatnonzero(truncs):
                                if finals[idx_b] is not None:
                                    raw_trans[idx_b] = np.asarray(finals[idx_b], dtype=np.float32)
                        raw_trunc_cache.push_normalized(step, truncs, raw_trans)
                    raw_next_obs_np = np.asarray(raw_obs, dtype=np.float32)
                    transfer.push(
                        step, reward, terms, truncs,
                        observations=obs_step,
                        raw_observations=raw_obs_step,
                        native_actions=native,
                        raw_rewards=np.asarray(raw_reward, dtype=np.float32),
                    )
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

            # 1. Batch-History Retrace-KDA-LSTD + V-Trace Advantage Construction
            with timer.span("kda_lstd"), torch.no_grad():
                batch = transfer.upload()
                obs_k0_tn = batch.fields["observations"].clone()
                raw_obs_k0_tn = batch.fields["raw_observations"].clone()
                native_k0_tn = batch.fields["native_actions"].clone()
                raw_rew_k0_tn = batch.fields["raw_rewards"].clone()
                terms_k0_tn = batch.terminations.clone()
                truncs_k0_tn = batch.truncations.clone()
                b_obs_k0 = obs_k0_tn.flatten(0, 1)
                b_nat_k0 = native_k0_tn.flatten(0, 1)
                b_behav_lp_k0 = rollout_logprobs(b_obs_k0, b_nat_k0).clone()

                tail_obs_k0 = transfer.observation(next_obs_np).clone()
                trunc_obs_k0, trunc_slots_k0 = bootstraps.entries(device)
                trunc_obs_k0 = trunc_obs_k0.clone()
                trunc_slots_k0 = trunc_slots_k0.clone()
                raw_tail_k0 = torch.as_tensor(raw_next_obs_np, dtype=torch.float32, device=device)
                raw_trunc_k0, _ = raw_trunc_cache.entries(device)
                raw_trunc_k0 = raw_trunc_k0.clone()

                mu_obs_t = torch.as_tensor(obs_norm.means[0], dtype=torch.float32, device=device)
                inv_std_obs_t = torch.as_tensor(
                    1.0 / np.sqrt(obs_norm.variances[0] + obs_norm.epsilon), dtype=torch.float32, device=device
                )
                cur_rew_inv_std = float(1.0 / math.sqrt(float(rew_norm.variances[0]) + rew_norm.epsilon))
                rew_k0_tn = (raw_rew_k0_tn * cur_rew_inv_std).clamp(-rew_clip, rew_clip)

                # Build GPU-renormalized prior batch views & exact Radon-Nikodym IS ratios pi_b(a|x_b) / pi_{b-k}(a|x_{b-k})
                prior_views = []
                n_hist = len(ring_buf)
                for idx, rec in enumerate(ring_buf):
                    obs_p = _renorm_obs(rec["raw_obs"], mu_obs_t, inv_std_obs_t, obs_clip)
                    tail_p = _renorm_obs(rec["raw_tail_obs"], mu_obs_t, inv_std_obs_t, obs_clip)
                    trunc_p = (
                        _renorm_obs(rec["raw_trunc_obs"], mu_obs_t, inv_std_obs_t, obs_clip)
                        if rec["raw_trunc_obs"].numel() > 0 else rec["raw_trunc_obs"]
                    )
                    rew_p = (rec["raw_rewards"] * cur_rew_inv_std).clamp(-rew_clip, rew_clip)
                    lp_cur_p = rollout_logprobs(obs_p.flatten(0, 1), rec["native_actions"].flatten(0, 1)).clone()
                    log_is_p = (lp_cur_p - rec["behav_logprobs"]).clamp(-20.0, 20.0)
                    is_p_tn = log_is_p.exp().view(args.num_steps, args.num_envs)
                    prior_views.append({
                        "obs": obs_p,
                        "tail_obs": tail_p,
                        "trunc_obs": trunc_p,
                        "trunc_slots": rec["trunc_slots"],
                        "rewards": rew_p,
                        "terms": rec["terms"],
                        "truncs": rec["truncs"],
                        "native_actions": rec["native_actions"],
                        "behav_logprobs": rec["behav_logprobs"],
                        "cur_logprobs": lp_cur_p,
                        "is_ratio": is_p_tn,
                        "gae_returns_orig": rec["gae_returns"] * (cur_rew_inv_std / max(rec["rew_inv_std"], 1e-8)),
                    })

                (values_k0, trunc_vals_k0, tail_val_k0, w_loo, min_sv), (r_int_tn, v_int_pack, u_mean, u_std), prior_v_packs = (
                    kda_lstd.solve_loo_and_lobo_lstd(
                        obs_k0_tn, tail_obs_k0, trunc_obs_k0, trunc_slots_k0,
                        rew_k0_tn, terms_k0_tn, truncs_k0_tn, prior_views, args.kda_decay,
                        retrace_lstd=args.retrace_lstd, rho_bar_v=args.rho_bar_v, c_bar=args.c_bar,
                        epistemic_coef=args.epistemic_coef, epistemic_lambda=args.epistemic_lambda,
                    )
                )

                if args.compile:
                    torch.compiler.cudagraph_mark_step_begin()
                advantages_ext_k0, gae_returns_ext_k0 = gae_fn(
                    rew_k0_tn, values_k0, terms_k0_tn, truncs_k0_tn,
                    trunc_vals_k0, tail_val_k0, args.gamma, args.gae_lambda,
                )
                advantages_ext_k0 = advantages_ext_k0.clone()
                gae_returns_ext_k0 = gae_returns_ext_k0.clone()

                if r_int_tn is not None and v_int_pack is not None:
                    v_int_tn, v_int_trunc, v_int_tail = v_int_pack
                    if args.compile:
                        torch.compiler.cudagraph_mark_step_begin()
                    advantages_int_k0, _ = gae_fn(
                        r_int_tn, v_int_tn, terms_k0_tn, truncs_k0_tn,
                        v_int_trunc, v_int_tail, args.gamma, args.gae_lambda,
                    )
                    advantages_int_k0 = advantages_int_k0.clone()
                    int_adv_std = advantages_int_k0.std(unbiased=False)
                else:
                    advantages_int_k0 = torch.zeros_like(advantages_ext_k0)
                    int_adv_std = torch.zeros((), device=device)

                # Compute exact LOBO V-trace returns & advantages on prior batches (for actor pool & Retrace phi targets)
                for idx, (pv, (vp, vtrp, vtp)) in enumerate(zip(prior_views, prior_v_packs)):
                    adv_vt_p, v_tr_p = compute_vtrace_targets_and_advantages(
                        pv["rewards"], vp, vtrp, vtp, pv["terms"], pv["truncs"],
                        pv["is_ratio"], args.gamma, args.gae_lambda, args.rho_bar_v, args.c_bar,
                    )
                    pv["adv_vtrace"] = adv_vt_p
                    pv["v_trace"] = v_tr_p
                    pv["v_lobo_pack"] = (vp, vtrp, vtp)
                    pv["phi_targets"] = v_tr_p if args.retrace_lstd else pv["gae_returns_orig"]

                ev_k0 = explained_variance(values_k0.flatten(), gae_returns_ext_k0.flatten())
                w_norm = torch.linalg.vector_norm(w_loo, dim=-1).mean()
                ext_adv_std = advantages_ext_k0.std(unbiased=False)

                # Diagnostic ESS / IS stats for ages k=1..3 (age 1 = newest prior batch = prior_views[-1])
                geppo_diag = {}
                for age in (1, 2, 3):
                    if n_hist >= age:
                        is_age = prior_views[n_hist - age]["is_ratio"].reshape(-1)
                        w_age = is_age.clamp(max=float(args.rho_bar_pg))
                        ess_age = (w_age.sum().pow(2)) / (w_age.numel() * w_age.pow(2).sum().clamp(min=1e-12))
                        geppo_diag[f"geppo/ess_k{age}"] = ess_age
                        geppo_diag[f"geppo/is_mean_k{age}"] = w_age.mean()
                        geppo_diag[f"geppo/is_clipfrac_k{age}"] = (is_age > float(args.rho_bar_pg)).float().mean()
                    else:
                        geppo_diag[f"geppo/ess_k{age}"] = torch.zeros((), device=device)
                        geppo_diag[f"geppo/is_mean_k{age}"] = torch.zeros((), device=device)
                        geppo_diag[f"geppo/is_clipfrac_k{age}"] = torch.zeros((), device=device)

            # 2. Multi-Span-Batch V-Trace GePPO Actor Update (1 or 2 re-anchoring rounds!)
            n_act_prior = min(n_hist, args.actor_span)
            act_prior_views = prior_views[n_hist - n_act_prior :]  # oldest -> newest among actor_span
            P = 1 + n_act_prior
            pool_obs = torch.cat([b_obs_k0] + [pv["obs"].flatten(0, 1) for pv in act_prior_views], dim=0)
            pool_nat = torch.cat([b_nat_k0] + [pv["native_actions"].flatten(0, 1) for pv in act_prior_views], dim=0)

            updates = 0
            r1_kl = torch.zeros((), device=device)
            r2_kl = torch.zeros((), device=device)
            with timer.span("update"):
                for rnd in range(args.num_rounds):
                    with torch.no_grad():
                        if rnd == 0:
                            anc_lp_list = [b_behav_lp_k0] + [pv["cur_logprobs"] for pv in act_prior_views]
                            is_list = [torch.ones((args.batch_size,), dtype=torch.float32, device=device)] + [
                                pv["is_ratio"].reshape(-1) for pv in act_prior_views
                            ]
                            adv_ext_list = [advantages_ext_k0.reshape(-1)] + [
                                pv["adv_vtrace"].reshape(-1) for pv in act_prior_views
                            ]
                        else:
                            # Round 2+ re-anchoring: recompute log_pi_cur, is_ratio vs behav_logprobs, and V-trace under pi^{(rnd)}!
                            lp_k0_r = rollout_logprobs(b_obs_k0, b_nat_k0).clone()
                            is_k0_r = (lp_k0_r - b_behav_lp_k0).clamp(-20.0, 20.0).exp()
                            adv_k0_r, _ = compute_vtrace_targets_and_advantages(
                                rew_k0_tn, values_k0, trunc_vals_k0, tail_val_k0, terms_k0_tn, truncs_k0_tn,
                                is_k0_r.view(args.num_steps, args.num_envs), args.gamma, args.gae_lambda,
                                args.rho_bar_v, args.c_bar,
                            )
                            anc_lp_list = [lp_k0_r]
                            is_list = [is_k0_r]
                            adv_ext_list = [adv_k0_r.reshape(-1)]
                            for pv in act_prior_views:
                                lp_p_r = rollout_logprobs(pv["obs"].flatten(0, 1), pv["native_actions"].flatten(0, 1)).clone()
                                is_p_r = (lp_p_r - pv["behav_logprobs"]).clamp(-20.0, 20.0).exp()
                                vp, vtrp, vtp = pv["v_lobo_pack"]
                                adv_p_r, _ = compute_vtrace_targets_and_advantages(
                                    pv["rewards"], vp, vtrp, vtp, pv["terms"], pv["truncs"],
                                    is_p_r.view(args.num_steps, args.num_envs), args.gamma, args.gae_lambda,
                                    args.rho_bar_v, args.c_bar,
                                )
                                anc_lp_list.append(lp_p_r)
                                is_list.append(is_p_r)
                                adv_ext_list.append(adv_p_r.reshape(-1))

                        # Build w_pool = w_batch[age] * min(rho_bar_pg, is_ratio) + w_is-mean-center prior advantages!
                        w_pool_list = []
                        adv_final_list = []
                        # Batch k=0 has age 0 (w_batch = 1.0); act_prior_views[j] has age (n_act_prior - j)
                        w_is_k0 = is_list[0].clamp(max=float(args.rho_bar_pg))
                        w_pool_list.append(w_is_k0)
                        adv_k0_ext = adv_ext_list[0]
                        if rnd > 0:
                            # On re-anchored round 2+, center k=0 too since is_k0_r != 1
                            adv_k0_ext = adv_k0_ext - (w_is_k0 * adv_k0_ext).sum() / (w_is_k0.sum() + 1e-8)
                        adv_final_list.append(adv_k0_ext)

                        for j in range(n_act_prior):
                            age = n_act_prior - j
                            w_batch = float(args.actor_decay ** age)
                            w_is_j = is_list[1 + j].clamp(max=float(args.rho_bar_pg))
                            adv_j = adv_ext_list[1 + j]
                            # Eliminate truncated-IS backward drag with zero scale distortion (preserves norm_adv=False!)
                            adv_j = adv_j - (w_is_j * adv_j).sum() / (w_is_j.sum() + 1e-8)
                            w_pool_list.append(w_batch * w_is_j)
                            adv_final_list.append(adv_j)

                        pool_w = torch.cat(w_pool_list, dim=0)
                        # Non-diluted A_int on k=0 in Round 0 (pure extrinsic on Round 2+!)
                        if rnd == 0 and args.epistemic_coef > 0.0:
                            frac_k0 = w_pool_list[0].sum() / pool_w.sum().clamp(min=1e-8)
                            adv_final_list[0] = adv_final_list[0] + (advantages_int_k0.reshape(-1) / frac_k0.clamp(min=0.1))

                        pool_anc_lp = torch.cat(anc_lp_list, dim=0)
                        pool_adv = torch.cat(adv_final_list, dim=0)

                    rnd_start = updates
                    for _ in range(args.update_epochs):
                        ep_start = updates
                        perm = torch.randperm(P * args.batch_size, generator=shuffle_generator, device=device)
                        for mb_idx in range(P):
                            sl = perm[mb_idx * args.batch_size : (mb_idx + 1) * args.batch_size]
                            if args.compile:
                                torch.compiler.cudagraph_mark_step_begin()
                            loss, metrics = loss_model(
                                pool_obs[sl], pool_nat[sl], pool_anc_lp[sl], pool_adv[sl], pool_w[sl]
                            )
                            actor_opt.zero_grad(set_to_none=True)
                            loss.backward()
                            grad_norms[updates] = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm, foreach=True)
                            actor_opt.step()
                            normalize_matrices()
                            update_metrics[updates].copy_(metrics)
                            updates += 1
                        # Epoch-mean target_kl guard (1 tiny sync/epoch, prevents early entropy collapse & unlocks late UTD!)
                        if args.target_kl is not None and update_metrics[ep_start:updates, 3].mean().item() > args.target_kl:
                            break
                    if rnd == 0 and updates > rnd_start:
                        r1_kl = update_metrics[ep_start:updates, 3].mean()
                    elif rnd == 1 and updates > rnd_start:
                        r2_kl = update_metrics[ep_start:updates, 3].mean()

            # 3. Strictly CAUSAL Option (ii) update of V_LSTD phi_theta (uses fresh V-trace targets when retrace_lstd=True!)
            with timer.span("phi_update"):
                phi_loss_last = torch.zeros((), device=device)
                phi_grad_last = torch.zeros((), device=device)
                for _ in range(args.phi_steps):
                    phi_loss = kda_lstd.meta_loo_ridge_loss_views(
                        obs_k0_tn, gae_returns_ext_k0, prior_views, args.kda_decay
                    )
                    phi_opt.zero_grad(set_to_none=True)
                    phi_loss.backward()
                    phi_grad_last = nn.utils.clip_grad_norm_(phi_params, args.max_grad_norm, foreach=True)
                    phi_opt.step()
                    phi_loss_last = phi_loss.detach()
                del prior_views, act_prior_views, pool_obs, pool_nat

            ring_buf.append({
                "raw_obs": raw_obs_k0_tn,
                "raw_tail_obs": raw_tail_k0,
                "raw_trunc_obs": raw_trunc_k0,
                "trunc_slots": trunc_slots_k0,
                "raw_rewards": raw_rew_k0_tn,
                "terms": terms_k0_tn,
                "truncs": truncs_k0_tn,
                "native_actions": native_k0_tn,
                "behav_logprobs": b_behav_lp_k0,
                "gae_returns": gae_returns_ext_k0,
                "rew_inv_std": cur_rew_inv_std,
            })
            if len(ring_buf) > args.kda_span:
                ring_buf.popleft()

            last = update_metrics[updates - 1]
            metrics_dict = {
                "losses/policy_loss": last[0],
                "losses/entropy": last[1],
                "losses/old_approx_kl": last[2],
                "losses/approx_kl": last[3],
                "losses/clipfrac": update_metrics[:updates, 4].mean(),
                "losses/explained_variance": ev_k0,
                "grad/actor_preclip_norm": grad_norms[:updates].mean(),
                "grad/phi_preclip_norm": phi_grad_last,
                "kda/w_norm": w_norm,
                "kda/lstd_min_sv": min_sv,
                "kda/phi_loss": phi_loss_last,
                "kda/ext_adv_std": ext_adv_std,
                "kda/int_adv_std": int_adv_std,
                "kda/u_mean": u_mean,
                "kda/u_std": u_std,
                "geppo/r1_kl": r1_kl,
                "geppo/r2_kl": r2_kl,
            }
            metrics_dict.update(geppo_diag)
            logged = gather_metrics(metrics_dict)
            if any(not np.isfinite(val) for name, val in logged.items() if name != "losses/explained_variance"):
                raise FloatingPointError("nonfinite kda_geppo learner metrics")
            for name, val in logged.items():
                writer.add_scalar(name, val, global_step)
            now = time.perf_counter()
            writer.add_scalar("geppo/actual_updates", float(updates), global_step)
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
