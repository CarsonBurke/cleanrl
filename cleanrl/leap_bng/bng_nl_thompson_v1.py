# Nonlinear K_ts-Step Episodic Posterior Thompson Leaping + Dual-Verified Probationary Mode-Jump
# (bng_nl_thompson_v1) on Fast Single-Graph 32-Step FP32-Block LR-Free KTD Engine.
#
# Key ideas & novelty:
#   - Empirical-Bayes prior-calibrated & stratified posterior draw on episode reset (env 1..E-1):
#     rho_ts = clamp((D+1)*R_t / (c_prior^2 * A * tau_a^2), ktd_rho_vis, 1e4) is bit-exact (c, b)
#     invariant and prevents OOD corner explosion while keeping ktd.M_vis untouched for LCB braking.
#     Log-spaced scales s_e in [0.35, 2.0] and radii R_ep(e) in [0.20, 0.75] span local refiners
#     through bold nonlinear valley-leapers.
#   - Nonlinear K_ts=8 step Thompson optimization of w_e using a pure read-only 4-bmm natural
#     preconditioner (zero mutation of mu, _m_pad, lam_act, or actor_step), Q_min base, scale-
#     equivariant anchor, optional LCB-gated partial-leap replay stitching on upper explorers,
#     monotone line search, and round-robin K_track=2 warm-start tracking to prevent staleness.
#   - Dual-Verified Probationary Mode-Jump: scale-invariant real-env dominance Gate 1 -> 1-episode
#     frozen probation -> Gate 2 live anti-stale dominance + initial-state critic LCB sanity check
#     -> clean basin teleport of mu (zeroing _m_pad, damping reset, curvature refresh at new basin).
#   - Single-CUDA-graph 32-step FP32 KTD + trunk + actor block (exact FP64 cold-start step < 32,
#     once-per-32-step FP64 spectral cap & L_vis^{-1}/A_reg^{-1} refresh) for >= 500+ SPS at UTD=1.
#
# Hypothesis: Combining nonlinear multi-step posterior basin leaping, warm-start tracking, and
# dual-verified probationary mode-jump teleportation lets a single Twin-Q + single actor escape
# local gait basins cleanly without poisoning mu or sacrificing streaming GPU throughput.

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import signal
import time
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.leap_bng import bng_lrfree_v1 as lrfree_mod
from cleanrl.leap_bng import ktd_readout_v1 as ktd_mod
from cleanrl.leap_bng.bng_lrfree_v1 import (
    FastLRFreeActorHAABNGOptimizer,
    LRFreeHostPolicy,
    LRFreeKTDAgent,
    compute_1pass_ktd_actor_objective,
)
from cleanrl.leap_bng.td7_clean_v1 import (
    SiTUGLUActorLayout,
    TrackingPooledObsNorm,
    _capture_hybrid_graphs,
    compute_rollout_next_actions,
    evaluate_with_q_telemetry,
    lift_obs_np,
    save_checkpoint,
    transform_obs_torch,
)
from cleanrl.shared.graph_step import ReplayWindow
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Args(lrfree_mod.Args):
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """experiment name"""
    critic_mode: Literal["ktd"] = "ktd"
    """Critic engine: strictly ktd (provides M_vis & phi for posterior Thompson leaping)"""
    explore_mode: Literal["nl_thompson"] = "nl_thompson"
    """Exploration mode: nonlinear K_ts-step episodic posterior Thompson leaping"""

    # Streaming UTD=1.0 & Fast Single-Graph KTD Defaults
    learning_starts: int = 25_000
    """recorded transitions of uniform exploration before training starts"""
    delta_tr: float = 0.05
    """dimensionless curvature trust-region radius for LR-free LM actor"""
    target_update_rate: int = 256
    """encoder/actor_target hard sync rate (aligned to 32-step graph block)"""
    ktd_trunk_plast: bool = False
    """disable unexplained-variance trunk lr scaling"""
    ktd_vis_cap_freq: int = 32
    """FP64 spectral cap & inverse refresh period (1x per 32-step block)"""
    actor_beta_lcb: float = 0.10
    """1-pass epistemic LCB braking weight on mu"""
    actor_epi_weight: bool = True
    """per-state epistemic weighting on mu"""

    # Empirical-Bayes Prior-Calibrated + Stratified Nonlinear Thompson Leaping
    ts_c_prior: float = 1.0
    """Empirical-Bayes OOD std prior calibration constant (std_ood ~ c_prior * sqrt(A) * tau_a)"""
    ts_scale_min: float = 0.35
    """minimum log-spaced posterior scale s_e across explorer envs 1..E-1"""
    ts_scale_max: float = 2.0
    """maximum log-spaced posterior scale s_e across explorer envs 1..E-1"""
    ts_radius_min: float = 0.20
    """minimum linearly-spaced action RMS trust-region radius R_ep(e)"""
    ts_radius_max: float = 0.75
    """maximum linearly-spaced action RMS trust-region radius R_ep(e)"""
    ts_k_steps: int = 8
    """nonlinear Thompson optimization steps K_ts on episode reset"""
    ts_k_track: int = 2
    """round-robin warm-start tracking steps K_track per rollout (1 explorer env/rollout)"""
    ts_lambda_anc: float = 0.25
    """dimensionless quadratic anchor weight toward a_mu(s) in J_TS"""
    ts_da_step: float = 0.12
    """maximum per-step RMS action shift during K_ts / K_track optimization"""
    ts_step_quad_cap: float = 0.50
    """per-step quadratic pre-bound before action-space RMS clamp (keeps probe unsaturated)"""
    ts_stitch_replay: bool = True
    """enable gentle LCB-gated replay stitching on upper half of explorers e >= (E // 2) + 1"""
    ts_stitch_beta: float = 0.50
    """LCB conservatism multiplier on replay actions for partial-leap stitching"""
    ts_stitch_lambda: float = 0.25
    """gentle stitching quadratic pull weight (strictly scale-equivariant, never inside mu)"""

    # Dual-Verified Probationary Mode-Jump Valley Teleportation
    mode_jump_enabled: bool = True
    """enable dual-verified probationary mode-jump teleportation of mu"""
    jump_mad_mult: float = 2.0
    """Gate 1/2 robust spread multiplier on env-0 MAD"""
    jump_span_frac: float = 0.04
    """Gate 1/2 minimum return-span fraction (exact r -> c*r + b invariant)"""
    jump_critic_slack: float = 0.50
    """Gate 2 initial-state critic LCB tolerance in tau_a units: J_0_lcb(w_e) >= J_0_lcb(mu) - slack*tau_a"""
    jump_s0_buf_size: int = 256
    """ring buffer capacity for recent initial episode reset states S_0_buf"""
    jump_env0_hist_size: int = 5
    """number of recent env-0 returns kept for R_mu_ref and R_mu_mad"""


# ---------------------------------------------------------------------------
# 1. Empirical-Bayes Prior-Calibrated + Stratified Posterior Sampling
# ---------------------------------------------------------------------------


def make_stratified_ts_schedule(
    num_envs: int,
    *,
    scale_min: float = 0.35,
    scale_max: float = 2.0,
    radius_min: float = 0.20,
    radius_max: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-env (scales [E], radii [E]) with index 0 reserved for greedy mu."""
    scales = np.zeros(num_envs, dtype=np.float32)
    radii = np.zeros(num_envs, dtype=np.float32)
    n_exp = max(0, num_envs - 1)
    if n_exp == 1:
        scales[1] = math.sqrt(float(scale_min) * float(scale_max))
        radii[1] = 0.5 * (float(radius_min) + float(radius_max))
    elif n_exp > 1:
        scales[1:] = np.exp(np.linspace(math.log(scale_min), math.log(scale_max), n_exp)).astype(np.float32)
        radii[1:] = np.linspace(radius_min, radius_max, n_exp).astype(np.float32)
    return scales, radii


@torch.no_grad()
def compute_prior_calibrated_rho_ts(
    R_t: torch.Tensor,
    tau_a: torch.Tensor,
    *,
    fdim: int,
    act_dim: int,
    c_prior: float = 1.0,
    rho_vis_min: float = 0.013,
    rho_max: float = 1e4,
) -> torch.Tensor:
    """Scale-invariant Empirical-Bayes prior precision rho_ts [2] in FP64 (exact Q -> c*Q + b invariant)."""
    R64 = R_t.double().clamp_min(0.0)
    tau64 = tau_a.double().clamp_min(0.0)
    denom = (float(c_prior) ** 2) * float(act_dim) * (tau64 * tau64)
    raw = (float(fdim) * R64) / denom.clamp_min(1e-30)
    clamped = raw.clamp(min=float(rho_vis_min), max=float(rho_max))
    return torch.where(denom > 1e-30, clamped, torch.full_like(R64, float(rho_max)))


@torch.no_grad()
def sample_empirical_bayes_posterior_delta(
    M_vis: torch.Tensor,
    R_t: torch.Tensor,
    tau_a: torch.Tensor,
    *,
    act_dim: int,
    scale_e: float = 1.0,
    c_prior: float = 1.0,
    rho_vis_min: float = 0.013,
    rho_max: float = 1e4,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw dw_k^(e) = s_e * sqrt(R_t) * L_ts_k^{-T} z_k ([2, D+1] FP32) WITHOUT mutating M_vis.

    Returns (dw_f32 [2, D+1], rho_ts_f64 [2]).
    """
    fdim = M_vis.shape[-1]
    device = M_vis.device
    eye = torch.eye(fdim, device=device, dtype=torch.float64).unsqueeze(0)
    rho_ts = compute_prior_calibrated_rho_ts(
        R_t, tau_a, fdim=fdim, act_dim=act_dim,
        c_prior=c_prior, rho_vis_min=rho_vis_min, rho_max=rho_max,
    )
    M_sym = 0.5 * (M_vis.double() + M_vis.double().mT)
    M_ts = M_sym + rho_ts.view(2, 1, 1) * eye
    L_ts, info = torch.linalg.cholesky_ex(M_ts, check_errors=False)
    if (info != 0).any():
        M_ts_safe = M_ts + (1e-4 * rho_ts.view(2, 1, 1) + 1e-6) * eye
        L_ts_safe, info2 = torch.linalg.cholesky_ex(M_ts_safe, check_errors=False)
        fallback_L = eye * rho_ts.clamp_min(1e-6).sqrt().view(2, 1, 1)
        L_ts = torch.where((info == 0).view(2, 1, 1), L_ts, torch.where((info2 == 0).view(2, 1, 1), L_ts_safe, fallback_L))

    z = torch.randn(2, fdim, 1, device=device, dtype=torch.float64, generator=generator)
    sol = torch.linalg.solve_triangular(L_ts.mT, z, upper=True).squeeze(-1)
    dw = (float(scale_e) * R_t.double().clamp_min(1e-30).sqrt().unsqueeze(-1) * sol).float()
    return dw, rho_ts


# ---------------------------------------------------------------------------
# 2. Read-Only 4-bmm Natural Preconditioner + Nonlinear K_ts Thompson Solver
# ---------------------------------------------------------------------------


@torch.no_grad()
def precondition_grad_readonly(
    bng: FastLRFreeActorHAABNGOptimizer,
    g_pos_flat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure read-only 4-bmm natural preconditioner (ZERO mutation of bng state!).

    Args:
        bng: FastLRFreeActorHAABNGOptimizer providing cached (_UB_pad, _UA_pad, _eB_pad, _eA_pad, _pi_vec, lam_act, tau_a).
        g_pos_flat: ascent gradient grad_w(+J_TS) of shape [total_params].

    Returns:
        (d_flat [total_params], quad [()], l_eff [()]).
    """
    args = bng.args
    tau = bng.tau_a.clamp_min(1e-6)
    inv_tau = 1.0 / tau
    lam = bng.lam_act.clamp(args.lam_min, args.lam_max)
    sqrt_lam = lam.sqrt()

    g_pos_blocks = bng.split_flat(g_pos_flat)
    g_sc_pad = torch.stack(
        [
            F.pad(g_pos_blocks[l] * inv_tau, (0, bng._max_ni - ni, 0, bng._max_no - no))
            for l, (no, ni) in enumerate(bng.block_dims)
        ],
        dim=0,
    )

    M_eig = torch.bmm(torch.bmm(bng._UB_pad.mT, g_sc_pad), bng._UA_pad)
    d_B = bng._eB_pad + bng._pi_vec * sqrt_lam
    d_A = bng._eA_pad + sqrt_lam / bng._pi_vec
    denom = (d_B.unsqueeze(2) * d_A.unsqueeze(1)).clamp_min(1e-12)
    D_eig = (M_eig / denom) * bng._mask_pad
    D_raw_pad = torch.bmm(torch.bmm(bng._UB_pad, D_eig), bng._UA_pad.mT)

    q_l = (M_eig * D_eig).sum(dim=(1, 2)).clamp_min(0.0)
    sum_q = q_l.sum()
    l_eff = (q_l.clamp_min(1e-18).sqrt().sum().square() / sum_q.clamp_min(1e-12)).clamp(1.0, 5.0)
    layer_scale = (1.0 / l_eff) if args.cross_layer_norm else torch.ones((), device=g_pos_flat.device, dtype=torch.float32)

    d_blocks = [D_raw_pad[l, :no, :ni] for l, (no, ni) in enumerate(bng.block_dims)]
    d_flat = bng.pack_flat(d_blocks) * layer_scale
    quad = sum_q * layer_scale
    return d_flat, quad, l_eff


def _forward_zsa_detached_fp32(fixed_encoder: nn.Module, f_zs: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    fe = fixed_encoder
    zh = F.elu(F.linear(torch.cat([f_zs, a], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
    zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
    return F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())


@torch.no_grad()
def compute_lcb_stitch_weights(
    critic: ktd_mod.KTDPreRMSNormCritic,
    fixed_encoder: nn.Module,
    x: torch.Tensor,
    a_mu: torch.Tensor,
    a_rep: torch.Tensor,
    f_zs: torch.Tensor,
    f_zsa_rep: torch.Tensor,
    L_vis_inv_f32: torch.Tensor,
    R_t_f32: torch.Tensor,
    tau_a: torch.Tensor,
    *,
    b_scale: float = 1.0,
    beta_stitch: float = 0.50,
) -> tuple[torch.Tensor, float]:
    """Compute dimensionless LCB-gated replay stitch weights w_stitch in [0, 1] (exact (c, b) invariant).

    Active only where Q_min(s, a_rep) - beta_stitch * sigma_Q(s, a_rep) > Q_min(s, a_mu).
    """
    B = x.shape[0]
    act_dim = a_mu.shape[-1]
    zsa_mu = _forward_zsa_detached_fp32(fixed_encoder, f_zs, a_mu)
    phi_mu = critic.forward_features(x, a_mu, zsa_mu, f_zs, amp=False, detached=True)
    q_mu_min = critic.readout(phi_mu, detached=True).min(dim=1).values

    phi_rep = critic.forward_features(x, a_rep, f_zsa_rep, f_zs, amp=False, detached=True)
    q_rep_min = critic.readout(phi_rep, detached=True).min(dim=1).values

    b_col = torch.full((2, B, 1), float(b_scale), device=x.device, dtype=phi_rep.dtype)
    f_rep = torch.cat([phi_rep, b_col], dim=-1)
    Y = torch.bmm(f_rep, L_vis_inv_f32.mT)
    v_k = Y.square().sum(dim=-1)
    r_pos = R_t_f32.clamp_min(0.0)
    sig_rep = 0.5 * (
        (r_pos[0] * v_k[0] + 1e-12 * r_pos[0] + 1e-36).sqrt()
        + (r_pos[1] * v_k[1] + 1e-12 * r_pos[1] + 1e-36).sqrt()
    )
    q_rep_lcb = q_rep_min - float(beta_stitch) * sig_rep
    margin = (q_rep_lcb - q_mu_min).clamp_min(0.0)
    scale = (tau_a.clamp_min(1e-6) * math.sqrt(float(act_dim)))
    adv = margin / scale
    w_stitch = adv / (1.0 + adv)  # smooth in [0, 1), exact 0 when q_rep_lcb <= q_mu_min
    active_frac = float((margin > 0.0).float().mean().item())
    return w_stitch, active_frac


def eval_nl_thompson_objective(
    layout: SiTUGLUActorLayout,
    w: torch.Tensor,
    critic: ktd_mod.KTDPreRMSNormCritic,
    fixed_encoder: nn.Module,
    x: torch.Tensor,
    f_zs: torch.Tensor,
    a_mu: torch.Tensor,
    dw_ep: torch.Tensor,
    tau_a: torch.Tensor,
    *,
    b_scale: float = 1.0,
    lambda_anc: float = 0.25,
    a_rep: torch.Tensor | None = None,
    w_stitch: torch.Tensor | None = None,
    lambda_stitch: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate exact scale-equivariant nonlinear Thompson objective J_TS(w; dw_ep) and actions a_w.

    J_TS(w) = mean_s [
        Q_min(s, pi_w(s))
        + 0.5 * sum_k f_k(s, pi_w(s))^T dw_k^(e)
        - 0.5 * lambda_anc * (tau_a / sqrt(A)) * ||pi_w(s) - a_mu(s)||_2^2
        - 0.5 * lambda_stitch * (tau_a / sqrt(A)) * w_stitch(s) * ||pi_w(s) - a_rep(s)||_2^2
    ]
    """
    B = x.shape[0]
    act_dim = a_mu.shape[-1]
    a_w = layout.forward_single(x, w, "proj_box")
    zsa = _forward_zsa_detached_fp32(fixed_encoder, f_zs, a_w)
    phi = critic.forward_features(x, a_w, zsa, f_zs, amp=False, detached=True)  # [2, B, D]
    q_min = critic.readout(phi, detached=True).min(dim=1).values                # [B]

    b_col = torch.full((2, B, 1), float(b_scale), device=x.device, dtype=phi.dtype)
    f_aug = torch.cat([phi, b_col], dim=-1)                                     # [2, B, D+1]
    bonus = 0.5 * (f_aug * dw_ep.unsqueeze(1)).sum(dim=(0, 2))                  # [B]

    anc_coeff = 0.5 * float(lambda_anc) * (tau_a / math.sqrt(float(act_dim)))
    anc_pen = anc_coeff * (a_w - a_mu).square().sum(dim=-1)

    j_vec = q_min + bonus - anc_pen
    if a_rep is not None and w_stitch is not None and lambda_stitch > 0.0:
        st_coeff = 0.5 * float(lambda_stitch) * (tau_a / math.sqrt(float(act_dim)))
        j_vec = j_vec - st_coeff * w_stitch * (a_w - a_rep).square().sum(dim=-1)

    return j_vec.mean(), a_w


def optimize_nonlinear_thompson_policy(
    layout: SiTUGLUActorLayout,
    mu: nn.Parameter,
    bng: FastLRFreeActorHAABNGOptimizer,
    critic: ktd_mod.KTDPreRMSNormCritic,
    fixed_encoder: nn.Module,
    x: torch.Tensor,
    f_zs: torch.Tensor,
    dw_ep: torch.Tensor,
    *,
    r_ep: float,
    k_steps: int = 8,
    b_scale: float = 1.0,
    lambda_anc: float = 0.25,
    da_step_cap: float = 0.12,
    step_quad_cap: float = 0.50,
    w_init: torch.Tensor | None = None,
    reanchor_if_mu_better: bool = False,
    a_rep: torch.Tensor | None = None,
    w_stitch: torch.Tensor | None = None,
    lambda_stitch: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Nonlinear K_ts-step natural Thompson optimization without mutating mu or bng!

    Supports both cold-start from mu (episode reset) and warm-start from w_ep[e] (K_track tracking).
    """
    mu_det = mu.detach()
    tau_a = bng.tau_a.detach().clamp_min(1e-6)
    with torch.no_grad():
        a_mu = layout.forward_single(x, mu_det, "proj_box")

    reanchored = False
    if w_init is None:
        w = mu_det.clone()
    else:
        w = w_init.detach().clone()
        if reanchor_if_mu_better:
            with torch.no_grad():
                j_mu, _ = eval_nl_thompson_objective(
                    layout, mu_det, critic, fixed_encoder, x, f_zs, a_mu, dw_ep, tau_a,
                    b_scale=b_scale, lambda_anc=lambda_anc, a_rep=a_rep, w_stitch=w_stitch, lambda_stitch=lambda_stitch,
                )
                j_w0, _ = eval_nl_thompson_objective(
                    layout, w, critic, fixed_encoder, x, f_zs, a_mu, dw_ep, tau_a,
                    b_scale=b_scale, lambda_anc=lambda_anc, a_rep=a_rep, w_stitch=w_stitch, lambda_stitch=lambda_stitch,
                )
                if float(j_mu.item()) > float(j_w0.item()):
                    w = mu_det.clone()
                    reanchored = True

    with torch.no_grad():
        a_init = layout.forward_single(x, w, "proj_box")
        da_rms_init = float((a_init - a_mu).square().mean().clamp_min(0.0).sqrt().item())
        # For warm-start tracking in an already-discovered distant basin, allow lateral refinement
        # without drifting further past max(r_ep, da_rms_init).
        r_ep_eff = max(float(r_ep), da_rms_init) if (w_init is not None and not reanchored) else float(r_ep)

    accepted = 0
    rejected_breaks = 0
    j_start = None
    j_cur_val = 0.0
    da_rms_cur = da_rms_init

    for _step in range(int(k_steps)):
        w_leaf = w.detach().requires_grad_(True)
        j_val, a_cur = eval_nl_thompson_objective(
            layout, w_leaf, critic, fixed_encoder, x, f_zs, a_mu, dw_ep, tau_a,
            b_scale=b_scale, lambda_anc=lambda_anc, a_rep=a_rep, w_stitch=w_stitch, lambda_stitch=lambda_stitch,
        )
        j_cur_val = float(j_val.detach().item())
        if j_start is None:
            j_start = j_cur_val
        if not math.isfinite(j_cur_val):
            break

        (g_pos_flat,) = torch.autograd.grad(j_val, (w_leaf,))
        with torch.no_grad():
            d_flat, quad_t, _ = precondition_grad_readonly(bng, g_pos_flat)
            quad = float(quad_t.item())
            if not math.isfinite(quad) or quad <= 1e-12:
                break

            # Pre-bound step to unsaturated quadratic regime, then enforce da_step_cap <= 0.12
            alpha_0 = min(1.0, math.sqrt(2.0 * float(step_quad_cap) / max(quad, 1e-12)))
            a_cur_det = a_cur.detach()
            a_probe = layout.forward_single(x, w + alpha_0 * d_flat, "proj_box")
            da_probe = float((a_probe - a_cur_det).square().mean().clamp_min(0.0).sqrt().item())
            if da_probe <= 1e-10:
                break
            alpha = alpha_0 * min(1.0, float(da_step_cap) / da_probe)

            # Respect cumulative trust region R_ep(e) smoothly
            a_cand_try = layout.forward_single(x, w + alpha * d_flat, "proj_box")
            da_cum_try = float((a_cand_try - a_mu).square().mean().clamp_min(0.0).sqrt().item())
            if da_cum_try > r_ep_eff:
                if da_rms_cur < r_ep_eff - 1e-5:
                    shrink = (r_ep_eff - da_rms_cur) / max(da_cum_try - da_rms_cur, 1e-8)
                    alpha = alpha * max(0.05, min(1.0, shrink))
                else:
                    # Already on/outside radius; only accept if step moves inward or stays <= r_ep_eff
                    if da_cum_try > da_rms_cur + 1e-5:
                        alpha = alpha * 0.5

            # Monotone acceptance check (1 no-grad fwd; halve alpha once on decrease; else break)
            w_cand = w + alpha * d_flat
            j_cand_t, a_cand = eval_nl_thompson_objective(
                layout, w_cand, critic, fixed_encoder, x, f_zs, a_mu, dw_ep, tau_a,
                b_scale=b_scale, lambda_anc=lambda_anc, a_rep=a_rep, w_stitch=w_stitch, lambda_stitch=lambda_stitch,
            )
            j_cand = float(j_cand_t.item())
            if math.isfinite(j_cand) and j_cand > j_cur_val:
                w = w_cand
                j_cur_val = j_cand
                da_rms_cur = float((a_cand - a_mu).square().mean().clamp_min(0.0).sqrt().item())
                accepted += 1
            else:
                alpha_half = 0.5 * alpha
                w_cand2 = w + alpha_half * d_flat
                j_cand2_t, a_cand2 = eval_nl_thompson_objective(
                    layout, w_cand2, critic, fixed_encoder, x, f_zs, a_mu, dw_ep, tau_a,
                    b_scale=b_scale, lambda_anc=lambda_anc, a_rep=a_rep, w_stitch=w_stitch, lambda_stitch=lambda_stitch,
                )
                j_cand2 = float(j_cand2_t.item())
                if math.isfinite(j_cand2) and j_cand2 > j_cur_val:
                    w = w_cand2
                    j_cur_val = j_cand2
                    da_rms_cur = float((a_cand2 - a_mu).square().mean().clamp_min(0.0).sqrt().item())
                    accepted += 1
                else:
                    rejected_breaks += 1
                    break

            if da_rms_cur >= r_ep_eff - 1e-4:
                break

    with torch.no_grad():
        a_fin = layout.forward_single(x, w, "proj_box")
        da_rms_fin = float((a_fin - a_mu).square().mean().clamp_min(0.0).sqrt().item())
        corner_frac = float((a_fin.abs() > 0.99).float().mean().item())

    j_gain = 0.0 if j_start is None else (j_cur_val - j_start)
    return w.detach(), {
        "da_rms": da_rms_fin,
        "accepted_steps": float(accepted),
        "rejected_break": float(rejected_breaks),
        "j_gain": float(j_gain),
        "corner_frac": corner_frac,
        "reanchored": float(reanchored),
    }


# ---------------------------------------------------------------------------
# 3. Dual-Verified Probationary Mode-Jump Manager + Initial-State Ring Buffer
# ---------------------------------------------------------------------------


class InitialStateRingBuffer:
    """Fixed-capacity ring buffer of recent initial episode observations S_0_buf."""

    def __init__(self, capacity: int, raw_obs_dim: int):
        self.capacity = max(1, int(capacity))
        self.raw_obs_dim = int(raw_obs_dim)
        self._buf = np.zeros((self.capacity, self.raw_obs_dim), dtype=np.float32)
        self._ptr = 0
        self._size = 0

    @property
    def size(self) -> int:
        return self._size

    def add(self, obs_1d: np.ndarray) -> None:
        self._buf[self._ptr] = np.asarray(obs_1d, dtype=np.float32).reshape(self.raw_obs_dim)
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def add_batch(self, obs_2d: np.ndarray) -> None:
        arr = np.asarray(obs_2d, dtype=np.float32).reshape(-1, self.raw_obs_dim)
        for row in arr:
            self.add(row)

    def get_all(self) -> np.ndarray:
        return self._buf[: self._size].copy()


class ProbationaryModeJumpManager:
    """Scale-invariant Dual-Verified Probationary Mode-Jump state machine.

    - Tracks R_env0_hist (last 5 env-0 returns), R_mu_ref = max(mean(last_3), last_1),
      R_mu_mad = median(|R - median(R)|) * 1.4826, and R_span = max(R_max - R_min, 1e-6).
    - Gate 1: R_ep_1 - R_mu_ref > max(mad_mult * R_mu_mad, span_frac * R_span) -> enter frozen probation.
    - Gate 2: R_ep_2 - R_mu_ref_live > margin AND J_0_lcb(w_e) >= J_0_lcb(mu) - critic_slack * tau_a
      -> teleport mu <- w_e, raise R_mu_ref floor to R_ep_2 (anti-cascade!).
    """

    def __init__(
        self,
        num_envs: int,
        *,
        enabled: bool = True,
        env0_hist_size: int = 5,
        mad_mult: float = 2.0,
        span_frac: float = 0.04,
        critic_slack: float = 0.50,
    ):
        self.num_envs = int(num_envs)
        self.enabled = bool(enabled)
        self.mad_mult = float(mad_mult)
        self.span_frac = float(span_frac)
        self.critic_slack = float(critic_slack)

        self.R_env0_hist: deque[float] = deque(maxlen=max(1, int(env0_hist_size)))
        self.R_max_seen: float = -math.inf
        self.R_min_seen: float = math.inf
        self._last_mad: float = 0.0
        self._override_ref: float | None = None
        self._override_env0_countdown: int = 0

        self.in_probation = np.zeros(self.num_envs, dtype=bool)
        self.probation_r1 = np.zeros(self.num_envs, dtype=np.float64)

        # Telemetry counters
        self.mode_jumps = 0
        self.probation_starts = 0
        self.probation_passes = 0
        self.probation_rejects = 0
        self.probation_reject_env = 0
        self.probation_reject_critic = 0
        self.last_jump_gain = 0.0
        self.cumulative_jump_gain = 0.0

    def _update_span(self, ep_return: float) -> None:
        if ep_return > self.R_max_seen:
            self.R_max_seen = ep_return
        if ep_return < self.R_min_seen:
            self.R_min_seen = ep_return

    @property
    def R_span(self) -> float:
        if not (math.isfinite(self.R_max_seen) and math.isfinite(self.R_min_seen)):
            return 1e-6
        return max(self.R_max_seen - self.R_min_seen, 1e-6)

    @property
    def R_mu_mad(self) -> float:
        if len(self.R_env0_hist) >= 2:
            arr = np.asarray(list(self.R_env0_hist), dtype=np.float64)
            med = float(np.median(arr))
            self._last_mad = float(np.median(np.abs(arr - med))) * 1.4826
        return self._last_mad

    @property
    def R_mu_ref(self) -> float | None:
        hist_ref: float | None = None
        if len(self.R_env0_hist) > 0:
            hist_list = list(self.R_env0_hist)
            last_1 = hist_list[-1]
            last_3_mean = float(np.mean(hist_list[-3:]))
            hist_ref = max(last_3_mean, last_1)
        if self._override_ref is not None:
            return self._override_ref if hist_ref is None else max(hist_ref, self._override_ref)
        return hist_ref

    @property
    def margin(self) -> float:
        return max(self.mad_mult * self.R_mu_mad, self.span_frac * self.R_span)

    def record_env0_return(self, ep_return: float) -> None:
        r = float(ep_return)
        self._update_span(r)
        self.R_env0_hist.append(r)
        if self._override_ref is not None:
            self._override_env0_countdown -= 1
            if self._override_env0_countdown <= 0:
                self._override_ref = None

    def on_explorer_episode_end(
        self,
        env_idx: int,
        ep_return: float,
        *,
        can_jump: bool,
        critic_check_fn=None,
    ) -> str:
        """Process explorer episode completion.

        Returns one of:
          - "normal": resample dw^(e) and re-solve w_ep[e] normally
          - "enter_probation": freeze w_ep[e] for 1 clean confirmation episode (skip resample & K_track)
          - "teleport": Gate 2 passed! Caller must teleport mu <- w_ep[e] and then resample env_idx
          - "reject_probation": Gate 2 failed; exit probation and resample env_idx normally
        """
        r = float(ep_return)
        self._update_span(r)
        if not self.enabled or env_idx <= 0 or env_idx >= self.num_envs:
            return "normal"

        if self.in_probation[env_idx]:
            self.in_probation[env_idx] = False
            ref_live = self.R_mu_ref
            if (not can_jump) or (ref_live is None):
                self.probation_rejects += 1
                self.probation_reject_env += 1
                return "reject_probation"

            cond_env = (r - ref_live) > self.margin
            if not cond_env:
                self.probation_rejects += 1
                self.probation_reject_env += 1
                return "reject_probation"

            cond_critic = True
            if critic_check_fn is not None:
                j0_we, j0_mu, tau_a = critic_check_fn(env_idx)
                cond_critic = bool(
                    math.isfinite(j0_we)
                    and math.isfinite(j0_mu)
                    and (j0_we >= j0_mu - self.critic_slack * max(float(tau_a), 0.0))
                )
            if not cond_critic:
                self.probation_rejects += 1
                self.probation_reject_critic += 1
                return "reject_probation"

            # Gate 2 PASSED! Commit anti-cascade reference update.
            gain = r - ref_live
            self.mode_jumps += 1
            self.probation_passes += 1
            self.last_jump_gain = gain
            self.cumulative_jump_gain += gain
            self._override_ref = r
            self._override_env0_countdown = 2  # 1 hybrid in-flight env0 episode + 1 clean post-jump episode
            return "teleport"

        # Non-probation explorer: check Gate 1
        ref = self.R_mu_ref
        if can_jump and (ref is not None) and ((r - ref) > self.margin):
            self.in_probation[env_idx] = True
            self.probation_r1[env_idx] = r
            self.probation_starts += 1
            return "enter_probation"
        return "normal"

    def metrics(self) -> dict[str, float]:
        done = self.probation_passes + self.probation_rejects
        pass_rate = float(self.probation_passes / done) if done > 0 else 0.0
        return {
            "leap/mode_jumps": float(self.mode_jumps),
            "leap/jump_gain": float(self.last_jump_gain),
            "leap/cum_jump_gain": float(self.cumulative_jump_gain),
            "leap/probation_starts": float(self.probation_starts),
            "leap/probation_pass_rate": pass_rate,
            "leap/probation_active": float(np.count_nonzero(self.in_probation)),
            "leap/probation_reject_env": float(self.probation_reject_env),
            "leap/probation_reject_critic": float(self.probation_reject_critic),
            "leap/r_mu_ref": float(self.R_mu_ref) if self.R_mu_ref is not None else 0.0,
            "leap/r_mu_mad": float(self.R_mu_mad),
            "leap/r_margin": float(self.margin),
        }


# ---------------------------------------------------------------------------
# 4. Host Policy (Env 0 = Live Greedy mu; Envs 1..E-1 = Independent w_ep[e])
# ---------------------------------------------------------------------------


class NLThompsonHostPolicy(LRFreeHostPolicy):
    """Host mirror storing independent nonlinear policies w_env[e] = w_ep[e] (NEVER mu + dw!).

    Acting at env step & eval is strictly ONE actor forward pass per env.
    """

    def __init__(self, agent: NLThompsonKTDAgent, num_envs: int):
        super().__init__(agent, num_envs)
        self._has_ep_policy = np.zeros(num_envs, dtype=bool)
        self._w_ep_np = np.zeros((num_envs, self.layout.total_params), dtype=np.float32)

    def init_episodes(self, rng: np.random.Generator) -> None:
        del rng
        self._has_ep_policy.fill(False)
        self._w_ep_np[:] = self.mu_np[None, :]
        self._rebuild_w_env()

    def _rebuild_w_env(self) -> None:
        self.w_env[0] = self.mu_np
        for e in range(1, self.num_envs):
            if self._has_ep_policy[e]:
                self.w_env[e] = self._w_ep_np[e]
            else:
                self.w_env[e] = self.mu_np

    @torch.no_grad()
    def refresh(self) -> None:
        # Refresh ONLY live mu (env 0 and uninitialized explorers); NEVER overwrite active w_ep[e]!
        self.mu_np = self.agent.mu.detach().cpu().numpy().astype(np.float32, copy=True)
        self._rebuild_w_env()

    def set_env_policy(self, env_idx: int, w_tensor: torch.Tensor) -> None:
        if env_idx <= 0 or env_idx >= self.num_envs:
            return
        w_np = w_tensor.detach().cpu().numpy().astype(np.float32, copy=True)
        self._w_ep_np[env_idx] = w_np
        self._has_ep_policy[env_idx] = True
        self.w_env[env_idx] = w_np

    def on_episode_reset(self, env_idx: int, rng: np.random.Generator) -> None:
        del rng
        if env_idx <= 0:
            self.w_env[0] = self.mu_np
            return
        if self.agent.can_sample_nl_ts():
            w_e, _ = self.agent.sample_and_solve_env_policy(env_idx)
            self.set_env_policy(env_idx, w_e)
        else:
            self._has_ep_policy[env_idx] = False
            self.w_env[env_idx] = self.mu_np

    def act_rollout(self, x: np.ndarray, rng: np.random.Generator, exploration_noise: float) -> np.ndarray:
        del rng, exploration_noise
        return self.forward_per_env(x)


# ---------------------------------------------------------------------------
# 5. Fast Single-Graph 32-Step FP32-Block KTD + Nonlinear Thompson Agent
# ---------------------------------------------------------------------------


class NLThompsonKTDAgent(LRFreeKTDAgent):
    """LRFreeKTDAgent upgraded with:
      1. Single-CUDA-graph 32-step FP32 KTD + trunk + actor + curv1 hot path (>= 500+ SPS at UTD=1.0),
         keeping exact per-step FP64 for cold-start step < 32 and refreshing exact FP64 spectral cap,
         L_vis_inv_f32, and A_inv_f32 once per 32-step block!
      2. Empirical-Bayes prior-calibrated stratified nonlinear K_ts-step Thompson leaping + K_track tracking.
      3. Initial-state critic LCB check + clean mu basin teleportation.
    """

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        self._ts_scales, self._ts_radii = make_stratified_ts_schedule(
            args.num_envs,
            scale_min=args.ts_scale_min,
            scale_max=args.ts_scale_max,
            radius_min=args.ts_radius_min,
            radius_max=args.ts_radius_max,
        )
        super().__init__(raw_obs_dim, act_dim, args, device)

        f32 = dict(device=device, dtype=torch.float32)
        E = int(args.num_envs)
        self._dw_ep_gpu = torch.zeros(E, 2, self.ktd.fdim, **f32)
        self._w_ep_gpu = self.mu.detach().unsqueeze(0).repeat(E, 1).contiguous()
        self._env_has_dw = np.zeros(E, dtype=bool)
        self._nl_ts_stats = {
            "n_reset": 0,
            "n_track": 0,
            "da_rms_sum": 0.0,
            "accepted_sum": 0.0,
            "corner_sum": 0.0,
            "rho_ts_sum": 0.0,
            "stitch_frac_sum": 0.0,
            "n_stitch": 0,
            "reanchor_sum": 0.0,
        }

    def make_host_policy(self, num_envs: int) -> NLThompsonHostPolicy:
        return NLThompsonHostPolicy(self, num_envs)

    def can_sample_nl_ts(self) -> bool:
        return (
            self.replay.size >= self.args.batch_size
            and self.bng.curv_step > 0
            and self.training_steps > 0
            and self.ktd.step_count > 0
            and float(self.bng.tau_a.item()) > 1e-6
        )

    def _init_engine(self, maybe_compile) -> None:
        want_graphs = self.args.use_cuda_graphs
        self.args.use_cuda_graphs = False
        super()._init_engine(maybe_compile)
        self.args.use_cuda_graphs = want_graphs

        f32 = dict(device=self.device, dtype=torch.float32)
        fdim = self.ktd.fdim
        bs = self.graph_block_size

        # FP32 static buffers for single-graph 32-step KTD block (initialized safe for graph warmup)
        self._ktd_eye_f32 = torch.eye(fdim, **f32).unsqueeze(0).expand(2, -1, -1).contiguous()
        self._ktd_reg_mask_f32 = self.ktd._reg_mask.float().contiguous()
        self._ktd_M_vis = self.ktd.M_vis.float().clone()
        self._ktd_A_td = torch.eye(fdim, **f32).unsqueeze(0).repeat(2, 1, 1).contiguous()
        self._ktd_n_td = torch.ones(2, **f32)
        self._ktd_n_td_snap = torch.ones(2, **f32)
        self._ktd_w = torch.zeros(2, fdim, **f32)
        self._ktd_R_t = torch.ones(2, **f32)
        self._ktd_nu_ema = torch.ones(2, **f32)
        self._ktd_nu_last = torch.ones(2, **f32)
        self._ktd_alpha_vis = torch.full((2,), float(self.args.ktd_alpha_vis_min), **f32)
        self._ktd_alpha_td = torch.full((2,), float(self.args.ktd_alpha_td_min), **f32)
        self._ktd_A_inv = torch.eye(fdim, **f32).unsqueeze(0).repeat(2, 1, 1).contiguous()
        self._ktd_chol_ok = torch.ones((), **f32)
        self._ktd_sigma_q = torch.zeros((), **f32)
        self._ktd_td_abs = torch.zeros((), **f32)

        self._ktd_readout_f32_fn_c = maybe_compile(self._ktd_readout_f32_fn)
        self._gfn_blk_32 = self._make_single_block_32_fn(bs)

        if want_graphs:
            custom_objs = [self.encoder_opt] if self.use_triton_encoder else []
            torch_opts = [] if self.use_triton_encoder else [self.encoder_optimizer]
            state_tensors = [
                self.replay.priority, self.replay.max_priority,
                self.running_max, self.running_min, self.tau_a, self.metrics,
                self._blk_ind, self._blk_x, self._blk_a, self._blk_fzs, self._blk_fzsa,
                self._blk_r, self._blk_nd, self._blk_xn, self._blk_an, self._blk_fzsn, self._blk_fzsan,
                self._st_L_vis_inv, self._st_R_t, self._lm_w_norm, self.actor_sigma_q, self.actor_w_eff,
                self._curv_x, self._curv_fzs,
                self._cg_grad_a, self._cg_H_aa, self._cg_u_sub,
                self._cg_dg1, self._cg_du1, self._cg_dg2, self._cg_du2,
                *self._cg_A_hats, *self._cg_x_acts_sub,
                self._ktd_M_vis, self._ktd_A_td, self._ktd_n_td, self._ktd_n_td_snap,
                self._ktd_w, self._ktd_R_t, self._ktd_nu_ema, self._ktd_nu_last,
                self._ktd_alpha_vis, self._ktd_alpha_td, self._ktd_A_inv,
                self._ktd_chol_ok, self._ktd_sigma_q, self._ktd_td_abs,
                *self.ktd.trunk_state_tensors(),
                *list(self.critic_target.parameters()),
                *self.bng.state_tensors(),
            ]
            # Capture ONE single CUDA graph for the entire 32-step block!
            self._graphs = _capture_hybrid_graphs([self._gfn_blk_32], custom_objs, torch_opts, state_tensors, warmup=3)
            self._replay_window = ReplayWindow(depth=2) if torch.version.hip else None
        else:
            self._graphs = None
            self._replay_window = None

        self._f32_synced = False

    def _ktd_readout_f32_fn(
        self,
        phi_cur: torch.Tensor,
        phi_nxt: torch.Tensor,
        r_rew: torch.Tensor,
        not_done: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-FP32, 100% CUDA-graphable KTD readout step (ZERO cuSOLVER, ZERO .item()).

        Uses cached block-start FP64->FP32 L_vis_inv_f32 & A_inv_f32 (with exact n_td_snap / n_td
        scaling and c-equivariant singularity/NLMS guard).
        """
        args = self.args
        B = phi_cur.shape[1]
        inv_B = 1.0 / float(B)
        hdim = self.ktd.hdim
        fdim = self.ktd.fdim
        b_scale = self.ktd.b_scale
        gamma = float(args.gamma)
        one_m_g = max(1.0 - gamma, 1e-4)
        rho_v = float(args.ktd_rho_vis)
        nis_cap = float(args.ktd_nis_cap)

        b_col = torch.full((2, B, 1), b_scale, device=phi_cur.device, dtype=torch.float32)
        with torch.no_grad():
            F_cur = torch.cat([phi_cur, b_col], dim=-1)
            F_nxt = torch.cat([phi_nxt, b_col], dim=-1)
            r_vec = r_rew.reshape(B)
            nd = not_done.reshape(B)

            R_cur = self._ktd_R_t.clamp_min(1e-20)
            if args.beta_td > 0.0:
                Y_nxt = torch.bmm(F_nxt, self._st_L_vis_inv.mT)
                v_nxt = Y_nxt.square().sum(dim=-1)
                sig_nxt = (R_cur.unsqueeze(-1) * v_nxt).clamp_min(1e-20).sqrt()
            else:
                sig_nxt = torch.zeros(2, B, device=phi_cur.device, dtype=torch.float32)

            w_cur = self._ktd_w
            q_cur = torch.bmm(F_cur, w_cur.unsqueeze(-1)).squeeze(-1)

            # Bellman target & projected-Bellman Jacobian H_bell
            q_nxt_self = torch.bmm(F_nxt, w_cur.unsqueeze(-1)).squeeze(-1)
            q_nxt_min = q_nxt_self.min(dim=0, keepdim=True).values
            lcb_pen = float(args.beta_td) * one_m_g * sig_nxt
            if args.ktd_bellman_mode == "twin_min":
                q_nxt_use = q_nxt_min.expand_as(q_nxt_self) - lcb_pen
                is_min = (q_nxt_self <= q_nxt_min + 1e-6).to(torch.float32)
                H_bell = F_cur - (gamma * nd.unsqueeze(0) * is_min).unsqueeze(-1) * F_nxt
            else:
                twin_pen = float(args.twin_cons_scale) * one_m_g * F.relu(q_nxt_self - q_nxt_min)
                q_nxt_use = q_nxt_self - twin_pen - lcb_pen
                H_bell = F_cur - (gamma * nd).view(1, B, 1) * F_nxt

            y_k = r_vec.view(1, B) + (gamma * nd).view(1, B) * q_nxt_use
            e = y_k - q_cur

            # Unbiased NIS, adaptive forgetting, Huber weights, and R_t update
            Y_pred = torch.bmm(H_bell, self._st_L_vis_inv.mT)
            v_1 = rho_v * Y_pred.square().sum(dim=-1)
            S_pred = R_cur.unsqueeze(-1) * (1.0 + v_1)
            z2 = e.square() / S_pred.clamp_min(1e-20)

            nu_t = z2.clamp_max(nis_cap).mean(dim=-1)
            self._ktd_nu_last.copy_(nu_t)
            b_nu = float(args.ktd_nu_ema)
            self._ktd_nu_ema.mul_(1.0 - b_nu).add_(nu_t, alpha=b_nu)

            boost = float(args.ktd_kappa_nis) * (self._ktd_nu_ema - float(args.ktd_nis_deadzone)).clamp_min(0.0)
            drift_boost = float(args.ktd_kappa_drift) * self.ktd.last_drift.float()
            alpha_v_base = (float(args.ktd_alpha_vis_min) + drift_boost).clamp(
                float(args.ktd_alpha_vis_min), float(args.ktd_alpha_max)
            )
            alpha_v = (alpha_v_base + boost).clamp(float(args.ktd_alpha_vis_min), float(args.ktd_alpha_max))
            alpha_t = (float(args.ktd_alpha_td_min) + boost + drift_boost).clamp(
                float(args.ktd_alpha_td_min), float(args.ktd_alpha_max)
            )
            c_hub = float(args.ktd_huber_c)
            W_b = (c_hub * z2.clamp_min(1e-20).rsqrt()).clamp_max(1.0)

            r_obs = (e.square() / (1.0 + v_1)).clamp_max(nis_cap * R_cur.unsqueeze(-1)).mean(dim=-1)
            b_r = float(args.ktd_r_ema)
            self._ktd_R_t.mul_(1.0 - b_r).add_(r_obs, alpha=b_r).clamp_min_(1e-20)
            self._st_R_t.copy_(self._ktd_R_t)
            self._ktd_alpha_vis.copy_(alpha_v)
            self._ktd_alpha_td.copy_(alpha_t)

            # 1. FP32 M_vis accumulation (capped & inverted in exact FP64 at end of 32-step block)
            av3 = alpha_v.view(2, 1, 1)
            gv3 = (rho_v * float(args.ktd_kappa_vis) * alpha_v_base).expand(2).view(2, 1, 1)
            G_vis = torch.bmm((F_cur * W_b.unsqueeze(-1)).mT, F_cur) * inv_B
            self._ktd_M_vis.mul_(1.0 - av3).add_(self._ktd_eye_f32 * (av3 * rho_v)).add_(G_vis * gv3)

            # 2. FP32 A_td accumulation + cached-inverse readout innovation step
            at3 = alpha_t.view(2, 1, 1)
            G_td = torch.bmm((F_cur * W_b.unsqueeze(-1)).mT, H_bell) * inv_B
            self._ktd_n_td.mul_(1.0 - alpha_t).add_(1.0)
            self._ktd_A_td.mul_(1.0 - at3).add_(G_td)

            rho_p = float(args.ktd_rho_prior)
            g_td = torch.bmm(F_cur.mT, (W_b * e).unsqueeze(-1)) * inv_B
            rhs = g_td - (rho_p * self._ktd_reg_mask_f32 * w_cur).unsqueeze(-1)
            scale_n = (self._ktd_n_td_snap.clamp_min(1.0) / self._ktd_n_td.clamp_min(1.0)).clamp(0.1, 2.0)
            dw = torch.bmm(self._ktd_A_inv, rhs).squeeze(-1) * scale_n.unsqueeze(-1)

            # Strictly c-equivariant singularity guard with zero-sync exact NLMS fallback
            dq_rms = torch.bmm(F_cur, dw.unsqueeze(-1)).squeeze(-1).square().mean(dim=-1).sqrt()
            e_rms = (W_b * e.square()).mean(dim=-1).clamp_min(1e-20).sqrt()
            scale_ref = torch.maximum(e_rms, self._ktd_R_t.clamp_min(1e-20).sqrt())
            max_dq = (2.0 / one_m_g) * scale_ref
            ok_td = torch.isfinite(dw).all(dim=-1) & (dq_rms <= max_dq)
            nlms_scale = 1.0 / (float(fdim) * self._ktd_n_td.clamp_min(1.0))
            dw_safe = g_td.squeeze(-1) * nlms_scale.unsqueeze(-1)
            dw_safe = torch.where(torch.isfinite(dw_safe), dw_safe, torch.zeros_like(dw_safe))
            dw = torch.where(ok_td.unsqueeze(-1), dw, dw_safe)
            self._ktd_w.add_(dw)

            # Commit live FP32 readout weights to critic.q3 in-place
            self.critic.q3.weight.data[:, :, 0].copy_(self._ktd_w[:, :hdim])
            self.critic.q3.bias.data[:, 0, 0].copy_(self._ktd_w[:, hdim] * b_scale)

            # Prepare strictly O(1) c-invariant trunk targets
            q_nxt_post = torch.bmm(F_nxt, self._ktd_w.unsqueeze(-1)).squeeze(-1)
            q_nxt_post_min = q_nxt_post.min(dim=0, keepdim=True).values
            if args.ktd_bellman_mode == "twin_min":
                q_nxt_post_use = q_nxt_post_min.expand_as(q_nxt_post) - lcb_pen
            else:
                twin_pen_post = float(args.twin_cons_scale) * one_m_g * F.relu(q_nxt_post - q_nxt_post_min)
                q_nxt_post_use = q_nxt_post - twin_pen_post - lcb_pen
            y_trunk = r_vec.view(1, B) + (gamma * nd).view(1, B) * q_nxt_post_use

            inv_sqrt_R = self._ktd_R_t.clamp_min(1e-20).rsqrt()
            w_phi_n = self._ktd_w[:, :hdim] * inv_sqrt_R.unsqueeze(-1)
            b_n = self._ktd_w[:, hdim] * b_scale * inv_sqrt_R
            y_n = y_trunk * inv_sqrt_R.unsqueeze(-1)

            if args.ktd_trunk_plast:
                y_var = y_trunk.var(dim=-1).clamp_min(1e-20)
                lr_scale = (self._ktd_R_t / (y_var + self._ktd_R_t)).mean().clamp(0.0, 1.0)
            else:
                lr_scale = torch.ones((), device=phi_cur.device, dtype=torch.float32)

            td_abs = e.abs().transpose(0, 1)
            self._ktd_chol_ok.copy_(ok_td.all().to(torch.float32))
            self._ktd_sigma_q.copy_(sig_nxt.mean())
            self._ktd_td_abs.copy_(td_abs.mean())
            return w_phi_n, b_n, y_n, W_b, lr_scale, q_cur.mean(), td_abs

    def _make_single_block_32_fn(self, bs: int):
        B = self.args.batch_size
        pf = self.args.policy_freq

        def fn():
            self._gfn_blk_pre()
            last_actor_sl = slice((bs - 1) * B, bs * B)
            for i in range(bs):
                sl = slice(i * B, (i + 1) * B)
                x = self._blk_x[sl]
                a = self._blk_a[sl]
                fzs = self._blk_fzs[sl]
                fzsa = self._blk_fzsa[sl]
                xn = self._blk_xn[sl]
                an = self._blk_an[sl]
                fzsn = self._blk_fzsn[sl]
                fzsan = self._blk_fzsan[sl]
                ind = self._blk_ind[sl]

                with torch.no_grad():
                    phi_cur, phi_nxt = self._feat_pair_fn_c(x, a, fzsa, fzs, xn, an, fzsan, fzsn)
                    w_phi_n, b_n, y_n, W_b, lr_scale, q_mean, td_abs = self._ktd_readout_f32_fn_c(
                        phi_cur, phi_nxt, self._blk_r[sl], self._blk_nd[sl]
                    )
                    self.metrics[2].copy_(q_mean)
                    self.metrics[3].copy_(td_abs.mean())

                c_loss, floor_frac = self._trunk_lap_fn_c(
                    ind, x, a, fzsa, fzs, w_phi_n, b_n, y_n, W_b, lr_scale, td_abs
                )
                self.metrics[1].copy_(c_loss)
                self.metrics[4].copy_(floor_frac)

                if (i + 1) % pf == 0:
                    act_loss, jf, wm, gr = self._actor_step_fn_c(x, a, fzs, fzsa)
                    self.metrics[6].copy_(act_loss)
                    if self.args.nonlocal_pull:
                        self.metrics[9].copy_(jf)
                        self.metrics[10].copy_(wm)
                        self.metrics[11].copy_(gr)
                    last_actor_sl = sl

            with torch.no_grad():
                self._curv_x.copy_(self._blk_x[last_actor_sl])
                self._curv_fzs.copy_(self._blk_fzs[last_actor_sl])
            self._curv_part1_fn_c(self._curv_x, self._curv_fzs)

        return fn

    @torch.no_grad()
    def _refresh_ktd_f32_from_f64(self) -> None:
        """Exact FP64 L_vis^{-1} & A_reg^{-1} refresh -> static FP32 block buffers (1x per 32 steps)."""
        ktd = self.ktd
        args = self.args

        L_inv64 = torch.linalg.solve_triangular(ktd.L_vis, ktd._eye, upper=False)
        self._st_L_vis_inv.copy_(L_inv64.float())

        rho_p = float(args.ktd_rho_prior)
        rho_0 = float(getattr(args, "ktd_rho_prior_init", 0.0))
        A_reg = ktd.A_td + (rho_p * ktd.n_td).view(2, 1, 1) * ktd._reg_mat
        if rho_0 > 0.0:
            A_reg = A_reg + rho_0 * ktd._reg_mask_mat
        A_inv64, info = torch.linalg.solve_ex(A_reg, ktd._eye, check_errors=False)
        ok = (info == 0) & torch.isfinite(A_inv64).all(dim=(-2, -1))
        nlms_scale = 1.0 / (float(ktd.fdim) * ktd.n_td.clamp_min(1.0))
        A_fallback = ktd._eye * nlms_scale.view(2, 1, 1)
        A_inv_use = torch.where(ok.view(2, 1, 1), A_inv64, A_fallback)
        self._ktd_A_inv.copy_(A_inv_use.float())

        self._ktd_M_vis.copy_(ktd.M_vis.float())
        self._ktd_A_td.copy_(ktd.A_td.float())
        self._ktd_n_td.copy_(ktd.n_td.float())
        self._ktd_n_td_snap.copy_(ktd.n_td.float().clamp_min(1.0))
        self._ktd_w.copy_(ktd.w.float())
        self._ktd_R_t.copy_(ktd.R_t.float())
        self._st_R_t.copy_(ktd.R_t.float())
        self._ktd_nu_ema.copy_(ktd.nu_ema.float())
        self._ktd_nu_last.copy_(ktd.nu_last.float())
        self._ktd_alpha_vis.copy_(ktd.alpha_vis_last.float())
        self._ktd_alpha_td.copy_(ktd.alpha_td_last.float())
        self._f32_synced = True

    @torch.no_grad()
    def _sync_ktd_f32_to_f64_and_refresh(self, steps_run: int) -> None:
        """Promote 32-step FP32 KTD state -> FP64, enforce spectral cap <= 9500, refresh inverses."""
        ktd = self.ktd
        ktd.M_vis.copy_(self._ktd_M_vis.double())
        ktd.A_td.copy_(self._ktd_A_td.double())
        ktd.n_td.copy_(self._ktd_n_td.double())
        ktd.w.copy_(self._ktd_w.double())
        ktd.R_t.copy_(self._ktd_R_t.double().clamp_min(1e-24))
        ktd.nu_ema.copy_(self._ktd_nu_ema.double())
        ktd.nu_last.copy_(self._ktd_nu_last.double())
        ktd.alpha_vis_last.copy_(self._ktd_alpha_vis.double())
        ktd.alpha_td_last.copy_(self._ktd_alpha_td.double())
        ktd.last_chol_ok.copy_(self._ktd_chol_ok)
        ktd.last_sigma_q.copy_(self._ktd_sigma_q)
        ktd.last_td_abs.copy_(self._ktd_td_abs)
        ktd.step_count += int(steps_run)

        ktd._cap_vis_precision()
        self._refresh_ktd_f32_from_f64()

    def _run_exact_fp64_single_step(self, do_actor: bool) -> None:
        """Exact per-step FP64 KTD path (used for cold-start step < 32 and non-aligned tail steps)."""
        B = self.args.batch_size
        ind, batch = self.replay.sample_graph_safe(B)
        s_raw, a, s_next_raw, r, nd, next_a, has_na = self.replay.split(batch)
        n1, n2 = self._draw_noises(B)
        with torch.no_grad():
            oano, x, a_c, fzs, fzsa, r_v, nd_v, xn, an, fzsn, fzsan, rmax_frac = self._ktd_precompute_fn_c(
                s_raw, a, s_next_raw, r, nd, next_a, has_na, n1, n2
            )
            self.metrics[8].copy_(rmax_frac)
        if self.use_triton_encoder:
            with torch.no_grad():
                self._run_enc_step_triton(oano, 1, log_loss=True)
                self.encoder_opt.advance_step(1)
        else:
            self.encoder_optimizer.zero_grad(set_to_none=False)
            enc_loss = self._encoder_loss_compiled(x, a_c, xn)
            enc_loss.backward()
            self.encoder_optimizer.step()
            self.metrics[0].copy_(enc_loss.detach())

        with torch.no_grad():
            phi_cur, phi_nxt = self._feat_pair_fn_c(x, a_c, fzsa, fzs, xn, an, fzsan, fzsn)
            w_phi_n, b_n, y_n, W_b, lr_scale, q_mean, td_abs = self.ktd.readout_step_from_features(
                phi_cur, phi_nxt, r_v, nd_v, gamma=self.args.gamma
            )
            self.metrics[2].copy_(q_mean)
            self.metrics[3].copy_(td_abs.mean())
            if do_actor:
                self._sync_ktd_vis_inv(full_inv=(self.ktd.step_count <= 4))

        c_loss, floor_frac = self._trunk_lap_fn_c(
            ind, x, a_c, fzsa, fzs, w_phi_n, b_n, y_n, W_b, lr_scale, td_abs
        )
        self.metrics[1].copy_(c_loss)
        self.metrics[4].copy_(floor_frac)
        if do_actor:
            act_loss, jf, wm, gr = self._actor_step_fn_c(x, a_c, fzs, fzsa)
            self.metrics[6].copy_(act_loss)
            if self.args.nonlocal_pull:
                self.metrics[9].copy_(jf)
                self.metrics[10].copy_(wm)
                self.metrics[11].copy_(gr)
            self._curv_x.copy_(x)
            self._curv_fzs.copy_(fzs)
        self._f32_synced = False

    def run_updates(self, num_updates: int) -> None:
        if self.bng.curv_step == 0 and self.replay.size >= self.args.batch_size:
            with torch.no_grad():
                s_raw = self.replay.split(self.replay.sample_graph_safe(self.args.batch_size)[1])[0]
                x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
                f_zs = self.fixed_encoder.zs(x)
            self.bng.update_curvature(x, f_zs, self.critic, self.fixed_encoder, init_tau_if_zero=True)

        remaining = int(num_updates)
        rate = self.args.target_update_rate
        pf = self.args.policy_freq
        bs = self.graph_block_size

        while remaining > 0:
            until_hard = rate - (self.training_steps % rate)
            # Cold-start step < 32 uses exact per-step FP64 KTD; steady-state uses single-graph 32-step FP32 block!
            can_use_fast_block = (
                self.ktd.step_count >= bs
                and bs > 1
                and remaining >= bs
                and until_hard >= bs
                and (self.training_steps % pf == 0)
            )
            if can_use_fast_block:
                if not self._f32_synced:
                    self._refresh_ktd_f32_from_f64()
                self._replay_graph(self._graphs[0]) if self._graphs is not None else self._gfn_blk_32()
                self._sync_ktd_f32_to_f64_and_refresh(bs)
                self.bng.verify_block_lm(self._curv_x, self._eval_lm_probe_batch)
                self.bng.finish_curvature_from_precomp(
                    self._cg_grad_a, self._cg_H_aa, self._cg_u_sub,
                    self._cg_dg1, self._cg_du1, self._cg_dg2, self._cg_du2,
                    tuple(self._cg_A_hats), tuple(self._cg_x_acts_sub),
                    compute_align=(remaining <= bs),
                )
                self.training_steps += bs
                remaining -= bs
            else:
                cold_rem = max(0, bs - self.ktd.step_count)
                n_run = min(remaining, until_hard, cold_rem if cold_rem > 0 else min(bs, remaining))
                n_run = max(1, n_run)
                for _ in range(n_run):
                    self.training_steps += 1
                    do_actor = (self.training_steps % pf == 0)
                    self._run_exact_fp64_single_step(do_actor)
                    if do_actor:
                        self._single_actor_since_curv += 1
                        if self._single_actor_since_curv >= self.args.curv_freq:
                            self._sync_ktd_vis_inv(full_inv=True)
                            self.bng.verify_block_lm(self._curv_x, self._eval_lm_probe_batch)
                            self.bng.update_curvature(self._curv_x, self._curv_fzs, self.critic, self.fixed_encoder)
                            self._single_actor_since_curv = 0
                remaining -= n_run

            if self.training_steps % rate == 0:
                self.hard_update()

    # ------------------------------------------------------------------
    # Nonlinear K_ts-Step Episodic Posterior Thompson & Tracking Methods
    # ------------------------------------------------------------------

    def _sample_epi_replay_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = min(int(self.args.epi_batch_size), max(1, self.replay.size))
        idx = torch.randint(0, max(1, self.replay.size), (n,), device=self.device)
        s_raw, a_rep, *_ = self.replay.split(self.replay.storage.index_select(0, idx))
        with torch.no_grad():
            x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
            f_zs = self.fixed_encoder.zs(x)
            f_zsa_rep = self.fixed_encoder.zsa(f_zs, a_rep)
        return x, a_rep, f_zs, f_zsa_rep

    def _use_stitch_for_env(self, env_idx: int) -> bool:
        return bool(self.args.ts_stitch_replay) and (env_idx >= (self.args.num_envs // 2) + 1)

    def sample_and_solve_env_policy(
        self,
        env_idx: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """On episode reset of env e in 1..E-1: draw fixed dw^(e) and run K_ts nonlinear steps."""
        args = self.args
        s_e = float(self._ts_scales[env_idx])
        r_ep = float(self._ts_radii[env_idx])

        dw_e, rho_ts = sample_empirical_bayes_posterior_delta(
            self.ktd.M_vis, self.ktd.R_t, self.bng.tau_a,
            act_dim=self.act_dim, scale_e=s_e,
            c_prior=args.ts_c_prior, rho_vis_min=args.ktd_rho_vis,
            generator=generator,
        )
        self._dw_ep_gpu[env_idx].copy_(dw_e)
        self._env_has_dw[env_idx] = True

        x, a_rep, f_zs, f_zsa_rep = self._sample_epi_replay_batch()
        use_stitch = self._use_stitch_for_env(env_idx)
        w_stitch = None
        if use_stitch:
            with torch.no_grad():
                a_mu = self.layout.forward_single(x, self.mu.detach(), "proj_box")
            w_stitch, st_frac = compute_lcb_stitch_weights(
                self.critic, self.fixed_encoder, x, a_mu, a_rep, f_zs, f_zsa_rep,
                self._st_L_vis_inv, self._st_R_t, self.bng.tau_a,
                b_scale=args.ktd_b_scale, beta_stitch=args.ts_stitch_beta,
            )
            self._nl_ts_stats["stitch_frac_sum"] += st_frac
            self._nl_ts_stats["n_stitch"] += 1

        w_e, st = optimize_nonlinear_thompson_policy(
            self.layout, self.mu, self.bng, self.critic, self.fixed_encoder,
            x, f_zs, dw_e,
            r_ep=r_ep, k_steps=args.ts_k_steps,
            b_scale=args.ktd_b_scale, lambda_anc=args.ts_lambda_anc,
            da_step_cap=args.ts_da_step, step_quad_cap=args.ts_step_quad_cap,
            w_init=None,
            a_rep=a_rep if use_stitch else None,
            w_stitch=w_stitch,
            lambda_stitch=args.ts_stitch_lambda,
        )
        self._w_ep_gpu[env_idx].copy_(w_e)

        self._nl_ts_stats["n_reset"] += 1
        self._nl_ts_stats["da_rms_sum"] += st["da_rms"]
        self._nl_ts_stats["accepted_sum"] += st["accepted_steps"]
        self._nl_ts_stats["corner_sum"] += st["corner_frac"]
        self._nl_ts_stats["rho_ts_sum"] += float(rho_ts.mean().item())
        return w_e, st

    def track_env_policy(self, env_idx: int) -> tuple[torch.Tensor, dict[str, float]]:
        """Round-robin K_track=2 warm-start tracking of env e on its fixed episodic dw^(e)."""
        args = self.args
        if not self._env_has_dw[env_idx]:
            return self.sample_and_solve_env_policy(env_idx)

        r_ep = float(self._ts_radii[env_idx])
        dw_e = self._dw_ep_gpu[env_idx]
        x, a_rep, f_zs, f_zsa_rep = self._sample_epi_replay_batch()
        use_stitch = self._use_stitch_for_env(env_idx)
        w_stitch = None
        if use_stitch:
            with torch.no_grad():
                a_mu = self.layout.forward_single(x, self.mu.detach(), "proj_box")
            w_stitch, st_frac = compute_lcb_stitch_weights(
                self.critic, self.fixed_encoder, x, a_mu, a_rep, f_zs, f_zsa_rep,
                self._st_L_vis_inv, self._st_R_t, self.bng.tau_a,
                b_scale=args.ktd_b_scale, beta_stitch=args.ts_stitch_beta,
            )
            self._nl_ts_stats["stitch_frac_sum"] += st_frac
            self._nl_ts_stats["n_stitch"] += 1

        w_e, st = optimize_nonlinear_thompson_policy(
            self.layout, self.mu, self.bng, self.critic, self.fixed_encoder,
            x, f_zs, dw_e,
            r_ep=r_ep, k_steps=args.ts_k_track,
            b_scale=args.ktd_b_scale, lambda_anc=args.ts_lambda_anc,
            da_step_cap=args.ts_da_step, step_quad_cap=args.ts_step_quad_cap,
            w_init=self._w_ep_gpu[env_idx],
            reanchor_if_mu_better=True,
            a_rep=a_rep if use_stitch else None,
            w_stitch=w_stitch,
            lambda_stitch=args.ts_stitch_lambda,
        )
        self._w_ep_gpu[env_idx].copy_(w_e)
        self._nl_ts_stats["n_track"] += 1
        self._nl_ts_stats["reanchor_sum"] += st["reanchored"]
        return w_e, st

    @torch.no_grad()
    def eval_initial_state_lcb(self, env_idx: int, s0_raw_np: np.ndarray) -> tuple[float, float, float]:
        """Evaluate (J_0_lcb(w_e), J_0_lcb(mu), tau_a) on initial-state ring buffer S_0_buf."""
        args = self.args
        s0_t = torch.as_tensor(s0_raw_np, device=self.device, dtype=torch.float32)
        x0 = transform_obs_torch(s0_t, self.obs_mean, self.obs_inv_std, args.obs_lift)
        f_zs0 = self.fixed_encoder.zs(x0)
        a_we = self.layout.forward_single(x0, self._w_ep_gpu[env_idx], "proj_box")
        a_mu = self.layout.forward_single(x0, self.mu.detach(), "proj_box")

        lcb_we, *_ = compute_1pass_ktd_actor_objective(
            self.critic, self.fixed_encoder, x0, a_we, f_zs0,
            self._st_L_vis_inv, self._st_R_t,
            b_scale=args.ktd_b_scale, grad_obj="q_min",
            beta_lcb=args.actor_beta_lcb, epi_weight=False, use_amp=False,
        )
        lcb_mu, *_ = compute_1pass_ktd_actor_objective(
            self.critic, self.fixed_encoder, x0, a_mu, f_zs0,
            self._st_L_vis_inv, self._st_R_t,
            b_scale=args.ktd_b_scale, grad_obj="q_min",
            beta_lcb=args.actor_beta_lcb, epi_weight=False, use_amp=False,
        )
        return float(lcb_we.mean().item()), float(lcb_mu.mean().item()), float(self.bng.tau_a.item())

    def teleport_mu(self, w_e: torch.Tensor) -> None:
        """Cleanly teleport mu <- w_e across a basin valley, resetting momentum & curvature."""
        with torch.no_grad():
            w_gpu = w_e.to(device=self.device, dtype=torch.float32)
            self.mu.data.copy_(w_gpu)
            self.actor_target_w.copy_(w_gpu)
            self.bng._m_pad.zero_()
            lam_floor = torch.tensor(float(self.args.lam_init), device=self.device, dtype=torch.float32)
            self.bng.lam_act.copy_(torch.maximum(self.bng.lam_act, lam_floor))
            for l in range(5):
                self.bng.A_ema[l].mul_(0.5)
                self.bng.B_ema[l].mul_(0.5)
            self.bng.curv_step = max(1, self.bng.curv_step // 2)
            self.bng._curv_step_t.fill_(float(self.bng.curv_step))

        if self.replay.size >= self.args.batch_size:
            with torch.no_grad():
                s_raw = self.replay.split(self.replay.sample_graph_safe(self.args.batch_size)[1])[0]
                x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
                f_zs = self.fixed_encoder.zs(x)
            self.bng.update_curvature(x, f_zs, self.critic, self.fixed_encoder)
        else:
            self.bng.sync_damped_factors()

    def pop_epistemic_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        st = self._nl_ts_stats
        if st["n_reset"] > 0:
            n = float(st["n_reset"])
            out["epistemic/da_rms_ep"] = st["da_rms_sum"] / n
            out["epistemic/ts_accepted_steps"] = st["accepted_sum"] / n
            out["epistemic/ts_corner_frac"] = st["corner_sum"] / n
            out["epistemic/rho_ts"] = st["rho_ts_sum"] / n
        if st["n_track"] > 0:
            out["epistemic/track_reanchor_frac"] = st["reanchor_sum"] / float(st["n_track"])
        if st["n_stitch"] > 0:
            out["epistemic/stitch_active_frac"] = st["stitch_frac_sum"] / float(st["n_stitch"])
        self._nl_ts_stats = {
            "n_reset": 0, "n_track": 0, "da_rms_sum": 0.0, "accepted_sum": 0.0,
            "corner_sum": 0.0, "rho_ts_sum": 0.0, "stitch_frac_sum": 0.0,
            "n_stitch": 0, "reanchor_sum": 0.0,
        }
        return out


# ---------------------------------------------------------------------------
# 6. Streaming Trainer
# ---------------------------------------------------------------------------


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for bng_nl_thompson_v1")
    device = torch.device("cuda")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

    stopping, old_handlers = {"signal": None}, {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda s, _f: stopping.__setitem__("signal", s))
        except ValueError:
            pass

    summary: dict = {"run_dir": str(run_dir), "eval_returns": [], "checkpoints": []}
    with ExitStack() as resources:
        resources.callback(writer.close)
        for sig, prev in old_handlers.items():
            resources.callback(signal.signal, sig, prev)

        envs = make_mujoco_vector_env(
            args.env_id, args.num_envs, backend=args.env_backend,
            num_threads=args.env_threads, capture_video=args.capture_video, run_name=run_name,
        )
        eval_envs = make_mujoco_vector_env(
            args.env_id, args.eval_eps, backend=args.env_backend,
            num_threads=min(args.env_threads, max(1, args.eval_eps)), capture_video=False, run_name="",
        )
        resources.callback(envs.close)
        resources.callback(eval_envs.close)
        rollout_step = make_rollout_step(envs)

        raw_obs_shape = tuple(envs.single_observation_space.shape)
        raw_obs_dim, act_dim = int(np.prod(raw_obs_shape)), int(np.prod(envs.single_action_space.shape))
        act_low = np.asarray(envs.single_action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(envs.single_action_space.high, dtype=np.float32).reshape(-1)
        act_mid, act_half = 0.5 * (act_low + act_high), 0.5 * (act_high - act_low)

        obs_norm = TrackingPooledObsNorm(args.num_envs, raw_obs_shape, clip=None)
        agent = NLThompsonKTDAgent(raw_obs_dim, act_dim, args, device)
        host_policy = agent.make_host_policy(args.num_envs)
        host_policy.refresh()
        host_policy.init_episodes(rng)

        s0_buf = InitialStateRingBuffer(args.jump_s0_buf_size, raw_obs_dim)
        jump_mgr = ProbationaryModeJumpManager(
            args.num_envs,
            enabled=args.mode_jump_enabled,
            env0_hist_size=args.jump_env0_hist_size,
            mad_mult=args.jump_mad_mult,
            span_frac=args.jump_span_frac,
            critic_slack=args.jump_critic_slack,
        )

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, raw_obs_shape, device,
            store_transition_observations=True, non_blocking=True,
            fields={"observations": raw_obs_shape, "actions": (act_dim,)},
        )
        resources.callback(transfer.close)

        timer, start_time = PhaseTimer(), time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if args.stagger_phases:
            horizon = episode_horizon(args.env_id)
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm,
                act_fn=lambda _o: np.ascontiguousarray(
                    act_mid + act_half * rng.uniform(-1.0, 1.0, (args.num_envs, act_dim)).astype(np.float32)
                ),
                horizon=horizon, phase_offsets=compute_phase_offsets(args.num_envs, horizon, args.seed),
                seed=args.seed, rew_norm=None,
            )
            next_obs_norm, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_norm, global_step = obs_norm.normalize(raw_obs), 0
            s0_buf.add_batch(obs_norm.raw)

        raw_obs_curr = obs_norm.raw.copy()
        agent.sync_obs_stats(obs_norm)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        ep_policy_steps = np.zeros(args.num_envs, dtype=np.int32)
        ep_total_steps = np.zeros(args.num_envs, dtype=np.int32)
        did_initial_ts_spread = False

        num_iterations = max(0, (args.total_timesteps - global_step) // (args.num_envs * args.num_steps))
        next_eval_step = args.eval_freq if args.eval_freq > 0 else 0
        next_ckpt_step = args.checkpoint_interval if args.checkpoint_interval > 0 else 0
        last_saved_step, last_logged = -1, {}
        train_start_time, train_start_step = time.perf_counter(), global_step
        act_std_t = torch.zeros((), device=device, dtype=torch.float32)
        update_times_ms, rollout_times_ms = [], []

        def _critic_check(env_i: int) -> tuple[float, float, float]:
            if s0_buf.size == 0:
                return 0.0, 0.0, 1.0
            return agent.eval_initial_state_lcb(env_i, s0_buf.get_all())

        for iteration in range(1, num_iterations + 1):
            if stopping["signal"] is not None:
                break
            allow_policy = agent.replay.size >= args.learning_starts
            t_roll0 = time.perf_counter()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    if allow_policy:
                        policy_action = host_policy.act_rollout(
                            lift_obs_np(next_obs_norm, raw_obs_curr, args.obs_lift), rng, args.exploration_noise
                        )
                        ep_policy_steps += 1
                    else:
                        policy_action = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
                    ep_total_steps += 1
                    env_action = np.ascontiguousarray(act_mid + act_half * policy_action, dtype=np.float32)
                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = rollout_step(env_action)
                with timer.span("rollout", use_cuda=False):
                    next_obs_norm, _ = obs_norm.normalize_step(raw_next_obs, terms, truncs, infos)
                    transfer.push(
                        step, raw_reward, terms, truncs,
                        transition_observations=obs_norm.raw_transition,
                        observations=raw_obs_curr, actions=policy_action,
                    )
                    raw_obs_curr[...] = obs_norm.raw
                    global_step += args.num_envs
                    if np.count_nonzero(terms) or np.count_nonzero(truncs):
                        final_infos = infos.get("final_info", ())
                        for idx_i in map(int, np.flatnonzero(np.logical_or(terms, truncs))):
                            # Record fresh reset initial state into S_0_buf
                            s0_buf.add(obs_norm.raw[idx_i])
                            p_steps = int(ep_policy_steps[idx_i])
                            t_steps = max(1, int(ep_total_steps[idx_i]))
                            ep_policy_steps[idx_i] = 0
                            ep_total_steps[idx_i] = 0

                            action_for_env = "normal"
                            if idx_i < len(final_infos) and final_infos[idx_i] and "episode" in final_infos[idx_i]:
                                if suppress[idx_i]:
                                    suppress[idx_i] = False
                                else:
                                    ep_r = float(final_infos[idx_i]["episode"]["r"][0])
                                    writer.add_scalar("charts/episodic_return", ep_r, global_step)
                                    writer.add_scalar(
                                        "charts/episodic_length", int(final_infos[idx_i]["episode"]["l"][0]), global_step
                                    )
                                    if idx_i == 0:
                                        writer.add_scalar("charts/env0_return", ep_r, global_step)
                                        if p_steps >= int(0.8 * t_steps):
                                            jump_mgr.record_env0_return(ep_r)
                                    else:
                                        is_full_policy = (p_steps == t_steps) and agent.can_sample_nl_ts() and bool(agent._env_has_dw[idx_i])
                                        action_for_env = jump_mgr.on_explorer_episode_end(
                                            idx_i, ep_r,
                                            can_jump=is_full_policy,
                                            critic_check_fn=_critic_check,
                                        )

                            if action_for_env == "enter_probation":
                                # Freeze w_ep[idx_i] completely for 1 clean confirmation episode!
                                continue
                            if action_for_env == "teleport":
                                agent.teleport_mu(agent._w_ep_gpu[idx_i])
                                host_policy.refresh()
                            # "normal", "reject_probation", and post-"teleport": resample env idx_i
                            host_policy.on_episode_reset(idx_i, rng)
            roll_ms = (time.perf_counter() - t_roll0) * 1000.0

            t_upd0 = time.perf_counter()
            with timer.span("update"):
                batch = transfer.upload()
                obs_te, actions_te = batch.fields["observations"], batch.fields["actions"]
                s_flat, a_flat = obs_te.reshape(-1, raw_obs_dim), actions_te.reshape(-1, act_dim)
                s_next_flat = batch.transition_observations.reshape(-1, raw_obs_dim)
                r_flat, term_flat = batch.rewards.reshape(-1), batch.terminations.reshape(-1)
                next_a_te, has_next_te = compute_rollout_next_actions(actions_te, batch.terminations, batch.truncations)

                agent.sync_obs_stats(obs_norm)
                if allow_policy:
                    act_std_t = agent.measure_rollout_act_std(obs_te, actions_te)
                prefit_ev = agent.compute_prefit_ev(s_flat, a_flat, s_next_flat, r_flat, term_flat)
                agent.replay.add_batch(
                    s_flat, a_flat, s_next_flat, r_flat, term_flat,
                    next_a_te.reshape(-1, act_dim), has_next_te.reshape(-1),
                )
                did_update = agent.replay.size >= args.learning_starts
                if did_update:
                    agent.run_updates(args.critic_updates_per_rollout)
                    host_policy.refresh()

                    if agent.can_sample_nl_ts() and args.num_envs > 1:
                        if not did_initial_ts_spread:
                            # Spread all 15 explorers across the stratified spectrum on first eligible update
                            for e_init in range(1, args.num_envs):
                                if not jump_mgr.in_probation[e_init] and not agent._env_has_dw[e_init]:
                                    w_e, _ = agent.sample_and_solve_env_policy(e_init)
                                    host_policy.set_env_policy(e_init, w_e)
                            did_initial_ts_spread = True
                        elif args.ts_k_track > 0:
                            # Round-robin K_track=2 warm-start tracking (1 explorer env/rollout, skipping probation!)
                            e_trk = 1 + (iteration % (args.num_envs - 1))
                            if not jump_mgr.in_probation[e_trk]:
                                w_e, _ = agent.track_env_policy(e_trk)
                                host_policy.set_env_policy(e_trk, w_e)
            if did_update:
                update_times_ms.append((time.perf_counter() - t_upd0) * 1000.0)
                rollout_times_ms.append(roll_ms)

            should_log = did_update and (iteration % args.log_interval_rollouts == 0 or iteration == num_iterations)
            should_diag = did_update and (
                iteration % args.diag_interval_rollouts == 0
                or iteration == num_iterations
                or "critic/h2_eff_rank" not in last_logged
            )
            if should_log or should_diag:
                bm = agent.bng.metrics
                mt = {
                    "critic/encoder_loss": agent.metrics[0],
                    "critic/loss": agent.metrics[1],
                    "critic/q_mean": agent.metrics[2],
                    "critic/absolute_td": agent.metrics[3],
                    "critic/priority_floor_fraction": agent.metrics[4],
                    "actor/loss": agent.metrics[6],
                    "critic/prefit_ev": prefit_ev,
                    "bng/tau_a": agent.bng.tau_a,
                    "bng/act_std": act_std_t,
                    "bng/hessian_align": bm[0],
                    "bng/quad_norm": bm[1],
                    "bng/lm_lam": agent.bng.lam_act,
                    "bng/lm_rho": bm[2],
                    "bng/alpha_eff": bm[3],
                    "bng/da_rms_step": bm[4],
                    "bng/reject_frac": bm[5],
                    "bng/delta_q_actual": bm[6],
                    "bng/delta_m_pred": bm[7],
                    "bng/max_cond": agent.bng.compute_max_cond(),
                    "bng/l_eff": bm[9],
                    "bng/actor_sigma_q": agent.actor_sigma_q,
                    "bng/actor_w_eff": agent.actor_w_eff,
                }
                if args.traj_max_backup:
                    mt["leap/replay_max_frac"] = agent.metrics[8]
                if should_diag:
                    mt.update(agent.compute_diagnostics())
                gathered = gather_metrics(mt)
                for k, v in gathered.items():
                    if k != "critic/prefit_ev" and not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)
                for ek, ev in agent.pop_epistemic_metrics().items():
                    writer.add_scalar(ek, ev, global_step)
                    gathered[ek] = ev
                for jk, jv in jump_mgr.metrics().items():
                    writer.add_scalar(jk, jv, global_step)
                    gathered[jk] = jv
                last_logged.update(gathered)
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("training/replay_size", agent.replay.size, global_step)
                writer.add_scalar("training/updates", agent.training_steps, global_step)
                for phase_name, st in timer.summary().items():
                    writer.add_scalar(f"timing/{phase_name}_s", st["total_s"], global_step)
                timer.reset()

            if args.eval_freq > 0 and global_step >= next_eval_step:
                with timer.span("eval", use_cuda=False):
                    em = evaluate_with_q_telemetry(
                        agent, host_policy, obs_norm, eval_envs, args.obs_lift,
                        act_mid, act_half, eval_seed=args.seed + 1000, gamma=args.gamma,
                    )
                for k, v in em.items():
                    writer.add_scalar(k, v, global_step)
                summary["eval_returns"].append((global_step, em["eval/episodic_return"], em["eval/episodic_length"]))
                summary["last_eval"] = em
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                print(
                    f"[bng_nl_ts|K={args.ts_k_steps}|trk={args.ts_k_track}] "
                    f"step={global_step} eval_ret={em['eval/episodic_return']:.1f} "
                    f"overest={em['eval/q_overest_ratio']:.3f} SPS={int(sps)} "
                    f"lam={last_logged.get('bng/lm_lam', 0.0):.2e} rho={last_logged.get('bng/lm_rho', 0.0):.2f} "
                    f"da_ep={last_logged.get('epistemic/da_rms_ep', 0.0):.3f} "
                    f"act_std={last_logged.get('bng/act_std', 0.0):.3f} "
                    f"jumps={int(jump_mgr.mode_jumps)} prob={int(jump_mgr.probation_starts)}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

            if args.save_model and (
                (args.checkpoint_interval > 0 and global_step >= next_ckpt_step) or stopping["signal"] is not None
            ):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                summary["checkpoints"].append(
                    str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, iteration), tag))
                )
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        if args.save_model and global_step != last_saved_step:
            tag = "signal" if stopping["signal"] is not None else "final"
            summary["checkpoints"].append(
                str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, num_iterations), tag))
            )

        med_upd = float(np.median(update_times_ms)) if update_times_ms else 0.0
        med_roll = float(np.median(rollout_times_ms)) if rollout_times_ms else 0.0
        summary.update(
            global_step=global_step,
            training_steps=agent.training_steps,
            replay_size=agent.replay.size,
            last_logged=last_logged,
            update_ms_per_rollout=med_upd,
            rollout_ms_per_rollout=med_roll,
            total_ms_per_rollout=med_upd + med_roll,
            sps=(global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6),
            agent=agent,
            host_policy=host_policy,
            jump_mgr=jump_mgr,
        )
    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
