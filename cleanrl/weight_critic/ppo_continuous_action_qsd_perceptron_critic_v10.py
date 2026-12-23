# QSD Bayesian Per-Weight Readout v10:
# Exact IEEE-FP32 KL/Hindsight Fidelity + Pure Weight-Sampled Factored Precision-Allocation Readout +
# Std-Scaled Helmert Posterior Bank + Full-B K-FAC / 66x66 Block-Cholesky PCG.
#
# Root-cause fix over v9 (which already hit 13,944 det / 13,628 live at 2M-3.2M on HalfCheetah-v4):
# 1. Eliminates v8/v9's silent TF32 forward_law mismatch bug:
#    - In v8/v9, m_old/v_old were computed inside exact_fp32_matmul() (IEEE FP32) while eval_cand_law_kl
#      and phi_half ran outside it (TF32 10-bit mantissa -> ~0.005 error in m -> KL(0) = 0.02..0.20 when
#      ||W2||=50..100 and v_sd=0.02!). That constant KL_tf32 floor inflated e_half/e_full, flipped
#      HindsightTrust curvature B negative (-1.44 / -3.86), dropped 131+ probes, pinned kl_radius=0.500
#      forever, and blew W2 -> 113 and beh_kl -> 188.
#    - v10 evaluates ALL KL / bisection / phi_half forward_law calls under exact_fp32_matmul(), ensuring
#      KL(phi_old || phi_old) === 0.0 bit-for-bit, e_full / e_half ~ 4.00, and true HindsightTrust
#      contraction (0.50 -> 0.08 -> 0.02) just like qsd_fast_ens_v6 (16.2k).
# 2. Strict KL-budget guard + exact quadratic step-shrink bracketing (matching qsd_fast_ens_speed_v1):
#    - Never accepts a trial with kl_j > kl_budget * 1.005; shrinks overshoot by min(0.5, 0.9*sqrt(budget/kl)).
# 3. Full HindsightTrust probe telemetry (e_full/e_half ratio, z1, z2, g_half, dropped_probes) + clean
#    ablations over structural floor rho_min and frozen vs learned per-weight allocation theta_r.
#
# Hypothesis: eliminating the TF32 KL floor unlocks genuine HindsightTrust contraction, keeps W2, v_sd,
# and beh_kl in the healthy qsd_fast_ens_v6 regime (std~0.04-0.06, beh_kl~2-5, eps->0.02), and lifts
# pure weight-sampled 64x64 state-only HalfCheetah-v4 from 13.9k straight into 15k-17k+ SOTA.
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

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v3 import (
    TrackingPooledObsNorm,
    compute_mc_returns_np,
    make_training_env,
    raw_transition_observations,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import (
    exact_fp32_matmul,
    probe_trust_step,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v8 import (
    SimpleRecencyLAPBufferV8,
    exact_behavior_kl_from_mean_fp64,
    exact_joint_sphere_kl_fp64,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v9 import (
    Args as V9Args,
    BayesianReadoutAgentV9,
    BayesianReadoutRolloutEngineV9,
    JointBayesianFisherOperatorV9,
    PureSALECriticTrainerV9,
    _fvp_core_v9,
    squash_torch,
)

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
ERF_SCALE = math.sqrt(math.pi) * 0.5


@dataclass
class Args(V9Args):
    exp_name: str = os.path.basename(__file__)[:-3]
    rho_min: float = 0.15
    """structural bias-variance floor inside S_j(x) = rho_min + (1-rho_min)*sum alpha_k (h_k^2/e_k)"""
    actor_kl_margin: float = 1e-6
    actor_grad_chunk_size: int = 4096
    """state chunk size for leaf-accumulated critic backward (cuts VRAM from 5.5G -> ~1.8G with exact grad parity)"""


class ExactQSDHindsightTrustV10:
    """Exact qsd_fast_ens_v6 Kalman/EM HindsightTrust with full probe telemetry (z1, z2, ef/eh)."""

    def __init__(self, args: Args):
        self.args = args
        self.adapt = bool(args.trust_adapt)
        self.epsilon = float(args.actor_kl_target)
        self.radius = float(args.actor_kl_target)
        self.probes = ([], [], [], [])
        self.kf_state = None
        self.pending = None
        self.ratio_ema = 0.0
        self.ratio_weight = 0.0
        self.a2_ema = 0.0
        self.a2_weight = 0.0
        self.slope = 1.0
        self.pess_updates = 0
        self.dropped_probes = 0
        self.share_ema = None
        self.ccal_num = 0.0
        self.ccal_den = 0.0
        self.ccal_raw = 1.0
        self.last_z1 = 1.0
        self.last_z2 = 1.0
        self.last_a = 1.0
        self.last_b = 0.5
        self.last_g_real = 0.0
        self.last_g_half = 0.0
        self.last_g_hat = 0.0
        self.last_e_full = 0.0
        self.last_e_half = 0.0
        self.last_kl_ratio = 4.0

    @property
    def c_cal(self) -> float:
        if self.pess_updates < self.args.ccal_warmup_updates:
            return 1.0
        return min(max(self.ccal_raw, 0.0), self.args.ccal_max)

    def pessimism(self) -> tuple[float, float]:
        if self.pess_updates < 2 or self.ratio_weight <= 0.0:
            return 0.0, 0.0
        ratio = self.ratio_ema / self.ratio_weight
        beta = max(0.0, 1.0 - self.slope) / max(ratio, 1e-6) if ratio > 0.0 else 0.0
        return min(beta, self.args.pess_beta_max), 1.0

    @torch.no_grad()
    def record(
        self,
        raw_obs: torch.Tensor,
        old_mv: tuple[torch.Tensor, torch.Tensor],
        half_mv: tuple[torch.Tensor, torch.Tensor],
        new_mv: tuple[torch.Tensor, torch.Tensor],
        e_half: float,
        e_full: float,
        joint_div: float,
        g_hat: float,
        eps_probe: torch.Tensor,
        predicted_heads: torch.Tensor,
    ):
        if not (math.isfinite(g_hat) and g_hat > 0.0 and math.isfinite(e_full) and e_full > 1.5 * e_half > 0.0):
            self.dropped_probes += 1
            return
        self.last_e_full = float(e_full)
        self.last_e_half = float(e_half)
        self.last_kl_ratio = float(e_full) / max(float(e_half), 1e-30)
        self.pending = (
            raw_obs.detach().clone(),
            (old_mv[0].detach().clone(), old_mv[1].detach().clone()),
            (half_mv[0].detach().clone(), half_mv[1].detach().clone()),
            (new_mv[0].detach().clone(), new_mv[1].detach().clone()),
            float(e_half),
            float(e_full),
            float(joint_div),
            float(g_hat),
            eps_probe.detach().clone(),
            predicted_heads.detach().clone(),
        )

    @torch.no_grad()
    def update(self, eval_mv_heads_fn, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        if self.pending is None:
            return
        raw_obs, old_mv, half_mv, new_mv, e_half, e_full, joint_div, g_hat, eps_probe, predicted_heads = self.pending
        self.pending = None

        x = ((raw_obs - obs_mean) / obs_std).clamp(-10.0, 10.0)
        q_old = eval_mv_heads_fn(x, old_mv[0], old_mv[1], eps_probe)
        q_half = eval_mv_heads_fn(x, half_mv[0], half_mv[1], eps_probe)
        q_new = eval_mv_heads_fn(x, new_mv[0], new_mv[1], eps_probe)

        d_half = q_half - q_old  # (K, N_val)
        d_full = q_new - q_old  # (K, N_val)
        g_half = float(d_half.mean())
        g_full = float(d_full.mean())
        sigma_delta = float(d_full.double().var(dim=0, unbiased=True).mean().sqrt())
        delta = predicted_heads.double().mean(dim=0) - d_full.double().mean(dim=0)
        ccal_num = float((delta - delta.mean()).square().mean().sqrt())
        ccal_den = float(predicted_heads.double().var(dim=0, unbiased=True).mean().sqrt())

        if not (math.isfinite(g_half) and math.isfinite(g_full) and math.isfinite(sigma_delta)):
            self.dropped_probes += 1
            return

        r1, rh = math.sqrt(e_full), math.sqrt(e_half)
        z1 = g_full / g_hat
        z2 = (r1 / rh) * (g_half / g_hat)
        for hist, val in zip(self.probes, (z1, z2, r1, rh)):
            hist.append(val)

        state = {} if self.kf_state is None else self.kf_state
        state["eps"] = self.epsilon
        target, self.kf_state = probe_trust_step(
            *map(np.asarray, self.probes),
            state,
            eps_min=self.args.trust_min_kl,
            eps_max=self.args.trust_max_kl,
            growth=self.args.trust_growth,
            eps_init=self.args.actor_kl_target,
        )

        decay = self.args.trust_ema
        share = e_full / joint_div if (self.args.indexed and joint_div > 0.0 and math.isfinite(joint_div)) else 1.0
        share = min(1.0, max(0.0, share))
        self.share_ema = share if self.share_ema is None else decay * self.share_ema + (1.0 - decay) * share
        if self.adapt:
            self.epsilon = float(target)
            self.radius = min(max(self.epsilon / max(self.share_ema, 0.25), self.args.trust_min_kl), self.args.trust_max_kl)

        a_t = g_hat / max(r1, 1e-8)
        if math.isfinite(ccal_num) and math.isfinite(ccal_den) and a_t > 1e-8:
            self.ccal_num = decay * self.ccal_num + (1.0 - decay) * (ccal_num / a_t)
            self.ccal_den = decay * self.ccal_den + (1.0 - decay) * (ccal_den / a_t)
            if self.ccal_den > 1e-12:
                self.ccal_raw = self.ccal_num / self.ccal_den

        a_two_point = (r1 * z2 - rh * z1) / max(r1 - rh, 1e-8)
        self.a2_ema = decay * self.a2_ema + (1.0 - decay) * a_two_point
        self.a2_weight = decay * self.a2_weight + (1.0 - decay)
        self.slope = float(self.kf_state["mu"][0]) if self.adapt else (self.a2_ema / self.a2_weight)

        ratio = sigma_delta / g_hat
        if math.isfinite(ratio):
            self.ratio_ema = decay * self.ratio_ema + (1.0 - decay) * ratio
            self.ratio_weight = decay * self.ratio_weight + (1.0 - decay)

        self.pess_updates += 1
        self.last_z1 = z1
        self.last_z2 = z2
        self.last_a = self.slope
        self.last_b = float(self.kf_state["mu"][1])
        self.last_g_real = g_full
        self.last_g_half = g_half
        self.last_g_hat = g_hat


class BayesianReadoutActorTrainerV10:
    """Exact IEEE-FP32 KL/Hindsight Actor Trainer with Compiled Zero-Sync Full-B K-FAC PCG."""

    def __init__(self, agent: BayesianReadoutAgentV9, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.layout = agent.layout
        self.inv_sqrt_km1 = 1.0 / math.sqrt(float(self.layout.k_orth))
        self._compiled_fvp = graph_compile(_fvp_core_v9) if args.compile else _fvp_core_v9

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

    def _compute_double_antithetic_grad(
        self,
        x: torch.Tensor,
        phi: torch.Tensor,
        terms: tuple[torch.Tensor, ...],
        c_cal: float,
    ) -> torch.Tensor:
        """Exact chunked leaf-accumulated pathwise gradient (1 draw x 1 chunk in memory -> ~3x lower VRAM)."""
        args = self.args
        agent = self.agent
        lay = self.layout
        n = x.shape[0]
        adim = lay.action_dim
        k_orth = lay.k_orth
        chunk_sz = max(1, min(n, args.actor_grad_chunk_size))

        phi_var = phi.detach().clone().requires_grad_(True)
        with exact_fp32_matmul():
            m0_full, v_full, d_full, *_ = agent.forward_law(x, phi_var)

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

            # 1. Mean head (z = 0) draws: differentiate 1 draw at a time into (m0_c, v_c)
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

            # 2. Double-antithetic (+z_i, -z_i) with shared +-eps draws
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
        hindsight: ExactQSDHindsightTrustV10,
        *,
        record_hindsight: bool,
    ) -> dict[str, torch.Tensor]:
        args = self.args
        agent = self.agent
        lay = self.layout
        obs_mean, obs_std = critic_trainer.obs_mean, critic_trainer.obs_std

        kl_budget = hindsight.radius
        kl_limit = max(1e-8, kl_budget - args.actor_kl_margin)
        c_cal = hindsight.c_cal

        raw_obs = buffer.current_rollout_raw_obs()
        n0 = raw_obs.shape[0]
        x = ((raw_obs - obs_mean) / obs_std).clamp(-10.0, 10.0)
        phi_old = agent.phi.clone()

        val_n = min(n0, args.actor_val_states)
        stride = max(1, n0 // val_n)
        val_idx = torch.arange(0, n0, stride, device=self.device)[:val_n]
        x_val = x.index_select(0, val_idx)
        raw_obs_val = raw_obs.index_select(0, val_idx)

        frozen_params = list(agent.critic.parameters()) + list(agent.fixed_encoder.parameters())
        prev_req = [p.requires_grad for p in frozen_params]
        for p in frozen_params:
            p.requires_grad_(False)

        try:
            terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
            val_terms = tuple(t.index_select(t.dim() - 2, val_idx).contiguous() for t in terms)

            g_phi = self._compute_double_antithetic_grad(x, phi_old, terms, c_cal)
            raw_grad_norm = float(g_phi.norm())
            if args.max_grad_norm > 0.0 and raw_grad_norm > args.max_grad_norm:
                g_phi = g_phi * (args.max_grad_norm / (raw_grad_norm + 1e-6))

            op = JointBayesianFisherOperatorV9(
                agent,
                x,
                phi_old,
                damp=args.actor_fisher_damping,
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
                eta_quad = math.sqrt(kl_limit / kl_quad) if (kl_quad > 1e-18 and lin_gain > 0.0) else 0.0
                d_phi = d_phi64.float()

                # m_old, v_old, d_old were computed in IEEE FP32 (exact_fp32_matmul); ALL candidate and
                # phi_half forward_law evaluations MUST use exact_fp32_matmul() so KL(0) === 0.0 bit-for-bit!
                m_old, v_old, d_old = op.m_out, op.v_out, op.d_orth

                def eval_cand_law_kl(eta_val: float):
                    phi_c = phi_old + eta_val * d_phi
                    with exact_fp32_matmul():
                        m_c, v_c, d_c, *_ = agent.forward_law(x, phi_c)
                    kl_j, kl_m, kl_d = exact_joint_sphere_kl_fp64(m_old, v_old, d_old, m_c, v_c, d_c, lay.k_orth)
                    return phi_c, m_c, v_c, d_c, float(kl_j), float(kl_m), float(kl_d)

                # Exact qsd_fast_ens_speed_v1 KL bracketing + 8-step bisection (strictly <= kl_limit)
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
                        if math.isfinite(kl_p) and kl_p > 0.0:
                            proposed *= min(0.9, math.sqrt(kl_limit / kl_p))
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
                best_phi = phi_old
                best_m, best_v, best_d = m_old, v_old, d_old
                best_kl_j, best_kl_m, best_kl_d = 0.0, 0.0, 0.0
                best_diff_heads = None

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
                            best_diff_heads = cand_heads - base_heads
                            break

                agent.phi.copy_(best_phi)

                if record_hindsight and accepted_alpha > 0.0 and best_diff_heads is not None and accepted_gain > 0.0:
                    phi_half = 0.5 * (phi_old + best_phi)
                    with exact_fp32_matmul():
                        m_h_val, v_h_val, *_ = agent.forward_law(x_val, phi_half)
                    best_m_val = best_m.index_select(0, val_idx)
                    best_v_val = best_v.index_select(0, val_idx)
                    _, kl_m_half_val, _ = exact_joint_sphere_kl_fp64(
                        m_old_val, v_old_val, None, m_h_val, v_h_val, None, lay.k_orth
                    )
                    _, kl_m_full_val, _ = exact_joint_sphere_kl_fp64(
                        m_old_val, v_old_val, None, best_m_val, best_v_val, None, lay.k_orth
                    )
                    hindsight.record(
                        raw_obs_val,
                        (m_old_val, v_old_val),
                        (m_h_val, v_h_val),
                        (best_m_val, best_v_val),
                        float(kl_m_half_val),
                        float(kl_m_full_val),
                        best_kl_j,
                        accepted_gain,
                        eps_val,
                        best_diff_heads,
                    )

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
                p_n, _, sigma0_n, alpha_n, _ = agent.variance_weights(tp_n, tr_n)
                v_cv = (best_v.std(dim=0) / best_v.mean(dim=0).clamp_min(1e-12)).mean()
                S_new = best_v / sigma0_n.square().unsqueeze(0).clamp_min(1e-12)
                m_abs = best_m.abs()
                m_p95 = torch.quantile(m_abs.reshape(-1), 0.95)
                sat99_frac = (squash_torch(best_m, args.squash).abs() > 0.99).float().mean()
        finally:
            for p, r in zip(frozen_params, prev_req):
                p.requires_grad_(r)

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
            "actor/da_rms": da_rms,
            "actor/pcg_iters": torch.tensor(float(pcg_iters), dtype=torch.float32, device=self.device),
            "actor/pcg_res": torch.tensor(pcg_res, dtype=torch.float32, device=self.device),
            "actor/action_std_induced": action_std_induced,
            "policy/behavior_kl_from_mean": beh_kl.float(),
            "policy/v_sqrt_mean": best_v.sqrt().mean(),
            "policy/v_sqrt_min": best_v.sqrt().min(),
            "policy/v_sqrt_max": best_v.sqrt().max(),
            "policy/v_cv": v_cv,
            "policy/p_mean": p_n.mean(),
            "policy/S_mean": S_new.mean(),
            "policy/S_min": S_new.min(),
            "policy/alpha_bias_mean": alpha_n[:, -1].mean(),
            "policy/alpha_max_mean": alpha_n.max(dim=-1).values.mean(),
            "policy/m_p95": m_p95,
            "policy/m_max": m_abs.max(),
            "policy/sat99_frac": sat99_frac,
            "policy/w1_norm": w1_n.norm(),
            "policy/w2_norm": w2_n.norm(),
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
    agent: BayesianReadoutAgentV9,
    obs_norm: TrackingPooledObsNorm,
    reason: str,
):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "version": 10,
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
        raise ValueError("qsd_perceptron_critic_v10 requires CUDA")
    if not (0.0 <= args.trace_lambda <= 1.0):
        raise ValueError("trace_lambda must lie in [0, 1]")
    if not (0.0 < args.rho_min < 1.0):
        raise ValueError("rho_min must lie in (0, 1)")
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
            raise ValueError("qsd_perceptron_critic_v10 expects flat observations")

        agent = BayesianReadoutAgentV9(envs, args, device)
        rollout_engine = BayesianReadoutRolloutEngineV9(agent, args, device)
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
        actor_trainer = BayesianReadoutActorTrainerV10(agent, args, device)
        hindsight = ExactQSDHindsightTrustV10(args)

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
            f"initialized QSD BayesianReadout v10: P={agent.layout.param_dim}, indexed={args.indexed}, "
            f"squash={args.squash}, rho_min={args.rho_min}, damp={args.actor_fisher_damping}, "
            f"num_steps={args.num_steps}, hist={args.history_span}, critic_upd={args.critic_updates_per_rollout}, "
            f"trust_adapt={args.trust_adapt}, freeze_tr={args.freeze_theta_r}",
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
                    f"ef/eh={scalars.get('hindsight/kl_ratio', 4.0):.2f} drop={scalars.get('hindsight/dropped_probes', 0.0):.0f} "
                    f"beh_kl={scalars.get('policy/behavior_kl_from_mean', 0.0):.2f} "
                    f"pcg={scalars.get('actor/pcg_iters', 0.0):.0f}({scalars.get('actor/pcg_res', 0.0):.1e}) "
                    f"v_sd={scalars.get('policy/v_sqrt_mean', 0.0):.3f}(cv={scalars.get('policy/v_cv', 0.0):.2f}) "
                    f"astd={scalars.get('actor/action_std_induced', 0.0):.3f} da={scalars.get('actor/da_rms', 0.0):.4f} "
                    f"w1={scalars.get('policy/w1_norm', 0.0):.1f} w2={scalars.get('policy/w2_norm', 0.0):.1f} "
                    f"td={scalars['critic/absolute_td']:.2f} B={scalars.get('hindsight/b_last', 0.5):.2f} "
                    f"beta={scalars.get('hindsight/pess_beta', 0.0):.2f} ccal={scalars.get('hindsight/c_cal', 1.0):.2f}",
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
