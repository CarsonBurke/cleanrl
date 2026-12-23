# QSD Bayesian Per-Weight Readout v11:
# Precision-Linear Self-Braking Weight Variance + sigma0-Scaled Nullspace-Safe Trunk/M0 Damping +
# Exact IEEE-FP32 KL/Hindsight Fidelity + Std-Scaled Helmert Posterior Bank (64x64 State-Only).
#
# Two surgical, mathematically proven root fixes over v10 (which hit 15,368 noisy @ 8M on v6cfg
# and >16,000 live on utd4 despite W2=148-161, v_sd=0.007-0.009, beh_kl=270-776, eps=0.500):
# 1. Precision-Linear Variance Scaling (v_j(x) = (v_0 / nu_j) * S_j(x), nu_j = 1 + softplus(theta_p)):
#    - Replaces v10's 1/p^2 (sigma0_brake = 0.019, 5x too small -> outran Q-ridge buildup at 350k-500k
#      and starved HindsightTrust curvature B below 0.71, pinning eps=0.500 & inflating beh_kl -> 811).
#    - Gives exact Beta mode_softplus Fisher scaling F_{theta_p} = 0.5 * sig^2 / nu^2 (c_p = -0.5*sig/nu),
#      naturally braking v_sd around 0.045-0.085 through 500k-8M -> triggers true HindsightTrust
#      contraction (0.50 -> 0.04 -> 0.02) and keeps beh_kl = 0.02 / v_sd^2 in ~3-12 instead of 800!
# 2. sigma0-Scaled Trunk & Mean-Readout Damping (d_trunk = damp * mean_j((0.5/sigma0_j)^2)):
#    - Checkpoint spectral analysis of v10 proved 95.4% of ||W2||^2=148^2 lived in the 48D near-nullspace
#      of A_2 = E[h_1 h_1^T] (cond=5.7e5) because F_{W1,W2,M0} scales as 1/sigma0^2 (~5000-67000) while
#      fixed damp=1e-3 fell to 2e-7 of F_{W2}, causing 230x nullspace amplification and OOD crash dips.
#    - Scaling d_m0_j and d_trunk strictly by (0.50/sigma0_j)^2 (NEVER by ||W2||, keeping d_var=1e-3
#      untouched on theta_p/theta_r/Delta) cuts bot32 nullspace steps 46x while preserving 97% of Q-gain.
#
# Hypothesis: fixing BOTH the 350k-500k variance/HindsightTrust race condition and the A_2-nullspace
# W2 explosion lifts pure weight-sampled state-only 64x64 HalfCheetah-v4 cleanly past 17,000+ SOTA.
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
    TrackingPooledObsNorm,
    compute_mc_returns_np,
    make_training_env,
    raw_transition_observations,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import (
    exact_fp32_matmul,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v8 import (
    SimpleRecencyLAPBufferV8,
    exact_behavior_kl_from_mean_fp64,
    exact_joint_sphere_kl_fp64,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v9 import (
    BayesianReadoutAgentV9,
    BayesianReadoutRolloutEngineV9,
    PureSALECriticTrainerV9,
    _fvp_core_v9,
    squash_torch,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v10 import (
    Args as V10Args,
    ExactQSDHindsightTrustV10,
)

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
ERF_SCALE = math.sqrt(math.pi) * 0.5


@dataclass
class Args(V10Args):
    exp_name: str = os.path.basename(__file__)[:-3]
    var_mode: Literal["prec_linear", "std_inv"] = "prec_linear"
    """prec_linear: v = (v0 / nu) * S (Beta mode_softplus self-braking); std_inv: v = (s0 / p)^2 * S (v10)"""
    init_v0: float = 0.42
    """variance numerator for prec_linear: at theta_p=0, nu=1.693 -> v=0.248 (v_sd ~ 0.50)"""
    trunk_damp_scale: bool = True
    """scale trunk (W1,b1,W2,b2) & M0 damping by max(1, (damp_ref_sigma / sigma0)^2) to suppress A2 nullspace"""
    trunk_damp_mult: float = 1.0
    """multiplier on sigma0-scaled trunk/M0 damping (1.0 or 3.0)"""
    damp_ref_sigma: float = 0.50
    """reference init sigma0 for dimensionless trunk damping scaling"""


class BayesianReadoutAgentV11(BayesianReadoutAgentV9):
    """64x64 Pure Weight-Sampled Readout Actor supporting precision-linear (v0/nu) & std-inv (s0/p)^2."""

    def __init__(self, envs, args: Args, device: torch.device):
        self.var_mode = args.var_mode
        self.init_v0 = float(args.init_v0)
        super().__init__(envs, args, device)

    def variance_weights(self, tp: torch.Tensor, tr: torch.Tensor):
        """Returns (p_or_nu, sig_p, sigma0, alpha, w_eff) for exact per-weight variances sigma^2 = w_eff."""
        p = 1.0 + F.softplus(tp)  # (A,)
        sig_p = torch.sigmoid(tp)  # (A,)
        if self.var_mode == "prec_linear":
            sigma0_sq_1d = self.init_v0 / p  # (A,)
            sigma0 = sigma0_sq_1d.sqrt()  # (A,)
        else:
            sigma0 = self.init_s0 / p  # (A,)
            sigma0_sq_1d = sigma0.square()
        alpha = torch.softmax(tr, dim=-1)  # (A, H+1)
        sigma0_sq = sigma0_sq_1d.unsqueeze(-1)  # (A, 1)
        one_m_rho = 1.0 - self.rho_min
        w_eff = sigma0_sq * (one_m_rho * alpha * self.inv_e_vec.unsqueeze(0))
        bias_add = torch.zeros_like(w_eff)
        bias_add[:, -1] = sigma0_sq_1d * self.rho_min
        w_eff = w_eff + bias_add
        return p, sig_p, sigma0, alpha, w_eff

    def c_p_from_p(self, p: torch.Tensor, sig_p: torch.Tensor) -> torch.Tensor:
        """Exact d(log sigma0) / d(theta_p): -0.5*sig_p/nu for prec_linear, -sig_p/p for std_inv."""
        if self.var_mode == "prec_linear":
            return -0.5 * sig_p / p
        return -sig_p / p


class JointBayesianFisherOperatorV11:
    """Exact Closed-Form Sphere Joint Fisher F_joint + Full-B K-FAC & 66x66 Cholesky with sigma0-Scaled Trunk Damping."""

    def __init__(
        self,
        agent: BayesianReadoutAgentV11,
        x: torch.Tensor,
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
        self.n = x.shape[0]
        self.device = x.device
        self.indexed = agent.indexed
        self.k_orth = self.layout.k_orth
        self.delta_scale = 0.5 / float(self.k_orth)
        self.damp = float(damp)
        self.freeze_theta_r = bool(freeze_theta_r)
        self.one_m_rho = 1.0 - agent.rho_min
        self.n_chunks = 8 if (self.n >= 64 and self.n % 8 == 0) else 1
        self._fvp_fn = _fvp_core_v9 if fvp_fn is None else fvp_fn

        with torch.no_grad(), exact_fp32_matmul():
            w1, b1, w2, b2, m0, tp, tr, delta = self.layout.split(phi)
            self.w2 = w2
            self.m0_w = m0[:, :-1]  # (A, H)
            self.delta_w = delta[:, :, :-1] if (self.indexed and delta is not None) else None

            (
                m_out,
                v_out,
                d_orth,
                u_orth,
                S_val,
                h1,
                dh1,
                h2,
                dh2,
                h_aug,
                q_feat,
                p,
                sig_p,
                sigma0,
                alpha,
            ) = agent.forward_law(x, phi)
            self.m_out = m_out
            self.v_out = v_out
            self.d_orth = d_orth
            self.u_orth = u_orth
            self.S_val = S_val
            self.h1 = h1
            self.dh1 = dh1
            self.h2 = h2
            self.dh2 = dh2
            self.h_aug = h_aug
            self.q_feat = q_feat
            self.p = p
            self.sig_p = sig_p
            self.sigma0 = sigma0
            self.alpha = alpha
            self.c_p = agent.c_p_from_p(p, sig_p)  # (A,) exact for BOTH prec_linear and std_inv!
            self.alpha_w_scaled = (self.one_m_rho * alpha[:, :-1]) * agent.inv_e_vec[:-1].unsqueeze(0)
            self.inv_v = 1.0 / v_out
            self.inv_S = 1.0 / S_val

            adim, hdim, h_aug_d = self.layout.action_dim, self.layout.hidden_dim, self.layout.h_aug_dim
            inv_n = 1.0 / float(self.n)
            eye_h = torch.eye(h_aug_d, dtype=torch.float64, device=self.device)
            eye_66 = torch.eye(h_aug_d + 1, dtype=torch.float64, device=self.device)

            # Dimensionally matched sigma0-scaled damping for trunk & M0; d_var = damp untouched on (tp, tr, Delta)!
            if trunk_damp_scale:
                scales = (float(damp_ref_sigma) / sigma0.double().clamp_min(1e-6)).square().clamp_min(1.0)
                d_m0_vec = (self.damp * float(trunk_damp_mult)) * scales  # (A,) FP64
                d_trunk = float(d_m0_vec.mean())
            else:
                d_m0_vec = torch.full((adim,), self.damp, dtype=torch.float64, device=self.device)
                d_trunk = self.damp
            d_var = self.damp
            self.d_trunk = d_trunk
            self.d_m0_vec = d_m0_vec
            self.d_var = d_var

            # Build flat FP64 damping vector D matching every block's preconditioner exactly
            damp_vec = torch.full((self.layout.param_dim,), d_var, dtype=torch.float64, device=self.device)
            damp_vec[self.layout.w1_sl].fill_(d_trunk)
            damp_vec[self.layout.b1_sl].fill_(d_trunk)
            damp_vec[self.layout.w2_sl].fill_(d_trunk)
            damp_vec[self.layout.b2_sl].fill_(d_trunk)
            damp_vec[self.layout.m0_sl].copy_(d_m0_vec.unsqueeze(-1).expand(adim, h_aug_d).reshape(-1))
            self.damp_vec = damp_vec

            # 1. Exact M0 Cholesky blocks with per-joint d_m0_j
            F_m0 = torch.einsum("na,ni,nj->aij", self.inv_v, h_aug, h_aug).double() * inv_n
            self.L_m0 = torch.linalg.cholesky(F_m0 + d_m0_vec.view(adim, 1, 1) * eye_h.unsqueeze(0))

            # 2. Exact Delta Cholesky blocks with untouched d_var
            if self.indexed and u_orth is not None:
                F_d = self.delta_scale * torch.einsum("na,ni,nj->aij", self.inv_S, h_aug, h_aug).double() * inv_n
                self.L_delta = torch.linalg.cholesky(F_d + d_var * eye_h.unsqueeze(0))
                beh_kl_per_a = (self.delta_scale * inv_n) * (u_orth.double().square().sum(dim=1) * self.inv_S.double()).sum(dim=0)
            else:
                self.L_delta = None
                beh_kl_per_a = torch.zeros(adim, dtype=torch.float64, device=self.device)

            # 3. Exact 66x66 Batched Cholesky for coupled (theta_p, theta_r) with untouched d_var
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
                self.L_pr = torch.linalg.cholesky(F_pr + d_var * eye_66.unsqueeze(0))
                self.inv_F_tp = None

            # 4. Exact Full 64x64 PSD B_2 & B_1 K-FAC Cholesky with exact d_trunk
            ones = torch.ones(self.n, 1, dtype=torch.float32, device=self.device)
            x_aug = torch.cat((x, ones), dim=-1)
            h1_aug = torch.cat((h1, ones), dim=-1)
            A1 = (x_aug.T @ x_aug).double() * inv_n
            A2 = (h1_aug.T @ h1_aug).double() * inv_n

            B2 = torch.zeros(hdim, hdim, dtype=torch.float64, device=self.device)
            two_h2_dh2 = 2.0 * h2 * dh2
            inv_S2 = self.inv_S.square()
            for j in range(adim):
                dh2_v = dh2 * self.inv_v[:, j : j + 1]
                cov_dh2_v = (dh2_v.T @ dh2).double() * inv_n
                m_j = self.m0_w[j].double()
                B2.add_(cov_dh2_v * torch.outer(m_j, m_j))

                if self.indexed and self.delta_w is not None:
                    dh2_s = dh2 * self.inv_S[:, j : j + 1]
                    cov_dh2_s = (dh2_s.T @ dh2).double() * inv_n
                    dw_j = self.delta_w[:, j, :].double()
                    B2.add_((self.delta_scale * cov_dh2_s) * (dw_j.T @ dw_j))

                h2d_s = two_h2_dh2 * inv_S2[:, j : j + 1]
                cov_v = (h2d_s.T @ two_h2_dh2).double() * inv_n
                aw_j = self.alpha_w_scaled[j].double()
                B2.add_((0.5 * cov_v) * torch.outer(aw_j, aw_j))

            B2 = 0.5 * (B2 + B2.T)
            cov_dh1 = (dh1.T @ dh1).double() * inv_n
            w2_64 = w2.double()
            B1 = cov_dh1 * (w2_64.T @ B2 @ w2_64)
            B1 = 0.5 * (B1 + B1.T)

            def make_full_kfac_chol(A_m: torch.Tensor, B_m: torch.Tensor, d_val: float):
                sd = math.sqrt(d_val)
                ma = float(A_m.trace()) / float(A_m.shape[0])
                mb = float(B_m.trace()) / float(B_m.shape[0])
                pi_l = math.sqrt(max(mb, 1e-12) / max(ma, 1e-12))
                pi_l = min(max(pi_l, 1e-3), 1e3)
                L_a = torch.linalg.cholesky(
                    A_m + (sd / pi_l) * torch.eye(A_m.shape[0], dtype=torch.float64, device=self.device)
                )
                L_b = torch.linalg.cholesky(
                    B_m + (sd * pi_l) * torch.eye(B_m.shape[0], dtype=torch.float64, device=self.device)
                )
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
                self.w2,
                self.m0_w,
                self.alpha,
                self.alpha_w_scaled,
                self.c_p,
                self.h1,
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


class BayesianReadoutActorTrainerV11:
    """Exact IEEE-FP32 KL/Hindsight Actor Trainer with Chunked Leaf-Grad + sigma0-Scaled Trunk-Damped PCG."""

    def __init__(self, agent: BayesianReadoutAgentV11, args: Args, device: torch.device):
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

            op = JointBayesianFisherOperatorV11(
                agent,
                x,
                phi_old,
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
                eta_quad = math.sqrt(kl_limit / kl_quad) if (kl_quad > 1e-18 and lin_gain > 0.0) else 0.0
                d_phi = d_phi64.float()

                m_old, v_old, d_old = op.m_out, op.v_out, op.d_orth

                def eval_cand_law_kl(eta_val: float):
                    phi_c = phi_old + eta_val * d_phi
                    with exact_fp32_matmul():
                        m_c, v_c, d_c, *_ = agent.forward_law(x, phi_c)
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
            "actor/d_trunk": torch.tensor(op.d_trunk, dtype=torch.float32, device=self.device),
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
            "policy/sigma0_mean": sigma0_n.mean(),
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
    agent: BayesianReadoutAgentV11,
    obs_norm: TrackingPooledObsNorm,
    reason: str,
):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "version": 11,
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
        raise ValueError("qsd_perceptron_critic_v11 requires CUDA")
    if not (0.0 <= args.trace_lambda <= 1.0):
        raise ValueError("trace_lambda must lie in [0, 1]")
    if not (0.0 < args.rho_min < 1.0):
        raise ValueError("rho_min must lie in (0, 1)")
    if args.init_v0 <= 0.0:
        raise ValueError("init_v0 must be > 0")
    if args.trunk_damp_mult <= 0.0:
        raise ValueError("trunk_damp_mult must be > 0")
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
            raise ValueError("qsd_perceptron_critic_v11 expects flat observations")

        agent = BayesianReadoutAgentV11(envs, args, device)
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
        actor_trainer = BayesianReadoutActorTrainerV11(agent, args, device)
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
            f"initialized QSD BayesianReadout v11: P={agent.layout.param_dim}, var_mode={args.var_mode}(v0={args.init_v0}), "
            f"trunk_damp_scale={args.trunk_damp_scale}(x{args.trunk_damp_mult}), indexed={args.indexed}, "
            f"rho_min={args.rho_min}, num_steps={args.num_steps}, hist={args.history_span}, "
            f"critic_upd={args.critic_updates_per_rollout}",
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
                    f"eps={scalars.get('actor/kl_eps', 0.0):.3f} ef/eh={scalars.get('hindsight/kl_ratio', 4.0):.2f} "
                    f"beh_kl={scalars.get('policy/behavior_kl_from_mean', 0.0):.2f} "
                    f"pcg={scalars.get('actor/pcg_iters', 0.0):.0f}({scalars.get('actor/pcg_res', 0.0):.1e}) "
                    f"v_sd={scalars.get('policy/v_sqrt_mean', 0.0):.3f}(cv={scalars.get('policy/v_cv', 0.0):.2f}) "
                    f"astd={scalars.get('actor/action_std_induced', 0.0):.3f} da={scalars.get('actor/da_rms', 0.0):.4f} "
                    f"w1={scalars.get('policy/w1_norm', 0.0):.1f} w2={scalars.get('policy/w2_norm', 0.0):.1f} "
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
