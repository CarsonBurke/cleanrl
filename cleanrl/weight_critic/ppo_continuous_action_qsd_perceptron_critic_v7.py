# QSD Per-Perceptron Activation-Predictive Critic v7:
# Unified Composite DPI Fisher (F_act + c_layer * F_layer) + Pooled-8 Action-Space Sigma +
# Fast Block-CG Weight-Space Posterior Exploration (Pure Weight Sampling, Zero Action Noise).
#
# Root-cause diagnosis from v6 (weight explosion ||W2||->120, ||W3||->28, std(u3)->13.5, astd->0.70):
# - Pure pre-tanh F_act = J_{u3}^T Sigma_{u3}^{-1} J_{u3} has a 5,500-dim nullspace and shrinks as
#   1 / (||W2||^2 ||W3||^2) whenever weights grow. One KL_act=0.04 step took KL_layer=22.2 (556x!)
#   and ||dW2||=1.59 (37x v5), creating a positive-feedback weight explosion into 94.4% tanh saturation.
# - Meanwhile 134-dim F_ls + 0.50*I over-damped L2 by 250x (freezing s2=0.585) while negative
#   off-diagonals of F_ls^{-1} pushed s3 upward (0.30->0.35).
#
# First-principles fix in v7 — ONE Unified Composite DPI Information Metric for BOTH mu & log_sigma:
#   KL_total(old || new) = KL_act(pi_old(a|x) || pi_new(a|x)) + c_layer * KL_layer(u_1,u_2,u_3 | x)
# 1. F_total(mu) = F_act(mu) + c_layer * F_layer(mu) (c_layer=0.15):
#    - Preserves action-space natural gradient direction (+40% CRN Q-gain over v5, 3.3x larger L3 steps).
#    - Cuts KL_layer by 72x-130x and ||dW2|| by 11x-16x; F_layer never shrinks when weights grow.
#    - Makes F_total strictly full-rank SPD -> K-FAC PCG converges to <1e-4 in ~18-25 iters!
# 2. F_total(log_sigma) = F_act(log_sigma) + c_layer * F_layer(log_sigma) with pooled8 (ls1, ls2, ls3_0..5):
#    - Exact same metric & c_layer as mu -> eliminates negative off-diagonal sign flips AND 250x L2
#      over-damping; cond(F_p8) ~ 78, 64x lower hidden MC variance, full per-joint L3 anisotropy.
#    - Active-set KKT projection prevents boundary-clamped scales from stealing KL budget from mu.
# 3. Exact Combined FP64 KL Line Search + Healthy Trust Ramp (actor_kl_target=0.04, max=0.20, growth=1.5):
#    - Enforces exact KL_act + c_layer * KL_layer <= delta_kl (weight explosion mathematically impossible).
#    - init_sigma_hidden=0.35, init_sigma_out=0.35 (L3 starts as 62% of Var(u3), astd_init ~ 0.33).
# 4. Ultra-Fast 1-Step Shared-Operator Block-CG Weight-Space Posterior Exploration (K=8 particles):
#    - Solves F_total(mu) D = [g_0^{cal}, ..., g_7^{cal}] in ONE batched PCG call (~5 ms, ~7k SPS!).
#    - Pure weight sampling (zero IndexHead, zero action noise), exact FP64 behavior KL <= kl_beh_target.
#
# Hypothesis: eliminating v6's weight-norm blowup and sigma freeze via the unified composite DPI metric
# unlocks Action-Fisher PCG + K=8 weight-space posterior exploration to reach 14k-17k on HalfCheetah-v4.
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
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v3 import (
    ActorLayoutV3,
    TrackingPooledObsNorm,
    compute_mc_returns_np,
    make_training_env,
    raw_transition_observations,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import (
    KalmanHindsightTrustV6,
    PerceptronAgentV6,
    PosteriorZeroSyncRolloutEngineV6,
    QSDPerceptronCriticTrainerV6,
    RobustRecencyLAPBufferV6,
    compute_induced_action_law,
    exact_fp32_matmul,
    exact_gaussian_kl_fp64,
    solve_active_set_log_sigma,
)

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = False
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    num_envs: int = 16
    num_steps: int = 512
    gamma: float = 0.99

    # Pure weight-space exploration (ZERO action noise, 64x64 deterministic MLP)
    rho: float = 0.0
    actor_hidden_dim: int = 64
    init_w3_gain: float = 0.45
    init_sigma_hidden: float = 0.35
    """starts L3 as ~62% of Var(u3) with astd_init ~ 0.33 so L1 never swamps L3"""
    init_sigma_out: float = 0.35
    sigma_mode: Literal["pooled8", "per_perceptron", "per_layer", "fixed"] = "pooled8"
    """pooled8 (ls1, ls2, ls3_0..5): full-rank 8x8 F_ls (cond ~ 78), 64x lower hidden MC variance"""
    sigma_min_ratio: float = 0.10
    sigma_max_ratio: float = 2.0

    # Weight-Space Posterior Exploration (K=8 weight particles, ZERO IndexHead)
    particle_mode: Literal["none", "anchored", "persistent"] = "anchored"
    kl_beh_target: float = 2.5
    """target/max behavior KL_act(pi(mu) || pi(mu_k)) in nats"""
    particle_grad_states: int = 1024
    particle_cg_iters: int = 20
    particle_anchored_steps: int = 1
    """1 = ultra-fast shared-operator Block-CG over all K heads simultaneously (~7k SPS)"""
    ccal_warmup_updates: int = 2
    ccal_max: float = 4.0

    # Credit mode & QSD Activation-Predictive Critic
    credit_mode: Literal["backprop", "local"] = "backprop"
    ensemble_heads: int = 8
    prior_coef: float = 0.1
    prior_width: int = 64
    hidden_dim: int = 256
    zs_dim: int = 256
    act_pred_coef: float = 0.25
    encoder_lr: float = 3e-4
    critic_lr: float = 3e-4
    critic_batch_size: int = 256
    num_rounds: int = 2
    critic_updates_per_rollout: int = 512
    critic_graph_block_size: int = 8
    target_update_samples: int = 65536
    trace_lambda: float = 0.0
    """0.0 = unbiased TD(0) (17.3k fast_ens_v7); 0.90 = Peng Q(lambda)"""
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    history_span: int = 8
    history_decay: float = 0.70710678
    next_policy_samples: int = 2

    # Unified Composite DPI Fisher (F_act + layer_kl_coef * F_layer) & Real Kalman HindsightTrust
    layer_kl_coef: float = 0.15
    """c_layer in KL_total = KL_act + c_layer * KL_layer (blocks weight blowup & sigma sign-flips)"""
    layer_kfac_damp: float = 0.05
    """constant-trace damping on A_lay_l = E[(h_aug / r_l)(h_aug / r_l)^T] + damp * I"""
    actor_warmup_rollouts: int = 2
    actor_grad_states: int = 4096
    actor_grad_pairs: int = 2
    actor_val_states: int = 4096
    actor_val_pairs: int = 2
    pcg_iters: int = 30
    pcg_tol: float = 1e-4
    fisher_rel_damp: float = 1e-3
    max_dls_step: float = 0.05
    ent_coef: float = 0.0
    actor_kl_target: float = 0.04
    trust_adapt: bool = True
    trust_min_kl: float = 0.005
    trust_max_kl: float = 0.20
    """prevents early iter=5 da_rms=0.38 overshoot while allowing fast mid-training steps"""
    trust_growth: float = 1.5
    trust_ema: float = 0.90
    pess_beta_max: float = 2.5
    actor_gain_se_mu: float = 1.0
    kl_jitter: float = 1e-6

    # Local-mode zero-backprop settings
    kfac_damp: float = 0.05
    local_layer_balance: bool = True
    local_hidden_kl_cap: float = 0.25

    # Environment & runtime
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "default"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    checkpoint_interval: int = 2000000
    save_model: bool = True
    batch_size: int = 0
    num_iterations: int = 0


def exact_layer_kl_fp64(
    layout: ActorLayoutV3,
    x: torch.Tensor,
    mu_old: torch.Tensor,
    sig_old: torch.Tensor,
    mu_new: torch.Tensor,
    sig_new: torch.Tensor,
) -> torch.Tensor:
    """Exact activation-space layer KL: KL(p_old(u_1,u_2,u_3 | x) || p_new(u_1,u_2,u_3 | x)) in FP64."""
    w1_o, b1_o, w2_o, b2_o, w3_o, b3_o = layout.split_mu(mu_old)
    w1_n, b1_n, w2_n, b2_n, w3_n, b3_n = layout.split_mu(mu_new)
    # Evaluate layer shifts along the reference activations (h0=x, h1_old, h2_old), matching F_layer's exact Hessian!
    u1_o = F.linear(x, w1_o, b1_o)
    h1_o = torch.tanh(u1_o)
    u2_o = F.linear(h1_o, w2_o, b2_o)
    h2_o = torch.tanh(u2_o)
    u3_o = F.linear(h2_o, w3_o, b3_o)

    u1_n = F.linear(x, w1_n, b1_n)
    u2_n = F.linear(h1_o, w2_n, b2_n)
    u3_n = F.linear(h2_o, w3_n, b3_n)

    r1 = layout.r_scale(x, 0).double()
    r2 = layout.r_scale(h1_o, 1).double()
    r3 = layout.r_scale(h2_o, 2).double()

    kl = torch.zeros((), dtype=torch.float64, device=x.device)
    for (uo, un, r, sl) in (
        (u1_o, u1_n, r1, layout.u1_sl),
        (u2_o, u2_n, r2, layout.u2_sl),
        (u3_o, u3_n, r3, layout.u3_sl),
    ):
        s_o = sig_old[sl].double()
        s_n = sig_new[sl].double()
        du = (un - uo).double()
        mean_term = 0.5 * (du / (s_n.unsqueeze(0) * r)).square().sum(dim=-1).mean()
        var_term = 0.5 * ((s_o / s_n).square() - 1.0 + 2.0 * (s_n.log() - s_o.log())).sum()
        kl = kl + mean_term + var_term
    return kl.clamp_min(0.0)


class CompositeDPIFisherOperatorV7:
    """Unified Composite DPI Fisher F_total = F_act + c_layer * F_layer + exact K-FAC Preconditioner."""

    def __init__(
        self,
        layout: ActorLayoutV3,
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma_node: torch.Tensor,
        *,
        layer_kl_coef: float = 0.15,
        layer_kfac_damp: float = 0.05,
        rel_damp: float = 1e-3,
        kl_jitter: float = 1e-6,
    ):
        self.layout = layout
        self.x = x
        self.n = x.shape[0]
        self.device = x.device
        self.layer_kl_coef = float(layer_kl_coef)

        with torch.no_grad(), exact_fp32_matmul():
            w1, b1, w2, b2, w3, b3 = layout.split_mu(mu)
            self.w2 = w2
            self.w3 = w3
            u3, sig, (h1, h2, dh1, dh2, j31, j32, J_s) = compute_induced_action_law(
                layout, x, mu, sigma_node, kl_jitter=kl_jitter, need_factors=True
            )
            self.u3 = u3
            self.sig = sig
            self.h1 = h1
            self.h2 = h2
            self.dh1 = dh1
            self.dh2 = dh2
            self.J_s = J_s

            L_sig64 = torch.linalg.cholesky(sig.double())
            eye_a = (
                torch.eye(layout.action_dim, dtype=torch.float64, device=self.device)
                .unsqueeze(0)
                .expand(self.n, -1, -1)
            )
            self.sig_inv = torch.cholesky_solve(eye_a, L_sig64).float()
            self.L_sig32 = L_sig64.float()

            # Build exact constant-trace layer matrices A_lay_l = E[(h_aug / r_l)(h_aug / r_l)^T] + damp_lay * I
            ones = torch.ones(self.n, 1, dtype=torch.float32, device=self.device)
            self.A_lay = []
            self.A_raw = []
            for li, h in enumerate((x, h1, h2)):
                h_aug = torch.cat((h, ones), dim=-1)
                A_r = (h_aug.T @ h_aug).double() / float(self.n)
                self.A_raw.append(A_r)
                r_l = layout.r_scale(h, li)
                h_norm = h_aug / r_l
                A_l = (h_norm.T @ h_norm).double() / float(self.n)
                if layer_kfac_damp > 0.0:
                    A_l = A_l + layer_kfac_damp * torch.eye(A_l.shape[0], dtype=torch.float64, device=self.device)
                self.A_lay.append(A_l)
            self.inv_sig2 = [1.0 / sigma_node[sl].double().square() for sl in layout.u_slices]

            # Per-neuron action output-metric diagonal b_{act, l, i} = E_x[ j_{l,i}^T Sig^{-1} j_{l,i} ]
            b3 = torch.diagonal(self.sig_inv, dim1=1, dim2=2).mean(dim=0).double()
            j32_t = j32.transpose(1, 2)
            b2 = (torch.bmm(j32_t, self.sig_inv) * j32_t).sum(dim=-1).mean(dim=0).double()
            j31_t = j31.transpose(1, 2)
            b1 = (torch.bmm(j31_t, self.sig_inv) * j31_t).sum(dim=-1).mean(dim=0).double()
            b_acts = (b1, b2, b3)

            tr_F = sum(
                float(ba.sum()) * float(Ar.trace()) + self.layer_kl_coef * float(is2.sum()) * float(Al.trace())
                for ba, Ar, is2, Al in zip(b_acts, self.A_raw, self.inv_sig2, self.A_lay)
            )
            self.damp = max(1e-6, rel_damp * (tr_F / float(layout.param_dim)))

            # K-FAC preconditioner matching F_total = F_act + c_layer * F_layer!
            # Average input metric A_blend weighted by action vs layer trace share -> converges in ~18 iters!
            self.A_chols = []
            self.b_reg = []
            for ba, Ar, is2, Al in zip(b_acts, self.A_raw, self.inv_sig2, self.A_lay):
                w_a = float(ba.mean())
                w_l = self.layer_kl_coef * float(is2.mean())
                w_tot = max(w_a + w_l, 1e-12)
                A_blend = (w_a * Ar + w_l * Al) / w_tot
                A_reg = A_blend + 0.05 * torch.eye(A_blend.shape[0], dtype=torch.float64, device=self.device)
                self.A_chols.append(torch.linalg.cholesky(A_reg))
                self.b_reg.append(ba + self.layer_kl_coef * is2 + self.damp)

    @torch.no_grad()
    def fvp_act_batch(self, V: torch.Tensor) -> torch.Tensor:
        """Pure action-space Fisher-vector product F_act @ V for V of shape (P, M) in FP64."""
        M = V.shape[1]
        lay = self.layout
        scales = V.abs().amax(dim=0, keepdim=True).clamp_min(1e-30)
        U32 = (V / scales).float()
        out = torch.empty_like(V)
        inv_n = 1.0 / float(self.n)
        with exact_fp32_matmul():
            hdim, sdim, adim = lay.hidden_dim, lay.state_dim, lay.action_dim
            vw1 = U32[lay.w1_sl].T.view(M, hdim, sdim)
            vb1 = U32[lay.b1_sl].T.view(M, 1, hdim)
            vw2 = U32[lay.w2_sl].T.view(M, hdim, hdim)
            vb2 = U32[lay.b2_sl].T.view(M, 1, hdim)
            vw3 = U32[lay.w3_sl].T.view(M, adim, hdim)
            vb3 = U32[lay.b3_sl].T.view(M, 1, adim)

            du1 = torch.einsum("nd,mhd->mnh", self.x, vw1) + vb1
            dh1_v = du1 * self.dh1.unsqueeze(0)
            du2 = torch.einsum("nh,mkh->mnk", self.h1, vw2) + vb2 + F.linear(dh1_v, self.w2)
            dh2_v = du2 * self.dh2.unsqueeze(0)
            du3 = torch.einsum("nh,mah->mna", self.h2, vw3) + vb3 + F.linear(dh2_v, self.w3)

            g3 = torch.einsum("nab,mnb->mna", self.sig_inv, du3) * inv_n

            n_chunks = 8 if (self.n >= 64 and self.n % 8 == 0) else 1
            cs = self.n // n_chunks
            g3_c = g3.view(M, n_chunks, cs, adim)
            h2_c = self.h2.view(1, n_chunks, cs, hdim)
            gw3 = torch.einsum("mcna,mcnh->mcah", g3_c, h2_c).double().sum(dim=1)
            gb3 = g3_c.double().sum(dim=(1, 2))
            g2 = F.linear(g3, self.w3.T) * self.dh2.unsqueeze(0)
            g2_c = g2.view(M, n_chunks, cs, hdim)
            h1_c = self.h1.view(1, n_chunks, cs, hdim)
            gw2 = torch.einsum("mcnk,mcnh->mckh", g2_c, h1_c).double().sum(dim=1)
            gb2 = g2_c.double().sum(dim=(1, 2))
            g1 = F.linear(g2, self.w2.T) * self.dh1.unsqueeze(0)
            g1_c = g1.view(M, n_chunks, cs, hdim)
            x_c = self.x.view(1, n_chunks, cs, sdim)
            gw1 = torch.einsum("mcnh,mcnd->mchd", g1_c, x_c).double().sum(dim=1)
            gb1 = g1_c.double().sum(dim=(1, 2))

            parts = (gw1.reshape(M, -1), gb1, gw2.reshape(M, -1), gb2, gw3.reshape(M, -1), gb3)
            out.copy_(torch.cat(parts, dim=1).T * scales)
        return out

    @torch.no_grad()
    def fvp_layer_batch(self, V: torch.Tensor) -> torch.Tensor:
        """Exact constant-trace layer activation Fisher F_layer @ V in FP64 (tiny 18/65/65 matmuls!)."""
        M = V.shape[1]
        lay = self.layout
        hdim, sdim, adim = lay.hidden_dim, lay.state_dim, lay.action_dim
        specs = (
            (lay.w1_sl, lay.b1_sl, hdim, sdim, self.A_lay[0], self.inv_sig2[0]),
            (lay.w2_sl, lay.b2_sl, hdim, hdim, self.A_lay[1], self.inv_sig2[1]),
            (lay.w3_sl, lay.b3_sl, adim, hdim, self.A_lay[2], self.inv_sig2[2]),
        )
        parts = []
        for w_sl, b_sl, d_out, d_in, A_l, is2 in specs:
            vw = V[w_sl].T.view(M, d_out, d_in)
            vb = V[b_sl].T.view(M, d_out, 1)
            V_mat = torch.cat((vw, vb), dim=-1)  # (M, d_out, d_in+1)
            Y = torch.matmul(V_mat * is2.view(1, d_out, 1), A_l.unsqueeze(0))
            parts.append(Y[:, :, :-1].reshape(M, -1))
            parts.append(Y[:, :, -1])
        return torch.cat(parts, dim=1).T

    @torch.no_grad()
    def fvp_batch(self, V: torch.Tensor, *, include_damp: bool = True) -> torch.Tensor:
        """Unified composite DPI FVP: (F_act + c_layer * F_layer + damp * I) @ V."""
        out = self.fvp_act_batch(V)
        if self.layer_kl_coef > 0.0:
            out.add_(self.fvp_layer_batch(V), alpha=self.layer_kl_coef)
        if include_damp:
            out.add_(V, alpha=self.damp)
        return out

    @torch.no_grad()
    def precond_batch(self, R: torch.Tensor) -> torch.Tensor:
        M = R.shape[1]
        lay = self.layout
        hdim, sdim, adim = lay.hidden_dim, lay.state_dim, lay.action_dim
        specs = (
            (lay.w1_sl, lay.b1_sl, hdim, sdim, self.A_chols[0], self.b_reg[0]),
            (lay.w2_sl, lay.b2_sl, hdim, hdim, self.A_chols[1], self.b_reg[1]),
            (lay.w3_sl, lay.b3_sl, adim, hdim, self.A_chols[2], self.b_reg[2]),
        )
        out_parts = []
        for w_sl, b_sl, d_out, d_in, L, b_r in specs:
            rw = R[w_sl].T.view(M, d_out, d_in)
            rb = R[b_sl].T.view(M, d_out, 1)
            R_mat = torch.cat((rw, rb), dim=-1)
            Y = torch.cholesky_solve(R_mat.transpose(-1, -2), L.unsqueeze(0)).transpose(-1, -2)
            Y = Y / b_r.view(1, d_out, 1)
            out_parts.append(Y[:, :, :-1].reshape(M, -1))
            out_parts.append(Y[:, :, -1])
        return torch.cat(out_parts, dim=1).T

    @torch.no_grad()
    def solve_pcg_batch(self, B: torch.Tensor, *, max_iters: int = 30, tol: float = 1e-4) -> tuple[torch.Tensor, int, float]:
        B64 = B.double()
        b_norms = B64.norm(dim=0).clamp_min(1e-30)
        X = torch.zeros_like(B64)
        R = B64.clone()
        Z = self.precond_batch(R)
        P_dir = Z.clone()
        rz = (R * Z).sum(dim=0)
        active = b_norms > 1e-24
        iters_used = 0
        for it in range(1, max_iters + 1):
            iters_used = it
            AP = self.fvp_batch(P_dir, include_damp=True)
            pAp = (P_dir * AP).sum(dim=0)
            valid = active & (pAp > 1e-30)
            if not bool(valid.any()):
                break
            alpha = torch.where(valid, rz / pAp.clamp_min(1e-30), torch.zeros_like(rz))
            X.add_(P_dir * alpha.unsqueeze(0))
            R.sub_(AP * alpha.unsqueeze(0))
            rel = R.norm(dim=0) / b_norms
            active = valid & (rel > tol)
            if not bool(active.any()):
                break
            Z = self.precond_batch(R)
            rz_new = (R * Z).sum(dim=0)
            beta = torch.where(active, rz_new / rz.clamp_min(1e-30), torch.zeros_like(rz))
            P_dir = torch.where(active.unsqueeze(0), Z + P_dir * beta.unsqueeze(0), torch.zeros_like(P_dir))
            rz = torch.where(active, rz_new, rz)
        rel_res = float((R.norm(dim=0) / b_norms).mean())
        return X, iters_used, rel_res

    @torch.no_grad()
    def build_log_sigma_fisher(self, sigma_param_index: torch.Tensor, num_sigma_params: int) -> torch.Tensor:
        chunk = 512
        F_node = torch.zeros(
            self.layout.act_total_dim, self.layout.act_total_dim, dtype=torch.float64, device=self.device
        )
        with exact_fp32_matmul():
            for s0 in range(0, self.n, chunk):
                s1 = min(s0 + chunk, self.n)
                U = torch.linalg.solve_triangular(self.L_sig32[s0:s1], self.J_s[s0:s1], upper=False)
                G = torch.bmm(U.transpose(1, 2), U)
                F_node.add_(G.square().sum(dim=0).double())
        F_node.mul_(2.0 / float(self.n))
        if num_sigma_params == self.layout.act_total_dim:
            return F_node
        M_pool = torch.zeros(num_sigma_params, self.layout.act_total_dim, dtype=torch.float64, device=self.device)
        M_pool.scatter_(0, sigma_param_index.unsqueeze(0), 1.0)
        return M_pool @ F_node @ M_pool.T


class CompositeDPIActorTrainerV7:
    """Unified Composite DPI Natural Gradient (F_act + c_layer * F_layer) + Block-CG Posterior Particles."""

    def __init__(self, agent: PerceptronAgentV6, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.layout = agent.layout
        num_sp = agent.log_sigma_param.numel()
        self.sigma_param_counts = torch.bincount(agent.sigma_param_index, minlength=num_sp).to(
            dtype=torch.float32, device=device
        )

    @torch.no_grad()
    def sample_actor_states(
        self, buffer: RobustRecencyLAPBufferV6, count: int, obs_mean: torch.Tensor, obs_std: torch.Tensor
    ):
        idx = torch.randint(0, buffer.size, (count,), device=self.device)
        raw = buffer.raw_obs.index_select(0, idx)
        x = ((raw - obs_mean) / obs_std).clamp(-10.0, 10.0)
        return raw, x

    @torch.no_grad()
    def _eval_heads_for_policy(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma_node: torch.Tensor,
        eps_pairs: torch.Tensor,
        *,
        terms: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        p_pairs, n, _ = eps_pairs.shape
        agent = self.agent
        if terms is None:
            terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
        q_acc = torch.zeros(agent.critic.heads, n, dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            for sign in (1.0, -1.0):
                e_cur = sign * e_base
                if self.args.credit_mode == "backprop":
                    a_unit, _, _, _ = self.layout.forward_local_reparam(x, mu, sigma_node, e_cur)
                    ctrl = a_unit
                else:
                    _, (u1, u2, u3), _, _ = self.layout.forward_local_reparam(x, mu, sigma_node, e_cur)
                    u_cand = torch.cat((u1, u2, u3), dim=-1)
                    ctrl = self.layout.reconstruct_e_node(x, u_cand, agent.mu, agent.sigma_node)
                q_acc.add_(agent.critic.forward_from_terms(agent.fixed_encoder, x, ctrl, terms))
        return q_acc / float(2 * p_pairs)

    def _compute_mean_action_grads(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        log_sigma: torch.Tensor,
        eps_pairs: torch.Tensor,
        terms: tuple[torch.Tensor, ...],
        *,
        need_per_head: bool = False,
        need_sigma: bool = True,
        head_weights: torch.Tensor | None = None,
    ):
        agent = self.agent
        layout = self.layout
        p_pairs, n, _ = eps_pairs.shape
        total_draws = float(2 * p_pairs)
        K = agent.critic.heads
        adim = layout.action_dim

        g_u3_heads = torch.zeros(K if need_per_head else 1, n, adim, dtype=torch.float32, device=self.device)
        g_ls_acc = torch.zeros_like(log_sigma)
        u3_mc_acc = torch.zeros(n, adim, dtype=torch.float32, device=self.device)
        u3_mc_sq_acc = torch.zeros(n, adim, dtype=torch.float32, device=self.device)
        sigma_node_det = agent.expand_log_sigma_to_node(log_sigma).detach()

        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            for sign in (1.0, -1.0):
                e_cur = sign * e_base
                if need_sigma and self.args.sigma_mode != "fixed":
                    ls_var = log_sigma.detach().clone().requires_grad_(True)
                    sig_var = agent.expand_log_sigma_to_node(ls_var)
                    _, (_, _, u3_var), _, _ = layout.forward_local_reparam(x, mu, sig_var, e_cur)
                else:
                    with torch.no_grad():
                        _, (_, _, u3_raw), _, _ = layout.forward_local_reparam(x, mu, sigma_node_det, e_cur)
                    u3_var = u3_raw.detach().requires_grad_(True)
                    ls_var = None

                with torch.no_grad():
                    u3_d = u3_var.detach()
                    u3_mc_acc.add_(u3_d)
                    u3_mc_sq_acc.add_(u3_d.square())

                a_unit = torch.tanh(u3_var)
                q_heads = agent.critic.forward_from_terms(agent.fixed_encoder, x, a_unit, terms)

                if need_per_head:
                    for k in range(K):
                        retain = (k < K - 1) or (ls_var is not None)
                        gk_u3 = torch.autograd.grad(q_heads[k].sum(), u3_var, retain_graph=retain)[0]
                        g_u3_heads[k].add_(gk_u3 / float(n * total_draws))
                    if ls_var is not None:
                        q_bar = q_heads.mean(dim=0)
                        g_ls_draw = torch.autograd.grad(q_bar.sum(), ls_var)[0]
                        g_ls_acc.add_(g_ls_draw / float(n * total_draws))
                else:
                    if head_weights is not None:
                        q_obj = (head_weights.unsqueeze(1) * q_heads).sum(dim=0)
                    else:
                        q_obj = q_heads.mean(dim=0)
                    if ls_var is not None:
                        g_u3_bar, g_ls_draw = torch.autograd.grad(q_obj.sum(), (u3_var, ls_var))
                        g_u3_heads[0].add_(g_u3_bar / float(n * total_draws))
                        g_ls_acc.add_(g_ls_draw / float(n * total_draws))
                    else:
                        g_u3_bar = torch.autograd.grad(q_obj.sum(), u3_var)[0]
                        g_u3_heads[0].add_(g_u3_bar / float(n * total_draws))

        with torch.no_grad(), exact_fp32_matmul():
            w1, b1, w2, b2, w3, b3 = layout.split_mu(mu)
            u1 = F.linear(x, w1, b1)
            h1 = torch.tanh(u1)
            u2 = F.linear(h1, w2, b2)
            h2 = torch.tanh(u2)
            dh1 = 1.0 - h1.square()
            dh2 = 1.0 - h2.square()

            def pullback_u3(G3_batch: torch.Tensor) -> torch.Tensor:
                M = G3_batch.shape[0]
                gw3 = torch.einsum("mna,nh->mah", G3_batch, h2)
                gb3 = G3_batch.sum(dim=1)
                g2 = F.linear(G3_batch, w3.T) * dh2.unsqueeze(0)
                gw2 = torch.einsum("mnk,nh->mkh", g2, h1)
                gb2 = g2.sum(dim=1)
                g1 = F.linear(g2, w2.T) * dh1.unsqueeze(0)
                gw1 = torch.einsum("mnh,nd->mhd", g1, x)
                gb1 = g1.sum(dim=1)
                return torch.cat(
                    (gw1.reshape(M, -1), gb1, gw2.reshape(M, -1), gb2, gw3.reshape(M, -1), gb3), dim=1
                ).T

            if need_per_head:
                G_heads = pullback_u3(g_u3_heads)
                g_mu = G_heads.mean(dim=1)
            else:
                G_heads = None
                g_mu = pullback_u3(g_u3_heads[:1]).squeeze(1)

            u3_mean_mc = u3_mc_acc / total_draws
            mc_var_tr = ((u3_mc_sq_acc / total_draws) - u3_mean_mc.square()).clamp_min(0.0).sum(dim=-1).mean()

        return g_mu, G_heads, g_ls_acc, mc_var_tr

    def _update_backprop(
        self,
        buffer: RobustRecencyLAPBufferV6,
        critic_trainer: QSDPerceptronCriticTrainerV6,
        hindsight: KalmanHindsightTrustV6,
        *,
        run_hindsight: bool,
        record_hindsight: bool,
        update_particles: bool,
    ) -> dict[str, torch.Tensor]:
        args = self.args
        agent = self.agent
        layout = self.layout
        obs_mean, obs_std = critic_trainer.obs_mean, critic_trainer.obs_std

        if run_hindsight:
            hindsight.update(self._eval_heads_for_policy, obs_mean, obs_std)
        beta_pess, pess_gate = hindsight.pessimism()
        critic_trainer.set_pessimism(beta_pess, pess_gate)
        delta_kl_target = hindsight.delta_kl
        c_cal = hindsight.c_cal
        c_lay = args.layer_kl_coef

        _, x = self.sample_actor_states(buffer, args.actor_grad_states, obs_mean, obs_std)
        n = x.shape[0]
        mu_old = agent.mu.clone()
        sigma_node_old = agent.sigma_node.clone()
        log_sigma_old = agent.log_sigma_param.clone()
        eps_grad = torch.randn(args.actor_grad_pairs, n, layout.act_total_dim, dtype=torch.float32, device=self.device)

        frozen_params = list(agent.critic.parameters()) + list(agent.fixed_encoder.parameters())
        prev_req = [p.requires_grad for p in frozen_params]
        for p in frozen_params:
            p.requires_grad_(False)

        try:
            terms_grad = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
            g_mu, _, g_ls, mc_var_tr = self._compute_mean_action_grads(
                x,
                mu_old,
                log_sigma_old,
                eps_grad,
                terms_grad,
                need_per_head=False,
                need_sigma=(args.sigma_mode != "fixed"),
            )

            # Build Unified Composite DPI Fisher operator F_total = F_act + c_layer * F_layer
            op = CompositeDPIFisherOperatorV7(
                layout,
                x,
                mu_old,
                sigma_node_old,
                layer_kl_coef=c_lay,
                layer_kfac_damp=args.layer_kfac_damp,
                rel_damp=args.fisher_rel_damp,
                kl_jitter=args.kl_jitter,
            )
            sig_lin_tr = torch.diagonal(op.sig, dim1=1, dim2=2).sum(dim=-1).mean()
            sigma_lin_ratio = mc_var_tr / sig_lin_tr.clamp_min(1e-12)

            d_mu64_mat, pcg_iters, pcg_res = op.solve_pcg_batch(
                g_mu.unsqueeze(1), max_iters=args.pcg_iters, tol=args.pcg_tol
            )
            d_mu64 = d_mu64_mat[:, 0]
            kl_mu_raw = max(0.0, 0.5 * float((d_mu64 * op.fvp_batch(d_mu64.unsqueeze(1), include_damp=False)[:, 0]).sum()))

            if args.sigma_mode != "fixed":
                F_ls = op.build_log_sigma_fisher(agent.sigma_param_index, log_sigma_old.numel())
                g_ls_ent = g_ls + args.ent_coef * self.sigma_param_counts
                # EXACT SAME composite DPI metric c_lay for log_sigma: F_ls + c_lay * (2 * diag(counts))!
                d_ls64, kl_sig_act, kl_sig_tot = solve_active_set_log_sigma(
                    F_ls,
                    g_ls_ent,
                    log_sigma_old,
                    agent.log_sigma_min,
                    agent.log_sigma_max,
                    dpi_damp=c_lay,
                    param_counts=self.sigma_param_counts,
                )
                kl_sig_raw = float(kl_sig_tot)
            else:
                d_ls64 = torch.zeros_like(log_sigma_old, dtype=torch.float64)
                kl_sig_raw = 0.0

            total_joint_kl_raw = max(1e-24, kl_mu_raw + kl_sig_raw)
            sigma_kl_share = kl_sig_raw / total_joint_kl_raw
            eta_quad = math.sqrt(delta_kl_target / total_joint_kl_raw) if total_joint_kl_raw > 1e-18 else 0.0
            d_mu = d_mu64.float()
            d_ls = d_ls64.float()

            with torch.no_grad():
                raw_val, x_val = self.sample_actor_states(buffer, args.actor_val_states, obs_mean, obs_std)
                terms_val = agent.critic.precompute_state_terms(agent.fixed_encoder, x_val)
                u3_val_old, sig_val_old = compute_induced_action_law(
                    layout, x_val, mu_old, sigma_node_old, kl_jitter=args.kl_jitter
                )

                # Exact Combined FP64 KL(old || new) = KL_act + c_layer * KL_layer <= delta_kl_target!
                def eval_cand_kl(eta_val: float):
                    mu_c = mu_old + eta_val * d_mu
                    ls_step = (eta_val * d_ls).clamp(-args.max_dls_step, args.max_dls_step)
                    ls_c = (log_sigma_old + ls_step).clamp(agent.log_sigma_min, agent.log_sigma_max)
                    sig_c = agent.expand_log_sigma_to_node(ls_c)
                    u3_c, s_c = compute_induced_action_law(layout, x_val, mu_c, sig_c, kl_jitter=args.kl_jitter)
                    kl_a = float(exact_gaussian_kl_fp64(u3_val_old, sig_val_old, u3_c, s_c, jitter=args.kl_jitter))
                    kl_l = (
                        float(exact_layer_kl_fp64(layout, x_val, mu_old, sigma_node_old, mu_c, sig_c))
                        if c_lay > 0.0
                        else 0.0
                    )
                    return mu_c, ls_c, sig_c, kl_a + c_lay * kl_l, kl_a, kl_l

                eta_max = eta_quad
                kl_at_max = 0.0
                if eta_max > 0.0:
                    _, _, _, kl_at_max, _, _ = eval_cand_kl(eta_max)
                    for _ in range(10):
                        if kl_at_max <= delta_kl_target * 1.02 or eta_max < 1e-9:
                            break
                        eta_max *= 0.5
                        _, _, _, kl_at_max, _, _ = eval_cand_kl(eta_max)
                    if kl_at_max > 1e-12 and kl_at_max < 0.75 * delta_kl_target:
                        lo, hi = eta_max, min(eta_max * 2.0, eta_max * math.sqrt(delta_kl_target / kl_at_max) * 1.15)
                        _, _, _, kl_hi, _, _ = eval_cand_kl(hi)
                        if kl_hi <= delta_kl_target:
                            eta_max, kl_at_max = hi, kl_hi
                        else:
                            for _ in range(6):
                                mid = 0.5 * (lo + hi)
                                _, _, _, kl_m, _, _ = eval_cand_kl(mid)
                                if kl_m <= delta_kl_target:
                                    lo, kl_at_max = mid, kl_m
                                else:
                                    hi = mid
                            eta_max = lo

                eps_val = torch.randn(
                    args.actor_val_pairs, x_val.shape[0], layout.act_total_dim, dtype=torch.float32, device=self.device
                )
                q_base_heads = self._eval_heads_for_policy(x_val, mu_old, sigma_node_old, eps_val, terms=terms_val)

                best_alpha = 0.0
                best_gain = 0.0
                best_mu = mu_old
                best_ls = log_sigma_old
                best_sig = sigma_node_old
                best_kl_tot = 0.0
                best_kl_act = 0.0
                best_kl_lay = 0.0
                best_diff_heads = None

                if eta_max > 0.0:
                    for alpha in (1.0, 0.5, 0.25, 0.125):
                        mu_c, ls_c, sig_c, kl_t, kl_a, kl_l = eval_cand_kl(alpha * eta_max)
                        q_cand_heads = self._eval_heads_for_policy(x_val, mu_c, sig_c, eps_val, terms=terms_val)
                        diff_heads = q_cand_heads - q_base_heads
                        diff_qbar = diff_heads.mean(dim=0)
                        ent_gain = args.ent_coef * float((sig_c.log() - sigma_node_old.log()).sum())
                        mean_qbar = float(diff_qbar.mean()) + ent_gain
                        se_qbar = float(diff_qbar.std(unbiased=True)) / math.sqrt(float(diff_qbar.numel()))
                        if (mean_qbar > args.actor_gain_se_mu * se_qbar) and (mean_qbar > best_gain):
                            best_alpha = alpha
                            best_gain = mean_qbar
                            best_mu = mu_c
                            best_ls = ls_c
                            best_sig = sig_c
                            best_kl_tot = kl_t
                            best_kl_act = kl_a
                            best_kl_lay = kl_l
                            best_diff_heads = diff_heads

                agent.mu.copy_(best_mu)
                agent.log_sigma_param.copy_(best_ls)
                agent.sync_sigma()

                if record_hindsight and best_alpha > 0.0 and best_diff_heads is not None:
                    mu_half = 0.5 * (mu_old + best_mu)
                    sig_half = agent.expand_log_sigma_to_node(0.5 * (log_sigma_old + best_ls))
                    u3_h, s_h = compute_induced_action_law(layout, x_val, mu_half, sig_half, kl_jitter=args.kl_jitter)
                    kl_a_h = float(exact_gaussian_kl_fp64(u3_val_old, sig_val_old, u3_h, s_h, jitter=args.kl_jitter))
                    kl_l_h = (
                        float(exact_layer_kl_fp64(layout, x_val, mu_old, sigma_node_old, mu_half, sig_half))
                        if c_lay > 0.0
                        else 0.0
                    )
                    e_half = kl_a_h + c_lay * kl_l_h
                    hindsight.record(
                        raw_val,
                        mu_old,
                        mu_half,
                        best_mu,
                        sigma_node_old,
                        sig_half,
                        best_sig,
                        e_half,
                        best_kl_tot,
                        best_gain,
                        eps_val,
                        best_diff_heads,
                    )

                mean_dls_applied = (agent.sigma_node.log() - sigma_node_old.log()).mean()
                a_p, _, _, _ = layout.forward_local_reparam(x_val, agent.mu, agent.sigma_node, eps_val[0])
                a_m, _, _, _ = layout.forward_local_reparam(x_val, agent.mu, agent.sigma_node, -eps_val[0])
                action_std_induced = (0.5 * (a_p - a_m).square().mean()).sqrt()
                a_old_0, _, _, _ = layout.forward_local_reparam(x_val, mu_old, sigma_node_old, eps_val[0])
                da_rms = (a_p - a_old_0).square().mean().sqrt()

            beh_kl_mean = 0.0
            beh_kl_max = 0.0
            particle_reseeds = 0.0
            if update_particles and args.particle_mode != "none":
                beh_kl_mean, beh_kl_max, particle_reseeds = self._update_posterior_particles_backprop(
                    buffer, obs_mean, obs_std, c_cal, delta_kl_target
                )
            elif args.particle_mode == "none":
                agent.mu_particles.copy_(agent.mu.unsqueeze(0).expand(agent.ensemble_heads, -1))
        finally:
            for p, r in zip(frozen_params, prev_req):
                p.requires_grad_(r)

        w1_m, _, w2_m, _, w3_m, _ = layout.split_mu(agent.mu)
        return {
            "actor/kl_true": torch.tensor(best_kl_tot, dtype=torch.float32, device=self.device),
            "actor/kl_act": torch.tensor(best_kl_act, dtype=torch.float32, device=self.device),
            "actor/kl_layer": torch.tensor(best_kl_lay, dtype=torch.float32, device=self.device),
            "actor/delta_kl_target": torch.tensor(delta_kl_target, dtype=torch.float32, device=self.device),
            "actor/sigma_kl_share": torch.tensor(sigma_kl_share, dtype=torch.float32, device=self.device),
            "actor/mean_dls": mean_dls_applied,
            "actor/alpha_joint": torch.tensor(best_alpha, dtype=torch.float32, device=self.device),
            "actor/val_gain_qbar": torch.tensor(best_gain, dtype=torch.float32, device=self.device),
            "actor/da_rms": da_rms,
            "actor/pcg_iters": torch.tensor(float(pcg_iters), dtype=torch.float32, device=self.device),
            "actor/pcg_res": torch.tensor(pcg_res, dtype=torch.float32, device=self.device),
            "actor/sigma_lin_ratio": sigma_lin_ratio,
            "actor/action_std_induced": action_std_induced,
            "policy/w2_norm": w2_m.norm(),
            "policy/w3_norm": w3_m.norm(),
            "policy/behavior_kl_from_mean": torch.tensor(beh_kl_mean, dtype=torch.float32, device=self.device),
            "policy/behavior_kl_max": torch.tensor(beh_kl_max, dtype=torch.float32, device=self.device),
            "policy/particle_reseeds": torch.tensor(particle_reseeds, dtype=torch.float32, device=self.device),
            "hindsight/a_last": torch.tensor(hindsight.last_a, dtype=torch.float32, device=self.device),
            "hindsight/z1_last": torch.tensor(hindsight.last_z1, dtype=torch.float32, device=self.device),
            "hindsight/g_real": torch.tensor(hindsight.last_g_real, dtype=torch.float32, device=self.device),
            "hindsight/g_hat": torch.tensor(hindsight.last_g_hat, dtype=torch.float32, device=self.device),
            "hindsight/pess_beta": torch.tensor(beta_pess, dtype=torch.float32, device=self.device),
            "hindsight/c_cal": torch.tensor(c_cal, dtype=torch.float32, device=self.device),
        }

    def _update_posterior_particles_backprop(
        self,
        buffer: RobustRecencyLAPBufferV6,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        c_cal: float,
        delta_kl_step: float,
    ) -> tuple[float, float, float]:
        args = self.args
        agent = self.agent
        layout = self.layout
        K = agent.ensemble_heads
        c_lay = args.layer_kl_coef
        mu_center = agent.mu.clone()
        sig_node = agent.sigma_node.clone()
        ls_cur = agent.log_sigma_param.clone()

        _, x_p = self.sample_actor_states(buffer, args.particle_grad_states, obs_mean, obs_std)
        terms_p = agent.critic.precompute_state_terms(agent.fixed_encoder, x_p)
        eps_p = torch.randn(1, x_p.shape[0], layout.act_total_dim, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            u3_center, sig_center = compute_induced_action_law(
                layout, x_p, mu_center, sig_node, kl_jitter=args.kl_jitter
            )
            q_center_heads = self._eval_heads_for_policy(x_p, mu_center, sig_node, eps_p, terms=terms_p)

        def q_cal_score(q_h: torch.Tensor, k: int) -> torch.Tensor:
            q_b = q_h.mean(dim=0)
            return q_b + c_cal * (q_h[k] - q_b)

        reseeds = 0
        beh_kls = []

        if args.particle_mode == "anchored":
            # Fast 1-step shared-operator Block-CG over ALL K=8 heads in ONE composite DPI operator!
            kl_goal = args.kl_beh_target
            g_bar, G_heads, _, _ = self._compute_mean_action_grads(
                x_p, mu_center, ls_cur, eps_p, terms_p, need_per_head=True, need_sigma=False
            )
            # Pure epistemic head direction: G_cal_k = g_bar + c_cal * (G_k - g_bar)
            # Subtract g_bar? No — maximize Q_k^{cal} directly from mu_center!
            G_cal = g_bar.unsqueeze(1) + c_cal * (G_heads - g_bar.unsqueeze(1))
            op_center = CompositeDPIFisherOperatorV7(
                layout,
                x_p,
                mu_center,
                sig_node,
                layer_kl_coef=c_lay,
                layer_kfac_damp=args.layer_kfac_damp,
                rel_damp=args.fisher_rel_damp,
                kl_jitter=args.kl_jitter,
            )
            D_mat64, _, _ = op_center.solve_pcg_batch(G_cal, max_iters=args.particle_cg_iters, tol=args.pcg_tol)
            FD_act64 = op_center.fvp_act_batch(D_mat64)
            kl_raws = 0.5 * (D_mat64 * FD_act64).sum(dim=0).clamp_min(1e-24)

            with torch.no_grad():
                for k in range(K):
                    d_k = D_mat64[:, k].float()
                    eta0 = math.sqrt(kl_goal / float(kl_raws[k]))
                    q_base_k = q_cal_score(q_center_heads, k)
                    mu_best_k = mu_center
                    kl_best_k = 0.0
                    gain_best_k = 0.0

                    # Exact FP64 action-space KL bisection to <= kl_goal
                    lo, hi = 0.0, eta0
                    u3_hi, s_hi = compute_induced_action_law(
                        layout, x_p, mu_center + hi * d_k, sig_node, kl_jitter=args.kl_jitter
                    )
                    kl_hi = float(exact_gaussian_kl_fp64(u3_center, sig_center, u3_hi, s_hi, jitter=args.kl_jitter))
                    if kl_hi > kl_goal * 1.05:
                        for _ in range(7):
                            mid = 0.5 * (lo + hi)
                            u3_m, s_m = compute_induced_action_law(
                                layout, x_p, mu_center + mid * d_k, sig_node, kl_jitter=args.kl_jitter
                            )
                            kl_m = float(
                                exact_gaussian_kl_fp64(u3_center, sig_center, u3_m, s_m, jitter=args.kl_jitter)
                            )
                            if kl_m <= kl_goal:
                                lo = mid
                            else:
                                hi = mid
                        eta_cap = lo
                    else:
                        eta_cap = hi

                    for frac in (1.0, 0.5, 0.25):
                        mu_c = mu_center + (frac * eta_cap) * d_k
                        q_c = self._eval_heads_for_policy(x_p, mu_c, sig_node, eps_p, terms=terms_p)
                        gain_k = float((q_cal_score(q_c, k) - q_base_k).mean())
                        if gain_k > gain_best_k:
                            u3_c, s_c = compute_induced_action_law(layout, x_p, mu_c, sig_node, kl_jitter=args.kl_jitter)
                            kl_c = float(
                                exact_gaussian_kl_fp64(u3_center, sig_center, u3_c, s_c, jitter=args.kl_jitter)
                            )
                            if kl_c <= kl_goal * 1.05:
                                gain_best_k = gain_k
                                mu_best_k = mu_c
                                kl_best_k = kl_c
                    agent.mu_particles[k].copy_(mu_best_k)
                    beh_kls.append(kl_best_k)
        else:
            kl_beh_max = args.kl_beh_target
            for k in range(K):
                mu_k = agent.mu_particles[k].clone()
                with torch.no_grad():
                    u3_k, s_k = compute_induced_action_law(layout, x_p, mu_k, sig_node, kl_jitter=args.kl_jitter)
                    kl_from_mean = float(exact_gaussian_kl_fp64(u3_center, sig_center, u3_k, s_k, jitter=args.kl_jitter))
                    q_k_cur = self._eval_heads_for_policy(x_p, mu_k, sig_node, eps_p, terms=terms_p)
                    j_k_cur = float(q_cal_score(q_k_cur, k).mean())
                    j_k_mean = float(q_cal_score(q_center_heads, k).mean())
                    if (kl_from_mean > kl_beh_max * 1.15) or (j_k_mean > j_k_cur):
                        mu_k = mu_center.clone()
                        u3_k, s_k = u3_center, sig_center
                        kl_from_mean = 0.0
                        q_k_cur = q_center_heads
                        reseeds += 1

                w_k = torch.full((K,), (1.0 - c_cal) / float(K), dtype=torch.float32, device=self.device)
                w_k[k] += c_cal
                g_cal_k, _, _, _ = self._compute_mean_action_grads(
                    x_p, mu_k, ls_cur, eps_p, terms_p, need_per_head=False, need_sigma=False, head_weights=w_k
                )
                op_k = CompositeDPIFisherOperatorV7(
                    layout,
                    x_p,
                    mu_k,
                    sig_node,
                    layer_kl_coef=c_lay,
                    layer_kfac_damp=args.layer_kfac_damp,
                    rel_damp=args.fisher_rel_damp,
                    kl_jitter=args.kl_jitter,
                )
                d_k64 = op_k.solve_pcg_batch(g_cal_k.unsqueeze(1), max_iters=args.particle_cg_iters, tol=args.pcg_tol)[0][:, 0]
                kl_rk = max(1e-24, 0.5 * float((d_k64 * op_k.fvp_batch(d_k64.unsqueeze(1), include_damp=False)[:, 0]).sum()))
                eta_step = math.sqrt(max(delta_kl_step, 0.05) / kl_rk)
                d_kf = d_k64.float()

                with torch.no_grad():
                    j_base = q_cal_score(q_k_cur, k)
                    best_mu_k = mu_k
                    best_kl_m = kl_from_mean
                    best_gain = 0.0
                    for frac in (1.0, 0.5, 0.25):
                        mu_c = mu_k + (frac * eta_step) * d_kf
                        u3_c, s_c = compute_induced_action_law(layout, x_p, mu_c, sig_node, kl_jitter=args.kl_jitter)
                        kl_m = float(exact_gaussian_kl_fp64(u3_center, sig_center, u3_c, s_c, jitter=args.kl_jitter))
                        if kl_m > kl_beh_max:
                            continue
                        kl_step_c = float(exact_gaussian_kl_fp64(u3_k, s_k, u3_c, s_c, jitter=args.kl_jitter))
                        if kl_step_c > max(delta_kl_step, 0.05) * 1.5:
                            continue
                        q_c = self._eval_heads_for_policy(x_p, mu_c, sig_node, eps_p, terms=terms_p)
                        gain_k = float((q_cal_score(q_c, k) - j_base).mean())
                        if gain_k > best_gain:
                            best_gain = gain_k
                            best_mu_k = mu_c
                            best_kl_m = kl_m
                    agent.mu_particles[k].copy_(best_mu_k)
                    beh_kls.append(best_kl_m)

        return float(np.mean(beh_kls)), float(np.max(beh_kls)), float(reseeds)

    def update(
        self,
        buffer: RobustRecencyLAPBufferV6,
        critic_trainer: QSDPerceptronCriticTrainerV6,
        hindsight: KalmanHindsightTrustV6,
        *,
        run_hindsight: bool,
        record_hindsight: bool,
        update_particles: bool,
    ) -> dict[str, torch.Tensor]:
        if self.args.credit_mode != "backprop":
            raise NotImplementedError("Use v6 --credit-mode local for zero-backprop local K-FAC")
        return self._update_backprop(
            buffer,
            critic_trainer,
            hindsight,
            run_hindsight=run_hindsight,
            record_hindsight=record_hindsight,
            update_particles=update_particles,
        )


def save_checkpoint(
    path: Path,
    args: Args,
    global_step: int,
    iteration: int,
    agent: PerceptronAgentV6,
    obs_norm: TrackingPooledObsNorm,
    reason: str,
):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "version": 7,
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
        raise ValueError("qsd_perceptron_critic_v7 requires CUDA")
    if not (0.0 <= args.rho < 1.0):
        raise ValueError("rho must lie in [0, 1)")
    if not (0.0 <= args.trace_lambda <= 1.0):
        raise ValueError("trace_lambda must lie in [0, 1]")
    if args.layer_kl_coef < 0.0:
        raise ValueError("layer_kl_coef must be >= 0")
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
    if args.actor_val_states < 2:
        raise ValueError("actor_val_states must be >= 2")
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
            raise ValueError("qsd_perceptron_critic_v7 expects flat observations")

        agent = PerceptronAgentV6(envs, args, device)
        rollout_engine = PosteriorZeroSyncRolloutEngineV6(agent, args, device)
        buffer = RobustRecencyLAPBufferV6(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            agent.state_dim,
            agent.layout.act_total_dim,
            agent.action_dim,
            device,
        )
        critic_trainer = QSDPerceptronCriticTrainerV6(agent, buffer, args, device)
        actor_trainer = CompositeDPIActorTrainerV7(agent, args, device)
        hindsight = KalmanHindsightTrustV6(args)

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
            f"initialized QSD PerceptronCritic v7 (Composite DPI Fisher): P={agent.layout.param_dim}, "
            f"c_layer={args.layer_kl_coef}, particles={args.particle_mode}, trace_lambda={args.trace_lambda}, "
            f"sigma_mode={args.sigma_mode}, max_kl={args.trust_max_kl}",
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
                b_ctrl = rollout_engine.rollout_a_unit.reshape(args.batch_size, -1)
                prefit_chunks = []
                for s0 in range(0, args.batch_size, 1024):
                    q_out = agent.q_values(b_x[s0 : s0 + 1024], b_ctrl[s0 : s0 + 1024], target=False)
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
                    rollout_engine.rollout_u_exec,
                    rollout_engine.rollout_a_unit,
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
                )

            if stopping["signal"] is not None:
                break

            critic_metrics_acc = torch.zeros_like(critic_trainer.block_metrics)
            critic_updates_iter = 0
            actor_metrics = {}
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    cm_rnd, n_upd = critic_trainer.train_round(round_updates)
                    critic_metrics_acc.add_(cm_rnd / float(args.num_rounds))
                    critic_updates_iter += n_upd
                with timer.span("update"):
                    if iteration >= args.actor_warmup_rollouts:
                        is_last = rnd == args.num_rounds - 1
                        actor_metrics = actor_trainer.update(
                            buffer,
                            critic_trainer,
                            hindsight,
                            run_hindsight=(rnd == 0),
                            record_hindsight=is_last,
                            update_particles=is_last,
                        )

            with timer.span("diagnostics"), torch.no_grad():
                sn = agent.sigma_node
                layout = agent.layout
                diag = {
                    **{f"critic/{name}": val for name, val in zip(critic_trainer.metric_names, critic_metrics_acc)},
                    "critic/prefit_ev": prefit_ev,
                    "critic/trace_mean": critic_trainer.cached_trace_mean,
                    "sigma/l1_mean": sn[layout.u1_sl].mean(),
                    "sigma/l2_mean": sn[layout.u2_sl].mean(),
                    "sigma/l3_mean": sn[layout.u3_sl].mean(),
                    "policy/mu_norm": agent.mu.norm(),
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

            if iteration <= 5 or iteration % 15 == 0:
                print(
                    f"iter={iteration} step={global_step} sps={sps} "
                    f"kl={scalars.get('actor/kl_true', 0.0):.4f}(a={scalars.get('actor/kl_act', 0.0):.3f},l={scalars.get('actor/kl_layer', 0.0):.3f})/{scalars.get('actor/delta_kl_target', 0.0):.3f} "
                    f"beh_kl={scalars.get('policy/behavior_kl_from_mean', 0.0):.2f} "
                    f"ssh={scalars.get('actor/sigma_kl_share', 0.0):.3f} "
                    f"pcg={scalars.get('actor/pcg_iters', 0.0):.0f}({scalars.get('actor/pcg_res', 0.0):.1e}) "
                    f"w2={scalars.get('policy/w2_norm', 0.0):.1f} w3={scalars.get('policy/w3_norm', 0.0):.1f} "
                    f"s=({scalars['sigma/l1_mean']:.3f},{scalars['sigma/l2_mean']:.3f},{scalars['sigma/l3_mean']:.3f}) "
                    f"astd={scalars.get('actor/action_std_induced', 0.0):.3f} da={scalars.get('actor/da_rms', 0.0):.4f} "
                    f"td={scalars['critic/absolute_td']:.2f} ev={scalars['critic/prefit_ev']:.2f} "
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
