# LR-Free Levenberg-Marquardt / Trust-Region Actor H_aa-Pullback BNG (v1) on TD7 Clean v1.
#
# Key ideas & novelty:
#   - Eliminates the arbitrary actor learning rate (--lr-act) completely: takes genuine
#     dimensionless eta=1.0 natural-Newton steps d = (1/L_eff) * H_d^{-1} m_hat across all
#     5 fused SiTU-GLU blocks with exact Cauchy-Schwarz cross-layer scaling L_eff in [1, 5].
#   - Eigenbasis Kronecker representation (A_l = U_A diag(e_A) U_A^T, B_l = U_B diag(e_B) U_B^T)
#     lets adaptive Levenberg-Marquardt damping lam_act take effect immediately on EVERY actor
#     step inside CUDA graphs with zero Cholesky calls, zero lag, and free undamped curvature
#     d^T H_kron d and condition numbers.
#   - Exact conservative Twin-Q LM verification on the minibatch: evaluates Q_obj(theta) =
#     E[min(Q1, Q2)(s, pi_theta(s))] at candidate alpha_1 = min(alpha_tr, delta_a / ||da||_rms),
#     computes exact affine-invariant gain ratio rho = Delta Q_actual / Delta m_pred, executes
#     branchless exact 2-point parabolic ray backtracking when overshooting or entering OOD
#     Twin-Q disagreement, and adapts lam_act in [lam_min, lam_max].
#   - Exploration W_ep ~ MN(M, B_d^{-1}, A_d^{-1}) stays synced with live lam_act and wide
#     c_exp probe calibration so rollout act_std tracks target_act_std cleanly across any lam_act.
#
# Hypothesis: Replacing Adam-scaled lr_act with true eta=1.0 trust-region LM natural steps +
# conservative Twin-Q verification + cross-layer scaling unlocks rapid, scale-invariant Q-ridge
# climbing without OOD hallucination, trunk collapse, or arbitrary LR tuning.

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import signal
import time
from typing import Callable, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.leap_bng import actor_haa_bng_v1 as haa_bng
from cleanrl.leap_bng import td7_clean_v1 as td7
from cleanrl.leap_bng.actor_haa_bng_v1 import (
    ActorBNGHostPolicy,
    _situglu_derivs,
    eval_q_bar_detached,
)
from cleanrl.leap_bng.td7_clean_v1 import (
    SiTUGLUActorLayout,
    TD7CleanAgent,
    TrackingPooledObsNorm,
    _actor_critic_bwd_kernel,
    _actor_critic_fwd_kernel,
    _actor_obj_grad_kernel,
    _actor_state_precomp_kernel,
    _actor_zsa_bwd_kernel,
    _actor_zsa_fwd_kernel,
    _capture_hybrid_graphs,
    _situglu_batched_bwd_dx_kernel,
    _situglu_batched_dw_sqnorm_kernel,
    _situglu_batched_fwd_kernel,
    avg_l1_norm,
    compute_rollout_next_actions,
    evaluate_with_q_telemetry,
    lift_obs_np,
    save_checkpoint,
    transform_obs_torch,
)
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args(td7.Args):
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """experiment name"""
    # ZERO lr_act: genuine eta=1.0 LM / trust-region natural-gradient parameters
    beta_1: float = 0.0
    """first-moment EMA decay for natural-gradient direction (0.0 = pure minibatch LM-Newton)"""
    beta_2: float = 0.05
    """Kronecker curvature EMA decay"""
    lam_init: float = 1e-2
    """initial adaptive Levenberg-Marquardt damping"""
    lam_min: float = 1e-3
    """minimum adaptive LM damping (prevents nullspace blow-up on early flat LN critics)"""
    lam_max: float = 1e2
    """maximum adaptive LM damping"""
    lam_inc_reject: float = 1.5
    """LM damping multiplier when Delta Q_actual <= 0"""
    lam_inc_low: float = 1.25
    """LM damping multiplier when 0 < rho < 0.25"""
    lam_dec_high: float = 0.85
    """LM damping multiplier when rho > 0.75"""
    delta_tr: float = 0.005
    """dimensionless curvature trust-region radius: alpha_tr = min(1, sqrt(2*delta_tr / quad))"""
    delta_a: float = 0.15
    """optional exact action-space RMS step cap on candidate forward pass (0 disables)"""
    grad_obj: Literal["q_min", "q_bar"] = "q_min"
    """actor gradient objective: conservative Twin-Q min or Twin-Q mean"""
    damping_mode: Literal["factored", "exact"] = "factored"
    """Kronecker eigenbasis damping: Martens-Grosse factored or EKFAC exact e_B*e_A + lam"""
    cross_layer_norm: bool = True
    """normalize 5-block Newton step & curvature by exact Cauchy-Schwarz active-layer count L_eff"""
    curv_batch_size: int = 32
    """subsampled states per exact 6x6 action-Hessian update"""
    curv_freq: int = 4
    """actor steps between curvature refreshes"""
    curvature_warmup_steps: int = 20
    """actor steps to accumulate initial curvature before moving mu"""
    explore_mode: Literal["actor_bng", "gauss"] = "actor_bng"
    """rollout exploration mode: episode-coherent Matrix-Normal W_ep or Gaussian"""
    n_eff_act: float = 20_000.0
    """effective sample size scaling exploration covariance"""
    c_exp: float = 1.0
    """initial exploration scale (auto-calibrated to target_act_std)"""
    target_act_std: float = 0.12
    """target rollout action std across exploratory envs 1..E-1"""


def eval_q_twin_detached(
    critic: nn.Module, fixed_encoder: nn.Module, x: torch.Tensor, a: torch.Tensor, f_zs: torch.Tensor
) -> torch.Tensor:
    """Evaluate [Q1, Q2](x, a) with shape [B, 2] and detached critic/encoder weights."""
    fe = fixed_encoder
    zh = F.elu(F.linear(torch.cat([f_zs, a], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
    zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
    zsa = F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())
    if hasattr(critic, "forward_detached_weights"):
        return critic.forward_detached_weights(x, a, zsa, f_zs)
    sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, x.shape[0], -1)
    h = avg_l1_norm(torch.baddbmm(critic.q0.bias.detach(), sa, critic.q0.weight.detach()))
    emb = torch.cat([zsa, f_zs], dim=-1).unsqueeze(0).expand(2, x.shape[0], -1)
    h = F.elu(torch.baddbmm(critic.q1.bias.detach(), torch.cat([h, emb], dim=-1), critic.q1.weight.detach()))
    h = F.elu(torch.baddbmm(critic.q2.bias.detach(), h, critic.q2.weight.detach()))
    return torch.baddbmm(critic.q3.bias.detach(), h, critic.q3.weight.detach()).squeeze(-1).transpose(0, 1)


class LRFreeActorHAABNGOptimizer:
    """LR-free 5-block SiTU-GLU Levenberg-Marquardt Natural Gradient with exact H_aa pullback."""

    # Metrics tensor indices:
    # [0]=hessian_align, [1]=quad_norm, [2]=lm_rho, [3]=alpha_eff,
    # [4]=da_rms_step, [5]=reject_ema, [6]=delta_q_actual, [7]=delta_m_pred,
    # [8]=max_cond, [9]=l_eff
    NUM_METRICS = 10

    def __init__(self, layout: SiTUGLUActorLayout, mu: nn.Parameter, args: Args, device: torch.device):
        self.layout, self.mu, self.args, self.device = layout, mu, args, device
        s, h, m, a = layout.obs_dim, layout.hidden_dim, layout.branch_hidden, layout.act_dim
        self.block_dims = [(2 * m, s), (h, m), (2 * m, h), (h, m), (a, h + 1)]
        f32 = dict(device=device, dtype=torch.float32)

        self.tau_a = torch.zeros((), **f32)
        self.lam_act = torch.tensor(float(args.lam_init), **f32)
        self.m_bufs = [torch.zeros(no, ni, **f32) for no, ni in self.block_dims]
        self.A_ema = [torch.zeros(ni, ni, **f32) for _, ni in self.block_dims]
        self.B_ema = [torch.zeros(no, no, **f32) for no, _ in self.block_dims]

        # Eigenbasis buffers updated strictly in-place so CUDA graphs read fresh curvature
        self.e_A = [torch.zeros(ni, **f32) for _, ni in self.block_dims]
        self.U_A = [torch.eye(ni, **f32) for _, ni in self.block_dims]
        self.e_B = [torch.zeros(no, **f32) for no, _ in self.block_dims]
        self.U_B = [torch.eye(no, **f32) for no, _ in self.block_dims]
        self.pi = [torch.ones((), **f32) for _ in self.block_dims]
        # Preallocated batched-eigh scratch (10xN_max x N_max, padded with distinct negative diag to avoid repeated-eig cusolver failure)
        self._eigh_nmax = max(max(no, ni) for no, ni in self.block_dims)
        pad_diag = -10.0 - torch.arange(self._eigh_nmax, **f32)
        self._eigh_template = torch.diag(pad_diag).unsqueeze(0).repeat(10, 1, 1).contiguous()
        self._eigh_buf = self._eigh_template.clone()

        # Symmetric square-root inverse factors for W_ep exploration & alignment telemetry
        self.L_A_inv = [torch.eye(ni, **f32) for _, ni in self.block_dims]
        self.L_B_invT = [torch.eye(no, **f32) for no, _ in self.block_dims]
        self._eye_act = torch.eye(a, **f32)

        self.actor_step = torch.zeros((), device=device, dtype=torch.int64)
        self.curv_step = 0
        self.metrics = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0], **f32)
        self.total_active_steps = torch.zeros((), **f32)
        self.total_rejected_steps = torch.zeros((), **f32)

        # Preallocated 0-d GPU scalar constants (zero H2D copies during CUDA graph capture)
        self._t_zero = torch.tensor(0.0, **f32)
        self._t_half = torch.tensor(0.5, **f32)
        self._t_one = torch.tensor(1.0, **f32)
        self._t_lam_inc_rej = torch.tensor(float(args.lam_inc_reject), **f32)
        self._t_lam_inc_low = torch.tensor(float(args.lam_inc_low), **f32)
        self._t_lam_dec_high = torch.tensor(float(args.lam_dec_high), **f32)
        self.sync_explore_factors()

    def state_tensors(self) -> list[torch.Tensor]:
        return [
            self.mu,
            self.tau_a,
            self.lam_act,
            self.actor_step,
            self.metrics,
            self.total_active_steps,
            self.total_rejected_steps,
            *self.m_bufs,
        ]

    def split_flat(self, flat: torch.Tensor) -> tuple[torch.Tensor, ...]:
        L = self.layout
        s, h, m, a = L.obs_dim, L.hidden_dim, L.branch_hidden, L.act_dim
        w3b = torch.cat([flat[L.sl_w3].view(a, h), flat[L.sl_b3].view(a, 1)], dim=1)
        return (
            flat[L.sl_gu1].view(2 * m, s),
            flat[L.sl_d1].view(h, m),
            flat[L.sl_gu2].view(2 * m, h),
            flat[L.sl_d2].view(h, m),
            w3b,
        )

    def pack_flat(self, blocks: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        return torch.cat(
            [*(b.reshape(-1) for b in blocks[:4]), blocks[4][:, :-1].reshape(-1), blocks[4][:, -1].reshape(-1)]
        )

    @torch.no_grad()
    def update_tau_a_from_da(self, da_q: torch.Tensor) -> torch.Tensor:
        """Update action-only EMA tau_a = EMA(rms(grad_a Q)) from da_q = -(1/B)*grad_a Q."""
        grad_a_q = -float(da_q.shape[0]) * da_q
        btau = grad_a_q.square().mean().clamp_min(1e-12).sqrt()
        ema = self.args.tau_a_ema
        self.tau_a.copy_(torch.where(self.tau_a <= 0.0, btau, (1.0 - ema) * self.tau_a + ema * btau).clamp_min(1e-3))
        return self.tau_a

    def _linearized_backprop(
        self,
        d_out: torch.Tensor,
        weights: tuple[torch.Tensor, ...],
        dg1_f: torch.Tensor,
        du1_f: torch.Tensor,
        dg2_f: torch.Tensor,
        du2_f: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        gu1, d1, gu2, d2, w3b = weights
        d3 = d_out @ w3b[:, :-1]
        da2 = d3 @ d2
        d2_b = torch.cat([da2 * dg2_f.unsqueeze(0), da2 * du2_f.unsqueeze(0)], dim=-1)
        d1_b = d2_b @ gu2
        da1 = d1_b @ d1
        d0_b = torch.cat([da1 * dg1_f.unsqueeze(0), da1 * du1_f.unsqueeze(0)], dim=-1)
        return (d0_b, d1_b, d2_b, d3, d_out)

    @torch.no_grad()
    def sync_explore_factors(self) -> None:
        """Recompute L_B_invT, L_A_inv, and max_cond from eigenbasis + live lam_act (zero Cholesky)."""
        sqrt_lam = self.lam_act.clamp(self.args.lam_min, self.args.lam_max).sqrt()
        max_cond = torch.ones((), device=self.device, dtype=torch.float32)
        for l in range(5):
            pi_l = self.pi[l]
            d_B = (self.e_B[l] + pi_l * sqrt_lam).clamp_min(1e-12)
            d_A = (self.e_A[l] + sqrt_lam / pi_l).clamp_min(1e-12)
            # F_B @ F_B^T = B_d^{-1},  F_A^T @ F_A = A_d^{-1}
            self.L_B_invT[l].copy_(self.U_B[l] * d_B.rsqrt().unsqueeze(0))
            self.L_A_inv[l].copy_(d_A.rsqrt().unsqueeze(1) * self.U_A[l].T)
            c_B = d_B[-1] / d_B[0]
            c_A = d_A[-1] / d_A[0]
            max_cond = torch.maximum(max_cond, torch.maximum(c_B, c_A))
        self.metrics[8].copy_(max_cond)

    def update_curvature(
        self,
        x: torch.Tensor,
        f_zs: torch.Tensor,
        critic: nn.Module,
        fixed_encoder: nn.Module,
        *,
        init_tau_if_zero: bool = False,
        compute_align: bool = True,
    ) -> None:
        args, B, A = self.args, x.shape[0], self.layout.act_dim
        B_h = min(args.curv_batch_size, B)
        with torch.no_grad():
            weights = self.split_flat(self.mu.detach())
            gu1, d1, gu2, d2, w3b = weights
            g1, u1 = F.linear(x, gu1).chunk(2, dim=-1)
            a1 = situ_glu(g1, u1)
            h1 = F.linear(a1, d1)
            g2, u2 = F.linear(h1, gu2).chunk(2, dim=-1)
            a2 = situ_glu(g2, u2)
            h2 = F.linear(a2, d2)
            h2_aug = torch.cat([h2, torch.ones((B, 1), device=x.device, dtype=x.dtype)], dim=-1)
            u_pre = F.linear(h2_aug, w3b)
            x_acts = (x, a1, h1, a2, h2_aug)
            A_hats = [(act.T @ act) * (1.0 / B) for act in x_acts]
            dg1_f, du1_f = _situglu_derivs(g1[:B_h], u1[:B_h])
            dg2_f, du2_f = _situglu_derivs(g2[:B_h], u2[:B_h])

        with torch.enable_grad():
            a_var = u_pre[:B_h].clamp(-1.0, 1.0).detach().requires_grad_(True)
            q_bar = eval_q_bar_detached(critic, fixed_encoder, x[:B_h], a_var, f_zs[:B_h])
            (grad_a,) = torch.autograd.grad(q_bar.sum(), a_var, create_graph=True)
            H_aa = torch.stack(
                [torch.autograd.grad(grad_a[:, j].sum(), a_var, retain_graph=(j < A - 1))[0] for j in range(A)],
                dim=1,
            )

        with torch.no_grad():
            grad_a_det = grad_a.detach()
            if init_tau_if_zero:
                btau = grad_a_det.square().mean().clamp_min(1e-12).sqrt().clamp_min(1e-3)
                self.tau_a.copy_(torch.where(self.tau_a <= 0.0, btau, self.tau_a))
            tau = self.tau_a.clamp_min(1e-3)

            H_neg = -0.5 * (H_aa + H_aa.transpose(-1, -2)) / tau
            evals, evecs = torch.linalg.eigh(H_neg)
            V = evecs * evals.clamp_min(0.0).sqrt().unsqueeze(-2)
            u_sub = u_pre[:B_h]
            active = (~(((u_sub >= 1.0) & (grad_a_det > 0.0)) | ((u_sub <= -1.0) & (grad_a_det < 0.0)))).to(x.dtype)
            V_modes = V.permute(2, 0, 1).contiguous() * active.unsqueeze(0)

            d_blocks = self._linearized_backprop(V_modes, weights, dg1_f, du1_f, dg2_f, du2_f)
            B_hats = [(db.reshape(-1, db.shape[-1]).T @ db.reshape(-1, db.shape[-1])) * (1.0 / B_h) for db in d_blocks]

            self.curv_step += 1
            b2 = args.beta_2
            bc2 = 1.0 - (1.0 - b2) ** self.curv_step
            self._eigh_buf.copy_(self._eigh_template)
            for l, (n_out, n_in) in enumerate(self.block_dims):
                self.A_ema[l].mul_(1.0 - b2).add_(A_hats[l], alpha=b2)
                self.B_ema[l].mul_(1.0 - b2).add_(B_hats[l], alpha=b2)
                A_l = 0.5 * (self.A_ema[l] + self.A_ema[l].T) / bc2
                B_l = 0.5 * (self.B_ema[l] + self.B_ema[l].T) / bc2
                pi_l = torch.sqrt(
                    (B_l.diagonal().sum() / n_out).clamp_min(1e-8) / (A_l.diagonal().sum() / n_in).clamp_min(1e-8)
                ).clamp(1e-4, 1e4)
                self.pi[l].copy_(pi_l)
                self._eigh_buf[l, :n_out, :n_out].copy_(B_l)
                self._eigh_buf[5 + l, :n_in, :n_in].copy_(A_l)

            try:
                ev_all, U_all = torch.linalg.eigh(self._eigh_buf)
            except torch._C._LinAlgError:
                ev64, U64 = torch.linalg.eigh(self._eigh_buf.to(torch.float64))
                ev_all, U_all = ev64.to(torch.float32), U64.to(torch.float32)
            nmax = self._eigh_nmax
            for l, (n_out, n_in) in enumerate(self.block_dims):
                off_B = nmax - n_out
                off_A = nmax - n_in
                self.e_B[l].copy_(ev_all[l, off_B:].clamp_min(0.0))
                self.U_B[l].copy_(U_all[l, :n_out, off_B:])
                self.e_A[l].copy_(ev_all[5 + l, off_A:].clamp_min(0.0))
                self.U_A[l].copy_(U_all[5 + l, :n_in, off_A:])

            self.sync_explore_factors()

            if compute_align:
                E_modes = self._eye_act.unsqueeze(1).expand(A, B_h, A) * active.unsqueeze(0)
                e_blocks = self._linearized_backprop(E_modes, weights, dg1_f, du1_f, dg2_f, du2_f)
                tr_H_Sigma = torch.zeros(B_h, device=self.device, dtype=torch.float32)
                tr_Sigma = torch.zeros(B_h, device=self.device, dtype=torch.float32)
                for l in range(5):
                    q_x = (x_acts[l][:B_h] @ self.L_A_inv[l].T).square().sum(dim=-1)
                    tr_H_Sigma.add_(q_x * (d_blocks[l] @ self.L_B_invT[l]).square().sum(dim=(0, 2)))
                    tr_Sigma.add_(q_x * (e_blocks[l] @ self.L_B_invT[l]).square().sum(dim=(0, 2)))
                tr_H = V_modes.square().sum(dim=(0, 2))
                a_act_mean = active.sum(dim=-1).mean().clamp_min(1.0)
                iso_cost = (tr_Sigma.mean() / a_act_mean) * tr_H.mean()
                self.metrics[0].copy_(tr_H_Sigma.mean() / iso_cost.clamp_min(1e-12))

    @torch.no_grad()
    def compute_max_cond(self) -> torch.Tensor:
        self.sync_explore_factors()
        return self.metrics[8]

    @torch.no_grad()
    def apply_lm_step(
        self,
        grad_flat: torch.Tensor,
        x: torch.Tensor,
        a_0: torch.Tensor,
        q_min_0: torch.Tensor,
        eval_q_min_fn: Callable[[torch.Tensor], torch.Tensor],
        actor_fwd_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Branchless, zero-.item(), CUDA-graph-safe LR-free LM natural-gradient step.

        Args:
            grad_flat: grad_theta(-Q_grad.mean()) (loss gradient, i.e. negative ascent grad).
            x: [B, S] batch observations.
            a_0: [B, A] current actor actions pi(x; mu) (detached).
            q_min_0: scalar E[min(Q1, Q2)(x, a_0)] (already evaluated in forward pass).
            eval_q_min_fn: fast no-grad callable (a_cand [B, A]) -> scalar E[min(Q1, Q2)(x, a_cand)].
            actor_fwd_fn: optional compiled (x, w_flat) -> actions [B, A].
        """
        args = self.args
        self.actor_step.add_(1)
        t_f = self.actor_step.to(torch.float32)
        tau = self.tau_a.clamp_min(1e-3)
        lam = self.lam_act.clamp(args.lam_min, args.lam_max)
        sqrt_lam = lam.sqrt()

        # Ascent gradient g_pos = grad_theta(+Q) = -grad_flat
        g_pos_blocks = self.split_flat(-grad_flat)
        inv_tau = 1.0 / tau
        b1 = float(args.beta_1)
        if b1 > 0.0:
            bc1 = (1.0 - torch.exp(t_f * math.log(b1))).clamp_min(1e-8)
            one_minus_b1 = 1.0 - b1

        d_raw_blocks: list[torch.Tensor] = []
        q_m_list: list[torch.Tensor] = []
        c_undamp_list: list[torch.Tensor] = []
        d1_norm_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        factored = args.damping_mode == "factored"

        for l in range(5):
            g_sc = g_pos_blocks[l] * inv_tau
            if b1 > 0.0:
                self.m_bufs[l].mul_(b1).add_(g_sc, alpha=one_minus_b1)
                m_hat = self.m_bufs[l] / bc1
            else:
                m_hat = g_sc

            U_B, U_A = self.U_B[l], self.U_A[l]
            e_B, e_A = self.e_B[l], self.e_A[l]
            M_eig = U_B.T @ m_hat @ U_A
            if factored:
                pi_l = self.pi[l]
                denom = (e_B + pi_l * sqrt_lam).unsqueeze(1) * (e_A + sqrt_lam / pi_l).unsqueeze(0)
            else:
                denom = e_B.unsqueeze(1) * e_A.unsqueeze(0) + lam
            D_eig = M_eig / denom.clamp_min(1e-12)
            D_l = U_B @ D_eig @ U_A.T
            d_raw_blocks.append(D_l)

            q_m_list.append((M_eig * D_eig).sum().clamp_min(0.0))
            c_undamp_list.append((D_eig.square() * (e_B.unsqueeze(1) * e_A.unsqueeze(0))).sum().clamp_min(0.0))
            d1_norm_sum = d1_norm_sum + (g_sc * D_l).sum()

        sum_q_m = q_m_list[0] + q_m_list[1] + q_m_list[2] + q_m_list[3] + q_m_list[4]
        sum_sqrt_q = (
            q_m_list[0].clamp_min(1e-18).sqrt()
            + q_m_list[1].clamp_min(1e-18).sqrt()
            + q_m_list[2].clamp_min(1e-18).sqrt()
            + q_m_list[3].clamp_min(1e-18).sqrt()
            + q_m_list[4].clamp_min(1e-18).sqrt()
        )
        l_eff = (sum_sqrt_q.square() / sum_q_m.clamp_min(1e-12)).clamp(1.0, 5.0)

        if args.cross_layer_norm:
            layer_scale = 1.0 / l_eff
            sum_sqrt_c = (
                c_undamp_list[0].clamp_min(1e-18).sqrt()
                + c_undamp_list[1].clamp_min(1e-18).sqrt()
                + c_undamp_list[2].clamp_min(1e-18).sqrt()
                + c_undamp_list[3].clamp_min(1e-18).sqrt()
                + c_undamp_list[4].clamp_min(1e-18).sqrt()
            )
            d2_norm = (layer_scale * sum_sqrt_c).square()
        else:
            layer_scale = torch.ones((), device=self.device, dtype=torch.float32)
            d2_norm = c_undamp_list[0] + c_undamp_list[1] + c_undamp_list[2] + c_undamp_list[3] + c_undamp_list[4]

        d_flat = self.pack_flat(d_raw_blocks) * layer_scale
        quad_m = sum_q_m * layer_scale
        d1_norm = d1_norm_sum * layer_scale
        d1_pos = d1_norm.clamp_min(0.0)

        # Genuine eta=1.0 trust-region radius (ZERO lr_act!)
        active = (self.actor_step > args.curvature_warmup_steps) & (quad_m > 1e-12)
        active_f = active.to(torch.float32)
        alpha_tr = torch.sqrt(2.0 * args.delta_tr / quad_m.clamp_min(1e-12)).clamp_max(1.0)
        alpha_0 = alpha_tr * active_f

        fwd = actor_fwd_fn if actor_fwd_fn is not None else (
            lambda xin, w: self.layout.forward_single(xin, w, "proj_box")
        )
        mu_cur = self.mu.detach()

        # Candidate 1 + optional exact action-space displacement cap ||da||_rms <= delta_a
        mu_probe = mu_cur + alpha_0 * d_flat
        a_probe = fwd(x, mu_probe)
        da_rms_probe = (a_probe - a_0).square().mean().clamp_min(1e-12).sqrt()
        if args.delta_a > 0.0:
            scale_a = (args.delta_a / da_rms_probe).clamp_max(1.0)
            alpha_1 = alpha_0 * scale_a
            mu_1 = mu_cur + alpha_1 * d_flat
            a_1 = fwd(x, mu_1)
            da_rms_1 = (a_1 - a_0).square().mean().clamp_min(1e-12).sqrt()
        else:
            alpha_1 = alpha_0
            a_1 = a_probe
            da_rms_1 = da_rms_probe

        # Conservative Twin-Q evaluation at Candidate 1 + exact dimensionless LM gain ratio rho
        q_min_1 = eval_q_min_fn(a_1)
        delta_q_1 = q_min_1 - q_min_0
        delta_q_1_norm = delta_q_1 * inv_tau
        delta_m_1_norm = torch.maximum(alpha_1 * d1_pos - 0.5 * alpha_1 * alpha_1 * d2_norm, 0.25 * alpha_1 * d1_pos)
        rho_1 = delta_q_1_norm / delta_m_1_norm.clamp_min(1e-8)

        # Exact 2-point parabolic backtrack along ray d (Candidate 2, branchless & CUDA-graph safe)
        denom_norm = (alpha_1 * d1_pos - delta_q_1_norm).clamp_min(1e-8)
        alpha_2 = torch.minimum((0.5 * alpha_1 * alpha_1 * d1_pos / denom_norm).clamp_min(0.0), 0.5 * alpha_1)
        a_2 = fwd(x, mu_cur + alpha_2 * d_flat)
        da_rms_2 = (a_2 - a_0).square().mean().clamp_min(1e-12).sqrt()
        q_min_2 = eval_q_min_fn(a_2)
        delta_q_2 = q_min_2 - q_min_0

        # Branchless step selection:
        #   - If delta_q_1 <= 0: use alpha_2 iff delta_q_2 > 0, else reject (0)
        #   - If delta_q_1 > 0 and rho_1 < 0.25 and delta_q_2 > delta_q_1: use alpha_2 (peak backtrack)
        #   - Otherwise: accept alpha_1
        use_c1 = active & (delta_q_1 > 0.0) & (~((rho_1 < 0.25) & (delta_q_2 > delta_q_1)))
        use_c2 = active & (~use_c1) & (delta_q_2 > 0.0)
        alpha_eff = torch.where(use_c1, alpha_1, torch.where(use_c2, alpha_2, self._t_zero))
        da_rms_eff = torch.where(use_c1, da_rms_1, torch.where(use_c2, da_rms_2, self._t_zero))
        delta_q_eff = torch.where(use_c1, delta_q_1, torch.where(use_c2, delta_q_2, self._t_zero))
        rejected = active & (~use_c1) & (~use_c2)

        # Apply accepted parameter update
        self.mu.add_(d_flat * alpha_eff)

        # Gently damp stale momentum if step was rejected
        if b1 > 0.0:
            m_keep = torch.where(rejected, self._t_half, self._t_one)
            for l in range(5):
                self.m_bufs[l].mul_(m_keep)

        # 4-regime adaptive LM damping update (strictly gated on active steps, zero H2D copies)
        lam_mult_active = torch.where(
            delta_q_1 <= 0.0,
            self._t_lam_inc_rej,
            torch.where(
                rho_1 < 0.25,
                self._t_lam_inc_low,
                torch.where(rho_1 > 0.75, self._t_lam_dec_high, self._t_one),
            ),
        )
        lam_mult = torch.where(active, lam_mult_active, self._t_one)
        self.lam_act.copy_((self.lam_act * lam_mult).clamp(args.lam_min, args.lam_max))

        # Update GPU-resident telemetry (zero host sync)
        rej_f = rejected.to(torch.float32)
        self.total_active_steps.add_(active_f)
        self.total_rejected_steps.add_(rej_f)
        self.metrics[1].copy_(quad_m.clamp_min(0.0).sqrt())
        self.metrics[2].copy_(torch.where(active, rho_1.clamp(-10.0, 10.0), self.metrics[2]))
        self.metrics[3].copy_(alpha_eff)
        self.metrics[4].copy_(da_rms_eff)
        self.metrics[5].copy_(torch.where(active, 0.95 * self.metrics[5] + 0.05 * rej_f, self.metrics[5]))
        self.metrics[6].copy_(delta_q_eff)
        self.metrics[7].copy_(delta_m_1_norm * tau)
        self.metrics[9].copy_(l_eff)

    def direct_step(
        self,
        x: torch.Tensor,
        f_zs: torch.Tensor,
        critic: nn.Module,
        fixed_encoder: nn.Module,
        *,
        step_idx: int | None = None,
    ) -> float:
        """Standalone LR-free LM-BNG actor step for checkpoint benchmarks and unit tests."""
        a_0 = self.layout.forward_single(x, self.mu, "proj_box")
        a_leaf = a_0.detach().requires_grad_(True)
        q_twin = eval_q_twin_detached(critic, fixed_encoder, x, a_leaf, f_zs)
        q_min = q_twin.min(dim=1).values
        q_obj_grad = q_min if self.args.grad_obj == "q_min" else q_twin.mean(dim=1)
        (da_q,) = torch.autograd.grad(-q_obj_grad.mean(), (a_leaf,))
        self.update_tau_a_from_da(da_q)
        (g_flat,) = torch.autograd.grad(a_0, (self.mu,), grad_outputs=(da_q,))

        cur_t = int(self.actor_step.item()) if step_idx is None else step_idx
        if cur_t % self.args.curv_freq == 0 or self.curv_step == 0:
            self.update_curvature(x, f_zs, critic, fixed_encoder)

        q_min_0 = q_min.detach().mean()

        def _eval_q_min(a_cand: torch.Tensor) -> torch.Tensor:
            return eval_q_twin_detached(critic, fixed_encoder, x, a_cand, f_zs).min(dim=1).values.mean()

        self.apply_lm_step(g_flat, x, a_0.detach(), q_min_0, _eval_q_min)
        return float(q_min_0.item())


class LRFreeActorBNGHostPolicy(ActorBNGHostPolicy):
    """Host mirror keeping W_ep synced with live adaptive lam_act and wide c_exp calibration."""

    @torch.no_grad()
    def refresh(self) -> None:
        if self.explore_mode == "actor_bng":
            self.bng.sync_explore_factors()
        super().refresh()

    def calibrate_on_probe(self, x_probe_np: np.ndarray) -> None:
        """Keep rollout act_std tightly near target_act_std across any adaptive lam_act."""
        if self.explore_mode != "actor_bng" or self.target_act_std <= 0.0 or self.num_envs <= 1:
            return
        a_mu = self.forward_single(x_probe_np, self.mu_np)
        n_iters = 3 if not self._did_initial_cal else 2
        for it in range(n_iters):
            sq = sum(
                float(np.mean((self.forward_single(x_probe_np, self.w_env[e]) - a_mu) ** 2))
                for e in range(1, self.num_envs)
            )
            pred_std = math.sqrt(max(sq / (self.num_envs - 1), 1e-12))
            if pred_std <= 1e-6:
                break
            far = (not self._did_initial_cal) or (pred_std > 1.35 * self.target_act_std) or (pred_std < 0.70 * self.target_act_std)
            if it > 0 and not far:
                break
            rate = 1.0 if far else 0.5
            self.c_exp = float(np.clip(self.c_exp * ((self.target_act_std / pred_std) ** rate), 1e-3, 1e3))
            self._rebuild_w_env()
        self._did_initial_cal = True


class LRFreeActorHAABNGAgent(TD7CleanAgent):
    """TD7CleanAgent replacing ONLY the actor optimizer with LR-free LM H_aa-BNG."""

    def _init_engine(self, maybe_compile) -> None:
        want_graphs = self.args.use_cuda_graphs
        self.args.use_cuda_graphs = False
        super()._init_engine(maybe_compile)
        self.args.use_cuda_graphs = want_graphs

        self._actor_fwd_w_compiled = maybe_compile(self._actor_fwd_with_w_fn)
        if self.use_triton_critic:
            self._ab_q_cand = torch.zeros(self._B, 2, device=self.device, dtype=torch.float32)
            self._q_min_dq_compiled = maybe_compile(self._q_min_dq_fn)
        else:
            self._actor_fwd_compiled = maybe_compile(self._actor_fwd_fn)
            self._actor_q_twin_compiled = maybe_compile(self._actor_q_twin_fn)
            self._eval_q_min_pt_compiled = maybe_compile(self._eval_q_min_pt_fn)

        self.bng = LRFreeActorHAABNGOptimizer(self.layout, self.mu, self.args, self.device)
        B = self.args.batch_size
        self._curv_x = torch.zeros(B, self.obs_dim, device=self.device, dtype=torch.float32)
        self._curv_fzs = torch.zeros(B, self.args.zs_dim, device=self.device, dtype=torch.float32)
        self._single_actor_since_curv = 0

        self.graph_block_size = max(1, int(self.args.curv_freq) * int(self.args.policy_freq))
        self._step_critic = self._make_single_step(update_actor=False)
        self._step_both = self._make_single_step(update_actor=True)
        self._step_block = self._make_block_step(self.graph_block_size)

        if want_graphs:
            custom_objs = ([self.encoder_opt] if self.use_triton_encoder else []) + (
                [self.critic_opt, self.actor_opt] if self.use_triton_critic else []
            )
            torch_opts = ([] if self.use_triton_encoder else [self.encoder_optimizer]) + (
                [] if self.use_triton_critic else [self.critic_optimizer]
            )
            state_tensors = [
                self.replay.priority,
                self.replay.max_priority,
                self.running_max,
                self.running_min,
                self.tau_a,
                self.metrics,
                self._curv_x,
                self._curv_fzs,
                *self.bng.state_tensors(),
            ]
            step_fns = [self._step_critic, self._step_both] + ([self._step_block] if self.graph_block_size > 1 else [])
            self._graphs = _capture_hybrid_graphs(step_fns, custom_objs, torch_opts, state_tensors, warmup=3)

    def _actor_fwd_with_w_fn(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.layout.forward_single(x, w, "proj_box")

    def _q_min_dq_fn(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q0, q1 = q[:, 0], q[:, 1]
        w0 = torch.where(q0 < q1, 1.0, torch.where(q0 > q1, 0.0, 0.5))
        w1 = 1.0 - w0
        dq = torch.stack([w0, w1], dim=1) * (-1.0 / float(self._B))
        loss_q = -torch.minimum(q0, q1).mean()
        return dq, loss_q

    def _actor_q_twin_fn(
        self, a_in: torch.Tensor, x: torch.Tensor, f_zs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zsa_0 = self.fixed_encoder.zsa(f_zs, a_in)
        q_0 = self.critic.forward_detached_weights(x, a_in, zsa_0, f_zs)
        loss_q = -q_0.min(dim=1).values.mean() if self.args.grad_obj == "q_min" else -q_0.mean()
        return loss_q, q_0.detach()

    def _eval_q_min_pt_fn(self, x: torch.Tensor, a_cand: torch.Tensor, f_zs: torch.Tensor) -> torch.Tensor:
        zsa = self.fixed_encoder.zsa(f_zs, a_cand)
        q = self.critic.forward_detached_weights(x, a_cand, zsa, f_zs)
        return q.min(dim=1).values.mean()

    def make_host_policy(self, num_envs: int) -> LRFreeActorBNGHostPolicy:
        return LRFreeActorBNGHostPolicy(self, num_envs)

    def _run_actor_step_triton(
        self,
        x_sl: torch.Tensor,
        x_bf_sl: torch.Tensor,
        a_rep_sl: torch.Tensor,
        fzs_bf_sl: torch.Tensor,
        fzsa_bf_sl: torch.Tensor,
        zsa1_base_sl: torch.Tensor,
        act_step_off: int,
        *,
        record_metrics: bool,
    ) -> None:
        args, B, L = self.args, self._B, self.layout
        n_blk_b, sit_blk = B // 16, (32 if B % 32 == 0 else 16)
        n_sit_b, S, A = B // sit_blk, self.obs_dim, self.act_dim
        SA, cv, cm = S + A, self.critic_opt.shadow_views, self.critic_opt.master_views
        sl = L.slices
        _situglu_batched_fwd_kernel[(1, n_sit_b)](
            x_sl, self.mu, self._aa_g1, self._aa_u1, self._aa_a1, self._aa_h1,
            self._aa_g2, self._aa_u2, self._aa_a2, self._aa_h2, self._aa_u, self._aa_a,
            IS_PROJ_BOX=True, B=B, P_DIM=L.total_params, S_DIM=S, S_PAD=self._S_PAD,
            H_DIM=L.hidden_dim, H_PAD=self._H_PAD, M_DIM=L.branch_hidden, M_PAD=self._M_PAD,
            A_DIM=A, A_PAD=self._A_PAD, OFF_G1=sl["g1"].start, OFF_U1=sl["u1"].start, OFF_D1=sl["d1"].start,
            OFF_G2=sl["g2"].start, OFF_U2=sl["u2"].start, OFF_D2=sl["d2"].start,
            OFF_W3=sl["w3"].start, OFF_B3=sl["b3"].start, BLOCK_B=sit_blk, num_warps=4,
        )
        _actor_state_precomp_kernel[(n_blk_b,)](
            x_bf_sl, fzs_bf_sl, cv["q0.weight"], cv["q0.bias"], cv["q1.weight"], cv["q1.bias"],
            self._dummy_f16, self._dummy_f16, self._ab_q0x, self._ab_q1zs, self._dummy_f32, self.metrics,
            HAS_EPINET=False, USE_PHI=False, RECORD_METRICS=record_metrics,
            B=B, S_DIM=S, S_PAD=self._S_PAD, SA_DIM=SA, EPI_IN_DIM=SA, BLOCK_B=16, num_warps=8,
        )
        _actor_zsa_fwd_kernel[(n_blk_b,)](
            self._aa_a, zsa1_base_sl, self._fenc_zsa1w_bf, self._fenc_zsa2w_bf, self._fenc_zsa2b_bf,
            self._fenc_zsa3w_bf, self._fenc_zsa3b_bf, self._ab_zp1, self._ab_zh1, self._ab_zp2,
            self._ab_zh2, self._ab_zsa, B=B, A_DIM=A, A_PAD=self._A_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM,
            BLOCK_B=16, num_warps=8,
        )
        _actor_critic_fwd_kernel[(2, n_blk_b)](
            self._aa_a, self._ab_zsa, self._ab_q0x, self._ab_q1zs, cv["q0.weight"], cv["q1.weight"],
            cv["q2.weight"], cv["q2.bias"], cm["q3.weight"], cm["q3.bias"], self._ab_p0, self._ab_d0i,
            self._ab_h0, self._ab_p1, self._ab_h1, self._ab_p2, self._ab_h2, self._ab_q,
            N=B, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD, SA_DIM=SA, BLOCK_B=16, num_warps=8, num_stages=2,
        )
        if args.grad_obj == "q_min":
            dq, loss_q = self._q_min_dq_compiled(self._ab_q)
            self._ab_dq.copy_(dq)
            if record_metrics:
                self.metrics[6].copy_(loss_q)
        else:
            _actor_obj_grad_kernel[(n_blk_b,)](
                self._ab_q, self._dummy_f32, self._aa_a, self._dummy_f32, self._dummy_f32, self._dummy_f32,
                self._ab_dq, self._dummy_f32, self._dummy_f32, self.metrics, 0.0, 1.0, 0.0,
                MODE=0, K_MODES=1, RECORD_METRICS=record_metrics, B=B, A_DIM=A, A_PAD=self._A_PAD,
                DZ=1, DZ_PAD=16, BLOCK_B=16, num_warps=4,
            )
        q_min_0 = self._ab_q.min(dim=1).values.mean()
        _actor_critic_bwd_kernel[(2, n_blk_b)](
            cv["q0.weight"], cv["q1.weight"], cv["q2.weight"], cm["q3.weight"], self._ab_p0, self._ab_d0i,
            self._ab_h0, self._ab_p1, self._ab_p2, self._ab_dq, self._ab_dp2, self._ab_dp1, self._ab_dp0,
            self._ab_dzsa, self._ab_daq, N=B, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD, SA_DIM=SA,
            BLOCK_B=16, num_warps=8, num_stages=2,
        )
        _actor_zsa_bwd_kernel[(n_blk_b,)](
            self._fenc_zsa3w_bf, self._fenc_zsa2w_bf, self._fenc_zsa1w_bf, self._ab_zp2, self._ab_zp1,
            self._ab_dzsa, self._ab_daq, self._ab_dzp2, self._ab_dzp1, self._ab_da_all, SUM_WITH_Q=True,
            N=B, B=B, A_DIM=A, A_PAD=self._A_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM, BLOCK_B=16, num_warps=8, num_stages=2,
        )
        self.bng.update_tau_a_from_da(self._ab_da_all)
        if args.nonlocal_pull:
            _actor_critic_fwd_kernel[(2, n_blk_b)](
                a_rep_sl, fzsa_bf_sl, self._ab_q0x, self._ab_q1zs, cv["q0.weight"], cv["q1.weight"],
                cv["q2.weight"], cv["q2.bias"], cm["q3.weight"], cm["q3.bias"], self._ab_p0, self._ab_d0i,
                self._ab_h0, self._ab_p1, self._ab_h1, self._ab_p2, self._ab_h2, self._ab_q_rep,
                N=B, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD, SA_DIM=SA, BLOCK_B=16, num_warps=8, num_stages=2,
            )
            da_total, new_tau, loss_nl, jump_frac, w_mean, grad_ratio = self._nl_triton_compiled(
                self._ab_q_rep, self._ab_q, self._aa_a, a_rep_sl, self._ab_da_all, self.tau_a
            )
            self.tau_a.copy_(new_tau)
            self._ab_da_all.copy_(da_total)
            if record_metrics:
                self.metrics[6].add_(loss_nl)
                self.metrics[9].copy_(jump_frac)
                self.metrics[10].copy_(w_mean)
                self.metrics[11].copy_(grad_ratio)
        _situglu_batched_bwd_dx_kernel[(1, n_sit_b)](
            self._ab_da_all, self._aa_u, self._aa_a, self._aa_g2, self._aa_u2, self._aa_g1, self._aa_u1,
            self.mu, self._aa_du, self._aa_dh2, self._aa_dg2, self._aa_du2, self._aa_dh1, self._aa_dg1,
            self._aa_du1, self._act_sqnorm, IS_PROJ_BOX=True, B=B, P_DIM=L.total_params,
            H_DIM=L.hidden_dim, H_PAD=self._H_PAD, M_DIM=L.branch_hidden, M_PAD=self._M_PAD,
            A_DIM=A, A_PAD=self._A_PAD, OFF_D1=sl["d1"].start, OFF_G2=sl["g2"].start, OFF_U2=sl["u2"].start,
            OFF_D2=sl["d2"].start, OFF_W3=sl["w3"].start, BLOCK_B=sit_blk, num_warps=4,
        )
        _situglu_batched_dw_sqnorm_kernel[(1, 7)](
            x_sl, self._aa_a1, self._aa_h1, self._aa_a2, self._aa_h2, self._aa_dg1, self._aa_du1, self._aa_dh1,
            self._aa_dg2, self._aa_du2, self._aa_dh2, self._aa_du, self.actor_opt.grads[0], self._act_sqnorm,
            B=B, DW_K=self._DW_K, P_DIM=L.total_params, S_DIM=S, S_PAD=self._S_PAD,
            H_DIM=L.hidden_dim, H_PAD=self._H_PAD, M_DIM=L.branch_hidden, M_PAD=self._M_PAD,
            A_DIM=A, A_PAD=self._A_PAD, OFF_G1=sl["g1"].start, OFF_U1=sl["u1"].start, OFF_D1=sl["d1"].start,
            OFF_G2=sl["g2"].start, OFF_U2=sl["u2"].start, OFF_D2=sl["d2"].start,
            OFF_W3=sl["w3"].start, OFF_B3=sl["b3"].start, num_warps=4,
        )

        # Fast 2-kernel no-grad Twin-Q min evaluation reusing precomputed q0_x, q1_zs, zsa1_base
        def _eval_q_min_triton(a_cand: torch.Tensor) -> torch.Tensor:
            a_c = a_cand.contiguous()
            _actor_zsa_fwd_kernel[(n_blk_b,)](
                a_c, zsa1_base_sl, self._fenc_zsa1w_bf, self._fenc_zsa2w_bf, self._fenc_zsa2b_bf,
                self._fenc_zsa3w_bf, self._fenc_zsa3b_bf, self._ab_zp1, self._ab_zh1, self._ab_zp2,
                self._ab_zh2, self._ab_zsa, B=B, A_DIM=A, A_PAD=self._A_PAD, ZSA_IN_DIM=self._ZSA_IN_DIM,
                BLOCK_B=16, num_warps=8,
            )
            _actor_critic_fwd_kernel[(2, n_blk_b)](
                a_c, self._ab_zsa, self._ab_q0x, self._ab_q1zs, cv["q0.weight"], cv["q1.weight"],
                cv["q2.weight"], cv["q2.bias"], cm["q3.weight"], cm["q3.bias"], self._ab_p0, self._ab_d0i,
                self._ab_h0, self._ab_p1, self._ab_h1, self._ab_p2, self._ab_h2, self._ab_q_cand,
                N=B, B=B, S_DIM=S, A_DIM=A, A_PAD=self._A_PAD, SA_DIM=SA, BLOCK_B=16, num_warps=8, num_stages=2,
            )
            return self._ab_q_cand.min(dim=1).values.mean()

        self.bng.apply_lm_step(
            self.actor_opt.grads[0],
            x_sl,
            self._aa_a,
            q_min_0,
            _eval_q_min_triton,
            actor_fwd_fn=self._actor_fwd_w_compiled,
        )
        if record_metrics:
            self._curv_x.copy_(x_sl)
            self._curv_fzs.copy_(fzs_bf_sl.float())

    def _run_pt_online_step(self, ind, x, a, f_zs, f_zsa, q_targ, update_actor: bool, record_metrics: bool) -> None:
        args = self.args
        self.critic_optimizer.zero_grad(set_to_none=False)
        critic_loss, td, q_mean = self._critic_loss_compiled(x, a, f_zsa, f_zs, q_targ)
        critic_loss.backward()
        self.critic_optimizer.step()
        with torch.no_grad():
            td_max = td.max(dim=1).values
            priority = td_max.clamp_min(args.min_priority).pow(args.lap_alpha)
            self.replay.priority[ind] = priority
            torch.maximum(self.replay.max_priority, priority.max(), out=self.replay.max_priority)
            if record_metrics:
                self.metrics[1].copy_(critic_loss.detach())
                self.metrics[2].copy_(q_mean)
                self.metrics[3].copy_(td.mean())
                self.metrics[4].copy_((td_max <= args.min_priority).float().mean())
        if update_actor:
            a_0 = self._actor_fwd_compiled(x)
            a_leaf = a_0.detach().requires_grad_(True)
            loss_q, q_twin_0 = self._actor_q_twin_compiled(a_leaf, x, f_zs)
            (da_q,) = torch.autograd.grad(loss_q, (a_leaf,))
            self.bng.update_tau_a_from_da(da_q)
            if args.nonlocal_pull:
                with torch.no_grad():
                    da_total, new_tau, loss_nl, jf, wm, gr = self._nl_pt_compiled(
                        x, a, f_zsa, f_zs, a_0.detach(), q_twin_0.mean(dim=1), da_q, self.tau_a
                    )
                    self.tau_a.copy_(new_tau)
                    if record_metrics:
                        self.metrics[6].copy_(loss_q.detach() + loss_nl)
                        self.metrics[9].copy_(jf)
                        self.metrics[10].copy_(wm)
                        self.metrics[11].copy_(gr)
            else:
                da_total = da_q
                if record_metrics:
                    self.metrics[6].copy_(loss_q.detach())
            (g_flat,) = torch.autograd.grad(a_0, (self.mu,), grad_outputs=(da_total,))
            q_min_0 = q_twin_0.min(dim=1).values.mean()

            def _eval_q_min_pt(a_cand: torch.Tensor) -> torch.Tensor:
                return self._eval_q_min_pt_compiled(x, a_cand, f_zs)

            self.bng.apply_lm_step(
                g_flat,
                x,
                a_0.detach(),
                q_min_0,
                _eval_q_min_pt,
                actor_fwd_fn=self._actor_fwd_w_compiled,
            )
            if record_metrics:
                self._curv_x.copy_(x)
                self._curv_fzs.copy_(f_zs)

    def run_updates(self, num_updates: int) -> None:
        if self.bng.curv_step == 0 and self.replay.size >= self.args.batch_size:
            with torch.no_grad():
                s_raw = self.replay.split(self.replay.sample_graph_safe(self.args.batch_size)[1])[0]
                x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
                f_zs = self.fixed_encoder.zs(x)
            self.bng.update_curvature(x, f_zs, self.critic, self.fixed_encoder, init_tau_if_zero=True)
        remaining, rate, pf, bs = (
            int(num_updates),
            self.args.target_update_rate,
            self.args.policy_freq,
            self.graph_block_size,
        )
        while remaining > 0:
            until_hard = rate - (self.training_steps % rate)
            if bs > 1 and remaining >= bs and until_hard >= bs and (self.training_steps % pf == 0):
                self._replay_graph(self._graphs[2]) if self._graphs is not None else self._step_block()
                self.bng.update_curvature(
                    self._curv_x,
                    self._curv_fzs,
                    self.critic,
                    self.fixed_encoder,
                    compute_align=(remaining <= bs),
                )
                self.training_steps += bs
                remaining -= bs
            else:
                self.training_steps += 1
                do_actor = self.training_steps % pf == 0
                if self._graphs is not None:
                    self._replay_graph(self._graphs[int(do_actor)])
                else:
                    (self._step_both if do_actor else self._step_critic)()
                if do_actor:
                    self._single_actor_since_curv += 1
                    if self._single_actor_since_curv >= self.args.curv_freq:
                        self.bng.update_curvature(self._curv_x, self._curv_fzs, self.critic, self.fixed_encoder)
                        self._single_actor_since_curv = 0
                remaining -= 1
            if self.training_steps % rate == 0:
                self.hard_update()

    @torch.no_grad()
    def measure_rollout_act_std(self, s_te: torch.Tensor, a_te: torch.Tensor) -> torch.Tensor:
        if s_te.shape[1] <= 1:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        x_exp = transform_obs_torch(
            s_te[:, 1:].reshape(-1, self.raw_obs_dim), self.obs_mean, self.obs_inv_std, self.args.obs_lift
        )
        a_mu = self.layout.forward_single(x_exp, self.mu, "proj_box")
        return (a_te[:, 1:].reshape(-1, self.act_dim) - a_mu).square().mean().clamp_min(1e-12).sqrt()


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for lr_free_haa_bng_v1")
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
    writer.add_text(
        "hyperparameters", "|param|value|\n|-|-|\n%s" % ("\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
    )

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
            args.env_id,
            args.num_envs,
            backend=args.env_backend,
            num_threads=args.env_threads,
            capture_video=args.capture_video,
            run_name=run_name,
        )
        eval_envs = make_mujoco_vector_env(
            args.env_id,
            args.eval_eps,
            backend=args.env_backend,
            num_threads=min(args.env_threads, max(1, args.eval_eps)),
            capture_video=False,
            run_name="",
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
        agent = LRFreeActorHAABNGAgent(raw_obs_dim, act_dim, args, device)
        host_policy = agent.make_host_policy(args.num_envs)
        host_policy.refresh()
        host_policy.init_episodes(rng)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            raw_obs_shape,
            device,
            store_transition_observations=True,
            non_blocking=True,
            fields={"observations": raw_obs_shape, "actions": (act_dim,)},
        )
        resources.callback(transfer.close)

        timer, start_time = PhaseTimer(), time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if args.stagger_phases:
            horizon = episode_horizon(args.env_id)
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                act_fn=lambda _o: np.ascontiguousarray(
                    act_mid + act_half * rng.uniform(-1.0, 1.0, (args.num_envs, act_dim)).astype(np.float32)
                ),
                horizon=horizon,
                phase_offsets=compute_phase_offsets(args.num_envs, horizon, args.seed),
                seed=args.seed,
                rew_norm=None,
            )
            next_obs_norm, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_norm, global_step = obs_norm.normalize(raw_obs), 0

        raw_obs_curr = obs_norm.raw.copy()
        agent.sync_obs_stats(obs_norm)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        num_iterations = max(0, (args.total_timesteps - global_step) // (args.num_envs * args.num_steps))
        next_eval_step = args.eval_freq if args.eval_freq > 0 else 0
        next_ckpt_step = args.checkpoint_interval if args.checkpoint_interval > 0 else 0
        last_saved_step, last_logged = -1, {}
        train_start_time, train_start_step = time.perf_counter(), global_step
        act_std_t = torch.zeros((), device=device, dtype=torch.float32)
        update_times_ms: list[float] = []

        for iteration in range(1, num_iterations + 1):
            if stopping["signal"] is not None:
                break
            allow_policy = agent.replay.size >= args.learning_starts
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    if allow_policy:
                        obs_in = lift_obs_np(next_obs_norm, raw_obs_curr, args.obs_lift)
                        policy_action = host_policy.act_rollout(obs_in, rng, args.exploration_noise)
                    else:
                        policy_action = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
                    env_action = np.ascontiguousarray(act_mid + act_half * policy_action, dtype=np.float32)
                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = rollout_step(env_action)
                with timer.span("rollout", use_cuda=False):
                    next_obs_norm, _ = obs_norm.normalize_step(raw_next_obs, terms, truncs, infos)
                    transfer.push(
                        step,
                        raw_reward,
                        terms,
                        truncs,
                        transition_observations=obs_norm.raw_transition,
                        observations=raw_obs_curr,
                        actions=policy_action,
                    )
                    raw_obs_curr[...] = obs_norm.raw
                    global_step += args.num_envs
                    if np.count_nonzero(terms) or np.count_nonzero(truncs):
                        final_infos = infos.get("final_info", ())
                        for idx_i in map(int, np.flatnonzero(np.logical_or(terms, truncs))):
                            host_policy.on_episode_reset(idx_i, rng)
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
                    s_flat,
                    a_flat,
                    s_next_flat,
                    r_flat,
                    term_flat,
                    next_a_te.reshape(-1, act_dim),
                    has_next_te.reshape(-1),
                )
                did_update = agent.replay.size >= args.learning_starts
                if did_update:
                    agent.run_updates(args.critic_updates_per_rollout)
                    host_policy.refresh()
                    if args.explore_mode == "actor_bng" and args.target_act_std > 0.0:
                        probe_raw = obs_te[:32, 0].detach().cpu().numpy()
                        host_policy.calibrate_on_probe(
                            lift_obs_np(obs_norm.freeze_normalize(probe_raw), probe_raw, args.obs_lift)
                        )
            if did_update:
                update_times_ms.append((time.perf_counter() - t_upd0) * 1000.0)

            should_log = did_update and (iteration % args.log_interval_rollouts == 0 or iteration == num_iterations)
            should_diag = did_update and (iteration % args.diag_interval_rollouts == 0 or iteration == num_iterations)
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
                }
                if args.traj_max_backup:
                    mt["leap/replay_max_frac"] = agent.metrics[8]
                if args.nonlocal_pull:
                    mt.update(
                        {
                            "leap/nl_jump_frac": agent.metrics[9],
                            "leap/nl_w_mean": agent.metrics[10],
                            "leap/nl_grad_ratio": agent.metrics[11],
                        }
                    )
                if should_diag:
                    mt.update(agent.compute_diagnostics())
                gathered = gather_metrics(mt)
                for k, v in gathered.items():
                    if k != "critic/prefit_ev" and not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)
                writer.add_scalar("bng/c_exp", host_policy.c_exp, global_step)
                last_logged = gathered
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
                        agent,
                        host_policy,
                        obs_norm,
                        eval_envs,
                        args.obs_lift,
                        act_mid,
                        act_half,
                        eval_seed=args.seed + 1000,
                        gamma=args.gamma,
                    )
                for k, v in em.items():
                    writer.add_scalar(k, v, global_step)
                summary["eval_returns"].append((global_step, em["eval/episodic_return"], em["eval/episodic_length"]))
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                print(
                    f"[lr_free_haa_bng|{args.critic_arch}|{args.explore_mode}] step={global_step} "
                    f"eval_ret={em['eval/episodic_return']:.1f} overest={em['eval/q_overest_ratio']:.3f} "
                    f"SPS={int(sps)} lam={last_logged.get('bng/lm_lam', 0.0):.2e} "
                    f"rho={last_logged.get('bng/lm_rho', 0.0):.2f} alpha={last_logged.get('bng/alpha_eff', 0.0):.3f} "
                    f"da={last_logged.get('bng/da_rms_step', 0.0):.3f} rej={last_logged.get('bng/reject_frac', 0.0):.2f} "
                    f"align={last_logged.get('bng/hessian_align', 1.0):.3f} act_std={last_logged.get('bng/act_std', 0.0):.3f}",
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

        summary.update(
            global_step=global_step,
            training_steps=agent.training_steps,
            replay_size=agent.replay.size,
            last_logged=last_logged,
            update_ms_per_rollout=float(np.median(update_times_ms)) if update_times_ms else 0.0,
            sps=(global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6),
            agent=agent,
            host_policy=host_policy,
        )
    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
