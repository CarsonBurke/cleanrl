# Pre-LN Residual SiTU-GLU Pure-Q(s, a) Critic on Actor H_aa-BNG + TD7 Clean v1.
#
# Key ideas & novelty:
#   - Pure Q(s, a) critic (`PreLNSiTUGLUTwinQCritic`, ZERO V(s) head, ZERO legacy ELU/tanh):
#       h0   = avg_l1_norm(q0([x, a]))                          (256-d, O(1) scale)
#       x1   = ln1(cat([h0, zsa, zs]))                          (768-d Pre-LN)
#       h1   = situ_glu(*q1(x1).chunk(2, -1))                   (256-d, M=256, decoupled g/u)
#       h1_n = ln2(h1)                                          (256-d Pre-LN)
#       h2   = h1_n + situ_glu(*q2(h1_n).chunk(2, -1))          (256-d Pre-LN residual, NO post-LN)
#       q    = q3(h2)                                           (pure Q(s, a) readout)
#   - Fixes Post-LN `ln_situglu` bottlenecks: removing post-Block-2 LN and joint ln([g, u])
#     prevents h2 rank collapse (1.9 -> full-rank residual highway) and dQ/da flattening, while
#     bounded SiTU-GLU + Pre-LN prevents high-Q (Q ~ 1,700) quadratic blowup and dead units.
#   - Fast lossless execution (zero Triton monolith): static-scaled (S=256) FP16 q1/q2 matmuls
#     with FP32 q0/avg_l1_norm/ln1/situ_glu/ln2/q3, whole-step compiled Critic+Adam+LAP and
#     Actor+batched-BNG inside CUDA graphs, plus CUDA-graphed batch-6 exact FP32 H_aa and
#     single-call batched Cholesky/triangular-solve curvature updates.
#
# Hypothesis: Pre-LN Residual SiTU-GLU at M=256 preserves full penultimate rank and smooth,
# informative dQ/da / H_aa curvature across large Q scales with near-legacy_elu throughput.

from __future__ import annotations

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

from cleanrl.epinet_belief.epinet_belief_v2_fast import EnsembleLinear, avg_l1_norm, lap_huber
from cleanrl.leap_bng import actor_haa_bng_v1 as bng_mod
from cleanrl.leap_bng import td7_clean_v1 as td7
from cleanrl.leap_bng.td7_clean_v1 import (
    EnsembleLayerNorm,
    TrackingPooledObsNorm,
    _baddbmm_detached,
    _capture_hybrid_graphs,
    _situglu_grad_mag,
    compute_nonlocal_pull_terms,
    compute_rollout_next_actions,
    evaluate_with_q_telemetry,
    lift_obs_np,
    save_checkpoint,
    transform_obs_torch,
)
from cleanrl.shared.host_actor import SITU_GLU_MEAN_SQUARE, situ_glu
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
class Args(bng_mod.Args):
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    critic_arch: Literal["pre_ln_situglu", "legacy_elu", "ln_elu", "ln_situglu"] = "pre_ln_situglu"
    """Twin-Q critic architecture (default pre_ln_situglu)"""
    critic_situglu_dim: int = 256
    """Full SiTU-GLU gated width M for Pre-LN Residual SiTU-GLU critic"""
    critic_amp_fp16: bool = True
    """Use static-scaled (S=256) FP16 q1/q2 matmuls with FP32 q0/ln/situ_glu/q3"""


# ---------------------------------------------------------------------------
# Pre-LN Residual SiTU-GLU Pure-Q(s, a) Critic & Health Diagnostics
# ---------------------------------------------------------------------------


class PreLNSiTUGLUTwinQCritic(nn.Module):
    """Pre-LN Residual SiTU-GLU Twin-Q(s, a) critic (pure Q(s, a), NO V(s), NO post-Block-2 LN)."""

    def __init__(self, obs_dim: int, act_dim: int, zs_dim: int = 256, hdim: int = 256, m_dim: int = 256):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)
        self.m_dim = int(m_dim)
        in1_dim = 2 * self.zs_dim + self.hdim

        self.q0 = EnsembleLinear(2, self.obs_dim + self.act_dim, self.hdim)
        self.ln1 = EnsembleLayerNorm(2, in1_dim)
        self.q1 = EnsembleLinear(2, in1_dim, 2 * self.m_dim)
        self.ln2 = EnsembleLayerNorm(2, self.m_dim)
        self.q2 = EnsembleLinear(2, self.m_dim, 2 * self.m_dim)
        self.q3 = EnsembleLinear(2, self.m_dim, 1)

        # Variance-preserving orthogonal init:
        #   - q1 consumes unit-var x1 = ln1(in1): gain=sqrt(2) puts (g1, u1) at Var=2 (SiTU design point)
        #   - q2 consumes unit-var h1_n = ln2(h1): separate (M, M) orthogonal gate/up with SiTU gain
        #     sqrt(2 / SITU_GLU_MEAN_SQUARE) yields Var(situ_glu(g2, u2)) ~ 0.85 balanced with Var(h1_n)=1
        #   - q3 small uniform(-1/sqrt(M), 1/sqrt(M))
        with torch.no_grad():
            g1 = math.sqrt(2.0)
            g2 = math.sqrt(2.0 / SITU_GLU_MEAN_SQUARE)
            b3 = 1.0 / math.sqrt(self.m_dim)
            for k in range(2):
                if in1_dim >= 2 * self.m_dim:
                    nn.init.orthogonal_(self.q1.weight[k], gain=g1)
                else:
                    g1_half = g1 * math.sqrt(max(1.0, self.m_dim / in1_dim))
                    nn.init.orthogonal_(self.q1.weight[k, :, : self.m_dim], gain=g1_half)
                    nn.init.orthogonal_(self.q1.weight[k, :, self.m_dim :], gain=g1_half)
                self.q1.bias[k].zero_()
                nn.init.orthogonal_(self.q2.weight[k, :, : self.m_dim], gain=g2)
                nn.init.orthogonal_(self.q2.weight[k, :, self.m_dim :], gain=g2)
                self.q2.bias[k].zero_()
                self.q3.weight[k].uniform_(-b3, b3)
                self.q3.bias[k].uniform_(-b3, b3)

    def forward(self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h0 = avg_l1_norm(self.q0(sa))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
        x1 = self.ln1(torch.cat([h0, emb], dim=-1))
        g1, u1 = self.q1(x1).chunk(2, dim=-1)
        h1 = situ_glu(g1, u1)
        h1_n = self.ln2(h1)
        g2, u2 = self.q2(h1_n).chunk(2, dim=-1)
        h2 = h1_n + situ_glu(g2, u2)
        return self.q3(h2).squeeze(-1).transpose(0, 1)

    def forward_amp(self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        """Lossless mixed-precision forward: FP16 Tensor Core q1/q2, FP32 q0/avg_l1_norm/ln/situ_glu/q3."""
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h0 = avg_l1_norm(self.q0(sa))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
        x1 = self.ln1(torch.cat([h0, emb], dim=-1))
        pre1 = torch.baddbmm(self.q1.bias.half(), x1.half(), self.q1.weight.half()).float()
        g1, u1 = pre1.chunk(2, dim=-1)
        h1 = situ_glu(g1, u1)
        h1_n = self.ln2(h1)
        pre2 = torch.baddbmm(self.q2.bias.half(), h1_n.half(), self.q2.weight.half()).float()
        g2, u2 = pre2.chunk(2, dim=-1)
        h2 = h1_n + situ_glu(g2, u2)
        return self.q3(h2).squeeze(-1).transpose(0, 1)

    def forward_detached_weights(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
    ) -> torch.Tensor:
        """Exact FP32 forward with detached critic weights (2nd-order differentiable w.r.t. a)."""
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h0 = avg_l1_norm(_baddbmm_detached(self.q0, sa))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
        x1 = self.ln1.forward_detached(torch.cat([h0, emb], dim=-1))
        g1, u1 = _baddbmm_detached(self.q1, x1).chunk(2, dim=-1)
        h1 = situ_glu(g1, u1)
        h1_n = self.ln2.forward_detached(h1)
        g2, u2 = _baddbmm_detached(self.q2, h1_n).chunk(2, dim=-1)
        h2 = h1_n + situ_glu(g2, u2)
        return _baddbmm_detached(self.q3, h2).squeeze(-1).transpose(0, 1)

    def forward_detached_amp(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
    ) -> torch.Tensor:
        """Fast mixed-precision detached forward for 1st-order actor dQ/da."""
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h0 = avg_l1_norm(_baddbmm_detached(self.q0, sa))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
        x1 = self.ln1.forward_detached(torch.cat([h0, emb], dim=-1))
        pre1 = torch.baddbmm(self.q1.bias.detach().half(), x1.half(), self.q1.weight.detach().half()).float()
        g1, u1 = pre1.chunk(2, dim=-1)
        h1 = situ_glu(g1, u1)
        h1_n = self.ln2.forward_detached(h1)
        pre2 = torch.baddbmm(self.q2.bias.detach().half(), h1_n.half(), self.q2.weight.detach().half()).float()
        g2, u2 = pre2.chunk(2, dim=-1)
        h2 = h1_n + situ_glu(g2, u2)
        return _baddbmm_detached(self.q3, h2).squeeze(-1).transpose(0, 1)


@torch.no_grad()
def inspect_pre_ln_critic_health(
    critic: nn.Module, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Compute honest dead-unit fractions, h2 participation-ratio rank, h2 norm, and Q disagreement."""
    if not isinstance(critic, PreLNSiTUGLUTwinQCritic):
        return td7.inspect_critic_health(critic, x, a, zsa, zs)

    batch = x.shape[0]
    sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
    emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)

    h0 = avg_l1_norm(critic.q0(sa))
    x1 = critic.ln1(torch.cat([h0, emb], dim=-1))
    g1, u1 = critic.q1(x1).chunk(2, dim=-1)
    d1 = _situglu_grad_mag(g1, u1)
    h1 = situ_glu(g1, u1)
    h1_n = critic.ln2(h1)
    g2, u2 = critic.q2(h1_n).chunk(2, dim=-1)
    d2 = _situglu_grad_mag(g2, u2)
    h2 = h1_n + situ_glu(g2, u2)
    q = critic.q3(h2).squeeze(-1).transpose(0, 1)

    dead_q1 = (d1 < 1e-3).float().mean()
    dead_q2 = (d2 < 1e-3).float().mean()
    ranks = []
    for k in range(2):
        hc = h2[k] - h2[k].mean(dim=0, keepdim=True)
        lam = torch.linalg.svdvals(hc).square()
        ranks.append(lam.sum().square() / lam.square().sum().clamp_min(1e-12))
    return {
        "critic/dead_q1_frac": dead_q1,
        "critic/dead_q2_frac": dead_q2,
        "critic/h2_eff_rank": 0.5 * (ranks[0] + ranks[1]),
        "critic/q_disagreement": (q[:, 0] - q[:, 1]).abs().mean(),
        "critic/h2_norm": h2.norm(dim=-1).mean(),
    }


# ---------------------------------------------------------------------------
# Fast Lossless Actor H_aa-BNG Optimizer (Batch-6 H_aa + Batched Cholesky/BMM)
# ---------------------------------------------------------------------------


class FastActorHAABNGOptimizer(bng_mod.ActorHAABNGOptimizer):
    """Drop-in fast ActorHAABNGOptimizer with identical math:
    - Batch-6 single-call exact FP32 H_aa (6x fewer kernel launches; CUDA-graph capturable).
    - Single batched padded Cholesky + solve_triangular + L^{-T} L^{-1} for all 10 factors
      (eliminates all 10 cuSOLVER cholesky_inverse calls).
    - Batched padded 2-bmm apply_mean_step (replaces 10 sequential small matmuls).
    """

    def __init__(self, layout, mu: nn.Parameter, args: bng_mod.Args, device: torch.device):
        super().__init__(layout, mu, args, device)
        f32 = dict(device=device, dtype=torch.float32)
        self._max_no = max(no for no, _ in self.block_dims)
        self._max_ni = max(ni for _, ni in self.block_dims)
        self._max_d = max(self._max_no, self._max_ni)

        # Padded buffers for batched 2-bmm apply_mean_step
        self._m_pad = torch.zeros(5, self._max_no, self._max_ni, **f32)
        self._B_inv_pad = torch.zeros(5, self._max_no, self._max_no, **f32)
        self._A_inv_pad = torch.zeros(5, self._max_ni, self._max_ni, **f32)
        for l, (no, ni) in enumerate(self.block_dims):
            self._B_inv_pad[l, :no, :no] = torch.eye(no, **f32)
            self._A_inv_pad[l, :ni, :ni] = torch.eye(ni, **f32)

        # Padded identity-corner buffers for 1-call batched [10, D, D] Cholesky & triangular solve
        self._eye_10 = torch.eye(self._max_d, **f32).unsqueeze(0).expand(10, -1, -1).contiguous()
        self._L_all = self._eye_10.clone()
        self._curv_dims = [no for no, _ in self.block_dims] + [ni for _, ni in self.block_dims]
        self._corner_eye_10 = torch.zeros_like(self._eye_10)
        for idx_m, dim_m in enumerate(self._curv_dims):
            if dim_m < self._max_d:
                self._corner_eye_10[idx_m, dim_m:, dim_m:] = self._eye_10[idx_m, dim_m:, dim_m:]
        self._curv_step_t = torch.zeros((), **f32)
        self._finish_noalign_fn = self._make_finish_fn(compute_align=False)
        self._finish_align_fn = self._make_finish_fn(compute_align=True)
        self._finish_noalign_compiled = None
        self._finish_align_compiled = None

    def compile_curvature_finish(self, maybe_compile) -> None:
        self._finish_noalign_compiled = maybe_compile(self._finish_noalign_fn)
        self._finish_align_compiled = maybe_compile(self._finish_align_fn)

    def state_tensors(self) -> list[torch.Tensor]:
        return [
            *super().state_tensors(),
            self._m_pad,
            self._B_inv_pad,
            self._A_inv_pad,
            self._L_all,
            self._curv_step_t,
        ]

    def compute_grad_hess_batch6(
        self,
        x_sub: torch.Tensor,
        a_sub: torch.Tensor,
        fzs_sub: torch.Tensor,
        critic: nn.Module,
        fixed_encoder: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact FP32 (grad_a, H_aa) in 1 forward + 1 first-order bwd + 1 second-order bwd."""
        B_h = x_sub.shape[0]
        A = self.layout.act_dim
        a_rep = a_sub.detach().unsqueeze(0).expand(A, B_h, A).reshape(A * B_h, A).requires_grad_(True)
        x_rep = x_sub.unsqueeze(0).expand(A, B_h, -1).reshape(A * B_h, -1)
        fzs_rep = fzs_sub.unsqueeze(0).expand(A, B_h, -1).reshape(A * B_h, -1)
        qb = bng_mod.eval_q_bar_detached(critic, fixed_encoder, x_rep, a_rep, fzs_rep)
        (ga_rep,) = torch.autograd.grad(qb.sum(), a_rep, create_graph=True)
        diag_sel = (ga_rep.view(A, B_h, A) * self._eye_act.view(A, 1, A)).sum()
        (H_rep,) = torch.autograd.grad(diag_sel, a_rep)
        return ga_rep[:B_h].detach(), H_rep.view(A, B_h, A).transpose(0, 1).detach()

    def precompute_curvature_inputs(
        self,
        x: torch.Tensor,
        f_zs: torch.Tensor,
        critic: nn.Module,
        fixed_encoder: nn.Module,
    ) -> tuple:
        """CUDA-graph-capturable Part 1: actor activations, A_hats, SiTU derivs, and batch-6 exact H_aa."""
        B = x.shape[0]
        B_h = min(self.args.curv_batch_size, B)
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
        A_hats = tuple((act.T @ act) * (1.0 / B) for act in x_acts)
        x_acts_sub = tuple(act[:B_h].detach() for act in x_acts)
        dg1_f, du1_f = bng_mod._situglu_derivs(g1[:B_h].detach(), u1[:B_h].detach())
        dg2_f, du2_f = bng_mod._situglu_derivs(g2[:B_h].detach(), u2[:B_h].detach())

        a_sub = u_pre[:B_h].clamp(-1.0, 1.0).detach()
        grad_a_det, H_aa = self.compute_grad_hess_batch6(x[:B_h], a_sub, f_zs[:B_h], critic, fixed_encoder)
        return (
            grad_a_det,
            H_aa,
            u_pre[:B_h].detach(),
            dg1_f,
            du1_f,
            dg2_f,
            du2_f,
            *A_hats,
            *x_acts_sub,
        )

    def _make_finish_fn(self, *, compute_align: bool):
        args = self.args
        A = self.layout.act_dim
        b2 = args.beta_2
        log_1m_b2 = math.log(1.0 - b2)
        sqrt_lam = math.sqrt(args.lam_act)

        def _finish(
            grad_a_det: torch.Tensor,
            H_aa: torch.Tensor,
            u_sub: torch.Tensor,
            dg1_f: torch.Tensor,
            du1_f: torch.Tensor,
            dg2_f: torch.Tensor,
            du2_f: torch.Tensor,
            A0: torch.Tensor,
            A1: torch.Tensor,
            A2: torch.Tensor,
            A3: torch.Tensor,
            A4: torch.Tensor,
            x0: torch.Tensor,
            x1: torch.Tensor,
            x2: torch.Tensor,
            x3: torch.Tensor,
            x4: torch.Tensor,
        ) -> None:
            B_h = u_sub.shape[0]
            A_hats = (A0, A1, A2, A3, A4)
            x_acts_sub = (x0, x1, x2, x3, x4)
            weights = self.split_flat(self.mu.detach())
            tau = self.tau_a.clamp_min(1e-3)

            H_neg = -0.5 * (H_aa + H_aa.transpose(-1, -2)) / tau
            evals, evecs = torch.linalg.eigh(H_neg)
            V = evecs * evals.clamp_min(0.0).sqrt().unsqueeze(-2)
            active = (~(((u_sub >= 1.0) & (grad_a_det > 0.0)) | ((u_sub <= -1.0) & (grad_a_det < 0.0)))).to(u_sub.dtype)
            V_modes = V.permute(2, 0, 1).contiguous() * active.unsqueeze(0)

            d_blocks = self._linearized_backprop(V_modes, weights, dg1_f, du1_f, dg2_f, du2_f)
            B_hats = [(db.reshape(-1, db.shape[-1]).T @ db.reshape(-1, db.shape[-1])) * (1.0 / B_h) for db in d_blocks]

            self._curv_step_t.add_(1.0)
            inv_bc2 = 1.0 / (1.0 - torch.exp(self._curv_step_t * log_1m_b2)).clamp_min(1e-8)

            # Build [10, D, D] block-diagonal padded SPD batch cleanly (functional stack -> single kernel)
            m_list: list[torch.Tensor] = []
            a_list: list[torch.Tensor] = []
            max_d = self._max_d
            for l, (n_out, n_in) in enumerate(self.block_dims):
                self.A_ema[l].mul_(1.0 - b2).add_(A_hats[l], alpha=b2)
                self.B_ema[l].mul_(1.0 - b2).add_(B_hats[l], alpha=b2)
                A_l = self.A_ema[l] * inv_bc2
                B_l = self.B_ema[l] * inv_bc2
                pi_l = torch.sqrt(
                    (B_l.diagonal().sum() / n_out).clamp_min(1e-8) / (A_l.diagonal().sum() / n_in).clamp_min(1e-8)
                ).clamp(1e-4, 1e4)
                B_d = 0.5 * (B_l + B_l.T) + (pi_l * sqrt_lam) * self._eye_B[l]
                A_d = 0.5 * (A_l + A_l.T) + (sqrt_lam / pi_l) * self._eye_A[l]
                m_list.append(F.pad(B_d, (0, max_d - n_out, 0, max_d - n_out)))
                a_list.append(F.pad(A_d, (0, max_d - n_in, 0, max_d - n_in)))

            # Add identity strictly in unused bottom-right corners in one fused op
            M_all = torch.stack(m_list + a_list, dim=0) + self._corner_eye_10

            # ONE batched Cholesky + ONE batched solve_triangular + ONE batched bmm for all 10 factors!
            L_new, info = torch.linalg.cholesky_ex(M_all, check_errors=False)
            ok = (info == 0).view(10, 1, 1)
            self._L_all.copy_(torch.where(ok, L_new, self._L_all))
            L_inv_all = torch.linalg.solve_triangular(self._L_all, self._eye_10, upper=False)
            M_inv_all = torch.bmm(L_inv_all.transpose(-1, -2), L_inv_all)

            for l, (n_out, n_in) in enumerate(self.block_dims):
                self.L_B[l].copy_(self._L_all[l, :n_out, :n_out])
                self.L_A[l].copy_(self._L_all[5 + l, :n_in, :n_in])
                self.L_B_invT[l].copy_(L_inv_all[l, :n_out, :n_out].T)
                self.L_A_inv[l].copy_(L_inv_all[5 + l, :n_in, :n_in])
                self.B_d_inv[l].copy_(M_inv_all[l, :n_out, :n_out])
                self.A_d_inv[l].copy_(M_inv_all[5 + l, :n_in, :n_in])
                self._B_inv_pad[l, :n_out, :n_out] = self.B_d_inv[l]
                self._A_inv_pad[l, :n_in, :n_in] = self.A_d_inv[l]

            if compute_align:
                E_modes = self._eye_act.unsqueeze(1).expand(A, B_h, A) * active.unsqueeze(0)
                e_blocks = self._linearized_backprop(E_modes, weights, dg1_f, du1_f, dg2_f, du2_f)
                tr_H_Sigma = torch.zeros(B_h, device=self.device, dtype=torch.float32)
                tr_Sigma = torch.zeros(B_h, device=self.device, dtype=torch.float32)
                for l in range(5):
                    q_x = (x_acts_sub[l] @ self.L_A_inv[l].T).square().sum(dim=-1)
                    tr_H_Sigma.add_(q_x * (d_blocks[l] @ self.L_B_invT[l]).square().sum(dim=(0, 2)))
                    tr_Sigma.add_(q_x * (e_blocks[l] @ self.L_B_invT[l]).square().sum(dim=(0, 2)))
                tr_H = V_modes.square().sum(dim=(0, 2))
                a_act_mean = active.sum(dim=-1).mean().clamp_min(1.0)
                iso_cost = (tr_Sigma.mean() / a_act_mean) * tr_H.mean()
                self.metrics[0].copy_(tr_H_Sigma.mean() / iso_cost.clamp_min(1e-12))

        return _finish

    @torch.no_grad()
    def finish_curvature_from_precomp(
        self,
        grad_a_det: torch.Tensor,
        H_aa: torch.Tensor,
        u_sub: torch.Tensor,
        dg1_f: torch.Tensor,
        du1_f: torch.Tensor,
        dg2_f: torch.Tensor,
        du2_f: torch.Tensor,
        A_hats: tuple[torch.Tensor, ...],
        x_acts_sub: tuple[torch.Tensor, ...],
        *,
        init_tau_if_zero: bool = False,
        compute_align: bool = True,
    ) -> None:
        """Part 2: compiled eigh + linearized pullback + single batched Cholesky/solve_triangular."""
        if init_tau_if_zero:
            btau = grad_a_det.square().mean().clamp_min(1e-12).sqrt().clamp_min(1e-3)
            self.tau_a.copy_(torch.where(self.tau_a <= 0.0, btau, self.tau_a))
        self.curv_step += 1
        fn = (
            (self._finish_align_compiled or self._finish_align_fn)
            if compute_align
            else (self._finish_noalign_compiled or self._finish_noalign_fn)
        )
        fn(
            grad_a_det, H_aa, u_sub, dg1_f, du1_f, dg2_f, du2_f,
            A_hats[0], A_hats[1], A_hats[2], A_hats[3], A_hats[4],
            x_acts_sub[0], x_acts_sub[1], x_acts_sub[2], x_acts_sub[3], x_acts_sub[4],
        )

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
        with torch.enable_grad():
            pre = self.precompute_curvature_inputs(x, f_zs, critic, fixed_encoder)
        self.finish_curvature_from_precomp(
            pre[0], pre[1], pre[2], pre[3], pre[4], pre[5], pre[6],
            pre[7:12], pre[12:17],
            init_tau_if_zero=init_tau_if_zero,
            compute_align=compute_align,
        )

    @torch.no_grad()
    def apply_mean_step(self, grad_flat: torch.Tensor) -> None:
        """Exact CUDA-graph-safe batched 2-bmm natural-gradient mean update + trust region."""
        args = self.args
        self.actor_step.add_(1)
        t_f = self.actor_step.to(torch.float32)
        b1 = args.beta_1
        bc1 = (1.0 - torch.exp(t_f * math.log(b1))).clamp_min(1e-8)
        scale_g = (1.0 - b1) / self.tau_a.clamp_min(1e-3)

        g_blocks = self.split_flat(grad_flat)
        g_pad = torch.stack(
            [
                F.pad(g_blocks[l], (0, self._max_ni - ni, 0, self._max_no - no))
                for l, (no, ni) in enumerate(self.block_dims)
            ],
            dim=0,
        )
        self._m_pad.mul_(b1).add_(g_pad * scale_g)
        m_hat_pad = self._m_pad / bc1
        D_pad = torch.bmm(torch.bmm(self._B_inv_pad, m_hat_pad), self._A_inv_pad)
        quad = (m_hat_pad * D_pad).sum()

        d_blocks = [D_pad[l, :no, :ni] for l, (no, ni) in enumerate(self.block_dims)]
        lr = args.lr_act
        tr_scale = torch.sqrt(2.0 * args.delta_tr / (lr * lr * quad).clamp_min(1e-12)).clamp_max(1.0)
        active_step = (self.actor_step > args.curvature_warmup_steps).to(torch.float32)
        self.mu.add_(self.pack_flat(d_blocks) * (-(lr * tr_scale * active_step)))
        self.metrics[1].copy_(quad.clamp_min(0.0).sqrt())
        self.metrics[2].copy_(tr_scale)


# ---------------------------------------------------------------------------
# Fast Pre-LN SiTU-GLU Agent (Subclasses ActorHAABNGAgent cleanly)
# ---------------------------------------------------------------------------


def _build_pre_ln_critic(args: Args, obs_dim: int, act_dim: int, device: torch.device) -> nn.Module:
    if args.critic_arch == "pre_ln_situglu":
        return PreLNSiTUGLUTwinQCritic(
            obs_dim, act_dim, args.zs_dim, args.critic_hidden_dim, args.critic_situglu_dim
        ).to(device)
    return td7._build_critic(args, obs_dim, act_dim, device)


class PreLNSiTUGLUAgent(bng_mod.ActorHAABNGAgent):
    """ActorHAABNGAgent extended with PreLNSiTUGLUTwinQCritic + fast lossless compiled/CUDA-graphed path."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        # Swap critic builder temporarily only if pre_ln_situglu; cleanly build via helper
        orig_builder = td7._build_critic
        td7._build_critic = _build_pre_ln_critic
        try:
            super().__init__(raw_obs_dim, act_dim, args, device)
        finally:
            td7._build_critic = orig_builder

    def _eval_target_critic_pt(
        self, x_next: torch.Tensor, act_next: torch.Tensor, ft_zs: torch.Tensor
    ) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.float16):
            ft_zsa = self.fixed_encoder_target.zsa(ft_zs, act_next)
        if isinstance(self.critic_target, PreLNSiTUGLUTwinQCritic) and self.args.critic_amp_fp16:
            q_twin = self.critic_target.forward_amp(x_next, act_next, ft_zsa.float(), ft_zs.float())
        else:
            q_twin = self.critic_target(x_next, act_next, ft_zsa.float(), ft_zs.float())
        return q_twin.min(dim=1, keepdim=True)[0]

    def _init_engine(self, maybe_compile) -> None:
        if self.args.critic_arch != "pre_ln_situglu":
            self._use_fast_preln = False
            super()._init_engine(maybe_compile)
            return

        self._use_fast_preln = True
        if self.args.compile:
            torch._dynamo.config.trace_autograd_ops = True

        want_graphs = self.args.use_cuda_graphs
        self.args.use_cuda_graphs = False
        td7.TD7CleanAgent._init_engine(self, maybe_compile)
        self.args.use_cuda_graphs = want_graphs

        self.bng = FastActorHAABNGOptimizer(self.layout, self.mu, self.args, self.device)
        B = self.args.batch_size
        B_h = min(self.args.curv_batch_size, B)
        A = self.act_dim
        f32 = dict(device=self.device, dtype=torch.float32)

        self._curv_x = torch.zeros(B, self.obs_dim, **f32)
        self._curv_fzs = torch.zeros(B, self.args.zs_dim, **f32)
        self._single_actor_since_curv = 0

        # Persistent CUDA-graph output buffers for Part 1 of curvature (batch-6 H_aa + A_hats)
        self._cg_grad_a = torch.zeros(B_h, A, **f32)
        self._cg_H_aa = torch.zeros(B_h, A, A, **f32)
        self._cg_u_sub = torch.zeros(B_h, A, **f32)
        M_b = self.layout.branch_hidden
        self._cg_dg1 = torch.zeros(B_h, M_b, **f32)
        self._cg_du1 = torch.zeros(B_h, M_b, **f32)
        self._cg_dg2 = torch.zeros(B_h, M_b, **f32)
        self._cg_du2 = torch.zeros(B_h, M_b, **f32)
        self._cg_A_hats = [torch.zeros(ni, ni, **f32) for _, ni in self.bng.block_dims]
        self._cg_x_acts_sub = [torch.zeros(B_h, ni, **f32) for _, ni in self.bng.block_dims]

        # Fused in-graph FP32 Adam state for PreLNSiTUGLUTwinQCritic
        self._critic_params = list(self.critic.parameters())
        self._critic_m = [torch.zeros_like(p) for p in self._critic_params]
        self._critic_v = [torch.zeros_like(p) for p in self._critic_params]
        self._critic_adam_step = torch.zeros((), **f32)

        # Compile whole-step Critic (fwd + autograd.grad + in-graph Adam + LAP priority),
        # whole-step Actor (Half-A + FP16 zsa + critic_detached + tau_a + [NL] + batched BNG),
        # Part 1 of curvature (actor acts + A_hats + batch-6 exact FP32 H_aa),
        # and Part 2 of curvature (eigh + pullback + single batched Cholesky/solve_triangular).
        self._fast_critic_step = maybe_compile(self._fast_critic_step_fn)
        self._fast_actor_step = maybe_compile(self._fast_actor_step_fn)
        self._fast_curv_part1 = maybe_compile(self._fast_curv_part1_fn)
        self.bng.compile_curvature_finish(maybe_compile)

        self.graph_block_size = max(1, int(self.args.curv_freq) * int(self.args.policy_freq))
        self._step_critic = self._make_single_step(update_actor=False)
        self._step_both = self._make_single_step(update_actor=True)
        self._step_block = self._make_fast_block_step(self.graph_block_size)

        if want_graphs:
            custom_objs = [self.encoder_opt] if self.use_triton_encoder else []
            torch_opts = [] if self.use_triton_encoder else [self.encoder_optimizer]
            state_tensors = [
                self.replay.priority,
                self.replay.max_priority,
                self.running_max,
                self.running_min,
                self.tau_a,
                self.metrics,
                self._curv_x,
                self._curv_fzs,
                self._cg_grad_a,
                self._cg_H_aa,
                self._cg_u_sub,
                self._cg_dg1,
                self._cg_du1,
                self._cg_dg2,
                self._cg_du2,
                *self._cg_A_hats,
                *self._cg_x_acts_sub,
                *self._critic_params,
                *self._critic_m,
                *self._critic_v,
                self._critic_adam_step,
                *self.bng.state_tensors(),
            ]
            step_fns = [self._step_critic, self._step_both] + ([self._step_block] if self.graph_block_size > 1 else [])
            self._graphs = _capture_hybrid_graphs(step_fns, custom_objs, torch_opts, state_tensors, warmup=3)

    def _fast_critic_step_fn(
        self,
        ind: torch.Tensor,
        x: torch.Tensor,
        a: torch.Tensor,
        f_zsa: torch.Tensor,
        f_zs: torch.Tensor,
        q_targ: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        args = self.args
        use_amp = bool(args.critic_amp_fp16)
        q = self.critic.forward_amp(x, a, f_zsa, f_zs) if use_amp else self.critic(x, a, f_zsa, f_zs)
        td = (q - q_targ.unsqueeze(1)).abs()
        loss = lap_huber(td, args.min_priority)
        scale = 256.0 if use_amp else 1.0
        grads = torch.autograd.grad(loss * scale, self._critic_params)

        # In-graph FP32 Adam (fused by Inductor with grad unscaling)
        self._critic_adam_step.add_(1.0)
        step_f = self._critic_adam_step
        bc1 = 1.0 - torch.exp(step_f * math.log(0.9))
        bc2 = 1.0 - torch.exp(step_f * math.log(0.999))
        step_size = args.critic_lr / bc1
        inv_bc2_sqrt = bc2.rsqrt()
        inv_scale = 1.0 / scale
        for p, g, mb, vb in zip(self._critic_params, grads, self._critic_m, self._critic_v):
            gg = g * inv_scale
            mb.mul_(0.9).add_(gg, alpha=0.1)
            vb.mul_(0.999).addcmul_(gg, gg, value=0.001)
            p.data.addcdiv_(mb, vb.sqrt().mul_(inv_bc2_sqrt).add_(1e-8), value=-step_size)

        td_det = td.detach()
        td_max = td_det.max(dim=1).values
        priority = td_max.clamp_min(args.min_priority).pow(args.lap_alpha)
        self.replay.priority[ind] = priority
        torch.maximum(self.replay.max_priority, priority.max(), out=self.replay.max_priority)
        return loss.detach(), q.detach().mean(), td_det.mean(), (td_max <= args.min_priority).float().mean()

    def _fast_actor_step_fn(
        self,
        x: torch.Tensor,
        a_rep: torch.Tensor,
        f_zs: torch.Tensor,
        f_zsa: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        args = self.args
        B = x.shape[0]
        fe = self.fixed_encoder
        use_amp = bool(args.critic_amp_fp16)

        a_0 = self.layout.forward_single(x, self.mu, "proj_box")
        a_leaf = a_0.detach().requires_grad_(True)
        if use_amp:
            with torch.autocast("cuda", dtype=torch.float16):
                zh = F.elu(F.linear(torch.cat([f_zs, a_leaf], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
                zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
                zsa_0 = F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())
            q_0 = self.critic.forward_detached_amp(x, a_leaf, zsa_0.float(), f_zs)
            q_bar_0 = q_0.mean(dim=1)
            loss_q = -q_bar_0.mean()
            (da_sum,) = torch.autograd.grad(-q_bar_0.sum(), (a_leaf,))
            da_q = da_sum * (1.0 / B)
        else:
            zh = F.elu(F.linear(torch.cat([f_zs, a_leaf], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
            zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
            zsa_0 = F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())
            q_0 = self.critic.forward_detached_weights(x, a_leaf, zsa_0, f_zs)
            q_bar_0 = q_0.mean(dim=1)
            loss_q = -q_bar_0.mean()
            (da_q,) = torch.autograd.grad(loss_q, (a_leaf,))

        self.bng.update_tau_a_from_da(da_q)
        if args.nonlocal_pull:
            with torch.no_grad():
                q_rep = (
                    self.critic.forward_detached_amp(x, a_rep, f_zsa, f_zs)
                    if use_amp
                    else self.critic.forward_detached_weights(x, a_rep, f_zsa, f_zs)
                )
                da_nl, new_tau, loss_nl, jf, wm, gr = compute_nonlocal_pull_terms(
                    q_rep.min(dim=1).values,
                    q_bar_0.detach(),
                    a_0.detach(),
                    a_rep,
                    da_q,
                    self.tau_a,
                    beta_awr=args.beta_awr,
                    lambda_nl=args.lambda_nl,
                    w_max=args.w_max,
                    tau_a_ema=args.tau_a_ema,
                )
                self.tau_a.copy_(new_tau)
                da_total = da_q + da_nl
                act_loss = loss_q.detach() + loss_nl
        else:
            da_total = da_q
            act_loss = loss_q.detach()
            jf = wm = gr = torch.zeros((), device=self.device, dtype=torch.float32)

        (g_flat,) = torch.autograd.grad(a_0, (self.mu,), grad_outputs=(da_total,))
        self.bng.apply_mean_step(g_flat)
        return act_loss, jf, wm, gr

    def _fast_curv_part1_fn(self, x: torch.Tensor, f_zs: torch.Tensor) -> None:
        pre = self.bng.precompute_curvature_inputs(x, f_zs, self.critic, self.fixed_encoder)
        self._cg_grad_a.copy_(pre[0])
        self._cg_H_aa.copy_(pre[1])
        self._cg_u_sub.copy_(pre[2])
        self._cg_dg1.copy_(pre[3])
        self._cg_du1.copy_(pre[4])
        self._cg_dg2.copy_(pre[5])
        self._cg_du2.copy_(pre[6])
        for l in range(5):
            self._cg_A_hats[l].copy_(pre[7 + l])
            self._cg_x_acts_sub[l].copy_(pre[12 + l])

    def _run_pt_online_step(self, ind, x, a, f_zs, f_zsa, q_targ, update_actor: bool, record_metrics: bool) -> None:
        if not self._use_fast_preln:
            super()._run_pt_online_step(ind, x, a, f_zs, f_zsa, q_targ, update_actor, record_metrics)
            return

        c_loss, q_mean, td_mean, floor_frac = self._fast_critic_step(ind, x, a, f_zsa, f_zs, q_targ)
        if record_metrics:
            self.metrics[1].copy_(c_loss)
            self.metrics[2].copy_(q_mean)
            self.metrics[3].copy_(td_mean)
            self.metrics[4].copy_(floor_frac)
        if update_actor:
            act_loss, jf, wm, gr = self._fast_actor_step(x, a, f_zs, f_zsa)
            if record_metrics:
                self.metrics[6].copy_(act_loss)
                if self.args.nonlocal_pull:
                    self.metrics[9].copy_(jf)
                    self.metrics[10].copy_(wm)
                    self.metrics[11].copy_(gr)
                self._curv_x.copy_(x)
                self._curv_fzs.copy_(f_zs)

    def _make_fast_block_step(self, block_size: int):
        base_block = self._make_block_step(block_size)

        def step():
            base_block()
            # Capture batch-6 exact FP32 H_aa + actor A_hats directly inside the block CUDA graph!
            self._fast_curv_part1(self._curv_x, self._curv_fzs)

        return step

    def run_updates(self, num_updates: int) -> None:
        if not self._use_fast_preln:
            super().run_updates(num_updates)
            return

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
            if bs > 1 and remaining >= bs and until_hard >= bs and (self.training_steps % pf == 0):
                self._replay_graph(self._graphs[2]) if self._graphs is not None else self._step_block()
                self.bng.finish_curvature_from_precomp(
                    self._cg_grad_a,
                    self._cg_H_aa,
                    self._cg_u_sub,
                    self._cg_dg1,
                    self._cg_du1,
                    self._cg_dg2,
                    self._cg_du2,
                    tuple(self._cg_A_hats),
                    tuple(self._cg_x_acts_sub),
                    compute_align=(remaining <= bs),
                )
                self.training_steps += bs
                remaining -= bs
            else:
                self.training_steps += 1
                do_actor = (self.training_steps % pf == 0)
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
    def compute_diagnostics(self, num_states: int = 512) -> dict[str, torch.Tensor]:
        n = min(num_states, max(1, self.replay.size))
        idx = torch.randint(0, max(1, self.replay.size), (n,), device=self.device)
        batch = self.replay.storage.index_select(0, idx)
        s_raw, a_rep, _, _, _, _, _ = self.replay.split(batch)
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        zs = self.fixed_encoder.zs(x)
        zsa = self.fixed_encoder.zsa(zs, a_rep)
        return inspect_pre_ln_critic_health(self.critic, x, a_rep, zsa, zs)


# ---------------------------------------------------------------------------
# Thin Standalone Trainer (reuses all shared & leap_bng primitives)
# ---------------------------------------------------------------------------


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for pre_ln_situglu_v1")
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
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join(f"|{k}|{v}|" for k, v in vars(args).items())),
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
        raw_obs_dim = int(np.prod(raw_obs_shape))
        act_dim = int(np.prod(envs.single_action_space.shape))
        act_low = np.asarray(envs.single_action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(envs.single_action_space.high, dtype=np.float32).reshape(-1)
        act_mid, act_half = 0.5 * (act_low + act_high), 0.5 * (act_high - act_low)

        obs_norm = TrackingPooledObsNorm(args.num_envs, raw_obs_shape, clip=None)
        agent = PreLNSiTUGLUAgent(raw_obs_dim, act_dim, args, device)
        host_policy = agent.make_host_policy(args.num_envs)
        host_policy.refresh()
        host_policy.init_episodes(rng)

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
        rollout_times_ms: list[float] = []

        for iteration in range(1, num_iterations + 1):
            if stopping["signal"] is not None:
                break
            allow_policy = agent.replay.size >= args.learning_starts
            t_roll0 = time.perf_counter()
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
                        step, raw_reward, terms, truncs,
                        transition_observations=obs_norm.raw_transition,
                        observations=raw_obs_curr, actions=policy_action,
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
                                    writer.add_scalar("charts/episodic_length", int(final_infos[idx_i]["episode"]["l"][0]), global_step)
                                    if idx_i == 0:
                                        writer.add_scalar("charts/env0_return", ep_r, global_step)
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
                    if args.explore_mode == "actor_bng" and args.target_act_std > 0.0:
                        probe_raw = obs_te[:32, 0].detach().cpu().numpy()
                        host_policy.calibrate_on_probe(
                            lift_obs_np(obs_norm.freeze_normalize(probe_raw), probe_raw, args.obs_lift)
                        )
            if did_update:
                update_times_ms.append((time.perf_counter() - t_upd0) * 1000.0)
                rollout_times_ms.append(roll_ms)

            should_log = did_update and (iteration % args.log_interval_rollouts == 0 or iteration == num_iterations)
            should_diag = did_update and (iteration % args.diag_interval_rollouts == 0 or iteration == num_iterations)
            if should_log or should_diag:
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
                    "bng/hessian_align": agent.bng.metrics[0],
                    "bng/quad_norm": agent.bng.metrics[1],
                    "bng/tr_scale": agent.bng.metrics[2],
                    "bng/max_cond": agent.bng.compute_max_cond(),
                }
                if args.traj_max_backup:
                    mt["leap/replay_max_frac"] = agent.metrics[8]
                if args.nonlocal_pull:
                    mt.update({
                        "leap/nl_jump_frac": agent.metrics[9],
                        "leap/nl_w_mean": agent.metrics[10],
                        "leap/nl_grad_ratio": agent.metrics[11],
                    })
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
                        agent, host_policy, obs_norm, eval_envs, args.obs_lift,
                        act_mid, act_half, eval_seed=args.seed + 1000, gamma=args.gamma,
                    )
                for k, v in em.items():
                    writer.add_scalar(k, v, global_step)
                summary["eval_returns"].append((global_step, em["eval/episodic_return"], em["eval/episodic_length"]))
                summary["last_eval"] = em
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                print(
                    f"[pre_ln|{args.critic_arch}|{args.explore_mode}|b1={int(args.traj_max_backup)}] "
                    f"step={global_step} eval_ret={em['eval/episodic_return']:.1f} "
                    f"overest={em['eval/q_overest_ratio']:.3f} SPS={int(sps)} "
                    f"tau_a={last_logged.get('bng/tau_a', 0.0):.2f} "
                    f"h2_rank={last_logged.get('critic/h2_eff_rank', 0.0):.2f} "
                    f"align={last_logged.get('bng/hessian_align', 1.0):.3f} "
                    f"act_std={last_logged.get('bng/act_std', 0.0):.3f}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

            if args.save_model and ((args.checkpoint_interval > 0 and global_step >= next_ckpt_step) or stopping["signal"] is not None):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                summary["checkpoints"].append(str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, iteration), tag)))
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        if args.save_model and global_step != last_saved_step:
            tag = "signal" if stopping["signal"] is not None else "final"
            summary["checkpoints"].append(str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, num_iterations), tag)))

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
        )
    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
