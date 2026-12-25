# Actor H_aa-Pullback Matrix-Normal Belief Natural Gradient (v1) on TD7 Clean v1.
#
# Key ideas & novelty:
#   - Replaces ONLY the TD7 actor optimizer (Adam -> Exact 6x6 H_aa-Pullback Matrix-Normal BNG)
#     and rollout exploration (Gaussian noise -> episode-coherent W_ep ~ MN(M, B_d^{-1}, A_d^{-1}),
#     strictly 1 host forward pass per env step, env 0 clean M, zero Gaussian action noise).
#   - Exact 6x6 action Hessian -H_aa(s)/tau_a on B_h=32 subsampled states (every curv_freq=4 actor
#     steps), PSD-clipped via eigh, masked by ProjectedBoxClamp active Jacobian, and pulled back
#     through all 5 fused SiTU-GLU actor blocks with zero eigenmode interference.
#   - Action-only EMA temperature tau_a = EMA(rms(grad_a Q_bar)) gives exact Q -> c*Q + b
#     invariance. Bias-corrected linear SPD EMA (beta_2=0.05) + Martens-Grosse precision-only
#     Tikhonov damping (ZERO +lam*mu weight-decay erasure) + curvature trust region (delta_tr=0.05).
#
# Hypothesis: Exact pulled-back action curvature preconditions actor steps along Q ridges without
# trunk collapse and drives anisotropic, episode-coherent exploration along flat Q directions.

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

from cleanrl.leap_bng import td7_clean_v1 as td7
from cleanrl.leap_bng.td7_clean_v1 import (
    SiTUGLUActorLayout,
    SiTUGLUHostPolicy,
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
    lr_act: float = 1e-3
    beta_1: float = 0.9
    beta_2: float = 0.05
    lam_act: float = 1e-2
    delta_tr: float = 0.05
    curv_batch_size: int = 32
    curv_freq: int = 4
    curvature_warmup_steps: int = 20
    explore_mode: Literal["actor_bng", "gauss"] = "actor_bng"
    n_eff_act: float = 20_000.0
    c_exp: float = 1.0
    target_act_std: float = 0.12


def eval_q_bar_detached(
    critic: nn.Module, fixed_encoder: nn.Module, x: torch.Tensor, a: torch.Tensor, f_zs: torch.Tensor
) -> torch.Tensor:
    """Evaluate 0.5*(Q1+Q2)(x, a) with detached critic/encoder weights (2nd-order diff w.r.t. a)."""
    fe = fixed_encoder
    zh = F.elu(F.linear(torch.cat([f_zs, a], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
    zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
    zsa = F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())
    if hasattr(critic, "forward_detached_weights"):
        return critic.forward_detached_weights(x, a, zsa, f_zs).mean(dim=1)
    sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, x.shape[0], -1)
    h = avg_l1_norm(torch.baddbmm(critic.q0.bias.detach(), sa, critic.q0.weight.detach()))
    emb = torch.cat([zsa, f_zs], dim=-1).unsqueeze(0).expand(2, x.shape[0], -1)
    h = F.elu(torch.baddbmm(critic.q1.bias.detach(), torch.cat([h, emb], dim=-1), critic.q1.weight.detach()))
    h = F.elu(torch.baddbmm(critic.q2.bias.detach(), h, critic.q2.weight.detach()))
    return torch.baddbmm(critic.q3.bias.detach(), h, critic.q3.weight.detach()).squeeze(-1).mean(dim=0)


def _situglu_derivs(gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tg, tu, sig = torch.tanh(gate * 0.25), torch.tanh(up * 0.04), torch.sigmoid(gate)
    cg, cu = 4.0 * tg, 25.0 * tu
    return ((1.0 - tg * tg) * sig + cg * sig * (1.0 - sig)) * cu, (cg * sig) * (1.0 - tu * tu)


class ActorHAABNGOptimizer:
    """5-block SiTU-GLU Matrix-Normal Natural Gradient with exact 6x6 action-Hessian pullback."""

    def __init__(self, layout: SiTUGLUActorLayout, mu: nn.Parameter, args: Args, device: torch.device):
        self.layout, self.mu, self.args, self.device = layout, mu, args, device
        s, h, m, a = layout.obs_dim, layout.hidden_dim, layout.branch_hidden, layout.act_dim
        self.block_dims = [(2 * m, s), (h, m), (2 * m, h), (h, m), (a, h + 1)]
        f32 = dict(device=device, dtype=torch.float32)

        self.tau_a = torch.zeros((), **f32)
        self.m_bufs = [torch.zeros(no, ni, **f32) for no, ni in self.block_dims]
        self.A_ema = [torch.zeros(ni, ni, **f32) for _, ni in self.block_dims]
        self.B_ema = [torch.zeros(no, no, **f32) for no, _ in self.block_dims]
        self.L_A = [torch.eye(ni, **f32) for _, ni in self.block_dims]
        self.L_B = [torch.eye(no, **f32) for no, _ in self.block_dims]
        self.L_A_inv = [torch.eye(ni, **f32) for _, ni in self.block_dims]
        self.L_B_invT = [torch.eye(no, **f32) for no, _ in self.block_dims]
        self.A_d_inv = [torch.eye(ni, **f32) for _, ni in self.block_dims]
        self.B_d_inv = [torch.eye(no, **f32) for no, _ in self.block_dims]
        self._eye_A = [torch.eye(ni, **f32) for _, ni in self.block_dims]
        self._eye_B = [torch.eye(no, **f32) for no, _ in self.block_dims]
        self._eye_act = torch.eye(a, **f32)

        self.actor_step = torch.zeros((), device=device, dtype=torch.int64)
        self.curv_step = 0
        # [0]=hessian_align, [1]=quad_norm, [2]=tr_scale, [3]=max_cond
        self.metrics = torch.tensor([1.0, 0.0, 1.0, 1.0], **f32)

    def state_tensors(self) -> list[torch.Tensor]:
        return [self.mu, self.tau_a, self.actor_step, self.metrics, *self.m_bufs]

    def split_flat(self, flat: torch.Tensor) -> tuple[torch.Tensor, ...]:
        L = self.layout
        s, h, m, a = L.obs_dim, L.hidden_dim, L.branch_hidden, L.act_dim
        w3b = torch.cat([flat[L.sl_w3].view(a, h), flat[L.sl_b3].view(a, 1)], dim=1)
        return (
            flat[L.sl_gu1].view(2 * m, s), flat[L.sl_d1].view(h, m),
            flat[L.sl_gu2].view(2 * m, h), flat[L.sl_d2].view(h, m), w3b,
        )

    def pack_flat(self, blocks: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        return torch.cat(
            [*(b.reshape(-1) for b in blocks[:4]), blocks[4][:, :-1].reshape(-1), blocks[4][:, -1].reshape(-1)]
        )

    @torch.no_grad()
    def update_tau_a_from_da(self, da_q: torch.Tensor) -> torch.Tensor:
        """Update action-only EMA tau_a = EMA(rms(grad_a Q_bar)) from da_q = -(1/B)*grad_a Q_bar."""
        grad_a_q = -float(da_q.shape[0]) * da_q
        btau = grad_a_q.square().mean().clamp_min(1e-12).sqrt()
        ema = self.args.tau_a_ema
        self.tau_a.copy_(torch.where(self.tau_a <= 0.0, btau, (1.0 - ema) * self.tau_a + ema * btau).clamp_min(1e-3))
        return self.tau_a

    def _linearized_backprop(
        self, d_out: torch.Tensor, weights: tuple[torch.Tensor, ...],
        dg1_f: torch.Tensor, du1_f: torch.Tensor, dg2_f: torch.Tensor, du2_f: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        gu1, d1, gu2, d2, w3b = weights
        d3 = d_out @ w3b[:, :-1]
        da2 = d3 @ d2
        d2_b = torch.cat([da2 * dg2_f.unsqueeze(0), da2 * du2_f.unsqueeze(0)], dim=-1)
        d1_b = d2_b @ gu2
        da1 = d1_b @ d1
        d0_b = torch.cat([da1 * dg1_f.unsqueeze(0), da1 * du1_f.unsqueeze(0)], dim=-1)
        return (d0_b, d1_b, d2_b, d3, d_out)

    def update_curvature(
        self, x: torch.Tensor, f_zs: torch.Tensor, critic: nn.Module, fixed_encoder: nn.Module,
        *, init_tau_if_zero: bool = False, compute_align: bool = True,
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
            sqrt_lam = math.sqrt(args.lam_act)
            for l, (n_out, n_in) in enumerate(self.block_dims):
                self.A_ema[l].mul_(1.0 - b2).add_(A_hats[l], alpha=b2)
                self.B_ema[l].mul_(1.0 - b2).add_(B_hats[l], alpha=b2)
                A_l, B_l = self.A_ema[l] / bc2, self.B_ema[l] / bc2
                pi_l = torch.sqrt(
                    (B_l.diagonal().sum() / n_out).clamp_min(1e-8) / (A_l.diagonal().sum() / n_in).clamp_min(1e-8)
                ).clamp(1e-4, 1e4)
                B_d = 0.5 * (B_l + B_l.T) + (pi_l * sqrt_lam) * self._eye_B[l]
                A_d = 0.5 * (A_l + A_l.T) + (sqrt_lam / pi_l) * self._eye_A[l]
                L_B, info_B = torch.linalg.cholesky_ex(B_d, check_errors=False)
                L_A, info_A = torch.linalg.cholesky_ex(A_d, check_errors=False)
                self.L_B[l].copy_(torch.where(info_B == 0, L_B, self.L_B[l]))
                self.L_A[l].copy_(torch.where(info_A == 0, L_A, self.L_A[l]))
                L_B_invT = torch.linalg.solve_triangular(self.L_B[l].T, self._eye_B[l], upper=True)
                L_A_inv = torch.linalg.solve_triangular(self.L_A[l], self._eye_A[l], upper=False)
                self.L_B_invT[l].copy_(L_B_invT)
                self.L_A_inv[l].copy_(L_A_inv)
                self.B_d_inv[l].copy_(torch.cholesky_inverse(self.L_B[l]))
                self.A_d_inv[l].copy_(torch.cholesky_inverse(self.L_A[l]))

            if compute_align:
                # Exact per-state Hessian alignment: mean_b[ tr(H_pos @ Sigma_a) / (tr(Sigma_a)*tr(H_pos)/A_act) ]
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
        max_cond = torch.ones((), device=self.device, dtype=torch.float32)
        for l in range(5):
            ev_B = torch.linalg.eigvalsh(self.L_B[l] @ self.L_B[l].T)
            ev_A = torch.linalg.eigvalsh(self.L_A[l] @ self.L_A[l].T)
            max_cond = torch.maximum(max_cond, torch.maximum(ev_B[-1] / ev_B[0].clamp_min(1e-12), ev_A[-1] / ev_A[0].clamp_min(1e-12)))
        self.metrics[3].copy_(max_cond)
        return self.metrics[3]

    @torch.no_grad()
    def apply_mean_step(self, grad_flat: torch.Tensor) -> None:
        """CUDA-graph-safe natural-gradient mean update + trust region (ZERO precision weight decay)."""
        args = self.args
        self.actor_step.add_(1)
        t_f = self.actor_step.to(torch.float32)
        b1 = args.beta_1
        bc1 = (1.0 - torch.exp(t_f * math.log(b1))).clamp_min(1e-8)
        scale_g = (1.0 - b1) / self.tau_a.clamp_min(1e-3)

        g_blocks = self.split_flat(grad_flat)
        d_blocks: list[torch.Tensor] = []
        quad = torch.zeros((), device=self.device, dtype=torch.float32)
        for l in range(5):
            self.m_bufs[l].mul_(b1).add_(g_blocks[l] * scale_g)
            m_hat = self.m_bufs[l] / bc1
            D_l = self.B_d_inv[l] @ m_hat @ self.A_d_inv[l]
            d_blocks.append(D_l)
            quad = quad + (m_hat * D_l).sum()

        lr = args.lr_act
        tr_scale = torch.sqrt(2.0 * args.delta_tr / (lr * lr * quad).clamp_min(1e-12)).clamp_max(1.0)
        active_step = (self.actor_step > args.curvature_warmup_steps).to(torch.float32)
        self.mu.add_(self.pack_flat(d_blocks) * (-(lr * tr_scale * active_step)))
        self.metrics[1].copy_(quad.clamp_min(0.0).sqrt())
        self.metrics[2].copy_(tr_scale)

    def direct_step(
        self, x: torch.Tensor, f_zs: torch.Tensor, critic: nn.Module, fixed_encoder: nn.Module,
        *, step_idx: int | None = None,
    ) -> float:
        a_0 = self.layout.forward_single(x, self.mu, "proj_box")
        a_leaf = a_0.detach().requires_grad_(True)
        q_bar = eval_q_bar_detached(critic, fixed_encoder, x, a_leaf, f_zs)
        (da_q,) = torch.autograd.grad(-q_bar.mean(), (a_leaf,))
        self.update_tau_a_from_da(da_q)
        (g_flat,) = torch.autograd.grad(a_0, (self.mu,), grad_outputs=(da_q,))
        cur_t = int(self.actor_step.item()) if step_idx is None else step_idx
        if cur_t % self.args.curv_freq == 0 or self.curv_step == 0:
            self.update_curvature(x, f_zs, critic, fixed_encoder)
        self.apply_mean_step(g_flat)
        return float(q_bar.detach().mean().item())


class ActorBNGHostPolicy(SiTUGLUHostPolicy):
    """Host mirror with episode-coherent W_ep = M + (c_exp/sqrt(N_eff)) * L_B^{-T} Z L_A^{-1}."""

    def __init__(self, agent: ActorHAABNGAgent, num_envs: int):
        super().__init__(agent.layout, num_envs, mode="bp_ctrl", output_bound="proj_box", mu_src=agent.mu)
        self.bng, self.explore_mode = agent.bng, agent.args.explore_mode
        self.n_eff_act, self.c_exp, self.target_act_std = (
            float(agent.args.n_eff_act), float(agent.args.c_exp), float(agent.args.target_act_std)
        )
        self.z_blocks = [np.zeros((self.num_envs, no, ni), dtype=np.float32) for no, ni in self.bng.block_dims]
        self.lb_invT_np = [np.eye(no, dtype=np.float32) for no, _ in self.bng.block_dims]
        self.la_inv_np = [np.eye(ni, dtype=np.float32) for _, ni in self.bng.block_dims]
        self._did_initial_cal = False

    def init_episodes(self, rng: np.random.Generator) -> None:
        if self.explore_mode == "actor_bng":
            for l, (no, ni) in enumerate(self.bng.block_dims):
                self.z_blocks[l][0] = 0.0
                if self.num_envs > 1:
                    self.z_blocks[l][1:] = rng.standard_normal((self.num_envs - 1, no, ni)).astype(np.float32)
        self._rebuild_w_env()

    def _apply_env_slice(self, sl: slice) -> None:
        self.w_env[sl] = self.mu_np
        if self.explore_mode != "actor_bng":
            return
        scale, L = self.c_exp / math.sqrt(self.n_eff_act), self.layout
        n = self.w_env[sl].shape[0]
        if n == 0:
            return
        for l, s_w in enumerate((L.sl_gu1, L.sl_d1, L.sl_gu2, L.sl_d2)):
            dw = np.matmul(np.matmul(self.lb_invT_np[l][None], self.z_blocks[l][sl]), self.la_inv_np[l][None]) * scale
            self.w_env[sl, s_w] += dw.reshape(n, -1)
        dw4 = np.matmul(np.matmul(self.lb_invT_np[4][None], self.z_blocks[4][sl]), self.la_inv_np[4][None]) * scale
        self.w_env[sl, L.sl_w3] += dw4[:, :, :-1].reshape(n, -1)
        self.w_env[sl, L.sl_b3] += dw4[:, :, -1]

    def _rebuild_w_env(self) -> None:
        self.w_env[0] = self.mu_np
        if self.num_envs > 1:
            self._apply_env_slice(slice(1, self.num_envs))

    def on_episode_reset(self, env_idx: int, rng: np.random.Generator) -> None:
        if self.explore_mode == "actor_bng" and env_idx > 0:
            for l, (no, ni) in enumerate(self.bng.block_dims):
                self.z_blocks[l][env_idx] = rng.standard_normal((no, ni)).astype(np.float32)
            self._apply_env_slice(slice(env_idx, env_idx + 1))

    @torch.no_grad()
    def refresh(self) -> None:
        if self.explore_mode == "actor_bng":
            for l in range(5):
                self.lb_invT_np[l] = self.bng.L_B_invT[l].detach().cpu().numpy()
                self.la_inv_np[l] = self.bng.L_A_inv[l].detach().cpu().numpy()
        super().refresh()

    def calibrate_on_probe(self, x_probe_np: np.ndarray) -> None:
        """Proactively keep next-rollout act_std smoothly near target_act_std (prevents post-refresh spikes)."""
        if self.explore_mode != "actor_bng" or self.target_act_std <= 0.0 or self.num_envs <= 1:
            return
        a_mu = self.forward_single(x_probe_np, self.mu_np)
        n_iters = 2 if not self._did_initial_cal else 1
        for _ in range(n_iters):
            sq = sum(float(np.mean((self.forward_single(x_probe_np, self.w_env[e]) - a_mu) ** 2)) for e in range(1, self.num_envs))
            pred_std = math.sqrt(max(sq / (self.num_envs - 1), 1e-12))
            if pred_std <= 1e-5:
                break
            rate = 1.0 if (not self._did_initial_cal or pred_std > 1.5 * self.target_act_std or pred_std < 0.5 * self.target_act_std) else 0.5
            self.c_exp = float(np.clip(self.c_exp * ((self.target_act_std / pred_std) ** rate), 0.02, 50.0))
            self._rebuild_w_env()
        self._did_initial_cal = True

    def act_rollout(self, x: np.ndarray, rng: np.random.Generator, exploration_noise: float) -> np.ndarray:
        return self.forward_per_env(x) if self.explore_mode == "actor_bng" else super().act_rollout(x, rng, exploration_noise)


class ActorHAABNGAgent(TD7CleanAgent):
    """TD7CleanAgent subclass replacing ONLY the actor optimizer & rollout exploration with H_aa-BNG."""

    def _init_engine(self, maybe_compile) -> None:
        want_graphs = self.args.use_cuda_graphs
        self.args.use_cuda_graphs = False
        super()._init_engine(maybe_compile)
        self.args.use_cuda_graphs = want_graphs

        if not self.use_triton_critic and not self.args.nonlocal_pull:
            self._actor_fwd_compiled = maybe_compile(self._actor_fwd_fn)
            self._actor_q_only_compiled = maybe_compile(self._actor_q_only_fn)

        self.bng = ActorHAABNGOptimizer(self.layout, self.mu, self.args, self.device)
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
                self.replay.priority, self.replay.max_priority, self.running_max, self.running_min,
                self.tau_a, self.metrics, self._curv_x, self._curv_fzs, *self.bng.state_tensors(),
            ]
            step_fns = [self._step_critic, self._step_both] + ([self._step_block] if self.graph_block_size > 1 else [])
            self._graphs = _capture_hybrid_graphs(step_fns, custom_objs, torch_opts, state_tensors, warmup=3)

    def make_host_policy(self, num_envs: int) -> ActorBNGHostPolicy:
        return ActorBNGHostPolicy(self, num_envs)

    def _run_actor_step_triton(
        self, x_sl, x_bf_sl, a_rep_sl, fzs_bf_sl, fzsa_bf_sl, zsa1_base_sl, act_step_off: int, *, record_metrics: bool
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
        _actor_obj_grad_kernel[(n_blk_b,)](
            self._ab_q, self._dummy_f32, self._aa_a, self._dummy_f32, self._dummy_f32, self._dummy_f32,
            self._ab_dq, self._dummy_f32, self._dummy_f32, self.metrics, 0.0, 1.0, 0.0,
            MODE=0, K_MODES=1, RECORD_METRICS=record_metrics, B=B, A_DIM=A, A_PAD=self._A_PAD,
            DZ=1, DZ_PAD=16, BLOCK_B=16, num_warps=4,
        )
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
        self.bng.apply_mean_step(self.actor_opt.grads[0])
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
            loss_q, q_bar_0 = self._actor_q_only_compiled(a_leaf, x, f_zs)
            (da_q,) = torch.autograd.grad(loss_q, (a_leaf,))
            self.bng.update_tau_a_from_da(da_q)
            if args.nonlocal_pull:
                with torch.no_grad():
                    da_total, new_tau, loss_nl, jf, wm, gr = self._nl_pt_compiled(
                        x, a, f_zsa, f_zs, a_0.detach(), q_bar_0, da_q, self.tau_a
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
            self.bng.apply_mean_step(g_flat)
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
        remaining, rate, pf, bs = int(num_updates), self.args.target_update_rate, self.args.policy_freq, self.graph_block_size
        while remaining > 0:
            until_hard = rate - (self.training_steps % rate)
            if bs > 1 and remaining >= bs and until_hard >= bs and (self.training_steps % pf == 0):
                self._replay_graph(self._graphs[2]) if self._graphs is not None else self._step_block()
                self.bng.update_curvature(
                    self._curv_x, self._curv_fzs, self.critic, self.fixed_encoder,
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
    def measure_rollout_act_std(self, s_te: torch.Tensor, a_te: torch.Tensor) -> torch.Tensor:
        if s_te.shape[1] <= 1:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        x_exp = transform_obs_torch(s_te[:, 1:].reshape(-1, self.raw_obs_dim), self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        a_mu = self.layout.forward_single(x_exp, self.mu, "proj_box")
        return (a_te[:, 1:].reshape(-1, self.act_dim) - a_mu).square().mean().clamp_min(1e-12).sqrt()


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for actor_haa_bng_v1")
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
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n%s" % ("\n".join(f"|{k}|{v}|" for k, v in vars(args).items())))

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
        agent = ActorHAABNGAgent(raw_obs_dim, act_dim, args, device)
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
                act_fn=lambda _o: np.ascontiguousarray(act_mid + act_half * rng.uniform(-1.0, 1.0, (args.num_envs, act_dim)).astype(np.float32)),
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

            should_log = did_update and (iteration % args.log_interval_rollouts == 0 or iteration == num_iterations)
            should_diag = did_update and (iteration % args.diag_interval_rollouts == 0 or iteration == num_iterations)
            if should_log or should_diag:
                mt = {
                    "critic/encoder_loss": agent.metrics[0], "critic/loss": agent.metrics[1],
                    "critic/q_mean": agent.metrics[2], "critic/absolute_td": agent.metrics[3],
                    "critic/priority_floor_fraction": agent.metrics[4], "actor/loss": agent.metrics[6],
                    "critic/prefit_ev": prefit_ev, "bng/tau_a": agent.bng.tau_a, "bng/act_std": act_std_t,
                    "bng/hessian_align": agent.bng.metrics[0], "bng/quad_norm": agent.bng.metrics[1],
                    "bng/tr_scale": agent.bng.metrics[2], "bng/max_cond": agent.bng.compute_max_cond(),
                }
                if args.traj_max_backup:
                    mt["leap/replay_max_frac"] = agent.metrics[8]
                if args.nonlocal_pull:
                    mt.update({"leap/nl_jump_frac": agent.metrics[9], "leap/nl_w_mean": agent.metrics[10], "leap/nl_grad_ratio": agent.metrics[11]})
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
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                print(
                    f"[haa_bng|{args.critic_arch}|{args.explore_mode}] step={global_step} "
                    f"eval_ret={em['eval/episodic_return']:.1f} overest={em['eval/q_overest_ratio']:.3f} "
                    f"SPS={int(sps)} tau_a={last_logged.get('bng/tau_a', 0.0):.2f} "
                    f"align={last_logged.get('bng/hessian_align', 1.0):.3f} act_std={last_logged.get('bng/act_std', 0.0):.3f}",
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

        summary.update(
            global_step=global_step, training_steps=agent.training_steps, replay_size=agent.replay.size,
            last_logged=last_logged,
            update_ms_per_rollout=float(np.median(update_times_ms)) if update_times_ms else 0.0,
            sps=(global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6),
            agent=agent, host_policy=host_policy,
        )
    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
