# Critic K-FAC BNG v1 — True-GGN Matrix-Normal Critic BNG + Episode-Reset Implicit-Function Thompson Rollouts.
#
# Key ideas & novelty:
#   - True-GGN (NOT Empirical Fisher) Matrix-Normal Bayesian Natural Gradient on the 4 linear blocks
#     (q0..q3) of each Twin-Q head (ln_situglu default, ln_elu supported; LayerNorm affine params on
#     light Adam), computed in ONE analytical forward+Jacobian pass (fullgraph + CUDA-graph safe).
#   - Scale-aware Huber residual delta_h = max(1, sigma_obs) with exact [Q] units + scale-invariant
#     Bayesian posterior q(W_Q) and dimensionless Q-space KL trust region (exact Q -> c*Q invariance).
#   - Optional Bellman-Residual Jacobian posterior (--gamma-epi > 0) yielding strictly PSD factors
#     for epistemic uncertainty q(W_Q) while keeping mean mu_Q on 1-step True-GGN.
#   - Episode-Reset Implicit-Function Thompson Rollouts (--explore-mode implicit_ts): on episode
#     reset of env k in 1..E-1 ONLY, sample eps_Q ~ q(W_Q), compute central-diff JVP U_fd and its
#     1st-order policy gradient g_epi on B_epi=512 replay states, pull back through actor Adam
#     curvature with exact Q-unit cancellation, and assign W_ep^(k) = mu_pi + delta_W (zero Gauss noise).
#
# Hypothesis: True-GGN natural gradients accelerate critic curvature tracking while calibrated
# critic-posterior IFT Thompson rollouts drive temporally coherent, self-annealing basin exploration
# with <1% overhead and strictly one actor forward pass per env step.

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

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.epinet_belief.epinet_belief_v2_fast import (
    SiTUGLUHostPolicy,
    TrackingPooledObsNorm,
    lift_obs_np,
    save_checkpoint,
    transform_obs_torch,
)
from cleanrl.leap_bng.td7_clean_v1 import (
    Args as BaseArgs,
    LNEluTwinQCritic,
    LNSiTUGLUTwinQCritic,
    TD7CleanAgent,
    _capture_hybrid_graphs,
    compute_nonlocal_pull_terms,
    compute_rollout_next_actions,
    evaluate_with_q_telemetry,
)
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args(BaseArgs):
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """experiment name"""
    critic_arch: Literal["ln_elu", "ln_situglu"] = "ln_situglu"
    """Twin-Q critic architecture: ln_situglu (default) | ln_elu"""
    critic_opt: Literal["kfac_bng", "adam"] = "kfac_bng"
    """critic optimizer: kfac_bng (True-GGN Matrix-Normal BNG) | adam"""
    explore_mode: Literal["implicit_ts", "gauss"] = "implicit_ts"
    """rollout exploration: implicit_ts (episode-reset IFT Thompson) | gauss"""

    # True-GGN Matrix-Normal Critic BNG
    kfac_lr: float = 3e-3
    """natural-gradient critic learning rate"""
    kfac_beta1: float = 0.9
    """critic natural-gradient momentum decay"""
    kfac_beta2: float = 0.005
    """True-GGN factor and scale EMA rate"""
    kfac_n_eff: float = 5000.0
    """effective sample size N_eff_Q for Bayesian critic posterior"""
    kfac_lam: float = 10.0
    """isotropic prior precision lam_Q for critic posterior"""
    kfac_delta_tr: float = 0.05
    """dimensionless Q-space KL trust-region radius"""
    critic_inv_freq: int = 16
    """amortized Cholesky refresh period in critic steps"""
    ln_lr: float = 3e-4
    """light Adam learning rate for critic LayerNorm affine parameters"""
    gamma_epi: float = 0.0
    """Bellman-Residual Jacobian discount for posterior q(W_Q) (0 disables; e.g. 0.85)"""
    lcb_beta: float = 1.0
    """epistemic LCB multiplier when --nonlocal-pull is enabled with kfac_bng"""

    # Episode-Reset Implicit-Function Thompson Rollouts
    epi_batch_size: int = 512
    """replay batch size B_epi for episode-reset IFT pullback"""
    epi_jvp_eta: float = 0.05
    """central-difference JVP step eta for U_fd"""
    epi_step_scale: float = 0.002
    """dimensionless Adam-curvature pullback step scale"""
    epi_da_cap: float = 0.40
    """soft safety RMS action-shift cap"""


# ---------------------------------------------------------------------------
# Exact Analytical 1-Pass Critic Forward + Jacobian Helpers
# ---------------------------------------------------------------------------


def _ln_fwd(pre: torch.Tensor, ln) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xc = pre - pre.mean(dim=-1, keepdim=True)
    inv_std = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + ln.eps)
    u = xc * inv_std
    return u * ln.weight + ln.bias, u, inv_std


def _ln_bwd(dz: torch.Tensor, u: torch.Tensor, inv_std: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    du = dz * weight
    return inv_std * (du - du.mean(dim=-1, keepdim=True) - u * (du * u).mean(dim=-1, keepdim=True))


def _act_fwd_bwd_fn(z: torch.Tensor, is_situglu: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if is_situglu:
        g, u = z.chunk(2, dim=-1)
        tg = torch.tanh(g * 0.25)
        tu = torch.tanh(u * 0.04)
        sig = torch.sigmoid(g)
        cg = 4.0 * tg
        cu = 25.0 * tu
        h = (cg * sig) * cu
        dg = ((1.0 - tg * tg) * sig + cg * sig * (1.0 - sig)) * cu
        du = (cg * sig) * (1.0 - tu * tu)
        return h, dg, du
    h = F.elu(z)
    d = torch.where(z > 0.0, torch.ones_like(z), torch.exp(z.clamp_max(0.0)))
    return h, d, None


def _act_bwd_apply(dh: torch.Tensor, d1: torch.Tensor, d2: torch.Tensor | None) -> torch.Tensor:
    if d2 is not None:
        return torch.cat([dh * d1, dh * d2], dim=-1)
    return dh * d1


def critic_forward_jacobian(
    critic: LNEluTwinQCritic | LNSiTUGLUTwinQCritic,
    x: torch.Tensor,
    a: torch.Tensor,
    f_zsa: torch.Tensor,
    f_zs: torch.Tensor,
):
    """Exact 1-pass forward + analytical Jacobian dQ_k/dpre_l (zero autograd overhead).

    Returns:
        q: [B, 2]
        a_list: [a0, a1, a2, a3] where a0..a2 append a 1-column for bias, a3 = h2 (no bias)
        j_list: [j0, j1, j2] preactivation Jacobians [2, B, n_out_l] (j3 == 1 identically)
        ln_cache: ((u0, dz0), (u1, dz1), (u2, dz2)) for exact LayerNorm affine gradients
    """
    is_situglu = isinstance(critic, LNSiTUGLUTwinQCritic)
    B = x.shape[0]
    ones = torch.ones((2, B, 1), device=x.device, dtype=x.dtype)

    sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, B, -1)
    a0 = torch.cat([sa, ones], dim=-1)
    pre0 = critic.q0(sa)
    h0, u0, is0 = _ln_fwd(pre0, critic.ln0)

    emb = torch.cat([f_zsa, f_zs], dim=-1).unsqueeze(0).expand(2, B, -1)
    in1 = torch.cat([h0, emb], dim=-1)
    a1 = torch.cat([in1, ones], dim=-1)
    pre1 = critic.q1(in1)
    z1, u1, is1 = _ln_fwd(pre1, critic.ln1)
    h1, d1a, d1b = _act_fwd_bwd_fn(z1, is_situglu)

    a2 = torch.cat([h1, ones], dim=-1)
    pre2 = critic.q2(h1)
    z2, u2, is2 = _ln_fwd(pre2, critic.ln2)
    h2, d2a, d2b = _act_fwd_bwd_fn(z2, is_situglu)

    q = critic.q3(h2).squeeze(-1).transpose(0, 1)

    # Analytical 1-pass backward from dQ_k / dQ_k = 1
    dh2 = critic.q3.weight.squeeze(-1).unsqueeze(1).expand(2, B, -1)
    dz2 = _act_bwd_apply(dh2, d2a, d2b)
    j2 = _ln_bwd(dz2, u2, is2, critic.ln2.weight)

    dh1 = torch.bmm(j2, critic.q2.weight.mT)
    dz1 = _act_bwd_apply(dh1, d1a, d1b)
    j1 = _ln_bwd(dz1, u1, is1, critic.ln1.weight)

    dh0 = torch.bmm(j1, critic.q1.weight[:, : critic.hdim, :].mT)
    j0 = _ln_bwd(dh0, u0, is0, critic.ln0.weight)

    return q, (a0, a1, a2, h2), (j0, j1, j2), ((u0, dh0), (u1, dz1), (u2, dz2))


def critic_forward_perturbed(
    critic: LNEluTwinQCritic | LNSiTUGLUTwinQCritic,
    x: torch.Tensor,
    a: torch.Tensor,
    f_zsa: torch.Tensor,
    f_zs: torch.Tensor,
    eps_list: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    scale: float,
) -> torch.Tensor:
    """Evaluate Twin-Q with weight perturbation mu_Q + scale * eps_Q (detached weights, grad flows to a)."""
    is_situglu = isinstance(critic, LNSiTUGLUTwinQCritic)
    B = x.shape[0]
    e0, e1, e2, e3 = eps_list

    def _lin(layer, inp, eps, has_bias_eps: bool):
        if has_bias_eps:
            w = layer.weight.detach() + scale * eps[:, :, :-1].mT
            b = layer.bias.detach() + scale * eps[:, :, -1:].mT
        else:
            w = layer.weight.detach() + scale * eps.mT
            b = layer.bias.detach()
        return torch.baddbmm(b, inp, w)

    sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, B, -1)
    h = critic.ln0.forward_detached(_lin(critic.q0, sa, e0, True))
    emb = torch.cat([f_zsa, f_zs], dim=-1).unsqueeze(0).expand(2, B, -1)
    z1 = critic.ln1.forward_detached(_lin(critic.q1, torch.cat([h, emb], dim=-1), e1, True))
    h1 = situ_glu(*z1.chunk(2, dim=-1)) if is_situglu else F.elu(z1)
    z2 = critic.ln2.forward_detached(_lin(critic.q2, h1, e2, True))
    h2 = situ_glu(*z2.chunk(2, dim=-1)) if is_situglu else F.elu(z2)
    return _lin(critic.q3, h2, e3, False).squeeze(-1).transpose(0, 1)


def _cholesky_inv_async(mat: torch.Tensor, eye: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sync-free scale-covariant GPU Cholesky L, L^{-1}, and mat^{-1} = L^{-T} L^{-1}."""
    diag_mean = mat.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
    L, _ = torch.linalg.cholesky_ex(mat + (1e-7 * diag_mean) * eye, check_errors=False)
    L_inv = torch.linalg.solve_triangular(L, eye.expand_as(mat), upper=False)
    mat_inv = torch.bmm(L_inv.mT, L_inv)
    return L, L_inv, mat_inv


# ---------------------------------------------------------------------------
# Critic K-FAC BNG + Implicit-Function Thompson Agent
# ---------------------------------------------------------------------------


class CriticKFACBNGAgent(TD7CleanAgent):
    """TD7CleanAgent upgraded with True-GGN Matrix-Normal Critic BNG and IFT Thompson Rollouts."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        if args.critic_arch not in ("ln_elu", "ln_situglu"):
            raise ValueError(f"critic_kfac_bng_v1 requires ln_elu or ln_situglu, got {args.critic_arch!r}")
        if args.explore_mode == "implicit_ts" and args.critic_opt != "kfac_bng":
            raise ValueError("explore_mode='implicit_ts' requires critic_opt='kfac_bng'")
        self._args_kfac = args
        super().__init__(raw_obs_dim, act_dim, args, device)

    def _init_kfac_buffers(self) -> list[torch.Tensor]:
        args, device = self.args, self.device
        c = self.critic
        f32 = dict(device=device, dtype=torch.float32)

        self._q_layers = (c.q0, c.q1, c.q2, c.q3)
        self._ln_params = (
            c.ln0.weight, c.ln0.bias, c.ln1.weight, c.ln1.bias, c.ln2.weight, c.ln2.bias
        )
        # Shapes (n_out, n_in): q0..q2 fold bias (+1), q3 has no bias uncertainty factor
        self._block_shapes = (
            (c.q0.weight.shape[2], c.q0.weight.shape[1] + 1),
            (c.q1.weight.shape[2], c.q1.weight.shape[1] + 1),
            (c.q2.weight.shape[2], c.q2.weight.shape[1] + 1),
            (1, c.q3.weight.shape[1]),
        )

        self.A_ema = [torch.zeros(2, nin, nin, **f32) for _, nin in self._block_shapes]
        self.G_ema = [torch.zeros(2, nout, nout, **f32) for nout, _ in self._block_shapes[:3]]
        self.m_w = [torch.zeros(2, nout, nin, **f32) for nout, nin in self._block_shapes]
        self.m_b3 = torch.zeros(2, 1, 1, **f32)
        self.ln_m = [torch.zeros_like(p) for p in self._ln_params]
        self.ln_v = [torch.zeros_like(p) for p in self._ln_params]

        self.use_gamma_epi = args.gamma_epi > 0.0
        if self.use_gamma_epi:
            self.A_B_ema = [torch.zeros(2, nin, nin, **f32) for _, nin in self._block_shapes]
            self.G_B_ema = [torch.zeros(2, nout, nout, **f32) for nout, _ in self._block_shapes[:3]]
        else:
            self.A_B_ema = []
            self.G_B_ema = []

        self._eye_a = [torch.eye(nin, **f32).unsqueeze(0) for _, nin in self._block_shapes]
        self._eye_b = [torch.eye(nout, **f32).unsqueeze(0) for nout, _ in self._block_shapes[:3]]

        # Cached inverse Cholesky & precision inverses for optimizer (1-step True-GGN)
        lam_s = math.sqrt(args.kfac_lam)
        self.L_A_inv = [
            torch.eye(nin, **f32).unsqueeze(0).repeat(2, 1, 1) / (math.sqrt(lam_s) if i < 3 else lam_s)
            for i, (_, nin) in enumerate(self._block_shapes)
        ]
        self.L_B_inv = [
            torch.eye(nout, **f32).unsqueeze(0).repeat(2, 1, 1) / math.sqrt(lam_s)
            for nout, _ in self._block_shapes[:3]
        ]
        self.A_inv = [torch.bmm(m.mT, m) for m in self.L_A_inv]
        self.B_inv = [torch.bmm(m.mT, m) for m in self.L_B_inv]

        # Separate posterior factor cache for q(W_Q) when gamma_epi > 0 (else aliased)
        if self.use_gamma_epi:
            self.L_post_A_inv = [t.clone() for t in self.L_A_inv]
            self.L_post_B_inv = [t.clone() for t in self.L_B_inv]
            self.A_post_inv = [t.clone() for t in self.A_inv]
            self.B_post_inv = [t.clone() for t in self.B_inv]
        else:
            self.L_post_A_inv = self.L_A_inv
            self.L_post_B_inv = self.L_B_inv
            self.A_post_inv = self.A_inv
            self.B_post_inv = self.B_inv

        self.kfac_step_t = torch.zeros((), **f32)
        self.q_std_ema = torch.zeros((), **f32)
        self.sigma_obs_sq_ema = torch.zeros((), **f32)
        self.tr_scale_last = torch.ones((), **f32)
        self.kfac_cond_max = torch.ones((), **f32)
        self._kfac_initialized = False

        # Epistemic rollout telemetry accumulators
        self.epi_da_rms_sum = 0.0
        self.epi_cap_hit_sum = 0.0
        self.epi_cos_sum = 0.0
        self.epi_reset_count = 0

        state = [
            *self.critic.parameters(),
            *self.A_ema,
            *self.G_ema,
            *self.A_B_ema,
            *self.G_B_ema,
            *self.m_w,
            self.m_b3,
            *self.ln_m,
            *self.ln_v,
            self.kfac_step_t,
            self.q_std_ema,
            self.sigma_obs_sq_ema,
            self.tr_scale_last,
        ]
        return state

    def _init_engine(self, maybe_compile) -> None:
        if self.args.critic_opt == "adam":
            super()._init_engine(maybe_compile)
            return

        args, device = self.args, self.device
        B, S, A = args.batch_size, self.obs_dim, self.act_dim
        self._B = B
        self._DW_K = 64 if B % 64 == 0 else (32 if B % 32 == 0 else 16)
        from cleanrl.epinet_belief.epinet_belief_v2_fast import FlatMasterShadowState, _next_pow2_min

        self._S_PAD = _next_pow2_min(S, 16)
        self._A_PAD = _next_pow2_min(A, 16)
        self._OANO_DIM = 2 * S + A
        self._ZSA_IN_DIM = 256 + A

        self._enc_stream = torch.cuda.Stream(device=device, priority=-1)
        self._enc_fork_evt = torch.cuda.Event()
        self._enc_join_evt = torch.cuda.Event()

        bf = dict(device=device, dtype=torch.float16)
        f32 = dict(device=device, dtype=torch.float32)
        custom_objs = []
        torch_opts = []

        if self.use_triton_encoder:
            self.encoder_opt = FlatMasterShadowState(self.encoder, lr=args.encoder_lr)
            custom_objs.append(self.encoder_opt)
            self._e_obs = torch.zeros(B, S, **bf)
            self._e_p1 = torch.zeros(B, 256, **bf)
            self._e_h1 = torch.zeros(2 * B, 256, **bf)
            self._e_p2 = torch.zeros(B, 256, **bf)
            self._e_h2 = torch.zeros(2 * B, 256, **bf)
            self._e_p3 = torch.zeros(B, 256, **f32)
            self._e_dinv = torch.zeros(B, **f32)
            self._e_zso = torch.zeros(B, 256, **bf)
            self._e_zain = torch.zeros(B, self._ZSA_IN_DIM, **bf)
            self._e_zsn = torch.zeros(B, 256, **f32)
            self._e_zp1 = torch.zeros(B, 256, **bf)
            self._e_zh1 = torch.zeros(B, 256, **bf)
            self._e_zp2 = torch.zeros(B, 256, **bf)
            self._e_zh2 = torch.zeros(B, 256, **bf)
            self._e_dpred = torch.zeros(B, 256, **bf)
            self._e_dzp2 = torch.zeros(B, 256, **bf)
            self._e_dzp1 = torch.zeros(B, 256, **bf)
            self._e_dp3 = torch.zeros(B, 256, **bf)
            self._e_dp2 = torch.zeros(B, 256, **bf)
            self._e_dp1 = torch.zeros(B, 256, **bf)
        else:
            self.encoder_opt = None
            self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr, fused=True)
            torch_opts.append(self.encoder_optimizer)
            self._encoder_loss_compiled = maybe_compile(self._encoder_loss_fn)

        self.critic_opt = None
        self.actor_opt = None
        self.critic.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam([self.mu], lr=args.actor_lr, fused=True)
        torch_opts.append(self.actor_optimizer)

        kfac_state = self._init_kfac_buffers()

        self._precompute_single = maybe_compile(self._precompute_kfac_fn)
        self._precompute_block = maybe_compile(self._precompute_kfac_fn)
        self._kfac_critic_step_compiled = maybe_compile(self._kfac_critic_step_fn)
        self._actor_fwd_compiled = maybe_compile(self._actor_fwd_fn)
        self._actor_q_only_compiled = maybe_compile(self._actor_q_only_fn)
        if args.nonlocal_pull:
            self._nl_kfac_compiled = maybe_compile(self._nl_kfac_combine_fn)

        self._step_critic = self._make_kfac_single_step(update_actor=False)
        self._step_both = self._make_kfac_single_step(update_actor=True)
        self._step_block = self._make_kfac_block_step(self.graph_block_size)

        state_tensors = [
            *kfac_state,
            self.replay.priority,
            self.replay.max_priority,
            self.running_max,
            self.running_min,
            self.tau_a,
            self.metrics,
        ]
        if args.use_cuda_graphs:
            step_fns = [self._step_critic, self._step_both]
            if self.graph_block_size > 1:
                step_fns.append(self._step_block)
            self._graphs = _capture_hybrid_graphs(step_fns, custom_objs, torch_opts, state_tensors, warmup=3)
            from cleanrl.shared.graph_step import ReplayWindow

            self._replay_window = ReplayWindow(depth=2) if torch.version.hip else None
        else:
            self._graphs = None
            self._replay_window = None

    # ---- K-FAC Critic Precompute, Online Step, & Factor Refresh -----------

    def _precompute_kfac_fn(
        self,
        s_raw: torch.Tensor,
        a: torch.Tensor,
        s_next_raw: torch.Tensor,
        r: torch.Tensor,
        not_done: torch.Tensor,
        next_a_rep: torch.Tensor,
        has_next_a: torch.Tensor,
        noise_1: torch.Tensor,
        noise_2: torch.Tensor,
        min_target: torch.Tensor,
        max_target: torch.Tensor,
    ):
        args = self.args
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)

        with torch.autocast("cuda", dtype=torch.float16):
            ft_zs = self.fixed_encoder_target.zs(x_next)
            f_zs = self.fixed_encoder.zs(x)
            f_zsa = self.fixed_encoder.zsa(f_zs, a)

        q_targ, replay_max_frac = self._compute_bellman_targets(
            x_next, r, not_done, next_a_rep, has_next_a, noise_1, noise_2, min_target, max_target,
            ft_zs, use_legacy_eval=False,
        )

        if self.use_gamma_epi:
            a_next_pi = self.layout.forward_single(x_next, self.mu.detach(), "proj_box")
            with torch.autocast("cuda", dtype=torch.float16):
                f_zs_next = self.fixed_encoder.zs(x_next)
                f_zsa_next = self.fixed_encoder.zsa(f_zs_next, a_next_pi)
            f_zs_n_f = f_zs_next.float()
            f_zsa_n_f = f_zsa_next.float()
        else:
            a_next_pi = a
            f_zs_n_f = f_zs.float()
            f_zsa_n_f = f_zsa.float()

        x_bf = x.clamp(-65000.0, 65000.0).half()
        a_bf = a.clamp(-65000.0, 65000.0).half()
        xn_bf = x_next.clamp(-65000.0, 65000.0).half()
        oano = torch.cat([x_bf, a_bf, xn_bf], dim=-1)
        return (
            q_targ, replay_max_frac, oano, x, x_next, a.contiguous(),
            f_zs.float(), f_zsa.float(), a_next_pi, f_zs_n_f, f_zsa_n_f, not_done.squeeze(-1),
            q_targ.max(), q_targ.min(),
        )

    def _current_scales(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_std = self.q_std_ema.clamp_min(1.0)
        sig2 = self.sigma_obs_sq_ema.clamp_min((0.05 * q_std).square())
        return q_std, sig2, sig2.sqrt()

    def _kfac_critic_step_fn(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        f_zs: torch.Tensor,
        f_zsa: torch.Tensor,
        q_targ: torch.Tensor,
        x_next: torch.Tensor,
        a_next_pi: torch.Tensor,
        f_zs_next: torch.Tensor,
        f_zsa_next: torch.Tensor,
        not_done: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        args = self.args
        B = x.shape[0]
        inv_b = 1.0 / float(B)
        beta1 = args.kfac_beta1
        beta2 = args.kfac_beta2
        n_eff = args.kfac_n_eff
        lam = args.kfac_lam

        q, a_list, j_list, ln_cache = critic_forward_jacobian(self.critic, x, a, f_zsa, f_zs)

        # Scale-aware Huber residual in exact [Q] units + LAP priorities unchanged
        q_bar = q.mean(dim=1)
        td_signed = q - q_targ.unsqueeze(1)
        td_abs = td_signed.abs()

        batch_q_std = q_bar.std(unbiased=False)
        is_first = self.kfac_step_t < 0.5
        new_q_std_ema = torch.where(is_first, batch_q_std, (1.0 - beta2) * self.q_std_ema + beta2 * batch_q_std)
        self.q_std_ema.copy_(new_q_std_ema)
        q_std = new_q_std_ema.clamp_min(1.0)

        batch_sig2 = td_signed.square().clamp_max((0.5 * q_std).square()).mean()
        new_sig2_ema = torch.where(is_first, batch_sig2, (1.0 - beta2) * self.sigma_obs_sq_ema + beta2 * batch_sig2)
        self.sigma_obs_sq_ema.copy_(new_sig2_ema)
        sig2 = new_sig2_ema.clamp_min((0.05 * q_std).square())
        sigma_obs = sig2.sqrt()

        delta_h = sigma_obs.clamp_min(1.0)
        e_bt = td_signed.clamp(-delta_h, delta_h)  # [B, 2]
        e_2b1 = e_bt.transpose(0, 1).unsqueeze(-1)  # [2, B, 1]

        self.kfac_step_t.add_(1.0)
        bc1 = 1.0 - beta1 ** self.kfac_step_t
        inv_bc1 = 1.0 / bc1

        # Exact True-GGN factors (A_hat, G_hat) and exact TD gradients in 1 pass
        prec_scale = n_eff / sig2
        d_list = []
        quad = torch.zeros(2, device=x.device, dtype=x.dtype)
        for l in range(4):
            al = a_list[l]
            A_hat = inv_b * torch.bmm(al.mT, al)
            self.A_ema[l].mul_(1.0 - beta2).add_(A_hat, alpha=beta2)
            if l < 3:
                jl = j_list[l]
                G_hat = inv_b * torch.bmm(jl.mT, jl)
                self.G_ema[l].mul_(1.0 - beta2).add_(G_hat, alpha=beta2)
                grad_w = inv_b * torch.bmm((jl * e_2b1).mT, al)
                self.m_w[l].mul_(beta1).add_(grad_w, alpha=1.0 - beta1)
                m_hat = self.m_w[l] * inv_bc1
                D_l = prec_scale * torch.bmm(torch.bmm(self.B_inv[l], m_hat), self.A_inv[l])
            else:
                grad_w = inv_b * torch.bmm(e_2b1.mT, al)
                self.m_w[3].mul_(beta1).add_(grad_w, alpha=1.0 - beta1)
                m_hat = self.m_w[3] * inv_bc1
                D_l = prec_scale * torch.bmm(m_hat, self.A_inv[3])
            d_list.append(D_l)
            quad = quad + (m_hat * D_l).sum(dim=(1, 2))

        # Scalar natural gradient for q3.bias (scale-invariant; zero posterior noise on q3.bias)
        grad_b3 = e_2b1.mean(dim=1, keepdim=True)  # [2, 1, 1]
        self.m_b3.mul_(beta1).add_(grad_b3, alpha=1.0 - beta1)
        m_hat_b3 = self.m_b3 * inv_bc1
        D_b3 = prec_scale * m_hat_b3 / (prec_scale + lam / q_std.square())
        quad = quad + (m_hat_b3 * D_b3).sum(dim=(1, 2))

        # Optional Bellman-Residual Jacobian PSD factors (strictly for posterior q(W_Q))
        if self.use_gamma_epi:
            _, ap_list, jp_list, _ = critic_forward_jacobian(self.critic, x_next, a_next_pi, f_zsa_next, f_zs_next)
            g_b = (args.gamma_epi * not_done).view(1, B, 1)  # [1, B, 1]
            for l in range(3):
                al, apl = a_list[l], ap_list[l]
                jl, jpl = j_list[l], jp_list[l]
                nin, nout = al.shape[-1], jl.shape[-1]
                a2 = al.square().sum(dim=-1, keepdim=True)
                ap2 = apl.square().sum(dim=-1, keepdim=True)
                aap = (al * apl).sum(dim=-1, keepdim=True)
                j2 = jl.square().sum(dim=-1, keepdim=True)
                jp2 = jpl.square().sum(dim=-1, keepdim=True)
                jjp = (jl * jpl).sum(dim=-1, keepdim=True)

                G_B = (inv_b / float(nin)) * (
                    torch.bmm((jl * a2).mT, jl)
                    + torch.bmm((jpl * (g_b * g_b * ap2)).mT, jpl)
                    - torch.bmm((jl * (g_b * aap)).mT, jpl)
                    - torch.bmm((jpl * (g_b * aap)).mT, jl)
                )
                A_B = (inv_b / float(nout)) * (
                    torch.bmm((al * j2).mT, al)
                    + torch.bmm((apl * (g_b * g_b * jp2)).mT, apl)
                    - torch.bmm((al * (g_b * jjp)).mT, apl)
                    - torch.bmm((apl * (g_b * jjp)).mT, al)
                )
                self.G_B_ema[l].mul_(1.0 - beta2).add_(G_B, alpha=beta2)
                self.A_B_ema[l].mul_(1.0 - beta2).add_(A_B, alpha=beta2)
            phi_B = a_list[3] - g_b * ap_list[3]
            A_B3 = inv_b * torch.bmm(phi_B.mT, phi_B)
            self.A_B_ema[3].mul_(1.0 - beta2).add_(A_B3, alpha=beta2)

        # Dimensionless Q-space KL trust region: 0.5 * lr^2 * (quad / sigma_obs^2) <= delta_tr_crit
        lr = args.kfac_lr
        quad_kl = quad / sig2
        scale = torch.sqrt((2.0 * args.kfac_delta_tr) / (lr * lr * quad_kl).clamp_min(1e-12)).clamp_max(1.0)
        step = (lr * scale).view(2, 1, 1)
        self.tr_scale_last.copy_(scale.mean())

        for l in range(3):
            layer = self._q_layers[l]
            D_l = d_list[l]
            layer.weight.sub_(step * D_l[:, :, :-1].mT)
            layer.bias.sub_(step * D_l[:, :, -1:].mT)
        self.critic.q3.weight.sub_(step * d_list[3].mT)
        self.critic.q3.bias.sub_(step * D_b3)

        # Light Adam on LayerNorm affine params (exact TD gradients from the same single pass!)
        ln_b1, ln_b2, ln_eps = 0.9, 0.999, 1e-8
        ln_bc1 = 1.0 - ln_b1 ** self.kfac_step_t
        ln_bc2 = 1.0 - ln_b2 ** self.kfac_step_t
        ln_step = args.ln_lr * torch.sqrt(ln_bc2) / ln_bc1
        for i, (u_l, dz_l) in enumerate(ln_cache):
            e_dz = dz_l * e_2b1
            g_w = (e_dz * u_l).mean(dim=1, keepdim=True)
            g_b = e_dz.mean(dim=1, keepdim=True)
            for idx, g_p in ((2 * i, g_w), (2 * i + 1, g_b)):
                p = self._ln_params[idx]
                self.ln_m[idx].mul_(ln_b1).add_(g_p, alpha=1.0 - ln_b1)
                self.ln_v[idx].mul_(ln_b2).addcmul_(g_p, g_p, value=1.0 - ln_b2)
                p.addcdiv_(self.ln_m[idx], self.ln_v[idx].sqrt().add_(ln_eps), value=-ln_step)

        huber = torch.where(
            td_abs <= delta_h, 0.5 * td_signed.square(), delta_h * (td_abs - 0.5 * delta_h)
        ).mean()
        return td_abs, huber, q_bar.mean()

    @torch.no_grad()
    def refresh_kfac_factors(self) -> None:
        """Sync-free GPU amortized Cholesky factorization of True-GGN (+ optional Bellman-Residual) factors."""
        args = self.args
        bc2 = 1.0 - (1.0 - args.kfac_beta2) ** self.kfac_step_t.clamp_min(1.0)
        inv_bc2 = 1.0 / bc2

        q_std, sig2, sigma_obs = self._current_scales()
        s_n_sig = math.sqrt(args.kfac_n_eff) / sigma_obs
        n_sig2 = args.kfac_n_eff / sig2
        s_lam = math.sqrt(args.kfac_lam)

        cond_max = torch.ones((), device=self.device, dtype=torch.float32)
        for l in range(3):
            A_l = self.A_ema[l] * inv_bc2
            G_l = self.G_ema[l] * inv_bc2
            nout, nin = self._block_shapes[l]
            tr_g = (G_l.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(nout)).clamp_min(1e-8)
            tr_a = (A_l.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(nin)).clamp_min(1e-8)
            pi_l = torch.sqrt(tr_g / tr_a).view(2, 1, 1)

            eye_b, eye_a = self._eye_b[l], self._eye_a[l]
            B_Q = s_n_sig * G_l + (pi_l * s_lam) * eye_b
            A_Q = s_n_sig * A_l + (s_lam / pi_l) * eye_a
            B_Q = 0.5 * (B_Q + B_Q.mT)
            A_Q = 0.5 * (A_Q + A_Q.mT)

            L_B, L_B_i, B_i = _cholesky_inv_async(B_Q, eye_b)
            L_A, L_A_i, A_i = _cholesky_inv_async(A_Q, eye_a)
            self.L_B_inv[l].copy_(L_B_i)
            self.L_A_inv[l].copy_(L_A_i)
            self.B_inv[l].copy_(B_i)
            self.A_inv[l].copy_(A_i)

            for L_m in (L_B, L_A):
                d = L_m.diagonal(dim1=-2, dim2=-1).abs()
                cond_max = torch.maximum(cond_max, (d.max() / d.min().clamp_min(1e-12)).square())

            if self.use_gamma_epi:
                G_B = self.G_B_ema[l] * inv_bc2
                A_B = self.A_B_ema[l] * inv_bc2
                s_m = torch.sqrt(
                    (G_B.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(nout)).clamp_min(1e-12)
                ).view(2, 1, 1)
                B_P = s_n_sig * (G_B / s_m) + s_lam * eye_b
                A_P = s_n_sig * (A_B / s_m) + s_lam * eye_a
                B_P = 0.5 * (B_P + B_P.mT)
                A_P = 0.5 * (A_P + A_P.mT)
                _, L_Bp_i, Bp_i = _cholesky_inv_async(B_P, eye_b)
                _, L_Ap_i, Ap_i = _cholesky_inv_async(A_P, eye_a)
                self.L_post_B_inv[l].copy_(L_Bp_i)
                self.L_post_A_inv[l].copy_(L_Ap_i)
                self.B_post_inv[l].copy_(Bp_i)
                self.A_post_inv[l].copy_(Ap_i)

        # Readout q3: exact full-rank Bayesian linear regression
        A_3 = self.A_ema[3] * inv_bc2
        eye3 = self._eye_a[3]
        A_Q3 = n_sig2 * A_3 + (args.kfac_lam / q_std.square()) * eye3
        A_Q3 = 0.5 * (A_Q3 + A_Q3.mT)
        L_A3, L_A3_i, A3_i = _cholesky_inv_async(A_Q3, eye3)
        self.L_A_inv[3].copy_(L_A3_i)
        self.A_inv[3].copy_(A3_i)
        d3 = L_A3.diagonal(dim1=-2, dim2=-1).abs()
        cond_max = torch.maximum(cond_max, (d3.max() / d3.min().clamp_min(1e-12)).square())

        if self.use_gamma_epi:
            A_B3 = self.A_B_ema[3] * inv_bc2
            A_P3 = n_sig2 * A_B3 + (args.kfac_lam / q_std.square()) * eye3
            A_P3 = 0.5 * (A_P3 + A_P3.mT)
            _, L_Ap3_i, Ap3_i = _cholesky_inv_async(A_P3, eye3)
            self.L_post_A_inv[3].copy_(L_Ap3_i)
            self.A_post_inv[3].copy_(Ap3_i)

        self.kfac_cond_max.copy_(cond_max)

    @torch.no_grad()
    def _warm_init_kfac_from_replay(self) -> None:
        """Seed True-GGN factors on 1 replay batch before step 1 so block 0 uses real curvature."""
        if self._kfac_initialized or self.replay.size < self.args.batch_size:
            return
        B = self.args.batch_size
        _, batch = self.replay.sample_graph_safe(B)
        s_raw, a, s_next_raw, r, nd, next_a, has_na = self.replay.split(batch)
        n1, n2 = self._draw_noises(B)
        qt, _, _, x, x_next, a_c, fzs, fzsa, a_np, fzs_n, fzsa_n, nd_1d, _, _ = self._precompute_kfac_fn(
            s_raw, a, s_next_raw, r, nd, next_a, has_na, n1, n2, self.min_target, self.max_target
        )
        q, a_list, j_list, _ = critic_forward_jacobian(self.critic, x, a_c, fzsa, fzs)
        q_std = q.mean(dim=1).std(unbiased=False)
        self.q_std_ema.copy_(q_std)
        q_std_c = q_std.clamp_min(1.0)
        sig2 = (q - qt.unsqueeze(1)).square().clamp_max((0.5 * q_std_c).square()).mean()
        self.sigma_obs_sq_ema.copy_(sig2)
        inv_b = 1.0 / float(B)
        b2 = self.args.kfac_beta2
        for l in range(4):
            self.A_ema[l].copy_(b2 * inv_b * torch.bmm(a_list[l].mT, a_list[l]))
            if l < 3:
                self.G_ema[l].copy_(b2 * inv_b * torch.bmm(j_list[l].mT, j_list[l]))
        if self.use_gamma_epi:
            _, ap_list, jp_list, _ = critic_forward_jacobian(self.critic, x_next, a_np, fzsa_n, fzs_n)
            g_b = (self.args.gamma_epi * nd_1d).view(1, B, 1)
            for l in range(3):
                al, apl, jl, jpl = a_list[l], ap_list[l], j_list[l], jp_list[l]
                a2, ap2 = al.square().sum(-1, keepdim=True), apl.square().sum(-1, keepdim=True)
                aap = (al * apl).sum(-1, keepdim=True)
                j2, jp2 = jl.square().sum(-1, keepdim=True), jpl.square().sum(-1, keepdim=True)
                jjp = (jl * jpl).sum(-1, keepdim=True)
                self.G_B_ema[l].copy_((b2 * inv_b / al.shape[-1]) * (
                    torch.bmm((jl * a2).mT, jl) + torch.bmm((jpl * (g_b * g_b * ap2)).mT, jpl)
                    - torch.bmm((jl * (g_b * aap)).mT, jpl) - torch.bmm((jpl * (g_b * aap)).mT, jl)
                ))
                self.A_B_ema[l].copy_((b2 * inv_b / jl.shape[-1]) * (
                    torch.bmm((al * j2).mT, al) + torch.bmm((apl * (g_b * g_b * jp2)).mT, apl)
                    - torch.bmm((al * (g_b * jjp)).mT, apl) - torch.bmm((apl * (g_b * jjp)).mT, al)
                ))
            phi_B = a_list[3] - g_b * ap_list[3]
            self.A_B_ema[3].copy_(b2 * inv_b * torch.bmm(phi_B.mT, phi_B))
        self.kfac_step_t.fill_(1.0)
        self.refresh_kfac_factors()
        self._kfac_initialized = True

    # ---- Actor Step (always maintains tau_a; optional LCB-gated nonlocal pull) --

    def _nl_kfac_combine_fn(
        self,
        x: torch.Tensor,
        a_rep: torch.Tensor,
        f_zsa: torch.Tensor,
        f_zs: torch.Tensor,
        a_0: torch.Tensor,
        q_bar_0: torch.Tensor,
        da_q: torch.Tensor,
        tau_a_prev: torch.Tensor,
    ):
        args = self.args
        q_rep, sig_rep = self.predict_q_and_sigma(x, a_rep, f_zsa, f_zs)
        q_lcb = torch.minimum(q_rep.min(dim=1).values, q_rep.mean(dim=1) - args.lcb_beta * sig_rep)
        da_nl, new_tau, loss_nl, jump_frac, w_mean, grad_ratio = compute_nonlocal_pull_terms(
            q_lcb, q_bar_0, a_0, a_rep, da_q, tau_a_prev,
            beta_awr=args.beta_awr, lambda_nl=args.lambda_nl, w_max=args.w_max, tau_a_ema=args.tau_a_ema,
        )
        return da_q + da_nl, new_tau, loss_nl, jump_frac, w_mean, grad_ratio

    def _run_kfac_online_step(
        self,
        ind: torch.Tensor,
        x: torch.Tensor,
        a: torch.Tensor,
        f_zs: torch.Tensor,
        f_zsa: torch.Tensor,
        q_targ: torch.Tensor,
        x_next: torch.Tensor,
        a_next_pi: torch.Tensor,
        f_zs_next: torch.Tensor,
        f_zsa_next: torch.Tensor,
        not_done: torch.Tensor,
        update_actor: bool,
        record_metrics: bool,
    ) -> None:
        with torch.no_grad():
            td_abs, huber, q_mean = self._kfac_critic_step_compiled(
                x, a, f_zs, f_zsa, q_targ, x_next, a_next_pi, f_zs_next, f_zsa_next, not_done
            )
            td_max = td_abs.max(dim=1).values
            priority = td_max.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
            self.replay.priority[ind] = priority
            torch.maximum(self.replay.max_priority, priority.max(), out=self.replay.max_priority)
            if record_metrics:
                self.metrics[1].copy_(huber)
                self.metrics[2].copy_(q_mean)
                self.metrics[3].copy_(td_abs.mean())
                self.metrics[4].copy_((td_max <= self.args.min_priority).float().mean())

        if update_actor:
            args = self.args
            self.actor_optimizer.zero_grad(set_to_none=False)
            a_0 = self._actor_fwd_compiled(x)
            a_leaf = a_0.detach().requires_grad_(True)
            loss_q, q_bar_0 = self._actor_q_only_compiled(a_leaf, x, f_zs)
            (da_q,) = torch.autograd.grad(loss_q, (a_leaf,))
            with torch.no_grad():
                if args.nonlocal_pull:
                    da_total, new_tau, loss_nl, jump_frac, w_mean, grad_ratio = self._nl_kfac_compiled(
                        x, a, f_zsa, f_zs, a_0.detach(), q_bar_0, da_q, self.tau_a
                    )
                    self.tau_a.copy_(new_tau)
                else:
                    grad_a_q = -float(x.shape[0]) * da_q
                    batch_tau = grad_a_q.square().sum(dim=-1).mean().clamp_min(1e-12).sqrt()
                    new_tau = torch.where(
                        self.tau_a <= 0.0,
                        batch_tau,
                        (1.0 - args.tau_a_ema) * self.tau_a + args.tau_a_ema * batch_tau,
                    ).clamp_min(1e-3)
                    self.tau_a.copy_(new_tau)
                    da_total = da_q
            a_0.backward(da_total)
            self._clip_actor_grad_pt()
            self.actor_optimizer.step()
            if record_metrics:
                with torch.no_grad():
                    if args.nonlocal_pull:
                        self.metrics[6].copy_(loss_q.detach() + loss_nl)
                        self.metrics[9].copy_(jump_frac)
                        self.metrics[10].copy_(w_mean)
                        self.metrics[11].copy_(grad_ratio)
                    else:
                        self.metrics[6].copy_(loss_q.detach())

    def _make_kfac_single_step(self, update_actor: bool):
        B = self.args.batch_size

        def step():
            ind, batch = self.replay.sample_graph_safe(B)
            s_raw, a, s_next_raw, r, nd, next_a, has_na = self.replay.split(batch)
            n1, n2 = self._draw_noises(B)
            with torch.no_grad():
                (
                    qt, rmax_frac, oano, x, x_next, a_c, fzs, fzsa, a_np, fzs_n, fzsa_n, nd_1d, qt_max, qt_min
                ) = self._precompute_single(
                    s_raw, a, s_next_raw, r, nd, next_a, has_na, n1, n2, self.min_target, self.max_target
                )
                torch.maximum(self.running_max, qt_max, out=self.running_max)
                torch.minimum(self.running_min, qt_min, out=self.running_min)
                self.metrics[8].copy_(rmax_frac)
            if self.use_triton_encoder:
                with torch.no_grad():
                    self._run_enc_step_triton(oano, 1, log_loss=True)
                    self.encoder_opt.advance_step(1)
            else:
                self.encoder_optimizer.zero_grad(set_to_none=False)
                enc_loss = self._encoder_loss_compiled(x, a_c, x_next)
                enc_loss.backward()
                self.encoder_optimizer.step()
                self.metrics[0].copy_(enc_loss.detach())
            self._run_kfac_online_step(
                ind, x, a_c, fzs, fzsa, qt, x_next, a_np, fzs_n, fzsa_n, nd_1d, update_actor, True
            )

        return step

    def _make_kfac_block_step(self, block_size: int):
        args, device = self.args, self.device
        B = args.batch_size
        pf = args.policy_freq
        total_b = block_size * B

        def step():
            ind_all, batch_all = self.replay.sample_graph_safe(total_b)
            s_raw, a_all, s_next_raw, r_all, nd_all, next_a_all, has_na_all = self.replay.split(batch_all)
            n1_all, n2_all = self._draw_noises(total_b)
            with torch.no_grad():
                (
                    qt_all, rmax_frac, oano_all, x_all, x_next_all, a_c_all, fzs_all, fzsa_all,
                    a_np_all, fzs_n_all, fzsa_n_all, nd_1d_all, qt_max, qt_min,
                ) = self._precompute_block(
                    s_raw, a_all, s_next_raw, r_all, nd_all, next_a_all, has_na_all,
                    n1_all, n2_all, self.min_target, self.max_target,
                )
                torch.maximum(self.running_max, qt_max, out=self.running_max)
                torch.minimum(self.running_min, qt_min, out=self.running_min)
                self.metrics[8].copy_(rmax_frac)

            cur = torch.cuda.current_stream(device)
            self._enc_fork_evt.record(cur)
            self._enc_stream.wait_event(self._enc_fork_evt)
            with torch.cuda.stream(self._enc_stream):
                if self.use_triton_encoder:
                    with torch.no_grad():
                        for i in range(block_size):
                            sl = slice(i * B, (i + 1) * B)
                            self._run_enc_step_triton(oano_all[sl], i + 1, log_loss=(i == block_size - 1))
                        self.encoder_opt.advance_step(block_size)
                else:
                    enc_loss_last = None
                    for i in range(block_size):
                        sl = slice(i * B, (i + 1) * B)
                        self.encoder_optimizer.zero_grad(set_to_none=False)
                        enc_loss_last = self._encoder_loss_compiled(x_all[sl], a_c_all[sl], x_next_all[sl])
                        enc_loss_last.backward()
                        self.encoder_optimizer.step()
                    self.metrics[0].copy_(enc_loss_last.detach())
            self._enc_join_evt.record(self._enc_stream)

            for i in range(block_size):
                sl = slice(i * B, (i + 1) * B)
                self._run_kfac_online_step(
                    ind_all[sl], x_all[sl], a_c_all[sl], fzs_all[sl], fzsa_all[sl], qt_all[sl],
                    x_next_all[sl], a_np_all[sl], fzs_n_all[sl], fzsa_n_all[sl], nd_1d_all[sl],
                    ((i + 1) % pf == 0), (i == block_size - 1),
                )
            cur.wait_event(self._enc_join_evt)

        return step

    def run_updates(self, num_updates: int) -> None:
        if self.args.critic_opt == "adam":
            super().run_updates(num_updates)
            return
        self._warm_init_kfac_from_replay()
        remaining = int(num_updates)
        rate = self.args.target_update_rate
        pf = self.args.policy_freq
        bs = self.graph_block_size
        inv_freq = max(1, int(self.args.critic_inv_freq))
        while remaining > 0:
            until_hard = rate - (self.training_steps % rate)
            until_inv = inv_freq - (self.training_steps % inv_freq)
            can_block = (
                bs > 1
                and remaining >= bs
                and until_hard >= bs
                and until_inv >= bs
                and (self.training_steps % pf == 0)
            )
            if can_block:
                self._replay_graph(self._graphs[2]) if self._graphs is not None else self._step_block()
                self.training_steps += bs
                remaining -= bs
            else:
                self.training_steps += 1
                do_actor = (self.training_steps % pf == 0)
                if self._graphs is not None:
                    self._replay_graph(self._graphs[int(do_actor)])
                else:
                    (self._step_both if do_actor else self._step_critic)()
                remaining -= 1
            if self.training_steps % inv_freq == 0:
                self.refresh_kfac_factors()
            if self.training_steps % rate == 0:
                self.hard_update()

    # ---- Single-Pass Posterior Uncertainty sigma_Q(s, a) & OOD Telemetry --

    @torch.no_grad()
    def predict_q_and_sigma(
        self, x: torch.Tensor, a: torch.Tensor, f_zsa: torch.Tensor, f_zs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Closed-form single-pass Q [B, 2] and epistemic std sigma_Q(s, a) [B] of Q_bar."""
        q, a_list, j_list, _ = critic_forward_jacobian(self.critic, x, a, f_zsa, f_zs)
        var = torch.zeros((2, x.shape[0]), device=x.device, dtype=torch.float32)
        for l in range(3):
            al, jl = a_list[l], j_list[l]
            qa = (torch.bmm(al, self.A_post_inv[l]) * al).sum(dim=-1)
            qj = (torch.bmm(jl, self.B_post_inv[l]) * jl).sum(dim=-1)
            var = var + (qa * qj).clamp_min(0.0)
        a3 = a_list[3]
        var = var + (torch.bmm(a3, self.A_post_inv[3]) * a3).sum(dim=-1).clamp_min(0.0)
        sigma_q = 0.5 * (var[0] + var[1]).clamp_min(1e-12).sqrt()
        return q, sigma_q

    @torch.no_grad()
    def compute_uncertainty_diagnostics(self, num_states: int = 512) -> dict[str, torch.Tensor]:
        n = min(num_states, max(1, self.replay.size))
        idx = torch.randint(0, max(1, self.replay.size), (n,), device=self.device)
        s_raw, a_id, _, _, _, _, _ = self.replay.split(self.replay.storage.index_select(0, idx))
        x_id = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)

        def _sig(x_in: torch.Tensor, a_in: torch.Tensor) -> torch.Tensor:
            zs = self.fixed_encoder.zs(x_in)
            zsa = self.fixed_encoder.zsa(zs, a_in)
            return self.predict_q_and_sigma(x_in, a_in, zsa, zs)[1].mean()

        a_rand = torch.empty_like(a_id).uniform_(-1.0, 1.0)
        x_xood = x_id + 3.0 * torch.randn_like(x_id)
        sig_id = _sig(x_id, a_id).clamp_min(1e-12)
        _, _, sigma_obs = self._current_scales()
        return {
            "critic/ood_id_ratio": _sig(x_id, a_rand) / sig_id,
            "critic/opp_id_ratio": _sig(x_id, -a_id) / sig_id,
            "critic/xood_id_ratio": _sig(x_xood, a_rand) / sig_id,
            "critic/sigma_obs": sigma_obs,
            "critic/kfac_cond_max": self.kfac_cond_max,
            "critic/tr_scale": self.tr_scale_last,
        }

    # ---- Episode-Reset Implicit-Function Thompson Rollouts ----------------

    @torch.no_grad()
    def sample_critic_eps(self, generator: torch.Generator | None = None) -> tuple[torch.Tensor, ...]:
        """Sample eps_Q ~ q(W_Q) via L_{B,Q}^{-T} Z L_{A,Q}^{-1} (zero on q3.bias)."""
        eps = []
        for l in range(3):
            nout, nin = self._block_shapes[l]
            z = torch.randn((2, nout, nin), device=self.device, dtype=torch.float32, generator=generator)
            eps.append(torch.bmm(torch.bmm(self.L_post_B_inv[l].mT, z), self.L_post_A_inv[l]))
        nin3 = self._block_shapes[3][1]
        z3 = torch.randn((2, 1, nin3), device=self.device, dtype=torch.float32, generator=generator)
        eps.append(torch.bmm(z3, self.L_post_A_inv[3]))
        return tuple(eps)

    def _actor_v_hat(self) -> torch.Tensor:
        st = self.actor_optimizer.state.get(self.mu)
        if st and "exp_avg_sq" in st:
            beta2 = self.actor_optimizer.param_groups[0]["betas"][1]
            step = st["step"].clamp_min(1.0)
            return st["exp_avg_sq"] / (1.0 - beta2 ** step)
        return torch.zeros_like(self.mu)

    def sample_implicit_thompson_delta(
        self,
        *,
        x_batch: torch.Tensor | None = None,
        eps_q: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute scale-invariant IFT Thompson actor delta_W for one resetting env."""
        args = self.args
        with torch.no_grad():
            if x_batch is None:
                n = min(args.epi_batch_size, max(1, self.replay.size))
                idx = torch.randint(0, max(1, self.replay.size), (n,), device=self.device)
                s_raw = self.replay.storage.index_select(0, idx)[:, : self.raw_obs_dim]
                x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
            else:
                x = x_batch
            f_zs = self.fixed_encoder.zs(x)
            eps = self.sample_critic_eps() if eps_q is None else eps_q

        B = x.shape[0]
        eta = args.epi_jvp_eta
        a_mu = self.layout.forward_single(x, self.mu, "proj_box")
        a_leaf = a_mu.detach().requires_grad_(True)
        zsa = self.fixed_encoder.zsa(f_zs, a_leaf)
        q_pos = critic_forward_perturbed(self.critic, x, a_leaf, zsa, f_zs, eps, +eta).mean(dim=1)
        q_neg = critic_forward_perturbed(self.critic, x, a_leaf, zsa, f_zs, eps, -eta).mean(dim=1)
        u_fd = (q_pos - q_neg) / (2.0 * eta)

        (grad_a_u,) = torch.autograd.grad(u_fd.sum(), (a_leaf,))
        (g_epi,) = torch.autograd.grad(a_mu, (self.mu,), grad_outputs=-grad_a_u / float(B))

        with torch.no_grad():
            v_sqrt = self._actor_v_hat().clamp_min(0.0).sqrt()
            tau_a = self.tau_a.clamp_min(1e-3)
            # Exact Q -> c*Q cancellation: both g_epi and (v_sqrt + 1e-4 * tau_a) scale linearly in [Q]
            delta_w = -args.epi_step_scale * g_epi / (v_sqrt + 1e-4 * tau_a)

            a_mu_d = a_mu.detach()
            a_ep = self.layout.forward_single(x, self.mu.detach() + delta_w, "proj_box")
            da_raw = a_ep - a_mu_d
            da_rms_raw = float(da_raw.square().mean().sqrt().item())
            cap_hit = da_rms_raw > args.epi_da_cap
            if cap_hit:
                delta_w = delta_w * (args.epi_da_cap / max(da_rms_raw, 1e-12))
                a_ep = self.layout.forward_single(x, self.mu.detach() + delta_w, "proj_box")
                da_final = a_ep - a_mu_d
            else:
                da_final = da_raw
            # Project grad_a_u onto the feasible box tangent cone at a_mu in [-1, 1]
            blocked = ((a_mu_d >= 1.0 - 1e-5) & (grad_a_u > 0.0)) | ((a_mu_d <= -1.0 + 1e-5) & (grad_a_u < 0.0))
            g_feas = torch.where(blocked, torch.zeros_like(grad_a_u), grad_a_u)
            cos = float(F.cosine_similarity(da_final.reshape(-1), g_feas.reshape(-1), dim=0).item())

        self.epi_da_rms_sum += da_rms_raw
        self.epi_cap_hit_sum += float(cap_hit)
        self.epi_cos_sum += cos
        self.epi_reset_count += 1
        return delta_w, {"da_rms_raw": da_rms_raw, "cap_hit": float(cap_hit), "thompson_cos": cos}

    def pop_epistemic_metrics(self) -> dict[str, float]:
        if self.epi_reset_count == 0:
            return {}
        n = float(self.epi_reset_count)
        out = {
            "epistemic/da_rms_raw": self.epi_da_rms_sum / n,
            "epistemic/da_cap_hit_frac": self.epi_cap_hit_sum / n,
            "epistemic/thompson_cos": self.epi_cos_sum / n,
        }
        self.epi_da_rms_sum = 0.0
        self.epi_cap_hit_sum = 0.0
        self.epi_cos_sum = 0.0
        self.epi_reset_count = 0
        return out


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for critic_kfac_bng_v1")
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

    stopping = {"signal": None}
    old_handlers = {}

    def _handle_stop(signum, _frame):
        stopping["signal"] = signum

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_stop)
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
        resources.callback(envs.close)
        rollout_step = make_rollout_step(envs)

        if args.eval_freq > 0:
            eval_envs = make_mujoco_vector_env(
                args.env_id, args.eval_eps, backend=args.env_backend,
                num_threads=min(args.env_threads, max(1, args.eval_eps)), capture_video=False, run_name="",
            )
            resources.callback(eval_envs.close)
        else:
            eval_envs = None

        raw_obs_shape = tuple(envs.single_observation_space.shape)
        raw_obs_dim = int(np.prod(raw_obs_shape))
        act_dim = int(np.prod(envs.single_action_space.shape))
        act_low = np.asarray(envs.single_action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(envs.single_action_space.high, dtype=np.float32).reshape(-1)
        act_mid, act_half = 0.5 * (act_low + act_high), 0.5 * (act_high - act_low)

        obs_norm = TrackingPooledObsNorm(args.num_envs, raw_obs_shape, clip=None)
        agent = CriticKFACBNGAgent(raw_obs_dim, act_dim, args, device)
        host_policy: SiTUGLUHostPolicy = agent.make_host_policy(args.num_envs)
        host_policy.refresh()
        delta_w_env = np.zeros((args.num_envs, agent.layout.total_params), dtype=np.float32)
        epistemic_seeded = False

        def _sync_host_weights() -> None:
            host_policy.refresh()
            if args.explore_mode == "implicit_ts":
                host_policy.w_env[...] = host_policy.mu_np[None, :] + delta_w_env
                host_policy.w_env[0] = host_policy.mu_np

        def _resample_env_delta(env_idx: int) -> None:
            if env_idx <= 0:
                delta_w_env[0] = 0.0
                host_policy.w_env[0] = host_policy.mu_np
                return
            dw, _ = agent.sample_implicit_thompson_delta()
            delta_w_env[env_idx] = dw.cpu().numpy()
            host_policy.w_env[env_idx] = host_policy.mu_np + delta_w_env[env_idx]

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, raw_obs_shape, device,
            store_transition_observations=True, non_blocking=True,
            fields={"observations": raw_obs_shape, "actions": (act_dim,)},
        )
        resources.callback(transfer.close)

        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(_obs_batch: np.ndarray) -> np.ndarray:
            raw_u = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
            return np.ascontiguousarray(act_mid + act_half * raw_u, dtype=np.float32)

        if args.stagger_phases:
            horizon = episode_horizon(args.env_id)
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, act_fn=warmup_action,
                horizon=horizon, phase_offsets=phases, seed=args.seed, rew_norm=None,
            )
            next_obs_norm, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_norm, global_step = obs_norm.normalize(raw_obs), 0

        raw_obs_curr = obs_norm.raw.copy()
        agent.sync_obs_stats(obs_norm)

        rollout_transitions = args.num_envs * args.num_steps
        num_iterations = max(0, (args.total_timesteps - global_step) // rollout_transitions)
        next_eval_step = args.eval_freq if args.eval_freq > 0 else 0
        next_ckpt_step = args.checkpoint_interval if args.checkpoint_interval > 0 else 0
        last_saved_step = -1
        train_start_time = time.perf_counter()
        train_start_step = global_step

        update_times_s: list[float] = []
        last_logged: dict[str, float] = {}

        for iteration in range(1, num_iterations + 1):
            if stopping["signal"] is not None:
                break

            allow_policy = agent.replay.size >= args.learning_starts
            if allow_policy and args.explore_mode == "implicit_ts" and not epistemic_seeded:
                for k in range(1, args.num_envs):
                    _resample_env_delta(k)
                epistemic_seeded = True

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    if allow_policy:
                        obs_in = lift_obs_np(next_obs_norm, raw_obs_curr, args.obs_lift)
                        if args.explore_mode == "implicit_ts":
                            policy_action = host_policy.forward_per_env(obs_in)
                        else:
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
                        boundaries = np.flatnonzero(np.logical_or(terms, truncs))
                        final_infos = infos.get("final_info", ())
                        for idx in boundaries:
                            idx_i = int(idx)
                            if allow_policy and args.explore_mode == "implicit_ts" and idx_i > 0:
                                _resample_env_delta(idx_i)
                            if idx_i < len(final_infos) and final_infos[idx_i] and "episode" in final_infos[idx_i]:
                                if suppress[idx_i]:
                                    suppress[idx_i] = False
                                else:
                                    ep_r = float(final_infos[idx_i]["episode"]["r"][0])
                                    ep_l = int(final_infos[idx_i]["episode"]["l"][0])
                                    writer.add_scalar("charts/episodic_return", ep_r, global_step)
                                    writer.add_scalar("charts/episodic_length", ep_l, global_step)
                                    if idx_i == 0:
                                        writer.add_scalar("charts/env0_return", ep_r, global_step)

            t_upd0 = time.perf_counter()
            with timer.span("update"):
                batch = transfer.upload()
                s_flat = batch.fields["observations"].reshape(-1, raw_obs_dim)
                actions_te = batch.fields["actions"]
                a_flat = actions_te.reshape(-1, act_dim)
                s_next_flat = batch.transition_observations.reshape(-1, raw_obs_dim)
                r_flat = batch.rewards.reshape(-1)
                term_flat = batch.terminations.reshape(-1)
                next_a_te, has_next_te = compute_rollout_next_actions(
                    actions_te, batch.terminations, batch.truncations
                )

                agent.sync_obs_stats(obs_norm)
                prefit_ev = agent.compute_prefit_ev(s_flat, a_flat, s_next_flat, r_flat, term_flat)
                agent.replay.add_batch(
                    s_flat, a_flat, s_next_flat, r_flat, term_flat,
                    next_a_te.reshape(-1, act_dim), has_next_te.reshape(-1),
                )

                did_update = agent.replay.size >= args.learning_starts
                if did_update:
                    agent.run_updates(args.critic_updates_per_rollout)
                    _sync_host_weights()
            if did_update:
                torch.cuda.synchronize()
                update_times_s.append(time.perf_counter() - t_upd0)

            should_log = did_update and (iteration % args.log_interval_rollouts == 0 or iteration == num_iterations)
            should_diag = did_update and (iteration % args.diag_interval_rollouts == 0 or iteration == num_iterations)

            if should_log or should_diag:
                metric_tensors = {
                    "critic/encoder_loss": agent.metrics[0],
                    "critic/loss": agent.metrics[1],
                    "critic/q_mean": agent.metrics[2],
                    "critic/absolute_td": agent.metrics[3],
                    "critic/priority_floor_fraction": agent.metrics[4],
                    "actor/loss": agent.metrics[6],
                    "critic/prefit_ev": prefit_ev,
                }
                if args.traj_max_backup:
                    metric_tensors["leap/replay_max_frac"] = agent.metrics[8]
                if args.nonlocal_pull:
                    metric_tensors["leap/nl_jump_frac"] = agent.metrics[9]
                    metric_tensors["leap/nl_w_mean"] = agent.metrics[10]
                    metric_tensors["leap/nl_grad_ratio"] = agent.metrics[11]
                    metric_tensors["leap/tau_a"] = agent.tau_a
                if args.critic_opt == "kfac_bng":
                    metric_tensors["critic/sigma_obs"] = agent._current_scales()[2]
                    metric_tensors["critic/kfac_cond_max"] = agent.kfac_cond_max
                    metric_tensors["critic/tr_scale"] = agent.tr_scale_last
                if should_diag:
                    metric_tensors.update(agent.compute_diagnostics())
                    if args.critic_opt == "kfac_bng":
                        metric_tensors.update(agent.compute_uncertainty_diagnostics())

                gathered = gather_metrics(metric_tensors)
                epi_m = agent.pop_epistemic_metrics()
                gathered.update(epi_m)
                for k, v in gathered.items():
                    if k != "critic/prefit_ev" and not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)
                last_logged.update(gathered)

                elapsed = max(time.perf_counter() - train_start_time, 1e-6)
                sps = (global_step - train_start_step) / elapsed
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("training/replay_size", agent.replay.size, global_step)
                writer.add_scalar("training/updates", agent.training_steps, global_step)
                stats = timer.summary()
                for phase_name in ("env", "rollout", "update", "eval"):
                    if phase_name in stats:
                        writer.add_scalar(f"timing/{phase_name}_s", stats[phase_name]["total_s"], global_step)
                timer.reset()

            if args.eval_freq > 0 and global_step >= next_eval_step:
                with timer.span("eval", use_cuda=False):
                    eval_metrics = evaluate_with_q_telemetry(
                        agent, host_policy, obs_norm, eval_envs, args.obs_lift,
                        act_mid, act_half, eval_seed=args.seed + 1000, gamma=args.gamma,
                    )
                for k, v in eval_metrics.items():
                    writer.add_scalar(k, v, global_step)
                eval_ret = eval_metrics["eval/episodic_return"]
                eval_len = eval_metrics["eval/episodic_length"]
                summary["eval_returns"].append((global_step, eval_ret, eval_len))
                elapsed = max(time.perf_counter() - train_start_time, 1e-6)
                sps = (global_step - train_start_step) / elapsed
                print(
                    f"[kfac={args.critic_opt}|{args.explore_mode}|{args.critic_arch}|b1={int(args.traj_max_backup)}] "
                    f"step={global_step} eval_ret={eval_ret:.1f} overest={eval_metrics['eval/q_overest_ratio']:.3f} "
                    f"SPS={int(sps)} q={last_logged.get('critic/q_mean', 0.0):.1f} "
                    f"sig={last_logged.get('critic/sigma_obs', 0.0):.2f} tr={last_logged.get('critic/tr_scale', 1.0):.2f}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

            ckpt_due = args.checkpoint_interval > 0 and global_step >= next_ckpt_step
            if args.save_model and (ckpt_due or stopping["signal"] is not None):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, iteration), tag)
                summary["checkpoints"].append(str(path))
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        if args.save_model and global_step != last_saved_step:
            tag = "signal" if stopping["signal"] is not None else "final"
            path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, num_iterations), tag)
            summary["checkpoints"].append(str(path))

        summary["global_step"] = global_step
        summary["training_steps"] = agent.training_steps
        summary["replay_size"] = agent.replay.size
        summary["last_logged"] = last_logged
        summary["update_ms_per_rollout"] = (
            1000.0 * float(np.median(update_times_s)) if update_times_s else 0.0
        )
        summary["projected_sps"] = (
            rollout_transitions / (float(np.median(update_times_s)) + 0.008) if update_times_s else 0.0
        )
        summary["agent"] = agent

    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
