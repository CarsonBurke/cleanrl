# Streaming Bayes-Optimal Policy Optimization (SBOPO) v3 — De Novo Implementation.
#
# Apples-to-apples evolution from sbopo_v2 (where ctrl_n16_k4 hit 8,252 @ 8M, 6,560 Avg all,
# 42k SPS in 3 min, and our stationary dynamics+reward Epinet + dueling Q_k hit rew_ale=0.010,
# dyn_mse=0.0115, q_mse=0.0008).
#
# v2 forensic lessons fixed in v3:
# 1. Eliminated unit-renormalization of delta_VoI (which amplified dead epistemic noise back
#    to O(1) at 4M steps). In v3, VoI is kept in exact return units and normalized by the
#    REWARD advantage scale EMA(|delta_R|), so exploration decays naturally to 0 as uncertainty
#    resolves and tau -> 0.
# 2. Fixed premature precision lock-in (v2 jumped k_eff -> 6.0 at 147k). v3 uses the exact
#    Bayesian Kalman-gain learnable fraction rho_learn = sig_epi^2 / (sig_epi^2 + sig_ale^2 + eps_0)
#    in log-precision space:
#      log k(s, b, tau) = log k_exploit - tau_frac^p * rho_learn(s) * (log k_exploit - log k_explore)
#    so k starts near k_explore (3.0) early, stays adaptive per-state mid-run, and smoothly
#    collapses to k_exploit (12.0) on mastered states as tau -> 0.
# 3. Eliminated off-policy 16-candidate Q extrapolation (ts_mpo) and replaced it with ON-POLICY
#    Streaming Pathwise BAMDP Value Gradients (svg_bamdp) evaluated at the Beta mode m_theta(s):
#      J_BAMDP(s, m, tau) = Q_bar(s, m) + beta(tau) * tilde_sigma(s, m)
#    where beta(tau) interpolates smoothly from optimistic early (+beta_explore, directed 6-DOF
#    exploration) to pessimistic LCB late (-beta_lcb, preventing Q extrapolation exploits like SAC),
#    combined with our rock-solid on-policy TD(lambda) Intentional trace!
# 4. Added Bayesian Kalman precision weighting w_Bayes = sig_0^2 / (sig_ale^2 + sig_0^2) on actor
#    updates to suppress noisy/slot-machine transitions (zero tax on deterministic MuJoCo).
#
# Clean isolated arms (all at num_envs=16, hidden_dim=128, exact apples-to-apples vs 8,252 ctrl):
# - epistemic_k:     Bayesian Kalman state+budget precision k(s, b, tau) + w_Bayes (1 Epinet, ~35k SPS).
# - epistemic_k_voi: epistemic_k + un-renormalized return-unit Two-Head V_R / V_VoI.
# - svg_bamdp:       epistemic_k + pathwise grad_a [Q_bar(s, m) + beta(tau) * sigma_epi(s, m)]
#                    (optimistic early -> LCB-pessimistic late) blended with TD(lambda) trace.
# - svg_lcb:         fixed k=4.0 + constant LCB pathwise gradient (clean isolation of SVG vs BAMDP).
import math
import os
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

SAMPLE_EPS = 1e-6
NORM_FLOOR = 1e-12
INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """CUDA is required"""
    track: bool = False
    """if toggled, track with W&B"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str | None = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos"""
    save_model: bool = False
    """whether to save final model"""

    # Environment & finite lifetime budget
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8_000_000
    """total environment transitions (finite BAMDP lifetime budget X)"""
    num_envs: int = 16
    """parallel staggered environments"""
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync otherwise"""
    env_threads: int = 4
    """maximum physics threads per run"""
    staggered_starts: bool = True
    """stagger episode ages across parallel environments"""

    # Core streaming TD(lambda) & Intentional step-size control (matched to v2 8,252 control)
    gamma: float = 0.99
    """discount factor for V_R and Q_k"""
    trace_lambda: float = 0.8
    """eligibility trace decay lambda"""
    hidden_dim: int = 128
    """hidden width for actor, V_R, and V_VoI MLPs"""
    eta_actor: float = 0.05
    """base Intentional step-size target for actor"""
    eta_critic: float = 0.5
    """base Intentional step-size target for critics (capped <= 0.8 after N-scaling)"""
    eta_scale_power: float = 0.5
    """multiplier N**eta_scale_power on base eta"""
    anneal_eta: bool = False
    """keep False so finite budget tau anneals exploration rather than optimization"""
    rms_beta: float = 0.999
    """EMA beta for Intentional diagonal RMS preconditioner nu"""
    delta_ema_beta: float = 0.9998
    """EMA beta for Intentional 20*RMS clip and actor |delta| normalizer"""
    delta_clip_mult: float = 20.0
    """Intentional TD clipping multiplier in RMS units"""
    ent_coef: float = 0.0
    """optional direct Beta entropy weight"""
    actor_head_init_std: float = 0.01
    """initial orthogonal gain for Beta head"""
    beta_k: float = 4.0
    """fixed Beta concentration multiplier when not using epistemic precision"""

    # BAMDP v3 Mechanisms
    bamdp_mode: str = "svg_bamdp"
    """mode: 'none', 'epistemic_k', 'epistemic_k_voi', 'svg_bamdp', 'svg_lcb'"""
    k_explore: float = 3.0
    """Beta concentration multiplier when state is maximally uncertain & tau=X"""
    k_exploit: float = 12.0
    """Beta concentration multiplier when state is mastered or tau -> 0"""
    kalman_eps0: float = 0.003
    """reference variance scale eps_0 in rho_learn = sig_epi^2 / (sig_epi^2 + sig_ale^2 + eps_0)"""
    budget_power: float = 0.75
    """exponent p in budget schedule tau_frac^p"""
    bayes_weight_sig0: float = 0.5
    """reference aleatoric std sigma_0 for Kalman actor transition weight w_Bayes"""

    # Return-unit Two-Head V_VoI (epistemic_k_voi)
    voi_alpha: float = 0.5
    """budget-scaled multiplier alpha(tau=X) on un-renormalized return-unit delta_VoI"""
    voi_gamma: float = 0.95
    """discount factor for V_VoI backup"""

    # Streaming Pathwise BAMDP Value Gradient (svg_bamdp / svg_lcb)
    svg_weight: float = 0.25
    """relative weight of normalized pathwise Q-gradient vs TD(lambda) trace in actor direction"""
    svg_beta_explore: float = 0.5
    """optimistic epistemic coefficient early (tau=X) in J_BAMDP = Q_bar + beta(tau)*sig_epi"""
    svg_beta_lcb: float = 0.5
    """pessimistic LCB epistemic coefficient late (tau->0) to prevent Q extrapolation exploits"""
    svg_warmup_steps: int = 5000
    """vector steps (~80k env steps) to ramp in pathwise Q-gradient while Q_k converges"""

    # Stationary Dynamics+Reward Epinet & Dueling Q_k Epinet
    epinet_heads: int = 8
    """number of randomized-prior ensemble heads K"""
    epinet_hidden: int = 64
    """hidden width of each Epinet head"""
    dyn_prior_scale: float = 1.0
    """frozen prior scale for stationary (r, delta_s) Epinet"""
    q_prior_scale: float = 0.25
    """frozen prior scale for dueling Q_k(s,a) Epinet (matched to return-unit scale)"""
    epinet_lr: float = 2e-3
    """AdamW lr for dynamics Epinet and dueling Q_k Epinet"""
    epinet_prior_wd: float = 1e-4
    """L2 weight decay anchoring trainable heads back to frozen priors"""
    aleatoric_eps: float = 1e-4
    """floor on stationary reward aleatoric variance"""
    voi_obs_eps: float = 1e-3
    """observation noise floor in KG denominator"""

    # Execution & logging
    compile: bool = True
    """compile sub-graphs with Inductor"""
    cuda_graph: bool = True
    """use zero-staleness Two-Phase Split Single-Stream HIP/CUDA Graph"""
    log_interval: int = 1024
    """streaming vector steps between TensorBoard logs (1024 * 16 = 16384 env steps)"""


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("CUDA is required")
    if args.bamdp_mode not in {"none", "epistemic_k", "epistemic_k_voi", "svg_bamdp", "svg_lcb"}:
        raise ValueError(f"unknown bamdp_mode: {args.bamdp_mode}")
    if args.k_explore <= 0.0 or args.k_exploit < args.k_explore:
        raise ValueError("must satisfy 0 < k_explore <= k_exploit")
    return args


def make_training_env(args: Args, run_name: str):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(
        args.env_id,
        args.num_envs,
        backend=backend,
        num_threads=min(args.env_threads, args.num_envs),
        capture_video=args.capture_video,
        run_name=run_name,
    )


def _ln_forward(u: torch.Tensor, eps: float = 1e-5):
    xc = u - u.mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + eps)
    return xc * rstd, rstd


def _ln_backward(dn: torch.Tensor, n: torch.Tensor, rstd: torch.Tensor):
    return (dn - dn.mean(dim=-1, keepdim=True) - n * (dn * n).mean(dim=-1, keepdim=True)) * rstd


def _silu_and_deriv(x: torch.Tensor):
    sig = torch.sigmoid(x)
    return x * sig, sig * (1.0 + x * (1.0 - sig))


class FlatTraceMLP(nn.Module):
    """2-hidden-layer LayerNorm(no-affine) + SiLU MLP packed into ONE flat parameter vector."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, out_gain: float = 1.0, out_bias: float = 0.0):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.shapes = (
            (hidden_dim, in_dim),
            (hidden_dim,),
            (hidden_dim, hidden_dim),
            (hidden_dim,),
            (out_dim, hidden_dim),
            (out_dim,),
        )
        offsets = []
        off = 0
        for s in self.shapes:
            sz = math.prod(s)
            offsets.append((off, off + sz))
            off += sz
        self.offsets = tuple(offsets)
        self.total_params = off
        self.flat_p = nn.Parameter(torch.zeros(off))
        with torch.no_grad():
            w1, _, w2, _, w3, b3 = self.views()
            nn.init.orthogonal_(w1, gain=math.sqrt(2.0))
            nn.init.orthogonal_(w2, gain=math.sqrt(2.0))
            if out_gain > 0.0:
                nn.init.orthogonal_(w3, gain=out_gain)
            b3.fill_(float(out_bias))

    def views(self):
        fp = self.flat_p
        return tuple(fp[a:b].view(s) for (a, b), s in zip(self.offsets, self.shapes))

    def forward_only(self, x: torch.Tensor) -> torch.Tensor:
        w1, b1, w2, b2, w3, b3 = self.views()
        n1, _ = _ln_forward(F.linear(x, w1, b1))
        n2, _ = _ln_forward(F.linear(F.silu(n1), w2, b2))
        h2 = F.silu(n2)
        if self.out_dim == 1:
            return (h2 * w3).sum(dim=-1, keepdim=True) + b3
        return F.linear(h2, w3, b3)

    def forward_cache(self, x: torch.Tensor):
        w1, b1, w2, b2, w3, b3 = self.views()
        n1, rstd1 = _ln_forward(F.linear(x, w1, b1))
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(F.linear(h1, w2, b2))
        h2, dact2 = _silu_and_deriv(n2)
        if self.out_dim == 1:
            y = (h2 * w3).sum(dim=-1, keepdim=True) + b3
        else:
            y = F.linear(h2, w3, b3)
        return y, (x, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2)

    def forward_pair_cache(self, cur_x: torch.Tensor, boot_x: torch.Tensor):
        B = cur_x.shape[0]
        w1, b1, w2, b2, w3, b3 = self.views()
        both = torch.cat((cur_x, boot_x), dim=0)
        n1, rstd1 = _ln_forward(F.linear(both, w1, b1))
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(F.linear(h1, w2, b2))
        h2, dact2 = _silu_and_deriv(n2)
        if self.out_dim == 1:
            y = (h2 * w3).sum(dim=-1, keepdim=True) + b3
        else:
            y = F.linear(h2, w3, b3)
        cache = (
            cur_x,
            n1[:B], rstd1[:B], h1[:B], dact1[:B],
            n2[:B], rstd2[:B], h2[:B], dact2[:B],
        )
        return y[:B], y[B:], cache

    def per_sample_flat_grad(self, dy: torch.Tensor, cache) -> torch.Tensor:
        w1, _, w2, _, w3, _ = self.views()
        x, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        B = x.shape[0]
        dw3 = (dy.unsqueeze(-1) * h2.unsqueeze(-2)).reshape(B, -1)
        dh2 = dy @ w3
        du2 = _ln_backward(dh2 * dact2, n2, rstd2)
        dw2 = (du2.unsqueeze(-1) * h1.unsqueeze(-2)).reshape(B, -1)
        dh1 = du2 @ w2
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)
        dw1 = (du1.unsqueeze(-1) * x.unsqueeze(-2)).reshape(B, -1)
        return torch.cat((dw1, du1, dw2, du2, dw3, dy), dim=1)

    def batch_flat_grad(self, dy: torch.Tensor, cache) -> torch.Tensor:
        w1, _, w2, _, w3, _ = self.views()
        x, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        dw3 = (dy.transpose(0, 1) @ h2).reshape(-1)
        db3 = dy.sum(dim=0)
        dh2 = dy @ w3
        du2 = _ln_backward(dh2 * dact2, n2, rstd2)
        dw2 = (du2.transpose(0, 1) @ h1).reshape(-1)
        db2 = du2.sum(dim=0)
        dh1 = du2 @ w2
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)
        dw1 = (du1.transpose(0, 1) @ x).reshape(-1)
        db1 = du1.sum(dim=0)
        return torch.cat((dw1, db1, dw2, db2, dw3, db3), dim=0)

    def per_sample_unit_scalar_flat_grad(self, cache) -> torch.Tensor:
        _, _, w2, _, w3, _ = self.views()
        x, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        B = x.shape[0]
        du2 = _ln_backward(w3 * dact2, n2, rstd2)
        dw2 = (du2.unsqueeze(-1) * h1.unsqueeze(-2)).reshape(B, -1)
        dh1 = du2 @ w2
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)
        dw1 = (du1.unsqueeze(-1) * x.unsqueeze(-2)).reshape(B, -1)
        db3 = torch.ones((B, 1), device=x.device, dtype=x.dtype)
        return torch.cat((dw1, du1, dw2, du2, h2, db3), dim=1)


class FlatIntentionalTraceOptimizer(nn.Module):
    """Exact per-env TD(lambda) traces + N-invariant Intentional step-size control."""

    def __init__(
        self,
        total_params: int,
        num_envs: int,
        gamma_lambda: float,
        rms_beta: float = 0.999,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.num_envs = int(num_envs)
        self.inv_sqrt_n = 1.0 / math.sqrt(float(num_envs))
        self.gamma_lambda = float(gamma_lambda)
        self.rms_beta = float(rms_beta)
        self.eps = float(eps)
        self.register_buffer("trace", torch.zeros((num_envs, total_params), dtype=torch.float32))
        self.register_buffer("nu", torch.zeros(total_params, dtype=torch.float32))
        self.register_buffer("sigma_bar", torch.zeros((), dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.float32))

    def step(
        self,
        flat_p: nn.Parameter,
        g_bp: torch.Tensor,
        deltas: torch.Tensor,
        done_mask: torch.Tensor,
        eta: torch.Tensor,
        svg_u: torch.Tensor | None = None,
        svg_weight: torch.Tensor | None = None,
    ):
        self.step_count.add_(1.0)
        bc_nu = 1.0 - self.rms_beta ** self.step_count
        bc_sig = (
            1.0 - self.gamma_lambda ** self.step_count
            if self.gamma_lambda > 0.0
            else torch.ones_like(self.step_count)
        )

        g_sq_mean = g_bp.square().mean(dim=0)
        self.nu.mul_(self.rms_beta).add_(g_sq_mean, alpha=1.0 - self.rms_beta)
        rho = 1.0 / (torch.sqrt(self.nu / bc_nu) + self.eps)

        self.trace.mul_(self.gamma_lambda).add_(g_bp)

        sigma_t = (g_sq_mean * rho).sum()
        z_rho_z = (self.trace.square().mean(dim=0) * rho).sum()
        u_pg = (self.trace * deltas.unsqueeze(1)).mean(dim=0)
        u_pg_norm = torch.sqrt((u_pg.square() * rho).sum() + 1e-12)

        if svg_u is not None and svg_weight is not None:
            # Match SVG direction to PG trace norm in the rho metric so svg_weight is scale-invariant!
            svg_norm = torch.sqrt((svg_u.square() * rho).sum() + 1e-12)
            svg_scaled = svg_u * (u_pg_norm / svg_norm)
            u = (1.0 - svg_weight) * u_pg + svg_weight * svg_scaled
        else:
            u = u_pg
        u_rho_u = (u.square() * rho).sum()

        if self.gamma_lambda > 0.0:
            self.sigma_bar.mul_(self.gamma_lambda).add_(sigma_t, alpha=1.0 - self.gamma_lambda)
            sigma_bar_hat = self.sigma_bar / bc_sig
        else:
            self.sigma_bar.copy_(sigma_t)
            sigma_bar_hat = sigma_t

        delta_rms = torch.sqrt(deltas.square().mean() + 1e-12)
        z_rms = torch.sqrt(z_rho_z + 1e-12)
        u_norm = torch.sqrt(u_rho_u + 1e-12)
        eff_scale = torch.maximum(u_norm / delta_rms.clamp_min(1e-6), z_rms * self.inv_sqrt_n)
        alpha_eff = eta / (torch.sqrt(sigma_bar_hat + 1e-12) * eff_scale + self.eps)

        step_vec = alpha_eff * (rho * u)
        flat_p.add_(step_vec)

        keep = (~done_mask).to(dtype=flat_p.dtype).unsqueeze(1)
        self.trace.mul_(keep)

        coherence = u_norm / (delta_rms * z_rms + 1e-12)
        return alpha_eff, sigma_bar_hat, coherence


class FlatAdamW(nn.Module):
    """Single-tensor static-graph AdamW with optional per-element weight-decay mask."""

    def __init__(
        self,
        total_params: int,
        lr: float,
        weight_decay: float,
        wd_mask: torch.Tensor | None = None,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.lr = float(lr)
        self.wd = float(weight_decay)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.register_buffer("m", torch.zeros(total_params, dtype=torch.float32))
        self.register_buffer("v", torch.zeros(total_params, dtype=torch.float32))
        self.register_buffer("t", torch.zeros((), dtype=torch.float32))
        if wd_mask is not None:
            self.register_buffer("wd_decay", 1.0 - self.lr * self.wd * wd_mask)
        else:
            self.wd_decay = None

    def step(self, flat_p: nn.Parameter, grad: torch.Tensor):
        self.t.add_(1.0)
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        step_size = self.lr / bc1
        inv_sqrt_bc2 = torch.rsqrt(bc2)
        self.m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
        self.v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
        if self.wd > 0.0:
            if self.wd_decay is not None:
                flat_p.mul_(self.wd_decay)
            else:
                flat_p.mul_(1.0 - self.lr * self.wd)
        delta = (self.m / (torch.sqrt(self.v) * inv_sqrt_bc2 + self.eps)) * (-step_size)
        flat_p.add_(delta)


class ContiguousBatchedEpinet(nn.Module):
    """Contiguous (K_train + K_prior)-head MLP ensemble with exact parameter AND input gradients!

    Provides ``input_grad_all(dy_k_b)`` to compute exact ``d(A_k)/d(sa)`` across all K heads
    (both trainable f_k AND frozen prior p_k!) for pathwise BAMDP value gradients.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_epistemic: int,
        extra_trainable: int,
        prior_scale: float,
        extra_out_bias: float = -3.0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.K = num_epistemic
        self.K_train = num_epistemic + extra_trainable
        self.K_all = self.K_train + num_epistemic
        self.prior_scale = float(prior_scale)

        self.shapes_train = (
            (self.K_train, in_dim, hidden_dim),
            (self.K_train, 1, hidden_dim),
            (self.K_train, hidden_dim, hidden_dim),
            (self.K_train, 1, hidden_dim),
            (self.K_train, hidden_dim, out_dim),
            (self.K_train, 1, out_dim),
        )
        offsets = []
        off = 0
        for s in self.shapes_train:
            sz = math.prod(s)
            offsets.append((off, off + sz))
            off += sz
        self.train_offsets = tuple(offsets)
        self.train_total_params = off

        w1 = torch.zeros(self.K_all, in_dim, hidden_dim)
        b1 = torch.zeros(self.K_all, 1, hidden_dim)
        w2 = torch.zeros(self.K_all, hidden_dim, hidden_dim)
        b2 = torch.zeros(self.K_all, 1, hidden_dim)
        w3 = torch.zeros(self.K_all, hidden_dim, out_dim)
        b3 = torch.zeros(self.K_all, 1, out_dim)
        for k in range(self.K_all):
            nn.init.orthogonal_(w1[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w2[k], gain=math.sqrt(2.0))
            if k >= self.K_train:
                nn.init.orthogonal_(w3[k], gain=1.0)
        if extra_trainable > 0:
            b3[self.K : self.K_train].fill_(float(extra_out_bias))

        self.register_buffer("w1_all", w1)
        self.register_buffer("b1_all", b1)
        self.register_buffer("w2_all", w2)
        self.register_buffer("b2_all", b2)
        self.register_buffer("w3_all", w3)
        self.register_buffer("b3_all", b3)
        self.flat_train = nn.Parameter(self._pack_train_from_buffers())

    def _pack_train_from_buffers(self) -> torch.Tensor:
        kt = self.K_train
        return torch.cat((
            self.w1_all[:kt].reshape(-1),
            self.b1_all[:kt].reshape(-1),
            self.w2_all[:kt].reshape(-1),
            self.b2_all[:kt].reshape(-1),
            self.w3_all[:kt].reshape(-1),
            self.b3_all[:kt].reshape(-1),
        ))

    def sync_buffers_from_flat(self):
        kt = self.K_train
        fp = self.flat_train
        (a0, b0), (a1, b1), (a2, b2), (a3, b3), (a4, b4), (a5, b5) = self.train_offsets
        self.w1_all[:kt].copy_(fp[a0:b0].view(self.shapes_train[0]))
        self.b1_all[:kt].copy_(fp[a1:b1].view(self.shapes_train[1]))
        self.w2_all[:kt].copy_(fp[a2:b2].view(self.shapes_train[2]))
        self.b2_all[:kt].copy_(fp[a3:b3].view(self.shapes_train[3]))
        self.w3_all[:kt].copy_(fp[a4:b4].view(self.shapes_train[4]))
        self.b3_all[:kt].copy_(fp[a5:b5].view(self.shapes_train[5]))

    def make_wd_mask(self) -> torch.Tensor:
        mask = torch.ones(self.train_total_params, dtype=torch.float32)
        if self.K_train > self.K:
            for (a, b), s in zip(self.train_offsets, self.shapes_train):
                mask[a:b].view(s)[self.K :].zero_()
        return mask

    def forward_all(self, x_bm: torch.Tensor, need_cache: bool = True, full_cache: bool = False):
        x_all = x_bm.unsqueeze(0).expand(self.K_all, -1, -1)
        n1, rstd1 = _ln_forward(torch.bmm(x_all, self.w1_all) + self.b1_all)
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(torch.bmm(h1, self.w2_all) + self.b2_all)
        h2, dact2 = _silu_and_deriv(n2)
        if self.out_dim == 1:
            y_all = (h2 * self.w3_all.transpose(1, 2)).sum(dim=-1, keepdim=True) + self.b3_all
        else:
            y_all = torch.bmm(h2, self.w3_all) + self.b3_all
        if full_cache:
            cache = (x_all, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2)
        elif need_cache:
            kt = self.K_train
            cache = (
                x_all[:kt],
                n1[:kt], rstd1[:kt], h1[:kt], dact1[:kt],
                n2[:kt], rstd2[:kt], h2[:kt], dact2[:kt],
            )
        else:
            cache = None
        return y_all, cache

    def backward_train_flat(self, dy_kbo: torch.Tensor, cache) -> torch.Tensor:
        kt = self.K_train
        x, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        w2_t = self.w2_all[:kt]
        w3_t = self.w3_all[:kt]
        if self.out_dim == 1:
            dfw3 = (h2 * dy_kbo).sum(dim=1, keepdim=False).unsqueeze(-1).reshape(-1)
            dfb3 = dy_kbo.sum(dim=1, keepdim=True).reshape(-1)
            dh2 = dy_kbo * w3_t.transpose(1, 2)
        else:
            dfw3 = torch.bmm(h2.transpose(1, 2), dy_kbo).reshape(-1)
            dfb3 = dy_kbo.sum(dim=1, keepdim=True).reshape(-1)
            dh2 = torch.bmm(dy_kbo, w3_t.transpose(1, 2))
        du2 = _ln_backward(dh2 * dact2, n2, rstd2)
        dfw2 = torch.bmm(h1.transpose(1, 2), du2).reshape(-1)
        dfb2 = du2.sum(dim=1, keepdim=True).reshape(-1)
        dh1 = torch.bmm(du2, w2_t.transpose(1, 2))
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)
        dfw1 = torch.bmm(x.transpose(1, 2), du1).reshape(-1)
        dfb1 = du1.sum(dim=1, keepdim=True).reshape(-1)
        return torch.cat((dfw1, dfb1, dfw2, dfb2, dfw3, dfb3), dim=0)

    def input_grad_scalar_heads(self, dJ_dhead_kb: torch.Tensor, full_cache) -> torch.Tensor:
        """Exact analytical dJ/dx (B, in_dim) for J(A_1..A_K) where A_k = f_k(x) + prior_scale*p_k(x).

        Requires ``out_dim == 1`` and ``K_train == K`` (full_cache has 2K heads).
        """
        _, n1, rstd1, _, dact1, n2, rstd2, _, dact2 = full_cache
        # Upstream gradient on y_all [0:K trainable | K:2K frozen prior]
        dy_all = torch.cat((dJ_dhead_kb, dJ_dhead_kb * self.prior_scale), dim=0).unsqueeze(-1)  # (2K, B, 1)
        dh2 = dy_all * self.w3_all.transpose(1, 2)  # (2K, B, H)
        du2 = _ln_backward(dh2 * dact2, n2, rstd2)
        dh1 = torch.bmm(du2, self.w2_all.transpose(1, 2))
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)
        dx_all = torch.bmm(du1, self.w1_all.transpose(1, 2))  # (2K, B, in_dim)
        return dx_all.sum(dim=0)  # (B, in_dim)


def beta_params_k(raw: torch.Tensor, k_scale: torch.Tensor | float):
    alpha_raw, beta_raw = raw.chunk(2, dim=-1)
    sp_a = F.softplus(alpha_raw)
    sp_b = F.softplus(beta_raw)
    alpha = 1.0 + k_scale * sp_a
    beta = 1.0 + k_scale * sp_b
    return alpha, beta, alpha_raw, beta_raw, sp_a, sp_b


def beta_mode_and_grad(raw: torch.Tensor):
    """Smooth Beta mode m = softplus(z_a) / (softplus(z_a) + softplus(z_b)) in (0, 1) (k-invariant!).

    Returns (mode, dm_dza, dm_dzb), each shape (B, act_dim).
    """
    z_a, z_b = raw.chunk(2, dim=-1)
    sa = F.softplus(z_a)
    sb = F.softplus(z_b)
    denom = (sa + sb).clamp_min(1e-6)
    inv_d2 = 1.0 / (denom * denom)
    mode = (sa / denom).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
    dm_dza = sb * torch.sigmoid(z_a) * inv_d2
    dm_dzb = -sa * torch.sigmoid(z_b) * inv_d2
    return mode, dm_dza, dm_dzb


def beta_score_and_entropy_grads_k(
    raw: torch.Tensor,
    native: torch.Tensor,
    k_scale: torch.Tensor | float,
    ent_coef: float,
):
    alpha, beta, alpha_raw, beta_raw, _, _ = beta_params_k(raw, k_scale)
    ab = alpha + beta
    psi_a = torch.digamma(alpha)
    psi_b = torch.digamma(beta)
    psi_ab = torch.digamma(ab)

    u = native.clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
    dlogp_da = torch.log(u) + psi_ab - psi_a
    dlogp_db = torch.log1p(-u) + psi_ab - psi_b

    sig_a = torch.sigmoid(alpha_raw) * k_scale
    sig_b = torch.sigmoid(beta_raw) * k_scale
    dlogp_draw = torch.cat((dlogp_da * sig_a, dlogp_db * sig_b), dim=-1)

    log_B = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(ab)
    ent_per_dim = log_B - (alpha - 1.0) * psi_a - (beta - 1.0) * psi_b + (ab - 2.0) * psi_ab
    entropy = ent_per_dim.sum(dim=-1)

    if ent_coef != 0.0:
        tri_a = torch.special.polygamma(1, alpha)
        tri_b = torch.special.polygamma(1, beta)
        tri_ab = torch.special.polygamma(1, ab)
        dH_da = -(alpha - 1.0) * tri_a + (ab - 2.0) * tri_ab
        dH_db = -(beta - 1.0) * tri_b + (ab - 2.0) * tri_ab
        dent_draw = torch.cat((dH_da * sig_a, dH_db * sig_b), dim=-1) * ent_coef
    else:
        dent_draw = None
    return dlogp_draw, dent_draw, entropy, alpha, beta


def compute_return_unit_voi(
    a_mean: torch.Tensor,
    sig_epi_sq: torch.Tensor,
    sig_ale_sq: torch.Tensor,
    obs_eps: float,
):
    """Return-unit Knowledge Gradient VoI comparing action vs current policy baseline (A = 0)."""
    tilde_sigma = sig_epi_sq * torch.rsqrt(sig_epi_sq + sig_ale_sq + obs_eps)
    u = (-a_mean.abs() / (tilde_sigma + 1e-6)).clamp(min=-12.0, max=0.0)
    phi = INV_SQRT2PI * torch.exp(-0.5 * u.square())
    Phi = 0.5 * torch.erfc(-u * INV_SQRT2)
    kg_f = (u * Phi + phi).clamp_min(0.0)
    return tilde_sigma * kg_f, tilde_sigma


class SBOPOv3Agent(nn.Module):
    """De novo SBOPO v3 Agent with clean isolated BAMDP mechanisms."""

    def __init__(self, obs_dim: int, act_dim: int, args: Args):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.args = args

        self.use_dyn = args.bamdp_mode in {"epistemic_k", "epistemic_k_voi", "svg_bamdp"}
        self.use_epistemic_k = args.bamdp_mode in {"epistemic_k", "epistemic_k_voi", "svg_bamdp"}
        self.use_q = args.bamdp_mode in {"epistemic_k_voi", "svg_bamdp", "svg_lcb"}
        self.use_v_voi = args.bamdp_mode == "epistemic_k_voi"
        self.use_svg = args.bamdp_mode in {"svg_bamdp", "svg_lcb"}

        self.actor = FlatTraceMLP(obs_dim, args.hidden_dim, 2 * act_dim, out_gain=args.actor_head_init_std)
        self.critic_r = FlatTraceMLP(obs_dim, args.hidden_dim, 1, out_gain=1.0)

        gl_r = args.gamma * args.trace_lambda
        self.actor_opt = FlatIntentionalTraceOptimizer(
            self.actor.total_params, args.num_envs, gl_r, args.rms_beta
        )
        self.critic_r_opt = FlatIntentionalTraceOptimizer(
            self.critic_r.total_params, args.num_envs, gl_r, args.rms_beta
        )

        if self.use_dyn:
            self.dyn_epinet = ContiguousBatchedEpinet(
                in_dim=obs_dim + act_dim,
                hidden_dim=args.epinet_hidden,
                out_dim=1 + obs_dim,
                num_epistemic=args.epinet_heads,
                extra_trainable=1,
                prior_scale=args.dyn_prior_scale,
                extra_out_bias=-3.0,
            )
            self.dyn_opt = FlatAdamW(
                self.dyn_epinet.train_total_params,
                args.epinet_lr,
                args.epinet_prior_wd,
                wd_mask=self.dyn_epinet.make_wd_mask(),
            )
        else:
            self.dyn_epinet = None
            self.dyn_opt = None

        if self.use_q:
            self.q_epinet = ContiguousBatchedEpinet(
                in_dim=obs_dim + act_dim,
                hidden_dim=args.epinet_hidden,
                out_dim=1,
                num_epistemic=args.epinet_heads,
                extra_trainable=0,
                prior_scale=args.q_prior_scale,
            )
            self.q_opt = FlatAdamW(
                self.q_epinet.train_total_params,
                args.epinet_lr,
                args.epinet_prior_wd,
            )
        else:
            self.q_epinet = None
            self.q_opt = None

        if self.use_v_voi:
            self.critic_voi = FlatTraceMLP(obs_dim, args.hidden_dim, 1, out_gain=0.1)
            self.critic_voi_opt = FlatIntentionalTraceOptimizer(
                self.critic_voi.total_params, args.num_envs, args.voi_gamma * args.trace_lambda, args.rms_beta
            )
        else:
            self.critic_voi = None
            self.critic_voi_opt = None

        self.register_buffer("delta_r_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("delta_r_abs", torch.zeros((), dtype=torch.float32))
        self.register_buffer("delta_count", torch.zeros((), dtype=torch.float32))
        self.register_buffer("dyn_msq", torch.zeros(1 + obs_dim, dtype=torch.float32))


METRIC_NAMES = (
    "critic/V_R_mean",
    "td/delta_R_mean",
    "td/delta_R_rms",
    "td/delta_R_abs_ema",
    "critic/alpha_eff",
    "critic/coherence",
    "actor/alpha_eff",
    "actor/coherence",
    "policy/entropy",
    "policy/alpha_mean",
    "policy/beta_mean",
    "policy/k_eff_mean",
    "bayes/rho_learn",
    "bayes/w_bayes",
    "bayes/dyn_sigma_epi",
    "bayes/rew_sigma_ale",
    "bayes/dyn_mse",
    "bayes/q_sigma_epi",
    "bayes/voi_kg",
    "bayes/V_VoI_mean",
    "bayes/q_mse",
    "bayes/svg_grad_norm",
)


def build_two_phase_fns(agent: SBOPOv3Agent, args: Args, device: torch.device):
    B = args.num_envs
    obs_dim = agent.obs_dim
    act_dim = agent.act_dim
    K = args.epinet_heads
    inv_b = 1.0 / float(B)
    q_ale_scale = 1.0 / max(1.0 - args.gamma * args.gamma, 1e-4)
    log_k_exp = math.log(args.k_exploit)
    log_k_span = math.log(args.k_exploit) - math.log(args.k_explore)
    sig0_sq = args.bayes_weight_sig0 * args.bayes_weight_sig0

    cache_bufs = {
        "obs_prev": torch.zeros((B, obs_dim), device=device),
        "boot_obs": torch.zeros((B, obs_dim), device=device),
        "native_prev": torch.zeros((B, act_dim), device=device),
        "reward": torch.zeros((B,), device=device),
        "done": torch.zeros((B,), dtype=torch.bool, device=device),
        "not_term": torch.zeros((B,), device=device),
        "eta_critic": torch.zeros((), device=device),
        "delta_r_clip": torch.zeros((B,), device=device),
        "delta_voi_raw": torch.zeros((B,), device=device),
        "v_r_next": torch.zeros((B,), device=device),
        "vr_c": [
            torch.zeros((B, args.hidden_dim), device=device),
            torch.zeros((B, 1), device=device),
            torch.zeros((B, args.hidden_dim), device=device),
            torch.zeros((B, args.hidden_dim), device=device),
            torch.zeros((B, args.hidden_dim), device=device),
            torch.zeros((B, 1), device=device),
            torch.zeros((B, args.hidden_dim), device=device),
            torch.zeros((B, args.hidden_dim), device=device),
        ],
        "vvoi_c": [
            torch.zeros((B, args.hidden_dim), device=device),
            torch.zeros((B, 1), device=device),
            torch.zeros((B, args.hidden_dim), device=device),
            torch.zeros((B, args.hidden_dim), device=device),
            torch.zeros((B, args.hidden_dim), device=device),
            torch.zeros((B, 1), device=device),
            torch.zeros((B, args.hidden_dim), device=device),
            torch.zeros((B, args.hidden_dim), device=device),
        ] if agent.use_v_voi else None,
        "step_metrics_p1": torch.zeros(len(METRIC_NAMES), device=device),
    }

    @torch.no_grad()
    def phase1_fn(
        cur_obs: torch.Tensor,
        dev_pack: torch.Tensor,
        dev_sched: torch.Tensor,
        dev_logits_out: torch.Tensor,
        dev_k_out: torch.Tensor,
    ):
        boot_obs = dev_pack[:, :obs_dim]
        next_obs = dev_pack[:, obs_dim : 2 * obs_dim]
        native_act = dev_pack[:, 2 * obs_dim : 2 * obs_dim + act_dim]
        reward = dev_pack[:, 2 * obs_dim + act_dim]
        terminated = dev_pack[:, 2 * obs_dim + act_dim + 1] > 0.5
        truncated = dev_pack[:, 2 * obs_dim + act_dim + 2] > 0.5
        k_prev = dev_pack[:, 2 * obs_dim + act_dim + 3 : 2 * obs_dim + act_dim + 4]

        eta_actor_t = dev_sched[0]
        eta_critic_t = dev_sched[1]
        alpha_tau_t = dev_sched[2]
        tau_pow_t = dev_sched[3]
        svg_beta_t = dev_sched[4]
        svg_w_t = dev_sched[5]

        done = terminated | truncated
        not_term = (~terminated).to(dtype=torch.float32)

        cache_bufs["obs_prev"].copy_(cur_obs)
        cache_bufs["boot_obs"].copy_(boot_obs)
        cache_bufs["native_prev"].copy_(native_act)
        cache_bufs["reward"].copy_(reward)
        cache_bufs["done"].copy_(done)
        cache_bufs["not_term"].copy_(not_term)
        cache_bufs["eta_critic"].copy_(eta_critic_t)

        # 1. Exploitation critic V_R forward pair
        v_r_raw, v_r_next_raw, cache_vr = agent.critic_r.forward_pair_cache(cur_obs, boot_obs)
        v_r = v_r_raw.squeeze(-1)
        v_r_next = v_r_next_raw.squeeze(-1)
        cache_bufs["v_r_next"].copy_(v_r_next)
        for dst, src in zip(cache_bufs["vr_c"], cache_vr[1:]):
            dst.copy_(src)

        delta_r = reward + args.gamma * not_term * v_r_next - v_r

        # Zero-init Intentional AC delta clipping & normalization
        agent.delta_count.add_(1.0)
        b_ema = args.delta_ema_beta
        bc_d = 1.0 - b_ema ** agent.delta_count
        agent.delta_r_msq.mul_(b_ema).add_(delta_r.square().mean(), alpha=1.0 - b_ema)
        delta_r_rms = torch.sqrt((agent.delta_r_msq / bc_d).clamp_min(NORM_FLOOR))
        clip_lim = args.delta_clip_mult * delta_r_rms
        delta_r_clip = delta_r.clamp(-clip_lim, clip_lim)
        cache_bufs["delta_r_clip"].copy_(delta_r_clip)

        agent.delta_r_abs.mul_(b_ema).add_(delta_r_clip.abs().mean(), alpha=1.0 - b_ema)
        delta_r_abs_ema = (agent.delta_r_abs / bc_d).clamp_min(NORM_FLOOR)
        adv_r = delta_r_clip / delta_r_abs_ema

        # 2. Actor forward + BAMDP mechanisms
        raw_act, cache_act = agent.actor.forward_cache(cur_obs)
        k_used = k_prev if agent.use_epistemic_k else args.beta_k

        zero = torch.zeros((), device=device, dtype=torch.float32)
        one = torch.ones((), device=device, dtype=torch.float32)
        rho_learn_m = zero
        w_bayes_m = one
        dyn_sig_epi_m = zero
        rew_sig_ale_m = zero
        q_sig_epi_m = zero
        voi_kg_m = zero
        v_voi_m = zero
        svg_grad_norm_m = zero

        w_bayes_vec = torch.ones(B, device=device, dtype=torch.float32)
        rew_ale_sq = torch.full((B,), args.aleatoric_eps, device=device, dtype=torch.float32)

        if agent.use_dyn:
            sa_cur = torch.cat((cur_obs, 2.0 * native_act - 1.0), dim=-1)
            dyn_y, _ = agent.dyn_epinet.forward_all(sa_cur, need_cache=False)
            dyn_heads = dyn_y[:K] + agent.dyn_epinet.prior_scale * dyn_y[K + 1 :]
            dyn_epi_sq = dyn_heads.var(dim=0, unbiased=True).mean(dim=-1)  # (B,)
            rew_ale_sq = F.softplus(dyn_y[K, :, 0]) + args.aleatoric_eps  # (B,)
            dyn_sig_epi_m = torch.sqrt(dyn_epi_sq.mean() + 1e-12)
            rew_sig_ale_m = torch.sqrt(rew_ale_sq.mean() + 1e-12)
            # Kalman Bayesian reliability weight on transitions (kills slot-machine gambles!)
            w_bayes_vec = sig0_sq / (rew_ale_sq + sig0_sq)
            w_bayes_m = w_bayes_vec.mean()

        if agent.use_v_voi:
            # Un-renormalized return-unit Two-Head V_R + V_VoI!
            sa_cur = torch.cat((cur_obs, 2.0 * native_act - 1.0), dim=-1)
            q_y, _ = agent.q_epinet.forward_all(sa_cur, need_cache=False)
            q_adv_h = (q_y[:K] + agent.q_epinet.prior_scale * q_y[K:]).squeeze(-1)  # (K, B)
            a_mean = q_adv_h.mean(dim=0)
            q_epi_sq = q_adv_h.var(dim=0, unbiased=True)
            q_sig_epi_m = torch.sqrt(q_epi_sq.mean() + 1e-12)

            voi_kg, _ = compute_return_unit_voi(a_mean, q_epi_sq, rew_ale_sq * q_ale_scale, args.voi_obs_eps)
            voi_kg_m = voi_kg.mean()

            v_voi_raw, v_voi_next_raw, cache_vvoi = agent.critic_voi.forward_pair_cache(cur_obs, boot_obs)
            v_voi = v_voi_raw.squeeze(-1)
            v_voi_next = v_voi_next_raw.squeeze(-1)
            for dst, src in zip(cache_bufs["vvoi_c"], cache_vvoi[1:]):
                dst.copy_(src)
            delta_voi = voi_kg + args.voi_gamma * not_term * v_voi_next - v_voi
            cache_bufs["delta_voi_raw"].copy_(delta_voi)
            v_voi_m = v_voi.mean()

            # KEY FIX: normalize delta_voi by REWARD scale delta_r_abs_ema (NEVER by its own vanishing EMA!)
            actor_adv = w_bayes_vec * (
                adv_r + (alpha_tau_t * delta_voi / delta_r_abs_ema).clamp(-2.0, 2.0)
            )
        else:
            actor_adv = w_bayes_vec * adv_r

        # Pathwise BAMDP Value Gradient at Beta mode m_theta(cur_obs) (100% analytical!)
        svg_u = None
        if agent.use_svg:
            mode_cur, dm_dza, dm_dzb = beta_mode_and_grad(raw_act)
            sa_mode = torch.cat((cur_obs, 2.0 * mode_cur - 1.0), dim=-1)
            q_ym, q_fcache = agent.q_epinet.forward_all(sa_mode, need_cache=False, full_cache=True)
            q_hm = (q_ym[:K] + agent.q_epinet.prior_scale * q_ym[K:]).squeeze(-1)  # (K, B)
            q_mean_m = q_hm.mean(dim=0)  # (B,)
            q_diff = q_hm - q_mean_m.unsqueeze(0)  # (K, B)
            q_std_m = torch.sqrt(q_diff.square().sum(dim=0) / float(K - 1) + 1e-6)  # (B,)
            q_sig_epi_m = q_std_m.mean()

            # J_BAMDP(s, m, tau) = Q_bar(s, m) + svg_beta(tau) * q_std(s, m)
            # Exact dJ/d(Q_k) = (1/K) + svg_beta(tau) * (Q_k - Q_bar) / ((K-1) * q_std)
            dJ_dqk = (1.0 / float(K)) + svg_beta_t * q_diff / (float(K - 1) * q_std_m.unsqueeze(0))
            dJ_dsa = agent.q_epinet.input_grad_scalar_heads(dJ_dqk, q_fcache)  # (B, obs+act)
            dJ_dm = dJ_dsa[:, obs_dim:] * 2.0  # chain rule for a_scaled = 2*m - 1
            # Weight by Bayesian reliability w_bayes_vec
            dJ_dm = dJ_dm * w_bayes_vec.unsqueeze(-1)
            dy_svg = torch.cat((dJ_dm * dm_dza, dJ_dm * dm_dzb), dim=-1) * inv_b  # (B, 2A)
            svg_u = agent.actor.batch_flat_grad(dy_svg, cache_act)
            svg_grad_norm_m = torch.sqrt(svg_u.square().sum() + 1e-12)

        # Actor exact per-env TD(lambda) trace + Intentional step control (+ optional normalized SVG!)
        dlogp_draw, dent_draw, entropy, alpha_p, beta_p = beta_score_and_entropy_grads_k(
            raw_act, native_act, k_used, args.ent_coef
        )
        act_grads = agent.actor.per_sample_flat_grad(dlogp_draw, cache_act)
        act_alpha, _, act_coh = agent.actor_opt.step(
            agent.actor.flat_p,
            act_grads,
            actor_adv,
            done,
            eta_actor_t,
            svg_u=svg_u,
            svg_weight=svg_w_t if agent.use_svg else None,
        )

        # 3. Compute next logits using FRESHLY UPDATED actor_{t+1} (zero staleness!)
        next_logits = agent.actor.forward_only(next_obs)
        cur_obs.copy_(next_obs)
        dev_logits_out.copy_(next_logits)

        if agent.use_epistemic_k:
            # Exact Bayesian Kalman learnable fraction rho_learn(s_{t+1}, mode_{t+1}) in [0, 1]
            mode_n, _, _ = beta_mode_and_grad(next_logits)
            sa_n = torch.cat((next_obs, 2.0 * mode_n - 1.0), dim=-1)
            dyn_yn, _ = agent.dyn_epinet.forward_all(sa_n, need_cache=False)
            dyn_hn = dyn_yn[:K] + agent.dyn_epinet.prior_scale * dyn_yn[K + 1 :]
            epi_sq_n = dyn_hn.var(dim=0, unbiased=True).mean(dim=-1)  # (B,)
            ale_sq_n = F.softplus(dyn_yn[K, :, 0]) + args.aleatoric_eps  # (B,)
            rho_learn = epi_sq_n / (epi_sq_n + ale_sq_n + args.kalman_eps0)
            rho_learn_m = rho_learn.mean()
            # Geometric log-precision interpolation: k_explore early/uncertain -> k_exploit known/tau->0
            log_k_next = log_k_exp - (tau_pow_t * rho_learn) * log_k_span
            k_next = torch.exp(log_k_next)
            dev_k_out.copy_(k_next)
            k_eff_m = k_next.mean()
        else:
            dev_k_out.fill_(args.beta_k)
            k_eff_m = torch.tensor(args.beta_k, device=device, dtype=torch.float32)

        m_p1 = cache_bufs["step_metrics_p1"]
        m_p1[0] = v_r.mean()
        m_p1[1] = delta_r.mean()
        m_p1[2] = delta_r_rms
        m_p1[3] = delta_r_abs_ema
        m_p1[6] = act_alpha
        m_p1[7] = act_coh
        m_p1[8] = entropy.mean()
        m_p1[9] = alpha_p.mean()
        m_p1[10] = beta_p.mean()
        m_p1[11] = k_eff_m
        m_p1[12] = rho_learn_m
        m_p1[13] = w_bayes_m
        m_p1[14] = dyn_sig_epi_m
        m_p1[15] = rew_sig_ale_m
        m_p1[17] = q_sig_epi_m
        m_p1[18] = voi_kg_m
        m_p1[19] = v_voi_m
        m_p1[21] = svg_grad_norm_m

    @torch.no_grad()
    def phase2_fn(metrics_accum: torch.Tensor):
        obs_prev = cache_bufs["obs_prev"]
        boot_obs = cache_bufs["boot_obs"]
        native_prev = cache_bufs["native_prev"]
        reward = cache_bufs["reward"]
        done = cache_bufs["done"]
        not_term = cache_bufs["not_term"]
        eta_critic_t = cache_bufs["eta_critic"]
        delta_r_clip = cache_bufs["delta_r_clip"]

        # 1. Exploitation critic V_R backward + Intentional TD(lambda) step
        vr_cache = (obs_prev, *cache_bufs["vr_c"])
        vr_grads = agent.critic_r.per_sample_unit_scalar_flat_grad(vr_cache)
        vr_alpha, _, vr_coh = agent.critic_r_opt.step(
            agent.critic_r.flat_p, vr_grads, delta_r_clip, done, eta_critic_t
        )

        dyn_mse_m = torch.zeros((), device=device, dtype=torch.float32)
        q_mse_m = torch.zeros((), device=device, dtype=torch.float32)

        if agent.use_v_voi:
            vvoi_cache = (obs_prev, *cache_bufs["vvoi_c"])
            vvoi_grads = agent.critic_voi.per_sample_unit_scalar_flat_grad(vvoi_cache)
            agent.critic_voi_opt.step(
                agent.critic_voi.flat_p, vvoi_grads, cache_bufs["delta_voi_raw"], done, eta_critic_t
            )

        if agent.use_dyn or agent.use_q:
            sa_prev = torch.cat((obs_prev, 2.0 * native_prev - 1.0), dim=-1)
            w_boot = (-torch.log(torch.rand((K, B), device=device).clamp_min(1e-6))).clamp(max=6.0)

        if agent.use_dyn:
            dyn_target = torch.cat((reward.unsqueeze(1), boot_obs - obs_prev), dim=1)
            agent.dyn_msq.mul_(0.999).add_(dyn_target.square().mean(dim=0), alpha=0.001)
            bc_dyn = 1.0 - 0.999 ** agent.delta_count
            dyn_rms = torch.sqrt((agent.dyn_msq / bc_dyn).clamp_min(1e-4))
            dyn_target_std = (dyn_target / dyn_rms).clamp(-10.0, 10.0)

            dyn_y, dyn_cache = agent.dyn_epinet.forward_all(sa_prev, need_cache=True)
            dyn_heads = dyn_y[:K] + agent.dyn_epinet.prior_scale * dyn_y[K + 1 :]
            dyn_err = dyn_heads - dyn_target_std.unsqueeze(0)
            dy_dyn_epi = (dyn_err * w_boot.unsqueeze(-1)) * inv_b

            rew_mean = dyn_heads[:, :, 0].mean(dim=0)
            rew_epi_sq = dyn_heads[:, :, 0].var(dim=0, unbiased=True)
            raw_ale = dyn_y[K, :, 0]
            rew_ale_sq = F.softplus(raw_ale) + args.aleatoric_eps
            tot_v = rew_epi_sq + rew_ale_sq
            rew_sq_err = (dyn_target_std[:, 0] - rew_mean).square()
            dL_dsale = 0.5 * inv_b * (tot_v - rew_sq_err) / (tot_v.square() + 1e-12)
            dy_ale = torch.zeros((1, B, 1 + obs_dim), device=device, dtype=torch.float32)
            dy_ale[0, :, 0] = dL_dsale * torch.sigmoid(raw_ale)

            dy_dyn_all = torch.cat((dy_dyn_epi, dy_ale), dim=0)
            dyn_grad = agent.dyn_epinet.backward_train_flat(dy_dyn_all, dyn_cache)
            agent.dyn_opt.step(agent.dyn_epinet.flat_train, dyn_grad)
            agent.dyn_epinet.sync_buffers_from_flat()
            dyn_mse_m = dyn_err.square().mean()

        if agent.use_q:
            # Dueling Bootstrapped Q_k(s,a) = sg(V_R(s)) + A_k(s,a) via Expected SARSA(0)
            next_logits_b = agent.actor.forward_only(boot_obs)
            mode_b, _, _ = beta_mode_and_grad(next_logits_b)
            sa_boot = torch.cat((boot_obs, 2.0 * mode_b - 1.0), dim=-1)
            q_y_next, _ = agent.q_epinet.forward_all(sa_boot, need_cache=False)
            q_next_heads = cache_bufs["v_r_next"].unsqueeze(0) + (
                q_y_next[:K] + agent.q_epinet.prior_scale * q_y_next[K:]
            ).squeeze(-1)

            q_y_cur, q_cache = agent.q_epinet.forward_all(sa_prev, need_cache=True)
            v_r_cur = agent.critic_r.forward_only(obs_prev).squeeze(-1)
            q_cur_heads = v_r_cur.unsqueeze(0) + (
                q_y_cur[:K] + agent.q_epinet.prior_scale * q_y_cur[K:]
            ).squeeze(-1)

            q_target = reward.unsqueeze(0) + args.gamma * not_term.unsqueeze(0) * q_next_heads
            q_err = (q_cur_heads - q_target).clamp(-10.0, 10.0)
            dy_q = (q_err * w_boot).unsqueeze(-1) * inv_b
            q_grad = agent.q_epinet.backward_train_flat(dy_q, q_cache)
            agent.q_opt.step(agent.q_epinet.flat_train, q_grad)
            agent.q_epinet.sync_buffers_from_flat()
            q_mse_m = q_err.square().mean()

        m_p1 = cache_bufs["step_metrics_p1"]
        m_p1[4] = vr_alpha
        m_p1[5] = vr_coh
        m_p1[16] = dyn_mse_m
        m_p1[20] = q_mse_m
        metrics_accum.add_(m_p1)

    return phase1_fn, phase2_fn


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    num_steps_total = (args.total_timesteps - horizon * args.num_envs) // args.num_envs
    if num_steps_total <= 0:
        raise ValueError("total_timesteps must exceed phase warmup")

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)

    try:
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()),
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        obs_shape = envs.single_observation_space.shape
        act_shape = envs.single_action_space.shape
        obs_dim = int(np.prod(obs_shape))
        act_dim = int(np.prod(act_shape))
        action_low = np.asarray(envs.single_action_space.low, dtype=np.float32)
        action_high = np.asarray(envs.single_action_space.high, dtype=np.float32)
        action_scale = action_high - action_low

        agent = SBOPOv3Agent(obs_dim, act_dim, args).to(device)
        p1_fn, p2_fn = build_two_phase_fns(agent, args, device)
        if args.compile:
            p1_fn = graph_compile(p1_fn)
            p2_fn = graph_compile(p2_fn)

        sampler = np.random.default_rng(args.seed)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)

        pack_width = 2 * obs_dim + act_dim + 4
        host_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, pin_memory=True)
        host_pack_np = host_pack.numpy()
        dev_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, device=device)

        # Schedule: [eta_actor, eta_critic, alpha_tau, tau_pow, svg_beta, svg_weight]
        host_sched = torch.zeros(6, dtype=torch.float32, pin_memory=True)
        host_sched_np = host_sched.numpy()
        dev_sched = torch.zeros(6, dtype=torch.float32, device=device)

        host_logits = torch.zeros((args.num_envs, 2 * act_dim), dtype=torch.float32, pin_memory=True)
        host_logits_np = host_logits.numpy()
        dev_logits = torch.zeros((args.num_envs, 2 * act_dim), dtype=torch.float32, device=device)

        init_k = args.k_explore if agent.use_epistemic_k else args.beta_k
        host_k = torch.full((args.num_envs,), init_k, dtype=torch.float32, pin_memory=True)
        host_k_np = host_k.numpy()
        dev_k = torch.full((args.num_envs,), init_k, dtype=torch.float32, device=device)

        cur_obs_gpu = torch.zeros((args.num_envs, obs_dim), dtype=torch.float32, device=device)
        metrics_accum = torch.zeros(len(METRIC_NAMES), dtype=torch.float32, device=device)

        def _body_p1():
            dev_pack.copy_(host_pack, non_blocking=True)
            dev_sched.copy_(host_sched, non_blocking=True)
            p1_fn(cur_obs_gpu, dev_pack, dev_sched, dev_logits, dev_k)
            host_logits.copy_(dev_logits, non_blocking=True)
            host_k.copy_(dev_k, non_blocking=True)

        def _body_p2():
            p2_fn(metrics_accum)

        eta_mult = float(args.num_envs) ** args.eta_scale_power
        base_eta_actor = args.eta_actor * eta_mult
        base_eta_critic = min(args.eta_critic * eta_mult, 0.8)

        g_p1 = None
        g_p2 = None
        logits_ready_event = torch.cuda.Event()
        if args.cuda_graph:
            init_state = {k: v.clone() for k, v in agent.state_dict().items()}
            init_rng = torch.cuda.get_rng_state(device)

            host_pack[:, 2 * obs_dim : 2 * obs_dim + act_dim].fill_(0.5)
            host_pack[:, -1].fill_(init_k)
            host_sched_np[:] = (base_eta_actor, base_eta_critic, args.voi_alpha, 1.0, 0.0, 0.0)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(4):
                    _body_p1()
                    _body_p2()
            stream.synchronize()

            g_p1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_p1, stream=stream):
                _body_p1()
            g_p2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_p2, stream=stream):
                _body_p2()
            stream.synchronize()
            torch.cuda.current_stream(device).wait_stream(stream)

            agent.load_state_dict(init_state)
            metrics_accum.zero_()
            torch.cuda.set_rng_state(init_rng, device)

        def sample_host_beta_k(logits_np: np.ndarray, k_vec: np.ndarray):
            sp = np.logaddexp(0.0, logits_np, dtype=np.float32)
            conc = 1.0 + k_vec[:, None] * sp
            native_np = sampler.beta(conc[:, :act_dim], conc[:, act_dim:]).astype(np.float32)
            np.clip(native_np, SAMPLE_EPS, 1.0 - SAMPLE_EPS, out=native_np)
            return native_np, action_low + action_scale * native_np

        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        k_init_vec = np.full(args.num_envs, init_k, dtype=np.float32)

        def warmup_action(obs_np):
            with torch.no_grad():
                logits_np = agent.actor.forward_only(
                    torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                ).cpu().numpy()
            _, act_np = sample_host_beta_k(logits_np, k_init_vec)
            return act_np.reshape((args.num_envs,) + act_shape)

        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=rew_norm,
                act_fn=warmup_action,
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
            )
            cur_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            cur_obs_np, global_step = obs_norm.normalize(raw_obs), 0

        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        cur_obs_gpu.copy_(torch.as_tensor(cur_obs_np, dtype=torch.float32))
        with torch.no_grad():
            dev_logits.copy_(agent.actor.forward_only(cur_obs_gpu))
        host_logits.copy_(dev_logits)
        host_k_np[:] = init_k
        torch.cuda.synchronize()

        accum_count = 0
        interval_start, interval_step = time.perf_counter(), global_step

        s_boot = slice(0, obs_dim)
        s_next = slice(obs_dim, 2 * obs_dim)
        s_nat = slice(2 * obs_dim, 2 * obs_dim + act_dim)
        i_rew = 2 * obs_dim + act_dim
        i_term = i_rew + 1
        i_trunc = i_rew + 2
        i_kprev = i_rew + 3

        for step in range(1, num_steps_total + 1):
            with timer.span("rollout", use_cuda=False):
                native_np, env_action_np = sample_host_beta_k(host_logits_np, host_k_np)
                host_pack_np[:, s_nat] = native_np
                host_pack_np[:, i_kprev] = host_k_np

            with timer.span("env", use_cuda=False):
                raw_obs, raw_reward, terms, truncs, infos = envs.step(env_action_np)

            with timer.span("normalize_transfer", use_cuda=False):
                reward = rew_norm.normalize(raw_reward, terms)
                next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                host_pack_np[:, s_boot] = transition_obs
                host_pack_np[:, s_next] = next_obs_np
                host_pack_np[:, i_rew] = reward
                host_pack_np[:, i_term] = terms
                host_pack_np[:, i_trunc] = truncs

                tau_frac = max(1.0 - (step - 1.0) / num_steps_total, 0.0)
                tau_pow = tau_frac ** args.budget_power
                eta_scale = tau_frac if args.anneal_eta else 1.0
                # SVG epistemic schedule: optimistic (+beta_explore) early -> LCB (-beta_lcb) late!
                if args.bamdp_mode == "svg_lcb":
                    svg_beta = -args.svg_beta_lcb
                else:
                    svg_beta = tau_pow * args.svg_beta_explore - (1.0 - tau_pow) * args.svg_beta_lcb
                svg_ramp = min(step / max(args.svg_warmup_steps, 1), 1.0)
                host_sched_np[0] = base_eta_actor * eta_scale
                host_sched_np[1] = base_eta_critic * eta_scale
                host_sched_np[2] = args.voi_alpha * tau_pow
                host_sched_np[3] = tau_pow
                host_sched_np[4] = svg_beta
                host_sched_np[5] = args.svg_weight * svg_ramp

            global_step += args.num_envs
            for idx, info in enumerate(infos.get("final_info", ())):
                if info and "episode" in info:
                    if suppress[idx]:
                        suppress[idx] = False
                        continue
                    ep_ret = float(info["episode"]["r"])
                    ep_len = float(info["episode"]["l"])
                    writer.add_scalar("charts/episodic_return", ep_ret, global_step)
                    writer.add_scalar("charts/episodic_length", ep_len, global_step)

            with timer.span("update", use_cuda=False):
                if g_p1 is not None:
                    g_p1.replay()
                    logits_ready_event.record()
                    g_p2.replay()
                    logits_ready_event.synchronize()
                else:
                    _body_p1()
                    _body_p2()
                    torch.cuda.synchronize()
                accum_count += 1

            if step == 1 or step % args.log_interval == 0 or step == num_steps_total:
                torch.cuda.synchronize()
                avg_metrics = (metrics_accum / max(accum_count, 1)).cpu().numpy()
                metrics_accum.zero_()
                accum_count = 0
                if not np.isfinite(avg_metrics).all():
                    bad = [n for n, v in zip(METRIC_NAMES, avg_metrics) if not np.isfinite(v)]
                    raise FloatingPointError(f"nonfinite SBOPO v3 metrics at step {global_step}: {bad}")
                for name, val in zip(METRIC_NAMES, avg_metrics):
                    writer.add_scalar(name, float(val), global_step)
                writer.add_scalar("bayes/tau_pow", float(host_sched_np[3]), global_step)
                writer.add_scalar("bayes/svg_beta", float(host_sched_np[4]), global_step)
                writer.add_scalar("bayes/svg_weight_eff", float(host_sched_np[5]), global_step)
                now = time.perf_counter()
                sps = int(global_step / max(now - start_time, 1e-6))
                int_sps = (global_step - interval_step) / max(now - interval_start, 1e-6)
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("charts/interval_SPS", int_sps, global_step)
                for phase, tinfo in timer.summary().items():
                    writer.add_scalar(f"timing/{phase}_s", tinfo["total_s"], global_step)
                timer.reset()
                if step % (args.log_interval * 8) == 0 or step == num_steps_total:
                    print(
                        f"step={global_step} SPS={sps} int_SPS={int(int_sps)} "
                        f"V_R={avg_metrics[0]:.2f} k_eff={avg_metrics[11]:.2f} rho={avg_metrics[12]:.2f} "
                        f"dyn_epi={avg_metrics[14]:.3f} rew_ale={avg_metrics[15]:.3f} "
                        f"q_epi={avg_metrics[17]:.3f} voi={avg_metrics[18]:.4f} ent={avg_metrics[8]:.2f}"
                    )
                interval_start, interval_step = time.perf_counter(), global_step

        if args.save_model:
            model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
            torch.save(agent.state_dict(), model_path)
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
