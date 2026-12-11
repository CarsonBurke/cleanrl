# Streaming Bayes-Optimal Policy Optimization (SBOPO) v1 — De Novo Implementation.
#
# Core idea: approximate a single-lifetime finite-horizon Bayes-Adaptive MDP (BAMDP)
# in a purely streaming actor-critic (no rollout buffer, no replay buffer, no BPTT,
# no PPO clipping) over budget X = total_timesteps with remaining horizon tau = X - t.
#
# Key mechanisms:
# 1. Exact per-environment TD(lambda) eligibility traces across N=16 staggered envs
#    (100% analytical no-grad batched backprop on flat-packed LayerNorm-SiLU MLPs —
#    zero cross-env interference, zero autograd tape overhead, single-graph capture)
#    with generalized Intentional step-size control (Sharifnassab et al. ICML 2026)
#    extended to N>=1 without cross-env cancellation blow-up.
# 2. Decomposed two-head BAMDP critic:
#    - V_R(s): current-policy discounted return (grounded purely in real reward r_t).
#    - V_VoI(s): discounted future Value of Information (remaining learning upside).
#    Combined BAMDP return-to-go V_RTG(s, b, tau) = V_R(s) + alpha(tau) * V_VoI(s),
#    yielding actor advantage A_t = delta_R_norm + alpha(tau) * delta_VoI, where
#    alpha(tau) decays monotonically to 0 as remaining budget tau -> 0.
# 3. Streaming Bayesian belief state b_t -> b_{t+1} updated every step:
#    - Vectorized K-head Randomized-Prior Action-Advantage Epinet A_k(s, a) = f_k(s,a)
#      + beta_prior * p_k(s,a) on raw normalized (s, a) (stationary frozen prior,
#      immune to trunk drift), predicting standardized 1-step TD advantage.
#    - Separate aleatoric variance head sigma_ale^2(s, a) trained via exact marginal
#      Gaussian NLL over (sigma_epi^2 + sigma_ale^2) so early epistemic error does
#      not inflate sigma_ale^2 while irreducible noise suppresses VoI (kills gambling).
#    - Closed-form Knowledge-Gradient Value of Information:
#        tilde_sigma = sigma_epi^2 / sqrt(sigma_epi^2 + sigma_ale^2 + eps_obs)
#        VoI(s, a)   = tilde_sigma * f(-|A_bar| / tilde_sigma),  f(z) = z Phi(z) + phi(z).
#      Automatically zero on clearly suboptimal uncertain actions (no novelty flailing)
#      and zero on high-aleatoric slot machines.
#
# Hypotheses tested in v1 (via --voi-mode):
# - none: pure streaming TD(lambda) control (V_R only).
# - kg:   full SBOPO with Knowledge-Gradient VoI + V_VoI + budget schedule alpha(tau).
# - ig:   ablation with raw Gaussian Info Gain 0.5*log(1 + sigma_epi^2 / (sigma_ale^2 + eps))
#         to test whether decision-boundary gating in KG beats undirected information gain.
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
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

SAMPLE_EPS = 1e-6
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

    # Environment & horizon
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8_000_000
    """total environment transitions (finite BAMDP lifetime budget X)"""
    num_envs: int = 16
    """parallel staggered environments"""
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync otherwise"""
    env_threads: int = 2
    """maximum physics threads per run"""
    staggered_starts: bool = True
    """stagger episode ages across parallel environments"""

    # Core streaming TD(lambda) & Intentional step-size control
    gamma: float = 0.99
    """discount factor for V_R"""
    trace_lambda: float = 0.8
    """eligibility trace decay lambda for actor and critics"""
    hidden_dim: int = 128
    """hidden width for actor, V_R, and V_VoI MLPs"""
    eta_actor: float = 0.05
    """Intentional step-size target for actor (in standardized advantage log-prob units)"""
    eta_critic: float = 0.5
    """Intentional step-size target for V_R and V_VoI"""
    anneal_eta: bool = True
    """linearly anneal actor/critic Intentional eta over the budget"""
    rms_beta: float = 0.999
    """EMA beta for Intentional diagonal RMS preconditioner nu"""
    td_rms_beta: float = 0.999
    """EMA beta for running TD-error RMS normalizer"""
    td_rms_floor: float = 0.1
    """minimum TD RMS denominator"""
    td_clip: float = 10.0
    """clip on standardized TD error"""
    ent_coef: float = 0.0
    """optional direct Beta entropy gradient weight (0 for pure BAMDP exploration)"""
    actor_head_init_std: float = 0.01
    """initial orthogonal gain for Beta head"""

    # BAMDP / Epistemic Belief / Value of Information
    voi_mode: str = "kg"
    """exploration value mode: 'kg' (Knowledge Gradient VoI), 'ig' (raw Gaussian Info Gain), or 'none' (control)"""
    voi_alpha: float = 0.5
    """initial budget-conditioned exchange rate alpha(tau=X) on delta_VoI"""
    voi_budget_power: float = 1.0
    """exponent p in alpha(tau) = voi_alpha * ((X - t) / X)^p"""
    voi_gamma: float = 0.95
    """discount factor for V_VoI backup"""
    epinet_heads: int = 8
    """number of randomized-prior ensemble heads K"""
    epinet_hidden: int = 64
    """hidden width of each epistemic head and aleatoric head"""
    epinet_prior_scale: float = 1.0
    """scale beta_prior on frozen randomized prior p_k(s, a)"""
    epinet_lr: float = 1e-3
    """AdamW learning rate for epistemic heads and aleatoric variance head"""
    epinet_prior_wd: float = 1e-4
    """L2 weight decay anchoring trainable heads f_k back toward frozen prior p_k"""
    epinet_obs_noise: bool = True
    """add Bayesian observation perturbation xi ~ N(0, sigma_ale^2) to head targets"""
    aleatoric_eps: float = 1e-3
    """floor on predicted aleatoric variance"""
    voi_obs_eps: float = 0.05
    """observation noise floor in Knowledge Gradient / Info Gain denominator"""

    # Execution & logging
    compile: bool = True
    """compile the fused streaming update and capture into one CUDA/HIP graph"""
    compile_mode: str = "reduce-overhead"
    """kept for CLI compatibility; manual private-stream graph capture wraps graph_compile"""
    cuda_graph: bool = True
    """capture H2D + compiled streaming step + D2H into one static CUDA/HIP graph"""
    log_interval: int = 1024
    """streaming vector steps between TensorBoard logs (1024 * 16 = 16384 env steps)"""


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("CUDA is required")
    if args.num_envs <= 0 or args.total_timesteps <= 0:
        raise ValueError("num_envs and total_timesteps must be positive")
    if args.voi_mode not in {"none", "kg", "ig"}:
        raise ValueError("voi_mode must be 'none', 'kg', or 'ig'")
    if args.epinet_heads < 2:
        raise ValueError("epinet_heads must be >= 2")
    if not 0.0 <= args.trace_lambda <= 1.0:
        raise ValueError("trace_lambda must be in [0, 1]")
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
    """2-hidden-layer LayerNorm(no-affine) + SiLU MLP packed into ONE flat parameter vector.

    Eliminates per-parameter loop launches on AMD ROCm so Intentional trace updates and
    AdamW fuse into minimal Triton kernels.
    """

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
            w1, b1, w2, b2, w3, b3 = self.views()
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
        return F.linear(F.silu(n2), w3, b3)

    def forward_cache(self, x: torch.Tensor):
        w1, b1, w2, b2, w3, b3 = self.views()
        n1, rstd1 = _ln_forward(F.linear(x, w1, b1))
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(F.linear(h1, w2, b2))
        h2, dact2 = _silu_and_deriv(n2)
        y = F.linear(h2, w3, b3)
        return y, (x, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2)

    def forward_pair_cache(self, cur_x: torch.Tensor, boot_x: torch.Tensor):
        """Evaluate cur_x and boot_x in ONE batched (2B, in_dim) pass (halves GEMM launches)."""
        B = cur_x.shape[0]
        w1, b1, w2, b2, w3, b3 = self.views()
        both = torch.cat((cur_x, boot_x), dim=0)
        n1, rstd1 = _ln_forward(F.linear(both, w1, b1))
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(F.linear(h1, w2, b2))
        h2, dact2 = _silu_and_deriv(n2)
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

    def per_sample_unit_scalar_flat_grad(self, cache) -> torch.Tensor:
        """Exact per-sample grad for scalar output with dy=1 (avoids ones() + dy@w3 GEMM)."""
        w1, _, w2, _, w3, _ = self.views()
        x, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        B = x.shape[0]
        # dy is identically 1 -> dh2 = w3 (1, H) broadcast across B, dw3 = h2, db3 = 1
        du2 = _ln_backward(w3 * dact2, n2, rstd2)
        dw2 = (du2.unsqueeze(-1) * h1.unsqueeze(-2)).reshape(B, -1)
        dh1 = du2 @ w2
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)
        dw1 = (du1.unsqueeze(-1) * x.unsqueeze(-2)).reshape(B, -1)
        db3 = torch.ones((B, 1), device=x.device, dtype=x.dtype)
        return torch.cat((dw1, du1, dw2, du2, h2, db3), dim=1)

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


class FlatIntentionalTraceOptimizer(nn.Module):
    """Exact per-env TD(lambda) traces + generalized Intentional step control on ONE flat buffer.

    Reduces identically to Intentional TD (Sharifnassab et al., ICML 2026 Eq. 12) at N = 1,
    and generalizes cleanly to N > 1 without cross-env cancellation blow-up.
    """

    def __init__(
        self,
        total_params: int,
        num_envs: int,
        gamma_lambda: float,
        rms_beta: float = 0.999,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.num_envs = num_envs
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
        extra_direct_g: torch.Tensor | None = None,
    ):
        self.step_count.add_(1.0)
        bc_nu = 1.0 - self.rms_beta ** self.step_count
        bc_sig = 1.0 - self.gamma_lambda ** self.step_count if self.gamma_lambda > 0.0 else torch.ones_like(self.step_count)

        g_sq_mean = g_bp.square().mean(dim=0)
        self.nu.mul_(self.rms_beta).add_(g_sq_mean, alpha=1.0 - self.rms_beta)
        rho = 1.0 / (torch.sqrt(self.nu / bc_nu) + self.eps)

        self.trace.mul_(self.gamma_lambda).add_(g_bp)

        sigma_t = (g_sq_mean * rho).sum()
        z_rho_z = (self.trace.square().mean(dim=0) * rho).sum()
        # Fused elementwise contraction avoids a separate small Tensile GEMV launch
        u = (self.trace * deltas.unsqueeze(1)).mean(dim=0)
        if extra_direct_g is not None:
            u = u + extra_direct_g.mean(dim=0)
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
        eff_scale = torch.maximum(z_rms, u_norm / delta_rms.clamp_min(1e-6))
        alpha_eff = eta / (torch.sqrt(sigma_bar_hat + 1e-12) * eff_scale + self.eps)

        step_vec = alpha_eff * (rho * u)
        flat_p.add_(step_vec)

        keep = (~done_mask).to(dtype=flat_p.dtype).unsqueeze(1)
        self.trace.mul_(keep)

        coherence = u_norm / (delta_rms * z_rms + 1e-12)
        return alpha_eff, torch.sqrt(step_vec.square().sum() + 1e-12), sigma_bar_hat, coherence


class FlatAdamW(nn.Module):
    """Single-tensor static-graph AdamW (1 fused kernel instead of 6+ per-param kernels)."""

    def __init__(self, total_params: int, lr: float, weight_decay: float,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        super().__init__()
        self.lr = float(lr)
        self.wd = float(weight_decay)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.register_buffer("m", torch.zeros(total_params, dtype=torch.float32))
        self.register_buffer("v", torch.zeros(total_params, dtype=torch.float32))
        self.register_buffer("t", torch.zeros((), dtype=torch.float32))

    def step(self, flat_p: nn.Parameter, grad: torch.Tensor):
        self.t.add_(1.0)
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        step_size = self.lr / bc1
        inv_sqrt_bc2 = torch.rsqrt(bc2)
        self.m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
        self.v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
        if self.wd > 0.0:
            flat_p.mul_(1.0 - self.lr * self.wd)
        delta = (self.m / (torch.sqrt(self.v) * inv_sqrt_bc2 + self.eps)) * (-step_size)
        flat_p.add_(delta)
        return torch.sqrt(delta.square().sum() + 1e-12)


class BatchedEpinet(nn.Module):
    """Vectorized K-head Randomized-Prior Action-Advantage Ensemble + Aleatoric Variance Head.

    - Frozen prior p_k and trainable f_k are evaluated in ONE 2K batched matmul (halves bmm launches).
    - All trainable f_k parameters live in ONE flat parameter vector for single-kernel AdamW.
    - 100% analytical no-grad forward and backward.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_heads: int,
        prior_scale: float,
        aleatoric_eps: float,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.prior_scale = float(prior_scale)
        self.aleatoric_eps = float(aleatoric_eps)

        # Frozen randomized priors p_k(s, a)
        pw1 = torch.empty(num_heads, in_dim, hidden_dim)
        pb1 = torch.zeros(num_heads, 1, hidden_dim)
        pw2 = torch.empty(num_heads, hidden_dim, hidden_dim)
        pb2 = torch.zeros(num_heads, 1, hidden_dim)
        pw3 = torch.empty(num_heads, hidden_dim, 1)
        pb3 = torch.zeros(num_heads, 1, 1)
        for k in range(num_heads):
            nn.init.orthogonal_(pw1[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(pw2[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(pw3[k], gain=1.0)
        self.register_buffer("pw1", pw1)
        self.register_buffer("pb1", pb1)
        self.register_buffer("pw2", pw2)
        self.register_buffer("pb2", pb2)
        self.register_buffer("pw3", pw3)
        self.register_buffer("pb3", pb3)

        # Trainable ensemble f_k packed into one flat parameter buffer
        self.epi_shapes = (
            (num_heads, in_dim, hidden_dim),
            (num_heads, 1, hidden_dim),
            (num_heads, hidden_dim, hidden_dim),
            (num_heads, 1, hidden_dim),
            (num_heads, hidden_dim, 1),
            (num_heads, 1, 1),
        )
        offsets = []
        off = 0
        for s in self.epi_shapes:
            sz = math.prod(s)
            offsets.append((off, off + sz))
            off += sz
        self.epi_offsets = tuple(offsets)
        self.epi_total_params = off
        self.flat_epi = nn.Parameter(torch.zeros(off))
        with torch.no_grad():
            fw1, _, fw2, _, _, _ = self.epi_views()
            for k in range(num_heads):
                nn.init.orthogonal_(fw1[k], gain=math.sqrt(2.0))
                nn.init.orthogonal_(fw2[k], gain=math.sqrt(2.0))

        # Separate aleatoric variance MLP (flat-packed)
        self.ale_mlp = FlatTraceMLP(in_dim, hidden_dim, 1, out_gain=0.0, out_bias=-2.2)

    def epi_views(self):
        fp = self.flat_epi
        return tuple(fp[a:b].view(s) for (a, b), s in zip(self.epi_offsets, self.epi_shapes))

    def predict_and_cache(self, sa: torch.Tensor):
        K = self.num_heads
        fw1, fb1, fw2, fb2, fw3, fb3 = self.epi_views()
        # Stack trainable [0:K] and frozen prior [K:2K] into ONE 2K batched forward!
        w1_all = torch.cat((fw1, self.pw1), dim=0)
        b1_all = torch.cat((fb1, self.pb1), dim=0)
        w2_all = torch.cat((fw2, self.pw2), dim=0)
        b2_all = torch.cat((fb2, self.pb2), dim=0)
        w3_all = torch.cat((fw3, self.pw3), dim=0)
        b3_all = torch.cat((fb3, self.pb3), dim=0)

        x_all = sa.unsqueeze(0).expand(2 * K, -1, -1)
        n1_all, rstd1_all = _ln_forward(torch.bmm(x_all, w1_all) + b1_all)
        h1_all, dact1_all = _silu_and_deriv(n1_all)
        n2_all, rstd2_all = _ln_forward(torch.bmm(h1_all, w2_all) + b2_all)
        h2_all, dact2_all = _silu_and_deriv(n2_all)
        y_all = (torch.bmm(h2_all, w3_all) + b3_all).squeeze(-1)

        f_out = y_all[:K]
        prior = y_all[K:]
        epi_cache = (
            x_all[:K],
            n1_all[:K], rstd1_all[:K], h1_all[:K], dact1_all[:K],
            n2_all[:K], rstd2_all[:K], h2_all[:K], dact2_all[:K],
        )
        a_heads = f_out + self.prior_scale * prior
        a_mean = a_heads.mean(dim=0)
        sigma_epi_sq = a_heads.var(dim=0, unbiased=True)

        raw_ale, ale_cache = self.ale_mlp.forward_cache(sa)
        raw_ale_1d = raw_ale.squeeze(-1)
        sigma_ale_sq = F.softplus(raw_ale_1d) + self.aleatoric_eps
        return a_heads, a_mean, sigma_epi_sq, sigma_ale_sq, raw_ale_1d, epi_cache, ale_cache

    def trainable_flat_grad(self, dy_kb: torch.Tensor, cache) -> torch.Tensor:
        _, _, fw2, _, fw3, _ = self.epi_views()
        x, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        dy = dy_kb.unsqueeze(-1)
        dfw3 = torch.bmm(h2.transpose(1, 2), dy).reshape(-1)
        dfb3 = dy.sum(dim=1, keepdim=True).reshape(-1)
        dh2 = torch.bmm(dy, fw3.transpose(1, 2))
        du2 = _ln_backward(dh2 * dact2, n2, rstd2)
        dfw2 = torch.bmm(h1.transpose(1, 2), du2).reshape(-1)
        dfb2 = du2.sum(dim=1, keepdim=True).reshape(-1)
        dh1 = torch.bmm(du2, fw2.transpose(1, 2))
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)
        dfw1 = torch.bmm(x.transpose(1, 2), du1).reshape(-1)
        dfb1 = du1.sum(dim=1, keepdim=True).reshape(-1)
        return torch.cat((dfw1, dfb1, dfw2, dfb2, dfw3, dfb3), dim=0)


def compute_knowledge_gradient_voi(
    a_mean: torch.Tensor,
    sigma_epi_sq: torch.Tensor,
    sigma_ale_sq: torch.Tensor,
    obs_eps: float,
):
    """Exact Gaussian Knowledge Gradient VoI and mutual-information IG."""
    tilde_sigma = sigma_epi_sq * torch.rsqrt(sigma_epi_sq + sigma_ale_sq + obs_eps)
    u = (-a_mean.abs() / (tilde_sigma + 1e-6)).clamp(min=-12.0, max=0.0)
    phi = INV_SQRT2PI * torch.exp(-0.5 * u.square())
    Phi = 0.5 * torch.erfc(-u * INV_SQRT2)
    kg_f = (u * Phi + phi).clamp_min(0.0)
    voi = tilde_sigma * kg_f
    ig = 0.5 * torch.log1p(sigma_epi_sq / (sigma_ale_sq + obs_eps))
    return voi, ig, tilde_sigma


def beta_params_from_raw(raw: torch.Tensor):
    alpha_raw, beta_raw = raw.chunk(2, dim=-1)
    alpha = 1.0 + F.softplus(alpha_raw)
    beta = 1.0 + F.softplus(beta_raw)
    return alpha, beta, alpha_raw, beta_raw


def beta_logprob_and_entropy_grads(
    raw: torch.Tensor, native: torch.Tensor, ent_coef: float
):
    """Exact analytical d(log pi)/d(raw), d(H)/d(raw), and scalar entropy (B,)."""
    alpha, beta, alpha_raw, beta_raw = beta_params_from_raw(raw)
    ab = alpha + beta
    psi_a = torch.digamma(alpha)
    psi_b = torch.digamma(beta)
    psi_ab = torch.digamma(ab)

    u = native.clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
    dlogp_da = torch.log(u) + psi_ab - psi_a
    dlogp_db = torch.log1p(-u) + psi_ab - psi_b

    sig_a = torch.sigmoid(alpha_raw)
    sig_b = torch.sigmoid(beta_raw)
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


class SBOPOAgent(nn.Module):
    """De novo Streaming Bayes-Optimal Policy Optimization Agent."""

    def __init__(self, obs_dim: int, act_dim: int, args: Args):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.args = args

        self.actor = FlatTraceMLP(obs_dim, args.hidden_dim, 2 * act_dim, out_gain=args.actor_head_init_std)
        self.critic_r = FlatTraceMLP(obs_dim, args.hidden_dim, 1, out_gain=1.0)
        self.use_voi = args.voi_mode != "none"
        if self.use_voi:
            self.critic_voi = FlatTraceMLP(obs_dim, args.hidden_dim, 1, out_gain=0.1)
            self.epinet = BatchedEpinet(
                obs_dim + act_dim,
                args.epinet_hidden,
                args.epinet_heads,
                args.epinet_prior_scale,
                args.aleatoric_eps,
            )
        else:
            self.critic_voi = None
            self.epinet = None

        gl_r = args.gamma * args.trace_lambda
        gl_voi = args.voi_gamma * args.trace_lambda
        self.actor_opt = FlatIntentionalTraceOptimizer(
            self.actor.total_params, args.num_envs, gl_r, args.rms_beta
        )
        self.critic_r_opt = FlatIntentionalTraceOptimizer(
            self.critic_r.total_params, args.num_envs, gl_r, args.rms_beta
        )
        if self.use_voi:
            self.critic_voi_opt = FlatIntentionalTraceOptimizer(
                self.critic_voi.total_params, args.num_envs, gl_voi, args.rms_beta
            )
        else:
            self.critic_voi_opt = None

        self.register_buffer("td_r_msq", torch.ones((), dtype=torch.float32))
        self.register_buffer("td_r_count", torch.zeros((), dtype=torch.float32))


def make_streaming_step_fn(agent: SBOPOAgent, epi_opt: FlatAdamW | None, ale_opt: FlatAdamW | None, args: Args):
    """Build a 100% autograd-free static streaming update + next-logits function."""
    obs_dim = agent.obs_dim
    act_dim = agent.act_dim
    inv_b = 1.0 / float(args.num_envs)

    @torch.no_grad()
    def streaming_step(
        cur_obs: torch.Tensor,
        dev_pack: torch.Tensor,
        sched: torch.Tensor,
        metrics_accum: torch.Tensor,
        next_logits_out: torch.Tensor,
    ):
        boot_obs = dev_pack[:, :obs_dim]
        next_obs = dev_pack[:, obs_dim : 2 * obs_dim]
        native_act = dev_pack[:, 2 * obs_dim : 2 * obs_dim + act_dim]
        reward = dev_pack[:, 2 * obs_dim + act_dim]
        terminated = dev_pack[:, 2 * obs_dim + act_dim + 1] > 0.5
        truncated = dev_pack[:, 2 * obs_dim + act_dim + 2] > 0.5
        eta_actor_t = sched[0]
        eta_critic_t = sched[1]
        alpha_tau_t = sched[2]

        done = terminated | truncated
        not_term = (~terminated).to(dtype=torch.float32)

        # 1. Exploitation critic V_R(s) + V_R(boot) in ONE batched (2B, obs_dim) pass
        v_r_raw, v_r_next_raw, cache_vr = agent.critic_r.forward_pair_cache(cur_obs, boot_obs)
        v_r = v_r_raw.squeeze(-1)
        v_r_next = v_r_next_raw.squeeze(-1)
        delta_r = reward + args.gamma * not_term * v_r_next - v_r

        # Online TD-error RMS normalizer (bias-corrected EMA)
        agent.td_r_count.add_(1.0)
        bc_td = 1.0 - args.td_rms_beta ** agent.td_r_count
        agent.td_r_msq.mul_(args.td_rms_beta).add_(delta_r.square().mean(), alpha=1.0 - args.td_rms_beta)
        td_r_rms = torch.sqrt(agent.td_r_msq / bc_td).clamp_min(args.td_rms_floor)
        delta_r_norm = (delta_r / td_r_rms).clamp(-args.td_clip, args.td_clip)

        # Update V_R via exact per-env TD(lambda) traces + Intentional step control
        vr_grads = agent.critic_r.per_sample_unit_scalar_flat_grad(cache_vr)
        vr_alpha, vr_step_l2, vr_sigma, vr_coh = agent.critic_r_opt.step(
            agent.critic_r.flat_p, vr_grads, delta_r, done, eta_critic_t
        )

        # 2. Epistemic Belief State b_t -> VoI_t -> V_VoI(s) -> immediate belief update b_t -> b_{t+1}
        if agent.use_voi:
            sa = torch.cat((cur_obs, 2.0 * native_act - 1.0), dim=-1)
            a_heads, a_mean, sigma_epi_sq, sigma_ale_sq, raw_ale_1d, epi_cache, ale_cache = (
                agent.epinet.predict_and_cache(sa)
            )
            voi_kg, ig_val, tilde_sigma = compute_knowledge_gradient_voi(
                a_mean, sigma_epi_sq, sigma_ale_sq, args.voi_obs_eps
            )
            voi_reward = voi_kg if args.voi_mode == "kg" else ig_val

            v_voi_raw, v_voi_next_raw, cache_vvoi = agent.critic_voi.forward_pair_cache(cur_obs, boot_obs)
            v_voi = v_voi_raw.squeeze(-1)
            v_voi_next = v_voi_next_raw.squeeze(-1)
            delta_voi = voi_reward + args.voi_gamma * not_term * v_voi_next - v_voi

            vvoi_grads = agent.critic_voi.per_sample_unit_scalar_flat_grad(cache_vvoi)
            agent.critic_voi_opt.step(
                agent.critic_voi.flat_p, vvoi_grads, delta_voi, done, eta_critic_t
            )

            # Combined BAMDP advantage: exploitation + budget-weighted directed exploration
            actor_adv = delta_r_norm + alpha_tau_t * delta_voi.clamp(-args.td_clip, args.td_clip)

            # Immediate streaming belief update b_t -> b_{t+1} (100% analytical!)
            if args.epinet_obs_noise:
                noise_std = torch.sqrt(sigma_ale_sq.clamp(max=1.0))
                target_heads = delta_r_norm.unsqueeze(0) + torch.randn_like(a_heads) * noise_std.unsqueeze(0)
            else:
                target_heads = delta_r_norm.unsqueeze(0).expand_as(a_heads)
            dy_epi = (a_heads - target_heads) * inv_b
            epi_grad = agent.epinet.trainable_flat_grad(dy_epi, epi_cache)
            belief_step_l2 = epi_opt.step(agent.epinet.flat_epi, epi_grad)

            # Exact Gaussian marginal NLL gradient for aleatoric variance head
            total_var = sigma_epi_sq + sigma_ale_sq
            sq_err = (delta_r_norm - a_mean).square()
            dL_dsale = 0.5 * inv_b * (total_var - sq_err) / (total_var.square() + 1e-12)
            draw_ale = (dL_dsale * torch.sigmoid(raw_ale_1d)).unsqueeze(-1)
            ale_grad = agent.epinet.ale_mlp.batch_flat_grad(draw_ale, ale_cache)
            ale_opt.step(agent.epinet.ale_mlp.flat_p, ale_grad)
            epinet_mse = sq_err.mean()
        else:
            actor_adv = delta_r_norm
            zero = torch.zeros((), device=cur_obs.device, dtype=torch.float32)
            sigma_epi_sq = zero
            sigma_ale_sq = zero
            tilde_sigma = zero
            voi_kg = zero
            ig_val = zero
            v_voi = zero
            delta_voi = zero
            epinet_mse = zero
            belief_step_l2 = zero

        # 3. Actor exact per-env TD(lambda) trace + Intentional step control
        raw_act, cache_act = agent.actor.forward_cache(cur_obs)
        dlogp_draw, dent_draw, entropy, alpha_p, beta_p = beta_logprob_and_entropy_grads(
            raw_act, native_act, args.ent_coef
        )
        act_grads = agent.actor.per_sample_flat_grad(dlogp_draw, cache_act)
        extra_ent = agent.actor.per_sample_flat_grad(dent_draw, cache_act) if dent_draw is not None else None
        act_alpha, act_step_l2, act_sigma, act_coh = agent.actor_opt.step(
            agent.actor.flat_p,
            act_grads,
            actor_adv,
            done,
            eta_actor_t,
            extra_direct_g=extra_ent,
        )

        # 4. Compute NEXT step's policy logits using freshly updated weights and advance cur_obs in-place
        next_logits_out.copy_(agent.actor.forward_only(next_obs))
        cur_obs.copy_(next_obs)

        # 5. Accumulate diagnostics in-place (zero host syncs!)
        step_metrics = torch.stack((
            v_r.mean(),
            delta_r.mean(),
            td_r_rms,
            vr_alpha,
            vr_step_l2,
            vr_coh,
            act_alpha,
            act_step_l2,
            act_coh,
            entropy.mean(),
            alpha_p.mean(),
            beta_p.mean(),
            torch.sqrt(sigma_epi_sq.mean() + 1e-12) if agent.use_voi else sigma_epi_sq,
            torch.sqrt(sigma_ale_sq.mean() + 1e-12) if agent.use_voi else sigma_ale_sq,
            tilde_sigma.mean() if agent.use_voi else tilde_sigma,
            voi_kg.mean() if agent.use_voi else voi_kg,
            ig_val.mean() if agent.use_voi else ig_val,
            v_voi.mean() if agent.use_voi else v_voi,
            delta_voi.square().mean().sqrt() if agent.use_voi else delta_voi,
            epinet_mse,
            belief_step_l2,
        ))
        metrics_accum.add_(step_metrics)

    return streaming_step


METRIC_NAMES = (
    "critic/V_R_mean",
    "td/delta_R_mean",
    "td/delta_R_rms",
    "critic/alpha_eff",
    "critic/step_l2",
    "critic/coherence",
    "actor/alpha_eff",
    "actor/step_l2",
    "actor/coherence",
    "policy/entropy",
    "policy/alpha_mean",
    "policy/beta_mean",
    "bayes/sigma_epi",
    "bayes/sigma_ale",
    "bayes/tilde_sigma",
    "bayes/voi_kg",
    "bayes/info_gain",
    "bayes/V_VoI_mean",
    "bayes/delta_VoI_rms",
    "bayes/epinet_mse",
    "bayes/belief_step_l2",
)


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

        agent = SBOPOAgent(obs_dim, act_dim, args).to(device)
        if agent.use_voi:
            epi_opt = FlatAdamW(agent.epinet.epi_total_params, args.epinet_lr, args.epinet_prior_wd).to(device)
            ale_opt = FlatAdamW(agent.epinet.ale_mlp.total_params, args.epinet_lr, 0.0).to(device)
        else:
            epi_opt = None
            ale_opt = None

        step_fn = make_streaming_step_fn(agent, epi_opt, ale_opt, args)
        if args.compile:
            step_fn = graph_compile(step_fn)

        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, act_dim, action_low, action_high)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)

        # Single packed pinned host->device buffer + static device buffers for CUDA/HIP graph replay
        pack_width = 2 * obs_dim + act_dim + 3
        host_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, pin_memory=True)
        host_pack_np = host_pack.numpy()
        dev_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, device=device)

        host_sched = torch.zeros(3, dtype=torch.float32, pin_memory=True)
        host_sched_np = host_sched.numpy()
        dev_sched = torch.zeros(3, dtype=torch.float32, device=device)

        host_logits = torch.zeros((args.num_envs, 2 * act_dim), dtype=torch.float32, pin_memory=True)
        host_logits_np = host_logits.numpy()
        dev_logits = torch.zeros((args.num_envs, 2 * act_dim), dtype=torch.float32, device=device)

        cur_obs_gpu = torch.zeros((args.num_envs, obs_dim), dtype=torch.float32, device=device)
        metrics_accum = torch.zeros(len(METRIC_NAMES), dtype=torch.float32, device=device)

        def _graph_body():
            dev_pack.copy_(host_pack, non_blocking=True)
            dev_sched.copy_(host_sched, non_blocking=True)
            step_fn(cur_obs_gpu, dev_pack, dev_sched, metrics_accum, dev_logits)
            host_logits.copy_(dev_logits, non_blocking=True)

        # Capture H2D + full compiled streaming update + D2H into ONE private-stream CUDA/HIP graph,
        # restoring initial weights/optimizer/RNG state cleanly after warmup+capture!
        cuda_graph = None
        step_done_event = torch.cuda.Event()
        if args.cuda_graph:
            init_agent_state = {k: v.clone() for k, v in agent.state_dict().items()}
            init_epi_state = {k: v.clone() for k, v in epi_opt.state_dict().items()} if epi_opt is not None else None
            init_ale_state = {k: v.clone() for k, v in ale_opt.state_dict().items()} if ale_opt is not None else None
            init_rng = torch.cuda.get_rng_state(device)

            host_pack[:, 2 * obs_dim : 2 * obs_dim + act_dim].fill_(0.5)
            host_sched_np[:] = (args.eta_actor, args.eta_critic, args.voi_alpha)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(4):
                    _graph_body()
            stream.synchronize()
            cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph, stream=stream):
                _graph_body()
            stream.synchronize()
            torch.cuda.current_stream(device).wait_stream(stream)

            # Restore pristine initial state before actual training starts
            agent.load_state_dict(init_agent_state)
            if epi_opt is not None:
                epi_opt.load_state_dict(init_epi_state)
            if ale_opt is not None:
                ale_opt.load_state_dict(init_ale_state)
            metrics_accum.zero_()
            torch.cuda.set_rng_state(init_rng, device)

        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(obs_np):
            with torch.no_grad():
                logits_np = agent.actor.forward_only(
                    torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                ).cpu().numpy()
            _, act_np = sample_actions(logits_np, sampler)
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
        torch.cuda.synchronize()

        accum_count = 0
        interval_start, interval_step = time.perf_counter(), global_step

        s_boot = slice(0, obs_dim)
        s_next = slice(obs_dim, 2 * obs_dim)
        s_nat = slice(2 * obs_dim, 2 * obs_dim + act_dim)
        i_rew = 2 * obs_dim + act_dim
        i_term = i_rew + 1
        i_trunc = i_rew + 2

        for step in range(1, num_steps_total + 1):
            with timer.span("rollout", use_cuda=False):
                native_np, env_action_np = sample_actions(host_logits_np, sampler)
                host_pack_np[:, s_nat] = native_np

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
                eta_scale = tau_frac if args.anneal_eta else 1.0
                host_sched_np[0] = args.eta_actor * eta_scale
                host_sched_np[1] = args.eta_critic * eta_scale
                host_sched_np[2] = args.voi_alpha * (tau_frac ** args.voi_budget_power)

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
                if cuda_graph is not None:
                    cuda_graph.replay()
                else:
                    _graph_body()
                step_done_event.record()
                step_done_event.synchronize()
                accum_count += 1

            if step == 1 or step % args.log_interval == 0 or step == num_steps_total:
                avg_metrics = (metrics_accum / max(accum_count, 1)).cpu().numpy()
                metrics_accum.zero_()
                accum_count = 0
                if not np.isfinite(avg_metrics).all():
                    bad = [n for n, v in zip(METRIC_NAMES, avg_metrics) if not np.isfinite(v)]
                    raise FloatingPointError(f"nonfinite SBOPO metrics at step {global_step}: {bad}")
                for name, val in zip(METRIC_NAMES, avg_metrics):
                    writer.add_scalar(name, float(val), global_step)
                alpha_now = float(host_sched_np[2])
                writer.add_scalar("bayes/alpha_tau", alpha_now, global_step)
                writer.add_scalar("bayes/V_RTG_gap", alpha_now * float(avg_metrics[17]), global_step)
                writer.add_scalar("charts/eta_actor", float(host_sched_np[0]), global_step)
                writer.add_scalar("charts/eta_critic", float(host_sched_np[1]), global_step)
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
                        f"V_R={avg_metrics[0]:.2f} V_VoI={avg_metrics[17]:.3f} "
                        f"sig_epi={avg_metrics[12]:.3f} sig_ale={avg_metrics[13]:.3f} "
                        f"ent={avg_metrics[9]:.2f}"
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
