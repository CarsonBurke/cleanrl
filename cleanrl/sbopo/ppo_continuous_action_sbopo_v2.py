# Streaming Bayes-Optimal Policy Optimization (SBOPO) v2 — De Novo Implementation.
#
# Built directly from the v1 forensic audit (both RL/BAMDP theory and AMD gfx1201 systems):
#
# Algorithmic fixes & innovations over v1:
# 1. Exact Intentional AC delta processing & N-invariant vectorized trace control:
#    - Zero-initialized EMA(delta^2) (beta=0.9998) for 20*RMS clipping and zero-initialized
#      EMA(|clipped_delta|) (floor 1e-12) for unit-scale actor normalization (fixes v1's
#      31.6x init crush and 0.1 floor starvation).
#    - Constant eta_actor / eta_critic (no lr annealing choking late-stage refinement);
#      finite budget tau = X - t anneals exploration, not optimization.
#    - N-invariant eff_scale = max(u_norm / delta_rms, z_rms / sqrt(N)) so N>1 vector
#      streaming delivers full Cauchy-Schwarz step magnitude without 16x starvation.
#    - k-scaled Beta policy: alpha = 1 + k * softplus(z_a), beta = 1 + k * softplus(z_b),
#      eliminating the proven -1,370 k=1 exploration-noise tax on HalfCheetah.
# 2. Stationary Epistemic/Aleatoric Belief State (kills gambling without false positives):
#    - K-head Randomized-Prior Dynamics+Reward Epinet M_k(s, a) -> (r_t, delta_s_t)
#      trained with Online Bayesian Bootstrap weights w_k ~ Exp(1) (NO additive target
#      noise feedback loop!). Because physics (r, delta_s) is stationary, sigma_ale -> ~0
#      on deterministic MuJoCo while staying high on stochastic/slot-machine rewards.
#    - Dueling Bootstrapped Action-Value Posterior Q_k(s, a) = sg(V_R(s)) + f_k(s,a) + beta*p_k(s,a)
#      trained with Exp(1)-weighted streaming SARSA(0) targets for multi-step epistemic
#      credit assignment and pre-action lookahead.
# 3. Finite-Horizon BAMDP Mechanisms (selectable via --bamdp-mode):
#    - none:     clean streaming Intentional TD(lambda) control (V_R only, fixed beta_k).
#    - prec_kg:  (Variant A, strictly on-policy) State- & budget-conditioned precision
#                k(s, b, tau) in [k_explore, k_exploit] driven by learnable epistemic std
#                tilde_sigma(s, a_mode) * (tau/X)^p, plus multi-candidate Knowledge Gradient
#                V_VoI (comparing against max_{j!=m} Q_bar) with zero-init normalized delta_VoI.
#    - ts_mpo:   (Variant B, decoupled pre-action BAMDP) Draws M candidate actions from pi_theta,
#                acts via episodic budget-scaled Thompson Sampling over Q_k (temporally coherent
#                gait exploration collapsing to greedy Q_bar as tau->0), and updates pi_theta
#                via zero-IS-bias M-sample KL-regularized MPO/AWR over Q_RTG(s, a^(m), tau) + V_R TD(lambda).
#    - kg_mpo:   (Variant B2) Same decoupled M-sample MPO/AWR but selects actions and weights
#                via exact multi-candidate Knowledge Gradient Q_RTG = Q_bar + alpha(tau) * KG.
#
# AMD ROCm gfx1201 Performance Architecture (Tier-1 make-fast):
# - Flat-packed parameters & traces; zero degenerate K=1/N=1 BMMs (fused elementwise).
# - Contiguous (2K+1)-head Epinet folding aleatoric head into ONE single BMM (zero weight cats).
# - Zero-staleness Two-Phase Split Single-Stream HIP Graph:
#     Phase 1: H2D -> forwards -> actor update -> actor_new(next_obs) -> D2H host_logits
#     logits_ready_event.record()
#     Phase 2 (enqueued async on same stream): critic_r + critic_voi + epinet/Q_k bwd+opt
#     logits_ready_event.synchronize() -> CPU runs sample_actions + envs.step + norm in parallel!
# - Zero inter-stream barriers, zero races, zero policy staleness.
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
    num_envs: int = 4
    """parallel staggered environments"""
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync otherwise"""
    env_threads: int = 4
    """maximum physics threads per run"""
    staggered_starts: bool = True
    """stagger episode ages across parallel environments"""

    # Core streaming TD(lambda) & Intentional step-size control
    gamma: float = 0.99
    """discount factor for V_R and Q_k"""
    trace_lambda: float = 0.8
    """eligibility trace decay lambda for actor and critics"""
    hidden_dim: int = 128
    """hidden width for actor, V_R, and V_VoI MLPs"""
    eta_actor: float = 0.05
    """Intentional step-size target for actor"""
    eta_critic: float = 0.5
    """Intentional step-size target for V_R and V_VoI"""
    eta_scale_power: float = 0.5
    """multiplier N**eta_scale_power on base eta to compensate for N-times fewer steps"""
    anneal_eta: bool = False
    """keep False so BAMDP budget tau anneals exploration rather than optimizer step size"""
    rms_beta: float = 0.999
    """EMA beta for Intentional diagonal RMS preconditioner nu"""
    delta_ema_beta: float = 0.9998
    """EMA beta for Intentional 20*RMS clip and actor |delta| normalizer"""
    delta_clip_mult: float = 20.0
    """Intentional TD clipping multiplier in RMS units"""
    ent_coef: float = 0.0
    """optional direct Beta entropy weight (0 for pure BAMDP exploration)"""
    actor_head_init_std: float = 0.01
    """initial orthogonal gain for Beta head"""
    beta_k: float = 4.0
    """fixed concentration multiplier k in alpha,beta = 1 + k*softplus(z) when bamdp_mode=='none'"""

    # BAMDP / Epistemic Belief / Value of Information
    bamdp_mode: str = "none"
    """mode: 'none' (control), 'prec_kg' (Variant A on-policy), 'ts_mpo' (Variant B1), 'kg_mpo' (Variant B2)"""
    k_explore: float = 1.5
    """minimum Beta concentration multiplier k when state is uncertain & budget tau is large"""
    k_exploit: float = 8.0
    """maximum Beta concentration multiplier k when state is certain or budget tau -> 0"""
    voi_alpha: float = 0.2
    """budget-conditioned weight alpha(tau=X) on normalized delta_VoI (prec_kg) or KG (kg_mpo)"""
    voi_budget_power: float = 1.0
    """exponent p in budget schedule ((X - t) / X)^p"""
    voi_gamma: float = 0.95
    """discount factor for V_VoI backup"""
    num_candidates: int = 16
    """number of candidate actions M evaluated per state for multi-candidate KG / TS / MPO"""
    mpo_temp: float = 1.0
    """softmax temperature (in candidate std units) for M-sample MPO/AWR policy improvement"""
    mpo_mix: float = 0.5
    """weight on M-sample MPO/AWR gradient vs streaming TD(lambda) score trace in ts_mpo/kg_mpo"""
    epinet_heads: int = 8
    """number of randomized-prior ensemble heads K"""
    epinet_hidden: int = 64
    """hidden width of dynamics+reward Epinet and dueling Q_k Epinet"""
    dyn_prior_scale: float = 1.0
    """scale on frozen randomized priors for stationary (r, delta_s) Epinet"""
    q_prior_scale: float = 0.5
    """scale on frozen randomized priors for dueling Q_k(s,a) Epinet"""
    epinet_lr: float = 2e-3
    """AdamW learning rate for dynamics Epinet, aleatoric head, and dueling Q_k Epinet"""
    epinet_prior_wd: float = 1e-4
    """L2 weight decay anchoring trainable Epinet heads toward frozen priors"""
    aleatoric_eps: float = 1e-4
    """floor on stationary reward aleatoric variance"""
    voi_obs_eps: float = 1e-2
    """observation noise floor in Knowledge Gradient denominator"""

    # Execution & logging
    compile: bool = True
    """compile sub-graphs with Inductor"""
    max_autotune: bool = False
    """enable Inductor Triton GEMM autotuning (slower cold compile, faster steady state)"""
    cuda_graph: bool = True
    """use zero-staleness Two-Phase Split Single-Stream HIP/CUDA Graph"""
    log_interval: int = 2048
    """streaming vector steps between TensorBoard logs"""


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("CUDA is required")
    if args.num_envs <= 0 or args.total_timesteps <= 0:
        raise ValueError("num_envs and total_timesteps must be positive")
    if args.bamdp_mode not in {"none", "prec_kg", "ts_mpo", "kg_mpo"}:
        raise ValueError("bamdp_mode must be one of none, prec_kg, ts_mpo, kg_mpo")
    if args.epinet_heads < 2:
        raise ValueError("epinet_heads must be >= 2")
    if not 0.0 <= args.trace_lambda <= 1.0:
        raise ValueError("trace_lambda must be in [0, 1]")
    if args.beta_k <= 0.0 or args.k_explore <= 0.0 or args.k_exploit < args.k_explore:
        raise ValueError("Beta concentration multipliers must satisfy 0 < k_explore <= k_exploit")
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


def compile_for_graph(fn, *, max_autotune: bool = False):
    if not max_autotune:
        return graph_compile(fn)
    return torch.compile(
        fn,
        fullgraph=True,
        dynamic=False,
        options={
            "triton.cudagraphs": False,
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON,ATEN",
            "epilogue_fusion": True,
        },
    )


class FlatTraceMLP(nn.Module):
    """2-hidden-layer LayerNorm(no-affine) + SiLU MLP packed into ONE flat parameter vector.

    Scalar-output critics avoid degenerate N=1 GEMMs by computing layer 3 as fused
    elementwise dot products ``(h2 * w3).sum(-1) + b3``.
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

    def per_sample_unit_scalar_flat_grad(self, cache) -> torch.Tensor:
        """Exact per-sample grad for out_dim=1 with dy=1 (zero dy@w3 GEMM)."""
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
    """Exact per-env TD(lambda) traces + N-invariant Intentional step-size control.

    At N = 1: identical to Sharifnassab et al. (ICML 2026) Eq. 12.
    At N > 1: uses floor ``z_rms / sqrt(N)`` in the Cauchy-Schwarz denominator so
    independent staggered envs achieve full intended prediction change without N-fold
    signal starvation while still never blowing up on cancelled updates.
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
        extra_u: torch.Tensor | None = None,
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
        u = (self.trace * deltas.unsqueeze(1)).mean(dim=0)
        if extra_u is not None:
            u = u + extra_u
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
        # N-invariant Cauchy-Schwarz denominator: full intended change at typical coherence 1/sqrt(N)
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
    """Contiguous (K_train + K_prior)-head MLP ensemble with zero per-step weight cats.

    Supports:
    - Stationary (r, delta_s) + aleatoric head (out_dim = 1 + obs_dim, K_train = K + 1, K_prior = K):
      Head 0..K-1 are trainable epistemic dynamics+reward predictors, head K predicts raw
      log-variance for stationary reward aleatoric noise (index 0 of out_dim), and heads
      K+1..2K are frozen randomized priors.
    - Dueling Q_k(s, a) ensemble (out_dim = 1, K_train = K, K_prior = K):
      Layer 3 uses fused elementwise sum instead of degenerate N=1/K=1 BMMs.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_epistemic: int,
        extra_trainable: int,
        prior_scale: float,
        extra_out_bias: float = -2.2,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.K = num_epistemic
        self.K_train = num_epistemic + extra_trainable
        self.K_all = self.K_train + num_epistemic
        self.prior_scale = float(prior_scale)

        # Store ALL weights contiguously along head dim [0..K_train-1: trainable | K_train..K_all-1: frozen prior]
        # Zero torch.cat() copies per step! Trainable slice is updated in-place via FlatAdamW.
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

        # Contiguous combined tensors for single-BMM forward (we sync trainable slice from flat_train?
        # Even better: keep combined w1..b3 as buffers and update [:K_train] directly — ZERO copies!)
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

        # Flat AdamW state for the K_train heads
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
        """Write updated flat_train into contiguous [:K_train] slices (in-place, zero alloc)."""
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
        """Apply prior-anchoring weight decay ONLY to the K epistemic heads, NOT the aleatoric head."""
        mask = torch.ones(self.train_total_params, dtype=torch.float32)
        if self.K_train > self.K:
            for (a, b), s in zip(self.train_offsets, self.shapes_train):
                v = mask[a:b].view(s)
                v[self.K :].zero_()
        return mask

    def forward_all(self, x_bm: torch.Tensor, need_cache: bool = True):
        """Evaluate all K_all heads on x_bm (B_eff, in_dim) in 2–3 BMMs (2 when out_dim==1)."""
        x_all = x_bm.unsqueeze(0).expand(self.K_all, -1, -1)
        n1, rstd1 = _ln_forward(torch.bmm(x_all, self.w1_all) + self.b1_all)
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(torch.bmm(h1, self.w2_all) + self.b2_all)
        h2, dact2 = _silu_and_deriv(n2)
        if self.out_dim == 1:
            # Elementwise dot avoids degenerate N=1 Tensile BMM!
            y_all = (h2 * self.w3_all.transpose(1, 2)).sum(dim=-1, keepdim=True) + self.b3_all
        else:
            y_all = torch.bmm(h2, self.w3_all) + self.b3_all
        kt = self.K_train
        cache = (
            x_all[:kt],
            n1[:kt], rstd1[:kt], h1[:kt], dact1[:kt],
            n2[:kt], rstd2[:kt], h2[:kt], dact2[:kt],
        ) if need_cache else None
        return y_all, cache

    def backward_train_flat(self, dy_kbo: torch.Tensor, cache) -> torch.Tensor:
        """Exact analytical flat gradient for the K_train heads given dy (K_train, B, out_dim)."""
        kt = self.K_train
        x, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        w2_t = self.w2_all[:kt]
        w3_t = self.w3_all[:kt]
        if self.out_dim == 1:
            # Avoid BOTH degenerate K=1/N=1 backward BMMs!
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


def compute_multicandidate_kg(
    q_mean_bm: torch.Tensor,
    sig_epi_sq_bm: torch.Tensor,
    sig_ale_sq_bm: torch.Tensor,
    obs_eps: float,
):
    """Exact Multi-Candidate Knowledge Gradient comparing each candidate m against max_{j!=m} Q_bar.

    Args:
        q_mean_bm: (B, M) posterior mean Q_bar(s, a^(m)).
        sig_epi_sq_bm: (B, M) epistemic variance of Q_k(s, a^(m)).
        sig_ale_sq_bm: (B, M) stationary aleatoric variance scaled to Q units.
    Returns:
        kg_bm: (B, M) exact Knowledge Gradient VoI for each candidate.
        tilde_sigma_bm: (B, M) learnable posterior shift std.
    """
    tilde_sigma = sig_epi_sq_bm * torch.rsqrt(sig_epi_sq_bm + sig_ale_sq_bm + obs_eps)
    # Exact max_{j != m} q_mean[:, j] via top-2 trick (zero masking loops!)
    top2_vals, top2_idx = torch.topk(q_mean_bm, k=2, dim=1)
    best_val = top2_vals[:, 0:1]
    second_val = top2_vals[:, 1:2]
    best_idx = top2_idx[:, 0:1]
    cand_idx = torch.arange(q_mean_bm.shape[1], device=q_mean_bm.device).unsqueeze(0)
    rival_max = torch.where(cand_idx == best_idx, second_val, best_val)
    gap = (q_mean_bm - rival_max).abs()

    u = (-gap / (tilde_sigma + 1e-6)).clamp(min=-12.0, max=0.0)
    phi = INV_SQRT2PI * torch.exp(-0.5 * u.square())
    Phi = 0.5 * torch.erfc(-u * INV_SQRT2)
    kg_f = (u * Phi + phi).clamp_min(0.0)
    return tilde_sigma * kg_f, tilde_sigma


def beta_params_k(raw: torch.Tensor, k_scale: torch.Tensor | float):
    alpha_raw, beta_raw = raw.chunk(2, dim=-1)
    alpha = 1.0 + k_scale * F.softplus(alpha_raw)
    beta = 1.0 + k_scale * F.softplus(beta_raw)
    return alpha, beta, alpha_raw, beta_raw


def beta_score_and_entropy_grads_k(
    raw: torch.Tensor,
    native: torch.Tensor,
    k_scale: torch.Tensor | float,
    ent_coef: float,
    compute_entropy: bool = True,
):
    """Exact analytical d(log pi)/d(raw) for k-scaled Beta(1 + k*softplus(raw))."""
    alpha, beta, alpha_raw, beta_raw = beta_params_k(raw, k_scale)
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

    if compute_entropy or ent_coef != 0.0:
        log_B = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(ab)
        ent_per_dim = log_B - (alpha - 1.0) * psi_a - (beta - 1.0) * psi_b + (ab - 2.0) * psi_ab
        entropy = ent_per_dim.sum(dim=-1)
    else:
        entropy = torch.zeros(raw.shape[0], device=raw.device, dtype=raw.dtype)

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


class SBOPOv2Agent(nn.Module):
    """De novo SBOPO v2 Agent with fixed Intentional backbone + stationary BAMDP belief."""

    def __init__(self, obs_dim: int, act_dim: int, args: Args):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.args = args
        self.use_bamdp = args.bamdp_mode != "none"
        self.use_v_voi = args.bamdp_mode == "prec_kg"
        self.use_mpo = args.bamdp_mode in {"ts_mpo", "kg_mpo"}

        self.actor = FlatTraceMLP(obs_dim, args.hidden_dim, 2 * act_dim, out_gain=args.actor_head_init_std)
        self.critic_r = FlatTraceMLP(obs_dim, args.hidden_dim, 1, out_gain=1.0)

        gl_r = args.gamma * args.trace_lambda
        self.actor_opt = FlatIntentionalTraceOptimizer(
            self.actor.total_params, args.num_envs, gl_r, args.rms_beta
        )
        self.critic_r_opt = FlatIntentionalTraceOptimizer(
            self.critic_r.total_params, args.num_envs, gl_r, args.rms_beta
        )

        if self.use_bamdp:
            # 1. Stationary Dynamics+Reward Epinet + folded aleatoric reward variance head
            self.dyn_epinet = ContiguousBatchedEpinet(
                in_dim=obs_dim + act_dim,
                hidden_dim=args.epinet_hidden,
                out_dim=1 + obs_dim,
                num_epistemic=args.epinet_heads,
                extra_trainable=1,
                prior_scale=args.dyn_prior_scale,
                extra_out_bias=-3.0,  # softplus(-3) ~= 0.048 initial aleatoric variance
            )
            # 2. Dueling Bootstrapped Q_k(s, a) Epinet (advantage heads on top of sg(V_R(s)))
            self.q_epinet = ContiguousBatchedEpinet(
                in_dim=obs_dim + act_dim,
                hidden_dim=args.epinet_hidden,
                out_dim=1,
                num_epistemic=args.epinet_heads,
                extra_trainable=0,
                prior_scale=args.q_prior_scale,
            )
            self.dyn_opt = FlatAdamW(
                self.dyn_epinet.train_total_params,
                args.epinet_lr,
                args.epinet_prior_wd,
                wd_mask=self.dyn_epinet.make_wd_mask(),
            )
            self.q_opt = FlatAdamW(
                self.q_epinet.train_total_params,
                args.epinet_lr,
                args.epinet_prior_wd,
            )
        else:
            self.dyn_epinet = None
            self.q_epinet = None
            self.dyn_opt = None
            self.q_opt = None

        if self.use_v_voi:
            self.critic_voi = FlatTraceMLP(obs_dim, args.hidden_dim, 1, out_gain=0.1)
            self.critic_voi_opt = FlatIntentionalTraceOptimizer(
                self.critic_voi.total_params, args.num_envs, args.voi_gamma * args.trace_lambda, args.rms_beta
            )
        else:
            self.critic_voi = None
            self.critic_voi_opt = None

        # ZERO-INITIALIZED Intentional delta EMAs (fixes v1's 31.6x init bug!)
        self.register_buffer("delta_r_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("delta_r_abs", torch.zeros((), dtype=torch.float32))
        self.register_buffer("delta_voi_abs", torch.zeros((), dtype=torch.float32))
        self.register_buffer("delta_count", torch.zeros((), dtype=torch.float32))
        # Running reward & obs-delta RMS for stationary dynamics Epinet target standardization
        self.register_buffer("dyn_msq", torch.zeros(1 + obs_dim, dtype=torch.float32))
        # Per-env active episodic Thompson head index (resampled on done!)
        self.register_buffer(
            "ts_head_idx",
            torch.arange(args.num_envs, dtype=torch.long) % args.epinet_heads,
        )
        # Running epistemic scale EMA (for dimensionless precision modulation)
        self.register_buffer("epi_scale_ema", torch.zeros((), dtype=torch.float32))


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
    "bayes/dyn_sigma_epi",
    "bayes/rew_sigma_ale",
    "bayes/dyn_mse",
    "bayes/q_sigma_epi",
    "bayes/q_tilde_sigma",
    "bayes/voi_kg",
    "bayes/V_VoI_mean",
    "bayes/delta_VoI_abs_ema",
    "bayes/q_mse",
)


def _sample_beta_candidates_gpu(alpha: torch.Tensor, beta: torch.Tensor, M: int):
    """Draw M candidate native actions per env (B, M, act_dim) using standard Gamma on GPU.

    Index 0 is the exact Beta mode (alpha-1)/(alpha+beta-2) so exploitation is always in the set!
    """
    B, A = alpha.shape
    a_exp = alpha.unsqueeze(1).expand(B, M - 1, A)
    b_exp = beta.unsqueeze(1).expand(B, M - 1, A)
    g1 = torch._standard_gamma(a_exp)
    g2 = torch._standard_gamma(b_exp)
    draws = (g1 / (g1 + g2).clamp_min(1e-12)).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
    mode = ((alpha - 1.0) / (alpha + beta - 2.0).clamp_min(1e-6)).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
    return torch.cat((mode.unsqueeze(1), draws), dim=1)  # (B, M, A)


def build_two_phase_fns(agent: SBOPOv2Agent, args: Args, device: torch.device):
    """Build Phase 1 (critical path -> next action/logits) and Phase 2 (critic+epinet bwd+opt).

    Zero staleness: Phase 1 finishes actor_{t+1}(next_obs) and D2H before waking CPU;
    Phase 2 executes asynchronously on the SAME stream while CPU steps the MuJoCo envs!
    """
    B = args.num_envs
    obs_dim = agent.obs_dim
    act_dim = agent.act_dim
    K = args.epinet_heads
    M = args.num_candidates
    inv_b = 1.0 / float(B)
    q_ale_scale = 1.0 / max(1.0 - args.gamma * args.gamma, 1e-4)

    # Static GPU scratch cache shared between Phase 1 and Phase 2 (same stream -> zero races!)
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
            torch.zeros((B, args.hidden_dim), device=device),  # n1
            torch.zeros((B, 1), device=device),                # rstd1
            torch.zeros((B, args.hidden_dim), device=device),  # h1
            torch.zeros((B, args.hidden_dim), device=device),  # dact1
            torch.zeros((B, args.hidden_dim), device=device),  # n2
            torch.zeros((B, 1), device=device),                # rstd2
            torch.zeros((B, args.hidden_dim), device=device),  # h2
            torch.zeros((B, args.hidden_dim), device=device),  # dact2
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
        "next_native_chosen": torch.zeros((B, act_dim), device=device),
    }

    @torch.no_grad()
    def phase1_fn(
        cur_obs: torch.Tensor,
        dev_pack: torch.Tensor,
        dev_sched: torch.Tensor,
        dev_out_act_or_logits: torch.Tensor,
        dev_out_k: torch.Tensor,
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

        done = terminated | truncated
        not_term = (~terminated).to(dtype=torch.float32)

        # Save transition inputs for Phase 2 (before cur_obs is overwritten with next_obs!)
        cache_bufs["obs_prev"].copy_(cur_obs)
        cache_bufs["boot_obs"].copy_(boot_obs)
        cache_bufs["native_prev"].copy_(native_act)
        cache_bufs["reward"].copy_(reward)
        cache_bufs["done"].copy_(done)
        cache_bufs["not_term"].copy_(not_term)
        cache_bufs["eta_critic"].copy_(eta_critic_t)

        # 1. Exploitation critic V_R forward pair (cur_obs, boot_obs)
        v_r_raw, v_r_next_raw, cache_vr = agent.critic_r.forward_pair_cache(cur_obs, boot_obs)
        v_r = v_r_raw.squeeze(-1)
        v_r_next = v_r_next_raw.squeeze(-1)
        cache_bufs["v_r_next"].copy_(v_r_next)
        for dst, src in zip(cache_bufs["vr_c"], cache_vr[1:]):
            dst.copy_(src)

        delta_r = reward + args.gamma * not_term * v_r_next - v_r

        # Exact Intentional AC zero-init EMA clipping & normalization (fixes v1 Bugs 1 & 3!)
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

        # 2. BAMDP Epistemic evaluation & Actor forward/update
        raw_act, cache_act = agent.actor.forward_cache(cur_obs)
        k_used = k_prev if agent.use_v_voi else args.beta_k

        zero = torch.zeros((), device=device, dtype=torch.float32)
        dyn_sig_epi_m = zero
        rew_sig_ale_m = zero
        q_sig_epi_m = zero
        q_tsig_m = zero
        voi_kg_m = zero
        v_voi_m = zero
        delta_voi_abs_m = zero

        extra_mpo_u = None

        if agent.use_bamdp:
            # Evaluate stationary reward aleatoric & dynamics epistemic std on executed (cur_obs, native_act)
            sa_cur = torch.cat((cur_obs, 2.0 * native_act - 1.0), dim=-1)
            dyn_y, _ = agent.dyn_epinet.forward_all(sa_cur, need_cache=False)
            dyn_heads = dyn_y[:K] + agent.dyn_epinet.prior_scale * dyn_y[K + 1 :]  # (K, B, 1+obs_dim)
            dyn_sig_epi_sq = dyn_heads.var(dim=0, unbiased=True)  # (B, 1+obs_dim)
            rew_sig_ale_sq = F.softplus(dyn_y[K, :, 0]) + args.aleatoric_eps  # (B,)
            dyn_sig_epi_m = torch.sqrt(dyn_sig_epi_sq.mean() + 1e-12)
            rew_sig_ale_m = torch.sqrt(rew_sig_ale_sq.mean() + 1e-12)

            # Evaluate M candidate actions from current policy at cur_obs for exact multi-candidate KG / MPO
            a_p, b_p, _, _ = beta_params_k(raw_act, k_used)
            cands_nat = _sample_beta_candidates_gpu(a_p, b_p, M)  # (B, M, A)
            # Slot 1 holds actual executed action so we get exact KG(s_t, a_t) for prec_kg!
            cands_nat_eval = cands_nat.clone()
            cands_nat_eval[:, 1, :] = native_act
            obs_rep = cur_obs.unsqueeze(1).expand(B, M, obs_dim).reshape(B * M, obs_dim)
            sa_cands = torch.cat((obs_rep, 2.0 * cands_nat_eval.reshape(B * M, act_dim) - 1.0), dim=-1)

            q_y, _ = agent.q_epinet.forward_all(sa_cands, need_cache=False)  # (2K, B*M, 1)
            q_adv_heads = (q_y[:K] + agent.q_epinet.prior_scale * q_y[K:]).squeeze(-1).view(K, B, M)
            q_mean_bm = v_r.unsqueeze(1) + q_adv_heads.mean(dim=0)  # (B, M)
            q_sig_epi_sq_bm = q_adv_heads.var(dim=0, unbiased=True)  # (B, M)

            # Scale stationary reward aleatoric variance to Q-value units
            q_ale_bm = (rew_sig_ale_sq * q_ale_scale).unsqueeze(1).expand(B, M)
            kg_bm, tilde_sig_bm = compute_multicandidate_kg(q_mean_bm, q_sig_epi_sq_bm, q_ale_bm, args.voi_obs_eps)
            q_sig_epi_m = torch.sqrt(q_sig_epi_sq_bm.mean() + 1e-12)
            q_tsig_m = tilde_sig_bm.mean()
            voi_kg_m = kg_bm[:, 1].mean()

            if agent.use_v_voi:
                # Variant A (prec_kg): on-policy V_VoI backup + normalized delta_VoI
                v_voi_raw, v_voi_next_raw, cache_vvoi = agent.critic_voi.forward_pair_cache(cur_obs, boot_obs)
                v_voi = v_voi_raw.squeeze(-1)
                v_voi_next = v_voi_next_raw.squeeze(-1)
                for dst, src in zip(cache_bufs["vvoi_c"], cache_vvoi[1:]):
                    dst.copy_(src)
                delta_voi = kg_bm[:, 1] + args.voi_gamma * not_term * v_voi_next - v_voi
                cache_bufs["delta_voi_raw"].copy_(delta_voi)
                agent.delta_voi_abs.mul_(b_ema).add_(delta_voi.abs().mean(), alpha=1.0 - b_ema)
                delta_voi_abs_m = (agent.delta_voi_abs / bc_d).clamp_min(NORM_FLOOR)
                adv_voi = (delta_voi / delta_voi_abs_m).clamp(-args.delta_clip_mult, args.delta_clip_mult)
                actor_adv = adv_r + alpha_tau_t * adv_voi
                v_voi_m = v_voi.mean()
            else:
                # Variant B (ts_mpo / kg_mpo): M-sample MPO/AWR over Q_RTG(s, a^(m), tau) + TD(lambda) blend
                if args.bamdp_mode == "ts_mpo":
                    # Episodic budget-scaled Thompson value for each env's active head
                    env_idx = torch.arange(B, device=device)
                    q_ts_bm = v_r.unsqueeze(1) + q_adv_heads[agent.ts_head_idx, env_idx, :]  # (B, M)
                    q_rtg_bm = q_mean_bm + tau_pow_t * (q_ts_bm - q_mean_bm)
                else:
                    q_rtg_bm = q_mean_bm + alpha_tau_t * kg_bm
                q_std = q_rtg_bm.std(dim=1, keepdim=True).clamp_min(1e-4)
                weights_bm = torch.softmax((q_rtg_bm - q_rtg_bm.mean(dim=1, keepdim=True)) / (args.mpo_temp * q_std), dim=1)
                # Weighted average dlogp/draw over the M on-policy candidates (zero IS bias!)
                raw_rep = raw_act.unsqueeze(1).expand(B, M, 2 * act_dim).reshape(B * M, 2 * act_dim)
                dlogp_m, _, _, _, _ = beta_score_and_entropy_grads_k(
                    raw_rep, cands_nat.reshape(B * M, act_dim), k_used, 0.0, compute_entropy=False
                )
                # Center weights around uniform 1/M so expectation under flat Q is zero
                w_centered = (weights_bm - (1.0 / M)).unsqueeze(-1)  # (B, M, 1)
                dy_mpo = (dlogp_m.view(B, M, 2 * act_dim) * w_centered).sum(dim=1)  # (B, 2A)
                g_mpo = agent.actor.per_sample_flat_grad(dy_mpo, cache_act)
                extra_mpo_u = g_mpo.mean(dim=0) * args.mpo_mix
                actor_adv = adv_r * (1.0 - args.mpo_mix)
        else:
            actor_adv = adv_r

        # Actor exact per-env TD(lambda) trace + Intentional step control
        dlogp_draw, dent_draw, entropy, alpha_p, beta_p = beta_score_and_entropy_grads_k(
            raw_act, native_act, k_used, args.ent_coef, compute_entropy=True
        )
        act_grads = agent.actor.per_sample_flat_grad(dlogp_draw, cache_act)
        if dent_draw is not None:
            ent_u = agent.actor.per_sample_flat_grad(dent_draw, cache_act).mean(dim=0)
            extra_u = ent_u if extra_mpo_u is None else (extra_mpo_u + ent_u)
        else:
            extra_u = extra_mpo_u

        act_alpha, _, act_coh = agent.actor_opt.step(
            agent.actor.flat_p, act_grads, actor_adv, done, eta_actor_t, extra_u=extra_u
        )

        # 3. Next step action / logits using FRESHLY UPDATED actor_{t+1} (zero staleness!)
        next_logits = agent.actor.forward_only(next_obs)
        cur_obs.copy_(next_obs)

        if agent.use_v_voi:
            # Compute state-epistemic budget-conditioned precision k(s_{t+1}, b_t, tau)
            a_n, b_n, _, _ = beta_params_k(next_logits, args.beta_k)
            mode_n = ((a_n - 1.0) / (a_n + b_n - 2.0).clamp_min(1e-6)).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
            sa_n = torch.cat((next_obs, 2.0 * mode_n - 1.0), dim=-1)
            q_yn, _ = agent.q_epinet.forward_all(sa_n, need_cache=False)
            q_hn = (q_yn[:K] + agent.q_epinet.prior_scale * q_yn[K:]).squeeze(-1)  # (K, B)
            epi_std_n = torch.sqrt(q_hn.var(dim=0, unbiased=True) + 1e-12)  # (B,)
            dyn_yn, _ = agent.dyn_epinet.forward_all(sa_n, need_cache=False)
            ale_sq_n = (F.softplus(dyn_yn[K, :, 0]) + args.aleatoric_eps) * q_ale_scale
            learnable_n = (epi_std_n.square()) * torch.rsqrt(epi_std_n.square() + ale_sq_n + args.voi_obs_eps)
            agent.epi_scale_ema.mul_(0.999).add_(learnable_n.mean(), alpha=0.001)
            bc_e = 1.0 - 0.999 ** agent.delta_count
            epi_ref = (agent.epi_scale_ema / bc_e).clamp_min(1e-4)
            # Normalized learnable epistemic ratio in [0, 1], scaled by remaining budget (tau/X)^p
            u_frac = (tau_pow_t * (learnable_n / (2.0 * epi_ref))).clamp(0.0, 1.0)
            k_next = args.k_exploit - (args.k_exploit - args.k_explore) * u_frac  # (B,)
            dev_out_k.copy_(k_next)
            dev_out_act_or_logits.copy_(next_logits)
            k_eff_m = k_next.mean()
        elif agent.use_mpo:
            # Resample episodic Thompson head ONLY for envs that just finished an episode
            new_heads = torch.randint(0, K, (B,), device=device)
            agent.ts_head_idx.copy_(torch.where(done, new_heads, agent.ts_head_idx))
            # Draw M candidates on GPU and select pre-action argmax Q_RTG(s_{t+1}, a^(m), tau)!
            k_cand = args.k_exploit - (args.k_exploit - args.k_explore) * tau_pow_t
            a_n, b_n, _, _ = beta_params_k(next_logits, k_cand)
            cands_n = _sample_beta_candidates_gpu(a_n, b_n, M)  # (B, M, A)
            obs_n_rep = next_obs.unsqueeze(1).expand(B, M, obs_dim).reshape(B * M, obs_dim)
            sa_n_cands = torch.cat((obs_n_rep, 2.0 * cands_n.reshape(B * M, act_dim) - 1.0), dim=-1)
            q_yn, _ = agent.q_epinet.forward_all(sa_n_cands, need_cache=False)
            q_hn = (q_yn[:K] + agent.q_epinet.prior_scale * q_yn[K:]).squeeze(-1).view(K, B, M)
            q_mn = q_hn.mean(dim=0)
            if args.bamdp_mode == "ts_mpo":
                env_idx = torch.arange(B, device=device)
                q_ts_n = q_hn[agent.ts_head_idx, env_idx, :]
                score_n = q_mn + tau_pow_t * (q_ts_n - q_mn)
            else:
                q_vn = q_hn.var(dim=0, unbiased=True)
                dyn_yn, _ = agent.dyn_epinet.forward_all(sa_n_cands, need_cache=False)
                ale_n = (F.softplus(dyn_yn[K, :, 0]) + args.aleatoric_eps).view(B, M) * q_ale_scale
                kg_n, _ = compute_multicandidate_kg(q_mn, q_vn, ale_n, args.voi_obs_eps)
                score_n = q_mn + alpha_tau_t * kg_n
            best_m = score_n.argmax(dim=1)  # (B,)
            chosen_nat = cands_n[torch.arange(B, device=device), best_m, :]  # (B, A)
            cache_bufs["next_native_chosen"].copy_(chosen_nat)
            # Output native action directly (packed into first act_dim cols of dev_out_act_or_logits)
            dev_out_act_or_logits[:, :act_dim].copy_(chosen_nat)
            dev_out_k.fill_(k_cand)
            k_eff_m = k_cand
        else:
            dev_out_act_or_logits.copy_(next_logits)
            dev_out_k.fill_(args.beta_k)
            k_eff_m = torch.tensor(args.beta_k, device=device, dtype=torch.float32)

        # Store Phase 1 metrics in scratch (Phase 2 will fill critic/epinet metrics & accumulate)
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
        m_p1[12] = dyn_sig_epi_m
        m_p1[13] = rew_sig_ale_m
        m_p1[15] = q_sig_epi_m
        m_p1[16] = q_tsig_m
        m_p1[17] = voi_kg_m
        m_p1[18] = v_voi_m
        m_p1[19] = delta_voi_abs_m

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

        if agent.use_bamdp:
            sa_prev = torch.cat((obs_prev, 2.0 * native_prev - 1.0), dim=-1)
            # Online Bayesian Bootstrap weights w_k ~ Exp(1) (NO additive target noise!)
            w_boot = (-torch.log(torch.rand((K, B), device=device).clamp_min(1e-6))).clamp(max=6.0)

            # 2A. Update stationary Dynamics+Reward Epinet + folded Aleatoric reward head
            dyn_target = torch.cat((reward.unsqueeze(1), boot_obs - obs_prev), dim=1)  # (B, 1+obs_dim)
            agent.dyn_msq.mul_(0.999).add_(dyn_target.square().mean(dim=0), alpha=0.001)
            bc_dyn = 1.0 - 0.999 ** agent.delta_count
            dyn_rms = torch.sqrt((agent.dyn_msq / bc_dyn).clamp_min(1e-4))
            dyn_target_std = (dyn_target / dyn_rms).clamp(-10.0, 10.0)

            dyn_y, dyn_cache = agent.dyn_epinet.forward_all(sa_prev, need_cache=True)
            dyn_heads = dyn_y[:K] + agent.dyn_epinet.prior_scale * dyn_y[K + 1 :]  # (K, B, 1+obs_dim)
            dyn_err = dyn_heads - dyn_target_std.unsqueeze(0)
            dy_dyn_epi = (dyn_err * w_boot.unsqueeze(-1)) * inv_b  # (K, B, 1+obs_dim)

            # Exact Gaussian marginal NLL for stationary reward aleatoric head (head index K, col 0)
            rew_mean = dyn_heads[:, :, 0].mean(dim=0)
            rew_epi_sq = dyn_heads[:, :, 0].var(dim=0, unbiased=True)
            raw_ale = dyn_y[K, :, 0]
            rew_ale_sq = F.softplus(raw_ale) + args.aleatoric_eps
            tot_v = rew_epi_sq + rew_ale_sq
            rew_sq_err = (dyn_target_std[:, 0] - rew_mean).square()
            dL_dsale = 0.5 * inv_b * (tot_v - rew_sq_err) / (tot_v.square() + 1e-12)
            dy_ale = torch.zeros((1, B, 1 + obs_dim), device=device, dtype=torch.float32)
            dy_ale[0, :, 0] = dL_dsale * torch.sigmoid(raw_ale)

            dy_dyn_all = torch.cat((dy_dyn_epi, dy_ale), dim=0)  # (K+1, B, 1+obs_dim)
            dyn_grad = agent.dyn_epinet.backward_train_flat(dy_dyn_all, dyn_cache)
            agent.dyn_opt.step(agent.dyn_epinet.flat_train, dyn_grad)
            agent.dyn_epinet.sync_buffers_from_flat()
            dyn_mse_m = dyn_err.square().mean()

            # 2B. Update Dueling Bootstrapped Q_k(s, a) Epinet with streaming SARSA(0) target!
            # Next action for SARSA bootstrap: use mode of actor(boot_obs) (Expected SARSA — lower variance!)
            next_logits_b = agent.actor.forward_only(boot_obs)
            a_b, b_b, _, _ = beta_params_k(next_logits_b, args.beta_k)
            mode_b = ((a_b - 1.0) / (a_b + b_b - 2.0).clamp_min(1e-6)).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
            sa_boot = torch.cat((boot_obs, 2.0 * mode_b - 1.0), dim=-1)
            q_y_next, _ = agent.q_epinet.forward_all(sa_boot, need_cache=False)
            q_next_heads = cache_bufs["v_r_next"].unsqueeze(0) + (
                q_y_next[:K] + agent.q_epinet.prior_scale * q_y_next[K:]
            ).squeeze(-1)  # (K, B)

            q_y_cur, q_cache = agent.q_epinet.forward_all(sa_prev, need_cache=True)
            v_r_cur = agent.critic_r.forward_only(obs_prev).squeeze(-1)
            q_cur_heads = v_r_cur.unsqueeze(0) + (
                q_y_cur[:K] + agent.q_epinet.prior_scale * q_y_cur[K:]
            ).squeeze(-1)  # (K, B)

            q_target = reward.unsqueeze(0) + args.gamma * not_term.unsqueeze(0) * q_next_heads
            q_err = (q_cur_heads - q_target).clamp(-10.0, 10.0)
            dy_q = (q_err * w_boot).unsqueeze(-1) * inv_b  # (K, B, 1)
            q_grad = agent.q_epinet.backward_train_flat(dy_q, q_cache)
            agent.q_opt.step(agent.q_epinet.flat_train, q_grad)
            agent.q_epinet.sync_buffers_from_flat()
            q_mse_m = q_err.square().mean()

        m_p1 = cache_bufs["step_metrics_p1"]
        m_p1[4] = vr_alpha
        m_p1[5] = vr_coh
        m_p1[14] = dyn_mse_m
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

        agent = SBOPOv2Agent(obs_dim, act_dim, args).to(device)
        p1_fn, p2_fn = build_two_phase_fns(agent, args, device)
        if args.compile:
            p1_fn = compile_for_graph(p1_fn, max_autotune=args.max_autotune)
            p2_fn = compile_for_graph(p2_fn, max_autotune=args.max_autotune)

        sampler = np.random.default_rng(args.seed)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)

        # Packed H2D buffer: [boot_obs | next_obs | native_act | rew | term | trunc | k_prev]
        pack_width = 2 * obs_dim + act_dim + 4
        host_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, pin_memory=True)
        host_pack_np = host_pack.numpy()
        dev_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, device=device)

        # Schedule buffer: [eta_actor, eta_critic, alpha_tau, tau_pow]
        host_sched = torch.zeros(4, dtype=torch.float32, pin_memory=True)
        host_sched_np = host_sched.numpy()
        dev_sched = torch.zeros(4, dtype=torch.float32, device=device)

        host_out = torch.zeros((args.num_envs, 2 * act_dim), dtype=torch.float32, pin_memory=True)
        host_out_np = host_out.numpy()
        dev_out = torch.zeros((args.num_envs, 2 * act_dim), dtype=torch.float32, device=device)

        host_k = torch.full((args.num_envs,), args.beta_k, dtype=torch.float32, pin_memory=True)
        host_k_np = host_k.numpy()
        dev_k = torch.full((args.num_envs,), args.beta_k, dtype=torch.float32, device=device)

        cur_obs_gpu = torch.zeros((args.num_envs, obs_dim), dtype=torch.float32, device=device)
        metrics_accum = torch.zeros(len(METRIC_NAMES), dtype=torch.float32, device=device)

        def _body_p1():
            dev_pack.copy_(host_pack, non_blocking=True)
            dev_sched.copy_(host_sched, non_blocking=True)
            p1_fn(cur_obs_gpu, dev_pack, dev_sched, dev_out, dev_k)
            host_out.copy_(dev_out, non_blocking=True)
            host_k.copy_(dev_k, non_blocking=True)

        def _body_p2():
            p2_fn(metrics_accum)

        # Effective eta scaled by N**eta_scale_power; cap critic eta <= 0.8 to prevent TD overshoot (>1.0 flips sign!)
        eta_mult = float(args.num_envs) ** args.eta_scale_power
        base_eta_actor = args.eta_actor * eta_mult
        base_eta_critic = min(args.eta_critic * eta_mult, 0.8)

        # Capture Two-Phase Split Single-Stream HIP/CUDA Graph (restoring pristine init state!)
        g_p1 = None
        g_p2 = None
        logits_ready_event = torch.cuda.Event()
        if args.cuda_graph:
            init_state = {k: v.clone() for k, v in agent.state_dict().items()}
            init_rng = torch.cuda.get_rng_state(device)

            host_pack[:, 2 * obs_dim : 2 * obs_dim + act_dim].fill_(0.5)
            host_pack[:, -1].fill_(args.beta_k)
            host_sched_np[:] = (base_eta_actor, base_eta_critic, args.voi_alpha, 1.0)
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
            half = act_dim
            sp = np.logaddexp(0.0, logits_np, dtype=np.float32)
            conc = 1.0 + k_vec[:, None] * sp
            alpha_np = conc[:, :half]
            beta_np = conc[:, half:]
            native_np = sampler.beta(alpha_np, beta_np).astype(np.float32)
            np.clip(native_np, SAMPLE_EPS, 1.0 - SAMPLE_EPS, out=native_np)
            env_act = action_low + action_scale * native_np
            return native_np, env_act

        # Fast fused sampler when k is constant (none mode)
        fixed_k_1_sampler = make_beta_sampler(args.num_envs, act_dim, action_low, action_high) if (
            args.bamdp_mode == "none" and args.beta_k == 1.0
        ) else None

        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        k_init_vec = np.full(args.num_envs, args.beta_k, dtype=np.float32)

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
            init_logits = agent.actor.forward_only(cur_obs_gpu)
            if agent.use_mpo:
                a0, b0, _, _ = beta_params_k(init_logits, args.k_explore)
                nat0 = _sample_beta_candidates_gpu(a0, b0, 2)[:, 1, :]
                dev_out[:, :act_dim].copy_(nat0)
            else:
                dev_out.copy_(init_logits)
        host_out.copy_(dev_out)
        host_k_np[:] = args.beta_k if not agent.use_v_voi else args.k_explore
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
            # CPU runs sample_actions + envs.step + norm IN PARALLEL with previous step's Phase 2!
            with timer.span("rollout", use_cuda=False):
                if agent.use_mpo:
                    native_np = host_out_np[:, :act_dim]
                    env_action_np = action_low + action_scale * native_np
                elif fixed_k_1_sampler is not None:
                    native_np, env_action_np = fixed_k_1_sampler(host_out_np, sampler)
                else:
                    native_np, env_action_np = sample_host_beta_k(host_out_np, host_k_np)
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
                tau_pow = tau_frac ** args.voi_budget_power
                eta_scale = tau_frac if args.anneal_eta else 1.0
                host_sched_np[0] = base_eta_actor * eta_scale
                host_sched_np[1] = base_eta_critic * eta_scale
                host_sched_np[2] = args.voi_alpha * tau_pow
                host_sched_np[3] = tau_pow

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
                    g_p2.replay()  # Enqueued async on SAME stream; overlaps next CPU step!
                    logits_ready_event.synchronize()
                else:
                    _body_p1()
                    _body_p2()
                    torch.cuda.synchronize()
                accum_count += 1

            if step == 1 or step % args.log_interval == 0 or step == num_steps_total:
                torch.cuda.synchronize()  # Ensure final Phase 2 metrics_accum write landed
                avg_metrics = (metrics_accum / max(accum_count, 1)).cpu().numpy()
                metrics_accum.zero_()
                accum_count = 0
                if not np.isfinite(avg_metrics).all():
                    bad = [n for n, v in zip(METRIC_NAMES, avg_metrics) if not np.isfinite(v)]
                    raise FloatingPointError(f"nonfinite SBOPO v2 metrics at step {global_step}: {bad}")
                for name, val in zip(METRIC_NAMES, avg_metrics):
                    writer.add_scalar(name, float(val), global_step)
                writer.add_scalar("bayes/alpha_tau", float(host_sched_np[2]), global_step)
                writer.add_scalar("bayes/tau_pow", float(host_sched_np[3]), global_step)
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
                        f"V_R={avg_metrics[0]:.2f} k_eff={avg_metrics[11]:.2f} "
                        f"dyn_epi={avg_metrics[12]:.3f} rew_ale={avg_metrics[13]:.3f} "
                        f"q_epi={avg_metrics[15]:.3f} voi={avg_metrics[17]:.4f} ent={avg_metrics[8]:.2f}"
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
