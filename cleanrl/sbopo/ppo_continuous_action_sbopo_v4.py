# Streaming Bayes-Optimal Policy Optimization (SBOPO) v4 — Non-Myopic Realized-Belief BAMDP + Streaming PSRL.
#
# Returns squarely to the core non-myopic single-lifetime BAMDP thesis:
# An agent has a finite lifetime budget X = total_timesteps (remaining budget tau = X - t)
# and seeks maximum cumulative return in one lifetime with ZERO rollout buffer, ZERO replay
# buffer, and ZERO BPTT.
#
# Core mechanisms:
# 1. Bootstrapped Posterior Critic Ensemble {V_{R,k}(s)}_{k=1}^K (K=8 heads in ONE contiguous
#    batched MLP with frozen randomized priors p_k(s), each bootstrapping off ITSELF via
#    Exp(1)-weighted exact per-env TD(lambda) Intentional traces):
#    - Posterior mean V_bar(s; b_t) = mean_k V_{R,k}(s) is current-policy return ("500") with
#      K-head variance reduction over single-head V_R.
#    - Multi-step epistemic std sigma_V(s; b_t) = std_k V_{R,k}(s) automatically propagates
#      epistemic uncertainty backward over the full physical horizon via per-head TD(lambda).
#    - Filtered by a lightweight stationary reward aleatoric head sigma_ale_r(s, a) so
#      slot-machine noise cannot spoof epistemic upside (kills gambling pathology).
# 2. Exact 1-Step Streaming BAMDP Bellman Delta with Realized Belief Update (b_t -> b_{t+1}):
#    - Evaluate V_RTG(s_t; b_t, tau) BEFORE the belief update.
#    - Stream the belief update b_t -> b_{t+1} FIRST (updating all K critic heads on (s_t, r_t, s_{t+1})).
#    - Re-evaluate V_RTG(s_{t+1}; b_{t+1}, tau - 1) UNDER THE NEW BELIEF b_{t+1}!
#    - Exact 1-step BAMDP delta:
#        delta_BAMDP = r_t + gamma * V_RTG(s_{t+1}; b_{t+1}, tau-1) - V_RTG(s_t; b_t, tau)
#      combines: (a) K-head exploitation TD error, (b) realized belief-update lift in V_bar,
#      and (c) exact potential-based non-myopic epistemic shaping alpha(tau)*(gamma*sig(s') - sig(s))
#      in return units (never re-normalized by a vanishing EMA, never distorts optimal policy).
# 3. Temporally Coherent Deep Exploration (Episodic Streaming PSRL):
#    - Each parallel env i commits to a persistent posterior hypothesis index k_i in {0..K-1}
#      for its entire episode (resampled only on done).
#    - Actor pi_theta(a | s, beta_pol(tau) * e_{k_i}) executes K distinct full-episode gait
#      hypotheses early in the budget, each guided by its own posterior head V_{R,k_i} blended
#      with V_bar via beta_psrl(tau), and smoothly merges into one unified optimal policy
#      pi_theta(a | s, 0) as tau -> 0.
#    - Late-horizon cubic precision harvest k(tau) = k_base + (k_exploit - k_base)*(1 - tau_frac)^3
#      keeps k ~ 4.0 during 0-4M discovery (no premature lock-in) and sharpens to k_exploit
#      only in the final harvest window.
#
# Clean ablation switches:
# - --critic-heads 1 --no-psrl --alpha-upside 0.0 --k-exploit 4.0 : exact v2 control reproduction
# - --critic-heads 8 --no-psrl --alpha-upside 0.0 --k-exploit 4.0 : pure K-head Bayesian critic
# - --critic-heads 8 --alpha-upside 0.5 --psrl-beta 0.5 --k-exploit 10.0 : full Non-Myopic SBOPO v4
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

    # Core streaming TD(lambda) & Intentional step-size control
    gamma: float = 0.99
    """discount factor"""
    trace_lambda: float = 0.8
    """eligibility trace decay lambda"""
    actor_hidden: int = 128
    """hidden width for actor MLP"""
    critic_hidden: int = 96
    """hidden width per head of bootstrapped critic ensemble (8*96 fits in 8MB L2!)"""
    critic_heads: int = 8
    """number of bootstrapped randomized-prior critic heads K"""
    critic_prior_scale: float = 0.25
    """frozen randomized prior scale beta_prior for V_{R,k}(s)"""
    use_bootstrap: bool = True
    """apply Exp(1) Online Bayesian Bootstrap weights to critic heads"""
    eta_actor: float = 0.05
    """base Intentional step-size target for actor"""
    eta_critic: float = 0.5
    """base Intentional step-size target for critic heads (capped <= 0.8 after N-scaling)"""
    eta_scale_power: float = 0.5
    """multiplier N**eta_scale_power on base eta"""
    rms_beta: float = 0.999
    """EMA beta for Intentional diagonal RMS preconditioner nu"""
    delta_ema_beta: float = 0.9998
    """EMA beta for Intentional 20*RMS clip and actor |delta| normalizer"""
    delta_clip_mult: float = 20.0
    """Intentional TD clipping multiplier in RMS units"""
    actor_head_init_std: float = 0.01
    """initial orthogonal gain for Beta head"""

    # Non-Myopic BAMDP + Episodic PSRL
    use_post_belief: bool = True
    """evaluate V_RTG(s_{t+1}; b_{t+1}) AFTER streaming the critic belief update b_t -> b_{t+1}"""
    alpha_upside: float = 0.5
    """initial budget-scaled potential weight alpha(tau=X) on filtered epistemic std tilde_sigma_V"""
    upside_budget_power: float = 1.0
    """exponent p in alpha(tau) = alpha_upside * (tau / X)^p"""
    psrl_beta: float = 0.5
    """initial episodic PSRL posterior-sample weight beta_psrl(tau=X) on (V_{R,k_i} - V_bar)"""
    psrl_policy_cond: bool = True
    """condition actor input on budget-scaled episodic hypothesis embedding beta_pol(tau) * e_{k_i}"""
    psrl_budget_power: float = 1.0
    """exponent p in beta_psrl(tau) and beta_pol(tau)"""
    k_base: float = 4.0
    """Beta concentration multiplier during early/mid discovery"""
    k_exploit: float = 10.0
    """Beta concentration multiplier at end of finite budget (tau -> 0)"""
    k_harvest_power: float = 3.0
    """cubic late-horizon schedule: k(tau) = k_base + (k_exploit - k_base) * (1 - tau_frac)^power"""

    # Stationary Reward Aleatoric Head (kills slot-machine gambling pathology)
    use_aleatoric: bool = True
    """train lightweight stationary reward+aleatoric MLP to filter epistemic std & weight updates"""
    ale_hidden: int = 64
    """hidden width of stationary reward+aleatoric head"""
    ale_lr: float = 2e-3
    """AdamW learning rate for stationary reward+aleatoric head"""
    ale_eps: float = 1e-4
    """minimum reward aleatoric variance"""
    voi_eps_v: float = 1e-3
    """floor in filtered tilde_sigma_V denominator"""
    bayes_weight_sig0: float = 0.5
    """reference reward aleatoric std sigma_0 for Kalman actor reliability weight w_Bayes"""

    # Execution & logging
    compile: bool = True
    """compile sub-graphs with Inductor"""
    cuda_graph: bool = True
    """capture into static private-stream HIP/CUDA Graph"""
    log_interval: int = 1024
    """streaming vector steps between TensorBoard logs"""


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("CUDA is required")
    if args.critic_heads < 1:
        raise ValueError("critic_heads must be >= 1")
    if args.k_base <= 0.0 or args.k_exploit < args.k_base:
        raise ValueError("must satisfy 0 < k_base <= k_exploit")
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
        return F.linear(F.silu(n2), w3, b3)

    def forward_cache(self, x: torch.Tensor):
        w1, b1, w2, b2, w3, b3 = self.views()
        n1, rstd1 = _ln_forward(F.linear(x, w1, b1))
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(F.linear(h1, w2, b2))
        h2, dact2 = _silu_and_deriv(n2)
        y = F.linear(h2, w3, b3)
        return y, (x, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2)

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


class BatchedTraceCriticEnsemble(nn.Module):
    """K-head Bootstrapped Randomized-Prior Value Ensemble V_{R,k}(s) = f_k(s) + beta * p_k(s).

    All K trainable heads + K frozen priors run in ONE 2K-head bmm (zero Python loops!),
    with per-head exact per-env TD(lambda) flat Jacobians of shape (K, B, P_c).
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_heads: int, prior_scale: float):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.K = num_heads
        self.prior_scale = float(prior_scale)
        self.use_prior = num_heads > 1 and prior_scale > 0.0
        self.K_all = 2 * num_heads if self.use_prior else num_heads

        # Per-head flat parameter layout (for exact K x P_c vectorized Intentional trace!)
        self.head_shapes = (
            (in_dim, hidden_dim),      # w1: (K, D, H)
            (1, hidden_dim),           # b1: (K, 1, H)
            (hidden_dim, hidden_dim),  # w2: (K, H, H)
            (1, hidden_dim),           # b2: (K, 1, H)
            (hidden_dim, 1),           # w3: (K, H, 1)
            (1, 1),                    # b3: (K, 1, 1)
        )
        offsets = []
        off = 0
        for s in self.head_shapes:
            sz = math.prod(s)
            offsets.append((off, off + sz))
            off += sz
        self.head_offsets = tuple(offsets)
        self.params_per_head = off

        # Contiguous buffers for 2K-head bmm ([:K] trainable, [K:] frozen prior)
        w1 = torch.zeros(self.K_all, in_dim, hidden_dim)
        b1 = torch.zeros(self.K_all, 1, hidden_dim)
        w2 = torch.zeros(self.K_all, hidden_dim, hidden_dim)
        b2 = torch.zeros(self.K_all, 1, hidden_dim)
        w3 = torch.zeros(self.K_all, hidden_dim, 1)
        b3 = torch.zeros(self.K_all, 1, 1)
        for k in range(self.K_all):
            nn.init.orthogonal_(w1[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w2[k], gain=math.sqrt(2.0))
            if k < self.K:
                # If using randomized prior, initialize f_k output small so initial V_k ~ beta * p_k
                nn.init.orthogonal_(w3[k], gain=0.1 if self.use_prior else 1.0)
            else:
                nn.init.orthogonal_(w3[k], gain=1.0)

        self.register_buffer("w1_all", w1)
        self.register_buffer("b1_all", b1)
        self.register_buffer("w2_all", w2)
        self.register_buffer("b2_all", b2)
        self.register_buffer("w3_all", w3)
        self.register_buffer("b3_all", b3)

        # (K, P_c) flat trainable parameters updated directly by BatchedIntentionalTraceOptimizer!
        flat_init = torch.cat((
            w1[: self.K].reshape(self.K, -1),
            b1[: self.K].reshape(self.K, -1),
            w2[: self.K].reshape(self.K, -1),
            b2[: self.K].reshape(self.K, -1),
            w3[: self.K].reshape(self.K, -1),
            b3[: self.K].reshape(self.K, -1),
        ), dim=1)
        self.flat_p = nn.Parameter(flat_init)

    def sync_buffers_from_flat(self):
        fp = self.flat_p
        K = self.K
        (a0, b0), (a1, b1), (a2, b2), (a3, b3), (a4, b4), (a5, b5) = self.head_offsets
        self.w1_all[:K].copy_(fp[:, a0:b0].view(K, self.in_dim, self.hidden_dim))
        self.b1_all[:K].copy_(fp[:, a1:b1].view(K, 1, self.hidden_dim))
        self.w2_all[:K].copy_(fp[:, a2:b2].view(K, self.hidden_dim, self.hidden_dim))
        self.b2_all[:K].copy_(fp[:, a3:b3].view(K, 1, self.hidden_dim))
        self.w3_all[:K].copy_(fp[:, a4:b4].view(K, self.hidden_dim, 1))
        self.b3_all[:K].copy_(fp[:, a5:b5].view(K, 1, 1))

    def forward_only(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate all K heads on x (B, D) -> V_{R,k}(x) of shape (K, B)."""
        x_all = x.unsqueeze(0).expand(self.K_all, -1, -1)
        n1, _ = _ln_forward(torch.bmm(x_all, self.w1_all) + self.b1_all)
        n2, _ = _ln_forward(torch.bmm(F.silu(n1), self.w2_all) + self.b2_all)
        h2 = F.silu(n2)
        y_all = (h2 * self.w3_all.transpose(1, 2)).sum(dim=-1) + self.b3_all.squeeze(-1)  # (K_all, B)
        if self.use_prior:
            return y_all[: self.K] + self.prior_scale * y_all[self.K :]
        return y_all

    def forward_pair_cache(self, cur_x: torch.Tensor, boot_x: torch.Tensor):
        """Evaluate cur_x and boot_x in ONE (K_all, 2B, D) forward pass; cache cur_x for K trainable heads."""
        B = cur_x.shape[0]
        K = self.K
        both = torch.cat((cur_x, boot_x), dim=0)
        x_all = both.unsqueeze(0).expand(self.K_all, -1, -1)
        n1, rstd1 = _ln_forward(torch.bmm(x_all, self.w1_all) + self.b1_all)
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(torch.bmm(h1, self.w2_all) + self.b2_all)
        h2, dact2 = _silu_and_deriv(n2)
        y_all = (h2 * self.w3_all.transpose(1, 2)).sum(dim=-1) + self.b3_all.squeeze(-1)  # (K_all, 2B)
        if self.use_prior:
            v_all = y_all[:K] + self.prior_scale * y_all[K:]
        else:
            v_all = y_all
        cache = (
            x_all[:K, :B],
            n1[:K, :B], rstd1[:K, :B], h1[:K, :B], dact1[:K, :B],
            n2[:K, :B], rstd2[:K, :B], h2[:K, :B], dact2[:K, :B],
        )
        return v_all[:, :B], v_all[:, B:], cache

    def per_sample_unit_flat_grad(self, cache) -> torch.Tensor:
        """Exact per-env, per-head grad d(V_{R,k}(s_i))/d(flat_p_k) -> shape (K, B, P_c)."""
        K = self.K
        x, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        B = x.shape[1]
        w2_t = self.w2_all[:K]  # (K, H, H)
        w3_t = self.w3_all[:K]  # (K, H, 1)

        # dy = 1 -> dh2 = w3_t.transpose(1, 2) broadcast across B
        du2 = _ln_backward(w3_t.transpose(1, 2) * dact2, n2, rstd2)  # (K, B, H)
        dw2 = (h1.unsqueeze(-1) * du2.unsqueeze(-2)).reshape(K, B, -1)  # (K, B, H*H) matching (H, H)
        dh1 = torch.bmm(du2, w2_t.transpose(1, 2))  # (K, B, H)
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)  # (K, B, H)
        dw1 = (x.unsqueeze(-1) * du1.unsqueeze(-2)).reshape(K, B, -1)  # (K, B, D*H) matching (D, H)
        db3 = torch.ones((K, B, 1), device=x.device, dtype=x.dtype)
        return torch.cat((dw1, du1, dw2, du2, h2, db3), dim=2)  # (K, B, P_c)


class BatchedIntentionalTraceOptimizer(nn.Module):
    """Exact per-head, per-env TD(lambda) Intentional trace optimizer for shape (K, P_c)."""

    def __init__(
        self,
        num_heads: int,
        params_per_head: int,
        num_envs: int,
        gamma_lambda: float,
        rms_beta: float = 0.999,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.K = num_heads
        self.num_envs = num_envs
        self.inv_sqrt_n = 1.0 / math.sqrt(float(num_envs))
        self.gamma_lambda = float(gamma_lambda)
        self.rms_beta = float(rms_beta)
        self.eps = float(eps)
        self.register_buffer("trace", torch.zeros((num_heads, num_envs, params_per_head), dtype=torch.float32))
        self.register_buffer("nu", torch.zeros((num_heads, params_per_head), dtype=torch.float32))
        self.register_buffer("sigma_bar", torch.zeros((num_heads,), dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.float32))

    def step(
        self,
        flat_p: nn.Parameter,
        g_kbp: torch.Tensor,
        deltas_kb: torch.Tensor,
        done_mask: torch.Tensor,
        eta: torch.Tensor,
    ):
        self.step_count.add_(1.0)
        bc_nu = 1.0 - self.rms_beta ** self.step_count
        bc_sig = (
            1.0 - self.gamma_lambda ** self.step_count
            if self.gamma_lambda > 0.0
            else torch.ones_like(self.step_count)
        )

        g_sq_mean = g_kbp.square().mean(dim=1)  # (K, P_c)
        self.nu.mul_(self.rms_beta).add_(g_sq_mean, alpha=1.0 - self.rms_beta)
        rho = 1.0 / (torch.sqrt(self.nu / bc_nu) + self.eps)  # (K, P_c)

        self.trace.mul_(self.gamma_lambda).add_(g_kbp)

        sigma_t = (g_sq_mean * rho).sum(dim=1)  # (K,)
        z_rho_z = (self.trace.square().mean(dim=1) * rho).sum(dim=1)  # (K,)
        u = (self.trace * deltas_kb.unsqueeze(2)).mean(dim=1)  # (K, P_c)
        u_rho_u = (u.square() * rho).sum(dim=1)  # (K,)

        if self.gamma_lambda > 0.0:
            self.sigma_bar.mul_(self.gamma_lambda).add_(sigma_t, alpha=1.0 - self.gamma_lambda)
            sigma_bar_hat = self.sigma_bar / bc_sig
        else:
            self.sigma_bar.copy_(sigma_t)
            sigma_bar_hat = sigma_t

        delta_rms = torch.sqrt(deltas_kb.square().mean(dim=1) + 1e-12)  # (K,)
        z_rms = torch.sqrt(z_rho_z + 1e-12)
        u_norm = torch.sqrt(u_rho_u + 1e-12)
        eff_scale = torch.maximum(u_norm / delta_rms.clamp_min(1e-6), z_rms * self.inv_sqrt_n)
        alpha_eff = eta / (torch.sqrt(sigma_bar_hat + 1e-12) * eff_scale + self.eps)  # (K,)

        step_vec = alpha_eff.unsqueeze(1) * (rho * u)
        flat_p.add_(step_vec)

        keep = (~done_mask).to(dtype=flat_p.dtype).view(1, self.num_envs, 1)
        self.trace.mul_(keep)

        coherence = u_norm / (delta_rms * z_rms + 1e-12)
        return alpha_eff.mean(), coherence.mean()


class FlatIntentionalTraceOptimizer(nn.Module):
    """Exact per-env TD(lambda) traces + N-invariant Intentional step-size control for actor."""

    def __init__(self, total_params: int, num_envs: int, gamma_lambda: float, rms_beta: float = 0.999, eps: float = 1e-8):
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

    def step(self, flat_p: nn.Parameter, g_bp: torch.Tensor, deltas: torch.Tensor, done_mask: torch.Tensor, eta: torch.Tensor):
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
        flat_p.add_(alpha_eff * (rho * u))
        self.trace.mul_((~done_mask).to(dtype=flat_p.dtype).unsqueeze(1))
        return alpha_eff, u_norm / (delta_rms * z_rms + 1e-12)


class FlatAdamW(nn.Module):
    def __init__(self, total_params: int, lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        super().__init__()
        self.lr = float(lr)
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
        flat_p.add_((self.m / (torch.sqrt(self.v) * inv_sqrt_bc2 + self.eps)) * (-step_size))


def beta_score_k(raw: torch.Tensor, native: torch.Tensor, k_scale: torch.Tensor):
    alpha_raw, beta_raw = raw.chunk(2, dim=-1)
    alpha = 1.0 + k_scale * F.softplus(alpha_raw)
    beta = 1.0 + k_scale * F.softplus(beta_raw)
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
    entropy = (log_B - (alpha - 1.0) * psi_a - (beta - 1.0) * psi_b + (ab - 2.0) * psi_ab).sum(dim=-1)
    return dlogp_draw, entropy, alpha, beta


class SBOPOv4Agent(nn.Module):
    """Non-Myopic Realized-Belief Streaming BAMDP + Episodic PSRL Agent."""

    def __init__(self, obs_dim: int, act_dim: int, args: Args):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.args = args
        self.K = args.critic_heads
        self.use_cond = args.psrl_policy_cond and args.critic_heads > 1
        self.actor_in_dim = obs_dim + self.K if self.use_cond else obs_dim

        self.actor = FlatTraceMLP(self.actor_in_dim, args.actor_hidden, 2 * act_dim, out_gain=args.actor_head_init_std)
        self.critic_ens = BatchedTraceCriticEnsemble(obs_dim, args.critic_hidden, self.K, args.critic_prior_scale)

        gl = args.gamma * args.trace_lambda
        self.actor_opt = FlatIntentionalTraceOptimizer(self.actor.total_params, args.num_envs, gl, args.rms_beta)
        self.critic_opt = BatchedIntentionalTraceOptimizer(
            self.K, self.critic_ens.params_per_head, args.num_envs, gl, args.rms_beta
        )

        # Lightweight stationary reward + aleatoric variance head: (s, a) -> [r_hat, log_var_ale]
        if args.use_aleatoric:
            self.rew_ale_mlp = FlatTraceMLP(obs_dim + act_dim, args.ale_hidden, 2, out_gain=0.0, out_bias=0.0)
            with torch.no_grad():
                _, _, _, _, _, b3 = self.rew_ale_mlp.views()
                b3[1] = -3.0  # softplus(-3) ~= 0.048 initial aleatoric variance
            self.rew_ale_opt = FlatAdamW(self.rew_ale_mlp.total_params, args.ale_lr)
        else:
            self.rew_ale_mlp = None
            self.rew_ale_opt = None

        # Precompute zero-mean one-hot basis E (K, K): E[k, j] = 1{k==j} - 1/K
        eye_zm = torch.eye(self.K, dtype=torch.float32) - (1.0 / float(self.K))
        self.register_buffer("hyp_basis", eye_zm)
        # Persistent per-env episodic hypothesis index k_i (resampled ONLY on done[i]!)
        self.register_buffer("env_hyp_idx", torch.arange(args.num_envs, dtype=torch.long) % self.K)

        # Zero-initialized Intentional EMAs
        self.register_buffer("delta_c_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("delta_a_abs", torch.zeros((), dtype=torch.float32))
        self.register_buffer("delta_count", torch.zeros((), dtype=torch.float32))
        self.register_buffer("rew_msq", torch.zeros((), dtype=torch.float32))

    def actor_input(self, obs: torch.Tensor, beta_pol: torch.Tensor) -> torch.Tensor:
        if not self.use_cond:
            return obs
        emb = self.hyp_basis[self.env_hyp_idx] * beta_pol  # (B, K)
        return torch.cat((obs, emb), dim=-1)


METRIC_NAMES = (
    "critic/V_bar_mean",
    "critic/sigma_V_mean",
    "critic/tilde_sigma_V",
    "critic/V_RTG_upside",
    "critic/belief_lift",
    "td/delta_R_mean",
    "td/delta_BAMDP_mean",
    "td/delta_c_rms",
    "td/delta_a_abs_ema",
    "critic/alpha_eff",
    "critic/coherence",
    "actor/alpha_eff",
    "actor/coherence",
    "policy/entropy",
    "policy/alpha_mean",
    "policy/beta_mean",
    "policy/k_eff",
    "bayes/rew_sigma_ale",
    "bayes/rew_mse",
    "bayes/w_bayes",
)


def build_two_phase_fns(agent: SBOPOv4Agent, args: Args, device: torch.device):
    """Phase 1 (critical path): critic b_t -> stream belief update b_t->b_{t+1} -> BAMDP delta -> actor -> next_logits.
    Phase 2 (async overlap with CPU env): stationary reward+aleatoric head update + metrics accumulation.
    """
    B = args.num_envs
    K = agent.K
    obs_dim = agent.obs_dim
    act_dim = agent.act_dim
    inv_b = 1.0 / float(B)
    env_arange = torch.arange(B, device=device)
    q_ale_scale = 1.0 / max(1.0 - args.gamma * args.gamma, 1e-4)
    sig0_sq = args.bayes_weight_sig0 * args.bayes_weight_sig0

    cache_bufs = {
        "obs_prev": torch.zeros((B, obs_dim), device=device),
        "native_prev": torch.zeros((B, act_dim), device=device),
        "reward": torch.zeros((B,), device=device),
        "step_metrics": torch.zeros(len(METRIC_NAMES), device=device),
    }

    @torch.no_grad()
    def phase1_fn(
        cur_obs: torch.Tensor,
        dev_pack: torch.Tensor,
        dev_sched: torch.Tensor,
        dev_logits_out: torch.Tensor,
    ):
        # Unpack H2D: [boot_obs | next_obs | native_act | reward | term | trunc]
        boot_obs = dev_pack[:, :obs_dim]
        next_obs = dev_pack[:, obs_dim : 2 * obs_dim]
        native_act = dev_pack[:, 2 * obs_dim : 2 * obs_dim + act_dim]
        reward = dev_pack[:, 2 * obs_dim + act_dim]
        terminated = dev_pack[:, 2 * obs_dim + act_dim + 1] > 0.5
        truncated = dev_pack[:, 2 * obs_dim + act_dim + 2] > 0.5

        eta_actor_t = dev_sched[0]
        eta_critic_t = dev_sched[1]
        alpha_cur_t = dev_sched[2]
        alpha_next_t = dev_sched[3]
        beta_psrl_cur_t = dev_sched[4]
        beta_psrl_next_t = dev_sched[5]
        k_cur_t = dev_sched[6]

        done = terminated | truncated
        not_term = (~terminated).to(dtype=torch.float32)

        cache_bufs["obs_prev"].copy_(cur_obs)
        cache_bufs["native_prev"].copy_(native_act)
        cache_bufs["reward"].copy_(reward)

        # 0. Stationary reward aleatoric noise (evaluated on executed (cur_obs, native_act))
        if agent.rew_ale_mlp is not None:
            sa_cur = torch.cat((cur_obs, 2.0 * native_act - 1.0), dim=-1)
            ra_out = agent.rew_ale_mlp.forward_only(sa_cur)
            rew_ale_sq = F.softplus(ra_out[:, 1]) + args.ale_eps  # (B,) in standardized reward units
            # Scale back to actual normalized reward units using running rew_msq
            bc_r = 1.0 - 0.999 ** (agent.delta_count + 1.0)
            rew_var_scale = (agent.rew_msq / bc_r).clamp_min(1e-4)
            v_ale_sq = rew_ale_sq * rew_var_scale * q_ale_scale  # (B,) in V_R units!
            w_bayes = sig0_sq / (rew_ale_sq + sig0_sq)
        else:
            rew_ale_sq = torch.full((B,), args.ale_eps, device=device, dtype=torch.float32)
            v_ale_sq = torch.zeros(B, device=device, dtype=torch.float32)
            w_bayes = torch.ones(B, device=device, dtype=torch.float32)

        # 1. Evaluate Bootstrapped Critic Ensemble under CURRENT belief b_t: (K, B)
        v_cur_bt, v_boot_bt, c_cache = agent.critic_ens.forward_pair_cache(cur_obs, boot_obs)
        v_bar_cur_bt = v_cur_bt.mean(dim=0)  # (B,)
        v_bar_boot_bt = v_boot_bt.mean(dim=0)

        if K > 1:
            sig_v_cur_sq = v_cur_bt.var(dim=0, unbiased=True)
            sig_v_cur = torch.sqrt(sig_v_cur_sq + 1e-12)
            tsig_v_cur = sig_v_cur_sq * torch.rsqrt(sig_v_cur_sq + v_ale_sq + args.voi_eps_v)
        else:
            sig_v_cur = torch.zeros(B, device=device, dtype=torch.float32)
            tsig_v_cur = sig_v_cur

        # Per-head TD error (each head bootstraps off ITSELF -> multi-step epistemic propagation!)
        delta_kb = reward.unsqueeze(0) + args.gamma * not_term.unsqueeze(0) * v_boot_bt - v_cur_bt

        # Zero-init Intentional 20*RMS clipping on critic TD errors
        agent.delta_count.add_(1.0)
        b_ema = args.delta_ema_beta
        bc_d = 1.0 - b_ema ** agent.delta_count
        agent.delta_c_msq.mul_(b_ema).add_(delta_kb.square().mean(), alpha=1.0 - b_ema)
        delta_c_rms = torch.sqrt((agent.delta_c_msq / bc_d).clamp_min(NORM_FLOOR))
        clip_lim = args.delta_clip_mult * delta_c_rms
        delta_kb_clip = delta_kb.clamp(-clip_lim, clip_lim)

        if args.use_bootstrap and K > 1:
            w_boot = (-torch.log(torch.rand((K, B), device=device).clamp_min(1e-6))).clamp(max=6.0)
            delta_kb_opt = delta_kb_clip * w_boot
        else:
            delta_kb_opt = delta_kb_clip

        # 2. STREAM THE BELIEF UPDATE b_t -> b_{t+1} FIRST!
        c_grads = agent.critic_ens.per_sample_unit_flat_grad(c_cache)  # (K, B, P_c)
        c_alpha, c_coh = agent.critic_opt.step(
            agent.critic_ens.flat_p, c_grads, delta_kb_opt, done, eta_critic_t
        )
        agent.critic_ens.sync_buffers_from_flat()

        # 3. Evaluate next-state belief UNDER THE REALIZED POST-UPDATE BELIEF b_{t+1}!
        if args.use_post_belief:
            v_boot_bt1 = agent.critic_ens.forward_only(boot_obs)  # (K, B)
        else:
            v_boot_bt1 = v_boot_bt
        v_bar_boot_bt1 = v_boot_bt1.mean(dim=0)
        belief_lift = (v_bar_boot_bt1 - v_bar_boot_bt).mean()

        if K > 1:
            sig_v_next_sq = v_boot_bt1.var(dim=0, unbiased=True)
            tsig_v_next = sig_v_next_sq * torch.rsqrt(sig_v_next_sq + v_ale_sq + args.voi_eps_v)
            v_cur_hyp = v_cur_bt[agent.env_hyp_idx, env_arange]
            v_next_hyp = v_boot_bt1[agent.env_hyp_idx, env_arange]
        else:
            tsig_v_next = torch.zeros(B, device=device, dtype=torch.float32)
            v_cur_hyp = v_bar_cur_bt
            v_next_hyp = v_bar_boot_bt1

        # Unified Non-Myopic Return-to-Go V_RTG(s; b, tau) = V_bar + beta_psrl(tau)*(V_k - V_bar) + alpha(tau)*tsig_V
        v_rtg_cur = v_bar_cur_bt + beta_psrl_cur_t * (v_cur_hyp - v_bar_cur_bt) + alpha_cur_t * tsig_v_cur
        v_rtg_next = v_bar_boot_bt1 + beta_psrl_next_t * (v_next_hyp - v_bar_boot_bt1) + alpha_next_t * tsig_v_next

        # EXACT 1-Step Streaming BAMDP Bellman Delta!
        delta_bamdp = reward + args.gamma * not_term * v_rtg_next - v_rtg_cur
        delta_bamdp_clip = delta_bamdp.clamp(-clip_lim, clip_lim)

        agent.delta_a_abs.mul_(b_ema).add_(delta_bamdp_clip.abs().mean(), alpha=1.0 - b_ema)
        delta_a_abs_ema = (agent.delta_a_abs / bc_d).clamp_min(NORM_FLOOR)
        actor_adv = w_bayes * (delta_bamdp_clip / delta_a_abs_ema)

        # 4. Actor update on cur_obs (with env's active episodic hypothesis embedding!)
        act_in_cur = agent.actor_input(cur_obs, beta_psrl_cur_t)
        raw_act, cache_act = agent.actor.forward_cache(act_in_cur)
        dlogp_draw, entropy, alpha_p, beta_p = beta_score_k(raw_act, native_act, k_cur_t)
        act_grads = agent.actor.per_sample_flat_grad(dlogp_draw, cache_act)
        act_alpha, act_coh = agent.actor_opt.step(
            agent.actor.flat_p, act_grads, actor_adv, done, eta_actor_t
        )

        # 5. Resample episodic hypothesis index ONLY on done envs, then compute next_logits with actor_{t+1}!
        if K > 1:
            new_hyp = torch.randint(0, K, (B,), device=device)
            agent.env_hyp_idx.copy_(torch.where(done, new_hyp, agent.env_hyp_idx))
        act_in_next = agent.actor_input(next_obs, beta_psrl_next_t)
        dev_logits_out.copy_(agent.actor.forward_only(act_in_next))
        cur_obs.copy_(next_obs)

        # Pack Phase 1 diagnostics
        m = cache_bufs["step_metrics"]
        m[0] = v_bar_cur_bt.mean()
        m[1] = sig_v_cur.mean()
        m[2] = tsig_v_cur.mean()
        m[3] = (alpha_cur_t * tsig_v_cur).mean()
        m[4] = belief_lift
        m[5] = (reward + args.gamma * not_term * v_bar_boot_bt - v_bar_cur_bt).mean()
        m[6] = delta_bamdp.mean()
        m[7] = delta_c_rms
        m[8] = delta_a_abs_ema
        m[9] = c_alpha
        m[10] = c_coh
        m[11] = act_alpha
        m[12] = act_coh
        m[13] = entropy.mean()
        m[14] = alpha_p.mean()
        m[15] = beta_p.mean()
        m[16] = k_cur_t
        m[17] = torch.sqrt(rew_ale_sq.mean() + 1e-12)
        m[19] = w_bayes.mean()

    @torch.no_grad()
    def phase2_fn(metrics_accum: torch.Tensor):
        rew_mse = torch.zeros((), device=device, dtype=torch.float32)
        if agent.rew_ale_mlp is not None:
            obs_prev = cache_bufs["obs_prev"]
            native_prev = cache_bufs["native_prev"]
            reward = cache_bufs["reward"]

            agent.rew_msq.mul_(0.999).add_(reward.square().mean(), alpha=0.001)
            bc_r = 1.0 - 0.999 ** agent.delta_count
            rew_rms = torch.sqrt((agent.rew_msq / bc_r).clamp_min(1e-4))
            rew_std = (reward / rew_rms).clamp(-10.0, 10.0)

            sa_prev = torch.cat((obs_prev, 2.0 * native_prev - 1.0), dim=-1)
            ra_out, ra_cache = agent.rew_ale_mlp.forward_cache(sa_prev)
            r_hat = ra_out[:, 0]
            raw_ale = ra_out[:, 1]
            ale_sq = F.softplus(raw_ale) + args.ale_eps
            err = r_hat - rew_std
            sq_err = err.square()
            rew_mse = sq_err.mean()

            # Gaussian NLL gradients for mean r_hat and aleatoric variance ale_sq
            dy = torch.empty_like(ra_out)
            dy[:, 0] = (err * inv_b)  # clean MSE grad for r_hat (decoupled from variance!)
            dy[:, 1] = (0.5 * inv_b * (ale_sq - sq_err) / (ale_sq.square() + 1e-12)) * torch.sigmoid(raw_ale)
            ra_grad = agent.rew_ale_mlp.batch_flat_grad(dy, ra_cache)
            agent.rew_ale_opt.step(agent.rew_ale_mlp.flat_p, ra_grad)

        m = cache_bufs["step_metrics"]
        m[18] = rew_mse
        metrics_accum.add_(m)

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

        agent = SBOPOv4Agent(obs_dim, act_dim, args).to(device)
        p1_fn, p2_fn = build_two_phase_fns(agent, args, device)
        if args.compile:
            p1_fn = graph_compile(p1_fn)
            p2_fn = graph_compile(p2_fn)

        sampler = np.random.default_rng(args.seed)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)

        pack_width = 2 * obs_dim + act_dim + 3
        host_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, pin_memory=True)
        host_pack_np = host_pack.numpy()
        dev_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, device=device)

        # Schedule: [eta_actor, eta_critic, alpha_cur, alpha_next, beta_cur, beta_next, k_cur]
        host_sched = torch.zeros(7, dtype=torch.float32, pin_memory=True)
        host_sched_np = host_sched.numpy()
        dev_sched = torch.zeros(7, dtype=torch.float32, device=device)

        host_logits = torch.zeros((args.num_envs, 2 * act_dim), dtype=torch.float32, pin_memory=True)
        host_logits_np = host_logits.numpy()
        dev_logits = torch.zeros((args.num_envs, 2 * act_dim), dtype=torch.float32, device=device)

        cur_obs_gpu = torch.zeros((args.num_envs, obs_dim), dtype=torch.float32, device=device)
        metrics_accum = torch.zeros(len(METRIC_NAMES), dtype=torch.float32, device=device)

        def _body_p1():
            dev_pack.copy_(host_pack, non_blocking=True)
            dev_sched.copy_(host_sched, non_blocking=True)
            p1_fn(cur_obs_gpu, dev_pack, dev_sched, dev_logits)
            host_logits.copy_(dev_logits, non_blocking=True)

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
            host_sched_np[:] = (base_eta_actor, base_eta_critic, args.alpha_upside, args.alpha_upside, args.psrl_beta, args.psrl_beta, args.k_base)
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

        def sample_host_beta_k(logits_np: np.ndarray, k_scalar: float):
            sp = np.logaddexp(0.0, logits_np, dtype=np.float32)
            conc = 1.0 + k_scalar * sp
            native_np = sampler.beta(conc[:, :act_dim], conc[:, act_dim:]).astype(np.float32)
            np.clip(native_np, SAMPLE_EPS, 1.0 - SAMPLE_EPS, out=native_np)
            return native_np, action_low + action_scale * native_np

        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        beta_init_t = torch.tensor(args.psrl_beta, dtype=torch.float32, device=device)

        def warmup_action(obs_np):
            with torch.no_grad():
                obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                logits_np = agent.actor.forward_only(agent.actor_input(obs_t, beta_init_t)).cpu().numpy()
            _, act_np = sample_host_beta_k(logits_np, args.k_base)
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
            dev_logits.copy_(agent.actor.forward_only(agent.actor_input(cur_obs_gpu, beta_init_t)))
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

        inv_total = 1.0 / float(num_steps_total)
        for step in range(1, num_steps_total + 1):
            tau_cur = max(1.0 - (step - 1.0) * inv_total, 0.0)
            tau_next = max(1.0 - step * inv_total, 0.0)
            k_cur = args.k_base + (args.k_exploit - args.k_base) * ((1.0 - tau_cur) ** args.k_harvest_power)

            with timer.span("rollout", use_cuda=False):
                native_np, env_action_np = sample_host_beta_k(host_logits_np, k_cur)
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

                host_sched_np[0] = base_eta_actor
                host_sched_np[1] = base_eta_critic
                host_sched_np[2] = args.alpha_upside * (tau_cur ** args.upside_budget_power)
                host_sched_np[3] = args.alpha_upside * (tau_next ** args.upside_budget_power)
                host_sched_np[4] = args.psrl_beta * (tau_cur ** args.psrl_budget_power)
                host_sched_np[5] = args.psrl_beta * (tau_next ** args.psrl_budget_power)
                host_sched_np[6] = k_cur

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
                    raise FloatingPointError(f"nonfinite SBOPO v4 metrics at step {global_step}: {bad}")
                for name, val in zip(METRIC_NAMES, avg_metrics):
                    writer.add_scalar(name, float(val), global_step)
                writer.add_scalar("bayes/alpha_tau", float(host_sched_np[2]), global_step)
                writer.add_scalar("bayes/beta_psrl_tau", float(host_sched_np[4]), global_step)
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
                        f"V_bar={avg_metrics[0]:.2f} sig_V={avg_metrics[1]:.3f} "
                        f"upside={avg_metrics[3]:.3f} lift={avg_metrics[4]:.4f} "
                        f"k={avg_metrics[16]:.2f} rew_ale={avg_metrics[17]:.3f} ent={avg_metrics[13]:.2f}"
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
