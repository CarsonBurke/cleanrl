# Streaming Bayes-Optimal Policy Optimization (SBOPO) v9 — Belief-Posterior tanh-Gaussian V-Trace PSRL.
#
# Synthesis of v1-v8 + benchmarks/reppo_rootcause (zero replay buffer, zero rollout buffer, zero BPTT,
# zero exogenous exploration schedule, zero param/sampling bloat, ~47k-57k GPU SPS on AMD gfx1201):
# 1. K Posterior Belief Particles {(mu_k(s), V_k(s))}_{k=1}^K (default K=4, 4 staggered envs/particle):
#    - V_k(s) = f_{V,k}(s) + beta_V * tanh(p_{V,k}(s)) with frozen bounded randomized priors.
#    - Pre-tanh mean network mu_k(s) (orthogonal init gain=0.35 -> <0.5% initial |a|>0.9, zero early flip,
#      yet hits crisp +-0.995 bang-bang torques cleanly without Beta's ~8.5k ceiling!).
# 2. Pure Belief-Driven Exploration Variance (ZERO free log_std schedule / ZERO entropy hack):
#    - At every state s and joint j, exploration std IS the Bayesian predictive posterior std across K:
#        sigma_belief(s) = clip(alpha_std * Std_k(mu_k(s)), sigma_min, sigma_max)
#      Large wherever belief particles disagree (even at 6M on newly discovered high-speed states!);
#      automatically collapses toward sigma_min wherever all K particles agree (near-zero noise tax!).
#    - Exact pre-tanh score function: grad_{mu_k} log pi_k(a_t|s_t) = (u_t - mu_k(s_t)) / sigma_belief^2.
# 3. Exact rho-Weighted Intentional V-Trace / Retrace(lambda=0.8) Sharing Across All 16 Staggered Envs
#    (plus pure on-policy --no-use-vtrace ablation and clean K=1 --mode ctrl_tanh control with dedicated
#    log_std Intentional optimizer to isolate Beta -> tanh-Gaussian vs K-particle Belief-PSRL).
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

    # Environment & lifetime budget
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8_000_000
    """total environment transitions"""
    num_envs: int = 16
    """parallel staggered environments (must be divisible by num_particles)"""
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync otherwise"""
    env_threads: int = 4
    """maximum physics threads per run"""
    staggered_starts: bool = True
    """stagger episode ages across parallel environments"""

    # Mode & Posterior Ensemble
    mode: str = "psrl_belief"
    """'psrl_belief' (K>=2 belief-std tanh-Gaussian PSRL) or 'ctrl_tanh' (K=1 learned-std tanh-Gaussian)"""
    num_particles: int = 4
    """number of posterior particles K (forced to 1 in ctrl_tanh)"""
    hidden_dim: int = 128
    """hidden width for actor(s) and critic(s)"""
    v_prior_scale: float = 0.5
    """bounded frozen randomized prior scale beta_V on V_k(s) in normalized reward-return units"""
    actor_init_gain: float = 0.35
    """orthogonal init gain on actor output (safe initial spread ~0.25-0.35 -> 0% early back-flip!)"""

    # Belief-Driven Predictive Variance (ZERO exogenous schedule!)
    alpha_std: float = 1.25
    """Bayesian predictive multiplier on Std_k(mu_k(s)) in psrl_belief mode"""
    sigma_min: float = 0.08
    """numerical floor on pre-tanh exploration std"""
    sigma_max: float = 0.70
    """upper bound on pre-tanh std (stays safely below 1.08 back-flip regime)"""
    ctrl_init_std: float = 0.35
    """initial pre-tanh std in ctrl_tanh mode"""
    ctrl_eta_ls: float = 0.05
    """dedicated Intentional step-size for ctrl_tanh log_std (avoids 1/19596 starvation!)"""
    mu_deadzone: float = 3.0
    """dead-zone threshold on |mu_k| (|tanh(3.0)| = 0.995 has exact zero drag)"""
    mu_reg: float = 1e-3
    """gentle L2 pullback outside |mu_k| > mu_deadzone"""

    # Core Intentional TD(lambda=0.8) + V-Trace / Retrace
    gamma: float = 0.99
    """discount factor"""
    trace_lambda: float = 0.8
    """eligibility trace decay lambda for BOTH V_k and mu_k"""
    use_vtrace: bool = True
    """in psrl_belief: share all 16 envs across K particles via tempered truncated importance ratio"""
    rho_temp: float = 0.25
    """exponent on 6D importance ratio (1.0=exact 6D product, 0.25=geometric-mean tempering preventing 6D collapse)"""
    rho_min_log: float = -8.0
    """lower clamp on log importance ratio"""
    eta_critic: float = 0.25
    """base Intentional step-size target for V_k"""
    eta_actor: float = 0.25
    """base Intentional step-size target for actor"""
    eta_scale_power: float = 0.5
    """N**eta_scale_power scaling on Intentional eta (matches sbopo_v2_ctrl_n16_k4)"""
    rms_beta: float = 0.999
    """EMA beta for Intentional diagonal RMS preconditioner"""
    delta_ema_beta: float = 0.9998
    """EMA beta for 20*RMS TD clipping"""
    delta_clip_mult: float = 20.0
    """Intentional TD clipping multiplier in RMS units"""
    reward_norm: bool = True
    """use VectorRewardNorm (exact sbopo_v2 parity; passing terms only!)"""
    reward_scale: float = 0.1
    """constant reward scale when reward_norm=False"""
    critic_wd: float = 1e-4
    """light prior-anchoring weight decay on V_k"""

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
    if args.mode not in {"psrl_belief", "ctrl_tanh"}:
        raise ValueError(f"unknown mode: {args.mode}")
    if args.mode == "ctrl_tanh":
        args.num_particles = 1
        args.v_prior_scale = 0.0
        args.use_vtrace = False
    else:
        if args.num_particles < 2:
            raise ValueError("psrl_belief requires num_particles >= 2")
        if args.num_envs % args.num_particles != 0:
            raise ValueError("num_envs must be divisible by num_particles")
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


class BatchedActorEnsemble(nn.Module):
    """K batched pre-tanh mean MLPs {mu_k(s)}_{k=1}^K with exact per-sample and batch flat grads."""

    def __init__(self, obs_dim: int, hidden_dim: int, act_dim: int, num_particles: int, out_gain: float = 0.35):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.act_dim = act_dim
        self.K = num_particles
        self.head_shapes = (
            (obs_dim, hidden_dim),
            (1, hidden_dim),
            (hidden_dim, hidden_dim),
            (1, hidden_dim),
            (hidden_dim, act_dim),
            (1, act_dim),
        )
        offsets = []
        off = 0
        for s in self.head_shapes:
            sz = math.prod(s)
            offsets.append((off, off + sz))
            off += sz
        self.head_offsets = tuple(offsets)
        self.params_per_head = off

        w1 = torch.zeros(self.K, obs_dim, hidden_dim)
        b1 = torch.zeros(self.K, 1, hidden_dim)
        w2 = torch.zeros(self.K, hidden_dim, hidden_dim)
        b2 = torch.zeros(self.K, 1, hidden_dim)
        w3 = torch.zeros(self.K, hidden_dim, act_dim)
        b3 = torch.zeros(self.K, 1, act_dim)
        for k in range(self.K):
            nn.init.orthogonal_(w1[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w2[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w3[k], gain=out_gain)
        flat_init = torch.cat((
            w1.reshape(self.K, -1),
            b1.reshape(self.K, -1),
            w2.reshape(self.K, -1),
            b2.reshape(self.K, -1),
            w3.reshape(self.K, -1),
            b3.reshape(self.K, -1),
        ), dim=1)
        self.flat_p = nn.Parameter(flat_init)

    def views(self):
        fp = self.flat_p
        K = self.K
        o = self.head_offsets
        return (
            fp[:, o[0][0]:o[0][1]].view(K, self.obs_dim, self.hidden_dim),
            fp[:, o[1][0]:o[1][1]].view(K, 1, self.hidden_dim),
            fp[:, o[2][0]:o[2][1]].view(K, self.hidden_dim, self.hidden_dim),
            fp[:, o[3][0]:o[3][1]].view(K, 1, self.hidden_dim),
            fp[:, o[4][0]:o[4][1]].view(K, self.hidden_dim, self.act_dim),
            fp[:, o[5][0]:o[5][1]].view(K, 1, self.act_dim),
        )

    def forward_only(self, obs: torch.Tensor) -> torch.Tensor:
        w1, b1, w2, b2, w3, b3 = self.views()
        x_k = obs.unsqueeze(0).expand(self.K, -1, -1)
        n1, _ = _ln_forward(torch.bmm(x_k, w1) + b1)
        n2, _ = _ln_forward(torch.bmm(F.silu(n1), w2) + b2)
        return torch.bmm(F.silu(n2), w3) + b3

    def forward_cache(self, obs: torch.Tensor):
        w1, b1, w2, b2, w3, b3 = self.views()
        x_k = obs.unsqueeze(0).expand(self.K, -1, -1) if obs.ndim == 2 else obs
        n1, rstd1 = _ln_forward(torch.bmm(x_k, w1) + b1)
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(torch.bmm(h1, w2) + b2)
        h2, dact2 = _silu_and_deriv(n2)
        mu = torch.bmm(h2, w3) + b3
        return mu, (x_k, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2)

    def per_sample_flat_grad(self, dmu_kba: torch.Tensor, cache) -> torch.Tensor:
        _, _, w2, _, w3, _ = self.views()
        K = self.K
        x_k, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        B = x_k.shape[1]
        dw3 = (h2.unsqueeze(-1) * dmu_kba.unsqueeze(-2)).reshape(K, B, -1)
        dh2 = torch.bmm(dmu_kba, w3.transpose(1, 2))
        du2 = _ln_backward(dh2 * dact2, n2, rstd2)
        dw2 = (h1.unsqueeze(-1) * du2.unsqueeze(-2)).reshape(K, B, -1)
        dh1 = torch.bmm(du2, w2.transpose(1, 2))
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)
        dw1 = (x_k.unsqueeze(-1) * du1.unsqueeze(-2)).reshape(K, B, -1)
        return torch.cat((dw1, du1, dw2, du2, dw3, dmu_kba), dim=2)

    def batch_flat_grad(self, dmu_kba: torch.Tensor, cache) -> torch.Tensor:
        """Fast batch grad (K, P_a) without materializing (K, B, P_a) (for mu_pull regularizer!)."""
        _, _, w2, _, w3, _ = self.views()
        K = self.K
        x_k, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        dw3 = torch.bmm(h2.transpose(1, 2), dmu_kba).reshape(K, -1)
        db3 = dmu_kba.sum(dim=1)
        dh2 = torch.bmm(dmu_kba, w3.transpose(1, 2))
        du2 = _ln_backward(dh2 * dact2, n2, rstd2)
        dw2 = torch.bmm(h1.transpose(1, 2), du2).reshape(K, -1)
        db2 = du2.sum(dim=1)
        dh1 = torch.bmm(du2, w2.transpose(1, 2))
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)
        dw1 = torch.bmm(x_k.transpose(1, 2), du1).reshape(K, -1)
        db1 = du1.sum(dim=1)
        return torch.cat((dw1, db1, dw2, db2, dw3, db3), dim=1)


class PriorScalarVEnsemble(nn.Module):
    """K-head Randomized-Prior State-Value Ensemble V_k(s) = f_{V,k}(s) + beta_V * tanh(p_{V,k}(s))."""

    def __init__(self, obs_dim: int, hidden_dim: int, num_particles: int, prior_scale: float):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.K = num_particles
        self.prior_scale = float(prior_scale)
        self.head_shapes = (
            (obs_dim, hidden_dim),
            (1, hidden_dim),
            (hidden_dim, hidden_dim),
            (1, hidden_dim),
            (hidden_dim, 1),
            (1, 1),
        )
        offsets = []
        off = 0
        for s in self.head_shapes:
            sz = math.prod(s)
            offsets.append((off, off + sz))
            off += sz
        self.head_offsets = tuple(offsets)
        self.params_per_head = off

        w1 = torch.zeros(self.K, obs_dim, hidden_dim)
        b1 = torch.zeros(self.K, 1, hidden_dim)
        w2 = torch.zeros(self.K, hidden_dim, hidden_dim)
        b2 = torch.zeros(self.K, 1, hidden_dim)
        w3 = torch.zeros(self.K, hidden_dim, 1)
        b3 = torch.zeros(self.K, 1, 1)
        pw1 = torch.zeros(self.K, obs_dim, hidden_dim)
        pb1 = torch.zeros(self.K, 1, hidden_dim)
        pw2 = torch.zeros(self.K, hidden_dim, hidden_dim)
        pb2 = torch.zeros(self.K, 1, hidden_dim)
        pw3 = torch.zeros(self.K, hidden_dim, 1)
        pb3 = torch.zeros(self.K, 1, 1)
        for k in range(self.K):
            nn.init.orthogonal_(w1[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w2[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w3[k], gain=0.1 if prior_scale > 0.0 else 1.0)
            nn.init.orthogonal_(pw1[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(pw2[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(pw3[k], gain=1.5)

        flat_init = torch.cat((
            w1.reshape(self.K, -1),
            b1.reshape(self.K, -1),
            w2.reshape(self.K, -1),
            b2.reshape(self.K, -1),
            w3.reshape(self.K, -1),
            b3.reshape(self.K, -1),
        ), dim=1)
        self.flat_p = nn.Parameter(flat_init)
        self.register_buffer("pw1", pw1)
        self.register_buffer("pb1", pb1)
        self.register_buffer("pw2", pw2)
        self.register_buffer("pb2", pb2)
        self.register_buffer("pw3", pw3)
        self.register_buffer("pb3", pb3)

    def views(self):
        fp = self.flat_p
        K = self.K
        o = self.head_offsets
        return (
            fp[:, o[0][0]:o[0][1]].view(K, self.obs_dim, self.hidden_dim),
            fp[:, o[1][0]:o[1][1]].view(K, 1, self.hidden_dim),
            fp[:, o[2][0]:o[2][1]].view(K, self.hidden_dim, self.hidden_dim),
            fp[:, o[3][0]:o[3][1]].view(K, 1, self.hidden_dim),
            fp[:, o[4][0]:o[4][1]].view(K, self.hidden_dim, 1),
            fp[:, o[5][0]:o[5][1]].view(K, 1, 1),
        )

    def _prior_k(self, x_k: torch.Tensor) -> torch.Tensor:
        if self.prior_scale <= 0.0:
            return torch.zeros(x_k.shape[:2], device=x_k.device, dtype=x_k.dtype)
        n1, _ = _ln_forward(torch.bmm(x_k, self.pw1) + self.pb1)
        n2, _ = _ln_forward(torch.bmm(F.silu(n1), self.pw2) + self.pb2)
        u = (F.silu(n2) * self.pw3.transpose(1, 2)).sum(dim=-1) + self.pb3.squeeze(-1)
        return self.prior_scale * torch.tanh(u)

    def forward_only(self, obs: torch.Tensor) -> torch.Tensor:
        x_k = obs.unsqueeze(0).expand(self.K, -1, -1) if obs.ndim == 2 else obs
        w1, b1, w2, b2, w3, b3 = self.views()
        n1, _ = _ln_forward(torch.bmm(x_k, w1) + b1)
        n2, _ = _ln_forward(torch.bmm(F.silu(n1), w2) + b2)
        f = (F.silu(n2) * w3.transpose(1, 2)).sum(dim=-1) + b3.squeeze(-1)
        return f + self._prior_k(x_k)

    def forward_cache(self, obs: torch.Tensor):
        x_k = obs.unsqueeze(0).expand(self.K, -1, -1) if obs.ndim == 2 else obs
        w1, b1, w2, b2, w3, b3 = self.views()
        n1, rstd1 = _ln_forward(torch.bmm(x_k, w1) + b1)
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(torch.bmm(h1, w2) + b2)
        h2, dact2 = _silu_and_deriv(n2)
        f = (h2 * w3.transpose(1, 2)).sum(dim=-1) + b3.squeeze(-1)
        return f + self._prior_k(x_k), (x_k, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2)

    def per_sample_unit_flat_grad(self, cache) -> torch.Tensor:
        _, _, w2, _, w3, _ = self.views()
        K = self.K
        x_k, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        B = x_k.shape[1]
        du2 = _ln_backward(w3.transpose(1, 2) * dact2, n2, rstd2)
        dw2 = (h1.unsqueeze(-1) * du2.unsqueeze(-2)).reshape(K, B, -1)
        dh1 = torch.bmm(du2, w2.transpose(1, 2))
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)
        dw1 = (x_k.unsqueeze(-1) * du1.unsqueeze(-2)).reshape(K, B, -1)
        db3 = torch.ones((K, B, 1), device=x_k.device, dtype=x_k.dtype)
        return torch.cat((dw1, du1, dw2, du2, h2, db3), dim=2)


class BatchedIntentionalTraceOptimizer(nn.Module):
    """rho-Weighted Intentional Updates with exact Munos Retrace(lambda) & adaptive n_eff scaling!"""

    def __init__(self, num_heads: int, params_per_head: int, trace_envs: int, gamma_lambda: float, rms_beta: float = 0.999, eps: float = 1e-8):
        super().__init__()
        self.K = num_heads
        self.trace_envs = trace_envs
        self.inv_sqrt_n = 1.0 / math.sqrt(float(trace_envs))
        self.gamma_lambda = float(gamma_lambda)
        self.rms_beta = float(rms_beta)
        self.eps = float(eps)
        self.register_buffer("trace", torch.zeros((num_heads, trace_envs, params_per_head), dtype=torch.float32))
        self.register_buffer("nu", torch.zeros((num_heads, params_per_head), dtype=torch.float32))
        self.register_buffer("sigma_bar", torch.zeros((num_heads,), dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.float32))

    def step(
        self,
        flat_p: nn.Parameter,
        g_kbp: torch.Tensor,
        deltas_kb: torch.Tensor,
        done_kb: torch.Tensor,
        eta: torch.Tensor,
        wd: float = 0.0,
        rho_cut_kb: torch.Tensor | None = None,
        extra_grad_kp: torch.Tensor | None = None,
    ):
        self.step_count.add_(1.0)
        bc_nu = 1.0 - self.rms_beta ** self.step_count
        bc_sig = (
            1.0 - self.gamma_lambda ** self.step_count
            if self.gamma_lambda > 0.0
            else torch.ones_like(self.step_count)
        )
        if rho_cut_kb is not None:
            # Weight nu, z_rms, u, delta_rms by rho^2 / n_eff so off-policy outliers NEVER inflate nu!
            w_kb = rho_cut_kb.square()                                       # (K, B)
            n_eff = w_kb.sum(dim=1).clamp_min(1.0)                           # (K,)
            inv_n_eff = 1.0 / n_eff                                          # (K,)
            g_sq_mean = (g_kbp.square() * w_kb.unsqueeze(2)).sum(dim=1) * inv_n_eff.unsqueeze(1)
            self.nu.mul_(self.rms_beta).add_(g_sq_mean, alpha=1.0 - self.rms_beta)
            rho = 1.0 / (torch.sqrt(self.nu / bc_nu) + self.eps)
            self.trace.mul_(self.gamma_lambda).add_(g_kbp).mul_(rho_cut_kb.unsqueeze(2))
            sigma_t = (g_sq_mean * rho).sum(dim=1)
            z_rho_z = ((self.trace.square().sum(dim=1) * inv_n_eff.unsqueeze(1)) * rho).sum(dim=1)
            u_pg = (self.trace * deltas_kb.unsqueeze(2)).sum(dim=1) * inv_n_eff.unsqueeze(1)
            delta_rms = torch.sqrt((deltas_kb.square() * w_kb).sum(dim=1) * inv_n_eff + 1e-12)
            inv_sqrt_neff = torch.rsqrt(n_eff)
        else:
            g_sq_mean = g_kbp.square().mean(dim=1)
            self.nu.mul_(self.rms_beta).add_(g_sq_mean, alpha=1.0 - self.rms_beta)
            rho = 1.0 / (torch.sqrt(self.nu / bc_nu) + self.eps)
            self.trace.mul_(self.gamma_lambda).add_(g_kbp)
            sigma_t = (g_sq_mean * rho).sum(dim=1)
            z_rho_z = (self.trace.square().mean(dim=1) * rho).sum(dim=1)
            u_pg = (self.trace * deltas_kb.unsqueeze(2)).mean(dim=1)
            delta_rms = torch.sqrt(deltas_kb.square().mean(dim=1) + 1e-12)
            inv_sqrt_neff = self.inv_sqrt_n

        u_rho_u = (u_pg.square() * rho).sum(dim=1)
        if self.gamma_lambda > 0.0:
            self.sigma_bar.mul_(self.gamma_lambda).add_(sigma_t, alpha=1.0 - self.gamma_lambda)
            sigma_bar_hat = self.sigma_bar / bc_sig
        else:
            self.sigma_bar.copy_(sigma_t)
            sigma_bar_hat = sigma_t
        z_rms = torch.sqrt(z_rho_z + 1e-12)
        u_norm = torch.sqrt(u_rho_u + 1e-12)
        eff_scale = torch.maximum(u_norm / delta_rms.clamp_min(1e-6), z_rms * inv_sqrt_neff)
        alpha_eff = eta / (torch.sqrt(sigma_bar_hat + 1e-12) * eff_scale + self.eps)
        if wd > 0.0:
            flat_p.mul_(1.0 - wd)
        u_total = u_pg + extra_grad_kp if extra_grad_kp is not None else u_pg
        flat_p.add_(alpha_eff.unsqueeze(1) * (rho * u_total))
        self.trace.mul_((~done_kb).to(dtype=flat_p.dtype).unsqueeze(2))
        return alpha_eff.mean(), (u_norm / (delta_rms * z_rms + 1e-12)).mean()


class SBOPOv9Agent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, args: Args):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.args = args
        self.K = args.num_particles
        self.envs_per_k = args.num_envs // self.K
        self.is_ctrl = args.mode == "ctrl_tanh"
        self.trace_envs = args.num_envs if (self.is_ctrl or args.use_vtrace) else self.envs_per_k

        self.actor = BatchedActorEnsemble(obs_dim, args.hidden_dim, act_dim, self.K, out_gain=args.actor_init_gain)
        self.critic = PriorScalarVEnsemble(obs_dim, args.hidden_dim, self.K, args.v_prior_scale)

        gl = args.gamma * args.trace_lambda
        self.actor_opt = BatchedIntentionalTraceOptimizer(self.K, self.actor.params_per_head, self.trace_envs, gl, args.rms_beta)
        self.critic_opt = BatchedIntentionalTraceOptimizer(self.K, self.critic.params_per_head, self.trace_envs, gl, args.rms_beta)

        if self.is_ctrl:
            # Dedicated log_std parameter & optimizer (prevents 1/19596 step starvation in ctrl_tanh!)
            self.ctrl_log_std = nn.Parameter(torch.full((1, act_dim), math.log(args.ctrl_init_std), dtype=torch.float32))
            self.ls_opt = BatchedIntentionalTraceOptimizer(1, act_dim, self.trace_envs, gl, args.rms_beta)
        else:
            self.ctrl_log_std = None
            self.ls_opt = None

        env_hyp = torch.arange(args.num_envs, dtype=torch.long) % self.K
        self.register_buffer("env_hyp_idx", env_hyp)
        k_env_idx = torch.stack([
            torch.arange(k, args.num_envs, self.K, dtype=torch.long) for k in range(self.K)
        ], dim=0)
        self.register_buffer("k_env_idx", k_env_idx)

        self.register_buffer("delta_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.float32))


METRIC_NAMES = (
    "critic/V_bar",
    "critic/V_spread",
    "critic/td_rms",
    "critic/alpha_eff",
    "critic/coherence",
    "actor/alpha_eff",
    "actor/coherence",
    "actor/act_abs_mean",
    "actor/mu_rms",
    "belief/sigma_belief",
    "belief/mu_spread_rms",
    "belief/rho_mean",
)


def build_two_phase_fns(agent: SBOPOv9Agent, args: Args, device: torch.device):
    B = args.num_envs
    K = agent.K
    obs_dim = agent.obs_dim
    act_dim = agent.act_dim
    env_arange = torch.arange(B, device=device)
    k_arange = torch.arange(K, device=device)
    own_mask = (agent.env_hyp_idx.unsqueeze(0) == k_arange.unsqueeze(1))
    log_s_min = math.log(args.sigma_min)
    log_s_max = math.log(args.sigma_max)

    cache_bufs = {
        "obs_prev": torch.zeros((B, obs_dim), device=device),
        "boot_obs": torch.zeros((B, obs_dim), device=device),
        "u_prev": torch.zeros((B, act_dim), device=device),
        "mu_beh_prev": torch.zeros((B, act_dim), device=device),
        "std_beh_prev": torch.zeros((B, act_dim), device=device),
        "reward": torch.zeros((B,), device=device),
        "done": torch.zeros((B,), dtype=torch.bool, device=device),
        "not_term": torch.zeros((B,), device=device),
        "sched": torch.zeros((3,), device=device),  # [eta_critic, eta_actor, eta_ls]
    }

    def _compute_std_from_mu(mu_kba: torch.Tensor):
        if agent.is_ctrl:
            std_ba = torch.exp(agent.ctrl_log_std.clamp(log_s_min, log_s_max)).expand(mu_kba.shape[1], -1)
            mu_spread = torch.zeros((), device=device, dtype=torch.float32)
            return std_ba, mu_spread
        mu_var = mu_kba.var(dim=0, unbiased=True)
        mu_std = torch.sqrt(mu_var + 1e-8)
        std_ba = (args.alpha_std * mu_std).clamp(args.sigma_min, args.sigma_max)
        return std_ba, torch.sqrt(mu_var.mean() + 1e-12)

    @torch.no_grad()
    def phase1_fn(
        cur_obs: torch.Tensor,
        dev_pack: torch.Tensor,   # [boot_obs | next_obs | u_prev | mu_beh_prev | std_beh_prev | reward | term | trunc]
        dev_sched: torch.Tensor,  # [eta_critic, eta_actor, eta_ls]
        dev_pol_out: torch.Tensor,  # (B, 2 * act_dim): [mu_exec | std_exec]
    ):
        o1 = obs_dim
        o2 = 2 * obs_dim
        o3 = o2 + act_dim
        o4 = o3 + act_dim
        o5 = o4 + act_dim
        boot_obs = dev_pack[:, :o1]
        next_obs = dev_pack[:, o1:o2]
        u_prev = dev_pack[:, o2:o3]
        mu_beh_prev = dev_pack[:, o3:o4]
        std_beh_prev = dev_pack[:, o4:o5]
        reward = dev_pack[:, o5]
        terminated = dev_pack[:, o5 + 1] > 0.5
        truncated = dev_pack[:, o5 + 2] > 0.5

        done = terminated | truncated
        not_term = (~terminated).to(dtype=torch.float32)

        cache_bufs["obs_prev"].copy_(cur_obs)
        cache_bufs["boot_obs"].copy_(boot_obs)
        cache_bufs["u_prev"].copy_(u_prev)
        cache_bufs["mu_beh_prev"].copy_(mu_beh_prev)
        cache_bufs["std_beh_prev"].copy_(std_beh_prev)
        cache_bufs["reward"].copy_(reward)
        cache_bufs["done"].copy_(done)
        cache_bufs["not_term"].copy_(not_term)
        cache_bufs["sched"].copy_(dev_sched)

        mu_next_kba = agent.actor.forward_only(next_obs)
        std_next_ba, _ = _compute_std_from_mu(mu_next_kba)
        dev_pol_out[:, :act_dim].copy_(mu_next_kba[agent.env_hyp_idx, env_arange])
        dev_pol_out[:, act_dim:].copy_(std_next_ba)
        cur_obs.copy_(next_obs)

    @torch.no_grad()
    def phase2_fn(metrics_accum: torch.Tensor):
        obs_prev = cache_bufs["obs_prev"]
        boot_obs = cache_bufs["boot_obs"]
        u_prev = cache_bufs["u_prev"]
        mu_beh_prev = cache_bufs["mu_beh_prev"]
        std_beh_prev = cache_bufs["std_beh_prev"]
        reward = cache_bufs["reward"]
        done = cache_bufs["done"]
        not_term = cache_bufs["not_term"]
        eta_c_t = cache_bufs["sched"][0]
        eta_a_t = cache_bufs["sched"][1]
        eta_ls_t = cache_bufs["sched"][2]

        agent.step_count.add_(1.0)
        b_ema = args.delta_ema_beta
        bc_d = 1.0 - b_ema ** agent.step_count

        if agent.is_ctrl or args.use_vtrace:
            v_next_kb = agent.critic.forward_only(boot_obs)
            v_cur_kb, v_cache = agent.critic.forward_cache(obs_prev)
            delta_kb = reward.unsqueeze(0) + args.gamma * not_term.unsqueeze(0) * v_next_kb - v_cur_kb

            agent.delta_msq.mul_(b_ema).add_(delta_kb.square().mean(), alpha=1.0 - b_ema)
            td_rms = torch.sqrt((agent.delta_msq / bc_d).clamp_min(NORM_FLOOR))
            clip_lim = args.delta_clip_mult * td_rms
            delta_clip = delta_kb.clamp(-clip_lim, clip_lim)

            mu_kba, act_cache = agent.actor.forward_cache(obs_prev)
            std_ba, mu_spread = _compute_std_from_mu(mu_kba)
            std_kba = std_ba.unsqueeze(0)

            if agent.is_ctrl:
                rho_cut_kb = None
                rho_mean = torch.ones((), device=device, dtype=torch.float32)
            else:
                # Exact timestep-matched tempered truncated importance ratio min(1, (pi_k / pi_beh)^rho_temp)!
                inv_var_beh = 1.0 / (std_beh_prev.square() + 1e-8)
                inv_var_cur = 1.0 / (std_ba.square() + 1e-8)
                log_p_k = -0.5 * ((u_prev.unsqueeze(0) - mu_kba).square() * inv_var_cur.unsqueeze(0)).sum(dim=-1)
                log_p_beh = -0.5 * ((u_prev - mu_beh_prev).square() * inv_var_beh).sum(dim=-1)
                log_std_diff = (torch.log(std_beh_prev + 1e-8) - torch.log(std_ba + 1e-8)).sum(dim=-1).unsqueeze(0)
                log_ratio = (args.rho_temp * (log_p_k - log_p_beh.unsqueeze(0) + log_std_diff)).clamp(args.rho_min_log, 0.0)
                rho_cut_kb = torch.where(own_mask, torch.ones_like(log_ratio), torch.exp(log_ratio))
                rho_mean = rho_cut_kb.mean()

            done_kb = done.unsqueeze(0).expand(K, -1)
            v_grads = agent.critic.per_sample_unit_flat_grad(v_cache)
            c_alpha, c_coh = agent.critic_opt.step(
                agent.critic.flat_p, v_grads, delta_clip, done_kb, eta_c_t,
                wd=args.critic_wd * 0.01, rho_cut_kb=rho_cut_kb,
            )

            diff_u = u_prev.unsqueeze(0) - mu_kba
            inv_var = 1.0 / (std_kba.square() + 1e-8)
            dmu_score = diff_u * inv_var
            act_grads = agent.actor.per_sample_flat_grad(dmu_score, act_cache)
            if args.mu_reg > 0.0:
                mu_pull = (-args.mu_reg / float(B)) * F.relu(mu_kba.abs() - args.mu_deadzone) * torch.sign(mu_kba)
                reg_k = agent.actor.batch_flat_grad(mu_pull, act_cache)
            else:
                reg_k = None
            a_alpha, a_coh = agent.actor_opt.step(
                agent.actor.flat_p, act_grads, delta_clip, done_kb, eta_a_t,
                rho_cut_kb=rho_cut_kb, extra_grad_kp=reg_k,
            )

            if agent.is_ctrl:
                # Dedicated log_std Intentional update (zero mask bias, clean parameter clamp!)
                dls_score = diff_u.square() * inv_var - 1.0
                agent.ls_opt.step(agent.ctrl_log_std, dls_score, delta_clip, done_kb, eta_ls_t)
                agent.ctrl_log_std.clamp_(log_s_min, log_s_max)

            v_bar = v_cur_kb.mean()
            v_spread = torch.sqrt(v_cur_kb.var(dim=0, unbiased=True).mean() + 1e-12) if K > 1 else torch.zeros((), device=device)
            sigma_log = std_ba.mean()
            act_abs = torch.tanh(mu_kba).abs().mean()
            mu_rms = torch.sqrt(mu_kba.square().mean() + 1e-12)
        else:
            # Pure on-policy per-particle dedicated envs (K, envs_per_k)
            idx = agent.k_env_idx
            obs_own = obs_prev[idx]
            boot_own = boot_obs[idx]
            u_own = u_prev[idx]
            r_own = reward[idx]
            done_own = done[idx]
            nt_own = not_term[idx]

            v_next_own = agent.critic.forward_only(boot_own)
            v_cur_own, v_cache = agent.critic.forward_cache(obs_own)
            delta_own = r_own + args.gamma * nt_own * v_next_own - v_cur_own

            agent.delta_msq.mul_(b_ema).add_(delta_own.square().mean(), alpha=1.0 - b_ema)
            td_rms = torch.sqrt((agent.delta_msq / bc_d).clamp_min(NORM_FLOOR))
            clip_lim = args.delta_clip_mult * td_rms
            delta_clip = delta_own.clamp(-clip_lim, clip_lim)

            v_grads = agent.critic.per_sample_unit_flat_grad(v_cache)
            c_alpha, c_coh = agent.critic_opt.step(
                agent.critic.flat_p, v_grads, delta_clip, done_own, eta_c_t, wd=args.critic_wd * 0.01
            )

            mu_all_kba = agent.actor.forward_only(obs_prev)
            std_all_ba, mu_spread = _compute_std_from_mu(mu_all_kba)
            std_own = std_all_ba[idx]

            mu_own, act_cache = agent.actor.forward_cache(obs_own)
            dmu_score = (u_own - mu_own) / (std_own.square() + 1e-8)
            act_grads = agent.actor.per_sample_flat_grad(dmu_score, act_cache)
            if args.mu_reg > 0.0:
                mu_pull = (-args.mu_reg / float(agent.envs_per_k)) * F.relu(mu_own.abs() - args.mu_deadzone) * torch.sign(mu_own)
                reg_k = agent.actor.batch_flat_grad(mu_pull, act_cache)
            else:
                reg_k = None
            a_alpha, a_coh = agent.actor_opt.step(
                agent.actor.flat_p, act_grads, delta_clip, done_own, eta_a_t, extra_grad_kp=reg_k
            )

            v_bar = v_cur_own.mean()
            v_spread = torch.sqrt(agent.critic.forward_only(obs_prev).var(dim=0, unbiased=True).mean() + 1e-12)
            sigma_log = std_all_ba.mean()
            act_abs = torch.tanh(mu_own).abs().mean()
            mu_rms = torch.sqrt(mu_own.square().mean() + 1e-12)
            rho_mean = torch.ones((), device=device, dtype=torch.float32)

        metrics_accum.add_(
            torch.stack((
                v_bar,
                v_spread,
                td_rms,
                c_alpha,
                c_coh,
                a_alpha,
                a_coh,
                act_abs,
                mu_rms,
                sigma_log,
                mu_spread,
                rho_mean,
            ))
        )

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
        action_mid = 0.5 * (action_high + action_low)
        action_half = 0.5 * (action_high - action_low)

        agent = SBOPOv9Agent(obs_dim, act_dim, args).to(device)
        p1_fn, p2_fn = build_two_phase_fns(agent, args, device)
        if args.compile:
            p1_fn = graph_compile(p1_fn)
            p2_fn = graph_compile(p2_fn)

        sampler = np.random.default_rng(args.seed)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, gamma=args.gamma) if args.reward_norm else None

        # Pack: [boot_obs | next_obs | u_prev | mu_beh_prev | std_beh_prev | reward | term | trunc]
        pack_width = 2 * obs_dim + 3 * act_dim + 3
        host_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, pin_memory=True)
        host_pack_np = host_pack.numpy()
        dev_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, device=device)

        host_sched = torch.zeros(3, dtype=torch.float32, pin_memory=True)
        host_sched_np = host_sched.numpy()
        dev_sched = torch.zeros(3, dtype=torch.float32, device=device)

        host_pol_out = torch.zeros((args.num_envs, 2 * act_dim), dtype=torch.float32, pin_memory=True)
        host_pol_out_np = host_pol_out.numpy()
        dev_pol_out = torch.zeros((args.num_envs, 2 * act_dim), dtype=torch.float32, device=device)

        cur_obs_gpu = torch.zeros((args.num_envs, obs_dim), dtype=torch.float32, device=device)
        metrics_accum = torch.zeros(len(METRIC_NAMES), dtype=torch.float32, device=device)

        def _body_p1():
            dev_pack.copy_(host_pack, non_blocking=True)
            dev_sched.copy_(host_sched, non_blocking=True)
            p1_fn(cur_obs_gpu, dev_pack, dev_sched, dev_pol_out)
            host_pol_out.copy_(dev_pol_out, non_blocking=True)

        def _body_p2():
            p2_fn(metrics_accum)

        eta_mult = float(agent.trace_envs) ** args.eta_scale_power
        base_eta_c = min(args.eta_critic * eta_mult, 0.8)
        base_eta_a = min(args.eta_actor * eta_mult, 0.8)
        base_eta_ls = min(args.ctrl_eta_ls * eta_mult, 0.25)

        g_p1 = None
        g_p2 = None
        pol_ready_event = torch.cuda.Event()
        if args.cuda_graph:
            init_state = {k: v.clone() for k, v in agent.state_dict().items()}
            init_rng = torch.cuda.get_rng_state(device)

            host_sched_np[:] = (base_eta_c, base_eta_a, base_eta_ls)
            host_pack_np[:, 2 * obs_dim + 2 * act_dim : 2 * obs_dim + 3 * act_dim] = 0.35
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
            with torch.cuda.graph(g_p2, stream=stream, pool=g_p1.pool()):
                _body_p2()
            stream.synchronize()
            torch.cuda.current_stream(device).wait_stream(stream)

            agent.load_state_dict(init_state)
            metrics_accum.zero_()
            torch.cuda.set_rng_state(init_rng, device)

        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(obs_np):
            u = sampler.standard_normal(size=(args.num_envs, act_dim), dtype=np.float32) * 0.35
            act_u = np.tanh(u)
            return (action_mid + action_half * act_u).reshape((args.num_envs,) + act_shape)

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
            mu0 = agent.actor.forward_only(cur_obs_gpu)
            if agent.is_ctrl:
                std0 = torch.exp(agent.ctrl_log_std).expand(args.num_envs, -1)
            else:
                std0 = (args.alpha_std * torch.sqrt(mu0.var(dim=0, unbiased=True) + 1e-8)).clamp(
                    args.sigma_min, args.sigma_max
                )
            dev_pol_out[:, :act_dim].copy_(mu0[agent.env_hyp_idx, torch.arange(args.num_envs, device=device)])
            dev_pol_out[:, act_dim:].copy_(std0)
        host_pol_out.copy_(dev_pol_out)
        torch.cuda.synchronize()

        accum_count = 0
        interval_start, interval_step = time.perf_counter(), global_step

        s_boot = slice(0, obs_dim)
        s_next = slice(obs_dim, 2 * obs_dim)
        s_u = slice(2 * obs_dim, 2 * obs_dim + act_dim)
        s_mu = slice(2 * obs_dim + act_dim, 2 * obs_dim + 2 * act_dim)
        s_std = slice(2 * obs_dim + 2 * act_dim, 2 * obs_dim + 3 * act_dim)
        i_rew = 2 * obs_dim + 3 * act_dim
        i_term = i_rew + 1
        i_trunc = i_rew + 2

        for step in range(1, num_steps_total + 1):
            with timer.span("rollout", use_cuda=False):
                mu_np = host_pol_out_np[:, :act_dim]
                std_np = host_pol_out_np[:, act_dim:]
                u_np = mu_np + sampler.standard_normal(size=(args.num_envs, act_dim), dtype=np.float32) * std_np
                act_scaled = np.tanh(u_np)
                env_action_np = action_mid + action_half * act_scaled
                host_pack_np[:, s_u] = u_np
                host_pack_np[:, s_mu] = mu_np
                host_pack_np[:, s_std] = std_np

            with timer.span("env", use_cuda=False):
                raw_obs, raw_reward, terms, truncs, infos = envs.step(env_action_np)

            with timer.span("normalize_transfer", use_cuda=False):
                next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                if rew_norm is not None:
                    # Pass terms ONLY (exact VectorRewardNorm & sbopo_v2 parity!)
                    norm_rew = rew_norm.normalize(raw_reward, terms)
                else:
                    norm_rew = raw_reward * args.reward_scale
                host_pack_np[:, s_boot] = transition_obs
                host_pack_np[:, s_next] = next_obs_np
                host_pack_np[:, i_rew] = norm_rew
                host_pack_np[:, i_term] = terms
                host_pack_np[:, i_trunc] = truncs

                host_sched_np[0] = base_eta_c
                host_sched_np[1] = base_eta_a
                host_sched_np[2] = base_eta_ls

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
                    pol_ready_event.record()
                    g_p2.replay()
                    pol_ready_event.synchronize()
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
                    raise FloatingPointError(f"nonfinite SBOPO v9 metrics at step {global_step}: {bad}")
                for name, val in zip(METRIC_NAMES, avg_metrics):
                    writer.add_scalar(name, float(val), global_step)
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
                        f"V={avg_metrics[0]:.2f} V_sp={avg_metrics[1]:.3f} td={avg_metrics[2]:.3f} "
                        f"sig_b={avg_metrics[9]:.3f} mu_sp={avg_metrics[10]:.3f} rho={avg_metrics[11]:.2f} "
                        f"act_abs={avg_metrics[7]:.2f} mu_rms={avg_metrics[8]:.2f}"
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
