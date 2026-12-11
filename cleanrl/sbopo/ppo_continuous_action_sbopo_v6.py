# Streaming Bayes-Optimal Policy Optimization (SBOPO) v6 — Scale-Invariant Belief-Driven Action-Value BAMDP.
#
# Core hypothesis (faithful to single-lifetime BAMDP: zero replay buffer, zero rollout buffer,
# zero BPTT, zero param/sampling bloat, and ZERO exogenous time-decayed exploration schedules):
# 1. Scale-Invariant PopArt-RMS Return Posterior {Q~_{R,k}(s, a)}_{k=1}^K (Skip-Action Randomized-Prior
#    Ensemble, K=8, hidden=128):
#    - Predicts RMS-normalized return Q~_{R,k} = f_k(s,a) + beta*p_k(s,a) ~ O(1), with true return
#      Q_{R,k} = q_rms * Q~_{R,k} and exact output-layer rescaling when q_rms updates.
#    - Keeps frozen prior epistemic variance ~0.36 strictly O(1) across returns from 0 to 18,000+
#      (never drowned out by tracking noise as Q grows 100x!).
#    - All K heads train on the EXACT same unbiased shared target (target_ep_rho=0, no compounded
#      LCB bias inside Bellman recursion), so f_k cancels p_k and sigma_epi -> 0 on visited (s,a)!
# 2. Decoupled Stationary Reward Mean & beta-NLL Aleatoric Variance Heads (hidden=64 each):
#    - Separate trunks prevent aleatoric gradients from corrupting reward prediction; beta-NLL
#      eliminates 1/v^2 blowup; variance updates are gated by (1 - snr_gate) so novel-state
#      epistemic surprises are NOT misattributed to aleatoric noise (kills slot-machine gambling).
# 3. Exact 1-Step Analytical IG + Multi-Step Information-Value Critic Q_I(s, a):
#    - Exact Gaussian Bayesian Information Gain: I(s,a;b_t) = 0.5*log(1 + sig_epi^2 / (rew_ale^2 + eps)).
#    - Actor differentiates directly through:
#        J_BAMDP = Q~_bar_R(s, a) + alpha(tau) * (w_loc * I(s, a; b_t) + Q_I(s, a))
#      combining ZERO-LAG analytical grad_a I(s,a;b_t) from q_ens with multi-step discounted
#      average future IG Q_I(s,a) backed up via (1-gamma)*I_{t+1} + gamma*Q_I_targ(s', mu').
# 4. Belief-Pure Execution (ZERO exogenous exploration noise schedule):
#    - 'belief_noise': finite-slope dead-zoned std = sigma_max * relu(I - I_floor) / (relu(I - I_floor) + I_0)
#      -> exact 0.0 noise tax in mastered states, automatically wakes up in newly discovered states!
#    - 'psrl_grad': ZERO white noise — single-pass per-head posterior gradient steering in pre-tanh
#      space, gated by epistemic SNR, normalized safely by sqrt(dg_diff^2 + dg_mean^2 + eps).
#    - 'pure_det': ZERO execution perturbation — 100% deterministic mu_theta(s) steered by exact
#      grad_a(Q~_bar_R + alpha(tau)*(w_loc*I + Q_I)).
#    - 'td3_ctrl': fixed-noise streaming TD3 control (Q_I=0, w_loc=0, mild LCB target) for attribution.
# 5. AMD ROCm gfx1201 Make-Fast Architecture:
#    - Phase 1 (CPU-blocking critical path): ONLY next-action forward (+ belief uncertainty eval).
#    - Phase 2 (100% overlapped with CPU envs.step()): Q_R, Q_I, rew/ale heads, AND actor update on
#      fresh b_{t+1}, sharing HIP Graph memory pool, with zero GPU RNG inside captured graphs!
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
from cleanrl.shared.vector_norm import VectorObsNorm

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

    # Core streaming Q(lambda) & PopArt-RMS critic
    gamma: float = 0.99
    """discount factor"""
    reward_scale: float = 0.1
    """constant stationary scale on raw rewards"""
    trace_lambda: float = 0.7
    """eligibility trace decay lambda for streaming Expected SARSA(lambda)"""
    trace_cut_sigma: float = 0.35
    """soft off-policy trace cutting width on ||a_exec - mu||_rms (0=disable)"""
    hidden_dim: int = 128
    """hidden width for actor, each Q_R head, and Q_I"""
    critic_heads: int = 8
    """number of randomized-prior Q_R ensemble heads K (K=8 halves chi^2 variance on gfx1201)"""
    critic_prior_scale: float = 1.0
    """frozen randomized prior scale beta_prior in O(1) PopArt-RMS normalized space"""
    critic_opt_mode: str = "intentional"
    """critic optimizer: 'intentional' (per-env Q(lambda) traces) or 'adamw' (TD(0) streaming AdamW)"""
    eta_critic: float = 0.25
    """base Intentional step-size target per Q-head"""
    eta_scale_power: float = 0.5
    """N**eta_scale_power scaling on eta_critic"""
    critic_lr: float = 1e-3
    """AdamW learning rate when critic_opt_mode=='adamw'"""
    critic_wd: float = 1e-4
    """prior-anchoring weight decay on Q-ensemble"""
    rms_beta: float = 0.99
    """EMA beta for Intentional diagonal RMS preconditioner (faster tracking than 0.999)"""
    delta_ema_beta: float = 0.9998
    """EMA beta for Intentional 20*RMS TD clipping"""
    delta_clip_mult: float = 20.0
    """Intentional TD clipping multiplier in RMS units"""
    popart_ema_beta: float = 0.999
    """EMA beta for PopArt-RMS return scale q_rms"""
    target_tau: float = 0.01
    """Polyak EMA rate for target Q_R and target actor"""
    qi_target_tau: float = 0.05
    """faster Polyak EMA rate for non-stationary target Q_I (prevents phantom-novelty lag)"""
    target_noise: float = 0.15
    """target policy smoothing std (gated by belief_std in BAMDP modes, constant in td3_ctrl)"""
    target_noise_clip: float = 0.4
    """target policy smoothing clip"""
    td3_target_lcb: float = 0.25
    """conservative target penalty used ONLY in td3_ctrl (0 in BAMDP to avoid compounded anti-expl bias)"""

    # Belief-Driven BAMDP Actor & Execution
    bamdp_mode: str = "belief_noise"
    """mode: 'belief_noise', 'psrl_grad', 'pure_det', or 'td3_ctrl'"""
    actor_lr: float = 1.5e-4
    """AdamW learning rate for deterministic tanh actor"""
    actor_grad_clip: float = 0.5
    """max L2 gradient norm for actor"""
    pre_tanh_reg: float = 1e-3
    """tiny pre-tanh L2 reg preventing dead saturation while allowing +-0.995 bang-bang torques"""
    policy_delay: int = 2
    """critic streaming steps per actor update"""
    actor_warmup_steps: int = 1000
    """streaming vector steps (~16k env steps) to fit initial belief before moving actor"""
    beta_info: float = 0.4
    """dimensionless exchange rate on unified O(1) information value (w_loc*I + Q_I)"""
    w_loc_ig: float = 0.25
    """weight on zero-lag exact analytical 1-step grad_a I(s, a; b_t)"""
    payback_frac: float = 0.05
    """finite-horizon payback timescale tau_0 / X in alpha(tau) = beta_info * tau / (tau + tau_0)"""
    belief_noise_max: float = 0.30
    """ceiling on belief-driven action std in 'belief_noise' mode"""
    belief_ig_floor: float = 0.03
    """dead-zone floor (nats) below which belief exploration noise is exact 0.0"""
    belief_ig_half: float = 0.25
    """half-saturation information gain (nats) for belief_noise"""
    psrl_grad_step: float = 0.35
    """pre-tanh step scale for belief-gated posterior gradient steering in 'psrl_grad' mode"""
    td3_ctrl_noise: float = 0.15
    """constant Gaussian noise std used ONLY in 'td3_ctrl' baseline"""

    # Decoupled Stationary Reward Mean & beta-NLL Aleatoric Variance Heads
    use_aleatoric: bool = True
    """train decoupled reward-mean & beta-NLL aleatoric heads for Gaussian IG I_t"""
    ale_hidden: int = 64
    """hidden width of decoupled reward-mean and aleatoric-variance MLPs"""
    ale_lr: float = 1e-3
    """AdamW lr for reward-mean and aleatoric-variance MLPs"""
    ale_eps: float = 1e-4
    """floor on standardized reward aleatoric variance"""
    ig_eps: float = 2e-2
    """floor in Gaussian IG denominator rew_ale_sq + ig_eps"""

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
    if args.bamdp_mode not in {"belief_noise", "psrl_grad", "pure_det", "td3_ctrl"}:
        raise ValueError(f"unknown bamdp_mode: {args.bamdp_mode}")
    if args.critic_opt_mode not in {"intentional", "adamw"}:
        raise ValueError(f"unknown critic_opt_mode: {args.critic_opt_mode}")
    if args.critic_heads < 2:
        raise ValueError("critic_heads must be >= 2")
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


class FlatMLP(nn.Module):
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


class FlatSkipActionScalarMLP(nn.Module):
    """Single-head Skip-Action scalar MLP Q_I(s, a) using fast 2D F.linear."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int, out_gain: float = 0.5):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.in1 = obs_dim + act_dim
        self.in2 = hidden_dim + act_dim
        self.hidden_dim = hidden_dim
        self.shapes = (
            (hidden_dim, self.in1),
            (hidden_dim,),
            (hidden_dim, self.in2),
            (hidden_dim,),
            (1, hidden_dim),
            (1,),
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
            w1, _, w2, _, w3, _ = self.views()
            nn.init.orthogonal_(w1, gain=math.sqrt(2.0))
            nn.init.orthogonal_(w2, gain=math.sqrt(2.0))
            if out_gain > 0.0:
                nn.init.orthogonal_(w3, gain=out_gain)

    def views(self):
        fp = self.flat_p
        return tuple(fp[a:b].view(s) for (a, b), s in zip(self.offsets, self.shapes))

    def polyak_update_from(self, src: "FlatSkipActionScalarMLP", tau: float):
        self.flat_p.mul_(1.0 - tau).add_(src.flat_p, alpha=tau)

    def forward_only(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        w1, b1, w2, b2, w3, b3 = self.views()
        x1 = torch.cat((obs, act), dim=-1)
        n1, _ = _ln_forward(F.linear(x1, w1, b1))
        h1a = torch.cat((F.silu(n1), act), dim=-1)
        n2, _ = _ln_forward(F.linear(h1a, w2, b2))
        return F.linear(F.silu(n2), w3, b3).squeeze(-1)

    def forward_cache(self, obs: torch.Tensor, act: torch.Tensor):
        w1, b1, w2, b2, w3, b3 = self.views()
        x1 = torch.cat((obs, act), dim=-1)
        n1, rstd1 = _ln_forward(F.linear(x1, w1, b1))
        h1, dact1 = _silu_and_deriv(n1)
        h1a = torch.cat((h1, act), dim=-1)
        n2, rstd2 = _ln_forward(F.linear(h1a, w2, b2))
        h2, dact2 = _silu_and_deriv(n2)
        y = F.linear(h2, w3, b3).squeeze(-1)
        return y, (x1, n1, rstd1, h1a, dact1, n2, rstd2, h2, dact2)

    def per_sample_unit_flat_grad(self, cache) -> torch.Tensor:
        w1, _, w2, _, w3, _ = self.views()
        H = self.hidden_dim
        x1, n1, rstd1, h1a, dact1, n2, rstd2, h2, dact2 = cache
        B = x1.shape[0]
        du2 = _ln_backward(w3 * dact2, n2, rstd2)
        dw2 = (du2.unsqueeze(-1) * h1a.unsqueeze(-2)).reshape(B, -1)
        dh1a = du2 @ w2
        du1 = _ln_backward(dh1a[:, :H] * dact1, n1, rstd1)
        dw1 = (du1.unsqueeze(-1) * x1.unsqueeze(-2)).reshape(B, -1)
        db3 = torch.ones((B, 1), device=x1.device, dtype=x1.dtype)
        return torch.cat((dw1, du1, dw2, du2, h2, db3), dim=1).unsqueeze(0)

    def batch_flat_grad(self, dy_b: torch.Tensor, cache) -> torch.Tensor:
        w1, _, w2, _, w3, _ = self.views()
        H = self.hidden_dim
        x1, n1, rstd1, h1a, dact1, n2, rstd2, h2, dact2 = cache
        dy = dy_b.unsqueeze(-1)
        dw3 = (dy.transpose(0, 1) @ h2).reshape(-1)
        db3 = dy_b.sum().unsqueeze(0)
        du2 = _ln_backward((dy @ w3) * dact2, n2, rstd2)
        dw2 = (du2.transpose(0, 1) @ h1a).reshape(-1)
        db2 = du2.sum(dim=0)
        dh1a = du2 @ w2
        du1 = _ln_backward(dh1a[:, :H] * dact1, n1, rstd1)
        dw1 = (du1.transpose(0, 1) @ x1).reshape(-1)
        db1 = du1.sum(dim=0)
        return torch.cat((dw1, db1, dw2, db2, dw3, db3), dim=0)

    def action_grad(self, dJ_dy: torch.Tensor, cache) -> torch.Tensor:
        w1, _, w2, _, w3, _ = self.views()
        H = self.hidden_dim
        _, n1, rstd1, _, dact1, n2, rstd2, _, dact2 = cache
        du2 = _ln_backward((dJ_dy.unsqueeze(-1) @ w3) * dact2, n2, rstd2)
        dh1a = du2 @ w2
        da_skip = dh1a[:, H:]
        du1 = _ln_backward(dh1a[:, :H] * dact1, n1, rstd1)
        dx1 = du1 @ w1
        return da_skip + dx1[:, self.obs_dim :]


class SkipActionQEnsemble(nn.Module):
    """K-head Skip-Action Randomized-Prior Q-Ensemble Q~_{R,k}(s, a) = f_k(s, a) + beta * p_k(s, a)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int, num_heads: int, prior_scale: float):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.in1 = obs_dim + act_dim
        self.in2 = hidden_dim + act_dim
        self.hidden_dim = hidden_dim
        self.K = num_heads
        self.prior_scale = float(prior_scale)
        self.use_prior = prior_scale > 0.0
        self.K_all = 2 * num_heads if self.use_prior else num_heads

        self.head_shapes = (
            (self.in1, hidden_dim),
            (1, hidden_dim),
            (self.in2, hidden_dim),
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

        w1 = torch.zeros(self.K_all, self.in1, hidden_dim)
        b1 = torch.zeros(self.K_all, 1, hidden_dim)
        w2 = torch.zeros(self.K_all, self.in2, hidden_dim)
        b2 = torch.zeros(self.K_all, 1, hidden_dim)
        w3 = torch.zeros(self.K_all, hidden_dim, 1)
        b3 = torch.zeros(self.K_all, 1, 1)
        for k in range(self.K_all):
            nn.init.orthogonal_(w1[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w2[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w3[k], gain=0.5 if (k < self.K and self.use_prior) else 1.0)

        self.register_buffer("w1_all", w1)
        self.register_buffer("b1_all", b1)
        self.register_buffer("w2_all", w2)
        self.register_buffer("b2_all", b2)
        self.register_buffer("w3_all", w3)
        self.register_buffer("b3_all", b3)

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
        self.w1_all[:K].copy_(fp[:, a0:b0].view(K, self.in1, self.hidden_dim))
        self.b1_all[:K].copy_(fp[:, a1:b1].view(K, 1, self.hidden_dim))
        self.w2_all[:K].copy_(fp[:, a2:b2].view(K, self.in2, self.hidden_dim))
        self.b2_all[:K].copy_(fp[:, a3:b3].view(K, 1, self.hidden_dim))
        self.w3_all[:K].copy_(fp[:, a4:b4].view(K, self.hidden_dim, 1))
        self.b3_all[:K].copy_(fp[:, a5:b5].view(K, 1, 1))

    def rescale_output_popart(self, ratio: torch.Tensor):
        """Exact PopArt-RMS output rescaling of trainable heads (w3, b3) when q_rms changes."""
        a4, _ = self.head_offsets[4]
        _, b5 = self.head_offsets[5]
        self.flat_p[:, a4:b5].mul_(ratio)

    def polyak_update_from(self, src: "SkipActionQEnsemble", tau: float):
        self.flat_p.mul_(1.0 - tau).add_(src.flat_p, alpha=tau)
        self.sync_buffers_from_flat()

    def forward_only(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        sa = torch.cat((obs, act), dim=-1)
        x1 = sa.unsqueeze(0).expand(self.K_all, -1, -1)
        a_exp = act.unsqueeze(0).expand(self.K_all, -1, -1)
        n1, _ = _ln_forward(torch.bmm(x1, self.w1_all) + self.b1_all)
        h1a = torch.cat((F.silu(n1), a_exp), dim=-1)
        n2, _ = _ln_forward(torch.bmm(h1a, self.w2_all) + self.b2_all)
        h2 = F.silu(n2)
        y_all = (h2 * self.w3_all.transpose(1, 2)).sum(dim=-1) + self.b3_all.squeeze(-1)
        return y_all[: self.K] + self.prior_scale * y_all[self.K :] if self.use_prior else y_all

    def forward_cache(self, obs: torch.Tensor, act: torch.Tensor, full_cache: bool = False):
        sa = torch.cat((obs, act), dim=-1)
        x1 = sa.unsqueeze(0).expand(self.K_all, -1, -1)
        a_exp = act.unsqueeze(0).expand(self.K_all, -1, -1)
        n1, rstd1 = _ln_forward(torch.bmm(x1, self.w1_all) + self.b1_all)
        h1, dact1 = _silu_and_deriv(n1)
        h1a = torch.cat((h1, a_exp), dim=-1)
        n2, rstd2 = _ln_forward(torch.bmm(h1a, self.w2_all) + self.b2_all)
        h2, dact2 = _silu_and_deriv(n2)
        y_all = (h2 * self.w3_all.transpose(1, 2)).sum(dim=-1) + self.b3_all.squeeze(-1)
        q_kb = y_all[: self.K] + self.prior_scale * y_all[self.K :] if self.use_prior else y_all
        if full_cache:
            cache = (x1, n1, rstd1, h1a, dact1, n2, rstd2, h2, dact2)
        else:
            K = self.K
            cache = (x1[:K], n1[:K], rstd1[:K], h1a[:K], dact1[:K], n2[:K], rstd2[:K], h2[:K], dact2[:K])
        return q_kb, cache

    def per_sample_unit_flat_grad(self, cache) -> torch.Tensor:
        K = self.K
        H = self.hidden_dim
        x1, n1, rstd1, h1a, dact1, n2, rstd2, h2, dact2 = cache
        B = x1.shape[1]
        w2_t = self.w2_all[:K]
        w3_t = self.w3_all[:K]
        du2 = _ln_backward(w3_t.transpose(1, 2) * dact2, n2, rstd2)
        dw2 = (h1a.unsqueeze(-1) * du2.unsqueeze(-2)).reshape(K, B, -1)
        dh1a = torch.bmm(du2, w2_t.transpose(1, 2))
        du1 = _ln_backward(dh1a[:, :, :H] * dact1, n1, rstd1)
        dw1 = (x1.unsqueeze(-1) * du1.unsqueeze(-2)).reshape(K, B, -1)
        db3 = torch.ones((K, B, 1), device=x1.device, dtype=x1.dtype)
        return torch.cat((dw1, du1, dw2, du2, h2, db3), dim=2)

    def batch_flat_grad(self, dy_kb: torch.Tensor, cache) -> torch.Tensor:
        K = self.K
        H = self.hidden_dim
        x1, n1, rstd1, h1a, dact1, n2, rstd2, h2, dact2 = cache
        w2_t = self.w2_all[:K]
        w3_t = self.w3_all[:K]
        dy = dy_kb.unsqueeze(-1)
        dw3 = (h2 * dy).sum(dim=1)
        db3 = dy_kb.sum(dim=1, keepdim=True)
        dh2 = dy * w3_t.transpose(1, 2)
        du2 = _ln_backward(dh2 * dact2, n2, rstd2)
        dw2 = torch.bmm(h1a.transpose(1, 2), du2).reshape(K, -1)
        db2 = du2.sum(dim=1)
        dh1a = torch.bmm(du2, w2_t.transpose(1, 2))
        du1 = _ln_backward(dh1a[:, :, :H] * dact1, n1, rstd1)
        dw1 = torch.bmm(x1.transpose(1, 2), du1).reshape(K, -1)
        db1 = du1.sum(dim=1)
        return torch.cat((dw1, db1, dw2, db2, dw3, db3), dim=1)

    def action_grad(self, dJ_dqk: torch.Tensor, full_cache) -> torch.Tensor:
        """Exact analytical dJ/da (B, act_dim) through BOTH skip-action paths and ALL 2K heads."""
        H = self.hidden_dim
        _, n1, rstd1, _, dact1, n2, rstd2, _, dact2 = full_cache
        if self.use_prior:
            dy_all = torch.cat((dJ_dqk, dJ_dqk * self.prior_scale), dim=0).unsqueeze(-1)
        else:
            dy_all = dJ_dqk.unsqueeze(-1)
        dh2 = dy_all * self.w3_all.transpose(1, 2)
        du2 = _ln_backward(dh2 * dact2, n2, rstd2)
        dh1a = torch.bmm(du2, self.w2_all.transpose(1, 2))
        da_skip = dh1a[:, :, H:]
        du1 = _ln_backward(dh1a[:, :, :H] * dact1, n1, rstd1)
        dx1 = torch.bmm(du1, self.w1_all.transpose(1, 2))
        return (da_skip + dx1[:, :, self.obs_dim :]).sum(dim=0)

    def action_grad_per_head(self, full_cache) -> torch.Tensor:
        """Exact per-head action Jacobian d(Q~_{R,k})/da -> (K, B, act_dim) in ONE batched pass!"""
        H = self.hidden_dim
        _, n1, rstd1, _, dact1, n2, rstd2, _, dact2 = full_cache
        du2 = _ln_backward(self.w3_all.transpose(1, 2) * dact2, n2, rstd2)
        dh1a = torch.bmm(du2, self.w2_all.transpose(1, 2))
        da_skip = dh1a[:, :, H:]
        du1 = _ln_backward(dh1a[:, :, :H] * dact1, n1, rstd1)
        dx1 = torch.bmm(du1, self.w1_all.transpose(1, 2))
        da_all = da_skip + dx1[:, :, self.obs_dim :]  # (K_all, B, act_dim)
        return da_all[: self.K] + self.prior_scale * da_all[self.K :] if self.use_prior else da_all


class BatchedIntentionalTraceOptimizer(nn.Module):
    def __init__(self, num_heads: int, params_per_head: int, num_envs: int, gamma_lambda: float, rms_beta: float = 0.99, eps: float = 1e-8):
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
        wd: float = 0.0,
        trace_cut_b: torch.Tensor | None = None,
    ):
        self.step_count.add_(1.0)
        bc_nu = 1.0 - self.rms_beta ** self.step_count
        bc_sig = (
            1.0 - self.gamma_lambda ** self.step_count
            if self.gamma_lambda > 0.0
            else torch.ones_like(self.step_count)
        )
        g_sq_mean = g_kbp.square().mean(dim=1)
        self.nu.mul_(self.rms_beta).add_(g_sq_mean, alpha=1.0 - self.rms_beta)
        rho = 1.0 / (torch.sqrt(self.nu / bc_nu) + self.eps)
        if trace_cut_b is not None:
            self.trace.mul_(self.gamma_lambda * trace_cut_b.view(1, self.num_envs, 1)).add_(g_kbp)
        else:
            self.trace.mul_(self.gamma_lambda).add_(g_kbp)
        sigma_t = (g_sq_mean * rho).sum(dim=1)
        z_rho_z = (self.trace.square().mean(dim=1) * rho).sum(dim=1)
        u = (self.trace * deltas_kb.unsqueeze(2)).mean(dim=1)
        u_rho_u = (u.square() * rho).sum(dim=1)
        if self.gamma_lambda > 0.0:
            self.sigma_bar.mul_(self.gamma_lambda).add_(sigma_t, alpha=1.0 - self.gamma_lambda)
            sigma_bar_hat = self.sigma_bar / bc_sig
        else:
            self.sigma_bar.copy_(sigma_t)
            sigma_bar_hat = sigma_t
        delta_rms = torch.sqrt(deltas_kb.square().mean(dim=1) + 1e-12)
        z_rms = torch.sqrt(z_rho_z + 1e-12)
        u_norm = torch.sqrt(u_rho_u + 1e-12)
        eff_scale = torch.maximum(u_norm / delta_rms.clamp_min(1e-6), z_rms * self.inv_sqrt_n)
        alpha_eff = eta / (torch.sqrt(sigma_bar_hat + 1e-12) * eff_scale + self.eps)
        p_view = flat_p.unsqueeze(0) if flat_p.ndim == 1 else flat_p
        if wd > 0.0:
            p_view.mul_(1.0 - wd)
        p_view.add_(alpha_eff.unsqueeze(1) * (rho * u))
        self.trace.mul_((~done_mask).to(dtype=flat_p.dtype).view(1, self.num_envs, 1))
        return alpha_eff.mean(), (u_norm / (delta_rms * z_rms + 1e-12)).mean()


class FlatAdamW(nn.Module):
    def __init__(self, shape, lr: float, weight_decay: float = 0.0, max_grad_norm: float = 0.0,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        super().__init__()
        self.lr = float(lr)
        self.wd = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.register_buffer("m", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("v", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("t", torch.zeros((), dtype=torch.float32))

    def step(self, param: nn.Parameter, grad: torch.Tensor, gate: torch.Tensor | None = None):
        if grad.ndim == 2:
            gnorm_vec = torch.sqrt(grad.square().sum(dim=1, keepdim=True) + 1e-12)
            gnorm = gnorm_vec.mean()
            if self.max_grad_norm > 0.0:
                grad = grad * (self.max_grad_norm / gnorm_vec).clamp(max=1.0)
        else:
            gnorm = torch.sqrt(grad.square().sum() + 1e-12)
            if self.max_grad_norm > 0.0:
                grad = grad * (self.max_grad_norm / gnorm).clamp(max=1.0)
        if gate is None:
            self.t.add_(1.0)
            bc1 = 1.0 - self.beta1 ** self.t
            bc2 = 1.0 - self.beta2 ** self.t
            step_size = self.lr / bc1
            inv_sqrt_bc2 = torch.rsqrt(bc2)
            self.m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
            self.v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
            if self.wd > 0.0:
                param.mul_(1.0 - self.lr * self.wd)
            param.add_((self.m / (torch.sqrt(self.v) * inv_sqrt_bc2 + self.eps)) * (-step_size))
            return gnorm
        t_new = self.t + gate
        self.t.copy_(t_new)
        t_safe = t_new.clamp_min(1.0)
        bc1 = 1.0 - self.beta1 ** t_safe
        bc2 = 1.0 - self.beta2 ** t_safe
        step_size = (self.lr / bc1) * gate
        inv_sqrt_bc2 = torch.rsqrt(bc2)
        m_next = self.m * self.beta1 + grad * (1.0 - self.beta1)
        v_next = self.v * self.beta2 + grad.square() * (1.0 - self.beta2)
        self.m.copy_(self.m + gate * (m_next - self.m))
        self.v.copy_(self.v + gate * (v_next - self.v))
        if self.wd > 0.0:
            param.mul_(1.0 - self.lr * self.wd * gate)
        param.add_((self.m / (torch.sqrt(self.v) * inv_sqrt_bc2 + self.eps)) * (-step_size))
        return gnorm * gate


class SBOPOv6Agent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, args: Args):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.args = args
        self.K = args.critic_heads
        self.use_info_critic = args.bamdp_mode != "td3_ctrl" and args.beta_info > 0.0

        # Deterministic tanh actor + Polyak target actor
        self.actor = FlatMLP(obs_dim, args.hidden_dim, act_dim, out_gain=0.01)
        self.actor_targ = FlatMLP(obs_dim, args.hidden_dim, act_dim, out_gain=0.01)
        self.actor_targ.flat_p.data.copy_(self.actor.flat_p.data)
        self.actor_opt = FlatAdamW(self.actor.total_params, args.actor_lr, max_grad_norm=args.actor_grad_clip)

        # Head 1: PopArt-RMS Scale-Invariant Return Posterior {Q~_{R,k}(s, a)}_{k=1}^K
        self.q_ens = SkipActionQEnsemble(obs_dim, act_dim, args.hidden_dim, self.K, args.critic_prior_scale)
        self.q_targ = SkipActionQEnsemble(obs_dim, act_dim, args.hidden_dim, self.K, args.critic_prior_scale)
        self.q_targ.load_state_dict(self.q_ens.state_dict())

        # Head 2: Multi-Step Future Information-Value Critic Q_I(s, a) in O(1) discounted-avg nats
        if self.use_info_critic:
            self.q_info = FlatSkipActionScalarMLP(obs_dim, act_dim, args.hidden_dim, out_gain=0.5)
            self.q_info_targ = FlatSkipActionScalarMLP(obs_dim, act_dim, args.hidden_dim, out_gain=0.5)
            self.q_info_targ.flat_p.data.copy_(self.q_info.flat_p.data)
        else:
            self.q_info = None
            self.q_info_targ = None

        if args.critic_opt_mode == "intentional":
            gl = args.gamma * args.trace_lambda
            self.q_trace_opt = BatchedIntentionalTraceOptimizer(
                self.K, self.q_ens.params_per_head, args.num_envs, gl, args.rms_beta
            )
            self.q_adam_opt = None
            if self.use_info_critic:
                self.qi_trace_opt = BatchedIntentionalTraceOptimizer(
                    1, self.q_info.total_params, args.num_envs, gl, args.rms_beta
                )
                self.qi_adam_opt = None
            else:
                self.qi_trace_opt = None
                self.qi_adam_opt = None
        else:
            self.q_trace_opt = None
            self.q_adam_opt = FlatAdamW(
                (self.K, self.q_ens.params_per_head), args.critic_lr, weight_decay=args.critic_wd, max_grad_norm=5.0
            )
            self.qi_trace_opt = None
            self.qi_adam_opt = (
                FlatAdamW(self.q_info.total_params, args.critic_lr, weight_decay=args.critic_wd, max_grad_norm=5.0)
                if self.use_info_critic
                else None
            )

        # Decoupled stationary reward-mean & beta-NLL aleatoric-variance MLPs (zero trunk interference!)
        if args.use_aleatoric:
            self.rew_mean_mlp = FlatMLP(obs_dim + act_dim, args.ale_hidden, 1, out_gain=0.0)
            self.rew_mean_opt = FlatAdamW(self.rew_mean_mlp.total_params, args.ale_lr, max_grad_norm=1.0)
            self.rew_ale_mlp = FlatMLP(obs_dim + act_dim, args.ale_hidden, 1, out_gain=0.0, out_bias=-3.0)
            self.rew_ale_opt = FlatAdamW(self.rew_ale_mlp.total_params, args.ale_lr * 0.5, max_grad_norm=1.0)
        else:
            self.rew_mean_mlp = None
            self.rew_mean_opt = None
            self.rew_ale_mlp = None
            self.rew_ale_opt = None

        self.register_buffer("env_hyp_idx", torch.arange(args.num_envs, dtype=torch.long) % self.K)
        self.register_buffer("delta_q_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("delta_qi_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.float32))
        self.register_buffer("rew_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("q_target_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("q_rms", torch.ones((), dtype=torch.float32))


METRIC_NAMES = (
    "critic/Q_bar_raw",
    "critic/q_rms_scale",
    "critic/sigma_Q_norm",
    "critic/Q_I_mean",
    "critic/I_step_nats",
    "critic/td_q_norm_rms",
    "critic/alpha_eff",
    "critic/coherence",
    "actor/Q_rtg_norm",
    "actor/grad_norm",
    "actor/act_abs_mean",
    "actor/pre_tanh_rms",
    "bayes/belief_expl_std",
    "bayes/rew_sigma_ale",
    "bayes/rew_mse",
    "bayes/alpha_tau",
)


def build_two_phase_fns(agent: SBOPOv6Agent, args: Args, device: torch.device):
    """Phase 1 (tiny CPU-blocking critical path): H2D unpack -> belief-driven next action D2H.
    Phase 2 (100% overlapped with CPU envs.step()): PopArt Q_R -> Q_I -> rew/ale -> Actor on FRESH b_{t+1}!
    Zero GPU RNG inside captured HIP Graphs (new_hyp & eps_sm come from CPU host_pack).
    """
    B = args.num_envs
    K = agent.K
    obs_dim = agent.obs_dim
    act_dim = agent.act_dim
    inv_b = 1.0 / float(B)
    env_arange = torch.arange(B, device=device)

    cache_bufs = {
        "obs_prev": torch.zeros((B, obs_dim), device=device),
        "boot_obs": torch.zeros((B, obs_dim), device=device),
        "act_prev": torch.zeros((B, act_dim), device=device),
        "eps_sm": torch.zeros((B, act_dim), device=device),
        "reward": torch.zeros((B,), device=device),
        "done": torch.zeros((B,), dtype=torch.bool, device=device),
        "not_term": torch.zeros((B,), device=device),
        "sched": torch.zeros((3,), device=device),
        "belief_std": torch.zeros((B,), device=device),
    }

    def _compute_norm_ig(obs: torch.Tensor, act: torch.Tensor, q_norm_kb: torch.Tensor):
        """Scale-invariant Gaussian Bayesian Information Gain in O(1) PopArt-RMS normalized space."""
        q_mean = q_norm_kb.mean(dim=0)
        q_diff = q_norm_kb - q_mean.unsqueeze(0)
        q_var = q_diff.square().sum(dim=0) / float(K - 1)
        q_std = torch.sqrt(q_var + 1e-6)
        if agent.rew_ale_mlp is not None:
            raw_ale = agent.rew_ale_mlp.forward_only(torch.cat((obs, act), dim=-1)).squeeze(-1)
            rew_ale_sq = F.softplus(raw_ale) + args.ale_eps
        else:
            rew_ale_sq = torch.full((B,), args.ale_eps, device=device, dtype=torch.float32)
        denom = rew_ale_sq + args.ig_eps
        ig_nats = 0.5 * torch.log1p(q_var / denom)
        snr_gate = q_var / (q_var + denom)
        return q_mean, q_diff, q_var, q_std, rew_ale_sq, ig_nats, snr_gate

    def _belief_std_from_ig(ig_nats: torch.Tensor) -> torch.Tensor:
        excess = F.relu(ig_nats - args.belief_ig_floor)
        return args.belief_noise_max * (excess / (excess + args.belief_ig_half))

    @torch.no_grad()
    def phase1_fn(
        cur_obs: torch.Tensor,
        dev_pack: torch.Tensor,   # [boot_obs | next_obs | act_prev | eps_sm | reward | term | trunc | new_hyp]
        dev_sched: torch.Tensor,  # [eta_critic, alpha_tau, do_actor]
        dev_act_out: torch.Tensor,  # (B, act_dim + 1): [next_exec_mu | belief_expl_std]
    ):
        o1 = obs_dim
        o2 = 2 * obs_dim
        o3 = o2 + act_dim
        o4 = o3 + act_dim
        boot_obs = dev_pack[:, :o1]
        next_obs = dev_pack[:, o1:o2]
        act_prev = dev_pack[:, o2:o3]
        eps_sm = dev_pack[:, o3:o4]
        reward = dev_pack[:, o4]
        terminated = dev_pack[:, o4 + 1] > 0.5
        truncated = dev_pack[:, o4 + 2] > 0.5
        new_hyp = dev_pack[:, o4 + 3].to(dtype=torch.long)

        done = terminated | truncated
        not_term = (~terminated).to(dtype=torch.float32)

        cache_bufs["obs_prev"].copy_(cur_obs)
        cache_bufs["boot_obs"].copy_(boot_obs)
        cache_bufs["act_prev"].copy_(act_prev)
        cache_bufs["eps_sm"].copy_(eps_sm)
        cache_bufs["reward"].copy_(reward)
        cache_bufs["done"].copy_(done)
        cache_bufs["not_term"].copy_(not_term)
        cache_bufs["sched"].copy_(dev_sched)

        agent.env_hyp_idx.copy_(torch.where(done, new_hyp, agent.env_hyp_idx))

        # Fast critical path: belief-driven action selection for next_obs ONLY!
        raw_next = agent.actor.forward_only(next_obs)
        next_mu = torch.tanh(raw_next)
        if args.bamdp_mode == "belief_noise":
            q_next_eval = agent.q_ens.forward_only(next_obs, next_mu)
            _, _, _, _, _, ig_next, _ = _compute_norm_ig(next_obs, next_mu, q_next_eval)
            belief_std = _belief_std_from_ig(ig_next)
            dev_act_out[:, :act_dim].copy_(next_mu)
            dev_act_out[:, act_dim].copy_(belief_std)
        elif args.bamdp_mode == "psrl_grad":
            q_next_eval, qn_fcache = agent.q_ens.forward_cache(next_obs, next_mu, full_cache=True)
            _, _, _, _, _, _, snr_gate = _compute_norm_ig(next_obs, next_mu, q_next_eval)
            # Single-pass per-head action Jacobian (K, B, act_dim)!
            da_kba = agent.q_ens.action_grad_per_head(qn_fcache)
            dg_mean = da_kba.mean(dim=0)
            dg_hyp = da_kba[agent.env_hyp_idx, env_arange]
            dg_diff = dg_hyp - dg_mean
            g_scale = torch.sqrt(dg_diff.square().mean(dim=-1, keepdim=True) + dg_mean.square().mean(dim=-1, keepdim=True) + 1e-2)
            # Apply in pre-tanh space -> zero asymmetric wall-clipping bias at +-1!
            delta_raw = (args.psrl_grad_step * snr_gate.unsqueeze(-1)) * (dg_diff / g_scale)
            exec_mu = torch.tanh(raw_next + delta_raw)
            dev_act_out[:, :act_dim].copy_(exec_mu)
            dev_act_out[:, act_dim].zero_()
            belief_std = torch.sqrt((exec_mu - next_mu).square().mean(dim=-1) + 1e-12)
        elif args.bamdp_mode == "pure_det":
            dev_act_out[:, :act_dim].copy_(next_mu)
            dev_act_out[:, act_dim].zero_()
            belief_std = torch.zeros(B, device=device, dtype=torch.float32)
        else:  # td3_ctrl
            dev_act_out[:, :act_dim].copy_(next_mu)
            dev_act_out[:, act_dim].fill_(args.td3_ctrl_noise)
            belief_std = torch.full((B,), args.td3_ctrl_noise, device=device, dtype=torch.float32)

        cache_bufs["belief_std"].copy_(belief_std)
        cur_obs.copy_(next_obs)

    @torch.no_grad()
    def phase2_fn(metrics_accum: torch.Tensor):
        obs_prev = cache_bufs["obs_prev"]
        boot_obs = cache_bufs["boot_obs"]
        act_prev = cache_bufs["act_prev"]
        eps_sm = cache_bufs["eps_sm"]
        reward = cache_bufs["reward"]
        done = cache_bufs["done"]
        not_term = cache_bufs["not_term"]
        eta_critic_t = cache_bufs["sched"][0]
        alpha_tau_t = cache_bufs["sched"][1]
        do_actor_t = cache_bufs["sched"][2]
        belief_std_next = cache_bufs["belief_std"]

        agent.step_count.add_(1.0)
        b_ema = args.delta_ema_beta
        bc_d = 1.0 - b_ema ** agent.step_count

        # Always track stationary reward RMS (even if use_aleatoric=False!)
        agent.rew_msq.mul_(0.999).add_(reward.square().mean(), alpha=0.001)
        bc_r = 1.0 - 0.999 ** agent.step_count
        rew_rms = torch.sqrt((agent.rew_msq / bc_r).clamp_min(1e-4))

        # 1. Target action (belief-gated smoothing in BAMDP modes; fixed in td3_ctrl)
        next_mu_targ = torch.tanh(agent.actor_targ.forward_only(boot_obs))
        if args.bamdp_mode == "td3_ctrl":
            sm_std = torch.full((B, 1), args.target_noise, device=device, dtype=torch.float32)
        else:
            sm_std = (args.target_noise * (belief_std_next / max(args.belief_noise_max, 1e-4)).clamp(0.0, 1.0)).unsqueeze(-1)
        next_act_targ = (next_mu_targ + (eps_sm * sm_std).clamp(-args.target_noise_clip, args.target_noise_clip)).clamp(-1.0, 1.0)

        # 2. PopArt-RMS Return Posterior {Q~_{R,k}} update (b_t -> b_{t+1}) with SHARED unbiased target!
        q_next_norm_kb = agent.q_targ.forward_only(boot_obs, next_act_targ)
        q_next_mean_norm = q_next_norm_kb.mean(dim=0)
        if args.bamdp_mode == "td3_ctrl" and args.td3_target_lcb > 0.0:
            q_next_std_norm = torch.sqrt(q_next_norm_kb.var(dim=0, unbiased=True) + 1e-6)
            q_next_boot_raw = agent.q_rms * (q_next_mean_norm - args.td3_target_lcb * q_next_std_norm)
        else:
            q_next_boot_raw = agent.q_rms * q_next_mean_norm
        y_raw = reward + args.gamma * not_term * q_next_boot_raw  # (B,)

        # Exact PopArt-RMS scale update + output-layer rescaling (preserves Q_R while keeping prior O(1)!)
        q_rms_old = agent.q_rms.clone()
        b_pop = args.popart_ema_beta
        bc_pop = 1.0 - b_pop ** agent.step_count
        agent.q_target_msq.mul_(b_pop).add_(y_raw.square().mean(), alpha=1.0 - b_pop)
        q_rms_new = torch.sqrt((agent.q_target_msq / bc_pop).clamp_min(1.0))
        ratio = q_rms_old / q_rms_new
        agent.q_rms.copy_(q_rms_new)
        agent.q_ens.rescale_output_popart(ratio)
        agent.q_ens.sync_buffers_from_flat()
        agent.q_targ.rescale_output_popart(ratio)
        agent.q_targ.sync_buffers_from_flat()

        y_norm = y_raw / q_rms_new
        q_cur_norm_kb, q_cache = agent.q_ens.forward_cache(obs_prev, act_prev, full_cache=False)
        # Compute 1-step Gaussian Bayesian IG I_t BEFORE updating b_t -> b_{t+1}!
        _, _, _, _, rew_ale_sq_prev, ig_step, snr_prev = _compute_norm_ig(obs_prev, act_prev, q_cur_norm_kb)

        delta_kb = y_norm.unsqueeze(0) - q_cur_norm_kb  # shared target across all K heads -> sigma_epi -> 0 on visited!
        agent.delta_q_msq.mul_(b_ema).add_(delta_kb.square().mean(), alpha=1.0 - b_ema)
        td_q_rms = torch.sqrt((agent.delta_q_msq / bc_d).clamp_min(NORM_FLOOR))
        clip_lim = args.delta_clip_mult * td_q_rms
        delta_kb_clip = delta_kb.clamp(-clip_lim, clip_lim)

        # Soft off-policy trace cutting when executed action deviates from current actor mean
        if args.trace_cut_sigma > 0.0 and agent.q_trace_opt is not None:
            mu_prev_eval = torch.tanh(agent.actor.forward_only(obs_prev))
            act_dev_sq = (act_prev - mu_prev_eval).square().mean(dim=-1)
            trace_cut = torch.exp(-0.5 * act_dev_sq / (args.trace_cut_sigma ** 2))
        else:
            trace_cut = None

        if agent.q_trace_opt is not None:
            q_grads = agent.q_ens.per_sample_unit_flat_grad(q_cache)
            c_alpha, c_coh = agent.q_trace_opt.step(
                agent.q_ens.flat_p, q_grads, delta_kb_clip, done, eta_critic_t,
                wd=args.critic_wd * 0.01, trace_cut_b=trace_cut,
            )
        else:
            q_bgrad = agent.q_ens.batch_flat_grad((-delta_kb_clip) * inv_b, q_cache)
            c_alpha = agent.q_adam_opt.step(agent.q_ens.flat_p, q_bgrad)
            c_coh = torch.zeros((), device=device, dtype=torch.float32)
        agent.q_ens.sync_buffers_from_flat()
        agent.q_targ.polyak_update_from(agent.q_ens, args.target_tau)

        # 3. Streaming Multi-Step Future Information-Value Critic Q_I(s, a) in O(1) discounted-avg nats!
        #    Evaluated strictly at deterministic next_mu_targ (no exogenous OOD target noise!)
        if agent.q_info is not None:
            q_boot_kb = agent.q_ens.forward_only(boot_obs, next_mu_targ)
            _, _, _, _, _, ig_next_boot, _ = _compute_norm_ig(boot_obs, next_mu_targ, q_boot_kb)
            qi_next = agent.q_info_targ.forward_only(boot_obs, next_mu_targ)
            qi_target = not_term * ((1.0 - args.gamma) * ig_next_boot + args.gamma * qi_next)
            qi_cur, qi_cache = agent.q_info.forward_cache(obs_prev, act_prev)
            delta_qi = qi_target - qi_cur
            agent.delta_qi_msq.mul_(b_ema).add_(delta_qi.square().mean(), alpha=1.0 - b_ema)
            td_qi_rms = torch.sqrt((agent.delta_qi_msq / bc_d).clamp_min(NORM_FLOOR))
            delta_qi_clip = delta_qi.clamp(-args.delta_clip_mult * td_qi_rms, args.delta_clip_mult * td_qi_rms)
            if agent.qi_trace_opt is not None:
                qi_grads = agent.q_info.per_sample_unit_flat_grad(qi_cache)
                agent.qi_trace_opt.step(
                    agent.q_info.flat_p, qi_grads, delta_qi_clip.unsqueeze(0), done, eta_critic_t,
                    wd=args.critic_wd * 0.01, trace_cut_b=trace_cut,
                )
            else:
                qi_bgrad = agent.q_info.batch_flat_grad((-delta_qi_clip) * inv_b, qi_cache)
                agent.qi_adam_opt.step(agent.q_info.flat_p, qi_bgrad)
            agent.q_info_targ.polyak_update_from(agent.q_info, args.qi_target_tau)

        # 4. Decoupled stationary reward-mean & beta-NLL aleatoric-variance heads (SNR-gated!)
        rew_mse = torch.zeros((), device=device, dtype=torch.float32)
        if agent.rew_ale_mlp is not None:
            rew_std = (reward / rew_rms).clamp(-10.0, 10.0)
            sa_prev = torch.cat((obs_prev, act_prev), dim=-1)
            r_hat, rm_cache = agent.rew_mean_mlp.forward_cache(sa_prev)
            err = r_hat.squeeze(-1) - rew_std
            sq_err = err.square()
            rew_mse = sq_err.mean()
            agent.rew_mean_opt.step(
                agent.rew_mean_mlp.flat_p,
                agent.rew_mean_mlp.batch_flat_grad((err * inv_b).unsqueeze(-1), rm_cache),
            )
            raw_ale, ra_cache = agent.rew_ale_mlp.forward_cache(sa_prev)
            raw_ale_1d = raw_ale.squeeze(-1)
            ale_sq = F.softplus(raw_ale_1d) + args.ale_eps
            # beta-NLL (beta=1.0) + (1 - snr_prev) gating so novel-state epistemic error is NOT blamed on aleatoric noise!
            ale_gate = 1.0 - snr_prev
            dy_ale = (0.5 * inv_b * ale_gate * (ale_sq - sq_err) / (ale_sq + 1e-4)) * torch.sigmoid(raw_ale_1d)
            agent.rew_ale_opt.step(
                agent.rew_ale_mlp.flat_p,
                agent.rew_ale_mlp.batch_flat_grad(dy_ale.unsqueeze(-1), ra_cache),
            )

        # 5. Actor Pathwise Update on FRESH b_{t+1}!
        #    J_BAMDP = Q~_bar_R(s, pi(s)) + alpha(tau) * (w_loc * I(s, pi(s); b_{t+1}) + Q_I(s, pi(s)))
        raw_act, act_cache = agent.actor.forward_cache(obs_prev)
        mu_act = torch.tanh(raw_act)
        q_kb_fresh, q_fcache = agent.q_ens.forward_cache(obs_prev, mu_act, full_cache=True)
        q_mean_f, q_diff_f, q_var_f, q_std_f, rew_ale_f, ig_fresh, _ = _compute_norm_ig(obs_prev, mu_act, q_kb_fresh)

        # Exact d(Q~_bar_R + alpha(tau) * w_loc * I(s, a; b_{t+1})) / d(Q~_k):
        #   dI/dQ~_k = (1/(K-1)) * (Q~_k - Q~_bar) / (q_var + rew_ale_sq + ig_eps)
        dJ_dqk = torch.full((K, B), 1.0 / float(K), device=device, dtype=torch.float32)
        if agent.use_info_critic and args.w_loc_ig > 0.0:
            ig_denom = q_var_f + rew_ale_f + args.ig_eps
            dI_dqk = q_diff_f / (float(K - 1) * ig_denom.unsqueeze(0))
            dJ_dqk = dJ_dqk + (alpha_tau_t * args.w_loc_ig) * dI_dqk
        dQ_da = agent.q_ens.action_grad(dJ_dqk, q_fcache)

        if agent.q_info is not None:
            q_info_val, qi_acache = agent.q_info.forward_cache(obs_prev, mu_act)
            dQi_da = agent.q_info.action_grad(torch.full((B,), 1.0, device=device, dtype=torch.float32) * alpha_tau_t, qi_acache)
            dQ_da = dQ_da + dQi_da
            q_rtg_norm = q_mean_f + alpha_tau_t * (args.w_loc_ig * ig_fresh + q_info_val)
        else:
            q_info_val = torch.zeros(B, device=device, dtype=torch.float32)
            q_rtg_norm = q_mean_f

        dL_draw = (-dQ_da * (1.0 - mu_act.square()) + args.pre_tanh_reg * raw_act) * inv_b
        actor_grad = agent.actor.batch_flat_grad(dL_draw, act_cache)
        act_gnorm = agent.actor_opt.step(agent.actor.flat_p, actor_grad, gate=do_actor_t)

        polyak_a = args.target_tau * do_actor_t
        agent.actor_targ.flat_p.mul_(1.0 - polyak_a).add_(agent.actor.flat_p * polyak_a)

        m = torch.empty(len(METRIC_NAMES), device=device, dtype=torch.float32)
        m[0] = (q_mean_f * agent.q_rms).mean()
        m[1] = agent.q_rms
        m[2] = q_std_f.mean()
        m[3] = q_info_val.mean()
        m[4] = ig_step.mean()
        m[5] = td_q_rms
        m[6] = c_alpha
        m[7] = c_coh
        m[8] = q_rtg_norm.mean()
        m[9] = act_gnorm
        m[10] = mu_act.abs().mean()
        m[11] = torch.sqrt(raw_act.square().mean() + 1e-12)
        m[12] = belief_std_next.mean()
        m[13] = torch.sqrt(rew_ale_sq_prev.mean() + 1e-12)
        m[14] = rew_mse
        m[15] = alpha_tau_t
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
        action_mid = 0.5 * (action_high + action_low)
        action_half = 0.5 * (action_high - action_low)

        agent = SBOPOv6Agent(obs_dim, act_dim, args).to(device)
        p1_fn, p2_fn = build_two_phase_fns(agent, args, device)
        if args.compile:
            p1_fn = graph_compile(p1_fn)
            p2_fn = graph_compile(p2_fn)

        sampler = np.random.default_rng(args.seed)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)

        # Pack: [boot_obs | next_obs | act_prev | eps_sm | reward | term | trunc | new_hyp]
        pack_width = 2 * obs_dim + 2 * act_dim + 4
        host_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, pin_memory=True)
        host_pack_np = host_pack.numpy()
        dev_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, device=device)

        host_sched = torch.zeros(3, dtype=torch.float32, pin_memory=True)
        host_sched_np = host_sched.numpy()
        dev_sched = torch.zeros(3, dtype=torch.float32, device=device)

        host_act_out = torch.zeros((args.num_envs, act_dim + 1), dtype=torch.float32, pin_memory=True)
        host_act_out_np = host_act_out.numpy()
        dev_act_out = torch.zeros((args.num_envs, act_dim + 1), dtype=torch.float32, device=device)

        cur_obs_gpu = torch.zeros((args.num_envs, obs_dim), dtype=torch.float32, device=device)
        metrics_accum = torch.zeros(len(METRIC_NAMES), dtype=torch.float32, device=device)

        def _body_p1():
            dev_pack.copy_(host_pack, non_blocking=True)
            dev_sched.copy_(host_sched, non_blocking=True)
            p1_fn(cur_obs_gpu, dev_pack, dev_sched, dev_act_out)
            host_act_out.copy_(dev_act_out, non_blocking=True)

        def _body_p2():
            p2_fn(metrics_accum)

        eta_mult = float(args.num_envs) ** args.eta_scale_power
        base_eta_critic = min(args.eta_critic * eta_mult, 0.8)

        g_p1 = None
        g_p2 = None
        mu_ready_event = torch.cuda.Event()
        if args.cuda_graph:
            init_state = {k: v.clone() for k, v in agent.state_dict().items()}
            init_rng = torch.cuda.get_rng_state(device)

            host_sched_np[:] = (base_eta_critic, args.beta_info, 1.0)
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
            act_u = sampler.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
            return (action_mid + action_half * act_u).reshape((args.num_envs,) + act_shape)

        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=None,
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
            init_mu = torch.tanh(agent.actor.forward_only(cur_obs_gpu))
            dev_act_out[:, :act_dim].copy_(init_mu)
            if args.bamdp_mode == "belief_noise":
                q0 = agent.q_ens.forward_only(cur_obs_gpu, init_mu)
                q0_var = q0.var(dim=0, unbiased=True)
                ig0 = 0.5 * torch.log1p(q0_var / (0.05 + args.ig_eps))
                excess0 = F.relu(ig0 - args.belief_ig_floor)
                dev_act_out[:, act_dim].copy_(args.belief_noise_max * (excess0 / (excess0 + args.belief_ig_half)))
            elif args.bamdp_mode == "td3_ctrl":
                dev_act_out[:, act_dim].fill_(args.td3_ctrl_noise)
            else:
                dev_act_out[:, act_dim].zero_()
        host_act_out.copy_(dev_act_out)
        torch.cuda.synchronize()

        accum_count = 0
        interval_start, interval_step = time.perf_counter(), global_step

        s_boot = slice(0, obs_dim)
        s_next = slice(obs_dim, 2 * obs_dim)
        s_act = slice(2 * obs_dim, 2 * obs_dim + act_dim)
        s_eps = slice(2 * obs_dim + act_dim, 2 * obs_dim + 2 * act_dim)
        i_rew = 2 * obs_dim + 2 * act_dim
        i_term = i_rew + 1
        i_trunc = i_rew + 2
        i_hyp = i_rew + 3

        inv_total = 1.0 / float(num_steps_total)
        for step in range(1, num_steps_total + 1):
            tau_frac = max(1.0 - (step - 1.0) * inv_total, 0.0)
            if args.bamdp_mode == "td3_ctrl":
                alpha_tau = 0.0
            elif args.payback_frac > 0.0:
                alpha_tau = args.beta_info * (tau_frac / (tau_frac + args.payback_frac))
            else:
                alpha_tau = args.beta_info

            with timer.span("rollout", use_cuda=False):
                mu_np = host_act_out_np[:, :act_dim]
                std_np = host_act_out_np[:, act_dim : act_dim + 1]
                if args.bamdp_mode in ("belief_noise", "td3_ctrl"):
                    noise = sampler.standard_normal(size=(args.num_envs, act_dim)).astype(np.float32) * std_np
                    act_scaled = np.clip(mu_np + noise, -1.0, 1.0)
                else:
                    act_scaled = mu_np
                env_action_np = action_mid + action_half * act_scaled
                host_pack_np[:, s_act] = act_scaled

            with timer.span("env", use_cuda=False):
                raw_obs, raw_reward, terms, truncs, infos = envs.step(env_action_np)

            with timer.span("normalize_transfer", use_cuda=False):
                next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                host_pack_np[:, s_boot] = transition_obs
                host_pack_np[:, s_next] = next_obs_np
                host_pack_np[:, s_eps] = sampler.standard_normal(size=(args.num_envs, act_dim)).astype(np.float32)
                host_pack_np[:, i_rew] = raw_reward * args.reward_scale
                host_pack_np[:, i_term] = terms
                host_pack_np[:, i_trunc] = truncs
                host_pack_np[:, i_hyp] = sampler.integers(0, args.critic_heads, size=args.num_envs).astype(np.float32)

                do_actor = 1.0 if (step > args.actor_warmup_steps and step % args.policy_delay == 0) else 0.0
                host_sched_np[0] = base_eta_critic
                host_sched_np[1] = alpha_tau
                host_sched_np[2] = do_actor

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
                    mu_ready_event.record()
                    g_p2.replay()
                    mu_ready_event.synchronize()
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
                    raise FloatingPointError(f"nonfinite SBOPO v6 metrics at step {global_step}: {bad}")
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
                        f"Q_raw={avg_metrics[0]:.1f} q_rms={avg_metrics[1]:.1f} sig_n={avg_metrics[2]:.3f} "
                        f"Q_I={avg_metrics[3]:.3f} I_nat={avg_metrics[4]:.3f} expl={avg_metrics[12]:.3f} "
                        f"act_abs={avg_metrics[10]:.2f} rew_ale={avg_metrics[13]:.3f}"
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
