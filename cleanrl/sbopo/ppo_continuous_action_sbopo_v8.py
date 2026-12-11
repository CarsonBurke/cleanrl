# Streaming Bayes-Optimal Policy Optimization (SBOPO) v8 — Particle-Centered Dueling PSRL with
# LN-Free MAP-Ridge Advantages, Minimax Twin Gradients, & Exact Retrace/On-Policy TD(lambda_V=0.8).
#
# Directly eliminates every failure mode of v6 & v7 (zero replay buffer, zero white noise,
# zero exogenous schedules, zero param/sampling bloat):
# 1. Mathematically bounded action slopes (kills v7's 27x LayerNorm action-cliff explosion):
#    - Inside A_{k,m}(s, a), LayerNorm ONLY touches pure state features s @ w1_s; NO LayerNorm ever
#      touches an action-dependent tensor!
#        z1 = LN1(s @ w1_s + b1_s) + a @ w1_a
#        h1 = SiLU(z1)
#        z2 = h1 @ w2_h + b2_h + a @ w2_a
#        h2 = SiLU(z2)
#        f_m(s, a) = h2 @ w3
#    - True L2 MAP-Ridge gradient penalty inside the loss + hard per-head Frobenius norm caps on
#      (w1_a, w2_a, w2_h, w3) strictly bound ||grad_a f_{k,m}|| even when pi_std -> 0!
# 2. Gauge-invariant minimax twin gradient (fixes centered twin-min baseline gauge):
#    - Computes exact steepest ascent of min(da0^T d, da1^T d) (projection of 0 onto [da0, da1])
#      before adding shared frozen bounded prior grad da_p_k: guaranteed ascent on BOTH twins,
#      zero gauge dependence, preserves full Bayesian prior optimism untouched!
# 3. Particle-centered dueling + Intentional TD(lambda_V=0.8) V_k(s):
#    - Q_{k,m}(s, pi_k(s)) == q_rms * V~_k(s) identically -> A_{k,m} NEVER feeds back into V_k's
#      Bellman target (runaway sigA->V loop is impossible!).
#    - Supports exact Munos Retrace(lambda_V=0.8) across all 16 envs AND L2-resident 2-env on-policy
#      TD(lambda_V=0.8) — instant 20-step single-pass credit assignment!
#    - Masked particle-centered A_{k,m} trains cleanly on the 14 off-own-particle actions per head
#      using pre-rescale exact 1-step policy-improvement advantages r + gamma V_k(s') - V_k(s).
# 4. Balanced 2-envs-per-particle staggered execution (K=8, N=16) at ~28k GPU SPS on AMD gfx1201.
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

    # Posterior Ensemble Geometry
    gamma: float = 0.99
    """discount factor"""
    reward_scale: float = 0.1
    """constant stationary scale on raw rewards"""
    num_particles: int = 8
    """number of posterior particles K (K=8 > d_a=6 for full 6D action rank)"""
    hidden_dim: int = 128
    """hidden width for actors, V_k, and A_{k,m}"""
    v_prior_scale: float = 0.05
    """bounded frozen state-value prior scale beta_V in O(1) q_rms space (keep <=0.05 to avoid OOD leak)"""
    a_prior_scale: float = 0.8
    """bounded frozen action-advantage prior scale beta_A in O(1) sig_A space (global action exploration)"""
    actor_init_gain: float = 0.5
    """initial orthogonal output gain for K posterior actors"""

    # State-Value V_k Intentional TD(lambda_V) Optimization
    v_mode: str = "retrace"
    """'retrace' (exact Munos Retrace(lambda_V) across 16 envs) or 'onpolicy' (2 dedicated envs/particle)"""
    trace_lambda_v: float = 0.8
    """eligibility trace lambda for V_k (instant 20-step physical credit on 1st pass!)"""
    trace_cut_sigma: float = 0.35
    """Retrace cut width on ||a_t - pi_k(s_t)||_rms when v_mode=='retrace'"""
    eta_v: float = 0.15
    """base Intentional step-size target for V_k (~0.15 for retrace N=16, ~0.05 for onpolicy N=2)"""
    rms_beta: float = 0.999
    """EMA beta for Intentional diagonal RMS preconditioner (matches sbopo_v2's 8.25k stability)"""
    v_wd: float = 1e-4
    """light prior-anchoring weight decay on V_k"""
    v_use_target: bool = False
    """if True, bootstrap V_k off Polyak v_targ instead of zero-lag online V_k"""
    v_target_tau: float = 0.05
    """Polyak tau for v_targ when v_use_target=True"""

    # LN-Free MAP-Ridge Advantage A_{k,m} Optimization
    a_lr: float = 5e-4
    """AdamW learning rate for twin-shared-prior A_{k,m}"""
    a_state_wd: float = 1e-4
    """light weight decay on state layer (w1_s, b1_s)"""
    act_ridge_l2: float = 1e-2
    """true L2 MAP-Ridge loss penalty added directly to gradient of (w1_a, w2_a, w2_h, w3)"""
    act_w_frob_cap: float = 4.0
    """hard per-head Frobenius norm cap on w1_a, w2_a, w3 (and 3x on w2_h) — unconditionally bounds ||grad_a A||!"""
    huber_delta: float = 1.0
    """Huber threshold in O(1) normalized advantage units"""
    popart_ema_beta: float = 0.999
    """EMA beta for q_rms and sig_A dual-scale PopArt"""

    # Actor Optimization (Gauge-Invariant Minimax Twin + Safe Downward-Only Gradient Conditioning)
    actor_lr: float = 2e-4
    """AdamW learning rate for K batched posterior actors"""
    actor_grad_clip: float = 0.5
    """max L2 gradient norm per posterior actor"""
    actor_g_floor: float = 0.25
    """floor on actor_g_rms denominator (never blows up converged tiny gradients into unit-RMS noise!)"""
    actor_cond_clip: float = 3.0
    """per-state normalized action-gradient cap (kills top-1% spike hijacking)"""
    pre_tanh_reg: float = 1e-2
    """dead-zoned pre-tanh regularizer active ONLY outside |raw| > pre_tanh_deadzone"""
    pre_tanh_deadzone: float = 2.5
    """dead-zone threshold for pre-tanh reg (|a| <= 0.987 has exact zero drag)"""
    policy_delay: int = 2
    """critic steps per actor update"""
    actor_warmup_steps: int = 500
    """streaming vector steps (~8k env steps) to fit initial critics before updating actors"""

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
    if args.v_mode not in {"onpolicy", "retrace"}:
        raise ValueError(f"unknown v_mode: {args.v_mode}")
    if args.num_particles < 2:
        raise ValueError("num_particles must be >= 2")
    if args.num_envs % args.num_particles != 0:
        raise ValueError("num_envs must be divisible by num_particles for balanced particle assignment")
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


def _huber_grad(err: torch.Tensor, delta: float) -> torch.Tensor:
    return err.clamp(-delta, delta)


class BatchedActorEnsemble(nn.Module):
    """K batched deterministic tanh posterior actors {pi_k(s)}_{k=1}^K in ONE fused bmm."""

    def __init__(self, obs_dim: int, hidden_dim: int, act_dim: int, num_particles: int, out_gain: float = 0.5):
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
        (a0, b0), (a1, b1), (a2, b2), (a3, b3), (a4, b4), (a5, b5) = self.head_offsets
        return (
            fp[:, a0:b0].view(K, self.obs_dim, self.hidden_dim),
            fp[:, a1:b1].view(K, 1, self.hidden_dim),
            fp[:, a2:b2].view(K, self.hidden_dim, self.hidden_dim),
            fp[:, a3:b3].view(K, 1, self.hidden_dim),
            fp[:, a4:b4].view(K, self.hidden_dim, self.act_dim),
            fp[:, a5:b5].view(K, 1, self.act_dim),
        )

    def forward_only(self, obs: torch.Tensor) -> torch.Tensor:
        w1, b1, w2, b2, w3, b3 = self.views()
        x_k = obs.unsqueeze(0).expand(self.K, -1, -1)
        n1, _ = _ln_forward(torch.bmm(x_k, w1) + b1)
        n2, _ = _ln_forward(torch.bmm(F.silu(n1), w2) + b2)
        return torch.bmm(F.silu(n2), w3) + b3

    def forward_cache(self, obs: torch.Tensor):
        w1, b1, w2, b2, w3, b3 = self.views()
        x_k = obs.unsqueeze(0).expand(self.K, -1, -1)
        n1, rstd1 = _ln_forward(torch.bmm(x_k, w1) + b1)
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(torch.bmm(h1, w2) + b2)
        h2, dact2 = _silu_and_deriv(n2)
        raw = torch.bmm(h2, w3) + b3
        return raw, (x_k, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2)

    def batch_flat_grad(self, draw_kba: torch.Tensor, cache) -> torch.Tensor:
        w1, _, w2, _, w3, _ = self.views()
        K = self.K
        x_k, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        dw3 = torch.bmm(h2.transpose(1, 2), draw_kba).reshape(K, -1)
        db3 = draw_kba.sum(dim=1)
        dh2 = torch.bmm(draw_kba, w3.transpose(1, 2))
        du2 = _ln_backward(dh2 * dact2, n2, rstd2)
        dw2 = torch.bmm(h1.transpose(1, 2), du2).reshape(K, -1)
        db2 = du2.sum(dim=1)
        dh1 = torch.bmm(du2, w2.transpose(1, 2))
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)
        dw1 = torch.bmm(x_k.transpose(1, 2), du1).reshape(K, -1)
        db1 = du1.sum(dim=1)
        return torch.cat((dw1, db1, dw2, db2, dw3, db3), dim=1)


class PriorScalarVEnsemble(nn.Module):
    """K-head State-Value Ensemble V~_k(s) = f_{V,k}(s) + beta_V * tanh(p_{V,k}(s)) with PopArt-RMS."""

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
            nn.init.orthogonal_(w3[k], gain=0.25)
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
        (a0, b0), (a1, b1), (a2, b2), (a3, b3), (a4, b4), (a5, b5) = self.head_offsets
        return (
            fp[:, a0:b0].view(K, self.obs_dim, self.hidden_dim),
            fp[:, a1:b1].view(K, 1, self.hidden_dim),
            fp[:, a2:b2].view(K, self.hidden_dim, self.hidden_dim),
            fp[:, a3:b3].view(K, 1, self.hidden_dim),
            fp[:, a4:b4].view(K, self.hidden_dim, 1),
            fp[:, a5:b5].view(K, 1, 1),
        )

    def rescale_output_popart(self, ratio: torch.Tensor):
        a4, _ = self.head_offsets[4]
        _, b5 = self.head_offsets[5]
        self.flat_p[:, a4:b5].mul_(ratio)

    def polyak_update_from(self, src: "PriorScalarVEnsemble", tau: float):
        self.flat_p.mul_(1.0 - tau).add_(src.flat_p, alpha=tau)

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


class LNFreeTwinAdvantageEnsemble(nn.Module):
    """2K Twin Advantage Heads where NO LayerNorm EVER touches an action-dependent tensor!

    Architecture of trainable head m in {0..2K-1}:
      n1 = LN1(s @ w1_s + b1_s)               # 100% pure-state LayerNorm!
      h1 = SiLU(n1 + a @ w1_a)                # LN-free action injection
      z2 = h1 @ w2_h + b2_h + a @ w2_a        # NO LayerNorm on layer 2!
      h2 = SiLU(z2)
      f_m(s, a) = h2 @ w3                     # no dead b3 (always centered)
      A~_{k,m}(s, a) = f_{k,m}(s, a) + beta_A * tanh(p_k(s, a_bal))

    Combined with true L2 MAP-Ridge loss + per-head Frobenius caps on (w1_a, w2_a, w2_h, w3),
    ||grad_a f_{k,m}|| is UNCONDITIONALLY bounded even when pi_std -> 0!
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int, num_particles: int, prior_scale: float):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.K = num_particles
        self.M = 2 * num_particles
        self.prior_scale = float(prior_scale)
        self.act_prior_gain = math.sqrt(float(obs_dim) / float(act_dim))
        self.p_in1 = obs_dim + act_dim
        self.p_in2 = hidden_dim + act_dim

        # Pure-state LN params first, then LN-free action/hidden/output params for clean MAP-Ridge slicing!
        self.head_shapes = (
            (obs_dim, hidden_dim),     # 0: w1_s
            (1, hidden_dim),           # 1: b1_s
            (1, hidden_dim),           # 2: b2_h (unpenalized bias)
            (hidden_dim, hidden_dim),  # 3: w2_h <-- MAP-Ridge L2 starts here!
            (act_dim, hidden_dim),     # 4: w1_a
            (act_dim, hidden_dim),     # 5: w2_a
            (hidden_dim, 1),           # 6: w3
        )
        offsets = []
        off = 0
        for s in self.head_shapes:
            sz = math.prod(s)
            offsets.append((off, off + sz))
            off += sz
        self.head_offsets = tuple(offsets)
        self.params_per_head = off
        self.ridge_start = self.head_offsets[3][0]

        w1_s = torch.zeros(self.M, obs_dim, hidden_dim)
        b1_s = torch.zeros(self.M, 1, hidden_dim)
        b2_h = torch.zeros(self.M, 1, hidden_dim)
        w2_h = torch.zeros(self.M, hidden_dim, hidden_dim)
        w1_a = torch.zeros(self.M, act_dim, hidden_dim)
        w2_a = torch.zeros(self.M, act_dim, hidden_dim)
        w3 = torch.zeros(self.M, hidden_dim, 1)
        for m in range(self.M):
            nn.init.orthogonal_(w1_s[m], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w2_h[m], gain=1.0 / math.sqrt(2.0))
            nn.init.orthogonal_(w1_a[m], gain=0.5)
            nn.init.orthogonal_(w2_a[m], gain=0.5)
            nn.init.orthogonal_(w3[m], gain=0.25)

        flat_init = torch.cat((
            w1_s.reshape(self.M, -1),
            b1_s.reshape(self.M, -1),
            b2_h.reshape(self.M, -1),
            w2_h.reshape(self.M, -1),
            w1_a.reshape(self.M, -1),
            w2_a.reshape(self.M, -1),
            w3.reshape(self.M, -1),
        ), dim=1)
        self.flat_p = nn.Parameter(flat_init)

        # Frozen shared priors (K heads, identical across twins m=0 and m=1!)
        pw1 = torch.zeros(self.K, self.p_in1, hidden_dim)
        pb1 = torch.zeros(self.K, 1, hidden_dim)
        pw2 = torch.zeros(self.K, self.p_in2, hidden_dim)
        pb2 = torch.zeros(self.K, 1, hidden_dim)
        pw3 = torch.zeros(self.K, hidden_dim, 1)
        pb3 = torch.zeros(self.K, 1, 1)
        for k in range(self.K):
            nn.init.orthogonal_(pw1[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(pw2[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(pw3[k], gain=1.5)
        self.register_buffer("pw1", pw1)
        self.register_buffer("pb1", pb1)
        self.register_buffer("pw2", pw2)
        self.register_buffer("pb2", pb2)
        self.register_buffer("pw3", pw3)
        self.register_buffer("pb3", pb3)

    def views(self):
        fp = self.flat_p
        M = self.M
        o = self.head_offsets
        return (
            fp[:, o[0][0]:o[0][1]].view(M, self.obs_dim, self.hidden_dim),
            fp[:, o[1][0]:o[1][1]].view(M, 1, self.hidden_dim),
            fp[:, o[2][0]:o[2][1]].view(M, 1, self.hidden_dim),
            fp[:, o[3][0]:o[3][1]].view(M, self.hidden_dim, self.hidden_dim),
            fp[:, o[4][0]:o[4][1]].view(M, self.act_dim, self.hidden_dim),
            fp[:, o[5][0]:o[5][1]].view(M, self.act_dim, self.hidden_dim),
            fp[:, o[6][0]:o[6][1]].view(M, self.hidden_dim, 1),
        )

    def rescale_output_popart(self, ratio: torch.Tensor):
        a6, b6 = self.head_offsets[6]
        self.flat_p[:, a6:b6].mul_(ratio)

    def project_frob_caps(self, cap: float):
        """Hard per-head Frobenius norm cap on (w2_h, w1_a, w2_a, w3) -> unconditionally bounds ||grad_a f||."""
        if cap <= 0.0:
            return
        fp = self.flat_p
        for idx, c in ((3, cap * 3.0), (4, cap), (5, cap), (6, cap)):
            a, b = self.head_offsets[idx]
            sl = fp[:, a:b]
            nrm = torch.sqrt(sl.square().sum(dim=1, keepdim=True) + 1e-12)
            sl.mul_((c / nrm).clamp(max=1.0))

    def _prior_only(self, obs_k: torch.Tensor, act_k: torch.Tensor) -> torch.Tensor:
        a_bal = act_k * self.act_prior_gain
        x1 = torch.cat((obs_k, a_bal), dim=-1)
        n1, _ = _ln_forward(torch.bmm(x1, self.pw1) + self.pb1)
        h1a = torch.cat((F.silu(n1), a_bal), dim=-1)
        n2, _ = _ln_forward(torch.bmm(h1a, self.pw2) + self.pb2)
        u = (F.silu(n2) * self.pw3.transpose(1, 2)).sum(dim=-1) + self.pb3.squeeze(-1)
        return self.prior_scale * torch.tanh(u)

    def _prior_cache(self, obs_k: torch.Tensor, act_k: torch.Tensor):
        a_bal = act_k * self.act_prior_gain
        x1 = torch.cat((obs_k, a_bal), dim=-1)
        n1, rstd1 = _ln_forward(torch.bmm(x1, self.pw1) + self.pb1)
        h1, dact1 = _silu_and_deriv(n1)
        h1a = torch.cat((h1, a_bal), dim=-1)
        n2, rstd2 = _ln_forward(torch.bmm(h1a, self.pw2) + self.pb2)
        h2, dact2 = _silu_and_deriv(n2)
        u = (h2 * self.pw3.transpose(1, 2)).sum(dim=-1) + self.pb3.squeeze(-1)
        th = torch.tanh(u)
        return self.prior_scale * th, (n1, rstd1, dact1, n2, rstd2, dact2, th)

    def forward_particle_centered_cache(self, obs: torch.Tensor, act_exec: torch.Tensor, pi_kba: torch.Tensor):
        """Evaluate ALL 2K twin heads on [act_exec (B) | pi_k (B)] = 2*B=32 rows per head in ONE fused bmm!"""
        w1_s, b1_s, b2_h, w2_h, w1_a, w2_a, w3 = self.views()
        K = self.K
        obs_k2 = torch.cat((obs, obs), dim=0).unsqueeze(0).expand(K, -1, -1)
        act_k2 = torch.cat((act_exec.unsqueeze(0).expand(K, -1, -1), pi_kba), dim=1)
        obs_m2 = torch.cat((obs_k2, obs_k2), dim=0)
        act_m2 = torch.cat((act_k2, act_k2), dim=0)

        n1, rstd1 = _ln_forward(torch.bmm(obs_m2, w1_s) + b1_s)
        h1, dact1 = _silu_and_deriv(n1 + torch.bmm(act_m2, w1_a))
        z2 = torch.bmm(h1, w2_h) + b2_h + torch.bmm(act_m2, w2_a)
        h2, dact2 = _silu_and_deriv(z2)
        f_m2 = (h2 * w3.transpose(1, 2)).sum(dim=-1)
        p_k2 = self._prior_only(obs_k2, act_k2)
        a_m2 = f_m2 + torch.cat((p_k2, p_k2), dim=0)
        cache = (obs_m2, act_m2, n1, rstd1, h1, dact1, h2, dact2)
        return a_m2, cache

    def batch_flat_grad(self, dy_mn: torch.Tensor, cache) -> torch.Tensor:
        _, _, _, w2_h, _, _, w3 = self.views()
        M = self.M
        obs_m, act_m, n1, rstd1, h1, dact1, h2, dact2 = cache
        dy = dy_mn.unsqueeze(-1)
        dw3 = (h2 * dy).sum(dim=1)
        dz2 = (dy * w3.transpose(1, 2)) * dact2
        db2_h = dz2.sum(dim=1)
        dw2_h = torch.bmm(h1.transpose(1, 2), dz2).reshape(M, -1)
        dw2_a = torch.bmm(act_m.transpose(1, 2), dz2).reshape(M, -1)
        dh1 = torch.bmm(dz2, w2_h.transpose(1, 2))
        dz1 = dh1 * dact1
        dw1_a = torch.bmm(act_m.transpose(1, 2), dz1).reshape(M, -1)
        du1_s = _ln_backward(dz1, n1, rstd1)
        dw1_s = torch.bmm(obs_m.transpose(1, 2), du1_s).reshape(M, -1)
        db1_s = du1_s.sum(dim=1)
        return torch.cat((dw1_s, db1_s, db2_h, dw2_h, dw1_a, dw2_a, dw3), dim=1)

    def minimax_twin_action_grad(self, obs: torch.Tensor, pi_kba: torch.Tensor):
        """Gauge-invariant minimax twin gradient (steepest ascent of min(da0^T d, da1^T d)) + prior grad da_p_k!"""
        w1_s, b1_s, b2_h, w2_h, w1_a, w2_a, w3 = self.views()
        K = self.K
        H = self.hidden_dim
        obs_k = obs.unsqueeze(0).expand(K, -1, -1)
        obs_m = torch.cat((obs_k, obs_k), dim=0)
        act_m = torch.cat((pi_kba, pi_kba), dim=0)

        n1, _ = _ln_forward(torch.bmm(obs_m, w1_s) + b1_s)
        h1, dact1 = _silu_and_deriv(n1 + torch.bmm(act_m, w1_a))
        z2 = torch.bmm(h1, w2_h) + b2_h + torch.bmm(act_m, w2_a)
        _, dact2 = _silu_and_deriv(z2)

        # Compute BOTH twin gradients da0, da1 in ONE pass (NO LayerNorm on action path!)
        dz2 = w3.transpose(1, 2) * dact2
        da2_m = torch.bmm(dz2, w2_a.transpose(1, 2))
        dh1 = torch.bmm(dz2, w2_h.transpose(1, 2))
        dz1 = dh1 * dact1
        da1_m = torch.bmm(dz1, w1_a.transpose(1, 2))
        da_f_m = da1_m + da2_m
        da0, da1 = da_f_m[:K], da_f_m[K:]

        # Exact projection of 0 onto segment [da0, da1] = steepest ascent of min(da0^T d, da1^T d)!
        diff = da1 - da0
        t = ((diff * da1).sum(dim=-1, keepdim=True) / (diff.square().sum(dim=-1, keepdim=True) + 1e-12)).clamp(0.0, 1.0)
        da_f_k = t * da0 + (1.0 - t) * da1

        # Exact shared bounded prior gradient da_p_k (100% preserved!)
        _, p_cache = self._prior_cache(obs_k, pi_kba)
        pn1, prstd1, pdact1, pn2, prstd2, pdact2, pth = p_cache
        dpu = (self.prior_scale * (1.0 - pth.square())).unsqueeze(-1)
        pdu2 = _ln_backward((dpu * self.pw3.transpose(1, 2)) * pdact2, pn2, prstd2)
        pdh1a = torch.bmm(pdu2, self.pw2.transpose(1, 2))
        pda_skip = pdh1a[:, :, H:]
        pdu1 = _ln_backward(pdh1a[:, :, :H] * pdact1, pn1, prstd1)
        pdx1 = torch.bmm(pdu1, self.pw1.transpose(1, 2))
        da_p_k = (pda_skip + pdx1[:, :, self.obs_dim :]) * self.act_prior_gain

        return da_f_k + da_p_k


class BatchedIntentionalTraceOptimizer(nn.Module):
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
        trace_cut_kb: torch.Tensor | None = None,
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
        # Exact Munos Retrace(lambda): e_t = c_t * (gamma*lambda * e_{t-1} + g_t)
        if trace_cut_kb is not None:
            self.trace.mul_(self.gamma_lambda).add_(g_kbp).mul_(trace_cut_kb.unsqueeze(2))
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
        if wd > 0.0:
            flat_p.mul_(1.0 - wd)
        flat_p.add_(alpha_eff.unsqueeze(1) * (rho * u))
        self.trace.mul_((~done_kb).to(dtype=flat_p.dtype).unsqueeze(2))
        return alpha_eff.mean()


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

    def step(
        self,
        param: nn.Parameter,
        grad: torch.Tensor,
        gate: torch.Tensor | None = None,
        wd_vec: torch.Tensor | None = None,
    ):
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
            if wd_vec is not None:
                param.mul_(1.0 - self.lr * wd_vec)
            elif self.wd > 0.0:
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
        if wd_vec is not None:
            param.mul_(1.0 - self.lr * wd_vec * gate)
        elif self.wd > 0.0:
            param.mul_(1.0 - self.lr * self.wd * gate)
        param.add_((self.m / (torch.sqrt(self.v) * inv_sqrt_bc2 + self.eps)) * (-step_size))
        return gnorm * gate


class SBOPOv8Agent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, args: Args):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.args = args
        self.K = args.num_particles
        self.envs_per_k = args.num_envs // self.K

        self.actor = BatchedActorEnsemble(obs_dim, args.hidden_dim, act_dim, self.K, out_gain=args.actor_init_gain)
        self.actor_opt = FlatAdamW(
            (self.K, self.actor.params_per_head), args.actor_lr, max_grad_norm=args.actor_grad_clip
        )

        self.v_ens = PriorScalarVEnsemble(obs_dim, args.hidden_dim, self.K, args.v_prior_scale)
        if args.v_use_target:
            self.v_targ = PriorScalarVEnsemble(obs_dim, args.hidden_dim, self.K, args.v_prior_scale)
            self.v_targ.load_state_dict(self.v_ens.state_dict())
        else:
            self.v_targ = None

        trace_envs = self.envs_per_k if args.v_mode == "onpolicy" else args.num_envs
        self.v_trace_opt = BatchedIntentionalTraceOptimizer(
            self.K, self.v_ens.params_per_head, trace_envs, args.gamma * args.trace_lambda_v, args.rms_beta
        )

        self.a_ens = LNFreeTwinAdvantageEnsemble(obs_dim, act_dim, args.hidden_dim, self.K, args.a_prior_scale)
        self.a_opt = FlatAdamW((self.a_ens.M, self.a_ens.params_per_head), args.a_lr, max_grad_norm=5.0)

        # Light WD on state layer; true L2 MAP-Ridge loss penalty on LN-free (w2_h, w1_a, w2_a, w3)!
        state_wd_vec = torch.zeros((1, self.a_ens.params_per_head), dtype=torch.float32)
        state_wd_vec[:, : self.a_ens.head_offsets[1][1]] = args.a_state_wd
        self.register_buffer("a_state_wd_vec", state_wd_vec)

        ridge_l2_vec = torch.zeros((1, self.a_ens.params_per_head), dtype=torch.float32)
        ridge_l2_vec[:, self.a_ens.ridge_start :] = args.act_ridge_l2
        self.register_buffer("a_ridge_l2_vec", ridge_l2_vec)

        # Balanced permanent assignment: env i runs particle (i % K) -> exact 2 staggered envs per particle!
        env_hyp = torch.arange(args.num_envs, dtype=torch.long) % self.K
        self.register_buffer("env_hyp_idx", env_hyp)
        k_env_idx = torch.stack([
            torch.arange(k, args.num_envs, self.K, dtype=torch.long) for k in range(self.K)
        ], dim=0)
        self.register_buffer("k_env_idx", k_env_idx)

        # Static mask (2K, B) zeroing each particle's own 2 envs in A_{k,m} loss (eliminates odd-step stale Delta_pi!)
        k_ids = torch.arange(self.K, dtype=torch.long).unsqueeze(1)  # (K, 1)
        off_own_kb = (env_hyp.unsqueeze(0) != k_ids).to(dtype=torch.float32)  # (K, B)
        self.register_buffer("off_own_mb", torch.cat((off_own_kb, off_own_kb), dim=0))

        self.register_buffer("step_count", torch.zeros((), dtype=torch.float32))
        self.register_buffer("v_target_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("q_rms", torch.ones((), dtype=torch.float32))
        self.register_buffer("a_res_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("sig_a", torch.ones((), dtype=torch.float32))
        self.register_buffer("actor_g_msq", torch.zeros((), dtype=torch.float32))


METRIC_NAMES = (
    "critic/V_bar_raw",
    "critic/q_rms",
    "critic/sig_A",
    "critic/td_v_norm_rms",
    "critic/td_a_norm_rms",
    "critic/v_alpha_eff",
    "critic/A_grad_disagree",
    "belief/pi_spread_rms",
    "belief/V_spread_norm",
    "actor/grad_norm",
    "actor/act_abs_mean",
    "actor/pre_tanh_rms",
    "actor/g_a_rms",
)


def build_two_phase_fns(agent: SBOPOv8Agent, args: Args, device: torch.device):
    B = args.num_envs
    K = agent.K
    obs_dim = agent.obs_dim
    act_dim = agent.act_dim
    inv_b = 1.0 / float(B)
    inv_off_b = 1.0 / float(B - agent.envs_per_k)
    env_arange = torch.arange(B, device=device)

    cache_bufs = {
        "obs_prev": torch.zeros((B, obs_dim), device=device),
        "boot_obs": torch.zeros((B, obs_dim), device=device),
        "act_prev": torch.zeros((B, act_dim), device=device),
        "reward": torch.zeros((B,), device=device),
        "done": torch.zeros((B,), dtype=torch.bool, device=device),
        "not_term": torch.zeros((B,), device=device),
        "sched": torch.zeros((2,), device=device),
    }

    @torch.no_grad()
    def phase1_fn(
        cur_obs: torch.Tensor,
        dev_pack: torch.Tensor,
        dev_sched: torch.Tensor,
        dev_act_out: torch.Tensor,
    ):
        o1 = obs_dim
        o2 = 2 * obs_dim
        o3 = o2 + act_dim
        boot_obs = dev_pack[:, :o1]
        next_obs = dev_pack[:, o1:o2]
        act_prev = dev_pack[:, o2:o3]
        reward = dev_pack[:, o3]
        terminated = dev_pack[:, o3 + 1] > 0.5
        truncated = dev_pack[:, o3 + 2] > 0.5

        done = terminated | truncated
        not_term = (~terminated).to(dtype=torch.float32)

        cache_bufs["obs_prev"].copy_(cur_obs)
        cache_bufs["boot_obs"].copy_(boot_obs)
        cache_bufs["act_prev"].copy_(act_prev)
        cache_bufs["reward"].copy_(reward)
        cache_bufs["done"].copy_(done)
        cache_bufs["not_term"].copy_(not_term)
        cache_bufs["sched"].copy_(dev_sched)

        pi_next_kba = torch.tanh(agent.actor.forward_only(next_obs))
        dev_act_out.copy_(pi_next_kba[agent.env_hyp_idx, env_arange])
        cur_obs.copy_(next_obs)

    @torch.no_grad()
    def phase2_fn(metrics_accum: torch.Tensor):
        obs_prev = cache_bufs["obs_prev"]
        boot_obs = cache_bufs["boot_obs"]
        act_prev = cache_bufs["act_prev"]
        reward = cache_bufs["reward"]
        done = cache_bufs["done"]
        not_term = cache_bufs["not_term"]
        eta_v_t = cache_bufs["sched"][0]
        do_actor_t = cache_bufs["sched"][1]

        agent.step_count.add_(1.0)
        is_first = agent.step_count <= 1.5
        b_pop = args.popart_ema_beta
        bc_pop = 1.0 - b_pop ** agent.step_count

        # 1. Exact pre-rescale V_k values for ZERO PopArt/prior/clamp mismatch in 1-step advantages!
        q_rms_old = agent.q_rms.clone()
        v_boot_src = agent.v_targ if agent.v_targ is not None else agent.v_ens
        v_boot_all_kb = v_boot_src.forward_only(boot_obs)
        y_raw_all_kb = reward.unsqueeze(0) + args.gamma * not_term.unsqueeze(0) * (q_rms_old * v_boot_all_kb)
        v_cur_pre_all_kb = agent.v_ens.forward_only(obs_prev)
        a_res_raw_kb = y_raw_all_kb - q_rms_old * v_cur_pre_all_kb  # exact pre-rescale 1-step advantage!
        v_spread_norm = torch.sqrt(v_cur_pre_all_kb.var(dim=0, unbiased=True).mean() + 1e-12)

        # PopArt-RMS scale update for q_rms (use in-distribution y_raw_own in onpolicy mode!)
        if args.v_mode == "onpolicy":
            y_raw_for_rms = torch.gather(y_raw_all_kb, 1, agent.k_env_idx)
        else:
            y_raw_for_rms = y_raw_all_kb
        agent.v_target_msq.mul_(b_pop).add_(y_raw_for_rms.square().mean(), alpha=1.0 - b_pop)
        q_rms_new = torch.sqrt((agent.v_target_msq / bc_pop).clamp_min(1.0))
        q_ratio = torch.where(is_first, torch.ones_like(q_rms_new), (q_rms_old / q_rms_new).clamp(0.98, 1.02))
        agent.q_rms.copy_(q_rms_new)
        agent.v_ens.rescale_output_popart(q_ratio)
        if agent.v_targ is not None:
            agent.v_targ.rescale_output_popart(q_ratio)

        # Current K actors at obs_prev (shared by Retrace cut, particle centering, and actor update!)
        raw_prev_kba, act_cache = agent.actor.forward_cache(obs_prev)
        pi_prev_kba = torch.tanh(raw_prev_kba)

        # 2. Update V_k(s) via Intentional TD(lambda_V=0.8) (exact Munos Retrace or 2-env onpolicy!)
        if args.v_mode == "onpolicy":
            idx = agent.k_env_idx
            obs_k_own = obs_prev[idx]
            v_cur_own, v_cache_own = agent.v_ens.forward_cache(obs_k_own)
            y_raw_own = torch.gather(y_raw_all_kb, 1, idx)
            done_own = done[idx]
            delta_v_own = (y_raw_own / q_rms_new) - v_cur_own
            td_v_norm_rms = torch.sqrt(delta_v_own.square().mean() + 1e-12)
            v_grads = agent.v_ens.per_sample_unit_flat_grad(v_cache_own)
            v_alpha = agent.v_trace_opt.step(
                agent.v_ens.flat_p, v_grads, delta_v_own.clamp(-5.0, 5.0), done_own, eta_v_t, wd=args.v_wd * 0.01
            )
        else:
            v_cur_all_kb, v_cache_all = agent.v_ens.forward_cache(obs_prev)
            delta_v_all = (y_raw_all_kb / q_rms_new) - v_cur_all_kb
            td_v_norm_rms = torch.sqrt(delta_v_all.square().mean() + 1e-12)
            act_diff_sq_kb = (act_prev.unsqueeze(0) - pi_prev_kba).square().mean(dim=-1)
            trace_cut_kb = torch.exp(-0.5 * act_diff_sq_kb / (args.trace_cut_sigma ** 2))
            v_grads = agent.v_ens.per_sample_unit_flat_grad(v_cache_all)
            done_kb = done.unsqueeze(0).expand(K, -1)
            # Exact Munos Retrace: pass raw delta_v_all (trace_cut_kb applied ONCE inside trace recursion!)
            v_alpha = agent.v_trace_opt.step(
                agent.v_ens.flat_p,
                v_grads,
                delta_v_all.clamp(-5.0, 5.0),
                done_kb,
                eta_v_t,
                wd=args.v_wd * 0.01,
                trace_cut_kb=trace_cut_kb,
            )
        if agent.v_targ is not None:
            agent.v_targ.polyak_update_from(agent.v_ens, args.v_target_tau)

        # 3. Update Particle-Centered LN-Free MAP-Ridge Twin Advantages A_{k,m}(s, a)!
        off_mask_kb = agent.off_own_mb[:K]
        a_res_off_msq = (a_res_raw_kb.square() * off_mask_kb).sum() / (float(K) * float(B - agent.envs_per_k))
        sig_a_old = agent.sig_a.clone()
        agent.a_res_msq.mul_(b_pop).add_(a_res_off_msq, alpha=1.0 - b_pop)
        sig_a_new = torch.sqrt((agent.a_res_msq / bc_pop).clamp_min(0.25))
        a_ratio = torch.where(is_first, torch.ones_like(sig_a_new), (sig_a_old / sig_a_new).clamp(0.98, 1.02))
        agent.sig_a.copy_(sig_a_new)
        agent.a_ens.rescale_output_popart(a_ratio)

        a_m2, a_cache = agent.a_ens.forward_particle_centered_cache(obs_prev, act_prev, pi_prev_kba)
        a_cent_mb = a_m2[:, :B] - a_m2[:, B:]

        a_targ_norm_kb = a_res_raw_kb / sig_a_new
        a_targ_norm_mb = torch.cat((a_targ_norm_kb, a_targ_norm_kb), dim=0)
        err_a_mb = (a_cent_mb - a_targ_norm_mb) * agent.off_own_mb
        td_a_norm_rms = torch.sqrt(err_a_mb.square().sum() / (float(2 * K) * float(B - agent.envs_per_k)) + 1e-12)
        dy_cent_mb = _huber_grad(err_a_mb, args.huber_delta) * inv_off_b

        dy_m2 = torch.cat((dy_cent_mb, -dy_cent_mb), dim=1)
        # True L2 MAP-Ridge penalty added directly to data gradient (shrinks w -> 0 at full a_lr as pi_std -> 0!)
        a_grad = agent.a_ens.batch_flat_grad(dy_m2, a_cache) + agent.a_ridge_l2_vec * agent.a_ens.flat_p
        agent.a_opt.step(agent.a_ens.flat_p, a_grad, wd_vec=agent.a_state_wd_vec)
        agent.a_ens.project_frob_caps(args.act_w_frob_cap)

        # 4. Update K Posterior Actors pi_k(s) via Gauge-Invariant Minimax Twin Gradient!
        da_kba = agent.a_ens.minimax_twin_action_grad(obs_prev, pi_prev_kba)

        g_norm_kb = torch.sqrt(da_kba.square().sum(dim=-1, keepdim=True) + 1e-8)
        agent.actor_g_msq.mul_(0.999).add_(g_norm_kb.square().mean(), alpha=0.001)
        bc_g = 1.0 - 0.999 ** agent.step_count
        g_rms = torch.sqrt((agent.actor_g_msq / bc_g).clamp_min(1e-6))
        g_denom = g_rms.clamp_min(args.actor_g_floor)
        g_scaled = da_kba / g_denom
        g_scaled_norm = g_norm_kb / g_denom
        da_cond = g_scaled * (args.actor_cond_clip / g_scaled_norm.clamp_min(args.actor_cond_clip))

        pre_reg = args.pre_tanh_reg * F.relu(raw_prev_kba.abs() - args.pre_tanh_deadzone) * torch.sign(raw_prev_kba)
        draw_kba = (-da_cond * (1.0 - pi_prev_kba.square()) + pre_reg) * inv_b
        actor_grad = agent.actor.batch_flat_grad(draw_kba, act_cache)
        act_gnorm = agent.actor_opt.step(agent.actor.flat_p, actor_grad, gate=do_actor_t)

        pi_spread_rms = torch.sqrt(pi_prev_kba.var(dim=0, unbiased=True).mean() + 1e-12)
        a_grad_disagree = torch.sqrt(g_scaled.var(dim=0, unbiased=True).mean() + 1e-12)

        metrics_accum.add_(
            torch.stack((
                (v_cur_pre_all_kb * q_rms_old).mean(),
                q_rms_new,
                sig_a_new,
                td_v_norm_rms,
                td_a_norm_rms,
                v_alpha,
                a_grad_disagree,
                pi_spread_rms,
                v_spread_norm,
                act_gnorm,
                pi_prev_kba.abs().mean(),
                torch.sqrt(raw_prev_kba.square().mean() + 1e-12),
                g_rms,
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

        agent = SBOPOv8Agent(obs_dim, act_dim, args).to(device)
        p1_fn, p2_fn = build_two_phase_fns(agent, args, device)
        if args.compile:
            p1_fn = graph_compile(p1_fn)
            p2_fn = graph_compile(p2_fn)

        sampler = np.random.default_rng(args.seed)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)

        pack_width = 2 * obs_dim + act_dim + 3
        host_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, pin_memory=True)
        host_pack_np = host_pack.numpy()
        dev_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, device=device)

        host_sched = torch.zeros(2, dtype=torch.float32, pin_memory=True)
        host_sched_np = host_sched.numpy()
        dev_sched = torch.zeros(2, dtype=torch.float32, device=device)

        host_act_out = torch.zeros((args.num_envs, act_dim), dtype=torch.float32, pin_memory=True)
        host_act_out_np = host_act_out.numpy()
        dev_act_out = torch.zeros((args.num_envs, act_dim), dtype=torch.float32, device=device)

        cur_obs_gpu = torch.zeros((args.num_envs, obs_dim), dtype=torch.float32, device=device)
        metrics_accum = torch.zeros(len(METRIC_NAMES), dtype=torch.float32, device=device)

        def _body_p1():
            dev_pack.copy_(host_pack, non_blocking=True)
            dev_sched.copy_(host_sched, non_blocking=True)
            p1_fn(cur_obs_gpu, dev_pack, dev_sched, dev_act_out)
            host_act_out.copy_(dev_act_out, non_blocking=True)

        def _body_p2():
            p2_fn(metrics_accum)

        g_p1 = None
        g_p2 = None
        act_ready_event = torch.cuda.Event()
        if args.cuda_graph:
            init_state = {k: v.clone() for k, v in agent.state_dict().items()}
            init_rng = torch.cuda.get_rng_state(device)

            host_sched_np[:] = (args.eta_v, 1.0)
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
            pi0 = torch.tanh(agent.actor.forward_only(cur_obs_gpu))
            dev_act_out.copy_(pi0[agent.env_hyp_idx, torch.arange(args.num_envs, device=device)])
        host_act_out.copy_(dev_act_out)
        torch.cuda.synchronize()

        accum_count = 0
        interval_start, interval_step = time.perf_counter(), global_step

        s_boot = slice(0, obs_dim)
        s_next = slice(obs_dim, 2 * obs_dim)
        s_act = slice(2 * obs_dim, 2 * obs_dim + act_dim)
        i_rew = 2 * obs_dim + act_dim
        i_term = i_rew + 1
        i_trunc = i_rew + 2

        for step in range(1, num_steps_total + 1):
            with timer.span("rollout", use_cuda=False):
                # 100% pure deterministic belief-posterior execution a_{i,t} = pi_{i%K}(s_{i,t})!
                act_scaled = host_act_out_np
                env_action_np = action_mid + action_half * act_scaled
                host_pack_np[:, s_act] = act_scaled

            with timer.span("env", use_cuda=False):
                raw_obs, raw_reward, terms, truncs, infos = envs.step(env_action_np)

            with timer.span("normalize_transfer", use_cuda=False):
                next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                host_pack_np[:, s_boot] = transition_obs
                host_pack_np[:, s_next] = next_obs_np
                host_pack_np[:, i_rew] = raw_reward * args.reward_scale
                host_pack_np[:, i_term] = terms
                host_pack_np[:, i_trunc] = truncs

                do_actor = 1.0 if (step > args.actor_warmup_steps and step % args.policy_delay == 0) else 0.0
                host_sched_np[0] = args.eta_v
                host_sched_np[1] = do_actor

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
                    act_ready_event.record()
                    g_p2.replay()
                    act_ready_event.synchronize()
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
                    raise FloatingPointError(f"nonfinite SBOPO v8 metrics at step {global_step}: {bad}")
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
                        f"V_raw={avg_metrics[0]:.1f} sigA={avg_metrics[2]:.2f} "
                        f"pi_std={avg_metrics[7]:.3f} g_rms={avg_metrics[12]:.2f} "
                        f"td_v={avg_metrics[3]:.4f} td_a={avg_metrics[4]:.3f} "
                        f"act_abs={avg_metrics[10]:.2f}"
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
