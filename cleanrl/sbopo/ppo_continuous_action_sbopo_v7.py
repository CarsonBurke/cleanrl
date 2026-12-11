# Streaming Bayes-Optimal Policy Optimization (SBOPO) v7 — Continuous-Action Policy-Posterior PSRL.
#
# Core breakthrough (strictly streaming: zero replay buffer, zero rollout buffer, zero BPTT,
# zero exogenous exploration schedules, zero white-noise action injection, zero param/sampling bloat):
# 1. Global Policy-Posterior Ensemble {(pi_k, V_k, A_{k,1}, A_{k,2})}_{k=1}^K (K=8 > d_a=6):
#    - Shatters the v6 Visited-Action Bowl Trap globally AND locally: instead of querying scalar
#      sigma_epi(s, mu(s)) at the already-exploited action (where both value std and its gradient
#      vanish), belief b_t induces K=8 deterministic tanh posterior policies pi_k(s) = argmax_a Q_k(s,a).
#    - Episodic PSRL execution: env i samples k_i ~ Uniform{0..K-1} on reset and executes
#      a_{i,t} = pi_{k_i}(s_{i,t}) with ZERO injected white noise and ZERO time-decay schedule!
#    - K=8 gives affine rank K-1 = 7 > d_a = 6 (full 6D action contrast across parallel envs without
#      any replay buffer) and collapses smoothly to pi_1 = ... = pi_8 = pi* (0.0 noise tax) purely as
#      a function of posterior belief contraction!
# 2. Ensemble-Centered Dueling Twin-Shared-Prior Critics + Dual-Scale PopArt-RMS:
#      Q_{k,m}(s, a) = q_rms * V~_k(s) + sig_A * (A~_{k,m}(s, a) - mean_j A~_{k,m}(s, sg(pi_j(s))))
#    - Twin heads m in {0,1} share the EXACT same bounded, action-balanced frozen prior
#      beta_prior * tanh(p_k(s, a)) -> min_m Q_{k,m} kills DDPG/TD3 maximization overestimation
#      while 100% preserving genuine Bayesian prior optimism and multi-step VoI backup!
#    - Exact on-manifold mixture centering eliminates 95-99% V(s) collinearity leak from A_{k,m}.
#    - Split-lambda training: V_k(s) uses Retrace-cut Intentional TD(lambda_V=0.8) (or AdamW) at
#      scale q_rms; A_{k,m}(s,a) uses 1-step (lambda_A=0) Huber loss via AdamW at scale sig_A!
# 3. Per-State Conditioned Pathwise Actor + Dead-Zoned Pre-Tanh Regularizer:
#    - Normalizes & soft-clips per-state ||grad_a A_k|| at 3.0*rms (eliminates top-1% spike hijacking
#      identified in benchmarks/reppo_rootcause) and applies zero drag inside |raw| <= 2.5 (|a| <= 0.987)
#      so HalfCheetah hits crisp +-0.99 bang-bang sprint torques.
# 4. Optional Lean Streaming SALE (AvgL1Norm) 1-Step Dynamics Encoder (--use-sale, ~51k params):
#    - Grounds action representations in 17-dim deterministic physics transitions s_t, a_t -> s_{t+1}
#      purely online (zero replay) and channels exact dz_sa/da straight into the actor's pathwise grad!
# 5. AMD ROCm gfx1201 Make-Fast Architecture:
#    - Phase 1 (CPU-blocking critical path): ONLY 1 batched actor forward (~60 us!).
#    - Phase 2 (overlaps CPU envs.step()): single batched (16, 144, 128) rocBLAS bmm for centered
#      twin advantages + V_k + actors (+ optional SALE), shared HIP Graph pool, zero GPU RNG!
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
    """total environment transitions"""
    num_envs: int = 16
    """parallel staggered environments"""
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
    """number of posterior particles K (must be >= act_dim + 1; K=8 gives full 6D rank on HalfCheetah)"""
    hidden_dim: int = 128
    """hidden width for actors, V_k, and A_{k,m}"""
    prior_scale: float = 1.0
    """bounded frozen randomized prior scale beta_prior in O(1) advantage sigma_A space"""
    actor_init_gain: float = 0.5
    """initial orthogonal output gain for K posterior actors (immediate coherent 6D diversity at step 1)"""

    # Split-Lambda Critic Optimization (V_k vs A_{k,m})
    v_opt_mode: str = "adamw"
    """V_k optimizer: 'adamw' (unbiased 1-step joint dueling Huber AdamW, fast on gfx1201) or 'intentional'"""
    trace_lambda_v: float = 0.8
    """eligibility trace lambda for V_k when v_opt_mode=='intentional'"""
    trace_cut_sigma: float = 0.35
    """soft Retrace off-policy trace cut width on ||a_t - pi_k(s_t)||_rms for V_k"""
    eta_v: float = 0.08
    """base Intentional step-size target for V_k"""
    eta_scale_power: float = 0.0
    """N**eta_scale_power scaling on eta_v (0.0 avoids double-scaling with inv_sqrt_n)"""
    rms_beta: float = 0.99
    """EMA beta for Intentional diagonal RMS preconditioner"""
    critic_lr: float = 5e-4
    """AdamW learning rate for A_{k,m} (and V_k when v_opt_mode=='adamw')"""
    critic_wd: float = 1e-4
    """prior-anchoring weight decay on critics"""
    huber_delta: float = 1.0
    """Huber transition threshold in O(1) normalized TD units (robust to heavy-tailed streaming outliers)"""
    popart_ema_beta: float = 0.999
    """EMA beta for q_rms and sigma_A dual-scale PopArt"""
    target_tau: float = 0.005
    """Polyak target EMA rate (200 gradient steps = TD7's 250-step target cadence)"""
    belief_target_smooth: float = 0.5
    """belief-driven target smoothing multiplier on std_j(pi_targ_j(s')); collapses to 0 automatically"""
    target_noise_clip: float = 0.3
    """clip on belief-driven target smoothing perturbation"""

    # Actor Optimization
    actor_lr: float = 2e-4
    """AdamW learning rate for K batched posterior actors"""
    actor_grad_clip: float = 0.5
    """max L2 gradient norm per posterior actor"""
    actor_cond_clip: float = 3.0
    """per-state normalized action-gradient cap (kills top-1% spike hijacking)"""
    pre_tanh_reg: float = 1e-2
    """dead-zoned pre-tanh regularizer active ONLY outside |raw| > 2.5 (|a| > 0.987)"""
    pre_tanh_deadzone: float = 2.5
    """dead-zone threshold for pre-tanh reg"""
    policy_delay: int = 2
    """critic steps per actor update"""
    actor_warmup_steps: int = 500
    """streaming vector steps (~8k env steps) to fit initial critics before updating actors"""

    # Optional Streaming SALE (AvgL1Norm) 1-Step Dynamics Encoder
    use_sale: bool = False
    """enable lean 1-step streaming AvgL1Norm state-action encoder (zero replay)"""
    sale_dim: int = 128
    """SALE latent dimension zs / zsa"""
    sale_lr: float = 3e-4
    """AdamW lr for streaming SALE encoder"""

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
    if args.v_opt_mode not in {"intentional", "adamw"}:
        raise ValueError(f"unknown v_opt_mode: {args.v_opt_mode}")
    if args.num_particles < 2:
        raise ValueError("num_particles must be >= 2")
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


def _avg_l1_forward(x: torch.Tensor, eps: float = 1e-5):
    m = x.abs().mean(dim=-1, keepdim=True)
    inv_m = 1.0 / m.clamp_min(eps)
    n = x * inv_m
    active = (m > eps).to(dtype=x.dtype)
    return n, inv_m, active, torch.sign(x)


def _avg_l1_backward(dn: torch.Tensor, n: torch.Tensor, inv_m: torch.Tensor, active: torch.Tensor, sgn: torch.Tensor):
    proj = (dn * n).mean(dim=-1, keepdim=True) * active
    return (dn - sgn * proj) * inv_m


def _huber_grad(err: torch.Tensor, delta: float) -> torch.Tensor:
    """Exact d/d(pred) of Huber(pred - target, delta) = clamp(pred - target, -delta, +delta)."""
    return err.clamp(-delta, delta)


class StreamingSALE(nn.Module):
    """Lean 1-step streaming AvgL1Norm state-action dynamics encoder (TD7 SALE, zero replay).

    zs  = AvgL1Norm(f_2(SiLU(f_1(obs))))
    zsa = g_2(SiLU(g_1([zs, act])))
    Trained online to predict sg(zs(s_{t+1})) from (zs(s_t), a_t).
    Supports exact analytical parameter gradients AND exact action Jacobian dzsa/da!
    """

    def __init__(self, obs_dim: int, act_dim: int, z_dim: int):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.z_dim = z_dim
        self.shapes = (
            (z_dim, obs_dim),          # f1_w
            (z_dim,),                  # f1_b
            (z_dim, z_dim),            # f2_w
            (z_dim,),                  # f2_b
            (z_dim, z_dim + act_dim),  # g1_w
            (z_dim,),                  # g1_b
            (z_dim, z_dim),            # g2_w
            (z_dim,),                  # g2_b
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
            f1w, _, f2w, _, g1w, _, g2w, _ = self.views()
            nn.init.orthogonal_(f1w, gain=math.sqrt(2.0))
            nn.init.orthogonal_(f2w, gain=1.0)
            nn.init.orthogonal_(g1w, gain=math.sqrt(2.0))
            nn.init.orthogonal_(g2w, gain=1.0)

    def views(self):
        fp = self.flat_p
        return tuple(fp[a:b].view(s) for (a, b), s in zip(self.offsets, self.shapes))

    def polyak_update_from(self, src: "StreamingSALE", tau: float):
        self.flat_p.mul_(1.0 - tau).add_(src.flat_p, alpha=tau)

    def encode_s_only(self, obs: torch.Tensor) -> torch.Tensor:
        f1w, f1b, f2w, f2b, _, _, _, _ = self.views()
        h1 = F.silu(F.linear(obs, f1w, f1b))
        zs, _, _, _ = _avg_l1_forward(F.linear(h1, f2w, f2b))
        return zs

    def encode_sa_only(self, zs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        _, _, _, _, g1w, g1b, g2w, g2b = self.views()
        h = F.silu(F.linear(torch.cat((zs, act), dim=-1), g1w, g1b))
        return F.linear(h, g2w, g2b)

    def encode_sa_cache(self, zs: torch.Tensor, act: torch.Tensor):
        _, _, _, _, g1w, g1b, g2w, g2b = self.views()
        x = torch.cat((zs, act), dim=-1)
        u = F.linear(x, g1w, g1b)
        h, dh = _silu_and_deriv(u)
        zsa = F.linear(h, g2w, g2b)
        return zsa, (dh,)

    def zsa_action_grad(self, dzsa: torch.Tensor, sa_cache) -> torch.Tensor:
        """Exact analytical dL/da (..., act_dim) through fixed zsa(zs, a)."""
        _, _, _, _, g1w, _, g2w, _ = self.views()
        (dh,) = sa_cache
        du = (dzsa @ g2w) * dh
        dx = du @ g1w
        return dx[..., self.z_dim :]

    def forward_train_grad(self, obs: torch.Tensor, act: torch.Tensor, zs_next_sg: torch.Tensor):
        """1-step online MSE loss 0.5 * mean_B sum_z (zsa - zs_next_sg)^2 -> (loss_mse, flat_grad)."""
        f1w, f1b, f2w, f2b, g1w, g1b, g2w, g2b = self.views()
        B = obs.shape[0]
        inv_b = 1.0 / float(B * self.z_dim)

        u1 = F.linear(obs, f1w, f1b)
        h1, dh1 = _silu_and_deriv(u1)
        u2 = F.linear(h1, f2w, f2b)
        zs, inv_m, act_m, sgn_m = _avg_l1_forward(u2)

        x_sa = torch.cat((zs, act), dim=-1)
        u3 = F.linear(x_sa, g1w, g1b)
        h3, dh3 = _silu_and_deriv(u3)
        zsa = F.linear(h3, g2w, g2b)

        diff = zsa - zs_next_sg
        mse = diff.square().mean()
        dzsa = diff * inv_b

        dg2w = (dzsa.transpose(0, 1) @ h3).reshape(-1)
        dg2b = dzsa.sum(dim=0)
        du3 = (dzsa @ g2w) * dh3
        dg1w = (du3.transpose(0, 1) @ x_sa).reshape(-1)
        dg1b = du3.sum(dim=0)
        dzs = (du3 @ g1w)[:, : self.z_dim]
        du2 = _avg_l1_backward(dzs, zs, inv_m, act_m, sgn_m)
        df2w = (du2.transpose(0, 1) @ h1).reshape(-1)
        df2b = du2.sum(dim=0)
        du1 = (du2 @ f2w) * dh1
        df1w = (du1.transpose(0, 1) @ obs).reshape(-1)
        df1b = du1.sum(dim=0)
        grad = torch.cat((df1w, df1b, df2w, df2b, dg1w, dg1b, dg2w, dg2b), dim=0)
        return mse, grad


class BatchedActorEnsemble(nn.Module):
    """K batched deterministic tanh posterior actors {pi_k(x)}_{k=1}^K in ONE fused bmm."""

    def __init__(self, in_dim: int, hidden_dim: int, act_dim: int, num_particles: int, out_gain: float = 0.5):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.act_dim = act_dim
        self.K = num_particles
        self.head_shapes = (
            (in_dim, hidden_dim),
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

        w1 = torch.zeros(self.K, in_dim, hidden_dim)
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
            fp[:, a0:b0].view(K, self.in_dim, self.hidden_dim),
            fp[:, a1:b1].view(K, 1, self.hidden_dim),
            fp[:, a2:b2].view(K, self.hidden_dim, self.hidden_dim),
            fp[:, a3:b3].view(K, 1, self.hidden_dim),
            fp[:, a4:b4].view(K, self.hidden_dim, self.act_dim),
            fp[:, a5:b5].view(K, 1, self.act_dim),
        )

    def polyak_update_from(self, src: "BatchedActorEnsemble", tau: float):
        self.flat_p.mul_(1.0 - tau).add_(src.flat_p, alpha=tau)

    def forward_only(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, in_dim) -> raw_act: (K, B, act_dim)."""
        w1, b1, w2, b2, w3, b3 = self.views()
        x_k = x.unsqueeze(0).expand(self.K, -1, -1)
        n1, _ = _ln_forward(torch.bmm(x_k, w1) + b1)
        n2, _ = _ln_forward(torch.bmm(F.silu(n1), w2) + b2)
        return torch.bmm(F.silu(n2), w3) + b3

    def forward_cache(self, x: torch.Tensor):
        w1, b1, w2, b2, w3, b3 = self.views()
        x_k = x.unsqueeze(0).expand(self.K, -1, -1)
        n1, rstd1 = _ln_forward(torch.bmm(x_k, w1) + b1)
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(torch.bmm(h1, w2) + b2)
        h2, dact2 = _silu_and_deriv(n2)
        raw = torch.bmm(h2, w3) + b3
        return raw, (x_k, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2)

    def batch_flat_grad(self, draw_kba: torch.Tensor, cache) -> torch.Tensor:
        """Exact batch parameter grad (K, P_a) for draw_kba (K, B, act_dim)."""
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


class BatchedScalarVEnsemble(nn.Module):
    """K-head State-Value Ensemble {V~_k(x)}_{k=1}^K with PopArt-RMS rescaling + trace/batch grads."""

    def __init__(self, in_dim: int, hidden_dim: int, num_particles: int):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.K = num_particles
        self.head_shapes = (
            (in_dim, hidden_dim),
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

        w1 = torch.zeros(self.K, in_dim, hidden_dim)
        b1 = torch.zeros(self.K, 1, hidden_dim)
        w2 = torch.zeros(self.K, hidden_dim, hidden_dim)
        b2 = torch.zeros(self.K, 1, hidden_dim)
        w3 = torch.zeros(self.K, hidden_dim, 1)
        b3 = torch.zeros(self.K, 1, 1)
        for k in range(self.K):
            nn.init.orthogonal_(w1[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w2[k], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w3[k], gain=0.5)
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
            fp[:, a0:b0].view(K, self.in_dim, self.hidden_dim),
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

    def polyak_update_from(self, src: "BatchedScalarVEnsemble", tau: float):
        self.flat_p.mul_(1.0 - tau).add_(src.flat_p, alpha=tau)

    def forward_only(self, x: torch.Tensor) -> torch.Tensor:
        w1, b1, w2, b2, w3, b3 = self.views()
        x_k = x.unsqueeze(0).expand(self.K, -1, -1)
        n1, _ = _ln_forward(torch.bmm(x_k, w1) + b1)
        n2, _ = _ln_forward(torch.bmm(F.silu(n1), w2) + b2)
        h2 = F.silu(n2)
        return (h2 * w3.transpose(1, 2)).sum(dim=-1) + b3.squeeze(-1)

    def forward_cache(self, x: torch.Tensor):
        w1, b1, w2, b2, w3, b3 = self.views()
        x_k = x.unsqueeze(0).expand(self.K, -1, -1)
        n1, rstd1 = _ln_forward(torch.bmm(x_k, w1) + b1)
        h1, dact1 = _silu_and_deriv(n1)
        n2, rstd2 = _ln_forward(torch.bmm(h1, w2) + b2)
        h2, dact2 = _silu_and_deriv(n2)
        y = (h2 * w3.transpose(1, 2)).sum(dim=-1) + b3.squeeze(-1)
        return y, (x_k, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2)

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

    def batch_flat_grad(self, dy_kb: torch.Tensor, cache) -> torch.Tensor:
        _, _, w2, _, w3, _ = self.views()
        K = self.K
        x_k, n1, rstd1, h1, dact1, n2, rstd2, h2, dact2 = cache
        dy = dy_kb.unsqueeze(-1)
        dw3 = (h2 * dy).sum(dim=1)
        db3 = dy_kb.sum(dim=1, keepdim=True)
        du2 = _ln_backward((dy * w3.transpose(1, 2)) * dact2, n2, rstd2)
        dw2 = torch.bmm(h1.transpose(1, 2), du2).reshape(K, -1)
        db2 = du2.sum(dim=1)
        dh1 = torch.bmm(du2, w2.transpose(1, 2))
        du1 = _ln_backward(dh1 * dact1, n1, rstd1)
        dw1 = torch.bmm(x_k.transpose(1, 2), du1).reshape(K, -1)
        db1 = du1.sum(dim=1)
        return torch.cat((dw1, db1, dw2, db2, dw3, db3), dim=1)


class TwinSharedPriorAdvantageEnsemble(nn.Module):
    """2K Twin Skip-Action Advantage Heads {A~_{k,m}(s, a)} sharing K bounded action-balanced priors!

    Head index layout for trainable heads: M = 2*K where twin m=0 is [0..K-1], twin m=1 is [K..2K-1].
    Both twins (k, 0) and (k, 1) share the EXACT SAME frozen prior p_k(s, a):
      A~_{k,m}(s, a) = f_{k,m}(s_feat, a, zsa) + prior_scale * tanh(p_k(obs, act_bal))
    where act_bal = act * sqrt(obs_dim / act_dim) gives strong action contrast in the prior!
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        extra_s_dim: int,   # 0 or sale_dim (fixed_zs)
        extra_sa_dim: int,  # 0 or sale_dim (fixed_zsa)
        hidden_dim: int,
        num_particles: int,
        prior_scale: float,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.extra_s_dim = extra_s_dim
        self.extra_sa_dim = extra_sa_dim
        self.s_in = obs_dim + extra_s_dim
        self.in1 = self.s_in + act_dim + extra_sa_dim
        self.in2 = hidden_dim + act_dim
        self.hidden_dim = hidden_dim
        self.K = num_particles
        self.M = 2 * num_particles  # twins!
        self.prior_scale = float(prior_scale)
        self.act_prior_gain = math.sqrt(float(obs_dim) / float(act_dim))
        self.p_in1 = obs_dim + act_dim
        self.p_in2 = hidden_dim + act_dim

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

        # Trainable twin heads (M = 2K)
        w1 = torch.zeros(self.M, self.in1, hidden_dim)
        b1 = torch.zeros(self.M, 1, hidden_dim)
        w2 = torch.zeros(self.M, self.in2, hidden_dim)
        b2 = torch.zeros(self.M, 1, hidden_dim)
        w3 = torch.zeros(self.M, hidden_dim, 1)
        b3 = torch.zeros(self.M, 1, 1)
        for m in range(self.M):
            nn.init.orthogonal_(w1[m], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w2[m], gain=math.sqrt(2.0))
            nn.init.orthogonal_(w3[m], gain=0.25)
        flat_init = torch.cat((
            w1.reshape(self.M, -1),
            b1.reshape(self.M, -1),
            w2.reshape(self.M, -1),
            b2.reshape(self.M, -1),
            w3.reshape(self.M, -1),
            b3.reshape(self.M, -1),
        ), dim=1)
        self.flat_p = nn.Parameter(flat_init)

        # Frozen shared priors (K heads, shared identically by twins m=0 and m=1!)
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
        (a0, b0), (a1, b1), (a2, b2), (a3, b3), (a4, b4), (a5, b5) = self.head_offsets
        return (
            fp[:, a0:b0].view(M, self.in1, self.hidden_dim),
            fp[:, a1:b1].view(M, 1, self.hidden_dim),
            fp[:, a2:b2].view(M, self.in2, self.hidden_dim),
            fp[:, a3:b3].view(M, 1, self.hidden_dim),
            fp[:, a4:b4].view(M, self.hidden_dim, 1),
            fp[:, a5:b5].view(M, 1, 1),
        )

    def rescale_output_popart(self, ratio: torch.Tensor):
        a4, _ = self.head_offsets[4]
        _, b5 = self.head_offsets[5]
        self.flat_p[:, a4:b5].mul_(ratio)

    def polyak_update_from(self, src: "TwinSharedPriorAdvantageEnsemble", tau: float):
        self.flat_p.mul_(1.0 - tau).add_(src.flat_p, alpha=tau)

    def _prior_only(self, obs_k: torch.Tensor, act_k: torch.Tensor) -> torch.Tensor:
        """obs_k: (K, N, obs_dim), act_k: (K, N, act_dim) -> bounded prior (K, N)."""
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

    def forward_shared_rows(
        self,
        s_feat: torch.Tensor,  # (N, s_in)
        obs: torch.Tensor,     # (N, obs_dim)
        act: torch.Tensor,     # (N, act_dim)
        zsa: torch.Tensor | None = None,  # (N, extra_sa_dim)
        need_cache: bool = False,
    ):
        """Evaluate ALL 2K twin heads on the SAME N shared (s, a) rows (e.g. N=144 for mixture centering!)."""
        w1, b1, w2, b2, w3, b3 = self.views()
        x1_base = torch.cat((s_feat, act, zsa), dim=-1) if zsa is not None else torch.cat((s_feat, act), dim=-1)
        x1_m = x1_base.unsqueeze(0).expand(self.M, -1, -1)
        a_m = act.unsqueeze(0).expand(self.M, -1, -1)
        if need_cache:
            n1, rstd1 = _ln_forward(torch.bmm(x1_m, w1) + b1)
            h1, dact1 = _silu_and_deriv(n1)
            h1a = torch.cat((h1, a_m), dim=-1)
            n2, rstd2 = _ln_forward(torch.bmm(h1a, w2) + b2)
            h2, dact2 = _silu_and_deriv(n2)
            f_mn = (h2 * w3.transpose(1, 2)).sum(dim=-1) + b3.squeeze(-1)
            cache = (x1_m, n1, rstd1, h1a, dact1, n2, rstd2, h2, dact2)
        else:
            n1, _ = _ln_forward(torch.bmm(x1_m, w1) + b1)
            h1a = torch.cat((F.silu(n1), a_m), dim=-1)
            n2, _ = _ln_forward(torch.bmm(h1a, w2) + b2)
            f_mn = (F.silu(n2) * w3.transpose(1, 2)).sum(dim=-1) + b3.squeeze(-1)
            cache = None
        p_kn = self._prior_only(obs.unsqueeze(0).expand(self.K, -1, -1), act.unsqueeze(0).expand(self.K, -1, -1))
        out_mn = f_mn + torch.cat((p_kn, p_kn), dim=0)
        return out_mn, cache

    def batch_flat_grad(self, dy_mn: torch.Tensor, cache) -> torch.Tensor:
        """Exact batch parameter grad (2K, P_a) for shared-rows forward."""
        _, _, w2, _, w3, _ = self.views()
        M = self.M
        H = self.hidden_dim
        x1_m, n1, rstd1, h1a, dact1, n2, rstd2, h2, dact2 = cache
        dy = dy_mn.unsqueeze(-1)
        dw3 = (h2 * dy).sum(dim=1)
        db3 = dy_mn.sum(dim=1, keepdim=True)
        du2 = _ln_backward((dy * w3.transpose(1, 2)) * dact2, n2, rstd2)
        dw2 = torch.bmm(h1a.transpose(1, 2), du2).reshape(M, -1)
        db2 = du2.sum(dim=1)
        dh1a = torch.bmm(du2, w2.transpose(1, 2))
        du1 = _ln_backward(dh1a[:, :, :H] * dact1, n1, rstd1)
        dw1 = torch.bmm(x1_m.transpose(1, 2), du1).reshape(M, -1)
        db1 = du1.sum(dim=1)
        return torch.cat((dw1, db1, dw2, db2, dw3, db3), dim=1)

    def forward_per_particle_action_grad(
        self,
        s_feat: torch.Tensor,          # (B, s_in)
        obs: torch.Tensor,             # (B, obs_dim)
        act_kba: torch.Tensor,         # (K, B, act_dim) — particle k's OWN action pi_k(s)!
        zsa_kbz: torch.Tensor | None = None,  # (K, B, extra_sa_dim)
    ):
        """Evaluate A_mean_k = 0.5*(A_{k,0} + A_{k,1}) at particle k's OWN action + exact (dA/da, dA/dzsa)!"""
        w1, b1, w2, b2, w3, b3 = self.views()
        K = self.K
        H = self.hidden_dim
        s_k = s_feat.unsqueeze(0).expand(K, -1, -1)
        obs_k = obs.unsqueeze(0).expand(K, -1, -1)
        x1_k = torch.cat((s_k, act_kba, zsa_kbz), dim=-1) if zsa_kbz is not None else torch.cat((s_k, act_kba), dim=-1)
        x1_m = torch.cat((x1_k, x1_k), dim=0)     # (2K, B, in1)
        a_m = torch.cat((act_kba, act_kba), dim=0)  # (2K, B, act_dim)

        n1, rstd1 = _ln_forward(torch.bmm(x1_m, w1) + b1)
        h1, dact1 = _silu_and_deriv(n1)
        h1a = torch.cat((h1, a_m), dim=-1)
        n2, rstd2 = _ln_forward(torch.bmm(h1a, w2) + b2)
        h2, dact2 = _silu_and_deriv(n2)
        f_mb = (h2 * w3.transpose(1, 2)).sum(dim=-1) + b3.squeeze(-1)

        p_kb, p_cache = self._prior_cache(obs_k, act_kba)
        a_mean_kb = 0.5 * (f_mb[:K] + f_mb[K:]) + p_kb

        # Exact d(0.5*(f_{k,0} + f_{k,1})) / d(a_k, zsa_k)
        du2 = _ln_backward((0.5 * w3.transpose(1, 2)) * dact2, n2, rstd2)
        dh1a = torch.bmm(du2, w2.transpose(1, 2))
        da_skip_m = dh1a[:, :, H:]
        du1 = _ln_backward(dh1a[:, :, :H] * dact1, n1, rstd1)
        dx1_m = torch.bmm(du1, w1.transpose(1, 2))
        da_f_m = da_skip_m + dx1_m[:, :, self.s_in : self.s_in + self.act_dim]
        da_f_k = da_f_m[:K] + da_f_m[K:]  # sum across both twins (already weighted by 0.5!)

        if zsa_kbz is not None:
            dzsa_m = dx1_m[:, :, self.s_in + self.act_dim :]
            dzsa_k = dzsa_m[:K] + dzsa_m[K:]
        else:
            dzsa_k = None

        # Exact d(prior_scale * tanh(p_k)) / d(a_k)
        pn1, prstd1, pdact1, pn2, prstd2, pdact2, pth = p_cache
        dpu = (self.prior_scale * (1.0 - pth.square())).unsqueeze(-1)
        pdu2 = _ln_backward((dpu * self.pw3.transpose(1, 2)) * pdact2, pn2, prstd2)
        pdh1a = torch.bmm(pdu2, self.pw2.transpose(1, 2))
        pda_skip = pdh1a[:, :, H:]
        pdu1 = _ln_backward(pdh1a[:, :, :H] * pdact1, pn1, prstd1)
        pdx1 = torch.bmm(pdu1, self.pw1.transpose(1, 2))
        da_p_k = (pda_skip + pdx1[:, :, self.obs_dim :]) * self.act_prior_gain

        return a_mean_kb, da_f_k + da_p_k, dzsa_k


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
        if trace_cut_kb is not None:
            self.trace.mul_(self.gamma_lambda * trace_cut_kb.unsqueeze(2)).add_(g_kbp)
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
        self.trace.mul_((~done_mask).to(dtype=flat_p.dtype).view(1, self.num_envs, 1))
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


class SBOPOv7Agent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, args: Args):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.args = args
        self.K = args.num_particles

        if args.use_sale:
            self.sale = StreamingSALE(obs_dim, act_dim, args.sale_dim)
            self.sale_fixed = StreamingSALE(obs_dim, act_dim, args.sale_dim)
            self.sale_fixed.flat_p.data.copy_(self.sale.flat_p.data)
            self.sale_fixed_targ = StreamingSALE(obs_dim, act_dim, args.sale_dim)
            self.sale_fixed_targ.flat_p.data.copy_(self.sale.flat_p.data)
            self.sale_opt = FlatAdamW(self.sale.total_params, args.sale_lr, max_grad_norm=5.0)
            extra_s = args.sale_dim
            extra_sa = args.sale_dim
        else:
            self.sale = None
            self.sale_fixed = None
            self.sale_fixed_targ = None
            self.sale_opt = None
            extra_s = 0
            extra_sa = 0

        s_in = obs_dim + extra_s
        self.actor = BatchedActorEnsemble(s_in, args.hidden_dim, act_dim, self.K, out_gain=args.actor_init_gain)
        self.actor_targ = BatchedActorEnsemble(s_in, args.hidden_dim, act_dim, self.K, out_gain=args.actor_init_gain)
        self.actor_targ.flat_p.data.copy_(self.actor.flat_p.data)
        self.actor_opt = FlatAdamW(
            (self.K, self.actor.params_per_head), args.actor_lr, max_grad_norm=args.actor_grad_clip
        )

        self.v_ens = BatchedScalarVEnsemble(s_in, args.hidden_dim, self.K)
        self.v_targ = BatchedScalarVEnsemble(s_in, args.hidden_dim, self.K)
        self.v_targ.flat_p.data.copy_(self.v_ens.flat_p.data)

        if args.v_opt_mode == "intentional":
            self.v_trace_opt = BatchedIntentionalTraceOptimizer(
                self.K, self.v_ens.params_per_head, args.num_envs, args.gamma * args.trace_lambda_v, args.rms_beta
            )
            self.v_adam_opt = None
        else:
            self.v_trace_opt = None
            self.v_adam_opt = FlatAdamW(
                (self.K, self.v_ens.params_per_head), args.critic_lr, weight_decay=args.critic_wd, max_grad_norm=5.0
            )

        self.a_ens = TwinSharedPriorAdvantageEnsemble(
            obs_dim, act_dim, extra_s, extra_sa, args.hidden_dim, self.K, args.prior_scale
        )
        self.a_targ = TwinSharedPriorAdvantageEnsemble(
            obs_dim, act_dim, extra_s, extra_sa, args.hidden_dim, self.K, args.prior_scale
        )
        self.a_targ.load_state_dict(self.a_ens.state_dict())
        self.a_opt = FlatAdamW(
            (self.a_ens.M, self.a_ens.params_per_head), args.critic_lr, weight_decay=args.critic_wd, max_grad_norm=5.0
        )

        self.register_buffer("env_hyp_idx", torch.arange(args.num_envs, dtype=torch.long) % self.K)
        self.register_buffer("step_count", torch.zeros((), dtype=torch.float32))
        self.register_buffer("q_target_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("q_rms", torch.ones((), dtype=torch.float32))
        self.register_buffer("a_res_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("sig_a", torch.ones((), dtype=torch.float32))
        self.register_buffer("actor_g_msq", torch.zeros((), dtype=torch.float32))
        self.register_buffer("r_min_track", torch.zeros((), dtype=torch.float32))
        self.register_buffer("r_max_track", torch.zeros((), dtype=torch.float32))


METRIC_NAMES = (
    "critic/V_bar_raw",
    "critic/q_rms",
    "critic/sig_A",
    "critic/td_v_norm_rms",
    "critic/td_a_norm_rms",
    "critic/v_step_stat",
    "critic/A_grad_disagree",
    "belief/pi_spread_rms",
    "belief/V_spread_norm",
    "actor/grad_norm",
    "actor/act_abs_mean",
    "actor/pre_tanh_rms",
    "actor/g_a_rms",
    "sale/dyn_mse",
    "sale/zs_batch_std",
)


def build_two_phase_fns(agent: SBOPOv7Agent, args: Args, device: torch.device):
    """Phase 1 (tiny CPU-blocking critical path ~60 us): H2D unpack -> a_{i,t} = pi_{k_i}(s_{i,t}) D2H!
    Phase 2 (100% overlapped with CPU envs.step()): SALE -> Dual-Scale PopArt V_k & centered twin A_{k,m} -> K actors!
    Zero GPU RNG inside captured HIP Graphs.
    """
    B = args.num_envs
    K = agent.K
    obs_dim = agent.obs_dim
    act_dim = agent.act_dim
    inv_b = 1.0 / float(B)
    inv_k = 1.0 / float(K)
    env_arange = torch.arange(B, device=device)
    k_idx = torch.arange(K, device=device)

    cache_bufs = {
        "obs_prev": torch.zeros((B, obs_dim), device=device),
        "boot_obs": torch.zeros((B, obs_dim), device=device),
        "act_prev": torch.zeros((B, act_dim), device=device),
        "eps_sm": torch.zeros((K, B, act_dim), device=device),
        "reward": torch.zeros((B,), device=device),
        "done": torch.zeros((B,), dtype=torch.bool, device=device),
        "not_term": torch.zeros((B,), device=device),
        "sched": torch.zeros((2,), device=device),  # [eta_v, do_actor]
    }

    def _s_feat(obs: torch.Tensor) -> torch.Tensor:
        if agent.sale_fixed is not None:
            return torch.cat((obs, agent.sale_fixed.encode_s_only(obs)), dim=-1)
        return obs

    @torch.no_grad()
    def phase1_fn(
        cur_obs: torch.Tensor,
        dev_pack: torch.Tensor,   # [boot_obs | next_obs | act_prev | eps_sm(K*act_dim) | reward | term | trunc | new_hyp]
        dev_sched: torch.Tensor,  # [eta_v, do_actor]
        dev_act_out: torch.Tensor,  # (B, act_dim) — exact deterministic pi_{k_i}(next_obs)!
    ):
        o1 = obs_dim
        o2 = 2 * obs_dim
        o3 = o2 + act_dim
        o4 = o3 + K * act_dim
        boot_obs = dev_pack[:, :o1]
        next_obs = dev_pack[:, o1:o2]
        act_prev = dev_pack[:, o2:o3]
        eps_sm = dev_pack[:, o3:o4].view(B, K, act_dim).transpose(0, 1)  # (K, B, act_dim)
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

        # Ultra-fast critical path: ONLY 1 batched forward of K posterior actors!
        s_next_feat = _s_feat(next_obs)
        pi_next_kba = torch.tanh(agent.actor.forward_only(s_next_feat))
        dev_act_out.copy_(pi_next_kba[agent.env_hyp_idx, env_arange])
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
        eta_v_t = cache_bufs["sched"][0]
        do_actor_t = cache_bufs["sched"][1]

        agent.step_count.add_(1.0)
        b_pop = args.popart_ema_beta
        bc_pop = 1.0 - b_pop ** agent.step_count

        # 0. Optional 1-step streaming SALE encoder update + decoupled fixed & fixed_targ encoders
        sale_mse = torch.zeros((), device=device, dtype=torch.float32)
        zs_batch_std = torch.zeros((), device=device, dtype=torch.float32)
        if agent.sale is not None:
            zs_boot_sg = agent.sale.encode_s_only(boot_obs)
            sale_mse, sale_grad = agent.sale.forward_train_grad(obs_prev, act_prev, zs_boot_sg)
            agent.sale_opt.step(agent.sale.flat_p, sale_grad)
            agent.sale_fixed.polyak_update_from(agent.sale, args.target_tau)
            agent.sale_fixed_targ.polyak_update_from(agent.sale_fixed, args.target_tau)
            zs_prev = agent.sale_fixed.encode_s_only(obs_prev)
            zs_boot_targ = agent.sale_fixed_targ.encode_s_only(boot_obs)
            zs_batch_std = zs_prev.std(dim=0).mean()
            s_prev_feat = torch.cat((obs_prev, zs_prev), dim=-1)
            s_boot_feat = torch.cat((boot_obs, zs_boot_targ), dim=-1)
        else:
            zs_prev = None
            zs_boot_targ = None
            s_prev_feat = obs_prev
            s_boot_feat = boot_obs

        # 1. Target Bellman values y_{k,t} for all K particles via Twin-Shared-Prior min_m Q_{k,m}^targ!
        pi_boot_kba = torch.tanh(agent.actor_targ.forward_only(s_boot_feat))  # (K, B, act_dim)
        if args.belief_target_smooth > 0.0:
            pi_boot_std = torch.sqrt(pi_boot_kba.var(dim=0, unbiased=True, keepdim=True) + 1e-8)
            sm_noise = (eps_sm * (args.belief_target_smooth * pi_boot_std)).clamp(
                -args.target_noise_clip, args.target_noise_clip
            )
            act_boot_kba = (pi_boot_kba + sm_noise).clamp(-1.0, 1.0)
        else:
            act_boot_kba = pi_boot_kba

        # Evaluate ALL 2K target advantage heads on ALL K*B target actions in ONE fused (2K, K*B, H) bmm!
        s_boot_rep = s_boot_feat.unsqueeze(0).expand(K, -1, -1).reshape(K * B, -1)
        obs_boot_rep = boot_obs.unsqueeze(0).expand(K, -1, -1).reshape(K * B, -1)
        act_boot_flat = act_boot_kba.reshape(K * B, act_dim)
        if agent.sale_fixed_targ is not None:
            zs_boot_rep = zs_boot_targ.unsqueeze(0).expand(K, -1, -1).reshape(K * B, -1)
            zsa_boot_flat = agent.sale_fixed_targ.encode_sa_only(zs_boot_rep, act_boot_flat)
        else:
            zsa_boot_flat = None
        a_targ_all, _ = agent.a_targ.forward_shared_rows(s_boot_rep, obs_boot_rep, act_boot_flat, zsa_boot_flat, need_cache=False)
        a_targ_2k_k_b = a_targ_all.view(2, K, K, B)
        # Centered target advantage for particle k's OWN target action (diagonal j=k minus mean_j)!
        a_targ_own = a_targ_2k_k_b[:, k_idx, k_idx, :]  # (2, K, B)
        a_targ_mean = a_targ_2k_k_b.mean(dim=2)          # (2, K, B)
        a_targ_cent_min = torch.minimum(a_targ_own[0] - a_targ_mean[0], a_targ_own[1] - a_targ_mean[1])  # (K, B)

        v_boot_kb = agent.v_targ.forward_only(s_boot_feat)  # (K, B)
        q_boot_raw_kb = agent.q_rms * v_boot_kb + agent.sig_a * a_targ_cent_min

        # Exogenous empirical-reward target clamp (ZERO critic feedback loop! Preserves full prior optimism!)
        r_min_b = reward.min()
        r_max_b = reward.max()
        is_first = agent.step_count <= 1.5
        agent.r_min_track.copy_(torch.where(is_first, r_min_b, torch.minimum(agent.r_min_track, r_min_b)))
        agent.r_max_track.copy_(torch.where(is_first, r_max_b, torch.maximum(agent.r_max_track, r_max_b)))
        inv_one_minus_g = 1.0 / (1.0 - args.gamma)
        prior_slack = 2.0 * agent.sig_a * inv_one_minus_g
        q_lo = agent.r_min_track * inv_one_minus_g - prior_slack
        q_hi = agent.r_max_track * inv_one_minus_g + prior_slack
        q_boot_clamped = q_boot_raw_kb.clamp(q_lo, q_hi)
        y_raw_kb = reward.unsqueeze(0) + args.gamma * not_term.unsqueeze(0) * q_boot_clamped  # (K, B)

        # 2. Dual-Scale PopArt-RMS update for q_rms (V_k scale) — skip step-1 shock & clamp ratio!
        q_rms_old = agent.q_rms.clone()
        agent.q_target_msq.mul_(b_pop).add_(y_raw_kb.square().mean(), alpha=1.0 - b_pop)
        q_rms_new = torch.sqrt((agent.q_target_msq / bc_pop).clamp_min(1.0))
        q_ratio = torch.where(is_first, torch.ones_like(q_rms_new), (q_rms_old / q_rms_new).clamp(0.98, 1.02))
        agent.q_rms.copy_(q_rms_new)
        agent.v_ens.rescale_output_popart(q_ratio)
        agent.v_targ.rescale_output_popart(q_ratio)

        # 3. Forward BOTH V_k and centered twin A_{k,m} for exact JOINT dueling decomposition!
        v_cur_kb, v_cache = agent.v_ens.forward_cache(s_prev_feat)
        raw_prev_kba, act_cache = agent.actor.forward_cache(s_prev_feat)
        pi_prev_kba = torch.tanh(raw_prev_kba)  # (K, B, act_dim)

        # Pack [act_prev (B) | pi_prev_kba (K*B)] -> N = (K+1)*B = 144 rows in ONE fused (2K, 144, H) bmm!
        s_mix = torch.cat((s_prev_feat, s_prev_feat.unsqueeze(0).expand(K, -1, -1).reshape(K * B, -1)), dim=0)
        obs_mix = torch.cat((obs_prev, obs_prev.unsqueeze(0).expand(K, -1, -1).reshape(K * B, -1)), dim=0)
        act_mix = torch.cat((act_prev, pi_prev_kba.reshape(K * B, act_dim)), dim=0)
        if agent.sale_fixed is not None:
            zs_mix = torch.cat((zs_prev, zs_prev.unsqueeze(0).expand(K, -1, -1).reshape(K * B, -1)), dim=0)
            zsa_mix = agent.sale_fixed.encode_sa_only(zs_mix, act_mix)
        else:
            zsa_mix = None

        # PopArt-RMS update for sig_a BEFORE forward_shared_rows so a_ens & a_cent use exact sig_a_new!
        a_res_raw_kb = y_raw_kb - q_rms_new * v_cur_kb
        sig_a_old = agent.sig_a.clone()
        agent.a_res_msq.mul_(b_pop).add_(a_res_raw_kb.square().mean(), alpha=1.0 - b_pop)
        sig_a_new = torch.sqrt((agent.a_res_msq / bc_pop).clamp_min(0.25))
        a_ratio = torch.where(is_first, torch.ones_like(sig_a_new), (sig_a_old / sig_a_new).clamp(0.98, 1.02))
        agent.sig_a.copy_(sig_a_new)
        agent.a_ens.rescale_output_popart(a_ratio)
        agent.a_targ.rescale_output_popart(a_ratio)

        a_all_mn, a_cache = agent.a_ens.forward_shared_rows(s_mix, obs_mix, act_mix, zsa_mix, need_cache=True)
        a_exec_mb = a_all_mn[:, :B]                               # (2K, B)
        a_mean_mb = a_all_mn[:, B:].view(2 * K, K, B).mean(dim=1) # (2K, B)
        a_cent_mb = a_exec_mb - a_mean_mb                         # (2K, B)
        a_cent_mean_kb = 0.5 * (a_cent_mb[:K] + a_cent_mb[K:])    # (K, B)

        # Joint dueling residual for V_k: V_k fits (y_raw - sig_a * sg(a_cent_mean)) / q_rms!
        # Eliminates A* variance absorption by V_k -> tighter V_k -> much cleaner A_{k,m} SNR!
        delta_v_kb = (y_raw_kb - sig_a_new * a_cent_mean_kb) / q_rms_new - v_cur_kb
        td_v_norm_rms = torch.sqrt(delta_v_kb.square().mean() + 1e-12)
        v_spread_norm = torch.sqrt(v_cur_kb.var(dim=0, unbiased=True).mean() + 1e-12)

        if agent.v_trace_opt is not None:
            act_diff_sq_kb = (act_prev.unsqueeze(0) - pi_prev_kba).square().mean(dim=-1)
            trace_cut_kb = torch.exp(-0.5 * act_diff_sq_kb / (args.trace_cut_sigma ** 2))
            v_grads = agent.v_ens.per_sample_unit_flat_grad(v_cache)
            delta_v_huber = (delta_v_kb * trace_cut_kb).clamp(-args.huber_delta * 5.0, args.huber_delta * 5.0)
            v_stat = agent.v_trace_opt.step(
                agent.v_ens.flat_p, v_grads, delta_v_huber, done, eta_v_t,
                wd=args.critic_wd * 0.01, trace_cut_kb=trace_cut_kb,
            )
        else:
            dy_v_kb = _huber_grad(-delta_v_kb, args.huber_delta) * inv_b
            v_stat = agent.v_adam_opt.step(agent.v_ens.flat_p, agent.v_ens.batch_flat_grad(dy_v_kb, v_cache))
        agent.v_targ.polyak_update_from(agent.v_ens, args.target_tau)

        # 4. Update Twin-Shared-Prior Centered Advantage Ensemble A_{k,m}(s, a) at scale sig_A!
        a_targ_norm_kb = a_res_raw_kb / sig_a_new                 # (K, B)
        a_targ_norm_mb = torch.cat((a_targ_norm_kb, a_targ_norm_kb), dim=0)
        err_a_mb = a_cent_mb - a_targ_norm_mb                     # pred - target
        td_a_norm_rms = torch.sqrt(err_a_mb.square().mean() + 1e-12)
        dy_cent_mb = _huber_grad(err_a_mb, args.huber_delta) * inv_b  # (2K, B)

        # Exact gradient through BOTH a_exec (+dy) AND -a_mean (-dy/K across all K mixture actions!)
        dy_mix_mn = torch.cat(
            (dy_cent_mb, (-inv_k * dy_cent_mb).unsqueeze(1).expand(-1, K, -1).reshape(2 * K, K * B)), dim=1
        )
        agent.a_opt.step(agent.a_ens.flat_p, agent.a_ens.batch_flat_grad(dy_mix_mn, a_cache))
        agent.a_targ.polyak_update_from(agent.a_ens, args.target_tau)

        # 5. Update K Posterior Actors pi_k(s) on FRESH A_{k,m} (with per-state gradient conditioning + dead-zone reg!)
        if agent.sale_fixed is not None:
            zs_k = zs_prev.unsqueeze(0).expand(K, -1, -1)
            zsa_kba, sa_cache = agent.sale_fixed.encode_sa_cache(zs_k, pi_prev_kba)
        else:
            zsa_kba, sa_cache = None, None

        _, da_kba, dzsa_kba = agent.a_ens.forward_per_particle_action_grad(s_prev_feat, obs_prev, pi_prev_kba, zsa_kba)
        if dzsa_kba is not None:
            da_kba = da_kba + agent.sale_fixed.zsa_action_grad(dzsa_kba, sa_cache)

        # Per-state gradient conditioning (kills top-1% spike hijacking from reppo_rootcause!)
        g_norm_kb = torch.sqrt(da_kba.square().sum(dim=-1, keepdim=True) + 1e-8)
        agent.actor_g_msq.mul_(0.999).add_(g_norm_kb.square().mean(), alpha=0.001)
        bc_g = 1.0 - 0.999 ** agent.step_count
        g_rms = torch.sqrt((agent.actor_g_msq / bc_g).clamp_min(1e-6))
        g_scaled = da_kba / g_rms
        g_scaled_norm = g_norm_kb / g_rms
        cap_scale = (args.actor_cond_clip / g_scaled_norm.clamp_min(args.actor_cond_clip))
        da_cond = g_scaled * cap_scale

        # Dead-zoned pre-tanh regularizer (exact 0 drag inside |raw| <= 2.5 -> |a| <= 0.987!)
        pre_reg = args.pre_tanh_reg * F.relu(raw_prev_kba.abs() - args.pre_tanh_deadzone) * torch.sign(raw_prev_kba)
        draw_kba = (-da_cond * (1.0 - pi_prev_kba.square()) + pre_reg) * inv_b
        actor_grad = agent.actor.batch_flat_grad(draw_kba, act_cache)
        act_gnorm = agent.actor_opt.step(agent.actor.flat_p, actor_grad, gate=do_actor_t)

        polyak_a = args.target_tau * do_actor_t
        agent.actor_targ.flat_p.mul_(1.0 - polyak_a).add_(agent.actor.flat_p * polyak_a)

        # Diagnostics
        pi_spread_rms = torch.sqrt(pi_prev_kba.var(dim=0, unbiased=True).mean() + 1e-12)
        a_grad_disagree = torch.sqrt(g_scaled.var(dim=0, unbiased=True).mean() + 1e-12)

        metrics_accum.add_(
            torch.stack((
                (v_cur_kb * q_rms_new).mean(),
                q_rms_new,
                sig_a_new,
                td_v_norm_rms,
                td_a_norm_rms,
                v_stat,
                a_grad_disagree,
                pi_spread_rms,
                v_spread_norm,
                act_gnorm,
                pi_prev_kba.abs().mean(),
                torch.sqrt(raw_prev_kba.square().mean() + 1e-12),
                g_rms,
                sale_mse,
                zs_batch_std,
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

        agent = SBOPOv7Agent(obs_dim, act_dim, args).to(device)
        p1_fn, p2_fn = build_two_phase_fns(agent, args, device)
        if args.compile:
            p1_fn = graph_compile(p1_fn)
            p2_fn = graph_compile(p2_fn)

        sampler = np.random.default_rng(args.seed)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        K = args.num_particles

        # Pack: [boot_obs | next_obs | act_prev | eps_sm(K*act_dim) | reward | term | trunc | new_hyp]
        pack_width = 2 * obs_dim + (K + 1) * act_dim + 4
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

        eta_mult = float(args.num_envs) ** args.eta_scale_power
        base_eta_v = min(args.eta_v * eta_mult, 0.8)

        g_p1 = None
        g_p2 = None
        act_ready_event = torch.cuda.Event()
        if args.cuda_graph:
            init_state = {k: v.clone() for k, v in agent.state_dict().items()}
            init_rng = torch.cuda.get_rng_state(device)

            host_sched_np[:] = (base_eta_v, 1.0)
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
            s0 = (
                torch.cat((cur_obs_gpu, agent.sale_fixed.encode_s_only(cur_obs_gpu)), dim=-1)
                if agent.sale_fixed is not None
                else cur_obs_gpu
            )
            pi0 = torch.tanh(agent.actor.forward_only(s0))
            dev_act_out.copy_(pi0[agent.env_hyp_idx, torch.arange(args.num_envs, device=device)])
        host_act_out.copy_(dev_act_out)
        torch.cuda.synchronize()

        accum_count = 0
        interval_start, interval_step = time.perf_counter(), global_step

        s_boot = slice(0, obs_dim)
        s_next = slice(obs_dim, 2 * obs_dim)
        s_act = slice(2 * obs_dim, 2 * obs_dim + act_dim)
        s_eps = slice(2 * obs_dim + act_dim, 2 * obs_dim + (K + 1) * act_dim)
        i_rew = 2 * obs_dim + (K + 1) * act_dim
        i_term = i_rew + 1
        i_trunc = i_rew + 2
        i_hyp = i_rew + 3

        for step in range(1, num_steps_total + 1):
            with timer.span("rollout", use_cuda=False):
                # 100% pure deterministic belief-posterior execution a_{i,t} = pi_{k_i}(s_{i,t}): ZERO white noise!
                act_scaled = host_act_out_np
                env_action_np = action_mid + action_half * act_scaled
                host_pack_np[:, s_act] = act_scaled

            with timer.span("env", use_cuda=False):
                raw_obs, raw_reward, terms, truncs, infos = envs.step(env_action_np)

            with timer.span("normalize_transfer", use_cuda=False):
                next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                host_pack_np[:, s_boot] = transition_obs
                host_pack_np[:, s_next] = next_obs_np
                if args.belief_target_smooth > 0.0:
                    host_pack_np[:, s_eps] = sampler.standard_normal(size=(args.num_envs, K * act_dim), dtype=np.float32)
                host_pack_np[:, i_rew] = raw_reward * args.reward_scale
                host_pack_np[:, i_term] = terms
                host_pack_np[:, i_trunc] = truncs
                host_pack_np[:, i_hyp] = sampler.integers(0, K, size=args.num_envs)

                do_actor = 1.0 if (step > args.actor_warmup_steps and step % args.policy_delay == 0) else 0.0
                host_sched_np[0] = base_eta_v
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
                    raise FloatingPointError(f"nonfinite SBOPO v7 metrics at step {global_step}: {bad}")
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
                        f"pi_std={avg_metrics[7]:.3f} g_dis={avg_metrics[6]:.3f} "
                        f"act_abs={avg_metrics[10]:.2f} pre_rms={avg_metrics[11]:.2f} "
                        f"sale_mse={avg_metrics[13]:.4f}"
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
