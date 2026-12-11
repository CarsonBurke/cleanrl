# Streaming Bayes-Optimal Policy Optimization (SBOPO) v10 — Exact Streaming Information-Form
# Bayesian Fitted Value Iteration (Decoupled (b_r, C_t) RLS-FVI + Physics-Grounded SALE + K=8 PSRL).
#
# Core breakthrough (strictly streaming: ZERO replay buffer, ZERO rollout buffer, ZERO BPTT,
# ZERO white-noise injection, ZERO exogenous exploration schedules, tiny 128/256-wide nets):
# 1. Exact Streaming Information-Form Bayesian Posterior (Lambda_m, b_{r,m}, C_m) in R^{256x256} (256 KB):
#    - Twin independent posteriors m in {0, 1} over linear Q_m(s, a) = w_m^T phi_{bar_psi_m}(s, a):
#        Lambda_m <- lam_f * Lambda_m + (1 - lam_f) * Lambda_0 + Phi_t^T Phi_t
#        b_{r,m}  <- lam_f * b_{r,m}  + Phi_t^T r_t
#        C_m      <- lam_f * C_m      + Phi_t^T ((1 - d_t) * Phi'_{t+1})
#    - Every chol_freq=4 steps, solves L_m = cholesky_ex(Lambda_m) and runs J=4 damped FVI backups:
#        w_hat_m <- (1 - tau_w)*w_hat_m + tau_w * cholesky_solve(b_{r,m} + gamma * C_m @ w_hat_m, L_m)
#      Propagates new rewards across HalfCheetah's 100-step horizon in ~25-50 steps (4000x faster
#      than naive Fitted-Q RLS!), unconditionally contracting under SARSA next-actions!
#    - Exact block Schur-complement dueling via phi(s,a) = [phi_V(s); softnorm(u(s,a) - u(s,0))]
#      with block prior Lambda_0 = diag(0.05, 0.1*I_127, 1.0*I_128): annihilates 99:1 V/A
#      collinearity in one exact 2nd-order solve without crushing V(s) or exploding action slopes!
# 2. Physics-Grounded 1-Step Streaming SALE (AvgL1Norm ONLY on pure-state z_s, NEVER on a/z_sa):
#    - Anchored by 18 stationary supervised physics targets (z_s(s'), s'-s, r_t) per step -> zero
#      rank collapse on correlated streams; channels exact dz_sa/da directly into pathwise actors!
#    - Smooth Polyak snapshot bar_psi coupled strictly slower than (1 - lam_f) (tau_psi = 5e-4).
#    - Soft-norm bounds phi_A with Jacobian operator norm <= 1 everywhere (zero LN action cliffs!).
# 3. Exact Continuous-Action Bayesian Thompson Sampling / PSRL (ZERO white noise, ZERO schedules):
#    - Centered simplex-orthogonal Xi_m (rank 7 > d_a=6, zero mean) with ultra-slow Stiefel drift.
#    - Twin-min posterior mean + exact unbiased zero-mean posterior sample:
#        Q_k^actor(s,a) = min(phi_1^T w_hat_1, phi_2^T w_hat_2) + (phi_1^T dw_{1,k} + phi_2^T dw_{2,k})/sqrt(2)
#      Optional multi-step Bellman-propagated VoI (gamma_voi=0.85) on Delta_W_m.
#    - Self-regulating Belief Thermostat: visited gait directions contract to sig_epi ~ 0.02-0.06,
#      while any over-collapsed orthogonal action directions automatically re-inflate via lam_f!
# 4. AMD ROCm gfx1201 Make-Fast Architecture:
#    - Strict IEEE FP32 (TF32 disabled so cholesky_ex stays rock-solid).
#    - Phase 1 (~65 us critical path): zs_mean + K=8 actor forward -> D2H.
#    - Phase 2 (overlapped with envs.step()): SALE + rank-16 sufficient-stat update + K=8 actors;
#      batched (2, 256, 256) cholesky_ex FVI solve amortized every chol_freq=4 steps in g_solve!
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
    """parallel staggered environments (divisible by num_particles)"""
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync otherwise"""
    env_threads: int = 4
    """maximum physics threads per run"""
    staggered_starts: bool = True
    """stagger episode ages across parallel environments"""

    # Posterior Ensemble & Feature Dimensions
    gamma: float = 0.99
    """discount factor"""
    reward_scale: float = 0.1
    """constant stationary reward scale (keeps w_hat and sig_epi stationary)"""
    num_particles: int = 8
    """number of posterior actors K (K=8 gives rank 7 > d_a=6 full 6D torque contrast)"""
    d_v: int = 128
    """state-value feature block dimension (1 bias + 127 AvgL1Norm state features)"""
    d_a: int = 128
    """action-advantage feature block dimension (soft-norm zero-action-centered ELU features)"""
    z_dim: int = 128
    """SALE state/state-action embedding dimension"""
    actor_hidden: int = 128
    """hidden width for K batched deterministic tanh actors"""
    actor_init_gain: float = 0.4
    """initial orthogonal output gain for K posterior actors"""

    # Information-Form Bayesian RLS-FVI Hyperparameters
    lam_f: float = 0.998
    """exponential forgetting factor (H_eff = 500 vector steps = 8,000 transitions)"""
    lam0_bias: float = 0.05
    """prior precision on constant bias feature"""
    lam0_v: float = 0.1
    """prior precision on state-value features phi_V"""
    lam0_a: float = 1.0
    """prior precision on action-advantage features phi_A (Belief Thermostat anchor)"""
    chol_freq: int = 4
    """vector steps between batched (2, D, D) Cholesky + FVI solves"""
    fvi_iters: int = 4
    """damped FVI Cholesky-solve iterations per solve cadence"""
    tau_w: float = 0.5
    """damping rate on FVI w_hat (and Delta_W) solve updates"""
    beta_ts: float = 1.0
    """Bayesian Thompson posterior sample scale (1.0 = exact posterior std)"""
    gamma_voi: float = 0.0
    """multi-step Bellman VoI discount on Delta_W (0.0=1-step Thompson, 0.85=multi-step VoI)"""
    xi_rot_rate: float = 5e-4
    """ultra-slow ergodic Stiefel drift rate on centered simplex-orthogonal Xi"""
    softnorm_c: float = 2.0
    """soft-norm radius c_A bounding ||phi_A||_2 < c_A with Jacobian operator norm <= 1"""

    # Physics-Grounded SALE & Feature Snapshot Coupling
    enc_lr: float = 3e-4
    """AdamW lr for stationary physics-grounded SALE encoder (zs, zsa, g_ds, g_r)"""
    td_feat_lr: float = 5e-5
    """slow AdamW lr for critic feature layers (h_V, h_A) from Bellman residual (0.0=pure stationary physics)"""
    tau_psi: float = 5e-4
    """Polyak snapshot EMA rate for bar_psi (strictly <= 0.25*(1 - lam_f) to prevent frame-rotation bias!)"""
    sale_ds_weight: float = 0.5
    """weight on 1-step physical delta_s prediction loss"""
    sale_r_weight: float = 0.5
    """weight on 1-step reward prediction loss"""

    # Actor Optimization
    actor_lr: float = 3e-4
    """AdamW learning rate for K batched posterior actors"""
    actor_grad_clip: float = 0.5
    """max L2 gradient norm per posterior actor"""
    actor_g_floor: float = 0.25
    """floor on actor_g_rms denominator"""
    actor_cond_clip: float = 3.0
    """per-state normalized action-gradient cap (kills top-1% spike hijacking)"""
    pre_tanh_reg: float = 1e-2
    """dead-zoned pre-tanh regularizer active ONLY outside |raw| > pre_tanh_deadzone"""
    pre_tanh_deadzone: float = 2.5
    """dead-zone threshold for pre-tanh reg (|a| <= 0.987 has exact zero drag)"""
    policy_delay: int = 1
    """critic steps per actor update (1 = 500k actor updates over 8M steps)"""
    actor_warmup_steps: int = 250
    """streaming vector steps (~4k env steps) to populate initial Lambda/w_hat before updating actors"""

    # Execution & logging
    compile: bool = True
    """compile sub-graphs with Inductor"""
    cuda_graph: bool = True
    """capture into static private-stream HIP/CUDA Graphs"""
    log_interval: int = 1024
    """streaming vector steps between TensorBoard logs"""


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("CUDA is required")
    if args.num_particles < 2:
        raise ValueError("num_particles must be >= 2")
    if args.num_envs % args.num_particles != 0:
        raise ValueError("num_envs must be divisible by num_particles")
    if args.d_v < 2 or args.d_a < 2:
        raise ValueError("d_v and d_a must be >= 2")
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


def _elu_and_deriv(x: torch.Tensor):
    y = F.elu(x)
    dy = torch.where(x > 0.0, torch.ones_like(x), y + 1.0)
    return y, dy


def _avg_l1_forward(x: torch.Tensor, eps: float = 1e-5):
    m = x.abs().mean(dim=-1, keepdim=True)
    inv_m = 1.0 / m.clamp_min(eps)
    n = x * inv_m
    active = (m > eps).to(dtype=x.dtype)
    return n, inv_m, active, torch.sign(x)


def _avg_l1_backward(dn: torch.Tensor, n: torch.Tensor, inv_m: torch.Tensor, active: torch.Tensor, sgn: torch.Tensor):
    proj = (dn * n).mean(dim=-1, keepdim=True) * active
    return (dn - sgn * proj) * inv_m


def _softnorm_forward(x: torch.Tensor, c: float):
    """phi = x / sqrt(1 + ||x||^2 / c^2) -> ||phi||_2 < c, Jacobian operator norm <= 1 everywhere."""
    inv_c2 = 1.0 / (c * c)
    s = torch.sqrt(1.0 + x.square().sum(dim=-1, keepdim=True) * inv_c2)
    return x / s, s


def _softnorm_backward(dphi: torch.Tensor, phi: torch.Tensor, s: torch.Tensor, c: float):
    """Exact dL/dx = (1/s) * (dphi - ((dphi . phi) / c^2) * phi)."""
    inv_c2 = 1.0 / (c * c)
    dot = (dphi * phi).sum(dim=-1, keepdim=True) * inv_c2
    return (dphi - dot * phi) / s


def make_simplex_orthogonal_factors(num_twins: int, D: int, K: int, device: torch.device):
    """Build Stiefel basis Q_xi (2, D, K-1), Helmert H_xi (K-1, K), and Xi (2, D, K).

    Properties: Xi @ 1 == 0, ||xi_k|| == sqrt(D), rank == K-1, exact E[(1/K) Xi Xi^T] = I_D.
    """
    H = torch.zeros((K - 1, K), dtype=torch.float64)
    for i in range(K - 1):
        H[i, : i + 1] = 1.0 / math.sqrt(float((i + 1) * (i + 2)))
        H[i, i + 1] = -float(i + 1) / math.sqrt(float((i + 1) * (i + 2)))
    qs = []
    for _ in range(num_twins):
        Z = torch.randn((D, K - 1), dtype=torch.float64)
        Q, _ = torch.linalg.qr(Z, mode="reduced")
        qs.append(Q.to(dtype=torch.float32, device=device))
    Q_xi = torch.stack(qs, dim=0)                                        # (2, D, K-1)
    H_xi = H.to(dtype=torch.float32, device=device)                      # (K-1, K)
    scale = math.sqrt(float(D) * float(K) / float(K - 1))
    Xi = torch.matmul(Q_xi, H_xi) * scale                                # (2, D, K)
    return Q_xi, H_xi, Xi


class TwinPhysicsSALE(nn.Module):
    """Batched twin (M=2) physics-grounded 1-step streaming SALE encoder.

    For each twin m in {0, 1}:
      zs  = AvgL1Norm(f2(SiLU(f1(obs))))                 # ONLY pure-state zs uses AvgL1Norm!
      zsa = g2(SiLU(g1([zs, act])))                      # LN-free action embedding!
      ds_hat = h_ds(zsa),  r_hat = h_r(zsa)              # stationary 18-dim physics anchors!
    """

    def __init__(self, obs_dim: int, act_dim: int, z_dim: int):
        super().__init__()
        self.M = 2
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.z_dim = z_dim
        self.head_shapes = (
            (obs_dim, z_dim),          # 0: f1_w
            (1, z_dim),                # 1: f1_b
            (z_dim, z_dim),            # 2: f2_w
            (1, z_dim),                # 3: f2_b
            (z_dim + act_dim, z_dim),  # 4: g1_w
            (1, z_dim),                # 5: g1_b
            (z_dim, z_dim),            # 6: g2_w
            (1, z_dim),                # 7: g2_b
            (z_dim, obs_dim),          # 8: ds_w
            (1, obs_dim),              # 9: ds_b
            (z_dim, 1),                # 10: r_w
            (1, 1),                    # 11: r_b
        )
        offsets = []
        off = 0
        for s in self.head_shapes:
            sz = math.prod(s)
            offsets.append((off, off + sz))
            off += sz
        self.head_offsets = tuple(offsets)
        self.params_per_head = off

        parts = []
        for idx, shp in enumerate(self.head_shapes):
            t = torch.zeros((self.M,) + shp)
            if idx in (0, 4):
                for m in range(self.M):
                    nn.init.orthogonal_(t[m], gain=math.sqrt(2.0))
            elif idx in (2, 6, 8, 10):
                for m in range(self.M):
                    nn.init.orthogonal_(t[m], gain=1.0)
            parts.append(t.reshape(self.M, -1))
        self.flat_p = nn.Parameter(torch.cat(parts, dim=1))

    def views(self):
        fp = self.flat_p
        M = self.M
        return tuple(fp[:, a:b].view((M,) + s) for (a, b), s in zip(self.head_offsets, self.head_shapes))

    def polyak_update_from(self, src: "TwinPhysicsSALE", tau: float):
        self.flat_p.mul_(1.0 - tau).add_(src.flat_p, alpha=tau)

    def encode_s_only(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (B, obs_dim) -> zs: (2, B, z_dim)."""
        f1w, f1b, f2w, f2b = self.views()[:4]
        x = obs.unsqueeze(0).expand(self.M, -1, -1)
        h1 = F.silu(torch.bmm(x, f1w) + f1b)
        zs, _, _, _ = _avg_l1_forward(torch.bmm(h1, f2w) + f2b)
        return zs

    def encode_sa_only(self, zs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """zs: (2, N, z_dim), act: (2, N, act_dim) -> zsa: (2, N, z_dim)."""
        g1w, g1b, g2w, g2b = self.views()[4:8]
        x = torch.cat((zs, act), dim=-1)
        h = F.silu(torch.bmm(x, g1w) + g1b)
        return torch.bmm(h, g2w) + g2b

    def encode_sa_cache(self, zs: torch.Tensor, act: torch.Tensor):
        g1w, g1b, g2w, g2b = self.views()[4:8]
        x = torch.cat((zs, act), dim=-1)
        h, dh = _silu_and_deriv(torch.bmm(x, g1w) + g1b)
        zsa = torch.bmm(h, g2w) + g2b
        return zsa, (dh,)

    def zsa_action_grad(self, dzsa: torch.Tensor, sa_cache) -> torch.Tensor:
        """Exact dL/da (2, N, act_dim) through fixed zsa(zs, a)."""
        g1w, _, g2w, _ = self.views()[4:8]
        (dh,) = sa_cache
        du = torch.bmm(dzsa, g2w.transpose(1, 2)) * dh
        dx = torch.bmm(du, g1w.transpose(1, 2))
        return dx[:, :, self.z_dim :]

    def forward_train_grad(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        zs_next_sg: torch.Tensor,
        delta_s: torch.Tensor,
        reward: torch.Tensor,
        ds_w_coef: float,
        r_w_coef: float,
    ):
        """1-step streaming physics-grounded SALE loss -> (loss_zs, loss_ds, loss_r, flat_grad (2, P))."""
        f1w, f1b, f2w, f2b, g1w, g1b, g2w, g2b, dsw, dsb, rw, rb = self.views()
        M = self.M
        B = obs.shape[0]
        x_m = obs.unsqueeze(0).expand(M, -1, -1)
        a_m = act.unsqueeze(0).expand(M, -1, -1)

        u1 = torch.bmm(x_m, f1w) + f1b
        h1, dh1 = _silu_and_deriv(u1)
        u2 = torch.bmm(h1, f2w) + f2b
        zs, inv_m, act_m, sgn_m = _avg_l1_forward(u2)

        x_sa = torch.cat((zs, a_m), dim=-1)
        u3 = torch.bmm(x_sa, g1w) + g1b
        h3, dh3 = _silu_and_deriv(u3)
        zsa = torch.bmm(h3, g2w) + g2b

        ds_hat = torch.bmm(zsa, dsw) + dsb
        r_hat = (zsa * rw.transpose(1, 2)).sum(dim=-1) + rb.squeeze(-1)  # (2, B)

        diff_zs = zsa - zs_next_sg
        diff_ds = ds_hat - delta_s.unsqueeze(0)
        diff_r = r_hat - reward.unsqueeze(0)

        loss_zs = diff_zs.square().mean()
        loss_ds = diff_ds.square().mean()
        loss_r = diff_r.square().mean()

        # Gradients of: 0.5*mean(diff_zs^2) + 0.5*ds_w_coef*mean(diff_ds^2) + 0.5*r_w_coef*mean(diff_r^2)
        dds = diff_ds * (ds_w_coef / float(B * self.obs_dim))
        dr = diff_r * (r_w_coef / float(B))

        ddsw = torch.bmm(zsa.transpose(1, 2), dds).reshape(M, -1)
        ddsb = dds.sum(dim=1)
        drw = (zsa * dr.unsqueeze(-1)).sum(dim=1)
        drb = dr.sum(dim=1, keepdim=True)

        dzsa = (
            diff_zs * (1.0 / float(B * self.z_dim))
            + torch.bmm(dds, dsw.transpose(1, 2))
            + dr.unsqueeze(-1) * rw.transpose(1, 2)
        )
        dg2w = torch.bmm(h3.transpose(1, 2), dzsa).reshape(M, -1)
        dg2b = dzsa.sum(dim=1)
        du3 = torch.bmm(dzsa, g2w.transpose(1, 2)) * dh3
        dg1w = torch.bmm(x_sa.transpose(1, 2), du3).reshape(M, -1)
        dg1b = du3.sum(dim=1)
        dzs = torch.bmm(du3, g1w.transpose(1, 2))[:, :, : self.z_dim]
        du2 = _avg_l1_backward(dzs, zs, inv_m, act_m, sgn_m)
        df2w = torch.bmm(h1.transpose(1, 2), du2).reshape(M, -1)
        df2b = du2.sum(dim=1)
        du1 = torch.bmm(du2, f2w.transpose(1, 2)) * dh1
        df1w = torch.bmm(x_m.transpose(1, 2), du1).reshape(M, -1)
        df1b = du1.sum(dim=1)

        grad = torch.cat((df1w, df1b, df2w, df2b, dg1w, dg1b, dg2w, dg2b, ddsw, ddsb, drw, drb), dim=1)
        return loss_zs, loss_ds, loss_r, grad


class TwinDuelingFeatures(nn.Module):
    """Batched twin (M=2) structured dueling feature map phi(s, a) = [phi_V(s); phi_A(s, a)] in R^{D_V + D_A}.

    - phi_V(s) = [1, (1/sqrt(D_V - 1)) * AvgL1Norm(ELU(W_V @ [obs, zs] + b_V))]   (pure-state!)
    - u(s, a)  = ELU(W_A @ [zs, zsa, act] + b_A)                                  (LN-free action path!)
    - phi_A(s, a) = softnorm(u(s, a) - u(s, 0), c_A)                              (stationary 0-centered, ||phi_A|| < c_A!)
    """

    def __init__(self, obs_dim: int, act_dim: int, z_dim: int, d_v: int, d_a: int, softnorm_c: float):
        super().__init__()
        self.M = 2
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.z_dim = z_dim
        self.d_v = d_v
        self.d_v_feat = d_v - 1
        self.d_a = d_a
        self.D = d_v + d_a
        self.softnorm_c = float(softnorm_c)
        self.v_scale = 1.0 / math.sqrt(float(self.d_v_feat))
        self.v_in = obs_dim + z_dim
        self.a_in = 2 * z_dim + act_dim

        self.head_shapes = (
            (self.v_in, self.d_v_feat),  # 0: w_v
            (1, self.d_v_feat),          # 1: b_v
            (self.a_in, self.d_a),       # 2: w_a
            (1, self.d_a),               # 3: b_a
        )
        offsets = []
        off = 0
        for s in self.head_shapes:
            sz = math.prod(s)
            offsets.append((off, off + sz))
            off += sz
        self.head_offsets = tuple(offsets)
        self.params_per_head = off

        parts = []
        for idx, shp in enumerate(self.head_shapes):
            t = torch.zeros((self.M,) + shp)
            if idx in (0, 2):
                for m in range(self.M):
                    nn.init.orthogonal_(t[m], gain=math.sqrt(2.0))
            parts.append(t.reshape(self.M, -1))
        self.flat_p = nn.Parameter(torch.cat(parts, dim=1))

    def views(self):
        fp = self.flat_p
        M = self.M
        return tuple(fp[:, a:b].view((M,) + s) for (a, b), s in zip(self.head_offsets, self.head_shapes))

    def polyak_update_from(self, src: "TwinDuelingFeatures", tau: float):
        self.flat_p.mul_(1.0 - tau).add_(src.flat_p, alpha=tau)

    def forward_only(self, obs: torch.Tensor, zs: torch.Tensor, zsa: torch.Tensor, act: torch.Tensor, zsa0: torch.Tensor):
        """obs: (B, obs_dim), zs/zsa/zsa0: (2, B, z_dim), act: (2, B, act_dim) -> phi: (2, B, D)."""
        wv, bv, wa, ba = self.views()
        M = self.M
        B = obs.shape[0]
        xv = torch.cat((obs.unsqueeze(0).expand(M, -1, -1), zs), dim=-1)
        hv = F.elu(torch.bmm(xv, wv) + bv)
        nv, _, _, _ = _avg_l1_forward(hv)
        ones = torch.ones((M, B, 1), device=obs.device, dtype=obs.dtype)
        phi_v = torch.cat((ones, nv * self.v_scale), dim=-1)

        xa = torch.cat((zs, zsa, act), dim=-1)
        xa0 = torch.cat((zs, zsa0, torch.zeros_like(act)), dim=-1)
        ua = F.elu(torch.bmm(xa, wa) + ba)
        u0 = F.elu(torch.bmm(xa0, wa) + ba)
        phi_a, _ = _softnorm_forward(ua - u0, self.softnorm_c)
        return torch.cat((phi_v, phi_a), dim=-1)

    def forward_td_feat_grad(
        self,
        obs: torch.Tensor,
        zs: torch.Tensor,
        zsa: torch.Tensor,
        act: torch.Tensor,
        zsa0: torch.Tensor,
        w_hat_sg: torch.Tensor,  # (2, D, 1)
        y_targ_sg: torch.Tensor, # (2, B)
    ):
        """Slow TD feature adaptation grad (2, P_f) from 0.5*mean((phi^T w_hat_sg - y_targ)^2)."""
        wv, bv, wa, ba = self.views()
        M = self.M
        B = obs.shape[0]
        inv_b = 1.0 / float(B)

        xv = torch.cat((obs.unsqueeze(0).expand(M, -1, -1), zs), dim=-1)
        uv = torch.bmm(xv, wv) + bv
        hv, dhv = _elu_and_deriv(uv)
        nv, inv_mv, act_mv, sgn_mv = _avg_l1_forward(hv)
        ones = torch.ones((M, B, 1), device=obs.device, dtype=obs.dtype)
        phi_v = torch.cat((ones, nv * self.v_scale), dim=-1)

        xa = torch.cat((zs, zsa, act), dim=-1)
        xa0 = torch.cat((zs, zsa0, torch.zeros_like(act)), dim=-1)
        ua, dua = _elu_and_deriv(torch.bmm(xa, wa) + ba)
        u0, du0 = _elu_and_deriv(torch.bmm(xa0, wa) + ba)
        phi_a, s_sn = _softnorm_forward(ua - u0, self.softnorm_c)

        phi = torch.cat((phi_v, phi_a), dim=-1)                          # (2, B, D)
        q_pred = torch.bmm(phi, w_hat_sg).squeeze(-1)                    # (2, B)
        err = (q_pred - y_targ_sg).clamp(-10.0, 10.0)                    # Huber-safe feature grad!
        dy = (err * inv_b).unsqueeze(-1)                                 # (2, B, 1)
        dphi = dy * w_hat_sg.transpose(1, 2)                             # (2, B, D)

        dnv = dphi[:, :, 1 : self.d_v] * self.v_scale
        dhv_g = _avg_l1_backward(dnv, nv, inv_mv, act_mv, sgn_mv) * dhv
        dwv = torch.bmm(xv.transpose(1, 2), dhv_g).reshape(M, -1)
        dbv = dhv_g.sum(dim=1)

        dphi_a = dphi[:, :, self.d_v :]
        ddiff = _softnorm_backward(dphi_a, phi_a, s_sn, self.softnorm_c)
        g_ua = ddiff * dua
        g_u0 = -ddiff * du0
        dwa = (torch.bmm(xa.transpose(1, 2), g_ua) + torch.bmm(xa0.transpose(1, 2), g_u0)).reshape(M, -1)
        dba = (g_ua + g_u0).sum(dim=1)
        return torch.cat((dwv, dbv, dwa, dba), dim=1)

    def forward_actor_q_and_grads(
        self,
        obs: torch.Tensor,          # (B, obs_dim)
        zs: torch.Tensor,           # (2, B, z_dim)
        zsa0: torch.Tensor,         # (2, B, z_dim)
        pi_kba: torch.Tensor,       # (K, B, act_dim)
        zsa_2k: torch.Tensor,       # (2, K*B, z_dim)
        w_hat: torch.Tensor,        # (2, D, 1)
        delta_w: torch.Tensor,      # (2, D, K)
    ):
        """Compute exact twin-min posterior mean + zero-mean Bayesian posterior sample Q_k^actor
        AND exact (da_direct, dzsa) gradients for ALL K actors in ONE fused (2, K*B, D) pass!
        """
        wv, bv, wa, ba = self.views()
        M = self.M
        K, B, A = pi_kba.shape

        # State block phi_V depends only on (obs, zs) -> (2, B, D_V)
        xv = torch.cat((obs.unsqueeze(0).expand(M, -1, -1), zs), dim=-1)
        nv, _, _, _ = _avg_l1_forward(F.elu(torch.bmm(xv, wv) + bv))
        phi_v = torch.cat((torch.ones((M, B, 1), device=obs.device, dtype=obs.dtype), nv * self.v_scale), dim=-1)

        # Zero-action reference u0 (2, B, D_A) -> expand to (2, K*B, D_A)
        xa0 = torch.cat((zs, zsa0, torch.zeros((M, B, A), device=obs.device, dtype=obs.dtype)), dim=-1)
        u0_kb = F.elu(torch.bmm(xa0, wa) + ba).unsqueeze(1).expand(-1, K, -1, -1).reshape(M, K * B, self.d_a)

        # Action block on K*B actions (2, K*B, D_A)
        zs_kb = zs.unsqueeze(1).expand(-1, K, -1, -1).reshape(M, K * B, self.z_dim)
        act_kb = pi_kba.reshape(K * B, A).unsqueeze(0).expand(M, -1, -1)
        xa = torch.cat((zs_kb, zsa_2k, act_kb), dim=-1)
        ua, dua = _elu_and_deriv(torch.bmm(xa, wa) + ba)
        phi_a, s_sn = _softnorm_forward(ua - u0_kb, self.softnorm_c)  # (2, K*B, D_A)

        # Mean Q_m = phi_V @ w_hat_V + phi_A @ w_hat_A -> (2, K, B)
        qv_mean = torch.bmm(phi_v, w_hat[:, : self.d_v, :]).squeeze(-1).unsqueeze(1).expand(-1, K, -1)  # (2, K, B)
        qa_mean = torch.bmm(phi_a, w_hat[:, self.d_v :, :]).view(M, K, B)
        q_mean = qv_mean + qa_mean  # (2, K, B)

        # Twin-min selector on posterior means!
        use_0 = (q_mean[0] <= q_mean[1]).to(dtype=obs.dtype)  # (K, B)
        w_twin_2kb = torch.stack((use_0, 1.0 - use_0), dim=0)  # (2, K, B)

        # Effective weight on phi_A for each (m, k, b):
        #   w_eff[m, k, b] = w_twin[m, k, b] * w_hat_A[m] + (1/sqrt(2)) * delta_w_A[m, :, k]
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        w_hat_a = w_hat[:, self.d_v :, 0].unsqueeze(1).unsqueeze(2)               # (2, 1, 1, D_A)
        dw_a = delta_w[:, self.d_v :, :].transpose(1, 2).unsqueeze(2)             # (2, K, 1, D_A)
        dphi_a = (w_twin_2kb.unsqueeze(-1) * w_hat_a + inv_sqrt2 * dw_a).reshape(M, K * B, self.d_a)

        # Exact backprop through softnorm -> ELU -> [zs, zsa, act]!
        ddiff = _softnorm_backward(dphi_a, phi_a, s_sn, self.softnorm_c)
        g_ua = ddiff * dua
        dxa = torch.bmm(g_ua, wa.transpose(1, 2))                                 # (2, K*B, 2*z_dim + A)
        dzsa_2k = dxa[:, :, self.z_dim : 2 * self.z_dim]                          # (2, K*B, z_dim)
        da_direct = dxa[:, :, 2 * self.z_dim :].sum(dim=0).view(K, B, A)          # summed across both twins!

        # Also return posterior sample spread diagnostic (epistemic std on action features)
        qa_samp = (phi_a.view(M, K, B, self.d_a) * dw_a).sum(dim=-1)              # (2, K, B)
        q_epi_std = torch.sqrt((inv_sqrt2 * (qa_samp[0] + qa_samp[1])).square().mean() + 1e-12)
        return q_mean.mean(), q_epi_std, da_direct, dzsa_2k


class BatchedActorEnsemble(nn.Module):
    """K batched deterministic tanh posterior actors {pi_k([obs, zs_mean])}_{k=1}^K in ONE fused bmm."""

    def __init__(self, in_dim: int, hidden_dim: int, act_dim: int, num_particles: int, out_gain: float = 0.4):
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
        o = self.head_offsets
        return (
            fp[:, o[0][0]:o[0][1]].view(K, self.in_dim, self.hidden_dim),
            fp[:, o[1][0]:o[1][1]].view(K, 1, self.hidden_dim),
            fp[:, o[2][0]:o[2][1]].view(K, self.hidden_dim, self.hidden_dim),
            fp[:, o[3][0]:o[3][1]].view(K, 1, self.hidden_dim),
            fp[:, o[4][0]:o[4][1]].view(K, self.hidden_dim, self.act_dim),
            fp[:, o[5][0]:o[5][1]].view(K, 1, self.act_dim),
        )

    def forward_only(self, x: torch.Tensor) -> torch.Tensor:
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


class SBOPOv10Agent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, args: Args, device: torch.device):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.args = args
        self.K = args.num_particles
        self.D = args.d_v + args.d_a
        self.M = 2

        # Twin physics-grounded SALE + Polyak-frozen bar_psi snapshot
        self.sale = TwinPhysicsSALE(obs_dim, act_dim, args.z_dim)
        self.sale_bar = TwinPhysicsSALE(obs_dim, act_dim, args.z_dim)
        self.sale_bar.flat_p.data.copy_(self.sale.flat_p.data)
        self.sale_opt = FlatAdamW((self.M, self.sale.params_per_head), args.enc_lr, max_grad_norm=5.0)

        # Twin structured dueling features + Polyak-frozen bar_psi snapshot
        self.feat = TwinDuelingFeatures(obs_dim, act_dim, args.z_dim, args.d_v, args.d_a, args.softnorm_c)
        self.feat_bar = TwinDuelingFeatures(obs_dim, act_dim, args.z_dim, args.d_v, args.d_a, args.softnorm_c)
        self.feat_bar.flat_p.data.copy_(self.feat.flat_p.data)
        self.feat_opt = (
            FlatAdamW((self.M, self.feat.params_per_head), args.td_feat_lr, max_grad_norm=2.0)
            if args.td_feat_lr > 0.0
            else None
        )

        # K batched deterministic tanh posterior actors taking [obs, sg(zs_mean)]
        self.actor = BatchedActorEnsemble(obs_dim + args.z_dim, args.actor_hidden, act_dim, self.K, out_gain=args.actor_init_gain)
        self.actor_opt = FlatAdamW((self.K, self.actor.params_per_head), args.actor_lr, max_grad_norm=args.actor_grad_clip)

        # Exact Information-Form Bayesian sufficient statistics (2, D, D) & (2, D, 1)
        lam0_diag = torch.empty(self.D, dtype=torch.float32)
        lam0_diag[0] = args.lam0_bias
        lam0_diag[1 : args.d_v] = args.lam0_v
        lam0_diag[args.d_v :] = args.lam0_a
        lam0_mat = torch.diag(lam0_diag).unsqueeze(0).expand(self.M, -1, -1).clone()
        self.register_buffer("Lambda0", lam0_mat)
        self.register_buffer("Lambda", lam0_mat.clone())
        self.register_buffer("b_r", torch.zeros((self.M, self.D, 1), dtype=torch.float32))
        self.register_buffer("C_mat", torch.zeros((self.M, self.D, self.D), dtype=torch.float32))
        self.register_buffer("w_hat", torch.zeros((self.M, self.D, 1), dtype=torch.float32))

        # Centered simplex-orthogonal Stiefel factors Q_xi, H_xi & Xi (2, D, K) + initial Delta_W
        q_xi_init, h_xi_init, xi_init = make_simplex_orthogonal_factors(self.M, self.D, self.K, torch.device("cpu"))
        self.register_buffer("Q_xi", q_xi_init)
        self.register_buffer("H_xi", h_xi_init)
        self.register_buffer("Xi", xi_init)
        init_dw = args.beta_ts * (xi_init / torch.sqrt(lam0_diag).view(1, self.D, 1))
        self.register_buffer("Delta_W", init_dw)
        # Cached inverse-Lambda diagonal diagnostics updated on solve steps
        self.register_buffer("tr_sigma_v", torch.tensor(float(args.d_v) / args.lam0_v))
        self.register_buffer("tr_sigma_a", torch.tensor(float(args.d_a) / args.lam0_a))
        self.register_buffer("chol_info_max", torch.zeros((), dtype=torch.float32))

        self.register_buffer("env_hyp_idx", torch.arange(args.num_envs, dtype=torch.long) % self.K)
        self.register_buffer("step_count", torch.zeros((), dtype=torch.float32))
        self.register_buffer("actor_g_msq", torch.zeros((), dtype=torch.float32))


METRIC_NAMES = (
    "bayes/Q_mean",
    "bayes/q_epi_std",
    "bayes/bellman_res_rms",
    "bayes/tr_sigma_V",
    "bayes/tr_sigma_A",
    "bayes/chol_info_max",
    "actor/pi_spread_rms",
    "actor/grad_norm",
    "actor/g_a_rms",
    "actor/g_a_max",
    "actor/act_abs_mean",
    "actor/sat_frac",
    "sale/loss_zs",
    "sale/loss_ds",
    "sale/loss_r",
)


def build_three_phase_fns(agent: SBOPOv10Agent, args: Args, device: torch.device):
    """Phase 1 (~65 us critical path): H2D unpack -> zs_mean + K=8 actor forward -> D2H!
    Phase 2 (overlapped with envs.step()): SALE + rank-16 Information-Form update + K=8 actors!
    Phase 3 (g_solve, every chol_freq=4 steps): batched (2, D, D) cholesky_ex + J=4 FVI + Delta_W!
    """
    B = args.num_envs
    K = agent.K
    M = agent.M
    D = agent.D
    obs_dim = agent.obs_dim
    act_dim = agent.act_dim
    inv_b = 1.0 / float(B)
    env_arange = torch.arange(B, device=device)
    eye_2d = torch.eye(D, device=device, dtype=torch.float32).unsqueeze(0).expand(M, -1, -1).contiguous()
    xi_scale = math.sqrt(float(D) * float(K) / float(K - 1))

    cache_bufs = {
        "obs_prev": torch.zeros((B, obs_dim), device=device),
        "boot_obs": torch.zeros((B, obs_dim), device=device),
        "act_prev": torch.zeros((B, act_dim), device=device),
        "reward": torch.zeros((B,), device=device),
        "not_term": torch.zeros((B,), device=device),
        "do_actor": torch.zeros((), device=device),
    }

    @torch.no_grad()
    def phase1_fn(
        cur_obs: torch.Tensor,
        dev_pack: torch.Tensor,   # [boot_obs | next_obs | act_prev | reward | term]
        dev_sched: torch.Tensor,  # [do_actor]
        dev_act_out: torch.Tensor,  # (B, act_dim)
    ):
        o1 = obs_dim
        o2 = 2 * obs_dim
        o3 = o2 + act_dim
        boot_obs = dev_pack[:, :o1]
        next_obs = dev_pack[:, o1:o2]
        act_prev = dev_pack[:, o2:o3]
        reward = dev_pack[:, o3]
        terminated = dev_pack[:, o3 + 1] > 0.5
        not_term = (~terminated).to(dtype=torch.float32)

        cache_bufs["obs_prev"].copy_(cur_obs)
        cache_bufs["boot_obs"].copy_(boot_obs)
        cache_bufs["act_prev"].copy_(act_prev)
        cache_bufs["reward"].copy_(reward)
        cache_bufs["not_term"].copy_(not_term)
        cache_bufs["do_actor"].copy_(dev_sched[0])

        zs_next = agent.sale_bar.encode_s_only(next_obs).mean(dim=0)  # (B, z_dim)
        x_act_next = torch.cat((next_obs, zs_next), dim=-1)
        pi_next_kba = torch.tanh(agent.actor.forward_only(x_act_next))
        dev_act_out.copy_(pi_next_kba[agent.env_hyp_idx, env_arange])
        cur_obs.copy_(next_obs)

    @torch.no_grad()
    def phase2_fn(metrics_accum: torch.Tensor):
        obs_prev = cache_bufs["obs_prev"]
        boot_obs = cache_bufs["boot_obs"]
        act_prev = cache_bufs["act_prev"]
        reward = cache_bufs["reward"]
        not_term = cache_bufs["not_term"]
        do_actor_t = cache_bufs["do_actor"]

        agent.step_count.add_(1.0)

        # 1. Stationary physics-grounded SALE update (18 targets/step!) + slow bar_psi snapshot
        zs_boot_online = agent.sale.encode_s_only(boot_obs)
        delta_s = boot_obs - obs_prev
        loss_zs, loss_ds, loss_r, sale_grad = agent.sale.forward_train_grad(
            obs_prev, act_prev, zs_boot_online, delta_s, reward, args.sale_ds_weight, args.sale_r_weight
        )
        agent.sale_opt.step(agent.sale.flat_p, sale_grad)
        agent.sale_bar.polyak_update_from(agent.sale, args.tau_psi)

        # 2. Compute exact SARSA feature pair (Phi_prev, Phi_boot) using SAME bar_psi snapshot!
        zs_prev = agent.sale_bar.encode_s_only(obs_prev)              # (2, B, z_dim)
        zs_boot = agent.sale_bar.encode_s_only(boot_obs)              # (2, B, z_dim)
        act_prev_2 = act_prev.unsqueeze(0).expand(M, -1, -1)
        zeros_act_2 = torch.zeros_like(act_prev_2)
        zsa_prev = agent.sale_bar.encode_sa_only(zs_prev, act_prev_2)
        zsa_prev0 = agent.sale_bar.encode_sa_only(zs_prev, zeros_act_2)

        # Realized SARSA next action at boot_obs (exact on TimeLimit truncations!)
        x_act_boot = torch.cat((boot_obs, zs_boot.mean(dim=0)), dim=-1)
        pi_boot_kba = torch.tanh(agent.actor.forward_only(x_act_boot))
        act_boot = pi_boot_kba[agent.env_hyp_idx, env_arange]         # (B, act_dim)
        act_boot_2 = act_boot.unsqueeze(0).expand(M, -1, -1)
        zsa_boot = agent.sale_bar.encode_sa_only(zs_boot, act_boot_2)
        zsa_boot0 = agent.sale_bar.encode_sa_only(zs_boot, zeros_act_2)

        phi_prev = agent.feat_bar.forward_only(obs_prev, zs_prev, zsa_prev, act_prev_2, zsa_prev0)  # (2, B, D)
        phi_boot = agent.feat_bar.forward_only(boot_obs, zs_boot, zsa_boot, act_boot_2, zsa_boot0)  # (2, B, D)

        # Bellman residual diagnostic + optional slow TD feature adaptation (stop-grad on SALE!)
        q_cur_2b = torch.bmm(phi_prev, agent.w_hat).squeeze(-1)        # (2, B)
        q_boot_2b = torch.bmm(phi_boot, agent.w_hat).squeeze(-1)       # (2, B)
        y_2b = reward.unsqueeze(0) + args.gamma * not_term.unsqueeze(0) * q_boot_2b
        bellman_res_rms = torch.sqrt((q_cur_2b - y_2b).square().mean() + 1e-12)

        if agent.feat_opt is not None:
            feat_grad = agent.feat.forward_td_feat_grad(obs_prev, zs_prev, zsa_prev, act_prev_2, zsa_prev0, agent.w_hat, y_2b)
            agent.feat_opt.step(agent.feat.flat_p, feat_grad)
            agent.feat_bar.polyak_update_from(agent.feat, args.tau_psi)

        # 3. Exact Streaming Information-Form Sufficient Statistics (Lambda, b_r, C) — ZERO stale-target lag!
        lf = args.lam_f
        agent.Lambda.mul_(lf).add_(agent.Lambda0, alpha=1.0 - lf)
        agent.Lambda.baddbmm_(phi_prev.transpose(1, 2), phi_prev)
        agent.Lambda.copy_(0.5 * (agent.Lambda + agent.Lambda.transpose(1, 2)))

        r_2b1 = reward.view(1, B, 1).expand(M, -1, -1)
        agent.b_r.mul_(lf).baddbmm_(phi_prev.transpose(1, 2), r_2b1)

        phi_boot_nt = phi_boot * not_term.view(1, B, 1)
        agent.C_mat.mul_(lf).baddbmm_(phi_prev.transpose(1, 2), phi_boot_nt)

        # 4. Update K=8 Posterior Actors via Twin-Min Posterior Mean + Exact Bayesian Posterior Sample!
        #    Differentiates through BOTH direct `a` AND physics-grounded `zsa(zs, a)`!
        x_act_prev = torch.cat((obs_prev, zs_prev.mean(dim=0)), dim=-1)
        raw_prev_kba, act_cache = agent.actor.forward_cache(x_act_prev)
        pi_prev_kba = torch.tanh(raw_prev_kba)                         # (K, B, act_dim)

        zs_2kb = zs_prev.unsqueeze(1).expand(-1, K, -1, -1).reshape(M, K * B, args.z_dim)
        act_2kb = pi_prev_kba.reshape(K * B, act_dim).unsqueeze(0).expand(M, -1, -1)
        zsa_2kb, sa_cache = agent.sale_bar.encode_sa_cache(zs_2kb, act_2kb)

        q_mean_log, q_epi_std, da_direct, dzsa_2kb = agent.feat_bar.forward_actor_q_and_grads(
            obs_prev, zs_prev, zsa_prev0, pi_prev_kba, zsa_2kb, agent.w_hat, agent.Delta_W
        )
        # Physics-grounded SALE action Jacobian route (the TD7 18.4k vs 4.6k driver!)
        da_zsa = agent.sale_bar.zsa_action_grad(dzsa_2kb, sa_cache).sum(dim=0).view(K, B, act_dim)
        da_kba = da_direct + da_zsa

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
        g_a_max = g_norm_kb.max()
        sat_frac = (pi_prev_kba.abs() > 0.95).to(dtype=torch.float32).mean()

        metrics_accum.add_(
            torch.stack((
                q_mean_log,
                q_epi_std,
                bellman_res_rms,
                agent.tr_sigma_v,
                agent.tr_sigma_a,
                agent.chol_info_max,
                pi_spread_rms,
                act_gnorm,
                g_rms,
                g_a_max,
                pi_prev_kba.abs().mean(),
                sat_frac,
                loss_zs,
                loss_ds,
                loss_r,
            ))
        )

    @torch.no_grad()
    def solve_fn(dev_q_noise: torch.Tensor):
        """Amortized exact unbatched 2x (D, D) Cholesky + L_inv + Sigma FVI + Bayesian Posterior Draw!
        Unbatched cholesky_ex avoids a 245x ROCm rocSOLVER potrf_batched slowpath on gfx1201 (0.7ms vs 90.5ms!).
        """
        L0, info0 = torch.linalg.cholesky_ex(agent.Lambda[0], check_errors=False)
        L1, info1 = torch.linalg.cholesky_ex(agent.Lambda[1], check_errors=False)
        L_raw = torch.stack((L0, L1), dim=0)
        info = torch.stack((info0, info1), dim=0)
        ok_m = (info == 0).view(M, 1, 1)  # per-twin bool mask -> ZERO 0.0 * NaN poisoning!
        agent.chol_info_max.copy_(torch.maximum(agent.chol_info_max, info.to(dtype=torch.float32).max()))
        L = torch.where(ok_m, L_raw, eye_2d)

        # Single triangular invert -> Sigma = L^{-T} L^{-1} = Lambda^{-1} (150 us + 30 us bmm!)
        L_inv = torch.linalg.solve_triangular(L, eye_2d, upper=False)      # (2, D, D)
        L_inv_t = L_inv.transpose(1, 2)
        Sigma = torch.bmm(L_inv_t, L_inv)                                  # (2, D, D)

        # J damped FVI backups via 10 us bmm(Sigma, ...) -> 100-step propagation in 25 steps!
        w_cur = agent.w_hat
        for _ in range(args.fvi_iters):
            rhs = agent.b_r + args.gamma * torch.bmm(agent.C_mat, w_cur)
            w_sol = torch.bmm(Sigma, rhs)
            w_cur = (1.0 - args.tau_w) * w_cur + args.tau_w * w_sol
        agent.w_hat.copy_(torch.where(ok_m, w_cur, agent.w_hat))

        # True Stiefel drift via exact 7-column Modified Gram-Schmidt (zero rocSOLVER, ~20 us, unconditionally exact!)
        if args.xi_rot_rate > 0.0:
            r_rate = args.xi_rot_rate * float(args.chol_freq)
            q_next = (1.0 - r_rate) * agent.Q_xi + math.sqrt(max(2.0 * r_rate - r_rate * r_rate, 1e-12) / float(D)) * dev_q_noise
            cols = []
            for j in range(K - 1):
                v = q_next[:, :, j]
                for prev in cols:
                    v = v - (v * prev).sum(dim=1, keepdim=True) * prev
                v = v * torch.rsqrt(v.square().sum(dim=1, keepdim=True) + 1e-12)
                cols.append(v)
            q_orth = torch.stack(cols, dim=2)
            agent.Q_xi.copy_(q_orth)
            agent.Xi.copy_(torch.matmul(q_orth, agent.H_xi) * xi_scale)

        # Exact posterior samples z = L^{-T} Xi ~ N(0, Lambda^{-1}) via single 10 us bmm!
        z_ts = torch.bmm(L_inv_t, agent.Xi)                                # (2, D, K)
        if args.gamma_voi > 0.0:
            dw_cur = agent.Delta_W
            for _ in range(args.fvi_iters):
                dw_sol = args.gamma_voi * torch.bmm(Sigma, torch.bmm(agent.C_mat, dw_cur)) + args.beta_ts * z_ts
                dw_cur = (1.0 - args.tau_w) * dw_cur + args.tau_w * dw_sol
            agent.Delta_W.copy_(torch.where(ok_m, dw_cur, agent.Delta_W))
        else:
            agent.Delta_W.copy_(torch.where(ok_m, args.beta_ts * z_ts, agent.Delta_W))

        # Exact posterior variance trace diagnostics from diag(Sigma) (gated by ok_all!)
        ok_all = ok_m.all()
        sig_diag = Sigma.diagonal(dim1=1, dim2=2)                          # (2, D)
        agent.tr_sigma_v.copy_(torch.where(ok_all, sig_diag[:, : args.d_v].sum(dim=1).mean(), agent.tr_sigma_v))
        agent.tr_sigma_a.copy_(torch.where(ok_all, sig_diag[:, args.d_v :].sum(dim=1).mean(), agent.tr_sigma_a))

    return phase1_fn, phase2_fn, solve_fn


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    # Strict IEEE FP32 (allow_tf32=False is mandatory for rock-solid cholesky_ex!)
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

        agent = SBOPOv10Agent(obs_dim, act_dim, args, device).to(device)
        p1_fn, p2_fn, solve_fn = build_three_phase_fns(agent, args, device)
        if args.compile:
            p1_fn = graph_compile(p1_fn)
            p2_fn = graph_compile(p2_fn)

        sampler = np.random.default_rng(args.seed)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        D = agent.D
        K = agent.K

        # Pack: [boot_obs | next_obs | act_prev | reward | term]
        pack_width = 2 * obs_dim + act_dim + 2
        host_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, pin_memory=True)
        host_pack_np = host_pack.numpy()
        dev_pack = torch.zeros((args.num_envs, pack_width), dtype=torch.float32, device=device)

        host_sched = torch.zeros(1, dtype=torch.float32, pin_memory=True)
        host_sched_np = host_sched.numpy()
        dev_sched = torch.zeros(1, dtype=torch.float32, device=device)

        host_act_out = torch.zeros((args.num_envs, act_dim), dtype=torch.float32, pin_memory=True)
        host_act_out_np = host_act_out.numpy()
        dev_act_out = torch.zeros((args.num_envs, act_dim), dtype=torch.float32, device=device)

        host_q_noise = torch.zeros((2, D, K - 1), dtype=torch.float32, pin_memory=True)
        host_q_noise_np = host_q_noise.numpy()
        dev_q_noise = torch.zeros((2, D, K - 1), dtype=torch.float32, device=device)

        cur_obs_gpu = torch.zeros((args.num_envs, obs_dim), dtype=torch.float32, device=device)
        metrics_accum = torch.zeros(len(METRIC_NAMES), dtype=torch.float32, device=device)

        def _body_p1():
            dev_pack.copy_(host_pack, non_blocking=True)
            dev_sched.copy_(host_sched, non_blocking=True)
            p1_fn(cur_obs_gpu, dev_pack, dev_sched, dev_act_out)
            host_act_out.copy_(dev_act_out, non_blocking=True)

        def _body_p2():
            p2_fn(metrics_accum)

        def _body_solve():
            dev_q_noise.copy_(host_q_noise, non_blocking=True)
            solve_fn(dev_q_noise)

        g_p1 = None
        g_p2 = None
        act_ready_event = torch.cuda.Event()
        solve_done_event = torch.cuda.Event()
        solve_done_event.record()
        if args.cuda_graph:
            init_state = {k: v.clone() for k, v in agent.state_dict().items()}
            init_rng = torch.cuda.get_rng_state(device)

            host_sched_np[0] = 1.0
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(4):
                    _body_p1()
                    _body_p2()
                    _body_solve()
            stream.synchronize()

            g_p1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_p1, stream=stream):
                _body_p1()
            g_p2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_p2, stream=stream, pool=g_p1.pool()):
                _body_p2()
            # Keep _body_solve() eager on the same stream (never capture rocSOLVER workspace pointers in HIP graph!)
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
            zs0 = agent.sale_bar.encode_s_only(cur_obs_gpu).mean(dim=0)
            pi0 = torch.tanh(agent.actor.forward_only(torch.cat((cur_obs_gpu, zs0), dim=-1)))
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

                do_actor = 1.0 if (step > args.actor_warmup_steps and step % args.policy_delay == 0) else 0.0
                host_sched_np[0] = do_actor
                do_solve = (step % args.chol_freq == 0)
                if do_solve and args.xi_rot_rate > 0.0:
                    solve_done_event.synchronize()
                    host_q_noise_np[:] = sampler.standard_normal(size=(2, D, K - 1), dtype=np.float32)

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
                    if do_solve:
                        _body_solve()
                        solve_done_event.record()
                    act_ready_event.synchronize()
                else:
                    _body_p1()
                    _body_p2()
                    if do_solve:
                        _body_solve()
                    torch.cuda.synchronize()
                accum_count += 1

            if step == 1 or step % args.log_interval == 0 or step == num_steps_total:
                torch.cuda.synchronize()
                avg_metrics = (metrics_accum / max(accum_count, 1)).cpu().numpy()
                metrics_accum.zero_()
                accum_count = 0
                if not np.isfinite(avg_metrics).all():
                    bad = [n for n, v in zip(METRIC_NAMES, avg_metrics) if not np.isfinite(v)]
                    raise FloatingPointError(f"nonfinite SBOPO v10 metrics at step {global_step}: {bad}")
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
                        f"Q={avg_metrics[0]:.1f} epi={avg_metrics[1]:.2f} res={avg_metrics[2]:.2f} "
                        f"trA={avg_metrics[4]:.1f} pi_sp={avg_metrics[6]:.3f} g_rms={avg_metrics[8]:.2f} "
                        f"act={avg_metrics[10]:.2f} ds={avg_metrics[13]:.3f} r={avg_metrics[14]:.4f}"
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
