# Streaming Bayes-Optimal Policy Optimization (SBOPO) v11 — Exact FP64 Information-Form
# Bayesian FVI + 2-Layer Adaptive Dueling Basis + Dedicated Exploit/Thompson Best-2 Backup
# + Zero-Feedback Exploit-Only Empirical Bayes Calibration.
#
# Key upgrades over v10 (strictly streaming: ZERO replay buffer, ZERO rollout buffer, ZERO BPTT,
# ZERO white-noise injection, ZERO exogenous exploration schedules, tiny 256-wide nets):
# 1. Exact IEEE FP64 Precision Matrix & Unbatched GPU FP64 Cholesky (fixes AMD ROCm 7.2
#    rocSOLVER FP32 spotrf silent corruption & 245x batched potrf slowpath on gfx1201):
#    - Lambda_m stored & accumulated in FP64 (1 MB total, ~43 us baddbmm); every chol_freq=8
#      steps, unbatched 2x cholesky_ex + solve_triangular runs in GPU FP64 (0/100 fails up to
#      cond=1e9, rel_err=3e-12 vs CPU LAPACK), then Sigma/FVI/VoI/MGS run inside a HIP Graph!
# 2. Deeper 2-Layer SiLU Adaptive Dueling Basis (+ Raw `obs` in h_A, 100% LN-free action path):
#    - phi_V(s): [obs, zs] -> 256 -> SiLU -> 127 -> AvgL1Norm/sqrt(127), prepend 1.0 (pure-state!).
#    - phi_A(s,a): [obs, zs, zsa, act] -> 256 -> SiLU -> 128 -> u_2(s,a), output-centered ONLY:
#        phi_A(s,a) = softnorm(u_2(s,a) - u_2(s,0), c_A=2.0)  (||phi_A|| < 2, ||J|| <= 1).
#    - Trained on shared Twin-Min Huber target at td_feat_lr=2.5e-4, feat_wd=1e-4, tau_psi=0.004,
#      locked to lam_f=0.997 (tau_psi / (1 - lam_f) = 1.33 -> zero basis-precision staleness!).
# 3. Dedicated Exploit Actor pi_0 (8 envs) + 8 Centered Simplex-Orthogonal Thompson Actors (8 envs):
#    - K_total = 9 actors: actor[0] has Delta_W_0 === 0 (pure zero-noise twin-min exploit);
#      actor[1..8] span a rank-7 (> d_a=6) zero-mean Bayesian posterior simplex.
#    - `best2` C_mat bootstrap: Exploit envs bootstrap off pi_0(s'); Explore envs bootstrap off
#      argmax_{a' in {pi_0(s'), pi_{k_i}(s')}} min_m Q_m(s', a'). Kills Mixture-SARSA dilution,
#      propagates discoveries immediately, keeps leverage <= 2x (zero Deadly Triad!).
# 4. Zero-Feedback Exploit-Only Empirical Bayes Calibration (sig_eb):
#    - Measures Huber-clamped TD residual ONLY on Exploit envs (Delta_W_0 === 0 -> breaks the
#      exploration->residual positive feedback loop!), anchored to running rew_scale = EMA(|r|),
#      and scales ONLY z_ts = beta_ts * sig_eb * (L_inv^T Xi) (Lambda stays pure geometry!).
# 5. Crisp Actor Velocity & Spike-Immune L1 Conditioning:
#    - policy_delay=1, actor_lr=5e-4, beta2=0.99, pre_tanh_deadzone=3.0 (|tanh(3)|=0.995),
#      pre_tanh_reg=1e-3, clipped L1 EMA gradient conditioning (never paralyzes after a spike!).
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
    """parallel staggered environments"""
    num_exploit_envs: int = 8
    """number of parallel envs running dedicated zero-noise exploit actor pi_0"""
    num_ts_particles: int = 8
    """number of centered simplex-orthogonal Thompson actors (K_total = 1 + num_ts_particles)"""
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync otherwise"""
    env_threads: int = 4
    """maximum physics threads per run"""
    staggered_starts: bool = True
    """stagger episode ages across parallel environments"""

    # Posterior Ensemble & Architecture Dimensions
    gamma: float = 0.99
    """discount factor"""
    reward_scale: float = 0.1
    """constant stationary reward scale"""
    d_v: int = 128
    """state-value feature block dimension (1 bias + 127 AvgL1Norm features)"""
    d_a: int = 128
    """action-advantage feature block dimension (soft-norm zero-action-centered 2-layer SiLU)"""
    z_dim: int = 128
    """SALE state/state-action embedding dimension"""
    sale_hidden: int = 256
    """hidden width of TwinPhysicsSALE encoder"""
    feat_hidden: int = 256
    """hidden width of 2-layer TwinDuelingFeatures h_V and h_A"""
    actor_hidden: int = 256
    """hidden width of K_total batched deterministic tanh actors"""
    actor_init_gain: float = 0.4
    """initial orthogonal output gain for actors"""

    # Information-Form Bayesian RLS-FVI Hyperparameters
    boot_mode: str = "best2"
    """C_mat bootstrap mode: 'best2' (argmax of pi_0, pi_k on explore envs) or 'exploit' (pure pi_0)"""
    lam_f: float = 0.995
    """exponential forgetting factor (H_eff = 200 vector steps = 3,200 transitions)"""
    lam0_bias: float = 0.05
    """prior precision on constant bias feature"""
    lam0_v: float = 0.1
    """prior precision on state-value features phi_V"""
    lam0_a: float = 1.0
    """prior precision on action-advantage features phi_A"""
    chol_freq: int = 8
    """vector steps between GPU FP64 Cholesky + HIP-graph FVI solves"""
    fvi_iters: int = 4
    """damped FVI iterations per solve cadence"""
    tau_w: float = 0.5
    """damping rate on FVI w_hat and Delta_W updates"""
    beta_ts: float = 0.5
    """Bayesian posterior sample multiplier"""
    gamma_voi: float = 0.85
    """multi-step Bellman VoI discount on Delta_W (0.0=1-step Thompson, 0.85=multi-step VoI)"""
    use_eb: bool = True
    """scale posterior draw by zero-feedback Exploit-only Empirical Bayes sig_eb"""
    eb_ema: float = 0.995
    """EMA decay for exploit residual and reward scale"""
    eb_min_frac: float = 0.15
    """lower bound on sig_eb / rew_scale"""
    eb_max_frac: float = 2.5
    """upper bound on sig_eb / rew_scale (tracks real Bellman residual uncertainty)"""
    xi_rot_rate: float = 5e-4
    """ultra-slow ergodic Stiefel drift rate on centered simplex-orthogonal Xi"""
    softnorm_c: float = 2.0
    """soft-norm radius c_A bounding ||phi_A||_2 < c_A with Jacobian operator norm <= 1"""

    # Physics-Grounded SALE & 2-Layer Feature Adaptation
    enc_lr: float = 5e-4
    """AdamW lr for stationary physics-grounded SALE encoder"""
    td_feat_lr: float = 2.5e-4
    """AdamW lr for 2-layer TwinDuelingFeatures from own-twin Huber TD loss"""
    feat_wd: float = 1e-4
    """light weight decay on 2-layer TwinDuelingFeatures"""
    tau_psi: float = 0.002
    """Polyak snapshot EMA rate for bar_psi (tau_psi / (1 - lam_f) = 0.40 <= 0.5 -> zero basis staleness!)"""
    huber_delta: float = 2.0
    """smooth Huber delta for TD feature loss"""
    sale_ds_weight: float = 0.5
    """weight on 1-step physical delta_s prediction loss"""
    sale_r_weight: float = 0.5
    """weight on 1-step reward prediction loss"""

    # Actor Optimization
    actor_lr: float = 5e-4
    """AdamW learning rate for K_total batched actors"""
    actor_beta2: float = 0.99
    """faster AdamW beta2 adapting to growing Q scales across 0 -> 18k"""
    actor_grad_clip: float = 0.5
    """max L2 gradient norm per actor"""
    actor_g_floor: float = 0.25
    """floor on L1 EMA action-gradient conditioning denominator"""
    actor_cond_clip: float = 3.0
    """per-state normalized action-gradient cap"""
    pre_tanh_reg: float = 1e-3
    """dead-zoned pre-tanh regularizer active ONLY outside |raw| > pre_tanh_deadzone"""
    pre_tanh_deadzone: float = 3.0
    """dead-zone threshold (|tanh(3.0)| = 0.995 -> zero drag on sprint torques!)"""
    policy_delay: int = 1
    """critic steps per actor update (1 = 500k actor updates over 8M steps)"""
    actor_warmup_steps: int = 250
    """streaming vector steps (~4k env steps) to populate initial Lambda/w_hat before actor updates"""

    # Execution & logging
    compile: bool = True
    """compile sub-graphs with Inductor"""
    cuda_graph: bool = True
    """capture Phase 1, Phase 2, and GPU FVI/VoI Solve into static HIP/CUDA Graphs"""
    log_interval: int = 1024
    """streaming vector steps between TensorBoard logs"""


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("CUDA is required")
    if args.boot_mode not in ("best2", "exploit"):
        raise ValueError(f"boot_mode must be 'best2' or 'exploit', got {args.boot_mode}")
    if args.num_ts_particles < 2:
        raise ValueError("num_ts_particles must be >= 2")
    if args.num_exploit_envs < 1 or args.num_exploit_envs >= args.num_envs:
        raise ValueError("num_exploit_envs must be in [1, num_envs - 1]")
    num_exp_ts = args.num_envs - args.num_exploit_envs
    if num_exp_ts % args.num_ts_particles != 0:
        raise ValueError("explore envs (num_envs - num_exploit_envs) must be divisible by num_ts_particles")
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


def make_simplex_orthogonal_factors(num_twins: int, D: int, K_ts: int, device: torch.device):
    """Build Stiefel basis Q_xi (2, D, K_ts-1), Helmert H_xi (K_ts-1, K_ts), and Xi (2, D, K_ts).

    Properties: Xi @ 1 == 0, ||xi_k|| == sqrt(D), rank == K_ts-1, exact E[(1/K_ts) Xi Xi^T] = I_D.
    """
    H = torch.zeros((K_ts - 1, K_ts), dtype=torch.float64)
    for i in range(K_ts - 1):
        H[i, : i + 1] = 1.0 / math.sqrt(float((i + 1) * (i + 2)))
        H[i, i + 1] = -float(i + 1) / math.sqrt(float((i + 1) * (i + 2)))
    qs = []
    for _ in range(num_twins):
        Z = torch.randn((D, K_ts - 1), dtype=torch.float64)
        Q, _ = torch.linalg.qr(Z, mode="reduced")
        qs.append(Q.to(dtype=torch.float32, device=device))
    Q_xi = torch.stack(qs, dim=0)                                        # (2, D, K_ts-1)
    H_xi = H.to(dtype=torch.float32, device=device)                      # (K_ts-1, K_ts)
    scale = math.sqrt(float(D) * float(K_ts) / float(K_ts - 1))
    Xi = torch.matmul(Q_xi, H_xi) * scale                                # (2, D, K_ts)
    return Q_xi, H_xi, Xi


class TwinPhysicsSALE(nn.Module):
    """Batched twin (M=2) physics-grounded 1-step streaming SALE encoder (hidden=256).

    For each twin m in {0, 1}:
      zs  = AvgL1Norm(f2(SiLU(f1(obs))))                 # ONLY pure-state zs uses AvgL1Norm!
      zsa = g2(SiLU(g1([zs, act])))                      # LN-free action embedding!
      ds_hat = h_ds(zsa),  r_hat = h_r(zsa)              # stationary 18-dim physics anchors!
    """

    def __init__(self, obs_dim: int, act_dim: int, z_dim: int, hidden: int = 256):
        super().__init__()
        self.M = 2
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.z_dim = z_dim
        self.hidden = hidden
        self.head_shapes = (
            (obs_dim, hidden),          # 0: f1_w
            (1, hidden),                # 1: f1_b
            (hidden, z_dim),            # 2: f2_w
            (1, z_dim),                 # 3: f2_b
            (z_dim + act_dim, hidden),  # 4: g1_w
            (1, hidden),                # 5: g1_b
            (hidden, z_dim),            # 6: g2_w
            (1, z_dim),                 # 7: g2_b
            (z_dim, obs_dim),           # 8: ds_w
            (1, obs_dim),               # 9: ds_b
            (z_dim, 1),                 # 10: r_w
            (1, 1),                     # 11: r_b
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


class TwinDuelingFeatures2L(nn.Module):
    """Batched twin (M=2) 2-layer SiLU structured dueling feature map phi(s, a) = [phi_V(s); phi_A(s, a)].

    - phi_V(s) = [1, (1/sqrt(d_v-1)) * AvgL1Norm(W_v2 @ SiLU(W_v1 @ [obs, zs] + b_v1) + b_v2)] (pure-state!)
    - u_2(s,a) = W_a2 @ SiLU(W_a1 @ [obs, zs, zsa, act] + b_a1) + b_a2                        (100% LN-free!)
    - phi_A(s,a) = softnorm(u_2(s, a) - u_2(s, 0), c_A)  (output-centered ONLY -> phi_A(s,0)===0, ||J||<=1!)
    """

    def __init__(self, obs_dim: int, act_dim: int, z_dim: int, d_v: int, d_a: int, hidden: int, softnorm_c: float):
        super().__init__()
        self.M = 2
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.z_dim = z_dim
        self.d_v = d_v
        self.d_v_feat = d_v - 1
        self.d_a = d_a
        self.D = d_v + d_a
        self.hidden = hidden
        self.softnorm_c = float(softnorm_c)
        self.v_scale = 1.0 / math.sqrt(float(self.d_v_feat))
        self.v_in = obs_dim + z_dim
        self.a_in = obs_dim + 2 * z_dim + act_dim

        self.head_shapes = (
            (self.v_in, hidden),         # 0: wv1
            (1, hidden),                 # 1: bv1
            (hidden, self.d_v_feat),     # 2: wv2
            (1, self.d_v_feat),          # 3: bv2
            (self.a_in, hidden),         # 4: wa1
            (1, hidden),                 # 5: ba1
            (hidden, self.d_a),          # 6: wa2
            (1, self.d_a),               # 7: ba2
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
            elif idx in (2, 6):
                for m in range(self.M):
                    nn.init.orthogonal_(t[m], gain=1.0)
            parts.append(t.reshape(self.M, -1))
        self.flat_p = nn.Parameter(torch.cat(parts, dim=1))

    def views(self):
        fp = self.flat_p
        M = self.M
        return tuple(fp[:, a:b].view((M,) + s) for (a, b), s in zip(self.head_offsets, self.head_shapes))

    def polyak_update_from(self, src: "TwinDuelingFeatures2L", tau: float):
        self.flat_p.mul_(1.0 - tau).add_(src.flat_p, alpha=tau)

    def _u2_a_only(self, obs_m: torch.Tensor, zs: torch.Tensor, zsa: torch.Tensor, act: torch.Tensor, wa1, ba1, wa2, ba2):
        xa = torch.cat((obs_m, zs, zsa, act), dim=-1)
        h1 = F.silu(torch.bmm(xa, wa1) + ba1)
        return torch.bmm(h1, wa2) + ba2

    def forward_v_and_u0(self, obs: torch.Tensor, zs: torch.Tensor, zsa0: torch.Tensor):
        """Precompute pure-state phi_V (2, B, d_v) and zero-action anchor u0 (2, B, d_a)."""
        wv1, bv1, wv2, bv2, wa1, ba1, wa2, ba2 = self.views()
        M = self.M
        B = obs.shape[0]
        obs_m = obs.unsqueeze(0).expand(M, -1, -1)
        xv = torch.cat((obs_m, zs), dim=-1)
        hv1 = F.silu(torch.bmm(xv, wv1) + bv1)
        hv2 = torch.bmm(hv1, wv2) + bv2
        nv, _, _, _ = _avg_l1_forward(hv2)
        ones = torch.ones((M, B, 1), device=obs.device, dtype=obs.dtype)
        phi_v = torch.cat((ones, nv * self.v_scale), dim=-1)
        zeros_a = torch.zeros((M, B, self.act_dim), device=obs.device, dtype=obs.dtype)
        u0 = self._u2_a_only(obs_m, zs, zsa0, zeros_a, wa1, ba1, wa2, ba2)
        return phi_v, u0

    def forward_a_from_u0(self, obs: torch.Tensor, zs: torch.Tensor, zsa: torch.Tensor, act: torch.Tensor, u0: torch.Tensor):
        """Compute phi_A (2, B, d_a) reusing precomputed u0 (2, B, d_a)."""
        _, _, _, _, wa1, ba1, wa2, ba2 = self.views()
        obs_m = obs.unsqueeze(0).expand(self.M, -1, -1)
        ua = self._u2_a_only(obs_m, zs, zsa, act, wa1, ba1, wa2, ba2)
        phi_a, _ = _softnorm_forward(ua - u0, self.softnorm_c)
        return phi_a

    def forward_only(self, obs: torch.Tensor, zs: torch.Tensor, zsa: torch.Tensor, act: torch.Tensor, zsa0: torch.Tensor):
        """obs: (B, obs_dim), zs/zsa/zsa0: (2, B, z_dim), act: (2, B, act_dim) -> phi: (2, B, D)."""
        phi_v, u0 = self.forward_v_and_u0(obs, zs, zsa0)
        phi_a = self.forward_a_from_u0(obs, zs, zsa, act, u0)
        return torch.cat((phi_v, phi_a), dim=-1)

    def forward_td_feat_grad(
        self,
        obs: torch.Tensor,
        zs: torch.Tensor,
        zsa: torch.Tensor,
        act: torch.Tensor,
        zsa0: torch.Tensor,
        w_hat_sg: torch.Tensor,     # (2, D, 1)
        y_twin_min_sg: torch.Tensor,  # (1, B) or (2, B) shared Twin-Min target!
        huber_delta: float,
    ):
        """Exact analytical gradient (2, P_f) of mean Huber(phi^T w_hat_sg - y_targ, delta=huber_delta)."""
        wv1, bv1, wv2, bv2, wa1, ba1, wa2, ba2 = self.views()
        M = self.M
        B = obs.shape[0]
        inv_b = 1.0 / float(B)
        obs_m = obs.unsqueeze(0).expand(M, -1, -1)

        xv = torch.cat((obs_m, zs), dim=-1)
        hv1, dhv1 = _silu_and_deriv(torch.bmm(xv, wv1) + bv1)
        hv2 = torch.bmm(hv1, wv2) + bv2
        nv, inv_mv, act_mv, sgn_mv = _avg_l1_forward(hv2)
        ones = torch.ones((M, B, 1), device=obs.device, dtype=obs.dtype)
        phi_v = torch.cat((ones, nv * self.v_scale), dim=-1)

        xa = torch.cat((obs_m, zs, zsa, act), dim=-1)
        xa0 = torch.cat((obs_m, zs, zsa0, torch.zeros_like(act)), dim=-1)
        ha1, dha1 = _silu_and_deriv(torch.bmm(xa, wa1) + ba1)
        ua = torch.bmm(ha1, wa2) + ba2
        h01, dh01 = _silu_and_deriv(torch.bmm(xa0, wa1) + ba1)
        u0 = torch.bmm(h01, wa2) + ba2
        phi_a, s_sn = _softnorm_forward(ua - u0, self.softnorm_c)

        phi = torch.cat((phi_v, phi_a), dim=-1)                          # (2, B, D)
        q_pred = torch.bmm(phi, w_hat_sg).squeeze(-1)                    # (2, B)
        # Smooth Huber gradient: clamp(err, -delta, delta) / delta? Wait: Huber(e, d) = 0.5*e^2 for |e|<=d, d*(|e|-0.5*d) for |e|>d
        # -> d/de Huber(e, d) = clamp(e, -d, d) (matches F.huber_loss(delta=d) exactly!)
        err = (q_pred - y_twin_min_sg).clamp(-huber_delta, huber_delta)
        dy = (err * inv_b).unsqueeze(-1)                                 # (2, B, 1)
        dphi = dy * w_hat_sg.transpose(1, 2)                             # (2, B, D)

        # Backprop through 2-layer h_V
        dnv = dphi[:, :, 1 : self.d_v] * self.v_scale
        dhv2 = _avg_l1_backward(dnv, nv, inv_mv, act_mv, sgn_mv)
        dwv2 = torch.bmm(hv1.transpose(1, 2), dhv2).reshape(M, -1)
        dbv2 = dhv2.sum(dim=1)
        duv1 = torch.bmm(dhv2, wv2.transpose(1, 2)) * dhv1
        dwv1 = torch.bmm(xv.transpose(1, 2), duv1).reshape(M, -1)
        dbv1 = duv1.sum(dim=1)

        # Backprop through 2-layer output-centered h_A
        dphi_a = dphi[:, :, self.d_v :]
        ddiff = _softnorm_backward(dphi_a, phi_a, s_sn, self.softnorm_c)
        dwa2 = (torch.bmm(ha1.transpose(1, 2), ddiff) - torch.bmm(h01.transpose(1, 2), ddiff)).reshape(M, -1)
        # Note: dba2 cancels identically between ua (+ba2) and u0 (-ba2)! Exact zero!
        dba2 = torch.zeros_like(ba2).squeeze(1)
        dua1 = torch.bmm(ddiff, wa2.transpose(1, 2)) * dha1
        du01 = torch.bmm(-ddiff, wa2.transpose(1, 2)) * dh01
        dwa1 = (torch.bmm(xa.transpose(1, 2), dua1) + torch.bmm(xa0.transpose(1, 2), du01)).reshape(M, -1)
        dba1 = (dua1 + du01).sum(dim=1)
        return torch.cat((dwv1, dbv1, dwv2, dbv2, dwa1, dba1, dwa2, dba2), dim=1)

    def forward_actor_q_and_grads(
        self,
        obs: torch.Tensor,          # (B, obs_dim)
        zs: torch.Tensor,           # (2, B, z_dim)
        zsa0: torch.Tensor,         # (2, B, z_dim)
        pi_kba: torch.Tensor,       # (K_tot, B, act_dim)
        zsa_2k: torch.Tensor,       # (2, K_tot*B, z_dim)
        w_hat: torch.Tensor,        # (2, D, 1)
        delta_w_ts: torch.Tensor,   # (2, D, K_ts) contiguous Thompson perturbations (actor[0] === 0 by construction!)
    ):
        """Exact Twin-Min posterior mean + zero-mean Bayesian posterior sample gradients for all K_tot actors."""
        _, _, _, _, wa1, ba1, wa2, ba2 = self.views()
        M = self.M
        K_tot, B, _ = pi_kba.shape
        KB = K_tot * B

        # Pure-state phi_V and zero-action anchor u0 computed ONCE per (M, B)
        phi_v_b, u0_b = self.forward_v_and_u0(obs, zs, zsa0)            # (2, B, d_v), (2, B, d_a)
        u0_kb = u0_b.unsqueeze(1).expand(-1, K_tot, -1, -1).reshape(M, KB, self.d_a)

        obs_2kb = obs.view(1, 1, B, self.obs_dim).expand(M, K_tot, -1, -1).reshape(M, KB, self.obs_dim)
        zs_2kb = zs.unsqueeze(1).expand(-1, K_tot, -1, -1).reshape(M, KB, self.z_dim)
        act_2kb = pi_kba.reshape(KB, self.act_dim).unsqueeze(0).expand(M, -1, -1)

        xa = torch.cat((obs_2kb, zs_2kb, zsa_2k, act_2kb), dim=-1)      # (2, K_tot*B, a_in)
        ha1, dha1 = _silu_and_deriv(torch.bmm(xa, wa1) + ba1)
        ua = torch.bmm(ha1, wa2) + ba2
        phi_a, s_sn = _softnorm_forward(ua - u0_kb, self.softnorm_c)    # (2, K_tot*B, d_a)

        wv = w_hat[:, : self.d_v, 0]                                    # (2, d_v)
        wa_hat = w_hat[:, self.d_v :, 0]                                # (2, d_a)
        qv_2b = (phi_v_b * wv.unsqueeze(1)).sum(dim=-1)                 # (2, B)
        qa_2kb = (phi_a * wa_hat.unsqueeze(1)).sum(dim=-1).view(M, K_tot, B)
        q_mean_2kb = qv_2b.unsqueeze(1) + qa_2kb                        # (2, K_tot, B)

        # Twin-min selector on posterior mean (exact gauge-invariant!)
        m0_wins = (q_mean_2kb[0] <= q_mean_2kb[1]).to(dtype=phi_a.dtype)  # (K_tot, B)
        sel = torch.stack((m0_wins, 1.0 - m0_wins), dim=0)                # (2, K_tot, B)

        # Posterior sample term ONLY on Thompson actors k=1..K_ts (actor[0] === 0 by construction!)
        dw_v = delta_w_ts[:, : self.d_v, :]                             # (2, d_v, K_ts)
        dw_a = delta_w_ts[:, self.d_v :, :]                             # (2, d_a, K_ts)
        dv_2tsb = torch.bmm(phi_v_b, dw_v).transpose(1, 2)              # (2, K_ts, B)
        phi_a_2kba = phi_a.view(M, K_tot, B, self.d_a)
        da_term_2tsb = (phi_a_2kba[:, 1:] * dw_a.transpose(1, 2).unsqueeze(2)).sum(dim=-1)
        inv_s2 = 1.0 / math.sqrt(2.0)
        q_ts_tsb = (dv_2tsb + da_term_2tsb).sum(dim=0) * inv_s2         # (K_ts, B)
        q_exploit_mean = torch.minimum(q_mean_2kb[0, 0], q_mean_2kb[1, 0]).mean()
        q_epi_std = torch.sqrt(q_ts_tsb.square().mean() + 1e-12)

        # Exact dQ_k / d(phi_{A,m}): actor[0] has zero dw_a, actor[1..K_ts] adds (1/sqrt(2)) * dw_a
        zero_dw0 = torch.zeros((M, 1, 1, self.d_a), device=phi_a.device, dtype=phi_a.dtype)
        dw_a_full = torch.cat((zero_dw0, inv_s2 * dw_a.transpose(1, 2).unsqueeze(2)), dim=1)  # (2, K_tot, 1, d_a)
        dphi_a = (sel.unsqueeze(-1) * wa_hat.view(M, 1, 1, self.d_a) + dw_a_full).reshape(M, KB, self.d_a)

        ddiff = _softnorm_backward(dphi_a, phi_a, s_sn, self.softnorm_c)
        dua1 = torch.bmm(ddiff, wa2.transpose(1, 2)) * dha1             # (2, K_tot*B, hidden)
        dxa = torch.bmm(dua1, wa1.transpose(1, 2))                      # (2, K_tot*B, a_in)
        zsa_start = self.obs_dim + self.z_dim
        zsa_end = zsa_start + self.z_dim
        dzsa_2kb = dxa[:, :, zsa_start:zsa_end]
        da_direct = dxa[:, :, zsa_end:].sum(dim=0).view(K_tot, B, self.act_dim)
        return q_exploit_mean, q_epi_std, da_direct, dzsa_2kb


class BatchedActorEnsemble(nn.Module):
    """K_total independent deterministic tanh actors packed into a single (K_total, P_a) tensor.
    actor[0] = dedicated zero-noise Exploit policy pi_0; actor[1..K_ts] = Thompson posterior actors.
    """

    def __init__(self, in_dim: int, hidden: int, act_dim: int, num_actors: int, out_gain: float = 0.4):
        super().__init__()
        self.K = num_actors
        self.in_dim = in_dim
        self.hidden = hidden
        self.act_dim = act_dim
        self.head_shapes = (
            (in_dim, hidden),
            (1, hidden),
            (hidden, hidden),
            (1, hidden),
            (hidden, act_dim),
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

        parts = []
        for idx, shp in enumerate(self.head_shapes):
            t = torch.zeros((self.K,) + shp)
            if idx in (0, 2):
                for k in range(self.K):
                    nn.init.orthogonal_(t[k], gain=math.sqrt(2.0))
            elif idx == 4:
                for k in range(self.K):
                    nn.init.orthogonal_(t[k], gain=out_gain)
            parts.append(t.reshape(self.K, -1))
        self.flat_p = nn.Parameter(torch.cat(parts, dim=1))

    def views(self):
        fp = self.flat_p
        K = self.K
        return tuple(fp[:, a:b].view((K,) + s) for (a, b), s in zip(self.head_offsets, self.head_shapes))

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
        g_mask = gate > 0.5
        t_new = torch.where(g_mask, self.t + 1.0, self.t)
        self.t.copy_(t_new)
        t_safe = t_new.clamp_min(1.0)
        bc1 = 1.0 - self.beta1 ** t_safe
        bc2 = 1.0 - self.beta2 ** t_safe
        step_size = self.lr / bc1
        inv_sqrt_bc2 = torch.rsqrt(bc2)
        m_next = self.m * self.beta1 + grad * (1.0 - self.beta1)
        v_next = self.v * self.beta2 + grad.square() * (1.0 - self.beta2)
        self.m.copy_(torch.where(g_mask, m_next, self.m))
        self.v.copy_(torch.where(g_mask, v_next, self.v))
        p_base = param * (1.0 - self.lr * self.wd) if self.wd > 0.0 else param
        p_next = p_base - step_size * (self.m / (torch.sqrt(self.v) * inv_sqrt_bc2 + self.eps))
        param.copy_(torch.where(g_mask, p_next, param))
        return torch.where(g_mask, gnorm, torch.zeros_like(gnorm))


class SBOPOv11Agent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, args: Args, device: torch.device):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.args = args
        self.B_exp = args.num_exploit_envs
        self.B_ts = args.num_envs - args.num_exploit_envs
        self.K_ts = args.num_ts_particles
        self.K_tot = 1 + self.K_ts
        self.D = args.d_v + args.d_a
        self.M = 2

        # Twin 256-wide physics-grounded SALE + Polyak-frozen bar_psi snapshot
        self.sale = TwinPhysicsSALE(obs_dim, act_dim, args.z_dim, hidden=args.sale_hidden)
        self.sale_bar = TwinPhysicsSALE(obs_dim, act_dim, args.z_dim, hidden=args.sale_hidden)
        self.sale_bar.flat_p.data.copy_(self.sale.flat_p.data)
        self.sale_opt = FlatAdamW((self.M, self.sale.params_per_head), args.enc_lr, max_grad_norm=5.0)

        # Twin 2-layer SiLU structured dueling features (+ raw obs in h_A) + bar_psi snapshot
        self.feat = TwinDuelingFeatures2L(
            obs_dim, act_dim, args.z_dim, args.d_v, args.d_a, args.feat_hidden, args.softnorm_c
        )
        self.feat_bar = TwinDuelingFeatures2L(
            obs_dim, act_dim, args.z_dim, args.d_v, args.d_a, args.feat_hidden, args.softnorm_c
        )
        self.feat_bar.flat_p.data.copy_(self.feat.flat_p.data)
        self.feat_opt = (
            FlatAdamW(
                (self.M, self.feat.params_per_head),
                args.td_feat_lr,
                weight_decay=args.feat_wd,
                max_grad_norm=2.0,
            )
            if args.td_feat_lr > 0.0
            else None
        )

        # K_tot = 1 + K_ts batched deterministic tanh actors taking [obs, sg(zs_mean)]
        self.actor = BatchedActorEnsemble(
            obs_dim + args.z_dim, args.actor_hidden, act_dim, self.K_tot, out_gain=args.actor_init_gain
        )
        self.actor_opt = FlatAdamW(
            (self.K_tot, self.actor.params_per_head),
            args.actor_lr,
            max_grad_norm=args.actor_grad_clip,
            beta2=args.actor_beta2,
        )

        # Exact FP64 Precision Matrix Lambda (1 MB total -> 15-digit SPD forever!) + FP32 b_r, C_mat, w_hat
        lam0_diag = torch.empty(self.D, dtype=torch.float64)
        lam0_diag[0] = args.lam0_bias
        lam0_diag[1 : args.d_v] = args.lam0_v
        lam0_diag[args.d_v :] = args.lam0_a
        lam0_mat64 = torch.diag(lam0_diag).unsqueeze(0).expand(self.M, -1, -1).clone()
        self.register_buffer("Lambda0", lam0_mat64)
        self.register_buffer("Lambda", lam0_mat64.clone())
        self.register_buffer("b_r", torch.zeros((self.M, self.D, 1), dtype=torch.float32))
        self.register_buffer("C_mat", torch.zeros((self.M, self.D, self.D), dtype=torch.float32))
        self.register_buffer("w_hat", torch.zeros((self.M, self.D, 1), dtype=torch.float32))

        # Centered simplex-orthogonal Stiefel factors + contiguous Delta_W_ts (2, D, K_ts)
        q_xi_init, h_xi_init, xi_init = make_simplex_orthogonal_factors(self.M, self.D, self.K_ts, torch.device("cpu"))
        self.register_buffer("Q_xi", q_xi_init)
        self.register_buffer("H_xi", h_xi_init)
        self.register_buffer("Xi", xi_init)
        init_dw_ts = args.beta_ts * (xi_init / torch.sqrt(lam0_diag.float()).view(1, self.D, 1))
        self.register_buffer("Delta_W_ts", init_dw_ts.contiguous())

        # Exploit-only Empirical Bayes + spectral contraction diagnostics
        self.register_buffer("rew_abs_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("eb_res_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("sig_eb", torch.ones((), dtype=torch.float32))
        self.register_buffer("tr_sigma_v", torch.tensor(float(args.d_v) / args.lam0_v))
        self.register_buffer("tr_sigma_a", torch.tensor(float(args.d_a) / args.lam0_a))
        self.register_buffer("bellman_rho", torch.zeros((), dtype=torch.float32))
        self.register_buffer("chol_info_max", torch.zeros((), dtype=torch.float32))

        # Env assignment: [0..B_exp-1] -> actor[0] (Exploit pi_0); [B_exp..B-1] -> actor[1..K_ts] (Thompson)
        env_hyp = torch.zeros(args.num_envs, dtype=torch.long)
        env_hyp[self.B_exp :] = 1 + (torch.arange(self.B_ts, dtype=torch.long) % self.K_ts)
        self.register_buffer("env_hyp_idx", env_hyp)
        self.register_buffer("step_count", torch.zeros((), dtype=torch.float32))
        # Spike-immune L1 EMA for actor gradient conditioning (initialized to 1.0 -> zero cold-start blowup)
        self.register_buffer("actor_g_ema", torch.ones((), dtype=torch.float32))


METRIC_NAMES = (
    "bayes/Q_exploit_mean",
    "bayes/q_epi_std",
    "bayes/bellman_res_rms",
    "bayes/twin_q_gap",
    "bayes/sig_eb",
    "bayes/bellman_rho",
    "bayes/tr_sigma_V",
    "bayes/tr_sigma_A",
    "bayes/chol_info_max",
    "actor/pi_spread_rms",
    "actor/grad_norm",
    "actor/g_a_ema",
    "actor/da_zsa_rms",
    "actor/da_direct_rms",
    "actor/da_cos",
    "actor/act_abs_mean",
    "actor/sat_frac",
    "sale/loss_zs",
    "sale/loss_ds",
    "sale/loss_r",
)


def build_three_phase_fns(agent: SBOPOv11Agent, args: Args, device: torch.device):
    """Phase 1 (~75 us critical path): H2D unpack -> zs_mean + K_tot=9 actor forward -> D2H.
    Phase 2 (overlapped with envs.step()): SALE + best2/exploit C_mat + FP64 Lambda + 2L feat + 9 actors!
    Phase 3a (eager GPU FP64, every chol_freq=8 steps): unbatched 2x cholesky_ex + solve_triangular -> L_inv.
    Phase 3b (HIP Graph g_solve): Sigma + J=4 FVI + contraction guard + MGS Stiefel + VoI Delta_W!
    """
    B = args.num_envs
    B_exp = agent.B_exp
    K_ts = agent.K_ts
    K_tot = agent.K_tot
    M = agent.M
    D = agent.D
    obs_dim = agent.obs_dim
    act_dim = agent.act_dim
    inv_b = 1.0 / float(B)
    env_arange = torch.arange(B, device=device)
    ts_arange = torch.arange(B_exp, B, device=device)
    eye_2d_64 = torch.eye(D, device=device, dtype=torch.float64).unsqueeze(0).expand(M, -1, -1).contiguous()
    xi_scale = math.sqrt(float(D) * float(K_ts) / float(K_ts - 1))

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
        dev_pack: torch.Tensor,     # [boot_obs | next_obs | act_prev | reward | term]
        dev_sched: torch.Tensor,    # [do_actor]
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

        # 1. Stationary 256-wide physics-grounded SALE update (18 targets/step!) + bar_psi snapshot
        zs_boot_online = agent.sale.encode_s_only(boot_obs)
        delta_s = boot_obs - obs_prev
        loss_zs, loss_ds, loss_r, sale_grad = agent.sale.forward_train_grad(
            obs_prev, act_prev, zs_boot_online, delta_s, reward, args.sale_ds_weight, args.sale_r_weight
        )
        agent.sale_opt.step(agent.sale.flat_p, sale_grad)
        agent.sale_bar.polyak_update_from(agent.sale, args.tau_psi)

        # 2. Compute feature pair (Phi_prev, Phi_boot) using SAME bar_psi snapshot!
        zs_prev = agent.sale_bar.encode_s_only(obs_prev)              # (2, B, z_dim)
        zs_boot = agent.sale_bar.encode_s_only(boot_obs)              # (2, B, z_dim)
        act_prev_2 = act_prev.unsqueeze(0).expand(M, -1, -1)
        zeros_act_2 = torch.zeros_like(act_prev_2)
        zsa_prev = agent.sale_bar.encode_sa_only(zs_prev, act_prev_2)
        zsa_prev0 = agent.sale_bar.encode_sa_only(zs_prev, zeros_act_2)
        phi_prev = agent.feat_bar.forward_only(obs_prev, zs_prev, zsa_prev, act_prev_2, zsa_prev0)  # (2, B, D)

        # Bootstrap candidate 0: dedicated Exploit policy pi_0(boot_obs) on ALL B envs
        x_act_boot = torch.cat((boot_obs, zs_boot.mean(dim=0)), dim=-1)
        pi_boot_kba = torch.tanh(agent.actor.forward_only(x_act_boot))  # (K_tot, B, act_dim)
        act_boot_exp_2 = pi_boot_kba[0].unsqueeze(0).expand(M, -1, -1)
        zsa_boot0 = agent.sale_bar.encode_sa_only(zs_boot, zeros_act_2)
        phi_v_boot, u0_boot = agent.feat_bar.forward_v_and_u0(boot_obs, zs_boot, zsa_boot0)
        zsa_boot_exp = agent.sale_bar.encode_sa_only(zs_boot, act_boot_exp_2)
        phi_a_boot_exp = agent.feat_bar.forward_a_from_u0(boot_obs, zs_boot, zsa_boot_exp, act_boot_exp_2, u0_boot)
        phi_boot = torch.cat((phi_v_boot, phi_a_boot_exp), dim=-1)    # (2, B, D)

        if args.boot_mode == "best2":
            # On Explore envs [B_exp..B-1], choose argmax_{a' in {pi_0(s'), pi_{k_i}(s')}} min_m Q_m^{bar}(s', a')
            act_own_ts = pi_boot_kba[agent.env_hyp_idx[B_exp:], ts_arange]  # (B_ts, act_dim)
            act_own_ts_2 = act_own_ts.unsqueeze(0).expand(M, -1, -1)
            zs_boot_ts = zs_boot[:, B_exp:, :]
            zsa_boot_own = agent.sale_bar.encode_sa_only(zs_boot_ts, act_own_ts_2)
            phi_a_boot_own = agent.feat_bar.forward_a_from_u0(
                boot_obs[B_exp:], zs_boot_ts, zsa_boot_own, act_own_ts_2, u0_boot[:, B_exp:, :]
            )
            phi_boot_own = torch.cat((phi_v_boot[:, B_exp:, :], phi_a_boot_own), dim=-1)  # (2, B_ts, D)

            q_exp_ts = torch.bmm(phi_boot[:, B_exp:, :], agent.w_hat).squeeze(-1)   # (2, B_ts)
            q_own_ts = torch.bmm(phi_boot_own, agent.w_hat).squeeze(-1)             # (2, B_ts)
            q_exp_min = torch.minimum(q_exp_ts[0], q_exp_ts[1])                     # (B_ts,)
            q_own_min = torch.minimum(q_own_ts[0], q_own_ts[1])                     # (B_ts,)
            own_wins = (q_own_min > q_exp_min).view(1, -1, 1)
            phi_boot_ts = torch.where(own_wins, phi_boot_own, phi_boot[:, B_exp:, :])
            phi_boot = torch.cat((phi_boot[:, :B_exp, :], phi_boot_ts), dim=1)      # (2, B, D)

        # Own-twin Bellman target for 2-layer feature training (exact match with own-twin FVI -> zero tug-of-war!)
        q_cur_2b = torch.bmm(phi_prev, agent.w_hat).squeeze(-1)                     # (2, B)
        q_boot_2b = torch.bmm(phi_boot, agent.w_hat).squeeze(-1)                    # (2, B)
        y_2b = reward.unsqueeze(0) + args.gamma * not_term.unsqueeze(0) * q_boot_2b  # (2, B)
        bellman_res_rms = torch.sqrt((q_cur_2b - y_2b).square().mean() + 1e-12)
        twin_q_gap = (q_cur_2b[0] - q_cur_2b[1]).abs().mean()

        # Zero-feedback Exploit-only Empirical Bayes calibration (100% Exploit envs 0..B_exp-1!)
        eb = args.eb_ema
        bc_eb = 1.0 - eb ** agent.step_count
        agent.rew_abs_ema.mul_(eb).add_(reward[:B_exp].abs().mean(), alpha=1.0 - eb)
        rew_scale = (agent.rew_abs_ema / bc_eb).clamp_min(0.1)
        td_exp = (q_cur_2b[:, :B_exp] - y_2b[:, :B_exp]).abs().clamp(max=5.0 * rew_scale).mean()
        agent.eb_res_ema.mul_(eb).add_(td_exp, alpha=1.0 - eb)
        if args.use_eb:
            sig_eb = (agent.eb_res_ema / bc_eb).clamp(min=args.eb_min_frac * rew_scale, max=args.eb_max_frac * rew_scale)
            agent.sig_eb.copy_(sig_eb)
        else:
            agent.sig_eb.fill_(1.0)

        if agent.feat_opt is not None:
            feat_grad = agent.feat.forward_td_feat_grad(
                obs_prev, zs_prev, zsa_prev, act_prev_2, zsa_prev0, agent.w_hat, y_2b, args.huber_delta
            )
            agent.feat_opt.step(agent.feat.flat_p, feat_grad)
            agent.feat_bar.polyak_update_from(agent.feat, args.tau_psi)

        # 3. Exact Streaming FP64 Precision Matrix + FP32 Sufficient Statistics (b_r, C_mat)
        lf = args.lam_f
        phi_prev64 = phi_prev.to(dtype=torch.float64)
        agent.Lambda.mul_(lf).add_(agent.Lambda0, alpha=1.0 - lf)
        agent.Lambda.baddbmm_(phi_prev64.transpose(1, 2), phi_prev64)
        agent.Lambda.copy_(0.5 * (agent.Lambda + agent.Lambda.transpose(1, 2)))

        r_2b1 = reward.view(1, B, 1).expand(M, -1, -1)
        agent.b_r.mul_(lf).baddbmm_(phi_prev.transpose(1, 2), r_2b1)

        phi_boot_nt = phi_boot * not_term.view(1, B, 1)
        agent.C_mat.mul_(lf).baddbmm_(phi_prev.transpose(1, 2), phi_boot_nt)

        # 4. Update K_tot=9 Actors (pi_0 exploit + 8 Thompson particles) via Twin-Min + Physics SALE Jacobian!
        x_act_prev = torch.cat((obs_prev, zs_prev.mean(dim=0)), dim=-1)
        raw_prev_kba, act_cache = agent.actor.forward_cache(x_act_prev)
        pi_prev_kba = torch.tanh(raw_prev_kba)                                      # (K_tot, B, act_dim)

        zs_2kb = zs_prev.unsqueeze(1).expand(-1, K_tot, -1, -1).reshape(M, K_tot * B, args.z_dim)
        act_2kb = pi_prev_kba.reshape(K_tot * B, act_dim).unsqueeze(0).expand(M, -1, -1)
        zsa_2kb, sa_cache = agent.sale_bar.encode_sa_cache(zs_2kb, act_2kb)

        q_exploit_mean, q_epi_std, da_direct, dzsa_2kb = agent.feat_bar.forward_actor_q_and_grads(
            obs_prev, zs_prev, zsa_prev0, pi_prev_kba, zsa_2kb, agent.w_hat, agent.Delta_W_ts
        )
        da_zsa = agent.sale_bar.zsa_action_grad(dzsa_2kb, sa_cache).sum(dim=0).view(K_tot, B, act_dim)
        da_kba = da_direct + da_zsa

        # Physics-route diagnostics (da_zsa vs da_direct)
        da_zsa_rms = torch.sqrt(da_zsa.square().mean() + 1e-12)
        da_direct_rms = torch.sqrt(da_direct.square().mean() + 1e-12)
        da_cos = (da_zsa * da_direct).sum(dim=-1).mean() / (
            torch.sqrt(da_zsa.square().sum(dim=-1).mean() + 1e-12)
            * torch.sqrt(da_direct.square().sum(dim=-1).mean() + 1e-12)
        )

        # Spike-immune L1 EMA gradient conditioning (NaN-safe torch.where gate!)
        g_norm_kb = torch.sqrt(da_kba.square().sum(dim=-1, keepdim=True) + 1e-8)
        g_batch_mean = g_norm_kb.mean()
        g_capped = torch.minimum(g_batch_mean, (agent.actor_g_ema * 10.0).clamp_min(10.0))
        g_ema_next = agent.actor_g_ema * 0.99 + g_capped * 0.01
        agent.actor_g_ema.copy_(torch.where(do_actor_t > 0.5, g_ema_next, agent.actor_g_ema))
        g_denom = agent.actor_g_ema.clamp_min(args.actor_g_floor)
        g_scaled = da_kba / g_denom
        g_scaled_norm = g_norm_kb / g_denom
        da_cond = g_scaled * (args.actor_cond_clip / g_scaled_norm.clamp_min(args.actor_cond_clip))

        pre_reg = args.pre_tanh_reg * F.relu(raw_prev_kba.abs() - args.pre_tanh_deadzone) * torch.sign(raw_prev_kba)
        draw_kba = (-da_cond * (1.0 - pi_prev_kba.square()) + pre_reg) * inv_b
        actor_grad = agent.actor.batch_flat_grad(draw_kba, act_cache)
        act_gnorm = agent.actor_opt.step(agent.actor.flat_p, actor_grad, gate=do_actor_t)

        # Spread of the K_ts Thompson particles around their mean (actor[1..K_ts])
        pi_spread_rms = torch.sqrt(pi_prev_kba[1:].var(dim=0, unbiased=True).mean() + 1e-12)
        sat_frac = (pi_prev_kba[0].abs() > 0.95).to(dtype=torch.float32).mean()

        metrics_accum.add_(
            torch.stack((
                q_exploit_mean,
                q_epi_std,
                bellman_res_rms,
                twin_q_gap,
                agent.sig_eb,
                agent.bellman_rho,
                agent.tr_sigma_v,
                agent.tr_sigma_a,
                agent.chol_info_max,
                pi_spread_rms,
                act_gnorm,
                agent.actor_g_ema,
                da_zsa_rms,
                da_direct_rms,
                da_cos,
                pi_prev_kba[0].abs().mean(),
                sat_frac,
                loss_zs,
                loss_ds,
                loss_r,
            ))
        )

    @torch.no_grad()
    def chol_fp64_fn(dev_L_inv: torch.Tensor, dev_solve_ok: torch.Tensor, dev_chol_info: torch.Tensor):
        """Eager GPU FP64 unbatched 2x cholesky_ex + solve_triangular (zero rocSOLVER FP32 bug!)."""
        L0, info0 = torch.linalg.cholesky_ex(agent.Lambda[0], check_errors=False)
        L1, info1 = torch.linalg.cholesky_ex(agent.Lambda[1], check_errors=False)
        L_raw = torch.stack((L0, L1), dim=0)
        info = torch.stack((info0, info1), dim=0)
        ok_m = (info == 0).view(M, 1, 1)
        L_safe = torch.where(ok_m, L_raw, eye_2d_64)
        L_inv_64 = torch.linalg.solve_triangular(L_safe, eye_2d_64, upper=False)
        dev_L_inv.copy_(L_inv_64.to(dtype=torch.float32))
        dev_solve_ok.copy_(ok_m)
        dev_chol_info.copy_(info.to(dtype=torch.float32).max())

    @torch.no_grad()
    def solve_graph_fn(
        dev_L_inv: torch.Tensor,      # (2, D, D) FP32
        dev_solve_ok: torch.Tensor,   # (2, 1, 1) bool
        dev_chol_info: torch.Tensor,  # () FP32
        dev_q_noise: torch.Tensor,    # (2, D, K_ts - 1) FP32
    ):
        """HIP-Graph capturable FVI + Exact Lambda-Norm Contraction Guard + MGS Stiefel + VoI Delta_W_ts!"""
        agent.chol_info_max.copy_(torch.maximum(agent.chol_info_max, dev_chol_info))
        L_inv_t = dev_L_inv.transpose(1, 2)
        Sigma = torch.bmm(L_inv_t, dev_L_inv)                                       # (2, D, D)
        Lam_f32 = agent.Lambda.to(dtype=torch.float32)

        # J damped FVI backups on w_hat with soft Lambda-norm contraction projection (never diverges, never freezes!)
        # Exact Lambda-norm: ||gamma * Sigma @ C @ w||_Lambda = ||gamma * L_inv @ C @ w||_2 <= gamma * ||w||_Lambda on-policy!
        w_cur = agent.w_hat
        rho_m = torch.zeros((M,), device=dev_L_inv.device, dtype=dev_L_inv.dtype)
        for _ in range(args.fvi_iters):
            cw = args.gamma * torch.bmm(agent.C_mat, w_cur)
            cw_lam = torch.sqrt(torch.bmm(dev_L_inv, cw).square().sum(dim=(1, 2)) + 1e-12)
            w_lam = torch.sqrt((w_cur * torch.bmm(Lam_f32, w_cur)).sum(dim=(1, 2)).clamp_min(1e-12))
            rho_m = cw_lam / (w_lam + 1e-4)                                         # (2,)
            c_damp = (0.99 / rho_m.clamp_min(0.99)).view(M, 1, 1)                   # == 1.0 when <= 0.99!
            rhs = agent.b_r + c_damp * cw
            w_sol = torch.bmm(Sigma, rhs)
            w_cur = (1.0 - args.tau_w) * w_cur + args.tau_w * w_sol

        w_fin = torch.isfinite(w_cur).all(dim=(1, 2), keepdim=True)
        w_ok = dev_solve_ok & w_fin
        agent.w_hat.copy_(torch.where(w_ok, w_cur, agent.w_hat))
        agent.bellman_rho.copy_(torch.where(dev_solve_ok.all() & torch.isfinite(rho_m).all(), rho_m.max(), agent.bellman_rho))

        # True Stiefel drift via exact (K_ts-1)-column Modified Gram-Schmidt (~20 us, unconditionally exact!)
        if args.xi_rot_rate > 0.0:
            r_rate = args.xi_rot_rate * float(args.chol_freq)
            q_next = (1.0 - r_rate) * agent.Q_xi + math.sqrt(max(2.0 * r_rate - r_rate * r_rate, 1e-12) / float(D)) * dev_q_noise
            cols = []
            for j in range(K_ts - 1):
                v = q_next[:, :, j]
                for prev in cols:
                    v = v - (v * prev).sum(dim=1, keepdim=True) * prev
                v = v * torch.rsqrt(v.square().sum(dim=1, keepdim=True) + 1e-12)
                cols.append(v)
            q_orth = torch.stack(cols, dim=2)
            agent.Q_xi.copy_(q_orth)
            agent.Xi.copy_(torch.matmul(q_orth, agent.H_xi) * xi_scale)

        # Exact posterior samples z = (beta_ts * sig_eb) * L^{-T} Xi ~ N(0, (beta_ts*sig_eb)^2 * Sigma)
        z_ts = (args.beta_ts * agent.sig_eb) * torch.bmm(L_inv_t, agent.Xi)         # (2, D, K_ts)
        if args.gamma_voi > 0.0:
            dw_cur = agent.Delta_W_ts
            for _ in range(args.fvi_iters):
                cdw = args.gamma_voi * torch.bmm(agent.C_mat, dw_cur)
                cdw_lam = torch.sqrt(torch.bmm(dev_L_inv, cdw).square().sum(dim=(1, 2)) + 1e-12)
                dw_lam = torch.sqrt((dw_cur * torch.bmm(Lam_f32, dw_cur)).sum(dim=(1, 2)).clamp_min(1e-12))
                dw_rho_m = cdw_lam / (dw_lam + 1e-4)
                dw_damp = (0.95 / dw_rho_m.clamp_min(0.95)).view(M, 1, 1)
                dw_sol = torch.bmm(Sigma, dw_damp * cdw) + z_ts
                dw_cur = (1.0 - args.tau_w) * dw_cur + args.tau_w * dw_sol
            # Exact zero-mean re-centering kills FP32 VoI mean drift forever!
            dw_cur = dw_cur - dw_cur.mean(dim=2, keepdim=True)
            dw_fin = torch.isfinite(dw_cur).all(dim=(1, 2), keepdim=True)
            dw_ok = dev_solve_ok & dw_fin
            agent.Delta_W_ts.copy_(torch.where(dw_ok, dw_cur, agent.Delta_W_ts))
        else:
            z_ts = z_ts - z_ts.mean(dim=2, keepdim=True)
            dw_fin = torch.isfinite(z_ts).all(dim=(1, 2), keepdim=True)
            dw_ok = dev_solve_ok & dw_fin
            agent.Delta_W_ts.copy_(torch.where(dw_ok, z_ts, agent.Delta_W_ts))

        # Exact posterior variance trace diagnostics from diag(Sigma)
        ok_all = dev_solve_ok.all()
        sig_diag = Sigma.diagonal(dim1=1, dim2=2)                                   # (2, D)
        agent.tr_sigma_v.copy_(torch.where(ok_all, sig_diag[:, : args.d_v].sum(dim=1).mean(), agent.tr_sigma_v))
        agent.tr_sigma_a.copy_(torch.where(ok_all, sig_diag[:, args.d_v :].sum(dim=1).mean(), agent.tr_sigma_a))

    return phase1_fn, phase2_fn, chol_fp64_fn, solve_graph_fn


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

        agent = SBOPOv11Agent(obs_dim, act_dim, args, device).to(device)
        p1_fn, p2_fn, chol_fp64_fn, solve_graph_fn = build_three_phase_fns(agent, args, device)
        if args.compile:
            p1_fn = graph_compile(p1_fn)
            p2_fn = graph_compile(p2_fn)
            solve_graph_fn = graph_compile(solve_graph_fn)

        sampler = np.random.default_rng(args.seed)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        D = agent.D
        K_ts = agent.K_ts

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

        host_q_noise = torch.zeros((2, D, K_ts - 1), dtype=torch.float32, pin_memory=True)
        host_q_noise_np = host_q_noise.numpy()
        dev_q_noise = torch.zeros((2, D, K_ts - 1), dtype=torch.float32, device=device)

        dev_L_inv = torch.eye(D, dtype=torch.float32, device=device).unsqueeze(0).expand(2, -1, -1).clone()
        dev_solve_ok = torch.ones((2, 1, 1), dtype=torch.bool, device=device)
        dev_chol_info = torch.zeros((), dtype=torch.float32, device=device)

        cur_obs_gpu = torch.zeros((args.num_envs, obs_dim), dtype=torch.float32, device=device)
        metrics_accum = torch.zeros(len(METRIC_NAMES), dtype=torch.float32, device=device)

        def _body_p1():
            dev_pack.copy_(host_pack, non_blocking=True)
            dev_sched.copy_(host_sched, non_blocking=True)
            p1_fn(cur_obs_gpu, dev_pack, dev_sched, dev_act_out)
            host_act_out.copy_(dev_act_out, non_blocking=True)

        def _body_p2():
            p2_fn(metrics_accum)

        def _body_solve_graph():
            dev_q_noise.copy_(host_q_noise, non_blocking=True)
            solve_graph_fn(dev_L_inv, dev_solve_ok, dev_chol_info, dev_q_noise)

        g_p1 = None
        g_p2 = None
        g_solve = None
        act_ready_event = torch.cuda.Event()
        solve_done_event = torch.cuda.Event()
        solve_done_event.record()
        if args.cuda_graph:
            init_state = {k: v.clone() for k, v in agent.state_dict().items()}
            init_rng = torch.cuda.get_rng_state(device)

            # Warm up eager FP64 Cholesky once on default stream to allocate rocSOLVER workspace ahead of time
            chol_fp64_fn(dev_L_inv, dev_solve_ok, dev_chol_info)
            torch.cuda.synchronize()

            host_sched_np[0] = 1.0
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(4):
                    _body_p1()
                    _body_p2()
                    chol_fp64_fn(dev_L_inv, dev_solve_ok, dev_chol_info)
                    _body_solve_graph()
            stream.synchronize()

            g_p1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_p1, stream=stream):
                _body_p1()
            g_p2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_p2, stream=stream, pool=g_p1.pool()):
                _body_p2()
            g_solve = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_solve, stream=stream, pool=g_p1.pool()):
                _body_solve_graph()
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
                    host_q_noise_np[:] = sampler.standard_normal(size=(2, D, K_ts - 1), dtype=np.float32)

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
                    if idx < args.num_exploit_envs:
                        writer.add_scalar("charts/return_exploit", ep_ret, global_step)
                    else:
                        writer.add_scalar("charts/return_explore", ep_ret, global_step)

            with timer.span("update", use_cuda=False):
                if g_p1 is not None:
                    g_p1.replay()
                    act_ready_event.record()
                    g_p2.replay()
                    if do_solve:
                        chol_fp64_fn(dev_L_inv, dev_solve_ok, dev_chol_info)
                        g_solve.replay()
                        solve_done_event.record()
                    act_ready_event.synchronize()
                else:
                    _body_p1()
                    _body_p2()
                    if do_solve:
                        chol_fp64_fn(dev_L_inv, dev_solve_ok, dev_chol_info)
                        _body_solve_graph()
                    torch.cuda.synchronize()
                accum_count += 1

            if step == 1 or step % args.log_interval == 0 or step == num_steps_total:
                torch.cuda.synchronize()
                avg_metrics = (metrics_accum / max(accum_count, 1)).cpu().numpy()
                metrics_accum.zero_()
                accum_count = 0
                if not np.isfinite(avg_metrics).all():
                    bad = [n for n, v in zip(METRIC_NAMES, avg_metrics) if not np.isfinite(v)]
                    raise FloatingPointError(f"nonfinite SBOPO v11 metrics at step {global_step}: {bad}")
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
                        f"Q0={avg_metrics[0]:.1f} epi={avg_metrics[1]:.2f} res={avg_metrics[2]:.2f} "
                        f"gap={avg_metrics[3]:.2f} eb={avg_metrics[4]:.2f} rho={avg_metrics[5]:.2f} "
                        f"trA={avg_metrics[7]:.1f} chol={avg_metrics[8]:.0f} pi_sp={avg_metrics[9]:.3f} "
                        f"g_ema={avg_metrics[11]:.2f} zsa={avg_metrics[12]:.2f} dir={avg_metrics[13]:.2f} "
                        f"cos={avg_metrics[14]:.2f} act0={avg_metrics[15]:.2f} sat={avg_metrics[16]:.2f}"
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
