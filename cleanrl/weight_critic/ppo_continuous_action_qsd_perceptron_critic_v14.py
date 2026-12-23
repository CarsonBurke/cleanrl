# QSD Bayesian Per-Weight Readout v14:
# Nullspace-Safe Block-Scalar CG + Decoupled Self-Braking tp_damp + QR-Orthogonal Posterior Frame +
# Sigma0-Invariant Epistemic Prior + Optional Erf Squash & Dead-Neuron-Proof Activity-Normalized theta_r.
#
# Five red-team-verified root fixes over v13 (which hit 17,006 det / 17,053 noisy@0.5x at 6M and 17,071 live
# at 7.945M, tying v7_aw256's Avg-all=15,115 before a noisy-rollout trip at 7.95M):
# 1. Nullspace-Safe Block-Scalar-Preconditioned CG (replaces K-FAC A_2^-1 and F_d^-1 Cholesky inversion):
#    - At H=256, A_2 = E[[h1, zs, 1][h1, zs, 1]^T] has 295/513 eigs < 1e-4. K-FAC inverted A_2 on iter 1,
#      driving 55x-61x W2_h/W2_z cancellation, 1.30x OOD KL overshoot, dist_bef spikes (20-52), and 88%
#      held-out overfit. Analytical block-scalar preconditioning balances W1/W2/M0/Delta/tp/tr while letting
#      CG Krylov naturally regularize A_2 and F_d nullspaces (+3.6x held-out Q-gain, 46x less cancellation,
#      12x less Delta nullspace leakage, zero Cholesky builds).
# 2. Decoupled Self-Braking tp_damp (`tp_damp=2e-5` default vs v13's `d_var=1e-3`):
#    - Under prec_linear (v = (v0/nu)*S), d_var=1e-3 killed 88%-99.2% of theta_p's natural gradient once
#      nu > 50, freezing v_sd at 0.055-0.060 (+337..+685 noise tax and 3.23% late trips). Calibrated power-law
#      ODE sigma0(t) ~ t^(-1/5) puts tp_damp=2e-5 right on the v7_aw256-equivalent H=256 braking knee
#      (nu_brake=158): no early collapse (<500k), smooth late sharpening to v_sd=0.025-0.027 (astd ~ 0.015).
# 3. High-SNR QR-Orthogonal Posterior z Frame (`actor_indexed_pairs=4`, `actor_mean_pairs=2`, 20 passes) +
#    Unstarved Sigma0-Invariant Delta Exploration (`delta_rel_damp=0.05`, `delta_beh_kl_coef_ref=0.010`):
#    - Haar-orthogonal z pairs lift Delta grad MC cosine from 0.12-0.76 to 0.90-0.94. Scaling the epistemic
#      KL prior linearly with sigma0_j / damp_ref_sigma fixes v13's O(sigma0^2) beh_kl collapse and holds
#      beh_kl in 2.5-5.0 across 1M-8M.
# 4. Optional `squash="erf"` (2.3x-3.3x higher boundary natural-gradient mobility on saturated joints) &
#    width-decoupled `trunk_width_scale`.
# 5. Optional Dead-Neuron-Proof Activity-Normalized Bounded Per-Weight Precision (`--no-freeze-theta-r`):
#    - q_k(s) = (h2_k^2 + delta_e) / (ema_k + delta_e) has E[q_k] = 1.000 identically for every unit (even
#      dead units; ||mean_cheat||/||g_cent|| = 0.0000, corr(kurt) = -0.18) while remaining 100% fixed
#      per-weight variances w_{jk} during rollout, with bounded logits gamma*tanh(tr) (gamma=log(3)).
#
# Hypothesis: eliminating K-FAC A_2 overfitting, theta_p paralysis, and Delta MC/damping starvation lifts
# 100% pure weight-sampled HalfCheetah-v4 cleanly past the 17,254 Beta SOTA into 17.6k-18.5k+ live & det.
import copy
import hashlib
import math
import os
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v3 import (
    ActivationSALEEncoder,
    TrackingPooledObsNorm,
    compute_mc_returns_np,
    make_training_env,
    raw_transition_observations,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import (
    PackedEnsembleCriticV6,
    exact_fp32_matmul,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v8 import (
    SimpleRecencyLAPBufferV8,
    exact_behavior_kl_from_mean_fp64,
    exact_joint_sphere_kl_fp64,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v9 import (
    PureSALECriticTrainerV9,
    squash_torch,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v12 import (
    BayesianZsReadoutRolloutEngineV12,
    _exact_var_kl_fp64,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v13 import (
    Args as V13Args,
    BayesianZsReadoutLayoutV13,
    ExactQSDHindsightTrustV13,
)

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
ERF_SCALE = math.sqrt(math.pi) * 0.5


@dataclass
class Args(V13Args):
    exp_name: str = os.path.basename(__file__)[:-3]
    # v14 solver & damping defaults (Block-Scalar CG + decoupled self-braking tp_damp + sigma0-invariant Delta)
    pcg_iters: int = 100
    """Block-Scalar CG iteration cap (zero Cholesky overhead; Krylov regularizes A_2 and F_d nullspaces)"""
    zs_distill_cg_iterations: int = 40
    """Block-Scalar CG iterations per GN distillation step (13x less cancelling W2 churn than K-FAC)"""
    tp_damp: float = 2e-5
    """decoupled self-braking damping on scalar theta_p (nu_brake=158 -> smooth v_sd=0.025-0.027 by 6M-8M)"""
    trunk_width_scale: float = 1.0
    """multiplier on d_trunk = mean(d_m0_vec) * trunk_width_scale (e.g. 1.0 or sqrt(64/H)=0.5 at H=256)"""
    delta_rel_damp: float = 0.05
    """mild relative Delta damping (safe without F_d Cholesky inversion; avoids v13's 88% eigenvalue crush)"""
    delta_beh_kl_coef_ref: float = 0.010
    """sigma0-scaled epistemic prior ref: eff_coef_j = ref * (sigma0_j / damp_ref_sigma) -> O(1) invariant beh_kl"""
    # High-SNR QR-orthogonal posterior z frame (2*2 + 4*4 = 20 critic passes, matching v7_aw256)
    actor_mean_pairs: int = 2
    """antithetic pairs on mean Qbar head (4 critic passes)"""
    actor_indexed_pairs: int = 4
    """Haar-orthogonal z pairs per state on indexed Q_z head (16 critic passes; lifts Delta MC cos to 0.90-0.94)"""
    qr_orthogonal_z: bool = True
    """use Haar-uniform QR-orthogonal z frames across actor_indexed_pairs"""
    # Optional Dead-Neuron-Proof Activity-Normalized Bounded theta_r (active when --no-freeze-theta-r)
    activity_norm_q: bool = True
    """use q_k = (h2_k^2 + eps) / (ema_k + eps) so E[q_k]=1 for every unit (even dead units) when theta_r active"""
    activity_norm_eps: float = 0.05
    """bias-floor shift delta_e inside q_k = (h2_k^2 + delta_e)/(ema_k + delta_e)"""
    activity_ema_decay: float = 0.90
    """post-update EMA decay for per-unit E[h2_k^2] tracking"""
    theta_r_gamma: float = 1.0986122886681098
    """log(3): bounded logits u_r = gamma*tanh(tr) cap per-weight variance ratio at 9x (<=0 for unbounded)"""
    tr_rel_damp: float = 0.10
    """relative per-joint damping on unfrozen theta_r: d_tr_j = max(1e-8, tr_rel_damp * mean_diag(F_rr[j]))"""
    # Relaxed HindsightTrust outlier thresholds (less upward bias on kf_A once K-FAC overfitting is gone)
    hindsight_min_g_se: float = 1.0
    """require g_hat_step > hindsight_min_g_se * sem_step before recording a HindsightTrust probe"""
    hindsight_z_max: float = 8.0
    """reject |z1| or |z2| outliers from Kalman EM; halve eps if z1 < -z_max"""


class BayesianZsReadoutLayoutV14(BayesianZsReadoutLayoutV13):
    """Width-invariant init; initializes theta_r uniformly when unfrozen with activity-normalized q."""

    def init_phi(self, args: Args, device: torch.device) -> torch.Tensor:
        phi = super().init_phi(args, device)
        if (not args.freeze_theta_r) and args.activity_norm_q:
            # Uniform theta_r = 0 so all H+1 weights share identical F_rr scale (rho_min + delta_e give bias floor)
            phi[self.tr_sl].zero_()
        return phi


class BayesianZsReadoutAgentV14(nn.Module):
    """Width-General Pure Weight-Sampled ZsActor + Activity-Normalized Bounded Per-Weight Variances + K=8 QSD Critic."""

    def __init__(self, envs, args: Args, device: torch.device):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("BayesianZsReadoutAgentV14 requires a Box action space")
        low = np.asarray(space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(space.high, dtype=np.float32).reshape(-1)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("action bounds must be finite and strictly ordered")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.state_dim = int(np.prod(envs.single_observation_space.shape))
        self.zs_dim = int(args.zs_dim)
        self.ensemble_heads = int(args.ensemble_heads)
        self.indexed = bool(args.indexed)
        self.squash = args.squash
        self.var_mode = args.var_mode
        self.init_v0 = float(args.init_v0)
        self.init_s0 = float(args.init_s0)
        self.rho_min = float(args.rho_min)
        self.e_feat = float(args.e_feat)
        self.use_activity_norm = bool((not args.freeze_theta_r) and args.activity_norm_q)
        self.activity_norm_eps = float(args.activity_norm_eps)
        self.theta_r_gamma = 0.0 if args.freeze_theta_r else float(args.theta_r_gamma)

        self.layout = BayesianZsReadoutLayoutV14(
            self.state_dim,
            args.actor_hidden_dim,
            self.zs_dim,
            self.action_dim,
            self.ensemble_heads,
            self.indexed,
            device,
        )

        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_mid", 0.5 * (self.action_low + self.action_high))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))
        e_vec = torch.full((args.actor_hidden_dim + 1,), self.e_feat, dtype=torch.float32, device=device)
        e_vec[-1] = 1.0
        self.register_buffer("e_vec", e_vec)
        self.register_buffer("inv_e_vec", 1.0 / e_vec)
        self.register_buffer("ema_h2_sq", torch.full((args.actor_hidden_dim,), self.e_feat, dtype=torch.float32, device=device))
        self.register_buffer("phi", self.layout.init_phi(args, device))

        self.encoder = ActivationSALEEncoder(
            self.state_dim, self.action_dim, self.action_dim, args.zs_dim, args.hidden_dim
        ).to(device)
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)
        self.actor_encoder = copy.deepcopy(self.encoder).requires_grad_(False)

        self.critic = PackedEnsembleCriticV6(
            args.ensemble_heads,
            self.state_dim,
            self.action_dim,
            args.zs_dim,
            args.hidden_dim,
            args.prior_coef,
            args.prior_width,
            args.seed,
        ).to(device)
        self.critic.td_ms.zero_()
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)

    def _alpha_and_jac(self, tr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.theta_r_gamma > 0.0:
            th = torch.tanh(tr)
            u_r = self.theta_r_gamma * th
            g_r = self.theta_r_gamma * (1.0 - th.square())
        else:
            u_r = tr
            g_r = torch.ones_like(tr)
        alpha = torch.softmax(u_r, dim=-1)
        return alpha, g_r

    def _feature_inv_denom(self) -> torch.Tensor:
        if self.use_activity_norm:
            return 1.0 / (self.ema_h2_sq + self.activity_norm_eps)
        return self.inv_e_vec[:-1]

    def variance_weights(self, tp: torch.Tensor, tr: torch.Tensor):
        p = 1.0 + F.softplus(tp)
        sig_p = torch.sigmoid(tp)
        if self.var_mode == "prec_linear":
            sigma0_sq_1d = self.init_v0 / p
            sigma0 = sigma0_sq_1d.sqrt()
        else:
            sigma0 = self.init_s0 / p
            sigma0_sq_1d = sigma0.square()
        alpha, _ = self._alpha_and_jac(tr)
        sigma0_sq = sigma0_sq_1d.unsqueeze(-1)
        one_m_rho = 1.0 - self.rho_min
        if self.use_activity_norm:
            inv_denom = 1.0 / (self.ema_h2_sq + self.activity_norm_eps)  # (H,)
            w_feat = sigma0_sq * (one_m_rho * alpha[:, :-1] * inv_denom.unsqueeze(0))
            bias_shift = (alpha[:, :-1] * (self.activity_norm_eps * inv_denom).unsqueeze(0)).sum(dim=-1)
            w_bias = sigma0_sq_1d * (self.rho_min + one_m_rho * (alpha[:, -1] + bias_shift))
            w_eff = torch.cat((w_feat, w_bias.unsqueeze(-1)), dim=-1)
        else:
            w_eff = sigma0_sq * (one_m_rho * alpha * self.inv_e_vec.unsqueeze(0))
            bias_add = torch.zeros_like(w_eff)
            bias_add[:, -1] = sigma0_sq_1d * self.rho_min
            w_eff = w_eff + bias_add
        return p, sig_p, sigma0, alpha, w_eff

    @torch.no_grad()
    def update_activity_ema(self, h2_sq_mean: torch.Tensor, decay: float):
        if self.use_activity_norm:
            self.ema_h2_sq.mul_(decay).add_(h2_sq_mean.clamp_min(0.0), alpha=1.0 - decay)

    def c_p_from_p(self, p: torch.Tensor, sig_p: torch.Tensor) -> torch.Tensor:
        if self.var_mode == "prec_linear":
            return -0.5 * sig_p / p
        return -sig_p / p

    def forward_law(
        self,
        x: torch.Tensor,
        phi: torch.Tensor | None = None,
        zs: torch.Tensor | None = None,
    ):
        p_flat = self.phi if phi is None else phi
        if zs is None:
            with torch.no_grad():
                zs = self.actor_encoder.zs(x)
        w1, b1, w2, b2, m0, tp, tr, delta = self.layout.split(p_flat)
        u1 = F.linear(x, w1, b1)
        h1 = torch.tanh(u1)
        dh1 = 1.0 - h1.square()
        joint = torch.cat((h1, zs), dim=-1)
        u2 = F.linear(joint, w2, b2)
        h2 = torch.tanh(u2)
        dh2 = 1.0 - h2.square()
        ones = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
        h_aug = torch.cat((h2, ones), dim=-1)

        if self.use_activity_norm:
            inv_denom = 1.0 / (self.ema_h2_sq + self.activity_norm_eps)
            q_feat = torch.cat(((h2.square() + self.activity_norm_eps) * inv_denom.unsqueeze(0), ones), dim=-1)
        else:
            q_feat = h_aug.square() * self.inv_e_vec.unsqueeze(0)

        p, sig_p, sigma0, alpha, _ = self.variance_weights(tp, tr)
        _, g_r = self._alpha_and_jac(tr)
        q_bar = F.linear(q_feat, alpha)
        S_val = self.rho_min + (1.0 - self.rho_min) * q_bar
        v_out = (sigma0.square().unsqueeze(0) * S_val).clamp_min(1e-12)
        m_out = F.linear(h_aug, m0)

        if self.indexed and delta is not None:
            u_orth = F.linear(h_aug, delta.reshape(self.layout.k_orth * self.action_dim, self.layout.h_aug_dim)).view(
                x.shape[0], self.layout.k_orth, self.action_dim
            )
            d_orth = u_orth * sigma0.view(1, 1, -1)
        else:
            u_orth = None
            d_orth = None
        return m_out, v_out, d_orth, u_orth, S_val, h1, dh1, joint, h2, dh2, h_aug, q_feat, p, sig_p, sigma0, alpha, g_r

    def q_values(self, x: torch.Tensor, a_unit: torch.Tensor, *, target: bool = False) -> torch.Tensor:
        enc = self.fixed_encoder_target if target else self.fixed_encoder
        crit = self.critic_target if target else self.critic
        zs = enc.zs(x)
        zsa = enc.zsa(zs, a_unit)
        return crit(x, a_unit, zsa, zs)


# =============================================================================
# Compiled Zero-Sync Exact ZsActor Fisher-Vector Product Core (with Bounded g_r)
# =============================================================================
def _fvp_core_v14(
    v: torch.Tensor,
    x: torch.Tensor,
    w2_h: torch.Tensor,
    m0_w: torch.Tensor,
    alpha: torch.Tensor,
    g_r: torch.Tensor,
    alpha_w_scaled: torch.Tensor,
    c_p: torch.Tensor,
    joint: torch.Tensor,
    dh1: torch.Tensor,
    h2: torch.Tensor,
    dh2: torch.Tensor,
    h_aug: torch.Tensor,
    q_feat: torch.Tensor,
    inv_v: torch.Tensor,
    inv_S: torch.Tensor,
    delta_w_flat: torch.Tensor | None,
    u_orth: torch.Tensor | None,
    *,
    w1_sl: slice,
    b1_sl: slice,
    w2_sl: slice,
    b2_sl: slice,
    m0_sl: slice,
    tp_sl: slice,
    tr_sl: slice,
    delta_sl: slice,
    hidden_dim: int,
    joint_dim: int,
    state_dim: int,
    action_dim: int,
    k_orth: int,
    one_m_rho: float,
    delta_scale: float,
    n_chunks: int,
    indexed: bool,
    freeze_theta_r: bool,
) -> torch.Tensor:
    """Zero-host-sync exact F_joint @ v in FP64 (handles bounded u_r = gamma*tanh(tr) via g_r)."""
    n = x.shape[0]
    inv_n = 1.0 / float(n)
    cs = n // n_chunks
    h, j, s, a, ha = hidden_dim, joint_dim, state_dim, action_dim, hidden_dim + 1
    ka = k_orth * a

    scale = v.abs().amax().clamp_min(1e-30)
    u32 = (v / scale).float()

    vw1 = u32[w1_sl].view(h, s)
    vb1 = u32[b1_sl]
    vw2 = u32[w2_sl].view(h, j)
    vb2 = u32[b2_sl]
    vm0 = u32[m0_sl].view(a, ha)
    vtp = u32[tp_sl]
    vtr = torch.zeros(a, ha, dtype=u32.dtype, device=u32.device) if freeze_theta_r else u32[tr_sl].view(a, ha)

    # 1. Forward JVP
    du1 = F.linear(x, vw1, vb1)
    dh1_v = du1 * dh1
    du2 = F.linear(joint, vw2, vb2) + F.linear(dh1_v, w2_h)
    dh2_v = du2 * dh2

    # 2. Mean tangent dm0 (N, A)
    dm0 = F.linear(h_aug, vm0) + F.linear(dh2_v, m0_w)

    # 3. Log-variance tangent dlogv = dv / v (N, A)
    if freeze_theta_r:
        dS_from_h2 = F.linear(2.0 * h2 * dh2_v, alpha_w_scaled)
        dlogv = (2.0 * c_p * vtp).unsqueeze(0) + dS_from_h2 * inv_S
    else:
        dur = g_r * vtr
        a_dot_dur = (alpha * dur).sum(dim=-1, keepdim=True)
        vtr_eff = alpha * (dur - a_dot_dur)
        dS_from_r = one_m_rho * F.linear(q_feat, vtr_eff)
        dS_from_h2 = F.linear(2.0 * h2 * dh2_v, alpha_w_scaled)
        dlogv = (2.0 * c_p * vtp).unsqueeze(0) + (dS_from_r + dS_from_h2) * inv_S

    # 4. Gaussian action-space Fisher metric multiply
    g_m0 = (dm0 * inv_v) * inv_n
    g_logv = (0.5 * dlogv) * inv_n
    g_S = g_logv * inv_S

    # 5. Chunked FP64 VJP accumulation
    h_aug_c = h_aug.view(n_chunks, cs, ha)
    gm0_c = g_m0.view(n_chunks, cs, a)

    out_m0 = torch.bmm(gm0_c.transpose(1, 2), h_aug_c).double().sum(dim=0)
    out_tp = (2.0 * c_p.double()) * g_logv.double().sum(dim=0)

    if freeze_theta_r:
        out_tr = torch.zeros(a, ha, dtype=torch.float64, device=v.device)
    else:
        q_feat_c = q_feat.view(n_chunks, cs, ha)
        gS_c = g_S.view(n_chunks, cs, a)
        g_vtr_eff = one_m_rho * torch.bmm(gS_c.transpose(1, 2), q_feat_c).double().sum(dim=0)
        alpha64 = alpha.double()
        alpha_g = alpha64 * g_vtr_eff
        out_tr = g_r.double() * (alpha_g - alpha64 * alpha_g.sum(dim=-1, keepdim=True))

    g_h2 = F.linear(g_m0, m0_w.T) + (2.0 * h2) * F.linear(g_S, alpha_w_scaled.T)

    if indexed and delta_w_flat is not None and u_orth is not None:
        vdelta_flat = u32[delta_sl].view(ka, ha)
        dd_s = (
            (c_p * vtp).view(1, 1, a) * u_orth
            + F.linear(h_aug, vdelta_flat).view(n, k_orth, a)
            + F.linear(dh2_v, delta_w_flat).view(n, k_orth, a)
        )
        g_u = (delta_scale * inv_n) * dd_s * inv_S.unsqueeze(1)
        gu_flat = g_u.view(n_chunks, cs, ka)
        out_delta = torch.bmm(gu_flat.transpose(1, 2), h_aug_c).double().sum(dim=0).view(k_orth, a, ha)
        out_tp = out_tp + c_p.double() * (g_u.double() * u_orth.double()).sum(dim=(0, 1))
        g_h2 = g_h2 + F.linear(g_u.reshape(n, ka), delta_w_flat.T)
    else:
        out_delta = None

    g_u2 = g_h2 * dh2
    gu2_c = g_u2.view(n_chunks, cs, h)
    joint_c = joint.view(n_chunks, cs, j)
    out_w2 = torch.bmm(gu2_c.transpose(1, 2), joint_c).double().sum(dim=0)
    out_b2 = gu2_c.double().sum(dim=(0, 1))

    g_u1 = F.linear(g_u2, w2_h.T) * dh1
    gu1_c = g_u1.view(n_chunks, cs, h)
    x_c = x.view(n_chunks, cs, s)
    out_w1 = torch.bmm(gu1_c.transpose(1, 2), x_c).double().sum(dim=0)
    out_b1 = gu1_c.double().sum(dim=(0, 1))

    parts = [
        out_w1.reshape(-1),
        out_b1.reshape(-1),
        out_w2.reshape(-1),
        out_b2.reshape(-1),
        out_m0.reshape(-1),
        out_tp.reshape(-1),
        out_tr.reshape(-1),
    ]
    if indexed and out_delta is not None:
        parts.append(out_delta.reshape(-1))
    return torch.cat(parts, dim=0) * scale


class JointBayesianFisherOperatorV14:
    """Exact Joint Sphere Fisher + Nullspace-Safe Analytical Block-Scalar Preconditioner (Zero Choleskys!)."""

    def __init__(
        self,
        agent: BayesianZsReadoutAgentV14,
        x: torch.Tensor,
        zs: torch.Tensor,
        phi: torch.Tensor,
        *,
        damp: float = 1e-3,
        tp_damp: float = 2e-5,
        trunk_damp_scale: bool = True,
        trunk_damp_mult: float = 1.0,
        trunk_width_scale: float = 1.0,
        damp_ref_sigma: float = 0.50,
        delta_rel_damp: float = 0.05,
        tr_rel_damp: float = 0.10,
        freeze_theta_r: bool = True,
        fvp_fn=None,
    ):
        self.agent = agent
        self.layout = agent.layout
        self.x = x
        self.zs = zs
        self.n = x.shape[0]
        self.device = x.device
        self.indexed = agent.indexed
        self.k_orth = self.layout.k_orth
        self.delta_scale = 0.5 / float(self.k_orth)
        self.damp = float(damp)
        self.tp_damp = float(tp_damp)
        self.freeze_theta_r = bool(freeze_theta_r)
        self.one_m_rho = 1.0 - agent.rho_min
        self.n_chunks = 8 if (self.n >= 64 and self.n % 8 == 0) else 1
        self._fvp_fn = _fvp_core_v14 if fvp_fn is None else fvp_fn

        with torch.no_grad(), exact_fp32_matmul():
            w1, b1, w2, b2, m0, tp, tr, delta = self.layout.split(phi)
            hdim = self.layout.hidden_dim
            adim, h_aug_d = self.layout.action_dim, self.layout.h_aug_dim
            self.w2 = w2
            self.w2_h = w2[:, :hdim].contiguous()
            self.m0_w = m0[:, :-1].contiguous()
            self.delta_w = delta[:, :, :-1].contiguous() if (self.indexed and delta is not None) else None
            self.delta_w_flat = (
                self.delta_w.reshape(self.k_orth * adim, hdim).contiguous() if self.delta_w is not None else None
            )

            (
                m_out,
                v_out,
                d_orth,
                u_orth,
                S_val,
                h1,
                dh1,
                joint,
                h2,
                dh2,
                h_aug,
                q_feat,
                p,
                sig_p,
                sigma0,
                alpha,
                g_r,
            ) = agent.forward_law(x, phi, zs=zs)
            self.m_out = m_out
            self.v_out = v_out
            self.d_orth = d_orth
            self.u_orth = u_orth
            self.S_val = S_val
            self.h1 = h1
            self.dh1 = dh1
            self.joint = joint.contiguous()
            self.h2 = h2
            self.dh2 = dh2
            self.h_aug = h_aug
            self.q_feat = q_feat
            self.p = p
            self.sig_p = sig_p
            self.sigma0 = sigma0
            self.alpha = alpha
            self.g_r = g_r
            self.c_p = agent.c_p_from_p(p, sig_p)
            inv_denom = agent._feature_inv_denom()
            self.alpha_w_scaled = (self.one_m_rho * alpha[:, :-1]) * inv_denom.unsqueeze(0)
            self.inv_v = 1.0 / v_out
            self.inv_S = 1.0 / S_val

            inv_n = 1.0 / float(self.n)
            # 1. Width-decoupled trunk / M0 damping (M0 is width-invariant; W1/W2 scale with 1/H)
            if trunk_damp_scale:
                scales = (float(damp_ref_sigma) / sigma0.double().clamp_min(1e-6)).square().clamp_min(1.0)
                d_m0_vec = (self.damp * float(trunk_damp_mult)) * scales
                d_trunk = float(d_m0_vec.mean()) * float(trunk_width_scale)
            else:
                d_m0_vec = torch.full((adim,), self.damp, dtype=torch.float64, device=self.device)
                d_trunk = self.damp * float(trunk_width_scale)
            self.d_trunk = d_trunk
            self.d_m0_vec = d_m0_vec

            # 2. Exact analytical block mean-diagonals (zero Choleskys, <0.1ms on GPU)
            h_aug_sq = h_aug.double().square()  # (N, H+1)
            fm0_j_md = ((h_aug_sq.T @ self.inv_v.double()) * inv_n).mean(dim=0)  # (A,)

            if self.indexed and u_orth is not None:
                fd_j_md = ((h_aug_sq.T @ self.inv_S.double()) * (self.delta_scale * inv_n)).mean(dim=0)  # (A,)
                d_delta_vec = (float(delta_rel_damp) * fd_j_md).clamp_min(1e-5)
                self.d_delta_vec = d_delta_vec
                self.d_delta_mean = float(d_delta_vec.mean())
                beh_kl_per_a = (self.delta_scale * inv_n) * (
                    u_orth.double().square().sum(dim=1) * self.inv_S.double()
                ).sum(dim=0)
            else:
                fd_j_md = torch.ones(adim, dtype=torch.float64, device=self.device)
                d_delta_vec = torch.full((adim,), self.damp, dtype=torch.float64, device=self.device)
                self.d_delta_vec = d_delta_vec
                self.d_delta_mean = self.damp
                beh_kl_per_a = torch.zeros(adim, dtype=torch.float64, device=self.device)

            # Exact F_pp diagonal + decoupled self-braking tp_damp (fixes v13's 99.2% freeze!)
            F_pp_diag = self.c_p.double().square() * (2.0 + beh_kl_per_a)
            inv_F_tp = 1.0 / (F_pp_diag + self.tp_damp)

            # Exact per-joint F_rr mean diagonal when theta_r is unfrozen
            if not self.freeze_theta_r:
                q_bar = (S_val - agent.rho_min) / self.one_m_rho  # (N, A)
                inv_S_sq = self.inv_S.double().square()  # (N, A)
                f_rr_acc = torch.zeros(adim, h_aug_d, dtype=torch.float64, device=self.device)
                cs = self.n // self.n_chunks
                for c in range(self.n_chunks):
                    s0, s1 = c * cs, (c + 1) * cs
                    diff_c = q_feat[s0:s1].double().unsqueeze(1) - q_bar[s0:s1].double().unsqueeze(-1)  # (cs, A, H+1)
                    f_rr_acc.add_((diff_c.square() * inv_S_sq[s0:s1].unsqueeze(-1)).sum(dim=0))
                scale_r = (self.one_m_rho * g_r.double() * alpha.double()).square() * (0.5 * inv_n)
                f_rr_diag = f_rr_acc * scale_r  # (A, H+1)
                f_rr_j_md = f_rr_diag.mean(dim=-1)  # (A,)
                d_tr_vec = (float(tr_rel_damp) * f_rr_j_md).clamp_min(1e-8)
                self.d_tr_mean = float(d_tr_vec.mean())
            else:
                f_rr_j_md = torch.ones(adim, dtype=torch.float64, device=self.device)
                d_tr_vec = torch.full((adim,), self.damp, dtype=torch.float64, device=self.device)
                self.d_tr_mean = 0.0

            # Exact per-unit B2 / B1 diagonal means for W1, b1, W2, b2 block scalars
            b2_diag = torch.zeros(hdim, dtype=torch.float64, device=self.device)
            dh2_sq = dh2.double().square()  # (N, H)
            two_h2_dh2_sq = (2.0 * h2.double() * dh2.double()).square()
            inv_v64 = self.inv_v.double()
            inv_S64 = self.inv_S.double()
            inv_S64_sq = inv_S64.square()
            # Vectorized over action dims via GEMMs: (H, N) @ (N, A) -> (H, A)
            mean_dh2_inv_v = (dh2_sq.T @ inv_v64) * inv_n  # (H, A)
            b2_diag.add_((mean_dh2_inv_v * self.m0_w.double().T.square()).sum(dim=1))
            if self.indexed and self.delta_w is not None:
                mean_dh2_inv_S = (dh2_sq.T @ inv_S64) * inv_n  # (H, A)
                dw_sq_sum = self.delta_w.double().square().sum(dim=0).T  # (H, A)
                b2_diag.add_((mean_dh2_inv_S * dw_sq_sum).sum(dim=1), alpha=self.delta_scale)
            mean_v_inv_S2 = (two_h2_dh2_sq.T @ inv_S64_sq) * inv_n  # (H, A)
            b2_diag.add_((mean_v_inv_S2 * self.alpha_w_scaled.double().T.square()).sum(dim=1), alpha=0.5)

            md_b2 = float(b2_diag.mean()) + d_trunk
            md_w2 = float(self.joint.double().square().mean()) * float(b2_diag.mean()) + d_trunk
            b1_diag = dh1.double().square().mean(dim=0) * (self.w2_h.double().square().T @ b2_diag)
            md_b1 = float(b1_diag.mean()) + d_trunk
            md_w1 = float(x.double().square().mean()) * float(b1_diag.mean()) + d_trunk

            # Flat FP64 damping vector D matching FVP exactly
            lay = self.layout
            damp_vec = torch.full((lay.param_dim,), self.damp, dtype=torch.float64, device=self.device)
            damp_vec[lay.w1_sl].fill_(d_trunk)
            damp_vec[lay.b1_sl].fill_(d_trunk)
            damp_vec[lay.w2_sl].fill_(d_trunk)
            damp_vec[lay.b2_sl].fill_(d_trunk)
            damp_vec[lay.m0_sl].copy_(d_m0_vec.unsqueeze(-1).expand(adim, h_aug_d).reshape(-1))
            damp_vec[lay.tp_sl].fill_(self.tp_damp)
            if not self.freeze_theta_r:
                damp_vec[lay.tr_sl].copy_(d_tr_vec.unsqueeze(-1).expand(adim, h_aug_d).reshape(-1))
            if self.indexed:
                damp_vec[lay.delta_sl].copy_(
                    d_delta_vec.view(1, adim, 1).expand(self.k_orth, adim, h_aug_d).reshape(-1)
                )
            self.damp_vec = damp_vec

            # Flat FP64 Block-Scalar Preconditioner M^{-1} (never inverts A_2 or F_d nullspaces!)
            block_inv = torch.ones(lay.param_dim, dtype=torch.float64, device=self.device)
            block_inv[lay.w1_sl].fill_(1.0 / max(md_w1, 1e-12))
            block_inv[lay.b1_sl].fill_(1.0 / max(md_b1, 1e-12))
            block_inv[lay.w2_sl].fill_(1.0 / max(md_w2, 1e-12))
            block_inv[lay.b2_sl].fill_(1.0 / max(md_b2, 1e-12))
            block_inv[lay.m0_sl].copy_((1.0 / (fm0_j_md + d_m0_vec).clamp_min(1e-12)).unsqueeze(-1).expand(adim, h_aug_d).reshape(-1))
            block_inv[lay.tp_sl].copy_(inv_F_tp)
            if self.freeze_theta_r:
                block_inv[lay.tr_sl].zero_()
            else:
                block_inv[lay.tr_sl].copy_((1.0 / (f_rr_j_md + d_tr_vec).clamp_min(1e-12)).unsqueeze(-1).expand(adim, h_aug_d).reshape(-1))
            if self.indexed:
                block_inv[lay.delta_sl].copy_(
                    (1.0 / (fd_j_md + d_delta_vec).clamp_min(1e-12)).view(1, adim, 1).expand(self.k_orth, adim, h_aug_d).reshape(-1)
                )
            self.block_inv = block_inv

    @torch.no_grad()
    def compute_beh_kl_delta_grad(self) -> torch.Tensor:
        """Exact 2 * F_d @ Delta in FP64 without materializing (A, H+1, H+1): shape (K-1, A, H+1)."""
        assert self.u_orth is not None
        cs = self.n // self.n_chunks
        ha = self.layout.h_aug_dim
        ka = self.k_orth * self.layout.action_dim
        # g_u_raw = u_orth * inv_S -> (N, K-1, A)
        u_inv_s = (self.u_orth * self.inv_S.unsqueeze(1)).view(self.n_chunks, cs, ka)
        h_aug_c = self.h_aug.view(self.n_chunks, cs, ha)
        out = torch.bmm(u_inv_s.transpose(1, 2), h_aug_c).double().sum(dim=0)
        return (2.0 * self.delta_scale / float(self.n)) * out.view(self.k_orth, self.layout.action_dim, ha)

    @torch.no_grad()
    def fvp(self, v: torch.Tensor, *, include_damp: bool = True) -> torch.Tensor:
        lay = self.layout
        with exact_fp32_matmul():
            out = self._fvp_fn(
                v,
                self.x,
                self.w2_h,
                self.m0_w,
                self.alpha,
                self.g_r,
                self.alpha_w_scaled,
                self.c_p,
                self.joint,
                self.dh1,
                self.h2,
                self.dh2,
                self.h_aug,
                self.q_feat,
                self.inv_v,
                self.inv_S,
                self.delta_w_flat,
                self.u_orth,
                w1_sl=lay.w1_sl,
                b1_sl=lay.b1_sl,
                w2_sl=lay.w2_sl,
                b2_sl=lay.b2_sl,
                m0_sl=lay.m0_sl,
                tp_sl=lay.tp_sl,
                tr_sl=lay.tr_sl,
                delta_sl=lay.delta_sl,
                hidden_dim=lay.hidden_dim,
                joint_dim=lay.joint_dim,
                state_dim=lay.state_dim,
                action_dim=lay.action_dim,
                k_orth=lay.k_orth,
                one_m_rho=self.one_m_rho,
                delta_scale=self.delta_scale,
                n_chunks=self.n_chunks,
                indexed=self.indexed,
                freeze_theta_r=self.freeze_theta_r,
            )
        if include_damp:
            out = out + self.damp_vec * v
        if self.freeze_theta_r:
            out[lay.tr_sl].zero_()
        return out

    @torch.no_grad()
    def precond(self, r: torch.Tensor) -> torch.Tensor:
        return r * self.block_inv

    @torch.no_grad()
    def solve_pcg(
        self,
        b: torch.Tensor,
        *,
        max_iters: int = 100,
        tol: float = 1e-5,
        check_interval: int = 10,
    ) -> tuple[torch.Tensor, int, float]:
        b64 = b.double().clone()
        if self.freeze_theta_r:
            b64[self.layout.tr_sl].zero_()
        bn = float(b64.norm())
        if bn < 1e-24:
            return torch.zeros_like(b64), 0, 0.0
        tol_sq = (tol * bn) ** 2
        x_cg = torch.zeros_like(b64)
        r = b64.clone()
        z = self.precond(r)
        p = z.clone()
        rz = torch.dot(r, z)
        iters = 0
        with exact_fp32_matmul():
            for it in range(1, max_iters + 1):
                iters = it
                Ap = self.fvp(p, include_damp=True)
                pAp = torch.dot(p, Ap)
                valid = (pAp > 1e-30) & torch.isfinite(pAp)
                alpha = torch.where(valid, rz / pAp.clamp_min(1e-30), torch.zeros_like(pAp))
                x_cg.add_(p * alpha)
                r.sub_(Ap * alpha)
                z = self.precond(r)
                rz_new = torch.dot(r, z)
                beta = torch.where(valid, rz_new / rz.clamp_min(1e-30), torch.zeros_like(rz))
                p = z + beta * p
                rz = rz_new
                if it % check_interval == 0 or it == max_iters:
                    r_sq = float(torch.dot(r, r))
                    if (not math.isfinite(r_sq)) or r_sq <= tol_sq or (not bool(valid)):
                        break
        rel_res = float(r.norm()) / bn
        return x_cg, iters, rel_res


class BayesianZsReadoutActorTrainerV14:
    """Block-Scalar CG + QR-Orthogonal z Frame + Sigma0-Invariant Delta Prior + Activity-Normalized Precision."""

    def __init__(self, agent: BayesianZsReadoutAgentV14, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.layout = agent.layout
        self.inv_sqrt_km1 = 1.0 / math.sqrt(float(self.layout.k_orth))
        self._compiled_fvp = graph_compile(_fvp_core_v14) if args.compile else _fvp_core_v14
        self.snapshot_exact_version = 0
        self.ema_initialized = False
        self.last_distill_report = {
            "zs_distill_kl_before": 0.0,
            "zs_distill_kl_after": 0.0,
            "zs_distill_kl_m": 0.0,
            "zs_distill_kl_v": 0.0,
            "zs_distill_steps": 0.0,
            "zs_distill_tau": 0.0,
            "zs_distill_fallback": 0.0,
            "zs_switch_accepted": 0.0,
        }

    def _make_fisher_op(
        self, x: torch.Tensor, zs: torch.Tensor, phi: torch.Tensor
    ) -> JointBayesianFisherOperatorV14:
        args = self.args
        return JointBayesianFisherOperatorV14(
            self.agent,
            x,
            zs,
            phi,
            damp=args.actor_fisher_damping,
            tp_damp=args.tp_damp,
            trunk_damp_scale=args.trunk_damp_scale,
            trunk_damp_mult=args.trunk_damp_mult,
            trunk_width_scale=args.trunk_width_scale,
            damp_ref_sigma=args.damp_ref_sigma,
            delta_rel_damp=args.delta_rel_damp,
            tr_rel_damp=args.tr_rel_damp,
            freeze_theta_r=args.freeze_theta_r,
            fvp_fn=self._compiled_fvp,
        )

    @torch.no_grad()
    def _eval_mv_heads(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        eps_pairs: torch.Tensor,
        *,
        terms: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        p_pairs, n, _ = eps_pairs.shape
        agent = self.agent
        if terms is None:
            terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
        sd = v.clamp_min(1e-12).sqrt()
        q_acc = torch.zeros(agent.critic.heads, n, dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            for sign in (1.0, -1.0):
                a_unit = squash_torch(m + (sign * sd) * e_base, self.args.squash)
                q_acc.add_(agent.critic.forward_from_terms(agent.fixed_encoder, x, a_unit, terms))
        return q_acc / float(2 * p_pairs)

    @torch.no_grad()
    def _eval_mv_pair_means(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        eps_pairs: torch.Tensor,
        terms: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p_pairs, n, _ = eps_pairs.shape
        agent = self.agent
        sd = v.clamp_min(1e-12).sqrt()
        pair_qbar = torch.empty(p_pairs, n, dtype=torch.float32, device=self.device)
        q_heads_acc = torch.zeros(agent.critic.heads, n, dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            q_p = agent.critic.forward_from_terms(
                agent.fixed_encoder, x, squash_torch(m + sd * e_base, self.args.squash), terms
            )
            q_m = agent.critic.forward_from_terms(
                agent.fixed_encoder, x, squash_torch(m - sd * e_base, self.args.squash), terms
            )
            q_pair = 0.5 * (q_p + q_m)
            pair_qbar[p_idx].copy_(q_pair.mean(dim=0))
            q_heads_acc.add_(q_pair)
        return pair_qbar, q_heads_acc / float(p_pairs)

    def _compute_gn_distill_rhs(
        self,
        x: torch.Tensor,
        zs_cand: torch.Tensor,
        phi_cand: torch.Tensor,
        m_old: torch.Tensor,
        v_old: torch.Tensor,
        d_old: torch.Tensor | None,
    ) -> torch.Tensor:
        lay = self.layout
        n0 = x.shape[0]
        inv_n = 1.0 / float(n0)
        phi_v = phi_cand.detach().clone().requires_grad_(True)
        with exact_fp32_matmul():
            m_f, v_f, d_f, *_ = self.agent.forward_law(x, phi_v, zs=zs_cand)
            v_det = v_f.detach().clamp_min(1e-12)
            gm = ((m_old - m_f.detach()) / v_det) * inv_n
            gl = (0.5 * (v_old.clamp_min(1e-12).log() - v_det.log())) * inv_n
            if self.args.indexed and d_f is not None and d_old is not None:
                gd = (0.5 / float(lay.k_orth * n0)) * ((d_old - d_f.detach()) / v_det.unsqueeze(1))
                rhs = torch.autograd.grad((m_f, v_f.log(), d_f), phi_v, (gm, gl, gd))[0].detach()
            else:
                rhs = torch.autograd.grad((m_f, v_f.log()), phi_v, (gm, gl))[0].detach()
        if self.args.freeze_theta_r:
            rhs[lay.tr_sl].zero_()
        return rhs

    def _distill_switch(
        self,
        x: torch.Tensor,
        phi_behavior: torch.Tensor,
        enc_behavior: tuple[torch.Tensor, ...],
        zs_behavior: torch.Tensor,
        m_old: torch.Tensor,
        v_old: torch.Tensor,
        d_old: torch.Tensor | None,
        distill_limit: float,
    ) -> tuple[bool, float, torch.Tensor, torch.Tensor, float, dict[str, float]]:
        """Lockout-proof iterative quadratic-tau exact Fisher-metric GN distillation via Block-Scalar CG."""
        args = self.args
        agent = self.agent
        lay = self.layout
        act_enc_params = tuple(agent.actor_encoder.parameters())
        fix_enc_params = tuple(agent.fixed_encoder.parameters())
        max_kl = float(args.zs_distill_max_kl)
        min_tau = float(args.zs_distill_min_tau)

        def eval_tau_switch(tau_val: float):
            with torch.no_grad():
                for p_act, p_old, p_fix in zip(act_enc_params, enc_behavior, fix_enc_params):
                    if tau_val >= 1.0 - 1e-9:
                        p_act.copy_(p_fix)
                    else:
                        p_act.copy_(p_old).lerp_(p_fix, tau_val)
                with exact_fp32_matmul():
                    zs_c = agent.actor_encoder.zs(x)
                    m_c, v_c, d_c, *_ = agent.forward_law(x, phi_behavior, zs=zs_c)
                kl_j, kl_m, _ = exact_joint_sphere_kl_fp64(m_old, v_old, d_old, m_c, v_c, d_c, lay.k_orth)
                return zs_c, float(kl_j), float(kl_m), _exact_var_kl_fp64(v_old, v_c)

        zs_1, kl_1, kl_m1, kl_v1 = eval_tau_switch(1.0)
        first_before = kl_1
        cached_first = None

        if not args.zs_polyak_taus:
            taus = (1.0,)
            cached_first = (1.0, zs_1, kl_1, kl_m1, kl_v1)
        elif math.isfinite(kl_1) and kl_1 <= max_kl:
            taus = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)
            cached_first = (1.0, zs_1, kl_1, kl_m1, kl_v1)
        else:
            tau = 0.25 if (not math.isfinite(kl_1) or kl_1 <= 0.0) else max(
                min_tau, min(0.5, 0.85 * math.sqrt(max_kl / kl_1))
            )
            zs_t, kl_t, kl_mt, kl_vt = eval_tau_switch(tau)
            for _ in range(6):
                if math.isfinite(kl_t) and kl_t <= max_kl:
                    break
                if tau <= min_tau + 1e-12:
                    break
                if math.isfinite(kl_t) and kl_t > 0.0:
                    tau = max(min_tau, min(0.5 * tau, 0.85 * tau * math.sqrt(max_kl / kl_t)))
                else:
                    tau = max(min_tau, 0.5 * tau)
                zs_t, kl_t, kl_mt, kl_vt = eval_tau_switch(tau)
            cached_first = (tau, zs_t, kl_t, kl_mt, kl_vt)
            tau_list = [tau]
            t_cur = tau
            for _ in range(5):
                t_next = t_cur * 0.5
                if t_next < min_tau:
                    if t_cur > min_tau + 1e-12:
                        tau_list.append(min_tau)
                    break
                tau_list.append(t_next)
                t_cur = t_next
            taus = tuple(tau_list)

        last_after = kl_1
        last_kl_m = kl_m1
        last_kl_v = kl_v1
        last_steps = 0

        for idx_t, tau in enumerate(taus):
            phi_cand = phi_behavior.clone()
            if idx_t == 0 and cached_first is not None and abs(tau - cached_first[0]) < 1e-12:
                _, zs_cand, before, cur_m, cur_v = cached_first
                with torch.no_grad():
                    for p_act, p_old, p_fix in zip(act_enc_params, enc_behavior, fix_enc_params):
                        if tau >= 1.0 - 1e-9:
                            p_act.copy_(p_fix)
                        else:
                            p_act.copy_(p_old).lerp_(p_fix, tau)
            else:
                zs_cand, before, cur_m, cur_v = eval_tau_switch(tau)
            current = before
            last_after, last_kl_m, last_kl_v = current, cur_m, cur_v
            if (not math.isfinite(before)) or before > max_kl:
                continue

            steps = 0
            for _ in range(args.zs_distill_steps):
                if current <= 0.25 * distill_limit:
                    break
                rhs = self._compute_gn_distill_rhs(x, zs_cand, phi_cand, m_old, v_old, d_old)
                op_d = self._make_fisher_op(x, zs_cand, phi_cand)
                d_dist64, _, _ = op_d.solve_pcg(
                    rhs, max_iters=args.zs_distill_cg_iterations, tol=1e-4, check_interval=8
                )
                d_dist = d_dist64.float()
                improved = False
                scale = 1.0
                with torch.no_grad():
                    for _ in range(6):
                        phi_try = phi_cand + scale * d_dist
                        with exact_fp32_matmul():
                            m_t, v_t, d_t, *_ = agent.forward_law(x, phi_try, zs=zs_cand)
                        kl_t, kl_mt, _ = exact_joint_sphere_kl_fp64(m_old, v_old, d_old, m_t, v_t, d_t, lay.k_orth)
                        kl_tf = float(kl_t)
                        if math.isfinite(kl_tf) and kl_tf < current:
                            phi_cand = phi_try
                            current = kl_tf
                            cur_m = float(kl_mt)
                            cur_v = _exact_var_kl_fp64(v_old, v_t)
                            improved = True
                            break
                        scale *= 0.5
                if not improved:
                    break
                steps += 1

            last_after, last_kl_m, last_kl_v, last_steps = current, cur_m, cur_v, steps
            if math.isfinite(current) and current <= distill_limit:
                with torch.no_grad():
                    agent.phi.copy_(phi_cand)
                rep = {
                    "zs_distill_kl_before": 0.0 if not math.isfinite(first_before) else float(first_before),
                    "zs_distill_kl_after": float(current),
                    "zs_distill_kl_m": float(cur_m),
                    "zs_distill_kl_v": float(cur_v),
                    "zs_distill_steps": float(steps),
                    "zs_distill_tau": float(tau),
                    "zs_distill_fallback": 0.0,
                    "zs_switch_accepted": 1.0,
                }
                return True, float(tau), zs_cand, phi_cand, float(current), rep

        with torch.no_grad():
            agent.phi.copy_(phi_behavior)
            for p_act, p_old in zip(act_enc_params, enc_behavior):
                p_act.copy_(p_old)
        rep = {
            "zs_distill_kl_before": 0.0 if not math.isfinite(first_before) else float(first_before),
            "zs_distill_kl_after": 0.0 if not math.isfinite(last_after) else float(last_after),
            "zs_distill_kl_m": 0.0 if not math.isfinite(last_kl_m) else float(last_kl_m),
            "zs_distill_kl_v": 0.0 if not math.isfinite(last_kl_v) else float(last_kl_v),
            "zs_distill_steps": float(last_steps),
            "zs_distill_tau": 0.0,
            "zs_distill_fallback": 1.0,
            "zs_switch_accepted": 0.0,
        }
        return False, 0.0, zs_behavior, phi_behavior, 0.0, rep

    @torch.no_grad()
    def _sample_z_frame(self, cn: int, n_pairs: int) -> torch.Tensor:
        """Sample (n_pairs, cn, k_orth) Haar-orthogonal sphere vectors (exact radius sqrt(k_orth))."""
        k_orth = self.layout.k_orth
        rad = math.sqrt(float(k_orth))
        if (not self.args.qr_orthogonal_z) or n_pairs <= 1:
            z_raw = torch.randn(n_pairs, cn, k_orth, dtype=torch.float32, device=self.device)
            return z_raw * (rad / z_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12))

        chunks = []
        rem = n_pairs
        while rem > 0:
            p_cur = min(rem, k_orth)
            g = torch.randn(cn, k_orth, p_cur, dtype=torch.float32, device=self.device)
            q, r = torch.linalg.qr(g, mode="reduced")
            # Mezzadri sign correction for exact Haar measure on Stiefel manifold
            r_diag = torch.diagonal(r, dim1=-2, dim2=-1)
            signs = torch.where(r_diag >= 0.0, torch.ones_like(r_diag), -torch.ones_like(r_diag))
            q = q * signs.unsqueeze(1)
            chunks.append((q * rad).permute(2, 0, 1).contiguous())  # (p_cur, cn, k_orth)
            rem -= p_cur
        return torch.cat(chunks, dim=0)

    def _compute_double_antithetic_grad(
        self,
        x: torch.Tensor,
        zs: torch.Tensor,
        phi: torch.Tensor,
        terms: tuple[torch.Tensor, ...],
        c_cal: float,
    ) -> torch.Tensor:
        args = self.args
        agent = self.agent
        lay = self.layout
        n = x.shape[0]
        adim = lay.action_dim
        chunk_sz = max(1, min(n, args.actor_grad_chunk_size))

        phi_var = phi.detach().clone().requires_grad_(True)
        with exact_fp32_matmul():
            m0_full, v_full, d_full, *_ = agent.forward_law(x, phi_var, zs=zs)

        gm_acc = torch.zeros_like(m0_full)
        gv_acc = torch.zeros_like(v_full)
        gd_acc = torch.zeros_like(d_full) if (args.indexed and d_full is not None) else None

        w_mean = 0.5 if args.indexed else 1.0
        mean_scale = w_mean / float(2 * args.actor_mean_pairs * n)
        idx_scale = 0.25 / float(2 * args.actor_indexed_pairs * n)

        for s0 in range(0, n, chunk_sz):
            s1 = min(s0 + chunk_sz, n)
            cn = s1 - s0
            xc = x[s0:s1]
            c_terms = tuple(t.narrow(t.dim() - 2, s0, cn) for t in terms)
            m0_c = m0_full[s0:s1].detach()
            v_c = v_full[s0:s1].detach()

            for _ in range(args.actor_mean_pairs):
                eps = torch.randn(cn, adim, dtype=torch.float32, device=self.device)
                for sign in (1.0, -1.0):
                    ml = m0_c.detach().requires_grad_(True)
                    vl = v_c.detach().requires_grad_(True)
                    u3 = ml + (sign * vl.sqrt()) * eps
                    a_unit = squash_torch(u3, args.squash)
                    q_bar = agent.critic.forward_from_terms(agent.fixed_encoder, xc, a_unit, c_terms).mean(dim=0)
                    if args.ent_coef_act != 0.0:
                        if args.squash == "tanh":
                            log_jac = (1.0 - a_unit.square()).clamp_min(1e-6).log().sum(dim=-1)
                        else:
                            log_jac = (-((ERF_SCALE * u3).square())).sum(dim=-1)
                        q_bar = q_bar + args.ent_coef_act * (log_jac + 0.5 * vl.log().sum(dim=-1))
                    gm, gv = torch.autograd.grad(q_bar.sum() * mean_scale, (ml, vl))
                    gm_acc[s0:s1].add_(gm)
                    gv_acc[s0:s1].add_(gv)

            if args.indexed and d_full is not None and gd_acc is not None:
                d_c = d_full[s0:s1].detach()
                z_frame = self._sample_z_frame(cn, args.actor_indexed_pairs)
                for p_idx in range(args.actor_indexed_pairs):
                    z_orth = z_frame[p_idx]
                    z_heads = z_orth @ lay.helmert_Q.T
                    w_pos = (1.0 / float(lay.heads)) + (c_cal * self.inv_sqrt_km1) * z_heads
                    w_neg = (1.0 / float(lay.heads)) - (c_cal * self.inv_sqrt_km1) * z_heads
                    eps = torch.randn(cn, adim, dtype=torch.float32, device=self.device)
                    for sign in (1.0, -1.0):
                        for z_sign, w_use in ((1.0, w_pos), (-1.0, w_neg)):
                            ml = m0_c.detach().requires_grad_(True)
                            dl = d_c.detach().requires_grad_(True)
                            if args.var_grad_source == "mean_only":
                                vl = v_c.detach()
                                delta_m = (z_sign * self.inv_sqrt_km1) * torch.einsum("nr,nra->na", z_orth, dl)
                                a_z = squash_torch(ml + delta_m + (sign * vl.sqrt()) * eps, args.squash)
                                q_z = agent.critic.forward_from_terms(agent.fixed_encoder, xc, a_z, c_terms)
                                j_z = (w_use.T * q_z).sum() * idx_scale
                                gm, gd = torch.autograd.grad(j_z, (ml, dl))
                                gm_acc[s0:s1].add_(gm)
                                gd_acc[s0:s1].add_(gd)
                            else:
                                vl = v_c.detach().requires_grad_(True)
                                delta_m = (z_sign * self.inv_sqrt_km1) * torch.einsum("nr,nra->na", z_orth, dl)
                                a_z = squash_torch(ml + delta_m + (sign * vl.sqrt()) * eps, args.squash)
                                q_z = agent.critic.forward_from_terms(agent.fixed_encoder, xc, a_z, c_terms)
                                j_z = (w_use.T * q_z).sum() * idx_scale
                                gm, gv, gd = torch.autograd.grad(j_z, (ml, vl, dl))
                                gm_acc[s0:s1].add_(gm)
                                gv_acc[s0:s1].add_(gv)
                                gd_acc[s0:s1].add_(gd)

        if args.indexed and d_full is not None and gd_acc is not None:
            g_phi = torch.autograd.grad((m0_full, v_full, d_full), phi_var, (gm_acc, gv_acc, gd_acc))[0].detach()
        else:
            g_phi = torch.autograd.grad((m0_full, v_full), phi_var, (gm_acc, gv_acc))[0].detach()
        if args.freeze_theta_r:
            g_phi[lay.tr_sl].zero_()
        return g_phi

    def update(
        self,
        buffer: SimpleRecencyLAPBufferV8,
        critic_trainer: PureSALECriticTrainerV9,
        hindsight: ExactQSDHindsightTrustV13,
        *,
        record_hindsight: bool,
        skip_distill: bool = False,
        update_ema: bool = False,
    ) -> dict[str, torch.Tensor]:
        args = self.args
        agent = self.agent
        lay = self.layout
        obs_mean, obs_std = critic_trainer.obs_mean, critic_trainer.obs_std

        kl_budget = hindsight.radius
        kl_limit = max(1e-8, kl_budget - args.actor_kl_margin)
        c_cal = hindsight.c_cal
        encoder_version = int(critic_trainer.target_version)

        raw_obs = buffer.current_rollout_raw_obs()
        n0 = raw_obs.shape[0]
        x = ((raw_obs - obs_mean) / obs_std).clamp(-10.0, 10.0)

        val_n = min(n0, args.actor_val_states)
        stride = max(1, n0 // val_n)
        val_idx = torch.arange(0, n0, stride, device=self.device)[:val_n]
        x_val = x.index_select(0, val_idx)
        raw_obs_val = raw_obs.index_select(0, val_idx)

        frozen_params = (
            list(agent.critic.parameters())
            + list(agent.fixed_encoder.parameters())
            + list(agent.actor_encoder.parameters())
        )
        prev_req = [p.requires_grad for p in frozen_params]
        for p in frozen_params:
            p.requires_grad_(False)

        try:
            with torch.no_grad():
                terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
                val_terms = tuple(t.index_select(t.dim() - 2, val_idx).contiguous() for t in terms)

                phi_behavior = agent.phi.clone()
                enc_behavior = tuple(p.detach().clone() for p in agent.actor_encoder.parameters())
                with exact_fp32_matmul():
                    zs_behavior = agent.actor_encoder.zs(x)
                    m_old, v_old, d_old, *_ = agent.forward_law(x, phi_behavior, zs=zs_behavior)

            # 1. Lockout-proof adaptive-tau Fisher-metric GN distillation (Block-Scalar CG)
            should_distill = (
                (not skip_distill)
                and (args.zs_snapshot == "distill")
                and (encoder_version != self.snapshot_exact_version)
            )
            if should_distill:
                distill_limit = min(kl_limit, hindsight.distill_budget) if args.zs_distill_budget > 0.0 else kl_limit
                switched, distill_tau, zs_active, phi_post, start_kl, distill_rep = self._distill_switch(
                    x,
                    phi_behavior,
                    enc_behavior,
                    zs_behavior,
                    m_old,
                    v_old,
                    d_old,
                    distill_limit,
                )
                self.last_distill_report = distill_rep
            else:
                switched, distill_tau, zs_active, phi_post, start_kl = False, 0.0, zs_behavior, phi_behavior, 0.0

            budget = max(0.0, kl_limit - start_kl)
            zs_active_val = zs_active.index_select(0, val_idx)

            # 2. Build Nullspace-Safe Block-Scalar Fisher operator
            op = self._make_fisher_op(x, zs_active, phi_post)

            g_phi = self._compute_double_antithetic_grad(x, zs_active, phi_post, terms, c_cal)
            # Sigma0-invariant epistemic prior pull: eff_coef_j = ref * (sigma0_j / damp_ref_sigma)
            if args.indexed and args.delta_beh_kl_coef_ref > 0.0 and op.u_orth is not None:
                with torch.no_grad():
                    g_beh_d = op.compute_beh_kl_delta_grad()  # (K-1, A, H+1) FP64
                    eff_coef = float(args.delta_beh_kl_coef_ref) * (
                        op.sigma0.double() / float(args.damp_ref_sigma)
                    )  # (A,)
                    g_beh_scaled = (g_beh_d * eff_coef.view(1, -1, 1)).reshape(-1).float()
                    g_phi[lay.delta_sl].sub_(g_beh_scaled)

            raw_grad_norm = float(g_phi.norm())
            if args.max_grad_norm > 0.0 and raw_grad_norm > args.max_grad_norm:
                g_phi = g_phi * (args.max_grad_norm / (raw_grad_norm + 1e-6))

            d_phi64, pcg_iters, pcg_res = op.solve_pcg(
                g_phi, max_iters=args.pcg_iters, tol=args.pcg_tol, check_interval=args.pcg_check_interval
            )

            with torch.no_grad():
                Fd64 = op.fvp(d_phi64, include_damp=False)
                kl_quad = max(0.0, 0.5 * float(torch.dot(d_phi64, Fd64)))
                lin_gain = float(torch.dot(g_phi.double(), d_phi64))
                eta_quad = math.sqrt(budget / kl_quad) if (budget > 0.0 and kl_quad > 1e-18 and lin_gain > 0.0) else 0.0
                d_phi = d_phi64.float()

                m_post, v_post, d_post = op.m_out, op.v_out, op.d_orth

                def eval_cand_law_kl(eta_val: float):
                    phi_c = phi_post + eta_val * d_phi
                    with exact_fp32_matmul():
                        m_c, v_c, d_c, *_ = agent.forward_law(x, phi_c, zs=zs_active)
                    kl_j, kl_m, kl_d = exact_joint_sphere_kl_fp64(m_old, v_old, d_old, m_c, v_c, d_c, lay.k_orth)
                    return phi_c, m_c, v_c, d_c, float(kl_j), float(kl_m), float(kl_d)

                feasible = None
                upper = None
                if eta_quad > 0.0:
                    proposed = eta_quad
                    for _ in range(12):
                        _, _, _, _, kl_p, _, _ = eval_cand_law_kl(proposed)
                        if math.isfinite(kl_p) and kl_p <= kl_limit:
                            feasible = proposed
                            break
                        upper = proposed
                        excess = kl_p - start_kl
                        if math.isfinite(kl_p) and excess > 0.0:
                            proposed *= min(0.9, math.sqrt(budget / excess))
                        else:
                            proposed *= 0.5
                    if feasible is not None and upper is None:
                        for _ in range(4):
                            proposed = feasible * 2.0
                            _, _, _, _, kl_p, _, _ = eval_cand_law_kl(proposed)
                            if not math.isfinite(kl_p) or kl_p > kl_limit:
                                upper = proposed
                                break
                            feasible = proposed
                    if feasible is not None and upper is not None:
                        lo, hi = feasible, upper
                        for _ in range(8):
                            mid = 0.5 * (lo + hi)
                            _, _, _, _, kl_m_val, _, _ = eval_cand_law_kl(mid)
                            if math.isfinite(kl_m_val) and kl_m_val <= kl_limit:
                                lo = mid
                            else:
                                hi = mid
                        feasible = lo

                eps_val = torch.randn(args.actor_val_pairs, val_n, lay.action_dim, dtype=torch.float32, device=self.device)
                m_old_val = m_old.index_select(0, val_idx)
                v_old_val = v_old.index_select(0, val_idx)
                base_pairs, base_heads = self._eval_mv_pair_means(x_val, m_old_val, v_old_val, eps_val, val_terms)

                accepted_alpha = 0.0
                accepted_gain = 0.0
                accepted_sem = 0.0
                best_phi = phi_post
                best_m, best_v, best_d = m_post, v_post, d_post
                best_kl_j, best_kl_m, best_kl_d = start_kl, 0.0, 0.0
                best_cand_pairs = None
                best_cand_heads = None

                if feasible is not None and feasible > 0.0:
                    for alpha in (1.0, 0.5, 0.25, 0.125):
                        phi_c, m_c, v_c, d_c, kl_j, kl_m, kl_d = eval_cand_law_kl(alpha * feasible)
                        kl_ok = math.isfinite(kl_j) and kl_j <= kl_budget * 1.005
                        if not kl_ok:
                            continue
                        m_c_val = m_c.index_select(0, val_idx)
                        v_c_val = v_c.index_select(0, val_idx)
                        cand_pairs, cand_heads = self._eval_mv_pair_means(x_val, m_c_val, v_c_val, eps_val, val_terms)
                        pair_diff = cand_pairs - base_pairs
                        gain_val = float(pair_diff.mean())
                        sem_val = float(
                            (pair_diff.double().var(dim=0, unbiased=True).sum() / float(args.actor_val_pairs)).sqrt()
                        ) / float(val_n)
                        if math.isfinite(gain_val) and math.isfinite(sem_val) and gain_val >= -args.actor_gain_se_mult * sem_val:
                            accepted_alpha = alpha
                            accepted_gain = gain_val
                            accepted_sem = sem_val
                            best_phi = phi_c
                            best_m, best_v, best_d = m_c, v_c, d_c
                            best_kl_j, best_kl_m, best_kl_d = kl_j, kl_m, kl_d
                            best_cand_pairs = cand_pairs
                            best_cand_heads = cand_heads
                            break

                if accepted_alpha == 0.0:
                    if switched:
                        m_post_val = m_post.index_select(0, val_idx)
                        v_post_val = v_post.index_select(0, val_idx)
                        post_pairs, _ = self._eval_mv_pair_means(x_val, m_post_val, v_post_val, eps_val, val_terms)
                        pdiff = post_pairs - base_pairs
                        g_post = float(pdiff.mean())
                        s_post = float(
                            (pdiff.double().var(dim=0, unbiased=True).sum() / float(args.actor_val_pairs)).sqrt()
                        ) / float(val_n)
                        if math.isfinite(g_post) and math.isfinite(s_post) and g_post >= -args.actor_gain_se_mult * s_post:
                            accepted_gain, accepted_sem = g_post, s_post
                            kl_pj, kl_pm, kl_pd = exact_joint_sphere_kl_fp64(
                                m_old, v_old, d_old, m_post, v_post, d_post, lay.k_orth
                            )
                            best_kl_j, best_kl_m, best_kl_d = float(kl_pj), float(kl_pm), float(kl_pd)
                        else:
                            best_phi = phi_behavior
                            best_m, best_v, best_d = m_old, v_old, d_old
                            best_kl_j, best_kl_m, best_kl_d = 0.0, 0.0, 0.0
                            for p_act, p_old in zip(agent.actor_encoder.parameters(), enc_behavior):
                                p_act.copy_(p_old)
                            switched = False
                            distill_tau = 0.0
                            if should_distill:
                                self.last_distill_report["zs_switch_accepted"] = 0.0
                                self.last_distill_report["zs_distill_fallback"] = 1.0
                                self.last_distill_report["zs_distill_tau"] = 0.0
                    else:
                        best_kl_j, best_kl_m, best_kl_d = 0.0, 0.0, 0.0

                agent.phi.copy_(best_phi)
                if switched and distill_tau >= 1.0 - 1e-9:
                    self.snapshot_exact_version = encoder_version

                # 3. Pure post-distill Poison-Proof HindsightTrust recording
                if record_hindsight and accepted_alpha > 0.0 and best_cand_pairs is not None and best_cand_heads is not None:
                    m_post_val = m_post.index_select(0, val_idx)
                    v_post_val = v_post.index_select(0, val_idx)
                    if switched:
                        post_pairs_h, post_heads_h = self._eval_mv_pair_means(x_val, m_post_val, v_post_val, eps_val, val_terms)
                        pdiff_h = best_cand_pairs - post_pairs_h
                        g_hat_step = float(pdiff_h.mean())
                        sem_step = float(
                            (pdiff_h.double().var(dim=0, unbiased=True).sum() / float(args.actor_val_pairs)).sqrt()
                        ) / float(val_n)
                        diff_heads_step = best_cand_heads - post_heads_h
                        kl_j_step_t, _, _ = exact_joint_sphere_kl_fp64(
                            m_post, v_post, d_post, best_m, best_v, best_d, lay.k_orth
                        )
                        kl_j_step = float(kl_j_step_t)
                    else:
                        g_hat_step = accepted_gain
                        sem_step = accepted_sem
                        diff_heads_step = best_cand_heads - base_heads
                        kl_j_step = best_kl_j

                    if g_hat_step > max(0.0, args.hindsight_min_g_se * sem_step):
                        phi_half = 0.5 * (phi_post + best_phi)
                        with exact_fp32_matmul():
                            m_h_val, v_h_val, *_ = agent.forward_law(x_val, phi_half, zs=zs_active_val)
                        best_m_val = best_m.index_select(0, val_idx)
                        best_v_val = best_v.index_select(0, val_idx)
                        _, kl_m_half_val, _ = exact_joint_sphere_kl_fp64(
                            m_post_val, v_post_val, None, m_h_val, v_h_val, None, lay.k_orth
                        )
                        _, kl_m_full_val, _ = exact_joint_sphere_kl_fp64(
                            m_post_val, v_post_val, None, best_m_val, best_v_val, None, lay.k_orth
                        )
                        hindsight.record(
                            raw_obs_val,
                            (m_post_val, v_post_val),
                            (m_h_val, v_h_val),
                            (best_m_val, best_v_val),
                            float(kl_m_half_val),
                            float(kl_m_full_val),
                            kl_j_step,
                            g_hat_step,
                            eps_val,
                            diff_heads_step,
                        )
                    else:
                        hindsight.dropped_probes += 1

                # Diagnostics (computed BEFORE post-update activity EMA refresh so KL & S match exactly)
                best_m_v = best_m.index_select(0, val_idx)
                best_v_v = best_v.index_select(0, val_idx)
                sd_new = best_v_v.sqrt()
                a_p = squash_torch(best_m_v + sd_new * eps_val[0], args.squash)
                a_m = squash_torch(best_m_v - sd_new * eps_val[0], args.squash)
                action_std_induced = (0.5 * (a_p - a_m).square().mean()).sqrt()
                a_old_0 = squash_torch(m_old_val + v_old_val.sqrt() * eps_val[0], args.squash)
                da_rms = (a_p - a_old_0).square().mean().sqrt()

                beh_kl = exact_behavior_kl_from_mean_fp64(best_v, best_d, lay.k_orth)
                w1_n, _, w2_n, _, m0_n, tp_n, tr_n, delta_n = lay.split(best_phi)
                w2_h_norm = w2_n[:, : lay.hidden_dim].norm()
                w2_z_norm = w2_n[:, lay.hidden_dim :].norm()
                p_n, _, sigma0_n, alpha_n, _ = agent.variance_weights(tp_n, tr_n)
                v_cv = (best_v.std(dim=0) / best_v.mean(dim=0).clamp_min(1e-12)).mean()
                S_new = best_v / sigma0_n.square().unsqueeze(0).clamp_min(1e-12)
                m_abs = best_m.abs()
                m_p95 = torch.quantile(m_abs.reshape(-1), 0.95)
                sat99_frac = (squash_torch(best_m, args.squash).abs() > 0.99).float().mean()
                with exact_fp32_matmul():
                    zs_fix_val = agent.fixed_encoder.zs(x_val)
                    zs_act_val_now = agent.actor_encoder.zs(x_val)
                    _, _, _, _, _, _, _, _, h2_best, *_ = agent.forward_law(x, best_phi, zs=zs_active)
                actor_enc_lag = (zs_fix_val - zs_act_val_now).square().mean()

                # 4. Post-update activity EMA refresh (keeps E[q_k] = 1.000 identically without breaking KL)
                if update_ema and agent.use_activity_norm:
                    h2_sq_mean = h2_best.square().mean(dim=0)
                    decay = float(args.activity_ema_decay) if self.ema_initialized else 0.0
                    agent.update_activity_ema(h2_sq_mean, decay)
                    self.ema_initialized = True
        finally:
            for p, r in zip(frozen_params, prev_req):
                p.requires_grad_(r)

        drep = self.last_distill_report
        return {
            "actor/kl_joint": torch.tensor(best_kl_j, dtype=torch.float32, device=self.device),
            "actor/kl_mean": torch.tensor(best_kl_m, dtype=torch.float32, device=self.device),
            "actor/kl_delta": torch.tensor(best_kl_d, dtype=torch.float32, device=self.device),
            "actor/kl_radius": torch.tensor(kl_budget, dtype=torch.float32, device=self.device),
            "actor/kl_eps": torch.tensor(hindsight.epsilon, dtype=torch.float32, device=self.device),
            "actor/alpha": torch.tensor(accepted_alpha, dtype=torch.float32, device=self.device),
            "actor/val_gain_qbar": torch.tensor(accepted_gain, dtype=torch.float32, device=self.device),
            "actor/val_sem": torch.tensor(accepted_sem, dtype=torch.float32, device=self.device),
            "actor/raw_grad_norm": torch.tensor(raw_grad_norm, dtype=torch.float32, device=self.device),
            "actor/d_trunk": torch.tensor(op.d_trunk, dtype=torch.float32, device=self.device),
            "actor/d_delta": torch.tensor(op.d_delta_mean, dtype=torch.float32, device=self.device),
            "actor/da_rms": da_rms,
            "actor/pcg_iters": torch.tensor(float(pcg_iters), dtype=torch.float32, device=self.device),
            "actor/pcg_res": torch.tensor(pcg_res, dtype=torch.float32, device=self.device),
            "actor/action_std_induced": action_std_induced,
            "actor/zs_distill_kl_before": torch.tensor(drep["zs_distill_kl_before"], dtype=torch.float32, device=self.device),
            "actor/zs_distill_kl_after": torch.tensor(drep["zs_distill_kl_after"], dtype=torch.float32, device=self.device),
            "actor/zs_distill_kl_m": torch.tensor(drep["zs_distill_kl_m"], dtype=torch.float32, device=self.device),
            "actor/zs_distill_kl_v": torch.tensor(drep["zs_distill_kl_v"], dtype=torch.float32, device=self.device),
            "actor/zs_distill_steps": torch.tensor(drep["zs_distill_steps"], dtype=torch.float32, device=self.device),
            "actor/zs_distill_tau": torch.tensor(drep["zs_distill_tau"], dtype=torch.float32, device=self.device),
            "actor/zs_distill_fallback": torch.tensor(drep["zs_distill_fallback"], dtype=torch.float32, device=self.device),
            "actor/zs_switch_accepted": torch.tensor(drep["zs_switch_accepted"], dtype=torch.float32, device=self.device),
            "sale/actor_encoder_lag": actor_enc_lag,
            "trust/zs_distill_budget": torch.tensor(hindsight.distill_budget, dtype=torch.float32, device=self.device),
            "policy/behavior_kl_from_mean": beh_kl.float(),
            "policy/v_sqrt_mean": best_v.sqrt().mean(),
            "policy/v_sqrt_min": best_v.sqrt().min(),
            "policy/v_sqrt_max": best_v.sqrt().max(),
            "policy/v_cv": v_cv,
            "policy/p_mean": p_n.mean(),
            "policy/sigma0_mean": sigma0_n.mean(),
            "policy/S_mean": S_new.mean(),
            "policy/S_min": S_new.min(),
            "policy/S_max": S_new.max(),
            "policy/alpha_bias_mean": alpha_n[:, -1].mean(),
            "policy/alpha_max_mean": alpha_n.max(dim=-1).values.mean(),
            "policy/alpha_ratio_max_min": (alpha_n.max(dim=-1).values / alpha_n.min(dim=-1).values.clamp_min(1e-12)).mean(),
            "policy/m_p95": m_p95,
            "policy/m_max": m_abs.max(),
            "policy/sat99_frac": sat99_frac,
            "policy/w1_norm": w1_n.norm(),
            "policy/w2_norm": w2_n.norm(),
            "policy/w2_h_norm": w2_h_norm,
            "policy/w2_z_norm": w2_z_norm,
            "policy/m0_norm": m0_n.norm(),
            "policy/delta_norm": delta_n.norm() if delta_n is not None else torch.zeros((), device=self.device),
            "hindsight/a_last": torch.tensor(hindsight.last_a, dtype=torch.float32, device=self.device),
            "hindsight/b_last": torch.tensor(hindsight.last_b, dtype=torch.float32, device=self.device),
            "hindsight/z1_last": torch.tensor(hindsight.last_z1, dtype=torch.float32, device=self.device),
            "hindsight/z2_last": torch.tensor(hindsight.last_z2, dtype=torch.float32, device=self.device),
            "hindsight/g_real": torch.tensor(hindsight.last_g_real, dtype=torch.float32, device=self.device),
            "hindsight/g_half": torch.tensor(hindsight.last_g_half, dtype=torch.float32, device=self.device),
            "hindsight/g_hat": torch.tensor(hindsight.last_g_hat, dtype=torch.float32, device=self.device),
            "hindsight/e_full": torch.tensor(hindsight.last_e_full, dtype=torch.float32, device=self.device),
            "hindsight/e_half": torch.tensor(hindsight.last_e_half, dtype=torch.float32, device=self.device),
            "hindsight/kl_ratio": torch.tensor(hindsight.last_kl_ratio, dtype=torch.float32, device=self.device),
            "hindsight/pess_beta": torch.tensor(critic_trainer.pess_beta, dtype=torch.float32, device=self.device),
            "hindsight/c_cal": torch.tensor(c_cal, dtype=torch.float32, device=self.device),
            "hindsight/share_ema": torch.tensor(
                1.0 if hindsight.share_ema is None else hindsight.share_ema, dtype=torch.float32, device=self.device
            ),
            "hindsight/dropped_probes": torch.tensor(float(hindsight.dropped_probes), dtype=torch.float32, device=self.device),
            "hindsight/outlier_probes": torch.tensor(float(hindsight.outlier_probes), dtype=torch.float32, device=self.device),
        }


def save_checkpoint(
    path: Path,
    args: Args,
    global_step: int,
    iteration: int,
    agent: BayesianZsReadoutAgentV14,
    obs_norm: TrackingPooledObsNorm,
    reason: str,
):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "version": 14,
            "implementation_sha256": IMPLEMENTATION_SHA256,
            "args": vars(args),
            "global_step": int(global_step),
            "iteration": int(iteration),
            "agent": agent.state_dict(),
            "obs_norm": {
                "means": obs_norm.means.copy(),
                "variances": obs_norm.variances.copy(),
                "counts": obs_norm.counts.copy(),
            },
            "checkpoint_reason": reason,
        },
        tmp,
    )
    os.replace(tmp, path)


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("qsd_perceptron_critic_v14 requires CUDA")
    if not (0.0 <= args.trace_lambda <= 1.0):
        raise ValueError("trace_lambda must lie in [0, 1]")
    if not (0.0 < args.rho_min < 1.0):
        raise ValueError("rho_min must lie in (0, 1)")
    if args.init_v0 <= 0.0 or args.tp_damp <= 0.0:
        raise ValueError("init_v0 and tp_damp must be > 0")
    if args.trunk_damp_mult <= 0.0 or args.trunk_width_scale <= 0.0 or args.delta_rel_damp < 0.0:
        raise ValueError("invalid damping parameters")
    if args.delta_beh_kl_coef_ref < 0.0 or args.tr_rel_damp < 0.0 or args.activity_norm_eps <= 0.0:
        raise ValueError("invalid prior/activity_norm parameters")
    if args.zs_distill_steps < 1 or args.zs_distill_cg_iterations < 1 or not (0.0 < args.zs_distill_min_tau <= 1.0):
        raise ValueError("invalid zs_distill parameters")
    if args.env_backend not in {"auto", "native", "threaded", "sync"}:
        raise ValueError("invalid env_backend")
    if args.ensemble_heads < 2:
        raise ValueError("ensemble_heads must be >= 2")
    if args.num_rounds < 1 or args.critic_updates_per_rollout % args.num_rounds != 0:
        raise ValueError("critic_updates_per_rollout must be divisible by num_rounds")
    round_upd = args.critic_updates_per_rollout // args.num_rounds
    if round_upd % args.critic_graph_block_size != 0:
        raise ValueError("per-round critic updates must be divisible by critic_graph_block_size")
    if args.next_policy_samples < 2 or args.next_policy_samples % 2 != 0:
        raise ValueError("next_policy_samples must be an even integer >= 2")
    if args.actor_val_pairs < 2 or args.actor_mean_pairs < 1 or args.actor_indexed_pairs < 1:
        raise ValueError("invalid actor pair counts")
    args.batch_size = args.num_envs * args.num_steps
    return args


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="highest" if args.torch_deterministic else "high",
        allow_tf32=not args.torch_deterministic,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and at least one rollout")

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs") / run_name
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {num: signal.signal(num, request_stop) for num in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for num, handler in previous_handlers.items():
            resources.callback(signal.signal, num, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()),
        )

        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        obs_shape = envs.single_observation_space.shape
        if len(obs_shape) != 1:
            raise ValueError("qsd_perceptron_critic_v14 expects flat observations")

        agent = BayesianZsReadoutAgentV14(envs, args, device)
        rollout_engine = BayesianZsReadoutRolloutEngineV12(agent, args, device)
        buffer = SimpleRecencyLAPBufferV8(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            agent.state_dim,
            agent.action_dim,
            device,
        )
        critic_trainer = PureSALECriticTrainerV9(agent, buffer, args, device)
        actor_trainer = BayesianZsReadoutActorTrainerV14(agent, args, device)
        hindsight = ExactQSDHindsightTrustV13(args)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=False,
            non_blocking=args.non_blocking_transfers,
            fields={"raw_obs": obs_shape, "raw_next": obs_shape},
        )
        resources.callback(transfer.close)

        obs_norm = TrackingPooledObsNorm(args.num_envs, obs_shape)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=None,
                act_fn=rollout_engine.act_warmup,
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
            )
            global_step, suppress = warm.transitions, warm.suppress_mask
            raw_obs_np = obs_norm.raw.copy()
        else:
            raw, _ = envs.reset(seed=args.seed)
            raw_obs_np = np.asarray(raw, dtype=np.float32).copy()
            obs_norm.normalize(raw_obs_np)
            global_step = 0

        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        print(
            f"initialized QSD BayesianZsReadout v14 (Block-Scalar CG): H={args.actor_hidden_dim}, P={agent.layout.param_dim}, "
            f"squash={args.squash}, freeze_tr={args.freeze_theta_r}(actnorm={agent.use_activity_norm},gam={args.theta_r_gamma:.2f}), "
            f"tp_damp={args.tp_damp:.1e}, tw={args.trunk_width_scale}, d_rel={args.delta_rel_damp}, "
            f"d_beh_ref={args.delta_beh_kl_coef_ref}, pairs=({args.actor_mean_pairs}m,{args.actor_indexed_pairs}i,qr={args.qr_orthogonal_z}), "
            f"cg=({args.pcg_iters},{args.zs_distill_cg_iterations}), hist={args.history_span}(dec={args.history_decay}), "
            f"critic_upd={args.critic_updates_per_rollout}",
            flush=True,
        )

        frame_mean = obs_norm.means[0].astype(np.float32).copy()
        frame_std = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32).copy()
        rollout_engine.set_obs_frame(frame_mean, frame_std)
        critic_trainer.set_obs_frame(frame_mean, frame_std)

        prev_done_np = np.zeros(args.num_envs, dtype=np.float32)
        rew_cpu = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
        term_cpu = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
        trunc_cpu = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
        round_updates = args.critic_updates_per_rollout // args.num_rounds
        next_checkpoint = args.checkpoint_interval
        interval_start, interval_step = time.perf_counter(), global_step
        last_saved_step = -1

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break

            with timer.span("rollout", use_cuda=False):
                rollout_engine.begin_rollout()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    cur_raw_obs = raw_obs_np
                    actions = rollout_engine.step_act(step, cur_raw_obs, prev_done_np)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_trans = raw_transition_observations(raw_next, terminated, truncated, infos)
                    obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    rew_f = np.asarray(raw_rewards, dtype=np.float32)
                    term_f = np.asarray(terminated, dtype=np.float32)
                    trunc_f = np.asarray(truncated, dtype=np.float32)
                    rew_cpu[step] = rew_f
                    term_cpu[step] = term_f
                    trunc_cpu[step] = trunc_f
                    transfer.push(step, rew_f, term_f, trunc_f, raw_obs=cur_raw_obs, raw_next=raw_trans)
                    raw_obs_np = np.asarray(raw_next, dtype=np.float32)
                    prev_done_np = np.maximum(term_f, trunc_f)
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        val = float(info["episode"]["r"])
                        writer.add_scalar("charts/episodic_return", val, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        print(f"global_step={global_step}, episodic_return={val}", flush=True)

            with timer.span("targets"), torch.no_grad():
                rollout_engine.upload_rollout()
                batch = transfer.upload()
                b_x = ((batch.fields["raw_obs"].flatten(0, 1) - critic_trainer.obs_mean) / critic_trainer.obs_std).clamp(
                    -10.0, 10.0
                )
                b_act = rollout_engine.rollout_a_unit.reshape(args.batch_size, -1)
                prefit_chunks = []
                for s0 in range(0, args.batch_size, 1024):
                    q_out = agent.q_values(b_x[s0 : s0 + 1024], b_act[s0 : s0 + 1024], target=False)
                    prefit_chunks.append(q_out.mean(dim=0))
                prefit_v_np = torch.cat(prefit_chunks, dim=0).view(args.num_steps, args.num_envs).cpu().numpy()
                boot_np = np.concatenate((prefit_v_np[1:], prefit_v_np[-1:]), axis=0)
                mc_ret_np = compute_mc_returns_np(rew_cpu, term_cpu, trunc_cpu, boot_np, args.gamma)
                prefit_ev = explained_variance(
                    torch.as_tensor(prefit_v_np.reshape(-1), device=device),
                    torch.as_tensor(mc_ret_np.reshape(-1), device=device),
                )

                frame_mean = obs_norm.means[0].astype(np.float32).copy()
                frame_std = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32).copy()
                rollout_engine.set_obs_frame(frame_mean, frame_std)
                critic_trainer.set_obs_frame(frame_mean, frame_std)

                buffer.add_rollout(
                    batch.fields["raw_obs"],
                    batch.fields["raw_next"],
                    rollout_engine.rollout_a_unit,
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
                )

            if stopping["signal"] is not None:
                break

            actor_ready = critic_trainer.updates > 0
            critic_metrics_acc = torch.zeros_like(critic_trainer.block_metrics)
            actor_metrics = {}
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    cm_rnd, _ = critic_trainer.train_round(round_updates)
                    critic_metrics_acc.add_(cm_rnd / float(args.num_rounds))
                with timer.span("update"):
                    last_round = rnd == (args.num_rounds - 1)
                    if last_round:
                        hindsight.update(actor_trainer._eval_mv_heads, critic_trainer.obs_mean, critic_trainer.obs_std)
                        beta_pess, pess_gate = hindsight.pessimism()
                        critic_trainer.set_pessimism(beta_pess, pess_gate)
                    if actor_ready:
                        actor_metrics = actor_trainer.update(
                            buffer,
                            critic_trainer,
                            hindsight,
                            record_hindsight=last_round,
                            skip_distill=(rnd > 0),
                            update_ema=last_round,
                        )

            with timer.span("diagnostics"), torch.no_grad():
                diag = {
                    **{f"critic/{name}": val for name, val in zip(critic_trainer.metric_names, critic_metrics_acc)},
                    "critic/prefit_ev": prefit_ev,
                    **actor_metrics,
                }
                scalars = gather_metrics(diag)

            now = time.perf_counter()
            sps = int((global_step - interval_step) / max(now - interval_start, 1e-6))
            interval_start, interval_step = now, global_step
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("training/critic_updates", critic_trainer.updates, global_step)
            writer.add_scalar("training/target_version", critic_trainer.target_version, global_step)
            for tag, val in scalars.items():
                writer.add_scalar(tag, val, global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()

            if iteration <= 6 or iteration % 10 == 0:
                print(
                    f"iter={iteration} step={global_step} sps={sps} "
                    f"kl={scalars.get('actor/kl_joint', 0.0):.4f}(m={scalars.get('actor/kl_mean', 0.0):.3f},d={scalars.get('actor/kl_delta', 0.0):.3f})/{scalars.get('actor/kl_radius', 0.0):.3f} "
                    f"eps={scalars.get('actor/kl_eps', 0.0):.3f} ef/eh={scalars.get('hindsight/kl_ratio', 4.0):.2f} "
                    f"dist={scalars.get('actor/zs_distill_kl_before', 0.0):.1f}->{scalars.get('actor/zs_distill_kl_after', 0.0):.4f}(t={scalars.get('actor/zs_distill_tau', 0.0):.3f},s={scalars.get('actor/zs_distill_steps', 0.0):.0f}) "
                    f"lag={scalars.get('sale/actor_encoder_lag', 0.0):.3f} "
                    f"beh_kl={scalars.get('policy/behavior_kl_from_mean', 0.0):.2f}(dn={scalars.get('policy/delta_norm', 0.0):.1f}) "
                    f"cg={scalars.get('actor/pcg_iters', 0.0):.0f}({scalars.get('actor/pcg_res', 0.0):.1e}) "
                    f"v_sd={scalars.get('policy/v_sqrt_mean', 0.0):.3f}(S={scalars.get('policy/S_mean', 1.0):.2f},ar={scalars.get('policy/alpha_ratio_max_min', 1.0):.1f}) "
                    f"astd={scalars.get('actor/action_std_induced', 0.0):.3f} "
                    f"w2h={scalars.get('policy/w2_h_norm', 0.0):.1f} w2z={scalars.get('policy/w2_z_norm', 0.0):.1f} "
                    f"B={scalars.get('hindsight/b_last', 0.5):.2f}(out={scalars.get('hindsight/outlier_probes', 0.0):.0f}) "
                    f"td={scalars['critic/absolute_td']:.2f} beta={scalars.get('hindsight/pess_beta', 0.0):.2f} "
                    f"ccal={scalars.get('hindsight/c_cal', 1.0):.2f}",
                    flush=True,
                )

            if args.save_model and args.checkpoint_interval > 0 and global_step >= next_checkpoint:
                save_checkpoint(
                    run_dir / f"checkpoint_{global_step}.pt", args, global_step, iteration, agent, obs_norm, "periodic"
                )
                last_saved_step = global_step
                next_checkpoint += args.checkpoint_interval

        if args.save_model and global_step > 0:
            reason = "signal" if stopping["signal"] is not None else "final"
            if last_saved_step != global_step:
                save_checkpoint(run_dir / f"checkpoint_{global_step}.pt", args, global_step, iteration, agent, obs_norm, reason)
            save_checkpoint(run_dir / "checkpoint.pt", args, global_step, iteration, agent, obs_norm, reason)
            print(f"saved final checkpoint ({reason}) at global_step={global_step}", flush=True)


if __name__ == "__main__":
    main()
