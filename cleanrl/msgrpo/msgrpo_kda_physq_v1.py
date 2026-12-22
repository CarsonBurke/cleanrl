# Multi-Span-Batch GRPO Fork 2E: Physics-Factored Batch-History TD(0) Q + All-Actions Beta PPO.
#
# Core insight: Model-free Q(s, a) regression onto delta_t = r + gamma V_hat(s') - V_hat(s) hits a sigma_a^2 wall
# because O(1) drift s'-s = dt*v(s) injects O(1) state-error variance Var(gamma e_V(s') - e_V(s)) >> Var(A^pi).
# Factoring TD(0) Q through the physical transition completely eliminates that wall:
#   Q_hat(s, a) = r_hat(s, a) + gamma * (1 - p_term_hat(s, a)) * V_LSTD(s + Delta_s_hat(s, a))
# 1. Exact proven V_LSTD(D=128, M_v=4, meta-LOO Cholesky, u_b(s') epistemic_coef=0.05; 8,755 / 63.7k SPS) untouched.
# 2. Vectorized twin dynamics ensemble (2 x [256, 256] LN+SiLU, eager GPU -> 0 extra compile host RAM!) trained on
#    M_dyn=8 policy-invariant batch history re-normalized with current PooledObsNorm (zero obs_norm drift, exact
#    boundary final_observation handling, per-dim standardized Delta_s Huber + stationary raw_r MSE).
# 3. Same-state comparison Q_hat(s, a_1) - Q_hat(s, a_2) cancels O(1) drift identically (SNR independent of sigma_a!)
#    and extends cleanly to H-step deterministic-mu_b lookahead (H=1 exact TD(0) Q, H=3 multi-step physics lookahead).
# 4. Unified Blended + Exact Unbiased All-Actions Beta PPO (K=8 RLOO draws, ZERO kl_wall, ZERO dQ/da exploitation).
import math
import os
import random
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.awr.ppo_continuous_action_ppo_sepclip_control_v1 import ResidualHostMirror
from cleanrl.msgrpo.msgrpo_kda_lstd_v1 import ActorOnlyAgent, DeepKernelKDALSTD
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
    device_minibatches,
    explained_variance,
    gather_metrics,
    get_gae_fn,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm, PooledRewardNorm

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    capture_video: bool = False
    save_model: bool = False

    # Base matched apples-to-apples to msgrpo_kda_lstd_ucb_v1 (8,755 / 6,307 AUC / 63.7k SPS)
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    learning_rate: float = 0.0024
    phi_lr: float = 0.001
    dyn_lr: float = 0.001
    num_envs: int = 16
    num_steps: int = 1024
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 1
    update_epochs: int = 10
    norm_adv: bool = False
    clip_coef: float = 0.2
    clip_coef_upper: float = 0.2
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    # Proven KDA-LSTD(lambda) Value Base (100% unchanged from msgrpo_kda_lstd_ucb_v1!)
    kda_dim: int = 128
    kda_hidden: int = 128
    kda_span: int = 4
    kda_decay: float = 0.5
    lstd_lambda: float = 0.02
    phi_ridge_lambda: float = 0.1
    phi_steps: int = 4
    epistemic_coef: float = 0.05
    epistemic_lambda: float = 0.1

    # Physics-Factored Batch-History Dynamics Ensemble (M_dyn=8 policy-invariant span, eager GPU!)
    dyn_hidden: int = 256
    dyn_span: int = 8
    """number of recent batches kept on GPU for policy-invariant physics training (131k transitions)"""
    dyn_steps: int = 24
    """eager GPU AdamW steps per iteration (64 on iter 1)"""
    dyn_init_steps: int = 64
    dyn_mb_size: int = 2048
    dyn_weight_decay: float = 1e-4
    dyn_huber_delta: float = 2.0
    horizon_h: int = 1
    """physics lookahead horizon: H=1 exact TD(0) Q; H=3 deterministic-mu_b 3-step physics lookahead"""

    # Unified Blended + Exact Unbiased All-Actions Beta PPO (ZERO kl_wall, ZERO dQ/da!)
    q_alpha: float = 0.0
    """blend fraction onto Q_hat: 0.0 = exact unbiased CV-PPO, 0.7 = 11x less N_future var + 30% A_GAE anchor, 1.0 = pure"""
    k_actions: int = 8
    """fresh on-policy Beta draws a_k ~ pi_b(.|s_t) per state for RLOO All-Actions PPO"""

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def _build_next_obs_tn(
    obs_tn: torch.Tensor,
    tail_obs_n: torch.Tensor,
    bound_obs: torch.Tensor,
    bound_slots: torch.Tensor,
) -> torch.Tensor:
    """Exact post-step next observation (T, N, O) respecting tail_obs and boundary final_observation."""
    T, N, obs_dim = obs_tn.shape
    next_obs = torch.empty_like(obs_tn)
    if T > 1:
        next_obs[:-1] = obs_tn[1:]
    next_obs[-1] = tail_obs_n
    if bound_slots.numel() > 0:
        next_obs.view(T * N, obs_dim)[bound_slots] = bound_obs
    return next_obs


def _renorm_obs(raw_obs: torch.Tensor, mu: torch.Tensor, inv_std: torch.Tensor, clip_val: float = 10.0) -> torch.Tensor:
    """Re-normalize raw observations on GPU under current PooledObsNorm stats (zero obs_norm drift across span)."""
    return ((raw_obs - mu) * inv_std).clamp(-clip_val, clip_val)


class EnsembleLinear(nn.Module):
    """Batched 2-member ensemble Linear using single torch.bmm."""

    def __init__(self, num_members: int, in_dim: int, out_dim: int, std: float = math.sqrt(2.0)):
        super().__init__()
        weight = torch.empty((num_members, in_dim, out_dim), dtype=torch.float32)
        for m in range(num_members):
            w_m = torch.empty((out_dim, in_dim), dtype=torch.float32)
            nn.init.orthogonal_(w_m, gain=std)
            weight[m].copy_(w_m.T)
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.zeros((num_members, 1, out_dim), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class EnsembleLayerNorm(nn.Module):
    """Per-member LayerNorm over last dim for (E, B, D) ensemble activations."""

    def __init__(self, num_members: int, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones((num_members, 1, dim), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros((num_members, 1, dim), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.dim,), eps=self.eps) * self.weight + self.bias


class TwinPhysicsModel(nn.Module):
    """Vectorized E=2 Dynamics + Stationary Raw-Reward + Termination ensemble (eager GPU -> 0 extra compile RAM).

    Predicts (Delta_s_norm = u_ds * ds_scale, raw_r, term_logit) from (s_norm, a_env in [-1, 1]^A).
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        out_dim = self.obs_dim + 2
        self.fc1 = EnsembleLinear(2, obs_dim + act_dim, hidden, std=math.sqrt(2.0))
        self.ln1 = EnsembleLayerNorm(2, hidden)
        self.fc2 = EnsembleLinear(2, hidden, hidden, std=math.sqrt(2.0))
        self.ln2 = EnsembleLayerNorm(2, hidden)
        self.head = EnsembleLinear(2, hidden, out_dim, std=0.01)
        self.register_buffer("ds_scale", torch.ones((obs_dim,), dtype=torch.float32))
        self.register_buffer("r_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("scales_ready", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def update_scales(self, ds_true_flat: torch.Tensor, raw_r_flat: torch.Tensor):
        """Update slow EMA output scales (init on Iter 1 so Delta_s dims & raw_r are O(1) from step 0!)."""
        batch_ds_std = ds_true_flat.std(dim=0, unbiased=False).clamp(min=0.02)
        batch_r_std = raw_r_flat.std(unbiased=False).clamp(min=0.1)
        if not bool(self.scales_ready.item()):
            self.ds_scale.copy_(batch_ds_std)
            self.r_scale.copy_(batch_r_std)
            self.scales_ready.fill_(True)
        else:
            self.ds_scale.mul_(0.95).add_(batch_ds_std, alpha=0.05)
            self.r_scale.mul_(0.95).add_(batch_r_std, alpha=0.05)

    def forward(self, s_norm: torch.Tensor, a_env: torch.Tensor):
        """s_norm: (2, B, O), a_env: (2, B, A) -> (ds_hat (2,B,O), r_raw_hat (2,B), term_logit (2,B))."""
        x = torch.cat((s_norm, a_env), dim=-1)
        h = F.silu(self.ln1(self.fc1(x)))
        h = F.silu(self.ln2(self.fc2(h)))
        out = self.head(h)
        ds_hat = out[..., : self.obs_dim] * self.ds_scale
        r_raw_hat = out[..., self.obs_dim] * self.r_scale
        term_logit = out[..., self.obs_dim + 1]
        return ds_hat, r_raw_hat, term_logit

    def loss_step(
        self,
        s_mb: torch.Tensor,
        a_mb: torch.Tensor,
        ds_true: torch.Tensor,
        r_true: torch.Tensor,
        term_true: torch.Tensor,
        inv_ds_std: torch.Tensor,
        inv_r_std: torch.Tensor,
        huber_delta: float,
    ) -> torch.Tensor:
        """Per-dim standardized Huber on Delta_s + standardized MSE on raw_r + BCE on terms."""
        ds_hat, r_hat, term_logit = self.forward(s_mb, a_mb)
        loss_ds = F.huber_loss(ds_hat * inv_ds_std, ds_true * inv_ds_std, delta=huber_delta)
        loss_r = 0.5 * ((r_hat - r_true) * inv_r_std).pow(2).mean()
        loss_term = 0.1 * F.binary_cross_entropy_with_logits(term_logit, term_true)
        return loss_ds + loss_r + loss_term


@torch.no_grad()
def evaluate_factored_q_and_diagnostics(
    agent: ActorOnlyAgent,
    kda_lstd: DeepKernelKDALSTD,
    dyn_model: TwinPhysicsModel,
    s0_norm_tn: torch.Tensor,
    s1_norm_true_tn: torch.Tensor,
    raw_r_true_tn: torch.Tensor,
    native_tn: torch.Tensor,
    alpha_cur_tn: torch.Tensor,
    beta_cur_tn: torch.Tensor,
    w_loo: torch.Tensor,
    adv_ext_tn: torch.Tensor,
    cur_rew_inv_std: float,
    args: Args,
):
    """Strictly causal OOS dynamics check + H-step physics-factored Q_hat^{(H)} evaluation on [a_t, a_1..a_K]."""
    T, N, obs_dim = s0_norm_tn.shape
    act_dim = native_tn.shape[-1]
    B = T * N
    K = int(args.k_actions)
    H = int(args.horizon_h)
    device = s0_norm_tn.device

    # 1. Sample K fresh on-policy Beta draws a_k ~ pi_b(.|s_t) & stack [a_t, a_1..a_K]
    a_k_tn = Beta(alpha_cur_tn, beta_cur_tn, validate_args=False).sample((K,)).clamp(1e-6, 1.0 - 1e-6)  # (K, T, N, A)
    a0_nat_all = torch.cat((native_tn.unsqueeze(0), a_k_tn), dim=0)  # (K+1, T, N, A)
    a0_env_all = agent.action_low + a0_nat_all * agent.action_scale  # physical [-1, 1]^A

    M_tot = (K + 1) * B
    s_h = s0_norm_tn.unsqueeze(0).expand(K + 1, T, N, obs_dim).reshape(1, M_tot, obs_dim).expand(2, M_tot, obs_dim).contiguous()
    a_h = a0_env_all.reshape(1, M_tot, act_dim).expand(2, M_tot, act_dim).contiguous()

    ret = torch.zeros((2, M_tot), dtype=torch.float32, device=device)
    disc = torch.ones((2, M_tot), dtype=torch.float32, device=device)
    ds0_real_both = None
    r0_real_both = None

    for h in range(H):
        ds_h, r_raw_h, term_logit_h = dyn_model(s_h, a_h)
        if h == 0:
            ds0_real_both = ds_h[:, :B]  # (2, B, O) on realized (s_t, a_t) for strict OOS R^2!
            r0_real_both = r_raw_h[:, :B]  # (2, B)
        ret = ret + disc * (r_raw_h * float(cur_rew_inv_std))
        disc = disc * (args.gamma * (1.0 - torch.sigmoid(term_logit_h)))
        s_h = (s_h + ds_h).clamp(-10.0, 10.0)
        if h + 1 < H:
            # Deterministic mean continuation mu_b(s_h) -> ZERO extra N_future variance!
            alp_h, bet_h = agent.get_policy(s_h.reshape(2 * M_tot, obs_dim))
            mu_h = (alp_h / (alp_h + bet_h)).view(2, M_tot, act_dim)
            a_h = agent.action_low + mu_h * agent.action_scale

    # Terminal bootstrap via exact LOO V_LSTD(s_H) using env e's own w_loo[e] (zero env-e leak!)
    phi_H = kda_lstd.encode(s_h.reshape(2 * M_tot, obs_dim)).view(2, K + 1, T, N, kda_lstd.feat_dim)
    v_H = torch.einsum("nd,ektnd->ektn", w_loo, phi_H)  # (2, K+1, T, N)
    ret_tn = ret.view(2, K + 1, T, N)
    disc_tn = disc.view(2, K + 1, T, N)
    v_boot_tn = disc_tn * v_H
    q_both = ret_tn + v_boot_tn  # (2, K+1, T, N)
    q_mean = 0.5 * (q_both[0] + q_both[1])  # (K+1, T, N)

    # Centered A_Q_real (strictly independent of a_t!) and exact RLOO Bessel-corrected A_k
    q_real = q_mean[0]  # (T, N)
    q_k = q_mean[1:]  # (K, T, N)
    q_bar = q_k.mean(dim=0)  # (T, N)
    a_q_real_tn = q_real - q_bar  # (T, N)
    bessel = float(K) / float(max(K - 1, 1))
    adv_k_flat = (bessel * (q_k - q_bar.unsqueeze(0))).reshape(K, B).contiguous()
    a_k_flat = a_k_tn.reshape(K, B, act_dim).contiguous()

    # Decisive Diagnostics:
    # 1. Strictly OOS dynamics accuracy on realized (s_t, a_t) BEFORE updating dyn_model on batch b!
    ds_true = (s1_norm_true_tn - s0_norm_tn).reshape(B, obs_dim)
    ds_pred = 0.5 * (ds0_real_both[0] + ds0_real_both[1])
    # Per-dim true MSE-based OOS R^2 on Delta_s (catches both variance error AND systematic mean drift!)
    dim_var = ds_true.var(dim=0, unbiased=False).clamp(min=1e-6)
    r2_ds_oos = (1.0 - (ds_true - ds_pred).pow(2).mean(dim=0) / dim_var).mean()
    r_pred = 0.5 * (r0_real_both[0] + r0_real_both[1])
    r2_r_oos = explained_variance(r_pred, raw_r_true_tn.reshape(-1))
    disagree_s = (ds0_real_both[0] - ds0_real_both[1]).pow(2).mean().sqrt()

    # 2. Oracle signal meter vs A_GAE_ext: total A_Q, reward component only, and V_LSTD(s_H) component only!
    def _corr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        xc = x.reshape(-1) - x.mean()
        yc = y.reshape(-1) - y.mean()
        return (xc * yc).sum() / (torch.sqrt(xc.pow(2).sum() * yc.pow(2).sum()) + 1e-8)

    r_mean_tn = 0.5 * (ret_tn[0] + ret_tn[1])
    vb_mean_tn = 0.5 * (v_boot_tn[0] + v_boot_tn[1])
    a_r_real = r_mean_tn[0] - r_mean_tn[1:].mean(dim=0)
    a_v_real = vb_mean_tn[0] - vb_mean_tn[1:].mean(dim=0)

    corr_aq_gae = _corr(a_q_real_tn, adv_ext_tn)
    corr_r_gae = _corr(a_r_real, adv_ext_tn)
    corr_vnext_gae = _corr(a_v_real, adv_ext_tn)

    aq_std = a_q_real_tn.std(unbiased=False)
    # Action-centered twin disagreement (excludes shared state-level Q offset!)
    a_q_both_real = q_both[:, 0] - q_both[:, 1:].mean(dim=1)  # (2, T, N)
    disagree_q = (a_q_both_real[0] - a_q_both_real[1]).std(unbiased=False) / (aq_std + 1e-6)

    # 3. Zero-autograd spatial roughness of V_LSTD along on-policy action pairs (k=1 vs k=2)
    s_H_view = s_h[0].view(K + 1, T, N, obs_dim)
    dv_pair = (v_H[0, 1] - v_H[0, 2]).pow(2).mean().sqrt()
    ds_pair = (s_H_view[1] - s_H_view[2]).pow(2).sum(dim=-1).mean().sqrt()
    v_act_lipschitz = dv_pair / (ds_pair + 1e-6)

    # 4. Optimal finite-K unbiased CV coefficient: c_K = ((K+1)/K) / (1 + 1/K + 1/(K-1))
    aq_c = a_q_real_tn.reshape(-1) - a_q_real_tn.mean()
    gae_c = adv_ext_tn.reshape(-1) - adv_ext_tn.mean()
    cov_aq_gae = (aq_c * gae_c).mean()
    var_aq = aq_c.pow(2).mean()
    c_k = ((K + 1.0) / K) / (1.0 + 1.0 / K + 1.0 / max(K - 1, 1))
    eta_cv = torch.nan_to_num(c_k * cov_aq_gae / (var_aq + 1e-6), nan=0.0).clamp(0.0, 1.0)

    diag = {
        "r2_ds_oos": r2_ds_oos,
        "r2_r_oos": r2_r_oos,
        "disagree_s": disagree_s,
        "disagree_q": disagree_q,
        "corr_aq_gae": corr_aq_gae,
        "corr_r_gae": corr_r_gae,
        "corr_vnext_gae": corr_vnext_gae,
        "v_act_lipschitz": v_act_lipschitz,
        "aq_std": aq_std,
        "eta_cv": eta_cv,
    }
    return diag, a_q_real_tn.contiguous(), a_k_flat, adv_k_flat


def ppo_all_actions_actor_loss(
    agent: ActorOnlyAgent,
    observations: torch.Tensor,
    native_actions: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages_real: torch.Tensor,
    a_k_actions: torch.Tensor,
    old_logprobs_k: torch.Tensor,
    advantages_k: torch.Tensor,
    eta_k: torch.Tensor,
    args: Args,
):
    """Beta-native All-Actions PPO / Blended CV-PPO (ZERO kl_wall, ZERO dQ/da!)."""
    alpha, beta = agent.get_policy(observations)
    dist = Beta(alpha, beta, validate_args=False)
    entropy = (dist.entropy() + agent.log_action_scale).sum(-1)

    newlp_real = (dist.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    logratio_real = newlp_real - old_logprobs
    ratio_real = logratio_real.exp()
    pg_real_1 = -advantages_real * ratio_real
    pg_real_2 = -advantages_real * torch.clamp(ratio_real, 1.0 - args.clip_coef, 1.0 + args.clip_coef_upper)
    pg_real = torch.max(pg_real_1, pg_real_2).mean()

    dist_k = Beta(alpha.unsqueeze(0), beta.unsqueeze(0), validate_args=False)
    newlp_k = (dist_k.log_prob(a_k_actions) - agent.log_action_scale).sum(-1)  # (K, B)
    logratio_k = newlp_k - old_logprobs_k
    ratio_k = logratio_k.exp()
    pg_k_1 = -advantages_k * ratio_k
    pg_k_2 = -advantages_k * torch.clamp(ratio_k, 1.0 - args.clip_coef, 1.0 + args.clip_coef_upper)
    pg_k = torch.max(pg_k_1, pg_k_2).mean()

    with torch.no_grad():
        old_approx_kl = (-logratio_real).mean()
        approx_kl = ((ratio_real - 1.0) - logratio_real).mean()
        clipfrac_real = ((ratio_real < 1.0 - args.clip_coef) | (ratio_real > 1.0 + args.clip_coef_upper)).float().mean()
        clipfrac_k = ((ratio_k < 1.0 - args.clip_coef) | (ratio_k > 1.0 + args.clip_coef_upper)).float().mean()

    pg_loss = pg_real + eta_k * pg_k
    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss
    metrics = torch.stack((pg_loss, pg_real, pg_k, entropy_loss, old_approx_kl, approx_kl, clipfrac_real, clipfrac_k)).detach()
    return loss, metrics


def make_training_env(args: Args):
    if args.env_backend not in ("auto", "native"):
        raise ValueError(f"msgrpo_kda_physq_v1 requires env_backend in ('auto', 'native'), got {args.env_backend}")
    if args.env_id not in NATIVE_TASKS:
        raise ValueError(f"msgrpo_kda_physq_v1 targets native MuJoCo tasks ({sorted(NATIVE_TASKS)})")
    return make_mujoco_vector_env(args.env_id, args.num_envs, num_threads=min(args.env_threads, args.num_envs))


def validate_args(args: Args) -> Args:
    args.batch_size = args.num_envs * args.num_steps
    if args.num_minibatches < 1 or args.batch_size % args.num_minibatches != 0:
        raise ValueError("num_minibatches must evenly divide batch_size")
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0 or not args.cuda:
        raise ValueError("invalid batch/cuda configuration")
    if args.num_envs < 2:
        raise ValueError("LOO LSTD requires num_envs >= 2")
    if args.norm_adv:
        raise ValueError("msgrpo_kda_physq_v1 requires --no-norm-adv")
    if not (0.0 <= args.q_alpha <= 1.0):
        raise ValueError("q_alpha must be in [0, 1]")
    if args.horizon_h < 1 or args.k_actions < 2 or args.dyn_steps < 1 or args.dyn_span < 1:
        raise ValueError("invalid horizon_h / k_actions / dyn_steps / dyn_span")
    return args


def main():
    args = validate_args(tyro.cli(Args))
    configure_runtime(cudnn_deterministic=args.torch_deterministic,
                      matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts else 0
    warmup_transitions = args.num_envs * horizon
    args.num_iterations = (args.total_timesteps - warmup_transitions) // args.batch_size

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
        envs = make_training_env(args)
        resources.callback(envs.close)
        agent = ActorOnlyAgent(envs).to(device)
        kda_lstd = DeepKernelKDALSTD(
            obs_dim=agent.obs_dim,
            num_steps=args.num_steps,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            feat_dim=args.kda_dim,
            hidden_dim=args.kda_hidden,
            lstd_lambda=args.lstd_lambda,
            phi_ridge_lambda=args.phi_ridge_lambda,
        ).to(device)
        dyn_model = TwinPhysicsModel(
            obs_dim=agent.obs_dim,
            act_dim=agent.action_dim,
            hidden=args.dyn_hidden,
        ).to(device)

        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()

        actor_params = tuple(agent.parameters())
        phi_params = tuple(kda_lstd.parameters())
        dyn_params = tuple(dyn_model.parameters())
        actor_opt = optim.Adam(actor_params, lr=args.learning_rate, eps=1e-5, fused=True)
        phi_opt = optim.Adam(phi_params, lr=args.phi_lr, eps=1e-5, fused=True)
        dyn_opt = optim.AdamW(dyn_params, lr=args.dyn_lr, weight_decay=args.dyn_weight_decay, eps=1e-5, fused=True)

        def rollout_stats(observations, native):
            alpha, beta = agent.get_policy(observations)
            return agent.action_logprob(alpha, beta, native), alpha, beta

        def actor_loss_model(obs, nat, old_lp, adv_r, ak, old_lpk, adv_k, eta_k):
            return ppo_all_actions_actor_loss(agent, obs, nat, old_lp, adv_r, ak, old_lpk, adv_k, eta_k, args)

        # Keep actor_loss_model as the ONLY compiled fwd+bwd graph (dyn_model runs eager -> <1.8G CPU RSS!)
        if args.compile:
            rollout_stats = graph_compile(rollout_stats)
            actor_loss_model = torch.compile(actor_loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)

        obs_shape = envs.single_observation_space.shape
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)
        action_low, action_high = (b.cpu().numpy() for b in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device,
            non_blocking=args.non_blocking_transfers,
            fields={
                "observations": obs_shape,
                "raw_observations": obs_shape,
                "native_actions": (agent.action_dim,),
                "raw_rewards": (),
            },
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        raw_boundaries = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = PooledObsNorm(args.num_envs, obs_shape)
        rew_norm = PooledRewardNorm(args.num_envs, args.gamma)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        dyn_rng = torch.Generator(device=device).manual_seed(args.seed + 3037)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 8), device=device)
        grad_norms = torch.empty((max_updates,), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(observations)[1]

        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm,
                act_fn=warmup_action, horizon=horizon, phase_offsets=phases, seed=args.seed,
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
            # Reconstruct step-0 raw_obs cleanly from warmup's final pooled stats (exact for all non-clipped dims)
            raw_next_obs_np = (
                next_obs_np.astype(np.float64) * np.sqrt(obs_norm.variances[0] + obs_norm.epsilon) + obs_norm.means[0]
            ).astype(np.float32)
        else:
            raw_next_obs_np, _ = envs.reset(seed=args.seed)
            raw_next_obs_np = np.asarray(raw_next_obs_np, dtype=np.float32)
            next_obs_np, global_step = obs_norm.normalize(raw_next_obs_np), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step
        v_ring_buf: deque = deque()
        dyn_ring_buf: deque = deque()
        obs_clip = float(obs_norm.clip) if obs_norm.clip is not None else 10.0

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / args.num_iterations
                actor_opt.param_groups[0]["lr"] = frac * args.learning_rate
                phi_opt.param_groups[0]["lr"] = frac * args.phi_lr
                dyn_opt.param_groups[0]["lr"] = max(0.1, frac) * args.dyn_lr
            bootstraps.reset()
            raw_boundaries.reset()
            host_actor.refresh()

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    raw_obs_step = raw_next_obs_np
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    # Capture exact pre-reset raw final_observation ONLY on boundary steps (zero overhead otherwise!)
                    if np.count_nonzero(terms) or np.count_nonzero(truncs):
                        bounds = np.logical_or(terms, truncs)
                        raw_trans = np.array(raw_obs, dtype=np.float32, copy=True)
                        finals = infos.get("final_observation")
                        if finals is not None:
                            for idx_b in np.flatnonzero(bounds):
                                if finals[idx_b] is not None:
                                    raw_trans[idx_b] = np.asarray(finals[idx_b], dtype=np.float32)
                        raw_boundaries.push_normalized(step, bounds, raw_trans)
                    raw_next_obs_np = np.asarray(raw_obs, dtype=np.float32)
                    transfer.push(
                        step, reward, terms, truncs,
                        observations=obs_step,
                        raw_observations=raw_obs_step,
                        native_actions=native,
                        raw_rewards=np.asarray(raw_reward, dtype=np.float32),
                    )
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        episode_return = float(info["episode"]["r"])
                        print(f"global_step={global_step}, episodic_return={episode_return}")
                        writer.add_scalar("charts/episodic_return", episode_return, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            # 1. Exact KDA-LSTD(lambda) V(s) (100% unchanged core!) + Physics-Factored Q_hat^{(H)} evaluation
            with timer.span("kda_lstd"), torch.no_grad():
                batch = transfer.upload()
                obs_tn = batch.fields["observations"].clone()
                raw_obs_tn = batch.fields["raw_observations"].clone()
                native_tn = batch.fields["native_actions"].clone()
                raw_rew_tn = batch.fields["raw_rewards"].clone()
                b_obs = obs_tn.flatten(0, 1)
                b_native = native_tn.flatten(0, 1)
                b_logprobs, b_alpha_old, b_beta_old = rollout_stats(b_obs, b_native)
                b_logprobs = b_logprobs.clone()
                b_alpha_old = b_alpha_old.clone()
                b_beta_old = b_beta_old.clone()
                alpha_cur_tn = b_alpha_old.view(args.num_steps, args.num_envs, agent.action_dim)
                beta_cur_tn = b_beta_old.view(args.num_steps, args.num_envs, agent.action_dim)

                _, trunc_slots = bootstraps.entries(device)
                trunc_slots = trunc_slots.clone()
                raw_tail_obs = torch.as_tensor(raw_next_obs_np, dtype=torch.float32, device=device)
                raw_b_obs, raw_b_slots = raw_boundaries.entries(device)
                raw_next_obs_tn = _build_next_obs_tn(raw_obs_tn, raw_tail_obs, raw_b_obs, raw_b_slots)

                # Snapshot current PooledObsNorm stats on GPU for drift-free re-normalization across span!
                mu_obs_t = torch.as_tensor(obs_norm.means[0], dtype=torch.float32, device=device)
                inv_std_obs_t = torch.as_tensor(
                    1.0 / np.sqrt(obs_norm.variances[0] + obs_norm.epsilon), dtype=torch.float32, device=device
                )
                s0_cur_norm_tn = _renorm_obs(raw_obs_tn, mu_obs_t, inv_std_obs_t, obs_clip)
                s1_cur_norm_tn = _renorm_obs(raw_next_obs_tn, mu_obs_t, inv_std_obs_t, obs_clip)
                cur_rew_inv_std = float(1.0 / math.sqrt(float(rew_norm.variances[0]) + rew_norm.epsilon))

                # Re-normalize V_LSTD ring_buf entries into current obs_norm coordinates (fixes early-iter drift too!)
                v_ring_view = deque()
                for rec in v_ring_buf:
                    v_ring_view.append({
                        "obs": _renorm_obs(rec["raw_obs"], mu_obs_t, inv_std_obs_t, obs_clip),
                        "tail_obs": _renorm_obs(rec["raw_tail_obs"], mu_obs_t, inv_std_obs_t, obs_clip),
                        "trunc_obs": _renorm_obs(rec["raw_trunc_obs"], mu_obs_t, inv_std_obs_t, obs_clip)
                        if rec["raw_trunc_obs"].numel() > 0 else rec["raw_trunc_obs"],
                        "trunc_slots": rec["trunc_slots"],
                        "rewards": rec["rewards"],
                        "terms": rec["terms"],
                        "truncs": rec["truncs"],
                        "gae_returns": rec["gae_returns"],
                        "rew_inv_std": rec["rew_inv_std"],
                    })

                tail_cur_norm = _renorm_obs(raw_tail_obs, mu_obs_t, inv_std_obs_t, obs_clip)
                trunc_cur_norm = (
                    _renorm_obs(
                        raw_next_obs_tn.view(args.batch_size, agent.obs_dim)[trunc_slots], mu_obs_t, inv_std_obs_t, obs_clip
                    )
                    if trunc_slots.numel() > 0
                    else torch.empty((0, agent.obs_dim), dtype=torch.float32, device=device)
                )

                (values, trunc_vals, tail_val, w_loo, min_sv), (r_int_tn, v_int_pack, u_mean, u_std) = (
                    kda_lstd.solve_loo_lstd(
                        s0_cur_norm_tn, tail_cur_norm, trunc_cur_norm, trunc_slots,
                        batch.rewards, batch.terminations, batch.truncations,
                        v_ring_view, args.kda_decay, cur_rew_inv_std,
                        epistemic_coef=args.epistemic_coef, epistemic_lambda=args.epistemic_lambda,
                    )
                )

                if args.compile:
                    torch.compiler.cudagraph_mark_step_begin()
                advantages_ext, gae_returns_ext = gae_fn(
                    batch.rewards, values, batch.terminations, batch.truncations,
                    trunc_vals, tail_val, args.gamma, args.gae_lambda,
                )
                advantages_ext = advantages_ext.clone()
                gae_returns_ext = gae_returns_ext.clone()

                if r_int_tn is not None and v_int_pack is not None:
                    v_int_tn, v_int_trunc, v_int_tail = v_int_pack
                    if args.compile:
                        torch.compiler.cudagraph_mark_step_begin()
                    advantages_int, _ = gae_fn(
                        r_int_tn, v_int_tn, batch.terminations, batch.truncations,
                        v_int_trunc, v_int_tail, args.gamma, args.gae_lambda,
                    )
                    advantages_int = advantages_int.clone()
                    int_adv_std = advantages_int.std(unbiased=False)
                else:
                    advantages_int = torch.zeros_like(advantages_ext)
                    int_adv_std = torch.zeros((), device=device)

                ev_ext = explained_variance(values.flatten(), gae_returns_ext.flatten())
                w_norm = torch.linalg.vector_norm(w_loo, dim=-1).mean()
                ext_adv_std = advantages_ext.std(unbiased=False)

                # Strictly causal Physics-Factored Q_hat^{(H)} evaluation using dyn_{b-1} + w_loo[e]
                if iteration == 1:
                    # Iter 1: dyn_model untrained -> exact msgrpo_kda_lstd_ucb_v1 fallback (alpha=0, eta=0)!
                    b_a_k = Beta(b_alpha_old, b_beta_old, validate_args=False).sample((args.k_actions,)).clamp(1e-6, 1.0 - 1e-6)
                    b_adv_k = torch.zeros((args.k_actions, args.batch_size), dtype=torch.float32, device=device)
                    b_old_lp_k = (
                        Beta(b_alpha_old.unsqueeze(0), b_beta_old.unsqueeze(0), validate_args=False).log_prob(b_a_k)
                        - agent.log_action_scale
                    ).sum(-1).contiguous()
                    b_adv_real = (advantages_ext + advantages_int).flatten().clone()
                    eta_k_t = torch.zeros((), dtype=torch.float32, device=device)
                    q_diag = {k: torch.zeros((), device=device) for k in (
                        "r2_ds_oos", "r2_r_oos", "disagree_s", "disagree_q",
                        "corr_aq_gae", "corr_r_gae", "corr_vnext_gae", "v_act_lipschitz", "aq_std", "eta_cv",
                    )}
                else:
                    q_diag, a_q_real_tn, b_a_k, b_adv_k = evaluate_factored_q_and_diagnostics(
                        agent, kda_lstd, dyn_model, s0_cur_norm_tn, s1_cur_norm_tn, raw_rew_tn,
                        native_tn, alpha_cur_tn, beta_cur_tn, w_loo, advantages_ext, cur_rew_inv_std, args,
                    )
                    b_old_lp_k = (
                        Beta(b_alpha_old.unsqueeze(0), b_beta_old.unsqueeze(0), validate_args=False).log_prob(b_a_k)
                        - agent.log_action_scale
                    ).sum(-1).contiguous()
                    alpha_q = float(args.q_alpha)
                    eta_cv = q_diag["eta_cv"].detach()
                    b_adv_real = (
                        (1.0 - alpha_q) * (advantages_ext - eta_cv * a_q_real_tn) + advantages_int
                    ).flatten().clone()
                    eta_k_t = (alpha_q + (1.0 - alpha_q) * eta_cv).detach()

            # 2. Actor update (Beta-native All-Actions PPO — ZERO kl_wall, ZERO dQ/da!)
            updates = 0
            with timer.span("update"):
                for _ in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = actor_loss_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices], b_adv_real[indices],
                            b_a_k[:, indices], b_old_lp_k[:, indices], b_adv_k[:, indices], eta_k_t,
                        )
                        actor_opt.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates] = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm, foreach=True)
                        actor_opt.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    if args.target_kl is not None and update_metrics[updates - 1, 5] > args.target_kl:
                        break

            # 3. Strictly CAUSAL Option (ii) update of V_LSTD phi_theta (100% unchanged meta-LOO Cholesky!)
            with timer.span("phi_update"):
                phi_loss_last = torch.zeros((), device=device)
                phi_grad_last = torch.zeros((), device=device)
                for _ in range(args.phi_steps):
                    phi_loss = kda_lstd.meta_loo_ridge_loss(
                        s0_cur_norm_tn, gae_returns_ext, v_ring_view, args.kda_decay, cur_rew_inv_std
                    )
                    phi_opt.zero_grad(set_to_none=True)
                    phi_loss.backward()
                    phi_grad_last = nn.utils.clip_grad_norm_(phi_params, args.max_grad_norm, foreach=True)
                    phi_opt.step()
                    phi_loss_last = phi_loss.detach()
                del v_ring_view

            # 4. Strictly CAUSAL Option (ii) eager GPU update of TwinPhysicsModel on M_dyn=8 policy-invariant span!
            with timer.span("dyn_update"):
                s0_c_f = s0_cur_norm_tn.reshape(args.batch_size, agent.obs_dim)
                ds_c_f = (s1_cur_norm_tn - s0_cur_norm_tn).reshape(args.batch_size, agent.obs_dim)
                a_c_f = (agent.action_low + b_native * agent.action_scale)
                r_c_f = raw_rew_tn.reshape(args.batch_size)
                t_c_f = batch.terminations.reshape(args.batch_size).clone()

                dyn_model.update_scales(ds_c_f, r_c_f)
                inv_ds_std = (1.0 / ds_c_f.std(dim=0, unbiased=False).clamp(min=0.02)).detach()
                inv_r_std = (1.0 / r_c_f.std(unbiased=False).clamp(min=0.1)).detach()

                n_steps_d = args.dyn_init_steps if iteration == 1 else args.dyn_steps
                mb = args.dyn_mb_size
                if len(dyn_ring_buf) > 0:
                    # Re-normalize all M_dyn prior batches into CURRENT obs_norm coords (<0.03 ms on GPU!)
                    s0_p_all = torch.cat(
                        [_renorm_obs(rec["raw_obs"], mu_obs_t, inv_std_obs_t, obs_clip) for rec in dyn_ring_buf], dim=0
                    )
                    s1_p_all = torch.cat(
                        [_renorm_obs(rec["raw_next_obs"], mu_obs_t, inv_std_obs_t, obs_clip) for rec in dyn_ring_buf], dim=0
                    )
                    ds_p_all = s1_p_all - s0_p_all
                    a_p_all = torch.cat([rec["a_env"] for rec in dyn_ring_buf], dim=0)
                    r_p_all = torch.cat([rec["raw_r"] for rec in dyn_ring_buf], dim=0)
                    t_p_all = torch.cat([rec["terms"] for rec in dyn_ring_buf], dim=0)
                    n_cur = mb // 2
                    n_pri = mb - n_cur
                    idx_c_all = torch.randint(0, args.batch_size, (n_steps_d, 2, n_cur), generator=dyn_rng, device=device)
                    idx_p_all = torch.randint(0, s0_p_all.shape[0], (n_steps_d, 2, n_pri), generator=dyn_rng, device=device)
                else:
                    idx_c_all = torch.randint(0, args.batch_size, (n_steps_d, 2, mb), generator=dyn_rng, device=device)
                    idx_p_all = None

                dyn_loss_acc = torch.zeros((), device=device)
                dyn_grad_last = torch.zeros((), device=device)
                for d_step in range(n_steps_d):
                    ic = idx_c_all[d_step]  # (2, n_cur) -> independent bootstrap indices per twin member!
                    if idx_p_all is not None:
                        ip = idx_p_all[d_step]
                        s_mb = torch.cat((s0_c_f[ic], s0_p_all[ip]), dim=1)
                        a_mb = torch.cat((a_c_f[ic], a_p_all[ip]), dim=1)
                        ds_mb = torch.cat((ds_c_f[ic], ds_p_all[ip]), dim=1)
                        r_mb = torch.cat((r_c_f[ic], r_p_all[ip]), dim=1)
                        t_mb = torch.cat((t_c_f[ic], t_p_all[ip]), dim=1)
                    else:
                        s_mb, a_mb, ds_mb, r_mb, t_mb = s0_c_f[ic], a_c_f[ic], ds_c_f[ic], r_c_f[ic], t_c_f[ic]
                    d_loss = dyn_model.loss_step(
                        s_mb, a_mb, ds_mb, r_mb, t_mb, inv_ds_std, inv_r_std, args.dyn_huber_delta
                    )
                    dyn_opt.zero_grad(set_to_none=True)
                    d_loss.backward()
                    dyn_grad_last = nn.utils.clip_grad_norm_(dyn_params, args.max_grad_norm, foreach=True)
                    dyn_opt.step()
                    dyn_loss_acc = dyn_loss_acc + d_loss.detach()
                dyn_opt.zero_grad(set_to_none=True)
                dyn_loss_mean = dyn_loss_acc / float(n_steps_d)
                if idx_p_all is not None:
                    del s0_p_all, s1_p_all, ds_p_all, a_p_all, r_p_all, t_p_all

            # Append compact GPU-only records to V_LSTD (M_v=4) and Dynamics (M_dyn=8) ring buffers
            raw_trunc_obs = (
                raw_next_obs_tn.view(args.batch_size, agent.obs_dim)[trunc_slots].clone()
                if trunc_slots.numel() > 0 else torch.empty((0, agent.obs_dim), dtype=torch.float32, device=device)
            )
            v_ring_buf.append({
                "raw_obs": raw_obs_tn,
                "raw_tail_obs": raw_tail_obs,
                "raw_trunc_obs": raw_trunc_obs,
                "trunc_slots": trunc_slots,
                "rewards": batch.rewards.clone(),
                "terms": batch.terminations.clone(),
                "truncs": batch.truncations.clone(),
                "gae_returns": gae_returns_ext.clone(),
                "rew_inv_std": cur_rew_inv_std,
            })
            if len(v_ring_buf) > args.kda_span:
                v_ring_buf.popleft()

            dyn_ring_buf.append({
                "raw_obs": raw_obs_tn.reshape(args.batch_size, agent.obs_dim),
                "raw_next_obs": raw_next_obs_tn.reshape(args.batch_size, agent.obs_dim),
                "a_env": a_c_f,
                "raw_r": r_c_f,
                "terms": t_c_f,
            })
            if len(dyn_ring_buf) > args.dyn_span:
                dyn_ring_buf.popleft()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/pg_real": last[1],
                "losses/pg_k": last[2],
                "losses/entropy": last[3],
                "losses/old_approx_kl": last[4],
                "losses/approx_kl": last[5],
                "losses/clipfrac": update_metrics[:updates, 6].mean(),
                "losses/clipfrac_k": update_metrics[:updates, 7].mean(),
                "losses/explained_variance": ev_ext,
                "grad/actor_preclip_norm": grad_norms[:updates].mean(),
                "grad/phi_preclip_norm": phi_grad_last,
                "grad/dyn_preclip_norm": dyn_grad_last,
                "kda/w_norm": w_norm,
                "kda/lstd_min_sv": min_sv,
                "kda/phi_loss": phi_loss_last,
                "kda/ext_adv_std": ext_adv_std,
                "kda/int_adv_std": int_adv_std,
                "kda/u_mean": u_mean,
                "kda/u_std": u_std,
                "kda/v_act_lipschitz": q_diag["v_act_lipschitz"],
                "dyn/loss": dyn_loss_mean,
                "dyn/r2_ds_oos": q_diag["r2_ds_oos"],
                "dyn/r2_r_oos": q_diag["r2_r_oos"],
                "dyn/disagree_s": q_diag["disagree_s"],
                "dyn/disagree_q": q_diag["disagree_q"],
                "q/corr_aq_gae": q_diag["corr_aq_gae"],
                "q/corr_r_gae": q_diag["corr_r_gae"],
                "q/corr_vnext_gae": q_diag["corr_vnext_gae"],
                "q/aq_std": q_diag["aq_std"],
                "q/eta_cv": q_diag["eta_cv"],
                "q/eta_k": eta_k_t,
            })
            if any(not np.isfinite(val) for name, val in logged.items()
                   if not (name == "losses/explained_variance" or name.startswith("dyn/r2") or name.startswith("q/corr"))):
                raise FloatingPointError("nonfinite kda_physq learner metrics")
            for name, val in logged.items():
                writer.add_scalar(name, val, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/learning_rate", actor_opt.param_groups[0]["lr"], global_step)
            writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
            interval_start, interval_step = time.perf_counter(), global_step

        transfer.close()
        envs.close()
    finally:
        resources.close()


if __name__ == "__main__":
    main()
