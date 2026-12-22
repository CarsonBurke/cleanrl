# Strictly On-Policy Differentiable Learner-Time Lookahead PPO/SVG (DW-SVG v1):
# W(phi, psi) = J(phi) + R(phi, psi) via Control-Affine Exact Robinson-Orthogonalized Twin Physics,
# 2-Pass H=16 Anchored SVG-lambda Adjoints, Analytic Sobolev Twin Critics, Coherent RMS-gSDE + Dither,
# Dual-Adapted Decoupled Mean Trust Region, and Grounded Cross-Fold Lookahead W_1(phi, psi).
#
# Key ideas & hypothesis:
# - Purely on-policy (zero replay buffer): every network updates strictly on the current rollout D_i.
# - Breaks all four bottlenecks identified in v1-v6:
#   1. Control-affine twin physics+reward+term model ds = d(s) + B(s) a + c(s, a) with exact Robinson
#      orthogonalization via StateOnlyBaseline m(s) = (E[ds|s], E[r|s], E[a|s], E[a^2|s]) supervising
#      B(s)(a - m_a) and br(a - m_a) - 0.5 qr(a^2 - m_a2) directly (eliminating both clipping shrinkage
#      and quadratic Jensen bias) plus L2 output regularization on contact residual c(s, a).
#   2. 2-pass H=16 anchored real-trajectory backwards Bellman adjoint SVG-lambda (16..32 step horizon,
#      zero open-loop drift, unclipped policy-feedback mask) supervises bootstrapped twin Sobolev critics
#      via exact 1st-order analytic spatial gradients grad_s V_psi (zero double-backward overhead).
#   3. Stochastic reparameterized H=8 SHAC actor (or anchored g_t^a) matching real gSDE exploration,
#      governed by a dual-adapted decoupled mean-action trust region (breaking PPO's sigma-KL coffin).
#   4. RMS-normalized [obs, 1] coherent stride gSDE + 25% white dither for full-rank exogenous B(s)
#      identification, with value-weighted Gauss-Newton curvature-adapted spread sigma*.
#   5. Grounded cross-fold differentiable 1-step learner-time lookahead W_1(phi, psi) with differentiable
#      sphere-normalized inner step (zero magnitude wireheading) and fixed-target scalar+Sobolev anchor.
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
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
    device_minibatches,
    explained_variance,
    gather_metrics,
    get_gae_fn,
)
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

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
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str | None = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""

    # Core strictly on-policy schedule
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    actor_lr: float = 3e-4
    """actor learning rate"""
    critic_lr: float = 1e-3
    """Sobolev twin critic learning rate"""
    model_lr: float = 1e-3
    """control-affine twin physics+reward model learning rate"""
    num_envs: int = 16
    """parallel environments"""
    num_steps: int = 512
    """steps per environment per strictly on-policy rollout"""
    anneal_lr: bool = True
    """linearly anneal learning rates to a non-zero 10% floor"""
    lr_floor_frac: float = 0.1
    """minimum LR fraction at end of training so late gains are not prematurely frozen"""
    gamma: float = 0.99
    """discount factor gamma"""
    gae_lambda: float = 0.95
    """GAE lambda for scalar critic returns"""
    num_minibatches: int = 16
    """minibatches per epoch (8192 / 16 = 512 for high GPU efficiency)"""
    model_epochs: int = 6
    """strictly on-policy epochs for twin control-affine model"""
    baseline_epochs: int = 4
    """strictly on-policy epochs for Robinson state-only baseline m(s)"""
    critic_epochs: int = 5
    """strictly on-policy epochs for Sobolev twin critic"""
    actor_epochs: int = 5
    """strictly on-policy actor epochs (governed by dual-adapted mean trust region)"""
    max_grad_norm: float = 0.5
    """global gradient clip norm"""

    # Model & SVG-lambda + Sobolev critic controls
    model_hidden_dim: int = 128
    """hidden width of control-affine drift/B(s) network"""
    contact_hidden_dim: int = 64
    """hidden width of contact-nonlinearity residual c(s, a)"""
    contact_reg: float = 0.05
    """explicit standardized L2 penalty on c(s, a) output so linear effects stay in B(s)"""
    robinson_coef: float = 1.0
    """weight of exact Robinson-orthogonalized exogenous action-effect loss"""
    critic_hidden_dim: int = 128
    """hidden width of twin Sobolev critics"""
    actor_hidden_dim: int = 128
    """hidden width of LN+SiLU actor"""
    svg_horizon: int = 16
    """anchored real-trajectory chunk length H (divides 512 cleanly; 2-pass carry gives 16..32 steps)"""
    svg_lambda: float = 0.88
    """trace decay lambda_g for backwards Bellman adjoint g_t^s"""
    adjoint_clip_norm: float = 50.0
    """per-state norm cap on backwards adjoint g_tilde / g_s / g_a against contact spikes"""
    sobolev_coef: float = 0.25
    """weight of spatial value-gradient supervision Huber(grad_s V_psi - g_t^s)"""

    # Actor mode & dual-adapted decoupled mean trust region
    actor_mode: str = "shac"
    """'shac' (stochastic H-step differentiable twin rollout) or 'anchored' (real-trajectory g_t^a)"""
    shac_horizon: int = 8
    """differentiable imagined horizon for shac actor step"""
    mean_trust_radius: float = 0.05
    """target per-iter RMS mean-action shift sqrt(E[||mu_new - mu_old||^2 / act_dim])"""
    mean_trust_penalty: float = 2.0
    """initial dual penalty weight on E[||mu_new - mu_old||^2] inside actor loss"""
    kappa_lcb: float = 0.5
    """twin ensemble pessimism in imagined rollouts"""

    # Grounded cross-fold differentiable learner-time lookahead W_1(phi, psi)
    w_meta_coef: float = 0.25
    """weight of cross-fold grad_psi W_1(phi, psi) relative to grounded scalar+Sobolev anchor (0 disables)"""
    w_meta_steps: int = 2
    """number of grounded cross-fold W_1 critic alignment steps per iteration"""
    w_meta_lr: float = 5e-4
    """dedicated learning rate for grounded W_1 critic alignment steps"""
    w_inner_step: float = 0.03
    """sphere-normalized virtual actor step radius for inner phi_1 = phi + r * d / ||d||"""
    w_meta_batch: int = 256
    """states per fold used for cross-fold W_1(phi, psi)"""

    # Coherent RMS-gSDE + white dither exploration & value-weighted curvature spread
    gsde_period: int = 16
    """steps between resampling coherent state-dependent exploration matrix E_env"""
    gsde_white_mix: float = 0.25
    """variance fraction of white dither mixed into coherent gSDE for full-rank B(s) ID"""
    sigma_base: float = 0.28
    """base exploration scale modulated by OOS error and value-weighted curvature"""
    sigma_min: float = 0.06
    """minimum coherent exploration floor"""
    sigma_max: float = 0.45
    """maximum exploration cap"""
    sigma_decay_end: float = 0.30
    """late-training multiplier on sigma_base"""

    # Execution controls
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True

    # Runtime fields
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class EnsembleLinear(nn.Module):
    """Vectorized K-member linear layer: [K, B, in] -> [K, B, out] in one bmm."""

    def __init__(self, k, in_features, out_features, std=np.sqrt(2), bias_const=0.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(k, in_features, out_features))
        self.bias = nn.Parameter(torch.full((k, 1, out_features), bias_const))
        for i in range(k):
            w = torch.empty(out_features, in_features)
            nn.init.orthogonal_(w, std)
            self.weight.data[i].copy_(w.t())

    def forward(self, x):
        return torch.bmm(x, self.weight) + self.bias


class StateOnlyBaseline(nn.Module):
    """State-only conditional expectation m(s) -> (E[ds|s], E[r|s], E[a|s], E[a^2|s])
    for exact clipping- and Jensen-unbiased Robinson (1988) orthogonalization."""

    def __init__(self, obs_dim, act_dim, hidden_dim=128):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        out_dim = obs_dim + 1 + 2 * act_dim
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, out_dim), std=0.1),
        )

    def forward(self, obs):
        out = self.net(obs)
        od, ad = self.obs_dim, self.act_dim
        m_ds = out[..., :od]
        m_r = out[..., od]
        m_a = out[..., od + 1 : od + 1 + ad]
        m_a2 = out[..., od + 1 + ad :]
        return m_ds, m_r, m_a, m_a2


class ControlAffineTwinModel(nn.Module):
    """K=2 Lagrangian control-affine dynamics + reward + termination model:
      ds_k(s, a) = d_k(s) + B_k(s) @ a + c_ds_k(s, a)
      r_k(s, a)  = r0_k(s) + <br_k(s), a> - 0.5 * sum(qr_k(s) * a^2) + c_r_k(s, a)
      term_logit_k(s, a) = t0_k(s) + c_t_k(s, a)
    """

    def __init__(self, obs_dim, act_dim, hidden_dim=128, contact_dim=64):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        # Affine trunk outputs: d (od) + B (od*ad) + r0 (1) + br (ad) + qr (ad) + t0 (1)
        self.affine_out = obs_dim + obs_dim * act_dim + 1 + 2 * act_dim + 1
        self.s_fc1 = EnsembleLinear(2, obs_dim, hidden_dim)
        self.s_ln1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.s_fc2 = EnsembleLinear(2, hidden_dim, hidden_dim)
        self.s_ln2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.s_head = EnsembleLinear(2, hidden_dim, self.affine_out, std=0.05)
        # Initialize qr bias to -3.0 (softplus ~0.048) and t0 bias to -5.0 (p_term ~0.0067)
        i_qr0 = obs_dim + obs_dim * act_dim + 1 + act_dim
        i_qr1 = i_qr0 + act_dim
        with torch.no_grad():
            self.s_head.bias[:, :, i_qr0:i_qr1].fill_(-3.0)
            self.s_head.bias[:, :, i_qr1].fill_(-5.0)

        # Explicitly output-regularized contact-nonlinearity residual c(s, a)
        self.c_fc1 = EnsembleLinear(2, obs_dim + act_dim, contact_dim)
        self.c_ln1 = nn.LayerNorm(contact_dim, elementwise_affine=False)
        self.c_fc2 = EnsembleLinear(2, contact_dim, contact_dim)
        self.c_ln2 = nn.LayerNorm(contact_dim, elementwise_affine=False)
        self.c_head = EnsembleLinear(2, contact_dim, obs_dim + 2, std=0.01)

    def forward_k(self, obs_k, act_k):
        """obs_k: [2, B, od], act_k: [2, B, ad] -> (ds, r, term_logit, B_mat, br, qr, cres)."""
        B = obs_k.shape[1]
        od, ad = self.obs_dim, self.act_dim
        hs = F.silu(self.s_ln1(self.s_fc1(obs_k)))
        hs = F.silu(self.s_ln2(self.s_fc2(hs)))
        aff = self.s_head(hs)

        i0 = od
        i1 = i0 + od * ad
        i2 = i1 + 1
        i3 = i2 + ad
        i4 = i3 + ad
        d = aff[..., :i0]
        B_mat = aff[..., i0:i1].view(2, B, od, ad)
        r0 = aff[..., i1]
        br = aff[..., i2:i3]
        qr = F.softplus(aff[..., i3:i4])
        t0 = aff[..., i4]

        xc = torch.cat((obs_k, act_k), dim=-1)
        hc = F.silu(self.c_ln1(self.c_fc1(xc)))
        hc = F.silu(self.c_ln2(self.c_fc2(hc)))
        cres = self.c_head(hc)

        ds = d + torch.einsum("kbij,kbj->kbi", B_mat, act_k) + cres[..., :od]
        r = r0 + (br * act_k).sum(dim=-1) - 0.5 * (qr * act_k.pow(2)).sum(dim=-1) + cres[..., od]
        t_logit = t0 + cres[..., od + 1]
        return ds, r, t_logit, B_mat, br, qr, cres

    def forward(self, obs, act):
        obs_k = obs.unsqueeze(0).expand(2, -1, -1)
        act_k = act.unsqueeze(0).expand(2, -1, -1)
        return self.forward_k(obs_k, act_k)


class TwinSobolevCritic(nn.Module):
    """K=2 vectorized LN+SiLU state-value critics with exact 1st-order analytic grad_s V(s)."""

    def __init__(self, obs_dim, hidden_dim=128):
        super().__init__()
        self.fc1 = EnsembleLinear(2, obs_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.fc2 = EnsembleLinear(2, hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.head = EnsembleLinear(2, hidden_dim, 1, std=1.0)

    def forward_k(self, obs_k):
        """obs_k: [2, B, od] -> [2, B]."""
        h = F.silu(self.ln1(self.fc1(obs_k)))
        h = F.silu(self.ln2(self.fc2(h)))
        return self.head(h).squeeze(-1)

    def forward(self, obs):
        return self.forward_k(obs.unsqueeze(0).expand(2, -1, -1))

    def forward_with_grad_s(self, obs):
        """Exact analytic (V_k: [2, B], grad_s V_k: [2, B, od]) using pure 1st-order ops!
        Fully differentiable w.r.t. critic weights with ZERO double-backward overhead."""
        obs_k = obs.unsqueeze(0).expand(2, -1, -1)
        z1 = self.fc1(obs_k)
        mu1 = z1.mean(dim=-1, keepdim=True)
        d1 = z1 - mu1
        rstd1 = (d1.pow(2).mean(dim=-1, keepdim=True) + 1e-5).rsqrt()
        u1 = d1 * rstd1
        s1 = torch.sigmoid(u1)
        h1 = u1 * s1

        z2 = self.fc2(h1)
        mu2 = z2.mean(dim=-1, keepdim=True)
        d2 = z2 - mu2
        rstd2 = (d2.pow(2).mean(dim=-1, keepdim=True) + 1e-5).rsqrt()
        u2 = d2 * rstd2
        s2 = torch.sigmoid(u2)
        h2 = u2 * s2

        v = self.head(h2).squeeze(-1)  # [2, B]

        # Exact reverse-mode chain rule wrt obs_k
        w3 = self.head.weight.squeeze(-1).unsqueeze(1)  # [2, 1, H]
        du2 = w3 * (s2 * (1.0 + u2 * (1.0 - s2)))
        dz2 = (du2 - du2.mean(dim=-1, keepdim=True) - u2 * (du2 * u2).mean(dim=-1, keepdim=True)) * rstd2
        dh1 = torch.bmm(dz2, self.fc2.weight.transpose(1, 2))
        du1 = dh1 * (s1 * (1.0 + u1 * (1.0 - s1)))
        dz1 = (du1 - du1.mean(dim=-1, keepdim=True) - u1 * (du1 * u1).mean(dim=-1, keepdim=True)) * rstd1
        grad_s = torch.bmm(dz1, self.fc1.weight.transpose(1, 2))  # [2, B, od]
        return v, grad_s


def _functional_critic_k(obs_k, params):
    """Explicit-param TwinSobolevCritic forward for differentiable W_1(phi, psi) meta-gradients."""
    h = torch.bmm(obs_k, params[0]) + params[1]
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = torch.bmm(h, params[2]) + params[3]
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    return (torch.bmm(h, params[4]) + params[5]).squeeze(-1)


def _functional_actor_mu(obs, params):
    """Explicit-param LN+SiLU actor deterministic mean mu = tanh(actor(obs))."""
    h = F.linear(obs, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = F.linear(h, params[2], params[3])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    return torch.tanh(F.linear(h, params[4], params[5]))


def _functional_twin_model_k(obs_k, act_k, params, obs_dim, act_dim):
    """Detached-param forward of ControlAffineTwinModel (zero actor->model gradient leak!)."""
    B = obs_k.shape[1]
    od, ad = obs_dim, act_dim
    hs = torch.bmm(obs_k, params[0]) + params[1]
    hs = F.silu(F.layer_norm(hs, (hs.shape[-1],)))
    hs = torch.bmm(hs, params[2]) + params[3]
    hs = F.silu(F.layer_norm(hs, (hs.shape[-1],)))
    aff = torch.bmm(hs, params[4]) + params[5]

    i0 = od
    i1 = i0 + od * ad
    i2 = i1 + 1
    i3 = i2 + ad
    i4 = i3 + ad
    d = aff[..., :i0]
    B_mat = aff[..., i0:i1].view(2, B, od, ad)
    r0 = aff[..., i1]
    br = aff[..., i2:i3]
    qr = F.softplus(aff[..., i3:i4])
    t0 = aff[..., i4]

    xc = torch.cat((obs_k, act_k), dim=-1)
    hc = torch.bmm(xc, params[6]) + params[7]
    hc = F.silu(F.layer_norm(hc, (hc.shape[-1],)))
    hc = torch.bmm(hc, params[8]) + params[9]
    hc = F.silu(F.layer_norm(hc, (hc.shape[-1],)))
    cres = torch.bmm(hc, params[10]) + params[11]

    ds = d + torch.einsum("kbij,kbj->kbi", B_mat, act_k) + cres[..., :od]
    r = r0 + (br * act_k).sum(dim=-1) - 0.5 * (qr * act_k.pow(2)).sum(dim=-1) + cres[..., od]
    t_logit = t0 + cres[..., od + 1]
    return ds, r, t_logit


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("DW-SVG requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_mid", 0.5 * (self.action_high + self.action_low))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))

        ah = args.actor_hidden_dim
        self.actor = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, ah)),
            nn.LayerNorm(ah, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ah, ah)),
            nn.LayerNorm(ah, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ah, self.action_dim), std=0.01),
        )
        self.critic = TwinSobolevCritic(self.obs_dim, args.critic_hidden_dim)
        self.model = ControlAffineTwinModel(
            self.obs_dim, self.action_dim, args.model_hidden_dim, args.contact_hidden_dim
        )
        self.state_baseline = StateOnlyBaseline(self.obs_dim, self.action_dim, args.model_hidden_dim)

    def get_mean_action(self, obs):
        return self.action_mid + self.action_half * torch.tanh(self.actor(obs))

    def get_value_mean(self, obs):
        return self.critic(obs).mean(dim=0)


def _clip_vec_norm(x, max_norm):
    n = x.norm(dim=-1, keepdim=True)
    return x * torch.clamp(max_norm / (n + 1e-8), max=1.0)


def compute_anchored_svg_lambda(
    agent,
    obs_tn,
    next_obs_tn,
    act_tn,
    terms_tn,
    truncs_tn,
    args,
):
    """2-Pass H=16 Vectorized Anchored Real-Trajectory Backwards Bellman Adjoint SVG-lambda.

    Operates on real MuJoCo trajectories (zero open-loop drift!).
    Pass 1 computes chunk-head adjoints g_s^{(1)}[c, 0].
    Pass 2 carries chunk c+1's head into chunk c's tail (gated by trace_nb), giving every
    non-final transition 16..32 steps of continuous lookahead (~0.88^24 = 4.6% tail weight).
    """
    T, N, od = obs_tn.shape
    ad = act_tn.shape[-1]
    H = args.svg_horizon
    n_chunks = T // H
    B_c = n_chunks * N

    s_ch = obs_tn.view(n_chunks, H, N, od).permute(1, 0, 2, 3).reshape(H, B_c, od)
    s2_ch = next_obs_tn.view(n_chunks, H, N, od).permute(1, 0, 2, 3).reshape(H, B_c, od)
    a_ch = act_tn.view(n_chunks, H, N, ad).permute(1, 0, 2, 3).reshape(H, B_c, ad)
    term_ch = terms_tn.view(n_chunks, H, N).permute(1, 0, 2).reshape(H, B_c)
    trunc_ch = truncs_tn.view(n_chunks, H, N).permute(1, 0, 2).reshape(H, B_c)
    boot_nb = 1.0 - term_ch
    trace_nb = 1.0 - torch.maximum(term_ch, trunc_ch)
    unclipped_ch = ((a_ch > agent.action_low + 1e-5) & (a_ch < agent.action_high - 1e-5)).float()

    # Exact analytic grad_s V_mean(s2_ch) in one batched pass (no autograd needed!).
    with torch.no_grad():
        _, g_v_k = agent.critic.forward_with_grad_s(s2_ch.reshape(-1, od))
        grad_v_s2 = g_v_k.mean(dim=0).view(H, B_c, od)
        grad_v_norm = grad_v_s2.norm(dim=-1).mean()

    mp_det = tuple(p.detach() for p in agent.model.parameters())
    ap_det = tuple(p.detach() for p in agent.actor.parameters())

    def run_pass(carry_tail):
        g_s_list = [None] * H
        g_a_list = [None] * H
        g_s_next = carry_tail
        for h in range(H - 1, -1, -1):
            if h == H - 1 and carry_tail is None:
                g_tilde = boot_nb[h].unsqueeze(-1) * grad_v_s2[h]
            else:
                mixed = (1.0 - args.svg_lambda) * grad_v_s2[h] + args.svg_lambda * g_s_next
                g_tilde = torch.where(
                    trace_nb[h].unsqueeze(-1) > 0.5,
                    mixed,
                    boot_nb[h].unsqueeze(-1) * grad_v_s2[h],
                )
            g_tilde_det = _clip_vec_norm(g_tilde, args.adjoint_clip_norm).detach()

            s_var = s_ch[h].detach().requires_grad_(True)
            a_var = a_ch[h].detach().requires_grad_(True)
            ds_k, r_k, _ = _functional_twin_model_k(
                s_var.unsqueeze(0).expand(2, -1, -1),
                a_var.unsqueeze(0).expand(2, -1, -1),
                mp_det,
                od,
                ad,
            )
            ds_mean = 0.5 * (ds_k[0] + ds_k[1])
            r_mean = 0.5 * (r_k[0] + r_k[1])
            s_next_pred = s_var + ds_mean
            scalar = (r_mean + args.gamma * (g_tilde_det * s_next_pred).sum(dim=-1)).sum()
            g_s_dyn, g_a = torch.autograd.grad(scalar, (s_var, a_var))
            g_a_c = _clip_vec_norm(g_a.detach(), args.adjoint_clip_norm)

            # Closed-loop policy feedback masked by unclipped action support
            s_var2 = s_ch[h].detach().requires_grad_(True)
            mu_h = agent.action_mid + agent.action_half * _functional_actor_mu(s_var2, ap_det)
            g_s_pol = torch.autograd.grad((mu_h * g_a_c * unclipped_ch[h]).sum(), s_var2)[0]
            g_s = _clip_vec_norm((g_s_dyn + g_s_pol).detach(), args.adjoint_clip_norm)

            g_s_list[h] = g_s
            g_a_list[h] = g_a_c
            g_s_next = g_s
        return g_s_list, g_a_list

    # Pass 1: initial chunk heads
    g_s_p1, _ = run_pass(carry_tail=None)
    # Build carry_tail[c] = g_s_p1[0][c+1] for c < n_chunks - 1, else grad_v_s2[H-1][c]
    head_p1 = g_s_p1[0].view(n_chunks, N, od)
    tail_v = grad_v_s2[H - 1].view(n_chunks, N, od)
    carry = torch.empty_like(head_p1)
    if n_chunks > 1:
        carry[:-1] = head_p1[1:]
    carry[-1] = tail_v[-1]
    # Pass 2: continuous 16..32-step carry
    g_s_list, g_a_list = run_pass(carry_tail=carry.reshape(B_c, od))

    g_s_ch = torch.stack(g_s_list, dim=0)  # [H, B_c, od]
    g_a_ch = torch.stack(g_a_list, dim=0)  # [H, B_c, ad]
    adj_norm_ratio = g_s_ch.norm(dim=-1).mean() / (grad_v_norm + 1e-8)

    g_s_out = g_s_ch.view(H, n_chunks, N, od).permute(1, 0, 2, 3).reshape(T, N, od)
    g_a_out = g_a_ch.view(H, n_chunks, N, ad).permute(1, 0, 2, 3).reshape(T, N, ad)
    return g_s_out, g_a_out, adj_norm_ratio


def shac_rollout_return(
    obs_start,
    actor_params,
    critic_params,
    model_params_det,
    action_mid,
    action_half,
    action_low,
    action_high,
    sigma_vec,
    eps_rollout,
    obs_dim,
    act_dim,
    gamma,
    horizon,
    kappa_lcb,
    use_term_head,
):
    """Stochastic reparameterized H-step imagined return J_H(phi, psi) matching real gSDE exploration."""
    s_k = obs_start.unsqueeze(0).expand(2, -1, -1)
    total = obs_start.new_zeros((2, obs_start.shape[0]))
    disc = obs_start.new_ones((2, obs_start.shape[0]))
    sig = sigma_vec.view(1, 1, -1)
    for h in range(horizon):
        mu = action_mid + action_half * _functional_actor_mu(s_k, actor_params)
        if eps_rollout is not None:
            a_k = torch.clamp(mu + sig * eps_rollout[h].unsqueeze(0), action_low, action_high)
        else:
            a_k = mu
        ds_k, r_k, t_logit_k = _functional_twin_model_k(s_k, a_k, model_params_det, obs_dim, act_dim)
        total = total + disc * r_k
        s_k = (s_k + ds_k).clamp(-10.0, 10.0)
        if use_term_head:
            p_cont = torch.sigmoid(-t_logit_k)
            disc = disc * (gamma * p_cont)
        else:
            disc = disc * gamma
    v_k = _functional_critic_k(s_k, critic_params)  # [2, B]
    q_k = total + disc * v_k
    q_mean = 0.5 * (q_k[0] + q_k[1])
    q_std = 0.5 * (q_k[0] - q_k[1]).abs()
    return (q_mean - kappa_lcb * q_std).mean()


def sobolev_critic_loss_fn(agent, obs, ret_targ, gs_targ, eb_mb, sobolev_coef):
    """Fast 1st-order bootstrapped twin Sobolev critic loss (ZERO double-backward!)."""
    v_k, g_k = agent.critic.forward_with_grad_s(obs)
    scalar_err = 0.5 * (v_k - ret_targ.unsqueeze(0)).pow(2)
    scalar_loss = (scalar_err * eb_mb).mean()
    sob_err = F.huber_loss(g_k, gs_targ.unsqueeze(0).expand_as(g_k), reduction="none", delta=2.0).mean(dim=-1)
    sob_loss = (sob_err * eb_mb).mean()
    return scalar_loss + sobolev_coef * sob_loss, scalar_loss.detach(), sob_loss.detach()


def compute_cross_fold_w1_critic_step(
    agent,
    w_critic_optimizer,
    obs_a,
    ret_a,
    gs_a,
    obs_b,
    ret_b,
    gs_b,
    actor_precond,
    cp_bar,
    model_params_det,
    sigma_vec,
    eps_a,
    eps_b,
    use_term_head,
    args,
):
    """Grounded cross-fold differentiable 1-step learner-time lookahead W_1(phi, psi):
      1. Differentiable sphere-normalized inner step phi_1(psi) = phi + r * d / ||d||
         eliminates radial scale-inflation wireheading.
      2. Frozen post-Stage-3 target critic cp_bar evaluates out-of-fold J_H^B(phi_1, cp_bar).
      3. Grounded jointly with empirical scalar+Sobolev anchor so w_meta_coef is a real trade-off
         and psi cannot drift or self-reinforce shared bias.
    """
    ap = tuple(p.detach().requires_grad_(True) for p in agent.actor.parameters())
    cp_live = tuple(agent.critic.parameters())

    def one_dir(o_src, e_src, o_dst, e_dst):
        j_src = shac_rollout_return(
            o_src, ap, cp_live, model_params_det,
            agent.action_mid, agent.action_half, agent.action_low, agent.action_high,
            sigma_vec, e_src, agent.obs_dim, agent.action_dim,
            args.gamma, args.shac_horizon, args.kappa_lcb, use_term_head,
        )
        g_src = torch.autograd.grad(j_src, ap, create_graph=True)
        d_src = [p * g for p, g in zip(actor_precond, g_src)]
        # DIFFERENTIABLE sphere normalization: zero radial magnitude-inflation wireheading!
        d_norm = torch.sqrt(sum(d.pow(2).sum() for d in d_src) + 1e-12)
        eta = args.w_inner_step / (d_norm + 1e-6)
        phi_1 = tuple(p.detach() + eta * d for p, d in zip(ap, d_src))

        with torch.no_grad():
            j_before = shac_rollout_return(
                o_dst, tuple(p.detach() for p in ap), cp_bar, model_params_det,
                agent.action_mid, agent.action_half, agent.action_low, agent.action_high,
                sigma_vec, e_dst, agent.obs_dim, agent.action_dim,
                args.gamma, args.shac_horizon, args.kappa_lcb, use_term_head,
            )
        j_after = shac_rollout_return(
            o_dst, phi_1, cp_bar, model_params_det,
            agent.action_mid, agent.action_half, agent.action_low, agent.action_high,
            sigma_vec, e_dst, agent.obs_dim, agent.action_dim,
            args.gamma, args.shac_horizon, args.kappa_lcb, use_term_head,
        )
        return j_after, (j_after.detach() - j_before), g_src

    w_ab, r1_ab, g_a = one_dir(obs_a, eps_a, obs_b, eps_b)
    w_ba, r1_ba, g_b = one_dir(obs_b, eps_b, obs_a, eps_a)

    # Empirical scalar+Sobolev grounding anchor on combined (A, B) batch
    o_all = torch.cat((obs_a, obs_b), dim=0)
    r_all = torch.cat((ret_a, ret_b), dim=0)
    gs_all = torch.cat((gs_a, gs_b), dim=0)
    ones_eb = o_all.new_ones((2, o_all.shape[0]))
    anchor_loss, _, _ = sobolev_critic_loss_fn(agent, o_all, r_all, gs_all, ones_eb, args.sobolev_coef)

    # Joint grounded objective: w_meta_coef is a real trade-off weight against empirical TD+Sobolev!
    loss_w = anchor_loss - args.w_meta_coef * 0.5 * (w_ab + w_ba)
    w_critic_optimizer.zero_grad(set_to_none=True)
    loss_w.backward()
    nn.utils.clip_grad_norm_(cp_live, args.max_grad_norm)
    w_critic_optimizer.step()

    with torch.no_grad():
        ga_d = [g.detach() for g in g_a]
        gb_d = [g.detach() for g in g_b]
        dot = sum((x * y).sum() for x, y in zip(ga_d, gb_d))
        na = torch.sqrt(sum(x.pow(2).sum() for x in ga_d) + 1e-12)
        nb = torch.sqrt(sum(y.pow(2).sum() for y in gb_d) + 1e-12)
        vcos = dot / (na * nb + 1e-12)
        r1_gain = 0.5 * (r1_ab + r1_ba)
    return r1_gain, vcos


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.actor_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.num_envs < 2 or args.num_envs % 2 != 0:
        raise ValueError("DW-SVG requires even num_envs for disjoint cross-fold W_1")
    if args.actor_mode not in {"shac", "anchored"}:
        raise ValueError("actor_mode must be 'shac' or 'anchored'")
    if args.num_steps % args.svg_horizon != 0:
        raise ValueError(f"num_steps ({args.num_steps}) must be divisible by svg_horizon ({args.svg_horizon})")
    args.batch_size = args.num_envs * args.num_steps
    if args.batch_size % args.num_minibatches != 0:
        raise ValueError("batch_size must be divisible by num_minibatches")
    args.minibatch_size = args.batch_size // args.num_minibatches
    if not args.cuda:
        raise ValueError("DW-SVG requires CUDA")
    return args


def make_training_env(args, run_name):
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


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="highest",
        allow_tf32=False,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover phase warmup and a full rollout")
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
        writer.add_text(
            "policy",
            "DW-SVG v1: Strictly on-policy exact Robinson control-affine twin physics + 2-pass H=16 SVG-lambda + analytic Sobolev critic + RMS-gSDE + grounded cross-fold W_1",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)

        actor_params = list(agent.actor.parameters())
        critic_params = list(agent.critic.parameters())
        model_params = list(agent.model.parameters())
        baseline_params = list(agent.state_baseline.parameters())

        actor_optimizer = optim.Adam(actor_params, lr=args.actor_lr, eps=1e-5, fused=True)
        critic_optimizer = optim.Adam(critic_params, lr=args.critic_lr, eps=1e-5, fused=True)
        w_critic_optimizer = optim.Adam(critic_params, lr=args.w_meta_lr, eps=1e-5, fused=True)
        model_optimizer = optim.Adam(model_params, lr=args.model_lr, eps=1e-5, fused=True)
        baseline_optimizer = optim.Adam(baseline_params, lr=args.model_lr, eps=1e-5, fused=True)

        value_model = agent.get_value_mean
        # Compiled per-minibatch kernels for 10x+ GPU throughput!
        def _baseline_loss(o_mb, ds_mb, r_mb, a_mb, a2_mb, ds_std, r_std):
            mds, mr, ma, ma2 = agent.state_baseline(o_mb)
            return (
                ((mds - ds_mb) / ds_std).pow(2).mean()
                + ((mr - r_mb) / r_std).pow(2).mean()
                + (ma - a_mb).pow(2).mean()
                + (ma2 - a2_mb).pow(2).mean()
            )

        def _model_loss(
            o_mb, a_mb, ds_mb, r_mb, t_mb, da_mb, da2_mb, rds_mb, rr_mb, eb_mb,
            ds_std, r_std, rds_std, rr_std, term_w_t,
        ):
            ds_p, r_p, t_logit, B_mat, br, qr, cres = agent.model(o_mb, a_mb)
            ds_err = ((ds_p - ds_mb.unsqueeze(0)) / ds_std.view(1, 1, -1)).pow(2).mean(-1)
            r_err = ((r_p - r_mb.unsqueeze(0)) / r_std).pow(2)
            t_err = F.binary_cross_entropy_with_logits(
                t_logit, t_mb.unsqueeze(0).expand_as(t_logit), reduction="none"
            )
            base_loss = ((ds_err + r_err + term_w_t * t_err) * eb_mb).mean()

            # Exact Robinson (1988) orthogonalized loss strictly on affine+quadratic head
            if args.robinson_coef > 0.0:
                rob_ds_pred = torch.einsum("kbij,bj->kbi", B_mat, da_mb)
                rob_r_pred = (br * da_mb.unsqueeze(0)).sum(-1) - 0.5 * (qr * da2_mb.unsqueeze(0)).sum(-1)
                rob_ds_err = ((rob_ds_pred - rds_mb.unsqueeze(0)) / rds_std.view(1, 1, -1)).pow(2).mean(-1)
                rob_r_err = ((rob_r_pred - rr_mb.unsqueeze(0)) / rr_std).pow(2)
                rob_loss = ((rob_ds_err + rob_r_err) * eb_mb).mean()
            else:
                rob_loss = o_mb.new_zeros(())

            # Explicit standardized L2 penalty on contact residual output c(s, a)
            if args.contact_reg > 0.0:
                od = agent.obs_dim
                c_ds = (cres[..., :od] / ds_std.view(1, 1, -1)).pow(2).mean(-1)
                c_r = (cres[..., od] / r_std).pow(2)
                c_loss = (c_ds + c_r).mean()
            else:
                c_loss = o_mb.new_zeros(())
            return base_loss + args.robinson_coef * rob_loss + args.contact_reg * c_loss

        def _critic_loss(o_mb, ret_mb, gs_mb, eb_mb, sob_w):
            return sobolev_critic_loss_fn(agent, o_mb, ret_mb, gs_mb, eb_mb, sob_w)

        def _shac_actor_loss(
            o_mb, mu_old_mb, cp_det, mp_det, sigma_vec, eps_mb, trust_pen_w, use_term_head
        ):
            mu_new = agent.get_mean_action(o_mb)
            sq_shift_sum = (mu_new - mu_old_mb).pow(2).sum(dim=-1).mean()
            j_h = shac_rollout_return(
                o_mb, tuple(actor_params), cp_det, mp_det,
                agent.action_mid, agent.action_half, agent.action_low, agent.action_high,
                sigma_vec, eps_mb, agent.obs_dim, agent.action_dim,
                args.gamma, args.shac_horizon, args.kappa_lcb, use_term_head,
            )
            return -j_h + trust_pen_w * sq_shift_sum, (sq_shift_sum / agent.action_dim).detach()

        def _anchored_actor_loss(o_mb, mu_old_mb, ga_mb, trust_pen_w):
            mu_new = agent.get_mean_action(o_mb)
            sq_shift_sum = (mu_new - mu_old_mb).pow(2).sum(dim=-1).mean()
            return -(mu_new * ga_mb).sum(dim=-1).mean() + trust_pen_w * sq_shift_sum, (
                sq_shift_sum / agent.action_dim
            ).detach()

        if args.compile:
            compile_opts = {"triton.cudagraphs": False}
            value_model = torch.compile(value_model, fullgraph=True, dynamic=True, options=compile_opts)
            _baseline_loss = torch.compile(_baseline_loss, fullgraph=True, options=compile_opts)
            _model_loss = torch.compile(_model_loss, fullgraph=True, options=compile_opts)
            # Keep _critic_loss eager: analytic 1st-order Sobolev is 9x faster eager (200ms vs 1834ms compiled).
            _shac_actor_loss = torch.compile(_shac_actor_loss, fullgraph=True, options=compile_opts)
            _anchored_actor_loss = torch.compile(_anchored_actor_loss, fullgraph=True, options=compile_opts)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)

        obs_shape = envs.single_observation_space.shape
        obs_dim = agent.obs_dim
        act_dim = agent.action_dim
        host_actor = make_host_mirror(agent.actor, args.num_envs)
        act_mid_np = agent.action_mid.cpu().numpy()
        act_half_np = agent.action_half.cpu().numpy()
        act_low_np = agent.action_low.cpu().numpy()
        act_high_np = agent.action_high.cpu().numpy()

        rng = np.random.default_rng(args.seed)
        # Coherent RMS-normalized [obs, 1] gSDE exploration + 25% white dither for full-rank B(s) ID
        feat_dim = obs_dim + 1
        inv_sqrt_fd = 1.0 / math.sqrt(feat_dim)
        E_env = rng.standard_normal((args.num_envs, feat_dim, act_dim)).astype(np.float32) * inv_sqrt_fd
        env_step_counter = np.zeros(args.num_envs, dtype=np.int32)
        c_gsde = math.sqrt(max(0.0, 1.0 - args.gsde_white_mix))
        c_white = math.sqrt(max(0.0, args.gsde_white_mix))
        ones_col = np.ones((args.num_envs, 1), dtype=np.float32)

        sigma_vec_np = np.full((act_dim,), args.sigma_base, dtype=np.float32)
        sigma_vec_gpu = torch.as_tensor(sigma_vec_np, device=device)
        dual_trust_pen = float(args.mean_trust_penalty)
        dual_trust_pen_t = torch.tensor(dual_trust_pen, device=device, dtype=torch.float32)
        sob_w_t = torch.tensor(0.0, device=device, dtype=torch.float32)
        term_w_t = torch.tensor(0.0, device=device, dtype=torch.float32)
        saw_termination = False

        def act(observations, done_mask=None):
            nonlocal E_env, env_step_counter
            if done_mask is not None and np.any(done_mask):
                idx = np.flatnonzero(done_mask)
                E_env[idx] = rng.standard_normal((idx.size, feat_dim, act_dim)).astype(np.float32) * inv_sqrt_fd
                env_step_counter[idx] = 0
            if args.gsde_period <= 1:
                noise = rng.standard_normal((args.num_envs, act_dim)).astype(np.float32)
            else:
                resample = env_step_counter >= args.gsde_period
                if np.any(resample):
                    idx = np.flatnonzero(resample)
                    E_env[idx] = rng.standard_normal((idx.size, feat_dim, act_dim)).astype(np.float32) * inv_sqrt_fd
                    env_step_counter[idx] = 0
                # Exact unit-variance RMS-normalized [obs, 1] gSDE + white dither
                u = np.concatenate((observations, ones_col), axis=-1)
                rms = np.sqrt(np.mean(u * u, axis=-1, keepdims=True) + 1e-4)
                feat = u / rms
                z_coh = np.einsum("ni,nia->na", feat, E_env)
                z_w = rng.standard_normal((args.num_envs, act_dim)).astype(np.float32)
                noise = c_gsde * z_coh + c_white * z_w
                env_step_counter += 1
            logits = host_actor(observations)
            mu = act_mid_np + act_half_np * np.tanh(logits)
            action = np.clip(mu + sigma_vec_np * noise, act_low_np, act_high_np).astype(np.float32)
            if not np.isfinite(action).all():
                raise FloatingPointError("DW-SVG policy produced nonfinite actions")
            return action.reshape((args.num_envs,) + agent.action_shape), mu.astype(np.float32)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields={
                "observations": obs_shape,
                "next_observations": obs_shape,
                "actions": (act_dim,),
                "mu_old": (act_dim,),
            },
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        last_done = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(observations)[0]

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
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        half = args.num_envs // 2
        log_interval = max(1, 16384 // args.batch_size)

        # Calibrated <grad W, u> vs realized next-iter raw reward change Delta J
        prev_pred_dw_raw = None
        prev_mean_raw_r = None
        calib_pred_hist = []
        calib_real_hist = []

        for iteration in range(1, args.num_iterations + 1):
            progress = (iteration - 1.0) / args.num_iterations
            if args.anneal_lr:
                lr_scale = args.lr_floor_frac + (1.0 - args.lr_floor_frac) * (1.0 - progress)
                actor_optimizer.param_groups[0]["lr"] = lr_scale * args.actor_lr
                critic_optimizer.param_groups[0]["lr"] = lr_scale * args.critic_lr
                w_critic_optimizer.param_groups[0]["lr"] = lr_scale * args.w_meta_lr
                model_optimizer.param_groups[0]["lr"] = lr_scale * args.model_lr
                baseline_optimizer.param_groups[0]["lr"] = lr_scale * args.model_lr

            bootstraps.reset()
            host_actor.refresh()
            raw_rew_sum = 0.0
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    host_action, mu_step = act(obs_step, done_mask=last_done)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                    raw_rew_sum += float(np.mean(raw_reward))
                    last_done = np.logical_or(terms, truncs)
                    if not saw_termination and np.any(terms):
                        saw_termination = True
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    transfer.push(
                        step,
                        reward,
                        terms,
                        truncs,
                        observations=obs_step,
                        next_observations=transition_obs,
                        actions=host_action.reshape(args.num_envs, act_dim),
                        mu_old=mu_step,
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

            mean_raw_r = raw_rew_sum / args.num_steps
            if prev_mean_raw_r is not None and prev_pred_dw_raw is not None:
                calib_pred_hist.append(prev_pred_dw_raw)
                calib_real_hist.append(mean_raw_r - prev_mean_raw_r)
                if len(calib_pred_hist) > 64:
                    calib_pred_hist.pop(0)
                    calib_real_hist.pop(0)
            prev_mean_raw_r = mean_raw_r

            with timer.span("gae"), torch.no_grad():
                batch = transfer.upload()
                obs_tn = batch.fields["observations"]
                next_obs_tn = batch.fields["next_observations"]
                act_tn = batch.fields["actions"]
                mu_old_tn = batch.fields["mu_old"]

                b_obs = obs_tn.flatten(0, 1)
                b_next_obs = next_obs_tn.flatten(0, 1)
                b_act = act_tn.flatten(0, 1)
                b_act2 = b_act.pow(2)
                b_mu_old = mu_old_tn.flatten(0, 1)
                b_ds_true = b_next_obs - b_obs
                b_r_true = batch.rewards.flatten()
                b_term = batch.terminations.flatten()

                b_values = value_model(b_obs).flatten().clone()
                values = b_values.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)
                tail_value = value_model(next_obs).flatten()
                trunc_values = bootstraps.resolve(value_model, device)
                advantages, returns = gae_fn(
                    batch.rewards,
                    values,
                    batch.terminations,
                    batch.truncations,
                    trunc_values,
                    tail_value,
                    args.gamma,
                    args.gae_lambda,
                )
                b_advantages = advantages.flatten().clone()
                b_returns = returns.flatten().clone()
                ds_std = b_ds_true.std(dim=0, unbiased=False) + 1e-3
                r_std = b_r_true.std(unbiased=False) + 1e-3

            # Stage 1a: Fit policy-conditioned Robinson baseline m(s) on D_k FIRST so OOS action_partial_r2 is unbiased!
            with timer.span("model"):
                for _ in range(args.baseline_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        bloss = _baseline_loss(
                            b_obs[indices], b_ds_true[indices], b_r_true[indices],
                            b_act[indices], b_act2[indices], ds_std, r_std,
                        )
                        baseline_optimizer.zero_grad(set_to_none=True)
                        bloss.backward()
                        nn.utils.clip_grad_norm_(baseline_params, args.max_grad_norm)
                        baseline_optimizer.step()

                with torch.no_grad():
                    m_ds_all, m_r_all, m_a_all, m_a2_all = agent.state_baseline(b_obs)
                    rob_da = b_act - m_a_all
                    rob_da2 = b_act2 - m_a2_all
                    rob_ds_targ = b_ds_true - m_ds_all
                    rob_r_targ = b_r_true - m_r_all
                    rob_ds_std = rob_ds_targ.std(dim=0, unbiased=False) + 1e-3
                    rob_r_std = rob_r_targ.std(unbiased=False) + 1e-3

                    # Strict pre-fit OOS physics & exact Robinson partial R^2 (model is still from iter k-1!)
                    if iteration > 1:
                        ds_p, r_p, _, B_mat, br, qr, _ = agent.model(b_obs, b_act)
                        ds_mean = 0.5 * (ds_p[0] + ds_p[1])
                        r_mean = 0.5 * (r_p[0] + r_p[1])
                        ds_oos_r2 = explained_variance((ds_mean / ds_std).flatten(), (b_ds_true / ds_std).flatten())
                        r_oos_r2 = explained_variance(r_mean, b_r_true)

                        # Exact standardized per-dim Robinson action-effect partial R^2
                        pred_rob_ds = 0.5 * (
                            torch.einsum("bij,bj->bi", B_mat[0], rob_da)
                            + torch.einsum("bij,bj->bi", B_mat[1], rob_da)
                        )
                        action_partial_r2 = explained_variance(
                            (pred_rob_ds / rob_ds_std).flatten(), (rob_ds_targ / rob_ds_std).flatten()
                        )

                        v_true_next = value_model(b_next_obs).flatten()
                        v_pred_next = value_model((b_obs + ds_mean).clamp(-10.0, 10.0)).flatten()
                        nt = 1.0 - b_term
                        d0_true = b_r_true + args.gamma * nt * v_true_next - b_values
                        d0_pred = r_mean + args.gamma * nt * v_pred_next - b_values
                        d0_oos_corr = ((d0_pred - d0_pred.mean()) * (d0_true - d0_true.mean())).mean() / (
                            d0_pred.std(unbiased=False) * d0_true.std(unbiased=False) + 1e-8
                        )

                        # Value-weighted Gauss-Newton action curvature (consistent units: reward/act^2!)
                        _, g_v_k = agent.critic.forward_with_grad_s(b_next_obs)
                        g_v_mean = g_v_k.mean(dim=0)  # [B, od]
                        B_mean = 0.5 * (B_mat[0] + B_mat[1])  # [B, od, ad]
                        gv_B = torch.einsum("bi,bij->bj", g_v_mean, B_mean)  # [B, ad]
                        val_curv = gv_B.pow(2).mean(dim=0) + qr.mean(dim=(0, 1))
                        val_curv = val_curv / (val_curv.mean() + 1e-6) + 0.25
                        inv_sqrt_h = val_curv.rsqrt()
                        inv_sqrt_h = inv_sqrt_h / (inv_sqrt_h.mean() + 1e-8)
                        err_factor = torch.clamp(1.4 - 0.7 * torch.clamp(action_partial_r2, 0.0, 1.0), 0.65, 1.3)
                        decay_mult = 1.0 - (1.0 - args.sigma_decay_end) * progress
                        sig_new = torch.clamp(
                            args.sigma_base * decay_mult * err_factor * inv_sqrt_h,
                            args.sigma_min,
                            args.sigma_max,
                        )
                        sigma_vec_gpu.copy_(sig_new)
                        sigma_vec_np = sig_new.cpu().numpy().astype(np.float32)
                    else:
                        ds_oos_r2 = b_obs.new_zeros(())
                        r_oos_r2 = b_obs.new_zeros(())
                        action_partial_r2 = b_obs.new_zeros(())
                        d0_oos_corr = b_obs.new_zeros(())

                # Per-env exponential bootstrap weights (shared cleanly for epistemic twin diversity)
                env_exp = torch.empty((2, args.num_envs), device=device).exponential_(1.0)
                env_exp = env_exp / (env_exp.mean(dim=1, keepdim=True) + 1e-8)
                env_boot = env_exp.unsqueeze(1).expand(2, args.num_steps, args.num_envs).reshape(2, args.batch_size)
                term_w_t.fill_(0.5 if saw_termination else 0.0)

                # Stage 1b: Strictly on-policy training of ControlAffineTwinModel on D_k
                m_loss_last = b_obs.new_zeros(())
                for _ in range(args.model_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        mloss = _model_loss(
                            b_obs[indices], b_act[indices], b_ds_true[indices], b_r_true[indices],
                            b_term[indices], rob_da[indices], rob_da2[indices],
                            rob_ds_targ[indices], rob_r_targ[indices], env_boot[:, indices],
                            ds_std, r_std, rob_ds_std, rob_r_std, term_w_t,
                        )
                        model_optimizer.zero_grad(set_to_none=True)
                        mloss.backward()
                        nn.utils.clip_grad_norm_(model_params, args.max_grad_norm)
                        model_optimizer.step()
                        m_loss_last = mloss.detach()

            # Stage 2: 2-Pass H=16 Anchored SVG-lambda backwards adjoint (skip random-critic targets on iter 1!)
            if iteration > 1:
                with timer.span("svg_adjoint"):
                    gs_tn, ga_tn, adj_norm_ratio = compute_anchored_svg_lambda(
                        agent, obs_tn, next_obs_tn, act_tn, batch.terminations, batch.truncations, args
                    )
                    b_gs_targ = gs_tn.flatten(0, 1)
                    b_ga_targ = ga_tn.flatten(0, 1)
                    with torch.no_grad():
                        ga_da = (b_ga_targ * rob_da).sum(dim=-1)
                        ga_adv_corr = ((ga_da - ga_da.mean()) * (b_advantages - b_advantages.mean())).mean() / (
                            ga_da.std(unbiased=False) * b_advantages.std(unbiased=False) + 1e-8
                        )
            else:
                b_gs_targ = torch.zeros_like(b_obs)
                b_ga_targ = torch.zeros_like(b_act)
                adj_norm_ratio = b_obs.new_zeros(())
                ga_adv_corr = b_obs.new_zeros(())

            # Stage 3: Fast Analytic Bootstrapped Twin Sobolev Critic (scalar-only on iter 1!)
            v_scalar_last = b_obs.new_zeros(())
            v_sob_last = b_obs.new_zeros(())
            sob_w_t.fill_(args.sobolev_coef if iteration > 1 else 0.0)
            with timer.span("critic"):
                for _ in range(args.critic_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        closs, sl, sobl = _critic_loss(
                            b_obs[indices], b_returns[indices], b_gs_targ[indices],
                            env_boot[:, indices], sob_w_t,
                        )
                        critic_optimizer.zero_grad(set_to_none=True)
                        closs.backward()
                        nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                        critic_optimizer.step()
                        v_scalar_last = sl
                        v_sob_last = sobl

            # Stage 4: Grounded Cross-Fold Differentiable 1-Step Learner-Time Lookahead W_1(phi, psi)!
            mp_det = tuple(p.detach().clone() for p in model_params)
            w_r1_gain = b_obs.new_zeros(())
            grad_vcos = b_obs.new_zeros(())
            should_log = (iteration % log_interval == 0) or (iteration == args.num_iterations)

            with timer.span("w_lookahead"):
                obs_h0 = obs_tn[:, :half].flatten(0, 1)
                obs_h1 = obs_tn[:, half:].flatten(0, 1)
                ret_h0 = returns[:, :half].flatten(0, 1)
                ret_h1 = returns[:, half:].flatten(0, 1)
                gs_h0 = b_gs_targ.view(args.num_steps, args.num_envs, obs_dim)[:, :half].flatten(0, 1)
                gs_h1 = b_gs_targ.view(args.num_steps, args.num_envs, obs_dim)[:, half:].flatten(0, 1)

                # Fixed post-Stage-3 target critic cp_bar across all W_1 steps!
                cp_bar_fixed = tuple(p.detach().clone() for p in critic_params)
                if args.actor_mode == "shac":
                    beta2 = actor_optimizer.param_groups[0]["betas"][1]
                    eps_a = actor_optimizer.param_groups[0]["eps"]
                    actor_precond = []
                    for p in actor_params:
                        st = actor_optimizer.state.get(p)
                        if st and "exp_avg_sq" in st and "step" in st:
                            v_hat = st["exp_avg_sq"] / (1.0 - (beta2 ** st["step"]))
                            actor_precond.append(1.0 / (v_hat.sqrt() + eps_a))
                        else:
                            actor_precond.append(torch.ones_like(p))
                else:
                    actor_precond = [torch.ones_like(p) for p in actor_params]

                if args.w_meta_coef > 0.0 and iteration > 1:
                    for _ in range(args.w_meta_steps):
                        ia = torch.randint(0, obs_h0.shape[0], (args.w_meta_batch,), device=device, generator=shuffle_generator)
                        ib = torch.randint(0, obs_h1.shape[0], (args.w_meta_batch,), device=device, generator=shuffle_generator)
                        eps_a = torch.randn((args.shac_horizon, args.w_meta_batch, act_dim), device=device, generator=shuffle_generator)
                        eps_b = torch.randn((args.shac_horizon, args.w_meta_batch, act_dim), device=device, generator=shuffle_generator)
                        w_r1_gain, grad_vcos = compute_cross_fold_w1_critic_step(
                            agent, w_critic_optimizer,
                            obs_h0[ia], ret_h0[ia], gs_h0[ia],
                            obs_h1[ib], ret_h1[ib], gs_h1[ib],
                            actor_precond, cp_bar_fixed, mp_det, sigma_vec_gpu,
                            eps_a, eps_b, saw_termination, args,
                        )
                elif iteration > 1 and should_log:
                    ia = torch.randint(0, obs_h0.shape[0], (args.w_meta_batch,), device=device, generator=shuffle_generator)
                    ib = torch.randint(0, obs_h1.shape[0], (args.w_meta_batch,), device=device, generator=shuffle_generator)
                    eps_a = torch.randn((args.shac_horizon, args.w_meta_batch, act_dim), device=device, generator=shuffle_generator)
                    eps_b = torch.randn((args.shac_horizon, args.w_meta_batch, act_dim), device=device, generator=shuffle_generator)
                    ap_tmp = tuple(p.detach().requires_grad_(True) for p in actor_params)
                    ja = shac_rollout_return(
                        obs_h0[ia], ap_tmp, cp_bar_fixed, mp_det,
                        agent.action_mid, agent.action_half, agent.action_low, agent.action_high,
                        sigma_vec_gpu, eps_a, obs_dim, act_dim, args.gamma, args.shac_horizon, args.kappa_lcb, saw_termination,
                    )
                    jb = shac_rollout_return(
                        obs_h1[ib], ap_tmp, cp_bar_fixed, mp_det,
                        agent.action_mid, agent.action_half, agent.action_low, agent.action_high,
                        sigma_vec_gpu, eps_b, obs_dim, act_dim, args.gamma, args.shac_horizon, args.kappa_lcb, saw_termination,
                    )
                    ga = torch.autograd.grad(ja, ap_tmp)
                    gb = torch.autograd.grad(jb, ap_tmp)
                    with torch.no_grad():
                        dot = sum((x * y).sum() for x, y in zip(ga, gb))
                        na = torch.sqrt(sum(x.pow(2).sum() for x in ga) + 1e-12)
                        nb = torch.sqrt(sum(y.pow(2).sum() for y in gb) + 1e-12)
                        grad_vcos = dot / (na * nb + 1e-12)

            # Stage 5: High-SNR Stochastic SHAC (or Anchored SVG) Actor Update + Dual Mean Trust Region!
            cp_det = tuple(p.detach().clone() for p in critic_params)
            actor_loss_last = b_obs.new_zeros(())
            mean_rms_shift = b_obs.new_zeros(())
            actor_updates = 0
            pred_dw_raw = 0.0

            if iteration > 1:
                with torch.no_grad():
                    # Held-out fold B probe with fixed stochastic noise for calibrated <grad W, u>
                    probe_idx = torch.randint(0, obs_h1.shape[0], (512,), device=device, generator=shuffle_generator)
                    obs_probe = obs_h1[probe_idx]
                    eps_probe = torch.randn((args.shac_horizon, 512, act_dim), device=device, generator=shuffle_generator)
                    w_before = shac_rollout_return(
                        obs_probe, tuple(p.detach() for p in actor_params), cp_det, mp_det,
                        agent.action_mid, agent.action_half, agent.action_low, agent.action_high,
                        sigma_vec_gpu, eps_probe, obs_dim, act_dim, args.gamma, args.shac_horizon, args.kappa_lcb, saw_termination,
                    )

                with timer.span("update"):
                    dual_trust_pen_t.fill_(dual_trust_pen)
                    ga_norm_scale = b_ga_targ.norm(dim=-1).mean() + 1e-6
                    for _ in range(args.actor_epochs):
                        epoch_sq_sum = b_obs.new_zeros(())
                        for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                            if args.actor_mode == "shac":
                                eps_mb = torch.randn(
                                    (args.shac_horizon, args.minibatch_size, act_dim),
                                    device=device, generator=shuffle_generator,
                                )
                                aloss, mb_msq = _shac_actor_loss(
                                    b_obs[indices], b_mu_old[indices], cp_det, mp_det,
                                    sigma_vec_gpu, eps_mb, dual_trust_pen_t, saw_termination,
                                )
                            else:
                                aloss, mb_msq = _anchored_actor_loss(
                                    b_obs[indices], b_mu_old[indices],
                                    b_ga_targ[indices] / ga_norm_scale, dual_trust_pen_t,
                                )
                            actor_optimizer.zero_grad(set_to_none=True)
                            aloss.backward()
                            nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm)
                            actor_optimizer.step()
                            actor_loss_last = aloss.detach()
                            epoch_sq_sum = epoch_sq_sum + mb_msq
                            actor_updates += 1
                        epoch_rms = (epoch_sq_sum / args.num_minibatches).sqrt()
                        mean_rms_shift = epoch_rms
                        if float(epoch_rms.item()) > 1.25 * args.mean_trust_radius:
                            break

                with torch.no_grad():
                    # Full-batch mean shift for clean dual trust-penalty adaptation
                    full_rms = float((agent.get_mean_action(b_obs) - b_mu_old).pow(2).mean().sqrt().item())
                    mean_rms_shift = b_obs.new_tensor(full_rms)
                    if full_rms > 1.2 * args.mean_trust_radius:
                        dual_trust_pen = min(50.0, dual_trust_pen * 1.4)
                    elif full_rms < 0.6 * args.mean_trust_radius:
                        dual_trust_pen = max(0.1, dual_trust_pen / 1.4)

                    w_after = shac_rollout_return(
                        obs_probe, tuple(p.detach() for p in actor_params), cp_det, mp_det,
                        agent.action_mid, agent.action_half, agent.action_low, agent.action_high,
                        sigma_vec_gpu, eps_probe, obs_dim, act_dim, args.gamma, args.shac_horizon, args.kappa_lcb, saw_termination,
                    )
                    # Convert normalized discounted return gain to raw per-step reward units!
                    rew_scale = float(np.mean(np.sqrt(rew_norm.variances + 1e-8))) * (1.0 - args.gamma)
                    pred_dw_raw = float((w_after - w_before).item()) * rew_scale
                    prev_pred_dw_raw = pred_dw_raw

            if should_log:
                calib_corr = 0.0
                if len(calib_pred_hist) >= 8:
                    cp_arr = np.asarray(calib_pred_hist, dtype=np.float64)
                    cr_arr = np.asarray(calib_real_hist, dtype=np.float64)
                    if np.std(cp_arr) > 1e-9 and np.std(cr_arr) > 1e-9:
                        calib_corr = float(np.corrcoef(cp_arr, cr_arr)[0, 1])

                logged = gather_metrics(
                    {
                        "losses/actor_loss": actor_loss_last,
                        "losses/value_loss": v_scalar_last,
                        "losses/sobolev_loss": v_sob_last,
                        "losses/model_loss": m_loss_last,
                        "losses/explained_variance": explained_variance(b_values, b_returns),
                        "model/ds_oos_r2": ds_oos_r2,
                        "model/r_oos_r2": r_oos_r2,
                        "model/action_partial_r2": action_partial_r2,
                        "critic/d0_oos_corr": d0_oos_corr,
                        "critic/ga_adv_corr": ga_adv_corr,
                        "grad/vcos": grad_vcos,
                        "svg/adjoint_norm_ratio": adj_norm_ratio,
                        "w/lookahead_gain": w_r1_gain,
                        "actor/mean_rms_shift": mean_rms_shift,
                    }
                )
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "explained_variance" not in name and "r2" not in name
                ):
                    raise FloatingPointError("nonfinite DW-SVG learner metrics")
                for name, value in logged.items():
                    writer.add_scalar(name, value, global_step)
                now = time.perf_counter()
                writer.add_scalar("w/pred_dw_raw", pred_dw_raw, global_step)
                writer.add_scalar("w/lookahead_calib_corr", calib_corr, global_step)
                writer.add_scalar("actor/dual_trust_pen", dual_trust_pen, global_step)
                writer.add_scalar("explore/sigma_mean", float(np.mean(sigma_vec_np)), global_step)
                writer.add_scalar("explore/sigma_min", float(np.min(sigma_vec_np)), global_step)
                writer.add_scalar("explore/sigma_max", float(np.max(sigma_vec_np)), global_step)
                writer.add_scalar("actor/update_steps", actor_updates, global_step)
                writer.add_scalar("charts/learning_rate", actor_optimizer.param_groups[0]["lr"], global_step)
                writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
                writer.add_scalar(
                    "charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step
                )
                for phase, timing in timer.summary().items():
                    writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
                timer.reset()
                print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
                interval_start, interval_step = time.perf_counter(), global_step

        transfer.close()
        envs.close()
        if args.save_model:
            model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
            torch.save(agent.state_dict(), model_path)
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
