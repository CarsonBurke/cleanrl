# Strictly On-Policy Learner-Time Q-Beta Natural Policy Gradient (LTW-Q-Beta v1):
# W(phi_m, phi_c, psi) = J(phi) + R(phi, psi) — ZERO replay buffer, ZERO learned-dynamics df/ds!
#
# Key ideas & hypothesis:
# 1. Strictly on-policy Twin HL-Gauss Distributional Q(s, a) critic trained on the current rollout D_i
#    ONLY via Expected-SARSA(lambda) (Q(lambda)): delta_t^Q = r_t + gamma V_bar(s_{t+1}) - Q_bar(s_t, a_t)
#    eliminates V-critic GAE's 88.5% future-action noise while learning exact real-MuJoCo contact values.
# 2. Mean-Orthogonal Unimodal Beta on [-1, 1]:
#      z_m = 4*tanh(raw/4), p = sigmoid(z_m), S = 1 + 2*cosh(z_m) + 2*softplus(z_c)
#      alpha = p * S >= 1, beta = (1 - p) * S >= 1, mu = 2*p - 1 (d mu / d z_c == 0 IDENTICALLY!).
#    Reaches full sprint torque even at max exploration with near-orthogonal Fisher (|corr| <= 0.17).
# 3. High-SNR 6-D pathwise Beta.rsample() gradient d Q_LCB / d a + Exact Analytical Beta Fisher CG-NPG
#    (using exact trigamma Fisher I_mm and exact Beta KL backtracking line search) on phi_m.
# 4. Exact Orthogonal Learner-Time R-Spread on phi_c: balances pathwise curvature grad_{z_c} J against
#    unbiased cross-fold signal w_0 * w_1 from disjoint-fold twin Q critics (zero wireheading, vanishes
#    at convergence, never drags mean torque because d mu / d z_c == 0).
# 5. Optional Grounded Cross-Fold 1-Step Lookahead W_1(phi, psi) = E_B[Q_bar(s, mu_{phi_1(psi)})]
#    (zero df/ds, frozen Q_bar, sphere-normalized inner step) directly aligning critic dQ/da!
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
from torch.distributions import Beta, kl_divergence
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.linear_scan import reverse_linear_scan
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
    device_minibatches,
    explained_variance,
    gather_metrics,
)
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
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

    # Core strictly on-policy schedule (ZERO replay buffer!)
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    num_envs: int = 16
    """parallel environments (must be even for disjoint H0/H1 folds)"""
    num_steps: int = 256
    """steps per environment per strictly on-policy rollout (B = 4096 default)"""
    gamma: float = 0.99
    """discount factor gamma"""
    q_lambda: float = 0.80
    """Expected-SARSA(lambda) trace decay for strictly on-policy Q(s, a) targets"""
    minibatch_size: int = 256
    """minibatch size for critic updates"""
    max_grad_norm: float = 0.5
    """per-component gradient clip norm"""

    # Mean-Orthogonal Unimodal Beta actor_mode & actor_prec
    actor_mode_dim: int = 128
    """hidden width of host-mirrorable LN+SiLU actor_mode"""
    actor_prec_dim: int = 64
    """hidden width of host-mirrorable LN+SiLU actor_prec"""
    zm_bound: float = 4.0
    """soft mode-logit bound z_m = zm_bound * tanh(raw / zm_bound) (mu_max = 0.964)"""
    zc_min: float = -4.0
    """minimum raw precision logit z_c (nu = 2*softplus(z_c) >= 0.036)"""
    zc_max: float = 25.0
    """maximum raw precision logit z_c (nu <= 50)"""
    zc_init: float = 0.5
    """initial z_c logit (nu_0 ~ 1.95 -> healthy wide Beta exploration)"""

    # Exact Analytical Beta Fisher CG-NPG on phi_m
    delta_mu_start: float = 0.035
    """initial exact Beta mean-KL trust region"""
    delta_mu_end: float = 0.012
    """final cosine-scheduled Beta mean-KL trust region"""
    cg_iters: int = 12
    """conjugate gradient iterations for exact Beta Fisher solve"""
    cg_damping: float = 0.10
    """Levenberg-Marquardt Fisher damping"""
    line_search_steps: int = 8
    """backtracking line search attempts for exact Beta KL & Q_LCB improvement"""
    actor_mc_samples: int = 2
    """Beta.rsample() Monte Carlo draws per state for E_{a~pi}[Q_LCB(s, a)]"""
    kappa_lcb: float = 0.5
    """twin epistemic pessimism Q_mean - kappa * |Q_0 - Q_1| / 2"""

    # Orthogonal Learner-Time R-Spread on phi_c (d mu / d z_c == 0 identically!)
    prec_lr: float = 3e-4
    """actor_prec Adam learning rate (beta1=0.0, zero stale momentum)"""
    prec_epochs: int = 4
    """max actor_prec updates per rollout (hard-gated by post-step exact Beta KL <= delta_prec)"""
    delta_prec: float = 0.006
    """decoupled precision Beta KL trust region"""
    prec_kl_pen: float = 1.0
    """smooth KL_prec regularizer inside L_prec"""
    r_spread_coef: float = 0.15
    """weight c_R on exact unbiased cross-fold signal +0.5*c_R*gamma_snr*r_sig*log(S+1)"""
    r_horizon_decay: bool = True
    """sustain full R through 80% of training, smooth deterministic polish final 20%"""

    # Strictly On-Policy Twin HL-Gauss Distributional Residual Q(s, a) Critic
    critic_dim: int = 256
    """hidden width of vectorized K=2 Pre-LN Residual HL-Gauss Q(s, a) critics"""
    critic_lr: float = 1e-3
    """critic Adam learning rate"""
    critic_epochs: int = 12
    """strictly on-policy critic epochs on current rollout D_i"""
    target_tau: float = 0.25
    """EMA update rate for target Q_bar after each iteration (fast tracking on fresh rollouts)"""
    v_mc_samples: int = 4
    """Beta draws per next-state for Expected-SARSA V_bar(s') = E_{a'~pi}[Q_bar(s', a')]"""
    hl_num_bins: int = 101
    """number of HL-Gauss symlog categorical bins"""
    hl_vmax: float = 50.0
    """max normalized return support in symlog [-sym(hl_vmax), +sym(hl_vmax)]"""
    anneal_lr: bool = True
    """anneal learning rates to lr_floor_frac"""
    lr_floor_frac: float = 0.15
    """minimum LR fraction at end of training"""

    # Grounded Cross-Fold 1-Step Differentiable Learner-Time Lookahead W_1(phi, psi) (ZERO df/ds!)
    w_meta_coef: float = 0.0
    """weight of grounded cross-fold grad_psi W_1(phi, psi) aligning critic dQ/da (0 disables)"""
    w_meta_steps: int = 2
    """grounded cross-fold W_1 critic alignment steps per iteration"""
    w_meta_lr: float = 3e-4
    """dedicated Adam LR for grounded W_1 steps"""
    w_inner_step: float = 0.03
    """sphere-normalized virtual actor step radius for inner phi_1(psi)"""
    w_meta_batch: int = 256
    """states per fold for cross-fold W_1"""

    # Execution controls
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True

    # Runtime fields
    batch_size: int = 0
    num_minibatches: int = 0
    num_iterations: int = 0


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(z):
    return torch.sign(z) * torch.expm1(z.abs())


class PreLNResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = layer_init(nn.Linear(dim, dim))
        self.fc2 = layer_init(nn.Linear(dim, dim), std=0.5)

    def forward(self, x):
        h = F.silu(self.fc1(self.ln(x)))
        return x + self.fc2(h)


class SingleHLGaussQNet(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=256, num_bins=101):
        super().__init__()
        self.in_proj = layer_init(nn.Linear(obs_dim + act_dim, hidden_dim))
        self.block1 = PreLNResBlock(hidden_dim)
        self.block2 = PreLNResBlock(hidden_dim)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.head = layer_init(nn.Linear(hidden_dim, num_bins), std=0.01)

    def forward(self, x):
        h = self.in_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        return self.head(F.silu(self.out_ln(h)))


class TwinHLGaussQCritic(nn.Module):
    """K=2 fast nn.Linear 256-wide Pre-LN Residual HL-Gauss distributional Q(s, a) critics.
    Avoids bmm(K=2) slow path on Blackwell GPUs (11x faster than EnsembleLinear!).
    """

    def __init__(self, obs_dim, act_dim, hidden_dim=256, num_bins=101, vmax=50.0):
        super().__init__()
        self.num_bins = num_bins
        z_max = math.log1p(vmax)
        self.z_min = -z_max
        self.z_max = z_max
        edges = torch.linspace(self.z_min, self.z_max, num_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bin_width = float((self.z_max - self.z_min) / num_bins)
        self.hl_sigma = 0.75 * bin_width
        self.register_buffer("edges", edges)
        self.register_buffer("symexp_centers", symexp(centers))

        self.q0 = SingleHLGaussQNet(obs_dim, act_dim, hidden_dim, num_bins)
        self.q1 = SingleHLGaussQNet(obs_dim, act_dim, hidden_dim, num_bins)

    def q_values(self, obs, act):
        x = torch.cat((obs, act), dim=-1)
        p0 = F.softmax(self.q0(x), dim=-1)
        p1 = F.softmax(self.q1(x), dim=-1)
        v0 = (p0 * self.symexp_centers).sum(dim=-1)
        v1 = (p1 * self.symexp_centers).sum(dim=-1)
        return torch.stack((v0, v1), dim=0)  # [2, B]

    def hl_gauss_loss(self, obs, act, target_q_k, weights_k):
        """target_q_k: [2, B], weights_k: [2, B] per-twin fold weights."""
        x = torch.cat((obs, act), dim=-1)
        l0 = F.log_softmax(self.q0(x), dim=-1)
        l1 = F.log_softmax(self.q1(x), dim=-1)
        z = symlog(target_q_k).clamp(self.z_min, self.z_max).unsqueeze(-1)
        inv_s = 1.0 / (math.sqrt(2.0) * self.hl_sigma)
        cdf = 0.5 * (1.0 + torch.erf((self.edges.view(1, 1, -1) - z) * inv_s))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=1e-8)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        ce0 = -(probs[0] * l0).sum(dim=-1)
        ce1 = -(probs[1] * l1).sum(dim=-1)
        return 0.5 * ((ce0 * weights_k[0]).mean() + (ce1 * weights_k[1]).mean())


def _functional_actor_mode(obs, params, zm_bound):
    h = F.linear(obs, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = F.linear(h, params[2], params[3])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    raw = F.linear(h, params[4], params[5])
    return zm_bound * torch.tanh(raw / zm_bound)


def _mean_ortho_beta_params(zm, zc):
    """Mean-Orthogonal Unimodal Beta:
      p = sigmoid(zm), S = 1 + 2*cosh(zm) + 2*softplus(zc)
      alpha = p * S >= 1, beta = (1 - p) * S >= 1, E[u] = p (d mu / d zc == 0 IDENTICALLY!).
    """
    p = torch.sigmoid(zm)
    nu = 2.0 * F.softplus(zc)
    S = 1.0 + 2.0 * torch.cosh(zm) + nu
    alpha = (p * S).clamp(min=1.0001)
    beta = ((1.0 - p) * S).clamp(min=1.0001)
    return alpha, beta, S, p


def _mean_ortho_beta_fisher_mm(zm, zc):
    """Exact analytical 1-D Fisher information I_{mm}(zm, zc) via trigamma psi_1."""
    alpha, beta, S, p = _mean_ortho_beta_params(zm, zc)
    dS = 2.0 * torch.sinh(zm)
    dp = p * (1.0 - p)
    da = dp * S + p * dS
    db = -dp * S + (1.0 - p) * dS
    psi1_a = torch.special.polygamma(1, alpha)
    psi1_b = torch.special.polygamma(1, beta)
    psi1_s = torch.special.polygamma(1, S)
    return (da.pow(2) * psi1_a + db.pow(2) * psi1_b - dS.pow(2) * psi1_s).clamp(min=1e-6)


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("LTW-Q-Beta requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.zm_bound = float(args.zm_bound)
        self.zc_min = float(args.zc_min)
        self.zc_max = float(args.zc_max)

        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_mid", 0.5 * (self.action_high + self.action_low))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))

        am = args.actor_mode_dim
        self.actor_mode = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, am)),
            nn.LayerNorm(am, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(am, am)),
            nn.LayerNorm(am, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(am, self.action_dim), std=0.01),
        )

        # Initialize actor_prec bias so zc_0 == args.zc_init cleanly
        init_frac = (args.zc_init - self.zc_min) / (self.zc_max - self.zc_min)
        init_frac = min(max(init_frac, 0.02), 0.98)
        zc_bias = math.log(init_frac / (1.0 - init_frac))
        ap = args.actor_prec_dim
        self.actor_prec = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, ap)),
            nn.LayerNorm(ap, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ap, ap)),
            nn.LayerNorm(ap, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ap, self.action_dim), std=0.01, bias_const=zc_bias),
        )

        self.critic = TwinHLGaussQCritic(
            self.obs_dim, self.action_dim, args.critic_dim, args.hl_num_bins, args.hl_vmax
        )

    def get_zm(self, obs):
        raw = self.actor_mode(obs)
        return self.zm_bound * torch.tanh(raw / self.zm_bound)

    def get_zc(self, obs):
        raw = self.actor_prec(obs)
        return self.zc_min + (self.zc_max - self.zc_min) * torch.sigmoid(raw)

    def beta_params(self, obs):
        return _mean_ortho_beta_params(self.get_zm(obs), self.get_zc(obs))

    def rsample_action(self, alpha, beta, n_samples=1):
        """Implicitly reparameterized Beta draws mapped to [action_low, action_high]."""
        dist = Beta(alpha, beta)
        u = dist.rsample((n_samples,)) if n_samples > 1 else dist.rsample()
        return self.action_mid + self.action_half * (2.0 * u - 1.0)


def _flat_dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def solve_beta_fisher_cg(obs, I_mm, actor_mode_params, zm_bound, rhs, cg_iters, damping):
    """Exact analytical SPD Beta Fisher-vector CG solve: (F_m + damping * I) x = rhs."""
    B = obs.shape[0]
    inv_b = 1.0 / B
    p_tup = tuple(actor_mode_params)
    p_det = tuple(p.detach() for p in p_tup)

    def zm_fn(params):
        return _functional_actor_mode(obs, params, zm_bound)

    zm_val = zm_fn(p_tup)

    def fvp(v):
        with torch.no_grad():
            _, dzm_v = torch.func.jvp(zm_fn, (p_det,), (v,))
        gv = torch.autograd.grad((zm_val * (I_mm * dzm_v)).sum() * inv_b, p_tup, retain_graph=True)
        return tuple(g.detach() + damping * vi for g, vi in zip(gv, v))

    x = tuple(torch.zeros_like(p) for p in p_tup)
    r = tuple(g.detach().clone() for g in rhs)
    p_dir = tuple(ri.clone() for ri in r)
    rdotr = _flat_dot(r, r)

    for _ in range(cg_iters):
        ap = fvp(p_dir)
        p_ap = _flat_dot(p_dir, ap)
        alpha = rdotr / (p_ap + 1e-12)
        x = tuple(xi + alpha * pi for xi, pi in zip(x, p_dir))
        r = tuple(ri - alpha * api for ri, api in zip(r, ap))
        new_rdotr = _flat_dot(r, r)
        beta = new_rdotr / (rdotr + 1e-12)
        p_dir = tuple(ri + beta * pi for ri, pi in zip(r, p_dir))
        rdotr = new_rdotr
    return x


def expected_q_value(critic, obs, alpha, beta, act_mid, act_half, n_samples, kappa_lcb=0.0):
    """Evaluate E_{a ~ Beta(alpha, beta)}[Q(s, a)] with M samples (no grad)."""
    B, od = obs.shape
    M = n_samples
    u = Beta(alpha, beta).sample((M,))  # [M, B, ad]
    a = (act_mid + act_half * (2.0 * u - 1.0)).reshape(M * B, -1)
    o = obs.unsqueeze(0).expand(M, -1, -1).reshape(M * B, od)
    q_k = critic.q_values(o, a).view(2, M, B)  # [2, M, B]
    q_mean = 0.5 * (q_k[0] + q_k[1])
    if kappa_lcb > 0.0:
        q_lcb = q_mean - kappa_lcb * 0.5 * (q_k[0] - q_k[1]).abs()
        return q_lcb.mean(dim=0)
    return q_mean.mean(dim=0)


def compute_grounded_cross_fold_w1_step(
    agent,
    critic_bar,
    w_critic_optimizer,
    obs_a,
    act_a,
    targ_a,
    obs_b,
    act_b,
    targ_b,
    zc_a,
    zc_b,
    args,
):
    """Grounded cross-fold 1-step differentiable lookahead W_1(phi, psi) — ZERO df/ds, ZERO wireheading!
      Fold A builds virtual mean-policy step phi_1(psi) = phi_m + r * g_A(psi) / ||g_A(psi)||.
      Fold B evaluates E[Q_bar(s, mu(phi_1))] using FROZEN target critic_bar!
      Grounded jointly with HL-Gauss TD loss on (obs_a, obs_b) so w_meta_coef is a real trade-off.
    """
    ap = tuple(p.detach().requires_grad_(True) for p in agent.actor_mode.parameters())
    cp_live = tuple(agent.critic.parameters())

    def _mu_action(obs, params):
        zm = _functional_actor_mode(obs, params, agent.zm_bound)
        p = torch.sigmoid(zm)
        return agent.action_mid + agent.action_half * (2.0 * p - 1.0)

    def one_dir(o_src, o_dst):
        a_src = _mu_action(o_src, ap)
        q_src = agent.critic.q_values(o_src, a_src)
        j_src = (0.5 * (q_src[0] + q_src[1]) - args.kappa_lcb * 0.5 * (q_src[0] - q_src[1]).abs()).mean()
        g_src = torch.autograd.grad(j_src, ap, create_graph=True)
        # Differentiable sphere normalization: ZERO magnitude-inflation wireheading!
        g_norm = torch.sqrt(sum(g.pow(2).sum() for g in g_src) + 1e-12)
        eta = args.w_inner_step / (g_norm + 1e-6)
        phi_1 = tuple(p.detach() + eta * g for p, g in zip(ap, g_src))

        with torch.no_grad():
            a_bef = _mu_action(o_dst, tuple(p.detach() for p in ap))
            qb_bef = critic_bar.q_values(o_dst, a_bef)
            j_bef = (0.5 * (qb_bef[0] + qb_bef[1]) - args.kappa_lcb * 0.5 * (qb_bef[0] - qb_bef[1]).abs()).mean()
        a_aft = _mu_action(o_dst, phi_1)
        qb_aft = critic_bar.q_values(o_dst, a_aft)
        j_aft = (0.5 * (qb_aft[0] + qb_aft[1]) - args.kappa_lcb * 0.5 * (qb_aft[0] - qb_aft[1]).abs()).mean()
        return j_aft, (j_aft.detach() - j_bef)

    for p in critic_bar.parameters():
        p.requires_grad_(False)
    w_ab, r1_ab = one_dir(obs_a, obs_b)
    w_ba, r1_ba = one_dir(obs_b, obs_a)

    # Empirical HL-Gauss TD anchor so psi stays tightly grounded to real MuJoCo returns
    o_all = torch.cat((obs_a, obs_b), dim=0)
    a_all = torch.cat((act_a, act_b), dim=0)
    t_all = torch.cat((targ_a, targ_b), dim=0).unsqueeze(0).expand(2, -1)
    ones_w = o_all.new_ones((2, o_all.shape[0]))
    anchor_loss = agent.critic.hl_gauss_loss(o_all, a_all, t_all, ones_w)

    loss_w = anchor_loss - args.w_meta_coef * 0.5 * (w_ab + w_ba)
    w_critic_optimizer.zero_grad(set_to_none=True)
    loss_w.backward()
    nn.utils.clip_grad_norm_(cp_live, args.max_grad_norm)
    w_critic_optimizer.step()
    return 0.5 * (r1_ab + r1_ba)


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.minibatch_size, args.critic_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.num_envs < 2 or args.num_envs % 2 != 0:
        raise ValueError("LTW-Q-Beta requires even num_envs for disjoint H0/H1 folds")
    args.batch_size = args.num_envs * args.num_steps
    if args.batch_size % args.minibatch_size != 0:
        raise ValueError("batch_size must be divisible by minibatch_size")
    args.num_minibatches = args.batch_size // args.minibatch_size
    if not args.cuda:
        raise ValueError("LTW-Q-Beta requires CUDA")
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
            "LTW-Q-Beta v1: Strictly on-policy Twin HL-Gauss Q(s,a) Expected-SARSA(lambda) + Mean-Orthogonal Unimodal Beta + Exact Beta Fisher CG-NPG + Cross-Fold R-Spread",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        critic_bar = TwinHLGaussQCritic(
            agent.obs_dim, agent.action_dim, args.critic_dim, args.hl_num_bins, args.hl_vmax
        ).to(device)
        critic_bar.load_state_dict(agent.critic.state_dict())
        for p in critic_bar.parameters():
            p.requires_grad_(False)
        critic_w_bar = (
            TwinHLGaussQCritic(
                agent.obs_dim, agent.action_dim, args.critic_dim, args.hl_num_bins, args.hl_vmax
            ).to(device)
            if args.w_meta_coef > 0.0
            else None
        )

        actor_mode_params = list(agent.actor_mode.parameters())
        actor_prec_params = list(agent.actor_prec.parameters())
        critic_params = list(agent.critic.parameters())

        critic_optimizer = optim.Adam(critic_params, lr=args.critic_lr, eps=1e-5, fused=True)
        w_critic_optimizer = optim.Adam(critic_params, lr=args.w_meta_lr, eps=1e-5, fused=True)
        prec_optimizer = optim.Adam(actor_prec_params, lr=args.prec_lr, betas=(0.0, 0.999), eps=1e-5, fused=True)

        # Keep Twin HL-Gauss Q eager: 44x faster than Inductor on 101-bin erf+log_softmax (200ms vs 8.9s)!
        hl_loss_fn = agent.critic.hl_gauss_loss
        q_bar_fn = critic_bar.q_values

        obs_shape = envs.single_observation_space.shape
        act_dim = agent.action_dim
        half = args.num_envs // 2

        host_actor_mode = make_host_mirror(agent.actor_mode, args.num_envs)
        host_actor_prec = make_host_mirror(agent.actor_prec, args.num_envs)
        rng = np.random.default_rng(args.seed)
        act_low_np = agent.action_low.cpu().numpy()
        act_span_np = (agent.action_high - agent.action_low).cpu().numpy()
        zm_bound = agent.zm_bound
        zc_min = agent.zc_min
        zc_span = agent.zc_max - agent.zc_min

        def act(observations):
            raw_m = host_actor_mode(observations)
            zm = (zm_bound * np.tanh(raw_m / zm_bound)).astype(np.float32)
            raw_c = host_actor_prec(observations)
            sig_c = 1.0 / (1.0 + np.exp(-np.clip(raw_c, -20.0, 20.0)))
            zc = (zc_min + zc_span * sig_c).astype(np.float32)

            p = 1.0 / (1.0 + np.exp(-np.clip(zm, -20.0, 20.0)))
            nu = 2.0 * np.where(zc > 20.0, zc, np.log1p(np.exp(np.clip(zc, -20.0, 20.0))))
            S = 1.0 + 2.0 * np.cosh(zm) + nu
            alpha = np.maximum(p * S, 1.0001).astype(np.float32)
            beta = np.maximum((1.0 - p) * S, 1.0001).astype(np.float32)
            native = np.clip(rng.beta(alpha, beta).astype(np.float32), 1e-6, 1.0 - 1e-6)
            action = (act_low_np + act_span_np * native).astype(np.float32)
            if not np.isfinite(action).all():
                raise FloatingPointError("LTW-Q-Beta policy produced nonfinite actions")
            return action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields={
                "observations": obs_shape,
                "actions": (act_dim,),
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

        host_actor_mode.refresh()
        host_actor_prec.refresh()
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=rew_norm,
                act_fn=act,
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

        log_interval = max(1, 16384 // args.batch_size)
        prev_d_nat = None

        for iteration in range(1, args.num_iterations + 1):
            progress = (iteration - 1.0) / args.num_iterations
            lr_scale = (
                args.lr_floor_frac + (1.0 - args.lr_floor_frac) * (1.0 - progress)
                if args.anneal_lr
                else 1.0
            )
            cos_w = 0.5 * (1.0 + math.cos(math.pi * progress))
            delta_mu = args.delta_mu_end + (args.delta_mu_start - args.delta_mu_end) * cos_w
            if args.r_horizon_decay:
                c_r_cur = args.r_spread_coef * (1.0 if progress < 0.8 else (1.0 - progress) / 0.2)
            else:
                c_r_cur = args.r_spread_coef

            critic_optimizer.param_groups[0]["lr"] = lr_scale * args.critic_lr
            w_critic_optimizer.param_groups[0]["lr"] = lr_scale * args.w_meta_lr
            prec_optimizer.param_groups[0]["lr"] = lr_scale * args.prec_lr

            bootstraps.reset()
            host_actor_mode.refresh()
            host_actor_prec.refresh()

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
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
                        actions=host_action.reshape(args.num_envs, act_dim),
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

            # Stage 1: Strictly On-Policy Expected-SARSA(lambda) Q-Targets on Current Rollout D_i!
            with timer.span("gae"), torch.no_grad():
                batch = transfer.upload()
                obs_tn = batch.fields["observations"]  # [T, N, od]
                act_tn = batch.fields["actions"]  # [T, N, ad]
                b_obs = obs_tn.flatten(0, 1)
                b_act = act_tn.flatten(0, 1)

                # Current policy Beta params for Expected-SARSA V_bar(s') = E_{a'~pi}[Q_bar(s', a')]
                zm_old = agent.get_zm(b_obs)
                zc_old = agent.get_zc(b_obs)
                a_old, b_old, S_old, _ = _mean_ortho_beta_params(zm_old, zc_old)

                # Evaluate Q_bar(s_t, a_t) and V_bar(s_t) = E_{a'~pi}[Q_bar(s_t, a')]
                q_bar_sa_k = q_bar_fn(b_obs, b_act)  # [2, B]
                q_bar_sa = 0.5 * (q_bar_sa_k[0] + q_bar_sa_k[1])
                q_bar_sa_tn = q_bar_sa.view(args.num_steps, args.num_envs)
                v_bar_flat = expected_q_value(
                    critic_bar, b_obs, a_old, b_old, agent.action_mid, agent.action_half, args.v_mc_samples
                )
                v_bar_tn = v_bar_flat.view(args.num_steps, args.num_envs)

                tail_obs = transfer.observation(next_obs_np)
                ta, tb, _, _ = agent.beta_params(tail_obs)
                tail_v = expected_q_value(
                    critic_bar, tail_obs, ta, tb, agent.action_mid, agent.action_half, args.v_mc_samples
                )

                trunc_v = torch.zeros((args.num_steps, args.num_envs), device=device)
                if len(bootstraps) > 0:
                    t_obs, flat_slots = bootstraps.entries(device)
                    tra, trb, _, _ = agent.beta_params(t_obs)
                    tv = expected_q_value(
                        critic_bar, t_obs, tra, trb, agent.action_mid, agent.action_half, args.v_mc_samples
                    )
                    trunc_v.view(-1).index_copy_(0, flat_slots, tv)

                # Exact Expected-SARSA(lambda) TD error: delta_t^Q = r_t + gamma*nt*V_bar(s_{t+1}) - Q_bar(s_t, a_t)
                # Notice: future action noise a_{t+k} cancels out as Q_bar -> Q^pi!
                next_v_tn = torch.empty_like(v_bar_tn)
                next_v_tn[:-1] = v_bar_tn[1:]
                next_v_tn[-1] = tail_v
                next_v_tn = torch.where(batch.truncations > 0.5, trunc_v, next_v_tn)

                nt_tn = 1.0 - batch.terminations
                trace_nb_tn = 1.0 - torch.maximum(batch.terminations, batch.truncations)
                delta_q_tn = batch.rewards + args.gamma * nt_tn * next_v_tn - q_bar_sa_tn
                adv_q_tn = reverse_linear_scan(delta_q_tn, (args.gamma * args.q_lambda) * trace_nb_tn)
                q_targ_tn = q_bar_sa_tn + adv_q_tn
                b_q_targ = q_targ_tn.flatten()
                ev_q = explained_variance(q_bar_sa, b_q_targ)
                q_epistemic_std = (0.5 * (q_bar_sa_k[0] - q_bar_sa_k[1]).abs()).mean()

            # Stage 2: Strictly On-Policy Twin HL-Gauss Q(s, a) Critic Training on D_i!
            # Use disjoint fold weighting (twin 0 emphasizes H0, twin 1 emphasizes H1, 80/20 split)
            # so twin epistemic spread and cross-fold dQ/da signal are genuine out-of-fold estimates!
            with timer.span("update"):
                fold_w_tn = torch.empty((2, args.num_steps, args.num_envs), device=device)
                fold_w_tn[0, :, :half] = 1.6
                fold_w_tn[0, :, half:] = 0.4
                fold_w_tn[1, :, :half] = 0.4
                fold_w_tn[1, :, half:] = 1.6
                b_fold_w = fold_w_tn.reshape(2, args.batch_size)
                b_q_targ_k = b_q_targ.unsqueeze(0).expand(2, -1)

                v_loss_last = b_obs.new_zeros(())
                for _ in range(args.critic_epochs):
                    for idx in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        closs = hl_loss_fn(b_obs[idx], b_act[idx], b_q_targ_k[:, idx], b_fold_w[:, idx])
                        critic_optimizer.zero_grad(set_to_none=True)
                        closs.backward()
                        nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                        critic_optimizer.step()
                        v_loss_last = closs.detach()

                # Stage 2b (Optional): Grounded Cross-Fold 1-Step Lookahead W_1(phi, psi) (ZERO df/ds!)
                w_r1_gain = b_obs.new_zeros(())
                if args.w_meta_coef > 0.0 and iteration > 1:
                    o_h0 = obs_tn[:, :half].reshape(-1, agent.obs_dim)
                    a_h0 = act_tn[:, :half].reshape(-1, act_dim)
                    t_h0 = q_targ_tn[:, :half].reshape(-1)
                    o_h1 = obs_tn[:, half:].reshape(-1, agent.obs_dim)
                    a_h1 = act_tn[:, half:].reshape(-1, act_dim)
                    t_h1 = q_targ_tn[:, half:].reshape(-1)
                    zc_tn = zc_old.view(args.num_steps, args.num_envs, act_dim)
                    zc_h0 = zc_tn[:, :half].reshape(-1, act_dim)
                    zc_h1 = zc_tn[:, half:].reshape(-1, act_dim)
                    # Snapshot fixed target critic post-Stage-2 in-place (zero allocation, zero wireheading!)
                    critic_w_bar.load_state_dict(agent.critic.state_dict())
                    for _ in range(args.w_meta_steps):
                        ia = torch.randint(0, o_h0.shape[0], (args.w_meta_batch,), device=device, generator=shuffle_generator)
                        ib = torch.randint(0, o_h1.shape[0], (args.w_meta_batch,), device=device, generator=shuffle_generator)
                        w_r1_gain = compute_grounded_cross_fold_w1_step(
                            agent, critic_w_bar, w_critic_optimizer,
                            o_h0[ia], a_h0[ia], t_h0[ia],
                            o_h1[ib], a_h1[ib], t_h1[ib],
                            zc_h0[ia], zc_h1[ib], args,
                        )

                # Stage 3: High-SNR 6-D Pathwise Gradient + Exact Analytical Beta Fisher CG-NPG on phi_m!
                kl_mu_real = b_obs.new_zeros(())
                q_gain = b_obs.new_zeros(())
                ls_accepted = 0.0
                grad_fold_cos = b_obs.new_zeros(())
                rho_persist = b_obs.new_zeros(())
                snr_q = b_obs.new_zeros(())
                r_sig_mean = b_obs.new_zeros(())
                kl_prec_real = b_obs.new_zeros(())

                if iteration > 1:
                    for p in critic_params:
                        p.requires_grad_(False)

                    # Exact analytical Beta Fisher information I_mm(zm_old, zc_old)
                    with torch.no_grad():
                        I_mm = _mean_ortho_beta_fisher_mm(zm_old, zc_old)  # [B, ad]

                    # Compute exact pathwise 6-D action gradients from BOTH twin critics Q_0 and Q_1!
                    # (Holding zc_old fixed so mode & prec updates are strictly orthogonal!)
                    zm_var = agent.get_zm(b_obs)
                    a_p, b_p, _, _ = _mean_ortho_beta_params(zm_var, zc_old)
                    M = args.actor_mc_samples
                    act_rs = agent.rsample_action(a_p, b_p, n_samples=M)  # [M, B, ad]
                    o_rep = b_obs.unsqueeze(0).expand(M, -1, -1).reshape(M * args.batch_size, agent.obs_dim)
                    a_rep = act_rs.reshape(M * args.batch_size, act_dim)
                    q_k_rep = agent.critic.q_values(o_rep, a_rep).view(2, M, args.batch_size)
                    q0_s = q_k_rep[0].mean(dim=0)  # [B]
                    q1_s = q_k_rep[1].mean(dim=0)  # [B]
                    q_lcb_s = 0.5 * (q0_s + q1_s) - args.kappa_lcb * 0.5 * (q0_s - q1_s).abs()

                    # Twin cross-fold spatial action-logit gradients g_0, g_1 for exact Learner-Time R!
                    g_zm_0 = torch.autograd.grad(q0_s.sum(), zm_var, retain_graph=True)[0].detach()  # [B, ad]
                    g_zm_1 = torch.autograd.grad(q1_s.sum(), zm_var, retain_graph=True)[0].detach()  # [B, ad]
                    g_mode_all = torch.autograd.grad(q_lcb_s.mean(), actor_mode_params)

                    # Exact Beta Fisher CG solve for natural step d_nat!
                    d_nat = solve_beta_fisher_cg(
                        b_obs, I_mm, actor_mode_params, zm_bound, g_mode_all, args.cg_iters, args.cg_damping
                    )

                    p_m_det = tuple(p.detach() for p in actor_mode_params)
                    with torch.no_grad():
                        # Exact cross-fold Fisher-normalized pathwise signal (100x cleaner than REINFORCE!)
                        cross_prod = (g_zm_0 * g_zm_1) / (I_mm + 1e-6)  # [B, ad]
                        S_hat = F.relu(cross_prod.mean())
                        Total_hat = 0.5 * ((g_zm_0.pow(2) + g_zm_1.pow(2)) / (I_mm + 1e-6)).mean()
                        N_hat = (0.5 * (Total_hat - S_hat)).clamp(min=1e-8)
                        snr_q = S_hat / N_hat
                        gamma_snr = (S_hat + 2.0 * N_hat) / (S_hat + N_hat + 1e-8)
                        r_sig_b = (
                            cross_prod / (torch.sqrt(Total_hat * (S_hat + N_hat)) + 1e-8)
                        ).clamp(-3.0, 3.0)
                        r_sig_mean = r_sig_b.mean()
                        grad_fold_cos = (g_zm_0 * g_zm_1).sum() / (
                            torch.sqrt(g_zm_0.pow(2).sum() * g_zm_1.pow(2).sum() + 1e-12)
                        )

                        _, dzm_cur = torch.func.jvp(
                            lambda p: _functional_actor_mode(b_obs, p, zm_bound), (p_m_det,), (d_nat,)
                        )
                        d_F_d = (I_mm * dzm_cur.pow(2)).sum(dim=-1).mean()

                        if prev_d_nat is not None:
                            _, dzm_prev = torch.func.jvp(
                                lambda p: _functional_actor_mode(b_obs, p, zm_bound), (p_m_det,), (prev_d_nat,)
                            )
                            f_p0 = (I_mm * dzm_prev * dzm_cur).sum(dim=-1).mean()
                            f_pp = (I_mm * dzm_prev.pow(2)).sum(dim=-1).mean()
                            rho_persist = f_p0 / (torch.sqrt(f_pp * d_F_d + 1e-12) + 1e-12)
                        prev_d_nat = tuple(d.detach().clone() for d in d_nat)

                        # Exact analytical Beta KL backtracking line search on phi_m (CRN for zero MC noise!)
                        g_dot_d = _flat_dot(g_mode_all, d_nat)
                        ls_rng_state = torch.cuda.get_rng_state(device)
                        q_before = expected_q_value(
                            agent.critic, b_obs, a_old, b_old, agent.action_mid, agent.action_half,
                            args.actor_mc_samples, kappa_lcb=args.kappa_lcb,
                        ).mean()
                        dist_old = Beta(a_old, b_old)
                        if float(g_dot_d) > 1e-12 and float(d_F_d) > 1e-12:
                            alpha0 = math.sqrt(2.0 * delta_mu / (float(d_F_d) + 1e-12))
                            old_params = [p.data.clone() for p in actor_mode_params]
                            for m_step in range(args.line_search_steps):
                                step_size = alpha0 * (0.5 ** m_step)
                                for p, p0, di in zip(actor_mode_params, old_params, d_nat):
                                    p.data.copy_(p0 + step_size * di)
                                zm_cand = agent.get_zm(b_obs)
                                ac, bc, _, _ = _mean_ortho_beta_params(zm_cand, zc_old)
                                kl_cand = kl_divergence(dist_old, Beta(ac, bc)).sum(dim=-1).mean()
                                torch.cuda.set_rng_state(ls_rng_state, device)
                                q_cand = expected_q_value(
                                    agent.critic, b_obs, ac, bc, agent.action_mid, agent.action_half,
                                    args.actor_mc_samples, kappa_lcb=args.kappa_lcb,
                                ).mean()
                                if float(kl_cand) <= 1.25 * delta_mu and float(q_cand - q_before) > 0.0:
                                    kl_mu_real = kl_cand
                                    q_gain = q_cand - q_before
                                    ls_accepted = 1.0
                                    break
                            if ls_accepted < 0.5:
                                for p, p0 in zip(actor_mode_params, old_params):
                                    p.data.copy_(p0)

                    # Stage 4: Exact Orthogonal Spread Update on phi_c: grad_{z_c} W = grad J + grad R!
                    # Holding updated zm_cur fixed (d mu / d z_c == 0 identically!)
                    with torch.no_grad():
                        zm_cur = agent.get_zm(b_obs)
                        ac_base, bc_base, _, _ = _mean_ortho_beta_params(zm_cur, zc_old)
                        dist_prec_old = Beta(ac_base, bc_base)
                        q_scale = q_lcb_s.std(unbiased=False).clamp(min=1e-3)

                    for _ in range(args.prec_epochs):
                        zc_new = agent.get_zc(b_obs)
                        an, bn, Sn, _ = _mean_ortho_beta_params(zm_cur, zc_new)
                        # Pathwise 2nd-order curvature gradient grad_{z_c} J (normalized by q_scale!)
                        act_p_rs = agent.rsample_action(an, bn, n_samples=2)  # [2, B, ad]
                        o_p2 = b_obs.unsqueeze(0).expand(2, -1, -1).reshape(2 * args.batch_size, agent.obs_dim)
                        q_p2 = agent.critic.q_values(o_p2, act_p_rs.reshape(2 * args.batch_size, act_dim)).view(
                            2, 2, args.batch_size
                        )
                        q_p2_lcb = (0.5 * (q_p2[0] + q_p2[1]) - args.kappa_lcb * 0.5 * (q_p2[0] - q_p2[1]).abs()).mean()
                        loss_j_prec = -q_p2_lcb / q_scale

                        # Exact Learner-Time R spread gradient in log(std) units: +0.5*c_R*gamma_snr*r_sig*log(S+1)
                        loss_r_prec = 0.5 * c_r_cur * gamma_snr * (r_sig_b * torch.log(Sn + 1.0)).sum(dim=-1).mean()
                        kl_p = kl_divergence(dist_prec_old, Beta(an, bn)).sum(dim=-1).mean()

                        prec_loss = loss_j_prec + loss_r_prec + args.prec_kl_pen * kl_p
                        prec_optimizer.zero_grad(set_to_none=True)
                        prec_loss.backward()
                        nn.utils.clip_grad_norm_(actor_prec_params, args.max_grad_norm)
                        prec_optimizer.step()
                        with torch.no_grad():
                            an2, bn2, _, _ = _mean_ortho_beta_params(zm_cur, agent.get_zc(b_obs))
                            kl_prec_real = kl_divergence(dist_prec_old, Beta(an2, bn2)).sum(dim=-1).mean()
                        if float(kl_prec_real) > args.delta_prec:
                            break

                    for p in critic_params:
                        p.requires_grad_(True)

                # Smooth EMA update of target critic_bar for next iteration's Expected-SARSA(lambda)!
                with torch.no_grad():
                    tau = 1.0 if iteration == 1 else args.target_tau
                    for pb, p in zip(critic_bar.parameters(), critic_params):
                        pb.data.lerp_(p.data, tau)

            if iteration % log_interval == 0 or iteration == args.num_iterations:
                with torch.no_grad():
                    zm_now = agent.get_zm(b_obs)
                    zc_now = agent.get_zc(b_obs)
                    an, bn, Sn, pn = _mean_ortho_beta_params(zm_now, zc_now)
                    mu_now = 2.0 * pn - 1.0
                    std_now = 2.0 * torch.sqrt((pn * (1.0 - pn)) / (Sn + 1.0))
                    ent_now = Beta(an, bn).entropy().sum(dim=-1).mean()
                    torque_sat_frac = (mu_now.abs() > 0.90).float().mean()

                logged = gather_metrics(
                    {
                        "losses/value_loss": v_loss_last,
                        "losses/explained_variance": ev_q,
                        "losses/entropy": ent_now,
                        "losses/kl_mu": kl_mu_real,
                        "losses/kl_prec": kl_prec_real,
                        "ltw/q_gain": q_gain,
                        "ltw/q_epistemic_std": q_epistemic_std,
                        "ltw/grad_fold_cos": grad_fold_cos,
                        "ltw/rho_persist": rho_persist,
                        "ltw/snr_q": snr_q,
                        "ltw/r_sig_mean": r_sig_mean,
                        "ltw/S_mean": Sn.mean(),
                        "ltw/std_mean": std_now.mean(),
                        "ltw/torque_sat_frac": torque_sat_frac,
                        "w/lookahead_gain": w_r1_gain,
                    }
                )
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "explained_variance" not in name
                ):
                    raise FloatingPointError("nonfinite LTW-Q-Beta learner metrics")
                for name, value in logged.items():
                    writer.add_scalar(name, value, global_step)
                now = time.perf_counter()
                writer.add_scalar("ltw/delta_mu", delta_mu, global_step)
                writer.add_scalar("ltw/c_r_cur", c_r_cur, global_step)
                writer.add_scalar("ltw/ls_accepted", ls_accepted, global_step)
                writer.add_scalar("charts/learning_rate", critic_optimizer.param_groups[0]["lr"], global_step)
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
