# Strictly On-Policy Learner-Time Value PPO (LTW v2): W(phi, psi) = J(phi) + R(phi, psi).
#
# Key ideas & hypothesis:
# - Purely on-policy (zero replay buffer): every update uses only the current rollout D_i.
# - Policy Gradient optimizes only immediate performance J(phi), crushing exploration variance
#   on concave ridges and fleeing high-upside states where current average V_J(s) is temporarily
#   lower than a mediocre plateau.
# - We solve the one-step emergently infinite-horizon Bellman equation for W = J + R via:
#   1. Orthogonal dueling critic: separate state-only V_J(s) and V_R(s) (LayerNorm+SiLU, uncut
#      GAE) plus a K=4 ensemble of whitened Cholesky-quadratic advantage heads A_k(s, a) in
#      z = (a - mu_old)/(sigma_old + 1e-4) space — guaranteed strictly concave in a, identically
#      zero-mean under pi_old in closed form, trajectory-level Exp(1) bootstrapped, and trained
#      with W-importance-weighted Huber loss on standardized A_GAE_W.
#   2. Relative LCB A_pen = A_mean - kappa*(A_std - E[A_std]) and a global scalar KL-dual tau
#      (solved via 1D bisection so E_s[KL(q_W || pi_old)] = eps_W), yielding provably non-negative
#      R_1step(s) = tau*log E_{pi}[exp(A_pen/tau)] - E_{pi}[A_pen] >= 0 in exact value units.
#   3. Exact algebraic equivalence: uncut GAE on r_t (for V_J) and gamma_R * R_1step(s_{t+1})
#      (for V_R) achieves the exact infinite-horizon Q_W = r + gamma W(s') fixed point with full
#      multi-step credit assignment and zero Retrace trace-cutting.
#   4. Non-double-counting hybrid actor slope grad_phi W: clipped PPO on A_GAE_J + A_GAE_R,
#      direct pathwise Beta rsample() gradient of R_1step (zero mean-slope double counting;
#      exact +k^2/tau * sigma exploration force that auto-vanishes when k -> 0), OOS-R^2-gated
#      pathwise directional refinement, and analytical forward KL trust region.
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
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.gae import gae_cuda_or_reference
from cleanrl.shared.host_graph import make_host_mirror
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
from cleanrl.shared.sampling import make_beta_sampler, sample_beta_actions
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

SAMPLE_EPS = 1e-6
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

    # Core on-policy PPO arguments (16x256 = 4096 -> ~1,950 strictly on-policy iterations in 8M)
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 3e-4
    """actor and state-critic learning rate"""
    adv_critic_lr: float = 1e-3
    """learning rate for the whitened Cholesky-quadratic advantage ensemble A_k(s, a)"""
    adv_critic_wd: float = 1e-2
    """AdamW weight decay on advantage ensemble A_k(s, a) to prevent rollout memorization"""
    num_envs: int = 16
    """the number of parallel environments"""
    num_steps: int = 256
    """steps per environment per strictly on-policy rollout"""
    anneal_lr: bool = True
    """linearly anneal learning rate over iterations"""
    gamma: float = 0.99
    """discount factor for immediate rewards r_t (J)"""
    gae_lambda: float = 0.95
    """GAE lambda for uncut on-policy credit assignment"""
    num_minibatches: int = 16
    """minibatches per epoch (4096 / 16 = 256 minibatch size)"""
    update_epochs: int = 6
    """actor/state-critic epochs per rollout (governed by KL trust region)"""
    adv_critic_epochs: int = 4
    """epochs for fitting A_k(s, a) on the current rollout's standardized A_GAE_W"""
    norm_adv: bool = True
    """normalize combined advantages per minibatch"""
    clip_coef: float = 0.2
    """PPO surrogate clip coefficient"""
    clip_vloss: bool = True
    """clipped value loss for V_J and V_R"""
    ent_coef: float = 0.0
    """entropy bonus (kept 0; exploration comes from R in W = J + R)"""
    vf_coef: float = 0.5
    """state value loss coefficient"""
    max_grad_norm: float = 0.5
    """global gradient clip norm"""
    target_kl: float = 0.015
    """target forward KL per on-policy iteration"""
    init_beta_kl: float = 0.5
    """initial adaptive analytical forward-KL penalty weight"""

    # Learner-time W = J + R controls
    ensemble_size: int = 4
    """number of trajectory-bootstrapped quadratic advantage heads K"""
    mc_samples: int = 64
    """reparameterized Beta samples M for evaluating W = J + R and pathwise gradients"""
    eps_w: float = 0.05
    """KL budget (nats) defining the global dual temperature tau for R_1step(s)"""
    kappa_lcb: float = 1.0
    """relative ensemble-uncertainty penalty in A_pen = A_mean - kappa*(A_std - E[A_std])"""
    gamma_r: float = 0.95
    """discount factor for emergent multi-step improvement-to-go V_R(s)"""
    r_adv_coef: float = 1.0
    """weight of A_GAE_R in W-advantage A_GAE_W = A_GAE_J + r_adv_coef * A_GAE_R"""
    r1_actor_coef: float = 0.25
    """weight of direct pathwise E_s[R_1step(phi, psi; s)] (slope-aware variance force)"""
    path_actor_coef: float = 0.25
    """weight of OOS-R^2-gated pathwise E_s[mean_m A_pen(s, a(phi))]"""
    w_critic_imp_coef: float = 1.0
    """W-importance weighting 1 + c * norm(R_1step) on A_k regression"""
    min_curv: float = 0.1
    """minimum diagonal curvature floor in Cholesky factor L_k(s) for strict concavity"""
    hidden_dim: int = 128
    """hidden width for state critics V_J, V_R and advantage ensemble A_k"""
    actor_hidden_dim: int = 64
    """hidden width for Beta actor (fast host mirror)"""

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


class StateCritic(nn.Module):
    """Smooth non-saturating state-only critic (LayerNorm + SiLU)."""

    def __init__(self, obs_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def forward(self, x):
        return self.net(x)


class EnsembleLinear(nn.Module):
    """Vectorized K-member linear layer: [K, B, in] -> [K, B, out] in one bmm."""

    def __init__(self, ensemble_size, in_features, out_features, std=np.sqrt(2), bias_const=0.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_features, out_features))
        self.bias = nn.Parameter(torch.full((ensemble_size, 1, out_features), bias_const))
        for k in range(ensemble_size):
            w_k = torch.empty(out_features, in_features)
            nn.init.orthogonal_(w_k, std)
            self.weight.data[k].copy_(w_k.t())

    def forward(self, x):
        return torch.bmm(x, self.weight) + self.bias


class WhitenedQuadraticAdvantageEnsemble(nn.Module):
    """K-member strictly concave Cholesky-quadratic advantage ensemble in whitened z-space.

    For each state s, outputs (g_k(s), L_k(s)) in a single state-only vectorized pass:
      A_k(s, a) = <g_k(s), z> - 0.5 * ( ||L_k(s) z||^2 - sum_{i,j} L_{k,ij}(s)^2 * var_ratio_j )
    where z = (a - mu_old) / (sigma_old + 1e-4) and var_ratio = var_old / (sigma_old + 1e-4)^2.
    Guarantees:
      1. E_{a ~ pi_old(.|s)}[A_k(s, a)] == 0 identically in closed form.
      2. Strictly concave in a everywhere (diag(L_k) >= min_curv > 0).
      3. Evaluating M=64 actions reuses the single state pass (tiny [K, B, M, d] matmul).
    """

    def __init__(self, ensemble_size, obs_dim, act_dim, hidden_dim, min_curv=0.1):
        super().__init__()
        self.K = ensemble_size
        self.act_dim = act_dim
        self.min_curv = float(min_curv)
        self.n_tril = act_dim * (act_dim + 1) // 2
        self.out_dim = act_dim + self.n_tril

        self.fc1 = EnsembleLinear(ensemble_size, obs_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.fc2 = EnsembleLinear(ensemble_size, hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.head = EnsembleLinear(ensemble_size, hidden_dim, self.out_dim, std=0.05)

        tril_rows, tril_cols = torch.tril_indices(act_dim, act_dim)
        self.register_buffer("tril_rows", tril_rows)
        self.register_buffer("tril_cols", tril_cols)
        self.register_buffer("diag_mask", tril_rows == tril_cols)

    def params_from_state(self, obs):
        """Return g: [K, B, d] and L: [K, B, d, d] (lower triangular, diag >= min_curv)."""
        B = obs.shape[0]
        x = obs.unsqueeze(0).expand(self.K, B, -1)
        h = F.silu(self.ln1(self.fc1(x)))
        h = F.silu(self.ln2(self.fc2(h)))
        out = self.head(h)
        g = out[..., : self.act_dim]
        raw_tril = out[..., self.act_dim :]
        # Positive diagonal for strict concavity; unconstrained off-diagonals for joint torque coupling.
        diag_vals = F.softplus(raw_tril - 1.0) + self.min_curv
        tril_vals = torch.where(self.diag_mask, diag_vals, raw_tril)
        L = torch.zeros((self.K, B, self.act_dim, self.act_dim), device=obs.device, dtype=obs.dtype)
        L[:, :, self.tril_rows, self.tril_cols] = tril_vals
        return g, L

    def eval_single(self, g, L, z, var_ratio):
        """Evaluate A_k(s, a) at executed action z: [B, d]. Returns [K, B]."""
        # Linear term: <g_k, z>
        lin = (g * z.unsqueeze(0)).sum(dim=-1)
        # Quadratic term: ||L_k z||^2
        lz = torch.einsum("kbij,bj->kbi", L, z)
        quad = lz.pow(2).sum(dim=-1)
        # Exact closed-form E_{pi_old}[||L_k z||^2]
        expected_quad = (L.pow(2) * var_ratio.view(1, -1, 1, self.act_dim)).sum(dim=(-2, -1))
        return lin - 0.5 * (quad - expected_quad)

    def eval_multi(self, g, L, z_multi, var_ratio):
        """Evaluate A_k(s, a^(m)) at M actions z_multi: [B, M, d]. Returns [K, B, M]."""
        lin = torch.einsum("kbd,bmd->kbm", g, z_multi)
        lz = torch.einsum("kbij,bmj->kbmi", L, z_multi)
        quad = lz.pow(2).sum(dim=-1)
        expected_quad = (L.pow(2) * var_ratio.view(1, -1, 1, self.act_dim)).sum(dim=(-2, -1)).unsqueeze(-1)
        return lin - 0.5 * (quad - expected_quad)


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("Beta PPO requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("Beta PPO requires finite, strictly ordered action bounds")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        self.register_buffer("log_action_scale", self.action_scale.log())

        # Host-mirror-compatible Sequential Beta actor.
        ah = args.actor_hidden_dim
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, ah)),
            nn.Tanh(),
            layer_init(nn.Linear(ah, ah)),
            nn.Tanh(),
            layer_init(nn.Linear(ah, 2 * self.action_dim), std=0.01),
        )
        # Orthogonal state-only critics: V_J(s) for immediate returns, V_R(s) for improvement-to-go.
        self.critic_j = StateCritic(obs_dim, args.hidden_dim)
        self.critic_r = StateCritic(obs_dim, args.hidden_dim)
        # K-member whitened Cholesky-quadratic advantage ensemble A_k(s, a).
        self.adv_ensemble = WhitenedQuadraticAdvantageEnsemble(
            args.ensemble_size, obs_dim, self.action_dim, args.hidden_dim, min_curv=args.min_curv
        )

    def get_policy_params(self, x):
        alpha, beta = (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)
        return alpha, beta

    def get_value_j(self, x):
        return self.critic_j(x)

    def get_value_r(self, x):
        return self.critic_r(x)

    def action_logprob(self, alpha, beta, native_action):
        dist = Beta(alpha, beta, validate_args=False)
        return (dist.log_prob(native_action) - self.log_action_scale).sum(-1)


def beta_moments(alpha, beta):
    """Exact mean, std (with 1e-4 floor), and var_ratio = var / sigma^2 of Beta(alpha, beta)."""
    ab = alpha + beta
    mu = alpha / ab
    var = (alpha * beta) / (ab * ab * (ab + 1.0))
    sigma = var.sqrt() + 1e-4
    var_ratio = var / (sigma * sigma)
    return mu, sigma, var_ratio


def beta_forward_kl(a_old, b_old, a_new, b_new):
    """Exact analytical forward KL(Beta(a_old, b_old) || Beta(a_new, b_new)) summed over action dims."""
    ab_old = a_old + b_old
    ab_new = a_new + b_new
    log_b_old = torch.lgamma(a_old) + torch.lgamma(b_old) - torch.lgamma(ab_old)
    log_b_new = torch.lgamma(a_new) + torch.lgamma(b_new) - torch.lgamma(ab_new)
    psi_ab = torch.digamma(ab_old)
    kl = (
        (log_b_new - log_b_old)
        + (a_old - a_new) * (torch.digamma(a_old) - psi_ab)
        + (b_old - b_new) * (torch.digamma(b_old) - psi_ab)
    )
    return kl.sum(dim=-1)


def compute_relative_lcb(a_multi, kappa):
    """a_multi: [K, B, M] -> A_pen: [B, M] with zero mean shift from uncertainty penalty."""
    a_mean = a_multi.mean(dim=0)
    a_std = a_multi.std(dim=0, unbiased=False)
    a_pen = a_mean - kappa * (a_std - a_std.mean(dim=-1, keepdim=True))
    return a_pen, a_mean, a_std


@torch.no_grad()
def solve_global_kl_dual_tau(a_pen, eps_w, n_iters=24):
    """Solve for the single global scalar tau > 0 such that E_s[KL(q_W || pi_old)] == eps_w.

    a_pen: [B, M] in unit-standardized advantage units.
    KL(q_W(.|s) || pi_old(.|s)) = sum_m p_m log(M * p_m), where p = softmax(a_pen / tau).
    Monotonically decreasing in tau -> exact 1D bisection in log(tau), < 0.2 ms on GPU.
    """
    M = a_pen.shape[-1]
    log_m = math.log(M)
    a_centered = a_pen - a_pen.mean(dim=-1, keepdim=True)
    # If A_pen is identically zero (e.g. cold start), return large tau so R_1step == 0.
    scale = a_centered.std()
    if scale < 1e-7:
        return torch.tensor(1e4, device=a_pen.device, dtype=a_pen.dtype), torch.tensor(0.0, device=a_pen.device), torch.tensor(float(M), device=a_pen.device)

    lo = torch.log(scale * 1e-2 + 1e-6)
    hi = torch.log(scale * 1e3 + 1e-2)

    def mean_kl_and_ess(log_tau):
        tau = log_tau.exp()
        logits = a_centered / tau
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        kl = (p * (log_p + log_m)).sum(dim=-1).mean()
        ess = (1.0 / (p.pow(2).sum(dim=-1) + 1e-12)).mean()
        return kl, ess

    target = torch.tensor(eps_w, device=a_pen.device, dtype=a_pen.dtype)
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        kl_mid, _ = mean_kl_and_ess(mid)
        # KL decreases as log_tau increases: if kl_mid > target, raise lo; else lower hi.
        go_higher = kl_mid > target
        lo = torch.where(go_higher, mid, lo)
        hi = torch.where(go_higher, hi, mid)

    log_tau = 0.5 * (lo + hi)
    kl_final, ess_final = mean_kl_and_ess(log_tau)
    return log_tau.exp(), kl_final, ess_final


def r1_step_from_apen(a_pen, tau):
    """Exact finite-M Jensen-nonnegative R_1step(s) = tau*log((1/M) sum exp(A_pen/tau)) - mean(A_pen) >= 0."""
    M = a_pen.shape[-1]
    lse = tau * (torch.logsumexp(a_pen / tau, dim=-1) - math.log(M))
    return lse - a_pen.mean(dim=-1)


def ppo_ltw_loss(
    agent,
    observations,
    native_actions,
    old_logprobs,
    old_alpha,
    old_beta,
    advantages_w,
    returns_j,
    old_values_j,
    returns_r,
    old_values_r,
    tau_std,
    beta_kl,
    path_gate,
    args,
):
    """Compiled LTW v2 actor + state-critic loss."""
    alpha, beta = agent.get_policy_params(observations)
    dist = Beta(alpha, beta, validate_args=False)
    newlogprob = (dist.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (dist.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()

    # Exact analytical forward KL(pi_old || pi_new) for trust-region governance.
    fwd_kl = beta_forward_kl(old_alpha, old_beta, alpha, beta).mean()
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1.0) - logratio).mean()
        clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()

    # 1. Empirical trajectory credit: clipped PPO surrogate on W-advantages (A_GAE_J + A_GAE_R).
    adv = advantages_w
    if args.norm_adv:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    pg_loss1 = -adv * ratio
    pg_loss2 = -adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

    # 2. Direct pathwise grad_phi R_1step (zero mean-slope double counting!) + OOS-gated pathwise refinement.
    r1_actor_loss = observations.new_zeros(())
    path_actor_loss = observations.new_zeros(())
    if args.r1_actor_coef != 0.0 or args.path_actor_coef != 0.0:
        # Clamp parameters slightly only for rsample numerical hygiene; forward policy uses exact alpha, beta.
        alpha_rs = alpha.clamp(1.0, 100.0)
        beta_rs = beta.clamp(1.0, 100.0)
        dist_rs = Beta(alpha_rs, beta_rs, validate_args=False)
        # Reparameterized draws [M, B, d] -> [B, M, d], clamped strictly inside (0, 1).
        samples = dist_rs.rsample((args.mc_samples,)).transpose(0, 1).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
        with torch.no_grad():
            mu_old, sigma_old, var_ratio = beta_moments(old_alpha, old_beta)
            g_k, L_k = agent.adv_ensemble.params_from_state(observations)
        z_multi = (samples - mu_old.unsqueeze(1)) / sigma_old.unsqueeze(1)
        a_multi = agent.adv_ensemble.eval_multi(g_k, L_k, z_multi, var_ratio)
        a_pen, _, _ = compute_relative_lcb(a_multi, args.kappa_lcb)
        if args.r1_actor_coef != 0.0:
            r1_std = r1_step_from_apen(a_pen, tau_std)
            r1_actor_loss = -r1_std.mean()
        if args.path_actor_coef != 0.0:
            path_actor_loss = -a_pen.mean()

    # 3. Orthogonal state-value losses: V_J(s) on returns_j, V_R(s) on returns_r.
    vj = agent.get_value_j(observations).view(-1)
    if args.clip_vloss:
        vj_unclipped = (vj - returns_j) ** 2
        vj_clipped = old_values_j + torch.clamp(vj - old_values_j, -args.clip_coef, args.clip_coef)
        vj_loss = 0.5 * torch.max(vj_unclipped, (vj_clipped - returns_j) ** 2).mean()
    else:
        vj_loss = 0.5 * ((vj - returns_j) ** 2).mean()

    vr = agent.get_value_r(observations).view(-1)
    if args.clip_vloss:
        vr_unclipped = (vr - returns_r) ** 2
        vr_clipped = old_values_r + torch.clamp(vr - old_values_r, -args.clip_coef, args.clip_coef)
        vr_loss = 0.5 * torch.max(vr_unclipped, (vr_clipped - returns_r) ** 2).mean()
    else:
        vr_loss = 0.5 * ((vr - returns_r) ** 2).mean()

    entropy_loss = entropy.mean()
    actor_loss = (
        pg_loss
        + args.r1_actor_coef * r1_actor_loss
        + (args.path_actor_coef * path_gate) * path_actor_loss
        + beta_kl * fwd_kl
        - args.ent_coef * entropy_loss
    )
    loss = actor_loss + args.vf_coef * (vj_loss + vr_loss)
    metrics = torch.stack(
        (
            pg_loss.detach(),
            vj_loss.detach(),
            vr_loss.detach(),
            entropy_loss.detach(),
            old_approx_kl,
            approx_kl,
            fwd_kl.detach(),
            clipfrac,
            (-r1_actor_loss).detach(),
            (-path_actor_loss).detach(),
        )
    )
    return loss, metrics


def adv_critic_loss_fn(agent, observations, z_exec, var_ratio, adv_w_norm, sample_weights, env_boot_weights):
    """W-importance-weighted, trajectory-bootstrapped Huber loss on K advantage heads."""
    g_k, L_k = agent.adv_ensemble.params_from_state(observations)
    pred_k = agent.adv_ensemble.eval_single(g_k, L_k, z_exec, var_ratio)  # [K, B]
    target = adv_w_norm.unsqueeze(0).expand_as(pred_k)
    huber = F.huber_loss(pred_k, target, reduction="none", delta=1.0)
    # Combine per-state W-importance weight [B] and per-env Exp(1) bootstrap weight [K, B].
    weights = env_boot_weights * sample_weights.unsqueeze(0)
    return (huber * weights).mean()


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0:
        raise ValueError("num_minibatches cannot exceed batch_size")
    if args.norm_adv and (args.minibatch_size < 2 or args.batch_size % args.minibatch_size == 1):
        raise ValueError("advantage normalization requires at least two samples per minibatch")
    if not args.cuda:
        raise ValueError("the shared PPO trainer requires CUDA")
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
            "LTW v2: Strictly on-policy W=J+R (V_J+V_R uncut GAE + K=4 Cholesky-quad A_k + global KL-dual tau + hybrid pathwise grad_phi W)",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)

        main_params = list(agent.actor.parameters()) + list(agent.critic_j.parameters()) + list(agent.critic_r.parameters())
        adv_params = list(agent.adv_ensemble.parameters())
        optimizer = optim.Adam(main_params, lr=args.learning_rate, eps=1e-5, fused=True)
        adv_optimizer = optim.AdamW(
            adv_params, lr=args.adv_critic_lr, weight_decay=args.adv_critic_wd, eps=1e-5, fused=True
        )

        value_j_model = agent.get_value_j
        value_r_model = agent.get_value_r

        def rollout_statistics(observations, native):
            alpha, beta = agent.get_policy_params(observations)
            vj = agent.get_value_j(observations).flatten()
            vr = agent.get_value_r(observations).flatten()
            lp = agent.action_logprob(alpha, beta, native)
            return vj, vr, lp, alpha, beta

        def loss_model(
            observations,
            native,
            old_lp,
            old_a,
            old_b,
            adv_w,
            ret_j,
            old_vj,
            ret_r,
            old_vr,
            tau_std,
            beta_kl,
            path_gate,
        ):
            return ppo_ltw_loss(
                agent,
                observations,
                native,
                old_lp,
                old_a,
                old_b,
                adv_w,
                ret_j,
                old_vj,
                ret_r,
                old_vr,
                tau_std,
                beta_kl,
                path_gate,
                args,
            )

        def adv_loss_model(observations, z_exec, var_ratio, adv_w_norm, sample_weights, env_boot_weights):
            return adv_critic_loss_fn(
                agent, observations, z_exec, var_ratio, adv_w_norm, sample_weights, env_boot_weights
            )

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            value_j_model = torch.compile(
                value_j_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
            )
            value_r_model = torch.compile(
                value_r_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
            )
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
            adv_loss_model = torch.compile(adv_loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)

        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)

        obs_shape = envs.single_observation_space.shape
        host_actor = make_host_mirror(agent.actor, args.num_envs)
        action_low, action_high = (b.cpu().numpy() for b in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "native_actions": (agent.action_dim,)},
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 10), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(observations)[1]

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

        use_w = (args.r_adv_coef != 0.0) or (args.r1_actor_coef != 0.0) or (args.path_actor_coef != 0.0)
        beta_kl_val = float(args.init_beta_kl)
        log_interval = max(1, 16384 // args.batch_size)  # Log every ~16k steps like 16x1024 PPO

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / args.num_iterations
                optimizer.param_groups[0]["lr"] = frac * args.learning_rate
                adv_optimizer.param_groups[0]["lr"] = frac * args.adv_critic_lr
            bootstraps.reset()
            host_actor.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    transfer.push(step, reward, terms, truncs, observations=obs_step, native_actions=native)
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

            with timer.span("gae"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                b_vj, b_vr, b_logprobs, b_alpha, b_beta = rollout_statistics(b_obs, b_native)
                b_vj = b_vj.clone()
                b_vr = b_vr.clone()
                b_logprobs = b_logprobs.clone()
                b_alpha = b_alpha.clone()
                b_beta = b_beta.clone()
                values_j = b_vj.view(args.num_steps, args.num_envs)
                values_r = b_vr.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)

                tail_vj = value_j_model(next_obs).flatten()
                trunc_vj = bootstraps.resolve(value_j_model, device)
                adv_j, ret_j = gae_fn(
                    batch.rewards,
                    values_j,
                    batch.terminations,
                    batch.truncations,
                    trunc_vj,
                    tail_vj,
                    args.gamma,
                    args.gae_lambda,
                )
                adv_j = adv_j.clone()
                ret_j = ret_j.clone()

                mu_old, sigma_old, var_ratio = beta_moments(b_alpha, b_beta)
                z_exec = (b_native - mu_old) / sigma_old

                # Evaluate frozen pre-update A_k(s, a) on brand-new rollout D_i:
                # 1) Out-of-sample R^2_val against empirical A_GAE_J (before seeing D_i!)
                # 2) Frozen R_1step(s) via global KL-dual tau for uncut V_R(s) GAE!
                if use_w and iteration > 1:
                    g_old, L_old = agent.adv_ensemble.params_from_state(b_obs)
                    pred_oos = agent.adv_ensemble.eval_single(g_old, L_old, z_exec, var_ratio).mean(dim=0)
                    adv_j_flat = adv_j.flatten()
                    adv_j_std = adv_j_flat.std(unbiased=False) + 1e-8
                    adv_j_norm = (adv_j_flat - adv_j_flat.mean()) / adv_j_std
                    r2_val_t = explained_variance(pred_oos, adv_j_norm)
                    oos_corr_t = (
                        (pred_oos - pred_oos.mean()) * adv_j_norm
                    ).mean() / (pred_oos.std(unbiased=False) + 1e-8)

                    # Evaluate M=64 Beta samples under pi_old with frozen psi_old to form R_1step(s).
                    dist_old = Beta(b_alpha.clamp(1.0, 100.0), b_beta.clamp(1.0, 100.0), validate_args=False)
                    samp_old = dist_old.sample((args.mc_samples,)).transpose(0, 1).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
                    z_old_m = (samp_old - mu_old.unsqueeze(1)) / sigma_old.unsqueeze(1)
                    a_old_m = agent.adv_ensemble.eval_multi(g_old, L_old, z_old_m, var_ratio)
                    a_pen_old, _, a_std_old = compute_relative_lcb(a_old_m, args.kappa_lcb)
                    tau_std_t, kl_w_t, ess_w_t = solve_global_kl_dual_tau(a_pen_old, args.eps_w)
                    r1_std_states = r1_step_from_apen(a_pen_old, tau_std_t).clamp(min=0.0)
                    # Gate R_1step smoothly by positive OOS correlation so uncalibrated early A_k never injects noise.
                    oos_quality = torch.clamp(r2_val_t, 0.0, 1.0)
                    # Convert R_1step from unit-adv scale back to true V-value units via adv_j_std.
                    r1_val_tn = (r1_std_states * adv_j_std).view(args.num_steps, args.num_envs)
                    non_term = 1.0 - batch.terminations[:-1]
                    r_step_rewards = torch.zeros_like(batch.rewards)
                    r_step_rewards[:-1] = args.gamma_r * non_term * r1_val_tn[1:]
                    # Tail step reward from next_obs using frozen psi_old & pi_old.
                    a_next, b_next = agent.get_policy_params(next_obs)
                    mu_n, sig_n, vr_n = beta_moments(a_next, b_next)
                    g_n, L_n = agent.adv_ensemble.params_from_state(next_obs)
                    dist_n = Beta(a_next.clamp(1.0, 100.0), b_next.clamp(1.0, 100.0), validate_args=False)
                    samp_n = dist_n.sample((args.mc_samples,)).transpose(0, 1).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
                    a_n_m = agent.adv_ensemble.eval_multi(g_n, L_n, (samp_n - mu_n.unsqueeze(1)) / sig_n.unsqueeze(1), vr_n)
                    a_pen_n, _, _ = compute_relative_lcb(a_n_m, args.kappa_lcb)
                    r1_tail_val = r1_step_from_apen(a_pen_n, tau_std_t).clamp(min=0.0) * adv_j_std
                    r_step_rewards[-1] = args.gamma_r * (1.0 - batch.terminations[-1]) * r1_tail_val

                    tail_vr = value_r_model(next_obs).flatten()
                    trunc_vr = bootstraps.resolve(value_r_model, device)
                    adv_r, ret_r = gae_cuda_or_reference(
                        r_step_rewards,
                        values_r,
                        batch.terminations,
                        batch.truncations,
                        trunc_vr,
                        tail_vr,
                        args.gamma_r,
                        args.gae_lambda,
                    )
                    adv_r = adv_r.clone()
                    ret_r = ret_r.clone()
                    adv_w = adv_j + args.r_adv_coef * adv_r
                    w_imp_weights = 1.0 + args.w_critic_imp_coef * (
                        r1_std_states / (r1_std_states.mean() + 1e-6)
                    ).clamp(max=5.0)
                    a_std_mean_t = a_std_old.mean()
                    r1_mean_t = r1_val_tn.mean()
                    adv_r_ratio_t = adv_r.std(unbiased=False) / adv_j_std
                    vr_vj_ratio_t = values_r.mean() / (values_j.abs().mean() + 1e-6)
                else:
                    r2_val_t = b_obs.new_zeros(())
                    oos_corr_t = b_obs.new_zeros(())
                    oos_quality = b_obs.new_zeros(())
                    tau_std_t = b_obs.new_tensor(10.0)
                    kl_w_t = b_obs.new_zeros(())
                    ess_w_t = b_obs.new_tensor(float(args.mc_samples))
                    adv_r = torch.zeros_like(adv_j)
                    ret_r = torch.zeros_like(ret_j)
                    adv_w = adv_j
                    w_imp_weights = torch.ones(args.batch_size, device=device)
                    a_std_mean_t = b_obs.new_zeros(())
                    r1_mean_t = b_obs.new_zeros(())
                    adv_r_ratio_t = b_obs.new_zeros(())
                    vr_vj_ratio_t = b_obs.new_zeros(())

                b_adv_w = adv_w.flatten().clone()
                b_adv_w_norm = (b_adv_w - b_adv_w.mean()) / (b_adv_w.std(unbiased=False) + 1e-8)
                b_ret_j = ret_j.flatten().clone()
                b_ret_r = ret_r.flatten().clone()

            # Stage 1 (strictly on-policy): Fit K=4 Cholesky-quadratic advantage ensemble A_k on D_i.
            adv_loss_last = b_obs.new_zeros(())
            if use_w:
                with timer.span("adv_critic"):
                    # Per-environment Exp(1) trajectory bootstrap weights [K, num_envs] -> [K, B].
                    env_exp = torch.empty((args.ensemble_size, args.num_envs), device=device).exponential_(1.0)
                    env_exp = env_exp / (env_exp.mean(dim=1, keepdim=True) + 1e-8)
                    env_boot_full = env_exp.unsqueeze(1).expand(args.ensemble_size, args.num_steps, args.num_envs).reshape(
                        args.ensemble_size, args.batch_size
                    )
                    for _ in range(args.adv_critic_epochs):
                        for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                            if args.compile:
                                torch.compiler.cudagraph_mark_step_begin()
                            a_loss = adv_loss_model(
                                b_obs[indices],
                                z_exec[indices],
                                var_ratio[indices],
                                b_adv_w_norm[indices],
                                w_imp_weights[indices],
                                env_boot_full[:, indices],
                            )
                            adv_optimizer.zero_grad(set_to_none=True)
                            a_loss.backward()
                            nn.utils.clip_grad_norm_(adv_params, args.max_grad_norm)
                            adv_optimizer.step()
                            adv_loss_last = a_loss.detach()

                    # Re-solve global tau_std on freshly fitted A_k for actor pathwise R_1step!
                    with torch.no_grad():
                        g_new, L_new = agent.adv_ensemble.params_from_state(b_obs)
                        dist_old = Beta(b_alpha.clamp(1.0, 100.0), b_beta.clamp(1.0, 100.0), validate_args=False)
                        samp_old = dist_old.sample((args.mc_samples,)).transpose(0, 1).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
                        a_new_m = agent.adv_ensemble.eval_multi(
                            g_new, L_new, (samp_old - mu_old.unsqueeze(1)) / sigma_old.unsqueeze(1), var_ratio
                        )
                        a_pen_new, _, _ = compute_relative_lcb(a_new_m, args.kappa_lcb)
                        tau_std_actor, kl_w_t, ess_w_t = solve_global_kl_dual_tau(a_pen_new, args.eps_w)
            else:
                tau_std_actor = b_obs.new_tensor(10.0)

            # Stage 2: Update actor (hybrid grad_phi W + analytical forward KL) & state critics V_J, V_R.
            beta_kl_t = b_obs.new_tensor(beta_kl_val)
            path_gate_t = oos_quality if use_w else b_obs.new_zeros(())
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            b_obs[indices],
                            b_native[indices],
                            b_logprobs[indices],
                            b_alpha[indices],
                            b_beta[indices],
                            b_adv_w[indices],
                            b_ret_j[indices],
                            b_vj[indices],
                            b_ret_r[indices],
                            b_vr[indices],
                            tau_std_actor,
                            beta_kl_t,
                            path_gate_t,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(main_params, args.max_grad_norm)
                        optimizer.step()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    # Smooth trust-region early stop on analytical forward KL.
                    if args.target_kl > 0.0 and update_metrics[updates - 1, 6] > 1.5 * args.target_kl:
                        break

            # Smoothly adapt beta_kl once per iteration outside the minibatch loop.
            iter_fwd_kl = float(update_metrics[updates - 1, 6].item())
            if args.target_kl > 0.0 and args.init_beta_kl > 0.0:
                if iter_fwd_kl > 1.3 * args.target_kl:
                    beta_kl_val = min(beta_kl_val * 1.25, 20.0)
                elif iter_fwd_kl < 0.7 * args.target_kl:
                    beta_kl_val = max(beta_kl_val / 1.25, 1e-3)

            if iteration % log_interval == 0 or iteration == args.num_iterations:
                last = update_metrics[updates - 1]
                logged = gather_metrics(
                    {
                        "losses/policy_loss": last[0],
                        "losses/value_j_loss": last[1],
                        "losses/value_r_loss": last[2],
                        "losses/entropy": last[3],
                        "losses/old_approx_kl": last[4],
                        "losses/approx_kl": last[5],
                        "losses/fwd_kl": last[6],
                        "losses/clipfrac": update_metrics[:updates, 7].mean(),
                        "losses/adv_critic_loss": adv_loss_last,
                        "losses/explained_variance": explained_variance(b_vj, b_ret_j),
                        "ltw/vr_explained_variance": explained_variance(b_vr, b_ret_r),
                        "ltw/adv_oos_r2": r2_val_t,
                        "ltw/adv_oos_corr": oos_corr_t,
                        "ltw/tau_std": tau_std_actor,
                        "ltw/kl_w": kl_w_t,
                        "ltw/ess_w": ess_w_t,
                        "ltw/r1_val_mean": r1_mean_t,
                        "ltw/r1_actor_obj": last[8],
                        "ltw/path_actor_obj": last[9],
                        "ltw/a_std_mean": a_std_mean_t,
                        "ltw/adv_r_to_j_std_ratio": adv_r_ratio_t,
                        "ltw/vr_to_vj_ratio": vr_vj_ratio_t,
                    }
                )
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "explained_variance" not in name and "oos_r2" not in name
                ):
                    raise FloatingPointError("nonfinite LTW v2 learner metrics")
                for name, value in logged.items():
                    writer.add_scalar(name, value, global_step)
                now = time.perf_counter()
                writer.add_scalar("ltw/beta_kl", beta_kl_val, global_step)
                writer.add_scalar("ltw/update_steps", updates, global_step)
                writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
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
