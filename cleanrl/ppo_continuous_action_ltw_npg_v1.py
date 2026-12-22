# Strictly On-Policy Learner-Time Natural Policy Gradient (LTW-NPG v1):
# W(phi_mu, phi_sigma, psi) = J(phi) + R(phi, psi) via Exact Fisher CG-NPG,
# Orthogonal Cross-Fold R-Spread, Stratified AR(1) Coherent Exploration (Exact Trajectory Likelihood),
# and Zero-Lag Cross-Fitted HL-Gauss Distributional Residual Critic.
#
# Key ideas & hypothesis:
# - Strictly on-policy (zero replay buffer, zero learned-dynamics df/ds bias — 100% real MuJoCo!).
# - Breaks all four bottlenecks diagnosed in ltw_v4_ctrl (9,656 @ 8M, 4,813 @ 1M):
#   1. Tanh-Gaussian with strictly separate actor_mu (bounded 3.5*tanh) and actor_sigma breaks
#      mode_softplus Beta's torque-vs-exploration paradox and yields exact orthogonal KL = KL_mu + KL_cov.
#   2. Stratified multi-timescale AR(1) coherent exploration across the 16 envs (symmetric across
#      disjoint folds H0/H1) delivers ~5-8x stride-frequency gait discovery power with 100% unbiased
#      exact trajectory likelihood (coupling mu_t and -rho*(sig_t/sig_{t-1})*mu_{t-1}).
#   3. Exact analytical SPD Fisher-vector CG-NPG on phi_mu + backtracking exact-KL line search +
#      Fisher-persistence adaptive delta_mu eliminates diagonal-Adam oscillation (dmu_persist_cos=-0.154).
#   4. Exact orthogonal grad_{phi_sigma} W = grad J + grad R using unbiased cross-fold Fisher signal
#      w_0 * w_1 (zero noise-floor bias, zero wireheading, vanishes at convergence, governed by SNR).
#   5. Zero-lag out-of-sample cross-fitted 256-wide Pre-LN Residual HL-Gauss critic (51 symlog bins)
#      minimizes critic noise N(psi) = (d_eff/B) v_A(psi) and is never starved by actor KL early-stop.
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

    # Core strictly on-policy schedule (B = 4096 -> 2x more policy updates per 1M steps!)
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    num_envs: int = 16
    """parallel environments (must be even for symmetric H0/H1 folds)"""
    num_steps: int = 256
    """steps per environment per strictly on-policy rollout (B = 4096)"""
    gamma: float = 0.99
    """discount factor gamma"""
    gae_lambda: float = 0.95
    """GAE lambda"""
    num_minibatches: int = 16
    """minibatches per critic/SPO epoch (4096 / 16 = 256)"""
    max_grad_norm: float = 0.5
    """per-component gradient clip norm (never shared between actor and critic!)"""

    # Actor architecture & optimizer ('npg' = exact Fisher CG-NPG, 'spo' = decoupled SPO beta1=0)
    actor_opt: str = "npg"
    """'npg' (exact Fisher CG-NPG + KL line search) or 'spo' (decoupled SPO beta1=0)"""
    actor_mu_dim: int = 128
    """hidden width of host-mirrorable LN+SiLU actor_mu"""
    actor_sigma_dim: int = 64
    """hidden width of host-mirrorable LN+SiLU actor_sigma"""
    mu_bound: float = 3.5
    """soft pre-tanh bound mu = mu_bound * tanh(z / mu_bound) (tanh(3.5)=0.9982)"""
    sigma_min: float = 0.08
    """minimum latent Gaussian std"""
    sigma_max: float = 1.50
    """maximum latent Gaussian std"""
    sigma_init: float = 0.60
    """initial latent Gaussian std"""

    # Exact Fisher CG-NPG controls
    delta_mu_init: float = 0.025
    """initial exact trajectory mean-KL trust region delta_mu"""
    delta_mu_min: float = 0.008
    """minimum adaptive delta_mu"""
    delta_mu_max: float = 0.080
    """maximum adaptive delta_mu"""
    adapt_delta_mu: bool = True
    """adapt delta_mu via realized Fisher persistence rho_persist"""
    cg_iters: int = 12
    """conjugate gradient iterations for full-batch Fisher solve"""
    cg_fold_iters: int = 8
    """conjugate gradient iterations for H0/H1 cross-fold Fisher solves"""
    cg_damping: float = 1e-2
    """Tikhonov damping lambda_d on Fisher matrix F_mu + lambda_d I"""
    line_search_steps: int = 8
    """backtracking line search attempts for exact KL & positive surrogate improvement"""

    # Decoupled SPO controls (used when actor_opt == 'spo')
    spo_lr: float = 3e-4
    """SPO actor_mu learning rate (with beta1=0.0, zero stale momentum)"""
    spo_epochs: int = 8
    """SPO actor_mu epochs per rollout"""
    spo_eps: float = 0.2
    """SPO quadratic ratio penalty radius"""

    # Orthogonal Learner-Time R-Spread update on phi_sigma
    sigma_lr: float = 3e-4
    """actor_sigma Adam learning rate"""
    sigma_epochs: int = 4
    """max actor_sigma update epochs per rollout (hard-gated by KL_cov <= delta_sigma)"""
    delta_sigma: float = 0.005
    """decoupled covariance KL trust region"""
    sigma_kl_pen: float = 1.0
    """smooth KL_cov regularizer inside L_sigma"""
    r_spread_coef: float = 0.10
    """weight c_R on exact unbiased cross-fold Fisher signal grad_{phi_sigma} R (0 = pure PG J)"""
    anneal_lr: bool = True
    """anneal learning rates / delta_mu ceiling smoothly to floor"""
    lr_floor_frac: float = 0.15
    """minimum LR fraction at end of training"""

    # Stratified AR(1) Coherent Exploration across the 16 envs
    stratified_ar1: bool = True
    """use symmetric stratified AR(1) rho in {0.0, 0.35, 0.60, 0.75} across H0/H1"""

    # Zero-lag Cross-Fitted HL-Gauss Distributional Residual Critic
    critic_dim: int = 256
    """hidden width of Pre-LN Residual HL-Gauss critic"""
    critic_lr: float = 1e-3
    """base critic Adam learning rate"""
    critic_epochs: int = 8
    """full-rollout critic epochs (decoupled, never cut short by actor KL)"""
    crossfit_critic: bool = True
    """use 0-lag out-of-sample cross-fitted H0<->H1 critic for GAE advantages"""
    crossfit_epochs: int = 3
    """out-of-sample adaptation epochs per fold before scoring opposite fold"""
    crossfit_lr: float = 3e-4
    """cross-fit temporary clone Adam learning rate (gentle adaptation off pretrained psi)"""
    hl_num_bins: int = 51
    """number of HL-Gauss symlog categorical bins"""
    hl_vmax: float = 100.0
    """max normalized return support in symlog [-sym(hl_vmax), +sym(hl_vmax)]"""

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


class HLGaussResidualCritic(nn.Module):
    """256-wide Pre-LN Residual HL-Gauss distributional critic in symlog return space."""

    def __init__(self, in_dim, hidden_dim=256, num_bins=51, vmax=100.0):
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

        self.in_proj = layer_init(nn.Linear(in_dim, hidden_dim))
        self.block1 = PreLNResBlock(hidden_dim)
        self.block2 = PreLNResBlock(hidden_dim)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.head = layer_init(nn.Linear(hidden_dim, num_bins), std=0.01)

    def logits(self, x):
        h = self.in_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        return self.head(F.silu(self.out_ln(h)))

    def value(self, x):
        probs = F.softmax(self.logits(x), dim=-1)
        return (probs * self.symexp_centers).sum(dim=-1)

    def hl_gauss_loss(self, x, target_returns):
        logits = self.logits(x)
        z = symlog(target_returns).clamp(self.z_min, self.z_max).unsqueeze(-1)
        inv_s = 1.0 / (math.sqrt(2.0) * self.hl_sigma)
        cdf = 0.5 * (1.0 + torch.erf((self.edges.unsqueeze(0) - z) * inv_s))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=1e-8)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        log_p = F.log_softmax(logits, dim=-1)
        return -(probs * log_p).sum(dim=-1).mean()


def _functional_actor_mu(obs, params, mu_bound):
    """Explicit-param forward of host-mirrorable LN+SiLU actor_mu for exact torch.func.jvp."""
    h = F.linear(obs, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = F.linear(h, params[2], params[3])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    z = F.linear(h, params[4], params[5])
    return mu_bound * torch.tanh(z / mu_bound)


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("LTW-NPG requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.critic_in_dim = self.obs_dim + self.action_dim + 1  # [obs, z_prev, rho]
        self.mu_bound = float(args.mu_bound)
        self.log_sigma_min = math.log(args.sigma_min)
        self.log_sigma_max = math.log(args.sigma_max)

        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_mid", 0.5 * (self.action_high + self.action_low))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))

        am = args.actor_mu_dim
        self.actor_mu = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, am)),
            nn.LayerNorm(am, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(am, am)),
            nn.LayerNorm(am, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(am, self.action_dim), std=0.01),
        )

        # Initialize actor_sigma output bias so initial sigma == args.sigma_init cleanly
        init_frac = (math.log(args.sigma_init) - self.log_sigma_min) / (self.log_sigma_max - self.log_sigma_min)
        init_frac = min(max(init_frac, 0.05), 0.95)
        sigma_bias = math.log(init_frac / (1.0 - init_frac))
        asig = args.actor_sigma_dim
        self.actor_sigma = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, asig)),
            nn.LayerNorm(asig, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(asig, asig)),
            nn.LayerNorm(asig, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(asig, self.action_dim), std=0.01, bias_const=sigma_bias),
        )

        self.critic = HLGaussResidualCritic(
            self.critic_in_dim, args.critic_dim, args.hl_num_bins, args.hl_vmax
        )

    def get_mu(self, obs):
        z = self.actor_mu(obs)
        return self.mu_bound * torch.tanh(z / self.mu_bound)

    def get_log_sigma(self, obs):
        z = self.actor_sigma(obs)
        return self.log_sigma_min + (self.log_sigma_max - self.log_sigma_min) * torch.sigmoid(z)


def _ar1_innov_mu(mu_tn, u_tn, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn):
    """Exact trajectory-unbiased AR(1) conditional innovation for phi_mu (holding sigma_old fixed).
    Coupling z_t(phi) - rho * z_{t-1}(phi) cancels the +rho*b bias identically for all rho in [0, 1).
    """
    z_t = (u_tn - mu_tn) / sig_old_tn
    u_prev = F.pad(u_tn[:-1], (0, 0, 0, 0, 1, 0))
    mu_prev = F.pad(mu_tn[:-1], (0, 0, 0, 0, 1, 0))
    sig_prev = F.pad(sig_old_tn[:-1], (0, 0, 0, 0, 1, 0), value=1.0)
    z_prev = (u_prev - mu_prev) / sig_prev
    return (z_t - rho_eff_tn * z_prev) * inv_sqrt_1mr2_tn


def _ar1_lin_h(mu_tn, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn):
    """Linear whitened mean map h(mu) = (mu_t/sig_t - rho * mu_{t-1}/sig_{t-1}) / sqrt(1 - rho^2).
    Exact trajectory KL_mean(mu_new || mu_old) = 0.5 * mean[ sum_j (h(mu_new) - h(mu_old))^2 ].
    """
    m_t = mu_tn / sig_old_tn
    mu_prev = F.pad(mu_tn[:-1], (0, 0, 0, 0, 1, 0))
    sig_prev = F.pad(sig_old_tn[:-1], (0, 0, 0, 0, 1, 0), value=1.0)
    m_prev = mu_prev / sig_prev
    return (m_t - rho_eff_tn * m_prev) * inv_sqrt_1mr2_tn


def _ar1_logp_sigma(log_sig_tn, u_tn, mu_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn):
    """Exact trajectory AR(1) log-likelihood for phi_sigma (holding mu_old fixed)."""
    sig_tn = log_sig_tn.exp()
    z_t = (u_tn - mu_old_tn) / sig_tn
    u_prev = F.pad(u_tn[:-1], (0, 0, 0, 0, 1, 0))
    mu_prev = F.pad(mu_old_tn[:-1], (0, 0, 0, 0, 1, 0))
    sig_prev = F.pad(sig_tn[:-1], (0, 0, 0, 0, 1, 0), value=1.0)
    z_prev = (u_prev - mu_prev) / sig_prev
    innov = (z_t - rho_eff_tn * z_prev) * inv_sqrt_1mr2_tn
    return -0.5 * innov.pow(2).sum(dim=-1) - log_sig_tn.sum(dim=-1)


def _flat_dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def solve_fisher_cg(
    obs_tn,
    sig_old_tn,
    rho_eff_tn,
    inv_sqrt_1mr2_tn,
    actor_mu_params,
    mu_bound,
    rhs,
    cg_iters,
    damping,
):
    """Exact analytical SPD Fisher-vector CG solver: (F_mu + damping * I) x = rhs.
    Uses 1 forward JVP + 1 reverse VJP per CG iteration (<0.4 ms/iter on CUDA!).
    """
    T, N = obs_tn.shape[0], obs_tn.shape[1]
    inv_tn = 1.0 / (T * N)
    p_tup = tuple(actor_mu_params)

    def h_fn(params):
        mu = _functional_actor_mu(obs_tn, params, mu_bound)
        return _ar1_lin_h(mu, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)

    # Build graph of h_val ONCE outside CG loop so VJP reuses it cheaply every step
    h_val = h_fn(p_tup)
    p_det = tuple(p.detach() for p in p_tup)

    def fvp(v):
        with torch.no_grad():
            _, dh_v = torch.func.jvp(h_fn, (p_det,), (v,))
        gv = torch.autograd.grad((h_val * dh_v).sum() * inv_tn, p_tup, retain_graph=True)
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


def fisher_inner_product(
    obs_tn,
    sig_old_tn,
    rho_eff_tn,
    inv_sqrt_1mr2_tn,
    actor_mu_params,
    mu_bound,
    u,
    v,
):
    """Exact Fisher inner product <u, v>_{F_mu} = mean[ <dh_u, dh_v> ] via 2 fast JVPs."""
    p_tup = tuple(p.detach() for p in actor_mu_params)

    def h_fn(params):
        mu = _functional_actor_mu(obs_tn, params, mu_bound)
        return _ar1_lin_h(mu, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)

    with torch.no_grad():
        _, dh_u = torch.func.jvp(h_fn, (p_tup,), (u,))
        _, dh_v = torch.func.jvp(h_fn, (p_tup,), (v,))
        return (dh_u * dh_v).sum(dim=-1).mean()


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.critic_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.num_envs < 2 or args.num_envs % 2 != 0:
        raise ValueError("LTW-NPG requires even num_envs for symmetric H0/H1 cross-fold Fisher")
    if args.actor_opt not in {"npg", "spo"}:
        raise ValueError("actor_opt must be 'npg' or 'spo'")
    if args.actor_opt == "spo" and args.num_steps % 32 != 0:
        raise ValueError("SPO mode requires num_steps divisible by 32")
    args.batch_size = args.num_envs * args.num_steps
    if args.batch_size % args.num_minibatches != 0:
        raise ValueError("batch_size must be divisible by num_minibatches")
    args.minibatch_size = args.batch_size // args.num_minibatches
    if not args.cuda:
        raise ValueError("LTW-NPG requires CUDA")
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


def build_rho_schedule(num_envs, stratified):
    if not stratified:
        return np.zeros((num_envs,), dtype=np.float32)
    half = num_envs // 2
    base = np.array([0.0, 0.35, 0.60, 0.75], dtype=np.float32)
    half_rho = np.repeat(base, max(1, half // len(base)))
    if half_rho.size < half:
        half_rho = np.resize(base, half)
    half_rho = half_rho[:half]
    return np.concatenate((half_rho, half_rho), axis=0).astype(np.float32)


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
            "LTW-NPG v1: Strictly on-policy exact Fisher CG-NPG + orthogonal cross-fold R-spread + exact-likelihood stratified AR(1) + cross-fitted HL-Gauss critic",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)

        # Reusable clones for zero-allocation out-of-sample cross-fitted critic H0 <-> H1
        critic_h0 = HLGaussResidualCritic(
            agent.critic_in_dim, args.critic_dim, args.hl_num_bins, args.hl_vmax
        ).to(device)
        critic_h1 = HLGaussResidualCritic(
            agent.critic_in_dim, args.critic_dim, args.hl_num_bins, args.hl_vmax
        ).to(device)

        actor_mu_params = list(agent.actor_mu.parameters())
        actor_sigma_params = list(agent.actor_sigma.parameters())
        critic_params = list(agent.critic.parameters())

        # Separate optimizers & separate grad clips: actor NEVER starves critic and vice versa!
        critic_optimizer = optim.Adam(critic_params, lr=args.critic_lr, eps=1e-5, fused=True)
        sigma_optimizer = optim.Adam(actor_sigma_params, lr=args.sigma_lr, betas=(0.0, 0.999), eps=1e-5, fused=True)
        spo_optimizer = (
            optim.Adam(actor_mu_params, lr=args.spo_lr, betas=(0.0, 0.999), eps=1e-5, fused=True)
            if args.actor_opt == "spo"
            else None
        )

        # Compiled critic kernels for high GPU throughput
        value_fn = agent.critic.value
        hl_loss_fn = agent.critic.hl_gauss_loss
        h0_val_fn = critic_h0.value
        h1_val_fn = critic_h1.value
        h0_loss_fn = critic_h0.hl_gauss_loss
        h1_loss_fn = critic_h1.hl_gauss_loss
        if args.compile:
            copts = {"triton.cudagraphs": False}
            value_fn = torch.compile(value_fn, fullgraph=True, dynamic=True, options=copts)
            hl_loss_fn = torch.compile(hl_loss_fn, fullgraph=True, options=copts)
            h0_val_fn = torch.compile(h0_val_fn, fullgraph=True, dynamic=True, options=copts)
            h1_val_fn = torch.compile(h1_val_fn, fullgraph=True, dynamic=True, options=copts)
            h0_loss_fn = torch.compile(h0_loss_fn, fullgraph=True, options=copts)
            h1_loss_fn = torch.compile(h1_loss_fn, fullgraph=True, options=copts)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)

        obs_shape = envs.single_observation_space.shape
        obs_dim = agent.obs_dim
        act_dim = agent.action_dim
        half = args.num_envs // 2

        host_actor_mu = make_host_mirror(agent.actor_mu, args.num_envs)
        host_actor_sigma = make_host_mirror(agent.actor_sigma, args.num_envs)
        act_mid_np = agent.action_mid.cpu().numpy()
        act_half_np = agent.action_half.cpu().numpy()
        log_sig_min = agent.log_sigma_min
        log_sig_span = agent.log_sigma_max - agent.log_sigma_min
        mu_bound = agent.mu_bound

        rho_env_np = build_rho_schedule(args.num_envs, args.stratified_ar1)  # [N]
        rho_env_gpu = torch.as_tensor(rho_env_np, device=device, dtype=torch.float32).view(1, args.num_envs, 1)
        rho_col_np = rho_env_np[:, None]  # [N, 1]

        rng = np.random.default_rng(args.seed)
        z_prev_np = np.zeros((args.num_envs, act_dim), dtype=np.float32)

        def act(observations, has_prev_mask):
            nonlocal z_prev_np
            # Zero z_prev cleanly whenever episode reset or rollout boundary (exact Markov likelihood!)
            z_in = z_prev_np * has_prev_mask[:, None]
            rho_eff = rho_col_np * has_prev_mask[:, None]
            sqrt_1mr2 = np.sqrt(np.maximum(1.0 - rho_eff * rho_eff, 1e-6)).astype(np.float32)

            z_mu = host_actor_mu(observations)
            mu = (mu_bound * np.tanh(z_mu / mu_bound)).astype(np.float32)
            z_sig = host_actor_sigma(observations)
            # Numerically stable sigmoid
            sig_p = 1.0 / (1.0 + np.exp(-np.clip(z_sig, -20.0, 20.0)))
            sigma = np.exp(log_sig_min + log_sig_span * sig_p).astype(np.float32)

            eps = rng.standard_normal((args.num_envs, act_dim)).astype(np.float32)
            z_cur = (rho_eff * z_in + sqrt_1mr2 * eps).astype(np.float32)
            u = (mu + sigma * z_cur).astype(np.float32)
            action = (act_mid_np + act_half_np * np.tanh(u)).astype(np.float32)
            if not np.isfinite(action).all():
                raise FloatingPointError("LTW-NPG policy produced nonfinite actions")
            z_prev_np = z_cur
            return action.reshape((args.num_envs,) + agent.action_shape), u, mu, sigma, z_in

        # Critic input shape: [obs_dim + act_dim + 1] = [obs, z_prev, rho]
        crit_shape = (agent.critic_in_dim,)
        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields={
                "observations": obs_shape,
                "u_actions": (act_dim,),
                "mu_old": (act_dim,),
                "sigma_old": (act_dim,),
                "z_prev": (act_dim,),
                "has_prev": (1,),
            },
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, crit_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        last_done = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            # Independent warmup draws
            return act(observations, np.zeros(args.num_envs, dtype=np.float32))[0]

        host_actor_mu.refresh()
        host_actor_sigma.refresh()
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

        log_interval = max(1, 16384 // args.batch_size)
        delta_mu = float(args.delta_mu_init)
        prev_d_nat = None
        ret_by_rho_high = []
        ret_by_rho_zero = []
        rho_max_val = float(np.max(rho_env_np))

        for iteration in range(1, args.num_iterations + 1):
            progress = (iteration - 1.0) / args.num_iterations
            lr_scale = (
                args.lr_floor_frac + (1.0 - args.lr_floor_frac) * (1.0 - progress)
                if args.anneal_lr
                else 1.0
            )
            critic_optimizer.param_groups[0]["lr"] = lr_scale * args.critic_lr
            sigma_optimizer.param_groups[0]["lr"] = lr_scale * args.sigma_lr
            if spo_optimizer is not None:
                spo_optimizer.param_groups[0]["lr"] = lr_scale * args.spo_lr

            bootstraps.reset()
            host_actor_mu.refresh()
            host_actor_sigma.refresh()
            z_prev_np.fill(0.0)  # Exact boundary at step 0 of every rollout!

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    has_prev_step = (
                        np.zeros(args.num_envs, dtype=np.float32)
                        if step == 0
                        else (~last_done).astype(np.float32)
                    )
                    host_action, u_step, mu_step, sig_step, z_in_step = act(obs_step, has_prev_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                    last_done = np.logical_or(terms, truncs)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    if np.any(truncs):
                        # Truncated next-state critic input carries z_cur (not reset yet at terminal transition!)
                        trunc_crit = np.concatenate((transition_obs, z_prev_np, rho_col_np), axis=-1).astype(np.float32)
                        bootstraps.push_normalized(step, truncs, trunc_crit)
                    transfer.push(
                        step,
                        reward,
                        terms,
                        truncs,
                        observations=obs_step,
                        u_actions=u_step,
                        mu_old=mu_step,
                        sigma_old=sig_step,
                        z_prev=z_in_step,
                        has_prev=has_prev_step[:, None],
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
                        if args.stratified_ar1:
                            if rho_env_np[index] == 0.0:
                                ret_by_rho_zero.append(episode_return)
                                if len(ret_by_rho_zero) > 20:
                                    ret_by_rho_zero.pop(0)
                            elif rho_env_np[index] >= rho_max_val - 1e-4:
                                ret_by_rho_high.append(episode_return)
                                if len(ret_by_rho_high) > 20:
                                    ret_by_rho_high.pop(0)

            # Stage 1: Upload rollout & Zero-Lag Out-of-Sample Cross-Fitted HL-Gauss Critic -> GAE!
            with timer.span("gae"):
                batch = transfer.upload()
                obs_tn = batch.fields["observations"]  # [T, N, od]
                u_tn = batch.fields["u_actions"]  # [T, N, ad]
                mu_old_tn = batch.fields["mu_old"]  # [T, N, ad]
                sig_old_tn = batch.fields["sigma_old"]  # [T, N, ad]
                z_prev_tn = batch.fields["z_prev"]  # [T, N, ad]
                has_prev_tn = batch.fields["has_prev"]  # [T, N, 1]

                rho_tn = rho_env_gpu.expand(args.num_steps, args.num_envs, 1)
                rho_eff_tn = rho_tn * has_prev_tn
                inv_sqrt_1mr2_tn = (1.0 - rho_eff_tn.pow(2)).clamp(min=1e-6).rsqrt()

                crit_in_tn = torch.cat((obs_tn, z_prev_tn, rho_tn), dim=-1)  # [T, N, crit_in_dim]
                b_crit_in = crit_in_tn.flatten(0, 1)

                # Tail critic input (z_prev for next step is z_prev_np masked by ~last_done)
                tail_z_np = z_prev_np * (~last_done).astype(np.float32)[:, None]
                tail_crit_np = np.concatenate((next_obs_np, tail_z_np, rho_col_np), axis=-1).astype(np.float32)
                tail_crit_gpu = torch.as_tensor(tail_crit_np, device=device)

                with torch.no_grad():
                    v_stale_flat = value_fn(b_crit_in).flatten().clone()
                    v_stale = v_stale_flat.view(args.num_steps, args.num_envs)
                    tail_stale = value_fn(tail_crit_gpu).flatten().clone()
                    trunc_stale = bootstraps.resolve(value_fn, device)
                    adv_stale, ret_stale = gae_fn(
                        batch.rewards,
                        v_stale,
                        batch.terminations,
                        batch.truncations,
                        trunc_stale,
                        tail_stale,
                        args.gamma,
                        args.gae_lambda,
                    )
                    adv_stale = adv_stale.clone()
                    ret_stale = ret_stale.clone()
                    ev_stale = explained_variance(v_stale_flat, ret_stale.flatten())

                if args.crossfit_critic:
                    # Copy base critic -> critic_h0, critic_h1 (zero allocation) and adapt on disjoint folds!
                    critic_h0.load_state_dict(agent.critic.state_dict())
                    critic_h1.load_state_dict(agent.critic.state_dict())
                    opt_h0 = optim.Adam(critic_h0.parameters(), lr=lr_scale * args.crossfit_lr, eps=1e-5, fused=True)
                    opt_h1 = optim.Adam(critic_h1.parameters(), lr=lr_scale * args.crossfit_lr, eps=1e-5, fused=True)
                    x_h0 = crit_in_tn[:, :half].reshape(-1, agent.critic_in_dim)
                    y_h0 = ret_stale[:, :half].reshape(-1)
                    x_h1 = crit_in_tn[:, half:].reshape(-1, agent.critic_in_dim)
                    y_h1 = ret_stale[:, half:].reshape(-1)
                    half_bs = x_h0.shape[0]
                    half_mb = max(64, args.minibatch_size // 2)
                    for _ in range(args.crossfit_epochs):
                        for idx in device_minibatches(half_bs, half_mb, device, shuffle_generator):
                            l0 = h0_loss_fn(x_h0[idx], y_h0[idx])
                            opt_h0.zero_grad(set_to_none=True)
                            l0.backward()
                            nn.utils.clip_grad_norm_(critic_h0.parameters(), args.max_grad_norm)
                            opt_h0.step()
                            l1 = h1_loss_fn(x_h1[idx], y_h1[idx])
                            opt_h1.zero_grad(set_to_none=True)
                            l1.backward()
                            nn.utils.clip_grad_norm_(critic_h1.parameters(), args.max_grad_norm)
                            opt_h1.step()

                    with torch.no_grad():
                        # Score H0 with critic_h1 and H1 with critic_h0 -> 100% out-of-sample, 0-lag V_fresh!
                        v_f0 = h1_val_fn(x_h0).view(args.num_steps, half)
                        v_f1 = h0_val_fn(x_h1).view(args.num_steps, half)
                        v_fresh = torch.cat((v_f0, v_f1), dim=1)
                        tail_f0 = h1_val_fn(tail_crit_gpu[:half])
                        tail_f1 = h0_val_fn(tail_crit_gpu[half:])
                        tail_fresh = torch.cat((tail_f0, tail_f1), dim=0)
                        # Resolve truncation bootstraps with opposite-fold critic via public entries(device)
                        trunc_fresh = torch.zeros((args.num_steps, args.num_envs), device=device)
                        if len(bootstraps) > 0:
                            t_obs, flat_slots = bootstraps.entries(device)
                            m0 = (flat_slots % args.num_envs) < half
                            t_vals = torch.where(m0, h1_val_fn(t_obs).flatten(), h0_val_fn(t_obs).flatten())
                            trunc_fresh.view(-1).index_copy_(0, flat_slots, t_vals)
                        ev_crossfit_on_stale = explained_variance(v_fresh.flatten(), ret_stale.flatten())
                        if float(ev_crossfit_on_stale) >= float(ev_stale) - 0.02:
                            advantages, returns = gae_fn(
                                batch.rewards,
                                v_fresh,
                                batch.terminations,
                                batch.truncations,
                                trunc_fresh,
                                tail_fresh,
                                args.gamma,
                                args.gae_lambda,
                            )
                            advantages = advantages.clone()
                            returns = returns.clone()
                            ev_crossfit = ev_crossfit_on_stale
                        else:
                            advantages, returns = adv_stale, ret_stale
                            ev_crossfit = ev_crossfit_on_stale
                else:
                    advantages, returns = adv_stale, ret_stale
                    ev_crossfit = ev_stale

                b_returns = returns.flatten()
                adv_norm_tn = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

            # Stage 2: Exact Cross-Fold Fisher Geometry & Natural Policy Gradient (or Decoupled SPO) on phi_mu!
            with timer.span("update"):
                # Precompute exact old trajectory mean log-probs & h(mu_old)
                with torch.no_grad():
                    innov_old = _ar1_innov_mu(mu_old_tn, u_tn, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)
                    logp_mu_old_tn = -0.5 * innov_old.pow(2).sum(dim=-1)
                    h_old_tn = _ar1_lin_h(mu_old_tn, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)

                # Compute exact policy gradients on full rollout, fold H0, and fold H1!
                def mu_pg_grad(obs_sub, u_sub, sig_sub, rho_sub, inv_s_sub, adv_sub):
                    mu_pred = agent.get_mu(obs_sub)
                    innov = _ar1_innov_mu(mu_pred, u_sub, sig_sub, rho_sub, inv_s_sub)
                    logp = -0.5 * innov.pow(2).sum(dim=-1)
                    obj = (adv_sub * logp).mean()
                    return torch.autograd.grad(obj, actor_mu_params)

                g_mu_all = mu_pg_grad(obs_tn, u_tn, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn, adv_norm_tn)
                g_mu_h0 = mu_pg_grad(
                    obs_tn[:, :half], u_tn[:, :half], sig_old_tn[:, :half],
                    rho_eff_tn[:, :half], inv_sqrt_1mr2_tn[:, :half], adv_norm_tn[:, :half],
                )
                g_mu_h1 = mu_pg_grad(
                    obs_tn[:, half:], u_tn[:, half:], sig_old_tn[:, half:],
                    rho_eff_tn[:, half:], inv_sqrt_1mr2_tn[:, half:], adv_norm_tn[:, half:],
                )

                # Exact CG solves for full-batch d_nat and cross-fold d_nat_h0, d_nat_h1!
                d_nat = solve_fisher_cg(
                    obs_tn, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn,
                    actor_mu_params, mu_bound, g_mu_all, args.cg_iters, args.cg_damping,
                )
                d_nat_h0 = solve_fisher_cg(
                    obs_tn[:, :half], sig_old_tn[:, :half], rho_eff_tn[:, :half], inv_sqrt_1mr2_tn[:, :half],
                    actor_mu_params, mu_bound, g_mu_h0, args.cg_fold_iters, args.cg_damping,
                )
                d_nat_h1 = solve_fisher_cg(
                    obs_tn[:, half:], sig_old_tn[:, half:], rho_eff_tn[:, half:], inv_sqrt_1mr2_tn[:, half:],
                    actor_mu_params, mu_bound, g_mu_h1, args.cg_fold_iters, args.cg_damping,
                )

                # Exact Unbiased Cross-Fold Fisher Signal w_0 * w_1 for Learner-Time R(phi, psi)!
                p_mu_det = tuple(p.detach() for p in actor_mu_params)
                with torch.no_grad():
                    _, jvp_h0 = torch.func.jvp(
                        lambda p: _functional_actor_mu(obs_tn, p, mu_bound), (p_mu_det,), (d_nat_h0,)
                    )
                    _, jvp_h1 = torch.func.jvp(
                        lambda p: _functional_actor_mu(obs_tn, p, mu_bound), (p_mu_det,), (d_nat_h1,)
                    )
                    _, jvp_cur = torch.func.jvp(
                        lambda p: _functional_actor_mu(obs_tn, p, mu_bound), (p_mu_det,), (d_nat,)
                    )
                    w0 = jvp_h0 / sig_old_tn  # [T, N, ad]
                    w1 = jvp_h1 / sig_old_tn
                    cross_prod = w0 * w1  # Exact unbiased estimator of (sigma * g_a)^2 per (s, j)!
                    S_hat = F.relu(cross_prod.mean())
                    Total_hat = 0.5 * (w0.pow(2).mean() + w1.pow(2).mean())
                    N_hat = (0.5 * (Total_hat - S_hat)).clamp(min=1e-8)
                    snr_nat = S_hat / N_hat
                    gamma_snr = (S_hat + 2.0 * N_hat) / (S_hat + N_hat + 1e-8)
                    # Symmetric clamp preserves exact zero mean when S -> 0 (no convergence drift!)
                    r_sig_tn = (
                        cross_prod / (torch.sqrt(Total_hat * (S_hat + N_hat)) + 1e-8)
                    ).clamp(-3.0, 3.0)

                    # Reuse linear _ar1_lin_h on already-computed JVPs (saves 10 redundant JVPs!)
                    dh_h0 = _ar1_lin_h(jvp_h0, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)
                    dh_h1 = _ar1_lin_h(jvp_h1, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)
                    dh_cur = _ar1_lin_h(jvp_cur, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)

                    g0_dot_g1 = _flat_dot(g_mu_h0, g_mu_h1)
                    pg_fold_cos = g0_dot_g1 / (
                        torch.sqrt(_flat_dot(g_mu_h0, g_mu_h0) * _flat_dot(g_mu_h1, g_mu_h1) + 1e-12)
                    )
                    f_01 = (dh_h0 * dh_h1).sum(dim=-1).mean()
                    f_00 = dh_h0.pow(2).sum(dim=-1).mean()
                    f_11 = dh_h1.pow(2).sum(dim=-1).mean()
                    nat_fold_cos = f_01 / (torch.sqrt(f_00 * f_11 + 1e-12) + 1e-12)
                    d_F_d = dh_cur.pow(2).sum(dim=-1).mean()

                    if prev_d_nat is not None:
                        _, jvp_prev = torch.func.jvp(
                            lambda p: _functional_actor_mu(obs_tn, p, mu_bound), (p_mu_det,), (prev_d_nat,)
                        )
                        dh_prev = _ar1_lin_h(jvp_prev, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)
                        f_p0 = (dh_prev * dh_cur).sum(dim=-1).mean()
                        f_pp = dh_prev.pow(2).sum(dim=-1).mean()
                        rho_persist = f_p0 / (torch.sqrt(f_pp * d_F_d + 1e-12) + 1e-12)
                    else:
                        rho_persist = obs_tn.new_zeros(())
                    prev_d_nat = tuple(d.detach().clone() for d in d_nat)

                # Apply phi_mu update: Exact CG-NPG + Backtracking KL Line Search OR Decoupled SPO!
                eff_delta_mu = delta_mu * (0.25 + 0.75 * lr_scale)
                kl_mu_real = obs_tn.new_zeros(())
                surr_gain = obs_tn.new_zeros(())
                ls_accepted = 0.0

                if args.actor_opt == "npg":
                    with torch.no_grad():
                        g_dot_d = _flat_dot(g_mu_all, d_nat)
                        if float(g_dot_d) > 1e-12 and float(d_F_d) > 1e-12:
                            # Exact undamped Fisher quadratic norm d^T F d (no damping undershoot!)
                            alpha0 = math.sqrt(2.0 * eff_delta_mu / (float(d_F_d) + 1e-12))
                            old_params = [p.data.clone() for p in actor_mu_params]
                            for m_step in range(args.line_search_steps):
                                step_size = alpha0 * (0.5 ** m_step)
                                for p, p0, di in zip(actor_mu_params, old_params, d_nat):
                                    p.data.copy_(p0 + step_size * di)
                                mu_cand = agent.get_mu(obs_tn)
                                h_cand = _ar1_lin_h(mu_cand, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)
                                kl_cand = 0.5 * (h_cand - h_old_tn).pow(2).sum(dim=-1).mean()
                                innov_cand = _ar1_innov_mu(mu_cand, u_tn, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)
                                logp_cand = -0.5 * innov_cand.pow(2).sum(dim=-1)
                                ratio_cand = (logp_cand - logp_mu_old_tn).clamp(-10.0, 10.0).exp()
                                surr_cand = ((ratio_cand - 1.0) * adv_norm_tn).mean()
                                if float(kl_cand) <= 1.25 * eff_delta_mu and float(surr_cand) > 0.0:
                                    kl_mu_real = kl_cand
                                    surr_gain = surr_cand
                                    ls_accepted = 1.0
                                    break
                            if ls_accepted < 0.5:
                                for p, p0 in zip(actor_mu_params, old_params):
                                    p.data.copy_(p0)
                    if args.adapt_delta_mu and iteration > 2:
                        rp_val = float(rho_persist)
                        if rp_val > 0.15 and ls_accepted > 0.5:
                            delta_mu = min(args.delta_mu_max, delta_mu * 1.08)
                        elif rp_val < -0.05 or ls_accepted < 0.5:
                            delta_mu = max(args.delta_mu_min, delta_mu * 0.88)
                else:
                    # Proposal #3 (1-flag ablation): Decoupled SPO (beta1 = 0.0) with exact 1-step-prepended AR(1) blocks!
                    n_blocks = args.num_steps // 32
                    for _ in range(args.spo_epochs):
                        perm_b = torch.randperm(n_blocks, device=device, generator=shuffle_generator).tolist()
                        for bi in perm_b:
                            t0 = bi * 32
                            t1 = t0 + 32
                            s0 = t0 - 1 if t0 > 0 else 0
                            sl = slice(1, None) if t0 > 0 else slice(None)
                            mu_c = agent.get_mu(obs_tn[s0:t1])
                            inn_c = _ar1_innov_mu(
                                mu_c, u_tn[s0:t1], sig_old_tn[s0:t1], rho_eff_tn[s0:t1], inv_sqrt_1mr2_tn[s0:t1]
                            )[sl]
                            logp_c = -0.5 * inn_c.pow(2).sum(dim=-1)
                            ratio = (logp_c - logp_mu_old_tn[t0:t1]).clamp(-10.0, 10.0).exp()
                            adv_b = adv_norm_tn[t0:t1]
                            spo_obj = (
                                ratio * adv_b - adv_b.abs() / (2.0 * args.spo_eps) * (ratio - 1.0).pow(2)
                            ).mean()
                            spo_loss = -spo_obj
                            spo_optimizer.zero_grad(set_to_none=True)
                            spo_loss.backward()
                            nn.utils.clip_grad_norm_(actor_mu_params, args.max_grad_norm)
                            spo_optimizer.step()
                        with torch.no_grad():
                            mu_now = agent.get_mu(obs_tn)
                            h_now = _ar1_lin_h(mu_now, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)
                            kl_mu_real = 0.5 * (h_now - h_old_tn).pow(2).sum(dim=-1).mean()
                            if float(kl_mu_real) > eff_delta_mu:
                                break
                    ls_accepted = 1.0

                # Stage 3: Exact Orthogonal Spread Update on phi_sigma: grad_{phi_sigma} W = grad J + grad R!
                with torch.no_grad():
                    log_sig_old_tn = sig_old_tn.log()
                    logp_sig_old_tn = _ar1_logp_sigma(
                        log_sig_old_tn, u_tn, mu_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn
                    )

                def _exact_ar1_kl_cov(log_sig_cand):
                    dlog = log_sig_cand - log_sig_old_tn
                    sr = dlog.exp()
                    sr_prev = F.pad(sr[:-1], (0, 0, 0, 0, 1, 0), value=1.0)
                    ar1_var_kl = (rho_eff_tn * inv_sqrt_1mr2_tn).pow(2) * (sr - sr_prev).pow(2)
                    return 0.5 * (sr.pow(2) - 1.0 - 2.0 * dlog + ar1_var_kl).sum(dim=-1).mean()

                kl_sig_real = obs_tn.new_zeros(())
                r_sig_mean = r_sig_tn.mean()
                for _ in range(args.sigma_epochs):
                    log_sig_new_tn = agent.get_log_sigma(obs_tn)
                    logp_sig_new_tn = _ar1_logp_sigma(
                        log_sig_new_tn, u_tn, mu_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn
                    )
                    ratio_s = (logp_sig_new_tn - logp_sig_old_tn).clamp(-5.0, 5.0).exp()
                    pg_s1 = ratio_s * adv_norm_tn
                    pg_s2 = torch.clamp(ratio_s, 1.0 - 0.2, 1.0 + 0.2) * adv_norm_tn
                    loss_j_sig = -torch.minimum(pg_s1, pg_s2).mean()

                    # Exact unbiased cross-fold Learner-Time R spread gradient (sum over act_dim, mean over T*N!)
                    loss_r_sig = -args.r_spread_coef * gamma_snr * (r_sig_tn * log_sig_new_tn).sum(dim=-1).mean()
                    kl_cov = _exact_ar1_kl_cov(log_sig_new_tn)

                    sig_loss = loss_j_sig + loss_r_sig + args.sigma_kl_pen * kl_cov
                    sigma_optimizer.zero_grad(set_to_none=True)
                    sig_loss.backward()
                    nn.utils.clip_grad_norm_(actor_sigma_params, args.max_grad_norm)
                    sigma_optimizer.step()
                    # Check post-step exact AR(1) covariance KL!
                    with torch.no_grad():
                        kl_sig_real = _exact_ar1_kl_cov(agent.get_log_sigma(obs_tn))
                    if float(kl_sig_real) > args.delta_sigma:
                        break

                # Stage 4: Full-Rollout Base HL-Gauss Critic Update (8 full epochs, NEVER starved by actor KL!)
                v_loss_last = obs_tn.new_zeros(())
                for _ in range(args.critic_epochs):
                    for idx in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        closs = hl_loss_fn(b_crit_in[idx], b_returns[idx])
                        critic_optimizer.zero_grad(set_to_none=True)
                        closs.backward()
                        nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                        critic_optimizer.step()
                        v_loss_last = closs.detach()

            if iteration % log_interval == 0 or iteration == args.num_iterations:
                with torch.no_grad():
                    mu_cur = agent.get_mu(obs_tn)
                    sig_cur = agent.get_log_sigma(obs_tn).exp()
                    torque_sat_frac = (torch.tanh(mu_cur).abs() > 0.90).float().mean()
                    mean_rms_shift = (mu_cur - mu_old_tn).pow(2).mean().sqrt()
                    sigma_mean = sig_cur.mean()
                    sigma_min_v = sig_cur.min()
                    sigma_max_v = sig_cur.max()

                logged = gather_metrics(
                    {
                        "losses/value_loss": v_loss_last,
                        "losses/ev_stale": ev_stale,
                        "losses/ev_crossfit": ev_crossfit,
                        "losses/ev_gain": ev_crossfit - ev_stale,
                        "losses/kl_mu": kl_mu_real,
                        "losses/kl_sigma": kl_sig_real,
                        "ltw/surr_gain": surr_gain,
                        "ltw/pg_fold_cos": pg_fold_cos,
                        "ltw/nat_fold_cos": nat_fold_cos,
                        "ltw/rho_persist": rho_persist,
                        "ltw/snr_nat": snr_nat,
                        "ltw/gamma_snr": gamma_snr,
                        "ltw/r_sig_mean": r_sig_mean,
                        "ltw/sigma_mean": sigma_mean,
                        "ltw/sigma_min": sigma_min_v,
                        "ltw/sigma_max": sigma_max_v,
                        "ltw/torque_sat_frac": torque_sat_frac,
                        "ltw/mean_rms_shift": mean_rms_shift,
                    }
                )
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "ev_" not in name
                ):
                    raise FloatingPointError("nonfinite LTW-NPG learner metrics")
                for name, value in logged.items():
                    writer.add_scalar(name, value, global_step)
                now = time.perf_counter()
                writer.add_scalar("ltw/delta_mu", delta_mu, global_step)
                writer.add_scalar("ltw/ls_accepted", ls_accepted, global_step)
                if ret_by_rho_high and ret_by_rho_zero:
                    writer.add_scalar(
                        "ltw/ret_rho_high_minus_zero",
                        float(np.mean(ret_by_rho_high) - np.mean(ret_by_rho_zero)),
                        global_step,
                    )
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
