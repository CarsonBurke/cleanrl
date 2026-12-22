# Strictly On-Policy Learner-Time Natural Policy Gradient v3 (LTW-NPG v3):
# Eliminates tanh(u)'s sech^4(u) = 1e-4 sprint-torque SNR collapse via Direct Bounded-Mean Clipped
# Gaussian (mu = 1.05*tanh(z/1.05), a = clip(u, -1, 1)), preserving BOTH 100% full sprint torque AND
# full unit Jacobian da/du = 1.0 on unclipped actions with zero Beta torque-vs-exploration paradox.
#
# Key components (all strictly on-policy, zero replay buffer, zero learned-df/ds bias):
# 1. Separate host-mirrorable actor_mu & actor_sigma with exact orthogonal KL = KL_mu + KL_cov.
# 2. Exact analytical SPD Fisher CG-NPG (or multi-epoch decoupled PPO with exact AR(1) likelihood)
#    on phi_mu, plus regularized Levenberg-Marquardt Fisher damping (cg_damping = 0.10).
# 3. Exact unbiased cross-fold Fisher signal w_0 * w_1 driving orthogonal grad_{phi_sigma} W = J + R
#    (sustained exploration to break out of suboptimal gait basins without wireheading).
# 4. Finer 101-bin Pre-LN Residual HL-Gauss distributional critic (vmax=50, 12 epochs).
# 5. Optional Stratified AR(1) exact trajectory likelihood & optional Zero-Bias 1-Step DR-GAE.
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
    num_envs: int = 16
    """parallel environments (must be even for symmetric H0/H1 folds)"""
    num_steps: int = 256
    """steps per environment per strictly on-policy rollout"""
    gamma: float = 0.99
    """discount factor gamma"""
    gae_lambda: float = 0.95
    """GAE lambda"""
    num_minibatches: int = 16
    """minibatches per critic/model epoch (auto-scaled if num_steps=512)"""
    max_grad_norm: float = 0.5
    """per-component gradient clip norm (strictly separated)"""

    # Direct Bounded-Mean Clipped Gaussian actor_mu & actor_sigma (ZERO sech^4 SNR death!)
    actor_opt: str = "npg"
    """'npg' (exact Fisher CG-NPG + KL line search) or 'ppo' (decoupled multi-epoch PPO on phi_mu)"""
    actor_mu_dim: int = 128
    """hidden width of host-mirrorable LN+SiLU actor_mu"""
    actor_sigma_dim: int = 64
    """hidden width of host-mirrorable LN+SiLU actor_sigma"""
    mu_bound: float = 1.05
    """soft bound mu = mu_bound * tanh(z / mu_bound); 1.05 reaches 100% torque while keeping 40%+ unclipped"""
    sigma_min: float = 0.05
    """minimum Gaussian std in [-1, 1] action units"""
    sigma_max: float = 0.70
    """maximum Gaussian std in [-1, 1] action units"""
    sigma_init: float = 0.40
    """initial Gaussian std in [-1, 1] action units"""

    # Unstrangled Exact Fisher CG-NPG controls
    delta_mu_start: float = 0.035
    """initial exact trajectory mean-KL trust region delta_mu"""
    delta_mu_end: float = 0.015
    """final cosine-scheduled mean-KL trust region delta_mu"""
    cg_iters: int = 12
    """conjugate gradient iterations for full-batch Fisher solve"""
    cg_fold_iters: int = 8
    """conjugate gradient iterations for H0/H1 cross-fold Fisher solves"""
    cg_damping: float = 0.10
    """regularized Levenberg-Marquardt Fisher damping"""
    line_search_steps: int = 8
    """backtracking line search attempts"""

    # Decoupled multi-epoch PPO controls on phi_mu (used when actor_opt == 'ppo')
    ppo_lr: float = 3e-4
    """actor_mu PPO Adam learning rate"""
    ppo_epochs: int = 10
    """actor_mu PPO epochs (early-stopped by exact KL_mu > delta_mu)"""
    ppo_clip_coef: float = 0.2
    """PPO clip epsilon"""

    # Orthogonal Learner-Time R-Spread on phi_sigma: grad_{phi_sigma} W = grad J + grad R
    sigma_lr: float = 3e-4
    """actor_sigma Adam learning rate (beta1=0.0, zero stale momentum)"""
    sigma_epochs: int = 4
    """max actor_sigma epochs per rollout (gated by post-step exact KL_cov <= delta_sigma)"""
    delta_sigma: float = 0.006
    """decoupled covariance KL trust region"""
    sigma_kl_pen: float = 1.0
    """smooth KL_cov regularizer inside L_sigma"""
    r_spread_coef: float = 0.25
    """weight c_R on exact unbiased cross-fold Fisher signal grad_{phi_sigma} R"""
    r_horizon_decay: bool = False
    """optionally decay c_R smoothly near end of training (only last 20% if enabled)"""
    anneal_lr: bool = True
    """anneal learning rates to lr_floor_frac"""
    lr_floor_frac: float = 0.15
    """minimum LR fraction at end of training"""

    # Stratified AR(1) Coherent Exploration (ar1_max_rho = 0.0 disables cleanly)
    ar1_max_rho: float = 0.0
    """max stratified AR(1) rho across H0/H1 ({0, 0.33, 0.67, 1.0} * ar1_max_rho)"""

    # Optional Zero-Bias 1-Step Doubly-Robust DR-GAE (ZERO df_hat/ds!)
    dr_gae: bool = False
    """enable strictly on-policy cross-fitted 1-step Q_1(s,a) DR-GAE control variate"""
    dr_model_dim: int = 256
    """hidden width of 1-step (ds, r) model for DR-GAE"""
    dr_model_epochs: int = 6
    """epochs per rollout for cross-fitted 1-step (ds, r) models"""
    dr_model_lr: float = 1e-3
    """learning rate for cross-fitted 1-step (ds, r) models"""
    dr_mc_samples: int = 8
    """antithetic Monte Carlo samples (must be even) for E_{a~pi}[Q_1(s, a)]"""

    # Finer 101-bin 256-Wide Pre-LN Residual HL-Gauss Distributional Critic
    critic_dim: int = 256
    """hidden width of Pre-LN Residual HL-Gauss critic"""
    critic_lr: float = 1e-3
    """critic Adam learning rate"""
    critic_epochs: int = 12
    """full-rollout critic epochs (decoupled, never cut short by actor KL)"""
    hl_num_bins: int = 101
    """number of HL-Gauss symlog categorical bins (2x finer resolution than v2)"""
    hl_vmax: float = 50.0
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

    def __init__(self, in_dim, hidden_dim=256, num_bins=101, vmax=50.0):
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


class OneStepDynamicsModel(nn.Module):
    """Lightweight strictly on-policy 1-step (ds, r) model for zero-bias DR-GAE (NEVER df/ds!)."""

    def __init__(self, obs_dim, act_dim, hidden_dim=256):
        super().__init__()
        self.obs_dim = obs_dim
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim + act_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, obs_dim + 1), std=0.05),
        )

    def forward(self, obs, act):
        out = self.net(torch.cat((obs, act), dim=-1))
        return out[..., : self.obs_dim], out[..., self.obs_dim]


def _functional_actor_mu(obs, params, mu_bound):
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
            raise TypeError("LTW-NPG v3 requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.use_ar1 = args.ar1_max_rho > 0.0
        self.critic_in_dim = self.obs_dim + (self.action_dim + 1 if self.use_ar1 else 0)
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
    z_t = (u_tn - mu_tn) / sig_old_tn
    u_prev = F.pad(u_tn[:-1], (0, 0, 0, 0, 1, 0))
    mu_prev = F.pad(mu_tn[:-1], (0, 0, 0, 0, 1, 0))
    sig_prev = F.pad(sig_old_tn[:-1], (0, 0, 0, 0, 1, 0), value=1.0)
    z_prev = (u_prev - mu_prev) / sig_prev
    return (z_t - rho_eff_tn * z_prev) * inv_sqrt_1mr2_tn


def _ar1_lin_h(mu_tn, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn):
    m_t = mu_tn / sig_old_tn
    mu_prev = F.pad(mu_tn[:-1], (0, 0, 0, 0, 1, 0))
    sig_prev = F.pad(sig_old_tn[:-1], (0, 0, 0, 0, 1, 0), value=1.0)
    m_prev = mu_prev / sig_prev
    return (m_t - rho_eff_tn * m_prev) * inv_sqrt_1mr2_tn


def _ar1_logp_sigma(log_sig_tn, u_tn, mu_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn):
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
    T, N = obs_tn.shape[0], obs_tn.shape[1]
    inv_tn = 1.0 / (T * N)
    p_tup = tuple(actor_mu_params)
    p_det = tuple(p.detach() for p in p_tup)

    def h_fn(params):
        mu = _functional_actor_mu(obs_tn, params, mu_bound)
        return _ar1_lin_h(mu, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)

    h_val = h_fn(p_tup)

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


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.critic_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.num_envs < 2 or args.num_envs % 2 != 0:
        raise ValueError("LTW-NPG v3 requires even num_envs")
    if args.actor_opt not in {"npg", "ppo"}:
        raise ValueError("actor_opt must be 'npg' or 'ppo'")
    if args.actor_opt == "ppo" and args.num_steps % 16 != 0:
        raise ValueError("PPO mode requires num_steps divisible by 16")
    if args.dr_gae and args.ar1_max_rho > 0.0:
        raise ValueError("Zero-bias 1-step DR-GAE requires ar1_max_rho == 0.0")
    if args.dr_gae and (args.dr_mc_samples < 2 or args.dr_mc_samples % 2 != 0):
        raise ValueError("dr_mc_samples must be an even integer >= 2")
    if not (0.0 <= args.ar1_max_rho < 0.95):
        raise ValueError("ar1_max_rho must be in [0.0, 0.95)")
    args.batch_size = args.num_envs * args.num_steps
    # Auto-scale num_minibatches to keep minibatch_size = 256 cleanly when num_steps=512
    if args.batch_size % 256 == 0 and args.num_minibatches == 16 and args.batch_size == 8192:
        args.num_minibatches = 32
    if args.batch_size % args.num_minibatches != 0:
        raise ValueError("batch_size must be divisible by num_minibatches")
    args.minibatch_size = args.batch_size // args.num_minibatches
    if not args.cuda:
        raise ValueError("LTW-NPG v3 requires CUDA")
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


def build_rho_schedule(num_envs, max_rho):
    if max_rho <= 0.0:
        return np.zeros((num_envs,), dtype=np.float32)
    half = num_envs // 2
    base = np.array([0.0, 0.33, 0.67, 1.0], dtype=np.float32) * float(max_rho)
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
            "LTW-NPG v3: Direct Bounded-Mean Clipped Gaussian (no sech^4 death) + Exact Fisher CG-NPG/Decoupled-PPO + Cross-Fold R-Spread + 101-bin HL-Gauss ResNet",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)

        actor_mu_params = list(agent.actor_mu.parameters())
        actor_sigma_params = list(agent.actor_sigma.parameters())
        critic_params = list(agent.critic.parameters())

        critic_optimizer = optim.Adam(critic_params, lr=args.critic_lr, eps=1e-5, fused=True)
        sigma_optimizer = optim.Adam(actor_sigma_params, lr=args.sigma_lr, betas=(0.0, 0.999), eps=1e-5, fused=True)
        ppo_optimizer = (
            optim.Adam(actor_mu_params, lr=args.ppo_lr, eps=1e-5, fused=True)
            if args.actor_opt == "ppo"
            else None
        )

        if args.dr_gae:
            dr_m0 = OneStepDynamicsModel(agent.obs_dim, agent.action_dim, args.dr_model_dim).to(device)
            dr_m1 = OneStepDynamicsModel(agent.obs_dim, agent.action_dim, args.dr_model_dim).to(device)
            dr_opt0 = optim.Adam(dr_m0.parameters(), lr=args.dr_model_lr, eps=1e-5, fused=True)
            dr_opt1 = optim.Adam(dr_m1.parameters(), lr=args.dr_model_lr, eps=1e-5, fused=True)
        else:
            dr_m0 = dr_m1 = dr_opt0 = dr_opt1 = None

        value_fn = agent.critic.value
        hl_loss_fn = agent.critic.hl_gauss_loss
        if args.compile:
            copts = {"triton.cudagraphs": False}
            value_fn = torch.compile(value_fn, fullgraph=True, dynamic=True, options=copts)
            hl_loss_fn = torch.compile(hl_loss_fn, fullgraph=True, options=copts)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)

        obs_shape = envs.single_observation_space.shape
        act_dim = agent.action_dim
        half = args.num_envs // 2
        use_ar1 = agent.use_ar1

        host_actor_mu = make_host_mirror(agent.actor_mu, args.num_envs)
        host_actor_sigma = make_host_mirror(agent.actor_sigma, args.num_envs)
        act_mid_np = agent.action_mid.cpu().numpy()
        act_half_np = agent.action_half.cpu().numpy()
        act_low_np = agent.action_low.cpu().numpy()
        act_high_np = agent.action_high.cpu().numpy()
        log_sig_min = agent.log_sigma_min
        log_sig_span = agent.log_sigma_max - agent.log_sigma_min
        mu_bound = agent.mu_bound

        rho_env_np = build_rho_schedule(args.num_envs, args.ar1_max_rho)
        rho_env_gpu = torch.as_tensor(rho_env_np, device=device, dtype=torch.float32).view(1, args.num_envs, 1)
        rho_col_np = rho_env_np[:, None]

        rng = np.random.default_rng(args.seed)
        z_prev_np = np.zeros((args.num_envs, act_dim), dtype=np.float32)

        def act(observations, has_prev_mask):
            nonlocal z_prev_np
            z_mu = host_actor_mu(observations)
            mu = (mu_bound * np.tanh(z_mu / mu_bound)).astype(np.float32)
            z_sig = host_actor_sigma(observations)
            sig_p = 1.0 / (1.0 + np.exp(-np.clip(z_sig, -20.0, 20.0)))
            sigma = np.exp(log_sig_min + log_sig_span * sig_p).astype(np.float32)

            eps = rng.standard_normal((args.num_envs, act_dim)).astype(np.float32)
            if use_ar1:
                z_in = z_prev_np * has_prev_mask[:, None]
                rho_eff = rho_col_np * has_prev_mask[:, None]
                sqrt_1mr2 = np.sqrt(np.maximum(1.0 - rho_eff * rho_eff, 1e-6)).astype(np.float32)
                z_cur = (rho_eff * z_in + sqrt_1mr2 * eps).astype(np.float32)
                z_prev_np = z_cur
            else:
                z_in = z_prev_np
                z_cur = eps
            u = (mu + sigma * z_cur).astype(np.float32)
            # DIRECT BOUNDED-MEAN CLIPPED GAUSSIAN: da/du = 1.0 everywhere inside (-1, 1)!
            action = np.clip(act_mid_np + act_half_np * u, act_low_np, act_high_np).astype(np.float32)
            if not np.isfinite(action).all():
                raise FloatingPointError("LTW-NPG v3 policy produced nonfinite actions")
            return action.reshape((args.num_envs,) + agent.action_shape), u, mu, sigma, z_in

        crit_shape = (agent.critic_in_dim,)
        fields = {
            "observations": obs_shape,
            "u_actions": (act_dim,),
            "mu_old": (act_dim,),
            "sigma_old": (act_dim,),
            "z_prev": (act_dim,),
            "has_prev": (1,),
        }
        if args.dr_gae:
            fields["next_observations"] = obs_shape
            fields["actions"] = (act_dim,)
        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields=fields,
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
            cos_w = 0.5 * (1.0 + math.cos(math.pi * progress))
            delta_mu = args.delta_mu_end + (args.delta_mu_start - args.delta_mu_end) * cos_w
            if args.r_horizon_decay:
                # Sustain full R through 80% of training, smoothly polish final 20%
                c_r_cur = args.r_spread_coef * (1.0 if progress < 0.8 else (1.0 - progress) / 0.2)
            else:
                c_r_cur = args.r_spread_coef

            critic_optimizer.param_groups[0]["lr"] = lr_scale * args.critic_lr
            sigma_optimizer.param_groups[0]["lr"] = lr_scale * args.sigma_lr
            if ppo_optimizer is not None:
                ppo_optimizer.param_groups[0]["lr"] = lr_scale * args.ppo_lr
            if args.dr_gae:
                dr_opt0.param_groups[0]["lr"] = lr_scale * args.dr_model_lr
                dr_opt1.param_groups[0]["lr"] = lr_scale * args.dr_model_lr

            bootstraps.reset()
            host_actor_mu.refresh()
            host_actor_sigma.refresh()
            z_prev_np.fill(0.0)

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    has_prev_step = (
                        np.zeros(args.num_envs, dtype=np.float32)
                        if step == 0 or not use_ar1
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
                        if use_ar1:
                            trunc_crit = np.concatenate((transition_obs, z_prev_np, rho_col_np), axis=-1).astype(np.float32)
                        else:
                            trunc_crit = transition_obs
                        bootstraps.push_normalized(step, truncs, trunc_crit)
                    push_kw = dict(
                        observations=obs_step,
                        u_actions=u_step,
                        mu_old=mu_step,
                        sigma_old=sig_step,
                        z_prev=z_in_step,
                        has_prev=has_prev_step[:, None],
                    )
                    if args.dr_gae:
                        push_kw["next_observations"] = transition_obs
                        push_kw["actions"] = host_action.reshape(args.num_envs, act_dim)
                    transfer.push(step, reward, terms, truncs, **push_kw)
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
                        if use_ar1:
                            if rho_env_np[index] == 0.0:
                                ret_by_rho_zero.append(episode_return)
                                if len(ret_by_rho_zero) > 20:
                                    ret_by_rho_zero.pop(0)
                            elif rho_env_np[index] >= rho_max_val - 1e-4:
                                ret_by_rho_high.append(episode_return)
                                if len(ret_by_rho_high) > 20:
                                    ret_by_rho_high.pop(0)

            with timer.span("gae"), torch.no_grad():
                batch = transfer.upload()
                obs_tn = batch.fields["observations"]
                u_tn = batch.fields["u_actions"]
                mu_old_tn = batch.fields["mu_old"]
                sig_old_tn = batch.fields["sigma_old"]
                z_prev_tn = batch.fields["z_prev"]
                has_prev_tn = batch.fields["has_prev"]

                rho_tn = rho_env_gpu.expand(args.num_steps, args.num_envs, 1)
                rho_eff_tn = rho_tn * has_prev_tn
                inv_sqrt_1mr2_tn = (1.0 - rho_eff_tn.pow(2)).clamp(min=1e-6).rsqrt()

                if use_ar1:
                    crit_in_tn = torch.cat((obs_tn, z_prev_tn, rho_tn), dim=-1)
                    tail_z_np = z_prev_np * (~last_done).astype(np.float32)[:, None]
                    tail_crit_gpu = torch.as_tensor(
                        np.concatenate((next_obs_np, tail_z_np, rho_col_np), axis=-1).astype(np.float32),
                        device=device,
                    )
                else:
                    crit_in_tn = obs_tn
                    tail_crit_gpu = transfer.observation(next_obs_np)

                b_crit_in = crit_in_tn.flatten(0, 1)
                b_values = value_fn(b_crit_in).flatten().clone()
                values = b_values.view(args.num_steps, args.num_envs)
                tail_value = value_fn(tail_crit_gpu).flatten().clone()
                trunc_values = bootstraps.resolve(value_fn, device)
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
                advantages = advantages.clone()
                returns = returns.clone()
                b_returns = returns.flatten()
                ev_cur = explained_variance(b_values, b_returns)

            # Optional Zero-Bias 1-Step DR-GAE (exact clip(u) reparameterization, ZERO df/ds!)
            dr_beta_cv = obs_tn.new_zeros(())
            dr_var_red = obs_tn.new_zeros(())
            dr_ds_r2 = obs_tn.new_zeros(())
            adv_for_pg = advantages
            dr_q1_grad_all = dr_q1_grad_h0 = dr_q1_grad_h1 = None
            adv_std = advantages.std(unbiased=False) + 1e-8

            if args.dr_gae:
                with timer.span("dr_gae"):
                    nobs_tn = batch.fields["next_observations"]
                    act_tn = batch.fields["actions"]
                    ds_tn = nobs_tn - obs_tn
                    ds_std = ds_tn.flatten(0, 1).std(dim=0, unbiased=False) + 1e-3
                    r_std = batch.rewards.flatten().std(unbiased=False) + 1e-3

                    o0, a0, d0, r0 = (
                        obs_tn[:, :half].reshape(-1, agent.obs_dim),
                        act_tn[:, :half].reshape(-1, act_dim),
                        ds_tn[:, :half].reshape(-1, agent.obs_dim),
                        batch.rewards[:, :half].reshape(-1),
                    )
                    o1, a1, d1, r1 = (
                        obs_tn[:, half:].reshape(-1, agent.obs_dim),
                        act_tn[:, half:].reshape(-1, act_dim),
                        ds_tn[:, half:].reshape(-1, agent.obs_dim),
                        batch.rewards[:, half:].reshape(-1),
                    )
                    half_bs = o0.shape[0]
                    half_mb = max(64, args.minibatch_size // 2)
                    for _ in range(args.dr_model_epochs):
                        for idx in device_minibatches(half_bs, half_mb, device, shuffle_generator):
                            dp0, rp0 = dr_m0(o0[idx], a0[idx])
                            l0 = ((dp0 - d0[idx]) / ds_std).pow(2).mean() + ((rp0 - r0[idx]) / r_std).pow(2).mean()
                            dr_opt0.zero_grad(set_to_none=True)
                            l0.backward()
                            nn.utils.clip_grad_norm_(dr_m0.parameters(), args.max_grad_norm)
                            dr_opt0.step()

                            dp1, rp1 = dr_m1(o1[idx], a1[idx])
                            l1 = ((dp1 - d1[idx]) / ds_std).pow(2).mean() + ((rp1 - r1[idx]) / r_std).pow(2).mean()
                            dr_opt1.zero_grad(set_to_none=True)
                            l1.backward()
                            nn.utils.clip_grad_norm_(dr_m1.parameters(), args.max_grad_norm)
                            dr_opt1.step()

                    M_half = args.dr_mc_samples // 2
                    eps_half = torch.randn(
                        (M_half, args.num_steps, args.num_envs, act_dim),
                        device=device, generator=shuffle_generator,
                    )
                    eps_mc = torch.cat((eps_half, -eps_half), dim=0)
                    nt_tn = 1.0 - batch.terminations

                    with torch.no_grad():
                        ds_p0, r_p0 = dr_m1(o0, a0)
                        ds_p1, r_p1 = dr_m0(o1, a1)
                        ds_oos = torch.cat(
                            (ds_p0.view(args.num_steps, half, -1), ds_p1.view(args.num_steps, half, -1)), dim=1
                        )
                        r_oos = torch.cat(
                            (r_p0.view(args.num_steps, half), r_p1.view(args.num_steps, half)), dim=1
                        )
                        dr_ds_r2 = explained_variance(ds_oos.flatten(), ds_tn.flatten())
                        v_next_pred = value_fn((obs_tn + ds_oos).clamp(-10.0, 10.0).flatten(0, 1)).view(
                            args.num_steps, args.num_envs
                        )
                        q1_real = r_oos + args.gamma * nt_tn * v_next_pred

                        u_mc = mu_old_tn.unsqueeze(0) + sig_old_tn.unsqueeze(0) * eps_mc
                        a_mc = torch.clamp(
                            agent.action_mid + agent.action_half * u_mc, agent.action_low, agent.action_high
                        )
                        M = args.dr_mc_samples
                        o0_mc = obs_tn[:, :half].unsqueeze(0).expand(M, -1, -1, -1).reshape(-1, agent.obs_dim)
                        a0_mc = a_mc[:, :, :half].reshape(-1, act_dim)
                        o1_mc = obs_tn[:, half:].unsqueeze(0).expand(M, -1, -1, -1).reshape(-1, agent.obs_dim)
                        a1_mc = a_mc[:, :, half:].reshape(-1, act_dim)
                        dm0, rm0 = dr_m1(o0_mc, a0_mc)
                        dm1, rm1 = dr_m0(o1_mc, a1_mc)
                        vm0 = value_fn((o0_mc + dm0).clamp(-10.0, 10.0)).view(M, args.num_steps, half)
                        vm1 = value_fn((o1_mc + dm1).clamp(-10.0, 10.0)).view(M, args.num_steps, half)
                        q1_mc0 = rm0.view(M, args.num_steps, half) + args.gamma * nt_tn[:, :half].unsqueeze(0) * vm0
                        q1_mc1 = rm1.view(M, args.num_steps, half) + args.gamma * nt_tn[:, half:].unsqueeze(0) * vm1
                        q1_mean = torch.cat((q1_mc0.mean(dim=0), q1_mc1.mean(dim=0)), dim=1)
                        a1_tn = q1_real - q1_mean

                        next_vals = torch.empty_like(values)
                        next_vals[:-1] = values[1:]
                        next_vals[-1] = tail_value
                        next_vals = torch.where(batch.truncations > 0.5, trunc_values, next_vals)
                        delta_tn = batch.rewards + args.gamma * nt_tn * next_vals - values

                        cov_da = ((delta_tn - delta_tn.mean()) * (a1_tn - a1_tn.mean())).mean()
                        var_a1 = a1_tn.var(unbiased=False) + 1e-8
                        dr_beta_cv = torch.clamp(cov_da / var_a1, 0.0, 1.0)
                        delta_res_tn = delta_tn - dr_beta_cv * a1_tn
                        dr_var_red = 1.0 - delta_res_tn.var(unbiased=False) / (delta_tn.var(unbiased=False) + 1e-8)

                        adv_dr_res, _ = gae_fn(
                            batch.rewards - dr_beta_cv * a1_tn,
                            values,
                            batch.terminations,
                            batch.truncations,
                            trunc_values,
                            tail_value,
                            args.gamma,
                            args.gae_lambda,
                        )
                        adv_for_pg = adv_dr_res.clone()
                        adv_std = advantages.std(unbiased=False) + 1e-8

                    if float(dr_beta_cv) > 1e-3:
                        for p in dr_m0.parameters():
                            p.requires_grad_(False)
                        for p in dr_m1.parameters():
                            p.requires_grad_(False)
                        for p in critic_params:
                            p.requires_grad_(False)

                        def _q1_path_grad(obs_sub, sig_sub, nt_sub, eps_sub, m_opp):
                            mu_sub = agent.get_mu(obs_sub)
                            u_sub = mu_sub.unsqueeze(0) + sig_sub.unsqueeze(0) * eps_sub
                            a_sub = torch.clamp(
                                agent.action_mid + agent.action_half * u_sub, agent.action_low, agent.action_high
                            )
                            M_s, T_s, N_s, _ = a_sub.shape
                            o_f = obs_sub.unsqueeze(0).expand(M_s, -1, -1, -1).reshape(-1, agent.obs_dim)
                            a_f = a_sub.reshape(-1, act_dim)
                            ds_f, r_f = m_opp(o_f, a_f)
                            v_f = agent.critic.value((o_f + ds_f).clamp(-10.0, 10.0)).view(M_s, T_s, N_s)
                            q_obj = (
                                (r_f.view(M_s, T_s, N_s) + args.gamma * nt_sub.unsqueeze(0) * v_f).mean()
                                * (dr_beta_cv / adv_std)
                            )
                            return torch.autograd.grad(q_obj, actor_mu_params)

                        dr_q1_grad_h0 = _q1_path_grad(
                            obs_tn[:, :half], sig_old_tn[:, :half], nt_tn[:, :half], eps_mc[:, :, :half], dr_m1
                        )
                        dr_q1_grad_h1 = _q1_path_grad(
                            obs_tn[:, half:], sig_old_tn[:, half:], nt_tn[:, half:], eps_mc[:, :, half:], dr_m0
                        )
                        dr_q1_grad_all = tuple(0.5 * (g0 + g1) for g0, g1 in zip(dr_q1_grad_h0, dr_q1_grad_h1))

                        for p in dr_m0.parameters():
                            p.requires_grad_(True)
                        for p in dr_m1.parameters():
                            p.requires_grad_(True)
                        for p in critic_params:
                            p.requires_grad_(True)

            # Stage 2: Exact Cross-Fold Fisher Geometry & phi_mu Update (CG-NPG OR Multi-Epoch Decoupled PPO!)
            with timer.span("update"):
                adv_norm_tn = (adv_for_pg - adv_for_pg.mean()) / adv_std
                adv_orig_norm_tn = (advantages - advantages.mean()) / adv_std

                with torch.no_grad():
                    innov_old = _ar1_innov_mu(mu_old_tn, u_tn, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)
                    logp_mu_old_tn = -0.5 * innov_old.pow(2).sum(dim=-1)
                    h_old_tn = _ar1_lin_h(mu_old_tn, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)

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
                if dr_q1_grad_all is not None:
                    g_mu_all = tuple(g + qg for g, qg in zip(g_mu_all, dr_q1_grad_all))
                    g_mu_h0 = tuple(g + qg for g, qg in zip(g_mu_h0, dr_q1_grad_h0))
                    g_mu_h1 = tuple(g + qg for g, qg in zip(g_mu_h1, dr_q1_grad_h1))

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
                    w0 = jvp_h0 / sig_old_tn
                    w1 = jvp_h1 / sig_old_tn
                    cross_prod = w0 * w1
                    S_hat = F.relu(cross_prod.mean())
                    Total_hat = 0.5 * (w0.pow(2).mean() + w1.pow(2).mean())
                    N_hat = (0.5 * (Total_hat - S_hat)).clamp(min=1e-8)
                    snr_nat = S_hat / N_hat
                    gamma_snr = (S_hat + 2.0 * N_hat) / (S_hat + N_hat + 1e-8)
                    r_sig_tn = (
                        cross_prod / (torch.sqrt(Total_hat * (S_hat + N_hat)) + 1e-8)
                    ).clamp(-3.0, 3.0)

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

                kl_mu_real = obs_tn.new_zeros(())
                surr_gain = obs_tn.new_zeros(())
                ls_accepted = 0.0

                if args.actor_opt == "npg":
                    with torch.no_grad():
                        g_dot_d = _flat_dot(g_mu_all, d_nat)
                        if float(g_dot_d) > 1e-12 and float(d_F_d) > 1e-12:
                            alpha0 = math.sqrt(2.0 * delta_mu / (float(d_F_d) + 1e-12))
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
                                surr_cand = ((ratio_cand - 1.0) * adv_orig_norm_tn).mean()
                                if float(kl_cand) <= 1.25 * delta_mu and float(surr_cand) > 0.0:
                                    kl_mu_real = kl_cand
                                    surr_gain = surr_cand
                                    ls_accepted = 1.0
                                    break
                            if ls_accepted < 0.5:
                                for p, p0 in zip(actor_mu_params, old_params):
                                    p.data.copy_(p0)
                else:
                    # Multi-epoch decoupled PPO on phi_mu with exact 1-step-prepended AR(1) 16-step blocks (mb=256)!
                    blk = 16
                    n_blocks = args.num_steps // blk
                    for _ in range(args.ppo_epochs):
                        perm_b = torch.randperm(n_blocks, device=device, generator=shuffle_generator).tolist()
                        for bi in perm_b:
                            t0 = bi * blk
                            t1 = t0 + blk
                            s0 = t0 - 1 if t0 > 0 else 0
                            sl = slice(1, None) if t0 > 0 else slice(None)
                            mu_c = agent.get_mu(obs_tn[s0:t1])
                            inn_c = _ar1_innov_mu(
                                mu_c, u_tn[s0:t1], sig_old_tn[s0:t1], rho_eff_tn[s0:t1], inv_sqrt_1mr2_tn[s0:t1]
                            )[sl]
                            logp_c = -0.5 * inn_c.pow(2).sum(dim=-1)
                            ratio = (logp_c - logp_mu_old_tn[t0:t1]).clamp(-10.0, 10.0).exp()
                            adv_b = adv_orig_norm_tn[t0:t1]
                            adv_b = (adv_b - adv_b.mean()) / (adv_b.std(unbiased=False) + 1e-8)
                            pg1 = -adv_b * ratio
                            pg2 = -adv_b * torch.clamp(ratio, 1.0 - args.ppo_clip_coef, 1.0 + args.ppo_clip_coef)
                            ppo_loss = torch.maximum(pg1, pg2).mean()
                            ppo_optimizer.zero_grad(set_to_none=True)
                            ppo_loss.backward()
                            nn.utils.clip_grad_norm_(actor_mu_params, args.max_grad_norm)
                            ppo_optimizer.step()
                        with torch.no_grad():
                            mu_now = agent.get_mu(obs_tn)
                            h_now = _ar1_lin_h(mu_now, sig_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn)
                            kl_mu_real = 0.5 * (h_now - h_old_tn).pow(2).sum(dim=-1).mean()
                            if float(kl_mu_real) > delta_mu:
                                break
                    ls_accepted = 1.0

                # Stage 3: Orthogonal Spread Update on phi_sigma: grad_{phi_sigma} W = grad J + grad R!
                with torch.no_grad():
                    log_sig_old_tn = sig_old_tn.log()
                    logp_sig_old_tn = _ar1_logp_sigma(
                        log_sig_old_tn, u_tn, mu_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn
                    )

                def _exact_ar1_kl_cov(log_sig_cand):
                    dlog = log_sig_cand - log_sig_old_tn
                    sr = dlog.exp()
                    if use_ar1:
                        sr_prev = F.pad(sr[:-1], (0, 0, 0, 0, 1, 0), value=1.0)
                        ar1_var_kl = (rho_eff_tn * inv_sqrt_1mr2_tn).pow(2) * (sr - sr_prev).pow(2)
                        return 0.5 * (sr.pow(2) - 1.0 - 2.0 * dlog + ar1_var_kl).sum(dim=-1).mean()
                    return 0.5 * (sr.pow(2) - 1.0 - 2.0 * dlog).sum(dim=-1).mean()

                kl_sig_real = obs_tn.new_zeros(())
                r_sig_mean = r_sig_tn.mean()
                for _ in range(args.sigma_epochs):
                    log_sig_new_tn = agent.get_log_sigma(obs_tn)
                    logp_sig_new_tn = _ar1_logp_sigma(
                        log_sig_new_tn, u_tn, mu_old_tn, rho_eff_tn, inv_sqrt_1mr2_tn
                    )
                    ratio_s = (logp_sig_new_tn - logp_sig_old_tn).clamp(-5.0, 5.0).exp()
                    pg_s1 = ratio_s * adv_orig_norm_tn
                    pg_s2 = torch.clamp(ratio_s, 1.0 - 0.2, 1.0 + 0.2) * adv_orig_norm_tn
                    loss_j_sig = -torch.minimum(pg_s1, pg_s2).mean()
                    loss_r_sig = -c_r_cur * gamma_snr * (r_sig_tn * log_sig_new_tn).sum(dim=-1).mean()
                    kl_cov = _exact_ar1_kl_cov(log_sig_new_tn)

                    sig_loss = loss_j_sig + loss_r_sig + args.sigma_kl_pen * kl_cov
                    sigma_optimizer.zero_grad(set_to_none=True)
                    sig_loss.backward()
                    nn.utils.clip_grad_norm_(actor_sigma_params, args.max_grad_norm)
                    sigma_optimizer.step()
                    with torch.no_grad():
                        kl_sig_real = _exact_ar1_kl_cov(agent.get_log_sigma(obs_tn))
                    if float(kl_sig_real) > args.delta_sigma:
                        break

                # Stage 4: Finer 101-bin HL-Gauss Residual Critic Update (12 full epochs!)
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
                    torque_sat_frac = (mu_cur.abs() > 0.90).float().mean()
                    mean_rms_shift = (mu_cur - mu_old_tn).pow(2).mean().sqrt()
                    sigma_mean = sig_cur.mean()
                    sigma_min_v = sig_cur.min()
                    sigma_max_v = sig_cur.max()

                logged = gather_metrics(
                    {
                        "losses/value_loss": v_loss_last,
                        "losses/explained_variance": ev_cur,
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
                        "dr/beta_cv": dr_beta_cv,
                        "dr/var_red": dr_var_red,
                        "dr/ds_oos_r2": dr_ds_r2,
                    }
                )
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "explained_variance" not in name and "r2" not in name
                ):
                    raise FloatingPointError("nonfinite LTW-NPG v3 learner metrics")
                for name, value in logged.items():
                    writer.add_scalar(name, value, global_step)
                now = time.perf_counter()
                writer.add_scalar("ltw/delta_mu", delta_mu, global_step)
                writer.add_scalar("ltw/c_r_cur", c_r_cur, global_step)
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
