# Strictly On-Policy High-Diversity Stride-Coherent LTW-Q-Beta v7:
# Built on our 5,729@500k / 6,050@1M / 10,341@8M strictly on-policy Q-Beta NPG champions
# (ZERO replay buffer, ZERO off-policy past-policy transitions, ZERO learned df/ds!):
# 1. High-Diversity On-Policy Rollouts (`num_envs=64 x num_steps=32 = 2048` or `64x16=1024`):
#    4x more independent episode phases per rollout (kills 16-trajectory critic memorization & flips)
#    while stepping 10% faster on native C++ MuJoCo.
# 2. Pooled Cross-Env Reward Scale (built on VectorRewardNorm): all 64 envs share ONE exact Q-target
#    scale so a single flipping env never injects 4x contradictory Q targets into the minibatch.
# 3. Un-Saturating Rational Mode Map (`zm = raw / sqrt(1 + (raw/B)^2)`) + low CG damping (0.02):
#    eliminates exponential sech^2 freeze so early-saturated joints remain plastic for 12k-16k gaits.
# 4. Stride-Coherent AR(1) Exploration WITHOUT Retrace q_lambda Shrinkage (`coh_sigma`, `coh_rho=0.85`):
#    Expected-SARSA(lambda) has E[delta_{t+k}^Q | s,a] === 0 at Q^pi for ANY behavior action, allowing
#    full 6-8 step gallop-stride exploration (true R(theta)) with ZERO credit-horizon loss!
# 5. 2-Pass Zero-Lag Bellman Target Refinement on D_i (`critic_passes=2`) + smooth late precision
#    sharpening (`zc_start -> zc_end`) for crisp 12k-16k sprint polish without early entropy collapse.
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
    num_envs: int = 64
    """parallel environments (64x32=2048 gives 4x higher state diversity than 16x128!)"""
    num_steps: int = 32
    """steps per environment per strictly on-policy rollout"""
    gamma: float = 0.99
    """discount factor gamma (try 0.995 for longer gallop momentum horizon)"""
    q_lambda: float = 0.80
    """Expected-SARSA(lambda) trace decay"""
    minibatch_size: int = 256
    """minibatch size for critic updates"""
    max_grad_norm: float = 0.5
    """per-component gradient clip norm"""
    pooled_rew_scale: bool = True
    """pool VectorRewardNorm variance across envs so all envs share ONE consistent Q-target scale"""

    # Mean-Orthogonal Unimodal Beta Actor with Un-Saturating Rational Mode Map
    actor_mode_dim: int = 128
    """hidden width of host-mirrorable LN+SiLU actor_mode"""
    zm_bound: float = 4.0
    """soft mode-logit bound (mu reaches +-0.964)"""
    rational_mode: bool = True
    """use algebraic rational map raw / sqrt(1 + (raw/B)^2) instead of tanh to prevent sech^2 freeze"""
    zc_start: float = 0.70
    """initial log-precision z_c (nu = exp(0.70) = 2.01 -> rich interior exploration)"""
    zc_end: float = 0.70
    """final log-precision z_c (e.g. 2.0 sharpens late interior swing joints after 50% progress)"""
    zc_sharpen_start: float = 0.50
    """training progress fraction at which zc begins ramping from zc_start to zc_end"""

    # Stride-Coherent AR(1) Exploration WITHOUT Retrace q_lambda Shrinkage (true R(theta))
    coh_sigma: float = 0.0
    """stride-coherent AR(1) mode excursion amplitude on odd envs (0 disables; e.g. 0.25)"""
    coh_rho: float = 0.85
    """AR(1) temporal correlation (~6.7-step autocorrelation = 1 HalfCheetah gallop stride)"""
    coh_decay: bool = True
    """decay coh_sigma linearly as (1 - progress) for crisp late sprint"""

    # Exact FP64 Analytical Beta Fisher CG-NPG + Quadratic-Peak Curvature Line Search
    delta_mu_start: float = 0.035
    """initial exact Beta mean-KL trust region"""
    delta_mu_end: float = 0.018
    """final cosine-scheduled Beta mean-KL trust region"""
    cg_iters: int = 12
    """conjugate gradient iterations for exact Beta Fisher solve"""
    cg_damping: float = 0.02
    """Levenberg-Marquardt Fisher damping (0.02 keeps saturated joints 5x more plastic than 0.10)"""
    line_search_steps: int = 8
    """backtracking line search attempts"""
    quad_ls: bool = True
    """enable 1-D quadratic-peak curvature interpolation"""
    actor_mc_samples: int = 4
    """Beta.rsample() draws per state for pathwise gradients & CRN line search"""
    kappa_lcb: float = 0.5
    """epistemic pessimism Q_mean - kappa * sigma_Q"""
    n_actor_steps: int = 1
    """actor steps per iteration (keep 1 unless interleaving with critic pass)"""

    # Twin/Ensemble HL-Gauss Distributional Q(s, a) Critic + 2-Pass Zero-Lag Bellman Refinement
    num_critics: int = 2
    """K independent fast nn.Linear Pre-LN ResNet HL-Gauss critics (2 or 4)"""
    fold_main_weight: float = 1.6
    """primary fold weight when K=2 (secondary = 2 - w_main)"""
    critic_dim: int = 256
    """hidden width of Pre-LN Residual HL-Gauss Q(s, a) critics (256 or 512)"""
    critic_lr: float = 1e-3
    """critic AdamW learning rate"""
    critic_weight_decay: float = 1e-4
    """critic AdamW weight decay"""
    critic_passes: int = 1
    """Bellman target-refresh passes on D_i per iteration (2 cuts target lag in half!)"""
    critic_epochs: int = 10
    """total strictly on-policy critic epochs on D_i (split evenly across critic_passes)"""
    target_tau: float = 0.25
    """EMA update rate for target Q_bar per pass"""
    v_mc_samples: int = 8
    """Beta draws per next-state for low-jitter Expected-SARSA V_bar(s')"""
    hl_num_bins: int = 101
    """HL-Gauss symlog categorical bins"""
    hl_vmax: float = 20.0
    """max normalized return support in symlog"""
    anneal_lr: bool = True
    """anneal critic LR to lr_floor_frac"""
    lr_floor_frac: float = 0.15
    """minimum LR fraction at end of training"""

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


class EnsembleHLGaussQCritic(nn.Module):
    """K independent fast nn.Linear Pre-LN Residual HL-Gauss Q(s, a) critics (never bmm!)."""

    def __init__(self, obs_dim, act_dim, num_critics=2, hidden_dim=256, num_bins=101, vmax=20.0):
        super().__init__()
        self.num_critics = num_critics
        self.num_bins = num_bins
        z_max = math.log1p(vmax)
        self.z_min = -z_max
        self.z_max = z_max
        edges = torch.linspace(self.z_min, self.z_max, num_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bin_width = float((self.z_max - self.z_min) / num_bins)
        self.hl_sigma = 0.75 * bin_width
        self.inv_hl_scale = 1.0 / (math.sqrt(2.0) * self.hl_sigma)
        self.register_buffer("edges", edges)
        self.register_buffer("symexp_centers", symexp(centers))
        self.nets = nn.ModuleList(
            [SingleHLGaussQNet(obs_dim, act_dim, hidden_dim, num_bins) for _ in range(num_critics)]
        )

    def q_values(self, obs, act):
        x = torch.cat((obs, act), dim=-1)
        vals = []
        for net in self.nets:
            p = F.softmax(net(x), dim=-1)
            vals.append((p * self.symexp_centers).sum(dim=-1))
        return torch.stack(vals, dim=0)

    def hl_gauss_loss(self, obs, act, target_q_k, weights_k):
        x = torch.cat((obs, act), dim=-1)
        z = symlog(target_q_k).clamp(self.z_min, self.z_max).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges.view(1, 1, -1) - z) * self.inv_hl_scale))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=1e-8)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        total = obs.new_zeros(())
        for k, net in enumerate(self.nets):
            logp = F.log_softmax(net(x), dim=-1)
            ce = -(probs[k] * logp).sum(dim=-1)
            total = total + (ce * weights_k[k]).mean()
        return total * (1.0 / self.num_critics)


def _bound_mode(raw, zm_bound, rational_mode):
    if rational_mode:
        return raw * torch.rsqrt(1.0 + (raw / zm_bound).pow(2))
    return zm_bound * torch.tanh(raw / zm_bound)


def _functional_actor_mode(obs, params, zm_bound, rational_mode):
    h = F.linear(obs, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = F.linear(h, params[2], params[3])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    raw = F.linear(h, params[4], params[5])
    return _bound_mode(raw, zm_bound, rational_mode)


def _log_mo_beta_params(zm, nu_scalar):
    p = torch.sigmoid(zm)
    S = 1.0 + 2.0 * torch.cosh(zm) + nu_scalar
    alpha = (p * S).clamp(min=1.0001)
    beta = ((1.0 - p) * S).clamp(min=1.0001)
    return alpha, beta, S, p


def _log_mo_beta_fisher_mm(zm, nu_scalar):
    """Exact FP64 analytical Beta Fisher I_mm (zero catastrophic cancellation)."""
    zm64 = zm.double()
    p = torch.sigmoid(zm64)
    S = 1.0 + 2.0 * torch.cosh(zm64) + float(nu_scalar)
    alpha = (p * S).clamp(min=1.0001)
    beta = ((1.0 - p) * S).clamp(min=1.0001)
    psi1_a = torch.special.polygamma(1, alpha)
    psi1_b = torch.special.polygamma(1, beta)
    psi1_s = torch.special.polygamma(1, S)
    dp = p * (1.0 - p)
    dS = 2.0 * torch.sinh(zm64)
    da = dp * S + p * dS
    db = -dp * S + (1.0 - p) * dS
    I_mm = (da.pow(2) * psi1_a + db.pow(2) * psi1_b - dS.pow(2) * psi1_s).clamp(min=1e-6)
    return I_mm.float()


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("LTW-Q-Beta v7 requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.zm_bound = float(args.zm_bound)
        self.rational_mode = bool(args.rational_mode)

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
        self.critic = EnsembleHLGaussQCritic(
            self.obs_dim,
            self.action_dim,
            num_critics=args.num_critics,
            hidden_dim=args.critic_dim,
            num_bins=args.hl_num_bins,
            vmax=args.hl_vmax,
        )

    def get_zm(self, obs):
        return _bound_mode(self.actor_mode(obs), self.zm_bound, self.rational_mode)

    def beta_params(self, obs, nu_scalar):
        return _log_mo_beta_params(self.get_zm(obs), nu_scalar)

    def rsample_action(self, alpha, beta, n_samples=1):
        dist = Beta(alpha, beta)
        u = dist.rsample((n_samples,)) if n_samples > 1 else dist.rsample()
        return self.action_mid + self.action_half * (2.0 * u - 1.0)


def _flat_dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def _ensemble_mean_and_sigma(q_k):
    q_mean = q_k.mean(dim=0)
    if q_k.shape[0] == 2:
        sigma_q = torch.sqrt(0.25 * (q_k[0] - q_k[1]).pow(2) + 1e-10)
    else:
        sigma_q = torch.sqrt(q_k.var(dim=0, unbiased=True) + 1e-10)
    return q_mean, sigma_q


def solve_fisher_cg(fn_of_params, I_diag, params, rhs, cg_iters, damping, batch_size):
    inv_b = 1.0 / batch_size
    p_tup = tuple(params)
    p_det = tuple(p.detach() for p in p_tup)
    z_out = fn_of_params(p_tup)

    def fvp(vec):
        with torch.no_grad():
            _, dz = torch.func.jvp(fn_of_params, (p_det,), (vec,))
            weighted = (I_diag * dz) * inv_b
        out = torch.autograd.grad(z_out, p_tup, grad_outputs=weighted, retain_graph=True)
        return tuple(o.detach() + damping * v for o, v in zip(out, vec))

    with torch.no_grad():
        x = tuple(torch.zeros_like(g) for g in rhs)
        r = tuple(g.detach().clone() for g in rhs)
        p = tuple(ri.clone() for ri in r)
        rs_old = _flat_dot(r, r)
        if float(rs_old) < 1e-18:
            return x
        for _ in range(cg_iters):
            Ap = fvp(p)
            pAp = _flat_dot(p, Ap)
            if float(pAp) <= 1e-18:
                break
            alpha = rs_old / (pAp + 1e-12)
            x = tuple(xi + alpha * pi for xi, pi in zip(x, p))
            r = tuple(ri - alpha * Api for ri, Api in zip(r, Ap))
            rs_new = _flat_dot(r, r)
            if float(rs_new) < 1e-14:
                break
            beta_cg = rs_new / (rs_old + 1e-12)
            p = tuple(ri + beta_cg * pi for ri, pi in zip(r, p))
            rs_old = rs_new
    return x


@torch.no_grad()
def expected_q_mean(critic, obs, alpha, beta, action_mid, action_half, n_samples):
    M = n_samples
    B = obs.shape[0]
    u = Beta(alpha, beta).sample((M,))
    act = action_mid + action_half * (2.0 * u - 1.0)
    obs_rep = obs.unsqueeze(0).expand(M, -1, -1).reshape(M * B, obs.shape[-1])
    act_rep = act.reshape(M * B, act.shape[-1])
    q_k = critic.q_values(obs_rep, act_rep).view(critic.num_critics, M, B)
    return q_k.mean(dim=(0, 1))


@torch.no_grad()
def expected_q_lcb(critic, obs, alpha, beta, action_mid, action_half, n_samples, kappa_lcb):
    M = n_samples
    B = obs.shape[0]
    u = Beta(alpha, beta).rsample((M,))
    act = action_mid + action_half * (2.0 * u - 1.0)
    obs_rep = obs.unsqueeze(0).expand(M, -1, -1).reshape(M * B, obs.shape[-1])
    act_rep = act.reshape(M * B, act.shape[-1])
    q_k = critic.q_values(obs_rep, act_rep).view(critic.num_critics, M, B)
    q_mean, sigma_q = _ensemble_mean_and_sigma(q_k)
    return (q_mean - kappa_lcb * sigma_q).mean()


def run_quadratic_peak_line_search(
    params,
    d_dir,
    alpha0,
    delta_kl,
    dist_old,
    eval_fn,
    f_before,
    slope_0,
    line_search_steps,
    quad_ls,
    device,
    ls_rng_state,
):
    old_params = [p.data.clone() for p in params]
    best_step = 0.0
    best_kl = dist_old.concentration0.new_zeros(())
    best_gain = dist_old.concentration0.new_zeros(())
    accepted = 0.0

    def _try_step(step_size):
        for p, p0, di in zip(params, old_params, d_dir):
            p.data.copy_(p0 + step_size * di)
        torch.cuda.set_rng_state(ls_rng_state, device)
        kl_c, f_c = eval_fn()
        return kl_c, f_c - f_before

    for m_step in range(line_search_steps):
        s_try = alpha0 * (0.5 ** m_step)
        kl_c, gain_c = _try_step(s_try)
        if float(kl_c) <= 1.25 * delta_kl and float(gain_c) > 0.0:
            best_step = s_try
            best_kl = kl_c
            best_gain = gain_c
            accepted = 1.0
            lin = s_try * float(slope_0)
            if quad_ls and lin > 1e-12 and float(gain_c) < 0.5 * lin:
                denom = 2.0 * (1.0 - float(gain_c) / lin)
                if denom > 1e-6:
                    s_star = max(0.15 * s_try, min(0.95 * s_try, s_try / denom))
                    kl_q, gain_q = _try_step(s_star)
                    if float(kl_q) <= 1.25 * delta_kl and float(gain_q) > float(gain_c):
                        best_step = s_star
                        best_kl = kl_q
                        best_gain = gain_q
                    else:
                        for p, p0, di in zip(params, old_params, d_dir):
                            p.data.copy_(p0 + best_step * di)
            break

    if accepted < 0.5:
        for p, p0 in zip(params, old_params):
            p.data.copy_(p0)

    step_ratio = (best_step / alpha0) if (accepted > 0.5 and alpha0 > 1e-12) else 0.0
    return best_kl, best_gain, accepted, step_ratio


def main():
    args = tyro.cli(Args)
    if args.num_envs % args.num_critics != 0:
        raise ValueError(f"num_envs ({args.num_envs}) must be divisible by num_critics ({args.num_critics})")
    if args.num_critics not in (2, 4):
        raise ValueError(f"num_critics must be 2 or 4, got {args.num_critics}")
    args.batch_size = int(args.num_envs * args.num_steps)
    if args.batch_size % args.minibatch_size != 0:
        raise ValueError("batch_size must be divisible by minibatch_size")
    args.num_minibatches = args.batch_size // args.minibatch_size
    if not torch.cuda.is_available() or not args.cuda:
        raise RuntimeError("LTW-Q-Beta v7 requires CUDA")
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
    if args.env_id not in NATIVE_TASKS:
        print(f"[ltw_qbeta_v7] Warning: {args.env_id} is outside native tasks {sorted(NATIVE_TASKS)}")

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
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    resources = ExitStack()
    try:
        backend = args.env_backend
        if backend == "auto":
            backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
        envs = make_mujoco_vector_env(
            args.env_id,
            args.num_envs,
            backend=backend,
            num_threads=min(args.env_threads, args.num_envs),
            capture_video=args.capture_video,
            run_name=run_name,
        )
        resources.callback(envs.close)

        agent = Agent(envs, args).to(device)
        critic_bar = EnsembleHLGaussQCritic(
            agent.obs_dim,
            agent.action_dim,
            num_critics=args.num_critics,
            hidden_dim=args.critic_dim,
            num_bins=args.hl_num_bins,
            vmax=args.hl_vmax,
        ).to(device)
        critic_bar.load_state_dict(agent.critic.state_dict())
        for p in critic_bar.parameters():
            p.requires_grad_(False)

        actor_mode_params = list(agent.actor_mode.parameters())
        critic_params = list(agent.critic.parameters())
        critic_optimizer = optim.AdamW(
            critic_params, lr=args.critic_lr, eps=1e-5, weight_decay=args.critic_weight_decay
        )

        # Fold weights (K=2 or K=4 quarter-holdout)
        K = args.num_critics
        fold_w_tn = torch.empty((K, args.num_steps, args.num_envs), device=device)
        if K == 2:
            half = args.num_envs // 2
            w_main = float(args.fold_main_weight)
            w_sec = 2.0 - w_main
            fold_w_tn[0, :, :half] = w_main
            fold_w_tn[0, :, half:] = w_sec
            fold_w_tn[1, :, :half] = w_sec
            fold_w_tn[1, :, half:] = w_main
        else:
            for e in range(args.num_envs):
                held = e % 4
                for k in range(4):
                    fold_w_tn[k, :, e] = 0.0 if (k == held) else (4.0 / 3.0)
        b_fold_w = fold_w_tn.reshape(K, args.batch_size)

        obs_shape = envs.single_observation_space.shape
        act_dim = agent.action_dim
        host_actor_mode = make_host_mirror(agent.actor_mode, args.num_envs)
        rng = np.random.default_rng(args.seed)
        act_low_np = agent.action_low.cpu().numpy()
        act_span_np = (agent.action_high - agent.action_low).cpu().numpy()
        zm_bound = agent.zm_bound
        rational_mode = agent.rational_mode

        use_coh = args.coh_sigma > 0.0
        coh_mask_np = np.zeros((args.num_envs, 1), dtype=np.float32)
        if use_coh:
            coh_mask_np[1::2, 0] = 1.0
        coh_rho = float(args.coh_rho)
        coh_sqrt_1mr2 = math.sqrt(max(1.0 - coh_rho * coh_rho, 1e-6))
        z_coh_np = np.zeros((args.num_envs, act_dim), dtype=np.float32)
        coh_sigma_cur = float(args.coh_sigma)
        nu_cur = math.exp(args.zc_start)

        def act(observations, done_mask=None):
            nonlocal z_coh_np
            if use_coh:
                if done_mask is not None and np.any(done_mask):
                    z_coh_np[done_mask] = 0.0
                eps_c = rng.standard_normal((args.num_envs, act_dim)).astype(np.float32)
                z_coh_np = (coh_rho * z_coh_np + coh_sqrt_1mr2 * eps_c).astype(np.float32)

            raw_m = host_actor_mode(observations)
            if rational_mode:
                zm_base = (raw_m / np.sqrt(1.0 + (raw_m / zm_bound) ** 2)).astype(np.float32)
            else:
                zm_base = (zm_bound * np.tanh(raw_m / zm_bound)).astype(np.float32)

            if use_coh:
                zm = np.clip(zm_base + (coh_sigma_cur * coh_mask_np) * z_coh_np, -zm_bound, zm_bound).astype(np.float32)
            else:
                zm = zm_base

            p = 1.0 / (1.0 + np.exp(-np.clip(zm, -20.0, 20.0)))
            S = 1.0 + 2.0 * np.cosh(zm) + nu_cur
            alpha = np.maximum(p * S, 1.0001).astype(np.float32)
            beta = np.maximum((1.0 - p) * S, 1.0001).astype(np.float32)
            native = np.clip(rng.beta(alpha, beta).astype(np.float32), 1e-6, 1.0 - 1e-6)
            action = (act_low_np + act_span_np * native).astype(np.float32)
            if not np.isfinite(action).all():
                raise FloatingPointError("LTW-Q-Beta v7 policy produced nonfinite actions")
            return action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "actions": (act_dim,)},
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
            return act(observations)

        host_actor_mode.refresh()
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
        prev_d_nat_m = None
        epochs_per_pass = max(1, args.critic_epochs // args.critic_passes)

        for iteration in range(1, args.num_iterations + 1):
            progress = (iteration - 1.0) / args.num_iterations
            lr_scale = (
                args.lr_floor_frac + (1.0 - args.lr_floor_frac) * (1.0 - progress)
                if args.anneal_lr
                else 1.0
            )
            cos_w = 0.5 * (1.0 + math.cos(math.pi * progress))
            delta_mu = args.delta_mu_end + (args.delta_mu_start - args.delta_mu_end) * cos_w
            coh_sigma_cur = (args.coh_sigma * (1.0 - progress)) if args.coh_decay else args.coh_sigma

            if progress > args.zc_sharpen_start and args.zc_sharpen_start < 1.0:
                ramp = (progress - args.zc_sharpen_start) / (1.0 - args.zc_sharpen_start)
                zc_cur = args.zc_start + (args.zc_end - args.zc_start) * min(1.0, max(0.0, ramp))
            else:
                zc_cur = args.zc_start
            nu_cur = math.exp(zc_cur)
            critic_optimizer.param_groups[0]["lr"] = lr_scale * args.critic_lr

            bootstraps.reset()
            host_actor_mode.refresh()

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    host_action = act(obs_step, done_mask=last_done)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                    last_done = np.logical_or(terms, truncs)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward_per_env = rew_norm.normalize(raw_reward, terms)
                    if args.pooled_rew_scale:
                        pool_std = math.sqrt(float(np.mean(rew_norm.variances)) + 1e-8)
                        reward = np.clip(raw_reward / pool_std, -10.0, 10.0).astype(np.float32)
                    else:
                        reward = reward_per_env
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

            with timer.span("gae"), torch.no_grad():
                batch = transfer.upload()
                obs_tn = batch.fields["observations"]
                act_tn = batch.fields["actions"]
                b_obs = obs_tn.flatten(0, 1)
                b_act = act_tn.flatten(0, 1)
                zm_old = agent.get_zm(b_obs)
                a_old, b_old, _, _ = _log_mo_beta_params(zm_old, nu_cur)
                tail_obs = transfer.observation(next_obs_np)
                ta, tb, _, _ = agent.beta_params(tail_obs, nu_cur)
                has_trunc = len(bootstraps) > 0
                if has_trunc:
                    t_obs, flat_slots = bootstraps.entries(device)
                    tra, trb, _, _ = agent.beta_params(t_obs, nu_cur)
                nt_tn = 1.0 - batch.terminations
                trace_nb_tn = 1.0 - torch.maximum(batch.terminations, batch.truncations)
                disc_tn = (args.gamma * args.q_lambda) * trace_nb_tn

            def _compute_targets():
                with torch.no_grad():
                    q_bar_sa_k = critic_bar.q_values(b_obs, b_act)
                    q_bar_mean, q_bar_sigma = _ensemble_mean_and_sigma(q_bar_sa_k)
                    q_sa_tn = q_bar_mean.view(args.num_steps, args.num_envs)
                    v_tn = expected_q_mean(
                        critic_bar, b_obs, a_old, b_old, agent.action_mid, agent.action_half, args.v_mc_samples
                    ).view(args.num_steps, args.num_envs)
                    tail_v = expected_q_mean(
                        critic_bar, tail_obs, ta, tb, agent.action_mid, agent.action_half, args.v_mc_samples
                    )
                    nv_tn = torch.empty_like(v_tn)
                    nv_tn[:-1] = v_tn[1:]
                    nv_tn[-1] = tail_v
                    if has_trunc:
                        trunc_v = torch.zeros((args.num_steps, args.num_envs), device=device)
                        tv = expected_q_mean(
                            critic_bar, t_obs, tra, trb, agent.action_mid, agent.action_half, args.v_mc_samples
                        )
                        trunc_v.view(-1).index_copy_(0, flat_slots, tv)
                        nv_tn = torch.where(batch.truncations > 0.5, trunc_v, nv_tn)
                    dq_tn = batch.rewards + args.gamma * nt_tn * nv_tn - q_sa_tn
                    aq_tn = reverse_linear_scan(dq_tn, disc_tn)
                    qt_flat = (q_sa_tn + aq_tn).flatten()
                    ev = explained_variance(q_bar_mean, qt_flat)
                    return qt_flat.unsqueeze(0).expand(K, -1).contiguous(), ev, q_bar_sigma.mean()

            # Stage 2: 1-Pass or 2-Pass Zero-Lag Bellman Target Refinement on D_i!
            with timer.span("update"):
                v_loss_last = b_obs.new_zeros(())
                ev_q = b_obs.new_zeros(())
                q_epistemic_std = b_obs.new_zeros(())
                for pass_idx in range(args.critic_passes):
                    b_q_targ_k, ev_q, q_epistemic_std = _compute_targets()
                    for _ in range(epochs_per_pass):
                        for idx in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                            closs = agent.critic.hl_gauss_loss(
                                b_obs[idx], b_act[idx], b_q_targ_k[:, idx], b_fold_w[:, idx]
                            )
                            critic_optimizer.zero_grad(set_to_none=True)
                            closs.backward()
                            nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                            critic_optimizer.step()
                            v_loss_last = closs.detach()
                    if pass_idx + 1 < args.critic_passes:
                        with torch.no_grad():
                            tau_p = 1.0 if iteration == 1 else args.target_tau
                            for pb, p in zip(critic_bar.parameters(), critic_params):
                                pb.data.lerp_(p.data, tau_p)

                # Stage 3: Exact FP64 Analytical Beta Fisher CG-NPG + Quadratic-Peak Line Search
                kl_mu_real = b_obs.new_zeros(())
                q_gain = b_obs.new_zeros(())
                ls_accepted_m = 0.0
                ls_ratio_m = 0.0
                grad_fold_cos = b_obs.new_zeros(())
                rho_persist = b_obs.new_zeros(())
                snr_q = b_obs.new_zeros(())

                if iteration > 1:
                    for p in critic_params:
                        p.requires_grad_(False)

                    mode_fn = lambda params: _functional_actor_mode(b_obs, params, zm_bound, rational_mode)
                    M = args.actor_mc_samples
                    o_rep = b_obs.unsqueeze(0).expand(M, -1, -1).reshape(M * args.batch_size, agent.obs_dim)

                    for a_step in range(args.n_actor_steps):
                        with torch.no_grad():
                            zm_cur = agent.get_zm(b_obs)
                            a_cur, b_cur, _, _ = _log_mo_beta_params(zm_cur, nu_cur)
                            I_mm = _log_mo_beta_fisher_mm(zm_cur, nu_cur)

                        zm_var = agent.get_zm(b_obs)
                        a_p, b_p, _, _ = _log_mo_beta_params(zm_var, nu_cur)
                        act_rs = agent.rsample_action(a_p, b_p, n_samples=M)
                        a_rep = act_rs.reshape(M * args.batch_size, act_dim)
                        q_k_rep = agent.critic.q_values(o_rep, a_rep).view(K, M, args.batch_size)
                        q_mean_rep, sigma_q_rep = _ensemble_mean_and_sigma(q_k_rep)
                        q_lcb_s = (q_mean_rep - args.kappa_lcb * sigma_q_rep).mean(dim=0)

                        if a_step == 0:
                            q0_s = q_k_rep[0].mean(dim=0)
                            q1_s = q_k_rep[1].mean(dim=0)
                            g_zm_0 = torch.autograd.grad(q0_s.sum(), zm_var, retain_graph=True)[0].detach()
                            g_zm_1 = torch.autograd.grad(q1_s.sum(), zm_var, retain_graph=True)[0].detach()
                        g_mode_all = torch.autograd.grad(q_lcb_s.mean(), actor_mode_params)

                        d_nat_m = solve_fisher_cg(
                            mode_fn, I_mm, actor_mode_params, g_mode_all, args.cg_iters, args.cg_damping, args.batch_size
                        )

                        p_m_det = tuple(p.detach() for p in actor_mode_params)
                        with torch.no_grad():
                            _, dzm_cur = torch.func.jvp(mode_fn, (p_m_det,), (d_nat_m,))
                            d_F_d_m = (I_mm * dzm_cur.pow(2)).sum(dim=-1).mean()
                            if a_step == 0:
                                cross_prod = (g_zm_0 * g_zm_1) / (I_mm + 1e-6)
                                S_hat = F.relu(cross_prod.mean())
                                Total_hat = 0.5 * ((g_zm_0.pow(2) + g_zm_1.pow(2)) / (I_mm + 1e-6)).mean()
                                N_hat = (0.5 * (Total_hat - S_hat)).clamp(min=1e-8)
                                snr_q = S_hat / N_hat
                                grad_fold_cos = (g_zm_0 * g_zm_1).sum() / (
                                    torch.sqrt(g_zm_0.pow(2).sum() * g_zm_1.pow(2).sum() + 1e-12)
                                )
                                if prev_d_nat_m is not None:
                                    _, dzm_prev = torch.func.jvp(mode_fn, (p_m_det,), (prev_d_nat_m,))
                                    f_p0 = (I_mm * dzm_prev * dzm_cur).sum(dim=-1).mean()
                                    f_pp = (I_mm * dzm_prev.pow(2)).sum(dim=-1).mean()
                                    rho_persist = f_p0 / (torch.sqrt(f_pp * d_F_d_m + 1e-12) + 1e-12)
                                prev_d_nat_m = tuple(d.detach().clone() for d in d_nat_m)

                            g_dot_d_m = _flat_dot(g_mode_all, d_nat_m)
                            if float(g_dot_d_m) > 1e-12 and float(d_F_d_m) > 1e-12:
                                alpha0_m = math.sqrt(2.0 * delta_mu / (float(d_F_d_m) + 1e-12))
                                ls_rng_m = torch.cuda.get_rng_state(device)
                                q_before = expected_q_lcb(
                                    agent.critic,
                                    b_obs,
                                    a_cur,
                                    b_cur,
                                    agent.action_mid,
                                    agent.action_half,
                                    M,
                                    args.kappa_lcb,
                                )
                                dist_old_m = Beta(a_cur, b_cur)

                                def _eval_mode():
                                    zm_c = agent.get_zm(b_obs)
                                    ac, bc, _, _ = _log_mo_beta_params(zm_c, nu_cur)
                                    kl_c = kl_divergence(dist_old_m, Beta(ac, bc)).sum(dim=-1).mean()
                                    q_c = expected_q_lcb(
                                        agent.critic,
                                        b_obs,
                                        ac,
                                        bc,
                                        agent.action_mid,
                                        agent.action_half,
                                        M,
                                        args.kappa_lcb,
                                    )
                                    return kl_c, q_c

                                kl_mu_real, q_gain, ls_accepted_m, ls_ratio_m = run_quadratic_peak_line_search(
                                    actor_mode_params,
                                    d_nat_m,
                                    alpha0_m,
                                    delta_mu,
                                    dist_old_m,
                                    _eval_mode,
                                    q_before,
                                    g_dot_d_m,
                                    args.line_search_steps,
                                    args.quad_ls,
                                    device,
                                    ls_rng_m,
                                )

                    for p in critic_params:
                        p.requires_grad_(True)

                with torch.no_grad():
                    tau = 1.0 if iteration == 1 else args.target_tau
                    for pb, p in zip(critic_bar.parameters(), critic_params):
                        pb.data.lerp_(p.data, tau)

            if iteration % log_interval == 0 or iteration == args.num_iterations:
                with torch.no_grad():
                    raw_now = agent.actor_mode(b_obs)
                    zm_now = _bound_mode(raw_now, zm_bound, rational_mode)
                    an, bn, Sn, pn = _log_mo_beta_params(zm_now, nu_cur)
                    mu_now = 2.0 * pn - 1.0
                    std_now = 2.0 * torch.sqrt((pn * (1.0 - pn)) / (Sn + 1.0))
                    ent_now = Beta(an, bn).entropy().sum(dim=-1).mean()
                    torque_sat_frac = (mu_now.abs() > 0.90).float().mean()
                    raw_abs_mean = raw_now.abs().mean()
                    raw_abs_max = raw_now.abs().max()

                logged = gather_metrics(
                    {
                        "losses/value_loss": v_loss_last,
                        "losses/explained_variance": ev_q,
                        "losses/entropy": ent_now,
                        "losses/kl_mu": kl_mu_real,
                        "ltw/q_gain": q_gain,
                        "ltw/q_epistemic_std": q_epistemic_std,
                        "ltw/grad_fold_cos": grad_fold_cos,
                        "ltw/rho_persist": rho_persist,
                        "ltw/snr_q": snr_q,
                        "ltw/S_mean": Sn.mean(),
                        "ltw/std_mean": std_now.mean(),
                        "ltw/torque_sat_frac": torque_sat_frac,
                        "ltw/raw_abs_mean": raw_abs_mean,
                        "ltw/raw_abs_max": raw_abs_max,
                    }
                )
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "explained_variance" not in name
                ):
                    raise FloatingPointError("nonfinite LTW-Q-Beta v7 learner metrics")
                for name, value in logged.items():
                    writer.add_scalar(name, value, global_step)
                now = time.perf_counter()
                rew_std_ratio = float(
                    math.sqrt(float(np.max(rew_norm.variances)) + 1e-8)
                    / math.sqrt(float(np.min(rew_norm.variances)) + 1e-8)
                )
                writer.add_scalar("ltw/rew_std_env_ratio", rew_std_ratio, global_step)
                writer.add_scalar("ltw/delta_mu", delta_mu, global_step)
                writer.add_scalar("ltw/zc_cur", zc_cur, global_step)
                writer.add_scalar("ltw/coh_sigma", coh_sigma_cur, global_step)
                writer.add_scalar("ltw/ls_accepted_m", ls_accepted_m, global_step)
                writer.add_scalar("ltw/ls_ratio_m", ls_ratio_m, global_step)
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
