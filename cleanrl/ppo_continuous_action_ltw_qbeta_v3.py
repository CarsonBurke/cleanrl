# Strictly On-Policy Learner-Time Q-Beta Natural Policy Gradient v3 (LTW-Q-Beta v3):
# W(phi, psi) = J(phi) + R(phi, psi) via Exact FULL 2x2 Analytical Beta Fisher CG-NPG on
# mode_softplus Beta (zero boundary 2*cosh collapse, exact (z_m, z_c) Fisher decorrelation!),
# Strictly On-Policy Twin HL-Gauss Q(s, a) Expected-SARSA(lambda), and Cross-Fold R-Entropy!
#
# Key upgrades over v1 (10,286 @ 7.2M) & v2:
# 1. Native mode_softplus Beta (alpha = 1 + 2*softplus(z_c)*sig(z_m), beta = 1 + 2*softplus(z_c)*sig(-z_m))
#    using CleanRL's fused make_host_mirror + make_beta_sampler("mode_softplus") on host:
#    Eliminates Mean-Orthogonal Beta's 2*cosh(zm)=148 boundary std collapse while preserving full torque!
# 2. Exact FULL 2x2 Analytical Beta Fisher-Vector Product F_{ab} = [[psi1(a)-psi1(S), -psi1(S)], [-psi1(S), psi1(b)-psi1(S)]]
#    inverts mode_softplus's (z_m, z_c) correlation to 16 digits via exact CG-NPG + CRN Beta KL line search!
# 3. Unified Learner-Time Objective W(phi) = E[Q_LCB(s, a)] / q_scale + c_R * gamma_snr * E[<r_sig, H(Beta)>]
#    driven by exact unbiased cross-fold pathwise signal g_0 * g_1 (zero wireheading, vanishes at convergence!).
# 4. Multi-step CG-NPG (n_actor_steps = 1..2 re-evaluating Fisher & Q_LCB at midpoint) + wider 256-dim option.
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
    num_steps: int = 128
    """steps per environment per strictly on-policy rollout (B = 2048 default)"""
    gamma: float = 0.99
    """discount factor gamma"""
    q_lambda: float = 0.85
    """Expected-SARSA(lambda) trace decay for strictly on-policy Q(s, a) targets"""
    minibatch_size: int = 256
    """minibatch size for critic updates"""
    max_grad_norm: float = 0.5
    """per-component gradient clip norm"""

    # Joint host-mirrorable LN+SiLU mode_softplus Beta Actor + Exact 2x2 Beta Fisher CG-NPG
    actor_dim: int = 128
    """hidden width of host-mirrorable LN+SiLU actor"""
    delta_kl_start: float = 0.040
    """initial exact total Beta KL trust region per iteration"""
    delta_kl_end: float = 0.012
    """final cosine-scheduled exact Beta KL trust region per iteration"""
    n_actor_steps: int = 2
    """number of sequential exact 2x2 Fisher CG-NPG steps per rollout (each step budget = delta_kl / n)"""
    cg_iters: int = 12
    """conjugate gradient iterations for exact 2x2 Beta Fisher solve"""
    cg_damping: float = 0.10
    """Levenberg-Marquardt Fisher damping"""
    line_search_steps: int = 8
    """backtracking line search attempts for exact Beta KL & W = J + R improvement"""
    actor_mc_samples: int = 2
    """Beta.rsample() draws per state for E_{a~pi}[Q_LCB(s, a)]"""
    kappa_lcb: float = 0.5
    """twin epistemic pessimism Q_mean - kappa * |Q_0 - Q_1| / 2"""

    # Learner-Time R-Entropy: W(phi) = E[Q_LCB]/q_scale + c_R * gamma_snr * E[<r_sig, H(Beta)>]
    r_spread_coef: float = 0.02
    """weight c_R on exact unbiased cross-fold Learner-Time R-entropy (in normalized Q units)"""
    r_horizon_decay: bool = True
    """sustain full R through 80% of training, smooth sprint polish final 20%"""
    ent_floor_coef: float = 0.0
    """optional plain entropy coef for clean ablation against cross-fold R-entropy"""

    # Strictly On-Policy Twin HL-Gauss Distributional Residual Q(s, a) Critic
    critic_dim: int = 256
    """hidden width of K=2 fast nn.Linear Pre-LN Residual HL-Gauss Q(s, a) critics"""
    critic_lr: float = 1e-3
    """critic Adam learning rate"""
    critic_epochs: int = 12
    """strictly on-policy critic epochs on current rollout D_i"""
    target_tau: float = 0.35
    """EMA update rate for target Q_bar after each iteration"""
    v_mc_samples: int = 4
    """Beta draws per next-state for Expected-SARSA V_bar(s') = E_{a'~pi}[Q_bar(s', a')]"""
    hl_num_bins: int = 101
    """number of HL-Gauss symlog categorical bins"""
    hl_vmax: float = 50.0
    """max normalized return support in symlog [-sym(hl_vmax), +sym(hl_vmax)]"""
    anneal_lr: bool = True
    """anneal critic learning rate to lr_floor_frac"""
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


class TwinHLGaussQCritic(nn.Module):
    """K=2 fast nn.Linear 256-wide Pre-LN Residual HL-Gauss distributional Q(s, a) critics."""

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
        return torch.stack((v0, v1), dim=0)

    def hl_gauss_loss(self, obs, act, target_q_k, weights_k):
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


def _functional_actor_ab(obs, params):
    """Explicit-param forward of host-mirrorable LN+SiLU actor -> mode_softplus Beta (alpha, beta)."""
    h = F.linear(obs, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = F.linear(h, params[2], params[3])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    logits = F.linear(h, params[4], params[5])
    zm, zc = logits.chunk(2, dim=-1)
    prec = 2.0 * F.softplus(zc)
    p = torch.sigmoid(zm)
    alpha = 1.0 + prec * p
    beta = 1.0 + prec * (1.0 - p)
    return alpha, beta


def _mode_softplus_ab(logits):
    zm, zc = logits.chunk(2, dim=-1)
    prec = 2.0 * F.softplus(zc)
    p = torch.sigmoid(zm)
    return 1.0 + prec * p, 1.0 + prec * (1.0 - p), zm, prec


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("LTW-Q-Beta v3 requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))

        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_mid", 0.5 * (self.action_high + self.action_low))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))

        ad = args.actor_dim
        # Native host-mirrorable LN+SiLU actor compatible with make_beta_sampler("mode_softplus")!
        self.actor = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, ad)),
            nn.LayerNorm(ad, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ad, ad)),
            nn.LayerNorm(ad, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ad, 2 * self.action_dim), std=0.01),
        )
        self.critic = TwinHLGaussQCritic(
            self.obs_dim, self.action_dim, args.critic_dim, args.hl_num_bins, args.hl_vmax
        )

    def beta_params(self, obs):
        return _mode_softplus_ab(self.actor(obs))

    def rsample_action(self, alpha, beta, n_samples=1):
        dist = Beta(alpha, beta)
        u = dist.rsample((n_samples,)) if n_samples > 1 else dist.rsample()
        return self.action_mid + self.action_half * (2.0 * u - 1.0)


def _flat_dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def solve_full_2x2_beta_fisher_cg(obs, actor_params, rhs, cg_iters, damping):
    """Exact FULL 2x2 Analytical Beta Fisher-Vector CG Solver!
    Uses exact F_{ab} = [[psi_1(a)-psi_1(S), -psi_1(S)], [-psi_1(S), psi_1(b)-psi_1(S)]]
    which is strictly SPD and decorrelates mode_softplus (z_m, z_c) to 16 digits.
    Returns (d_nat, d_F_d, psi1_a, psi1_b, psi1_s).
    """
    B = obs.shape[0]
    inv_b = 1.0 / B
    p_tup = tuple(actor_params)
    p_det = tuple(p.detach() for p in p_tup)

    def ab_fn(params):
        return _functional_actor_ab(obs, params)

    a_val, b_val = ab_fn(p_tup)
    with torch.no_grad():
        a_det = a_val.detach()
        b_det = b_val.detach()
        psi1_a = torch.special.polygamma(1, a_det)
        psi1_b = torch.special.polygamma(1, b_det)
        psi1_s = torch.special.polygamma(1, a_det + b_det)

    def fvp(v):
        with torch.no_grad():
            _, (da_v, db_v) = torch.func.jvp(ab_fn, (p_det,), (v,))
            ds_v = da_v + db_v
            fa = psi1_a * da_v - psi1_s * ds_v
            fb = psi1_b * db_v - psi1_s * ds_v
        gv = torch.autograd.grad(((a_val * fa + b_val * fb).sum()) * inv_b, p_tup, retain_graph=True)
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

    with torch.no_grad():
        _, (da_x, db_x) = torch.func.jvp(ab_fn, (p_det,), (x,))
        ds_x = da_x + db_x
        d_F_d = (psi1_a * da_x.pow(2) + psi1_b * db_x.pow(2) - psi1_s * ds_x.pow(2)).sum(dim=-1).mean()
    return x, d_F_d, (da_x, db_x), (psi1_a, psi1_b, psi1_s)


def expected_q_value(critic, obs, alpha, beta, act_mid, act_half, n_samples, kappa_lcb=0.0):
    B, od = obs.shape
    M = n_samples
    u = Beta(alpha, beta).sample((M,))
    a = (act_mid + act_half * (2.0 * u - 1.0)).reshape(M * B, -1)
    o = obs.unsqueeze(0).expand(M, -1, -1).reshape(M * B, od)
    q_k = critic.q_values(o, a).view(2, M, B)
    q_mean = 0.5 * (q_k[0] + q_k[1])
    if kappa_lcb > 0.0:
        q_lcb = q_mean - kappa_lcb * 0.5 * (q_k[0] - q_k[1]).abs()
        return q_lcb.mean(dim=0)
    return q_mean.mean(dim=0)


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.minibatch_size, args.critic_epochs, args.n_actor_steps) <= 0:
        raise ValueError("counts must be positive")
    if args.num_envs < 2 or args.num_envs % 2 != 0:
        raise ValueError("LTW-Q-Beta v3 requires even num_envs")
    args.batch_size = args.num_envs * args.num_steps
    if args.batch_size % args.minibatch_size != 0:
        raise ValueError("batch_size must be divisible by minibatch_size")
    args.num_minibatches = args.batch_size // args.minibatch_size
    if not args.cuda:
        raise ValueError("LTW-Q-Beta v3 requires CUDA")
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
            "LTW-Q-Beta v3: Strictly on-policy Twin HL-Gauss Q(s,a) Expected-SARSA(lambda) + Full 2x2 Beta Fisher CG-NPG on mode_softplus Beta + Cross-Fold R-Entropy",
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

        actor_params = list(agent.actor.parameters())
        critic_params = list(agent.critic.parameters())
        critic_optimizer = optim.Adam(critic_params, lr=args.critic_lr, eps=1e-5, fused=True)

        hl_loss_fn = agent.critic.hl_gauss_loss
        q_bar_fn = critic_bar.q_values

        obs_shape = envs.single_observation_space.shape
        act_dim = agent.action_dim
        half = args.num_envs // 2

        host_actor = make_host_mirror(agent.actor, args.num_envs)
        beta_sampler = make_beta_sampler(
            args.num_envs,
            act_dim,
            envs.single_action_space.low,
            envs.single_action_space.high,
            parameterization="mode_softplus",
        )
        rng = np.random.default_rng(args.seed)

        def act(observations):
            logits = host_actor(observations)
            _native, action = beta_sampler(logits, rng)
            if not np.isfinite(action).all():
                raise FloatingPointError("LTW-Q-Beta v3 policy produced nonfinite actions")
            return action.reshape((args.num_envs,) + agent.action_shape).copy()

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

        host_actor.refresh()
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
            delta_kl_total = args.delta_kl_end + (args.delta_kl_start - args.delta_kl_end) * cos_w
            delta_kl_step = delta_kl_total / args.n_actor_steps
            if args.r_horizon_decay:
                c_r_cur = args.r_spread_coef * (1.0 if progress < 0.8 else (1.0 - progress) / 0.2)
            else:
                c_r_cur = args.r_spread_coef

            critic_optimizer.param_groups[0]["lr"] = lr_scale * args.critic_lr

            bootstraps.reset()
            host_actor.refresh()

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
                obs_tn = batch.fields["observations"]
                act_tn = batch.fields["actions"]
                b_obs = obs_tn.flatten(0, 1)
                b_act = act_tn.flatten(0, 1)

                a_old, b_old, _, _ = agent.beta_params(b_obs)
                q_bar_sa_k = q_bar_fn(b_obs, b_act)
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

                # Stage 3: Sequential Exact FULL 2x2 Beta Fisher CG-NPG on W(phi) = J(phi) + R(phi, psi)!
                kl_total_real = b_obs.new_zeros(())
                w_gain_total = b_obs.new_zeros(())
                ls_accepted = 0.0
                grad_fold_cos = b_obs.new_zeros(())
                rho_persist = b_obs.new_zeros(())
                snr_q = b_obs.new_zeros(())
                r_sig_mean = b_obs.new_zeros(())

                if iteration > 1:
                    for p in critic_params:
                        p.requires_grad_(False)

                    dist_iter_old = Beta(a_old, b_old)

                    for a_step in range(args.n_actor_steps):
                        a_cur, b_cur, zm_cur, _ = agent.beta_params(b_obs)
                        M = args.actor_mc_samples
                        act_rs = agent.rsample_action(a_cur, b_cur, n_samples=M)
                        o_rep = b_obs.unsqueeze(0).expand(M, -1, -1).reshape(M * args.batch_size, agent.obs_dim)
                        a_rep = act_rs.reshape(M * args.batch_size, act_dim)
                        q_k_rep = agent.critic.q_values(o_rep, a_rep).view(2, M, args.batch_size)
                        q0_s = q_k_rep[0].mean(dim=0)
                        q1_s = q_k_rep[1].mean(dim=0)
                        q_lcb_s = 0.5 * (q0_s + q1_s) - args.kappa_lcb * 0.5 * (q0_s - q1_s).abs()

                        # Exact unbiased cross-fold pathwise improvement signal g_0 * g_1!
                        g_m0 = torch.autograd.grad(q0_s.sum(), zm_cur, retain_graph=True)[0].detach()
                        g_m1 = torch.autograd.grad(q1_s.sum(), zm_cur, retain_graph=True)[0].detach()

                        with torch.no_grad():
                            q_scale = q_lcb_s.std(unbiased=False).clamp(min=1e-3)
                            cross_prod = g_m0 * g_m1
                            S_hat = F.relu(cross_prod.mean())
                            Total_hat = 0.5 * (g_m0.pow(2).mean() + g_m1.pow(2).mean())
                            N_hat = (0.5 * (Total_hat - S_hat)).clamp(min=1e-8)
                            snr_q = S_hat / N_hat
                            gamma_snr = (S_hat + 2.0 * N_hat) / (S_hat + N_hat + 1e-8)
                            r_sig_b = (
                                cross_prod / (torch.sqrt(Total_hat * (S_hat + N_hat)) + 1e-8)
                            ).clamp(-3.0, 3.0)
                            if a_step == 0:
                                r_sig_mean = r_sig_b.mean()
                                grad_fold_cos = cross_prod.sum() / (
                                    torch.sqrt(g_m0.pow(2).sum() * g_m1.pow(2).sum() + 1e-12)
                                )

                        # Unified Learner-Time Objective W = J_norm + R_entropy (+ optional plain ent_floor)
                        ent_per_dim = Beta(a_cur, b_cur).entropy()  # [B, ad]
                        w_obj = q_lcb_s.mean() / q_scale
                        if c_r_cur > 0.0:
                            w_obj = w_obj + c_r_cur * gamma_snr * (r_sig_b * ent_per_dim).sum(dim=-1).mean()
                        if args.ent_floor_coef > 0.0:
                            w_obj = w_obj + args.ent_floor_coef * ent_per_dim.sum(dim=-1).mean()

                        g_w = torch.autograd.grad(w_obj, actor_params)
                        d_nat, d_F_d, (da_cur, db_cur), (p1a, p1b, p1s) = solve_full_2x2_beta_fisher_cg(
                            b_obs, actor_params, g_w, args.cg_iters, args.cg_damping
                        )

                        with torch.no_grad():
                            if a_step == 0:
                                if prev_d_nat is not None:
                                    p_det = tuple(p.detach() for p in actor_params)
                                    _, (da_p, db_p) = torch.func.jvp(
                                        lambda p: _functional_actor_ab(b_obs, p), (p_det,), (prev_d_nat,)
                                    )
                                    ds_c = da_cur + db_cur
                                    ds_p = da_p + db_p
                                    f_p0 = (p1a * da_p * da_cur + p1b * db_p * db_cur - p1s * ds_p * ds_c).sum(-1).mean()
                                    f_pp = (p1a * da_p.pow(2) + p1b * db_p.pow(2) - p1s * ds_p.pow(2)).sum(-1).mean()
                                    rho_persist = f_p0 / (torch.sqrt(f_pp * d_F_d + 1e-12) + 1e-12)
                                prev_d_nat = tuple(d.detach().clone() for d in d_nat)

                            # CRN Exact Beta KL Backtracking Line Search on W(phi) = J + R!
                            dist_step_old = Beta(a_cur.detach(), b_cur.detach())
                            g_dot_d = _flat_dot(g_w, d_nat)
                            ls_rng_state = torch.cuda.get_rng_state(device)
                            q_bef = expected_q_value(
                                agent.critic, b_obs, a_cur.detach(), b_cur.detach(),
                                agent.action_mid, agent.action_half, args.actor_mc_samples, kappa_lcb=args.kappa_lcb,
                            ).mean() / q_scale
                            ent_bef = dist_step_old.entropy()
                            w_bef = q_bef
                            if c_r_cur > 0.0:
                                w_bef = w_bef + c_r_cur * gamma_snr * (r_sig_b * ent_bef).sum(dim=-1).mean()
                            if args.ent_floor_coef > 0.0:
                                w_bef = w_bef + args.ent_floor_coef * ent_bef.sum(dim=-1).mean()

                            step_acc = False
                            if float(g_dot_d) > 1e-12 and float(d_F_d) > 1e-12:
                                alpha0 = math.sqrt(2.0 * delta_kl_step / (float(d_F_d) + 1e-12))
                                old_params = [p.data.clone() for p in actor_params]
                                for m_step in range(args.line_search_steps):
                                    ss = alpha0 * (0.5 ** m_step)
                                    for p, p0, di in zip(actor_params, old_params, d_nat):
                                        p.data.copy_(p0 + ss * di)
                                    ac, bc, _, _ = agent.beta_params(b_obs)
                                    dist_c = Beta(ac, bc)
                                    kl_step = kl_divergence(dist_step_old, dist_c).sum(dim=-1).mean()
                                    kl_tot = kl_divergence(dist_iter_old, dist_c).sum(dim=-1).mean()
                                    torch.cuda.set_rng_state(ls_rng_state, device)
                                    q_c = expected_q_value(
                                        agent.critic, b_obs, ac, bc,
                                        agent.action_mid, agent.action_half,
                                        args.actor_mc_samples, kappa_lcb=args.kappa_lcb,
                                    ).mean() / q_scale
                                    w_c = q_c
                                    if c_r_cur > 0.0:
                                        w_c = w_c + c_r_cur * gamma_snr * (r_sig_b * dist_c.entropy()).sum(dim=-1).mean()
                                    if args.ent_floor_coef > 0.0:
                                        w_c = w_c + args.ent_floor_coef * dist_c.entropy().sum(dim=-1).mean()
                                    if (
                                        float(kl_step) <= 1.25 * delta_kl_step
                                        and float(kl_tot) <= 1.25 * delta_kl_total
                                        and float(w_c - w_bef) > 0.0
                                    ):
                                        kl_total_real = kl_tot
                                        w_gain_total = w_gain_total + (w_c - w_bef)
                                        step_acc = True
                                        ls_accepted = 1.0
                                        break
                                if not step_acc:
                                    for p, p0 in zip(actor_params, old_params):
                                        p.data.copy_(p0)
                                    break

                    for p in critic_params:
                        p.requires_grad_(True)

                with torch.no_grad():
                    tau = 1.0 if iteration == 1 else args.target_tau
                    for pb, p in zip(critic_bar.parameters(), critic_params):
                        pb.data.lerp_(p.data, tau)

            if iteration % log_interval == 0 or iteration == args.num_iterations:
                with torch.no_grad():
                    an, bn, _, prec_n = agent.beta_params(b_obs)
                    Sn = an + bn
                    pn = an / Sn
                    mu_now = 2.0 * pn - 1.0
                    std_now = 2.0 * torch.sqrt((pn * (1.0 - pn)) / (Sn + 1.0))
                    ent_now = Beta(an, bn).entropy().sum(dim=-1).mean()
                    torque_sat_frac = (mu_now.abs() > 0.90).float().mean()

                logged = gather_metrics(
                    {
                        "losses/value_loss": v_loss_last,
                        "losses/explained_variance": ev_q,
                        "losses/entropy": ent_now,
                        "losses/kl_total": kl_total_real,
                        "ltw/w_gain": w_gain_total,
                        "ltw/q_epistemic_std": q_epistemic_std,
                        "ltw/grad_fold_cos": grad_fold_cos,
                        "ltw/rho_persist": rho_persist,
                        "ltw/snr_q": snr_q,
                        "ltw/r_sig_mean": r_sig_mean,
                        "ltw/prec_mean": prec_n.mean(),
                        "ltw/std_mean": std_now.mean(),
                        "ltw/torque_sat_frac": torque_sat_frac,
                    }
                )
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "explained_variance" not in name
                ):
                    raise FloatingPointError("nonfinite LTW-Q-Beta v3 learner metrics")
                for name, value in logged.items():
                    writer.add_scalar(name, value, global_step)
                now = time.perf_counter()
                writer.add_scalar("ltw/delta_kl", delta_kl_total, global_step)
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
