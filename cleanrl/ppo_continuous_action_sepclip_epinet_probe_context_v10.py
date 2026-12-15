# Epinet v10: persistent action-gradient probes with a latent-conditioned
# fixed-horizon Bellman critic. Match covariance against a permuted-axis control.
# The policy ratio is conditional on the same exogenous map for all PPO epochs.
import math
import os
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch import nn, optim
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
    device_minibatches,
    explained_variance,
    gather_metrics,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.rollout_update import RolloutUpdate
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler, sample_beta_actions
from cleanrl.shared.sepclip_host_v1 import ResidualHostMirror
from cleanrl.shared.splitk_linear import splitk_linear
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
    probe_steps: int = 8
    """Maximum duration of a single sampled gradient function."""
    bellman_steps: int = 16
    """One fixed Bellman horizon for direct policy evaluation."""
    projected_actor: bool = False
    """Use only the fitted Q difference instead of the observed n-step difference."""
    probe_radius: float = 0.55
    """Fisher length of the joint shift (local KL approximately radius²/2)."""
    probe_mode: str = "covariance"
    """utility, covariance, scrambled, or isotropic"""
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
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 0.0024
    """the learning rate of the optimizer"""
    num_envs: int = 16
    """the number of parallel game environments"""
    num_steps: int = 1024
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    num_minibatches: int = 1
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """lower policy ratio clipping coefficient, also the value clipping radius"""
    clip_coef_upper: float = 0.28
    """upper policy ratio clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float | None = None
    """the target KL divergence threshold"""

    # Execution controls, independent of PPO's batch and optimizer settings.
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync for other continuous environments"""
    env_threads: int = 2
    """maximum physics threads per run"""
    compile: bool = True
    """compile deterministic policy statistics, PPO loss and GAE"""
    compile_mode: str = "reduce-overhead"
    """PyTorch compilation mode for fixed-shape paths"""
    non_blocking_transfers: bool = False
    """opt into event-protected asynchronous pinned transfers"""
    staggered_starts: bool = True
    """stagger parallel environments; warmup counts toward total_timesteps"""
    splitk_chunks: int = 64
    """row blocks for split-K weight gradients (0 = BLAS gradients, bit-identical to the control)"""
    capture_update: bool = True
    """replay the whole optimizer step as one CUDA graph (requires --compile)"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def layer_init(layer, std=2**0.5, bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ResidualMLP(nn.Module):
    """Unit residual directions with variance-restored branches and readouts."""

    def __init__(self, observation_dim, output_dim, output_std, splitk_chunks=0):
        super().__init__()
        self.splitk_chunks = int(splitk_chunks)

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def _linear(self, x, layer):
        if self.splitk_chunks:
            return splitk_linear(x, layer.weight, layer.bias, self.splitk_chunks)
        return layer(x)

    def _stage(self, stage, x):
        branch = stage[0]
        return self._linear(situ_glu(self._linear(x, branch.gate), self._linear(x, branch.up)), branch.down)

    def features(self, x):
        h = F.normalize(self._stage(self.first, x), p=2, dim=-1)
        branch = F.normalize(self._stage(self.second, 8.0 * h), p=2, dim=-1)
        return 8.0 * F.normalize(h + branch, p=2, dim=-1)

    def readout(self, hidden):
        return self.readout_gain * self._linear(hidden, self.head[0])

    def forward(self, x):
        return self.readout(self.features(x))


class Agent(nn.Module):
    def __init__(self, envs, splitk_chunks=0):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("Beta PPO requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("Beta PPO requires finite, strictly ordered action bounds")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        observation_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        if not torch.isfinite(self.action_scale).all() or not (self.action_scale > 0).all():
            raise ValueError("action bounds must have a finite positive FP32 range")
        self.register_buffer("log_action_scale", self.action_scale.log())
        self.critic = ResidualMLP(observation_dim, 1, output_std=1.0, splitk_chunks=splitk_chunks)
        self.actor = ResidualMLP(
            observation_dim, 2 * self.action_dim, output_std=0.01, splitk_chunks=splitk_chunks
        )

    @torch.no_grad()
    def normalize_matrices(self):
        """Match nGPT's matrix axes without changing Adam moments or biases."""
        for trunk in (self.actor, self.critic):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                    weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
            weight = trunk.head[0].weight
            weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_value(self, x):
        return self.critic(x)

    def get_policy_and_value(self, x):
        alpha, beta = (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)
        return alpha, beta, self.critic(x)

    def action_logprob(self, alpha, beta, native_action):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)

    def get_action_and_value(self, x, action=None):
        """Public API uses physical actions; training retains native samples."""
        alpha, beta, value = self.get_policy_and_value(x)
        if action is None:
            native, physical = sample_beta_actions(alpha, beta, self.action_low, self.action_high)
            action = physical.reshape((x.shape[0],) + self.action_shape)
        else:
            native = ((action.reshape(x.shape[0], -1) - self.action_low) / self.action_scale).clamp(
                SAMPLE_EPS, 1.0 - SAMPLE_EPS
            )
        distribution = Beta(alpha, beta, validate_args=False)
        logprob = (distribution.log_prob(native) - self.log_action_scale).sum(-1)
        entropy = (distribution.entropy() + self.log_action_scale).sum(-1)
        return action, logprob, entropy, value


def ppo_loss(agent, observations, native_actions, old_logprobs, advantages, returns, old_values, args):
    """Pure clipped PPO loss on native Beta samples; no inverse action scaling."""
    alpha, beta, newvalue = agent.get_policy_and_value(observations)
    distribution = Beta(alpha, beta, validate_args=False)
    newlogprob = (distribution.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1) - logratio).mean()
        clipfrac = ((ratio < 1 - args.clip_coef) | (ratio > 1 + args.clip_coef_upper)).float().mean()
    if args.norm_adv:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef_upper)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
    newvalue = newvalue.view(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()
    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
    metrics = torch.stack(
        (pg_loss.detach(), v_loss.detach(), entropy_loss.detach(), old_approx_kl, approx_kl, clipfrac)
    )
    return loss, metrics


def validate_args(args):
    if args.bellman_steps < 1 or args.probe_steps < 1:
        raise ValueError("Bellman horizon must be positive")
    if not 0 <= args.gamma < 1:
        raise ValueError("the continuing Bellman intercept requires gamma < 1")
    if not 0 <= args.probe_radius <= 1:
        raise ValueError("use a Fisher radius in [0,1]")
    if args.probe_mode not in ("utility", "scrambled", "isotropic", "covariance"):
        raise ValueError("invalid probe mode")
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
    if args.splitk_chunks < 0:
        raise ValueError("splitk_chunks must be non-negative")
    if args.capture_update and not args.compile:
        raise ValueError("--capture-update requires --compile")
    if args.capture_update and args.batch_size % args.num_minibatches:
        raise ValueError("--capture-update requires num_minibatches to divide the batch size")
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


def shift_scores(alpha, beta, native):
    """First score and diagonal correction to the second density derivative."""
    total = alpha + beta
    fisher = alpha * beta / (total + 1)
    score = (total * native - alpha) * torch.rsqrt(fisher)
    correction = total * native * (1 - native) / fisher
    return score, correction


def warp_action(native, alpha, beta, direction, radius, low, span):
    """Shift log odds in a locally isotropic policy metric, keeping native intact."""
    length = np.sqrt(np.sum(direction * direction, axis=1, keepdims=True) + 1e-20)
    shift = (radius / length) * direction * np.sqrt((alpha + beta + 1) / (alpha * beta))
    odds = np.exp(shift)
    warped = native * odds / (1 + native * (odds - 1))
    return low + span * warped, shift


def positive_part(mean, std):
    """E[max(X,0)] for a normal variate."""
    x = mean / std
    return 0.5 * mean * torch.erfc(-x / math.sqrt(2)) + std * torch.exp(-0.5 * x.square()) / math.sqrt(2 * math.pi)


def direction_utility(mean, draws, hessian, radius):
    """Value of knowing which of {negative, zero, positive} to choose.

    Project the gradient posterior onto each bootstrap direction. Curvature
    is pooled across states. The observation model uses one unit of noise
    because scores are fit to standardized advantages. Information is a proxy.
    """
    axes = F.normalize(draws, dim=-1)
    projected = radius * (axes * mean[:, None, :]).sum(-1)
    covariance = draws.transpose(1, 2) @ draws / draws.shape[1]
    variance = radius**2 * ((axes @ covariance) * axes).sum(-1).clamp_min(0)
    std = (variance + 1e-12).sqrt()
    curvature = 0.5 * radius**2 * ((axes @ hessian) * axes).sum(-1)
    # Convex directions always prefer one sign to standing still. Their
    # common positive curvature term cancels in the value of information.
    offset = curvature.clamp_max(0)
    oracle = positive_part(projected + offset, std) + positive_part(-projected + offset, std)
    improvement = (oracle - (projected.abs() + offset).relu()).clamp_min(0)
    information = 0.5 * torch.log1p(variance)
    return improvement, information


def beta_basis(alpha, beta, native):
    """Two orthogonal zero-mean features per coordinate under the old policy."""
    score, _ = shift_scores(alpha, beta, native)
    total = alpha + beta
    skew = 2 * (beta - alpha) * torch.sqrt((total + 1) / (alpha * beta)) / (total + 2)
    quadratic = (score.square() - 1 - skew * score) / math.sqrt(2)
    return torch.cat((score, quadratic), dim=1)


def successors(state, tail, final, slots, terms):
    """Use actual timeout observations, never autoreset rows, and kill terminals."""
    following = torch.cat((state[terms.shape[1]:], tail))
    following.index_copy_(0, slots, final)
    return following * (1 - terms.reshape(-1, 1))


def n_step_inputs(batch, following, gamma, horizon):
    """Each row's endpoint is the earliest boundary or its last included reward."""
    steps, lanes = batch.rewards.shape
    time = torch.arange(steps, device=following.device)[:, None]
    boundary = torch.maximum(batch.terminations, batch.truncations).bool()
    stop = torch.where(boundary, time, steps - 1).flip(0).cummin(0).values.flip(0)
    stop = torch.minimum(stop, time + horizon - 1)
    rows = (stop * lanes + torch.arange(lanes, device=following.device)).flatten()
    # Following already includes the true final observation or zero on termination.
    last = following.index_select(0, rows)
    length = stop - time + 1
    discount = gamma ** (length.float() - 1)
    offset = torch.arange(min(steps, horizon), device=following.device)
    indices = (time[..., None] + offset).clamp_max(steps - 1) * lanes
    indices = indices + torch.arange(lanes, device=following.device)[None, :, None]
    rewards = batch.rewards.flatten()[indices]
    total = (rewards * (offset < length[..., None]) * (gamma ** offset.float())).sum(-1)
    return total.flatten(), last * discount.reshape(-1, 1)


def bellman_fit(state, following, action, rewards, gamma, multipliers):
    """Solve X' (X - gamma E[X']) w = X' r with ridge regularization.

    Only the state columns survive exact integration over the next action.
    Reuse the factorization for cluster-robust linearized bootstrap draws.
    """
    n, width = state.shape
    design = torch.cat((state, action), dim=1)
    matrix = design.T @ design
    matrix[:, :width].addmm_(design.T, following, alpha=-gamma)
    # Last state column is the intercept. Shrinking it biases the return level.
    matrix.diagonal()[:width - 1].add_(0.001 * n)
    matrix.diagonal()[width:].add_(0.01 * n)
    lu, pivots, info = torch.linalg.lu_factor_ex(matrix)
    rhs_mean = design.T @ rewards[:, None]
    coef = torch.linalg.lu_solve(lu, pivots, rhs_mean)
    value = (state @ coef[:width]).flatten()
    advantage = (action @ coef[width:]).flatten()
    innovation = rewards + gamma * (following @ coef[:width]).flatten() - value - advantage
    rhs = design.T @ (innovation[:, None] * multipliers)
    perturb = torch.linalg.lu_solve(lu, pivots, rhs)
    residual = (matrix @ coef - rhs_mean).norm() / (rhs_mean.norm() + 1e-8)
    return value, advantage, innovation, coef[width:], perturb[width:], info, residual


def block_starts(terms, truncs, block):
    # Independent multipliers per lane and cluster. End clusters at resets or
    # block boundaries, whichever comes first.
    steps, lanes = terms.shape
    t = torch.arange(steps, device=terms.device)[:, None]
    reset = torch.maximum(terms, truncs).bool()
    starts = torch.where(reset, t + 1, 0)
    last = torch.cat((torch.zeros_like(t[:1]).expand(1, lanes), starts[:-1])).cummax(0).values
    start = torch.maximum(t - t % block, last)
    return start


def cluster_weights(terms, truncs, rank, rng, block=8):
    start = block_starts(terms, truncs, block)
    steps, lanes = terms.shape
    draws = torch.randn(steps * lanes, rank, device=terms.device, generator=rng)
    selected = draws[(start * lanes + torch.arange(lanes, device=terms.device)).flatten()]
    return (selected - selected.mean(-1, keepdim=True)) * math.sqrt(rank / (rank - 1))


class Probe:
    """One small GPU regression per rollout, one affine host map per lane."""

    rank = 16

    def __init__(self, args, obs_dim, act_dim, device):
        self.args = args
        self.rng = torch.Generator(device=device).manual_seed(args.seed + 17)
        self.blocks = args.num_steps
        self.maps = None
        self.indices = torch.zeros(args.num_steps, args.num_envs, self.rank, device=device)
        self.fixed = torch.randn(obs_dim, 64, device=device, generator=self.rng) / math.sqrt(obs_dim)
        self.coeff = None
        self.mean = torch.zeros(obs_dim + 1, act_dim, device=device)
        self.loadings = torch.zeros(obs_dim + 1, self.rank, act_dim, device=device)
        self.sampler = np.random.default_rng(args.seed)

    def beta(self, alpha, beta):
        # Borrow the fused sampler's concentrations until its next call.
        self.alpha, self.beta_param = alpha, beta
        return self.sampler.beta(alpha, beta)

    def direction(self, obs, step):
        matrix = self.maps[step - step % self.args.probe_steps]
        return (obs[:, None, :] @ matrix[:, :-1, :])[:, 0, :] + matrix[:, -1, :]

    def reset_lane(self, step, lane):
        # Precomputed independent draws at non-block starts are reserved for
        # autoresets. Mirror the schedule in block_starts on the GPU.
        base = step - step % self.args.probe_steps
        if self.maps is not None and step != base and step < self.args.num_steps:
            self.maps[base, lane] = self.maps[step, lane]

    def contexts(self, batch, slots):
        steps, lanes = batch.rewards.shape
        period = self.args.probe_steps
        start = block_starts(batch.terminations, batch.truncations, period)
        z = self.indices[start, torch.arange(lanes, device=start.device)]
        phase = torch.arange(steps, device=start.device)[:, None, None] % period
        context = torch.cat((z, z * ((period - phase) / period)), dim=-1).flatten(0, 1)
        # At time limits evaluate the continuing probe. A refresh integrates
        # the next zero-mean draw exactly in this linear context basis.
        after = z * (phase + 1 < period)
        final = torch.cat((after, after * ((period - phase - 1) / period)), dim=-1).flatten(0, 1)[slots]
        boundary = torch.cat((context.new_zeros(lanes, context.shape[1]), final))
        return context, boundary

    def state_basis(self, obs, hidden):
        return torch.cat((hidden, torch.tanh(obs @ self.fixed), obs, torch.ones_like(obs[:, :1])), dim=1)

    @torch.no_grad()
    def fit(self, obs, native, alpha, beta, state, following, batch, shift):
        args = self.args
        n, a = native.shape
        phi = torch.cat((obs, torch.ones_like(obs[:, :1])), dim=1)
        centered = beta_basis(alpha, beta, native)
        action = (phi[:, :, None] * centered[:, None, :]).flatten(1)
        multipliers = cluster_weights(batch.terminations, batch.truncations, self.rank, self.rng, args.bellman_steps)
        rewards, endpoint = n_step_inputs(batch, following, args.gamma, args.bellman_steps)
        value, advantage, innovation, coef, perturb, info, solve_error = bellman_fit(
            state, endpoint, action, rewards, args.gamma, multipliers
        )
        # For a location shift the score is the first orthonormal feature.
        # Orthogonality makes the linear coefficients the local derivative.
        noise = innovation.square().mean().sqrt().clamp_min(1e-8)
        mean = coef.reshape(-1, 2 * a)[:, :a] / noise
        loadings = perturb.reshape(-1, 2 * a, self.rank)[:, :a].transpose(1, 2).flatten(1) / noise
        score, diagonal = shift_scores(alpha, beta, native)
        targets = score * ((advantage + innovation) / noise)[:, None]
        previous = phi @ self.mean
        residual = targets - previous
        old_draws = (phi @ self.loadings.flatten(1)).view(n, self.rank, a)
        disagreement = old_draws.square().mean((1, 2))
        error = residual.square().mean(1)
        hessian = (score.T @ (score * (advantage / noise)[:, None])) / n
        hessian -= torch.diag((diagonal * (advantage / noise)[:, None]).mean(0))
        self.mean.copy_(mean)
        self.loadings.copy_(loadings.view_as(self.loadings))

        # Distill action utilities into a state-linear map on a subsample.
        # The full rollout is used above to estimate gradients and curvature.
        idx = torch.randint(n, (min(n, 2048),), device=obs.device, generator=self.rng)
        states = phi[idx]
        draws = (states @ loadings).view(-1, self.rank, a)
        gain, information = direction_utility(states @ mean, draws, hessian, args.probe_radius)
        utility = gain * information
        if args.probe_mode == "utility":
            # Relative probability mass within a state, with no change to the
            # total probe budget. sqrt gives the desired covariance weighting.
            scale = torch.sqrt(utility / (utility.mean(-1, keepdim=True) + 1e-12))
            weighted = draws * scale[..., None]
            gram_small = states.T @ states
            gram_small.diagonal().add_(0.01 * len(states))
            loadings, fit_info = torch.linalg.solve_ex(gram_small, states.T @ weighted.flatten(1))
            info = info.abs() + fit_info.abs()
        z = torch.randn(self.blocks * args.num_envs, self.rank, generator=self.rng, device=obs.device) / math.sqrt(self.rank)
        coeff = loadings.view(-1, self.rank, a).permute(1, 0, 2).reshape(self.rank, -1)
        if args.probe_mode == "scrambled":
            coeff = coeff.view(self.rank, -1, a).roll(1, dims=-1).flatten(1)
        elif args.probe_mode == "isotropic":
            coeff = torch.zeros_like(coeff)
            coeff[:, -a:] = torch.eye(self.rank, a, device=obs.device)
        self.indices = z.view(self.blocks, args.num_envs, self.rank)
        maps = (z @ coeff).view(self.blocks, args.num_envs, -1, a)
        self.coeff = coeff
        self.maps = maps.contiguous().cpu().numpy() if args.probe_radius else None
        # KL(shifted || unshifted), from the density ratio
        # evaluated at the transformed draw, averaged over visited states.
        log_ratio = (alpha + beta) * torch.log1p(native * torch.expm1(shift)) - alpha * shift
        actor = advantage if args.projected_actor else advantage + innovation
        return actor, value, {
            "bellman/relative_solve_error": solve_error,
            "bellman/innovation_rms": noise,
            "bellman/advantage_rms": advantage.square().mean().sqrt(),
            "probe/solve_info": info.float(),
            "probe/warp_kl": log_ratio.sum(-1).mean(),
            "probe/expected_gain": gain.mean(),
            "probe/information": information.mean(),
            "probe/gradient_r2": 1 - error.mean() / (targets.square().mean() + 1e-8),
            "probe/disagreement": disagreement.mean(),
            "probe/uncertainty_error_corr": (
                ((disagreement - disagreement.mean()) * (error - error.mean())).mean()
                / (disagreement.std(unbiased=False) * error.std(unbiased=False) + 1e-8)
            ),
        }


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    # Match the fast v2 and control Beta reduction kernels.
    torch._inductor.config.unroll_reductions_threshold = 3
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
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
            "|param|value|\n|-|-|\n" + "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()),
        )
        writer.add_text(
            "policy", "Beta: alpha,beta=1+softplus(head); FP32; native-action storage; host actor mirror"
        )
        writer.add_text(
            "architecture",
            "residual SiTU-GLU; unit-L2 matrices and residual directions; sqrt(width) branch/readout scale; learned output gains; no learned mixing",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args.splitk_chunks).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(
                normalize_matrices, fullgraph=True, options={"triton.cudagraphs": False}
            )
        normalize_matrices()
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        actor_parameters, critic_parameters = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())
        value_model = agent.critic.features

        def rollout_statistics(observations, native):
            """Old log-probabilities and values for a whole uploaded rollout in one forward."""
            alpha, beta = (F.softplus(agent.actor(observations)) + 1.0).chunk(2, dim=-1)
            hidden = agent.critic.features(observations)
            value = agent.critic.readout(hidden)
            return value.flatten(), agent.action_logprob(alpha, beta, native), alpha, beta, hidden

        def loss_model(**fields):
            return ppo_loss(agent, args=args, **fields)

        captured = None
        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            # Batched final-observation counts vary; avoid fixed-shape graph recaptures.
            value_model = torch.compile(
                value_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
            )
            if not args.capture_update:
                loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        obs_shape = envs.single_observation_space.shape
        # The rollout never touches the GPU: act from an FP32 host mirror of the
        # actor, stage everything in pinned memory, upload once per rollout.
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)

        # An altered actor must have a matching rollout implementation.
        # Probe it before collecting a single transition without consuming RNG.
        @torch.no_grad()
        def check_mirror(probe):
            alpha, beta, _ = agent.get_policy_and_value(torch.as_tensor(probe, device=device))
            host_params = F.softplus(torch.as_tensor(host_actor(probe), device=device)) + 1
            torch.testing.assert_close(host_params, torch.cat((alpha, beta), dim=1), rtol=2e-5, atol=2e-6)

        check_mirror(np.random.default_rng(args.seed).normal(size=(args.num_envs, *obs_shape)).astype(np.float32))
        rollout_step = make_rollout_step(envs)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        probe = Probe(args, obs_shape[0], agent.action_dim, device)
        span = action_high - action_low
        zero_shift = np.zeros((args.num_envs, agent.action_dim), dtype=np.float32)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations, step=0):
            native, action = sample_actions(host_actor(observations), probe)
            shift = zero_shift
            if probe.maps is not None:
                action, shift = warp_action(
                    native, probe.alpha, probe.beta_param, probe.direction(observations, step),
                    args.probe_radius, action_low, span,
                )
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape), shift

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "native_actions": (agent.action_dim,), "shift": (agent.action_dim,)},
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        # Shuffling must not consume the policy sampler's CUDA random stream.
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 6), device=device)
        grad_norms = torch.empty((max_updates, 2), device=device)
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

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                lr = (1.0 - (iteration - 1.0) / args.num_iterations) * args.learning_rate
                if captured is not None:
                    captured.set_learning_rate(lr)
                else:
                    optimizer.param_groups[0]["lr"] = lr
            bootstraps.reset()
            host_actor.refresh()
            if iteration == 2:
                check_mirror(next_obs_np)
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native, host_action, shift = act(obs_step, step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = rollout_step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    transfer.push(step, reward, terms, truncs, observations=obs_step, native_actions=native, shift=shift)
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info:
                        probe.reset_lane(step + 1, index)
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        episode_return = float(info["episode"]["r"])
                        print(f"global_step={global_step}, episodic_return={episode_return}")
                        writer.add_scalar("charts/episodic_return", episode_return, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            with timer.span("bellman"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                b_values, b_logprobs, alpha, beta, hidden = rollout_statistics(b_obs, b_native)
                next_obs = transfer.observation(next_obs_np)
                final_obs, slots = bootstraps.entries(device)
                boundary = torch.cat((next_obs, final_obs))
                context, extra = probe.contexts(batch, slots)
                boundary_state = torch.cat((extra, probe.state_basis(boundary, value_model(boundary))), dim=1)
                state = torch.cat((context, probe.state_basis(b_obs, hidden)), dim=1)
                following = successors(
                    state, boundary_state[:args.num_envs], boundary_state[args.num_envs:], slots, batch.terminations
                )
                b_advantages, b_returns, probe_metrics = probe.fit(
                    b_obs, b_native, alpha, beta, state, following, batch, batch.fields["shift"].flatten(0, 1)
                )
            updates = 0
            with timer.span("update"):
                # Add row-aligned inputs here and in ppo_loss. Both update paths
                # consume this dictionary, including any custom auxiliary targets.
                fields = {
                    "observations": b_obs,
                    "native_actions": b_native,
                    "old_logprobs": b_logprobs,
                    "advantages": b_advantages,
                    "returns": b_returns,
                    "old_values": b_values,
                }
                if args.capture_update:
                    if captured is None:
                        captured = RolloutUpdate(
                            loss_model,
                            optimizer,
                            fields,
                            args.minibatch_size,
                            modules=(agent,),
                            clip_groups=(actor_parameters, critic_parameters),
                            max_grad_norm=args.max_grad_norm,
                            post_step=normalize_matrices,
                        )
                    else:
                        captured.stage(**fields)
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(
                        args.batch_size, args.minibatch_size, device, shuffle_generator
                    ):
                        if captured is not None:
                            metrics, norms = captured(indices)
                            update_metrics[updates].copy_(metrics)
                            grad_norms[updates].copy_(norms)
                            updates += 1
                            continue
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(**{key: value[indices] for key, value in fields.items()})
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(
                            actor_parameters, args.max_grad_norm, foreach=True
                        )
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(
                            critic_parameters, args.max_grad_norm, foreach=True
                        )
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    # Preserve last-minibatch KL, checked after a complete epoch.
                    # This optional control-flow synchronization is intentional.
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            last = update_metrics[updates - 1]
            logged = gather_metrics(
                {
                    **probe_metrics,
                    "losses/policy_loss": last[0],
                    "losses/value_loss": last[1],
                    "losses/entropy": last[2],
                    "losses/old_approx_kl": last[3],
                    "losses/approx_kl": last[4],
                    "losses/clipfrac": update_metrics[:updates, 5].mean(),
                    "losses/explained_variance": explained_variance(b_values, b_returns),
                    "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                    "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                }
            )
            if logged["probe/solve_info"] != 0:
                raise FloatingPointError("probe fit failed")
            if any(
                not np.isfinite(value) for name, value in logged.items() if name != "losses/explained_variance"
            ):
                raise FloatingPointError("nonfinite PPO learner metrics")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/learning_rate", lr if args.anneal_lr else args.learning_rate, global_step)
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
            torch.save(
                {
                    "model": agent.state_dict(),
                    "probe_coeff": probe.coeff,
                    "fixed_projection": probe.fixed,
                    "gradient_mean": probe.mean,
                    "gradient_loadings": probe.loadings,
                    "obs_norm": {
                        key: torch.from_numpy(getattr(obs_norm, key)) for key in ("means", "variances", "counts")
                    },
                    "global_step": global_step,
                    "args": vars(args),
                },
                model_path,
            )
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
