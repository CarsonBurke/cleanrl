# Retro-Write v1: the sepclip control plus a reverse attention channel that writes weights.
#
# Attention routes information from earlier states to later ones. Here later states
# route *targets* back to earlier commitments, and each delivery is a weight write.
# Each plastic site keeps a slow matrix P (in theta) and a per-env fast matrix W that
# persists for the env's whole stream, across episodes and rollouts. At every step t,
# with the site's unit input c_t:
#   resolve  q_t, o_t = heads([c_t, a_{t-1}, r_{t-1}]); q_t attends over the last
#            `window` commits of this episode (plus a null slot):
#            W += sum_s a_{t,s} eta_s (o_t - p_s) c_s^T      (rank-one, no backward pass)
#   use      p_t = (P + W) c_t is added to the site's output, so it conditions action
#   commit   key_t, eta_t = heads(c_t); (key_t, p_t, eta_t, c_t) becomes pending
# Inner loss (p against o) moves only W. The PPO loss moves only theta, heads included,
# and its gradient flows through every write of the rollout: the keys, queries, rates
# and outcomes depend only on the site's input, so p solves a unit lower-triangular
# system and the whole stream is recomputed in parallel, exactly.
#
# Hypothesis: theta learns outcomes whose resolution improves later actions of the same
# stream, an online policy improvement rule in fast weights. The outcome head is
# zero-initialized, so update 0 is the control exactly.
#
# Truncations of the design: pending commits are dropped at rollout boundaries, and the
# gradient treats the rollout's starting W as a constant.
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

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache, explained_variance, gather_metrics, get_gae_fn,
)
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets, episode_horizon, run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))
PLASTIC_SITES = ("second", "head")
RATE_BIAS = -2.0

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
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    update_epochs: int = 10
    """the K epochs to update the policy; each is one full-batch step over whole env streams"""
    norm_adv: bool = False
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """lower policy ratio clipping coefficient, also the value clipping radius"""
    clip_coef_upper: float = 0.2
    """upper policy ratio clipping coefficient"""
    clip_vloss: bool = False
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping, per network and for the plastic heads"""
    target_kl: float | None = None
    """the target KL divergence threshold"""

    # Retro-write
    plastic_sites: str = "head"
    """comma-separated actor sites with fast weights: `second`, `head`, or `none` for the control"""
    plastic_window: int = 32
    """steps a commit stays pending, the longest resolution delay"""
    plastic_key_dim: int = 16
    """width of commit keys and resolver queries"""
    fold_interval: int = 0
    """rollouts between folding the env-mean fast weights into the slow matrix; 0 never folds"""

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

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ResidualMLP(nn.Module):
    """Unit residual directions with variance-restored branches and readouts."""

    def __init__(self, observation_dim, output_dim, output_std):
        super().__init__()

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def forward(self, x):
        h = F.normalize(self.first(x), p=2, dim=-1)
        branch = F.normalize(self.second(8.0 * h), p=2, dim=-1)
        return self.readout_gain * self.head(8.0 * F.normalize(h + branch, p=2, dim=-1))


class PlasticSite(nn.Module):
    """One layer's reverse channel: commits, resolutions and the writes they cause.

    Tensors are env-major: contexts `(E, T, D)`, unit-norm, and pair matrices
    `(E, resolver, commit)`. Because nothing the heads read depends on this
    site's own predictions, the sequential recursion
        p_t = (P + W_t) c_t,   W_t = W_0 + sum_{s < r <= t} a_rs eta_s (o_r - p_s) c_s^T
    is the unit lower-triangular system
        p_t + sum_s G_ts (sum_{r <= t} a_rs eta_s) p_s
            = (P + W_0) c_t + sum_{r <= t} (sum_s G_ts a_rs eta_s) o_r,   G = c c^T,
    solved here for all steps at once. `PlasticSiteHost` runs the recursion.
    """

    STATS = ("rate", "routed_mass", "delay", "prediction_rms", "outcome_rms", "error_rms")

    def __init__(self, in_dim, out_dim, feature_dim, key_dim, window):
        super().__init__()
        self.slow = nn.Parameter(torch.zeros(out_dim, in_dim))
        self.key = layer_init(nn.Linear(in_dim, key_dim, bias=False), std=1.0)
        self.query = layer_init(nn.Linear(in_dim + feature_dim, key_dim), std=1.0)
        self.rate = layer_init(nn.Linear(in_dim, 1), std=0.01, bias_const=RATE_BIAS)
        self.outcome = nn.Sequential(
            layer_init(nn.Linear(in_dim + feature_dim, 64)), nn.SiLU(),
            layer_init(nn.Linear(64, out_dim), std=0.0),
        )
        self.delay_bias = nn.Parameter(torch.zeros(window))

    def forward(self, context, features, pending, delay, fast, *, write, stats=False):
        """Predictions `(E, T, out)`; with `stats`, also `STATS` and the rollout's total write.

        `fast` is the rollout's starting W, `(E, out, D)`, or None for no fast
        weights. With `write` off W stays there: the frozen-weights counterfactual.
        """
        weights = self.slow if fast is None else self.slow + fast
        base = context @ weights.mT
        if not write:
            return base
        resolver = torch.cat((context, features), dim=-1)
        logits = self.query(resolver) @ self.key(context).mT + self.delay_bias[delay]
        logits = logits.masked_fill(~pending, float("-inf"))
        null = logits.new_zeros(logits.shape[:-1] + (1,))
        attention = torch.cat((logits, null), dim=-1).softmax(dim=-1)[..., :-1]
        rate = torch.sigmoid(self.rate(context)).squeeze(-1)
        routed = attention * rate[:, None, :]
        gram = context @ context.mT
        outcome = self.outcome(resolver)
        # `routed` is zero unless commit < resolver, so its running sum over
        # resolvers is strictly lower triangular and so is the system.
        system = gram * routed.cumsum(dim=1)
        target = base + (gram @ routed.mT).tril() @ outcome
        prediction = torch.linalg.solve_triangular(system, target, upper=False, unitriangular=True)
        if not stats:
            return prediction
        mass = routed.sum().clamp_min(1e-12)
        squared_error = (
            outcome.square().sum(-1)[:, :, None] - 2.0 * (outcome @ prediction.mT)
            + prediction.square().sum(-1)[:, None, :]
        )
        summary = torch.stack((
            rate.mean(),
            attention.sum(-1).mean(),
            (attention * (delay + 1)).sum() / attention.sum().clamp_min(1e-12),
            prediction.square().mean().sqrt(),
            outcome.square().mean().sqrt(),
            ((routed * squared_error).sum() / (mass * outcome.shape[-1])).clamp_min(0.0).sqrt(),
        ))
        written = (routed.mT @ outcome - routed.sum(1)[..., None] * prediction).mT @ context
        return prediction, summary, written


class PlasticActor(ResidualMLP):
    """The control actor with plastic sites beside its second stage and its head."""

    def __init__(self, observation_dim, output_dim, output_std, sites, feature_dim, key_dim, window):
        super().__init__(observation_dim, output_dim, output_std)
        out_dims = {"second": 64, "head": output_dim}
        self.sites = nn.ModuleDict({
            name: PlasticSite(64, out_dims[name], feature_dim, key_dim, window) for name in sites
        })

    def stream(self, x, features, pending, delay, fast, *, write, stats=False):
        """Logits for whole env streams `(E, T, obs)`; `fast` maps site name to W_0, or is None."""
        collected = {}

        def plastic(name, context):
            if name not in self.sites:
                return 0.0
            out = self.sites[name](context, features, pending, delay,
                                   None if fast is None else fast[name], write=write, stats=stats)
            if stats:
                out, *collected[name] = out
            return out

        h = F.normalize(self.first(x), p=2, dim=-1)
        branch = F.normalize(self.second(8.0 * h) + plastic("second", h), p=2, dim=-1)
        direction = F.normalize(h + branch, p=2, dim=-1)
        logits = self.readout_gain * self.head(8.0 * direction) + plastic("head", direction)
        return (logits, collected) if stats else logits


def stream_context(native_actions, rewards, terminations, truncations, window):
    """Resolver features and the pending mask for one uploaded rollout, env-major.

    Step t's features are the previous step's action, mapped to [-1, 1], and
    reward; they are zero on an episode's first step. `pending[e, r, s]` says
    whether step r may resolve the commit of step s: it must be the same
    episode, one to `window` steps later. `delay` holds that step count minus
    one, the index into a site's delay bias.
    """
    num_steps = rewards.shape[0]
    done = torch.maximum(terminations, truncations).bool()
    start = torch.cat((torch.ones_like(done[:1]), done[:-1]))
    features = torch.cat((2.0 * native_actions - 1.0, rewards[..., None]), dim=-1)
    features = torch.cat((torch.zeros_like(features[:1]), features[:-1]))
    features = features.masked_fill(start[..., None], 0.0).transpose(0, 1)
    episode = start.cumsum(0).T
    steps = torch.arange(num_steps, device=rewards.device)
    delay = steps[:, None] - steps[None, :] - 1
    pending = ((delay >= 0) & (delay < window)) & (episode[:, :, None] == episode[:, None, :])
    return features, pending, delay.clamp(0, window - 1)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class PlasticSiteHost:
    """`PlasticSite`'s recursion, one step at a time, holding each env's fast weights.

    `fast` is the lifetime state and the source of truth; the device recomputes
    each rollout from a snapshot of it.
    """

    def __init__(self, site, num_envs):
        self.site = site
        out_dim, in_dim = site.slow.shape
        self.window = site.delay_bias.numel()
        self.fast = np.zeros((num_envs, out_dim, in_dim), dtype=np.float32)
        self.keys = np.zeros((num_envs, self.window, site.key.out_features), dtype=np.float32)
        self.predictions = np.zeros((num_envs, self.window, out_dim), dtype=np.float32)
        self.contexts = np.zeros((num_envs, self.window, in_dim), dtype=np.float32)
        self.rates = np.zeros((num_envs, self.window), dtype=np.float32)
        self.pending = np.zeros((num_envs, self.window), dtype=bool)
        self.cursor = 0
        self._slots = np.arange(self.window)
        self.refresh()

    def refresh(self):
        site = self.site

        def host(tensor):
            return tensor.detach().cpu().numpy().astype(np.float32, copy=True)

        self.slow = host(site.slow)
        self.key_weight = host(site.key.weight)
        self.query_weight, self.query_bias = host(site.query.weight), host(site.query.bias)
        self.rate_weight, self.rate_bias = host(site.rate.weight)[0], host(site.rate.bias)
        self.hidden_weight, self.hidden_bias = host(site.outcome[0].weight), host(site.outcome[0].bias)
        self.outcome_weight, self.outcome_bias = host(site.outcome[2].weight), host(site.outcome[2].bias)
        self.delay_bias = host(site.delay_bias)

    def step(self, context, features):
        """Resolve pending commits against this step, then predict and commit it."""
        resolver = np.concatenate((context, features), axis=1)
        query = resolver @ self.query_weight.T + self.query_bias
        hidden = resolver @ self.hidden_weight.T + self.hidden_bias
        hidden *= _sigmoid(hidden)
        outcome = hidden @ self.outcome_weight.T + self.outcome_bias
        # Slot j holds the commit made (cursor - j) steps ago, modulo the window.
        logits = np.matmul(self.keys, query[:, :, None])[..., 0]
        logits += self.delay_bias[(self.cursor - 1 - self._slots) % self.window]
        logits[~self.pending] = -np.inf
        peak = np.maximum(logits.max(axis=1, keepdims=True), 0.0)
        routed = np.exp(logits - peak)
        routed /= routed.sum(axis=1, keepdims=True) + np.exp(-peak)
        routed *= self.rates
        routed_context = routed[:, :, None] * self.contexts
        self.fast += outcome[:, :, None] * routed_context.sum(axis=1)[:, None, :]
        self.fast -= np.matmul(self.predictions.transpose(0, 2, 1), routed_context)
        prediction = np.matmul(self.fast + self.slow, context[:, :, None])[..., 0]
        slot = self.cursor
        self.keys[:, slot] = context @ self.key_weight.T
        self.predictions[:, slot] = prediction
        self.contexts[:, slot] = context
        self.rates[:, slot] = _sigmoid(context @ self.rate_weight + self.rate_bias)
        self.pending[:, slot] = True
        self.cursor = (slot + 1) % self.window
        return prediction


class PlasticHostMirror:
    """Compose fused FP32 stage mirrors with the plastic sites' host recursion.

    Stage outputs are permanent buffers; copy the first before calling the
    second, and add into our own permanent buffer before evaluating the head.
    """

    def __init__(self, actor, num_envs, action_dim):
        self.first = make_host_mirror(actor.first, num_envs)
        self.second = make_host_mirror(actor.second, num_envs)
        self.head = make_host_mirror(actor.head, num_envs)
        self.sites = {name: PlasticSiteHost(site, num_envs) for name, site in actor.sites.items()}
        self.hidden = np.empty((num_envs, 64), dtype=np.float32)
        self.branch = np.empty_like(self.hidden)
        self.squared = np.empty_like(self.hidden)
        self.norm = np.empty((num_envs, 1), dtype=np.float32)
        self.features = np.zeros((num_envs, action_dim + 1), dtype=np.float32)
        self.action_dim = action_dim
        self.actor = actor
        self.readout_gain = np.empty(actor.readout_gain.numel(), dtype=np.float32)
        self.refresh()

    def refresh(self):
        self.first.refresh()
        self.second.refresh()
        self.head.refresh()
        for site in self.sites.values():
            site.refresh()
        np.copyto(self.readout_gain, self.actor.readout_gain.detach().cpu().numpy())

    def begin_rollout(self):
        """Drop pending commits: the device recomputes each rollout on its own."""
        for site in self.sites.values():
            site.pending[:] = False

    def observe(self, native_actions, rewards, dones):
        """Record the transition the next step's resolvers read; episodes end pending commits."""
        np.multiply(native_actions, np.float32(2.0), out=self.features[:, :self.action_dim])
        self.features[:, :self.action_dim] -= np.float32(1.0)
        self.features[:, self.action_dim] = rewards
        self.features[dones] = 0.0
        for site in self.sites.values():
            site.pending[dones] = False

    @torch.no_grad()
    def fold(self):
        """Merge the env-mean fast weights into the slow matrices and reset them."""
        for name, site in self.sites.items():
            slow = self.actor.sites[name].slow
            slow.add_(torch.from_numpy(site.fast.mean(axis=0)).to(slow.device))
            site.fast[:] = 0.0

    def _normalize(self, values):
        np.multiply(values, values, out=self.squared)
        np.sum(self.squared, axis=1, keepdims=True, out=self.norm)
        np.sqrt(self.norm, out=self.norm)
        # Match F.normalize's zero-vector definition, including its epsilon.
        np.maximum(self.norm, np.float32(1e-12), out=self.norm)
        np.divide(values, self.norm, out=values)

    def __call__(self, observations, plastic=True):
        """Logits for one step. With `plastic` off the sites are skipped and keep their state."""
        sites = self.sites if plastic else {}
        np.copyto(self.hidden, self.first(observations))
        self._normalize(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.branch)
        np.copyto(self.branch, self.second(self.branch))
        if "second" in sites:
            self.branch += sites["second"].step(self.hidden, self.features)
        self._normalize(self.branch)
        np.add(self.hidden, self.branch, out=self.hidden)
        self._normalize(self.hidden)
        shift = sites["head"].step(self.hidden, self.features) if "head" in sites else None
        np.multiply(self.hidden, np.float32(8.0), out=self.hidden)
        output = self.head(self.hidden)
        np.multiply(output, self.readout_gain, out=output)
        if shift is not None:
            output += shift
        return output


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
        observation_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        if not torch.isfinite(self.action_scale).all() or not (self.action_scale > 0).all():
            raise ValueError("action bounds must have a finite positive FP32 range")
        self.register_buffer("log_action_scale", self.action_scale.log())
        self.critic = ResidualMLP(observation_dim, 1, output_std=1.0)
        self.actor = PlasticActor(
            observation_dim, 2 * self.action_dim, 0.01, args.plastic_sites,
            self.action_dim + 1, args.plastic_key_dim, args.plastic_window,
        )

    @torch.no_grad()
    def normalize_matrices(self):
        """Match nGPT's matrix axes without changing Adam moments or biases."""
        for trunk in (self.actor, self.critic):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                for weight, dim in ((branch.gate.weight, 1),
                                    (branch.up.weight, 1),
                                    (branch.down.weight, 0)):
                    weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
            weight = trunk.head[0].weight
            weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_value(self, x):
        return self.critic(x)

    def stream_distribution(self, x, features, pending, delay, fast, *, write, stats=False):
        out = self.actor.stream(x, features, pending, delay, fast, write=write, stats=stats)
        logits, collected = out if stats else (out, None)
        alpha, beta = (F.softplus(logits) + 1.0).chunk(2, dim=-1)
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution, collected) if stats else distribution

    def action_logprob(self, distribution, native_action):
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)


def ppo_loss(agent, observations, native_actions, old_logprobs, advantages, returns, old_values,
             features, pending, delay, fast, args):
    """Pure clipped PPO loss over whole env streams; the gradient crosses every write."""
    distribution = agent.stream_distribution(observations, features, pending, delay, fast, write=True)
    newlogprob = agent.action_logprob(distribution, native_actions)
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
    newvalue = agent.get_value(observations).squeeze(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()
    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
    metrics = torch.stack((pg_loss.detach(), v_loss.detach(), entropy_loss.detach(),
                           old_approx_kl, approx_kl, clipfrac))
    return loss, metrics


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.update_epochs, args.plastic_window, args.plastic_key_dim) <= 0:
        raise ValueError("environment, rollout, epoch, window and key sizes must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    sites = tuple(name for name in args.plastic_sites.split(",") if name != "none")
    if len(set(sites)) != len(sites) or not set(sites) <= set(PLASTIC_SITES):
        raise ValueError(f"plastic_sites must be `none` or distinct names from {PLASTIC_SITES}")
    args.plastic_sites = tuple(name for name in PLASTIC_SITES if name in sites)
    if args.fold_interval < 0:
        raise ValueError("fold_interval must be nonnegative")
    args.batch_size = args.num_envs * args.num_steps
    if args.norm_adv and args.batch_size < 2:
        raise ValueError("advantage normalization requires at least two samples")
    if not args.cuda:
        raise ValueError("the shared PPO trainer requires CUDA")
    return args


def make_training_env(args, run_name):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(
        args.env_id, args.num_envs, backend=backend,
        num_threads=min(args.env_threads, args.num_envs),
        capture_video=args.capture_video, run_name=run_name,
    )


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=args.torch_deterministic,
                      matmul_precision="highest", allow_tf32=False)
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
        wandb.init(project=args.wandb_project_name, entity=args.wandb_entity,
                   sync_tensorboard=True, config=vars(args), name=run_name,
                   monitor_gym=True, save_code=True)
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        writer.add_text("policy", "Beta: alpha,beta=1+softplus(head); FP32; native-action storage; host actor mirror")
        writer.add_text("architecture", "residual SiTU-GLU; unit-L2 matrices and residual directions; sqrt(width) branch/readout scale; learned output gains; no learned mixing; retro-write plastic sites")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        plastic_parameters = tuple(agent.actor.sites.parameters())
        actor_parameters = tuple(parameter for name, parameter in agent.actor.named_parameters()
                                 if not name.startswith("sites."))
        critic_parameters = tuple(agent.critic.parameters())
        sites = args.plastic_sites
        value_model = agent.get_value

        def rollout_statistics(observations, native, features, pending, delay, fast):
            """Old values and log-probabilities for a whole uploaded rollout in one forward.

            Also the same actions' log-probabilities with the fast weights frozen
            at the rollout's start (`carry`) and removed (`slow`), each site's
            write statistics, and its total write.
            """
            distribution, collected = agent.stream_distribution(
                observations, features, pending, delay, fast, write=True, stats=True)
            carry = agent.stream_distribution(observations, features, pending, delay, fast, write=False)
            slow = agent.stream_distribution(observations, features, pending, delay, None, write=False)
            return (
                agent.get_value(observations).squeeze(-1),
                agent.action_logprob(distribution, native),
                agent.action_logprob(carry, native),
                agent.action_logprob(slow, native),
                {name: summary for name, (summary, _) in collected.items()},
                {name: written for name, (_, written) in collected.items()},
            )

        def loss_model(observations, native, old_logprobs, advantages, returns, old_values,
                       features, pending, delay, fast):
            return ppo_loss(agent, observations, native, old_logprobs, advantages, returns, old_values,
                            features, pending, delay, fast, args)

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            # Batched final-observation counts vary; avoid fixed-shape graph recaptures.
            value_model = torch.compile(value_model, fullgraph=True, dynamic=True,
                                        options={"triton.cudagraphs": False})
            # The batched triangular solve allocates its own workspace, which a
            # captured CUDA graph would replay stale; only the control keeps one.
            loss_model = (graph_compile(loss_model) if sites else
                          torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False))
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        obs_shape = envs.single_observation_space.shape
        # The rollout never touches the GPU: act from an FP32 host mirror of the
        # actor, stage everything in pinned memory, upload once per rollout.
        host_actor = PlasticHostMirror(agent.actor, args.num_envs, agent.action_dim)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations, plastic=True):
            native, action = sample_actions(host_actor(observations, plastic), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(args.num_steps, args.num_envs, obs_shape, device,
                                   non_blocking=args.non_blocking_transfers,
                                   fields={"observations": obs_shape, "native_actions": (agent.action_dim,)})
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        update_metrics = torch.empty((args.update_epochs, 6), device=device)
        grad_norms = torch.empty((args.update_epochs, 3), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            # Nothing has been written and the outcome heads are zero, so the
            # sites contribute exactly zero here and stay untouched.
            return act(observations, plastic=False)[1]

        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm,
                                    act_fn=warmup_action, horizon=horizon,
                                    phase_offsets=phases, seed=args.seed)
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                optimizer.param_groups[0]["lr"] = (1.0 - (iteration - 1.0) / args.num_iterations) * args.learning_rate
            if args.fold_interval and iteration > 1 and (iteration - 1) % args.fold_interval == 0:
                host_actor.fold()
            bootstraps.reset()
            host_actor.refresh()
            host_actor.begin_rollout()
            fast_start = {name: host_actor.sites[name].fast.copy() for name in sites}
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
                    host_actor.observe(native, reward, terms | truncs)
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
                b_obs = batch.fields["observations"].transpose(0, 1).contiguous()
                b_native = batch.fields["native_actions"].transpose(0, 1).contiguous()
                features, pending, delay = stream_context(
                    batch.fields["native_actions"], batch.rewards, batch.terminations,
                    batch.truncations, args.plastic_window)
                fast = {name: torch.from_numpy(fast_start[name]).to(device) for name in sites}
                host_written = {name: torch.from_numpy(host_actor.sites[name].fast - fast_start[name]).to(device)
                                for name in sites}
                (b_values, b_logprobs, carry_logprobs, slow_logprobs,
                 site_stats, written) = rollout_statistics(b_obs, b_native, features, pending, delay, fast)
                next_obs = transfer.observation(next_obs_np)
                tail_value = value_model(next_obs).flatten()
                truncation_values = bootstraps.resolve(value_model, device)
                advantages, returns = gae_fn(
                    # The CUDA GAE kernel takes contiguous step-major values only.
                    batch.rewards, b_values.T.contiguous(), batch.terminations, batch.truncations,
                    truncation_values, tail_value, args.gamma, args.gae_lambda,
                )
                b_advantages = advantages.T.clone()
                b_returns = returns.T.clone()
                plastic_metrics = {}
                if sites:
                    # First-order return lost by removing the fast weights
                    # (`total`) or by freezing them at the rollout's start (`recent`).
                    for label, logprobs in (("total", slow_logprobs), ("recent", carry_logprobs)):
                        logratio = logprobs - b_logprobs
                        plastic_metrics[f"plastic/gain_{label}"] = (
                            -(b_advantages * (logratio.exp().clamp(max=10.0) - 1.0)).mean())
                        plastic_metrics[f"plastic/kl_{label}"] = (-logratio).mean()
                for name in sites:
                    for label, value in zip(PlasticSite.STATS, site_stats[name]):
                        plastic_metrics[f"plastic/{name}/{label}"] = value
                    write_norm = torch.linalg.matrix_norm(written[name])
                    plastic_metrics[f"plastic/{name}/write_norm"] = write_norm.mean()
                    plastic_metrics[f"plastic/{name}/fast_norm"] = torch.linalg.matrix_norm(fast[name]).mean()
                    plastic_metrics[f"plastic/{name}/slow_norm"] = torch.linalg.matrix_norm(agent.actor.sites[name].slow)
                    # The host ran the recursion and the device solved the system.
                    plastic_metrics[f"plastic/{name}/host_write_error"] = (
                        torch.linalg.matrix_norm(host_written[name] - written[name]).mean()
                        / write_norm.mean().clamp_min(1e-12))
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    if args.compile:
                        torch.compiler.cudagraph_mark_step_begin()
                    loss, metrics = loss_model(
                        b_obs, b_native, b_logprobs, b_advantages, b_returns, b_values,
                        features, pending, delay, fast,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                    grad_norms[updates, 1] = nn.utils.clip_grad_norm_(critic_parameters, args.max_grad_norm, foreach=True)
                    if sites:
                        grad_norms[updates, 2] = nn.utils.clip_grad_norm_(plastic_parameters, args.max_grad_norm, foreach=True)
                    optimizer.step()
                    normalize_matrices()
                    update_metrics[updates].copy_(metrics)
                    updates += 1
                    # Preserve last-step KL, checked after a complete epoch.
                    # This optional control-flow synchronization is intentional.
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            last = update_metrics[updates - 1]
            named = {
                "losses/policy_loss": last[0], "losses/value_loss": last[1],
                "losses/entropy": last[2], "losses/old_approx_kl": last[3],
                "losses/approx_kl": last[4], "losses/clipfrac": update_metrics[:updates, 5].mean(),
                # Zero up to rounding when the loss replays the rollout's own writes.
                "losses/first_old_approx_kl": update_metrics[0, 3],
                "losses/explained_variance": explained_variance(b_values, b_returns),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                **plastic_metrics,
            }
            if sites:
                named["grad/plastic_preclip_norm"] = grad_norms[:updates, 2].mean()
            logged = gather_metrics(named)
            if any(not np.isfinite(value) for name, value in logged.items()
                   if name != "losses/explained_variance"):
                raise FloatingPointError("nonfinite PPO learner metrics")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
            interval_start, interval_step = time.perf_counter(), global_step

        transfer.close()
        envs.close()
        if args.save_model:
            model_path = f"runs/{run_name}/{args.exp_name}.pt"
            torch.save({
                "agent": agent.state_dict(),
                "fast": {name: torch.from_numpy(host_actor.sites[name].fast) for name in sites},
            }, model_path)
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
