# Retro-Write v2: writes at current weights, and resolvers that read their commits.
#
# Attention routes information from earlier states to later ones. Here later states
# route *targets* back to earlier commitments, and each delivery is a weight write.
# Each plastic site keeps a slow matrix P (in theta) and a per-env fast matrix W.
# At every step t, with the site's unit input c_t:
#   resolve  q_t = query(c_t) attends over the last `window` commits of this episode
#            (plus a null slot) and reads them: their pooled context v_t, the action
#            taken there, and the reward collected since. o_t = outcome([c_t, read]).
#   write    W += m_t (o_t - (P + W) v^_t) v^_t^T, with v^_t = v_t / |v_t| and
#            m_t = sum_s a_ts eta_s <= 1          (rank-one, no backward pass)
#   use      p_t = (P + W) c_t is added to the site's output, so it conditions action
#   commit   key_t, eta_t = heads(c_t); the action joins the commit once sampled
# Inner loss (prediction against outcome) moves only W. The PPO loss moves only theta,
# heads included, and its gradient crosses every write of the rollout: the predictions
# read at resolution solve a unit lower-triangular system, so the whole stream is
# recomputed in parallel, exactly.
#
# Changes from v1:
# - v1's error used the prediction stored at commit time. With neighbouring contexts
#   nearly parallel that is a delayed feedback loop, close to its stability limit at
#   initialization. Reading the prediction at resolution makes each write a normalized
#   LMS step of size m_t <= 1, which contracts.
# - v1's outcome saw only the last action and reward, so it could express one-step
#   credit at most. The resolver now reads the matched commit's action and the reward
#   since, the inputs of an n-step improvement rule.
# - `--fast-life rollout` resets W every rollout, so the PPO gradient sees every write
#   that acts; `--fold-interval` consolidates W into P. `--no-plastic-write` keeps P
#   alone, the control for its extra linear path.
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
    fast_life: str = "lifetime"
    """`lifetime` keeps each env's fast weights across rollouts; `rollout` resets them every rollout"""
    plastic_write: bool = True
    """if off nothing is written: the sites reduce to their slow matrices"""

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
    `(E, resolver, commit)`. Resolver r pools its attended commits into the unit
    context v^_r and writes there with gain m_r, against the prediction y_r that
    the weights give at v^_r just before the write. The heads read only the
    site's input, so the recursion
        y_r = (P + W_0) v^_r + sum_{j < r} m_j (v^_j . v^_r) (o_j - y_j)
    is a unit lower-triangular system in y, solved here for all steps at once,
    and p_t = (P + W_0) c_t + sum_{j <= t} m_j (v^_j . c_t) (o_j - y_j) follows.
    `PlasticSiteHost` runs the recursion.
    """

    STATS = ("rate", "routed_mass", "gain", "delay", "prediction_rms", "outcome_rms",
             "error_rms", "write_path", "context_overlap")

    def __init__(self, in_dim, out_dim, action_dim, key_dim, window):
        super().__init__()
        self.slow = nn.Parameter(torch.zeros(out_dim, in_dim))
        self.key = layer_init(nn.Linear(in_dim, key_dim, bias=False), std=1.0)
        self.query = layer_init(nn.Linear(in_dim, key_dim), std=1.0)
        self.rate = layer_init(nn.Linear(in_dim, 1), std=0.01, bias_const=RATE_BIAS)
        self.outcome = nn.Sequential(
            layer_init(nn.Linear(2 * in_dim + action_dim + 1, 64)), nn.SiLU(),
            layer_init(nn.Linear(64, out_dim), std=0.0),
        )
        self.delay_bias = nn.Parameter(torch.zeros(window))

    def forward(self, context, actions, collected, pending, delay, fast, *, write, stats=False):
        """Predictions `(E, T, out)`; with `stats`, also `STATS` and the rollout's total write.

        `actions` are each step's own, in [-1, 1], and `collected` the reward
        received before each step. `fast` is the rollout's starting W,
        `(E, out, D)`, or None for no fast weights. With `write` off W stays
        there: the frozen-weights counterfactual.
        """
        weights = self.slow if fast is None else self.slow + fast
        base = context @ weights.mT
        if not write:
            return base
        logits = self.query(context) @ self.key(context).mT + self.delay_bias[delay]
        logits = logits.masked_fill(~pending, float("-inf"))
        null = logits.new_zeros(logits.shape[:-1] + (1,))
        attention = torch.cat((logits, null), dim=-1).softmax(dim=-1)[..., :-1]
        mass = attention.sum(-1, keepdim=True)
        pooled = attention @ context
        reward_since = mass * collected[..., None] - attention @ collected[..., None]
        outcome = self.outcome(torch.cat((context, pooled, attention @ actions, reward_since), dim=-1))
        gain = attention @ torch.sigmoid(self.rate(context))
        address = F.normalize(pooled, p=2, dim=-1)
        system = (address @ address.mT) * gain.mT
        target = address @ weights.mT + system.tril(-1) @ outcome
        resolved = torch.linalg.solve_triangular(system, target, upper=False, unitriangular=True)
        error = gain * (outcome - resolved)
        prediction = base + (context @ address.mT).tril() @ error
        if not stats:
            return prediction
        total_gain = gain.sum().clamp_min(1e-12)
        summary = torch.stack((
            torch.sigmoid(self.rate(context)).mean(),
            mass.mean(),
            gain.mean(),
            (attention * (delay + 1)).sum() / attention.sum().clamp_min(1e-12),
            prediction.square().mean().sqrt(),
            outcome.square().mean().sqrt(),
            ((gain * (outcome - resolved).square()).sum() / (total_gain * outcome.shape[-1])).sqrt(),
            torch.linalg.vector_norm(error, dim=-1).sum(-1).mean(),
            (context[:, 1:] * context[:, :-1]).sum(-1).mean(),
        ))
        return prediction, summary, error.mT @ address


class PlasticActor(ResidualMLP):
    """The control actor with plastic sites beside its second stage and its head."""

    def __init__(self, observation_dim, output_dim, output_std, sites, action_dim, key_dim, window):
        super().__init__(observation_dim, output_dim, output_std)
        out_dims = {"second": 64, "head": output_dim}
        self.sites = nn.ModuleDict({
            name: PlasticSite(64, out_dims[name], action_dim, key_dim, window) for name in sites
        })

    def stream(self, x, actions, collected, pending, delay, fast, *, write, stats=False):
        """Logits for whole env streams `(E, T, obs)`; `fast` maps site name to W_0, or is None."""
        gathered = {}

        def plastic(name, context):
            if name not in self.sites:
                return 0.0
            out = self.sites[name](context, actions, collected, pending, delay,
                                   None if fast is None else fast[name], write=write, stats=stats)
            if stats:
                out, *gathered[name] = out
            return out

        h = F.normalize(self.first(x), p=2, dim=-1)
        branch = F.normalize(self.second(8.0 * h) + plastic("second", h), p=2, dim=-1)
        direction = F.normalize(h + branch, p=2, dim=-1)
        logits = self.readout_gain * self.head(8.0 * direction) + plastic("head", direction)
        return (logits, gathered) if stats else logits


def stream_context(native_actions, rewards, terminations, truncations, window):
    """What the resolvers of one uploaded rollout read, env-major, and the pending mask.

    `actions` are each step's own, mapped to [-1, 1]. `collected[e, t]` is the
    reward received before step t since the episode's first step in this
    rollout, which keeps the differences a resolver takes of it exact. `pending[e, r, s]` says whether step r may
    resolve the commit of step s: it must be the same episode, one to `window`
    steps later. `delay` holds that step count minus one, the index into a
    site's delay bias.
    """
    num_steps = rewards.shape[0]
    done = torch.maximum(terminations, truncations).bool()
    start = torch.cat((torch.ones_like(done[:1]), done[:-1]))
    steps = torch.arange(num_steps, device=rewards.device)
    before = rewards.double().cumsum(0) - rewards
    first = torch.where(start, steps[:, None], 0).cummax(0).values
    collected = (before - before.gather(0, first)).float().T
    episode = start.cumsum(0).T
    delay = steps[:, None] - steps[None, :] - 1
    pending = ((delay >= 0) & (delay < window)) & (episode[:, :, None] == episode[:, None, :])
    return (2.0 * native_actions - 1.0).transpose(0, 1), collected, pending, delay.clamp(0, window - 1)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class PlasticSiteHost:
    """`PlasticSite`'s recursion, one step at a time, holding each env's fast weights.

    `fast` is the site's state across steps and the source of truth; the device
    recomputes each rollout from a snapshot of it.
    """

    def __init__(self, site, num_envs, action_dim):
        self.site = site
        out_dim, in_dim = site.slow.shape
        self.window = site.delay_bias.numel()
        self.fast = np.zeros((num_envs, out_dim, in_dim), dtype=np.float32)
        self.keys = np.zeros((num_envs, self.window, site.key.out_features), dtype=np.float32)
        self.contexts = np.zeros((num_envs, self.window, in_dim), dtype=np.float32)
        self.actions = np.zeros((num_envs, self.window, action_dim), dtype=np.float32)
        self.collected = np.zeros((num_envs, self.window), dtype=np.float32)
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

    def step(self, context, collected, write):
        """Resolve pending commits against this step, then predict and commit it."""
        if write:
            query = context @ self.query_weight.T + self.query_bias
            # Slot j holds the commit made (cursor - j) steps ago, modulo the window.
            logits = np.matmul(self.keys, query[:, :, None])[..., 0]
            logits += self.delay_bias[(self.cursor - 1 - self._slots) % self.window]
            logits[~self.pending] = -np.inf
            peak = np.maximum(logits.max(axis=1, keepdims=True), 0.0)
            attention = np.exp(logits - peak)
            attention /= attention.sum(axis=1, keepdims=True) + np.exp(-peak)
            read = attention[:, None, :]
            pooled = np.matmul(read, self.contexts)[:, 0]
            reward_since = (attention * (collected[:, None] - self.collected)).sum(axis=1, keepdims=True)
            resolver = np.concatenate((context, pooled, np.matmul(read, self.actions)[:, 0], reward_since), axis=1)
            hidden = resolver @ self.hidden_weight.T + self.hidden_bias
            hidden *= _sigmoid(hidden)
            outcome = hidden @ self.outcome_weight.T + self.outcome_bias
            gain = (attention * self.rates).sum(axis=1, keepdims=True)
            address = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), np.float32(1e-12))
            resolved = np.matmul(self.fast + self.slow, address[:, :, None])[..., 0]
            self.fast += (gain * (outcome - resolved))[:, :, None] * address[:, None, :]
        prediction = np.matmul(self.fast + self.slow, context[:, :, None])[..., 0]
        slot = self.cursor
        self.keys[:, slot] = context @ self.key_weight.T
        self.contexts[:, slot] = context
        self.collected[:, slot] = collected
        self.rates[:, slot] = _sigmoid(context @ self.rate_weight + self.rate_bias)
        self.pending[:, slot] = True
        self.cursor = (slot + 1) % self.window
        return prediction

    def record_action(self, actions):
        """Complete the newest commit with the action sampled at it."""
        self.actions[:, self.cursor - 1] = actions


class PlasticHostMirror:
    """Compose fused FP32 stage mirrors with the plastic sites' host recursion.

    Stage outputs are permanent buffers; copy the first before calling the
    second, and add into our own permanent buffer before evaluating the head.
    """

    def __init__(self, actor, num_envs, action_dim, write):
        self.first = make_host_mirror(actor.first, num_envs)
        self.second = make_host_mirror(actor.second, num_envs)
        self.head = make_host_mirror(actor.head, num_envs)
        self.sites = {name: PlasticSiteHost(site, num_envs, action_dim) for name, site in actor.sites.items()}
        self.hidden = np.empty((num_envs, 64), dtype=np.float32)
        self.branch = np.empty_like(self.hidden)
        self.squared = np.empty_like(self.hidden)
        self.norm = np.empty((num_envs, 1), dtype=np.float32)
        self.collected = np.zeros(num_envs, dtype=np.float32)
        self.action = np.empty((num_envs, action_dim), dtype=np.float32)
        self.write = write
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

    def begin_rollout(self, reset_fast):
        """Drop pending commits: the device recomputes each rollout on its own."""
        self.collected[:] = 0.0
        for site in self.sites.values():
            site.pending[:] = False
            if reset_fast:
                site.fast[:] = 0.0

    def observe(self, native_actions, rewards, dones):
        """Record the transition later resolvers read; episodes end pending commits."""
        np.multiply(native_actions, np.float32(2.0), out=self.action)
        self.action -= np.float32(1.0)
        self.collected += rewards
        self.collected[dones] = 0.0
        for site in self.sites.values():
            site.record_action(self.action)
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
            self.branch += sites["second"].step(self.hidden, self.collected, self.write)
        self._normalize(self.branch)
        np.add(self.hidden, self.branch, out=self.hidden)
        self._normalize(self.hidden)
        shift = sites["head"].step(self.hidden, self.collected, self.write) if "head" in sites else None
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
            self.action_dim, args.plastic_key_dim, args.plastic_window,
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

    def stream_distribution(self, x, actions, collected, pending, delay, fast, *, write, stats=False):
        out = self.actor.stream(x, actions, collected, pending, delay, fast, write=write, stats=stats)
        logits, collected = out if stats else (out, None)
        alpha, beta = (F.softplus(logits) + 1.0).chunk(2, dim=-1)
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution, collected) if stats else distribution

    def action_logprob(self, distribution, native_action):
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)


def ppo_loss(agent, observations, native_actions, old_logprobs, advantages, returns, old_values,
             actions, collected, pending, delay, fast, args):
    """Pure clipped PPO loss over whole env streams; the gradient crosses every write."""
    distribution = agent.stream_distribution(
        observations, actions, collected, pending, delay, fast, write=args.plastic_write)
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
    if args.fast_life not in {"lifetime", "rollout"}:
        raise ValueError("fast_life must be `lifetime` or `rollout`")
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
        # The slow matrices clip apart from the heads that route writes, so
        # they keep the same budget when nothing is written.
        slow_parameters = tuple(site.slow for site in agent.actor.sites.values())
        plastic_parameters = tuple(parameter for name, parameter in agent.actor.sites.named_parameters()
                                   if not name.endswith(".slow"))
        actor_parameters = tuple(parameter for name, parameter in agent.actor.named_parameters()
                                 if not name.startswith("sites."))
        critic_parameters = tuple(agent.critic.parameters())
        sites = args.plastic_sites
        value_model = agent.get_value

        def rollout_statistics(observations, native, actions, collected, pending, delay, fast):
            """Old values and log-probabilities for a whole uploaded rollout in one forward.

            Also the same actions' log-probabilities with the fast weights frozen
            at the rollout's start (`carry`) and removed (`slow`), each site's
            write statistics, and its total write.
            """
            context = (observations, actions, collected, pending, delay)
            if args.plastic_write:
                distribution, gathered = agent.stream_distribution(*context, fast, write=True, stats=True)
            else:
                distribution, gathered = agent.stream_distribution(*context, fast, write=False), {}
            carry = agent.stream_distribution(*context, fast, write=False)
            slow = agent.stream_distribution(*context, None, write=False)
            return (
                agent.get_value(observations).squeeze(-1),
                agent.action_logprob(distribution, native),
                agent.action_logprob(carry, native),
                agent.action_logprob(slow, native),
                torch.cat((distribution.concentration1, distribution.concentration0), dim=-1),
                {name: summary for name, (summary, _) in gathered.items()},
                {name: written for name, (_, written) in gathered.items()},
            )

        def loss_model(observations, native, old_logprobs, advantages, returns, old_values,
                       actions, collected, pending, delay, fast):
            return ppo_loss(agent, observations, native, old_logprobs, advantages, returns, old_values,
                            actions, collected, pending, delay, fast, args)

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            # Batched final-observation counts vary; avoid fixed-shape graph recaptures.
            value_model = torch.compile(value_model, fullgraph=True, dynamic=True,
                                        options={"triton.cudagraphs": False})
            # The batched triangular solve allocates its own workspace, which a
            # captured CUDA graph would replay stale; the plastic loss goes without one.
            loss_model = (graph_compile(loss_model) if sites else
                          torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False))
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        obs_shape = envs.single_observation_space.shape
        # The rollout never touches the GPU: act from an FP32 host mirror of the
        # actor, stage everything in pinned memory, upload once per rollout.
        host_actor = PlasticHostMirror(agent.actor, args.num_envs, agent.action_dim, args.plastic_write)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations, plastic=True):
            logits = host_actor(observations, plastic)
            native, action = sample_actions(logits, sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape), logits

        transfer = RolloutTransfer(args.num_steps, args.num_envs, obs_shape, device,
                                   non_blocking=args.non_blocking_transfers,
                                   fields={"observations": obs_shape, "native_actions": (agent.action_dim,),
                                           "logits": (2 * agent.action_dim,)})
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        update_metrics = torch.empty((args.update_epochs, 6), device=device)
        grad_norms = torch.empty((args.update_epochs, 4), device=device)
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
            host_actor.begin_rollout(reset_fast=args.fast_life == "rollout")
            fast_start = {name: host_actor.sites[name].fast.copy() for name in sites}
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native, host_action, host_logits = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    transfer.push(step, reward, terms, truncs, observations=obs_step, native_actions=native,
                                  logits=host_logits)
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
                actions, collected, pending, delay = stream_context(
                    batch.fields["native_actions"], batch.rewards, batch.terminations,
                    batch.truncations, args.plastic_window)
                fast = {name: torch.from_numpy(fast_start[name]).to(device) for name in sites}
                host_written = {name: torch.from_numpy(host_actor.sites[name].fast - fast_start[name]).to(device)
                                for name in sites}
                (b_values, b_logprobs, carry_logprobs, slow_logprobs, concentrations,
                 site_stats, written) = rollout_statistics(
                    b_obs, b_native, actions, collected, pending, delay, fast)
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
                    # The host acted; the device recomputed the rollout it trains on.
                    host_concentrations = F.softplus(batch.fields["logits"].transpose(0, 1)) + 1.0
                    plastic_metrics["plastic/host_policy_error"] = (
                        (host_concentrations - concentrations).abs().max())
                    # First-order return lost by removing the fast weights
                    # (`total`) or by freezing them at the rollout's start (`recent`).
                    for label, logprobs in (("total", slow_logprobs), ("recent", carry_logprobs)):
                        logratio = logprobs - b_logprobs
                        plastic_metrics[f"plastic/gain_{label}"] = (
                            -(b_advantages * (logratio.exp().clamp(max=10.0) - 1.0)).mean())
                        plastic_metrics[f"plastic/kl_{label}"] = (-logratio).mean()
                for name in site_stats:
                    for label, value in zip(PlasticSite.STATS, site_stats[name]):
                        plastic_metrics[f"plastic/{name}/{label}"] = value
                    write_norm = torch.linalg.matrix_norm(written[name])
                    plastic_metrics[f"plastic/{name}/write_norm"] = write_norm.mean()
                    plastic_metrics[f"plastic/{name}/fast_norm"] = torch.linalg.matrix_norm(fast[name]).mean()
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
                        actions, collected, pending, delay, fast,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                    grad_norms[updates, 1] = nn.utils.clip_grad_norm_(critic_parameters, args.max_grad_norm, foreach=True)
                    if sites:
                        grad_norms[updates, 2] = nn.utils.clip_grad_norm_(plastic_parameters, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 3] = nn.utils.clip_grad_norm_(slow_parameters, args.max_grad_norm, foreach=True)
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
                **{f"plastic/{name}/slow_norm": torch.linalg.matrix_norm(agent.actor.sites[name].slow)
                   for name in sites},
            }
            if sites:
                named["grad/plastic_preclip_norm"] = grad_norms[:updates, 2].mean()
                named["grad/slow_preclip_norm"] = grad_norms[:updates, 3].mean()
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
