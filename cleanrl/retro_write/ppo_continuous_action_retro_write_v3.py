# Retro-Write v3: later steps send credit back, and the write is a policy-gradient step.
#
# Attention routes information from earlier states to later ones. Here later states
# route *credit* back to earlier commitments, and each delivery is a weight write into
# a per-env fast matrix W beside the actor's head, which restarts every rollout.
# At every step t, with the head's unit input c_t:
#   resolve  each commit s of the last `window` steps of this episode receives the
#            advantage collected since, A_ts = sum_k gamma^k r_{s+k} + gamma^(t-s) V_t - V_s,
#            with trace weight a_ts = (1 - e^-kappa) e^(-kappa (t - s - 1))
#   write    W += a_ts eta_s A_ts d_s c_s^T             (no backward pass)
#   use      p_t = (P + W) c_t is added to the logits
#   commit   eta_t = rate(c_t) and, once the action is sampled, d_t = B(c_t) psi_t,
#            where psi_t = [z_t, z_t^2 - 1] and z_t is the action's standardized deviation
# The PPO loss moves theta = (P, B, eta, kappa) and its gradient crosses every write:
# nothing a commit holds depends on the site's own predictions, so the whole stream is
# one masked matrix product. The replay is exact at the theta that acted. psi is held
# as data, so the gradient omits how theta would move the deviations themselves, an
# error that grows with the size of the writes.
#
# Truncation of the design: an episode's last step sends no credit, so a terminal
# reward never reaches the commits before it.
#
# Changes from v2, and why:
# - v2's outcome head read the resolver's own context, so it could act as a second
#   policy head that W copied at a lag, with no credit involved (outcomes of 25-35 in
#   logit units, uniform routing). Here a write is a step d_s scaled by credit: no
#   deviation or no advantage, no write.
# - The read was the mean action and reward over a uniform window. It is now each
#   commit's own deviation times its own n-step advantage from the critic, the terms
#   of a policy gradient. Routing is one learned decay; attention comes back only if
#   this shows gain.
# - Writes moved the policy 4-5 nats per rollout against PPO's 0.02. The loss charges
#   KL(written || slow) above `--plastic-kl-budget`, and W never outlives a rollout.
#   `--plastic-fold` adds the env-mean W to P before the update, inside PPO's clip.
# - `--plastic-shuffle-credit` hands each env another env's advantages: the control
#   that says whether a gain comes from credit.
#
# Hypothesis: with credit as the only input, theta learns a within-rollout improvement
# rule whose first-order gain (`plastic/gain`) is positive at PPO's own KL scale.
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
RATE_BIAS = -2.0
DEVIATION_LIMIT = 4.0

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
    plastic: bool = True
    """if off there is no plastic site: the control"""
    plastic_write: bool = True
    """if off nothing is written: the site reduces to its slow matrix"""
    plastic_window: int = 32
    """steps a commit stays pending, the longest delay credit travels"""
    plastic_decay: float = 0.9
    """initial trace weight ratio between consecutive delays"""
    plastic_kl_budget: float = 0.03
    """mean KL(written || slow) per step the writes may spend before the loss charges them"""
    plastic_kl_coef: float = 1.0
    """price of KL(written || slow) above the budget"""
    plastic_fold: bool = False
    """add the env-mean fast weights to the slow matrix after each rollout, before its update"""
    plastic_shuffle_credit: bool = False
    """each env receives another env's advantages: the control for whether credit matters"""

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


class CreditSite(nn.Module):
    """The head's reverse channel: commits, the credit later steps send them, and the writes.

    Tensors are env-major: contexts `(E, T, D)`, unit-norm, and pair matrices
    `(E, resolver, commit)`. Step s commits the direction d_s = B(c_s) psi_s.
    Resolver r sends it the advantage A_rs with trace weight a_rs, and writes
    `a_rs eta_s A_rs d_s c_s^T`. A commit holds nothing that depends on the
    site's predictions, so
        p_t = P c_t + sum_{s < t} (c_s . c_t) eta_s (sum_{r <= t} a_rs A_rs) d_s
    for all steps at once. `CreditSiteHost` runs the recursion.
    """

    STATS = ("rate", "routed_mass", "delay", "direction_rms", "credit_rms", "shift_rms")

    def __init__(self, in_dim, out_dim, feature_dim, window, decay):
        super().__init__()
        self.window = window
        self.slow = nn.Parameter(torch.zeros(out_dim, in_dim))
        self.rate = layer_init(nn.Linear(in_dim, 1), std=0.01, bias_const=RATE_BIAS)
        # B(c) = step + step_context(c). Both start at zero, so update 0 is the control.
        self.step = nn.Parameter(torch.zeros(out_dim, feature_dim))
        self.step_context = layer_init(nn.Linear(in_dim, out_dim * feature_dim, bias=False), std=0.0)
        # kappa = softplus(decay): consecutive delays weigh exp(-kappa) apart.
        self.decay = nn.Parameter(torch.tensor(-math.log(decay)).expm1().log())

    def directions(self, context, psi):
        maps = self.step + self.step_context(context).unflatten(-1, self.step.shape)
        return (maps @ psi[..., None]).squeeze(-1)

    def forward(self, context, psi, advantage, pending, delay, *, stats=False):
        """What the writes add to the predictions, `(E, T, out)`; with `stats`, also `STATS` and the final W."""
        kappa = F.softplus(self.decay)
        # A geometric trace over delays, the same for every commit however many are pending.
        attention = torch.where(pending, -torch.expm1(-kappa) * torch.exp(-kappa * delay), 0.0)
        rate = torch.sigmoid(self.rate(context)).squeeze(-1)
        # `attention` is zero unless commit < resolver, so the running sum over
        # resolvers is what each commit has received by each step.
        credit = (attention * advantage).cumsum(dim=1) * rate[:, None, :]
        direction = self.directions(context, psi)
        shift = ((context @ context.mT) * credit) @ direction
        if not stats:
            return shift
        summary = torch.stack((
            rate.mean(),
            attention.sum(-1).mean(),
            (attention * (delay + 1)).sum() / attention.sum().clamp_min(1e-12),
            direction.square().mean().sqrt(),
            credit[:, -1].square().mean().sqrt(),
            shift.square().mean().sqrt(),
        ))
        return shift, summary, (credit[:, -1, :, None] * direction).mT @ context


class CreditActor(ResidualMLP):
    """The control actor with a credit site beside its head."""

    def __init__(self, observation_dim, output_dim, output_std, plastic, feature_dim, window, decay):
        super().__init__(observation_dim, output_dim, output_std)
        self.site = CreditSite(64, output_dim, feature_dim, window, decay) if plastic else None

    def stream(self, x, psi, advantage, pending, delay, *, write, stats=False):
        """Logits without and with the writes for whole env streams `(E, T, obs)`.

        They are the same tensor when nothing is written. With `stats`, also the
        site's `STATS` and final W, or None for both.
        """
        h = F.normalize(self.first(x), p=2, dim=-1)
        branch = F.normalize(self.second(8.0 * h), p=2, dim=-1)
        direction = F.normalize(h + branch, p=2, dim=-1)
        slow = written = self.readout_gain * self.head(8.0 * direction)
        gathered = (None, None)
        if self.site is not None:
            slow = written = slow + direction @ self.site.slow.mT
            if write:
                shift = self.site(direction, psi, advantage, pending, delay, stats=stats)
                if stats:
                    shift, *gathered = shift
                written = slow + shift
        return (slow, written, *gathered) if stats else (slow, written)


def deviation_features(logits, native_actions):
    """psi = [z, z^2 - 1], z the clipped standardized deviation of actions in [0, 1] under Beta `logits`."""
    alpha, beta = (F.softplus(logits) + 1.0).chunk(2, dim=-1)
    total = alpha + beta
    mean = alpha / total
    # A skewed Beta's far tail would otherwise write a hundred times a typical step.
    z = ((native_actions - mean) / (mean * (1.0 - mean) / (total + 1.0)).sqrt()).clamp(-DEVIATION_LIMIT, DEVIATION_LIMIT)
    return torch.cat((z, z * z - 1.0), dim=-1)


def stream_context(native_actions, logits, rewards, values, terminations, truncations, window, gamma, shuffle):
    """What the commits of one uploaded rollout hold and receive, env-major, and the pending mask.

    `psi` are each step's deviation features under the logits it was sampled
    from. `advantage[e, r, s]` is what step r sends the commit of step s: the
    discounted reward between them plus `gamma^(r-s) V_r - V_s`, zero unless
    `pending[e, r, s]`, which needs the same episode and one to `window` steps
    between them. `delay` holds that step count minus one. `rewards` and the
    flags are step-major, `values` env-major. With `shuffle`, each env's
    advantages are the previous env's.
    """
    num_steps = rewards.shape[0]
    done = torch.maximum(terminations, truncations).bool()
    start = torch.cat((torch.ones_like(done[:1]), done[:-1]))
    episode = start.cumsum(0).T
    steps = torch.arange(num_steps, device=rewards.device)
    delay = steps[:, None] - steps[None, :] - 1
    pending = ((delay >= 0) & (delay < window)) & (episode[:, :, None] == episode[:, None, :])
    delay = delay.clamp(0, window - 1)
    # band[e, t, d]: the n-step advantage of the commit d + 1 steps before t.
    padded = F.pad(rewards.T, (window, 0))
    earlier = F.pad(values, (window, 0))
    band, collected = [], torch.zeros_like(values)
    for d in range(window):
        collected = padded[:, window - d - 1:window - d - 1 + num_steps] + gamma * collected
        band.append(collected + gamma ** (d + 1) * values - earlier[:, window - d - 1:window - d - 1 + num_steps])
    advantage = torch.stack(band, dim=-1).gather(2, delay.expand(pending.shape)) * pending
    if shuffle:
        advantage = advantage.roll(1, dims=0)
    psi = deviation_features(logits, native_actions).transpose(0, 1)
    return psi, advantage, pending, delay


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.logaddexp(np.float32(0.0), x)


class CreditSiteHost:
    """`CreditSite`'s recursion, one step at a time, holding each env's fast weights."""

    def __init__(self, site, num_envs, gamma, shuffle):
        self.site = site
        out_dim, in_dim = site.slow.shape
        self.window, self.gamma, self.shuffle = site.window, np.float32(gamma), shuffle
        self.fast = np.zeros((num_envs, out_dim, in_dim), dtype=np.float32)
        self.contexts = np.zeros((num_envs, self.window, in_dim), dtype=np.float32)
        self.directions = np.zeros((num_envs, self.window, out_dim), dtype=np.float32)
        self.rates = np.zeros((num_envs, self.window), dtype=np.float32)
        self.values = np.zeros((num_envs, self.window), dtype=np.float32)
        self.collected = np.zeros((num_envs, self.window), dtype=np.float32)
        self.discount = np.ones((num_envs, self.window), dtype=np.float32)
        self.pending = np.zeros((num_envs, self.window), dtype=bool)
        self.cursor = 0
        self._slots = np.arange(self.window)
        self.refresh()

    def refresh(self):
        site = self.site

        def host(tensor):
            return tensor.detach().cpu().numpy().astype(np.float32, copy=True)

        self.slow = host(site.slow)
        self.rate_weight, self.rate_bias = host(site.rate.weight)[0], host(site.rate.bias)
        self.step_weight, self.step_context = host(site.step), host(site.step_context.weight)
        self.kappa = _softplus(host(site.decay))

    def step(self, context, value, write):
        """Send this step's credit to the pending commits, then predict and commit it."""
        if write:
            advantage = np.where(self.pending, self.collected + self.discount * value[:, None] - self.values, 0.0)
            if self.shuffle:
                advantage = np.roll(advantage, 1, axis=0)
            # Slot j holds the commit made (cursor - j) steps ago, modulo the window.
            trace = -np.expm1(-self.kappa) * np.exp(-self.kappa * ((self.cursor - 1 - self._slots) % self.window))
            credit = np.where(self.pending, trace * advantage * self.rates, 0.0)
            self.fast += np.matmul((credit[:, :, None] * self.directions).transpose(0, 2, 1), self.contexts)
            self.values[:, self.cursor] = value
        prediction = np.matmul(self.fast + self.slow, context[:, :, None])[..., 0]
        slot = self.cursor
        self.contexts[:, slot] = context
        self.rates[:, slot] = _sigmoid(context @ self.rate_weight + self.rate_bias)
        self.collected[:, slot] = 0.0
        self.discount[:, slot] = 1.0
        self.pending[:, slot] = True
        self.cursor = (slot + 1) % self.window
        return prediction

    def observe(self, psi, rewards, dones):
        """Complete the newest commit with its action's features; episodes end pending commits."""
        slot = self.cursor - 1
        context = self.contexts[:, slot]
        maps = self.step_weight + (context @ self.step_context.T).reshape((-1,) + self.step_weight.shape)
        self.directions[:, slot] = np.matmul(maps, psi[:, :, None])[..., 0]
        self.collected += self.discount * rewards[:, None]
        self.discount *= self.gamma
        self.pending[dones] = False


class ResidualHost:
    """Fused FP32 stage mirrors of one `ResidualMLP`.

    Stage outputs are permanent buffers; copy the first before calling the
    second, and add into our own permanent buffer before evaluating the head.
    """

    def __init__(self, trunk, num_envs):
        self.first = make_host_mirror(trunk.first, num_envs)
        self.second = make_host_mirror(trunk.second, num_envs)
        self.head = make_host_mirror(trunk.head, num_envs)
        self.hidden = np.empty((num_envs, 64), dtype=np.float32)
        self.branch = np.empty_like(self.hidden)
        self.squared = np.empty_like(self.hidden)
        self.norm = np.empty((num_envs, 1), dtype=np.float32)
        self.trunk = trunk
        self.readout_gain = np.empty(trunk.readout_gain.numel(), dtype=np.float32)
        self.refresh()

    def refresh(self):
        self.first.refresh()
        self.second.refresh()
        self.head.refresh()
        np.copyto(self.readout_gain, self.trunk.readout_gain.detach().cpu().numpy())

    def _normalize(self, values):
        np.multiply(values, values, out=self.squared)
        np.sum(self.squared, axis=1, keepdims=True, out=self.norm)
        np.sqrt(self.norm, out=self.norm)
        # Match F.normalize's zero-vector definition, including its epsilon.
        np.maximum(self.norm, np.float32(1e-12), out=self.norm)
        np.divide(values, self.norm, out=values)

    def direction(self, observations):
        """The head's unit input, in a permanent buffer that `readout` consumes."""
        np.copyto(self.hidden, self.first(observations))
        self._normalize(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.branch)
        np.copyto(self.branch, self.second(self.branch))
        self._normalize(self.branch)
        np.add(self.hidden, self.branch, out=self.hidden)
        self._normalize(self.hidden)
        return self.hidden

    def readout(self):
        np.multiply(self.hidden, np.float32(8.0), out=self.hidden)
        output = self.head(self.hidden)
        np.multiply(output, self.readout_gain, out=output)
        return output

    def __call__(self, observations):
        self.direction(observations)
        return self.readout()


class CreditHostMirror:
    """The host's actor and critic, with the credit site's recursion between them."""

    def __init__(self, agent, num_envs, write, gamma, shuffle):
        self.actor = ResidualHost(agent.actor, num_envs)
        self.critic = ResidualHost(agent.critic, num_envs)
        self.slow = None if agent.actor.site is None else agent.actor.site.slow
        self.site = None if self.slow is None else CreditSiteHost(agent.actor.site, num_envs, gamma, shuffle)
        self.write = write
        self.action_dim = agent.action_dim

    def refresh(self):
        self.actor.refresh()
        self.critic.refresh()
        if self.site is not None:
            self.site.refresh()

    def begin_rollout(self):
        """Fast weights and pending commits last one rollout, the span the gradient sees."""
        if self.site is not None:
            self.site.pending[:] = False
            self.site.fast[:] = 0.0

    def observe(self, native_actions, logits, rewards, dones):
        """Record the transition: what the newest commit holds and later ones receive."""
        if self.site is None:
            return
        alpha, beta = _softplus(logits[:, :self.action_dim]) + 1.0, _softplus(logits[:, self.action_dim:]) + 1.0
        total = alpha + beta
        mean = alpha / total
        z = np.clip((native_actions - mean) / np.sqrt(mean * (1.0 - mean) / (total + 1.0)),
                    -DEVIATION_LIMIT, DEVIATION_LIMIT)
        self.site.observe(np.concatenate((z, z * z - 1.0), axis=1), rewards, dones)

    @torch.no_grad()
    def fold(self):
        """Add the env-mean fast weights to the slow matrix."""
        self.slow.add_(torch.from_numpy(self.site.fast.mean(axis=0)).to(self.slow.device))

    def __call__(self, observations, plastic=True):
        """Logits for one step. With `plastic` off the site is skipped and keeps its state."""
        context = self.actor.direction(observations)
        shift = None
        if plastic and self.site is not None:
            # The critic's value is what this step sends back; without writes nobody reads it.
            value = self.critic(observations)[:, 0] if self.write else None
            shift = self.site.step(context, value, self.write)
        output = self.actor.readout()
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
        self.actor = CreditActor(
            observation_dim, 2 * self.action_dim, 0.01, args.plastic,
            2 * self.action_dim, args.plastic_window, args.plastic_decay,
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

    def stream_distributions(self, x, psi, advantage, pending, delay, *, write, stats=False):
        """The policy without and with the writes; with `stats`, also the site's summary and final W."""
        slow, written, *gathered = self.actor.stream(x, psi, advantage, pending, delay, write=write, stats=stats)

        def distribution(logits):
            alpha, beta = (F.softplus(logits) + 1.0).chunk(2, dim=-1)
            return Beta(alpha, beta, validate_args=False)

        return (distribution(slow), distribution(written), *gathered)

    def action_logprob(self, distribution, native_action):
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)


def write_drift(slow, written):
    """Mean KL(written || slow) per step, the slow policy held fixed."""
    # Closed form: `kl_divergence` dispatches on types at call time, which does not trace.
    a, b = written.concentration1, written.concentration0
    c, d = slow.concentration1.detach(), slow.concentration0.detach()
    kl = (torch.lgamma(c) + torch.lgamma(d) - torch.lgamma(c + d)
          - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(a + b)
          + (a - c) * torch.digamma(a) + (b - d) * torch.digamma(b)
          + (c - a + d - b) * torch.digamma(a + b))
    return kl.sum(-1).mean()


def ppo_loss(agent, observations, native_actions, old_logprobs, advantages, returns, old_values,
             psi, credit, pending, delay, args):
    """Clipped PPO loss over whole env streams; the gradient crosses every write."""
    writes = args.plastic and args.plastic_write
    slow, distribution = agent.stream_distributions(observations, psi, credit, pending, delay, write=writes)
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
    if writes:
        # The writes act outside PPO's clip on theta's step, so they pay for their own drift.
        loss = loss + args.plastic_kl_coef * F.relu(write_drift(slow, distribution) - args.plastic_kl_budget)
    metrics = torch.stack((pg_loss.detach(), v_loss.detach(), entropy_loss.detach(),
                           old_approx_kl, approx_kl, clipfrac))
    return loss, metrics


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.update_epochs, args.plastic_window) <= 0:
        raise ValueError("environment, rollout, epoch and window sizes must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    if not 0.0 < args.plastic_decay < 1.0:
        raise ValueError("plastic_decay must lie strictly between 0 and 1")
    if min(args.plastic_kl_budget, args.plastic_kl_coef) < 0:
        raise ValueError("plastic_kl_budget and plastic_kl_coef must be nonnegative")
    writes = args.plastic and args.plastic_write
    if (args.plastic_fold or args.plastic_shuffle_credit) and not writes:
        raise ValueError("plastic_fold and plastic_shuffle_credit need a site that writes")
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
        writer.add_text("architecture", "residual SiTU-GLU; unit-L2 matrices and residual directions; sqrt(width) branch/readout scale; learned output gains; no learned mixing; retro-write credit site")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        slow_parameters = () if agent.actor.site is None else (agent.actor.site.slow,)
        plastic_parameters = () if agent.actor.site is None else tuple(
            parameter for name, parameter in agent.actor.site.named_parameters() if name != "slow")
        actor_parameters = tuple(parameter for name, parameter in agent.actor.named_parameters()
                                 if not name.startswith("site."))
        critic_parameters = tuple(agent.critic.parameters())
        site = agent.actor.site is not None
        writes = site and args.plastic_write
        value_model = agent.get_value

        def rollout_statistics(observations, native, psi, credit, pending, delay):
            """Old log-probabilities for a whole uploaded rollout in one forward.

            Also the same actions' log-probabilities without the writes, the
            acting policy's concentrations, the writes' drift, and the site's
            statistics and final W (None when nothing is written).
            """
            slow, distribution, summary, written = agent.stream_distributions(
                observations, psi, credit, pending, delay, write=writes, stats=True)
            return (
                agent.action_logprob(distribution, native),
                agent.action_logprob(slow, native),
                torch.cat((distribution.concentration1, distribution.concentration0), dim=-1),
                write_drift(slow, distribution),
                summary, written,
            )

        def loss_model(observations, native, old_logprobs, advantages, returns, old_values,
                       psi, credit, pending, delay):
            return ppo_loss(agent, observations, native, old_logprobs, advantages, returns, old_values,
                            psi, credit, pending, delay, args)

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            # Batched final-observation counts vary; avoid fixed-shape graph recaptures.
            value_model = torch.compile(value_model, fullgraph=True, dynamic=True,
                                        options={"triton.cudagraphs": False})
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        obs_shape = envs.single_observation_space.shape
        # The rollout never touches the GPU: act from an FP32 host mirror of the
        # actor, stage everything in pinned memory, upload once per rollout.
        host_actor = CreditHostMirror(agent, args.num_envs, args.plastic_write, args.gamma,
                                      args.plastic_shuffle_credit)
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
            # Nothing has been written and the slow matrix is zero, so the
            # site contributes exactly zero here and stays untouched.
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
            bootstraps.reset()
            host_actor.refresh()
            host_actor.begin_rollout()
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
                    host_actor.observe(native, host_logits, reward, terms | truncs)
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
                b_values = value_model(b_obs.flatten(0, 1)).view(args.num_envs, args.num_steps)
                psi, credit, pending, delay = stream_context(
                    batch.fields["native_actions"], batch.fields["logits"], batch.rewards, b_values,
                    batch.terminations, batch.truncations, args.plastic_window, args.gamma,
                    args.plastic_shuffle_credit)
                (b_logprobs, slow_logprobs, concentrations, drift, site_stats,
                 written) = rollout_statistics(b_obs, b_native, psi, credit, pending, delay)
                if args.plastic_fold:
                    # The update's ratios are against the policy that acted, so
                    # this step spends PPO's clip like any other.
                    host_actor.fold()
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
                if site:
                    # The host acted; the device recomputed the rollout it trains on.
                    host_concentrations = F.softplus(batch.fields["logits"].transpose(0, 1)) + 1.0
                    plastic_metrics["plastic/host_policy_error"] = (
                        (host_concentrations - concentrations).abs().max())
                if writes:
                    # First-order return lost by removing the rollout's writes.
                    logratio = slow_logprobs - b_logprobs
                    plastic_metrics["plastic/gain"] = -(b_advantages * (logratio.exp().clamp(max=10.0) - 1.0)).mean()
                    plastic_metrics["plastic/kl"] = drift
                    for label, value in zip(CreditSite.STATS, site_stats):
                        plastic_metrics[f"plastic/{label}"] = value
                    write_norm = torch.linalg.matrix_norm(written)
                    plastic_metrics["plastic/write_norm"] = write_norm.mean()
                    plastic_metrics["plastic/decay"] = (-F.softplus(agent.actor.site.decay)).exp()
                    plastic_metrics["plastic/step_norm"] = torch.linalg.matrix_norm(agent.actor.site.step)
                    plastic_metrics["plastic/host_write_error"] = (
                        torch.linalg.matrix_norm(torch.from_numpy(host_actor.site.fast).to(device) - written).mean()
                        / write_norm.mean().clamp_min(1e-12))
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    if args.compile:
                        torch.compiler.cudagraph_mark_step_begin()
                    loss, metrics = loss_model(
                        b_obs, b_native, b_logprobs, b_advantages, b_returns, b_values,
                        psi, credit, pending, delay,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                    grad_norms[updates, 1] = nn.utils.clip_grad_norm_(critic_parameters, args.max_grad_norm, foreach=True)
                    if site:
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
            }
            if site:
                named["plastic/slow_norm"] = torch.linalg.matrix_norm(agent.actor.site.slow)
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
            torch.save(agent.state_dict(), model_path)
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
