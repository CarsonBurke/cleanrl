# On-policy SALE Fisher zs-actor v40: v33's precomputed Q(lambda) critic targets
# at v26's target cadence. v33 refreshed the target nets once per rollout and
# fit 1024 steps toward one fixed set of lambda-returns: it learned faster than
# v26 to ~1M but trailed it from ~4M (14.0k vs 15.4k at 8M). Its targets are
# one Bellman backup per rollout, while v26 makes ~4. v40 splits the critic
# phase into target_refreshes_per_rollout equal segments (4 x 256 steps of 256
# rows = 65.5k rows, v26's 64k cadence, aligned to the rollout). Before each
# segment it refreshes critic_target/fixed encoders and recomputes every row's
#   y_t = r_t + g(1-term_t)[(1-lam) clip(V(s'_t)) + lam y_{t+1}],
# V(s') = mean of 16 a'~pi_behavior draws of min-twin Q_target(s', a').
# Hypothesis: lambda-returns supply v33's early reward propagation, and four
# backups per rollout restore v26's late value-iteration speed.
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
import copy
import hashlib
import math
import os
from pathlib import Path
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import device_minibatches, explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm, VectorRewardNorm

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
MATCHED_V17_SHA256 = "7d9ea67ecb39ca2c8bf44f4bb899f016e57561efcafc4115ca59c32d3b816685"

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = True
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    critic_lr: float = 3e-4
    encoder_lr: float = 3e-4
    num_envs: int = 16
    num_steps: int = 1024
    gamma: float = 0.99
    gae_lambda: float = 0.95
    actor_mode: str = "pathwise_fisher"
    """natural expected-Q trust step; stored GAE labels are diagnostic only"""
    pathwise_samples: int = 1
    """independent reparameterized Beta draws per state and actor optimizer step"""
    critic_reward_units: str = "raw"
    """metadata: TD7 critic rewards, values and bounds are in environment units"""
    critic_data: str = "fresh"
    """fresh resets the data and priorities each rollout; replay retains both"""
    actor_gradient_passes: int = 10
    actor_gradient_batch_size: int = 2048
    actor_fisher_damping: float = 0.001
    actor_cg_iterations: int = 80
    actor_cg_tolerance: float = 1e-5
    actor_kl_target: float = 0.03
    actor_kl_margin: float = 1e-6
    actor_kl_backtracks: int = 12
    actor_kl_refinements: int = 8
    actor_gain_trials: int = 4
    actor_validation_samples: int = 8
    actor_validation_batch_size: int = 4096
    actor_gain_se_multiplier: float = 2.0
    clip_coef: float = 0.2
    """old-action ratio diagnostic band; never clips this actor objective"""
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    """Actor only; TD7 critic and SALE encoder gradients are unclipped"""
    critic_gradient_rule: str = "unclipped_td7"
    encoder_gradient_rule: str = "unclipped_td7"
    hidden_dim: int = 256
    zs_dim: int = 256
    critic_batch_size: int = 256
    critic_updates_per_rollout: int = 1024
    critic_target: str = "qlambda"
    """td0 or qlambda; recomputed for every buffered row at each target refresh"""
    target_refreshes_per_rollout: int = 4
    """equal critic segments per rollout, each preceded by a target refresh (v26: ~4.1)"""
    td_lambda: float = 0.95
    """qlambda trace weight; 0 reproduces td0"""
    next_value_samples: int = 16
    """a'~pi draws averaged into V(s'); v26 visited each row ~16x with one fresh draw"""
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    replay_capacity: int = 262144
    baseline_samples: int = 8
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "default"
    """CLI compatibility only: CUDA graphs are owned by the manual optimizer trainers"""
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    checkpoint_interval: int = 1000000
    save_model: bool = True
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def layer_init(layer, std=math.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def avg_l1_norm(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


def lap_huber(td_loss, min_priority=1.0):
    # Author TD7's thresholded quadratic/linear objective, including its scale.
    return torch.where(td_loss < min_priority, 0.5*td_loss.square(),
                       min_priority*td_loss).sum(1).mean()


class Encoder(nn.Module):
    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256):
        super().__init__()
        # state encoder
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)
        # state-action encoder
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

    def zs(self, state):
        zs = F.elu(self.zs1(state))
        zs = F.elu(self.zs2(zs))
        zs = avg_l1_norm(self.zs3(zs))
        return zs

    def zsa(self, zs, action):
        zsa = F.elu(self.zsa1(torch.cat([zs, action], 1)))
        zsa = F.elu(self.zsa2(zsa))
        zsa = self.zsa3(zsa)
        return zsa


class Critic(nn.Module):
    """Author TD7 critic, exposing its unrestricted final-layer features for audits."""

    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256):
        super().__init__()
        self.q01 = nn.Linear(state_dim+action_dim, hdim)
        self.q1 = nn.Linear(2*zs_dim+hdim, hdim)
        self.q2 = nn.Linear(hdim, hdim)
        self.q3 = nn.Linear(hdim, 1)
        self.q02 = nn.Linear(state_dim+action_dim, hdim)
        self.q4 = nn.Linear(2*zs_dim+hdim, hdim)
        self.q5 = nn.Linear(hdim, hdim)
        self.q6 = nn.Linear(hdim, 1)

    def features(self, state, action, zsa, zs):
        sa = torch.cat((state, action), 1)
        embeddings = torch.cat((zsa, zs), 1)
        first = torch.cat((avg_l1_norm(self.q01(sa)), embeddings), 1)
        first = F.elu(self.q2(F.elu(self.q1(first))))
        second = torch.cat((avg_l1_norm(self.q02(sa)), embeddings), 1)
        second = F.elu(self.q5(F.elu(self.q4(second))))
        return torch.stack((first, second))

    @property
    def head_weight(self):
        return torch.stack((self.q3.weight.squeeze(0), self.q6.weight.squeeze(0)))

    @property
    def head_bias(self):
        return torch.stack((self.q3.bias.squeeze(0), self.q6.bias.squeeze(0)))

    def forward(self, state, action, zsa, zs):
        features = self.features(state, action, zsa, zs)
        return torch.cat((self.q3(features[0]), self.q6(features[1])), 1)


class ZsActor(nn.Sequential):
    """v21's Linear/Tanh/Linear/Tanh/Linear actor; the second Linear reads cat(hidden1, zs)."""

    def forward(self, observations, zs):
        hidden = self[1](self[0](observations))
        return self[4](self[3](self[2](torch.cat((hidden, zs), -1))))


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("the Beta actor requires a Box action space")
        low, high = np.asarray(space.low).reshape(-1), np.asarray(space.high).reshape(-1)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("action bounds must be finite and strictly ordered")
        self.action_shape = tuple(space.shape)
        self.action_dim = d = int(np.prod(space.shape))
        self.state_dim = int(np.prod(envs.single_observation_space.shape))
        self.baseline_samples = args.baseline_samples
        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32))
        self.register_buffer("log_action_scale", (self.action_high-self.action_low).log())
        # zs is a detached input from actor_encoder, never a gradient path.
        self.actor = ZsActor(
            layer_init(nn.Linear(self.state_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64+args.zs_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 2*d), std=0.01),
        )
        self.critic = Critic(self.state_dim, d, args.zs_dim, args.hidden_dim)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.encoder = Encoder(self.state_dim, d, args.zs_dim, args.hidden_dim)
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)
        # The actor's zs snapshot. The critic's fixed encoder now refreshes once
        # per rollout (start of the critic phase), so an adopted switch is to the
        # very encoder the phase's critic was fit with. Refreshes still never move
        # the behavior law; only ActorTrainer does, in budget.
        self.actor_encoder = copy.deepcopy(self.encoder).requires_grad_(False)

    def policy(self, observations, zs=None):
        zs = self.actor_encoder.zs(observations) if zs is None else zs
        return (1.0+F.softplus(self.actor(observations, zs))).chunk(2, -1)

    def q_values(self, observations, actions, *, target=False):
        encoder = self.fixed_encoder_target if target else self.fixed_encoder
        critic = self.critic_target if target else self.critic
        zs = encoder.zs(observations)
        return critic(observations, actions, encoder.zsa(zs, actions), zs)

    def target_value(self, next_observations, samples):
        """Unclipped V(s') = mean_k min-twin Q_target(s', a'_k), a'_k ~ current (behavior) pi.

        Exactly v26's target bootstrap with `samples` draws: the policy (and its
        actor-encoder zs) reads the same canonical next observations, Q_target
        uses fixed_encoder_target's zs/zsa. zs depends only on s', so it is
        computed once per row instead of once per draw. Also returns the Monte
        Carlo standard error of the mean over draws.
        """
        alpha, beta = self.policy(next_observations)
        native = Beta(alpha, beta, validate_args=False).sample((samples,)).clamp(1e-6, 1-1e-6)
        count, batch, dim = native.shape
        actions = (2*native-1).reshape(count*batch, dim)
        encoder = self.fixed_encoder_target
        zs = encoder.zs(next_observations)
        repeated_zs = zs.unsqueeze(0).expand(count, -1, -1).reshape(count*batch, -1)
        repeated = next_observations.unsqueeze(0).expand(count, -1, -1).reshape(count*batch, -1)
        q = self.critic_target(repeated, actions, encoder.zsa(repeated_zs, actions), repeated_zs)
        q = q.min(1).values.view(count, batch)
        standard_error = q.std(0, unbiased=True)/math.sqrt(count) if count > 1 else torch.zeros_like(q[0])
        return q.mean(0), standard_error

    def get_value(self, observations, critic_observations=None):
        critic_observations = observations if critic_observations is None else critic_observations
        alpha, beta = self.policy(observations)
        native = Beta(alpha, beta, validate_args=False).sample((self.baseline_samples,)).clamp(1e-6, 1-1e-6)
        count, batch, dim = native.shape
        repeated = critic_observations.unsqueeze(0).expand(count, -1, -1).reshape(count*batch, -1)
        q = self.q_values(repeated, (2*native-1).reshape(count*batch, dim)).mean(1)
        return q.view(count, batch).mean(0)

    def rollout_statistics(self, observations, native, critic_observations=None):
        critic_observations = observations if critic_observations is None else critic_observations
        alpha, beta = self.policy(observations)
        distribution = Beta(alpha, beta, validate_args=False)
        alternatives = distribution.sample((self.baseline_samples,)).clamp(1e-6, 1-1e-6)
        count, batch, dim = alternatives.shape
        repeated = critic_observations.unsqueeze(0).expand(count, -1, -1).reshape(count*batch, -1)
        alternative_q = self.q_values(repeated, (2*alternatives-1).reshape(count*batch, dim)).mean(1).view(count, batch)
        baseline = alternative_q.mean(0)
        standard_error = alternative_q.var(0, unbiased=count > 1).sqrt()/math.sqrt(count)
        executed_q = self.q_values(critic_observations, 2*native-1).mean(1)
        mean_action = 2*alpha/(alpha+beta)-1
        point_q = self.q_values(critic_observations, mean_action).mean(1)
        logprobs = (distribution.log_prob(native)-self.log_action_scale).sum(-1)
        return baseline, logprobs, alpha, beta, executed_q-baseline, standard_error, executed_q, point_q


class ActorQView:
    """Live critic weights as persistent detached views, with action gradients intact.

    Construct after moving the agent to CUDA. In-place critic updates remain
    visible without toggling requires_grad or touching its captured grad buffers.
    """
    def __init__(self, agent):
        self.agent = agent
        self.parameters = {name: value.detach() for name, value in agent.critic.named_parameters()}
        self.buffers = {name: value.detach() for name, value in agent.critic.named_buffers()}

    def __call__(self, observations, actions):
        zs = self.agent.fixed_encoder.zs(observations)
        zsa = self.agent.fixed_encoder.zsa(zs, actions)
        return torch.func.functional_call(
            self.agent.critic, (self.parameters, self.buffers), (observations, actions, zsa, zs),
        )


class TrackingObsNorm(PooledObsNorm):
    """Retain raw current observations, including warmup's scheduled row resets."""

    def __init__(self, num_envs, obs_shape):
        super().__init__(num_envs, obs_shape)
        self.raw = np.empty((num_envs,) + tuple(obs_shape), dtype=np.float32)

    def normalize(self, observations, rows=None, out_dtype=np.float32):
        self.raw[slice(None) if rows is None else rows] = observations
        return super().normalize(observations, rows=rows, out_dtype=out_dtype)


class ZsHostActor:
    """Host rollout actor: native mirrors for every Linear, NumPy for ELU/AvgL1Norm/concat.

    The shared host graph has no ELU, AvgL1Norm or concatenation, so each SALE
    zs Linear is its own native mirror (the fused kernel is ~3x OpenBLAS on
    16x256x256) with ELU/AvgL1Norm applied in place on its permanent output,
    and tanh(l0(obs)) and zs are written into one preallocated (rows, 64+zs_dim)
    buffer read by the native Linear/Tanh/Linear tail. refresh() re-reads the
    actor AND the actor-encoder snapshot. The returned logits are a permanent
    buffer, like every host mirror's.
    """

    def __init__(self, actor, encoder, num_envs):
        self.head = make_host_mirror(nn.Sequential(actor[0], actor[1]), num_envs)
        self.encoder = tuple(make_host_mirror(nn.Sequential(layer), num_envs)
                             for layer in (encoder.zs1, encoder.zs2, encoder.zs3))
        self.tail = make_host_mirror(nn.Sequential(*actor[2:]), num_envs)
        width = actor[0].out_features
        self.joint = np.empty((num_envs, width+encoder.zs3.out_features), dtype=np.float32)
        self.hidden, self.zs = self.joint[:, :width], self.joint[:, width:]
        self.negative = np.empty((num_envs, encoder.zs1.out_features), dtype=np.float32)
        self.magnitude = np.empty((num_envs, encoder.zs3.out_features), dtype=np.float32)
        self.scale = np.empty((num_envs, 1), dtype=np.float32)
        self.refresh()

    def refresh(self):
        for mirror in (self.head, *self.encoder, self.tail):
            mirror.refresh()

    def _elu(self, values):
        # elu(x) = max(x, 0) + expm1(min(x, 0)), exact on both branches.
        np.minimum(values, np.float32(0), out=self.negative)
        np.expm1(self.negative, out=self.negative)
        np.maximum(values, np.float32(0), out=values)
        np.add(values, self.negative, out=values)

    def __call__(self, observations):
        np.copyto(self.hidden, self.head(observations))
        first, second, third = self.encoder
        latent = first(observations)
        self._elu(latent)
        latent = second(latent)
        self._elu(latent)
        latent = third(latent)
        np.abs(latent, out=self.magnitude)
        np.mean(self.magnitude, axis=1, keepdims=True, out=self.scale)
        np.maximum(self.scale, np.float32(1e-8), out=self.scale)
        np.divide(latent, self.scale, out=self.zs)
        return self.tail(self.joint)


def raw_transition_observations(raw_next, terminations, truncations, infos):
    """Replace autoreset states with the final states that generated each reward."""
    if not (np.count_nonzero(terminations) or np.count_nonzero(truncations)):
        return raw_next
    transition = np.array(raw_next, copy=True)
    finals, masks = infos.get("final_observation"), infos.get("_final_observation")
    if finals is None:
        raise RuntimeError("completed transition missing final_observation")
    for index in np.flatnonzero(np.logical_or(terminations, truncations)):
        if (masks is not None and not masks[index]) or finals[index] is None:
            raise RuntimeError(f"completed environment {index} missing final observation")
        transition[index] = finals[index]
    return transition


def beta_kl(old_alpha, old_beta, alpha, beta):
    """Closed-form KL(old Beta || Beta), without dynamic distribution dispatch."""
    old_total, total = old_alpha + old_beta, alpha + beta
    log_normalizer = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(total)
    old_log_normalizer = (torch.lgamma(old_alpha) + torch.lgamma(old_beta)
                          - torch.lgamma(old_total))
    return (log_normalizer-old_log_normalizer
            + (old_alpha-alpha)*(torch.digamma(old_alpha)-torch.digamma(old_total))
            + (old_beta-beta)*(torch.digamma(old_beta)-torch.digamma(old_total)))



class LAPBuffer:
    """Raw-coordinate GPU data with TD7 LAP priorities; fresh mode resets both."""
    def __init__(self, capacity, state_dim, action_dim, device):
        self.capacity, self.ptr, self.size = capacity, 0, 0
        self.fields, width = {}, 0
        for name, dim in (("raw_observations", state_dim), ("native_actions", action_dim),
                          ("raw_next", state_dim), ("raw_rewards", 1), ("env_ids", 1),
                          ("clusters", 1), ("terminations", 1), ("truncations", 1)):
            self.fields[name] = slice(width, width+dim)
            width += dim
        self.data = torch.zeros(capacity, width, device=device)
        self.priority = torch.zeros(capacity, device=device)
        self.max_priority = torch.ones((), device=device)
        self.last = torch.zeros(1, device=device, dtype=torch.long)

    def add(self, fields, terminations, truncations, *, fresh):
        count = terminations.numel()
        if count > self.capacity:
            raise ValueError("the data capacity must accommodate one rollout")
        if fresh:
            self.ptr, self.size = 0, 0
            self.priority.zero_()
            self.max_priority.fill_(1.)
        indices = (self.ptr+torch.arange(count, device=self.data.device)) % self.capacity
        for name, sl in self.fields.items():
            source = terminations if name == "terminations" else truncations if name == "truncations" else fields[name]
            self.data[:, sl].index_copy_(0, indices, source.reshape(count, -1))
        self.priority.index_fill_(0, indices, self.max_priority)
        self.ptr = (self.ptr+count) % self.capacity
        self.size = min(self.size+count, self.capacity)
        self.last.fill_(self.size-1)

    def update_priorities(self, indices, priorities):
        # Independent next-action draws can give duplicates different errors.
        # Define their reduction instead of relying on CUDA write order.
        self.priority.scatter_reduce_(0, indices, priorities, reduce="amax", include_self=False)

    def sample(self, count):
        cumulative = self.priority.cumsum(0)
        total = cumulative.gather(0, self.last).squeeze(0)
        indices = torch.searchsorted(cumulative, torch.rand(count, device=self.data.device)*total,
                                     right=True)
        indices = torch.minimum(indices, self.last)
        probabilities = self.priority[indices]/total
        return self.data[indices], indices, probabilities


def canonical_observation_pairs(raw_observations, raw_next_observations, env_ids, obs_means, obs_scales):
    """The exact same frozen end-of-rollout coordinates used by critic fitting."""
    env = env_ids.flatten().long()
    observations = ((raw_observations-obs_means[env])/obs_scales[env]).clamp(-10., 10.)
    next_observations = ((raw_next_observations-obs_means[env])/obs_scales[env]).clamp(-10., 10.)
    return observations, next_observations


def normalize_rows(rows, fields, obs_means, obs_scales, reward_scales):
    observations, next_observations = canonical_observation_pairs(
        rows[:, fields["raw_observations"]], rows[:, fields["raw_next"]],
        rows[:, fields["env_ids"]], obs_means, obs_scales,
    )
    # TD7's Huber threshold, LAP floor and running target range are defined in
    # environment reward units. Observation normalization is independent.
    rewards = rows[:, fields["raw_rewards"]]
    actions = 2*rows[:, fields["native_actions"]]-1
    return observations, actions, next_observations, rewards, rows[:, fields["terminations"]]


def normalized_gae_inputs(raw_values, raw_next_values, raw_rewards, env_ids, reward_scales):
    """Convert a raw critic to one coherent frozen-owner GAE reward system.

    Every transition, including a time-limit final observation, uses its
    originating environment's end-of-rollout scale. Reward clipping preserves
    the normalizer contract; when it activates, scaled raw Q need not equal the
    value of the clipped reward process, so callers log the clip fraction.
    """
    owners = env_ids.flatten().long()
    scale = reward_scales[owners]
    values = raw_values.flatten()/scale
    next_values = raw_next_values.flatten()/scale
    unclipped = raw_rewards.flatten()/scale
    rewards = unclipped.clamp(-10., 10.)
    clip_fraction = (rewards != unclipped).float().mean()
    return values, next_values, rewards, scale, clip_fraction


def lambda_returns(gae_fn, rewards, bootstrap, terminations, truncations, gamma, lam):
    """On-policy lambda-returns over (T, N) rollout tensors, via the shared GAE kernel.

    y_t = r_t + g(1-term_t)[(1-lam) V'_t + lam y_{t+1}], where V'_t = bootstrap[t]
    is the (clipped) value of the true transition observation, so truncations
    bootstrap from their final observation. The trace is cut (y_t = r_t +
    g(1-term_t) V'_t) at terminations, truncations and the last step, which is
    exactly ppo_loop's explicit-next-value GAE boundary rule. GAE returns are
    A_t + v_t with A_t = delta_t + g lam A_{t+1} inside an episode, so choosing
    v_{t+1} := V'_t makes them the lambda-return; v_t at an episode start is
    never read (it cancels in A_t + v_t). Inputs are made contiguous: buffer
    column views would fail the Triton kernel's guard and fall back to an
    unrolled per-step loop.
    """
    rewards, bootstrap, terminations, truncations = (
        x.contiguous() for x in (rewards, bootstrap, terminations, truncations))
    values = torch.cat((torch.zeros_like(bootstrap[:1]), bootstrap[:-1]))
    _, returns = gae_fn(rewards, values, terminations, truncations, bootstrap, gamma, lam)
    return returns


# Peak row count of one target-value forward chunk (rows x draws); v26's
# 8-sample rollout statistics already run 131072-row forwards.
TARGET_CHUNK_FORWARDS = 131072


class CriticTrainer:
    """A captured SALE/LAP/Huber update against per-segment precomputed targets.

    train_rollout() splits the critic phase into target_refreshes_per_rollout
    equal segments. Each starts with refresh(): hard target/encoder update,
    then every buffered row's target from the frozen target nets. The graph
    gathers those targets by LAP-sampled index for the rest of the segment.
    """
    metric_names = (
        "encoder_loss", "critic_loss", "q_mean", "target_mean", "absolute_td",
        "priority_floor_fraction", "huber_linear_fraction", "target_clip_fraction",
        "encoder_pre_norm", "critic_pre_norm", "encoder_post_norm",
        "critic_post_norm", "critic_head_delta_rms", "encoder_readout_delta_rms",
    )
    target_stat_names = (
        "y_mean", "y_std", "td0_mean", "lambda_minus_td0_mean", "lambda_minus_td0_rms",
        "bootstrap_mean", "bootstrap_clip_fraction", "bootstrap_mc_se", "range_minimum", "range_maximum",
    )

    def __init__(self, agent, buffer, args, device):
        self.agent, self.buffer, self.args = agent, buffer, args
        self.encoder_parameters = tuple(agent.encoder.parameters())
        self.critic_parameters = tuple(agent.critic.parameters())
        self.encoder_optimizer = torch.optim.Adam(self.encoder_parameters, lr=args.encoder_lr,
                                                   fused=True, eps=1e-8)
        self.critic_optimizer = torch.optim.Adam(self.critic_parameters, lr=args.critic_lr,
                                                  fused=True, eps=1e-8)
        self.obs_means = torch.zeros(args.num_envs, agent.state_dim, device=device)
        self.obs_scales = torch.ones_like(self.obs_means)
        self.reward_scales = torch.ones(args.num_envs, device=device)
        # TD7: clip to [0, 0] until a refresh has seen targets; afterwards the
        # cumulative range of all targets from earlier phases, frozen per phase.
        self.min_target = torch.zeros((), device=device)
        self.max_target = torch.zeros((), device=device)
        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)
        self.metrics = torch.zeros(len(self.metric_names), device=device)
        self.target_stats = torch.zeros(len(self.target_stat_names), device=device)
        self.sampled_examples, self.updates, self.target_version = 0, 0, 0
        # Per-row phase targets, gathered by sampled index inside the graph.
        self.targets = torch.zeros(buffer.capacity, 1, device=device)
        self.bootstrap_before = torch.zeros_like(self.targets)
        self.bootstrap_after = torch.zeros_like(self.targets)
        self.bootstrap_clipped = torch.zeros_like(self.targets)
        self.graph = None
        self.history_position = torch.zeros(1, device=device, dtype=torch.long)
        self.version_tensor = torch.zeros(1, device=device, dtype=torch.long)
        shape = (args.critic_updates_per_rollout, args.critic_batch_size)
        self.history = {
            "observations": torch.zeros(*shape, agent.state_dim, device=device),
            "actions": torch.zeros(*shape, agent.action_dim, device=device),
            "next_observations": torch.zeros(*shape, agent.state_dim, device=device),
            "rewards": torch.zeros(*shape, 1, device=device),
            "terminations": torch.zeros(*shape, 1, device=device),
            "targets": torch.zeros(*shape, 1, device=device),
            "bootstrap_before_clip": torch.zeros(*shape, 1, device=device),
            "bootstrap_after_clip": torch.zeros(*shape, 1, device=device),
            "target_versions": torch.zeros(shape[0], device=device, dtype=torch.long),
            "probabilities": torch.zeros(*shape, device=device),
            "indices": torch.zeros(*shape, device=device, dtype=torch.long),
            "clusters": torch.zeros(*shape, 1, device=device),
        }
        self.encoder_loss_fn = graph_compile(self._encoder_loss) if args.compile else self._encoder_loss
        self.critic_loss_fn = graph_compile(self._critic_loss) if args.compile else self._critic_loss
        value_fn = lambda next_observations: agent.target_value(next_observations, args.next_value_samples)
        self.target_value_fn = graph_compile(value_fn) if args.compile else value_fn
        self.gae_fn = make_gae_fn(args)

    def set_normalizers(self, observations, rewards):
        self.obs_means.copy_(torch.as_tensor(observations.means, device=self.obs_means.device, dtype=torch.float32))
        self.obs_scales.copy_(torch.as_tensor(np.sqrt(observations.variances+observations.epsilon),
                                               device=self.obs_means.device, dtype=torch.float32))
        self.reward_scales.copy_(torch.as_tensor(np.sqrt(rewards.variances+rewards.epsilon),
                                                  device=self.obs_means.device, dtype=torch.float32))

    def _encoder_loss(self, observations, actions, next_observations):
        with torch.no_grad():
            target = self.agent.encoder.zs(next_observations)
        prediction = self.agent.encoder.zsa(self.agent.encoder.zs(observations), actions)
        return F.mse_loss(prediction, target)

    def _critic_loss(self, observations, actions, targets):
        agent = self.agent
        with torch.no_grad():
            zs = agent.fixed_encoder.zs(observations)
            zsa = agent.fixed_encoder.zsa(zs, actions)
        prediction = agent.critic(observations, actions, zsa, zs)
        td = (prediction-targets).abs()
        loss = lap_huber(td, self.args.min_priority)
        return loss, td.detach(), prediction.detach()

    def _step(self):
        rows, indices, probabilities = self.buffer.sample(self.args.critic_batch_size)
        observations, actions, next_observations, rewards, terminations = normalize_rows(
            rows, self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales,
        )
        targets = self.targets[indices]
        encoder_before = self.agent.encoder.zs3.weight.detach().clone()
        critic_before = self.agent.critic.head_weight.detach().clone()
        self.encoder_optimizer.zero_grad(set_to_none=False)
        encoder_loss = self.encoder_loss_fn(observations, actions, next_observations)
        encoder_loss.backward()
        encoder_norm = nn.utils.get_total_norm(
            [p.grad for p in self.encoder_parameters if p.grad is not None], foreach=True,
        )
        self.encoder_optimizer.step()
        self.critic_optimizer.zero_grad(set_to_none=False)
        critic_loss, td, prediction = self.critic_loss_fn(observations, actions, targets)
        critic_loss.backward()
        critic_norm = nn.utils.get_total_norm(
            [p.grad for p in self.critic_parameters if p.grad is not None], foreach=True,
        )
        self.critic_optimizer.step()
        with torch.no_grad():
            absolute_td = td.max(1).values
            priorities = absolute_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
            self.buffer.update_priorities(indices, priorities)
            torch.maximum(self.buffer.max_priority, priorities.max(), out=self.buffer.max_priority)
            metrics = torch.stack((
                encoder_loss.detach(), critic_loss.detach(), prediction.mean(), targets.mean(), td.mean(),
                (absolute_td <= self.args.min_priority).float().mean(),
                (td >= self.args.min_priority).float().mean(), self.bootstrap_clipped[indices].mean(),
                encoder_norm, critic_norm, encoder_norm, critic_norm,
                (self.agent.critic.head_weight-critic_before).square().mean().sqrt(),
                (self.agent.encoder.zs3.weight-encoder_before).square().mean().sqrt(),
            ))
            self.metrics.copy_(metrics)
            for name, value in (("observations", observations), ("actions", actions),
                                ("next_observations", next_observations), ("rewards", rewards),
                                ("terminations", terminations), ("targets", targets),
                                ("bootstrap_before_clip", self.bootstrap_before[indices]),
                                ("bootstrap_after_clip", self.bootstrap_after[indices]),
                                ("probabilities", probabilities), ("indices", indices),
                                ("clusters", rows[:, self.buffer.fields["clusters"]])):
                self.history[name].index_copy_(0, self.history_position, value.detach().unsqueeze(0))
            self.history["target_versions"].index_copy_(0, self.history_position, self.version_tensor)
            self.history_position.add_(1).remainder_(self.args.critic_updates_per_rollout)

    def capture(self):
        self.graph = capture_steps(
            [self._step], optimizers=[self.encoder_optimizer, self.critic_optimizer],
            state_tensors=[self.buffer.priority, self.buffer.max_priority, self.metrics,
                           self.history_position, *self.history.values()],
        )[0]

    @torch.no_grad()
    def hard_update(self):
        # Copy OLD fixed encoder into its target before installing the newest one.
        # critic_target was trained on fixed_encoder_target's embeddings, so the
        # pair stays consistent (TD7); both now lag the live nets by one phase.
        self.agent.critic_target.load_state_dict(self.agent.critic.state_dict())
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.agent.fixed_encoder.load_state_dict(self.agent.encoder.state_dict())
        seen = self.running_min <= self.running_max
        self.min_target.copy_(torch.where(seen, self.running_min, self.min_target))
        self.max_target.copy_(torch.where(seen, self.running_max, self.max_target))
        self.buffer.max_priority.copy_(self.buffer.priority.max())
        self.target_version += 1
        self.version_tensor.fill_(self.target_version)

    @torch.no_grad()
    def phase_targets(self):
        """(targets, td0 targets, unclipped V, clipped V, clip flags, V MC SE) for every buffered row."""
        args, size = self.args, self.buffer.size
        _, _, next_observations, rewards, terminations = normalize_rows(
            self.buffer.data[:size], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales,
        )
        chunk = max(1, TARGET_CHUNK_FORWARDS//args.next_value_samples)
        values, errors = zip(*(self.target_value_fn(rows) for rows in next_observations.split(chunk)))
        raw = torch.cat(values).unsqueeze(-1)
        error = torch.cat(errors).unsqueeze(-1)
        clipped = raw.clamp(self.min_target, self.max_target) if args.target_range else raw
        td0 = rewards+args.gamma*(1-terminations)*clipped
        if args.critic_target == "qlambda":
            # Fresh data: row = step*num_envs + env, every row drawn by the policy evaluated here.
            shape = (args.num_steps, args.num_envs)
            truncations = self.buffer.data[:size, self.buffer.fields["truncations"]]
            targets = lambda_returns(self.gae_fn, rewards.view(shape), clipped.view(shape),
                                     terminations.view(shape), truncations.view(shape),
                                     args.gamma, args.td_lambda).view(size, 1)
        else:
            targets = td0
        return targets, td0, raw, clipped, (clipped != raw).float(), error

    @torch.no_grad()
    def refresh(self):
        """One target refresh: nets, clip range, then fixed per-row targets for the segment."""
        self.hard_update()
        size = self.buffer.size
        targets, td0, raw, clipped, flags, error = self.phase_targets()
        self.targets[:size].copy_(targets)
        self.bootstrap_before[:size].copy_(raw)
        self.bootstrap_after[:size].copy_(clipped)
        self.bootstrap_clipped[:size].copy_(flags)
        # Extend TD7's cumulative range with this segment's regression targets;
        # the next refresh freezes it as that segment's clip range.
        torch.minimum(self.running_min, targets.min(), out=self.running_min)
        torch.maximum(self.running_max, targets.max(), out=self.running_max)
        gap = targets-td0
        return torch.stack((
            targets.mean(), targets.std(), td0.mean(), gap.mean(), gap.square().mean().sqrt(),
            raw.mean(), flags.mean(), error.mean(), self.min_target, self.max_target,
        ))

    def train_rollout(self):
        """Refresh, then fit one segment, target_refreshes_per_rollout times; returns mean step metrics."""
        if self.graph is None:
            self.capture()
        self.history_position.zero_()
        metrics = torch.zeros_like(self.metrics)
        self.target_stats.zero_()
        segments = self.args.target_refreshes_per_rollout
        for _ in range(segments):
            self.target_stats.add_(self.refresh(), alpha=1/segments)
            for _ in range(self.args.critic_updates_per_rollout//segments):
                self.graph.replay()
                metrics.add_(self.metrics)
                self.updates += 1
                self.sampled_examples += self.args.critic_batch_size
        # Segment means for the target statistics, but the final clip range.
        self.target_stats[-2:] = torch.stack((self.min_target, self.max_target))
        return metrics/self.args.critic_updates_per_rollout


def pathwise_actor_loss(agent, observations, old_native, old_logprobs, args, critic_view=None,
                        critic_observations=None, zs=None):
    """Negative current-policy Q expectation; stored actions only diagnose drift."""
    if critic_view is None:
        critic_view = ActorQView(agent)
    critic_observations = observations if critic_observations is None else critic_observations
    alpha, beta = agent.policy(observations, zs)
    distribution = Beta(alpha, beta, validate_args=False)
    # PyTorch uses Dirichlet's implicit concentration gradient. Replaying a
    # Gamma rejection sampler's RNG is not a valid finite-difference check.
    native = distribution.rsample((args.pathwise_samples,)).clamp(1e-6, 1-1e-6)
    samples, batch, dim = native.shape
    repeated = critic_observations.unsqueeze(0).expand(samples, -1, -1).reshape(samples*batch, -1)
    q = critic_view(repeated, (2*native-1).reshape(samples*batch, dim))
    loss = -q.mean()
    with torch.no_grad():
        entropy = (distribution.entropy()+agent.log_action_scale).sum(-1).mean()
        logprobs = (distribution.log_prob(old_native)-agent.log_action_scale).sum(-1)
        logratio = logprobs-old_logprobs
        ratio = logratio.exp()
        approximate_kl = ((ratio-1)-logratio).mean()
        # This is an old-action ratio diagnostic, never a clipping operator.
        outside_ratio_band = ((ratio-1).abs() > args.clip_coef).float().mean()
    return loss, torch.stack((loss.detach(), entropy, approximate_kl, outside_ratio_band))


def actor_loss(agent, observations, native, old_logprobs, advantages, args, critic_view=None,
               critic_observations=None):
    return pathwise_actor_loss(agent, observations, native, old_logprobs, args, critic_view, critic_observations)


def flat_actor(parameters):
    return torch.cat([parameter.flatten() for parameter in parameters])


def split_actor(vector, parameters):
    result, offset = [], 0
    for parameter in parameters:
        result.append(vector[offset:offset+parameter.numel()].view_as(parameter))
        offset += parameter.numel()
    return result


def analytic_beta_fisher_product(observations, joint1, hidden2, softplus_slope,
                                 weights, aa, bb, cross, vector):
    """J^T I_Beta J v for the state-mean joint policy, without an AD graph.

    All weights/activations belong to one frozen reference actor. The two Beta
    factors are paired per physical action, then summed over action dimensions.
    joint1 = cat(hidden1, zs) is the second Linear's input; zs is a constant, so
    it only feeds that layer's weight tangent/gradient, never the chain below.
    """
    dtype = observations.dtype
    w0, b0, w2, b2, w4, b4 = weights
    dw0, db0, dw2, db2, dw4, db4 = split_actor(vector.to(dtype), weights)
    width = w0.shape[0]
    hidden1, w2_hidden = joint1[:, :width], w2[:, :width]
    tangent1 = (1-hidden1.square())*F.linear(observations, dw0, db0)
    tangent2 = (1-hidden2.square())*(F.linear(tangent1, w2_hidden)+F.linear(joint1, dw2, db2))
    logits_tangent = F.linear(tangent2, w4)+F.linear(hidden2, dw4, db4)
    da, db = (softplus_slope*logits_tangent).chunk(2, -1)
    da, db = da.double(), db.double()
    ga = ((aa*da+cross*db)/observations.shape[0]).to(dtype)
    gb = ((cross*da+bb*db)/observations.shape[0]).to(dtype)
    reverse4 = torch.cat((ga, gb), -1)*softplus_slope
    reverse2 = (reverse4@w4)*(1-hidden2.square())
    reverse0 = (reverse2@w2_hidden)*(1-hidden1.square())
    return flat_actor((reverse0.T@observations, reverse0.sum(0),
                       reverse2.T@joint1, reverse2.sum(0),
                       reverse4.T@hidden2, reverse4.sum(0))).to(vector.dtype)


class ActorTrainer:
    """Fixed-parameter expected-Q gradient and a frozen-metric natural trust step.

    Gradient chunks and GPU-masked CG iterations are manually captured. There
    is no actor optimizer, stateful preconditioner, actor LR or LR annealing.
    """
    def __init__(self, agent, args, device):
        self.agent, self.args, self.device = agent, args, device
        self.parameters = tuple(agent.actor.parameters())
        if len(self.parameters) != 6 or not all(isinstance(agent.actor[i], nn.Linear) for i in (0, 2, 4)):
            raise ValueError("the analytic Fisher requires the standard Linear/Tanh/Linear/Tanh/Linear actor")
        self.optimizer = None
        self.critic_view = ActorQView(agent)
        dtype = self.parameters[0].dtype
        self.observations = torch.empty(args.batch_size, agent.state_dim, device=device, dtype=dtype)
        self.critic_observations = torch.empty_like(self.observations)
        self.native_actions = torch.empty(args.batch_size, agent.action_dim, device=device, dtype=dtype)
        self.old_logprobs = torch.empty(args.batch_size, device=device, dtype=dtype)
        self.indices = torch.arange(args.minibatch_size, device=device)
        size = sum(p.numel() for p in self.parameters)
        self.gradient_sum = torch.zeros(size, device=device, dtype=torch.float64)
        self.metrics_history = torch.zeros(1, 4, device=device, dtype=torch.float64)
        self.gradient_norms = torch.zeros(1, device=device, dtype=torch.float64)
        self.base_weights = tuple(p.detach().clone() for p in self.parameters)
        self.rollback_weights = tuple(p.detach().clone() for p in self.parameters)
        self.snapshot_parameters = tuple(agent.actor_encoder.parameters())
        self.rollback_snapshot = tuple(p.detach().clone() for p in self.snapshot_parameters)
        self.snapshot_version, self.zs_report = 0, {}
        self.actor_zs = torch.empty(args.batch_size, args.zs_dim, device=device, dtype=dtype)
        self.joint1 = torch.empty(args.batch_size, agent.actor[2].in_features, device=device, dtype=dtype)
        self.hidden2 = torch.empty(args.batch_size, agent.actor[2].out_features, device=device, dtype=dtype)
        self.softplus_slope = torch.empty(args.batch_size, 2*agent.action_dim, device=device, dtype=dtype)
        self.aa = torch.empty(args.batch_size, agent.action_dim, device=device, dtype=torch.float64)
        self.bb, self.cross = torch.empty_like(self.aa), torch.empty_like(self.aa)
        self.cg_x = torch.zeros(size, device=device, dtype=torch.float64)
        self.cg_residual, self.cg_direction = torch.zeros_like(self.cg_x), torch.zeros_like(self.cg_x)
        self.cg_squared = torch.zeros((), device=device, dtype=torch.float64)
        self.cg_initial_squared = torch.zeros_like(self.cg_squared)
        self.cg_active = torch.zeros((), device=device, dtype=torch.bool)
        self.cg_failed = torch.zeros_like(self.cg_active)
        self.cg_count = torch.zeros((), device=device, dtype=torch.long)
        self.probe_vector, self.probe_result = torch.zeros_like(self.cg_x), torch.zeros_like(self.cg_x)
        self.graphs = None
        self.last_report, self.burst_number = {}, 0
        self.validation_generator = torch.Generator(device=device)
        self.policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        self.validation_q = graph_compile(self.critic_view.__call__) if args.compile else self.critic_view
        def objective(policy_obs, critic_obs, native, old_logprobs, zs):
            return pathwise_actor_loss(agent, policy_obs, native, old_logprobs, args,
                                       self.critic_view, critic_obs, zs)
        self.objective = graph_compile(objective) if args.compile else objective
        def product(vector):
            return analytic_beta_fisher_product(self.observations, self.joint1, self.hidden2,
                                                self.softplus_slope, self.base_weights,
                                                self.aa, self.bb, self.cross, vector)
        self.fisher_product = graph_compile(product) if args.compile else product

    @torch.no_grad()
    def load_rollout(self, observations, native_actions, old_logprobs, advantages=None, critic_observations=None):
        self.observations.copy_(observations)
        self.critic_observations.copy_(observations if critic_observations is None else critic_observations)
        self.native_actions.copy_(native_actions)
        self.old_logprobs.copy_(old_logprobs)
        self.gradient_sum.zero_()
        self.metrics_history.zero_()
        self.gradient_norms.zero_()
        self._load_basis()

    @torch.no_grad()
    def _load_basis(self):
        """Cache the current snapshot's zs and the Fisher reference actor's activations."""
        self.actor_zs.copy_(self.agent.actor_encoder.zs(self.observations))
        for saved, parameter in zip(self.base_weights, self.parameters):
            saved.copy_(parameter)
        w0, b0, w2, b2, w4, b4 = self.base_weights
        width = w0.shape[0]
        self.joint1[:, :width].copy_(F.linear(self.observations, w0, b0).tanh())
        self.joint1[:, width:].copy_(self.actor_zs)
        self.hidden2.copy_(F.linear(self.joint1, w2, b2).tanh())
        logits = F.linear(self.hidden2, w4, b4)
        self.softplus_slope.copy_(torch.where(logits > 20, torch.ones_like(logits), logits.sigmoid()))
        alpha, beta = (1+F.softplus(logits)).double().chunk(2, -1)
        common = -torch.polygamma(1, alpha+beta)
        self.cross.copy_(common)
        self.aa.copy_(torch.polygamma(1, alpha)+common)
        self.bb.copy_(torch.polygamma(1, beta)+common)

    def _gradient_step(self):
        policy_obs = self.observations.index_select(0, self.indices)
        critic_obs = self.critic_observations.index_select(0, self.indices)
        native = self.native_actions.index_select(0, self.indices)
        logprob = self.old_logprobs.index_select(0, self.indices)
        zs = self.actor_zs.index_select(0, self.indices)
        loss, metrics = self.objective(policy_obs, critic_obs, native, logprob, zs)
        gradient = flat_actor(torch.autograd.grad(loss, self.parameters))
        chunks = self.args.actor_gradient_passes*(self.args.batch_size//self.args.minibatch_size)
        with torch.no_grad():
            self.gradient_sum.add_(gradient.double(), alpha=-1/chunks)
            self.metrics_history.add_(metrics.double().unsqueeze(0)/chunks)

    def _cg_step(self):
        product = self.fisher_product(self.cg_direction)+self.args.actor_fisher_damping*self.cg_direction
        curvature = self.cg_direction@product
        valid = torch.isfinite(curvature) & (curvature > 0)
        running = self.cg_active & valid
        denominator = torch.where(running, curvature, torch.ones_like(curvature))
        step = torch.where(running, self.cg_squared/denominator, torch.zeros_like(curvature))
        self.cg_x.add_(torch.where(running, step*self.cg_direction, torch.zeros_like(self.cg_direction)))
        self.cg_residual.sub_(torch.where(running, step*product, torch.zeros_like(product)))
        next_squared = self.cg_residual@self.cg_residual
        continuing = running & (next_squared > self.args.actor_cg_tolerance**2*self.cg_initial_squared)
        ratio = next_squared/self.cg_squared.clamp_min(1e-300)
        self.cg_direction.copy_(torch.where(continuing, self.cg_residual+ratio*self.cg_direction,
                                           torch.zeros_like(self.cg_direction)))
        self.cg_squared.copy_(next_squared)
        self.cg_failed.logical_or_(self.cg_active & ~valid)
        self.cg_count.add_(self.cg_active.long())
        self.cg_active.copy_(continuing)

    @torch.no_grad()
    def _probe_step(self):
        self.probe_result.copy_(self.fisher_product(self.probe_vector))

    def capture(self):
        self.graphs = capture_steps(
            [self._gradient_step, self._cg_step, self._probe_step], optimizers=[],
            state_tensors=[self.gradient_sum, self.metrics_history, self.gradient_norms,
                           self.cg_x, self.cg_residual, self.cg_direction, self.cg_squared,
                           self.cg_initial_squared, self.cg_active, self.cg_failed,
                           self.cg_count, self.probe_vector, self.probe_result],
        )

    @torch.no_grad()
    def solve(self, gradient):
        """Return an approximate damped natural direction and true residual."""
        self.cg_x.zero_()
        self.cg_residual.copy_(gradient)
        self.cg_direction.copy_(gradient)
        self.cg_initial_squared.copy_(gradient@gradient)
        self.cg_squared.copy_(self.cg_initial_squared)
        self.cg_active.copy_(self.cg_initial_squared > 0)
        self.cg_failed.zero_()
        self.cg_count.zero_()
        for _ in range(self.args.actor_cg_iterations):
            self.graphs[1].replay()
        self.probe_vector.copy_(self.cg_x)
        self.graphs[2].replay()
        true_residual = gradient-(self.probe_result+self.args.actor_fisher_damping*self.cg_x)
        relative = true_residual.norm()/gradient.norm().clamp_min(1e-300)
        return self.cg_x, self.probe_result, relative

    @torch.no_grad()
    def _set_candidate(self, direction, scale):
        parts = split_actor(direction, self.parameters)
        for parameter, base, tangent in zip(self.parameters, self.rollback_weights, parts):
            parameter.copy_(base+scale*tangent.to(parameter.dtype))

    @torch.no_grad()
    def _restore_actor(self):
        for parameter, saved in zip(self.parameters, self.rollback_weights):
            parameter.copy_(saved)

    @torch.no_grad()
    def _restore_snapshot(self):
        for parameter, saved in zip(self.snapshot_parameters, self.rollback_snapshot):
            parameter.copy_(saved)
        self._load_basis()  # keep cached zs/Fisher basis consistent with the live snapshot

    @torch.no_grad()
    def _switch_snapshot(self, old_alpha, old_beta, limit):
        """Adopt the critic's current fixed encoder for zs iff the switch alone fits the budget.

        Returns (KL(behavior || theta_old with new zs), adopted). The previous
        snapshot is saved so a later rejection can restore the behavior law.
        """
        for saved, parameter in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(parameter)
        current = self.agent.fixed_encoder
        alpha, beta = self.policy_statistics(self.observations, current.zs(self.observations))
        switch_kl = float(exact_beta_kl(old_alpha, old_beta, alpha, beta))
        adopted = math.isfinite(switch_kl) and switch_kl <= limit
        if adopted:
            for parameter, value in zip(self.snapshot_parameters, current.parameters()):
                parameter.copy_(value)
            self._load_basis()
        return switch_kl, adopted

    def _policy(self):
        return self.policy_statistics(self.observations, self.actor_zs)

    @torch.no_grad()
    def _candidate_kl(self, direction, scale, old_alpha, old_beta):
        self._set_candidate(direction, scale)
        alpha, beta = self._policy()
        return float(exact_beta_kl(old_alpha, old_beta, alpha, beta))

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed):
        """Independent action MC at the same fixed rollout states, not returns."""
        count, n = self.args.actor_validation_samples, self.args.batch_size
        states = self.critic_observations[None].expand(count, -1, -1).reshape(count*n, -1)
        values = []
        for alpha, beta in ((reference_alpha, reference_beta), (candidate_alpha, candidate_beta)):
            self.validation_generator.manual_seed(seed)
            concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
            native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
            actions = (2*native.clamp(1e-6, 1-1e-6)-1).reshape(count*n, self.agent.action_dim)
            rows = []
            for obs, action in zip(states.split(self.args.actor_validation_batch_size),
                                   actions.split(self.args.actor_validation_batch_size)):
                rows.append(self.validation_q(obs, action).mean(-1).double())
            values.append(torch.cat(rows).view(count, n))
        paired = values[1]-values[0]
        return paired.mean(), (paired.var(0, unbiased=True).sum()/count).sqrt()/n

    def controller_state_dict(self):
        return {"kind": "damped_analytic_Beta_Fisher_natural_step", "last_report": self.last_report,
                "burst_number": self.burst_number, "optimizer": None,
                "budget_schedule": "fixed_joint_KL_no_actor_LR_or_LR_annealing",
                "limit": self.args.actor_kl_target, "numerical_margin": self.args.actor_kl_margin,
                "gradient_passes": self.args.actor_gradient_passes,
                "fisher_states": self.args.batch_size, "damping": self.args.actor_fisher_damping,
                "kl_direction": "stored_behavior_Beta||candidate_Beta", "kl_scope": "joint_full_rollout_state_mean",
                "fisher_basis": "cached_reference_actor_at_fixed_historical_policy_states",
                "gain_check": "reject only gain < -multiplier*paired_action_MC_SE on fixed rollout states",
                "raw_expected_q_gradient": self.gradient_sum,
                "natural_direction": self.cg_x, "fisher_times_direction": self.probe_result,
                "fisher_reference_actor": {name: value for (name, _), value in zip(self.agent.actor.named_parameters(), self.base_weights)},
                "rollback": "restore actor parameters and zs snapshot in place; no actor optimizer/moments exist",
                "zs_snapshot_rule": "switch to current fixed encoder iff KL(behavior||theta_old,new zs) fits; "
                                    "step, line search and gain gate run from the switched point against behavior",
                "zs_snapshot_version": self.snapshot_version, "zs_report": self.zs_report}

    def train_rollout(self, observations, native_actions, old_logprobs, advantages, generator,
                      critic_observations=None, old_alpha=None, old_beta=None, encoder_version=None):
        self.load_rollout(observations, native_actions, old_logprobs, advantages, critic_observations)
        with torch.no_grad():
            if old_alpha is None or old_beta is None:
                old_alpha, old_beta = (x.clone() for x in self._policy())
            limit = self.args.actor_kl_target-self.args.actor_kl_margin
            initial_alpha, initial_beta = self._policy()
            initial_kl = float(exact_beta_kl(old_alpha, old_beta, initial_alpha, initial_beta))
            if not math.isfinite(initial_kl) or initial_kl > limit:
                raise ValueError("stored behavior law is outside the actor's joint KL budget at initialization")
            # The candidate family is (theta_old + t*d, new zs): the switch is
            # part of every candidate's measured KL to the behavior law. Without
            # a switch the start point is the behavior law itself (offset 0).
            switch_kl, switched = self._switch_snapshot(old_alpha, old_beta, limit)
            start_kl = switch_kl if switched else 0.
            budget = limit-start_kl
            for saved, parameter in zip(self.rollback_weights, self.parameters):
                saved.copy_(parameter)
        if self.graphs is None:
            self.capture()
        chunks = 0
        for _ in range(self.args.actor_gradient_passes):
            for indices in device_minibatches(self.args.batch_size, self.args.minibatch_size, self.device, generator):
                self.indices.copy_(indices)
                self.graphs[0].replay()
                chunks += 1
        with torch.no_grad():
            raw_norm = self.gradient_sum.norm()
            self.gradient_norms[0].copy_(raw_norm)
            multiplier = (self.args.max_grad_norm/(raw_norm+1e-6)).clamp(max=1)
            gradient = self.gradient_sum*multiplier
        direction, fisher_direction, residual = self.solve(gradient)
        with torch.no_grad():
            quadratic = float(direction@fisher_direction)
            linear = float(gradient@direction)
            residual_value = float(residual)
            accepted, scale, gain, sem = False, 0., 0., 0.
            attempts = []
            valid_direction = (math.isfinite(quadratic) and quadratic > 0 and math.isfinite(linear) and linear > 0
                               and budget > 0)
            seed = self.args.seed+1700003+1009*self.burst_number
            self.burst_number += 1
            if valid_direction:
                proposed = math.sqrt(2*budget/quadratic)
                feasible, upper = None, None
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self._candidate_kl(direction, proposed, old_alpha, old_beta)
                    attempts.append({"phase": "backtrack", "scale": proposed, "joint_kl": measured})
                    if math.isfinite(measured) and measured <= limit:
                        feasible = proposed
                        break
                    upper = proposed
                    excess = measured-start_kl
                    proposed *= min(.9, math.sqrt(budget/excess)) if math.isfinite(measured) and excess > 0 else .5
                if feasible is not None and upper is None:
                    for _ in range(4):
                        proposed = feasible*2
                        measured = self._candidate_kl(direction, proposed, old_alpha, old_beta)
                        attempts.append({"phase": "expand", "scale": proposed, "joint_kl": measured})
                        if not math.isfinite(measured) or measured > limit:
                            upper = proposed
                            break
                        feasible = proposed
                if feasible is not None and upper is not None:
                    for _ in range(self.args.actor_kl_refinements):
                        midpoint = (feasible+upper)/2
                        measured = self._candidate_kl(direction, midpoint, old_alpha, old_beta)
                        attempts.append({"phase": "refine", "scale": midpoint, "joint_kl": measured})
                        if math.isfinite(measured) and measured <= limit:
                            feasible = midpoint
                        else:
                            upper = midpoint
                if feasible is not None:
                    scale = feasible
                    for trial in range(self.args.actor_gain_trials):
                        measured = self._candidate_kl(direction, scale, old_alpha, old_beta)
                        alpha, beta = self._policy()
                        if math.isfinite(measured) and measured <= limit:
                            gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                            gain, sem = float(gain_tensor), float(sem_tensor)
                        else:
                            gain, sem = math.nan, math.nan
                        good = math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier*sem
                        attempts.append({"phase": "gain", "scale": scale, "joint_kl": measured,
                                         "gain": gain, "paired_action_mc_se": sem})
                        if good and math.isfinite(measured) and measured <= limit:
                            final_alpha, final_beta = self._policy()
                            final_kl = float(exact_beta_kl(old_alpha, old_beta, final_alpha, final_beta))
                            if math.isfinite(final_kl) and final_kl <= limit:
                                accepted = True
                                break
                        scale *= .5
            switch_only = False
            if not accepted:
                self._restore_actor()
                scale, gain, sem = 0., 0., 0.
                if switched:
                    # The switch alone fits the budget; keep it under the same gain gate.
                    alpha, beta = self._policy()
                    gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                    gain, sem = float(gain_tensor), float(sem_tensor)
                    switch_only = (math.isfinite(gain) and math.isfinite(sem)
                                   and gain >= -self.args.actor_gain_se_multiplier*sem)
                    attempts.append({"phase": "switch_only", "scale": 0., "joint_kl": switch_kl,
                                     "gain": gain, "paired_action_mc_se": sem})
                    if not switch_only:
                        self._restore_snapshot()
                        switched, gain, sem = False, 0., 0.
            changed = switched and encoder_version != self.snapshot_version
            if switched and encoder_version is not None:
                self.snapshot_version = encoder_version
            # Recompute zs from the live snapshot: the final law is measured, not assumed.
            alpha, beta = self.policy_statistics(self.observations)
            joint = float(exact_beta_kl(old_alpha, old_beta, alpha, beta))
            self.zs_report = {
                "zs_switch_kl": switch_kl, "zs_switch_accepted": int(switched),
                "zs_switch_only": int(switch_only), "zs_switch_changed": int(changed),
                "zs_switch_feasible": int(math.isfinite(switch_kl) and switch_kl <= limit),
                "zs_snapshot_lag": (encoder_version-self.snapshot_version) if encoder_version is not None else 0,
            }
            self.last_report = {
                "accepted": int(accepted), "skipped": int(not accepted), "accepted_updates": int(accepted),
                "joint_kl": joint, "budget_utilization": joint/self.args.actor_kl_target,
                "kl_checks": len(attempts), "accepted_scale": scale,
                "estimated_q_gain": gain, "paired_action_mc_se": sem,
                "cg_iterations": int(self.cg_count), "cg_replays": self.args.actor_cg_iterations,
                "fisher_probe_replays": 1, "cg_true_relative_residual": residual_value,
                "cg_failed_curvature": int(self.cg_failed),
                "cg_converged": int(residual_value <= self.args.actor_cg_tolerance),
                "cg_status": "converged" if residual_value <= self.args.actor_cg_tolerance else "approximate",
                "fisher_direction_quadratic": quadratic, "clipped_gradient_dot_direction": linear,
                "raw_gradient_norm": float(raw_norm), "applied_gradient_norm": float(gradient.norm()),
                "gradient_chunks": chunks, "gradient_passes": self.args.actor_gradient_passes,
                "gradient_action_queries": self.args.batch_size*self.args.actor_gradient_passes*self.args.pathwise_samples,
                "validation_q_queries": sum(attempt["phase"] == "gain" for attempt in attempts)*2*self.args.actor_validation_samples*self.args.batch_size,
                "fisher_states": self.args.batch_size, "validation_seed": seed, "attempts": attempts,
            }
        return int(accepted)


def exact_beta_kl_dimensions(old_alpha, old_beta, alpha, beta):
    """FP64 forward KL averaged over all states, separately per action factor."""
    a, b, x, y = (value.double() for value in (old_alpha, old_beta, alpha, beta))
    old_total, total = a+b, x+y
    value = (torch.lgamma(x)+torch.lgamma(y)-torch.lgamma(total)
             -torch.lgamma(a)-torch.lgamma(b)+torch.lgamma(old_total)
             +(a-x)*(torch.digamma(a)-torch.digamma(old_total))
             +(b-y)*(torch.digamma(b)-torch.digamma(old_total)))
    # Tiny cancellation errors around zero must not create a negative budget.
    return value.clamp_min(0).mean(0)


def exact_beta_kl(old_alpha, old_beta, alpha, beta):
    """FP64 joint-action KL(old||new), averaged over every supplied state."""
    return exact_beta_kl_dimensions(old_alpha, old_beta, alpha, beta).sum()




def validate_args(args):
    if not (0 < args.actor_kl_target <= .03 and 0 <= args.actor_kl_margin < args.actor_kl_target):
        raise ValueError("the hard joint KL budget must lie in (0,.03], with a smaller numerical margin")
    if (args.actor_fisher_damping <= 0 or args.actor_cg_tolerance <= 0
            or args.actor_validation_samples < 2 or args.actor_gain_se_multiplier < 0
            or args.actor_kl_refinements < 0):
        raise ValueError("invalid Fisher damping, CG tolerance or independent action-MC validation budget")
    if not args.cuda:
        raise ValueError("SALE-Q requires CUDA")
    if (args.critic_gradient_rule, args.encoder_gradient_rule) != ("unclipped_td7", "unclipped_td7"):
        raise ValueError("v40 preserves the unclipped author TD7 critic/encoder gradient rule")
    if args.critic_reward_units != "raw":
        raise ValueError("v40 is the raw-reward TD7 control; critic_reward_units must be raw")
    if args.critic_target not in {"td0", "qlambda"} or not 0 <= args.td_lambda <= 1:
        raise ValueError("critic_target must be td0 or qlambda, with td_lambda in [0,1]")
    if args.critic_target == "qlambda" and args.critic_data != "fresh":
        raise ValueError("qlambda needs fresh on-policy rollouts; replayed rows came from older policies")
    if args.actor_mode == "pathwise_fisher" and args.ent_coef != 0.:
        raise ValueError("the pathwise actor has no entropy penalty; ent_coef must be zero")
    if args.actor_mode != "pathwise_fisher" or args.critic_data not in {"fresh", "replay"}:
        raise ValueError("v40 uses one Fisher pathwise trust step; critic_data must be fresh or replay")
    if args.env_backend not in {"auto", "native", "threaded", "sync"}:
        raise ValueError("invalid environment backend")
    positive = (args.num_envs, args.num_steps, args.actor_gradient_passes, args.actor_gradient_batch_size,
                args.actor_cg_iterations, args.actor_kl_backtracks, args.actor_gain_trials, args.actor_validation_batch_size,
                args.hidden_dim, args.zs_dim, args.critic_batch_size, args.critic_updates_per_rollout,
                args.baseline_samples, args.next_value_samples, args.pathwise_samples, args.env_threads,
                args.target_refreshes_per_rollout, args.min_priority, args.max_grad_norm)
    if min(positive) <= 0 or not 0 <= args.lap_alpha <= 1:
        raise ValueError("batch dimensions and scales must be positive; LAP alpha must lie in [0,1]")
    if args.critic_updates_per_rollout % args.target_refreshes_per_rollout:
        raise ValueError("target_refreshes_per_rollout must divide critic_updates_per_rollout")
    args.batch_size = args.num_envs*args.num_steps
    if args.batch_size % args.actor_gradient_batch_size:
        raise ValueError("actor_gradient_batch_size must divide the full rollout evenly")
    args.minibatch_size = args.actor_gradient_batch_size
    if args.replay_capacity < args.batch_size or args.checkpoint_interval < 0:
        raise ValueError("replay capacity must fit a rollout; checkpoint interval must be nonnegative")
    return args


def make_training_env(args, run_name):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(args.env_id, args.num_envs, backend=backend,
                                  num_threads=min(args.env_threads, args.num_envs),
                                  capture_video=args.capture_video, run_name=run_name)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    return value


def optimizer_checkpoint_state(optimizer):
    # Captured Adam reads a persistent CUDA LR tensor. Store its current value
    # as a Python scalar so ordinary CUDA optimizers can reload the checkpoint
    # without retaining a CPU LR tensor after cpu_tree converts the payload.
    if optimizer is None:
        return None
    state = optimizer.state_dict()
    for group in state["param_groups"]:
        if isinstance(group["lr"], torch.Tensor):
            group["lr"] = float(group["lr"].detach().cpu())
    return state


def needs_prefit_snapshot(*, periodic, stopping, iteration, num_iterations):
    # The final full rollout usually stops below the requested timestep budget,
    # so a final checkpoint cannot depend on crossing a periodic threshold.
    return periodic or stopping or iteration == num_iterations


def prefit_snapshot(agent, trainer, actor_optimizer, global_step):
    return cpu_tree({
        "critic": agent.critic.state_dict(), "fixed_encoder": agent.fixed_encoder.state_dict(),
        "actor": agent.actor.state_dict(), "actor_encoder": agent.actor_encoder.state_dict(),
        "encoder": agent.encoder.state_dict(),
        "optimizers": {"actor": optimizer_checkpoint_state(actor_optimizer),
                       "critic": trainer.critic_optimizer.state_dict(),
                       "encoder": trainer.encoder_optimizer.state_dict()},
        "global_step": global_step, "target_version": trainer.target_version,
        "sampled_examples": trainer.sampled_examples, "critic_updates": trainer.updates,
        "training_history": trainer.history, "history_valid": trainer.updates > 0,
        "data_priorities": trainer.buffer.priority[:trainer.buffer.size],
    })


def checkpoint_payload(agent, trainer, actor_optimizer, args, obs_norm, rew_norm,
                       global_step, iteration, audit_batch, prefit, shuffle_state, actor_q_snapshot=None, actor_fisher_state=None):
    return cpu_tree({
        "version": 40, "implementation_sha256": IMPLEMENTATION_SHA256,
        "matched_v17_implementation_sha256": MATCHED_V17_SHA256,
        "actor_update": args.actor_mode,
        "actor_Q_source": "postfit_action_return_split_coordinates_fisher",
        "actor_audit_schema": "pathwise_fisher_trust_v18",
        "actor_controller_enabled": True,
        "actor_optimizer": "none_natural_proposal",
        "actor_budget_schedule": "fixed_joint_KL_no_actor_LR",
        "actor_fisher_state": actor_fisher_state,
        "actor_kl_constrained": True,
        "q_gain_gate_enabled": True,
        "observation_coordinates": {"policy": "stored_behavior_observations",
                                    "actor_zs": "actor_encoder_snapshot_of_stored_behavior_observations",
                                    "critic": "raw_states_normalized_with_frozen_end_of_rollout_stats",
                                    "critic_fit": "same_canonical_observation_pairs"},
        "actor_advantages_role": "diagnostic_only",
        "score_actor_audit_supported": False,
        "actor_ratio_role": "diagnostic_only",
        "actor_q_snapshot": actor_q_snapshot,
        "actor_q_snapshot_matches_audit": actor_q_snapshot is not None,
        "gradient_rules": {"critic": "unclipped_td7", "encoder": "unclipped_td7",
                           "actor": "global_l2_clip_of_accumulated_gradient_before_natural_solve", "actor_max_grad_norm": args.max_grad_norm},
        "reward_units": {
            "critic": "raw", "mc_baseline": "raw", "point_q": "raw",
            "actor_advantages": "raw_diagnostic_only",
            "gae_values": "normalized_frozen_owner_scale",
            "gae_rewards": "normalized_frozen_owner_scale_clipped_10",
            "gae_scale_snapshot": "end_of_rollout",
            "rollout_normalized_rewards": "normalized_time_varying_scale_clipped_10",
        },
        "software": {"torch": str(torch.__version__), "numpy": np.__version__, "gymnasium": gym.__version__},
        "agent": agent.state_dict(), "args": vars(args),
        "prefit": prefit, "prefit_matches_audit": prefit is not None,
        "audit_batch": audit_batch, "training_history": trainer.history,
        "data_priorities": trainer.buffer.priority[:trainer.buffer.size],
        "optimizers": {"actor": optimizer_checkpoint_state(actor_optimizer),
                       "critic": trainer.critic_optimizer.state_dict(),
                       "encoder": trainer.encoder_optimizer.state_dict()},
        "normalizers": {
            "obs_means": obs_norm.means.copy(), "obs_variances": obs_norm.variances.copy(),
            "obs_counts": obs_norm.counts.copy(), "reward_means": rew_norm.means.copy(),
            "reward_variances": rew_norm.variances.copy(), "reward_counts": rew_norm.counts.copy(),
            "discounted_returns": rew_norm.returns.copy(),
        },
        "counters": {"global_step": global_step, "iteration": iteration,
                     "critic_updates": trainer.updates, "sampled_examples": trainer.sampled_examples,
                     "target_version": trainer.target_version,
                     "buffer_size": trainer.buffer.size, "buffer_ptr": trainer.buffer.ptr},
        "target_bounds": {"minimum": trainer.min_target, "maximum": trainer.max_target,
                          "running_minimum": trainer.running_min, "running_maximum": trainer.running_max},
        "phase_targets": {"mode": args.critic_target, "td_lambda": args.td_lambda,
                          "refresh": f"{args.target_refreshes_per_rollout}_equal_segments_per_rollout",
                          "targets": trainer.targets[:trainer.buffer.size],
                          "bootstrap_before_clip": trainer.bootstrap_before[:trainer.buffer.size]},
        "actor_shuffle_state": shuffle_state,
    })


def save_checkpoint(run_dir, payload, reason):
    run_dir = Path(run_dir)
    path = run_dir/"checkpoint.pt"
    temporary = run_dir/"checkpoint.pt.tmp"
    payload["checkpoint_reason"] = reason
    torch.save(payload, temporary)
    os.replace(temporary, path)
    step = payload["counters"]["global_step"]
    archive = run_dir/f"checkpoint_{step}.pt"
    if not archive.exists():
        os.link(path, archive)
    print(f"checkpoint saved: {path} ({reason}, step={step})", flush=True)


def make_gae_fn(args):
    # The shared helper's reduce-overhead mode creates CUDA graph trees. Their
    # warmup/record paths clear global cuBLAS workspaces, including workspaces
    # referenced by our independently owned manual critic graph. Default-mode
    # Inductor keeps the shared Triton GAE kernel compiled without graph trees.
    return get_gae_fn(compiled=args.compile, mode="default", explicit_next_values=True)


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
    args.num_iterations = (args.total_timesteps-horizon*args.num_envs)//args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and one full rollout")
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs")/run_name
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {number: signal.signal(number, request_stop) for number in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for number, handler in previous_handlers.items():
            resources.callback(signal.signal, number, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n"+
                        "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        writer.add_text("actor_update", "One natural expected-Q trust step per rollout: ten fixed-parameter MC passes, "
                        "analytic full-rollout Beta Fisher, damped approximate CG, exact joint forward KL <= .03. "
                        "No actor Adam/LR/annealing, PPO clip, entropy or uncertainty. The maximum KL budget stays fixed. "
                        "Independent action MC rejects clearly negative frozen-Q gain; this is not a return guarantee. "
                        "Critic inputs use canonical fitting coordinates; policy inputs remain historical.")
        writer.add_text("adaptations", "Author TD7 SALE/critic/LAP/Huber; target nets and clip range refresh at the start of "
                        f"each of {args.target_refreshes_per_rollout} equal critic segments per rollout, and every row's {args.critic_target} target is precomputed for the segment from "
                        f"{args.next_value_samples} current stochastic Beta next-policy draws, replacing deterministic "
                        "target-policy smoothing. Actor is Beta over "
                        "cat(tanh(l0(obs)), zs) with zs from a frozen actor-encoder snapshot (TD7's actor input), "
                        "switched to the fixed encoder only at actor updates within the KL budget. TD7 critic and SALE encoder gradients are unclipped; "
                        "Actor gradients clip at 0.5. No uncertainty intervention.")
        writer.add_text("reward_units", "Critic/LAP/Huber/target bounds/Q actor advantages: raw environment reward. "
                        "GAE values and recomputed rewards: frozen end-of-rollout owner scale; rewards clip at 10. "
                        "If that clipping is active, scaled raw Q is not exactly the clipped-reward value.")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        capacity = args.batch_size if args.critic_data == "fresh" else args.replay_capacity
        buffer = LAPBuffer(capacity, agent.state_dim, agent.action_dim, device)
        trainer = CriticTrainer(agent, buffer, args, device)
        actor_trainer = ActorTrainer(agent, args, device)
        actor_optimizer = actor_trainer.optimizer
        rollout_statistics = graph_compile(agent.rollout_statistics) if args.compile else agent.rollout_statistics
        expected_value = graph_compile(agent.get_value) if args.compile else agent.get_value
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        if len(obs_shape) != 1:
            raise ValueError("SALE-Q expects flat observations")
        d = agent.action_dim
        host_actor = ZsHostActor(agent.actor, agent.actor_encoder, args.num_envs)
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        sample_actions = make_beta_sampler(args.num_envs, d, low, high)
        sampling_generator = np.random.default_rng(args.seed)

        def act(observations):
            logits = host_actor(observations)
            behavior_alpha, behavior_beta = beta_concentrations_host(logits)
            native, actions = sample_actions(logits, sampling_generator)
            if not np.isfinite(actions).all():
                raise FloatingPointError("actor produced nonfinite actions")
            return native, actions.reshape((args.num_envs,)+agent.action_shape), behavior_alpha, behavior_beta

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device,
            store_transition_observations=True, non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "native_actions": (d,),
                    "behavior_alpha": (d,), "behavior_beta": (d,),
                    "raw_observations": obs_shape, "raw_next": obs_shape,
                    "raw_rewards": (1,), "env_ids": (1,), "clusters": (1,)},
        )
        resources.callback(transfer.close)
        obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        env_ids = np.arange(args.num_envs, dtype=np.float32)[:, None]
        episode_ids = np.zeros((args.num_envs, 1), dtype=np.float32)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed+1)
        actor_metrics = actor_trainer.metrics_history
        actor_grad_norms = actor_trainer.gradient_norms
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm,
                                    act_fn=lambda obs: act(obs)[1], horizon=horizon,
                                    phase_offsets=phases, seed=args.seed)
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter()-start_time, global_step)
        next_checkpoint = args.checkpoint_interval
        interval_start, interval_step = time.perf_counter(), global_step
        audit_batch, prefit, shuffle_state, actor_q_snapshot = None, None, None, None
        last_saved_step, iteration = -1, 0

        for iteration in range(1, args.num_iterations+1):
            if stopping["signal"] is not None:
                break
            host_actor.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    observations = next_obs_np
                    raw_observations = obs_norm.raw.copy()
                    native, actions, behavior_alpha, behavior_beta = act(observations)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_transition = raw_transition_observations(raw_next, terminated, truncated, infos)
                    rewards = rew_norm.normalize(raw_rewards, terminated)
                    next_obs_np, transition = obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    transfer.push(
                        step, rewards, terminated, truncated, transition_observations=transition,
                        observations=observations, native_actions=native,
                        behavior_alpha=behavior_alpha, behavior_beta=behavior_beta,
                        raw_observations=raw_observations, raw_next=raw_transition,
                        raw_rewards=np.asarray(raw_rewards)[:, None], env_ids=env_ids,
                        clusters=episode_ids*args.num_envs+env_ids,
                    )
                episode_ids[:, 0] += np.logical_or(terminated, truncated)
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        value = float(info["episode"]["r"])
                        writer.add_scalar("charts/episodic_return", value, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        print(f"global_step={global_step}, episodic_return={value}")

            checkpoint_due = bool(args.checkpoint_interval and global_step >= next_checkpoint)
            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                trainer.set_normalizers(obs_norm, rew_norm)
                b_critic_obs, b_critic_next_obs = canonical_observation_pairs(
                    batch.fields["raw_observations"].flatten(0, 1),
                    batch.fields["raw_next"].flatten(0, 1), batch.fields["env_ids"].flatten(0, 1),
                    trainer.obs_means, trainer.obs_scales,
                )
                b_values, b_logprobs, b_alpha, b_beta, b_q_advantages, b_mc_se, b_point_q, b_mean_q = (
                    value.clone() for value in rollout_statistics(b_obs, b_native, b_critic_obs)
                )
                # Match the actual host sampling law, including FP32 host
                # concentration arithmetic, for both KL and old log-density.
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                b_logprobs = (Beta(b_alpha, b_beta, validate_args=False).log_prob(b_native)-agent.log_action_scale).sum(-1)
                next_values = expected_value(batch.transition_observations.flatten(0, 1), b_critic_next_obs).clone()
                reward_scale_snapshot = torch.as_tensor(
                    np.sqrt(rew_norm.variances+rew_norm.epsilon), device=device, dtype=torch.float32,
                )
                b_gae_values, b_gae_next_values, b_gae_rewards, b_gae_scales, gae_clip_fraction = normalized_gae_inputs(
                    b_values, next_values, batch.fields["raw_rewards"],
                    batch.fields["env_ids"], reward_scale_snapshot,
                )
                gae_advantages, returns = gae_fn(
                    b_gae_rewards.view(args.num_steps, args.num_envs),
                    b_gae_values.view(args.num_steps, args.num_envs),
                    batch.terminations, batch.truncations,
                    b_gae_next_values.view(args.num_steps, args.num_envs), args.gamma, args.gae_lambda,
                )
                b_returns, b_gae = returns.flatten().clone(), gae_advantages.flatten().clone()
                b_advantages = b_q_advantages  # diagnostic only; pathwise objective ignores these labels
                audit_batch = {name: value.flatten(0, 1).clone() for name, value in batch.fields.items()}
                audit_batch.update({
                    "next_observations": batch.transition_observations.flatten(0, 1).clone(),
                    "critic_observations": b_critic_obs.clone(),
                    "critic_next_observations": b_critic_next_obs.clone(),
                    "rewards": b_gae_rewards.clone(), "gae_rewards": b_gae_rewards.clone(),
                    "rollout_normalized_rewards": batch.rewards.flatten().clone(),
                    "gae_values": b_gae_values.clone(), "gae_next_values": b_gae_next_values.clone(),
                    "raw_next_values": next_values.clone(), "gae_reward_scales": b_gae_scales.clone(),
                    "terminations": batch.terminations.flatten().clone(),
                    "truncations": batch.truncations.flatten().clone(),
                    "alpha": b_alpha, "beta": b_beta, "old_logprobs": b_logprobs,
                    "point_q": b_point_q, "mean_action_q": b_mean_q, "mc_baseline": b_values,
                    "mc_baseline_se": b_mc_se, "actor_advantages": b_advantages,
                    "prefit_q_advantages": b_q_advantages.clone(),
                    "gae_advantages": b_gae, "gae_returns": b_returns,
                })
                prefit = None
                actor_q_snapshot = None
                capture_prefit = needs_prefit_snapshot(
                    periodic=checkpoint_due, stopping=stopping["signal"] is not None,
                    iteration=iteration, num_iterations=args.num_iterations,
                )
                shuffle_state = shuffle_generator.get_state() if capture_prefit else None
                if capture_prefit:
                    prefit = prefit_snapshot(agent, trainer, actor_optimizer, global_step)
                buffer.add(batch.fields, batch.terminations, batch.truncations,
                           fresh=args.critic_data == "fresh")
            if stopping["signal"] is not None:
                break

            actor_ready = trainer.updates > 0
            with timer.span("critic"):
                critic_metrics = trainer.train_rollout()
            with timer.span("actor_targets"), torch.no_grad():
                # The pathwise objective samples new actions from the current
                # actor and differentiates this post-fit canonical-state critic.
                # Refreshed stored Q advantages remain diagnostics only.
                post_values, _, _, _, post_advantages, post_se, post_point, post_mean = (
                    value.clone() for value in rollout_statistics(b_obs, b_native, b_critic_obs)
                )
                b_advantages = post_advantages
                audit_batch.update({
                    "actor_advantages": b_advantages, "postfit_q_advantages": post_advantages,
                    "postfit_mc_baseline": post_values, "postfit_mc_baseline_se": post_se,
                    "postfit_point_q": post_point, "postfit_mean_action_q": post_mean,
                })
                if capture_prefit:
                    actor_q_snapshot = cpu_tree({
                        "critic": agent.critic.state_dict(), "fixed_encoder": agent.fixed_encoder.state_dict(),
                        "actor": agent.actor.state_dict(), "actor_encoder": agent.actor_encoder.state_dict(),
                        "global_step": global_step,
                        "target_version": trainer.target_version, "critic_updates": trainer.updates,
                        "coordinate_schema": "stored_policy__canonical_end_of_rollout_critic",
                    })
            with timer.span("update"):
                updates = 0
                actor_metrics.zero_()
                actor_grad_norms.zero_()
                if not actor_ready:
                    actor_metrics[0, 1] = (Beta(b_alpha, b_beta, validate_args=False).entropy()+agent.log_action_scale).sum(-1).mean()
                if actor_ready:
                    updates = actor_trainer.train_rollout(
                        b_obs, b_native, b_logprobs, b_advantages, shuffle_generator,
                        critic_observations=b_critic_obs, old_alpha=b_alpha, old_beta=b_beta,
                        encoder_version=trainer.target_version,
                    )
            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dimensions = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                post_kl = post_kl_dimensions.sum()
                post_max_dimension_kl = post_kl_dimensions.max()
                total_concentration = alpha+beta
                physical_std = 2*(alpha*beta/(total_concentration.square()*(total_concentration+1))).sqrt()
                selection = b_obs[::max(1, args.batch_size//1024)]
                latent = agent.encoder.zs(selection)
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent-latent.mean(0)
                gram = centered.T@centered/max(1, latent.shape[0]-1)
                latent_rank = gram.trace().square()/gram.square().sum().clamp_min(1e-12)
                priorities = buffer.priority[:buffer.size]
                priority_ess = priorities.sum().square()/priorities.square().sum().clamp_min(1e-12)
                logged = gather_metrics({
                    **{f"critic/{name}": value for name, value in zip(trainer.metric_names, critic_metrics)},
                    "losses/policy_loss": actor_metrics[:max(1, updates), 0].mean(),
                    "losses/entropy": (Beta(alpha, beta, validate_args=False).entropy()+agent.log_action_scale).sum(-1).mean(),
                    "losses/approx_kl": actor_metrics[:max(1, updates), 2].mean(),
                    "policy/old_action_ratio_outside_band_fraction": actor_metrics[:max(1, updates), 3].mean(),
                    "losses/post_update_kl": post_kl,
                    "losses/post_update_max_dimension_kl": post_max_dimension_kl,
                    "policy/std_mean": physical_std.mean(), "policy/std_min": physical_std.min(),
                    "policy/concentration_mean": total_concentration.mean(),
                    "losses/explained_variance": explained_variance(b_gae_values, b_returns),
                    "gae/reward_clip_fraction": gae_clip_fraction,
                    "gae/reward_scale_mean": reward_scale_snapshot.mean(),
                    "gae/reward_scale_min": reward_scale_snapshot.min(),
                    "gae/reward_scale_max": reward_scale_snapshot.max(),
                    "grad/actor_preclip_norm": actor_grad_norms[:max(1, updates)].mean(),
                    "grad/actor_postclip_norm": actor_grad_norms[:max(1, updates)].clamp_max(args.max_grad_norm).mean(),
                    "sale/latent_variance": centered.square().mean(), "sale/latent_participation_rank": latent_rank,
                    "sale/fixed_encoder_lag": (latent-fixed_latent).square().mean(),
                    "sale/actor_encoder_lag": (fixed_latent-actor_latent).square().mean(),
                    "q/advantage_rms": b_q_advantages.square().mean().sqrt(),
                    "q/value_rms": b_point_q.square().mean().sqrt(),
                    "q/mc_baseline_se": b_mc_se.mean(), "q/point_minus_mean": (b_mean_q-b_values).mean(),
                    "q/advantage_label_mse": (b_q_advantages/b_gae_scales-b_gae).square().mean(),
                    "replay/priority_ess": priority_ess, "replay/priority_ess_fraction": priority_ess/buffer.size,
                    "targets/minimum": trainer.min_target, "targets/maximum": trainer.max_target,
                    **{f"targets/{name}": value for name, value in zip(trainer.target_stat_names, trainer.target_stats)},
                })
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("training/actor_updates", updates, global_step)
            writer.add_scalar("training/critic_sample_passes", args.critic_batch_size*args.critic_updates_per_rollout/args.batch_size, global_step)
            writer.add_scalar("training/critic_sampled_examples", trainer.sampled_examples, global_step)
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            writer.add_scalar("training/target_version", trainer.target_version, global_step)
            for name, value in actor_trainer.zs_report.items():
                if math.isfinite(value):
                    writer.add_scalar(f"actor/{name}", value, global_step)
            for name, value in actor_trainer.last_report.items():
                if isinstance(value, (float, int)) and math.isfinite(value):
                    writer.add_scalar(f"actor_trust/{name}", value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", global_step/(now-start_time), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step-interval_step)/(now-interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step/(now-start_time))}", flush=True)
            interval_start, interval_step = time.perf_counter(), global_step
            if args.save_model and (checkpoint_due or stopping["signal"] is not None):
                reason = "signal" if stopping["signal"] is not None else "periodic"
                save_checkpoint(run_dir, checkpoint_payload(agent, trainer, actor_optimizer, args, obs_norm,
                                rew_norm, global_step, iteration, audit_batch, prefit, shuffle_state, actor_q_snapshot, actor_trainer.controller_state_dict()), reason)
                last_saved_step = global_step
                while args.checkpoint_interval and next_checkpoint <= global_step:
                    next_checkpoint += args.checkpoint_interval
            if stopping["signal"] is not None:
                break

        if args.save_model and global_step != last_saved_step:
            reason = "signal" if stopping["signal"] is not None else "final"
            save_checkpoint(run_dir, checkpoint_payload(agent, trainer, actor_optimizer, args, obs_norm,
                            rew_norm, global_step, iteration, audit_batch, prefit, shuffle_state, actor_q_snapshot, actor_trainer.controller_state_dict()), reason)


if __name__ == "__main__":
    main()
