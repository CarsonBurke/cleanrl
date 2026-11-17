# On-policy Q + SALE pathwise KL v13: reparameterized Beta actor maximizes the
# current post-fit twin-mean Q through both raw actions and frozen SALE zsa.
# Persistent detached critic parameter views preserve action derivatives while
# leaving critic gradients and Adam state untouched. No entropy/KL penalty,
# PPO clipping, uncertainty gate, search, or planner enters this actor objective.
# V13 constrains full-rollout mean forward behavior-Beta KL to 0.03 by
# rerunning whole actor candidates at adapted LR with exact state/RNG rollback.
# Independent action-MC Q checks reject only clearly negative estimated gains.
# The optional score-Q control uses the same post-fit critic; GAE is a control.
# Author TD7 raw-reward, unclipped critic/encoder updates and staged targets
# remain; 1024 x 256 critic samples per rollout give sixteen sample passes.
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
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = True
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    encoder_lr: float = 3e-4
    num_envs: int = 16
    num_steps: int = 1024
    gamma: float = 0.99
    gae_lambda: float = 0.95
    actor_mode: str = "pathwise"
    """pathwise: reparameterized post-fit Q; q: post-fit score control; gae: fresh-return control"""
    actor_kl_target: float = 0.03
    actor_kl_margin: float = 1e-6
    actor_max_kl_trials: int = 6
    actor_validation_samples: int = 4
    actor_gain_se_multiplier: float = 2.0
    pathwise_samples: int = 1
    """independent reparameterized Beta draws per state and actor optimizer step"""
    critic_reward_units: str = "raw"
    """metadata: TD7 critic rewards, values and bounds are in environment units"""
    critic_data: str = "fresh"
    """fresh resets the data and priorities each rollout; replay retains both"""
    update_epochs: int = 10
    num_minibatches: int = 32
    norm_adv: bool = True
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    anneal_lr: bool = True
    max_grad_norm: float = 0.5
    """Actor only; TD7 critic and SALE encoder gradients are unclipped"""
    critic_gradient_rule: str = "unclipped_td7"
    encoder_gradient_rule: str = "unclipped_td7"
    hidden_dim: int = 256
    zs_dim: int = 256
    critic_batch_size: int = 256
    critic_updates_per_rollout: int = 1024
    target_update_samples: int = 64000
    """250 author-sized 256-row updates; measured in sampled examples"""
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    replay_capacity: int = 262144
    baseline_samples: int = 8
    next_policy_samples: int = 1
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
        # The actor is deliberately independent of SALE: frozen-encoder refreshes
        # must not change the behavior distribution between PPO updates.
        self.actor = nn.Sequential(
            layer_init(nn.Linear(self.state_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 2*d), std=0.01),
        )
        self.critic = Critic(self.state_dim, d, args.zs_dim, args.hidden_dim)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.encoder = Encoder(self.state_dim, d, args.zs_dim, args.hidden_dim)
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)

    def policy(self, observations):
        return (1.0+F.softplus(self.actor(observations))).chunk(2, -1)

    def q_values(self, observations, actions, *, target=False):
        encoder = self.fixed_encoder_target if target else self.fixed_encoder
        critic = self.critic_target if target else self.critic
        zs = encoder.zs(observations)
        return critic(observations, actions, encoder.zsa(zs, actions), zs)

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


class TrackingObsNorm(VectorObsNorm):
    """Retain raw current observations, including warmup's scheduled row resets."""

    def __init__(self, num_envs, obs_shape):
        super().__init__(num_envs, obs_shape)
        self.raw = np.empty((num_envs,) + tuple(obs_shape), dtype=np.float32)

    def normalize(self, observations, rows=None, out_dtype=np.float32):
        self.raw[slice(None) if rows is None else rows] = observations
        return super().normalize(observations, rows=rows, out_dtype=out_dtype)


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


class CriticTrainer:
    """A captured SALE/LAP/Huber update; target refreshes count sampled examples."""
    metric_names = (
        "encoder_loss", "critic_loss", "q_mean", "target_mean", "absolute_td",
        "priority_floor_fraction", "huber_linear_fraction", "target_clip_fraction",
        "encoder_pre_norm", "critic_pre_norm", "encoder_post_norm",
        "critic_post_norm", "critic_head_delta_rms", "encoder_readout_delta_rms",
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
        self.min_target = torch.zeros((), device=device)
        self.max_target = torch.zeros((), device=device)
        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)
        self.metrics = torch.zeros(len(self.metric_names), device=device)
        self.sampled_examples, self.updates, self.target_version = 0, 0, 0
        self.next_target_update = args.target_update_samples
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

    def _critic_loss(self, observations, actions, next_observations, rewards, terminations):
        agent, args = self.agent, self.args
        with torch.no_grad():
            alpha, beta = agent.policy(next_observations)
            native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1-1e-6)
            draws, batch, dim = native.shape
            repeated = next_observations.unsqueeze(0).expand(draws, -1, -1).reshape(draws*batch, -1)
            next_q = agent.q_values(repeated, (2*native-1).reshape(draws*batch, dim), target=True).min(1).values
            next_q = next_q.view(draws, batch).mean(0).unsqueeze(-1)
            if args.target_range:
                clipped = next_q.clamp(self.min_target, self.max_target)
                clip_fraction = (clipped != next_q).float().mean()
            else:
                clipped, clip_fraction = next_q, torch.zeros((), device=next_q.device)
            targets = rewards+args.gamma*(1-terminations)*clipped
            zs = agent.fixed_encoder.zs(observations)
            zsa = agent.fixed_encoder.zsa(zs, actions)
        prediction = agent.critic(observations, actions, zsa, zs)
        td = (prediction-targets).abs()
        loss = lap_huber(td, args.min_priority)
        return loss, td.detach(), targets.detach(), prediction.detach(), clip_fraction, next_q.detach(), clipped.detach()

    def _step(self):
        rows, indices, probabilities = self.buffer.sample(self.args.critic_batch_size)
        observations, actions, next_observations, rewards, terminations = normalize_rows(
            rows, self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales,
        )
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
        critic_loss, td, targets, prediction, clip_fraction, bootstrap_before, bootstrap_after = self.critic_loss_fn(
            observations, actions, next_observations, rewards, terminations,
        )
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
            torch.minimum(self.running_min, targets.min(), out=self.running_min)
            torch.maximum(self.running_max, targets.max(), out=self.running_max)
            metrics = torch.stack((
                encoder_loss.detach(), critic_loss.detach(), prediction.mean(), targets.mean(), td.mean(),
                (absolute_td <= self.args.min_priority).float().mean(),
                (td >= self.args.min_priority).float().mean(), clip_fraction,
                encoder_norm, critic_norm, encoder_norm, critic_norm,
                (self.agent.critic.head_weight-critic_before).square().mean().sqrt(),
                (self.agent.encoder.zs3.weight-encoder_before).square().mean().sqrt(),
            ))
            self.metrics.copy_(metrics)
            for name, value in (("observations", observations), ("actions", actions),
                                ("next_observations", next_observations), ("rewards", rewards),
                                ("terminations", terminations), ("targets", targets),
                                ("bootstrap_before_clip", bootstrap_before), ("bootstrap_after_clip", bootstrap_after),
                                ("probabilities", probabilities), ("indices", indices),
                                ("clusters", rows[:, self.buffer.fields["clusters"]])):
                self.history[name].index_copy_(0, self.history_position, value.detach().unsqueeze(0))
            self.history["target_versions"].index_copy_(0, self.history_position, self.version_tensor)
            self.history_position.add_(1).remainder_(self.args.critic_updates_per_rollout)

    def capture(self):
        self.graph = capture_steps(
            [self._step], optimizers=[self.encoder_optimizer, self.critic_optimizer],
            state_tensors=[self.buffer.priority, self.buffer.max_priority, self.running_min,
                           self.running_max, self.metrics, self.history_position, *self.history.values()],
        )[0]

    @torch.no_grad()
    def hard_update(self):
        # Copy OLD fixed encoder into its target before installing the newest one.
        self.agent.critic_target.load_state_dict(self.agent.critic.state_dict())
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.agent.fixed_encoder.load_state_dict(self.agent.encoder.state_dict())
        self.min_target.copy_(self.running_min)
        self.max_target.copy_(self.running_max)
        self.buffer.max_priority.copy_(self.buffer.priority.max())
        self.target_version += 1
        self.version_tensor.fill_(self.target_version)

    def train_rollout(self):
        if self.graph is None:
            self.capture()
        self.history_position.zero_()
        metrics = torch.zeros_like(self.metrics)
        for _ in range(self.args.critic_updates_per_rollout):
            self.graph.replay()
            metrics.add_(self.metrics)
            self.updates += 1
            self.sampled_examples += self.args.critic_batch_size
            if self.sampled_examples >= self.next_target_update:
                self.hard_update()
                self.next_target_update += self.args.target_update_samples
        return metrics/self.args.critic_updates_per_rollout


def score_actor_loss(agent, observations, native, old_logprobs, advantages, args):
    alpha, beta = agent.policy(observations)
    distribution = Beta(alpha, beta, validate_args=False)
    logprobs = (distribution.log_prob(native)-agent.log_action_scale).sum(-1)
    logratio = logprobs-old_logprobs
    ratio = logratio.exp()
    labels = advantages
    if args.norm_adv:
        labels = (labels-labels.mean())/(labels.std()+1e-8)
    surrogate = torch.maximum(-labels*ratio,
                              -labels*ratio.clamp(1-args.clip_coef, 1+args.clip_coef)).mean()
    entropy = (distribution.entropy()+agent.log_action_scale).sum(-1).mean()
    loss = surrogate-args.ent_coef*entropy
    with torch.no_grad():
        approximate_kl = ((ratio-1)-logratio).mean()
        clip_fraction = ((ratio-1).abs() > args.clip_coef).float().mean()
    return loss, torch.stack((loss.detach(), entropy.detach(), approximate_kl, clip_fraction))


def pathwise_actor_loss(agent, observations, old_native, old_logprobs, args, critic_view=None,
                        critic_observations=None):
    """Negative current-policy Q expectation; stored actions only diagnose drift."""
    if critic_view is None:
        critic_view = ActorQView(agent)
    critic_observations = observations if critic_observations is None else critic_observations
    alpha, beta = agent.policy(observations)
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
    if args.actor_mode == "pathwise":
        return pathwise_actor_loss(agent, observations, native, old_logprobs, args, critic_view, critic_observations)
    return score_actor_loss(agent, observations, native, old_logprobs, advantages, args)


class ActorTrainer:
    """One manually captured actor step with stable input, LR and optimizer storage."""

    def __init__(self, agent, args, device):
        self.agent, self.args = agent, args
        self.parameters = tuple(agent.actor.parameters())
        self.learning_rate = torch.full((), args.actor_lr, device=device)
        self.optimizer = torch.optim.Adam(self.parameters, lr=self.learning_rate, eps=1e-5, fused=True)
        self.observations = torch.empty(args.batch_size, agent.state_dim, device=device)
        self.critic_observations = torch.empty_like(self.observations)
        self.native_actions = torch.empty(args.batch_size, agent.action_dim, device=device)
        self.old_logprobs = torch.empty(args.batch_size, device=device)
        self.advantages = torch.empty(args.batch_size, device=device)
        self.indices = torch.arange(args.minibatch_size, device=device)
        self.history_position = torch.zeros(1, device=device, dtype=torch.long)
        self.max_updates = args.update_epochs*args.num_minibatches
        self.metrics_history = torch.zeros(self.max_updates, 4, device=device)
        self.gradient_norms = torch.zeros(self.max_updates, device=device)
        self.graph = None
        self.critic_view = ActorQView(agent)

        def objective(observations, native, old_logprobs, advantages, critic_observations):
            return actor_loss(agent, observations, native, old_logprobs, advantages, args,
                              self.critic_view, critic_observations)

        self.objective = graph_compile(objective) if args.compile else objective

    def set_learning_rate(self, value):
        # Replacing optimizer.param_groups[0]['lr'] would leave the captured
        # Adam kernel reading its original storage. Change the scalar in place.
        self.learning_rate.fill_(value)

    def load_rollout(self, observations, native_actions, old_logprobs, advantages, critic_observations=None):
        self.observations.copy_(observations)
        self.critic_observations.copy_(observations if critic_observations is None else critic_observations)
        self.native_actions.copy_(native_actions)
        self.old_logprobs.copy_(old_logprobs)
        self.advantages.copy_(advantages)
        self.history_position.zero_()
        self.metrics_history.zero_()
        self.gradient_norms.zero_()

    def _step(self):
        observations = self.observations.index_select(0, self.indices)
        critic_observations = self.critic_observations.index_select(0, self.indices)
        native = self.native_actions.index_select(0, self.indices)
        old_logprobs = self.old_logprobs.index_select(0, self.indices)
        advantages = self.advantages.index_select(0, self.indices)
        self.optimizer.zero_grad(set_to_none=False)
        loss, metrics = self.objective(observations, native, old_logprobs, advantages, critic_observations)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.parameters, self.args.max_grad_norm, foreach=True)
        self.optimizer.step()
        with torch.no_grad():
            self.metrics_history.index_copy_(0, self.history_position, metrics.unsqueeze(0))
            self.gradient_norms.index_copy_(0, self.history_position, norm.reshape(1))
            self.history_position.add_(1).remainder_(self.max_updates)

    def capture(self):
        self.graph = capture_steps(
            [self._step], optimizers=[self.optimizer],
            state_tensors=[self.metrics_history, self.gradient_norms, self.history_position],
        )[0]

    def step(self, indices):
        self.indices.copy_(indices)
        if self.graph is None:
            self.capture()
        self.graph.replay()

    def train_rollout(self, observations, native_actions, old_logprobs, advantages, generator,
                      critic_observations=None):
        self.load_rollout(observations, native_actions, old_logprobs, advantages, critic_observations)
        updates = 0
        for _ in range(self.args.update_epochs):
            for indices in device_minibatches(self.args.batch_size, self.args.minibatch_size,
                                              self.observations.device, generator):
                self.step(indices)
                updates += 1
        return updates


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


class KLActorTrainer(ActorTrainer):
    """Whole-burst LR line search, with exact actor/Adam/RNG rollback.

    Candidate learning is the unchanged captured actor optimizer. Acceptance
    checks every rollout state. LR scaling proposes a new candidate, never
    certifies one: nonlinear policy KL is measured again after each rerun.
    """
    def __init__(self, agent, args, device):
        super().__init__(agent, args, device)
        self.nominal_learning_rate = float(args.actor_lr)
        self.lr_multiplier = 1.0
        self.burst_number = 0
        self.last_report = {}
        self.validation_generator = torch.Generator(device=device)
        self.policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        self.validation_q = graph_compile(self.critic_view.__call__) if args.compile else self.critic_view
        self._rollback_tensors = None
        self._rollback_copies = None

    def set_learning_rate(self, value):
        self.nominal_learning_rate = float(value)
        super().set_learning_rate(self.nominal_learning_rate*self.lr_multiplier)

    def _ensure_rollback_storage(self):
        if self._rollback_tensors is None:
            tensors = [*self.parameters, *[p.grad for p in self.parameters if p.grad is not None],
                       self.learning_rate, self.metrics_history, self.gradient_norms, self.history_position]
            for state in self.optimizer.state.values():
                tensors.extend(value for value in state.values() if isinstance(value, torch.Tensor))
            self._rollback_tensors = list({id(value): value for value in tensors}.values())
            self._rollback_copies = [value.detach().clone() for value in self._rollback_tensors]

    @torch.no_grad()
    def _save_state(self):
        self._ensure_rollback_storage()
        for saved, value in zip(self._rollback_copies, self._rollback_tensors):
            saved.copy_(value)

    @torch.no_grad()
    def _restore_state(self):
        for value, saved in zip(self._rollback_tensors, self._rollback_copies):
            value.copy_(saved)

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, validation_seed):
        """Independent action MC at fixed rollout states; not held-out states.

        Resetting this isolated generator couples before/after values, not
        derivatives. It is not a finite-difference test of Gamma gradients.
        """
        count = self.args.actor_validation_samples
        n, dim = reference_alpha.shape
        repeated = self.critic_observations[None].expand(count, -1, -1).reshape(count*n, -1)
        values = []
        for alpha, beta in ((reference_alpha, reference_beta), (candidate_alpha, candidate_beta)):
            self.validation_generator.manual_seed(validation_seed)
            concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
            native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
            native = native.clamp(1e-6, 1-1e-6)
            q = self.validation_q(repeated, (2*native-1).reshape(count*n, dim)).mean(-1)
            values.append(q.view(count, n).double())
        paired = values[1]-values[0]
        gain = paired.mean()
        # States are fixed. Only the independent action draws are randomized.
        sem = (paired.var(0, unbiased=True).sum()/count).sqrt()/n
        return gain, sem

    def _run_candidate(self, generator):
        self.metrics_history.zero_()
        self.gradient_norms.zero_()
        self.history_position.zero_()
        count = 0
        for _ in range(self.args.update_epochs):
            for indices in device_minibatches(self.args.batch_size, self.args.minibatch_size,
                                              self.observations.device, generator):
                self.step(indices)
                count += 1
        return count

    def _measure_kl(self, old_alpha, old_beta, alpha, beta):
        dimensions = exact_beta_kl_dimensions(old_alpha, old_beta, alpha, beta)
        joint, maximum = float(dimensions.sum()), float(dimensions.max())
        return joint, joint, maximum

    def controller_state_dict(self):
        return {"lr_multiplier": self.lr_multiplier, "nominal_learning_rate": self.nominal_learning_rate,
                "burst_number": self.burst_number, "last_report": self.last_report,
                "kl_direction": "behavior_Beta||candidate_Beta", "kl_scope": "joint",
                "kl_reduction": "sum(state_mean_KL_by_dimension)",
                "limit": self.args.actor_kl_target, "numerical_margin": self.args.actor_kl_margin,
                "objective_check": "reject only gain < -multiplier*paired_action_MC_SE at fixed rollout states",
                "retry_policy": "restore actor/Adam/LR/gradient/metric tensors in place and reset CUDA+shuffle RNG; rerun"}

    def train_rollout(self, observations, native_actions, old_logprobs, advantages, generator,
                      old_alpha=None, old_beta=None, critic_observations=None):
        self.load_rollout(observations, native_actions, old_logprobs, advantages, critic_observations)
        if self.graph is None:
            self.capture()
        if old_alpha is None or old_beta is None:
            with torch.no_grad():
                old_alpha, old_beta = (value.clone() for value in self.policy_statistics(self.observations))
        with torch.no_grad():
            initial_alpha, initial_beta = self.policy_statistics(self.observations)
            initial_kl, _, _ = self._measure_kl(old_alpha, old_beta, initial_alpha, initial_beta)
        if not math.isfinite(initial_kl) or initial_kl > self.args.actor_kl_target-self.args.actor_kl_margin:
            raise ValueError("the supplied behavior law is already outside the actor KL budget")
        self._save_state()
        cuda_rng = torch.cuda.get_rng_state(self.observations.device)
        shuffle_rng = generator.get_state()
        starting_multiplier = self.lr_multiplier
        nominal = self.nominal_learning_rate
        trial_lr = nominal*starting_multiplier
        limit = self.args.actor_kl_target-self.args.actor_kl_margin
        validation_seed = self.args.seed+1700003+1009*self.burst_number
        self.burst_number += 1
        attempts = []
        accepted = False
        accepted_updates = 0
        for trial in range(self.args.actor_max_kl_trials):
            self._restore_state()
            generator.set_state(shuffle_rng)
            torch.cuda.set_rng_state(cuda_rng, self.observations.device)
            super().set_learning_rate(trial_lr)
            count = self._run_candidate(generator)
            with torch.no_grad():
                alpha, beta = self.policy_statistics(self.observations)
                measured_kl, joint_kl, max_dimension_kl = self._measure_kl(old_alpha, old_beta, alpha, beta)
                if math.isfinite(measured_kl) and measured_kl <= limit:
                    gain, sem = self.expected_q_gain(old_alpha, old_beta, alpha, beta, validation_seed)
                    gain, sem = float(gain), float(sem)
                else:
                    gain, sem = math.nan, math.nan
            feasible = math.isfinite(measured_kl) and measured_kl <= limit
            good_gain = math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier*sem
            attempts.append({"trial": trial, "learning_rate": trial_lr, "kl": measured_kl,
                             "estimated_q_gain": gain, "paired_action_mc_se": sem,
                             "kl_feasible": feasible, "gain_accepted": good_gain})
            if feasible and good_gain:
                # Recheck the actual final policy, rather than infer feasibility
                # from the LR scaling model or a parameter interpolation.
                with torch.no_grad():
                    alpha, beta = self.policy_statistics(self.observations)
                    final_kl, joint_kl, max_dimension_kl = self._measure_kl(old_alpha, old_beta, alpha, beta)
                if math.isfinite(final_kl) and final_kl <= limit:
                    accepted, accepted_updates = True, count
                    measured_kl = final_kl
                    # Regrow after an underused budget; never exceed the
                    # nominal annealed base rate. Do not overwrite accepted LR.
                    accepted_scale = trial_lr/nominal if nominal > 0 else 0.
                    self.lr_multiplier = min(1., accepted_scale*math.sqrt(limit/max(final_kl, 1e-15)))
                    break
            if math.isfinite(measured_kl) and measured_kl > limit:
                shrink = min(.95, math.sqrt(limit/measured_kl))
            else:
                shrink = .5
            trial_lr *= shrink
        if not accepted:
            self._restore_state()
            generator.set_state(shuffle_rng)
            torch.cuda.set_rng_state(cuda_rng, self.observations.device)
            self.lr_multiplier = starting_multiplier
            with torch.no_grad():
                alpha, beta = self.policy_statistics(self.observations)
                measured_kl, joint_kl, max_dimension_kl = self._measure_kl(old_alpha, old_beta, alpha, beta)
            gain, sem = 0., 0.
        self.last_report = {
            "accepted": int(accepted), "skipped": int(not accepted), "trials": len(attempts),
            "rejected_trials": len(attempts)-int(accepted), "accepted_updates": accepted_updates,
            "attempted_updates": len(attempts)*self.max_updates,
            "measured_kl": measured_kl, "constraint_kl": measured_kl,
            "joint_kl": joint_kl, "max_dimension_kl": max_dimension_kl,
            "budget_utilization": measured_kl/self.args.actor_kl_target,
            "accepted_learning_rate": float(self.learning_rate) if accepted else 0.,
            "optimizer_learning_rate": float(self.learning_rate), "nominal_learning_rate": nominal,
            "next_lr_multiplier": self.lr_multiplier, "estimated_q_gain": gain,
            "paired_action_mc_se": sem, "validation_seed": validation_seed, "attempts": attempts,
        }
        return accepted_updates


def validate_args(args):
    if not (0 < args.actor_kl_target <= .03 and 0 <= args.actor_kl_margin < args.actor_kl_target):
        raise ValueError("the hard actor KL budget must lie in (0,0.03], with a smaller nonnegative margin")
    if args.actor_max_kl_trials < 1 or args.actor_validation_samples < 2 or args.actor_gain_se_multiplier < 0:
        raise ValueError("invalid KL trial or action-MC validation budget")
    if not args.cuda:
        raise ValueError("SALE-Q requires CUDA")
    if (args.critic_gradient_rule, args.encoder_gradient_rule) != ("unclipped_td7", "unclipped_td7"):
        raise ValueError("v11 preserves the unclipped author TD7 critic/encoder gradient rule")
    if args.critic_reward_units != "raw":
        raise ValueError("v11 is the raw-reward TD7 control; critic_reward_units must be raw")
    if args.actor_mode == "pathwise" and args.ent_coef != 0.:
        raise ValueError("the pathwise actor has no entropy penalty; ent_coef must be zero")
    if args.actor_mode not in {"pathwise", "q", "gae"} or args.critic_data not in {"fresh", "replay"}:
        raise ValueError("invalid actor mode or critic data source")
    if args.env_backend not in {"auto", "native", "threaded", "sync"}:
        raise ValueError("invalid environment backend")
    positive = (args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs,
                args.hidden_dim, args.zs_dim, args.critic_batch_size, args.critic_updates_per_rollout,
                args.target_update_samples, args.baseline_samples, args.next_policy_samples, args.pathwise_samples, args.env_threads,
                args.min_priority, args.max_grad_norm)
    if min(positive) <= 0 or not 0 <= args.lap_alpha <= 1:
        raise ValueError("batch dimensions and scales must be positive; LAP alpha must lie in [0,1]")
    args.batch_size = args.num_envs*args.num_steps
    if args.batch_size % args.num_minibatches:
        raise ValueError("batch_size must divide evenly into actor minibatches")
    args.minibatch_size = args.batch_size//args.num_minibatches
    if args.norm_adv and args.minibatch_size < 2:
        raise ValueError("normalized actor advantages need at least two examples")
    if args.target_update_samples % args.critic_batch_size:
        raise ValueError("target_update_samples must be divisible by critic_batch_size")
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
        "actor": agent.actor.state_dict(), "encoder": agent.encoder.state_dict(),
        "optimizers": {"actor": optimizer_checkpoint_state(actor_optimizer),
                       "critic": trainer.critic_optimizer.state_dict(),
                       "encoder": trainer.encoder_optimizer.state_dict()},
        "global_step": global_step, "target_version": trainer.target_version,
        "sampled_examples": trainer.sampled_examples, "critic_updates": trainer.updates,
        "training_history": trainer.history, "history_valid": trainer.updates > 0,
        "data_priorities": trainer.buffer.priority[:trainer.buffer.size],
    })


def checkpoint_payload(agent, trainer, actor_optimizer, args, obs_norm, rew_norm,
                       global_step, iteration, audit_batch, prefit, shuffle_state, actor_q_snapshot=None,
                       actor_trust_region=None):
    return cpu_tree({
        "version": 13, "implementation_sha256": IMPLEMENTATION_SHA256,
        "actor_update": args.actor_mode,
        "actor_Q_source": "postfit_action_return_split_coordinates" if args.actor_mode in {"pathwise", "q"} else "prefit_value_split_coordinates",
        "observation_coordinates": {"policy": "stored_behavior_observations",
                                    "critic": "raw_states_normalized_with_frozen_end_of_rollout_stats",
                                    "critic_fit": "same_canonical_observation_pairs"},
        "actor_advantages_role": "diagnostic_only" if args.actor_mode == "pathwise" else "score_surrogate",
        "score_actor_audit_supported": args.actor_mode != "pathwise",
        "actor_ratio_role": "diagnostic_only" if args.actor_mode == "pathwise" else "ppo_surrogate",
        "actor_q_snapshot": actor_q_snapshot,
        "actor_q_snapshot_matches_audit": actor_q_snapshot is not None,
        "actor_trust_region": actor_trust_region,
        "gradient_rules": {"critic": "unclipped_td7", "encoder": "unclipped_td7",
                           "actor": "global_l2_clip", "actor_max_grad_norm": args.max_grad_norm},
        "reward_units": {
            "critic": "raw", "mc_baseline": "raw", "point_q": "raw",
            "actor_advantages": "raw" if args.actor_mode in {"pathwise", "q"} else "normalized_frozen_owner_scale",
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
                     "next_target_update": trainer.next_target_update,
                     "buffer_size": trainer.buffer.size, "buffer_ptr": trainer.buffer.ptr},
        "target_bounds": {"minimum": trainer.min_target, "maximum": trainer.max_target,
                          "running_minimum": trainer.running_min, "running_maximum": trainer.running_max},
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
        writer.add_text("actor_update", "Pathwise maximizes current post-fit twin-mean Q using Beta.rsample; "
                        "stored actor advantages and old-action ratios are diagnostics only in pathwise mode. "
                        "The q score control also uses post-fit frozen Q. No score-based actor audit applies to pathwise.")
        writer.add_text("adaptations", "Author TD7 SALE/critic/LAP/Huber/staged targets; current stochastic Beta "
                        "next-policy draws replace deterministic target-policy smoothing. Actor is state-only Beta, "
                        "independent of SALE. TD7 critic and SALE encoder gradients are unclipped; "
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
        actor_trainer = KLActorTrainer(agent, args, device)
        actor_optimizer = actor_trainer.optimizer
        rollout_statistics = graph_compile(agent.rollout_statistics) if args.compile else agent.rollout_statistics
        expected_value = graph_compile(agent.get_value) if args.compile else agent.get_value
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        if len(obs_shape) != 1:
            raise ValueError("SALE-Q expects flat observations")
        d = agent.action_dim
        host_actor = make_host_mirror(agent.actor, args.num_envs)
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
            fraction = 1-(iteration-1)/args.num_iterations if args.anneal_lr else 1.
            actor_trainer.set_learning_rate(args.actor_lr*fraction)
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
                b_advantages = b_q_advantages if args.actor_mode in {"pathwise", "q"} else b_gae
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
                # Both Q actor estimators see the SAME post-fit critic. Only the
                # score control consumes these frozen labels; pathwise samples
                # new actions and differentiates Q directly during every step.
                if args.actor_mode in {"pathwise", "q"}:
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
                        "actor": agent.actor.state_dict(), "global_step": global_step,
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
                        old_alpha=b_alpha, old_beta=b_beta, critic_observations=b_critic_obs,
                    )
            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dimensions = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                post_kl = post_kl_dimensions.sum()
                post_max_dimension_kl = post_kl_dimensions.max()
                post_constraint_kl = post_kl
                total_concentration = alpha+beta
                physical_std = 2*(alpha*beta/(total_concentration.square()*(total_concentration+1))).sqrt()
                selection = b_obs[::max(1, args.batch_size//1024)]
                latent = agent.encoder.zs(selection)
                fixed_latent = agent.fixed_encoder.zs(selection)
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
                    **({"policy/old_action_ratio_outside_band_fraction": actor_metrics[:max(1, updates), 3].mean()}
                       if args.actor_mode == "pathwise" else
                       {"losses/clipfrac": actor_metrics[:max(1, updates), 3].mean()}),
                    "losses/post_update_kl": post_kl,
                    "losses/post_update_max_dimension_kl": post_max_dimension_kl,
                    "losses/post_update_constraint_kl": post_constraint_kl,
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
                    "q/advantage_rms": b_q_advantages.square().mean().sqrt(),
                    "q/value_rms": b_point_q.square().mean().sqrt(),
                    "q/mc_baseline_se": b_mc_se.mean(), "q/point_minus_mean": (b_mean_q-b_values).mean(),
                    "q/advantage_label_mse": (b_q_advantages/b_gae_scales-b_gae).square().mean(),
                    "replay/priority_ess": priority_ess, "replay/priority_ess_fraction": priority_ess/buffer.size,
                    "targets/minimum": trainer.min_target, "targets/maximum": trainer.max_target,
                })
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            if actor_ready:
                for name, value in actor_trainer.last_report.items():
                    if isinstance(value, (int, float)) and math.isfinite(value):
                        writer.add_scalar(f"trust_region/{name}", value, global_step)
            writer.add_scalar("training/actor_updates", updates, global_step)
            writer.add_scalar("training/critic_sample_passes", args.critic_batch_size*args.critic_updates_per_rollout/args.batch_size, global_step)
            writer.add_scalar("training/critic_sampled_examples", trainer.sampled_examples, global_step)
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            writer.add_scalar("training/target_version", trainer.target_version, global_step)
            writer.add_scalar("charts/learning_rate", float(actor_trainer.learning_rate), global_step)
            writer.add_scalar("charts/nominal_learning_rate", args.actor_lr*fraction, global_step)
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
