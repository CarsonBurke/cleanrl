# On-policy Q contrast advantage v5: independent state value and action-contrast trunks.
# Q(s,a;pi_ref) = V(s) + c(s) . [phi(a)-E_pi_ref phi], with analytic Beta moments.
# V learns fresh frozen-V lambda returns; the Q advantage learns their centered
# residual, so state-value error cannot dominate its representation gradients.
# Reference-policy moments stay fixed during each fit/update; recentering later
# changes only a state baseline. Pure-Q actors still use only learned Q contrasts.
# Trajectory-cluster uncertainty and the reward-invariant actor objective follow v4.
# Frozen previous-rollout contrast fits avoid same-batch actor-target leakage.
import copy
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

from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import device_minibatches, explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    learning_rate: float = 0.0024
    num_envs: int = 16
    num_steps: int = 1024
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 1
    update_epochs: int = 10
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    actor_mode: str = "q"
    """q: integrated Q; cv: residual-corrected Q; ppo: fresh-return PPO"""
    q_target: str = "lambda"
    """lambda: fresh frozen-V GAE advantages; td: one-step V residual (also replay)"""
    critic_data: str = "fresh"
    """fresh: discard data after each rollout; replay: uniform raw-transition replay"""
    confidence: float = 1.0
    """standard errors removed from signed local Q coefficients; 0 is the matched control"""
    posterior_precision: float = 1.0
    """ridge precision of the frozen-feature linear Q fit around its neural prior"""
    critic_features: int = 16
    replay_capacity: int = 262144
    q_kl_coef: float = 1.0
    """dimensionless multiplier of the signal-scaled analytic Beta KL penalty"""
    policy_kl_scale: float = 0.02
    """small-step KL scale for penalty initialization; measured KL is not hard-bounded"""
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    save_model: bool = False
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def layer_init(layer, std=math.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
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


class ResidualHostMirror:
    """Compose fused FP32 stage mirrors without changing shared implementations.

    Stage outputs are permanent buffers; copy the first before calling the
    second, and add into our own permanent buffer before evaluating the head.
    """

    def __init__(self, actor, num_envs):
        self.first = make_host_mirror(actor.first, num_envs)
        self.second = make_host_mirror(actor.second, num_envs)
        self.head = make_host_mirror(actor.head, num_envs)
        self.hidden = np.empty((num_envs, 64), dtype=np.float32)
        self.branch = np.empty_like(self.hidden)
        self.squared = np.empty_like(self.hidden)
        self.norm = np.empty((num_envs, 1), dtype=np.float32)
        self.actor = actor
        self.readout_gain = np.empty(actor.readout_gain.numel(), dtype=np.float32)
        self.refresh()

    def refresh(self):
        self.first.refresh()
        self.second.refresh()
        self.head.refresh()
        np.copyto(self.readout_gain, self.actor.readout_gain.detach().cpu().numpy())

    def _normalize(self, values):
        np.multiply(values, values, out=self.squared)
        np.sum(self.squared, axis=1, keepdims=True, out=self.norm)
        np.sqrt(self.norm, out=self.norm)
        # Match F.normalize's zero-vector definition, including its epsilon.
        np.maximum(self.norm, np.float32(1e-12), out=self.norm)
        np.divide(values, self.norm, out=values)

    def __call__(self, observations):
        np.copyto(self.hidden, self.first(observations))
        self._normalize(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.branch)
        np.copyto(self.branch, self.second(self.branch))
        self._normalize(self.branch)
        np.add(self.hidden, self.branch, out=self.hidden)
        self._normalize(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.hidden)
        output = self.head(self.hidden)
        np.multiply(output, self.readout_gain, out=output)
        return output



def action_basis(native_actions, pair_left, pair_right):
    """Physical-action polynomial [1, x, P2(x), x_i x_j], x in [-1, 1]."""
    x = 2.0 * native_actions - 1.0
    return torch.cat((torch.ones_like(x[:, :1]), x, 0.5 * (3.0 * x.square() - 1.0),
                      x[:, pair_left] * x[:, pair_right]), dim=-1)


def policy_moments(alpha, beta, pair_left, pair_right):
    """Exact expectation of action_basis under independent Beta factors."""
    total = alpha + beta
    eu = alpha / total
    eu2 = alpha * (alpha + 1.0) / (total * (total + 1.0))
    ex = 2.0 * eu - 1.0
    ex2 = 4.0 * eu2 - 4.0 * eu + 1.0
    return torch.cat((torch.ones_like(ex[:, :1]), ex, 0.5 * (3.0 * ex2 - 1.0),
                      ex[:, pair_left] * ex[:, pair_right]), dim=-1)


class PolynomialQ(nn.Module):
    """One state representation and a linear readout per action-polynomial coefficient."""

    def __init__(self, observation_dim, action_dim, feature_dim=16):
        super().__init__()
        self.feature_dim = feature_dim
        self.trunk = ResidualMLP(observation_dim, feature_dim, output_std=1.0)
        self.head = nn.Linear(feature_dim, 1 + 2 * action_dim + action_dim * (action_dim - 1) // 2)
        layer_init(self.head, std=0.01)
        with torch.no_grad():
            self.head.weight[0].mul_(100.0)

    def features(self, observations):
        return math.sqrt(self.feature_dim) * F.normalize(self.trunk(observations), dim=-1)

    def coefficients(self, observations):
        return self.head(self.features(observations))

    def forward(self, observations):
        return self.coefficients(observations)


def beta_raw_moments(alpha, beta):
    """First four moments of x=2u-1. FP64 avoids narrow-policy cancellation."""
    a, total = alpha.double(), (alpha + beta).double()
    u1 = a / total
    u2 = u1 * (a + 1) / (total + 1)
    u3 = u2 * (a + 2) / (total + 2)
    u4 = u3 * (a + 3) / (total + 3)
    return (2*u1 - 1, 4*u2 - 4*u1 + 1,
            8*u3 - 12*u2 + 6*u1 - 1,
            16*u4 - 32*u3 + 24*u2 - 8*u1 + 1)


def local_action_coordinates(alpha, beta):
    """Orthonormal degree-one/two coordinates under the frozen behavior Beta."""
    mean, second, third, fourth = beta_raw_moments(alpha, beta)
    variance = (second - mean.square()).clamp_min(1e-14)
    regression = (third - second*mean) / variance
    quadratic_variance = (fourth - second.square() - regression.square()*variance).clamp_min(1e-20)
    return tuple(x.float() for x in (mean, second, variance.sqrt(), regression, quadratic_variance.sqrt()))


def local_moments(alpha, beta, coordinates, left, right):
    """Expected centered action features; exactly zero at the behavior policy."""
    mean, second, scale, regression, quadratic_scale = coordinates
    current_mean, current_second, _, _ = beta_raw_moments(alpha, beta)
    change = current_mean.float() - mean
    linear = change / scale
    quadratic = (current_second.float() - second - regression*change) / quadratic_scale
    return torch.cat((linear, quadratic, linear[:, left]*linear[:, right]), -1)


def local_samples(native_actions, coordinates, left, right):
    mean, second, scale, regression, quadratic_scale = coordinates
    physical = 2*native_actions - 1
    change = physical - mean
    linear = change / scale
    quadratic = (physical.square() - second - regression*change) / quadratic_scale
    return torch.cat((linear, quadratic, linear[:, left]*linear[:, right]), -1)


def action_evidence(alpha, beta, native, advantages, local_coefficients):
    """Noisy held-out return evidence for the actor's mean/concentration directions."""
    mean, _, scale, regression, quadratic_scale = local_action_coordinates(alpha, beta)
    total = alpha + beta
    probability = alpha / total
    dmean = 2*probability*(1-probability)
    dsecond_mean = 2*mean*dmean + 4*probability*(1-probability)*(1-2*probability)/(total+1)
    dsecond_concentration = -scale.square()*total/(total+1)
    d = alpha.shape[-1]
    predicted_mean = (local_coefficients[:, :d]*dmean/scale +
                      local_coefficients[:, d:2*d]*(dsecond_mean-regression*dmean)/quadratic_scale)
    predicted_concentration = local_coefficients[:, d:2*d]*dsecond_concentration/quadratic_scale
    centered_log_u = native.log() - torch.digamma(alpha) + torch.digamma(total)
    centered_log_complement = torch.log1p(-native) - torch.digamma(beta) + torch.digamma(total)
    score_mean = alpha*beta/total*(centered_log_u-centered_log_complement)
    score_concentration = alpha*centered_log_u + beta*centered_log_complement
    observed_mean = advantages.unsqueeze(-1)*score_mean
    observed_concentration = advantages.unsqueeze(-1)*score_concentration

    def cosine(observed, predicted):
        return (observed*predicted).mean() / (
            observed.square().mean()*predicted.square().mean()).clamp_min(1e-20).sqrt()

    return torch.stack((cosine(observed_mean, predicted_mean),
                        cosine(observed_concentration, predicted_concentration),
                        observed_concentration.mean(), predicted_concentration.mean()))


@torch.no_grad()
def ridge_posterior(state_features, action_features, targets, prior, clusters, precision):
    """Ridge mean and trajectory-cluster sandwich uncertainty of a linear Q head.

    State features and neural prior must be frozen before seeing this batch's
    targets. This is conditional uncertainty, not a posterior over the encoder.
    The ridge-prior term retains uncertainty in unidentified directions.
    """
    dtype = state_features.dtype
    # Solves are small; FP64 preserves positive definiteness for correlated features.
    design = (action_features.unsqueeze(-1)*state_features.unsqueeze(1)).flatten(1).double()
    targets, prior = targets.double(), prior.double()
    count, width = design.shape
    identity = torch.eye(width, device=design.device, dtype=design.dtype)
    information = design.T @ design + precision*identity
    factor = torch.linalg.cholesky(information)
    prior_residual = targets - design @ prior
    mean = prior + torch.cholesky_solve((design.T @ prior_residual).unsqueeze(-1), factor).squeeze(-1)
    residual = targets - design @ mean
    # An effective residual degrees of freedom, including ridge shrinkage.
    inverse = torch.cholesky_inverse(factor)
    effective_parameters = width - precision*inverse.diagonal().sum()
    noise = residual.square().sum() / (count-effective_parameters).clamp_min(1)
    unique, groups = torch.unique(clusters, return_inverse=True)
    scores = torch.zeros((unique.numel(), width), device=design.device, dtype=design.dtype)
    scores.index_add_(0, groups, design * residual.unsqueeze(-1))
    correction = unique.numel()/max(1, unique.numel()-1) * count/(count-effective_parameters).clamp_min(1)
    # Unit-scale prior uncertainty is independent of fitted residual noise.
    # An unseen direction stays uncertain even when observed targets fit perfectly.
    meat = correction*(scores.T @ scores) + precision*identity
    covariance = inverse @ meat @ inverse
    covariance = 0.5*(covariance + covariance.T)
    return mean.to(dtype), covariance.to(dtype), torch.stack((
        residual.square().mean(), prior_residual.square().mean(), noise, effective_parameters,
        torch.as_tensor(unique.numel(), device=design.device, dtype=design.dtype))).to(dtype)


class ContrastPosterior(nn.Module):
    """Frozen Q mean plus uncertainty in local slopes, curvature and interactions."""
    def __init__(self, critic, action_dim, left, right, precision):
        super().__init__()
        self.model = copy.deepcopy(critic).requires_grad_(False)
        self.d = d = action_dim
        self.register_buffer('left', left.clone())
        self.register_buffer('right', right.clone())
        # Each local slope combines one linear, one quadratic, and d-1 pair coefficients.
        pair_index = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(left.tolist(), right.tolist()))}
        slope_indices, neighbours = [], []
        for i in range(d):
            other = [j for j in range(d) if j != i]
            neighbours.append(other)
            slope_indices.append([1+i, 1+d+i] + [1+2*d+pair_index[tuple(sorted((i,j)))] for j in other])
        self.register_buffer('slope_indices', torch.tensor(slope_indices, device=left.device))
        self.register_buffer('neighbours', torch.tensor(neighbours, device=left.device, dtype=torch.long))
        width = (critic.head.in_features+1)*critic.head.out_features
        self.register_buffer('covariance', torch.eye(width, device=left.device)/precision)

    @torch.no_grad()
    def fit(self, critic, observations, action_features, targets, clusters, precision):
        self.model.load_state_dict(critic.state_dict())
        hidden = critic.features(observations)
        hidden = torch.cat((hidden, torch.ones_like(hidden[:, :1])), -1)
        prior = torch.cat((critic.head.weight, critic.head.bias.unsqueeze(-1)), -1).flatten()
        mean, covariance, metrics = ridge_posterior(hidden, action_features, targets, prior, clusters, precision)
        weights = mean.view(critic.head.out_features, -1)
        self.model.head.weight.copy_(weights[:, :-1])
        self.model.head.bias.copy_(weights[:, -1])
        self.covariance.copy_(covariance)
        return metrics

    def local_coefficients(self, observations, coordinates, confidence):
        hidden = self.model.features(observations)
        h = torch.cat((hidden, torch.ones_like(hidden[:, :1])), -1)
        coefficients = self.model.head(hidden)
        mean, second, scale, regression, quadratic_scale = coordinates
        d, k, width = self.d, coefficients.shape[1], h.shape[1]
        # Sparse coefficient transforms avoid materializing B x K x K covariance.
        weights = torch.cat((scale.unsqueeze(-1), (1.5*regression*scale).unsqueeze(-1),
                             scale.unsqueeze(-1)*mean[:, self.neighbours]), -1)
        slope = (coefficients[:, self.slope_indices]*weights).sum(-1)
        curvature = 1.5*quadratic_scale*coefficients[:, 1+d:1+2*d]
        interaction_scale = scale[:, self.left]*scale[:, self.right]
        interaction = interaction_scale*coefficients[:, 1+2*d:]
        local_mean = torch.cat((slope, curvature, interaction), -1)
        covariance = self.covariance.view(k, width, k, width)
        diagonal = covariance[torch.arange(k, device=h.device), :, torch.arange(k, device=h.device), :]
        diagonal_variance = torch.einsum('bi,kij,bj->bk', h, diagonal, h)
        selected = covariance[self.slope_indices[:, :, None], :, self.slope_indices[:, None, :], :]
        # selected[d, L, L, H, H] -> [d,L,H,L,H]
        selected = selected.permute(0,1,3,2,4)
        transform = weights.unsqueeze(-1)*h[:, None, None, :]
        slope_variance = torch.einsum('bdli,dlioj,bdoj->bd', transform, selected, transform)
        curvature_variance = (1.5*quadratic_scale).square()*diagonal_variance[:, 1+d:1+2*d]
        interaction_variance = interaction_scale.square()*diagonal_variance[:, 1+2*d:]
        se = torch.cat((slope_variance, curvature_variance, interaction_variance), -1).clamp_min(0).sqrt()
        supported = local_mean.sign()*(local_mean.abs()-confidence*se).relu()
        return supported, local_mean, se


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("the Beta actor requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("action bounds must be finite and strictly ordered")
        self.action_shape = tuple(space.shape)
        self.action_dim = d = int(np.prod(space.shape))
        obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("log_action_scale", (self.action_high - self.action_low).log())
        left, right = torch.triu_indices(d, d, offset=1)
        self.register_buffer("pair_left", left)
        self.register_buffer("pair_right", right)
        self.critic = PolynomialQ(obs_dim, d, args.critic_features)
        self.value = ResidualMLP(obs_dim, 1, output_std=1.0)
        self.actor = ResidualMLP(obs_dim, 2 * d, output_std=0.01)

    def policy(self, observations):
        return (F.softplus(self.actor(observations)) + 1.0).chunk(2, dim=-1)

    def moments(self, alpha, beta):
        return policy_moments(alpha, beta, self.pair_left, self.pair_right)

    def basis(self, native):
        return action_basis(native, self.pair_left, self.pair_right)

    def get_value(self, observations):
        return self.value(observations).squeeze(-1)

    def q_value(self, observations, native, reference_moments):
        centered = self.basis(native) - reference_moments
        return self.get_value(observations) + (self.critic(observations)*centered).sum(-1)

    @torch.no_grad()
    def normalize_matrices(self):
        # The final polynomial coefficient head retains its scale. Only the
        # residual trunks follow the control actor's unit-direction parameterization.
        for trunk in (self.actor, self.critic.trunk, self.value):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1),
                                    (branch.down.weight, 0)):
                    weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
            weight = trunk.head[0].weight
            weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))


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


class RawReplay:
    """Uniform device replay retaining raw coordinates and originating normalizer rows."""

    def __init__(self, capacity, obs_dim, action_dim, device):
        self.capacity, self.ptr, self.size = capacity, 0, 0
        self.storage = {
            "raw_observations": torch.empty((capacity, obs_dim), device=device),
            "raw_next": torch.empty((capacity, obs_dim), device=device),
            "native_actions": torch.empty((capacity, action_dim), device=device),
            "raw_rewards": torch.empty((capacity, 1), device=device),
            "env_ids": torch.empty((capacity, 1), device=device),
            "clusters": torch.empty((capacity, 1), device=device),
            "terminations": torch.empty(capacity, device=device),
        }

    def add(self, fields, terminations):
        count = terminations.numel()
        if count > self.capacity:
            raise ValueError("replay_capacity must accommodate a complete rollout")
        indices = (self.ptr + torch.arange(count, device=terminations.device)) % self.capacity
        for name, buffer in self.storage.items():
            data = terminations if name == "terminations" else fields[name].flatten(0, 1)
            buffer.index_copy_(0, indices, data)
        self.ptr = (self.ptr + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, count, generator):
        indices = torch.randint(self.size, (count,), device=self.storage["terminations"].device,
                                generator=generator)
        return {name: values[indices] for name, values in self.storage.items()}


def normalize_raw_batch(fields, obs_means, obs_scales, reward_scales):
    """Use one current normalization snapshot for both fresh and replay TD fits."""
    env = fields["env_ids"].flatten().long()
    observations = ((fields["raw_observations"] - obs_means[env]) / obs_scales[env]).clamp(-10.0, 10.0)
    next_observations = ((fields["raw_next"] - obs_means[env]) / obs_scales[env]).clamp(-10.0, 10.0)
    rewards = (fields["raw_rewards"].flatten() / reward_scales[env]).clamp(-10.0, 10.0)
    return observations, next_observations, rewards



def beta_kl(old_alpha, old_beta, alpha, beta):
    """Closed-form KL(old Beta || Beta), without dynamic distribution dispatch."""
    old_total, total = old_alpha + old_beta, alpha + beta
    log_normalizer = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(total)
    old_log_normalizer = (torch.lgamma(old_alpha) + torch.lgamma(old_beta)
                          - torch.lgamma(old_total))
    return (log_normalizer-old_log_normalizer
            + (old_alpha-alpha)*(torch.digamma(old_alpha)-torch.digamma(old_total))
            + (old_beta-beta)*(torch.digamma(old_beta)-torch.digamma(old_total)))


def actor_loss(agent, observations, native, old_logprobs, old_alpha, old_beta,
               old_coefficients, advantages, args, actor_scale):
    alpha, beta = agent.policy(observations)
    distribution = Beta(alpha, beta, validate_args=False)
    logprob = (distribution.log_prob(native) - agent.log_action_scale).sum(-1)
    ratio = (logprob - old_logprobs).exp()
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1).mean()
    coordinates = local_action_coordinates(old_alpha, old_beta)
    moments = local_moments(alpha, beta, coordinates, agent.pair_left, agent.pair_right)
    q_gain = (moments * old_coefficients).sum(-1).mean()
    old_q_advantage = (local_samples(native, coordinates, agent.pair_left, agent.pair_right)
                       * old_coefficients).sum(-1)
    if args.actor_mode == "ppo":
        residual = advantages
    elif args.actor_mode == "cv":
        residual = advantages - old_q_advantage
    else:
        residual = torch.zeros_like(advantages)
    surrogate = torch.maximum(-residual * ratio,
                              -residual * ratio.clamp(1.0 - args.clip_coef, 1.0 + args.clip_coef)).mean()
    kl = beta_kl(old_alpha, old_beta, alpha, beta).sum(-1).mean()
    if args.actor_mode == "ppo":
        loss = surrogate - args.ent_coef * entropy
    else:
        loss = ((surrogate - q_gain) / actor_scale
                + args.q_kl_coef / math.sqrt(2*args.policy_kl_scale) * kl - args.ent_coef * entropy)
    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - (logprob - old_logprobs)).mean()
        clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()
    return loss, torch.stack((loss.detach(), entropy.detach(), kl.detach(), approx_kl, clipfrac,
                              q_gain.detach(), old_q_advantage.square().mean()))


def critic_loss(agent, observations, native, reference_moments, targets):
    """Action-contrast loss has no computational path into the scalar V trunk."""
    centered = agent.basis(native) - reference_moments
    prediction = (agent.critic(observations) * centered).sum(-1)
    loss = 0.5 * (prediction - targets).square().mean()
    return loss, loss.detach()


def value_loss(agent, observations, returns):
    """Fresh lambda-return regression cannot change the action-contrast trunk."""
    loss = 0.5 * (agent.get_value(observations) - returns).square().mean()
    return loss, loss.detach()


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs, args.critic_features) <= 0:
        raise ValueError("environment, batch and optimization dimensions must be positive")
    if args.actor_mode not in {"q", "cv", "ppo"} or args.critic_data not in {"fresh", "replay"}:
        raise ValueError("invalid actor mode or critic data source")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    if not args.cuda:
        raise ValueError("the Q trainer requires CUDA")
    if args.q_target not in {"lambda", "td"}:
        raise ValueError("q_target must be lambda or td")
    if args.q_target == "lambda" and args.critic_data != "fresh":
        raise ValueError("uncorrected lambda-return targets require fresh on-policy data")
    if args.policy_kl_scale <= 0:
        raise ValueError("policy_kl_scale must be positive")
    if args.q_kl_coef < 0 or args.confidence < 0 or args.posterior_precision <= 0:
        raise ValueError("KL/confidence must be nonnegative and posterior_precision positive")
    args.batch_size = args.num_envs * args.num_steps
    if args.batch_size % args.num_minibatches:
        raise ValueError("batch_size must be divisible by num_minibatches")
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.replay_capacity < args.batch_size:
        raise ValueError("replay_capacity must accommodate a complete rollout")
    return args


def make_training_env(args, run_name):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(args.env_id, args.num_envs, backend=backend,
                                  num_threads=min(args.env_threads, args.num_envs),
                                  capture_video=args.capture_video, run_name=run_name)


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
    with ExitStack() as resources:
        writer = SummaryWriter(f"runs/{run_name}")
        resources.callback(writer.close)
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        writer.add_text("method", "Independent V and centered polynomial action advantage, exact Beta moments; no energy or search. "
                        "CV cancellation holds for the unclipped score surrogate with a fixed critic; "
                        "PPO clipping and GAE retain their usual estimator bias.")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        value_target = copy.deepcopy(agent.value).requires_grad_(False)
        posterior = ContrastPosterior(agent.critic, agent.action_dim, agent.pair_left,
                                      agent.pair_right, args.posterior_precision).to(device)
        actor_parameters = tuple(agent.actor.parameters())
        critic_parameters = tuple(agent.critic.parameters())
        value_parameters = tuple(agent.value.parameters())
        actor_optimizer = optim.Adam(actor_parameters, lr=args.learning_rate, eps=1e-5, fused=True)
        critic_optimizer = optim.Adam(critic_parameters, lr=args.learning_rate, eps=1e-5, fused=True)
        value_optimizer = optim.Adam(value_parameters, lr=args.learning_rate, eps=1e-5, fused=True)

        def rollout_statistics(observations, native):
            alpha, beta = agent.policy(observations)
            coefficients = posterior.model(observations)
            values = agent.get_value(observations)
            logprobs = (Beta(alpha, beta, validate_args=False).log_prob(native)
                        - agent.log_action_scale).sum(-1)
            return values, logprobs, alpha, beta, coefficients

        def expected_value(observations):
            return agent.get_value(observations)

        def contrast_statistics(observations, alpha, beta):
            return posterior.local_coefficients(
                observations, local_action_coordinates(alpha, beta), args.confidence)

        def target_value(observations):
            return value_target(observations).squeeze(-1)

        def actor_model(observations, native, old_logprobs, old_alpha, old_beta,
                        old_coefficients, advantages, actor_scale):
            return actor_loss(agent, observations, native, old_logprobs, old_alpha, old_beta,
                              old_coefficients, advantages, args, actor_scale)

        def critic_model(observations, native, reference_moments, targets):
            return critic_loss(agent, observations, native, reference_moments, targets)

        def value_model(observations, returns):
            return value_loss(agent, observations, returns)

        policy_statistics = agent.policy
        if args.compile:
            policy_statistics = graph_compile(policy_statistics)
            rollout_statistics = graph_compile(rollout_statistics)
            expected_value = graph_compile(expected_value)
            contrast_statistics = graph_compile(contrast_statistics)
            target_value = graph_compile(target_value)
            actor_model = torch.compile(actor_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
            critic_model = torch.compile(critic_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
            value_model = torch.compile(value_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        evidence_fn = graph_compile(action_evidence) if args.compile else action_evidence
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode, explicit_next_values=True)
        obs_shape = envs.single_observation_space.shape
        if len(obs_shape) != 1:
            raise ValueError("the polynomial Q trainer expects flat observations")
        obs_dim, d = obs_shape[0], agent.action_dim
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, d, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device,
            store_transition_observations=True, non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "native_actions": (d,),
                    "raw_observations": obs_shape, "raw_next": obs_shape,
                    "raw_rewards": (1,), "env_ids": (1,), "clusters": (1,)},
        )
        resources.callback(transfer.close)
        obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        replay = (RawReplay(args.replay_capacity, obs_dim, d, device)
                  if args.critic_data == "replay" else None)
        env_ids_np = np.arange(args.num_envs, dtype=np.float32)[:, None]
        episode_ids = np.zeros((args.num_envs, 1), dtype=np.float32)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        replay_generator = torch.Generator(device=device).manual_seed(args.seed + 1000)
        max_updates = args.update_epochs * args.num_minibatches
        actor_metrics = torch.empty((max_updates, 7), device=device)
        critic_metrics = torch.empty(max_updates, device=device)
        value_metrics = torch.empty(max_updates, device=device)
        grad_norms = torch.empty((max_updates, 3), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm,
                act_fn=lambda observations: act(observations)[1], horizon=horizon,
                phase_offsets=phases, seed=args.seed,
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        for iteration in range(1, args.num_iterations + 1):
            fraction = 1.0 - (iteration - 1.0) / args.num_iterations if args.anneal_lr else 1.0
            for optimizer in (actor_optimizer, critic_optimizer, value_optimizer):
                optimizer.param_groups[0]["lr"] = fraction * args.learning_rate
            host_actor.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    raw_step = obs_norm.raw.copy()
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_next = raw_transition_observations(raw_obs, terms, truncs, infos)
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    transfer.push(
                        step, reward, terms, truncs, transition_observations=transition_obs,
                        observations=obs_step, native_actions=native, raw_observations=raw_step,
                        raw_next=raw_next, raw_rewards=np.asarray(raw_reward)[:, None], env_ids=env_ids_np,
                        clusters=episode_ids * args.num_envs + env_ids_np,
                    )
                episode_ids[:, 0] += np.logical_or(terms, truncs)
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

            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                b_values, b_logprobs, b_alpha, b_beta, b_coefficients = (
                    tensor.clone() for tensor in rollout_statistics(b_obs, b_native)
                )
                next_values = expected_value(batch.transition_observations.flatten(0, 1)).clone()
                advantages, returns = gae_fn(
                    batch.rewards, b_values.view(args.num_steps, args.num_envs),
                    batch.terminations, batch.truncations,
                    next_values.view(args.num_steps, args.num_envs), args.gamma, args.gae_lambda,
                )
                b_advantages, b_returns = advantages.flatten().clone(), returns.flatten().clone()
                b_coefficients, unshrunk_coefficients, coefficient_se = (
                    tensor.clone() for tensor in contrast_statistics(b_obs, b_alpha, b_beta))
                # Shared raw-Q scale preserves the confidence arm's intended
                # reduction in update magnitude; do not renormalize it away.
                actor_scale = unshrunk_coefficients.square().sum(-1).mean().sqrt().clamp_min(1e-8)
                if args.actor_mode == "cv":
                    actor_scale = torch.maximum(actor_scale, b_advantages.square().mean().sqrt())
                supported_fraction = (b_coefficients != 0).float().mean()
                curvature_supported = (b_coefficients[:, d:2*d] != 0).float().mean()
                uncertainty_ratio = coefficient_se.square().mean() / unshrunk_coefficients.square().mean().clamp_min(1e-12)
                # Frozen pre-update Q is used by every actor epoch. It has not
                # fitted this batch's actions/returns, avoiding same-batch CV leakage.
                if replay is not None:
                    replay.add(batch.fields, batch.terminations.flatten())
                    critic_fields = replay.sample(args.batch_size, replay_generator)
                else:
                    critic_fields = {name: value.flatten(0, 1) for name, value in batch.fields.items()}
                    critic_fields["terminations"] = batch.terminations.flatten()
                obs_means = torch.as_tensor(obs_norm.means.copy(), device=device, dtype=torch.float32)
                obs_scales = torch.as_tensor(np.sqrt(obs_norm.variances + obs_norm.epsilon),
                                             device=device, dtype=torch.float32)
                reward_scales = torch.as_tensor(np.sqrt(rew_norm.variances + rew_norm.epsilon),
                                                device=device, dtype=torch.float32)
                c_obs, c_next, c_rewards = normalize_raw_batch(
                    critic_fields, obs_means, obs_scales, reward_scales,
                )
                c_native = critic_fields["native_actions"]
                c_next_values = target_value(c_next).clone()
                c_values = target_value(c_obs).clone()
                if replay is None:
                    # The end-of-rollout normalizer differs from the one used
                    # to draw each action. Center fresh samples under their
                    # actual recorded behavior, not policy(c_obs).
                    c_reference_moments = agent.moments(b_alpha, b_beta).clone()
                else:
                    # Replay evaluates the current policy in current coordinates.
                    c_alpha, c_beta = (tensor.clone() for tensor in policy_statistics(c_obs))
                    c_reference_moments = agent.moments(c_alpha, c_beta).clone()
                c_action_features = agent.basis(c_native) - c_reference_moments
                if args.q_target == "lambda":
                    c_advantages, _ = gae_fn(
                        c_rewards.view(args.num_steps, args.num_envs),
                        c_values.view(args.num_steps, args.num_envs),
                        batch.terminations, batch.truncations,
                        c_next_values.view(args.num_steps, args.num_envs), args.gamma, args.gae_lambda,
                    )
                    c_targets = c_advantages.flatten().clone()
                else:
                    c_targets = (c_rewards + args.gamma * (1.0 - critic_fields["terminations"])
                                 * c_next_values - c_values).clone()
                c_prefit_q = (agent.critic(c_obs) * c_action_features).sum(-1)
                prefit_td_mse = (c_prefit_q - c_targets).square().mean()
                q_advantage = (local_samples(b_native, local_action_coordinates(b_alpha, b_beta),
                                             agent.pair_left, agent.pair_right) * b_coefficients).sum(-1)
                advantage_error = (b_advantages - q_advantage).square().mean()
                evidence = evidence_fn(b_alpha, b_beta, b_native, b_advantages, unshrunk_coefficients)

            # Fit with the pre-update representation. This fit is used only by
            # the NEXT rollout; this rollout's actor coefficients are already frozen.
            with timer.span("uncertainty"), torch.no_grad():
                posterior_metrics = posterior.fit(
                    agent.critic, c_obs, c_action_features, c_targets,
                    critic_fields["clusters"].flatten().long(), args.posterior_precision)

            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size,
                                                      device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        critic_optimizer.zero_grad(set_to_none=True)
                        loss, critic_metrics[updates] = critic_model(
                            c_obs[indices], c_native[indices], c_reference_moments[indices], c_targets[indices],
                        )
                        loss.backward()
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(
                            critic_parameters, args.max_grad_norm, foreach=True,
                        )
                        critic_optimizer.step()
                        value_optimizer.zero_grad(set_to_none=True)
                        loss, value_metrics[updates] = value_model(b_obs[indices], b_returns[indices])
                        loss.backward()
                        grad_norms[updates, 2] = nn.utils.clip_grad_norm_(
                            value_parameters, args.max_grad_norm, foreach=True,
                        )
                        value_optimizer.step()
                        actor_optimizer.zero_grad(set_to_none=True)
                        loss, metrics = actor_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices],
                            b_alpha[indices], b_beta[indices], b_coefficients[indices],
                            b_advantages[indices], actor_scale,
                        )
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(
                            actor_parameters, args.max_grad_norm, foreach=True,
                        )
                        actor_optimizer.step()
                        normalize_matrices()
                        actor_metrics[updates].copy_(metrics)
                        updates += 1
                # Scalar V targets stay fixed until all rollout updates complete.
                value_target.load_state_dict(agent.value.state_dict())

            with torch.no_grad():
                current_alpha, current_beta = policy_statistics(b_obs)
                post_update_kl = beta_kl(b_alpha, b_beta, current_alpha, current_beta).sum(-1).mean()
            last = actor_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0], "losses/value_loss": value_metrics[updates - 1],
                "losses/advantage_loss": critic_metrics[updates - 1],
                "losses/entropy": last[1], "losses/exact_kl": last[2],
                "losses/post_update_kl": post_update_kl,
                "q/actor_signal_scale": actor_scale,
                "q/reward_unit_kl_coefficient": args.q_kl_coef*actor_scale/math.sqrt(2*args.policy_kl_scale),
                "losses/approx_kl": last[3], "losses/clipfrac": actor_metrics[:updates, 4].mean(),
                "losses/explained_variance": explained_variance(b_values, b_returns),
                "q/policy_gain": last[5], "q/advantage_second_moment": last[6],
                "q/advantage_label_mse": advantage_error, "q/prefit_td_mse": prefit_td_mse,
                "uncertainty/supported_fraction": supported_fraction,
                "uncertainty/curvature_supported_fraction": curvature_supported,
                "uncertainty/variance_to_signal": uncertainty_ratio,
                "uncertainty/linear_fit_mse": posterior_metrics[0],
                "uncertainty/prior_mse": posterior_metrics[1],
                "uncertainty/residual_variance": posterior_metrics[2],
                "uncertainty/effective_parameters": posterior_metrics[3],
                "uncertainty/episode_clusters": posterior_metrics[4],
                "q/mean_evidence_cosine": evidence[0],
                "q/concentration_evidence_cosine": evidence[1],
                "q/return_concentration_direction": evidence[2],
                "q/predicted_concentration_direction": evidence[3],
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                "grad/value_preclip_norm": grad_norms[:updates, 2].mean(),
            })
            if any(not np.isfinite(value) for name, value in logged.items()
                   if name != "losses/explained_variance"):
                raise FloatingPointError("nonfinite Q learner metrics")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/learning_rate", actor_optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("charts/SPS", global_step / (now - start_time), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (now - start_time))}")
            interval_start, interval_step = time.perf_counter(), global_step

        if args.save_model:
            model_path = f"runs/{run_name}/checkpoint.pt"
            torch.save({"agent": agent.state_dict(), "posterior": posterior.state_dict(), "args": vars(args),
                        "obs_means": obs_norm.means, "obs_variances": obs_norm.variances,
                        "reward_variances": rew_norm.variances}, model_path)
            print(f"model saved to {model_path}")


if __name__ == "__main__":
    main()
