# SepClip control + covariance-targeted entropy control (Clip-Cov / KL-Cov,
# Cui et al. 2025, "The Entropy Mechanism of RL for Reasoning LMs", arXiv 2505.22617).
#
# Theory: under natural policy gradient on an exponential-family policy, the per-state
# entropy change is dH(s) ~= -eta * Cov_{a~pi(.|s)}(log pi(a|s), A(s,a)). Entropy is
# consumed by the few samples whose action was both likelier than typical and better
# than average. Instead of a uniform entropy bonus, restrict updates on exactly those.
#   kl   (KL-Cov):   top-k covariance elements get beta*|A_i|*|log ratio| added. At beta=1
#                    selected A<0 elements are pinned stably at ratio 1 (slope |A|(r -/+ 1));
#                    A>0 elements still drift outward at slope A(1 - r) until the PPO clip.
#                    beta > 1 bounds both. Same regime as the paper's beta=1 on unit-scale
#                    GRPO advantages.
#   clip (Clip-Cov): a random r*N subset of a high-covariance band is detached.
# Continuous-control port (the paper only covers token softmax policies):
#   cov_mode=batch:     the paper's per-sample (lp - mean lp)(A - mean A) on joint log-prob.
#   cov_mode=state_dim: each Beta factor is centered within its own state by its analytic
#                       entropy, (log pi_d(a_d|s) + H_d(s))(A - mean A). This is the
#                       Theorem-2 covariance itself, free of the between-state term that
#                       batch centering adds, and it decomposes the joint entropy by action
#                       dimension, so selection and penalty act on single factors.
#   cov_mode=abs_adv:   ablation; selects joint samples by |A| alone, ignoring log pi.
# v2 (after v1, benchmarks/sepclip_covreg_v1/results.md): the top covariance elements are
# bad-tail samples that carry both the variance-shrinking force and much of the mean signal.
# cov_target=concentration splits each Beta factor into mean m=a/(a+b) and concentration
# k=a+b and restricts only the concentration path, so the mean still learns from every
# sample. End-of-run evaluation reports mean-action and sampled-action returns separately.
#
# Hypothesis: the control's entropy falls monotonically (3.4 -> -4.4 nats at 8M) while the
# return is still rising; slowing collapse where it is driven, not everywhere, lets late
# training keep improving.
#
# Base: cleanrl/awr/ppo_continuous_action_ppo_sepclip_control_v1.py. Defaults match the
# reference control run (--no-norm-adv --no-clip-vloss --clip-coef-upper 0.2).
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
    TruncationBootstrapCache, device_minibatches, explained_variance,
    gather_metrics, get_gae_fn,
)
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler, sample_beta_actions
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets, episode_horizon, run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

SAMPLE_EPS = 1e-6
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
    num_minibatches: int = 1
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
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
    """the maximum norm for the gradient clipping"""
    target_kl: float | None = None
    """the target KL divergence threshold"""

    # Covariance-targeted entropy control
    cov_method: str = "kl"
    """none | kl (KL-Cov) | clip (Clip-Cov)"""
    cov_mode: str = "state_dim"
    """batch: paper's batch-centered joint covariance; state_dim: per-factor, entropy-centered within state; abs_adv: |A| ablation"""
    cov_k: float = 0.02
    """KL-Cov: fraction of covariance elements penalized. Clip-Cov: fraction detached"""
    kl_cov_coef: float = 1.0
    """KL-Cov beta in units of the element's |A_i| as it enters the surrogate; 1 cancels the first-order push"""
    clip_cov_band: tuple[float, float] = (0.005, 0.05)
    """Clip-Cov candidate band as top-fraction ranks (excludes the extreme top, as the paper's w_high does)"""
    ppo_clip: bool = True
    """keep PPO's ratio clip; the paper's KL-Cov replaces it with the plain surrogate"""
    cov_target: str = "full"
    """full: restrict the whole log-prob path; concentration: restrict only the Beta concentration path"""
    eval_episodes: int = 2
    """per-env episodes evaluated after training, once with mean actions and once sampled"""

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
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


# Public evaluation and historical GAE compatibility helpers; not the training path.
def make_env(env_id, idx, capture_video, run_name, gamma):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.FlattenObservation(env)  # deal with dm_control's Dict observation space
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)
        env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10))
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        return env

    return thunk


def bootstrap_observations(next_obs, truncations, infos):
    """Replace autoreset observations with final observations at time limits."""
    bootstrap_obs = np.array(next_obs, copy=True)
    truncations = np.asarray(truncations, dtype=bool)
    if not np.any(truncations):
        return bootstrap_obs

    final_observations = infos.get("final_observation")
    final_mask = infos.get("_final_observation")
    if final_observations is None:
        raise RuntimeError("truncated transition missing infos['final_observation']")

    for env_idx in np.flatnonzero(truncations):
        if final_mask is not None and not final_mask[env_idx]:
            raise RuntimeError(f"truncated environment {env_idx} has no final observation")
        final_observation = final_observations[env_idx]
        if final_observation is None:
            raise RuntimeError(f"truncated environment {env_idx} has no final observation")
        bootstrap_obs[env_idx] = final_observation
    return bootstrap_obs


def compute_gae(
    rewards,
    values,
    terminations,
    truncations,
    truncation_bootstrap_values,
    rollout_tail_value,
    gamma,
    gae_lambda,
):
    """Compute GAE with distinct bootstrap and reset-boundary semantics."""
    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros_like(rollout_tail_value)
    for t in reversed(range(rewards.shape[0])):
        ordinary_next_value = rollout_tail_value if t == rewards.shape[0] - 1 else values[t + 1]
        next_value = torch.where(
            truncations[t].bool(),
            truncation_bootstrap_values[t],
            ordinary_next_value,
        )
        bootstrap_nonterminal = 1.0 - terminations[t]
        trace_nonterminal = 1.0 - torch.maximum(terminations[t], truncations[t])
        delta = rewards[t] + gamma * bootstrap_nonterminal * next_value - values[t]
        last_advantage = delta + gamma * gae_lambda * trace_nonterminal * last_advantage
        advantages[t] = last_advantage
    return advantages, advantages + values


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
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


class Agent(nn.Module):
    def __init__(self, envs):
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
        self.actor = ResidualMLP(observation_dim, 2 * self.action_dim, output_std=0.01)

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


def covariance_mask(cov, args):
    """Boolean mask of covariance elements to restrict. Fixed shapes for graph capture."""
    flat = cov.flatten()
    total = flat.numel()
    if args.cov_method == "kl":
        chosen = torch.topk(flat, max(1, int(args.cov_k * total)), sorted=False).indices
    else:
        low, high = (int(fraction * total) for fraction in args.clip_cov_band)
        band = torch.topk(flat, high, sorted=True).indices[low:]
        pick = torch.topk(torch.rand(band.numel(), device=flat.device),
                          max(1, int(args.cov_k * total)), sorted=False).indices
        chosen = band[pick]
    return torch.zeros_like(flat, dtype=torch.bool).index_fill_(0, chosen, True).view_as(cov)


def ppo_loss(agent, observations, native_actions, old_factor_logprobs,
             advantages, returns, old_values, args):
    """Clipped PPO on native Beta samples with covariance-targeted restriction.

    Also returns detached per-factor log-probs and values so the same graph can supply
    the rollout's old statistics: at r=1 the log-ratio is then exactly zero, which the
    |log r| kink of KL-Cov needs.
    """
    alpha, beta, newvalue = agent.get_policy_and_value(observations)
    distribution = Beta(alpha, beta, validate_args=False)
    factor_logprob = distribution.log_prob(native_actions)
    factor_entropy = distribution.entropy()
    entropy = (factor_entropy + agent.log_action_scale).sum(-1)
    centered_advantages = advantages - advantages.mean()
    with torch.no_grad():
        # Within-state centered surprisal deficit; its product with A estimates Theorem 2.
        # The action-scale Jacobian cancels in log pi + H and in every ratio.
        state_centered = factor_logprob + factor_entropy
        theorem_cov = (state_centered.sum(-1) * centered_advantages).mean()
        joint_logprob = factor_logprob.sum(-1)
        batch_cov = (joint_logprob - joint_logprob.mean()) * centered_advantages
        if args.cov_mode == "batch":
            cov = batch_cov.unsqueeze(-1)
        elif args.cov_mode == "abs_adv":
            cov = centered_advantages.abs().unsqueeze(-1)
        else:
            cov = state_centered * centered_advantages.unsqueeze(-1)
        if args.cov_method == "none":
            mask = torch.zeros_like(cov, dtype=torch.bool)
        else:
            mask = covariance_mask(cov, args)
        selected_share = (cov * mask).sum() / cov.clamp_min(0).sum().clamp_min(1e-12)
    factor_mask = mask.expand_as(factor_logprob)
    if args.cov_target == "concentration":
        # The chain rule splits d log pi additively into its m and k paths; values are equal.
        mean = alpha / (alpha + beta)
        concentration = alpha + beta
        free_path = Beta(mean * concentration.detach(), (1 - mean) * concentration.detach(),
                         validate_args=False).log_prob(native_actions)
        restricted_path = Beta(mean.detach() * concentration, (1 - mean.detach()) * concentration,
                               validate_args=False).log_prob(native_actions)
        # Values come from the exact factor log-prob; only gradients take the split paths.
        # Otherwise reparameterization rounding makes |log r| != 0 at r=1 and its
        # subgradient a full-size push of random sign.
        exact = factor_logprob.detach()
        free_logprob = exact + (free_path - free_path.detach())
        restricted_logprob = exact + (restricted_path - restricted_path.detach())
    else:
        free_logprob = factor_logprob.detach()
        restricted_logprob = factor_logprob
    if args.cov_method == "clip":
        factor_logratio = torch.where(factor_mask, free_logprob, factor_logprob) - old_factor_logprobs
    else:
        factor_logratio = factor_logprob - old_factor_logprobs
    logratio = factor_logratio.sum(-1)
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1) - logratio).mean()
        clipfrac = ((ratio < 1 - args.clip_coef) | (ratio > 1 + args.clip_coef_upper)).float().mean()
    if args.norm_adv:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    pg_loss1 = -advantages * ratio
    if args.ppo_clip:
        pg_loss2 = -advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef_upper)
        pg_per_sample = torch.max(pg_loss1, pg_loss2)
    else:
        pg_per_sample = pg_loss1
    if args.cov_method == "kl":
        element_logratio = restricted_logprob - old_factor_logprobs
        if mask.shape[-1] == 1:
            element_logratio = element_logratio.sum(-1, keepdim=True)
        kl_penalty = args.kl_cov_coef * advantages.abs() * (mask * element_logratio.abs()).sum(-1)
        pg_per_sample = pg_per_sample + kl_penalty
        penalty_mean = kl_penalty.mean().detach()
    else:
        penalty_mean = torch.zeros((), device=ratio.device)
    pg_loss = pg_per_sample.mean()
    newvalue = newvalue.view(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()
    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
    metrics = torch.stack((pg_loss.detach(), v_loss.detach(), entropy_loss.detach(),
                           old_approx_kl, approx_kl, clipfrac,
                           theorem_cov, batch_cov.mean(), selected_share, penalty_mean))
    return loss, metrics, factor_logprob.detach(), newvalue.detach()


def evaluate_policy(envs, obs_norm, host_actor, sample_actions, sampler, next_obs_np,
                    action_low, action_high, deterministic, episodes_per_env):
    """Continue the training envs; discard each env's in-flight episode, then collect returns.

    Mean action is the Beta mean a/(a+b) per factor. Observation statistics keep updating,
    as they did during training.
    """
    num_envs = next_obs_np.shape[0]
    completed = np.zeros(num_envs, dtype=np.int64)
    returns = []
    while (completed <= episodes_per_env).any():
        head = host_actor(next_obs_np)
        if deterministic:
            alpha, beta = np.split(np.logaddexp(0.0, head) + 1.0, 2, axis=-1)
            action = action_low + (action_high - action_low) * alpha / (alpha + beta)
        else:
            action = sample_actions(head, sampler)[1]
        raw_obs, _, terms, truncs, infos = envs.step(action.reshape((num_envs,) + envs.single_action_space.shape))
        next_obs_np, _ = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
        for index, info in enumerate(infos.get("final_info", ())):
            if info and "episode" in info:
                if 1 <= completed[index] <= episodes_per_env:
                    returns.append(float(info["episode"]["r"]))
                completed[index] += 1
    return np.asarray(returns), next_obs_np


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    if args.cov_method not in {"none", "kl", "clip"} or args.cov_mode not in {"batch", "state_dim", "abs_adv"} \
            or args.cov_target not in {"full", "concentration"} or args.eval_episodes < 0:
        raise ValueError("invalid covariance method or mode")
    low, high = args.clip_cov_band
    if not (0.0 < args.cov_k < 1.0 and 0.0 <= low < high <= 1.0 and args.kl_cov_coef >= 0.0):
        raise ValueError("invalid covariance fractions or coefficient")
    if args.cov_method == "clip":
        if args.cov_k > high - low:
            raise ValueError("clip_cov fraction must fit inside the candidate band")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.batch_size % args.minibatch_size:
        raise ValueError("old statistics reuse the loss graph and need equal minibatch shapes")
    if args.minibatch_size == 0:
        raise ValueError("num_minibatches cannot exceed batch_size")
    if args.norm_adv and (args.minibatch_size < 2 or args.batch_size % args.minibatch_size == 1):
        raise ValueError("advantage normalization requires at least two samples per minibatch")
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
        writer.add_text("entropy_control", f"cov_method={args.cov_method} cov_mode={args.cov_mode} k={args.cov_k} beta={args.kl_cov_coef} ppo_clip={args.ppo_clip}")
        writer.add_text("policy", "Beta: alpha,beta=1+softplus(head); FP32; native-action storage; host actor mirror")
        writer.add_text("architecture", "residual SiTU-GLU; unit-L2 matrices and residual directions; sqrt(width) branch/readout scale; learned output gains; no learned mixing")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        actor_parameters, critic_parameters = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())
        value_model = agent.get_value

        def loss_model(observations, native, old_factor_logprobs, advantages, returns, old_values):
            return ppo_loss(agent, observations, native, old_factor_logprobs,
                            advantages, returns, old_values, args)

        if args.compile:
            # Batched final-observation counts vary; avoid fixed-shape graph recaptures.
            value_model = torch.compile(value_model, fullgraph=True, dynamic=True,
                                        options={"triton.cudagraphs": False})
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        obs_shape = envs.single_observation_space.shape
        # The rollout never touches the GPU: act from an FP32 host mirror of the
        # actor, stage everything in pinned memory, upload once per rollout.
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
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
        # Shuffling must not consume the policy sampler's CUDA random stream.
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        b_values = torch.empty(args.batch_size, device=device)
        b_factor_logprobs = torch.zeros((args.batch_size, agent.action_dim), device=device)
        zero_targets = torch.zeros(args.batch_size, device=device)
        update_metrics = torch.empty((max_updates, 10), device=device)
        grad_norms = torch.empty((max_updates, 2), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(observations)[1]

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
                b_obs = batch.fields["observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                # Old statistics from the loss graph itself, in minibatch shape and with grad
                # mode on: the identical captured graph, not a separate inference graph.
                for start in range(0, args.batch_size, args.minibatch_size):
                    rows = slice(start, start + args.minibatch_size)
                    if args.compile:
                        torch.compiler.cudagraph_mark_step_begin()
                    with torch.enable_grad():
                        _, _, factor_logprobs, rollout_values = loss_model(
                            b_obs[rows], b_native[rows], b_factor_logprobs[rows],
                            zero_targets[rows], zero_targets[rows], zero_targets[rows])
                    b_factor_logprobs[rows] = factor_logprobs
                    b_values[rows] = rollout_values
                values = b_values.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)
                tail_value = value_model(next_obs).flatten()
                truncation_values = bootstraps.resolve(value_model, device)
                advantages, returns = gae_fn(
                    batch.rewards, values, batch.terminations, batch.truncations,
                    truncation_values, tail_value, args.gamma, args.gae_lambda,
                )
                b_advantages = advantages.flatten().clone()
                b_returns = returns.flatten().clone()
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics, _, _ = loss_model(
                            b_obs[indices], b_native[indices], b_factor_logprobs[indices],
                            b_advantages[indices], b_returns[indices], b_values[indices],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(critic_parameters, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    # Preserve last-minibatch KL, checked after a complete epoch.
                    # This optional control-flow synchronization is intentional.
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0], "losses/value_loss": last[1],
                "losses/entropy": last[2], "losses/old_approx_kl": last[3],
                "losses/approx_kl": last[4], "losses/clipfrac": update_metrics[:updates, 5].mean(),
                "losses/explained_variance": explained_variance(b_values, b_returns),
                "cov/theorem2_state_cov": update_metrics[:updates, 6].mean(),
                "cov/batch_cov": update_metrics[:updates, 7].mean(),
                "cov/selected_share": update_metrics[:updates, 8].mean(),
                "cov/kl_penalty": update_metrics[:updates, 9].mean(),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
            })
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

        if args.eval_episodes:
            host_actor.refresh()
            for deterministic in (True, False):
                mode = "deterministic" if deterministic else "stochastic"
                with timer.span(f"eval_{mode}", use_cuda=False):
                    eval_returns, next_obs_np = evaluate_policy(
                        envs, obs_norm, host_actor, sample_actions, sampler, next_obs_np,
                        action_low, action_high, deterministic, args.eval_episodes)
                writer.add_scalar(f"eval/{mode}_return", eval_returns.mean(), global_step)
                writer.add_scalar(f"eval/{mode}_return_std", eval_returns.std(), global_step)
                writer.add_text(f"eval/{mode}_returns", ",".join(f"{value:.1f}" for value in eval_returns))
                print(f"eval_{mode}: mean={eval_returns.mean():.1f} std={eval_returns.std():.1f} n={eval_returns.size}")
        transfer.close()
        envs.close()
        if args.save_model:
            import pickle
            torch.save(agent.state_dict(), f"runs/{run_name}/{args.exp_name}.cleanrl_model")
            # Per-env observation statistics are part of the policy.
            with open(f"runs/{run_name}/obs_norm.pkl", "wb") as handle:
                pickle.dump(obs_norm, handle)
    finally:
        resources.close()


if __name__ == "__main__":
    main()
