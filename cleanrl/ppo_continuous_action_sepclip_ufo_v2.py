# SepClip control + Unified Factored Organizer (UFO, arXiv 2611.11862) representation pressure.
#
# v2 over v1: the UFO is fit on a strided row subsample (--ufo-fit-rows per tap) instead of all
# 16384 rows. v1's UFO weight-gradient GEMMs (K = 3 x 16384) doubled the update backward on ROCm;
# the paper fits on 512-row batches. Pressure on the trunk still uses every row. Defaults move to
# the v1 winner: critic-only, k = 8. v1 HalfCheetah: critic k8 8413 vs same-box control 6673.
#
# Base: cleanrl/awr/ppo_continuous_action_ppo_sepclip_control_v1.py (8923 @ 8M, HalfCheetah, seed 1).
# A small autoencoder (the UFO) with a k-dim bottleneck is trained, on the easiest s(t) fraction
# of rows, to reconstruct per-unit z-scored hidden representations of the actor and/or critic
# (three 64-d taps per trunk: h, branch, normalize(h + branch); a learned layer embedding tells
# them apart). The trunk is in turn trained to make those representations reconstructible
# through the frozen-for-this-term UFO, i.e. to lie near a learned k-dim nonlinear manifold.
# Gradient flows through the whole UFO and through the batch z-score statistics.
#
# Port decisions:
# - Gradient-ratio balancing instead of a fixed lambda: at each tap a two-output autograd
#   Function sees both the task and the UFO gradient in one backward and adds the UFO gradient
#   scaled by min(lambda_max, rho * |g_task| / |g_ufo|). PPO's policy loss is ~100x smaller
#   than an O(1) reconstruction loss, so a fixed lambda cannot be shared by actor and critic.
#   The task gradient at an earlier tap already carries later taps' balanced pressure.
# - UFO fit and trunk pressure share one compiled forward/backward; the UFO has its own Adam
#   and is outside the per-network clip budgets. Schedules are in update units of this run
#   (4.9k updates at 8M), not the paper's 100k grokking steps.
# - Controls: --ufo-mode frozen (random fixed UFO) and pca (linear rank-k tail penalty).
# Hypothesis: critic pressure regularizes value generalization (better advantages); actor
# pressure makes policy updates generalize coherently across states, but risks rank collapse
# and pulling rare (exploratory) states onto the on-gait manifold.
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
from cleanrl.shared.rollout_graph import graph_compile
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
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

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

    # UFO representation pressure.
    ufo_target: str = "critic"
    """which trunks get UFO pressure: none (exact control), critic, actor or both"""
    ufo_mode: str = "learned"
    """learned (selective UFO), frozen (random fixed UFO) or pca (linear rank-k tail penalty)"""
    ufo_bottleneck: int = 8
    """UFO bottleneck width k (the paper uses 2)"""
    ufo_fit_rows: int = 4096
    """rows per tap (strided subsample) the UFO is fit on each update"""
    ufo_hidden: int = 128
    """UFO encoder/decoder hidden width"""
    ufo_lr: float = 1e-3
    """UFO Adam learning rate (constant)"""
    ufo_rho: float = 0.3
    """target UFO/task gradient-norm ratio at each tap"""
    ufo_lambda_max: float = 1.0
    """cap on the effective UFO loss weight (the paper's lambda)"""
    ufo_ramp_start: int = 100
    """update index where the pressure ramp starts (UFO fits from update 0)"""
    ufo_ramp_end: int = 300
    """update index where the pressure reaches ufo_rho"""
    ufo_select_start: float = 0.25
    """initial fraction of lowest-error rows the UFO is fit on"""
    ufo_select_floor: float = 0.10
    """final fraction of lowest-error rows the UFO is fit on"""
    ufo_select_updates: int = 2000
    """UFO updates over which the selected fraction anneals to its floor"""
    ufo_diag_every: int = 10
    """iterations between gradient-ratio / effective-rank diagnostics"""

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

    def tapped(self, x, fork):
        """forward() with each 64-d representation split by ``fork`` into (main, tap)."""
        h, tap_h = fork(F.normalize(self.first(x), p=2, dim=-1))
        branch, tap_branch = fork(F.normalize(self.second(8.0 * h), p=2, dim=-1))
        mixed, tap_mixed = fork(F.normalize(h + branch, p=2, dim=-1))
        return self.readout_gain * self.head(8.0 * mixed), (tap_h, tap_branch, tap_mixed)


class BalancedTap(torch.autograd.Function):
    """Identity fork whose backward adds the tap gradient at a bounded ratio to the task gradient.

    Returns g_task + min(lambda_max, rho * |g_task| / |g_tap|) * g_tap, with norms over the
    whole batch representation. Both incoming gradients arrive in one backward call.
    """

    @staticmethod
    def forward(ctx, representation, rho, lambda_max):
        ctx.save_for_backward(rho)
        ctx.lambda_max = lambda_max
        return representation.clone(), representation.clone()

    @staticmethod
    def backward(ctx, task_grad, tap_grad):
        (rho,) = ctx.saved_tensors
        weight = torch.clamp(rho * torch.linalg.vector_norm(task_grad)
                             / (torch.linalg.vector_norm(tap_grad) + 1e-12), max=ctx.lambda_max)
        return task_grad + weight * tap_grad, None, None


def zscore_taps(taps):
    """Stack taps to [L, B, W] and z-score each unit over the batch (stats stay in the graph)."""
    stacked = torch.stack(taps)
    mean = stacked.mean(dim=1, keepdim=True)
    std = (stacked - mean).square().mean(dim=1, keepdim=True).sqrt()
    return (stacked - mean) / (std + 1e-6)


class UFO(nn.Module):
    """Shared autoencoder over L same-width taps; a one-hot layer id enters the encoder."""

    def __init__(self, width, layers, hidden, bottleneck, generator):
        super().__init__()
        self.width = width
        self.encode_in = nn.Linear(width + layers, hidden)
        self.encode_out = nn.Linear(hidden, bottleneck)
        self.decode_in = nn.Linear(bottleneck, hidden)
        self.decode_out = nn.Linear(hidden, width)
        # nn.Linear's default init, drawn from a private stream so arms share the agent's RNG.
        with torch.no_grad():
            for layer in (self.encode_in, self.encode_out, self.decode_in, self.decode_out):
                bound = 1.0 / np.sqrt(layer.in_features)
                for tensor in (layer.weight, layer.bias):
                    tensor.copy_(torch.empty(tensor.shape, device=generator.device).uniform_(
                        -bound, bound, generator=generator))
        # Fixed start for the PCA control's in-graph subspace iteration.
        self.register_buffer("probe", torch.randn(width, bottleneck, device=generator.device, generator=generator))

    def reconstruct(self, z, detach):
        """z: [L, B, W]. The layer one-hot is the matching weight column added as a bias."""
        params = [p.detach() if detach else p for p in (
            self.encode_in.weight, self.encode_in.bias, self.encode_out.weight, self.encode_out.bias,
            self.decode_in.weight, self.decode_in.bias, self.decode_out.weight, self.decode_out.bias)]
        w1, b1, w2, b2, w3, b3, w4, b4 = params
        layer_bias = w1[:, self.width:].t().unsqueeze(1) + b1
        hidden = F.relu(z @ w1[:, :self.width].t() + layer_bias)
        code = hidden @ w2.t() + b2
        return F.relu(code @ w3.t() + b3) @ w4.t() + b4


def orthonormal_columns(q):
    """Gram-Schmidt over the (few, static) columns of [..., W, k]; matmul-only, capture-safe."""
    columns = []
    for index in range(q.shape[-1]):
        column = q[..., index:index + 1]
        for previous in columns:
            column = column - previous * (previous * column).sum(dim=-2, keepdim=True)
        columns.append(column / torch.linalg.vector_norm(column, dim=-2, keepdim=True).clamp_min(1e-12))
    return torch.cat(columns, dim=-1)


def top_subspace(covariance, probe, iterations=30):
    """Top-k eigenspace by subspace iteration (linalg.eigh syncs on its info code under capture)."""
    q = orthonormal_columns(probe.expand(covariance.shape[0], -1, -1))
    for _ in range(iterations):
        q = orthonormal_columns(covariance @ q)
    return q


def ufo_terms(ufo, taps, mode, bottleneck, select_index, fit_rows):
    """Return (pressure loss for the trunk, UFO fit loss for the UFO's own parameters)."""
    z = zscore_taps(taps)
    if mode == "pca":
        # Envelope theorem: the optimal rank-k reconstruction's gradient in z equals the
        # gradient with the principal subspace held fixed, so the basis is detached.
        with torch.no_grad():
            covariance = z.transpose(1, 2) @ z / z.shape[1]
            basis = top_subspace(covariance, ufo.probe)
        pressure = (z - z @ basis @ basis.transpose(1, 2)).square().mean()
        return pressure, pressure.detach()
    pressure = (ufo.reconstruct(z, detach=True) - z).square().mean()
    if mode == "frozen":
        return pressure, pressure.detach()
    target = z.detach()[:, ::max(z.shape[1] // fit_rows, 1)]
    row_loss = (ufo.reconstruct(target, detach=False) - target).square().mean(dim=-1)
    # Selective fit on each layer's lowest-error rows; the rank is a tensor so the
    # annealing schedule never changes a compiled shape.
    threshold = row_loss.detach().sort(dim=1).values.index_select(1, select_index)
    mask = (row_loss.detach() <= threshold).float()
    return pressure, (row_loss * mask).sum() / mask.sum()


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


def policy_value(agent, observations, forks):
    """Beta parameters, value and per-trunk taps; trunks without a fork run plain forward()."""
    taps = {}
    trunk_outputs = {}
    for name in ("actor", "critic"):
        trunk = getattr(agent, name)
        if name in forks:
            trunk_outputs[name], taps[name] = trunk.tapped(observations, forks[name])
        else:
            trunk_outputs[name] = trunk(observations)
    alpha, beta = (F.softplus(trunk_outputs["actor"]) + 1.0).chunk(2, dim=-1)
    return alpha, beta, trunk_outputs["critic"], taps


def ppo_terms(agent, observations, native_actions, old_logprobs, advantages, returns, old_values, args, forks):
    """Clipped PPO loss on native Beta samples plus the taps for UFO pressure."""
    alpha, beta, newvalue, taps = policy_value(agent, observations, forks)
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
    metrics = (pg_loss.detach(), v_loss.detach(), entropy_loss.detach(), old_approx_kl, approx_kl, clipfrac)
    return loss, metrics, taps


def ppo_loss(agent, ufos, observations, native_actions, old_logprobs, advantages, returns, old_values,
             rho, select_index, args):
    """PPO loss with balanced UFO pressure on the targeted trunks and the UFO fit losses.

    One backward updates both: the trunk sees pressure only through BalancedTap (the UFO's
    parameters are detached there), the UFO sees only its fit on detached representations.
    """
    forks = {name: (lambda r: BalancedTap.apply(r, rho, args.ufo_lambda_max)) for name in ufos}
    loss, metrics, taps = ppo_terms(agent, observations, native_actions, old_logprobs, advantages,
                                    returns, old_values, args, forks)
    ufo_metrics = []
    for name in ("actor", "critic"):
        if name in ufos:
            pressure, fit = ufo_terms(ufos[name], taps[name], args.ufo_mode, args.ufo_bottleneck, select_index,
                                        args.ufo_fit_rows)
            # Pressure enters at unit weight; BalancedTap sets its effective scale.
            loss = loss + pressure + (fit if fit.requires_grad else 0.0)
            ufo_metrics += [pressure.detach(), fit.detach()]
        else:
            zero = loss.new_zeros(())
            ufo_metrics += [zero, zero]
    return loss, torch.stack((*metrics, *ufo_metrics))


def ufo_diagnostics(agent, ufos, observations, native_actions, old_logprobs, advantages, returns,
                    old_values, args, select_index):
    """Uncompiled probe: per-tap |g_ufo| / |g_task| and the effective rank of every tap.

    Taps are detached leaves here, so the task gradient excludes UFO pressure from later taps.
    """
    leaves = {"actor": [], "critic": []}
    task_inputs = {"actor": [], "critic": []}

    def make_fork(name):
        def fork(representation):
            # The task path stays live so each tap's task gradient includes every downstream use;
            # only the UFO path is cut, so later taps' pressure never reaches earlier task grads.
            tap = representation.detach().requires_grad_()
            task_inputs[name].append(representation)
            leaves[name].append(tap)
            return representation, tap
        return fork

    forks = {name: make_fork(name) for name in ("actor", "critic")}
    loss, _, taps = ppo_terms(agent, observations, native_actions, old_logprobs, advantages,
                              returns, old_values, args, forks)
    task_grads = torch.autograd.grad(loss, task_inputs["actor"] + task_inputs["critic"], allow_unused=True)
    out = {}
    for offset, name in ((0, "actor"), (3, "critic")):
        with torch.no_grad():
            z = zscore_taps([tap.detach() for tap in taps[name]])
            eigenvalues = torch.linalg.eigvalsh(z.transpose(1, 2) @ z / z.shape[1]).clamp_min(0)
            p = eigenvalues / eigenvalues.sum(dim=-1, keepdim=True)
            erank = torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum(dim=-1))
            top_k = eigenvalues[..., -args.ufo_bottleneck:].sum(-1) / eigenvalues.sum(-1)
        for layer in range(3):
            out[f"repr/{name}_erank_l{layer}"] = erank[layer]
            out[f"repr/{name}_topk_var_l{layer}"] = top_k[layer]
        if name in ufos:
            pressure, _ = ufo_terms(ufos[name], leaves[name], args.ufo_mode, args.ufo_bottleneck, select_index,
                                    args.ufo_fit_rows)
            tap_grads = torch.autograd.grad(pressure, leaves[name])
            for layer in range(3):
                task_norm = torch.linalg.vector_norm(task_grads[offset + layer])
                tap_norm = torch.linalg.vector_norm(tap_grads[layer])
                out[f"ufo/{name}_raw_ratio_l{layer}"] = tap_norm / (task_norm + 1e-12)
    return out


def validate_args(args):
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
    if args.ufo_target not in {"none", "critic", "actor", "both"}:
        raise ValueError("ufo_target must be none, critic, actor or both")
    if args.ufo_mode not in {"learned", "frozen", "pca"}:
        raise ValueError("ufo_mode must be learned, frozen or pca")
    if not 0 < args.ufo_bottleneck < 64 or args.ufo_hidden <= 0 or args.ufo_fit_rows <= 0:
        raise ValueError("ufo_bottleneck must be in (0, 64) and ufo_hidden positive")
    if not 0 < args.ufo_select_floor <= args.ufo_select_start <= 1:
        raise ValueError("UFO selection fractions must satisfy 0 < floor <= start <= 1")
    if not 0 <= args.ufo_ramp_start <= args.ufo_ramp_end or args.ufo_rho < 0:
        raise ValueError("UFO ramp must be ordered and rho non-negative")
    return args


def ufo_pressure(args, update):
    """Target gradient ratio: zero, then linear to ufo_rho over [ramp_start, ramp_end]."""
    span = max(args.ufo_ramp_end - args.ufo_ramp_start, 1)
    return args.ufo_rho * min(max((update - args.ufo_ramp_start) / span, 0.0), 1.0)


def ufo_fit_count(rows, fit_rows):
    """Number of rows the strided fit subsample keeps from ``rows``."""
    stride = max(rows // fit_rows, 1)
    return (rows + stride - 1) // stride


def ufo_select_index(args, update, rows):
    """0-based rank of the per-layer error threshold under the annealed selection fraction."""
    progress = min(update / max(args.ufo_select_updates, 1), 1.0)
    fraction = args.ufo_select_floor + (args.ufo_select_start - args.ufo_select_floor) * (1.0 - progress)
    return max(int(fraction * ufo_fit_count(rows, args.ufo_fit_rows)), 1) - 1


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
        targets = {"none": (), "critic": ("critic",), "actor": ("actor",), "both": ("actor", "critic")}
        ufo_generator = torch.Generator(device=device).manual_seed(args.seed + 7919)
        ufos = nn.ModuleDict({
            name: UFO(64, 3, args.ufo_hidden, args.ufo_bottleneck, ufo_generator)
            for name in targets[args.ufo_target]
        }).to(device)
        ufo_optimizer = None
        if args.ufo_mode == "learned" and len(ufos):
            ufo_optimizer = optim.Adam(ufos.parameters(), lr=args.ufo_lr, fused=True)
        else:
            ufos.requires_grad_(False)
        ufo_rho = torch.zeros((), device=device)
        ufo_index = torch.zeros(1, dtype=torch.long, device=device)
        actor_parameters, critic_parameters = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())
        value_model = agent.get_value

        def rollout_statistics(observations, native):
            """Old log-probabilities and values for a whole uploaded rollout in one forward."""
            alpha, beta, value = agent.get_policy_and_value(observations)
            return value.flatten(), agent.action_logprob(alpha, beta, native)

        def loss_model(observations, native, old_logprobs, advantages, returns, old_values, rho, select_index):
            return ppo_loss(agent, ufos, observations, native, old_logprobs, advantages, returns, old_values,
                            rho, select_index, args)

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
        update_metrics = torch.empty((max_updates, 10), device=device)
        total_updates = 0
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
                b_values, b_logprobs = rollout_statistics(b_obs, b_native)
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
                        ufo_rho.fill_(ufo_pressure(args, total_updates))
                        ufo_index.fill_(ufo_select_index(args, total_updates, args.minibatch_size))
                        loss, metrics = loss_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices],
                            b_advantages[indices], b_returns[indices], b_values[indices],
                            ufo_rho, ufo_index,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        if ufo_optimizer is not None:
                            ufo_optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(critic_parameters, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        if ufo_optimizer is not None:
                            ufo_optimizer.step()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                        total_updates += 1
                    # Preserve last-minibatch KL, checked after a complete epoch.
                    # This optional control-flow synchronization is intentional.
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            last = update_metrics[updates - 1]
            diagnostics = {}
            if args.ufo_diag_every and (iteration == 1 or iteration % args.ufo_diag_every == 0):
                with timer.span("diagnostics"):
                    probe = slice(None, None, 4)
                    diagnostics = ufo_diagnostics(
                        agent, ufos, b_obs[probe], b_native[probe], b_logprobs[probe],
                        b_advantages[probe], b_returns[probe], b_values[probe], args,
                        torch.tensor([ufo_select_index(args, total_updates, args.batch_size // 4)], device=device))
                    rho_now = ufo_pressure(args, total_updates)
                    for name in list(diagnostics):
                        if "_raw_ratio_" in name:
                            diagnostics[name.replace("_raw_ratio_", "_eff_weight_")] = torch.clamp(
                                rho_now / (diagnostics[name] + 1e-12), max=args.ufo_lambda_max)
            logged = gather_metrics({
                **diagnostics,
                "ufo/actor_pressure": last[6], "ufo/actor_fit": last[7],
                "ufo/critic_pressure": last[8], "ufo/critic_fit": last[9],
                "ufo/rho": torch.tensor(ufo_pressure(args, total_updates)),
                "losses/policy_loss": last[0], "losses/value_loss": last[1],
                "losses/entropy": last[2], "losses/old_approx_kl": last[3],
                "losses/approx_kl": last[4], "losses/clipfrac": update_metrics[:updates, 5].mean(),
                "losses/explained_variance": explained_variance(b_values, b_returns),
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

        transfer.close()
        envs.close()
        if args.save_model:
            model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
            torch.save(agent.state_dict(), model_path)
            print(f"model saved to {model_path}")
            from cleanrl_utils.evals.ppo_eval import evaluate
            episodic_returns = evaluate(
                model_path, make_env, args.env_id, eval_episodes=10,
                run_name=f"{run_name}-eval", Model=Agent, device=device, gamma=args.gamma,
            )
            for index, episodic_return in enumerate(episodic_returns):
                writer.add_scalar("eval/episodic_return", episodic_return, index)
            if args.upload_model:
                from cleanrl_utils.huggingface import push_to_hub
                repo_name = f"{args.env_id}-{args.exp_name}-seed{args.seed}"
                repo_id = f"{args.hf_entity}/{repo_name}" if args.hf_entity else repo_name
                push_to_hub(args, episodic_returns, repo_id, "PPO", f"runs/{run_name}", f"videos/{run_name}-eval")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
