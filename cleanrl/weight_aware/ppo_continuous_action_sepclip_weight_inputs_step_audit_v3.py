# Weight-aware SepClip step audit v3: instrument the unchanged v1 algorithm.
# Attached/detached training, initialization and sampling remain as in v1.
# After each actual Adam/retraction step, compare the updated network under
# its current code with the SAME updated network reading its pre-step code.
# This isolates the finite-step context contribution to the fixed-batch PPO
# objective; it does not equate surrogate improvement with improved return.
import os
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.distributions import Beta, kl_divergence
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

# Per-optimizer-step rows, retained without synchronizing the optimizer path.
AUDIT_METRIC_NAMES = (
    "pre_pg_loss", "pre_v_loss", "post_pg_loss", "post_v_loss",
    "old_code_pg_loss", "old_code_v_loss", "post_approx_kl", "post_clipfrac",
    "old_code_approx_kl", "old_code_clipfrac", "post_entropy", "old_code_entropy",
    "pg_direct_gain", "pg_context_cost", "pg_actual_gain",
    "v_direct_gain", "v_context_cost", "v_actual_gain", "context_beta_kl",
    "actor_code_step_l2", "critic_code_step_l2",
    "actor_code_step_cosine", "critic_code_step_cosine", "entropy_context_delta",
    "pg_context_adam_cost", "pg_context_retraction_cost",
    "v_context_adam_cost", "v_context_retraction_cost",
    "actor_code_adam_step_l2", "critic_code_adam_step_l2",
    "actor_code_retraction_step_l2", "critic_code_retraction_step_l2",
    "direct_step_beta_kl", "actual_step_beta_kl",
)
AUDIT_INDEX = {name: index for index, name in enumerate(AUDIT_METRIC_NAMES)}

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
    """save final weights, normalization, configuration and trainer source"""
    weight_input_mode: Literal["attached", "detached"] = "attached"
    """whether gradients flow through the observed own-parameter values"""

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


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ResidualMLP(nn.Module):
    """Unit residual directions with variance-restored branches and readouts."""

    def __init__(self, observation_dim, output_dim, output_std, weight_input_mode="attached"):
        super().__init__()

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))
        self.weight_input_mode = weight_input_mode

    def initialize_reader(self, projection_seed):
        """Add self-reading after both control trunks have consumed their RNG.

        The projection has fixed output width, so its input can include every
        parameter of the reader itself. Buffers are not model parameters.
        Local RNG leaves the control's initialization/random stream unchanged.
        """
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(projection_seed)
            self.weight_reader = nn.Linear(64, 128, bias=False)
            nn.init.orthogonal_(self.weight_reader.weight, gain=0.01)
        count = sum(parameter.numel() for parameter in self.parameters())
        generator = torch.Generator().manual_seed(projection_seed)
        signs = torch.randint(0, 2, (64, count), generator=generator, dtype=torch.int8)
        projection = signs.to(dtype=torch.float32).mul_(2).sub_(1).div_(np.sqrt(count))
        self.register_buffer("weight_projection", projection)

    def weight_modulation(self):
        """Current own weights as data; only this input edge may be detached.

        The reader still receives ordinary gradients in both modes, including
        when its own weights are detached in their role as observed data.
        """
        flat = torch.cat([parameter.reshape(-1) for parameter in self.parameters()])
        if self.weight_input_mode == "detached":
            flat = flat.detach()
        code = F.layer_norm(F.linear(flat, self.weight_projection), (64,))
        return self.weight_reader(code).view(2, 64)

    def weight_code(self):
        """Diagnostic observation of current parameters; no graph is cached."""
        flat = torch.cat([parameter.reshape(-1) for parameter in self.parameters()])
        return F.layer_norm(F.linear(flat, self.weight_projection), (64,))

    def forward_with_modulation(self, x, modulation):
        h = F.normalize(self.first(x) * (1.0 + modulation[0]), p=2, dim=-1)
        branch = F.normalize(self.second(8.0 * h) * (1.0 + modulation[1]), p=2, dim=-1)
        return self.readout_gain * self.head(8.0 * F.normalize(h + branch, p=2, dim=-1))

    def forward(self, x):
        return self.forward_with_modulation(x, self.weight_modulation())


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
        self.branch_gains = np.empty((2, 64), dtype=np.float32)
        self.refresh()

    @torch.no_grad()
    def refresh(self):
        self.first.refresh()
        self.second.refresh()
        self.head.refresh()
        np.copyto(self.readout_gain, self.actor.readout_gain.detach().cpu().numpy())
        np.add(self.actor.weight_modulation().cpu().numpy(), np.float32(1.0), out=self.branch_gains)

    def _normalize(self, values):
        np.multiply(values, values, out=self.squared)
        np.sum(self.squared, axis=1, keepdims=True, out=self.norm)
        np.sqrt(self.norm, out=self.norm)
        # Match F.normalize's zero-vector definition, including its epsilon.
        np.maximum(self.norm, np.float32(1e-12), out=self.norm)
        np.divide(values, self.norm, out=values)

    def __call__(self, observations):
        np.copyto(self.hidden, self.first(observations))
        np.multiply(self.hidden, self.branch_gains[0], out=self.hidden)
        self._normalize(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.branch)
        np.copyto(self.branch, self.second(self.branch))
        np.multiply(self.branch, self.branch_gains[1], out=self.branch)
        self._normalize(self.branch)
        np.add(self.hidden, self.branch, out=self.hidden)
        self._normalize(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.hidden)
        output = self.head(self.hidden)
        np.multiply(output, self.readout_gain, out=output)
        return output


class Agent(nn.Module):
    def __init__(self, envs, weight_input_mode="attached"):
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
        if weight_input_mode not in {"attached", "detached"}:
            raise ValueError("weight_input_mode must be attached or detached")
        self.critic = ResidualMLP(observation_dim, 1, output_std=1.0, weight_input_mode=weight_input_mode)
        self.actor = ResidualMLP(observation_dim, 2 * self.action_dim, output_std=0.01, weight_input_mode=weight_input_mode)
        self.critic.initialize_reader(projection_seed=1729)
        self.actor.initialize_reader(projection_seed=1730)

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

    def get_policy_and_value_with_codes(self, x, actor_code, critic_code):
        """Updated operational weights with independently supplied observed codes."""
        actor_modulation = self.actor.weight_reader(actor_code).view(2, 64)
        critic_modulation = self.critic.weight_reader(critic_code).view(2, 64)
        actor = self.actor.forward_with_modulation(x, actor_modulation)
        alpha, beta = (F.softplus(actor) + 1.0).chunk(2, dim=-1)
        value = self.critic.forward_with_modulation(x, critic_modulation)
        return alpha, beta, value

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
    metrics = torch.stack((pg_loss.detach(), v_loss.detach(), entropy_loss.detach(),
                           old_approx_kl, approx_kl, clipfrac))
    return loss, metrics


def _ppo_loss_from_statistics(agent, alpha, beta, newvalue, native_actions, old_logprobs, advantages, returns, old_values, args):
    """Same arithmetic as the training objective, supplied with policy statistics."""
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
    metrics = torch.stack((pg_loss.detach(), v_loss.detach(), entropy_loss.detach(),
                           old_approx_kl, approx_kl, clipfrac))
    return loss, metrics



def ppo_loss_with_codes(agent, observations, native_actions, old_logprobs, advantages,
                        returns, old_values, args, actor_code, critic_code):
    """Counterfactual objective; ordinary reader connections remain current."""
    alpha, beta, value = agent.get_policy_and_value_with_codes(observations, actor_code, critic_code)
    return _ppo_loss_from_statistics(agent, alpha, beta, value, native_actions,
                                     old_logprobs, advantages, returns, old_values, args)


@torch.no_grad()
def audit_optimizer_step(agent, observations, native_actions, old_logprobs, advantages,
                         returns, old_values, args, actor_code_before, critic_code_before,
                         pre_metrics, post_adam_actor_code=None, post_adam_critic_code=None,
                         pre_alpha=None, pre_beta=None):
    """Exact finite-step decomposition on the same real optimizer minibatch.

    Parameters are already updated and retracted on entry. Holding only the
    OBSERVED code fixed retains changes to the reader's operational weights.
    Positive context cost means changed observation of the weights worsened
    this fixed-batch objective relative to the direct-connection update alone.
    Adam/retraction context splits also use final operational parameters; only
    their observed codes differ. If post-Adam codes are omitted, they default
    to final codes and the retraction-context contribution is zero. Optional
    pre-step policy statistics supply exact intended/actual update KL; these
    two entries are zero when no pre-policy statistics are supplied.
    """
    actor_code_after = agent.actor.weight_code()
    critic_code_after = agent.critic.weight_code()
    actual_alpha, actual_beta, actual_value = agent.get_policy_and_value_with_codes(
        observations, actor_code_after, critic_code_after,
    )
    direct_alpha, direct_beta, direct_value = agent.get_policy_and_value_with_codes(
        observations, actor_code_before, critic_code_before,
    )
    _, actual = _ppo_loss_from_statistics(
        agent, actual_alpha, actual_beta, actual_value, native_actions,
        old_logprobs, advantages, returns, old_values, args,
    )
    _, direct = _ppo_loss_from_statistics(
        agent, direct_alpha, direct_beta, direct_value, native_actions,
        old_logprobs, advantages, returns, old_values, args,
    )
    if post_adam_actor_code is None:
        post_adam_actor_code = actor_code_after
    if post_adam_critic_code is None:
        post_adam_critic_code = critic_code_after
    adam_alpha, adam_beta, adam_value = agent.get_policy_and_value_with_codes(
        observations, post_adam_actor_code, post_adam_critic_code,
    )
    _, adam = _ppo_loss_from_statistics(
        agent, adam_alpha, adam_beta, adam_value, native_actions,
        old_logprobs, advantages, returns, old_values, args,
    )
    # Context-only KL can be orders smaller than a PPO update. Compute the
    # special-function cancellation in FP64 while retaining FP32 model outputs.
    context_kl = kl_divergence(
        Beta(direct_alpha.double(), direct_beta.double(), validate_args=False),
        Beta(actual_alpha.double(), actual_beta.double(), validate_args=False),
    ).sum(-1).mean().to(actual.dtype)
    if pre_alpha is None or pre_beta is None:
        direct_step_kl = torch.zeros_like(context_kl)
        actual_step_kl = torch.zeros_like(context_kl)
    else:
        pre_distribution = Beta(pre_alpha.double(), pre_beta.double(), validate_args=False)
        direct_step_kl = kl_divergence(
            pre_distribution, Beta(direct_alpha.double(), direct_beta.double(), validate_args=False),
        ).sum(-1).mean().to(actual.dtype)
        actual_step_kl = kl_divergence(
            pre_distribution, Beta(actual_alpha.double(), actual_beta.double(), validate_args=False),
        ).sum(-1).mean().to(actual.dtype)
    return torch.stack((
        pre_metrics[0], pre_metrics[1], actual[0], actual[1], direct[0], direct[1],
        actual[4], actual[5], direct[4], direct[5], actual[2], direct[2],
        pre_metrics[0] - direct[0], actual[0] - direct[0], pre_metrics[0] - actual[0],
        pre_metrics[1] - direct[1], actual[1] - direct[1], pre_metrics[1] - actual[1],
        context_kl, (actor_code_after - actor_code_before).norm(),
        (critic_code_after - critic_code_before).norm(),
        F.cosine_similarity(actor_code_before, actor_code_after, dim=0),
        F.cosine_similarity(critic_code_before, critic_code_after, dim=0),
        actual[2] - direct[2],
        adam[0] - direct[0], actual[0] - adam[0],
        adam[1] - direct[1], actual[1] - adam[1],
        (post_adam_actor_code - actor_code_before).norm(),
        (post_adam_critic_code - critic_code_before).norm(),
        (actor_code_after - post_adam_actor_code).norm(),
        (critic_code_after - post_adam_critic_code).norm(),
        direct_step_kl, actual_step_kl,
    ))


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
        writer.add_text("architecture", "SepClip SiTU-GLU; all own parameters incl reader -> fixed signed 64D sketch -> LayerNorm -> learned 128D branch modulation; mode=" + args.weight_input_mode)
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        source = Path(__file__).read_text()
        Path(f"runs/{run_name}/trainer.py").write_text(source)
        writer.add_text("source", source)
        agent = Agent(envs, weight_input_mode=args.weight_input_mode).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        actor_parameters, critic_parameters = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())
        value_model = agent.get_value

        def rollout_statistics(observations, native):
            """Old log-probabilities and values for a whole uploaded rollout in one forward."""
            alpha, beta, value = agent.get_policy_and_value(observations)
            return value.flatten(), agent.action_logprob(alpha, beta, native)

        def loss_model(observations, native, old_logprobs, advantages, returns, old_values):
            return ppo_loss(agent, observations, native, old_logprobs, advantages, returns, old_values, args)

        def code_model():
            return agent.actor.weight_code(), agent.critic.weight_code()

        def pre_policy_model(observations):
            return (F.softplus(agent.actor(observations)) + 1.0).chunk(2, dim=-1)

        def step_audit_model(observations, native, old_logprobs, advantages, returns,
                             old_values, actor_code_before, critic_code_before, pre_metrics,
                             post_adam_actor_code, post_adam_critic_code, pre_alpha, pre_beta):
            return audit_optimizer_step(
                agent, observations, native, old_logprobs, advantages, returns, old_values,
                args, actor_code_before, critic_code_before, pre_metrics,
                post_adam_actor_code, post_adam_critic_code, pre_alpha, pre_beta,
            )

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            # Batched final-observation counts vary; avoid fixed-shape graph recaptures.
            value_model = torch.compile(value_model, fullgraph=True, dynamic=True,
                                        options={"triton.cudagraphs": False})
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
            # Diagnostics never join or invalidate the learner's CUDA graph trees.
            code_model = graph_compile(code_model)
            pre_policy_model = graph_compile(pre_policy_model)
            step_audit_model = graph_compile(step_audit_model)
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
        update_metrics = torch.empty((max_updates, 6), device=device)
        grad_norms = torch.empty((max_updates, 4), device=device)
        step_audit_metrics = torch.empty((max_updates, len(AUDIT_METRIC_NAMES)), device=device)
        actor_code_before = torch.empty(64, device=device)
        critic_code_before = torch.empty(64, device=device)
        post_adam_actor_code = torch.empty(64, device=device)
        post_adam_critic_code = torch.empty(64, device=device)
        pre_alpha_buffer = torch.empty((args.batch_size, agent.action_dim), device=device)
        pre_beta_buffer = torch.empty_like(pre_alpha_buffer)
        # A full 8M run stores less than 0.7 MiB of raw per-step diagnostics.
        audit_history = torch.full((args.num_iterations, max_updates, len(AUDIT_METRIC_NAMES)), float("nan"))
        audit_steps = torch.empty(args.num_iterations, dtype=torch.int64)
        audit_update_counts = torch.empty(args.num_iterations, dtype=torch.int64)
        snapshot_targets = (1000000, 4000000, 6000000)
        captured_snapshot_targets = set()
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
            # Capture complete real optimizer state and targets before this
            # rollout's first update, enabling same-state counterfactual replay.
            for snapshot_target in snapshot_targets:
                if global_step >= snapshot_target and snapshot_target not in captured_snapshot_targets:
                    torch.save({
                        "agent": {name: value.detach().clone() for name, value in agent.state_dict().items()},
                        "optimizer": optimizer.state_dict(),
                        "shuffle_generator_state": shuffle_generator.get_state(),
                        "batch": {"observations": b_obs, "native_actions": b_native,
                                  "old_logprobs": b_logprobs, "advantages": b_advantages,
                                  "returns": b_returns, "old_values": b_values},
                        "args": vars(args), "source": source, "global_step": global_step,
                        "target_step": snapshot_target, "iteration": iteration,
                    }, Path(f"runs/{run_name}/step_audit_snapshot_{global_step}.pt"))
                    captured_snapshot_targets.add(snapshot_target)
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        with torch.no_grad():
                            actor_code, critic_code = code_model()
                            actor_code_before.copy_(actor_code)
                            critic_code_before.copy_(critic_code)
                            pre_alpha, pre_beta = pre_policy_model(b_obs[indices])
                            pre_alpha_buffer[:len(indices)].copy_(pre_alpha)
                            pre_beta_buffer[:len(indices)].copy_(pre_beta)
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices],
                            b_advantages[indices], b_returns[indices], b_values[indices],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 2] = agent.actor.weight_reader.weight.grad.norm()
                        grad_norms[updates, 3] = agent.critic.weight_reader.weight.grad.norm()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(critic_parameters, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        with torch.no_grad():
                            actor_code, critic_code = code_model()
                            post_adam_actor_code.copy_(actor_code)
                            post_adam_critic_code.copy_(critic_code)
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        step_audit_metrics[updates].copy_(step_audit_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices],
                            b_advantages[indices], b_returns[indices], b_values[indices],
                            actor_code_before, critic_code_before, update_metrics[updates],
                            post_adam_actor_code, post_adam_critic_code,
                            pre_alpha_buffer[:len(indices)], pre_beta_buffer[:len(indices)],
                        ))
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
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                "grad/actor_reader_preclip_norm": grad_norms[:updates, 2].mean(),
                "grad/critic_reader_preclip_norm": grad_norms[:updates, 3].mean(),
            })
            audit_rows = step_audit_metrics[:updates]
            audit_logged = {f"audit/{name}": audit_rows[:, index].mean()
                            for index, name in enumerate(AUDIT_METRIC_NAMES)}
            for prefix in ("pg", "v"):
                cost = audit_rows[:, AUDIT_INDEX[f"{prefix}_context_cost"]]
                direct_gain = audit_rows[:, AUDIT_INDEX[f"{prefix}_direct_gain"]]
                audit_logged[f"audit/{prefix}_context_worse_fraction"] = (cost > 0).float().mean()
                audit_logged[f"audit/{prefix}_context_cost_abs_to_direct_gain_abs"] = (
                    cost.abs().mean() / direct_gain.abs().mean().clamp_min(1e-12)
                )
            audit_logged["audit/context_kl_to_direct_step_kl"] = (
                audit_rows[:, AUDIT_INDEX["context_beta_kl"]].mean()
                / audit_rows[:, AUDIT_INDEX["direct_step_beta_kl"]].mean().clamp_min(1e-30)
            )
            logged.update(gather_metrics(audit_logged))
            # Transfer raw rows only at the existing per-iteration log boundary.
            audit_history[iteration - 1, :updates].copy_(audit_rows.detach().cpu())
            audit_steps[iteration - 1] = global_step
            audit_update_counts[iteration - 1] = updates
            if any(not np.isfinite(value) for name, value in logged.items()
                   if name != "losses/explained_variance"):
                raise FloatingPointError("nonfinite PPO learner metrics")
            with torch.no_grad():
                logged.update(gather_metrics({
                    "weights/actor_modulation_rms": agent.actor.weight_modulation().square().mean().sqrt(),
                    "weights/critic_modulation_rms": agent.critic.weight_modulation().square().mean().sqrt(),
                }))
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

        torch.save({
            "metric_names": AUDIT_METRIC_NAMES, "steps": audit_steps,
            "update_counts": audit_update_counts, "values": audit_history,
            "args": vars(args), "source": source,
            "definition": "Post-Adam/retraction updated network; current versus pre-step observed weight codes on the identical optimizer minibatch. Positive context cost worsens the fixed-batch objective.",
        }, Path(f"runs/{run_name}/step_audit.pt"))
        transfer.close()
        envs.close()
        if args.save_model:
            model_path = Path(f"runs/{run_name}/checkpoint.pt")
            torch.save({
                "agent": agent.state_dict(), "args": vars(args), "global_step": global_step,
                "obs_norm": {name: getattr(obs_norm, name).copy() for name in ("means", "variances", "counts")},
                "source": source,
            }, model_path)
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
