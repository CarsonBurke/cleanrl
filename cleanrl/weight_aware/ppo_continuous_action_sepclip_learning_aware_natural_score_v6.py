# Learning-aware natural score v6: current-context Gaussian natural-gradient credit.
# Preserve v4's objective, conditional PPO, initial weights, sampling and budget.
# Lift the Gaussian functional natural score through the full self-reading Jacobian
# with a minimum-norm solve, then apply SGD. This avoids Adam's first-step sign
# transformation and normally keeps score updates below the unchanged clip budget.
# Round-boundary artifacts are saved atomically every million transitions.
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
from torch.distributions import Beta, Normal
from torch.func import functional_call, jacrev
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
    """save final weights, normalization, configuration and trainer source"""
    meta_enabled: bool = True
    """train the explorers from post-update environmental returns"""
    weight_context: Literal["current", "initial"] = "current"
    """current learner weights or fixed initial weights as explorer context"""
    latent_dim: int = 4
    """independent actor and critic exploration coordinates"""
    latent_scale: float = 0.2
    """scale of the orthonormal branch-modulation directions"""
    meta_learning_rate: float = 0.1
    """SGD learning rate for the current-context natural exploration score"""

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

    def forward_with_modulation(self, x, modulation):
        h = F.normalize(self.first(x) * (1.0 + modulation[..., 0, :]), p=2, dim=-1)
        branch = F.normalize(self.second(8.0 * h) * (1.0 + modulation[..., 1, :]), p=2, dim=-1)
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
    def refresh(self, latent=None):
        self.first.refresh()
        self.second.refresh()
        self.head.refresh()
        np.copyto(self.readout_gain, self.actor.readout_gain.detach().cpu().numpy())
        modulation = self.actor.weight_modulation()
        if latent is not None:
            latent = torch.as_tensor(latent, device=modulation.device, dtype=modulation.dtype)
            latent = latent[..., :self.actor.latent_basis.shape[1]]
            modulation = modulation + F.linear(latent, self.actor.latent_basis).view(2, 64)
        np.add(modulation.cpu().numpy(), np.float32(1.0), out=self.branch_gains)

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


class WeightAwareExplorer(nn.Module):
    """A Gaussian over exogenous choices; its self-observation remains attached."""

    def __init__(self, body_parameter_count, latent_dim=4, projection_seed=3001):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(projection_seed)
            self.head = nn.Linear(64, 2 * latent_dim)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        self.latent_dim = latent_dim
        own_count = sum(parameter.numel() for parameter in self.parameters())
        generator = torch.Generator().manual_seed(projection_seed)
        count = body_parameter_count + own_count
        signs = torch.randint(0, 2, (64, count), generator=generator, dtype=torch.int8)
        projection = signs.float().mul_(2).sub_(1).div_(np.sqrt(count))
        self.register_buffer("body_projection", projection[:, :body_parameter_count].contiguous())
        self.register_buffer("self_projection", projection[:, body_parameter_count:].contiguous())
        self.register_buffer("initial_body_context", torch.full((64,), float("nan")))

    @torch.no_grad()
    def context(self, body, initial=False):
        if initial:
            return self.initial_body_context.clone()
        flat = torch.cat([parameter.detach().reshape(-1) for parameter in body.parameters()])
        return F.linear(flat, self.body_projection).detach().clone()

    @torch.no_grad()
    def set_initial_context(self, body):
        self.initial_body_context.copy_(self.context(body))

    def forward(self, context):
        # Only the body contribution is a frozen snapshot. The explorer observes
        # its CURRENT own parameters, and receives both paths of their gradient.
        own = torch.cat([parameter.reshape(-1) for parameter in self.parameters()])
        code = F.layer_norm(context + F.linear(own, self.self_projection), (64,))
        return self.head(code)

    def distribution(self, context):
        location, log_scale = self(context).chunk(2, dim=-1)
        return Normal(location, log_scale.exp(), validate_args=False)

    @torch.no_grad()
    def sample(self, context, generator):
        distribution = self.distribution(context)
        noise = torch.randn((self.latent_dim,), device=context.device, dtype=context.dtype,
                            generator=generator)
        return (distribution.loc + distribution.scale * noise).detach()

    def log_prob(self, context, latent):
        return self.distribution(context).log_prob(latent.detach()).sum(-1)


def meta_loss(explorer, context, latent, assessment_return, baseline_return, horizon):
    """Collection score credit for a fixed realized inner learner/update.

    The baseline is recorded before sampling and detached. Neither latent nor
    environmental feedback is a differentiable path through the simulator.
    """
    distribution = explorer.distribution(context.detach())
    logprob = distribution.log_prob(latent.detach()).sum(-1)
    improvement = assessment_return.detach() - baseline_return.detach()
    advantage = improvement / horizon
    loss = -advantage * logprob
    metrics = torch.stack((improvement, advantage, logprob.detach(),
                           distribution.loc.detach().norm(), distribution.scale.detach().norm()))
    return loss, metrics


NATURAL_METRIC_NAMES = (
    "solver_info", "lift_residual", "functional_gradient_norm",
    "realized_gradient_norm", "parameter_gradient_norm",
)


def natural_meta_gradients(explorer, context, latent, assessment_return, baseline_return, horizon):
    """Lift a current-context Gaussian natural score through all own-parameter paths.

    The preconditioner depends only on the saved context and current explorer,
    not on the sampled latent or outcome. This preserves zero expected first-
    order credit for a constant action-independent outcome before clipping.
    It is a current-context metric, not a Fisher averaged across learner states.
    """
    parameters = {name: parameter.detach() for name, parameter in explorer.named_parameters()}
    fixed_context = context.detach()

    def functional_output(candidate_parameters):
        return functional_call(explorer, candidate_parameters, (fixed_context,))

    outputs = functional_output(parameters)
    derivatives = jacrev(functional_output)(parameters)
    jacobian = torch.cat([derivatives[name].reshape(2 * explorer.latent_dim, -1)
                          for name in parameters], dim=-1).double()
    location, log_scale = outputs.double().chunk(2, dim=-1)
    displacement = latent.detach().double() - location
    standardized = displacement / log_scale.exp()
    functional_score = torch.cat((displacement, 0.5 * (standardized.square() - 1.0)))
    advantage = (assessment_return.detach().double() - baseline_return.detach().double()) / horizon
    desired = -advantage * functional_score
    gram = jacobian @ jacobian.T
    solution, info = torch.linalg.solve_ex(gram, desired, check_errors=False)
    flat_gradient = jacobian.T @ solution
    realized = jacobian @ flat_gradient
    gradients = []
    offset = 0
    for parameter in parameters.values():
        count = parameter.numel()
        gradients.append(flat_gradient[offset:offset + count].reshape_as(parameter).to(parameter.dtype).detach())
        offset += count
    metrics = torch.stack((info.double(), (realized - desired).norm(), desired.norm(),
                           realized.norm(), flat_gradient.norm())).detach()
    return tuple(gradients), metrics


def atomic_torch_save(payload, path):
    """Publish one complete artifact; cancellation leaves its previous version intact."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def install_latent_basis(trunk, latent_dim, latent_scale, seed):
    """Fixed orthonormal directions, outside the parameter count / inner optimizer."""
    generator = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(128, latent_dim, generator=generator), mode="reduced").Q
    trunk.register_buffer("latent_basis", basis * latent_scale)


class Agent(nn.Module):
    def __init__(self, envs, latent_dim=4, latent_scale=0.2):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("Beta PPO requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("Beta PPO requires finite, strictly ordered action bounds")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.observation_dim = int(np.prod(envs.single_observation_space.shape))
        self.latent_dim = latent_dim
        self.rollout_latent_dim = 2 * latent_dim
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        if not torch.isfinite(self.action_scale).all() or not (self.action_scale > 0).all():
            raise ValueError("action bounds must have a finite positive FP32 range")
        self.register_buffer("log_action_scale", self.action_scale.log())
        self.critic = ResidualMLP(self.observation_dim + latent_dim, 1, output_std=1.0)
        self.actor = ResidualMLP(self.observation_dim, 2 * self.action_dim, output_std=0.01)
        self.critic.initialize_reader(projection_seed=1729)
        self.actor.initialize_reader(projection_seed=1730)
        install_latent_basis(self.actor, latent_dim, latent_scale, seed=3002)
        install_latent_basis(self.critic, latent_dim, latent_scale, seed=3003)
        self.explorer = WeightAwareExplorer(sum(p.numel() for p in self.actor.parameters()), latent_dim, 3004)
        self.critic_explorer = WeightAwareExplorer(sum(p.numel() for p in self.critic.parameters()), latent_dim, 3005)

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

    @torch.no_grad()
    def initialize_contexts(self):
        self.explorer.set_initial_context(self.actor)
        self.critic_explorer.set_initial_context(self.critic)

    def actor_modulation(self, latents):
        extra = F.linear(latents[..., :self.latent_dim], self.actor.latent_basis)
        return self.actor.weight_modulation() + extra.reshape(*extra.shape[:-1], 2, 64)

    def critic_value(self, observations, latents):
        if latents.ndim == 1:
            latents = latents.expand(observations.shape[0], -1)
        actor_latent, critic_latent = latents.split(self.latent_dim, dim=-1)
        extra = F.linear(critic_latent, self.critic.latent_basis)
        modulation = self.critic.weight_modulation() + extra.reshape(*extra.shape[:-1], 2, 64)
        return self.critic.forward_with_modulation(torch.cat((observations, actor_latent), dim=-1), modulation)

    def get_value(self, augmented_observations):
        return self.critic_value(augmented_observations[..., :self.observation_dim],
                                 augmented_observations[..., self.observation_dim:])

    def get_policy_and_value(self, observations, latents):
        logits = self.actor.forward_with_modulation(observations, self.actor_modulation(latents))
        alpha, beta = (F.softplus(logits) + 1.0).chunk(2, dim=-1)
        return alpha, beta, self.critic_value(observations, latents)

    def action_logprob(self, alpha, beta, native_action):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)

    def get_action_and_value(self, observations, action=None, latents=None):
        if latents is None:
            latents = observations.new_zeros((observations.shape[0], self.rollout_latent_dim))
        alpha, beta, value = self.get_policy_and_value(observations, latents)
        if action is None:
            native, physical = sample_beta_actions(alpha, beta, self.action_low, self.action_high)
            action = physical.reshape((observations.shape[0],) + self.action_shape)
        else:
            native = ((action.reshape(observations.shape[0], -1) - self.action_low) / self.action_scale).clamp(
                SAMPLE_EPS, 1.0 - SAMPLE_EPS)
        distribution = Beta(alpha, beta, validate_args=False)
        logprob = (distribution.log_prob(native) - self.log_action_scale).sum(-1)
        entropy = (distribution.entropy() + self.log_action_scale).sum(-1)
        return action, logprob, entropy, value


def ppo_loss(agent, observations, native_actions, old_logprobs, advantages, returns, old_values, args, latents):
    """Pure clipped PPO loss on native Beta samples; no inverse action scaling."""
    alpha, beta, newvalue = agent.get_policy_and_value(observations, latents)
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



def plan_budget(args, horizon):
    """Return warmup transitions, full probe/assessment rounds, and used budget."""
    warmup = horizon * args.num_envs if args.staggered_starts and args.num_envs > 1 else 0
    initial_assessment = horizon * args.num_envs
    round_steps = (args.num_steps + horizon) * args.num_envs
    rounds = (args.total_timesteps - warmup - initial_assessment) // round_steps
    return warmup, rounds, warmup + initial_assessment + rounds * round_steps


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs, args.latent_dim) <= 0:
        raise ValueError("environment, rollout, minibatch, epoch and latent counts must be positive")
    if args.latent_dim > 128 or args.latent_scale <= 0 or args.meta_learning_rate <= 0:
        raise ValueError("invalid latent dimension, latent scale or meta learning rate")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    if args.weight_context not in {"current", "initial"}:
        raise ValueError("weight_context must be current or initial")
    if not args.cuda:
        raise ValueError("CUDA is required")
    horizon = episode_horizon(args.env_id)
    if horizon <= 0:
        raise ValueError("fresh assessment needs a known finite episode horizon")
    for steps in (args.num_steps, horizon):
        batch_size = steps * args.num_envs
        minibatch_size = batch_size // args.num_minibatches
        if minibatch_size <= 0:
            raise ValueError("num_minibatches exceeds a rollout's batch size")
        if args.norm_adv and (minibatch_size < 2 or batch_size % minibatch_size == 1):
            raise ValueError("advantage normalization needs at least two samples per minibatch")
    args.batch_size = args.num_steps * args.num_envs
    args.minibatch_size = args.batch_size // args.num_minibatches
    _, args.num_iterations, _ = plan_budget(args, horizon)
    if args.num_iterations < 1:
        raise ValueError("budget must cover warmup, initial assessment and a full learning round")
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


def make_optimizers(agent, args):
    """Explorer parameters cannot influence the inner update except via sampled data."""
    learner_parameters = tuple(agent.actor.parameters()) + tuple(agent.critic.parameters())
    explorer_parameters = tuple(agent.explorer.parameters()) + tuple(agent.critic_explorer.parameters())
    inner = optim.Adam(learner_parameters, lr=args.learning_rate, eps=1e-5, fused=True)
    outer = optim.SGD(explorer_parameters, lr=args.meta_learning_rate)
    return inner, outer


def copy_normalizer_state(source, destination):
    """Keep native kernel pointer ownership intact while copying running moments."""
    for name in ("means", "variances", "counts"):
        np.copyto(getattr(destination, name), getattr(source, name))
    if hasattr(destination, "returns"):
        destination.returns.fill(0.0)


class RolloutPhase:
    """One host-acted conditional rollout, with independent physics/state storage."""

    def __init__(self, envs, num_steps, args, device, latent_dim):
        self.envs = envs
        self.num_steps = num_steps
        self.num_envs = args.num_envs
        self.obs_shape = envs.single_observation_space.shape
        self.observation_dim = int(np.prod(self.obs_shape))
        self.latent_dim = 2 * latent_dim
        self.device = device
        self.gamma, self.gae_lambda = args.gamma, args.gae_lambda
        self.obs_norm = VectorObsNorm(self.num_envs, self.obs_shape)
        self.rew_norm = VectorRewardNorm(self.num_envs, args.gamma)
        self.transfer = RolloutTransfer(
            num_steps, self.num_envs, self.obs_shape, device,
            non_blocking=args.non_blocking_transfers,
            fields={"observations": self.obs_shape,
                    "native_actions": (int(np.prod(envs.single_action_space.shape)),),
                    "latents": (self.latent_dim,)},
        )
        self.bootstraps = TruncationBootstrapCache(
            num_steps, self.num_envs, (self.observation_dim + self.latent_dim,),
        )
        self.augmented = np.empty((self.num_envs, self.observation_dim + self.latent_dim), np.float32)
        self.next_obs = None
        self.suppress = np.zeros(self.num_envs, dtype=bool)
        self.first_episode_returns = np.full(self.num_envs, np.nan, dtype=np.float64)

    def reset(self, seed, source=None):
        if source is not None:
            copy_normalizer_state(source.obs_norm, self.obs_norm)
            copy_normalizer_state(source.rew_norm, self.rew_norm)
        raw, _ = self.envs.reset(seed=seed)
        self.next_obs = self.obs_norm.normalize(raw)
        self.suppress.fill(False)

    def collect(self, agent, host_actor, sample_actions, sampler, latent, writer,
                global_step, timer, name):
        if self.next_obs is None:
            raise RuntimeError("phase must be initialized before collection")
        self.bootstraps.reset()
        self.first_episode_returns.fill(np.nan)
        latent_np = np.asarray(latent, dtype=np.float32).reshape(self.latent_dim)
        latent_rows = np.broadcast_to(latent_np, (self.num_envs, self.latent_dim))
        self.augmented[:, self.observation_dim:] = latent_rows
        host_actor.refresh(latent_np)
        for step in range(self.num_steps):
            with timer.span("rollout", use_cuda=False):
                observations = self.next_obs
                native, actions = sample_actions(host_actor(observations), sampler)
                if not np.isfinite(actions).all():
                    raise FloatingPointError("nonfinite exploration action")
            with timer.span("env", use_cuda=False):
                raw, rewards, terms, truncs, infos = self.envs.step(actions.reshape(
                    (self.num_envs,) + agent.action_shape))
            with timer.span("normalize_transfer", use_cuda=False):
                normalized_rewards = self.rew_norm.normalize(rewards, terms)
                self.next_obs, transition_obs = self.obs_norm.normalize_step(raw, terms, truncs, infos)
                self.augmented[:, :self.observation_dim] = transition_obs
                self.bootstraps.push_normalized(step, truncs, self.augmented)
                # Sampler/mirror storage is overwritten by the next step.
                self.transfer.push(step, normalized_rewards, terms, truncs,
                                   observations=observations, native_actions=native, latents=latent_rows)
            global_step += self.num_envs
            for index, info in enumerate(infos.get("final_info", ())):
                if info and "episode" in info:
                    episode_return = float(info["episode"]["r"])
                    if not np.isfinite(self.first_episode_returns[index]):
                        self.first_episode_returns[index] = episode_return
                    if self.suppress[index]:
                        self.suppress[index] = False
                        continue
                    writer.add_scalar("charts/all_episodic_return", episode_return, global_step)
                    if name == "assessment":
                        writer.add_scalar("charts/episodic_return", episode_return, global_step)
                    writer.add_scalar(f"charts/{name}_return", episode_return, global_step)
                    writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                    print(f"global_step={global_step}, phase={name}, episodic_return={episode_return}")
        return global_step

    @torch.no_grad()
    def batch(self, agent, rollout_statistics, value_model, gae_fn):
        batch = self.transfer.upload()
        observations = batch.fields["observations"].flatten(0, 1)
        native = batch.fields["native_actions"].flatten(0, 1)
        latents = batch.fields["latents"].flatten(0, 1)
        values, logprobs = rollout_statistics(observations, native, latents)
        tail_obs = self.transfer.observation(self.next_obs)
        tail_latents = latents[-self.num_envs:]
        tail_value = value_model(torch.cat((tail_obs, tail_latents), dim=-1)).flatten()
        truncation_values = self.bootstraps.resolve(value_model, self.device)
        advantages, returns = gae_fn(
            batch.rewards, values.view(self.num_steps, self.num_envs),
            batch.terminations, batch.truncations, truncation_values, tail_value,
            self.gamma, self.gae_lambda,
        )
        return {"observations": observations, "native": native, "latents": latents,
                "old_values": values, "old_logprobs": logprobs,
                "advantages": advantages.flatten().clone(), "returns": returns.flatten().clone()}

    def assessment_return(self):
        if not np.isfinite(self.first_episode_returns).all():
            raise RuntimeError("fresh assessment failed to complete an episode in every environment")
        return float(self.first_episode_returns.mean())

    def close(self):
        self.transfer.close()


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
    horizon = episode_horizon(args.env_id)
    expected_warmup, rounds, expected_total = plan_budget(args, horizon)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb
        wandb.init(project=args.wandb_project_name, entity=args.wandb_entity,
                   sync_tensorboard=True, config=vars(args), name=run_name,
                   monitor_gym=True, save_code=True)
    with ExitStack() as resources:
        writer = SummaryWriter(f"runs/{run_name}")
        resources.callback(writer.close)
        source = Path(__file__).read_text()
        Path(f"runs/{run_name}/trainer.py").write_text(source)
        writer.add_text("source", source)
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        writer.add_text("objective", "Fresh zero-latent return after one probe PPO update credits actor and critic latent choices by summed log-probability scores; assessment data then trains PPO.")
        probe_envs = make_training_env(args, run_name + "-probe")
        resources.callback(probe_envs.close)
        assessment_envs = make_training_env(args, run_name + "-assessment")
        resources.callback(assessment_envs.close)
        agent = Agent(probe_envs, args.latent_dim, args.latent_scale).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        agent.initialize_contexts()
        optimizer, meta_optimizer = make_optimizers(agent, args)
        actor_parameters, critic_parameters = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())
        actor_explorer_parameters = tuple(agent.explorer.parameters())
        critic_explorer_parameters = tuple(agent.critic_explorer.parameters())
        value_model = agent.get_value

        def rollout_statistics(observations, native, latents):
            alpha, beta, value = agent.get_policy_and_value(observations, latents)
            return value.flatten(), agent.action_logprob(alpha, beta, native)

        def loss_model(observations, native, old_logprobs, advantages, returns, old_values, latents):
            return ppo_loss(agent, observations, native, old_logprobs, advantages,
                            returns, old_values, args, latents)

        def outer_loss(actor_context, critic_context, actor_latent, critic_latent,
                       score, baseline):
            actor_loss, actor_metrics = meta_loss(agent.explorer, actor_context, actor_latent,
                                                  score, baseline, horizon)
            critic_loss, critic_metrics = meta_loss(agent.critic_explorer, critic_context, critic_latent,
                                                    score, baseline, horizon)
            return actor_loss + critic_loss, torch.cat((actor_metrics, critic_metrics))

        def natural_models(actor_context, critic_context, actor_latent, critic_latent,
                           score, baseline):
            actor_gradients, actor_metrics = natural_meta_gradients(
                agent.explorer, actor_context, actor_latent, score, baseline, horizon)
            critic_gradients, critic_metrics = natural_meta_gradients(
                agent.critic_explorer, critic_context, critic_latent, score, baseline, horizon)
            return actor_gradients, critic_gradients, torch.cat((actor_metrics, critic_metrics))

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            value_model = torch.compile(value_model, fullgraph=True, dynamic=True,
                                        options={"triton.cudagraphs": False})
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
            outer_loss = torch.compile(outer_loss, fullgraph=True, options={"triton.cudagraphs": False})
            natural_models = torch.compile(natural_models, fullgraph=True, options={"triton.cudagraphs": False})
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        probe = RolloutPhase(probe_envs, args.num_steps, args, device, args.latent_dim)
        assessment = RolloutPhase(assessment_envs, horizon, args, device, args.latent_dim)
        for phase in (probe, assessment):
            resources.callback(phase.close)
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, low, high)
        sampler = np.random.default_rng(args.seed)
        latent_generator = torch.Generator(device=device).manual_seed(args.seed + 200000)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        zero_latent = np.zeros(2 * args.latent_dim, dtype=np.float32)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        global_step = 0
        meta_history = []

        def warmup_action(observations):
            _, actions = sample_actions(host_actor(observations), sampler)
            return actions.reshape((args.num_envs,) + agent.action_shape)

        if expected_warmup:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            warm = run_phase_warmup(probe_envs, obs_norm=probe.obs_norm,
                                    rew_norm=probe.rew_norm, act_fn=warmup_action,
                                    horizon=horizon, phase_offsets=phases, seed=args.seed)
            probe.next_obs, probe.suppress = warm.next_obs, warm.suppress_mask
            global_step = warm.transitions
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            if global_step != expected_warmup:
                raise RuntimeError("warmup transition accounting differs from planned budget")
        else:
            probe.reset(args.seed)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        def train_batch(batch):
            progress = max(0.0, 1.0 - global_step / args.total_timesteps)
            if args.anneal_lr:
                optimizer.param_groups[0]["lr"] = progress * args.learning_rate
            count = batch["observations"].shape[0]
            minibatch_size = count // args.num_minibatches
            max_updates = args.update_epochs * ((count + minibatch_size - 1) // minibatch_size)
            update_metrics = torch.empty((max_updates, 6), device=device)
            grad_norms = torch.empty((max_updates, 2), device=device)
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(count, minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            batch["observations"][indices], batch["native"][indices],
                            batch["old_logprobs"][indices], batch["advantages"][indices],
                            batch["returns"][indices], batch["old_values"][indices], batch["latents"][indices],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(critic_parameters, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break
            last = update_metrics[updates - 1]
            return gather_metrics({
                "losses/policy_loss": last[0], "losses/value_loss": last[1],
                "losses/entropy": last[2], "losses/approx_kl": last[4],
                "losses/clipfrac": update_metrics[:updates, 5].mean(),
                "losses/explained_variance": explained_variance(batch["old_values"], batch["returns"]),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
            })

        def log_phase(logged, phase_start, step_start):
            if any(not np.isfinite(value) for name, value in logged.items()
                   if name != "losses/explained_variance"):
                raise FloatingPointError("nonfinite learner or exploration metric")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            elapsed = time.perf_counter() - start_time
            writer.add_scalar("charts/SPS", global_step / elapsed, global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - step_start) / (time.perf_counter() - phase_start), global_step)
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            for name, value in timer.summary().items():
                writer.add_scalar(f"timing/{name}_s", value["total_s"], global_step)
            timer.reset()
            writer.flush()

        def save_checkpoint(round_index):
            atomic_torch_save({"history": meta_history, "args": vars(args),
                               "global_step": global_step, "round": round_index,
                               "source": source}, f"runs/{run_name}/meta_history.pt")
            if args.save_model:
                atomic_torch_save({
                    "agent": agent.state_dict(), "optimizer": optimizer.state_dict(),
                    "meta_optimizer": meta_optimizer.state_dict(), "args": vars(args),
                    "global_step": global_step, "round": round_index, "source": source,
                    "probe_obs_norm": {name: getattr(probe.obs_norm, name).copy() for name in ("means", "variances", "counts")},
                    "assessment_obs_norm": {name: getattr(assessment.obs_norm, name).copy() for name in ("means", "variances", "counts")},
                    "probe_reward_norm": {name: getattr(probe.rew_norm, name).copy() for name in ("means", "variances", "counts", "returns")},
                    "latent_generator_state": latent_generator.get_state(),
                    "shuffle_generator_state": shuffle_generator.get_state(),
                }, f"runs/{run_name}/checkpoint.pt")

        next_checkpoint_step = 1000000

        # Establish an action-independent baseline before the first latent draw.
        phase_start, step_start = time.perf_counter(), global_step
        assessment.reset(args.seed + 100000, source=probe)
        global_step = assessment.collect(agent, host_actor, sample_actions, sampler,
                                         zero_latent, writer, global_step, timer, "assessment")
        baseline_return = assessment.assessment_return()
        with timer.span("gae"), torch.no_grad():
            batch = assessment.batch(agent, rollout_statistics, value_model, gae_fn)
        logged = train_batch(batch)
        logged["meta/initial_assessment_return"] = baseline_return
        log_phase(logged, phase_start, step_start)

        for round_index in range(1, rounds + 1):
            phase_start, step_start = time.perf_counter(), global_step
            # This scalar is fixed before either exploration choice is sampled.
            pending_baseline = baseline_return
            actor_context = agent.explorer.context(agent.actor, initial=args.weight_context == "initial")
            critic_context = agent.critic_explorer.context(agent.critic, initial=args.weight_context == "initial")
            actor_latent = agent.explorer.sample(actor_context, latent_generator)
            critic_latent = agent.critic_explorer.sample(critic_context, latent_generator)
            latent = torch.cat((actor_latent, critic_latent)).cpu().numpy()
            global_step = probe.collect(agent, host_actor, sample_actions, sampler, latent,
                                        writer, global_step, timer, "probe")
            with timer.span("gae"), torch.no_grad():
                batch = probe.batch(agent, rollout_statistics, value_model, gae_fn)
            logged = train_batch(batch)
            log_phase(logged, phase_start, step_start)

            phase_start, step_start = time.perf_counter(), global_step
            # Fresh reset prevents favorable probe end states from masquerading as learning.
            assessment.reset(args.seed + 100000 + round_index * args.num_envs, source=probe)
            global_step = assessment.collect(agent, host_actor, sample_actions, sampler, zero_latent,
                                             writer, global_step, timer, "assessment")
            score = assessment.assessment_return()
            score_tensor = torch.tensor(score, dtype=torch.float32, device=device)
            baseline_tensor = torch.tensor(pending_baseline, dtype=torch.float32, device=device)
            with timer.span("meta"):
                actor_norm_before = torch.stack([p.detach().square().sum() for p in actor_explorer_parameters]).sum().sqrt()
                critic_norm_before = torch.stack([p.detach().square().sum() for p in critic_explorer_parameters]).sum().sqrt()
                # The unchanged score loss remains a diagnostic; its raw gradient
                # is not passed through Adam or a sample-dependent sign transform.
                with torch.no_grad():
                    loss, outer_metrics = outer_loss(actor_context, critic_context, actor_latent,
                                                     critic_latent, score_tensor, baseline_tensor)
                if args.meta_enabled:
                    if args.anneal_lr:
                        meta_optimizer.param_groups[0]["lr"] = args.meta_learning_rate * max(0.0, 1.0 - global_step / args.total_timesteps)
                    actor_gradients, critic_gradients, natural_metrics = natural_models(
                        actor_context, critic_context, actor_latent, critic_latent,
                        score_tensor, baseline_tensor)
                    meta_optimizer.zero_grad(set_to_none=True)
                    for parameter, gradient in zip(actor_explorer_parameters, actor_gradients):
                        parameter.grad = gradient.detach()
                    for parameter, gradient in zip(critic_explorer_parameters, critic_gradients):
                        parameter.grad = gradient.detach()
                    actor_meta_norm = nn.utils.clip_grad_norm_(actor_explorer_parameters, args.max_grad_norm, foreach=True)
                    critic_meta_norm = nn.utils.clip_grad_norm_(critic_explorer_parameters, args.max_grad_norm, foreach=True)
                    meta_optimizer.step()
                else:
                    actor_meta_norm = torch.zeros((), device=device)
                    critic_meta_norm = torch.zeros((), device=device)
                    natural_metrics = torch.zeros(2 * len(NATURAL_METRIC_NAMES), device=device)
                meta_logged = gather_metrics({
                    "meta/post_update_return": score_tensor,
                    "meta/baseline_return": baseline_tensor,
                    "meta/improvement": outer_metrics[0], "meta/advantage": outer_metrics[1],
                    "meta/loss": loss.detach(),
                    "meta/actor_logprob": outer_metrics[2], "meta/actor_location_norm": outer_metrics[3],
                    "meta/actor_scale_norm": outer_metrics[4],
                    "meta/critic_logprob": outer_metrics[7], "meta/critic_location_norm": outer_metrics[8],
                    "meta/critic_scale_norm": outer_metrics[9],
                    "meta/actor_preclip_norm": actor_meta_norm,
                    "meta/critic_preclip_norm": critic_meta_norm,
                    "meta/actor_parameter_norm_before": actor_norm_before,
                    "meta/critic_parameter_norm_before": critic_norm_before,
                    "meta/actor_parameter_norm_after": torch.stack([p.detach().square().sum() for p in actor_explorer_parameters]).sum().sqrt(),
                    "meta/critic_parameter_norm_after": torch.stack([p.detach().square().sum() for p in critic_explorer_parameters]).sum().sqrt(),
                })
                natural_logged = gather_metrics({
                    f"meta/natural_{head}_{name}": natural_metrics[index + head_index * len(NATURAL_METRIC_NAMES)]
                    for head_index, head in enumerate(("actor", "critic"))
                    for index, name in enumerate(NATURAL_METRIC_NAMES)
                })
                meta_logged.update(natural_logged)
                # solve_ex never synchronizes for error checking inside the
                # optimizer path. Validate its status at the existing log boundary.
                if (meta_logged["meta/natural_actor_solver_info"] != 0 or
                        meta_logged["meta/natural_critic_solver_info"] != 0):
                    raise FloatingPointError("current-context natural-gradient Gram solve failed")
                if any(not np.isfinite(value) for value in natural_logged.values()):
                    raise FloatingPointError("nonfinite current-context natural-gradient diagnostic")
            meta_history.append({"round": round_index, "global_step": global_step,
                                 "actor_latent": actor_latent.cpu(), "critic_latent": critic_latent.cpu(),
                                 "actor_context": actor_context.cpu(), "critic_context": critic_context.cpu(),
                                 "metrics": meta_logged})
            baseline_return = score
            # Assessment transitions train the ordinary learner only after their
            # fresh environmental reward has credited the preceding choices.
            with timer.span("gae"), torch.no_grad():
                batch = assessment.batch(agent, rollout_statistics, value_model, gae_fn)
            logged = train_batch(batch)
            logged.update(meta_logged)
            log_phase(logged, phase_start, step_start)
            if global_step >= next_checkpoint_step:
                save_checkpoint(round_index)
                while next_checkpoint_step <= global_step:
                    next_checkpoint_step += 1000000
            print(f"round={round_index}/{rounds}, global_step={global_step}, post_update_return={score}, improvement={score - pending_baseline}")

        if global_step != expected_total or global_step > args.total_timesteps:
            raise RuntimeError("interaction accounting differs from the declared budget")
        save_checkpoint(rounds)


if __name__ == "__main__":
    main()
