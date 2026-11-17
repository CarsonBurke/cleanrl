# Curvature-scaled DCT v6: v5 with theta_q=a_q/(2q-1)^2, a initialized to zero.
# Preserve the GLU scaffold, initial policy, critic and nominal Adam settings.
# Hypothesis: suppressing high-mode physical steps reduces unnecessary learned
# curvature. This is an optimization-coordinate change, not a curvature bound;
# Adam epsilon can further suppress small-gradient high-frequency updates.
import copy
import os
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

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
    """save final weights and update diagnostics near 1M, 2M and 4M steps"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 0.0024
    """critic learning rate and base rate for the actor multiplier"""
    actor_lr_scale: float = 1.0
    """actor Adam learning rate as a fraction of the critic learning rate"""
    learn_dct: bool = True
    """learn cap corrections; false is the same-mirror frozen-zero control"""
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


class DCTCapResidual(nn.Module):
    """The v5 basis with curvature-scaled trainable coefficient coordinates."""

    def __init__(self, width, coefficients=6):
        super().__init__()
        self.spectral_weights = nn.Parameter(torch.zeros(width, coefficients))
        harmonics = (2 * torch.arange(coefficients) + 1).to(torch.get_default_dtype())
        self.register_buffer("coefficient_scale", harmonics.square().reciprocal())
        self.register_buffer("frequencies", (2 * torch.arange(coefficients) + 1) * (np.pi / 2))

    @property
    def coefficients(self):
        """Physical coefficients used by forward, host mirror and diagnostics."""
        return self.spectral_weights * self.coefficient_scale

    def basis(self, coordinate):
        # Author phase with z=coordinate+1/N: omega*(z+1-1/N).
        return torch.cos((coordinate.unsqueeze(-1) + 1.0) * self.frequencies)

    def forward(self, coordinate):
        return (self.basis(coordinate) * self.coefficients).sum(dim=-1)


class DCTGLUBranch(SiTUGLUBranch):
    """Control GLU plus a scalar cap correction, sharing the down projection."""

    def __init__(self, in_dim, out_dim):
        super().__init__(in_dim, out_dim)
        self.activation = DCTCapResidual(self.hidden_dim)

    def forward(self, x):
        base = super().forward(x)
        gate, up = self.gate(x), self.up(x)
        correction = self.activation(torch.tanh(gate / 4.0))
        correction = (correction * torch.sigmoid(gate)) * (25.0 * torch.tanh(up / 25.0))
        # Separate down passes retain the original fused control path at theta=0.
        return base + self.down(correction)


class ResidualMLP(nn.Module):
    """Original spherical GLU stream; the actor alone adapts its gate caps."""

    def __init__(self, observation_dim, output_dim, output_std, adaptive=False):
        super().__init__()

        def stage(in_dim):
            branch_type = DCTGLUBranch if adaptive else SiTUGLUBranch
            return nn.Sequential(init_situglu_branch(branch_type(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def forward(self, x):
        h = F.normalize(self.first(x), p=2, dim=-1)
        branch = F.normalize(self.second(8.0 * h), p=2, dim=-1)
        return self.readout_gain * self.head(8.0 * F.normalize(h + branch, p=2, dim=-1))


class DCTStageMirror:
    """Original native SiTU path plus a separately mirrored DCT correction."""

    def __init__(self, stage, num_envs):
        branch = stage[0]
        self.source = branch.activation
        # Native graph intentionally interprets this subclass as its SiTU base:
        # its gate/up/down tensors are unchanged; the correction is added below.
        self.base = make_host_mirror(stage, num_envs)
        self.gate = make_host_mirror(nn.Sequential(branch.gate), num_envs)
        self.up = make_host_mirror(nn.Sequential(branch.up), num_envs)
        self.down = make_host_mirror(nn.Sequential(branch.down), num_envs)
        width, count = self.source.coefficients.shape
        self.coefficients = np.empty((width, count), dtype=np.float32)
        self.frequencies = self.source.frequencies.detach().cpu().numpy().copy()
        self.basis = np.empty((num_envs, width, count), dtype=np.float32)
        self.coordinate = np.empty((num_envs, width), dtype=np.float32)
        self.sigmoid = np.empty_like(self.coordinate)
        self.product = np.empty_like(self.coordinate)
        self.capped_up = np.empty_like(self.coordinate)
        self.refresh()

    def refresh(self):
        for mirror in (self.base, self.gate, self.up, self.down):
            mirror.refresh()
        np.copyto(self.coefficients, self.source.coefficients.detach().cpu().numpy())

    def __call__(self, observations):
        base = self.base(observations)
        gate, up = self.gate(observations), self.up(observations)
        np.multiply(gate, np.float32(.25), out=self.coordinate)
        np.tanh(self.coordinate, out=self.coordinate)
        np.add(self.coordinate[:, :, None], np.float32(1.), out=self.basis)
        np.multiply(self.basis, self.frequencies, out=self.basis)
        np.cos(self.basis, out=self.basis)
        np.multiply(self.basis, self.coefficients, out=self.basis)
        np.sum(self.basis, axis=-1, out=self.product)
        # Stable FP32 sigmoid, including extreme diagnostic inputs.
        np.negative(gate, out=self.sigmoid)
        np.logaddexp(np.float32(0.), self.sigmoid, out=self.sigmoid)
        np.negative(self.sigmoid, out=self.sigmoid)
        np.exp(self.sigmoid, out=self.sigmoid)
        np.multiply(self.product, self.sigmoid, out=self.product)
        np.divide(up, np.float32(25.), out=self.capped_up)
        np.tanh(self.capped_up, out=self.capped_up)
        np.multiply(self.capped_up, np.float32(25.), out=self.capped_up)
        np.multiply(self.product, self.capped_up, out=self.product)
        np.add(base, self.down(self.product), out=base)
        return base


class ResidualHostMirror:
    """Compose FP32 adaptive GLU mirrors without changing shared implementations.

    Stage outputs are permanent buffers; copy the first before calling the
    second, and add into our own permanent buffer before evaluating the head.
    """

    def __init__(self, actor, num_envs):
        self.first = DCTStageMirror(actor.first, num_envs)
        self.second = DCTStageMirror(actor.second, num_envs)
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
    def __init__(self, envs, learn_dct=True):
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
        self.actor = ResidualMLP(observation_dim, 2 * self.action_dim, output_std=0.01, adaptive=True)
        for stage in (self.actor.first, self.actor.second):
            stage[0].activation.spectral_weights.requires_grad_(learn_dct)

    @torch.no_grad()
    def initialize_matrices(self):
        self.normalize_matrices()

    @torch.no_grad()
    def normalize_matrices(self):
        """Exactly the control's gate/up rows, down columns and head rows."""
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


@torch.no_grad()
def dct_diagnostics(agent, observations):
    """Physical gate derivatives include cap and sigmoid chain-rule factors."""
    result = {}
    trunk = agent.actor
    first = F.normalize(trunk.first(observations), p=2, dim=-1)
    for name, stage, inputs in (("first", trunk.first, observations),
                                ("second", trunk.second, 8.0 * first)):
        branch = stage[0]
        gate = branch.gate(inputs)
        t = torch.tanh(gate / 4.0)
        omega = branch.activation.frequencies
        coefficients = branch.activation.coefficients
        phase = (t.unsqueeze(-1) + 1.) * omega
        correction = (coefficients * phase.cos()).sum(-1)
        derivative_t = -(coefficients * omega * phase.sin()).sum(-1)
        curvature_t = -(coefficients * omega.square() * phase.cos()).sum(-1)
        dt = (1 - t.square()) / 4
        ddt = -t * (1 - t.square()) / 8
        cap = 4 * t + correction
        dcap = (4 + derivative_t) * dt
        ddcap = curvature_t * dt.square() + (4 + derivative_t) * ddt
        sigmoid = torch.sigmoid(gate)
        ds = sigmoid * (1 - sigmoid)
        slope = dcap * sigmoid + cap * ds
        curvature = ddcap * sigmoid + 2 * dcap * ds + cap * ds * (1 - 2 * sigmoid)
        prefix = f"dct/actor_{name}"
        result[f"{prefix}/correction_rms"] = correction.square().mean().sqrt()
        result[f"{prefix}/gate_slope_rms"] = slope.square().mean().sqrt()
        result[f"{prefix}/gate_curvature_rms"] = curvature.square().mean().sqrt()
        result[f"{prefix}/cap_coordinate_abs_max"] = t.abs().max()
        for index, energy in enumerate(coefficients.square().mean(0).unbind()):
            result[f"{prefix}/energy_q{2 * index + 1}"] = energy
    return result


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


def validate_args(args):
    if not np.isfinite(args.actor_lr_scale) or args.actor_lr_scale <= 0:
        raise ValueError("actor_lr_scale must be finite and positive")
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


def make_optimizer(agent, args):
    """Disjoint groups preserve parameter order; the critic keeps its base LR."""
    return optim.Adam([
        {"params": tuple(agent.critic.parameters()), "lr": args.learning_rate},
        {"params": tuple(agent.actor.parameters()), "lr": args.learning_rate * args.actor_lr_scale},
    ], lr=args.learning_rate, eps=1e-5, fused=True)


def set_learning_rates(optimizer, args, fraction):
    optimizer.param_groups[0]["lr"] = args.learning_rate * fraction
    optimizer.param_groups[1]["lr"] = args.learning_rate * fraction * args.actor_lr_scale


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
        writer.add_text("architecture", "Curvature-scaled DCT v6: v5 with physical coefficients a/(2q-1)^2; same initial function, GLU, critic and nominal optimizer settings")
        writer.add_text("reference", "https://github.com/marcmartinezgost/enn/tree/2adbc06a56ae179cad60b2eb20385f7f32f0f670 — odd-frequency basis; adapter initialization is zero")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, learn_dct=args.learn_dct).to(device)
        source = Path(__file__).read_text()
        writer.add_text("source", source)
        writer.add_scalar("architecture/actor_parameters", sum(p.numel() for p in agent.actor.parameters()), 0)
        writer.add_scalar("architecture/critic_parameters", sum(p.numel() for p in agent.critic.parameters()), 0)
        initialize_matrices = agent.initialize_matrices
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            initialize_matrices = torch.compile(initialize_matrices, fullgraph=True,
                                                options={"triton.cudagraphs": False})
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        initialize_matrices()
        optimizer = make_optimizer(agent, args)
        actor_parameters, critic_parameters = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())
        coefficient_parameters = tuple(stage[0].activation.spectral_weights for stage in (agent.actor.first, agent.actor.second))
        coefficient_scales = tuple(stage[0].activation.coefficient_scale for stage in (agent.actor.first, agent.actor.second))
        value_model = agent.get_value

        def rollout_statistics(observations, native):
            """Old log-probabilities and values for a whole uploaded rollout in one forward."""
            alpha, beta, value = agent.get_policy_and_value(observations)
            return value.flatten(), agent.action_logprob(alpha, beta, native)

        def loss_model(observations, native, old_logprobs, advantages, returns, old_values):
            return ppo_loss(agent, observations, native, old_logprobs, advantages, returns, old_values, args)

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
        update_metrics = torch.empty((max_updates, 6), device=device)
        grad_norms = torch.empty((max_updates, 4), device=device)
        sample_count = min(256, args.batch_size)
        sample_positions = torch.arange(sample_count, device=device)
        diagnostic_indices = (sample_positions * max(1, args.batch_size // sample_count)
                              + sample_positions % args.num_envs) % args.batch_size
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
        captured_targets = set()

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                set_learning_rates(optimizer, args, 1.0 - (iteration - 1.0) / args.num_iterations)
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
            capture_target = next((target for target in (1_000_000, 2_000_000, 4_000_000)
                                   if global_step >= target and target not in captured_targets), None) if args.save_model else None
            pre_update = None
            if capture_target is not None:
                pre_update = {"model": {name: value.detach().clone() for name, value in agent.state_dict().items()},
                              "optimizer": copy.deepcopy(optimizer.state_dict()),
                              "shuffle_rng": shuffle_generator.get_state()}
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices],
                            b_advantages[indices], b_returns[indices], b_values[indices],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        if args.learn_dct:
                            grad_norms[updates, 2] = torch.stack([
                                parameter.grad.square().sum() for parameter in coefficient_parameters
                            ]).sum().sqrt()
                            grad_norms[updates, 3] = torch.stack([
                                (parameter.grad / scale).square().sum()
                                for parameter, scale in zip(coefficient_parameters, coefficient_scales)
                            ]).sum().sqrt()
                        else:
                            grad_norms[updates, 2:4].zero_()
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
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                "grad/actor_dct_preclip_norm": grad_norms[:updates, 2].mean(),
                "grad/actor_effective_coefficient_preclip_norm": grad_norms[:updates, 3].mean(),
                "grad/actor_dct_squared_norm_fraction": (grad_norms[:updates, 2].square() / grad_norms[:updates, 0].square().clamp_min(1e-24)).mean(),
                "grad/actor_clip_fraction": (grad_norms[:updates, 0] > args.max_grad_norm).float().mean(),
            })
            if any(not np.isfinite(value) for name, value in logged.items()
                   if name != "losses/explained_variance"):
                raise FloatingPointError("nonfinite PPO learner metrics")
            with torch.no_grad():
                diagnostics = dct_diagnostics(agent, b_obs[diagnostic_indices])
            logged.update(gather_metrics(diagnostics))
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            if pre_update is not None:
                torch.save({
                    "model": agent.state_dict(), "optimizer": optimizer.state_dict(),
                    "pre_update": pre_update, "global_step": global_step, "target_step": capture_target,
                    "iteration": iteration, "optimizer_updates": updates,
                    "batch": {"obs": b_obs, "native": b_native, "logprob": b_logprobs,
                              "advantages": b_advantages, "returns": b_returns, "values": b_values},
                    "obs_norm": {name: getattr(obs_norm, name).copy() for name in ("means", "variances", "counts")},
                    "args": vars(args), "source": source,
                }, f"runs/{run_name}/diagnostic_update_{global_step}.pt")
                captured_targets.add(capture_target)
            now = time.perf_counter()
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("charts/actor_learning_rate", optimizer.param_groups[1]["lr"], global_step)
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
