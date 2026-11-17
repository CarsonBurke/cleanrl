# Energy mirror v6: v5 with cross-fit, reliability-shrunk mirror steps.
# v5 (2512 @2M vs the control's 4626): the advantage critic's fit is mostly
# noise (in-sample R2 0.02-0.08, out-of-sample 0.005-0.05), yet every step spent
# the full KL budget, and a random exponential tilt lowers entropy (v5 fell to
# -7.9 against the control's -4.1). v6 fits two advantage heads on disjoint env
# halves (warm across iterations, so each accumulates signal), builds each
# sample's target from the head that never saw it, and shrinks the step by the
# heads' q_old-weighted field correlation rho, an estimate of the field's
# reliability: target logits = log q_old + clip(rho, 0, 1) * field / eta.
# Pure noise gives rho ~ 0, so no step.
#
# v5 header:
# Energy mirror v5: CRAM's pairwise energy fit by pseudolikelihood to exact
# soft targets (Hoover, Blayney, Whittington 2026, arXiv 2611.17309).
# v4 fit PL to advantage-reweighted single samples: one action per state makes
# that target almost pure self-fit noise (v4: entropy stuck near -1, ~1/3 of the
# control's return at 2M). Here the target is a whole distribution:
#   A_phi(s,c) = sum_i a_i(s).phi_i(c_i) + sum_{a<b} psi_a^T W_ab(s) psi_b
# is an advantage critic in the energy's own sufficient statistics (phi = base
# [log u, log 1-u] and shape psi, centered under the base; the compatible
# features of the energy), regressed on GAE. The improved policy is the mirror
# step p* ~ pi_old exp(A_phi / eta), which is again a pairwise energy, so every
# per-cell conditional of p* is an exact softmax. The actor distils it by
# per-cell KL(p*_i || q_i) at the executed contexts (PL with soft targets):
# exact targets mean the fixed point does not depend on the context
# distribution, so unmixed Gibbs chains no longer bias the fit. eta is solved
# per batch by bisection so sum_i KL(p*_i || q_old_i) = kl_target (annealed
# with the learning rate); no ratio, no clip, no dual.
# Hypothesis: noise-free, natural-gradient-like targets in the energy's own
# coordinates make CRAM's PL training a strong policy improvement operator.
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
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.energy_gibbs import EnergyGibbs, EnergyGibbsSampler
from cleanrl.shared.energy_sweep import head_size
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache, device_minibatches, explained_variance,
    gather_metrics, get_gae_fn,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets, episode_horizon, run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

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
    """save final weights"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 0.0024
    """critic learning rate and base rate for the actor multiplier"""
    actor_lr_scale: float = 1.0
    """actor Adam learning rate as a fraction of the critic learning rate"""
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
    clip_coef: float = 0.2
    """value clipping radius (with clip_vloss)"""
    clip_vloss: bool = False
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""

    # Energy policy
    bins: int = 64
    """candidate values per action dimension on the native [0, 1] grid"""
    energy_unary: bool = True
    """per-joint shape field s_i on the bounded features"""
    energy_coupling: bool = True
    """symmetric pair cost tables T_ab between every two joints"""
    gibbs_sweeps: int = 2
    """systematic Gibbs scans after the independent unary start"""
    jitter: bool = True
    """uniform in-bin offset of the executed action; false acts at bin centres"""

    # Mirror step
    kl_target: float = 0.02
    """batch-mean sum over cells of KL(p*_i || q_old_i) of the mirror target"""
    anneal_kl: bool = True
    """scale kl_target with the learning-rate schedule, like the control's shrinking steps"""
    advantage_epochs: int = 10
    """full-batch regression steps of the advantage critic per iteration"""
    shrink: bool = True
    """scale each step by the cross-fit reliability clip(rho, 0, 1) of the advantage field"""
    bisection_steps: int = 32
    """bisection steps on log(1/eta)"""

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
    """The control's spherical residual SiTU-GLU stream."""

    def __init__(self, observation_dim, output_dim, output_std):
        super().__init__()

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def forward(self, x):
        h = nn.functional.normalize(self.first(x), p=2, dim=-1)
        branch = nn.functional.normalize(self.second(8.0 * h), p=2, dim=-1)
        return self.readout_gain * self.head(8.0 * nn.functional.normalize(h + branch, p=2, dim=-1))


class ResidualHostMirror:
    """FP32 host mirror of ``ResidualMLP``; the output is a permanent buffer."""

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
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("the energy sweep policy requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("the energy sweep policy requires finite, strictly ordered action bounds")
        self.action_shape = tuple(space.shape)
        self.action_dim = d = int(np.prod(space.shape))
        observation_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.log_action_scale_sum = float(np.log(high - low).astype(np.float32).sum())
        # Control draw order: critic, then actor with its 2d Beta rows.
        self.critic = ResidualMLP(observation_dim, 1, output_std=1.0)
        self.actor = ResidualMLP(observation_dim, 2 * d, output_std=0.01)
        # Energy rows follow the control's rows; zero gain makes the initial
        # policy exactly the discretized control Beta.
        control = self.actor.head[0]
        extra = layer_init(nn.Linear(64, head_size(d) - 2 * d), std=0.01)
        head = nn.Linear(64, head_size(d))
        with torch.no_grad():
            head.weight.copy_(torch.cat((control.weight, extra.weight)))
            head.bias.copy_(torch.cat((control.bias, extra.bias)))
        self.actor.head[0] = head
        self.actor.readout_gain = nn.Parameter(torch.cat((torch.ones(2 * d), torch.zeros(head_size(d) - 2 * d))))
        self.energy = EnergyGibbs(d, args.bins, unary=args.energy_unary, coupling=args.energy_coupling)
        # Two cross-fit advantage heads in the energy's head layout, read linearly.
        # Zero gain: A = 0 at init (head rows are renormalized, so the gain sets the scale).
        self.advantage = ResidualMLP(observation_dim, 2 * head_size(d), output_std=0.01)
        nn.init.zeros_(self.advantage.readout_gain)

    @torch.no_grad()
    def normalize_matrices(self):
        """Control's input rows, down columns and head rows; biases stay free."""
        for trunk in (self.actor, self.critic, self.advantage):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                    weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
            weight = trunk.head[0].weight
            weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_value(self, x):
        return self.critic(x)

def advantage_terms(energy, old_head, advantage_head, cells):
    """The advantage critic's per-cell field (B,d,C) given the other cells, and A at the draw (B,).

    Features come from the behaviour energy (``old_head``): phi = [log u, log 1-u]
    and the shape features psi, all centered under each cell's base Beta, so
    E_base[A] = 0 and constants per state never enter a conditional.
    """
    batch, d = cells.shape
    base, psi = energy.features(old_head)
    prob = base.softmax(-1).unsqueeze(2)
    _, log_u, log_1mu = energy.grid
    natural = torch.stack((log_u, log_1mu)).expand(batch, d, 2, -1)
    natural = natural - (prob * natural).sum(-1, keepdim=True)
    weights = advantage_head[:, :2 * d].view(batch, 2, d).transpose(1, 2)
    unary, pairwise = energy.fields(advantage_head, psi, cells)
    field = (weights.unsqueeze(-1) * natural).sum(2) + ((unary + pairwise).unsqueeze(-1) * psi).sum(2)
    index = cells.view(batch, d, 1, 1).expand(batch, d, 2, 1)
    at_natural = natural.gather(-1, index).squeeze(-1)
    at_psi = psi.gather(-1, index).squeeze(-1)
    value = ((weights * at_natural).sum(-1) + (unary * at_psi).sum(-1) + 0.5 * (pairwise * at_psi).sum(-1)).sum(-1)
    return field, value


def crossfit_terms(agent, observations, cells, old_head):
    """Both advantage heads' fields (2, B, d, C) and values (2, B)."""
    heads = agent.advantage(observations).view(observations.shape[0], 2, -1)
    terms = [advantage_terms(agent.energy, old_head, heads[:, k], cells) for k in range(2)]
    return torch.stack([field for field, _ in terms]), torch.stack([value for _, value in terms])


def advantage_loss(agent, observations, cells, old_head, advantages, fold):
    """Head k regresses only on fold k."""
    _, values = crossfit_terms(agent, observations, cells, old_head)
    value = torch.where(fold, values[1], values[0])
    loss = 0.5 * (value - advantages).square().mean()
    return loss, loss.detach()


@torch.no_grad()
def reliability(old_log_q, fields):
    """q_old-weighted correlation of the two heads' per-cell fields (constants per cell removed)."""
    prob = old_log_q.exp()
    centered = fields - (prob * fields).sum(-1, keepdim=True)
    cov = (prob * centered[0] * centered[1]).sum((-1, -2)).mean()
    var = (prob * centered.square()).sum((-1, -2)).mean(-1)
    return cov / (var[0] * var[1]).sqrt().clamp_min(1e-30)


@torch.no_grad()
def mirror_targets(old_log_q, field, kl_target, steps, shrink=1.0):
    """log p*_i = log_softmax(log q_old_i + shrink * field_i / eta), eta solving mean KL = kl_target unshrunk."""
    low = torch.full((), -16.0, device=field.device)
    high = torch.full((), 16.0, device=field.device)

    def kl_at(log_inverse):
        target = (old_log_q + log_inverse.exp() * field).log_softmax(-1)
        return target, (target.exp() * (target - old_log_q)).sum((-1, -2)).mean()

    for _ in range(steps):
        middle = 0.5 * (low + high)
        over = kl_at(middle)[1] > kl_target
        high = torch.where(over, middle, high)
        low = torch.where(over, low, middle)
    target, kl = kl_at(low + torch.as_tensor(shrink, device=field.device).clamp_min(1e-30).log())
    return target, low.exp(), kl


def distill_loss(agent, observations, cells, target_log_q, returns, old_values, args):
    """Per-cell KL(p*_i || q_i) at the executed contexts, plus the value regression."""
    log_q = agent.energy.conditional_logits(agent.actor(observations), cells).log_softmax(-1)
    distill = (target_log_q.exp() * (target_log_q - log_q)).sum((-1, -2)).mean()
    newvalue = agent.critic(observations).view(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()
    with torch.no_grad():
        entropy = -(log_q.exp() * log_q).sum((-1, -2)).mean() - agent.action_dim * agent.energy.log_bins \
            + agent.log_action_scale_sum
    loss = distill + v_loss * args.vf_coef
    return loss, torch.stack((distill.detach(), v_loss.detach(), entropy))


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
    if args.num_minibatches != 1:
        raise ValueError("eta is solved over the whole batch: use one minibatch")
    if not args.cuda:
        raise ValueError("the shared PPO trainer requires CUDA")
    if args.num_envs < 2:
        raise ValueError("cross-fitting splits the envs into two folds: need num_envs >= 2")
    if args.kl_target <= 0 or args.advantage_epochs <= 0 or args.bisection_steps <= 0:
        raise ValueError("kl_target, advantage_epochs and bisection_steps must be positive")
    if args.energy_coupling and args.gibbs_sweeps == 0:
        raise ValueError("coupling needs at least one sweep: the unary start ignores the pair field")
    return args


def make_optimizer(agent, args):
    """Disjoint groups preserve parameter order; the critic keeps its base LR."""
    return optim.Adam([
        {"params": tuple(agent.critic.parameters()), "lr": args.learning_rate},
        {"params": tuple(agent.actor.parameters()), "lr": args.learning_rate * args.actor_lr_scale},
        {"params": tuple(agent.advantage.parameters()), "lr": args.learning_rate},
    ], lr=args.learning_rate, eps=1e-5, fused=True)


def set_learning_rates(optimizer, args, fraction):
    optimizer.param_groups[0]["lr"] = args.learning_rate * fraction
    optimizer.param_groups[1]["lr"] = args.learning_rate * fraction * args.actor_lr_scale
    optimizer.param_groups[2]["lr"] = args.learning_rate * fraction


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
        writer.add_text("policy", f"Energy mirror: {args.bins}-bin grid, Beta base energy, unary={args.energy_unary}, "
                        f"coupling={args.energy_coupling}, sweeps={args.gibbs_sweeps}, kl_target={args.kl_target}, "
                        f"shrink={args.shrink}, jitter={args.jitter}")
        writer.add_text("reference", "Hoover, Blayney, Whittington (2026) arXiv:2611.17309, CRAM pairwise energies")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        source = Path(__file__).read_text()
        writer.add_text("source", source)
        writer.add_scalar("architecture/actor_parameters", sum(p.numel() for p in agent.actor.parameters()), 0)
        writer.add_scalar("architecture/critic_parameters", sum(p.numel() for p in agent.critic.parameters()), 0)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        optimizer = make_optimizer(agent, args)
        actor_parameters, critic_parameters = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())
        advantage_parameters = tuple(agent.advantage.parameters())
        value_model = agent.get_value
        d = agent.action_dim
        gain_slices = {"beta": slice(0, 2 * d), "unary": slice(2 * d, 4 * d), "pair": slice(4 * d, None)}

        def rollout_statistics(observations, cells):
            """Behaviour head, its conditionals and values for a whole uploaded rollout in one forward."""
            old_head = agent.actor(observations)
            old_log_q = agent.energy.conditional_logits(old_head, cells).log_softmax(-1)
            return agent.critic(observations).flatten(), old_head, old_log_q

        def advantage_field(observations, cells, old_head):
            return crossfit_terms(agent, observations, cells, old_head)

        def advantage_model(observations, cells, old_head, advantages, fold):
            return advantage_loss(agent, observations, cells, old_head, advantages, fold)

        def loss_model(observations, cells, target_log_q, returns, old_values):
            return distill_loss(agent, observations, cells, target_log_q, returns, old_values, args)

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            advantage_field = graph_compile(advantage_field)
            advantage_model = torch.compile(advantage_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
            # Batched final-observation counts vary; avoid fixed-shape graph recaptures.
            value_model = torch.compile(value_model, fullgraph=True, dynamic=True,
                                        options={"triton.cudagraphs": False})
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        obs_shape = envs.single_observation_space.shape
        # The rollout never touches the GPU: act from an FP32 host mirror of the
        # actor, draw the sweep in C, stage in pinned memory, upload once per rollout.
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = EnergyGibbsSampler(args.num_envs, d, action_low, action_high, args.bins,
                                            args.gibbs_sweeps, unary=args.energy_unary,
                                            coupling=args.energy_coupling, jitter=args.jitter)

        def act(observations):
            """Only the chain's final state is the action, and only it enters the fit."""
            trajectory, action = sample_actions(host_actor(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return trajectory[:, -1], action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(args.num_steps, args.num_envs, obs_shape, device,
                                   non_blocking=args.non_blocking_transfers,
                                   fields={"observations": obs_shape, "cells": (d,)})
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        # Shuffling must not consume the policy sampler's random stream.
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 3), device=device)
        grad_norms = torch.empty((max_updates, 2), device=device)
        advantage_metrics = torch.empty((args.advantage_epochs, 2), device=device)
        # Folds by env: whole trajectories, so GAE correlations never cross folds.
        b_fold = torch.arange(args.batch_size, device=device) % args.num_envs >= args.num_envs // 2
        sample_count = min(1024, args.batch_size)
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
        sample_actions.changed[0] = 0.0  # count rollout draws only, not phase warmup
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                set_learning_rates(optimizer, args, 1.0 - (iteration - 1.0) / args.num_iterations)
            bootstraps.reset()
            host_actor.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    cells, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    transfer.push(step, reward, terms, truncs, observations=obs_step, cells=cells)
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
                b_bins = batch.fields["cells"].flatten(0, 1).long()
                b_values, b_old_head, b_old_log_q = rollout_statistics(b_obs, b_bins)
                b_old_head, b_old_log_q = b_old_head.clone(), b_old_log_q.clone()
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
            with timer.span("update"):
                for step in range(args.advantage_epochs):
                    if args.compile:
                        torch.compiler.cudagraph_mark_step_begin()
                    loss, advantage_metrics[step, 0] = advantage_model(b_obs, b_bins, b_old_head, b_advantages, b_fold)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    advantage_metrics[step, 1] = nn.utils.clip_grad_norm_(advantage_parameters, args.max_grad_norm, foreach=True)
                    optimizer.step()
                    normalize_matrices()
            with timer.span("update"), torch.no_grad():
                fields, fold_values = advantage_field(b_obs, b_bins, b_old_head)
                # Each sample's target comes from the head that never saw its fold.
                field = torch.where(b_fold.view(-1, 1, 1), fields[0], fields[1])
                crossfit_value = torch.where(b_fold, fold_values[0], fold_values[1])
                insample_value = torch.where(b_fold, fold_values[1], fold_values[0])
                rho = reliability(b_old_log_q, fields)
                kl_target = args.kl_target * (1.0 - (iteration - 1.0) / args.num_iterations if args.anneal_kl else 1.0)
                b_target_log_q, inverse_temperature, target_kl = mirror_targets(
                    b_old_log_q, field, kl_target, args.bisection_steps, rho.clamp(0, 1) if args.shrink else 1.0)
                advantage_variance = b_advantages.var()
                crossfit_r2 = 1 - (b_advantages - crossfit_value).square().mean() / advantage_variance
                insample_r2 = 1 - (b_advantages - insample_value).square().mean() / advantage_variance
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            b_obs[indices], b_bins[indices], b_target_log_q[indices],
                            b_returns[indices], b_values[indices],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(critic_parameters, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1

            last = update_metrics[updates - 1]
            with torch.no_grad():
                sample_obs = b_obs[diagnostic_indices]
                sample_bins = b_bins[diagnostic_indices]
                new_log_q = agent.energy.conditional_logits(agent.actor(sample_obs), sample_bins).log_softmax(-1)
                old_sample = b_old_log_q[diagnostic_indices]
                diagnostics = agent.energy.diagnostics(agent.actor(sample_obs), sample_bins)
                diagnostics["mirror/realized_kl_old_new"] = (old_sample.exp() * (old_sample - new_log_q)).sum((-1, -2)).mean()
                diagnostics["mirror/reliability"] = rho
                diagnostics["mirror/inverse_temperature"] = inverse_temperature
                diagnostics["mirror/target_kl"] = target_kl
                diagnostics["mirror/advantage_r2_crossfit"] = crossfit_r2
                diagnostics["mirror/advantage_r2_insample"] = insample_r2
                diagnostics["mirror/advantage_loss"] = advantage_metrics[-1, 0]
                diagnostics["grad/advantage_preclip_norm"] = advantage_metrics[:, 1].mean()
                diagnostics["gibbs/final_sweep_changed"] = torch.tensor(
                    float(sample_actions.changed[0]) / (args.num_steps * args.num_envs * d), device=device)
                sample_actions.changed[0] = 0.0
                gain = agent.actor.readout_gain.abs()
                for name, part in gain_slices.items():
                    diagnostics[f"energy/{name}_gain_mean"] = gain[part].mean()
            logged = gather_metrics({
                "mirror/distill_kl": last[0], "losses/value_loss": last[1],
                "losses/conditional_entropy": last[2],
                "losses/explained_variance": explained_variance(b_values, b_returns),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                "grad/actor_clip_fraction": (grad_norms[:updates, 0] > args.max_grad_norm).float().mean(),
                "grad/critic_clip_fraction": (grad_norms[:updates, 1] > args.max_grad_norm).float().mean(),
                **diagnostics,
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
