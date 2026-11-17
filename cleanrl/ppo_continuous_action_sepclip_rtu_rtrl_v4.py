# Sepclip RTU-RTRL v4: v2's recurrent branch under smaller and fresher updates, with mechanism telemetry.
# v2 consumed traces in rollout order, forcing 10 full-batch Adam steps per 16384 transitions. Stored
# (z_t, S_t) are per-transition, so shuffled minibatches are valid without resequencing; this file
# indexes them, with shuffled or contiguous-in-time minibatches and z optionally rescanned at every
# optimizer step. Hypothesis under test: RTU's deficit is an update-noise or staleness effect that
# smaller or fresher updates remove relative to a matched control. `--diag-interval-steps` measures
# gradient SNR, Adam geometry, per-group KL, z staleness and branch structure; the end-of-run
# ablation eval replaces the actor's recurrent direction to measure what the policy gets from it.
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
from torch.distributions import Beta, kl_divergence
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache, device_minibatches, explained_variance,
    gather_metrics, get_gae_fn,
)
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import _kernel_library, make_host_mirror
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
POSITION_DIMS = {"HalfCheetah-v4": 8, "Hopper-v4": 5, "Walker2d-v4": 8}
HEADS = {"both": ("critic", "actor"), "critic": ("critic",), "actor": ("actor",)}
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

    # Recurrent credit. `off` is the control, bit for bit.
    history: str = "rtrl"
    """rtrl: exact influence traces; onestep: TBPTT(1) credit; off: no recurrent branch"""
    epoch_state: str = "linearized"
    """linearized: z + S*(psi-psi_rollout); refreshed: re-scan z under current parameters each optimizer step"""
    minibatch_order: str = "shuffled"
    """shuffled: uniform permutation; contiguous: equal blocks in time over all envs, visited in random order"""
    topology: str = "residual"
    """residual: zero-gated third branch; insert: the paper's encoder->RTU->head with no skip"""
    rtu_units: int = 32
    """complex recurrent units; the real state has twice this width"""
    rtu_input_dim: int = 16
    """width of the projection fed to the recurrence; trace memory scales with it"""
    mask_velocities: bool = False
    """diagnostic POMDP: zero the velocity observations, as in the paper's masked MuJoCo P regime"""
    position_differences: bool = False
    """with masking, feed each position's normalized one-step change: a memoryless reference, not a ceiling"""
    memory: bool = True
    """False cuts every recurrent link: the same branch and budgets as a feedforward function of x_t"""
    recurrent_heads: str = "both"
    """which networks get a recurrent branch: both, critic or actor"""
    probe_interval: int = 16
    """iterations between held-out linear probes of masked velocity; 0 disables them"""
    diag_interval_steps: int = 262144
    """environment steps between mechanism diagnostics, which never touch training state; 0 disables them"""
    ablation_eval: bool = True
    """after training, score the frozen policy with the actor's recurrent direction replaced"""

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


def polar(nu_log, omega_log):
    """Eigenvalue lambda = a + ib, input scale gamma = sqrt(1 - r^2), and their ingredients."""
    nu, omega = nu_log.exp(), omega_log.exp()
    r = (-nu).exp()
    return r * omega.cos(), r * omega.sin(), torch.sqrt(-torch.expm1(-2.0 * nu)), nu, omega, r


def link_flags(previous_ended, ended, memory):
    """(T, N) flags for link t-1 -> t, cut when the environment ended at t-1 or memory is disabled."""
    live = 1.0 - torch.cat((previous_ended[None], ended[:-1]))
    return live if memory else torch.zeros_like(live)


def link_masks(live):
    """Doubling products of (T, N) link flags: entry k at t covers the links t-2^k+1..t."""
    masks = [live]
    while (shift := 1 << (len(masks) - 1)) * 2 < live.shape[0]:
        last = masks[-1]
        masks.append(torch.cat((last[:shift], last[shift:] * last[:-shift])))
    return torch.stack(masks)


def causal_scan(re, im, a, b, links):
    """Solve y_t = live_t * lambda * y_{t-1} + injection_t over time with no Python time loop.

    After pass k, y holds the 2^(k+1) most recent injections, so log2(T) passes over whole
    tensors replace T dispatches. Extra trailing dimensions broadcast against lambda.
    """
    extra = re.dim() - 3
    a, b = a.view(-1, *(1,) * extra), b.view(-1, *(1,) * extra)
    for k, link in enumerate(links):
        shift = 1 << k
        link = link[shift:].view(*link[shift:].shape, 1, *(1,) * extra)
        moved_re = link * (a * re[:-shift] - b * im[:-shift])
        moved_im = link * (a * im[:-shift] + b * re[:-shift])
        re = torch.cat((re[:shift], re[shift:] + moved_re))
        im = torch.cat((im[:shift], im[shift:] + moved_im))
        a, b = a * a - b * b, 2.0 * a * b
    return re, im


class RecurrentTraceUnit(nn.Module):
    """z_t = lambda z_{t-1} + gamma W x_t with forward-mode credit stored per transition.

    With Q_t = dz_t/dRe(W), dz_t/dIm(W) = i Q_t for every t, so W needs one complex n*d
    trace rather than four real ones. Parameters pick up history credit through a zero-valued
    phantom S*(psi - anchor); the encoder projection gets the paper's one-step credit.
    """

    def __init__(self, observation_width, units, input_dim, num_steps, num_envs, *, history, epoch_state,
                 observation_dim=0):
        super().__init__()
        self.units, self.input_dim, self.history, self.epoch_state = units, input_dim, history, epoch_state
        self.project = nn.Sequential(nn.Linear(observation_width, input_dim, bias=False))
        self.inject = nn.Sequential(nn.Linear(input_dim, 2 * units, bias=False))
        self.readout = nn.Sequential(init_situglu_branch(SiTUGLUBranch(2 * units, observation_width)))
        torch.nn.init.orthogonal_(self.project[0].weight)
        torch.nn.init.normal_(self.inject[0].weight)
        # LRU/Memorax initialization: r^2 uniform in (0, 1) and phase uniform in (0, 2*pi).
        self.nu_log = nn.Parameter(torch.log(-0.5 * torch.empty(units).uniform_(1e-4, 0.998).log()))
        self.omega_log = nn.Parameter(torch.log(2.0 * np.pi * torch.empty(units).uniform_(1e-4, 1.0)))
        self.gate = nn.Parameter(torch.zeros(()))

        # Non-trainable Parameters are static CUDA-graph inputs: traces are not re-copied per step.
        def store(*shape):
            return nn.Parameter(torch.zeros(shape), requires_grad=False)

        T, N, n, d = num_steps, num_envs, units, input_dim
        self.anchor_nu, self.anchor_omega, self.anchor_inject = store(n), store(n), store(2 * n, d)
        self.x, self.z_re, self.z_im = store(T, N, d), store(T, N, n), store(T, N, n)
        self.q_re, self.q_im = store(T, N, n, d), store(T, N, n, d)
        self.nu_re, self.nu_im = store(T, N, n), store(T, N, n)
        self.omega_re, self.omega_im = store(T, N, n), store(T, N, n)
        self.start_re, self.start_im = store(N, n), store(N, n)
        self.start_live = store(N, 1)
        steps = 0
        while (1 << steps) < T:
            steps += 1
        self.links = store(steps, T, N)
        # Influence carried across rollout boundaries; resets clear it.
        self.carry_q_re, self.carry_q_im = store(N, n, d), store(N, n, d)
        self.carry_nu_re, self.carry_nu_im = store(N, n), store(N, n)
        self.carry_omega_re, self.carry_omega_im = store(N, n), store(N, n)
        # Only a minibatched re-scan needs the whole rollout's observations back.
        self.rollout_observations = store(T * N if epoch_state == "refreshed" else 0, observation_dim)
        self.reset_state()

    @torch.no_grad()
    def reset_state(self):
        for name in ("start_re", "start_im", "carry_q_re", "carry_q_im", "carry_nu_re",
                     "carry_nu_im", "carry_omega_re", "carry_omega_im"):
            getattr(self, name).zero_()
        self.start_live.fill_(1.0)

    def encode(self, hidden):
        return np.sqrt(self.input_dim) * F.normalize(self.project(hidden), p=2, dim=-1)

    def split(self, joined):
        return joined[..., :self.units], joined[..., self.units:]

    def read(self, re, im):
        state = F.normalize(torch.cat((re, im), dim=-1), p=2, dim=-1)
        return F.normalize(self.readout(np.sqrt(2 * self.units) * state), p=2, dim=-1)

    def advance(self, hidden, previous_re, previous_im, live):
        """One recurrence step from a behavior state; used for bootstrap values."""
        a, b, gamma, *_ = polar(self.nu_log, self.omega_log)
        input_re, input_im = self.split(self.inject(self.encode(hidden)))
        previous_re, previous_im = live * previous_re, live * previous_im
        return (a * previous_re - b * previous_im + gamma * input_re,
                a * previous_im + b * previous_re + gamma * input_im)

    def scan_state(self, x):
        """z over the rollout under the current parameters, from the stored start state."""
        a, b, gamma, *_ = polar(self.nu_log, self.omega_log)
        input_re, input_im = self.split(self.inject(x))
        live = self.start_live
        first_re = gamma * input_re[0] + live * (a * self.start_re - b * self.start_im)
        first_im = gamma * input_im[0] + live * (a * self.start_im + b * self.start_re)
        return causal_scan(torch.cat((first_re[None], gamma * input_re[1:])),
                           torch.cat((first_im[None], gamma * input_im[1:])), a, b, self.links)

    @torch.no_grad()
    def track(self, hidden, live, start_re, start_im):
        """Build z and its influence traces for a (T, N, width) rollout under frozen parameters."""
        self.anchor_nu.copy_(self.nu_log)
        self.anchor_omega.copy_(self.omega_log)
        self.anchor_inject.copy_(self.inject[0].weight)
        self.links.copy_(link_masks(live))
        self.start_re.copy_(start_re)
        self.start_im.copy_(start_im)
        self.start_live.copy_(live[0, :, None])
        a, b, gamma, nu, omega, r = polar(self.nu_log, self.omega_log)
        x = self.encode(hidden)
        self.x.copy_(x)
        z_re, z_im = self.scan_state(x)
        self.z_re.copy_(z_re)
        self.z_im.copy_(z_im)
        input_re, input_im = self.split(self.inject(x))
        step_live = live[..., None]
        previous_re = step_live * torch.cat((start_re[None], z_re[:-1]))
        previous_im = step_live * torch.cat((start_im[None], z_im[:-1]))
        d_gamma = nu * r.square() / gamma
        q_re = gamma[:, None] * x[..., None, :]
        q_im = torch.zeros_like(q_re)
        nu_re = -nu * (a * previous_re - b * previous_im) + d_gamma * input_re
        nu_im = -nu * (a * previous_im + b * previous_re) + d_gamma * input_im
        omega_re = -omega * (b * previous_re + a * previous_im)
        omega_im = omega * (a * previous_re - b * previous_im)
        if self.history == "rtrl":
            q_re[0] += step_live[0, :, :, None] * (a[:, None] * self.carry_q_re - b[:, None] * self.carry_q_im)
            q_im[0] += step_live[0, :, :, None] * (a[:, None] * self.carry_q_im + b[:, None] * self.carry_q_re)
            nu_re[0] += step_live[0] * (a * self.carry_nu_re - b * self.carry_nu_im)
            nu_im[0] += step_live[0] * (a * self.carry_nu_im + b * self.carry_nu_re)
            omega_re[0] += step_live[0] * (a * self.carry_omega_re - b * self.carry_omega_im)
            omega_im[0] += step_live[0] * (a * self.carry_omega_im + b * self.carry_omega_re)
            q_re, q_im = causal_scan(q_re, q_im, a, b, self.links)
            nu_re, nu_im = causal_scan(nu_re, nu_im, a, b, self.links)
            omega_re, omega_im = causal_scan(omega_re, omega_im, a, b, self.links)
        for name, value in (("q_re", q_re), ("q_im", q_im), ("nu_re", nu_re), ("nu_im", nu_im),
                            ("omega_re", omega_re), ("omega_im", omega_im)):
            getattr(self, name).copy_(value)
            getattr(self, f"carry_{name}").copy_(value[-1])
        return z_re[-1], z_im[-1]

    def phantom(self, x, x_anchor, nu_anchor, omega_anchor, inject_anchor, indices=None):
        """First-order change of z_t in psi and the one-step encoder path; zero at the anchor."""
        d_nu, d_omega = self.nu_log - nu_anchor, self.omega_log - omega_anchor
        d_re, d_im = self.split((self.inject[0].weight - inject_anchor).T)
        d_re, d_im = d_re.T, d_im.T
        def take(stored):
            flat = stored.flatten(0, 1)
            return flat if indices is None else flat[indices]

        q_re, q_im = take(self.q_re), take(self.q_im)
        gamma = polar(nu_anchor, omega_anchor)[2]
        encoder_re, encoder_im = self.split(F.linear(x - x_anchor, inject_anchor))
        return ((q_re * d_re - q_im * d_im).sum(-1) + take(self.nu_re) * d_nu
                + take(self.omega_re) * d_omega + gamma * encoder_re,
                (q_re * d_im + q_im * d_re).sum(-1) + take(self.nu_im) * d_nu
                + take(self.omega_im) * d_omega + gamma * encoder_im)

    def rollout_state(self, hidden, indices=None, rollout_hidden=None):
        """z for the stored transitions at flat `indices` (all if None), with forward credit by autograd.

        `exact` differentiates a scan under the current parameters, which is BPTT through the whole
        rollout; only the diagnostics use it, as the reference for trace and encoder credit.
        """
        x = self.encode(hidden)
        if self.epoch_state == "exact":
            re, im = self.scan_state(x.unflatten(0, self.x.shape[:2]))
            return re.flatten(0, 1), im.flatten(0, 1)
        if self.epoch_state == "refreshed":
            frozen = x.detach()
            with torch.no_grad():
                encoded = frozen if rollout_hidden is None else self.encode(rollout_hidden)
                base_re, base_im = self.scan_state(encoded.unflatten(0, self.x.shape[:2]))
                base_re, base_im = base_re.flatten(0, 1), base_im.flatten(0, 1)
                if indices is not None:
                    base_re, base_im = base_re[indices], base_im[indices]
            # The traces stay anchored at rollout start: the state is fresh, its credit is not.
            delta_re, delta_im = self.phantom(x, frozen, self.nu_log.detach(), self.omega_log.detach(),
                                              self.inject[0].weight.detach(), indices)
            return base_re + delta_re, base_im + delta_im
        base_re, base_im, x_anchor = self.z_re.flatten(0, 1), self.z_im.flatten(0, 1), self.x.flatten(0, 1)
        if indices is not None:
            base_re, base_im, x_anchor = base_re[indices], base_im[indices], x_anchor[indices]
        delta_re, delta_im = self.phantom(x, x_anchor, self.anchor_nu, self.anchor_omega, self.anchor_inject, indices)
        return base_re + delta_re, base_im + delta_im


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
        self.rtu = None
        self.topology = "residual"
        self.detach_recurrent_input = False  # Diagnostic only: splits the first stage's credit by path.

    def _output(self, h, recurrent=None):
        if self.topology == "insert":
            return self.readout_gain * self.head(8.0 * recurrent)
        branch = F.normalize(self.second(8.0 * h), p=2, dim=-1)
        direction = h + branch if recurrent is None else h + branch + self.rtu.gate * recurrent
        return self.readout_gain * self.head(8.0 * F.normalize(direction, p=2, dim=-1))

    def forward(self, x, indices=None):
        h = F.normalize(self.first(x), p=2, dim=-1)
        if self.rtu is None:
            return self._output(h)
        source = h.detach() if self.detach_recurrent_input else h
        rollout_hidden = None
        if indices is not None and self.rtu.epoch_state == "refreshed":
            with torch.no_grad():
                rollout_hidden = self.hidden(self.rtu.rollout_observations)
        return self._output(h, self.rtu.read(*self.rtu.rollout_state(source, indices, rollout_hidden)))

    def forward_step(self, x, previous_re, previous_im, live):
        h = F.normalize(self.first(x), p=2, dim=-1)
        return self._output(h, self.rtu.read(*self.rtu.advance(h, previous_re, previous_im, live)))

    def hidden(self, x):
        return F.normalize(self.first(x), p=2, dim=-1)

    def trunk_parameters(self):
        return tuple(p for name, p in self.named_parameters() if p.requires_grad and not name.startswith("rtu."))

    def recurrent_parameters(self):
        return () if self.rtu is None else tuple(
            p for p in self.rtu.parameters() if p.requires_grad and p is not self.rtu.gate)


class VelocityMask:
    """Zero velocity observations in place, optionally writing normalized position changes there."""

    def __init__(self, position_dims, differences):
        self.position_dims, self.differences = position_dims, differences
        self.previous = None
        self.second_moment, self.count = None, 0

    def _delta(self, positions):
        if self.previous is None:
            self.previous = positions.copy()
            self.second_moment = np.zeros(positions.shape[1], dtype=np.float64)
            self.count = 0
        delta = positions - self.previous
        self.count += delta.shape[0]
        self.second_moment += ((delta * delta).sum(0) - delta.shape[0] * self.second_moment) / self.count
        return delta / np.sqrt(self.second_moment + 1e-8)

    def _write(self, observations, delta):
        p = self.position_dims
        observations[:, p:] = 0.0
        if delta is not None:
            observations[:, p:2 * p] = delta

    def __call__(self, observations):
        """Warmup and reset path, where episode boundaries are unknown; those actions never train."""
        p = self.position_dims
        self._write(observations, self._delta(observations[:, :p]) if self.differences else None)
        if self.differences:
            self.previous[:] = observations[:, :p]
        return observations

    def step(self, next_obs, transition_obs, done):
        """Both arrays are the same object when no environment finished."""
        p = self.position_dims
        delta = self._delta(transition_obs[:, :p]) if self.differences else None
        self._write(transition_obs, delta)
        if next_obs is not transition_obs:
            self._write(next_obs, delta)
            next_obs[done, p:] = 0.0
        if self.differences:
            self.previous[:] = next_obs[:, :p]


def heldout_r2(features, targets, ridge=1e-3):
    """Per-target R^2 of a ridge fit on the first 3/4 of a rollout, scored on the rest."""
    T = features.shape[0]
    split = 3 * T // 4
    features, targets = features.flatten(0, 1).double(), targets.flatten(0, 1).double()
    train = split * targets.shape[0] // T
    mean, std = features[:train].mean(0), features[:train].std(0).clamp_min(1e-8)
    features = torch.cat(((features - mean) / std, torch.ones_like(features[:, :1])), dim=-1)
    target_mean = targets[:train].mean(0)
    fit, score = features[:train], features[train:]
    gram = fit.T @ fit + ridge * train * torch.eye(fit.shape[1], device=fit.device, dtype=fit.dtype)
    weights = torch.linalg.solve(gram, fit.T @ (targets[:train] - target_mean))
    error = (score @ weights + target_mean - targets[train:]).square().sum(0)
    total = (targets[train:] - targets[train:].mean(0)).square().sum(0).clamp_min(1e-12)
    return 1.0 - error / total


class ResidualHostMirror:
    """Compose fused FP32 stage mirrors without changing shared implementations.

    Stage outputs are permanent buffers; copy the first before calling the
    second, and add into our own permanent buffer before evaluating the head.
    """

    def __init__(self, actor, num_envs):
        self.first = make_host_mirror(actor.first, num_envs)
        self.second = make_host_mirror(actor.second, num_envs)
        self.head = make_host_mirror(actor.head, num_envs)
        self.rtu = actor.rtu
        self.insert = actor.topology == "insert"
        if self.rtu is not None:
            n, d = self.rtu.units, self.rtu.input_dim
            self.project = make_host_mirror(self.rtu.project, num_envs)
            self.inject = make_host_mirror(self.rtu.inject, num_envs)
            self.readout = make_host_mirror(self.rtu.readout, num_envs)
            # The native step reads mirror outputs by address, so they must be permanent kernel buffers.
            for mirror in (self.project, self.inject, self.readout):
                if not mirror.fused:
                    raise RuntimeError(f"RTU host path requires fused mirrors: {mirror.fallback_reason}")
            self.units, self.rows = n, num_envs
            self.kernel = _kernel_library()
            self.input_scale, self.state_scale = float(np.sqrt(d)), float(np.sqrt(2 * n))
            self.z = np.zeros((num_envs, 2 * n), dtype=np.float32)
            self.state = np.empty_like(self.z)
            self.recurrent = np.empty((num_envs, 64), dtype=np.float32)
            self.encoded = np.empty((num_envs, d), dtype=np.float32)
            self.live = np.ones(num_envs, dtype=np.float32)
            self.a, self.b, self.gamma = (np.empty(n, dtype=np.float32) for _ in range(3))
            # Addresses are permanent; resolving them per call is the dispatch being avoided.
            self.z_address, self.state_address = self.z.ctypes.data, self.state.ctypes.data
            self.recurrent_address, self.encoded_address = self.recurrent.ctypes.data, self.encoded.ctypes.data
            self.live_address, self.a_address = self.live.ctypes.data, self.a.ctypes.data
            self.b_address, self.gamma_address = self.b.ctypes.data, self.gamma.ctypes.data
            self.gate = np.float32(0.0)
        self.hidden = np.empty((num_envs, 64), dtype=np.float32)
        self.branch = np.empty_like(self.hidden)
        self.squared = np.empty_like(self.hidden)
        self.norm = np.empty((num_envs, 1), dtype=np.float32)
        self.actor = actor
        self.ablation = None
        self.constant = None
        self.readout_gain = np.empty(actor.readout_gain.numel(), dtype=np.float32)
        self.refresh()

    def refresh(self):
        self.first.refresh()
        self.second.refresh()
        self.head.refresh()
        np.copyto(self.readout_gain, self.actor.readout_gain.detach().cpu().numpy())
        if self.rtu is not None:
            self.project.refresh()
            self.inject.refresh()
            self.readout.refresh()
            a, b, gamma, *_ = polar(self.rtu.nu_log.detach(), self.rtu.omega_log.detach())
            np.copyto(self.a, a.cpu().numpy())
            np.copyto(self.b, b.cpu().numpy())
            np.copyto(self.gamma, gamma.cpu().numpy())
            self.gate = np.float32(self.rtu.gate.item())

    def observe_done(self, done):
        """Environments that just ended start their next step from z = 0."""
        if self.rtu is not None:
            np.subtract(np.float32(1.0), done, out=self.live, casting="unsafe")

    def reset_state(self):
        if self.rtu is not None:
            self.z.fill(0.0)
            self.live.fill(1.0)

    def _recurrent(self, hidden):
        kernel, rows, n = self.kernel, self.rows, self.units
        kernel.cleanrl_unit_scale(self.encoded_address, self.project(hidden).ctypes.data, self.input_scale,
                                  rows, self.rtu.input_dim)
        kernel.cleanrl_rtu_advance(self.z_address, self.state_address, self.inject(self.encoded).ctypes.data,
                                   self.live_address, self.a_address, self.b_address, self.gamma_address,
                                   self.state_scale, rows, n)
        kernel.cleanrl_unit_scale(self.recurrent_address, self.readout(self.state).ctypes.data, 1.0, rows, 64)

    def _ablate(self):
        """Evaluation only: replace the recurrent direction, leaving every env's own z advancing."""
        if self.ablation == "zero":
            self.recurrent.fill(0.0)
        elif self.ablation == "other_env":
            np.copyto(self.recurrent, np.roll(self.recurrent, 1, axis=0))
        elif self.ablation == "constant":
            np.copyto(self.recurrent, self.constant)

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
        if self.rtu is not None:
            self._recurrent(self.hidden)
            if self.ablation is not None:
                self._ablate()
        if self.insert:
            np.copyto(self.hidden, self.recurrent)
        else:
            np.multiply(self.hidden, np.float32(8.0), out=self.branch)
            np.copyto(self.branch, self.second(self.branch))
            self._normalize(self.branch)
            np.add(self.hidden, self.branch, out=self.hidden)
            if self.rtu is not None:
                np.add(self.hidden, self.gate * self.recurrent, out=self.hidden)
            self._normalize(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.hidden)
        output = self.head(self.hidden)
        np.multiply(output, self.readout_gain, out=output)
        return output


class Agent(nn.Module):
    def __init__(self, envs, args=None):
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
        # Built after both trunks so that they initialize exactly as the control's do.
        if args is not None and args.history != "off":
            for label in HEADS[args.recurrent_heads]:
                trunk = getattr(self, label)
                trunk.rtu = RecurrentTraceUnit(64, args.rtu_units, args.rtu_input_dim, args.num_steps, args.num_envs,
                                               history=args.history, epoch_state=args.epoch_state,
                                               observation_dim=observation_dim)
                trunk.topology = args.topology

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
            if trunk.rtu is not None:
                rtu = trunk.rtu
                branch = rtu.readout[0]
                for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                    weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
                weight = rtu.project[0].weight
                weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))
                # One complex row per unit: both halves of W share a unit norm.
                weight = rtu.inject[0].weight
                re, im = weight[:rtu.units], weight[rtu.units:]
                row = (re.square().sum(1, keepdim=True) + im.square().sum(1, keepdim=True)).sqrt()
                re.div_(row)
                im.div_(row)

    def get_value(self, x):
        return self.critic(x)

    def get_policy_and_value(self, x, indices=None):
        alpha, beta = (F.softplus(self.actor(x, indices)) + 1.0).chunk(2, dim=-1)
        return alpha, beta, self.critic(x, indices)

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


def ppo_loss(agent, observations, native_actions, old_logprobs, advantages, returns, old_values, args, indices=None):
    """Pure clipped PPO loss on native Beta samples; `indices` address the stored recurrent transitions."""
    alpha, beta, newvalue = agent.get_policy_and_value(observations, indices)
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


@torch.no_grad()
def velocity_probe(agent, observations, velocities, position_dims, live):
    """How much of the masked velocity is linearly available to each recurrent readout."""
    named = {}
    positions = observations[..., :position_dims]
    # A cut link has no previous frame, matching what z sees at a reset.
    previous = live[..., None] * torch.cat((torch.zeros_like(positions[:1]), positions[:-1]))
    sources = {"position": positions, "two_frames": torch.cat((positions, previous), dim=-1)}
    for label, trunk in (("actor", agent.actor), ("critic", agent.critic)):
        if trunk.rtu is None:
            continue
        rtu = trunk.rtu
        z = F.normalize(torch.cat((rtu.z_re, rtu.z_im), dim=-1), p=2, dim=-1)
        hidden = trunk.hidden(observations)
        sources[f"{label}_z"] = z
        sources[f"{label}_hidden"] = hidden
        sources[f"{label}_hidden_z"] = torch.cat((hidden, z), dim=-1)
    # Slot 0 is forward velocity, the rewarded target; the median summarizes the joints without outliers.
    for name, features in sources.items():
        r2 = heldout_r2(features, velocities)
        named[f"probe/{name}_forward_r2"] = r2[0]
        named[f"probe/{name}_rest_median_r2"] = r2[1:].median()
    return named


@torch.no_grad()
def recurrent_metrics(agent, grad_norms, observations, rtu_slots):
    """Gate, memory, trace and staleness telemetry; gathered with the other learner metrics."""
    named = {f"grad/{label}_rtu_preclip_norm": grad_norms[:, slot].mean() for label, slot in rtu_slots.items()}
    for label in rtu_slots:
        trunk = getattr(agent, label)
        rtu = trunk.rtu
        if trunk.topology == "residual":
            # The share of the mixed direction the gated branch actually holds, which the gate alone hides.
            h = trunk.hidden(observations)
            base = h + F.normalize(trunk.second(8.0 * h), p=2, dim=-1)
            branch = rtu.gate * rtu.read(rtu.z_re.flatten(0, 1), rtu.z_im.flatten(0, 1))
            named[f"rtu/{label}_branch_share"] = (
                branch.norm(dim=-1) / (base + branch).norm(dim=-1).clamp_min(1e-12)).mean()
        *_, r = polar(rtu.nu_log, rtu.omega_log)
        memory = 1.0 / (1.0 - r).clamp_min(1e-6)
        x = rtu.encode(trunk.hidden(observations)).unflatten(0, rtu.x.shape[:2])
        exact_re, exact_im = rtu.scan_state(x)
        staleness = torch.sqrt(((rtu.z_re - exact_re).square() + (rtu.z_im - exact_im).square()).sum(-1).mean())
        scale = torch.sqrt((exact_re.square() + exact_im.square()).sum(-1).mean()).clamp_min(1e-12)
        named.update({
            f"rtu/{label}_gate": rtu.gate,
            f"rtu/{label}_memory_p50": memory.median(),
            f"rtu/{label}_memory_max": memory.max(),
            f"rtu/{label}_state_norm": scale,
            f"rtu/{label}_state_shift": staleness / scale,
            f"rtu/{label}_q_norm": torch.sqrt((rtu.q_re.square() + rtu.q_im.square()).sum((-2, -1)).mean()),
            f"rtu/{label}_omega_trace_norm": torch.sqrt((rtu.omega_re.square() + rtu.omega_im.square()).sum(-1).mean()),
        })
        if rtu.epoch_state == "linearized":
            delta_re, delta_im = rtu.phantom(rtu.encode(trunk.hidden(observations)), rtu.x.flatten(0, 1),
                                             rtu.anchor_nu, rtu.anchor_omega, rtu.anchor_inject)
            error_re = rtu.z_re.flatten(0, 1) + delta_re - exact_re.flatten(0, 1)
            error_im = rtu.z_im.flatten(0, 1) + delta_im - exact_im.flatten(0, 1)
            named[f"rtu/{label}_linearization_error"] = (
                torch.sqrt((error_re.square() + error_im.square()).sum(-1).mean()) / scale)
    return named


def parameter_groups(agent):
    """Named trunk and branch parameter tuples for per-group gradient and displacement telemetry."""
    groups = {}
    for label in ("actor", "critic"):
        trunk = getattr(agent, label)
        groups[f"{label}_first"] = tuple(trunk.first.parameters())
        groups[f"{label}_second"] = tuple(trunk.second.parameters())
        groups[f"{label}_head"] = (*trunk.head.parameters(), trunk.readout_gain)
        if trunk.rtu is not None:
            rtu = trunk.rtu
            groups[f"{label}_rtu_nu"] = (rtu.nu_log,)
            groups[f"{label}_rtu_omega"] = (rtu.omega_log,)
            groups[f"{label}_rtu_inject"] = (rtu.inject[0].weight,)
            groups[f"{label}_rtu_project"] = tuple(rtu.project.parameters())
            groups[f"{label}_rtu_readout"] = tuple(rtu.readout.parameters())
            groups[f"{label}_rtu_gate"] = (rtu.gate,)
    return groups


def group_cosines(left, right, sign=1.0):
    """Per-group cosine between dicts of flat vectors."""
    return {name: sign * F.cosine_similarity(left[name], right[name], dim=0, eps=1e-20) for name in left}


def beta_kl(left, right):
    """KL between per-dimension Beta policies given raw head outputs, summed over action dims."""
    p = Beta(*(F.softplus(left) + 1.0).chunk(2, dim=-1), validate_args=False)
    q = Beta(*(F.softplus(right) + 1.0).chunk(2, dim=-1), validate_args=False)
    return kl_divergence(p, q).sum(-1).mean()


def participation_ratio(features):
    """Effective dimension of a feature cloud: (sum eig)^2 / sum eig^2 of its covariance."""
    centered = features - features.mean(0, keepdim=True)
    eigenvalues = torch.linalg.eigvalsh(centered.T @ centered / features.shape[0]).clamp_min(0.0)
    return eigenvalues.sum().square() / eigenvalues.square().sum().clamp_min(1e-20)


class MechanismDiagnostics:
    """Measures one update without changing it: no optimizer, RNG or stored-state side effects.

    Uses eager forwards on the agent's own modules, leaves `.grad` untouched and restores any
    parameter it swaps, so a run's trajectory is independent of whether this ever fires.
    """

    def __init__(self, agent, optimizer, args, device):
        self.agent, self.optimizer, self.args = agent, optimizer, args
        self.groups = parameter_groups(agent)
        self.trainable = tuple(p for group in self.groups.values() for p in group)
        self.generator = torch.Generator(device=device).manual_seed(args.seed + 7919)
        self.device = device
        self.pending = None
        self.previous = None
        self.start = None

    def gradients(self, batch, indices=None):
        obs, native, logprobs, advantages, returns, values = batch
        if indices is not None:
            obs, native, logprobs = obs[indices], native[indices], logprobs[indices]
            advantages, returns, values = advantages[indices], returns[indices], values[indices]
        loss, _ = ppo_loss(self.agent, obs, native, logprobs, advantages, returns, values, self.args, indices)
        grads = torch.autograd.grad(loss, self.trainable, allow_unused=True)
        by_param = {id(p): (torch.zeros_like(p) if g is None else g) for p, g in zip(self.trainable, grads)}
        return {name: torch.cat([by_param[id(p)].flatten() for p in group]) for name, group in self.groups.items()}

    def before_update(self, batch):
        """Between-batch gradient agreement at the behaviour parameters, and the last update's held-out alignment."""
        args, named = self.args, {}
        flat = torch.arange(args.batch_size, device=self.device)
        env = flat % args.num_envs
        # Independent environments, half the batch each: the most favourable SNR this rollout offers.
        even, odd = self.gradients(batch, flat[env % 2 == 0]), self.gradients(batch, flat[env % 2 == 1])
        perm = torch.randperm(args.batch_size, device=self.device, generator=self.generator)
        small = min(2048, args.batch_size // 2)
        one, two = self.gradients(batch, perm[:small]), self.gradients(batch, perm[small:2 * small])
        for name, value in group_cosines(even, odd).items():
            named[f"diag_snr/{name}_cos_half"] = value
        for name, value in group_cosines(one, two).items():
            named[f"diag_snr/{name}_cos_2048"] = value
        # At the cell's own minibatch size, when two disjoint ones fit; the size this run actually steps on.
        size = args.minibatch_size
        if size <= args.batch_size // 2 and size != small:
            left, right = self.gradients(batch, perm[:size]), self.gradients(batch, perm[size:2 * size])
            for name, value in group_cosines(left, right).items():
                named[f"diag_snr/{name}_cos_cell"] = value
        for name, grad in even.items():
            named[f"diag_snr/{name}_grad_rms"] = grad.square().mean().sqrt()
        if self.pending is not None:
            # Does the previous update still descend on data it never saw?
            fresh = {name: (even[name] + odd[name]) * 0.5 for name in even}
            for name, value in group_cosines(self.pending, fresh, sign=-1.0).items():
                named[f"diag_fresh/{name}_update_descent_cos"] = value
            self.previous, self.pending = self.pending, None
        self.start = {name: tuple(p.detach().clone() for p in group) for name, group in self.groups.items()}
        return named

    @torch.no_grad()
    def follow_up(self):
        """Cosine between two consecutive rollouts' net updates: the realised reproducibility of a step."""
        named = {}
        current = {name: torch.cat([(p - old).flatten() for p, old in zip(group, self.start[name])])
                   for name, group in self.groups.items()}
        for name, value in group_cosines(self.previous, current).items():
            named[f"diag_fresh/{name}_consecutive_update_cos"] = value
        self.previous, self.start = None, None
        return named

    def swap(self, keep):
        """Rewind every group outside `keep` to its pre-update value; returns the values to restore."""
        saved = {}
        with torch.no_grad():
            for name, group in self.groups.items():
                if name not in keep:
                    saved[name] = tuple(p.detach().clone() for p in group)
                    for p, old in zip(group, self.start[name]):
                        p.copy_(old)
        return saved

    def restore(self, saved):
        with torch.no_grad():
            for name, values in saved.items():
                for p, value in zip(self.groups[name], values):
                    p.copy_(value)

    def after_update(self, batch, steps, lr):
        """Displacement, Adam geometry, KL by parameter group, z staleness and branch structure."""
        agent, named = self.agent, {}
        obs = batch[0]
        with torch.no_grad():
            delta = {name: torch.cat([(p - old).flatten() for p, old in zip(group, self.start[name])])
                     for name, group in self.groups.items()}
            for name, group in self.groups.items():
                named[f"diag_adam/{name}_net_per_step_lr"] = delta[name].square().mean().sqrt() / (steps * lr)
                moments = [self.optimizer.state[p] for p in group if p in self.optimizer.state]
                if not moments:  # Parameters the topology leaves out of every graph have no Adam state.
                    continue
                first = torch.cat([m["exp_avg"].flatten() for m in moments])
                second = torch.cat([m["exp_avg_sq"].flatten() for m in moments])
                # |m|/sqrt(v) is Adam's own per-coordinate SNR and also its realised step in units of lr.
                named[f"diag_adam/{name}_step_ratio"] = (first.abs() / (second.sqrt() + 1e-5)).mean()
                named[f"diag_adam/{name}_sqrtv"] = second.sqrt().median()
            self.pending = delta
            current = agent.actor(obs)
            behaviour_saved = self.swap(())
            behaviour = agent.actor(obs)
            self.restore(behaviour_saved)
            named["diag_kl/actor_full"] = beta_kl(behaviour, current)
            actor_trunk = {"actor_first", "actor_second", "actor_head"}
            critics = {name for name in self.groups if name.startswith("critic")}
            saved = self.swap(actor_trunk | critics)
            named["diag_kl/actor_trunk_only"] = beta_kl(behaviour, agent.actor(obs))
            self.restore(saved)
            if agent.actor.rtu is not None and agent.actor.topology == "residual":
                saved = self.swap({name for name in self.groups if name.startswith("actor_rtu")} | critics)
                named["diag_kl/actor_branch_only"] = beta_kl(behaviour, agent.actor(obs))
                self.restore(saved)
                named.update(self.branch_structure(obs, current))
        if agent.actor.rtu is not None or agent.critic.rtu is not None:
            named.update(self.staleness(batch))
        with torch.no_grad():
            h = agent.actor.hidden(obs)
            named["diag_repr/actor_h_participation"] = participation_ratio(h)
            named["diag_repr/actor_h_resultant"] = h.mean(0).norm() / h.norm(dim=-1).mean()
        return named

    @torch.no_grad()
    def branch_structure(self, obs, current):
        """What the actor's recurrent direction does to the policy, per state."""
        trunk = self.agent.actor
        rtu, named = trunk.rtu, {}
        h = trunk.hidden(obs)
        recurrent = rtu.read(*rtu.rollout_state(h))
        base = h + F.normalize(trunk.second(8.0 * h), p=2, dim=-1)
        gated = rtu.gate * recurrent

        def output(replacement):
            return trunk.readout_gain * trunk.head(8.0 * F.normalize(base + rtu.gate * replacement, p=2, dim=-1))

        mean_direction = recurrent.mean(0, keepdim=True)
        permuted = recurrent[torch.randperm(recurrent.shape[0], device=self.device, generator=self.generator)]
        z = F.normalize(torch.cat((rtu.z_re, rtu.z_im), dim=-1), p=2, dim=-1).flatten(0, 1)
        named["diag_branch/kl_remove"] = beta_kl(current, output(torch.zeros_like(recurrent)))
        named["diag_branch/kl_constant"] = beta_kl(current, output(mean_direction.expand_as(recurrent)))
        named["diag_branch/kl_permuted"] = beta_kl(current, output(permuted))
        named["diag_branch/recurrent_resultant"] = mean_direction.norm()
        named["diag_branch/z_resultant"] = z.mean(0).norm()
        named["diag_branch/recurrent_participation"] = participation_ratio(recurrent)
        named["diag_branch/base_cos"] = F.cosine_similarity(base, gated, dim=-1).mean()
        named["diag_branch/trunk_gain"] = (base.norm(dim=-1) / (base + gated).norm(dim=-1).clamp_min(1e-12)).mean()
        return named

    def with_state(self, mode, batch, *, gradients=True):
        """Gradients and outputs of the whole batch with every unit's state source set to `mode`."""
        agent = self.agent
        recurrent = tuple(trunk.rtu for trunk in (agent.actor, agent.critic) if trunk.rtu is not None)
        modes = tuple(rtu.epoch_state for rtu in recurrent)
        for rtu in recurrent:
            rtu.epoch_state = mode
        try:
            grads = self.gradients(batch) if gradients else None
            with torch.no_grad():
                return grads, agent.actor(batch[0]), agent.critic(batch[0])
        finally:
            for rtu, previous in zip(recurrent, modes):
                rtu.epoch_state = previous

    def staleness(self, batch):
        """Stale state against a re-scan, and both against BPTT, at the post-update parameters."""
        named = {}
        stale_grads, stale_output, stale_value = self.with_state("linearized", batch)
        fresh_grads, fresh_output, fresh_value = self.with_state("refreshed", batch)
        exact_grads, _, _ = self.with_state("exact", batch)
        named["diag_stale/actor_kl"] = beta_kl(fresh_output, stale_output)
        named["diag_stale/value_rmse"] = (fresh_value - stale_value).square().mean().sqrt()
        for name, value in group_cosines(stale_grads, fresh_grads).items():
            named[f"diag_stale/{name}_stale_vs_refreshed_cos"] = value
        for name, value in group_cosines(fresh_grads, exact_grads).items():
            named[f"diag_stale/{name}_refreshed_vs_bptt_cos"] = value
        for name, value in group_cosines(stale_grads, exact_grads).items():
            named[f"diag_stale/{name}_stale_vs_bptt_cos"] = value
        return named

    def credit(self, batch):
        """One-step and trace credit against BPTT at the anchor, where nothing is stale yet."""
        anchored, _, _ = self.with_state("linearized", batch)
        exact, _, _ = self.with_state("exact", batch)
        named = {f"diag_credit/{name}_onestep_vs_bptt_cos": value for name, value in group_cosines(anchored, exact).items()}
        for name in anchored:
            named[f"diag_credit/{name}_onestep_over_bptt_norm"] = anchored[name].norm() / exact[name].norm().clamp_min(1e-20)
        return named

    def first_stage_paths(self, batch):
        """First-stage gradient split by the direct path and the path through the recurrent branch."""
        trunk, named = self.agent.actor, {}
        if trunk.rtu is None:
            return named | (self.credit(batch) if self.agent.critic.rtu is not None else {})
        full = self.gradients(batch)["actor_first"]
        trunk.detach_recurrent_input = True
        try:
            direct = self.gradients(batch)["actor_first"]
        finally:
            trunk.detach_recurrent_input = False
        through = full - direct
        named["diag_paths/first_branch_over_direct"] = through.norm() / direct.norm().clamp_min(1e-20)
        named["diag_paths/first_branch_direct_cos"] = F.cosine_similarity(through, direct, dim=0, eps=1e-20)
        return named | self.credit(batch)


def information_value(agent, observations, returns):
    """Held-out R^2 of the return from the actor's and critic's first direction, without and with their z."""
    named = {}
    for label in ("actor", "critic"):
        trunk = getattr(agent, label)
        hidden = trunk.hidden(observations.flatten(0, 1)).unflatten(0, returns.shape[:2])
        named[f"diag_info/{label}_return_r2_hidden"] = heldout_r2(hidden, returns[..., None])[0]
        if trunk.rtu is not None:
            z = F.normalize(torch.cat((trunk.rtu.z_re, trunk.rtu.z_im), dim=-1), p=2, dim=-1)
            named[f"diag_info/{label}_return_r2_hidden_z"] = heldout_r2(torch.cat((hidden, z), dim=-1), returns[..., None])[0]
    return named


def ablation_eval(host_actor, act, envs, obs_norm, next_obs_np, velocity_mask, horizon, writer, global_step):
    """Episode returns of the frozen policy under replaced recurrent directions; never logged as training returns.

    Each mode burns one horizon so no scored episode began under another mode, then scores the next
    horizon. Obs-norm statistics keep their usual update, which is negligible at this count.
    """
    modes = (None,) if host_actor.rtu is None else (None, "zero", "constant", "other_env", "cut_links")
    host_actor.refresh()
    constant = None if host_actor.rtu is None else np.zeros((host_actor.rows, 64), dtype=np.float32)
    frames = 0
    all_done = np.ones(envs.num_envs, dtype=bool)
    for mode in modes:
        host_actor.ablation = mode if mode in ("zero", "constant", "other_env") else None
        if mode == "constant":
            host_actor.constant = constant.mean(0, keepdims=True) / frames
        scored = []
        for step in range(2 * horizon):
            _, action = act(next_obs_np)
            if mode is None and host_actor.rtu is not None:
                constant += host_actor.recurrent
                frames += 1
            raw_obs, _, terms, truncs, infos = envs.step(action)
            next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
            done = np.logical_or(terms, truncs)
            if velocity_mask is not None:
                velocity_mask.step(next_obs_np, transition_obs, done)
            host_actor.observe_done(all_done if mode == "cut_links" else done)
            if step >= horizon:
                scored.extend(float(info["episode"]["r"]) for info in infos.get("final_info", ()) if info and "episode" in info)
        name = "full" if mode is None else mode
        writer.add_scalar(f"ablation/{name}_return_mean", float(np.mean(scored)), global_step)
        writer.add_scalar(f"ablation/{name}_return_std", float(np.std(scored)), global_step)
        writer.add_scalar(f"ablation/{name}_episodes", len(scored), global_step)
    host_actor.ablation = None


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.history not in {"rtrl", "onestep", "off"} or args.epoch_state not in {"linearized", "refreshed"}:
        raise ValueError("invalid recurrent credit mode")
    if args.recurrent_heads not in HEADS:
        raise ValueError("invalid recurrent heads")
    if args.position_differences and not args.mask_velocities:
        raise ValueError("position differences replace masked velocities")
    if args.probe_interval < 0:
        raise ValueError("probe interval cannot be negative")
    if args.topology not in {"residual", "insert"} or (args.history == "off" and args.topology != "residual"):
        raise ValueError("invalid recurrent topology")
    if args.history != "off" and args.num_steps < 2:
        raise ValueError("the recurrent trace scan needs at least two steps")
    if args.minibatch_order not in {"shuffled", "contiguous"}:
        raise ValueError("invalid minibatch order")
    if args.diag_interval_steps < 0:
        raise ValueError("diagnostic interval cannot be negative")
    if args.save_model and args.mask_velocities:
        raise ValueError("the stock evaluator observes unmasked velocities")
    if not args.memory and args.history == "off":
        raise ValueError("cutting recurrent links needs a recurrent branch")
    if args.history != "off" and args.save_model:
        raise ValueError("the stock evaluator is memoryless and cannot evaluate a recurrent policy")
    if args.mask_velocities and args.env_id not in POSITION_DIMS:
        raise ValueError("velocity masking is defined for the v4 benchmark tasks")
    if args.minibatch_size == 0:
        raise ValueError("num_minibatches cannot exceed batch_size")
    if args.norm_adv and (args.minibatch_size < 2 or args.batch_size % args.minibatch_size == 1):
        raise ValueError("advantage normalization requires at least two samples per minibatch")
    if not args.cuda:
        raise ValueError("the shared PPO trainer requires CUDA")
    return args


def epoch_minibatches(args, device, generator):
    """Exactly num_minibatches equal index rows for one epoch, dropping any remainder.

    A remainder would otherwise be its own tiny Adam step (16384 over 10 leaves one of 4 samples) and
    would break compiled fixed shapes. The flat batch is (T, N), so a contiguous block is one time span
    over all environments.
    """
    size, count = args.minibatch_size, args.num_minibatches
    if args.minibatch_order == "shuffled":
        rows = device_minibatches(args.batch_size, size, device, generator)
        return rows[:count] if len(rows) > count else rows
    order = torch.randperm(count, device=device, generator=generator)
    flat = torch.arange(size * count, device=device).view(count, size)
    return list(flat[order])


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
        agent = Agent(envs, args).to(device)
        recurrent = args.history != "off"
        rtu_labels = tuple(label for label in ("actor", "critic") if getattr(agent, label).rtu is not None)
        position_dims = POSITION_DIMS[args.env_id] if args.mask_velocities else None
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        optimizer = optim.Adam((p for p in agent.parameters() if p.requires_grad),
                               lr=args.learning_rate, eps=1e-5, fused=True)
        # Each recurrent unit and gate has its own clip budget, as actor and critic already do: trace
        # credit grows with memory length and must not rescale the gate's or the trunk's direct gradient.
        clip_groups = tuple(group for group in (
            agent.actor.trunk_parameters(), agent.critic.trunk_parameters(),
            agent.actor.recurrent_parameters(), agent.critic.recurrent_parameters(),
            *((getattr(agent, label).rtu.gate,) for label in rtu_labels),
        ) if group)
        rtu_slots = {label: 2 + slot for slot, label in enumerate(rtu_labels)}
        value_model = agent.get_value

        def value_step(observations, previous_re, previous_im, live):
            return agent.critic.forward_step(observations, previous_re, previous_im, live)

        def rollout_statistics(observations, native):
            """Old log-probabilities and values for a whole uploaded rollout in one forward."""
            alpha, beta, value = agent.get_policy_and_value(observations)
            return value.flatten(), agent.action_logprob(alpha, beta, native)

        def loss_model(observations, native, old_logprobs, advantages, returns, old_values, indices=None):
            return ppo_loss(agent, observations, native, old_logprobs, advantages, returns, old_values, args, indices)

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            # Batched final-observation counts vary; avoid fixed-shape graph recaptures.
            value_model = torch.compile(value_model, fullgraph=True, dynamic=True,
                                        options={"triton.cudagraphs": False})
            value_step = torch.compile(value_step, fullgraph=True, dynamic=True,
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

        velocity_mask = VelocityMask(position_dims, args.position_differences) if position_dims is not None else None
        probing = recurrent and velocity_mask is not None and args.probe_interval > 0
        velocities = np.empty((args.num_steps, args.num_envs, obs_shape[0] - (position_dims or 0)), dtype=np.float32)

        def mask(observations):
            return observations if velocity_mask is None else velocity_mask(observations)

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
        grad_norms = torch.empty((max_updates, len(clip_groups)), device=device)
        last_done = np.zeros(args.num_envs, dtype=bool)
        cut_links = np.ones(args.num_envs, dtype=bool)
        states = {}
        if recurrent:
            states = dict.fromkeys(("actor", "critic"), (torch.zeros((args.num_envs, args.rtu_units), device=device),) * 2)
        diagnostics = MechanismDiagnostics(agent, optimizer, args, device) if args.diag_interval_steps else None
        next_diag_step, previous_norm_mean = 0, None
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(mask(observations))[1]

        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm,
                                    act_fn=warmup_action, horizon=horizon,
                                    phase_offsets=phases, seed=args.seed)
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
            host_actor.reset_state()
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0
        next_velocity = next_obs_np[:, position_dims:].copy() if probing else None
        if velocity_mask is not None:
            velocity_mask.previous = None  # Warmup deltas cross resets; start training statistics clean.
        mask(next_obs_np)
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
                    if probing:
                        velocities[step] = next_velocity
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    done_step = np.logical_or(terms, truncs)
                    if velocity_mask is not None:
                        if probing:
                            next_velocity = next_obs_np[:, position_dims:].copy()
                        velocity_mask.step(next_obs_np, transition_obs, done_step)
                    host_actor.observe_done(done_step if args.memory else cut_links)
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
            if recurrent:
                with timer.span("traces"), torch.no_grad():
                    # Link t-1 -> t is cut when the environment ended at t-1.
                    ended = torch.maximum(batch.terminations, batch.truncations)
                    live = link_flags(torch.as_tensor(last_done, dtype=ended.dtype, device=device), ended, args.memory)
                    rollout_shape = (args.num_steps, args.num_envs)
                    last_done = np.array(ended[-1].cpu().numpy(), dtype=bool)
                    states["actor"], states["critic"] = (
                        (getattr(agent, label).rtu.track(getattr(agent, label).hidden(b_obs).unflatten(0, rollout_shape),
                                                         live, *states[label])
                         if label in rtu_labels else None) for label in ("actor", "critic"))
            with timer.span("gae"), torch.no_grad():
                b_values, b_logprobs = rollout_statistics(b_obs, b_native)
                values = b_values.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)
                if "critic" in rtu_labels:
                    tail_live = torch.as_tensor(1.0 - last_done.astype(np.float32), device=device)[:, None] * float(args.memory)
                    tail_value = value_step(next_obs, *states["critic"], tail_live).flatten()
                    truncation_values = torch.zeros_like(values)
                    final_obs, slots = bootstraps.entries(device)
                    if slots.numel():
                        truncation_values.view(-1).index_copy_(0, slots, value_step(
                            final_obs, agent.critic.rtu.z_re.flatten(0, 1)[slots],
                            agent.critic.rtu.z_im.flatten(0, 1)[slots],
                            torch.full((slots.numel(), 1), float(args.memory), device=device)).flatten())
                else:
                    tail_value = value_model(next_obs).flatten()
                    truncation_values = bootstraps.resolve(value_model, device)
                advantages, returns = gae_fn(
                    batch.rewards, values, batch.terminations, batch.truncations,
                    truncation_values, tail_value, args.gamma, args.gae_lambda,
                )
                b_advantages = advantages.flatten().clone()
                b_returns = returns.flatten().clone()
            probe = {}
            if probing and (iteration - 1) % args.probe_interval == 0:
                with timer.span("probe"), torch.no_grad():
                    probe = velocity_probe(agent, batch.fields["observations"],
                                           torch.as_tensor(velocities, device=device), position_dims, live)
            if recurrent and args.epoch_state == "refreshed":
                with torch.no_grad():
                    for label in rtu_labels:
                        getattr(agent, label).rtu.rollout_observations.copy_(b_obs)
            diag_batch = (b_obs, b_native, b_logprobs, b_advantages, b_returns, b_values)
            diagnosing = diagnostics is not None and global_step >= next_diag_step
            diag = {}
            if diagnostics is not None and (diagnosing or diagnostics.pending is not None):
                with timer.span("diagnostics"):
                    diag = diagnostics.before_update(diag_batch)
                    if diagnosing:
                        # Actor sensitivities at the behaviour parameters, before the update moves them.
                        diag.update(diagnostics.first_stage_paths(diag_batch))
                        with torch.no_grad():
                            diag.update(information_value(agent, batch.fields["observations"], returns))
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    # Traces line up with the rollout, so recurrent runs consume it in order.
                    minibatches = (None,) if recurrent and args.num_minibatches == 1 else epoch_minibatches(
                        args, device, shuffle_generator)
                    for indices in minibatches:
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        if indices is None:
                            loss, metrics = loss_model(b_obs, b_native, b_logprobs, b_advantages, b_returns, b_values)
                        elif recurrent:
                            loss, metrics = loss_model(
                                b_obs[indices], b_native[indices], b_logprobs[indices],
                                b_advantages[indices], b_returns[indices], b_values[indices], indices,
                            )
                        else:
                            loss, metrics = loss_model(
                                b_obs[indices], b_native[indices], b_logprobs[indices],
                                b_advantages[indices], b_returns[indices], b_values[indices],
                            )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        for slot, group in enumerate(clip_groups):
                            grad_norms[updates, slot] = nn.utils.clip_grad_norm_(group, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    # Preserve last-minibatch KL, checked after a complete epoch.
                    # This optional control-flow synchronization is intentional.
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            if not diagnosing and diagnostics is not None and diagnostics.previous is not None:
                with timer.span("diagnostics"):
                    diag.update(diagnostics.follow_up())
            if diagnosing:
                with timer.span("diagnostics"):
                    diag.update(diagnostics.after_update(diag_batch, updates, optimizer.param_groups[0]["lr"]))
                    means = obs_norm.means.mean(0)
                    if previous_norm_mean is not None:
                        # Rollout-to-rollout drift of the running input normalization, in units of its std.
                        diag["diag_info/obs_norm_shift"] = torch.as_tensor(float(np.abs(
                            (means - previous_norm_mean) / np.sqrt(obs_norm.variances.mean(0) + 1e-8)).max()))
                    previous_norm_mean = means
                next_diag_step = global_step + args.diag_interval_steps
            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0], "losses/value_loss": last[1],
                "losses/entropy": last[2], "losses/old_approx_kl": last[3],
                "losses/approx_kl": last[4], "losses/clipfrac": update_metrics[:updates, 5].mean(),
                "losses/explained_variance": explained_variance(b_values, b_returns),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                # Optimizer steps the stored state has aged by the rollout's last update; a re-scan keeps z at 0.
                "rtu/state_age_updates": torch.tensor(float(0 if args.epoch_state == "refreshed" else updates - 1)),
                "rtu/trace_age_updates": torch.tensor(float(updates - 1)),
                **(recurrent_metrics(agent, grad_norms[:updates], b_obs, rtu_slots) if recurrent else {}),
                **probe,
                **diag,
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

        if args.ablation_eval:
            ablation_eval(host_actor, act, envs, obs_norm, next_obs_np, velocity_mask,
                          episode_horizon(args.env_id), writer, global_step)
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
