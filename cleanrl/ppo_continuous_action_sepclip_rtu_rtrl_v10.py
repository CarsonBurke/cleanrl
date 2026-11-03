# Sepclip RTU-RTRL v10, a diagnostic and not a recurrent method. `--forward-velocity` hands the networks the
# last step's forward velocity, the one change position differences cannot see (HalfCheetah observes no root x),
# in the spare masked slot 2p. It requires `--history off`: no recurrent unit, no memory, no RTRL credit, so a
# high score is an oracle input's value and never an RTRL result. It asks three things v9 left open:
# - Is the channel worth anything on top of exact differences (6979)? Score against that arm.
# - By which route? `--forward-velocity-heads` gives it to the actor alone (feedback control) or the critic alone
#   (a better baseline for credit, with an unchanged policy input).
# - Could position memory supply it? `probe/history_*_forward_r2`, read against `two_frames`, decodes true forward
#   velocity from the position history a recurrent cell would see, excluding the oracle slot.
# The score alone does not bound memory. Memory may be unable to infer this channel or may hold other things, and
# the channel needs no memory at all given last step's inputs: x velocity = r_{t-1} + 0.1 |a_{t-1}|^2 here.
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
    """rtrl: exact influence traces; onestep: TBPTT(1) credit; frozen: untrained cell, no credit; off: no recurrent unit"""
    epoch_state: str = "linearized"
    """linearized: z + S*(psi-psi_rollout); refreshed: re-scan z under current parameters each epoch"""
    rtu_units: int = 32
    """complex recurrent units; the real state has twice this width"""
    rtu_input_dim: int = 16
    """width of the projection fed to the recurrence; trace memory scales with it"""
    mask_velocities: bool = False
    """diagnostic POMDP: zero the velocity observations, as in the paper's masked MuJoCo P regime"""
    position_differences: bool = False
    """with masking, feed each position's normalized one-step change: a memoryless reference, not a ceiling"""
    forward_velocity: bool = False
    """diagnostic oracle, needs masking and history off: feed the last step's normalized forward velocity in slot 2p"""
    forward_velocity_heads: str = "both"
    """which networks see the forward velocity slot: both, critic or actor; the other reads zero there"""
    memory_readout: str = "fused"
    """fused: z joins the trunk input; predictive: a ridge-fit prediction of the next position change fills the masked velocity slots"""
    readout_target: str = "forward"
    """predictive readout target: forward, p_{t+1} - p_t from z_t; backward, p_t - p_{t-1} from z_t"""
    readout_fit_iterations: int = 0
    """predictive readout: refit only after the first N updates, then keep it fixed; 0 refits every update"""
    readout_observed: bool = False
    """diagnostic: the predictive readout also reads the current and previous positions, so c can be their exact difference"""
    memory: bool = True
    """False cuts every recurrent link: the same input and budgets as a feedforward function of x_t"""
    recurrent_heads: str = "both"
    """which networks get a recurrent input: both, critic or actor"""
    probe_interval: int = 16
    """iterations between held-out linear probes of masked velocity, in recurrent and forward velocity arms; 0 disables them"""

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
                 readout_dims=0, observed=False):
        super().__init__()
        self.units, self.input_dim, self.history, self.epoch_state = units, input_dim, history, epoch_state
        # Nonzero: z reaches the trunk only through a fitted prediction of this many position changes.
        self.readout_dims = readout_dims
        # The readout also reads [p_t; p_{t-1}], the two frames whose difference the target is.
        self.observed = observed
        self.project = nn.Sequential(nn.Linear(observation_width, input_dim, bias=False))
        self.inject = nn.Sequential(nn.Linear(input_dim, 2 * units, bias=False))
        torch.nn.init.orthogonal_(self.project[0].weight)
        torch.nn.init.normal_(self.inject[0].weight)
        # LRU/Memorax initialization: r^2 uniform in (0, 1) and phase uniform in (0, 2*pi).
        self.nu_log = nn.Parameter(torch.log(-0.5 * torch.empty(units).uniform_(1e-4, 0.998).log()))
        self.omega_log = nn.Parameter(torch.log(2.0 * np.pi * torch.empty(units).uniform_(1e-4, 1.0)))

        # Non-trainable Parameters are static CUDA-graph inputs: traces are not re-copied per step.
        def store(*shape):
            return nn.Parameter(torch.zeros(shape), requires_grad=False)

        if history == "frozen":
            for parameter in (*self.project.parameters(), *self.inject.parameters(), self.nu_log, self.omega_log):
                parameter.requires_grad_(False)
        T, N, n, d = num_steps, num_envs, units, input_dim
        # A frozen cell needs z alone; its traces are empty.
        Tq = 0 if history == "frozen" else T
        self.anchor_nu, self.anchor_omega, self.anchor_inject = store(n), store(n), store(2 * n, d)
        self.x, self.z_re, self.z_im = store(T, N, d), store(T, N, n), store(T, N, n)
        self.q_re, self.q_im = store(Tq, N, n, d), store(Tq, N, n, d)
        self.nu_re, self.nu_im = store(Tq, N, n), store(Tq, N, n)
        self.omega_re, self.omega_im = store(Tq, N, n), store(Tq, N, n)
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
        if readout_dims:
            # Fitted outside PPO and written in place; zeros make the first rollout memoryless input-wise.
            observed_width = 2 * readout_dims if observed else 0
            self.readout_weight = store(readout_dims, 2 * n + observed_width + 1)
            self.readout_scale = nn.Parameter(torch.ones(readout_dims), requires_grad=False)
            if observed:
                # p_{t-1} per stored transition, zero across an environment reset, and the last frame carried over.
                self.previous_positions, self.carry_positions = store(T, N, readout_dims), store(N, readout_dims)
        self.reset_state()

    @torch.no_grad()
    def reset_state(self):
        for name in ("start_re", "start_im", "carry_q_re", "carry_q_im", "carry_nu_re",
                     "carry_nu_im", "carry_omega_re", "carry_omega_im"):
            getattr(self, name).zero_()
        self.start_live.fill_(1.0)
        if self.observed:
            self.carry_positions.zero_()

    def split(self, joined):
        return joined[..., :self.units], joined[..., self.units:]

    def readout(self, re, im, positions=None, previous=None):
        """c = D [z; 1] / scale: linear in z, so whatever credit z carries reaches c.

        An observed readout reads D [z; p_t; p_{t-1}; 1], with p_{t-1} already zero across a reset.
        """
        weight = self.readout_weight
        features = (re, im, positions, previous) if self.observed else (re, im)
        return F.linear(torch.cat(features, dim=-1), weight[:, :-1], weight[:, -1]) / self.readout_scale

    @torch.no_grad()
    def track_previous(self, positions, continuing):
        """Store p_{t-1} for a (T, N, p) rollout under (T, N) environment-continuity flags, then carry p_{T-1}."""
        self.previous_positions.copy_(continuing[..., None] * torch.cat((self.carry_positions[None], positions[:-1])))
        self.carry_positions.copy_(positions[-1])

    def advance(self, observations, previous_re, previous_im, live):
        """One recurrence step from a behavior state; used for bootstrap values."""
        a, b, gamma, *_ = polar(self.nu_log, self.omega_log)
        input_re, input_im = self.split(self.inject(self.project(observations)))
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
    def track(self, observations, live, start_re, start_im):
        """Build z and its influence traces for a (T, N, width) rollout under frozen parameters."""
        self.anchor_nu.copy_(self.nu_log)
        self.anchor_omega.copy_(self.omega_log)
        self.anchor_inject.copy_(self.inject[0].weight)
        self.links.copy_(link_masks(live))
        self.start_re.copy_(start_re)
        self.start_im.copy_(start_im)
        self.start_live.copy_(live[0, :, None])
        a, b, gamma, nu, omega, r = polar(self.nu_log, self.omega_log)
        x = self.project(observations)
        self.x.copy_(x)
        z_re, z_im = self.scan_state(x)
        self.z_re.copy_(z_re)
        self.z_im.copy_(z_im)
        if self.history == "frozen":
            return z_re[-1], z_im[-1]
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

    def phantom(self, x, x_anchor, nu_anchor, omega_anchor, inject_anchor):
        """First-order change of z_t in psi and the one-step encoder path; zero at the anchor."""
        d_nu, d_omega = self.nu_log - nu_anchor, self.omega_log - omega_anchor
        d_re, d_im = self.split((self.inject[0].weight - inject_anchor).T)
        d_re, d_im = d_re.T, d_im.T
        q_re, q_im = self.q_re.flatten(0, 1), self.q_im.flatten(0, 1)
        gamma = polar(nu_anchor, omega_anchor)[2]
        encoder_re, encoder_im = self.split(F.linear(x - x_anchor, inject_anchor))
        return ((q_re * d_re - q_im * d_im).sum(-1) + self.nu_re.flatten(0, 1) * d_nu
                + self.omega_re.flatten(0, 1) * d_omega + gamma * encoder_re,
                (q_re * d_im + q_im * d_re).sum(-1) + self.nu_im.flatten(0, 1) * d_nu
                + self.omega_im.flatten(0, 1) * d_omega + gamma * encoder_im)

    def rollout_state(self, observations):
        """z for every stored transition, carrying forward credit by autograd."""
        if self.history == "frozen":
            return self.z_re.flatten(0, 1), self.z_im.flatten(0, 1)
        x = self.project(observations)
        if self.epoch_state == "refreshed":
            with torch.no_grad():
                frozen = x.detach()
                base_re, base_im = self.scan_state(frozen.unflatten(0, self.x.shape[:2]))
            delta_re, delta_im = self.phantom(x, frozen, self.nu_log.detach(), self.omega_log.detach(),
                                              self.inject[0].weight.detach())
        else:
            base_re, base_im = self.z_re, self.z_im
            delta_re, delta_im = self.phantom(x, self.x.flatten(0, 1), self.anchor_nu, self.anchor_omega,
                                              self.anchor_inject)
        return base_re.flatten(0, 1) + delta_re, base_im.flatten(0, 1) + delta_im


class ResidualMLP(nn.Module):
    """Unit residual directions with variance-restored branches and readouts."""

    def __init__(self, input_dim, output_dim, output_std):
        super().__init__()

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(input_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))
        self.rtu = None

    def _output(self, h):
        branch = F.normalize(self.second(8.0 * h), p=2, dim=-1)
        return self.readout_gain * self.head(8.0 * F.normalize(h + branch, p=2, dim=-1))

    def hidden(self, x, re=None, im=None, previous=None):
        """The first stage's direction; z joins the observation unnormalized when there is a unit.

        A predictive readout instead writes c into the masked velocity slots [p:2p] at the observation's width.
        An observed readout also reads p_t = x[..., :p] and the given previous positions p_{t-1}.
        """
        if self.rtu is None:
            source = x
        elif p := self.rtu.readout_dims:
            source = torch.cat((x[..., :p], self.rtu.readout(re, im, x[..., :p], previous), x[..., 2 * p:]), dim=-1)
        else:
            source = torch.cat((x, re, im), dim=-1)
        return F.normalize(self.first(source), p=2, dim=-1)

    def forward(self, x):
        if self.rtu is None:
            return self._output(self.hidden(x))
        previous = self.rtu.previous_positions.flatten(0, 1) if self.rtu.observed else None
        return self._output(self.hidden(x, *self.rtu.rollout_state(x), previous))

    def forward_step(self, x, previous_re, previous_im, live, previous=None):
        """`previous` is p_{t-1} for an observed readout, already zero where the environment reset."""
        return self._output(self.hidden(x, *self.rtu.advance(x, previous_re, previous_im, live), previous))

    def trunk_parameters(self):
        return tuple(p for name, p in self.named_parameters() if p.requires_grad and not name.startswith("rtu."))

    def recurrent_parameters(self):
        return () if self.rtu is None else tuple(p for p in self.rtu.parameters() if p.requires_grad)


def forward_velocities(infos, done):
    """The x velocity of the step each env just took, from whichever column holds it; a missing one raises.

    An env that just ended reports through its `final_info`: the top-level column has no entry for it, and has no
    key at all when every env ends on one step. The value describes the step already taken, so it does not contain
    the reward of the action chosen from it.
    """
    velocity = np.empty(done.shape[0], dtype=np.float64)
    live = ~done
    if live.any():
        column, present = infos.get("x_velocity"), infos.get("_x_velocity")
        if column is None or present is None or not present[live].all():
            raise RuntimeError("live environment missing infos['x_velocity']")
        velocity[live] = column[live]
    if done.any():
        finals = infos.get("final_info")
        if finals is None:
            raise RuntimeError("finished environment missing infos['final_info']")
        for index in np.flatnonzero(done):
            final = finals[index]
            if final is None or "x_velocity" not in final:
                raise RuntimeError(f"finished environment {index} has no x_velocity in its final_info")
            velocity[index] = final["x_velocity"]
    return velocity


class VelocityMask:
    """Zero velocity observations in place, optionally writing normalized position changes there.

    `forward`, when given, normalizes forward velocity as the observation slot it stands in for would be. Speed has
    a large mean once the policy runs, so dividing by a scale alone would bury its variation under a near constant.
    """

    def __init__(self, position_dims, differences, forward=None):
        self.position_dims, self.differences, self.forward = position_dims, differences, forward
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

    def step(self, next_obs, transition_obs, done, forward_velocity=None):
        """Both arrays are the same object when no environment finished.

        A finished environment's final observation keeps its real velocity, which its truncation bootstrap reads.
        Its reset observation has taken no step, so there is no velocity to report: the slot reads zero, which for
        this centered signal looks like running-mean speed, on about one sample in a thousand.
        """
        p = self.position_dims
        delta = self._delta(transition_obs[:, :p]) if self.differences else None
        self._write(transition_obs, delta)
        if self.forward is not None:
            transition_obs[:, 2 * p] = self.forward.normalize(forward_velocity[:, None])[:, 0]
        if next_obs is not transition_obs:
            self._write(next_obs, delta)
            if self.forward is not None:
                next_obs[:, 2 * p] = transition_obs[:, 2 * p]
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


@torch.no_grad()
def fit_predictive_readout(rtu, observations, live, position_dims, ridge=1e-3, target="forward"):
    """Refit the unit's readout as a ridge regression of a position change on [z, 1].

    `forward` predicts p_{t+1} - p_t from z_t, before the action at t is taken; `backward` recovers
    p_t - p_{t-1} from z_t, the change the differences arm feeds in.

    `observations` are the rollout's stored (T, N, width) normalized, masked inputs and `live` its
    (T, N) environment-continuity flags, so pair t -> t+1 counts only when live[t+1] is set. A trained
    cell re-scans z under its post-update parameters, which is what the next rollout will read. The
    weights and the per-dimension rms of the fitted predictions are written in place, so c has unit
    second moment over the fit, like the differences arm's normalized deltas. Returns the mean fit R^2.

    An observed readout regresses on [z, p_t, p_{t-1}, 1] at z's time index: forward reads the stored
    p_{t-1} (track_previous must have run on this rollout); backward's p_{t-1} is the pair's own first frame.
    """
    p = position_dims
    if rtu.history == "frozen":
        re, im = rtu.z_re, rtu.z_im
    else:
        re, im = rtu.scan_state(rtu.project(observations))
    # Both targets use the pair t -> t+1; forward reads it from z_t, backward from z_{t+1}.
    z = (torch.cat((re[:-1], im[:-1]), dim=-1) if target == "forward" else torch.cat((re[1:], im[1:]), dim=-1)).flatten(0, 1).double()
    positions = observations[..., :p].double()
    columns = (z,)
    if rtu.observed:
        current, previous = ((positions[:-1], rtu.previous_positions[:-1].double()) if target == "forward"
                             else (positions[1:], positions[:-1]))
        columns += (current.flatten(0, 1), previous.flatten(0, 1))
    features = torch.cat((*columns, torch.ones_like(z[:, :1])), dim=-1)
    targets = (positions[1:] - positions[:-1]).flatten(0, 1)
    weights = live[1:].flatten()[:, None].double()
    count = weights.sum()
    weighted = features * weights
    penalty = torch.ones(features.shape[1], device=features.device, dtype=features.dtype)
    penalty[-1] = 0.0  # the bias column is not shrunk
    gram = weighted.T @ features + torch.diag(ridge * count * penalty)
    # solve_ex skips solve's host-synchronizing error check; the gram is positive definite once a pair is live.
    solution = torch.linalg.solve_ex(gram, weighted.T @ targets).result
    predictions = features @ solution
    target_mean = (weights * targets).sum(0) / count
    error = (weights * (targets - predictions).square()).sum(0)
    total = (weights * (targets - target_mean).square()).sum(0).clamp_min(1e-12)
    rtu.readout_weight.copy_(solution.T)
    rtu.readout_scale.copy_(((weights * predictions.square()).sum(0) / count).sqrt().clamp_min(1e-6))
    return (1.0 - error / total).mean()


class ResidualHostMirror:
    """Compose fused FP32 stage mirrors without changing shared implementations.

    Stage outputs are permanent buffers; copy the first before calling the
    second, and add into our own permanent buffer before evaluating the head.
    With a unit, z lives inside the first stage's permanent input rows, where
    one native call copies the observation and advances the state in place.
    A predictive readout keeps that state step, then writes c into the velocity
    slots of a permanent observation-width buffer that the first stage reads.
    """

    def __init__(self, actor, num_envs):
        self.first = make_host_mirror(actor.first, num_envs)
        self.second = make_host_mirror(actor.second, num_envs)
        self.head = make_host_mirror(actor.head, num_envs)
        self.rtu = actor.rtu
        if self.rtu is not None:
            n = self.rtu.units
            self.project = make_host_mirror(self.rtu.project, num_envs)
            self.inject = make_host_mirror(self.rtu.inject, num_envs)
            # The native step reads mirror outputs by address, so they must be permanent kernel buffers.
            for mirror in (self.first, self.project, self.inject):
                if not mirror.fused:
                    raise RuntimeError(f"RTU host path requires fused mirrors: {mirror.fallback_reason}")
            self.units, self.rows = n, num_envs
            self.kernel = _kernel_library()
            self.width = self.rtu.project[0].in_features
            self.fused = np.zeros((num_envs, self.width + 2 * n), dtype=np.float32)
            self.z = self.fused[:, self.width:]
            self.live = np.ones(num_envs, dtype=np.float32)
            self.a, self.b, self.gamma = (np.empty(n, dtype=np.float32) for _ in range(3))
            # Addresses are permanent; resolving them per call is the dispatch being avoided.
            self.fused_address, self.live_address = self.fused.ctypes.data, self.live.ctypes.data
            self.a_address, self.b_address = self.a.ctypes.data, self.b.ctypes.data
            self.gamma_address = self.gamma.ctypes.data
            self.readout_dims = p = self.rtu.readout_dims
            if p:
                # Transposed so the strided z rows multiply without a copy; refreshed from the device fit.
                self.readout_weight = np.empty((2 * n, p), dtype=np.float32)
                self.readout_bias, self.readout_scale = (np.empty(p, dtype=np.float32) for _ in range(2))
                self.readout = np.empty((num_envs, p), dtype=np.float32)
                self.source = np.empty((num_envs, self.width), dtype=np.float32)
                self.slots = self.source[:, p:2 * p]
                self.observed = self.rtu.observed
                if self.observed:
                    # Rows [p_t; p_{t-1}]: between calls the second half holds the last positions seen.
                    self.frames = np.zeros((num_envs, 2 * p), dtype=np.float32)
                    self.current, self.previous = self.frames[:, :p], self.frames[:, p:]
                    self.frames_weight = np.empty((2 * p, p), dtype=np.float32)
                    self.frames_readout = np.empty((num_envs, p), dtype=np.float32)
                    self.live_column = self.live[:, None]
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
        if self.rtu is not None:
            self.project.refresh()
            self.inject.refresh()
            a, b, gamma, *_ = polar(self.rtu.nu_log.detach(), self.rtu.omega_log.detach())
            np.copyto(self.a, a.cpu().numpy())
            np.copyto(self.b, b.cpu().numpy())
            np.copyto(self.gamma, gamma.cpu().numpy())
            if self.readout_dims:
                weight = self.rtu.readout_weight.detach().cpu().numpy()
                np.copyto(self.readout_weight, weight[:, :2 * self.units].T)
                if self.observed:
                    np.copyto(self.frames_weight, weight[:, 2 * self.units:-1].T)
                np.copyto(self.readout_bias, weight[:, -1])
                np.copyto(self.readout_scale, self.rtu.readout_scale.detach().cpu().numpy())

    def observe_done(self, done):
        """Environments that just ended start their next step from z = 0."""
        if self.rtu is not None:
            np.subtract(np.float32(1.0), done, out=self.live, casting="unsafe")

    def reset_state(self):
        if self.rtu is not None:
            self.z.fill(0.0)
            self.live.fill(1.0)
            if self.readout_dims and self.observed:
                self.frames.fill(0.0)

    def _fuse(self, observations):
        self.kernel.cleanrl_rtu_fuse(self.fused_address, observations.ctypes.data,
                                     self.inject(self.project(observations)).ctypes.data,
                                     self.live_address, self.a_address, self.b_address, self.gamma_address,
                                     self.width, self.rows, self.units)
        return self.fused

    def _predict(self, observations):
        """Advance z, then fill the velocity slots with c = (D z + bias) / scale.

        An observed readout adds D [p_t; live * p_{t-1}], under the same per-environment flag that cut z's
        link, then keeps p_t as the next call's previous positions.
        """
        self._fuse(observations)
        np.matmul(self.z, self.readout_weight, out=self.readout)
        if self.observed:
            np.copyto(self.current, observations[:, :self.readout_dims])
            np.multiply(self.previous, self.live_column, out=self.previous)
            np.matmul(self.frames, self.frames_weight, out=self.frames_readout)
            np.add(self.readout, self.frames_readout, out=self.readout)
            np.copyto(self.previous, self.current)
        np.add(self.readout, self.readout_bias, out=self.readout)
        np.divide(self.readout, self.readout_scale, out=self.readout)
        np.copyto(self.source, observations)
        np.copyto(self.slots, self.readout)
        return self.source

    def _source(self, observations):
        if self.rtu is None:
            return observations
        return self._predict(observations) if self.readout_dims else self._fuse(observations)

    def _normalize(self, values):
        np.multiply(values, values, out=self.squared)
        np.sum(self.squared, axis=1, keepdims=True, out=self.norm)
        np.sqrt(self.norm, out=self.norm)
        # Match F.normalize's zero-vector definition, including its epsilon.
        np.maximum(self.norm, np.float32(1e-12), out=self.norm)
        np.divide(values, self.norm, out=values)

    def __call__(self, observations):
        np.copyto(self.hidden, self.first(self._source(observations)))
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
        labels = HEADS[args.recurrent_heads] if args is not None and args.history != "off" else ()
        # A head left out reads zero in the forward velocity slot; no buffer at all in every other arm.
        forward_heads = HEADS[args.forward_velocity_heads] if args is not None and args.forward_velocity else ("actor", "critic")
        for label in ("actor", "critic"):
            gate = None
            if label not in forward_heads:
                gate = torch.ones(observation_dim)
                gate[2 * POSITION_DIMS[args.env_id]] = 0.0
            self.register_buffer(f"{label}_input_gate", gate)

        # A predictive readout lands in the masked velocity slots, so its trunks keep the observation's width.
        readout_dims = POSITION_DIMS[args.env_id] if labels and args.memory_readout == "predictive" else 0

        def input_dim(label):
            return observation_dim + (2 * args.rtu_units if label in labels and not readout_dims else 0)

        self.critic = ResidualMLP(input_dim("critic"), 1, output_std=1.0)
        self.actor = ResidualMLP(input_dim("actor"), 2 * self.action_dim, output_std=0.01)
        # Built after both trunks so that `off` initializes exactly as the control does.
        for label in labels:
            getattr(self, label).rtu = RecurrentTraceUnit(observation_dim, args.rtu_units, args.rtu_input_dim, args.num_steps,
                                                          args.num_envs, history=args.history, epoch_state=args.epoch_state,
                                                          readout_dims=readout_dims,
                                                          observed=bool(readout_dims) and args.readout_observed)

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
                weight = rtu.project[0].weight
                weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))
                # One complex row per unit: both halves of W share a unit norm.
                weight = rtu.inject[0].weight
                re, im = weight[:rtu.units], weight[rtu.units:]
                row = (re.square().sum(1, keepdim=True) + im.square().sum(1, keepdim=True)).sqrt()
                re.div_(row)
                im.div_(row)

    def get_value(self, x):
        return self.critic(x if self.critic_input_gate is None else x * self.critic_input_gate)

    def get_policy_and_value(self, x):
        actor_input = x if self.actor_input_gate is None else x * self.actor_input_gate
        alpha, beta = (F.softplus(self.actor(actor_input)) + 1.0).chunk(2, dim=-1)
        return alpha, beta, self.get_value(x)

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


def history_window(positions, live, frames):
    """Stack p_t ... p_{t-frames+1}; a frame behind a cut link is zero, matching what z sees at a reset.

    Frames before the rollout's start are also zero, though a real cell carries across rollouts. That touches only
    the first few rows of the fit, slightly against the longer windows.
    """
    window, lagged = [positions], positions
    link, reachable = live[..., None], torch.ones_like(live[..., None])
    for _ in range(frames - 1):
        reachable = reachable * link
        lagged = torch.cat((torch.zeros_like(lagged[:1]), lagged[:-1]))
        link = torch.cat((torch.zeros_like(link[:1]), link[:-1]))
        window.append(reachable * lagged)
    return torch.cat(window, dim=-1)


@torch.no_grad()
def velocity_probe(agent, observations, velocities, position_dims, live, forward_slot=False):
    """How much of the masked velocity is linearly available to each recurrent input.

    The position windows are what an observation-fed memory could draw on, never the oracle slot. `forward_slot`
    adds that slot as the probe's own positive control: what was delivered, against the true forward velocity.
    """
    named = {}
    positions = observations[..., :position_dims]
    sources = {"position": positions, "two_frames": history_window(positions, live, 2),
               "history_8": history_window(positions, live, 8), "history_32": history_window(positions, live, 32)}
    if forward_slot:
        sources["forward_slot"] = observations[..., 2 * position_dims:2 * position_dims + 1]
    for label, trunk in (("actor", agent.actor), ("critic", agent.critic)):
        if trunk.rtu is None:
            continue
        rtu = trunk.rtu
        # Raw z as the trunk receives it, and the trunk's first direction computed with it.
        z = torch.cat((rtu.z_re, rtu.z_im), dim=-1)
        stored = rtu.previous_positions if rtu.observed else None
        hidden = trunk.hidden(observations, rtu.z_re, rtu.z_im, stored)
        sources[f"{label}_z"] = z
        sources[f"{label}_hidden"] = hidden
        sources[f"{label}_hidden_z"] = torch.cat((hidden, z), dim=-1)
        if rtu.readout_dims:
            sources[f"{label}_readout"] = rtu.readout(rtu.z_re, rtu.z_im, positions, stored)
    # Slot 0 is forward velocity, the rewarded target; the median summarizes the joints without outliers.
    for name, features in sources.items():
        r2 = heldout_r2(features, velocities)
        named[f"probe/{name}_forward_r2"] = r2[0]
        named[f"probe/{name}_rest_median_r2"] = r2[1:].median()
    return named


@torch.no_grad()
def recurrent_metrics(agent, grad_norms, observations, rtu_labels, rtu_slots):
    """Memory, trace, input-weight and staleness telemetry; gathered with the other learner metrics.

    A frozen cell has no clip group, traces or phantom, so it reports only state and delivery.
    """
    named = {f"grad/{label}_rtu_preclip_norm": grad_norms[:, slot].mean() for label, slot in rtu_slots.items()}
    for label in rtu_labels:
        trunk = getattr(agent, label)
        rtu = trunk.rtu
        *_, r = polar(rtu.nu_log, rtu.omega_log)
        memory = 1.0 / (1.0 - r).clamp_min(1e-6)
        x = rtu.project(observations)
        exact_re, exact_im = rtu.scan_state(x.unflatten(0, rtu.x.shape[:2]))
        staleness = torch.sqrt(((rtu.z_re - exact_re).square() + (rtu.z_im - exact_im).square()).sum(-1).mean())
        scale = torch.sqrt((exact_re.square() + exact_im.square()).sum(-1).mean()).clamp_min(1e-12)
        # Delivery columns: z itself when fused, the velocity slots the readout writes when predictive.
        p = rtu.readout_dims
        columns, delivered = (slice(p, 2 * p), "slot") if p else (slice(rtu.project[0].in_features, None), "z")
        named.update({
            # Replaces the gate as the read on delivery: the first stage's unit rows' energy on delivery columns.
            f"rtu/{label}_{delivered}_weight_share": torch.stack([
                layer.weight[:, columns].square().sum(1).mean()
                for layer in (trunk.first[0].gate, trunk.first[0].up)]).mean(),
            f"rtu/{label}_memory_p50": memory.median(),
            f"rtu/{label}_memory_max": memory.max(),
            f"rtu/{label}_state_norm": scale,
            f"rtu/{label}_state_shift": staleness / scale,
        })
        if rtu.history == "frozen":
            continue
        named.update({
            f"rtu/{label}_q_norm": torch.sqrt((rtu.q_re.square() + rtu.q_im.square()).sum((-2, -1)).mean()),
            f"rtu/{label}_omega_trace_norm": torch.sqrt((rtu.omega_re.square() + rtu.omega_im.square()).sum(-1).mean()),
        })
        if rtu.epoch_state == "linearized":
            delta_re, delta_im = rtu.phantom(x, rtu.x.flatten(0, 1), rtu.anchor_nu, rtu.anchor_omega, rtu.anchor_inject)
            error_re = rtu.z_re.flatten(0, 1) + delta_re - exact_re.flatten(0, 1)
            error_im = rtu.z_im.flatten(0, 1) + delta_im - exact_im.flatten(0, 1)
            named[f"rtu/{label}_linearization_error"] = (
                torch.sqrt((error_re.square() + error_im.square()).sum(-1).mean()) / scale)
    return named


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.history not in {"rtrl", "onestep", "frozen", "off"} or args.epoch_state not in {"linearized", "refreshed"}:
        raise ValueError("invalid recurrent credit mode")
    if args.history == "frozen" and args.epoch_state != "linearized":
        raise ValueError("a frozen cell's state never changes during the update: re-scanning it is a no-op")
    if args.recurrent_heads not in HEADS:
        raise ValueError("invalid recurrent heads")
    if args.forward_velocity and not args.mask_velocities:
        raise ValueError("forward velocity fills a masked slot")
    if args.forward_velocity and args.history != "off":
        raise ValueError("forward velocity is a memoryless oracle: a recurrent unit would read it, so history must be off")
    if args.forward_velocity_heads not in HEADS:
        raise ValueError("invalid forward velocity heads")
    if args.forward_velocity_heads != "both" and not args.forward_velocity:
        raise ValueError("forward velocity heads need --forward-velocity")
    if args.position_differences and not args.mask_velocities:
        raise ValueError("position differences replace masked velocities")
    if args.readout_target not in {"forward", "backward"}:
        raise ValueError("invalid readout target")
    if args.readout_target != "forward" and args.memory_readout != "predictive":
        raise ValueError("only a predictive readout has a target")
    if args.readout_fit_iterations < 0:
        raise ValueError("readout fit iterations cannot be negative")
    if args.readout_fit_iterations and args.memory_readout != "predictive":
        raise ValueError("only a predictive readout is fitted")
    if args.memory_readout not in {"fused", "predictive"}:
        raise ValueError("invalid memory readout")
    if args.readout_observed:
        if args.memory_readout != "predictive":
            raise ValueError("the observed readout extends the predictive readout: it requires --memory-readout predictive")
        if not args.memory:
            raise ValueError("the observed readout's previous positions follow the host's environment-continuity "
                             "flags, which only memory provides: it cannot run with --no-memory")
    if args.memory_readout == "predictive":
        if not args.mask_velocities:
            raise ValueError("the predictive readout writes into the masked velocity slots: it requires --mask-velocities")
        if args.position_differences:
            raise ValueError("the predictive readout and position differences would share the velocity slots")
        if args.history == "off":
            raise ValueError("the predictive readout reads a recurrent unit: history cannot be off")
    if args.probe_interval < 0:
        raise ValueError("probe interval cannot be negative")
    if args.history != "off" and args.num_steps < 2:
        raise ValueError("the recurrent trace scan needs at least two steps")
    if args.history != "off" and args.num_minibatches != 1:
        raise ValueError("stored per-transition traces are consumed in rollout order: use one minibatch")
    if args.save_model and args.mask_velocities:
        raise ValueError("the stock evaluator observes unmasked velocities")
    if not args.memory and args.history == "off":
        raise ValueError("cutting recurrent links needs a recurrent unit")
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
        predictive = args.memory_readout == "predictive"
        rtu_labels = tuple(label for label in ("actor", "critic") if getattr(agent, label).rtu is not None)
        position_dims = POSITION_DIMS[args.env_id] if args.mask_velocities else None
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        optimizer = optim.Adam((p for p in agent.parameters() if p.requires_grad),
                               lr=args.learning_rate, eps=1e-5, fused=True)
        # Each recurrent unit has its own clip budget, as actor and critic already do: trace credit
        # grows with memory length and must not rescale the trunk's direct gradient.
        clip_groups = tuple(group for group in (
            agent.actor.trunk_parameters(), agent.critic.trunk_parameters(),
            agent.actor.recurrent_parameters(), agent.critic.recurrent_parameters(),
        ) if group)
        rtu_slots = {} if args.history == "frozen" else {label: 2 + slot for slot, label in enumerate(rtu_labels)}
        value_model = agent.get_value
        observed = args.readout_observed

        def value_step(observations, previous_re, previous_im, live, previous=None):
            return agent.critic.forward_step(observations, previous_re, previous_im, live, previous)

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

        velocity_mask = None
        if position_dims is not None:
            velocity_mask = VelocityMask(position_dims, args.position_differences,
                                         VectorObsNorm(args.num_envs, (1,)) if args.forward_velocity else None)
        probing = (recurrent or args.forward_velocity) and velocity_mask is not None and args.probe_interval > 0
        actor_blind_slot = 2 * position_dims if agent.actor_input_gate is not None else None
        velocities = np.empty((args.num_steps, args.num_envs, obs_shape[0] - (position_dims or 0)), dtype=np.float32)

        def mask(observations):
            return observations if velocity_mask is None else velocity_mask(observations)

        def act(observations):
            if actor_blind_slot is not None:
                # Stored observations keep the slot for the critic; the host acts on the actor's own view.
                observations = observations.copy()
                observations[:, actor_blind_slot] = 0.0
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
                        velocity_mask.step(next_obs_np, transition_obs, done_step,
                                           forward_velocities(infos, done_step) if args.forward_velocity else None)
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
            if recurrent or probing:
                with timer.span("traces"), torch.no_grad():
                    # Link t-1 -> t is cut when the environment ended at t-1.
                    ended = torch.maximum(batch.terminations, batch.truncations)
                    previous_ended = torch.as_tensor(last_done, dtype=ended.dtype, device=device)
                    live = link_flags(previous_ended, ended, args.memory)
                    # The readout's targets follow the environment, not the memory ablation's cut links.
                    continuing = link_flags(previous_ended, ended, True) if predictive else None
                    last_done = np.array(ended[-1].cpu().numpy(), dtype=bool)
            if recurrent:
                with timer.span("traces"), torch.no_grad():
                    states["actor"], states["critic"] = (
                        (getattr(agent, label).rtu.track(batch.fields["observations"], live, *states[label])
                         if label in rtu_labels else None) for label in ("actor", "critic"))
                    if observed:
                        # In place, before any forward, so compiled graphs read this rollout's previous positions.
                        for label in rtu_labels:
                            getattr(agent, label).rtu.track_previous(
                                batch.fields["observations"][..., :position_dims], continuing)
            with timer.span("gae"), torch.no_grad():
                b_values, b_logprobs = rollout_statistics(b_obs, b_native)
                values = b_values.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)
                if "critic" in rtu_labels:
                    tail_continuing = torch.as_tensor(1.0 - last_done.astype(np.float32), device=device)[:, None]
                    tail_live = tail_continuing * float(args.memory)
                    # The tail's previous frame is the rollout's last stored one; a final observation's is its own step's.
                    tail_previous = tail_continuing * agent.critic.rtu.carry_positions if observed else None
                    tail_value = value_step(next_obs, *states["critic"], tail_live, tail_previous).flatten()
                    truncation_values = torch.zeros_like(values)
                    final_obs, slots = bootstraps.entries(device)
                    if slots.numel():
                        slot_previous = (batch.fields["observations"][..., :position_dims].flatten(0, 1)[slots]
                                         if observed else None)
                        truncation_values.view(-1).index_copy_(0, slots, value_step(
                            final_obs, agent.critic.rtu.z_re.flatten(0, 1)[slots],
                            agent.critic.rtu.z_im.flatten(0, 1)[slots],
                            torch.full((slots.numel(), 1), float(args.memory), device=device), slot_previous).flatten())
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
                                           torch.as_tensor(velocities, device=device), position_dims, live,
                                           forward_slot=args.forward_velocity)
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    # Traces line up with the rollout, so recurrent runs consume it in order.
                    minibatches = (None,) if recurrent else device_minibatches(
                        args.batch_size, args.minibatch_size, device, shuffle_generator)
                    for indices in minibatches:
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        if recurrent:
                            loss, metrics = loss_model(b_obs, b_native, b_logprobs, b_advantages, b_returns, b_values)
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

            readout = {}
            if predictive and (not args.readout_fit_iterations or iteration <= args.readout_fit_iterations):
                # After the update, so this rollout's old log-probabilities stay those of the readout it acted on.
                with timer.span("readout"):
                    readout = {f"rtu/{label}_readout_r2": fit_predictive_readout(
                        getattr(agent, label).rtu, batch.fields["observations"], continuing, position_dims,
                        target=args.readout_target) for label in rtu_labels}
            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0], "losses/value_loss": last[1],
                "losses/entropy": last[2], "losses/old_approx_kl": last[3],
                "losses/approx_kl": last[4], "losses/clipfrac": update_metrics[:updates, 5].mean(),
                "losses/explained_variance": explained_variance(b_values, b_returns),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                **(recurrent_metrics(agent, grad_norms[:updates], b_obs, rtu_labels, rtu_slots) if recurrent else {}),
                **readout,
                **probe,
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
