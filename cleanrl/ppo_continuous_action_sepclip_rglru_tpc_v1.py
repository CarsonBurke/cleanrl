# Sepclip RG-LRU tPC v1: the paper's own cell (arXiv 2602.18131v2, Eq. 20-24, C.1, C.2) in the sepclip residual
# trunk, so exact RTRL and tPC compare on one architecture. The cell reads the normalized observation, not the
# trunk: W_in, b_in and the gates are its only input path, so the element-wise traces (Eq. 27) cover every
# parameter that shapes z and no reverse pass through time exists. Zero state at resets, as in the paper's
# non-nanodrone models. `--credit pc --pc-iterations 2 --pc-momentum 0.9` is the paper's K, beta, alpha; `--credit bp` is
# the matched exact-RTRL control; `--history onestep` is plain tPC or spatial BP. Hypothesis: PC adds inference cost
# to the same traces, so it can match BP's returns but not beat its wall time unless inference is cheaper than the pass.
# Inference energies have unit weights, not the paper's 1/H, 1/R, 1/C, which would freeze learning under Adam's eps.
# Finite-K inference is not the BP limit on this skip topology: h moves first, so b's error carries J times that move.
import os
import random
import subprocess
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace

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

    # Recurrent credit. `off` is the control, bit for bit.
    history: str = "rtrl"
    """rtrl: exact influence traces; onestep: one-step credit; off: no recurrent branch"""
    cell_units: int = 32
    """real recurrent units; W traces take units x observation width per transition, three times"""
    cell_c: float = 1.0
    """the paper's fixed decay scale c"""
    memory: bool = True
    """False cuts every recurrent link: the same branch and budgets as a feedforward function of x_t"""
    credit: str = "pc"
    """parameter credit: pc (predictive-coding inference) or bp (reverse pass, as v2)"""
    pc_iterations: int = 2
    """inference steps; two reach z and h, the deepest nodes here (output, r, z and output, b, h)"""
    pc_step: float = 1.0
    """inference step size"""
    pc_momentum: float = 0.9
    """inference momentum"""
    pc_nudge: float = 1e-2
    """output loss weight in the free energy; small is the BP limit"""
    pc_fixed_prediction: bool = False
    """hold predictions and derivatives at feedforward values during inference (Proposition 1)"""
    parity_shadow: bool = False
    """replay the other credit rule's graph at every update from the same state, logging applied-update differences; never changes the trajectory"""
    pc_audit_interval: int = 16
    """iterations between BP-gradient cosine audits; 0 disables them"""
    recurrent_heads: str = "both"
    """which networks get a recurrent branch: both, critic or actor"""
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


def link_flags(previous_ended, ended, memory):
    """(T, N) flags for link t-1 -> t, cut when the environment ended at t-1 or memory is disabled."""
    live = 1.0 - torch.cat((previous_ended[None], ended[:-1]))
    return live if memory else torch.zeros_like(live)


def doubling_factors(step_factor):
    """Doubling products of the (T, N, H) factors f_t = live_t a_t: entry k at t covers f_{t-2^k+1}..f_t."""
    factors = [step_factor]
    while (shift := 1 << (len(factors) - 1)) * 2 < step_factor.shape[0]:
        last = factors[-1]
        factors.append(torch.cat((last[:shift], last[shift:] * last[:-shift])))
    return factors


def causal_scan(injection, factors):
    """Solve y_t = f_t y_{t-1} + injection_t with no Python time loop; trailing dimensions broadcast."""
    extra = injection.dim() - 3
    for k, factor in enumerate(factors):
        shift = 1 << k
        moved = factor[shift:].view(*factor[shift:].shape, *(1,) * extra) * injection[:-shift]
        injection = torch.cat((injection[:shift], injection[shift:] + moved))
    return injection


class RGLRU(nn.Module):
    """z_t = a_t z_{t-1} + gamma_t g_t p_t (Eq. 24, C.2) with exact influence stored per transition.

    Element-wise, so each trace has one hidden axis (Eq. 27). Parameters take credit through a
    zero-valued phantom M*(theta - anchor), which is first order in the rollout's anchor parameters.
    """

    TRACED = ("Lambda", "b_a", "b_z", "b_in")
    TRACED_W = ("W_a", "W_z", "W_in")

    def __init__(self, input_dim, units, output_width, num_steps, num_envs, *, history, c):
        super().__init__()
        self.units, self.input_dim, self.history, self.c = units, input_dim, history, c
        self.Lambda = nn.Parameter(torch.linspace(2.0, 7.0, units))
        self.W_a = nn.Parameter(0.1 * torch.randn(units, input_dim))
        self.b_a = nn.Parameter(torch.zeros(units))
        self.W_z = nn.Parameter(0.1 * torch.randn(units, input_dim))
        self.b_z = nn.Parameter(torch.zeros(units))
        self.W_in = nn.Parameter(torch.randn(units, input_dim) / np.sqrt(input_dim))
        self.b_in = nn.Parameter(torch.zeros(units))
        self.readout = nn.Sequential(init_situglu_branch(SiTUGLUBranch(units, output_width)))
        self.gate = nn.Parameter(torch.zeros(()))

        # Non-trainable Parameters are static CUDA-graph inputs: traces are not re-copied per step.
        def store(*shape):
            return nn.Parameter(torch.zeros(shape), requires_grad=False)

        T, N, n, d = num_steps, num_envs, units, input_dim
        self.z = store(T, N, n)
        for name in self.TRACED:
            setattr(self, f"anchor_{name}", store(n))
            setattr(self, f"trace_{name}", store(T, N, n))
            setattr(self, f"carry_{name}", store(N, n))
        for name in self.TRACED_W:
            setattr(self, f"anchor_{name}", store(n, d))
            setattr(self, f"trace_{name}", store(T, N, n, d))
            setattr(self, f"carry_{name}", store(N, n, d))

    def terms(self, u):
        """Eq. 20-23 and C.1 for inputs of shape (..., input_dim)."""
        g_a = torch.sigmoid(u @ self.W_a.T + self.b_a)
        g_z = torch.sigmoid(u @ self.W_z.T + self.b_z)
        log_a = self.c * g_a * F.logsigmoid(self.Lambda)
        return g_a, g_z, log_a.exp(), torch.sqrt(-torch.expm1(2.0 * log_a)), u @ self.W_in.T + self.b_in

    def read(self, z):
        return F.normalize(self.readout(np.sqrt(self.units) * F.normalize(z, p=2, dim=-1)), p=2, dim=-1)

    def advance(self, u, previous, live):
        """One recurrence step from a behavior state; used for bootstrap values."""
        _, g_z, a, gamma, p = self.terms(u)
        return a * live * previous + gamma * g_z * p

    def scan_state(self, u, live, start):
        """z over a (T, N, I) rollout under the current parameters, with the terms that produced it."""
        terms = self.terms(u)
        _, g_z, a, gamma, p = terms
        factor = live[..., None] * a
        injection = gamma * g_z * p
        factors = doubling_factors(factor)
        return causal_scan(torch.cat(((injection[0] + factor[0] * start)[None], injection[1:])), factors), factors, terms

    @torch.no_grad()
    def track(self, u, live, start):
        """Build z and its influence traces for a (T, N, I) rollout under frozen parameters."""
        z, factors, (g_a, g_z, a, gamma, p) = self.scan_state(u, live, start)
        previous = live[..., None] * torch.cat((start[None], z[:-1]))
        d_log_a = a * previous - a.square() / gamma * g_z * p
        log_sigma = F.logsigmoid(self.Lambda)
        d_b_a = d_log_a * self.c * log_sigma * g_a * (1.0 - g_a)
        d_b_z = gamma * p * g_z * (1.0 - g_z)
        d_b_in = gamma * g_z
        immediate = {
            "Lambda": d_log_a * self.c * g_a * torch.sigmoid(-self.Lambda),
            "b_a": d_b_a, "b_z": d_b_z, "b_in": d_b_in,
            "W_a": d_b_a[..., None] * u[..., None, :],
            "W_z": d_b_z[..., None] * u[..., None, :],
            "W_in": d_b_in[..., None] * u[..., None, :],
        }
        for name, trace in immediate.items():
            carry = getattr(self, f"carry_{name}")
            if self.history == "rtrl":
                first = factors[0][0].view(*factors[0][0].shape, *(1,) * (trace.dim() - 3))
                trace = causal_scan(torch.cat(((trace[0] + first * carry)[None], trace[1:])), factors)
            getattr(self, f"anchor_{name}").copy_(getattr(self, name))
            getattr(self, f"trace_{name}").copy_(trace)
            carry.copy_(trace[-1])
        self.z.copy_(z)
        return z[-1]

    def rollout_state(self):
        """z for every stored transition, carrying forward credit by autograd."""
        z = self.z.flatten(0, 1)
        for name in self.TRACED:
            z = z + getattr(self, f"trace_{name}").flatten(0, 1) * (getattr(self, name) - getattr(self, f"anchor_{name}"))
        for name in self.TRACED_W:
            z = z + (getattr(self, f"trace_{name}").flatten(0, 1)
                     * (getattr(self, name) - getattr(self, f"anchor_{name}"))).sum(-1)
        return z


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
        self.cell = None

    def branch(self, h):
        return F.normalize(self.second(8.0 * h), p=2, dim=-1)

    def combine(self, h, branch, recurrent=None):
        direction = h + branch if recurrent is None else h + branch + self.cell.gate * recurrent
        return self.readout_gain * self.head(8.0 * F.normalize(direction, p=2, dim=-1))

    def _output(self, h, recurrent=None):
        return self.combine(h, self.branch(h), recurrent)

    def forward(self, x):
        h = F.normalize(self.first(x), p=2, dim=-1)
        if self.cell is None:
            return self._output(h)
        return self._output(h, self.cell.read(self.cell.rollout_state()))

    def forward_step(self, x, previous, live):
        h = F.normalize(self.first(x), p=2, dim=-1)
        return self._output(h, self.cell.read(self.cell.advance(x, previous, live)))

    def hidden(self, x):
        return F.normalize(self.first(x), p=2, dim=-1)

    def trunk_parameters(self):
        return tuple(p for name, p in self.named_parameters() if p.requires_grad and not name.startswith("cell."))

    def recurrent_parameters(self):
        return () if self.cell is None else tuple(
            p for p in self.cell.parameters() if p.requires_grad and p is not self.cell.gate)


class ResidualHostMirror:
    """Compose fused FP32 stage mirrors without changing shared implementations.

    Stage outputs are permanent buffers; copy the first before calling the
    second, and add into our own permanent buffer before evaluating the head.
    """

    def __init__(self, actor, num_envs):
        self.first = make_host_mirror(actor.first, num_envs)
        self.second = make_host_mirror(actor.second, num_envs)
        self.head = make_host_mirror(actor.head, num_envs)
        self.cell = actor.cell
        if self.cell is not None:
            n, d = self.cell.units, self.cell.input_dim
            self.readout = make_host_mirror(self.cell.readout, num_envs)
            # The native step reads the mirror's output by address, so it must be a permanent kernel buffer.
            if not self.readout.fused:
                raise RuntimeError(f"RG-LRU host path requires a fused mirror: {self.readout.fallback_reason}")
            self.units, self.rows = n, num_envs
            self.kernel = _kernel_library()
            self.state_scale = float(np.sqrt(n))
            self.z = np.zeros((num_envs, n), dtype=np.float32)
            self.state = np.empty_like(self.z)
            self.recurrent = np.empty((num_envs, 64), dtype=np.float32)
            self.live = np.ones((num_envs, 1), dtype=np.float32)
            self.g_a, self.g_z, self.a, self.gamma, self.p = (np.empty_like(self.z) for _ in range(5))
            self.W_a, self.W_z, self.W_in = (np.empty((d, n), dtype=np.float32) for _ in range(3))
            self.b_a, self.b_z, self.b_in, self.log_sigma = (np.empty(n, dtype=np.float32) for _ in range(4))
            self.z_address, self.state_address = self.z.ctypes.data, self.state.ctypes.data
            self.recurrent_address = self.recurrent.ctypes.data
            self.gate = np.float32(0.0)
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
        if self.cell is not None:
            self.readout.refresh()
            cell = self.cell
            for target, source in ((self.W_a, cell.W_a.T), (self.W_z, cell.W_z.T), (self.W_in, cell.W_in.T),
                                   (self.b_a, cell.b_a), (self.b_z, cell.b_z), (self.b_in, cell.b_in),
                                   (self.log_sigma, cell.c * F.logsigmoid(cell.Lambda))):
                np.copyto(target, source.detach().cpu().numpy())
            self.gate = np.float32(cell.gate.item())

    def observe_done(self, done):
        """Environments that just ended start their next step from z = 0."""
        if self.cell is not None:
            np.subtract(np.float32(1.0), done[:, None], out=self.live, casting="unsafe")

    def reset_state(self):
        if self.cell is not None:
            self.z.fill(0.0)
            self.live.fill(1.0)

    def _recurrent(self, observations):
        np.matmul(observations, self.W_a, out=self.g_a)
        np.add(self.g_a, self.b_a, out=self.g_a)
        np.negative(self.g_a, out=self.g_a)
        np.exp(self.g_a, out=self.g_a)
        np.add(self.g_a, np.float32(1.0), out=self.g_a)
        np.divide(np.float32(1.0), self.g_a, out=self.g_a)
        np.matmul(observations, self.W_z, out=self.g_z)
        np.add(self.g_z, self.b_z, out=self.g_z)
        np.negative(self.g_z, out=self.g_z)
        np.exp(self.g_z, out=self.g_z)
        np.add(self.g_z, np.float32(1.0), out=self.g_z)
        np.divide(np.float32(1.0), self.g_z, out=self.g_z)
        np.multiply(self.g_a, self.log_sigma, out=self.a)  # log a
        np.multiply(self.a, np.float32(2.0), out=self.gamma)
        np.expm1(self.gamma, out=self.gamma)
        np.negative(self.gamma, out=self.gamma)
        np.sqrt(self.gamma, out=self.gamma)
        np.exp(self.a, out=self.a)
        np.matmul(observations, self.W_in, out=self.p)
        np.add(self.p, self.b_in, out=self.p)
        np.multiply(self.gamma, self.g_z, out=self.gamma)
        np.multiply(self.gamma, self.p, out=self.gamma)
        np.multiply(self.z, self.live, out=self.z)
        np.multiply(self.z, self.a, out=self.z)
        np.add(self.z, self.gamma, out=self.z)
        kernel, rows, n = self.kernel, self.rows, self.units
        kernel.cleanrl_unit_scale(self.state_address, self.z_address, self.state_scale, rows, n)
        kernel.cleanrl_unit_scale(self.recurrent_address, self.readout(self.state).ctypes.data, 1.0, rows, 64)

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
        if self.cell is not None:
            self._recurrent(observations)
        np.multiply(self.hidden, np.float32(8.0), out=self.branch)
        np.copyto(self.branch, self.second(self.branch))
        self._normalize(self.branch)
        np.add(self.hidden, self.branch, out=self.hidden)
        if self.cell is not None:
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
                trunk.cell = RGLRU(observation_dim, args.cell_units, 64, args.num_steps, args.num_envs,
                                  history=args.history, c=args.cell_c)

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
            if trunk.cell is not None:
                branch = trunk.cell.readout[0]
                for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                    weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))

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


def policy_energy(agent, output, native_actions, old_logprobs, advantages, args):
    """Per-sample clipped policy objective and entropy, as a function of the actor's output."""
    alpha, beta = (F.softplus(output) + 1.0).chunk(2, dim=-1)
    distribution = Beta(alpha, beta, validate_args=False)
    newlogprob = (distribution.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    if args.norm_adv:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    objective = torch.max(-advantages * ratio,
                          -advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef_upper))
    return objective - args.ent_coef * entropy, objective, entropy, logratio, ratio


def value_energy(output, returns, old_values, args):
    """Per-sample value loss, weighted, as a function of the critic's output."""
    newvalue = output.view(-1)
    if args.clip_vloss:
        clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        loss = 0.5 * torch.max((newvalue - returns) ** 2, (clipped - returns) ** 2)
    else:
        loss = 0.5 * (newvalue - returns) ** 2
    return args.vf_coef * loss, loss


def fixed_prediction_inference(trunk, h0, b0, z0, r0, energy, args):
    """Proposition 1's inference: predictions and their derivatives stay at the feedforward values.

    The loss gradient and every Jacobian are taken once at the feedforward point, so the iteration is
    linear and triangular: it reaches BP's adjoints exactly at any nudge, given enough steps.
    """
    cell = trunk.cell
    with torch.enable_grad():
        h_leaf, b_leaf = h0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        branch_out = trunk.branch(h_leaf)
        outputs = [h_leaf, b_leaf]
        if cell is not None:
            z_leaf, r_leaf = z0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
            read_out = cell.read(z_leaf)
            outputs.append(r_leaf)
        loss_grads = torch.autograd.grad(
            energy(trunk.combine(h_leaf, b_leaf, r_leaf if cell is not None else None))[0].sum(), outputs)

    def pull(output, leaf, cotangent):
        return torch.autograd.grad(output, leaf, grad_outputs=cotangent, retain_graph=True)[0]

    base = [h0, b0] if cell is None else [h0, b0, z0, r0]
    latents = [origin.clone() for origin in base]
    velocity = [torch.zeros_like(latent) for latent in latents]
    for _ in range(args.pc_iterations):
        errors = [latent - origin for latent, origin in zip(latents, base)]
        with torch.enable_grad():
            grads = [errors[0] + args.pc_nudge * loss_grads[0] - pull(branch_out, h_leaf, errors[1]),
                     errors[1] + args.pc_nudge * loss_grads[1]]
            if cell is not None:
                grads += [errors[2] - pull(read_out, z_leaf, errors[3]), errors[3] + args.pc_nudge * loss_grads[2]]
        velocity = [args.pc_momentum * v + g for v, g in zip(velocity, grads)]
        latents = [latent - args.pc_step * v for latent, v in zip(latents, velocity)]
    return latents


def pc_surrogate(trunk, observations, energy, args):
    """Infer one trunk's latents, then build the local-error surrogate at the feedforward values.

    Latents: h (first stage), b (residual branch) and, with a recurrent unit, z and its readout r.
    Backward on the result reaches each parameter only through its own node's prediction.
    """
    cell = trunk.cell
    with torch.no_grad():
        h0 = trunk.hidden(observations)
        b0 = trunk.branch(h0)
        z0 = r0 = None
        if cell is not None:
            z0 = cell.rollout_state()
            r0 = cell.read(z0)
    if args.pc_fixed_prediction:
        latents = fixed_prediction_inference(trunk, h0, b0, z0, r0, energy, args)
    else:
        latents = [h0.clone(), b0.clone()] if cell is None else [h0.clone(), b0.clone(), z0.clone(), r0.clone()]
        velocity = [torch.zeros_like(latent) for latent in latents]
        for _ in range(args.pc_iterations):
            latents = [latent.detach().requires_grad_(True) for latent in latents]
            with torch.enable_grad():
                h, b = latents[:2]
                free = 0.5 * (h - h0).square().sum() + 0.5 * (b - trunk.branch(h)).square().sum()
                recurrent = None
                if cell is not None:
                    z, recurrent = latents[2:]
                    free = free + 0.5 * (z - z0).square().sum() + 0.5 * (recurrent - cell.read(z)).square().sum()
                free = free + args.pc_nudge * energy(trunk.combine(h, b, recurrent))[0].sum()
                grads = torch.autograd.grad(free, latents)
            with torch.no_grad():
                velocity = [args.pc_momentum * v + g for v, g in zip(velocity, grads)]
                latents = [latent - args.pc_step * v for latent, v in zip(latents, velocity)]

    def local(target, prediction):
        return 0.5 * (target.detach() - prediction).square().sum(-1)

    errors = local(latents[0], trunk.hidden(observations)) + local(latents[1], trunk.branch(h0))
    if cell is not None:
        errors = errors + local(latents[2], cell.rollout_state()) + local(latents[3], cell.read(z0))
    total, *terms = energy(trunk.combine(h0, b0, r0))
    return errors.mean() / args.pc_nudge + total.mean(), terms


def pc_loss(agent, observations, native_actions, old_logprobs, advantages, returns, old_values, args):
    """Sum of both trunks' surrogates and the same metrics as `ppo_loss`, from forward-update outputs."""
    actor_loss, (objective, entropy, logratio, ratio) = pc_surrogate(
        agent.actor, observations,
        lambda output: policy_energy(agent, output, native_actions, old_logprobs, advantages, args), args)
    critic_loss, (v_loss,) = pc_surrogate(
        agent.critic, observations, lambda output: value_energy(output, returns, old_values, args), args)
    with torch.no_grad():
        metrics = torch.stack((objective.mean(), v_loss.mean(), entropy.mean(), (-logratio).mean(),
                               ((ratio - 1) - logratio).mean(),
                               ((ratio < 1 - args.clip_coef) | (ratio > 1 + args.clip_coef_upper)).float().mean()))
    return actor_loss + critic_loss, metrics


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


class ParityShadow:
    """Every-update comparison of the applied rule against the other rule from identical parameters and Adam state.

    The driver's graph then runs as usual, so the trajectory is the solo run's; `drift` accumulates the update
    difference to separate a systematic bias, which grows like the travel, from rounding, which does not.
    """

    def __init__(self, trainable, names, groups, optimizer, args):
        self.trainable, self.names, self.groups, self.optimizer, self.args = trainable, names, groups, optimizer, args
        self.drift = [torch.zeros_like(p) for p in trainable]
        self.travel = [torch.zeros_like(p) for p in trainable]
        self.rows = []

    def capture(self):
        self.gradients = [p.grad.clone() for p in self.trainable]

    def adam_delta(self, parameter, gradient):
        """The fused Adam step that `gradient` would take, from the parameter's current state."""
        state = self.optimizer.state.get(parameter)
        beta1, beta2 = self.optimizer.param_groups[0]["betas"]
        lr, eps = self.optimizer.param_groups[0]["lr"], self.optimizer.param_groups[0]["eps"]
        step = (0 if not state else float(state["step"])) + 1
        m1 = (beta1 * state["exp_avg"] if state else 0) + (1 - beta1) * gradient
        m2 = (beta2 * state["exp_avg_sq"] if state else 0) + (1 - beta2) * gradient.square()
        return -lr * (m1 / (1 - beta1 ** step)) / ((m2 / (1 - beta2 ** step)).sqrt() + eps)

    @torch.no_grad()
    def compare(self):
        """Before clipping and stepping: clip both sets by group, then compare gradients and would-be steps."""
        index = {id(p): i for i, p in enumerate(self.trainable)}
        worst_grad, worst_step, worst_name, clip_gap, clips = 0.0, 0.0, "", 0.0, 0
        for group in self.groups:
            driver = [p.grad for p in group]
            shadow = [self.gradients[index[id(p)]] for p in group]
            driver_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in driver]))
            shadow_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in shadow]))
            clip_gap = max(clip_gap, (abs(driver_norm - shadow_norm) / (shadow_norm + 1e-30)).item())
            clips += int(driver_norm > self.args.max_grad_norm) != int(shadow_norm > self.args.max_grad_norm)
            driver_scale = (self.args.max_grad_norm / (driver_norm + 1e-6)).clamp_max(1.0)
            shadow_scale = (self.args.max_grad_norm / (shadow_norm + 1e-6)).clamp_max(1.0)
            for parameter, a, b in zip(group, driver, shadow):
                a, b = a * driver_scale, b * shadow_scale
                i = index[id(parameter)]
                step_a, step_b = self.adam_delta(parameter, a), self.adam_delta(parameter, b)
                self.drift[i].add_(step_a - step_b)
                self.travel[i].add_(step_a)
                if torch.linalg.vector_norm(a) > 0 or torch.linalg.vector_norm(b) > 0:
                    gap = (torch.linalg.vector_norm(a - b) / (torch.linalg.vector_norm(b) + 1e-30)).item()
                    step_gap = (torch.linalg.vector_norm(step_a - step_b) / (torch.linalg.vector_norm(step_b) + 1e-30)).item()
                    if step_gap > worst_step:
                        worst_step, worst_name = step_gap, self.names[i]
                    worst_grad = max(worst_grad, gap)
        self.rows.append((worst_grad, worst_step, clip_gap, clips, worst_name))

    def flush(self, writer, global_step):
        grads, steps, gaps, clips, names = zip(*self.rows)
        drift = torch.linalg.vector_norm(torch.cat([d.flatten() for d in self.drift]))
        travel = torch.linalg.vector_norm(torch.cat([t.flatten() for t in self.travel]))
        writer.add_scalar("parity/worst_param_grad_gap", max(grads), global_step)
        writer.add_scalar("parity/worst_param_step_gap", max(steps), global_step)
        writer.add_scalar("parity/median_param_step_gap", float(np.median(steps)), global_step)
        writer.add_scalar("parity/clip_norm_gap", max(gaps), global_step)
        writer.add_scalar("parity/clip_branch_flips", sum(clips), global_step)
        writer.add_scalar("parity/accumulated_drift_over_travel", (drift / (travel + 1e-30)).item(), global_step)
        print(f"parity step={global_step} worst_grad={max(grads):.3e} worst_step={max(steps):.3e} "
              f"name={names[int(np.argmax(steps))]} clip_flips={sum(clips)} "
              f"drift/travel={(drift / (travel + 1e-30)).item():.3e}", flush=True)
        self.rows = []


def driver_memory_mib():
    """This process's whole GPU footprint from the driver, not the allocator's view."""
    table = subprocess.run(("nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"),
                           capture_output=True, text=True, check=True).stdout
    return next((float(line.split(",")[1]) for line in table.splitlines() if int(line.split(",")[0]) == os.getpid()), 0.0)


def audit_blocks(trunk):
    """Parameter blocks read separately, since a global cosine can hide one block's failure."""
    blocks = {"first": tuple(trunk.first.parameters()), "second": tuple(trunk.second.parameters()),
              "head": (*trunk.head.parameters(), trunk.readout_gain)}
    cell = trunk.cell
    if cell is not None:
        blocks.update(readout=tuple(cell.readout.parameters()), gate=(cell.gate,), decay_scale=(cell.Lambda,),
                      decay_gate=(cell.W_a, cell.b_a), input_gate=(cell.W_z, cell.b_z), input=(cell.W_in, cell.b_in))
    return blocks


def pc_audit(agent, trainable, inputs, args):
    """Paper appendix E per block: raw cosine and norm ratio of the current PC gradients to the reverse pass."""
    loss, _ = ppo_loss(agent, *inputs, args)
    reference = dict(zip(trainable, torch.autograd.grad(loss, trainable, allow_unused=True)))
    readouts = {}
    for label in ("actor", "critic"):
        for block, parameters in audit_blocks(getattr(agent, label)).items():
            pc = torch.cat([p.grad.flatten() for p in parameters])
            bp = torch.cat([reference[p].flatten() if reference[p] is not None else torch.zeros_like(p).flatten()
                            for p in parameters])
            readouts[f"pc/cos_bp_{label}_{block}"] = F.cosine_similarity(pc, bp, dim=0, eps=1e-30)
            readouts[f"pc/norm_ratio_{label}_{block}"] = (
                torch.linalg.vector_norm(pc) / (torch.linalg.vector_norm(bp) + 1e-30))
    return readouts


@torch.no_grad()
def recurrent_metrics(agent, grad_norms, u, live, starts, cell_slots):
    """Gate, memory, trace and staleness telemetry; gathered with the other learner metrics."""
    named = {f"grad/{label}_cell_preclip_norm": grad_norms[:, slot].mean() for label, slot in cell_slots.items()}
    for label in cell_slots:
        trunk = getattr(agent, label)
        cell = trunk.cell
        observations = u.flatten(0, 1)
        h = trunk.hidden(observations)
        base = h + trunk.branch(h)
        branch = cell.gate * cell.read(cell.z.flatten(0, 1))
        exact, _, (_, _, a, _, _) = cell.scan_state(u, live, starts[label])
        linear = cell.rollout_state()
        scale = exact.square().sum(-1).mean().sqrt().clamp_min(1e-12)
        memory = 1.0 / (1.0 - a).clamp_min(1e-6)
        named.update({
            f"rglru/{label}_branch_share": (branch.norm(dim=-1) / (base + branch).norm(dim=-1).clamp_min(1e-12)).mean(),
            f"rglru/{label}_gate": cell.gate,
            f"rglru/{label}_memory_p50": memory.median(),
            f"rglru/{label}_memory_max": memory.max(),
            f"rglru/{label}_state_norm": scale,
            f"rglru/{label}_state_shift": (cell.z - exact).square().sum(-1).mean().sqrt() / scale,
            f"rglru/{label}_linearization_error": (linear - exact.flatten(0, 1)).square().sum(-1).mean().sqrt() / scale,
            f"rglru/{label}_trace_in_norm": cell.trace_W_in.square().sum((-2, -1)).mean().sqrt(),
            f"rglru/{label}_trace_lambda_norm": cell.trace_Lambda.square().sum(-1).mean().sqrt(),
        })
    return named


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.history not in {"rtrl", "onestep", "off"}:
        raise ValueError("invalid recurrent credit mode")
    if args.credit not in {"pc", "bp"} or args.pc_iterations <= 0 or args.pc_nudge <= 0 or args.pc_audit_interval < 0:
        raise ValueError("invalid credit settings")
    if args.credit == "pc" and args.num_minibatches != 1:
        raise ValueError("predictive-coding credit is defined on the full-batch update")
    if args.recurrent_heads not in HEADS:
        raise ValueError("invalid recurrent heads")
    if args.history != "off" and args.num_steps < 2:
        raise ValueError("the recurrent trace scan needs at least two steps")
    if args.history != "off" and args.num_minibatches != 1:
        raise ValueError("stored per-transition traces are consumed in rollout order: use one minibatch")
    if not args.memory and args.history == "off":
        raise ValueError("cutting recurrent links needs a recurrent branch")
    if args.history != "off" and args.save_model:
        raise ValueError("the stock evaluator is memoryless and cannot evaluate a recurrent policy")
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
        cell_labels = tuple(label for label in ("actor", "critic") if getattr(agent, label).cell is not None)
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
            *((getattr(agent, label).cell.gate,) for label in cell_labels),
        ) if group)
        cell_slots = {label: 2 + slot for slot, label in enumerate(cell_labels)}
        value_model = agent.get_value

        def value_step(observations, previous, live):
            return agent.critic.forward_step(observations, previous, live)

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
        pc_credit = args.credit == "pc"
        pc_inputs = None
        pc_metrics = torch.empty(6, device=device)
        trainable = tuple(p for p in agent.parameters() if p.requires_grad)

        # Every full-batch arm replays one captured graph, so a PC and BP cost pair compares credit, not compilers.
        credit_loss = pc_loss if pc_credit else ppo_loss
        captured = pc_credit or recurrent

        def pc_gradients():
            optimizer.zero_grad(set_to_none=False)
            surrogate, metrics = credit_loss(agent, *pc_inputs, args)
            surrogate.backward()
            pc_metrics.copy_(metrics)

        shadow = shadow_graph = None
        if args.parity_shadow:
            # The shadow is arm H from B and arm B from H, with its own metrics so the driver's stay untouched.
            shadow_args = replace(args, credit="pc", history=args.history, pc_fixed_prediction=True, pc_iterations=2,
                                  pc_momentum=0.0, pc_nudge=1.0)
            shadow_loss = (lambda *inputs: ppo_loss(*inputs, args)) if pc_credit else (
                lambda *inputs: pc_loss(*inputs, shadow_args))
            names = {id(p): name for name, p in agent.named_parameters()}
            shadow = ParityShadow(trainable, [names[id(p)] for p in trainable], clip_groups, optimizer, args)

            def shadow_gradients():
                optimizer.zero_grad(set_to_none=False)
                shadow_loss(agent, *pc_inputs)[0].backward()

        pc_graph = None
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
        grad_norms = torch.empty((max_updates, len(clip_groups)), device=device)
        last_done = np.zeros(args.num_envs, dtype=bool)
        cut_links = np.ones(args.num_envs, dtype=bool)
        states = {}
        starts = {}
        if recurrent:
            states = dict.fromkeys(("actor", "critic"), torch.zeros((args.num_envs, args.cell_units), device=device))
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
            host_actor.reset_state()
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
                    done_step = np.logical_or(terms, truncs)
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
                    b_inputs = b_obs.unflatten(0, rollout_shape)
                    starts = dict(states)
                    for label in cell_labels:
                        states[label] = getattr(agent, label).cell.track(b_inputs, live, states[label])
            with timer.span("gae"), torch.no_grad():
                b_values, b_logprobs = rollout_statistics(b_obs, b_native)
                values = b_values.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)
                if "critic" in cell_labels:
                    tail_live = torch.as_tensor(1.0 - last_done.astype(np.float32), device=device)[:, None] * float(args.memory)
                    tail_value = value_step(next_obs, states["critic"], tail_live).flatten()
                    truncation_values = torch.zeros_like(values)
                    final_obs, slots = bootstraps.entries(device)
                    if slots.numel():
                        truncation_values.view(-1).index_copy_(0, slots, value_step(
                            final_obs, agent.critic.cell.z.flatten(0, 1)[slots],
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
            updates = 0
            audit = {}
            with timer.span("update"):
                if captured and pc_inputs is None:
                    # Static full-batch inputs let one CUDA graph replay the nested autograd of inference.
                    pc_inputs = tuple(tensor.detach().clone() for tensor in (
                        b_obs, b_native, b_logprobs, b_advantages, b_returns, b_values))
                    for parameter in trainable:
                        parameter.grad = torch.zeros_like(parameter)
                    if args.compile:
                        for _ in range(3):
                            pc_gradients()
                        pc_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(pc_graph):
                            pc_gradients()
                        if shadow is not None:
                            shadow_graph = torch.cuda.CUDAGraph()
                            for _ in range(3):
                                shadow_gradients()
                            with torch.cuda.graph(shadow_graph):
                                shadow_gradients()
                if captured:
                    for target, source in zip(pc_inputs, (b_obs, b_native, b_logprobs, b_advantages, b_returns, b_values)):
                        target.copy_(source)
                for epoch in range(args.update_epochs):
                    # Traces line up with the rollout, so recurrent runs consume it in order.
                    minibatches = (None,) if recurrent else device_minibatches(
                        args.batch_size, args.minibatch_size, device, shuffle_generator)
                    for indices in minibatches:
                        if captured:
                            if shadow is not None:
                                shadow_graph.replay()
                                shadow.capture()
                            pc_graph.replay() if pc_graph is not None else pc_gradients()
                            if shadow is not None:
                                shadow.compare()
                            metrics = pc_metrics
                            # The last epoch, since parameters equal the anchor at the first and nothing can have drifted.
                            if (pc_credit and epoch == args.update_epochs - 1 and args.pc_audit_interval
                                    and (iteration - 1) % args.pc_audit_interval == 0):
                                audit = pc_audit(agent, trainable, pc_inputs, args)
                        else:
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

            if shadow is not None:
                shadow.flush(writer, global_step)
            last = update_metrics[updates - 1]
            with timer.span("telemetry"):
                telemetry = recurrent_metrics(agent, grad_norms[:updates], b_inputs, live, starts, cell_slots) if recurrent else {}
            logged = gather_metrics({
                "losses/policy_loss": last[0], "losses/value_loss": last[1],
                "losses/entropy": last[2], "losses/old_approx_kl": last[3],
                "losses/approx_kl": last[4], "losses/clipfrac": update_metrics[:updates, 5].mean(),
                "losses/explained_variance": explained_variance(b_values, b_returns),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                **telemetry,
                **audit,
            })
            if any(not np.isfinite(value) for name, value in logged.items()
                   if name != "losses/explained_variance"):
                raise FloatingPointError("nonfinite PPO learner metrics")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            now = time.perf_counter()
            if (iteration - 1) % 16 == 0:
                writer.add_scalar("memory/driver_mib", driver_memory_mib(), global_step)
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
