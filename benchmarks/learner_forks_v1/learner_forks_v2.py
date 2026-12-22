# Learner-time fork oracle v2: v1 with 'plausible long-term' candidates (wider spread, 2x critic
# epochs, lambda=1 / gamma=0.995 advantages, half actor lr) in place of random actor directions.
# v1 header: (HalfCheetah-v4, sepclip control + sin/cos pitch encoding).
#
# Question: is the right credit for an update u_i the one-step return change dJ (what policy
# gradient credits) or the learner-time advantage W(z_{i+1}) - W(z_i), W = J + R with R the
# improvement still to come? Ground truth, by brute force:
#   mode=train: the sepclip control (fisher_isometric_upper_v2 with its symmetric 0.2 clip
#     restored) on pitch-phase observations, with full-state checkpoints (actor, critic, Adam,
#     obs/reward normalizers, MuJoCo qpos/qvel/warmstart, episode counters, every RNG).
#   mode=fork: restore a checkpoint, collect rollout i, build ~12 candidate first updates
#     (u0, scaled u0, KL-matched random actor directions orthogonal to u0 that replace u0's
#     actor step, critic-only changes, null), then let
#     the unmodified learner continue H iterations from each. J = deterministic Beta-mean
#     return on a fixed 32-seed reset bank. Post-fork randomness is a common stream `stream`
#     shared by every candidate (all streams in one process); stream 0 continues the base run's own RNG (so u0/stream 0
#     reproduces the base run, which is checked against the later checkpoints).
# All candidates share the post-u0 Adam state: a candidate is a pure displacement of z.
import copy
import json
import math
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
from torch.distributions import Beta, kl_divergence
from torch.utils.tensorboard import SummaryWriter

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
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

PITCH_IDX = 1  # raw obs = qpos[1:] + qvel; index 1 is the unwrapped root pitch hinge
HERE = Path(__file__).resolve().parent


@dataclass
class Args:
    exp_name: str = "learner_forks_v2"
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
    clip_coef_upper: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"

    mode: str = "train"
    """train (base run + checkpoints) or fork (oracle candidates from one checkpoint)"""
    checkpoint_steps: str = "500000,1000000,2000000,4000000"
    checkpoint_dir: str = str(HERE / "checkpoints")
    stop_after_checkpoints: bool = True
    """train mode: stop once the last checkpoint and its fork-horizon fingerprints exist; the LR
    schedule still anneals over total_timesteps, so checkpoints match a full-length run"""
    eval_envs: int = 32
    """deterministic-mean evaluation bank size (one episode per reset seed)"""
    eval_seed_base: int = 900001
    # fork mode
    checkpoint: str = ""
    streams: str = "0,1,2"
    """post-fork RNG streams, all run in this process; 0 continues the checkpointed RNG, >0 reseeds"""
    horizons: str = "15"
    """post-fork learner iterations at which J is measured (x16384 env steps)"""
    actor_random: int = 4
    out_dir: str = str(HERE / "results_v2")

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


# ----------------------------------------------------------------------------- env
def encode_pitch_phase(raw):
    p = raw[..., PITCH_IDX:PITCH_IDX + 1]
    return np.concatenate((raw[..., :PITCH_IDX], np.sin(p), np.cos(p), raw[..., PITCH_IDX + 1:]), axis=-1)


class PitchPhaseVectorEnv:
    """Replace the unbounded pitch angle with [sin, cos] before normalization."""

    def __init__(self, envs):
        self.env = envs
        self.num_envs = envs.num_envs
        dim = envs.single_observation_space.shape[0] + 1
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float64)
        self.single_action_space = envs.single_action_space
        self.action_space = envs.action_space

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return encode_pitch_phase(np.asarray(obs, dtype=np.float64)), info

    def reset_at(self, index, **kwargs):
        obs, info = self.env.reset_at(index, **kwargs)
        return encode_pitch_phase(np.asarray(obs, dtype=np.float64)), info

    def step(self, actions):
        obs, rewards, terms, truncs, infos = self.env.step(actions)
        done = np.flatnonzero(np.logical_or(terms, truncs))
        if done.size:
            finals = np.array(infos["final_observation"], dtype=object, copy=True)
            for i in done:
                finals[i] = encode_pitch_phase(np.asarray(finals[i], dtype=np.float64))
            infos = dict(infos)
            infos["final_observation"] = finals
        return encode_pitch_phase(np.asarray(obs, dtype=np.float64)), rewards, terms, truncs, infos

    def close(self):
        self.env.close()


def make_env(args, num_envs):
    return PitchPhaseVectorEnv(make_mujoco_vector_env(
        args.env_id, num_envs, backend="native", num_threads=min(args.env_threads, num_envs)))


# ----------------------------------------------------------------------------- model (sepclip control)
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ResidualMLP(nn.Module):
    def __init__(self, observation_dim, output_dim, output_std):
        super().__init__()
        stage = lambda d: nn.Sequential(init_situglu_branch(SiTUGLUBranch(d, 64)))  # noqa: E731
        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def forward(self, x):
        h = F.normalize(self.first(x), p=2, dim=-1)
        branch = F.normalize(self.second(8.0 * h), p=2, dim=-1)
        return self.readout_gain * self.head(8.0 * F.normalize(h + branch, p=2, dim=-1))


class ResidualHostMirror:
    """FP32 host mirror of ResidualMLP (as in the control); returns a permanent buffer."""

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
    def __init__(self, envs):
        super().__init__()
        space = envs.single_action_space
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        observation_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("log_action_scale", (self.action_high - self.action_low).log())
        self.critic = ResidualMLP(observation_dim, 1, output_std=1.0)
        self.actor = ResidualMLP(observation_dim, 2 * self.action_dim, output_std=0.01)

    @torch.no_grad()
    def normalize_matrices(self):
        for trunk in (self.actor, self.critic):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                    weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
            weight = trunk.head[0].weight
            weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_value(self, x):
        return self.critic(x)

    def beta_params(self, x):
        return (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)

    def get_policy_and_value(self, x):
        alpha, beta = self.beta_params(x)
        return alpha, beta, self.critic(x)

    def action_logprob(self, alpha, beta, native):
        return (Beta(alpha, beta, validate_args=False).log_prob(native) - self.log_action_scale).sum(-1)


def ppo_loss(agent, observations, native, old_logprobs, advantages, returns, args):
    alpha, beta, newvalue = agent.get_policy_and_value(observations)
    distribution = Beta(alpha, beta, validate_args=False)
    newlogprob = (distribution.log_prob(native) - agent.log_action_scale).sum(-1)
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    with torch.no_grad():
        approx_kl = ((ratio - 1) - logratio).mean()
        clipfrac = ((ratio < 1 - args.clip_coef) | (ratio > 1 + args.clip_coef_upper)).float().mean()
    pg_loss = torch.max(-advantages * ratio,
                        -advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef_upper)).mean()
    v_loss = 0.5 * ((newvalue.view(-1) - returns) ** 2).mean()
    loss = pg_loss + v_loss * args.vf_coef
    return loss, torch.stack((pg_loss.detach(), v_loss.detach(), entropy.mean().detach(), approx_kl, clipfrac))


# ----------------------------------------------------------------------------- learner
class Learner:
    """The control's training iteration, split so a fork can intervene between its parts."""

    def __init__(self, args, device):
        self.args, self.device = args, device
        self.envs = make_env(args, args.num_envs)
        self.native_env = self.envs.env
        self.agent = agent = Agent(self.envs).to(device)
        normalize = agent.normalize_matrices
        if args.compile:
            normalize = torch.compile(normalize, fullgraph=True, options={"triton.cudagraphs": False})
        self.normalize_matrices = normalize
        normalize()
        self.optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        self.actor_params = tuple(agent.actor.parameters())
        self.critic_params = tuple(agent.critic.parameters())

        def rollout_statistics(observations, native):
            alpha, beta, value = agent.get_policy_and_value(observations)
            return value.flatten(), agent.action_logprob(alpha, beta, native)

        def loss_model(observations, native, old_logprobs, advantages, returns):
            return ppo_loss(agent, observations, native, old_logprobs, advantages, returns, args)

        value_model = agent.get_value
        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            value_model = torch.compile(value_model, fullgraph=True, dynamic=True,
                                        options={"triton.cudagraphs": False})
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        self.rollout_statistics, self.loss_model, self.value_model = rollout_statistics, loss_model, value_model
        self.gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        self.obs_shape = obs_shape = self.envs.single_observation_space.shape
        self.host_actor = ResidualHostMirror(agent.actor, args.num_envs)
        self.low, self.high = (b.cpu().numpy() for b in (agent.action_low, agent.action_high))
        self.sampler = np.random.default_rng(args.seed)
        self.sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, self.low, self.high)
        self.transfer = RolloutTransfer(args.num_steps, args.num_envs, obs_shape, device,
                                        fields={"observations": obs_shape, "native_actions": (agent.action_dim,)})
        self.bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        self.obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        self.rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        self.shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        self.max_updates = args.update_epochs * args.num_minibatches
        self.update_metrics = torch.empty((self.max_updates, 5), device=device)
        self.grad_norms = torch.empty((self.max_updates, 2), device=device)
        self.timer = PhaseTimer()
        self.iteration, self.global_step = 1, 0
        self.next_obs = None
        self.suppress = np.zeros(args.num_envs, dtype=bool)
        self.episode_returns = []
        self._eval = None

    def close(self):
        self.transfer.close()
        self.envs.close()
        if self._eval is not None:
            self._eval[0].close()

    def act(self, observations):
        native, action = self.sample_actions(self.host_actor(observations), self.sampler)
        if not np.isfinite(action).all():
            raise FloatingPointError("policy produced nonfinite actions")
        return native, action.reshape((self.args.num_envs,) + self.agent.action_shape)

    def warmup(self):
        args = self.args
        horizon = episode_horizon(args.env_id)
        phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
        warm = run_phase_warmup(self.envs, obs_norm=self.obs_norm, rew_norm=self.rew_norm,
                                act_fn=lambda o: self.act(o)[1], horizon=horizon,
                                phase_offsets=phases, seed=args.seed)
        self.next_obs, self.global_step, self.suppress = warm.next_obs, warm.transitions, warm.suppress_mask

    # --- one iteration, in parts
    def set_lr(self):
        if self.args.anneal_lr:
            frac = 1.0 - (self.iteration - 1.0) / self.args.num_iterations
            self.optimizer.param_groups[0]["lr"] = frac * self.args.learning_rate

    def collect(self):
        args, timer = self.args, self.timer
        self.bootstraps.reset()
        self.host_actor.refresh()
        for step in range(args.num_steps):
            with timer.span("rollout", use_cuda=False):
                obs_step = self.next_obs
                native, action = self.act(obs_step)
            with timer.span("env", use_cuda=False):
                raw_obs, raw_reward, terms, truncs, infos = self.envs.step(action)
            with timer.span("normalize_transfer", use_cuda=False):
                reward = self.rew_norm.normalize(raw_reward, terms)
                self.next_obs, transition_obs = self.obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                self.bootstraps.push_normalized(step, truncs, transition_obs)
                self.transfer.push(step, reward, terms, truncs, observations=obs_step, native_actions=native)
            self.global_step += args.num_envs
            for index, info in enumerate(infos.get("final_info", ())):
                if info and "episode" in info:
                    if self.suppress[index]:
                        self.suppress[index] = False
                        continue
                    self.episode_returns.append((self.global_step, float(info["episode"]["r"])))
        with timer.span("gae"), torch.no_grad():
            batch = self.transfer.upload()
            self.batch = batch
            self.b_obs = batch.fields["observations"].flatten(0, 1)
            self.b_native = batch.fields["native_actions"].flatten(0, 1)
            b_values, b_logprobs = self.rollout_statistics(self.b_obs, self.b_native)
            self.b_values, self.b_logprobs = b_values.clone(), b_logprobs.clone()
            self.tail_value = self.value_model(self.transfer.observation(self.next_obs)).flatten().clone()
            self.truncation_values = self.bootstraps.resolve(self.value_model, self.device).clone()

    @torch.no_grad()
    def targets(self, lam, gamma=None):
        args = self.args
        gamma = args.gamma if gamma is None else gamma
        values = self.b_values.view(args.num_steps, args.num_envs)
        advantages, returns = self.gae_fn(self.batch.rewards, values, self.batch.terminations,
                                          self.batch.truncations, self.truncation_values, self.tail_value,
                                          gamma, lam)
        return advantages.flatten().clone(), returns.flatten().clone()

    def update(self, b_advantages, b_returns):
        args = self.args
        updates = 0
        with self.timer.span("update"):
            for _ in range(args.update_epochs):
                for idx in device_minibatches(args.batch_size, args.minibatch_size, self.device,
                                              self.shuffle_generator):
                    if args.compile:
                        torch.compiler.cudagraph_mark_step_begin()
                    loss, metrics = self.loss_model(self.b_obs[idx], self.b_native[idx], self.b_logprobs[idx],
                                                    b_advantages[idx], b_returns[idx])
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    self.grad_norms[updates, 0] = nn.utils.clip_grad_norm_(self.actor_params, args.max_grad_norm, foreach=True)
                    self.grad_norms[updates, 1] = nn.utils.clip_grad_norm_(self.critic_params, args.max_grad_norm, foreach=True)
                    self.optimizer.step()
                    self.normalize_matrices()
                    self.update_metrics[updates].copy_(metrics)
                    updates += 1
        return updates

    def iterate(self):
        self.set_lr()
        self.collect()
        adv, ret = self.targets(self.args.gae_lambda)
        updates = self.update(adv, ret)
        self.iteration += 1
        return adv, ret, updates

    # --- full state
    def capture(self, model=True):
        envs = self.native_env
        data = [b.data for b in envs._bases]
        state = {
            "iteration": self.iteration, "global_step": self.global_step,
            "next_obs": self.next_obs.copy(), "suppress": self.suppress.copy(),
            "obs_norm": {k: getattr(self.obs_norm, k).copy() for k in ("means", "variances", "counts")},
            "rew_norm": {k: getattr(self.rew_norm, k).copy() for k in ("returns", "means", "variances", "counts")},
            "env": {
                **{k: np.stack([getattr(d, k).copy() for d in data]) for k in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart")},
                "time": np.array([d.time for d in data]),
                "np_random": [b.np_random.bit_generator.state for b in envs._bases],
                "ep_returns": envs._episode_returns.copy(), "ep_lengths": envs._episode_lengths.copy(),
            },
            "rng": {
                "sampler": copy.deepcopy(self.sampler.bit_generator.state),
                "shuffle": self.shuffle_generator.get_state(),
                "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                "numpy": np.random.get_state(), "python": random.getstate(),
            },
        }
        if model:
            state["agent"] = {k: v.detach().clone() for k, v in self.agent.state_dict().items()}
            state["optimizer"] = copy.deepcopy(self.optimizer.state_dict())
        return state

    def restore(self, state, model=True):
        envs = self.native_env
        self.iteration, self.global_step = state["iteration"], state["global_step"]
        self.next_obs = state["next_obs"].copy()
        self.suppress = state["suppress"].copy()
        for k, v in state["obs_norm"].items():
            np.copyto(getattr(self.obs_norm, k), v)
        for k, v in state["rew_norm"].items():
            np.copyto(getattr(self.rew_norm, k), v)
        env = state["env"]
        for i, base in enumerate(envs._bases):
            for k in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart"):
                getattr(base.data, k)[:] = env[k][i]
            base.data.time = float(env["time"][i])
            base.np_random.bit_generator.state = env["np_random"][i]
        np.copyto(envs._episode_returns, env["ep_returns"])
        np.copyto(envs._episode_lengths, env["ep_lengths"])
        for limit, elapsed in zip(envs._limits, env["ep_lengths"].tolist()):
            limit._elapsed_steps = elapsed
        rng = state["rng"]
        self.sampler.bit_generator.state = copy.deepcopy(rng["sampler"])
        self.shuffle_generator.set_state(rng["shuffle"])
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
        if model:
            self.agent.load_state_dict(state["agent"])
            self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))

    def reseed(self, key):
        """A fresh post-fork stream: sampler, env reset RNGs and minibatch shuffle."""
        self.sampler.bit_generator.state = np.random.default_rng(key).bit_generator.state
        for i, base in enumerate(self.native_env._bases):
            base.np_random.bit_generator.state = np.random.default_rng(key + [1000 + i]).bit_generator.state
        self.shuffle_generator.manual_seed(int(np.random.default_rng(key + [99]).integers(2 ** 62)))

    # --- deterministic evaluation on a fixed reset bank
    @torch.no_grad()
    def evaluate(self):
        args = self.args
        if self._eval is None:
            self._eval = (make_env(args, args.eval_envs), ResidualHostMirror(self.agent.actor, args.eval_envs))
        env, mirror = self._eval
        mirror.refresh()
        rows = np.arange(args.eval_envs) % args.num_envs
        mean = self.obs_norm.means[rows]
        scale = np.sqrt(self.obs_norm.variances[rows] + self.obs_norm.epsilon)
        obs, _ = env.reset(seed=args.eval_seed_base)
        total = np.zeros(args.eval_envs)
        d = self.agent.action_dim
        for _ in range(episode_horizon(args.env_id)):
            x = np.ascontiguousarray(np.clip((obs - mean) / scale, -10.0, 10.0), dtype=np.float32)
            ab = np.logaddexp(0.0, mirror(x)) + 1.0
            native = ab[:, :d] / (ab[:, :d] + ab[:, d:])
            action = (self.low + native * (self.high - self.low)).astype(np.float32)
            obs, reward, terms, truncs, _ = env.step(action)
            total += reward
            if terms.any():
                raise RuntimeError("HalfCheetah does not terminate")
        return total


def validate(args):
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    horizon = episode_horizon(args.env_id)
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.env_id != "HalfCheetah-v4":
        raise ValueError("pitch-phase encoding indexes HalfCheetah-v4 observations")
    return args


# ----------------------------------------------------------------------------- train mode
def train(args, device):
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    ckdir = Path(args.checkpoint_dir)
    ckdir.mkdir(parents=True, exist_ok=True)
    targets = sorted(int(s) for s in args.checkpoint_steps.split(","))
    index = {}
    horizons = [int(h) for h in args.horizons.split(",")]
    fpdir = ckdir / "fingerprints"
    fpdir.mkdir(exist_ok=True)
    with ExitStack() as stack:
        stack.callback(writer.close)
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
        learner = Learner(args, device)
        stack.callback(learner.close)
        start = time.perf_counter()
        learner.warmup()
        logged = 0
        while learner.iteration <= args.num_iterations:
            if (args.stop_after_checkpoints and not targets and
                    learner.iteration > max(int(k) for k in index) + max(horizons) + 1):
                break
            if targets and learner.global_step >= targets[0]:
                tag = targets.pop(0)
                path = ckdir / f"ck{tag}.pt"
                torch.save({**learner.capture(), "args": dict(vars(args))}, path)
                returns = learner.evaluate()
                index[str(learner.iteration)] = {"path": str(path), "tag": tag, "global_step": learner.global_step,
                                                 "eval_J": float(returns.mean())}
                (ckdir / "index.json").write_text(json.dumps(index, indent=1))
                writer.add_scalar("eval/J_deterministic", returns.mean(), learner.global_step)
                print(f"checkpoint {path} it={learner.iteration} step={learner.global_step} J={returns.mean():.1f}")
            _, b_returns, updates = learner.iterate()
            # Parameter fingerprints at each checkpoint's fork horizons: fork(u0, stream 0)
            # must reproduce these if save/restore is exact.
            if any(str(learner.iteration - h - 1) in index for h in horizons):
                torch.save({k: v.detach().cpu().clone() for k, v in learner.agent.state_dict().items()},
                           fpdir / f"it{learner.iteration}.pt")
            m = learner.update_metrics[:updates]
            out = gather_metrics({
                "losses/policy_loss": m[-1, 0], "losses/value_loss": m[-1, 1], "losses/entropy": m[-1, 2],
                "losses/approx_kl": m[-1, 3], "losses/clipfrac": m[:, 4].mean(),
                "losses/explained_variance": explained_variance(learner.b_values, b_returns),
                "grad/actor_preclip_norm": learner.grad_norms[:updates, 0].mean(),
                "grad/critic_preclip_norm": learner.grad_norms[:updates, 1].mean(),
            })
            for k, v in out.items():
                writer.add_scalar(k, v, learner.global_step)
            for step, r in learner.episode_returns[logged:]:
                writer.add_scalar("charts/episodic_return", r, step)
                print(f"global_step={step}, episodic_return={r}")
            logged = len(learner.episode_returns)
            sps = int(learner.global_step / (time.perf_counter() - start))
            writer.add_scalar("charts/SPS", sps, learner.global_step)
            writer.add_scalar("charts/learning_rate", learner.optimizer.param_groups[0]["lr"], learner.global_step)
            for phase, timing in learner.timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], learner.global_step)
            learner.timer.reset()
            print(f"SPS: {sps}")
        returns = learner.evaluate()
        writer.add_scalar("eval/J_deterministic", returns.mean(), learner.global_step)
        index["final"] = {"global_step": learner.global_step, "eval_J": float(returns.mean())}
        (ckdir / "index.json").write_text(json.dumps(index, indent=1))


# ----------------------------------------------------------------------------- fork mode
def flat(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def unflat(vector, like):
    out, offset = [], 0
    for t in like:
        out.append(vector[offset:offset + t.numel()].view_as(t))
        offset += t.numel()
    return out


def fork(args, device):
    ck = torch.load(args.checkpoint, weights_only=False)
    tag = Path(args.checkpoint).stem
    learner_keys = ("seed", "env_id", "total_timesteps", "learning_rate", "num_envs", "num_steps", "anneal_lr",
                    "gamma", "gae_lambda", "num_minibatches", "update_epochs", "clip_coef", "clip_coef_upper",
                    "vf_coef", "max_grad_norm", "compile", "compile_mode", "num_iterations")
    bad = {k: (ck["args"][k], getattr(args, k)) for k in learner_keys if ck["args"][k] != getattr(args, k)}
    if bad:
        raise ValueError(f"fork args differ from the checkpoint's learner: {bad}")
    horizons = sorted(int(h) for h in args.horizons.split(","))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    streams = [int(x) for x in args.streams.split(",")]
    run_name = f"{args.env_id}__{args.exp_name}_{tag}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    fp_dir = Path(args.checkpoint_dir) / "fingerprints"
    with ExitStack() as stack:
        stack.callback(writer.close)
        learner = Learner(args, device)
        stack.callback(learner.close)
        agent = learner.agent
        learner.envs.reset(seed=args.seed)
        learner.restore(ck)
        i = learner.iteration
        if i + max(horizons) > args.num_iterations:
            raise ValueError(f"horizon {max(horizons)} from iteration {i} exceeds {args.num_iterations} iterations")
        J_ck = learner.evaluate()

        # Rollout i and the base update u0 (identical in every stream).
        learner.set_lr()
        learner.collect()
        adv, ret = learner.targets(args.gae_lambda)
        z0a = [p.detach().clone() for p in learner.actor_params]
        z0c = [p.detach().clone() for p in learner.critic_params]
        S0 = copy.deepcopy(learner.optimizer.state_dict())
        g0 = learner.shuffle_generator.get_state()
        learner.update(adv, ret)
        learner.iteration += 1
        z1a = [p.detach().clone() for p in learner.actor_params]
        z1c = [p.detach().clone() for p in learner.critic_params]
        post = learner.capture()  # env/normalizers/RNG after rollout i, Adam after u0

        def alt_update(a, r, lr_scale=1.0, passes=1):
            """Rerun iteration i's update from (z0, Adam S0, shuffle g0) with other targets/settings.
            Actor and critic are separable (own clip groups, elementwise Adam), so each part of the
            result is that network's update under the changed setting."""
            for p, z in zip(learner.actor_params + learner.critic_params, z0a + z0c):
                p.data.copy_(z)
            learner.optimizer.load_state_dict(copy.deepcopy(S0))
            learner.shuffle_generator.set_state(g0)
            for group in learner.optimizer.param_groups:
                group["lr"] *= lr_scale
            for _ in range(passes):
                learner.update(a, r)
            return ([p.detach().clone() for p in learner.actor_params],
                    [p.detach().clone() for p in learner.critic_params])

        adv_l1, ret_mc = learner.targets(1.0)
        adv_g995, _ = learner.targets(args.gae_lambda, gamma=0.995)
        zmc_c = alt_update(adv, ret_mc)[1]          # critic toward the lambda=1 MC return
        z2e_c = alt_update(adv, ret, passes=2)[1]   # 2x critic epochs
        zl1_a = alt_update(adv_l1, ret)[0]          # actor on lambda=1 advantages
        zg_a = alt_update(adv_g995, ret)[0]         # actor on gamma=0.995 advantages
        zhalf_a = alt_update(adv, ret, lr_scale=0.5)[0]  # actor at half lr
        u0a = [b - a for a, b in zip(z0a, z1a)]
        u0c = [b - a for a, b in zip(z0c, z1c)]

        def set_params(actor, critic, renorm=True):
            for p, z in zip(learner.actor_params, actor):
                p.data.copy_(z)
            for p, z in zip(learner.critic_params, critic):
                p.data.copy_(z)
            if renorm:
                learner.normalize_matrices()

        # Reference policy pi_i on 4096 evenly spaced rollout-i states.
        probe = learner.b_obs[torch.linspace(0, args.batch_size - 1, 4096, device=device).long()]
        set_params(z0a, z0c, renorm=False)
        with torch.no_grad():
            a_ref, b_ref = (t.clone() for t in agent.beta_params(probe))

        @torch.no_grad()
        def kl_of(actor):
            set_params(actor, z0c)
            a, b = agent.beta_params(probe)
            return float(kl_divergence(Beta(a_ref, b_ref), Beta(a, b)).sum(-1).mean())

        @torch.no_grad()
        def dv_of(critic):
            set_params(z0a, z0c)
            v0 = agent.critic(probe).flatten()
            set_params(z0a, critic)
            return float((agent.critic(probe).flatten() - v0).square().mean().sqrt())

        def plus(z, d, s=1.0):
            return [a + s * b for a, b in zip(z, d)]

        def random_direction(ref, seed):
            g = torch.Generator(device=device).manual_seed(seed)
            r = [torch.randn(t.shape, device=device, generator=g) * (t.norm() / math.sqrt(t.numel()))
                 for t in ref]
            rv, uv = flat(r), flat(ref)
            rv = rv - (rv @ uv) / (uv @ uv) * uv
            return unflat(rv * (uv.norm() / rv.norm()), ref)

        def match(fn, target, lo=0.0, hi=1.0):
            while fn(hi) < target and hi < 1e4:
                lo, hi = hi, hi * 2
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if fn(mid) < target else (lo, mid)
            return 0.5 * (lo + hi)

        def mean_logk(a, b):
            return a / (a + b), (a + b).log()

        def widen(actor, steps=300, lr=1e-3):
            """Keep u0's Beta means, pull each joint's concentration a+b back to its pi_i value.
            Fit on all rollout-i states; matrices stay on their unit spheres."""
            set_params(z0a, z0c, renorm=False)
            with torch.no_grad():
                _, k0 = mean_logk(*agent.beta_params(learner.b_obs))
            set_params(actor, z0c, renorm=False)
            with torch.no_grad():
                m1, k1 = mean_logk(*agent.beta_params(learner.b_obs))
            opt = optim.Adam(learner.actor_params, lr=lr)
            for _ in range(steps):
                m, k = mean_logk(*agent.beta_params(learner.b_obs))
                loss = 1e3 * (m - m1).square().mean() + (k - k0).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                learner.normalize_matrices()
            with torch.no_grad():
                m, k = mean_logk(*agent.beta_params(learner.b_obs))
                stats = {"logk_shift_u0": float((k1 - k0).mean()), "logk_shift_wide": float((k - k0).mean()),
                         "mean_rms_err": float((m - m1).square().mean().sqrt()),
                         }
            for p in learner.actor_params:
                p.grad = None
            return [p.detach().clone() for p in learner.actor_params], stats

        kl_u0 = kl_of(z1a)
        dv_u0 = dv_of(z1c)
        cands = {"u0": (z1a, z1c)}
        info = {}
        zwide_a, info["actor_wide"] = widen(z1a)
        cands["actor_wide"] = (zwide_a, z1c)
        cands["critic_2xepochs"] = (z1a, z2e_c)
        cands["adv_lambda1"] = (zl1_a, z1c)
        cands["adv_gamma995"] = (zg_a, z1c)
        cands["actor_halflr"] = (zhalf_a, z1c)
        cands["critic_zero"] = (z1a, z0c)
        cands["critic_x2"] = (z1a, plus(z0c, u0c, 2.0))
        r = random_direction(u0c, 104729)
        s = match(lambda s: dv_of(plus(z0c, r, s)), dv_u0)
        cands["critic_rand"] = (z1a, plus(z0c, r, s))  # replaces u0's critic part
        info["critic_rand"] = {"scale_vs_u0_norm": s}
        cands["critic_mc"] = (z1a, zmc_c)
        cands["null"] = (z0a, z0c)
        for name, (ca, cc) in cands.items():
            info.setdefault(name, {}).update(
                kl_from_z0=kl_of(ca), dv_rms_from_z0=dv_of(cc),
                actor_dnorm=float(flat([a - b for a, b in zip(ca, z0a)]).norm()),
                critic_dnorm=float(flat([a - b for a, b in zip(cc, z0c)]).norm()))
        u0_fingerprint = float(flat(z1a).double().sum()), float(flat(z1c).double().sum())

        for stream in streams:
            fork_stream(args, learner, writer, tag, ck, i, stream, horizons, cands, info, post, set_params,
                        out_dir, fp_dir, {"J_ck_mean": float(J_ck.mean()), "u0_fingerprint": u0_fingerprint,
                                          "kl_u0": kl_u0, "dv_u0": dv_u0})


def fork_stream(args, learner, writer, tag, ck, i, stream, horizons, cands, info, post, set_params,
                out_dir, fp_dir, extra):
    agent = learner.agent
    results = {"checkpoint": args.checkpoint, "iteration": i, "global_step": ck["global_step"],
               "stream": stream, "horizons": horizons, **extra, "candidates": {}}
    if True:
        for name, (ca, cc) in cands.items():
            t0 = time.perf_counter()
            learner.restore(post, model=False)
            learner.optimizer.load_state_dict(copy.deepcopy(post["optimizer"]))
            set_params(ca, cc, renorm=(name not in ("u0", "null")))
            if stream > 0:
                learner.reseed([args.seed, i, stream])
            learner.episode_returns = []
            rec = dict(info[name])
            J = learner.evaluate()
            rec["J"] = {"0": J.tolist()}
            writer.add_scalar(f"fork_s{stream}/{name}", J.mean(), 0)
            det = {}
            for h in range(1, horizons[-1] + 1):
                learner.iterate()
                if h in horizons:
                    J = learner.evaluate()
                    rec["J"][str(h)] = J.tolist()
                    writer.add_scalar(f"fork_s{stream}/{name}", J.mean(), h * args.batch_size)
                if name == "u0" and stream == 0:
                    f = fp_dir / f"it{learner.iteration}.pt"
                    if f.exists():
                        ref = torch.load(f)
                        det[h] = max(float((v.cpu() - ref[k]).abs().max()) for k, v in agent.state_dict().items())
            if det:
                rec["determinism_maxdiff"] = det
            rec["train_returns"] = learner.episode_returns
            rec["seconds"] = time.perf_counter() - t0
            results["candidates"][name] = rec
            print(f"{tag} s{stream} {name}: " + " ".join(f"h{h}={np.mean(v):.0f}" for h, v in rec["J"].items())
                  + f" ({rec['seconds']:.0f}s)", flush=True)
            (out_dir / f"{tag}_s{stream}.json").write_text(json.dumps(results))


def main():
    args = validate(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    {"train": train, "fork": fork}[args.mode](args, device)


if __name__ == "__main__":
    main()
