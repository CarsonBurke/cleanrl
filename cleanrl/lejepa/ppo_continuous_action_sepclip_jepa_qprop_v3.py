# SepClip PPO with a LeJEPA latent model as an action-dependent control variate.
# A state JEPA -- encoder z = E(o), AdaLN-zero action-conditioned predictor P(z, a) with
# next-latent / reward / termination / advantage heads and a latent value head, trained with
# LeWM's MSE + SIGReg and no stop-gradient -- supplies a model Q(s, a): either the direct
# advantage head h(z, a) or the composed r(z, a) + gamma (1 - p_term) v(P(z, a)).
# Control variate (Q-Prop's identity, estimated with imagined actions instead of a Taylor
# expansion): with K imagined actions a_k ~ pi_old per state, c(a) = Q(s, a) - mean_k Q(s, a_k),
#   grad J = E_env[(A - eta c(a)) grad log pi] + eta E_k[c_loo(a_k) grad log pi],
# both terms through the same clipped PPO surrogate (leave-one-out c_loo keeps it unbiased).
# Unbiased for ANY model because Q is frozen per rollout (trained on earlier rollouts);
# eta = Cov(A, c) / Var(c) is fitted per rollout, so eta -> 0 is exactly SepClip.
# Hypothesis: part of the advantage noise is action-explained and a latent model trained on
# all past data can explain it, cutting policy-gradient variance (watch cv/r2 and cv/eta).
import functools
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

    # JEPA latent model / control variate
    emb_dim: int = 32
    """JEPA embedding width (the critic reads only this latent)"""
    jepa_hidden: int = 256
    """encoder / predictor hidden width"""
    predictor_depth: int = 2
    """residual AdaLN-zero predictor blocks"""
    jepa_lr: float = 1e-3
    """JEPA Adam learning rate (constant; the data distribution is nonstationary)"""
    jepa_max_grad_norm: float = 1.0
    """JEPA gradient clip (LeWM's value); value-loss gradients into the encoder share it"""
    reward_coef: float = 1.0
    """weight of the latent reward head's MSE (normalized rewards)"""
    term_coef: float = 1.0
    """weight of the latent termination head's BCE"""
    adv_coef: float = 1.0
    """weight of the direct advantage head h(z, a) MSE on rollout-normalized GAE advantages"""
    latent_value_coef: float = 1.0
    """weight of the latent value head v(z) MSE on GAE returns (used by the composed Q)"""
    q_model: str = "direct"
    """model Q for the control variate: direct (advantage head) | composed (r + gamma (1-p) v(P))"""
    control_variate: bool = True
    """apply the control variate (off: identical model training, plain SepClip policy gradient)"""
    cv_samples: int = 8
    """imagined actions per state (model-only Beta draws; no environment cost)"""
    sigreg_coef: float = 0.09
    """SIGReg weight (LeWM default); 0 disables it"""
    sigreg_ref_n: int = 256
    """SIGReg is n * EppsPulley; n is pinned to this reference batch so the
    SIGReg/MSE per-sample gradient ratio does not grow with our 16k-row batch"""
    sigreg_rows: int = 4096
    """rows subsampled per step for the SIGReg statistic"""
    sigreg_proj: int = 256
    """random projection directions per step (resampled every step)"""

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


class SIGReg(nn.Module):
    """LeJEPA SIGReg: Epps-Pulley test of random 1-D projections against N(0, 1).

    Same quadrature as the LeWM reference (t in [0, 3], 17 knots, even-folded
    trapezoid, exp(-t^2/2) as target CF and window, unstandardized projections so
    mean, scale and shape are all constrained). The reference multiplies by the
    batch size n; we use a fixed `ref_n` instead (see Args.sigreg_ref_n).
    """

    def __init__(self, rows, num_proj, ref_n, knots=17):
        super().__init__()
        self.rows, self.num_proj, self.ref_n = rows, num_proj, ref_n
        t = torch.linspace(0, 3, knots)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, z):
        rows = torch.randint(0, z.size(0), (self.rows,), device=z.device)
        directions = F.normalize(torch.randn(z.size(1), self.num_proj, device=z.device), dim=0)
        x_t = (z[rows] @ directions).unsqueeze(-1) * self.t  # (rows, proj, knots)
        err = (x_t.cos().mean(0) - self.phi).square() + x_t.sin().mean(0).square()
        return (err @ self.weights).mean() * self.ref_n


class AdaLNBlock(nn.Module):
    """Pre-LN residual MLP block; with a condition, LeWM's AdaLN-zero modulation."""

    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=cond_dim == 0, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.modulation = None
        if cond_dim:
            self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 3 * dim))
            nn.init.zeros_(self.modulation[-1].weight)
            nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, c):
        if self.modulation is None:
            return x + self.mlp(self.norm(x))
        shift, scale, gate = self.modulation(c).chunk(3, dim=-1)
        return x + gate * self.mlp(self.norm(x) * (1 + scale) + shift)


class StateJEPA(nn.Module):
    """Encoder E: obs -> z; predictor P(z, a) -> (z', reward, termination logit, advantage).

    The action enters post-embedding through LeWM's AdaLN-zero modulation, so at init
    the predictor is action-independent and the action pathway grows from zero.
    """

    def __init__(self, obs_dim, act_dim, args):
        super().__init__()
        h, d = args.jepa_hidden, args.emb_dim
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, h), nn.LayerNorm(h), nn.GELU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(),
            nn.Linear(h, d),
        )
        self.input_proj = nn.Linear(d, h)
        self.action_encoder = nn.Sequential(nn.Linear(act_dim, h), nn.SiLU(), nn.Linear(h, h))
        self.blocks = nn.ModuleList(AdaLNBlock(h, h) for _ in range(args.predictor_depth))
        self.out_norm = nn.LayerNorm(h)
        self.next_head = nn.Linear(h, d)
        self.heads = nn.Linear(h, 3)  # reward, termination logit, advantage
        self.value_head = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, 1))

    def predict(self, z, action):
        x = self.input_proj(z)
        e = self.action_encoder(action)
        for block in self.blocks:
            x = block(x, e)
        x = self.out_norm(x)
        reward, term_logit, advantage = self.heads(x).unbind(-1)
        return self.next_head(x), reward, term_logit, advantage

    def value(self, z):
        return self.value_head(z).squeeze(-1)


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
    def __init__(self, envs, args):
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
        self.gamma = args.gamma
        self.q_model = args.q_model
        self.critic = ResidualMLP(observation_dim, 1, output_std=1.0)
        self.actor = ResidualMLP(observation_dim, 2 * self.action_dim, output_std=0.01)
        self.jepa = StateJEPA(observation_dim, self.action_dim, args)
        self.sigreg = SIGReg(args.sigreg_rows, args.sigreg_proj, args.sigreg_ref_n)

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

    def policy_params(self, x):
        return (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)

    def physical(self, native):
        return self.action_low + self.action_scale * native

    def get_value(self, x):
        return self.critic(x)

    def model_q(self, z, action):
        """Model action-value (up to a state-only offset); `action` is physical."""
        z_next, reward, term_logit, advantage = self.jepa.predict(z, action)
        if self.q_model == "direct":
            return advantage
        return reward + self.gamma * torch.sigmoid(-term_logit) * self.jepa.value(z_next)

    def get_policy_and_value(self, x):
        alpha, beta = self.policy_params(x)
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
def control_variate(agent, observations, native, alpha, beta, advantages, num_samples):
    """Per-rollout control variate with a model frozen at its pre-update state.

    advantages: raw GAE (B,). Returns rollout-normalized residual advantages (B,), the
    imagined native actions (K, B, A), their old log-probabilities (K, B), their
    leave-one-out control-variate advantages already scaled by eta (K, B), and stats.
    """
    distribution = Beta(alpha, beta, validate_args=False)
    imagined = distribution.sample((num_samples,)).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
    imagined_logprob = (distribution.log_prob(imagined) - agent.log_action_scale).sum(-1)
    z = agent.jepa.encoder(observations)
    q_imagined = agent.model_q(z.expand(num_samples, -1, -1), agent.physical(imagined))  # (K, B)
    q_env = agent.model_q(z, agent.physical(native))
    total = q_imagined.sum(0)
    baseline = total / num_samples  # independent of the environment action
    leave_one_out = (total - q_imagined) / (num_samples - 1)
    adv_std = advantages.std() + 1e-8
    a_n = (advantages - advantages.mean()) / adv_std
    c_env = (q_env - baseline) / adv_std
    c_centered = c_env - c_env.mean()
    cov = (a_n * c_centered).mean()
    var_c = c_centered.square().mean()
    eta = cov / (var_c + 1e-12)
    residual = a_n - eta * c_env
    imagined_adv = eta * (q_imagined - leave_one_out) / adv_std
    r2 = cov.square() / (var_c * a_n.square().mean() + 1e-12)
    stats = torch.stack((eta, r2, c_env.std(), residual.std()))
    return a_n, residual, imagined, imagined_logprob, imagined_adv, stats


def clipped_surrogate(advantages, logratio, args):
    ratio = logratio.exp()
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef_upper)
    return torch.max(unclipped, clipped).mean(), ratio


def ppo_loss(agent, obs_seq, valid, actions_phys, rewards, terminations, adv_targets, all_returns,
             indices, native_actions, old_logprobs, advantages, imagined, imagined_old_logprob,
             imagined_adv, returns, old_values, args):
    """SepClip PPO on residual + imagined advantages, plus the JEPA model objective.

    obs_seq is (T + 1, N, obs): one encoder pass yields z_t and z_{t+1}. Model targets
    (rewards, terminations, normalized advantages, returns) cover the whole rollout.
    """
    jepa = agent.jepa
    z = jepa.encoder(obs_seq.flatten(0, 1))
    rows = valid.numel()
    z_cur, z_next = z[:rows], z[obs_seq.shape[1]:]
    pred, reward_pred, term_logit, adv_pred = jepa.predict(z_cur, actions_phys)
    mask = valid.flatten()
    denom = mask.sum().clamp_min(1.0)
    pred_loss = ((pred - z_next).square().mean(-1) * mask).sum() / denom
    reward_loss = (reward_pred - rewards).square().mean()
    term_loss = F.binary_cross_entropy_with_logits(term_logit, terminations)
    adv_loss = (adv_pred - adv_targets).square().mean()
    latent_value_loss = (jepa.value(z_cur) - all_returns).square().mean()
    sigreg = agent.sigreg(z)
    jepa_loss = (pred_loss + args.sigreg_coef * sigreg + args.reward_coef * reward_loss
                 + args.term_coef * term_loss + args.adv_coef * adv_loss
                 + args.latent_value_coef * latent_value_loss)

    observations = obs_seq[:-1].flatten(0, 1)[indices]
    alpha, beta, newvalue = agent.get_policy_and_value(observations)
    distribution = Beta(alpha, beta, validate_args=False)
    newlogprob = (distribution.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    pg_loss, ratio = clipped_surrogate(advantages, logratio, args)
    imagined_logprob = (distribution.log_prob(imagined) - agent.log_action_scale).sum(-1)
    imagined_loss, _ = clipped_surrogate(imagined_adv, imagined_logprob - imagined_old_logprob, args)
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1) - logratio).mean()
        clipfrac = ((ratio < 1 - args.clip_coef) | (ratio > 1 + args.clip_coef_upper)).float().mean()
    newvalue = newvalue.view(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()
    entropy_loss = entropy.mean()
    loss = pg_loss + imagined_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef + jepa_loss
    with torch.no_grad():
        copy_mse = ((z_cur - z_next).square().mean(-1) * mask).sum() / denom
        centered = z - z.mean(0)
        cov = centered.T @ centered / z.shape[0]
        participation = cov.diagonal().sum().square() / (cov.square().sum() + 1e-12)
        emb_std = centered.square().mean(0).sqrt().mean()
        reward_r2 = 1.0 - reward_loss / (rewards.var(unbiased=False) + 1e-12)
        adv_r2 = 1.0 - adv_loss / (adv_targets.var(unbiased=False) + 1e-12)
    metrics = torch.stack((pg_loss.detach(), v_loss.detach(), entropy_loss.detach(),
                           old_approx_kl, approx_kl, clipfrac, pred_loss.detach(), copy_mse,
                           sigreg.detach(), emb_std, participation, reward_r2, term_loss.detach(),
                           imagined_loss.detach(), adv_r2, latent_value_loss.detach()))
    return loss, metrics


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0:
        raise ValueError("num_minibatches cannot exceed batch_size")
    if not args.norm_adv:
        raise ValueError("the control variate is defined on rollout-normalized advantages")
    if args.q_model not in {"direct", "composed"} or args.cv_samples < 2:
        raise ValueError("q_model must be direct or composed, with at least two imagined actions")
    if args.norm_adv and (args.minibatch_size < 2 or args.batch_size % args.minibatch_size == 1):
        raise ValueError("advantage normalization requires at least two samples per minibatch")
    if not args.cuda:
        raise ValueError("the shared PPO trainer requires CUDA")
    if args.sigreg_coef < 0 or min(args.emb_dim, args.jepa_hidden, args.sigreg_rows, args.sigreg_proj) <= 0:
        raise ValueError("invalid JEPA configuration")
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
        writer.add_text("jepa", f"imagined-action control variate; q_model={args.q_model}; K={args.cv_samples}; control_variate={args.control_variate}")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        actor_parameters, critic_parameters = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())
        jepa_parameters = tuple(agent.jepa.parameters())
        optimizer = optim.Adam(actor_parameters + critic_parameters, lr=args.learning_rate, eps=1e-5, fused=True)
        jepa_optimizer = optim.Adam(jepa_parameters, lr=args.jepa_lr, fused=True)
        value_model = agent.get_value

        def rollout_statistics(observations, native):
            """Old log-probabilities, values and Beta parameters for a whole rollout in one forward."""
            alpha, beta, value = agent.get_policy_and_value(observations)
            return value.flatten(), agent.action_logprob(alpha, beta, native), alpha, beta

        def loss_model(*tensors):
            return ppo_loss(agent, *tensors, args)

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
        update_metrics = torch.empty((max_updates, 16), device=device)
        grad_norms = torch.empty((max_updates, 3), device=device)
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
                b_values, b_logprobs, b_alpha, b_beta = rollout_statistics(b_obs, b_native)
                values = b_values.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)
                obs_seq = torch.cat((batch.fields["observations"], next_obs.unsqueeze(0)))
                valid = 1.0 - torch.maximum(batch.terminations, batch.truncations)
                tail_value = value_model(next_obs).flatten()
                truncation_values = bootstraps.resolve(value_model, device)
                advantages, returns = gae_fn(
                    batch.rewards, values, batch.terminations, batch.truncations,
                    truncation_values, tail_value, args.gamma, args.gae_lambda,
                )
                b_advantages = advantages.flatten().clone()
                b_returns = returns.flatten().clone()
                b_actions = agent.physical(b_native)
                b_rewards = batch.rewards.flatten()
                b_terms = batch.terminations.flatten()
                # The model is frozen here: it has trained only on earlier rollouts.
                b_adv_targets, b_residual, b_imagined, b_imagined_logprob, b_imagined_adv, cv_stats = (
                    control_variate(agent, b_obs, b_native, b_alpha, b_beta, b_advantages, args.cv_samples))
                if not args.control_variate:
                    b_residual = b_adv_targets
                    b_imagined_adv = torch.zeros_like(b_imagined_adv)
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            obs_seq, valid, b_actions, b_rewards, b_terms, b_adv_targets, b_returns,
                            indices, b_native[indices], b_logprobs[indices], b_residual[indices],
                            b_imagined[:, indices], b_imagined_logprob[:, indices],
                            b_imagined_adv[:, indices], b_returns[indices], b_values[indices],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        jepa_optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(critic_parameters, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 2] = nn.utils.clip_grad_norm_(jepa_parameters, args.jepa_max_grad_norm, foreach=True)
                        optimizer.step()
                        jepa_optimizer.step()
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
                "grad/jepa_preclip_norm": grad_norms[:updates, 2].mean(),
                "jepa/pred_mse_first": update_metrics[0, 6], "jepa/pred_mse": last[6],
                "jepa/copy_mse": last[7], "jepa/pred_over_copy": last[6] / (last[7] + 1e-12),
                "jepa/sigreg": last[8], "jepa/emb_std": last[9], "jepa/participation_ratio": last[10],
                "jepa/reward_r2": last[11], "jepa/term_bce": last[12],
                "jepa/adv_r2": last[14], "jepa/latent_value_mse": last[15],
                "cv/eta": cv_stats[0], "cv/r2": cv_stats[1], "cv/c_std": cv_stats[2],
                "cv/residual_adv_std": cv_stats[3], "cv/imagined_loss": last[13],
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
                run_name=f"{run_name}-eval", Model=functools.partial(Agent, args=args), device=device, gamma=args.gamma,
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
