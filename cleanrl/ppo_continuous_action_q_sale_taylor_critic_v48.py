# On-policy SALE Taylor critic v48: v26 with its TD7 twin Q(s,a) MLP replaced by
# a compatible critic that is a second-order expansion in the whitened behavior
# noise d = (a - mu_b(s)) / sigma_b(s), with state-only coefficients:
#   Q(s,a) = V(s) + g(s).d + 0.5 (d'H(s)d - tr H(s)).
# 1, d, dd'-I are (near-)orthogonal under the behavior Beta, so level, slope and
# curvature are separate regressions, and E_{a~pi_b} Q = V holds by construction:
# the bootstrap is analytic (no next-action draws, twins, clip or target nets).
# Targets are on-policy Q(lambda) with the critic's own advantage as control
# variate, G_t = r_t + gamma(1-term_t)[V(s'_t) + lam(G_{t+1} - Q_{t+1})], recomputed
# from the live nets every critic epoch; loss is uniform MSE in normalized rewards.
# The actor ascends the closed form J = E_{a~pi_theta}[Q] - V of the quadratic
# model (m = mean shift, v = variance ratio, both in behavior-sigma units):
#   J(theta) = mean_s[g.m + 0.5 m'Hm + 0.5 sum_i H_ii (v_i - 1)],
# through v26's Beta-Fisher natural step and exact KL line search, gated by J > 0.
# Hypothesis: v26 needs ~1000 SGD steps to resolve a ~0.3% action ripple on the
# value level and one-step TD moves value one backup per refresh; factoring the
# slope out of the level and tracing corrections with lambda removes both.
# TD7's SALE encoder is kept, on its own schedule, as the representation learner
# and retains the Scott Fujimoto MIT notice in the root LICENSE.
import copy
import hashlib
import math
import os
from pathlib import Path
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm, PooledRewardNorm, VectorRewardNorm

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))
REWARD_NORMS = {"pooled": PooledRewardNorm, "vector": VectorRewardNorm}
REWARD_CLIP = 10.


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = True
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    num_envs: int = 16
    num_steps: int = 1024
    gamma: float = 0.99
    taylor_order: int = 2
    """2: Q = V + g.d + 0.5(d'Hd - tr H); 1: no curvature head, Q = V + g.d"""
    critic_lambda: float = 0.9
    """Q(lambda) trace weight on G_{t+1} - Q_{t+1}; 0 is one-step expected SARSA"""
    critic_epochs: int = 16
    """passes over the rollout; targets are recomputed from the live nets before each"""
    critic_minibatches: int = 64
    """uniform without-replacement minibatches per epoch; 1 is full batch"""
    critic_lr: float = 3e-4
    critic_weight_decay: float = 0.0
    """decoupled (AdamW) L2 on the critic's weight matrices"""
    encoder_lr: float = 3e-4
    encoder_updates_per_rollout: int = 1024
    encoder_batch_size: int = 256
    reward_norm: str = "pooled"
    """pooled: one return scale for all envs; vector: one per env (PPO's standard)"""
    actor_fisher_damping: float = 0.001
    actor_cg_iterations: int = 80
    actor_cg_tolerance: float = 1e-5
    actor_kl_target: float = 0.03
    actor_kl_margin: float = 1e-6
    actor_kl_backtracks: int = 12
    actor_kl_refinements: int = 8
    actor_gain_trials: int = 4
    clip_coef: float = 0.2
    """old-action ratio diagnostic band; never clips this actor objective"""
    max_grad_norm: float = 0.5
    """Actor only; critic and SALE encoder gradients are unclipped"""
    hidden_dim: int = 256
    zs_dim: int = 256
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "default"
    """CLI compatibility only: CUDA graphs are owned by the manual optimizer trainers"""
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    checkpoint_interval: int = 1000000
    save_model: bool = True
    batch_size: int = 0
    minibatch_size: int = 0
    """critic rows per step, batch_size // critic_minibatches (a remainder is dropped each epoch)"""
    num_iterations: int = 0


def layer_init(layer, std=math.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def avg_l1_norm(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


class Encoder(nn.Module):
    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256):
        super().__init__()
        # state encoder
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)
        # state-action encoder
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

    def zs(self, state):
        zs = F.elu(self.zs1(state))
        zs = F.elu(self.zs2(zs))
        zs = avg_l1_norm(self.zs3(zs))
        return zs

    def zsa(self, zs, action):
        zsa = F.elu(self.zsa1(torch.cat([zs, action], 1)))
        zsa = F.elu(self.zsa2(zsa))
        zsa = self.zsa3(zsa)
        return zsa


class StateNet(nn.Module):
    """v26's TD7 critic trunk on state-only inputs: cat(AvgL1Norm(Linear(obs)), zs) -> ELU MLP -> head."""

    def __init__(self, state_dim, zs_dim, hdim, outputs):
        super().__init__()
        self.s0 = nn.Linear(state_dim, hdim)
        self.l1 = nn.Linear(zs_dim+hdim, hdim)
        self.l2 = nn.Linear(hdim, hdim)
        self.head = nn.Linear(hdim, outputs)

    def forward(self, state, zs):
        hidden = torch.cat((avg_l1_norm(self.s0(state)), zs), 1)
        return self.head(F.elu(self.l2(F.elu(self.l1(hidden)))))


def beta_moments(alpha, beta):
    """Mean and variance of Beta(alpha, beta) on the unit interval."""
    total = alpha+beta
    mean = alpha/total
    return mean, mean*(1-mean)/(total+1)


def whitened_noise(native, alpha, beta):
    """d = (a - mu_b)/sigma_b: zero mean, unit variance, independent per dimension under the behavior law.

    The env action is low + (high-low)*native, so the affine map cancels in d
    (and in m and v below): unit-interval moments give the env-scale quantity.
    """
    mean, variance = beta_moments(alpha, beta)
    return (native-mean)/variance.sqrt()


def taylor_advantage(slope, hessian, noise):
    """Q - V = g.d + 0.5(d'Hd - tr H); hessian None is the first-order model."""
    advantage = (slope*noise).sum(-1)
    if hessian is not None:
        quadratic = torch.einsum("bi,bij,bj->b", noise, hessian, noise)
        advantage = advantage+.5*(quadratic-hessian.diagonal(dim1=-2, dim2=-1).sum(-1))
    return advantage


def taylor_gain(alpha, beta, behavior_mean, behavior_std, slope, hessian):
    """Per-state E_{a~Beta(alpha,beta)}[Q(s,a)] - V(s), exact under the Taylor model.

    With m = (mu - mu_b)/sigma_b and v = var/var_b: E[d] = m and
    E[dd'] = mm' + diag(v), so the gain is g.m + 0.5 m'Hm + 0.5 sum_i H_ii (v_i - 1).
    """
    mean, variance = beta_moments(alpha, beta)
    shift = (mean-behavior_mean)/behavior_std
    gain = (slope*shift).sum(-1)
    if hessian is not None:
        ratio = variance/behavior_std.square()
        gain = gain+.5*torch.einsum("bi,bij,bj->b", shift, hessian, shift)
        gain = gain+.5*(hessian.diagonal(dim1=-2, dim2=-1)*(ratio-1)).sum(-1)
    return gain


def q_lambda_targets(gae_fn, rewards, q, next_values, terminations, truncations, gamma, lam):
    """On-policy Q(lambda) over (T, N) rollout tensors; returns (G, G - Q).

    G_t = r_t + gamma(1-term_t)[V'_t + lam c_t (G_{t+1} - Q_{t+1})], with V'_t the
    value of the true transition observation (a truncation's final observation)
    and c_t = 0 at terminations, truncations and the last step. Subtracting Q_t,
    A_t = G_t - Q_t obeys A_t = delta_t + gamma lam c_t A_{t+1} with
    delta_t = r_t + gamma(1-term_t) V'_t - Q_t, which is exactly ppo_loop's
    explicit-next-value GAE with Q(s_t,a_t) in the value slot, so its returns
    A + Q are G. lam = 0 gives G_t = r_t + gamma(1-term_t) V'_t.
    """
    residuals, targets = gae_fn(rewards, q, terminations, truncations, next_values, gamma, lam)
    return targets, residuals


class TaylorCritic(nn.Module):
    """Separate state-only value and advantage nets; the advantage head starts at zero, so Q = V."""

    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256, order=2):
        super().__init__()
        self.action_dim, self.order = action_dim, order
        pairs = action_dim*(action_dim+1)//2 if order == 2 else 0
        self.value = StateNet(state_dim, zs_dim, hdim, 1)
        self.advantage = StateNet(state_dim, zs_dim, hdim, action_dim+pairs)
        nn.init.zeros_(self.advantage.head.weight)
        nn.init.zeros_(self.advantage.head.bias)
        if order == 2:
            # H[i, j] = H[j, i] = head entry of the unordered pair {i, j}.
            rows, columns = torch.tril_indices(action_dim, action_dim)
            index = torch.empty(action_dim, action_dim, dtype=torch.long)
            index[rows, columns] = index[columns, rows] = torch.arange(pairs)
            self.register_buffer("pair_index", index.flatten(), persistent=False)

    def state_value(self, state, zs):
        return self.value(state, zs).squeeze(-1)

    def terms(self, state, zs):
        """(g, H): slope (B, d) and symmetric curvature (B, d, d), None at order 1."""
        output = self.advantage(state, zs)
        d = self.action_dim
        if self.order == 1:
            return output, None
        return output[:, :d], output[:, d:].index_select(1, self.pair_index).view(-1, d, d)

    def forward(self, state, zs, noise):
        """(Q(s,a), V(s)) for whitened behavior noise."""
        value = self.state_value(state, zs)
        return value+taylor_advantage(*self.terms(state, zs), noise), value


class ZsActor(nn.Sequential):
    """v21's Linear/Tanh/Linear/Tanh/Linear actor; the second Linear reads cat(hidden1, zs)."""

    def forward(self, observations, zs):
        hidden = self[1](self[0](observations))
        return self[4](self[3](self[2](torch.cat((hidden, zs), -1))))


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("the Beta actor requires a Box action space")
        low, high = np.asarray(space.low).reshape(-1), np.asarray(space.high).reshape(-1)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("action bounds must be finite and strictly ordered")
        self.action_shape = tuple(space.shape)
        self.action_dim = d = int(np.prod(space.shape))
        self.state_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32))
        self.register_buffer("log_action_scale", (self.action_high-self.action_low).log())
        # zs is a detached input from actor_encoder, never a gradient path.
        self.actor = ZsActor(
            layer_init(nn.Linear(self.state_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64+args.zs_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 2*d), std=0.01),
        )
        self.critic = TaylorCritic(self.state_dim, d, args.zs_dim, args.hidden_dim, args.taylor_order)
        self.encoder = Encoder(self.state_dim, d, args.zs_dim, args.hidden_dim)
        # The critic's state features: the learning encoder as of the start of this rollout's fit.
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        # The actor's zs snapshot. Fixed-encoder refreshes must not change the
        # behavior law; only ActorTrainer moves it, inside the KL budget.
        self.actor_encoder = copy.deepcopy(self.encoder).requires_grad_(False)

    def policy(self, observations, zs=None):
        zs = self.actor_encoder.zs(observations) if zs is None else zs
        return (1.0+F.softplus(self.actor(observations, zs))).chunk(2, -1)


class TrackingObsNorm(PooledObsNorm):
    """Retain raw current observations, including warmup's scheduled row resets."""

    def __init__(self, num_envs, obs_shape):
        super().__init__(num_envs, obs_shape)
        self.raw = np.empty((num_envs,) + tuple(obs_shape), dtype=np.float32)

    def normalize(self, observations, rows=None, out_dtype=np.float32):
        self.raw[slice(None) if rows is None else rows] = observations
        return super().normalize(observations, rows=rows, out_dtype=out_dtype)


class ZsHostActor:
    """Host rollout actor: native mirrors for every Linear, NumPy for ELU/AvgL1Norm/concat.

    The shared host graph has no ELU, AvgL1Norm or concatenation, so each SALE
    zs Linear is its own native mirror (the fused kernel is ~3x OpenBLAS on
    16x256x256) with ELU/AvgL1Norm applied in place on its permanent output,
    and tanh(l0(obs)) and zs are written into one preallocated (rows, 64+zs_dim)
    buffer read by the native Linear/Tanh/Linear tail. refresh() re-reads the
    actor AND the actor-encoder snapshot. The returned logits are a permanent
    buffer, like every host mirror's.
    """

    def __init__(self, actor, encoder, num_envs):
        self.head = make_host_mirror(nn.Sequential(actor[0], actor[1]), num_envs)
        self.encoder = tuple(make_host_mirror(nn.Sequential(layer), num_envs)
                             for layer in (encoder.zs1, encoder.zs2, encoder.zs3))
        self.tail = make_host_mirror(nn.Sequential(*actor[2:]), num_envs)
        width = actor[0].out_features
        self.joint = np.empty((num_envs, width+encoder.zs3.out_features), dtype=np.float32)
        self.hidden, self.zs = self.joint[:, :width], self.joint[:, width:]
        self.negative = np.empty((num_envs, encoder.zs1.out_features), dtype=np.float32)
        self.magnitude = np.empty((num_envs, encoder.zs3.out_features), dtype=np.float32)
        self.scale = np.empty((num_envs, 1), dtype=np.float32)
        self.refresh()

    def refresh(self):
        for mirror in (self.head, *self.encoder, self.tail):
            mirror.refresh()

    def _elu(self, values):
        # elu(x) = max(x, 0) + expm1(min(x, 0)), exact on both branches.
        np.minimum(values, np.float32(0), out=self.negative)
        np.expm1(self.negative, out=self.negative)
        np.maximum(values, np.float32(0), out=values)
        np.add(values, self.negative, out=values)

    def __call__(self, observations):
        np.copyto(self.hidden, self.head(observations))
        first, second, third = self.encoder
        latent = first(observations)
        self._elu(latent)
        latent = second(latent)
        self._elu(latent)
        latent = third(latent)
        np.abs(latent, out=self.magnitude)
        np.mean(self.magnitude, axis=1, keepdims=True, out=self.scale)
        np.maximum(self.scale, np.float32(1e-8), out=self.scale)
        np.divide(latent, self.scale, out=self.zs)
        return self.tail(self.joint)


def raw_transition_observations(raw_next, terminations, truncations, infos):
    """Replace autoreset states with the final states that generated each reward."""
    if not (np.count_nonzero(terminations) or np.count_nonzero(truncations)):
        return raw_next
    transition = np.array(raw_next, copy=True)
    finals, masks = infos.get("final_observation"), infos.get("_final_observation")
    if finals is None:
        raise RuntimeError("completed transition missing final_observation")
    for index in np.flatnonzero(np.logical_or(terminations, truncations)):
        if (masks is not None and not masks[index]) or finals[index] is None:
            raise RuntimeError(f"completed environment {index} missing final observation")
        transition[index] = finals[index]
    return transition


def canonical_observation_pairs(raw_observations, raw_next_observations, env_ids, obs_means, obs_scales):
    """The exact same frozen end-of-rollout coordinates used by critic fitting."""
    env = env_ids.flatten().long()
    observations = ((raw_observations-obs_means[env])/obs_scales[env]).clamp(-10., 10.)
    next_observations = ((raw_next_observations-obs_means[env])/obs_scales[env]).clamp(-10., 10.)
    return observations, next_observations


def critic_decay_groups(critic, weight_decay):
    """AdamW groups: decoupled L2 on every weight matrix, never on biases."""
    parameters = list(critic.parameters())
    return [{"params": [p for p in parameters if p.ndim > 1], "weight_decay": weight_decay},
            {"params": [p for p in parameters if p.ndim <= 1], "weight_decay": 0.}]


class CriticTrainer:
    """Epochs of captured MSE steps on Q(lambda) targets recomputed from the live nets, plus the SALE fit.

    load_rollout() stages one rollout in canonical critic coordinates and
    refreshes the fixed encoder (once per rollout, before either fit), so the
    critic's zs are constants of the phase and are cached. fit_critic() runs
    critic_epochs x critic_minibatches steps; fit_encoder() runs v26's
    dynamics-consistency update on its own schedule.
    """
    metric_names = (
        "critic_loss", "critic_loss_first_epoch", "critic_loss_last_epoch", "critic_grad_norm",
        "target_shift_rms", "prefit_target_explained_variance", "prefit_value_explained_variance",
        "prefit_residual_rms", "target_explained_variance", "value_explained_variance",
        "residual_rms", "q_mean", "target_mean", "advantage_rms", "g_rms",
        "h_diag_mean", "h_diag_rms", "h_offdiag_rms",
    )
    encoder_metric_names = ("encoder_loss", "encoder_grad_norm")

    def __init__(self, agent, args, device):
        self.agent, self.args, self.device = agent, args, device
        self.shape = (args.num_steps, args.num_envs)
        rows, d = args.batch_size, agent.action_dim
        self.encoder_parameters = tuple(agent.encoder.parameters())
        self.critic_parameters = tuple(agent.critic.parameters())
        self.encoder_optimizer = torch.optim.Adam(self.encoder_parameters, lr=args.encoder_lr,
                                                   fused=True, eps=1e-8)
        self.critic_optimizer = torch.optim.AdamW(critic_decay_groups(agent.critic, args.critic_weight_decay),
                                                   lr=args.critic_lr, fused=True, eps=1e-8)
        self.obs_means = torch.zeros(args.num_envs, agent.state_dim, device=device)
        self.obs_scales = torch.ones_like(self.obs_means)
        self.reward_scales = torch.ones(args.num_envs, device=device)
        self.observations = torch.zeros(rows, agent.state_dim, device=device)
        self.next_observations = torch.zeros_like(self.observations)
        self.actions = torch.zeros(rows, d, device=device)
        self.noise = torch.zeros(rows, d, device=device)
        self.zs = torch.zeros(rows, args.zs_dim, device=device)
        self.next_zs = torch.zeros_like(self.zs)
        self.rewards = torch.zeros(self.shape, device=device)
        self.terminations = torch.zeros(self.shape, device=device)
        self.truncations = torch.zeros(self.shape, device=device)
        self.targets = torch.zeros(rows, device=device)
        self.slope = torch.zeros(rows, d, device=device)
        self.hessian = torch.zeros(rows, d, d, device=device) if args.taylor_order == 2 else None
        self.permutation = torch.arange(rows, device=device)
        self.window = torch.arange(args.minibatch_size, device=device)
        self.cursor = self.window.clone()
        self.step_metrics = torch.zeros(2, device=device)
        self.encoder_step_metrics = torch.zeros(2, device=device)
        self.generator = torch.Generator(device=device).manual_seed(args.seed+2)
        self.updates, self.encoder_updates, self.encoder_version = 0, 0, 0
        self.reward_clip_fraction = torch.zeros((), device=device)
        self.graphs = None
        self.gae_fn = make_gae_fn(args)
        compiled = graph_compile if args.compile else (lambda fn: fn)
        self.encoder_loss_fn = compiled(self._encoder_loss)
        self.critic_loss_fn = compiled(self._critic_loss)
        self.evaluate_fn = compiled(self._evaluate)

    def set_normalizers(self, observations, rewards):
        self.obs_means.copy_(torch.as_tensor(observations.means, device=self.device, dtype=torch.float32))
        self.obs_scales.copy_(torch.as_tensor(np.sqrt(observations.variances+observations.epsilon),
                                               device=self.device, dtype=torch.float32))
        self.reward_scales.copy_(torch.as_tensor(np.sqrt(rewards.variances+rewards.epsilon),
                                                  device=self.device, dtype=torch.float32))

    @torch.no_grad()
    def load_rollout(self, fields, terminations, truncations):
        """Stage a (T, N, ...) rollout; call set_normalizers() with the end-of-rollout statistics first.

        Every reward of the rollout is divided by its env's end-of-rollout
        return scale (and clipped like VectorRewardNorm), so the trace sums one
        coherent unit rather than the scale each step happened to be drawn at.
        """
        self.agent.fixed_encoder.load_state_dict(self.agent.encoder.state_dict())
        self.encoder_version += 1
        observations, next_observations = canonical_observation_pairs(
            fields["raw_observations"].flatten(0, 1), fields["raw_next"].flatten(0, 1),
            fields["env_ids"].flatten(0, 1), self.obs_means, self.obs_scales,
        )
        native = fields["native_actions"].flatten(0, 1)
        self.observations.copy_(observations)
        self.next_observations.copy_(next_observations)
        self.actions.copy_(2*native-1)
        self.noise.copy_(whitened_noise(native, fields["behavior_alpha"].flatten(0, 1),
                                        fields["behavior_beta"].flatten(0, 1)))
        unclipped = fields["raw_rewards"].view(self.shape)/self.reward_scales
        self.rewards.copy_(unclipped.clamp(-REWARD_CLIP, REWARD_CLIP))
        self.reward_clip_fraction.copy_((self.rewards != unclipped).float().mean())
        self.terminations.copy_(terminations)
        self.truncations.copy_(truncations)
        self.zs.copy_(self.agent.fixed_encoder.zs(self.observations))
        self.next_zs.copy_(self.agent.fixed_encoder.zs(self.next_observations))

    def _evaluate(self):
        critic = self.agent.critic
        slope, hessian = critic.terms(self.observations, self.zs)
        value = critic.state_value(self.observations, self.zs)
        q = value+taylor_advantage(slope, hessian, self.noise)
        return q, value, critic.state_value(self.next_observations, self.next_zs), slope, hessian

    @torch.no_grad()
    def refresh_targets(self):
        """Recompute every row's Q(lambda) target from the live nets; returns (Q, V, g, H) of the rollout."""
        q, value, next_value, slope, hessian = self.evaluate_fn()
        targets, _ = q_lambda_targets(
            self.gae_fn, self.rewards, q.view(self.shape), next_value.view(self.shape),
            self.terminations, self.truncations, self.args.gamma, self.args.critic_lambda,
        )
        self.targets.copy_(targets.flatten())
        return q, value, slope, hessian

    def _fit_statistics(self, q, value):
        return (explained_variance(q, self.targets), explained_variance(value, self.targets),
                (self.targets-q).square().mean().sqrt())

    def _encoder_loss(self, observations, actions, next_observations):
        with torch.no_grad():
            target = self.agent.encoder.zs(next_observations)
        prediction = self.agent.encoder.zsa(self.agent.encoder.zs(observations), actions)
        return F.mse_loss(prediction, target)

    def _critic_loss(self, observations, zs, noise, targets):
        q, _ = self.agent.critic(observations, zs, noise)
        return F.mse_loss(q, targets)

    def _critic_step(self):
        indices = self.permutation.index_select(0, self.cursor)
        # Wraps only during capture warmup; every epoch restarts the window at zero.
        self.cursor.add_(self.args.minibatch_size).remainder_(self.args.batch_size)
        self.critic_optimizer.zero_grad(set_to_none=False)
        loss = self.critic_loss_fn(
            self.observations.index_select(0, indices), self.zs.index_select(0, indices),
            self.noise.index_select(0, indices), self.targets.index_select(0, indices),
        )
        loss.backward()
        norm = nn.utils.get_total_norm(
            [p.grad for p in self.critic_parameters if p.grad is not None], foreach=True,
        )
        self.critic_optimizer.step()
        with torch.no_grad():
            self.step_metrics.copy_(torch.stack((loss.detach(), norm)))

    def _encoder_step(self):
        indices = torch.randint(self.args.batch_size, (self.args.encoder_batch_size,), device=self.device)
        self.encoder_optimizer.zero_grad(set_to_none=False)
        loss = self.encoder_loss_fn(
            self.observations.index_select(0, indices), self.actions.index_select(0, indices),
            self.next_observations.index_select(0, indices),
        )
        loss.backward()
        norm = nn.utils.get_total_norm(
            [p.grad for p in self.encoder_parameters if p.grad is not None], foreach=True,
        )
        self.encoder_optimizer.step()
        with torch.no_grad():
            self.encoder_step_metrics.copy_(torch.stack((loss.detach(), norm)))

    @torch.enable_grad()
    def capture(self):
        self.graphs = capture_steps(
            [self._critic_step, self._encoder_step],
            optimizers=[self.critic_optimizer, self.encoder_optimizer],
            state_tensors=[self.cursor, self.step_metrics, self.encoder_step_metrics],
        )

    def fit_critic(self):
        """critic_epochs passes; returns metric_names as one device tensor (no host sync)."""
        args = self.args
        if self.graphs is None:
            self.refresh_targets()  # warmup reads the staged targets
            self.capture()
        total, first, last = (torch.zeros_like(self.step_metrics) for _ in range(3))
        for epoch in range(args.critic_epochs):
            q, value, _, _ = self.refresh_targets()
            if epoch == 0:
                prefit = self._fit_statistics(q, value)
                initial_targets = self.targets.clone()
            self.permutation.copy_(torch.randperm(args.batch_size, device=self.device, generator=self.generator))
            self.cursor.copy_(self.window)
            last.zero_()
            for _ in range(args.critic_minibatches):
                self.graphs[0].replay()
                last.add_(self.step_metrics)
            total.add_(last)
            if epoch == 0:
                first.copy_(last)
            self.updates += args.critic_minibatches
        with torch.no_grad():
            # Post-fit: self-consistent targets and the (g, H) the actor will ascend.
            q, value, slope, hessian = self.refresh_targets()
            self.slope.copy_(slope)
            advantage = q-value
            diagonal_mean = diagonal_rms = offdiagonal_rms = torch.zeros((), device=self.device)
            if hessian is not None:
                self.hessian.copy_(hessian)
                diagonal = hessian.diagonal(dim1=-2, dim2=-1)
                d = diagonal.shape[-1]
                diagonal_mean, diagonal_rms = diagonal.mean(), diagonal.square().mean().sqrt()
                offdiagonal = (hessian.square().sum((-2, -1))-diagonal.square().sum(-1)).mean()
                offdiagonal_rms = (offdiagonal/max(1, d*(d-1))).sqrt()
            steps = args.critic_epochs*args.critic_minibatches
            return torch.stack((
                total[0]/steps, first[0]/args.critic_minibatches, last[0]/args.critic_minibatches,
                total[1]/steps, (self.targets-initial_targets).square().mean().sqrt(),
                *prefit, *self._fit_statistics(q, value), q.mean(), self.targets.mean(),
                advantage.square().mean().sqrt(), slope.square().mean().sqrt(),
                diagonal_mean, diagonal_rms, offdiagonal_rms,
            ))

    def fit_encoder(self):
        """v26's SALE dynamics-consistency update, uniform rows; the fixed encoder is not touched here."""
        if self.graphs is None:
            self.refresh_targets()
            self.capture()
        total = torch.zeros_like(self.encoder_step_metrics)
        for _ in range(self.args.encoder_updates_per_rollout):
            self.graphs[1].replay()
            total.add_(self.encoder_step_metrics)
        self.encoder_updates += self.args.encoder_updates_per_rollout
        return total/max(1, self.args.encoder_updates_per_rollout)


def taylor_actor_loss(agent, observations, zs, old_native, old_logprobs,
                      behavior_mean, behavior_std, slope, hessian, args):
    """Negative closed-form J(theta) in FP64 (g, H constants); stored actions only diagnose drift."""
    alpha, beta = agent.policy(observations, zs)
    loss = -taylor_gain(alpha.double(), beta.double(), behavior_mean, behavior_std, slope, hessian).mean()
    with torch.no_grad():
        distribution = Beta(alpha, beta, validate_args=False)
        entropy = (distribution.entropy()+agent.log_action_scale).sum(-1).mean()
        logratio = (distribution.log_prob(old_native)-agent.log_action_scale).sum(-1)-old_logprobs
        ratio = logratio.exp()
        approximate_kl = ((ratio-1)-logratio).mean()
        # This is an old-action ratio diagnostic, never a clipping operator.
        outside_ratio_band = ((ratio-1).abs() > args.clip_coef).float().mean()
    return loss, torch.stack((loss.detach(), entropy.double(), approximate_kl.double(),
                              outside_ratio_band.double()))


def flat_actor(parameters):
    return torch.cat([parameter.flatten() for parameter in parameters])


def split_actor(vector, parameters):
    result, offset = [], 0
    for parameter in parameters:
        result.append(vector[offset:offset+parameter.numel()].view_as(parameter))
        offset += parameter.numel()
    return result


def analytic_beta_fisher_product(observations, joint1, hidden2, softplus_slope,
                                 weights, aa, bb, cross, vector):
    """J^T I_Beta J v for the state-mean joint policy, without an AD graph.

    All weights/activations belong to one frozen reference actor. The two Beta
    factors are paired per physical action, then summed over action dimensions.
    joint1 = cat(hidden1, zs) is the second Linear's input; zs is a constant, so
    it only feeds that layer's weight tangent/gradient, never the chain below.
    """
    dtype = observations.dtype
    w0, b0, w2, b2, w4, b4 = weights
    dw0, db0, dw2, db2, dw4, db4 = split_actor(vector.to(dtype), weights)
    width = w0.shape[0]
    hidden1, w2_hidden = joint1[:, :width], w2[:, :width]
    tangent1 = (1-hidden1.square())*F.linear(observations, dw0, db0)
    tangent2 = (1-hidden2.square())*(F.linear(tangent1, w2_hidden)+F.linear(joint1, dw2, db2))
    logits_tangent = F.linear(tangent2, w4)+F.linear(hidden2, dw4, db4)
    da, db = (softplus_slope*logits_tangent).chunk(2, -1)
    da, db = da.double(), db.double()
    ga = ((aa*da+cross*db)/observations.shape[0]).to(dtype)
    gb = ((cross*da+bb*db)/observations.shape[0]).to(dtype)
    reverse4 = torch.cat((ga, gb), -1)*softplus_slope
    reverse2 = (reverse4@w4)*(1-hidden2.square())
    reverse0 = (reverse2@w2_hidden)*(1-hidden1.square())
    return flat_actor((reverse0.T@observations, reverse0.sum(0),
                       reverse2.T@joint1, reverse2.sum(0),
                       reverse4.T@hidden2, reverse4.sum(0))).to(vector.dtype)


class ActorTrainer:
    """Exact full-rollout gradient of the closed-form J and a frozen-metric natural trust step.

    The gradient and GPU-masked CG iterations are manually captured. There is
    no actor optimizer, stateful preconditioner, actor LR or LR annealing, and
    no action sampling: J, its gradient and the gain gate are deterministic.
    """
    def __init__(self, agent, args, device):
        self.agent, self.args, self.device = agent, args, device
        self.parameters = tuple(agent.actor.parameters())
        if len(self.parameters) != 6 or not all(isinstance(agent.actor[i], nn.Linear) for i in (0, 2, 4)):
            raise ValueError("the analytic Fisher requires the standard Linear/Tanh/Linear/Tanh/Linear actor")
        self.optimizer = None
        dtype, rows, d = self.parameters[0].dtype, args.batch_size, agent.action_dim
        self.observations = torch.empty(rows, agent.state_dim, device=device, dtype=dtype)
        self.native_actions = torch.empty(rows, d, device=device, dtype=dtype)
        self.old_logprobs = torch.empty(rows, device=device, dtype=dtype)
        # The Taylor model of the rollout, in FP64 so J(behavior) cancels to rounding.
        self.behavior_mean = torch.empty(rows, d, device=device, dtype=torch.float64)
        self.behavior_std = torch.empty_like(self.behavior_mean)
        self.slope = torch.empty_like(self.behavior_mean)
        self.hessian = (torch.empty(rows, d, d, device=device, dtype=torch.float64)
                        if args.taylor_order == 2 else None)
        size = sum(p.numel() for p in self.parameters)
        self.gradient_sum = torch.zeros(size, device=device, dtype=torch.float64)
        self.metrics_history = torch.zeros(1, 4, device=device, dtype=torch.float64)
        self.gradient_norms = torch.zeros(1, device=device, dtype=torch.float64)
        self.base_weights = tuple(p.detach().clone() for p in self.parameters)
        self.rollback_weights = tuple(p.detach().clone() for p in self.parameters)
        self.snapshot_parameters = tuple(agent.actor_encoder.parameters())
        self.rollback_snapshot = tuple(p.detach().clone() for p in self.snapshot_parameters)
        self.snapshot_version, self.zs_report = 0, {}
        self.actor_zs = torch.empty(rows, args.zs_dim, device=device, dtype=dtype)
        self.joint1 = torch.empty(rows, agent.actor[2].in_features, device=device, dtype=dtype)
        self.hidden2 = torch.empty(rows, agent.actor[2].out_features, device=device, dtype=dtype)
        self.softplus_slope = torch.empty(rows, 2*d, device=device, dtype=dtype)
        self.aa = torch.empty(rows, d, device=device, dtype=torch.float64)
        self.bb, self.cross = torch.empty_like(self.aa), torch.empty_like(self.aa)
        self.cg_x = torch.zeros(size, device=device, dtype=torch.float64)
        self.cg_residual, self.cg_direction = torch.zeros_like(self.cg_x), torch.zeros_like(self.cg_x)
        self.cg_squared = torch.zeros((), device=device, dtype=torch.float64)
        self.cg_initial_squared = torch.zeros_like(self.cg_squared)
        self.cg_active = torch.zeros((), device=device, dtype=torch.bool)
        self.cg_failed = torch.zeros_like(self.cg_active)
        self.cg_count = torch.zeros((), device=device, dtype=torch.long)
        self.probe_vector, self.probe_result = torch.zeros_like(self.cg_x), torch.zeros_like(self.cg_x)
        self.graphs = None
        self.last_report = {}
        self.policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        def objective():
            return taylor_actor_loss(agent, self.observations, self.actor_zs, self.native_actions,
                                     self.old_logprobs, self.behavior_mean, self.behavior_std,
                                     self.slope, self.hessian, args)
        self.objective = graph_compile(objective) if args.compile else objective
        def product(vector):
            return analytic_beta_fisher_product(self.observations, self.joint1, self.hidden2,
                                                self.softplus_slope, self.base_weights,
                                                self.aa, self.bb, self.cross, vector)
        self.fisher_product = graph_compile(product) if args.compile else product

    @torch.no_grad()
    def load_rollout(self, observations, native_actions, old_logprobs, old_alpha, old_beta, slope, hessian=None):
        self.observations.copy_(observations)
        self.native_actions.copy_(native_actions)
        self.old_logprobs.copy_(old_logprobs)
        mean, variance = beta_moments(old_alpha.double(), old_beta.double())
        self.behavior_mean.copy_(mean)
        self.behavior_std.copy_(variance.sqrt())
        self.slope.copy_(slope)
        if self.hessian is not None:
            self.hessian.copy_(hessian)
        self.gradient_sum.zero_()
        self.metrics_history.zero_()
        self.gradient_norms.zero_()
        self._load_basis()

    @torch.no_grad()
    def _load_basis(self):
        """Cache the current snapshot's zs and the Fisher reference actor's activations."""
        self.actor_zs.copy_(self.agent.actor_encoder.zs(self.observations))
        for saved, parameter in zip(self.base_weights, self.parameters):
            saved.copy_(parameter)
        w0, b0, w2, b2, w4, b4 = self.base_weights
        width = w0.shape[0]
        self.joint1[:, :width].copy_(F.linear(self.observations, w0, b0).tanh())
        self.joint1[:, width:].copy_(self.actor_zs)
        self.hidden2.copy_(F.linear(self.joint1, w2, b2).tanh())
        logits = F.linear(self.hidden2, w4, b4)
        self.softplus_slope.copy_(torch.where(logits > 20, torch.ones_like(logits), logits.sigmoid()))
        alpha, beta = (1+F.softplus(logits)).double().chunk(2, -1)
        common = -torch.polygamma(1, alpha+beta)
        self.cross.copy_(common)
        self.aa.copy_(torch.polygamma(1, alpha)+common)
        self.bb.copy_(torch.polygamma(1, beta)+common)

    def _gradient_step(self):
        loss, metrics = self.objective()
        gradient = flat_actor(torch.autograd.grad(loss, self.parameters))
        with torch.no_grad():
            self.gradient_sum.copy_(-gradient.double())
            self.metrics_history.copy_(metrics.unsqueeze(0))

    def _cg_step(self):
        product = self.fisher_product(self.cg_direction)+self.args.actor_fisher_damping*self.cg_direction
        curvature = self.cg_direction@product
        valid = torch.isfinite(curvature) & (curvature > 0)
        running = self.cg_active & valid
        denominator = torch.where(running, curvature, torch.ones_like(curvature))
        step = torch.where(running, self.cg_squared/denominator, torch.zeros_like(curvature))
        self.cg_x.add_(torch.where(running, step*self.cg_direction, torch.zeros_like(self.cg_direction)))
        self.cg_residual.sub_(torch.where(running, step*product, torch.zeros_like(product)))
        next_squared = self.cg_residual@self.cg_residual
        continuing = running & (next_squared > self.args.actor_cg_tolerance**2*self.cg_initial_squared)
        ratio = next_squared/self.cg_squared.clamp_min(1e-300)
        self.cg_direction.copy_(torch.where(continuing, self.cg_residual+ratio*self.cg_direction,
                                           torch.zeros_like(self.cg_direction)))
        self.cg_squared.copy_(next_squared)
        self.cg_failed.logical_or_(self.cg_active & ~valid)
        self.cg_count.add_(self.cg_active.long())
        self.cg_active.copy_(continuing)

    @torch.no_grad()
    def _probe_step(self):
        self.probe_result.copy_(self.fisher_product(self.probe_vector))

    @torch.enable_grad()
    def capture(self):
        self.graphs = capture_steps(
            [self._gradient_step, self._cg_step, self._probe_step], optimizers=[],
            state_tensors=[self.gradient_sum, self.metrics_history, self.gradient_norms,
                           self.cg_x, self.cg_residual, self.cg_direction, self.cg_squared,
                           self.cg_initial_squared, self.cg_active, self.cg_failed,
                           self.cg_count, self.probe_vector, self.probe_result],
        )

    @torch.no_grad()
    def solve(self, gradient):
        """Return an approximate damped natural direction and true residual."""
        self.cg_x.zero_()
        self.cg_residual.copy_(gradient)
        self.cg_direction.copy_(gradient)
        self.cg_initial_squared.copy_(gradient@gradient)
        self.cg_squared.copy_(self.cg_initial_squared)
        self.cg_active.copy_(self.cg_initial_squared > 0)
        self.cg_failed.zero_()
        self.cg_count.zero_()
        for _ in range(self.args.actor_cg_iterations):
            self.graphs[1].replay()
        self.probe_vector.copy_(self.cg_x)
        self.graphs[2].replay()
        true_residual = gradient-(self.probe_result+self.args.actor_fisher_damping*self.cg_x)
        relative = true_residual.norm()/gradient.norm().clamp_min(1e-300)
        return self.cg_x, self.probe_result, relative

    @torch.no_grad()
    def _set_candidate(self, direction, scale):
        parts = split_actor(direction, self.parameters)
        for parameter, base, tangent in zip(self.parameters, self.rollback_weights, parts):
            parameter.copy_(base+scale*tangent.to(parameter.dtype))

    @torch.no_grad()
    def _restore_actor(self):
        for parameter, saved in zip(self.parameters, self.rollback_weights):
            parameter.copy_(saved)

    @torch.no_grad()
    def _restore_snapshot(self):
        for parameter, saved in zip(self.snapshot_parameters, self.rollback_snapshot):
            parameter.copy_(saved)
        self._load_basis()  # keep cached zs/Fisher basis consistent with the live snapshot

    @torch.no_grad()
    def _switch_snapshot(self, old_alpha, old_beta, limit):
        """Adopt the critic's current fixed encoder for zs iff the switch alone fits the budget.

        Returns (KL(behavior || theta_old with new zs), adopted). The previous
        snapshot is saved so a later rejection can restore the behavior law.
        """
        for saved, parameter in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(parameter)
        current = self.agent.fixed_encoder
        alpha, beta = self.policy_statistics(self.observations, current.zs(self.observations))
        switch_kl = float(exact_beta_kl(old_alpha, old_beta, alpha, beta))
        adopted = math.isfinite(switch_kl) and switch_kl <= limit
        if adopted:
            for parameter, value in zip(self.snapshot_parameters, current.parameters()):
                parameter.copy_(value)
            self._load_basis()
        return switch_kl, adopted

    def _policy(self):
        return self.policy_statistics(self.observations, self.actor_zs)

    @torch.no_grad()
    def _candidate_kl(self, direction, scale, old_alpha, old_beta):
        self._set_candidate(direction, scale)
        alpha, beta = self._policy()
        return float(exact_beta_kl(old_alpha, old_beta, alpha, beta))

    @torch.no_grad()
    def expected_gain(self, alpha, beta):
        """J at these concentrations: the model's exact expected-Q gain over the behavior law."""
        return float(taylor_gain(alpha.double(), beta.double(), self.behavior_mean, self.behavior_std,
                                 self.slope, self.hessian).mean())

    def controller_state_dict(self):
        return {"kind": "damped_analytic_Beta_Fisher_natural_step", "last_report": self.last_report,
                "optimizer": None, "budget_schedule": "fixed_joint_KL_no_actor_LR_or_LR_annealing",
                "limit": self.args.actor_kl_target, "numerical_margin": self.args.actor_kl_margin,
                "fisher_states": self.args.batch_size, "damping": self.args.actor_fisher_damping,
                "kl_direction": "stored_behavior_Beta||candidate_Beta", "kl_scope": "joint_full_rollout_state_mean",
                "fisher_basis": "cached_reference_actor_at_fixed_historical_policy_states",
                "gain_check": "accept only closed-form Taylor J(candidate) > 0 on the rollout states",
                "expected_q_gradient": self.gradient_sum,
                "natural_direction": self.cg_x, "fisher_times_direction": self.probe_result,
                "fisher_reference_actor": {name: value for (name, _), value in zip(self.agent.actor.named_parameters(), self.base_weights)},
                "rollback": "restore actor parameters and zs snapshot in place; no actor optimizer/moments exist",
                "zs_snapshot_rule": "switch to current fixed encoder iff KL(behavior||theta_old,new zs) fits; "
                                    "step, line search and gain gate run from the switched point against behavior; "
                                    "if neither that step nor the switch alone has J > 0, retry from the old snapshot",
                "zs_snapshot_version": self.snapshot_version, "zs_report": self.zs_report}

    @torch.no_grad()
    def _trust_step(self, old_alpha, old_beta, limit, start_kl):
        """One natural step from the loaded basis; installs it iff it fits the KL budget with J > 0."""
        for saved, parameter in zip(self.rollback_weights, self.parameters):
            saved.copy_(parameter)
        self.graphs[0].replay()
        raw_norm = self.gradient_sum.norm()
        self.gradient_norms[0].copy_(raw_norm)
        gradient = self.gradient_sum*(self.args.max_grad_norm/(raw_norm+1e-6)).clamp(max=1)
        direction, fisher_direction, residual = self.solve(gradient)
        budget = limit-start_kl
        quadratic, linear = float(direction@fisher_direction), float(gradient@direction)
        accepted, scale, gain, attempts = False, 0., 0., []
        if (math.isfinite(quadratic) and quadratic > 0 and math.isfinite(linear) and linear > 0 and budget > 0):
            proposed = math.sqrt(2*budget/quadratic)
            feasible, upper = None, None
            for _ in range(self.args.actor_kl_backtracks):
                measured = self._candidate_kl(direction, proposed, old_alpha, old_beta)
                attempts.append({"phase": "backtrack", "scale": proposed, "joint_kl": measured})
                if math.isfinite(measured) and measured <= limit:
                    feasible = proposed
                    break
                upper = proposed
                excess = measured-start_kl
                proposed *= min(.9, math.sqrt(budget/excess)) if math.isfinite(measured) and excess > 0 else .5
            if feasible is not None and upper is None:
                for _ in range(4):
                    proposed = feasible*2
                    measured = self._candidate_kl(direction, proposed, old_alpha, old_beta)
                    attempts.append({"phase": "expand", "scale": proposed, "joint_kl": measured})
                    if not math.isfinite(measured) or measured > limit:
                        upper = proposed
                        break
                    feasible = proposed
            if feasible is not None and upper is not None:
                for _ in range(self.args.actor_kl_refinements):
                    midpoint = (feasible+upper)/2
                    measured = self._candidate_kl(direction, midpoint, old_alpha, old_beta)
                    attempts.append({"phase": "refine", "scale": midpoint, "joint_kl": measured})
                    if math.isfinite(measured) and measured <= limit:
                        feasible = midpoint
                    else:
                        upper = midpoint
            if feasible is not None:
                scale = feasible
                for _ in range(self.args.actor_gain_trials):
                    measured = self._candidate_kl(direction, scale, old_alpha, old_beta)
                    fits = math.isfinite(measured) and measured <= limit
                    gain = self.expected_gain(*self._policy()) if fits else math.nan
                    attempts.append({"phase": "gain", "scale": scale, "joint_kl": measured, "gain": gain})
                    if fits and math.isfinite(gain) and gain > 0:
                        accepted = True
                        break
                    scale *= .5
        if not accepted:
            self._restore_actor()
            scale, gain = 0., 0.
        return {"accepted": accepted, "scale": scale, "gain": gain, "attempts": attempts,
                "quadratic": quadratic, "linear": linear, "residual": float(residual),
                "raw_norm": float(raw_norm), "applied_norm": float(gradient.norm()),
                "cg_iterations": int(self.cg_count), "cg_failed": int(self.cg_failed)}

    @torch.no_grad()
    def train_rollout(self, observations, native_actions, old_logprobs, old_alpha, old_beta,
                      slope, hessian=None, encoder_version=None):
        self.load_rollout(observations, native_actions, old_logprobs, old_alpha, old_beta, slope, hessian)
        limit = self.args.actor_kl_target-self.args.actor_kl_margin
        initial_kl = float(exact_beta_kl(old_alpha, old_beta, *self._policy()))
        if not math.isfinite(initial_kl) or initial_kl > limit:
            raise ValueError("stored behavior law is outside the actor's joint KL budget at initialization")
        if self.graphs is None:
            self.capture()
        # The candidate family is (theta_old + t*d, new zs): the switch is part
        # of every candidate's measured KL and of its J. Without a switch the
        # start point is the behavior law itself (offset 0, J = 0).
        switch_kl, switched = self._switch_snapshot(old_alpha, old_beta, limit)
        step = self._trust_step(old_alpha, old_beta, limit, switch_kl if switched else 0.)
        attempts, switch_only, retried = step["attempts"], False, False
        if switched and not step["accepted"]:
            # The switch alone fits the budget; keep it under the same gain gate.
            gain = self.expected_gain(*self._policy())
            switch_only = math.isfinite(gain) and gain > 0
            attempts.append({"phase": "switch_only", "scale": 0., "joint_kl": switch_kl, "gain": gain})
            if switch_only:
                step["gain"] = gain
            else:
                # The new zs costs J: spend the whole budget on a step from the behavior law instead.
                self._restore_snapshot()
                switched, retried = False, True
                step = self._trust_step(old_alpha, old_beta, limit, 0.)
                attempts += step["attempts"]
        accepted = step["accepted"]
        changed = switched and encoder_version != self.snapshot_version
        if switched and encoder_version is not None:
            self.snapshot_version = encoder_version
        # Recompute zs from the live snapshot: the final law is measured, not assumed.
        alpha, beta = self.policy_statistics(self.observations)
        joint = float(exact_beta_kl(old_alpha, old_beta, alpha, beta))
        self.zs_report = {
            "zs_switch_kl": switch_kl, "zs_switch_accepted": int(switched),
            "zs_switch_only": int(switch_only), "zs_switch_changed": int(changed),
            "zs_switch_feasible": int(math.isfinite(switch_kl) and switch_kl <= limit),
            "zs_switch_retried_without": int(retried),
            "zs_snapshot_lag": (encoder_version-self.snapshot_version) if encoder_version is not None else 0,
        }
        self.last_report = {
            "accepted": int(accepted), "skipped": int(not accepted), "accepted_updates": int(accepted),
            "joint_kl": joint, "budget_utilization": joint/self.args.actor_kl_target,
            "kl_checks": sum(attempt["phase"] != "switch_only" for attempt in attempts), "accepted_scale": step["scale"],
            "predicted_gain": step["gain"],
            "cg_iterations": step["cg_iterations"], "cg_replays": self.args.actor_cg_iterations,
            "cg_true_relative_residual": step["residual"], "cg_failed_curvature": step["cg_failed"],
            "cg_converged": int(step["residual"] <= self.args.actor_cg_tolerance),
            "cg_status": "converged" if step["residual"] <= self.args.actor_cg_tolerance else "approximate",
            "fisher_direction_quadratic": step["quadratic"], "clipped_gradient_dot_direction": step["linear"],
            "raw_gradient_norm": step["raw_norm"], "applied_gradient_norm": step["applied_norm"],
            "fisher_states": self.args.batch_size, "attempts": attempts,
        }
        return int(accepted)


def exact_beta_kl_dimensions(old_alpha, old_beta, alpha, beta):
    """FP64 forward KL averaged over all states, separately per action factor."""
    a, b, x, y = (value.double() for value in (old_alpha, old_beta, alpha, beta))
    old_total, total = a+b, x+y
    value = (torch.lgamma(x)+torch.lgamma(y)-torch.lgamma(total)
             -torch.lgamma(a)-torch.lgamma(b)+torch.lgamma(old_total)
             +(a-x)*(torch.digamma(a)-torch.digamma(old_total))
             +(b-y)*(torch.digamma(b)-torch.digamma(old_total)))
    # Tiny cancellation errors around zero must not create a negative budget.
    return value.clamp_min(0).mean(0)


def exact_beta_kl(old_alpha, old_beta, alpha, beta):
    """FP64 joint-action KL(old||new), averaged over every supplied state."""
    return exact_beta_kl_dimensions(old_alpha, old_beta, alpha, beta).sum()


def validate_args(args):
    if not (0 < args.actor_kl_target <= .03 and 0 <= args.actor_kl_margin < args.actor_kl_target):
        raise ValueError("the hard joint KL budget must lie in (0,.03], with a smaller numerical margin")
    if args.actor_fisher_damping <= 0 or args.actor_cg_tolerance <= 0 or args.actor_kl_refinements < 0:
        raise ValueError("invalid Fisher damping, CG tolerance or KL refinement count")
    if not args.cuda:
        raise ValueError("SALE-Q requires CUDA")
    if args.taylor_order not in (1, 2):
        raise ValueError("taylor_order must be 1 (slope) or 2 (slope and curvature)")
    if not (0 <= args.critic_lambda <= 1 and 0 < args.gamma <= 1):
        raise ValueError("critic_lambda must lie in [0,1] and gamma in (0,1]")
    if not (math.isfinite(args.critic_weight_decay) and args.critic_weight_decay >= 0):
        raise ValueError("critic_weight_decay must be finite and nonnegative")
    if args.reward_norm not in REWARD_NORMS:
        raise ValueError("reward_norm must be pooled or vector")
    if args.env_backend not in {"auto", "native", "threaded", "sync"}:
        raise ValueError("invalid environment backend")
    positive = (args.num_envs, args.num_steps, args.critic_epochs, args.critic_minibatches, args.critic_lr,
                args.encoder_lr, args.encoder_batch_size, args.actor_cg_iterations, args.actor_kl_backtracks,
                args.actor_gain_trials, args.hidden_dim, args.zs_dim, args.env_threads, args.max_grad_norm)
    if min(positive) <= 0 or args.encoder_updates_per_rollout < 0 or args.checkpoint_interval < 0:
        raise ValueError("batch dimensions, schedules and scales must be positive")
    args.batch_size = args.num_envs*args.num_steps
    if args.critic_minibatches > args.batch_size:
        raise ValueError("critic_minibatches cannot exceed the rollout size")
    args.minibatch_size = args.batch_size//args.critic_minibatches
    return args


def make_training_env(args, run_name):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(args.env_id, args.num_envs, backend=backend,
                                  num_threads=min(args.env_threads, args.num_envs),
                                  capture_video=args.capture_video, run_name=run_name)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    return value


def optimizer_checkpoint_state(optimizer):
    # Captured Adam reads a persistent CUDA LR tensor. Store its current value
    # as a Python scalar so ordinary CUDA optimizers can reload the checkpoint
    # without retaining a CPU LR tensor after cpu_tree converts the payload.
    if optimizer is None:
        return None
    state = optimizer.state_dict()
    for group in state["param_groups"]:
        if isinstance(group["lr"], torch.Tensor):
            group["lr"] = float(group["lr"].detach().cpu())
    return state


def checkpoint_payload(agent, trainer, actor_trainer, args, obs_norm, rew_norm, global_step, iteration):
    """Modules, optimizers, normalizers and the last fitted rollout in critic coordinates."""
    rollout = {name: getattr(trainer, name) for name in (
        "observations", "next_observations", "actions", "noise", "zs", "next_zs", "rewards",
        "terminations", "truncations", "targets", "slope", "reward_scales")}
    if trainer.hessian is not None:
        rollout["hessian"] = trainer.hessian
    return cpu_tree({
        "version": 48, "implementation_sha256": IMPLEMENTATION_SHA256,
        "actor_update": "closed_form_taylor_gain_fisher_natural_step",
        "critic": {"model": "taylor_state_only", "order": args.taylor_order,
                   "target": "q_lambda_control_variate_live", "lambda": args.critic_lambda,
                   "epochs": args.critic_epochs, "minibatches": args.critic_minibatches,
                   "rows_per_step": args.minibatch_size, "weight_decay": args.critic_weight_decay},
        "reward_units": {"critic": f"{args.reward_norm}_return_scale_frozen_at_end_of_rollout_clipped_{REWARD_CLIP:g}",
                         "episodic_return": "raw"},
        "observation_coordinates": {"policy": "stored_behavior_observations",
                                    "actor_zs": "actor_encoder_snapshot_of_stored_behavior_observations",
                                    "critic": "raw_states_normalized_with_frozen_end_of_rollout_stats"},
        "software": {"torch": str(torch.__version__), "numpy": np.__version__, "gymnasium": gym.__version__},
        "agent": agent.state_dict(), "args": vars(args), "rollout": rollout,
        "actor_fisher_state": actor_trainer.controller_state_dict(),
        "optimizers": {"actor": optimizer_checkpoint_state(actor_trainer.optimizer),
                       "critic": optimizer_checkpoint_state(trainer.critic_optimizer),
                       "encoder": optimizer_checkpoint_state(trainer.encoder_optimizer)},
        "normalizers": {
            "obs_means": obs_norm.means.copy(), "obs_variances": obs_norm.variances.copy(),
            "obs_counts": obs_norm.counts.copy(), "reward_means": rew_norm.means.copy(),
            "reward_variances": rew_norm.variances.copy(), "reward_counts": rew_norm.counts.copy(),
            "discounted_returns": rew_norm.returns.copy(),
        },
        "counters": {"global_step": global_step, "iteration": iteration,
                     "critic_updates": trainer.updates, "encoder_updates": trainer.encoder_updates,
                     "encoder_version": trainer.encoder_version},
    })


def save_checkpoint(run_dir, payload, reason):
    run_dir = Path(run_dir)
    path = run_dir/"checkpoint.pt"
    temporary = run_dir/"checkpoint.pt.tmp"
    payload["checkpoint_reason"] = reason
    torch.save(payload, temporary)
    os.replace(temporary, path)
    step = payload["counters"]["global_step"]
    archive = run_dir/f"checkpoint_{step}.pt"
    if not archive.exists():
        os.link(path, archive)
    print(f"checkpoint saved: {path} ({reason}, step={step})", flush=True)


def make_gae_fn(args):
    # The shared helper's reduce-overhead mode creates CUDA graph trees. Their
    # warmup/record paths clear global cuBLAS workspaces, including workspaces
    # referenced by our independently owned manual critic graph. Default-mode
    # Inductor keeps the shared Triton GAE kernel compiled without graph trees.
    return get_gae_fn(compiled=args.compile, mode="default", explicit_next_values=True)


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
    args.num_iterations = (args.total_timesteps-horizon*args.num_envs)//args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and one full rollout")
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs")/run_name
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {number: signal.signal(number, request_stop) for number in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for number, handler in previous_handlers.items():
            resources.callback(signal.signal, number, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n"+
                        "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        writer.add_text("critic", f"Taylor order {args.taylor_order} in whitened behavior noise with state-only "
                        "V, g, H on (canonical obs, fixed-encoder zs). Q(lambda) control-variate targets "
                        f"(lambda {args.critic_lambda}) from the live nets, recomputed before each of "
                        f"{args.critic_epochs} epochs of {args.critic_minibatches} uniform MSE minibatches. "
                        "No target networks, twins, target clip, LAP or Huber.")
        writer.add_text("actor_update", "One natural trust step per rollout on the closed-form Taylor gain J: exact "
                        "full-rollout gradient, analytic Beta Fisher, damped approximate CG, exact joint forward "
                        "KL <= .03, accepted only if J(candidate) > 0. No actor Adam/LR/annealing, PPO clip, entropy "
                        "or action sampling. Critic inputs use canonical coordinates; policy inputs remain historical.")
        writer.add_text("reward_units", f"Critic values, targets and J: raw reward over the {args.reward_norm} "
                        f"discounted-return scale frozen at the end of each rollout, clipped at {REWARD_CLIP:g}. "
                        "q/advantage_rms and actor/predicted_gain_raw are converted back to raw reward; "
                        "episodic returns are raw.")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        trainer = CriticTrainer(agent, args, device)
        actor_trainer = ActorTrainer(agent, args, device)
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy

        obs_shape = envs.single_observation_space.shape
        if len(obs_shape) != 1:
            raise ValueError("SALE-Q expects flat observations")
        d = agent.action_dim
        host_actor = ZsHostActor(agent.actor, agent.actor_encoder, args.num_envs)
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        sample_actions = make_beta_sampler(args.num_envs, d, low, high)
        sampling_generator = np.random.default_rng(args.seed)

        def act(observations):
            logits = host_actor(observations)
            behavior_alpha, behavior_beta = beta_concentrations_host(logits)
            native, actions = sample_actions(logits, sampling_generator)
            if not np.isfinite(actions).all():
                raise FloatingPointError("actor produced nonfinite actions")
            return native, actions.reshape((args.num_envs,)+agent.action_shape), behavior_alpha, behavior_beta

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device, non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "native_actions": (d,),
                    "behavior_alpha": (d,), "behavior_beta": (d,),
                    "raw_observations": obs_shape, "raw_next": obs_shape,
                    "raw_rewards": (1,), "env_ids": (1,)},
        )
        resources.callback(transfer.close)
        obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
        rew_norm = REWARD_NORMS[args.reward_norm](args.num_envs, args.gamma)
        env_ids = np.arange(args.num_envs, dtype=np.float32)[:, None]
        actor_metrics = actor_trainer.metrics_history
        actor_grad_norms = actor_trainer.gradient_norms
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm,
                                    act_fn=lambda obs: act(obs)[1], horizon=horizon,
                                    phase_offsets=phases, seed=args.seed)
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter()-start_time, global_step)
        next_checkpoint = args.checkpoint_interval
        interval_start, interval_step = time.perf_counter(), global_step
        last_saved_step, iteration = -1, 0

        def checkpoint(reason):
            save_checkpoint(run_dir, checkpoint_payload(agent, trainer, actor_trainer, args, obs_norm,
                                                        rew_norm, global_step, iteration), reason)

        for iteration in range(1, args.num_iterations+1):
            if stopping["signal"] is not None:
                break
            host_actor.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    observations = next_obs_np
                    raw_observations = obs_norm.raw.copy()
                    native, actions, behavior_alpha, behavior_beta = act(observations)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_transition = raw_transition_observations(raw_next, terminated, truncated, infos)
                    # Updates the return statistics; the critic rescales raw rewards
                    # by the end-of-rollout scale, so this per-step output is unused.
                    rewards = rew_norm.normalize(raw_rewards, terminated)
                    next_obs_np, _ = obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    transfer.push(
                        step, rewards, terminated, truncated,
                        observations=observations, native_actions=native,
                        behavior_alpha=behavior_alpha, behavior_beta=behavior_beta,
                        raw_observations=raw_observations, raw_next=raw_transition,
                        raw_rewards=np.asarray(raw_rewards)[:, None], env_ids=env_ids,
                    )
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        value = float(info["episode"]["r"])
                        writer.add_scalar("charts/episodic_return", value, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        print(f"global_step={global_step}, episodic_return={value}")

            if stopping["signal"] is not None:
                break  # before staging: a checkpoint holds the last rollout that was fitted
            checkpoint_due = bool(args.checkpoint_interval and global_step >= next_checkpoint)
            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                # The actual host sampling law, including FP32 host concentration
                # arithmetic, for the whitened noise, the KL and the old log-density.
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                b_logprobs = (Beta(b_alpha, b_beta, validate_args=False).log_prob(b_native)-agent.log_action_scale).sum(-1)
                trainer.set_normalizers(obs_norm, rew_norm)
                trainer.load_rollout(batch.fields, batch.terminations, batch.truncations)

            actor_ready = trainer.updates > 0
            with timer.span("critic"):
                critic_metrics = trainer.fit_critic()
            with timer.span("encoder"):
                encoder_metrics = trainer.fit_encoder()
            with timer.span("update"):
                updates = 0
                actor_metrics.zero_()
                actor_grad_norms.zero_()
                if actor_ready:
                    # The post-fit (g, H) at the canonical states define J; no critic queries follow.
                    updates = actor_trainer.train_rollout(
                        b_obs, b_native, b_logprobs, b_alpha, b_beta, trainer.slope, trainer.hessian,
                        encoder_version=trainer.encoder_version,
                    )
                else:
                    actor_metrics[0, 1] = (Beta(b_alpha, b_beta, validate_args=False).entropy()+agent.log_action_scale).sum(-1).mean()
            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dimensions = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                total_concentration = alpha+beta
                physical_std = (agent.action_high-agent.action_low)*beta_moments(alpha, beta)[1].sqrt()
                selection = b_obs[::max(1, args.batch_size//1024)]
                latent = agent.encoder.zs(selection)
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent-latent.mean(0)
                gram = centered.T@centered/max(1, latent.shape[0]-1)
                latent_rank = gram.trace().square()/gram.square().sum().clamp_min(1e-12)
                named = dict(zip(trainer.metric_names, critic_metrics))
                taylor = {"g_rms": "taylor/g_rms", "h_diag_mean": "taylor/h_diag_mean",
                          "h_diag_rms": "taylor/h_diag_rms", "h_offdiag_rms": "taylor/h_offdiag_rms"}
                # Raw-reward advantage of the executed actions, comparable with v26's tag.
                row_scale = trainer.reward_scales.repeat(args.num_steps)
                raw_advantage = taylor_advantage(trainer.slope, trainer.hessian, trainer.noise)
                predicted_gain = torch.as_tensor(actor_trainer.last_report.get("predicted_gain", 0.), device=device)
                logged = gather_metrics({
                    **{taylor.get(name, f"critic/{name}"): value for name, value in named.items()
                       if name != "advantage_rms"},
                    **{f"critic/{name}": value for name, value in zip(trainer.encoder_metric_names, encoder_metrics)},
                    "q/advantage_rms": (raw_advantage*row_scale).square().mean().sqrt(),
                    "q/advantage_rms_normalized": named["advantage_rms"],
                    "actor/predicted_gain": predicted_gain,
                    "actor/predicted_gain_raw": predicted_gain*trainer.reward_scales.mean(),
                    "losses/policy_loss": actor_metrics[0, 0],
                    "losses/entropy": (Beta(alpha, beta, validate_args=False).entropy()+agent.log_action_scale).sum(-1).mean(),
                    "losses/approx_kl": actor_metrics[0, 2],
                    "policy/old_action_ratio_outside_band_fraction": actor_metrics[0, 3],
                    "losses/post_update_kl": post_kl_dimensions.sum(),
                    "losses/post_update_max_dimension_kl": post_kl_dimensions.max(),
                    "policy/std_mean": physical_std.mean(), "policy/std_min": physical_std.min(),
                    "policy/concentration_mean": total_concentration.mean(),
                    "losses/explained_variance": named["prefit_value_explained_variance"],
                    "rewards/clip_fraction": trainer.reward_clip_fraction,
                    "rewards/scale_mean": trainer.reward_scales.mean(),
                    "rewards/scale_min": trainer.reward_scales.min(),
                    "rewards/scale_max": trainer.reward_scales.max(),
                    "noise/abs_max": trainer.noise.abs().max(),
                    "grad/actor_preclip_norm": actor_grad_norms[0],
                    "grad/actor_postclip_norm": actor_grad_norms[0].clamp_max(args.max_grad_norm),
                    "sale/latent_variance": centered.square().mean(), "sale/latent_participation_rank": latent_rank,
                    "sale/fixed_encoder_lag": (latent-fixed_latent).square().mean(),
                    "sale/actor_encoder_lag": (fixed_latent-actor_latent).square().mean(),
                })
            for name, value in logged.items():
                if "explained_variance" not in name and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("training/actor_updates", updates, global_step)
            writer.add_scalar("training/critic_sample_passes", args.critic_epochs*args.critic_minibatches*args.minibatch_size/args.batch_size, global_step)
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            writer.add_scalar("training/encoder_updates", trainer.encoder_updates, global_step)
            writer.add_scalar("training/encoder_version", trainer.encoder_version, global_step)
            for name, value in actor_trainer.zs_report.items():
                if math.isfinite(value):
                    writer.add_scalar(f"actor/{name}", value, global_step)
            for name, value in actor_trainer.last_report.items():
                if isinstance(value, (float, int)) and math.isfinite(value):
                    writer.add_scalar(f"actor_trust/{name}", value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", global_step/(now-start_time), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step-interval_step)/(now-interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step/(now-start_time))}", flush=True)
            interval_start, interval_step = time.perf_counter(), global_step
            if args.save_model and (checkpoint_due or stopping["signal"] is not None):
                checkpoint("signal" if stopping["signal"] is not None else "periodic")
                last_saved_step = global_step
                while args.checkpoint_interval and next_checkpoint <= global_step:
                    next_checkpoint += args.checkpoint_interval
            if stopping["signal"] is not None:
                break

        if args.save_model and global_step != last_saved_step and trainer.updates:
            checkpoint("signal" if stopping["signal"] is not None else "final")


if __name__ == "__main__":
    main()
