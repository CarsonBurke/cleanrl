# On-policy SALE Fisher v47: apply modded-nanogpt's MLP residual layout to
# v46's late-zs SiTU-GLU actor. Normalize the projected input, pre-normalize
# zero-output branches, and learn separate carry and branch gains. Restore
# input and earlier streams through zero-start, state-dependent mixes, then
# RMS-normalize before the Beta head. Critic, AD Fisher and both heads are v46's.
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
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
from typing import Literal

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.norm_residual import make_norm_residual_trunk
from cleanrl.shared.ppo_loop import device_minibatches, explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler, mode_beta_concentrations
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm, VectorRewardNorm

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
MATCHED_V21_SHA256 = '612ca81fefb40b21ae000b34ecc89c5244179b1c5b4b712ef27421fde4df2894'
MATCHED_FAST_V19_SHA256 = '7519243452c7e6303d242af7b636ccc50508aff639b8a82b48a2c6960e55ac19'
# Sources this file was merged from: v22's fast critic, v26's zs actor.
MATCHED_FAST_V22_SHA256 = 'f255ad72cdc113eeec91fcb097e3bc2a2e8a5e887f69bbb3b6968c71ddb211dd'
MATCHED_ZS_V26_SHA256 = '2e1bac3a200e769a916fb6aa455592f2de549e70ee51a13ee0b81ac571a32198'
# The critic, SALE and snapshot control.
MATCHED_FAST_ZS_V28_SHA256 = '932208e691c7622a6dd6b63e89be7f63880d8c2b2a66037c04c2ee0c01f1aa0e'

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = True
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    critic_lr: float = 3e-4
    encoder_lr: float = 3e-4
    num_envs: int = 16
    num_steps: int = 1024
    gamma: float = 0.99
    gae_lambda: float = 0.95
    actor_mode: str = "pathwise_fisher"
    """natural expected-Q trust step; stored GAE labels are diagnostic only"""
    pathwise_samples: int = 1
    """independent reparameterized Beta draws per state and actor optimizer step"""
    critic_reward_units: str = "raw"
    """metadata: TD7 critic rewards, values and bounds are in environment units"""
    critic_data: str = "fresh"
    """fresh resets the data and priorities each rollout; replay retains both"""
    actor_gradient_passes: int = 10
    actor_gradient_batch_size: int = 2048
    actor_fisher_damping: float = 0.001
    actor_cg_iterations: int = 80
    actor_cg_tolerance: float = 1e-5
    actor_kl_target: float = 0.03
    actor_kl_margin: float = 1e-6
    actor_kl_backtracks: int = 12
    actor_kl_refinements: int = 8
    actor_gain_trials: int = 4
    actor_validation_samples: int = 8
    actor_validation_batch_size: int = 4096
    actor_gain_se_multiplier: float = 2.0
    clip_coef: float = 0.2
    """old-action ratio diagnostic band; never clips this actor objective"""
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    """Actor only; TD7 critic and SALE encoder gradients are unclipped"""
    critic_gradient_rule: str = "unclipped_td7"
    encoder_gradient_rule: str = "unclipped_td7"
    hidden_dim: int = 256
    zs_dim: int = 256
    actor_arch: Literal["tanh", "residual", "anchored"] = "anchored"
    """trunk applied after concatenating observation features and zs"""
    beta_head: Literal["softplus", "mode_softplus"] = "softplus"
    """direct shape logits or mode plus independent total concentration"""
    actor_width: int = 64
    """observation features and downstream actor trunk width"""
    actor_blocks: int = 3
    """pre-RMSNorm SiTU-GLU residual blocks in the actor trunk"""
    zs_snapshot: str = "distill"
    """distill: adopt fixed encoder, refit theta to the behavior law; frozen_init; gated (v26)"""
    zs_distill_steps: int = 3
    """Gauss-Newton steps on KL(behavior||pi(.|s, new zs)) per actor update"""
    zs_distill_cg_iterations: int = 20
    """CG iterations per Gauss-Newton step; residual KL barely moves past 20 (Q step keeps 80)"""
    critic_batch_size: int = 256
    critic_updates_per_rollout: int = 1024
    critic_graph_block_size: int = 1
    """SGD steps per graph launch; blocks never cross a target refresh"""
    critic_feature_cache: bool = True
    """cache fixed encoder features and frozen next-policy parameters"""
    critic_fuse_sample: bool = True
    critic_fuse_finish: bool = True
    critic_autotune: bool = False
    """optional critic-only GEMM autotuning; actor compilation is unchanged"""
    target_update_samples: int = 64000
    """250 author-sized 256-row updates; measured in sampled examples"""
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    replay_capacity: int = 262144
    baseline_samples: int = 8
    next_policy_samples: int = 1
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
    num_iterations: int = 0


def layer_init(layer, std=math.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def avg_l1_norm(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


def lap_huber(td_loss, min_priority=1.0):
    # Author TD7's thresholded quadratic/linear objective, including its scale.
    return torch.where(td_loss < min_priority, 0.5*td_loss.square(),
                       min_priority*td_loss).sum(1).mean()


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


class Critic(nn.Module):
    """Author TD7 critic, exposing its unrestricted final-layer features for audits."""

    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256):
        super().__init__()
        self.q01 = nn.Linear(state_dim+action_dim, hdim)
        self.q1 = nn.Linear(2*zs_dim+hdim, hdim)
        self.q2 = nn.Linear(hdim, hdim)
        self.q3 = nn.Linear(hdim, 1)
        self.q02 = nn.Linear(state_dim+action_dim, hdim)
        self.q4 = nn.Linear(2*zs_dim+hdim, hdim)
        self.q5 = nn.Linear(hdim, hdim)
        self.q6 = nn.Linear(hdim, 1)

    def features(self, state, action, zsa, zs):
        sa = torch.cat((state, action), 1)
        embeddings = torch.cat((zsa, zs), 1)
        first = torch.cat((avg_l1_norm(self.q01(sa)), embeddings), 1)
        first = F.elu(self.q2(F.elu(self.q1(first))))
        second = torch.cat((avg_l1_norm(self.q02(sa)), embeddings), 1)
        second = F.elu(self.q5(F.elu(self.q4(second))))
        return torch.stack((first, second))

    @property
    def head_weight(self):
        return torch.stack((self.q3.weight.squeeze(0), self.q6.weight.squeeze(0)))

    @property
    def head_bias(self):
        return torch.stack((self.q3.bias.squeeze(0), self.q6.bias.squeeze(0)))

    def forward(self, state, action, zsa, zs):
        features = self.features(state, action, zsa, zs)
        return torch.cat((self.q3(features[0]), self.q6(features[1])), 1)


RESIDUAL_NORM_EPS = 1e-5
SKIP_COEFFICIENT_SCALE = .1


class AnchoredResidualTrunk(nn.Module):
    """MLP-only residual stream with input reinjection and a late skip mix."""

    def __init__(self, in_dim, width, n_blocks):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList(SiTUGLUBranch(width, width) for _ in range(n_blocks))
        self.norm = nn.RMSNorm(width, eps=RESIDUAL_NORM_EPS, elementwise_affine=False)
        self.residual_gains = nn.Parameter(torch.tensor([math.sqrt(1.1), 1.]).repeat(n_blocks, 1))
        layer_init(self.in_proj, std=math.sqrt(width/in_dim))
        for branch in self.blocks:
            # Preserve v46's gate/up draws, including the initializer's RNG use.
            init_situglu_branch(branch)
            nn.init.zeros_(branch.down.weight)
        self.anchor_mix = self._zero_mix(width, n_blocks-1) if n_blocks > 1 else None
        self.late_mix = self._zero_mix(width, n_blocks)

    @staticmethod
    def _zero_mix(width, n_sources):
        mix = nn.Linear(width, n_sources)
        nn.init.zeros_(mix.weight)
        nn.init.zeros_(mix.bias)
        return mix

    def forward(self, observations):
        anchor = self.norm(self.in_proj(observations))
        stream = anchor
        earlier = [anchor]
        anchor_coefficients = self.anchor_mix(anchor)*SKIP_COEFFICIENT_SCALE if self.anchor_mix is not None else None
        for i, (branch, gains) in enumerate(zip(self.blocks, self.residual_gains.unbind(0))):
            if i:
                stream = stream+anchor_coefficients[..., i-1:i]*anchor
            stream = gains[0]*stream+gains[1]*branch(self.norm(stream))
            if i+1 < len(self.blocks):
                earlier.append(stream)
        late_coefficients = self.late_mix(stream)*SKIP_COEFFICIENT_SCALE
        for coefficient, source in zip(late_coefficients.split(1, -1), earlier):
            stream = stream+coefficient*source
        return self.norm(stream)


class ZsActor(nn.Module):
    """Share the observation stem and inject zs at the entrance to either trunk."""

    def __init__(self, state_dim, action_dim, args):
        super().__init__()
        width = args.actor_width
        joint_dim = width+args.zs_dim
        self.beta_head = args.beta_head
        self.stem = nn.Sequential(layer_init(nn.Linear(state_dim, width)), nn.Tanh())
        if args.actor_arch == "tanh":
            self.trunk = nn.Sequential(layer_init(nn.Linear(joint_dim, width)), nn.Tanh())
        elif args.actor_arch == "residual":
            self.trunk = make_norm_residual_trunk(joint_dim, width, args.actor_blocks,
                                                 placement="pre", norm_kind="rms",
                                                 activation="stiglu", output_scale=1.0)
        else:
            self.trunk = AnchoredResidualTrunk(joint_dim, width, args.actor_blocks)
        self.head = nn.Linear(width, 2*action_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, observations, zs):
        hidden = self.stem(observations)
        return self.head(self.trunk(torch.cat((hidden, zs), -1)))


def beta_shapes(logits, head):
    if head == "softplus":
        return (1.0+F.softplus(logits)).chunk(2, -1)
    return mode_beta_concentrations(logits, precision_map="softplus")


def actor_concentrations(actor, weights, observations, zs):
    """Stacked Beta (alpha, beta) of `actor` at explicit `weights`, in actor.parameters() order."""
    names = (name for name, _ in actor.named_parameters())
    logits = torch.func.functional_call(actor, dict(zip(names, weights)), (observations, zs))
    return torch.cat(beta_shapes(logits, actor.beta_head), -1)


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
        self.baseline_samples = args.baseline_samples
        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32))
        self.register_buffer("log_action_scale", (self.action_high-self.action_low).log())
        # Actor construction cannot consume the RNG stream shared by critic/SALE.
        # These modules initialize on CPU before the agent is transferred to CUDA.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed+100003)
            self.actor = ZsActor(self.state_dim, d, args)
        self.critic = Critic(self.state_dim, d, args.zs_dim, args.hidden_dim)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.encoder = Encoder(self.state_dim, d, args.zs_dim, args.hidden_dim)
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)
        # The actor's zs snapshot. Critic fixed-encoder refreshes must not change
        # the behavior law mid-rollout; only ActorTrainer moves it, in budget.
        self.actor_encoder = copy.deepcopy(self.encoder).requires_grad_(False)

    def policy(self, observations, zs=None):
        zs = self.actor_encoder.zs(observations) if zs is None else zs
        return beta_shapes(self.actor(observations, zs), self.actor.beta_head)

    def q_values(self, observations, actions, *, target=False):
        encoder = self.fixed_encoder_target if target else self.fixed_encoder
        critic = self.critic_target if target else self.critic
        zs = encoder.zs(observations)
        return critic(observations, actions, encoder.zsa(zs, actions), zs)

    def get_value(self, observations, critic_observations=None):
        critic_observations = observations if critic_observations is None else critic_observations
        alpha, beta = self.policy(observations)
        native = Beta(alpha, beta, validate_args=False).sample((self.baseline_samples,)).clamp(1e-6, 1-1e-6)
        count, batch, dim = native.shape
        repeated = critic_observations.unsqueeze(0).expand(count, -1, -1).reshape(count*batch, -1)
        q = self.q_values(repeated, (2*native-1).reshape(count*batch, dim)).mean(1)
        return q.view(count, batch).mean(0)

    def rollout_statistics(self, observations, native, critic_observations=None):
        critic_observations = observations if critic_observations is None else critic_observations
        alpha, beta = self.policy(observations)
        distribution = Beta(alpha, beta, validate_args=False)
        alternatives = distribution.sample((self.baseline_samples,)).clamp(1e-6, 1-1e-6)
        count, batch, dim = alternatives.shape
        repeated = critic_observations.unsqueeze(0).expand(count, -1, -1).reshape(count*batch, -1)
        alternative_q = self.q_values(repeated, (2*alternatives-1).reshape(count*batch, dim)).mean(1).view(count, batch)
        baseline = alternative_q.mean(0)
        standard_error = alternative_q.var(0, unbiased=count > 1).sqrt()/math.sqrt(count)
        executed_q = self.q_values(critic_observations, 2*native-1).mean(1)
        mean_action = 2*alpha/(alpha+beta)-1
        point_q = self.q_values(critic_observations, mean_action).mean(1)
        logprobs = (distribution.log_prob(native)-self.log_action_scale).sum(-1)
        return baseline, logprobs, alpha, beta, executed_q-baseline, standard_error, executed_q, point_q


class ActorQView:
    """Live critic weights as persistent detached views, with action gradients intact.

    Construct after moving the agent to CUDA. In-place critic updates remain
    visible without toggling requires_grad or touching its captured grad buffers.
    """
    def __init__(self, agent):
        self.agent = agent
        self.parameters = {name: value.detach() for name, value in agent.critic.named_parameters()}
        self.buffers = {name: value.detach() for name, value in agent.critic.named_buffers()}

    def __call__(self, observations, actions):
        zs = self.agent.fixed_encoder.zs(observations)
        zsa = self.agent.fixed_encoder.zsa(zs, actions)
        return torch.func.functional_call(
            self.agent.critic, (self.parameters, self.buffers), (observations, actions, zsa, zs),
        )


class TrackingObsNorm(PooledObsNorm):
    """Retain raw current observations, including warmup's scheduled row resets."""

    def __init__(self, num_envs, obs_shape):
        super().__init__(num_envs, obs_shape)
        self.raw = np.empty((num_envs,) + tuple(obs_shape), dtype=np.float32)

    def normalize(self, observations, rows=None, out_dtype=np.float32):
        self.raw[slice(None) if rows is None else rows] = observations
        return super().normalize(observations, rows=rows, out_dtype=out_dtype)


class AnchoredHostTail:
    """Compose fused projections around permanent buffers for the residual mixes."""

    def __init__(self, trunk, head, num_envs):
        self.trunk = trunk
        self.project = make_host_mirror(nn.Sequential(trunk.in_proj, trunk.norm), num_envs)
        self.branches = tuple(make_host_mirror(nn.Sequential(branch), num_envs) for branch in trunk.blocks)
        self.anchor_mix = (make_host_mirror(nn.Sequential(trunk.anchor_mix), num_envs)
                           if trunk.anchor_mix is not None else None)
        self.late_mix = make_host_mirror(nn.Sequential(trunk.late_mix), num_envs)
        self.head = make_host_mirror(nn.Sequential(head), num_envs)
        self.mirrors = (self.project, *self.branches, self.late_mix, self.head)
        if self.anchor_mix is not None:
            self.mirrors += (self.anchor_mix,)
        self.gains = np.empty(tuple(trunk.residual_gains.shape), dtype=np.float32)
        shape = (num_envs, trunk.in_proj.out_features)
        self.stream = np.empty(shape, dtype=np.float32)
        self.scratch = np.empty_like(self.stream)
        self.rms_scale = np.empty((num_envs, 1), dtype=np.float32)
        self.early_streams = tuple(np.empty_like(self.stream) for _ in range(len(trunk.blocks)-1))

    def refresh(self):
        for mirror in self.mirrors:
            mirror.refresh()
        np.copyto(self.gains, self.trunk.residual_gains.detach().cpu().numpy())

    def _normalized_stream(self):
        np.square(self.stream, out=self.scratch)
        np.mean(self.scratch, axis=-1, keepdims=True, out=self.rms_scale)
        np.add(self.rms_scale, np.float32(RESIDUAL_NORM_EPS), out=self.rms_scale)
        np.sqrt(self.rms_scale, out=self.rms_scale)
        np.divide(self.stream, self.rms_scale, out=self.scratch)
        return self.scratch

    def _add_stream(self, source, coefficient):
        np.multiply(source, coefficient, out=self.scratch)
        np.add(self.stream, self.scratch, out=self.stream)

    def __call__(self, joint):
        anchor = self.project(joint)
        np.copyto(self.stream, anchor)
        if self.anchor_mix is not None:
            anchor_coefficients = self.anchor_mix(anchor)
            anchor_coefficients *= np.float32(SKIP_COEFFICIENT_SCALE)
        for i, branch in enumerate(self.branches):
            if i:
                self._add_stream(anchor, anchor_coefficients[:, i-1:i])
            branch_output = branch(self._normalized_stream())
            self.stream *= self.gains[i, 0]
            self._add_stream(branch_output, self.gains[i, 1])
            if i < len(self.early_streams):
                np.copyto(self.early_streams[i], self.stream)
        late_coefficients = self.late_mix(self.stream)
        late_coefficients *= np.float32(SKIP_COEFFICIENT_SCALE)
        for i, source in enumerate((anchor, *self.early_streams)):
            self._add_stream(source, late_coefficients[:, i:i+1])
        return self.head(self._normalized_stream())


class ZsHostActor:
    """Mirror the stem, SALE encoder, and policy tail over a shared joint buffer."""

    def __init__(self, actor, encoder, num_envs):
        self.stem = make_host_mirror(actor.stem, num_envs)
        self.encoder = tuple(make_host_mirror(nn.Sequential(layer), num_envs)
                             for layer in (encoder.zs1, encoder.zs2, encoder.zs3))
        if isinstance(actor.trunk, AnchoredResidualTrunk):
            self.policy = AnchoredHostTail(actor.trunk, actor.head, num_envs)
        else:
            trunk_layers = tuple(actor.trunk) if isinstance(actor.trunk, nn.Sequential) else (actor.trunk,)
            self.policy = make_host_mirror(nn.Sequential(*trunk_layers, actor.head), num_envs)
        width = actor.stem[0].out_features
        self.joint = np.empty((num_envs, width+encoder.zs3.out_features), dtype=np.float32)
        self.hidden, self.zs = self.joint[:, :width], self.joint[:, width:]
        self.negative = np.empty((num_envs, encoder.zs1.out_features), dtype=np.float32)
        self.magnitude = np.empty((num_envs, encoder.zs3.out_features), dtype=np.float32)
        self.scale = np.empty((num_envs, 1), dtype=np.float32)
        self.refresh()

    def refresh(self):
        for mirror in (self.stem, *self.encoder, self.policy):
            mirror.refresh()

    def _elu(self, values):
        # elu(x) = max(x, 0) + expm1(min(x, 0)), exact on both branches.
        np.minimum(values, np.float32(0), out=self.negative)
        np.expm1(self.negative, out=self.negative)
        np.maximum(values, np.float32(0), out=values)
        np.add(values, self.negative, out=values)

    def __call__(self, observations):
        np.copyto(self.hidden, self.stem(observations))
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
        return self.policy(self.joint)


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


def beta_kl(old_alpha, old_beta, alpha, beta):
    """Closed-form KL(old Beta || Beta), without dynamic distribution dispatch."""
    old_total, total = old_alpha + old_beta, alpha + beta
    log_normalizer = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(total)
    old_log_normalizer = (torch.lgamma(old_alpha) + torch.lgamma(old_beta)
                          - torch.lgamma(old_total))
    return (log_normalizer-old_log_normalizer
            + (old_alpha-alpha)*(torch.digamma(old_alpha)-torch.digamma(old_total))
            + (old_beta-beta)*(torch.digamma(old_beta)-torch.digamma(old_total)))



class LAPBuffer:
    """Raw-coordinate GPU data with TD7 LAP priorities; fresh mode resets both."""
    def __init__(self, capacity, state_dim, action_dim, device):
        self.capacity, self.ptr, self.size = capacity, 0, 0
        self.fields, width = {}, 0
        for name, dim in (("raw_observations", state_dim), ("native_actions", action_dim),
                          ("raw_next", state_dim), ("raw_rewards", 1), ("env_ids", 1),
                          ("clusters", 1), ("terminations", 1), ("truncations", 1)):
            self.fields[name] = slice(width, width+dim)
            width += dim
        self.data = torch.zeros(capacity, width, device=device)
        self.priority = torch.zeros(capacity, device=device)
        self.max_priority = torch.ones((), device=device)
        self.last = torch.zeros(1, device=device, dtype=torch.long)

    def add(self, fields, terminations, truncations, *, fresh):
        count = terminations.numel()
        if count > self.capacity:
            raise ValueError("the data capacity must accommodate one rollout")
        if fresh:
            self.ptr, self.size = 0, 0
            self.priority.zero_()
            self.max_priority.fill_(1.)
        indices = (self.ptr+torch.arange(count, device=self.data.device)) % self.capacity
        for name, sl in self.fields.items():
            source = terminations if name == "terminations" else truncations if name == "truncations" else fields[name]
            self.data[:, sl].index_copy_(0, indices, source.reshape(count, -1))
        self.priority.index_fill_(0, indices, self.max_priority)
        self.ptr = (self.ptr+count) % self.capacity
        self.size = min(self.size+count, self.capacity)
        self.last.fill_(self.size-1)

    def update_priorities(self, indices, priorities):
        # Independent next-action draws can give duplicates different errors.
        # Define their reduction instead of relying on CUDA write order.
        self.priority.scatter_reduce_(0, indices, priorities, reduce="amax", include_self=False)

    def sample(self, count):
        cumulative = self.priority.cumsum(0)
        total = cumulative.gather(0, self.last).squeeze(0)
        indices = torch.searchsorted(cumulative, torch.rand(count, device=self.data.device)*total,
                                     right=True)
        indices = torch.minimum(indices, self.last)
        probabilities = self.priority[indices]/total
        return self.data[indices], indices, probabilities


def canonical_observation_pairs(raw_observations, raw_next_observations, env_ids, obs_means, obs_scales):
    """The exact same frozen end-of-rollout coordinates used by critic fitting."""
    env = env_ids.flatten().long()
    observations = ((raw_observations-obs_means[env])/obs_scales[env]).clamp(-10., 10.)
    next_observations = ((raw_next_observations-obs_means[env])/obs_scales[env]).clamp(-10., 10.)
    return observations, next_observations


def normalize_rows(rows, fields, obs_means, obs_scales, reward_scales):
    observations, next_observations = canonical_observation_pairs(
        rows[:, fields["raw_observations"]], rows[:, fields["raw_next"]],
        rows[:, fields["env_ids"]], obs_means, obs_scales,
    )
    # TD7's Huber threshold, LAP floor and running target range are defined in
    # environment reward units. Observation normalization is independent.
    rewards = rows[:, fields["raw_rewards"]]
    actions = 2*rows[:, fields["native_actions"]]-1
    return observations, actions, next_observations, rewards, rows[:, fields["terminations"]]


def normalized_gae_inputs(raw_values, raw_next_values, raw_rewards, env_ids, reward_scales):
    """Convert a raw critic to one coherent frozen-owner GAE reward system.

    Every transition, including a time-limit final observation, uses its
    originating environment's end-of-rollout scale. Reward clipping preserves
    the normalizer contract; when it activates, scaled raw Q need not equal the
    value of the clipped reward process, so callers log the clip fraction.
    """
    owners = env_ids.flatten().long()
    scale = reward_scales[owners]
    values = raw_values.flatten()/scale
    next_values = raw_next_values.flatten()/scale
    unclipped = raw_rewards.flatten()/scale
    rewards = unclipped.clamp(-10., 10.)
    clip_fraction = (rewards != unclipped).float().mean()
    return values, next_values, rewards, scale, clip_fraction


class CriticTrainer:
    """A captured SALE/LAP/Huber update; target refreshes count sampled examples."""
    metric_names = (
        "encoder_loss", "critic_loss", "q_mean", "target_mean", "absolute_td",
        "priority_floor_fraction", "huber_linear_fraction", "target_clip_fraction",
        "encoder_pre_norm", "critic_pre_norm", "encoder_post_norm",
        "critic_post_norm", "critic_head_delta_rms", "encoder_readout_delta_rms",
    )

    def __init__(self, agent, buffer, args, device):
        self.agent, self.buffer, self.args = agent, buffer, args
        self.encoder_parameters = tuple(agent.encoder.parameters())
        self.critic_parameters = tuple(agent.critic.parameters())
        self.encoder_optimizer = torch.optim.Adam(self.encoder_parameters, lr=args.encoder_lr,
                                                   fused=True, eps=1e-8)
        self.critic_optimizer = torch.optim.Adam(self.critic_parameters, lr=args.critic_lr,
                                                  fused=True, eps=1e-8)
        self.obs_means = torch.zeros(args.num_envs, agent.state_dim, device=device)
        self.obs_scales = torch.ones_like(self.obs_means)
        self.reward_scales = torch.ones(args.num_envs, device=device)
        self.min_target = torch.zeros((), device=device)
        self.max_target = torch.zeros((), device=device)
        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)
        self.metrics = torch.zeros(len(self.metric_names), device=device)
        self.sampled_examples, self.updates, self.target_version = 0, 0, 0
        self.next_target_update = args.target_update_samples
        self.graph = None
        self.block_graph = None
        self.metrics_accumulator = torch.zeros_like(self.metrics)
        self.last_graph_launches = 0
        self.history_position = torch.zeros(1, device=device, dtype=torch.long)
        self.version_tensor = torch.zeros(1, device=device, dtype=torch.long)
        shape = (args.critic_updates_per_rollout, args.critic_batch_size)
        self.history = {
            "observations": torch.zeros(*shape, agent.state_dim, device=device),
            "actions": torch.zeros(*shape, agent.action_dim, device=device),
            "next_observations": torch.zeros(*shape, agent.state_dim, device=device),
            "rewards": torch.zeros(*shape, 1, device=device),
            "terminations": torch.zeros(*shape, 1, device=device),
            "targets": torch.zeros(*shape, 1, device=device),
            "bootstrap_before_clip": torch.zeros(*shape, 1, device=device),
            "bootstrap_after_clip": torch.zeros(*shape, 1, device=device),
            "target_versions": torch.zeros(shape[0], device=device, dtype=torch.long),
            "probabilities": torch.zeros(*shape, device=device),
            "indices": torch.zeros(*shape, device=device, dtype=torch.long),
            "clusters": torch.zeros(*shape, 1, device=device),
        }
        self.cache_generation = 0
        self.cache_target_version = -1
        if args.critic_feature_cache:
            self.cached_zs = torch.empty(buffer.capacity, args.zs_dim, device=device)
            self.cached_zsa = torch.empty_like(self.cached_zs)
            self.cached_target_zs = torch.empty_like(self.cached_zs)
            self.cached_alpha = torch.empty(buffer.capacity, agent.action_dim, device=device)
            self.cached_beta = torch.empty_like(self.cached_alpha)
        self.encoder_loss_fn = self._compile(self._encoder_loss)
        loss = self._cached_critic_loss if args.critic_feature_cache else self._critic_loss
        self.critic_loss_fn = self._compile(loss)
        self.cache_feature_fn = self._compile(self._cache_features)
        self.sample_fn = self._compile(self._sample_rows) if args.critic_fuse_sample else None
        self.finish_fn = self._compile(self._finish) if args.critic_fuse_finish else self._finish

    def _compile(self, function):
        if not self.args.compile:
            return function
        if not self.args.critic_autotune:
            return graph_compile(function)
        # Restrict autotuning to critic/encoder/cache/device bookkeeping.
        # The actor's compiled objective and Fisher product stay unchanged.
        return torch.compile(function, fullgraph=True, dynamic=False, options={
            "triton.cudagraphs": False, "max_autotune": True,
            "max_autotune_gemm": True, "max_autotune_gemm_backends": "ATEN,TRITON"})

    def set_normalizers(self, observations, rewards):
        self.obs_means.copy_(torch.as_tensor(observations.means, device=self.obs_means.device, dtype=torch.float32))
        self.obs_scales.copy_(torch.as_tensor(np.sqrt(observations.variances+observations.epsilon),
                                               device=self.obs_means.device, dtype=torch.float32))
        self.reward_scales.copy_(torch.as_tensor(np.sqrt(rewards.variances+rewards.epsilon),
                                                  device=self.obs_means.device, dtype=torch.float32))

    def _encoder_loss(self, observations, actions, next_observations):
        with torch.no_grad():
            target = self.agent.encoder.zs(next_observations)
        prediction = self.agent.encoder.zsa(self.agent.encoder.zs(observations), actions)
        return F.mse_loss(prediction, target)

    def _critic_loss(self, observations, actions, next_observations, rewards, terminations):
        agent, args = self.agent, self.args
        with torch.no_grad():
            alpha, beta = agent.policy(next_observations)
            native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1-1e-6)
            draws, batch, dim = native.shape
            repeated = next_observations.unsqueeze(0).expand(draws, -1, -1).reshape(draws*batch, -1)
            next_q = agent.q_values(repeated, (2*native-1).reshape(draws*batch, dim), target=True).min(1).values
            next_q = next_q.view(draws, batch).mean(0).unsqueeze(-1)
            if args.target_range:
                clipped = next_q.clamp(self.min_target, self.max_target)
                clip_fraction = (clipped != next_q).float().mean()
            else:
                clipped, clip_fraction = next_q, torch.zeros((), device=next_q.device)
            targets = rewards+args.gamma*(1-terminations)*clipped
            zs = agent.fixed_encoder.zs(observations)
            zsa = agent.fixed_encoder.zsa(zs, actions)
        prediction = agent.critic(observations, actions, zsa, zs)
        td = (prediction-targets).abs()
        loss = lap_huber(td, args.min_priority)
        return loss, td.detach(), targets.detach(), prediction.detach(), clip_fraction, next_q.detach(), clipped.detach()

    def _cache_features(self, observations, actions, next_observations):
        zs = self.agent.fixed_encoder.zs(observations)
        zsa = self.agent.fixed_encoder.zsa(zs, actions)
        target_zs = self.agent.fixed_encoder_target.zs(next_observations)
        return zs, zsa, target_zs

    @torch.no_grad()
    def refresh_feature_cache(self, *, refresh_policy):
        if not self.args.critic_feature_cache or not self.buffer.size:
            return
        count = self.buffer.size
        observations, actions, next_observations, _, _ = normalize_rows(
            self.buffer.data[:count], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales)
        zs, zsa, target_zs = self.cache_feature_fn(observations, actions, next_observations)
        self.cached_zs[:count].copy_(zs)
        self.cached_zsa[:count].copy_(zsa)
        self.cached_target_zs[:count].copy_(target_zs)
        if refresh_policy:
            alpha, beta = self.agent.policy(next_observations)
            self.cached_alpha[:count].copy_(alpha)
            self.cached_beta[:count].copy_(beta)
        self.cache_generation += 1
        self.cache_target_version = self.target_version

    def _cached_critic_loss(self, observations, actions, next_observations, rewards, terminations, indices):
        agent, args = self.agent, self.args
        with torch.no_grad():
            alpha, beta = self.cached_alpha[indices], self.cached_beta[indices]
            native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1-1e-6)
            draws, batch, dim = native.shape
            repeated = next_observations.unsqueeze(0).expand(draws, -1, -1).reshape(draws*batch, -1)
            physical = (2*native-1).reshape(draws*batch, dim)
            target_zs = self.cached_target_zs[indices][None].expand(draws, -1, -1).reshape(draws*batch, -1)
            target_zsa = agent.fixed_encoder_target.zsa(target_zs, physical)
            next_q = agent.critic_target(repeated, physical, target_zsa, target_zs).min(1).values
            next_q = next_q.view(draws, batch).mean(0).unsqueeze(-1)
            if args.target_range:
                clipped = next_q.clamp(self.min_target, self.max_target)
                clip_fraction = (clipped != next_q).float().mean()
            else:
                clipped, clip_fraction = next_q, torch.zeros((), device=next_q.device)
            targets = rewards+args.gamma*(1-terminations)*clipped
            zs, zsa = self.cached_zs[indices], self.cached_zsa[indices]
        prediction = agent.critic(observations, actions, zsa, zs)
        td = (prediction-targets).abs()
        loss = lap_huber(td, args.min_priority)
        return loss, td.detach(), targets.detach(), prediction.detach(), clip_fraction, next_q.detach(), clipped.detach()

    def _sample_rows(self, uniforms):
        cumulative = self.buffer.priority.cumsum(0)
        total = cumulative.gather(0, self.buffer.last).squeeze(0)
        indices = torch.searchsorted(cumulative, uniforms*total, right=True)
        indices = torch.minimum(indices, self.buffer.last)
        rows = self.buffer.data[indices]
        normalized = normalize_rows(rows, self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales)
        return rows, indices, self.buffer.priority[indices]/total, normalized

    @torch.no_grad()
    def _finish(self, rows, indices, probabilities, observations, actions, next_observations,
                rewards, terminations, encoder_loss, critic_loss, td, targets, prediction,
                clip_fraction, bootstrap_before, bootstrap_after, encoder_before, critic_before,
                encoder_norm, critic_norm):
        absolute_td = td.max(1).values
        priorities = absolute_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
        self.buffer.update_priorities(indices, priorities)
        torch.maximum(self.buffer.max_priority, priorities.max(), out=self.buffer.max_priority)
        torch.minimum(self.running_min, targets.min(), out=self.running_min)
        torch.maximum(self.running_max, targets.max(), out=self.running_max)
        self.metrics.copy_(torch.stack((
            encoder_loss, critic_loss, prediction.mean(), targets.mean(), td.mean(),
            (absolute_td <= self.args.min_priority).float().mean(),
            (td >= self.args.min_priority).float().mean(), clip_fraction,
            encoder_norm, critic_norm, encoder_norm, critic_norm,
            (self.agent.critic.head_weight-critic_before).square().mean().sqrt(),
            (self.agent.encoder.zs3.weight-encoder_before).square().mean().sqrt(),
        )))
        self.metrics_accumulator.add_(self.metrics)
        for name, value in (("observations", observations), ("actions", actions),
                            ("next_observations", next_observations), ("rewards", rewards),
                            ("terminations", terminations), ("targets", targets),
                            ("bootstrap_before_clip", bootstrap_before), ("bootstrap_after_clip", bootstrap_after),
                            ("probabilities", probabilities), ("indices", indices),
                            ("clusters", rows[:, self.buffer.fields["clusters"]])):
            self.history[name].index_copy_(0, self.history_position, value.detach().unsqueeze(0))
        self.history["target_versions"].index_copy_(0, self.history_position, self.version_tensor)
        self.history_position.add_(1).remainder_(self.args.critic_updates_per_rollout)

    def _step(self):
        if self.sample_fn is None:
            rows, indices, probabilities = self.buffer.sample(self.args.critic_batch_size)
            normalized = normalize_rows(rows, self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales)
        else:
            # Preserve the original CUDA RNG operation outside compilation;
            # compiling rand would select a different random-number backend.
            uniforms = torch.rand(self.args.critic_batch_size, device=self.metrics.device)
            rows, indices, probabilities, normalized = self.sample_fn(uniforms)
        observations, actions, next_observations, rewards, terminations = normalized
        encoder_before = self.agent.encoder.zs3.weight.detach().clone()
        critic_before = self.agent.critic.head_weight.detach().clone()
        self.encoder_optimizer.zero_grad(set_to_none=False)
        encoder_loss = self.encoder_loss_fn(observations, actions, next_observations)
        encoder_loss.backward()
        # Keep the efficient batched C++ foreach norm; these diagnostics do not
        # clip the TD7 gradients and Adam does not mutate them.
        encoder_norm = nn.utils.get_total_norm(
            [p.grad for p in self.encoder_parameters if p.grad is not None], foreach=True)
        self.encoder_optimizer.step()
        self.critic_optimizer.zero_grad(set_to_none=False)
        inputs = (observations, actions, next_observations, rewards, terminations)
        if self.args.critic_feature_cache:
            inputs = (*inputs, indices)
        critic_loss, td, targets, prediction, clip_fraction, before, after = self.critic_loss_fn(*inputs)
        critic_loss.backward()
        critic_norm = nn.utils.get_total_norm(
            [p.grad for p in self.critic_parameters if p.grad is not None], foreach=True)
        self.critic_optimizer.step()
        self.finish_fn(rows, indices, probabilities, observations, actions, next_observations,
                       rewards, terminations, encoder_loss.detach(), critic_loss.detach(), td,
                       targets, prediction, clip_fraction, before, after, encoder_before, critic_before,
                       encoder_norm, critic_norm)

    def _record_step(self):
        self._step()  # _finish records every SGD step's metrics exactly once.

    def _block_step(self):
        for _ in range(self.args.critic_graph_block_size):
            self._record_step()

    def capture(self):
        # Capture every critic graph together: capture_steps establishes one
        # persistent grad storage shared by every graph before recording them.
        # Capturing a second family later would replace grad tensors referenced
        # by the first graph. Extra warmup must also leave the RNG unchanged.
        if self.args.critic_feature_cache and self.cache_generation == 0:
            self.refresh_feature_cache(refresh_policy=True)
        random_state = torch.cuda.get_rng_state(self.metrics.device)
        functions = [self._record_step]
        if self.args.critic_graph_block_size > 1:
            functions.append(self._block_step)
        graphs = capture_steps(
            functions, optimizers=[self.encoder_optimizer, self.critic_optimizer],
            state_tensors=[self.buffer.priority, self.buffer.max_priority, self.running_min,
                           self.running_max, self.metrics, self.metrics_accumulator,
                           self.history_position, *self.history.values()],
        )
        self.graph = graphs[0]
        self.block_graph = graphs[1] if len(graphs) > 1 else None
        torch.cuda.set_rng_state(random_state, self.metrics.device)

    @torch.no_grad()
    def hard_update(self):
        # Copy OLD fixed encoder into its target before installing the newest one.
        self.agent.critic_target.load_state_dict(self.agent.critic.state_dict())
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.agent.fixed_encoder.load_state_dict(self.agent.encoder.state_dict())
        self.min_target.copy_(self.running_min)
        self.max_target.copy_(self.running_max)
        self.buffer.max_priority.copy_(self.buffer.priority.max())
        self.target_version += 1
        self.version_tensor.fill_(self.target_version)
        self.refresh_feature_cache(refresh_policy=False)

    def train_rollout(self):
        self.refresh_feature_cache(refresh_policy=True)
        if self.graph is None:
            self.capture()
        self.history_position.zero_()
        self.metrics_accumulator.zero_()
        remaining = self.args.critic_updates_per_rollout
        self.last_graph_launches = 0
        while remaining:
            until_target = (self.next_target_update-self.sampled_examples)//self.args.critic_batch_size
            if until_target < 1:
                raise ValueError("target cadence counters must point to a future full critic update")
            block = self.args.critic_graph_block_size
            count = block if self.block_graph is not None and min(remaining, until_target) >= block else 1
            (self.block_graph if count > 1 else self.graph).replay()
            remaining -= count
            self.last_graph_launches += 1
            self.updates += count
            self.sampled_examples += count*self.args.critic_batch_size
            if self.sampled_examples >= self.next_target_update:
                self.hard_update()
                self.next_target_update += self.args.target_update_samples
        return self.metrics_accumulator/self.args.critic_updates_per_rollout


def pathwise_actor_loss(agent, observations, old_native, old_logprobs, args, critic_view=None,
                        critic_observations=None, zs=None):
    """Negative current-policy Q expectation; stored actions only diagnose drift."""
    if critic_view is None:
        critic_view = ActorQView(agent)
    critic_observations = observations if critic_observations is None else critic_observations
    alpha, beta = agent.policy(observations, zs)
    distribution = Beta(alpha, beta, validate_args=False)
    # PyTorch uses Dirichlet's implicit concentration gradient. Replaying a
    # Gamma rejection sampler's RNG is not a valid finite-difference check.
    native = distribution.rsample((args.pathwise_samples,)).clamp(1e-6, 1-1e-6)
    samples, batch, dim = native.shape
    repeated = critic_observations.unsqueeze(0).expand(samples, -1, -1).reshape(samples*batch, -1)
    q = critic_view(repeated, (2*native-1).reshape(samples*batch, dim))
    loss = -q.mean()
    with torch.no_grad():
        entropy = (distribution.entropy()+agent.log_action_scale).sum(-1).mean()
        logprobs = (distribution.log_prob(old_native)-agent.log_action_scale).sum(-1)
        logratio = logprobs-old_logprobs
        ratio = logratio.exp()
        approximate_kl = ((ratio-1)-logratio).mean()
        # This is an old-action ratio diagnostic, never a clipping operator.
        outside_ratio_band = ((ratio-1).abs() > args.clip_coef).float().mean()
    return loss, torch.stack((loss.detach(), entropy, approximate_kl, outside_ratio_band))


def actor_loss(agent, observations, native, old_logprobs, advantages, args, critic_view=None,
               critic_observations=None):
    return pathwise_actor_loss(agent, observations, native, old_logprobs, args, critic_view, critic_observations)


def flat_actor(parameters):
    return torch.cat([parameter.flatten() for parameter in parameters])


def split_actor(vector, parameters):
    result, offset = [], 0
    for parameter in parameters:
        result.append(vector[offset:offset+parameter.numel()].view_as(parameter))
        offset += parameter.numel()
    return result


def beta_fisher_product(concentrations, weights, aa, bb, cross, vector):
    """J^T I_Beta J v at one frozen reference actor, for any differentiable actor.

    `concentrations` maps a weight tuple to the (rows, 2d) stacked Beta
    (alpha, beta) at the cached rollout states; J is its Jacobian at `weights`.
    Forward mode gives J v, the analytic per-action 2x2 Beta Fisher (aa, bb,
    cross; paired per physical action, state mean) maps it to a cotangent, and
    reverse mode pulls that back to the parameters.
    """
    dtype = weights[0].dtype
    tangents = tuple(split_actor(vector.to(dtype), weights))
    _, tangent = torch.func.jvp(concentrations, (weights,), (tangents,))
    da, db = tangent.double().chunk(2, -1)
    rows = tangent.shape[0]
    cotangent = torch.cat(((aa*da+cross*db)/rows, (cross*da+bb*db)/rows), -1).to(dtype)
    return concentration_vjp(concentrations, weights, cotangent).to(vector.dtype)


def concentration_vjp(concentrations, weights, cotangent):
    """J^T cotangent: pull per-state (alpha, beta) cotangents back to the actor parameters."""
    _, pullback = torch.func.vjp(concentrations, weights)
    (parameter_gradients,) = pullback(cotangent)
    return flat_actor(parameter_gradients)


def beta_kl_descent(concentrations, weights, alpha, beta, old_alpha, old_beta):
    """-grad_theta mean_s sum_i KL(old Beta || Beta(alpha, beta)) at the reference actor.

    dKL/dalpha = psi(alpha)-psi(alpha+beta) - (psi(a)-psi(a+b)), likewise beta.
    The KL's Hessian in (alpha, beta) is exactly the Beta Fisher at (alpha, beta),
    so J^T I J is this objective's Gauss-Newton matrix (exact at zero residual).
    """
    a, b = old_alpha.double(), old_beta.double()
    old_total, total = torch.digamma(a+b), torch.digamma(alpha+beta)
    rows, dtype = alpha.shape[0], weights[0].dtype
    ga = -(torch.digamma(alpha)-total-torch.digamma(a)+old_total)/rows
    gb = -(torch.digamma(beta)-total-torch.digamma(b)+old_total)/rows
    return concentration_vjp(concentrations, weights, torch.cat((ga, gb), -1).to(dtype)).double()


class ActorTrainer:
    """Fixed-parameter expected-Q gradient and a frozen-metric natural trust step.

    Gradient chunks and GPU-masked CG iterations are manually captured. There
    is no actor optimizer, stateful preconditioner, actor LR or LR annealing.
    """
    def __init__(self, agent, args, device):
        self.agent, self.args, self.device = agent, args, device
        self.parameters = tuple(agent.actor.parameters())
        self.optimizer = None
        self.critic_view = ActorQView(agent)
        dtype = self.parameters[0].dtype
        self.observations = torch.empty(args.batch_size, agent.state_dim, device=device, dtype=dtype)
        self.critic_observations = torch.empty_like(self.observations)
        self.native_actions = torch.empty(args.batch_size, agent.action_dim, device=device, dtype=dtype)
        self.old_logprobs = torch.empty(args.batch_size, device=device, dtype=dtype)
        self.indices = torch.arange(args.minibatch_size, device=device)
        size = sum(p.numel() for p in self.parameters)
        self.gradient_sum = torch.zeros(size, device=device, dtype=torch.float64)
        self.metrics_history = torch.zeros(1, 4, device=device, dtype=torch.float64)
        self.gradient_norms = torch.zeros(1, device=device, dtype=torch.float64)
        self.base_weights = tuple(p.detach().clone() for p in self.parameters)
        # rollback_weights: start point of the current line search (theta_old, or the
        # distilled theta). behavior_weights: theta_old, restored with the old snapshot.
        self.rollback_weights = tuple(p.detach().clone() for p in self.parameters)
        self.behavior_weights = tuple(p.detach().clone() for p in self.parameters)
        self.snapshot_parameters = tuple(agent.actor_encoder.parameters())
        self.rollback_snapshot = tuple(p.detach().clone() for p in self.snapshot_parameters)
        self.snapshot_version, self.zs_report, self.distill_cg_residual = 0, {}, None
        self.actor_zs = torch.empty(args.batch_size, args.zs_dim, device=device, dtype=dtype)
        self.aa = torch.empty(args.batch_size, agent.action_dim, device=device, dtype=torch.float64)
        self.bb, self.cross = torch.empty_like(self.aa), torch.empty_like(self.aa)
        self.basis_alpha, self.basis_beta = torch.empty_like(self.aa), torch.empty_like(self.aa)
        self.cg_x = torch.zeros(size, device=device, dtype=torch.float64)
        self.cg_residual, self.cg_direction = torch.zeros_like(self.cg_x), torch.zeros_like(self.cg_x)
        self.cg_squared = torch.zeros((), device=device, dtype=torch.float64)
        self.cg_initial_squared = torch.zeros_like(self.cg_squared)
        self.cg_active = torch.zeros((), device=device, dtype=torch.bool)
        self.cg_failed = torch.zeros_like(self.cg_active)
        self.cg_count = torch.zeros((), device=device, dtype=torch.long)
        self.probe_vector, self.probe_result = torch.zeros_like(self.cg_x), torch.zeros_like(self.cg_x)
        self.graphs = None
        self.last_report, self.burst_number = {}, 0
        self.validation_generator = torch.Generator(device=device)
        self.policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        self.validation_q = graph_compile(self.critic_view.__call__) if args.compile else self.critic_view
        def objective(policy_obs, critic_obs, native, old_logprobs, zs):
            return pathwise_actor_loss(agent, policy_obs, native, old_logprobs, args,
                                       self.critic_view, critic_obs, zs)
        self.objective = graph_compile(objective) if args.compile else objective
        def concentrations(weights):
            # The Fisher's rollout states and cached zs; only the weights vary.
            return actor_concentrations(agent.actor, weights, self.observations, self.actor_zs)
        self.concentrations = concentrations
        def product(vector):
            return beta_fisher_product(concentrations, self.base_weights, self.aa, self.bb, self.cross, vector)
        self.fisher_product = graph_compile(product) if args.compile else product
        def kl_descent(old_alpha, old_beta):
            return beta_kl_descent(concentrations, self.base_weights,
                                   self.basis_alpha, self.basis_beta, old_alpha, old_beta)
        self.kl_descent = graph_compile(kl_descent) if args.compile else kl_descent

    @torch.no_grad()
    def load_rollout(self, observations, native_actions, old_logprobs, advantages=None, critic_observations=None):
        self.observations.copy_(observations)
        self.critic_observations.copy_(observations if critic_observations is None else critic_observations)
        self.native_actions.copy_(native_actions)
        self.old_logprobs.copy_(old_logprobs)
        self.gradient_sum.zero_()
        self.metrics_history.zero_()
        self.gradient_norms.zero_()
        self._load_basis()

    @torch.no_grad()
    def _load_basis(self):
        """Cache the current snapshot's zs and the Fisher reference actor's activations."""
        self.actor_zs.copy_(self.agent.actor_encoder.zs(self.observations))
        self._load_fisher_basis()

    @torch.no_grad()
    def _load_fisher_basis(self):
        """Re-linearize the Fisher at the live actor, keeping the cached zs."""
        for saved, parameter in zip(self.base_weights, self.parameters):
            saved.copy_(parameter)
        alpha, beta = self.concentrations(self.base_weights).double().chunk(2, -1)
        self.basis_alpha.copy_(alpha)
        self.basis_beta.copy_(beta)
        common = -torch.polygamma(1, alpha+beta)
        self.cross.copy_(common)
        self.aa.copy_(torch.polygamma(1, alpha)+common)
        self.bb.copy_(torch.polygamma(1, beta)+common)

    def _gradient_step(self):
        policy_obs = self.observations.index_select(0, self.indices)
        critic_obs = self.critic_observations.index_select(0, self.indices)
        native = self.native_actions.index_select(0, self.indices)
        logprob = self.old_logprobs.index_select(0, self.indices)
        zs = self.actor_zs.index_select(0, self.indices)
        loss, metrics = self.objective(policy_obs, critic_obs, native, logprob, zs)
        gradient = flat_actor(torch.autograd.grad(loss, self.parameters))
        chunks = self.args.actor_gradient_passes*(self.args.batch_size//self.args.minibatch_size)
        with torch.no_grad():
            self.gradient_sum.add_(gradient.double(), alpha=-1/chunks)
            self.metrics_history.add_(metrics.double().unsqueeze(0)/chunks)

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

    def capture(self):
        self.graphs = capture_steps(
            [self._gradient_step, self._cg_step, self._probe_step], optimizers=[],
            state_tensors=[self.gradient_sum, self.metrics_history, self.gradient_norms,
                           self.cg_x, self.cg_residual, self.cg_direction, self.cg_squared,
                           self.cg_initial_squared, self.cg_active, self.cg_failed,
                           self.cg_count, self.probe_vector, self.probe_result],
        )

    @torch.no_grad()
    def solve(self, gradient, iterations=None):
        """Return an approximate damped natural direction and true residual."""
        self.cg_x.zero_()
        self.cg_residual.copy_(gradient)
        self.cg_direction.copy_(gradient)
        self.cg_initial_squared.copy_(gradient@gradient)
        self.cg_squared.copy_(self.cg_initial_squared)
        self.cg_active.copy_(self.cg_initial_squared > 0)
        self.cg_failed.zero_()
        self.cg_count.zero_()
        for _ in range(self.args.actor_cg_iterations if iterations is None else iterations):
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
    def _restore_behavior(self):
        """Return to (theta_old, old snapshot): exactly the stored behavior law's actor."""
        for parameter, saved in zip(self.parameters, self.behavior_weights):
            parameter.copy_(saved)
        self._restore_snapshot()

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

    @torch.no_grad()
    def _distill_switch(self, old_alpha, old_beta, limit):
        """Adopt the current fixed encoder, then refit theta to the behavior law under it.

        Each Gauss-Newton step solves (F + damping) d = -grad KL(behavior || pi_theta(.|s, new zs))
        with the Beta Fisher re-linearized at the current theta, then halves t from 1
        until the measured full-rollout KL strictly decreases. Returns (raw switch KL,
        residual KL, accepted GN steps, adopted); if the residual alone exceeds the limit
        the old snapshot and theta_old are restored (v26's no-switch path).
        """
        for saved, parameter in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(parameter)
        for parameter, value in zip(self.snapshot_parameters, self.agent.fixed_encoder.parameters()):
            parameter.copy_(value)
        self._load_basis()
        before = current = float(exact_beta_kl(old_alpha, old_beta, *self._policy()))
        steps, self.distill_cg_residual = 0, None
        for _ in range(self.args.zs_distill_steps if math.isfinite(current) else 0):
            if current <= 0:
                break
            for saved, parameter in zip(self.rollback_weights, self.parameters):
                saved.copy_(parameter)
            self._load_fisher_basis()
            direction, _, relative = self.solve(self.kl_descent(old_alpha, old_beta), self.args.zs_distill_cg_iterations)
            self.distill_cg_residual = relative  # device scalar; read once at report time
            scale, improved = 1., False
            for _ in range(self.args.actor_kl_backtracks):
                measured = self._candidate_kl(direction, scale, old_alpha, old_beta)
                if math.isfinite(measured) and measured < current:
                    current, improved = measured, True
                    break
                scale *= .5
            if not improved:
                self._restore_actor()
                break
            steps += 1
        adopted = math.isfinite(current) and current <= limit
        if adopted:
            self._load_fisher_basis()  # the Q step's Fisher is linearized at the distilled theta
        else:
            self._restore_behavior()
        return before, current, steps, adopted

    def _policy(self):
        return self.policy_statistics(self.observations, self.actor_zs)

    @torch.no_grad()
    def _candidate_kl(self, direction, scale, old_alpha, old_beta):
        self._set_candidate(direction, scale)
        alpha, beta = self._policy()
        return float(exact_beta_kl(old_alpha, old_beta, alpha, beta))

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed):
        """Independent action MC at the same fixed rollout states, not returns."""
        count, n = self.args.actor_validation_samples, self.args.batch_size
        states = self.critic_observations[None].expand(count, -1, -1).reshape(count*n, -1)
        values = []
        for alpha, beta in ((reference_alpha, reference_beta), (candidate_alpha, candidate_beta)):
            self.validation_generator.manual_seed(seed)
            concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
            native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
            actions = (2*native.clamp(1e-6, 1-1e-6)-1).reshape(count*n, self.agent.action_dim)
            rows = []
            for obs, action in zip(states.split(self.args.actor_validation_batch_size),
                                   actions.split(self.args.actor_validation_batch_size)):
                rows.append(self.validation_q(obs, action).mean(-1).double())
            values.append(torch.cat(rows).view(count, n))
        paired = values[1]-values[0]
        return paired.mean(), (paired.var(0, unbiased=True).sum()/count).sqrt()/n

    def controller_state_dict(self):
        return {"kind": "damped_Beta_Fisher_natural_step_jvp_vjp", "last_report": self.last_report,
                "burst_number": self.burst_number, "optimizer": None,
                "budget_schedule": "fixed_joint_KL_no_actor_LR_or_LR_annealing",
                "limit": self.args.actor_kl_target, "numerical_margin": self.args.actor_kl_margin,
                "gradient_passes": self.args.actor_gradient_passes,
                "fisher_states": self.args.batch_size, "damping": self.args.actor_fisher_damping,
                "kl_direction": "stored_behavior_Beta||candidate_Beta", "kl_scope": "joint_full_rollout_state_mean",
                "fisher_basis": "cached_reference_actor_at_fixed_historical_policy_states",
                "gain_check": "reject only gain < -multiplier*paired_action_MC_SE on fixed rollout states",
                "raw_expected_q_gradient": self.gradient_sum,
                "natural_direction": self.cg_x, "fisher_times_direction": self.probe_result,
                "fisher_reference_actor": {name: value for (name, _), value in zip(self.agent.actor.named_parameters(), self.base_weights)},
                "rollback": "restore actor parameters and zs snapshot in place; no actor optimizer/moments exist",
                "zs_snapshot_mode": self.args.zs_snapshot,
                "zs_snapshot_rule": {
                    "gated": "switch to current fixed encoder iff KL(behavior||theta_old,new zs) fits",
                    "distill": "always adopt current fixed encoder; Gauss-Newton refit of theta to "
                               "KL(behavior||theta,new zs); fall back to the old snapshot iff the residual exceeds the limit",
                    "frozen_init": "initialization encoder forever; no switch",
                }[self.args.zs_snapshot]+"; step, line search and gain gate run from the switched point against behavior",
                "zs_snapshot_version": self.snapshot_version, "zs_report": self.zs_report}

    def train_rollout(self, observations, native_actions, old_logprobs, advantages, generator,
                      critic_observations=None, old_alpha=None, old_beta=None, encoder_version=None):
        self.load_rollout(observations, native_actions, old_logprobs, advantages, critic_observations)
        with torch.no_grad():
            if old_alpha is None or old_beta is None:
                old_alpha, old_beta = (x.clone() for x in self._policy())
            limit = self.args.actor_kl_target-self.args.actor_kl_margin
            initial_alpha, initial_beta = self._policy()
            initial_kl = float(exact_beta_kl(old_alpha, old_beta, initial_alpha, initial_beta))
            if not math.isfinite(initial_kl) or initial_kl > limit:
                raise ValueError("stored behavior law is outside the actor's joint KL budget at initialization")
            for saved, parameter in zip(self.behavior_weights, self.parameters):
                saved.copy_(parameter)
        if self.graphs is None:
            self.capture()  # distillation's CG needs the captured Fisher graphs
        with torch.no_grad():
            # The candidate family is (theta_start + t*d, new zs): the switch (and
            # any distillation) is part of every candidate's measured KL to the
            # behavior law. Without a switch the start is theta_old (offset 0).
            mode = self.args.zs_snapshot
            distill_before = distill_after = distill_steps = fallback = math.nan
            self.distill_cg_residual = None
            if mode == "gated":
                switch_kl, switched = self._switch_snapshot(old_alpha, old_beta, limit)
                start_kl = switch_kl if switched else 0.
            elif mode == "distill":
                distill_before, distill_after, distill_steps, switched = self._distill_switch(old_alpha, old_beta, limit)
                switch_kl, fallback = distill_before, float(not switched)
                start_kl = distill_after if switched else 0.
            else:  # frozen_init: the initialization snapshot is never replaced
                switch_kl, switched, start_kl = math.nan, False, 0.
            budget = limit-start_kl
            for saved, parameter in zip(self.rollback_weights, self.parameters):
                saved.copy_(parameter)
        chunks = 0
        for _ in range(self.args.actor_gradient_passes):
            for indices in device_minibatches(self.args.batch_size, self.args.minibatch_size, self.device, generator):
                self.indices.copy_(indices)
                self.graphs[0].replay()
                chunks += 1
        with torch.no_grad():
            raw_norm = self.gradient_sum.norm()
            self.gradient_norms[0].copy_(raw_norm)
            multiplier = (self.args.max_grad_norm/(raw_norm+1e-6)).clamp(max=1)
            gradient = self.gradient_sum*multiplier
        direction, fisher_direction, residual = self.solve(gradient)
        with torch.no_grad():
            quadratic = float(direction@fisher_direction)
            linear = float(gradient@direction)
            damping_quadratic = float(self.args.actor_fisher_damping*(direction@direction))
            residual_value = float(residual)
            accepted, scale, gain, sem = False, 0., 0., 0.
            attempts = []
            valid_direction = (math.isfinite(quadratic) and quadratic > 0 and math.isfinite(linear) and linear > 0
                               and budget > 0)
            seed = self.args.seed+1700003+1009*self.burst_number
            self.burst_number += 1
            if valid_direction:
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
                    for trial in range(self.args.actor_gain_trials):
                        measured = self._candidate_kl(direction, scale, old_alpha, old_beta)
                        alpha, beta = self._policy()
                        if math.isfinite(measured) and measured <= limit:
                            gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                            gain, sem = float(gain_tensor), float(sem_tensor)
                        else:
                            gain, sem = math.nan, math.nan
                        good = math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier*sem
                        attempts.append({"phase": "gain", "scale": scale, "joint_kl": measured,
                                         "gain": gain, "paired_action_mc_se": sem})
                        if good and math.isfinite(measured) and measured <= limit:
                            final_alpha, final_beta = self._policy()
                            final_kl = float(exact_beta_kl(old_alpha, old_beta, final_alpha, final_beta))
                            if math.isfinite(final_kl) and final_kl <= limit:
                                accepted = True
                                break
                        scale *= .5
            switch_only = False
            if not accepted:
                self._restore_actor()
                scale, gain, sem = 0., 0., 0.
                if switched:
                    # The switch (distilled, in distill mode) alone fits the budget;
                    # keep it under the same gain gate against the behavior law.
                    alpha, beta = self._policy()
                    gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                    gain, sem = float(gain_tensor), float(sem_tensor)
                    switch_only = (math.isfinite(gain) and math.isfinite(sem)
                                   and gain >= -self.args.actor_gain_se_multiplier*sem)
                    attempts.append({"phase": "switch_only", "scale": 0., "joint_kl": start_kl,
                                     "gain": gain, "paired_action_mc_se": sem})
                    if not switch_only:
                        self._restore_behavior()
                        switched, gain, sem = False, 0., 0.
            changed = switched and encoder_version != self.snapshot_version
            if switched and encoder_version is not None:
                self.snapshot_version = encoder_version
            # Recompute zs from the live snapshot: the final law is measured, not assumed.
            alpha, beta = self.policy_statistics(self.observations)
            joint = float(exact_beta_kl(old_alpha, old_beta, alpha, beta))
            self.zs_report = {
                "zs_switch_kl": switch_kl, "zs_switch_accepted": int(switched),
                "zs_switch_only": int(switch_only), "zs_switch_changed": int(changed),
                "zs_switch_feasible": (int(switch_kl <= limit) if math.isfinite(switch_kl)
                                       else math.nan if mode == "frozen_init" else 0),
                "zs_snapshot_lag": (encoder_version-self.snapshot_version) if encoder_version is not None else 0,
                # distill only (NaN otherwise): raw switch KL, residual after refit,
                # accepted Gauss-Newton steps, and whether the residual forced a fallback.
                "zs_distill_kl_before": distill_before, "zs_distill_kl_after": distill_after,
                "zs_distill_steps": distill_steps, "zs_distill_fallback": fallback,
                "zs_distill_cg_relative_residual": (math.nan if self.distill_cg_residual is None
                                                    else float(self.distill_cg_residual)),
            }
            self.last_report = {
                "accepted": int(accepted), "skipped": int(not accepted), "accepted_updates": int(accepted),
                "joint_kl": joint, "budget_utilization": joint/self.args.actor_kl_target,
                "kl_checks": len(attempts), "accepted_scale": scale,
                "estimated_q_gain": gain, "paired_action_mc_se": sem,
                "cg_iterations": int(self.cg_count), "cg_replays": self.args.actor_cg_iterations,
                "fisher_probe_replays": 1, "cg_true_relative_residual": residual_value,
                "cg_failed_curvature": int(self.cg_failed),
                "cg_converged": int(residual_value <= self.args.actor_cg_tolerance),
                "cg_status": "converged" if residual_value <= self.args.actor_cg_tolerance else "approximate",
                "fisher_direction_quadratic": quadratic, "clipped_gradient_dot_direction": linear,
                "damping_direction_quadratic": damping_quadratic,
                "raw_gradient_norm": float(raw_norm), "applied_gradient_norm": float(gradient.norm()),
                "gradient_chunks": chunks, "gradient_passes": self.args.actor_gradient_passes,
                "gradient_action_queries": self.args.batch_size*self.args.actor_gradient_passes*self.args.pathwise_samples,
                "validation_q_queries": sum(attempt["phase"] == "gain" for attempt in attempts)*2*self.args.actor_validation_samples*self.args.batch_size,
                "fisher_states": self.args.batch_size, "validation_seed": seed, "attempts": attempts,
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
    if (args.actor_fisher_damping <= 0 or args.actor_cg_tolerance <= 0
            or args.actor_validation_samples < 2 or args.actor_gain_se_multiplier < 0
            or args.actor_kl_refinements < 0):
        raise ValueError("invalid Fisher damping, CG tolerance or independent action-MC validation budget")
    if not args.cuda:
        raise ValueError("SALE-Q requires CUDA")
    if args.actor_arch not in {"tanh", "residual", "anchored"} or args.beta_head not in {"softplus", "mode_softplus"}:
        raise ValueError("unsupported actor trunk or Beta head")
    if args.zs_snapshot not in {"distill", "frozen_init", "gated"}:
        raise ValueError("zs_snapshot must be distill, frozen_init or gated")
    if args.actor_width < 1 or args.actor_blocks < 1:
        raise ValueError("the actor trunk needs a positive width and at least one residual block")
    if args.zs_distill_steps < 0 or args.zs_distill_cg_iterations < 1:
        raise ValueError("zs_distill_steps must be nonnegative and zs_distill_cg_iterations positive")
    if (args.critic_gradient_rule, args.encoder_gradient_rule) != ("unclipped_td7", "unclipped_td7"):
        raise ValueError("v47 preserves the unclipped author TD7 critic/encoder gradient rule")
    if args.critic_reward_units != "raw":
        raise ValueError("v47 is the raw-reward TD7 control; critic_reward_units must be raw")
    if args.actor_mode == "pathwise_fisher" and args.ent_coef != 0.:
        raise ValueError("the pathwise actor has no entropy penalty; ent_coef must be zero")
    if args.actor_mode != "pathwise_fisher" or args.critic_data not in {"fresh", "replay"}:
        raise ValueError("v47 uses one Fisher pathwise trust step; critic_data must be fresh or replay")
    if args.env_backend not in {"auto", "native", "threaded", "sync"}:
        raise ValueError("invalid environment backend")
    positive = (args.num_envs, args.num_steps, args.actor_gradient_passes, args.actor_gradient_batch_size,
                args.actor_cg_iterations, args.actor_kl_backtracks, args.actor_gain_trials, args.actor_validation_batch_size,
                args.hidden_dim, args.zs_dim, args.critic_batch_size, args.critic_updates_per_rollout, args.critic_graph_block_size,
                args.target_update_samples, args.baseline_samples, args.next_policy_samples, args.pathwise_samples, args.env_threads,
                args.min_priority, args.max_grad_norm)
    if min(positive) <= 0 or not 0 <= args.lap_alpha <= 1:
        raise ValueError("batch dimensions and scales must be positive; LAP alpha must lie in [0,1]")
    args.batch_size = args.num_envs*args.num_steps
    if args.batch_size % args.actor_gradient_batch_size:
        raise ValueError("actor_gradient_batch_size must divide the full rollout evenly")
    args.minibatch_size = args.actor_gradient_batch_size
    if args.target_update_samples % args.critic_batch_size:
        raise ValueError("target_update_samples must be divisible by critic_batch_size")
    if args.replay_capacity < args.batch_size or args.checkpoint_interval < 0:
        raise ValueError("replay capacity must fit a rollout; checkpoint interval must be nonnegative")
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


def needs_prefit_snapshot(*, periodic, stopping, iteration, num_iterations):
    # The final full rollout usually stops below the requested timestep budget,
    # so a final checkpoint cannot depend on crossing a periodic threshold.
    return periodic or stopping or iteration == num_iterations


def prefit_snapshot(agent, trainer, actor_optimizer, global_step):
    return cpu_tree({
        "critic": agent.critic.state_dict(), "fixed_encoder": agent.fixed_encoder.state_dict(),
        "actor": agent.actor.state_dict(), "actor_encoder": agent.actor_encoder.state_dict(),
        "encoder": agent.encoder.state_dict(),
        "optimizers": {"actor": optimizer_checkpoint_state(actor_optimizer),
                       "critic": trainer.critic_optimizer.state_dict(),
                       "encoder": trainer.encoder_optimizer.state_dict()},
        "global_step": global_step, "target_version": trainer.target_version,
        "sampled_examples": trainer.sampled_examples, "critic_updates": trainer.updates,
        "training_history": trainer.history, "history_valid": trainer.updates > 0,
        "data_priorities": trainer.buffer.priority[:trainer.buffer.size],
    })


def checkpoint_payload(agent, trainer, actor_optimizer, args, obs_norm, rew_norm,
                       global_step, iteration, audit_batch, prefit, shuffle_state, actor_q_snapshot=None, actor_fisher_state=None):
    return cpu_tree({
        "version": 47, "implementation_sha256": IMPLEMENTATION_SHA256,
        "matched_fast_zs_v28_implementation_sha256": MATCHED_FAST_ZS_V28_SHA256,
        "matched_v21_implementation_sha256": MATCHED_V21_SHA256,
        "matched_fast_v19_implementation_sha256": MATCHED_FAST_V19_SHA256,
        "matched_fast_v22_implementation_sha256": MATCHED_FAST_V22_SHA256,
        "matched_zs_v26_implementation_sha256": MATCHED_ZS_V26_SHA256,
        "zs_snapshot": args.zs_snapshot,
        "actor_update": args.actor_mode,
        "actor_Q_source": "postfit_action_return_split_coordinates_fisher",
        "actor_audit_schema": "pathwise_fisher_trust_v47",
        "normalization": {"observations": "pooled_across_envs",
                          "reward_statistics": "per_env_diagnostic_only", "critic_rewards": "raw"},
        "critic_execution": {"feature_cache": args.critic_feature_cache,
                             "fuse_sample": args.critic_fuse_sample, "fuse_finish": args.critic_fuse_finish,
                             "autotune": args.critic_autotune, "graph_block_size": args.critic_graph_block_size,
                             "cache_refresh": "every critic burst and after exact fixed/target encoder staging",
                             "precision": "float32_highest_allow_tf32_false"},
        "actor_controller_enabled": True,
        "actor_optimizer": "none_natural_proposal",
        "actor_budget_schedule": "fixed_joint_KL_no_actor_LR",
        "actor_fisher_state": actor_fisher_state,
        "actor_kl_constrained": True,
        "q_gain_gate_enabled": True,
        "observation_coordinates": {"policy": "stored_behavior_observations",
                                    "actor_zs": "actor_encoder_snapshot_of_stored_behavior_observations",
                                    "critic": "raw_states_normalized_with_frozen_end_of_rollout_stats",
                                    "critic_fit": "same_canonical_observation_pairs"},
        "actor_advantages_role": "diagnostic_only",
        "score_actor_audit_supported": False,
        "actor_ratio_role": "diagnostic_only",
        "actor_q_snapshot": actor_q_snapshot,
        "actor_q_snapshot_matches_audit": actor_q_snapshot is not None,
        "gradient_rules": {"critic": "unclipped_td7", "encoder": "unclipped_td7",
                           "actor": "global_l2_clip_of_accumulated_gradient_before_natural_solve", "actor_max_grad_norm": args.max_grad_norm},
        "reward_units": {
            "critic": "raw", "mc_baseline": "raw", "point_q": "raw",
            "actor_advantages": "raw_diagnostic_only",
            "gae_values": "normalized_frozen_owner_scale",
            "gae_rewards": "normalized_frozen_owner_scale_clipped_10",
            "gae_scale_snapshot": "end_of_rollout",
            "rollout_normalized_rewards": "normalized_time_varying_scale_clipped_10",
        },
        "software": {"torch": str(torch.__version__), "numpy": np.__version__, "gymnasium": gym.__version__},
        "agent": agent.state_dict(), "args": vars(args),
        "prefit": prefit, "prefit_matches_audit": prefit is not None,
        "audit_batch": audit_batch, "training_history": trainer.history,
        "data_priorities": trainer.buffer.priority[:trainer.buffer.size],
        "optimizers": {"actor": optimizer_checkpoint_state(actor_optimizer),
                       "critic": trainer.critic_optimizer.state_dict(),
                       "encoder": trainer.encoder_optimizer.state_dict()},
        "normalizers": {
            "obs_means": obs_norm.means.copy(), "obs_variances": obs_norm.variances.copy(),
            "obs_counts": obs_norm.counts.copy(), "reward_means": rew_norm.means.copy(),
            "reward_variances": rew_norm.variances.copy(), "reward_counts": rew_norm.counts.copy(),
            "discounted_returns": rew_norm.returns.copy(),
        },
        "counters": {"global_step": global_step, "iteration": iteration,
                     "critic_updates": trainer.updates, "sampled_examples": trainer.sampled_examples,
                     "target_version": trainer.target_version,
                     "next_target_update": trainer.next_target_update,
                     "buffer_size": trainer.buffer.size, "buffer_ptr": trainer.buffer.ptr},
        "target_bounds": {"minimum": trainer.min_target, "maximum": trainer.max_target,
                          "running_minimum": trainer.running_min, "running_maximum": trainer.running_max},
        "actor_shuffle_state": shuffle_state,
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
        writer.add_text("actor_update", "One natural expected-Q trust step per rollout: ten fixed-parameter MC passes, "
                        "full-rollout Beta Fisher (jvp/vjp of the actor), damped approximate CG, exact joint forward KL <= .03. "
                        "No actor Adam/LR/annealing, PPO clip, entropy or uncertainty. The maximum KL budget stays fixed. "
                        "Independent action MC rejects clearly negative frozen-Q gain; this is not a return guarantee. "
                        "Critic inputs use canonical fitting coordinates; policy inputs remain historical.")
        writer.add_text("adaptations", "Author TD7 SALE/critic/LAP/Huber/staged targets; current stochastic Beta "
                        "next-policy draws replace deterministic target-policy smoothing. Actor is Beta over "
                        f"a {args.actor_arch} trunk of cat(tanh(W_obs obs), zs), with a {args.beta_head} Beta head. "
                        "zs comes from a frozen actor-encoder snapshot, "
                        f"moved only at actor updates (zs_snapshot={args.zs_snapshot}; distill refits theta to the behavior law "
                        "under the new zs), always within the KL budget. TD7 critic and SALE encoder gradients are unclipped; "
                        "Actor gradients clip at 0.5. No uncertainty intervention.")
        writer.add_text("reward_units", "Critic/LAP/Huber/target bounds/Q actor advantages: raw environment reward. "
                        "GAE values and recomputed rewards: frozen end-of-rollout owner scale; rewards clip at 10. "
                        "If that clipping is active, scaled raw Q is not exactly the clipped-reward value.")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        capacity = args.batch_size if args.critic_data == "fresh" else args.replay_capacity
        buffer = LAPBuffer(capacity, agent.state_dim, agent.action_dim, device)
        trainer = CriticTrainer(agent, buffer, args, device)
        actor_trainer = ActorTrainer(agent, args, device)
        actor_optimizer = actor_trainer.optimizer
        rollout_statistics = graph_compile(agent.rollout_statistics) if args.compile else agent.rollout_statistics
        expected_value = graph_compile(agent.get_value) if args.compile else agent.get_value
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        if len(obs_shape) != 1:
            raise ValueError("SALE-Q expects flat observations")
        d = agent.action_dim
        host_actor = ZsHostActor(agent.actor, agent.actor_encoder, args.num_envs)
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        sample_actions = make_beta_sampler(args.num_envs, d, low, high, parameterization=args.beta_head)
        sampling_generator = np.random.default_rng(args.seed)

        def act(observations):
            logits = host_actor(observations)
            behavior_alpha, behavior_beta = beta_concentrations_host(logits, args.beta_head)
            native, actions = sample_actions(logits, sampling_generator)
            if not np.isfinite(actions).all():
                raise FloatingPointError("actor produced nonfinite actions")
            return native, actions.reshape((args.num_envs,)+agent.action_shape), behavior_alpha, behavior_beta

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device,
            store_transition_observations=True, non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "native_actions": (d,),
                    "behavior_alpha": (d,), "behavior_beta": (d,),
                    "raw_observations": obs_shape, "raw_next": obs_shape,
                    "raw_rewards": (1,), "env_ids": (1,), "clusters": (1,)},
        )
        resources.callback(transfer.close)
        obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        env_ids = np.arange(args.num_envs, dtype=np.float32)[:, None]
        episode_ids = np.zeros((args.num_envs, 1), dtype=np.float32)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed+1)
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
        audit_batch, prefit, shuffle_state, actor_q_snapshot = None, None, None, None
        last_saved_step, iteration = -1, 0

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
                    rewards = rew_norm.normalize(raw_rewards, terminated)
                    next_obs_np, transition = obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    transfer.push(
                        step, rewards, terminated, truncated, transition_observations=transition,
                        observations=observations, native_actions=native,
                        behavior_alpha=behavior_alpha, behavior_beta=behavior_beta,
                        raw_observations=raw_observations, raw_next=raw_transition,
                        raw_rewards=np.asarray(raw_rewards)[:, None], env_ids=env_ids,
                        clusters=episode_ids*args.num_envs+env_ids,
                    )
                episode_ids[:, 0] += np.logical_or(terminated, truncated)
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

            checkpoint_due = bool(args.checkpoint_interval and global_step >= next_checkpoint)
            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                trainer.set_normalizers(obs_norm, rew_norm)
                b_critic_obs, b_critic_next_obs = canonical_observation_pairs(
                    batch.fields["raw_observations"].flatten(0, 1),
                    batch.fields["raw_next"].flatten(0, 1), batch.fields["env_ids"].flatten(0, 1),
                    trainer.obs_means, trainer.obs_scales,
                )
                b_values, b_logprobs, b_alpha, b_beta, b_q_advantages, b_mc_se, b_point_q, b_mean_q = (
                    value.clone() for value in rollout_statistics(b_obs, b_native, b_critic_obs)
                )
                # Match the actual host sampling law, including FP32 host
                # concentration arithmetic, for both KL and old log-density.
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                b_logprobs = (Beta(b_alpha, b_beta, validate_args=False).log_prob(b_native)-agent.log_action_scale).sum(-1)
                next_values = expected_value(batch.transition_observations.flatten(0, 1), b_critic_next_obs).clone()
                reward_scale_snapshot = torch.as_tensor(
                    np.sqrt(rew_norm.variances+rew_norm.epsilon), device=device, dtype=torch.float32,
                )
                b_gae_values, b_gae_next_values, b_gae_rewards, b_gae_scales, gae_clip_fraction = normalized_gae_inputs(
                    b_values, next_values, batch.fields["raw_rewards"],
                    batch.fields["env_ids"], reward_scale_snapshot,
                )
                gae_advantages, returns = gae_fn(
                    b_gae_rewards.view(args.num_steps, args.num_envs),
                    b_gae_values.view(args.num_steps, args.num_envs),
                    batch.terminations, batch.truncations,
                    b_gae_next_values.view(args.num_steps, args.num_envs), args.gamma, args.gae_lambda,
                )
                b_returns, b_gae = returns.flatten().clone(), gae_advantages.flatten().clone()
                b_advantages = b_q_advantages  # diagnostic only; pathwise objective ignores these labels
                audit_batch = {name: value.flatten(0, 1).clone() for name, value in batch.fields.items()}
                audit_batch.update({
                    "next_observations": batch.transition_observations.flatten(0, 1).clone(),
                    "critic_observations": b_critic_obs.clone(),
                    "critic_next_observations": b_critic_next_obs.clone(),
                    "rewards": b_gae_rewards.clone(), "gae_rewards": b_gae_rewards.clone(),
                    "rollout_normalized_rewards": batch.rewards.flatten().clone(),
                    "gae_values": b_gae_values.clone(), "gae_next_values": b_gae_next_values.clone(),
                    "raw_next_values": next_values.clone(), "gae_reward_scales": b_gae_scales.clone(),
                    "terminations": batch.terminations.flatten().clone(),
                    "truncations": batch.truncations.flatten().clone(),
                    "alpha": b_alpha, "beta": b_beta, "old_logprobs": b_logprobs,
                    "point_q": b_point_q, "mean_action_q": b_mean_q, "mc_baseline": b_values,
                    "mc_baseline_se": b_mc_se, "actor_advantages": b_advantages,
                    "prefit_q_advantages": b_q_advantages.clone(),
                    "gae_advantages": b_gae, "gae_returns": b_returns,
                })
                prefit = None
                actor_q_snapshot = None
                capture_prefit = needs_prefit_snapshot(
                    periodic=checkpoint_due, stopping=stopping["signal"] is not None,
                    iteration=iteration, num_iterations=args.num_iterations,
                )
                shuffle_state = shuffle_generator.get_state() if capture_prefit else None
                if capture_prefit:
                    prefit = prefit_snapshot(agent, trainer, actor_optimizer, global_step)
                buffer.add(batch.fields, batch.terminations, batch.truncations,
                           fresh=args.critic_data == "fresh")
            if stopping["signal"] is not None:
                break

            actor_ready = trainer.updates > 0
            with timer.span("critic"):
                critic_metrics = trainer.train_rollout()
            with timer.span("actor_targets"), torch.no_grad():
                # The pathwise objective samples new actions from the current
                # actor and differentiates this post-fit canonical-state critic.
                # Refreshed stored Q advantages remain diagnostics only.
                post_values, _, _, _, post_advantages, post_se, post_point, post_mean = (
                    value.clone() for value in rollout_statistics(b_obs, b_native, b_critic_obs)
                )
                b_advantages = post_advantages
                audit_batch.update({
                    "actor_advantages": b_advantages, "postfit_q_advantages": post_advantages,
                    "postfit_mc_baseline": post_values, "postfit_mc_baseline_se": post_se,
                    "postfit_point_q": post_point, "postfit_mean_action_q": post_mean,
                })
                if capture_prefit:
                    actor_q_snapshot = cpu_tree({
                        "critic": agent.critic.state_dict(), "fixed_encoder": agent.fixed_encoder.state_dict(),
                        "actor": agent.actor.state_dict(), "actor_encoder": agent.actor_encoder.state_dict(),
                        "global_step": global_step,
                        "target_version": trainer.target_version, "critic_updates": trainer.updates,
                        "coordinate_schema": "stored_policy__canonical_end_of_rollout_critic",
                    })
            with timer.span("update"):
                updates = 0
                actor_metrics.zero_()
                actor_grad_norms.zero_()
                if not actor_ready:
                    actor_metrics[0, 1] = (Beta(b_alpha, b_beta, validate_args=False).entropy()+agent.log_action_scale).sum(-1).mean()
                if actor_ready:
                    updates = actor_trainer.train_rollout(
                        b_obs, b_native, b_logprobs, b_advantages, shuffle_generator,
                        critic_observations=b_critic_obs, old_alpha=b_alpha, old_beta=b_beta,
                        encoder_version=trainer.target_version,
                    )
            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dimensions = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                final_logprob = (Beta(alpha, beta, validate_args=False).log_prob(b_native)-agent.log_action_scale).sum(-1)
                final_logratio = final_logprob-b_logprobs
                final_ratio = final_logratio.exp()
                final_policy_sampled_kl = ((final_ratio-1)-final_logratio).mean()
                final_ratio_outside = ((final_ratio-1).abs() > args.clip_coef).float().mean()
                post_kl = post_kl_dimensions.sum()
                post_max_dimension_kl = post_kl_dimensions.max()
                total_concentration = alpha+beta
                behavior_concentration = b_alpha+b_beta
                log_concentration_change = total_concentration.log()-behavior_concentration.log()
                action_mean = (alpha-beta)/total_concentration
                behavior_action_mean = (b_alpha-b_beta)/behavior_concentration
                physical_std = 2*(alpha*beta/(total_concentration.square()*(total_concentration+1))).sqrt()
                selection = b_obs[::max(1, args.batch_size//1024)]
                latent = agent.encoder.zs(selection)
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent-latent.mean(0)
                gram = centered.T@centered/max(1, latent.shape[0]-1)
                latent_rank = gram.trace().square()/gram.square().sum().clamp_min(1e-12)
                priorities = buffer.priority[:buffer.size]
                priority_ess = priorities.sum().square()/priorities.square().sum().clamp_min(1e-12)
                logged = gather_metrics({
                    **{f"critic/{name}": value for name, value in zip(trainer.metric_names, critic_metrics)},
                    "losses/policy_loss": actor_metrics[:max(1, updates), 0].mean(),
                    "losses/entropy": (Beta(alpha, beta, validate_args=False).entropy()+agent.log_action_scale).sum(-1).mean(),
                    "losses/pre_gradient_approx_kl": actor_metrics[:max(1, updates), 2].mean(),
                    "losses/final_policy_sampled_kl": final_policy_sampled_kl,
                    "policy/pre_gradient_old_action_ratio_outside_band_fraction": actor_metrics[:max(1, updates), 3].mean(),
                    "policy/final_old_action_ratio_outside_band_fraction": final_ratio_outside,
                    "losses/post_update_kl": post_kl,
                    "losses/post_update_max_dimension_kl": post_max_dimension_kl,
                    "policy/std_mean": physical_std.mean(), "policy/std_min": physical_std.min(),
                    "policy/concentration_mean": total_concentration.mean(),
                    "policy/log_concentration_change_mean": log_concentration_change.mean(),
                    "policy/log_concentration_change_rms": log_concentration_change.square().mean().sqrt(),
                    "policy/abs_action_mean": action_mean.abs().mean(),
                    "policy/action_mean_change_rms": (action_mean-behavior_action_mean).square().mean().sqrt(),
                    "policy/near_boundary_mean_fraction": (action_mean.abs() > .9).float().mean(),
                    "policy/near_boundary_feasible_fraction": (total_concentration > 20.).float().mean(),
                    "policy/head_weight_row_norm_mean": agent.actor.head.weight.norm(dim=-1).mean(),
                    "losses/explained_variance": explained_variance(b_gae_values, b_returns),
                    "gae/reward_clip_fraction": gae_clip_fraction,
                    "gae/reward_scale_mean": reward_scale_snapshot.mean(),
                    "gae/reward_scale_min": reward_scale_snapshot.min(),
                    "gae/reward_scale_max": reward_scale_snapshot.max(),
                    "grad/actor_preclip_norm": actor_grad_norms[:max(1, updates)].mean(),
                    "grad/actor_postclip_norm": actor_grad_norms[:max(1, updates)].clamp_max(args.max_grad_norm).mean(),
                    "sale/latent_variance": centered.square().mean(), "sale/latent_participation_rank": latent_rank,
                    "sale/fixed_encoder_lag": (latent-fixed_latent).square().mean(),
                    "sale/actor_encoder_lag": (fixed_latent-actor_latent).square().mean(),
                    "q/advantage_rms": b_q_advantages.square().mean().sqrt(),
                    "q/value_rms": b_point_q.square().mean().sqrt(),
                    "q/mc_baseline_se": b_mc_se.mean(), "q/point_minus_mean": (b_mean_q-b_values).mean(),
                    "q/advantage_label_mse": (b_q_advantages/b_gae_scales-b_gae).square().mean(),
                    "replay/priority_ess": priority_ess, "replay/priority_ess_fraction": priority_ess/buffer.size,
                    "targets/minimum": trainer.min_target, "targets/maximum": trainer.max_target,
                })
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("training/actor_updates", updates, global_step)
            writer.add_scalar("training/critic_sample_passes", args.critic_batch_size*args.critic_updates_per_rollout/args.batch_size, global_step)
            writer.add_scalar("training/critic_sampled_examples", trainer.sampled_examples, global_step)
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            writer.add_scalar("training/critic_graph_launches", trainer.last_graph_launches, global_step)
            writer.add_scalar("training/target_version", trainer.target_version, global_step)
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
                reason = "signal" if stopping["signal"] is not None else "periodic"
                save_checkpoint(run_dir, checkpoint_payload(agent, trainer, actor_optimizer, args, obs_norm,
                                rew_norm, global_step, iteration, audit_batch, prefit, shuffle_state, actor_q_snapshot, actor_trainer.controller_state_dict()), reason)
                last_saved_step = global_step
                while args.checkpoint_interval and next_checkpoint <= global_step:
                    next_checkpoint += args.checkpoint_interval
            if stopping["signal"] is not None:
                break

        if args.save_model and global_step != last_saved_step:
            reason = "signal" if stopping["signal"] is not None else "final"
            save_checkpoint(run_dir, checkpoint_payload(agent, trainer, actor_optimizer, args, obs_norm,
                            rew_norm, global_step, iteration, audit_batch, prefit, shuffle_state, actor_q_snapshot, actor_trainer.controller_state_dict()), reason)


if __name__ == "__main__":
    main()
