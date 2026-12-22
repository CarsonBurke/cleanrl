# sepclip_td0_fisher_v1 based on sepclip_base_v5.
#
# Key idea: replace SepClip's 10-epoch clipped-Adam actor update with ONE
# KL-bounded natural step per rollout (Q-SALE v19's trust-region machinery),
# driven by batch-normalized one-step TD advantages (GAE lambda = 0).
#   g = P d/dθ mean(Â log π(a|s)) at θ_old  (PPO surrogate gradient at ratio 1)
#   (P F P + λI) x = g by masked, CUDA-graph-captured CG, where F = mean_s Jᵀ I_Beta J
#   θ_new = normalize(θ_old + s x), s from sqrt(2·limit/xᵀFx), then exact joint
#   Beta KL(old‖new) backtrack / expand / bisect to the 0.03 boundary, accepted
#   only if the importance-sampled surrogate gain mean((ratio-1)Â) is >= 0.
# The actor's unit-L2 matrices live on a product of spheres; P projects onto
# its tangent space so the metric, the gradient and the quadratic model only see
# directions that survive renormalization (the normalize is the retraction).
# J and Jᵀ are hand-derived for the residual SiTU-GLU actor (no AD graph in
# the CG loop); tests/test_sepclip_td0_fisher_v1.py pins them against autograd.
# The critic keeps the base's captured Adam path on TD(0) returns, or on
# λ-returns with --critic-lambda. --delight-gate gates only the gradient's Beta
# location score by sigmoid(Â·surprisal/η) (delight v1 mean scope).
# Hypothesis: an exact-KL natural step equalizes per-direction step size across
# the policy's (α,β) geometry and removes clipping's bias, so the V(0) actor
# learns faster and more stably than clipped PPO on the same TD(0) critic.
# Keep get_policy_and_value, the host mirror and the sampler in sync.
import math
import os
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch import nn, optim
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
    device_minibatches,
    explained_variance,
    gather_metrics,
    get_gae_fn,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.rollout_update import RolloutUpdate
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler, sample_beta_actions
from cleanrl.shared.sepclip_host_v1 import ResidualHostMirror
from cleanrl.shared.splitk_linear import splitk_linear
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

SAMPLE_EPS = 1e-6
NORM_EPS = 1e-12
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

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 0.0024
    """the critic's Adam learning rate (the actor has no optimizer)"""
    num_envs: int = 16
    """the number of parallel game environments"""
    num_steps: int = 1024
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for the critic"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.0
    """the lambda for the general advantage estimation (0 = one-step TD, V(0))"""
    critic_lambda: float = 0.0
    """lambda of the critic's return targets; differs from gae_lambda only for the critic"""
    num_minibatches: int = 1
    """the number of critic mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the critic"""
    norm_adv: bool = True
    """Toggles advantages normalization for the actor gradient"""
    clip_coef: float = 0.2
    """the value clipping radius"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """critic clip norm and the actor's pre-CG gradient clip"""

    # Natural actor step (Q-SALE v19 trust controller).
    fisher_damping: float = 1e-3
    """Tikhonov damping added to the tangent-space Fisher"""
    cg_iterations: int = 80
    """masked CG iterations per rollout (fixed device work, no host syncs)"""
    cg_block: int = 10
    """CG iterations unrolled into one captured graph"""
    cg_tolerance: float = 1e-5
    """relative residual at which CG freezes its iterate"""
    kl_target: float = 0.03
    """joint Beta KL(old||new) budget, mean over rollout states"""
    kl_margin: float = 1e-6
    """numerical margin below the KL budget"""
    kl_backtracks: int = 12
    """maximum KL backtracks from the quadratic-model step"""
    kl_refinements: int = 8
    """bisection steps between the feasible and infeasible scales"""
    gain_trials: int = 4
    """halvings allowed for a negative surrogate gain"""
    delight_gate: bool = False
    """gate the gradient's Beta location score by sigmoid(Â·surprisal/η) (metric and KL ungated)"""
    delight_temperature: float = 1.0
    """η, in units of the normalized advantage"""
    surprisal_cap: float = 20.0
    """tail-probability floor exp(-cap)"""

    # Execution controls, independent of PPO's batch and optimizer settings.
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync for other continuous environments"""
    env_threads: int = 2
    """maximum physics threads per run"""
    compile: bool = True
    """compile deterministic policy statistics, critic loss, Fisher products and GAE"""
    compile_mode: str = "reduce-overhead"
    """PyTorch compilation mode for fixed-shape paths"""
    non_blocking_transfers: bool = False
    """opt into event-protected asynchronous pinned transfers"""
    staggered_starts: bool = True
    """stagger parallel environments; warmup counts toward total_timesteps"""
    splitk_chunks: int = 64
    """row blocks for split-K weight gradients (critic only; actor gradients are hand-derived)"""
    capture_update: bool = True
    """replay the whole critic optimizer step as one CUDA graph (requires --compile)"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def layer_init(layer, std=2**0.5, bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ResidualMLP(nn.Module):
    """Unit residual directions with variance-restored branches and readouts."""

    def __init__(self, observation_dim, output_dim, output_std, splitk_chunks=0):
        super().__init__()
        self.splitk_chunks = int(splitk_chunks)

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def _linear(self, x, layer):
        if self.splitk_chunks:
            return splitk_linear(x, layer.weight, layer.bias, self.splitk_chunks)
        return layer(x)

    def _stage(self, stage, x):
        branch = stage[0]
        return self._linear(situ_glu(self._linear(x, branch.gate), self._linear(x, branch.up)), branch.down)

    def forward(self, x):
        h = F.normalize(self._stage(self.first, x), p=2, dim=-1)
        branch = F.normalize(self._stage(self.second, 8.0 * h), p=2, dim=-1)
        return self.readout_gain * self._linear(8.0 * F.normalize(h + branch, p=2, dim=-1), self.head[0])


@torch.no_grad()
def normalize_trunk(trunk):
    """Match nGPT's matrix axes without changing Adam moments or biases."""
    for stage in (trunk.first, trunk.second):
        branch = stage[0]
        for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
            weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
    weight = trunk.head[0].weight
    weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))


class Agent(nn.Module):
    def __init__(self, envs, splitk_chunks=0):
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
        self.critic = ResidualMLP(observation_dim, 1, output_std=1.0, splitk_chunks=splitk_chunks)
        self.actor = ResidualMLP(
            observation_dim, 2 * self.action_dim, output_std=0.01, splitk_chunks=splitk_chunks
        )

    def normalize_matrices(self):
        normalize_trunk(self.actor)
        normalize_trunk(self.critic)

    def normalize_critic(self):
        normalize_trunk(self.critic)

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


def critic_loss(agent, observations, returns, old_values, args):
    """The base's clipped value loss, scaled by vf_coef exactly as in the joint PPO loss."""
    newvalue = agent.get_value(observations).view(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()
    return v_loss * args.vf_coef, v_loss.detach().view(1)


# ---------------------------------------------------------------------------
# Hand-derived actor geometry. Parameters are an explicit tuple; SPHERE_AXES
# gives the unit-norm axis normalize_trunk enforces (None = Euclidean).
# ---------------------------------------------------------------------------
SPHERE_AXES = (1, 1, 0, 1, 1, 0, 1, None, None)
CACHE_FIELDS = (
    "g1", "u1", "dg1", "du1", "s1", "n1", "h",
    "g2", "u2", "dg2", "du2", "s2", "n2", "r",
    "m", "nc", "pre", "slope",
)


def actor_parameters(actor):
    first, second = actor.first[0], actor.second[0]
    return (
        first.gate.weight, first.up.weight, first.down.weight,
        second.gate.weight, second.up.weight, second.down.weight,
        actor.head[0].weight, actor.head[0].bias, actor.readout_gain,
    )


def _glu_terms(gate, up):
    """SiTU-GLU factors and their derivatives: g(a)=4tanh(a/4)σ(a), u(b)=25tanh(b/25)."""
    tanh_gate, tanh_up = torch.tanh(gate * 0.25), torch.tanh(up * 0.04)
    sigmoid = torch.sigmoid(gate)
    g = 4.0 * tanh_gate * sigmoid
    return g, 25.0 * tanh_up, (1.0 - tanh_gate * tanh_gate) * sigmoid + g * (1.0 - sigmoid), 1.0 - tanh_up * tanh_up


def _sphere_tangent(unit, vector, norm):
    """Jacobian (= its transpose) of y -> y/|y| at unit = y/|y|, applied to vector."""
    return (vector - unit * (unit * vector).sum(-1, keepdim=True)) / norm


def actor_forward_cache(params, x):
    """ResidualMLP.forward on an explicit parameter tuple, keeping JVP/VJP factors."""
    w1g, w1u, w1d, w2g, w2u, w2d, wh, bh, gain = params
    g1, u1, dg1, du1 = _glu_terms(x @ w1g.T, x @ w1u.T)
    s1 = g1 * u1
    y1 = s1 @ w1d.T
    n1 = torch.linalg.vector_norm(y1, dim=-1, keepdim=True).clamp_min(NORM_EPS)
    h = y1 / n1
    z = 8.0 * h
    g2, u2, dg2, du2 = _glu_terms(z @ w2g.T, z @ w2u.T)
    s2 = g2 * u2
    y2 = s2 @ w2d.T
    n2 = torch.linalg.vector_norm(y2, dim=-1, keepdim=True).clamp_min(NORM_EPS)
    r = y2 / n2
    c = h + r
    nc = torch.linalg.vector_norm(c, dim=-1, keepdim=True).clamp_min(NORM_EPS)
    m = c / nc
    pre = (8.0 * m) @ wh.T + bh
    logits = gain * pre
    # torch's softplus is linear above its threshold of 20.
    slope = torch.where(logits > 20.0, torch.ones_like(logits), torch.sigmoid(logits))
    cache = dict(g1=g1, u1=u1, dg1=dg1, du1=du1, s1=s1, n1=n1, h=h,
                 g2=g2, u2=u2, dg2=dg2, du2=du2, s2=s2, n2=n2, r=r,
                 m=m, nc=nc, pre=pre, slope=slope)
    return logits, cache


def actor_logits(params, x):
    return actor_forward_cache(params, x)[0]


def actor_jvp(params, cache, x, tangent):
    """d(α,β) = J v for a parameter tangent tuple, at the cached point."""
    _, _, w1d, w2g, w2u, w2d, wh, _, gain = params
    t1g, t1u, t1d, t2g, t2u, t2d, th, tbh, tgain = tangent
    c = cache
    ds1 = c["dg1"] * c["u1"] * (x @ t1g.T) + c["g1"] * c["du1"] * (x @ t1u.T)
    dh = _sphere_tangent(c["h"], ds1 @ w1d.T + c["s1"] @ t1d.T, c["n1"])
    z, dz = 8.0 * c["h"], 8.0 * dh
    ds2 = (c["dg2"] * c["u2"] * (dz @ w2g.T + z @ t2g.T)
           + c["g2"] * c["du2"] * (dz @ w2u.T + z @ t2u.T))
    dr = _sphere_tangent(c["r"], ds2 @ w2d.T + c["s2"] @ t2d.T, c["n2"])
    dm = _sphere_tangent(c["m"], dh + dr, c["nc"])
    dpre = 8.0 * (dm @ wh.T + c["m"] @ th.T) + tbh
    return c["slope"] * (tgain * c["pre"] + gain * dpre)


def actor_vjp(params, cache, x, cotangent):
    """Jᵀ u for a cotangent on the concatenated (α,β) output, at the cached point."""
    _, _, w1d, w2g, w2u, w2d, wh, _, gain = params
    c = cache
    u_logits = c["slope"] * cotangent
    g_gain = (u_logits * c["pre"]).sum(0)
    u_pre = u_logits * gain
    g_bh = u_pre.sum(0)
    g_wh = 8.0 * (u_pre.T @ c["m"])
    u_c = _sphere_tangent(c["m"], 8.0 * (u_pre @ wh), c["nc"])
    u_y2 = _sphere_tangent(c["r"], u_c, c["n2"])
    g_w2d = u_y2.T @ c["s2"]
    u_s2 = u_y2 @ w2d
    u_a2, u_b2 = u_s2 * c["u2"] * c["dg2"], u_s2 * c["g2"] * c["du2"]
    z = 8.0 * c["h"]
    g_w2g, g_w2u = u_a2.T @ z, u_b2.T @ z
    u_h = u_c + 8.0 * (u_a2 @ w2g + u_b2 @ w2u)
    u_y1 = _sphere_tangent(c["h"], u_h, c["n1"])
    g_w1d = u_y1.T @ c["s1"]
    u_s1 = u_y1 @ w1d
    u_a1, u_b1 = u_s1 * c["u1"] * c["dg1"], u_s1 * c["g1"] * c["du1"]
    return (u_a1.T @ x, u_b1.T @ x, g_w1d, g_w2g, g_w2u, g_w2d, g_wh, g_bh, g_gain)


def tangent_project(params, parts):
    """Project each normalized matrix's rows/columns onto its sphere's tangent space."""
    out = []
    for weight, part, axis in zip(params, parts, SPHERE_AXES):
        if axis is not None:
            # Unit to working precision, so P is an exact orthogonal projector.
            weight = weight.to(part.dtype)
            weight = weight / torch.linalg.vector_norm(weight, dim=axis, keepdim=True)
            part = part - (part * weight).sum(axis, keepdim=True) * weight
        out.append(part)
    return out


def retract(params, direction, scale):
    """normalize(θ + s·x): the same unit-L2 constraint normalize_trunk applies after Adam."""
    out = []
    for weight, part, axis in zip(params, direction, SPHERE_AXES):
        moved = (weight.to(part.dtype) + scale * part).to(weight.dtype)
        if axis is not None:
            moved = moved / torch.linalg.vector_norm(moved, dim=axis, keepdim=True)
        out.append(moved)
    return tuple(out)


def beta_fisher_blocks(alpha, beta, rows):
    """Per-dimension analytic Beta Fisher in (α,β), FP64, pre-divided by the state count."""
    a, b = alpha.double(), beta.double()
    common = -torch.polygamma(1, a + b)
    return ((torch.polygamma(1, a) + common) / rows, (torch.polygamma(1, b) + common) / rows, common / rows)


def fisher_product(params, cache, x, aa, bb, cross, tangent):
    """J^T I_Beta J v, averaged over states (the 1/N lives in aa, bb, cross)."""
    d_alpha, d_beta = actor_jvp(params, cache, x, tangent).double().chunk(2, -1)
    cotangent = torch.cat((aa * d_alpha + cross * d_beta, cross * d_alpha + bb * d_beta), -1)
    return actor_vjp(params, cache, x, cotangent.to(x.dtype))


def exact_beta_kl(old_alpha, old_beta, alpha, beta):
    """FP64 joint-action KL(old||new), averaged over every supplied state (v19)."""
    a, b, x, y = (value.double() for value in (old_alpha, old_beta, alpha, beta))
    old_total, total = a + b, x + y
    value = (torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(total)
             - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(old_total)
             + (a - x) * (torch.digamma(a) - torch.digamma(old_total))
             + (b - y) * (torch.digamma(b) - torch.digamma(old_total)))
    # Tiny cancellation errors around zero must not create a negative budget.
    return value.clamp_min(0).mean(0).sum()


def beta_logprob(alpha, beta, native):
    """Native-space joint Beta log density (the physical-scale constant cancels in ratios)."""
    return ((alpha - 1.0) * torch.log(native) + (beta - 1.0) * torch.log1p(-native)
            - torch.lgamma(alpha) - torch.lgamma(beta) + torch.lgamma(alpha + beta)).sum(-1)


def beta_log_density(alpha, beta, x):
    """Per-dimension native Beta log density; differentiable in alpha and beta."""
    log_norm = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)
    return torch.xlogy(alpha - 1.0, x) + torch.xlogy(beta - 1.0, 1.0 - x) - log_norm


@torch.no_grad()
def beta_tail_surprisal(alpha, beta, native, cap):
    """-log P(l(A') >= l(a)), l = log pi(mode) - log pi(a), with l Gamma moment-matched.

    Calibrated: ~Exp(1) on-policy, invariant to action units and concentration.
    Copied from sepclip_td0_delight_v1 (delight_gate v5).
    """
    alpha, beta, native = alpha.double(), beta.double(), native.double()
    concentration = alpha + beta
    mode = torch.where(
        concentration > 2.0 + 1e-9,
        (alpha - 1.0) / (concentration - 2.0).clamp_min(1e-9),
        torch.full_like(alpha, 0.5),
    )
    mode_log_density = beta_log_density(alpha, beta, mode)
    relative = (mode_log_density - beta_log_density(alpha, beta, native)).sum(-1).clamp_min(0.0)
    entropy = Beta(alpha, beta, validate_args=False).entropy()
    mean = (entropy + mode_log_density).sum(-1).clamp_min(1e-9)
    shared = torch.polygamma(1, concentration)
    variance = (
        (alpha - 1.0).square() * (torch.polygamma(1, alpha) - shared)
        + (beta - 1.0).square() * (torch.polygamma(1, beta) - shared)
        - 2.0 * (alpha - 1.0) * (beta - 1.0) * shared
    ).sum(-1).clamp_min(1e-18)
    shape, scale = mean.square() / variance, variance / mean
    tail = torch.special.gammaincc(shape, relative / scale)
    return (-tail.clamp_min(float(np.exp(-cap))).log()).float()


def gated_beta_score(alpha, beta, native, gates):
    """(α,β) gradient of delight v1's mean-scope straight-through log-prob.

    With μ = α/κ, κ = α+β, the score splits exactly into a location path
    (κ frozen) and a concentration path (μ frozen); only the location path
    is gated. gates = 1 recovers the plain Beta score. FP64.
    """
    a, b, x = alpha.double(), beta.double(), native.double()
    total = a + b
    digamma_total = torch.digamma(total)
    score_a = torch.log(x) - torch.digamma(a) + digamma_total
    score_b = torch.log1p(-x) - torch.digamma(b) + digamma_total
    location = gates.double()[:, None] * (score_a - score_b) / total
    concentration = (a * score_a + b * score_b) / total
    return torch.cat((b * location + concentration, concentration - a * location), -1)


def flatten(parts):
    return torch.cat([part.reshape(-1) for part in parts])


class NaturalActorStep:
    """One damped tangent-space Fisher natural step per rollout, v19's trust controller.

    The Fisher basis is frozen at θ_old for the whole rollout. CG iterations are
    GPU-masked and captured in blocks; only the acceptance search syncs.
    """

    def __init__(self, agent, args, device):
        self.agent, self.args, self.device = agent, args, device
        self.parameters = actor_parameters(agent.actor)
        if sum(p.numel() for p in self.parameters) != sum(p.numel() for p in agent.actor.parameters()):
            raise ValueError("actor_parameters must enumerate every actor parameter")
        self.shapes = [p.shape for p in self.parameters]
        self.sizes = [p.numel() for p in self.parameters]
        size, rows = sum(self.sizes), args.batch_size
        dtype = self.parameters[0].dtype
        observation_dim = self.parameters[0].shape[1]
        action_dim = agent.action_dim
        self.base = tuple(p.detach().clone() for p in self.parameters)
        self.observations = torch.empty(rows, observation_dim, device=device, dtype=dtype)
        self.native = torch.empty(rows, action_dim, device=device, dtype=dtype)
        self.advantages = torch.empty(rows, device=device, dtype=dtype)
        self.old_alpha = torch.empty(rows, action_dim, device=device, dtype=dtype)
        self.old_beta, self.old_logprob = torch.empty_like(self.old_alpha), torch.empty_like(self.advantages)
        self.surprisal = torch.zeros_like(self.advantages)
        self.aa = torch.empty(rows, action_dim, device=device, dtype=torch.float64)
        self.bb, self.cross = torch.empty_like(self.aa), torch.empty_like(self.aa)
        self.cache = None
        f64 = dict(device=device, dtype=torch.float64)
        self.gradient = torch.zeros(size, **f64)
        self.cg_x, self.cg_residual, self.cg_direction = (torch.zeros(size, **f64) for _ in range(3))
        self.cg_squared, self.cg_initial_squared = torch.zeros((), **f64), torch.zeros((), **f64)
        self.cg_active = torch.zeros((), device=device, dtype=torch.bool)
        self.cg_failed = torch.zeros_like(self.cg_active)
        self.cg_count = torch.zeros((), device=device, dtype=torch.long)
        self.probe_vector, self.probe_result = torch.zeros(size, **f64), torch.zeros(size, **f64)
        self.scale = torch.zeros((), **f64)
        self.graphs = None
        maybe_compile = graph_compile if args.compile else (lambda fn: fn)
        self._prepare = maybe_compile(self._prepare_impl)
        self._product = maybe_compile(self._product_impl)
        self._evaluate_scale = maybe_compile(lambda scale: self._evaluate_impl(self.candidate(scale)))
        self._evaluate_params = maybe_compile(self._evaluate_impl)

    def split(self, vector):
        return [part.view(shape) for part, shape in zip(vector.split(self.sizes), self.shapes)]

    def candidate(self, scale):
        return retract(self.base, self.split(self.cg_x), scale)

    def _prepare_impl(self, params, observations, native, advantages, surprisal):
        """Cache the θ_old factors and the tangent-space surrogate gradient at ratio 1."""
        logits, cache = actor_forward_cache(params, observations)
        alpha, beta = (1.0 + F.softplus(logits)).chunk(2, -1)
        if self.args.norm_adv:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        if self.args.delight_gate:
            gates = torch.sigmoid(advantages * surprisal / self.args.delight_temperature)
        else:
            gates = torch.ones_like(advantages)
        weight = advantages.double()[:, None] / observations.shape[0]
        score = weight * gated_beta_score(alpha, beta, native, gates)
        parts = actor_vjp(params, cache, observations, score.to(observations.dtype))
        gradient = flatten(tangent_project(params, [p.double() for p in parts]))
        return (cache, alpha, beta, beta_logprob(alpha, beta, native), advantages,
                beta_fisher_blocks(alpha, beta, observations.shape[0]), gradient, gates)

    def _product_impl(self, vector):
        tangent = tangent_project(self.base, self.split(vector))
        tangent = [part.to(self.observations.dtype) for part in tangent]
        parts = fisher_product(self.base, self.cache, self.observations, self.aa, self.bb, self.cross, tangent)
        return flatten(tangent_project(self.base, [part.double() for part in parts]))

    def _evaluate_impl(self, params):
        """Exact KL, IS surrogate gain and PPO-style diagnostics of a candidate actor."""
        alpha, beta = (1.0 + F.softplus(actor_logits(params, self.observations))).chunk(2, -1)
        logratio = beta_logprob(alpha, beta, self.native) - self.old_logprob
        ratio = logratio.exp()
        advantages = self.advantages.double()
        entropy = (Beta(alpha, beta, validate_args=False).entropy() + self.agent.log_action_scale).sum(-1)
        return torch.stack((
            exact_beta_kl(self.old_alpha, self.old_beta, alpha, beta),
            ((ratio.double() - 1.0) * advantages).mean(),
            ((ratio - 1.0) - logratio).mean().double(),
            -(ratio.double() * advantages).mean(),
            entropy.mean().double(),
        ))

    def _cg_step(self):
        """v19's masked damped CG iteration; frozen once converged or curvature fails."""
        product = self._product(self.cg_direction) + self.args.fisher_damping * self.cg_direction
        curvature = self.cg_direction @ product
        valid = torch.isfinite(curvature) & (curvature > 0)
        running = self.cg_active & valid
        denominator = torch.where(running, curvature, torch.ones_like(curvature))
        step = torch.where(running, self.cg_squared / denominator, torch.zeros_like(curvature))
        self.cg_x.add_(torch.where(running, step * self.cg_direction, torch.zeros_like(self.cg_direction)))
        self.cg_residual.sub_(torch.where(running, step * product, torch.zeros_like(product)))
        next_squared = self.cg_residual @ self.cg_residual
        continuing = running & (next_squared > self.args.cg_tolerance**2 * self.cg_initial_squared)
        ratio = next_squared / self.cg_squared.clamp_min(1e-300)
        self.cg_direction.copy_(torch.where(continuing, self.cg_residual + ratio * self.cg_direction,
                                            torch.zeros_like(self.cg_direction)))
        self.cg_squared.copy_(next_squared)
        self.cg_failed.logical_or_(self.cg_active & ~valid)
        self.cg_count.add_(self.cg_active.long())
        self.cg_active.copy_(continuing)

    def _cg_block(self):
        for _ in range(self.args.cg_block):
            self._cg_step()

    def _probe_step(self):
        self.probe_result.copy_(self._product(self.probe_vector))

    def capture(self):
        self.graphs = capture_steps(
            [self._cg_block, self._cg_step, self._probe_step], optimizers=[],
            state_tensors=[self.cg_x, self.cg_residual, self.cg_direction, self.cg_squared,
                           self.cg_initial_squared, self.cg_active, self.cg_failed, self.cg_count,
                           self.probe_vector, self.probe_result],
        )

    @torch.no_grad()
    def load_rollout(self, observations, native, advantages):
        for saved, parameter in zip(self.base, self.parameters):
            saved.copy_(parameter)
        self.observations.copy_(observations)
        self.native.copy_(native)
        if self.args.delight_gate:
            # Behaviour-policy tail surprisal, eager (gammaincc), fixed for the rollout.
            alpha, beta = (1.0 + F.softplus(actor_logits(self.base, self.observations))).chunk(2, -1)
            self.surprisal.copy_(beta_tail_surprisal(alpha, beta, self.native, self.args.surprisal_cap))
        cache, alpha, beta, logprob, normalized, blocks, gradient, gates = self._prepare(
            self.base, self.observations, self.native, advantages, self.surprisal)
        self.gate_stats = torch.stack((gates.mean(), 2.0 * (gates - 0.5).abs().mean(), self.surprisal.mean()))
        if self.cache is None:
            self.cache = {name: torch.empty_like(cache[name]) for name in CACHE_FIELDS}
        for name in CACHE_FIELDS:
            self.cache[name].copy_(cache[name])
        for target, source in ((self.old_alpha, alpha), (self.old_beta, beta), (self.old_logprob, logprob),
                               (self.advantages, normalized), (self.aa, blocks[0]), (self.bb, blocks[1]),
                               (self.cross, blocks[2])):
            target.copy_(source)
        raw_norm = gradient.norm()
        self.gradient.copy_(gradient * (self.args.max_grad_norm / (raw_norm + 1e-6)).clamp(max=1))
        return raw_norm

    @torch.no_grad()
    def solve(self):
        """Approximate damped natural direction in cg_x, F·x in probe_result, true relative residual."""
        gradient = self.gradient
        self.cg_x.zero_()
        self.cg_residual.copy_(gradient)
        self.cg_direction.copy_(gradient)
        self.cg_initial_squared.copy_(gradient @ gradient)
        self.cg_squared.copy_(self.cg_initial_squared)
        self.cg_active.copy_(self.cg_initial_squared > 0)
        self.cg_failed.zero_()
        self.cg_count.zero_()
        # ROCm segfaults when many large graphs are queued without a host wait
        # (graph_step.ReplayWindow); two in flight keeps the GPU fed.
        window = ReplayWindow(depth=2)
        blocks, remainder = divmod(self.args.cg_iterations, self.args.cg_block)
        for graph in [self.graphs[0]] * blocks + [self.graphs[1]] * remainder:
            window.replay(graph)
        self.probe_vector.copy_(self.cg_x)
        window.replay(self.graphs[2])
        true_residual = gradient - (self.probe_result + self.args.fisher_damping * self.cg_x)
        return true_residual.norm() / gradient.norm().clamp_min(1e-300)

    def _measure(self, scale):
        self.scale.fill_(scale)
        kl, gain = self._evaluate_scale(self.scale)[:2].tolist()
        return kl, gain

    @torch.no_grad()
    def _install(self, scale):
        self.scale.fill_(scale)
        for parameter, value in zip(self.parameters, self.candidate(self.scale)):
            parameter.copy_(value)

    @torch.no_grad()
    def _restore(self):
        for parameter, saved in zip(self.parameters, self.base):
            parameter.copy_(saved)

    def train_rollout(self, observations, native, advantages):
        raw_norm = self.load_rollout(observations, native, advantages)
        if self.graphs is None:
            self.capture()
        residual = self.solve()
        with torch.no_grad():
            quadratic, linear, residual, raw_norm, cg_count, cg_failed, gate_mean, gate_use, surprisal = torch.cat((
                torch.stack((self.cg_x @ self.probe_result, self.gradient @ self.cg_x, residual, raw_norm,
                             self.cg_count.double(), self.cg_failed.double())),
                self.gate_stats.double())).tolist()
            limit = self.args.kl_target - self.args.kl_margin
            accepted, scale, backtracks, expansions, kl_checks = False, 0.0, 0, 0, 0
            if all(map(math.isfinite, (quadratic, linear))) and quadratic > 0 and linear > 0:
                proposed = math.sqrt(2 * limit / quadratic)
                feasible = upper = None
                for _ in range(self.args.kl_backtracks):
                    measured, _ = self._measure(proposed)
                    kl_checks += 1
                    if math.isfinite(measured) and measured <= limit:
                        feasible = proposed
                        break
                    upper, backtracks = proposed, backtracks + 1
                    proposed *= min(0.9, math.sqrt(limit / measured)) if math.isfinite(measured) and measured > 0 else 0.5
                if feasible is not None and upper is None:
                    for _ in range(4):
                        proposed = feasible * 2
                        measured, _ = self._measure(proposed)
                        kl_checks += 1
                        if not math.isfinite(measured) or measured > limit:
                            upper = proposed
                            break
                        feasible, expansions = proposed, expansions + 1
                if feasible is not None and upper is not None:
                    for _ in range(self.args.kl_refinements):
                        midpoint = (feasible + upper) / 2
                        measured, _ = self._measure(midpoint)
                        kl_checks += 1
                        if math.isfinite(measured) and measured <= limit:
                            feasible = midpoint
                        else:
                            upper = midpoint
                if feasible is not None:
                    scale = feasible
                    for _ in range(self.args.gain_trials):
                        measured, gain = self._measure(scale)
                        kl_checks += 1
                        if math.isfinite(measured) and measured <= limit and math.isfinite(gain) and gain >= 0:
                            # Guard the bits actually installed, as v19 does.
                            self._install(scale)
                            final_kl = self._evaluate_params(tuple(p.detach() for p in self.parameters))[0]
                            if math.isfinite(final := float(final_kl)) and final <= limit:
                                accepted = True
                                break
                            self._restore()
                        scale *= 0.5
            if not accepted:
                self._restore()
                scale = 0.0
            kl, gain, approx_kl, policy_loss, entropy = self._evaluate_params(
                tuple(p.detach() for p in self.parameters)).tolist()
        return {
            "fisher/kl": kl, "fisher/scale": scale, "fisher/backtracks": backtracks,
            "fisher/expansions": expansions, "fisher/kl_checks": kl_checks,
            "fisher/cg_iters": cg_count, "fisher/cg_failed": cg_failed, "fisher/cg_rel_residual": residual,
            "fisher/accepted": float(accepted), "fisher/surrogate_gain": gain,
            "fisher/quadratic": quadratic, "fisher/grad_dot_direction": linear,
            "grad/actor_raw_norm": raw_norm, "losses/policy_loss": policy_loss,
            "losses/approx_kl": approx_kl, "losses/entropy": entropy,
            **({"delight/gate_mean": gate_mean, "delight/utilization": gate_use,
                "delight/surprisal_mean": surprisal} if self.args.delight_gate else {}),
        }


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0:
        raise ValueError("num_minibatches cannot exceed batch_size")
    if args.delight_gate and not args.norm_adv:
        raise ValueError("the delight gate's temperature is in normalized-advantage units")
    if args.norm_adv and args.batch_size < 2:
        raise ValueError("advantage normalization requires at least two samples")
    if not args.cuda:
        raise ValueError("the shared PPO trainer requires CUDA")
    if args.splitk_chunks < 0:
        raise ValueError("splitk_chunks must be non-negative")
    if args.capture_update and not args.compile:
        raise ValueError("--capture-update requires --compile")
    if args.capture_update and args.batch_size % args.num_minibatches:
        raise ValueError("--capture-update requires num_minibatches to divide the batch size")
    if args.cg_iterations <= 0 or args.cg_block <= 0 or not 0 < args.kl_margin < args.kl_target:
        raise ValueError("invalid CG or KL trust-region settings")
    return args


def make_training_env(args, run_name):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(
        args.env_id,
        args.num_envs,
        backend=backend,
        num_threads=min(args.env_threads, args.num_envs),
        capture_video=args.capture_video,
        run_name=run_name,
    )


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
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

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n" + "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()),
        )
        writer.add_text(
            "policy", "Beta: alpha,beta=1+softplus(head); FP32; native-action storage; host actor mirror"
        )
        writer.add_text(
            "actor_update",
            "one tangent-space damped Beta-Fisher natural step per rollout; exact joint KL backtracking; "
            "IS surrogate-gain acceptance; TD(0) advantages",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args.splitk_chunks).to(device)
        normalize_matrices, normalize_critic = agent.normalize_matrices, agent.normalize_critic
        if args.compile:
            normalize_matrices, normalize_critic = (
                torch.compile(fn, fullgraph=True, options={"triton.cudagraphs": False})
                for fn in (normalize_matrices, normalize_critic)
            )
        normalize_matrices()
        critic_parameters = tuple(agent.critic.parameters())
        optimizer = optim.Adam(critic_parameters, lr=args.learning_rate, eps=1e-5, fused=True)
        actor_step = NaturalActorStep(agent, args, device)
        value_model = agent.get_value

        def rollout_statistics(observations):
            return agent.get_value(observations).flatten()

        def loss_model(**fields):
            return critic_loss(agent, args=args, **fields)

        captured = None
        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            # Batched final-observation counts vary; avoid fixed-shape graph recaptures.
            value_model = torch.compile(
                value_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
            )
            if not args.capture_update:
                loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        # No CUDA-graph trees anywhere when updates are manual graphs: a
        # captured update and a live graph-tree peer are a known illegal access.
        gae_fn = get_gae_fn(compiled=args.compile, mode="default" if args.capture_update else args.compile_mode)
        obs_shape = envs.single_observation_space.shape
        # The rollout never touches the GPU: act from an FP32 host mirror of the
        # actor, stage everything in pinned memory, upload once per rollout.
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)

        @torch.no_grad()
        def check_mirror(probe):
            alpha, beta, _ = agent.get_policy_and_value(torch.as_tensor(probe, device=device))
            host_params = F.softplus(torch.as_tensor(host_actor(probe), device=device)) + 1
            torch.testing.assert_close(host_params, torch.cat((alpha, beta), dim=1), rtol=2e-5, atol=2e-6)

        check_mirror(np.random.default_rng(args.seed).normal(size=(args.num_envs, *obs_shape)).astype(np.float32))
        rollout_step = make_rollout_step(envs)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "native_actions": (agent.action_dim,)},
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 1), device=device)
        grad_norms = torch.empty((max_updates, 1), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(observations)[1]

        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=rew_norm,
                act_fn=warmup_action,
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                lr = (1.0 - (iteration - 1.0) / args.num_iterations) * args.learning_rate
                if captured is not None:
                    captured.set_learning_rate(lr)
                else:
                    optimizer.param_groups[0]["lr"] = lr
            bootstraps.reset()
            host_actor.refresh()
            if iteration == 2:
                check_mirror(next_obs_np)
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = rollout_step(host_action)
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
                b_values = rollout_statistics(b_obs)
                values = b_values.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)
                tail_value = value_model(next_obs).flatten()
                truncation_values = bootstraps.resolve(value_model, device)
                advantages, returns = gae_fn(
                    batch.rewards,
                    values,
                    batch.terminations,
                    batch.truncations,
                    truncation_values,
                    tail_value,
                    args.gamma,
                    args.gae_lambda,
                )
                b_advantages = advantages.flatten().clone()
                if args.critic_lambda != args.gae_lambda:
                    # The actor keeps one-step TD; only the critic regresses on λ-returns.
                    _, returns = gae_fn(
                        batch.rewards,
                        values,
                        batch.terminations,
                        batch.truncations,
                        truncation_values,
                        tail_value,
                        args.gamma,
                        args.critic_lambda,
                    )
                b_returns = returns.flatten().clone()
            updates = 0
            with timer.span("update"):
                fields = {"observations": b_obs, "returns": b_returns, "old_values": b_values}
                if args.capture_update:
                    if captured is None:
                        captured = RolloutUpdate(
                            loss_model,
                            optimizer,
                            fields,
                            args.minibatch_size,
                            modules=(agent.critic,),
                            clip_groups=(critic_parameters,),
                            max_grad_norm=args.max_grad_norm,
                            post_step=normalize_critic,
                        )
                    else:
                        captured.stage(**fields)
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(
                        args.batch_size, args.minibatch_size, device, shuffle_generator
                    ):
                        if captured is not None:
                            metrics, norms = captured(indices)
                            update_metrics[updates].copy_(metrics)
                            grad_norms[updates].copy_(norms)
                            updates += 1
                            continue
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(**{key: value[indices] for key, value in fields.items()})
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(
                            critic_parameters, args.max_grad_norm, foreach=True
                        )
                        optimizer.step()
                        normalize_critic()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
            with timer.span("actor"):
                report = actor_step.train_rollout(b_obs, b_native, b_advantages)

            logged = gather_metrics(
                {
                    "losses/value_loss": update_metrics[updates - 1, 0],
                    "losses/explained_variance": explained_variance(b_values, b_returns),
                    "grad/critic_preclip_norm": grad_norms[:updates, 0].mean(),
                }
            )
            logged.update(report)
            if any(
                not np.isfinite(value) for name, value in logged.items() if name != "losses/explained_variance"
            ):
                raise FloatingPointError("nonfinite learner metrics")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/learning_rate", lr if args.anneal_lr else args.learning_rate, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
            writer.add_scalar(
                "charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step
            )
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(
                f"SPS: {int(global_step / (time.perf_counter() - start_time))} "
                f"kl={report['fisher/kl']:.4f} scale={report['fisher/scale']:.3g} "
                f"bt={report['fisher/backtracks']} cg={report['fisher/cg_iters']:.0f} "
                f"res={report['fisher/cg_rel_residual']:.2e} gain={report['fisher/surrogate_gain']:.4f}"
            )
            interval_start, interval_step = time.perf_counter(), global_step

        transfer.close()
        envs.close()
        if args.save_model:
            model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
            torch.save(
                {
                    "model": agent.state_dict(),
                    "obs_norm": {
                        key: torch.from_numpy(getattr(obs_norm, key)) for key in ("means", "variances", "counts")
                    },
                    "global_step": global_step,
                    "args": vars(args),
                },
                model_path,
            )
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
