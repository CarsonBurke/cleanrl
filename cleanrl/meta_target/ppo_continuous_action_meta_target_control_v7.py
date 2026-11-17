# Meta-target control v7: the population-shape fixed-rule control for meta_target_v13. Everything v13's students see
# is kept (K = 8 students x 8 envs x 256 steps, the same lifetime budgets, sampling and window-aligned resets, the same
# Gauss-Newton solve with the y-head regression rows and the 0.03 KL cap, the same critic and logging), but there is
# no teacher and no meta-gradient: the credit is control_v1's --rule-step kl rule, credit_id = c_k A_i broadcast over
# action dims (A = v13's per-student, per-batch standardized advantage), with c_k per student, 0.15 at every lifetime
# start, adapted x1.5 / /1.5 after each update toward a per-update KL(pi_old || pi_new) of 0.002. The prediction
# targets are yhat = 0, which is exactly v13's solve at yhat = 0 (prediction_dim 0 would drop the y rows and head
# from the Jacobian and so change the policy step). Question: are v13's gains the learned teacher's, or the student
# schedule's (8x more updates per env step than the 16 x 1024 controls)?
import os
import random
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
from torch.func import functional_call, grad_and_value, jvp, stack_module_state, vjp, vmap
from torch.utils._pytree import tree_flatten, tree_unflatten
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import TruncationBootstrapCache, explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))
AGE_BUCKETS = 4  # return logs bucketed by fraction of the lifetime budget


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """CUDA is required"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total env steps over all students, phase warmup included"""
    num_students: int = 8
    """K: students in the population"""
    num_envs: int = 8
    """parallel environments per student"""
    num_steps: int = 256
    """steps per environment per rollout"""
    gamma: float = 0.99
    """discount of the advantage and the reward normalizer"""
    gae_lambda: float = 0.95
    """lambda of the advantage the rule reads"""
    lifetime_updates: tuple[int, ...] = (3906, 1953, 977, 488)
    """lifetime budgets in student updates (8M/4M/2M/1M env steps at 8 x 256), sampled with p ~ 1 / budget and
    rounded up to the window; a single 0 means one lifetime = the run"""
    lifetime_window: int = 20
    """v13's meta window (meta_inner_steps): budgets are rounded up to it and resets happen on its boundaries"""

    # Actor: realizes the rule's credit (and yhat = 0) by one Gauss-Newton solve per rollout
    student_cg_iterations: int = 10
    """conjugate-gradient iterations of the student's Gauss-Newton solve"""
    student_damping: float = 0.0
    """Tikhonov damping of the solve, per sample"""
    student_max_kl: float = 0.03
    """per-update trust region: the solve's step is scaled so its predicted KL(pi_old || pi_new) is at most this"""
    prediction_dim: int = 8
    """m: dimension of the student's prediction head y(s), regressed toward yhat = 0 as in v13's solve"""
    prediction_weight: float = 1.0
    """weight w of the y residual rows"""
    max_grad_norm: float = 0.5
    """per-student global gradient-norm clip of each critic step"""

    # Critic: TD(lambda)
    critic_learning_rate: float = 0.0024
    """Adam learning rate of the critic, annealed over each student's lifetime"""
    critic_epochs: int = 10
    """full-batch critic steps per rollout"""
    value_clip: float = 0.2
    """value-clipping radius of the critic loss"""

    # Rule (fixed, no meta-learning)
    rule_step: Literal["fixed", "kl"] = "kl"
    """fixed: c_k stays at rule_coef; kl: c_k adapts x1.5 / /1.5 per update toward rule_target_kl"""
    rule_coef: float = 0.15
    """target per-dim log-ratio per unit of standardized advantage, at every lifetime start"""
    rule_target_kl: float = 0.002
    """kl: per-update KL(pi_old || pi_new) that each c_k adapts toward"""

    # Execution
    env_threads: int = 2
    """physics threads"""
    compile: bool = True
    """compile the rollout statistics, critic step and GAE; CUDA-graph the student step"""
    compile_mode: str = "reduce-overhead"
    """mode of the fixed-shape GAE scan"""
    staggered_starts: bool = True
    """stagger parallel environments; warmup counts toward total_timesteps"""

    batch_size: int = 0
    """computed in runtime: env steps per iteration over all students"""
    num_iterations: int = 0
    """computed in runtime"""


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def trunk_features(module, x):
    """The sepclip trunk: unit residual directions with variance-restored branches; returns 8 n(h + b)."""
    h = F.normalize(module.first(x), p=2, dim=-1)
    branch = F.normalize(module.second(8.0 * h), p=2, dim=-1)
    return 8.0 * F.normalize(h + branch, p=2, dim=-1)


class Student(nn.Module):
    """v13's student: the sepclip actor plus a prediction head y(s) on the same features."""

    def __init__(self, observation_dim, action_dim, prediction_dim):
        super().__init__()
        self.first = nn.Sequential(init_situglu_branch(SiTUGLUBranch(observation_dim, 64)))
        self.second = nn.Sequential(init_situglu_branch(SiTUGLUBranch(64, 64)))
        self.head = nn.Sequential(layer_init(nn.Linear(64, 2 * action_dim), std=0.01))
        self.readout_gain = nn.Parameter(torch.ones(2 * action_dim))
        self.prediction_dim = prediction_dim
        self.prediction = layer_init(nn.Linear(64, prediction_dim), std=0.01) if prediction_dim else None

    def forward(self, x):
        features = trunk_features(self, x)
        logits = self.readout_gain * self.head(features)
        if self.prediction is None:
            return logits, features.new_zeros(features.shape[:-1] + (0,))
        return logits, self.prediction(features)


class Critic(nn.Module):
    def __init__(self, observation_dim):
        super().__init__()
        self.first = nn.Sequential(init_situglu_branch(SiTUGLUBranch(observation_dim, 64)))
        self.second = nn.Sequential(init_situglu_branch(SiTUGLUBranch(64, 64)))
        self.head = nn.Sequential(layer_init(nn.Linear(64, 1), std=1.0))
        self.readout_gain = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return (self.readout_gain * self.head(trunk_features(self, x)))[..., 0]


# nGPT matrix axes of both trunks: unit gate/up rows, down columns and head rows (unbatched).
NORMALIZED_AXES = {"first.0.gate.weight": 1, "first.0.up.weight": 1, "first.0.down.weight": 0,
                   "second.0.gate.weight": 1, "second.0.up.weight": 1, "second.0.down.weight": 0,
                   "head.0.weight": 1}


def normalize_parameters(params, batched=False):
    """Functional nGPT renormalization; batched=True for stacked (K, ...) parameters."""
    offset = int(batched)
    return {name: value / torch.linalg.vector_norm(value, dim=NORMALIZED_AXES[name] + offset, keepdim=True)
            if name in NORMALIZED_AXES else value for name, value in params.items()}


@torch.no_grad()
def normalize_module(module):
    for name, parameter in module.named_parameters():
        if name in NORMALIZED_AXES:
            parameter.div_(torch.linalg.vector_norm(parameter, dim=NORMALIZED_AXES[name], keepdim=True))


class PopulationHostMirror:
    """FP32 host mirror of K students' policies over their (K * E) env rows, each student on its own E rows.

    Each student's three linear stages are fused native calls on its rows; the trunk's normalizations, gains and
    residual run once over all rows. The output is a permanent buffer, overwritten by the next call (copy before
    reuse). refresh() after every update."""

    def __init__(self, actors, num_envs):
        self.actors, self.E = actors, num_envs
        self.stages = [tuple(make_host_mirror(stage, num_envs) for stage in (actor.first, actor.second, actor.head))
                       for actor in actors]
        rows, width = len(actors) * num_envs, actors[0].head[0].in_features
        self.rows = [slice(k * num_envs, (k + 1) * num_envs) for k in range(len(actors))]
        self.hidden = np.empty((rows, width), dtype=np.float32)
        self.branch = np.empty_like(self.hidden)
        self.squared = np.empty_like(self.hidden)
        self.norm = np.empty((rows, 1), dtype=np.float32)
        self.output = np.empty((len(actors), num_envs, actors[0].readout_gain.numel()), dtype=np.float32)
        self.readout_gain = np.empty((len(actors), 1, self.output.shape[-1]), dtype=np.float32)
        self.refresh()

    def refresh(self):
        for stages in self.stages:
            for stage in stages:
                stage.refresh()
        gains = torch.stack([actor.readout_gain.detach() for actor in self.actors])
        np.copyto(self.readout_gain, gains.cpu().numpy()[:, None])

    def _normalize(self, values):
        np.multiply(values, values, out=self.squared)
        np.sum(self.squared, axis=1, keepdims=True, out=self.norm)
        np.sqrt(self.norm, out=self.norm)
        np.maximum(self.norm, np.float32(1e-12), out=self.norm)
        np.divide(values, self.norm, out=values)

    def _stage(self, index, source, target):
        for rows, stages in zip(self.rows, self.stages):
            target[rows] = stages[index](source[rows])

    def __call__(self, observations):
        """(K * E, obs) C-contiguous float32 -> (K * E, 2D) logits, student k on rows k E .. (k + 1) E."""
        self._stage(0, observations, self.hidden)
        self._normalize(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.branch)
        self._stage(1, self.branch, self.branch)  # each stage reads its rows before writing them back
        self._normalize(self.branch)
        np.add(self.hidden, self.branch, out=self.hidden)
        self._normalize(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.hidden)
        output = self.output.reshape(self.hidden.shape[0], -1)
        self._stage(2, self.hidden, output)
        np.multiply(self.output, self.readout_gain, out=self.output)
        return output


def beta_parameters(logits):
    """Policy logits u (..., 2D) -> (alpha, beta), each (..., D): alpha = 1 + softplus(u_alpha)."""
    return (F.softplus(logits) + 1.0).chunk(2, dim=-1)


def beta_log_prob(alpha, beta, native):
    """Elementwise log Beta(native; alpha, beta), written out so vmap / jvp see plain ops."""
    return ((alpha - 1.0) * torch.log(native) + (beta - 1.0) * torch.log1p(-native)
            - torch.lgamma(alpha) - torch.lgamma(beta) + torch.lgamma(alpha + beta))


def beta_entropy(alpha, beta):
    total = alpha + beta
    return (torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(total) - (alpha - 1.0) * torch.digamma(alpha)
            - (beta - 1.0) * torch.digamma(beta) + (total - 2.0) * torch.digamma(total))


def beta_kl(alpha_p, beta_p, alpha_q, beta_q):
    """Elementwise KL(Beta(alpha_p, beta_p) || Beta(alpha_q, beta_q))."""
    sum_p, sum_q = alpha_p + beta_p, alpha_q + beta_q
    return (torch.lgamma(alpha_q) + torch.lgamma(beta_q) - torch.lgamma(sum_q)
            - torch.lgamma(alpha_p) - torch.lgamma(beta_p) + torch.lgamma(sum_p)
            + (alpha_p - alpha_q) * torch.digamma(alpha_p) + (beta_p - beta_q) * torch.digamma(beta_p)
            + (sum_q - sum_p) * torch.digamma(sum_p))


def rule_credit(coef, advantages, mask, action_dim):
    """The fixed rule: credit_id = c_k A_i on every action dim, zero for masked students.
    coef (K,), advantages (T, K, E), mask (K,) -> (T, K, E, D)."""
    return (coef * mask)[None, :, None, None] * advantages[..., None].expand(-1, -1, -1, action_dim)


def adapt_coef(coef, kl, mask, target, rule_step="kl"):
    """control_v1's step control per student: c_k / 1.5 if KL_k > 1.5 target, c_k x 1.5 if KL_k < target / 1.5.
    Masked students took no step (KL 0), so their c_k is left unchanged."""
    if rule_step == "fixed":
        return coef
    adapted = torch.where(kl > 1.5 * target, coef / 1.5, torch.where(kl < target / 1.5, coef * 1.5, coef))
    return torch.where(mask > 0, adapted, coef)


def student_apply(template, params, obs):
    """One student's (logits, y) at params (an unbatched dict); vmap it over stacked students."""
    return functional_call(template, params, (obs,))


def residual_outputs(template, params, obs, native, prediction_scale):
    """The solve's regression outputs for one student: per-dim native log-likelihoods, then sqrt(w) y."""
    logits, y = student_apply(template, params, obs)
    alpha, beta = beta_parameters(logits)
    return torch.cat((beta_log_prob(alpha, beta, native), prediction_scale * y), -1)


def tangent_step(template, params, obs, native, credit, prediction_target, mask, iterations, damping,
                 prediction_scale, max_kl):
    """v13's batched Gauss-Newton step (before renormalization), without its meta-gradient plumbing.

    For each student, CGLS from delta = 0 on mean_i ||J_i delta - r_i||^2 + damping ||delta||^2, J the Jacobian of
    residual_outputs(normalize(params + delta)) at 0, r = [credit, sqrt(w) (yhat - y(params))], mask (K,) zeroing a
    student's residual. The whole step is scaled by min(1, sqrt(max_kl / kl_hat)), kl_hat = mean_i sum_d
    (J delta)_id^2 / 2 over the log-likelihood rows. Returns delta (a stacked dict) and per-student diagnostics."""
    names = list(params)
    shapes = [params[name].shape[1:] for name in names]
    sizes = [shape.numel() for shape in shapes]
    students = obs.shape[0]

    def single(base, vector, o, a):
        moved = normalize_parameters({name: base[name] + chunk.reshape(shape)
                                      for name, chunk, shape in zip(names, vector.split(sizes), shapes)})
        return residual_outputs(template, moved, o, a, prediction_scale)

    def outputs(vector):
        return vmap(single)(params, vector, obs, native)

    zero = obs.new_zeros(students, sum(sizes))
    current, pullback = vjp(outputs, zero)
    count = obs.shape[1]
    tiny = torch.finfo(obs.dtype).tiny  # 0 / tiny = 0: a zero residual is a zero step, not 0 / 0

    def adjoint(residual):  # J^T u / N per student
        return pullback(residual)[0] / count

    dims = credit.shape[-1]
    residual = mask[:, None, None] * torch.cat((credit, prediction_scale * prediction_target - current[..., dims:]), -1)
    delta = torch.zeros_like(zero)
    target = residual
    gradient = adjoint(residual)
    direction, gamma = gradient, gradient.square().sum(-1)
    initial = gamma
    for _ in range(iterations):
        image = jvp(outputs, (zero,), (direction,))[1]  # J p
        curvature = image.square().sum((1, 2)) / count + damping * direction.square().sum(-1)
        step = gamma / curvature.clamp_min(tiny)
        delta = delta + step[:, None] * direction
        residual = residual - step[:, None, None] * image
        gradient = adjoint(residual) - damping * delta
        new_gamma = gradient.square().sum(-1)
        direction = gradient + (new_gamma / gamma.clamp_min(tiny))[:, None] * direction
        gamma = new_gamma
    kl_hat = 0.5 * (target - residual)[..., :dims].square().sum(-1).mean(-1)  # (J delta) = r_0 - r
    binding = kl_hat > max_kl
    step_scale = torch.where(binding, (max_kl / torch.where(binding, kl_hat, max_kl)).sqrt(), 1.0)
    delta = step_scale[:, None] * delta
    delta = {name: chunk.reshape((students,) + shape)
             for name, chunk, shape in zip(names, delta.split(sizes, -1), shapes)}
    return delta, {"cg_residual": (gamma / initial.clamp_min(tiny)).sqrt(), "kl_hat": kl_hat,
                   "step_scale": step_scale}


def realize(template, params, obs, native, credit, prediction_target, mask, iterations, damping, prediction_scale,
            max_kl):
    """normalize(params + tangent_step(...)) for every student (masked students keep their params exactly)."""
    delta, solve_info = tangent_step(template, params, obs, native, credit, prediction_target, mask, iterations,
                                     damping, prediction_scale, max_kl)
    moved = normalize_parameters({name: value + delta[name] for name, value in params.items()}, batched=True)
    keep = mask > 0
    return {name: torch.where(keep.view((-1,) + (1,) * (value.dim() - 1)), moved[name], value)
            for name, value in params.items()}, solve_info


def split_envs(x, students, envs):
    """(T, K * E, ...) -> (T, K, E, ...) (a view)."""
    return x.view(x.shape[0], students, envs, *x.shape[2:])


def to_student(x):
    """(T, K, E, ...) -> (K, T * E, ...), always a copy (never aliases RolloutTransfer's reusable buffers)."""
    return x.transpose(0, 1).clone(memory_format=torch.contiguous_format).view(
        x.shape[1], x.shape[0] * x.shape[2], *x.shape[3:])


def to_time(x, steps, envs):
    """(K, T * E, ...) -> (T, K, E, ...) (a view)."""
    return x.view(x.shape[0], steps, envs, *x.shape[2:]).transpose(0, 1)


class Population:
    """The K students' stacked state (actor, critic, critic Adam, rule coefficient) and batched operations."""

    def __init__(self, args, observation_dim, action_dim, log_action_scale, device):
        self.args = args
        self.K, self.E, self.T = args.num_students, args.num_envs, args.num_steps
        self.observation_dim, self.action_dim, self.m = observation_dim, action_dim, args.prediction_dim
        self.device = device
        self.log_action_scale = log_action_scale
        self.prediction_scale = float(np.sqrt(args.prediction_weight))
        self.actor_template = self.fresh_actor()
        self.critic_template = self.fresh_critic()
        actors = [self.fresh_actor() for _ in range(self.K)]
        critics = [self.fresh_critic() for _ in range(self.K)]
        self.actor = {n: p.detach().clone() for n, p in stack_module_state(actors)[0].items()}
        self.critic = {n: p.detach().clone() for n, p in stack_module_state(critics)[0].items()}
        self.critic_m = {n: torch.zeros_like(p) for n, p in self.critic.items()}
        self.critic_v = {n: torch.zeros_like(p) for n, p in self.critic.items()}
        self.critic_steps = torch.zeros(self.K, device=device)
        self.coef = torch.full((self.K,), args.rule_coef, device=device)
        # Host mirrors read these per-student modules; their parameters are refreshed from the stacked state.
        self.host_modules = actors
        self.host = PopulationHostMirror(actors, self.E)
        self.statistics = self._statistics
        self.critic_epoch = self._critic_epoch
        if args.compile:
            self.statistics = graph_compile(self._statistics)
            self.critic_epoch = torch.compile(self._critic_epoch, fullgraph=True, dynamic=False,
                                              options={"triton.cudagraphs": False})

    def fresh_actor(self):
        actor = Student(self.observation_dim, self.action_dim, self.m).to(self.device)
        normalize_module(actor)
        return actor

    def fresh_critic(self):
        critic = Critic(self.observation_dim).to(self.device)
        normalize_module(critic)
        return critic

    # -- batched forwards
    def policy(self, actor_params, obs):
        template = self.actor_template
        return vmap(lambda p, o: student_apply(template, p, o))(actor_params, obs)

    def values(self, critic_params, obs):
        template = self.critic_template
        return vmap(lambda p, o: functional_call(template, p, (o,)))(critic_params, obs)

    def _statistics(self, actor_params, critic_params, obs):
        logits, _ = self.policy(actor_params, obs)
        return logits, self.values(critic_params, obs)

    def _critic_epoch(self, params, exp_avg, exp_avg_sq, steps, lr, mask, obs, returns, old_values):
        """One full-batch clipped-value step per student: per-student clip and Adam (bias correction from each
        student's own step count), masked students untouched."""
        clip, template = self.args.value_clip, self.critic_template

        def loss_fn(p, o, ret, old):
            values = functional_call(template, p, (o,))
            clipped = old + (values - old).clamp(-clip, clip)
            return 0.25 * torch.maximum((values - ret).square(), (clipped - ret).square()).mean()

        grads, losses = vmap(grad_and_value(loss_fn))(params, obs, returns, old_values)
        norm = torch.stack([g.square().flatten(1).sum(1) for g in grads.values()]).sum(0).sqrt()
        coef = (self.args.max_grad_norm / (norm + 1e-6)).clamp(max=1.0)
        steps = steps + mask
        beta1, beta2, eps = 0.9, 0.999, 1e-5
        correction1 = 1.0 - beta1 ** steps.clamp_min(1.0)
        correction2 = 1.0 - beta2 ** steps.clamp_min(1.0)
        new_params, new_m, new_v = {}, {}, {}
        for name, value in params.items():
            shape = (-1,) + (1,) * (value.dim() - 1)
            g = grads[name] * coef.view(shape)
            gate = mask.view(shape)
            new_m[name] = exp_avg[name] + gate * (1.0 - beta1) * (g - exp_avg[name])
            new_v[name] = exp_avg_sq[name] + gate * (1.0 - beta2) * (g.square() - exp_avg_sq[name])
            update = (new_m[name] / correction1.view(shape)) / ((new_v[name] / correction2.view(shape)).sqrt() + eps)
            new_params[name] = value - gate * lr.view(shape) * update
        new_params = normalize_parameters(new_params, batched=True)
        keep = mask > 0  # masked students untouched, renormalization included
        new_params = {name: torch.where(keep.view((-1,) + (1,) * (value.dim() - 1)), value, params[name])
                      for name, value in new_params.items()}
        return new_params, new_m, new_v, steps, losses

    # -- state management
    @torch.no_grad()
    def refresh_hosts(self):
        for k, module in enumerate(self.host_modules):
            for name, parameter in module.named_parameters():
                parameter.copy_(self.actor[name][k])
        self.host.refresh()

    @torch.no_grad()
    def reset(self, students):
        """Re-initialize the selected students' actor, critic, critic optimizer and rule coefficient; every other
        student's state is left bit-identical."""
        index = host_to_device(np.asarray(list(students), dtype=np.int64), self.device)
        selected = torch.zeros(self.K, dtype=torch.bool, device=self.device)
        selected[index] = True

        def replace(stacked, fresh=None):
            return {name: value.index_copy(0, index, fresh[name] if fresh is not None
                                           else value.new_zeros((len(index),) + value.shape[1:]))
                    for name, value in stacked.items()}

        actors = stack_module_state([self.fresh_actor() for _ in students])[0]
        critics = stack_module_state([self.fresh_critic() for _ in students])[0]
        self.actor = replace(self.actor, {n: p.detach() for n, p in actors.items()})
        self.critic = replace(self.critic, {n: p.detach() for n, p in critics.items()})
        self.critic_m = replace(self.critic_m)
        self.critic_v = replace(self.critic_v)
        self.critic_steps = torch.where(selected, 0.0, self.critic_steps)
        self.coef = torch.where(selected, self.args.rule_coef, self.coef)


@torch.no_grad()
def inner_step(population, actor_params, coef, batch, mask):
    """One student update for all K students: the rule's credit c_k A, yhat = 0, one solve. Returns (new params,
    credit (T, K, E, D), solve diagnostics)."""
    args = population.args
    credit = rule_credit(coef, batch["advantages"], mask, population.action_dim)
    prediction_target = batch["obs"].new_zeros(population.K, batch["obs"].shape[1], population.m)
    new_params, solve_info = realize(population.actor_template, actor_params, batch["obs"], batch["native"],
                                     to_student(credit), prediction_target, mask, args.student_cg_iterations,
                                     args.student_damping, population.prediction_scale, args.student_max_kl)
    return new_params, credit, solve_info


class CapturedCall:
    """fn captured once as a CUDA graph on static copies of its (pytree) tensor arguments.

    Calls copy the arguments into the static inputs and replay; outputs are the graph's static buffers, overwritten
    by the next call (consume or clone them first). Shapes, dtypes and the pytree structure are fixed at capture."""

    def __init__(self, fn, *example, warmup=3):
        flat, self.spec = tree_flatten(example)
        self.static = [x.detach().clone() for x in flat]
        self.fn = fn
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                fn(*tree_unflatten(self.static, self.spec))
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.outputs = fn(*tree_unflatten(self.static, self.spec))

    def __call__(self, *args):
        flat, spec = tree_flatten(args)
        if spec != self.spec:
            raise ValueError("CapturedCall arguments changed structure since capture")
        torch._foreach_copy_(self.static, [x.detach() for x in flat])
        self.graph.replay()
        return self.outputs


class Lifetimes:
    """v13's host-side lifetime schedule, in iterations (one student update each).

    A reset sets age to -2 (the expired student's stale rollout, then one warmup rollout, both masked), so every
    lifetime's first real update has age 0. Budgets are drawn with p ~ 1 / budget and rounded up to the window; a
    reset lifetime spans budget - 2 updates so its expiry lands on a window boundary. The first lifetime is truncated
    at a stratified-random fraction of its budget, so the population starts desynchronized with truthful ages."""

    def __init__(self, args, num_iterations, rng):
        self.K, self.window = args.num_students, args.lifetime_window
        self.rng = rng
        self.run_length = list(args.lifetime_updates) == [0]
        self.choices = np.asarray(args.lifetime_updates, dtype=np.int64)
        self.num_iterations = num_iterations
        self.span = np.zeros(self.K, dtype=np.int64)
        self.expire = np.zeros(self.K, dtype=np.int64)
        self.age = np.zeros(self.K, dtype=np.int64)
        self.lifetimes = np.zeros(self.K, dtype=np.int64)
        never = np.iinfo(np.int64).max
        fractions = (np.arange(self.K) + rng.random(self.K)) / self.K
        for k in range(self.K):
            self.span[k] = self.sample()
            self.expire[k] = never if self.run_length else self.round(fractions[k] * self.span[k])

    def round(self, updates):
        return int(max(1, np.ceil(updates / self.window)) * self.window)

    def sample(self):
        if self.run_length:
            return self.num_iterations
        p = 1.0 / self.choices
        return self.round(self.rng.choice(self.choices, p=p / p.sum()))

    def expiring(self):
        return [k for k in range(self.K) if self.age[k] >= self.expire[k]]

    def reset(self, k):
        self.span[k] = self.sample() - 2  # >= 1: validate_args requires rounded budgets >= 3
        self.expire[k] = self.span[k]
        self.age[k] = -2
        self.lifetimes[k] += 1

    def mask(self):
        return (self.age >= 0).astype(np.float32)

    def progress(self):
        return (np.maximum(self.age, 0) / self.span).astype(np.float32)

    def advance(self):
        self.age += 1


def host_to_device(array, device):
    """Host array -> new device tensor without a host sync (queued copy from pinned memory)."""
    return torch.from_numpy(array).pin_memory().to(device, non_blocking=True)


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.student_cg_iterations, args.critic_epochs, args.num_students,
           args.lifetime_window) <= 0:
        raise ValueError("environment, rollout, student, window, iteration and epoch counts must be positive")
    if args.student_damping < 0 or args.prediction_dim < 0 or args.prediction_weight < 0:
        raise ValueError("student_damping, prediction_dim and prediction_weight must be nonnegative")
    if not args.student_max_kl > 0 or not args.rule_coef > 0 or not args.rule_target_kl > 0:
        raise ValueError("student_max_kl, rule_coef and rule_target_kl must be positive")
    if not args.lifetime_updates or any(b < 0 for b in args.lifetime_updates) or (
            0 in args.lifetime_updates and len(args.lifetime_updates) > 1):
        raise ValueError("lifetime_updates: positive budgets, or a single 0 for one lifetime per run")
    window = args.lifetime_window
    if 0 not in args.lifetime_updates and min(-(-b // window) * window for b in args.lifetime_updates) < 3:
        raise ValueError("lifetime_updates: every budget, rounded up to the window, must be >= 3 (a reset student "
                         "spends two masked iterations before its first update)")
    if not args.cuda:
        raise ValueError("CUDA is required")
    args.batch_size = args.num_students * args.num_envs * args.num_steps
    return args


def main(argv=None):
    """Train; returns the population for tests."""
    args = validate_args(tyro.cli(Args, args=argv))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    K, E, T = args.num_students, args.num_envs, args.num_steps
    KE = K * E
    horizon = episode_horizon(args.env_id) if args.staggered_starts and KE > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * KE) // args.batch_size
    if args.num_iterations <= 1:
        raise ValueError("total_timesteps must cover phase warmup and two rollouts")
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
        envs = make_mujoco_vector_env(args.env_id, KE, backend=backend, num_threads=min(args.env_threads, KE),
                                      capture_video=args.capture_video, run_name=run_name)
        resources.callback(envs.close)
        space = envs.single_action_space
        low, high = np.asarray(space.low, dtype=np.float32), np.asarray(space.high, dtype=np.float32)
        action_dim = int(np.prod(space.shape))
        obs_shape = envs.single_observation_space.shape
        observation_dim = int(np.prod(obs_shape))
        log_action_scale = torch.as_tensor(np.log(high - low), device=device)

        population = Population(args, observation_dim, action_dim, log_action_scale, device)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        lifetimes = Lifetimes(args, args.num_iterations, np.random.default_rng(args.seed + 1))

        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(KE, action_dim, low, high)

        def act(observations):
            native, action = sample_actions(population.host(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((KE,) + space.shape)

        transfer = RolloutTransfer(T, KE, obs_shape, device,
                                   fields={"observations": obs_shape, "native_actions": (action_dim,)})
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(T, KE, obs_shape)
        obs_norm = VectorObsNorm(KE, obs_shape)
        rew_norm = VectorRewardNorm(KE, args.gamma)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(KE, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(KE, horizon, args.seed)
            warm = run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda o: act(o)[1],
                                    horizon=horizon, phase_offsets=phases, seed=args.seed)
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0
        # The student step is launch-bound: replay it as a CUDA graph.
        step_graph = None

        for iteration in range(args.num_iterations):
            bootstraps.reset()
            mask_np, progress_np = lifetimes.mask(), lifetimes.progress()
            for step in range(T):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native_np, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    transfer.push(step, reward, terms, truncs, observations=obs_step, native_actions=native_np)
                global_step += KE
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        episodic_return, k = float(info["episode"]["r"]), index // E
                        if K == 1:
                            print(f"global_step={global_step}, episodic_return={episodic_return}")
                            writer.add_scalar("charts/episodic_return", episodic_return, global_step)
                            writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        else:
                            writer.add_scalar(f"charts/student{k}_return", episodic_return, global_step)
                            bucket = min(int(AGE_BUCKETS * progress_np[k]), AGE_BUCKETS - 1)
                            low_pct, high_pct = 100 * bucket // AGE_BUCKETS, 100 * (bucket + 1) // AGE_BUCKETS
                            writer.add_scalar(f"charts/return_age_{low_pct}-{high_pct}pct", episodic_return,
                                              global_step)

            with timer.span("statistics"), torch.no_grad():
                upload = transfer.upload()
                obs = to_student(split_envs(upload.fields["observations"], K, E))
                native = to_student(split_envs(upload.fields["native_actions"], K, E))
                logits, values = population.statistics(population.actor, population.critic, obs)
                tail_obs = transfer.observation(next_obs_np).view(K, E, -1).clone()
                tail_value = population.values(population.critic, tail_obs).reshape(KE)
                truncation_values = torch.zeros(T * KE, device=device)
                final_obs, slots = bootstraps.entries(device)
                if slots.numel():
                    owner = (slots % KE) // E
                    every = population.values(population.critic, final_obs.expand(K, -1, -1))
                    truncation_values.index_copy_(0, slots, every[owner, torch.arange(slots.numel(), device=device)])
                truncation_values = truncation_values.view(T, KE)
                values_time = to_time(values, T, E).reshape(T, KE)
                raw_adv, returns = gae_fn(upload.rewards, values_time, upload.terminations, upload.truncations,
                                          truncation_values, tail_value, args.gamma, args.gae_lambda)
                raw_adv_t = split_envs(raw_adv, K, E).clone()
                mean, std = raw_adv_t.mean((0, 2), keepdim=True), raw_adv_t.std((0, 2), keepdim=True)
                adv_t = (raw_adv_t - mean) / (std + 1e-8)
                alpha_old, beta_old = beta_parameters(logits)
                old_native = beta_log_prob(alpha_old, beta_old, native)
                batch = {"obs": obs, "native": native, "advantages": adv_t}

            named = {"policy/concentration": (alpha_old + beta_old).mean(),
                     "policy/entropy": (beta_entropy(alpha_old, beta_old) + log_action_scale).sum(-1).mean(),
                     "critic/explained_variance": explained_variance(values.flatten(), to_student(
                         split_envs(returns, K, E)).flatten())}

            if iteration % lifetimes.window == 0:
                expired = lifetimes.expiring()
                if expired:
                    with timer.span("reset"):
                        population.reset(expired)
                        for k in expired:
                            lifetimes.reset(k)
                            rows = slice(k * E, (k + 1) * E)
                            obs_norm.reset(rows)
                            rew_norm.reset(rows)
                            suppress[rows] = True
                        mask_np, progress_np = lifetimes.mask(), lifetimes.progress()

            mask, progress = host_to_device(mask_np, device), host_to_device(progress_np, device)
            with timer.span("critic"):
                lr = args.critic_learning_rate * (1.0 - progress).clamp_min(0.0)
                critic_obs, critic_returns = obs, to_student(split_envs(returns, K, E))
                state = (population.critic, population.critic_m, population.critic_v, population.critic_steps)
                for _ in range(args.critic_epochs):
                    *state, value_losses = population.critic_epoch(*state, lr, mask, critic_obs, critic_returns,
                                                                   values)
                (population.critic, population.critic_m, population.critic_v, population.critic_steps) = state
                named["critic/value_loss"] = (mask * value_losses).sum() / mask.sum().clamp_min(1.0)

            with timer.span("update"):
                params_in = population.actor
                step_args = (params_in, population.coef, batch, mask)
                if args.compile:
                    if step_graph is None:
                        step_graph = CapturedCall(lambda *a: inner_step(population, *a), *step_args)
                    new_params, credit, info = step_graph(*step_args)  # static until next replay
                    new_params = {n: p.clone() for n, p in new_params.items()}
                else:
                    new_params, credit, info = inner_step(population, *step_args)
                population.actor = new_params
                with torch.no_grad():  # diagnostics: per-student statistics averaged over the unmasked students
                    weight = mask / mask.sum().clamp_min(1.0)

                    def average(per_student):
                        return (weight * per_student).sum()

                    logits_new, y_new = population.policy(new_params, obs)
                    alpha_new, beta_new = beta_parameters(logits_new)
                    kl = beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1).mean(-1)  # (K,)
                    credit_s = to_student(credit)
                    realized = beta_log_prob(alpha_new, beta_new, native) - old_native
                    credit_energy = credit_s.square().sum((1, 2)).clamp_min(1e-30)
                    step_credit = credit.sum(-1)  # (T, K, E)
                    centered_c = step_credit - step_credit.mean((0, 2), keepdim=True)
                    centered_a = adv_t - adv_t.mean((0, 2), keepdim=True)
                    corr = (centered_c * centered_a).mean((0, 2)) / (
                        centered_c.square().mean((0, 2)).sqrt() * centered_a.square().mean((0, 2)).sqrt() + 1e-12)
                    named.update({
                        "update/kl_old_new": average(kl),
                        "update/realized_fraction": average((realized * credit_s).sum((1, 2)) / credit_energy),
                        "update/residual_ratio": average((realized - credit_s).square().sum((1, 2)) / credit_energy),
                        "update/cg_residual": average(info["cg_residual"]),
                        "update/kl_predicted": average(info["kl_hat"] * info["step_scale"].square()),
                        "update/kl_requested": average(info["kl_hat"]),
                        "update/kl_cap_fraction": average((info["step_scale"] < 1.0).float()),
                        "rule/coef": average(population.coef),
                        "rule/credit_rms": average(credit.square().mean((0, 2, 3))).sqrt(),
                        "rule/credit_mean": average(credit.mean((0, 2, 3))),
                        "rule/credit_advantage_corr": average(corr),
                    })
                    if args.prediction_dim:
                        y_before = population.policy(params_in, obs)[1]
                        named.update({
                            "prediction/y_rms": average(y_before.square().mean((1, 2))).sqrt(),
                            "prediction/fit_ratio": average(y_new.square().sum((1, 2))
                                                            / y_before.square().sum((1, 2)).clamp_min(1e-30)),
                        })
                    population.coef = adapt_coef(population.coef, kl, mask, args.rule_target_kl, args.rule_step)
            lifetimes.advance()

            with timer.span("refresh"):
                population.refresh_hosts()
            logged = gather_metrics(named)
            if any(not np.isfinite(value) for name, value in logged.items()
                   if name != "critic/explained_variance"):
                raise FloatingPointError(f"nonfinite metrics: {logged}")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            for k in range(K):
                writer.add_scalar(f"lifetime/student{k}_age", int(lifetimes.age[k]), global_step)
                writer.add_scalar(f"lifetime/student{k}_budget", int(lifetimes.span[k]), global_step)
            writer.add_scalar("lifetime/resets", int(lifetimes.lifetimes.sum()), global_step)
            sps = int(global_step / (time.perf_counter() - start_time))
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("perf/cuda_max_reserved_gib", torch.cuda.max_memory_reserved() / 2**30, global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {sps}")
    finally:
        resources.close()
    return population


if __name__ == "__main__":
    main()
