# Meta-target control v6: control v5's critic made V-MPO-like. V-MPO uses each sample once, takes one gradient step
# per batch with the targets bootstrapped from the current value network, and has no value clip. v6 splits the
# rollout into --critic-minibatches shuffled minibatches for --critic-epochs passes (default 16 x 1: every sample is
# used once, 16 steps against v1's 10 full-batch steps), recomputes the returns from the current critic before every
# step, and drops the clip around V_old. lambda 0.95 stays: its ~20-step horizon is close to V-MPO's n-step returns
# over short unrolls. The actor is control v1's.
#
# control v5 header follows.
# Meta-target control v5: control v1 with V-MPO-style online value targets. PPO (and v1) computes the critic's
# GAE returns once per rollout from V_old and fits those fixed targets for every critic epoch, so late epochs fit
# bootstraps from a network several steps stale. V-MPO bootstraps each step's target from the current value network
# (stop-gradient). v5 recomputes the returns from the current critic before every critic epoch; lambda, the value
# clip around V_old and the actor's advantages (from V_old, as in v1) are unchanged, so only target staleness moves.
#
# control v1 header follows.
# Meta-target control v1: v9 without meta-learning. Same student (one Gauss-Newton step realizing per-action, per-dim
# target log-ratios by CG), same critic, same target form as v9's odd teacher, but the target is a fixed rule:
# y_id = c * A_i, A the batch-standardized GAE advantage, broadcast over action dims (odd in the evidence, no common
# mode). --rule-step fixed keeps c = --rule-coef (0.15 matches the advantage-aligned slope v9 odd's teacher learned:
# credit rms ~0.18 x credit-advantage corr ~0.7); --rule-step kl adapts c x1.5 / /1.5 toward a per-update KL target,
# the V-MPO-style step control with nothing learned. Question: how much of v9 odd's 4998 (8M) is the teacher, and how
# much is the realization of an advantage-proportional log-ratio target?
#
# v9 header follows.
# Meta-target v9: v7 with the student's regression solved by Gauss-Newton instead of 10 Adam steps. Measured
# (benchmarks/meta_target_v9/calibrate.py): v7's probe preconditioner is ~sqrt(N) too large, the regression loss rose
# 14x over the 10 steps, and even a correctly calibrated diagonal Adam either realized 28% of an achievable target or
# overshot it, depending on lr. The step the held-out objective graded was the optimizer's, not the credit's. v9
# linearizes log pi_d(a_i | normalize(params + delta)) at delta = 0 and solves the same regression
# mean_i sum_d (J delta - r)^2 by --student-cg-iterations of conjugate gradient (CGLS) from delta = 0, a minimum-norm
# step in the normalized manifold's tangent space; it is exactly homogeneous in the credit. Hypothesis: with the
# step realized faithfully, the held-out objective's preference over step size reflects the credit, not optimizer
# overshoot. Logged: update/realized_fraction, update/residual_ratio, update/cg_residual.
#
# v7 header follows.
# Meta-target v7: v6 with a student preconditioner that never depends on the teacher's output. v6 seeded and refreshed
# Adam's second moment from the distillation gradients, i.e. from the teacher's own credit. Initial credits were at
# noise level, so the step's sensitivity to the credit, lr / sqrt(v), was enormous: first-update KL 0.56 (odd arm:
# 1.9), a first meta-gradient of 2e3 (odd: 1e7) against ~0.1 after, and meta-Adam's second moment for the
# teacher saturated for the lifetime (b2 = 0.999). Both teachers froze after one meta-step (v3's failure again),
# the odd arm with credit rms 0.004 and per-update KL 1e-5. v7 refreshes v each rollout from a probe: the
# likelihood-regression gradient of a random +-1 credit. The student's step is then linear in the credit at a fixed
# scale (a unit credit moves it about lr per step), and the teacher sets the step size through its credit
# magnitude. The trust region defaults to clip-higher: v6's adaptive KL coefficient halved every rollout while the
# teacher was small and reached 1e-35, so it could never bind later.
#
# v6 header follows.
# Meta-target v6: pure meta-learning with per-action credit. The teacher reads the rollout and emits, for every taken
# action and action dim, a credit y: the log-likelihood change it wants for that action. The student regresses
# log pi(a_i) - log pi_old(a_i) onto y (10 full-batch steps); no PPO surrogate, no built-in rule.
# Why (FAMILY.md, v3-v5): with per-state targets in (alpha, beta), the meta-gradient on state i's target is
# F_i J_i P g', the next policy gradient's effect at state i. It depends on the state alone, never on (a_i, A_i).
# The task information sits in the product A_i x (direction of a_i), which a free teacher must discover; it
# learned only self-transforms (sharpening, which pays as control cost). DiscoRL avoids this: its targets are
# per-action logits fed per-action advantages. Here the direction comes from the loss, d(log pi(a_i))/d theta, and
# the meta-gradient on y_i is the next policy gradient's change of log pi(a_i | s_i): action-specific, so
# "follow the evidence" is a first-order map from the teacher's inputs.
# The student's optimizer is Adam with fresh momentum each rollout and a preconditioner refreshed between rollouts.
# Inside an unroll it is constant, so the meta-gradient is exact: v4/v5's per-step detached second moment gave a
# hypergradient with cosine 0.69 to the true one. Every movement is then the teacher's: carried momentum
# alone moved the student by KL ~1e-3.
# Grading as v5: --meta-splits held-out env groups per rollout, -E[A ratio] there, plus an adaptive KL or
# clip-higher trust region. --evidence-odd makes y odd in the evidence inputs (advantages, TD errors): no evidence,
# no update, the property that keeps PPO from sharpening without cause. --teacher-load / --teacher-save chain
# lifetimes: the teacher keeps learning across them.
# Hypothesis: with per-action credit the teacher learns evidence-following updates within one lifetime.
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
import torch.optim as optim
import tyro
from torch.distributions import Beta
from torch.func import functional_call, jvp, vjp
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
    """total timesteps of the experiment, phase warmup included"""
    num_envs: int = 16
    """the number of parallel environments"""
    num_steps: int = 1024
    """steps per environment per rollout"""
    gamma: float = 0.99
    """discount of the advantage and the reward normalizer"""
    gae_lambda: float = 0.95
    """GAE lambda of the advantage the rule reads"""

    # Actor: realizes the rule's credit by one Gauss-Newton solve per rollout
    student_cg_iterations: int = 10
    """conjugate-gradient iterations of the student's Gauss-Newton solve"""
    student_damping: float = 0.0
    """Tikhonov damping of the solve, per sample: adds damping * ||delta||^2 to mean_i sum_d (J delta - r)^2"""
    max_grad_norm: float = 0.5
    """global gradient-norm clip of each critic step"""

    # Critic: grades only
    critic_learning_rate: float = 0.0024
    """Adam learning rate of the critic, annealed as in the sepclip control"""
    critic_epochs: int = 1
    critic_minibatches: int = 16
    """critic steps per pass, each on a disjoint shuffled slice of the rollout"""
    online_value_targets: bool = True
    """recompute the critic's GAE returns from the current critic before each critic step"""
    """full-batch critic steps per rollout"""
    value_clip: float = float("inf")
    """value-clipping radius of the critic loss"""

    # Rule (fixed, no meta-learning)
    rule_step: Literal["fixed", "kl"] = "fixed"
    """fixed: c stays at rule_coef; kl: c adapts x1.5 / /1.5 per rollout toward rule_target_kl"""
    rule_coef: float = 0.15
    """target per-dim log-ratio per unit of standardized advantage (initial value under rule_step kl)"""
    rule_target_kl: float = 0.002
    """kl: per-update KL(pi_old || pi_new) that c adapts toward"""

    # Execution
    env_threads: int = 2
    """physics threads"""
    compile: bool = True
    """compile the rollout statistics, value model, critic loss and GAE"""
    compile_mode: str = "reduce-overhead"
    """mode of the fixed-shape GAE scan"""
    staggered_starts: bool = True
    """stagger parallel environments; warmup counts toward total_timesteps"""

    batch_size: int = 0
    """computed in runtime"""
    num_iterations: int = 0
    """computed in runtime"""


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def zero_linear(in_features, out_features):
    layer = nn.Linear(in_features, out_features)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class ResidualMLP(nn.Module):
    """The sepclip trunk: unit residual directions, variance-restored branches and readouts."""

    def __init__(self, observation_dim, output_dim, output_std):
        super().__init__()
        self.first = nn.Sequential(init_situglu_branch(SiTUGLUBranch(observation_dim, 64)))
        self.second = nn.Sequential(init_situglu_branch(SiTUGLUBranch(64, 64)))
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def forward(self, x):
        h = F.normalize(self.first(x), p=2, dim=-1)
        branch = F.normalize(self.second(8.0 * h), p=2, dim=-1)
        return self.readout_gain * self.head(8.0 * F.normalize(h + branch, p=2, dim=-1))


# nGPT matrix axes of the trunk: unit gate/up rows, down columns and head rows.
NORMALIZED_AXES = {"first.0.gate.weight": 1, "first.0.up.weight": 1, "first.0.down.weight": 0,
                   "second.0.gate.weight": 1, "second.0.up.weight": 1, "second.0.down.weight": 0,
                   "head.0.weight": 1}


def normalize_parameters(params):
    """Functional (differentiable) nGPT renormalization of a trunk's parameter dict."""
    return {name: value / torch.linalg.vector_norm(value, dim=NORMALIZED_AXES[name], keepdim=True)
            if name in NORMALIZED_AXES else value for name, value in params.items()}


@torch.no_grad()
def normalize_module(module):
    for name, parameter in module.named_parameters():
        if name in NORMALIZED_AXES:
            parameter.div_(torch.linalg.vector_norm(parameter, dim=NORMALIZED_AXES[name], keepdim=True))


class ResidualHostMirror:
    """FP32 host mirror of the actor (stage outputs are permanent buffers; copy before reuse)."""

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


def beta_parameters(logits):
    """Policy logits u (..., 2D) -> (alpha, beta), each (..., D): alpha = 1 + softplus(u_alpha)."""
    return (F.softplus(logits) + 1.0).chunk(2, dim=-1)


def beta_kl(alpha_p, beta_p, alpha_q, beta_q):
    """Elementwise KL(Beta(alpha_p, beta_p) || Beta(alpha_q, beta_q)); twice differentiable."""
    sum_p, sum_q = alpha_p + beta_p, alpha_q + beta_q
    return (torch.lgamma(alpha_q) + torch.lgamma(beta_q) - torch.lgamma(sum_q)
            - torch.lgamma(alpha_p) - torch.lgamma(beta_p) + torch.lgamma(sum_p)
            + (alpha_p - alpha_q) * torch.digamma(alpha_p) + (beta_p - beta_q) * torch.digamma(beta_p)
            + (sum_q - sum_p) * torch.digamma(sum_p))


class Critic(nn.Module):
    def __init__(self, observation_dim):
        super().__init__()
        self.trunk = ResidualMLP(observation_dim, 1, output_std=1.0)

    def forward(self, obs):
        return self.trunk(obs)[..., 0]


def critic_loss(critic, obs, returns, old_values, clip):
    """The sepclip control's clipped value loss with vf_coef 0.5 folded in."""
    values = critic(obs)
    clipped = old_values + (values - old_values).clamp(-clip, clip)
    return 0.25 * torch.maximum((values - returns).square(), (clipped - returns).square()).mean()


def tangent_step(actor, params, obs, native, old_native, credit, iterations, damping=0.0):
    """The student's step, before renormalization: one Gauss-Newton step on the per-sample likelihood regression
    mean_i sum_d (f_id(delta) - old_id - y_id)^2 + damping ||delta||^2, f(delta) = log pi_d(a_i | normalize(params +
    delta)), linearized at delta = 0 and solved by `iterations` steps of CGLS from delta = 0, i.e. CG on the normal
    equations (J^T J / N + damping I) delta = J^T r / N, N samples, r = y - (f(0) - old).

    Composing with normalize_parameters puts the solve in the normalized manifold's tangent space: radial directions
    are J's null space and CG from 0 never leaves range(J^T), so with enough iterations it is the minimum-norm
    least-squares step. No outer re-linearization: the trust region keeps the credit's log-ratios small, where the
    linear model holds (update/residual_ratio reports when it does not), and a single linear solve keeps the step
    exactly homogeneous in the credit. damping is in the units of the per-sample regression so it does not depend
    on the batch size; it defaults to 0 because stopping CG after a few iterations already confines the step to the
    dominant curvature directions, the spectral regularization damping would add.

    J depends only on params (constants for the meta-gradient); the CG iterates are functions of the credit, and
    every op is differentiable in it. Returns delta (a dict like params) and the final normal-equation residual
    norm relative to the initial."""
    base = {name: value.detach() for name, value in params.items()}
    names, sizes = list(base), [value.numel() for value in base.values()]

    def moved(vector):
        return normalize_parameters({name: base[name] + chunk.view_as(base[name])
                                     for name, chunk in zip(names, vector.split(sizes))})

    def logp(vector):
        alpha, beta = beta_parameters(functional_call(actor, moved(vector), (obs,)))
        return Beta(alpha, beta, validate_args=False).log_prob(native)

    zero = torch.zeros(sum(sizes), dtype=credit.dtype, device=credit.device)
    current, pullback = vjp(logp, zero)
    count = native[..., 0].numel()
    tiny = torch.finfo(credit.dtype).tiny  # 0 / tiny = 0: a zero credit is a zero step, not 0 / 0

    def adjoint(residual):  # J^T u / N
        return pullback(residual)[0] / count

    residual = credit - (current.detach() - old_native)
    delta = torch.zeros_like(zero)
    gradient = adjoint(residual)
    direction, gamma = gradient, gradient.square().sum()
    initial = gamma
    for _ in range(iterations):
        image = jvp(logp, (zero,), (direction,))[1]  # J p
        step = gamma / (image.square().sum() / count + damping * direction.square().sum()).clamp_min(tiny)
        delta = delta + step * direction
        residual = residual - step * image
        gradient = adjoint(residual) - damping * delta
        new_gamma = gradient.square().sum()
        direction = gradient + new_gamma / gamma.clamp_min(tiny) * direction
        gamma = new_gamma
    delta = {name: chunk.view_as(base[name]) for name, chunk in zip(names, delta.split(sizes))}
    return delta, (gamma / initial.clamp_min(tiny)).sqrt().detach()


def realize(actor, params, obs, native, old_native, credit, iterations, damping=0.0):
    """The student's update: normalize_parameters(params + tangent_step(...)) and the relative CG residual.
    Differentiable in the credit; call under torch.no_grad() for the real update."""
    delta, cg_residual = tangent_step(actor, params, obs, native, old_native, credit, iterations, damping)
    return normalize_parameters({name: value.detach() + delta[name] for name, value in params.items()}), cg_residual


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.student_cg_iterations, args.critic_epochs,
           args.critic_minibatches) <= 0:
        raise ValueError("environment, rollout, iteration, epoch and minibatch counts must be positive")
    if (args.num_envs * args.num_steps) % args.critic_minibatches:
        raise ValueError("critic_minibatches must divide the rollout")
    if args.student_damping < 0:
        raise ValueError("student_damping must be nonnegative")
    if not args.cuda:
        raise ValueError("CUDA is required")
    args.batch_size = args.num_envs * args.num_steps
    return args


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    E, T = args.num_envs, args.num_steps
    horizon = episode_horizon(args.env_id) if args.staggered_starts and E > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * E) // args.batch_size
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
        envs = make_mujoco_vector_env(args.env_id, E, backend=backend, num_threads=min(args.env_threads, E),
                                      capture_video=args.capture_video, run_name=run_name)
        resources.callback(envs.close)
        space = envs.single_action_space
        low, high = np.asarray(space.low, dtype=np.float32), np.asarray(space.high, dtype=np.float32)
        action_dim = int(np.prod(space.shape))
        obs_shape = envs.single_observation_space.shape
        observation_dim = int(np.prod(obs_shape))
        log_action_scale = torch.as_tensor(np.log(high - low), device=device)

        actor = ResidualMLP(observation_dim, 2 * action_dim, output_std=0.01).to(device)
        critic = Critic(observation_dim).to(device)
        normalize_module(actor)
        normalize_module(critic.trunk)
        coef = torch.tensor(args.rule_coef, device=device)
        critic_optimizer = optim.Adam(critic.parameters(), lr=args.critic_learning_rate, eps=1e-5, fused=True)
        params = {name: p.detach().clone() for name, p in actor.named_parameters()}

        def rollout_statistics(observations):
            return actor(observations), critic(observations)

        value_model = critic
        value_loss_fn = critic_loss
        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            value_model = torch.compile(critic, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False})
            value_loss_fn = torch.compile(critic_loss, fullgraph=True, dynamic=False,
                                          options={"triton.cudagraphs": False})
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)

        host_actor = ResidualHostMirror(actor, E)
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(E, action_dim, low, high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((E,) + space.shape)

        transfer = RolloutTransfer(T, E, obs_shape, device,
                                   fields={"observations": obs_shape, "native_actions": (action_dim,)})
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(T, E, obs_shape)
        obs_norm = VectorObsNorm(E, obs_shape)
        rew_norm = VectorRewardNorm(E, args.gamma)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(E, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(E, horizon, args.seed)
            warm = run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda o: act(o)[1],
                                    horizon=horizon, phase_offsets=phases, seed=args.seed)
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0

        for iteration in range(1, args.num_iterations + 1):
            critic_optimizer.param_groups[0]["lr"] = (1.0 - (iteration - 1) / args.num_iterations) * \
                args.critic_learning_rate
            bootstraps.reset()
            host_actor.refresh()
            for step in range(T):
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
                global_step += E
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        print(f"global_step={global_step}, episodic_return={float(info['episode']['r'])}")
                        writer.add_scalar("charts/episodic_return", float(info["episode"]["r"]), global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            with timer.span("gae"), torch.no_grad():
                batch = transfer.upload()
                obs = batch.fields["observations"]
                native = batch.fields["native_actions"]
                logits, values = rollout_statistics(obs.flatten(0, 1))
                logits, values = logits.view(T, E, -1), values.view(T, E)
                tail_value = value_model(transfer.observation(next_obs_np)).flatten()
                truncation_values = bootstraps.resolve(value_model, device)
                raw_adv, returns = gae_fn(batch.rewards, values, batch.terminations, batch.truncations,
                                          truncation_values, tail_value, args.gamma, args.gae_lambda)
                adv = (raw_adv - raw_adv.mean()) / (raw_adv.std() + 1e-8)
                alpha_old, beta_old = beta_parameters(logits)
                dim_logp = Beta(alpha_old, beta_old, validate_args=False).log_prob(native) - log_action_scale

            named = {"policy/concentration": (alpha_old + beta_old).mean(),
                     "policy/entropy": (Beta(alpha_old, beta_old, validate_args=False).entropy()
                                        + log_action_scale).sum(-1).mean(),
                     "critic/explained_variance": explained_variance(values.flatten(), returns.flatten())}
            with timer.span("critic"):
                flat_obs, flat_returns, flat_values = obs.flatten(0, 1), returns.flatten().clone(), values.flatten()
                fixed_returns = flat_returns
                order = torch.cat([torch.randperm(T * E, device=device) for _ in range(args.critic_epochs)])
                for index, minibatch in enumerate(order.view(-1, T * E // args.critic_minibatches)):
                    if args.online_value_targets and index > 0:  # bootstrap from the current critic, stop-gradient
                        with torch.no_grad():
                            current = value_model(flat_obs).view(T, E)
                            current_tail = value_model(transfer.observation(next_obs_np)).flatten()
                            _, online_returns = gae_fn(batch.rewards, current, batch.terminations, batch.truncations,
                                                       bootstraps.resolve(value_model, device), current_tail,
                                                       args.gamma, args.gae_lambda)
                            flat_returns = online_returns.flatten().clone()  # gae_fn may reuse its output buffers
                    value_loss = value_loss_fn(critic, flat_obs[minibatch], flat_returns[minibatch],
                                               flat_values[minibatch], args.value_clip)
                    critic_optimizer.zero_grad(set_to_none=True)
                    value_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm, foreach=True)
                    critic_optimizer.step()
                    normalize_module(critic.trunk)
                named["critic/value_loss"] = value_loss.detach()
                named["critic/target_drift"] = (flat_returns - fixed_returns).square().mean().sqrt()

            with timer.span("update"):
                with torch.no_grad():
                    old_native = dim_logp + log_action_scale  # per-dim log-likelihood on the native [0, 1] scale
                    credit = coef * adv[..., None].expand_as(dim_logp)
                    params, cg_residual = realize(actor, params, obs, native, old_native, credit,
                                                  args.student_cg_iterations, args.student_damping)
                    for name, parameter in actor.named_parameters():
                        parameter.copy_(params[name])
                    alpha_new, beta_new = beta_parameters(actor(obs))
                    # The realized step, nonlinear: the per-dim log-ratio the credit asked for vs. what it got.
                    realized = Beta(alpha_new, beta_new, validate_args=False).log_prob(native) - old_native
                    credit_energy = credit.square().sum().clamp_min(1e-30)
                    step_credit = credit.sum(-1).flatten()
                    named.update({
                        "update/kl_old_new": beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1).mean(),
                        "update/realized_fraction": (realized * credit).sum() / credit_energy,
                        "update/residual_ratio": (realized - credit).square().sum() / credit_energy,
                        "update/cg_residual": cg_residual,
                        "rule/coef": coef.clone(),
                        "rule/credit_rms": credit.square().mean().sqrt(),
                        "rule/credit_mean": credit.mean(),
                        "rule/credit_advantage_corr": torch.corrcoef(torch.stack((step_credit, adv.flatten())))[0, 1],
                    })
                    if args.rule_step == "kl":  # V-MPO-style step control, on device: no meta-learning
                        kl = named["update/kl_old_new"]
                        coef = torch.where(kl > 1.5 * args.rule_target_kl, coef / 1.5,
                                           torch.where(kl < args.rule_target_kl / 1.5, coef * 1.5, coef))

            logged = gather_metrics(named)
            if any(not np.isfinite(value) for name, value in logged.items() if name != "critic/explained_variance"):
                raise FloatingPointError(f"nonfinite metrics: {logged}")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (time.perf_counter() - start_time)), global_step)
            writer.add_scalar("perf/cuda_max_reserved_gib", torch.cuda.max_memory_reserved() / 2**30, global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
