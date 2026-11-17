# Meta-target v11: v9 (--evidence-odd now default) plus a learning-time meta-critic used pathwise, DDPG at the meta
# level. v9's teacher is graded one update ahead, so nothing rewards keeping the policy learnable: the base arm
# sharpened to Beta concentration ~30 by 2M and stalled; the odd arm (4998 at 8M) sharpened slowly with flat KL. v11
# treats each rollout k as a meta-MDP step: context c_k (progress, normalized raw reward per step R_k, entropy, mean
# log concentration, critic EV, previous meta-action), meta-action a_k = (KL(old || new), entropy change, change of
# mean log(alpha + beta)) of the update, reward r_k = R_{k+1} - R_k. Q_m(c, a) is fit by SARSA with a Polyak target on
# the lifetime's transitions (gamma 0.98: ~50 rollouts, as sharpening plays out over ~120).
# Identification: the real tangent step is scaled by lambda = exp(sigma * eps), so the un-jittered a0_k is known
# exactly. eps is the only randomized part of a_k and moves it only along the step-scale curve a(lambda); everything
# else in a_k is the teacher's response to the rollout, confounded with it.
# Gate: Q_m's predicted jitter effect is recorded before it fits the transition; beta_eff is the one-sided lower
# confidence bound, in [0, 1], of the instrumental-variable slope of the realized H-rollout discounted return (no
# bootstrap) on that prediction, the instrument odd in eps (MetaCritic docstring), over the recent holdout: the
# shrinkage Q_m's action effect deserves. Anything eps does not cause (the context's share of the rewards, a trend,
# the confounded a0) has zero covariance with the instrument, so a reward predictable from the context alone keeps
# the gate shut, and with no bootstrap a Q_target misreading the jitter's consequences cannot open it.
# Gradient: dQ/da is taken at the trial's in-sample meta-action (the statistic a_k stores, measured on the trial's
# (K - 1) / K of the envs: an estimate of a0_k, the centre of the data the jitter makes at this context; not the
# held-out statistic, which Q_m never saw) and projected on the jitter tangent da/dlog(lambda) there, the one
# direction the gate certifies. The teacher's loss subtracts beta_eff * gain_scale * that gradient . a_trial, which
# flows through the CG solve into the credit. Hypothesis: a critic of learning-time improvement steers the teacher
# away from steps that buy surrogate now at the price of learnability.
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
import copy
import math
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
from scipy.stats import t as student_t
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.linear_scan import reverse_linear_scan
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
    """lambda of the advantage the rule reads and the meta-objective uses"""

    # Actor: realizes the rule's credit by one Gauss-Newton solve per rollout
    student_cg_iterations: int = 10
    """conjugate-gradient iterations of the student's Gauss-Newton solve, all differentiated by the meta-gradient"""
    student_damping: float = 0.0
    """Tikhonov damping of the solve, per sample: adds damping * ||delta||^2 to mean_i sum_d (J delta - r)^2"""
    max_grad_norm: float = 0.5
    """global gradient-norm clip of each critic step"""

    # Critic: grades only
    critic_learning_rate: float = 0.0024
    """Adam learning rate of the critic, annealed as in the sepclip control"""
    critic_epochs: int = 10
    """full-batch critic steps per rollout"""
    value_clip: float = 0.2
    """value-clipping radius of the critic loss"""

    # Rule
    head_init_std: float = 0.005
    """std of the teacher head's initial weights: initial credits of ~1e-2, at noise level for the student"""
    output_scale: float = 1.0
    """scale of the teacher's credit (a parameterization, like an output std)"""
    meta_learning_rate: float = 1e-4
    """Adam learning rate of the meta-network"""
    meta_hidden: int = 64
    """width of the per-step meta-network and the number of backward credit channels"""
    lifetime_hidden: int = 128
    """width of the lifetime GRU"""
    meta_splits: int = 4
    """held-out env groups per rollout, one meta-gradient term each (num_envs must divide evenly)"""
    meta_trust: Literal["kl", "clip"] = "clip"
    """trust region of the meta-objective: adaptive KL penalty, or the clip-higher ratio"""
    meta_clip_low: float = 0.2
    """clip: lower ratio radius"""
    meta_clip_high: float = 0.28
    """clip: upper ratio radius (DAPO's clip-higher: room to raise unlikely good actions)"""
    meta_target_kl: float = 0.02
    """per-update held-out KL(pi_old || pi_new) that the meta-objective's trust-region coefficient adapts toward"""
    meta_kl_coef: float = 1.0
    """initial trust-region coefficient (adapted x2 / x0.5 when the KL leaves [target / 1.5, 1.5 target])"""
    meta_ent_coef: float = 0.0
    """entropy bonus on the held-out new policy"""
    evidence_odd: bool = True
    """make the credit odd in the evidence inputs (advantages, TD errors): no evidence, no update"""
    teacher_load: str = ""
    """load the teacher, the meta-critic and their optimizers from this checkpoint (a previous lifetime; a v9
    checkpoint loads the teacher only)"""
    teacher_save: str = ""
    """save the teacher, the meta-critic and their optimizers here at the end of the lifetime"""

    # Meta-critic: Q_m(context, meta-action) of learning-time improvement, used pathwise by the teacher
    meta_critic_coef: float = 1.0
    """weight of Q_m / q_scale in the teacher's loss, in units of the running held-out surrogate gain: 1 trades one
    std of Q_m against one typical gain of an update"""
    meta_critic_gamma: float = 0.98
    """discount of the meta-MDP, per rollout: horizon ~50 rollouts (~800k env steps), since v9 base's sharpening
    played out over ~120 rollouts and 0.95's ~20-rollout horizon would not see it"""
    meta_explore_sigma: float = 0.2
    """the real update's tangent step is multiplied by exp(sigma * eps), eps ~ N(0, 1); trials are un-jittered"""
    meta_critic_hidden: int = 64
    """width of Q_m's two SiLU layers"""
    meta_critic_learning_rate: float = 1e-3
    """Adam learning rate of Q_m"""
    meta_critic_steps: int = 10
    """full-batch Adam steps of Q_m per rollout, each followed by a Polyak update of its target"""
    meta_critic_tau: float = 0.01
    """Polyak rate of Q_m's target per Adam step (~0.1 per rollout)"""
    meta_critic_holdout: float = 0.2
    """the gate (and the logged R^2_val) use this most recent fraction of the prequentially scored transitions"""
    meta_critic_min_scored: int = 10
    """beta_eff is 0 until this many transitions are scored; also the minimum window"""
    meta_critic_gate_horizon: int = 50
    """the gate's outcome is the realized discounted return over this many rollouts, without a bootstrap (~1 / (1 -
    gamma)); an effect that plays out later is under-certified, never over-certified"""
    meta_critic_gate_confidence: float = 0.95
    """beta_eff is the one-sided lower confidence bound of the jitter slope at this level (Student t, HC1 errors)"""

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


def natural_score(logits, native):
    """Per action dim, the Beta's natural score and its Fisher norm.

    s = d log Beta(a; alpha, beta) / d(alpha, beta), F the Beta Fisher in (alpha, beta). Returns (F^-1 s as
    (..., D, 2), q = s^T F^-1 s as (..., D), the Fisher entries (F_aa, F_bb, F_ab)); q is invariant to the
    parameterization.
    """
    u_alpha, u_beta = logits.chunk(2, dim=-1)
    alpha, beta = F.softplus(u_alpha) + 1.0, F.softplus(u_beta) + 1.0
    total = alpha + beta
    s_alpha = torch.log(native) - torch.digamma(alpha) + torch.digamma(total)
    s_beta = torch.log1p(-native) - torch.digamma(beta) + torch.digamma(total)
    t_alpha, t_beta, t_total = (torch.polygamma(1, x) for x in (alpha, beta, total))
    f_aa, f_bb, f_ab = t_alpha - t_total, t_beta - t_total, -t_total
    det = f_aa * f_bb - f_ab * f_ab
    n_alpha = (f_bb * s_alpha - f_ab * s_beta) / det
    n_beta = (f_aa * s_beta - f_ab * s_alpha) / det
    q = s_alpha * n_alpha + s_beta * n_beta
    return torch.stack((n_alpha, n_beta), -1), q, (f_aa, f_bb, f_ab)


class ReverseScan(torch.autograd.Function):
    """y_t = x_t + a_t y_{t+1}, y_T = 0, over time-major (T, N), on the Triton kernel in both directions.

    Adjoint: lambda_t = gy_t + a_{t-1} lambda_{t-1} (a forward scan, run as a reverse scan on flipped time),
    dx_t = lambda_t, da_t = lambda_t y_{t+1}.
    """

    @staticmethod
    def forward(ctx, inputs, coefficients):
        outputs = reverse_linear_scan(inputs.contiguous(), coefficients.contiguous())
        ctx.save_for_backward(coefficients, outputs)
        return outputs

    @staticmethod
    def backward(ctx, grad_outputs):
        coefficients, outputs = ctx.saved_tensors
        shifted = torch.cat((torch.zeros_like(coefficients[:1]), coefficients[:-1]))
        adjoint = reverse_linear_scan(grad_outputs.flip(0).contiguous(), shifted.flip(0).contiguous()).flip(0)
        following = torch.cat((outputs[1:], torch.zeros_like(outputs[:1])))
        return adjoint, adjoint * following


def sign_log(x):
    return torch.sign(x) * torch.log1p(x.abs())


STEP_FEATURES = 7
DIM_FEATURES = 9
LIFETIME_FEATURES = 3


class MetaTarget(nn.Module):
    """Per-step, per-action-dim target rule, equivariant over action dims (shared weights, mean coupling)."""

    def __init__(self, hidden, lifetime_hidden, output_scale, head_init_std, evidence_odd=False):
        super().__init__()
        self.evidence_odd = evidence_odd
        self.output_scale = output_scale
        self.embed = nn.Sequential(nn.Linear(STEP_FEATURES + DIM_FEATURES, hidden), nn.SiLU(),
                                   nn.Linear(hidden, hidden))
        self.couple = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.credit_in = nn.Linear(hidden, hidden)
        self.credit_decay = nn.Linear(hidden, hidden)
        nn.init.constant_(self.credit_decay.bias, 3.0)  # start as long-horizon filters (decay ~0.95)
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.SiLU())
        self.out = nn.Linear(hidden, 1)  # the credit of this action dim
        nn.init.normal_(self.out.weight, std=head_init_std)
        nn.init.zeros_(self.out.bias)
        self.cell = nn.GRUCell(hidden + LIFETIME_FEATURES, lifetime_hidden)
        self.modulate = zero_linear(lifetime_hidden, hidden)
        self.log_step = zero_linear(lifetime_hidden, 1)

    def forward(self, data, memory, progress, evidence_odd_fraction=False):
        """data: time-major (T, E, ...) rollout tensors; memory (1, H). Returns the credit y (T, E, D), the new memory
        and diagnostics. Everything is differentiable in the rule's parameters; the data is not."""
        y, new_memory, info = self.trunk(data, memory, progress, 1.0)
        if self.evidence_odd or evidence_odd_fraction:
            negated, _, _ = self.trunk(data, memory, progress, -1.0)
            odd, even = 0.5 * (y - negated), 0.5 * (y + negated)
            if self.evidence_odd:
                y = odd
            else:
                info["evidence_odd_fraction"] = odd.norm() / (odd.norm() + even.norm() + 1e-12)
        return y, new_memory, info

    def trunk(self, data, memory, progress, evidence_sign):
        """The credit with the evidence inputs (advantage, raw advantage, TD error) multiplied by evidence_sign."""
        logits, native, adv = data["logits"], data["native"], data["advantages"]
        steps, envs, dims = native.shape
        step, q, fisher = natural_score(logits, native)
        alpha, beta = beta_parameters(logits)
        total = alpha + beta
        done = torch.maximum(data["terminations"], data["truncations"])
        per_step = torch.stack((evidence_sign * adv, evidence_sign * sign_log(data["raw_advantages"]),
                                evidence_sign * sign_log(data["deltas"]),
                                sign_log(data["values"]), sign_log(data["next_values"]),
                                data["rewards"], done), -1)
        per_dim = torch.stack((2.0 * native - 1.0, alpha.log(), beta.log(), alpha / total, total.log(),
                               data["dim_logp"].clamp_min(-20.0) / 4.0, sign_log(step[..., 0]),
                               sign_log(step[..., 1]), sign_log(q)), -1)
        x = self.embed(torch.cat((per_step[:, :, None].expand(-1, -1, dims, -1), per_dim), -1))
        x = self.norm(x + self.couple(x.mean(2, keepdim=True)))
        # Backward credit: one filter per channel, cut where an episode ends after step t.
        decay = torch.sigmoid(self.credit_decay(x)) * (1.0 - done)[..., None, None]
        credit = ReverseScan.apply(self.credit_in(x).flatten(1), decay.flatten(1)).view_as(x)
        summary = torch.cat((x.mean((0, 1, 2)), torch.stack((progress, total.log().mean(), q.mean().log()))))
        memory = self.cell(summary[None], memory)
        hidden = self.head(torch.cat((x, credit, x.mean(2, keepdim=True).expand_as(x)), -1))
        hidden = hidden * (1.0 + self.modulate(memory[0]))
        scale = self.output_scale * self.log_step(memory[0]).exp()
        y = scale * self.out(hidden)[..., 0]
        return y, memory, {"scale": scale}


CONTEXT_FEATURES = 8  # progress, R_k, entropy, mean log concentration, critic EV, previous meta-action (3)
ACTION_FEATURES = 3  # KL(old || new), entropy change, change of mean log(alpha + beta)


def meta_action(alpha_old, beta_old, alpha_new, beta_new):
    """The meta-action of an update on a set of states: (KL(old || new), H(new) - H(old), change of mean
    log(alpha + beta)), each a mean over states (the per-state sums over action dims for KL and entropy).
    Differentiable in the new policy's parameters (twice: beta_kl and the Beta entropy are smooth)."""
    kl = beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1).mean()
    entropy_change = (Beta(alpha_new, beta_new, validate_args=False).entropy()
                      - Beta(alpha_old, beta_old, validate_args=False).entropy()).sum(-1).mean()
    concentration_change = (alpha_new + beta_new).log().mean() - (alpha_old + beta_old).log().mean()
    return torch.stack((kl, entropy_change, concentration_change))


def scaled_parameters(params, delta, scale):
    """normalize_parameters(params + scale * delta): the student moved by a multiple of a tangent step."""
    return normalize_parameters({name: value.detach() + scale * delta[name] for name, value in params.items()})


def jitter_tangent(actor, params, delta, obs, alpha_old, beta_old):
    """d meta_action / d log(lambda) at lambda = 1 for the student at scaled_parameters(params, delta, lambda) on
    obs, by forward-mode AD: the one direction in which the meta-exploration jitter moves the meta-action. Detached."""
    delta = {name: value.detach() for name, value in delta.items()}

    def action(log_scale):
        new = scaled_parameters(params, delta, log_scale.exp())
        return meta_action(alpha_old, beta_old, *beta_parameters(functional_call(actor, new, (obs,))))

    zero = torch.zeros((), device=obs.device, dtype=obs.dtype)
    return jvp(action, (zero,), (torch.ones_like(zero),))[1].detach()


class RunningMoments(nn.Module):
    """Detached running mean and variance (Chan's merge), in buffers so they checkpoint with the meta-critic."""

    def __init__(self, size):
        super().__init__()
        self.register_buffer("count", torch.zeros(()))
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("m2", torch.zeros(size))

    @torch.no_grad()
    def update(self, values):
        values = values.reshape(-1, self.mean.numel())
        n = values.shape[0]
        batch_mean = values.mean(0)
        total = self.count + n
        shift = batch_mean - self.mean
        self.m2.add_((values - batch_mean).square().sum(0) + shift.square() * self.count * n / total)
        self.mean.add_(shift * n / total)
        self.count.copy_(total)

    def std(self):
        return torch.where(self.count > 1, (self.m2 / self.count.clamp_min(1.0)).sqrt(),
                           torch.ones_like(self.m2)).clamp_min(1e-8)

    def normalize(self, values):
        """Affine in values with detached statistics; clamped at 10 std."""
        return ((values - self.mean) / self.std()).clamp(-10.0, 10.0)


def iv_slope(outcome, regressor, instrument, confidence):
    """Instrumental-variable slope with intercept, b = cov(outcome, z) / cov(regressor, z), and its one-sided lower
    confidence bound: heteroskedasticity-robust (HC1) errors, as the outcome's variance moves with the context, and a
    Student t quantile, as the window can be 10. Both 0 while cov(regressor, z) <= 0 (no consistent prediction)."""
    count, zero = outcome.numel(), outcome.new_zeros(())
    outcome, regressor, instrument = (value - value.mean() for value in (outcome, regressor, instrument))
    cross = (regressor * instrument).sum()
    valid = cross > 0
    cross = torch.where(valid, cross, torch.ones_like(cross))
    slope = (outcome * instrument).sum() / cross
    spread = (instrument * (outcome - slope * regressor)).square().sum() * count / (count - 2)
    lower = slope - float(student_t.ppf(confidence, count - 2)) * spread.sqrt() / cross
    return torch.where(valid, slope, zero), torch.where(valid, lower, zero)


class MetaCritic(nn.Module):
    """Q_m(c, a) of discounted learning-time improvement, fit by SARSA on one lifetime's transitions.

    Rollout k contributes c_k and R_k (`observe`, before the teacher's step) and, after the real update, a_k with
    the two counterfactuals of its jitter lambda_k: a0_k (lambda = 1) and the mirror am_k (lambda = 1 / lambda_k)
    (`act`). `act` completes transition j = k - 1: (c_j, a_j, r_j = R_{j+1} - R_j, c_{j+1}, a_{j+1}) and, before
    Q_m ever trains on it, records Q_m's predictions for it. Scores over the most recent `holdout` fraction are a true
    holdout (each prediction was made before its transition was fit) while Q_m still trains on every transition.

    The gate (`jitter_slope`) uses only the randomized part of a_j, and no bootstrap. Q_m's predicted jitter effect
    is d_j = Q_m(c_j, a_j) - Q_m(c_j, a0_j) and the instrument z_j = (Q_m(c_j, a_j) - Q_m(c_j, am_j)) / 2; the
    outcome is the realized return G_j = sum_{i < H} gamma^i r_{j+i}, known H rollouts later. b = cov(G, z) /
    cov(d, z) is the instrumental-variable slope of G on d. z is odd in eps_j with coefficients fixed before eps_j
    was drawn, so cov(f, z) = 0 in expectation for any f that eps_j does not cause: the context's share of the
    rewards, a trend, the teacher's confounded a0. b is 1 for a calibrated Q_m whose effect plays out within H, the
    fraction of d that is real when part of it is noise, less when the effect comes later (conservative), and 0 in
    expectation when the action does nothing. Two weaker tests fail that null: OLS of G on d, since log-normal
    lambda gives d an even part ~ sigma^2 eps^2 / 2 that picks up G's mean; and a one-step TD outcome r + gamma
    Q_target(c', a'), since eps moves c' (entropy, concentration) and a Q_target that misreads those moves hands Q_m
    an eps-dependent target that Q_m then predicts, certifying itself.

    Overall R^2 of the implied reward (`r2`) is logged but gates nothing: the context alone can make it high.
    Contexts, actions and rewards are stored raw and normalized at use with the current running statistics, so
    every refit sees one normalization."""

    def __init__(self, capacity, hidden=64, gamma=0.98, learning_rate=1e-3, steps=10, tau=0.01, holdout=0.2,
                 min_scored=10, gate_horizon=50, gate_confidence=0.95):
        super().__init__()
        self.gamma, self.steps, self.tau, self.holdout, self.min_scored = gamma, steps, tau, holdout, min_scored
        self.gate_horizon, self.gate_confidence = gate_horizon, gate_confidence
        self.q = nn.Sequential(nn.Linear(CONTEXT_FEATURES + ACTION_FEATURES, hidden), nn.SiLU(),
                               nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.target = copy.deepcopy(self.q).requires_grad_(False)
        self.context_moments = RunningMoments(CONTEXT_FEATURES)
        self.action_moments = RunningMoments(ACTION_FEATURES)
        self.reward_moments = RunningMoments(1)
        self.register_buffer("q_scale", torch.ones(()))
        self.register_buffer("gain_scale", torch.zeros(()))  # running |held-out surrogate gain| of an update
        self.register_buffer("gain_count", torch.zeros(()))
        # The lifetime's transitions: not checkpointed (a new lifetime starts a new buffer).
        self.register_buffer("contexts", torch.zeros(capacity, CONTEXT_FEATURES), persistent=False)
        self.register_buffer("actions", torch.zeros(capacity, ACTION_FEATURES), persistent=False)
        self.register_buffer("unjittered", torch.zeros(capacity, ACTION_FEATURES), persistent=False)
        self.register_buffer("mirrored", torch.zeros(capacity, ACTION_FEATURES), persistent=False)
        self.register_buffer("levels", torch.zeros(capacity), persistent=False)
        # Prequential scores, in raw reward units: r and the implied reward (R^2), and d, z (the gate).
        self.register_buffer("scored_reward", torch.zeros(capacity), persistent=False)
        self.register_buffer("scored_implied", torch.zeros(capacity), persistent=False)
        self.register_buffer("scored_effect", torch.zeros(capacity), persistent=False)
        self.register_buffer("scored_instrument", torch.zeros(capacity), persistent=False)
        self.observed = self.acted = 0
        self.optimizer = optim.Adam(self.q.parameters(), lr=learning_rate)

    def features(self, contexts, actions):
        return torch.cat((self.context_moments.normalize(contexts), self.action_moments.normalize(actions)), -1)

    def bonus(self, context, action):
        """Q_m(c, a) / q_scale with Q_m's parameters detached: the teacher's gradient reaches only the action."""
        frozen = {name: value.detach() for name, value in self.q.named_parameters()}
        return functional_call(self.q, frozen, (self.features(context, action),))[..., 0] / self.q_scale

    def bonus_gradient(self, context, action):
        """d bonus / d a in units of a's running std (the derivative per typical change of each component)."""
        action = action.detach().requires_grad_()
        with torch.enable_grad():
            (gradient,) = torch.autograd.grad(self.bonus(context.detach(), action), action)
        return gradient * self.action_moments.std()

    def identified_gradient(self, context, action, tangent):
        """The part of d bonus / d a at (context, action) the data identifies, and d bonus / d log(lambda).

        The jitter randomizes a only along the tangent t = da/dlog(lambda), so only g . t is identified (the gate
        certifies exactly Q_m's variation along that curve); g's other components are fit to the teacher's own,
        confounded, variation. Returns (g . t_hat) t_hat, the minimum-norm gradient in the normalized action space
        that agrees with g along t, mapped to raw action units so that its dot with a raw meta-action is the
        linearized bonus; and g . t. Detached."""
        std = self.action_moments.std()
        tangent = tangent / std
        unit = tangent / tangent.norm().clamp_min(torch.finfo(tangent.dtype).tiny)  # no step: no direction
        gradient = self.bonus_gradient(context, action)
        return (gradient * unit).sum() * unit / std, (gradient * tangent).sum()

    @torch.no_grad()
    def observe(self, context, level):
        self.contexts[self.observed] = context
        self.levels[self.observed] = level
        self.context_moments.update(context)
        self.observed += 1

    @torch.no_grad()
    def update_gain(self, gain, decay=0.95):
        self.gain_scale.copy_(torch.where(self.gain_count > 0, decay * self.gain_scale + (1 - decay) * gain, gain))
        self.gain_count.add_(1.0)

    def td_targets(self, count):
        """r_j / std(r) + gamma Q_target(c_{j+1}, a_{j+1}) for the first `count` transitions."""
        with torch.no_grad():
            rewards = (self.levels[1:count + 1] - self.levels[:count]) / self.reward_moments.std()
            following = self.target(self.features(self.contexts[1:count + 1], self.actions[1:count + 1]))[..., 0]
            return rewards + self.gamma * following

    def act(self, action, unjittered, mirrored):
        """Store a_k and its jitter's counterfactuals a0_k (un-jittered) and am_k (mirrored); score and then fit the
        transition this completes. Returns (td_loss, q_mean) or None."""
        with torch.no_grad():
            self.actions[self.acted] = action
            self.unjittered[self.acted] = unjittered
            self.mirrored[self.acted] = mirrored
            self.action_moments.update(action)
            self.acted += 1
            count = self.acted - 1  # complete transitions: j < acted - 1 needs a_{j+1}
            if count < 1:
                return None
            j = count - 1
            reward = self.levels[j + 1] - self.levels[j]
            self.reward_moments.update(reward)
            scale = self.reward_moments.std()[0]
            here = self.q(self.features(self.contexts[j].expand(3, -1),
                                        torch.stack((self.actions[j], self.unjittered[j], self.mirrored[j]))))[:, 0]
            following = self.target(self.features(self.contexts[j + 1], self.actions[j + 1]))[0]
            self.scored_reward[j] = reward
            self.scored_implied[j] = scale * (here[0] - self.gamma * following)
            self.scored_effect[j] = scale * (here[0] - here[1])
            self.scored_instrument[j] = scale * 0.5 * (here[0] - here[2])
        return self.fit(count)

    def fit(self, count):
        inputs = self.features(self.contexts[:count], self.actions[:count]).detach()
        for _ in range(self.steps):
            targets = self.td_targets(count)
            values = self.q(inputs)[..., 0]
            loss = 0.5 * (values - targets).square().mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(self.target.parameters()), list(self.q.parameters()), self.tau)
        with torch.no_grad():
            if count > 1:
                self.q_scale.copy_(targets.std().clamp_min(0.1))
            return loss.detach(), values.detach().mean()

    def holdout_window(self, ready):
        """The most recent max(holdout, min_scored) of the first `ready` transitions; None while fewer are ready."""
        if ready < self.min_scored:
            return None
        return slice(ready - max(math.ceil(self.holdout * ready), self.min_scored), ready)

    def r2(self):
        """Prequential R^2 of the implied reward on the holdout (diagnostic only: context alone can make it high)."""
        window, zero = self.holdout_window(max(self.acted - 1, 0)), torch.zeros((), device=self.levels.device)
        if window is None:
            return zero
        reward, implied = self.scored_reward[window], self.scored_implied[window]
        total = (reward - reward.mean()).square().sum()
        return torch.where(total > 0, 1.0 - (reward - implied).square().sum() / total.clamp_min(1e-30), zero)

    def returns(self, window):
        """G_j = sum_{i < H} gamma^i (R_{j+i+1} - R_{j+i}) for j in window: realized, no bootstrap."""
        start = torch.arange(window.start, window.stop, device=self.levels.device)[:, None]
        steps = torch.arange(self.gate_horizon, device=self.levels.device)
        rewards = self.levels[start + steps + 1] - self.levels[start + steps]
        return (rewards * self.gamma ** steps.float()).sum(-1)

    def jitter_slope(self):
        """(b, its one-sided lower confidence bound) on the holdout of transitions whose H-rollout return is complete
        (class docstring). Both 0 until min_scored are complete."""
        ready = min(self.acted - 1, self.observed - self.gate_horizon)  # predicted, and G_j needs R_{j+H}
        window = self.holdout_window(max(ready, 0))
        if window is None:
            zero = torch.zeros((), device=self.levels.device)
            return zero, zero
        return iv_slope(self.returns(window), self.scored_effect[window], self.scored_instrument[window],
                        self.gate_confidence)

    def beta_eff(self, coef):
        """coef times the lower bound of the jitter slope in [0, 1]: closed until the action effect Q_m predicts is
        significantly real, and at most Q_m's face value."""
        return coef * self.jitter_slope()[1].clamp(0.0, 1.0)


def save_teacher(path, meta, meta_optimizer, meta_critic):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"meta": meta.state_dict(), "meta_optimizer": meta_optimizer.state_dict(),
                "meta_critic": meta_critic.state_dict(),
                "meta_critic_optimizer": meta_critic.optimizer.state_dict()}, path)


def load_teacher(path, meta, meta_optimizer, meta_critic):
    """Loads a v11 checkpoint, or a v9/v10 one (teacher and its optimizer only). Through the host: load_state_dict
    places each tensor on its parameter's device, and Adam's step counters stay on the host as in a fresh one."""
    checkpoint = torch.load(path, map_location="cpu")
    meta.load_state_dict(checkpoint["meta"])
    meta_optimizer.load_state_dict(checkpoint["meta_optimizer"])
    if "meta_critic" in checkpoint:
        meta_critic.load_state_dict(checkpoint["meta_critic"])
        meta_critic.optimizer.load_state_dict(checkpoint["meta_critic_optimizer"])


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


def surrogate(actor, params, obs, native, old_logp, adv, log_action_scale, clip=None):
    """Held-out importance-weighted advantage -E[A r], r = pi_new / pi_old, or with clip = (eps_low, eps_high) the
    clipped -E[min(r A, clip(r, 1 - eps_low, 1 + eps_high) A)]; and the new policy's (alpha, beta) there."""
    alpha, beta = beta_parameters(functional_call(actor, params, (obs,)))
    logp = (Beta(alpha, beta, validate_args=False).log_prob(native) - log_action_scale).sum(-1)
    ratio = (logp - old_logp).exp()
    if clip is None:
        return -(adv * ratio).mean(), alpha, beta
    clipped = ratio.clamp(1.0 - clip[0], 1.0 + clip[1])
    return -torch.minimum(adv * ratio, adv * clipped).mean(), alpha, beta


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
    if min(args.num_envs, args.num_steps, args.student_cg_iterations, args.critic_epochs) <= 0:
        raise ValueError("environment, rollout, iteration and epoch counts must be positive")
    if args.student_damping < 0:
        raise ValueError("student_damping must be nonnegative")
    if args.meta_splits < 2 or args.num_envs % args.meta_splits:
        raise ValueError("meta_splits must be at least 2 and divide num_envs")
    if not 0.0 <= args.meta_critic_gamma < 1.0 or not 0.0 < args.meta_critic_tau <= 1.0:
        raise ValueError("meta_critic_gamma must be in [0, 1) and meta_critic_tau in (0, 1]")
    if not 0.0 < args.meta_critic_holdout <= 1.0 or args.meta_critic_min_scored < 2 or args.meta_critic_steps < 1:
        raise ValueError("meta_critic_holdout must be in (0, 1], min_scored at least 2, steps at least 1")
    if args.meta_explore_sigma < 0 or args.meta_critic_coef < 0:
        raise ValueError("meta_explore_sigma and meta_critic_coef must be nonnegative")
    if not 0.5 <= args.meta_critic_gate_confidence < 1.0 or args.meta_critic_gate_horizon < 1:
        raise ValueError("meta_critic_gate_confidence must be in [0.5, 1) and meta_critic_gate_horizon positive")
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
        meta = MetaTarget(args.meta_hidden, args.lifetime_hidden, args.output_scale, args.head_init_std,
                          args.evidence_odd).to(device)
        kl_coef = torch.tensor(args.meta_kl_coef if args.meta_trust == "kl" else 0.0, device=device)
        clip = (args.meta_clip_low, args.meta_clip_high) if args.meta_trust == "clip" else None
        meta_optimizer = optim.Adam(meta.parameters(), lr=args.meta_learning_rate, eps=1e-8)
        meta_critic = MetaCritic(args.num_iterations, args.meta_critic_hidden, args.meta_critic_gamma,
                                 args.meta_critic_learning_rate, args.meta_critic_steps, args.meta_critic_tau,
                                 args.meta_critic_holdout, args.meta_critic_min_scored,
                                 args.meta_critic_gate_horizon, args.meta_critic_gate_confidence).to(device)
        if args.teacher_load:
            load_teacher(args.teacher_load, meta, meta_optimizer, meta_critic)
        previous_action = torch.zeros(ACTION_FEATURES, device=device)
        critic_optimizer = optim.Adam(critic.parameters(), lr=args.critic_learning_rate, eps=1e-5, fused=True)
        params = {name: p.detach().clone() for name, p in actor.named_parameters()}
        memory = torch.zeros(1, args.lifetime_hidden, device=device)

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
        meta_steps = 0

        for iteration in range(1, args.num_iterations + 1):
            progress = torch.tensor((iteration - 1) / args.num_iterations, device=device)
            critic_optimizer.param_groups[0]["lr"] = (1.0 - (iteration - 1) / args.num_iterations) * \
                args.critic_learning_rate
            bootstraps.reset()
            host_actor.refresh()
            raw_reward_sum = 0.0  # R_k: raw env reward (before VectorRewardNorm) per env step of this rollout
            for step in range(T):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_reward_sum += float(np.sum(raw_reward))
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
                next_values = torch.cat((values[1:], tail_value[None]))
                next_values = torch.where(batch.truncations.bool(), truncation_values, next_values)
                deltas = batch.rewards + args.gamma * (1.0 - batch.terminations) * next_values - values
                alpha_old, beta_old = beta_parameters(logits)
                dim_logp = Beta(alpha_old, beta_old, validate_args=False).log_prob(native) - log_action_scale
                data = {"logits": logits, "native": native, "advantages": adv, "raw_advantages": raw_adv,
                        "deltas": deltas, "values": values, "next_values": next_values, "rewards": batch.rewards,
                        "terminations": batch.terminations, "truncations": batch.truncations,
                        "dim_logp": dim_logp}

            named = {"policy/concentration": (alpha_old + beta_old).mean(),
                     "policy/entropy": (Beta(alpha_old, beta_old, validate_args=False).entropy()
                                        + log_action_scale).sum(-1).mean(),
                     "critic/explained_variance": explained_variance(values.flatten(), returns.flatten())}
            with torch.no_grad():  # the meta-MDP's context c_k, all detached
                level = torch.tensor(raw_reward_sum / (T * E), device=device, dtype=torch.float32)
                context = torch.cat((torch.stack((progress.float(), level, named["policy/entropy"],
                                                  (alpha_old + beta_old).log().mean(),
                                                  named["critic/explained_variance"].nan_to_num(0.0).float())),
                                     previous_action))
                meta_critic.observe(context, level)
                # Pathwise weight on Q_m: gated by the randomized test of its action effect (MetaCritic docstring),
                # in units of the surrogate's typical gain. R^2_val is logged only.
                r2_val, (jitter_slope, jitter_lower) = meta_critic.r2(), meta_critic.jitter_slope()
                beta_eff = meta_critic.beta_eff(args.meta_critic_coef)
                critic_weight = beta_eff * meta_critic.gain_scale
            with timer.span("critic"):
                flat_obs, flat_returns, flat_values = obs.flatten(0, 1), returns.flatten(), values.flatten()
                for _ in range(args.critic_epochs):
                    value_loss = value_loss_fn(critic, flat_obs, flat_returns, flat_values, args.value_clip)
                    critic_optimizer.zero_grad(set_to_none=True)
                    value_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm, foreach=True)
                    critic_optimizer.step()
                    normalize_module(critic.trunk)
                named["critic/value_loss"] = value_loss.detach()

            with timer.span("meta"):
                # Each split: a copy of the student realizes the credit of the other groups and is graded on the
                # held-out group. One teacher forward; its graph is shared by the K backward passes.
                credit, _, info = meta(data, memory, progress)
                old_logp = dim_logp.sum(-1)
                old_native = dim_logp + log_action_scale  # per-dim log-likelihood on the native [0, 1] scale
                groups = torch.randperm(E, device=device).view(args.meta_splits, -1)
                meta_optimizer.zero_grad(set_to_none=True)
                objectives, kls, queries, slopes, gains = [], [], [], [], []
                for k in range(args.meta_splits):
                    held = groups[k]
                    train = torch.cat([groups[j] for j in range(args.meta_splits) if j != k])
                    delta, _ = tangent_step(actor, params, obs[:, train], native[:, train], old_native[:, train],
                                            credit[:, train], args.student_cg_iterations, args.student_damping)
                    trial = scaled_parameters(params, delta, 1.0)  # = realize(...)
                    h_obs, h_native, h_adv = obs[:, held], native[:, held], adv[:, held]
                    objective, alpha, beta = surrogate(actor, trial, h_obs, h_native, old_logp[:, held], h_adv,
                                                       log_action_scale, clip)
                    kl = beta_kl(alpha_old[:, held], beta_old[:, held], alpha, beta).sum(-1).mean()
                    # Q_m's gradient is taken where its data is. Q_m is fit on a_k, the in-sample meta-action of the
                    # full-batch step jittered along a(lambda); the trial's in-sample meta-action on its own training
                    # envs is the same statistic for the un-jittered step on (K - 1) / K of the envs, an estimate of
                    # a0_k, the centre of the data this context will add. The held-out statistic measures how the
                    # step generalizes, a different quantity Q_m never saw. There dQ/da is kept only along the
                    # jitter tangent, the direction the gate certifies, and enters linearly: d loss / d credit =
                    # -w (g . t_hat) t_hat da / dcredit. meta_critic/query_offset logs the query's distance from the
                    # realized a0_k.
                    t_obs, t_alpha, t_beta = obs[:, train], alpha_old[:, train], beta_old[:, train]
                    query = meta_action(t_alpha, t_beta, *beta_parameters(functional_call(actor, trial, (t_obs,))))
                    tangent = jitter_tangent(actor, params, delta, t_obs, t_alpha, t_beta)
                    direction, dq_dlogscale = meta_critic.identified_gradient(context, query.detach(), tangent)
                    loss = objective + kl_coef * kl - critic_weight * (direction * query).sum()
                    if args.meta_ent_coef:
                        entropy = Beta(alpha, beta, validate_args=False).entropy().sum(-1).mean()
                        loss = loss - args.meta_ent_coef * entropy
                    (loss / args.meta_splits).backward(retain_graph=k < args.meta_splits - 1)
                    objectives.append(objective.detach())
                    kls.append(kl.detach())
                    queries.append(query.detach())
                    slopes.append(dq_dlogscale)
                    gains.append((-h_adv.mean() - objective.detach()).abs())  # at r = 1 the surrogate is -E[A]
                grad_norm = torch.stack([p.grad.square().sum() for p in meta.parameters()
                                        if p.grad is not None]).sum().sqrt()
                meta_optimizer.step()
                meta_steps += 1
                heldout_kl = torch.stack(kls).mean()
                query_action = torch.stack(queries).mean(0)
                dq_da = torch.stack([meta_critic.bonus_gradient(context, a) for a in queries]).mean(0)
                meta_critic.update_gain(torch.stack(gains).mean())
                named.update({"meta_critic/r2_val": r2_val, "meta_critic/beta_eff": beta_eff,
                              "meta_critic/jitter_slope": jitter_slope, "meta_critic/jitter_lower": jitter_lower,
                              "meta_critic/gain_scale": meta_critic.gain_scale.clone(),
                              "meta_critic/q_scale": meta_critic.q_scale.clone(),
                              "meta_critic/dq_dlogscale": torch.stack(slopes).mean(),
                              "meta_critic/dq_da_kl": dq_da[0], "meta_critic/dq_da_dentropy": dq_da[1],
                              "meta_critic/dq_da_dlogconc": dq_da[2],
                              "meta/query_kl": query_action[0], "meta/query_dentropy": query_action[1],
                              "meta/query_dlogconc": query_action[2]})
                named.update({"meta/outer_loss": torch.stack(objectives).mean(), "meta/heldout_kl": heldout_kl,
                              "meta/kl_coef": kl_coef.clone(), "meta/grad_norm": grad_norm})
                # PPO-penalty adaptation, on device (the clip trust region keeps kl_coef at 0)
                kl_coef = torch.where(heldout_kl > 1.5 * args.meta_target_kl, kl_coef * 2.0,
                                      torch.where(heldout_kl < args.meta_target_kl / 1.5, kl_coef * 0.5, kl_coef))

            with timer.span("update"):
                with torch.no_grad():
                    credit, memory, info = meta(data, memory, progress, evidence_odd_fraction=True)
                    # Meta-exploration: the real tangent step is scaled by lambda = exp(sigma * eps). Scaling the
                    # step, not the credit, makes the jitter's counterfactuals exact (the solve's offset f(0) - old
                    # does not scale) at one forward each: a0_k at lambda = 1 and am_k at 1 / lambda, for the gate.
                    jitter = args.meta_explore_sigma * torch.randn((), device=device)
                    delta, cg_residual = tangent_step(actor, params, obs, native, old_native, credit,
                                                      args.student_cg_iterations, args.student_damping)
                    alpha_0, beta_0 = beta_parameters(functional_call(actor, scaled_parameters(params, delta, 1.0),
                                                                      (obs,)))
                    unjittered_action = meta_action(alpha_old, beta_old, alpha_0, beta_0)
                    alpha_m, beta_m = beta_parameters(functional_call(
                        actor, scaled_parameters(params, delta, (-jitter).exp()), (obs,)))
                    mirrored_action = meta_action(alpha_old, beta_old, alpha_m, beta_m)
                    params = scaled_parameters(params, delta, jitter.exp())
                    credit = credit * jitter.exp()  # the request the jittered step realizes, to first order
                    for name, parameter in actor.named_parameters():
                        parameter.copy_(params[name])
                    alpha_new, beta_new = beta_parameters(actor(obs))
                    previous_action = meta_action(alpha_old, beta_old, alpha_new, beta_new)
                    action_std = meta_critic.action_moments.std()
                    # The realized step, nonlinear: the per-dim log-ratio the credit asked for vs. what it got.
                    realized = Beta(alpha_new, beta_new, validate_args=False).log_prob(native) - old_native
                    credit_energy = credit.square().sum().clamp_min(1e-30)
                    step_credit = credit.sum(-1).flatten()
                    named.update({
                        "update/kl_old_new": beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1).mean(),
                        "update/realized_fraction": (realized * credit).sum() / credit_energy,
                        "update/residual_ratio": (realized - credit).square().sum() / credit_energy,
                        "update/cg_residual": cg_residual,
                        "rule/log_step": (info["scale"] / args.output_scale).log().reshape(()),
                        "rule/credit_rms": credit.square().mean().sqrt(),
                        "rule/credit_mean": credit.mean(),
                        # does the teacher's credit follow the evidence?
                        "rule/credit_advantage_corr": torch.corrcoef(torch.stack((step_credit, adv.flatten())))[0, 1],
                        "rule/evidence_odd_fraction": info.get("evidence_odd_fraction",
                                                               torch.ones((), device=device)),
                        "rule/memory_rms": memory.square().mean().sqrt(),
                        "meta/explore_jitter": jitter,
                        "meta_action/kl": previous_action[0],
                        "meta_action/dentropy": previous_action[1],
                        "meta_action/dlogconc": previous_action[2],
                        # in units of a's running std: the jitter's spread, and the query's distance from a0_k
                        "meta_action/jitter_offset": ((previous_action - unjittered_action) / action_std).norm(),
                        "meta_critic/query_offset": ((query_action - unjittered_action) / action_std).norm(),
                    })

            with timer.span("meta_critic"):
                fitted = meta_critic.act(previous_action, unjittered_action, mirrored_action)
                if fitted is not None:
                    named.update({"meta_critic/td_loss": fitted[0], "meta_critic/q_mean": fitted[1]})

            logged = gather_metrics(named)
            if any(not np.isfinite(value) for name, value in logged.items() if name != "critic/explained_variance"):
                raise FloatingPointError(f"nonfinite metrics: {logged}")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("meta/meta_steps", meta_steps, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (time.perf_counter() - start_time)), global_step)
            writer.add_scalar("perf/cuda_max_reserved_gib", torch.cuda.max_memory_reserved() / 2**30, global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
        if args.teacher_save:
            save_teacher(args.teacher_save, meta, meta_optimizer, meta_critic)
    finally:
        resources.close()


if __name__ == "__main__":
    main()
