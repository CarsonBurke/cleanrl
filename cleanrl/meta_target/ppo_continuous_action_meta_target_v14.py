# Meta-target v14: v13 with a better grader. v13 grades the window's student pi_N by -mean(log pi_N A) with A the
# student's own GAE(0.95) advantage, so the grade inherits that critic's bias: a young student's critic is fit to a few
# rollouts of a changing policy, and the meta-gradient trusts its errors exactly. v14 grades with a separate meta-value
# V_m used ONLY for grading: never a teacher input, never used by the student (the student keeps its own critic as
# the rule's evidence). V_m is shared by all students and lifetimes (persistent, never reset) and conditioned on the
# policy: V_m(normalized obs, per-dim Beta mean (2 m - 1) and log concentration of the acting policy at s (detached),
# the student's age fraction). Every update it regresses TD(--meta-value-lambda) targets on all K students' rollouts
# (one compiled full-batch Adam step per epoch, nGPT trunk like the critic's, wider). Grade advantage = the
# --grade-lambda (default 1: Monte-Carlo within the rollout, bootstrapped by V_m only at truncations and the rollout
# end) return minus V_m(s): V_m is only a baseline, so its errors add variance, not bias (beyond the gamma^(T - t)
# weighted bootstrap). The baseline is evaluated before V_m trains on the graded rollout, so it never depends on the
# graded actions. The grade is normalized per student per batch exactly as v13, so only the grader changes.
# Logs V_m's explained variance of the grade returns per student-age bucket.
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
from torch.func import functional_call, grad_and_value, jvp, stack_module_state, vjp, vmap
from torch.utils._pytree import tree_flatten, tree_unflatten
from torch.utils.checkpoint import checkpoint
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
    """K: students sharing the teacher (1 for evaluation)"""
    num_envs: int = 8
    """parallel environments per student (evaluation uses the same)"""
    num_steps: int = 256
    """steps per environment per rollout (evaluation uses the same)"""
    gamma: float = 0.99
    """discount of the advantage and the reward normalizer"""
    gae_lambda: float = 0.95
    """lambda of the advantage the rule reads and the meta-objective uses"""
    lifetime_updates: tuple[int, ...] = (3906, 1953, 977, 488)
    """lifetime budgets in student updates (8M/4M/2M/1M env steps at 8 x 256), sampled with p ~ 1 / budget and
    rounded up to the window; a single 0 means one lifetime = the run"""

    # Actor: realizes the rule's credit and prediction targets by one Gauss-Newton solve per rollout
    student_cg_iterations: int = 10
    """conjugate-gradient iterations of the student's Gauss-Newton solve, all differentiated by the meta-gradient"""
    student_damping: float = 0.0
    """Tikhonov damping of the solve, per sample"""
    student_max_kl: float = 0.03
    """per-update trust region: the solve's step is scaled so its predicted KL(pi_old || pi_new) is at most this"""
    prediction_dim: int = 8
    """m: dimension of the student's teacher-defined prediction y(s) (0 disables)"""
    prediction_weight: float = 1.0
    """weight w of the y residual rows: w (y - yhat)^2 is 2 KL of unit-variance Gaussians, the log-ratio rows' unit"""
    max_grad_norm: float = 0.5
    """per-student global gradient-norm clip of each critic step"""

    # Critic: TD(lambda), grades and feeds the rule
    critic_learning_rate: float = 0.0024
    """Adam learning rate of the critic, annealed over each student's lifetime"""
    critic_epochs: int = 10
    """full-batch critic steps per rollout"""
    value_clip: float = 0.2
    """value-clipping radius of the critic loss"""

    # Rule
    head_init_std: float = 0.005
    """std of the teacher heads' initial weights: initial credits of ~1e-2"""
    output_scale: float = 1.0
    """scale of the teacher's credit"""
    meta_learning_rate: float = 1e-4
    """Adam learning rate of the meta-network"""
    meta_hidden: int = 64
    """width of the per-step meta-network and the number of backward credit channels"""
    lifetime_hidden: int = 128
    """width of the lifetime GRU"""
    meta_inner_steps: int = 20
    """N: student updates differentiated per meta-gradient"""
    meta_clip: bool = False
    """mask the validation PG term where the window ratio rho = pi_N / pi_0 is past DAPO's clip in A's favour"""
    meta_clip_low: float = 0.2
    """clip below: A < 0 samples with rho < 1 - this are masked"""
    meta_clip_high: float = 0.28
    """clip above (clip-higher): A > 0 samples with rho > 1 + this are masked"""
    meta_ent_coef: float = 1e-3
    """entropy bonus on pi_N at the validation states"""
    meta_value_hidden: int = 256
    """width of the meta-value V_m (the grader's baseline)"""
    meta_value_learning_rate: float = 1e-3
    """Adam learning rate of V_m (constant: V_m is persistent)"""
    meta_value_epochs: int = 10
    """full-batch V_m steps per update, on all students' rollouts"""
    meta_value_lambda: float = 0.95
    """lambda of V_m's TD(lambda) regression targets"""
    grade_lambda: float = 1.0
    """lambda of the graded return (1: Monte-Carlo within the rollout, bootstrapped by V_m only at its ends)"""
    meta_output_reg: float = 1e-3
    """DiscoRL's centering regularizer: coef * (batch-mean credit^2 + batch-mean yhat^2), averaged over inner steps"""
    meta_recompute: bool = True
    """recompute each inner solve in a reverse sweep instead of keeping the window's whole graph"""
    evidence_odd: bool = True
    """make the credit (not yhat) odd in the evidence inputs (advantages, TD errors): no evidence, no credit"""
    teacher_checkpoint: str = ""
    """load the teacher (and, when meta-training, its optimizer) from this checkpoint"""
    freeze_teacher: bool = False
    """evaluation: never update the teacher"""
    teacher_save: str = ""
    """latest meta-training checkpoint (default runs/<run>/teacher.pt); versioned copies go next to it"""
    save_every: int = 50
    """meta-steps between versioned teacher checkpoints (<teacher_save stem>_<metastep>.pt)"""

    # Execution
    env_threads: int = 2
    """physics threads"""
    compile: bool = True
    """compile the rollout statistics, critic step and GAE; CUDA-graph the inner step and the meta sweep's segment"""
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


def zero_linear(in_features, out_features):
    layer = nn.Linear(in_features, out_features)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def trunk_features(module, x, scale=8.0):
    """The sepclip trunk: unit residual directions with variance-restored branches (scale = sqrt(width));
    returns scale n(h + b)."""
    h = F.normalize(module.first(x), p=2, dim=-1)
    branch = F.normalize(module.second(scale * h), p=2, dim=-1)
    return scale * F.normalize(h + branch, p=2, dim=-1)


class Student(nn.Module):
    """v9's actor plus a prediction head y(s) on the same features (unnormalized, so it can match any target)."""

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
    """The student's critic (width 64) and, wider, the meta-value."""

    def __init__(self, observation_dim, width=64):
        super().__init__()
        self.first = nn.Sequential(init_situglu_branch(SiTUGLUBranch(observation_dim, width)))
        self.second = nn.Sequential(init_situglu_branch(SiTUGLUBranch(width, width)))
        self.head = nn.Sequential(layer_init(nn.Linear(width, 1), std=1.0))
        self.readout_gain = nn.Parameter(torch.ones(1))
        self.scale = float(np.sqrt(width))

    def forward(self, x):
        return (self.readout_gain * self.head(trunk_features(self, x, self.scale)))[..., 0]


# nGPT matrix axes of both trunks: unit gate/up rows, down columns and head rows (unbatched).
NORMALIZED_AXES = {"first.0.gate.weight": 1, "first.0.up.weight": 1, "first.0.down.weight": 0,
                   "second.0.gate.weight": 1, "second.0.up.weight": 1, "second.0.down.weight": 0,
                   "head.0.weight": 1}


def normalize_parameters(params, batched=False):
    """Functional (differentiable) nGPT renormalization; batched=True for stacked (K, ...) parameters."""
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
    residual run once over all rows, so the per-step NumPy dispatch is independent of K. The output is a permanent
    buffer, overwritten by the next call (copy before reuse). refresh() after every update."""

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
    """Elementwise log Beta(native; alpha, beta), written out so vmap / jvp / double backward see plain ops."""
    return ((alpha - 1.0) * torch.log(native) + (beta - 1.0) * torch.log1p(-native)
            - torch.lgamma(alpha) - torch.lgamma(beta) + torch.lgamma(alpha + beta))


def beta_entropy(alpha, beta):
    total = alpha + beta
    return (torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(total) - (alpha - 1.0) * torch.digamma(alpha)
            - (beta - 1.0) * torch.digamma(beta) + (total - 2.0) * torch.digamma(total))


def beta_kl(alpha_p, beta_p, alpha_q, beta_q):
    """Elementwise KL(Beta(alpha_p, beta_p) || Beta(alpha_q, beta_q)); twice differentiable."""
    sum_p, sum_q = alpha_p + beta_p, alpha_q + beta_q
    return (torch.lgamma(alpha_q) + torch.lgamma(beta_q) - torch.lgamma(sum_q)
            - torch.lgamma(alpha_p) - torch.lgamma(beta_p) + torch.lgamma(sum_p)
            + (alpha_p - alpha_q) * torch.digamma(alpha_p) + (beta_p - beta_q) * torch.digamma(beta_p)
            + (sum_q - sum_p) * torch.digamma(sum_p))


def natural_score(logits, native):
    """Per action dim, the Beta's natural score F^-1 s as (..., D, 2) and its Fisher norm q = s^T F^-1 s."""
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
    return torch.stack((n_alpha, n_beta), -1), s_alpha * n_alpha + s_beta * n_beta


class ReverseScan(torch.autograd.Function):
    """y_t = x_t + a_t y_{t+1}, y_T = 0, over time-major (T, N), on the Triton kernel in both directions."""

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
    """v9's per-step, per-action-dim credit rule over a population, plus per-step prediction targets.

    All rollout tensors are time-major (T, K, E, ...): K students, E envs each; the lifetime memory is (K, H) and
    progress (K,). Equivariant over action dims (shared weights, mean coupling); per-student summaries feed a GRU
    whose state modulates the hidden units and sets the credit's log step size."""

    def __init__(self, hidden, lifetime_hidden, output_scale, head_init_std, prediction_dim, evidence_odd=True):
        super().__init__()
        self.evidence_odd = evidence_odd
        self.output_scale = output_scale
        self.prediction_dim = prediction_dim
        self.embed = nn.Sequential(nn.Linear(STEP_FEATURES + 2 * prediction_dim + DIM_FEATURES, hidden), nn.SiLU(),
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
        if prediction_dim:  # yhat_t from the dim-pooled hidden state: bounded like DiscoRL's simplex targets
            self.predict = nn.Linear(2 * hidden, prediction_dim)
            nn.init.normal_(self.predict.weight, std=head_init_std)
            nn.init.zeros_(self.predict.bias)

    def forward(self, data, memory, progress):
        """Returns credit (T, K, E, D), yhat (T, K, E, m), new memory (K, H), diagnostics. Differentiable in the
        rule's parameters and in data["y"], data["y_next"] (the student's predictions); the rest is data."""
        credit, yhat, new_memory, info = self.trunk(data, memory, progress, 1.0)
        if self.evidence_odd:
            negated = self.trunk(data, memory, progress, -1.0)[0]
            credit = 0.5 * (credit - negated)
        return credit, yhat, new_memory, info

    def trunk(self, data, memory, progress, evidence_sign):
        logits, native, adv = data["logits"], data["native"], data["advantages"]
        dims = native.shape[-1]
        step, q = natural_score(logits, native)
        alpha, beta = beta_parameters(logits)
        total = alpha + beta
        done = torch.maximum(data["terminations"], data["truncations"])
        per_step = torch.cat((torch.stack((evidence_sign * adv, evidence_sign * sign_log(data["raw_advantages"]),
                                           evidence_sign * sign_log(data["deltas"]),
                                           sign_log(data["values"]), sign_log(data["next_values"]),
                                           data["rewards"], done), -1), data["y"], data["y_next"]), -1)
        per_dim = torch.stack((2.0 * native - 1.0, alpha.log(), beta.log(), alpha / total, total.log(),
                               data["dim_logp"].clamp_min(-20.0) / 4.0, sign_log(step[..., 0]),
                               sign_log(step[..., 1]), sign_log(q)), -1)
        x = self.embed(torch.cat((per_step[..., None, :].expand(-1, -1, -1, dims, -1), per_dim), -1))
        x = self.norm(x + self.couple(x.mean(3, keepdim=True)))
        # Backward credit: one filter per channel, cut where an episode ends after step t.
        decay = torch.sigmoid(self.credit_decay(x)) * (1.0 - done)[..., None, None]
        credit = ReverseScan.apply(self.credit_in(x).flatten(1), decay.flatten(1)).view_as(x)
        summary = torch.cat((x.mean((0, 2, 3)), progress[:, None], total.log().mean((0, 2, 3))[:, None],
                             q.mean((0, 2, 3)).log()[:, None]), -1)
        memory = self.cell(summary, memory)
        hidden = self.head(torch.cat((x, credit, x.mean(3, keepdim=True).expand_as(x)), -1))
        hidden = hidden * (1.0 + self.modulate(memory))[None, :, None, None]
        scale = self.output_scale * self.log_step(memory).exp()  # (K, 1)
        y = scale[None, :, None] * self.out(hidden)[..., 0]
        if self.prediction_dim:
            yhat = torch.tanh(self.predict(torch.cat((hidden.mean(3), credit.mean(3)), -1)))
        else:
            yhat = y.new_zeros(y.shape[:-1] + (0,))
        return y, yhat, memory, {"scale": scale[:, 0]}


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
    """K students' Gauss-Newton steps, before renormalization, batched over the leading dim of everything.

    For each student, CGLS from delta = 0 on mean_i ||J_i delta - r_i||^2 + damping ||delta||^2, J the Jacobian of
    f(delta) = residual_outputs(normalize(params + delta)) at 0. The residual r (K, B, D + m) stacks the credit (the
    log-ratio wanted relative to the current policy, which collected the rollout) and sqrt(w) (yhat - y(params)).
    The credit rows are the credit itself, not old + credit - f(0): the two agree in value, but with params
    differentiable the latter would add -J to the step's derivative and cancel the meta-gradient carried by params.
    mask (K,) zeroes a student's residual, hence its step, exactly. Differentiable in credit, yhat and params (the
    meta-gradient sees how a step changes the next solve's Jacobian and predictions).

    Trust region: the solve's own quadratic model predicts the step's KL(pi_old || pi_new) as
    kl_hat = mean_i sum_d (J delta)_id^2 / 2 over the log-likelihood rows: the empirical-Fisher form of
    delta^T F delta / 2 on pi_old's samples (per-dim scores are independent given s, so the per-dim squares add). It is
    in-sample (delta was fit on these samples), so it is a cap on the step the solve sees, not an exact KL; the
    measured KL is logged next to it. J delta = r_0 - r_final is the CG's own residual bookkeeping: free. The whole step (policy and prediction rows alike) is scaled by
    s = min(1, sqrt(max_kl / kl_hat)): differentiable, so a binding cap still passes the meta-gradient through the
    step's direction. Returns delta (a stacked dict) and diagnostics: the relative normal-equation residual, kl_hat
    of the unscaled step and s, all per student."""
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

    def iteration(delta, residual, direction, gamma):
        image = jvp(outputs, (zero,), (direction,))[1]  # J p
        curvature = image.square().sum((1, 2)) / count + damping * direction.square().sum(-1)
        step = gamma / curvature.clamp_min(tiny)
        delta = delta + step[:, None] * direction
        residual = residual - step[:, None, None] * image
        gradient = adjoint(residual) - damping * delta
        new_gamma = gradient.square().sum(-1)
        direction = gradient + (new_gamma / gamma.clamp_min(tiny))[:, None] * direction
        return delta, residual, direction, new_gamma

    dims = credit.shape[-1]
    residual = mask[:, None, None] * torch.cat((credit, prediction_scale * prediction_target - current[..., dims:]), -1)
    delta = torch.zeros_like(zero)
    target = residual
    gradient = adjoint(residual)
    direction, gamma = gradient, gradient.square().sum(-1)
    initial = gamma
    # Differentiated, an iteration's graph is ~1 GB at 4 x 16k samples while its carried state is a few MB: keep only
    # the state and recompute one iteration at a time in the backward (one extra solve forward).
    differentiable = torch.is_grad_enabled() and residual.requires_grad
    for _ in range(iterations):
        if differentiable:
            delta, residual, direction, gamma = checkpoint(iteration, delta, residual, direction, gamma,
                                                           use_reentrant=False, preserve_rng_state=False)
        else:
            delta, residual, direction, gamma = iteration(delta, residual, direction, gamma)
    kl_hat = 0.5 * (target - residual)[..., :dims].square().sum(-1).mean(-1)  # (J delta) = r_0 - r
    # where, not clamp: a tiny nonzero kl_hat would overflow max_kl / kl_hat's derivative to inf, and 0 * inf = NaN
    binding = kl_hat > max_kl
    step_scale = torch.where(binding, (max_kl / torch.where(binding, kl_hat, max_kl)).sqrt(), 1.0)
    delta = step_scale[:, None] * delta
    delta = {name: chunk.reshape((students,) + shape)
             for name, chunk, shape in zip(names, delta.split(sizes, -1), shapes)}
    return delta, {"cg_residual": (gamma / initial.clamp_min(tiny)).sqrt().detach(), "kl_hat": kl_hat.detach(),
                   "step_scale": step_scale.detach()}


def realize(template, params, obs, native, credit, prediction_target, mask, iterations, damping, prediction_scale,
            max_kl):
    """normalize(params + tangent_step(...)) for every student (masked students keep their params exactly), and the
    solve's per-student diagnostics."""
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
    """(T, K, E, ...) -> (K, T * E, ...), always a copy (reshape alone is a view at K = 1, which would alias
    RolloutTransfer's reusable upload buffers inside a stored meta window)."""
    return x.transpose(0, 1).clone(memory_format=torch.contiguous_format).view(
        x.shape[1], x.shape[0] * x.shape[2], *x.shape[3:])


def to_time(x, steps, envs):
    """(K, T * E, ...) -> (T, K, E, ...) (a view)."""
    return x.view(x.shape[0], steps, envs, *x.shape[2:]).transpose(0, 1)


class MetaValue:
    """The grader's persistent, policy-conditioned baseline V_m(obs, policy descriptor at s, age fraction).

    One network shared by every student and lifetime. Inputs are data (detached); outputs feed only the grade
    advantage. Trained by full-batch Adam steps (global-norm clip, nGPT renormalization), compiled at a fixed shape."""

    def __init__(self, args, observation_dim, action_dim, device):
        self.args = args
        self.template = Critic(observation_dim + 2 * action_dim + 1, args.meta_value_hidden).to(device)
        normalize_module(self.template)
        self.params = {n: p.detach().clone() for n, p in self.template.named_parameters()}
        self.exp_avg = {n: torch.zeros_like(p) for n, p in self.params.items()}
        self.exp_avg_sq = {n: torch.zeros_like(p) for n, p in self.params.items()}
        self.steps = torch.zeros((), device=device)
        self.epoch = self._epoch
        if args.compile:
            self.epoch = torch.compile(self._epoch, fullgraph=True, dynamic=False,
                                       options={"triton.cudagraphs": False})

    @staticmethod
    def inputs(obs, logits, progress):
        """(..., obs), (..., 2D) acting-policy logits at those states, (...) age fraction -> V_m's input."""
        alpha, beta = beta_parameters(logits)
        total = alpha + beta
        return torch.cat((obs, 2.0 * alpha / total - 1.0, total.log(), progress[..., None]), -1)

    def __call__(self, inputs):
        return functional_call(self.template, self.params, (inputs,))

    def _epoch(self, params, exp_avg, exp_avg_sq, steps, inputs, targets):
        template = self.template

        def loss_fn(p):
            return 0.5 * (functional_call(template, p, (inputs,)) - targets).square().mean()

        grads, loss = grad_and_value(loss_fn)(params)
        norm = torch.stack([g.square().sum() for g in grads.values()]).sum().sqrt()
        coef = (self.args.max_grad_norm / (norm + 1e-6)).clamp(max=1.0)
        steps = steps + 1.0
        beta1, beta2, eps = 0.9, 0.999, 1e-5
        correction1, correction2 = 1.0 - beta1 ** steps, 1.0 - beta2 ** steps
        new_params, new_m, new_v = {}, {}, {}
        for name, value in params.items():
            g = grads[name] * coef
            new_m[name] = exp_avg[name] + (1.0 - beta1) * (g - exp_avg[name])
            new_v[name] = exp_avg_sq[name] + (1.0 - beta2) * (g.square() - exp_avg_sq[name])
            update = (new_m[name] / correction1) / ((new_v[name] / correction2).sqrt() + eps)
            new_params[name] = value - self.args.meta_value_learning_rate * update
        return normalize_parameters(new_params), new_m, new_v, steps, loss

    def train(self, inputs, targets):
        """meta_value_epochs full-batch steps on (B, in) inputs and (B,) targets; returns the last loss."""
        state = (self.params, self.exp_avg, self.exp_avg_sq, self.steps)
        for _ in range(self.args.meta_value_epochs):
            *state, loss = self.epoch(*state, inputs, targets)
        self.params, self.exp_avg, self.exp_avg_sq, self.steps = state
        return loss

    def state_dict(self):
        return {"params": self.params, "exp_avg": self.exp_avg, "exp_avg_sq": self.exp_avg_sq, "steps": self.steps}

    def load_state_dict(self, state):
        self.params, self.exp_avg, self.exp_avg_sq = (dict(state[key]) for key in ("params", "exp_avg", "exp_avg_sq"))
        self.steps = state["steps"]


def joint_gae(gae_fn, upload, critic, meta_value, lambdas, gamma):
    """The student critic's GAE, the graded return's and V_m's TD(lambda) targets in ONE gae_fn call, columns
    [critic | V_m (grade lambda) | V_m (target lambda)] with per-column lambdas (T, 3 KE). One call per iteration
    matters: the compiled GAE is a CUDA-graph tree, and a second call would free the first call's outputs.
    critic, meta_value: (values (T, KE), truncation values (T, KE), tail values (KE,)). Returns
    ((critic advantages, returns), (grade advantages, grade returns), V_m targets), each (T, KE), views of the call's
    outputs: consume them within the iteration."""
    columns = lambdas.shape[1] // 3
    tile = lambda x: torch.cat((x, x, x), -1)  # noqa: E731
    values, truncation, tail = (torch.cat((c, m, m), -1) for c, m in zip(critic, meta_value))
    advantages, returns = gae_fn(tile(upload.rewards), values, tile(upload.terminations), tile(upload.truncations),
                                 truncation, tail, gamma, lambdas)
    part = lambda x, i: x[:, i * columns:(i + 1) * columns]  # noqa: E731
    return ((part(advantages, 0), part(returns, 0)), (part(advantages, 1), part(returns, 1)), part(returns, 2))


def explained_variance_per_student(predictions, targets):
    """(K, B) -> (K,) 1 - Var(target - prediction) / Var(target)."""
    return 1.0 - (targets - predictions).var(-1) / targets.var(-1).clamp_min(1e-12)


class Population:
    """The K students' stacked state and their batched (vmapped) operations."""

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
        self.memory = torch.zeros(self.K, args.lifetime_hidden, device=device)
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
        """Re-initialize the selected students' actor, critic, critic optimizer and lifetime memory; every other
        student's state is left bit-identical."""
        index = host_to_device(np.asarray(list(students), dtype=np.int64), self.device)
        selected = torch.zeros(self.K, dtype=torch.bool, device=self.device)
        selected[index] = True

        def replace(stacked, fresh=None):  # new tensors: a stored meta window may still reference the old ones
            out = {}
            for name, value in stacked.items():
                out[name] = value.index_copy(0, index, fresh[name] if fresh is not None
                                             else value.new_zeros((len(index),) + value.shape[1:]))
            return out

        actors = stack_module_state([self.fresh_actor() for _ in students])[0]
        critics = stack_module_state([self.fresh_critic() for _ in students])[0]
        self.actor = replace(self.actor, {n: p.detach() for n, p in actors.items()})
        self.critic = replace(self.critic, {n: p.detach() for n, p in critics.items()})
        self.critic_m = replace(self.critic_m)
        self.critic_v = replace(self.critic_v)
        self.critic_steps = torch.where(selected, 0.0, self.critic_steps)
        self.memory = torch.where(selected[:, None], 0.0, self.memory)


def inner_step(population, meta, actor_params, memory, batch, mask, progress):
    """One student update for all K students: read the rollout (with the students' predictions at actor_params),
    emit credit and prediction targets, solve. Differentiable in the teacher, actor_params and memory when grad is
    enabled. Returns (new params, new memory, centering regularizer (K,), diagnostics)."""
    args, T, E, K = population.args, population.T, population.E, population.K
    data = dict(batch["teacher"])
    if population.m:
        _, y_all = population.policy(actor_params, torch.cat((batch["obs"], batch["tail"]), 1))
        y_all = y_all.view(K, T + 1, E, -1).transpose(0, 1)
        data["y"] = y_all[:-1]
        data["y_next"] = y_all[1:] * (1.0 - batch["done"])[..., None]  # s_{t+1} is a reset state at boundaries
    else:
        data["y"] = data["y_next"] = batch["obs"].new_zeros(T, K, E, 0)
    if torch.is_grad_enabled():  # the rule's graph (~2.7 GB at K = 4) is recomputed in the backward
        credit, yhat, new_memory, info = checkpoint(meta, data, memory, progress, use_reentrant=False,
                                                    preserve_rng_state=False)
    else:
        credit, yhat, new_memory, info = meta(data, memory, progress)
    credit = credit * mask[None, :, None, None]
    new_params, solve_info = realize(population.actor_template, actor_params, batch["obs"], batch["native"],
                                     to_student(credit), to_student(yhat), mask, args.student_cg_iterations,
                                     args.student_damping, population.prediction_scale, args.student_max_kl)
    new_memory = torch.where(mask[:, None] > 0, new_memory, memory)
    regularizer = credit.mean((0, 2, 3)).square()
    if population.m:
        regularizer = regularizer + yhat.mean((0, 2, 3)).square()
    return new_params, new_memory, mask * regularizer, {"credit": credit, "yhat": yhat, "y": data["y"],
                                                        "scale": info["scale"], **solve_info}


def meta_objective(population, final_params, start_params, batch, valid):
    """DiscoRL's outer loss at the validation rollout (collected by pi_N), per student:
    -mean(keep * log pi_N stopgrad(A)) - ent H(pi_N), averaged over valid students. keep = 1 unless --meta-clip, then
    DAPO clip-higher on rho = pi_N / pi_0 re-expressed on pi_N's samples (see the header). Returns (loss, per-student
    diagnostics: pg, KL(pi_0 || pi_N) and the fractions of samples past each clip, whether or not it is applied)."""
    args = population.args
    logits, _ = population.policy(final_params, batch["obs"])
    alpha, beta = beta_parameters(logits)
    logp = beta_log_prob(alpha, beta, batch["native"]).sum(-1)
    advantages = batch["grade_advantages"]
    with torch.no_grad():
        alpha_0, beta_0 = beta_parameters(population.policy(start_params, batch["obs"])[0])
        ratio = (logp - beta_log_prob(alpha_0, beta_0, batch["native"]).sum(-1)).exp()
        high = (advantages > 0) & (ratio > 1.0 + args.meta_clip_high)
        low = (advantages < 0) & (ratio < 1.0 - args.meta_clip_low)
        kl = beta_kl(alpha_0, beta_0, alpha, beta).sum(-1).mean(-1)
    weights = (~(high | low)).to(advantages.dtype) * advantages if args.meta_clip else advantages
    pg = -(logp * weights).mean(-1)
    entropy = beta_entropy(alpha, beta).sum(-1).mean(-1)
    per_student = pg - args.meta_ent_coef * entropy
    info = {"pg": pg.detach(), "kl": kl, "clip_high": high.to(kl.dtype).mean(-1),
            "clip_low": low.to(kl.dtype).mean(-1)}
    return (valid * per_student).sum() / valid.sum().clamp_min(1.0), info


def segment_vjp(population, meta, params_in, memory_in, batch, mask, progress, grad_params, grad_memory,
                reg_weight, valid):
    """Recompute one inner step with grad and pull the cotangents of its outputs (params, memory) plus the weighted
    centering regularizer back to the teacher's parameters, params_in and memory_in. Returns (teacher grads, params_in
    grads, memory_in grad), zeros where unused. Shape-static and sync-free: CUDA-graph capturable."""
    leaves = {name: value.detach().requires_grad_() for name, value in params_in.items()}
    memory_leaf = memory_in.detach().requires_grad_()
    teacher = list(meta.parameters())
    names = list(leaves)
    with torch.enable_grad():
        params_out, memory_out, reg, _ = inner_step(population, meta, leaves, memory_leaf, batch, mask, progress)
        outputs = [params_out[n] for n in names] + [memory_out, (valid * reg).sum()]
        inputs = teacher + [leaves[n] for n in names] + [memory_leaf]
        grads = torch.autograd.grad(outputs, inputs, [grad_params[n] for n in names] + [grad_memory, reg_weight],
                                    allow_unused=True)
    grads = [torch.zeros_like(x) if g is None else g for g, x in zip(grads, inputs)]
    count = len(teacher)
    return grads[:count], dict(zip(names, grads[count:count + len(names)])), grads[-1]


def window_meta_gradient(population, meta, window, final_params, batch, valid, segment_fn=None):
    """Accumulate d(outer loss + regularizers)/d(teacher) into meta's .grad for one window.

    Keep-graph mode: final_params carries the window's graph. Recompute mode: segments hold each inner step's
    detached inputs; a reverse sweep re-runs one step at a time (segment_fn, default segment_vjp) and pulls the
    adjoint of its outputs back to its inputs; the window start's params and memory are constants, so the sweep
    stops there."""
    args = population.args
    teacher = list(meta.parameters())
    # DiscoRL: mean over the N inner steps of the squared batch-mean outputs; mean over valid students
    reg_weight = args.meta_output_reg / (valid.sum().clamp_min(1.0) * len(window["segments"]))
    if not args.meta_recompute:
        loss, info = meta_objective(population, final_params, window["start"], batch, valid)
        total = loss + reg_weight * sum((valid * reg).sum() for reg in window["regularizers"])
        total.backward()
        return loss.detach(), info
    if segment_fn is None:
        segment_fn = functools.partial(segment_vjp, population, meta)
    leaves = {name: value.detach().requires_grad_() for name, value in final_params.items()}
    loss, info = meta_objective(population, leaves, window["start"], batch, valid)
    grads = torch.autograd.grad(loss, list(leaves.values()), allow_unused=True)
    grad_params = {n: torch.zeros_like(leaves[n]) if g is None else g for n, g in zip(leaves, grads)}
    grad_memory = torch.zeros_like(population.memory)
    accumulated = [torch.zeros_like(p) for p in teacher]
    for params_in, memory_in, seg_batch, mask, progress in reversed(window["segments"]):
        teacher_grads, grad_params, grad_memory = segment_fn(params_in, memory_in, seg_batch, mask, progress,
                                                             grad_params, grad_memory, reg_weight, valid)
        # before the next replay overwrites a graph's outputs; grad_params / grad_memory need no copy, since a
        # CapturedCall copies its inputs into its own buffers (stream-ordered) before replaying
        torch._foreach_add_(accumulated, teacher_grads)
    for parameter, g in zip(teacher, accumulated):
        parameter.grad = g
    return loss.detach(), info


class CapturedCall:
    """fn captured once as a CUDA graph on static copies of its (pytree) tensor arguments.

    Calls copy the arguments into the static inputs and replay; outputs are the graph's static buffers, overwritten
    by the next call (consume or clone them first). Tensor shapes, dtypes and the pytree structure are fixed at
    capture; parameters fn closes over (the teacher's) are read in place, so in-place optimizer steps are seen."""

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
    """Host-side lifetime schedule, in iterations (one student update each).

    age counts the current lifetime's real updates: a reset sets it to -2 (the expired student's stale rollout,
    then one warmup rollout, both masked), so every lifetime's first real update has age 0 and progress 0, as in
    evaluation. span is the lifetime's number of real updates and progress = age / span. Budgets are drawn with
    p ~ 1 / budget and rounded up to the meta window; a reset lifetime spans budget - 2 updates so its expiry lands
    on a window boundary. The first lifetime is truncated at a stratified-random fraction of its budget (a multiple
    of the window), so the population starts desynchronized with truthful ages."""

    def __init__(self, args, num_iterations, rng):
        self.K, self.window = args.num_students, (1 if args.freeze_teacher else args.meta_inner_steps)
        self.rng = rng
        self.run_length = list(args.lifetime_updates) == [0] or (args.freeze_teacher and args.num_students == 1)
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
    """Host array -> new device tensor without a host sync: a pageable copy blocks until the stream drains, a copy
    from (cached, stream-tracked) pinned memory is queued."""
    return torch.from_numpy(array).pin_memory().to(device, non_blocking=True)


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.student_cg_iterations, args.critic_epochs, args.num_students,
           args.meta_inner_steps) <= 0:
        raise ValueError("environment, rollout, student, iteration and epoch counts must be positive")
    if args.student_damping < 0 or args.prediction_dim < 0 or args.prediction_weight < 0:
        raise ValueError("student_damping, prediction_dim and prediction_weight must be nonnegative")
    if not args.student_max_kl > 0 or not (0 < args.meta_clip_low < 1) or not args.meta_clip_high > 0:
        raise ValueError("student_max_kl and meta_clip_high must be positive, meta_clip_low in (0, 1)")
    if not args.lifetime_updates or any(b < 0 for b in args.lifetime_updates) or (
            0 in args.lifetime_updates and len(args.lifetime_updates) > 1):
        raise ValueError("lifetime_updates: positive budgets, or a single 0 for one lifetime per run")
    window = 1 if args.freeze_teacher else args.meta_inner_steps
    if 0 not in args.lifetime_updates and min(-(-b // window) * window for b in args.lifetime_updates) < 3:
        raise ValueError("lifetime_updates: every budget, rounded up to the window, must be >= 3 (a reset student "
                         "spends two masked iterations before its first update)")
    if not args.cuda:
        raise ValueError("CUDA is required")
    args.batch_size = args.num_students * args.num_envs * args.num_steps
    return args


def main(argv=None):
    """Train; returns (teacher, population) for tests."""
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
    meta_training = not args.freeze_teacher
    horizon = episode_horizon(args.env_id) if args.staggered_starts and KE > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * KE) // args.batch_size
    if args.num_iterations <= 1:
        raise ValueError("total_timesteps must cover phase warmup and two rollouts")
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    teacher_save = args.teacher_save or os.path.join("runs", run_name, "teacher.pt")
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
        meta = MetaTarget(args.meta_hidden, args.lifetime_hidden, args.output_scale, args.head_init_std,
                          args.prediction_dim, args.evidence_odd).to(device)
        meta_optimizer = optim.Adam(meta.parameters(), lr=args.meta_learning_rate, eps=1e-8)
        meta_value = MetaValue(args, observation_dim, action_dim, device) if meta_training else None
        meta_steps = 0
        if args.teacher_checkpoint:
            checkpoint = torch.load(args.teacher_checkpoint, map_location=device)
            meta.load_state_dict(checkpoint["meta"])
            if meta_training:
                meta_optimizer.load_state_dict(checkpoint["meta_optimizer"])
                meta_steps = checkpoint.get("meta_steps", 0)
                if "meta_value" in checkpoint:
                    meta_value.load_state_dict(checkpoint["meta_value"])
                else:
                    print("warning: the teacher checkpoint has no meta_value; the grader's V_m starts fresh")
        if not meta_training:
            meta.requires_grad_(False)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        # per-column lambdas of the one joint GAE call: student critic | graded return | V_m's TD(lambda) target
        gae_lambdas = torch.cat([torch.full((T, KE), lam, device=device) for lam in
                                 (args.gae_lambda, args.grade_lambda, args.meta_value_lambda)], 1)
        lifetimes = Lifetimes(args, args.num_iterations, np.random.default_rng(args.seed + 1))

        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(KE, action_dim, low, high)

        def act(observations):
            native, action = sample_actions(population.host(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((KE,) + space.shape)

        def save_teacher(versioned=False):
            """teacher.pt is always the latest (written atomically: evaluators may read it mid-run); versioned=True
            also keeps <stem>_<metastep>.pt, one point of the meta-learning curve."""
            if not torch.stack([torch.isfinite(p).all() for p in list(meta.parameters()) + (list(meta_value.params.values()) if meta_value is not None else [])]).all():  # one sync: never save NaN
                raise FloatingPointError("nonfinite teacher parameters")
            os.makedirs(os.path.dirname(os.path.abspath(teacher_save)), exist_ok=True)
            state = {"meta": meta.state_dict(), "meta_optimizer": meta_optimizer.state_dict(),
                     "meta_value": meta_value.state_dict(), "meta_steps": meta_steps, "args": vars(args)}
            stem, suffix = os.path.splitext(teacher_save)
            paths = [teacher_save] + ([f"{stem}_{meta_steps}{suffix}"] if versioned else [])
            for path in paths:
                torch.save(state, path + ".tmp")
                os.replace(path + ".tmp", path)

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
        window = None
        keep_graph = meta_training and not args.meta_recompute
        # The no-grad inner step and the recompute sweep's segment are launch-bound (~0.07 s and ~0.35 s eager at
        # any K): replay them as CUDA graphs. Keep-graph mode chains autograd across steps, so it stays eager.
        graphs = args.compile and not keep_graph
        step_graph = segment_graph = None

        def step_no_grad(*step_args):
            with torch.no_grad():
                return inner_step(population, meta, *step_args)

        for iteration in range(args.num_iterations):
            bootstraps.reset()
            mask_np, progress_np = lifetimes.mask(), lifetimes.progress()
            progress_rollout_np = progress_np  # the acting policy's age (progress_np is rebound by a reset)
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
                if meta_training:  # V_m at the rollout's states, its tail and its truncations (before it trains)
                    rollout_progress = host_to_device(progress_rollout_np, device)  # the acting policy's age
                    vm_inputs = MetaValue.inputs(obs, logits, rollout_progress[:, None].expand(K, T * E))
                    vm_values = meta_value(vm_inputs)
                    tail_logits = population.policy(population.actor, tail_obs)[0]
                    vm_tail = meta_value(MetaValue.inputs(tail_obs, tail_logits,
                                                          rollout_progress[:, None].expand(K, E))).reshape(KE)
                    vm_truncation = torch.zeros(T * KE, device=device)
                if slots.numel():
                    owner = (slots % KE) // E
                    index = torch.arange(slots.numel(), device=device)
                    every = population.values(population.critic, final_obs.expand(K, -1, -1))
                    truncation_values.index_copy_(0, slots, every[owner, index])
                    if meta_training:
                        final_logits = population.policy(population.actor, final_obs.expand(K, -1, -1))[0]
                        vm_truncation.index_copy_(0, slots, meta_value(MetaValue.inputs(
                            final_obs, final_logits[owner, index], rollout_progress[owner])))
                truncation_values = truncation_values.view(T, KE)
                values_time = to_time(values, T, E).reshape(T, KE)
                if meta_training:
                    vm_time = to_time(vm_values, T, E).reshape(T, KE)
                    (raw_adv, returns), (grade_adv, grade_returns), vm_targets = joint_gae(
                        gae_fn, upload, (values_time, truncation_values, tail_value),
                        (vm_time, vm_truncation.view(T, KE), vm_tail), gae_lambdas, args.gamma)
                else:
                    raw_adv, returns = gae_fn(upload.rewards, values_time, upload.terminations, upload.truncations,
                                              truncation_values, tail_value, args.gamma, args.gae_lambda)
                next_values = torch.cat((values_time[1:], tail_value[None]))
                next_values = torch.where(upload.truncations.bool(), truncation_values, next_values)
                deltas = upload.rewards + args.gamma * (1.0 - upload.terminations) * next_values - values_time
                split = lambda x: split_envs(x, K, E).clone()  # noqa: E731
                raw_adv_t = split(raw_adv)
                mean, std = raw_adv_t.mean((0, 2), keepdim=True), raw_adv_t.std((0, 2), keepdim=True)
                adv_t = (raw_adv_t - mean) / (std + 1e-8)
                if meta_training:  # the grade: lambda_grade return minus V_m, normalized per student as in v13
                    grade_t = split(grade_adv)
                    grade_t = (grade_t - grade_t.mean((0, 2), keepdim=True)) / (grade_t.std((0, 2), keepdim=True)
                                                                                + 1e-8)
                else:  # evaluation never grades
                    grade_t = adv_t
                alpha_old, beta_old = beta_parameters(logits)
                old_native = beta_log_prob(alpha_old, beta_old, native)
                terminations, truncations = split(upload.terminations), split(upload.truncations)
                batch = {
                    "obs": obs, "tail": tail_obs, "native": native, "old_native": old_native,
                    "grade_advantages": to_student(grade_t), "done": torch.maximum(terminations, truncations),
                    "teacher": {"logits": to_time(logits, T, E), "native": to_time(native, T, E),
                                "advantages": adv_t, "raw_advantages": raw_adv_t, "deltas": split(deltas),
                                "values": to_time(values, T, E), "next_values": split(next_values),
                                "rewards": split(upload.rewards), "terminations": terminations,
                                "truncations": truncations,
                                "dim_logp": to_time(old_native - log_action_scale, T, E)},
                }

            named = {"policy/concentration": (alpha_old + beta_old).mean(),
                     "policy/entropy": (beta_entropy(alpha_old, beta_old) + log_action_scale).sum(-1).mean(),
                     "critic/explained_variance": explained_variance(values.flatten(), to_student(
                         split_envs(returns, K, E)).flatten())}

            boundary = iteration % lifetimes.window == 0
            if meta_training and boundary and window is not None:
                with timer.span("meta"):
                    real = host_to_device(window["real_updates"].astype(np.float32), device)
                    valid = (real > 0).float()
                    meta_optimizer.zero_grad(set_to_none=True)
                    segment_fn = None
                    if graphs:
                        if segment_graph is None:
                            first = window["segments"][-1]
                            example = (*first, {n: torch.zeros_like(p) for n, p in first[0].items()},
                                       torch.zeros_like(first[1]), torch.zeros((), device=device), valid)
                            segment_graph = CapturedCall(functools.partial(segment_vjp, population, meta), *example)
                        segment_fn = segment_graph
                    loss, info = window_meta_gradient(population, meta, window, population.actor, batch, valid,
                                                      segment_fn)
                    grads = [p.grad for p in meta.parameters() if p.grad is not None]
                    grad_norm = torch.stack([g.square().sum() for g in grads]).sum().sqrt()
                    meta_optimizer.step()
                    meta_steps += 1

                    def valid_mean(per_student):
                        return (valid * per_student).sum() / valid.sum().clamp_min(1)

                    named.update({"meta/outer_loss": loss, "meta/pg_loss": valid_mean(info["pg"]),
                                  "meta/window_kl": valid_mean(info["kl"]),
                                  "meta/window_kl_per_update": valid_mean(info["kl"] / real.clamp_min(1)),
                                  "meta/clip_fraction_high": valid_mean(info["clip_high"]),
                                  "meta/clip_fraction_low": valid_mean(info["clip_low"]),
                                  "meta/grad_norm": grad_norm})
                    population.actor = {n: p.detach() for n, p in population.actor.items()}
                    population.memory = population.memory.detach()
                    window = None
                    if meta_steps % args.save_every == 0:
                        save_teacher(versioned=True)

            if boundary:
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
                if meta_training:
                    window = {"start": dict(population.actor), "segments": [], "regularizers": [],
                              "real_updates": np.zeros(K)}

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

            if meta_training:
                with timer.span("meta_value"):
                    # explained variance of the graded returns by the baseline that graded them, per student-age
                    # bucket of the acting policy (rollout-time ages: a stale rollout keeps its old student's)
                    ev = explained_variance_per_student(vm_values, to_student(split_envs(grade_returns, K, E)))
                    buckets = np.minimum((AGE_BUCKETS * progress_rollout_np).astype(np.int64), AGE_BUCKETS - 1)
                    named["meta_value/explained_variance"] = ev.mean()
                    named["meta_value/value_mean"] = vm_values.mean()  # not exempt from the finiteness check
                    occupied = np.unique(buckets)
                    members = host_to_device((buckets[None] == occupied[:, None]).astype(np.float32), device)
                    bucket_ev = (members * ev).sum(1) / members.sum(1)
                    for row, bucket in enumerate(occupied):
                        low_pct, high_pct = 100 * bucket // AGE_BUCKETS, 100 * (bucket + 1) // AGE_BUCKETS
                        named[f"meta_value/explained_variance_age_{low_pct}-{high_pct}pct"] = bucket_ev[row]
                    named["meta_value/loss"] = meta_value.train(vm_inputs.flatten(0, 1),
                                                                to_student(split_envs(vm_targets, K, E)).flatten())

            with timer.span("update"):
                params_in, memory_in = population.actor, population.memory
                step_args = (params_in, memory_in, batch, mask, progress)
                if keep_graph:
                    with torch.enable_grad():
                        new_params, new_memory, regularizer, info = inner_step(population, meta, *step_args)
                elif graphs:
                    if step_graph is None:
                        step_graph = CapturedCall(step_no_grad, *step_args)
                    new_params, new_memory, regularizer, info = step_graph(*step_args)  # static until next replay
                    new_params = {n: p.clone() for n, p in new_params.items()}
                    new_memory = new_memory.clone()
                else:
                    new_params, new_memory, regularizer, info = step_no_grad(*step_args)
                if meta_training:
                    window["segments"].append((params_in if args.meta_recompute else None,
                                               memory_in if args.meta_recompute else None, batch, mask, progress))
                    if keep_graph:  # recompute re-derives it; a graph's static output is overwritten next replay
                        window["regularizers"].append(regularizer)
                    window["real_updates"] += mask_np
                population.actor, population.memory = new_params, new_memory
                with torch.no_grad():  # diagnostics: per-student statistics averaged over the unmasked students
                    weight = mask / mask.sum().clamp_min(1.0)

                    def average(per_student):
                        return (weight * per_student).sum()

                    credit, yhat = info["credit"].detach(), info["yhat"].detach()
                    logits_new, y_new = population.policy({n: p.detach() for n, p in new_params.items()}, obs)
                    alpha_new, beta_new = beta_parameters(logits_new)
                    credit_s = to_student(credit)
                    realized = beta_log_prob(alpha_new, beta_new, native) - old_native
                    credit_energy = credit_s.square().sum((1, 2)).clamp_min(1e-30)
                    step_credit = credit.sum(-1)  # (T, K, E)
                    centered_c = step_credit - step_credit.mean((0, 2), keepdim=True)
                    centered_a = adv_t - adv_t.mean((0, 2), keepdim=True)
                    corr = (centered_c * centered_a).mean((0, 2)) / (
                        centered_c.square().mean((0, 2)).sqrt() * centered_a.square().mean((0, 2)).sqrt() + 1e-12)
                    named.update({
                        "update/kl_old_new": average(beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1)
                                                     .mean(-1)),
                        "update/realized_fraction": average((realized * credit_s).sum((1, 2)) / credit_energy),
                        "update/residual_ratio": average((realized - credit_s).square().sum((1, 2)) / credit_energy),
                        "update/cg_residual": average(info["cg_residual"]),
                        "update/kl_predicted": average(info["kl_hat"] * info["step_scale"].square()),
                        "update/kl_requested": average(info["kl_hat"]),
                        "update/kl_cap_fraction": average((info["step_scale"] < 1.0).float()),
                        "rule/log_step": average((info["scale"].detach() / args.output_scale).log()),
                        "rule/credit_rms": average(credit.square().mean((0, 2, 3))).sqrt(),
                        "rule/credit_mean": average(credit.mean((0, 2, 3))),
                        "rule/credit_advantage_corr": average(corr),
                        "rule/memory_rms": average(new_memory.detach().square().mean(-1)).sqrt(),
                    })
                    if args.prediction_dim:
                        y_before = to_student(info["y"].detach())
                        yhat_s = to_student(yhat)
                        step_y, wanted_y = y_new - y_before, yhat_s - y_before
                        named.update({
                            "prediction/y_rms": average(y_before.square().mean((1, 2))).sqrt(),
                            "prediction/yhat_rms": average(yhat_s.square().mean((1, 2))).sqrt(),
                            "prediction/yhat_mean": average(yhat_s.mean((1, 2))),
                            "prediction/fit_ratio": average((y_new - yhat_s).square().sum((1, 2))
                                                            / wanted_y.square().sum((1, 2)).clamp_min(1e-30)),
                            # cosine between the y step taken and the one asked for
                            "prediction/step_cosine": average((step_y * wanted_y).sum((1, 2)) / (
                                step_y.square().sum((1, 2)) * wanted_y.square().sum((1, 2))).sqrt().clamp_min(1e-30)),
                        })
            lifetimes.advance()

            with timer.span("refresh"):
                population.refresh_hosts()
            logged = gather_metrics(named)
            if any(not np.isfinite(value) for name, value in logged.items() if "explained_variance" not in name):
                raise FloatingPointError(f"nonfinite metrics: {logged}")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("meta/meta_steps", meta_steps, global_step)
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
        if meta_training:
            save_teacher(versioned=True)
    finally:
        resources.close()
    return meta, population


if __name__ == "__main__":
    main()
