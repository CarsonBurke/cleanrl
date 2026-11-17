# Meta-target v8: v7 with a meta-learned global log-scale on the credit that has its own, faster meta learning rate.
# v7's teacher found the direction (credit-advantage correlation 0.8-0.97 by 1M) but its steps stayed ~10x smaller
# than PPO's (per-update KL ~0.0015 vs ~0.01-0.02). Meta-Adam moves each parameter by about its lr per meta-step
# whatever the gradient's size, so at lr 1e-4 the credit's log-magnitude grew ~1e-3 per meta-step: the ~1.1-1.6
# nats of growth a PPO-sized step needs take more meta-steps than a lifetime has (~490). The step size is one
# scalar with a consistent gradient, the kind of quantity BMG meta-learns; giving it lr 1e-2 lets it cross e^+-5 in
# a lifetime. Adam's m / sqrt(v) still slows it when its gradient's sign is noisy, and the clip-higher held-out
# objective stops paying once the trial's ratios leave the clip range, which bounds it.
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
from torch.func import functional_call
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

    # Actor: distils the rule's targets
    actor_learning_rate: float = 0.0024
    """Adam learning rate of the actor (constant: any schedule is the rule's to learn)"""
    update_epochs: int = 10
    """full-batch Adam steps on KL(target || pi) per rollout, all differentiated by the meta-gradient"""
    max_grad_norm: float = 0.5
    """global gradient-norm clip of each actor step (differentiable)"""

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
    meta_scale_learning_rate: float = 1e-2
    """Adam learning rate of the credit's global log-scale"""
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
    evidence_odd: bool = False
    """make the credit odd in the evidence inputs (advantages, TD errors): no evidence, no update"""
    teacher_load: str = ""
    """load the teacher and its optimizer from this checkpoint (a previous lifetime)"""
    teacher_save: str = ""
    """save the teacher and its optimizer here at the end of the lifetime"""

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
        self.log_scale = nn.Parameter(torch.zeros(()))  # global step size, on its own meta learning rate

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
        scale = self.output_scale * (self.log_scale + self.log_step(memory[0])).exp()
        y = scale * self.out(hidden)[..., 0]
        return y, memory, {"scale": scale}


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


class StudentAdam:
    """Adam with fresh momentum each rollout and a second moment refreshed between rollouts from a credit-independent
    probe. Within an unroll the preconditioner is constant, so the unroll is exactly differentiable in the credit,
    and each rollout's movement is the teacher's alone."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-5, max_norm=0.5):
        self.lr, self.betas, self.eps, self.max_norm = lr, betas, eps, max_norm
        self.v = {name: torch.zeros_like(value) for name, value in params.items()}
        self.count = 0

    def preconditioner(self):
        """1 / (sqrt(v_hat) + eps); needs at least one refresh."""
        assert self.count > 0, "refresh the preconditioner before the first unroll"
        correction = 1.0 - self.betas[1] ** self.count
        return {name: 1.0 / ((v / correction).sqrt() + self.eps) for name, v in self.v.items()}

    def probe(self, actor, params, obs, native, steps):
        """Refresh v with `steps` Adam steps of squared likelihood-regression gradients at params, each under an
        independent random +-1 credit: the gradient scale of a unit credit. Independent draws matter: one draw's
        square is chi-square(1) per coordinate, near zero for a few percent of them, whose 1 / sqrt(v) then blows
        up."""
        leaves = {name: value.detach().requires_grad_() for name, value in params.items()}
        alpha, beta = beta_parameters(functional_call(actor, leaves, (obs,)))
        logp = Beta(alpha, beta, validate_args=False).log_prob(native)
        signs = torch.randint(0, 2, (steps, *native.shape), device=native.device).mul(2).sub(1).to(native.dtype)
        # d/dparams of 2 * mean_i sum_d s_id log pi_d(a_i) for each draw, in one batched backward.
        grads = torch.autograd.grad(logp, list(leaves.values()), grad_outputs=signs * (2.0 / native[..., 0].numel()),
                                    is_grads_batched=True)
        self.refresh([{name: g[k].square() for name, g in zip(leaves, grads)} for k in range(steps)])

    def refresh(self, squares):
        """Fold squared gradients into the second moment, one Adam step each."""
        b2 = self.betas[1]
        for square in squares:
            self.count += 1
            for name in self.v:
                self.v[name] = b2 * self.v[name] + (1.0 - b2) * square[name]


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


def distil(actor, optimizer, params, obs, native, old_logp, credit, epochs, create_graph=True):
    """The student's whole update: `epochs` clipped Adam steps, fresh momentum and the optimizer's current
    preconditioner, on the per-sample likelihood regression mean_i sum_d (log pi_d(a_i) - log pi_old,d(a_i) - y_id)^2.
    Differentiable in the credit when create_graph. Returns the new parameters, per-epoch losses and gradient
    norms."""
    b1 = optimizer.betas[0]
    losses, norms = [], []
    momentum, preconditioner = None, optimizer.preconditioner()
    for k in range(1, epochs + 1):
        if not create_graph:
            params = {name: value.detach().requires_grad_() for name, value in params.items()}
        alpha, beta = beta_parameters(functional_call(actor, params, (obs,)))
        logp = Beta(alpha, beta, validate_args=False).log_prob(native)
        loss = (logp - old_logp - credit).square().sum(-1).mean()
        grads = torch.autograd.grad(loss, list(params.values()), create_graph=create_graph)
        # +1e-30 keeps the backward of the norm finite when every gradient is exactly zero.
        norm = (torch.stack([g.square().sum() for g in grads]).sum() + 1e-30).sqrt()
        coef = (optimizer.max_norm / (norm + 1e-6)).clamp(max=1.0)
        grads = {name: g * coef for name, g in zip(params, grads)}
        momentum = grads if momentum is None else {
            name: b1 * momentum[name] + (1.0 - b1) * grads[name] for name in grads}
        params = normalize_parameters({
            name: value - optimizer.lr * momentum[name] / (1.0 - b1 ** k) * preconditioner[name]
            for name, value in params.items()})
        losses.append(loss.detach())
        norms.append(norm.detach())
    return params, torch.stack(losses), torch.stack(norms)


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.update_epochs, args.critic_epochs) <= 0:
        raise ValueError("environment, rollout and epoch counts must be positive")
    if args.meta_splits < 2 or args.num_envs % args.meta_splits:
        raise ValueError("meta_splits must be at least 2 and divide num_envs")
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
        meta_optimizer = optim.Adam([
            {"params": [p for name, p in meta.named_parameters() if name != "log_scale"]},
            {"params": [meta.log_scale], "lr": args.meta_scale_learning_rate},
        ], lr=args.meta_learning_rate, eps=1e-8)
        if args.teacher_load:
            checkpoint = torch.load(args.teacher_load, map_location=device)
            meta.load_state_dict(checkpoint["meta"])
            meta_optimizer.load_state_dict(checkpoint["meta_optimizer"])
        critic_optimizer = optim.Adam(critic.parameters(), lr=args.critic_learning_rate, eps=1e-5, fused=True)
        params = {name: p.detach().clone() for name, p in actor.named_parameters()}
        actor_optimizer = StudentAdam(params, args.actor_learning_rate, max_norm=args.max_grad_norm)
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
                # Each split: a copy of the student distils the targets of the other groups and is graded on the
                # held-out group. One teacher forward; its graph is shared by the K backward passes.
                # The student's preconditioner for this rollout, from a credit-independent probe at the old policy.
                actor_optimizer.probe(actor, params, obs, native, args.update_epochs)
                credit, _, info = meta(data, memory, progress)
                old_logp = dim_logp.sum(-1)
                old_native = dim_logp + log_action_scale  # per-dim log-likelihood on the native [0, 1] scale
                groups = torch.randperm(E, device=device).view(args.meta_splits, -1)
                meta_optimizer.zero_grad(set_to_none=True)
                objectives, kls = [], []
                for k in range(args.meta_splits):
                    held = groups[k]
                    train = torch.cat([groups[j] for j in range(args.meta_splits) if j != k])
                    leaves = {name: value.detach().requires_grad_() for name, value in params.items()}
                    trial, _, _ = distil(actor, actor_optimizer, leaves, obs[:, train], native[:, train],
                                            old_native[:, train], credit[:, train], args.update_epochs)
                    h_obs, h_native, h_adv = obs[:, held], native[:, held], adv[:, held]
                    objective, alpha, beta = surrogate(actor, trial, h_obs, h_native, old_logp[:, held], h_adv,
                                                       log_action_scale, clip)
                    kl = beta_kl(alpha_old[:, held], beta_old[:, held], alpha, beta).sum(-1).mean()
                    loss = objective + kl_coef * kl
                    if args.meta_ent_coef:
                        entropy = Beta(alpha, beta, validate_args=False).entropy().sum(-1).mean()
                        loss = loss - args.meta_ent_coef * entropy
                    (loss / args.meta_splits).backward(retain_graph=k < args.meta_splits - 1)
                    objectives.append(objective.detach())
                    kls.append(kl.detach())
                grad_norm = torch.stack([p.grad.square().sum() for p in meta.parameters()
                                        if p.grad is not None]).sum().sqrt()
                meta_optimizer.step()
                meta_steps += 1
                heldout_kl = torch.stack(kls).mean()
                named.update({"meta/outer_loss": torch.stack(objectives).mean(), "meta/heldout_kl": heldout_kl,
                              "meta/kl_coef": kl_coef.clone(), "meta/grad_norm": grad_norm})
                # PPO-penalty adaptation, on device (the clip trust region keeps kl_coef at 0)
                kl_coef = torch.where(heldout_kl > 1.5 * args.meta_target_kl, kl_coef * 2.0,
                                      torch.where(heldout_kl < args.meta_target_kl / 1.5, kl_coef * 0.5, kl_coef))

            with timer.span("update"):
                with torch.no_grad():
                    credit, memory, info = meta(data, memory, progress, evidence_odd_fraction=True)
                params, distil_losses, distil_norms = distil(
                    actor, actor_optimizer, params, obs, native, old_native, credit, args.update_epochs,
                    create_graph=False)
                with torch.no_grad():
                    params = {name: value.detach() for name, value in params.items()}
                    for name, parameter in actor.named_parameters():
                        parameter.copy_(params[name])
                    alpha_new, beta_new = beta_parameters(actor(obs))
                    step_credit = credit.sum(-1).flatten()
                    named.update({
                        "update/kl_old_new": beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1).mean(),
                        "update/distil_reduction": distil_losses[0] - distil_losses[-1],
                        "update/grad_norm": distil_norms.mean(),
                        "rule/log_step": (info["scale"] / args.output_scale).log().reshape(()),
                        "rule/log_scale": meta.log_scale.detach().clone(),
                        "rule/credit_rms": credit.square().mean().sqrt(),
                        "rule/credit_mean": credit.mean(),
                        # does the teacher's credit follow the evidence?
                        "rule/credit_advantage_corr": torch.corrcoef(torch.stack((step_credit, adv.flatten())))[0, 1],
                        "rule/evidence_odd_fraction": info.get("evidence_odd_fraction",
                                                               torch.ones((), device=device)),
                        "rule/memory_rms": memory.square().mean().sqrt(),
                    })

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
            os.makedirs(os.path.dirname(os.path.abspath(args.teacher_save)), exist_ok=True)
            torch.save({"meta": meta.state_dict(), "meta_optimizer": meta_optimizer.state_dict()}, args.teacher_save)
    finally:
        resources.close()


if __name__ == "__main__":
    main()
