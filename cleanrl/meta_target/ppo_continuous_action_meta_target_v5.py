# Meta-target v5: pure meta-learning graded on held-out environments of the same rollout. The teacher reads the
# rollout and emits per-step target Betas; the student distils them (reverse KL, Bregman form, 10 full-batch Adam
# steps); no PPO surrogate, no built-in rule. v3/v4 graded each update once, on the next rollout. v5 grades every
# rollout --meta-splits times: the envs are split into groups, a copy of the student distils the targets of all but
# one group, and the update is scored on the held-out group's data. The data come from the same policy at the same
# moment, so each score is a cross-environment generalization test of the update, K per rollout, with no extra env
# steps. The real update then distils all envs toward the meta-stepped teacher, with no graph.
# Meta-objectives (the student never sees them):
#   --meta-objective pg:  held-out importance-weighted advantage, -E[A pi_new / pi_old]
#   --meta-objective bmg: match KL(target || pi_new) to a bootstrap target: one Adam step of -E[A ratio] from the
#                         stop-gradient new student (its own second moments), no rule continuation (v3/v4's L = 1
#                         continuation fed back into common-mode sharpening)
# The held-out data come from the old policy, so the importance-weighted objective keeps improving as an aligned step
# grows, as PPO's surrogate does. Its trust region (--meta-trust) is PPO's answer, applied to the meta-objective:
#   kl:   + c KL(pi_old || pi_new) on the held-out envs, c adapted toward --meta-target-kl (PPO-penalty)
#   clip: the clip-higher ratio (DAPO): min(r A, clip(r, 1 - eps_low, 1 + eps_high) A)
# It defines a good update; it is not a rule in the teacher's output.
# --head free (default): the output is a free shift of (alpha, beta). --head basis (ablation): the output is
# coefficients on per-dim directions (unit alpha/beta, normalized score, normalized natural score), so
# products of inputs with directions are one layer deep; the coefficients are still free functions of everything.
# Hypothesis: K held-out grades per rollout let the teacher learn advantage-aligned updates within one lifetime.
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
    """std of the teacher head's initial weights: initial target shifts of ~1e-2, at noise level for the student"""
    output_scale: float = 1.0
    """scale of the teacher's natural-parameter shift (a parameterization, like an output std)"""
    meta_learning_rate: float = 1e-4
    """Adam learning rate of the meta-network"""
    meta_hidden: int = 64
    """width of the per-step meta-network and the number of backward credit channels"""
    lifetime_hidden: int = 128
    """width of the lifetime GRU"""
    meta_objective: Literal["pg", "bmg"] = "pg"
    """how the teacher is graded on held-out envs: importance-weighted advantage, or a bootstrapped matching target"""
    meta_splits: int = 4
    """held-out env groups per rollout, one meta-gradient term each (num_envs must divide evenly)"""
    meta_trust: Literal["kl", "clip"] = "kl"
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
    head: Literal["free", "basis"] = "free"
    """teacher output: a free (alpha, beta) shift, or coefficients on score / natural-score / unit directions"""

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

    def __init__(self, hidden, lifetime_hidden, output_scale, head_init_std, head="free"):
        super().__init__()
        self.basis = head == "basis"
        self.output_scale = output_scale
        self.embed = nn.Sequential(nn.Linear(STEP_FEATURES + DIM_FEATURES, hidden), nn.SiLU(),
                                   nn.Linear(hidden, hidden))
        self.couple = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.credit_in = nn.Linear(hidden, hidden)
        self.credit_decay = nn.Linear(hidden, hidden)
        nn.init.constant_(self.credit_decay.bias, 3.0)  # start as long-horizon filters (decay ~0.95)
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.SiLU())
        # the (alpha, beta) shift, or coefficients on the unit, score and natural-score directions
        self.out = nn.Linear(hidden, 4 if self.basis else 2)
        nn.init.normal_(self.out.weight, std=head_init_std)
        nn.init.zeros_(self.out.bias)
        self.cell = nn.GRUCell(hidden + LIFETIME_FEATURES, lifetime_hidden)
        self.modulate = zero_linear(lifetime_hidden, hidden)
        self.log_step = zero_linear(lifetime_hidden, 1)

    def forward(self, data, memory, progress):
        """data: time-major (T, E, ...) rollout tensors; memory (1, H). Returns the target (alpha, beta), each (T, E, D),
        the new memory and diagnostics. Everything is differentiable in the rule's parameters; the data is not."""
        logits, native, adv = data["logits"], data["native"], data["advantages"]
        steps, envs, dims = native.shape
        step, q, fisher = natural_score(logits, native)
        alpha, beta = beta_parameters(logits)
        total = alpha + beta
        done = torch.maximum(data["terminations"], data["truncations"])
        per_step = torch.stack((adv, sign_log(data["raw_advantages"]), sign_log(data["deltas"]),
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
        # Additive in the natural parameters; the Bregman loss needs no valid Beta at the target.
        f_aa, f_bb, f_ab = fisher
        coefficients = scale * self.out(hidden)
        if self.basis:
            score = torch.stack((f_aa * step[..., 0] + f_ab * step[..., 1], f_ab * step[..., 0] + f_bb * step[..., 1]), -1)
            norm = torch.sqrt(1.0 + q)[..., None]
            move = (coefficients[..., :2] + coefficients[..., 2:3] * score / norm
                    + coefficients[..., 3:4] * step / norm)
        else:
            move = coefficients
        quadratic = 0.5 * (f_aa * move[..., 0].square() + f_bb * move[..., 1].square()
                           + 2.0 * f_ab * move[..., 0] * move[..., 1])
        info = {"scale": scale, "move": move, "target_kl": quadratic.sum(-1).mean()}
        return (alpha + move[..., 0], beta + move[..., 1]), memory, info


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


class DifferentiableAdam:
    """Adam over a parameter dict whose step is differentiable in the gradients; the second moment is detached
    (DiscoRL's stop-gradient denominator). Moments persist across rollouts as constants."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-5, max_norm=0.5):
        self.lr, self.betas, self.eps, self.max_norm = lr, betas, eps, max_norm
        self.m = {name: torch.zeros_like(value) for name, value in params.items()}
        self.v = {name: torch.zeros_like(value) for name, value in params.items()}
        self.count = 0

    def step(self, params, grads, fresh_moment=False):
        """One clipped Adam step. fresh_moment: use this gradient alone as the first moment (keeping the second
        moment's noise scale), so the step points along this gradient rather than along accumulated momentum."""
        b1, b2 = self.betas
        self.count += 1
        # +1e-30 keeps the backward of the norm finite when every gradient is exactly zero.
        norm = (torch.stack([g.square().sum() for g in grads.values()]).sum() + 1e-30).sqrt()
        coef = (self.max_norm / (norm + 1e-6)).clamp(max=1.0)
        new, m_next = {}, {}
        for name, value in params.items():
            g = grads[name] * coef
            m = g if fresh_moment else b1 * self.m[name] + (1.0 - b1) * g
            self.v[name] = b2 * self.v[name] + (1.0 - b2) * g.detach().square()
            m_next[name] = m
            v_hat = self.v[name] / (1.0 - b2 ** self.count)
            m_hat = m if fresh_moment else m / (1.0 - b1 ** self.count)
            new[name] = value - self.lr * m_hat / (v_hat.sqrt() + self.eps)
        self.m = m_next
        return new, norm

    def detach(self):
        self.m = {name: m.detach() for name, m in self.m.items()}

    def clone(self):
        """A detached copy of the moments and step count, for computing a bootstrapped target off the books."""
        copy = DifferentiableAdam.__new__(DifferentiableAdam)
        copy.lr, copy.betas, copy.eps, copy.max_norm, copy.count = self.lr, self.betas, self.eps, self.max_norm, self.count
        copy.m = {name: m.detach().clone() for name, m in self.m.items()}
        copy.v = {name: v.detach().clone() for name, v in self.v.items()}
        return copy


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


def bootstrap_target(actor, pg_optimizer, params, obs, native, old_logp, adv, log_action_scale, clip=None):
    """BMG target (no graph): one step of the student's Adam rule on the held-out -E[A ratio] from the stop-gradient
    new student, with a fresh first moment and the second moments of past PG gradients (`pg_optimizer`)."""
    leaves = {name: value.detach().requires_grad_() for name, value in params.items()}
    loss, _, _ = surrogate(actor, leaves, obs, native, old_logp, adv, log_action_scale, clip)
    grads = torch.autograd.grad(loss, list(leaves.values()))
    stepped, _ = pg_optimizer.step(leaves, dict(zip(leaves, grads)), fresh_moment=True)
    with torch.no_grad():
        return beta_parameters(functional_call(actor, normalize_parameters(stepped), (obs,)))


def bregman_distillation(alpha, beta, alpha_hat, beta_hat):
    """Elementwise KL(Beta(alpha, beta) || Beta(alpha_hat, beta_hat)) up to a term constant in (alpha, beta): the
    Bregman divergence of the Beta log-partition A, (lambda - lambda_hat) . grad A(lambda) - A(lambda). Its gradient
    in (alpha, beta) is F (lambda - lambda_hat) and it is defined for any target, valid Beta or not."""
    total = alpha + beta
    mean_alpha = torch.digamma(alpha) - torch.digamma(total)
    mean_beta = torch.digamma(beta) - torch.digamma(total)
    log_partition = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(total)
    return (alpha - alpha_hat) * mean_alpha + (beta - beta_hat) * mean_beta - log_partition


def distil(actor, optimizer, params, obs, target, epochs, create_graph=True):
    """The agent's whole update: `epochs` full-batch Adam steps on mean KL(pi || target) (Bregman form),
    differentiable in the targets. Returns the new parameters (a graph) and the per-epoch distillation losses
    (offset by a target-only constant: only their decrease is meaningful) and gradient norms."""
    alpha_hat, beta_hat = target
    losses, norms = [], []
    for _ in range(epochs):
        if not create_graph:
            params = {name: value.detach().requires_grad_() for name, value in params.items()}
        alpha, beta = beta_parameters(functional_call(actor, params, (obs,)))
        loss = bregman_distillation(alpha, beta, alpha_hat, beta_hat).sum(-1).mean()
        grads = torch.autograd.grad(loss, list(params.values()), create_graph=create_graph)
        params, norm = optimizer.step(params, dict(zip(params, grads)))
        params = normalize_parameters(params)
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
                          args.head).to(device)
        kl_coef = torch.tensor(args.meta_kl_coef if args.meta_trust == "kl" else 0.0, device=device)
        clip = (args.meta_clip_low, args.meta_clip_high) if args.meta_trust == "clip" else None
        meta_optimizer = optim.Adam(meta.parameters(), lr=args.meta_learning_rate, eps=1e-8)
        critic_optimizer = optim.Adam(critic.parameters(), lr=args.critic_learning_rate, eps=1e-5, fused=True)
        params = {name: p.detach().clone() for name, p in actor.named_parameters()}
        actor_optimizer = DifferentiableAdam(params, args.actor_learning_rate, max_norm=args.max_grad_norm)
        pg_optimizer = DifferentiableAdam(params, args.actor_learning_rate, max_norm=args.max_grad_norm)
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
                target, _, info = meta(data, memory, progress)
                old_logp = dim_logp.sum(-1)
                groups = torch.randperm(E, device=device).view(args.meta_splits, -1)
                meta_optimizer.zero_grad(set_to_none=True)
                objectives, kls, distances = [], [], []
                for k in range(args.meta_splits):
                    held = groups[k]
                    train = torch.cat([groups[j] for j in range(args.meta_splits) if j != k])
                    leaves = {name: value.detach().requires_grad_() for name, value in params.items()}
                    trial, _, _ = distil(actor, actor_optimizer.clone(), leaves, obs[:, train],
                                         (target[0][:, train], target[1][:, train]), args.update_epochs)
                    h_obs, h_native, h_adv = obs[:, held], native[:, held], adv[:, held]
                    objective, alpha, beta = surrogate(actor, trial, h_obs, h_native, old_logp[:, held], h_adv,
                                                       log_action_scale, clip)
                    kl = beta_kl(alpha_old[:, held], beta_old[:, held], alpha, beta).sum(-1).mean()
                    loss = kl_coef * kl
                    if args.meta_objective == "pg":
                        loss = loss + objective
                    else:
                        target_alpha, target_beta = bootstrap_target(actor, pg_optimizer, trial, h_obs, h_native,
                                                                     old_logp[:, held], h_adv, log_action_scale, clip)
                        distance = beta_kl(target_alpha, target_beta, alpha, beta).sum(-1).mean()
                        loss = loss + distance
                        distances.append(distance.detach())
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
                if distances:
                    named["meta/bmg_distance"] = torch.stack(distances).mean()
                # PPO-penalty adaptation, on device (the clip trust region keeps kl_coef at 0)
                kl_coef = torch.where(heldout_kl > 1.5 * args.meta_target_kl, kl_coef * 2.0,
                                      torch.where(heldout_kl < args.meta_target_kl / 1.5, kl_coef * 0.5, kl_coef))

            with timer.span("update"):
                with torch.no_grad():
                    target, memory, info = meta(data, memory, progress)
                params, distil_losses, distil_norms = distil(actor, actor_optimizer, params, obs, target,
                                                             args.update_epochs, create_graph=False)
                with torch.no_grad():
                    params = {name: value.detach() for name, value in params.items()}
                    for name, parameter in actor.named_parameters():
                        parameter.copy_(params[name])
                    alpha_new, beta_new = beta_parameters(actor(obs))
                    named.update({
                        "target/kl_quadratic": info["target_kl"],
                        "target/alpha_beta_min": torch.minimum(*target).min(),
                        "update/kl_old_new": beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1).mean(),
                        "update/distil_reduction": distil_losses[0] - distil_losses[-1],
                        "update/grad_norm": distil_norms.mean(),
                        "rule/log_step": (info["scale"] / args.output_scale).log().reshape(()),
                        "rule/move_rms": info["move"].square().mean().sqrt(),
                        # does the teacher's shift point along advantage-weighted natural scores?
                        "rule/move_natural_pg_cosine": F.cosine_similarity(
                            info["move"].flatten(),
                            (adv[..., None, None] * natural_score(logits, native)[0]).flatten(), dim=0),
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
    finally:
        resources.close()


if __name__ == "__main__":
    main()
