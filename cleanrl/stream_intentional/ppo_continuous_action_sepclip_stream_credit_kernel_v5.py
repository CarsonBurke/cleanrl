# SepClip Stream Credit Kernel v5: per-neuron credit kernels learned online, replacing the actor's exponential trace.
# Evidence (benchmarks/credit_kernel_v1, frozen 3.4M v3 checkpoint, cross-fitted): lag 0 of delta x score points against the
# gamma-discounted policy gradient (-115%), lags 2-5 carry +240%, and the lambda=0.8 kernel is orthogonal to it (cos -0.03).
# Yet longer exponential traces trained worse (v4, 3M). An exponential can't put less weight on lag 0 than on lag 3. A frozen critic
# also isn't the live one, which moves half of each TD error per step. So each neuron measures its own kernel under the live learner.
# Rule: the actor's trace is sum_m w_u[m] B_m, over a basis of filters of its score history: B0 = the current score; B1..B3 =
# exponentials of past scores (lag >= 1) at decays 0.5, gamma lambda, 0.94. Prior w = (1, 0, gamma lambda, 0) is v3's trace exactly.
# Each unit u (a neuron and the weights into it) learns w_u = S_u^-1 h_u, the matched filter that maximizes the expected improvement
# per unit noise of its preconditioned update. h_u[m] = <E[delta B_m], G>_u cross-fitted across alternating episodes. G = E[(r - rbar)
# e_gamma] is the critic-free discounted policy gradient (lambda = 1 trace of the score against centered reward). S_u[m, n] =
# E[delta^2 <B_m, B_n / rms>]_u. Everything is local to the neuron's score history plus broadcast scalars: a three-factor rule.
# The step is scale-invariant in the trace, so w's overall scale is irrelevant; across units it allocates step to high-SNR neurons.
# Hypothesis: delivering the kernel the live learner actually has beats any shared exponential, and units will differ.
import math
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
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

UNIT_EPS = 1e-12  # F.normalize's default, whose autograd the hand VJP reproduces on both sides of it.
NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))
LABELS = ("critic", "actor")
SOURCE_COMMIT = "e86e26fd8613ac212e9a52c3fed8a01d0a31f685"
# Source defaults: intentional_ac.py l57-63, l163-168; optimizer.py l21-22, l90, l122, l75. Not flags, by design.
GAMMA = 0.99
ENTROPY_TAU = 0.01
RMS_BETA = 0.999
RMS_EPS = 1e-8
STEP_FLOOR = 1e-8
CLIP_MULT = 20.0
CLIP_BETA = 0.9998
NORM_BETA = 0.9998
NORM_FLOOR = 1e-12
SIGMA_FORM = "algorithm_ema_not_literal_eq11"
OBS_NORM_STATE = ("means", "variances", "counts")
REWARD_NORM_STATE = ("returns", "means", "variances", "counts")
CHECKPOINT_KEYS = frozenset(("actor", "critic", "optimizer", "sigma_form", "source_commit", "obs_norm", "reward_norm",
                             "global_step", "args", "midstream", "training_wall_s"))
GAMMA_LAMBDA_PRIOR = GAMMA * 0.8
BASIS_DECAYS = (0.5, GAMMA_LAMBDA_PRIOR, 0.94)  # past-score exponentials; B0 is the current score
NUM_BASES = 1 + len(BASIS_DECAYS)
# Columns of the per-step metric ring written inside the step graph; raw y follows them.
PER_HEAD = ("step", "step_literal_eq11", "trace_l1", "update_l1", "processed_delta", "sigma_hat", "grad_energy",
            "trace_energy", "delta_rms", "delta_clipped")
RING_COLUMNS = ("delta", "reward", "value", "delta_abs_ema", *(f"{name}_{label}" for label in LABELS for name in PER_HEAD))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """CUDA is required; the flag exists to fail loudly when disabled"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    num_envs: int = 1
    """fixed at one: the rule is defined on one stream"""
    eta_actor: float = 0.05
    """intended log-prob change scale (source default)"""
    eta_value: float = 0.5
    """intended fraction of the TD error (source default)"""
    concentration_k: float = 4.0
    """k in alpha = 1 + k softplus(y_a), beta = 1 + k softplus(y_b); larger is quieter"""
    trace_lambda_critic: float = 0.8
    """critic eligibility-trace lambda; the critic keeps v3's exponential trace"""
    kernel_mode: str = "learned"
    """learned: per-unit matched filter; fixed: every unit uses kernel_weights"""
    kernel_weights: tuple[float, float, float, float] = (1.0, 0.0, GAMMA_LAMBDA_PRIOR, 0.0)
    """basis weights for fixed mode and the learned mode's prior; the default reproduces v3's trace"""
    kernel_warmup_steps: int = 262144
    """steps on the prior before the learned filter takes over"""
    kernel_ema_log2: int = 18
    """statistics are EMAs with rate 2^-kernel_ema_log2"""
    kernel_ridge: float = 1e-3
    """ridge on S_u, relative to its mean diagonal"""

    # Execution controls
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync for other continuous environments"""
    env_threads: int = 2
    """maximum physics threads per run; one env makes one effective"""
    compile: bool = True
    """compile the step"""
    compile_mode: str = "reduce-overhead"
    """reduce-overhead: one captured CUDA graph per step; default: Inductor without capture"""
    wall_limit_s: float | None = None
    """save the checkpoint, close logs and exit 0 once this many seconds have passed since the process entered main, compile included"""
    resume_from: str | None = None
    """a v5 final_state.pt with the same rule settings (exact continuation); anything else is refused"""
    log_interval_steps: int = 16384
    """environment steps between metric logs; also the length of the on-device metric ring"""


def validate_args(args):
    if args.num_envs != 1:
        raise ValueError("this rule runs one environment")
    if args.compile_mode not in ("reduce-overhead", "default"):
        raise ValueError(f"unknown compile mode: {args.compile_mode!r}")
    if args.log_interval_steps <= 0:
        raise ValueError("log_interval_steps must be positive")
    if args.eta_actor <= 0.0 or args.eta_value <= 0.0:
        raise ValueError("eta must be positive")
    if not 0.0 < args.trace_lambda_critic < 1.0:
        raise ValueError("trace_lambda_critic must be in (0, 1)")
    if args.kernel_mode not in ("learned", "fixed"):
        raise ValueError(f"unknown kernel mode: {args.kernel_mode!r}")
    if len(args.kernel_weights) != NUM_BASES or not any(w != 0.0 for w in args.kernel_weights):
        raise ValueError("kernel_weights needs one nonzero-somewhere weight per basis")
    if args.kernel_warmup_steps < 0 or not 4 <= args.kernel_ema_log2 <= 30 or args.kernel_ridge < 0.0:
        raise ValueError("invalid kernel statistics settings")
    if not 0.0 < args.concentration_k < math.inf:
        raise ValueError("concentration_k must be positive and finite")
    if not args.cuda:
        raise ValueError("the stream trainer requires CUDA")
    return args


def make_training_env(args, run_name):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(args.env_id, args.num_envs, backend=backend,
                                  num_threads=min(args.env_threads, args.num_envs), run_name=run_name)


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def situ_glu_partials(gate, up):
    """SiTU-GLU and its partials in its two arguments, including the sech^2 of both caps."""
    tanh_gate, tanh_up = torch.tanh(gate / 4.0), torch.tanh(up / 25.0)
    capped_gate, capped_up, sigma = 4.0 * tanh_gate, 25.0 * tanh_up, torch.sigmoid(gate)
    gated = capped_gate * sigma
    d_gated = (1.0 - tanh_gate.square()) * sigma + capped_gate * sigma * (1.0 - sigma)
    return gated * capped_up, d_gated * capped_up, gated * (1.0 - tanh_up.square())


def branch_forward(branch, x, prefix, tape):
    """Forward through one SiTU-GLU branch, keeping what its VJP needs; returns the unit output."""
    phi, phi_g, phi_u = situ_glu_partials(branch.gate(x), branch.up(x))
    s = branch.down(phi)
    norm = s.norm(2, -1, keepdim=True).clamp_min(UNIT_EPS)
    unit = s / norm
    tape.update({f"{prefix}_in": x, f"{prefix}_phi": phi, f"{prefix}_phi_g": phi_g, f"{prefix}_phi_u": phi_u,
                 f"{prefix}_unit": unit, f"{prefix}_norm": norm})
    return unit


def unit_vjp(unit, norm, p):
    """Cotangent through x -> x / max(|x|, eps), matching autograd of F.normalize on both sides of eps."""
    return (p - (norm > UNIT_EPS) * unit * (unit * p).sum(-1, keepdim=True)) / norm


def branch_vjp(branch, tape, prefix, p_unit):
    """Gate, up and down cotangents of one branch, and the cotangent on its input."""
    x, phi = tape[f"{prefix}_in"], tape[f"{prefix}_phi"]
    p_s = unit_vjp(tape[f"{prefix}_unit"], tape[f"{prefix}_norm"], p_unit)
    r = p_s @ branch.down.weight
    r_g, r_u = r * tape[f"{prefix}_phi_g"], r * tape[f"{prefix}_phi_u"]
    return (r_g.T @ x, r_u.T @ x, p_s.T @ phi), r_g @ branch.gate.weight + r_u @ branch.up.weight


class ResidualMLP(nn.Module):
    """S0's network with history off: unit residual directions, variance-restored branches and readouts."""

    def __init__(self, observation_dim, output_dim, output_std):
        super().__init__()

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def blocks(self):
        """(name, parameter, retraction axis) in the order every gradient tuple uses."""
        first, second = self.first[0], self.second[0]
        return [("first.0.gate.weight", first.gate.weight, "row"), ("first.0.up.weight", first.up.weight, "row"),
                ("first.0.down.weight", first.down.weight, "column"),
                ("second.0.gate.weight", second.gate.weight, "row"), ("second.0.up.weight", second.up.weight, "row"),
                ("second.0.down.weight", second.down.weight, "column"),
                ("head.0.weight", self.head[0].weight, "row"), ("head.0.bias", self.head[0].bias, None),
                ("readout_gain", self.readout_gain, None)]

    def tape(self, x):
        """One forward, as a dict of everything the VJP needs; the output is `y`."""
        tape = {}
        h = branch_forward(self.first[0], x, "first", tape)
        b = branch_forward(self.second[0], 8.0 * h, "second", tape)
        direction = h + b
        direction_norm = direction.norm(2, -1, keepdim=True).clamp_min(UNIT_EPS)
        unit = direction / direction_norm
        base = self.head[0](8.0 * unit)
        y = self.readout_gain * base
        tape.update(direction_unit=unit, direction_norm=direction_norm, base=base, y=y)
        return tape

    def vjp(self, tape, q):
        """d(q^T y)/dparameters from a tape, in `blocks()` order. Pinned to autograd by tests."""
        gain, head = self.readout_gain, self.head[0].weight
        scaled = q * gain
        p_direction = unit_vjp(tape["direction_unit"], tape["direction_norm"], 8.0 * (scaled @ head))
        d_second, p_second_in = branch_vjp(self.second[0], tape, "second", p_direction)
        d_first, _ = branch_vjp(self.first[0], tape, "first", p_direction + 8.0 * p_second_in)
        return (*d_first, *d_second, scaled.T @ (8.0 * tape["direction_unit"]), scaled.sum(0), (q * tape["base"]).sum(0))

    @torch.no_grad()
    def retract(self):
        """Unit-L2 matrices: gate and up rows, down columns, head rows. V4's rule and order."""
        for stage in (self.first, self.second):
            branch = stage[0]
            for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
        weight = self.head[0].weight
        weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))


class Agent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("the Beta head requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("the Beta head requires finite, strictly ordered action bounds")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        observation_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        if not torch.isfinite(self.action_scale).all() or not (self.action_scale > 0).all():
            raise ValueError("action bounds must have a finite positive FP32 range")
        self.register_buffer("log_action_scale", self.action_scale.log())
        self.critic = ResidualMLP(observation_dim, 1, output_std=1.0)
        self.actor = ResidualMLP(observation_dim, 2 * self.action_dim, output_std=0.01)

    @torch.no_grad()
    def normalize_matrices(self):
        self.actor.retract()
        self.critic.retract()


def digamma_shifted(x):
    """psi(x) for x >= 1 by recurrence to x + 6, then the asymptotic series; no special-function kernel."""
    shift = 1.0 / x + 1.0 / (x + 1.0) + 1.0 / (x + 2.0) + 1.0 / (x + 3.0) + 1.0 / (x + 4.0) + 1.0 / (x + 5.0)
    s = x + 6.0
    inverse = 1.0 / s
    squared = inverse * inverse
    return (torch.log(s) - 0.5 * inverse
            - squared * (1.0 / 12.0 - squared * (1.0 / 120.0 - squared * (1.0 / 252.0 - squared / 240.0))) - shift)


def trigamma_shifted(x):
    """psi_1(x) for x >= 1, by the same recurrence and the asymptotic series."""
    shift = sum(1.0 / (x + k).square() for k in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0))
    s = x + 6.0
    inverse = 1.0 / s
    squared = inverse * inverse
    return (inverse + 0.5 * squared + inverse * squared * (
        1.0 / 6.0 - squared * (1.0 / 30.0 - squared * (1.0 / 42.0 - squared * (1.0 / 30.0 - squared * 5.0 / 66.0))))
        + shift)


def beta_concentrations(y, k):
    alpha, beta = (k * F.softplus(y) + 1.0).chunk(2, dim=-1)
    return alpha, beta


def sampler_logits(y, k):
    """What the host sampler's 1 + softplus must receive to reproduce beta_concentrations(y, k).

    The inverse of softplus at s = k softplus(y), as s + log(1 - exp(-s)): log(expm1(s)) overflows from s ~ 89 in FP32. s = 0 gives
    -inf, which the kernel maps to the correct alpha = 1. k = 1 is the identity, returned exactly rather than round-tripped.
    """
    if k == 1.0:
        return y
    s = k * F.softplus(y)
    return s + torch.log(-torch.expm1(-s))


def actor_cotangent(y, native, tau, sign, k):
    """Cotangent on y of log pi(native) + tau sign H; `log_action_scale` is constant in the log-prob.

    k enters by the chain rule, d alpha/d y = k sigmoid(y), and through alpha itself. dH/d alpha carries alpha - 1 = k softplus(y)
    already, so it takes no further factor.
    """
    alpha, beta = beta_concentrations(y, k)
    sigma_a, sigma_b = (k * torch.sigmoid(y)).chunk(2, dim=-1)
    digamma_sum, trigamma_sum = digamma_shifted(alpha + beta), trigamma_shifted(alpha + beta)
    excess = (alpha + beta - 2.0) * trigamma_sum
    d_entropy_a = excess - (alpha - 1.0) * trigamma_shifted(alpha)
    d_entropy_b = excess - (beta - 1.0) * trigamma_shifted(beta)
    score_a = torch.log(native) - digamma_shifted(alpha) + digamma_sum
    score_b = torch.log(1.0 - native) - digamma_shifted(beta) + digamma_sum
    return torch.cat((sigma_a * (score_a + tau * sign * d_entropy_a),
                      sigma_b * (score_b + tau * sign * d_entropy_b)), dim=-1)


def bias_correction(count, beta):
    """1 - beta^count, in FP64 from the counter so that no running power needs saving."""
    return -torch.expm1(count.double() * math.log(beta))


class IntentionalHead:
    """optimizer.py's IntentionalOptimizer for one network, over one flat vector.

    `plan` is pure, so an update and its diagnostics cannot disagree; `commit` writes it. Scalars are FP64, as the
    source's Python floats are; rms_ema and trace take the parameters' dtype, as the source's tensors do.
    """

    STATE = ("rms_ema", "trace", "sigma", "clip_ema_sq", "delta_abs_ema", "t_step", "clip_t", "norm_t")

    def __init__(self, params, eta, normalize_delta, decay):
        if not 0.0 < decay < 1.0:
            raise ValueError("decay must be in (0, 1)")
        self.params, self.eta, self.normalize_delta, self.decay = tuple(params), eta, normalize_delta, decay
        like = self.params[0]
        self.sizes = [p.numel() for p in self.params]
        self.shapes = [p.shape for p in self.params]
        self.rms_ema = like.new_zeros(sum(self.sizes))
        self.trace = like.new_zeros(sum(self.sizes))
        self.sigma, self.clip_ema_sq, self.delta_abs_ema = (torch.zeros((), dtype=torch.float64, device=like.device)
                                                            for _ in range(3))
        self.t_step, self.clip_t, self.norm_t = (torch.zeros((), dtype=torch.long, device=like.device) for _ in range(3))

    def flatten(self, blocks):
        return torch.cat([block.reshape(-1) for block in blocks])

    def unflatten(self, flat):
        return [part.reshape(shape) for part, shape in zip(flat.split(self.sizes), self.shapes)]

    def state_tensors(self):
        return [getattr(self, name) for name in self.STATE]

    def state_dict(self):
        """Everything the source's optimizer.state_dict misses, plus the per-entry tensors."""
        return {name: getattr(self, name).detach().cpu().clone() for name in self.STATE}

    @torch.no_grad()
    def load_state_dict(self, saved):
        for name in self.STATE:
            getattr(self, name).copy_(saved[name])

    def process_delta(self, delta):
        """optimizer.py l53-75: clip against an EMA that already holds delta, then the actor's scale."""
        delta = delta.double()
        clip_t = self.clip_t + 1
        clip_ema_sq = CLIP_BETA * self.clip_ema_sq + (1.0 - CLIP_BETA) * delta.square()
        delta_rms = (clip_ema_sq / bias_correction(clip_t, CLIP_BETA)).sqrt()
        cap = CLIP_MULT * delta_rms
        clipped = torch.min(torch.max(delta, -cap), cap)
        out = dict(clip_t=clip_t, clip_ema_sq=clip_ema_sq, delta_rms=delta_rms, delta_clipped=(delta.abs() > cap).double())
        if not self.normalize_delta:
            return dict(out, processed_delta=clipped, norm_t=self.norm_t, delta_abs_ema=self.delta_abs_ema,
                        delta_abs_hat=self.delta_abs_ema)
        norm_t = self.norm_t + 1
        delta_abs_ema = NORM_BETA * self.delta_abs_ema + (1.0 - NORM_BETA) * clipped.abs()
        delta_abs_hat = delta_abs_ema / bias_correction(norm_t, NORM_BETA)
        return dict(out, processed_delta=clipped / delta_abs_hat.clamp_min(NORM_FLOOR), norm_t=norm_t,
                    delta_abs_ema=delta_abs_ema, delta_abs_hat=delta_abs_hat)

    def plan(self, gradient, delta):
        """optimizer.py l77-133 without side effects. All four reductions share one shape, which permits fusion; none is hand-merged."""
        t_step = self.t_step + 1
        dtype = gradient.dtype
        squared = gradient.square()
        rms_ema = RMS_BETA * self.rms_ema + (1.0 - RMS_BETA) * squared
        rms = (rms_ema / bias_correction(t_step, RMS_BETA).to(dtype)).sqrt() + RMS_EPS
        trace = self.decay * self.trace + gradient
        direction = trace / rms
        grad_energy = (squared / rms).sum().double()
        trace_energy = (trace * direction).sum().double()
        direction_l1 = direction.abs().sum()
        trace_l1 = trace.abs().sum()
        sigma = self.sigma + (1.0 - self.decay) * (grad_energy - self.sigma)
        sigma_hat = sigma / bias_correction(t_step, self.decay)
        step = self.eta / (sigma_hat * trace_energy).sqrt().clamp_min(STEP_FLOOR)
        # Eq. 11's discounted sum, which the Algorithm's normalized EMA is not. Logged, never applied.
        step_literal_eq11 = self.eta / (sigma / (1.0 - self.decay) * trace_energy).sqrt().clamp_min(STEP_FLOOR)
        processed = self.process_delta(delta)
        amount = (step * processed["processed_delta"]).to(dtype)
        return dict(processed, t_step=t_step, rms_ema=rms_ema, rms=rms, trace=trace, direction=direction, sigma=sigma,
                    sigma_hat=sigma_hat, grad_energy=grad_energy, trace_energy=trace_energy, step=step,
                    step_literal_eq11=step_literal_eq11, amount=amount, trace_l1=trace_l1,
                    update_l1=amount.abs() * direction_l1)

    def commit(self, plan):
        for name in self.STATE:
            getattr(self, name).copy_(plan[name])
        update = plan["amount"] * plan["direction"]
        for parameter, part in zip(self.params, update.split(self.sizes)):
            parameter.add_(part.reshape(parameter.shape))

    def reset_trace(self):
        self.trace.zero_()

    def clear(self, live):
        """Only the eligibility trace ends with an episode; RMS, sigma, EMAs and counters persist."""
        self.trace.mul_(live)


def unit_index(net):
    """Unit of every entry of the flat parameter vector: rows of each matrix; the readout's bias and gain join its rows."""
    parts, base = [], 0
    head_base = None
    for name, parameter, _ in net.blocks():
        if parameter.dim() == 2:
            rows, cols = parameter.shape
            parts.append(torch.arange(base, base + rows).repeat_interleave(cols))
            if name == "head.0.weight":
                head_base = base
            base += rows
        else:
            if head_base is None:
                raise ValueError(f"{name} precedes the readout it belongs to")
            parts.append(torch.arange(head_base, head_base + parameter.numel()))
    return torch.cat(parts), base


def spd_solve(matrix, rhs):
    """Batched solve of small SPD systems by unrolled Gauss elimination: elementwise only, so graph-safe and sync-free."""
    a = torch.cat((matrix, rhs[..., None]), -1)
    size = matrix.shape[-1]
    for i in range(size):
        a = torch.cat((a[..., :i, :], (a[..., i, :] / a[..., i, i:i + 1])[..., None, :], a[..., i + 1:, :]), -2)
        factors = a[..., :, i:i + 1].clone()
        factors[..., i, :] = 0.0
        a = a - factors * a[..., i:i + 1, :]
    return a[..., -1]


class KernelHead(IntentionalHead):
    """The actor's Intentional head with a per-unit learned credit kernel in place of the exponential trace.

    The trace is rebuilt every step as sum_m W[m] * B_m; the recursive state is the bases, the previous score and the gamma trace.
    Statistics feeding the filter take the step's processed delta, so they describe the update that is actually applied.
    """

    STATE = IntentionalHead.STATE + ("prev_grad", "bases", "gamma_trace", "mu", "target", "gram", "weights", "reward_mean",
                                     "parity")

    def __init__(self, params, eta, net, args):
        super().__init__(params, eta, normalize_delta=True, decay=GAMMA_LAMBDA_PRIOR)
        like = self.params[0]
        index, self.num_units = unit_index(net)
        self.index = index.to(like.device)
        self.onehot = F.one_hot(self.index, self.num_units).to(like.dtype)  # (P, U); the segment sum is a matmul
        size = self.trace.numel()
        self.basis_decays = torch.tensor(BASIS_DECAYS, dtype=like.dtype, device=like.device)[:, None]
        self.prior = torch.tensor(args.kernel_weights, dtype=like.dtype, device=like.device)
        self.learned = args.kernel_mode == "learned"
        self.warmup = args.kernel_warmup_steps
        self.rate = 2.0 ** -args.kernel_ema_log2
        self.ridge = args.kernel_ridge
        self.prev_grad = like.new_zeros(size)
        self.bases = like.new_zeros(len(BASIS_DECAYS), size)
        self.gamma_trace = like.new_zeros(size)
        self.mu = like.new_zeros(2, NUM_BASES, size)  # E[delta B_m] per half of the episodes
        self.target = like.new_zeros(2, size)  # E[(r - rbar) e_gamma] per half
        self.gram = like.new_zeros(self.num_units, NUM_BASES, NUM_BASES)  # E[delta^2 <B_m, B_n / rms>]_u
        self.weights = self.prior.expand(self.num_units, NUM_BASES).clone()
        self.reward_mean = like.new_zeros(())
        self.parity = torch.zeros((), dtype=torch.long, device=like.device)

    def segment(self, values):
        """Per-unit sums over the last axis: (..., P) -> (..., U)."""
        return values @ self.onehot

    def filter_weights(self, mu, target, gram, rms):
        """w_u = (S_u + ridge)^-1 h_u, with h cross-fitted between the halves so that shared noise cannot inflate it."""
        g_a, g_b = target[0] / rms, target[1] / rms
        h = 0.5 * (self.segment(mu[0] * g_b) + self.segment(mu[1] * g_a)).T  # (U, M)
        diagonal = torch.diagonal(gram, dim1=-2, dim2=-1)
        ridge = self.ridge * diagonal.mean(-1, keepdim=True).clamp_min(1e-30)
        eye = torch.eye(NUM_BASES, dtype=gram.dtype, device=gram.device)
        return spd_solve(gram + ridge[..., None] * eye, h)

    def plan(self, gradient, delta, reward):
        t_step = self.t_step + 1
        dtype = gradient.dtype
        squared = gradient.square()
        rms_ema = RMS_BETA * self.rms_ema + (1.0 - RMS_BETA) * squared
        rms = (rms_ema / bias_correction(t_step, RMS_BETA).to(dtype)).sqrt() + RMS_EPS
        bases = self.basis_decays * self.bases + self.prev_grad
        stack = torch.cat((gradient[None], bases))  # (M, P)
        gamma_trace = GAMMA * self.gamma_trace + gradient
        if self.learned:
            solved = self.filter_weights(self.mu, self.target, self.gram, rms)
            usable = (t_step > self.warmup) & torch.isfinite(solved).all(-1, keepdim=True)  # a silent unit keeps the prior
            weights = torch.where(usable, solved, self.prior.expand_as(solved))
        else:
            weights = self.weights
        trace = (weights.T[:, self.index] * stack).sum(0)
        direction = trace / rms
        grad_energy = (squared / rms).sum().double()
        trace_energy = (trace * direction).sum().double()
        direction_l1 = direction.abs().sum()
        trace_l1 = trace.abs().sum()
        sigma = self.sigma + (1.0 - self.decay) * (grad_energy - self.sigma)
        sigma_hat = sigma / bias_correction(t_step, self.decay)
        step = self.eta / (sigma_hat * trace_energy).sqrt().clamp_min(STEP_FLOOR)
        step_literal_eq11 = self.eta / (sigma / (1.0 - self.decay) * trace_energy).sqrt().clamp_min(STEP_FLOOR)
        processed = self.process_delta(delta)
        amount = (step * processed["processed_delta"]).to(dtype)
        # Statistics, after the update is fixed: this step informs the filter from the next step on.
        pd = processed["processed_delta"].to(dtype)
        rate = self.rate
        half = torch.stack((self.parity == 0, self.parity == 1)).to(dtype)[:, None, None]
        mu = self.mu + rate * half * (pd * stack - self.mu)
        reward_mean = self.reward_mean + rate * (reward - self.reward_mean)
        target = self.target + rate * half[:, 0] * ((reward - self.reward_mean) * gamma_trace - self.target)
        scaled = stack / rms.sqrt()
        outer = self.segment(scaled[:, None, :] * scaled[None, :, :]).permute(2, 0, 1)  # (U, M, M)
        gram = self.gram + rate * (pd.square() * outer - self.gram)
        return dict(processed, t_step=t_step, rms_ema=rms_ema, rms=rms, trace=trace, direction=direction, sigma=sigma,
                    sigma_hat=sigma_hat, grad_energy=grad_energy, trace_energy=trace_energy, step=step,
                    step_literal_eq11=step_literal_eq11, amount=amount, trace_l1=trace_l1,
                    update_l1=amount.abs() * direction_l1, prev_grad=gradient, bases=bases, gamma_trace=gamma_trace,
                    mu=mu, target=target, gram=gram, weights=weights, reward_mean=reward_mean, parity=self.parity)

    def reset_trace(self):
        for tensor in (self.trace, self.prev_grad, self.bases, self.gamma_trace):
            tensor.zero_()

    def clear(self, live):
        """An ended episode clears every filter of the score history and flips the half its statistics go to."""
        for tensor in (self.trace, self.prev_grad, self.bases, self.gamma_trace):
            tensor.mul_(live)
        self.parity.copy_((self.parity + (live == 0).long()) % 2)


class StreamLearner:
    """Traces, tapes and optimizer state for one stream; `step` is the whole per-transition update."""

    def __init__(self, agent, args):
        self.agent, self.gamma, self.tau = agent, GAMMA, ENTROPY_TAU
        self.decays = {"critic": GAMMA * args.trace_lambda_critic, "actor": GAMMA_LAMBDA_PRIOR}
        self.k = args.concentration_k
        self.nets = {label: getattr(agent, label) for label in LABELS}
        self.params = {label: tuple(p for _, p, _ in net.blocks()) for label, net in self.nets.items()}
        self.etas = {"critic": args.eta_value, "actor": args.eta_actor}
        self.heads = {"critic": IntentionalHead(self.params["critic"], args.eta_value, normalize_delta=False,
                                                decay=self.decays["critic"]),
                      "actor": KernelHead(self.params["actor"], args.eta_actor, agent.actor, args)}
        like = self.params["critic"][0]
        self.tapes = {}
        with torch.no_grad():
            for label, net in self.nets.items():
                self.tapes[label] = {name: torch.zeros_like(value)
                                     for name, value in net.tape(like.new_ones((1, net.first[0].in_dim))).items()}

    def _advance_network(self, label, x):
        stored = self.tapes[label]
        for name, value in self.nets[label].tape(x).items():
            stored[name].copy_(value)

    @torch.no_grad()
    def begin(self, x):
        """Start of stream: no trace; tapes at x under the initial weights. Returns the sampler's logits, as `step` does."""
        for label in LABELS:
            self.heads[label].reset_trace()
            self._advance_network(label, x)
        return sampler_logits(self.tapes["actor"]["y"], self.k)

    def td_error(self, x_transition, reward, terminated):
        """delta under the weights that produced the critic's tape; a truncation bootstraps from x_transition."""
        peek = self.nets["critic"].tape(x_transition)
        return reward + self.gamma * (1.0 - terminated) * peek["y"].sum() - self.tapes["critic"]["y"].sum()

    def gradients(self, delta, native):
        """Raw per-network gradients at the tapes; the entropy term takes sign(delta) from this step."""
        critic_y, actor_y = self.tapes["critic"]["y"], self.tapes["actor"]["y"]
        return {"critic": self.nets["critic"].vjp(self.tapes["critic"], torch.ones_like(critic_y)),
                "actor": self.nets["actor"].vjp(self.tapes["actor"],
                                                actor_cotangent(actor_y, native, self.tau, torch.sign(delta), self.k))}

    def plans(self, delta, native, reward):
        gradients = {label: self.heads[label].flatten(g) for label, g in self.gradients(delta, native).items()}
        return {"critic": self.heads["critic"].plan(gradients["critic"], delta),
                "actor": self.heads["actor"].plan(gradients["actor"], delta, reward)}

    def advance(self, x_next, done):
        """Clear traces on an ended episode, then forward both networks at x_next."""
        live = 1.0 - done
        for label in LABELS:
            self.heads[label].clear(live)
            self._advance_network(label, x_next)

    @torch.no_grad()
    def step(self, x_next, x_transition, native, reward, terminated, done):
        """One transition, in order. Returns the logits for sampling and the metric row, which holds raw y."""
        value = self.tapes["critic"]["y"].sum()
        delta = self.td_error(x_transition, reward, terminated)
        plans = self.plans(delta, native, reward)
        for label in LABELS:
            self.heads[label].commit(plans[label])
        self.agent.normalize_matrices()
        self.advance(x_next, done)
        y = self.tapes["actor"]["y"]
        dtype = y.dtype
        row = [delta, reward, value, plans["actor"]["delta_abs_hat"].to(dtype)]
        row += [plans[label][name].to(dtype) for label in LABELS for name in PER_HEAD]
        return sampler_logits(y, self.k), torch.cat((torch.stack(row), y.flatten()))

    def state_tensors(self):
        """Everything a step mutates, so that graph capture can be made invisible."""
        tensors = []
        for label in LABELS:
            tensors += [*self.params[label], *self.heads[label].state_tensors(), *self.tapes[label].values()]
        return tensors

    @torch.no_grad()
    def load_state_tensors(self, saved):
        for tensor, value in zip(self.state_tensors(), saved):
            tensor.copy_(value)


class StepRunner:
    """One pinned staging buffer, one launch and one logits read per environment step."""

    def __init__(self, learner, mode, ring_length):
        if mode not in ("eager", "compiled", "captured"):
            raise ValueError(f"unknown step mode: {mode!r}")
        self.learner, self.mode = learner, mode
        like = learner.params["critic"][0]
        self.device, dtype = like.device, like.dtype
        self.dim_x = learner.nets["critic"].first[0].in_dim
        self.dim_a = learner.nets["actor"].head[0].out_features // 2
        size = 2 * self.dim_x + self.dim_a + 3
        self.pinned = torch.zeros(size, dtype=dtype, pin_memory=True)
        array = self.pinned.numpy()
        d, a = self.dim_x, self.dim_a
        self._x_next, self._x_transition = array[:d], array[d:2 * d]
        self._native, self._scalars = array[2 * d:2 * d + a], array[2 * d + a:]
        self.static = torch.zeros(size, dtype=dtype, device=self.device)
        self.pinned_logits = torch.zeros((1, 2 * a), dtype=dtype, pin_memory=True)
        self.logits = self.pinned_logits.numpy()
        self.ring = torch.zeros((ring_length, len(RING_COLUMNS) + 2 * a), dtype=dtype, device=self.device)
        self.ring_index = torch.zeros((), dtype=torch.long, device=self.device)
        self._index_view = self.ring_index.view(1)
        self._event = torch.cuda.Event()
        self._graph = None
        self._step = self._packed if mode == "eager" else graph_compile(self._packed)
        if mode == "captured":
            self._capture()

    def _packed(self, static):
        d, a = self.dim_x, self.dim_a
        return self.learner.step(static[:d][None], static[d:2 * d][None], static[2 * d:2 * d + a][None],
                                 static[2 * d + a], static[2 * d + a + 1], static[2 * d + a + 2])

    @torch.no_grad()
    def _body(self):
        self.static.copy_(self.pinned, non_blocking=True)
        logits, row = self._step(self.static)
        self.ring.index_copy_(0, self._index_view, row[None])
        self.ring_index.add_(1).remainder_(self.ring.shape[0])
        self.pinned_logits.copy_(logits, non_blocking=True)

    def _capture(self):
        """Warmup and capture move the weights; they are restored so that building the graph leaves no trace."""
        saved = [tensor.clone() for tensor in self.learner.state_tensors()]
        saved_ring = self.ring.clone()
        self._x_next[:], self._x_transition[:], self._native[:] = 1.0, 1.0, 0.5
        self._scalars[:] = 0.0
        self.learner.begin(self.static.new_ones((1, self.dim_x)))
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._body()
        stream.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._body()
        stream.synchronize()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self.learner.load_state_tensors(saved)
        self.ring.copy_(saved_ring)
        self.ring_index.zero_()

    def stage(self, x_next, x_transition, native, reward, terminated, done):
        self._x_next[:] = x_next
        self._x_transition[:] = x_transition
        self._native[:] = native
        self._scalars[0], self._scalars[1], self._scalars[2] = reward, terminated, done

    def step(self):
        """Run the staged transition; the returned logits array is permanent and overwritten by the next call."""
        if self._graph is not None:
            self._graph.replay()
        else:
            self._body()
        self._event.record(torch.cuda.current_stream(self.device))
        self._event.synchronize()
        return self.logits

    def restore_logits(self, saved):
        self.logits[...] = saved

    @torch.no_grad()
    def begin(self, x):
        logits = self.learner.begin(torch.as_tensor(x, device=self.device, dtype=self.static.dtype))
        self.pinned_logits.copy_(logits)
        return self.logits


def assert_finite_parameters(agent):
    if not all(torch.isfinite(parameter).all() for parameter in agent.parameters()):
        raise FloatingPointError("nonfinite parameters")


def interval_metrics(agent, learner, rows):
    """Log-time reductions of the metric ring and the slow scalars."""
    column = {name: rows[:, slot] for slot, name in enumerate(RING_COLUMNS)}
    named = {"stream/delta_mean": column["delta"].mean(), "stream/delta_std": column["delta"].std(unbiased=False),
             "stream/value_mean": column["value"].mean(), "stream/value_min": column["value"].min(),
             "stream/value_max": column["value"].max(), "stream/reward_std": column["reward"].std(unbiased=False),
             "intentional/delta_abs_ema": column["delta_abs_ema"].mean()}
    delta = column["delta"].abs()
    for name, q in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("p999", 0.999)):
        named[f"stream/delta_abs_{name}"] = delta.quantile(q)
    named["stream/delta_abs_max"] = delta.max()
    for label in LABELS:
        named[f"stream/step_{label}_mean"] = column[f"step_{label}"].mean()
        named[f"stream/trace_l1_{label}"] = column[f"trace_l1_{label}"].mean()
        update = column[f"update_l1_{label}"]
        named[f"stream/update_l1_{label}_max"], named[f"stream/update_l1_{label}_mean"] = update.max(), update.mean()
        named[f"stream/update_l1_{label}_p50"] = update.quantile(0.5)
        named[f"intentional/{label}_step_algorithm_mean"] = column[f"step_{label}"].mean()
        named[f"intentional/{label}_step_literal_eq11_unapplied_mean"] = column[f"step_literal_eq11_{label}"].mean()
        for name in ("sigma_hat", "grad_energy", "trace_energy", "delta_rms"):
            named[f"intentional/{label}_{name}"] = column[f"{name}_{label}"].mean()
        named[f"intentional/{label}_delta_clipped_frac"] = column[f"delta_clipped_{label}"].mean()
        named[f"intentional/{label}_processed_delta_abs"] = column[f"processed_delta_{label}"].abs().mean()
        head = learner.heads[label]
        rms = (head.rms_ema / bias_correction(head.t_step, RMS_BETA).to(head.rms_ema.dtype)).sqrt()
        for suffix, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            named[f"intentional/{label}_rms_{suffix}"] = rms.quantile(q)
    alpha, beta = beta_concentrations(rows[:, len(RING_COLUMNS):], learner.k)
    for name, values in (("alpha", alpha), ("beta", beta)):
        for suffix, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            named[f"policy/{name}_{suffix}"] = values.flatten().quantile(q)
    named["losses/entropy"] = (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean()
    for label, net in zip(LABELS, (agent.critic, agent.actor)):
        named[f"scale/{label}_gain_mean"] = net.readout_gain.mean()
        named[f"scale/{label}_gain_max"] = net.readout_gain.abs().max()
        named[f"scale/{label}_bias_abs_mean"] = net.head[0].bias.abs().mean()
    return named


@torch.no_grad()
def kernel_metrics(head):
    """What the neurons learned: per-basis weights (each unit's w normalized), their spread and the pooled solution."""
    rms = (head.rms_ema / bias_correction(head.t_step, RMS_BETA).to(head.rms_ema.dtype)).sqrt() + RMS_EPS
    w = head.weights
    unit = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    named = {}
    for m in range(NUM_BASES):
        named[f"kernel/w{m}_mean"] = unit[:, m].mean()
        named[f"kernel/w{m}_std"] = unit[:, m].std(unbiased=False)
    named["kernel/w0_negative_frac"] = (unit[:, 0] < 0).double().mean()
    g_a, g_b = head.target[0] / rms, head.target[1] / rms
    h = 0.5 * (head.segment(head.mu[0] * g_b) + head.segment(head.mu[1] * g_a)).T
    pooled = spd_solve(head.gram.sum(0, keepdim=True) * (1.0 + head.ridge * torch.eye(NUM_BASES, device=w.device)),
                       h.sum(0, keepdim=True))[0]
    pooled = pooled / pooled.norm().clamp_min(1e-30)
    for m in range(NUM_BASES):
        named[f"kernel/pooled_w{m}"] = pooled[m]
        named[f"kernel/h{m}_total"] = h[:, m].sum()
    # Effective kernel of the mean unit at lags 0..8, as fractions of its lag-0 magnitude.
    lags = torch.arange(9, device=w.device, dtype=w.dtype)
    decays = head.basis_decays[:, 0]
    profile = unit[:, :1] * (lags == 0) + (unit[:, 1:, None] * decays[:, None] ** (lags - 1).clamp_min(0)
                                           * (lags >= 1)).sum(1)
    for k in (0, 1, 2, 3, 5, 8):
        named[f"kernel/lag{k}_mean"] = profile[:, k].mean()
    named["kernel/target_power"] = (g_a * head.target[1]).sum()
    return named


def normalize_transition(obs_norm, rew_norm, raw_obs, raw_reward, terms, truncs, infos):
    """V4's order: reward keyed on `terminated`, then final observation before reset observation."""
    reward = rew_norm.normalize(raw_reward, terms)
    next_obs, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
    return reward, next_obs, transition_obs


def atomic_torch_save(payload, path):
    """Readers see the previous file or the whole new one, even if this process dies mid-write."""
    directory = os.path.dirname(os.path.abspath(path))
    temporary = f"{path}.tmp.{os.getpid()}"
    try:
        with open(temporary, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def native_env_state(envs):
    """All simulator state a step reads, or None off the native backend. Warmstart is what makes the solver path identical."""
    if not hasattr(envs, "_bases"):
        return None
    base = envs._bases[0]
    data = base.data
    return {"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "time": float(data.time), "act": data.act.copy(),
            "qacc_warmstart": data.qacc_warmstart.copy(), "np_random": base.np_random.bit_generator.state,
            "episode_return": envs._episode_returns.copy(), "episode_length": envs._episode_lengths.copy()}


def restore_native_env(envs, saved):
    """Overwrite a reset simulator. The episode's start clock restarts; only info['t'] reads it, and it is not logged."""
    base = envs._bases[0]
    data = base.data
    data.qpos[:], data.qvel[:], data.act[:], data.qacc_warmstart[:] = (saved["qpos"], saved["qvel"], saved["act"],
                                                                       saved["qacc_warmstart"])
    data.time = saved["time"]
    base.np_random.bit_generator.state = saved["np_random"]
    envs._episode_returns[:], envs._episode_lengths[:] = saved["episode_return"], saved["episode_length"]
    envs._limits[0]._elapsed_steps = int(saved["episode_length"][0])


def save_checkpoint(path, trainer, global_step, training_wall_s):
    """Written atomically. Call after a log flush: the metric ring and rows are then empty. `midstream` is None off the native
    backend, where no simulator state can be captured; such a file holds the weights but cannot be resumed."""
    agent, learner, runner = trainer.agent, trainer.learner, trainer.runner
    env = native_env_state(trainer.envs)
    midstream = None if env is None else {
        "tapes": {label: {name: value.cpu().clone() for name, value in learner.tapes[label].items()} for label in LABELS},
        "logits": runner.logits.copy(), "sampler": trainer.sampler.bit_generator.state, "env": env,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state()}}
    atomic_torch_save({"actor": {name: value.cpu() for name, value in agent.actor.state_dict().items()},
                       "critic": {name: value.cpu() for name, value in agent.critic.state_dict().items()},
                       "optimizer": {label: learner.heads[label].state_dict() for label in LABELS},
                       "sigma_form": SIGMA_FORM, "source_commit": SOURCE_COMMIT,
                       "obs_norm": {name: getattr(trainer.obs_norm, name).copy() for name in OBS_NORM_STATE},
                       "reward_norm": {name: getattr(trainer.rew_norm, name).copy() for name in REWARD_NORM_STATE},
                       "global_step": global_step, "args": vars(trainer.args), "midstream": midstream,
                       "training_wall_s": training_wall_s}, path)


def load_checkpoint(path, args):
    """Read and validate; a checkpoint that does not describe this run's rule raises rather than continuing as something else."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    missing = sorted(CHECKPOINT_KEYS - set(state))
    if missing:
        raise ValueError(f"{path} is not an intentional checkpoint; missing {missing}")
    if state["source_commit"] != SOURCE_COMMIT or state["sigma_form"] != SIGMA_FORM:
        raise ValueError(f"{path} has rule {state['source_commit']}/{state['sigma_form']}")
    if "kernel_mode" not in state["args"]:
        raise ValueError(f"{path} is not a v5 checkpoint; v5 continues only its own files")
    if state["midstream"] is None:
        raise ValueError(f"{path} has no midstream state (not a native backend run), so it cannot continue exactly")
    for name in ("env_id", "seed", "eta_actor", "eta_value", "num_envs", "concentration_k", "trace_lambda_critic",
                 "kernel_mode", "kernel_weights", "kernel_warmup_steps", "kernel_ema_log2", "kernel_ridge"):
        if state["args"][name] != getattr(args, name):
            raise ValueError(f"--{name} is {getattr(args, name)!r}; the checkpoint was {state['args'][name]!r}")
    for label in LABELS:
        saved = state["optimizer"][label]
        if set(saved) != set((KernelHead if label == "actor" else IntentionalHead).STATE):
            raise ValueError(f"{label} optimizer state has {sorted(saved)}")
        for name in ("t_step", "clip_t"):
            if int(saved[name]) != state["global_step"]:
                raise ValueError(f"{label} {name}={int(saved[name])} disagrees with global_step={state['global_step']}")
    if int(state["optimizer"]["actor"]["norm_t"]) != state["global_step"] or int(state["optimizer"]["critic"]["norm_t"]) != 0:
        raise ValueError("norm_t counters disagree with global_step")
    return state


class Trainer:
    """Everything one training segment holds, and how it starts: fresh, or continuing a v5 checkpoint."""

    def __init__(self, args, run_name, dtype=torch.float32):
        self.args, self.dtype = args, dtype
        self.device = torch.device("cuda")
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        self.checkpoint = None if args.resume_from is None else load_checkpoint(args.resume_from, args)
        self.envs = make_training_env(args, run_name)
        self.agent = agent = Agent(self.envs).to(self.device, dtype=dtype)
        compile_start = time.perf_counter()
        if self.checkpoint is None:  # Restored weights are already retracted; only a fresh init needs this graph.
            normalize_matrices = agent.normalize_matrices
            if args.compile:  # The control's first retraction runs compiled too, and init must match it bit for bit.
                normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                                   options={"triton.cudagraphs": False})
            normalize_matrices()
        self.learner = StreamLearner(agent, args)
        self.runner = StepRunner(self.learner, step_mode(args), args.log_interval_steps)
        self.compile_seconds = time.perf_counter() - compile_start
        low, high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        self.sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, low, high,
                                                fused=dtype == torch.float32)
        self.sampler = np.random.default_rng(args.seed)
        self.obs_norm = VectorObsNorm(args.num_envs, self.envs.single_observation_space.shape)
        self.rew_norm = VectorRewardNorm(args.num_envs, GAMMA)
        self.timer = PhaseTimer()
        self.global_step = 0
        self.resume_kind = "fresh"
        self.logits = None

    def _restore_common(self, state):
        """Exact, in place: the captured graph and the normalizer kernels hold these addresses."""
        self.agent.actor.load_state_dict(state["actor"], strict=True)
        self.agent.critic.load_state_dict(state["critic"], strict=True)
        for label in LABELS:
            self.learner.heads[label].load_state_dict(state["optimizer"][label])
        for norm, names, saved in ((self.obs_norm, OBS_NORM_STATE, state["obs_norm"]),
                                   (self.rew_norm, REWARD_NORM_STATE, state["reward_norm"])):
            for name in names:
                np.copyto(getattr(norm, name), saved[name], casting="no")
        self.global_step = int(state["global_step"])

    def start(self):
        args, state = self.args, self.checkpoint
        if state is None:
            raw_obs, _ = self.envs.reset(seed=args.seed)
            self.logits = self.runner.begin(self.obs_norm.normalize(raw_obs))
            return
        self._restore_common(state)
        self._continue_exactly(state["midstream"])

    def _continue_exactly(self, midstream):
        """The same stream, mid-episode. Nothing is reset, nothing is folded into a normalizer. Saved logits are the sampler's,
        restored as bytes: recomputing them from the tape could differ in rounding, since eager and captured do not agree bitwise."""
        self.resume_kind = "v5_exact"
        self.envs.reset(seed=self.args.seed)  # Only readies the wrappers; everything it wrote is overwritten next.
        restore_native_env(self.envs, midstream["env"])
        self.sampler.bit_generator.state = midstream["sampler"]
        for label in LABELS:
            for name, value in self.learner.tapes[label].items():
                value.copy_(midstream["tapes"][label][name])
        self.runner.restore_logits(midstream["logits"])
        self.logits = self.runner.logits
        random.setstate(midstream["rng"]["python"])
        np.random.set_state(midstream["rng"]["numpy"])
        torch.set_rng_state(midstream["rng"]["torch"])
        torch.cuda.set_rng_state(midstream["rng"]["cuda"])

    def transition(self):
        """One environment step and one update. Returns the step's `infos`."""
        args, timer = self.args, self.timer
        with timer.span("rollout", use_cuda=False):
            native, host_action = self.sample_actions(self.logits, self.sampler)
            if not np.isfinite(host_action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            action = host_action.reshape((args.num_envs,) + self.agent.action_shape)
        with timer.span("env", use_cuda=False):
            raw_obs, raw_reward, terms, truncs, infos = self.envs.step(action)
        with timer.span("normalize_transfer", use_cuda=False):
            reward, next_obs_np, transition_obs = normalize_transition(
                self.obs_norm, self.rew_norm, raw_obs, raw_reward, terms, truncs, infos)
            done_step = np.logical_or(terms, truncs)
            self.runner.stage(next_obs_np[0], transition_obs[0], native[0], reward[0], float(terms[0]), float(done_step[0]))
        with timer.span("update", use_cuda=False):
            self.logits = self.runner.step()
        self.global_step += args.num_envs
        return infos


def step_mode(args):
    if not args.compile:
        return "eager"
    return "captured" if args.compile_mode == "reduce-overhead" else "compiled"


def main(args=None):
    entered = time.perf_counter()
    args = validate_args(tyro.cli(Args) if args is None else args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=args.torch_deterministic,
                      matmul_precision="highest", allow_tf32=False)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        writer.add_text("rule", f"Intentional AC at {SOURCE_COMMIT[:8]} on SepClip's contract; sigma is algorithm-faithful "
                        f"(EMA), the literal Eq. 11 step is logged unapplied; departures: Beta (k={args.concentration_k}), retraction; no bound claimed")
        trainer = Trainer(args, run_name)
        resources.callback(trainer.envs.close)
        agent, learner, runner, timer = trainer.agent, trainer.learner, trainer.runner, trainer.timer
        start_time = time.perf_counter()
        trainer.start()
        first_step = trainer.global_step
        prior_wall = 0.0
        if trainer.checkpoint is not None:
            prior_wall = float(trainer.checkpoint["training_wall_s"])
            writer.add_scalar("resume/from_global_step", first_step, first_step)
            writer.add_text("resume", f"{trainer.resume_kind} from {args.resume_from}")
            print(f"resumed: {trainer.resume_kind} at global_step={first_step}")
        interval_start, interval_step = time.perf_counter(), first_step
        writer.add_scalar("timing/setup_s", interval_start - start_time, first_step)
        writer.add_scalar("timing/compile_s", trainer.compile_seconds, first_step)

        def log_interval():
            nonlocal interval_start, interval_step
            global_step = trainer.global_step
            count = global_step - interval_step
            if not count:
                return
            assert_finite_parameters(agent)
            with torch.no_grad():
                named = interval_metrics(agent, learner, runner.ring[:count])
                named.update(kernel_metrics(learner.heads["actor"]))
            logged = gather_metrics(named)
            if any(not np.isfinite(value) for value in logged.values()):
                raise FloatingPointError("nonfinite stream metrics")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("stream/reward_norm_std", float(np.sqrt(trainer.rew_norm.variances[0])), global_step)
            now = time.perf_counter()
            sps = int((global_step - first_step) / (now - start_time))
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("charts/interval_SPS", count / (now - interval_start), global_step)
            writer.add_scalar("charts/training_wall_s", prior_wall + now - entered, global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {sps}")
            interval_start, interval_step = time.perf_counter(), global_step
            runner.ring_index.zero_()

        while trainer.global_step < args.total_timesteps:
            if args.wall_limit_s is not None and time.perf_counter() - entered >= args.wall_limit_s:
                print(f"wall limit reached at global_step={trainer.global_step}")
                break
            for _ in range(min(args.log_interval_steps - (trainer.global_step - interval_step),
                               args.total_timesteps - trainer.global_step, 256)):
                infos = trainer.transition()
                for info in infos.get("final_info", ()):
                    if info and "episode" in info:
                        episode_return = float(info["episode"]["r"])
                        print(f"global_step={trainer.global_step}, episodic_return={episode_return}")
                        writer.add_scalar("charts/episodic_return", episode_return, trainer.global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), trainer.global_step)
            if trainer.global_step - interval_step >= args.log_interval_steps:
                log_interval()
        log_interval()
        save_checkpoint(f"runs/{run_name}/final_state.pt", trainer, trainer.global_step,
                        prior_wall + time.perf_counter() - entered)
    finally:
        resources.close()


if __name__ == "__main__":
    main()
