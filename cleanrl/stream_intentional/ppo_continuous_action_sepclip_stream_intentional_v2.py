# SepClip Stream Intentional v2: v1's rule, network and per-step data unchanged, plus resume and execution work. See v1's
# header and docs/intentional-ac-port-report-20261101.md for the method; benchmarks/sepclip_stream_intentional_v2/ for measurements.
# Hypothesis: the learning curve can be extended past the wall limit and made cheaper per step with no change in what is computed.
# Rule, in one line: w += eta/max(sqrt(sigma_hat B),1e-8) processed_delta e/d, per network, as v1; no bound is claimed.
# Two distinct resumes, chosen by the checkpoint's contents:
# (1) v1 boundary migration, from v1's final_state.pt. Weights, normalizer statistics, RMS, sigma, EMAs, counters and step are
#     restored exactly. v1 did save eligibility and the discounted return accumulator, but saved no simulator or sampler, so a new
#     episode begins: both are reset deliberately (the file is untouched), streams are derived from (seed, step). Tapes are
#     recomputed. Cost: one interrupted episode per gap, whose return is never logged and whose tail has no update.
#     The accumulator reset goes beyond an ordinary HalfCheetah done, which keeps it (truncation) and only reward norm reads it.
# (2) v2 exact continuation, from v2's own atomic final_state.pt: mid-episode, nothing reset; measured gap in the results doc.
import math
import os
import random
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.distributions import Beta, kl_divergence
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
TRACE_LAMBDA = 0.8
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
                             "global_step", "args"))
HISTORY = 32  # Past states in the sampled Eq. 9 aggregate; (gamma lambda)^32 is about 6e-4.
# Columns of the per-step metric ring written inside the step graph; logits follow them.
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
    """a v1 final_state.pt (new-episode boundary) or a v2 final_state.pt (exact continuation)"""
    log_interval_steps: int = 16384
    """environment steps between metric logs; also the length of the on-device metric ring"""
    diag_interval_steps: int = 131072
    """environment steps between sampled diagnostics, which never touch training state; 0 disables them"""
    diag_window: int = 256
    """consecutive steps measured per diagnostic window"""


def validate_args(args):
    if args.num_envs != 1:
        raise ValueError("this rule runs one environment")
    if args.compile_mode not in ("reduce-overhead", "default"):
        raise ValueError(f"unknown compile mode: {args.compile_mode!r}")
    if args.log_interval_steps <= 0:
        raise ValueError("log_interval_steps must be positive")
    if args.diag_interval_steps and not 0 < args.diag_window <= args.diag_interval_steps:
        raise ValueError("diag_window must fit inside diag_interval_steps")
    if args.eta_actor <= 0.0 or args.eta_value <= 0.0:
        raise ValueError("eta must be positive")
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


def beta_concentrations(y):
    alpha, beta = (F.softplus(y) + 1.0).chunk(2, dim=-1)
    return alpha, beta


def actor_cotangent(y, native, tau, sign):
    """Cotangent on y of log pi(native) + tau sign H; `log_action_scale` is constant in the log-prob."""
    alpha, beta = beta_concentrations(y)
    sigma_a, sigma_b = torch.sigmoid(y).chunk(2, dim=-1)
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

    def __init__(self, params, eta, normalize_delta, decay=GAMMA * TRACE_LAMBDA):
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

    def clear(self, live):
        """Only the eligibility trace ends with an episode; RMS, sigma, EMAs and counters persist."""
        self.trace.mul_(live)


class StreamLearner:
    """Traces, tapes and optimizer state for one stream; `step` is the whole per-transition update."""

    def __init__(self, agent, args):
        self.agent, self.gamma, self.decay, self.tau = agent, GAMMA, GAMMA * TRACE_LAMBDA, ENTROPY_TAU
        self.nets = {label: getattr(agent, label) for label in LABELS}
        self.params = {label: tuple(p for _, p, _ in net.blocks()) for label, net in self.nets.items()}
        self.etas = {"critic": args.eta_value, "actor": args.eta_actor}
        self.heads = {"critic": IntentionalHead(self.params["critic"], args.eta_value, normalize_delta=False),
                      "actor": IntentionalHead(self.params["actor"], args.eta_actor, normalize_delta=True)}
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
        """Start of stream: no trace; tapes at x under the initial weights. Optimizer statistics are untouched."""
        for label in LABELS:
            self.heads[label].trace.zero_()
            self._advance_network(label, x)
        return self.tapes["actor"]["y"]

    def td_error(self, x_transition, reward, terminated):
        """delta under the weights that produced the critic's tape; a truncation bootstraps from x_transition."""
        peek = self.nets["critic"].tape(x_transition)
        return reward + self.gamma * (1.0 - terminated) * peek["y"].sum() - self.tapes["critic"]["y"].sum()

    def gradients(self, delta, native):
        """Raw per-network gradients at the tapes; the entropy term takes sign(delta) from this step."""
        critic_y, actor_y = self.tapes["critic"]["y"], self.tapes["actor"]["y"]
        return {"critic": self.nets["critic"].vjp(self.tapes["critic"], torch.ones_like(critic_y)),
                "actor": self.nets["actor"].vjp(self.tapes["actor"],
                                                actor_cotangent(actor_y, native, self.tau, torch.sign(delta)))}

    def plans(self, delta, native):
        gradients = self.gradients(delta, native)
        return {label: self.heads[label].plan(self.heads[label].flatten(gradients[label]), delta) for label in LABELS}

    def advance(self, x_next, done):
        """Clear traces on an ended episode, then forward both networks at x_next."""
        live = 1.0 - done
        for label in LABELS:
            self.heads[label].clear(live)
            self._advance_network(label, x_next)

    @torch.no_grad()
    def step(self, x_next, x_transition, native, reward, terminated, done, observer=None):
        """One transition, in order. Returns the logits for sampling and the metric row."""
        value = self.tapes["critic"]["y"].sum()
        delta = self.td_error(x_transition, reward, terminated)
        plans = self.plans(delta, native)
        if observer is not None:
            observer(delta, plans)
        for label in LABELS:
            self.heads[label].commit(plans[label])
        self.agent.normalize_matrices()
        self.advance(x_next, done)
        logits = self.tapes["actor"]["y"]
        dtype = logits.dtype
        row = [delta, reward, value, plans["actor"]["delta_abs_hat"].to(dtype)]
        row += [plans[label][name].to(dtype) for label in LABELS for name in PER_HEAD]
        return logits, torch.cat((torch.stack(row), logits.flatten()))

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


def tangent(blocks, values):
    """Project each block's raw vector onto the tangent of its unit-norm constraint."""
    projected = []
    for (_, parameter, axis), value in zip(blocks, values):
        if axis is None:
            projected.append(value)
            continue
        dim = 1 if axis == "row" else 0
        radial = (value * parameter).sum(dim, keepdim=True) / parameter.square().sum(dim, keepdim=True)
        projected.append(value - radial * parameter)
    return projected


def block_group(name):
    """Log group of a parameter name."""
    if name.startswith(("first", "second")):
        return name.split(".")[0]
    return {"head.0.weight": "head", "head.0.bias": "bias", "readout_gain": "gain"}[name]


def dot(left, right):
    return sum((a * b).sum() for a, b in zip(left, right))


def beta_log_prob(y, native):
    """In FP64 from the FP32 outputs: these are differences of nearby values, which FP32 reduces to rounding noise."""
    return Beta(*beta_concentrations(y.double()), validate_args=False).log_prob(native.double()).sum(-1)


class BoundDiagnostics:
    """What the pending update really does on this network, measured without touching training state.

    The rule's denominators are pre-retraction. Here the same plan is applied, retracted, measured and undone: actual
    V and log-prob change on this transition, exact Beta KL, TD change, and the projected direction against the actual
    parameter change. `aggregate` is the sampled form of the paper's Eq. 9 over this episode's measured past states.
    """

    MEAN_ONLY = ("delta_sign_flip_frac", "policy_dlogpi_along_delta_mean")

    def __init__(self, learner):
        self.learner = learner
        self.blocks = {label: learner.nets[label].blocks() for label in LABELS}
        self.groups = {label: sorted({block_group(name) for name, *_ in self.blocks[label]}) for label in LABELS}
        self.rows = []
        self.history = deque(maxlen=HISTORY - 1)

    def begin_window(self):
        self.history.clear()

    def moved_outputs(self, label, update, x, x_transition=None):
        """Outputs after `update` and retraction, and the actual parameter change; weights restored."""
        net, params = self.learner.nets[label], self.learner.params[label]
        saved = [p.clone() for p in params]
        try:
            for parameter, part in zip(params, update):
                parameter.add_(part)
            net.retract()
            actual = [p - old for p, old in zip(params, saved)]
            return net.tape(x)["y"], None if x_transition is None else net.tape(x_transition)["y"], actual
        finally:
            for parameter, old in zip(params, saved):
                parameter.copy_(old)

    def functional(self, label, plan, gradient, update, actual, change, scale):
        """Change on this transition against the intent, and three first-order predictions of it."""
        head = self.learner.heads[label]
        raw = head.unflatten(plan["direction"])
        projected = tangent(self.blocks[label], raw)
        amount = scale * plan["amount"]
        intended = scale * self.learner.etas[label] * plan["processed_delta"].to(amount.dtype)
        safe = torch.where(intended == 0, torch.ones_like(intended), intended)
        moved = tangent(self.blocks[label], update)
        cosine = dot(moved, actual) / (dot(moved, moved).sqrt() * dot(actual, actual).sqrt()).clamp_min(1e-30)
        weights = self.learner.decay ** torch.arange(change.numel() - 1, -1, -1, device=change.device, dtype=change.dtype)
        now = change[-1]
        total = sum(z.abs().sum() for z in raw).clamp_min(1e-30)
        name = f"functional/{label}"
        row = {f"{name}_change": now, f"{name}_over_intended": now / safe,
               f"{name}_preretraction_over_intended": amount * dot(gradient, raw) / safe,
               f"{name}_projected_over_intended": amount * dot(gradient, projected) / safe,
               f"{name}_aggregate_over_intended": (weights * change.square()).sum().sqrt() / safe.abs(),
               f"{name}_projected_actual_cos": cosine,
               f"{name}_update_l1_raw": sum(u.abs().sum() for u in update),
               f"{name}_update_l1_actual": sum(a.abs().sum() for a in actual),
               f"budget/{label}_radial_share": sum((u - p).abs().sum() for u, p in zip(raw, projected)) / total}
        for group in self.groups[label]:
            row[f"budget/{label}_{group}_share"] = sum(u.abs().sum() for u, (n, *_) in zip(raw, self.blocks[label])
                                                       if block_group(n) == group) / total
        return row

    @torch.no_grad()
    def evaluate(self, x_transition, native, reward, terminated, scale=1.0):
        """The pending transition's measurements; `scale` shrinks the update for convergence tests."""
        learner = self.learner
        critic, actor = learner.nets["critic"], learner.nets["actor"]
        x_t = learner.tapes["critic"]["first_in"]
        peek = critic.tape(x_transition)
        delta = reward + learner.gamma * (1.0 - terminated) * peek["y"].sum() - learner.tapes["critic"]["y"].sum()
        grad_here = critic.vjp(learner.tapes["critic"], torch.ones_like(peek["y"]))
        grad_next = critic.vjp(peek, torch.ones_like(peek["y"]))
        difference = [g - learner.gamma * (1.0 - terminated) * g_next for g, g_next in zip(grad_here, grad_next)]
        projected = tangent(self.blocks["critic"], difference)
        actor_tape = learner.tapes["actor"]
        score = actor.vjp(actor_tape, actor_cotangent(actor_tape["y"], native, 0.0, torch.zeros_like(delta)))
        plans = learner.plans(delta, native)
        updates = {label: [scale * plans[label]["amount"] * part
                           for part in learner.heads[label].unflatten(plans[label]["direction"])] for label in LABELS}

        states = torch.cat([item[0] for item in self.history] + [x_t])
        actions = torch.cat([item[1] for item in self.history] + [native])
        y_old = critic.tape(states)["y"].squeeze(-1)
        y_new, y_next, actual = self.moved_outputs("critic", updates["critic"], states, x_transition)
        after = reward + learner.gamma * (1.0 - terminated) * y_next.sum() - y_new[-1].sum()
        row = self.functional("critic", plans["critic"], grad_here, updates["critic"], actual, y_new.squeeze(-1) - y_old,
                              scale)

        log_old = beta_log_prob(actor.tape(states)["y"], actions)
        pi_new, _, pi_actual = self.moved_outputs("actor", updates["actor"], states)
        log_change = (beta_log_prob(pi_new, actions) - log_old).to(delta.dtype)
        row.update(self.functional("actor", plans["actor"], score, updates["actor"], pi_actual, log_change,
                                   scale))
        # FP64 as well: in FP32 this nonnegative quantity measured as low as -2.6e-7 on real data.
        kl = kl_divergence(Beta(*beta_concentrations(actor_tape["y"].double()), validate_args=False),
                           Beta(*beta_concentrations(pi_new[-1:].double()), validate_args=False)).sum().to(delta.dtype)
        safe = torch.where(delta == 0, torch.ones_like(delta), delta)
        moved = tangent(self.blocks["critic"], updates["critic"])
        row.update({"bound/xi_first_order": dot(moved, difference) / safe, "bound/xi_measured": (delta - after) / safe,
                    "bound/delta_sign_flip_frac": (delta * after < 0).to(delta.dtype),
                    "bound/e_value": torch.stack([p.abs().max() for p in projected]).max(),
                    "bound/e_policy": torch.stack([p.abs().max() for p in tangent(self.blocks["actor"], score)]).max(),
                    "bound/policy_dlogpi_abs": log_change[-1].abs(), "bound/policy_kl": kl,
                    "bound/policy_dlogpi_along_delta_mean": torch.sign(delta) * log_change[-1]})
        return row

    @torch.no_grad()
    def measure(self, x_transition, native, reward, terminated, done):
        self.rows.append(self.evaluate(x_transition, native, reward, terminated))
        self.history.append((self.learner.tapes["critic"]["first_in"].clone(), native.clone()))
        if done:
            self.history.clear()

    def flush(self):
        """Window summaries as 0-d device tensors; the window's only reduction."""
        if not self.rows:
            return {}
        named = {}
        for name in self.rows[0]:
            values = torch.stack([row[name] for row in self.rows])
            if name.startswith("budget/") or name in (f"bound/{mean}" for mean in self.MEAN_ONLY):
                named[name] = values.mean()
            else:
                named.update({f"{name}_p50": values.quantile(0.5), f"{name}_p99": values.quantile(0.99),
                              f"{name}_max": values.max()})
        self.rows = []
        return named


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
    alpha, beta = beta_concentrations(rows[:, len(RING_COLUMNS):])
    for name, values in (("alpha", alpha), ("beta", beta)):
        for suffix, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            named[f"policy/{name}_{suffix}"] = values.flatten().quantile(q)
    named["losses/entropy"] = (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean()
    for label, net in zip(LABELS, (agent.critic, agent.actor)):
        named[f"scale/{label}_gain_mean"] = net.readout_gain.mean()
        named[f"scale/{label}_gain_max"] = net.readout_gain.abs().max()
        named[f"scale/{label}_bias_abs_mean"] = net.head[0].bias.abs().mean()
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


def derive_streams(seed, global_step):
    """Fresh, reproducible streams for a v1 boundary: (sampler, env seed, library seed), keyed on seed and step."""
    sampler, env, library = np.random.SeedSequence([seed, global_step]).spawn(3)
    return np.random.default_rng(sampler), int(env.generate_state(1)[0]), int(library.generate_state(1)[0])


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
    """v1's schema plus `midstream`, written atomically. Call after a log flush: the metric ring and rows are then empty."""
    agent, learner, runner, diagnostics = trainer.agent, trainer.learner, trainer.runner, trainer.diagnostics
    env = native_env_state(trainer.envs)
    midstream = None if env is None else {
        "tapes": {label: {name: value.cpu().clone() for name, value in learner.tapes[label].items()} for label in LABELS},
        "logits": runner.logits.copy(), "sampler": trainer.sampler.bit_generator.state, "env": env,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state()},
        "diag_history": None if diagnostics is None else [(x.cpu(), a.cpu()) for x, a in diagnostics.history]}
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
    for name in ("env_id", "seed", "eta_actor", "eta_value", "num_envs"):
        if state["args"][name] != getattr(args, name):
            raise ValueError(f"--{name} is {getattr(args, name)!r}; the checkpoint was {state['args'][name]!r}")
    for label in LABELS:
        saved = state["optimizer"][label]
        if set(saved) != set(IntentionalHead.STATE):
            raise ValueError(f"{label} optimizer state has {sorted(saved)}")
        for name in ("t_step", "clip_t"):
            if int(saved[name]) != state["global_step"]:
                raise ValueError(f"{label} {name}={int(saved[name])} disagrees with global_step={state['global_step']}")
    if int(state["optimizer"]["actor"]["norm_t"]) != state["global_step"] or int(state["optimizer"]["critic"]["norm_t"]) != 0:
        raise ValueError("norm_t counters disagree with global_step")
    return state


def prior_training_wall(path, state):
    """v2 records it. v1 did not, so it is its event file's span, from writer creation to the last scalar: queue time is
    absent by construction, setup and compile included. None when no event file sits beside the checkpoint."""
    if state.get("training_wall_s") is not None:
        return float(state["training_wall_s"])
    from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
    first = last = None
    for name in sorted(os.listdir(os.path.dirname(os.path.abspath(path)))):
        if "tfevents" in name:
            for event in EventFileLoader(os.path.join(os.path.dirname(os.path.abspath(path)), name)).Load():
                first = event.wall_time if first is None else first
                last = event.wall_time
    return None if first is None else last - first


class Trainer:
    """Everything one training segment holds, and how it starts: fresh, across a v1 boundary, or continuing a v2 checkpoint."""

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
        self.diagnostics = BoundDiagnostics(self.learner) if args.diag_interval_steps else None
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
        midstream = state.get("midstream")
        if midstream is None:
            self._start_v1_boundary()
        else:
            self._continue_exactly(midstream)

    def _start_v1_boundary(self):
        """v1 migration: a new episode, since v1 saved no simulator or sampler. Its saved trace and return accumulator
        describe the interrupted episode, so they are dropped here, deliberately; the file itself is not modified."""
        self.resume_kind = "v1_boundary"
        self.sampler, env_seed, library_seed = derive_streams(self.args.seed, self.global_step)
        random.seed(library_seed)
        np.random.seed(library_seed)
        torch.manual_seed(library_seed)
        self.rew_norm.returns[...] = 0.0
        raw_obs, _ = self.envs.reset(seed=env_seed)
        self.logits = self.runner.begin(self.obs_norm.normalize(raw_obs))

    def _continue_exactly(self, midstream):
        """v2 continuation: the same stream, mid-episode. Nothing is reset, nothing is folded into a normalizer."""
        self.resume_kind = "v2_exact"
        self.envs.reset(seed=self.args.seed)  # Only readies the wrappers; everything it wrote is overwritten next.
        restore_native_env(self.envs, midstream["env"])
        self.sampler.bit_generator.state = midstream["sampler"]
        for label in LABELS:
            for name, value in self.learner.tapes[label].items():
                value.copy_(midstream["tapes"][label][name])
        self.runner.restore_logits(midstream["logits"])
        self.logits = self.runner.logits
        if self.diagnostics is not None and midstream["diag_history"] is not None:
            self.diagnostics.history.extend((x.to(self.device), a.to(self.device)) for x, a in midstream["diag_history"])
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
        if self.diagnostics is not None and self.global_step % args.diag_interval_steps < args.diag_window:
            with timer.span("diagnostics", use_cuda=False):
                if self.global_step % args.diag_interval_steps == 0:
                    self.diagnostics.begin_window()
                self.diagnostics.measure(
                    torch.as_tensor(transition_obs, device=self.device, dtype=self.dtype),
                    torch.as_tensor(native.copy(), device=self.device, dtype=self.dtype),
                    torch.as_tensor(float(reward[0]), device=self.device, dtype=self.dtype),
                    torch.as_tensor(float(terms[0]), device=self.device, dtype=self.dtype), bool(done_step[0]))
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
                        "(EMA), the literal Eq. 11 step is logged unapplied; departures: Beta, retraction; no bound claimed")
        trainer = Trainer(args, run_name)
        resources.callback(trainer.envs.close)
        agent, learner, runner, timer = trainer.agent, trainer.learner, trainer.runner, trainer.timer
        start_time = time.perf_counter()
        trainer.start()
        first_step = trainer.global_step
        prior_wall = 0.0
        if trainer.checkpoint is not None:
            known = prior_training_wall(args.resume_from, trainer.checkpoint)
            prior_wall = 0.0 if known is None else known
            writer.add_scalar("resume/prior_wall_known", float(known is not None), first_step)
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
                named.update(trainer.diagnostics.flush() if trainer.diagnostics is not None else {})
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
