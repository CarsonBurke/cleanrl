# SepClip Stream ablations v1: stream v1's S0 with its eligibility trace, its ObGD bound, or both removed.
# Arms: `--trace-lambda 0` (noelig), `--step-rule sgd` (noobgd), both (neither); the defaults reproduce S0.
# Removing the bound replaces the optimizer; it does not remove learning. "No ObGD" here means constant per-head SGD,
# theta += alpha delta z then the same retraction, with Adam not involved. Lambda 0 is one-step TD on the current
# gradient. The SGD alphas are the median of S0's logged interval-mean effective steps (job 16300, not a per-step
# median), prechosen, not reward tuned. They are nominal-step matched, not update-magnitude matched: S0's step falls as
# |delta| and ||z||_1 rise, so mean(step) delta z is not its update. stream/update_l1_* logs the actual per-step L1 on
# each head, under every rule, to measure the gap.
# S0's architecture, init, seed, Beta, normalizers, one env, compile, retraction and tau are unchanged. Hypothesis:
# each arm shows how much of S0's early curve depends on that component of the rule.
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
STEP_RULES = ("obgd", "sgd")
# Columns of the per-step metric ring written inside the step graph; logits follow them.
RING_COLUMNS = ("delta", "reward", "step_critic", "step_actor", "l1_critic", "l1_actor",
                "zero_critic", "zero_actor", "value")  # The row is stream v1's, unused columns too: see `update_l1`.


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
    """fixed at one: the 16-env stepwise form is a different rule, not a setting of this file"""
    gamma: float = 0.99
    """the discount factor gamma"""
    trace_lambda: float = 0.8
    """eligibility trace lambda (Elsayed, Farr); 0 means z_t is the current gradient, with nothing carried"""
    entropy_tau: float = 0.01
    """entropy coefficient in the actor's trace, multiplied by sign(delta)"""
    alpha: float = 1.0
    """ObGD step size; unused under sgd"""
    kappa_value: float = 2.0
    """ObGD overshooting bound for the critic; unused under sgd"""
    kappa_policy: float = 3.0
    """ObGD budget for the actor; unused under sgd"""
    step_rule: str = "obgd"
    """obgd: S0's bounded step; sgd: constant per-head step on delta*z, with no bound"""
    sgd_alpha_value: float = 0.00073
    """critic's constant step under sgd, nominal-step matched: median over S0's logged intervals of the interval-mean stream/step_critic_mean (job 16300, p10-p90 .00067-.00106)"""
    sgd_alpha_policy: float = 0.00018
    """actor's constant step under sgd, nominal-step matched: median over S0's logged intervals of the interval-mean stream/step_actor_mean (job 16300, p10-p90 .00015-.00021)"""

    history: str = "off"
    """only off: this file has no recurrent path"""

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
    """close logs and exit 0 once this many seconds have passed since the process entered main, compile included"""
    log_interval_steps: int = 16384
    """environment steps between metric logs; also the length of the on-device metric ring"""
    diag_interval_steps: int = 131072
    """environment steps between sampled bound diagnostics, which never touch training state; 0 disables them"""
    diag_window: int = 256
    """consecutive steps measured per diagnostic window"""


def validate_args(args):
    if args.num_envs != 1:
        raise ValueError("this rule runs one environment; a 16-env stepwise arm needs its own version")
    if args.history != "off":
        raise ValueError(f"this file permits only --history off, not {args.history!r}")
    if args.step_rule not in STEP_RULES:
        raise ValueError(f"unknown step rule: {args.step_rule!r}")
    if not 0.0 <= args.trace_lambda <= 1.0:
        raise ValueError("trace_lambda must be in [0, 1]")
    if args.sgd_alpha_value <= 0.0 or args.sgd_alpha_policy <= 0.0:
        raise ValueError("SGD steps must be positive")
    if args.compile_mode not in ("reduce-overhead", "default"):
        raise ValueError(f"unknown compile mode: {args.compile_mode!r}")
    if args.log_interval_steps <= 0:
        raise ValueError("log_interval_steps must be positive")
    if args.diag_interval_steps and not 0 < args.diag_window <= args.diag_interval_steps:
        raise ValueError("diag_window must fit inside diag_interval_steps")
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
    """Unit residual directions with variance-restored branches and readouts; construction copied from V4."""

    def __init__(self, observation_dim, output_dim, output_std):
        super().__init__()

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def blocks(self):
        """(name, parameter, retraction axis) in the order every gradient and trace tuple uses."""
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


def update_l1(rows, label):
    """Per-step L1 of step delta z before retraction. Log-time from the ring: a new graph op can move S0 by an ULP."""
    slot = {name: index for index, name in enumerate(RING_COLUMNS)}
    return rows[..., slot[f"step_{label}"]] * rows[..., slot["delta"]].abs() * rows[..., slot[f"l1_{label}"]]


def trace_l1(traces):
    l1 = traces[0].abs().sum()
    for trace in traces[1:]:
        l1 = l1 + trace.abs().sum()
    return l1


def obgd_step(delta, traces, alpha, kappa):
    """Per-network ObGD step alpha / max(alpha kappa max(|delta|, 1) ||z||_1, 1), and the trace's L1 norm."""
    l1 = trace_l1(traces)
    return alpha / (alpha * kappa * delta.abs().clamp_min(1.0) * l1).clamp_min(1.0), l1


class StreamLearner:
    """Traces and tapes for one stream; `step` is the whole per-transition update."""

    def __init__(self, agent, args):
        self.agent, self.gamma, self.decay = agent, args.gamma, args.gamma * args.trace_lambda
        self.tau, self.alpha, self.step_rule = args.entropy_tau, args.alpha, args.step_rule
        self.kappa = {"critic": args.kappa_value, "actor": args.kappa_policy}
        self.sgd_alpha = {"critic": args.sgd_alpha_value, "actor": args.sgd_alpha_policy}
        self.nets = {label: getattr(agent, label) for label in LABELS}
        self.params = {label: tuple(p for _, p, _ in net.blocks()) for label, net in self.nets.items()}
        self.traces = {label: tuple(torch.zeros_like(p, requires_grad=False) for p in self.params[label])
                       for label in LABELS}
        like = self.params["critic"][0]
        self.tapes = {}
        with torch.no_grad():
            for label, net in self.nets.items():
                self.tapes[label] = {name: torch.zeros_like(value)
                                     for name, value in net.tape(like.new_ones((1, net.first[0].in_dim))).items()}

    def _store(self, label, tape):
        stored = self.tapes[label]
        for name, value in tape.items():
            stored[name].copy_(value)

    @torch.no_grad()
    def begin(self, x):
        """Start of stream: no trace; tapes at x under the initial weights."""
        for label, net in self.nets.items():
            for trace in self.traces[label]:
                trace.zero_()
            self._store(label, net.tape(x))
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

    def accumulate(self, gradients):
        for label in LABELS:
            for trace, gradient in zip(self.traces[label], gradients[label]):
                trace.mul_(self.decay).add_(gradient)

    def effective_step(self, label, delta, traces):
        """This rule's step for one head, and the trace's L1 norm. Updates and diagnostics both take it from here."""
        if self.step_rule == "sgd":
            return torch.full_like(delta, self.sgd_alpha[label]), trace_l1(traces)
        return obgd_step(delta, traces, self.alpha, self.kappa[label])

    def apply(self, delta, steps):
        """Move along the traces, then retract; traces keep the unprojected gradients."""
        for label in LABELS:
            amount = steps[label] * delta
            for parameter, trace in zip(self.params[label], self.traces[label]):
                parameter.add_(amount * trace)
        self.agent.normalize_matrices()

    def advance(self, x_next, done):
        """Clear traces on an ended episode, then forward both networks at x_next."""
        live = (1.0 - done).reshape(1, 1)
        for label in LABELS:
            for trace in self.traces[label]:
                trace.mul_(live.reshape(()))
            self._store(label, self.nets[label].tape(x_next))

    @torch.no_grad()
    def step(self, x_next, x_transition, native, reward, terminated, done, apply_updates=True, observer=None):
        """One transition, in order. Returns the logits for sampling and the metric row.

        `apply_updates=False` and `observer` exist for the frozen-parameter tests; the trainer uses neither.
        """
        value = self.tapes["critic"]["y"].sum()
        delta = self.td_error(x_transition, reward, terminated)
        self.accumulate(self.gradients(delta, native))
        step_critic, l1_critic = self.effective_step("critic", delta, self.traces["critic"])
        step_actor, l1_actor = self.effective_step("actor", delta, self.traces["actor"])
        steps = {"critic": step_critic, "actor": step_actor}
        if observer is not None:
            observer(delta, steps, self.traces)
        if apply_updates:
            self.apply(delta, steps)
        self.advance(x_next, done)
        logits = self.tapes["actor"]["y"]
        zero = torch.zeros_like(delta)
        row = torch.stack((delta, reward, step_critic, step_actor, l1_critic, l1_actor,
                           zero.reshape(()), zero.reshape(()), value))
        return logits, torch.cat((row, logits.flatten()))

    def state_tensors(self):
        """Everything a step mutates, so that graph capture can be made invisible."""
        tensors = []
        for label in LABELS:
            tensors += [*self.params[label], *self.traces[label], *self.tapes[label].values()]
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

    @torch.no_grad()
    def begin(self, x):
        logits = self.learner.begin(torch.as_tensor(x, device=self.device, dtype=self.static.dtype))
        self.pinned_logits.copy_(logits)
        return self.logits


def tangent(blocks, values):
    """Project each block's raw vector onto the tangent of its unit-norm constraint; P in the design's xi."""
    projected = []
    for (_, parameter, axis), value in zip(blocks, values):
        if axis == "row" or axis == "column":
            dim = 1 if axis == "row" else 0
            radial = (value * parameter).sum(dim, keepdim=True) / parameter.square().sum(dim, keepdim=True)
            projected.append(value - radial * parameter)
        else:
            projected.append(value)
    return projected


def block_group(name):
    """Log group of a parameter name."""
    if name.startswith(("first", "second")):
        return name.split(".")[0]
    return {"head.0.weight": "head", "head.0.bias": "bias", "readout_gain": "gain"}[name]


class BoundDiagnostics:
    """Measures the bound terms at the pending transition, without touching training state.

    E, xi, and d log pi and KL use the rule actually in force, so under sgd they read an unbounded step. Trace shares
    are the same quantity under either rule, a budget only under obgd.
    """

    def __init__(self, learner):
        self.learner = learner
        self.blocks = {label: learner.nets[label].blocks() for label in LABELS}
        self.groups = {label: sorted({block_group(name) for name, *_ in self.blocks[label]}) for label in LABELS}
        self.rows = []

    def first_order(self, x_transition, native, reward, terminated):
        """xi's terms before any weights move: both gradients, the pending traces, and the step."""
        learner, net = self.learner, self.learner.nets["critic"]
        peek = net.tape(x_transition)
        delta = reward + learner.gamma * (1.0 - terminated) * peek["y"].sum() - learner.tapes["critic"]["y"].sum()
        grad_here = net.vjp(learner.tapes["critic"], torch.ones_like(peek["y"]))
        grad_next = net.vjp(peek, torch.ones_like(peek["y"]))
        difference = [g - learner.gamma * (1.0 - terminated) * g_next for g, g_next in zip(grad_here, grad_next)]
        projected = tangent(self.blocks["critic"], difference)
        traces = [learner.decay * z + g for z, g in zip(learner.traces["critic"], grad_here)]
        step, _ = learner.effective_step("critic", delta, traces)
        xi = step * sum((z * p).sum() for z, p in zip(traces, projected))
        e_value = torch.stack([p.abs().max() for p in projected]).max()
        return dict(delta=delta, step=step, traces=traces, xi=xi, e_value=e_value)

    def moved_outputs(self, label, amount, traces, x_transition=None):
        """Outputs at x_t, and at x_transition if given, after `amount * traces` and retraction; weights restored."""
        learner, net = self.learner, self.learner.nets[label]
        params = learner.params[label]
        x_t = learner.tapes[label]["first_in"]
        saved = [p.clone() for p in params]
        try:
            for parameter, trace in zip(params, traces):
                parameter.add_(amount * trace)
            net.retract()
            return net.tape(x_t)["y"], None if x_transition is None else net.tape(x_transition)["y"]
        finally:
            for parameter, old in zip(params, saved):
                parameter.copy_(old)

    def measured_delta(self, first, x_transition, reward, terminated, step=None):
        """delta under the retracted update; `step` overrides the rule's step for the convergence test."""
        amount = (first["step"] if step is None else step) * first["delta"]
        value, next_value = self.moved_outputs("critic", amount, first["traces"], x_transition)
        return reward + self.learner.gamma * (1.0 - terminated) * next_value.sum() - value.sum()

    def policy_change(self, delta, native, traces):
        """This update's change in log pi of the action just taken, and KL(old || new) at x_t, summed over dims."""
        learner = self.learner
        step, _ = learner.effective_step("actor", delta, traces)
        y_new, _ = self.moved_outputs("actor", step * delta, traces)
        old = Beta(*beta_concentrations(learner.tapes["actor"]["y"]), validate_args=False)
        new = Beta(*beta_concentrations(y_new), validate_args=False)
        return (new.log_prob(native) - old.log_prob(native)).sum(), kl_divergence(old, new).sum()

    @torch.no_grad()
    def measure(self, x_transition, native, reward, terminated):
        learner = self.learner
        first = self.first_order(x_transition, native, reward, terminated)
        delta = first["delta"]
        after = self.measured_delta(first, x_transition, reward, terminated)
        safe = torch.where(delta == 0, torch.ones_like(delta), delta)
        actor = learner.nets["actor"]
        actor_tape = learner.tapes["actor"]
        score = actor.vjp(actor_tape, actor_cotangent(actor_tape["y"], native, 0.0, torch.zeros_like(delta)))
        e_policy = torch.stack([p.abs().max() for p in tangent(self.blocks["actor"], score)]).max()
        gradient = learner.gradients(delta, native)
        actor_traces = [learner.decay * z + g for z, g in zip(learner.traces["actor"], gradient["actor"])]
        d_logpi, kl = self.policy_change(delta, native, actor_traces)
        row = [first["xi"], (delta - after) / safe, (delta * after < 0).to(delta.dtype), first["e_value"], e_policy,
               d_logpi.abs(), kl, torch.sign(delta) * d_logpi]
        for label in LABELS:
            traces = [learner.decay * z + g for z, g in zip(learner.traces[label], gradient[label])]
            total = sum(z.abs().sum() for z in traces).clamp_min(1e-30)
            row.append(sum((z - p).abs().sum() for z, p in zip(traces, tangent(self.blocks[label], traces))) / total)
            for group in self.groups[label]:
                row.append(sum(z.abs().sum() for z, (name, *_) in zip(traces, self.blocks[label])
                               if block_group(name) == group) / total)
        self.rows.append(torch.stack(row))

    def flush(self):
        """Window summaries as 0-d device tensors; the window's only reduction."""
        if not self.rows:
            return {}
        rows = torch.stack(self.rows)
        self.rows = []
        rows = rows[torch.isfinite(rows).all(1)]  # A diverging run still reports what it measured before that.
        if not rows.numel():
            return {}
        named = {}
        for slot, name in enumerate(("xi_first_order", "xi_measured", "delta_sign_flip", "e_value", "e_policy",
                                     "policy_dlogpi_abs", "policy_kl", "policy_dlogpi_along_delta")):
            if name == "delta_sign_flip":
                named["bound/delta_sign_flip_frac"] = rows[:, slot].mean()
            elif name == "policy_dlogpi_along_delta":
                named["bound/policy_dlogpi_along_delta_mean"] = rows[:, slot].mean()
            else:
                named.update({f"bound/{name}_p50": rows[:, slot].quantile(0.5),
                              f"bound/{name}_p99": rows[:, slot].quantile(0.99),
                              f"bound/{name}_max": rows[:, slot].max()})
        slot = 8
        for label in LABELS:
            named[f"budget/{label}_radial_share"] = rows[:, slot].mean()
            slot += 1
            for group in self.groups[label]:
                named[f"budget/{label}_{group}_share"] = rows[:, slot].mean()
                slot += 1
        return named


class Diverged(FloatingPointError):
    """Nonfinite weights, values or metrics: the run ends here, with its logs closed."""


def assert_finite_parameters(agent):
    if not all(torch.isfinite(parameter).all() for parameter in agent.parameters()):
        raise Diverged("nonfinite parameters")


def interval_metrics(agent, rows, args):
    """Log-time reductions of the metric ring and the slow scalars."""
    named = {}
    column = {name: rows[:, slot] for slot, name in enumerate(RING_COLUMNS)}
    named["stream/delta_mean"] = column["delta"].mean()
    named["stream/delta_std"] = column["delta"].std(unbiased=False)
    named["stream/value_mean"], named["stream/value_min"] = column["value"].mean(), column["value"].min()
    named["stream/value_max"] = column["value"].max()
    delta = column["delta"].abs()
    for name, q in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("p999", 0.999)):
        named[f"stream/delta_abs_{name}"] = delta.quantile(q)
    named["stream/delta_abs_max"] = delta.max()
    named["stream/reward_std"] = column["reward"].std(unbiased=False)
    named["stream/step_critic_mean"], named["stream/step_actor_mean"] = column["step_critic"].mean(), column["step_actor"].mean()
    named["stream/trace_l1_critic"], named["stream/trace_l1_actor"] = column["l1_critic"].mean(), column["l1_actor"].mean()
    for label, kappa in (("critic", args.kappa_value), ("actor", args.kappa_policy)):
        update = update_l1(rows, label)
        named[f"stream/update_l1_{label}_max"], named[f"stream/update_l1_{label}_mean"] = update.max(), update.mean()
        named[f"stream/update_l1_{label}_p50"] = update.quantile(0.5)
        if args.step_rule == "obgd":
            named[f"stream/unclipped_frac_{label}"] = (column[f"step_{label}"] >= args.alpha).float().mean()
        else:
            # What ObGD would have taken on this run's own deltas and traces; the constant step itself is flat.
            would_be = args.alpha / (args.alpha * kappa * delta.clamp_min(1.0) * column[f"l1_{label}"]).clamp_min(1.0)
            named[f"stream/obgd_equivalent_step_{label}_mean"] = would_be.mean()
    alpha, beta = beta_concentrations(rows[:, len(RING_COLUMNS):])
    for name, values in (("alpha", alpha), ("beta", beta)):
        for suffix, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            named[f"policy/{name}_{suffix}"] = values.flatten().quantile(q)
    entropy = (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1)
    named["losses/entropy"] = entropy.mean()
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


def save_final_state(path, agent, obs_norm, rew_norm, global_step, args, diverged=None):
    """Trained weights and normalizer statistics, so that later analysis needs no re-run."""
    torch.save({"actor": {name: value.cpu() for name, value in agent.actor.state_dict().items()},
                "critic": {name: value.cpu() for name, value in agent.critic.state_dict().items()},
                "obs_norm": {"means": obs_norm.means.copy(), "variances": obs_norm.variances.copy(),
                             "counts": obs_norm.counts.copy()},
                "reward_norm": {"returns": rew_norm.returns.copy(), "means": rew_norm.means.copy(),
                                "variances": rew_norm.variances.copy(), "counts": rew_norm.counts.copy()},
                "global_step": global_step, "args": vars(args), "diverged": diverged}, path)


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
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        writer.add_text("rule", f"step_rule={args.step_rule} trace_lambda={args.trace_lambda}; S0's contract; one env, no warmup")
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs).to(device)
        compile_start = time.perf_counter()
        normalize_matrices = agent.normalize_matrices
        if args.compile:  # The control's first retraction runs compiled too, and init must match it bit for bit.
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()
        obs_shape = envs.single_observation_space.shape
        learner = StreamLearner(agent, args)
        runner = StepRunner(learner, step_mode(args), args.log_interval_steps)
        compile_seconds = time.perf_counter() - compile_start
        diagnostics = BoundDiagnostics(learner) if args.diag_interval_steps else None
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        raw_obs, _ = envs.reset(seed=args.seed)
        next_obs_np = obs_norm.normalize(raw_obs)
        logits = runner.begin(next_obs_np)
        global_step = 0
        interval_start, interval_step = time.perf_counter(), 0
        writer.add_scalar("timing/setup_s", interval_start - start_time, 0)
        writer.add_scalar("timing/compile_s", compile_seconds, 0)

        def log_interval():
            nonlocal interval_start, interval_step
            count = global_step - interval_step
            if not count:
                return
            with torch.no_grad():
                rows = runner.ring[:count]
                finite_rows = torch.isfinite(rows).all(1)
                named = interval_metrics(agent, rows[finite_rows], args) if finite_rows.any() else {}
                named.update(diagnostics.flush() if diagnostics is not None else {})
            logged = gather_metrics(named) if named else {}
            for name, value in logged.items():
                if np.isfinite(value):
                    writer.add_scalar(name, value, global_step)
            writer.add_scalar("stream/reward_norm_std", float(np.sqrt(rew_norm.variances[0])), global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
            writer.add_scalar("charts/interval_SPS", count / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (now - start_time))}")
            interval_start, interval_step = time.perf_counter(), global_step
            runner.ring_index.zero_()
            # Last, so that the interval's finite measurements are in the log before the run ends.
            assert_finite_parameters(agent)
            if not finite_rows.all():
                raise Diverged("nonfinite values in the metric ring")
            bad = sorted(name for name, value in logged.items() if not np.isfinite(value))
            if bad:
                raise Diverged(f"nonfinite metrics: {', '.join(bad[:5])}")

        diverged = None
        try:
            while global_step < args.total_timesteps:
                if args.wall_limit_s is not None and time.perf_counter() - entered >= args.wall_limit_s:
                    print(f"wall limit reached at global_step={global_step}")
                    break
                for _ in range(min(args.log_interval_steps - (global_step - interval_step),
                                   args.total_timesteps - global_step, 256)):
                    with timer.span("rollout", use_cuda=False):
                        # A nonfinite delta reaches both heads in its own step, so the logits see any blowup.
                        if not np.isfinite(logits).all():
                            raise Diverged("nonfinite policy logits")
                        native, host_action = sample_actions(logits, sampler)
                        if not np.isfinite(host_action).all():
                            raise Diverged("nonfinite actions")
                        action = host_action.reshape((args.num_envs,) + agent.action_shape)
                    with timer.span("env", use_cuda=False):
                        raw_obs, raw_reward, terms, truncs, infos = envs.step(action)
                    with timer.span("normalize_transfer", use_cuda=False):
                        reward, next_obs_np, transition_obs = normalize_transition(
                            obs_norm, rew_norm, raw_obs, raw_reward, terms, truncs, infos)
                        done_step = np.logical_or(terms, truncs)
                        runner.stage(next_obs_np[0], transition_obs[0], native[0], reward[0], float(terms[0]), float(done_step[0]))
                    if diagnostics is not None and global_step % args.diag_interval_steps < args.diag_window:
                        with timer.span("diagnostics", use_cuda=False):
                            diagnostics.measure(
                                torch.as_tensor(transition_obs, device=device),
                                torch.as_tensor(native.copy(), device=device),
                                torch.as_tensor(float(reward[0]), device=device, dtype=torch.float32),
                                torch.as_tensor(float(terms[0]), device=device, dtype=torch.float32))
                    with timer.span("update", use_cuda=False):
                        logits = runner.step()
                    global_step += args.num_envs
                    for info in infos.get("final_info", ()):
                        if info and "episode" in info:
                            episode_return = float(info["episode"]["r"])
                            print(f"global_step={global_step}, episodic_return={episode_return}")
                            writer.add_scalar("charts/episodic_return", episode_return, global_step)
                            writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                if global_step - interval_step >= args.log_interval_steps:
                    log_interval()
            log_interval()
        except Diverged as error:
            diverged = f"diverged at global_step={global_step}: {error}"
            try:
                log_interval()
            except Diverged:
                pass  # The same failure; the interval's finite measurements are already written.
            print(diverged)
            writer.add_text("diverged", diverged, global_step)
            writer.add_scalar("stream/diverged_at_step", global_step, global_step)
        save_final_state(f"runs/{run_name}/final_state.pt", agent, obs_norm, rew_norm, global_step, args, diverged)
    finally:
        resources.close()


if __name__ == "__main__":
    main()
