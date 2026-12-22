# SepClip Stream Update Credit v6: v3's streaming Intentional AC (rule, network, Beta k), as K independent replicas in one process,
# plus update credit on the actor. It scores recent actions by whether the updates their data produced are confirmed or reversed by
# what followed: e_upd <- rho e_upd + Delta_theta_t over learner time (never reset at an episode end), where Delta_theta_t is the flat
# actor update committed this step BEFORE the unit-norm retraction. Before planning each actor update, s_t = <g_t, e_upd_{t-1}> with
# g_t = delta_hat_t * trace_t / rms_t, the direction v3 steps along before its Intentional step size. s_t gets its own running RMS
# and clip (RMS_BETA, CLIP_MULT, as v3 treats delta) to s_hat, and the actor's processed delta becomes delta_hat + beta s_hat.
# beta = 0 is v3 exactly. The critic is v3's. Hypothesis: agreement with the update history is a lower-variance credit signal than
# one TD error, so reweighting by it raises return at 8M. Sign note: delta_hat + beta s_hat = delta_hat (1 + beta <dir, e> / rms_s)
# before the clip, so the gain grows when the trace aligns with past updates, whatever the sign of delta.
# Replicas: every learner tensor has a leading replica axis (bmm through the hand forward and VJP). One captured graph steps all K
# with v3's kernel count. Replica i uses env, init and sampler seed seed+i and its own normalizer rows. It writes its own run dir.
# beta = 0 is v3's rule (FP64 parity 1e-10), not v3's bitwise FP32 trajectory: bmm and mm round differently, so treat it as a v3 seed.
# A replica whose logits or weights go nonfinite is retired (zero logits, no further logs); the job fails only when all K have.
# The process dir's bare charts/episodic_return is the best live replica's last-10 mean, so live autocull culls only if every arm lags.
import math
import os
import random
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.distributions import Beta, kl_divergence
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import BetaHeadGraph
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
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
RULE = "update_credit_v6"
OBS_NORM_STATE = ("means", "variances", "counts")
REWARD_NORM_STATE = ("returns", "means", "variances", "counts")
CHECKPOINT_KEYS = frozenset(("actor", "critic", "optimizer", "sigma_form", "source_commit", "rule", "obs_norm", "reward_norm",
                             "global_step", "args", "midstream", "training_wall_s"))
HISTORY = 32  # Past states in the sampled Eq. 9 aggregate; (gamma lambda)^32 is about 6e-4.
# Columns of the per-step, per-replica metric ring written inside the step graph; raw y follows them.
PER_HEAD = ("step", "step_literal_eq11", "trace_l1", "update_l1", "processed_delta", "sigma_hat", "grad_energy",
            "trace_energy", "delta_rms", "delta_clipped")
CREDIT_COLUMNS = ("credit_s", "credit_s_rms", "credit_s_hat", "credit_s_clipped", "credit_delta_hat", "credit_e_upd_norm")
RING_COLUMNS = ("delta", "reward", "value", "delta_abs_ema", *(f"{name}_{label}" for label in LABELS for name in PER_HEAD),
                *CREDIT_COLUMNS)
DEFAULT_BETAS = (0.0, 0.25, 0.5, 1.0, 0.5, 1.0, 2.0, 1.0)
DEFAULT_RHOS = (0.99, 0.99, 0.99, 0.99, 0.999, 0.999, 0.999, 0.9999)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment; replica i uses seed + i for its env, initial weights and sampler"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """CUDA is required; the flag exists to fail loudly when disabled"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """environment steps PER REPLICA"""
    replicas: int = 8
    """independent streaming learners in this process, each on its own single-env stream"""
    eta_actor: float = 0.05
    """intended log-prob change scale (source default)"""
    eta_value: float = 0.5
    """intended fraction of the TD error (source default)"""
    concentration_k: float = 4.0
    """k in alpha = 1 + k softplus(y_a), beta = 1 + k softplus(y_b); larger is quieter"""
    credit_betas: tuple[float, ...] = field(default_factory=lambda: DEFAULT_BETAS)
    """per-replica weight of s_hat in the actor's processed delta; 0 is v3"""
    credit_rhos: tuple[float, ...] = field(default_factory=lambda: DEFAULT_RHOS)
    """per-replica decay of the committed-update trace e_upd"""

    # Execution controls
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync for other continuous environments"""
    env_threads: int = 2
    """maximum physics threads for the K replica envs"""
    compile: bool = True
    """compile the step"""
    compile_mode: str = "reduce-overhead"
    """reduce-overhead: one captured CUDA graph per step; default: Inductor without capture"""
    wall_limit_s: float | None = None
    """save the checkpoint, close logs and exit 0 once this many seconds have passed since the process entered main, compile included"""
    resume_from: str | None = None
    """a v6 final_state.pt with the same replicas, betas, rhos and k (exact continuation); anything else is refused"""
    log_interval_steps: int = 16384
    """steps per replica between metric logs; also the length of the on-device metric ring"""
    diag_interval_steps: int = 131072
    """steps between sampled diagnostics, which never touch training state; 0 disables them"""
    diag_window: int = 256
    """consecutive steps measured per diagnostic window"""


def validate_args(args):
    args.credit_betas, args.credit_rhos = tuple(float(b) for b in args.credit_betas), tuple(float(r) for r in args.credit_rhos)
    if args.replicas < 1:
        raise ValueError("replicas must be positive")
    if len(args.credit_betas) != args.replicas or len(args.credit_rhos) != args.replicas:
        raise ValueError(f"--credit-betas and --credit-rhos need {args.replicas} entries each, one per replica")
    if not all(math.isfinite(b) for b in args.credit_betas):
        raise ValueError("credit betas must be finite")
    if not all(0.0 <= r < 1.0 for r in args.credit_rhos):
        raise ValueError("credit rhos must be in [0, 1)")
    if args.compile_mode not in ("reduce-overhead", "default"):
        raise ValueError(f"unknown compile mode: {args.compile_mode!r}")
    if args.log_interval_steps <= 0:
        raise ValueError("log_interval_steps must be positive")
    if args.diag_interval_steps and not 0 < args.diag_window <= args.diag_interval_steps:
        raise ValueError("diag_window must fit inside diag_interval_steps")
    if args.eta_actor <= 0.0 or args.eta_value <= 0.0:
        raise ValueError("eta must be positive")
    if not 0.0 < args.concentration_k < math.inf:
        raise ValueError("concentration_k must be positive and finite")
    if not args.cuda:
        raise ValueError("the stream trainer requires CUDA")
    return args


def variant_tag(beta, rho):
    return f"b{beta:g}_rho{rho:g}"


def replica_run_name(args, index, timestamp):
    """`{env}__{variant}__{seed}__{ts}`, the form scripts/_runs.py parses; the variant field never holds `__`."""
    tag = variant_tag(args.credit_betas[index], args.credit_rhos[index])
    return f"{args.env_id}__{args.exp_name}_r{index}_{tag}__{args.seed + index}__{timestamp}"


def make_training_env(args, run_name):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(args.env_id, args.replicas, backend=backend,
                                  num_threads=min(args.env_threads, args.replicas), run_name=run_name)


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


def unit_vjp(unit, norm, p):
    """Cotangent through x -> x / max(|x|, eps), matching autograd of F.normalize on both sides of eps."""
    return (p - (norm > UNIT_EPS) * unit * (unit * p).sum(-1, keepdim=True)) / norm


class ResidualMLP(nn.Module):
    """v3's network for one replica. Only built for its initializer: training reads the stacked copy in ReplicaMLP."""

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


class Agent(nn.Module):
    """One replica's v3 agent, built for its initial weights and action bounds."""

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


class ReplicaMLP:
    """K ResidualMLPs as stacked (K, *shape) tensors; inputs are (K, B, in). The forward and VJP are v3's with a batch axis."""

    def __init__(self, modules):
        per_replica = [module.blocks() for module in modules]
        self.names = [name for name, _, _ in per_replica[0]]
        self.axes = [axis for _, _, axis in per_replica[0]]
        self.params = tuple(torch.stack([blocks[slot][1].detach() for blocks in per_replica]).contiguous()
                            for slot in range(len(self.names)))
        self.w = dict(zip(self.names, self.params))
        self.in_dim = modules[0].first[0].in_dim
        self.out_dim = modules[0].head[0].out_features

    def blocks(self):
        return list(zip(self.names, self.params, self.axes))

    def _branch_forward(self, prefix, x, tape):
        w = self.w
        phi, phi_g, phi_u = situ_glu_partials(x @ w[f"{prefix}.0.gate.weight"].mT, x @ w[f"{prefix}.0.up.weight"].mT)
        s = phi @ w[f"{prefix}.0.down.weight"].mT
        norm = s.norm(2, -1, keepdim=True).clamp_min(UNIT_EPS)
        unit = s / norm
        tape.update({f"{prefix}_in": x, f"{prefix}_phi": phi, f"{prefix}_phi_g": phi_g, f"{prefix}_phi_u": phi_u,
                     f"{prefix}_unit": unit, f"{prefix}_norm": norm})
        return unit

    def _branch_vjp(self, tape, prefix, p_unit):
        w = self.w
        x, phi = tape[f"{prefix}_in"], tape[f"{prefix}_phi"]
        p_s = unit_vjp(tape[f"{prefix}_unit"], tape[f"{prefix}_norm"], p_unit)
        r = p_s @ w[f"{prefix}.0.down.weight"]
        r_g, r_u = r * tape[f"{prefix}_phi_g"], r * tape[f"{prefix}_phi_u"]
        return ((r_g.mT @ x, r_u.mT @ x, p_s.mT @ phi),
                r_g @ w[f"{prefix}.0.gate.weight"] + r_u @ w[f"{prefix}.0.up.weight"])

    def tape(self, x):
        """One forward, as a dict of everything the VJP needs; the output is `y`, (K, B, out)."""
        tape = {}
        h = self._branch_forward("first", x, tape)
        b = self._branch_forward("second", 8.0 * h, tape)
        direction = h + b
        direction_norm = direction.norm(2, -1, keepdim=True).clamp_min(UNIT_EPS)
        unit = direction / direction_norm
        base = torch.baddbmm(self.w["head.0.bias"][:, None, :], 8.0 * unit, self.w["head.0.weight"].mT)
        y = self.w["readout_gain"][:, None, :] * base
        tape.update(direction_unit=unit, direction_norm=direction_norm, base=base, y=y)
        return tape

    def vjp(self, tape, q):
        """d(q^T y)/dparameters per replica, (K, *shape) in `blocks()` order. Pinned to autograd by v3's tests via parity."""
        scaled = q * self.w["readout_gain"][:, None, :]
        p_direction = unit_vjp(tape["direction_unit"], tape["direction_norm"], 8.0 * (scaled @ self.w["head.0.weight"]))
        d_second, p_second_in = self._branch_vjp(tape, "second", p_direction)
        d_first, _ = self._branch_vjp(tape, "first", p_direction + 8.0 * p_second_in)
        return (*d_first, *d_second, scaled.mT @ (8.0 * tape["direction_unit"]), scaled.sum(1), (q * tape["base"]).sum(1))

    @torch.no_grad()
    def retract(self):
        """Unit-L2 matrices: gate and up rows, down columns, head rows. V4's rule, per replica."""
        for weight, axis in zip(self.params, self.axes):
            if axis is not None:
                weight.div_(torch.linalg.vector_norm(weight, dim=-1 if axis == "row" else -2, keepdim=True))


class ReplicaAgent:
    """K agents' weights, stacked; replica i is exactly the Agent built from seed i."""

    def __init__(self, agents):
        first = agents[0]
        self.replicas = len(agents)
        self.action_shape, self.action_dim = first.action_shape, first.action_dim
        for name in ("action_low", "action_high", "action_scale", "log_action_scale"):
            setattr(self, name, getattr(first, name))
        self.critic = ReplicaMLP([agent.critic for agent in agents])
        self.actor = ReplicaMLP([agent.actor for agent in agents])

    def parameters(self):
        return (*self.critic.params, *self.actor.params)

    @torch.no_grad()
    def normalize_matrices(self):
        self.actor.retract()
        self.critic.retract()


def build_agent(envs, seeds, device, dtype):
    """Replica i draws v3's initializer under torch.manual_seed(seeds[i]); the stacked weights are then retracted."""
    agents = []
    for seed in seeds:
        torch.manual_seed(seed)
        agents.append(Agent(envs).to(device, dtype=dtype))
    agent = ReplicaAgent(agents)
    agent.normalize_matrices()
    return agent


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
    """What the host sampler's 1 + softplus must receive to reproduce beta_concentrations(y, k); see v3."""
    if k == 1.0:
        return y
    s = k * F.softplus(y)
    return s + torch.log(-torch.expm1(-s))


def actor_cotangent(y, native, tau, sign, k):
    """Cotangent on y of log pi(native) + tau sign H; `sign` broadcasts against y."""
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
    """v3's IntentionalHead with a replica axis: flat vectors are (K, P), scalars and counters (K,)."""

    STATE = ("rms_ema", "trace", "sigma", "clip_ema_sq", "delta_abs_ema", "t_step", "clip_t", "norm_t")

    def __init__(self, params, eta, normalize_delta, decay=GAMMA * TRACE_LAMBDA):
        if not 0.0 < decay < 1.0:
            raise ValueError("decay must be in (0, 1)")
        self.params, self.eta, self.normalize_delta, self.decay = tuple(params), eta, normalize_delta, decay
        like = self.params[0]
        self.replicas = like.shape[0]
        self.sizes = [p[0].numel() for p in self.params]
        self.shapes = [p.shape for p in self.params]
        self.rms_ema = like.new_zeros((self.replicas, sum(self.sizes)))
        self.trace = like.new_zeros((self.replicas, sum(self.sizes)))
        self.sigma, self.clip_ema_sq, self.delta_abs_ema = (torch.zeros(self.replicas, dtype=torch.float64, device=like.device)
                                                            for _ in range(3))
        self.t_step, self.clip_t, self.norm_t = (torch.zeros(self.replicas, dtype=torch.long, device=like.device)
                                                 for _ in range(3))

    def flatten(self, blocks):
        return torch.cat([block.reshape(self.replicas, -1) for block in blocks], dim=1)

    def unflatten(self, flat):
        return [part.reshape(shape) for part, shape in zip(flat.split(self.sizes, dim=1), self.shapes)]

    def state_tensors(self):
        return [getattr(self, name) for name in self.STATE]

    def state_dict(self):
        return {name: getattr(self, name).detach().cpu().clone() for name in self.STATE}

    @torch.no_grad()
    def load_state_dict(self, saved):
        for name in self.STATE:
            getattr(self, name).copy_(saved[name])

    def process_delta(self, delta):
        """optimizer.py l53-75: clip against an EMA that already holds delta, then the actor's scale. delta is (K,)."""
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

    def direction_plan(self, gradient):
        """optimizer.py l77-122: the preconditioned trace and the Intentional step size, before any delta."""
        t_step = self.t_step + 1
        dtype = gradient.dtype
        squared = gradient.square()
        rms_ema = RMS_BETA * self.rms_ema + (1.0 - RMS_BETA) * squared
        rms = (rms_ema / bias_correction(t_step, RMS_BETA).to(dtype)[:, None]).sqrt() + RMS_EPS
        trace = self.decay * self.trace + gradient
        direction = trace / rms
        grad_energy = (squared / rms).sum(-1).double()
        trace_energy = (trace * direction).sum(-1).double()
        sigma = self.sigma + (1.0 - self.decay) * (grad_energy - self.sigma)
        sigma_hat = sigma / bias_correction(t_step, self.decay)
        step = self.eta / (sigma_hat * trace_energy).sqrt().clamp_min(STEP_FLOOR)
        # Eq. 11's discounted sum, which the Algorithm's normalized EMA is not. Logged, never applied.
        step_literal_eq11 = self.eta / (sigma / (1.0 - self.decay) * trace_energy).sqrt().clamp_min(STEP_FLOOR)
        return dict(t_step=t_step, rms_ema=rms_ema, rms=rms, trace=trace, direction=direction, sigma=sigma,
                    sigma_hat=sigma_hat, grad_energy=grad_energy, trace_energy=trace_energy, step=step,
                    step_literal_eq11=step_literal_eq11, direction_l1=direction.abs().sum(-1), trace_l1=trace.abs().sum(-1))

    def finish(self, plan, applied):
        """The update at the applied processed delta: Delta_theta = step * applied * direction, before retraction."""
        amount = (plan["step"] * applied).to(plan["direction"].dtype)
        update = amount[:, None] * plan["direction"]
        return dict(plan, processed_delta=applied, amount=amount, update=update, update_l1=amount.abs() * plan["direction_l1"])

    def plan(self, gradient, delta):
        """optimizer.py l77-133 without side effects."""
        plan = dict(self.direction_plan(gradient), **self.process_delta(delta))
        return self.finish(plan, plan["processed_delta"])

    def commit(self, plan):
        for name in self.STATE:
            getattr(self, name).copy_(plan[name])
        for parameter, part in zip(self.params, plan["update"].split(self.sizes, dim=1)):
            parameter.add_(part.reshape(parameter.shape))

    def clear(self, live):
        """Only the eligibility trace ends with an episode; RMS, sigma, EMAs and counters persist. live is (K,)."""
        self.trace.mul_(live[:, None])


class CreditHead(IntentionalHead):
    """The actor's head with update credit: delta_hat + beta s_hat, s = <delta_hat direction, e_upd>, e_upd <- rho e_upd + update."""

    STATE = IntentionalHead.STATE + ("e_upd", "s_ema_sq", "s_t")

    def __init__(self, params, eta, betas, rhos, decay=GAMMA * TRACE_LAMBDA):
        super().__init__(params, eta, normalize_delta=True, decay=decay)
        like = self.params[0]
        if len(betas) != self.replicas or len(rhos) != self.replicas:
            raise ValueError("one beta and one rho per replica")
        self.beta = torch.tensor(betas, dtype=torch.float64, device=like.device)
        self.rho = torch.tensor(rhos, dtype=like.dtype, device=like.device)[:, None]
        self.e_upd = torch.zeros_like(self.trace)
        self.s_ema_sq = torch.zeros(self.replicas, dtype=torch.float64, device=like.device)
        self.s_t = torch.zeros(self.replicas, dtype=torch.long, device=like.device)

    def credit(self, direction, delta_hat):
        """s_t = <g_t, e_upd_{t-1}>, g_t = delta_hat direction; RMS-normalized and clipped as process_delta treats delta."""
        s = delta_hat * (direction * self.e_upd).sum(-1).double()
        s_t = self.s_t + 1
        s_ema_sq = RMS_BETA * self.s_ema_sq + (1.0 - RMS_BETA) * s.square()
        s_rms = (s_ema_sq / bias_correction(s_t, RMS_BETA)).sqrt()
        cap = CLIP_MULT * s_rms
        s_hat = torch.min(torch.max(s, -cap), cap) / s_rms.clamp_min(NORM_FLOOR)
        return dict(s=s, s_t=s_t, s_ema_sq=s_ema_sq, s_rms=s_rms, s_hat=s_hat, s_clipped=(s.abs() > cap).double())

    def plan(self, gradient, delta):
        plan = dict(self.direction_plan(gradient), **self.process_delta(delta))
        delta_hat = plan["processed_delta"]
        plan.update(self.credit(plan["direction"], delta_hat), delta_hat=delta_hat)
        plan = self.finish(plan, delta_hat + self.beta * plan["s_hat"])
        plan["e_upd"] = self.rho * self.e_upd + plan["update"]
        return plan


class StreamLearner:
    """Traces, tapes and optimizer state for K streams; `step` is the whole per-transition update of every replica."""

    def __init__(self, agent, args):
        self.agent, self.gamma, self.decay, self.tau = agent, GAMMA, GAMMA * TRACE_LAMBDA, ENTROPY_TAU
        self.replicas = agent.replicas
        self.k = args.concentration_k
        self.nets = {label: getattr(agent, label) for label in LABELS}
        self.params = {label: net.params for label, net in self.nets.items()}
        self.etas = {"critic": args.eta_value, "actor": args.eta_actor}
        self.heads = {"critic": IntentionalHead(self.params["critic"], args.eta_value, normalize_delta=False),
                      "actor": CreditHead(self.params["actor"], args.eta_actor, args.credit_betas, args.credit_rhos)}
        like = self.params["critic"][0]
        self.tapes = {}
        with torch.no_grad():
            for label, net in self.nets.items():
                self.tapes[label] = {name: torch.zeros_like(value)
                                     for name, value in net.tape(like.new_ones((self.replicas, 1, net.in_dim))).items()}

    def _advance_network(self, label, x):
        stored = self.tapes[label]
        for name, value in self.nets[label].tape(x).items():
            stored[name].copy_(value)

    @torch.no_grad()
    def begin(self, x):
        """Start of every stream at x, (K, d): no trace; tapes under the initial weights. Returns the sampler's (K, 2A) logits."""
        for label in LABELS:
            self.heads[label].trace.zero_()
            self._advance_network(label, x[:, None])
        return sampler_logits(self.tapes["actor"]["y"][:, 0], self.k)

    def td_error(self, x_transition, reward, terminated):
        """(K,) delta under the weights that produced the critic's tape; a truncation bootstraps from x_transition."""
        peek = self.nets["critic"].tape(x_transition)
        return reward + self.gamma * (1.0 - terminated) * peek["y"].sum((1, 2)) - self.tapes["critic"]["y"].sum((1, 2))

    def gradients(self, delta, native):
        critic_y, actor_y = self.tapes["critic"]["y"], self.tapes["actor"]["y"]
        sign = torch.sign(delta)[:, None, None]
        return {"critic": self.nets["critic"].vjp(self.tapes["critic"], torch.ones_like(critic_y)),
                "actor": self.nets["actor"].vjp(self.tapes["actor"], actor_cotangent(actor_y, native, self.tau, sign, self.k))}

    def plans(self, delta, native):
        gradients = self.gradients(delta, native)
        return {label: self.heads[label].plan(self.heads[label].flatten(gradients[label]), delta) for label in LABELS}

    def advance(self, x_next, done):
        live = 1.0 - done
        for label in LABELS:
            self.heads[label].clear(live)
            self._advance_network(label, x_next)

    @torch.no_grad()
    def step(self, x_next, x_transition, native, reward, terminated, done, observer=None):
        """One transition per replica: x (K, 1, d), native (K, 1, A), scalars (K,). Returns (K, 2A) logits and (K, C) rows."""
        value = self.tapes["critic"]["y"].sum((1, 2))
        delta = self.td_error(x_transition, reward, terminated)
        plans = self.plans(delta, native)
        if observer is not None:
            observer(delta, plans)
        for label in LABELS:
            self.heads[label].commit(plans[label])
        self.agent.normalize_matrices()
        self.advance(x_next, done)
        y = self.tapes["actor"]["y"]
        dtype = y.dtype
        actor = plans["actor"]
        row = [delta, reward, value, actor["delta_abs_hat"].to(dtype)]
        row += [plans[label][name].to(dtype) for label in LABELS for name in PER_HEAD]
        row += [actor[name].to(dtype) for name in ("s", "s_rms", "s_hat", "s_clipped", "delta_hat")]
        row.append(torch.linalg.vector_norm(actor["e_upd"], dim=-1).to(dtype))
        return sampler_logits(y[:, 0], self.k), torch.cat((torch.stack(row, dim=1), y.flatten(1)), dim=1)

    def state_tensors(self):
        tensors = []
        for label in LABELS:
            tensors += [*self.params[label], *self.heads[label].state_tensors(), *self.tapes[label].values()]
        return tensors

    @torch.no_grad()
    def load_state_tensors(self, saved):
        for tensor, value in zip(self.state_tensors(), saved):
            tensor.copy_(value)


class StepRunner:
    """One pinned (K, .) staging buffer, one launch and one (K, 2A) logits read per environment step of all replicas."""

    def __init__(self, learner, mode, ring_length):
        if mode not in ("eager", "compiled", "captured"):
            raise ValueError(f"unknown step mode: {mode!r}")
        self.learner, self.mode = learner, mode
        like = learner.params["critic"][0]
        self.device, dtype = like.device, like.dtype
        K = self.replicas = learner.replicas
        self.dim_x = learner.nets["critic"].in_dim
        self.dim_a = learner.nets["actor"].out_dim // 2
        size = 2 * self.dim_x + self.dim_a + 3
        self.pinned = torch.zeros((K, size), dtype=dtype, pin_memory=True)
        array = self.pinned.numpy()
        d, a = self.dim_x, self.dim_a
        self._x_next, self._x_transition = array[:, :d], array[:, d:2 * d]
        self._native, self._scalars = array[:, 2 * d:2 * d + a], array[:, 2 * d + a:]
        self.static = torch.zeros((K, size), dtype=dtype, device=self.device)
        self.pinned_logits = torch.zeros((K, 2 * a), dtype=dtype, pin_memory=True)
        self.logits = self.pinned_logits.numpy()
        self.ring = torch.zeros((ring_length, K, len(RING_COLUMNS) + 2 * a), dtype=dtype, device=self.device)
        self.ring_index = torch.zeros((), dtype=torch.long, device=self.device)
        self._index_view = self.ring_index.view(1)
        self._event = torch.cuda.Event()
        self._graph = None
        self._step = self._packed if mode == "eager" else graph_compile(self._packed)
        if mode == "captured":
            self._capture()

    def _packed(self, static):
        d, a = self.dim_x, self.dim_a
        return self.learner.step(static[:, None, :d], static[:, None, d:2 * d], static[:, None, 2 * d:2 * d + a],
                                 static[:, 2 * d + a], static[:, 2 * d + a + 1], static[:, 2 * d + a + 2])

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
        self.learner.begin(self.static.new_ones((self.replicas, self.dim_x)))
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
        """(K, d), (K, d), (K, A) arrays and (K,) scalars."""
        self._x_next[:] = x_next
        self._x_transition[:] = x_transition
        self._native[:] = native
        self._scalars[:, 0], self._scalars[:, 1], self._scalars[:, 2] = reward, terminated, done

    def step(self):
        """Run the staged transitions; the returned logits array is permanent and overwritten by the next call."""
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


class ReplicaBetaSampler:
    """The fused Beta head's two native calls around one `rng.beta` per replica, each replica with its own generator.

    make_beta_sampler's single generator would couple replicas: Beta draws are rejection-sampled, so how much of the stream one
    row consumes depends on its concentrations, and every later row's noise would depend on earlier replicas' policies. Per-replica
    generators keep replica i's noise a function of its own seed (seed + i) alone; at K = 1 the stream is v3's bit for bit.
    """

    def __init__(self, act_dim, low, high, seeds):
        self.graph = BetaHeadGraph(len(seeds), act_dim, low, high)
        self.rngs = [np.random.default_rng(seed) for seed in seeds]
        self.draw = np.empty((len(seeds), act_dim), dtype=np.float64)

    def __call__(self, logits):
        alpha, beta = self.graph.concentration(logits)
        for index, rng in enumerate(self.rngs):
            self.draw[index] = rng.beta(alpha[index], beta[index])
        return self.graph.rescale(self.draw)

    def state(self):
        return [rng.bit_generator.state for rng in self.rngs]

    def restore(self, states):
        for rng, state in zip(self.rngs, states):
            rng.bit_generator.state = state


def tangent(blocks, values):
    """Project each (K, *shape) block onto the tangent of its unit-norm constraint, per replica."""
    projected = []
    for (_, parameter, axis), value in zip(blocks, values):
        if axis is None:
            projected.append(value)
            continue
        dim = -1 if axis == "row" else -2
        radial = (value * parameter).sum(dim, keepdim=True) / parameter.square().sum(dim, keepdim=True)
        projected.append(value - radial * parameter)
    return projected


def block_group(name):
    if name.startswith(("first", "second")):
        return name.split(".")[0]
    return {"head.0.weight": "head", "head.0.bias": "bias", "readout_gain": "gain"}[name]


def rsum(value):
    """Per-replica sum over everything but the leading axis."""
    return value.flatten(1).sum(1)


def dot(left, right):
    return sum(rsum(a * b) for a, b in zip(left, right))


def beta_log_prob(y, native, k):
    """In FP64 from the FP32 outputs: these are differences of nearby values, which FP32 reduces to rounding noise."""
    return Beta(*beta_concentrations(y.double(), k), validate_args=False).log_prob(native.double()).sum(-1)


class BoundDiagnostics:
    """v3's measurements of what the pending update really does, for all replicas at once; never touches training state.

    The episode history is a fixed (K, HISTORY - 1) window with a validity mask, cleared per replica at its own episode ends,
    so replicas with different boundaries still batch. Masked rows are computed and given zero weight.
    """

    MEAN_ONLY = ("delta_sign_flip_frac", "policy_dlogpi_along_delta_mean")

    def __init__(self, learner):
        self.learner = learner
        self.blocks = {label: learner.nets[label].blocks() for label in LABELS}
        self.groups = {label: sorted({block_group(name) for name, *_ in self.blocks[label]}) for label in LABELS}
        self.rows = []
        like = learner.params["critic"][0]
        K, d, a = learner.replicas, learner.nets["critic"].in_dim, learner.nets["actor"].out_dim // 2
        self.hist_x = like.new_zeros((K, HISTORY - 1, d))
        self.hist_a = like.new_full((K, HISTORY - 1, a), 0.5)
        self.valid = torch.zeros((K, HISTORY - 1), dtype=torch.bool, device=like.device)

    def begin_window(self):
        self.valid.zero_()

    def moved_outputs(self, label, update, x, x_transition=None):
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

    def functional(self, label, plan, gradient, update, actual, change, mask, scale):
        head = self.learner.heads[label]
        raw = head.unflatten(plan["direction"])
        projected = tangent(self.blocks[label], raw)
        amount = scale * plan["amount"]
        intended = scale * self.learner.etas[label] * plan["processed_delta"].to(amount.dtype)
        safe = torch.where(intended == 0, torch.ones_like(intended), intended)
        moved = tangent(self.blocks[label], update)
        cosine = dot(moved, actual) / (dot(moved, moved).sqrt() * dot(actual, actual).sqrt()).clamp_min(1e-30)
        H = change.shape[1]
        weights = self.learner.decay ** torch.arange(H - 1, -1, -1, device=change.device, dtype=change.dtype) * mask
        now = change[:, -1]
        total = sum(rsum(z.abs()) for z in raw).clamp_min(1e-30)
        name = f"functional/{label}"
        row = {f"{name}_change": now, f"{name}_over_intended": now / safe,
               f"{name}_preretraction_over_intended": amount * dot(gradient, raw) / safe,
               f"{name}_projected_over_intended": amount * dot(gradient, projected) / safe,
               f"{name}_aggregate_over_intended": (weights * change.square()).sum(-1).sqrt() / safe.abs(),
               f"{name}_projected_actual_cos": cosine,
               f"{name}_update_l1_raw": sum(rsum(u.abs()) for u in update),
               f"{name}_update_l1_actual": sum(rsum(a.abs()) for a in actual),
               f"budget/{label}_radial_share": sum(rsum((u - p).abs()) for u, p in zip(raw, projected)) / total}
        for group in self.groups[label]:
            row[f"budget/{label}_{group}_share"] = sum(rsum(u.abs()) for u, (n, *_) in zip(raw, self.blocks[label])
                                                       if block_group(n) == group) / total
        return row

    @torch.no_grad()
    def evaluate(self, x_transition, native, reward, terminated, scale=1.0):
        """x_transition (K, 1, d), native (K, 1, A), reward and terminated (K,). Values are (K,) per name."""
        learner = self.learner
        critic, actor = learner.nets["critic"], learner.nets["actor"]
        K = learner.replicas
        x_t = learner.tapes["critic"]["first_in"]
        peek = critic.tape(x_transition)
        continuing = learner.gamma * (1.0 - terminated)
        delta = reward + continuing * peek["y"].sum((1, 2)) - learner.tapes["critic"]["y"].sum((1, 2))
        grad_here = critic.vjp(learner.tapes["critic"], torch.ones_like(peek["y"]))
        grad_next = critic.vjp(peek, torch.ones_like(peek["y"]))
        difference = [g - continuing.view(K, *([1] * (g.dim() - 1))) * g_next for g, g_next in zip(grad_here, grad_next)]
        projected = tangent(self.blocks["critic"], difference)
        actor_tape = learner.tapes["actor"]
        score = actor.vjp(actor_tape, actor_cotangent(actor_tape["y"], native, 0.0, 0.0, learner.k))
        plans = learner.plans(delta, native)
        updates = {label: [scale * plans[label]["amount"].view(K, *([1] * (part.dim() - 1))) * part
                           for part in learner.heads[label].unflatten(plans[label]["direction"])] for label in LABELS}

        states = torch.cat((self.hist_x, x_t), dim=1)
        actions = torch.cat((self.hist_a, native), dim=1)
        mask = torch.cat((self.valid, self.valid.new_ones((K, 1))), dim=1).to(delta.dtype)
        y_old = critic.tape(states)["y"].squeeze(-1)
        y_new, y_next, actual = self.moved_outputs("critic", updates["critic"], states, x_transition)
        after = reward + continuing * y_next.sum((1, 2)) - y_new[:, -1].sum(-1)
        row = self.functional("critic", plans["critic"], grad_here, updates["critic"], actual, y_new.squeeze(-1) - y_old,
                              mask, scale)

        log_old = beta_log_prob(actor.tape(states)["y"], actions, learner.k)
        pi_new, _, pi_actual = self.moved_outputs("actor", updates["actor"], states)
        log_change = (beta_log_prob(pi_new, actions, learner.k) - log_old).to(delta.dtype)
        row.update(self.functional("actor", plans["actor"], score, updates["actor"], pi_actual, log_change, mask, scale))
        kl = kl_divergence(Beta(*beta_concentrations(actor_tape["y"].double(), learner.k), validate_args=False),
                           Beta(*beta_concentrations(pi_new[:, -1:].double(), learner.k), validate_args=False)
                           ).sum((1, 2)).to(delta.dtype)
        safe = torch.where(delta == 0, torch.ones_like(delta), delta)
        moved = tangent(self.blocks["critic"], updates["critic"])
        row.update({"bound/xi_first_order": dot(moved, difference) / safe, "bound/xi_measured": (delta - after) / safe,
                    "bound/delta_sign_flip_frac": (delta * after < 0).to(delta.dtype),
                    "bound/e_value": torch.stack([p.abs().flatten(1).amax(1) for p in projected]).amax(0),
                    "bound/e_policy": torch.stack([p.abs().flatten(1).amax(1)
                                                   for p in tangent(self.blocks["actor"], score)]).amax(0),
                    "bound/policy_dlogpi_abs": log_change[:, -1].abs(), "bound/policy_kl": kl,
                    "bound/policy_dlogpi_along_delta_mean": torch.sign(delta) * log_change[:, -1]})
        return row

    @torch.no_grad()
    def measure(self, x_transition, native, reward, terminated, done):
        """done is a (K,) bool tensor: that replica's history ends with this transition."""
        self.rows.append(self.evaluate(x_transition, native, reward, terminated))
        self.hist_x = torch.cat((self.hist_x[:, 1:], self.learner.tapes["critic"]["first_in"]), dim=1)
        self.hist_a = torch.cat((self.hist_a[:, 1:], native), dim=1)
        self.valid = torch.cat((self.valid[:, 1:], self.valid.new_ones((self.valid.shape[0], 1))), dim=1) & ~done[:, None]

    def flush(self):
        """Window summaries as (K,) device tensors; the window's only reduction."""
        if not self.rows:
            return {}
        named = {}
        for name in self.rows[0]:
            values = torch.stack([row[name] for row in self.rows])
            if name.startswith("budget/") or name in (f"bound/{mean}" for mean in self.MEAN_ONLY):
                named[name] = values.mean(0)
            else:
                named.update({f"{name}_p50": values.quantile(0.5, dim=0), f"{name}_p99": values.quantile(0.99, dim=0),
                              f"{name}_max": values.amax(0)})
        self.rows = []
        return named


def finite_replicas(agent):
    """(K,) bool on device: every weight of replica i is finite."""
    return torch.stack([torch.isfinite(p).flatten(1).all(1) for p in agent.parameters()]).all(0)


def interval_metrics(agent, learner, rows):
    """Log-time reductions of the (count, K, C) metric ring and the slow scalars, each (K,)."""
    column = {name: rows[:, :, slot] for slot, name in enumerate(RING_COLUMNS)}
    named = {"stream/delta_mean": column["delta"].mean(0), "stream/delta_std": column["delta"].std(0, unbiased=False),
             "stream/value_mean": column["value"].mean(0), "stream/value_min": column["value"].amin(0),
             "stream/value_max": column["value"].amax(0), "stream/reward_std": column["reward"].std(0, unbiased=False),
             "intentional/delta_abs_ema": column["delta_abs_ema"].mean(0)}
    delta = column["delta"].abs()
    for name, q in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("p999", 0.999)):
        named[f"stream/delta_abs_{name}"] = delta.quantile(q, dim=0)
    named["stream/delta_abs_max"] = delta.amax(0)
    for label in LABELS:
        named[f"stream/step_{label}_mean"] = column[f"step_{label}"].mean(0)
        named[f"stream/trace_l1_{label}"] = column[f"trace_l1_{label}"].mean(0)
        update = column[f"update_l1_{label}"]
        named[f"stream/update_l1_{label}_max"], named[f"stream/update_l1_{label}_mean"] = update.amax(0), update.mean(0)
        named[f"stream/update_l1_{label}_p50"] = update.quantile(0.5, dim=0)
        named[f"intentional/{label}_step_algorithm_mean"] = column[f"step_{label}"].mean(0)
        named[f"intentional/{label}_step_literal_eq11_unapplied_mean"] = column[f"step_literal_eq11_{label}"].mean(0)
        for name in ("sigma_hat", "grad_energy", "trace_energy", "delta_rms"):
            named[f"intentional/{label}_{name}"] = column[f"{name}_{label}"].mean(0)
        named[f"intentional/{label}_delta_clipped_frac"] = column[f"delta_clipped_{label}"].mean(0)
        named[f"intentional/{label}_processed_delta_abs"] = column[f"processed_delta_{label}"].abs().mean(0)
        head = learner.heads[label]
        rms = (head.rms_ema / bias_correction(head.t_step, RMS_BETA).to(head.rms_ema.dtype)[:, None]).sqrt()
        for suffix, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            named[f"intentional/{label}_rms_{suffix}"] = rms.quantile(q, dim=1)
    d_hat, s_hat = column["credit_delta_hat"], column["credit_s_hat"]
    d_c, s_c = d_hat - d_hat.mean(0), s_hat - s_hat.mean(0)
    named.update({"credit/s_rms": column["credit_s_rms"].mean(0), "credit/s_hat_mean": s_hat.mean(0),
                  "credit/s_hat_abs_mean": s_hat.abs().mean(0), "credit/s_pos_frac": (s_hat > 0).to(s_hat.dtype).mean(0),
                  "credit/s_clipped_frac": column["credit_s_clipped"].mean(0),
                  "credit/corr_delta_s": (d_c * s_c).mean(0) / (d_c.square().mean(0) * s_c.square().mean(0)).sqrt().clamp_min(1e-30),
                  "credit/e_upd_norm": column["credit_e_upd_norm"].mean(0)})
    K = rows.shape[1]
    alpha, beta = beta_concentrations(rows[:, :, len(RING_COLUMNS):], learner.k)
    for name, values in (("alpha", alpha), ("beta", beta)):
        per_replica = values.transpose(0, 1).reshape(K, -1)
        for suffix, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            named[f"policy/{name}_{suffix}"] = per_replica.quantile(q, dim=1)
    named["losses/entropy"] = (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean(0)
    for label, net in zip(LABELS, (agent.critic, agent.actor)):
        named[f"scale/{label}_gain_mean"] = net.w["readout_gain"].mean(1)
        named[f"scale/{label}_gain_max"] = net.w["readout_gain"].abs().amax(1)
        named[f"scale/{label}_bias_abs_mean"] = net.w["head.0.bias"].abs().mean(1)
    return named


def normalize_transition(obs_norm, rew_norm, raw_obs, raw_reward, terms, truncs, infos):
    """V4's order: reward keyed on `terminated`, then final observation before reset observation. Row i is replica i's."""
    reward = rew_norm.normalize(raw_reward, terms)
    next_obs, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
    return reward, next_obs, transition_obs


def atomic_torch_save(payload, path):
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
    """Every replica's simulator state, or None off the native backend."""
    if not hasattr(envs, "_bases"):
        return None
    bases = []
    for base in envs._bases:
        data = base.data
        bases.append({"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "time": float(data.time), "act": data.act.copy(),
                      "qacc_warmstart": data.qacc_warmstart.copy(), "np_random": base.np_random.bit_generator.state})
    return {"bases": bases, "episode_return": envs._episode_returns.copy(), "episode_length": envs._episode_lengths.copy()}


def restore_native_env(envs, saved):
    for index, (base, state) in enumerate(zip(envs._bases, saved["bases"])):
        data = base.data
        data.qpos[:], data.qvel[:], data.act[:], data.qacc_warmstart[:] = (state["qpos"], state["qvel"], state["act"],
                                                                           state["qacc_warmstart"])
        data.time = state["time"]
        base.np_random.bit_generator.state = state["np_random"]
        envs._limits[index]._elapsed_steps = int(saved["episode_length"][index])
    envs._episode_returns[:], envs._episode_lengths[:] = saved["episode_return"], saved["episode_length"]


def save_checkpoint(path, trainer, global_step, training_wall_s):
    """Written atomically after a log flush. Weights are stacked (K, *shape); row i is replica i."""
    agent, learner, runner, diagnostics = trainer.agent, trainer.learner, trainer.runner, trainer.diagnostics
    env = native_env_state(trainer.envs)
    midstream = None if env is None else {
        "tapes": {label: {name: value.cpu().clone() for name, value in learner.tapes[label].items()} for label in LABELS},
        "logits": runner.logits.copy(), "sampler": trainer.sampler.state(), "env": env, "dead": trainer.dead.copy(),
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state()},
        "diag_history": None if diagnostics is None else
        {name: getattr(diagnostics, name).cpu().clone() for name in ("hist_x", "hist_a", "valid")}}
    atomic_torch_save({"actor": {name: value.cpu() for name, value, _ in agent.actor.blocks()},
                       "critic": {name: value.cpu() for name, value, _ in agent.critic.blocks()},
                       "optimizer": {label: learner.heads[label].state_dict() for label in LABELS},
                       "sigma_form": SIGMA_FORM, "source_commit": SOURCE_COMMIT, "rule": RULE,
                       "obs_norm": {name: getattr(trainer.obs_norm, name).copy() for name in OBS_NORM_STATE},
                       "reward_norm": {name: getattr(trainer.rew_norm, name).copy() for name in REWARD_NORM_STATE},
                       "global_step": global_step, "args": vars(trainer.args), "midstream": midstream,
                       "training_wall_s": training_wall_s}, path)


def load_checkpoint(path, args):
    state = torch.load(path, map_location="cpu", weights_only=False)
    missing = sorted(CHECKPOINT_KEYS - set(state))
    if missing:
        raise ValueError(f"{path} is not a v6 checkpoint; missing {missing}")
    if state["source_commit"] != SOURCE_COMMIT or state["sigma_form"] != SIGMA_FORM or state["rule"] != RULE:
        raise ValueError(f"{path} has rule {state['source_commit']}/{state['sigma_form']}/{state['rule']}")
    if state["midstream"] is None:
        raise ValueError(f"{path} has no midstream state (not a native backend run), so it cannot continue exactly")
    for name in ("env_id", "seed", "eta_actor", "eta_value", "concentration_k", "replicas"):
        if state["args"][name] != getattr(args, name):
            raise ValueError(f"--{name} is {getattr(args, name)!r}; the checkpoint was {state['args'][name]!r}")
    for name in ("credit_betas", "credit_rhos"):
        if tuple(state["args"][name]) != tuple(getattr(args, name)):
            raise ValueError(f"--{name} is {getattr(args, name)!r}; the checkpoint was {state['args'][name]!r}")
    step = state["global_step"]
    for label in LABELS:
        saved = state["optimizer"][label]
        expected = (CreditHead if label == "actor" else IntentionalHead).STATE
        if set(saved) != set(expected):
            raise ValueError(f"{label} optimizer state has {sorted(saved)}")
        for name in ("t_step", "clip_t") + (("norm_t", "s_t") if label == "actor" else ()):
            if not bool((saved[name] == step).all()):
                raise ValueError(f"{label} {name}={saved[name].tolist()} disagrees with global_step={step}")
    if bool(state["optimizer"]["critic"]["norm_t"].any()):
        raise ValueError("critic norm_t must stay zero")
    return state


class Trainer:
    """Everything one training segment holds, for all K replicas, and how it starts: fresh, or continuing a v6 checkpoint."""

    def __init__(self, args, run_name, dtype=torch.float32):
        self.args, self.dtype = args, dtype
        self.device = torch.device("cuda")
        seeds = [args.seed + index for index in range(args.replicas)]
        random.seed(args.seed)
        np.random.seed(args.seed)
        self.checkpoint = None if args.resume_from is None else load_checkpoint(args.resume_from, args)
        self.envs = make_training_env(args, run_name)
        compile_start = time.perf_counter()
        self.agent = agent = build_agent(self.envs, seeds, self.device, dtype)
        torch.manual_seed(args.seed)
        self.learner = StreamLearner(agent, args)
        self.runner = StepRunner(self.learner, step_mode(args), args.log_interval_steps)
        self.compile_seconds = time.perf_counter() - compile_start
        self.diagnostics = BoundDiagnostics(self.learner) if args.diag_interval_steps else None
        low, high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        if dtype != torch.float32:
            raise ValueError("the host Beta sampler takes FP32 logits")
        self.sampler = ReplicaBetaSampler(agent.action_dim, low, high, seeds)
        self.obs_norm = VectorObsNorm(args.replicas, self.envs.single_observation_space.shape)
        self.rew_norm = VectorRewardNorm(args.replicas, GAMMA)
        self.timer = PhaseTimer()
        self.global_step = 0
        self.resume_kind = "fresh"
        self.logits = None
        self.dead = np.zeros(args.replicas, dtype=bool)

    def retire(self, mask, reason):
        """Retire the replicas in `mask`; returns those newly retired. Raises once none is left."""
        newly = np.flatnonzero(mask & ~self.dead)
        self.dead |= mask
        for index in newly:
            print(f"replica {index} retired at global_step={self.global_step}: {reason}")
        if self.dead.all():
            raise FloatingPointError(f"every replica has gone nonfinite ({reason})")
        return newly

    def _restore_common(self, state):
        """Exact, in place: the captured graph and the normalizer kernels hold these addresses."""
        for label in LABELS:
            for name, value, _ in self.learner.nets[label].blocks():
                value.copy_(state[label][name])
            self.learner.heads[label].load_state_dict(state["optimizer"][label])
        for norm, names, saved in ((self.obs_norm, OBS_NORM_STATE, state["obs_norm"]),
                                   (self.rew_norm, REWARD_NORM_STATE, state["reward_norm"])):
            for name in names:
                np.copyto(getattr(norm, name), saved[name], casting="no")
        self.global_step = int(state["global_step"])

    def start(self):
        args, state = self.args, self.checkpoint
        if state is None:
            raw_obs, _ = self.envs.reset(seed=args.seed)  # Env i is seeded seed + i.
            self.logits = self.runner.begin(self.obs_norm.normalize(raw_obs))
            return
        self._restore_common(state)
        self._continue_exactly(state["midstream"])

    def _continue_exactly(self, midstream):
        self.resume_kind = "v6_exact"
        self.envs.reset(seed=self.args.seed)
        restore_native_env(self.envs, midstream["env"])
        self.sampler.restore(midstream["sampler"])
        for label in LABELS:
            for name, value in self.learner.tapes[label].items():
                value.copy_(midstream["tapes"][label][name])
        self.runner.restore_logits(midstream["logits"])
        self.dead[:] = midstream["dead"]
        self.logits = self.runner.logits
        if self.diagnostics is not None and midstream["diag_history"] is not None:
            for name, value in midstream["diag_history"].items():
                setattr(self.diagnostics, name, value.to(self.device))
        random.setstate(midstream["rng"]["python"])
        np.random.set_state(midstream["rng"]["numpy"])
        torch.set_rng_state(midstream["rng"]["torch"])
        torch.cuda.set_rng_state(midstream["rng"]["cuda"])

    def transition(self):
        """One environment step and one update of every replica. Returns the step's `infos`."""
        args, timer = self.args, self.timer
        with timer.span("rollout", use_cuda=False):
            if not np.isfinite(self.logits).all():  # rng.beta must never see NaN; a retired stream samples at zero logits
                self.retire(~np.isfinite(self.logits).all(axis=1), "nonfinite logits")
            if self.dead.any():
                self.logits[self.dead] = 0.0
            native, host_action = self.sampler(self.logits)
            if not np.isfinite(host_action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            action = host_action.reshape((args.replicas,) + self.agent.action_shape)
        with timer.span("env", use_cuda=False):
            raw_obs, raw_reward, terms, truncs, infos = self.envs.step(action)
        with timer.span("normalize_transfer", use_cuda=False):
            reward, next_obs_np, transition_obs = normalize_transition(
                self.obs_norm, self.rew_norm, raw_obs, raw_reward, terms, truncs, infos)
            done_step = np.logical_or(terms, truncs)
            self.runner.stage(next_obs_np, transition_obs, native, reward, terms.astype(np.float64),
                              done_step.astype(np.float64))
        if self.diagnostics is not None and self.global_step % args.diag_interval_steps < args.diag_window:
            with timer.span("diagnostics", use_cuda=False):
                if self.global_step % args.diag_interval_steps == 0:
                    self.diagnostics.begin_window()
                as_device = lambda value: torch.as_tensor(np.array(value, copy=True), device=self.device, dtype=self.dtype)
                self.diagnostics.measure(as_device(transition_obs)[:, None], as_device(native)[:, None], as_device(reward),
                                         as_device(terms.astype(np.float64)),
                                         torch.as_tensor(done_step, device=self.device))
        with timer.span("update", use_cuda=False):
            self.logits = self.runner.step()
        self.global_step += 1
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
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    K = args.replicas
    timestamp = int(time.time())
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{timestamp}"
    resources = ExitStack()
    writer = SummaryWriter(f"runs/{run_name}")
    resources.callback(writer.close)
    replica_writers = []
    for index in range(K):
        replica_writers.append(SummaryWriter(f"runs/{replica_run_name(args, index, timestamp)}"))
        resources.callback(replica_writers[-1].close)
    try:
        table = "|param|value|\n|-|-|\n" + "\n".join(f"|{key}|{value}|" for key, value in vars(args).items())
        writer.add_text("hyperparameters", table)
        rule = (f"Intentional AC at {SOURCE_COMMIT[:8]} (v3: Beta k={args.concentration_k}, retraction) with update credit "
                f"delta_hat + beta s_hat; {K} replicas")
        writer.add_text("rule", rule)
        for index, replica_writer in enumerate(replica_writers):
            replica_writer.add_text("hyperparameters", table + f"\n|replica|{index}|\n|credit_beta|{args.credit_betas[index]}|"
                                    f"\n|credit_rho|{args.credit_rhos[index]}|\n|replica_seed|{args.seed + index}|")
            replica_writer.add_text("rule", rule + f"; this is replica {index} of process run {run_name}")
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

        recent = [deque(maxlen=10) for _ in range(K)]

        def log_interval():
            nonlocal interval_start, interval_step
            global_step = trainer.global_step
            count = global_step - interval_step
            if not count:
                return
            with torch.no_grad():
                named = interval_metrics(agent, learner, runner.ring[:count])
                named.update(trainer.diagnostics.flush() if trainer.diagnostics is not None else {})
                named["health/finite_weights"] = finite_replicas(agent).double()
            logged = gather_metrics({f"{name}/r{index}": value[index] for name, value in named.items() for index in range(K)})
            broken = np.zeros(K, dtype=bool)
            for name, value in logged.items():
                if not np.isfinite(value) or (name.startswith("health/finite_weights/") and value != 1.0):
                    broken[int(name.rpartition("/r")[2])] = True
            for index in trainer.retire(broken, "nonfinite weights or stream metrics"):
                writer.add_scalar(f"charts/retired/r{index}", 1.0, global_step)
                replica_writers[index].add_scalar("charts/retired", 1.0, global_step)
            for name, value in logged.items():
                base, _, index = name.rpartition("/r")
                if trainer.dead[int(index)]:
                    continue
                writer.add_scalar(name, value, global_step)
                replica_writers[int(index)].add_scalar(base, value, global_step)
            means = [np.mean(recent[index]) if recent[index] and not trainer.dead[index] else -np.inf for index in range(K)]
            best = int(np.argmax(means))
            if np.isfinite(means[best]):  # For live autocull, which reads only this dir's bare tag: best arm, last 10 episodes.
                writer.add_scalar("charts/episodic_return", means[best], global_step)
                writer.add_scalar("charts/best_replica", best, global_step)
            now = time.perf_counter()
            sps = int((global_step - first_step) / (now - start_time))
            for index, replica_writer in enumerate(replica_writers):
                reward_std = float(np.sqrt(trainer.rew_norm.variances[index]))
                writer.add_scalar(f"stream/reward_norm_std/r{index}", reward_std, global_step)
                replica_writer.add_scalar("stream/reward_norm_std", reward_std, global_step)
                replica_writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("charts/aggregate_SPS", sps * K, global_step)
            writer.add_scalar("charts/interval_SPS", count / (now - interval_start), global_step)
            writer.add_scalar("charts/training_wall_s", prior_wall + now - entered, global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {sps} per replica, {sps * K} aggregate")
            interval_start, interval_step = time.perf_counter(), global_step
            runner.ring_index.zero_()

        while trainer.global_step < args.total_timesteps:
            if args.wall_limit_s is not None and time.perf_counter() - entered >= args.wall_limit_s:
                print(f"wall limit reached at global_step={trainer.global_step}")
                break
            for _ in range(min(args.log_interval_steps - (trainer.global_step - interval_step),
                               args.total_timesteps - trainer.global_step, 256)):
                infos = trainer.transition()
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info and not trainer.dead[index]:
                        episode_return, length = float(info["episode"]["r"]), float(info["episode"]["l"])
                        step = trainer.global_step
                        print(f"global_step={step}, replica={index}, episodic_return={episode_return}")
                        writer.add_scalar(f"charts/episodic_return/r{index}", episode_return, step)
                        writer.add_scalar(f"charts/episodic_length/r{index}", length, step)
                        replica_writers[index].add_scalar("charts/episodic_return", episode_return, step)
                        replica_writers[index].add_scalar("charts/episodic_length", length, step)
                        recent[index].append(episode_return)
            if trainer.global_step - interval_step >= args.log_interval_steps:
                log_interval()
        log_interval()
        save_checkpoint(f"runs/{run_name}/final_state.pt", trainer, trainer.global_step,
                        prior_wall + time.perf_counter() - entered)
    finally:
        resources.close()


if __name__ == "__main__":
    main()
