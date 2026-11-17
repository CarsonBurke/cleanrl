# mw_writer v6: v13's flat writer given the consumed rollout's exact policy gradient as an INPUT.
# v13's writes are 2-7x worse than a same-KL policy-gradient write even out of sample (lead-horizon's oos_gain),
# and mw_writer v1 showed every v13 input is close to decorative: the write is the meta-optimizer's lagged
# integral of past gradients. Here the writer reads g, the gradient of mean(adv * log pi) on the rollout it
# consumes w.r.t. the executed weights (the rule's own leave-one-out advantage, so the critic still only grades;
# tangent at the mean rows, unit rms per agent, no graph: it is data, like the reader's tokens), through two
# routes: its own encoder into the trunk, and per weight beside the flat head, delta = W m + (G m) * g, with G
# zero-initialized, so the write starts as the identity and must learn to use g. Information, not structure:
# nothing forces the write along g.
# Hypothesis: with the consumed rollout's credit at full resolution, the write becomes rollout-responsive and
# its out-of-sample gain approaches the gradient write's.
import math
import os
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from torch.distributions import Beta
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch, situ_glu
from cleanrl.shared.host_population_actor import make_population_actor
from cleanrl.shared.pipelined_rollout import (
    GroupedBetaPolicy, PipelinedRollout, SplitObsNorm, SplitRewardNorm, make_split_mujoco_vector_env,
)
from cleanrl.shared.ppo_loop import TruncationBootstrapCache, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon
from cleanrl.shared.timing import PhaseTimer
SAMPLE_EPS = 1e-6
WIDTH = 64
NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))
WEIGHT_KEYS = ("first_gate", "first_up", "first_down", "second_gate", "second_up", "second_down",
               "head", "log_gain", "bias")
GROUPS = ("narrow", "wide", "scalars")


WRITER_COMPONENTS = {"weights_in": "weights_in", "credit_in": "credit", "noise_in": "noise_route",
                     "route_gate": "noise_route", "age_in": "trunk", "trunk": "trunk", "norm": "trunk",
                     "cell": "trunk", "exploration_in": "exploration", "delta": "head", "exploration": "exploration",
                     "gradient_in": "gradient", "gradient_gate": "gradient"}


def rule_component(name):
    """Which part of the rule a parameter belongs to, for per-component meta-gradient norms."""
    parts = name.replace("_orig_mod.", "").split(".")
    return "reader" if parts[0] == "reader" else WRITER_COMPONENTS[parts[1]]


AGE_SCALE_STEPS = 100_000
"""Lifetime age is log1p(lifetime steps / AGE_SCALE_STEPS) / AGE_NORM: 0 at birth, ~0.55 at 1M, 1 at 8M."""
AGE_NORM = math.log1p(8_000_000 / AGE_SCALE_STEPS)
MILESTONES = (0.125, 0.25, 0.5, 1.0)
"""Fractions of a full lifetime at which each lifetime's mean episodic return is logged."""


def lifetime_age(steps):
    """The absolute lifetime-age feature of `steps` elapsed in a lifetime; same transform everywhere."""
    return torch.log1p(torch.as_tensor(steps, dtype=torch.float32) / AGE_SCALE_STEPS) / AGE_NORM


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment; slot 0 logs under it, slot k under `<exp_name>_a<k>`, across all lifetimes"""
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
    """environment steps PER SLOT for the whole run (the population steps num_agents times this)"""
    lifetime_steps: int = 1_000_000
    """environment steps per slot in one lifetime, warmup included; deployment overrides it to total_timesteps"""
    num_agents: int = 16
    """population slots; each runs its own envs and hosts one agent lifetime after another"""
    num_envs: int = 16
    """environments per slot"""
    num_steps: int = 1024
    """steps per environment per rollout"""
    gamma: float = 0.99
    """discount of the reward-to-go credit and the reward normalizer"""
    rule_checkpoint: str | None = None
    """deploy: load the rule, meta-optimizer and critic from this rule.pt; every slot starts one fresh lifetime"""
    checkpoint_interval: int = 50
    """iterations between atomic saves of runs/<run_name>/rule.pt (and one at the end)"""

    # Meta critic: grades the agents for the meta-objective only (the sepclip control's critic and recipe)
    gae_lambda: float = 0.95
    """lambda of the outer advantage"""
    critic_learning_rate: float = 0.0024
    """Adam learning rate of the meta critic (constant: it serves every lifetime stage at once)"""
    critic_epochs: int = 10
    """full-batch critic steps per rollout"""
    critic_max_grad_norm: float = 0.5
    """gradient-norm clip of the meta critic"""
    value_clip: float = 0.2
    """value-clipping radius of the critic loss"""

    # Meta-learner
    meta_learning_rate: float = 5e-5
    """Adam learning rate of the update rule"""
    meta_max_grad_norm: float = 1.0
    """global gradient-norm clip of the update rule (a safeguard: the mean of unit vectors has norm <= 1)"""
    recompute_tolerance: float = 0.05
    """drop an agent from a meta-step when its recomputed chain's mean |logp - executed logp| exceeds this"""
    unroll: int = 4
    """executed writes recomputed and differentiated per meta-step (never across a lifetime boundary)"""
    model_dim: int = 128
    """credit-reader width"""
    heads: int = 4
    """credit-reader delta-rule heads"""
    directions: str = "fbb"
    """credit-reader layers in order: f runs forward in time, b backward"""
    writer_dim: int = 1024
    """width of the flat writer's trunk and of its GRU memory"""
    writer_layers: int = 2
    """pre-norm residual MLP blocks of the flat writer's trunk"""
    noise: Literal["tangent_gaussian", "power_spherical"] = "tangent_gaussian"
    """per-env row exploration: wrapped tangent Gaussians, or PowerSpherical(mu, kappa) (scalars stay Gaussian)"""
    noise_init: float = 0.01
    """initial weight-noise angle per row, in radians (power_spherical matches its mean 1 - cos)"""
    control_range: float = 3.0
    """per-write log-noise steps of up to control_range nats, kept within +-control_range of the init (2x for
    log kappa)"""
    write_kl: float = 0.01
    """trust region of every write: mean per-state KL(old || new) of each env's policy on the consumed
    rollout, summed over action dims; 0 measures the KL without scaling"""
    checkpoint_unroll: bool = False
    """recompute each write in the backward pass instead of storing it (per-agent chains are small)"""
    noise_seed: int = 0
    """offset of the weight-noise generator's seed (seed + 1000 noise_seed): 0 reproduces v13's stream"""
    gradient_credit: Literal["adv", "outer_adv"] = "adv"
    """credit of the writer's gradient input: the rule's own leave-one-out advantage, or the meta critic's GAE"""
    ablate: str = ""
    """comma-separated writer inputs to zero: weights, credit, noise, exploration, age, memory (the GRU and the
    reader's agent context then see a zero memory every write)"""
    meta_adam_eps: float = 1e-8
    """epsilon of the rule's Adam"""
    diagnostic_interval: int = 10
    """iterations between head-span diagnostics (the policy gradient's share in the write head's span)"""

    # Execution
    env_threads: int = 8
    """physics threads for the whole population (one pool shared by the env groups)"""
    env_groups: int = 2
    """env groups of the pipelined rollout: the pool steps one while the main thread serves another"""
    compile: bool = True
    """compile the actor, the flat writer, the critic loss and the GAE scans"""
    compile_mode: str = "reduce-overhead"
    """mode of the fixed-shape no-grad reward-to-go scan; differentiable graphs compile without CUDA graphs"""
    overlap_meta: bool = False
    """run each rollout's meta-step and critic update on a worker thread during the next rollout (bitwise the
    same result). Off: in v12 at P=16 the meta-step was launch-bound (80k kernels, GPU 33% busy), so the GIL
    serialized it with the rollout's host work and the overlap measured no faster (8.1k vs 8.1k slot SPS)"""
    non_blocking_transfers: bool = False
    """opt into event-protected asynchronous pinned transfers"""
    staggered_starts: bool = True
    """stagger each lifetime's env episode phases in an unrecorded warmup that counts toward its steps"""

    num_iterations: int = 0
    """rollouts per slot (computed in runtime)"""




class Layout:
    """Token order of one actor: 270 unit vectors on spheres (the sphere rows), then 24 scalars.

    narrow: first-stage gate and up rows, in observation space.
    wide: first down columns, second gate and up rows, second down columns, head rows; all in R^64.
    scalars: log readout gains and head biases, stored as 1-vectors so every group is (rows, dim).
    """

    KINDS = WEIGHT_KEYS

    def __init__(self, obs_dim, logits, hidden, width=WIDTH):
        self.obs_dim, self.logits, self.hidden, self.width = obs_dim, logits, hidden, width
        counts = (hidden,) * 6 + (logits,) * 3
        self.rows = {"narrow": 2 * hidden, "wide": 4 * hidden + logits, "scalars": 2 * logits}
        self.dims = {"narrow": obs_dim, "wide": width, "scalars": 1}
        self.tokens = sum(counts)
        bounds = np.cumsum((0, self.rows["narrow"], self.rows["wide"], self.rows["scalars"]))
        self.slices = {name: slice(int(bounds[i]), int(bounds[i + 1])) for i, name in enumerate(GROUPS)}
        self.sizes = [self.rows[name] * self.dims[name] for name in GROUPS]
        self.weights = sum(self.sizes)
        self.sphere_rows = self.rows["narrow"] + self.rows["wide"]
        self.kind = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
        logit = torch.full((self.tokens,), logits)
        starts = np.cumsum((0,) + counts)
        for kind in (6, 7, 8):
            logit[starts[kind]:starts[kind + 1]] = torch.arange(logits)
        self.logit = logit
        units = torch.arange(hidden)
        # Tokens owned by one hidden unit (its gate row, up row and down column) or one logit.
        self.first_units = torch.stack((units, hidden + units, 2 * hidden + units))
        self.second_units = 3 * hidden + self.first_units
        logit_ids = torch.arange(logits)
        self.logit_units = torch.stack([int(starts[kind]) + logit_ids for kind in (6, 7, 8)])

    def flatten(self, groups):
        """(..., rows, dim) per group -> (..., weights): the flat writer's layout, group by group, row-major."""
        return torch.cat([groups[name].flatten(-2) for name in GROUPS], -1)

    def unflatten(self, flat):
        return {name: part.unflatten(-1, (self.rows[name], self.dims[name]))
                for name, part in zip(GROUPS, flat.split(self.sizes, -1))}

    def unpack(self, narrow, wide, scalars):
        h, L = self.hidden, self.logits
        return {"first_gate": narrow[:, :h], "first_up": narrow[:, h:], "first_down": wide[:, :h],
                "second_gate": wide[:, h:2 * h], "second_up": wide[:, 2 * h:3 * h],
                "second_down": wide[:, 3 * h:4 * h], "head": wide[:, 4 * h:],
                "log_gain": scalars[:, :L, 0], "bias": scalars[:, L:, 0]}


def zero_linear(in_features, out_features):
    layer = nn.Linear(in_features, out_features)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def tangent(mu, x):
    return x - mu * (mu * x).sum(-1, keepdim=True)


def expmap(mu, v):
    """Geodesic step from unit mu along tangent v; smooth through v = 0."""
    angle = (v.square().sum(-1, keepdim=True) + 1e-30).sqrt()
    return mu * torch.cos(angle) + v * torch.sinc(angle / math.pi)


def length(x):
    """Euclidean norm over the last axis; spelled out because compiled norm misbroadcasts size-1 rows."""
    return x.square().sum(-1).sqrt()


def actor_forward(w, obs):
    """The sepclip actor under per-env weights (N, ...) on (N, T, obs): every activation the rule reads."""
    g1 = obs @ w["first_gate"].transpose(1, 2)
    u1 = obs @ w["first_up"].transpose(1, 2)
    s1 = situ_glu(g1, u1)
    o1 = s1 @ w["first_down"]
    r1 = o1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    h = o1 / r1
    x2 = 8.0 * h
    g2 = x2 @ w["second_gate"].transpose(1, 2)
    u2 = x2 @ w["second_up"].transpose(1, 2)
    s2 = situ_glu(g2, u2)
    o2 = s2 @ w["second_down"]
    r2 = o2.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    b = o2 / r2
    hb = h + b
    r3 = hb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    d = hb / r3
    x3 = 8.0 * d
    y = w["log_gain"].exp()[:, None] * (x3 @ w["head"].transpose(1, 2) + w["bias"][:, None])
    return {"obs": obs, "g1": g1, "u1": u1, "s1": s1, "r1": r1, "h": h, "x2": x2, "g2": g2, "u2": u2,
            "s2": s2, "r2": r2, "b": b, "r3": r3, "d": d, "x3": x3, "y": y}


class GatedDeltaLayer(nn.Module):
    """Gated DeltaNet block (Yang et al. 2025) over packed episode segments, then SwiGLU.

    A reversed layer flips the packed sequence, so its state at step t summarizes t's future.
    """

    def __init__(self, dim, heads, reverse):
        super().__init__()
        self.heads, self.head_dim, self.reverse = heads, dim // heads, reverse
        self.norm = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.decay = nn.Linear(dim, heads)
        self.write = nn.Linear(dim, heads)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.out_norm = nn.RMSNorm(self.head_dim)
        self.out = nn.Linear(dim, dim, bias=False)
        self.decay_log = nn.Parameter(torch.empty(heads).uniform_(1.0, 16.0).log())
        dt = torch.exp(torch.empty(heads).uniform_(math.log(1e-3), math.log(1e-1)))
        self.decay_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.mlp_norm = nn.RMSNorm(dim)
        self.mlp_in = nn.Linear(dim, 4 * dim, bias=False)
        self.mlp_out = nn.Linear(2 * dim, dim, bias=False)

    def forward(self, x, segments):
        h = self.norm(x)
        if self.reverse:
            h = h.flip(1)
        cu, cu_cpu = segments["reverse" if self.reverse else "forward"]
        shape = (*h.shape[:2], self.heads, self.head_dim)
        q, k, v = (t.reshape(shape).to(torch.bfloat16) for t in self.qkv(h).chunk(3, -1))
        decay = -self.decay_log.exp() * F.softplus(self.decay(h).float() + self.decay_bias)
        write = torch.sigmoid(self.write(h)).to(torch.bfloat16)
        o, _ = chunk_gated_delta_rule(q, k, v, decay, write, use_qk_l2norm_in_kernel=True,
                                      cu_seqlens=cu, cu_seqlens_cpu=cu_cpu)
        o = self.out_norm(o) * F.silu(self.gate(h)).reshape(shape)
        o = self.out(o.flatten(-2))
        if self.reverse:
            o = o.flip(1)
        x = x + o
        a, b = self.mlp_in(self.mlp_norm(x)).chunk(2, -1)
        return x + self.mlp_out(F.silu(a) * b)


class CreditReader(nn.Module):
    """Bidirectional gated-delta-net over every env's rollout, conditioned on its agent's writer memory."""

    def __init__(self, features, dim, heads, directions, memory_dim):
        super().__init__()
        self.embed = nn.Linear(features, dim)
        self.agent = zero_linear(memory_dim, dim)
        self.layers = nn.ModuleList(GatedDeltaLayer(dim, heads, reverse=c == "b") for c in directions)
        self.norm = nn.RMSNorm(dim)

    def forward(self, tokens, agent_context, segments):
        envs, steps = tokens.shape[:2]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = (self.embed(tokens) + self.agent(agent_context)[:, None]).flatten(0, 1)[None]
            for layer in self.layers:
                x = layer(x, segments)
            return self.norm(x)[0].float().view(envs, steps, -1)


def matched_log_kappa(sigma, dim):
    """log kappa of the PowerSpherical on S^(dim-1) whose mean 1 - cos(angle), (dim-1) / (dim-1+kappa), equals
    the wrapped tangent Gaussian's, sigma^2 (dim-1) / (2 dim) at small angles: kappa = 2 dim / sigma^2 - (dim-1)."""
    return math.log(2.0 * dim / sigma ** 2 - (dim - 1))


def exploration_init(layout, args):
    """Per-row exploration at zero writer control: log sigma = log(noise_init) on every Gaussian row; under
    power_spherical the sphere rows hold log kappa matched to noise_init and only the scalars keep a sigma."""
    log_sigma = math.log(args.noise_init)
    if args.noise == "tangent_gaussian":
        return {"log_sigma": torch.full((layout.tokens,), log_sigma)}
    dims = [layout.dims[name] for name in ("narrow", "wide") for _ in range(layout.rows[name])]
    return {"log_kappa": torch.tensor([matched_log_kappa(args.noise_init, dim) for dim in dims]),
            "log_sigma": torch.full((layout.rows["scalars"],), log_sigma)}


GAMMA_GRAD_LIMIT = 1e7
"""Above this shape CUDA fp32 _standard_gamma_grad returns NaN (from ~1.2e8; wide rows reach log kappa ~20)."""


def gamma_slope(alpha, sample):
    """dx/dalpha of a Gamma(alpha) draw at fixed CDF level. For alpha >= GAMMA_GRAD_LIMIT the large-alpha
    implicit derivative (x + alpha) / (2 alpha) (x ~ alpha + sqrt(alpha) z, z fixed); below it torch's own."""
    large = alpha >= GAMMA_GRAD_LIMIT
    exact = torch._standard_gamma_grad(alpha.clamp(max=GAMMA_GRAD_LIMIT), sample)
    return torch.where(large, (sample + alpha) / (2.0 * alpha), exact)


class StoredGamma(torch.autograd.Function):
    """A stored Gamma(alpha_draw) draw carried to shape alpha, implicitly reparameterized (Figurnov et al. 2018).

    The draw moves along its fixed-CDF-level path to first order: sample + (alpha - alpha_draw) * dx/dalpha, with
    dx/dalpha = -(dF/dalpha) / pdf = torch._standard_gamma_grad(alpha_draw, sample) (Gamma.rsample's own
    backward), which is also the gradient. At alpha == alpha_draw the forward is the stored draw bitwise, so a
    write recomputed from stored noise reproduces the executed one; off it (a proposed kappa inside a write's
    trust region) the same noise lands where the new kappa would put it, which is ~ sample * alpha / alpha_draw
    at the kappa ~ 1e5-1e6 the rows use.
    """

    @staticmethod
    def forward(ctx, alpha, sample, alpha_draw):
        slope = gamma_slope(alpha_draw, sample)
        ctx.save_for_backward(slope)
        return (sample + (alpha - alpha_draw) * slope).clamp_min(1e-3 * sample)

    @staticmethod
    def backward(ctx, grad):
        slope, = ctx.saved_tensors
        return grad * slope, None, None


def retract(state, delta, scale):
    """The tangent displacement scaled per agent: geodesic on the spheres, additive for scalars. Returns the new
    weights and every row's step length (its geodesic angle on a sphere).

    expmap keeps rows unit up to rounding and is not renormalized, so a zero displacement is bitwise the identity.
    """
    out, lengths = {}, []
    for name in GROUPS:
        step = delta[name] * scale.view(-1, 1, 1)
        out[name] = state[name] + step if name == "scalars" else expmap(state[name], step)
        lengths.append(length(step))
    return out, torch.cat(lengths, 1)


ABLATIONS = ("weights", "credit", "noise", "exploration", "age", "memory", "gradient")


def parse_ablations(text):
    return frozenset(part.strip() for part in text.split(",") if part.strip())


class FlatWriter(nn.Module):
    """The write: (mean weights, rollout summary, per-env noise x summary, lifetime age, memory) ->
    (memory, a displacement of every weight, a per-row exploration control).

    Both output heads are zero-initialized, so the untrained writer leaves the actor and its exploration exactly
    as they are; everything upstream starts learning once the heads move.
    """

    def __init__(self, weights, tokens, reader_dim, dim, layers, ablate=frozenset()):
        super().__init__()
        unknown = set(ablate) - set(ABLATIONS)
        if unknown:
            raise ValueError(f"unknown writer ablations {sorted(unknown)}; choose from {ABLATIONS}")
        self.ablate = frozenset(ablate)
        self.weights_in = nn.Linear(weights, dim)
        self.credit_in = nn.Linear(reader_dim, dim)
        self.noise_in = nn.Linear(weights, dim, bias=False)
        self.route_gate = nn.Sequential(nn.Linear(reader_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.age_in = nn.Linear(1, dim)
        self.trunk = nn.ModuleList(nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(),
                                                 nn.Linear(dim, dim)) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.cell = nn.GRUCell(dim, dim)
        self.exploration_in = nn.Linear(tokens, dim)
        self.delta = zero_linear(dim, weights)
        self.exploration = zero_linear(dim, tokens)
        # Created last, so every module above draws v13's initialization.
        self.gradient_in = nn.Linear(weights, dim, bias=False)
        self.gradient_gate = zero_linear(dim, weights)

    def forward(self, weights, summaries, noise, exploration, lifetime_age, memory, gradient):
        """weights (A, W) flat mean weights; summaries (A, E, reader) per-env rollout summaries; noise (A, E, W)
        standardized per-env weight noise; exploration (A, rows) every row's current exploration offset in
        [-1, 1]; lifetime_age (A,); memory (A, dim). Full fp32: at A = 1 the big layers are GEMVs, which bf16
        autocast would only slow down by casting their weights every call."""
        # Bias-free, so an antithetic pair adds noise_in(eps) * (gate_k - gate_mirror): an ES-like estimate whose
        # common part cancels.
        off = self.ablate
        weights, noise, exploration, lifetime_age, memory, gradient = (
            torch.zeros_like(value) if name in off else value
            for name, value in (("weights", weights), ("noise", noise), ("exploration", exploration),
                                ("age", lifetime_age), ("memory", memory), ("gradient", gradient)))
        if "credit" in off:
            summaries = torch.zeros_like(summaries)
        route = (self.noise_in(noise) * self.route_gate(summaries)).mean(1)
        x = (self.weights_in(weights) + self.credit_in(summaries.mean(1)) + route
             + self.exploration_in(exploration) + self.age_in(lifetime_age[:, None]) + self.gradient_in(gradient))
        for block in self.trunk:
            x = x + block(x)
        memory = self.cell(self.norm(x), memory)
        return memory, self.delta(memory) + self.gradient_gate(memory) * gradient, self.exploration(memory)


class MetaWriter(nn.Module):
    def __init__(self, layout, args, log_action_scale):
        super().__init__()
        self.layout, self.num_envs, self.noise = layout, args.num_envs, args.noise
        act_dim = layout.logits // 2
        self.token_features = layout.obs_dim + 4 * act_dim + 11
        self.reader = CreditReader(self.token_features, args.model_dim, args.heads, args.directions, args.writer_dim)
        self.flat = FlatWriter(layout.weights, layout.tokens, args.model_dim, args.writer_dim, args.writer_layers,
                               parse_ablations(args.ablate))
        self.ablate_memory = "memory" in self.flat.ablate
        self.gradient_credit = args.gradient_credit
        self.register_buffer("log_action_scale", log_action_scale)
        if args.noise == "power_spherical":
            self.register_buffer("log_kappa_init", exploration_init(layout, args)["log_kappa"], persistent=False)
        # Rows of state["log_sigma"] the scalars read: all rows carry a sigma under tangent_gaussian, only the
        # scalars under power_spherical.
        self.sigma_rows = layout.slices["scalars"] if args.noise == "tangent_gaussian" else slice(None)
        self.log_noise, self.control_range = math.log(args.noise_init), args.control_range
        self.actor = actor_forward
        self.write_kl = args.write_kl

    def exploration_offset(self, state):
        """(A, rows) each row's exploration relative to its init, in units of its range, +1 most exploratory:
        (log sigma - log noise_init) / control_range; for power_spherical sphere rows, the log kappa offset over
        -2 control_range (kappa ~ sigma^-2, so the two span the same angles)."""
        sigma = (state["log_sigma"] - self.log_noise) / self.control_range
        if self.noise == "tangent_gaussian":
            return sigma
        return torch.cat(((state["log_kappa"] - self.log_kappa_init) / (-2.0 * self.control_range), sigma), 1)

    def exploration(self, state, control):
        """The proposed per-row exploration: a step of up to control_range nats from the current value (2x for
        log kappa, signed so a larger control explores more), kept within the same range of the init. The step
        is relative, so a zero control keeps the exploration bitwise, and it is shrunk with the weights' step."""
        def move(old, step, init, reach):
            return (old + step).clamp(init - reach, init + reach)

        if self.noise == "tangent_gaussian":
            return {"log_sigma": move(state["log_sigma"], self.control_range * torch.tanh(control), self.log_noise,
                                      self.control_range)}
        sphere = self.layout.sphere_rows
        return {"log_kappa": move(state["log_kappa"], -2.0 * self.control_range * torch.tanh(control[:, :sphere]),
                                  self.log_kappa_init, 2.0 * self.control_range),
                "log_sigma": move(state["log_sigma"], self.control_range * torch.tanh(control[:, sphere:]),
                                  self.log_noise, self.control_range)}

    def write(self, state, delta, exploration, scale):
        """The proposal at per-agent `scale`: the retracted weights, and the exploration moved the same fraction of
        its proposed step in the noise's own scale: sigma, and a sphere row's angular scale kappa^(-1/2). Under the
        same noise each env's weights then move linearly in `scale`, as they do along the weights' step, so the
        KL stays near quadratic in it; a step taken in log sigma would widen the noise like e^(3 scale), and the
        trust region's single quadratic correction would overshoot (measured 1.46x write_kl). Exactly the old
        value at a zero step. Returns the new weights and exploration, and the row steps."""
        rows, angle = retract(state, delta, scale)
        scale = scale.view(-1, 1)
        moved = {}
        for name, target in exploration.items():
            old = state[name]
            if name == "log_sigma":  # sigma_new = sigma_old + scale (sigma_target - sigma_old)
                moved[name] = old + torch.log1p(scale * torch.expm1(target - old))
            else:  # the same in kappa^(-1/2) = exp(-log_kappa / 2)
                moved[name] = old - 2.0 * torch.log1p(scale * torch.expm1(-0.5 * (target - old)))
        return {**rows, **moved}, angle

    def beta_shapes(self, state, name):
        """The PowerSpherical marginal of a sphere group: cos(angle) = 2 t - 1, t ~ Beta((dim-1)/2 + kappa,
        (dim-1)/2). Returns the two shapes, (A, rows) and a float."""
        base = (self.layout.dims[name] - 1) / 2.0
        return base + state["log_kappa"][:, self.layout.slices[name]].exp(), base

    def draw_noise(self, state, generator):
        """Antithetic per-env noise for the agents of `state`: env k + E/2 runs the mirror image of env k's
        perturbation. Under power_spherical every sphere row also stores the Gamma draws behind its Beta
        marginal, (G_kappa, G_0) of shapes ((dim-1)/2 + kappa, (dim-1)/2), shared by the pair, and the shape
        G_kappa was drawn at: only the tangent direction mirrors, so the pair sits at the same angle on opposite
        sides of the mean row."""
        layout, device = self.layout, self.log_action_scale.device
        num_agents, half = state["narrow"].shape[0], self.num_envs // 2
        noise = {}
        for name in GROUPS:
            draw = torch.randn((num_agents, half, layout.rows[name], layout.dims[name]), device=device,
                               generator=generator)
            noise[name] = torch.cat((draw, -draw), 1)
        if self.noise == "power_spherical":
            for name in ("narrow", "wide"):
                alpha, base = self.beta_shapes(state, name)
                shape = (num_agents, half, layout.rows[name])
                alpha = alpha.detach()[:, None].expand(shape).contiguous()
                draws = torch.stack((torch._standard_gamma(alpha, generator=generator),
                                     torch._standard_gamma(torch.full(shape, base, device=device),
                                                           generator=generator)), -1)
                noise[f"{name}_gamma"] = torch.cat((draws, draws), 1)
                noise[f"{name}_alpha"] = torch.cat((alpha, alpha), 1)
        return noise

    def displacement(self, state, noise, name):
        """(A, E, rows, dim) tangent displacement of each env's row from the agent's mean row."""
        mu = state[name][:, None]
        if self.noise == "tangent_gaussian":
            sigma = state["log_sigma"][:, None, self.layout.slices[name], None].exp()
            return tangent(mu, noise[name]) * (sigma / math.sqrt(self.layout.dims[name]))
        alpha, _ = self.beta_shapes(state, name)
        draws = noise[f"{name}_gamma"]
        shaped = StoredGamma.apply(alpha[:, None].expand_as(draws[..., 0]), draws[..., 0], noise[f"{name}_alpha"])
        # tan(angle / 2) = sqrt(G_0 / G_kappa): cos(angle) = (G_kappa - G_0) / (G_kappa + G_0) = 2 t - 1, without
        # the cancellation of 1 - t near kappa ~ 1e6.
        angle = 2.0 * torch.atan((draws[..., 1] / shaped).sqrt())
        return F.normalize(tangent(mu, noise[name]), dim=-1) * angle[..., None]

    def sample(self, state, noise):
        """Per-env weights: each row's tangent Gaussian or PowerSpherical, wrapped onto its sphere; log-normal
        gains, Gaussian biases. A deterministic, differentiable function of the state and the stored noise."""
        sigma = state["log_sigma"][:, None, self.sigma_rows, None].exp()
        sampled = {"scalars": (state["scalars"][:, None] + sigma * noise["scalars"]).flatten(0, 1)}
        for name in ("narrow", "wide"):
            sampled[name] = F.normalize(expmap(state[name][:, None], self.displacement(state, noise, name)),
                                        dim=-1).flatten(0, 1)
        return self.layout.unpack(sampled["narrow"], sampled["wide"], sampled["scalars"])

    def noise_features(self, state, noise):
        """(A, E, W) each env's weight perturbation in the writer's layout, of unit per-element scale at the
        row's current spread: the tangent Gaussian's standard draw; the PowerSpherical displacement over its rms
        angle per tangent dimension (E angle^2 ~ 2 (dim-1) / (dim-1+kappa)); the scalars' standard draw. It
        describes what was explored, so no graph is built for it."""
        with torch.no_grad():
            features = {"scalars": noise["scalars"]}
            for name in ("narrow", "wide"):
                if self.noise == "tangent_gaussian":
                    features[name] = tangent(state[name][:, None], noise[name])
                else:
                    kappa = state["log_kappa"][:, None, self.layout.slices[name], None].exp()
                    features[name] = (self.displacement(state, noise, name)
                                      * ((self.layout.dims[name] - 1 + kappa) / 2.0).sqrt())
            return self.layout.flatten(features)

    def policy(self, act, native):
        alpha, beta = (F.softplus(act["y"]) + 1.0).chunk(2, dim=-1)
        logp = Beta(alpha, beta, validate_args=False).log_prob(native) - self.log_action_scale
        return alpha, beta, logp

    def policy_kl(self, alpha, beta, state, new, noise, data):
        """(A,) mean per-state KL(old || new) of each env's policy under the same weight noise, summed over actions;
        the new exploration applies (a power_spherical draw is carried to the new kappa by StoredGamma)."""
        act = self.actor(self.sample(new, noise), data["obs"])
        new_alpha, new_beta = (F.softplus(act["y"]) + 1.0).chunk(2, dim=-1)
        kl = torch.distributions.kl_divergence(Beta(alpha, beta, validate_args=False),
                                               Beta(new_alpha, new_beta, validate_args=False)).sum(-1)
        return kl.unflatten(0, (state["narrow"].shape[0], self.num_envs)).flatten(1).mean(1)

    def step(self, state, weights, data, noise):
        """One write: read the rollout, let the flat writer propose every weight's displacement, the exploration's
        step and its memory, then apply the displacement and the exploration step shrunk together into the write's
        policy-space trust region (memory is not shrunk: it never reaches the policy)."""
        num_agents = state["narrow"].shape[0]
        act = self.actor(weights, data["obs"])
        alpha, beta, logp = self.policy(act, data["native"])
        tokens = torch.cat((
            data["obs"], 2.0 * data["native"] - 1.0, alpha.log(), beta.log(), logp,
            torch.stack((data["reward"], data["rtg"], data["adv"], data["start"], data["end"], data["age"],
                         data["remaining"]), -1),
            act["r1"].log(), act["r2"].log(), act["r3"].log(),
            data["lifetime_age"].repeat_interleave(self.num_envs)[:, None, None].expand_as(act["r1"]),
        ), -1).detach()
        context = torch.zeros_like(state["memory"]) if self.ablate_memory else state["memory"]
        z = self.reader(tokens, context.repeat_interleave(self.num_envs, 0), data["segments"])
        summaries = z.mean(1).unflatten(0, (num_agents, self.num_envs))
        grad_in = self.rollout_gradient(weights, state, data)
        memory, delta, control = self.flat(self.layout.flatten(state), summaries, self.noise_features(state, noise),
                                           self.exploration_offset(state), data["lifetime_age"], state["memory"],
                                           grad_in)
        probing = getattr(self, "_probe_on", False)
        if probing:
            with torch.no_grad():
                # PROBE: the two routes of the flat delta, before the tangent projection and the trust scale.
                self._probe.update(grad_in=grad_in.detach().clone(), dW=self.flat.delta(memory).detach(),
                                   dG=(self.flat.gradient_gate(memory) * grad_in).detach())
        delta = {name: step if name == "scalars" else tangent(state[name], step)
                 for name, step in self.layout.unflatten(delta).items()}
        exploration = self.exploration(state, control)
        ones = torch.ones(num_agents, device=alpha.device)
        written, angle = self.write(state, delta, exploration, ones)
        full = {"memory": memory, **written}
        full_kl = self.policy_kl(alpha, beta, state, full, noise, data)
        if self.write_kl > 0:
            # KL grows slower than quadratically along a large step, so sqrt(write_kl / KL) from the full step
            # overshoots; one more rescale from where that lands, inside the quadratic regime, hits write_kl.
            # Differentiable throughout, so the meta-gradient sees the bounded map the agents actually ran.
            scale = (self.write_kl / full_kl.clamp_min(1e-12)).clamp(max=1.0).sqrt()
            capped = full_kl > self.write_kl
            first_scale = scale
            landed = self.policy_kl(alpha, beta, state, self.write(state, delta, exploration, scale)[0], noise, data)
            scale = torch.where(capped, scale * (self.write_kl / landed.clamp_min(1e-12)).sqrt(), scale).clamp(max=1.0)
            written, angle = self.write(state, delta, exploration, scale)
            new_state = {"memory": memory, **written}
            with torch.no_grad():
                written_kl = self.policy_kl(alpha, beta, state, new_state, noise, data)
            if probing:
                with torch.no_grad():
                    self._probe.update(self._probe_kl_check(state, delta, exploration, noise, data, alpha, beta,
                                                            full_kl, first_scale, landed, scale, written_kl))
                    self._probe["delta_scalars"] = delta["scalars"].detach()[..., 0]
                    self._probe["control"] = control.detach()
        else:
            scale, new_state, written_kl = ones, full, full_kl.detach()
        return new_state, {"proposed_kl": full_kl.detach(), "written_kl": written_kl, "trust_scale": scale.detach(),
                           "angle": angle.detach()}

    PROBE_SCALES = torch.logspace(-7, 0, 15).tolist()

    def _probe_kl_check(self, state, delta, exploration, noise, data, alpha, beta, full_kl, first_scale, landed,
                        scale, written_kl):
        """PROBE: the trust region's KLs in fp32 (as executed) against fp64 (actor, sampling and Beta KL all in
        double), at the executed scales and along a log grid of scales. Never feeds back into the run."""
        def cast(tree):
            return {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in tree.items()}

        s64, n64, e64, d64 = cast(state), cast(noise), cast(exploration), cast(delta)
        obs64 = data["obs"].double()

        def shapes(weights):
            y = actor_forward(weights, obs64)["y"]
            a, b = (F.softplus(y) + 1.0).chunk(2, dim=-1)
            return a, b

        a0, b0 = shapes(self.sample(s64, n64))

        def kl64(sc):
            sc = torch.as_tensor(sc, dtype=torch.float64, device=a0.device).reshape(-1).expand(a0.shape[0] // self.num_envs)
            new = self.write(s64, d64, e64, sc)[0]
            a1, b1 = shapes(self.sample(new, n64))
            kl = torch.distributions.kl_divergence(Beta(a0, b0, validate_args=False),
                                                   Beta(a1, b1, validate_args=False)).sum(-1)
            return kl.unflatten(0, (-1, self.num_envs)).flatten(1).mean(1)

        def kl32(sc):
            sc = torch.full_like(full_kl, sc)
            return self.policy_kl(alpha, beta, state, self.write(state, delta, exploration, sc)[0], noise, data)

        grid = self.PROBE_SCALES
        return {"full_kl32": full_kl.detach(), "first_scale": first_scale.detach(), "landed32": landed.detach(),
                "scale": scale.detach(), "written_kl32": written_kl.detach(),
                "full_kl64": kl64(1.0), "landed64": kl64(first_scale.double()), "written_kl64": kl64(scale.double()),
                "curve64": torch.stack([kl64(s) for s in grid], -1), "curve32": torch.stack([kl32(s) for s in grid], -1),
                "conc0_64": (a0 + b0).mean(), "conc0_64_max": (a0 + b0).max()}

    def rollout_gradient(self, weights, state, data):
        """(A, W) the writer's gradient input: the ascent direction of mean(credit * log pi) on the consumed rollout
        w.r.t. each env's executed weights, averaged over the agent's envs, tangent at the mean rows, at unit rms
        per agent. Detached: an input, never differentiated through."""
        gradient = policy_gradient(self, weights, state, data, state["narrow"].shape[0], self.gradient_credit)
        return gradient / gradient.square().mean(1, keepdim=True).sqrt().clamp_min(1e-30)

    # functional_call enters through forward: a write under an explicit set of rule parameters.
    forward = step

    def logp(self, weights, data):
        return self.policy(self.actor(weights, data["obs"]), data["native"])[2].sum(-1)


def initial_state(layout, args, device, seeds):
    """One fresh agent per seed: the actor drawn as the sepclip control initializes it, an empty writer memory and
    the initial exploration."""
    groups = {name: [] for name in GROUPS}
    for seed in seeds:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            first = init_situglu_branch(SiTUGLUBranch(layout.obs_dim, layout.width))
            second = init_situglu_branch(SiTUGLUBranch(layout.width, layout.width))
            head = nn.Linear(layout.width, layout.logits)
            nn.init.orthogonal_(head.weight, 0.01)
        with torch.no_grad():
            groups["narrow"].append(F.normalize(torch.cat((first.gate.weight, first.up.weight)), dim=1))
            groups["wide"].append(F.normalize(torch.cat((first.down.weight.T, second.gate.weight,
                                                         second.up.weight, second.down.weight.T,
                                                         head.weight)), dim=1))
            groups["scalars"].append(torch.zeros(2 * layout.logits, 1))
    state = {name: torch.stack(rows).to(device) for name, rows in groups.items()}
    state["memory"] = torch.zeros(len(seeds), args.writer_dim, device=device)
    for name, value in exploration_init(layout, args).items():
        state[name] = value.to(device).expand(len(seeds), -1).clone()
    return state

class MetaCritic(nn.Module):
    """The sepclip control's critic, shared by the population: V(s, lifetime age) over every slot.

    A slot's occupant changes at every reset, so it reads the lifetime age (2 * age - 1), not an identity.

    It grades the agents for the meta-objective only: no agent's write ever reads it.
    """

    def __init__(self, obs_dim):
        super().__init__()
        self.first = init_situglu_branch(SiTUGLUBranch(obs_dim + 1, WIDTH))
        self.second = init_situglu_branch(SiTUGLUBranch(WIDTH, WIDTH))
        self.head = nn.Linear(WIDTH, 1)
        nn.init.orthogonal_(self.head.weight, 1.0)
        nn.init.zeros_(self.head.bias)
        self.readout_gain = nn.Parameter(torch.ones(1))
        self.normalize()

    def forward(self, obs, age):
        h = F.normalize(self.first(torch.cat((obs, age), -1)), dim=-1)
        branch = F.normalize(self.second(8.0 * h), dim=-1)
        return (self.readout_gain * self.head(8.0 * F.normalize(h + branch, dim=-1)))[..., 0]

    @torch.no_grad()
    def normalize(self):
        """nGPT matrix axes, as the control: unit gate/up rows, down columns and head rows."""
        for branch in (self.first, self.second):
            for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
        self.head.weight.div_(torch.linalg.vector_norm(self.head.weight, dim=1, keepdim=True))


def critic_loss(critic, obs, age, returns, old_values, clip):
    """The control's clipped value loss (vf_coef 0.5 folded in)."""
    values = critic(obs, age)
    clipped = old_values + (values - old_values).clamp(-clip, clip)
    return 0.25 * torch.maximum((values - returns).square(), (clipped - returns).square()).mean()





def packed_segments(done, device):
    """cu_seqlens of env-major packed tokens cut at rollout starts and episode starts, both directions."""
    steps, envs = done.shape
    cut = np.zeros((envs, steps), dtype=bool)
    cut[:, 0] = True
    cut[:, 1:] = done[:-1].T
    forward = np.append(np.flatnonzero(cut.reshape(-1)), envs * steps).astype(np.int64)
    reverse = envs * steps - forward[::-1]
    return {name: (torch.as_tensor(bounds, device=device), torch.as_tensor(bounds))
            for name, bounds in (("forward", forward), ("reverse", np.ascontiguousarray(reverse)))}


def steps_to_cut(truncated):
    """(T, N) steps from each step through the next time limit or the rollout end, inclusive."""
    distance = np.empty(truncated.shape, dtype=np.int64)
    run = np.zeros(truncated.shape[1], dtype=np.int64)
    for t in range(truncated.shape[0] - 1, -1, -1):
        run = np.where(truncated[t], 1, run + 1)
        distance[t] = run
    return distance





def policy_gradient(meta, weights, previous, data, num_agents, credit="outer_adv"):
    """(A, W) ascent direction of the meta-objective's surrogate mean(outer_adv * log pi) on the consumed rollout,
    w.r.t. each env's weights and averaged over the agent's envs, in the flat writer's layout. Sphere rows are
    projected onto their tangent spaces at the agent's mean rows: no write moves a row radially."""
    leaves = {key: value.detach().requires_grad_() for key, value in weights.items()}
    with torch.enable_grad():
        objective = (data[credit] * meta.logp(leaves, data)).mean(1).sum()
        grads = dict(zip(WEIGHT_KEYS, torch.autograd.grad(objective, [leaves[key] for key in WEIGHT_KEYS])))
    groups = {"narrow": torch.cat((grads["first_gate"], grads["first_up"]), 1),
              "wide": torch.cat([grads[key] for key in ("first_down", "second_gate", "second_up",
                                                        "second_down", "head")], 1),
              "scalars": torch.cat((grads["log_gain"], grads["bias"]), 1)[..., None]}
    groups = {name: value.unflatten(0, (num_agents, -1)).mean(1) for name, value in groups.items()}
    for name in ("narrow", "wide"):
        groups[name] = tangent(previous[name], groups[name])
    return meta.layout.flatten(groups)


def weight_step(layout, previous, new):
    """(A, W) each agent's applied weight displacement in the flat writer's layout (chord of the sphere rows)."""
    return (layout.flatten({name: new[name] for name in GROUPS})
            - layout.flatten({name: previous[name] for name in GROUPS}))


def in_sample_gain_ratio(meta, previous, step, gradient, alpha, beta, noise, data, kl):
    """(A,) first-order in-sample gain gradient . step of each agent's write over the gain of a plain gradient write
    of the same policy KL (ported from mw_horizon_v1); also that gradient write's (A, W) step, to grade it out of
    sample on the next rollout."""
    norm = gradient.norm(dim=1).clamp_min(1e-30)
    direction = meta.layout.unflatten(gradient / norm[:, None])

    def probe_kl(eps):
        rows, _ = retract(previous, direction, eps)
        return meta.policy_kl(alpha, beta, previous, {**previous, **rows}, noise, data)

    eps = torch.full_like(norm, 1e-2)
    eps = eps * (kl / probe_kl(eps).clamp_min(1e-12)).sqrt()
    curvature = 2.0 * probe_kl(eps).clamp_min(1e-12) / eps.square()
    reach = (2.0 * kl / curvature).sqrt()
    return (gradient * step).sum(1) / (reach * norm), gradient * (reach / norm)[:, None]


def head_span_fraction(head, gradient):
    """(A,) share of each gradient row's squared norm inside the column span of the write head (W, d), and the
    head's numerical rank. QR, then an SVD of the small R factor, gives an orthonormal basis of exactly that span
    (rank at matrix_rank's default tolerance); a random direction scores about rank / W."""
    q, r = torch.linalg.qr(head)
    u, singular, _ = torch.linalg.svd(r)
    keep = singular > singular.max() * max(head.shape) * torch.finfo(head.dtype).eps
    coordinates = (gradient @ q) @ u * keep
    return coordinates.square().sum(1) / gradient.square().sum(1).clamp_min(1e-30), keep.sum()

ROW_FIELDS = ("obs", "native", "reward", "rtg", "adv", "outer_adv", "start", "end", "age", "remaining", "exec_logp")


class Write(NamedTuple):
    """One executed write: the state before it, its weight noise, its rollout, the rule that wrote, and per
    agent whether its output became that agent's next state (False across warmups and lifetime resets)."""

    previous: dict
    noise: dict
    data: dict
    rule: dict
    keep: np.ndarray


def rule_credit(rewards, terminations, truncations, step_truncated, gae_fn, num_agents, gamma, complete_horizon):
    """The rule's own credit (as v1), from (T, N) rollout tensors: (rtg, adv), both (N, T), env-major.

    Leave-one-out reward-to-go. Time limits and the rollout end cut the discounted tail; it is bootstrapped
    with the agent's mean return over steps whose horizon (through the next cut) is complete -- a constant
    per agent, not the critic. adv subtracts the mean of the agent's other envs; both are RMS-normalized per
    agent.
    """
    steps, envs = rewards.shape
    per_agent = envs // num_agents
    zeros = torch.zeros_like(rewards)
    rtg, _ = gae_fn(rewards, zeros, terminations, truncations, zeros, zeros[0], gamma, 1.0)
    rtg = rtg.T.reshape(num_agents, per_agent, steps).clone()
    complete = torch.as_tensor(steps_to_cut(step_truncated) >= complete_horizon,
                               device=rewards.device).T.reshape(num_agents, per_agent, steps).float()
    tail = ((rtg * complete).sum((1, 2)) / complete.sum((1, 2)).clamp_min(1.0)).repeat_interleave(per_agent)
    rtg, _ = gae_fn(rewards, zeros, terminations, truncations, tail.expand(steps, envs).contiguous(), tail,
                    gamma, 1.0)
    rtg = rtg.T.reshape(num_agents, per_agent, steps)
    adv = rtg - (rtg.sum(1, keepdim=True) - rtg) / (per_agent - 1)
    adv = adv / (adv.square().mean((1, 2), keepdim=True).sqrt() + 1e-8)
    rtg = rtg / (rtg.square().mean((1, 2), keepdim=True).sqrt() + 1e-8)
    return rtg.reshape(envs, steps), adv.reshape(envs, steps)


def outer_advantage(gae_fn, rewards, values, terminations, truncations, truncation_values, tail_value, gamma,
                    gae_lambda, num_agents):
    """The meta-objective's grade: GAE over the critic, standardized per agent. Returns (adv (N, T), returns (T, N))."""
    steps, envs = rewards.shape
    adv, returns = gae_fn(rewards, values, terminations, truncations, truncation_values, tail_value, gamma,
                          gae_lambda)
    adv = adv.T.reshape(num_agents, -1)
    adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-8)
    return adv.reshape(envs, steps), returns


def lifetime_seed(seed, slot, lifetime):
    """A fresh, reproducible seed for every (slot, lifetime): the actor init and the env phases."""
    return int(np.random.SeedSequence((seed, slot, lifetime)).generate_state(1)[0])


class LifetimeSchedule:
    """Per-slot lifetime clocks, counted in rollout iterations of `steps_per_iteration` slot steps.

    A full lifetime is lifetime_steps // steps_per_iteration iterations; its first `warmup` iterations are
    unrecorded phase warmup (no writes, no meta-gradient, no episode logs). With `stagger`, slot k's first
    lifetime is cut to round((k + 1) / P) of a full one, so afterwards the slots sit at evenly spread stages.
    """

    def __init__(self, num_slots, lifetime_steps, steps_per_iteration, warmup, stagger):
        self.full = lifetime_steps // steps_per_iteration
        if self.full < warmup + 1:
            raise ValueError("a lifetime must hold its warmup and at least one recorded rollout")
        self.lifetime_steps, self.steps_per_iteration, self.warmup = lifetime_steps, steps_per_iteration, warmup
        if stagger:
            slots = np.arange(1, num_slots + 1)
            first = np.floor(slots * lifetime_steps / (num_slots * steps_per_iteration) + 0.5).astype(np.int64)
            self.length = np.clip(first, warmup + 1, self.full)
        else:
            self.length = np.full(num_slots, self.full, dtype=np.int64)
        self.iteration = np.zeros(num_slots, dtype=np.int64)
        self.index = np.zeros(num_slots, dtype=np.int64)

    @property
    def warming(self):
        return self.iteration < self.warmup

    @property
    def steps(self):
        """Lifetime steps each slot has taken before its current rollout."""
        return self.iteration * self.steps_per_iteration

    def milestones(self):
        """(slot, fraction) for every milestone the current rollout reaches; the last is a full lifetime's end."""
        before = self.steps
        after = before + self.steps_per_iteration
        crossed = []
        for fraction in MILESTONES:
            target = self.full * self.steps_per_iteration if fraction == 1.0 else fraction * self.lifetime_steps
            crossed += [(int(slot), fraction) for slot in np.flatnonzero((before < target) & (target <= after))]
        return crossed

    def advance(self):
        """Finish the current rollout; returns the slots whose lifetime just ended (they restart at 0)."""
        self.iteration += 1
        ended = self.iteration >= self.length
        self.iteration[ended] = 0
        self.length[ended] = self.full
        self.index[ended] += 1
        return ended


def milestone_label(fraction, lifetime_steps):
    return f"{fraction * lifetime_steps / 1e6:g}M"


def warmup_reset_steps(offsets, warmup, num_steps):
    """Lifetime transition after which each env is reset, so its episode age is `offset` when warmup ends."""
    return warmup * num_steps - 1 - np.asarray(offsets, dtype=np.int64)


def chain_start(keeps, agent):
    """First history index of the agent's trailing run of applied writes; None when its newest was dropped.

    A dropped write (warmup, or the write a lifetime reset overwrote) cuts the chain, so a meta-gradient
    never unrolls into an earlier lifetime.
    """
    start = len(keeps)
    while start > 0 and keeps[start - 1][agent]:
        start -= 1
    return None if start == len(keeps) else start


def replace_slots(state, fresh, slots):
    """`state` with agents `slots` swapped for the agents of `fresh` (in order); every other row untouched."""
    index = torch.as_tensor(np.asarray(slots), device=next(iter(state.values())).device)
    return {name: value.index_copy(0, index, fresh[name]) for name, value in state.items()}


def reset_normalizer_rows(normalizer, rows):
    """Fresh statistics for global env `rows` (a slice) of a Split normalizer, routed to its groups."""
    for group, (begin, end) in zip(normalizer.groups, normalizer.bounds):
        low, high = max(begin, rows.start), min(end, rows.stop)
        if low < high:
            group.reset(slice(low - begin, high - begin))


def agent_rows(tree, agent):
    return {name: value[agent:agent + 1] for name, value in tree.items()}


def agent_data(data, agent, num_envs):
    rows = slice(agent * num_envs, (agent + 1) * num_envs)
    out = {name: data[name][rows] for name in ROW_FIELDS if name in data}
    out["lifetime_age"] = data["lifetime_age"][agent:agent + 1]
    out["segments"] = data["agent_segments"][agent]
    return out


def execute_write(meta, rule, start_state, noise, data):
    """One write under an explicit rule snapshot: (new state, aux)."""
    return functional_call(meta, rule, (start_state, meta.sample(start_state, noise), data, noise))


def agent_meta_gradient(meta, entries, agent, noise_now, data_now, num_envs, checkpoint_unroll=False):
    """One agent's policy-gradient loss of its newest rollout through its writes of this lifetime.

    Each write is recomputed under the snapshot that made it, so the recomputed actor is the one that ran.
    Agents are independent in the forward, so the slice is exactly that agent's part of the population
    computation. Returns (loss, recompute error, the gradient summed over snapshots, flat in parameter order).
    """
    leaves = [{name: value.detach().requires_grad_() for name, value in entry.rule.items()} for entry in entries]
    recomputed = agent_rows(entries[0].previous, agent)
    for entry, leaf in zip(entries, leaves):
        inputs = (meta, leaf, recomputed, agent_rows(entry.noise, agent), agent_data(entry.data, agent, num_envs))
        if checkpoint_unroll:
            recomputed = checkpoint(lambda *a: execute_write(*a)[0], *inputs, use_reentrant=False)
        else:
            recomputed = execute_write(*inputs)[0]
    now = agent_data(data_now, agent, num_envs)
    logp = meta.logp(meta.sample(recomputed, agent_rows(noise_now, agent)), now)
    loss = -(now["outer_adv"] * logp).mean()
    names = list(entries[0].rule)
    grads = torch.autograd.grad(loss, [leaf[name] for leaf in leaves for name in names], allow_unused=True)
    flat = []
    for j, name in enumerate(names):
        found = [g for g in grads[j::len(names)] if g is not None]
        flat.append((sum(found[1:], found[0]) if found else torch.zeros_like(entries[0].rule[name])).reshape(-1))
    return loss.detach(), (logp.detach() - now["exec_logp"]).abs().mean(), torch.cat(flat)


class AgentVotes:
    """Mean of the valid agents' unit-length meta-gradients (DiscoRL-style per-agent normalization), streamed.

    Each valid agent gets the same vote whatever its gradient's scale, so a burst cannot dominate and lifetime
    stages with different gradient scales weigh equally; Adam supplies the per-parameter scale. Nonfinite
    gradients are invalid. Only the even- and odd-slot sums of unit vectors are kept, never the population's
    gradients: at ~50M rule parameters, 16 stacked agents would hold gigabytes.
    """

    def __init__(self, size, device):
        self.sums = torch.zeros(2, size, device=device)
        self.count = torch.zeros((), dtype=torch.long, device=device)
        self.norms = []

    def add(self, flat, valid, odd):
        """One agent's flat gradient, its (device) validity and its slot parity; sync-free."""
        norm = flat.norm()
        # where, not a multiply: a dropped agent's nonfinite gradient must not reach the mean as 0 * nan.
        valid = valid & norm.isfinite()
        self.sums[int(odd)] += torch.where(valid, flat / norm.clamp_min(1e-30), 0.0)
        self.count += valid
        self.norms.append(norm)

    def result(self):
        """The mean, the valid count, the cosine between even- and odd-slot halves, and the raw per-agent norms."""
        mean = self.sums.sum(0) / self.count.clamp_min(1)
        return mean, self.count, F.cosine_similarity(self.sums[0], self.sums[1], dim=0), torch.stack(self.norms)


def combine_agent_gradients(flat, valid, odd):
    """AgentVotes over (C, D) per-agent gradients, (C,) validity and (C,) slot parity."""
    votes = AgentVotes(flat.shape[1], flat.device)
    for row, ok, parity in zip(flat, valid, odd.tolist()):
        votes.add(row, ok, parity)
    return votes.result()


def rule_state_dict(meta):
    """The rule's parameters and buffers under uncompiled names."""
    return {name.replace("_orig_mod.", ""): value.detach().clone() for name, value in meta.state_dict().items()}


def save_checkpoint(path, payload):
    """torch.save to a sibling temp file, then an atomic rename: a reader never sees a partial file."""
    temporary = f"{path}.tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


RULE_CONFIG = ("env_id", "num_envs", "num_steps", "gamma", "model_dim", "heads", "directions", "writer_dim",
               "writer_layers", "noise", "noise_init", "control_range", "staggered_starts", "write_kl", "gradient_credit")
# ablate and meta_adam_eps are deliberately not rule config: the untrained rule is the same for every setting.
"""Arguments that change what a saved rule computes without changing its parameter shapes."""


def load_checkpoint(path, meta, meta_optimizer, critic, critic_optimizer, args, device):
    """Load a meta-trained rule into uncompiled modules; deployment's own learning rates apply afterwards."""
    saved = torch.load(path, map_location=device, weights_only=True)
    mismatched = {key: (saved["args"][key], getattr(args, key)) for key in RULE_CONFIG
                  if saved["args"][key] != getattr(args, key)}
    if mismatched:
        raise ValueError(f"deployment differs from the meta-trained rule's config (saved, now): {mismatched}")
    meta.load_state_dict(saved["rule"])
    meta_optimizer.load_state_dict(saved["meta_optimizer"])
    critic.load_state_dict(saved["critic"])
    critic_optimizer.load_state_dict(saved["critic_optimizer"])
    for optimizer, lr in ((meta_optimizer, args.meta_learning_rate), (critic_optimizer, args.critic_learning_rate)):
        for group in optimizer.param_groups:
            group["lr"] = lr
    for group in meta_optimizer.param_groups:
        group["eps"] = args.meta_adam_eps
    return saved


def validate_args(args):
    if min(args.num_agents, args.num_steps, args.unroll, args.diagnostic_interval, args.critic_epochs,
           args.checkpoint_interval, args.lifetime_steps, args.env_groups) <= 0:
        raise ValueError("agent, rollout, unroll, diagnostic, critic, checkpoint and lifetime counts must be positive")
    if args.num_steps < 2:
        raise ValueError("num_steps must be at least 2: history entries own their rollout only via transposed copies")
    if not 0.0 <= args.gae_lambda <= 1.0:
        raise ValueError("gae_lambda must lie in [0, 1]")
    if args.num_envs < 2 or args.num_envs % 2:
        raise ValueError("antithetic weight noise needs an even number of environments per agent")
    if args.env_id not in NATIVE_TASKS or args.env_threads <= 0 or (args.num_agents * args.num_envs) % args.env_groups:
        raise ValueError("the pipelined rollout needs a native MuJoCo task, threads, and evenly split env groups")
    if not args.directions or set(args.directions) - {"f", "b"} or args.model_dim % args.heads:
        raise ValueError("directions must be a non-empty string of f/b and model_dim divisible by heads")
    if min(args.writer_dim, args.writer_layers + 1) <= 0:
        raise ValueError("writer_dim must be positive and writer_layers non-negative")
    if not 0.0 < args.noise_init < math.sqrt(2.0):
        # Also keeps the matched PowerSpherical kappa = 2 dim / noise_init^2 - (dim - 1) positive for every dim.
        raise ValueError("noise_init must lie in (0, sqrt(2)) radians")
    if not args.cuda:
        raise ValueError("the meta-writer requires CUDA")
    return args


def main(args=None):
    args = validate_args(tyro.cli(Args) if args is None else args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    deploying = args.rule_checkpoint is not None
    if deploying:
        # A deployed agent lives the whole run; the rule has only seen meta-training's lifetime_steps.
        args.lifetime_steps = args.total_timesteps
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    P, E, T = args.num_agents, args.num_envs, args.num_steps
    N, steps_per_iteration = P * E, E * T
    horizon = episode_horizon(args.env_id) if args.staggered_starts and E > 1 else 0
    warmup = math.ceil(horizon / T)
    args.num_iterations = args.total_timesteps // steps_per_iteration
    if args.num_iterations <= warmup:
        raise ValueError("total_timesteps must cover the phase warmup and a recorded rollout")
    schedule = LifetimeSchedule(P, args.lifetime_steps, steps_per_iteration, warmup, stagger=not deploying)
    stamp = int(time.time())
    names = [args.exp_name] + [f"{args.exp_name}_a{k}" for k in range(1, P)]
    run_names = [f"{args.env_id}__{name}__{args.seed}__{stamp}" for name in names]
    checkpoint_path = os.path.join("runs", run_names[0], "rule.pt")
    resources = ExitStack()
    writers = []
    for run_name in run_names:
        writers.append(SummaryWriter(f"runs/{run_name}"))
        resources.callback(writers[-1].close)
    log = writers[0]
    try:
        log.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                     "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        log.add_text("population", ",".join(run_names))
        envs = make_split_mujoco_vector_env(args.env_id, N, num_groups=args.env_groups,
                                            num_threads=args.env_threads, capture_video=args.capture_video,
                                            run_name=run_names[0])
        resources.callback(envs.close)
        space = envs.single_action_space
        low, high = np.asarray(space.low, dtype=np.float32), np.asarray(space.high, dtype=np.float32)
        obs_shape = envs.single_observation_space.shape
        obs_dim, act_dim = int(np.prod(obs_shape)), int(np.prod(space.shape))
        layout = Layout(obs_dim, 2 * act_dim, max(1, round(2.0 * (WIDTH + 1) / 3.0)))
        log_action_scale = torch.as_tensor(np.log(high - low), device=device)

        state = initial_state(layout, args, device, [lifetime_seed(args.seed, k, 0) for k in range(P)])
        meta = MetaWriter(layout, args, log_action_scale).to(device)
        meta_optimizer = torch.optim.Adam(meta.parameters(), lr=args.meta_learning_rate, betas=(0.9, 0.99),
                                          eps=args.meta_adam_eps, fused=True)
        critic = MetaCritic(obs_dim).to(device)
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=args.critic_learning_rate, eps=1e-5, fused=True)
        trained_horizon = meta_steps = 0
        if deploying:
            saved = load_checkpoint(args.rule_checkpoint, meta, meta_optimizer, critic, critic_optimizer, args,
                                    device)
            trained_horizon, meta_steps = saved["lifetime_steps"], saved["meta_steps"]
            log.add_text("rule_checkpoint", f"{args.rule_checkpoint} (meta-step {meta_steps}, "
                                            f"meta-trained lifetimes of {trained_horizon} steps)")
        value_loss_fn = critic_loss
        if args.compile:
            meta.actor = torch.compile(actor_forward, dynamic=False)
            meta.flat = torch.compile(meta.flat, dynamic=False)
            value_loss_fn = torch.compile(critic_loss, dynamic=False)
        rule_parameters = dict(meta.named_parameters())
        # PROBE bookkeeping
        param_sizes = [p.numel() for p in rule_parameters.values()]
        _names = list(rule_parameters)
        delta_w_index = next(i for i, n in enumerate(_names) if n.endswith("flat.delta.weight") or n.endswith("_orig_mod.delta.weight"))
        delta_bias_index = next(i for i, n in enumerate(_names) if n.endswith("_orig_mod.delta.bias") or n.endswith("flat.delta.bias"))
        gate_w_index = next(i for i, n in enumerate(_names) if n.endswith("gradient_gate.weight"))
        print("PROBE indices", _names[delta_w_index], _names[delta_bias_index], _names[gate_w_index])
        meta_probe, meta_flats, probe_log = {}, {}, []
        probe_dir = os.path.join("benchmarks", "mw_research", "analysis_v6", "probe_out")
        os.makedirs(os.path.join(probe_dir, "dumps"), exist_ok=True)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        bootstraps = TruncationBootstrapCache(T, N, obs_shape)
        noise_generator = torch.Generator(device=device).manual_seed(args.seed + 1000 * args.noise_seed)

        host_actor = make_population_actor(N, obs_dim, layout.logits, layout.hidden, WIDTH)
        sampler = np.random.default_rng(args.seed)
        policy = GroupedBetaPolicy(host_actor, sampler, envs.bounds, act_dim, low, high)
        transfer = RolloutTransfer(T, N, obs_shape, device, non_blocking=args.non_blocking_transfers,
                                   fields={"observations": obs_shape, "native_actions": (act_dim,)})
        resources.callback(transfer.close)
        obs_norm = SplitObsNorm(envs.group_sizes, obs_shape)
        rew_norm = SplitRewardNorm(envs.group_sizes, args.gamma)
        rollout = PipelinedRollout(envs, policy, obs_norm, rew_norm)
        resources.callback(rollout.close)

        global_step = 0
        ages = np.zeros(N, dtype=np.int64)
        suppress = np.zeros(N, dtype=bool)
        reset_after = np.full(N, -1, dtype=np.int64)
        recent = [deque(maxlen=2 * E) for _ in range(P)]

        def begin_lifetime(slot):
            """Per-env bookkeeping of a slot's new lifetime; returns the lifetime's seed."""
            rows = slice(slot * E, (slot + 1) * E)
            seed = lifetime_seed(args.seed, slot, int(schedule.index[slot]))
            if horizon:
                offsets = compute_phase_offsets(E, horizon, seed)
                reset_after[rows] = warmup_reset_steps(offsets, warmup, T)
            suppress[rows] = False
            ages[rows] = 0
            recent[slot].clear()
            writers[slot].add_scalar("charts/lifetime_index", int(schedule.index[slot]), global_step)
            return seed

        raw_obs, _ = envs.reset(seed=args.seed)
        next_obs = obs_norm.normalize(raw_obs)
        for slot in range(P):
            begin_lifetime(slot)

        def restart(state, slots, next_obs):
            """Fresh actor, optimizer state, normalizer rows and envs for `slots`; the old episodes end unlogged."""
            fresh = initial_state(layout, args, device, [begin_lifetime(int(slot)) for slot in slots])
            state = replace_slots(state, fresh, slots)
            for slot in slots:
                rows = slice(slot * E, (slot + 1) * E)
                reset_normalizer_rows(obs_norm, rows)
                reset_normalizer_rows(rew_norm, rows)
                raw = np.stack([np.asarray(envs.reset_at(i)[0]) for i in range(rows.start, rows.stop)])
                next_obs[rows] = obs_norm.normalize(raw, rows=rows)
            return state

        def obs_stats():
            means = np.concatenate([g.means for g in obs_norm.groups])
            variances = np.concatenate([g.variances for g in obs_norm.groups])
            return means.copy(), variances.copy()

        L = layout.logits
        act_dim_ = L // 2

        def probe_record(iteration, step, probes, alpha, beta, data, returns, values, previous, state, warming,
                         raw_reward_sum):
            """PROBE: per-agent numbers of one iteration (host floats / small arrays)."""
            out = {"iteration": iteration, "step": step, "agents": {}}
            means, variances = obs_stats()
            with torch.no_grad():
                for k in range(P):
                    rows = slice(k * E, (k + 1) * E)
                    a, b = alpha[rows], beta[rows]
                    conc = a + b
                    nat = data["native"][rows]
                    act = 2.0 * nat - 1.0
                    ctrl = 0.1 * act.square().sum(-1)
                    rec = {"conc_mean": conc.mean(), "conc_max": conc.max(), "conc_median": conc.median(),
                           "near_bound": ((nat < 0.005) | (nat > 0.995)).float().mean(),
                           "mean_abs_action": act.abs().mean(),
                           "ctrl_cost": ctrl.mean(),
                           "raw_reward": float(raw_reward_sum[rows].mean() / T),
                           "exec_logp": data["exec_logp"][rows].mean(),
                           "mean_alpha_minus_beta_over_conc": ((a - b) / conc).abs().mean(),
                           "outer_adv_maxabs": data["outer_adv"][rows].abs().max(),
                           "outer_adv_frac3": (data["outer_adv"][rows].abs() > 3).float().mean(),
                           "rule_adv_maxabs": data["adv"][rows].abs().max(),
                           "adv_corr": torch.corrcoef(torch.stack((data["outer_adv"][rows].flatten(), data["adv"][rows].flatten())))[0, 1],
                           "critic_ev": 1.0 - (returns[:, rows] - values[:, rows]).var() / (returns[:, rows].var() + 1e-8),
                           "critic_mse": (returns[:, rows] - values[:, rows]).square().mean(),
                           "narrow_log_kappa": state["log_kappa"][k, layout.slices["narrow"]].mean(),
                           "wide_log_kappa": state["log_kappa"][k, layout.slices["wide"]].mean(),
                           "scalars_log_sigma": state["log_sigma"][k].mean(),
                           "log_gain_max": state["scalars"][k, :L, 0].max(), "log_gain_mean": state["scalars"][k, :L, 0].mean(),
                           "bias_absmax": state["scalars"][k, L:, 0].abs().max()}
                    for d in range(act_dim_):
                        rec[f"conc_dim{d}"] = conc[..., d].mean()
                        rec[f"native_dim{d}"] = nat[..., d].mean()
                        rec[f"nearbound_dim{d}"] = ((nat[..., d] < 0.005) | (nat[..., d] > 0.995)).float().mean()
                    rec = {key: float(v) for key, v in rec.items()}
                    rec["raw_reward"] += 0.0
                    rec["forward_reward"] = rec["raw_reward"] + rec["ctrl_cost"]
                    obs_k = data["obs"][rows].cpu().numpy()
                    raw = obs_k * np.sqrt(variances[rows][:, None] + 1e-8) + means[rows][:, None]
                    rec["root_angle_mean"] = float(raw[..., 1].mean())
                    rec["root_angle_absmax"] = float(np.abs(raw[..., 1]).max())
                    rec["flipped_frac"] = float((np.abs(raw[..., 1]) > np.pi / 2).mean())
                    rec["x_vel_mean"] = float(raw[..., 8].mean())
                    rec["obs_clip_frac"] = float((np.abs(obs_k) >= 9.99).mean())
                    rec["log_gain"] = state["scalars"][k, :L, 0].cpu().numpy()
                    rec["bias"] = state["scalars"][k, L:, 0].cpu().numpy()
                    rec["conc_dim_max"] = conc.amax((0, 1)).cpu().numpy()
                    pr = probes[k]
                    if pr:
                        g = pr["grad_in"][0]
                        sl = layout.slices
                        n_narrow, n_wide = layout.sizes[0], layout.sizes[1]
                        head_start = n_narrow + (4 * layout.hidden) * layout.width
                        parts = {"narrow": slice(0, n_narrow), "wide_trunk": slice(n_narrow, head_start),
                                 "head": slice(head_start, n_narrow + n_wide),
                                 "log_gain": slice(n_narrow + n_wide, n_narrow + n_wide + L),
                                 "bias": slice(n_narrow + n_wide + L, n_narrow + n_wide + 2 * L)}
                        tot = g.square().sum()
                        for name, ps in parts.items():
                            rec[f"g_share_{name}"] = float(g[ps].square().sum() / tot)
                            rec[f"dW_rms_{name}"] = float(pr["dW"][0, ps].square().mean().sqrt())
                            rec[f"dG_rms_{name}"] = float(pr["dG"][0, ps].square().mean().sqrt())
                        for key in ("full_kl32", "first_scale", "landed32", "scale", "written_kl32", "full_kl64",
                                    "landed64", "written_kl64", "conc0_64", "conc0_64_max"):
                            rec[key] = float(pr[key].reshape(-1)[0])
                        rec["curve64"] = pr["curve64"][0].cpu().numpy()
                        rec["curve32"] = pr["curve32"][0].cpu().numpy()
                        rec["dW_scalars"] = pr["dW"][0, -2 * L:].cpu().numpy()
                        rec["dG_scalars"] = pr["dG"][0, -2 * L:].cpu().numpy()
                        rec["g_scalars"] = g[-2 * L:].cpu().numpy()
                        rec["applied_log_gain_step"] = (pr["delta_scalars"][0, :L] * pr["scale"].reshape(-1)[0]).cpu().numpy()
                        rec["applied_log_gain_step_maxabs"] = float(np.abs(rec["applied_log_gain_step"]).max())
                        rec["control_tanh_mean"] = float(torch.tanh(pr["control"]).mean())
                    out["agents"][k] = rec
            return out

        with torch.no_grad():
            noise = meta.draw_noise(state, noise_generator)
            weights = meta.sample(state, noise)
        host_actor.load(weights)
        rollout.start(next_obs)

        timer = PhaseTimer()
        start_time = time.perf_counter()
        step_ages = np.zeros((T, N), dtype=np.float32)
        step_done = np.zeros((T, N), dtype=bool)
        step_truncated = np.zeros((T, N), dtype=bool)
        raw_reward_sum = np.zeros(N, dtype=np.float64)
        remaining = ((T - torch.arange(T, device=device, dtype=torch.float32)) / T).expand(N, T)
        history = deque(maxlen=args.unroll)
        last_step, last_kept, graded = None, np.zeros(P, dtype=bool), None
        complete_horizon = math.ceil(3.0 / (1.0 - args.gamma))
        completed_lifetimes = 0
        counters = {"meta_steps": meta_steps}
        interval_start, interval_step = time.perf_counter(), global_step
        # Registered last, so it is shut down (waiting for a running meta update) before anything it uses.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="meta_update")
        resources.callback(executor.shutdown)
        pending = None

        def meta_update(entries, noise_now, data_now, critic_batch, iteration, step):
            """One rollout's meta-step on the writes that produced its actor, then the critic's update.

            Touches only the rule, the critic and their optimizers, which the main thread leaves alone while
            it steps the next rollout. functional_call swaps snapshot tensors into `meta` while it runs, so the
            main thread must not call `meta` or the critic before meta_wait. Returns host metrics;
            gather_metrics is its one sync besides the meta-step's skip decision.
            """
            started = time.perf_counter()
            named = {}
            keeps = [entry.keep for entry in entries]
            agents, losses, errors = [], [], []
            votes = AgentVotes(sum(p.numel() for p in rule_parameters.values()), device)
            for agent in range(P):
                start = chain_start(keeps, agent)
                if start is None:
                    continue
                loss, error, flat = agent_meta_gradient(meta, entries[start:], agent, noise_now, data_now, E,
                                                        args.checkpoint_unroll)
                # A chain that no longer reproduces the executed policy differentiates weights that never ran:
                # its gradient is for another trajectory, so it is dropped rather than scaled.
                votes.add(flat, error <= args.recompute_tolerance, agent % 2 == 1)
                # PROBE: per-agent meta-gradient anatomy (norm per component, kept in bf16 for cosines).
                with torch.no_grad():
                    parts = flat.split(param_sizes)
                    comp = {}
                    for pname, part in zip(rule_parameters, parts):
                        c = rule_component(pname)
                        comp[c] = comp.get(c, 0.0) + part.float().square().sum()
                    meta_probe[agent] = {"loss": loss, "error": error, "norm": flat.norm(),
                                         "valid": error <= args.recompute_tolerance,
                                         **{f"gn_{c}": v.sqrt() for c, v in comp.items()},
                                         "delta_bias_scalars_gn": parts[delta_bias_index][-layout.sizes[2]:].norm(),
                                         "delta_w_scalars_gn": parts[delta_w_index].view(-1, args.writer_dim)[-layout.sizes[2]:].norm(),
                                         "gate_w_scalars_gn": parts[gate_w_index].view(-1, args.writer_dim)[-layout.sizes[2]:].norm()}
                    meta_flats[agent] = flat.to(torch.bfloat16)
                del flat
                agents.append(agent)
                losses.append(loss)
                errors.append(error)
            if agents:
                errors = torch.stack(errors)
                mean, count, split, norms = votes.result()
                with torch.no_grad():
                    for a_, fl in meta_flats.items():
                        fl = fl.float()
                        meta_probe[a_]["cos_mean"] = F.cosine_similarity(fl, mean, dim=0)
                        others = [meta_flats[b].float() / meta_flats[b].float().norm() for b in meta_flats if b != a_ and bool(meta_probe[b]["valid"])]
                        if others:
                            meta_probe[a_]["cos_others"] = F.cosine_similarity(fl, sum(others), dim=0)
                    meta_flats.clear()
                # Diagnostics over finite chains only (sync-free; 0 when none is): a nonfinite agent is already
                # dropped and only counted, so it must not fail the run's finiteness check.
                losses = torch.stack(losses)
                log_norms = norms.clamp_min(1e-30).log10()
                finite = losses.isfinite() & errors.isfinite() & log_norms.isfinite()
                nan = torch.full_like(losses, math.nan)
                losses, errors, log_norms = (torch.where(finite, v, nan) for v in (losses, errors, log_norms))
                named.update({"meta/outer_loss": losses.nanmean().nan_to_num(0.0),
                              "meta/recompute_logp_error": errors.nanmean().nan_to_num(0.0),
                              "meta/recompute_logp_error_max": errors.nan_to_num(0.0).max(),
                              "meta/nonfinite_agents": (~finite).sum().float(),
                              "meta/recompute_rejected": 1.0 - count / len(agents),
                              "meta/contributing_agents": count.float(), "meta/grad_split_cosine": split,
                              "meta/agent_grad_norm_log10_median": log_norms.nanmedian().nan_to_num(0.0),
                              "meta/agent_grad_norm_log10_range": (log_norms.nan_to_num(-math.inf).max()
                                                                   - log_norms.nan_to_num(math.inf).min()
                                                                   ).nan_to_num(0.0, neginf=0.0)})
                # Adam must not step (its momentum would) without a valid gradient.
                if count.item():
                    grads = mean.split([p.numel() for p in rule_parameters.values()])
                    for parameter, grad in zip(rule_parameters.values(), grads):
                        parameter.grad = grad.view_as(parameter)
                    for component in set(map(rule_component, rule_parameters)):
                        named[f"meta/grad_norm_{component}"] = torch.stack(
                            [parameter.grad.square().sum() for name, parameter in rule_parameters.items()
                             if rule_component(name) == component]).sum().sqrt()
                    named["meta/grad_norm"] = nn.utils.clip_grad_norm_(
                        rule_parameters.values(), args.meta_max_grad_norm, foreach=True)
                    meta_optimizer.step()
                    meta_optimizer.zero_grad(set_to_none=True)
                    counters["meta_steps"] += 1

            flat_obs, flat_age, flat_returns, flat_values = critic_batch
            for _ in range(args.critic_epochs):
                value_loss = value_loss_fn(critic, flat_obs, flat_age, flat_returns, flat_values, args.value_clip)
                critic_optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), args.critic_max_grad_norm, foreach=True)
                critic_optimizer.step()
                critic.normalize()
            named["critic/value_loss"] = value_loss.detach()
            named["meta/rule_finite"] = torch.stack([parameter.isfinite().all()
                                                     for parameter in rule_parameters.values()]).all()
            logged = gather_metrics(named)
            logged["timing/meta_update_wall_s"] = time.perf_counter() - started
            return iteration, step, logged

        def finish_meta_update(result):
            """Log a finished meta update and, only once the rule is checked finite, checkpoint it."""
            iteration, step, logged = result
            if logged["meta/rule_finite"] != 1.0 or any(not np.isfinite(value) for value in logged.values()):
                raise FloatingPointError(f"nonfinite rule or meta metrics: {logged}")
            for name, value in logged.items():
                log.add_scalar(name, value, step)
            log.add_scalar("meta/meta_steps", counters["meta_steps"], step)
            if iteration % args.checkpoint_interval == 0 or iteration == args.num_iterations:
                save_rule(checkpoint_path, iteration, step)

        def save_rule(path, iteration, step):
            save_checkpoint(path, {
                "rule": rule_state_dict(meta), "meta_optimizer": meta_optimizer.state_dict(),
                "critic": critic.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
                "lifetime_steps": trained_horizon or args.lifetime_steps, "meta_steps": counters["meta_steps"],
                "iteration": iteration, "global_step": step, "completed_lifetimes": completed_lifetimes,
                "env_id": args.env_id, "args": {key: value for key, value in vars(args).items()},
            })

        if not deploying:
            # The untrained rule, deployable through the same path: the control a meta-trained rule must beat.
            save_rule(os.path.join("runs", run_names[0], "rule_init.pt"), 0, 0)

        for iteration in range(1, args.num_iterations + 1):
            warming = schedule.warming.copy()
            steps_before = schedule.steps.copy()
            # Warmup resets that land in this rollout, by step: they establish each env's episode phase.
            forced_at = {}
            for slot in np.flatnonzero(warming):
                base = int(schedule.iteration[slot]) * T
                for index in range(slot * E, (slot + 1) * E):
                    if 0 <= reset_after[index] - base < T:
                        forced_at.setdefault(int(reset_after[index] - base), []).append(index)
            raw_reward_sum.fill(0.0)
            for step in range(T):
                with timer.span("env", use_cuda=False):
                    # The fused actor runs inside the physics pipeline, so `env` is physics plus the actor it hides;
                    # `rollout` is the host bookkeeping. Physics of the next step overlaps this one's bookkeeping
                    # unless an env is reset after it.
                    tr = rollout.step(prefetch=step < T - 1 and step not in forced_at)
                with timer.span("rollout", use_cuda=False):
                    truncs = tr.truncations
                    forced = forced_at.get(step)
                    if forced:
                        # A warmup reset is a truncation: transition_observations keeps the pre-reset state.
                        truncs = truncs.copy()
                        truncs[forced] = True
                        restarted = tr.next_observations
                        for index in forced:
                            raw = np.asarray(envs.reset_at(index)[0])[None]
                            restarted[index] = obs_norm.normalize(raw, rows=slice(index, index + 1))[0]
                        rollout.start(restarted)
                    bootstraps.push_normalized(step, truncs, tr.transition_observations)
                    done = np.logical_or(tr.terminations, truncs)
                    step_ages[step] = ages
                    step_done[step] = done
                    step_truncated[step] = truncs
                    ages += 1
                    ages[done] = 0
                    raw_reward_sum += tr.raw_rewards
                    transfer.push(step, tr.rewards, tr.terminations, truncs, observations=tr.observations,
                                  native_actions=tr.native)
                global_step += E
                finished = tr.infos.get("_final_info")
                if finished is not None and finished.any():
                    for index in np.flatnonzero(finished):
                        slot, info = index // E, tr.infos["final_info"][index]
                        if warming[slot] or not info or "episode" not in info:
                            continue
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        episodic_return = float(info["episode"]["r"])
                        recent[slot].append(episodic_return)
                        writers[slot].add_scalar("charts/episodic_return", episodic_return, global_step)
                        writers[slot].add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        if slot == 0:
                            print(f"global_step={global_step}, episodic_return={episodic_return}")

            for slot in np.flatnonzero(warming & (schedule.iteration == warmup - 1)):
                # Warmup ends: an episode already under way started inside it, so its completion is skipped once.
                rows = slice(slot * E, (slot + 1) * E)
                suppress[rows] = ages[rows] > 0

            # The previous rollout's meta-step and critic update ran during this rollout; both must land before
            # the critic grades this rollout and before the rule writes again.
            with timer.span("meta_wait", use_cuda=False):
                if pending is not None:
                    finish_meta_update(pending.result())
                    pending = None

            with timer.span("update"):
                with torch.no_grad():
                    age = lifetime_age(steps_before).to(device)
                    batch = transfer.upload()
                    rtg, adv = rule_credit(batch.rewards, batch.terminations, batch.truncations, step_truncated,
                                           gae_fn, P, args.gamma, complete_horizon)
                    # The meta-objective's grade: GAE over the population's V(s, lifetime age), per agent.
                    obs = batch.fields["observations"]
                    env_age = (2.0 * age - 1.0).repeat_interleave(E)[:, None]
                    critic_age = env_age.expand(T, N, 1)
                    values = critic(obs, critic_age)
                    truncation_values = torch.zeros_like(values)
                    final_obs, slots = bootstraps.entries(device)
                    bootstraps.reset()
                    if slots.numel():
                        truncation_values.view(-1).index_copy_(0, slots, critic(final_obs, env_age[slots % N]))
                    # Before any lifetime reset rewrites the slot's next observations.
                    tail_value = critic(transfer.observation(rollout.observations), env_age)
                    outer_adv, returns = outer_advantage(gae_fn, batch.rewards, values, batch.terminations,
                                                         batch.truncations, truncation_values, tail_value,
                                                         args.gamma, args.gae_lambda, P)
                    episode_age = torch.as_tensor(step_ages, device=device).T
                    data = {
                        "obs": obs.transpose(0, 1).contiguous(),
                        "native": batch.fields["native_actions"].transpose(0, 1).contiguous(),
                        "reward": batch.rewards.T.contiguous(), "rtg": rtg, "adv": adv, "outer_adv": outer_adv,
                        "start": (episode_age == 0).float(),
                        "end": torch.maximum(batch.terminations, batch.truncations).T.contiguous(),
                        "age": episode_age / max(horizon, T), "remaining": remaining, "lifetime_age": age,
                        "agent_segments": [packed_segments(step_done[:, k * E:(k + 1) * E], device)
                                           for k in range(P)],
                    }
                    alpha, beta, logp = meta.policy(meta.actor(weights, data["obs"]), data["native"])
                    data["exec_logp"] = logp.sum(-1)
                    # Owned copies: the next upload overwrites the batch views the meta update would read.
                    critic_batch = (obs.flatten(0, 1).clone(), critic_age.flatten(0, 1).clone(),
                                    returns.flatten().clone(), values.flatten().clone())
                named = {"policy/concentration": (alpha + beta).mean(), "critic/explained_variance":
                         1.0 - (returns - values).var() / (returns.var() + 1e-8)}

            with timer.span("write"):
                with torch.no_grad():
                    # The executed writes, per agent exactly as the meta-gradient recomputes them, and the
                    # snapshot that lets it do so. Warming agents keep their fresh state.
                    rule = {name: parameter.detach().clone() for name, parameter in rule_parameters.items()}
                    rollout_noise = noise
                    outputs, probes = [], []
                    for k in range(P):
                        meta._probe_on, meta._probe = not warming[k], {}
                        outputs.append(execute_write(meta, rule, agent_rows(state, k), agent_rows(noise, k),
                                                     agent_data(data, k, E)))
                        probes.append(meta._probe)
                    meta._probe_on = False
                    written = {name: torch.cat([new[name] for new, _ in outputs]) for name in state}
                    keep = ~warming
                    applied = torch.as_tensor(keep, device=device)
                    previous = state
                    state = {name: torch.where(applied.view(-1, *(1,) * (value.dim() - 1)), value, previous[name])
                             for name, value in written.items()}
                    aux = {key: torch.cat([a[key] for _, a in outputs])
                           for key in ("proposed_kl", "written_kl", "trust_scale", "angle")}
                    if (iteration - 1) % args.diagnostic_interval == 0 and keep.any():
                        # Can the write head express the meta-objective's own gradient? Never fed to the writer.
                        fraction, rank = head_span_fraction(meta.flat.delta.weight,
                                                            policy_gradient(meta, weights, previous, data, P))
                        named["write/head_span_gradient_fraction"] = fraction[applied].mean()
                        named["write/head_rank"] = rank.float()

                    # lead-horizon's direction metrics: write cosine between consecutive writes, the in-sample gain
                    # ratio against a same-KL policy-gradient write, and both graded out of sample on the next
                    # rollout's policy gradient (write/oos_gain vs write/oos_gain_gradient_write).
                    step_now = weight_step(layout, previous, state)
                    consecutive = torch.as_tensor(keep & last_kept, device=device)
                    if consecutive.any():
                        named["write/write_cosine"] = F.cosine_similarity(step_now, last_step, dim=1)[consecutive].mean()
                    last_step, last_kept = step_now, keep.copy()
                    if (iteration - 1) % args.diagnostic_interval == 0 and keep.any():
                        gradient_now = policy_gradient(meta, weights, previous, data, P)
                        ratio, gradient_step = in_sample_gain_ratio(meta, previous, step_now, gradient_now, alpha,
                                                                    beta, rollout_noise, data,
                                                                    aux["written_kl"].clamp_min(1e-6))
                        named["write/in_sample_gain_ratio"] = ratio[applied].mean()
                        graded = (step_now, gradient_step, keep.copy())
                    elif graded is not None:
                        held = policy_gradient(meta, weights, previous, data, P)
                        unit = held / held.norm(dim=1, keepdim=True).clamp_min(1e-30)
                        both = torch.as_tensor(graded[2] & keep, device=device)
                        if both.any():
                            named["write/oos_gain"] = (unit * graded[0]).sum(1)[both].mean()
                            named["write/oos_gain_gradient_write"] = (unit * graded[1]).sum(1)[both].mean()
                        graded = None

                    for slot, fraction in schedule.milestones():
                        if recent[slot]:
                            log.add_scalar(f"meta_train/lifetime_return_at_"
                                           f"{milestone_label(fraction, args.lifetime_steps)}",
                                           float(np.mean(recent[slot])), global_step)
                    if trained_horizon:
                        steps_after = steps_before + steps_per_iteration
                        if np.any((steps_before < trained_horizon) & (trained_horizon <= steps_after)):
                            message = f"lifetime step {trained_horizon}: past the meta-trained horizon"
                            log.add_text("deploy/past_meta_trained_horizon", message, global_step)
                            print(message)
                        named["deploy/past_meta_trained_horizon"] = torch.tensor(
                            float(np.mean(steps_after > trained_horizon)))
                    ended = schedule.advance() if iteration < args.num_iterations else np.zeros(P, dtype=bool)
                    if ended.any():
                        completed_lifetimes += int(ended.sum())
                        keep = keep & ~ended
                        state = restart(state, np.flatnonzero(ended), rollout.observations)
                        rollout.start(rollout.observations)
                    # This rollout's meta-gradient differentiates the writes that produced its actor: the history
                    # before this write. The write itself used the rule from before that meta-step, so the
                    # meta-step lands one write later -- exact, since every snapshot recomputes what ran.
                    meta_entries = list(history)
                    history.append(Write(previous, rollout_noise, data, rule, keep))
                    noise = meta.draw_noise(state, noise_generator)
                    weights = meta.sample(state, noise)
                host_actor.load(weights)

            if applied.any():
                named["write/proposed_kl"] = aux["proposed_kl"][applied].mean()
                named["write/proposed_kl_max"] = aux["proposed_kl"][applied].max()
                named["write/kl"] = aux["written_kl"][applied].mean()
                named["write/trust_scale"] = aux["trust_scale"][applied].mean()
                named["write/trust_active"] = (aux["trust_scale"][applied] < 1.0).float().mean()
                for name in GROUPS:
                    named[f"write/{name}_angle"] = aux["angle"][applied][:, layout.slices[name]].mean()
            for name in GROUPS:
                rows = layout.slices[name]
                if args.noise == "tangent_gaussian":
                    named[f"meta/{name}_log_sigma"] = state["log_sigma"][:, rows].mean()
                elif name == "scalars":
                    named["meta/scalars_log_sigma"] = state["log_sigma"].mean()
                else:
                    named[f"meta/{name}_log_kappa"] = state["log_kappa"][:, rows].mean()
            named["meta/memory_rms"] = state["memory"].square().mean().sqrt()
            keys = F.normalize(state["memory"], dim=1)
            overlap = keys @ keys.T
            named["meta/memory_agent_cosine"] = (overlap.sum() - overlap.diagonal().sum()) / max(P * (P - 1), 1)
            if applied.any():
                named["meta/memory_step_cosine"] = F.cosine_similarity(
                    state["memory"], previous["memory"], dim=1)[applied].mean()
            record = probe_record(iteration, global_step, probes, alpha, beta, data, returns, values, previous, state,
                                  warming, raw_reward_sum)
            probe_log.append(record)
            for k_, rec in record["agents"].items():
                for key, value in rec.items():
                    if np.ndim(value) == 0:
                        writers[k_].add_scalar(f"probe/{key}", float(value), global_step)
            dump = (82 <= iteration <= 92) or iteration >= 150 or any(
                not np.isfinite(rec.get("written_kl32", 0.0)) or rec.get("written_kl32", 0.0) > 1.0
                or not np.isfinite(rec.get("full_kl32", 0.0)) for rec in record["agents"].values())
            if dump:
                torch.save({"iteration": iteration, "step": global_step,
                            "previous": {k_: v.cpu() for k_, v in previous.items()},
                            "state": {k_: v.cpu() for k_, v in state.items()},
                            "alpha": alpha.cpu(), "beta": beta.cpu(),
                            "data": {k_: data[k_].cpu() for k_ in ("obs", "native", "reward", "adv", "outer_adv", "exec_logp")},
                            "obs_mean": obs_stats()[0], "obs_var": obs_stats()[1],
                            "probes": [{k_: v.cpu() for k_, v in pr.items()} for pr in probes]},
                           os.path.join(probe_dir, "dumps", f"it{iteration:04d}.pt"))
            logged = gather_metrics(named)
            if any(not np.isfinite(value) for value in logged.values()):
                torch.save(probe_log, os.path.join(probe_dir, "probe_log.pt"))
                raise FloatingPointError(f"nonfinite meta metrics: {logged}")

            for name, value in logged.items():
                log.add_scalar(name, value, global_step)
            log.add_scalar("meta/completed_lifetimes", completed_lifetimes, global_step)
            log.add_scalar("meta/warming_slots", int(warming.sum()), global_step)
            now = time.perf_counter()
            sps = int(global_step / (now - start_time))
            for k, agent_writer in enumerate(writers):
                agent_writer.add_scalar("charts/mean_reward", raw_reward_sum[k * E:(k + 1) * E].mean() / T, global_step)
                agent_writer.add_scalar("charts/SPS", sps, global_step)
            log.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            log.add_scalar("charts/population_SPS", sps * P, global_step)
            log.add_scalar("perf/cuda_max_reserved_gib", torch.cuda.max_memory_reserved() / 2**30, global_step)
            for phase, timing in timer.summary().items():
                log.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {sps}")
            interval_start, interval_step = time.perf_counter(), global_step

            # After the timer summary, whose sync would otherwise wait on the worker's kernels; a serial
            # meta-step therefore reports in the next window.
            job = (meta_entries, rollout_noise, data, critic_batch, iteration, global_step)
            if args.overlap_meta:
                pending = executor.submit(meta_update, *job)  # runs while the main thread steps the next rollout
            else:
                with timer.span("meta_serial", use_cuda=False):
                    meta_probe.clear()
                    try:
                        finish_meta_update(meta_update(*job))
                    finally:
                        probe_log[-1]["meta"] = {a_: {k_: float(v) for k_, v in d.items()} for a_, d in meta_probe.items()}
                        torch.save(probe_log, os.path.join(probe_dir, "probe_log.pt"))
                    for a_, d in probe_log[-1]["meta"].items():
                        for k_, v in d.items():
                            writers[a_].add_scalar(f"probe_meta/{k_}", v, global_step)

        if pending is not None:
            finish_meta_update(pending.result())
    finally:
        resources.close()
    return os.path.join("runs", run_names[0])


if __name__ == "__main__":
    main()
