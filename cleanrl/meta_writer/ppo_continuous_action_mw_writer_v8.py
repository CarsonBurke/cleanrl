# mw_writer v8: what does the writer's memory do? mw_min_v1 (gradient-input direct-weight writer, K=1 on the kept
# graph, size-normalized fp64 trust solve) with its GRU memory replaceable by `--memory`:
#   gru        mw_min_v1 unchanged (control).
#   none       m = LayerNorm(trunk(gradient_in g)): no state at all; the key is the current gradient's embedding.
#              The scale tree found the GRU saturates (rms 0.85-0.97 by ~2M) into a near-constant key.
#   attention  a 2-layer pre-norm causal transformer over the last `history` writes' tokens (each the embedded g_t
#              plus that rollout's reward rate and its change, plus a learned age embedding); m = the newest
#              position's output. Past gradients are stored raw (detached data) and re-embedded by the current
#              rule each write, so the meta-gradient runs only through the current write (still K=1) and the
#              tokens never go stale against a moving encoder. Logs attention entropy and mass by token age.
# The heads (delta = W m + (G m) * g) and the trust solve are mw_min_v1's.
# Hypothesis: if v6/mw_min's gain is agent-specific keys from g, `none` matches `gru`; attention helps only if
# write history carries credit the current gradient lacks (attention mass off age 0 will say).
import math
import os
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch, situ_glu
from cleanrl.shared.host_population_actor import make_population_actor
from cleanrl.shared.pipelined_rollout import (
    GroupedBetaPolicy, PipelinedRollout, SplitObsNorm, SplitRewardNorm, make_split_mujoco_vector_env,
)
from cleanrl.shared.ppo_loop import TruncationBootstrapCache, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

WIDTH = 64
NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))
WEIGHT_KEYS = ("first_gate", "first_up", "first_down", "second_gate", "second_up", "second_down",
               "head", "log_gain", "bias")
GROUPS = ("narrow", "wide", "scalars")
DATA_FIELDS = ("obs", "native", "outer_adv", "alpha", "beta", "exec_logp", "reward_rate")
AGE_BUCKETS = ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 1 << 30))
"""[low, high) token ages of the logged attention mass (age 0: the current write's own gradient)."""


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment; agent 0 logs under it, agent k under `<exp_name>_a<k>`"""
    seed: int = 1
    """seed of the experiment (env, actor inits, action sampling)"""
    noise_seed: int = 0
    """offset of the weight-noise generator's seed (seed + 1000 noise_seed): the trajectory replicate"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """CUDA is required"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """environment steps PER AGENT, phase warmup included"""
    num_agents: int = 4
    """agents sharing the one rule"""
    num_envs: int = 16
    """environments per agent"""
    num_steps: int = 1024
    """steps per environment per rollout (one write per rollout)"""
    gamma: float = 0.99
    """discount of the advantage and the reward normalizer"""
    gae_lambda: float = 0.95
    """lambda of the advantage"""

    # Critic: grades the agents (the meta-objective's and the gradient input's advantage)
    critic_learning_rate: float = 0.0024
    """Adam learning rate of the critic"""
    critic_epochs: int = 10
    """full-batch critic steps per rollout"""
    critic_max_grad_norm: float = 0.5
    """gradient-norm clip of the critic"""
    value_clip: float = 0.2
    """value-clipping radius of the critic loss"""

    # Rule
    meta_learning_rate: float = 5e-5
    """Adam learning rate of the rule"""
    writer_dim: int = 1024
    """width of the writer's trunk and GRU memory"""
    writer_layers: int = 2
    """pre-norm residual MLP blocks of the writer's trunk"""
    memory: Literal["gru", "none", "attention"] = "gru"
    """the writer's memory: mw_min_v1's GRU, none (the key is the current gradient's embedding), or causal
    attention over the write history"""
    history: int = 64
    """tokens (past writes, the current one included) the attention memory reads"""
    attention_layers: int = 2
    """pre-norm transformer layers of the attention memory"""
    attention_heads: int = 8
    """heads of each attention layer"""
    gradient_routes: Literal["both", "trunk", "elementwise"] = "both"
    """how g reaches the write: through the trunk into the memory (W m), per weight ((G m) * g), or both"""
    noise_init: float = 0.01
    """fixed weight-noise angle per sphere row in radians (and std of the log gains and biases)"""
    write_kl: float = 0.01
    """trust region of every write: mean per-state KL(old || new) of each env's policy on the consumed rollout,
    summed over action dims"""

    # Execution
    env_threads: int = 4
    """physics threads for the whole population"""
    env_groups: int = 2
    """env groups of the pipelined rollout: the pool steps one while the main thread serves another"""
    compile: bool = True
    """compile the actor, the writer, the critic loss and the GAE scans"""
    compile_mode: str = "reduce-overhead"
    """mode of the fixed-shape no-grad GAE scan; differentiable graphs compile without CUDA graphs"""

    num_iterations: int = 0
    """rollouts per agent after the phase warmup (computed in runtime)"""


class Layout:
    """Token order of one actor: 270 unit rows on spheres, then 24 scalars.

    narrow: first-stage gate and up rows, in observation space.
    wide: first down columns, second gate and up rows, second down columns, head rows; all in R^64.
    scalars: log readout gains and head biases, stored as 1-vectors so every group is (rows, dim).
    """

    def __init__(self, obs_dim, logits, hidden, width=WIDTH):
        self.obs_dim, self.logits, self.hidden, self.width = obs_dim, logits, hidden, width
        self.rows = {"narrow": 2 * hidden, "wide": 4 * hidden + logits, "scalars": 2 * logits}
        self.dims = {"narrow": obs_dim, "wide": width, "scalars": 1}
        bounds = np.cumsum((0, self.rows["narrow"], self.rows["wide"], self.rows["scalars"]))
        self.slices = {name: slice(int(bounds[i]), int(bounds[i + 1])) for i, name in enumerate(GROUPS)}
        self.sizes = [self.rows[name] * self.dims[name] for name in GROUPS]
        self.weights = sum(self.sizes)

    def flatten(self, groups):
        """(..., rows, dim) per group -> (..., weights): the writer's layout, group by group, row-major."""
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
    """The sepclip actor under per-env weights (N, ...) on (N, T, obs) -> logits (N, T, 2 act)."""
    s1 = situ_glu(obs @ w["first_gate"].transpose(1, 2), obs @ w["first_up"].transpose(1, 2))
    h = F.normalize(s1 @ w["first_down"], dim=-1, eps=1e-12)
    x2 = 8.0 * h
    s2 = situ_glu(x2 @ w["second_gate"].transpose(1, 2), x2 @ w["second_up"].transpose(1, 2))
    b = F.normalize(s2 @ w["second_down"], dim=-1, eps=1e-12)
    x3 = 8.0 * F.normalize(h + b, dim=-1, eps=1e-12)
    return w["log_gain"].exp()[:, None] * (x3 @ w["head"].transpose(1, 2) + w["bias"][:, None])


def retract(state, delta, scale):
    """The displacement scaled per agent: geodesic on the spheres, additive for scalars. Returns the new weights
    and every row's step length. expmap is not renormalized, so a zero displacement is bitwise the identity."""
    out, lengths = {}, []
    for name in GROUPS:
        step = delta[name] * scale.view(-1, 1, 1)
        out[name] = state[name] + step if name == "scalars" else expmap(state[name], step)
        lengths.append(length(step))
    return out, torch.cat(lengths, 1)


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


class Block(nn.Module):
    """Pre-norm transformer layer with explicit attention weights (they are logged; the sequence is short)."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Linear(4 * dim, dim))

    def forward(self, x, allowed):
        """x (A, N, dim); allowed (A, N, N) bool. Returns x and the newest query's attention (A, heads, N)."""
        A, N, dim = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(A, N, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(dim // self.heads)
        weights = scores.masked_fill(~allowed[:, None], -math.inf).softmax(-1)
        x = x + self.out((weights @ v).transpose(1, 2).reshape(A, N, dim))
        return x + self.mlp(self.norm2(x)), weights[:, :, -1]


class Writer(nn.Module):
    """(g, memory state) -> (memory state, a displacement of every weight, attention of the newest token). Both
    heads start at zero: the identity write."""

    def __init__(self, weights, dim, layers, routes, memory="gru", history=64, attention_layers=2, heads=8):
        super().__init__()
        self.routes, self.memory, self.dim = routes, memory, dim
        if routes != "elementwise":
            self.gradient_in = nn.Linear(weights, dim, bias=False)
        self.trunk = nn.ModuleList(nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(),
                                                 nn.Linear(dim, dim)) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        if memory == "gru":
            self.cell = nn.GRUCell(dim, dim)
        self.delta = zero_linear(dim, weights)
        if routes != "trunk":
            self.gate = zero_linear(dim, weights)
        # Created last, so gru/none draw mw_min_v1's initialization for every shared module.
        if memory == "attention":
            self.stats_in = nn.Linear(2, dim)
            self.age = nn.Parameter(0.02 * torch.randn(history, dim))  # row j: age history - 1 - j
            self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(attention_layers))
            self.final = nn.LayerNorm(dim)

    def embed(self, gradient):
        """(..., W) -> (..., dim): the trunk's embedding of a gradient (zero on the elementwise-only route)."""
        x = (self.gradient_in(gradient) if self.routes != "elementwise"
             else gradient.new_zeros(*gradient.shape[:-1], self.dim))
        for block in self.trunk:
            x = x + block(x)
        return x

    def forward(self, gradient, memory):
        """gradient (A, W) unit-rms policy gradient of the consumed rollout; memory: the memory state (dict of
        (A, ...) tensors; for attention it already holds the current write's token at the newest slot)."""
        if self.memory == "attention":
            history, valid = memory["history"], memory["valid"] > 0
            x = self.embed(history) + self.stats_in(memory["stats"]) + self.age
            N = history.shape[1]
            causal = torch.ones(N, N, dtype=torch.bool, device=x.device).tril()
            allowed = causal & valid[:, None, :] | torch.eye(N, dtype=torch.bool, device=x.device)
            attention = []
            for block in self.blocks:
                x, weights = block(x, allowed)
                attention.append(weights)
            m = self.final(x[:, -1])
            attention = torch.stack(attention, 1)  # (A, layers, heads, N)
        else:
            x = self.embed(gradient)
            m = self.cell(self.norm(x), memory["memory"]) if self.memory == "gru" else self.norm(x)
            attention = None
        delta = self.delta(m)
        if self.routes != "trunk":
            delta = delta + self.gate(m) * gradient
        return {**memory, "memory": m}, delta, attention


def push_token(state, gradient, reward_rate):
    """The memory state with the current write's token appended (oldest dropped): raw g, reward-rate stats."""
    previous_rate = state["rate"]
    stats = torch.stack((symlog(reward_rate), symlog(reward_rate - previous_rate) * (state["valid"][:, -1] > 0)), -1)
    return {"history": torch.cat((state["history"][:, 1:], gradient[:, None]), 1),
            "stats": torch.cat((state["stats"][:, 1:], stats[:, None]), 1),
            "valid": torch.cat((state["valid"][:, 1:], torch.ones_like(state["valid"][:, :1])), 1),
            "rate": reward_rate}


def attention_summary(attention, valid):
    """Mean entropy (nats) of the newest query's attention per layer, and its mass by token age bucket."""
    probs = attention.clamp_min(1e-30)
    entropy = -(attention * probs.log()).sum(-1).mean((0, 2))  # (layers,)
    N = attention.shape[-1]
    age = torch.arange(N - 1, -1, -1, device=attention.device)
    mass = {f"{low}" if high == low + 1 else f"{low}_{min(high, N) - 1}":
            attention[..., (age >= low) & (age < high)].sum(-1).mean()
            for low, high in AGE_BUCKETS if low < N}
    return entropy, mass, valid.sum(1).float().mean()


class MetaWriter(nn.Module):
    def __init__(self, layout, args, log_action_scale):
        super().__init__()
        self.layout, self.num_envs, self.write_kl, self.sigma = layout, args.num_envs, args.write_kl, args.noise_init
        self.flat = Writer(layout.weights, args.writer_dim, args.writer_layers, args.gradient_routes, args.memory,
                           args.history, args.attention_layers, args.attention_heads)
        self.memory_keys = (("history", "stats", "valid", "rate") if args.memory == "attention" else ()) + ("memory",)
        self.register_buffer("log_action_scale", log_action_scale)
        self.actor = actor_forward

    def draw_noise(self, num_agents, generator):
        """Independent standard draws per agent, env and weight: the fixed weight noise of one rollout."""
        device = self.log_action_scale.device
        return {name: torch.randn((num_agents, self.num_envs, self.layout.rows[name], self.layout.dims[name]),
                                  device=device, generator=generator) for name in GROUPS}

    def sample(self, state, noise):
        """Per-env weights (A * E, ...): each sphere row moved by a wrapped tangent Gaussian of angle ~noise_init,
        scalars by a Gaussian of std noise_init. Deterministic and differentiable in the state."""
        sampled = {"scalars": (state["scalars"][:, None] + self.sigma * noise["scalars"]).flatten(0, 1)}
        for name in ("narrow", "wide"):
            mu = state[name][:, None]
            step = tangent(mu, noise[name]) * (self.sigma / math.sqrt(self.layout.dims[name]))
            sampled[name] = F.normalize(expmap(mu, step), dim=-1).flatten(0, 1)
        return self.layout.unpack(sampled["narrow"], sampled["wide"], sampled["scalars"])

    def policy(self, logits, native):
        alpha, beta = (F.softplus(logits) + 1.0).chunk(2, dim=-1)
        return alpha, beta, Beta(alpha, beta, validate_args=False).log_prob(native) - self.log_action_scale

    def logp(self, weights, data):
        return self.policy(self.actor(weights, data["obs"]), data["native"])[2].sum(-1)

    def policy_kl(self, new, noise, data):
        """(A,) float64 mean per-state KL(executed || new) of each env's policy under the same weight noise. fp64:
        the closed-form Beta KL has a ~1e-7 floor in fp32, which a solve near small budgets would divide by."""
        new_alpha, new_beta, _ = self.policy(self.actor(self.sample(new, noise), data["obs"]), data["native"])
        kl = torch.distributions.kl_divergence(
            Beta(data["alpha"].double(), data["beta"].double(), validate_args=False),
            Beta(new_alpha.double(), new_beta.double(), validate_args=False)).sum(-1)
        return kl.unflatten(0, (new["narrow"].shape[0], self.num_envs)).flatten(1).mean(1)

    def forward(self, state, gradient, data, noise):
        """One write: propose every weight's displacement, normalize its size (the raw magnitude is meaningless:
        only its direction is the writer's), then scale it onto the write's policy-space trust region."""
        memory = {key: state[key] for key in self.memory_keys}
        if "history" in memory:
            memory = {**memory, **push_token(memory, gradient, data["reward_rate"].mean().view(1))}
        memory, raw, attention = self.flat(gradient, memory)
        delta = {name: step if name == "scalars" else tangent(state[name], step)
                 for name, step in self.layout.unflatten(raw).items()}
        flat = self.layout.flatten(delta)
        # Smooth at zero: the untrained (zero) proposal must still pass a finite gradient to the heads.
        size = (flat.square().mean(1) + 1e-24).sqrt()
        unit = self.layout.unflatten(flat * (PROBE_RMS / size)[:, None])

        def kl_at(scale):
            return self.policy_kl(retract(state, unit, scale.float())[0], noise, data)

        scale, info = solve_trust(kl_at, self.write_kl, torch.ones_like(size, dtype=torch.float64))
        written, angle = retract(state, unit, scale.float())
        info.update(raw_rms=size.detach(), angle=angle.detach())
        if attention is not None:
            info["attention"] = attention.detach()
        return {**memory, **written}, info


PROBE_RMS = 1e-3
"""Per-element rms of the normalized proposal at scale 1 (a wide row moves ~8e-3 rad: near a 0.01-nat write)."""
MAX_SCALE = 30.0
"""Largest scale: a per-element rms of 0.03, for directions the policy barely feels."""


def solve_trust(kl_at, budget, ones, low=0.5, high=2.0, iterations=40):
    """(A,) scale with kl_at(scale) ~ budget, from scale `ones`: two differentiable square-root rescales (KL is near
    quadratic in the scale of a fixed-size proposal), so the meta-gradient sees the bounded map. Safeguard: an agent
    whose written KL is nonfinite or outside [low, high] x budget (unless at MAX_SCALE below budget) is bisected on
    log scale to the largest scale under budget, detached (no write at all if even 1e-8 is over); the meta-gradient
    then treats that scale as a constant. The hard bound is therefore 2 x budget; the rescales normally land within a
    few percent. Returns the scale and metrics."""
    scale = ones
    for _ in range(2):
        kl = kl_at(scale)
        kl = torch.where(kl.isfinite(), kl, torch.full_like(kl, 1e30))  # a nonfinite KL shrinks, never NaNs, the scale
        scale = (scale * (budget / kl.clamp_min(1e-30)).sqrt()).clamp(max=MAX_SCALE)
    with torch.no_grad():
        written = kl_at(scale)
        ratio = written / budget
        fired = ~(ratio.isfinite() & (ratio <= high) & ((ratio >= low) | (scale >= MAX_SCALE)))
        safe = scale
        if fired.any().item():
            lo = torch.full_like(scale, math.log(1e-8))
            hi = torch.full_like(scale, math.log(MAX_SCALE))
            for _ in range(iterations):
                mid = 0.5 * (lo + hi)
                over = ~(kl_at(mid.exp()) <= budget)  # nonfinite counts as over
                hi, lo = torch.where(over, mid, hi), torch.where(over, lo, mid)
            safe = torch.where(kl_at(lo.exp()) <= budget, lo.exp(), torch.zeros_like(lo))
            written = torch.where(fired, kl_at(safe), written)
    scale = torch.where(fired, safe, scale)
    return scale, {"written_kl": written, "trust_scale": scale.detach(), "safeguard": fired.double()}


def initial_state(layout, args, device, seeds):
    """One fresh agent per seed: the actor drawn as the sepclip control initializes it, and an empty memory."""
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
    A = len(seeds)
    state["memory"] = torch.zeros(A, args.writer_dim, device=device)
    if args.memory == "attention":
        state.update(history=torch.zeros(A, args.history, layout.weights, device=device),
                     stats=torch.zeros(A, args.history, 2, device=device),
                     valid=torch.zeros(A, args.history, device=device), rate=torch.zeros(A, device=device))
    return state


def agent_seed(seed, agent):
    """Agent k's actor and phase seed; v13's lifetime_seed(seed, k, 0), so agent k starts where v13's did."""
    return int(np.random.SeedSequence((seed, agent, 0)).generate_state(1)[0])


class Critic(nn.Module):
    """The sepclip control's critic V(s), shared by the population. It grades; no write reads it directly."""

    def __init__(self, obs_dim):
        super().__init__()
        self.first = init_situglu_branch(SiTUGLUBranch(obs_dim, WIDTH))
        self.second = init_situglu_branch(SiTUGLUBranch(WIDTH, WIDTH))
        self.head = nn.Linear(WIDTH, 1)
        nn.init.orthogonal_(self.head.weight, 1.0)
        nn.init.zeros_(self.head.bias)
        self.readout_gain = nn.Parameter(torch.ones(1))
        self.normalize()

    def forward(self, obs):
        h = F.normalize(self.first(obs), dim=-1)
        branch = F.normalize(self.second(8.0 * h), dim=-1)
        return (self.readout_gain * self.head(8.0 * F.normalize(h + branch, dim=-1)))[..., 0]

    @torch.no_grad()
    def normalize(self):
        """nGPT matrix axes, as the control: unit gate/up rows, down columns and head rows."""
        for branch in (self.first, self.second):
            for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
        self.head.weight.div_(torch.linalg.vector_norm(self.head.weight, dim=1, keepdim=True))


def critic_loss(critic, obs, returns, old_values, clip):
    """The control's clipped value loss (vf_coef 0.5 folded in)."""
    values = critic(obs)
    clipped = old_values + (values - old_values).clamp(-clip, clip)
    return 0.25 * torch.maximum((values - returns).square(), (clipped - returns).square()).mean()


def outer_advantage(gae_fn, rewards, values, terminations, truncations, truncation_values, tail_value, gamma,
                    gae_lambda, num_agents):
    """GAE over the critic, standardized per agent. Returns (adv (N, T) env-major, returns (T, N))."""
    steps, envs = rewards.shape
    adv, returns = gae_fn(rewards, values, terminations, truncations, truncation_values, tail_value, gamma,
                          gae_lambda)
    adv = adv.T.reshape(num_agents, -1)
    adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-8)
    return adv.reshape(envs, steps), returns


def policy_gradient(meta, weights, state, data, num_agents):
    """(A, W) the writer's input: the ascent direction of mean(outer_adv * log pi) on the consumed rollout w.r.t.
    each env's executed weights, averaged over the agent's envs, tangent at the agent's mean rows, unit rms per
    agent. No graph: it is data."""
    leaves = {key: value.detach().requires_grad_() for key, value in weights.items()}
    with torch.enable_grad():
        objective = (data["outer_adv"] * meta.logp(leaves, data)).mean(1).sum()
        grads = dict(zip(WEIGHT_KEYS, torch.autograd.grad(objective, [leaves[key] for key in WEIGHT_KEYS])))
    groups = {"narrow": torch.cat((grads["first_gate"], grads["first_up"]), 1),
              "wide": torch.cat([grads[key] for key in ("first_down", "second_gate", "second_up",
                                                        "second_down", "head")], 1),
              "scalars": torch.cat((grads["log_gain"], grads["bias"]), 1)[..., None]}
    groups = {name: value.unflatten(0, (num_agents, -1)).mean(1) for name, value in groups.items()}
    for name in ("narrow", "wide"):
        groups[name] = tangent(state[name].detach(), groups[name])
    gradient = meta.layout.flatten(groups)
    return gradient / gradient.square().mean(1, keepdim=True).sqrt().clamp_min(1e-30)


def agent_rows(tree, agent):
    return {name: value[agent:agent + 1] for name, value in tree.items()}


def agent_data(data, agent, num_envs):
    rows = slice(agent * num_envs, (agent + 1) * num_envs)
    return {name: data[name][rows] for name in DATA_FIELDS}


def write_population(meta, state, gradient, data, noise, num_agents):
    """Every agent's write, each its own graph (kept for the next meta-step). Returns (graphs, aux)."""
    graphs, aux = [], []
    for k in range(num_agents):
        new, info = meta(agent_rows(state, k), gradient[k:k + 1], agent_data(data, k, meta.num_envs),
                         agent_rows(noise, k))
        graphs.append(new)
        aux.append(info)
    return graphs, {key: torch.cat([info[key] for info in aux]) for key in aux[0]}


def meta_gradient(meta, parameters, graphs, noise, data):
    """Per-agent exact gradient of -mean(outer_adv * log pi) on the newest rollout through the write that produced
    its actor, normalized to unit length per agent (one vote each, so a sharpened agent's huge gradient cannot
    dominate; Adam supplies the scale), and averaged. Nonfinite votes are dropped. Returns the mean, the valid
    count, the even/odd agent split cosine, the losses, the per-agent norms and the max |logp - executed logp|
    (exactness: 0 up to batching rounding)."""
    params = list(parameters.values())
    sums = torch.zeros(2, sum(p.numel() for p in params), device=params[0].device)
    count = torch.zeros((), device=params[0].device)
    losses, norms, errors = [], [], []
    for k, new in enumerate(graphs):
        now = agent_data(data, k, meta.num_envs)
        logp = meta.logp(meta.sample(new, agent_rows(noise, k)), now)
        loss = -(now["outer_adv"] * logp).mean()
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        flat = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for g, p in zip(grads, params)])
        norm = flat.norm()
        valid = norm.isfinite() & (norm > 0)
        sums[k % 2] += torch.where(valid, flat / norm.clamp_min(1e-30), 0.0)
        count += valid
        losses.append(loss.detach())
        norms.append(norm)
        errors.append((logp.detach() - now["exec_logp"]).abs().max())
    mean = sums.sum(0) / count.clamp_min(1)
    return (mean, count, F.cosine_similarity(sums[0], sums[1], dim=0), torch.stack(losses), torch.stack(norms),
            torch.stack(errors).max())


def rule_component(name):
    """Which part of the rule a parameter belongs to: gradient_in, trunk, norm, cell, delta or gate."""
    return name.replace("_orig_mod.", "").split(".")[1]


def weight_step(layout, previous, new):
    """(A, W) each agent's applied weight displacement in the writer's layout (chord on the sphere rows)."""
    return layout.flatten({n: new[n] for n in GROUPS}) - layout.flatten({n: previous[n] for n in GROUPS})


def validate_args(args):
    if min(args.num_agents, args.num_envs, args.critic_epochs, args.env_groups, args.writer_dim) <= 0:
        raise ValueError("agent, env, critic, env-group and writer counts must be positive")
    if args.memory == "attention" and (args.history < 1 or args.attention_layers < 1
                                       or args.writer_dim % args.attention_heads):
        raise ValueError("attention memory needs history >= 1, a layer, and heads dividing writer_dim")
    if args.num_steps < 2 or args.writer_layers < 0:
        raise ValueError("num_steps must be at least 2 and writer_layers non-negative")
    if not 0.0 <= args.gae_lambda <= 1.0:
        raise ValueError("gae_lambda must lie in [0, 1]")
    if args.env_id not in NATIVE_TASKS or args.env_threads <= 0 or (args.num_agents * args.num_envs) % args.env_groups:
        raise ValueError("the pipelined rollout needs a native MuJoCo task, threads, and evenly split env groups")
    if args.write_kl < 1e-4:
        raise ValueError("write_kl must be at least 1e-4")
    if not 0.0 < args.noise_init < math.sqrt(2.0):
        raise ValueError("noise_init must lie in (0, sqrt(2)) radians")
    if not args.cuda:
        raise ValueError("the meta-writer requires CUDA")
    return args


def main(args=None):
    args = validate_args(tyro.cli(Args) if args is None else args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    P, E, T = args.num_agents, args.num_envs, args.num_steps
    N = P * E
    horizon = episode_horizon(args.env_id)
    args.num_iterations = (args.total_timesteps // E - horizon) // T
    if args.num_iterations < 1:
        raise ValueError("total_timesteps must cover the phase warmup and a rollout")
    stamp = int(time.time())
    names = [args.exp_name] + [f"{args.exp_name}_a{k}" for k in range(1, P)]
    run_names = [f"{args.env_id}__{name}__{args.seed}__{stamp}" for name in names]
    resources = ExitStack()
    writers = []
    for run_name in run_names:
        writers.append(SummaryWriter(f"runs/{run_name}"))
        resources.callback(writers[-1].close)
    log = writers[0]
    try:
        log.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                     "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        envs = make_split_mujoco_vector_env(args.env_id, N, num_groups=args.env_groups,
                                            num_threads=args.env_threads, capture_video=args.capture_video,
                                            run_name=run_names[0])
        resources.callback(envs.close)
        space = envs.single_action_space
        low, high = np.asarray(space.low, dtype=np.float32), np.asarray(space.high, dtype=np.float32)
        obs_shape = envs.single_observation_space.shape
        obs_dim, act_dim = int(np.prod(obs_shape)), int(np.prod(space.shape))
        layout = Layout(obs_dim, 2 * act_dim, max(1, round(2.0 * (WIDTH + 1) / 3.0)))

        state = initial_state(layout, args, device, [agent_seed(args.seed, k) for k in range(P)])
        meta = MetaWriter(layout, args, torch.as_tensor(np.log(high - low), device=device)).to(device)
        meta_optimizer = torch.optim.Adam(meta.parameters(), lr=args.meta_learning_rate, betas=(0.9, 0.99),
                                          fused=True)
        critic = Critic(obs_dim).to(device)
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=args.critic_learning_rate, eps=1e-5, fused=True)
        value_loss_fn = critic_loss
        if args.compile:
            meta.actor = torch.compile(actor_forward, dynamic=False)
            meta.flat = torch.compile(meta.flat, dynamic=False)
            value_loss_fn = torch.compile(critic_loss, dynamic=False)
        parameters = dict(meta.named_parameters())
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        bootstraps = TruncationBootstrapCache(T, N, obs_shape)
        noise_generator = torch.Generator(device=device).manual_seed(args.seed + 1000 * args.noise_seed)

        host_actor = make_population_actor(N, obs_dim, layout.logits, layout.hidden, WIDTH)
        policy = GroupedBetaPolicy(host_actor, np.random.default_rng(args.seed), envs.bounds, act_dim, low, high)
        transfer = RolloutTransfer(T, N, obs_shape, device, fields={"observations": obs_shape,
                                                                     "native_actions": (act_dim,)})
        resources.callback(transfer.close)
        obs_norm = SplitObsNorm(envs.group_sizes, obs_shape)
        rew_norm = SplitRewardNorm(envs.group_sizes, args.gamma)
        rollout = PipelinedRollout(envs, policy, obs_norm, rew_norm)
        resources.callback(rollout.close)

        with torch.no_grad():
            noise = meta.draw_noise(P, noise_generator)
            weights = meta.sample(state, noise)
        host_actor.load(weights)
        # One unrecorded horizon of stochastic draws leaves each env at its own episode phase.
        offsets = np.concatenate([compute_phase_offsets(E, horizon, agent_seed(args.seed, k)) for k in range(P)])
        warm = run_phase_warmup(envs, obs_norm=obs_norm, act_fn=lambda obs: policy.full(obs)[1], horizon=horizon,
                                phase_offsets=offsets, seed=args.seed, rew_norm=rew_norm)
        suppress = warm.suppress_mask.copy()  # episodes already under way finish partly unrecorded: skip once
        rollout.start(warm.next_obs)
        global_step = E * horizon

        timer = PhaseTimer()
        start_time = time.perf_counter()
        raw_reward_sum = np.zeros(N, dtype=np.float64)
        graphs, meta_steps, last_step = None, 0, None

        for iteration in range(1, args.num_iterations + 1):
            raw_reward_sum.fill(0.0)
            for step in range(T):
                with timer.span("env", use_cuda=False):
                    tr = rollout.step(prefetch=step < T - 1)
                with timer.span("rollout", use_cuda=False):
                    bootstraps.push_normalized(step, tr.truncations, tr.transition_observations)
                    raw_reward_sum += tr.raw_rewards
                    transfer.push(step, tr.rewards, tr.terminations, tr.truncations, observations=tr.observations,
                                  native_actions=tr.native)
                global_step += E
                finished = tr.infos.get("_final_info")
                if finished is not None and finished.any():
                    for index in np.flatnonzero(finished):
                        info = tr.infos["final_info"][index]
                        if not info or "episode" not in info:
                            continue
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        slot, episodic_return = index // E, float(info["episode"]["r"])
                        writers[slot].add_scalar("charts/episodic_return", episodic_return, global_step)
                        writers[slot].add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        if slot == 0:
                            print(f"global_step={global_step}, episodic_return={episodic_return}")

            with timer.span("update"), torch.no_grad():
                batch = transfer.upload()
                obs = batch.fields["observations"]
                values = critic(obs)
                truncation_values = torch.zeros_like(values)
                final_obs, slots = bootstraps.entries(device)
                bootstraps.reset()
                if slots.numel():
                    truncation_values.view(-1).index_copy_(0, slots, critic(final_obs))
                tail_value = critic(transfer.observation(rollout.observations))
                outer_adv, returns = outer_advantage(gae_fn, batch.rewards, values, batch.terminations,
                                                     batch.truncations, truncation_values, tail_value,
                                                     args.gamma, args.gae_lambda, P)
                # Owned copies: the next upload overwrites the batch views, and the kept write graph reads these.
                data = {"obs": obs.transpose(0, 1).contiguous(),
                        "native": batch.fields["native_actions"].transpose(0, 1).contiguous(),
                        "outer_adv": outer_adv,
                        "reward_rate": torch.as_tensor(raw_reward_sum / T, dtype=torch.float32, device=device)}
                alpha, beta, logp = meta.policy(meta.actor(weights, data["obs"]), data["native"])
                data.update(alpha=alpha, beta=beta, exec_logp=logp.sum(-1))
                concentration = (alpha + beta).unflatten(0, (P, E)).mean((1, 2, 3))
                named = {"policy/concentration": concentration.mean(),
                         "policy/concentration_max_agent": concentration.max(),
                         "critic/explained_variance": 1.0 - (returns - values).var() / (returns.var() + 1e-8)}

            with timer.span("meta"):
                if graphs is not None:
                    # The write that produced this rollout's actor ran under the current rule: differentiate it.
                    mean, count, split, losses, norms, error = meta_gradient(meta, parameters, graphs, noise, data)
                    graphs = None
                    log_norms = norms.clamp_min(1e-30).log10()
                    named.update({"meta/outer_loss": losses.nan_to_num(0.0).mean(),
                                  "meta/logp_error_max": error.nan_to_num(1e30),
                                  "meta/contributing_agents": count, "meta/grad_split_cosine": split,
                                  "meta/grad_norm": mean.norm(),
                                  "meta/agent_grad_norm_log10_range": (log_norms.max() - log_norms.min()
                                                                       ).nan_to_num(0.0, posinf=0.0, neginf=0.0)})
                    if count.item():  # Adam must not step (its momentum would) without a valid gradient
                        for parameter, grad in zip(parameters.values(),
                                                   mean.split([p.numel() for p in parameters.values()])):
                            parameter.grad = grad.view_as(parameter)
                        for component in sorted(set(map(rule_component, parameters))):
                            named[f"meta/grad_norm_{component}"] = torch.stack(
                                [p.grad.square().sum() for n, p in parameters.items()
                                 if rule_component(n) == component]).sum().sqrt()
                        meta_optimizer.step()
                        meta_optimizer.zero_grad(set_to_none=True)
                        meta_steps += 1
                flat_obs, flat_returns, flat_values = obs.flatten(0, 1), returns.flatten(), values.flatten()
                for _ in range(args.critic_epochs):
                    value_loss = value_loss_fn(critic, flat_obs, flat_returns, flat_values, args.value_clip)
                    critic_optimizer.zero_grad(set_to_none=True)
                    value_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), args.critic_max_grad_norm, foreach=True)
                    critic_optimizer.step()
                    critic.normalize()
                named["critic/value_loss"] = value_loss.detach()

            with timer.span("write"):
                with torch.no_grad():
                    gradient = policy_gradient(meta, weights, state, data, P)
                    if last_step is not None:  # out of sample: the last write against this rollout's gradient
                        named["write/oos_cosine"] = F.cosine_similarity(last_step, gradient, dim=1).mean()
                graphs, aux = write_population(meta, state, gradient, data, noise, P)
                with torch.no_grad():
                    previous = state
                    state = {name: torch.cat([new[name] for new in graphs]).detach() for name in previous}
                    step_now = weight_step(layout, previous, state)
                    named["meta/memory_step_cosine"] = F.cosine_similarity(state["memory"], previous["memory"],
                                                                           dim=1).mean()
                    named["write/gradient_cosine"] = F.cosine_similarity(step_now, gradient, dim=1).mean()
                    if last_step is not None:
                        named["write/write_cosine"] = F.cosine_similarity(step_now, last_step, dim=1).mean()
                    last_step = step_now
                    noise = meta.draw_noise(P, noise_generator)
                    weights = meta.sample(state, noise)
                host_actor.load(weights)

            named.update({"write/raw_rms_log10": aux["raw_rms"].clamp_min(1e-30).log10().mean(),
                          "write/kl": aux["written_kl"].mean(), "write/kl_max": aux["written_kl"].max(),
                          "write/safeguard_fired": aux["safeguard"].mean(),
                          "write/trust_scale": aux["trust_scale"].mean(),
                          "meta/memory_rms": state["memory"].square().mean().sqrt(),

                          "meta/rule_finite": torch.stack([p.isfinite().all() for p in parameters.values()]).all()})
            for name in GROUPS:
                named[f"write/{name}_angle"] = aux["angle"][:, layout.slices[name]].mean()
            if P > 1:  # are the agents' keys distinct? (v13: 0.74; a near-constant shared key is ~1)
                named["meta/memory_agent_cosine"] = F.cosine_similarity(
                    state["memory"][:, None], state["memory"][None], dim=-1)[
                    ~torch.eye(P, dtype=torch.bool, device=device)].mean()
            if "attention" in aux:
                entropy, mass, tokens = attention_summary(aux["attention"], state["valid"])
                for layer, value in enumerate(entropy):
                    named[f"memory/attention_entropy_l{layer}"] = value
                for bucket, value in mass.items():
                    named[f"memory/attention_mass_age_{bucket}"] = value
                named["memory/tokens"] = tokens
            logged = gather_metrics(named)
            if logged["meta/rule_finite"] != 1.0 or any(not np.isfinite(value) for value in logged.values()):
                raise FloatingPointError(f"nonfinite rule or metrics: {logged}")
            for name, value in logged.items():
                log.add_scalar(name, value, global_step)
            log.add_scalar("meta/meta_steps", meta_steps, global_step)
            sps = int((global_step - E * horizon) / (time.perf_counter() - start_time))
            for k, agent_writer in enumerate(writers):
                agent_writer.add_scalar("charts/mean_reward", raw_reward_sum[k * E:(k + 1) * E].mean() / T, global_step)
                agent_writer.add_scalar("charts/SPS", sps, global_step)
            log.add_scalar("charts/population_SPS", sps * P, global_step)
            log.add_scalar("perf/cuda_max_reserved_gib", torch.cuda.max_memory_reserved() / 2**30, global_step)
            for phase, timing in timer.summary().items():
                log.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {sps}")
    finally:
        resources.close()
    return os.path.join("runs", run_names[0])


if __name__ == "__main__":
    main()
