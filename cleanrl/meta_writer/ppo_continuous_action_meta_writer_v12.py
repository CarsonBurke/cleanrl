# Meta-Writer v9: v3's learned update rule (gated-DeltaNet credit reader, a learned backward pass that is
# exact backprop at init, Riemannian row-wise Adam with learned per-row controls), meta-trained across many
# lifetimes instead of inside one. v3 meta-learned online within a single 8M-step lifetime: ~490 meta-steps
# for a 668k-parameter rule, at a meta-gradient SNR where the two population halves' cosine flipped between
# -0.9 and +0.98, so its controls moved ~0.1 nats and it ran its init rule. v9 follows LPG / DiscoRL / OPEN:
# - a population of slots, each hosting back-to-back 1M-step lifetimes (fresh actor, optimizer state, envs
#   and normalizer stats per lifetime); first lifetimes are cut to (k+1)/P of a lifetime, so the slots span
#   every lifetime stage at all times;
# - everything the rule and the meta critic read about time is the absolute lifetime age log1p(steps / 1e5),
#   identical in meta-training and in an 8M deployment that runs past the meta-trained horizon;
# - the write chain differentiated for an agent never crosses its lifetime boundary;
# - each agent's meta-gradient is normalized to unit length before averaging (DiscoRL's stabilizer), and an
#   agent whose recomputed chain no longer reproduces the executed policy is dropped, not clipped;
# - `--rule-checkpoint` deploys a saved rule on fresh agents (no stagger, one lifetime) that keep
#   meta-learning online, through the same code path.
# Hypothesis: with thousands of normalized per-agent meta-gradients covering every lifetime stage, the rule
# moves off its init in a direction that improves whole lifetimes, and deployment beats v3's fixed rule.
# v12: every version so far collapsed after climbing, including the untrained rule run frozen, and
# v4/v8 collapsed with tame meta-gradients: the instability is the write, not the meta-gradient. A write
# is a fixed-size row-wise Adam step in weight space (log_gain additive), but the policy change that step
# causes grows as the policy sharpens (v8: 13x its target before the crash); nothing bounds it, so writes
# overshoot, and the same expansion is what makes the K-write meta-gradient burst. BMG / MPO anchored the
# meta-target and LPO the write's direction, never the write's size in policy space. v12 makes every write
# a trust-region step: the rule proposes its step, the exact Beta KL(old || new) of each env's policy
# (same weight noise) on the rollout the write consumed is measured, and a step over budget is scaled back
# to KL = write_kl (a sqrt rescale, then one corrective rescale) inside the differentiable write, so
# executed and recomputed writes and the meta-gradient all see the same bounded map. Hypothesis: bounded
# policy change per write removes both the climb-collapse cycles and the meta-gradient bursts.
import math
import os
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from typing import NamedTuple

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


def rule_component(name):
    """Which part of the rule a parameter belongs to, for per-component meta-gradient norms."""
    name = name.replace("_orig_mod.", "")
    if name.startswith("backward_pass.credit."):
        return "credit"
    return {"reader": "reader", "backward_pass": "local_rules", "rows": "row_optimizer"}[name.split(".")[0]]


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
    context_dim: int = 16
    """token-context and row-embedding width read by the local rules"""
    rule_hidden: int = 32
    """hidden width of every local rule"""
    row_dim: int = 64
    """row-optimizer token width"""
    row_layers: int = 2
    """row-optimizer attention layers"""
    row_heads: int = 4
    """row-optimizer attention heads"""
    step_init: float = 0.01
    """initial per-element step of the row-wise Adam write"""
    momentum_init: float = 0.9
    """initial first-moment decay"""
    second_moment_decay: float = 0.99
    """second-moment decay (fixed; the denominator passes no meta-gradient)"""
    noise_init: float = 0.01
    """initial weight-noise angle per row, in radians"""
    control_range: float = 3.0
    """learned log-step and log-noise offsets live in +-control_range nats of their initial values"""
    write_kl: float = 0.01
    """trust region of every write: mean per-state KL(old || new) of each env's policy on the consumed
    rollout, summed over action dims; 0 measures the KL without scaling (v9's write)"""
    checkpoint_unroll: bool = False
    """recompute each write in the backward pass instead of storing it (per-agent chains are small)"""
    diagnostic_interval: int = 10
    """iterations between backprop-alignment diagnostics"""

    # Execution
    env_threads: int = 8
    """physics threads for the whole population (one pool shared by the env groups)"""
    env_groups: int = 2
    """env groups of the pipelined rollout: the pool steps one while the main thread serves another"""
    compile: bool = True
    """compile the actor, the learned backward pass, the row optimizer, the critic loss and the GAE scans"""
    compile_mode: str = "reduce-overhead"
    """mode of the fixed-shape no-grad reward-to-go scan; differentiable graphs compile without CUDA graphs"""
    overlap_meta: bool = False
    """run each rollout's meta-step and critic update on a worker thread during the next rollout (bitwise the
    same result). Off: at P=16 the meta-step is launch-bound (80k kernels, GPU 33% busy), so the GIL serializes
    it with the rollout's host work and the overlap measured no faster (8.1k vs 8.1k slot SPS)"""
    non_blocking_transfers: bool = False
    """opt into event-protected asynchronous pinned transfers"""
    staggered_starts: bool = True
    """stagger each lifetime's env episode phases in an unrecorded warmup that counts toward its steps"""

    num_iterations: int = 0
    """rollouts per slot (computed in runtime)"""




class Layout:
    """Token order of one actor: 270 unit vectors on spheres, then 24 scalars.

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


def rms(x, dims):
    return x.detach().square().mean(dims, keepdim=True).sqrt() + 1e-20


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


class UnitRule(nn.Module):
    """A local rule shared across units: (unit-local signals, token context, unit embedding) -> modulation."""

    def __init__(self, features, context, hidden, outputs):
        super().__init__()
        self.local = nn.Linear(features, hidden)
        self.context = nn.Linear(context, hidden, bias=False)
        self.row = nn.Linear(context, hidden, bias=False)
        self.out = zero_linear(hidden, outputs)

    def forward(self, local, context, row):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.local(local) + self.context(context)[:, :, None] + self.row(row)[:, None]
            return self.out(F.silu(hidden)).float()


class NodeRule(nn.Module):
    """A per-token rule at a normalization node; reads only inner products, so it is rotation-equivariant."""

    def __init__(self, features, context, hidden, outputs):
        super().__init__()
        self.local = nn.Linear(features, hidden)
        self.context = nn.Linear(context, hidden, bias=False)
        self.out = zero_linear(hidden, outputs)

    def forward(self, local, context):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.out(F.silu(self.local(local) + self.context(context))).float()


class LearnedBackward(nn.Module):
    """Credit -> per-row write vectors, by a learned pass mirroring the actor's graph in reverse.

    Every node computes exact_local_factor * (1 + r1) + rms * r2 with zero-initialized r, so the
    pass starts as exact backprop of the surrogate mean(psi * log pi) and the rule learns away from it.
    Errors travel through the actor's current matrices; what each unit does with them is learned.
    """

    def __init__(self, layout, model_dim, context_dim, hidden):
        super().__init__()
        self.layout = layout
        for name in ("first_units", "second_units", "logit_units"):
            self.register_buffer(name, getattr(layout, name).clone(), persistent=False)
        self.context = nn.Linear(model_dim, context_dim)
        self.credit = zero_linear(model_dim, 2)
        self.logit_rule = UnitRule(4, context_dim, hidden, 2)
        self.top_rule = NodeRule(2, context_dim, hidden, 4)
        self.branch_rule = NodeRule(2, context_dim, hidden, 2)
        self.trunk_rule = NodeRule(2, context_dim, hidden, 2)
        self.second_rule = UnitRule(6, context_dim, hidden, 4)
        self.first_rule = UnitRule(6, context_dim, hidden, 4)

    @staticmethod
    def norm_back(rule, error, unit, radius, context):
        """Through y = x / |x|: exact (e - y(y.e)) / |x|, plus a learned rescale and a radial term."""
        radial = (error * unit).sum(-1, keepdim=True)
        exact = (error - unit * radial) / radius
        size = error.detach().norm(dim=-1, keepdim=True) + 1e-20
        coefficients = rule(torch.cat((radial.detach() / size, radius.detach().log()), -1), context)
        return exact, unit * (size / radius.detach()), coefficients

    @staticmethod
    def glu_back(rule, error, gate, up, product, context, units):
        """Through s = 4tanh(g/4) sigmoid(g) * 25tanh(u/25), with learned per-unit modulation."""
        tanh_gate, tanh_up, sigmoid_gate = torch.tanh(gate / 4.0), torch.tanh(up / 25.0), torch.sigmoid(gate)
        d_gate = ((1.0 - tanh_gate.square()) * sigmoid_gate
                  + 4.0 * tanh_gate * sigmoid_gate * (1.0 - sigmoid_gate)) * (25.0 * tanh_up)
        d_up = 4.0 * tanh_gate * sigmoid_gate * (1.0 - tanh_up.square())
        exact_gate, exact_up = error * d_gate, error * d_up
        local = torch.stack((gate, up, product, error / rms(error, (1, 2)), d_gate, d_up), -1).detach()
        r = rule(local, context, units)
        return (exact_gate * (1.0 + r[..., 0]) + rms(exact_gate, (1, 2)) * r[..., 1],
                exact_up * (1.0 + r[..., 2]) + rms(exact_up, (1, 2)) * r[..., 3])

    def forward(self, w, act, alpha, beta, native, z, adv, row_embedding):
        steps = act["y"].shape[1]
        context = self.context(z)
        c = self.credit(z)
        psi = adv * (1.0 + c[..., 0]) + c[..., 1]
        y = act["y"]
        y_alpha, y_beta = y.chunk(2, dim=-1)
        total = torch.digamma(alpha + beta)
        score = torch.cat(((native.log() - torch.digamma(alpha) + total) * torch.sigmoid(y_alpha),
                           (torch.log1p(-native) - torch.digamma(beta) + total) * torch.sigmoid(y_beta)), -1)
        exact = psi[..., None] * score
        local = torch.stack((y, torch.cat((alpha, beta), -1).log(), (2.0 * native - 1.0).repeat(1, 1, 2), score),
                            -1).detach()
        r = self.logit_rule(local, context, row_embedding[:, self.logit_units].sum(1))
        e_y = exact * (1.0 + r[..., 0]) + rms(exact, (1, 2)) * r[..., 1]
        e_l = e_y * w["log_gain"].exp()[:, None]
        d_log_gain, d_bias = (e_y * y).mean(1), e_l.mean(1)
        d_head = e_l.transpose(1, 2) @ act["x3"] / steps

        exact, along, k = self.norm_back(self.top_rule, 8.0 * (e_l @ w["head"]), act["d"], act["r3"], context)
        e_b = exact * (1.0 + k[..., 0:1]) + along * k[..., 1:2]
        e_skip = exact * (1.0 + k[..., 2:3]) + along * k[..., 3:4]
        exact, along, k = self.norm_back(self.branch_rule, e_b, act["b"], act["r2"], context)
        e_o2 = exact * (1.0 + k[..., 0:1]) + along * k[..., 1:2]
        d_second_down = act["s2"].transpose(1, 2) @ e_o2 / steps
        e_g2, e_u2 = self.glu_back(self.second_rule, e_o2 @ w["second_down"].transpose(1, 2), act["g2"], act["u2"],
                                   act["s2"], context, row_embedding[:, self.second_units].sum(1))
        d_second_gate = e_g2.transpose(1, 2) @ act["x2"] / steps
        d_second_up = e_u2.transpose(1, 2) @ act["x2"] / steps

        e_h = e_skip + 8.0 * (e_g2 @ w["second_gate"] + e_u2 @ w["second_up"])
        exact, along, k = self.norm_back(self.trunk_rule, e_h, act["h"], act["r1"], context)
        e_o1 = exact * (1.0 + k[..., 0:1]) + along * k[..., 1:2]
        d_first_down = act["s1"].transpose(1, 2) @ e_o1 / steps
        e_g1, e_u1 = self.glu_back(self.first_rule, e_o1 @ w["first_down"].transpose(1, 2), act["g1"], act["u1"],
                                   act["s1"], context, row_embedding[:, self.first_units].sum(1))
        d_first_gate = e_g1.transpose(1, 2) @ act["obs"] / steps
        d_first_up = e_u1.transpose(1, 2) @ act["obs"] / steps

        deltas = {"narrow": torch.cat((d_first_gate, d_first_up), 1),
                  "wide": torch.cat((d_first_down, d_second_gate, d_second_up, d_second_down, d_head), 1),
                  "scalars": torch.cat((d_log_gain, d_bias), 1)[..., None]}
        # A metric, so detached: a compiled graph differentiates every output, and sqrt(0) at init is 0 * inf.
        credit_residual = (psi - adv).detach().square().mean().sqrt() / (adv.square().mean().sqrt() + 1e-8)
        return deltas, credit_residual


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
    """Bidirectional gated-delta-net over every env's rollout, conditioned on its agent's row state."""

    def __init__(self, features, dim, heads, directions, row_dim):
        super().__init__()
        self.embed = nn.Linear(features, dim)
        self.agent = zero_linear(row_dim, dim)
        self.layers = nn.ModuleList(GatedDeltaLayer(dim, heads, reverse=c == "b") for c in directions)
        self.norm = nn.RMSNorm(dim)

    def forward(self, tokens, agent_context, segments):
        envs, steps = tokens.shape[:2]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = (self.embed(tokens) + self.agent(agent_context)[:, None]).flatten(0, 1)[None]
            for layer in self.layers:
                x = layer(x, segments)
            return self.norm(x)[0].float().view(envs, steps, -1)


class RowOptimizer(nn.Module):
    """One token per row: attention across rows, a GRU state across updates, a row-wise Adam on spheres.

    Controls are zero-initialized offsets, so the first write is row-wise Adam at the initial step.
    The second moment is detached (as in DiscoRL's meta-gradient) and its decay is fixed.
    """

    FEATURES = 9

    def __init__(self, layout, args):
        super().__init__()
        dim = args.row_dim
        self.layout = layout
        self.kind = nn.Embedding(len(Layout.KINDS), dim)
        self.logit = nn.Embedding(layout.logits + 1, dim, padding_idx=layout.logits)
        self.embed = nn.Linear(self.FEATURES, dim)
        self.recurrent = nn.Linear(dim, dim)
        self.mix = nn.ModuleList(nn.TransformerEncoderLayer(dim, args.row_heads, 2 * dim, dropout=0.0,
                                                            batch_first=True, norm_first=True)
                                 for _ in range(args.row_layers))
        self.cell = nn.GRUCell(dim, dim)
        self.controls = zero_linear(dim, 4)
        self.embedding = nn.Linear(dim, args.context_dim)
        self.register_buffer("kinds", layout.kind.clone(), persistent=False)
        self.register_buffer("logits", layout.logit.clone(), persistent=False)
        self.log_step, self.log_noise = math.log(args.step_init), math.log(args.noise_init)
        self.momentum_logit = math.log(args.momentum_init / (1.0 - args.momentum_init))
        self.second_decay = args.second_moment_decay
        self.control_range = args.control_range

    def forward(self, state, deltas, lifetime_age):
        layout = self.layout
        sizes, cosines, radials = [], [], []
        projected = {}
        for name in GROUPS:
            delta, mu, momentum = deltas[name], state[name], state[f"{name}_momentum"]
            if name != "scalars":
                size = length(delta) + 1e-30
                radials.append((mu * delta).sum(-1) / size)
                delta = tangent(mu, delta)
            else:
                radials.append(torch.zeros_like(delta[..., 0]))
            projected[name] = delta
            sizes.append(delta.square().mean(-1).sqrt())
            cosines.append((delta * momentum).sum(-1) / (length(delta) * length(momentum) + 1e-30))
        size = torch.cat(sizes, 1).add(1e-30).log()
        seen = state["second_mass"] > 0
        second = torch.where(seen, 0.5 * (state["second"] / state["second_mass"].clamp_min(1e-30)).add(1e-30).log(),
                             size)

        def standardize(x):
            return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)

        features = torch.stack((
            standardize(size), size.mean(1, keepdim=True).expand_as(size) / 10.0, torch.cat(cosines, 1),
            torch.cat(radials, 1), standardize(second), state["log_sigma"] / 5.0,
            state["angle"].add(1e-8).log() / 10.0, state["log_step"] / 5.0, lifetime_age[:, None].expand_as(size),
        ), -1).detach()
        memory = state["memory"]
        x = self.embed(features) + self.kind(self.kinds) + self.logit(self.logits) + self.recurrent(memory)
        for layer in self.mix:
            x = layer(x)
        memory = self.cell(x.flatten(0, 1), memory.flatten(0, 1)).view_as(memory)
        c = self.controls(memory)
        log_step = self.log_step + self.control_range * torch.tanh(c[..., 0])
        first_decay = torch.sigmoid(self.momentum_logit + c[..., 1])
        log_sigma = self.log_noise + self.control_range * torch.tanh(c[..., 2])
        direct = torch.tanh(c[..., 3])

        new = {"memory": memory, "log_step": log_step, "log_sigma": log_sigma}
        second_mass = self.second_decay * state["second_mass"] + (1.0 - self.second_decay)
        first_mass = first_decay * state["first_mass"] + (1.0 - first_decay)
        seconds, steps, momenta = [], {}, {}
        for name in GROUPS:
            rows = layout.slices[name]
            delta = projected[name]
            decay, mass = first_decay[:, rows, None], first_mass[:, rows, None]
            second_moment = (self.second_decay * state["second"][:, rows]
                             + (1.0 - self.second_decay) * delta.detach().square().mean(-1))
            seconds.append(second_moment)
            momenta[name] = decay * state[f"{name}_momentum"] + (1.0 - decay) * delta
            scale = (second_moment / second_mass[:, rows] + 1e-30).rsqrt()[..., None]
            steps[name] = log_step[:, rows, None].exp() * (momenta[name] / mass + direct[:, rows, None] * delta) * scale
        new.update(second=torch.cat(seconds, 1), second_mass=second_mass, first_mass=first_mass)
        return new, steps, momenta, first_decay

    @staticmethod
    def retract(state, steps, momenta, scale):
        """The proposed steps scaled per agent: geodesic on the spheres (momentum transported), additive for scalars."""
        out, angles = {}, []
        for name in GROUPS:
            step = steps[name] * scale.view(-1, 1, 1)
            if name != "scalars":
                out[name] = F.normalize(expmap(state[name], step), dim=-1)
                out[f"{name}_momentum"] = tangent(out[name], momenta[name])
            else:
                out[name] = state[name] + step
                out[f"{name}_momentum"] = momenta[name]
            angles.append(length(step))
        out["angle"] = torch.cat(angles, 1).detach()
        return out


class MetaWriter(nn.Module):
    def __init__(self, layout, args, log_action_scale):
        super().__init__()
        self.layout, self.num_envs = layout, args.num_envs
        act_dim = layout.logits // 2
        self.token_features = layout.obs_dim + 4 * act_dim + 11
        self.reader = CreditReader(self.token_features, args.model_dim, args.heads, args.directions, args.row_dim)
        self.backward_pass = LearnedBackward(layout, args.model_dim, args.context_dim, args.rule_hidden)
        self.rows = RowOptimizer(layout, args)
        self.register_buffer("log_action_scale", log_action_scale)
        self.actor = actor_forward
        self.write_kl = args.write_kl

    def draw_noise(self, num_agents, generator):
        """Antithetic per-env noise: env k + E/2 runs the mirror image of env k's perturbation."""
        layout, device = self.layout, self.log_action_scale.device
        noise = {}
        for name in GROUPS:
            half = torch.randn((num_agents, self.num_envs // 2, layout.rows[name], layout.dims[name]),
                               device=device, generator=generator)
            noise[name] = torch.cat((half, -half), 1)
        return noise

    def sample(self, state, noise):
        """Per-env weights: wrapped tangent Gaussians on each row's sphere; log-normal gains, Gaussian biases."""
        sigma, layout, sampled = state["log_sigma"].exp(), self.layout, {}
        for name in GROUPS:
            mu, scale = state[name][:, None], sigma[:, None, layout.slices[name], None]
            if name == "scalars":
                sampled[name] = (mu + scale * noise[name]).flatten(0, 1)
            else:
                v = tangent(mu, noise[name]) * (scale / math.sqrt(layout.dims[name]))
                sampled[name] = F.normalize(expmap(mu, v), dim=-1).flatten(0, 1)
        return layout.unpack(sampled["narrow"], sampled["wide"], sampled["scalars"])

    def policy(self, act, native):
        alpha, beta = (F.softplus(act["y"]) + 1.0).chunk(2, dim=-1)
        logp = Beta(alpha, beta, validate_args=False).log_prob(native) - self.log_action_scale
        return alpha, beta, logp

    def policy_kl(self, alpha, beta, state, noise, data):
        """(A,) mean per-state KL(old || new) of each env's policy under the same weight noise, summed over actions."""
        act = self.actor(self.sample(state, noise), data["obs"])
        new_alpha, new_beta = (F.softplus(act["y"]) + 1.0).chunk(2, dim=-1)
        kl = torch.distributions.kl_divergence(Beta(alpha, beta, validate_args=False),
                                               Beta(new_alpha, new_beta, validate_args=False)).sum(-1)
        return kl.unflatten(0, (state["narrow"].shape[0], self.num_envs)).flatten(1).mean(1)

    def step(self, state, weights, data, noise):
        """One write: read the rollout, assign credit, run the learned backward pass, then rotate every row by
        the proposed step shrunk into the write's policy-space trust region (the noise-scale control is not
        shrunk: it is the rule's exploration choice, and the KL is measured with it applied)."""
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
        memory = state["memory"].repeat_interleave(self.num_envs, 0)
        z = self.reader(tokens, memory.mean(1), data["segments"])
        deltas, credit_residual = self.backward_pass(weights, act, alpha, beta, data["native"], z, data["adv"],
                                                     self.rows.embedding(memory))
        deltas = {name: delta.unflatten(0, (num_agents, self.num_envs)).mean(1) for name, delta in deltas.items()}
        proposal, steps, momenta, first_decay = self.rows(state, deltas, data["lifetime_age"])
        ones = torch.ones(num_agents, device=alpha.device)
        full = {**proposal, **RowOptimizer.retract(state, steps, momenta, ones)}
        full_kl = self.policy_kl(alpha, beta, full, noise, data)
        if self.write_kl > 0:
            # KL grows slower than quadratically along a large rule step (KL/s^2 0.28 -> 0.20 from s=0.1 to 1 on the
            # first write), so sqrt(write_kl / KL) from the full step overshoots by up to 1.4x; one more rescale
            # from where that lands, inside the quadratic regime, hits write_kl. Differentiable throughout, so the
            # meta-gradient sees the bounded map the agents actually ran.
            scale = (self.write_kl / full_kl.clamp_min(1e-12)).clamp(max=1.0).sqrt()
            capped = full_kl > self.write_kl
            landed = self.policy_kl(alpha, beta, {**proposal, **RowOptimizer.retract(state, steps, momenta, scale)},
                                    noise, data)
            scale = torch.where(capped, scale * (self.write_kl / landed.clamp_min(1e-12)).sqrt(), scale).clamp(max=1.0)
            new_state = {**proposal, **RowOptimizer.retract(state, steps, momenta, scale)}
            with torch.no_grad():
                written_kl = self.policy_kl(alpha, beta, new_state, noise, data)
        else:
            scale, new_state, written_kl = ones, full, full_kl.detach()
        return new_state, {"deltas": deltas, "credit_residual": credit_residual, "momentum": first_decay,
                           "proposed_kl": full_kl.detach(), "written_kl": written_kl, "trust_scale": scale.detach()}

    # functional_call enters through forward: a write under an explicit set of rule parameters.
    forward = step

    def logp(self, weights, data):
        return self.policy(self.actor(weights, data["obs"]), data["native"])[2].sum(-1)


def initial_state(layout, args, device, seeds):
    """One fresh agent per seed: the actor drawn as the sepclip control initializes it, a fresh optimizer state."""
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
    for name in GROUPS:
        state[f"{name}_momentum"] = torch.zeros_like(state[name])
    shape = (len(seeds), layout.tokens)
    state.update(
        memory=torch.zeros(*shape, args.row_dim, device=device),
        log_step=torch.full(shape, math.log(args.step_init), device=device),
        log_sigma=torch.full(shape, math.log(args.noise_init), device=device),
        second=torch.zeros(shape, device=device), second_mass=torch.zeros(shape, device=device),
        first_mass=torch.zeros(shape, device=device), angle=torch.zeros(shape, device=device),
    )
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





def exact_deltas(meta, weights, data, num_agents):
    """Autograd gradient of the init-time surrogate mean(adv * log pi), in the rule's write layout."""
    leaves = {key: value.detach().requires_grad_() for key, value in weights.items()}
    with torch.enable_grad():
        objective = (data["adv"] * meta.logp(leaves, data)).mean(1).sum()
        grads = dict(zip(WEIGHT_KEYS, torch.autograd.grad(objective, [leaves[key] for key in WEIGHT_KEYS])))
    deltas = {"narrow": torch.cat((grads["first_gate"], grads["first_up"]), 1),
              "wide": torch.cat([grads[key] for key in ("first_down", "second_gate", "second_up",
                                                        "second_down", "head")], 1),
              "scalars": torch.cat((grads["log_gain"], grads["bias"]), 1)[..., None]}
    return {name: delta.unflatten(0, (num_agents, -1)).mean(1) for name, delta in deltas.items()}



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
        flat.append((torch.stack(found).sum(0) if found else torch.zeros_like(entries[0].rule[name])).reshape(-1))
    return loss.detach(), (logp.detach() - now["exec_logp"]).abs().mean(), torch.cat(flat)


def combine_agent_gradients(flat, valid, odd):
    """Mean of the valid agents' unit-length meta-gradients (DiscoRL-style per-agent normalization).

    flat (C, D) per-agent gradients, valid (C,) bool, odd (C,) bool slot parity. Each valid agent gets the
    same vote whatever its gradient's scale, so a burst cannot dominate and lifetime stages with different
    gradient scales weigh equally; Adam supplies the per-parameter scale. Returns the mean, the valid count,
    the cosine between even- and odd-slot halves, and the raw per-agent norms. Nonfinite gradients are invalid.
    """
    norms = flat.norm(dim=1)
    # where, not a multiply: a dropped agent's nonfinite gradient must not reach the mean as 0 * nan.
    valid = valid & torch.isfinite(norms)
    units = torch.where(valid[:, None], flat / norms.clamp_min(1e-30)[:, None], torch.zeros_like(flat))
    count = valid.sum()
    mean = units.sum(0) / count.clamp_min(1)
    split = F.cosine_similarity(units[~odd].sum(0), units[odd].sum(0), dim=0)
    return mean, count, split, norms


def rule_state_dict(meta):
    """The rule's parameters and buffers under uncompiled names."""
    return {name.replace("_orig_mod.", ""): value.detach().clone() for name, value in meta.state_dict().items()}


def save_checkpoint(path, payload):
    """torch.save to a sibling temp file, then an atomic rename: a reader never sees a partial file."""
    temporary = f"{path}.tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


RULE_CONFIG = ("env_id", "num_envs", "num_steps", "gamma", "model_dim", "heads", "directions", "context_dim",
               "rule_hidden", "row_dim", "row_layers", "row_heads", "step_init", "momentum_init",
               "second_moment_decay", "noise_init", "control_range", "staggered_starts", "write_kl")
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
                                          fused=True)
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
            meta.backward_pass = torch.compile(meta.backward_pass, dynamic=False)
            meta.rows = torch.compile(meta.rows, dynamic=False)
            value_loss_fn = torch.compile(critic_loss, dynamic=False)
        rule_parameters = dict(meta.named_parameters())
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        bootstraps = TruncationBootstrapCache(T, N, obs_shape)
        noise_generator = torch.Generator(device=device).manual_seed(args.seed)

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

        noise = meta.draw_noise(P, noise_generator)
        with torch.no_grad():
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
        odd_slot = torch.arange(P, device=device) % 2 == 1
        history = deque(maxlen=args.unroll)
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
            agents, losses, errors, flats = [], [], [], []
            for agent in range(P):
                start = chain_start(keeps, agent)
                if start is None:
                    continue
                loss, error, flat = agent_meta_gradient(meta, entries[start:], agent, noise_now, data_now, E,
                                                        args.checkpoint_unroll)
                agents.append(agent)
                losses.append(loss)
                errors.append(error)
                flats.append(flat)
            if agents:
                errors = torch.stack(errors)
                # A chain that no longer reproduces the executed policy differentiates weights that never ran:
                # its gradient is for another trajectory, so it is dropped rather than scaled.
                valid = errors <= args.recompute_tolerance
                mean, count, split, norms = combine_agent_gradients(torch.stack(flats), valid, odd_slot[agents])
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
                    outputs = [execute_write(meta, rule, agent_rows(state, k), agent_rows(noise, k),
                                             agent_data(data, k, E))
                               for k in range(P)]
                    written = {name: torch.cat([new[name] for new, _ in outputs]) for name in state}
                    keep = ~warming
                    applied = torch.as_tensor(keep, device=device)
                    previous = state
                    state = {name: torch.where(applied.view(-1, *(1,) * (value.dim() - 1)), value, previous[name])
                             for name, value in written.items()}
                    aux = {"deltas": {name: torch.cat([a["deltas"][name] for _, a in outputs]) for name in GROUPS},
                           "credit_residual": torch.stack([a["credit_residual"] for _, a in outputs]).mean(),
                           "momentum": torch.cat([a["momentum"] for _, a in outputs]),
                           **{key: torch.cat([a[key] for _, a in outputs])
                              for key in ("proposed_kl", "written_kl", "trust_scale")}}
                    if (iteration - 1) % args.diagnostic_interval == 0 and keep.any():
                        exact = exact_deltas(meta, weights, data, P)
                        for name in GROUPS:
                            learned, target = aux["deltas"][name], exact[name]
                            if name != "scalars":
                                learned, target = tangent(previous[name], learned), tangent(previous[name], target)
                            named[f"meta/{name}_backprop_cosine"] = F.cosine_similarity(
                                learned.flatten(1), target.flatten(1), dim=1)[applied].mean()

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
                    noise = meta.draw_noise(P, noise_generator)
                    weights = meta.sample(state, noise)
                host_actor.load(weights)

            named["meta/credit_residual"] = aux["credit_residual"]
            named["meta/momentum"] = aux["momentum"].mean()
            if applied.any():
                named["write/proposed_kl"] = aux["proposed_kl"][applied].mean()
                named["write/proposed_kl_max"] = aux["proposed_kl"][applied].max()
                named["write/kl"] = aux["written_kl"][applied].mean()
                named["write/trust_scale"] = aux["trust_scale"][applied].mean()
                named["write/trust_active"] = (aux["trust_scale"][applied] < 1.0).float().mean()
            for name in GROUPS:
                rows = layout.slices[name]
                named[f"meta/{name}_log_step"] = state["log_step"][:, rows].mean()
                named[f"meta/{name}_log_sigma"] = state["log_sigma"][:, rows].mean()
                named[f"meta/{name}_angle"] = state["angle"][:, rows].mean()
            logged = gather_metrics(named)
            if any(not np.isfinite(value) for value in logged.values()):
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
                    finish_meta_update(meta_update(*job))

        if pending is not None:
            finish_meta_update(pending.result())
    finally:
        resources.close()
    return os.path.join("runs", run_names[0])


if __name__ == "__main__":
    main()
