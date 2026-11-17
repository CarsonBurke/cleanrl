# Meta-Writer v2: v1's learned update rule (credit reader, learned backward pass over the actor's graph,
# row optimizer on spheres; update 1 is exactly REINFORCE + leave-one-out + row-wise Adam), meta-trained
# the DiscoRL way. v1 replayed past writes under the current rule and corrected the mismatch with an
# importance ratio; as the rule moved the ratio exploded, the meta-gradient followed a few off-policy
# samples, and the rule collapsed. v2 differentiates the writes that actually ran: every write keeps the
# rule parameters that made it, the last K are recomputed under those snapshots (so the recomputed actor
# is the executed one), and the summed gradient steps the current rule, as in online meta-gradient RL.
# The outer loss is the plain policy gradient -A * log pi of the newest rollout through those K writes,
# with A from GAE over a critic that only grades agents for the meta-objective (DiscoRL's meta value
# function); no agent's update reads it.
# v3 took 10x smaller meta-steps and logged the meta-gradient per component.
# v5: v3 only delayed the collapse: the meta-gradient of -A * log pi came in bursts (norm 1e5-1e6, the
# population halves pointing opposite ways) as the policy concentrated, and the rule drifted off any
# improving direction. v5 swaps the outer loss for Bootstrapped Meta-Learning's (Flennerhag et al. 2022,
# L=1): a fixed target -- the executed actor plus one true policy-gradient step on the newest rollout --
# and the rule is trained to make its last K writes land on it, by KL(target || actor). The matching
# loss is bounded, does not sharpen with concentration, and every meta-step points toward what a true
# gradient step would do next. Meta learning rate back to v2's. Hypothesis: well-directed meta-steps
# by construction keep the rule improving instead of cycling between ~2.5k and collapse.
# v7: v5 never improved. Its target was a step on the *next* rollout, which the writes being trained never
# saw -- an unpredictable target whose forward KL rewards hedging (the policy broadened, steps shrank) --
# its fixed parameter-space step made the target KL track concentration rather than mismatch, and the
# 10x meta learning rate wrecked the rule within ~10 meta-steps. v7 follows BMG as published: the target
# is the written actor plus one true gradient step on the batch that write consumed (scored off-policy
# by the importance ratio against the executed log-probs), the step sized in policy space -- a fixed
# KL(target || written) per agent -- and stepping log-sigma too, so exploration is graded rather than
# pinned. Meta learning rate back to v3's. Hypothesis: a predictable, concentration-invariant target makes
# the meta-gradient a consistent "write like one natural-gradient step further" signal.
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
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from torch.distributions import Beta, kl_divergence
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import TruncationBootstrapCache, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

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


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment; agent 0 logs under it, agent k under `<exp_name>_a<k>`"""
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
    """environment steps per agent"""
    num_agents: int = 4
    """agents in the population; each has its own envs, weights and the full step budget"""
    num_envs: int = 16
    """environments per agent"""
    num_steps: int = 1024
    """steps per environment per rollout"""
    gamma: float = 0.99
    """discount of the reward-to-go credit and the reward normalizer"""

    # Meta critic: grades the agents for the meta-objective only (the sepclip control's critic and recipe)
    gae_lambda: float = 0.95
    """lambda of the outer advantage"""
    critic_learning_rate: float = 0.0024
    """Adam learning rate of the meta critic, annealed linearly to zero"""
    critic_epochs: int = 10
    """full-batch critic steps per rollout"""
    critic_max_grad_norm: float = 0.5
    """gradient-norm clip of the meta critic"""
    value_clip: float = 0.2
    """value-clipping radius of the critic loss"""

    # Meta-learner
    meta_learning_rate: float = 5e-5
    """Adam learning rate of the update rule"""
    target_kl: float = 0.03
    """per-sample KL(target || written actor) of the bootstrapped target's true-gradient step, summed
    over action dims and averaged per agent (about one PPO update)"""
    meta_max_grad_norm: float = 1.0
    """global gradient-norm clip of the update rule"""
    unroll: int = 4
    """executed writes recomputed and differentiated per meta-step"""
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
    checkpoint_unroll: bool = True
    """recompute each write in the backward pass instead of storing it"""
    diagnostic_interval: int = 10
    """iterations between backprop-alignment diagnostics"""

    # Execution
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync for other continuous environments"""
    env_threads: int = 8
    """physics threads for the whole population"""
    compile: bool = True
    """compile the actor, the learned backward pass, the row optimizer, the critic loss and the GAE scans"""
    compile_mode: str = "reduce-overhead"
    """mode of the fixed-shape no-grad reward-to-go scan; differentiable graphs compile without CUDA graphs"""
    non_blocking_transfers: bool = False
    """opt into event-protected asynchronous pinned transfers"""
    staggered_starts: bool = True
    """stagger parallel environments; warmup counts toward total_timesteps"""

    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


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

    def forward(self, state, deltas, progress):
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
            state["angle"].add(1e-8).log() / 10.0, state["log_step"] / 5.0, progress.expand_as(size),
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
        seconds, angles = [], []
        for name in GROUPS:
            rows = layout.slices[name]
            delta, mu = projected[name], state[name]
            decay, mass = first_decay[:, rows, None], first_mass[:, rows, None]
            second_moment = (self.second_decay * state["second"][:, rows]
                             + (1.0 - self.second_decay) * delta.detach().square().mean(-1))
            seconds.append(second_moment)
            momentum = decay * state[f"{name}_momentum"] + (1.0 - decay) * delta
            scale = (second_moment / second_mass[:, rows] + 1e-30).rsqrt()[..., None]
            step = log_step[:, rows, None].exp() * (momentum / mass + direct[:, rows, None] * delta) * scale
            if name != "scalars":
                mu = F.normalize(expmap(mu, step), dim=-1)
                momentum = tangent(mu, momentum)
            else:
                mu = mu + step
            new[name], new[f"{name}_momentum"] = mu, momentum
            angles.append(length(step))
        new.update(second=torch.cat(seconds, 1), second_mass=second_mass, first_mass=first_mass,
                   angle=torch.cat(angles, 1).detach())
        return new, first_decay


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

    def step(self, state, weights, data):
        """One write: read the rollout, assign credit, run the learned backward pass, rotate every row."""
        num_agents = state["narrow"].shape[0]
        act = self.actor(weights, data["obs"])
        alpha, beta, logp = self.policy(act, data["native"])
        tokens = torch.cat((
            data["obs"], 2.0 * data["native"] - 1.0, alpha.log(), beta.log(), logp,
            torch.stack((data["reward"], data["rtg"], data["adv"], data["start"], data["end"], data["age"],
                         data["remaining"]), -1),
            act["r1"].log(), act["r2"].log(), act["r3"].log(), data["progress"].expand_as(act["r1"]),
        ), -1).detach()
        memory = state["memory"].repeat_interleave(self.num_envs, 0)
        z = self.reader(tokens, memory.mean(1), data["segments"])
        deltas, credit_residual = self.backward_pass(weights, act, alpha, beta, data["native"], z, data["adv"],
                                                     self.rows.embedding(memory))
        deltas = {name: delta.unflatten(0, (num_agents, self.num_envs)).mean(1) for name, delta in deltas.items()}
        new_state, first_decay = self.rows(state, deltas, data["progress"])
        return new_state, {"deltas": deltas, "credit_residual": credit_residual, "momentum": first_decay}

    # functional_call enters through forward: a write under an explicit set of rule parameters.
    forward = step

    def logp(self, weights, data):
        return self.policy(self.actor(weights, data["obs"]), data["native"])[2].sum(-1)


def bootstrap_target(meta, state, noise, data, target_kl, rescales=2):
    """BMG's target (L=1), held fixed: the written actor plus one true policy-gradient step on the batch
    the write consumed, sized in policy space.

    The written actor is scored off-policy on that batch: the step ascends mean(ratio * outer_adv), the
    ratio against the executed log-probs, at the written actor. Its direction is the rule's first write
    (row-wise Adam's first step: tangent rows normalized per row, the sign for gains, biases and
    log-sigma); its length makes each agent's KL(target || written) equal target_kl, found by rescaling a
    probe step quadratically (KL grows as the step squared near the written actor). Returns the target
    and the per-agent step.
    """
    names = (*GROUPS, "log_sigma")
    on_sphere = ("narrow", "wide")
    leaves = {name: state[name].detach().requires_grad_() for name in names}
    logp = meta.logp(meta.sample(leaves, noise), data)
    objective = (torch.exp(logp - data["exec_logp"]) * data["outer_adv"]).sum()
    grads = dict(zip(names, torch.autograd.grad(objective, [leaves[name] for name in names])))
    directions = {}
    for name in names:
        if name in on_sphere:
            direction = tangent(state[name], grads[name])
            directions[name] = direction / (direction.square().mean(-1, keepdim=True).sqrt() + 1e-30)
        else:
            directions[name] = torch.sign(grads[name])

    def moved(step):
        target = {}
        for name in names:
            v = step.view(-1, *(1,) * (state[name].dim() - 1)) * directions[name]
            target[name] = F.normalize(expmap(state[name], v), dim=-1) if name in on_sphere else state[name] + v
        return target

    with torch.no_grad():
        num_agents = state["log_sigma"].shape[0]
        written = Beta(*meta.policy(meta.actor(meta.sample(state, noise), data["obs"]), data["native"])[:2],
                       validate_args=False)
        step = torch.full((num_agents,), 1e-2, device=state["log_sigma"].device)
        for _ in range(rescales):
            alpha, beta, _ = meta.policy(meta.actor(meta.sample(moved(step), noise), data["obs"]), data["native"])
            kl = kl_divergence(Beta(alpha, beta, validate_args=False), written).sum(-1).reshape(num_agents, -1)
            step = step * (target_kl / (kl.mean(1) + 1e-30)).sqrt()
        return moved(step), step


def initial_state(layout, args, device):
    """Each agent's actor exactly as the sepclip control initializes it, plus a fresh optimizer state."""
    groups = {name: [] for name in GROUPS}
    for _ in range(args.num_agents):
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
    shape = (args.num_agents, layout.tokens)
    state.update(
        memory=torch.zeros(*shape, args.row_dim, device=device),
        log_step=torch.full(shape, math.log(args.step_init), device=device),
        log_sigma=torch.full(shape, math.log(args.noise_init), device=device),
        second=torch.zeros(shape, device=device), second_mass=torch.zeros(shape, device=device),
        first_mass=torch.zeros(shape, device=device), angle=torch.zeros(shape, device=device),
    )
    return state


class MetaCritic(nn.Module):
    """The sepclip control's critic, shared by the population and told which agent it scores.

    It grades the agents for the meta-objective only: no agent's write ever reads it.
    """

    def __init__(self, obs_dim, num_agents):
        super().__init__()
        self.first = init_situglu_branch(SiTUGLUBranch(obs_dim + num_agents, WIDTH))
        self.second = init_situglu_branch(SiTUGLUBranch(WIDTH, WIDTH))
        self.head = nn.Linear(WIDTH, 1)
        nn.init.orthogonal_(self.head.weight, 1.0)
        nn.init.zeros_(self.head.bias)
        self.readout_gain = nn.Parameter(torch.ones(1))
        self.normalize()

    def forward(self, obs, agent):
        h = F.normalize(self.first(torch.cat((obs, agent), -1)), dim=-1)
        branch = F.normalize(self.second(8.0 * h), dim=-1)
        return (self.readout_gain * self.head(8.0 * F.normalize(h + branch, dim=-1)))[..., 0]

    @torch.no_grad()
    def normalize(self):
        """nGPT matrix axes, as the control: unit gate/up rows, down columns and head rows."""
        for branch in (self.first, self.second):
            for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
        self.head.weight.div_(torch.linalg.vector_norm(self.head.weight, dim=1, keepdim=True))


def critic_loss(critic, obs, agent, returns, old_values, clip):
    """The control's clipped value loss (vf_coef 0.5 folded in)."""
    values = critic(obs, agent)
    clipped = old_values + (values - old_values).clamp(-clip, clip)
    return 0.25 * torch.maximum((values - returns).square(), (clipped - returns).square()).mean()


class HostPopulationActor:
    """The sampled per-env actors on the host, in FP32: one weight set per env, batched matmul per layer.

    The shared host mirror holds one weight set for all envs; weight noise needs one per env.
    """

    def __init__(self, layout, num_envs):
        self.weights = {}
        self.num_envs = num_envs

    def load(self, weights):
        for key in WEIGHT_KEYS:
            value = weights[key].detach()
            if key in ("first_gate", "first_up", "second_gate", "second_up", "head"):
                value = value.transpose(1, 2)
            self.weights[key] = np.ascontiguousarray(value.float().cpu().numpy())
        self.weights["gain"] = np.exp(self.weights["log_gain"])

    @staticmethod
    def _situ(gate, up):
        return 4.0 * np.tanh(gate / 4.0) / (1.0 + np.exp(-gate)) * (25.0 * np.tanh(up / 25.0))

    @staticmethod
    def _normalize(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), np.float32(1e-12))

    def __call__(self, observations):
        w = self.weights
        x = observations[:, None, :]
        h = self._normalize(self._situ(x @ w["first_gate"], x @ w["first_up"]) @ w["first_down"])
        x2 = np.float32(8.0) * h
        b = self._normalize(self._situ(x2 @ w["second_gate"], x2 @ w["second_up"]) @ w["second_down"])
        x3 = np.float32(8.0) * self._normalize(h + b)
        logits = w["gain"] * ((x3 @ w["head"])[:, 0] + w["bias"])
        return np.ascontiguousarray(logits, dtype=np.float32)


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


def validate_args(args):
    if min(args.num_agents, args.num_steps, args.unroll, args.diagnostic_interval, args.critic_epochs) <= 0:
        raise ValueError("agent, rollout, unroll, diagnostic and critic counts must be positive")
    if not 0.0 <= args.gae_lambda <= 1.0:
        raise ValueError("gae_lambda must lie in [0, 1]")
    if args.num_envs < 2 or args.num_envs % 2:
        raise ValueError("antithetic weight noise needs an even number of environments per agent")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    if not args.directions or set(args.directions) - {"f", "b"} or args.model_dim % args.heads:
        raise ValueError("directions must be a non-empty string of f/b and model_dim divisible by heads")
    if not args.cuda:
        raise ValueError("the meta-writer requires CUDA")
    return args


def make_training_env(args, num_envs, run_name):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(args.env_id, num_envs, backend=backend,
                                  num_threads=min(args.env_threads, num_envs),
                                  capture_video=args.capture_video, run_name=run_name)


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


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    A, E, T = args.num_agents, args.num_envs, args.num_steps
    N = A * E
    horizon = episode_horizon(args.env_id) if args.staggered_starts and E > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * E) // (E * T)
    if args.num_iterations <= 1:
        raise ValueError("total_timesteps must cover phase warmup and two rollouts")
    stamp = int(time.time())
    names = [args.exp_name] + [f"{args.exp_name}_a{k}" for k in range(1, A)]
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
        log.add_text("population", ",".join(run_names))
        envs = make_training_env(args, N, run_names[0])
        resources.callback(envs.close)
        space = envs.single_action_space
        low, high = np.asarray(space.low, dtype=np.float32), np.asarray(space.high, dtype=np.float32)
        obs_shape = envs.single_observation_space.shape
        obs_dim, act_dim = int(np.prod(obs_shape)), int(np.prod(space.shape))
        layout = Layout(obs_dim, 2 * act_dim, max(1, round(2.0 * (WIDTH + 1) / 3.0)))
        log_action_scale = torch.as_tensor(np.log(high - low), device=device)

        # Actors first: agent 0 draws its initial weights from the seed's first stream positions.
        state = initial_state(layout, args, device)
        meta = MetaWriter(layout, args, log_action_scale).to(device)
        meta_optimizer = torch.optim.Adam(meta.parameters(), lr=args.meta_learning_rate, betas=(0.9, 0.99),
                                          fused=True)
        # After the actors and the rule, so the agents' initial weights match v1's.
        critic = MetaCritic(obs_dim, A).to(device)
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=args.critic_learning_rate, eps=1e-5, fused=True)
        value_loss_fn = critic_loss
        if args.compile:
            meta.actor = torch.compile(actor_forward, dynamic=False)
            meta.backward_pass = torch.compile(meta.backward_pass, dynamic=False)
            meta.rows = torch.compile(meta.rows, dynamic=False)
            value_loss_fn = torch.compile(critic_loss, dynamic=False)
        rule_parameters = dict(meta.named_parameters())
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        agent_code = F.one_hot(torch.arange(N, device=device) // E, A).float()
        bootstraps = TruncationBootstrapCache(T, N, obs_shape)
        noise_generator = torch.Generator(device=device).manual_seed(args.seed)

        host_actor = HostPopulationActor(layout, N)
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(N, act_dim, low, high)
        transfer = RolloutTransfer(T, N, obs_shape, device, non_blocking=args.non_blocking_transfers,
                                   fields={"observations": obs_shape, "native_actions": (act_dim,)})
        resources.callback(transfer.close)
        obs_norm = VectorObsNorm(N, obs_shape)
        rew_norm = VectorRewardNorm(N, args.gamma)

        noise = meta.draw_noise(A, noise_generator)
        with torch.no_grad():
            weights = meta.sample(state, noise)
        host_actor.load(weights)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((N,) + tuple(space.shape))

        timer = PhaseTimer()
        start_time = time.perf_counter()
        ages = np.zeros(N, dtype=np.int64)
        suppress = np.zeros(N, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(N, horizon, args.seed)
            log.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda o: act(o)[1],
                                    horizon=horizon, phase_offsets=phases, seed=args.seed)
            next_obs_np, suppress = warm.next_obs, warm.suppress_mask
            ages[:] = np.asarray(phases, dtype=np.int64) % horizon
            global_step = warm.transitions // A
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0
        log.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        step_ages = np.zeros((T, N), dtype=np.float32)
        step_done = np.zeros((T, N), dtype=bool)
        step_truncated = np.zeros((T, N), dtype=bool)
        raw_reward_sum = np.zeros(N, dtype=np.float64)
        remaining = ((T - torch.arange(T, device=device, dtype=torch.float32)) / T).expand(N, T)
        # The last K executed writes: (state before, weight noise, rollout, rule parameters that wrote).
        history = deque(maxlen=args.unroll)
        complete_horizon = math.ceil(3.0 / (1.0 - args.gamma))
        interval_start, interval_step = time.perf_counter(), global_step

        def write(rule, start_state, noise_now, data_now):
            return functional_call(meta, rule, (start_state, meta.sample(start_state, noise_now), data_now))[0]

        def outer_loss(entries):
            """Per-agent KL(target || actor) on the batch the newest write consumed, the actor recomputed
            through the last K writes.

            Each write is recomputed under the snapshot that made it, so the recomputed actor is the one that
            was written. The target's Beta parameters are fixed (data_now["target"]). Returns the snapshots
            as leaves.
            """
            noise_now, data_now = entries[-1][1], entries[-1][2]
            leaves = [{name: value.detach().requires_grad_() for name, value in entry[3].items()}
                      for entry in entries]
            recomputed = entries[0][0]
            for (_, noise_then, data_then, _), leaf in zip(entries, leaves):
                if args.checkpoint_unroll:
                    recomputed = checkpoint(write, leaf, recomputed, noise_then, data_then, use_reentrant=False)
                else:
                    recomputed = write(leaf, recomputed, noise_then, data_then)
            alpha, beta, logp = meta.policy(meta.actor(meta.sample(recomputed, noise_now), data_now["obs"]),
                                            data_now["native"])
            kl = kl_divergence(Beta(*data_now["target"], validate_args=False),
                               Beta(alpha, beta, validate_args=False)).sum(-1)
            loss = kl.reshape(A, E * T).mean(1)
            return loss, (logp.sum(-1).detach() - data_now["written_logp"]).abs().mean(), leaves

        def rule_gradient(leaves):
            """Sum of the gradients at every snapshot: the online meta-gradient applied to the current rule."""
            grads = []
            for name, parameter in rule_parameters.items():
                found = [leaf[name].grad for leaf in leaves if leaf[name].grad is not None]
                grads.append(torch.stack(found).sum(0) if found else torch.zeros_like(parameter))
            return grads

        for iteration in range(1, args.num_iterations + 1):
            progress = (iteration - 1.0) / args.num_iterations
            raw_reward_sum.fill(0.0)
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
                    done = np.logical_or(terms, truncs)
                    step_ages[step] = ages
                    step_done[step] = done
                    step_truncated[step] = truncs
                    ages += 1
                    ages[done] = 0
                    raw_reward_sum += raw_reward
                    transfer.push(step, reward, terms, truncs, observations=obs_step, native_actions=native)
                global_step += E
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        agent_writer = writers[index // E]
                        agent_writer.add_scalar("charts/episodic_return", float(info["episode"]["r"]), global_step)
                        agent_writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        if index < E:
                            print(f"global_step={global_step}, episodic_return={float(info['episode']['r'])}")

            with timer.span("update"):
                with torch.no_grad():
                    batch = transfer.upload()
                    zeros = torch.zeros_like(batch.rewards)
                    # The rule's own credit, as v1: leave-one-out reward-to-go. Time limits and the rollout end
                    # cut the discounted tail; bootstrap it with the agent's mean return over steps whose
                    # horizon is complete -- a constant, not the critic.
                    rtg, _ = gae_fn(batch.rewards, zeros, batch.terminations, batch.truncations, zeros,
                                    zeros[0], args.gamma, 1.0)
                    rtg = rtg.T.reshape(A, E, T).clone()
                    complete = torch.as_tensor(steps_to_cut(step_truncated) >= complete_horizon,
                                               device=device).T.reshape(A, E, T).float()
                    tail = ((rtg * complete).sum((1, 2)) / complete.sum((1, 2)).clamp_min(1.0)).repeat_interleave(E)
                    rtg, _ = gae_fn(batch.rewards, zeros, batch.terminations, batch.truncations,
                                    tail.expand(T, N).contiguous(), tail, args.gamma, 1.0)
                    rtg = rtg.T.reshape(A, E, T)
                    adv = rtg - (rtg.sum(1, keepdim=True) - rtg) / (E - 1)
                    adv = adv / (adv.square().mean((1, 2), keepdim=True).sqrt() + 1e-8)
                    rtg = rtg / (rtg.square().mean((1, 2), keepdim=True).sqrt() + 1e-8)

                    # The meta-objective's grade: GAE over the meta critic, normalized per agent.
                    obs = batch.fields["observations"]
                    codes = agent_code.expand(T, N, A)
                    values = critic(obs, codes)
                    truncation_values = torch.zeros_like(values)
                    final_obs, slots = bootstraps.entries(device)
                    bootstraps.reset()
                    if slots.numel():
                        truncation_values.view(-1).index_copy_(0, slots, critic(final_obs, agent_code[slots % N]))
                    tail_value = critic(transfer.observation(next_obs_np), agent_code)
                    outer_adv, returns = gae_fn(batch.rewards, values, batch.terminations, batch.truncations,
                                                truncation_values, tail_value, args.gamma, args.gae_lambda)
                    outer_adv = outer_adv.T.reshape(A, E * T)
                    outer_adv = (outer_adv - outer_adv.mean(1, keepdim=True)) / (outer_adv.std(1, keepdim=True) + 1e-8)

                    age = torch.as_tensor(step_ages, device=device).T
                    data = {
                        "obs": obs.transpose(0, 1).contiguous(),
                        "native": batch.fields["native_actions"].transpose(0, 1).contiguous(),
                        "reward": batch.rewards.T.contiguous(), "rtg": rtg.reshape(N, T),
                        "adv": adv.reshape(N, T), "outer_adv": outer_adv.reshape(N, T),
                        "start": (age == 0).float(),
                        "end": torch.maximum(batch.terminations, batch.truncations).T.contiguous(),
                        "age": age / max(horizon, T), "remaining": remaining,
                        "progress": torch.tensor(progress, device=device),
                        "segments": packed_segments(step_done, device),
                    }
                    alpha, beta, logp = meta.policy(meta.actor(weights, data["obs"]), data["native"])
                    data["exec_logp"] = logp.sum(-1)
                named = {"policy/concentration": (alpha + beta).mean(),
                         "critic/explained_variance":
                         1.0 - (returns - values).var() / (returns.var() + 1e-8)}

            with timer.span("critic"):
                critic_optimizer.param_groups[0]["lr"] = (1.0 - progress) * args.critic_learning_rate
                flat_obs, flat_codes = obs.flatten(0, 1), codes.flatten(0, 1)
                flat_returns, flat_values = returns.flatten(), values.flatten()
                for _ in range(args.critic_epochs):
                    value_loss = value_loss_fn(critic, flat_obs, flat_codes, flat_returns, flat_values,
                                               args.value_clip)
                    critic_optimizer.zero_grad(set_to_none=True)
                    value_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), args.critic_max_grad_norm, foreach=True)
                    critic_optimizer.step()
                    critic.normalize()
                named["critic/value_loss"] = value_loss.detach()

            with timer.span("write"):
                with torch.no_grad():
                    # The executed write, and the snapshot that will let the meta-gradient recompute it exactly.
                    rule = {name: parameter.detach().clone() for name, parameter in rule_parameters.items()}
                    previous, state, aux = state, *meta.step(state, weights, data)
                    history.append((previous, noise, data, rule))
                    if (iteration - 1) % args.diagnostic_interval == 0:
                        exact = exact_deltas(meta, weights, data, A)
                        for name in GROUPS:
                            learned, target = aux["deltas"][name], exact[name]
                            if name != "scalars":
                                learned, target = tangent(previous[name], learned), tangent(previous[name], target)
                            named[f"meta/{name}_backprop_cosine"] = F.cosine_similarity(
                                learned.flatten(1), target.flatten(1), dim=1).mean()

            with timer.span("meta"):
                # BMG: the target is one true step past what this write produced, on the batch it consumed.
                with torch.enable_grad():
                    target, target_step = bootstrap_target(meta, state, noise, data, args.target_kl)
                with torch.no_grad():
                    written_alpha, written_beta, written_logp = meta.policy(
                        meta.actor(meta.sample(state, noise), data["obs"]), data["native"])
                    target_alpha, target_beta, _ = meta.policy(meta.actor(meta.sample(target, noise), data["obs"]),
                                                               data["native"])
                    data["target"] = (target_alpha, target_beta)
                    data["written_logp"] = written_logp.sum(-1)
                    written = Beta(written_alpha, written_beta, validate_args=False)
                    named["meta/target_kl"] = kl_divergence(Beta(target_alpha, target_beta, validate_args=False),
                                                            written).sum(-1).mean()
                    named["meta/write_kl"] = kl_divergence(written, Beta(alpha, beta, validate_args=False)
                                                           ).sum(-1).mean()
                    named["meta/target_log_step"] = target_step.log().mean()
                if (iteration - 1) % args.diagnostic_interval == 0 and A > 1:
                    # Meta-gradient signal-to-noise: agreement of the two population halves' gradients.
                    # Two recomputations, because compiled backward graphs donate buffers.
                    half, halves = A // 2, []
                    for agents, weight in ((slice(0, half), half / A), (slice(half, A), (A - half) / A)):
                        loss, error, leaves = outer_loss(history)
                        (weight * loss[agents].mean()).backward()
                        halves.append(rule_gradient(leaves))
                    grads = [a + b for a, b in zip(*halves)]
                    named["meta/grad_split_cosine"] = F.cosine_similarity(
                        torch.cat([g.flatten() for g in halves[0]]), torch.cat([g.flatten() for g in halves[1]]),
                        dim=0)
                else:
                    loss, error, leaves = outer_loss(history)
                    loss.mean().backward()
                    grads = rule_gradient(leaves)
                for parameter, grad in zip(rule_parameters.values(), grads):
                    parameter.grad = grad
                for component in set(map(rule_component, rule_parameters)):
                    named[f"meta/grad_norm_{component}"] = torch.stack(
                        [grad.square().sum() for name, grad in zip(rule_parameters, grads)
                         if rule_component(name) == component]).sum().sqrt()
                grad_norm = nn.utils.clip_grad_norm_(rule_parameters.values(), args.meta_max_grad_norm,
                                                     foreach=True)
                meta_optimizer.step()
                meta_optimizer.zero_grad(set_to_none=True)
                named.update({"meta/outer_loss": loss.mean().detach(), "meta/grad_norm": grad_norm,
                              "meta/recompute_logp_error": error})
                with torch.no_grad():
                    noise = meta.draw_noise(A, noise_generator)
                    weights = meta.sample(state, noise)
                host_actor.load(weights)

            named["meta/credit_residual"] = aux["credit_residual"]
            named["meta/momentum"] = aux["momentum"].mean()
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
            now = time.perf_counter()
            sps = int(global_step / (now - start_time))
            for k, agent_writer in enumerate(writers):
                agent_writer.add_scalar("charts/mean_reward", raw_reward_sum[k * E:(k + 1) * E].mean() / T, global_step)
                agent_writer.add_scalar("charts/SPS", sps, global_step)
            log.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            log.add_scalar("charts/population_SPS", sps * A, global_step)
            for phase, timing in timer.summary().items():
                log.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {sps}")
            interval_start, interval_step = time.perf_counter(), global_step
    finally:
        resources.close()


if __name__ == "__main__":
    main()
