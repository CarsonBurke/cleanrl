# MW horizon v5: v4 plus a one-hop exploration credit (E-MAML, Stadie et al. 2018; DiCE, Foerster et al. 2018).
# The K=1 meta-gradient holds every rollout fixed, so a write gets no credit for the data its actor collects. Write
# i-2 produced actor i-1, whose rollout's policy gradient g_{i-1} fed write i-1, scored on rollout i. The
# score-function term -sum_e stopgrad(R_e) * sum_t log pi_{theta_e(phi)}(a_t) over rollout i-1 (write i-2 recomputed
# under its rule snapshot, the actor sampled with the executed weight noise) supplies the missing
# d(outer loss_i)/d(distribution of rollout i-1). The variance control is per-env credit: R_e is the first-order
# change in -loss_i from env e's data, -<dL_i/d gbar, (g^e - mean of the other envs in e's parity half)>/E. That
# comes from making write i-1's g input (and the Adam features computed from it) a grad leaf. The baseline excludes
# env e, so the estimator stays unbiased to first order. Each half sums to zero, so the halves' cosine has no
# common-mode term; it is still an upper bound on SNR, because the halves share dL_i/dg and the recomputed actor.
# Votes: unit(main + coef * explore) per agent. Not modelled: env
# e's influence through the trust solve's data and the second-order (Hessian) term from g being evaluated at actor
# i-1's weights.
# Hypothesis: crediting writes for the usefulness of their data slows the sharpening (more writes raise entropy)
# and lifts returns past v5's plateau.
# MW horizon v4: mw_min v5 (lead-simplify; the writer reads Adam's m_hat, v_hat and direction as data) with entropy
# tags, so the credit-horizon arms (`--unroll K`, v5's own v13-style snapshot recompute) can be read against
# analyst-entropy's finding that one-write credit makes the writer an integrator of g that sharpens 11-14x faster
# than its gradient. Training is v5's, bitwise (the tags are no-grad reads). Logged every write:
#   entropy/H: mean per-state entropy of the executed policy on the consumed rollout, in PPO `losses/entropy` units
#     (Beta entropy summed over actions plus log action scale, as benchmarks/mw_research/entropy's probe);
#   entropy/write_dH: the entropy change of the write on that rollout under the same weight noise;
#   entropy/write_raises: fraction of agents whose write raised it (its mean over writes is the raise fraction).
# Hypothesis: a K-write horizon credits exploration's payoff to later writes, so K > 1 raises entropy more often
# and sharpens slower than K = 1.
# mw_min v5: v4 plus `--adam-features`: the learned writer also READS Adam's per-weight statistics of its own g
# stream as data (never differentiated): the transported first moment m_hat, the second moment v_hat and the
# preconditioned direction d = m_hat / (sqrt(v_hat) + eps), each unit rms, into the trunk; d also gets its own
# zero-init elementwise route (G2 m) * d beside (G m) * g. The write is still the rule's output alone (no base
# step: the untrained write is the identity). Hypothesis: mw_min flattens after ~4M because its inputs hold no
# long-horizon per-weight second-moment information (the v4 Adam control, which has it, overtakes mw_min); if v5
# keeps mw_min's early lead and does not flatten, inputs were the bottleneck, else the one-step objective is.
# mw_min v4: v3 plus the hand-designed optimizer controls, which ask whether the meta-learned rule beats a known
# optimizer or rediscovers one. Each runs at v3's exact write path (tangent projection, size normalization, trust
# solve, weight noise, critic); only the proposal direction changes, and nothing is meta-learned.
# `--write-rule momentum`: Nesterov heavy ball (PyTorch's nesterov=True form), b <- beta T(b) + g, write g + beta b.
# `--write-rule adam`: m <- b1 T(m) + (1 - b1) g, v <- b2 v + (1 - b2) g^2, write m_hat / (sqrt(v_hat) + eps).
# T is vector transport by projection onto the tangent space at the current rows (scalars unchanged); g is the
# unit-rms tangent policy gradient the learned writer reads, so the trust solve sets every step's size.
# mw_min v3: v2 plus attribution arms, all off by default (defaults = v2 up to fp rounding). `--write-rule gradient` is the
# no-meta-learning control: the write is the fixed delta = g through the same tangent projection, size
# normalization and trust solve (plain trust-region policy gradient; the rule is never trained). `--gradient-spread`
# also gives the writer the per-weight SNR of the agent's 16 per-env gradients (mean / std across envs, unit rms):
# into the trunk, and as a second elementwise route (H m) * snr. Logs the write's decomposition: the norm share
# and g-cosine of the W m route vs the (G m) * g route (and the SNR route). The trust solve now comes from
# cleanrl/shared/trust_region.py (bitwise v1's).
# mw_min v2: v1 plus `--unroll K`, the attribution test of v1's K=1 kept-graph meta-gradient. K=1 (default) is v1
# bitwise. K>1 is v13's scheme: each write is executed under a rule snapshot, and the meta-step recomputes the agent's
# last K writes under their snapshots and sums the gradient over them; the meta-step still runs before the write.
# v1 header follows.
# mw_min v1: the minimal online direct-weight writer. One rule network, meta-learned during the agents' single
# lifetime, reads the consumed rollout's policy gradient g (GAE credit, tangent at the mean rows, unit rms; data,
# never differentiated) and its GRU memory, and writes every actor weight directly: delta = W m + (G m) * g, both
# heads zero-initialized (the untrained write is the identity), retracted on the sphere rows. The proposal's size
# is normalized away (only its direction is the writer's) and a differentiable per-write policy KL trust region
# (fp64 KL, bisection safeguard) sets the step. The meta-gradient is the exact gradient of the next rollout's
# -A log pi through the one write that produced its actor; that write's graph is kept from execution (the
# meta-step runs before the next write, so the rule that wrote is still the rule being differentiated), so
# nothing is snapshotted or recomputed. Per-agent unit votes into Adam.
# Removed from v13 / mw_writer_v6 for lack of evidence (benchmarks/mw_research/simplify/INVENTORY.md): lifetimes,
# stagger, deploy/checkpoint plumbing, overlap_meta, recompute drops, the gated-DeltaNet credit reader and its
# leave-one-out credit, the weights/noise/age/exploration inputs, the ES noise route and antithetic pairs,
# learned exploration, power spherical + StoredGamma, the critic's age input, K=4 snapshot unrolls.
# Hypothesis: v6's early gain comes from the gradient input alone; the rest is weight, not mechanism.
import dataclasses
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
from torch.func import functional_call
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
from cleanrl.shared.trust_region import normalize_proposal, solve_normalized_trust

WIDTH = 64
NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))
WEIGHT_KEYS = ("first_gate", "first_up", "first_down", "second_gate", "second_up", "second_down",
               "head", "log_gain", "bias")
GROUPS = ("narrow", "wide", "scalars")
DATA_FIELDS = ("obs", "native", "outer_adv", "alpha", "beta", "exec_logp")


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
    unroll: int = 1
    """writes differentiated per meta-step: 1 keeps the executed write's graph; K > 1 recomputes the last K writes
    under the rule snapshots that made them"""
    explore_coef: float = 1.0
    """weight of the one-hop exploration credit (score-function term) in the meta-objective; 0 = v4 bitwise"""
    write_rule: Literal["learned", "gradient", "momentum", "adam"] = "learned"
    """the write: the meta-learned writer, or a fixed rule on g (no meta-learning; the controls)"""
    momentum: float = 0.9
    """--write-rule momentum: the Nesterov coefficient"""
    adam_beta1: float = 0.9
    """--write-rule adam: first-moment decay"""
    adam_beta2: float = 0.999
    """--write-rule adam: second-moment decay"""
    adam_eps: float = 1e-8
    """--write-rule adam: denominator floor (g is unit rms, so this is relative)"""
    gradient_spread: bool = False
    """also feed the per-weight SNR (mean / std over the agent's envs) of the per-env gradients"""
    adam_features: bool = False
    """also feed Adam's statistics of g (m_hat, v_hat into the trunk; m_hat / sqrt(v_hat) into trunk and gate)"""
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


class Writer(nn.Module):
    """(g, memory) -> (memory, a displacement of every weight). Both heads start at zero: the identity write."""

    def __init__(self, weights, dim, layers, routes, extras=()):
        """extras: (name, gated) per extra (A, W) feature; each enters the trunk, gated ones also get a zero-init
        elementwise route (H m) * feature."""
        super().__init__()
        self.routes, self.extras = routes, tuple(extras)
        if routes != "elementwise":
            self.gradient_in = nn.Linear(weights, dim, bias=False)
        self.trunk = nn.ModuleList(nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(),
                                                 nn.Linear(dim, dim)) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.cell = nn.GRUCell(dim, dim)
        self.delta = zero_linear(dim, weights)
        if routes != "trunk":
            self.gate = zero_linear(dim, weights)
        for name, gated in self.extras:  # created last, so every module above draws v2's initialization
            self.add_module(f"{name}_in", nn.Linear(weights, dim, bias=False))
            if gated:
                self.add_module(f"{name}_gate", zero_linear(dim, weights))

    def forward(self, gradient, memory, extra=None):
        """gradient (A, W) unit-rms policy gradient of the consumed rollout; memory (A, dim). fp32 throughout."""
        x = (self.gradient_in(gradient) if self.routes != "elementwise"
             else gradient.new_zeros(gradient.shape[0], self.cell.hidden_size))
        for name, _ in self.extras:
            x = x + getattr(self, f"{name}_in")(extra[name])
        for block in self.trunk:
            x = x + block(x)
        memory = self.cell(self.norm(x), memory)
        parts = {"memory_route": self.delta(memory)}
        if self.routes != "trunk":
            parts["gradient_route"] = self.gate(memory) * gradient
        for name, gated in self.extras:
            if gated:
                parts[f"{name}_route"] = getattr(self, f"{name}_gate")(memory) * extra[name]
        delta = sum(parts.values())
        return memory, delta, parts


class MetaWriter(nn.Module):
    def __init__(self, layout, args, log_action_scale):
        super().__init__()
        self.layout, self.num_envs, self.write_kl, self.sigma = layout, args.num_envs, args.write_kl, args.noise_init
        self.write_rule = args.write_rule
        self.flat = Writer(layout.weights, args.writer_dim, args.writer_layers, args.gradient_routes,
                           extra_features(args))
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

    def rollout_logp(self, state, noise, data):
        """(E,) log-likelihood of each env's executed rollout under the actor sampled from `state` with the rollout's
        weight noise (reparameterized, so anything inside sample() is differentiated pathwise): the stochastic node
        the exploration credit differentiates."""
        return self.logp(self.sample(state, noise), data).sum(1)

    def policy_kl(self, new, noise, data):
        """(A,) float64 mean per-state KL(executed || new) of each env's policy under the same weight noise. fp64:
        the closed-form Beta KL has a ~1e-7 floor in fp32, which a solve near small budgets would divide by."""
        new_alpha, new_beta, _ = self.policy(self.actor(self.sample(new, noise), data["obs"]), data["native"])
        kl = torch.distributions.kl_divergence(
            Beta(data["alpha"].double(), data["beta"].double(), validate_args=False),
            Beta(new_alpha.double(), new_beta.double(), validate_args=False)).sum(-1)
        return kl.unflatten(0, (new["narrow"].shape[0], self.num_envs)).flatten(1).mean(1)

    def forward(self, state, gradient, data, noise, extra=None):
        """One write: propose every weight's displacement (the writer's, or g itself under the control), normalize
        its size (the raw magnitude is meaningless: only its direction is the writer's), then scale it onto the
        write's policy-space trust region. Also returns the decomposition of the proposal by route."""
        info = {}
        if self.write_rule != "learned":  # a control: the given direction is the proposal
            memory, raw = state["memory"], gradient
        else:
            memory, raw, parts = self.flat(gradient, state["memory"], extra)
            with torch.no_grad():
                energy = {name: part.square().sum(1) for name, part in parts.items()}
                total = sum(energy.values()).clamp_min(1e-30)
                for name, part in parts.items():
                    info[f"{name}_share"] = energy[name] / total
                    info[f"{name}_gradient_cosine"] = F.cosine_similarity(part, gradient, dim=1)
        delta = {name: step if name == "scalars" else tangent(state[name], step)
                 for name, step in self.layout.unflatten(raw).items()}
        flat, size = normalize_proposal(self.layout.flatten(delta))
        unit = self.layout.unflatten(flat)

        def kl_at(scale):
            return self.policy_kl(retract(state, unit, scale.float())[0], noise, data)

        scale, trust = solve_normalized_trust(kl_at, self.write_kl, torch.ones_like(size, dtype=torch.float64))
        written, angle = retract(state, unit, scale.float())
        info.update(trust, raw_rms=size.detach(), angle=angle.detach())
        return {"memory": memory, **written}, info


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
    state["memory"] = torch.zeros(len(seeds), args.writer_dim, device=device)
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
    agent; and its per-weight SNR across the agent's envs (mean / std, unit rms); and the per-env gradients (A, E, W) themselves. No graph: it is data."""
    leaves = {key: value.detach().requires_grad_() for key, value in weights.items()}
    with torch.enable_grad():
        objective = (data["outer_adv"] * meta.logp(leaves, data)).mean(1).sum()
        grads = dict(zip(WEIGHT_KEYS, torch.autograd.grad(objective, [leaves[key] for key in WEIGHT_KEYS])))
    groups = {"narrow": torch.cat((grads["first_gate"], grads["first_up"]), 1),
              "wide": torch.cat([grads[key] for key in ("first_down", "second_gate", "second_up",
                                                        "second_down", "head")], 1),
              "scalars": torch.cat((grads["log_gain"], grads["bias"]), 1)[..., None]}
    groups = {name: value.unflatten(0, (num_agents, -1)) for name, value in groups.items()}
    for name in ("narrow", "wide"):
        groups[name] = tangent(state[name].detach()[:, None], groups[name])
    per_env = meta.layout.flatten(groups)  # (A, E, W), tangent at the agent's mean rows
    gradient = per_env.mean(1)
    snr = gradient / per_env.std(1).clamp_min(1e-30)
    return (gradient / gradient.square().mean(1, keepdim=True).sqrt().clamp_min(1e-30),
            snr / snr.square().mean(1, keepdim=True).sqrt().clamp_min(1e-30), per_env)


def agent_rows(tree, agent):
    return {name: value[agent:agent + 1] for name, value in tree.items()}


def agent_data(data, agent, num_envs):
    rows = slice(agent * num_envs, (agent + 1) * num_envs)
    return {name: data[name][rows] for name in DATA_FIELDS}


def agent_extra(extra, agent):
    return None if extra is None else agent_rows(extra, agent)


def write_population(meta, state, gradient, data, noise, num_agents, extra=None):
    """Every agent's write, each its own graph (kept for the next meta-step). Returns (graphs, aux)."""
    graphs, aux = [], []
    for k in range(num_agents):
        new, info = meta(agent_rows(state, k), gradient[k:k + 1], agent_data(data, k, meta.num_envs),
                         agent_rows(noise, k), agent_extra(extra, k))
        graphs.append(new)
        aux.append(info)
    return graphs, {key: torch.cat([info[key] for info in aux]) for key in aux[0]}


def meta_gradient(meta, parameters, graphs, noise, data, leaves=None):
    """Per-agent exact gradient of -mean(outer_adv * log pi) on the newest rollout through the write that produced
    its actor, normalized to unit length per agent (one vote each, so a sharpened agent's huge gradient cannot
    dominate; Adam supplies the scale), and averaged. Nonfinite votes are dropped. Returns the mean, the valid
    count, the even/odd agent split cosine, the losses, the per-agent norms and the max |logp - executed logp|
    (exactness: 0 up to batching rounding)."""
    params = list(parameters.values())
    names = list(parameters)
    targets = params if leaves is None else [rule[name] for rule in leaves for name in names]
    sums = torch.zeros(2, sum(p.numel() for p in params), device=params[0].device)
    count = torch.zeros((), device=params[0].device)
    losses, norms, errors = [], [], []
    for k, new in enumerate(graphs):
        now = agent_data(data, k, meta.num_envs)
        logp = meta.logp(meta.sample(new, agent_rows(noise, k)), now)
        loss = -(now["outer_adv"] * logp).mean()
        grads = torch.autograd.grad(loss, targets, allow_unused=True)
        # summed over the snapshots of the chain (one per write; K = 1 has the live parameters only)
        flat = torch.cat([sum((g for g in grads[j::len(params)] if g is not None), torch.zeros_like(p)).reshape(-1)
                          for j, p in enumerate(params)])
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


def env_influence(direction, gradient, per_env):
    """(E,) R_e, the first-order change in J = -loss from env e's data through the writer's g input. direction
    (W,) = dloss/dg on the unit-rms g (W,) the writer read; per_env (E, W) the per-env gradients whose mean, scaled
    to unit rms, is g. Env e's contribution is measured against the mean of the other envs in its parity half, so R_e
    does not depend on env e's own data except through g^e, and each half sums to zero."""
    envs, width = per_env.shape
    rms = per_env.mean(0).square().mean().sqrt().clamp_min(1e-30)
    d_mean = (direction - gradient * (gradient * direction).sum() / width) / rms  # chain rule through the rms scale
    halves = per_env.view(envs // 2, 2, width)  # env 2j + p is row j of half p
    others = (halves.sum(0, keepdim=True) - halves) / (envs // 2 - 1)
    return -((halves - others).reshape(envs, width) / envs) @ d_mean


def explore_meta_gradient(meta, parameters, graphs, noise, data, last, prev, coef):
    """meta_gradient's main term (write i-1 against rollout i) plus the one-hop exploration credit. last / prev are
    the entries of writes i-1 / i-2: write i-1's g is a grad leaf, so dloss_i/dg gives each env's influence R_e; write
    i-2 is recomputed under its rule snapshot, and -sum_e R_e * log-likelihood of env e's part of rollout i-1 under
    that recomputed actor is differentiated in two parity halves. Returns meta_gradient's values plus diagnostics."""
    params, names = list(parameters.values()), list(parameters)
    leaves = {name: value.detach().requires_grad_() for name, value in prev["rule"].items()}
    targets = [leaves[name] for name in names]
    sums = torch.zeros(2, sum(p.numel() for p in params), device=params[0].device)
    count = torch.zeros((), device=params[0].device)
    losses, norms, errors, recompute_errors, shares, ratios, cosines, splits, spreads = ([] for _ in range(9))

    def flatten(grads):
        return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for g, p in zip(grads, params)])

    for k, new in enumerate(graphs):
        now = agent_data(data, k, meta.num_envs)
        logp = meta.logp(meta.sample(new, agent_rows(noise, k)), now)
        loss = -(now["outer_adv"] * logp).mean()
        grads = torch.autograd.grad(loss, params + [last["leaf"]], allow_unused=True)
        main = flatten(grads[:-1])
        direction = torch.zeros_like(last["gradient"][k]) if grads[-1] is None else grads[-1][k]
        credit = env_influence(direction, last["gradient"][k], last["per_env"][k]).detach()
        old = functional_call(meta, leaves, (agent_rows(prev["previous"], k), prev["gradient"][k:k + 1],
                                             agent_data(prev["data"], k, meta.num_envs), agent_rows(prev["noise"], k),
                                             agent_extra(prev["extra"], k)))[0]
        recompute_errors.append(torch.stack([(old[name] - last["previous"][name][k:k + 1]).abs().max()
                                             for name in old]).max().detach())
        likelihood = meta.rollout_logp(old, agent_rows(last["noise"], k),
                                       agent_data(last["data"], k, meta.num_envs))
        even = flatten(torch.autograd.grad(-(credit[0::2] * likelihood[0::2]).sum(), targets, retain_graph=True,
                                           allow_unused=True))
        odd = flatten(torch.autograd.grad(-(credit[1::2] * likelihood[1::2]).sum(), targets, allow_unused=True))
        explore = coef * (even + odd)
        flat = main + explore
        norm = flat.norm()
        valid = norm.isfinite() & (norm > 0)
        sums[k % 2] += torch.where(valid, flat / norm.clamp_min(1e-30), 0.0)
        count += valid
        losses.append(loss.detach())
        norms.append(norm)
        errors.append((logp.detach() - now["exec_logp"]).abs().max())
        shares.append(explore.norm() / (main.norm() + explore.norm()).clamp_min(1e-30))
        ratios.append((explore.norm() / main.norm().clamp_min(1e-30)).clamp_min(1e-30).log10())
        cosines.append(F.cosine_similarity(main, explore, dim=0))
        splits.append(F.cosine_similarity(even, odd, dim=0))
        spreads.append(credit.square().mean().sqrt())
    mean = sums.sum(0) / count.clamp_min(1)
    diagnostics = {"explore/share": torch.stack(shares).mean(), "explore/ratio_log10": torch.stack(ratios).mean(),
                   "explore/main_cosine": torch.stack(cosines).mean(),
                   "explore/split_cosine": torch.stack(splits).mean(),
                   "explore/credit_rms_log10": torch.stack(spreads).clamp_min(1e-30).log10().mean(),
                   "explore/recompute_error_max": torch.stack(recompute_errors).max()}
    return (mean, count, F.cosine_similarity(sums[0], sums[1], dim=0), torch.stack(losses), torch.stack(norms),
            torch.stack(errors).max(), diagnostics)


def recompute_chains(meta, history, num_agents):
    """Per agent, its last len(history) writes recomputed from the oldest one's input under each write's snapshot
    (leaves that require grad). Returns the final states (graphs) and the snapshot leaves of every write."""
    leaves = [{name: value.requires_grad_() for name, value in
               {name: value.detach() for name, value in entry["rule"].items()}.items()} for entry in history]
    graphs = []
    for k in range(num_agents):
        state = agent_rows(history[0]["previous"], k)
        for entry, rule in zip(history, leaves):
            state = functional_call(meta, rule, (state, entry["gradient"][k:k + 1],
                                                 agent_data(entry["data"], k, meta.num_envs),
                                                 agent_rows(entry["noise"], k),
                                                 agent_extra(entry["extra"], k)))[0]
        graphs.append(state)
    return graphs, leaves


def rule_component(name):
    """Which part of the rule a parameter belongs to: gradient_in, trunk, norm, cell, delta or gate."""
    return name.replace("_orig_mod.", "").split(".")[1]


def policy_entropy(meta, alpha, beta, num_agents):
    """(A,) mean per-state entropy of each agent's policy (rows env-major), in PPO's native-action units."""
    entropy = Beta(alpha, beta, validate_args=False).entropy().sum(-1) + meta.log_action_scale.sum()
    return entropy.unflatten(0, (num_agents, -1)).flatten(1).mean(1)


def weight_step(layout, previous, new):
    """(A, W) each agent's applied weight displacement in the writer's layout (chord on the sphere rows)."""
    return layout.flatten({n: new[n] for n in GROUPS}) - layout.flatten({n: previous[n] for n in GROUPS})


HAND_RULES = ("momentum", "adam")


def transport(layout, state, flat):
    """(A, W) vector transport by projection: tangent vectors at earlier rows moved onto the tangent spaces at the
    agents' current rows; the scalars are Euclidean and unchanged."""
    return layout.flatten({name: value if name == "scalars" else tangent(state[name], value)
                           for name, value in layout.unflatten(flat).items()})


class HandRule:
    """The hand-designed controls' per-agent optimizer state, in the writer's flat layout."""

    def __init__(self, args, shape, device):
        self.rule, self.momentum, self.t = args.write_rule, args.momentum, 0
        self.beta1, self.beta2, self.eps = args.adam_beta1, args.adam_beta2, args.adam_eps
        self.m = torch.zeros(shape, device=device)
        self.v = torch.zeros(shape, device=device)

    def direction(self, layout, state, gradient):
        """The proposal from g (tangent at `state`'s rows); advances the moments."""
        self.t += 1
        m = transport(layout, state, self.m)
        if self.rule == "momentum":
            self.m = self.momentum * m + gradient
            return gradient + self.momentum * self.m
        self.m = self.beta1 * m + (1.0 - self.beta1) * gradient
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * gradient.square()
        self.m_hat = self.m / (1.0 - self.beta1 ** self.t)
        self.v_hat = self.v / (1.0 - self.beta2 ** self.t)
        return self.m_hat / (self.v_hat.sqrt() + self.eps)


def extra_features(args):
    """(name, gated) of the writer's extra inputs."""
    return ((("snr", True),) if args.gradient_spread else ()) + (
        (("adam_m", False), ("adam_v", False), ("adam_direction", True)) if args.adam_features else ())


def adam_features_from(gradient, m_prior, v_prior, t, args):
    """HandRule's Adam features as a differentiable function of g (the moments before this g are data), so the
    exploration credit sees g's influence through them too. Values equal HandRule's; the clamp only keeps sqrt's
    gradient finite where v_hat is exactly zero (it cannot change d there: eps dominates)."""
    m_hat = (args.adam_beta1 * m_prior + (1.0 - args.adam_beta1) * gradient) / (1.0 - args.adam_beta1 ** t)
    v_hat = (args.adam_beta2 * v_prior + (1.0 - args.adam_beta2) * gradient.square()) / (1.0 - args.adam_beta2 ** t)
    direction = m_hat / (v_hat.clamp_min(1e-38).sqrt() + args.adam_eps)
    return {"adam_m": unit_rms(m_hat), "adam_v": unit_rms(v_hat), "adam_direction": unit_rms(direction)}


def unit_rms(x):
    return x / x.square().mean(1, keepdim=True).sqrt().clamp_min(1e-30)


def validate_args(args):
    if min(args.num_agents, args.num_envs, args.critic_epochs, args.env_groups, args.writer_dim) <= 0:
        raise ValueError("agent, env, critic, env-group and writer counts must be positive")
    if args.write_rule != "learned" and (args.unroll != 1 or args.gradient_spread or args.adam_features):
        raise ValueError("the controls have no rule: unroll 1, no spread input")
    if not (0.0 <= args.momentum < 1.0 and 0.0 <= args.adam_beta1 < 1.0 and 0.0 <= args.adam_beta2 < 1.0
            and args.adam_eps > 0.0):
        raise ValueError("momentum and Adam decays must lie in [0, 1), eps positive")
    if args.unroll < 1:
        raise ValueError("unroll must be positive")
    if args.explore_coef < 0.0:
        raise ValueError("explore_coef must be non-negative")
    if args.explore_coef > 0.0 and (args.write_rule != "learned" or args.unroll != 1 or args.gradient_spread
                                    or args.num_envs < 4 or args.num_envs % 2):
        raise ValueError("the exploration credit needs the learned rule at unroll 1, no spread input, and an even "
                         "env count of at least 4 (its parity halves)")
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
            if args.explore_coef > 0.0:  # the credit backpropagates the recomputed write twice (parity halves)
                torch._functorch.config.donated_buffer = False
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
        # The controls' optimizer state; under --adam-features, the Adam statistics the learned writer reads.
        if args.adam_features:
            hand = HandRule(dataclasses.replace(args, write_rule="adam"), (P, layout.weights), device)
        else:
            hand = HandRule(args, (P, layout.weights), device) if args.write_rule in HAND_RULES else None
        explore = args.explore_coef > 0.0
        entries = []  # explore: the last two executed writes (inputs, rule snapshot, g leaf, per-env gradients)
        history = []  # unroll > 1: the last K executed writes (input state, g, rollout, noise, rule snapshot)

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
                        "outer_adv": outer_adv}
                alpha, beta, logp = meta.policy(meta.actor(weights, data["obs"]), data["native"])
                data.update(alpha=alpha, beta=beta, exec_logp=logp.sum(-1))
                concentration = (alpha + beta).unflatten(0, (P, E)).mean((1, 2, 3))
                entropy_before = policy_entropy(meta, alpha, beta, P)
                named = {"policy/concentration": concentration.mean(),
                         "policy/concentration_max_agent": concentration.max(),
                         "critic/explained_variance": 1.0 - (returns - values).var() / (returns.var() + 1e-8)}

            with timer.span("meta"):
                leaves = None
                if args.unroll > 1 and history:
                    graphs, leaves = recompute_chains(meta, history, P)
                if graphs is not None and explore and len(entries) == 2:
                    mean, count, split, losses, norms, error, diagnostics = explore_meta_gradient(
                        meta, parameters, graphs, noise, data, entries[1], entries[0], args.explore_coef)
                    named.update(diagnostics)
                elif graphs is not None:
                    # The write that produced this rollout's actor ran under the current rule: differentiate it.
                    mean, count, split, losses, norms, error = meta_gradient(meta, parameters, graphs, noise, data,
                                                                             leaves)
                if graphs is not None:
                    graphs = leaves = None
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
                    gradient, snr, per_env = policy_gradient(meta, weights, state, data, P)
                    extra = {"snr": snr} if args.gradient_spread else {}
                    if args.adam_features:
                        m_prior, v_prior = transport(layout, state, hand.m), hand.v
                        adam_direction = hand.direction(layout, state, gradient)
                        extra.update(adam_m=unit_rms(hand.m_hat), adam_v=unit_rms(hand.v_hat),
                                     adam_direction=unit_rms(adam_direction))
                        named["write/adam_direction_gradient_cosine"] = F.cosine_similarity(
                            adam_direction, gradient, dim=1).mean()
                    extra = extra or None
                    if last_step is not None:  # out of sample: the last write against this rollout's gradient
                        named["write/oos_cosine"] = F.cosine_similarity(last_step, gradient, dim=1).mean()
                if args.unroll > 1:
                    rule = {name: p.detach().clone() for name, p in parameters.items()}
                    with torch.no_grad():
                        outputs, aux = write_population(meta, state, gradient, data, noise, P, extra)
                    history = (history + [{"previous": state, "gradient": gradient, "extra": extra, "data": data,
                                           "noise": noise, "rule": rule}])[-args.unroll:]
                elif args.write_rule != "learned":  # the controls: nothing to differentiate
                    with torch.no_grad():
                        direction = gradient if hand is None else hand.direction(layout, state, gradient)
                        named["write/direction_gradient_cosine"] = F.cosine_similarity(direction, gradient,
                                                                                       dim=1).mean()
                        outputs, aux = write_population(meta, state, direction, data, noise, P)
                elif explore:  # g (and the Adam features computed from it) a grad leaf on the kept graph
                    leaf = gradient.detach().requires_grad_()
                    live = None
                    if args.adam_features:  # per agent, so no autograd node is shared between agents' graphs
                        rows = [adam_features_from(leaf[k:k + 1], m_prior[k:k + 1], v_prior[k:k + 1], hand.t, args)
                                for k in range(P)]
                        live = {name: torch.cat([row[name] for row in rows]) for name in rows[0]}
                    outputs, aux = write_population(meta, state, leaf, data, noise, P, live)
                    entries = (entries + [{"previous": state, "gradient": gradient, "extra": extra, "data": data,
                                           "noise": noise, "per_env": per_env, "leaf": leaf,
                                           "rule": {name: p.detach().clone() for name, p in parameters.items()}}])[-2:]
                else:
                    outputs, aux = write_population(meta, state, gradient, data, noise, P, extra)
                graphs = outputs if args.unroll == 1 and args.write_rule == "learned" else None
                with torch.no_grad():
                    previous = state
                    state = {name: torch.cat([new[name] for new in outputs]).detach() for name in previous}
                    step_now = weight_step(layout, previous, state)
                    new_alpha, new_beta, _ = meta.policy(meta.actor(meta.sample(state, noise), data["obs"]),
                                                         data["native"])
                    entropy_change = policy_entropy(meta, new_alpha, new_beta, P) - entropy_before
                    named.update({"entropy/H": entropy_before.mean(), "entropy/write_dH": entropy_change.mean(),
                                  "entropy/write_raises": (entropy_change > 0).float().mean()})
                    named["write/gradient_cosine"] = F.cosine_similarity(step_now, gradient, dim=1).mean()
                    if last_step is not None:
                        named["write/write_cosine"] = F.cosine_similarity(step_now, last_step, dim=1).mean()
                    last_step = step_now
                    noise = meta.draw_noise(P, noise_generator)
                    weights = meta.sample(state, noise)
                host_actor.load(weights)

            for key in aux:
                if key.endswith("_share") or key.endswith("_gradient_cosine"):
                    named[f"write/{key}"] = aux[key].mean()
            named.update({"write/raw_rms_log10": aux["raw_rms"].clamp_min(1e-30).log10().mean(),
                          "write/kl": aux["written_kl"].mean(), "write/kl_max": aux["written_kl"].max(),
                          "write/safeguard_fired": aux["safeguard"].mean(),
                          "write/trust_scale": aux["trust_scale"].mean(),
                          "meta/memory_rms": state["memory"].square().mean().sqrt(),
                          "meta/rule_finite": torch.stack([p.isfinite().all() for p in parameters.values()]).all()})
            for name in GROUPS:
                named[f"write/{name}_angle"] = aux["angle"][:, layout.slices[name]].mean()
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
