"""Mechanism diagnostic at S0's final state; not a training run. Forecast and decision rule: mechanism_diagnostic.md.

Order is M2 (frozen gradient quality), M1 (live drift), M4 (normalizer, from the same data), M3 (true return along
frozen directions); results are saved after each. Forward, trace and update are the trainer's own. Normalizer
statistics are frozen at their saved values throughout.
"""
import os
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    if os.environ.get(variable) != "1":  # Read at library load, so setting them here would already be too late.
        raise RuntimeError(f"{variable}=1 must be exported before the process starts")

import dataclasses
import json
import math
import time
import traceback
from pathlib import Path

START = time.perf_counter()
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np
import torch
from torch.distributions import Beta, kl_divergence

from _runs import load_scalars
from cleanrl.ppo_continuous_action_sepclip_stream_ac_v1 import (LABELS, RING_COLUMNS, Agent, Args, StepRunner,
                                                                StreamLearner, actor_cotangent, beta_concentrations,
                                                                block_group, make_training_env, tangent)
from cleanrl.shared.ppo_loop import compute_gae_from_next_values
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.vector_norm import VectorObsNorm

S0_RUN = ROOT / "runs/HalfCheetah-v4__sepclip_stream_ac_v1_off__1__1793590465"
CONTROL_RUN = ROOT / "runs/HalfCheetah-v4__rtuaudit_A_off__1__1793559535"
OUTPUT = Path(__file__).with_suffix(".json")
SEED = 1
STREAMS = 16
POOL_STEPS = 16384  # per column; both M2 arms read the same 262144 transitions
REFERENCE_STEPS, REFERENCE_STEPS_MIN = 8192, 4096  # per column, per half: 131072 or 65536 samples a half
M2_REFERENCE_DEADLINE_S = 400.0
DEADLINE_S = 750.0  # M3 stops starting rounds here; the job is budgeted inside 13 minutes
LIVE_REPEATS = 4
LIVE_STEPS = 16384
SNAPSHOT_EVERY = 256
PROBE_EVERY = 16
REFERENCE_STATES = 8192
MAX_ROUNDS = 16
WEIGHTS = ("plain", "applied", "scaled")
results = {"seed": SEED, "state": str(S0_RUN / "final_state.pt"), "complete": False}


def elapsed():
    return time.perf_counter() - START


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, torch.Tensor):
        return jsonable(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def save():
    results["elapsed_s"] = elapsed()
    temporary = OUTPUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(jsonable(results), indent=1))
    os.replace(temporary, OUTPUT)


def spread(values):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": values.mean(), "std": values.std(ddof=1) if values.size > 1 else 0.0, "min": values.min(),
            "max": values.max(), "n": values.size}


def quantiles(values):
    values = np.asarray(values, dtype=np.float64)
    named = {f"p{q}": np.quantile(values, q / 100) for q in (10, 50, 90, 99)}
    named.update(p999=np.quantile(values, .999), mean=values.mean(), std=values.std(), max=values.max())
    return named


class FrozenObsNorm(VectorObsNorm):
    """The saved statistics, never updated; `normalize_step`'s boundary order is inherited."""

    def __init__(self, num_envs, obs_shape, state):
        super().__init__(num_envs, obs_shape)
        self.means[...] = state["means"]
        self.variances[...] = state["variances"]

    def normalize(self, obs, rows=None, out_dtype=np.float32):
        means, variances = (self.means, self.variances) if rows is None else (self.means[rows], self.variances[rows])
        out = (np.asarray(obs, dtype=np.float64) - means) / np.sqrt(variances + self.epsilon)
        return np.clip(out, -self.clip, self.clip).astype(out_dtype, copy=False)


class Layout:
    """Flat vector layout of (label, weight) sums, and tangent projection and grouping within one label."""

    def __init__(self, nets):
        self.blocks = {label: nets[label].blocks() for label in LABELS}
        self.sizes = {label: sum(p.numel() for _, p, _ in self.blocks[label]) for label in LABELS}
        self.spans, cursor = {}, 0
        for label in LABELS:
            for weight in WEIGHTS:
                self.spans[label, weight] = (cursor, cursor + self.sizes[label])
                cursor += self.sizes[label]
        self.total = cursor
        self.groups = {}
        for label in LABELS:
            cursor, indices = 0, {}
            for name, parameter, _ in self.blocks[label]:
                indices.setdefault(block_group(name), []).append(torch.arange(cursor, cursor + parameter.numel()))
                cursor += parameter.numel()
            device = self.blocks[label][0][1].device
            self.groups[label] = {name: torch.cat(parts).to(device) for name, parts in indices.items()}

    def project(self, label, vectors):
        """Row-wise tangent projection of (K, D) vectors."""
        rows = []
        for row in vectors:
            values, cursor = [], 0
            for _, parameter, _ in self.blocks[label]:
                values.append(row[cursor:cursor + parameter.numel()].reshape(parameter.shape))
                cursor += parameter.numel()
            rows.append(torch.cat([v.flatten() for v in tangent(self.blocks[label], values)]))
        return torch.stack(rows)


def cosine(a, b):
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-30)


class FrozenRunner(StepRunner):
    """The trainer's captured step with updates off, summing what each update would apply and the plain delta z."""

    def __init__(self, learner, ring_length):
        self.sums = {label: {weight: [torch.zeros_like(p) for p in learner.params[label]] for weight in WEIGHTS}
                     for label in LABELS}
        self.moments = {label: [torch.zeros_like(p) for p in learner.params[label]] for label in LABELS}
        self.count = torch.zeros_like(learner.params["critic"][0][0, 0])
        super().__init__(learner, "captured", ring_length)
        self.read_sums()

    def _observe(self, delta, steps, traces):
        count = self.count.add_(1.0)
        for label in LABELS:
            amount = steps[label] * delta
            for plain, applied, scaled, moment, trace in zip(self.sums[label]["plain"], self.sums[label]["applied"],
                                                             self.sums[label]["scaled"], self.moments[label],
                                                             traces[label]):
                update = delta * trace
                plain.add_(update)
                applied.add_(amount * trace)
                # Cumulative second moment of delta z within this stream, per entry.
                moment.add_((update.square() - moment) / count)
                scaled.add_(update / (moment.sqrt() + 1e-8))

    def _packed(self, static):
        d, a = self.dim_x, self.dim_a
        return self.learner.step(static[:d][None], static[d:2 * d][None], static[2 * d:2 * d + a][None],
                                 static[2 * d + a], static[2 * d + a + 1], static[2 * d + a + 2],
                                 apply_updates=False, observer=self._observe)

    @torch.no_grad()
    def reset_moments(self):
        self.count.zero_()
        for label in LABELS:
            for moment in self.moments[label]:
                moment.zero_()

    @torch.no_grad()
    def read_sums(self):
        tensors = [t for label in LABELS for weight in WEIGHTS for t in self.sums[label][weight]]
        out = torch.cat([t.flatten() for t in tensors]).cpu().numpy()
        for t in tensors:
            t.zero_()
        return out


class LiveRunner(StepRunner):
    """The trainer's captured step with real updates, plus per-step accounting of what each update did.

    Units are each head's total and each block group. `raw` is the update before retraction; `actual` is the
    parameter displacement after retraction and FP32 rounding.
    """

    KINDS = ("raw_l1", "actual_l1", "actual_l2", "actual_sq")

    def __init__(self, learner, ring_length, layout):
        self.flat = [p for label in LABELS for p in learner.params[label]]
        self.prev = [p.clone() for p in self.flat]
        self.coord_sq = [torch.zeros_like(p) for p in self.flat]
        names, members = [], []
        offset = 0
        for label in LABELS:
            table = layout.blocks[label]
            names.append((label, "total"))
            members.append(range(offset, offset + len(table)))
            for group in sorted({block_group(name) for name, *_ in table}):
                names.append((label, group))
                members.append([offset + i for i, (name, *_) in enumerate(table) if block_group(name) == group])
            offset += len(table)
        self.units = names
        like = self.flat[0]
        self.membership = like.new_zeros((len(names), len(self.flat)))
        for row, indices in enumerate(members):
            for index in indices:
                self.membership[row, index] = 1.0
        self.accumulated = like.new_zeros((len(names), len(self.KINDS)))
        super().__init__(learner, "captured", ring_length)

    def _observe(self, delta, steps, traces):
        norms = []
        for label in LABELS:
            amount = (steps[label] * delta).abs()
            norms += [amount * trace.abs().sum() for trace in traces[label]]
        self.accumulated[:, 0].add_(self.membership @ torch.stack(norms))

    def _packed(self, static):
        d, a = self.dim_x, self.dim_a
        out = self.learner.step(static[:d][None], static[d:2 * d][None], static[2 * d:2 * d + a][None],
                                static[2 * d + a], static[2 * d + a + 1], static[2 * d + a + 2],
                                observer=self._observe)
        l1, squared = [], []
        for parameter, previous, coordinate in zip(self.flat, self.prev, self.coord_sq):
            moved = parameter - previous
            l1.append(moved.abs().sum())
            squares = moved.square()
            squared.append(squares.sum())
            coordinate.add_(squares)
            previous.copy_(parameter)
        unit_squared = self.membership @ torch.stack(squared)
        self.accumulated[:, 1].add_(self.membership @ torch.stack(l1))
        self.accumulated[:, 2].add_(unit_squared.sqrt())
        self.accumulated[:, 3].add_(unit_squared)
        return out

    @torch.no_grad()
    def read_accounting(self):
        accumulated = self.accumulated.cpu().numpy().copy()
        coordinate = torch.cat([c.flatten() for c in self.coord_sq]).cpu().numpy()
        self.accumulated.zero_()
        for c in self.coord_sq:
            c.zero_()
        return accumulated, coordinate

    @torch.no_grad()
    def rebase(self):
        for previous, parameter in zip(self.prev, self.flat):
            previous.copy_(parameter)
        self.read_accounting()
        self.ring_index.zero_()


class Bench:
    """Everything the measures share."""

    def __init__(self):
        saved = torch.load(S0_RUN / "final_state.pt", weights_only=False, map_location="cpu")
        names = {field.name for field in dataclasses.fields(Args)}
        self.args = Args(**{key: value for key, value in saved["args"].items() if key in names})
        self.device = torch.device("cuda")
        self.env_one = make_training_env(self.args, "")
        self.env_many = make_training_env(dataclasses.replace(self.args, num_envs=STREAMS), "")
        self.agent = Agent(self.env_one, self.args).to(self.device)
        self.agent.actor.load_state_dict(saved["actor"])
        self.agent.critic.load_state_dict(saved["critic"])
        self.actor, self.critic = self.agent.actor, self.agent.critic
        self.global_step = saved["global_step"]
        self.reward_variance = float(saved["reward_norm"]["variances"][0])
        self.reward_mean = float(saved["reward_norm"]["means"][0])
        obs_shape = self.env_one.single_observation_space.shape
        self.obs_dim = int(np.prod(obs_shape))
        self.norm_one = FrozenObsNorm(1, obs_shape, saved["obs_norm"])
        self.norm_many = FrozenObsNorm(STREAMS, obs_shape, saved["obs_norm"])
        low, high = self.agent.action_low.cpu().numpy(), self.agent.action_high.cpu().numpy()
        self.sample_one = make_beta_sampler(1, self.agent.action_dim, low, high)
        self.sample_many = make_beta_sampler(STREAMS, self.agent.action_dim, low, high)
        self.action_shape = self.agent.action_shape
        self.learner = StreamLearner(self.agent, self.args)
        self.layout = Layout(self.learner.nets)
        self.base = {label: [p.clone() for p in self.learner.params[label]] for label in LABELS}
        self.horizon = episode_horizon(self.args.env_id)

        def forward_many(x):
            return self.actor.tape(x)["y"]

        self.forward_many = graph_compile(forward_many)
        self._check_forward_follows_weights()
        self.references = {}

    @torch.no_grad()
    def _check_forward_follows_weights(self):
        """M3 moves weights under a compiled forward, which is only valid if the forward reads them live."""
        x = torch.randn((STREAMS, self.obs_dim), device=self.device)
        bias = self.actor.head[0].bias
        kept = bias.clone()
        before = self.forward_many(x).clone()
        bias.add_(.25)
        after, eager = self.forward_many(x).clone(), self.actor.tape(x)["y"]
        bias.copy_(kept)
        if torch.equal(before, after) or not torch.allclose(after, eager, atol=1e-4):
            raise RuntimeError("compiled forward does not follow the live weights")

    @torch.no_grad()
    def restore(self):
        for label in LABELS:
            for parameter, value in zip(self.learner.params[label], self.base[label]):
                parameter.copy_(value)

    def reward(self, raw):
        return np.clip(raw / math.sqrt(self.reward_variance + 1e-8), -10.0, 10.0).astype(np.float32)

    def act_many(self, x, rng):
        with torch.no_grad():
            logits = self.forward_many(torch.as_tensor(x, device=self.device, dtype=torch.float32)).cpu().numpy()
        native, action = self.sample_many(logits, rng)
        return native, action.reshape((STREAMS,) + self.action_shape)

    def collect(self, steps, seed):
        """A frozen-policy pool of (T, 16) transitions from phase-staggered, continuously running envs."""
        rng = np.random.default_rng(seed)
        warm = run_phase_warmup(self.env_many, obs_norm=self.norm_many, act_fn=lambda x: self.act_many(x, rng)[1],
                                horizon=self.horizon, seed=seed,
                                phase_offsets=compute_phase_offsets(STREAMS, self.horizon, seed))
        x = warm.next_obs
        pool = {name: np.zeros((steps, STREAMS, width), dtype=np.float32) for name, width in
                (("x", self.obs_dim), ("x_next", self.obs_dim), ("x_transition", self.obs_dim),
                 ("native", self.agent.action_dim))}
        pool.update({name: np.zeros((steps, STREAMS), dtype=np.float32) for name in ("reward", "term", "trunc")})
        for t in range(steps):
            native, action = self.act_many(x, rng)
            raw, raw_reward, terms, truncs, infos = self.env_many.step(action)
            x_next, x_transition = self.norm_many.normalize_step(raw, terms, truncs, infos)
            pool["x"][t], pool["native"][t] = x, native
            pool["x_next"][t], pool["x_transition"][t] = x_next, x_transition
            pool["reward"][t], pool["term"][t], pool["trunc"][t] = self.reward(raw_reward), terms, truncs
            x = x_next
        return pool


def run_column(runner, pool, column, steps, on_step):
    runner.ring_index.zero_()
    runner.reset_moments()
    runner.begin(pool["x"][0, column][None])
    x_next, x_transition, native = pool["x_next"], pool["x_transition"], pool["native"]
    reward, term, trunc = pool["reward"], pool["term"], pool["trunc"]
    for t in range(steps):
        terminated = float(term[t, column])
        runner.stage(x_next[t, column], x_transition[t, column], native[t, column], reward[t, column], terminated,
                     float(terminated > 0 or trunc[t, column] > 0))
        runner.step()
        on_step(t)


@torch.no_grad()
def advantages(bench, pool, steps, gae_lambda):
    """Forward-view lambda advantages with the shared GAE, over whole columns."""
    device = bench.device
    def values(name):
        x = torch.as_tensor(pool[name][:steps], device=device)
        flat = x.reshape(-1, x.shape[-1])
        return torch.cat([bench.critic.tape(part)["y"][:, 0] for part in flat.split(32768)]).reshape(x.shape[:2])
    tensors = [torch.as_tensor(pool[name][:steps], device=device) for name in ("reward", "term", "trunc")]
    return compute_gae_from_next_values(tensors[0], values("x"), tensors[1], tensors[2], values("x_transition"),
                                        bench.args.gamma, gae_lambda)[0]


@torch.no_grad()
def policy_gradient(bench, pool, adv, t0, t1, columns, label="actor"):
    """sum A grad log pi (or A grad V) over t0:t1 of the given columns, entropy off, by the trainer's VJP."""
    device, zero = bench.device, torch.zeros((), device=bench.device)
    x = torch.as_tensor(pool["x"][t0:t1][:, columns], device=device).reshape(-1, bench.obs_dim)
    native = torch.as_tensor(pool["native"][t0:t1][:, columns], device=device).reshape(-1, bench.agent.action_dim)
    weight = adv[t0:t1][:, columns].reshape(-1, 1)
    total = None
    for part_x, part_native, part_weight in zip(x.split(16384), native.split(16384), weight.split(16384)):
        net = bench.learner.nets[label]
        tape = net.tape(part_x)
        q = actor_cotangent(tape["y"], part_native, 0.0, zero) * part_weight if label == "actor" else part_weight
        flat = torch.cat([g.flatten() for g in net.vjp(tape, (), q)])
        total = flat if total is None else total + flat
    return total.cpu().numpy()


def segments(fine, coarse, length):
    """Equal-sample segments per arm, as (K, D); `fine` is (16, 16, D) of 64 steps, `coarse` (16, 64, D) of 256."""
    if length == 1024:
        return {"one": fine.sum(1), "sixteen": fine.sum(0)}
    if length == 4096:
        return {"one": coarse.reshape(STREAMS * 4, 16, -1).sum(1), "sixteen": coarse.sum(0)}
    if length == 16384:
        return {"one": coarse.sum(1), "sixteen": coarse.reshape(STREAMS, 16, 4, -1).sum(2).sum(0)}
    raise ValueError(length)


def score_against(bench, label, vectors, reference, correction):
    """Cosines of (K, D) vectors to a reference: tangent primary, raw, corrected, and per group."""
    layout = bench.layout
    vectors = torch.as_tensor(vectors, device=bench.device, dtype=torch.float32)
    raw = cosine(vectors, reference["raw"]).cpu().numpy()
    tangent_vectors = layout.project(label, vectors)
    values = cosine(tangent_vectors, reference["tangent"]).cpu().numpy()
    out = {"tangent": spread(values), "raw": spread(raw), "corrected": spread(values / correction),
           "correction": correction}
    corrected = np.clip(values / correction, -.999, .999)
    out["snr_corrected"] = spread(corrected ** 2 / (1.0 - corrected ** 2))
    out["groups"] = {name: spread(cosine(tangent_vectors[:, index], reference["tangent"][index]).cpu().numpy())
                     for name, index in layout.groups[label].items()}
    return out


def make_reference(bench, label, half_a, half_b):
    """Two independent half sums into a reference, with its split-half reliability and correction."""
    a = torch.as_tensor(half_a, device=bench.device, dtype=torch.float32)
    b = torch.as_tensor(half_b, device=bench.device, dtype=torch.float32)
    projected = bench.layout.project(label, torch.stack((a, b)))
    self_cosine = float(cosine(projected[0], projected[1]))
    # Spearman-Brown for the sum of two halves; the correction is the reference's cosine to its own signal.
    full = 2.0 * self_cosine / (1.0 + self_cosine) if self_cosine > 0 else float("nan")
    return {"raw": a + b, "tangent": projected.sum(0), "halves": projected, "self_cosine": self_cosine,
            "self_cosine_raw": float(cosine(a, b)), "reliability": full, "correction": math.sqrt(full) if full > 0 else float("nan")}


def signal_cosine(left, right):
    """Cosine between two references' signals. Both come from the same pools, so only cross-half pairs are clean."""
    cross = (float(cosine(left["halves"][0], right["halves"][1])) + float(cosine(left["halves"][1], right["halves"][0]))) / 2
    return {"cross_half": cross, "corrected": cross / math.sqrt(left["self_cosine"] * right["self_cosine"])
            if left["self_cosine"] > 0 and right["self_cosine"] > 0 else float("nan")}


def gather_pool(bench, runner, pool):
    """Per-block sums of every column at 64 steps for its first 1024, then 256; plus every metric row."""
    fine = np.zeros((STREAMS, 16, bench.layout.total), dtype=np.float32)
    coarse = np.zeros((STREAMS, POOL_STEPS // 256, bench.layout.total), dtype=np.float32)
    row_count = len(RING_COLUMNS)
    rows = np.zeros((STREAMS, POOL_STEPS, row_count), dtype=np.float32)
    for column in range(STREAMS):
        def on_step(t, column=column):
            if (t + 1) % 64 == 0:
                rows[column, t - 63:t + 1] = runner.ring[:, :row_count].cpu().numpy()
                if t < 1024:
                    fine[column, t // 64] = runner.read_sums()
                    if (t + 1) % 256 == 0:
                        coarse[column, t // 256] = fine[column, t // 64 - 3:t // 64 + 1].sum(0)
                elif (t + 1) % 256 == 0:
                    coarse[column, t // 256] = runner.read_sums()
        run_column(runner, pool, column, POOL_STEPS, on_step)
        print(f"[{elapsed():.0f}s] column {column} done", flush=True)
    return fine, coarse, rows


def forward_blocks(bench, pool, half_pools, reference_steps, label, gae_lambda):
    """Forward-view direction at a lambda on the test pool's blocks, and its split-half reference."""
    size = bench.layout.sizes[label]
    adv = advantages(bench, pool, POOL_STEPS, gae_lambda)
    fine = np.zeros((STREAMS, 16, size), dtype=np.float32)
    coarse = np.zeros((STREAMS, POOL_STEPS // 256, size), dtype=np.float32)
    for column in range(STREAMS):
        for block in range(16):
            fine[column, block] = policy_gradient(bench, pool, adv, 64 * block, 64 * (block + 1), [column], label)
        for block in range(POOL_STEPS // 256):
            coarse[column, block] = (fine[column, 4 * block:4 * block + 4].sum(0) if block < 4 else
                                     policy_gradient(bench, pool, adv, 256 * block, 256 * (block + 1), [column], label))
    halves = []
    for half_pool in half_pools:
        half_adv = advantages(bench, half_pool, reference_steps, gae_lambda)
        halves.append(policy_gradient(bench, half_pool, half_adv, 0, reference_steps, list(range(STREAMS)), label))
    return dict(fine=fine, coarse=coarse, reference=make_reference(bench, label, halves[0], halves[1]))


def m2(bench):
    print(f"[{elapsed():.0f}s] M2: collecting the test pool", flush=True)
    out = results["m2"] = {}
    pool = bench.collect(POOL_STEPS, SEED * 1000 + 1)
    print(f"[{elapsed():.0f}s] M2: pool collected; capturing the frozen step", flush=True)
    runner = FrozenRunner(bench.learner, 64)
    started = time.perf_counter()
    fine, coarse, rows = gather_pool(bench, runner, pool)
    per_step = (time.perf_counter() - started) / (STREAMS * POOL_STEPS)
    out["seconds_per_frozen_step"] = per_step

    left = M2_REFERENCE_DEADLINE_S - elapsed()
    reference_steps = REFERENCE_STEPS if 2 * STREAMS * REFERENCE_STEPS * per_step + 40.0 < left else REFERENCE_STEPS_MIN
    out["reference_samples_per_half"] = reference_steps * STREAMS
    halves, half_pools = [], []
    for half in range(2):
        half_pool = bench.collect(reference_steps, SEED * 1000 + 2 + half)
        half_pools.append(half_pool)
        total = np.zeros(bench.layout.total, dtype=np.float64)
        for column in range(STREAMS):
            def on_step(t):
                nonlocal total
                if (t + 1) % 256 == 0 or t + 1 == reference_steps:
                    total += runner.read_sums()
            run_column(runner, half_pool, column, reference_steps, on_step)
        halves.append(total)
        print(f"[{elapsed():.0f}s] M2: reference half {half} done", flush=True)
    actor_span = bench.layout.spans["actor", "plain"]

    references = {}
    for (label, weight), (a, b) in bench.layout.spans.items():
        references[label, weight] = make_reference(bench, label, halves[0][a:b], halves[1][a:b])
    out["references"] = {f"{label}/{weight}": {key: reference[key] for key in
                                               ("self_cosine", "self_cosine_raw", "reliability", "correction")}
                         for (label, weight), reference in references.items()}

    # Equal-sample comparison, same transitions in both arms.
    out["cosine_to_reference"] = {}
    for length in (1024, 4096, 16384):
        arms = segments(fine, coarse, length)
        for arm, flat in arms.items():
            for (label, weight), (a, b) in bench.layout.spans.items():
                vectors = flat[:, a:b]
                reference = references[label, weight]
                out["cosine_to_reference"][f"{length}/{arm}/{label}/{weight}"] = score_against(
                    bench, label, vectors, reference, reference["correction"])
            # The applied direction against the plain sum's limit: reweighting's bias, if any.
            for label in LABELS:
                reference = references[label, "plain"]
                for weight in ("applied", "scaled"):
                    a, b = bench.layout.spans[label, weight]
                    out["cosine_to_reference"][f"{length}/{arm}/{label}/{weight}_to_plain_reference"] = score_against(
                        bench, label, flat[:, a:b], reference, reference["correction"])
                a, b = bench.layout.spans[label, "applied"]
                pa, pb = bench.layout.spans[label, "plain"]
                out["cosine_to_reference"][f"{length}/{arm}/{label}/applied_vs_plain_same_data"] = spread(cosine(
                    torch.as_tensor(flat[:, a:b], device=bench.device, dtype=torch.float32),
                    torch.as_tensor(flat[:, pa:pb], device=bench.device, dtype=torch.float32)).cpu().numpy())
    for label in LABELS:
        out[f"reference_applied_vs_plain/{label}"] = signal_cosine(references[label, "applied"],
                                                                   references[label, "plain"])
    save()

    # Lambda's role: first-epoch PPO direction on the same transitions, entropy off.
    gradients = {}
    for gae_lambda in (.95, .8):
        gradients[gae_lambda] = forward_blocks(bench, pool, half_pools, reference_steps, "actor", gae_lambda)
        print(f"[{elapsed():.0f}s] M2: PPO-style gradient at lambda {gae_lambda} done", flush=True)
    ppo95, gae80 = gradients[.95], gradients[.8]
    out["ppo_reference"] = {f"lambda_{key}": {name: value["reference"][name] for name in
                                               ("self_cosine", "reliability", "correction")}
                            for key, value in gradients.items()}
    lambda_out = {}
    for length in (1024, 4096, 16384):
        arms = segments(fine, coarse, length)
        arms95 = segments(ppo95["fine"], ppo95["coarse"], length)
        arms80 = segments(gae80["fine"], gae80["coarse"], length)
        for arm, flat in arms.items():
            plain = flat[:, actor_span[0]:actor_span[1]]
            a, b = bench.layout.spans["actor", "applied"]
            applied = flat[:, a:b]
            direction95 = torch.as_tensor(arms95[arm], device=bench.device, dtype=torch.float32)
            direction80 = torch.as_tensor(arms80[arm], device=bench.device, dtype=torch.float32)
            tangent95 = bench.layout.project("actor", direction95)
            for name, vectors in (("plain", plain), ("applied", applied)):
                projected = bench.layout.project("actor", torch.as_tensor(vectors, device=bench.device,
                                                                          dtype=torch.float32))
                lambda_out[f"{length}/{arm}/{name}_vs_ppo95_same_data"] = spread(cosine(projected, tangent95).cpu().numpy())
            # Trace identity: frozen plain sum against the forward view at the same lambda, entropy aside.
            lambda_out[f"{length}/{arm}/plain_vs_forward_lambda_80_same_data"] = spread(cosine(
                bench.layout.project("actor", torch.as_tensor(plain, device=bench.device, dtype=torch.float32)),
                bench.layout.project("actor", direction80)).cpu().numpy())
            reference = ppo95["reference"]
            lambda_out[f"{length}/{arm}/ppo95_to_ppo95_reference"] = score_against(
                bench, "actor", arms95[arm], reference, reference["correction"])
    for name, (left_ref, right_ref) in {"plain80_vs_ppo95": (references["actor", "plain"], ppo95["reference"]),
                                        "applied80_vs_ppo95": (references["actor", "applied"], ppo95["reference"]),
                                        "forward80_vs_ppo95": (gae80["reference"], ppo95["reference"])}.items():
        lambda_out[f"reference/{name}"] = signal_cosine(left_ref, right_ref)
    out["lambda"] = lambda_out
    save()

    # Frozen-weights net over path: sample noise alone, with no weights moving.
    delta, step_actor, l1_actor = (rows[..., RING_COLUMNS.index(name)] for name in ("delta", "step_actor", "l1_actor"))
    step_critic, l1_critic = (rows[..., RING_COLUMNS.index(name)] for name in ("step_critic", "l1_critic"))
    applied_l1 = {"actor": np.abs(delta) * step_actor * l1_actor, "critic": np.abs(delta) * step_critic * l1_critic}
    coherence = {}
    for length in (1024, 4096, 16384):
        arms = segments(fine, coarse, length)
        for arm, flat in arms.items():
            for label in LABELS:
                a, b = bench.layout.spans[label, "applied"]
                sums = flat[:, a:b]
                # Whole-pool mean update L1 times N, since the pool's update size is stationary.
                path = float(applied_l1[label].mean()) * length
                coherence[f"{length}/{arm}/{label}"] = {
                    "net_l1": spread(np.abs(sums).sum(1)), "path_l1": path,
                    "net_over_path": spread(np.abs(sums).sum(1) / path)}
    out["frozen_coherence"] = coherence
    bench.m2_rows = {"delta": delta, "step_actor": step_actor, "l1_actor": l1_actor, "step_critic": step_critic,
                     "l1_critic": l1_critic, "reward": rows[..., RING_COLUMNS.index("reward")]}
    bench.references = references
    a, b = bench.layout.spans["actor", "applied"]
    one = segments(fine, coarse, 16384)
    bench.directions = {"one_stream": one["one"][0, a:b].astype(np.float64),
                        "sixteen_streams": one["sixteen"][0, a:b].astype(np.float64),
                        "reference": (halves[0][a:b] + halves[1][a:b])}
    bench.reference_states = torch.as_tensor(half_pools[0]["x"].reshape(-1, bench.obs_dim), device=bench.device)[
        torch.randperm(reference_steps * STREAMS, device=bench.device)[:REFERENCE_STATES]]
    bench.m2_state = dict(pool=pool, half_pools=half_pools, fine=fine, coarse=coarse, rows=rows, references=references,
                          reference_steps=reference_steps, ppo95=ppo95["reference"])
    del runner
    save()


def linear_filter(bench, coefficient, pool):
    """sum over t >= k of (gamma lambda)^(t-k) c_t, cut at episode ends: a trace's forward view of (T, N) c."""
    term, trunc = (torch.as_tensor(pool[name], device=bench.device) for name in ("term", "trunc"))
    repeats = coefficient.shape[1] // STREAMS
    term, trunc = term.repeat_interleave(repeats, 1), trunc.repeat_interleave(repeats, 1)
    zeros = torch.zeros_like(coefficient)
    return compute_gae_from_next_values(coefficient, zeros, term, trunc, zeros, bench.args.gamma,
                                        bench.args.trace_lambda)[0]


def ridge_direction(train, target, strength):
    """Coefficients minimizing |U b - target|^2 + strength tr(G)/K |b|^2, for K rows of U in `train`."""
    u = train.double()
    gram = u @ u.T
    regularizer = strength * gram.diagonal().mean() * torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    return torch.linalg.solve(gram + regularizer, u @ target.double())


def oracle_weights(bench, state, out):
    """ORACLE, not an achievable method: linear per-sample weights fitted to the reference. A bound at one state."""
    pool, rows, layout = state["pool"], state["rows"], bench.layout
    device = bench.device
    column = lambda name: torch.as_tensor(rows[..., RING_COLUMNS.index(name)].T, device=device)  # noqa: E731
    delta = column("delta")
    done = pool["term"] + pool["trunc"] > 0
    age = np.zeros((POOL_STEPS, STREAMS), dtype=np.float32)
    current = np.zeros(STREAMS, dtype=np.float32)
    for t in range(POOL_STEPS):
        age[t] = current
        current = np.where(done[t], 0.0, current + 1.0)
    x = torch.as_tensor(pool["x"], device=device).reshape(-1, bench.obs_dim)
    native = torch.as_tensor(pool["native"], device=device).reshape(-1, bench.agent.action_dim)
    log_pi = torch.cat([Beta(*beta_concentrations(bench.actor.tape(part_x)["y"]), validate_args=False)
                        .log_prob(part_native).sum(-1)
                        for part_x, part_native in zip(x.split(16384), native.split(16384))
                        ]).reshape(POOL_STEPS, STREAMS)
    state["log_pi"], state["age"] = log_pi.cpu().numpy(), age
    names = ["constant", "delta", "abs_delta", "log_trace_l1", "episode_time", "log_pi", "value"] + [
        f"stream_{i}" for i in range(1, STREAMS)]
    streams = torch.eye(STREAMS, device=device)[:, 1:] - 1.0 / STREAMS  # centred, so they don't span the constant
    train_steps, validation_end = 8192, 12288
    sets = {"constant": [0], "no_stream": list(range(7)), "all": list(range(len(names)))}
    out["oracle_note"] = "ORACLE, not an achievable method: fitted to the reference, which no learner has; one state."
    for label in LABELS:
        net = bench.learner.nets[label]
        continuous = torch.stack((delta, delta.abs(), column(f"l1_{label}").log(),
                                  torch.as_tensor(age, device=device), log_pi, column("value")), -1)
        mean, std = continuous[:train_steps].mean((0, 1)), continuous[:train_steps].std((0, 1)).clamp_min(1e-8)
        features = torch.cat((torch.ones_like(delta)[..., None], (continuous - mean) / std,
                              streams[None].expand(POOL_STEPS, -1, -1)), -1)
        for base_name, base in (("plain", delta), ("applied", delta * column(f"step_{label}"))):
            weights = linear_filter(bench, (features * base[..., None]).reshape(POOL_STEPS, -1), pool).reshape(
                POOL_STEPS, STREAMS, len(names))
            chunks = []
            for chunk in range(POOL_STEPS // 1024):
                span = slice(1024 * chunk, 1024 * (chunk + 1))
                tape = net.tape(torch.as_tensor(pool["x"][span], device=device).reshape(-1, bench.obs_dim))
                cotangent = (actor_cotangent(tape["y"], torch.as_tensor(pool["native"][span], device=device).reshape(
                    -1, bench.agent.action_dim), 0.0, torch.zeros((), device=device))
                    if label == "actor" else torch.ones_like(tape["y"]))
                part = [torch.cat([g.flatten() for g in net.vjp(tape, (), cotangent * weights[span][:, :, k].reshape(-1, 1))])
                        for k in range(len(names))]
                chunks.append(layout.project(label, torch.stack(part)))
            chunks = torch.stack(chunks)  # (16 chunks of 16384 samples, K, D), tangent
            train = chunks[:train_steps // 1024].sum(0)
            validation = chunks[train_steps // 1024:validation_end // 1024].sum(0)
            tests = chunks[validation_end // 1024:]
            scale = train.norm(dim=1, keepdim=True).clamp_min(1e-30)
            targets = {"plain80": state["references"][label, "plain"]}
            if label == "actor":
                targets["ppo95"] = state["ppo95"]
            for target_name, reference in targets.items():
                fit_half, held_half = reference["halves"]
                halves_reliability = math.sqrt(max(reference["self_cosine"], 1e-12))
                key = f"oracle/{label}/{base_name}/to_{target_name}"
                entry = out[key] = {"held_half_cosine_to_signal": halves_reliability}
                for set_name, members in sets.items():
                    choice = None
                    for strength in (1e-6, 1e-4, 1e-2, 1.0):
                        coefficient = ridge_direction(train[members] / scale[members], fit_half, strength)
                        score = float(cosine((coefficient.float() @ (validation[members] / scale[members])), fit_half))
                        if choice is None or score > choice[0]:
                            choice = (score, strength, coefficient.float())
                    _, strength, coefficient = choice
                    apply = lambda block: coefficient @ (block[..., members, :] / scale[members])  # noqa: E731
                    per_slice = cosine(torch.stack([apply(block) for block in tests]), held_half).cpu().numpy()
                    pooled = float(cosine(apply(tests.sum(0)), held_half))
                    entry[set_name] = {
                        "test_16384_16streams": spread(per_slice),
                        "test_16384_16streams_corrected": spread(per_slice / halves_reliability),
                        "test_65536": pooled, "test_65536_corrected": pooled / halves_reliability,
                        "train_in_sample": float(cosine(apply(train), fit_half)), "ridge_strength": strength,
                        "features": [names[i] for i in members], "coefficients": coefficient}
            print(f"[{elapsed():.0f}s] oracle {label}/{base_name} done", flush=True)
    a, b = layout.spans["actor", "plain"]
    trace_sum = torch.as_tensor(state["coarse"][:, 48:, a:b].sum((0, 1)), device=device, dtype=torch.float32)
    filtered = linear_filter(bench, delta, pool)
    forward = policy_gradient(bench, pool, filtered, validation_end, POOL_STEPS, list(range(STREAMS)))
    out["oracle_sanity_constant_vs_trace_sum_cosine"] = float(cosine(
        layout.project("actor", trace_sum[None])[0],
        layout.project("actor", torch.as_tensor(forward, device=device)[None])[0]))


def m2_additions(bench):
    """Addendum: temporal credit, hand-designed aggregation, oracle weighting headroom and per-sample records."""
    state, layout = bench.m2_state, bench.layout
    pool, half_pools, references = state["pool"], state["half_pools"], state["references"]
    fine, coarse, reference_steps = state["fine"], state["coarse"], state["reference_steps"]
    out = results["m2_additions"] = {}

    # Per-stream unit-L2 mean, 16 streams, same transitions; the mean of unnormalized sums equals the sum arm.
    per_slice = {1024: fine, 4096: coarse, 16384: coarse.reshape(STREAMS, 16, 4, -1).sum(2)}
    for length, blocks in per_slice.items():
        for label in LABELS:
            for weight in ("plain", "applied"):
                a, b = layout.spans[label, weight]
                part = blocks[..., a:b].astype(np.float64)
                unit = part / np.maximum(np.linalg.norm(part, axis=-1, keepdims=True), 1e-30)
                reference = references[label, weight]
                out[f"stream_unit_mean/{length}/{label}/{weight}"] = score_against(
                    bench, label, unit.mean(0), reference, reference["correction"])
    save()

    # Temporal credit: lambda 0 forward view, and the applied rule at trace decay zero.
    zero = {label: forward_blocks(bench, pool, half_pools, reference_steps, label, 0.0) for label in LABELS}
    learner = StreamLearner(bench.agent, dataclasses.replace(bench.args, trace_lambda=0.0))
    runner = FrozenRunner(learner, 64)
    fine_zero, coarse_zero, rows_zero = gather_pool(bench, runner, pool)
    del runner
    state["rows_zero"] = rows_zero
    credit = out["temporal_credit"] = {}
    for label in LABELS:
        own, plain = zero[label]["reference"], references[label, "plain"]
        credit[f"reference/{label}/lambda0_self_cosine"] = own["self_cosine"]
        credit[f"reference/{label}/lambda0_vs_plain80"] = signal_cosine(own, plain)
        a, b = layout.spans[label, "applied"]
        for length in (1024, 4096, 16384):
            forward = segments(zero[label]["fine"], zero[label]["coarse"], length)
            applied = segments(fine_zero[..., a:b], coarse_zero[..., a:b], length)
            for arm in ("one", "sixteen"):
                key = f"{length}/{arm}/{label}"
                credit[f"{key}/lambda0_plain_to_own"] = score_against(bench, label, forward[arm], own, own["correction"])
                credit[f"{key}/lambda0_plain_to_plain80"] = score_against(
                    bench, label, forward[arm], plain, plain["correction"])
                credit[f"{key}/lambda0_applied_to_own"] = score_against(bench, label, applied[arm], own, own["correction"])
                credit[f"{key}/lambda0_applied_to_plain80"] = score_against(
                    bench, label, applied[arm], plain, plain["correction"])
                if label == "actor":
                    ppo95 = state["ppo95"]
                    credit[f"{key}/lambda0_plain_to_ppo95"] = score_against(
                        bench, label, forward[arm], ppo95, ppo95["correction"])
    del fine_zero, coarse_zero
    print(f"[{elapsed():.0f}s] temporal credit done", flush=True)
    save()

    try:  # The records below must survive a failure here, and only need log pi and age, computed first.
        oracle_weights(bench, state, out)
    except Exception:
        out["oracle_error"] = traceback.format_exc()
        print(out["oracle_error"], flush=True)
    save()

    # Compact records, (T, 16) unless noted: enough to recompute every per-sample quantity offline.
    columns = {name: state["rows"][..., RING_COLUMNS.index(name)].T for name in
               ("delta", "reward", "value", "step_actor", "step_critic", "l1_actor", "l1_critic")}
    columns.update({f"{name}_lambda0": rows_zero[..., RING_COLUMNS.index(name)].T for name in ("l1_actor", "l1_critic")})
    tangent_halves = {f"reference_{label}_{weight}_half{half}": references[label, weight]["halves"][half].cpu().numpy()
                      for label in LABELS for weight in WEIGHTS for half in range(2)}
    path = OUTPUT.with_name("mechanism_diagnostic_records.npz")
    np.savez_compressed(path, x=pool["x"], native=pool["native"], term=pool["term"].astype(bool),
                        trunc=pool["trunc"].astype(bool), log_pi=state["log_pi"], age=state["age"].astype(np.int16),
                        **columns, **tangent_halves)
    out["records_mib"] = path.stat().st_size / 2 ** 20
    save()


def release_m2(bench):
    bench.m2_state = None


@torch.no_grad()
def policy_kl(y_old, y_new):
    # FP64: single-step KL on held-out states is near FP32's noise floor on this difference of lgammas.
    old = Beta(*beta_concentrations(y_old.double()), validate_args=False)
    new = Beta(*beta_concentrations(y_new.double()), validate_args=False)
    return kl_divergence(old, new).sum(-1).mean()


@torch.no_grad()
def live_stream(bench, runner, seed):
    """One real ObGD stream from the saved state; returns snapshots and per-block accounting."""
    bench.restore()
    runner.rebase()
    states = bench.reference_states
    rng = np.random.default_rng(seed)
    raw, _ = bench.env_one.reset(seed=seed)
    logits = runner.begin(bench.norm_one.normalize(raw))
    flat = lambda: torch.cat([p.flatten() for p in runner.flat]).clone()  # noqa: E731
    snapshots = [flat()]
    accounting, coordinates, probes, rows = [], [], [], []
    probe_block = np.zeros(3)  # single-step KL, mean |dV|, mean dV^2, each summed over this block's probes
    width = len(RING_COLUMNS)
    for t in range(LIVE_STEPS):
        probing = t % PROBE_EVERY == 0
        if probing:
            y_old, v_old = bench.actor.tape(states)["y"], bench.critic.tape(states)["y"]
        native, action = bench.sample_one(logits, rng)
        raw, raw_reward, terms, truncs, infos = bench.env_one.step(action.reshape((1,) + bench.action_shape))
        reward = bench.reward(raw_reward)
        x_next, x_transition = bench.norm_one.normalize_step(raw, terms, truncs, infos)
        runner.stage(x_next[0], x_transition[0], native[0], reward[0], float(terms[0]), float(terms[0] or truncs[0]))
        logits = runner.step()
        if probing:
            change = bench.critic.tape(states)["y"] - v_old
            probe_block += (float(policy_kl(y_old, bench.actor.tape(states)["y"])), float(change.abs().mean()),
                            float(change.square().mean()))
        if (t + 1) % SNAPSHOT_EVERY == 0:
            snapshots.append(flat())
            block, coordinate = runner.read_accounting()
            accounting.append(block)
            coordinates.append(coordinate)
            probes.append(probe_block * PROBE_EVERY)
            probe_block = np.zeros(3)
            rows.append(runner.ring[:, :width].cpu().numpy())
    return (torch.stack(snapshots), np.stack(accounting), np.stack(coordinates), np.stack(probes),
            np.concatenate(rows))


def m1(bench):
    print(f"[{elapsed():.0f}s] M1: capturing the live step", flush=True)
    layout = bench.layout
    runner = LiveRunner(bench.learner, SNAPSHOT_EVERY, layout)
    # Flat parameter index of each unit, in `runner.flat` order: critic blocks, then actor blocks.
    offsets, cursor = {}, 0
    for label in LABELS:
        offsets[label] = cursor
        cursor += layout.sizes[label]
    unit_index = {}
    for label, group in runner.units:
        if group == "total":
            unit_index[label, group] = torch.arange(offsets[label], offsets[label] + layout.sizes[label])
        else:
            unit_index[label, group] = layout.groups[label][group].cpu() + offsets[label]
    states = bench.reference_states
    windows = {256: 1, 1024: 4, 4096: 16, 16384: 64}
    per_repeat = {window: {unit: [] for unit in runner.units} for window in windows}
    function_change = {window: [] for window in windows}
    consecutive = {window: {label: [] for label in LABELS} for window in windows}
    nets, delta_rows = {label: [] for label in LABELS}, []
    for repeat in range(LIVE_REPEATS):
        snapshots, accounting, coordinates, probes, rows = live_stream(bench, runner, SEED + repeat)
        delta_rows.append(rows)
        snapshots_host = snapshots.cpu().numpy()
        # Function values at every snapshot, on the held-out reference states.
        ys, vs = [], []
        with torch.no_grad():
            for snapshot in snapshots:
                cursor = 0
                for parameter in runner.flat:
                    parameter.copy_(snapshot[cursor:cursor + parameter.numel()].reshape(parameter.shape))
                    cursor += parameter.numel()
                ys.append(bench.actor.tape(states)["y"])
                vs.append(bench.critic.tape(states)["y"])
        for window, blocks in windows.items():
            starts = range(0, 64 - blocks + 1, blocks)
            for unit_position, unit in enumerate(runner.units):
                index = unit_index[unit].numpy()
                rows_out = []
                for start in starts:
                    net = snapshots_host[start + blocks, index] - snapshots_host[start, index]
                    block = accounting[start:start + blocks, unit_position]
                    raw_l1, actual_l1, actual_l2, actual_sq = block.sum(0)
                    coordinate = coordinates[start:start + blocks][:, index].sum(0)
                    net_l1, net_l2 = np.abs(net).sum(), float(np.linalg.norm(net))
                    walk_l2 = math.sqrt(actual_sq)
                    walk_l1 = math.sqrt(2.0 / math.pi) * np.sqrt(coordinate).sum()
                    rows_out.append(dict(
                        raw_path_l1=raw_l1, actual_path_l1=actual_l1, path_l2=actual_l2, net_l1=net_l1, net_l2=net_l2,
                        net_over_path_l1=net_l1 / actual_l1, net_over_path_l2=net_l2 / actual_l2,
                        walk_over_path_l1=walk_l1 / actual_l1, walk_over_path_l2=walk_l2 / actual_l2,
                        net_over_walk_l1=net_l1 / walk_l1, net_over_walk_l2=net_l2 / walk_l2))
                per_repeat[window][unit].append({key: float(np.mean([row[key] for row in rows_out]))
                                                 for key in rows_out[0]})
            changes = []
            for start in starts:
                single = probes[start:start + blocks].sum(0)
                change = vs[start + blocks] - vs[start]
                changes.append(dict(net_kl=float(policy_kl(ys[start], ys[start + blocks])), single_kl_sum=single[0],
                                    net_value_abs=float(change.abs().mean()), single_value_abs_sum=single[1],
                                    value_walk=math.sqrt(single[2]), net_value_rms=float(change.square().mean().sqrt())))
            function_change[window].append({key: float(np.mean([row[key] for row in changes])) for key in changes[0]})
            for label in LABELS:
                index = unit_index[label, "total"].numpy()
                moves = [snapshots_host[start + blocks, index] - snapshots_host[start, index] for start in starts]
                consecutive[window][label] += [float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
                                               for a, b in zip(moves, moves[1:])]
        for label in LABELS:
            nets[label].append(snapshots_host[-1, unit_index[label, "total"].numpy()]
                               - snapshots_host[0, unit_index[label, "total"].numpy()])
        print(f"[{elapsed():.0f}s] M1: repeat {repeat} done", flush=True)
    bench.restore()

    out = {"windows": {}, "function_change": {}, "consecutive_window_cosine": {}}
    for window in windows:
        out["windows"][str(window)] = {
            f"{label}/{group}": {key: spread([row[key] for row in rows]) for key in rows[0]}
            for (label, group), rows in per_repeat[window].items()}
        out["function_change"][str(window)] = {key: spread([row[key] for row in function_change[window]])
                                               for key in function_change[window][0]}
        out["function_change"][str(window)]["net_kl_over_single_sum"] = spread(
            [row["net_kl"] / row["single_kl_sum"] for row in function_change[window]])
        out["function_change"][str(window)]["net_value_rms_over_walk"] = spread(
            [row["net_value_rms"] / row["value_walk"] for row in function_change[window]])
        out["consecutive_window_cosine"][str(window)] = {label: spread(values) for label, values in
                                                         consecutive[window].items() if values}
    # Scaling exponents: H = .5 is diffusive, H = 1 is a straight line.
    out["hurst_net_l2"] = {}
    for (label, group) in runner.units:
        points = [np.mean([row["net_l2"] for row in per_repeat[window][label, group]]) for window in windows]
        out["hurst_net_l2"][f"{label}/{group}"] = float(np.polyfit(np.log(list(windows)), np.log(points), 1)[0])
    # Independent streams from one state: does the real 16384-step displacement repeat, and is it the reference?
    out["net16384"] = {}
    for label in LABELS:
        moved = torch.as_tensor(np.stack(nets[label]), device=bench.device, dtype=torch.float32)
        pairs = [float(cosine(moved[i], moved[j])) for i in range(LIVE_REPEATS) for j in range(i + 1, LIVE_REPEATS)]
        entry = {"cosine_between_repeats": spread(pairs)}
        tangent_moved = bench.layout.project(label, moved)
        for weight in WEIGHTS:
            reference = bench.references[label, weight]
            values = cosine(tangent_moved, reference["tangent"]).cpu().numpy()
            entry[f"cosine_to_{weight}_reference"] = spread(values)
            entry[f"cosine_to_{weight}_reference_corrected"] = spread(values / reference["correction"])
        out["net16384"][label] = entry
    results["m1"] = out
    bench.m1_rows = np.concatenate(delta_rows)
    bench.path_l1_actor = float(np.mean([row["raw_path_l1"] for row in per_repeat[16384]["actor", "total"]]))
    bench.net_over_path_actor = float(np.mean([row["net_over_path_l1"] for row in per_repeat[16384]["actor", "total"]]))
    try:
        results["m1"]["control_comparison"] = control_scales()
    except Exception:  # Read from logs only; M3 does not need it, and it can be recomputed offline.
        results["m1"]["control_comparison_error"] = traceback.format_exc()
    del runner
    save()


def nearest(series, step):
    steps, values = series
    return float(values[np.abs(steps - step).argmin()])


def control_scales():
    """The control's realised displacement per rollout from its logged tags, at chosen steps, against S0's."""
    control = load_scalars(CONTROL_RUN)
    s0 = load_scalars(S0_RUN)
    returns_steps, returns = control["charts/episodic_return"]
    trailing = np.convolve(returns, np.ones(20) / 20, mode="valid")
    reaches = returns_steps[19:][np.argmax(trailing >= 1450.0)]
    # Per group: first, second and head of the actor. Sizes follow from the block shapes.
    sizes = {"actor": {"first": 4214, "second": 8256, "head": 792}, "critic": {"first": 4214, "second": 8256, "head": 66}}
    table = {}
    for name, step in (("control_reaches_1450", reaches), ("1M", 1_000_000), ("2M", 2_000_000),
                       ("s0_final_step", 4_933_888), ("end", 7_900_000)):
        learning_rate = nearest(control["charts/learning_rate"], step)
        row = {"step": int(step), "lr": learning_rate, "approx_kl": nearest(control["losses/approx_kl"], step),
               "diag_kl_full": nearest(control["diag_kl/actor_full"], step),
               "actor_preclip_norm": nearest(control["grad/actor_preclip_norm"], step),
               "critic_preclip_norm": nearest(control["grad/critic_preclip_norm"], step)}
        for label, groups in sizes.items():
            total = sum(groups.values())
            row[f"{label}_adam_bound_l1_per_sample"] = learning_rate * total * 10 / 16384
            realised, net_squared = 0.0, 0.0
            for group, size in groups.items():
                ratio = nearest(control[f"diag_adam/{label}_{group}_step_ratio"], step)
                row[f"{label}_{group}_step_ratio"] = ratio
                realised += learning_rate * ratio * size * 10
                net = nearest(control[f"diag_adam/{label}_{group}_net_per_step_lr"], step)
                row[f"{label}_{group}_net_per_step_lr"] = net
                net_squared += (net * 10 * learning_rate) ** 2 * size
            row[f"{label}_realised_path_l1_per_rollout"] = realised
            row[f"{label}_realised_path_l1_per_sample"] = realised / 16384
            row[f"{label}_net_l2_per_rollout"] = math.sqrt(net_squared)
        table[name] = row
    history = {}
    for tag in ("stream/delta_abs_p50", "stream/reward_norm_std", "stream/reward_std"):
        history[tag] = {str(step): nearest(s0[tag], step) for step in (250_000, 1_000_000, 2_000_000, 4_933_888)}
    return {"control": table, "s0_log_history": history}


def m4(bench):
    frozen, live = bench.m2_rows, bench.m1_rows
    delta = frozen["delta"].ravel()
    kappa = {"actor": bench.args.kappa_policy, "critic": bench.args.kappa_value}
    out = {"reward_norm_std": math.sqrt(bench.reward_variance), "reward_norm_mean_of_return": bench.reward_mean,
           "abs_delta_frozen": quantiles(np.abs(delta)), "delta_mean_frozen": float(delta.mean()),
           "frac_abs_delta_above_1_frozen": float((np.abs(delta) > 1).mean()),
           "normalized_reward_frozen": quantiles(frozen["reward"].ravel()),
           "abs_delta_raw_units_p50": float(np.median(np.abs(delta)) * math.sqrt(bench.reward_variance))}
    columns = {name: live[:, RING_COLUMNS.index(name)] for name in
               ("delta", "step_critic", "step_actor", "l1_critic", "l1_actor")}
    live_delta = np.abs(columns["delta"])
    out["abs_delta_live"] = quantiles(live_delta)
    for label in LABELS:
        steps, l1 = columns[f"step_{label}"], columns[f"l1_{label}"]
        unclipped = steps >= bench.args.alpha
        out[f"{label}_unclipped_frac_live"] = float(unclipped.mean())
        applied = live_delta * steps * l1
        out[f"{label}_update_l1_live"] = quantiles(applied)
        algebra = live_delta / (kappa[label] * np.maximum(live_delta, 1.0))
        relevant = ~unclipped & (live_delta > 0)
        out[f"{label}_update_l1_over_algebra"] = quantiles(applied[relevant] / algebra[relevant])
        out[f"{label}_mean_algebra_l1"] = float(algebra.mean())
        trace = frozen[f"l1_{label}"].ravel()
        weight = 1.0 / trace
        out[f"{label}_trace_l1_frozen"] = quantiles(trace)
        # Per-sample reweighting: 1/||z||_1's effective sample fraction, and how it co-varies with |delta|.
        out[f"{label}_reweight_effective_fraction"] = float(weight.sum() ** 2 / (weight ** 2).sum() / weight.size)
        out[f"{label}_corr_abs_delta_trace_l1"] = float(np.corrcoef(np.abs(delta), trace)[0, 1])
    results["m4"] = out
    save()


@torch.no_grad()
def set_actor(bench, direction, l1):
    """Saved weights plus a direction of L1 norm `l1`, retracted as the trainer retracts; None is the saved weights."""
    bench.restore()
    if direction is not None:
        scale, cursor = l1 / float(direction.abs().sum()), 0
        for _, parameter, _ in bench.actor.blocks():
            parameter.add_(scale * direction[cursor:cursor + parameter.numel()].reshape(parameter.shape))
            cursor += parameter.numel()
        bench.actor.retract()


def evaluate_round(bench, seed):
    """Sixteen full episodes under the trainer's stochastic sampling; returned in raw environment units."""
    rng = np.random.default_rng(seed)
    raw, _ = bench.env_many.reset(seed=seed)
    x = bench.norm_many.normalize(raw)
    total = np.zeros(STREAMS)
    for step in range(bench.horizon):
        _, action = bench.act_many(x, rng)
        raw, raw_reward, terms, truncs, infos = bench.env_many.step(action)
        total += raw_reward
        if terms.any() or truncs.any() != (step == bench.horizon - 1) or truncs.all() != (step == bench.horizon - 1):
            raise RuntimeError("episodes must end together at the horizon on this task")
        x, _ = bench.norm_many.normalize_step(raw, terms, truncs, infos)
    return total


def m3(bench):
    net = bench.net_over_path_actor
    path = bench.path_l1_actor
    scales = {"net": net, "sqrt_net": math.sqrt(net), "1": 1.0, "2": 2.0, "4": 4.0}
    device = bench.device
    directions = {name: torch.as_tensor(value, device=device, dtype=torch.float32)
                  for name, value in bench.directions.items()}
    generator = torch.Generator(device=device).manual_seed(SEED)
    # Random control: Gaussian per block, L1 matched per block to the one-stream direction.
    pieces, cursor = [], 0
    for _, parameter, _ in bench.actor.blocks():
        part = directions["one_stream"][cursor:cursor + parameter.numel()]
        noise = torch.randn(part.shape, device=device, generator=generator)
        pieces.append(noise * part.abs().sum() / noise.abs().sum())
        cursor += parameter.numel()
    random_direction = torch.cat(pieces)
    policies = {f"s0_{tag}": (None, 0.0) for tag in "abc"}
    for name, direction in directions.items():
        for tag, scale in scales.items():
            policies[f"{name}/{tag}"] = (direction, scale)
    policies["random/1"] = (random_direction, 1.0)
    policies["random/4"] = (random_direction, 4.0)
    # Four rounds per policy is the floor; below it, scale points go before anything else.
    started = time.perf_counter()
    evaluate_round(bench, SEED * 99999)
    capacity = (DEADLINE_S - elapsed()) / (4 * (time.perf_counter() - started))
    dropped = []
    for tag in ("2", "sqrt_net", "4"):
        if len(policies) <= capacity:
            break
        dropped.append(tag)
        policies = {name: value for name, value in policies.items()
                    if not (name.endswith(f"/{tag}") and not name.startswith("random"))}
    returns = {name: [] for name in policies}
    states = bench.reference_states
    out = results["m3"] = {"actor_path_l1_16384": path, "net_equivalent_scale": net, "scales": scales, "policies": {},
                           "dropped_scales": dropped}
    base_y = bench.actor.tape(states)["y"].detach().clone()
    base_flat = torch.cat([p.flatten() for p in bench.base["actor"]])
    for name, (direction, scale) in policies.items():
        set_actor(bench, direction, scale * path)
        with torch.no_grad():
            moved = torch.cat([p.flatten() for _, p, _ in bench.actor.blocks()]) - base_flat
            out["policies"][name] = {"scale": scale, "displacement_l1": float(moved.abs().sum()),
                                     "displacement_l2": float(moved.norm()),
                                     "kl_from_saved": float(policy_kl(base_y, bench.actor.tape(states)["y"]))}
    round_seconds = None
    for round_index in range(MAX_ROUNDS):
        started = time.perf_counter()
        if round_index and elapsed() + round_seconds > DEADLINE_S:
            break
        for position, (name, (direction, scale)) in enumerate(policies.items()):
            set_actor(bench, direction, scale * path)
            returns[name] += evaluate_round(bench, SEED * 100000 + 1000 * round_index + position).tolist()
        round_seconds = time.perf_counter() - started
        for name, values in returns.items():
            values_array = np.asarray(values)
            out["policies"][name].update(episodes=values_array.size, mean=values_array.mean(),
                                         std=values_array.std(ddof=1),
                                         se=values_array.std(ddof=1) / math.sqrt(values_array.size))
        save()
        print(f"[{elapsed():.0f}s] M3: round {round_index} done, {round_seconds:.1f}s", flush=True)
    bench.restore()
    return out


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    results["environment"] = {
        "torch_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"], "MKL_NUM_THREADS": os.environ["MKL_NUM_THREADS"],
        "device": torch.cuda.get_device_name(0)}
    if torch.get_num_threads() != 1:
        raise RuntimeError("the torch thread cap did not take effect")
    bench = Bench()
    print(f"[{elapsed():.0f}s] setup done", flush=True)
    failures = []
    for name, measure in (("m2", m2), ("m2_additions", m2_additions), ("m1", m1), ("m4", m4), ("m3", m3)):
        try:
            with torch.no_grad():
                measure(bench)
        except Exception:
            failures.append(name)
            results[f"{name}_error"] = traceback.format_exc()
            print(results[f"{name}_error"], flush=True)
            save()
            # M1 and M3 need M2's directions, and M3 needs M1's path; M4 feeds nothing.
            if name not in ("m4", "m2_additions"):
                break
        if name == "m2_additions":
            release_m2(bench)
        print(f"[{elapsed():.0f}s] {name} saved", flush=True)
    status = Path("/proc/self/status").read_text()
    results["environment"]["process_threads_at_end"] = int(status.split("Threads:")[1].split()[0])
    results["environment"]["peak_vram_allocated_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    results["complete"] = not failures
    save()
    bench.env_one.close()
    bench.env_many.close()
    if failures:
        raise SystemExit(f"failed: {failures}")


if __name__ == "__main__":
    main()
