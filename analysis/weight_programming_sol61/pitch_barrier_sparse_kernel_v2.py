"""Benchmark a fully fused sparse guard with bit-exact promotion criteria."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import triton
import triton.language as tl
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference, actor_latency
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.pitch_barrier_fused_v2 import load_fused
from analysis.weight_programming_sol61.pitch_barrier_v2 import Barrier
from analysis.weight_programming_sol61.pitch_guard_v1 import collect
from analysis.weight_space import core


@triton.jit
def _row(base, inputs, weights, output, threshold: tl.constexpr, authority: tl.constexpr):
    row = tl.program_id(0)
    lanes = tl.arange(0, 8)
    valid = lanes < 6
    raw = inputs + row * 34 + 17
    action = tl.load(base + row * 6 + lanes, valid, 0.0)
    theta = tl.load(raw + 1)
    omega = tl.load(raw + 10)
    speed = tl.load(raw + 8)
    risk = theta + 0.10 * omega
    gate = (risk > threshold) & (omega > 0) & (theta > 0.23) & (theta < 1.6) & (speed > 4)
    active = False
    if gate:
        estimate = tl.full((8,), 0.0, tl.float32)
        for k in tl.static_range(9):
            if k == 0:
                x = 1.0
            elif k == 1:
                x = tl.load(raw) * 4.0
            elif k == 2:
                x = theta * 2.0
            elif k == 3:
                x = omega / 6.0
            elif k == 4:
                x = tl.load(raw + 2)
            elif k == 5:
                x = tl.load(raw + 5)
            elif k == 6:
                x = tl.load(raw + 11) / 15.0
            elif k == 7:
                x = tl.load(raw + 14) / 15.0
            else:
                x = (speed - 9.0) / 3.0
            x = tl.minimum(tl.maximum(x, -2.0), 2.0)
            weight = tl.load(weights + 7 * k + lanes, lanes < 7, 0.0)
            estimate = tl.fma(x, weight, estimate)
        intercept = tl.sum(tl.where(lanes == 0, estimate, 0.0), 0)
        needed = tl.minimum(tl.maximum(risk + intercept - threshold, 0.0), 0.40)
        active = needed > 0.0
        if active:
            b = tl.gather(estimate, tl.minimum(lanes + 1, 7), 0)
            b = tl.where(valid, b, 0.0)
            lower = tl.maximum(-1.0 - action, -authority)
            upper = tl.minimum(1.0 - action, authority)
            lo = 0.0
            hi = 64.0
            for _ in tl.static_range(7):
                dual = (lo + hi) / 2.0
                change = tl.minimum(tl.maximum(-dual * b, lower), upper)
                feasible = tl.sum(-change * b, 0) >= needed
                hi = tl.where(feasible, dual, hi)
                lo = tl.where(feasible, lo, dual)
            action = action + tl.minimum(tl.maximum(-hi * b, lower), upper)
    tl.store(output + row * 9 + lanes, action, valid)
    tl.store(output + row * 9 + 6, active.to(tl.float32))
    tl.store(output + row * 9 + 7, 0.0)
    tl.store(output + row * 9 + 8, 0.0)


class SparseKernel(Barrier):
    def forward(self, inputs):
        base = self.source(inputs[:, :17])
        out = torch.empty((len(inputs), 9), device=inputs.device, dtype=torch.float32)
        _row[(len(inputs),)](base, inputs.contiguous(), self.weights, out, self.threshold, self.authority,
                            num_warps=1, enable_fp_fusion=False)
        return out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    endpoint = json.loads(args.endpoint.read_text())
    policy, saved = load_fused(endpoint["artifact"])
    candidate = SparseKernel(policy.actor.source, saved["weights"].numpy(),
                             saved["authority"], saved["threshold"]).eval()
    ckpt = core.load_control()
    base = core.build_agent(ckpt.model)
    ref = ConcentrationReference(base.actor, 8)
    _, raw, rows = collect(SimpleNamespace(actor=ref, action_low=base.action_low, action_scale=base.action_scale), ckpt)
    rng = np.random.default_rng(61)
    samples = np.tile(raw, (64, 1))
    samples[len(raw):] += rng.normal(0, 0.02, samples[len(raw):].shape)
    samples[len(raw):, 1] += rng.uniform(0.0, 0.55, len(samples) - len(raw))
    norm = core.FrozenObsNorm(ckpt, len(samples), rows=np.tile(rows, 64))
    inputs = torch.as_tensor(np.column_stack((norm(samples), samples.astype(np.float32))), device=core.DEVICE)
    expected, actual = policy.actor(inputs), candidate(inputs)
    pointwise = {"states": len(inputs), "active_states": int(expected[:, 6].sum()),
                 "differing": int((expected != actual).any(-1).sum()),
                 "max_abs": float((expected - actual).abs().max())}
    print("pointwise", pointwise, flush=True)
    timings = {}
    sample = inputs[:16].contiguous()
    for name, actor in (("source", Reference(ref, core.beta_mean)), ("fused", policy.actor), ("sparse", candidate)):
        timing = actor_latency(CapturedActor(actor, sample), sample)
        timing["scope"] = "CUDA graph replay with input copy, batch 16, mostly inactive states"
        timings[name] = timing
        print(name, timing["wall_us_per_forward"], flush=True)
    result = evaluate(candidate, policy, endpoint["episodes"], endpoint["seed"])
    delta = result["return"] - np.asarray(endpoint["arms"]["pitch_barrier"]["modes"]["mean"]["returns"])
    replay = {"episodes": len(delta), "differing": int(np.count_nonzero(delta)),
              "return_max_abs": float(np.abs(delta).max())}
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_sparse_kernel_diagnostic__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "endpoint_sha256": core.sha256(args.endpoint),
              "pointwise": pointwise, "graph_latency": timings, "replay": replay,
              "tensorboard_run": str(run)}
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Actor cost and parity on a used endpoint block.", 0)
        writer.add_scalar("diagnostics/action_differing_states", pointwise["differing"], 0)
        writer.add_scalar("diagnostics/return_differing_episodes", replay["differing"], 0)
        for name, timing in timings.items():
            writer.add_scalar(f"runtime/{name}/graph_us", timing["wall_us_per_forward"], 0)
    print(replay, flush=True)


if __name__ == "__main__":
    main()
