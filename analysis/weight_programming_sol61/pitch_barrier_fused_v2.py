"""Fuse the sparse pitch barrier's bounded motor solve into one CUDA kernel."""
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
from analysis.weight_programming_sol61.pitch_barrier_endpoint_v2 import load_policy
from analysis.weight_programming_sol61.pitch_barrier_v2 import Barrier, features, risk
from analysis.weight_programming_sol61.pitch_guard_v1 import collect
from analysis.weight_space import core


@triton.jit
def _solve(base, estimate, needed, active, output, authority: tl.constexpr):
    row = tl.program_id(0)
    lanes = tl.arange(0, 8)
    motors = lanes < 6
    action = tl.load(base + row * 6 + lanes, motors, 0.0)
    enabled = tl.load(active + row)
    if enabled:
        b = tl.load(estimate + row * 7 + 1 + lanes, motors, 0.0)
        request = tl.load(needed + row)
        lower = tl.maximum(-1.0 - action, -authority)
        upper = tl.minimum(1.0 - action, authority)
        lo = 0.0
        hi = 64.0
        for _ in tl.static_range(7):
            dual = (lo + hi) / 2.0
            change = tl.minimum(tl.maximum(-dual * b, lower), upper)
            feasible = tl.sum(-change * b, axis=0) >= request
            hi = tl.where(feasible, dual, hi)
            lo = tl.where(feasible, lo, dual)
        action = action + tl.minimum(tl.maximum(-hi * b, lower), upper)
    tl.store(output + row * 9 + lanes, action, motors)
    tl.store(output + row * 9 + 6, enabled.to(tl.float32))
    tl.store(output + row * 9 + 7, 0.0)
    tl.store(output + row * 9 + 8, 0.0)


class FusedBarrier(Barrier):
    def forward(self, inputs):
        obs, raw = inputs.split(17, -1)
        base = self.source(obs)
        estimate = features(raw) @ self.weights
        current = risk(raw)
        needed = (current + estimate[:, 0] - self.threshold).clamp(0, 0.40)
        active = ((current > self.threshold) & (raw[:, 10] > 0) & (raw[:, 1] > 0.23)
                  & (raw[:, 1] < 1.6) & (raw[:, 8] > 4) & (needed > 0))
        output = torch.empty((len(raw), 9), dtype=torch.float32, device=raw.device)
        _solve[(len(raw),)](base, estimate, needed, active, output, self.authority,
                            num_warps=1, enable_fp_fusion=False)
        return output


def load_fused(path):
    policy, saved = load_policy(path)
    original = policy.actor
    policy.actor = FusedBarrier(original.source, saved["weights"].numpy(),
                                saved["authority"], saved["threshold"]).eval()
    return policy, saved


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    endpoint = json.loads(args.endpoint.read_text())
    original, saved = load_policy(endpoint["artifact"])
    if core.sha256(endpoint["artifact"]) != endpoint["artifact_sha256"]:
        raise ValueError("Endpoint artifact hash mismatch")
    fused, _ = load_fused(endpoint["artifact"])
    ckpt = core.load_control()
    base = core.build_agent(ckpt.model)
    ref = ConcentrationReference(base.actor, 8)
    _, raw, rows = collect(SimpleNamespace(actor=ref, action_low=base.action_low, action_scale=base.action_scale), ckpt)
    rng = np.random.default_rng(61)
    samples = np.tile(raw, (64, 1))
    samples[len(raw):] += rng.normal(0, 0.02, samples[len(raw):].shape)
    samples[len(raw):, 1] += rng.uniform(0.0, 0.55, len(samples) - len(raw))
    norm = core.FrozenObsNorm(ckpt, len(samples), rows=np.tile(rows, 64))
    x = torch.as_tensor(np.column_stack((norm(samples), samples.astype(np.float32))), device=core.DEVICE)
    expected, actual = original.actor(x), fused.actor(x)
    error = float((expected - actual).abs().max())
    differing = int((expected != actual).any(-1).sum())
    active = int(expected[:, 6].sum())
    if active == 0:
        raise RuntimeError("Pointwise parity must exercise active guards")
    print("pointwise parity", len(x), active, differing, error, flush=True)

    sample = x[:16].contiguous()
    source_mean = Reference(ref, core.beta_mean)
    timings = {}
    for name, actor in (("source_c8_mean", source_mean), ("original", original.actor), ("fused", fused.actor)):
        graph = CapturedActor(actor, sample)
        timing = actor_latency(graph, sample)
        timing["scope"] = "CUDA graph replay including device-to-device input copy, batch 16"
        timings[name] = timing
        print(name, timing["wall_us_per_forward"], flush=True)
    rollout = evaluate(fused.actor, fused, endpoint["episodes"], endpoint["seed"])
    expected_return = np.asarray(endpoint["arms"]["pitch_barrier"]["modes"]["mean"]["returns"])
    difference = rollout["return"] - expected_return
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_fused_pitch_diagnostic__1__{int(time.time())}"
    result = {"code_sha256": core.sha256(__file__), "endpoint_sha256": core.sha256(args.endpoint),
              "artifact_sha256": endpoint["artifact_sha256"], "tensorboard_run": str(run),
              "pointwise": {"states": len(x), "active_states": active, "differing": differing, "max_abs": error},
              "replay": {"used_seed": endpoint["seed"], "episodes": endpoint["episodes"],
                         "differing": int(np.count_nonzero(difference)),
                         "return_max_abs": float(np.abs(difference).max())},
              "graph_latency": timings}
    core.write_json(args.output, result)
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "One parity and actor-cost measurement. Full resets replay a used seed block.", 0)
        writer.add_scalar("diagnostics/action_differing_states", differing, 0)
        writer.add_scalar("diagnostics/return_differing_episodes", result["replay"]["differing"], 0)
        for name, timing in timings.items():
            writer.add_scalar(f"runtime/{name}/graph_us", timing["wall_us_per_forward"], 0)
    print(result["replay"], flush=True)


if __name__ == "__main__":
    main()
