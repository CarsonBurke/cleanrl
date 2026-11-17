"""Pack stage parameters for fewer graph operations, preserving the policy."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference, actor_latency
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_ramp_capture_v1 import RampCapture
from analysis.weight_programming_sol61.orbit_ramp_endpoint_v1 import load_policy
from analysis.weight_space import core

DIM, MOTORS = 17, 6


class PackedRamp(RampCapture):
    def pack(self):
        flat = [getattr(self, f"bank_{name}").flatten(2)
                for name in ("path", "tape", "gain", "transition", "gradient")]
        self.register_buffer("packed", torch.cat(flat, dim=-1))

    def parameters_at(self, phase, lo, fraction):
        data = torch.lerp(self.packed[lo, phase], self.packed[lo + 1, phase], fraction[:, None])
        path, tape, gain, transition, gradient = data.split((DIM, MOTORS, MOTORS * DIM,
                                                            MOTORS * MOTORS, MOTORS * DIM), -1)
        return (path, tape, gain.reshape(-1, MOTORS, DIM).contiguous(),
                transition.reshape(-1, MOTORS, MOTORS).contiguous(),
                gradient.reshape(-1, MOTORS, DIM).contiguous())


def load_packed(path, episodes, *, track_metrics=False, actor_type=PackedRamp):
    policy, saved = load_policy(path, episodes, actor_type=actor_type)
    policy.actor.pack()
    policy.actor.track_metrics = track_metrics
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
    if core.sha256(endpoint["artifact"]) != endpoint["artifact_sha256"]:
        raise ValueError("Artifact hash mismatch")
    n = 3072
    original, saved = load_policy(endpoint["artifact"], n)
    packed, _ = load_packed(endpoint["artifact"], n, track_metrics=True)
    ckpt = core.load_control()
    rng = np.random.default_rng(61)
    phase = np.arange(n) % 6
    stage = rng.uniform(0, 2, n).astype(np.float32)
    lo = stage.astype(int)
    path = saved["bank"]["path"].numpy()
    raw = path[lo, phase] + (stage - lo)[:, None] * (path[lo + 1, phase] - path[lo, phase])
    raw += rng.normal(0, 0.04, raw.shape) * saved["bank"]["scale"].numpy()
    norm = core.FrozenObsNorm(ckpt, n)
    x = torch.as_tensor(np.column_stack((norm(raw), raw.astype(np.float32))), device=core.DEVICE)
    for actor in (original.actor, packed.actor):
        actor.phase.copy_(torch.as_tensor(phase, device=core.DEVICE))
        actor.stage.copy_(torch.as_tensor(stage, device=core.DEVICE))
    expected, actual = original.actor(x), packed.actor(x)
    parity = {"states": n, "active": int(expected[:, 6].sum()),
              "differing": int((expected != actual).any(-1).sum()),
              "max_abs": float((expected - actual).abs().max())}
    print("pointwise", parity, flush=True)
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    original_time, _ = load_policy(endpoint["artifact"], 16)
    original_time.actor.track_metrics = False
    packed_time, _ = load_packed(endpoint["artifact"], 16)
    timings = {}
    sample = torch.zeros((16, 34), device=core.DEVICE)
    for name, actor in (("source", Reference(source, core.beta_mean)), ("original", original_time.actor),
                        ("packed", packed_time.actor)):
        timing = actor_latency(CapturedActor(actor, sample), sample)
        timing["scope"] = "Warmed batch-16 CUDA graph replay including device copy, inactive tracking, metric counters disabled"
        timings[name] = timing
        print(name, timing["wall_us_per_forward"], flush=True)
    policy, _ = load_packed(endpoint["artifact"], endpoint["episodes"], track_metrics=True)
    observed = evaluate(policy.actor, policy, endpoint["episodes"], endpoint["seed"])
    old = endpoint["arms"]["ramp_capture"]["modes"]["mean"]
    difference = observed["return"] - np.asarray(old["returns"])
    replay = {"episodes": len(difference), "differing": int(np.count_nonzero(difference)),
              "return_max_abs": float(np.abs(difference).max()),
              "top_streak_differing": int(np.count_nonzero(
                  policy.actor.top_max.cpu().numpy() - np.asarray(old["longest_top_streak"])))}
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_ramp_packed_diagnostic__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "endpoint_sha256": core.sha256(args.endpoint),
              "pointwise": parity, "replay": replay, "graph_latency": timings, "tensorboard_run": str(run)}
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "One replay parity and cost measurement on a used endpoint.", 0)
        writer.add_scalar("diagnostics/return_differing", replay["differing"], 0)
        for name, timing in timings.items():
            writer.add_scalar(f"runtime/{name}/graph_us", timing["wall_us_per_forward"], 0)
    print(replay, flush=True)


if __name__ == "__main__":
    main()
