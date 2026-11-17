"""Pair gate/up projections while keeping the frozen source arithmetic order."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import actor_latency
from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import evaluate
from analysis.weight_programming_sol61.orbit_landing_gate_v1 import load_landing
from analysis.weight_programming_sol61.orbit_ramp_packed_v1 import load_packed
from analysis.weight_space import core
from cleanrl.shared.host_actor import situ_glu


class PairedBranch(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.register_buffer("paired_weight", torch.cat((original.gate.weight, original.up.weight)).detach())
        self.down = original.down

    def forward(self, x):
        gate, up = F.linear(x, self.paired_weight).chunk(2, -1)
        return self.down(situ_glu(gate, up))


def pair_source(controller):
    actor = controller.source.actor.actor
    actor.first[0] = PairedBranch(actor.first[0])
    actor.second[0] = PairedBranch(actor.second[0])


def load_paired(path, episodes, *, landing=False, track_metrics=False):
    loader = load_landing if landing else load_packed
    policy, meta = loader(path, episodes, track_metrics=track_metrics)
    pair_source(policy.actor)
    return policy, meta


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    p.add_argument("--landing", action="store_true")
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    endpoint = json.loads(args.endpoint.read_text())
    artifact = endpoint["artifact"]
    if core.sha256(artifact) != endpoint["artifact_sha256"]:
        raise ValueError("Artifact hash mismatch")
    loader = load_landing if args.landing else load_packed
    old, _ = loader(artifact, 16)
    new, _ = load_paired(artifact, 16, landing=args.landing)
    x = torch.randn((4096, 17), generator=torch.Generator(device=core.DEVICE).manual_seed(61),
                    device=core.DEVICE)
    errors = {}
    for width in (16, endpoint["episodes"], 4096):
        before, after = old.actor.source(x[:width]), new.actor.source(x[:width])
        errors[width] = {"different_rows": int((before != after).any(-1).sum()),
                         "max_abs": float((before - after).abs().max())}
    print("source parity", errors, flush=True)
    dummy = torch.zeros((16, 34), device=core.DEVICE)
    timings = {}
    for name, actor in (("packed", old.actor), ("paired", new.actor)):
        graph = CapturedActor(actor, dummy)
        actor.reset()
        timings[name] = actor_latency(graph, dummy)["wall_us_per_forward"]
        del graph
        torch.cuda.empty_cache()
    replay = None
    if not any(item["different_rows"] for item in errors.values()):
        candidate, _ = load_paired(artifact, endpoint["episodes"], landing=args.landing, track_metrics=True)
        result = evaluate(candidate.actor, candidate, endpoint["episodes"], endpoint["seed"])
        expected = endpoint["arms"]["landing" if args.landing else "ramp_capture"]["modes"]["mean"]
        difference = result["return"] - np.asarray(expected["returns"])
        top_key = "longest_top" if args.landing else "longest_top_streak"
        replay = {"differing": int(np.count_nonzero(difference)), "max_abs": float(np.abs(difference).max()),
                  "top_streak_differing": int(np.count_nonzero(
                      candidate.actor.top_max.cpu().numpy() - expected[top_key]))}
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_source_pair__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "endpoint_sha256": core.sha256(args.endpoint),
              "source_pointwise": errors, "batch16_graph_us_inactive": timings, "replay": replay,
              "tensorboard_run": str(run)}
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        for name, value in timings.items():
            writer.add_scalar(f"runtime/{name}/graph_us", value, 0)
        for width, value in errors.items():
            writer.add_scalar(f"diagnostics/batch{width}_different_rows", value["different_rows"], 0)
    print("timings", timings, "replay", replay, flush=True)


if __name__ == "__main__":
    main()
