"""Measure realized top-stage reward during exact replay of a used endpoint."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_ramp_packed_v1 import load_packed
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    endpoint = json.loads(args.endpoint.read_text())
    if endpoint["sha256"] != ckpt.file_sha256 or core.sha256(endpoint["artifact"]) != endpoint["artifact_sha256"]:
        raise ValueError("Endpoint lineage mismatch")
    n, seed = endpoint["episodes"], endpoint["seed"]
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    reference_rewards = np.empty((1000, n))

    def observe_source(tick, raw, action, reward):
        reference_rewards[tick] = reward

    source = evaluate(Reference(ref, core.beta_mean), ckpt, n, seed, observe=observe_source)
    expected = endpoint["arms"]["source_c8_mean"]["modes"]["mean"]["returns"]
    if not np.array_equal(source["return"], expected):
        raise RuntimeError("Source endpoint did not replay exactly")
    policy, _ = load_packed(endpoint["artifact"], n, track_metrics=True)
    previous = np.zeros(n)
    candidate_top, source_top = np.zeros(n), np.zeros(n)
    count = np.zeros(n, dtype=int)

    def observe_candidate(tick, raw, action, reward):
        current = policy.actor.top_count.cpu().numpy()
        active = current > previous
        count[:] += active
        candidate_top[:] += active * reward
        source_top[:] += active * reference_rewards[tick]
        previous[:] = current

    outcome = evaluate(policy.actor, policy, n, seed, observe=observe_candidate)
    arm = endpoint["arms"]["ramp_capture"]["modes"]["mean"]
    if not np.array_equal(outcome["return"], arm["returns"]) or not np.array_equal(count, arm["top_decisions"]):
        raise RuntimeError("Ramp endpoint did not replay exactly")
    on = count > 0
    tracked = np.asarray(arm["longest_top_streak"]) >= 400
    rows = [{"seed": seed + int(i), "top_decisions": int(count[i]),
             "top_return_per_step": float(candidate_top[i] / count[i]),
             "source_return_at_same_decisions": float(source_top[i] / count[i])}
            for i in np.flatnonzero(on)]
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_ramp_attribution__1__{int(time.time())}"
    result = {"endpoint_sha256": core.sha256(args.endpoint), "code_sha256": core.sha256(__file__),
              "tensorboard_run": str(run), "used_seed": seed, "episodes_with_top": int(on.sum()),
              "episodes_with_400_top": int(tracked.sum()), "top_decisions": int(count.sum()),
              "top_step_weighted_return": float(candidate_top.sum() / count.sum()),
              "source_return_at_top_decisions": float(source_top.sum() / count.sum()),
              "tracked_400_top_return_per_step": float(candidate_top[tracked].sum() / count[tracked].sum()),
              "episodes": rows}
    core.write_json(args.output, result)
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Used endpoint episodes that entered the top orbit stage. Conditional means are descriptive.", 0)
        for i, row in enumerate(rows):
            writer.add_scalar("diagnostics/top_return_per_step", row["top_return_per_step"], i)
            writer.add_scalar("diagnostics/source_same_time_return", row["source_return_at_same_decisions"], i)
            writer.add_scalar("diagnostics/top_decisions", row["top_decisions"], i)
    print({key: val for key, val in result.items() if key != "episodes"}, flush=True)


if __name__ == "__main__":
    main()
