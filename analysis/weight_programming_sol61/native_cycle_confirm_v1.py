"""Confirm a candidate by native settling and exact-phase recurrence."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_free_shoot_v1 import replay
from analysis.weight_programming_sol61.orbit_recenter_v1 import BANK_KEYS, append
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_programming_sol61.orbit_subharmonic_bridge_v1 import recenter
from analysis.weight_space import core


def confirm(candidate, scale):
    physical, path, tape = (np.asarray(candidate[key]) for key in ("physics", "path", "tape"))
    trial = {key: candidate[key] for key in ("physics", "path", "tape")}
    trial["scale"] = np.asarray(scale).tolist()
    trial["tracked"] = replay(physical, path, tape, scale)
    actual, closure, pace = recenter(trial, len(path) * 12)
    record = dict(initial_feedback=trial["tracked"], realized=actual, closure=closure, native_pace=pace)
    record["confirmed"] = False
    if closure < 0.004 and pace > 12:
        bank = {"scale": actual["scale"], **{key: [] for key in BANK_KEYS}}
        bank = append(bank, actual)
        bank = {key: value * 2 if key != "scale" else value for key, value in bank.items()}
        phases = np.arange(len(path))
        hold = branch(bank, np.asarray(actual["physics"]), phases, 0.0, horizon=720)
        record["hold"] = hold
        late = np.asarray(hold["late_return_per_step"])
        record["confirmed"] = bool(np.all(abs(late - pace) < 0.1))
        record["hold_min_pace"] = float(late.min())
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("cycles", type=Path)
    p.add_argument("continuation", type=Path)
    p.add_argument("--candidate-index", type=int)
    p.add_argument("--epsilon", type=float, default=0.0002)
    args = p.parse_args()
    cycles = json.loads(args.cycles.read_text())
    original = json.loads(args.continuation.read_text())
    if cycles["continuation_sha256"] != core.sha256(args.continuation):
        raise ValueError("Native confirmation lineage mismatch")
    candidates = [(i, row) for i, row in enumerate(cycles["trials"]) if row["native_closure"] < 0.008]
    if args.candidate_index is None:
        index, candidate = max(candidates, key=lambda pair: pair[1]["native_pace"])
    else:
        index, candidate = args.candidate_index, cycles["trials"][args.candidate_index]
    scale = next(t["realized"]["scale"] for t in reversed(original["directions"]["up"]) if t["accepted"])
    from analysis.weight_programming_sol61 import periodic_lqr_v1
    periodic_lqr_v1.EPSILON = args.epsilon
    core.configure()
    torch.set_num_threads(1)
    report = confirm(candidate, np.asarray(scale))
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_native_cycle_confirm__1__{int(time.time())}"
    report.update(code_sha256=core.sha256(__file__), cycles_sha256=core.sha256(args.cycles),
                  candidate_index=index, derivative_epsilon=args.epsilon, requested_speed=candidate["target_speed"], tensorboard_run=str(run))
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_scalar("diagnostics/native_settled_pace_1000", report["native_pace"] * 1000, 0)
        writer.add_scalar("diagnostics/closure", report["closure"], 0)
        if "hold" in report:
            for i, pace in enumerate(report["hold"]["late_return_per_step"]):
                writer.add_scalar("diagnostics/all_phase_late_pace_1000", pace * 1000, i)
    print("settled pace", report["native_pace"], "closure", report["closure"],
          "all-phase", report.get("hold_min_pace"), "confirmed", report["confirmed"], flush=True)


if __name__ == "__main__":
    main()
