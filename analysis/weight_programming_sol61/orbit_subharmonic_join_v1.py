"""Join the two gait branches at nearly equal speed before accelerating."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_contact_boundary_v1 import restore_realized
from analysis.weight_programming_sol61.orbit_recenter_v1 import BANK_KEYS, append
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("continuation", type=Path)
    p.add_argument("bridge", type=Path)
    p.add_argument("ladder", type=Path)
    p.add_argument("reserve", type=Path)
    args = p.parse_args()
    continuation = json.loads(args.continuation.read_text())
    bridge = json.loads(args.bridge.read_text())
    ladder = json.loads(args.ladder.read_text())
    if (continuation["bridge_sha256"] != core.sha256(args.bridge)
            or bridge["ladder_sha256"] != core.sha256(args.ladder)
            or ladder["reserve_sha256"] != core.sha256(args.reserve)):
        raise ValueError("Join lineage mismatch")
    core.configure()
    torch.set_num_threads(1)
    reserve = json.loads(args.reserve.read_text())
    initial = np.asarray(reserve["programs"]["0.85"]["orbit"]["physics"][0])
    origin = restore_realized(ladder, initial)
    stages = [row["realized"] for row in reversed(continuation["directions"]["down"]) if row["accepted"]]
    stages += [bridge["realized"]]
    stages += [row["realized"] for row in continuation["directions"]["up"] if row["accepted"]]
    scale = np.asarray(origin["scale"])
    old = np.asarray(origin["path"] * 2)
    low = np.asarray(stages[0]["path"])
    error = [np.square((old - np.roll(low, k, axis=0)) / scale).mean() for k in range(12)]
    shift = int(np.argmin(error))
    bank = {"scale": origin["scale"], **{key: [ladder["program"][key][-1] * 2] for key in BANK_KEYS}}
    for orbit in stages:
        aligned = {key: np.roll(value, shift, axis=0).tolist() if key != "scale" else value
                   for key, value in orbit.items()}
        bank = append(bank, aligned)
    states = np.asarray(origin["physics"] * 2)
    phases = np.arange(12)
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_subharmonic_join__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), continuation_sha256=core.sha256(args.continuation),
                  ladder_sha256=core.sha256(args.ladder), tensorboard_run=str(run),
                  phase_shift=shift, alignment_rms=float(np.sqrt(error[shift])), bank=bank, trials=[])
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Same-speed gait join and speed-ramp variant.", 0)
        for i, (name, cap, rate) in enumerate((("same_speed", 1, 0.02), ("full", None, 0.028))):
            result = branch(bank, states, phases, rate, cap, horizon=720)
            report["trials"].append(dict(name=name, cap=cap, rate=rate, **result))
            core.write_json(args.output, report)
            late = np.asarray(result["late_return_per_step"])
            writer.add_scalar("diagnostics/late_mean", late.mean(), i)
            writer.add_scalar("diagnostics/late_min", late.min(), i)
            writer.flush()
            print(name, "alignment", report["alignment_rms"], "late", late.tolist(),
                  "stage", result["stage_at_checkpoints"][-1], flush=True)


if __name__ == "__main__":
    main()
