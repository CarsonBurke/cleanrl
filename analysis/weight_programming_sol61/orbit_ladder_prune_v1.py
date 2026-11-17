"""Remove redundant attractor waypoints and verify the uninterrupted ramp."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_recenter_v1 import BANK_KEYS
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("ladder", type=Path)
    p.add_argument("reserve", type=Path)
    p.add_argument("bridge", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ladder = json.loads(args.ladder.read_text())
    reserve = json.loads(args.reserve.read_text())
    bridge = json.loads(args.bridge.read_text())
    if (ladder["reserve_sha256"] != core.sha256(args.reserve)
            or reserve["bridge_sha256"] != core.sha256(args.bridge)):
        raise ValueError("Prune lineage mismatch")
    full = ladder["program"]
    indices = [0, 1, 2, 3, 4, 5, *range(8, len(full["path"]), 2)]
    bank = {"scale": full["scale"], **{key: [full[key][i] for i in indices] for key in BANK_KEYS}}
    orbit = reserve["programs"]["0.85"]
    natural = np.asarray([entry["state"] for entry in bridge["branches"]])
    chosen = np.flatnonzero(np.asarray(orbit["return_per_step"]["local_exact"][orbit["synthetic_count"]:]) > 11)
    states = np.concatenate((np.asarray(orbit["orbit"]["physics"]), natural[chosen]))
    phases = np.r_[np.arange(6), np.asarray(bridge["phases"])[chosen]]
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_ladder_prune__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "ladder_sha256": core.sha256(args.ladder),
              "reserve_sha256": core.sha256(args.reserve), "bridge_sha256": core.sha256(args.bridge),
              "tensorboard_run": str(run), "indices": indices, "program": bank, "arms": {}}
    with SummaryWriter(str(run)) as writer:
        for i, (name, selected) in enumerate((("full", full), ("pruned", bank))):
            result = branch(selected, states, phases, 0.028, horizon=600)
            report["arms"][name] = result
            core.write_json(args.output, report)
            late = result["late_return_per_step"]
            writer.add_scalar("diagnostics/late_reward", np.mean(late), i)
            writer.add_scalar("diagnostics/late_min", np.min(late), i)
            print(name, "late", late, "stage", result["stage_at_checkpoints"][-1], flush=True)


if __name__ == "__main__":
    main()
