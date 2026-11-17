"""Put the dominant front-foot impact inside the periodic closure map."""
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
from analysis.weight_programming_sol61.periodic_lqr_v1 import TICKS, optimize
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("ladder", type=Path)
    p.add_argument("reserve", type=Path)
    p.add_argument("contact", type=Path)
    args = p.parse_args()
    ladder = json.loads(args.ladder.read_text())
    reserve = json.loads(args.reserve.read_text())
    contact = json.loads(args.contact.read_text())
    if (ladder["reserve_sha256"] != core.sha256(args.reserve)
            or contact["ladder_sha256"] != core.sha256(args.ladder)):
        raise ValueError("Touchdown diagnostic lineage mismatch")
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    if reserve["sha256"] != ckpt.file_sha256:
        raise ValueError("Checkpoint lineage mismatch")
    initial = np.asarray(reserve["programs"]["0.85"]["orbit"]["physics"][0])
    stable = restore_realized(ladder, initial)
    bank = ladder["program"]
    local = {"scale": bank["scale"], **{key: [bank[key][-1]] for key in BANK_KEYS}}
    phases = np.asarray(stable["physics"])
    tape = np.asarray(stable["tape"])
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_touchdown_shoot__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "contact_sha256": core.sha256(args.contact),
              "ladder_sha256": core.sha256(args.ladder), "tensorboard_run": str(run), "attempts": []}
    # The seam follows the front impulse. Bias the objective towards closure:
    # even 0.004 RMS before this impact produced 0.09 RMS immediately after it.
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Candidate index, each one starting at phase one after front touchdown.", 0)
        for i, target in enumerate((13.10, 13.20, 13.40)):
            path, physics, actions, scale, fit = optimize(
                ckpt, phases[1], reserve["source_row"], np.roll(tape, -1, axis=0),
                (target,), action_limit=0.97, max_nfev=55, speed_weight=0.25)
            orbit = {"scale": scale.tolist(), **{
                key: np.roll(value, 1, axis=0).tolist()
                for key, value in (("path", path), ("physics", physics), ("tape", actions))
            }}
            trial = append(local, orbit)
            outcome = branch(trial, phases, np.arange(TICKS), 0.018)
            late = np.asarray(outcome["late_return_per_step"])
            report["attempts"].append(dict(target=target, fit=fit[-1], orbit=orbit, branch=outcome))
            core.write_json(args.output, report)
            writer.add_scalar("diagnostics/late_mean", late.mean(), i)
            writer.add_scalar("diagnostics/late_min", late.min(), i)
            writer.add_scalar("diagnostics/closure_rms", fit[-1]["defect_rms"], i)
            writer.flush()
            print(target, late.tolist(), flush=True)


if __name__ == "__main__":
    main()
