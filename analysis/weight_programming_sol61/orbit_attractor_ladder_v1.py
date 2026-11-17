"""Advance realized, stable orbits through small speed increments."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_recenter_v1 import BANK_KEYS, append, settled
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_programming_sol61.periodic_lqr_v1 import TICKS, optimize
from analysis.weight_space import core

TARGETS = (12.40, 12.65, 12.90, 13.20, 13.60, 14.0, 14.5, 15.0, 16.0, 17.5, 20.0)


def realized(bank, initial):
    physics, action, path, end = settled(bank, initial)
    scale = np.asarray(bank["scale"])
    rms = float(np.sqrt(np.square((end - path[0]) / scale).mean()))
    orbit = {"physics": physics.tolist(), "tape": action.tolist(),
             "path": path.tolist(), "scale": scale.tolist()}
    return orbit, rms


def add_last(bank, local):
    return {**bank, **{key: [*bank[key], local[key][-1]] for key in BANK_KEYS}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("recenter", type=Path)
    p.add_argument("reserve", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    recenter = json.loads(args.recenter.read_text())
    reserve = json.loads(args.reserve.read_text())
    if reserve["sha256"] != ckpt.file_sha256 or recenter["reserve_sha256"] != core.sha256(args.reserve):
        raise ValueError("Attractor lineage mismatch")
    full_bank = recenter["program"]
    initial = np.asarray(reserve["programs"]["0.85"]["orbit"]["physics"][0])
    current, rms = realized(full_bank, initial)
    row = reserve["source_row"]
    full_bank = append(full_bank, current)
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_attractor_ladder__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "reserve_sha256": core.sha256(args.reserve),
              "recenter_sha256": core.sha256(args.recenter), "tensorboard_run": str(run),
              "initial_realized_closure": rms, "steps": [], "program": full_bank}
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Each point is a proposed continuation from a verified local attractor.", 0)
        for i, target in enumerate(TARGETS):
            physics, tape = (np.asarray(current[k]) for k in ("physics", "tape"))
            path, shot_states, commands, scale, fit = optimize(
                ckpt, physics[0], row, tape, (target,), action_limit=0.97, max_nfev=40, speed_weight=0.6)
            next_orbit = {"path": path.tolist(), "physics": shot_states.tolist(),
                          "tape": commands.tolist(), "scale": scale.tolist()}
            local = {"scale": current["scale"], **{key: [full_bank[key][-1]] for key in BANK_KEYS}}
            local = append(local, next_orbit)
            result = branch(local, physics, np.arange(TICKS), 0.018)
            late = np.asarray(result["late_return_per_step"])
            final_stage = np.asarray(result["stage_at_checkpoints"][-1])
            accepted = bool(np.min(late) >= target - 0.18 and np.all(final_stage >= 1))
            record = {"target": target, "solver": fit[-1], "branch": result, "accepted": accepted,
                      "orbit": next_orbit}
            if accepted:
                current, rms = realized(local, physics[0])
                full_bank = add_last(full_bank, local)
                full_bank = append(full_bank, current)
                record["realized_closure"] = rms
            report["steps"].append(record)
            report["program"] = full_bank
            core.write_json(args.output, report)
            writer.add_scalar("diagnostics/late_return", late.mean(), i)
            writer.add_scalar("diagnostics/late_min", late.min(), i)
            writer.add_scalar("diagnostics/target", target, i)
            writer.flush()
            print(target, "late", late.tolist(), "accepted", accepted, flush=True)
            if not accepted:
                break


if __name__ == "__main__":
    main()
