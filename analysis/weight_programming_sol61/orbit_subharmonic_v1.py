"""Try an alternating-impact period twice as long as the grazing gait."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_free_shoot_v1 import Shooting, replay
from analysis.weight_space import core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("ladder", type=Path)
    parser.add_argument("correction", type=Path)
    args = parser.parse_args()
    ladder = json.loads(args.ladder.read_text())
    micro = json.loads(args.correction.read_text())
    if not micro["pre_impact"]:
        raise ValueError("Expected an impact timing correction")
    core.configure()
    torch.set_num_threads(1)
    seed = ladder["steps"][-1]["orbit"]
    doubled = {key: list(seed[key]) * 2 for key in ("physics", "path", "tape")}
    doubled["scale"] = seed["scale"]
    count = len(seed["tape"])
    doubled["tape"][count - 1] = (np.asarray(seed["tape"][-1]) + micro["correction"]).tolist()
    # A half-cycle defect is allowed. Both halves must agree over the full period.
    model = Shooting(doubled, 2 * count)
    model.shape_prior = 0.003
    model.control_prior = 0.009
    model.speed_weight = 0.38
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_subharmonic__1__{int(time.time())}"
    report = dict(ladder_sha256=core.sha256(args.ladder), correction_sha256=core.sha256(args.correction),
                  code_sha256=core.sha256(__file__), tensorboard_run=str(run), trials=[])
    try:
        point = model.initial.ravel()
        with SummaryWriter(str(run)) as writer:
            writer.add_text("protocol/x_axis", "Proposed 12-decision captured-state gait, ordered by target.", 0)
            for i, target in enumerate((13.25, 14.5, 16.0, 20.0)):
                solved = model.solve(point, target)
                point = solved.x
                defects, rewards = model.metrics(point.reshape(model.n, -1))
                rms = float(np.sqrt(np.square(defects).mean()))
                physical, path, action = model.orbit(point)
                symmetry = float(np.sqrt(np.square((path[count:] - path[:count]) / model.scale).mean()))
                tracked = replay(physical, path, action, model.scale)
                late = np.asarray(tracked["late_return_per_step"])
                report["trials"].append(dict(target=target, rms=rms, nominal=float(rewards.mean()),
                                             half_cycle_rms=symmetry, tracked=tracked, physics=physical.tolist(),
                                             path=path.tolist(), tape=action.tolist(), scale=model.scale.tolist()))
                core.write_json(args.output, report)
                writer.add_scalar("diagnostics/nominal", rewards.mean(), i)
                writer.add_scalar("diagnostics/late_mean", late.mean(), i)
                writer.add_scalar("diagnostics/closure_rms", rms, i)
                writer.add_scalar("diagnostics/half_cycle_rms", symmetry, i)
                writer.flush()
                print(target, "closure", rms, "symmetry", symmetry, "late", late.tolist(), flush=True)
                if i >= 1 and late.max() < 12.9:
                    break
    finally:
        model.close()


if __name__ == "__main__":
    main()
