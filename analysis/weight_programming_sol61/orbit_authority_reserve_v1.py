"""Design periodic motion with actuator reserve and measure its attraction."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.orbit_box_feedback_v1 import feedback, neighborhood_slopes, validate
from analysis.weight_programming_sol61.periodic_lqr_v1 import DIM, STATE_COLUMNS, TICKS, linearize, optimize
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("bridge", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    capture = json.loads(args.capture.read_text())
    bridge = json.loads(args.bridge.read_text())
    if any(report["sha256"] != ckpt.file_sha256 for report in (capture, bridge)):
        raise ValueError("Checkpoint mismatch")
    if bridge["capture_sha256"] != core.sha256(args.capture):
        raise ValueError("Natural states have different orbit lineage")
    natural = np.asarray([branch["state"] for branch in bridge["branches"]])
    row = int(np.argmin(bridge["source_orbit_rms"]))
    initial = capture["orbits"]["11.0"]
    nominal = np.roll(np.asarray(initial["tape"]), -bridge["phases"][row], axis=0)
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_orbit_reserve_diagnostic__1__{int(time.time())}"
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "code_sha256": core.sha256(__file__),
              "capture_sha256": core.sha256(args.capture), "bridge_sha256": core.sha256(args.bridge),
              "tensorboard_run": str(run), "source_natural": bridge["source_branch_return_per_step"],
              "source_row": row, "programs": {}}
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Each index is an actuator-reserve orbit and feedback design.", 0)
        for i, (limit, targets) in enumerate(((0.85, (10.7, 11.3)), (0.72, (10.4, 10.9)))):
            path, physics, commands, scale, history = optimize(
                ckpt, natural[row], row, nominal, targets, action_limit=limit)
            orbit = {"path": path.tolist(), "physics": physics.tolist(),
                     "tape": commands.tolist(), "scale": scale.tolist()}
            phases = np.tile(np.arange(TICKS), 3)
            starts = physics[phases].copy()
            noise = np.random.default_rng(263).normal(size=(len(starts), DIM))
            noise *= np.repeat([0.0, 0.025, 0.075], TICKS)[:, None]
            starts[:, STATE_COLUMNS] += noise * scale
            natural_phase = np.square((natural[:, None, STATE_COLUMNS] - path) / scale).mean(-1).argmin(1)
            combined = np.concatenate((starts, natural))
            phase = np.r_[phases, natural_phase]
            slopes = (linearize(physics, commands, scale),
                      neighborhood_slopes(physics, commands, scale, 0.05))
            controllers = [feedback(a, b, 0.7) for a, b in slopes]
            labels = ["local_exact", "contact_smoothed"]
            returns = validate(orbit, controllers, labels, combined, phase, projected=True)
            report["programs"][limit] = {"orbit": orbit, "optimization": history,
                                         "controllers": {name: [x.tolist() for x in ctrl]
                                                         for name, ctrl in zip(labels, controllers)},
                                         "synthetic_count": len(starts), "return_per_step": returns}
            core.write_json(args.output, report)
            for name, data in returns.items():
                near, real = np.asarray(data[:len(starts)]), np.asarray(data[len(starts):])
                print(limit, name, "near", near.mean(), "natural", real.mean(), flush=True)
                writer.add_scalar(f"diagnostics/{name}/near_mean", near.mean(), i)
                writer.add_scalar(f"diagnostics/{name}/natural_mean", real.mean(), i)
            writer.flush()


if __name__ == "__main__":
    main()
