"""Continue the measured twelve-decision gait on its own contact branch."""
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
from analysis.weight_programming_sol61.orbit_recenter_v1 import BANK_KEYS, append
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_programming_sol61.orbit_subharmonic_bridge_v1 import recenter
from analysis.weight_space import core


def continuation(current, target):
    steps = len(current["path"])
    model = Shooting(current, steps)
    model.shape_prior = 0.012
    model.control_prior = 0.022
    model.speed_weight = 0.3
    try:
        fit = model.solve(model.initial.ravel(), target)
        defect, reward = model.metrics(fit.x.reshape(steps, -1))
        physics, path, action = model.orbit(fit.x)
    finally:
        model.close()
    tracker = replay(physics, path, action, model.scale)
    trial = dict(target=target, nominal=float(np.mean(reward)), defect=float(np.linalg.norm(defect) / np.sqrt(defect.size)),
                 physics=physics.tolist(), path=path.tolist(), tape=action.tolist(), scale=model.scale.tolist(),
                 tracked=tracker)
    realized, closure, actual = recenter(trial, 144)
    midpoint = len(realized["path"]) // 2
    realized_path = np.asarray(realized["path"])
    asymmetry = float(np.sqrt(np.square(
        (realized_path[midpoint:] - realized_path[:midpoint]) / np.asarray(realized["scale"])).mean()))
    trial.update(realized=realized, closure=closure, recentered_return=actual, half_cycle_rms=asymmetry)
    if closure < 0.004 and abs(actual - target) < 0.25:
        bank = {"scale": realized["scale"], **{key: [] for key in BANK_KEYS}}
        bank = append(bank, realized)
        bank = {key: value * 2 if key != "scale" else value for key, value in bank.items()}
        phases = np.arange(steps)
        hold = branch(bank, np.asarray(realized["physics"]), phases, 0.0)
        trial["hold"] = hold
        late = np.asarray(hold["late_return_per_step"])
        trial["accepted"] = bool(np.all(np.abs(late - actual) < 0.12))
    else:
        trial["accepted"] = False
    return trial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("bridge", type=Path)
    args = p.parse_args()
    bridge = json.loads(args.bridge.read_text())
    core.configure()
    torch.set_num_threads(1)
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_subharmonic_continuation__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), bridge_sha256=core.sha256(args.bridge),
                  tensorboard_run=str(run), directions={})
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Continuation attempt index within each direction.", 0)
        for name, targets in (("down", (13.65, 13.3, 12.9)), ("up", (14.3, 14.65, 15.05))):
            current = bridge["realized"]
            trials = report["directions"][name] = []
            for i, target in enumerate(targets):
                trial = continuation(current, target)
                trials.append(trial)
                core.write_json(args.output, report)
                writer.add_scalar(f"diagnostics/{name}/recentered_return", trial["recentered_return"], i)
                writer.add_scalar(f"diagnostics/{name}/closure", trial["closure"], i)
                writer.flush()
                print(name, target, "actual", trial["recentered_return"],
                      "closure", trial["closure"], "accepted", trial["accepted"], flush=True)
                if not trial["accepted"]:
                    break
                current = trial["realized"]


if __name__ == "__main__":
    main()
