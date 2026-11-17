"""Compress a measured stable gait before solving its higher-speed native cycle."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_free_shoot_v1 import Shooting, replay, resample
from analysis.weight_programming_sol61.orbit_recenter_v1 import BANK_KEYS, append
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_programming_sol61.orbit_subharmonic_bridge_v1 import recenter
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("continuation", type=Path)
    args = p.parse_args()
    previous = json.loads(args.continuation.read_text())
    current = next(t["realized"] for t in reversed(previous["directions"]["up"]) if t["accepted"])
    core.configure()
    torch.set_num_threads(1)
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_fast_contact_period__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), continuation_sha256=core.sha256(args.continuation),
                  tensorboard_run=str(run), trials=[])
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Physically time-compressed candidate index.", 0)
        for i, (period, target) in enumerate(((10, 16.0), (8, 20.0))):
            path, actions, physical = resample(current, period)
            path[:, 8] *= len(current["path"]) / period
            compressed = dict(path=path, tape=actions, physics=physical, scale=current["scale"])
            model = Shooting(compressed, period)
            model.shape_prior, model.control_prior, model.speed_weight = 0.006, 0.015, 0.38
            try:
                fit = model.solve(model.initial.ravel(), target)
                defect, reward = model.metrics(fit.x.reshape(period, -1))
                physics, path, tape = model.orbit(fit.x)
                scale = model.scale.copy()
            finally:
                model.close()
            tracked = replay(physics, path, tape, scale)
            candidate = dict(path=path.tolist(), physics=physics.tolist(), tape=tape.tolist(),
                             scale=scale.tolist(), tracked=tracked)
            actual, closure, pace = recenter(candidate, period * 12)
            record = dict(period=period, target=target, nominal=float(reward.mean()),
                          defect=float(np.sqrt(np.square(defect).mean())), realized=actual,
                          recentered_return=pace, closure=closure, accepted=False)
            if closure < 0.006 and pace > target - 0.7:
                bank = {"scale": actual["scale"], **{key: [] for key in BANK_KEYS}}
                bank = append(bank, actual)
                bank = {key: value * 2 if key != "scale" else value for key, value in bank.items()}
                hold = branch(bank, np.asarray(actual["physics"]), np.arange(period), 0.0)
                late = np.asarray(hold["late_return_per_step"])
                record.update(hold=hold, accepted=bool(np.all(abs(late - pace) < 0.15)))
            report["trials"].append(record)
            core.write_json(args.output, report)
            writer.add_scalar("diagnostics/settled_return_pace_1000", pace * 1000, i)
            writer.add_scalar("diagnostics/closure", closure, i)
            writer.flush()
            print(period, "nominal", reward.mean(), "actual", pace, "closure", closure,
                  "accepted", record["accepted"], flush=True)
            if not record["accepted"]:
                break
            current = actual


if __name__ == "__main__":
    main()
