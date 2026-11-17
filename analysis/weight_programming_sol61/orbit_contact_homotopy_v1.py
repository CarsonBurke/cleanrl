"""Use softer design contacts to cross grazing modes, then restore native dynamics.

Every intermediate score is a model-design diagnostic. Final feedback is
tested only after rebuilding the original, unmodified HalfCheetah physics.
"""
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
from analysis.weight_programming_sol61.orbit_subharmonic_bridge_v1 import recenter
from analysis.weight_space import core


def soften(model, seconds):
    found = []
    for envs in (model.tiny, model.local):
        for env in envs.envs:
            native = env.unwrapped.model
            original = native.geom_solref[:, 0].copy()
            if not np.all(original > 0):
                raise ValueError("Homotopy requires the positive solref convention")
            native.geom_solref[:, 0] = seconds
            found.append(original.tolist())
    return found[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("continuation", type=Path)
    args = p.parse_args()
    saved = json.loads(args.continuation.read_text())
    current = next(t["realized"] for t in reversed(saved["directions"]["up"]) if t["accepted"])
    core.configure()
    torch.set_num_threads(1)
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_contact_homotopy__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), continuation_sha256=core.sha256(args.continuation),
                  tensorboard_run=str(run), design_stages=[])
    stages = ((0.04, 16.0), (0.04, 20.0), (0.03, 20.0), (0.025, 20.0), (0.02, 20.0))
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Design-stage index. Altered-model scores are not environment evaluation.", 0)
        for i, (seconds, target) in enumerate(stages):
            model = Shooting(current, len(current["path"]))
            original = soften(model, seconds)
            model.shape_prior, model.control_prior, model.speed_weight = 0.004, 0.012, 0.4
            try:
                fit = model.solve(model.initial.ravel(), target)
                defect, reward = model.metrics(fit.x.reshape(model.n, -1))
                physics, path, tape = model.orbit(fit.x)
                scale = model.scale.copy()
            finally:
                model.close()
            current = dict(physics=physics.tolist(), path=path.tolist(), tape=tape.tolist(), scale=scale.tolist())
            rms, nominal = float(np.sqrt(np.square(defect).mean())), float(reward.mean())
            report["design_stages"].append(dict(solref_seconds=seconds, target=target, rms=rms,
                                                nominal=nominal, orbit=current, original_solref=original,
                                                evaluations=fit.nfev))
            core.write_json(args.output, report)
            writer.add_scalar("design_model/nominal_return_per_decision", nominal, i)
            writer.add_scalar("design_model/closure_rms", rms, i)
            writer.flush()
            print("design solref", seconds, "target", target, "reward", nominal, "rms", rms, flush=True)
            if abs(nominal - target) > 1.0 or rms > 0.04:
                break
        # replay/recenter construct new default environments. No modified model
        # instances survive the design loop.
        native = replay(physics, path, tape, scale)
        current["tracked"] = native
        actual, closure, pace = recenter(current, len(path) * 12)
        report["native"] = dict(tracked=native, realized=actual, closure=closure, recentered_return=pace)
        core.write_json(args.output, report)
        writer.add_scalar("native_physics/settled_return_pace_1000", pace * 1000, len(report["design_stages"]))
        print("native pace", pace, "closure", closure, flush=True)


if __name__ == "__main__":
    main()
