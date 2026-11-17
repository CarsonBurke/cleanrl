"""Close the native cycle using contact-local derivatives and centered trust coordinates."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_free_shoot_v1 import Shooting, replay
from analysis.weight_programming_sol61.orbit_subharmonic_bridge_v1 import recenter
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("homotopy", type=Path)
    args = p.parse_args()
    previous = json.loads(args.homotopy.read_text())
    seed = previous["design_stages"][-1]
    if seed["solref_seconds"] != 0.02:
        raise ValueError("Native closure requires the final unmodified-contact candidate")
    orbit = seed["orbit"]
    from analysis.weight_programming_sol61 import periodic_lqr_v1
    periodic_lqr_v1.EPSILON = 0.000001
    core.configure()
    torch.set_num_threads(1)
    model = Shooting(orbit, len(orbit["path"]))
    model.shape_prior, model.control_prior, model.speed_weight = 0.00001, 0.00001, 0.05
    try:
        start = time.perf_counter()
        anchor = model.initial.ravel().copy()
        solution = least_squares(
            lambda change, target: model.fun(anchor + change, target), np.zeros_like(anchor),
            jac=lambda change, target: model.jac(anchor + change, target).toarray(),
            bounds=(model.lower.ravel() - anchor, model.upper.ravel() - anchor), args=(20.0,),
            x_scale=0.0001, max_nfev=100, tr_solver="exact",
            ftol=1e-9, xtol=1e-9, gtol=1e-8)
        solution.x += anchor
        defect, reward = model.metrics(solution.x.reshape(model.n, -1))
        physics, path, tape = model.orbit(solution.x)
        elapsed = time.perf_counter() - start
        scale = model.scale.copy()
    finally:
        model.close()
    rms = float(np.sqrt(np.square(defect).mean()))
    native = replay(physics, path, tape, scale)
    trial = dict(physics=physics.tolist(), path=path.tolist(), tape=tape.tolist(), scale=scale.tolist(),
                 tracked=native)
    actual, closure, pace = recenter(trial, len(path) * 12)
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_native_closure_v2__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), homotopy_sha256=core.sha256(args.homotopy),
                  tensorboard_run=str(run), nominal=float(reward.mean()), defect=rms,
                  derivative_epsilon=0.000001, trust_scale=0.0001, elapsed_seconds=elapsed, evaluations=int(solution.nfev), trial=trial,
                  realized=actual, closure=closure, recentered_return=pace)
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_scalar("diagnostics/nominal_pace_1000", reward.mean() * 1000, 0)
        writer.add_scalar("diagnostics/native_settled_pace_1000", pace * 1000, 0)
        writer.add_scalar("diagnostics/closure_rms", rms, 0)
    print("nominal", reward.mean(), "defect", rms, "native", pace,
          "closure", closure, "seconds", elapsed, flush=True)


if __name__ == "__main__":
    main()
