"""Follow feasible native cycles with adaptive speed steps and exact discrete dynamics."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.discrete_inverse_cycle_v1 import DiscreteCycle
from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_free_shoot_v1 import replay
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("continuation", type=Path)
    args = p.parse_args()
    previous = json.loads(args.continuation.read_text())
    orbit = next(row["realized"] for row in reversed(previous["directions"]["up"]) if row["accepted"])
    core.configure()
    torch.set_num_threads(1)
    cycle = DiscreteCycle(orbit)
    point = np.ones(cycle.n * 18 + cycle.steps * 6)
    speed = cycle.speed
    increment = 0.20
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_discrete_inverse_v2__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), continuation_sha256=core.sha256(args.continuation),
                  tensorboard_run=str(run), initial_speed=speed, trials=[])
    try:
        sparsity = cycle.sparsity()
        with SummaryWriter(str(run)) as writer:
            writer.add_text("protocol/x_axis", "Adaptive native-cycle continuation attempt, not training.", 0)
            for i in range(14):
                target = min(20.5, speed + increment)
                before = time.perf_counter()
                solution = least_squares(cycle.residual, point, args=(target,), jac_sparsity=sparsity,
                                         bounds=cycle.bounds(), max_nfev=64, diff_step=2e-6,
                                         ftol=1e-9, xtol=1e-9, gtol=2e-8)
                q, v, action = cycle.unpack(solution.x, target)
                physical, path, closure, pace = cycle.native_cycle(q, v, action)
                fit_rms = float(np.sqrt(np.square(solution.fun[:cycle.n * 18]).mean()))
                accepted = fit_rms < 2e-6 and closure < 0.008
                record = dict(target_speed=target, increment=increment, fit_rms=fit_rms,
                              native_closure=closure, native_pace=pace, accepted=accepted,
                              evaluations=int(solution.nfev), solve_seconds=time.perf_counter() - before,
                              path=path.tolist(), physics=physical.tolist(), tape=action.tolist(),
                              point=solution.x.tolist())
                if accepted:
                    record["feedback"] = replay(physical, path, action, cycle.scale)
                report["trials"].append(record)
                core.write_json(args.output, report)
                writer.add_scalar("diagnostics/native_cycle_pace_1000", pace * 1000, i)
                writer.add_scalar("diagnostics/native_cycle_closure", closure, i)
                writer.add_scalar("diagnostics/fit_rms", fit_rms, i)
                writer.flush()
                print(target, "fit", fit_rms, "closure", closure, "pace", pace,
                      "accepted", accepted, "seconds", record["solve_seconds"], flush=True)
                if accepted:
                    speed, point = target, solution.x
                    increment = min(0.5, increment * 1.35)
                    if target >= 20.5:
                        break
                else:
                    increment *= 0.5
                    if increment < 0.025:
                        break
    finally:
        cycle.close()


if __name__ == "__main__":
    main()
