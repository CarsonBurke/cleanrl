"""Enforce acquisition feasibility without trajectory priors or nearly-fixed optimization variables."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.discrete_inverse_transfer_v1 import Transfer, source_tape
from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.compiled import source_snapshot
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("entries", type=Path)
    args = p.parse_args()
    entries = json.loads(args.entries.read_text())
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    if entries["source_sha256"] != ckpt.file_sha256:
        raise ValueError("Transfer source lineage mismatch")
    row = int(np.argmin(entries["initial_rms"]))
    start = np.asarray(entries["states"][row])
    bank = entries["bank"]
    path, scale = np.asarray(bank["path"][0]), np.asarray(bank["scale"])
    steps = 24
    commands, original_end = source_tape(ckpt, start, row, steps)
    distance = np.sqrt(np.square((path - original_end) / scale).mean(1))
    phase = int(distance.argmin())
    final_goal = path[phase]
    transfer = Transfer(dict(physics=[start], tape=commands, scale=scale), original_end)
    point = np.ones((transfer.n + 1) * 18 + steps * 6)
    fraction, increment = 0.0, 0.05
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_discrete_transfer_v3__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), entries_sha256=core.sha256(args.entries),
                  row=row, phase=phase, horizon=steps, source_terminal_rms=float(distance[phase]),
                  source_inverse_error=transfer.source_inverse_error, tensorboard_run=str(run),
                  sources=source_snapshot(), trials=[])
    try:
        if transfer.source_inverse_error > 1e-5:
            raise ValueError("Source inverse reconstruction failed")
        boundary = (transfer.n + 1) * 18
        free = np.ones(len(point), dtype=bool)
        free[:18] = False
        free[transfer.n * 18 + 1:boundary] = False
        physics_rows = transfer.n * 18
        sparsity = transfer.sparsity()[:physics_rows, free]
        lower, upper = transfer.bounds()

        def expand(values):
            full = np.ones(len(point))
            full[free] = values
            return full

        def physical_residual(values):
            return transfer.residual(expand(values))[:physics_rows]
        with SummaryWriter(str(run)) as writer:
            writer.add_text("protocol/x_axis", "Terminal-boundary continuation attempt, not episodic return.", 0)
            for i in range(12):
                target = min(1.0, fraction + increment)
                goal = (1 - target) * original_end + target * final_goal
                transfer.pose[-1, 1:], transfer.velocity[-1] = goal[:8], goal[8:]
                before = time.perf_counter()
                fit = least_squares(physical_residual, point[free], jac_sparsity=sparsity,
                                    bounds=(lower[free], upper[free]), max_nfev=40, diff_step=2e-6,
                                    ftol=1e-10, xtol=1e-10, gtol=1e-9,
                                    tr_options={"atol": 1e-10, "btol": 1e-10, "maxiter": 2000})
                proposed = expand(fit.x)
                q, v, actions = transfer.unpack_transfer(proposed)
                physics, samples, _, pace = transfer.native_cycle(q, v, actions)
                terminal = core.control.integration_state(transfer.base)
                actual = transfer.base._get_obs()
                rms = float(np.sqrt(np.square((actual - goal) / scale).mean()))
                fit_rms = float(np.sqrt(np.square(fit.fun[:transfer.n * 18]).mean()))
                accepted = rms < 0.015 and fit_rms < 0.0001
                record = dict(fraction=target, terminal_rms=rms, fit_rms=fit_rms, accepted=accepted,
                              bridge_pace=pace, solve_seconds=time.perf_counter() - before,
                              terminal=terminal.tolist(), tape=actions.tolist(), physics=physics.tolist(),
                              path=samples.tolist(), point=proposed.tolist())
                if accepted and target >= 1:
                    fixed = {key: value if key == "scale" else [value[0], value[0]] for key, value in bank.items()}
                    record["hold"] = branch(fixed, terminal[None], np.array([phase]), 0.0, horizon=720)
                report["trials"].append(record)
                core.write_json(args.output, report)
                writer.add_scalar("diagnostics/terminal_fraction", target, i)
                writer.add_scalar("diagnostics/native_terminal_rms", rms, i)
                writer.add_scalar("diagnostics/fit_rms", fit_rms, i)
                writer.flush()
                print(target, "fit", fit_rms, "native error", rms, "accepted", accepted,
                      "seconds", record["solve_seconds"], flush=True)
                if accepted:
                    fraction, point = target, proposed
                    increment = min(0.25, increment * 1.4)
                    if target >= 1:
                        print("hold", record["hold"]["late_return_per_step"], flush=True)
                        break
                else:
                    increment *= 0.5
                    if increment < 0.01:
                        break
    finally:
        transfer.close()


if __name__ == "__main__":
    main()
