"""Steer the actual native terminal map with verified absolute actuator derivatives."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.discrete_inverse_transfer_v1 import source_tape
from analysis.weight_programming_sol61.events import ROOT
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
        raise ValueError("Native transfer source mismatch")
    row = int(np.argmin(entries["initial_rms"]))
    initial = np.asarray(entries["states"][row])
    commands, source_end = source_tape(ckpt, initial, row, 24)
    path, scale = np.asarray(entries["bank"]["path"][0]), np.asarray(entries["bank"]["scale"])
    phase = int(np.square((path - source_end) / scale).mean(1).argmin())
    goal = path[phase]
    env = gymnasium.make("HalfCheetah-v4")
    base = env.unwrapped

    def rollout(action, capture=False):
        core.control.set_integration_state(base, initial)
        mujoco.mj_forward(base.model, base.data)
        core.control.set_integration_state(base, initial)
        physics, samples = [], []
        for command in action:
            if capture:
                physics.append(core.control.integration_state(base))
                samples.append(base._get_obs().copy())
            base.data.ctrl[:] = command
            mujoco.mj_step(base.model, base.data, nstep=base.frame_skip)
        return ((base._get_obs() - goal) / scale, core.control.integration_state(base),
                np.asarray(physics), np.asarray(samples))

    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_native_endpoint__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), entries_sha256=core.sha256(args.entries),
                  tensorboard_run=str(run), row=row, phase=phase, iterations=[])
    before = time.perf_counter()
    try:
        with SummaryWriter(str(run)) as writer:
            writer.add_text("protocol/x_axis", "Native endpoint steering iteration, not reset score.", 0)
            error, _, _, _ = rollout(commands)
            for i in range(12):
                columns = []
                for index in range(commands.size):
                    plus, minus = commands.copy(), commands.copy()
                    plus.flat[index] = min(1.0, plus.flat[index] + 1e-6)
                    minus.flat[index] = max(-1.0, minus.flat[index] - 1e-6)
                    up = rollout(plus)[0]
                    down = rollout(minus)[0]
                    columns.append((up - down) / (plus.flat[index] - minus.flat[index]))
                jac = np.stack(columns, axis=1)
                u, singular, vh = np.linalg.svd(jac, full_matrices=False)
                keep = singular > singular[0] * 1e-5
                step = -vh[keep].T @ ((u[:, keep].T @ error) / singular[keep])
                step *= min(1, 0.20 / max(abs(step).max(), 1e-12))
                proposal = commands + step.reshape(commands.shape)
                best = (float(np.linalg.norm(error)), commands, error)
                trials = []
                for fraction in (0.25**step for step in range(10)):
                    action = np.clip(commands + fraction * (proposal - commands), -1, 1)
                    actual = rollout(action)[0]
                    predicted = error + jac @ (action - commands).ravel()
                    norm = float(np.linalg.norm(actual))
                    trials.append(dict(fraction=fraction, actual=norm, predicted=float(np.linalg.norm(predicted))))
                    if norm < best[0]:
                        best = norm, action, actual
                old = float(np.linalg.norm(error))
                norm, commands, error = best
                report["iterations"].append(dict(before=old / np.sqrt(17), after=norm / np.sqrt(17),
                                                 singular_values=singular.tolist(), rank=int(keep.sum()),
                                                 largest_raw_step=float(abs(step).max()), trials=trials))
                core.write_json(args.output, report)
                writer.add_scalar("diagnostics/native_terminal_rms", norm / np.sqrt(17), i)
                writer.flush()
                print(i, "error", old / np.sqrt(17), norm / np.sqrt(17), "rank", keep.sum(), flush=True)
                if norm / np.sqrt(17) < 0.01 or old - norm < 1e-10:
                    break
            error, terminal, physics, samples = rollout(commands, True)
    finally:
        env.close()
    fixed = {key: value if key == "scale" else [value[0], value[0]] for key, value in entries["bank"].items()}
    hold = branch(fixed, terminal[None], np.array([phase]), 0.0, horizon=720)
    report.update(native_terminal_rms=float(np.linalg.norm(error) / np.sqrt(17)),
                  solve_seconds=time.perf_counter() - before, hold=hold,
                  tape=commands.tolist(), physics=physics.tolist(), path=samples.tolist(), terminal=terminal.tolist())
    core.write_json(args.output, report)
    print("terminal RMS", report["native_terminal_rms"], "late", hold["late_return_per_step"], flush=True)


if __name__ == "__main__":
    main()
