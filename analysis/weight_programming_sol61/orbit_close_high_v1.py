"""Close high-return candidates by uninterrupted single shooting and test feedback."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_box_feedback_v1 import feedback, neighborhood_slopes, validate
from analysis.weight_programming_sol61.periodic_lqr_v1 import (
    DIM, STATE_COLUMNS, TICKS, linearize, optimize,
)
from analysis.weight_space import core


def cycle(anchor, commands, scale):
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 1, backend="native", num_threads=2)
    try:
        envs.reset(seed=614992)
        raw = core.restore_states(envs, anchor[None])
        start = raw[0].copy()
        reward = []
        for action in commands:
            raw, value, term, trunc, _ = envs.step(action[None])
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected cycle boundary")
            reward.append(value[0])
        finish = core.capture_states(envs, [0])[0]
    finally:
        envs.close()
    return finish, float(np.mean(reward)), float(np.sqrt(np.square((raw[0] - start) / scale).mean()))


def close(ckpt, row, entry):
    anchor = np.asarray(entry["physics"][0])
    tape = np.asarray(entry["commands"])
    target = entry["target"]
    rounds = []
    for _ in range(2):
        path, physics, tape, scale, result = optimize(
            ckpt, anchor, row, tape, (target,), max_nfev=48, speed_weight=0.42)
        finish, reward, rms = cycle(physics[0], tape, scale)
        rounds.append({"reward": reward, "rms": rms, "solver": result[-1]})
        # Warm-start the next solve with the internal state at the end of the
        # uninterrupted cycle. Time and global translation are free gauges.
        anchor = finish
        anchor[:2] = physics[0, :2]
        anchor[STATE_COLUMNS] = path[0]
    return path, physics, tape, scale, rounds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("free", type=Path)
    p.add_argument("reserve", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    free = json.loads(args.free.read_text())
    reserve = json.loads(args.reserve.read_text())
    if reserve["sha256"] != ckpt.file_sha256 or free["reserve_sha256"] != core.sha256(args.reserve):
        raise ValueError("Shooting lineage mismatch")
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_close_high__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "free_sha256": core.sha256(args.free),
              "reserve_sha256": core.sha256(args.reserve), "tensorboard_run": str(run), "targets": {}}
    entries = [entry for entry in free["periods"][str(TICKS)] if entry["target"] >= 13]
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Each index is an uninterrupted cyclic shooting target and restored-state feedback test.", 0)
        for i, entry in enumerate(entries):
            path, physics, tape, scale, rounds = close(ckpt, reserve["source_row"], entry)
            orbit = {"path": path.tolist(), "physics": physics.tolist(), "tape": tape.tolist(),
                     "scale": scale.tolist()}
            result = {"orbit": orbit, "rounds": rounds}
            writer.add_scalar("diagnostics/continuous_reward", rounds[-1]["reward"], i)
            writer.add_scalar("diagnostics/continuous_rms", rounds[-1]["rms"], i)
            if rounds[-1]["rms"] < 0.035:
                phases = np.tile(np.arange(TICKS), 2)
                starts = physics[phases].copy()
                noise = np.random.default_rng(263).normal(size=(TICKS, DIM))
                starts[TICKS:, STATE_COLUMNS] += 0.012 * noise * scale
                exact = linearize(physics, tape, scale)
                smooth = neighborhood_slopes(physics, tape, scale, 0.025)
                controllers = [feedback(*exact, 0.25), feedback(*smooth, 0.4)]
                names = ["local", "contact_smoothed"]
                values = validate(orbit, controllers, names, starts, phases, projected=True, horizon=180)
                result["returns_per_step"] = values
                result["controllers"] = {name: [v.tolist() for v in ctrl] for name, ctrl in zip(names, controllers)}
                for name, returns in values.items():
                    writer.add_scalar(f"diagnostics/{name}_mean_return", np.mean(returns), i)
            report["targets"][entry["target"]] = result
            core.write_json(args.output, report)
            writer.flush()
            print(entry["target"], [(round(x["reward"], 3), round(x["rms"], 5)) for x in rounds],
                  result.get("returns_per_step"), flush=True)


if __name__ == "__main__":
    main()
