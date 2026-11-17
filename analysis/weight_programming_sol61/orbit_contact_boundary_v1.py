"""Trace native integration substeps on both sides of the speed boundary."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_attractor_ladder_v1 import realized
from analysis.weight_space import core


def trace(base, orbit, cycles):
    model, data = base.model, base.data
    ground = model.geom("floor").id
    core.control.set_integration_state(base, np.asarray(orbit["physics"][0]))
    mujoco.mj_forward(model, data)
    core.control.set_integration_state(base, np.asarray(orbit["physics"][0]))
    rows = []
    scale = np.asarray(orbit["scale"])
    for cycle in range(cycles):
        for phase, command in enumerate(orbit["tape"]):
            raw = base._get_obs()
            error = float(np.linalg.norm((raw - orbit["path"][phase]) / scale) / np.sqrt(len(scale)))
            start_x = data.qpos[0]
            data.ctrl[:] = command
            impulses = {}
            contact_ticks = {}
            substeps = []
            for _ in range(base.frame_skip):
                mujoco.mj_step(model, data)
                touched = set()
                for i, contact in enumerate(data.contact):
                    geoms = (contact.geom1, contact.geom2)
                    if ground not in geoms:
                        continue
                    other = geoms[1] if geoms[0] == ground else geoms[0]
                    name = model.geom(int(other)).name
                    force = np.zeros(6)
                    mujoco.mj_contactForce(model, data, i, force)
                    if force[0] <= 0:
                        continue
                    sign = 1 if geoms[0] == ground else -1
                    impulse = sign * (contact.frame.reshape(3, 3).T @ force[:3]) * model.opt.timestep
                    impulses.setdefault(name, np.zeros(3))[:] += impulse
                    touched.add(name)
                for name in touched:
                    contact_ticks[name] = contact_ticks.get(name, 0) + 1
                substeps.append(sorted(touched))
            reward = (data.qpos[0] - start_x) / base.dt - 0.1 * np.square(command).sum()
            rows.append(dict(cycle=cycle, phase=phase, rms=error, reward=float(reward),
                             height=float(raw[0]), pitch=float(raw[1]), speed=float(raw[8]),
                             impulses={key: value.tolist() for key, value in impulses.items()},
                             contact_ticks=contact_ticks, substeps=substeps))
    return rows


def restore_realized(ladder, initial):
    bank = ladder["program"]
    first_realized = len(bank["path"]) - 1 - 2 * sum(x["accepted"] for x in ladder["steps"])
    prefix = {key: value[:first_realized] if key != "scale" else value for key, value in bank.items()}
    stable, _ = realized(prefix, initial)
    for i in range(first_realized, len(bank["path"]) - 1, 2):
        local = {key: value[i:i + 2] if key != "scale" else value for key, value in bank.items()}
        stable, _ = realized(local, np.asarray(stable["physics"][0]))
    if not np.array_equal(stable["path"], bank["path"][-1]):
        raise RuntimeError("Failed to reproduce stored settled gait")
    return stable


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("ladder", type=Path)
    p.add_argument("reserve", type=Path)
    args = p.parse_args()
    ladder = json.loads(args.ladder.read_text())
    if [x["accepted"] for x in ladder["steps"][-2:]] != [True, False]:
        raise ValueError("Expected an accepted and rejected continuation")
    if ladder["reserve_sha256"] != core.sha256(args.reserve):
        raise ValueError("Reserve lineage mismatch")
    reserve = json.loads(args.reserve.read_text())
    initial = np.asarray(reserve["programs"]["0.85"]["orbit"]["physics"][0])
    core.configure()
    stable = restore_realized(ladder, initial)
    env = gymnasium.make("HalfCheetah-v4")
    try:
        env.reset(seed=615616)
        results = {"stable": trace(env.unwrapped, stable, 4),
                   "boundary": trace(env.unwrapped, ladder["steps"][-1]["orbit"], 4)}
    finally:
        env.close()
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_contact_boundary__1__{int(time.time())}"
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Decision index in uninterrupted open-loop orbit trace.", 0)
        for name, rows in results.items():
            for i, row in enumerate(rows):
                for key in ("rms", "reward", "height", "pitch", "speed"):
                    writer.add_scalar(f"diagnostics/{name}/{key}", row[key], i)
                writer.add_scalar(f"diagnostics/{name}/forward_contact_impulse",
                                  sum(v[0] for v in row["impulses"].values()), i)
    core.write_json(args.output, {"code_sha256": core.sha256(__file__),
                                  "ladder_sha256": core.sha256(args.ladder),
                                  "tensorboard_run": str(run), "traces": results})


if __name__ == "__main__":
    main()
