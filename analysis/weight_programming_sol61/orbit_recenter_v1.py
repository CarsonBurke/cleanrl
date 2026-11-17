"""Anchor higher-speed continuation to the realized attracting gait."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_box_feedback_v1 import feedback
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import Ramp, branch
from analysis.weight_programming_sol61.periodic_lqr_v1 import DIM, MOTORS, TICKS, linearize, optimize, shoot
from analysis.weight_space import core

BANK_KEYS = ("path", "tape", "gain", "transition", "gradient")


@torch.no_grad()
def settled(bank, initial):
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 1, backend="native", num_threads=2)
    states, commands, path = [], [], []
    try:
        envs.reset(seed=614680)
        raw = core.restore_states(envs, initial[None])
        actor = Ramp(bank, np.array([0]), 0.028)
        graph = CapturedActor(actor, torch.as_tensor(raw, dtype=torch.float32, device=core.DEVICE))
        actor.phase.zero_()
        actor.stage.zero_()
        actor.ticks.zero_()
        for tick in range(366):
            x = torch.as_tensor(raw, dtype=torch.float32, device=core.DEVICE)
            output = graph(x).cpu().numpy()
            action = output[:, :MOTORS].copy()
            if tick >= 360:
                if output[0, MOTORS] != len(bank["path"]) - 1:
                    raise RuntimeError("Anchor failed to settle on the top stage")
                states.append(core.capture_states(envs, [0])[0])
                commands.append(action[0])
                path.append(raw[0].copy())
            raw, _, term, trunc, _ = envs.step(action)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected recenter boundary")
    finally:
        envs.close()
    return np.asarray(states), np.asarray(commands), np.asarray(path), raw[0]


def append(bank, orbit):
    a, b = linearize(*(np.asarray(orbit[key]) for key in ("physics", "tape", "scale")))
    gain, transition, gradient = feedback(a, b, 0.7)
    stage = dict(path=orbit["path"], tape=orbit["tape"], gain=gain.tolist(),
                 transition=transition.tolist(), gradient=gradient.tolist())
    return {**bank, **{key: [*bank[key], stage[key]] for key in BANK_KEYS}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("ramp", type=Path)
    p.add_argument("reserve", type=Path)
    p.add_argument("bridge", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    ramp = json.loads(args.ramp.read_text())
    reserve = json.loads(args.reserve.read_text())
    bridge = json.loads(args.bridge.read_text())
    if (reserve["sha256"] != ckpt.file_sha256 or ramp["reserve_sha256"] != core.sha256(args.reserve)
            or reserve["bridge_sha256"] != core.sha256(args.bridge)):
        raise ValueError("Recenter lineage mismatch")
    base = reserve["programs"]["0.85"]
    original = ramp["program"]
    initial = np.asarray(base["orbit"]["physics"])
    states, commands, path, end = settled(original, initial[0])
    scale = np.asarray(original["scale"])
    closure = float(np.sqrt(np.square((end - path[0]) / scale).mean()))
    recentered = {"physics": states.tolist(), "path": path.tolist(),
                  "tape": commands.tolist(), "scale": scale.tolist()}
    bank = append(original, recentered)
    _, _, _, _, optimization = optimize(ckpt, states[0], reserve["source_row"],
                                         commands, (12.0, 12.15), action_limit=0.95)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 1, backend="native", num_threads=2)
    try:
        envs.reset(seed=614688)
        for item in optimization:
            point = np.asarray(item["point"])
            tape = point[DIM:].reshape(TICKS, MOTORS)
            _, _, pth, physical = shoot(envs, states[0], point[None, :DIM], scale, tape[None])
            bank = append(bank, {"physics": physical.tolist(), "path": pth[:, 0].tolist(),
                                 "tape": tape.tolist(), "scale": scale.tolist()})
    finally:
        envs.close()
    natural_rows = ramp["natural_rows"]
    natural = np.asarray([bridge["branches"][r]["state"] for r in natural_rows])
    phases = np.r_[np.arange(TICKS), np.asarray(bridge["phases"])[natural_rows]]
    test = np.concatenate((initial, natural))
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_recenter__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "ramp_sha256": core.sha256(args.ramp),
              "reserve_sha256": core.sha256(args.reserve), "bridge_sha256": core.sha256(args.bridge),
              "settled_rms_closure": closure, "recentered": recentered, "optimization": optimization,
              "program": bank, "tensorboard_run": str(run), "arms": {}}
    with SummaryWriter(str(run)) as writer:
        for i, (name, cap) in enumerate((("original", 2), ("recentered", 3),
                                          ("recentered_12", 4), ("recentered_12.15", 5))):
            result = branch(bank, test, phases, 0.028, cap=cap)
            report["arms"][name] = result
            core.write_json(args.output, report)
            writer.add_scalar("diagnostics/late_return_per_step", np.mean(result["late_return_per_step"]), i)
            writer.add_scalar("diagnostics/final_stage", np.mean(result["stage_at_checkpoints"][-1]), i)
            print(name, "late", result["late_return_per_step"],
                  "final stage", result["stage_at_checkpoints"][-1], flush=True)


if __name__ == "__main__":
    main()
