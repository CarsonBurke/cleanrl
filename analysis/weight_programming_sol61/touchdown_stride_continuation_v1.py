"""Check whether small native stride corrections can connect the two speed branches."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np

FIELDS = ("qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied",
          "xfrc_applied", "mocap_pos", "mocap_quat", "userdata", "plugin_state", "eq_active")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ladder", type=Path)
    p.add_argument("bridge", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    ladder = json.loads(args.ladder.read_text())
    origin = next(row["orbit"] for row in reversed(ladder["steps"]) if row["accepted"])
    bridge = json.loads(args.bridge.read_text())
    destination = bridge["realized"]
    scale = np.asarray(destination["scale"])
    target_path = np.asarray(destination["path"])
    origin_tape = np.asarray(origin["tape"])
    final_tape = np.asarray(destination["tape"])
    origin_path = np.asarray(ladder["program"]["path"][-1])
    env = gymnasium.make("HalfCheetah-v4")
    base = env.unwrapped
    model, data = base.model, base.data
    fields = [getattr(data, name) for name in FIELDS if hasattr(data, name)]
    offsets = np.cumsum([1, *(field.size for field in fields)])
    if len(origin["physics"][0]) != offsets[-1]:
        raise ValueError("Unexpected native integration state")

    def restore(state):
        data.time = state[0]
        for i, field in enumerate(fields):
            field[:] = np.asarray(state[offsets[i]:offsets[i + 1]]).reshape(field.shape)

    def advance(state, tape):
        restore(state)
        mujoco.mj_forward(model, data)
        restore(state)
        x = data.qpos[0]
        for action in tape:
            data.ctrl[:] = action
            mujoco.mj_step(model, data, nstep=base.frame_skip)
        reward = (data.qpos[0] - x) / (base.dt * len(tape)) - 0.1 * np.square(tape).sum(1).mean()
        snapshot = np.concatenate(([data.time], *(field.ravel() for field in fields)))
        return snapshot, float(reward)

    report = {"ladder": str(args.ladder), "bridge": str(args.bridge), "stages": []}
    state = np.asarray(origin["physics"][0])
    commands = origin_tape.copy()
    perturbation = np.eye(36).reshape(36, 6, 6) * 0.018
    weights = np.ones(17)
    weights[8] = 1.7
    weights[:2] = 1.35
    start = time.perf_counter()
    try:
        for i, fraction in enumerate((0.25, 0.5, 0.75, 1.0)):
            phase = ((i + 1) * 6) % 12
            goal = (1 - fraction) * origin_path[0] + fraction * target_path[phase]
            base_state, reward = advance(state, commands)
            initial = (base_state[2:19] - goal) * weights / scale
            jacobian = []
            for perturb in perturbation:
                up = (commands + perturb).clip(-1, 1)
                down = (commands - perturb).clip(-1, 1)
                successor, _ = advance(state, up)
                predecessor, _ = advance(state, down)
                jacobian.append((successor[2:19] - predecessor[2:19]) * weights
                                / (scale * (up - down).sum()))
            a = np.stack(jacobian, axis=1)
            move = -a.T @ np.linalg.solve(a @ a.T + 0.045 * np.eye(17), initial)
            move = move.reshape(6, 6).clip(-0.16, 0.16)
            best = (float(np.linalg.norm(initial)), base_state, reward, commands)
            for shrink in (1.0, 0.5):
                candidate = (commands + shrink * move).clip(-1, 1)
                end, ret = advance(state, candidate)
                error = float(np.linalg.norm((end[2:19] - goal) * weights / scale))
                if error < best[0]:
                    best = error, end, ret, candidate
            error, state, reward, used = best
            report["stages"].append(dict(target_phase=phase, target_speed=float(goal[8]),
                                         achieved_speed=float(state[10]), mean_reward=reward,
                                         before=float(np.linalg.norm(initial)), after=error,
                                         commands=used.tolist()))
            next_phase = (phase + np.arange(6)) % 12
            commands = 0.6 * used + 0.4 * final_tape[next_phase]
        report["terminal_state"] = state.tolist()
        report["native_ms"] = (time.perf_counter() - start) * 1000
    finally:
        env.close()
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
