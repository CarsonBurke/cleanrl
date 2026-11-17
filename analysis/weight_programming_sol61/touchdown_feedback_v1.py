"""Cancel the measured closure defect with affine periodic feedback."""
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


def controller(a, b, defect, tape):
    n = a.shape[1]
    q = np.eye(n)
    r = 0.45 * np.eye(tape.shape[1])
    p, v = q.copy(), np.zeros(n)
    gains, bias = np.zeros((len(a), tape.shape[1], n)), np.zeros_like(tape)
    for _ in range(45):
        for k in reversed(range(len(a))):
            pa, pb = p @ a[k], p @ b[k]
            following = p @ defect[k] + v
            h = r + b[k].T @ pb
            gains[k] = np.linalg.solve(h, b[k].T @ pa)
            bias[k] = np.linalg.solve(h, b[k].T @ following)
            p = q + a[k].T @ (pa - pb @ gains[k])
            p = (p + p.T) * 0.5
            v = a[k].T @ (following - pb @ bias[k])
    return gains, bias


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ladder", type=Path)
    parser.add_argument("closure", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    orbit = json.loads(args.ladder.read_text())["steps"][-1]["orbit"]
    closed = json.loads(args.closure.read_text())
    scale = np.asarray(orbit["scale"])
    tape = np.asarray(closed["tape"])
    seed = np.asarray(closed["state"])
    env = gymnasium.make("HalfCheetah-v4")
    base = env.unwrapped
    model, data = base.model, base.data
    fields = [getattr(data, name) for name in FIELDS if hasattr(data, name)]
    offsets = np.cumsum([1, *(field.size for field in fields)])
    if len(seed) != offsets[-1]:
        raise ValueError("Unexpected native integration state")

    def snapshot():
        return np.concatenate(([data.time], *(field.ravel() for field in fields)))

    def restore(state):
        data.time = float(state[0])
        for i, field in enumerate(fields):
            field[:] = state[offsets[i]:offsets[i + 1]].reshape(field.shape)

    def initialize(state):
        restore(state)
        mujoco.mj_forward(model, data)
        restore(state)

    def advance(action):
        x0 = data.qpos[0]
        data.ctrl[:] = action
        mujoco.mj_step(model, data, nstep=base.frame_skip)
        return (data.qpos[0] - x0) / base.dt - 0.1 * (action @ action)

    def successor(state, action, change):
        adjusted = state.copy()
        adjusted[2:19] += change[:17] * scale
        initialize(adjusted)
        advance((action + change[17:]).clip(-1, 1))
        return base._get_obs() / scale

    try:
        start = time.perf_counter()
        initialize(seed)
        states = []
        for action in tape:
            states.append(snapshot())
            advance(action)
        states = np.asarray(states)
        path = states[:, 2:19] / scale
        eps = 0.00012
        variations = eps * np.eye(23)
        derivatives, defects = [], []
        for i, (state, action) in enumerate(zip(states, tape)):
            jac = np.stack([(successor(state, action, d) - successor(state, action, -d)) / (2 * eps)
                            for d in variations], axis=-1)
            derivatives.append(jac)
            defects.append(successor(state, action, np.zeros(23)) - path[(i + 1) % len(tape)])
        linear = np.asarray(derivatives)
        a, b = linear[:, :, :17], linear[:, :, 17:]
        gain, bias = controller(a, b, np.asarray(defects), tape)

        def replay(use_feedback, initial_phase):
            initialize(states[initial_phase])
            rewards = []
            for tick in range(180):
                k = (tick + initial_phase) % len(tape)
                error = base._get_obs() / scale - path[k]
                action = tape[k] - (bias[k] + gain[k] @ error) if use_feedback else tape[k]
                rewards.append(float(advance(action.clip(-1, 1))))
            return np.asarray(rewards).reshape(-1, len(tape)).mean(1).tolist()

        results = {name: [replay(feedback, phase) for phase in range(len(tape))]
                   for name, feedback in (("open", False), ("affine", True))}
        elapsed_ms = (time.perf_counter() - start) * 1000
    finally:
        env.close()
    report = dict(native_ms=elapsed_ms, path=(path * scale).tolist(), scale=scale.tolist(),
                  tape=tape.tolist(), gain=gain.tolist(), bias=bias.tolist(), returns=results)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
