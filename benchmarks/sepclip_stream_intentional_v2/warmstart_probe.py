"""Does qacc_warmstart reach HalfCheetah's FP64 state? Physics only: branches one episode's states on true vs zero warmstart."""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


def snapshot(data):
    return data.qpos.copy(), data.qvel.copy(), data.qacc_warmstart.copy(), float(data.time)


def restore(data, state, warmstart=None):
    qpos, qvel, saved, sim_time = state
    data.qpos[:], data.qvel[:], data.time = qpos, qvel, sim_time
    data.qacc_warmstart[:] = saved if warmstart is None else warmstart


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--stride", type=int, default=7)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    env = gym.make("HalfCheetah-v4").unwrapped
    env.reset(seed=1)
    model, data, skip = env.model, env.data, env.frame_skip
    rng = np.random.default_rng(1)
    actions = rng.uniform(-1.0, 1.0, (1000 + options.horizon, env.action_space.shape[0]))

    def rollout(state, start, length, warmstart=None):
        restore(data, state, warmstart)
        for action in actions[start:start + length]:
            data.ctrl[:] = action
            mujoco.mj_step(model, data, nstep=skip)
        return np.concatenate((data.qpos, data.qvel))

    rows = []
    for t in range(1000):
        data.ctrl[:] = actions[t]
        mujoco.mj_step(model, data, nstep=skip)
        if t % options.stride == 0:
            state = snapshot(data)
            nefc_before = int(data.nefc)  # Constraints at the last substep, the ones the saved warmstart came from.
            zero = np.zeros_like(state[2])
            first = np.abs(rollout(state, t + 1, 1) - rollout(state, t + 1, 1, zero)).max()
            long = np.abs(rollout(state, t + 1, options.horizon) - rollout(state, t + 1, options.horizon, zero)).max()
            repeat = np.abs(rollout(state, t + 1, options.horizon) - rollout(state, t + 1, options.horizon)).max()
            rows.append(dict(t=t, nefc=nefc_before, first=float(first), long=float(long), repeat=float(repeat),
                             warmstart_max=float(np.abs(state[2]).max())))
            restore(data, state)
    first = np.array([r["first"] for r in rows])
    long = np.array([r["long"] for r in rows])
    summary = dict(
        solver=int(model.opt.solver), tolerance=float(model.opt.tolerance), disableflags=int(model.opt.disableflags),
        states=len(rows), in_contact=int(sum(r["nefc"] > 0 for r in rows)), first_differs=int((first > 0).sum()),
        long_differs=int((long > 0).sum()), repeat_differs=int(sum(r["repeat"] > 0 for r in rows)),
        first_p50=float(np.median(first)), first_max=float(first.max()), long_p50=float(np.median(long)), long_max=float(long.max()),
        long_differs_in_contact=int(sum(r["long"] > 0 for r in rows if r["nefc"] > 0)))
    print(json.dumps(summary, indent=1))
    Path(options.out).parent.mkdir(parents=True, exist_ok=True)
    Path(options.out).write_text(json.dumps(dict(summary=summary, rows=rows)))


if __name__ == "__main__":
    main()
