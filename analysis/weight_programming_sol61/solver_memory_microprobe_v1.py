"""Isolate unobserved integration memory in a stitched high-speed trajectory."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np

from analysis.weight_programming_sol61.touchdown_feedback_v1 import FIELDS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("homotopy", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    previous = json.loads(args.homotopy.read_text())
    orbit = previous["design_stages"][-1]["orbit"]
    states, tape, path, scale = (np.asarray(orbit[key]) for key in ("physics", "tape", "path", "scale"))
    env = gymnasium.make("HalfCheetah-v4")
    base, model, data = env.unwrapped, env.unwrapped.model, env.unwrapped.data
    names = [name for name in FIELDS if hasattr(data, name)]
    fields = [getattr(data, name) for name in names]
    offsets = np.cumsum([1, *(field.size for field in fields)])
    memory_index = names.index("qacc_warmstart")
    memory_slice = slice(offsets[memory_index], offsets[memory_index + 1])
    if states.shape[1] != offsets[-1]:
        raise ValueError("Unexpected integration state")

    def restore(state):
        data.time = state[0]
        for i, field in enumerate(fields):
            field[:] = state[offsets[i]:offsets[i + 1]].reshape(field.shape)

    def step(state, action, memory=None):
        initial = state.copy()
        if memory is not None:
            initial[memory_slice] = memory
        restore(initial)
        mujoco.mj_forward(model, data)
        restore(initial)
        data.ctrl[:] = action
        mujoco.mj_step(model, data, nstep=base.frame_skip)
        return base._get_obs().copy(), data.qacc_warmstart.copy()

    start = time.perf_counter()
    try:
        independent, memories = zip(*(step(state, action) for state, action in zip(states, tape)))
        zero = np.asarray([step(state, action, np.zeros(model.nv))[0] for state, action in zip(states, tape)])
        synchronized = np.asarray([step(state, action, memories[i - 1])[0]
                                   for i, (state, action) in enumerate(zip(states, tape))])
        independent = np.asarray(independent)
        expected = np.roll(path, -1, axis=0)
        def rms(array):
            return np.sqrt(np.square(array / scale).mean(1)).tolist()
        report = dict(native_ms=(time.perf_counter() - start) * 1000,
                      inherited_defect=rms(independent - expected),
                      zero_memory_effect=rms(zero - independent),
                      synchronized_memory_effect=rms(synchronized - independent),
                      synchronized_defect=rms(synchronized - expected))
    finally:
        env.close()
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
