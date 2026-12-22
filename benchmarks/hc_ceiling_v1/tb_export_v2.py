"""Replay saved planner action sequences in gym HalfCheetah-v4 (seed 1) and write per-env-step TensorBoard scalars (v2).

v2 adds the physical (dt-robust) planners: robustB from v2 and the v3 high-budget runs.
x-axis = env step within the single 1000-step episode (a planner trajectory, not a learning curve).
Sequences that are missing are skipped.
"""
import os
import time

import gymnasium as gym
import numpy as np
from torch.utils.tensorboard import SummaryWriter

RUNS = {
    "mppi_exploit_H40": "actions_sweepA_H40_N1024_T0.3_S0.4_I1.npy",
    "mppi_physical_dtrobust_H40": "actions_robustA_H40_N512_T0.3_S0.4_I1.npy",
    "mppi_physical_dtrobust_H40_s07": "actions_robustB_H40_N512_T0.1_S0.7_I1.npy",
    "mppi_physical_v3_H40_N2048_I3": "actions_v3A_H40_N2048_T0.3_S0.6_I3.npy",
    "mppi_physical_v3_H80_N2048_I3": "actions_v3B_H80_N2048_T0.3_S0.6_I3.npy",
    "mppi_physical_v3_H40_N4096_I5": "actions_v3C_H40_N4096_T0.3_S0.6_I5.npy",
}
base = "benchmarks/hc_ceiling_v1/"
for name, f in RUNS.items():
    if not os.path.exists(base + f):
        print(name, "missing, skipped")
        continue
    acts = np.load(base + f)
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=1)
    w = SummaryWriter(f"runs/HalfCheetah-v4__hc_ceiling_{name}__1__{int(time.time())}")
    ret = 0.0
    for t, a in enumerate(acts):
        _, r, term, trunc, info = env.step(a)
        ret += r
        d = env.unwrapped.data
        w.add_scalar("planner/cumulative_return", ret, t)
        w.add_scalar("planner/step_reward", r, t)
        w.add_scalar("planner/x_velocity", info["x_velocity"], t)
        w.add_scalar("planner/pitch_rad", float(d.qpos[2]), t)
        w.add_scalar("planner/pitch_rate", float(d.qvel[2]), t)
        if term or trunc:
            break
    w.close()
    print(name, round(ret, 1))
