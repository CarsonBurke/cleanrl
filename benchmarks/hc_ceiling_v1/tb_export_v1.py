"""Replay saved planner action sequences in gym HalfCheetah-v4 (seed 1) and write per-env-step TensorBoard scalars.

x-axis = env step within the single 1000-step episode (this is a planner trajectory, not a learning curve).
"""
import time
import gymnasium as gym
import numpy as np
from torch.utils.tensorboard import SummaryWriter

RUNS = {
    "mppi_exploit_H40": "actions_sweepA_H40_N1024_T0.3_S0.4_I1.npy",
    "mppi_physical_dtrobust_H40": "actions_robustA_H40_N512_T0.3_S0.4_I1.npy",
}
base = "benchmarks/hc_ceiling_v1/"
for name, f in RUNS.items():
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
