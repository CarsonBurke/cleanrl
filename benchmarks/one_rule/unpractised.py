"""The yardstick of the recorded lives: their 26 random episodes, repeated exactly (seed 1, same body, no other start), since only what came after was logged.
Net change of every sensor and pay per episode -> mean and spread; and the range of random acting in which stretches.jsonl gives changes. usage: unpractised.py OUT.json"""
import json, sys
import gymnasium as gym, numpy as np
env = gym.make("HalfCheetah-v4"); env.action_space.seed(1); raw, _ = env.reset(seed=1); start, lo, hi, reach, pay, C, R = raw, raw + np.inf, raw - np.inf, np.zeros(17), 0.0, [], []
while len(R) < 26:
    raw, r, a, b, _ = env.step(env.action_space.sample()); pay += r; lo, hi = np.minimum(lo, raw), np.maximum(hi, raw)
    if a or b: C.append(raw - start); R.append(pay); reach = np.maximum(reach, hi - lo); raw, _ = env.reset(); start, lo, hi, pay = raw, raw + np.inf, raw - np.inf, 0.0
C, R = np.array(C), np.array(R); json.dump(dict(floor=R.mean(), spread=R.std(ddof=1), move_mean=C.mean(0).tolist(), move_spread=C.std(0, ddof=1).tolist(), reach=reach.tolist()), open(sys.argv[1], "w"))
print("pay", R.mean().round(1), R.std(ddof=1).round(1)); print("mean change over spread", (C.mean(0) / C.std(0, ddof=1)).round(1)); print("range over spread", (reach / C.std(0, ddof=1)).round(1)); print("spread", C.std(0, ddof=1).round(2))
