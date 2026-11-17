"""Causal test: does the per-env observation normalizer decide which envs fail?

Replays a frozen v16 checkpoint actor on fresh HalfCheetah episodes. Each
condition normalizes observations with a fixed statistics row: one per training
env (its own end-of-run row) plus the pooled statistics of all envs. Statistics
are frozen, so any difference between conditions is caused by the coordinates
alone. Actions are stochastic Beta draws, as in training.
"""
import json, sys
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ckpt_path, out_path = sys.argv[1], sys.argv[2]
episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 4
device = torch.device("cuda")
c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
sd = {k[len("actor."):]: v for k, v in c["agent"].items() if k.startswith("actor.")}
actor = nn.Sequential(nn.Linear(17, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 12)).to(device)
actor.load_state_dict(sd)
n = c["normalizers"]
means, variances, counts = (np.asarray(n[k], dtype=np.float64) for k in ("obs_means", "obs_variances", "obs_counts"))
w = counts[:, None] / counts.sum()
pooled_mean = (w * means).sum(0)
pooled_var = (w * (variances + (means - pooled_mean) ** 2)).sum(0)
rows = [(f"env{i}", means[i], variances[i]) for i in range(len(means))] + [("pooled", pooled_mean, pooled_var)]
k = len(rows) * episodes
mu = np.stack([r[1] for r in rows for _ in range(episodes)])
scale = np.sqrt(np.stack([r[2] for r in rows for _ in range(episodes)]) + 1e-8)
envs = gym.vector.SyncVectorEnv([lambda: gym.make("HalfCheetah-v4") for _ in range(k)])
obs, _ = envs.reset(seed=12345)
ret = np.zeros(k); ang = np.zeros(k); flipped = np.zeros(k, bool)
rng = torch.Generator(device=device).manual_seed(0)
with torch.no_grad():
    for t in range(1000):
        x = torch.as_tensor(np.clip((obs - mu) / scale, -10, 10), dtype=torch.float32, device=device)
        a, b = (1.0 + F.softplus(actor(x))).chunk(2, -1)
        native = torch.distributions.Beta(a, b).sample()
        obs, r, term, trunc, _ = envs.step((2 * native - 1).cpu().numpy())
        ret += r; ang += obs[:, 1]; flipped |= np.abs(obs[:, 1]) > 2.5
result = {}
for j, (name, *_ ) in enumerate(rows):
    s = slice(j * episodes, (j + 1) * episodes)
    result[name] = {"returns": ret[s].round(1).tolist(), "mean_pitch": (ang[s] / 1000).round(2).tolist(),
                    "flipped": flipped[s].tolist(),
                    "stat_dev_sd": float(np.abs((means[j] - pooled_mean) / np.sqrt(pooled_var)).max()) if j < len(means) else 0.0}
json.dump({"checkpoint": ckpt_path, "episodes": episodes, "conditions": result}, open(out_path, "w"), indent=1)
for name, v in result.items():
    print(f"{name:7s} dev {v['stat_dev_sd']:.2f}  mean return {np.mean(v['returns']):7.0f}  returns {v['returns']}  flips {sum(v['flipped'])}")
