"""Does a policy chosen from measured direction effects earn more? Fits on effects.npz (seed 1 episodes), scores on fresh episodes (seed 2).

Belief per direction at size 0.15: slope e (from +/- pairs) shrunk towards 0 by its measured reliability, one shared curvature q per kind.
Choice: coefficient c = e / (2 |q|), the top of the parabola. Arms: base, choice from 8 random directions, from 8 path directions, from all 16, each at half,
full and double length; `shuffled` = the same coefficients on the wrong directions, `opposite` = the reverse step.
All evidence comes from ordinary full episodes. A diagnostic on saved actors."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.argv = [sys.argv[0]]
import glob
sys.path.insert(0, "."); import torch.nn.functional as F
from cleanrl.ppo_continuous_action_stream_record_v1 import ResidualMLP
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
start = time.time(); here = Path(__file__).parent; d = np.load(here / "effects.npz"); R, pushes, ats = d["R"][:, 1], d["pushes"][:, 1], d["ats"]; K, E, dev = 8, 64, "cuda"
z = np.load(sorted(glob.glob("runs/HalfCheetah-v4__stream_record_v1__1__*/stream.npz"))[-1]); W = {k[6:]: z[k] for k in z.files if k.startswith("actor.")}
names = list(W); shapes = [W[n].shape[1:] for n in names]; sizes = [int(np.prod(s)) for s in shapes]; torch.manual_seed(2); rng = np.random.default_rng(2)
policies, labels, coefs = [], [], []
for i, t in enumerate(ats):
    theta = np.concatenate([W[n][t].reshape(-1) for n in names]); r = R[i]; plus, minus, base = r[1:1 + 2 * K], r[1 + 2 * K:1 + 4 * K], r[0].mean()
    odd = lambda s: (plus[:, s].mean(-1) - minus[:, s].mean(-1)) / 2
    e, h1, h2 = odd(slice(None)), odd(slice(0, None, 2)), odd(slice(1, None, 2)); even = (plus.mean(-1) + minus.mean(-1)) / 2 - base; c = np.zeros(2 * K)
    for sl in (slice(0, K), slice(K, 2 * K)):
        keep = np.clip(np.mean(h1[sl] * h2[sl]) / np.mean(e[sl] ** 2), 0, 1); c[sl] = keep * e[sl] / (2 * max(-even[sl].mean(), 50.0))
    c = c.clip(-1, 1); coefs.append(c); rand, path = np.r_[np.ones(K), np.zeros(K)], np.r_[np.zeros(K), np.ones(K)]
    arms = {"base": 0 * c, "random8": c * rand, "path8": c * path, "all16": c, "all16 half": c / 2, "all16 double": 2 * c, "shuffled": c[np.r_[rng.permutation(K), K + rng.permutation(K)]], "opposite": -c}
    for name, a in arms.items(): policies.append(theta + a @ pushes[i]); labels.append((int(t), name))
P = torch.tensor(np.stack(policies), device=dev, dtype=torch.float32); n = len(P); params = {k: p.reshape(n, *s) for k, p, s in zip(names, P.split(sizes, 1), shapes)}
mu, sd = (torch.tensor(np.stack([f(t) for t, _ in labels]), device=dev, dtype=torch.float32)[:, None] for f in (lambda t: z["obs_mean"][t].mean(0), lambda t: np.sqrt(z["obs_var"][t].mean(0) + 1e-8)))
net = ResidualMLP(17, 12, 0.01).to(dev); f = torch.vmap(lambda p, x: F.softplus(torch.func.functional_call(net, p, (x,))) + 1)
env = make_mujoco_vector_env("HalfCheetah-v4", n * E, num_threads=16); obs, _ = env.reset(seed=2); ret = np.zeros(n * E)
with torch.no_grad():
    for _ in range(1000):
        a, b = f(params, ((torch.as_tensor(obs, dtype=torch.float32).to(dev).view(n, E, 17) - mu) / sd).clamp(-10, 10)).chunk(2, -1); g, h = torch._standard_gamma(a), torch._standard_gamma(b)
        obs, r, _, _, _ = env.step((2 * g / (g + h) - 1).view(n * E, 6).cpu().numpy()); ret += r
ret = ret.reshape(len(ats), -1, E); arms = [l for _, l in labels[:ret.shape[1]]]; m = ret.mean(-1); se = ret.std(-1, ddof=1) / E ** 0.5
print(f"{n} policies x {E} fresh episodes, {time.time() - start:.0f}s. Gain over base, +/- standard error of the difference")
print("update   base | " + " | ".join(f"{a:>12s}" for a in arms[1:]) + " | |c|")
for i, t in enumerate(ats): print(f"{t:4d}  {m[i, 0]:6.0f} | " + " | ".join(f"{m[i, j] - m[i, 0]:+6.0f} ±{np.hypot(se[i, j], se[i, 0]):4.0f}" for j in range(1, len(arms))) + f" | {np.linalg.norm(coefs[i]):.2f}")
print("mean          | " + " | ".join(f"{(m[:, j] - m[:, 0]).mean():+12.0f}" for j in range(1, len(arms))))
(here / "choose.json").write_text(json.dumps(dict(ats=ats.tolist(), arms=arms, mean=m.tolist(), se=se.tolist(), coef=[c.tolist() for c in coefs])))
