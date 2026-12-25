"""True returns of every checkpoint and of a varied composite pool: ordinary full episodes, frozen weights."""
import pickle, time
import numpy as np, torch
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from common import *
configure_runtime(); t0 = time.time(); actors, meta = bank(); rng = np.random.default_rng(0); one = np.ones(6)
specs = [dict(kind="checkpoint", run=m[0], step=m[1], row=m[2], a=i, b=i, lam=one, scale=one) for i, m in enumerate(meta)]
for run in RUNS:
    own = [i for i, m in enumerate(meta) if m[0] == run and m[1] > 5e5]; other = [i for i, m in enumerate(meta) if m[0] != run and m[1] > 5e5]
    for k in range(160):
        a, b, lam, sc = rng.choice(own), rng.choice(other), one.copy(), one.copy(); kind = ("lesion", "legswap", "blend", "gain")[k % 4]
        if kind == "lesion": sc[rng.integers(6)] = rng.choice([-1.0, -0.5, 0.0])
        elif kind == "legswap": lam[:3] = 0.0
        elif kind == "blend": lam[:] = rng.uniform(0.2, 0.8)
        else: sc[:] = rng.uniform(0.2, 1.8, 6)
        specs.append(dict(kind=kind, run=run, step=meta[a][1], row=None, a=a, b=b, lam=lam, scale=sc))
EP, B, disc, total, traj = 8, 64, [], [], []
env = make_mujoco_vector_env("HalfCheetah-v4", EP * B, num_threads=4)
for i in range(0, len(specs), B):
    part = specs[i:i + B]; part = part + [part[-1]] * (B - len(part)); pol = Policies(actors, part)
    o, _ = env.reset(seed=50_000); G = np.zeros(EP * B); U = np.zeros(EP * B); keep = []
    for t in range(1000):
        with torch.no_grad(): a = pol(torch.as_tensor(o, dtype=torch.float32, device="cuda").view(B, EP, 17)).view(-1, 6).cpu().numpy()
        if t % 20 == 0: keep.append(np.concatenate((o, a), 1).astype(np.float32))
        o, r, *_ = env.step(a); G += GAMMA ** t * r; U += r
    disc.append(G.reshape(B, EP)); total.append(U.reshape(B, EP)); traj.append(np.stack(keep, 1).reshape(B, -1, 23))
    print(i, f"{time.time()-t0:.0f}s", flush=True)
n = len(specs); cat = lambda z: np.concatenate(z)[:n]
pickle.dump(dict(specs=specs, meta=meta, disc=cat(disc), total=cat(total), traj=cat(traj)), open(HERE / "truth.pkl", "wb"))
T = cat(total).mean(1)
for run in RUNS: print(run, *[f"{m[1]/1e6:.1f}M:{T[i]:.0f}" for i, m in enumerate(meta) if m[0] == run][::4])
