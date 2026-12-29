"""Is the return over k turns a smooth function of the act noise at all? (measurement in the real simulator only)

Four frozen actors, common starts, many repeated walks of k turns with act noise .1. Within a start the return is
regressed on ALL act deviations of the walk (6k numbers, deviation from the actor's clipped mean where it stands).
Adjusted R^2 = share of S that is a sum of straight-line act effects with slopes fixed by the start.
High: a critic only has to know slopes that vary with the state; blindness is the critic's fault.
Low: effects bend, interact or are rough at this noise; no critic smooth over the noise can get them.
Also: adjusted R^2 of the first act alone x k (is the first turn typical), and the size of S.
Guesses before the run (medians): k=3 > .95; k=10 > .85; k=30 .5-.8; k=100 < .5 (65% each).
"""
import time

import mujoco
import numpy as np
import torch

import frozen_actor_abc_v1 as fa

t0 = time.time()
R, L = 1024, fa.L_N
live = fa.load_4_frozen_lives()
_, gb = fa.load_cache(1)
env = fa.make_mujoco_vector_env("HalfCheetah-v4", L * R, num_threads=8)
env.reset(seed=list(range(L * R)))
lay = live["act_lay"].unpack(live["act_P"])
gen = torch.Generator(device=fa.DEV).manual_seed(133)


@torch.no_grad()
def walk(st, k):
    """st [L,17] -> returns [L,R], deviations [L,R,6k]"""
    for i, b in enumerate(env._bases):
        b.data.qpos[0] = 0.0
        b.data.qpos[1:] = st[i // R, :8]
        b.data.qvel[:] = st[i // R, 8:]
        mujoco.mj_forward(b.model, b.data)
    env._episode_lengths[:] = 0
    obs, G, X = np.repeat(st, R, 0), np.zeros(L * R), []
    for _ in range(k):
        s = torch.from_numpy(obs.astype(np.float32)).to(fa.DEV).view(L, R, -1)
        m = fa.mlp_fwd_only(*lay, ((s - live["sm"]) / live["ss"]).clamp(-10, 10)).clamp(-1, 1)
        a = (m + fa.SIG * torch.randn(L, R, 6, generator=gen, device=fa.DEV)).clamp(-1, 1)
        X.append((a - m).double())
        obs, r, *_ = env.step(a.reshape(L * R, 6).cpu().numpy())
        G += r
    return torch.from_numpy(G).to(fa.DEV).view(L, R), torch.cat(X, -1)


def adj(X, y):
    X, y = X - X.mean(1, keepdim=True), (y - y.mean(1, keepdim=True)).unsqueeze(-1)
    n, p = X.shape[1:]
    e = y - X @ torch.linalg.lstsq(X, y).solution
    return 1 - (e.square().sum((1, 2)) / (n - p - 1)) / (y.square().sum((1, 2)) / (n - 1))


for k, src, off, starts, reps in ((3, 3, 0, 4, 1), (10, 10, 0, 4, 1), (30, 100, 70, 4, 1), (100, 100, 0, 2, 3)):
    full, first, S = [], [], []
    for si in range(starts):
        o = [walk(gb[src]["S"][:, si, 0, off], k) for _ in range(reps)]
        y, X = torch.cat([v[0] for v in o], 1), torch.cat([v[1] for v in o], 1)
        full.append(adj(X, y)); first.append(adj(X[..., :6], y) * k); S.append(y.var(1))
    full, first, S = (torch.stack(v, 1).cpu().numpy() for v in (full, first, S))
    print(f"k={k}: straight-line share median {np.median(full):.3f} | per life " + " ".join(f"{v:.3f}" for v in np.median(full, 1))
          + f" | min {full.min():.3f} max {full.max():.3f} | first act x k {np.median(first):.2f} | S {np.round(S.mean(1), 3)} ({time.time() - t0:.0f}s)", flush=True)
env.close()
