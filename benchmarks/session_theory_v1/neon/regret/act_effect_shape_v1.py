"""Are true act effects k turns ahead straight lines in the act noise? (measurement in the real simulator only)

Four frozen actors, common starts, many walks of k turns, act noise .1. Revised after Astra's review, before it ran.
first   Walks come in pairs with the SAME first act and fresh luck after. V1 = Cov(G1,G2) is the variance of the
        first act's true effect, whatever its shape. 'line' = the part that is a straight line in that act.
        line/V1 near 1: at the state where it is issued the act needs only a slope. Below 1: it bends; 'with
        bends too' adds all 21 products of two acts. If that is low as well, the effect is finer than the noise.
fixed   Share of the whole return variance that is a straight line in ALL acts with slopes fixed by the start
        (adjusted R^2; acts centred at the clipped mean where issued). High: slopes hardly change along the walk.
        Low says nothing on smoothness: slopes may just vary with the state (x then xy).
At k=100 the pairs are too few for V1; only line*k/S is read (about 1 if the first turn is typical and straight).
Guesses before the run (medians): line/V1 at k=3,10 > .9 (70%), at 30 > .7 (55%); fixed at 10 > .7, at 100 < .4.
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
    for t in range(k):
        s = torch.from_numpy(obs.astype(np.float32)).to(fa.DEV).view(L, R, -1)
        m = fa.mlp_fwd_only(*lay, ((s - live["sm"]) / live["ss"]).clamp(-10, 10)).clamp(-1, 1)
        z = torch.randn(L, R, 6, generator=gen, device=fa.DEV)
        if t == 0:
            z[:, R // 2:] = z[:, : R // 2]
        a = (m + fa.SIG * z).clamp(-1, 1)
        X.append((a - fa.clipped_normal_mean_torch(m, fa.SIG)).double())
        obs, r, *_ = env.step(a.reshape(L * R, 6).cpu().numpy())
        G += r
    return torch.from_numpy(G).to(fa.DEV).view(L, R), torch.cat(X, -1)


def adj(X, y):
    X, y = X - X.mean(1, keepdim=True), (y - y.mean(1, keepdim=True)).unsqueeze(-1)
    n, p = X.shape[1:]
    e = y - X @ torch.linalg.lstsq(X, y).solution
    return 1 - (e.square().sum((1, 2)) / (n - p - 1)) / (y.square().sum((1, 2)) / (n - 1))


def pooled(v):
    """[life, start, ...] -> per life mean over starts"""
    return np.round(torch.stack(v, 1).mean(1).cpu().numpy(), 4)


H = R // 2
for k, src, off, starts, reps in ((3, 3, 0, 4, 2), (10, 10, 0, 4, 6), (30, 100, 70, 4, 6), (100, 100, 0, 2, 4)):
    full, line, bend, V1, S = [], [], [], [], []
    iu = torch.triu_indices(6, 6, device=fa.DEV)
    for si in range(starts):
        o = [walk(gb[src]["S"][:, si, 0, off], k) for _ in range(reps)]
        g1, g2 = (torch.cat([v[0][:, c] for v in o], 1) for c in (slice(0, H), slice(H, R)))
        x0 = torch.cat([v[1][:, :H, :6] for v in o], 1)
        gm = (g1 + g2) / 2
        line.append(adj(x0, gm) * gm.var(1))
        xq = torch.cat((x0, x0[..., iu[0]] * x0[..., iu[1]] / fa.SIG), -1)
        bend.append(adj(xq, gm) * gm.var(1))
        V1.append(((g1 - g1.mean(1, keepdim=True)) * (g2 - g2.mean(1, keepdim=True))).sum(1) / (g1.shape[1] - 1))
        S.append((g1.var(1) + g2.var(1)) / 2)
        # one walk of each pair, so rows are independent
        full.append(adj(torch.cat([v[1][:, :H] for v in o], 1), g1))
    n = g1.shape[1]
    ln, v1, sv, fu = pooled(line), pooled(V1), pooled(S), pooled(full)
    se = np.round(torch.stack(S, 1).square().sum(1).sqrt().cpu().numpy() / starts / n**0.5, 4)
    print(f"k={k} ({n} pairs x {starts} starts, {time.time() - t0:.0f}s)\n   line {ln}  V1 {v1} (se about {se})\n"
          f"   line/V1 {np.round(ln / v1, 3)}  pooled {ln.sum() / v1.sum():.3f}  with bends too {pooled(bend).sum() / v1.sum():.3f}\n"
          f"   fixed-slope share {fu} median {np.median(fu):.3f}\n   S {sv}  line*k/S {np.round(ln * k / sv, 3)}", flush=True)
env.close()
