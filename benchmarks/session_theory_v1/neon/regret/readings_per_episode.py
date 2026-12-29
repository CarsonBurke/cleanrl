"""How many useful readings of a moving rule does one episode give?  (item 47; saved rows only)

Astra's count: with writes that shift the pay rate by news of variance q a block and readings of noise s^2, an episode of B blocks
teaches F times what its mean pay does; F = 1.5 for q << s^2 and F = B for q >> s^2.  Here q and s^2 are read from the pay of
16 saved lives in blocks of 30 turns, by how the squared difference of two blocks grows with their distance L inside an episode:
2 s^2 + q L for a walk in fresh noise.  Reading errors that last over blocks (a fall, a slow gait) also grow with L at first, so
the slope is an upper reading of q.  First 100 turns of an episode dropped; episodes with a fall (cos pitch < 0 for a block) apart.
Control: the same rules HELD for 1,000 turns in the simulator (short_tells_long.py, job 2 of item 47).  What a held rule's pay
wanders is the body, not learning; only what the lived, learning rule wanders beyond it can be news from writes.
Guess fixed before the control was read (lead): the held rule shows at least two thirds of the slope (65%).
"""
import numpy as np
import torch

HOME, LEN = "/var/tmp/oab/lead", 30
B = 900 // LEN
lives = torch.load(f"{HOME}/how_unsure/natural.pt", map_location="cpu", weights_only=False)["lives"]
S = np.tril(np.ones((B, B)))
lam = np.linalg.eigvalsh(S @ S.T)
A = ((S.sum(0) / B) ** 2).sum()
F = lambda q, s: (lam / (q * lam + s)).sum() / (A / (q * A + s / B))
R, up = [], []
for n in lives:
    t = torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
    R.append(t["R"].numpy().reshape(100, 1000)[:, 100:].reshape(100, B, LEN).mean(-1))
    up.append(np.cos(t["S"][:, 1].numpy()).reshape(100, 1000)[:, 100:].reshape(100, B, LEN).mean(-1).min(-1) > 0)
R, up, rng = np.array(R, float), np.array(up), np.random.default_rng(0)
lags = np.arange(1, 21)
for name, a, b in (("episodes 10-39", 10, 40), ("episodes 40-99", 40, 100)):
    for kind in ("all", "no fall"):
        x, ok = R[:, a:b], (up[:, a:b] if kind == "no fall" else np.ones_like(up[:, a:b]))
        x = np.where(ok[..., None], x, np.nan)
        g = np.array([np.nanmean((x[..., L:] - x[..., :-L]) ** 2, (1, 2)) for L in lags])         # lags, lives
        def read(ix):
            y = np.nanmean(g[:, ix], 1); q, c = np.polyfit(lags, y, 1)
            return max(q, 0), max(c / 2, 1e-9)
        q, s = read(np.arange(16)); fs = [F(*read(rng.integers(0, 16, 16))) for _ in range(500)]
        d = x[..., 1:] - x[..., :-1]; d = d - np.nanmean(d, (0, 1)); y = np.nanmean(g, 1)
        print(f"{name}, {kind:7s} ({ok.mean():.2f} of episodes): block noise {s**.5:.2f}, real change a block {q**.5:.3f}, q/s2 {q/s:.4f}, F {F(q, s):.2f} ({np.quantile(fs,.05):.2f} to {np.quantile(fs,.95):.2f}); "
              f"lag covariances of differences/var {np.nanmean(d[...,1:]*d[...,:-1])/np.nanmean(d*d):.2f} {np.nanmean(d[...,2:]*d[...,:-2])/np.nanmean(d*d):.2f}; squared difference at 1, 5, 10, 20: {y[0]:.2f} {y[4]:.2f} {y[9]:.2f} {y[19]:.2f}")

z = np.load(f"{HOME}/short_tells_long.npz")
EPS, H, U = (2, 5, 10, 15, 19, 29, 39, 49), z["blocks"].astype(float), z["up"]
print("\nlived and learning | the same rules held: squared difference of blocks 1, 2, 5, 10, 20 apart, episodes without a fall")
for name, cks in (("ckpt 10-19", (2, 3, 4)), ("ckpt 29-49", (5, 6, 7))):
    live, held = [], []
    for i in range(16):
        l, h = [], []
        for p in cks:
            x = R[i, EPS[p]:EPS[p] + 3]; l.append(x[up[i, EPS[p]:EPS[p] + 3]])
            for side, w in ((0, i * 7 + p), (1, i * 7 + p - 1)):
                if (side, p) != (0, 7) and w < 112: h.append(H[:, side, w][:, U[side, w]].T)
        l, h = np.concatenate(l), np.concatenate(h)
        sf = lambda x: [((x[:, L:] - x[:, :-L]) ** 2).mean() for L in lags]
        live.append(sf(l)); held.append(sf(h))
    live, held = np.array(live), np.array(held); m = [0, 1, 4, 9, 19]
    sl = lambda y: (y[..., 9:].mean(-1) - y[..., :9].mean(-1)) / (lags[9:].mean() - lags[:9].mean())
    boot = [np.nanmean(sl(live)[ix] - sl(held)[ix]) for ix in rng.integers(0, 16, (2000, 16))]
    print(f"{name}: {np.round(np.nanmean(live, 0)[m], 3)} | {np.round(np.nanmean(held, 0)[m], 3)}   slope a block {np.nanmean(sl(live)):.4f} | {np.nanmean(sl(held)):.4f}, beyond held {np.mean(boot):.4f} ({np.quantile(boot, .05):.4f} to {np.quantile(boot, .95):.4f})")
    q, s = max(np.mean(boot), 0), np.nanmean(held) / 2
    for tag, qq in (("middle", q), ("high end", max(np.quantile(boot, .95), 0))): print(f"   F with that q and the held rule's own wander as noise, {tag}: {F(qq, s):.2f}")
