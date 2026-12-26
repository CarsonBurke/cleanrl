"""Do ways cross in a recorded HalfCheetah life? For places drawn from the last tenth of the life so far: the distance to the nearest place of any other episode (or `old`: of the first half of the life so far), against how far the body itself moves in one act.
Each dimension is scaled by its spread over the life so far."""
import sys, numpy as np, torch
f = np.load("runs/HalfCheetah-v4__whole_life_rec_v1_control_301__1__1798243425/steps.npy", mmap_mode="r"); print(f.dtype.names, f.shape)
name = next(n for n in ("obs", "state", "observation") if n in f.dtype.names); T = 1000; rng = np.random.default_rng(1)
for n in (100_000, 500_000):
    o = np.array(f[name][:n], dtype=np.float32); a = np.array(f["action"][:n], dtype=np.float32); ep = np.arange(n) // T
    i = np.sort(rng.choice(np.arange(int(.9 * n), n - 50), 1000, False)); i = i[i % T < T - 41]
    for label, x, end in (("place", o, n), ("place and act", np.concatenate([o, a], 1), n), ("place, old", o, n // 2)):
        x = torch.from_numpy((x - x.mean(0)) / (x.std(0) + 1e-6)); q = x[i]; best = np.full(len(i), np.inf); at = np.zeros(len(i), int)
        for lo in range(0, end, 20_000):
            d = torch.cdist(q, x[lo:min(end, lo + 20_000)]).numpy(); d[ep[i][:, None] == ep[lo:min(end, lo + 20_000)][None]] = np.inf
            j = d.argmin(1); m = d[np.arange(len(i)), j]; b = m < best; best[b] = m[b]; at[b] = lo + j[b]
        own = {k: (x[i + k] - x[i]).norm(dim=1).numpy() for k in (1, 2, 5, 40)}
        ok = at % T < T - 41; later = {k: np.median((x[i[ok] + k] - x[at[ok] + k]).norm(dim=1).numpy()) for k in (1, 5, 40)}
        print(f"{n:7} {label:13} nearest of another episode 1/10/50% {np.percentile(best, [1, 10, 50]).round(2)} | own move in 1, 2, 5, 40 acts, median {[round(float(np.median(v)), 2) for v in own.values()]} | nearer than one own act {np.mean(best < own[1]):.3f}, than a tenth of it {np.mean(best < .1 * own[1]):.3f} | apart 1, 5, 40 acts later, median {[round(float(v), 2) for v in later.values()]} | two places drawn at random {float((x[i] - x[rng.integers(n, size=len(i))]).norm(dim=1).median()):.2f}", flush=True)
