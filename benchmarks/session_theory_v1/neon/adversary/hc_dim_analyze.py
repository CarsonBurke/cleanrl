"""DIAGNOSTIC ONLY (uses a resettable simulator, many worlds, and state access that a real agent does not have).
How large is d for HalfCheetah? (a) return-linear d from R[world, policy]; (b) dynamics-linear d from transitions."""
import sys
from itertools import combinations_with_replacement as cwr
from math import comb
from pathlib import Path
import numpy as np
from scipy.linalg import qr, cho_factor, cho_solve
D = Path(__file__).parent / "data"
rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True, linewidth=160)

def heldout(R, ds):
    """Choose d basis policies on training worlds (pivoted QR), fit all policies' returns linearly on them,
    test on unseen worlds: what does having played d policies in a new world tell about all others?"""
    n = len(R); tr, te = R[: n * 3 // 4], R[n * 3 // 4:]
    mu = tr.mean(0); A, B = tr - mu, te - mu
    sd = A.std(0).mean() + 1e-12
    _, _, piv = qr(A, mode="economic", pivoting=True)
    out = []
    for d in ds:
        S, rest = piv[:d], piv[d:]
        best = np.inf
        for lam in 10.0 ** np.arange(-8, 3):           # ridge chosen in favour of small d (on the test worlds)
            G = A[:, S].T @ A[:, S]; G[np.diag_indices(d)] += lam * np.trace(G) / d
            C = np.linalg.solve(G, A[:, S].T @ A[:, rest])
            best = min(best, np.sqrt(np.mean((B[:, S] @ C - B[:, rest]) ** 2) / np.mean(B[:, rest] ** 2)))
        out.append(best)
    return np.array(out)

def optimism(R, truth_in_class, tau, N=2000):
    """Tolerance optimism over a finite class of worlds. Returns mean plays before the last switch and regret/Delta."""
    nT = len(R); reg, fin, empty = [], [], 0
    for w in range(0, nT, 4):
        ok = np.ones(nT, bool); ok[w] = truth_in_class
        r = R[w]; delta = np.ptp(r); tot = 0
        for t in range(200):
            if not ok.any(): empty += 1; break
            x = np.unravel_index(np.argmax(np.where(ok[:, None], R, -np.inf)), R.shape)[1]
            new = ok & (np.abs(R[:, x] - r[x]) <= tau * delta)
            loss = (r.max() - r[x]) / delta
            tot += loss
            if (new == ok).all(): fin.append(loss); break
            ok = new
        reg.append(tot)
    return np.mean(reg), (np.mean(fin) if fin else np.nan), empty / len(reg)

print("== (a) return matrix: held-out error (fraction of across-world spread) after playing d policies")
ds = [1, 2, 4, 8, 16, 32, 64, 96, 128, 160]
for k in ("p1", "p20"):
    z = np.load(D / f"ret_{k}.npz"); R, cp = z["R"], z["cp"]
    for name, sl in (("random policies", slice(0, 128)), ("near a good policy", slice(128, 256))):
        print(f"-- worlds {k}, {name}; d =", [d for d in ds if d < 128])
        for h in range(len(cp)):
            M = R[:, sl, h]; good = np.isfinite(M).all(0); M = M[:, good]
            s = np.linalg.svd(M - M.mean(0), compute_uv=False); e = np.sqrt(1 - np.cumsum(s**2) / (s**2).sum())
            print(f"H={cp[h]:5d} heldout", heldout(M, [d for d in ds if d < 128]), "| in-sample SVD rank for 10%/1% error:",
                  (e > .1).sum() + 1, (e > .01).sum() + 1)
    M = R[:, :, -1]; M = M[:, np.isfinite(M).all(0)]
    for tic, tau in ((True, 1e-9), (False, 1e-9), (False, .02), (False, .05), (False, .1), (False, .2)):
        a, b, c = optimism(M, tic, tau)
        print(f"   optimism over 256 sampled worlds, truth in class={tic}, tolerance={tau}: regret until stop {a:.2f} Delta, "
              f"per-episode loss after stop {b:.3f} Delta, consistent set became empty {c:.2f}")

p = np.load(D / "probe.npz"); dist, tr, dr = p["dist"], p["tr"], p["dr"]
print("== (b) growth of a 1e-8 perturbation (nominal world)")
for name, sl in (("random", slice(0, 128)), ("near good", slice(128, 256))):
    for q, m in enumerate(("feedback", "actions replayed")):
        L = np.log(np.maximum(dist[sl, q], 1e-16)); hit = [(np.argmax(x > np.log(.1)) if (x > np.log(.1)).any() else 1000) for x in L]
        print(name, m, "median log-distance growth at steps 10/50/100/200/500:", np.median(L[:, [10, 50, 100, 200, 500]] - np.log(1e-8), 0),
              "| steps until distance 0.1: quantiles 10/50/90", np.quantile(hit, [.1, .5, .9]), "| |change of return| median/max",
              np.median(np.abs(dr[sl, q + 1] - dr[sl, 0])).round(4), np.abs(dr[sl, q + 1] - dr[sl, 0]).max().round(1))

print("== (c) one-step linear models s' = W phi(s,a): held-out policies")
def poly(Z, k):
    cols = [np.ones(len(Z))] + [Z[:, i] for i in range(Z.shape[1])]
    if k > 1: cols += [Z[:, i] * Z[:, j] for i, j in cwr(range(Z.shape[1]), 2)]
    if k > 2: cols += [Z[:, i] * Z[:, j] * Z[:, l] for i, j, l in cwr(range(Z.shape[1]), 3)]
    return np.stack(cols, 1)
for name, sl in (("random", slice(0, 128)), ("near good", slice(128, 256))):
    X = tr[sl]; ok = np.isfinite(X).all((1, 2)) & (np.abs(X).max((1, 2)) < 1e3); X = X[ok]
    perm = rng.permutation(len(X)); nte = len(X) // 4; te, trn = X[perm[:nte]], X[perm[nte:]]
    F = trn.reshape(-1, 41); F = F[rng.permutation(len(F))[:60000]]
    mu, sd = F.mean(0), F.std(0) + 1e-9
    z = lambda Q: np.clip((Q - mu[:23]) / sd[:23], -6, 6)
    Y = (F[:, 23:] - mu[23:]) / sd[23:]; G = te.reshape(-1, 41)[::3]; YT = (G[:, 23:] - mu[23:]) / sd[23:]
    feats = [(f"poly{k}", lambda Q, k=k: poly(z(Q), k)) for k in (1, 2, 3)]
    for n in (256, 1024, 4096, 8192):
        for ell in (6.0,):
            O = rng.normal(size=(23, n)) / ell; b = rng.uniform(0, 2 * np.pi, n)
            feats.append((f"linear+fourier{n}", lambda Q, O=O, b=b: np.concatenate([poly(z(Q), 1), np.cos(z(Q) @ O + b)], 1)))
    for fn, f in feats:
        A = f(F[:, :23]); d = A.shape[1]; S = A.T @ A; AY = A.T @ Y; B = f(G[:, :23]); best = (np.inf, None)
        for lam in (1e-8, 1e-6, 1e-4, 1e-2):
            try: C = cho_solve(cho_factor(S + lam * len(A) * np.eye(d)), AY)
            except Exception: continue
            e = np.sqrt(np.mean((B @ C - YT) ** 2)); best = min(best, (e, lam, C), key=lambda t: t[0])
        e, lam, C = best; scale = te[..., :17].reshape(-1, 17).std(0)
        s = te[:, 0, :17].copy(); alive = np.full(len(te), 1000)
        for t in range(999):
            inp = np.concatenate([s, te[:, t, 17:23]], 1)
            dl = (f(inp) @ C) * sd[23:] + mu[23:]; s = np.clip(s + dl[:, 1:], -1e3, 1e3)
            err = np.sqrt(np.mean(((s - te[:, t + 1, :17]) / scale) ** 2, 1)); alive = np.where((err > .3) & (alive == 1000), t + 1, alive)
            if (alive < 1000).all(): break
        per = np.sqrt(np.mean((B @ C - YT) ** 2, 0) / YT.var(0))
        print(f"{name:9s} {fn:20s} d={d:5d} held-out one-step error {e:.3f} (positions {per[:9].mean():.3f}, velocities {per[9:].mean():.3f}); "
              f"steps until open-loop prediction error exceeds 0.3 sd: median {np.median(alive):.0f}, max {alive.max()}", flush=True)
print("== exact counts:", {f"degree {k} polynomial in 23 variables": comb(23 + k, k) for k in (1, 2, 3, 4, 5)},
      "quadratic in 6000 open-loop actions", comb(6002, 2), "quadratic in 5702 policy weights", comb(5704, 2))
