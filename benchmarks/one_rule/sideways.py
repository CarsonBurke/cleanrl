"""What does an episode of one goal tell about the others? Recorded lives; for reading only, nothing in v3 is chosen from it. Movement in ranges of random acting per 1000 steps.
Sideways: movement along goal j, in its direction, while something else was lived. usage: sideways.py"""
import glob, json
import numpy as np
from scipy.stats import rankdata, spearmanr
MARKS = dict(v5=256, v7=157, v8=165, v11=114); name = lambda k: ("+" if k < 17 else "-") + str(k % 17); sg = np.where(np.arange(34) < 17, 1, -1); co = np.arange(34) % 17; rng = np.random.default_rng(1)
def pooled(M, L, size=1000):  # stretches put together in order into episodes
    i = np.floor((np.cumsum(L) - L / 2) / size).astype(int); n = i.max() + 1; T = np.bincount(i, L, n); ok = T > size / 2; return np.stack([np.bincount(i, m, n)[ok] / T[ok] * 1000 for m in M.T], 1)
rows = []; print("place of +1 among the 34 by sideways movement up to then (1 = most), by mean / by best episode / by pay per movement; its own practice")
for life, sus in MARKS.items():
    d = glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{life}__1__*")[0]; S = [s for s in map(json.loads, open(d + "/stretches.jsonl")) if s["step"] <= 500000]
    ray = np.array([99 if s["ray"] is None else s["ray"] % 35 for s in S]); at = np.array([s["step"] for s in S]) / 1000; L = np.array([s["steps"] for s in S], float); X = np.array([s["change"] for s in S])[:, co] * sg; pay = np.array([s["pay"] for s in S]); coord = np.array([s["coord"] for s in S]); own = lambda k, t: L[(ray == k) & (at <= t)].sum() / 1000
    def side(j, t, back=1e9):
        m = (at <= t) & (at > t - back) & ((coord != co[j]) | (ray == 34)); return pooled(np.c_[X[m][:, j], pay[m]], L[m]) if L[m].sum() > 3000 else None
    out = []
    for t in (60, 80, 100, sus):
        q = [side(j, t) for j in range(34)]; s = [np.array([f(z) for z in q]) for f in (lambda z: z[:, 0].mean(), lambda z: z[:, 0].max(), lambda z: np.corrcoef(z.T)[0, 1])]
        out.append(f"{t}k: " + " / ".join(f"{rankdata(-v)[1]:.0f}" for v in s) + f" ({own(1, t):.1f})")
    print(f"  {life}: " + "; ".join(out))
    for j in range(34):
        n = np.cumsum(L * (ray == j)) / 1000
        for need in (0, 1, 2, 4, 8, 16):
            if n[-1] < need + 1: break
            i = np.searchsorted(n, need, side="right" if need == 0 else "left"); t = at[max(i - 1, 0)] if need == 0 else at[i]; z = side(j, t, 30); m = (ray == j) & (at > t); m &= np.cumsum(L * m) <= 1500
            if z is None or L[m].sum() < 300: continue
            before = (ray == j) & (at <= t); before &= L[before].sum() - np.cumsum(L * before) < 1000
            rows.append((life, j, need, z[:, 0].mean(), z[:, 0].max(), np.corrcoef(z.T)[0, 1], X[before][:, j].sum() / max(L[before].sum(), 1) * 1000, X[m][:, j].sum() / L[m].sum() * 1000, pay[m].sum() / L[m].sum() * 1000 - np.median(z[:, 1])))
R = np.array([r[1:] for r in rows], float); lives = np.array([r[0] for r in rows])
def within(a, b, m):  # rank correlation, ranks taken within a life; and how often shuffling goals within lives does as well
    r = lambda v: np.concatenate([rankdata(v[m & (lives == l)]) / max((m & (lives == l)).sum(), 1) - .5 for l in MARKS]); x, y = r(a), r(b); g = np.concatenate([np.full((m & (lives == l)).sum(), i) for i, l in enumerate(MARKS)]); c = np.corrcoef(x, y)[0, 1]
    null = [np.corrcoef(np.concatenate([rng.permutation(x[g == i]) for i in range(4)]), y)[0, 1] for _ in range(2000)]; return f"{c:+.2f} (chance {np.mean(np.array(null) >= c):.3f}, {m.sum()} cases)"
print("\nrank correlation within a life with how the goal does over its next 1.5 own practices")
for label, sel in (("no own practice yet", R[:, 1] == 0), ("1 or 2 own practices", (R[:, 1] == 1) | (R[:, 1] == 2)), ("4 to 16", R[:, 1] >= 4)):
    for who, m in (("all goals", sel), ("without the two pitch goals", sel & (R[:, 0] % 17 != 1))):
        if m.sum() < 8: continue
        print(f"  {label}, {who}: its movement from sideways mean {within(R[:, 2], R[:, 6], m)}, sideways best {within(R[:, 3], R[:, 6], m)}" + ("" if (R[m, 1] == 0).all() else f", own last practice {within(R[:, 5], R[:, 6], m)}") + f" | its pay from sideways pay-movement correlation {within(R[:, 4], R[:, 7], m)}")
