"""Can the roll's pay be carried forward from the early pieces of its practice, by a line in how much it turns? Recorded lives only.
For each life where forward pitch came to pay (rule of drift.py), at 1/8, 1/4, 1/2, 3/4 of its own acts until then: pay an act on turning an act (ranges), over the stretches of the bare want lived so far (50 acts or more, weighted by length).
Line read at the turning reached when it paid (own last 2,000 acts before) and 50-100k acts later, against what the pay self earned in the last 20k acts at the time of the forecast, and at the time it paid.
  own      the want's own stretches                         +start  the same, with the pay an act of the stretch before over the length, as speed is left over
  recent   the last half of them                            all     every stretch of the life in one line (as a claim that reads turning alone would)
Beside it: the most turned so far (90% point), and the turning at which the line meets the pay self.
Would it be promised by itself? The same line for all other bare wants on their own change, read at the same multiple of their 90% point as pitch needed: how many are promised above the pay self, of how many.
Second part: the selves of practice_price (standard step), one line per arm through the checkpoints up to 10k, 20k, 30k, read at 60k.
Forecast before running: own line above the pay self's later level at 1/2 in 2 or 3 of 5 lives, at 1/8 in 0 or 1; 'all' in none; other wants promised as often as pitch or more. Second part: yes at 20k in most of the six."""
import glob, json, os, re, numpy as np
R = "/home/marvin/Documents/repositories/cleanrl/runs/HalfCheetah-v4__td7_practice_value_"; rng = np.random.default_rng(1)
def line(x, y, w, z=None):
    X = np.stack([np.ones_like(x), x] + ([z] if z is not None else []), 1); s = np.sqrt(w)[:, None]; b = np.linalg.lstsq(X * s, y * s[:, 0], rcond=None)[0]; return b
def boot(x, y, w, at, z=None, n=200):
    out = []
    for _ in range(n): i = rng.integers(len(x), size=len(x)); b = line(x[i], y[i], w[i], None if z is None else z[i]); out.append(b[0] + b[1] * at)
    return np.std(out)
def q90(x, w): o = np.argsort(x); return x[o][np.searchsorted(np.cumsum(w[o]), .9 * w.sum())]
for n in ("v3_full", "v5", "v7", "v8", "v11"):
    W = [json.loads(r) for r in open(sorted(glob.glob(R + n + "__1__*"))[-1] + "/stretches.jsonl")]
    st, L, p = (np.array([r[k] for r in W], float) for k in ("step", "steps", "pay")); w = np.array([r["want"] for r in W]); c = np.array([-1 if r["coord"] is None else r["coord"] for r in W]); C = np.array([r["change"] for r in W]); ok = L > 0; L1 = np.maximum(L, 1); y = p / L1
    broke = st[(y > 45) & (L > 20)]; cut = min(5e5, broke[0] - 1000 if len(broke) else 5e5); me = w[:, 0] > .999; pit = (c == 1) & (w[:, 1] > .95); before = np.r_[0, y[:-1]] * np.minimum(50, L1) / L1; x = C[:, 1] / L1
    hit = next(t for t in range(40000, int(cut), 1000) if L[(a := (st > t - 20000) & (st <= t) & pit)].sum() >= 1000 and L[(b := (st > t - 20000) & (st <= t) & me)].sum() >= 300 and p[a].sum() / L[a].sum() >= .9 * p[b].sum() / L[b].sum())
    level = lambda t: (lambda a: p[a].sum() / L[a].sum())((st > t - 20000) & (st <= t) & me)
    own = np.where(pit & (st <= hit))[0]; done = np.cumsum(L[own]); last = own[done > done[-1] - 2000]; at = C[last, 1].sum() / L[last].sum(); late = np.where(pit & (st > hit + 5e4) & (st <= min(cut, hit + 1e5)))[0]; far = C[late, 1].sum() / L[late].sum() if len(late) else np.nan
    print(f"\n{n}: paid at {hit // 1000}k after {done[-1]:.0f} own acts; turned then {1e3 * at:.0f} an episode, {1e3 * far:.0f} later; practice paid {p[last].sum() / L[last].sum():.1f} then, {p[late].sum() / L[late].sum() if len(late) else np.nan:.1f} later; pay self then {level(hit):.1f}")
    for f in (1 / 8, 1 / 4, 1 / 2, 3 / 4):
        i = own[done <= f * done[-1]]; t = st[i[-1]]; k = i[L[i] >= 50]; r = k[len(k) // 2:]; lev = level(t); top = q90(x[k], L[k]); out = []
        for name, j, z in (("own", k, None), ("+start", k, before), ("recent", r, None)):
            b = line(x[j], y[j], L[j], None if z is None else z[j]); add = b[2] * np.average(z[j], weights=L[j]) * 0 if z is not None else 0; e = boot(x[j], y[j], L[j], at, None if z is None else z[j]); out.append(f"{name} slope {b[1] / 1e3:+.3f} at {b[0] + b[1] * at + add:5.1f} ({e:.1f}) later {b[0] + b[1] * far:5.1f}")
            if name == "own": meet = (lev - b[0]) / b[1] if b[1] > 0 else np.nan
        j = np.where((st <= t) & (L >= 50) & (st > 26000))[0]; b = line(x[j], y[j], L[j]); out.append(f"all {b[0] + b[1] * at:5.1f}")
        yes = tot = 0
        for co in range(17):
            for sg in (1, -1):
                m = np.where((c == co) & (sg * w[:, 1] > .95) & (st <= t) & (L >= 50))[0]
                if (co == 1 and sg == 1) or L[m].sum() < 500 or len(m) < 8: continue
                xo = sg * C[m, co] / L[m]; b = line(xo, y[m], L[m]); tq = q90(xo, L[m]); tot += 1; yes += tq > 0 and b[0] + b[1] * tq * max(at / top, 1) > lev
        print(f"  {f:.3f} at {t // 1000:.0f}k: {len(k)} stretches, turned so far {1e3 * np.average(x[k], weights=L[k]):.0f} (90%: {1e3 * top:.0f}), pays {np.average(y[k], weights=L[k]):.1f}, pay self {lev:.1f} | " + " | ".join(out) + f" | meets pay self at {1e3 * meet:.0f} | other wants promised {yes} of {tot}")
print("\nselves of practice_price, +pitch self, line through checkpoints until k, read at 60k's turning (episode sums)")
O = "/var/tmp/infogain/pay/"; g = lambda f: (lambda z: (z["pitch"][0, 6].mean(), z["pay"][0, 6].mean(), z["pay"][0, 0].mean()))(np.load(f)); b1 = g(O + "start_b1.npz")
for a in ("on", "bare", "rays", "back"):
    for r in (1, 2):
        v = {k: g(f"{O}{a}_{r}_{k}.npz") for k in range(10, 61, 10)}; e = v[60]; s = f"  {a} {r}: turned {b1[0]:.0f} -> {e[0]:.0f}, paid {e[1]:.0f} at 60k;"
        for K in (10, 20, 30): q = np.array([b1, *[v[k] for k in range(10, K + 1, 10)]]); b = np.polyfit(q[:, 0], q[:, 1], 1); s += f" to {K}k (turned {q[:, 0].max():.0f}): {np.polyval(b, e[0]):.0f};"
        print(s)
