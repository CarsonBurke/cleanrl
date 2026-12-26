"""carry_on.py reads the line at a turning known only afterwards. Here nothing from later is used.
For every bare want in every recorded life, when it has A = 1k, 2k, 4k, 8k, 16k own acts: (1) line of its change an act on own acts done, over the later half of its acts; (2) line of pay an act on change an act, over all its stretches of 50 acts or more; (1) read at 2A and 4A gives the change, (2) there the pay. Promised if that's above what the pay self earned in the last 20k acts.
Against it what came: change and pay an act in the own acts from .75 to 1.25 of 2A and of 4A (nan if never lived), and the pay self's level at that time. It paid if it came to .9 of that (rule of drift.py; the pay self learns from the practice, so 'above' would never be met; first scoring, mended after a first run); the second line of the table takes the level at the time of the forecast instead.
(3) the slope of (2) again with the step count beside it as a second cause, to see how much of it is time.
Forecast before running: forward pitch promised at 4A from A = 8k in 3 of the 5 lives where it came to pay, and in 1 or 2 of those where it didn't; other wants promised in under 10%; the slope drops by half or more with time beside it."""
import glob, json, numpy as np
def fit(y, w, *x): X = np.stack([np.ones_like(y), *x], 1); s = np.sqrt(w); return np.linalg.lstsq(X * s[:, None], y * s, rcond=None)[0]
tab = {}
for f in sorted(glob.glob("/home/marvin/Documents/repositories/cleanrl/runs/HalfCheetah-v4__td7_practice_value_*/stretches.jsonl")):
    n = f.split("practice_value_")[1].split("__1__")[0]; W = [json.loads(r) for r in open(f)]
    if len(W) < 200 or "change" not in W[0]: print(n, "skipped,", len(W), "rows"); continue
    st, L, p = (np.array([r[k] for r in W], float) for k in ("step", "steps", "pay")); w = np.array([r["want"] for r in W]); c = np.array([-1 if r["coord"] is None else r["coord"] for r in W]); C = np.array([r["change"] for r in W]); L1 = np.maximum(L, 1); y = p / L1
    broke = st[(y > 45) & (L > 20)]; cut = min(5e5, broke[0] - 1000 if len(broke) else 5e5); me = w[:, 0] > .999
    def level(t): a = (st > t - 20000) & (st <= t) & me; return p[a].sum() / L[a].sum() if L[a].sum() > 300 else np.nan
    print(f"\n{n}: to {st.max() / 1e3:.0f}k, used to {cut / 1e3:.0f}k, pay self at the end {level(min(cut, st.max())):.1f}")
    for co in range(17):
        for sg in (1, -1):
            i = np.where((c == co) & (sg * w[:, 1] > .95) & (st <= cut) & (L >= 50))[0]
            if len(i) < 8: continue
            own = np.cumsum(L[i]); x = sg * C[i, co] / L[i]
            for A in (1e3, 2e3, 4e3, 8e3, 16e3):
                k = np.where(own <= A)[0]
                if own[-1] < A or len(k) < 6: continue
                j = i[k]; h = k[own[k] > A / 2]; t = st[j[-1]]; lev = level(t)
                if len(h) < 3 or not np.isfinite(lev): continue
                g = fit(x[h], L[i[h]], own[h]); b = fit(y[j], L[j], x[k]); bt = fit(y[j], L[j], x[k], st[j] / 1e5); out = []; yes = []
                for m in (2, 4):
                    X = g[0] + g[1] * m * A; P = b[0] + b[1] * X; q = (own > .75 * m * A) & (own <= 1.25 * m * A); q = q if own[-1] >= m * A else q & False
                    if q.any(): xx, yy, ll = np.average(x[q], weights=L[i[q]]), np.average(y[i[q]], weights=L[i[q]]), level(st[i[q]][-1])
                    else: xx = yy = ll = np.nan
                    yes.append(P > lev); out.append(f"{m}A change {1e3 * X:.0f} pay {P:.1f}{'*' if P > lev else ' '} (came {1e3 * xx:.0f}, {yy:.1f}, pay self {ll:.1f})")
                    tab.setdefault((co == 1 and sg == 1, A, m), []).append((n, P > lev, bool(yy > .9 * ll) if np.isfinite(yy) and np.isfinite(ll) else None, P, yy, bool(yy > lev)))
                if (co == 1 and sg == 1) or yes[1]: print(f"  {'+-'[sg < 0]}{co:2d} A {A / 1e3:3.0f}k at {t / 1e3:.0f}k: change {1e3 * np.average(x[h], weights=L[i[h]]):.0f}, slope {b[1] / 1e3:+.3f} with time {bt[1] / 1e3:+.3f}, pay self {lev:.1f} | " + " | ".join(out))
print("\npromised of all; of those lived so far that it can be judged: promised and paid / promised and didn't / not promised and paid / not promised and didn't; miss of the pay an act (median)")
for (pitch, A, m), v in sorted(tab.items(), key=lambda r: (not r[0][0], r[0][1], r[0][2])):
    J = [(a, b) for _, a, b, *_ in v if b is not None]; e = [P - q for _, _, b, P, q, _ in v if b is not None]
    print(f"  {'forward pitch' if pitch else 'other wants  '} A {A / 1e3:3.0f}k {m}A: {sum(bool(r[1]) for r in v):3d} of {len(v):3d} | " + " / ".join(str(sum(bool(a) == q and bool(b) == r for a, b in J)) for q, r in ((1, 1), (1, 0), (0, 1), (0, 0))) + (f" | {np.median(e):+.1f}, absolute {np.median(np.abs(e)):.1f}" if e else ""))
    J = [(a, b) for _, a, u, _, _, b in v if u is not None]; print("      against the pay self at the time of the forecast: " + " / ".join(str(sum(bool(a) == q and b == r for a, b in J)) for q, r in ((1, 1), (1, 0), (0, 1), (0, 0))) + ("" if not pitch else "; promised in " + ", ".join(r[0] for r in v if r[1]) + "; not in " + ", ".join(r[0] for r in v if not r[1])))
