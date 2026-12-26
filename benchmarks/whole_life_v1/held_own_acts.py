"""Did `held practice` (jobs' lives 307 to 310) live any one want long enough for an early sign to show, and did anything rise where it did?
Reading only, from holds.npz and steps.npy. A window is 100 acts (a unit of the holds; episodes are 1000, so no window crosses one).
1. Own acts by want: holds count for the same want if their w are alike by a cosine of at least C (.95: itself, .85: also its variations, .7: also theirs).
   Greedy: the want with the most acts takes all alike ones, then the next. Beside it v11's lives, by coordinate and sign (bare, and with the rays to pay).
2. For every such want (C .85) with A = 4k, 8k, 16k ... own acts: line of what it moves an act along w on own acts, and of forward turning, over the later half; pay
   on that; read at 2A and 4A as in review/nearreturn/no_hindsight.py. Pay self: its last 5k acts before.
Forecast before running: 2 to 5 wants a life reach 4k with variations, 0 to 2 reach 16k; nothing is promised but by chance, except turning in 308's long hold, whose pay is not promised."""
import glob, json
import numpy as np
R = "/home/marvin/Documents/repositories/cleanrl/runs/HalfCheetah-v4__"
MARKS = (1000, 2000, 4000, 8000, 16000, 32000)
def line(x, y): return np.polyfit(x, y, 1) if np.ptp(x) > 0 else np.array([0., y.mean()])
def greedy(w, n, c):
    cos, left, out = w @ w.T, n > 0, []
    while left.any():
        tot = ((cos >= c) & left[None]) @ n * left; i = int(tot.argmax()); m = (cos[i] >= c) & left; out.append((i, np.where(m)[0])); left = left & ~m
    return out
for life in (307, 308, 309, 310):
    run = sorted(glob.glob(f"{R}whole_life_rec_v1_*_{life}__1__*"))[-1]; z = np.load(run + "/holds.npz"); S = np.load(run + "/steps.npy", mmap_mode="r"); b = int(z["begin"])
    # rows are written one a step; find the row of the first held step rather than trusting an offset
    h = np.asarray(S["hold"]); first = int(np.argmax(h >= 0)); N = (len(h) - first) // 100; sl = slice(first, first + 100 * N)
    H = h[sl].reshape(N, 100); assert (H == H[:, :1]).mean() > .999, "windows cross holds"
    H = H[:, 0]; ep = np.asarray(S["episode"][sl]).reshape(N, 100); whole = (ep == ep[:, :1]).all(1)
    pay = np.asarray(S["pay"][sl]).reshape(N, 100).mean(1); ch = np.asarray(S["change"][sl]).reshape(N, 100, 17).mean(1); broke = np.asarray(S["broke"][sl]).reshape(N, 100).any(1)
    w, spread = z["w"], z["change_spread"]; ok = whole & ~broke; t = first + 100 * np.arange(N) + 100
    n = np.bincount(H[H >= 0], minlength=len(w)) * 100
    print(f"\n{life}: first held row {first} (begin {b}), {len(np.where(n)[0])} holds, {n.sum() / 1e3:.0f}k acts held, windows left out {1 - ok.mean():.4f}")
    print(f"  holds of 2k or shorter: {np.mean(n[n > 0] <= 2000):.2f} of holds, {n[n <= 2000].sum() / n.sum():.2f} of held acts; longest {n.max() / 1e3:.1f}k")
    for c in (.95, .85, .7):
        for upto in (200000, 500000):
            m = np.bincount(H[(H >= 0) & (t <= upto)], minlength=len(w)) * 100; tot = np.array([m[j].sum() for _, j in greedy(w, m, c)])
            print(f"  alike by {c}, by {upto // 1000}k: wants with 1/2/4/8/16/32k own acts: " + " ".join(str(int((tot >= k).sum())) for k in MARKS) + f" | most {np.sort(tot)[::-1][:4] / 1e3}")
    for i, js in greedy(w, n, .85):
        q = np.where(np.isin(H, js) & ok)[0]
        if len(q) < 40: continue
        own = 100. * np.arange(1, len(q) + 1); x = (ch[q] / spread * w[H[q], 1:]).sum(1); turn = 1000 * ch[q, 1]; y = pay[q]; f = w[H[q], 0].mean()
        print(f"  want {i} ({len(js)} holds, {len(q) / 10:.1f}k acts, {t[q[0]] / 1e3:.0f}k to {t[q[-1]] / 1e3:.0f}k; pay part {f:+.2f}, pitch part {w[H[q], 2].mean():+.2f})")
        for A in (4000, 8000, 16000, 32000, 64000, 128000):
            if own[-1] < A: break
            k = own <= A; l = k & (own > A / 2); now = t[q[k][-1]]
            base = np.where((H < 0) & (t <= now) & ok)[0][-50:]; lev = pay[base].mean() if len(base) else np.nan; s = []
            for name, v in (("along w", x), ("turning", turn)):
                g = line(own[l], v[l]); e = v[l] - np.polyval(g, own[l]); se = np.sqrt((e**2).sum() / (l.sum() - 2) / ((own[l] - own[l].mean())**2).sum()); p = line(v[k], y[k]); o = []
                for m in (2, 4):
                    P = np.polyval(p, np.polyval(g, m * A)); a = (own > .75 * m * A) & (own <= 1.25 * m * A) & (own[-1] >= m * A)
                    o.append(f"{m}A {P:.1f}{'*' if P > lev else ''}" + (f" (came {y[a].mean():.1f}, {v[a].mean():.3g})" if a.any() else ""))
                s.append(f"{name} {v[l].mean():.3g} rising by {g[0] / max(se, 1e-12):+.1f} se, pay on it {'; '.join(o)}")
            print(f"    A {A // 1000}k at {now / 1e3:.0f}k: pay {y[l].mean():.1f}, pay self {lev:.1f} | " + " | ".join(s))
print("\nv11 and kin, own acts by coordinate and sign")
for name in ("value_v5", "value_v7", "value_v8", "value_v11", "stack_v1_v11", "stack_v1_v11_stay", "stack_v1_ten_v11", "stack_v1_ten_v11_stay", "stack_v1_uniform", "stack_v1_ten_uniform", "control_v1_fixedshare"):
    f = sorted(glob.glob(f"{R}td7_practice_{name}__1__*"))[-1] + "/stretches.jsonl"; W = [json.loads(r) for r in open(f)]; W = [r for r in W if r["coord"] is not None and r["step"] <= 500000]
    for upto in (200000, 500000):
        s = []
        for bare in (True, False):
            tot = {}
            for r in W:
                if r["step"] <= upto and (not bare or abs(r["want"][1]) > .95): key = (r["coord"], r["want"][1] > 0); tot[key] = tot.get(key, 0) + r["steps"]
            v = np.array(sorted(tot.values(), reverse=True)); top = max(tot, key=tot.get); s.append(" ".join(str(int((v >= k).sum())) for k in MARKS) + f" (most {v[0] / 1e3:.0f}k, on {'+' if top[1] else '-'}{top[0]})")
        print(f"  {name:22} by {upto // 1000}k, bare: {s[0]} | with rays: {s[1]}")
