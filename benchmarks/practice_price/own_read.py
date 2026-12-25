"""Readings of the own-practice forks, as fixed in RESULTS.md. usage: own_read.py [net|aim|pay]"""
import glob, os, re, sys, json, numpy as np
O = os.environ.get("OWN", "/var/tmp/infogain/own/"); what = sys.argv[1] if len(sys.argv) > 1 else "net"; C = 17; name = lambda k: ("+" if k < C else "-") + str(k % C); Z = np.load(O + "past_100.npz"); X = json.load(open(O + "X.json"))["want"]
get = lambda z: z["pay"][1:].mean(1) if what == "pay" else z[what].mean(1); base = get(Z); M, S = {}, {}
for f in glob.glob(O + "*_*_*.npz"):
    arm, seed, k = re.match(r"(\w+?)_(\d)_(\d+)\.npz", os.path.basename(f)).groups(); z = np.load(f); M.setdefault((arm, int(seed)), {})[int(k)] = get(z); S.setdefault((arm, int(seed)), {})[int(k)] = z["pay"][0].mean()
full = {a: v for a, v in M.items() if len(v) == 4}; G = {a: np.mean([v[k] for k in (20, 30, 40)], 0) - base for a, v in full.items()}; arms = {a: [G[b] for b in G if b[0] == a] for a in dict.fromkeys(b[0] for b in G)}
F = {"b": 1, "m": 1 + C, "x": X}; D = [np.array(v) for v in arms.values() if len(v) > 1]
sd = np.sqrt(np.mean([d.var(0, ddof=1) for d in D], 0)) if D else np.full(2 * C, np.nan)  # per want, between two runs of one arm
print(what, "| X =", name(X), "| at the fork:", {name(k): round(float(base[k]), 2) for k in F.values()}, "| arms", {a: len(v) for a, v in arms.items()})
print("pay self's pay at 10/20/30/40k:"); [print(f"  {a[0]:3s}{a[1]}", np.round([v[k] for k in sorted(v)]).astype(int)) for a, v in sorted(S.items())]
for f, k in F.items():
    print(f"\nwant {name(k)}  sd between runs {sd[k]:.2f}; course at 10/20/30/40k per run")
    for a in (f, f + "1", f + "s", f + "0", "d", "a", "e", *[g for g in F if g != f]): print(f"  {a:3s}", " | ".join(" ".join(f"{v[t][k]:7.2f}" for t in sorted(v)) for b, v in sorted(M.items()) if b[0] == a))
    m = lambda a: np.mean([g[k] for g in arms[a]]) if a in arms else np.nan; own, oth = m(f + "1") - m(f + "0"), m(f + "s") - m(f + "0"); print(f"  batches on it: own {own:.2f}, others {oth:.2f}, others/own {oth / own:.2f}, updates alone {m(f + '0'):.2f} | batches even: own {m(f) - m('a'):.2f}, all 34 {m('d') - m('a'):.2f}")
    if all(a in arms for a in (f + "1", f + "s", f + "0")):  # rates per 1000 steps; mean of 20, 30, 40k = 30k steps lived, in the proportions of the whole arm
        lived = lambda a: np.mean([np.array(json.load(open(f"{O}{b[0]}_{b[1]}_own.json"))) for b in G if b[0] == a], 0) / 40000 * 30; pr = lambda a: lived(a)[:-1].sum(); c0 = m(f + "0") / 30; rate = lambda a: (m(a) - c0 * lived(a)[-1]) / pr(a); c1, c2 = rate(f + "1"), rate(f + "s")
        e0 = sd[k] / 30; err = lambda a: np.hypot(sd[k], e0 * lived(a)[-1]) / pr(a); print(f"  rates per 1000 steps: c1 {c1:.3f} (sd {err(f + '1'):.3f}), c2 {c2:.3f} (sd {err(f + 's'):.3f}), c0 {c0:.3f} (sd {e0:.3f}), c2/c1 {c2 / c1:.2f}")
