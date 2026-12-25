"""Score the fits against CRITERIA.md."""
import json, pickle, sys
import numpy as np
from scipy.stats import norm
from common import HERE, RUNS
tag = sys.argv[1] if len(sys.argv) > 1 else ""; rng = np.random.default_rng(0)
T = pickle.load(open(HERE / "truth.pkl", "rb")); J, se = T["disc"].mean(1), T["disc"].std(1, ddof=1) / T["disc"].shape[1] ** .5; specs = T["specs"]
groups = pickle.load(open(HERE / "groups.pkl", "rb")); grid = np.logspace(-3, 5, 400); G = []; div = tot = 0; cals = []
for gi, g in enumerate(groups):
    if not g["pairs"]: continue
    f = pickle.load(open(HERE / f"fit{tag}_{gi}.pkl", "rb")); m, c = f["main"], f["cal"]; ids = np.array(m["ids"]); beta = {}
    lim = 2 * m["rmax"] / .01; bad_q = ~np.isfinite(m["q"]) | (abs(m["q"]) > lim); div += bad_q.sum(); tot += len(ids)
    for arm in ("D", "D0"):
        cid = np.array(c["ids"]); e = J[cid][:, None] - c["q"][:, None] - grid * c[arm].mean(1)[:, None]; v = (grid * c[arm].std(1, ddof=1)[:, None]) ** 2 + se[cid][:, None] ** 2 + 1
        beta[arm] = grid[(-.5 * np.log(v) - .5 * e ** 2 / v).sum(0).argmax()]
    s = {"mean q": m["q"] - m["q"][0], "distance": -np.log(g["dist"][ids]), "distance (prefix states)": -np.log(g["pdist"][ids]), "action divergence": -g["adiv"][ids]}
    H = {}
    for arm, name in (("D", "priors"), ("D0", "no priors")):
        h = m["q"][:, None] + beta[arm] * m[arm]; H[arm] = h; d = h - h[0]; s[name] = d.mean(1) / (d.std(1, ddof=1) + 1e-6); s[name + " (raw P)"] = (d > 0).mean(1)
    s["priors, spread only"] = (m["D"] - m["D"][0]).std(1)
    G.append(dict(run=g["run"], step=g["step"], ids=ids, s=s, H=H, beta=beta, m=m, dist=g["dist"][ids], conv=np.abs(m["q_hist"][-1] - m["q_hist"][-2]).mean()))
    cals.append(np.abs(J[np.array(c["ids"])] - c["q"]).mean())
def better(g): return np.arange(1, len(g["ids"]), 2)
def wins(g, k, i, j): a, b = g["s"][k][i][:, None], g["s"][k][j][None]; return ((a > b) + .5 * (a == b)).sum(), a.size * b.size
def auc(sample, k): w = np.array([wins(g, k, i, j) for g, i, j in sample]); return w[:, 0].sum() / w[:, 1].sum()
def full(sel=lambda g, i: np.ones(len(i), bool)):
    out = []
    for g in G: i = better(g); i = i[sel(g, i)]; (len(i) > 0) and out.append((g, i, i + 1))
    return out
def boot(base, keys, n=2000):
    by = {}; [by.setdefault(x[0]["run"], []).append(x) for x in base]; rs = list(by); R = {k: [] for k in keys}
    for _ in range(n):
        smp = []
        for r in rng.choice(len(rs), len(rs)):
            cs = by[rs[r]]
            for q in rng.integers(len(cs), size=len(cs)): g, i, j = cs[q]; z = rng.integers(len(i), size=len(i)); smp.append((g, i[z], j[z]))
        for k in keys: R[k].append(auc(smp, k))
    return {k: np.array(v) for k, v in R.items()}
ci = lambda z: "[{:.2f}, {:.2f}]".format(*np.quantile(z, [.025, .975])); keys = list(G[0]["s"]); base = full(); bs = boot(base, keys); res = {}
print(f"groups {len(G)} runs {len({g['run'] for g in G})} pairs {sum(len(i) for _, i, _ in base)} | diverged {div}/{tot} | mean |q change| over last quarter {np.mean([g['conv'] for g in G]):.1f}")
print(f"\n{'score':28}AUC   95%            priors minus this")
for k in keys: d = bs["priors"] - bs[k]; res[k] = auc(base, k); print(f"{k:28}{res[k]:.2f}  {ci(bs[k])}   {res['priors'] - res[k] if 'priors' in res else auc(base,'priors')-res[k]:+.2f} {ci(d)}")
print("\nsupport: truth inside the 32-hypothesis range"); 
for arm, name in (("D", "priors"), ("D0", "no priors")):
    rows = []
    for g in G:
        h, t = g["H"][arm], J[g["ids"]]; ins = (t >= h.min(1)) & (t <= h.max(1)); wid = h.max(1) - h.min(1); i = better(g); rows += [(ins[a], ins[a + 1], ins[0], wid[a], wid[a + 1], t[a] > h[a].max(), h[a].mean() - t[a], h[a + 1].mean() - t[a + 1], t[a] - t[0]) for a in i]
    r = np.array(rows, float); print(f"  {name:10} better {r[:,0].mean():.0%} bad {r[:,1].mean():.0%} incumbent {r[:,2].mean():.0%} | median range width {np.median(r[:,3]):.0f} / {np.median(r[:,4]):.0f} | better above every hypothesis {r[:,5].mean():.0%} | mean forecast error better {r[:,6].mean():+.0f} bad {r[:,7].mean():+.0f} | true gain of better {r[:,8].mean():.0f}")
print("\nstrata (AUC priors | mean q | distance)")
own = lambda g, i: np.array([specs[g["ids"][a]]["run"] == g["run"] for a in i]); rel = np.concatenate([np.log(g["dist"][i] / g["dist"][0]) for g, i, _ in base]); cut = np.quantile(rel, [1/3, 2/3])
S = {"own-run better": own, "other-run better": lambda g, i: ~own(g, i)}
for n, lo, hi in (("nearest third", -9, cut[0]), ("middle third", cut[0], cut[1]), ("farthest third", cut[1], 99)): S[n] = lambda g, i, lo=lo, hi=hi: (np.log(g["dist"][i] / g["dist"][0]) > lo) & (np.log(g["dist"][i] / g["dist"][0]) <= hi)
for n, sel in S.items():
    b = full(sel); z = boot(b, ["priors", "mean q", "distance"], 1000); print(f"  {n:18} n={sum(len(i) for _, i, _ in b):3d}  " + "  ".join(f"{auc(b, k):.2f} {ci(z[k])}" for k in z))
print("\nupside calibration (priors): P(beat incumbent) bin -> fraction that did"); P = np.concatenate([norm.cdf(g["s"]["priors"][1:]) for g in G]); Y = np.concatenate([np.arange(1, len(g["ids"])) % 2 for g in G])
for lo, hi in ((0, .1), (.1, .3), (.3, .7), (.7, .9), (.9, 1.01)): k = (P >= lo) & (P < hi); print(f"  {lo:.1f}-{min(hi,1):.1f}: n={k.sum():3d} " + (f"{Y[k].mean():.2f}" if k.any() else ""))
print("\nper cut: run, step, beta prior/no-prior, truth incumbent, q incumbent, mean |cal error|, AUC priors, AUC q")
for (g, i, j), ce in zip(base, cals): b = [(g, i, j)]; print(f"  {g['run']:9}{g['step']/1e6:5.2f}M {g['beta']['D']:9.3g} {g['beta']['D0']:9.3g} {J[g['ids'][0]]:6.0f} {g['m']['q'][0]:6.0f} {ce:6.0f}  {auc(b,'priors'):.2f} {auc(b,'mean q'):.2f}")
json.dump({k: [res[k], *np.quantile(bs[k], [.025, .975])] for k in keys}, open(HERE / f"result{tag}.json", "w"), indent=1)
