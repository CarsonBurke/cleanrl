"""How far to imagine: tuning-free rules vs best fixed share, J+R credit, Thompson, and simple index baselines.  All exact DP."""
import sys, ctypes, subprocess, pathlib, time
import numpy as np
from scipy.special import betaincinv, betainc
here = pathlib.Path(__file__).parent; H, part = int(sys.argv[1]), sys.argv[2]
so = here / f"q2_{H}_{part}.so"; subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", str(here / "q2.c"), "-o", str(so), "-lm"], check=True)
C = ctypes.CDLL(str(so)); so.unlink()
D, I = np.ctypeslib.ndpointer(np.float64, flags="C"), np.ctypeslib.ndpointer(np.int32, flags="C")
C.two.argtypes = [ctypes.c_int, ctypes.c_int, I, D, D, D]; C.known.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_int, I, D, D, D]; C.gittins.argtypes = [ctypes.c_int, ctypes.c_int, D]
OPT, GREEDY, TS, JR, SHARE, SQRT, FIXK, ETC, INF, KG, ORA, IDX = range(12)
N = H + 1; n, s = np.meshgrid(np.arange(N), np.arange(N), indexing="ij"); ok = s <= n; a, b = (s + 1)[ok].astype(float), (n - s + 1)[ok].astype(float)
names, tab = [], np.zeros((9 if part == 'idx' else 1, N, N, N)) if part == 'idx' else np.zeros(1)
def add(name, f):
    T = tab[len(names)]
    for m in range(1, N):
        keep = n[ok] <= H - m; v = np.zeros(ok.sum()); v[keep] = f(m, a[keep], b[keep], keep); T[m][ok] = v
    names.append(name)
def ogi():
    L = 256; lam = np.linspace(0, 1, L + 1)[:, None]; E = lam * betainc(a, b, lam) + a / (a + b) * (1 - betainc(a + 1, b, lam))
    def f(m, a_, b_, keep):
        g = a_ / (a_ + b_) + (m - 1) * E[:, keep] - m * lam; j = np.clip((g > 0).sum(0) - 1, 0, L - 1); c = np.arange(g.shape[1])
        return (j + g[j, c] / (g[j, c] - g[j + 1, c])) / L
    return f
base = [("optimal", OPT, 0), ("greedy", GREEDY, 0), ("Thompson", TS, 0), ("one-step J+R", JR, 0)]
shares = [("share %g" % x, SHARE, x) for x in (1, .5, .25, .1, .05, .03, .02, .01, .003)] + [("k=1", FIXK, 1), ("k=2", FIXK, 2)]
rules = [("rule sqrt(left)", SQRT, 1), ("rule: k from two-arm test value", ETC, 0), ("rule: k from weaker-arm gain", INF, 0)]
if part == "idx":
    add("optimistic Gittins K=1 (no tuning)", ogi())
    for q in (.6, .7, .8, .9, .95): add(f"quantile {q}", lambda m, a, b, k, q=q: betaincinv(a, b, q))
    add("Bayes-UCB 1-1/t", lambda m, a, b, k: betaincinv(a, b, 1 - 1 / (H - m + 2)))
    add("quantile 1-1/(left+1)", lambda m, a, b, k: betaincinv(a, b, 1 - 1 / (m + 1)))
    C.gittins(H, 400, tab[len(names)]); names.append("finite-horizon Gittins")
P = {"base": base + shares[:4], "sh": shares[4:] + rules[:1], "rule": rules[1:] + [("deterministic best k-step plan", KG, 0), ("ORACLE k per state (ceiling)", ORA, 0)], "idx": [(x, IDX, i) for i, x in enumerate(names)]}[part]
kind = np.array([p[1] for p in P], np.int32); par = np.array([p[2] for p in P], float)
t0 = time.time(); R = []
for c in (None, .4, .6, .8):
    r = np.zeros(len(P)); C.two(H, len(P), kind, par, tab, r) if c is None else C.known(H, c, len(P), kind, par, tab, r); R.append(r)
print(f"H={H} regret   two-unknown  known.4  known.6  known.8   ({time.time()-t0:.0f}s)")
for i, p in enumerate(P): print(f"{p[0]:<36}" + "".join(f"{r[i]:9.3f}" for r in R))
