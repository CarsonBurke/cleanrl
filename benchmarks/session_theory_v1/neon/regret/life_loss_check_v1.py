"""Total prediction loss over a life, no noise: does carrying a belief save more than a factor two?

y = w.x, w ~ N(0, I_K), x ~ N(0, diag(s)), s_i ~ i^-a, sum(s) = 1.
Projection slope with fixed gain shape M: e -= M x (x.e) / (x.M x).
Identity checked: sum of (x.e)^2/(x.M x) = e0.M^-1.e0 - eT.M^-1.eT, whatever the rows are.
Forecasts: plain slope K; best M (S^-1/2) about (sum sqrt s)^2; Bayes about sum i s_i.
"""
import sys
import numpy as np

K, LIVES, ROWS = 100, 60, 4000
a = float(sys.argv[1])
rng = np.random.default_rng(1)
s = np.arange(1, K + 1.0) ** -a
s /= s.sum()
w = rng.standard_normal((LIVES, K))
shapes = {"plain": np.ones(K), "S^-1/2": s ** -.5}
rates = (.35, .5, .75, 1.0)
err = {(m, c): w.copy() for m in shapes for c in rates}
tot = {q: 0. for q in err}
scaled = {m: np.zeros(LIVES) for m in shapes}
full, P, tfull = w.copy(), np.broadcast_to(np.eye(K), (LIVES, K, K)).copy(), 0.
diag, d, tdiag = w.copy(), np.ones((LIVES, K)), 0.
marks = (100, 400, ROWS)
print(f"a={a} forecasts: plain {K}, S^-1/2 {np.sqrt(s).sum()**2:.1f}, Bayes ~{(np.arange(1, K+1)*s).sum():.1f}")
for n in range(1, ROWS + 1):
    x = rng.standard_normal((LIVES, K)) * np.sqrt(s)
    for (m, c), e in err.items():
        r = (x * e).sum(1)
        g = shapes[m] * x
        v = (g * x).sum(1)
        tot[m, c] += (r * r).mean()
        if c == 1.0:
            scaled[m] += r * r / v
        e -= c * g * (r / v)[:, None]
    if n <= K:
        g = np.einsum("lij,lj->li", P, x)
        v = (g * x).sum(1)
        r = (x * full).sum(1)
        tfull += (r * r).mean()
        full -= g * (r / v)[:, None]
        P -= g[:, :, None] * g[:, None, :] / v[:, None, None]
    g = d * x
    v = (g * x).sum(1)
    r = (x * diag).sum(1)
    tdiag += (r * r).mean()
    diag -= g * (r / v)[:, None]
    d -= g * g / v[:, None]
    if n in marks:
        best = {m: min((tot[m, c], c) for c in rates) for m in shapes}
        print(f"a={a} rows={n}: full {tfull:.2f}  own spreads {tdiag:.2f}  " +
              "  ".join(f"{m} {t:.2f} (rate {c})" for m, (t, c) in best.items()), flush=True)
for m, M in shapes.items():
    gap = scaled[m] - ((w ** 2 - err[m, 1.0] ** 2) / M).sum(1)
    print(f"a={a} identity gap {m}: {np.abs(gap).max():.1e}")
