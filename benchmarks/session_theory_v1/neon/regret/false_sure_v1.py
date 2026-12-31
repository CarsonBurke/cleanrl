"""Why does a full covariance grow sure of a wrong line (560) when one spread per input mostly does not?

At 552's saddle (mean m at a right angle to l, length 2.07, c=0, r=.1) the evidence about any third direction is zero
on average (555's curvature), so an honest belief should stop getting surer there. But one row changes the spread
along x by a random factor, and a random factor of mean one still shrinks the log. Claim: that shrinkage is
(x'Px h)^2/2 for the determinant, order k^2 p^2 h^2 over k directions with a full covariance, but
sum_i (p x_i^2 h)^2 / 2, order 3 k p^2 h^2, with one spread per input: about (k+2)/3 times slower.
Then the spread stays larger and the way out, whose rate is spread times curvature, is faster.
Measured: one exact row from spread p I, many rows. rate = mean change of log spread per direction per row,
out = growth per row of a small part of the mean along l. Then p' = p rate(p) from 1/k for n rows, and the
sum of out(p) = log of how much the way out has grown.
Guess: ratio of the rates near (k+2)/3 at small p; summed growth at 8,000 rows below 1 for full, above 3 per input.
"""
import sys
import numpy as np

k, r, L, eps = int(sys.argv[1]), .1, 2.069, .05
rng = np.random.default_rng(1)
z, wz = np.polynomial.hermite_e.hermegauss(60)
wz = wz / wz.sum()
ROWS, REPS = 10_000, 50
ps = np.logspace(-5.5, np.log10(1 / k), 12)
res = np.zeros((REPS, len(ps), 3))
for rep in range(REPS):
    x = rng.standard_normal((ROWS, k))
    xl = x[:, 0]
    y2 = (xl * rng.standard_normal(ROWS) + np.sqrt(r) * rng.standard_normal(ROWS)) ** 2
    xx = (x * x).sum(1)
    for j, p in enumerate(ps):
        s = p * xx
        def write(a):
            u = a[:, None] + np.sqrt(s)[:, None] * z
            v = u * u + r
            lw = -.5 * np.log(v) - .5 * y2[:, None] / v
            W = wz * np.exp(lw - lw.max(1, keepdims=True))
            W /= W.sum(1, keepdims=True)
            m = (W * u).sum(1)
            return m, (W * (u - m[:, None]) ** 2).sum(1)
        a0 = L * x[:, 1]
        m1, s1 = write(a0)
        ratio = s1 / s
        res[rep, j, 0] += np.log(ratio).mean() / k
        res[rep, j, 1] += np.log(1 + p * x * x * ((ratio - 1) / s)[:, None]).mean()
        up, dn = write(a0 + eps * xl)[0] - eps * xl, write(a0 - eps * xl)[0] + eps * xl
        res[rep, j, 2] += (p * xl * (up - dn) / s).mean() / (2 * eps)
se = res.std(0) / REPS ** .5
res = res.mean(0)
print(f"k={k}: spread p | rate full | rate per input | ratio | out / p")
for p, (a, b, o), (ea, eb, eo) in zip(ps, res, se):
    print(f"  {p:.1e} | {a:+.2e}+-{ea:.0e} | {b:+.2e}+-{eb:.0e} | {a/b:5.1f} | {o/p:+.3f}+-{eo/p:.3f}")
for name, col in (("full", 0), ("per input", 1)):
    lp, grown = np.log(1 / k), 0.
    for n in range(1, 32001):
        q = np.interp(lp, np.log(ps), res[:, col])
        grown += np.interp(lp, np.log(ps), res[:, 2])
        lp += q
        if n in (1000, 8000, 32000):
            print(f"  {name:9s} rows {n}: spread {np.exp(lp):.1e}, log growth of the way out {grown:.2f}")
