"""A critic V(s,b) = max_d E_b[g(s,d,theta)] can't see harm in re-choosing ONE act after a row, whatever g is.

Part 2 fits g with the TRUE theta, which no single life shows, so it says nothing about learning g.

1. For any g, any row and either belief: E_b'[g(d(b))] <= max_d E_b'[g(d)].  Pointwise, not on average.
   So E V(b') >= V(b) too when g doesn't depend on the row's landing.
2. Astra's wrong-sign example.  K = 1 or 0, P(K=1|a) = 3/4 - a/2, row Y = G + a theta, last act d = E theta,
   return 2K + 2 d theta - d^2.  Worth of a = 1 over a = 0 through learning: +.5.  Three critics, none sees K:
     free        return on act and act^2
     belief      return on 1, P', m'^2 (reads the belief after the row, no form imposed)
     best mean   g = c0 + c1 d theta + c2 d^2 fitted on what the last act did, then max_d E_b'
"""
import numpy as np

rng = np.random.default_rng(1)
worst = np.inf
for _ in range(20000):                       # finite bodies and acts, arbitrary g
    n, k, o = rng.integers(2, 8), rng.integers(2, 6), rng.integers(2, 5)
    b = rng.dirichlet(np.ones(n)); g = rng.normal(size=(k, n)) * rng.exponential()
    like = rng.dirichlet(np.ones(o), size=n)
    d = (g @ b).argmax()
    joint = b[:, None] * like; p = joint.sum(0); post = joint / p
    gain = (g @ post).max(0) - g[d] @ post
    worst = min(worst, gain.min(), p @ (g @ post).max(0) - (g @ b).max())
assert worst > -1e-12
print(f'1. least worth of using a row, 20,000 arbitrary critics: {worst:.1e}')

N = 4_000_000
a = rng.uniform(size=N); K = rng.uniform(size=N) < .75 - a / 2
theta, noise = rng.normal(size=(2, N))
P = 1 / (1 + a * a); m = a * (a * theta + noise) * P
G = 2 * K + 2 * m * theta - m * m
fit = lambda *f: np.linalg.lstsq(np.stack([np.ones(N), *f], 1), G, rcond=None)[0]
c = fit(a, a * a); free = c[1] + c[2]
c = fit(P, m * m); belief = (c[1] * .5 + c[2] * .5) - c[1]          # P' and E m'^2 at a=1, less a=0
c = fit(m * theta, m * m); best = c[1] ** 2 / (-4 * c[2]) * .5      # max_d c1 d m + c2 d^2
print(f'2. worth of a=1 over a=0, truth +.500: free {free:+.3f}, belief read freely {belief:+.3f}, best of means {best:+.3f}')
print(f'   fitted g: {c[0]:.2f} + {c[1]:.2f} d theta {c[2]:+.2f} d^2   (true body part 2, -1)')
assert free < 0 and belief < 0 < best
