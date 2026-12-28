"""ACTS_THAT_KEEP_A_SKILL.md.  Run: skill_check.py w d.  The body: cost (a+U)^2 + .1 a^2, h(a) = w min(|a|/d, 1), z = h U' + sqrt(1-h^2) V'.  w told.
Best rule by value iteration on t = h(last act) (the act is opposite the cue, size r in [0,1]); greedy r = t|z|/k from a start t0.
Savings a turn against never moving, cost .25."""
import sys, numpy as np
rng = np.random.default_rng(1); k = 1.1
# |z| law: density (4/pi) sqrt(1-z^2) on [0,1]
q = (np.arange(200) + .5) / 200; pz = np.sqrt(1 - q * q); pz /= pz.sum()
def best(w, d, n=300):
    t = np.linspace(0, w, 101); r = np.linspace(0, 1, 501); h = w * np.minimum(r / d, 1); F = np.zeros_like(t)
    for _ in range(n):
        go = -k * r * r + np.interp(h, t, F)
        G = (2 * (t[:, None] * q)[:, :, None] * r + go).max(2) @ pz; rate = G - F; F = G - G[0]
        if np.ptp(rate) < 1e-9: break
    r_star = r[(2 * (t[:, None] * q)[:, :, None] * r + go).argmax(2)]
    return rate[-1], r_star, t
def live(w, d, t0, T=20000, N=400):
    t = np.full(N, t0); tot = 0.; frac = 0.; late = 0.
    for i in range(T):
        z = np.abs(np.sqrt(rng.uniform(size=N)) * np.cos(rng.uniform(0, 2 * np.pi, N))); r = t * z / k; s = 2 * t * z * r - k * r * r
        tot += s.mean(); late += s.mean() * (i >= T // 2); t = w * np.minimum(r / d, 1)
    return late / (T // 2), (t < 1e-3 * w).mean()
w, d = float(sys.argv[1]), float(sys.argv[2])
b, *_ = best(w, d); g = [live(w, d, x) for x in (0., 1e-6, w)]
print(f'{w:.1f} {d:.2f} | {b:.4f} {b/.25:.2f} | ' + '; '.join(f'{a:.4f} ({f:.2f})' for a, f in g))
