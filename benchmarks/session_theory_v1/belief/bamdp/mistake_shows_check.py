"""A mistake that shows on the act that made it: one projection a turn bounds the whole life's loss.
Body (moves, never reset): y = a + scale * W phi(x,a) + noise, next place = y + a known drift, charge |y - g(x)|^2.
The agent picks a with its own forecast on target, sees y, and makes the smallest weight change that
fits that row. Theory without noise: sum of charges <= sup|phi|^2 * |W - W0|^2 for every life length.
Hidden hill: the same write, pay with a better act whose worth no row near the habit shows."""
import sys
from multiprocessing import Pool
import numpy as np

def life(arg):
    feats, sigma, writer, T, seed = arg
    r = np.random.default_rng(seed); n = 3
    Om = r.normal(size=(feats, 2 * n)) * .7; ph = r.uniform(0, 2 * np.pi, feats)
    phi = lambda x, a: np.sqrt(2 / feats) * np.cos(Om @ np.r_[x, a] + ph)      # |phi|^2 <= 2
    W = r.normal(size=(n, feats)); W *= .35 / np.linalg.norm(W) * np.sqrt(n)     # same |W| for any size
    Z = np.zeros_like(W); x = np.zeros(n); tot = 0.; out = []; worst = 0.
    P = np.eye(feats) if writer == "bayes" else None                            # prior cov, unit scale
    for t in range(T):
        g = .8 * np.sin(np.arange(n) + .37 * t + x)
        a = g.copy()
        for _ in range(60): a = g - Z @ phi(x, a)                               # contraction: on target under Z
        worst = max(worst, np.abs(a + Z @ phi(x, a) - g).max())
        f = phi(x, a); clean = a + W @ f; y = clean + sigma * r.normal(size=n)
        tot += ((clean - g) ** 2).sum()
        e = y - a - Z @ f
        if writer == "project": Z += np.outer(e, f) / (f @ f)
        else:
            s2 = (sigma / (.35 / np.sqrt(feats))) ** 2                           # noise in units of prior var
            Pf = P @ f; k = Pf / (f @ Pf + s2 + 1e-12); Z += np.outer(e, k); P -= np.outer(k, Pf)
        x = y + .5 * np.sin(1.3 * t + np.arange(n))
        if t + 1 in (100, 1000, 10000): out.append(tot)
    return out, 2 * (W ** 2).sum(), worst

if __name__ == "__main__":
    jobs = [(m, s, w, 10000, 0) for m in (50, 400) for s in (0., .05) for w in ("project", "bayes")]
    jobs += [(4000, 0., "project", 10000, 0)]
    with Pool(5) as p: res = p.map(life, jobs, chunksize=1)
    print("weights/number  noise  write     loss by 100 / 1,000 / 10,000 turns   bound (no noise)  aim error")
    for (m, s, w, *_), (o, b, q) in zip(jobs, res):
        print(f"{m:6d} {s:10.2f}  {w:8s}", " ".join(f"{v:9.4f}" for v in o), f"{b:12.3f} {q:12.1e}")
        if s == 0: assert o[-1] <= b
    # hidden hill: pay -a^2/4 + c*hill(a), hill=0 for a<=.5; habit a=0 forecasts itself perfectly
    hill = lambda a: np.where(a > .5, (a - .5) ** 2 * 8, 0.); A = np.linspace(0, 1, 101)
    c_true, c_hat, loss = 1., 0., 0.
    for t in range(1000):
        a = A[np.argmax(-A**2 / 4 + c_hat * hill(A))]
        err = (c_true - c_hat) * hill(a); loss += (-A**2 / 4 + hill(A)).max() - (-a**2 / 4 + hill(a))
        if hill(a) > 0: c_hat += err / hill(a)
    print(f"hidden hill: forecast error 0 every turn, loss {loss:.0f} in 1,000 turns")
