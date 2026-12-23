"""Free-form belief table f[n, s] = expected payoff after s successes in n observations; situations are Beta(a,b) coins.
Exact large-sample risk (N * mean squared error, averaged over visited histories) of each training target, then a sampled finite-N check.
now:   every observation is itself the payoff.   end: observations are free evidence, one payoff arrives only at the end."""
import sys
import numpy as np
from scipy.special import betaln, gammaln, digamma


def setup(a, b, T):
    lc = lambda n, k: gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    P = [np.exp(lc(n, np.arange(n + 1)) + betaln(a + np.arange(n + 1), b + n - np.arange(n + 1)) - betaln(a, b)) for n in range(T + 1)]
    f = [(a + np.arange(n + 1)) / (a + b + n) for n in range(T + 1)]
    def occ(n, l):                       # [s, s'] probability of s' successes at l given s at n
        s, u = np.arange(n + 1)[:, None], np.arange(l + 1)[None]; x = u - s; k = l - n; ok = (x >= 0) & (x <= k); x = np.where(ok, x, 0)
        return np.where(ok, np.exp(lc(k, x) + betaln(a + s + x, b + n - s + k - x) - betaln(a + s, b + n - s)), 0)
    return P, f, occ, lc


def exact(a, b, T, regime):
    P, f, occ, lc = setup(a, b, T); q = P[T]; S = np.arange(T + 1); out = {}
    last = T - 1 if regime == "now" else T          # the final self that a payoff still follows
    R = {k: [] for k in ("raw", "avg later", "final self", "later self (chained)", "likelihood, any prior", "likelihood, Beta prior")}
    fi = lambda x: None
    # Fisher information for (a, b) from the success count
    g = np.stack([digamma(a + S) - digamma(a + b + T) - digamma(a) + digamma(a + b), digamma(b + T - S) - digamma(a + b + T) - digamma(b) + digamma(a + b)])
    I = (g * q) @ g.T
    if regime == "end":                              # payoff ~ Bernoulli(theta): one extra draw
        q1 = np.concatenate([q * f[T], q * (1 - f[T])]); u, d = S + 1, S; k = T + 1
        gg = np.stack([np.concatenate([digamma(a + x) for x in (u, d)]) - digamma(a + b + k) - digamma(a) + digamma(a + b),
                       np.concatenate([digamma(b + k - x) for x in (u, d)]) - digamma(a + b + k) - digamma(b) + digamma(a + b)]); I = (gg * q1) @ gg.T
    Ii = np.linalg.inv(I)
    for n in range(0, last + 1):
        s = np.arange(n + 1); p = f[n]; v = p * (1 - p); A = a + b + n; m = T - n; O = occ(n, last); fl = f[last]; vl = fl * (1 - fl)
        w = P[n]
        fin = (w[:, None] * O**2 * vl / P[last]).sum() + (w / w * (O @ fl**2 - (O @ fl)**2)).sum()
        if regime == "now":
            R["raw"].append(v.sum()); R["avg later"].append((v * (A + m) / (m * (A + 1))).sum()); R["final self"].append(fin)
            td = 0
            for l in range(n, T):
                Ol = occ(n, l); c = (1 + (T - l - 1) * (np.diff(f[l + 1]) if l + 1 <= T else 0)) / m
                td += (w[:, None] * Ol**2 * (c**2 * f[l] * (1 - f[l]) / P[l])).sum()
            val = lambda: (S[None] - s[:, None]) / m
        else:
            R["raw"].append(v.sum()); R["avg later"].append(v.sum()); R["final self"].append(fin)
            td = (w[:, None] * O**2 * vl / P[T]).sum()
            for l in range(n, T): td += (w[:, None] * occ(n, l)**2 * (np.diff(f[l + 1])**2 * f[l] * (1 - f[l]) / P[l])).sum()
        R["later self (chained)"].append(td)
        x = S[None] - s[:, None]; ok = (x >= 0) & (x <= m); h = np.where(ok, np.exp(lc(m, np.where(ok, x, 0)) + lc(n, s[:, None]) - lc(T, S[None])), 0)
        target = x / m if regime == "now" else f[T][None]
        infl = h * (target - p[:, None]) / w[:, None]; ml = (w[:, None] * infl**2 * q).sum()
        if regime == "end": ml += (w[:, None] * (h / w[:, None])**2 * q * f[T] * (1 - f[T])).sum()
        R["likelihood, any prior"].append(ml)
        grad = np.stack([(b + n - s) / A**2, -(a + s) / A**2]); R["likelihood, Beta prior"].append((w * np.einsum("is,ij,js->s", grad, Ii, grad)).sum())
    return {k: np.array(v) for k, v in R.items()}


def simulate(a, b, T, regime, N, reps, wrong, seed=0):
    g = np.random.default_rng(seed); _, f, _, _ = setup(a, b, T); P = setup(a, b, T)[0]; last = T - 1 if regime == "now" else T; res = {}
    init = lambda n, s: 1 - (1 + s) / (2 + n) if wrong else np.full(s.shape, .5)
    for _ in range(reps):
        th = g.beta(a, b, N); e = (g.random((N, T)) < th[:, None]).astype(float); s = np.c_[np.zeros(N), e.cumsum(1)].astype(int); y = (g.random(N) < th).astype(float)
        est = {}; idx = np.arange(T + 1)
        cnt = [np.bincount(s[:, n], minlength=n + 1) for n in range(T + 1)]
        def fit(n, target): return np.where(cnt[n] > 0, np.bincount(s[:, n], target, minlength=n + 1) / np.maximum(cnt[n], 1), init(n, np.arange(n + 1.)))
        est["raw"] = [fit(n, e[:, n] if regime == "now" else y) for n in range(last + 1)]
        if regime == "now": est["avg later"] = [fit(n, e[:, n:].mean(1)) for n in range(T)]
        F = fit(last, e[:, last] if regime == "now" else y); est["final self"] = [fit(n, F[s[:, last]]) if n < last else F for n in range(last + 1)]
        C = [None] * (last + 1); C[last] = F
        for n in reversed(range(last)): x = C[n + 1][s[:, n + 1]]; C[n] = fit(n, (e[:, n] + (T - n - 1) * x) / (T - n) if regime == "now" else x)
        est["later self (chained)"] = C
        # the same thing with no hindsight label: fit only one-step raw predictions, then roll that model forward
        M = [None] * (last + 1); M[last] = F
        for n in reversed(range(last)):
            up = np.bincount(s[:, n], e[:, n], minlength=n + 1) / np.maximum(cnt[n], 1); d = M[n + 1]
            z = up * d[1:] + (1 - up) * d[:-1]; z = (up + (T - n - 1) * z) / (T - n) if regime == "now" else z; M[n] = np.where(cnt[n] > 0, z, init(n, np.arange(n + 1.)))
        est["raw one-step model, rolled out"] = M
        for k, v in est.items(): res.setdefault(k, []).append(np.mean([(P[n] * (v[n] - f[n])**2).sum() for n in range(last + 1)]))
    return {k: (np.mean(v), np.std(v) / reps**.5) for k, v in res.items()}


if sys.argv[1] == "exact":
    for regime in ("now", "end"):
        print(f"\npayoff {regime}: situations needed relative to the best of raw / avg-later (exact, large sample)\n{'prior':>10}{'T':>5}" + "".join(f"{x:>14}" for x in ("raw", "avg later", "final self", "later chained", "ML any prior", "ML Beta prior")) + "   worst..best chained ratio by n")
        for a, b in ((.5, .5), (1, 1), (5, 5), (20, 20), (1, 9), (100, 100)):
            for T in map(int, sys.argv[2].split(",")):
                R = exact(a, b, T, regime); M = {k: v.mean() for k, v in R.items()}; ref = min(M["raw"], M["avg later"])
                r = R["later self (chained)"] / np.minimum(R["raw"], R["avg later"])
                print(f"{a:>5},{b:<4}{T:>5}" + "".join(f"{v / ref:>14.3f}" for v in M.values()) + f"   {r.max():.2f}..{r.min():.2f}", flush=True)
else:
    regime, a, b, T = sys.argv[2], *map(float, sys.argv[3:5]), int(sys.argv[5]); E = {k: v.mean() for k, v in exact(a, b, T, regime).items()}
    for wrong in (0, 1):
        print(f"\npayoff {regime} Beta({a},{b}) T={T}  N*risk, {'inverted' if wrong else 'neutral'} belief where nothing was seen")
        for N in (10, 30, 100, 300, 1000, 10000):
            r = simulate(a, b, T, regime, N, 400 if N < 5000 else 100, wrong); print(f"N={N:<6}" + "  ".join(f"{k}: {N*v[0]:.3f}+-{N*v[1]:.3f}" for k, v in r.items()), flush=True)
        print("limit   " + "  ".join(f"{k}: {v:.3f}" for k, v in E.items()))
