"""Independent exact recheck of commit lookahead. With R pulls left, for each arm a and n = 1..R:
V(a,n) = n*m_a + (R-n)*E[best mean after n imagined pulls of a].  Pull the arm with the best V, then decide again."""
import sys
import numpy as np
from exact import TwoUnknown, OneKnown, evaluate, pick, solve


def predictive(n, k):
    from scipy.special import betaln, gammaln
    s, u = np.arange(n + 1)[:, None], np.arange(n + k + 1)[None]
    x = u - s; ok = (x >= 0) & (x <= k); x = np.where(ok, x, 0)
    logp = gammaln(k + 1) - gammaln(x + 1) - gammaln(k - x + 1) + betaln(s + x + 1, n - s + k - x + 1) - betaln(s + 1, n - s + 1)
    return np.where(ok, np.exp(logp), 0)


H, c = int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else None
P = {}
def value(n, R, other):
    """[s, j]: best over n' of trying an arm with s successes in n pulls, against a rival whose mean is other[j]."""
    m = (np.arange(n + 1) + 1)[:, None] / (n + 2); best = np.full((n + 1, len(other)), -np.inf)
    for k in range(1, R + 1):
        if (n, k) not in P: P[n, k] = predictive(n, k)
        later = (np.arange(n + k + 1) + 1) / (n + k + 2)
        best = np.maximum(best, k * m + (R - k) * (P[n, k] @ np.maximum(later[:, None], other[None])))
    return best

env = OneKnown(H, c) if c else TwoUnknown(H); pol = []
for t in range(H):
    p, R = np.full(env.n1.shape, 0.5), H - t
    for n in range(t + 1):
        if c:
            m = (np.arange(n + 1) + 1) / (n + 2)
            stay = np.maximum(R * c, c + (R - 1) * np.maximum(m, c))
            p[n, : n + 1] = pick(value(n, R, np.array([c]))[:, 0], stay, 1e-10)
        else:
            o = t - n; m1, m2 = (np.arange(n + 1) + 1) / (n + 2), (np.arange(o + 1) + 1) / (o + 2)
            p[n, : n + 1, : o + 1] = pick(value(n, R, m2), value(o, R, m1).T, 1e-10)
    pol.append(p)
print(f"H={H} known={c}: optimal {evaluate(env, solve(env, 'optimal'))['regret']:.4f}  commit lookahead {evaluate(env, pol)['regret']:.4f}")
