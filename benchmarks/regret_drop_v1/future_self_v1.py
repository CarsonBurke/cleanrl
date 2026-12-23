"""Exact test: act as a later self you imagine becoming.  Before each pull, imagine k more outcomes of EVERY arm from your own
predictions, update on them, and do what that self would do. k = share * pulls left, so it settles to the best-looking arm at the end.
Unlike "agree with the self I actually become", an imagined self may have tried what no real self did. No bonus, no value estimate."""
import sys
import numpy as np
from scipy.special import betaln, gammaln
from exact import TwoUnknown, OneKnown, solve, evaluate


def predictive(n, k):
    """[s, u]: probability that s successes in n become u in n + k, under a uniform prior."""
    s, u = np.arange(n + 1)[:, None], np.arange(n + k + 1)[None]
    x = u - s; ok = (x >= 0) & (x <= k); x = np.where(ok, x, 0)
    logp = gammaln(k + 1) - gammaln(x + 1) - gammaln(k - x + 1) + betaln(s + x + 1, n - s + k - x + 1) - betaln(s + 1, n - s + 1)
    return np.where(ok, np.exp(logp), 0)


def imagine(env, share):
    H, out = env.H, []
    known = isinstance(env, OneKnown)
    for t in range(H):
        k = int(np.ceil(share * (H - t - 1))); p = np.full(env.n1.shape, 0.5)
        for n in range(t + 1):
            P1 = predictive(n, k); m1 = (np.arange(n + k + 1) + 1) / (n + k + 2)
            if known:
                p[n, : n + 1] = P1 @ ((m1 > env.c + 1e-12) + 0.5 * (np.abs(m1 - env.c) <= 1e-12)); continue
            o = t - n; P2 = predictive(o, k); m2 = (np.arange(o + k + 1) + 1) / (o + k + 2); d = m1[:, None] - m2[None]
            p[n, : n + 1, : o + 1] = P1 @ ((d > 1e-12) + 0.5 * (np.abs(d) <= 1e-12)) @ P2.T
        out.append(p)
    return out


H, c = int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else None
env = OneKnown(H, c) if c else TwoUnknown(H)
print(f"H={H} " + (f"known arm {c}" if c else "two unknown arms"))
for name, pol in [("optimal", solve(env, "optimal")), ("agree with real later self", solve(env, "premise")), ("greedy", solve(env, "greedy")),
                  *[(f"imagined later self, {s}", imagine(env, s)) for s in (1.0, 0.5, 0.25, 0.1, 0.03)]]:
    print(f"  {name:<28}{evaluate(env, pol)['regret']:8.3f}", flush=True)
