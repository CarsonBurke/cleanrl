"""Exact (dynamic-programming) tests of hindsight objectives on Bernoulli bandits, uniform priors, H pulls.

mu_t: posterior means at pull t.  J_t = max mu_t: what the current self would score per pull if it stopped learning.
Identity 1: E[score] = H*E[J_H] - E[regret the newest self feels about the life].
Identity 2: E[score] = H*J_0 + sum_t E[dW_t],  dW_t = mu_t[a_t] + (H-t-1) J_{t+1} - (H-t) J_t.
Policies: premise   p_t = E[newest self's action | b_t]  (self-consistent)
          bliss     minimise only the regret the newest self feels
          drop(l)   maximise dW_t + l * (future dW); l=0 is one-step, l=1 is the exact Bayes-adaptive optimum."""
import numpy as np


class TwoUnknown:
    """State arrays are indexed [n1, s1, s2] at time t, with n2 = t - n1."""
    def __init__(self, H):
        self.H, self.best = H, 2 / 3
        self.n1, self.s1, self.s2 = np.meshgrid(*(np.arange(H + 2),) * 3, indexing="ij")

    def mu(self, t):
        n2 = np.maximum(t - self.n1, 0)
        ok = (self.n1 <= t) & (self.s1 <= self.n1) & (self.s2 <= n2)
        return np.where(ok, (self.s1 + 1) / (self.n1 + 2), 0.5), np.where(ok, (self.s2 + 1) / (n2 + 2), 0.5)

    def after(self, t, X):
        m1, m2 = self.mu(t)
        P = np.pad(X, ((0, 1),) * 3, mode="edge")
        return (m1 * P[1:, 1:, :-1] + (1 - m1) * P[1:, :-1, :-1], m2 * P[:-1, :-1, 1:] + (1 - m2) * P[:-1, :-1, :-1])


class OneKnown:
    """Arm 1 is unknown, arm 2 pays exactly c.  State arrays are indexed [n1, s1]."""
    def __init__(self, H, c):
        self.H, self.c = H, c
        self.best = c + (1 - c) ** 2 / 2
        self.n1, self.s1 = np.meshgrid(*(np.arange(H + 2),) * 2, indexing="ij")

    def mu(self, t):
        ok = (self.n1 <= t) & (self.s1 <= self.n1)
        return np.where(ok, (self.s1 + 1) / (self.n1 + 2), 0.5), np.full(self.n1.shape, self.c)

    def after(self, t, X):
        m1, _ = self.mu(t)
        P = np.pad(X, ((0, 1),) * 2, mode="edge")
        return m1 * P[1:, 1:] + (1 - m1) * P[1:, :-1], X


def pick(q1, q2, tol=1e-12):
    return np.where(np.abs(q1 - q2) < tol, 0.5, (q1 > q2).astype(float))


def solve(env, kind, lam=1.0):
    """Returns p_t(arm 1) for t = 0..H-1."""
    H, out = env.H, [None] * env.H
    m1, m2 = env.mu(H)
    J = np.maximum(m1, m2)
    X = {"optimal": 0 * J, "greedy": 0 * J, "bliss": -H * J, "drop": 0 * J, "premise": pick(m1, m2)}[kind]
    for t in reversed(range(H)):
        m1, m2 = env.mu(t)
        x1, x2 = env.after(t, X)
        if kind == "greedy":
            out[t] = pick(m1, m2)
        elif kind == "premise":
            d = 1 - x1 + x2
            out[t] = X = np.where(d < 1e-12, 0.5, x2 / np.maximum(d, 1e-12))
        else:
            if kind == "drop":
                Jn, Jt = np.maximum(*env.mu(t + 1)), np.maximum(m1, m2)
                j1, j2 = env.after(t, Jn)
                q1 = m1 + (H - t - 1) * j1 - (H - t) * Jt + lam * x1
                q2 = m2 + (H - t - 1) * j2 - (H - t) * Jt + lam * x2
            else:
                q1, q2 = m1 + x1, m2 + x2
            out[t], X = pick(q1, q2), np.maximum(q1, q2)
    return out


def thompson(env, grid=600):
    x = (np.arange(grid) + 0.5) / grid
    from scipy.stats import beta
    H = env.H
    pdf = np.zeros((H + 1, H + 1, grid)); cdf = np.zeros_like(pdf)
    for n in range(H + 1):
        for s in range(n + 1):
            pdf[n, s] = beta.pdf(x, s + 1, n - s + 1) / grid; cdf[n, s] = beta.cdf(x, s + 1, n - s + 1)
    out = []
    for t in range(H):
        p = np.full(env.n1.shape, 0.5)
        for n in range(t + 1):
            p[n, : n + 1, : t - n + 1] = pdf[n, : n + 1] @ cdf[t - n, : t - n + 1].T
        out.append(p)
    return out


def evaluate(env, policy):
    H = env.H
    J = np.maximum(*env.mu(H))
    score, skill = 0 * J, J
    for t in reversed(range(H)):
        m1, m2 = env.mu(t); p = policy[t]
        a, b = env.after(t, score); score = p * (m1 + a) + (1 - p) * (m2 + b)
        a, b = env.after(t, skill); skill = p * a + (1 - p) * b
    i = (0,) * score.ndim
    return dict(regret=H * env.best - score[i], newest_skill=skill[i], felt=H * skill[i] - score[i])


def table(title, env, extra=()):
    print(f"\n{title}\n{'policy':<12}{'true regret':>12}{'newest skill':>14}{'felt regret':>13}")
    rows = [("optimal", solve(env, "optimal")), ("premise", solve(env, "premise")), ("bliss", solve(env, "bliss")),
            ("greedy", solve(env, "greedy")), *[(f"drop {l}", solve(env, "drop", l)) for l in (0, 0.5, 0.9, 0.99, 1.0)], *extra]
    for name, pol in rows:
        r = evaluate(env, pol)
        print(f"{name:<12}{r['regret']:>12.3f}{r['newest_skill']:>14.4f}{r['felt']:>13.3f}")


def credit(H=60, lives=200_000, seed=1, mix=0.3):
    """How well does each single-life credit signal track the exact lifetime advantage of the action taken?
    Behaviour: mix*uniform + (1-mix)*greedy, a self that still has something to learn."""
    env = TwoUnknown(H)
    pol = [mix * 0.5 + (1 - mix) * g for g in solve(env, "greedy")]
    V = np.zeros(env.n1.shape); adv = [None] * H; Vs = [None] * H + [V]
    for t in reversed(range(H)):
        m1, m2 = env.mu(t); a, b = env.after(t, V)
        q1, q2 = m1 + a, m2 + b; V = pol[t] * q1 + (1 - pol[t]) * q2; adv[t] = (q1 - V, q2 - V); Vs[t] = V
    rng = np.random.default_rng(seed); th = rng.random((lives, 2))
    n = np.zeros((lives, 2), int); s = np.zeros((lives, 2), int); L = np.arange(lives)
    B = np.zeros((H + 1, lives)); A, R, P, E = (np.zeros((H, lives)) for _ in range(4)); A = A.astype(int)
    for t in range(H):
        ix = (n[:, 0], s[:, 0], s[:, 1]); p = pol[t][ix]
        a = (rng.random(lives) >= p).astype(int); r = rng.random(lives) < th[L, a]
        A[t], R[t], P[t] = a, r, p; B[t] = Vs[t][ix]; E[t] = np.where(a == 0, adv[t][0][ix], adv[t][1][ix])
        n[L, a] += 1; s[L, a] += r
    MU = (s + 1) / (n + 2)                                      # the newest self's beliefs
    took = np.stack([MU[L, A[t]] for t in range(H)])            # its view of each old action
    selfJ = np.stack([P[t] * MU[:, 0] + (1 - P[t]) * MU[:, 1] for t in range(H)] + [MU.max(1)])  # and of each old self
    left = (H - np.arange(H))[:, None]
    togo = lambda x: np.cumsum(x[::-1], 0)[::-1]
    dW = took + (left - 1) * selfJ[1:] - left * selfJ[:-1]
    def trace(l, d=dW):
        out, acc = np.zeros_like(d), 0
        for t in reversed(range(H)): acc = d[t] + l * acc; out[t] = acc
        return out
    signals = {"raw reward-to-go": togo(R), "  judged by newest self": togo(took), **{f"regret drop, trace {l}": trace(l) for l in (0, 0.5, 0.9, 1.0)},
               **{f"perfect critic, trace {l}": trace(l, R + B[1:] - B[:-1]) for l in (0, 0.9, 1.0)}}
    print(f"\nCredit from single lives vs exact lifetime advantage (H={H})\n{'signal':<26}{'corr':>8}{'lives needed':>14}{'slope':>8}")
    base = None
    for k, x in signals.items():
        x = x - x.mean(1, keepdims=True); e = E
        c = (x * e).mean() / np.sqrt((x**2).mean() * (e**2).mean()); base = base or c
        print(f"{k:<26}{c:>8.4f}{(base / c) ** 2:>13.3f}x{(x * e).mean() / (e**2).mean():>8.3f}")


if __name__ == "__main__":
    import sys
    part = sys.argv[1]
    if part == "two":
        H = int(sys.argv[2]); env = TwoUnknown(H)
        table(f"Two unknown arms, H={H}", env, [("thompson", thompson(env))])
    elif part == "known":
        H, c = int(sys.argv[2]), float(sys.argv[3])
        table(f"One unknown arm vs one known to pay {c}, H={H}", OneKnown(H, c))
    else:
        credit()
