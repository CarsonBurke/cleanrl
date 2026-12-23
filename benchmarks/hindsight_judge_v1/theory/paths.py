"""Every possible lifetime of a two-arm Bernoulli bandit, one policy = one arm pull = one life.

A lifetime is T base-4 digits (2*arm + outcome), so conditioning on the first k lives is a reshape.
Judges are pseudo-count beliefs: mean_a = (prior + k*s_a) / (2*prior + k*n_a); prior=k=1 is the true posterior."""
import numpy as np


class Paths:
    def __init__(self, T):
        self.T, N = T, 4 ** T
        d = (np.arange(N)[None] // 4 ** np.arange(T - 1, -1, -1)[:, None]) % 4
        self.a, self.r = d // 2, d % 2
        self.n = np.zeros((T + 1, 2, N)); self.s = np.zeros((T + 1, 2, N))
        for t in range(T):
            for i in (0, 1):
                self.n[t + 1, i] = self.n[t, i] + (self.a[t] == i)
                self.s[t + 1, i] = self.s[t, i] + (self.a[t] == i) * self.r[t]
        self.mu = self.judge()

    def judge(self, prior=1.0, k=1.0):
        return (prior + k * self.s) / (2 * prior + k * self.n)

    def at(self, m, arm):
        """m[arm] where arm is realised (0/1 ints)."""
        return np.where(arm == 0, m[0], m[1])

    def outcome_prob(self, theta=None):
        """P(outcomes | arms) factors per life, uniform prior or a fixed world theta."""
        q = [self.at(self.mu[t], self.a[t]) if theta is None else np.where(self.a[t] == 0, *theta) for t in range(self.T)]
        return np.stack([np.where(self.r[t] == 1, q[t], 1 - q[t]) for t in range(self.T)])

    def prob(self, p, theta=None):
        """p[t] = P(arm 0 | history)."""
        L = np.where(self.a == 0, p, 1 - p)
        return L.prod(0) * self.outcome_prob(theta).prod(0)

    def given(self, x, P, t):
        """E[x | first t lives, arm of life t], shape (4^t, 2); nan where unreachable."""
        sh = (4 ** t, 2, 2 * 4 ** (self.T - t - 1))
        w = P.reshape(sh).sum(-1)
        with np.errstate(invalid="ignore"):
            return (x * P).reshape(sh).sum(-1) / w, w


def learners(P):
    """P(arm 0 | history) for each learner."""
    from scipy.special import betaln
    T = P.T
    greedy = np.stack([np.where(np.abs(P.mu[t, 0] - P.mu[t, 1]) < 1e-12, .5, P.mu[t, 0] > P.mu[t, 1]) for t in range(T)])
    tab = {}                                                   # exact P(theta0 > theta1) for integer Beta posteriors
    def win(a0, b0, a1, b1):
        key = (a0, b0, a1, b1)
        if key not in tab:
            tab[key] = sum(np.exp(betaln(a1 + i, b1 + b0) - np.log(b0 + i) - betaln(1 + i, b0) - betaln(a1, b1)) for i in range(a0))
        return tab[key]
    def p0(t):
        key = np.stack([P.s[t, 0], P.n[t, 0], P.s[t, 1], P.n[t, 1]]).astype(int)
        code = key[0] + 20 * key[1] + 400 * key[2] + 8000 * key[3]
        u, inv = np.unique(code, return_inverse=True)
        v = []
        for c in u:
            s0, n0, s1, n1 = c % 20, c // 20 % 20, c // 400 % 20, c // 8000
            v.append(win(int(s0 + 1), int(n0 - s0 + 1), int(s1 + 1), int(n1 - s1 + 1)))
        return np.array(v)[inv]
    ts = np.stack([p0(t) for t in range(T)])
    rng = np.random.default_rng(1)                             # weird: a random coin bias for every distinct history
    weird = np.stack([np.repeat(rng.random(4 ** t), 4 ** (T - t)) for t in range(T)])
    shift = np.full((T, 4 ** T), .5)                           # win-shift, lose-stay
    for t in range(1, T):
        shift[t] = np.where(P.r[t - 1] == 1, P.a[t - 1] == 1, P.a[t - 1] == 0)
    return dict(greedy=greedy, thompson=ts, weird=weird, win_shift=shift)


def self_value(P, m, p, t, u, realised):
    """J under judge m at time u of the self that lived life t."""
    return P.at(m[u], P.a[t]) if realised else p[t] * m[u, 0] + (1 - p[t]) * m[u, 1]


def credit(P, p, t, m=None, realised=True):
    """Claim-3 credit of the arm of life t (0-based).  realised=False judges later selves as mixtures."""
    m = P.mu if m is None else m
    T = P.T
    J = lambda k, u: self_value(P, m, p, k, u, realised or k == t)
    return (T - t) * J(t, t) + sum((T - u) * (J(u, u) - J(u - 1, u)) for u in range(t + 1, T))
