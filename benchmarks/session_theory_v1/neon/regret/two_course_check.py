"""Item 189, exact sums on a small body of known law (no agent, nothing planned).
Two arbitrary courses, each a rule from its own history to act chances; an arbitrary live critic F(history, act).
Checks: (a) J2 - J1 = mu1 L - mu2 L + (mu1 - mu2) D, whole life, V live on each history, 0 at the end.
(b) summed surprise of the mixture forecast <= log(1/prior of truth) along BOTH courses.
(c) the forecast part of D along each course <= range * sqrt(N * log(1/prior) / 2).
(d) the same part squared <= (1/prior - 1) * variance, under the mixture, of pay - V_0 + sum(L + e)."""
import numpy as np
N = 7
def run(seed):
    r = np.random.default_rng(seed)
    ties = r.uniform(.05, .95, (3, 2)); prior = r.dirichlet(np.ones(3)); truth = 0
    # level t holds all histories of length t: arrays indexed by history, children ordered (act, outcome)
    F = [r.normal(size=(4**t, 2)) for t in range(N)]
    rules = [[r.dirichlet(np.ones(2) * .5, 4**t) for t in range(N)] for _ in range(2)]
    V = [f.max(1) for f in F] + [np.zeros(4**N)]
    post = [prior[None]]
    for t in range(N):
        lik = np.stack([1 - ties, ties], -1)                       # tie, act, outcome
        p = (post[t][:, None, None, :] * lik.transpose(1, 2, 0)[None]).reshape(-1, 3)
        post.append(p / p.sum(1, keepdims=True))
    J, Ls, Ds, S, part, osc, sd = [], [], [], [], [], 0., []
    for rule in rules:
        w = wm = np.ones(1); var = 0.; j = l = d = s = q = 0.
        for t in range(N):
            wa = w[:, None] * rule[t]
            P = np.stack([1 - ties[truth], ties[truth]], -1)[None].repeat(4**t, 0)
            m1 = post[t] @ ties; M = np.stack([1 - m1, m1], -1)
            y = np.array([0., 1.]) + V[t + 1].reshape(-1, 2, 2)
            j += (wa * P[..., 1]).sum()
            l += (wa * (V[t][:, None] - F[t])).sum()
            d += (wa * (F[t] - (P * y).sum(-1))).sum()
            s += (wa * (P * np.log(P / M)).sum(-1)).sum()
            q += (wa * ((M - P) * y).sum(-1)).sum()
            osc = max(osc, np.abs(y[..., 1] - y[..., 0]).max())
            var += (wm[:, None] * rule[t] * ((M * y**2).sum(-1) - (M * y).sum(-1)**2)).sum()
            wm = (wm[:, None, None] * rule[t][..., None] * M).reshape(-1)
            w = (wa[..., None] * P).reshape(-1)
        J.append(j); Ls.append(l); Ds.append(d); S.append(s); part.append(q); sd.append(np.sqrt((1 / prior[truth] - 1) * var))
    K = -np.log(prior[truth])
    return abs((J[1] - J[0]) - (Ls[0] - Ls[1] + Ds[0] - Ds[1])), max(S) / K, max(map(abs, part)) / (osc * np.sqrt(N * K / 2)), max(abs(q) / v for q, v in zip(part, sd))
a = np.array([run(s) for s in range(300)])
print('largest identity error', a[:, 0].max())
print('largest surprise / log(1/prior)', a[:, 1].max())
print('largest forecast part / its bound', a[:, 2].max())
print('largest forecast part / its variance bound', a[:, 3].max())
