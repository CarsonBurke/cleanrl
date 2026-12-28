"""Grade a step by own pay less the critic's reading of own act noise (Astra's identity), exact sums.

L = G - v0(S0) - sum_i [f(S_i, A_i) - E_a f(S_i, a)], under the old rule p and the new rule q, for ANY f, v0.
Claims: E_q L - E_p L = J_q - J_p; Var L = Var(V0 - v0) + sum_i E Var_a(Q_i - f_i).
Random sure bodies, every walk listed out.  The sum of old advantages alone is graded beside it.
"""
from itertools import product

import numpy as np

rng = np.random.default_rng(1)
H, NS, NA = 4, 4, 3


def worth(pi, r, nx):
    V, Q = np.zeros((H + 1, NS)), np.zeros((H, NS, NA))
    for h in reversed(range(H)):
        Q[h] = r + V[h + 1][nx]
        V[h] = (pi[h] * Q[h]).sum(1)
    return V, Q


def walks(pi, r, nx, start, f, v0):
    P, G, L = [], [], []
    for s0 in range(NS):
        for acts in product(range(NA), repeat=H):
            s, p, g, c = s0, start[s0], 0., 0.
            for h, a in enumerate(acts):
                p *= pi[h, s, a]
                g += r[s, a]
                c += f[h, s, a] - pi[h, s] @ f[h, s]
                s = nx[s, a]
            P.append(p); G.append(g); L.append(g - v0[s0] - c)
    P, G, L = map(np.array, (P, G, L))
    return P, G, L


gap = vgap = 0.
flips = 0
for _ in range(200):
    r, nx = rng.normal(size=(NS, NA)), rng.integers(NS, size=(NS, NA))
    p = rng.dirichlet(np.ones(NA) * 2, size=(H, NS))
    q = .9 * p + .1 * rng.dirichlet(np.ones(NA), size=(H, NS))
    start = rng.dirichlet(np.ones(NS))
    Vp, Qp = worth(p, r, nx)
    Vq, Qq = worth(q, r, nx)
    f, v0 = Qp + rng.normal(size=Qp.shape) * rng.choice((0, .3, 3)), Vp[0] + rng.normal(size=NS)
    m = {}
    for k, pi, V, Q in (("p", p, Vp, Qp), ("q", q, Vq, Qq)):
        P, G, L = walks(pi, r, nx, start, f, v0)
        m[k] = P @ L
        var, d, occ = P @ L ** 2 - m[k] ** 2, V[0] - v0, start.copy()
        want = start @ d ** 2 - (start @ d) ** 2
        for h in range(H):
            e = Q[h] - f[h]
            want += occ @ ((pi[h] * e ** 2).sum(1) - (pi[h] * e).sum(1) ** 2)
            occ = np.bincount(nx.ravel(), (occ[:, None] * pi[h]).ravel(), NS)
        vgap = max(vgap, abs(var - want))
    true = start @ (Vq[0] - Vp[0])
    gap = max(gap, abs(m["q"] - m["p"] - true))
    occ, plain = start.copy(), 0.
    for h in range(H):
        plain += occ @ ((q[h] - p[h]) * f[h]).sum(1)
        occ = np.bincount(nx.ravel(), (occ[:, None] * q[h]).ravel(), NS)
    flips += plain * true < 0
print(f"200 bodies, critics right to badly wrong: bias {gap:.1e}, spread formula off by {vgap:.1e}")
print(f"summing the old critic's advantages alone has the wrong sign in {flips} of 200")
assert gap < 1e-12 and vgap < 1e-11
