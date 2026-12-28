"""Where a write's harm is paid, by exact sums on small episodic bodies.

1. lambda=1 identity: loss of a life = first gap + sigma-walk errors - two harm tails.
2. Three-route example: no harm on sigma's places, yet every actual next write costs 1.
3. lambda<=1: weights Pr[Bin(n,lam)=j], and the total (HR + sum delta)/lam for safe writes.
"""
import numpy as np
from math import comb

def random_body(r, H, S, A):
    return r.random((H, S, A)), r.dirichlet(np.full(S, .5), (H, S, A)), r.dirichlet(np.ones(S))

def onto(p, x):  # expectation of x[h,s,a] over acts of p
    return (p * x).sum(-1)

def values(g, P, p):
    H, S, _ = g.shape
    U, Q = np.zeros((H + 1, S)), np.zeros_like(g)
    for h in range(H - 1, -1, -1):
        Q[h] = g[h] + P[h] @ U[h + 1]
        U[h] = (p[h] * Q[h]).sum(-1)
    return U, Q

def visits(P, p, m0):
    m = [m0]
    for h in range(len(P)):
        m.append(np.einsum('s,sa,sat->t', m[-1], p[h], P[h]))
    return np.array(m)

def actual_pay(g, P, m0, ways):  # ways[i] acts at age i
    m, tot = m0, 0.
    for h in range(len(g)):
        tot += m @ (ways[h][h] * g[h]).sum(-1)
        m = np.einsum('s,sa,sat->t', m, ways[h][h], P[h])
    return tot

def identity(r):
    H, S, A, E = r.integers(2, 6), 4, 3, 4
    g, P, m0 = random_body(r, H, S, A)
    ways = r.dirichlet(np.full(A, .4), (E * H + 1, H, S))
    sig = r.dirichlet(np.full(A, .4), (H, S))
    Us, _ = values(g, P, sig)
    nu = visits(P, sig, m0)
    UQ = [values(g, P, p) for p in ways]
    loss = sum(m0 @ Us[0] - actual_pay(g, P, m0, ways[e * H:(e + 1) * H]) for e in range(E))
    rhs = m0 @ (Us[0] - UQ[0][0][0])
    for e in range(E):
        m = m0
        for i in range(H):
            t = e * H + i
            U, Q = UQ[t]
            new = ways[t + 1]
            adv = onto(new, Q) - U[:H]
            q = np.zeros((H + 1, S)); tail = np.zeros((H, S))
            for h in range(H - 1, -1, -1):
                tail[h] = np.einsum('sa,sat,t->s', new[h], P[h], q[h + 1])
                q[h] = adv[h] + tail[h]
            assert np.allclose(q, UQ[t + 1][0] - U, atol=1e-12)
            j = H - 1 - i
            if e < E - 1:
                rhs += nu[j] @ (onto(sig, Q)[j] - onto(new, Q)[j]) - nu[j] @ tail[j]
            m = np.einsum('s,sa,sat->t', m, ways[t][i], P[i])
            if i < H - 1:
                rhs -= m @ q[i + 1]
    return abs(loss - rhs)

def three_routes(E=30):
    # places at age 1: X,Y0,Y1,Y2 = 0..3; age 0 act = route; age 1 act 0 pays 0, act 1 pays -1
    H, S, A = 2, 4, 4
    g = np.zeros((H, S, A)); g[1, 1:, 1] = -1
    P = np.zeros((H, S, A, S)); P[0, :, range(4), range(4)] = 1; P[1, :, :, 0] = 1
    m0 = np.eye(S)[0]
    def way(t):
        p = np.zeros((H, S, A)); p[0, :, 1 + t % 3] = 1; p[1, :, 0] = 1
        p[1, 1 + (t - 1) % 3] = np.eye(A)[1]
        return p
    sig = np.zeros((H, S, A)); sig[..., 0] = 1
    nu, gap, worth, paid = visits(P, sig, m0), 0., 0., 0.
    for t in range(2 * E):
        U, Q = values(g, P, way(t))
        worth = max(worth, abs(m0 @ U[0]))
        gap = max(gap, max(abs(nu[h] @ (onto(sig, Q)[h] - onto(way(t + 1), Q)[h])) for h in range(H)))
    for e in range(E):
        paid += actual_pay(g, P, m0, [way(2 * e), way(2 * e + 1)])
    return worth, gap, paid / E

def partial(r, lam):
    H, S, A, E = r.integers(2, 6), 4, 3, 12
    g, P, m0 = random_body(r, H, S, A)
    sig = np.zeros((H, S, A)); U = np.zeros(S)
    for h in range(H - 1, -1, -1):
        Q = g[h] + P[h] @ U; sig[h] = np.eye(A)[Q.argmax(-1)]; U = Q.max(-1)
    Us, _ = values(g, P, sig); nu = visits(P, sig, m0)
    p = np.eye(A)[r.integers(0, A, (H, S))]
    T = E * H; ways = [p]; D = np.zeros((T + 1, H + 1)); d = np.zeros((T, H))
    gaps = lambda U: np.array([nu[h] @ (Us[h] - U[h]) for h in range(H + 1)])
    Uo, Q = values(g, P, p); D[0] = gaps(Uo)
    for t in range(T):
        best = np.eye(A)[Q.argmax(-1)]
        rate = lam * r.random((H, S, 1)) ** .3      # safe everywhere, often short of lam
        new = (1 - rate) * p + rate * best
        d[t] = [max(0, nu[h] @ (lam * onto(sig, Q)[h] + (1 - lam) * Uo[h] - onto(new, Q)[h])) for h in range(H)]
        p = new; ways.append(p); Uo, Q = values(g, P, p); D[t + 1] = gaps(Uo)
    loss = sum(m0 @ Us[0] - actual_pay(g, P, m0, ways[e * H:(e + 1) * H]) for e in range(E))
    pr = lambda n, j: comb(n, j) * lam ** j * (1 - lam) ** (n - j) if j <= n else 0.
    weighted = sum(sum(pr(e * H, j) * D[0, j] for j in range(H)) for e in range(E))
    weighted += sum(d[t, j] * pr(e * H - 1 - t, j) for e in range(E) for t in range(e * H) for j in range(H))
    total = (H * 1. + d.max(1).sum()) / lam
    return loss, weighted, total

r = np.random.default_rng(1)
gap = max(identity(r) for _ in range(60)); print('identity gap', gap); assert gap < 1e-10
w, a, paid = three_routes(); print('routes: worst frozen worth', w, 'gap on sigma', a, 'paid per episode', paid)
assert w == 0 and a == 0 and paid == -1
for lam in (1., .5, .1):
    x = np.array([partial(r, lam) for _ in range(40)])
    assert np.isfinite(x).all() and (x[:, 0] <= x[:, 1] + 1e-9).all() and (x[:, 0] <= x[:, 2] + 1e-9).all()
    print('lam', lam, 'max loss/weighted', (x[:, 0] / x[:, 1]).max(), 'max loss/total', (x[:, 0] / x[:, 2]).max())
