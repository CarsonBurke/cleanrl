"""Item 38 in numbers: small bodies of known law, loss against a told best controller found by exact search over a grid.
v+ = lam v + d(s) + a'B(s)theta, pay v+ - c|a|^2/2, a in the box; s moves by the sign pattern of the act."""
import itertools
import numpy as np

rng, worst, tight, broke = np.random.default_rng(0), np.inf, [], 0
c, T, n, p, k = 1.0, 6, 3, 2, 3          # turns, places, motors, unknowns
grid = np.array(list(itertools.product(np.linspace(-1, 1, 5), repeat=p)))
for trial in range(3000):
    lam, B, d = rng.uniform(0, .95), rng.normal(size=(n, p, k)) * rng.uniform(.1, 1.5), rng.normal(size=n) * rng.uniform(0, 1)
    go, th = rng.integers(0, n, (n, 2 ** p)), rng.normal(size=k)
    w = np.array([sum(lam ** j for j in range(T - t)) for t in range(T)])
    to = lambda s, a: go[s, int((a > 0) @ (2 ** np.arange(p)))]
    f = lambda t, s, a, q: w[t] * d[s] + a @ (w[t] * B[s] @ q) - c * (a @ a) / 2
    M = np.array([[f(t, s, np.clip(w[t] * B[s] @ th / c, -1, 1), th) for s in range(n)] for t in range(T)])
    # told: exact over places, each act pattern's best act on its closed cell bounds it from above
    V = np.zeros(n)
    for t in range(T - 1, -1, -1):
        new = np.empty(n)
        for s in range(n):
            g, best = w[t] * B[s] @ th / c, []
            for pat in itertools.product((0, 1), repeat=p):
                a = np.clip(g, np.where(pat, 0, -1), np.where(pat, 1, 0))
                best.append(f(t, s, a, th) + V[go[s, int(np.array(pat) @ (2 ** np.arange(p)))]])
            new[s] = max(best)
        V = new
    s, m, P, got, D, H = 0, np.zeros(k), np.eye(k), 0., 0., np.zeros((k, k))
    for t in range(T):
        A = w[t] * B[s]
        a = np.clip(A @ m / c, -1, 1)
        got += f(t, s, a, th); D += M[t].max() - M[t].min(); H += P @ A.T @ A @ P
        K = a @ B[s] @ P
        if K @ K > 1e-18:
            m = m + K * (a @ B[s] @ (th - m)) / (K @ K); P = P - np.outer(K, K) / (K @ K)
        s = to(s, a)
    bound = D + th @ H @ th / (2 * c)
    slack = bound - (V[0] - got); worst = min(worst, slack); broke += slack < -1e-9; tight.append((V[0] - got) / bound)
print(f"3000 bodies, broken {broke}, least slack {worst:.3g}, loss over bound: median {np.median(tight):.2f}, largest {max(tight):.2f}")
