"""Pay m + a*theta - k a^2/2 + s*noise, m and theta unknown, act = clipped best act under the exact posterior.
Checks Astra's recursion against direct Bayes, then that Var(theta) stops falling and the loss per turn stays up.
Also: what a drift c*i^-beta in the acts adds to the information on theta."""
import numpy as np
k, s = 1., 1.
r = np.random.default_rng(1)

def recursion_gap(T=60):
    C0 = np.array([[2., .3], [.3, 1.]]); mean0 = np.array([.2, .5])
    m, th = r.multivariate_normal(mean0, C0)
    L = np.linalg.inv(C0); b = L @ mean0; gap = 0.
    for _ in range(T):
        C = np.linalg.inv(L); mu = C @ b
        n = s * s * L[0, 0]; abar = L[0, 1] / L[0, 0]; P = C[1, 1]      # m | theta ~ N(. - abar*theta, s^2/n)
        a = np.clip(mu[1] / k, -1, 1); f = np.array([1, a]); d = a - abar
        S = s * s * (1 + 1 / n) + P * d * d; y = m + a * th + s * r.normal(); z = (y - f @ mu) / S ** .5
        L = L + np.outer(f, f) / s ** 2; b = b + f * y / s ** 2
        C2 = np.linalg.inv(L); mu2 = C2 @ b
        gap = max(gap, abs(1 / C2[1, 1] - 1 / P - d * d / (s * s * (1 + 1 / n))), abs(mu2[1] - mu[1] - P * d * z / S ** .5),
                  abs(L[0, 1] / L[0, 0] - abar - d / (n + 1)))
        if abs(mu[1] / k) < 1:
            v = (1 + 1 / n) * P / (k * S ** .5)
            gap = max(gap, abs((n + 1) * (mu2[1] / k - L[0, 1] / L[0, 0]) - n * d * (1 + v * z)))
    return gap
g = max(recursion_gap() for _ in range(50)); print('recursion gap', g); assert g < 1e-8

N, T, marks = 3000, 100000, (100, 1000, 10000, 100000)
P, mu, n, abar = np.ones(N), np.full(N, .4), .1, np.zeros(N)   # free level: prior variance 10
th = .4 + r.normal(size=N); err = th - mu                       # theta - mean, moved exactly with the truth
opt = np.clip(th / k, -1, 1); top = opt * th - k * opt ** 2 / 2
tot, last = np.zeros(N), 0
lev = r.normal(size=N) * 10 ** .5                               # m; the innovation is computed from the truth
sy, say, sa, saa = np.zeros((4, N))
mlev = np.zeros(N)
for t in range(1, T + 1):
    a = np.clip(mu / k, -1, 1); d = a - abar
    tot += top - (a * th - k * a * a / 2)
    S = s * s * (1 + 1 / n) + P * d * d
    y = lev + a * th + s * r.normal(size=N)
    miss = y - (mlev + a * mu)
    Cm_a = s * s / n + abar ** 2 * P - a * abar * P             # Cov(m, y)
    mlev = mlev + Cm_a / S * miss; mu = mu + P * d / S * miss
    P = 1 / (1 / P + d * d / (s * s * (1 + 1 / n))); abar = abar + d / (n + 1); n += 1
    if t in marks:
        print(t, 'loss/turn since last', ((tot - last).mean() / (t - (prev if t > marks[0] else 0))).round(4),
              'Var(theta) 10/50/90%', np.quantile(P, [.1, .5, .9]).round(4), 'mean', P.mean().round(4),
              'mean sq error', ((th - mu) ** 2).mean().round(4))
        last, prev = tot.copy(), t
assert np.isfinite(tot).all()
for beta in (.25, .5, .75):
    for m in (10 ** 4, 10 ** 6):
        i = np.arange(1, m + 1.); x = i ** -beta; q = ((x - x.mean()) ** 2).sum()
        f = beta ** 2 * m ** (1 - 2 * beta) / ((1 - 2 * beta) * (1 - beta) ** 2) if beta < .5 else np.log(m) if beta == .5 else np.nan
        print('beta', beta, 'n', m, 'sum', q.round(3), 'formula', round(f, 3))
