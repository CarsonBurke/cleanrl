"""Two turns left, habit a0 = centre = clip(mu/k): exact gain of the best first act over staying.
Gain(a) = f(mu, D(a)) - c(a), f(mu,D) = E phi(mu + sqrt(D) Z) - phi(mu). Stay certificate: P sqrt(2(n-1)) <= s max(k,|mu|), n = 2.
Also the exact sum: total loss = n f(mu,P) + E sum [c_t - (n-1-t) f(mu_t, D_t)], here for n = 2 against direct integration."""
import numpy as np
z, w = np.polynomial.hermite_e.hermegauss(120); w = w / w.sum()
phi = lambda t, k: np.where(abs(t) < k, t * t / (2 * k), abs(t) - k / 2)
f = lambda mu, D, k: (phi(mu + np.sqrt(np.maximum(D, 0))[..., None] * z, k) * w).sum(-1) - phi(mu, k)
r = np.random.default_rng(1); worst = -np.inf; ratio_left = np.inf; gap = 0.; certified = left = 0
for _ in range(20000):
    k, s, c = np.exp(r.normal(size=3)); mu = r.normal() * 2 * k
    P = s * max(k, abs(mu)) / 2 * np.exp(r.uniform(-1, 3))
    a0 = np.clip(mu / k, -1, 1); a = np.linspace(-1, 1, 401); V = s * s * (1 + 1 / c)
    D = P * P * (a - a0) ** 2 / (V + P * (a - a0) ** 2)
    cost = phi(mu, k) - a * mu + k * a * a / 2
    g = f(mu, D, k) - cost; best = g.max(); q = 2 ** .5 * P / (s * max(k, abs(mu)))
    if q <= 1: certified += 1; worst = max(worst, best)
    elif best > 1e-9: left += 1; ratio_left = min(ratio_left, q)
    i = r.integers(401)                                   # direct: act a[i], then clipped best act
    th = mu + np.sqrt(P) * z                              # loss told minus lived, averaged
    m1 = mu + np.sqrt(D[i]) * z
    direct = 2 * (phi(th, k) * w).sum() - (a[i] * mu - k * a[i] ** 2 / 2) - (phi(m1, k) * w).sum()
    gap = max(gap, abs(direct - (2 * f(mu, np.array(P), k) + cost[i] - f(mu, D[i:i + 1], k)[0])) / (1 + abs(direct)))
print('certified cases', certified, 'largest gain over staying there', worst)
print('cases that leave', left, 'smallest sqrt2 P/(s max(k,|mu|)) among them', round(ratio_left, 3)); print('sum identity gap', gap)
assert worst < 1e-9 and gap < 1e-9
