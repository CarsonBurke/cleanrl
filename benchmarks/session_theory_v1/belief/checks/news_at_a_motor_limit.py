"""Acts in [-1,1], pay = m + a th - k a^2/2 + s Z, level and slope unknown (Gaussian belief on both). Two feasible acts of mean c, variance v;
v from the writer's own later mistakes (Astra). Told-body loss in s sqrt T against the certificate. Second learner: same v rule, centre = the belief's mean."""
import numpy as np
from scipy.special import polygamma
k, s = 1., 1.; sm, sth = 2., 1.
def run(T, centre, N=4000, A0=1., seed=0):
    r = np.random.default_rng(seed); th = sth * r.normal(size=N); m = sm * r.normal(size=N); us = th / k
    best = lambda q, lim: (lambda b: b * q - k * b * b / 2)(np.clip(q / k, -lim, lim))
    A = A0 + k * np.arange(1, T + 1); W = polygamma(1, A0 / k + 1 + np.arange(T)) / k ** 2     # no announced end
    u = np.zeros(N); mu = np.zeros((N, 2)); C = np.tile(np.diag([sm ** 2, sth ** 2]), (N, 1, 1)); loss = np.zeros(N)
    WT = W - W[-1]; cert = k / 2 * A0 ** 2 * (sth / k) ** 2 * (A0 ** -2 + WT[0]); terr = []; w = np.polynomial.hermite_e.hermegauss(24); worst = 0.
    for i in range(T):
        sd = np.sqrt(C[:, 1, 1]); phi = sum(best(mu[:, 1] + sd * x, 1.) * p for x, p in zip(w[0], w[1] / w[1].sum()))
        Sb2 = s * s + C[:, 0, 0] + C[:, 1, 1] + 2 * abs(C[:, 0, 1])
        v = np.minimum(1., np.sqrt(Sb2 * k * W[i] / (k + 2 * phi))); lim = np.sqrt(1 - v)
        c = np.clip(u if centre == 'writer' else mu[:, 1] / k, -lim, lim)
        t = np.clip(-C[:, 0, 1] / C[:, 1, 1], -1 + v / (1 + c + 1e-15), 1 - v / (1 - c + 1e-15))
        h = np.sqrt((c - t) ** 2 / 4 + v); ap, am = (c + t) / 2 + h, (c + t) / 2 - h
        worst = max(worst, abs(np.stack([ap, am])).max()); a = np.where(r.random(N) < (c - am) / (ap - am), ap, am)
        y = m + a * th + s * r.normal(size=N); loss += best(th, 1.) - (a * th - k * a * a / 2)
        cert += ((k / 2 + phi) * v + k * WT[i] * Sb2 / (2 * v)).mean()
        est = (a - c) * (y - (mu[:, 0] + t * mu[:, 1])) / v; terr.append((est - th).mean())
        u = u + (est - k * u) / A[i]
        X = np.stack([np.ones(N), a], 1); Cx = np.einsum('nij,nj->ni', C, X); f = s * s + (X * Cx).sum(1)
        mu = mu + Cx * ((y - (X * mu).sum(1)) / f)[:, None]; C = C - Cx[:, :, None] * Cx[:, None, :] / f[:, None, None]
    root = s * T ** .5; out = abs(us) > 1
    assert worst < 1 + 1e-9 and abs(np.mean(terr)) < .1
    return loss.mean() / root, loss[~out].mean() / root, loss[out].mean() / root, cert / root, loss.std() / N ** .5 / root
for centre in ('writer', 'belief'):
    for T in (100, 1000, 5000):
        a, i, o, c, se = run(T, centre); print(f'centre {centre:6s} T {T:5d}: loss/s sqrt T {a:.2f}+-{se:.2f} (best act inside {i:.2f}, past the limit {o:.2f}) <= {c:.2f}')
        assert centre != 'writer' or a < c + 4 * se
