"""Pay m + a*theta - k a^2/2 + s*noise, a in [-1,1], m and theta unknown (nonsingular Gaussian prior), life of T turns.
Act: maximise mu*a - k a^2/2 + n P^2 (a-abar)^2/(2 k V), n turns left, V = s^2(1+1/r); against the plain best guess.
Checks the bound 6 s sqrt(B0 T) + k B0 (3+D^2)/2 on the mean over lives. Loss is against the told best act."""
import numpy as np

def lives(T, k, s, mu0, abar0, P0, r0, N, priced, r):
    P, mu, ab, c = np.full(N, P0), np.full(N, mu0), np.full(N, abar0), r0   # c: count behind the level
    th = mu0 + P0 ** .5 * r.normal(size=N)
    lerr = r.normal(size=N) * (s * s / r0) ** .5                            # error of the level at the centre, given theta
    opt = np.clip(th / k, -1, 1); top = opt * th - k * opt ** 2 / 2
    loss = np.zeros(N)
    for t in range(T):
        n, V = T - t - 1, s * s * (1 + 1 / c)
        w = n * P * P / (k * V) if priced else np.zeros(N)
        q = k - w
        end = np.where(mu - w * ab >= 0, 1., -1.)
        a = np.where(q > 0, np.clip((mu - w * ab) / np.where(q > 0, q, 1), -1, 1), end)
        d = a - ab
        loss += top - (a * th - k * a * a / 2)
        S = V + P * d * d
        # miss of the forecast: level error + (theta-mu) d + noise
        y = lerr + (th - mu) * d + s * r.normal(size=N)
        gain = P * d / S
        # the level at the regressor centre, m + abar*theta, has variance s^2/c and is independent of theta
        lc = lerr - (s * s / c) / S * y
        mu_new = mu + gain * y
        ab_new = ab + d / (c + 1)
        # recentre: error of m + ab_new*theta, whose posterior is again independent of theta
        lerr = lc + (ab_new - ab) * (th - mu_new)
        P = 1 / (1 / P + d * d / V); mu, ab, c = mu_new, ab_new, c + 1
    return loss, P, (th - mu) ** 2

SETTINGS = ((1, 1, .4, 0., 1., .1), (1, 1, 0., 0., 1., .1), (1, .3, .4, 0., 1., .1), (1, 1, 1.5, 1., 1., 1.), (.3, 1, .4, .5, 1., 1.))

def case(job):
    (k, s, mu0, ab0, P0, r0), T, priced = job
    N = 2000 if T < 1e5 else 400
    r = np.random.default_rng([1, SETTINGS.index(job[0]), T, priced])
    L, P, e = lives(T, k, s, mu0, ab0, P0, r0, N, priced, r)
    assert np.isfinite(L).all()
    return L.mean(), L.std() / N ** .5, P.mean(), e.mean()

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(c, T, pr) for T in (100000, 10000, 1000, 100) for c in SETTINGS for pr in (True, False)]
    with ProcessPoolExecutor(6) as ex: out = dict(zip(jobs, ex.map(case, jobs)))
    for c in SETTINGS:
        k, s, mu0, ab0, P0, r0 = c
        D = 1 + max(1, abs(ab0)); B0 = 2 + 8 * (mu0 ** 2 + P0) ** .5 / k
        print(f'k={k} s={s} mean theta={mu0} centre={ab0}')
        for T in (100, 1000, 10000, 100000):
            L, se, P, e = out[c, T, True]; bound = 6 * s * (B0 * T) ** .5 + k * B0 * (3 + D * D) / 2
            assert L < bound
            print(f'  T={T:6d} priced {L:7.1f} (se {se:4.1f}) = {L/(s*T**.5):.2f} s sqrt T | guess {out[c, T, False][0]:8.1f} | bound/loss {bound/L:5.1f} | Var, err^2 at end {P:.4f} {e:.4f}')
