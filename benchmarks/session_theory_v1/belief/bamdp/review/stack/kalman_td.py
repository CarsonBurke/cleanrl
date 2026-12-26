"""Is it the surprise that keeps plain Kalman TD from trying? The world and keys of jobs 47712 and 47714 (occasions of 10 acts, a try pays 1 or 0, the sure act .6; keys show what is known), more lives, longer, more sizes of noise v (doubt at birth 1; only v / doubt counts).
own: write along the act's key. diff: along key less the next key as it came. foretold: along key less the *mean* next key; it differs from diff at the first try only, so what it changes is the surprise's doing."""
import sys, numpy as np
R, T, E = 1000, 10, 1000
def run(kind, v, bayes, rng):
    f, D = 3, 12; W = np.zeros((R, D)); idx = lambda i, j, a: (i * f + j) * 2 + a; r_ = np.arange(R)
    if bayes:                                   # the claims of `holds`: right wherever the Bayes life comes
        for a, (A, B) in enumerate([([.8, -.2, .4], [.3, .3, 0.]), ([.8, -.2, .4], [.5, -.5, 1.])]):
            for j in range(3): W[:, idx(0, j, a)] = A[j]; W[:, idx(1, j, a)] = B[j]
    else: W[:, :2] = 1; W[:, idx(1, 0, 0)] = W[:, idx(1, 0, 1)] = 1
    P = np.tile(np.eye(D), (R, 1, 1)); pay = np.zeros((E, R)); err = np.zeros((E, R)); first = np.zeros((E, R))
    def keys(n, c, m):
        rd = np.stack([np.ones(R), c, m], 1); K = np.zeros((R, 2, D))
        for a in range(2):
            for j in range(f): K[:, a, idx(0, j, a)] = n * rd[:, j]; K[:, a, idx(1, j, a)] = rd[:, j]
        return K
    def best(n, c, m):
        K = keys(n, c, m); Q = np.einsum('rad,rd->ra', K, W); b = Q.argmax(1); return K[r_, b], Q[r_, b]
    for e in range(E):
        good = rng.random(R) < .5; c = np.zeros(R); m = np.zeros(R)
        for n in range(T - 1, -1, -1):
            K = keys(n, c, m); Q = np.einsum('rad,rd->ra', K, W); a = np.argmax(Q + 1e-9 * rng.random(Q.shape), 1); x = K[r_, a]
            r = np.where(a == 1, good * 1.0, .6); new = (a == 1) & (c == 0); c = np.where(a == 1, 1., c); m = np.where(a == 1, good * 1.0, m)
            if n == T - 1: first[e] = a
            t = r.copy(); d = x.copy()
            if n:
                x2, q2 = best(n - 1, c, m); t += q2
                if kind != 'own': d = x - x2
                if kind == 'foretold' and new.any():
                    o, _ = best(n - 1, c, np.where(new, 1 - m, m)); d = np.where(new[:, None], x - (x2 + o) / 2, d)
            u = t - Q[r_, a]; Pd = np.einsum('rij,rj->ri', P, d); s = v + (d * Pd).sum(1)
            W += (u / s)[:, None] * Pd; P -= Pd[:, :, None] * Pd[:, None, :] / s[:, None, None]
            pay[e] += r; err[e] += u * u
    q = np.einsum('rad,rd->ra', keys(T - 1, np.zeros(R), np.zeros(R)), W)
    return pay, err, first, q
kind = sys.argv[1]; b = [(0, 1), (1, 5), (5, 20), (20, 100), (100, 300), (300, 1000)]
print('Bayes 7.7, never 6.0; occasions', b)
for bayes in (0, 1):
    for v in (.1, 1., 10., 100., 1000.):
        pay, err, fi, q = run(kind, v, bayes, np.random.default_rng(1)); l = pay[300:].mean(0)
        print(f"{kind:8} {'at Bayes' if bayes else 'high    '} v {v:<6} pay", *[f'{pay[i:j].mean():5.2f}' for i, j in b], f'(+-{l.std() / R ** .5:.2f}) | try first', *[f'{fi[i:j].mean():.2f}' for i, j in b], f'| lives trying first at the end {(fi[-20:].mean(0) > .5).mean():.2f} | err', *[f'{err[i:j].mean():5.2f}' for i, j in b], f'| start claims sure {q[:, 0].mean():.2f} try {q[:, 1].mean():.2f}', flush=True)
