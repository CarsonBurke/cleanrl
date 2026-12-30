"""Exact check of the recurring-offers lower bound (NOTES_RULE (126)-(128)) and locks (129).
Pay scale known to be 1, two possible landing laws (1 +- eps)/2, prior 2/5. The log odds move by one
step per active row, so the Bayes value is a finite sum over an integer. No sampling."""
import sys
import numpy as np


def gap(n, eps, al, p0=0.4):
    w = 1 - 2 * al
    k = np.arange(-n - 1, n + 2)
    p = 1 / (1 + (1 - p0) / p0 * np.exp(-k * np.log((1 + eps) / (1 - eps))))
    up = (1 + eps * (2 * p - 1)) / 2
    unit = w * eps / 2                                   # normalisation of U
    bad = (-1 + up) / unit                               # active on the unfavourable kind
    U = np.zeros(len(k)); G = np.zeros(len(k)); worst = np.inf
    for m in range(1, n + 1):
        act = lambda V: up * np.r_[V[1:], V[-1]] + (1 - up) * np.r_[V[0], V[:-1]]
        Ua, Ga = act(U), act(G)
        U = al * Ua + al * np.maximum(U, bad + Ua) + w * np.maximum(U, (2 * p - 1) / w + Ua)
        G = al * Ga + al * G + w * np.where(p > .5, (2 * p - 1) / w + Ga, G)
        if m % 50 == 0 or m == n:                        # certificate (127) away from the array edge
            c = slice(n + 1 - (n - m), n + 2 + (n - m))
            worst = min(worst, (U[c] - m * (p[c] ** 2 - 1 / 8) + 4 / eps ** 2).min())
    return U[n + 1], G[n + 1], unit * (U[n + 1] - G[n + 1]), worst


# the ordinary gain is eps(2p-1)/2 with chance w, i.e. (2p-1) in units of w*eps/2 per offer
for al in (1 / 8e6, 1e-2):
    print(f'alpha={al:g}')
    for n in (1600, 3200, 6400):
        eps = 20 / np.sqrt(n)
        U, G, L, c = gap(n, eps, al)
        w = 1 - 2 * al
        print(f'  n={n} eps={eps:.3f} U/n={U/n:.4f}(>=.025) G/n={G/n:.6f}(<={100*n*al*400/n:.4f}) '
              f'loss={L:.2f} loss/sqrt(n)={L/np.sqrt(n):.4f} (claim >= {w*w/5 if al<1e-6 else float("nan"):.3f} before first stretch) cert slack={c:.2f}')
    n = 3200                                              # worst separation at a fixed life
    r = [(gap(n, e, al)[2] / np.sqrt(n), e) for e in (.03, .06, .12, .25, .5)]
    print('  n=3200 loss/sqrt(n) by eps:', ' '.join(f'{e}:{v:.4f}' for v, e in r))


def lock(first, later, n):
    V = 0.
    for m in range(1, n + 1):
        V = max(V, first + (m - 1) * later)
    return V


for n in (1, 2, 5, 40):
    print('locks n', n, lock(-.1, .2, n), max(0, n / 5 - .3), lock(-.35, .1, n), max(0, n / 10 - .45))
