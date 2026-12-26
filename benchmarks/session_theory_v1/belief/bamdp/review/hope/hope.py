"""Hope learnt in one life, exact numbers. K kinds met one after another; a try shows a kind: good (chance q, worth g over all its moments) or bad (-1). c = 1.
rho = q / q*, q* = 1 / (g + 1), the law at which trying is worth 0. Loss is against who knows the law, in units of one bad try.
shared: tries while H + all that tries brought >= 0. apart: a high start for each kind, tries all. bayes: optimal for a flat Beta(1, 1) over q, its own learning counted."""
import numpy as np
from math import exp, log
CAP = 120
def loss(need, K, g, rho):
    """need[t]: least number of good ones among t tries to go on."""
    q = rho / (g + 1); p = np.zeros(CAP + 2); p[0] = 1; tau = 0.; s = np.arange(CAP + 2)
    for t in range(K):
        p[:CAP + 1][s[:CAP + 1] < need[t]] = 0; a = p.sum(); tau += a       # CAP + 1: never stops
        n = p * (1 - q); n[1:] += p[:-1] * q; n[-1] += p[-1] * q; p = n
    V = q * g - (1 - q); return V * (K - tau) if V >= 0 else -V * tau, 1 - a
def shared(K, g, H): return np.ceil((np.arange(K) - H) / (g + 1) - 1e-9)
def bayes(K, g):
    need = np.zeros(K); s = np.arange(CAP + 1); f = np.zeros(CAP + 2)
    for t in range(K - 1, -1, -1):
        p = (1 + s) / (t + 2.); p = np.minimum(p, 1); go = p * (g + f[1:]) - (1 - p) * (1 - f[:-1]); v = np.maximum(go, 0)
        need[t] = np.argmax(go >= 0) if (go >= 0).any() else CAP + 1
        P = min((CAP + 2) / (t + 1.), 1); f = np.append(v, max(0, (K - t) * (P * g - (1 - P))))
    return need
laws = [0, .5, .9, 1.1, 1.3, 1.6, 2, 3, 5, 10]
grid = np.r_[0, .3, .6, .9, 1.05, np.arange(1.1, 2, .1), np.arange(2, 6, .5), 8, 12, 20]
for g in (10, 100, 1000):
    for K in (g // 10, g, 10 * g, 100 * g) if g < 1000 else (100, 1000, 10000):
        rs = [r for r in laws if r <= g]; row = lambda n: ' '.join(f'{loss(n, K, g, r)[0]:8.1f}' for r in rs)
        worst = lambda n: max(loss(n, K, g, r)[0] for r in grid if r <= g)
        Hs = g * np.array([.1, .2, .3, .5, .75, 1, 1.5, 2, 3, 4, 6, 8]); w = [worst(shared(K, g, H)) for H in Hs]; i = int(np.argmin(w)); nb = bayes(K, g)
        z = lambda n: int(np.argmax(n > 0)) if (n > 0).any() else K
        print(f'\ng {g} K {K}: worst loss, apart {K}, shared at best H = {Hs[i] / g:g} g {w[i]:.1f}, at H = g {worst(shared(K, g, g)):.1f}, bayes {worst(nb):.1f}. Bad ones in a row before hope is gone: H = g {z(shared(K, g, g))}, bayes {z(nb)}')
        print('  rho         ' + ' '.join(f'{r:8g}' for r in rs)); print('  apart       ' + ' '.join(f'{max(0, K * (1 - r)):8.1f}' for r in rs))
        print('  shared H=g  ' + row(shared(K, g, g))); print('  shared best ' + row(shared(K, g, Hs[i]))); print('  bayes       ' + row(nb)); print('  can be had  ' + ' '.join(f'{max(0, K * (r - 1)):8.0f}' for r in rs), flush=True)
print('\nchance that hope is ever lost, g 1000, K 1e5, by start H / g and rho; (bound exp(-l H))')
from itertools import product
for h in (1, 2, 4, 8):
    out = []
    for r in (1.1, 1.3, 1.6, 2, 3, 5):
        g = 1000; q = r / (g + 1); lo, hi = 1e-9, 20. / g
        for _ in range(80):
            m = (lo + hi) / 2; lo, hi = (m, hi) if q * exp(-m * g) + (1 - q) * exp(m) <= 1 else (lo, m)
        out.append(f'{r}: {loss(shared(100000, g, h * g), 100000, g, r)[1]:.3f} ({exp(-lo * h * g):.3f})')
    print(f'  H {h} g  ' + '  '.join(out), flush=True)
