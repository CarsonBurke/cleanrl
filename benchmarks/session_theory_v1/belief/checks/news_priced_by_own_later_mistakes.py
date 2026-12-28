"""Pay a*th - k a^2/2 + noise s, act = m +- x with a fair sign, baseline exact. Loss against the agent told th, in units s sqrt(T).
equal: Astra's curvature step (every read counts alike), x^2 = s sqrt(W_i), W_i = sum of A_j^-2 over later uses (known end / no end).
weighted: reads weighted by x^2; no end: total X_t = sqrt(2) (s/k) sqrt(t). known end: total put in early, X = (s/k) sqrt(T)."""
import numpy as np
from scipy.special import polygamma
k, s = 2., 1.5
def run(kind, T, N=4000, A0=1., seed=0):
    r = np.random.default_rng(seed); us = r.normal(size=N) * .5; m = np.zeros(N); loss = np.zeros(N); exact = 0.
    A = A0 + k * np.arange(1, T + 1)                                   # A_0..A_{T-1}
    tail = polygamma(1, A0 / k + 1 + np.arange(T)) / k ** 2            # sum_{j>=i} A_j^-2
    if kind == 'equal, end known': W = tail - tail[-1]
    elif kind == 'equal, no end': W = tail
    if kind.startswith('equal'): x2 = s * np.sqrt(np.maximum(W, 0)); Wt = tail - tail[-1]
    elif kind == 'weighted, no end': x2 = np.sqrt(2) * s / k * np.diff(np.sqrt(np.arange(T + 1)))
    else: n1 = max(1, int(T ** .5)); x2 = np.where(np.arange(T) < n1, s / k * T ** .5 / n1, 0.)
    P = 1 / .25                                                        # prior precision of u*, used by the weighted reads
    for i in range(T):
        loss += k * (m - us) ** 2 / 2 + k * x2[i] / 2
        if x2[i] <= 0: continue
        x = x2[i] ** .5; sg = r.choice([-1., 1.], N); a = m + sg * x
        pay = a * us * k - k * a * a / 2 + s * r.normal(size=N); base = m * us * k - k * m * m / 2 - k * x * x / 2
        g = sg * (pay - base) / x                                      # = k (u*-m) + noise/x
        if kind.startswith('equal'): m = m + g / A[i]
        else: q = k * k * x2[i] / s ** 2; P += q; m = m + q / P * g / k
    if kind.startswith('equal'):
        exact = k / 2 * A0 ** 2 * .25 * (A0 ** -2 + Wt[0]) + k / 2 * (x2 + np.where(x2 > 0, Wt * s * s / np.where(x2 > 0, x2, 1), 0)).sum()
    u = s * T ** .5; return loss.mean() / u, loss.std() / N ** .5 / u, exact / u
for kind, lim in (('equal, end known', np.pi / 2), ('equal, no end', 5 / 3), ('weighted, end known', 1.), ('weighted, no end', 2 ** .5)):
    out = [run(kind, T) for T in (100, 1000, 10000)]
    print(f'{kind:20s} loss / s sqrt T at 100, 1k, 10k: ' + ', '.join(f'{a:.3f}+-{b:.3f}' + (f' (exact {e:.3f})' if e else '') for a, b, e in out) + f' | predicted limit {lim:.3f}')
    for a, b, e in out: assert not e or abs(a - e) < 4.5 * b
    assert abs(out[-1][0] - lim) < .12
