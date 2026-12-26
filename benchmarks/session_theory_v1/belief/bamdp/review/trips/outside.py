"""From which P on is it worth allowing for pay outside hope? E = 1000 trips, even odds that there is something, C = c D. Loss against ignoring it, which costs E D / 2 in the mean.
share: a fixed share for ever, by the bound of outside_share. exact: the same share, by `lacking`. stop: n trips outside in a row, ending when it is found."""
import numpy as np
E = 1000
def share(P, c): return min(E * e * c + .5 / (e * P) for e in np.geomspace(1e-5, 1, 400))
def exact(P, c):
    b = np.inf
    for e in np.geomspace(1e-5, 1, 200):
        q = 1 - e * P; b = min(b, E * e * c + .5 * (1 - q ** E) / (e * P))
    return b
def stop(P, c):
    n = np.arange(E + 1.); q = (1 - P) ** n; return (.5 * n * c + .5 * ((1 + c) * (1 - q) / P + q * (E - n))).min()
for c in (.5, 1, 2): print('C / D', c, {f.__name__: '%.2f%%' % (100 * next(P for P in np.geomspace(1e-4, .2, 1500) if f(P, c) < .999 * E / 2)) for f in (share, exact, stop)})
