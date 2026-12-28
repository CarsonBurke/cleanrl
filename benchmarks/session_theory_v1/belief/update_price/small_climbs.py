"""How many small finished climbs does it take to learn which starts end well, if the tie is the same at small and large scale? (Astra's case, exact sums)"""
import itertools, math, numpy as np
from collections import defaultdict
def law(C):
    P = defaultdict(float)
    for slow, hi, y1, y3, y4 in itertools.product((1, 0), (1, 0), (1, 0), (1, 0), (1, 0)):
        h = .5 if (C == 1) == (slow == 1) else 0.
        b = lambda m, y: m if y else 1-m
        P[y1, y3, y4] += .5*(h if hi else 1-h)*b(.25 if slow else .5, y1)*b(.75 if hi else .5, y3)*b(1. if hi else .5, y4)
    return P
p, q = law(1), law(-1); atoms = defaultdict(float)
for k in p:
    if p[k]: atoms[round(p[k]/q[k], 9)] += p[k]
print({k: round(v*64, 9) for k, v in sorted(atoms.items())})
A, B = math.log(8/7), math.log(5/4); step = [(1, 0, 16/64), (-1, 0, 14/64), (0, 1, 10/64), (0, -1, 8/64), (0, 0, 16/64)]
assert abs(sum(s[2] for s in step)-1) < 1e-12
N = 300; D = np.zeros((2*N+3, 2*N+3)); D[N+1, N+1] = 1; i = np.arange(2*N+3)-N-1; L = i[:, None]*A+i[None]*B
for n in range(1, N+1):
    D = sum(w*np.roll(D, (a, b), (0, 1)) for a, b, w in step)
    if n in (1, 10, 50, 100, 200, 300): print(n, round(D[L < -1e-9].sum()+.5*D[abs(L) <= 1e-9].sum(), 5))
