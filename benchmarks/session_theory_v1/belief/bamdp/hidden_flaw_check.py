"""Body told by two hidden numbers, nothing fresh: theta = +-1 fair, U uniform on [-1,1]; act a pays theta a^5 + e U a^3 - c a^2, e = c = 1/4.
Exact first act by grids: a nonzero act shows y = e U + theta a^2.  Value of the later turns is the best single act from then on."""
import numpy as np
e = c = .25; acts = np.linspace(0, 1, 201); Us = (np.arange(4000) + .5) / 2000 - 1; b = np.linspace(-1, 1, 401)
def later(a):                                              # mean over bodies of the next turn's best pay, theta = 1 by symmetry
    if a == 0: return 0.
    y = e * Us + a * a; seen = y > e - a * a                 # theta = -1 can't give such a y
    r = np.where(seen[:, None], b ** 5 + e * Us[:, None] * b ** 3, y[:, None] * b ** 3) - c * b * b   # unseen: sign still fair
    return r.max(1).mean()
W = np.array([later(a) for a in acts])
for T in (1, 2, 3, 10, 1000):
    tot = -c * acts ** 2 + (T - 1) * W; i = tot.argmax()
    print(f'turns {T}: best first act {acts[i]:.3f}, loss against the told agent {.75*T - tot[i]:.4f}')
i = np.abs(acts - .5).argmin(); print('next-turn value after acts .1 .25 .4 .5 .7:', *(f'{later(x):.4f}' for x in (.1, .25, .4, .5, .7)))
