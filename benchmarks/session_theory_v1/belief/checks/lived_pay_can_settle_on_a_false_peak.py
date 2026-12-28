"""Two turns, one unknown theta = 0 used at both (Astra). Pay -(a - L theta)^2/2 + noise, L1 = 1, landing x = a1 + .02 N(0,1), L2 = 1 if x <= .5
else 0. Told Q is exact. A larger first act escapes the second turn, where the shared error m costs again. The mean push of the lived-pay writer is
the slope of its own return J(m) = -m^2 (1 + P(m))/2, P(m) = chance x <= .5, which has a false peak near m = .54.
plain: ridge on coin-signed lived pay. known form: the later loss that leans read 1 is L2^2 (m - theta)^2/2 with m and L2 seen, so
  rho_1(theta) = xi_1 U_1 - sqrt(v) theta + xi_1 L2^2 (m - theta)^2/2 has mean 0 at the true theta whatever happens later; the two turns' sums of
  sqrt(v) rho are kept apart (g_s = A + B theta + C theta^2) and theta minimises lam0 (theta - m0)^2 + sum_s g_s^2/(S^2 sum v)."""
import numpy as np
from math import erf
from concurrent.futures import ProcessPoolExecutor
def J(m): return -m * m * (1 + .5 * (1 + erf((.5 - m) / .02 / 2 ** .5))) / 2
def run(m0, lam0, fix, S=.5, T=20000, N=300, seed=0, sw=.3):
    r = np.random.default_rng(seed); m = np.full(N, m0); lam = np.full(N, float(lam0)); A, B, C, V = np.zeros((4, 2, N)); base = np.zeros((2, N)); cnt = np.zeros((2, N)); lost = np.zeros(N); out = []
    th = np.linspace(-1, 1, 401)[:, None]
    for t in range(1, T + 1):
        v = np.minimum(1 / lam, 1.); q = np.sqrt(v); s1, s2 = 2. * (r.random((2, N)) < .5) - 1; a1 = m + s1 * q; L2 = (a1 + .02 * r.normal(size=N) <= .5) * 1.; a2 = L2 * (m + s2 * q)
        e1, e2 = sw * r.normal(size=(2, N)); lost += (a1 ** 2 + a2 ** 2) / 2; U2 = e2; U1 = e1 + e2 - a2 ** 2 / 2 + L2 * v / 2   # pay to go + a^2/2 + later v/2
        y1 = s1 * (U1 - base[0]); y2 = s2 * (U2 - base[1]) * L2; base[0] += (U1 - base[0]) / t; cnt[1] += L2; base[1] += L2 * (U2 - base[1]) / np.maximum(cnt[1], 1)
        if fix:   # rho_1 = y1 + s1 L2 m^2/2 - (q + s1 L2 m) theta + s1 L2 theta^2/2
            A[0] += q * (y1 + s1 * L2 * m * m / 2); B[0] -= q * (q + s1 * L2 * m); C[0] += q * s1 * L2 / 2; V[0] += v; A[1] += q * y2; B[1] -= v * L2; V[1] += v * L2
        nl = lam + v * (1 + L2) / S ** 2; m = m + q * (y1 - q * m + y2 - q * m * L2) / S ** 2 / nl if not fix else m; lam = nl
        if fix and (t < 50 or t % 50 == 0):
            g = A[:, None] + B[:, None] * th + C[:, None] * th * th; m = th[(lam0 * (th - m0) ** 2 + (g ** 2 / (S ** 2 * np.maximum(V, 1e-12))[:, None]).sum(0)).argmin(0), 0]
        if t in (200, 2000, 20000): out.append((np.mean(np.abs(m) > .4), lost.mean()))
    return out
if __name__ == '__main__':
    xs = np.linspace(.3, .8, 2001); j = np.array([J(x) for x in xs]); pk = xs[1:-1][(j[1:-1] > j[:-2]) & (j[1:-1] > j[2:])]; print('false peak of own return at m =', pk); assert len(pk) == 1 and .5 < pk[0] < .6
    cs = [(m0, l, f) for m0, l in ((0., 1), (0., 10), (.55, 10), (.55, 100), (.8, 10), (.8, 100)) for f in (False, True)]
    with ProcessPoolExecutor(12) as ex: res = list(ex.map(run, *zip(*cs)))
    for (m0, l, f), o in zip(cs, res): print(f'start {m0:.2f} sureness {l:3d} {"known form" if f else "plain     "}: share with |m| > .4 at 200/2k/20k episodes ' + ' / '.join(f'{a:.2f}' for a, _ in o) + ' | lost ' + ' / '.join(f'{b:.0f}' for _, b in o))
