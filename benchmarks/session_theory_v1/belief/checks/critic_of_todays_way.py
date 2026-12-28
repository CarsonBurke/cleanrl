"""Same scalar body as exact_step_from_own_spread.py, but h is the worth of TODAY'S way (exact here), never of the best one.
C = (P_best - P_now)(V_best - V_now)(next), the change of act now times the change of way later, against r^2 = K_now (u*-u)^2 x^2.
Claims: lost pay = E sum [q_now(u*) - q_now(u) + C] + ends; C/r^2 below (1-alpha)/2 is what the bound asks."""
import numpy as np
c, sw, sig = .1, .3, .3
def setup(al, be):
    W = lambda u: (1 + c * u * u) / (1 - (al + be * u) ** 2)           # V^u = -W x^2
    P = 1.
    for _ in range(3000): P = 1 + al * al * P - (al * be * P) ** 2 / (c + be * be * P)
    return W, -al * be * P / (c + be * be * P), P
for al, be in ((.9, .5), (.99, .1), (.5, .5), (-.9, .5)):
    W, us, P = setup(al, be); lo, hi = (-1 - al) / be, (1 - al) / be
    u = np.linspace(lo, hi, 400)[8:-8]; u = u[abs(u - us) > 1e-3]
    C = (W(u) - P) * ((al + be * us) ** 2 - (al + be * u) ** 2); r2 = 2 * (c + be * be * W(u)) * (us - u) ** 2
    q = C / r2
    print(f'al {al:5} be {be}: best {us:6.2f}, stable {lo:6.2f}..{hi:5.2f}; C/r^2 from {q.min():6.2f} to {q.max():5.3f}; share of ways where C hurts {np.mean(C > 0):.2f}')
def life(al, be, own, n=3000, miss=1., N=4000, u0=None, safe=(-3., 0.), alpha=.5):
    W, us, P = setup(al, be); r = np.random.default_rng(0)
    x = np.zeros(N); u = np.full(N, u0); lost = np.zeros(N); tele = np.zeros(N)
    A = np.full(N, (.05 + miss ** 2) / (2 * (c + be * be * P) * sig ** 2 * .3 ** 2))
    for i in range(n):
        H = W(u) if own else np.full(N, P); m = u * x; Z = r.normal(size=N); a = m + sig * Z
        q = lambda m, h: -(x * x + c * m * m) - h * (al * x + be * m) ** 2
        xn = al * x + be * a + sw * r.normal(size=N)
        base = q(m, H) - c * sig ** 2 - H * (be ** 2 * sig ** 2 + sw ** 2) - miss
        e = -(x * x + c * a * a) - H * xn ** 2 - base
        lost += x * x + c * a * a - P * (sw ** 2 + be ** 2 * sig ** 2) - c * sig ** 2
        tele += q(us * x, H) - q(m, H) + (H - P) * ((al * x + be * us * x) ** 2 - (al * x + be * m) ** 2)
        A = A + alpha * 2 * (c + be * be * H) * x * x
        u = np.clip(u + x * Z / sig * e / A, *safe); x = xn
    d = lost - tele + P * x ** 2; se = d.std() / N ** .5
    return lost.mean(), lost.std() / N ** .5, d.mean(), se
for al, be, u0, safe in ((.9, .5, -.2, (-3., 0.)), (.9, .5, -3., (-3., 0.)), (.99, .1, -.5, (-15., 0.))):
    for own in (0, 1):
        for miss in (0., 1.):
            L, sL, d, se = life(al, be, own, miss=miss, u0=u0, safe=safe)
            print(f"al {al} be {be} start {u0:5} worth of {'today' if own else 'best '} miss {miss}: lost pay {L:7.1f} (+-{sL:.1f}), identity off by {d:6.2f} (+-{se:.2f})")
            assert abs(d) < 4.5 * se
