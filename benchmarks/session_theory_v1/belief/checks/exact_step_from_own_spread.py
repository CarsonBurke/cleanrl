"""u <- u + A^-1 ghat, A <- A + H, on the actual moving life of a scalar linear body x+ = al x + be a + w, pay -(x^2 + c a^2), way a = u x + sig Z.
h = worth of the comparator u* (given here; the check is of the step and of the turn to pay, not of learning h).
Claims: (i) lost pay = E sum q(u*)-q(u_i) up to the two ends; (ii) that sum <= A0 (u*-u0)^2/2 + sum E ghat^2/A_i /2."""
import numpy as np
al, be, c, sw = .9, .5, .1, .3
P = 1.
for _ in range(1000): P = 1 + al * al * P - (al * be * P) ** 2 / (c + be * be * P)
us = -al * be * P / (c + be * be * P); K = 2 * (c + be * be * P)     # V = -P x^2, bend K in the act
def life(n, sig, miss, N=4000, u0=-.2, seed=0):
    A0 = (.05 + miss ** 2) / (K * sig ** 2 * .3 ** 2)                  # read noise over prior variance
    r = np.random.default_rng(seed); x = np.zeros(N); u = np.full(N, u0); A = np.full(N, A0)
    gain = -P * (sw ** 2 + be ** 2 * sig ** 2) - c * sig ** 2          # pay a turn of u* keeping the same spread
    lost = np.zeros(N); reg = np.zeros(N); price = np.zeros(N)
    for i in range(n):
        Z = r.normal(size=N); w = sw * r.normal(size=N); m = u * x; a = m + sig * Z; xn = al * x + be * a + w
        q = lambda m: -(x * x + c * (m * m + sig ** 2)) - P * ((al * x + be * m) ** 2 + be ** 2 * sig ** 2 + sw ** 2)
        e = -(x * x + c * a * a) - P * xn ** 2 - q(m) + miss          # baseline fixed before the act, off by miss
        g = x * Z / sig * e; A += K * x * x
        reg += q(us * x) - q(m); lost += gain + (x * x + c * a * a); price += .5 * g * g / A
        u = np.clip(u + g / A, -3., 0.); x = xn                    # nearest point of a range known to be safe; without it noisy early steps blow the body up
    end = P * x ** 2                                                   # V(x0)-V(xn), x0 = 0
    se = lambda v: v.std() / N ** .5
    return lost.mean(), (reg - end).mean(), se(lost - reg + end), reg.mean(), .5 * A0 * (us - u0) ** 2 + price.mean(), se(reg - price)
print(f'best u {us:.3f}, bend {K:.2f}')
for n, sig, miss in ((300, .3, 0.), (3000, .3, 0.), (3000, .1, 0.), (3000, .3, 1.), (3000, .1, 1.), (3000, .6, 1.)):
    L, R, s1, reg, B, s2 = life(n, sig, miss)
    print(f'n {n:5d} spread {sig} miss {miss}: lost pay {L:8.2f} = {R:8.2f} (+-{s1:.2f}) | step regret {reg:7.2f} <= {B:8.2f} | spread itself costs {n*K*sig**2/2:7.1f}')
    assert abs(L - R) < 4 * s1 + 1e-6 and reg < B + 4 * s2
