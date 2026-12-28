"""How far does Astra's closure carry where it isn't exact?  A body steered through an unknown gain.

y = a theta + s noise, pay -(y - 1)^2, the exact Gaussian write (m, P), and one fixed rule a = m / (m^2 + P + .05)
that goes on learning for n turns.  J_n(m, P; theta) is the rule's return in body theta: no belief in it, only what the
agent holds.  The closure replaces J(held after the row, theta) - J(held now, theta) by its projection on 1 and f(theta)
under today's belief.  Exact and closed scores of all acts are compared, up to a constant common to the acts.
"""
import numpy as np
from scipy.ndimage import map_coordinates

s = .5
M, LP = np.linspace(-5, 5, 161), np.linspace(np.log(.002), np.log(2.), 49); TH = np.linspace(-4.5, 4.5, 91)
e, w = np.polynomial.hermite_e.hermegauss(16); w = w / w.sum()
mm, pp = np.meshgrid(M, np.exp(LP), indexing='ij'); act = mm / (mm ** 2 + pp + .05)

def write(m, P, a, y):
    R = a * a * P + s * s; return m + a * P * (y - a * m) / R, P * s * s / R

def held(J, m, P, k):                                   # J at (m, P) for body number(s) k
    c = [(m - M[0]) / (M[1] - M[0]), (np.log(P) - LP[0]) / (LP[1] - LP[0]), k]
    return map_coordinates(J, np.broadcast_arrays(*c), order=1, mode='nearest')

def rule_value(n):
    J = np.zeros((len(M), len(LP), len(TH)))
    for _ in range(n):
        new = np.empty_like(J)
        for k, th in enumerate(TH):
            v = -(act * th - 1) ** 2 - s * s
            for ei, wi in zip(e, w): v = v + wi * held(J, *write(mm, pp, act, act * th + s * ei), k)
            new[:, :, k] = v
        J = new
    return J

acts = np.linspace(-2.5, 2.5, 51)
print('n  belief(m,P) | spread over acts of the learning part | rms error, share of that spread: f=theta, f=theta,theta^2 | best act: exact, closed 1, closed 2, no learning | loss of picking by closed 1, closed 2, no learning')
for n in (1, 5, 30):
    J = rule_value(n)
    for m, P in ((0., 1.), (.3, .5), (1., .5), (1., .1)):
        b = np.exp(-(TH - m) ** 2 / (2 * P)); b /= b.sum(); k = np.arange(len(TH))
        F = [np.stack([np.ones_like(TH), TH], 1), np.stack([np.ones_like(TH), TH, TH ** 2], 1)]
        now = -(np.outer(acts, TH) - 1) ** 2 @ b; exact, closed = np.zeros(len(acts)), np.zeros((2, len(acts)))
        J0 = held(J, m, P, k.astype(float))
        for i, a in enumerate(acts):
            sd = np.sqrt(a * a * P + s * s)
            for ei, wi in zip(e, w):                    # rows from the forecast; body then from the belief after the row
                y = a * m + sd * ei; m1, P1 = write(m, P, a, y)
                D = held(J, m1, P1, k.astype(float)) - J0
                post = b * np.exp(-(y - a * TH) ** 2 / (2 * s * s)); post /= post.sum(); exact[i] += wi * post @ D
                for j, f in enumerate(F):
                    q = np.sqrt(b)[:, None]; coef = np.linalg.lstsq(q * f, q[:, 0] * D, rcond=None)[0]; closed[j, i] += wi * post @ f @ coef
        off = [np.sqrt(np.mean(((c - exact) - (c - exact).mean()) ** 2)) / exact.std() for c in closed]
        tot = now + exact; pick = [acts[np.argmax(now + c)] for c in (exact, *closed, 0 * exact)]
        lose = [tot.max() - tot[np.argmax(now + c)] for c in (*closed, 0 * exact)]
        print(f'{n:2d} ({m:.1f},{P:.1f}) | {exact.std():7.3f} | {off[0]:.2f} {off[1]:.2f} | ' + ' '.join(f'{x:+.1f}' for x in pick) + ' | ' + ' '.join(f'{x:.3f}' for x in lose))

# The closure where it is exact: predict theta by the mean held, -(xi - theta)^2, one row of gain a.
P, m, a = 1.3, .4, .8; R = a * a * P + s * s; drop = (a * P) ** 2 / R
print(f'exact case: worth of the row {drop:.4f}; G term {2*drop:.4f} + H term {-drop:.4f}')
