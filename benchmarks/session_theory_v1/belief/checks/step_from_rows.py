"""How far to move, from lived rows with varied acts and no model of the landing.

Way p(s), move d(s). First critic: pay = g + V(s) - V(s') + u e - K e^2/2, e = a - p.
Gain a turn b = u d. Second critic, same rows: b(s) = m + W(s) - E[W(s') | s, p(s)];
its slope in the act, w(s) = d/da E[W(s') | s, a], is read from the same varied acts.
Then g(p + t d) = g + t mean(b) + t^2/2 mean(-K d^2 + 2 d w) + O(t^3), with the walk's own
places as the mean, and the step is t* = -slope/bend when the bend is negative.
Six places, chances of landing smooth in the act. Rows only, against the true curve.
"""
import numpy as np

rng = np.random.default_rng(1)
m, N, sig = 6, 1_000_000, 0.25
T0, T1 = rng.normal(size=(2, m, m))
r0, r1, r2 = rng.normal(size=m), rng.normal(size=m), 1 + rng.random(m)
p = np.zeros(m)


def chances(a):
    z = T0 + 0.5 * a[:, None] * T1
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def pay(s, a):
    return r0[s] + r1[s] * a - r2[s] * a * a / 2


def true_g(way):
    P = chances(way)
    mu = np.linalg.lstsq(np.r_[P.T - np.eye(m), np.ones((1, m))], np.r_[np.zeros(m), 1.0], rcond=None)[0]
    return mu @ pay(np.arange(m), way)


eps = sig * rng.normal(size=N)
unif = rng.random(N)
s = np.empty(N + 1, int)
s[0] = 0
for i in range(N):
    z = T0[s[i]] + 0.5 * (p[s[i]] + eps[i]) * T1[s[i]]
    z = np.exp(z - z.max())
    c = np.cumsum(z)
    s[i + 1] = min(int((unif[i] * c[-1] > c).sum()), m - 1)
s, sn = s[:-1], s[1:]
one, r = np.eye(m), pay(s, p[s] + eps)
F = np.c_[one[s], one[s] * eps[:, None], one[s] * eps[:, None] ** 2]


def critic(y):
    """y = g + V(s) - V(s') + (slope, bend) in e; V_0 = 0. Landing noise is averaged by the
    instruments F, so no landing is ever modelled."""
    X = np.c_[np.ones(N), (one[s] - one[sn])[:, 1:], F[:, m:]]
    ins = np.c_[np.ones(N), one[s][:, 1:], F[:, m:]]
    th = np.linalg.solve(ins.T @ X, ins.T @ y)
    return th[0], th[m : 2 * m], -2 * th[2 * m :]


g, u, K = critic(r)
d = u / K
b = u * d
_, minus_w_side, _ = critic(b[s])
# b(s) = m + W(s) - W(s') + slope e: that slope is +d/da E W(s'), as b itself has none
w = minus_w_side
mu = one[s].mean(0)
# visits of the noisy walk are used as those of the way; their gap is of order sig^2
slope, bend = mu @ b, mu @ (-K * d**2 + 2 * d * w)
h = 1e-3
ts = (true_g(p + h * d) - true_g(p - h * d)) / (2 * h)
tb = (true_g(p + h * d) - 2 * true_g(p) + true_g(p - h * d)) / h**2
print(f"slope {slope:.4f} true {ts:.4f} | bend {bend:.4f} true {tb:.4f} | bend without second critic {mu @ (-K*d**2):.4f}")
grid = np.linspace(0, 4, 4001)
curve = np.array([true_g(p + t * d) for t in grid])
for name, t in (("two critics", -slope / bend), ("first critic only", 1.0)):
    print(f"{name}: step {t:.3f} gains {true_g(p + t*d) - true_g(p):.4f}")
print(f"best on this line: step {grid[curve.argmax()]:.3f} gains {curve.max() - true_g(p):.4f}")
