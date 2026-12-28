"""How far apart are the worths of two near places? From one-step slopes along the lived rows.

A smooth sure body with unknown th: x+ = tanh(M(th) x), pay q'x - |x|^2/10, fixed way, N turns.
All bodies here are made to land where the lived row landed (a shift per row), as rows demand.
p_i = c_i + gam A_i' p_{i+1}, J_i its derivative in th. Compare p_0'd and |P^1/2 J_0'd|
with direct finite differences and direct sampling of th on this KNOWN small family.
Then x+ = al x at rest: identical rows for every al, yet different worth of near places.
"""
import numpy as np

rng = np.random.default_rng(1)
D, N, gam = 3, 60, 0.97
M0, M1 = 0.5 * rng.normal(size=(2, D, D))
q0, q1 = rng.normal(size=(2, D))
x = [rng.normal(size=D)]
for _ in range(N):
    x.append(np.tanh(M0 @ x[-1]))
x = np.array(x)


def body(th):
    M = M0 + th * M1
    shift = [x[i + 1] - np.tanh(M @ x[i]) for i in range(N)]
    q = q0 + th * q1
    return (lambda i, z: np.tanh(M @ z) + shift[i]), (lambda z: q @ z - z @ z / 10), M, q


def worth(th, z):
    F, r, _, _ = body(th)
    v = 0.0
    for i in range(N):
        v += gam**i * r(z)
        z = F(i, z)
    return v


def slope(th):
    _, _, M, q = body(th)
    p = np.zeros(D)
    for i in reversed(range(N)):
        A = (1 - np.tanh(M @ x[i]) ** 2)[:, None] * M
        p = q - x[i] / 5 + gam * A.T @ p
    return p


d = rng.normal(size=D)
d /= np.linalg.norm(d)
for eps in (1e-1, 1e-2, 1e-3):
    print(f"distance {eps:.0e}: worth difference {worth(0, x[0] + eps*d) - worth(0, x[0]):+.6e}  slope says {eps * slope(0) @ d:+.6e}")
h = 1e-5
J = (slope(h) - slope(-h)) / (2 * h) @ d
for sd in (0.1, 0.02):
    draws = [slope(t) @ d for t in sd * rng.normal(size=4000)]
    print(f"sd of th {sd}: true sd of the slope {np.std(draws):.5f}  linear reading {sd*abs(J):.5f}")
for al in (-0.8, 0.0, 0.8):
    print(f"at rest, al={al:+.1f}: rows (0, 0) for ever; worth of a place .1 away {.1/(1-gam*al):.4f}")
