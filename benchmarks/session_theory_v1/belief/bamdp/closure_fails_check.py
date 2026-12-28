"""The closure with f = theta, theta^2 can miss everything (Astra).  theta ~ N(0,1), first act a in [-1,1] costs a^2 and
lands at Y = a theta + N(0, k^-4); last act d is paid -(d - sin(k theta))^2.  Net worth of a over a = 0, by summing on grids."""
import numpy as np
z = np.linspace(-8, 8, 6001); w = np.exp(-z * z / 2); w /= w.sum()
print(' k | best act exact, its worth | act the closure takes, its true worth | closed form agrees to')
for k in (3, 4, 6, 10):
    A = np.concatenate([[0], np.geomspace(1e-3, 1, 400)]); X = A ** 2 / (A ** 2 + k ** -4.)
    T = np.sin(k * z); f = np.stack([np.ones_like(z), z, z * z], 1); c = np.linalg.solve(f.T @ (w[:, None] * f), f.T @ (w * T))
    exact, closed = [], []
    for a, x in zip(A, X):                                 # mean of theta after the row is sqrt(x) z, variance 1 - x
        mu = np.sqrt(x) * z; d = np.exp(-k * k * (1 - x) / 2) * np.sin(k * mu)
        kept = c[0] + c[1] * mu + c[2] * (mu ** 2 + 1 - x)  # E[projection of sin(k theta) | Y]
        exact.append(w @ d ** 2 - a * a); closed.append(w @ (2 * d * kept - d ** 2) - a * a)
    exact, closed = np.array(exact), np.array(closed); i, j = exact.argmax(), closed.argmax()
    form = np.exp(-k * k * (1 - X)) * (1 - np.exp(-2 * k * k * X)) / 2 - A ** 2
    assert j == 0 and exact[i] > .1 and abs(form - exact).max() < 1e-8
    print(f'{k:2d} | {A[i]:.2f} {exact[i]:.3f} | {A[j]:.2f} {exact[j]:.3f} | {abs(form - exact).max():.0e}')
