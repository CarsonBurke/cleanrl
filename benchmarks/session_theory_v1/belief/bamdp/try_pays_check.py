"""WHEN_A_TRY_PAYS.md: the worth of finding out, Z = E max(E[D | rows], 0), against its bounds, second act chosen by the first answer."""
import numpy as np
from scipy.stats import norm


def B(m, v):
    r = np.sqrt(v)
    return r * norm.pdf(m / r) + m * norm.cdf(m / r)


rng = np.random.default_rng(0)
n, noise, mu = 4_000_000, 0.5, -0.3
C = np.array([[1.0, 0.5], [0.5, 2.0]])          # belief over the two unknowns
g = np.array([1.0, -0.7])                       # D = mu + g . theta
theta = rng.standard_normal((n, 2)) @ np.linalg.cholesky(C).T
x = np.array([1.0, 0.2])                        # first act
var = x @ C @ x + noise
y = theta @ x + np.sqrt(noise) * rng.standard_normal(n)
mean = y[:, None] * (C @ x / var)
C1 = C - np.outer(C @ x, x @ C) / var
view, left = np.empty(n), np.empty(n)
for sel, x in ((y > 0, np.array([0.0, 1.0])), (y <= 0, np.array([1.0, -1.0]))):
    var = x @ C1 @ x + noise
    y2 = theta[sel] @ x + np.sqrt(noise) * rng.standard_normal(sel.sum())
    view[sel] = mu + (mean[sel] + (y2 - mean[sel] @ x)[:, None] * (C1 @ x / var)) @ g
    left[sel] = g @ (C1 - np.outer(C1 @ x, x @ C1) / var) @ g
Z, V = np.maximum(view, 0), g @ C @ g
print(f"Z {Z.mean():.4f} +- {Z.std() / np.sqrt(n):.4f}   lower {B(mu, V - left.max()):.4f}   upper {B(mu, V - left.min()):.4f}")
