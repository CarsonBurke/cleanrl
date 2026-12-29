"""Checks of Astra's price of self-chosen rows (SECOND_AGENT.md) on a small linear body of known law; rows lean on the running belief.

G = (xi, Z) ~ N(0, I); readings r_i = a_i'xi + z_i, a_i set by what was read before.  Z the standardized noise sum of the last block.
Checked: M_u has mean 1; R^2/V <= (1 + 1/u)(log det(I + uD) + 2 log(1/delta)) fails in at most a share delta of lives.
"""
import numpy as np

rng, d, early, n, lives, u, delta = np.random.default_rng(1), 6, 30, 20, 20000, .3, .1
eye = np.eye(d + 1)
G = rng.normal(size=(lives, d + 1))
z = rng.normal(size=(lives, early + n))
z[:, early:] += (G[:, d:] / n ** .5 - z[:, early:].mean(1, keepdims=True))  # the block's noises, given their standardized sum
R, g = np.zeros(lives), np.zeros((lives, d))
# The whole Gaussian vector (xi, all noises) is conditioned directly, so that noises tied through Z are handled exactly.
D0 = d + early + n
m, C = np.zeros((lives, D0)), np.tile(np.eye(D0), (lives, 1, 1))
for i in range(early + n):
    a = 1.5 * m[:, :d] / (np.linalg.norm(m[:, :d], axis=1, keepdims=True) + 1e-9) + .3 * rng.normal(size=(lives, d))
    w = np.zeros((lives, D0))
    w[:, :d], w[:, d + i] = a, 1
    r = (a * G[:, :d]).sum(1) + z[:, i]
    Cw = np.einsum("lij,lj->li", C, w)
    s = (w * Cw).sum(1)
    m += Cw * ((r - (w * m).sum(1)) / s)[:, None]
    C -= Cw[:, :, None] * Cw[:, None] / s[:, None, None]
    if i >= early:
        R, g = R + r, g + a
T = np.zeros((d + 1, D0))
T[:d, :d], T[d, d + early:] = np.eye(d), n ** -.5
mean, D = m @ T.T, eye - T @ C @ T.T
A = eye + u * D
ld = np.linalg.slogdet(A)[1]
M = np.exp(.5 * u * (mean * np.linalg.solve(A, mean[..., None])[..., 0]).sum(1) - .5 * ld)
ratio, top = R ** 2 / ((g ** 2).sum(1) + n), (1 + 1 / u) * (ld + 2 * np.log(1 / delta))
print(f"mean M {M.mean():.3f} ± {M.std() / lives ** .5:.3f} (1) | mean ratio {ratio.mean():.2f}, 1 without choosing | over the bound {(ratio > top).mean():.4f} <= {delta}")
assert abs(M.mean() - 1) < 5 * M.std() / lives ** .5 and (ratio > top).mean() <= delta
