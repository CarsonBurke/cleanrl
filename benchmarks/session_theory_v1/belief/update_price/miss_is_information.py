"""When is the chance of a new contact set by the information the memory took in?

Body law: signed reach x'w, w ~ N(0, C0); each fresh patch has its own Gaussian
offset in two coordinates (scale 1). Contact iff offset length < |x'w|. Small known laws, exact.
"""
import numpy as np

rng = np.random.default_rng(0)
# 1. survival over a fixed list of commands = exp(-half log det growth)
C0 = np.array([[.5, .2, 0], [.2, .3, .1], [0, .1, .4]])
X = rng.normal(size=(6, 3))
w = rng.multivariate_normal(np.zeros(3), C0, 2_000_000)
# exact to rounding: Gauss-Hermite over w = L z
z, q = np.polynomial.hermite_e.hermegauss(60); q = q / q.sum()
Z = np.stack(np.meshgrid(z, z, z, indexing="ij"), -1).reshape(-1, 3)
Q = np.einsum("i,j,k->ijk", q, q, q).ravel()
direct = (Q * np.exp(-.5 * ((Z @ np.linalg.cholesky(C0).T @ X.T) ** 2).sum(1))).sum()
A = np.linalg.inv(C0) + X.T @ X
info = .5 * np.linalg.slogdet(A @ C0)[1]
print(f"P(all miss): integral over w {direct:.6f}, exp(-I) {np.exp(-info):.6f}")
# same patch struck by all six: only the longest reach counts
print(f"six strikes at ONE patch: {np.exp(-.5 * ((w @ X.T) ** 2).max(1)).mean():.5f}")
# 2. persistence, same first chance .02, first gain 600 outlays falling to 0 over 90 tries
g, j = 600 * (1 - np.arange(90) / 90), np.arange(90)
v = .98 ** -2 - 1                       # (1+v)^(-1/2) = .98
p = 1 - ((1 + (j + 1) * v) / (1 + j * v)) ** -.5
S = np.concatenate([[1], np.cumprod(1 - p)[:-1]])
k = int((g * p > 1).argmin())
print(f"repeated context, fresh patches: first chance {p[0]:.3f}, tries {k}, worth {(S * (g * p - 1))[:k].sum():.1f} outlays")
# 3. whole landing seen: same information, any chance at all
from scipy.stats import norm
for m in (-3, -1, 0, 1):
    n = 10
    print(f"seen landings, 10 rows, mean {m:+d}: next information {.5*np.log(1+1/(1+n)):.4f}, "
          f"-log P(miss) {-norm.logcdf((2 - m) / np.sqrt(1 + 1 / (1 + n))):.2e}")
