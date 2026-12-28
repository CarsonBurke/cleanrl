"""Rows r = g + H(s) - H(s+) - loss, g and H unrestricted. What do they say of the losses?

Only c'r = -c'loss for c with sum c = 0 and zero net flow at each place: (independent loops) - 1
numbers if some loop has a nonzero signed length. A path that never returns gives none.
Then: end levels of an unclosed contrast against their bound, and the Gaussian reading.
"""
import numpy as np

rng = np.random.default_rng(1)


def rows(walk):
    places = {p: i for i, p in enumerate(dict.fromkeys(walk))}
    B = np.zeros((len(walk) - 1, len(places)))
    for t, (s, sn) in enumerate(zip(walk[:-1], walk[1:])):
        B[t, places[s]] += 1
        B[t, places[sn]] -= 1
    return B


def contrasts(B):
    A = np.c_[np.ones(len(B)), B]
    U, s, _ = np.linalg.svd(A)
    return U[:, (s > 1e-9).sum():].T


path = rows(list(range(40)))
print("path of 39 rows, no return: contrasts", len(contrasts(path)))
assert len(contrasts(path)) == 0
for _ in range(200):
    walk = list(rng.integers(0, 12, size=50))
    B = rows(walk)
    n, m = B.shape
    C = contrasts(B)
    assert len(C) == (n - m + 1) - 1  # a walk is connected; loops n-m+1, one prices g
    loss, H, g = rng.exponential(size=n), 100 * rng.normal(size=m), rng.normal()
    r = g + B @ H - loss
    assert np.allclose(C @ r, -C @ loss, atol=1e-8)
    a, b = np.zeros(n), np.zeros(n)
    a[:20], b[25:45] = 1 / 20, 1 / 20
    end = B.T @ (a - b)
    assert abs(end @ H) <= np.ptp(H) * np.abs(end).sum() / 2 + 1e-9
    assert np.abs(end).sum() / 2 <= 2 / 20 + 1e-12
print("random walks: exactly (loops - 1) contrasts, all free of g and H")
L = rng.normal(size=(2, 2))
(V, t), (_, R) = L @ L.T
gain, left = (V + t) / (V + 2 * t + R), (V * R - t * t) / (V + 2 * t + R)
assert np.isclose(left, V - gain * (V + t))
print("Gaussian reading of a contrast that does not close agrees")
