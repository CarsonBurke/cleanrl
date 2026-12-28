"""Ghat = sum e_i E[Z_i|a_i] v_i' against G = its sum of means given the past, acts clipped, rows chosen by an agent that adapts, U picked after the tape.
E |Ghat-G|_F^2 must equal sum E(e^2 |score|^2 - |g_i|^2) and stay under the cap sum e^2 |score|^2. Control: a context picked after the act breaks both."""
import math
import numpy as np
pdf = lambda t: np.exp(-t * t / 2) / math.sqrt(2 * math.pi)
z = np.linspace(-8, 8, 4001); wz = pdf(z); wz /= wz.sum(); cdf = np.cumsum(wz)
CD = lambda t: np.interp(t, z, cdf)
sig = .5
x_dev = lambda e, s, g: e * s[:, 0] - g[:, 0]
def score(m, a):                                       # E[Z | a = clip(m + sig Z, -1, 1)], one joint a column
    lo, hi = (-1 - m) / sig, (1 - m) / sig
    return np.where(a <= -1, -pdf(lo) / np.maximum(CD(lo), 1e-12), np.where(a >= 1, pdf(hi) / np.maximum(1 - CD(hi), 1e-12), (a - m) / sig))
def run(p, n, d, miss, late, N=3000, seed=1):
    r = np.random.default_rng(seed); D = np.zeros((N, d, p)); cap = np.zeros(N); exact = np.zeros(N); drift = np.zeros((N, p))
    W = r.normal(size=(d, p)); W /= np.linalg.norm(W, axis=1, keepdims=True)
    for i in range(n):
        v = r.normal(size=(N, p)) + drift; v /= np.linalg.norm(v, axis=1, keepdims=True); m = .8 * v @ W.T
        a = np.clip(m + sig * r.normal(size=(N, d)), -1, 1); s = score(m, a)
        e = a.sum(1) + miss                            # linear in the issued act: means known by quadrature
        grid = np.clip(m[:, :, None] + sig * z, -1, 1); mean = grid @ wz; g = np.einsum('ndk,k,k->nd', grid, z, wz)
        if late: v = np.eye(p)[0] * np.sign(x_dev(e, s, g))[:, None]    # one direction, its sign picked from what the act gave
        x = e[:, None] * s; D += (x - g)[:, :, None] * v[:, None, :]
        cap += e * e * (s * s).sum(1); exact += e * e * (s * s).sum(1) - (g * g).sum(1)
        drift = .9 * drift + .3 * x[:, :1] * v
    q = (D ** 2).sum((1, 2)); return q, exact, cap
for p, miss, late in ((3, 0., 0), (3, 1., 0), (30, 0., 0), (30, 1., 0), (3, 1., 1)):
    q, ex, cap = run(p, 30, 2, miss, late); gap = q - ex; se = gap.std() / len(q) ** .5
    print(f'width {p:3d} miss {miss} {"context after the act" if late else "context before":21s}: worst^2 {q.mean():7.2f}, exact {ex.mean():7.2f}, cap {cap.mean():7.2f}, off by {gap.mean() / se:6.1f} se')
    assert (abs(gap.mean()) < 4 * se and q.mean() < cap.mean()) if not late else (gap.mean() > 6 * se and q.mean() > cap.mean())
