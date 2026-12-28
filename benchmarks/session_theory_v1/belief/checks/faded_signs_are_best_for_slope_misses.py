"""Claim (Astra): among z = s + (any function of the past) that cancel every fixed level miss in the mean, W has the least variance against slope misses
nu_i = m(x_i) s_i, E_i nu_i = 0:  Var sum T_i' nu_i = Var sum z_i nu_i + sum E[h_i^2 E_i nu_i^2],  h = (earlier signs) - W, T' = the whole running sum with s_i.
Walk between walls started at the left, uneven signs (chance p of +) so that s is centred but skewed. Also the two sharp cases for a level miss alone."""
import numpy as np
r = np.random.default_rng(1); n, N, c = 8, 200000, .3
for move in (1., .1):
    for H in (10, 100):
        sp, sm = 1 - (2 * c - 1), -1 - (2 * c - 1); slope = np.cos(np.arange(n) * 1.3) + .5
        R = lambda v: np.r_[0, v[:-2], v[-2] + v[-1]]; L = lambda v: np.r_[v[0] + v[1], v[2:], 0]
        p = np.eye(n)[0]; G = np.zeros(n); W = np.zeros((H, n))
        for i in range(H - 1):
            u, d = c * (G + sp * p), (1 - c) * (G + sm * p); G, p = (1 - move) * (u + d) + move * (R(u) + L(d)), (1 - move) * p + move * (R(c * p) + L((1 - c) * p)); W[i + 1] = G / np.maximum(p, 1e-300)
        x = np.zeros(N, int); T = np.zeros(N); whole, faded, extra = np.zeros(N), np.zeros(N), 0.; v = 4 * c * (1 - c)
        for i in range(H):
            up = r.random(N) < c; s = np.where(up, sp, sm); nu = slope[x] * s; w = W[i][x]; whole += (s + T) * nu; faded += (s + w) * nu; extra += ((T - w) ** 2 * slope[x] ** 2 * v).mean()
            x = np.clip(x + np.where(up, 1, -1) * (r.random(N) < move), 0, n - 1); T += s
        a, b = whole.var(), faded.var(); print(f'move {move} H {H:3d}: whole {a:9.1f}  faded {b:8.1f}  faded + price {b + extra:9.1f}'); assert abs(a / (b + extra) - 1) < .03
H = 50; s = r.choice([-1., 1.], size=(N, H)); T = s.cumsum(1)
for name, e in (('level miss 1 until the end', np.ones(H)), ('level miss +1, -1, ...', (-1.) ** np.arange(H))):
    d = e - np.r_[e[1:], 0]; print(f'{name}: W (= 0 here) {(s @ d).var():.1f}, whole {(T @ d).var():.1f}   (H = {H}, 4H - 3 = {4 * H - 3})')
