"""Astra's steered body: x+ = a in [-1,1], pay (l + x + a)*theta_j - k a^2/2 + noise, one theta per age.
The agent plays the clipped best act under its exact Gaussian posterior, writing every turn.
tied:  pay (3+x+a)theta_j, so every row reads theta_j.   Bound: HR + H s^2 (1+log E)/k.
known: the level is known and taken off: a row reads (x+a)theta_j, which can be near 0.
free:  pay m_j + (x+a)theta_j with m_j unknown, so only variation of x+a reads theta_j.
spread: free, with acts jittered by variance c/sqrt(episode); its cost is counted.
Second part: the row picked by the body itself reads d times what an independent row reads."""
import numpy as np

H, K, S, E, N = 5, 1., 1., 20000, 400
marks = np.array([100, 1000, 5000, 20000])

def life(kind, r, c=.5, m0=.4):   # m0: prior mean of theta, so that no act starts exactly at rest
    th, lev = m0 + r.normal(size=(N, H)), r.normal(size=(N, H)) * 3
    if kind == 'tied': lev = 3 * th
    off = 3 if kind == 'tied' else 0            # weight with which the level itself carries theta
    single = kind in ('tied', 'known')
    if kind == 'known': lev = 0 * th            # known, so taken off
    # precision and reading of (level, theta) per age; tied/known use one coefficient
    P = np.zeros((N, H, 2, 2)); P[..., 0, 0], P[..., 1, 1] = 1 / 9, 1
    b = np.zeros((N, H, 2)); b[..., 1] = m0; best_slope = th + np.c_[th[:, 1:], np.zeros(N)]
    opt = np.clip(best_slope / K, -1, 1)
    val = lambda a, j: a * best_slope[:, j] - K * a * a / 2
    out, tot = [], np.zeros(N)
    def mean():
        if single: return b[..., 1] / P[..., 1, 1]
        det = P[..., 0, 0] * P[..., 1, 1] - P[..., 0, 1] ** 2
        return (P[..., 0, 0] * b[..., 1] - P[..., 0, 1] * b[..., 0]) / det
    for e in range(1, E + 1):
        x = np.zeros(N)
        for j in range(H):
            m = mean(); a = np.clip((m[:, j] + (m[:, j + 1] if j + 1 < H else 0)) / K, -1, 1)
            if kind == 'spread': a = np.clip(a + np.sqrt(c / np.sqrt(e)) * r.normal(size=N), -1, 1)
            tot += val(opt[:, j], j) - val(a, j)
            z = x + a; y = lev[:, j] + z * th[:, j] + S * r.normal(size=N)
            f0, f1 = (0., off + z) if single else (1., z)
            P[:, j, 0, 0] += f0 * f0; P[:, j, 0, 1] += f0 * f1; P[:, j, 1, 1] += f1 * f1
            b[:, j, 0] += f0 * y; b[:, j, 1] += f1 * y; x = a
        if e in marks: out.append(tot.copy())
    return np.array(out)

r = np.random.default_rng(1)
print('episodes', marks)
bound = H * S ** 2 * (1 + np.log(marks)) / K
res = {}
for kind in ('tied', 'known', 'free', 'spread'):
    L = life(kind, r); res[kind] = L.mean(1); assert np.isfinite(L).all()
    print(f'{kind:7s} mean loss', L.mean(1).round(1), 'median', np.median(L, 1).round(1), 'se', (L.std(1) / N ** .5).round(1), 'worst tenth', np.quantile(L, .9, axis=1).round(1))
print('H s2 (1+log E)/k', bound.round(1), '(one episode of pay to be added)')
assert (res['tied'] < bound).all()
for d in (3, 30):
    t = r.normal(size=(200000, d)); u = r.normal(size=t.shape); u /= np.linalg.norm(u, axis=1, keepdims=True)
    print('d', d, 'picked by the body', (t ** 2).sum(1).mean().round(2), 'independent', ((t * u).sum(1) ** 2).mean().round(2))
