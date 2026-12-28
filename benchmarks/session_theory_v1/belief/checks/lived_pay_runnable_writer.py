"""Only lived pay to the episode's end is read, by the coin; no belief over bodies, no critic fitted. Body (referee): x+ = A x + B Rot(x) a + w,
pay c'x+ - |a|^2/2, B unknown. Told best act Rot(x)'B'p_h, loss of a turn |a - best|^2/2 exactly; acts move x and so the features.
Writer: m, Lam frozen in an episode; act = L m +- sqrt(r) v; at its end regress sign*(lived pay - baseline) (Astra's episode update).
Checked: real pay lost against the told agent = sum of turn losses; gamma = sum z d / sum z^2 (< 1/2 is the premise); W = |m-th|^2_Lam stays bounded."""
import numpy as np
n, k, sw = 3, 2, .3
A = .8 * np.array([[.8, .6, 0], [-.6, .8, 0], [.1, .2, .7]]); c = np.array([1., .5, -.5]); w_ = np.array([.9, -1.3, .7])
def nearest(m, Lam, rho):                                              # nearest point in Lam of the ball known to hold th; never raises W
    bad = np.linalg.norm(m, axis=1) > rho
    if bad.any():
        w, V = np.linalg.eigh(Lam[bad]); y = np.einsum('nde,nd->ne', V, m[bad]) * w; lo = np.zeros(len(w)); hi = np.linalg.norm(y, axis=1) / rho
        for _ in range(50): mu = (lo + hi) / 2; out = np.linalg.norm(y / (w + mu[:, None]), axis=1) > rho; lo = np.where(out, mu, lo); hi = np.where(out, hi, mu)
        m[bad] = np.einsum('nde,ne->nd', V, y / (w + hi[:, None]))
    return m
def run(H, eps, N=600, seed=0, spend=1., S=None, b0=1.):
    r = np.random.default_rng(seed); d = n * k; th = b0 * r.normal(size=(N, d)) / d ** .5; m = np.zeros((N, d)); Lam = np.tile(np.eye(d) * d, (N, 1, 1))
    p = [np.zeros(n)]
    for h in range(H): p.append(c + A.T @ p[-1]) if h else p.append(c.copy())
    # p[h]: worth per unit of landing with h turns left counting this one: p_1 = c, p_{h+1} = c + A'p_h
    rho = 1.5 * b0; th *= np.minimum(1, rho / np.linalg.norm(th, axis=1))[:, None]                     # given: |th| <= rho
    S = S or (sw ** 2 * sum(q @ q for q in p[1:])) ** .5 + .5 * b0 ** 2 * max(q @ q for q in p)      # chance + size of a wrong mean act's own effect
    lost = np.zeros(N); real = np.zeros(N); told = np.zeros(N); sr = np.zeros(N); zz = np.zeros(N); ze = np.zeros(N); Wmax = np.zeros(N); out = {}
    for ep in range(eps):
        C = np.linalg.inv(Lam); x = .5 * r.normal(size=(N, n)); X = np.zeros((N, H, d)); sg = np.zeros((N, H)); pay = np.zeros((N, H)); rs = np.zeros((N, H)); base = np.zeros((N, H)); xt = x.copy()
        for i in range(H):
            q = p[H - i]; ang = x @ w_; co, si = np.cos(ang), np.sin(ang); Rt = np.stack([np.stack([co, -si], 1), np.stack([si, co], 1)], 1)     # Rot(x)
            L = np.einsum('nab,j->nbja', Rt, q).reshape(N, k, d)                                    # best = Rot'B'q, th = vec B (n x k)
            Q = L @ C @ L.transpose(0, 2, 1); rk = np.trace(Q, axis1=1, axis2=2); v = np.linalg.eigh(Q)[1][:, :, -1]
            s = r.choice([-1., 1.], N); am = np.einsum('nkd,nd->nk', L, m); a = am + spend * (s * np.sqrt(rk))[:, None] * v; best = np.einsum('nkd,nd->nk', L, th)
            lost += ((a - best) ** 2).sum(1) / 2; sr += rk; Bm = th.reshape(N, n, k); w = sw * r.normal(size=(N, n))
            base[:, i] = x @ (A.T @ q) + (am ** 2).sum(1) / 2 - rk / 2                                 # told worth if m were true, less later constants
            for hh in range(1, H - i): base[:, i] += 0.5 * np.einsum('nja,j->na', m.reshape(N, n, k), p[hh]).__pow__(2).sum(1)
            x = x @ A.T + np.einsum('nja,nab,nb->nj', Bm, Rt, a) + w; pay[:, i] = x @ c - (a ** 2).sum(1) / 2
            u = np.einsum('nja,j->na', Bm, q); xt = xt @ A.T + np.einsum('nja,na->nj', Bm, u) + w; told += xt @ c - (u ** 2).sum(1) / 2      # told agent, same chance
            b = np.einsum('nkd,nk->nd', L, v); X[:, i] = np.sqrt(rk)[:, None] * b / S; sg[:, i] = s; rs[:, i] = rk
        G = np.cumsum(pay[:, ::-1], 1)[:, ::-1]; later = np.cumsum(rs[:, ::-1], 1)[:, ::-1] - rs
        R = sg * (G + later / 2 - base) / S; z = np.einsum('nhd,nd->nh', X, m - th); zz += (z * z).sum(1); ze += (z * (z + R)).sum(1); real += pay.sum(1)
        Lam += X.transpose(0, 2, 1) @ X; m = m + np.linalg.solve(Lam, np.einsum('nhd,nh->nd', X, R)[:, :, None])[:, :, 0]; m = nearest(m, Lam, rho)
        e = m - th; Wmax = np.maximum(Wmax, np.einsum('nd,nde,ne->n', e, Lam, e))
        if (ep + 1) * H in (100, 1000, 10000): D = told - real; out[(ep + 1) * H] = (D.mean(), D.std() / N ** .5, lost.mean(), sr.mean(), ze.mean() / max(zz.mean(), 1e-9), 2 * ze.std() / N ** .5 / max(zz.mean(), 1e-9), Wmax.mean())
    return out
if __name__ == '__main__':
    for H, b0 in ((5, 1.), (20, 1.), (20, 3.)):
        for sp in (1., 0.):
            for T, (D, se, l, q, g, gs, W) in run(H, 10000 // H, spend=sp, b0=b0, N=600).items():
                print(f'H {H:2d} |B| {b0:.0f} {"rule    " if sp else "no spend"} T {T:5d}: real pay lost {D:8.1f} +-{se:4.1f}, turn losses {l:8.1f}, sum r {q:6.1f} | ' + (f'gamma {g:+.2f} +-{gs:.2f}, mean of max W {W:.1f}' if sp else ''))
                assert abs(D - l) < 5 * se + 1e-6
