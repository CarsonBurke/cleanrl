"""The critic misses a part of the LEVEL (size mL) that the acts move; the best way L th stays in reach. Rows as in refit_all_lived_rows.py.
ls:    all rows refitted, slopes through both sides. The miss leans the act slopes and leaves no trace in the residual.
one:   same level fit, act slopes from sum s_j delta_j = 0, s_j = L_j'(a_j - c_j), c the held mean act, delta the one-turn residual.
fade:  sum (s_j + W_j) delta_j = 0 (Astra), W_j = what of the episode's earlier s the present place still shows, learnt one turn at a time from
       W_next = E[W + s | next place] on random features of the place. Any level miss telescopes away. No horizon and no discount is set.
trace: W_j by regressing the whole running sum of s on the place (a long random walk: breaks at H >= 200; run with argument `trace`).
balance: (argument `balance`, Astra) no fit of W at all. Level from Phi'delta = 0, slopes from s'delta = 0; eliminating the level turns s into
       z = s + Phi B, B = -(D'Phi)^-1 D's, so D'z = 0 exactly. Phi = the critic's level features and turns left; balance+ adds the place features of fade.
         ls+, fade+: controls whose level gets those extra features too (they could hold part of the miss).
Covariance of the moment fits: sandwich with the rows' own delta^2, cross-turn terms left out; prior on th kept."""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
k, nf, p, dx, rho, nz = 2, 4, 4, 3, 5., 24
def run(kind, H, mL, sw, T=4000, N=100, seed=1):
    r = np.random.default_rng(seed); q = np.random.default_rng(seed + 99); A = r.normal(size=(N, dx, dx)); A *= .9 / np.linalg.norm(A, 2, axis=(1, 2))[:, None, None]; Bm = r.normal(size=(N, dx, k)) * .7; Wf = r.normal(size=(N, nf, dx)); WL = r.normal(size=(N, k * p, dx)); bL = r.uniform(0, 6.28, (N, k * p)); Wm = 1.5 * r.normal(size=(N, dx)); bm = r.uniform(0, 6.28, N); Wz = 1.5 * r.normal(size=(nz, dx)); bz = r.uniform(0, 6.28, nz)
    w = r.normal(size=(N, nf)); th = r.normal(size=(N, p)) / p ** .5; ph = lambda x: np.tanh(np.einsum('nij,nj->ni', Wf, x)); LL = lambda x: np.cos(np.einsum('nij,nj->ni', WL, x) + bL).reshape(N, k, p)
    V = lambda f, L, x, left: (f * w).sum(1) + mL * np.cos((Wm * x).sum(1) + bm) + rho * left + (np.einsum('nka,na->nk', L, th) ** 2).sum(1) / 2
    m = np.zeros((N, p)); rich = kind in ('ls+', 'fade+'); nl = nf + (nz if rich else 0); cf = lambda x, f: np.concatenate([f, np.cos(x @ Wz.T + bz)], 1) if rich else f; lv = np.zeros((N, nl + 1)); P = np.tile(np.eye(p), (N, 1, 1)); x = r.normal(size=(N, dx)); lost = np.zeros(N); out = {}; nxt = 20
    F = np.zeros((N, T, nl + 1)); La = np.zeros((N, T, k, p)); Ln = La.copy(); X = np.zeros((N, T, k)); Cn = X.copy(); Y = np.zeros((N, T)); Z = np.zeros((N, T, nz + dx + 1)); Ts = np.zeros((N, T, p)); Fraw = np.zeros((N, T, nf + 1)); tr = np.zeros((N, p))
    for t in range(T):
        age = t % H; last = age == H - 1; f, L = ph(x), LL(x); g = np.einsum('nka,na->nk', L, th); c = np.einsum('nka,na->nk', L, m); S = np.einsum('nka,nab,nkb->n', L, P, L)
        a = c + np.einsum('nka,na->nk', L, np.einsum('nab,nb->na', np.linalg.cholesky(P + 1e-13 * np.eye(p)), q.normal(size=(N, p)))) / np.sqrt(np.maximum(1, S))[:, None]; l = ((a - g) ** 2).sum(1) / 2; lost += l
        x2 = np.einsum('nij,nj->ni', A, x) + np.tanh(np.einsum('nij,nj->ni', Bm, a)); f2, L2 = ph(x2), LL(x2); Y[:, t] = V(f, L, x, H - age) - l - (0 if last else V(f2, L2, x2, H - age - 1)) + sw * q.normal(size=N)
        Fraw[:, t] = np.concatenate([f, np.full((N, 1), float(H - age))], 1); F[:, t] = np.concatenate([cf(x, f) - cf(x2, f2) * (not last), np.ones((N, 1))], 1); La[:, t] = L; Ln[:, t] = L2 * (not last); X[:, t] = a; Cn[:, t] = c; Z[:, t] = np.concatenate([np.ones((N, 1)), x, np.cos(x @ Wz.T + bz)], 1); Ts[:, t] = tr
        tr = np.zeros((N, p)) if last else tr + np.einsum('nka,nk->na', L, a - c); n = t + 1
        if n >= nxt:
            nxt = max(n + 1, int(n * 1.1)); y, Fn, Lx, Lp, Xn = Y[:, :n], F[:, :n], La[:, :n], Ln[:, :n], X[:, :n]; Fp = np.einsum('nta,ntb->nab', Fn, Fn) + 1e-4 * np.eye(nl + 1)
            def res(m, lv): cu, c2 = np.einsum('ntka,na->ntk', Lx, m), np.einsum('ntka,na->ntk', Lp, m); return y + (Xn ** 2).sum(2) / 2 + (c2 ** 2).sum(2) / 2 - (Xn * cu).sum(2) - np.einsum('nta,na->nt', Fn, lv), cu, c2
            if kind[:2] == 'ls':
                pri = np.diag(np.r_[np.ones(p), np.full(nl + 1, 1e-4)]); s2 = np.maximum((res(m, lv)[0] ** 2).mean(1), sw ** 2)
                for _ in range(6):
                    e, cu, c2 = res(m, lv); J = np.concatenate([np.einsum('ntka,ntk->nta', Lx, Xn) - np.einsum('ntka,ntk->nta', Lp, c2), Fn], 2); s2 = np.maximum((e ** 2).mean(1), sw ** 2); Hs = np.einsum('nta,ntb->nab', J, J) / s2[:, None, None] + pri; psi = np.concatenate([m, lv], 1); old = (e ** 2).sum(1) / s2 + np.einsum('na,ab,nb->n', psi, pri, psi); st = np.linalg.solve(Hs, (np.einsum('nta,nt->na', J, e) / s2[:, None] - psi @ pri)[:, :, None])[:, :, 0]; done = np.zeros(N, bool)
                    for h in (1., .3, .1): new = psi + h * st; e2 = res(new[:, :p], new[:, p:])[0]; ok = ~done & ((e2 ** 2).sum(1) / s2 + np.einsum('na,ab,nb->n', new, pri, new) < old); m = np.where(ok[:, None], new[:, :p], m); lv = np.where(ok[:, None], new[:, p:], lv); done |= ok
                P = np.linalg.inv(Hs)[:, :p, :p]
            else:
                s = np.einsum('ntka,ntk->nta', Lx, Xn - Cn[:, :n]); z = s
                if kind == 'trace': Zn = Z[:, :n]; b = np.linalg.solve(np.einsum('nta,ntb->nab', Zn, Zn) + np.eye(Zn.shape[2]), np.einsum('nta,ntb->nab', Zn, Ts[:, :n])); z = s + np.einsum('nta,nab->ntb', Zn, b)
                if kind[:4] == 'fade':   # W_next = E[W + s | next place], one turn at a time; no W at an episode's start
                    Zn = Z[:, :n, 1:]; Zn = Zn - Zn.mean(1, keepdims=True); go = np.arange(n - 1)[(np.arange(n - 1) + 1) % H != 0]; nx, pv, fresh = Zn[:, go + 1], Zn[:, go] * (go % H != 0)[None, :, None], None
                    b = np.linalg.solve(np.einsum('nta,ntb->nab', nx, nx - pv) + np.eye(Zn.shape[2]), np.einsum('nta,ntb->nab', nx, s[:, go])); z = s + np.einsum('nta,nab->ntb', Zn, b) * (np.arange(n) % H != 0)[None, :, None]; ratio = (np.einsum('nta->n', (z - s) ** 2) / np.einsum('nta->n', s ** 2))
                if kind[:7] == 'balance':
                    i = np.arange(n); more = Z[:, :n, 1:]; mf = more[:, :, dx:] if kind == 'balance+' else more[:, :, :0]; ph0 = np.concatenate([Fraw[:, :n], mf], 2); dph = ph0.copy(); go = i[:-1][(i[:-1] + 1) % H != 0]; dph[:, go] -= ph0[:, go + 1]
                    dph[:, n - 1] = 0; ph0[:, n - 1] = 0; s = s.copy(); s[:, n - 1] = 0   # the newest row has no next place on the tape yet
                    G = np.einsum('nta,ntb->nab', ph0, dph) + 1e-4 * np.eye(ph0.shape[2]); z = s - np.einsum('nta,nab->ntb', ph0, np.linalg.solve(G.transpose(0, 2, 1), np.einsum('nta,ntb->nab', dph, s))); ratio = np.einsum('nta->n', (z - s) ** 2) / np.einsum('nta->n', s ** 2)
                    for _ in range(6):
                        e, cu, _c = res(m, 0 * lv); e = e - np.einsum('nta,na->nt', dph, np.linalg.solve(G, np.einsum('nta,nt->na', ph0, e)[:, :, None])[:, :, 0]); U = np.einsum('ntka,ntk->nta', Lx, Xn - cu); M = np.einsum('nta,ntb->nab', z, U); Om = np.einsum('nta,ntb,nt->nab', z, z, e ** 2 + 1e-8) + 1e-10 * np.eye(p); P = np.linalg.inv(np.eye(p) + np.einsum('nab,nac->nbc', M, np.linalg.solve(Om, M)))
                        m = m + .5 * (np.einsum('nab,nb->na', P, np.einsum('nab,na->nb', np.linalg.solve(Om, M), np.einsum('nab,nb->na', M, m) + np.einsum('nta,nt->na', z, e))) - m)
                for _ in range(6 if kind[:7] != 'balance' else 0):
                    e = res(m, lv)[0]; lv = lv + np.linalg.solve(Fp, np.einsum('nta,nt->na', Fn, e)[:, :, None])[:, :, 0]; e, cu, c2 = res(m, lv); U = np.einsum('ntka,ntk->nta', Lx, Xn - cu); M = np.einsum('nta,ntb->nab', z, U); Om = np.einsum('nta,ntb,nt->nab', z, z, e ** 2 + 1e-8) + 1e-10 * np.eye(p); K = np.einsum('nab,nac->nbc', M, np.linalg.solve(Om, M)); P = np.linalg.inv(np.eye(p) + K)
                    keep = np.einsum('ntka,na->ntk', Lx, m); mn = np.einsum('nab,nb->na', P, np.einsum('nab,na->nb', np.linalg.solve(Om, M), np.einsum('nab,nb->na', M, m) + np.einsum('nta,nt->na', z, e))); m = m + .5 * (mn - m)
        if n in (250, 1000, 4000): er = m - th; out[n] = (np.median(lost), lost.mean(), np.median(np.einsum('na,nab,nb->n', er, np.linalg.inv(P + 1e-14 * np.eye(p)), er) / p), np.median(np.linalg.norm(er, axis=1)), S.mean(), np.median(ratio) if kind[:4] in ('fade', 'bala') else 0.)
        x = r.normal(size=(N, dx)) if last else x2
    return out
if __name__ == '__main__':
    cs = [(kd, H, mL, .1) for H, mL in ((20, 0.), (20, 1.), (200, 1.), (1000, 1.), (1000, 3.)) for kd in (('ls', 'one', 'trace' if 'trace' in sys.argv else 'fade') if 'balance' not in sys.argv else ('balance', 'balance+', 'ls+', 'fade+'))]
    with ProcessPoolExecutor(15) as ex:
        for (kd, H, mL, _), o in zip(cs, ex.map(run, *zip(*cs))):
            col = lambda i, f: ' / '.join(format(v[i], f) for v in o.values())
            print(f'H {H:4d} level miss {mL:.0f} {kd:7s}: lost {col(0, ".0f")} mean {o[4000][1]:.0f} | error of slopes {col(3, ".2f")} | sq error/stated {col(2, ".2g")} | spread {col(4, ".1g")}' + (f' | W^2/s^2 {col(5, ".2g")}' if kd in ('fade', 'fade+', 'balance') else ''), flush=True)
            if kd == 'fade': assert o[4000][2] < 1.5
