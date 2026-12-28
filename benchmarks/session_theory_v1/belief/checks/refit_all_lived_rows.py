"""One belief over worth and way (body and row as in joint_write_of_worth_and_way.py), fitted to ALL lived rows at the present m:
least sum of squares of  pay + V(x') - Q(x, a),  V = phi'w + rho left + |Lth|^2/2,  Q = V - |a - Lth|^2/2,  slopes through both sides, prior on th kept.
Gauss-Newton with steps kept only where the sum falls, warm start, refit when the rows have grown by a tenth. Departures from the fit's own covariance.
theta x3, x10: the truth is that much larger than the prior says; one pass of single-row writes blows up there in some lives. miss .3: a part of the best
act no feature holds; by itself it costs .3^2/2 = .045 a turn, 135 in 3,000 turns."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
k, nf, p, dx, rho = 2, 4, 4, 3, 5.
def run(H, sw, ts, miss, warm, T=3000, N=100, seed=1, K=6):
    r = np.random.default_rng(seed); A = r.normal(size=(N, dx, dx)); A *= .9 / np.linalg.norm(A, 2, axis=(1, 2))[:, None, None]; Bm = r.normal(size=(N, dx, k)) * .7; Wf = r.normal(size=(N, nf, dx)); WL = r.normal(size=(N, k * p, dx)); bL = r.uniform(0, 6.28, (N, k * p)); Wm = 2 * r.normal(size=(N, k + 1, dx)); bm = r.uniform(0, 6.28, (N, k + 1))
    w = r.normal(size=(N, nf)); th = ts * r.normal(size=(N, p)) / p ** .5; ph = lambda x: np.tanh(np.einsum('nij,nj->ni', Wf, x)); LL = lambda x: np.cos(np.einsum('nij,nj->ni', WL, x) + bL).reshape(N, k, p); ms = lambda x: miss * np.cos(np.einsum('nij,nj->ni', Wm, x) + bm)
    d = p + nf + 1; P0 = np.diag(1 / np.r_[np.ones(p), np.full(d - p, 1e4)]); m = np.zeros((N, d)); P = np.tile(np.linalg.inv(P0), (N, 1, 1)); x = r.normal(size=(N, dx)); lost = np.zeros(N); out = {}; Xa = np.zeros((N, T, d)); La = np.zeros((N, T, k, p)); Y = np.zeros((N, T)); nxt = 1
    for t in range(T):
        age = t % H; last = age == H - 1; f, L, b = ph(x), LL(x), ms(x); g = np.einsum('nka,na->nk', L, th) + b[:, :k]; C = P[:, :p, :p]; S = np.einsum('nka,nab,nkb->n', L, C, L)
        a = np.einsum('nka,na->nk', L, m[:, :p]) + np.einsum('nka,na->nk', L, np.einsum('nab,nb->na', np.linalg.cholesky(C + 1e-13 * np.eye(p)), r.normal(size=(N, p)))) / np.sqrt(np.maximum(1, S))[:, None]
        l = ((a - g) ** 2).sum(1) / 2; lost += l; x2 = np.einsum('nij,nj->ni', A, x) + np.tanh(np.einsum('nij,nj->ni', Bm, a)); f2, L2, b2 = ph(x2), LL(x2) * (not last), ms(x2)
        V = lambda f, L, b, left: (f * w).sum(1) + b[:, k] + rho * left + ((np.einsum('nka,na->nk', L, th) + b[:, :k]) ** 2).sum(1) / 2
        Y[:, t] = V(f, L, b, H - age) - l - (0 if last else V(f2, LL(x2), b2, H - age - 1)) + sw * r.normal(size=N) + (a * a).sum(1) / 2; Xa[:, t] = np.concatenate([np.einsum('nka,nk->na', L, a), f - f2 * (not last), np.ones((N, 1))], 1); La[:, t] = L2; n = t + 1
        if n >= nxt or n < 60:
            nxt = max(n + 1, int(n * 1.1)); X0, Ln, y = Xa[:, :n], La[:, :n], Y[:, :n]
            def obj(m): u = np.einsum('ntka,na->ntk', Ln, m[:, :p]); e = y - np.einsum('nta,na->nt', X0, m) + (u ** 2).sum(2) / 2; return (e ** 2).sum(1) / sw ** 2 + np.einsum('na,ab,nb->n', m, P0, m), u, e
            starts = [m] + ([np.zeros_like(m)] if warm == 2 else []); best = None
            for m1 in starts:
                o, u, e = obj(m1); lam = np.full(N, 1e-3)
                for _ in range(K):   # Levenberg step kept only where the objective falls
                    X = X0.copy(); X[:, :, :p] -= np.einsum('ntka,ntk->nta', Ln, u); Hs = np.einsum('nta,ntb->nab', X, X) / sw ** 2 + P0; gr = np.einsum('nta,nt->na', X, e) / sw ** 2 - m1 @ P0
                    m2 = m1 + np.linalg.solve(Hs + lam[:, None, None] * np.eye(d) * np.einsum('naa->na', Hs)[:, None], gr[:, :, None])[:, :, 0]; o2, u2, e2 = obj(m2); ok = o2 < o; m1 = np.where(ok[:, None], m2, m1); o = np.where(ok, o2, o); u = np.where(ok[:, None, None], u2, u); e = np.where(ok[:, None], e2, e); lam = np.where(ok, lam / 10, lam * 10)
                best = (o, m1, Hs) if best is None else (np.minimum(o, best[0]), np.where((o < best[0])[:, None], m1, best[1]), np.where((o < best[0])[:, None, None], Hs, best[2]))
            m = best[1]; P = np.linalg.inv(best[2])
        if n in (100, 300, 1000, 3000): e = m[:, :p] - th; out[n] = (np.median(lost), lost.mean(), np.median(np.einsum('na,nab,nb->n', e, np.linalg.inv(P[:, :p, :p]), e) / p), np.mean(np.linalg.norm(e, axis=1) > .3 * ts))
        x = r.normal(size=(N, dx)) if last else x2
    return out
if __name__ == '__main__':
    cs = [(H, .3, ts, mi, 1) for H in (20, 1000) for ts, mi in ((1., 0.), (3., 0.), (10., 0.), (1., .3))]
    with ProcessPoolExecutor(8) as ex:
        for q, o in zip(cs, ex.map(run, *zip(*cs))): print(f'H {q[0]} theta x{q[2]:.0f} miss {q[3]}: lost median ' + ' / '.join(f'{v[0]:.3g}' for v in o.values()) + f' mean {o[3000][1]:.3g} | ratio ' + ' / '.join(f'{v[2]:.2g}' for v in o.values()) + ' | share far off ' + ' / '.join(f'{v[3]:.2f}' for v in o.values()))
        for q, o in zip(cs, ex.map(run, *zip(*cs))): assert np.isfinite(o[3000][1]) and (q[3] > 0 or o[3000][2] < 1.5)
