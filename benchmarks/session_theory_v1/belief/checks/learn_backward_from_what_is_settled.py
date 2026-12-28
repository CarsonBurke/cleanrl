"""Sure physics, H turns, told worth of the best later way Q*_j(x,a) = phi(x)'w_j + a'L(x)th_j - |a|^2/2, features known, w_j, th_j and the body unknown
(Astra). An episode is written backward. Exact form: a place is settled when phi and every row of L lie in the span of its age's exact rows; a row is
exact when its landing is settled. The LAST unsettled place of an episode gives a new exact row, so at most sum_j dim episodes meet an unsettled place.
Graded form (lead): no yes/no. Each row is written with noise variance s0^2 + (variance of V* at its landing under the held ridge), so rows resting on
guesses count little by themselves. s0 = noise of the pay. Compared with `trust`: every label counted at s0. Acts: best by m plus departures of sd .1.
The body here is any walk; the pay is chosen so that the told worth above holds exactly."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
k, nf, p, dx = 2, 4, 4, 3; d = nf + p
def run(kind, H, sw, E, N=60, seed=0, sd=.1, miss=0.):
    r = np.random.default_rng(seed); lost = np.zeros(N); bad = np.zeros(N); out = {}; big = 0.
    A = r.normal(size=(N, dx, dx)); A *= .9 / np.linalg.norm(A, 2, axis=(1, 2))[:, None, None]; Bm = r.normal(size=(N, dx, k)) * .7; Wf = r.normal(size=(N, nf - 1, dx)); WL = r.normal(size=(N, k * p, dx)); bL = r.uniform(0, 6.28, (N, k * p))
    w = r.normal(size=(N, H + 1, nf)); w[:, H] = 0; th = r.normal(size=(N, H + 1, p)) / p ** .5; th[:, H] = 0
    ph = lambda x: np.concatenate([np.ones((N, 1)), np.tanh(np.einsum('nij,nj->ni', Wf, x))], 1); LL = lambda x: np.cos(np.einsum('nij,nj->ni', WL, x) + bL).reshape(N, k, p)
    P = np.tile(np.eye(d), (N, H, 1, 1)); m = np.zeros((N, H, d)); Q = np.tile(np.eye(d), (N, H, 1, 1)); mE = np.zeros((N, H, d))   # Q: projector off the span
    s0 = max(sw, 1e-6); Wm = r.normal(size=(N, k + 1, dx)) * 2; bm = r.uniform(0, 6.28, (N, H + 1, k + 1)); never = np.zeros(N); cal = []
    ms = lambda x, j: miss * (j < H) * np.cos(np.einsum('nij,nj->ni', Wm, x) + bm[:, j])   # parts of the best act and the level that no feature holds
    for e in range(1, E + 1):
        x = r.normal(size=(N, dx)); tape = []; un = np.zeros(N, bool)
        for j in range(H):
            f, L = ph(x), LL(x); F = np.concatenate([np.concatenate([f[:, None], np.zeros((N, 1, p))], 2), np.concatenate([np.zeros((N, k, nf)), L], 2)], 1)
            off = np.linalg.norm(np.einsum('nab,ncb->nca', Q[:, j], F), axis=2).max(1) > 1e-6; un |= off; mm = mE if kind == 'exact' else m; c = np.einsum('nka,na->nk', L, mm[:, j, nf:])
            b = ms(x, j); g = np.einsum('nka,na->nk', L, th[:, j]) + b[:, :k]; a = c + sd * r.normal(size=(N, k)) * (off[:, None] if kind == 'exact' else np.minimum(1, np.sqrt(np.einsum('nka,nab,nkb->nk', L, P[:, j, nf:, nf:], L)) / sd))
            lost += ((a - g) ** 2).sum(1) / 2; x2 = np.einsum('nij,nj->ni', A, x) + np.tanh(np.einsum('nij,nj->ni', Bm, a)); f2, L2 = ph(x2), LL(x2); b2 = ms(x2, j + 1); g2 = np.einsum('nka,na->nk', L2, th[:, j + 1]) + b2[:, :k]; never += (g ** 2).sum(1) / 2
            q = (f * w[:, j]).sum(1) + b[:, k] + (a * g).sum(1) - (a * a).sum(1) / 2; pay = q - (f2 * w[:, j + 1]).sum(1) - b2[:, k] - (g2 ** 2).sum(1) / 2 + sw * r.normal(size=N)
            tape.append((np.concatenate([f, np.einsum('nka,nk->na', L, a)], 1), pay + (a * a).sum(1) / 2, f2, L2, off)); x = x2
        for j in range(H - 1, -1, -1):
            X, y, f2, L2, off = tape[j]
            if j == H - 1: V = np.zeros(N); var = np.zeros(N); ok = np.ones(N, bool)
            else:
                mm = mE if kind == 'exact' else m; u = np.einsum('nka,na->nk', L2, mm[:, j + 1, nf:]); V = (f2 * mm[:, j + 1, :nf]).sum(1) + (u ** 2).sum(1) / 2; h = np.concatenate([f2, np.einsum('nka,nk->na', L2, u)], 1)
                F = np.concatenate([np.concatenate([f2[:, None], np.zeros((N, 1, p))], 2), np.concatenate([np.zeros((N, k, nf)), L2], 2)], 1); ok = np.linalg.norm(np.einsum('nab,ncb->nca', Q[:, j + 1], F), axis=2).max(1) < 1e-6
                S = np.einsum('nka,nab,nlb->nkl', L2, P[:, j + 1, nf:, nf:], L2); var = np.einsum('na,nab,nb->n', h, P[:, j + 1], h) + (S ** 2).sum((1, 2)) / 2
            t = y + V
            if kind == 'exact':
                res = np.einsum('nab,nb->na', Q[:, j], X); nr = np.linalg.norm(res, axis=1); new = ok & (nr > 1e-6); u = res / np.maximum(nr, 1e-300)[:, None]
                mE[:, j] += (new * (t - (X * mE[:, j]).sum(1)) / np.maximum(nr, 1e-300))[:, None] * u; Q[:, j] -= new[:, None, None] * u[:, :, None] * u[:, None, :]
            else:
                R = s0 ** 2 + (var if kind == 'graded' else 0); PX = np.einsum('nab,nb->na', P[:, j], X); G = PX / (R + (X * PX).sum(1))[:, None]
                m[:, j] += G * (t - (X * m[:, j]).sum(1))[:, None]; P[:, j] -= G[:, :, None] * PX[:, None, :]; P[:, j] = (P[:, j] + P[:, j].transpose(0, 2, 1)) / 2
        bad += un
        if kind == 'graded' and e in (30, 300, E): er = m - np.concatenate([w[:, :H], th[:, :H]], 2); cal.append(np.median(np.einsum('nja,njab,njb->nj', er, np.linalg.inv(P + 1e-15 * np.eye(d)), er) / d))
        if e in (30, 100, 300, 1000, 3000): out[e] = (np.median(lost), lost.mean(), bad.max(), np.median(never), list(cal))
    return out
if __name__ == '__main__':
    cs = [(kd, H, sw, 3000, 60, 0, .1, mi) for H, sw, mi in ((5, 0., 0.), (20, 0., 0.), (5, .01, 0.), (20, .01, 0.), (5, .3, 0.), (20, .3, 0.), (5, .3, .1), (20, .3, .1), (20, .3, .3)) for kd in ('exact', 'graded', 'trust') if kd != 'exact' or sw + mi == 0]
    with ProcessPoolExecutor(20) as ex: res = list(ex.map(run, *zip(*cs)))
    for (kd, H, sw, E, *_, mi), o in zip(cs, res):
        z = o[max(o)]; print(f'H {H:2d} noise {sw:4.2f} miss {mi:.1f} {kd:6s}: lost (median) at ' + ' / '.join(map(str, o)) + ' ep: ' + ' / '.join(f'{v[0]:.3g}' for v in o.values()) + f' | mean {z[1]:.3g} | never learning {z[3]:.3g}' + (f' | most unsettled episodes {z[2]:.0f} (bound {H * d})' if kd == 'exact' else '') + (' | squared error / stated at 30 / 300 / 3000 ep ' + ' / '.join(f'{c:.2g}' for c in z[4]) if kd == 'graded' else ''))
