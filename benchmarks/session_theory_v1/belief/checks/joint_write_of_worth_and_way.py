"""One set of weights for all ages, written every turn from single rows (landing seen, pay seen), no body model. Told worth of the best later way:
Q*(x,a) = V-level(x) + a'Lth - |a|^2/2, V* = phi'w + rho (H - age) + |Lth|^2/2, features known, w, rho, th unknown; the walk is any walk.
joint (Astra): V* stays unknown on both sides of the row, y = pay + |a|^2/2 = (phi - phi')'w + rho + a'Lth - <L'L (landing), th th'>/2, linear in
   (th, w, rho, th th') with th th' freed; almost no prior on all but th. No guess is ever written as a label.
bent (lead): joint, but |Lth|^2/2 at the landing is taken straight at the held th, its second-order variance added to the row noise. No th th', so it scales.
graded (lead): label = y + V*(landing) by the held weights, noise = s0^2 + its variance under the held weights. trust: the same, noise s0^2 only.
Departure: variance tr L Cov(th) L' (at most 1), in a random direction shaped like L Cov L'. No lived return, no gamma, no episode is held.
Landing noise: the pay is set by the mean landing, so the worth of the actual landing scatters, tied to the row's own (phi'); sure physics has none."""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
k, nf, p, dx = 2, 4, 4, 3; iu = np.triu_indices(p); nl = len(iu[0]); wt = np.where(iu[0] == iu[1], 1., 2.); rho = 5.
def run(kind, H, sw, miss, T=30000, N=60, seed=0, sx=0.):
    r = np.random.default_rng(seed); A = r.normal(size=(N, dx, dx)); A *= .9 / np.linalg.norm(A, 2, axis=(1, 2))[:, None, None]; Bm = r.normal(size=(N, dx, k)) * .7; Wf = r.normal(size=(N, nf, dx)); WL = r.normal(size=(N, k * p, dx)); bL = r.uniform(0, 6.28, (N, k * p)); Wm = 2 * r.normal(size=(N, k + 1, dx)); bm = r.uniform(0, 6.28, (N, k + 1))
    w = r.normal(size=(N, nf)); th = r.normal(size=(N, p)) / p ** .5
    ph = lambda x: np.tanh(np.einsum('nij,nj->ni', Wf, x)); LL = lambda x: np.cos(np.einsum('nij,nj->ni', WL, x) + bL).reshape(N, k, p); ms = lambda x: miss * np.cos(np.einsum('nij,nj->ni', Wm, x) + bm)
    s0 = max(sw, .01); J = kind == 'joint'; d = p + nf + 1 + (nl if J else 0); P = np.tile(np.diag(np.r_[np.ones(p), np.full(d - p, 1e4 if J else 100.)]), (N, 1, 1)); m = np.zeros((N, d)); x = r.normal(size=(N, dx)); lost = np.zeros(N); never = np.zeros(N); out = {}
    for t in range(T):
        age = t % H; f, L, b = ph(x), LL(x), ms(x); c = np.einsum('nka,na->nk', L, m[:, :p]); g = np.einsum('nka,na->nk', L, th) + b[:, :k]
        S = np.einsum('nka,nab,nlb->nkl', L, P[:, :p, :p], L); q = np.einsum('nka,na->nk', L, np.einsum('nab,nb->na', np.linalg.cholesky(P[:, :p, :p] + 1e-14 * np.eye(p)), r.normal(size=(N, p)))); a = c + q / np.sqrt(np.maximum(1, np.trace(S, axis1=1, axis2=2)))[:, None]
        l = ((a - g) ** 2).sum(1) / 2; lost += l; never += (g ** 2).sum(1) / 2; last = age == H - 1; xb = np.einsum('nij,nj->ni', A, x) + np.tanh(np.einsum('nij,nj->ni', Bm, a)); fb, Lb, bb = ph(xb), LL(xb), ms(xb); x2 = xb + sx * r.normal(size=(N, dx)); f2, L2 = ph(x2), LL(x2)
        V = lambda f, L, b, left: (f * w).sum(1) + b[:, k] + rho * left + ((np.einsum('nka,na->nk', L, th) + b[:, :k]) ** 2).sum(1) / 2
        y = V(f, L, b, H - age) - l - (0 if last else V(fb, Lb, bb, H - age - 1)) + sw * r.normal(size=N) + (a * a).sum(1) / 2; al = np.einsum('nka,nk->na', L, a)
        if J: G2 = np.einsum('nka,nkb->nab', L2, L2)[:, iu[0], iu[1]] * wt * (not last); X = np.concatenate([al, f - f2 * (not last), np.ones((N, 1)), -G2 / 2], 1); R = s0 ** 2
        elif kind == 'bent':
            u = np.einsum('nka,na->nk', L2, m[:, :p]) * (not last); S2 = np.einsum('nka,nab,nlb->nkl', L2, P[:, :p, :p], L2) * (not last)
            X = np.concatenate([al - np.einsum('nka,nk->na', L2, u), f - f2 * (not last), np.ones((N, 1))], 1); y = y - (u * u).sum(1) / 2; R = s0 ** 2 + (S2 ** 2).sum((1, 2)) / 2
        else:
            X = np.concatenate([al, f, np.full((N, 1), float(H - age))], 1); R = s0 ** 2
            if not last:
                u = np.einsum('nka,na->nk', L2, m[:, :p]); y = y + (f2 * m[:, p:p + nf]).sum(1) + (H - age - 1) * m[:, -1] + (u * u).sum(1) / 2
                if kind == 'graded': h = np.concatenate([np.einsum('nka,nk->na', L2, u), f2, np.full((N, 1), H - age - 1.)], 1); S2 = np.einsum('nka,nab,nlb->nkl', L2, P[:, :p, :p], L2); R = R + np.einsum('na,nab,nb->n', h, P, h) + (S2 ** 2).sum((1, 2)) / 2
        PX = np.einsum('nab,nb->na', P, X); K = PX / (R + (X * PX).sum(1))[:, None]; m = m + K * (y - (X * m).sum(1))[:, None]; P = P - K[:, :, None] * PX[:, None]; P = (P + P.transpose(0, 2, 1)) / 2
        x = r.normal(size=(N, dx)) if last else x2
        if t + 1 in (100, 1000, 10000, 30000): e = m[:, :p] - th; out[t + 1] = (np.median(lost), lost.mean(), np.median(never), np.median(np.einsum('na,nab,nb->n', e, np.linalg.pinv(P[:, :p, :p]), e) / p))
    return out
if __name__ == '__main__':
    cs = [(kd, H, sw, mi, 30000, 60, 0, sx) for H, sw, mi, sx in ((20, 0., 0., 0.), (20, .3, 0., 0.), (200, .3, 0., 0.), (1000, .3, 0., 0.), (1000, .3, .1, 0.), (1000, .3, .3, 0.), (1000, .3, 0., .03), (1000, .3, 0., .1), (1000, .3, 0., .3)) for kd in ('joint', 'bent', 'graded', 'trust') if sx == 0 or kd != 'trust']
    with ProcessPoolExecutor(20) as ex: res = list(ex.map(run, *zip(*cs)))
    for (kd, H, sw, mi, *_, sx), o in zip(cs, res): print(f'H {H:4d} noise {sw:.1f} miss {mi:.1f} landing {sx:.2f} {kd:6s}: lost (median) at ' + ' / '.join(map(str, o)) + ' turns: ' + ' / '.join(f'{v[0]:.3g}' for v in o.values()) + f' | mean {o[max(o)][1]:.3g} | never learning {o[max(o)][2]:.3g} | sq error / stated ' + ' / '.join(f'{v[3]:.2g}' for v in o.values()))
