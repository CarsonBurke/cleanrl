"""Why is a belief too sure to leave? v13's leading version after n rows holds covariance P. Three candidates for its precision, all from
the same rows: HERE = prior + information (Gauss-Newton) of rows 1..n at the final mean; PATH = prior + information of each block of 100
rows at the mean the version held when it read them (what a belief that linearises where it stands must hold); HELD = P^-1.
HELD near PATH, both over HERE: early rows entered at another setting. HELD over PATH: the write itself takes width away.
Widths are compared along directions v of steepest escape at the final mean (H v < 0 against HERE), as v'P v, and over all weights.
Measurement only. Usage: stuck_width_v1.py LIFE N    (needs v13 run with DUMP)"""
import sys, os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stuck_point_v1.py')).read(); exec(src[:src.index('# descent from the mean')])
M_ = 8; z = np.fromfile(f'{os.environ.get("PRE", "/var/tmp/oab/lead/stuck")}_n{n}_path_l{life}.bin'); nb = (len(z) - M_) // (M_ * N); lw = z[-M_:]; way = torch.tensor(z[:-M_].reshape(nb, M_, N)[:, int(lw.argmax()), D:], device=dev)
def info(th, lo, hi):                                  # as F above, for a block, in directions of all weights
    A1, A2 = [], []
    with torch.no_grad():
        for i in range(0, P, 61):
            d = I[i:i + 61] * h; _, p1, p2 = logp(th + d, lo, hi, True); _, m1, m2 = logp(th - d, lo, hi, True); A1.append(((p1 - m1) / 2 / h).float()); A2.append(((p2 - m2) / 2 / h).float())
        _, l1, l2 = logp(th[None], lo, hi, True); return gn(torch.cat(A1), l1, a[lo:hi].double()) + gn(torch.cat(A2), l2, torch.ones(hi - lo, device=dev, dtype=torch.float64))
F2 = torch.zeros(P, P, device=dev); early = None
for b in range(nb):
    F2 += info(way[b], 100 * b, min(100 * b + 100, n))
    if b + 1 == max(1, nb // 10): early = F2.clone()
Pr = torch.diag(prior); HERE, PATH = Pr + F, Pr + F2; iH, iP = torch.linalg.inv(HERE), torch.linalg.inv(PATH)
print('along the 6 steepest escapes, variance: HERE = 1 |', 'PATH', ' '.join('%.3g' % ((V[:, k] @ iP @ V[:, k]) / (V[:, k] @ iH @ V[:, k])) for k in range(6)), '| HELD', ' '.join('%.3g' % ((V[:, k] @ Pc @ V[:, k]) / (V[:, k] @ iH @ V[:, k])) for k in range(6)))
def rel(X, Y): e, U = torch.linalg.eigh(Y); R_ = U / e.sqrt(); return torch.linalg.eigvalsh(R_.T @ X @ R_)      # X against Y
for nm, X, Y in (('HELD / HERE', Pc, iH), ('PATH / HERE', iP, iH), ('HELD / PATH', Pc, iP)): q_ = rel(X, Y); print(f'  variance {nm}, all directions: lowest {q_[0]:.2g}, 10% {q_[P // 10]:.2g}, middle {q_[P // 2]:.2g}, 90% {q_[-P // 10]:.2g}, highest {q_[-1]:.2g} | log volume per weight {q_.log().mean():.2f}')
sh = [(V[:, k] @ early @ V[:, k]) / (V[:, k] @ F2 @ V[:, k]) for k in range(6)]; print('  share of PATH information along those directions read in the first tenth of rows:', ' '.join('%.2f' % s for s in sh), '| %.0fs' % (time.time() - t0))
for nm, X in (('here', iH), ('path', iP), ('held', Pc)): X.cpu().numpy().tofile(f'/var/tmp/oab/lead/swap_{nm}_n{n}_l{life}.bin')   # for the exchange test (SWAP in v13)
