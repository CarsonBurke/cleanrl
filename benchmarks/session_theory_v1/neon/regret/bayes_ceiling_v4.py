"""v4: p is the birth the learner really had (v13 draws the mean of every word slope and keeps the birth width around it; v3 used mean
zero, another prior; found by Astra), run-in 1,000 rows and not 200, 192 draws, and no charge for choosing s (the bound holds for every q
at once). What is printed is an estimate of the ceiling with its error, not a certificate. Below, text of v3.
As bayes_ceiling_v1/v2 (a ceiling on what the exact belief loses over rows 1..n: E_q[loss] + KL(q || p) + 3 bits for eight births), with
q = N(c, s (prior + F)^-1): c found by descent on loss + prior distance from v13's own mean (stuck_point_v1.py), F the Gauss-Newton
information there, s from a short list (each gives a valid ceiling, so does the least up to log2 of their number; + 3 bits more).
Births: SA .3 and 1 both tried as p. Measurement only. Usage: bayes_ceiling_v4.py LIFE N"""
import sys, os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stuck_point_v1.py')).read(); cut = src.index('pr = torch.ones(P'); exec(src[:cut]); tail = src[src.index('# descent from the mean'):src.index("with torch.no_grad(): e1, e2")]
prior = torch.tensor(np.r_[np.tile(np.r_[np.full(D * D, 1 / .09), np.ones(D)], 12), np.ones(13 * n2)], device=dev); 
z_ = np.fromfile(f'/var/tmp/oab/lead/birth_l{life}.bin').reshape(8, N); g_ = torch.tensor(z_[int(round(math.log2(B))) + 4, D:], device=dev); a_ = 'th.requires_grad_()'; assert tail.count(a_) == 1
tail = tail.replace(a_, 'mu0 = g_.float(); ' + a_); exec(tail)
torch.set_default_dtype(torch.float64); th = th.detach().double(); mu0 = mu0.double(); h = 1e-4; I = torch.eye(P, device=dev)
with torch.no_grad(): J = -logp(th, 0, n).sum(1) + ((th - mu0) ** 2 * prior).sum(1) / 2; x = th[J.argmin()]; bs = 61
def gn(J, l, wt): p = l[0].softmax(-1).float(); c = (J - (J * p).sum(-1, keepdim=True)) * p.sqrt() * wt[None, :, None].float().sqrt(); c = c.flatten(1); return (c @ c.T).double()
with torch.no_grad():
    J1, J2 = [], []
    for i in range(0, P, bs): d = I[i:i + bs] * h; _, p1, p2 = logp(x + d, 0, n, True); _, m1, m2 = logp(x - d, 0, n, True); J1.append(((p1 - m1) / 2 / h).float()); J2.append(((p2 - m2) / 2 / h).float())
    _, l1, l2 = logp(x[None], 0, n, True); F = gn(torch.cat(J1), l1, a[:n].double()) + gn(torch.cat(J2), l2, torch.ones(n, device=dev, dtype=torch.float64)); del J1, J2
    C = torch.linalg.inv(F + torch.diag(prior)); C = (C + C.T) / 2; Lc = torch.linalg.cholesky(C); ld = 2 * Lc.diagonal().log().sum(); q2 = ((x - mu0) ** 2 * prior).sum()
    print(f'life {life} n {n} B {B:.0f} | centre: loss over truth {excess(x[None], 0, n)[0]:.0f}, prior distance {q2 / 2 / math.log(2):.0f} bits')
    H, RI = 200, 1000                                       # longer run-in for the ceiling itself
    for s in (.25, .15, .1, .06):
        kl = .5 * (s * (C.diagonal() * prior).sum() + q2 - P - ld - P * math.log(s) - prior.log().sum()) / math.log(2); z = torch.randn(192, P, device=dev); e = torch.cat([excess(x + math.sqrt(s) * z[i:i + 16] @ Lc.T, 0, n) for i in range(0, 192, 16)])
        print(f'  s {s}: exact belief loses at most {e.mean() + kl + 3:.0f} +- {e.std() / 192 ** .5:.0f} = loss of a draw {e.mean():.0f} (middle {e.median():.0f}) + KL {kl:.0f} + 3', flush=True)
print('%.0fs' % (time.time() - t0))
