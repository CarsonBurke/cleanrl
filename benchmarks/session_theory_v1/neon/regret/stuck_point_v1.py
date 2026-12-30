"""Where does a one-pass belief stand when it stops improving? Takes the mean of v13's leading version after n rows of a life and, on
those same n rows, measures for the fixed setting: (1) slope and exact curvature H of the loss, and the information F that a
Gaussian belief accumulates (Gauss-Newton). Near a stationary point a belief whose precision is about prior + t F moves its mean by
d(delta)/dt = -(prior + t F)^-1 H delta, so along a direction with H < 0 it leaves like t^k, k = -(generalised eigenvalue of H, F):
slowly, where repeated passes leave exponentially in the number of passes. (2) whether plain descent from that very mean, over the
same rows, reaches a good setting (then the rows held it and the belief stood in its basin or on its rim).
Measurement only. Usage: stuck_point_v1.py LIFE N"""
import sys, math, time
import numpy as np, torch
life, n = int(sys.argv[1]), int(sys.argv[2]); dev, W, D, H, RI = 'cuda', 9, 4, 50, 100; hs = math.sqrt(math.pi) / 2; torch.set_default_dtype(torch.float64); t0 = time.time()
f = open('/var/tmp/oab/neon/stream_hybrid_s4.bin', 'rb'); L_, T = np.fromfile(f, 'i4', 2)
a, w, r = (torch.tensor(np.fromfile(f, 'u1', L_ * T).reshape(L_, T)[life].astype('i8'), device=dev) for _ in range(3)); tl = torch.tensor(np.fromfile(f, 'f8', L_ * T).reshape(L_, T)[life], device=dev)
sy = torch.where(a == 1, w, torch.full_like(w, W)); last = torch.cat([torch.full((1,), W + 3, device=dev), W + 1 + r[:-1]])
g = np.fromfile(f'/var/tmp/oab/lead/stuck_n{n}_l{life}.bin'); N, B = int(g[0]), float(g[2]); x = torch.tensor(g[4 + D:4 + N], device=dev); P = N - D
# layout as in the C file: per symbol D*D map then D shift; then per readout row D slopes and one offset
n1, n2 = D * D + D, D + 1
def logp(th, lo, hi, full=False):                    # th K x P; rows lo..hi in chunks with a run-in; K x (hi - lo) log-chances
    K = th.shape[0]; o = th[:, :12 * n1].view(K, 12, n1); A = torch.cat([o[..., :D * D], torch.zeros(K, 1, D * D, device=dev)], 1).view(K, 13, D, D); c = torch.cat([o[..., D * D:], torch.zeros(K, 1, D, device=dev)], 1)
    R = th[:, 12 * n1:].view(K, 13, n2); st = torch.arange(lo, hi, H, device=dev); m = torch.zeros(K, len(st), D, device=dev); ls, lr = [], []
    for t in range(-RI, H):
        i = (st + t); live = (i >= 0)[None, :, None]; i = i.clamp(0, T - 1)
        for z, s in ((0, last[i]), (1, sy[i])):
            u = (A[:, s] @ m[..., None])[..., 0] + c[:, s]; m = torch.where(live, B * torch.erf(hs / B * u), m)
            if t >= 0: (lr if z else ls).append((m @ R[..., :D].transpose(1, 2) + R[:, None, :, D])[..., W:] if z else (m @ R[:, :W, :D].transpose(1, 2) + R[:, None, :W, D]))
    q = lambda v: torch.stack(v, 2).flatten(1, 2)[:, :hi - lo]; ls, lr = q(ls), q(lr); A_ = a[lo:hi]
    lr = torch.where(A_[None, :, None] == 1, lr[..., 2:], lr[..., :2])
    lp = A_[None] * ls.log_softmax(-1).gather(-1, w[lo:hi][None, :, None].expand(K, -1, 1))[..., 0] + lr.log_softmax(-1).gather(-1, r[lo:hi][None, :, None].expand(K, -1, 1))[..., 0]
    return (lp, ls, lr) if full else lp
def excess(th, lo, hi): return (tl[lo:hi].sum() - logp(th, lo, hi).sum(1)) / math.log(2)
def grad(th):
    th = th.clone().requires_grad_(); (-logp(th, 0, n).sum()).backward(); return th.grad
pr = torch.ones(P, device=dev); 
G = grad(x[None])[0]; h = 1e-4; I = torch.eye(P, device=dev); Hs = torch.empty(P, P, device=dev); J1, J2 = [], []; bs = 32
for i in range(0, P, bs):
    d = I[i:i + bs] * h; Hs[i:i + bs] = (grad(x + d) - grad(x - d)) / 2 / h
    with torch.no_grad(): _, p1, p2 = logp(x + d, 0, n, True); _, m1, m2 = logp(x - d, 0, n, True); J1.append(((p1 - m1) / 2 / h).float()); J2.append(((p2 - m2) / 2 / h).float())
Hs = (Hs + Hs.T) / 2; J1, J2 = torch.cat(J1), torch.cat(J2)
with torch.no_grad(): _, l1, l2 = logp(x[None], 0, n, True)
def gn(J, l, wt): p = l[0].softmax(-1).float(); c = (J - (J * p).sum(-1, keepdim=True)) * p.sqrt() * wt[None, :, None].float().sqrt(); c = c.flatten(1); return (c @ c.T).double()
F = gn(J1, l1, a[:n].double()) + gn(J2, l2, torch.ones(n, device=dev, dtype=torch.float64))
def gen(M):                                            # exponents of H against M, most unstable first, with directions
    e, V = torch.linalg.eigh(M); R_ = V / e.sqrt(); q, U = torch.linalg.eigh(R_.T @ Hs @ R_); return q, R_ @ U
Pc = torch.tensor(g[4 + N:4 + N + N * N].reshape(N, N)[D:, D:], device=dev)
prior = torch.tensor(np.r_[np.tile(np.r_[np.full(D * D, 1 / .09), np.ones(D)], 12), np.ones(13 * n2)], device=dev)
q, V = gen(F + torch.diag(prior)); ev = torch.linalg.eigvalsh(Hs + torch.diag(prior))
print(f'life {life} n {n} B {B:.0f} | setting at the mean, bits over truth per 1,000 rows: rows 1..n {excess(x[None], 0, n)[0] / n * 1e3:.0f}, next n {excess(x[None], n, 2 * n)[0] / n * 1e3:.0f}')
print(f'  possible drop if quadratic, G M^-1 G / 2 = {(G @ torch.linalg.solve(F + torch.diag(prior), G)) / 2 / math.log(2):.1f} bits | negative curvatures of loss + prior: {(ev < 0).sum()} of {P} | escape powers k (delta ~ t^k):', ' '.join('%.2f' % -v for v in q[:6]))
v = V[:, 0]; Pi_ratio = (v @ Pc @ v) / (v @ torch.linalg.inv(F + torch.diag(prior)) @ v); print(f'  width kept along the first such direction / width at the information of these rows: {Pi_ratio:.3g}')
# descent from the mean, on loss + prior distance (every row, many passes), 8 copies: exact mean, then small kicks of .001 to .01 of the birth's width
K = 8; torch.manual_seed(1); th = (x + torch.randn(K, P, device=dev) / prior.sqrt() * torch.tensor([0, 0, .001, .001, .003, .003, .01, .01], device=dev)[:, None]).float(); mu0 = torch.zeros(P, device=dev); mu0[:12 * n1] = torch.cat([torch.eye(D, device=dev).flatten(), torch.zeros(D, device=dev)]).repeat(12)
torch.set_default_dtype(torch.float32); th.requires_grad_(); opt = torch.optim.Adam([th], 5e-3); IT = 800; pr32, mu32 = prior.float(), mu0.float()
for it in range(IT):
    opt.param_groups[0]['lr'] = 5e-3 * (1 - it / IT) + 1e-5; J = (-logp(th, 0, n).sum(1) + ((th - mu32) ** 2 * pr32).sum(1) / 2) / n; opt.zero_grad(); J.sum().backward(); opt.step()
    if it % 200 == 0: print('  pass', it, '%.0fs' % (time.time() - t0), flush=True)
with torch.no_grad(): e1, e2 = excess(th, 0, n) / n * 1e3, excess(th, n, 2 * n) / n * 1e3
print('  after 800 passes of descent from the mean, per 1,000: rows 1..n', ' '.join('%.0f' % v for v in e1), '| next n', ' '.join('%.0f' % v for v in e2), '| %.0fs' % (time.time() - t0))
