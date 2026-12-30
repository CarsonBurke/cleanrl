"""How well can ONE fixed setting of the weights of belief_points_v9's body do, found in hindsight?
Body: m <- B erf(sqrt(pi)/2 (A_o m + c_o) / B) per symbol o, chances = softmax(R m + b). Measurement only, not a learner:
fitted by many passes over other lives (seeds 1-3, all 12 lives, and seed 4, lives 6-11), scored on seed 4, lives 0-5, whole life.
If its loss per row is near 0 the body can hold the stream and what a belief loses is learning; if not, it is the class.
Scored restart = best on the fitted lives, never on the scored ones. With LIFE and ROWS: fitted by many passes over the first ROWS rows of that one seed-4 life only (6-11), scored as before.
That asks whether one life holds enough evidence. Usage: class_ceiling_v1.py BODY D [ITERS [LIFE ROWS]]"""
import sys, math, time
import numpy as np, torch
body, D, iters = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3000
W, dev, K, H = 9, 'cuda', 16, 64
torch.manual_seed(1); torch.backends.cuda.matmul.allow_tf32 = True
def load(s):
    f = open(f'/var/tmp/oab/neon/stream_{body}_s{s}.bin', 'rb'); L, T = np.fromfile(f, 'i4', 2); n = L * T
    a, w, r = (np.fromfile(f, 'u1', n).reshape(L, T).astype('i8') for _ in range(3)); return a, w, r, np.fromfile(f, 'f8', n).reshape(L, T)
d = [load(s) for s in (1, 2, 3, 4)]
tr = [torch.tensor(np.concatenate([x[i] for x in d[:3]] + [d[3][i][6:]]), device=dev) for i in range(4)]
te = [torch.tensor(d[3][i][:6], device=dev) for i in range(4)]
one = len(sys.argv) > 5
if one: life, rows = int(sys.argv[4]), int(sys.argv[5]); tr = [torch.tensor(d[3][i][life:life + 1, :rows], device=dev) for i in range(4)]
T, TS = tr[0].shape[1], te[0].shape[1]
A = torch.nn.Parameter(torch.eye(D, device=dev).repeat(K, W + 4, 1, 1) * .8 + .3 * torch.randn(K, W + 4, D, D, device=dev))
c = torch.nn.Parameter(.5 * torch.randn(K, W + 4, D, device=dev)); R = torch.nn.Parameter(.5 * torch.randn(K, W + 4, D, device=dev))
b = torch.nn.Parameter(torch.zeros(K, W + 4, device=dev)); lB = torch.nn.Parameter(torch.linspace(0, math.log(8), K, device=dev))
with torch.no_grad(): A[:, W + 3] = 0; c[:, W + 3] = 0   # the start symbol leaves zero content, as in v9; its slopes are cut below
ps = [A, c, R, b, lB]; k = torch.arange(K, device=dev)[:, None]; hs = math.sqrt(math.pi) / 2
def move(m, o, B):                                   # m K x N x D, o N
    return B * torch.erf(hs / B * (torch.einsum('knij,knj->kni', A[:, o], m) + c[:, o]))
def run(m, a, w, r, last):                           # rows first: a[t] over N lives; symbol W+3 = start of life, touches nothing learnt elsewhere
    B = lB.exp()[:, None, None]; ms, mr, sy = [], [], torch.where(a == 1, w, torch.full_like(w, W))
    for t in range(a.shape[0]):
        m = move(m, last, B); ms.append(m); m = move(m, sy[t], B); mr.append(m); last = W + 1 + r[t]
    M, U = torch.stack(ms, 1), torch.stack(mr, 1)    # K x t x N x D
    lw = (torch.einsum('kjd,ktnd->ktnj', R[:, :W], M) + b[:, None, None, :W]).log_softmax(-1).gather(-1, w[None, ..., None].expand(K, -1, -1, -1))[..., 0]
    z = torch.einsum('kjd,ktnd->ktnj', R[:, W:], U) + b[:, None, None, W:]; z = torch.where(a[None, ..., None] == 1, z[..., 2:], z[..., :2])
    return m, last, a[None] * lw + z.log_softmax(-1).gather(-1, r[None, ..., None].expand(K, -1, -1, -1))[..., 0]
P = 128 if one else 8; n = tr[0].shape[0]; N = n * P; li = torch.arange(n, device=dev).repeat(P); pos = torch.randint(0, T - H, (N,), device=dev)
opt = torch.optim.Adam(ps, 1e-2, betas=(.9, .99)); m = torch.zeros(K, N, D, device=dev); last = torch.full((N,), W + 3, device=dev); t0 = time.time(); keep = []
for it in range(iters):
    for g in opt.param_groups: g['lr'] = 1e-2 * (1 - it / iters) + 1e-5
    ix = pos + torch.arange(H, device=dev)[:, None]; a, w, r, tl = (x[li, ix] for x in tr)
    m, last, lp = run(m.detach(), a, w, r, last); e = (tl - lp).mean((1, 2)) / math.log(2); opt.zero_grad(); e.sum().backward(); A.grad[:, W + 3] = 0; c.grad[:, W + 3] = 0
    for p in ps:                                     # each restart clipped by itself
        q = p.grad.reshape(K, -1); q *= (1 / q.norm(dim=1, keepdim=True).clamp(min=1)); 
    opt.step(); pos += H; over = pos > T - H
    pos = torch.where(over, torch.randint(0, T - H, (N,), device=dev), pos); m = torch.where(over[None, :, None], 0., m.detach()); last = torch.where(over, W + 3, last)
    if it >= iters - iters // 10: keep.append(e.detach())
    if it % (iters // 6) == 0: print(it, 'bits per 1000 rows over truth, best and middle restart: %.1f %.1f' % (1000 * e.min(), 1000 * e.median()), '%.0fs' % (time.time() - t0), flush=True)
fit = torch.stack(keep).mean(0); j = fit.argsort()
with torch.no_grad():
    m = torch.zeros(K, 6, D, device=dev); last = torch.full((6,), W + 3, device=dev); out = []; x = [v.T for v in te]
    for s in range(0, TS, 500):
        m, last, lp = run(m, *(v[s:s + 500] for v in x[:3]), last); out.append((x[3][s:s + 500][None] - lp).sum(1) / math.log(2))
o = torch.stack(out, 1)                              # K x blocks x lives
print(body, 'D', D, *(('one life', life, 'rows', rows) if one else ()), 'fitted, per 1000 rows, restarts in order:', ' '.join('%.1f' % (1000 * v) for v in fit[j]))
np.savez(f'/var/tmp/oab/lead/fit_{body}_D{D}{"_life%d_%d" % (life, rows) if one else ""}.npz', A=A.detach().cpu(), c=c.detach().cpu(), R=R.detach().cpu(), b=b.detach().cpu(), B=lB.exp().detach().cpu(), fitted=fit.cpu(), order=j.cpu(), scored=(o.sum(1).mean(1) / TS).cpu())
for q in j[:3]: print('  scored lives, restart', int(q), 'B %.2f' % lB[q].exp(), '| per 1000 rows %.1f' % (o[q].sum(0).mean() / TS * 1000), '| first 10k rows, per life:', ' '.join('%.0f' % v for v in o[q][:20].sum(0)))
