"""How much must the EXACT belief lose, at most, on one life? For births p (v12's prior, one memory range B and map spread SA) and any
q over settings, exact Bayes over the first n rows loses at most E_q[loss of a setting] + KL(q || p) over the true law, and mixing the
eight births adds at most 3 bits. So a q found by any means, here by gradient and from any start, proves a ceiling on what the exact
belief under the learner's own prior loses. If a learner sits far above, the rule is at fault; if it does not, this says nothing.
q is a Gaussian with full covariance about one point. Measurement only: it reads the rows many times and learns nothing on line.
Half the starts are the setting fitted on 42 other lives (class_ceiling_v1.py), rescaled to the birth's range (an exact symmetry); that
is allowed, the bound holds for every q. Training is on chunks with a run-in; the bound printed is from whole passes over fresh draws.
v2 of the starts: those at the fit begin narrow (.01 or .03 of the birth's width) with a tenth of the step. Usage: bayes_ceiling_v1.py BODY LIFE ROWS [ITERS]"""
import sys, math, time
import numpy as np, torch
body, life, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); iters = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
W, D, dev, hs, L2 = 9, 4, 'cuda', math.sqrt(math.pi) / 2, math.log(2); torch.manual_seed(1); torch.backends.cuda.matmul.allow_tf32 = True
f = open(f'/var/tmp/oab/neon/stream_{body}_s4.bin', 'rb'); L, T = np.fromfile(f, 'i4', 2)
a, w, r = (torch.tensor(np.fromfile(f, 'u1', L * T).reshape(L, T)[life, :n].astype('i8'), device=dev) for _ in range(3)); tl = torch.tensor(np.fromfile(f, 'f8', L * T).reshape(L, T)[life, :n], device=dev)
sy = torch.where(a == 1, w, torch.full_like(w, W)); last = torch.cat([torch.full((1,), W + 3, device=dev), W + 1 + r[:-1]])   # W+3: start, leaves zero
nA, nc, nR = 12 * D * D, 12 * D, 13 * D; P = nA + nc + nR + 13; K = 16
B = torch.tensor([1., 2, 4, 8] * 4, device=dev); SA = torch.tensor(([1.] * 4 + [.3] * 4) * 2, device=dev)
pm = torch.zeros(P, device=dev); pm[:nA] = torch.eye(D, device=dev).repeat(12, 1, 1).reshape(-1); ps = torch.ones(K, P, device=dev); ps[:, :nA] = SA[:, None]
mu = pm + ps * torch.randn(K, P, device=dev) * .5; mu[:, nA:] *= .5
try:
    z = np.load(f'/var/tmp/oab/lead/fit_{body}_D4.npz'); o = z['order']
    for k in range(8, 16):
        j = o[(k - 8) % 4]; s = float(B[k]) / float(z['B'].reshape(-1)[j]); bb = z['b'][j].copy(); bb[:9] -= bb[:9].mean(); bb[9:11] -= bb[9:11].mean(); bb[11:] -= bb[11:].mean()
        mu[k] = torch.tensor(np.concatenate([z['A'][j][:12].reshape(-1), (z['c'][j][:12] * s).reshape(-1), (z['R'][j] / s).reshape(-1), bb]), dtype=torch.float32, device=dev)
except FileNotFoundError: pass
sd0 = torch.full((K, 1), .1, device=dev); sd0[8:] = torch.tensor([.01] * 4 + [.03] * 4, device=dev)[:, None]; SC = torch.ones(K, device=dev); SC[8:] = .1   # starts at a fit: narrow, and slow steps, so they are not thrown out of it
print('bits of prior distance alone, starts at the fit:', ' '.join('%.0f' % v for v in ((mu - pm) ** 2 / ps ** 2).sum(1)[8:] / 2 / L2))
mu0 = mu.clone(); mu = torch.nn.Parameter(torch.zeros_like(mu)); ld = torch.nn.Parameter((ps * sd0).log()); lo = torch.nn.Parameter(torch.zeros(K, P, P, device=dev)); tri = torch.ones(P, P, device=dev).tril(-1)
def draw(S):                                          # S settings from each q
    e = torch.randn(K, S, P, device=dev); return (mu0 + SC[:, None] * mu)[:, None] + e @ (lo * tri).transpose(1, 2) * 1. + e * ld.exp()[:, None]
def kl(): return (((lo * tri).square().sum(2) + (2 * ld).exp() + (mu0 + SC[:, None] * mu - pm).square()) / ps ** 2 / 2 - .5 + ps.log() - ld).sum(1)
def losses(th, ix, m=None):                           # th K x S x P; ix t x S rows; returns nats K x t x S, memory
    S = th.shape[1]; A = th[..., :nA].view(K, S, 12, D, D); c = th[..., nA:nA + nc].view(K, S, 12, D); R = th[..., nA + nc:nA + nc + nR].view(K, S, 13, D); b = th[..., -13:]
    A = torch.cat([A, torch.zeros_like(A[:, :, :1])], 2); c = torch.cat([c, torch.zeros_like(c[:, :, :1])], 2); q = torch.arange(S, device=dev); Bk = B[:, None, None]
    if m is None: m = torch.zeros(K, S, D, device=dev)
    ms, us, l1, l2 = [], [], last[ix], sy[ix]
    for t in range(ix.shape[0]):
        m = Bk * torch.erf(hs / Bk * ((A[:, q, l1[t]] @ m[..., None])[..., 0] + c[:, q, l1[t]])); ms.append(m)
        m = Bk * torch.erf(hs / Bk * ((A[:, q, l2[t]] @ m[..., None])[..., 0] + c[:, q, l2[t]])); us.append(m)
    M, U = torch.stack(ms, 2), torch.stack(us, 2)     # K S t D
    aw, ww, rw = a[ix].T, w[ix].T, r[ix].T            # S t
    lw = (M @ R[:, :, :9].transpose(2, 3) + b[:, :, None, :9]).log_softmax(-1).gather(-1, ww[None, ..., None].expand(K, -1, -1, 1))[..., 0]
    v = U @ R[:, :, 9:].transpose(2, 3) + b[:, :, None, 9:]; v = torch.where(aw[None, ..., None] == 1, v[..., 2:], v[..., :2])
    return -(aw[None] * lw + v.log_softmax(-1).gather(-1, rw[None, ..., None].expand(K, -1, -1, 1))[..., 0]).transpose(1, 2), m
H, RI, S = 64, 32, 64; opt = torch.optim.Adam([{'params': [mu], 'lr': 1e-2}, {'params': [ld], 'lr': 1e-2}, {'params': [lo], 'lr': 1e-3}], betas=(.9, .99)); base = [g['lr'] for g in opt.param_groups]; t0 = time.time(); truth = -tl.sum().item()
for it in range(iters):
    for g, l in zip(opt.param_groups, base): g['lr'] = l * (1 - it / iters) + 1e-5
    s0 = torch.randint(-RI - H + 1, n, (S,), device=dev); ix = s0 + torch.arange(RI + H, device=dev)[:, None]; ok = (ix >= 0) & (ix < n); ok[:RI] = False   # every row equally likely to be scored
    # rows before the life's start repeat the start symbol, so memory is zero there as in the life itself
    ix = ix.clamp(0, n - 1); th = draw(S)
    l, _ = losses(th, ix); l = l * ok[None]; e = l.sum((1, 2)) / S / H * (n + RI + H - 1); J = e + kl(); opt.zero_grad(); (J / n).sum().backward()
    for p in (mu, ld, lo): g = p.grad.reshape(K, -1); g *= 1 / g.norm(dim=1, keepdim=True).clamp(min=1)
    opt.step()
    if it % (iters // 5) == 0: print(it, 'bits over truth, best start (noisy): %.0f' % ((J.min().item() - truth) / L2), '%.0fs' % (time.time() - t0), flush=True)
np.savez(f'/var/tmp/oab/lead/q_{body}_l{life}_{n}.npz', mu=(mu0 + SC[:, None] * mu).detach().cpu(), ld=ld.detach().cpu(), lo=(lo * tri).detach().cpu())
with torch.no_grad():
    SS = 32; th = draw(SS); m = None; tot = torch.zeros(K, SS, device=dev, dtype=torch.float64)
    for s in range(0, n, 500): l, m = losses(th, torch.arange(s, min(s + 500, n), device=dev)[:, None].expand(-1, SS), m); tot += l.double().sum(1)
    ex = (tot - truth) / L2; k_ = kl() / L2; J = ex.mean(1) + k_; se = ex.std(1) / math.sqrt(SS)
for nm, ii in (('random starts', range(8)), ('starts at the fit', range(8, 16))):
    q = min(ii, key=lambda i: J[i].item()); print(f'{body} life {life} rows {n} | {nm} | exact belief loses at most {J[q].item() + 3:.0f} +- {se[q].item():.0f} bits = loss of a draw {ex[q].mean().item():.0f} + KL {k_[q].item():.0f} + 3 | B {B[q].item():.0f} SA {SA[q].item():.1f} | all: ' + ' '.join('%.0f' % J[i].item() for i in ii))
print('%.0fs' % (time.time() - t0))
