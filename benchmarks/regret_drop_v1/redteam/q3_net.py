"""One long life, every situation seen once, in groups of 16.  A small network writes each outcome into a running belief vector and
reads predictions from it; w, offset spread and noise are hidden.  Only the training target differs.  3 learning rates x 3 seeds per job.
Printed: excess error over the exact posterior mean / that of always predicting 0."""
import sys, time
import numpy as np, torch
torch.set_num_threads(1)
target, when, init, sig = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 12000
T, d, B, h, lrs, seeds = 10, 3, 16, 48, (3e-4, 1e-3, 3e-3), 3; M = len(lrs) * seeds; tau = 1.0
g = torch.Generator().manual_seed(1); rn = lambda *s: torch.randn(*s, generator=g)
w = torch.tensor([.6, -.64, .48]); lr = torch.tensor(lrs).repeat_interleave(seeds).view(M, 1, 1)
pairs = [(t, j) for t in range(T) for j in range(t, T) if when == "now" or j == T - 1]; tt, jj = torch.tensor(pairs).T; own = tt == jj; W = 1 / torch.bincount(tt)[tt].float()
def layer(i, o): return [(rn(M, i, o) / i**.5).requires_grad_(), torch.zeros(M, 1, o, requires_grad=True)]
P = layer(d + 1, h) + layer(h, h) + layer(h + d + 2, h) + layer(h, h) + layer(h, 1) + [torch.zeros(M, 1, T, requires_grad=True)]
cnt = torch.arange(T + 1).float()


def world(N, w=w, tau=tau, sig=sig): x = rn(N, T, d); return x, x @ w + tau * rn(N, 1) + sig * rn(N, T)
def write(x, r):
    N = len(x); z = torch.cat([x, r[..., None]], -1).view(1, N * T, d + 1).expand(M, -1, -1)
    z = torch.baddbmm(P[1], z, P[0]).tanh(); z = torch.baddbmm(P[3], z, P[2]).view(M, N, T, h).cumsum(2); return torch.cat([torch.zeros(M, N, 1, h), z], 2)
def read(state, t, q):                                   # state [M,N,K,h], t [K], q [N,K,d]
    N, K = q.shape[:2]; c = t.float()[:, None]; f = torch.cat([state / (c + 4), torch.cat([q, (1 / (c + 4)).expand(N, K, 1), (c / T).expand(N, K, 1)], -1).expand(M, -1, -1, -1)], -1).view(M, N * K, -1)
    f = torch.baddbmm(P[5], f, P[4]).tanh(); f = torch.baddbmm(P[7], f, P[6]).tanh(); return torch.baddbmm(P[9], f, P[8]).view(M, N, K)


def loss(x, r, target):
    s = write(x, r); q = x[:, jj]; f = read(s[:, :, tt], tt, q); y = r[:, jj].expand(M, -1, -1); L = T if when == "now" else T - 1
    if target == "raw": return ((f - y)[..., own]**2).mean((1, 2)).sum() if when == "now" else ((f - y)**2).mean((1, 2)).sum()
    if target == "loglik": e = f[..., own] - y[..., own]; return (e**2 * torch.exp(-P[10]) + P[10]).mean((1, 2)).sum() if when == "now" else None
    if target == "later": return ((f - y)**2 * W).sum(2).mean(1).sum() / T
    with torch.no_grad():
        if target == "chained": n1 = torch.minimum(tt + 1, torch.tensor(T)); tgt = torch.where(own if when == "now" else tt == T - 1, y, read(s[:, :, n1], n1, q))
        else:                                              # final<lambda>: (1-lambda) final self's belief + lambda raw
            l = float(target[5:]); tl = torch.full_like(tt, L); tgt = (1 - l) * read(s[:, :, tl], tl, q) + l * y
            if when == "end": tgt = torch.where(tt == T - 1, y, tgt)
    return ((f - tgt)**2 * W).sum(2).mean(1).sum() / T


gt = torch.Generator().manual_seed(99); xe = torch.randn(1500, T, d, generator=gt); re = xe @ w + tau * torch.randn(1500, 1, generator=gt) + sig * torch.randn(1500, T, generator=gt); qe = torch.randn(1500, T, d, generator=gt)
resid = torch.cat([torch.zeros(1500, 1), (re - xe @ w).cumsum(1)], 1)[:, :T]; ex = qe @ w + resid / (cnt[:T] + sig**2 / tau**2); base = (ex**2).mean()
@torch.no_grad()
def score(): return ((read(write(xe, re)[:, :, :T], torch.arange(T), qe) - ex)**2).mean((1, 2)) / base


def train(steps, lr, draw, target, report):
    m, v = [torch.zeros_like(p) for p in P], [torch.zeros_like(p) for p in P]; marks = set(np.unique(np.geomspace(4, steps, 26).astype(int))); t0 = time.time()
    if report: print("init excess", np.round(score().view(len(lrs), seeds).mean(1).tolist(), 3))
    for i in range(1, steps + 1):
        G = torch.autograd.grad(loss(*draw(B), target), P, allow_unused=True)
        with torch.no_grad():
            for p, gr, a, b in zip(P, G, m, v):
                if gr is None: continue
                a.lerp_(gr, .1); b.lerp_(gr * gr, .001); p -= lr * (a / (1 - .9**i)) / ((b / (1 - .999**i)).sqrt() + 1e-8)
        if report and i in marks:
            s = score().view(len(lrs), seeds); print(f"CURVE {i*B} " + " ".join(f"{a:.4f}" for a in s.flatten().tolist()), flush=True)
    if report: print(f"{time.time()-t0:.0f}s")


if init == "wrong": train(1500, torch.full_like(lr, 3e-3), lambda B: world(B, -2 * w, 3., .3), "later", False)
train(STEPS, lr, world, target, True)
