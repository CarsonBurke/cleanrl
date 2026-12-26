"""How many episodes of a recorded life (1M steps, 1,000 episodes) meet an act that is new to an ellipsoid of d features, and how far off the memory is at the acts that aren't.
Only new acts are written, one after another. Good = the best-paid tenth of the episodes, with a memory that holds nothing else. Exact updates, nothing drawn but the features."""
import sys, numpy as np, torch
sys.path[:0] = ['.', 'benchmarks/whole_life_v1']
from loops import life
torch.manual_seed(1); torch.set_default_dtype(torch.float64)
L = life('tape'); n = len(L['s']) // 1000 * 1000
sense = lambda x: torch.from_numpy(np.c_[x[:, :1], np.sin(x[:, 1]), np.cos(x[:, 1]), x[:, 2:]].astype(np.float64))
s, z, a = sense(L['s'][:n]), sense(L['z'][:n]), torch.from_numpy(L['act'][:n].astype(np.float64)); pay = torch.from_numpy(L['pay'][:n])
sd = s.std(0); x = torch.cat([s / sd, a / a.std(0)], 1); x = x - x.mean(0)
y = torch.cat([(z - s), pay[:, None]], 1); ys = y.std(0); y = y / ys
ep = pay.reshape(-1, 1000).sum(1); print('episodes', len(ep), 'mean pay an episode', round(ep.mean().item()), 'best', round(ep.max().item()), 'pay per step spread', round(ys[-1].item(), 2))
good = torch.argsort(ep, descending=True)[:len(ep) // 10].sort().values
def feats(d):
    f = [torch.ones(n, 1), x / x.shape[1] ** .5]
    m = d - f[0].shape[1] - x.shape[1]
    if m > 0:
        w = torch.randn(x.shape[1], m) / (x.shape[1] ** .5); f.append((x @ w + 2 * np.pi * torch.rand(m)).cos() * (2 / m) ** .5)
    f = torch.cat(f, 1); return f / f.square().sum(1).mean() ** .5
def bound(d, rho, u):
    m = float(d)
    for _ in range(200): m = d * np.log1p(m * rho / d) / np.log1p(u)
    return m
def walk(f, eps, lam, u):
    d = f.shape[1]; P = torch.eye(d) / lam; S = torch.zeros(d, y.shape[1]); trips = writes = 0; err = torch.zeros(y.shape[1]); known = 0; late = 0
    for j, e in enumerate(eps.tolist()):
        F, Y = f[e * 1000:e * 1000 + 1000], y[e * 1000:e * 1000 + 1000]; i = 0; hit = False
        w = ((F @ P) * F).sum(1)
        while True:
            k = torch.nonzero(w[i:] > u); b = i + int(k[0]) if len(k) else 1000
            if b > i: err += (F[i:b] @ (P @ S) - Y[i:b]).square().sum(0); known += b - i
            if b == 1000: break
            hit = True; writes += 1; v = P @ F[b]; g = F @ v; c = 1 + w[b].item()
            S += F[b][:, None] * Y[b]; P = P - v[:, None] * v / c; w = w - g.square() / c; i = b + 1
            if i == 1000: break
        trips += hit; late += hit and j >= len(eps) // 2
    e = (err / max(known, 1)).sqrt()
    return trips, late, writes, e[:-1].square().mean().sqrt().item(), e[-1].item()
even = torch.arange(5, len(ep), 10)
print('good episodes: median number', int(good.median()), 'first', int(good.min()), '; pay', round(ep[good].mean().item()), 'evenly spaced 100 pay', round(ep[even].mean().item()))
for d in (25, 100, 500):
    f = feats(d); top = f.square().sum(1).max().item()
    for rho, u in ((1e4, 1.), (1e2, .1)):
        A = walk(f, even, top / rho, u); G = walk(f, good, top / rho, u)
        print(f'{d:4d} {rho:6.0f} {u:4.1f} | 100 evenly spaced: trips {A[0]} (2nd half {A[1]}) writes {A[2]} err {A[3]:.2f} {A[4]:.2f} | best 100: {G[0]} ({G[1]}) {G[2]} {G[3]:.2f} {G[4]:.2f}', flush=True)
    F = f[even[:, None] * 1000 + torch.arange(1000)].reshape(-1, d); q = torch.linalg.eigvalsh(F.T @ F / len(F)).flip(0); t = q.sum() - q.cumsum(0)
    print('   directions, evenly spaced 100', [int((t > c).sum()) + 1 for c in (1e-1, 1e-2, 1e-3)])
    h = n // 2; lam = top / 1e4; P = torch.linalg.inv(f[:h].T @ f[:h] + lam * torch.eye(d)); B = P @ (f[:h].T @ y[:h])
    r = (f[h:] @ B - y[h:]).square(); e = r.mean(0).sqrt(); print(f'   all acts of the first half written, error in the second: change {e[:-1].square().mean().sqrt():.2f} pay {e[-1]:.2f}', flush=True)
