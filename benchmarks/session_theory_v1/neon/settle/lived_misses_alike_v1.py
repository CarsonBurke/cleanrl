"""Are leftover lived misses independent, as a belief that counts rows takes them to be?  Next ten episodes, net settled on 20,000 past rows.

Correlation of a row's miss with that of the row 1, 2, 5, 20 steps later (same episode), with that of its nearest other row lived at least
50 steps apart, and with a random row's (the zero line).  Independent chance gives 0 everywhere.  Guess: above .3 at 1 step and for the nearest.
"""
import sys
import numpy as np
import torch

name, dev = sys.argv[1], torch.device("cuda")
torch.set_default_dtype(torch.float64)
HOME, PAST, h = "/var/tmp/oab/lead", 20000, int(sys.argv[2])
gen = torch.Generator(dev).manual_seed(1)
rn = lambda *s: torch.randn(*s, generator=gen, device=dev)
raw = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
S, A, R, Sn = (raw[k][:70000].double().to(dev) for k in ("S", "A", "R", "Sn"))
norm = lambda z: (z - z[:60000].mean(0)) / z[:60000].std(0).clamp_min(1e-8)
one = torch.ones(70000, 1, device=dev)
x_live = torch.cat((norm(torch.cat((S, A), 1)), one), 1)
y_live = norm(torch.cat((Sn - S, R[:, None]), 1))
past, future = torch.randperm(60000, generator=gen, device=dev)[:PAST], torch.arange(60000, 70000, device=dev)
k, o = x_live.shape[1], y_live.shape[1]
n1, n2, v1, v2 = h * k, (h + 1) * o, 1.5 ** 2 / k, 1 / h
prior = torch.cat((torch.full((n1,), 1 / v1, device=dev), torch.full((n2,), 1 / v2, device=dev)))
split = lambda t: (t[:n1].view(h, k), t[n1:].view(o, h + 1))


def parts(t, x):
    W, V = split(t)
    a = torch.tanh(x @ W.T)
    F = ((1 - a * a)[:, :, None] * x[:, None]).flatten(1)
    b = torch.cat((a, torch.ones(len(a), 1, device=dev)), 1)
    return F, b, b @ V.T, V


def normal(t, x, y, r, t0, asked=False):
    H, g = torch.zeros(n1 + n2, n1 + n2, device=dev), torch.zeros(n1 + n2, device=dev)
    for i in range(0, len(x), 10000):
        F, b, p, V = parts(t, x[i:i + 10000])
        U = V[:, :h]
        C = (U / r[:, None]).T @ U
        H[:n1, :n1] += F.T @ F * C.repeat_interleave(k, 0).repeat_interleave(k, 1)
        Fb = F.T @ b
        cross = (Fb[:, None] * (U / r[:, None]).T.repeat_interleave(k, 0)[:, :, None]).flatten(1)
        H[:n1, n1:] += cross
        H[n1:, :n1] += cross.T
        H[n1:, n1:] += torch.kron(torch.diag(1 / r), b.T @ b)
        if not asked:
            e = (y[i:i + 10000] - p) / r
            g[:n1] += (F * (e @ U).repeat_interleave(k, 1)).sum(0)
            g[n1:] += (e.T @ b).flatten()
    if asked:
        return H / len(x)
    H.diagonal().add_(prior)
    return H, g - prior * (t - t0)


def loss(t, x, y, r, t0):
    W, V = split(t)
    a = torch.tanh(x @ W.T)
    return .5 * ((y - a @ V[:, :h].T - V[:, h]).square() / r).sum() + .5 * (prior * (t - t0).square()).sum()


def settle(t, x, y, r, t0, most=60):
    lam, L = 1e-2, loss(t, x, y, r, t0)
    for _ in range(most):
        H, g = normal(t, x, y, r, t0)
        while True:
            c = t + torch.linalg.solve(H + lam * torch.diag(H.diagonal()), g)
            Lc = loss(c, x, y, r, t0)
            if Lc < L or lam > 1e8:
                break
            lam *= 5
        gain, t, L, lam = L - Lc, c, Lc, lam / 5
        if gain < 1e-5 * L:
            break
    return t


draw = lambda: torch.cat((rn(n1) * v1 ** .5, rn(n2) * v2 ** .5)) * .5 ** .5
start = draw()
r, t = torch.full((o,), .1, device=dev), start
for _ in range(3):
    t = settle(t, x_live[past], y_live[past], r, start, 20)
    r = (y_live[past] - parts(t, x_live[past])[2]).square().mean(0).clamp_min(1e-6)
yf = y_live[future]
miss = (yf - parts(t, x_live[future])[2]).square().mean(0) / yf.var(0)
print(f"{name} width {h}: rows read {r.mean():.5f} (median output {r.median():.5f}); next episodes {miss.mean():.5f} (median output {miss.median():.5f})")
e = y_live[future] - parts(t, x_live[future])[2]
x = x_live[future]
e = (e - e.mean(0)) / e.std(0)
ep = torch.arange(10000, device=dev) // 1000
for lag in (1, 2, 5, 20):
    ok = ep[lag:] == ep[:-lag]
    print(f"{lag} steps later: median output {(e[lag:] * e[:-lag])[ok].mean(0).median():.3f}")
when = torch.arange(10000, device=dev)
d = torch.cdist(x, x).masked_fill_((when[:, None] - when).abs() < 50, 1e9)
near, j = d.min(1)
c = e * e[j]
for q, lo in ((.1, "closest tenth"), (1., "all")):
    m = near <= near.quantile(q)
    print(f"nearest other row, {lo}: median output {(c[m].mean(0) / (e[m].std(0) * e[j[m]].std(0))).median():.3f}, distance {near[m].median():.2f}")
print(f"random row: {(e * e[torch.randperm(10000, device=dev)]).mean(0).median():.3f}")
