"""Does a lived life ask few things of a net, where a made-up random world asks everything?  Diagnosis on saved rows; no act is chosen.

One tanh net (h=64) reads kept rows until settled (Gauss-Newton on the log posterior), then foretells one step ahead on the NEXT ten episodes.
  lived  : saved HalfCheetah rows, (state, act) -> (change of state, pay)
  mixed  : the same lived inputs, answers from a random net of the same size with the same noise
  random : Gaussian inputs, answers from that random net
Kept rows are plain random picks from the past, so the count needed is an upper limit on what a good choice would need.
  excess = miss on future rows less the miss after reading all PAST rows, as a share of the future answers' variance.
  asked K = directions of weight space (prior units) carrying 90% / 99% of what the future rows ask, at the all-rows net.
The noise is each output's leftover miss in the all-rows lived fit, so it includes whatever this small net cannot say.
Guesses before running: at 1,000 kept rows lived excess is under a fifth of random's; K(99%) lived < 200, random > 800, of 2,706;
mixed lies near lived (what is asked matters more than the law).
"""
import sys
import numpy as np
import torch

name, dev = sys.argv[1], torch.device("cuda")
torch.set_default_dtype(torch.float64)
HOME, PAST, h, KEEP = "/var/tmp/oab/lead", 40000, 64, (100, 300, 1000, 3000, 10000, 40000)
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
start, law = draw(), draw() + draw()
r = torch.full((o,), .1, device=dev)
for _ in range(3):
    t = settle(start, x_live[past], y_live[past], r, start, 25)
    r = (y_live[past] - parts(t, x_live[past])[2]).square().mean(0).clamp_min(1e-4)
print(f"{name}: returns ep 50-59 {np.mean(raw['ep_returns'][50:60]):.0f}, 60-69 {np.mean(raw['ep_returns'][60:70]):.0f}; "
      f"noise share, quartiles {np.percentile(r.cpu(), [25, 50, 75]).round(4)}", flush=True)
x_rand = torch.cat((rn(70000, k - 1), one), 1)
for world, x in (("lived", x_live), ("mixed", x_live), ("random", x_rand)):
    if world == "lived":
        y = y_live
    else:
        f = parts(law, x[past])[2]
        mean, sd = f.mean(0), f.std(0)
        y = torch.cat([parts(law, x[i:i + 10000])[2] for i in range(0, 70000, 10000)])
        y = (y - mean) / sd + r.sqrt() * rn(70000, o)
    xf, yf = x[future], y[future]
    var = yf.var(0)
    miss = []
    for M in KEEP:
        t = settle(start, x[past[:M]], y[past[:M]], r, start)
        miss.append(((yf - parts(t, xf)[2]).square().mean(0) / var).mean().item())
    Q = normal(t, xf, None, r, start, asked=True) / (prior.sqrt()[:, None] * prior.sqrt())
    ev = torch.linalg.eigvalsh(Q).flip(0).clamp_min(0)
    share = ev.cumsum(0) / ev.sum()
    K = [int((share < q).sum()) + 1 for q in (.9, .99, .999)]
    print(f"{world:6s} floor {miss[-1]:.4f}; excess at " + " ".join(f"{M}:{m - miss[-1]:.4f}" for M, m in zip(KEEP[:-1], miss))
          + f"; asked K 90/99/99.9%: {K} of {n1 + n2}", flush=True)
