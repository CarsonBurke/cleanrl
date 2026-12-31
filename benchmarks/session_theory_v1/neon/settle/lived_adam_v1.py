"""Same net and rows as lived_structure_v1: Adam sees episodes 0-59 once, one row at a time in the order lived, then foretells episodes 60-69.

Adam's two extra numbers a weight would hold about 132 whole experiences (5,412 numbers / 41), so set it against 100-300 kept rows there.
Five step sizes, best shown afterwards (which favours Adam).  Score: miss as a share of the future answers' variance, mean over 5 looks in the
last 4,000 rows.  Guess: best Adam on lived rows .03-.06, better than ~132 kept rows (60%).
"""
import numpy as np
import torch

dev, HOME, h, LR = torch.device("cuda"), "/var/tmp/oab/lead", 64, (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
names = open(f"{HOME}/lives_nat.txt").read().split()
torch.manual_seed(1)
norm = lambda z: (z - z[:60000].mean(0)) / z[:60000].std(0).clamp_min(1e-8)
X, Y = [], []
for n in names:
    q = torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
    S, A, R, Sn = (q[c][:70000].double().to(dev) for c in ("S", "A", "R", "Sn"))
    X.append(norm(torch.cat((S, A), 1)).float()), Y.append(norm(torch.cat((Sn - S, R[:, None]), 1)).float())
k, o, v1, v2 = 24, 18, 1.5 ** 2 / 24, 1 / h
Wt, Vt = torch.randn(h, k, device=dev) * v1 ** .5, torch.randn(o, h + 1, device=dev) * v2 ** .5
one = torch.ones(70000, 1, device=dev)
for j in range(len(names)):  # the random world, noise at .4% of the answers' variance as in the median lived output
    x = torch.randn(70000, 23, device=dev)
    f = torch.tanh(torch.cat((x, one), 1) @ Wt.T) @ Vt[:, :h].T + Vt[:, h]
    X.append(x), Y.append((f - f.mean(0)) / f.std(0) + .004 ** .5 * torch.randn_like(f))
X = torch.cat((torch.stack(X), one.expand(2 * len(names), -1, -1)), 2)
Y = torch.stack(Y)
G, L = len(X), len(LR)
W = (torch.randn(h, k, device=dev) * (v1 / 2) ** .5).expand(G, L, h, k).clone()
V = (torch.randn(o, h + 1, device=dev) * (v2 / 2) ** .5).expand(G, L, o, h + 1).clone()
lr = torch.tensor(LR, device=dev).view(1, L, 1, 1)
P, M1, M2 = [W, V], [torch.zeros_like(W), torch.zeros_like(V)], [torch.zeros_like(W), torch.zeros_like(V)]
future, looks = slice(60000, 70000), []


def step(W, V, m1, m2, s1, s2, x, y, c1, c2):
    a = torch.tanh((W * x[:, None, None]).sum(-1))
    b = torch.cat((a, torch.ones_like(a[..., :1])), -1)
    e = (V @ b[..., None])[..., 0] - y[:, None]
    gV = e[..., None] * b[..., None, :]
    gW = ((V[..., :h].mT @ e[..., None])[..., 0] * (1 - a * a))[..., None] * x[:, None, None]
    m1, m2 = m1 + .1 * (gW - m1), m2 + .1 * (gV - m2)
    s1, s2 = s1 + .001 * (gW * gW - s1), s2 + .001 * (gV * gV - s2)
    W = W - lr * (m1 / c1) / ((s1 / c2).sqrt() + 1e-8)
    V = V - lr * (m2 / c1) / ((s2 / c2).sqrt() + 1e-8)
    return W, V, m1, m2, s1, s2


state = (P[0], P[1], M1[0], M1[1], M2[0], M2[1])
fast = torch.compile(step)
with torch.no_grad():
    for i in range(60000):
        c = torch.tensor((1 - .9 ** (i + 1), 1 - .999 ** (i + 1)), dtype=torch.float32).to(dev, non_blocking=True)
        state = fast(*state, X[:, i], Y[:, i], c[0], c[1])
        if i + 1 >= 56000 and (i + 1) % 1000 == 0:
            a = torch.tanh(X[:, None, future] @ state[0].mT)
            p = a @ state[1][..., :h].mT + state[1][..., h][:, :, None]
            looks.append(((Y[:, None, future] - p).square().mean(2) / Y[:, None, future].var(2)).mean(-1).cpu().numpy())
        if i == 5000:
            print("5,000 rows in", flush=True)
m = np.mean(looks, 0)
for g in range(G):
    print(("lived " if g < len(names) else "random"), g % len(names), " ".join(f"{q}:{z:.4f}" for q, z in zip(LR, m[g])), f"best {m[g].min():.4f}")
