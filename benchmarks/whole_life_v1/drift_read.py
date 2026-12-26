"""Worth read by a state that drifts back to birth, against fading old rows. See DRIFT.md. usage (repo root): python benchmarks/whole_life_v1/drift_read.py [walk]"""

import sys

import numpy as np
import torch
from memory_write import claim_noise
from principle_writes import BLOCKS, D, LIFE, T, dev, stream

NOISE, HALVES = 1e-3, (1, 3, 10, 30, 100, None)
pay = torch.from_numpy(np.load(LIFE)["pay"][:500_000].copy()).to(dev).double().view(-1, T, 1)
togo, left = pay.flip(1).cumsum(1).flip(1)[:, :700], torch.arange(T, T - 700, -1, device=dev)[:, None].double()
k = stream()[0]
d = torch.cat([k[:, :-1] - k[:, 1:], torch.ones_like(pay[:, :-1])], 2)
solved = torch.cholesky_solve(torch.cat([d, pay[:, :-1]], 2), torch.linalg.cholesky(claim_noise(T - 1, 1.0, pay)))
G, g, rr = d.mT @ solved[..., :-1], d.mT @ solved[..., -1:], (pay[:, :-1].mT @ solved[..., -1:])[:, 0, 0]
G = (G + G.mT) / 2
eye = torch.eye(D + 1, device=dev, dtype=torch.float64)


def inv(x):
    return torch.cholesky_inverse(torch.linalg.cholesky(x))


def logdet(x):
    return 2 * torch.linalg.cholesky(x).diagonal(dim1=-2, dim2=-1).log().sum(-1)


def live(keep, rows=None, walk=False):
    """keep: variants, directions; what is left of the learnt after an episode. rows: fade the rows instead. walk: only the doubt grows."""
    M = torch.zeros(len(keep), D + 1, 1, device=dev, dtype=torch.float64)
    L = NOISE * eye.expand(len(keep), -1, -1)  # precision times noise
    said, quad, det = [], [], []
    for e in range(len(k)):
        rest = k[e] @ M[:, :D]
        said.append(rest[:, :700] - rest[:, -1:] + M[:, D:] * left)
        miss = g[e] - G[e] @ M
        new = L + G[e]
        P = inv(new)
        step = P @ miss
        quad.append(rr[e] - 2 * (M.mT @ g[e])[:, 0, 0] + (M.mT @ G[e] @ M)[:, 0, 0] - (miss.mT @ step)[:, 0, 0])
        det.append(logdet(new) - logdet(L))
        M = M + step
        if rows is None:
            back = P * NOISE if walk else keep[..., None] * (P * NOISE) * keep[:, None]
            back = back + torch.diag_embed(1 - keep**2)
            M = M if walk else keep[..., None] * M
            L = NOISE * inv((back + back.mT) / 2)
        else:  # precision and evidence fade towards birth
            fade = keep[..., None]
            b = fade * (new @ M)
            L = fade * new + (1 - fade) * NOISE * eye
            M = inv(L) @ b
    return torch.stack(said, 1), torch.stack(quad, 1), torch.stack(det, 1)


def show(name, said, quad, det):
    line = f"{name:44}"
    for lo, hi in BLOCKS.values():
        t, x = togo[lo:hi], togo[lo:hi] - said[lo:hi]
        line += f" | {x.square().mean() / t.var():7.3f} ({(x - x.mean(1, keepdim=True)).square().mean() / (t - t.mean(1, keepdim=True)).square().mean():.4f})"
    for lo, hi in ((0, 200), (200, 500)):
        n = (hi - lo) * (T - 1)
        line += f" | {(-0.5 * n * (quad[lo:hi].sum() / n).log() - 0.5 * det[lo:hi].sum()).item():10.0f}"
    print(line, flush=True)


pace = lambda h: 0.5 ** (1 / h) if h else 1.0  # noqa: E731
print("unexplained share of the pay to the episode's end (level off) in", *BLOCKS, "| log chance of the pay seen, 0-200k, 200-500k")
before = pay.mean(1).roll(1, 0)[:, None] * left
show("steps left x pay of the episode before", before, quad=torch.ones(500, device=dev), det=torch.zeros(500, device=dev))
for h in (3, None):
    out = live(torch.full((1, D + 1), pace(h), device=dev, dtype=torch.float64), rows=True)
    show(f"old rows fade, half-life {h}", *(x[0] for x in out))
walk = sys.argv[1:] == ["walk"]
pairs = [(p, r) for p in ((100, 300) if walk else HALVES) for r in ((10**3, 10**4, 10**5, 10**6, 10**7, 10**8) if walk else HALVES)]
for i in range(0, len(pairs), 12):
    some = pairs[i : i + 12]
    keep = torch.ones(len(some), D + 1, device=dev, dtype=torch.float64)
    for j, (p, r) in enumerate(some):
        keep[j, :D], keep[j, D] = pace(p), pace(r)
    out = live(keep, walk=walk)
    for j, (p, r) in enumerate(some):
        show(f"{'doubt grows' if walk else 'back to birth'}, places {p}, per act left {r}", *(x[j] for x in out))
