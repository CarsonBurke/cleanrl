"""Splits the mean square error of whole episodes into what the memory claims, errors that go together within an episode, and errors that last. See RESULTS.md.

usage (repo root): python benchmarks/memory_honesty/cause.py OUT.json DATA|planted [BLOCK]
"""

import json
import sys

import numpy as np
import torch

sys.path.insert(0, "benchmarks/memory_honesty")
from data import DEVICE, prepared, random_features  # noqa: E402


def episode_sums(v, ep, E):
    return torch.zeros(E, *v.shape[1:], device=DEVICE).double().index_add_(0, ep, v)


def split(x, y, ep, lam, block):
    """Per block and outcome: total, white, known, new, old, lasting. The memory is written every row and held fixed for ``block`` episodes."""
    E, d, o = int(ep[-1]) + 1, x.shape[1], y.shape[1]
    n = episode_sums(torch.ones(len(y), 1, device=DEVICE).double(), ep, E)
    first = torch.searchsorted(ep, torch.arange(E + 1, device=DEVICE)).tolist()
    L, c = lam * torch.eye(d, device=DEVICE).double(), torch.zeros(d, o, device=DEVICE).double()
    scores, rows, noise = [], [], None
    for b in range(0, E - block + 1, block):
        at = slice(first[b], first[b + block])
        X, Y, e = x[at], y[at], ep[at] - b
        R = torch.linalg.cholesky(L)
        r = Y - X @ torch.cholesky_solve(c, R)
        count = n[b : b + block]
        mean, bar = episode_sums(r, e, block) / count, episode_sums(X, e, block) / count
        near = (e[1:] == e[:-1])[:, None]
        white = ((r[1:] - r[:-1]).square() * near).sum(0) / 2 / near.sum()
        if noise is not None:
            pairs = block * (block - 1)
            off = lambda K: (K.sum() - K.diagonal().sum()) / pairs  # noqa: E731
            a = torch.cholesky_solve(bar.T, R)  # d x block
            total = mean.square().mean(0)
            both = (mean.sum(0).square() - mean.square().sum(0)) / pairs
            known = noise * off(bar @ a)
            S = torch.cat(scores)  # past episodes x d x o
            t = torch.einsum("edo,db->ebo", S, a)
            t = (t.sum(1).square() - t.square().sum(1)).sum(0) / pairs
            whole = t + noise * lam * off(a.T @ a)
            w = white * (1 / count).mean()
            rows.append(torch.stack([total, w, known, total - both - w, whole - known, both - whole]))
        off_mean = r - r.mean(0)
        scores.append(episode_sums(X[:, :, None] * off_mean[:, None], e, block) * (block / (block - 1)) ** 0.5)
        noise = white if noise is None else 0.8 * noise + 0.2 * white
        L, c = L + X.T @ X, c + X.T @ Y
    return torch.stack(rows)  # blocks x 6 x outcomes


NAMES = ["total", "white", "known doubt", "together, new", "together, old", "lasting"]


def show(label, rows, out):
    """Shares of the mean square, mean over outcomes of the ratio; whole life and thirds."""
    k = len(rows)
    out[label] = {}
    for part, sel in dict(all=slice(k // 10, k), first=slice(k // 10, k // 3), middle=slice(k // 3, 2 * k // 3), last=slice(2 * k // 3, k)).items():
        m = rows[sel].mean(0)
        share = (m / m[0]).mean(1)
        excess = m[3:].sum(0) / m[0]
        lasting = (m[5] / m[3:].sum(0))
        out[label][part] = dict(zip(NAMES, share.tolist())) | dict(excess=float(excess.mean()), lasting_of_excess=float((m[5] / m[0]).mean() / excess.mean()), per_outcome=lasting.tolist(), pay=(m[:, 0] / m[0, 0]).tolist())
        if part in ("all", "last"):
            print(f"{label:28s} {part:4s} | " + " | ".join(f"{n} {float(v):6.3f}" for n, v in list(zip(NAMES, share))[1:]) + f" | excess {float(excess.mean()):.3f}, lasting share {float((m[5] / m[0]).mean() / excess.mean()):.2f}", flush=True)


def planted(s, x, ep, lam, width, start):
    """Outcomes with known causes on real states, noise of one window 1."""
    g = torch.Generator(device=DEVICE).manual_seed(3)
    draw = lambda *k: torch.randn(*k, generator=g, device=DEVICE).double()  # noqa: E731
    E, d, m = int(ep[-1]) + 1, x.shape[1], 8
    line = x @ draw(d, m) / lam**0.5
    white = lambda: draw(len(x), m)  # noqa: E731
    out = {"plain": line + white(), "together, one draw": line + white() + 0.3**0.5 * draw(E, m)[ep]}
    slow, v = torch.zeros(len(x), m, device=DEVICE).double(), draw(1, m)[0]
    keep, fresh = float(np.exp(-0.1)), draw(len(x), m)
    v = fresh[0]
    decay = keep ** torch.arange(50, device=DEVICE).double()
    kernel = torch.tril(keep ** (torch.arange(50, device=DEVICE)[:, None] - torch.arange(50, device=DEVICE)[None]).abs().double())
    kernel[:, 1:] *= (1 - keep**2) ** 0.5
    slow = torch.einsum("st,eto->eso", kernel, fresh.view(E, 50, m)).reshape(-1, m)  # stationary within an episode, length 10 windows
    del decay
    out["together, length 10"] = line + white() + 0.3**0.5 * slow
    other = random_features(s, 1024, width / 2, start, seed=5)
    out["misfit"] = other @ draw(1025, m) / lam**0.5 + white()
    path, rho = [draw(d, m)], 2 ** (-1 / 100)
    for _ in range(E - 1):
        path.append(rho * path[-1] + (1 - rho**2) ** 0.5 * draw(d, m))
    moving = torch.stack([x[ep == e] @ path[e] for e in range(E)]).reshape(-1, m) / lam**0.5
    out["moving"] = moving + white()
    middle = episode_sums(x, ep, E) / 50
    out["context"] = line + (middle - middle.mean(0))[ep] @ draw(d, m) / lam**0.5 + white()
    return out


if __name__ == "__main__":
    out, name, block = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10
    s, x, y, ep, lam, width, start = prepared("ahead" if name == "planted" else name)
    print(name, "episodes", int(ep[-1]) + 1, "rows", len(x), "lambda", lam, "bandwidth", width, flush=True)
    results = {}
    if name == "planted":
        for label, y in planted(s, x, ep, lam, width, start).items():
            show(label, split(x, y, ep, lam, block), results)
    else:
        show(name, split(x, y, ep, lam, block), results)
    json.dump(results, open(out, "w"))
