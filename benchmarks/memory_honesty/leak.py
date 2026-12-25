"""Does a leak repair the step memory? S with evidence that halves every h episodes, each h shown, best chosen in hindsight. See RESULTS.md.

usage (repo root): python benchmarks/memory_honesty/leak.py OUT.json DATA
"""

import json
import math
import sys

import torch

sys.path.insert(0, "benchmarks/memory_honesty")
import writes  # noqa: E402
from cause import episode_sums  # noqa: E402
from data import DEVICE, prepared  # noqa: E402


def leaking(x, y, ep, lam, half, block=10):
    E, d, o = int(ep[-1]) + 1, x.shape[1], y.shape[1]
    first = torch.searchsorted(ep, torch.arange(E + 1, device=DEVICE)).tolist()
    n = episode_sums(torch.ones(len(y), 1, device=DEVICE).double(), ep, E)
    eye = torch.eye(d, device=DEVICE).double()
    G, c, past, out = 0 * eye, torch.zeros(d, o, device=DEVICE).double(), [], ([], [], [])
    fade = 2 ** (-torch.arange(block - 1, -1, -1, device=DEVICE).double() / half)
    for b in range(0, E - block + 1, block):
        at = slice(first[b], first[b + block])
        X, Y, e = x[at], y[at], ep[at] - b
        R = torch.linalg.cholesky(G + lam * eye)
        r = Y - X @ torch.cholesky_solve(c, R)
        count = n[b : b + block]
        mean, bar = episode_sums(r, e, block) / count, episode_sums(X, e, block) / count
        cover = bar @ torch.cholesky_solve(bar.T, R)
        q = torch.linalg.solve_triangular(R, X.T, upper=False).square().sum(0)[:, None]
        if past:
            level = torch.stack(past[-writes.RECENT // block :]).mean(0)
            for k, v in enumerate((mean, level * (1 / count + cover.diagonal()[:, None]), level * ((1 / count).mean() / block + cover.mean()))):
                out[k].append(v)
        past.append((r.square() / (1 + q)).mean(0))
        w = fade[e][:, None]
        G, c = G * 2 ** (-block / half) + X.T @ (w * X), c * 2 ** (-block / half) + X.T @ (w * Y)
    return tuple(torch.stack(p) for p in out)


if __name__ == "__main__":
    out, name = sys.argv[1], sys.argv[2]
    s, x, y, ep, lam, *_ = prepared(name)
    E = int(ep[-1]) + 1
    base = writes.held(episode_sums(y, ep, E) / episode_sums(torch.ones(len(y), 1, device=DEVICE).double(), ep, E), 10)
    blocks, results = E // 10 - max(E // 10, 20) // 10, {}
    for half in (1, 3, 10, 30, 100, 300, math.inf):
        r = results[str(half)] = writes.score(leaking(x, y, ep, lam, half), blocks, base)
        print(name, f"h {half}", " | ".join(f"{k}: in 1 {v['one']:.2f} in 2 {v['two']:.2f} size {v['size']:8.2f} error {v['ratio']:.4f} loss {v['nll']:8.3f}" for k, v in r.items()), flush=True)
    json.dump(results, open(out, "w"))
