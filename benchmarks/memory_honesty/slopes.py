"""Two relations of outcome and state: inside an episode, and between episodes. Each readout is asked for both. See RESULTS.md, second round.

usage (repo root): python benchmarks/memory_honesty/slopes.py OUT.json
"""

import json
import sys

import torch

sys.path.insert(0, "benchmarks/memory_honesty")
from cause import episode_sums, planted  # noqa: E402
from data import DEVICE, GRID, prepared  # noqa: E402


def slopes(x, y, ep, lam, block=10):
    """Mean square error on episode means (level given by the past) and on inner differences, over the variance of each."""
    E, d = int(ep[-1]) + 1, x.shape[1]
    count = episode_sums(torch.ones(len(y), 1, device=DEVICE).double(), ep, E)
    bar, top = episode_sums(x, ep, E) / count, episode_sums(y, ep, E) / count
    dx, dy = x - bar[ep], y - top[ep]
    first = torch.searchsorted(ep, torch.arange(E + 1, device=DEVICE)).tolist()
    eye = torch.eye(d, device=DEVICE).double()
    rows = []
    for b in range(E // 10, E - block + 1, block):
        i, now = first[b], slice(first[b], first[b + block])
        mx, my = bar[:b].mean(0), top[:b].mean(0)
        inner = torch.linalg.solve(dx[:i].T @ dx[:i] + lam * eye, dx[:i].T @ dy[:i])
        cx, cy = bar[:b] - mx, top[:b] - my
        # precision of the prior by leave-one-out error on the past episode means
        e, U = torch.linalg.eigh(cx.T @ cx)
        p, t = cx @ U, U.T @ (cx.T @ cy)
        loo = [(((cy - p @ (t / (e + g)[:, None])) / (1 - (p.square() / (e + g)).sum(1))[:, None]).square().mean(), g) for g in GRID if g >= 1e-5]
        between = U @ (t / (e + min(loo, key=lambda v: v[0])[1])[:, None])
        both = torch.linalg.solve((x[:i] - mx).T @ (x[:i] - mx) + lam * eye, (x[:i] - mx).T @ (y[:i] - my))
        errors = []
        for W in (inner, both, between):
            errors += [(top[b : b + block] - my - (bar[b : b + block] - mx) @ W).square().mean(0), (dy[now] - dx[now] @ W).square().mean(0)]
        rows.append(torch.stack(errors + [(top[b : b + block] - my).square().mean(0), dy[now].square().mean(0)]))
    m = torch.stack(rows).mean(0)
    return {n: dict(means=float((m[2 * i] / m[6]).log().mean().exp()), inside=float((m[2 * i + 1] / m[7]).log().mean().exp())) for i, n in enumerate(("inside", "steps", "means"))}


if __name__ == "__main__":
    results = {}
    for name in ("pay_1", "pay_5", "ahead", "pay_50", "one", "v7", "v8", "relived"):
        s, x, y, ep, lam, width, start = prepared(name)
        results[name] = slopes(x, y, ep, lam)
        print(name, {k: {a: round(b, 4) for a, b in v.items()} for k, v in results[name].items()}, flush=True)
        if name == "ahead":
            for label, y in planted(s, x, ep, lam, width, start).items():
                results[label] = slopes(x, y, ep, lam)
                print("planted", label, {k: {a: round(b, 4) for a, b in v.items()} for k, v in results[label].items()}, flush=True)
    json.dump(results, open(sys.argv[1], "w"))
