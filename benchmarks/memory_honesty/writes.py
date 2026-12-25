"""Forecasts of whole episodes with widths, from memories written in different ways. Everything that is chosen is chosen from the past. See RESULTS.md.

usage (repo root): python benchmarks/memory_honesty/writes.py OUT.json DATA [BLOCK]
"""

import json
import math
import sys

import torch

sys.path.insert(0, "benchmarks/memory_honesty")
from cause import episode_sums, planted  # noqa: E402
from data import DEVICE, prepared  # noqa: E402

RECENT = 100  # episodes that a noise level is read from
SIZES = [10.0**i for i in range(6)]
HALVES = [3, 10, 30, 100, 300, 1000, math.inf]


def by_step(x, y, ep, lam, block):
    """S, F, R: {name: (errors, variances of single episodes, variances of block means)}, blocks x episodes x outcomes."""
    E, d, o = int(ep[-1]) + 1, x.shape[1], y.shape[1]
    first = torch.searchsorted(ep, torch.arange(E + 1, device=DEVICE)).tolist()
    n = episode_sums(torch.ones(len(y), 1, device=DEVICE).double(), ep, E)
    L, c = lam * torch.eye(d, device=DEVICE).double(), torch.zeros(d, o, device=DEVICE).double()
    keep = RECENT // block if block < RECENT else 1
    past = {k: [] for k in ("window", "extra", "claim", "between")}
    scores, out = [], {k: ([], [], []) for k in "SFR"}
    for b in range(0, E - block + 1, block):
        at = slice(first[b], first[b + block])
        X, Y, e = x[at], y[at], ep[at] - b
        R = torch.linalg.cholesky(L)
        r = Y - X @ torch.cholesky_solve(c, R)
        count = n[b : b + block]
        mean, bar = episode_sums(r, e, block) / count, episode_sums(X, e, block) / count
        a = torch.cholesky_solve(bar.T, R)
        cover = bar @ a
        q = torch.linalg.solve_triangular(R, X.T, upper=False).square().sum(0)[:, None]
        if past["window"]:
            level = torch.stack(past["window"][-keep:]).mean(0)
            factor = (torch.stack(past["extra"][-keep:]).mean(0) / torch.stack(past["claim"][-keep:]).mean()).div(level).clamp(min=1)
            one, all_ = cover.diagonal()[:, None], cover.mean()
            for name, f in (("S", 1.0), ("F", factor)):
                for k, v in enumerate((mean, level * (1 / count + f * one), level * ((1 / count).mean() / block + f * all_))):
                    out[name][k].append(v)
            t = torch.einsum("edo,db->ebo", torch.cat(scores), a)
            between, prior = torch.stack(past["between"][-keep:]).mean(0), level * lam
            sq = a.T @ a
            for k, v in enumerate((mean, between + t.square().sum(0) + prior * sq.diagonal()[:, None], between / block + t.mean(1).square().sum(0) + prior * sq.mean())):
                out["R"][k].append(v)
        past["window"].append((r.square() / (1 + q)).mean(0))
        past["extra"].append((mean.square() - past["window"][-1] / count).mean(0))
        past["claim"].append(cover.diagonal().mean())
        past["between"].append((mean - mean.mean(0)).square().sum(0) / (block - 1))
        scores.append(episode_sums(X[:, :, None] * (r - r.mean(0))[:, None], e, block) * (block / (block - 1)) ** 0.5)
        L, c = L + X.T @ X, c + X.T @ Y
    return {k: tuple(torch.stack(p) for p in v) for k, v in out.items()}


def forgetting(rows, targets, when, block, halves, sizes, shares=(0.0,), start=20):
    """Gaussian forecasts of rows (in order, ``when`` their episode), covariance s k(x, x') 2^(-|gap| / h) + noise, a share of the noise common to the episode.
    ``rows``: features, or a list of (first episode it is used for, features). One Cholesky factor holds the forecasts at all times. Settings by the likelihood of the past, per outcome."""
    E, o = int(when[-1]) + 1, targets.shape[1]
    stages = rows if isinstance(rows, list) else [(0, rows)]
    first = torch.searchsorted(when, torch.arange(E + 1, device=DEVICE)).tolist()
    gap = (when[:, None] - when[None]).abs().double()
    same = (gap == 0).double()
    eye = torch.eye(len(when), device=DEVICE).double()
    kernels = [(a, z @ z.T) for a, z in stages]
    log, settings, forecasts = [], [], []
    for h in halves:
        fade = 1.0 if h == math.inf else 2 ** (-gap / h)
        for share in shares:
            for size in sizes:
                w, diag, parts = torch.zeros(len(when), o, device=DEVICE).double(), torch.zeros(len(when), device=DEVICE).double(), []
                for i, (a, K) in enumerate(kernels):
                    z = first[kernels[i + 1][0]] if i + 1 < len(kernels) else len(when)
                    R = torch.linalg.cholesky((size * K * fade + (1 - share) * eye + share * same)[:z, :z])
                    v = torch.linalg.solve_triangular(R, targets[:z], upper=False)
                    w[first[a] : z], diag[first[a] : z] = v[first[a] : z], R.diagonal()[first[a] : z]
                    parts.append((a, R))
                # noise level at each block from the last whitened errors, then the likelihood of the block
                sums = torch.cat([torch.zeros(1, o, device=DEVICE).double(), w.square().cumsum(0)])
                got, ll = [], []
                for b in range(0, E - block + 1, block):
                    i, j, lo = first[b], first[b + block], first[max(0, b - RECENT)]
                    level = (sums[i] - sums[lo]) / max(i - lo, 1) if b else torch.ones(o, device=DEVICE).double()
                    ll.append(-0.5 * (w[i:j].square() / level + level.log() + 2 * diag[i:j, None].log()).sum(0) if b >= start else torch.zeros(o, device=DEVICE).double())
                    T = [p for a, p in parts if a <= b][-1][i:j, i:j]
                    part = episode_sums(torch.eye(j - i, device=DEVICE).double(), when[i:j] - b, block)
                    part = part / part.sum(1, keepdim=True) @ T
                    got.append((part @ w[i:j], level * part.square().sum(1)[:, None], level * part.mean(0).square().sum()))
                forecasts.append([torch.stack(p) for p in zip(*got)])
                log.append(torch.stack(ll)), settings.append((h, share, size))
    log = torch.stack(log)  # settings x blocks x outcomes
    before = log.cumsum(1) - log
    pick = before.argmax(0)  # blocks x outcomes
    chosen = lambda k: torch.stack([f[k] for f in forecasts]).gather(0, (pick[None, :, None] if k < 2 else pick[None]).expand(1, *forecasts[0][k].shape))[0]  # noqa: E731
    return tuple(chosen(k) for k in range(3)), [settings[i] for i in pick[-1].tolist()]


def held(y, block):
    """The last episode's value; widths from the errors of the last blocks."""
    E = len(y) // block * block
    blocks = y[:E].view(-1, block, y.shape[1])
    r = blocks[1:] - blocks[:-1, -1:]
    out, keep = ([], [], []), max(RECENT // block, 2)
    for i in range(1, len(r)):
        lo = max(0, i - keep)
        for k, v in enumerate((r[i], r[lo:i].square().mean(0), r[lo:i].mean(1).square().mean(0))):
            out[k].append(v)
    return tuple(torch.stack(p) for p in out)


def score(parts, blocks, base):
    """Shares, error over that of the last value, log loss; for single episodes and block means; blocks counted from the end."""
    r, one, many = (p[-blocks:] for p in parts)
    out = {}
    for k, e, v in (("1", r, one), ("block", r.mean(1), many)):
        v = v.expand_as(e)
        z = e.abs() / v.sqrt()
        third = len(e) // 3
        out[k] = dict(one=float((z <= 1).double().mean()), two=float((z <= 2).double().mean()), size=float(z.square().mean()), nll=float((0.5 * (2 * math.pi * v).log() + z.square() / 2).mean()),
                      last_third=float((z[-third:] <= 1).double().mean()), first_third=float((z[:third] <= 1).double().mean()), pay_one=float((z[..., 0] <= 1).double().mean()), pay_two=float((z[..., 0] <= 2).double().mean()))
        rb = base[0][-blocks:]
        rb = rb if k == "1" else rb.mean(1)
        lead = tuple(range(e.dim() - 1))
        ratio = e.square().mean(lead) / rb.square().mean(lead)
        out[k] |= dict(ratio=float(ratio.log().mean().exp()), pay_ratio=float(ratio[0]))
    return out


def compare(x, y, ep, lam, block):
    E = int(ep[-1]) + 1
    count = episode_sums(torch.ones(len(y), 1, device=DEVICE).double(), ep, E)
    bar, target = episode_sums(x, ep, E) / count, episode_sums(y, ep, E) / count
    when = torch.arange(E, device=DEVICE)
    got, picked = by_step(x, y, ep, lam, block), {}
    got["E"], picked["E"] = forgetting(bar, target, when, block, [math.inf], SIZES)
    got["M"], picked["M"] = forgetting(bar, target, when, block, HALVES, SIZES)
    # fifths of an episode
    at = torch.cat([torch.arange(int(k), device=DEVICE) for k in count[:, 0]])
    cell = ep * 5 + (5 * at / count[ep, 0]).long()
    k5 = episode_sums(torch.ones(len(y), 1, device=DEVICE).double(), cell, 5 * E)
    ok = k5[:, 0] > 0
    bar5, target5 = (episode_sums(x, cell, 5 * E) / k5)[ok], (episode_sums(y, cell, 5 * E) / k5)[ok]
    got["C"], picked["C"] = forgetting(bar5, target5, torch.arange(5 * E, device=DEVICE)[ok] // 5, block, [10, 30, 100, 300, math.inf], [10.0, 1e3, 1e5], (0.0, 0.3, 0.6, 0.9))
    got["HM"], picked["HM"] = forgetting(torch.ones(E, 1, device=DEVICE).double(), target, when, block, HALVES, SIZES)
    got["H"] = held(target, block)
    blocks = min(E // block - max(E // 10, 20) // block, len(got["H"][0]))
    results = dict(blocks=blocks, picked={k: [list(map(float, p)) for p in v] for k, v in picked.items()})
    for w in ("S", "F", "R", "E", "M", "C", "H", "HM"):
        results[w] = r = score(got[w], blocks, got["H"])
        line = " | ".join(f"{k}: in 1 {v['one']:.2f} (first {v['first_third']:.2f} last {v['last_third']:.2f}) in 2 {v['two']:.2f} pay {v['pay_one']:.2f} {v['pay_two']:.2f} size {v['size']:7.2f} error {v['ratio']:.4f} pay {v['pay_ratio']:.4f} loss {v['nll']:8.3f}" for k, v in r.items())
        print(f"{w:2s} {line}", flush=True)
    print({k: v[0] if len(v) < 2 else v[:3] for k, v in picked.items()}, flush=True)
    return results


if __name__ == "__main__":
    out, name, block = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10
    s, x, y, ep, lam, width, start = prepared("ahead" if name == "planted" else name)
    print(name, "episodes", int(ep[-1]) + 1, "lambda", lam, "bandwidth", width, "block", block, flush=True)
    if name == "planted":
        results = {}
        for label, y in planted(s, x, ep, lam, width, start).items():
            print("--", label, flush=True)
            results[label] = compare(x, y, ep, lam, block)
    else:
        results = compare(x, y, ep, lam, block)
    json.dump(results, open(out, "w"))
