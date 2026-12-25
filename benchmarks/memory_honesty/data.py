"""Lives as episodes of 20-step windows, and random features that never move. See RESULTS.md."""

import math
import sys

import numpy as np
import torch

sys.path.insert(0, "benchmarks/memory_features")
from common import join, lived, raw_input, relived, tape, windows  # noqa: E402

DEVICE = torch.device("cuda")
GRID = 10.0 ** np.arange(-6, 5)


def ppo():
    """stream_record_v1: [rollout, step, body] in order; full episodes, by the time of their end."""
    z = np.load("runs/HalfCheetah-v4__stream_record_v1__1__1798181875/stream.npz")
    flat = lambda k: z[k].swapaxes(0, 2).swapaxes(1, 2).reshape(4, -1, *z[k].shape[3:])  # noqa: E731
    obs, act, pay, end = flat("obs"), flat("action"), flat("reward"), flat("end")
    found = []
    for body in range(4):
        last = np.flatnonzero(end[body])
        found += [(b, body, a + 1) for a, b in zip(np.r_[-1, last], last) if b - a == 1000]
    rows = [(body, slice(a, b + 1)) for b, body, a in sorted(found)]
    return dict(state=np.concatenate([obs[r] for r in rows]), action=np.concatenate([act[r] for r in rows]), pay=np.concatenate([pay[r] for r in rows]))


def relived_two():
    import common

    load, torch.load = torch.load, lambda f, **k: load(str(f).replace("/own/", "/own_p2/"), **k)
    try:
        return common.relived()
    finally:
        torch.load = load


def life(name):
    """dict of rows: state, action, (want), y, episode. Episodes numbered from 0 without gaps."""
    if name == "ahead":
        s = windows(tape())
    elif name == "one":
        t = tape()
        s = dict(state=t["state"][::20], action=t["action"][::20], y=np.concatenate([t["pay"][::20, None], t["change"][::20]], 1), episode=np.arange(0, len(t["pay"]), 20) // 1000)
    elif name.startswith("pay_"):  # mean pay of the next so many steps
        t, h = tape(), int(name[4:])
        at = np.arange(0, len(t["pay"]), max(h, 20))
        s = dict(state=t["state"][at], action=t["action"][at], y=np.stack([t["pay"][at + i] for i in range(h)], 1).mean(1, keepdims=True), episode=at // 1000)
    elif name in ("v7", "v8", "v7_late"):
        steps = range(375000, 1000001, 25000) if name == "v7_late" else (100000, 200000, 300000, 325000, 350000)
        parts = [windows(lived(name[:2], k)) for k in steps]
        for i, p in enumerate(parts):
            p["episode"] = p["episode"] + 25 * i
        s = join(parts)
    else:
        s = windows({"relived": relived, "relived_two": relived_two, "ppo": ppo}[name]())
    s["episode"] = np.unique(s["episode"], return_inverse=True)[1]
    return s


def evidence(x, y):
    """log evidence over GRID of the prior's precision, each outcome with its own noise level taken out."""
    e, U = torch.linalg.eigh(x.T @ x)
    e, t, yy = e.clamp(min=0), (U.T @ (x.T @ y)).square(), y.square().sum(0)
    return [float(-0.5 * (y.shape[1] * torch.log1p(e / lam).sum() + len(y) * torch.log((yy - (t / (e + lam)[:, None]).sum(0)) / len(y)).sum())) for lam in GRID]


def random_features(s, d, width, start, seed=1):
    """cosines of random projections of state, action and want, and a constant; scaled by the first ``start`` rows."""
    x = raw_input(s, "want" in s).double()
    x = (x - x[:start].mean(0)) / x[:start].std(0).clamp(min=1e-3)
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(x.shape[1], d, generator=g).to(DEVICE).double() / width
    b = 2 * math.pi * torch.rand(d, generator=g).to(DEVICE).double()
    return torch.cat([torch.cos(x @ w + b) * (2 / d) ** 0.5, torch.ones(len(x), 1, device=DEVICE).double()], 1)


def prepared(name, d=1024):
    """x, y in units of the first tenth, episode, lambda, bandwidth. Bandwidth and lambda by evidence on the first tenth."""
    s = life(name)
    ep = torch.from_numpy(s["episode"]).to(DEVICE)
    start = int((s["episode"] < (s["episode"][-1] + 1) // 10).sum())
    y = torch.from_numpy(s["y"]).to(DEVICE).double()
    y = (y - y[:start].mean(0)) / (y[:start].std(0) + 1e-9)
    best = max((max(zip(evidence(random_features(s, d, w, start)[:start], y[:start]), GRID)) + (w,) for w in (2, 4, 8, 16, 32, 64)), key=lambda t: t[0])
    return s, random_features(s, d, best[2], start), y, ep, float(best[1]), best[2], start
