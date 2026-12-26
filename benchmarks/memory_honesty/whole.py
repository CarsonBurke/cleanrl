"""One write for a whole life: a row per episode, and after each row the doubt that a move of the readout adds. See RESULTS.md, fourth round.

usage (repo root): python benchmarks/memory_honesty/whole.py OUT.json ahead|ppo|log
"""

import glob
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "benchmarks/memory_honesty")
from data import DEVICE, evidence, life, random_features  # noqa: E402

RECENT, START = 100, 20
SIZES = [10.0**i for i in range(6)]
MOVES = [0.0] + [10.0**i for i in range(-6, 2)]
SPANS = [1, 10, 50, 200]


def log():
    """prior_gate_log_v1_base: [step, body]. Windows of 20 steps of full episodes, in the order in which these end."""
    folder = glob.glob("runs/HalfCheetah-v4__prior_gate_log_v1_base__1__*")[0]
    obs, act, pay, done = (np.load(f"{folder}/{k}.npy", mmap_mode="r") for k in ("obs", "act", "rew", "done"))
    pay, done = np.array(pay), np.array(done)
    found = []
    for body in range(done.shape[1]):
        last = np.flatnonzero(done[:, body])
        found += [(b, body, a + 1) for a, b in zip(np.r_[-1, last], last) if b - a == 1000]
    found = np.array(sorted(found))
    at = found[:, 2, None] + np.arange(0, 1000, 20)
    body = np.repeat(found[:, 1, None], 50, 1)
    y = np.stack([pay[at + i, body] for i in range(20)]).mean(0)
    keep = np.isfinite(obs[at.ravel(), body.ravel()]).all(1)
    return dict(state=np.array(obs[at.ravel(), body.ravel()])[keep], action=np.array(act[at.ravel(), body.ravel()])[keep], y=y.reshape(-1, 1).astype(np.float32)[keep], episode=np.repeat(np.arange(len(found)), 50)[keep])


def rows(name):
    """Mean features and mean pay of each episode. Units, bandwidth by the first tenth."""
    s = log() if name == "log" else life(name)
    ep = torch.from_numpy(s["episode"]).to(DEVICE)
    E = int(ep[-1]) + 1
    start = int((ep < E // 10).sum())
    y = torch.from_numpy(s["y"]).to(DEVICE).double()
    y = (y - y[:start].mean(0)) / (y[:start].std(0) + 1e-9)
    head = {k: v[:start] for k, v in s.items()}
    width = max((max(evidence(random_features(head, 1024, w, start), y[:start])), w) for w in (2, 4, 8, 16, 32, 64))[1]
    count = torch.bincount(ep).double()[:, None]
    bar = torch.zeros(E, 1025, device=DEVICE).double()
    step = 20000
    for a in range(start, len(ep), step):  # the first rows go along, as they set the units
        part = {k: np.concatenate([head[k], s[k][a : a + step]]) for k in ("state", "action")}
        bar.index_add_(0, ep[a : a + step], random_features(part, 1024, width, start)[start:])
    bar.index_add_(0, ep[:start], random_features(head, 1024, width, start))
    return bar / count, torch.zeros(E, 1, device=DEVICE).double().index_add_(0, ep, y) / count, width


def whole(x, y):
    """{span: (errors, claimed variances)} of means of the next episodes, for the chosen write and for the one without moves; errors of the last value; choices."""
    E = len(x)
    when = torch.arange(1, E + 1, device=DEVICE).double()
    K, order = x @ x.T, torch.minimum(when[:, None], when[None])
    ends = {k: torch.arange(START, E - k + 1, k, device=DEVICE) for k in SPANS}
    loss, claims, settings = [], [], []
    for size in SIZES:
        for q in MOVES:
            R = torch.linalg.cholesky(K * (size + q * order) + torch.eye(E, device=DEVICE).double())
            w = torch.linalg.solve_triangular(R, y, upper=False)[:, 0]
            past = torch.cat([torch.zeros(1, device=DEVICE).double(), w.square().cumsum(0)])
            t = torch.arange(START, E, device=DEVICE)
            level = lambda t: (past[t] - past[(t - RECENT).clamp(min=0)]) / t.clamp(max=RECENT)  # noqa: E731
            loss.append(0.5 * (w[t].square() / level(t) + level(t).log()) + R.diagonal()[t].log())
            got = {}
            for k, at in ends.items():
                part = torch.stack([R[a : a + k, a : a + k].mean(0) for a in at.tolist()])
                got[k] = ((part * w[at[:, None] + torch.arange(k, device=DEVICE)]).sum(1), level(at) * part.square().sum(1))
            claims.append(got), settings.append((size, q))
    loss = torch.stack(loss)
    before = torch.cat([torch.zeros(len(loss), 1, device=DEVICE).double(), loss.cumsum(1)], 1)
    still = torch.tensor([q == 0 for _, q in settings], device=DEVICE)
    out = {}
    for name, bar in (("W", torch.zeros(len(loss), device=DEVICE)), ("still", torch.where(still, 0.0, torch.inf))):
        pick = (before + bar[:, None]).argmin(0)
        out[name] = {k: tuple(torch.stack([c[k][i] for c in claims]).gather(0, pick[at - START][None])[0] for i in (0, 1)) for k, at in ends.items()}
        out[name + " picked"] = [settings[i] for i in pick[:: max(1, len(pick) // 8)].tolist()]
    out["last"] = {k: torch.stack([y[a : a + k, 0].mean() - y[a - 1, 0] for a in at.tolist()]) for k, at in ends.items()}
    return out


if __name__ == "__main__":
    out, name = sys.argv[1:3]
    x, y, width = rows(name)
    print(name, "episodes", len(x), "bandwidth", width, flush=True)
    got, results = whole(x, y), {}
    for w in ("W", "still"):
        print(w, "picked", got[w + " picked"], flush=True)
        for k in SPANS:
            e, v = got[w][k]
            n = len(e) - max(1, len(x) // 10 // k)
            e, v, h = e[-n:], v[-n:], got["last"][k][-n:]
            z = e.square() / v
            results[f"{w} {k}"] = r = dict(blocks=n, one=float((z <= 1).double().mean()), two=float((z <= 4).double().mean()), size=float(z.mean()), thirds=[float(p.mean()) for p in z.tensor_split(3)], error=float(e.square().mean() / h.square().mean()), width=float(v.sqrt().mean()), rms=float(e.square().mean().sqrt()))
            print(f"{w:5s} {k:4d} blocks {n:5d} in 1 {r['one']:.2f} in 2 {r['two']:.2f} size {r['size']:6.2f} thirds {' '.join(f'{p:.2f}' for p in r['thirds'])} error over last {r['error']:.5f} width {r['width']:.5f} rms {r['rms']:.5f}", flush=True)
    results["picked"] = got["W picked"]
    json.dump(results, open(out, "w"))
