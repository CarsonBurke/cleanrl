"""How far the layers of TD7 move between saved networks, and what a linear map leaves. See RESULTS.md.

usage (repo root): python benchmarks/memory_features/moves.py OUT.json
"""

import json
import sys

import numpy as np
import torch

sys.path.insert(0, "benchmarks/memory_features")
from common import DEVICE, LAYERS, TAPE, Net, join, lived, raw_input, saved_networks, single, take, tape  # noqa: E402

LIVES = ["practice_value_v1", "practice_value_v1_pitchenc", "practice_value_v3", "practice_value_v3_full", "practice_value_v4", "practice_value_v5",
         "practice_value_v7", "practice_value_v8", "practice_value_v11", "practice_control_v1_fixedshare"]


def centre(x):
    x = x.double()
    return x - x[FIT].mean(0)


def rest(x, y):
    """Share of the variance of y on the other half that a linear map from x (both centred), fitted on the first, leaves; and the rest itself."""
    G = x[FIT].T @ x[FIT]
    G += 1e-7 * G.diagonal().mean() * torch.eye(len(G), device=DEVICE)
    r = y - x @ torch.linalg.solve(G, x[FIT].T @ y[FIT])
    return float(r[~FIT].square().sum() / y[~FIT].square().sum()), r


def compare(old, new):
    out = {}
    for j, layer in enumerate(LAYERS):
        a, b = centre(old[:, 256 * j : 256 * j + 256]), centre(new[:, 256 * j : 256 * j + 256])
        out[layer] = dict(moved=float((a - b)[~FIT].square().sum() / b[~FIT].square().sum()), rest=rest(a, b)[0], back=rest(b, a)[0])
    return out


def null(steps, wants, new):
    untrained, given = Net(None, wants, 25 if wants else 18, seed=5)(steps), centre(raw_input(steps, wants))
    both = {}
    for j, layer in enumerate(LAYERS):
        b = centre(new[:, 256 * j : 256 * j + 256])
        both[layer] = dict(untrained=rest(centre(untrained[:, 256 * j : 256 * j + 256]), b)[0], raw=rest(given, b)[0])
    return both


def in_widths(stored, old, new, fixed, layer, lam):
    """The new readout times the rest, over the width that the memory on the old layer gives its claims; root mean square and median width, mean over outcomes in units of the noise."""
    x, z = (torch.cat([n(stored, [layer]).double(), torch.ones(len(stored["y"]), 1, device=DEVICE).double()], 1) for n in (old, new))
    a, b = (torch.cat([n(fixed, [layer]).double(), torch.ones(len(fixed["y"]), 1, device=DEVICE).double()], 1) for n in (old, new))
    s, t = x.square().sum(1).mean().sqrt(), z.square().sum(1).mean().sqrt()
    x, a, z, b = x / s, a / s, z / t, b / t
    y = torch.from_numpy(stored["y"]).to(DEVICE).double()
    eye = lam * torch.eye(257, device=DEVICE).double()
    P, G = torch.linalg.inv(x.T @ x + eye), z.T @ z + eye
    W = torch.linalg.solve(G, z.T @ y)
    noise = (y - z @ W).square().mean(0).sqrt()
    A = torch.linalg.solve(x.T @ x + 1e-7 * eye, x.T @ z)
    width = (a @ P * a).sum(1).sqrt()
    return float((((b - a @ A) @ W) / noise).square().mean().sqrt() / width.median())


if __name__ == "__main__":
    out = {}
    pool = [lived(run, step) for run in ("v7", "v8") for step in (100000, 200000, 300000, 325000, 350000)]
    pool = [{k: v for k, v in p.items() if k in ("state", "action", "want")} | dict(ok=~np.logical_or.accumulate(p["broke"].reshape(25, 1000), 1).ravel()) for p in pool]
    steps = join(pool)
    rng = np.random.default_rng(1)
    episode = np.arange(len(steps["ok"])) // 1000
    ok = steps["ok"] & np.isfinite(steps["state"]).all(1)
    rows = np.sort(rng.permutation(np.flatnonzero(ok))[:20000])
    fixed = take(steps, rows)
    FIT = torch.from_numpy(rng.permutation(episode.max() + 1)[episode[rows]] % 2 == 0).to(DEVICE)
    for life in LIVES:
        paths = {s: p for s, p in saved_networks(life).items() if s % 100000 == 0}
        layers, table = {s: Net(p, True)(fixed) for s, p in paths.items()}, {}
        marks = list(layers)
        for a, b in zip(marks, marks[1:]):
            table[f"{a}-{b}"] = compare(layers[a], layers[b])
        for b in marks[2:]:
            table[f"far {marks[0]}-{b}"] = compare(layers[marks[0]], layers[b])
        out[life] = dict(pairs=table, null={b: null(fixed, True, layers[b]) for b in marks[1:]})
        print(life, "done", flush=True)
    past = {s: Net(f"/var/tmp/infogain/own/past_{s}.pt", True)(fixed) for s in (50, 75, 100)}
    out["relived"] = dict(pairs={f"{a}-{b}": compare(past[a], past[b]) for a, b in ((50, 75), (75, 100), (50, 100))}, null={b: null(fixed, True, past[b]) for b in (75, 100)})

    steps = single(tape())
    rows = np.sort(rng.permutation(len(steps["y"]))[:20000])
    fixed, episode = take(steps, rows), rows // 1000
    FIT = torch.from_numpy(rng.permutation(1000)[episode] % 2 == 0).to(DEVICE)
    nets = {s: Net(TAPE / f"step_{s}.cleanrl_model", False) for s in range(100000, 1000001, 100000)}
    layers = {s: n(fixed) for s, n in nets.items()}
    marks, table = list(layers), {}
    for a, b in zip(marks, marks[1:]):
        table[f"{a}-{b}"] = compare(layers[a], layers[b])
    for b in marks[2:]:
        table[f"far {marks[0]}-{b}"] = compare(layers[marks[0]], layers[b])
    widths = {}
    for a, b in zip(marks, marks[1:]):
        stored = take(steps, slice(0, a))
        # the claims that count are about what comes next: read on the stretch after the swap
        coming = take(steps, rng.integers(b, min(b + 100000, 1000000) if b < 1000000 else 1000000, 5000) if b < 1000000 else rng.integers(a, b, 5000))
        widths[f"{a}-{b}"] = {layer: in_widths(stored, nets[a], nets[b], coming, layer, 0.01) for layer in LAYERS}
    out["tape"] = dict(pairs=table, null={b: null(fixed, False, layers[b]) for b in marks[1:]}, widths=widths)
    json.dump(out, open(sys.argv[1], "w"))

    def mean(rows, layer, key):
        return np.mean([r[layer][key] for r in rows])

    for life, o in out.items():
        near = [v for k, v in o["pairs"].items() if not k.startswith("far")]
        far = [v for k, v in o["pairs"].items() if k.startswith("far")]
        print(f"{life:32s}" + " | ".join(f"{x}: moved {mean(near, x, 'moved'):5.2f} rest {mean(near, x, 'rest'):.3f} back {mean(near, x, 'back'):.3f} far {mean(far, x, 'rest') if far else np.nan:.3f} untrained {mean(o['null'].values(), x, 'untrained'):.3f} raw {mean(o['null'].values(), x, 'raw'):.3f}" for x in LAYERS))
    for k, v in out["tape"]["pairs"].items():
        print("tape", k, " ".join(f"{x} {v[x]['moved']:.2f}/{v[x]['rest']:.3f}" for x in LAYERS))
    for k, v in widths.items():
        print("rest in widths", k, " ".join(f"{x} {v[x]:.1f}" for x in LAYERS))
