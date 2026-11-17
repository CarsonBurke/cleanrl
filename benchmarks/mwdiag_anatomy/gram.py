"""Exact Gram matrices of every stored unit meta-gradient, per rule component, plus an Adam replay.

Every statistic of the report except Adam's is a quadratic form in these Grams: a per-agent cosine, a cosine
of any weighted combination (raw mean = weights = norms, unit mean = ones, running-RMS = 1/rms), and their
time averages. Inputs: the fp16 unit vectors (scaled by sqrt(D)) of one or more harness dumps.
Output (to --out, large): index arrays and G[c] (V, V) float32 for the 4 components; total = sum over c.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--dumps", nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--chunk", type=int, default=32768)
p.add_argument("--adam-k", type=int, default=4)
p.add_argument("--adam-last", type=int, default=66)
p.add_argument("--stats", nargs="+", required=True)
opts = p.parse_args()
device = torch.device("cuda")

layout = json.loads((Path(opts.dumps[0]) / "layout.json").read_text())
D, Ks = layout["D"], layout["Ks"]
comp = np.load(Path(opts.dumps[0]) / "component_index.npy")
files = []  # (dump index, iteration, path); a later dump's iteration overrides an earlier one
seen = {}
for d, dump in enumerate(opts.dumps):
    for f in sorted(Path(dump).glob("units_*.npy")):
        seen[int(f.stem.split("_")[1])] = (d, f)
iterations = sorted(seen)
arrays = [np.load(seen[i][1], mmap_mode="r") for i in iterations]  # each (16, len(Ks), D)
P = arrays[0].shape[0]
V = len(iterations) * P * len(Ks)
print(f"{len(iterations)} iterations ({iterations[0]}..{iterations[-1]}), V={V}", flush=True)

order = np.argsort(comp, kind="stable")
bounds = np.searchsorted(comp[order], np.arange(5))
gram = torch.zeros(4, V, V, device=device)
scale = 1.0 / D  # units were stored times sqrt(D)
for c in range(4):
    cols = np.sort(order[bounds[c]:bounds[c + 1]])
    for start in range(0, len(cols), opts.chunk):
        sel = cols[start:start + opts.chunk]
        lo, hi = sel[0], sel[-1] + 1
        block = np.stack([a[:, :, lo:hi] for a in arrays]).reshape(V, hi - lo)
        mask = comp[lo:hi] == c
        x = torch.as_tensor(block[:, mask], device=device).float()
        gram[c].addmm_(x, x.T, alpha=scale)
    print(f"component {c} done", flush=True)
total = gram.sum(0)
print("diag(total) range", float(total.diagonal()[total.diagonal() > 0].min()), float(total.diagonal().max()))

# Adam replay at K = adam_k: the frozen-rule gradient stream of one half of the agents, combined as v9 does
# (unit mean) or alternatives, fed to Adam(0.9, 0.99); cosine of each update with a reference built from the
# other half's all-time unit mean. Half A = even slots builds the reference, half B = odd slots estimates.
k = Ks.index(opts.adam_k)
ref = torch.zeros(D, device=device)
for a in arrays:
    ref += torch.as_tensor(np.asarray(a[0::2, k]), device=device).float().sum(0)
ref /= ref.norm()
results = {}
norm_of = {}
for path in opts.stats:
    z = np.load(path)
    for it, ag, nm in zip(z["iteration"], z["agent"], z["norm"]):
        norm_of[(int(it), int(ag))] = nm[k]
for mode in ("unit_mean", "raw_mean"):
    m = torch.zeros(D, device=device)
    v = torch.zeros(D, device=device)
    cos_adam, cos_sgd, cos_ema = [], [], []
    steps = 0
    ema = torch.zeros(D, device=device)
    for t, (i, a) in enumerate(zip(iterations, arrays)):
        if i > opts.adam_last:
            break
        u = torch.as_tensor(np.asarray(a[1::2, k]), device=device).float() / math.sqrt(D)
        valid = u.norm(dim=1) > 0
        if not valid.any():
            continue
        if mode == "unit_mean":
            g = u[valid].mean(0)
        else:
            norms = torch.as_tensor([norm_of.get((i, ag), 0.0) for ag in range(1, P, 2)], device=device).float()
            norms = torch.nan_to_num(norms)
            g = (u[valid] * norms[valid, None]).mean(0)
            g = g / g.norm().clamp_min(1.0)  # v3-style clip to 1 (direction unchanged)
        m.mul_(0.9).add_(g, alpha=0.1)
        v.mul_(0.99).addcmul_(g, g, value=0.01)
        steps += 1
        update = (m / (1 - 0.9 ** steps)) / ((v / (1 - 0.99 ** steps)).sqrt() + 1e-8)
        ema.mul_(0.9).add_(g, alpha=0.1)
        cos_adam.append(float(torch.dot(update, ref) / update.norm()))
        cos_sgd.append(float(torch.dot(g, ref) / g.norm()))
        cos_ema.append(float(torch.dot(ema, ref) / ema.norm()))
    results[mode] = {"iterations": iterations[-len(cos_adam):] if cos_adam else [], "adam": cos_adam,
                     "single": cos_sgd, "ema": cos_ema}
np.savez(opts.out, gram=gram.cpu().numpy(), iterations=np.array(iterations), P=P, Ks=np.array(Ks))
Path(opts.out).with_suffix(".adam.json").write_text(json.dumps(results))
print("saved", opts.out, flush=True)
