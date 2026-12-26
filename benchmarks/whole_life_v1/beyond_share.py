"""Where the pay self's own rate s should come from, and what comes up after the roll: the coordinator's mended rule read after every episode of the fine lives on file.
  <a,b> = a.C^-1 b;  g = S - T s, mended so that it never undoes the pay self: g' = g - min(0, <g,s>) s / |s|^2;  w = min(<S,g>+, <S,g'>+);  want C^-1 g';  left = sum w / sum |S|^2
s from the latest 1000 acts (one episode's worth) of
  all     the pay stretches;   fresh   the acts since a reset, as long as pay has lived all of them;   shrunk   fresh, times (1 - spread / |s|^2)+, where spread is the trace in C^-1 of the
  doubt of that mean, from how far the pieces of it lie apart
``rolls``: the first of the saved pay selves (every 50k acts, whole episodes, its noise; beyond_read.py) with 50 turns per 1000 acts.
Printed by 25k acts from 25k on: left, median over the episodes; its least up to the last saved pay self that doesn't roll; over the last 100k acts. ``against``: weight on episodes with <S,s> < 0.
For ``shrunk``, of the wants in the critic's units: weight on forward pitch, squared part that is pitch, that is the joints' angles, that is speeds; directions; up to the roll | the last 100k acts.
usage: python benchmarks/whole_life_v1/beyond_share.py the output of beyond_read.py"""
import glob
import json
import re
import sys

import numpy as np

true = {m[1]: [float(v) for v in m[2].split()] for m in re.finditer(r"^(v\d\S+) .*\n   turns true +(.*)$", open(sys.argv[1]).read(), re.M)}
assert true
for name, rate in true.items():
    run = glob.glob(f"runs/HalfCheetah-v4__td7_practice_stack_{name}__1__*")[0]
    x = np.load(f"{run}/steps.npy", mmap_mode="r")
    change, place = np.asarray(x["change"], float), np.asarray(x["place"])
    rows = [json.loads(line) for line in open(f"{run}/episodes.jsonl")]
    step, S, T = np.array([r["step"] for r in rows]), np.array([r["change"] for r in rows]), np.array([r["steps"] for r in rows])
    pieces = {"all": [], "fresh": []}  # (end, acts, change) of the pay self
    live = 0
    for r in (json.loads(line) for line in open(f"{run}/stretches.jsonl")):
        a, b = r["step"] - r["steps"], r["step"]
        if r["ray"] != -1:
            live = b
            continue
        cuts = [a] + [c for c in step[(step > a) & (step < b)]] + [b]
        for c, d in zip(cuts[:-1], cuts[1:]):
            pieces["all"].append((d, d - c, change[c:d].sum(0)))
            if c - place[c] >= live:
                pieces["fresh"].append((d, d - c, change[c:d].sum(0)))
    table = {key: tuple(np.array(v) for v in zip(*p)) for key, p in pieces.items()}
    C, at, out = np.zeros((17, 17)), 0, {key: [] for key in ("all", "fresh", "shrunk")}
    kept, against = [], {key: [] for key in out}
    for e, end in enumerate(step):
        C, at = C + change[at:end].T @ change[at:end], end
        if end < 26000:
            continue
        inverse, size, past = np.linalg.inv(C / end), np.sqrt(np.diag(C / end)), S[: e + 1]
        whole = np.einsum("ei,ij,ej->e", past, inverse, past)
        for key in out:
            ends, acts, sums = table["fresh" if key == "shrunk" else key]
            n = np.searchsorted(ends, end, side="right")
            first = max(0, n - 1 - np.searchsorted(np.cumsum(acts[:n][::-1]), 1000)) if n else 0
            t, d = acts[first:n], sums[first:n]
            s = d.sum(0) / t.sum() if n else np.zeros(17)
            if key == "shrunk" and n:
                k, apart = len(t), d - t[:, None] * s
                spread = np.einsum("ei,ij,ej->", apart, inverse, apart) / t.sum() ** 2 * k / (k - 1) if k > 1 else np.inf
                s = s * max(0.0, 1 - spread / (s @ inverse @ s))
            long = s @ inverse @ s
            g = past - T[: e + 1, None] * s
            mended = g - np.minimum(0, g @ inverse @ s)[:, None] * s / long if long else g
            w = np.minimum(*(np.maximum(0, np.einsum("ei,ij,ej->e", past, inverse, q)) for q in (g, mended)))
            out[key].append(w.sum() / whole.sum())
            against[key].append(w @ (past @ inverse @ s < 0) / max(w.sum(), 1e-300))
            if key == "shrunk":
                m = mended @ inverse * size
                m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-300)
                p = w / max(w.sum(), 1e-300)
                moment = (m * p[:, None]).T @ m
                part = np.diag(moment)
                kept.append((p @ (m[:, 1] > 0), part[1], part[2:8].sum(), part[8:].sum() + part[0], 1 / max((moment**2).sum(), 1e-300)))
    ends = step[step >= 26000]
    rolls = next((50 * (i + 1) for i, r in enumerate(rate) if r >= 50), None)
    before, late = ends <= (rolls - 50) * 1000, ends > 400000
    print(f"{name}: true rate {' '.join(f'{r:.0f}' for r in rate)}; rolls by {rolls}k")
    for key, v in out.items():
        v, a = np.array(v), np.array(against[key])
        print(f"   {key:7} {' '.join(f'{np.median(v[(ends > q) & (ends <= q + 25000)]):.2f}' for q in range(25000, 500000, 25000))} | least before {v[before].min() if before.any() else np.nan:.2f}"
              f" | late {np.median(v[late]):.3f} | against, 30 to 100k {a[(ends > 30000) & (ends <= 100000)].mean():.2f}")
    kept = np.array(kept)
    print("   wants   " + " | ".join(f"forward {q[0]:.2f} pitch {q[1]:.2f} joints {q[2]:.2f} speeds, height {q[3]:.2f} directions {q[4]:.2f}" for q in (kept[before].mean(0) if before.any() else np.full(5, np.nan), kept[late].mean(0))), flush=True)
