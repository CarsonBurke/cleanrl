"""Tabulate wheel_voi results: full grid and best-of-grid per agent, per delta."""

import glob
import json
import re
import sys
from collections import defaultdict

pattern = sys.argv[1] if len(sys.argv) > 1 else "research/implicit_voi/results/wheel_*.json"
rows = []
for path in glob.glob(pattern):
    r = json.load(open(path))
    a = r["args"]
    agent = f"{a['rule']}-{a['belief']}" + (f"-k{a['kg0_scale']:g}" if a["rule"] == "kg0" else "")
    rows.append(((a["delta"], a["horizon"]), agent, a["noise_model"], a["prior_std"], r))

by = defaultdict(list)
for d, agent, s, p, r in rows:
    by[(d, agent)].append((r["cum_regret_mean"], s, p, r))

for d in sorted({k[0] for k in by}):
    print(f"\n== (delta, T) {d}  (cum regret over T, mean +- se over replicates; norm = ratio of means x100 vs uniform)")
    print(f"{'agent':18s} {'best':>16s} {'norm':>6s} {'outer':>6s}  cfg      | grid (s,prior)->regret")
    best = []
    for (dd, agent), lst in by.items():
        if dd != d:
            continue
        lst.sort(key=lambda q: q[0])
        m, s, p, r = lst[0]
        grid = " ".join(f"{q[1]:g},{q[2]:g}:{q[0]:.0f}" for q in sorted(lst, key=lambda q: (q[1], q[2])))
        best.append((m, agent, r, s, p, grid))
    for m, agent, r, s, p, grid in sorted(best, key=lambda q: q[0]):
        print(f"{agent:18s} {m:9.0f} +-{r['cum_regret_se']:4.0f} {r.get('normalized_ratio_of_means', float('nan')):6.1f} "
              f"{r['outer_hit_rate']:6.3f}  s{s:g} p{p:g} | {grid}")

# Paired (common-random-number) comparisons at a shared config.
import math as _m

def _load(name):
    try:
        return json.load(open(f"research/implicit_voi/results/{name}.json"))["cum_regret_per_rep"]
    except FileNotFoundError:
        return None

print("\n== paired differences A - B (mean +- se over replicates, same contexts/noise)")
for d in ("0.95", "0.99", "0.95_T500"):
    for s, p in (("3", "3"), ("10", "3")):
        for a, b in (("kg_full", "ts_full"), ("kg_head", "ts_head"), ("kg_full", "kg_head"), ("ts_full", "ts_head"), ("kg_full", "kg_point_full")):
            ra, rb = _load(f"wheel_{a}_s{s}_p{p}_d{d}"), _load(f"wheel_{b}_s{s}_p{p}_d{d}")
            if ra is None or rb is None:
                continue
            diff = [x - y for x, y in zip(ra, rb)]
            mu = sum(diff) / len(diff)
            sd = _m.sqrt(sum((q - mu) ** 2 for q in diff) / (len(diff) - 1))
            print(f"d{d} s{s} p{p}  {a:14s} - {b:14s} = {mu:8.0f} +- {sd / _m.sqrt(len(diff)):5.0f}  (ratio {sum(ra) / sum(rb):.3f})")
