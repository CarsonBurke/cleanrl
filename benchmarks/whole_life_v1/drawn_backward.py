"""What the backward half of drawn practice brought, from stretches.jsonl of td7_practice_stack_v4 and v5. Bare wants only (no pay in them; for drawn_beside, wants
with the pitch part above .8 in size), stretches that ended in each 50k acts: turns and pay per 1000 acts (the stretch's own changes, weighted by its length),
forward | backward. Then: the first 25k mark from which the pay lived under backward wants stays below that under forward ones, by a two-sample t of 2 or more on
all stretches so far, and the pay per 1000 acts of all practice against the pay self's."""
import glob
import json
import re

import numpy as np

for run in sorted(glob.glob("runs/HalfCheetah-v4__td7_practice_stack_v[45]_*__1__*")):
    if "control" in run:
        continue
    s = [json.loads(line) for line in open(f"{run}/stretches.jsonl")]
    beside = "beside" in run
    pitch = np.array([x["want"][2] for x in s])
    bare = np.array([x["ray"] is None and (abs(x["want"][2]) > 0.8 if beside else x["want"][0] == 0) for x in s])
    step, acts, pay, turn = (np.array(v, float) for v in ([x["step"] for x in s], [x["steps"] for x in s], [x["pay"] for x in s], [x["change"][1] / (2 * np.pi) for x in s]))
    cells = []
    for end in range(100000, 500001, 50000):
        at = (step > end - 50000) & (step <= end) & bare
        rate = lambda v, keep: 1000 * v[keep].sum() / max(acts[keep].sum(), 1)
        f, b = at & (pitch > 0), at & (pitch < 0)
        cells.append(f"{rate(turn, f):4.0f} {rate(pay, f) / 1000:5.1f} | {rate(turn, b):4.0f} {rate(pay, b) / 1000:5.1f}")
    marks = []
    for end in range(50000, 500001, 25000):
        t = []
        for sign in (1, -1):
            k = bare & (step <= end) & (sign * pitch > 0) & (acts >= 50)
            r = pay[k] / acts[k]
            t.append((r.mean(), r.var(ddof=1) / len(r)))
        marks.append((end, (t[0][0] - t[1][0]) / np.sqrt(t[0][1] + t[1][1])))
    known = next((end for i, (end, _) in enumerate(marks) if all(t >= 2 for _, t in marks[i:])), None)
    own, drawn = (np.array([(x["ray"] == -1) == p for x in s]) for p in (True, False))
    back = drawn & (pitch < 0)
    print(f"{re.search(r'stack_(v._.+)__1__', run)[1]:18} " + "  ".join(cells) + f"  || told apart by pay from {known}; pay per 1000 acts, thousands: pay self {pay[own].sum() / acts[own].sum():.1f}, "
          f"forward {pay[drawn & ~back].sum() / acts[drawn & ~back].sum():.1f}, backward {pay[back].sum() / acts[back].sum():.1f}")
