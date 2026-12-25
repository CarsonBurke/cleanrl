"""Tables of RESULTS.md from forecast.json."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from data import WANTS  # noqa: E402

R = json.load(open(Path(__file__).parent / "forecast.json"))
chain = Path(__file__).parent / "chain.json"
if chain.exists():
    for name, r in json.load(open(chain)).items():
        R[name]["scores"].update(r["scores"])
        for row, more in zip(R[name]["chances"], r["chances"]):
            assert row["t"] == more["t"]
            row["chain, 20k on"], row["chain, 50k on"] = more["chain"], more["reach"]
LIVES = list(R)
labels = list(dict.fromkeys(k.split(" | ", 1)[1] for r in R.values() for k in r["scores"]))


def table(keep, title):
    print(f"\n{title}\n{'':38}" + "".join(f"{h:>5}k: logp gain lives cover  mae " for h in (5, 20, 50)))
    for label in labels:
        cells = []
        for h in (5, 20, 50):
            logp, gain, cover, mae = [], [], [], []
            for r in R.values():
                a, b = (np.array(r["scores"].get(f"{h} | {x}", [])).reshape(-1, 6) for x in (label, "no change"))
                if len(a) < len(b):
                    b = b[np.isin(b[:, 0], a[:, 0])]
                m = keep(a[:, 1], a[:, 0] + h, r["first"][0] if r["first"] else np.inf)
                if m.sum() < 3:
                    continue
                assert (a[:, :3] == b[:, :3]).all()
                a, b = a[m], b[m]
                logp.append(a[:, 4].mean())
                gain.append((a[:, 4] - b[:, 4]).mean())
                cover.append(((a[:, 5] > 0.1) & (a[:, 5] < 0.9)).mean())
                mae.append(np.abs(a[:, 3] - a[:, 2]).mean())
            cells.append(f"{np.mean(logp):7.2f} {np.mean(gain):+6.2f} {np.sum(np.array(gain) > 0):2d}/{len(gain):<2d} {np.mean(cover):5.2f} {np.mean(mae):5.2f}  ")
        print(f"{label:38}" + "".join(cells))


table(lambda k, t, end: k >= 0, "all wants")
table(lambda k, t, end: k == 1, "forward pitch")
table(lambda k, t, end: k != 1, "all but forward pitch")

table(lambda k, t, end: (k == 1) & (t <= end), "forward pitch, outcomes up to when it pays")

def ranks(least):
    print(f"\nrank of the want that comes to pay among wants with at least {least}k own steps, (chance / next best), and how many those are; 100k / 50k / 20k life steps before it pays")
    print(f"{'evidence':38}" + "".join(f"{n:>22}" for n in payers))
    for key in keys:
        cells = []
        for name in payers:
            T, k = R[name]["first"]
            k, cell = int(k), []
            for back in (100, 50, 20):
                row = next((c for c in R[name]["chances"] if c["t"] == T - back), None)
                if row is None:
                    cell.append("-")
                    continue
                x, field = np.array(row[key]), np.array(row["own"]) >= least
                field[k] = False
                more = "" if key in ("own", "pay", "change") else f"({x[k] / max(x[field].max(), 1e-3):.1f})"
                cell.append(f"{int((x[field] > x[k]).sum()) + 1}{more}")
            cells.append("/".join(cell))
        print(f"{key:38}" + "".join(f"{c:>22}" for c in cells))
    print(f"{'wants in the field':38}" + "".join(f"{'/'.join(str(int((np.array(c['own']) >= least).sum())) for b in (100, 50, 20) for c in R[n]['chances'] if c['t'] == R[n]['first'][0] - b):>22}" for n in payers))


keys = [k for k in R[LIVES[0]]["chances"][0] if k not in ("t", "level")]
payers = [n for n in LIVES if R[n]["first"]]
ranks(0)
ranks(2)

print("\nforward pitch first ranked 1 for good at (life step k, own practice k), in every life; * = never")
for key in keys:
    cells = []
    for name in LIVES:
        C, end = R[name]["chances"], R[name]["first"]
        C = [c for c in C if not end or c["t"] <= end[0]]
        top = [int(np.argmax(c[key])) == 1 for c in C]
        i = len(top)
        while i and top[i - 1]:
            i -= 1
        cells.append("*" if i == len(top) else f"{C[i]['t']:.0f}/{C[i]['own'][1]:.1f}")
    print(f"{key:38}" + "".join(f"{c:>12}" for c in cells))
print(f"{'':38}" + "".join(f"{n[:11]:>12}" for n in LIVES))

print("\nlives: time, own pitch, change, pay, level | chance of pitch and the best other want (both|wide, pay|wide, both|lives, both|lives without pitch)")
for name in LIVES:
    end = R[name]["first"]
    C = [c for c in R[name]["chances"] if not end or c["t"] <= end[0]]
    for c in C[:: max(len(C) // 9, 1)]:
        out = []
        for key in ("both | wide", "pay | wide", "both | lives", "both | lives without pitch", "chain, 20k on", "chain, 50k on"):
            x = np.array(c[key])
            o = np.where(np.arange(34) == 1, -1, x)
            out.append(f"{x[1]:.3f} {WANTS[int(o.argmax())]:>4} {o.max():.3f}")
        print(f"{name:12}{c['t']:5.0f}k own {c['own'][1]:5.1f} change {c['change'][1]:6.1f} pay {c['pay'][1]:5.1f} level {c['level']:5.1f} | " + " | ".join(out))
