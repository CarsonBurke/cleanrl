"""Readings of the fourth test: b1 with 1, 2 and 4 updates per lived step.  usage (repo root): python benchmarks/practice_updates/read_rate.py"""

import json
import subprocess

import numpy as np

OUT = "/var/tmp/practice_updates/"
REACH = np.load("/var/tmp/infogain/own/reach.npy")[1]
EVERY = range(5, 41, 5)
ARMS = {"1": ("rate1_1", EVERY), "2": ("rate2_1", EVERY), "2b": ("rate2b_1", EVERY), "4": ("rate4_1", EVERY), "4b": ("rate4b_1", EVERY), "b1_1": ("live/b1_1", range(10, 41, 10)), "b1_2": ("live/b1_2", range(10, 41, 10))}


def read(name, at):
    out = {k: [] for k in ("pitch", "low", "high", "its pay", "pay self", "pay self pitch", "claim", "came", "state_far", "action_far")}
    for t in at:
        x, z = np.load(f"{OUT}{name}_{t}.starts.npy"), np.load(f"{OUT}{name}_{t}.npz")
        low, mid, high = np.percentile(x[0, :, 2] / REACH, (25, 50, 75))
        claim, came = z["psi"][0, :, :, 0].mean(), z["felt"][0, :, 0].mean()
        for k, v in zip(out, (mid, low, high, np.median(x[0, :, 0]), np.median(x[1, :, 0]), np.median(x[1, :, 2]) / REACH, claim, came, z["state_far"][0], z["action_far"][0])):
            out[k].append(float(v))
    return {k: np.array(v) for k, v in out.items()} | {"at": np.array(at)}


def main():
    arms = {a: read(*how) for a, how in ARMS.items()}
    for k, form in (("pitch", "{:6.1f}"), ("its pay", "{:6.0f}"), ("pay self", "{:6.0f}"), ("pay self pitch", "{:6.1f}"), ("over", "{:6.0f}"), ("came", "{:6.0f}"), ("state_far", "{:6.2f}"), ("action_far", "{:6.2f}")):
        print(f"\n{k}, by thousand lived steps; mean over checkpoints, sd between them")
        for a, x in arms.items():
            v = x["claim"] - x["came"] if k == "over" else x[k]
            print(f"  {a:5}", " ".join(f"{t:2}:{form.format(y)}" for t, y in zip(x["at"], v)), f"   mean {v.mean():.4g}  sd {v.std(ddof=1):.3g}  mean of 25 to 40k {v[x['at'] >= 25].mean():.4g}")
            if k == "pitch":
                print("        quarters over starts", " ".join(f"{p:.0f}-{q:.0f}" for p, q in zip(x["low"], x["high"])))
    one = arms["1"]
    for a in ("2", "2b", "4", "4b"):
        x, n = arms[a], int(a[0])
        over, over1 = (x["claim"] - x["came"]).mean(), (one["claim"] - one["came"]).mean()
        same = np.isin(one["at"], n * x["at"])
        print(f"\n{a} updates less 1: pitch {(x['pitch'] - one['pitch']).mean():+.1f} (25 counts), its pay from 25k {(x['its pay'] - one['its pay'])[x['at'] >= 25].mean():+.0f} (1500), pay self {(x['pay self'] - one['pay self']).mean():+.0f} (600), overclaim x{over / over1:.2f}")
        print(f"   at equal updates, {n * x['at'][: same.sum()]}k: pitch {x['pitch'][: same.sum()].round(0)} beside {one['pitch'][same].round(0)}, mean gap {(x['pitch'][: same.sum()] - one['pitch'][same]).mean():+.1f}")
    for a, x in arms.items():
        up = [bool((x["pitch"][i:] > 60).all()) for i in range(len(x["at"]))]
        print(f"above 60 for good from: {a} {x['at'][up.index(True)] if any(up) else 'never'}k")
    for job in (47088, 47089, 47124, 47090, 47125):
        rows = [json.loads(line) for line in subprocess.run(["mlq", "logs", str(job)], capture_output=True, text=True).stdout.splitlines() if line.startswith("{")]
        print("lived pay per episode, 5 episodes each", rows[0]["rate"], [round(np.mean(r["pay"])) for r in rows], "broke", sum(r["broke"] for r in rows), "alpha", [round(r["alpha"], 3) for r in rows])


if __name__ == "__main__":
    main()
