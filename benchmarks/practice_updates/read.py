"""Readings of RESULTS.md from the measured networks.  usage (repo root): python benchmarks/practice_updates/read.py"""

import glob
import json
import os

import numpy as np

OUT, ARMS = "/var/tmp/practice_updates/", ("fork", "100k", "75k", "50k", "half", "quarter", "none", "75kturns", "75kother", "noturns", "noother", "even", "evenlong", "own", "v8", "v11")
NAMES = ("pay", "+1", "-1", "+0", "-0", "+8", "+4", "+1@45")
COORD, SIGN = np.array([0, 1, 1, 0, 0, 8, 4, 1]), np.array([1, 1, -1, 1, -1, 1, 1, 1])
LIFE_RISE, LEARNT = 53.0, 27.0


def values(path):
    z = np.load(path)
    r, row = z["reach"][COORD], np.arange(len(NAMES))
    own = lambda x: SIGN * x[row, :, 1 + COORD].mean(1) / r  # noqa: E731
    psi = SIGN[:, None] * z["psi"][row, :, :, 1 + COORD].mean(1) / r[:, None]
    came = z["felt"].mean(1)
    mix = np.sqrt(0.5) * np.eye(18)[[0, 2]].sum(0)
    out = dict(over_mix=(z["psi"][7].mean((0, 1)) - came[7]) @ mix, M=own(z["net"]), N=own(z["n_net"]), O=own(z["felt"]), pay_rate=z["net"][:, :, 0].mean(1) / 400, pay=z["n_net"][:, :, 0].mean(1), broke=z["n_broke"].mean(1),
               over=psi.mean(1) - own(z["felt"]), twins=np.abs(z["psi"][row, :, 0, 1 + COORD] - z["psi"][row, :, 1, 1 + COORD]).mean(1) / r, over_pay=z["psi"][:, :, :, 0].mean((1, 2)) - came[:, 0],
               state_far=z["state_far"], action_far=z["action_far"])
    return out, dict(zip(z["sign_names"], z["signs"]))


def main():
    table = {}
    for path in glob.glob(OUT + "*_*_*.npz") + glob.glob(OUT + "lives/*.npz"):
        arm, seed, further = os.path.basename(path)[:-4].split("_")
        table.setdefault(arm, {}).setdefault(int(further), {})[int(seed)] = values(path)
    for what, col, form in (("M", 1, "{:.1f}"), ("N", 1, "{:.0f}"), ("pay_rate", 1, "{:.1f}"), ("pay_rate", 7, "{:.1f}"), ("pay", 0, "{:.0f}"), ("pay", 7, "{:.0f}"), ("broke", 0, "{:.2f}"), ("M", 2, "{:.1f}"), ("M", 3, "{:.2f}"), ("M", 4, "{:.2f}"), ("M", 5, "{:.2f}"), ("M", 6, "{:.2f}"),
                            ("O", 5, "{:.2f}"), ("O", 6, "{:.2f}"), ("over", 1, "{:.1f}"), ("over", 6, "{:.1f}"), ("over", 5, "{:.1f}"), ("over_pay", 0, "{:.0f}"), ("over_mix", slice(None), "{:.0f}"), ("state_far", 7, "{:.2f}"), ("action_far", 7, "{:.2f}"), ("twins", 1, "{:.3f}"), ("twins", 6, "{:.2f}"),
                            ("state_far", 1, "{:.2f}"), ("action_far", 1, "{:.2f}"), ("state_far", 0, "{:.2f}"), ("action_far", 0, "{:.2f}")):
        print(f"\n{what} of {NAMES[7 if col == slice(None) else col]}, seeds by further updates in thousands")
        for arm in ARMS:
            if arm in table:
                print(f"  {arm:8}" + " | ".join(f"{t}: " + "/".join(form.format(np.asarray(v[what])[()] if col == slice(None) else v[what][col]) for _, (v, _) in sorted(table[arm][t].items())) for t in sorted(table[arm])))
    print("\nforward pitch from the same 32 starts, 1000 steps, ranges: median (quarter to three quarters), share of starts above 5 ranges; mean pay per step")
    reach = np.load("/var/tmp/infogain/own/reach.npy")[1]
    for arm in ARMS:
        for path in sorted(glob.glob(f"{OUT}{arm}_*.starts.npy") + glob.glob(f"{OUT}lives/{arm}_*.starts.npy"), key=lambda p: [int(x) for x in os.path.basename(p).split(".")[0].split("_")[1:]]):
            x = np.load(path)
            low, mid, high = np.percentile(x[0, :, 2] / reach, (25, 50, 75))
            print("  {:12} {:6.1f} ({:.1f} to {:.1f})  {:.2f}  {:5.2f}   pay self {:.0f} ({:.0f} to {:.0f})".format(os.path.basename(path).split(".")[0], mid, low, high, (x[0, :, 2] / reach > 5).mean(), x[0, :, 0].mean() / 1000, *np.percentile(x[1, :, 0], (50, 25, 75))))
    names = list(next(iter(table["fork"][0].values()))[1])
    for j, label in enumerate(("dormant share", "rank")):
        print(f"\n{label}, mean over seeds")
        for name in names:
            for arm in ARMS:
                if arm in table:
                    print(f"  {name:16}{arm:8}" + " | ".join(f"{t}: {np.mean([s[name][j] for _, s in table[arm][t].values()]):.2f}" for t in sorted(table[arm])))
    m = lambda arm, t: np.array([v["M"][1] for _, (v, _) in sorted(table[arm][t].items())])  # noqa: E731
    if 100 in table["fork"]:
        rise = m("fork", 100) - m("fork", 0)
        print(f"\n1. rise of fork at +100k {rise.round(1)}, mean {rise.mean():.1f}, over the life's: {rise.mean() / LIFE_RISE:.2f}; noise {m('fork', 100).std(ddof=1):.1f}")
    for arm in ("50k", "75k", "100k", "fork"):
        if arm in table:
            best = np.max([m(arm, t) for t in sorted(table[arm]) if len(m(arm, t)) == len(m(arm, 0))], 0)
            print(f"2. {arm}: best M per seed {best.round(1)}, learnt from it: {bool((best >= LEARNT).all())}")
    late = {arm: np.mean([m(arm, t) for t in (40, 50, 80, 100)], 0) for arm in ("100k", "half", "quarter", "none") if arm in table and 100 in table[arm]}
    print("4. mean M over +40k to +100k:", {a: (v.round(1).tolist(), round(float(v.mean() / late["100k"].mean()), 2)) for a, v in late.items()})
    if os.path.exists(OUT + "probe.jsonl"):
        print("\ncritic's error on rows lived before 50k / after 75k, targets, alpha (seed 1)")
        for row in map(json.loads, open(OUT + "probe.jsonl")):
            if row["seed"] == 1:
                print("  {arm:8} {further:4} {early:7.1f} {late:7.1f} {target} {alpha:.4f}".format(**row))


if __name__ == "__main__":
    main()
