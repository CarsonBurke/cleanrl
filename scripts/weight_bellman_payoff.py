"""Report paired payoff paths and matched held-out evaluations for two collection arms."""
import argparse
from pathlib import Path

from _runs import RETURN_TAG, RunScalars, find_runs, parse_step, run_timestamp
import numpy as np


def resolve(name):
    matches = find_runs([Path("runs")], [name], env_filter="HalfCheetah-v4")
    if not matches:
        raise SystemExit(f"No run for {name}")
    return max(matches, key=run_timestamp)


def panels(root, kind, suffix, start, stop):
    result = {}
    for path in root.glob(f"{kind}_*.{suffix}"):
        step = int(path.stem.split("_")[-1])
        if start <= step <= stop:
            result[step] = path
    return result


def describe(root, start, stop, gamma):
    files = panels(root, "payoff", "npz", start, stop)
    if not files:
        return
    rows = []
    for step in sorted(files):
        with np.load(files[step]) as panel:
            rows.append({key: panel[key] for key in panel.files})
    bank = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
    print(f"{root.name}   {len(rows)} checkpoints   {len(bank['first'])} states")
    print("  contrast   gain@1    @10     @50    @100    @448    raw448  cost10 paid448 reverse")
    for name in ("first", "policy"):
        diff = bank[name]
        path = np.cumsum(diff * gamma ** np.arange(diff.shape[1]), axis=1)
        cost = path[:, 9] < 0
        paid = cost & (path[:, -1] > 0)
        reverse = (path[:, 9] > 0) & (path[:, -1] < 0)
        means = [*path[:, [0, 9, 49, 99, -1]].mean(0), diff.sum(1).mean()]
        print(f"  {name:9}" + "".join(f"{v:8.3f}" for v in means)
              + f" {cost.sum():6} {paid.sum():7} {reverse.sum():7}")
        if name == "first":
            predicted = bank["sample_q"] > 0
            divergent = predicted & (bank["center_q"] < 0)
            print(f"  Sample favors action in {predicted.sum()} states. Center disagrees in {divergent.sum()} of these.")
            print(f"  {sum(predicted & cost)} predicted wins cost reward through step 10. "
                  f"{sum(predicted & paid)} recovered by step 448.")
            if divergent.any():
                print(f"  Mean realized gain on disagreements {path[divergent,-1].mean():.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampled")
    parser.add_argument("center")
    parser.add_argument("--start", type=parse_step, default=0)
    parser.add_argument("--stop", type=parse_step, default=8_000_000)
    parser.add_argument("--gamma", type=float, default=0.99)
    args = parser.parse_args()
    roots = [resolve(args.sampled), resolve(args.center)]
    runs = [RunScalars(p, tags=[RETURN_TAG]) for p in roots]
    stop = min(args.stop, *(run.max_step(RETURN_TAG) for run in runs))
    print(f"Matched steps {args.start} to {stop}. Gains are sampled minus center. Discount {args.gamma}.")
    for root in roots:
        describe(root, args.start, stop, args.gamma)
    a, b = [panels(p, "center", "npy", args.start, stop) for p in roots]
    for step in sorted(a.keys() & b.keys()):
        x, y = np.load(a[step]), np.load(b[step])
        print(f"  {step} held-out center returns {x.mean():.1f} vs {y.mean():.1f}, difference {(x-y).mean():+.1f}")
    for run in runs:
        steps, values = run.series(RETURN_TAG)
        scores = values[(steps > args.start) & (steps <= stop)]
        if len(scores):
            print(f"  {run.variant} mean training return {scores.mean():.1f} over {len(scores)} completed episodes")


if __name__ == "__main__":
    main()
