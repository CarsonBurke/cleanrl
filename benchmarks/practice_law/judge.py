"""Held-out scores from the tables of compare.py. Constants are chosen by mean log score on the fitting runs only.

.venv/bin/python benchmarks/practice_law/judge.py
"""
import sys

import numpy as np
from compare import CASES, FOLDER, LAWS, settings

task = np.array([c["task"] for c in CASES])
family = np.array([c["family"] for c in CASES])
run = np.array([c["run"] for c in CASES])
start = np.array([c["start"] for c in CASES])
FAMILIES = sorted(set(family))


def mean_by_family(x, keep):
    """x: (cases, ...) with nan where the run was too short: mean within run, then family, then over families. Also the family means."""
    out = []
    for f in FAMILIES:
        runs = [np.nanmean(x[(run == r)], 0) for r in sorted(set(run[keep & (family == f)]))]
        out.append(np.nanmean(runs, 0) if runs else np.full(x.shape[1:], np.nan))
    return np.nanmean(out, 0), np.array(out)


def held_out(table, fold, by=0):
    """Scores of every case under constants chosen without its family, and for fold 'task' also without its task. (cases, slot, score)"""
    out, chosen = np.empty(table.shape[:1] + table.shape[2:]), {}
    each = np.nanmean(table[..., by], 2) * (1 if by == 0 else -1)  # (case, setting)
    for f in FAMILIES:
        for t in sorted(set(task)):
            test = (family == f) & (task == t)
            if not test.any():
                continue
            fit = (family != f) & ((task != t) if fold == "task" else True)
            best = np.argmax(mean_by_family(each, fit)[0])
            out[test], chosen[f, t] = table[test, best], best
    return out, chosen


def boot(diff, rng):
    d = diff[np.isfinite(diff)]
    return np.quantile(d[rng.integers(len(d), size=(4000, len(d)))].mean(1), [0.05, 0.95])


def main():
    names = [n for n in LAWS if (FOLDER / f"score_{n}.npy").exists()]
    refs = sys.argv[1:] or ["stay", "log_slope"]
    everyone = np.ones(len(CASES), bool)
    print(len(set(run)), "runs", len(CASES), "cases", len(FAMILIES), "families. Columns x2 x4 x10 rest | all; [90% interval of the difference to a reference]")
    for fold in ("family", "task"):
        tables = {n: np.load(FOLDER / f"score_{n}.npy") for n in names}
        logs, crps = ({n: held_out(tables[n], fold, by) for n in names} for by in (0, 1))
        each_log = {n: mean_by_family(np.nanmean(logs[n][0][..., 0], 1), everyone)[1] for n in names}
        each_crps = {n: 100 * mean_by_family(np.nanmean(crps[n][0][..., 1], 1), everyone)[1] for n in names}
        gap = lambda each, n, r: " ".join(f"{v:.2f}" if abs(v) < 1 else f"{v:.1f}" for v in boot(each[n] - each[r], np.random.default_rng(0)))  # noqa: E731
        print(f"\n== held-out {fold}: LOG SCORE, constants by log score; share of truths in the 50% and 90% interval, mean place")
        for n in names:
            s = logs[n][0]
            place = s[..., 2]
            inside = np.stack([np.where(np.isnan(place), np.nan, abs(place - 0.5) < w / 2) for w in (0.5, 0.9)] + [place], -1)
            a, p = mean_by_family(s[..., 0], everyone)[0], mean_by_family(np.nanmean(inside, 1), everyone)[0]
            print(f"{n:15s} {a.round(2)} | {each_log[n].mean():.2f}  {p.round(2)}", " ".join(f"-{r} [{gap(each_log, n, r)}]" for r in refs))
        print(f"== held-out {fold}: CRPS in % of final pay, constants by CRPS")
        for n in names:
            a = 100 * mean_by_family(crps[n][0][..., 1], everyone)[0]
            print(f"{n:15s} {a.round(1)} | {each_crps[n].mean():.1f} ", " ".join(f"-{r} [{gap(each_crps, n, r)}]" for r in refs))
        print("== lean, constants by log score: truth less mean forecast, % of final pay | ln(truth / median forecast); + too slow, - too fast")
        for n in names:
            s = logs[n][0]
            print(f"{n:15s} {(100 * mean_by_family(s[..., 3], everyone)[0]).round(0)} | {mean_by_family(s[..., 4], everyone)[0].round(2)}")
        for by, got in (("log", logs), ("CRPS", crps)):
            for n in names:
                picks = list(got[n][1].values())
                top = max(set(picks), key=picks.count)
                print(f"   {by} {n}: {settings(n)[top]} in {picks.count(top)} of {len(picks)}")
    print("\n== constants on all runs")
    for n in names:
        for by in (0, 1):
            score = mean_by_family(np.nanmean(tables[n][..., by], 2) * (1 if by == 0 else -1), everyone)[0]
            print(f"   {n} by {('log', 'CRPS')[by]}: {settings(n)[np.argmax(score)]} {score.max():.3f}")


if __name__ == "__main__":
    import warnings

    warnings.simplefilter("ignore")
    main()
