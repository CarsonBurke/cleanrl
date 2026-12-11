"""Compare seed-1 SBOPO TensorBoard logs over matched, complete training intervals."""
import argparse
from pathlib import Path

from _runs import RETURN_TAG, RunScalars, find_runs, parse_step, run_timestamp
import numpy as np

PHASES = ("env", "rollout", "belief", "update")
UPDATE_TAGS = ("time/critic_s", "time/refit_s", "time/actor_s")
TAGS = ["charts/SPS", *(f"time/{phase}_s" for phase in PHASES)]


def read_run(root, env, name):
    matches = find_runs([root], [name], env_filter=env)
    matches = [d for d in matches if d.name == name or d.name.startswith(f"{env}__{name}__1__")]
    if not matches:
        raise SystemExit(f"No log for {name} in {root}")
    run = RunScalars(max(matches, key=run_timestamp), tags={*TAGS, *UPDATE_TAGS, RETURN_TAG})
    # A live event file can end partway through logging a rollout.
    steps = run.series(TAGS[0])[0]
    end = min(run.max_step(tag) for tag in TAGS)
    return run, steps[steps <= end]


def summarize(run, steps):
    if any(not np.array_equal(run.series(tag)[0][:len(steps)], steps) for tag in TAGS):
        raise SystemExit(f"Unmatched rollout boundaries in {run.run_dir.name}")

    def values(tag):
        return run.series(tag)[1][1:len(steps)]

    # SPS is truncated to an integer by the trainer. Reconstruct elapsed time
    # per rollout instead of averaging rates across differently timed rollouts.
    rates = values(TAGS[0])
    if not np.all(rates > 0):
        raise SystemExit(f"Invalid SPS in {run.run_dir.name}")
    elapsed = (np.diff(steps) / rates).sum()
    phases = np.array([values(tag).sum() for tag in TAGS[1:]])
    episodes, returns = run.series(RETURN_TAG)
    recent = returns[(episodes > steps[0]) & (episodes <= steps[-1])][-20:]
    score = f"{recent.mean():.1f}" if recent.size else "--"
    sps = (steps[-1] - steps[0]) / elapsed
    fractions = " ".join(f"{fraction:8.1%}" for fraction in phases / phases.sum())
    print(f"{sps:7.0f} {elapsed:8.1f} {phases[-1]/(len(steps)-1):8.3f} {fractions} {score:>9}  {run.run_dir.name}")
    if all(np.array_equal(run.series(tag)[0][:len(steps)], steps) for tag in UPDATE_TAGS):
        critic, refit, actor = (values(tag).mean() for tag in UPDATE_TAGS)
        print(f"        Update seconds per rollout   critic {critic:.3f}   refit {refit:.3f}   actor {actor:.3f}")
    return sps


def time_to_score(run, steps, targets):
    """First completed rollout with a trailing 20-episode return at the requested level."""
    episodes, returns = run.series(RETURN_TAG)
    elapsed = np.cumsum(np.diff(steps) / run.series(TAGS[0])[1][1:len(steps)])
    counts = np.searchsorted(episodes, steps[1:], side="right")
    cumulative = np.r_[0.0, returns.cumsum()]
    scores = (cumulative[counts] - cumulative[np.maximum(0, counts - 20)]) / 20
    for target in targets:
        hit = np.flatnonzero((counts >= 20) & (scores >= target))
        outcome = f"{elapsed[hit[0]]:.1f}s at {steps[hit[0]+1]} steps" if len(hit) else "not reached"
        print(f"  {run.variant}  return20 >= {target:g}  {outcome}")


def concurrent_rates(runs):
    """Compare only complete rollout intervals inside the common wall-clock range."""
    # RunScalars keeps step/value pairs. Only this optional report needs
    # TensorBoard's event timestamps, so avoid loading the protobufs otherwise.
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

    series = []
    for run, steps in runs:
        times = {}
        for path in sorted(run.run_dir.glob("events.out.tfevents.*")):
            for event in LegacyEventFileLoader(str(path)).Load():
                if any(value.tag == TAGS[0] for value in event.summary.value):
                    times[event.step] = event.wall_time
        stamps = np.array([times[step] for step in steps])
        if np.any(np.diff(stamps) <= 0):
            raise SystemExit(f"Nonmonotonic timestamps in {run.run_dir.name}")
        series.append((run, steps, stamps))
    start = max(times[0] for _, _, times in series)
    stop = min(times[-1] for _, _, times in series)
    if start >= stop:
        print("No shared wall-clock interval")
        return
    print(f"Common wall-clock span {stop-start:.1f}s, complete rollouts only")
    rates = []
    for run, steps, times in series:
        lo = np.searchsorted(times, start)
        hi = np.searchsorted(times, stop, side="right") - 1
        if hi <= lo:
            print("Not enough overlap for all runs")
            return
        rate = (steps[hi] - steps[lo]) / (times[hi] - times[lo])
        print(f"{rate:7.0f} SPS  {hi-lo:4d} rollouts  ({steps[lo]}, {steps[hi]}]  {run.variant}")
        rates.append(rate)
    if len(rates) == 2:
        print(f"Concurrent second / first SPS {rates[1]/rates[0]:.3f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", default=["sbopo_fast_pair_v4", "sbopo_fast_pair_fast_v1"],
                        help="Exact variant names (latest seed 1) or full run directory names")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--env", default="HalfCheetah-v4")
    parser.add_argument("--at", type=parse_step, help="Cap the common endpoint, e.g. 1M")
    parser.add_argument("--targets", nargs="+", type=float, help="Report estimated time to each trailing return")
    parser.add_argument("--overlap", action="store_true",
                        help="Also compare all overlapping wall time, independent of the matched step cap")
    args = parser.parse_args()
    runs = [read_run(args.runs_dir, args.env, name) for name in args.runs]
    steps = min((s for _, s in runs), key=len)
    if args.at is not None:
        steps = steps[steps <= args.at]
    if len(steps) < 2:
        raise SystemExit("Need at least two complete timed rollouts per run")
    print(f"Steps ({steps[0]}, {steps[-1]}], {len(steps)-1} rollouts. Phase shares use summed timers. Return averages up to 20 recent episodes.")
    print("    SPS  est sec upd s/it      env  rollout   belief   update return20  run")
    rates = [summarize(run, steps) for run, _ in runs]
    if len(rates) == 2:
        print(f"Second / first SPS {rates[1]/rates[0]:.3f}x")
    if args.targets:
        print(f"Time after step {steps[0]} through matched step {steps[-1]}")
        for run, _ in runs:
            time_to_score(run, steps, args.targets)
    if args.overlap:
        concurrent_rates(runs)
    print("TensorBoard does not record competing jobs. Verify comparable load in mlq.")


if __name__ == "__main__":
    main()
