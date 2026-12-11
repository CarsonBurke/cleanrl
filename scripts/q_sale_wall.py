"""Compare time to reward thresholds in Q-SALE runs, including incomplete jobs.

Usage: .venv/bin/python scripts/q_sale_wall.py 699 700 704 706 707
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

if __package__:
    from ._runs import load_scalars
else:
    from _runs import load_scalars


def crossings(rewards, rates, thresholds, window=20):
    """First completed iteration with a trailing mean above each threshold."""
    if window < 1:
        raise ValueError("episode window must be positive")
    steps, values = rewards
    ends, sps = rates
    if len(steps) < window or not len(ends):
        return {}
    if np.any(sps <= 0) or np.any(np.diff(ends) <= 0) or np.any(np.diff(steps) < 0):
        raise ValueError("expected one uninterrupted run with cumulative SPS")
    elapsed = ends / sps
    counts = np.searchsorted(steps, ends, side="right")
    full = counts >= window
    means = np.convolve(values, np.ones(window) / window, mode="valid")
    result = {}
    for threshold in thresholds:
        hits = np.flatnonzero(means[counts[full] - window] >= threshold)
        if len(hits):
            i = hits[0]
            result[threshold] = (int(ends[full][i]), float(elapsed[full][i]))
    return result


def load_job(job):
    info = json.loads(
        subprocess.check_output(["mlq", "show", str(job), "--json"], text=True)
    )
    if not info["attempts"]:
        return None
    attempt = info["attempts"][-1]
    args = info["args"]
    prefix = "__".join(
        args[args.index(key) + 1] for key in ("--env-id", "--exp-name", "--seed")
    )
    lower = attempt["createdAt"] // 1000
    upper = (attempt.get("finishedAt") or 2**63) // 1000
    matches = [
        p
        for p in (Path(info["cwd"]) / "runs").glob(prefix + "__*")
        if lower <= int(p.name.rsplit("__", 1)[1]) <= upper
    ]
    if not matches and info["state"] in {"starting", "running"}:
        return None
    if len(matches) != 1:
        raise ValueError(f"expected one run for job {job}, found {matches}")
    return info["name"], load_scalars(
        matches[0], {"charts/episodic_return", "charts/SPS"}
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", type=int)
    p.add_argument(
        "--thresholds",
        nargs="+",
        type=int,
        default=[4000, 8000, 10000, 12000, 14000, 16000],
    )
    p.add_argument("--window", type=int, default=20)
    args = p.parse_args()
    print(
        f"Trainer seconds to trailing-{args.window} return at rollout end, including compilation after timer start"
    )
    print(
        "job   name                          steps  elapsed",
        *(f"{v:>7}" for v in args.thresholds),
    )
    for job in args.jobs:
        job_data = load_job(job)
        if (
            not job_data
            or not {"charts/SPS", "charts/episodic_return"} <= job_data[1].keys()
        ):
            print(f"{job}   no completed rollout")
            continue
        name, data = job_data
        rates = data["charts/SPS"]
        values = crossings(
            data["charts/episodic_return"], rates, args.thresholds, args.window
        )
        total = rates[0][-1]
        print(
            f"{job:<5} {name:<25} {total:8} {total / rates[1][-1]:8.1f}",
            *(
                f"{values[v][1]:7.1f}" if v in values else "      -"
                for v in args.thresholds
            ),
        )


if __name__ == "__main__":
    main()
