"""Per-iteration timing of short meta-writer trainer runs (slot-0 run dirs), medians after a compile warmup.

    .venv/bin/python benchmarks/meta_writer_v10/summarize_bench.py runs/HalfCheetah-v4__mw10bench_* [--skip 8]

Wall per iteration is the step delta of interval SPS; `meta` is meta_update_wall_s (serial: inside the
iteration; overlapped: on the worker, hidden behind the rollout except for meta_wait).
"""

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from _runs import load_scalars  # noqa: E402

PHASES = ("env", "rollout", "meta_wait", "update", "write", "meta_serial")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--skip", type=int, default=8, help="iterations dropped for compile warmup")
    cli = parser.parse_args()
    for run in map(Path, cli.runs):
        scalars = load_scalars(run)
        steps, sps = scalars["charts/interval_SPS"]
        per_iteration = 16 * 1024  # slot steps per iteration (E x T)
        wall = [per_iteration / v for v in sps[cli.skip:]]
        row = {"iterations": len(sps), "wall_s": statistics.median(wall),
               "slot_sps": statistics.median(sps[cli.skip:])}
        for phase in PHASES:
            tag = f"timing/{phase}_s"
            if tag in scalars:
                row[phase] = statistics.median(scalars[tag][1][cli.skip:])
        if "timing/meta_update_wall_s" in scalars:
            row["meta"] = statistics.median(scalars["timing/meta_update_wall_s"][1][cli.skip:])
        if "perf/cuda_max_reserved_gib" in scalars:
            row["reserved_gib"] = float(scalars["perf/cuda_max_reserved_gib"][1][-1])
        if "meta/recompute_logp_error_max" in scalars:
            row["recompute_err_max"] = float(max(scalars["meta/recompute_logp_error_max"][1]))
        print(run.name, " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
