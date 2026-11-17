#!/usr/bin/env python
"""RTU update-matrix arms for docs/rtu-mechanism-audit-20261101.md: submit through mlq, or report them.

    scripts/audit_rtu_matrix.py submit P128 B0
    scripts/audit_rtu_matrix.py report [--steps 2M,4M,6M,8M]
    scripts/audit_rtu_matrix.py diag TAG [TAG ...]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from _runs import find_runs, latest_per_variant, load_scalars, parse_run_name, parse_steps  # noqa: E402

SCRIPT = "cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v4.py"
BASE = ("--env-id HalfCheetah-v4 --num-envs 16 --total-timesteps 8000000 --seed 1 --env-threads 2 "
        "--no-norm-adv --no-clip-vloss --clip-coef-upper 0.2 --compile --compile-mode reduce-overhead").split()
RETURN = "charts/episodic_return"


def cell(num_steps, minibatches, epochs, lr=0.0024, order="shuffled"):
    return [f"--num-steps={num_steps}", f"--num-minibatches={minibatches}", f"--update-epochs={epochs}",
            f"--learning-rate={lr}", f"--minibatch-order={order}"]


# Cells of docs/research-queue-20261101.md section B. Each runs a control and an RTU arm that differ only in --history.
CELLS = {
    # First matrix, from docs/rtu-tpc-independent-review-20261101.md section 2.
    "A": cell(1024, 1, 10),
    "B": cell(1024, 4, 10),
    "C": cell(256, 1, 10),
    # Second stage, only to separate an effect the first matrix finds.
    # A to B closed the gap. With A and B these make a 2x2 of batch size by optimizer steps per rollout.
    "O40": cell(1024, 1, 40),
    "M4E3": cell(1024, 4, 3),
    "B0": cell(1024, 1, 10),
    "M2": cell(1024, 2, 5),
    "M10": cell(1024, 10, 1),
    "O80": cell(1024, 1, 80),
    "O80M": cell(1024, 8, 10),
    "F512": cell(512, 1, 5),
    "C2": cell(1024, 2, 5, order="contiguous"),
    "L1": cell(1024, 8, 10, lr=0.0003),
    "P128": cell(128, 1, 10),
}
# RTU only: the control has no recurrent state.
EXTRA = {
    "B0_refreshed": CELLS["B0"] + ["--history=rtrl", "--epoch-state=refreshed"],
    "M2_refreshed": CELLS["M2"] + ["--history=rtrl", "--epoch-state=refreshed"],
}
PHASES = ((0, 1e6), (1e6, 3e6), (3e6, 6e6), (6e6, 8.1e6))


def arms(names):
    for name in names:
        if name in EXTRA:
            yield f"rtuaudit_{name}", EXTRA[name]
        elif name.endswith("_critic"):
            yield f"rtuaudit_{name}", CELLS[name.removesuffix("_critic")] + ["--history=rtrl", "--recurrent-heads=critic"]
        else:
            yield f"rtuaudit_{name}_off", CELLS[name] + ["--history=off"]
            yield f"rtuaudit_{name}_rtu", CELLS[name] + ["--history=rtrl"]


def submit(names, total=None):
    for name, flags in arms(names):
        if total is not None:  # Throughput measurement: reported as cost, never as learning evidence.
            name, flags = name.replace("rtuaudit_", "rtuaudit_cost_"), flags + [f"--total-timesteps={total}", "--no-ablation-eval"]
        command = ["mlq", "submit", "--name", name, "--max-parallel-runs", "6", "--time-limit", "15m", "--cwd", str(Path.cwd()),
                   "--env", "OMP_NUM_THREADS=1", "--env", "MKL_NUM_THREADS=1", "--env", "CLEANRL_ENV_SPIN=5000", "--",
                   ".venv/bin/python", "-u", SCRIPT, *BASE, f"--exp-name={name}", *flags]
        print(subprocess.run(command, capture_output=True, text=True, check=True).stdout.splitlines()[0])


def latest():
    runs = latest_per_variant(find_runs([Path("runs")], ["rtuaudit_"], "HalfCheetah-v4"))
    return {parse_run_name(run.name)[1]: run for run in runs if "rtuaudit_cost_" not in run.name}


def windowed(steps, values, at, half=2e5):
    chosen = values[np.abs(steps - at) <= half]
    return float(chosen.mean()) if chosen.size else float("nan")


def report(marks):
    runs = latest()
    scores = {}
    for name, run in sorted(runs.items()):
        steps, values = load_scalars(run, {RETURN}).get(RETURN, (np.array([]), np.array([])))
        if not steps.size:
            continue
        last = float(values[-20:].mean())
        scores[name] = last
        row = " ".join(f"{windowed(steps, values, m):7.0f}" for m in marks)
        print(f"{name:32s} last20 {last:7.0f}  reached {int(steps[-1]):8d}  {row}")
    print("\nRTU minus control (last 20; differences count only beyond 469 across cells):")
    for name in CELLS:
        if {f"rtuaudit_{name}_off", f"rtuaudit_{name}_rtu"} <= scores.keys():
            gap = scores[f"rtuaudit_{name}_rtu"] - scores[f"rtuaudit_{name}_off"]
            print(f"  {name:6s} {gap:8.0f}")


def diag(tags):
    for name, run in sorted(latest().items()):
        data = load_scalars(run, set(tags))
        rows = []
        for tag in tags:
            steps, values = data.get(tag, (np.array([]), np.array([])))
            if steps.size:
                means = [values[(steps >= a) & (steps < b)] for a, b in PHASES]
                rows.append(f"{tag.split('/')[-1]} " + " ".join(f"{m.mean():.4g}" if m.size else "-" for m in means))
        if rows:
            print(f"{name}\n  " + "\n  ".join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    submitter = sub.add_parser("submit")
    submitter.add_argument("cells", nargs="+")
    submitter.add_argument("--cost-steps", type=int)
    sub.add_parser("report").add_argument("--steps", default="2M,4M,6M,8M")
    sub.add_parser("diag").add_argument("tags", nargs="+")
    args = parser.parse_args()
    if args.action == "submit":
        submit(args.cells, args.cost_steps)
    elif args.action == "report":
        report(parse_steps(args.steps))
    else:
        diag(args.tags)


if __name__ == "__main__":
    main()
