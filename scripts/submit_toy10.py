"""Submit fixed-step Toy10 experiments with resource-based mlq admission.

Concurrency defaults to auto: these learning comparisons do not require an
isolated machine. RAM/VRAM declarations still govern admission. Main-stage
defaults allow for the full three-plant sweep; per-plant runs can use --vram 6G.
Adjust resource budgets when increasing the model or lifetime batch size.

Example:
  .venv/bin/python scripts/submit_toy10.py --stage main --vram 6G \
      --name toy10-main-a0.9 -- --a 0.9 --ent 0.01 --tag _a0.9
"""

import argparse
import math
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
TOY_SCRIPT = ROOT / "benchmarks/improvement_toys_v1/integrator_commitment.py"


def concurrency(value):
    if value == "auto":
        return value
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected auto or a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("expected auto or a positive integer")
    return str(number)


def cpus(value):
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive CPU count") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive CPU count")
    return f"{number:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    # The experiment owns stage validation. Forward new stages (such as controls)
    # without a duplicated whitelist forcing callers back to ad-hoc submissions.
    parser.add_argument("--stage", default="main", help="experiment stage, e.g. main, controls, dither or selftest")
    parser.add_argument("--name", help="queue name; defaults to toy10-STAGE")
    parser.add_argument("--max-parallel-runs", type=concurrency, default="auto")
    parser.add_argument("--memory", default="4G", help="host RAM cap")
    parser.add_argument("--vram", help="expected VRAM; default 2G for dither/selftest, 12G otherwise")
    parser.add_argument("--cpus", type=cpus, default="4")
    parser.add_argument("--priority", type=int)
    parser.add_argument("--time-limit")
    parser.add_argument("--after-success", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true", help="print the command without submitting")
    parser.add_argument("toy_args", nargs=argparse.REMAINDER, help="Toy10 arguments after --")
    args = parser.parse_args()
    if not TOY_SCRIPT.is_file():
        parser.error(f"Toy10 script does not exist: {TOY_SCRIPT}")
    extra = args.toy_args
    if extra and extra[0] == "--":
        extra = extra[1:]
    for token in extra:
        if token.split("=", 1)[0] == "--stage":
            parser.error("set --stage before -- so the submission budget matches the stage")
    command = [
        "mlq", "submit", "--name", args.name or f"toy10-{args.stage}",
        "--memory", args.memory, "--vram", args.vram or ("2G" if args.stage in {"dither", "selftest"} else "12G"),
        "--cpus", args.cpus, "--cwd", str(ROOT),
    ]
    # Omitting the submission cap selects daemon-managed admission. The public
    # set-max-parallel-runs command also accepts the spelling "auto" for edits.
    if args.max_parallel_runs != "auto":
        command.extend(["--max-parallel-runs", args.max_parallel_runs])
    if args.priority is not None:
        command.extend(["--priority", str(args.priority)])
    if args.time_limit is not None:
        command.extend(["--time-limit", args.time_limit])
    for job in args.after_success:
        command.extend(["--after-success", job])
    command.extend([
        "--", str(ROOT / ".venv/bin/python"), "-u", str(TOY_SCRIPT), "--stage", args.stage, *extra,
    ])
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
