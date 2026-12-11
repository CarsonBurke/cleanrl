"""Create, queue and compare SepClip experiments from the repository root."""

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "sepclip_base_v5"
PROFILES = {"solo": (1, 8), "sweep": (6, 2)}


def trainer(name):
    if not re.fullmatch(r"[a-z][a-z0-9_]*_v[1-9][0-9]*", name):
        raise ValueError("Use a lowercase versioned name such as critic_memory_v1")
    return ROOT / "cleanrl" / f"ppo_continuous_action_{name}.py"


def create(name, hypothesis):
    target = trainer(name)
    source = trainer(BASE).read_text()
    body = source[source.index("import os\n") :]
    with target.open("x") as fp:
        fp.write(f"# {name} based on {BASE}.\n")
        fp.write("# Hypothesis: " + " ".join(hypothesis.split()) + "\n")
        fp.write("# Keep get_policy_and_value, the host mirror and the sampler in sync.\n")
        fp.write(body)
    return target


def command(args, extra):
    path = trainer(args.variant)
    if not path.is_file():
        raise ValueError(f"Missing trainer {path}")
    name = args.name or args.variant
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) or "__" in name:
        raise ValueError("Experiment names must be safe run directory components without '__'")
    for arg in extra:
        key = arg.partition("=")[0].replace("_", "-")
        if key in {"--seed", "--env-threads", "--exp-name", "--env-id", "--num-envs", "--total-timesteps"}:
            raise ValueError(f"{key} is set by the launcher")
    limit, threads = PROFILES[args.profile]
    return [
        "mlq",
        "submit",
        "--name",
        name,
        "--max-parallel-runs",
        str(limit),
        "--time-limit",
        args.time_limit,
        "--cwd",
        str(ROOT),
        "--env",
        "OMP_NUM_THREADS=1",
        "--env",
        "MKL_NUM_THREADS=1",
        "--env",
        "CLEANRL_ENV_SPIN=5000",
        "--",
        "bash",
        "-c",
        'time -p "$@"',
        "_",
        ".venv/bin/python",
        "-u",
        str(path.relative_to(ROOT)),
        "--env-id",
        args.env,
        "--num-envs",
        "16",
        "--exp-name",
        name,
        "--total-timesteps",
        "8000000",
        "--seed",
        "1",
        "--env-threads",
        str(threads),
        "--compile",
        "--compile-mode",
        "reduce-overhead",
        *extra,
    ]


def resolve_run(name, env):
    path = Path(name)
    if path.is_dir():
        return path
    prefix = f"{env}__{name}__1__"
    paths = [p for p in (ROOT / "runs").iterdir() if p.name.startswith(prefix) and p.is_dir()]
    if len(paths) != 1:
        raise ValueError(f"Found {len(paths)} runs for {name}. Pass the exact run directory.")
    return paths[0]


def timed_run(job):
    """Resolve the successful attempt by its actual start/end window, including reruns."""
    info = json.loads(subprocess.check_output(["mlq", "show", job, "--json"], text=True))
    if info["state"] != "succeeded" or Path(info["cwd"]).resolve() != ROOT:
        raise ValueError(f"Job {job} must have succeeded in {ROOT}")
    attempt = info["attempts"][-1]
    args = info["args"]
    prefix = "__".join(args[args.index(key) + 1] for key in ("--env-id", "--exp-name", "--seed")) + "__"
    first, last = (attempt[key] // 1000 for key in ("createdAt", "finishedAt"))
    paths = [
        p
        for p in (ROOT / "runs").iterdir()
        if p.is_dir()
        and p.name.startswith(prefix)
        and p.name[len(prefix) :].isdigit()
        and first <= int(p.name[len(prefix) :]) <= last
    ]
    if len(paths) != 1:
        raise ValueError(f"Expected one run for job {job}, found {len(paths)}")
    logs = subprocess.check_output(["mlq", "logs", job, "--stderr"], text=True)
    times = re.findall(r"^real\s+([0-9.]+)\s*$", logs, re.MULTILINE)
    if len(times) != 1 or float(times[0]) <= 0:
        raise ValueError(f"Expected one positive time -p measurement for job {job}")
    return paths[0], float(times[0])


def compare(reference, candidate, exact):
    if __package__:
        from ._runs import load_scalars
    else:
        from _runs import load_scalars
    import numpy as np

    if reference.name.split("__")[0] != candidate.name.split("__")[0]:
        raise ValueError("Compare runs on the same environment")
    a, b = load_scalars(reference), load_scalars(candidate)
    rates = []
    for path, data in ((reference, a), (candidate, b)):
        if not {"charts/SPS", "charts/episodic_return"} <= data.keys():
            raise ValueError(f"Missing trainer metrics in {path}")
        steps, sps = data["charts/SPS"]
        rates.append((int(steps[-1]), float(sps[-1])))
        phases = " ".join(
            f"{tag[7:-2]}={np.median(values) * 1000:.2f}ms"
            for tag, (_, values) in sorted(data.items())
            if tag.startswith("timing/") and tag.endswith("_s") and tag != "timing/warmup_s"
        )
        print(
            path.name,
            f"steps={steps[-1]} last20={data['charts/episodic_return'][1][-20:].mean():.2f}",
            f"trainer_SPS={sps[-1]:.0f}",
            phases,
        )
    if rates[0][0] != rates[1][0] or min(x[1] for x in rates) <= 0:
        raise ValueError("Need matching step counts and positive trainer rates")
    print(f"Trainer speedup {rates[1][1] / rates[0][1]:.3f}x")
    if exact:
        tags = sorted(
            tag
            for tag in a.keys() | b.keys()
            if not tag.startswith("timing/") and tag not in {"charts/SPS", "charts/interval_SPS"}
        )
        for tag in tags:
            if tag not in a or tag not in b:
                raise ValueError(f"Unpaired metric {tag}")
            for kind, left, right in zip(("steps", "values"), a[tag], b[tag]):
                if left.dtype != right.dtype or left.shape != right.shape or left.tobytes() != right.tobytes():
                    raise ValueError(f"Mismatch in {tag} {kind}")
        print(f"Matched {len(tags)} learning series bit for bit")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="operation", required=True)
    new = subs.add_parser("new", help="Copy the editable autograd base without overwriting existing files")
    new.add_argument("variant")
    new.add_argument("--hypothesis", required=True)
    submit = subs.add_parser("submit", help="Queue an 8M run. Append trainer options after --")
    submit.add_argument("variant")
    submit.add_argument("--profile", choices=PROFILES, default="solo")
    submit.add_argument("--name")
    submit.add_argument("--time-limit", default="30m")
    submit.add_argument("--dry-run", action="store_true")
    check = subs.add_parser("compare", help="Compare run directories or unique experiment names")
    check.add_argument("reference")
    check.add_argument("candidate")
    check.add_argument("--exact", action="store_true")
    check.add_argument(
        "--jobs", action="store_true", help="Use two timed mlq job IDs and report process wall time"
    )
    for p in (submit, check):
        p.add_argument("--env", choices=("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"), default="HalfCheetah-v4")
    argv = list(sys.argv[1:] if argv is None else argv)
    pos = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:pos])
    if pos < len(argv) and args.operation != "submit":
        parser.error("Only submit accepts trainer options")
    try:
        if args.operation == "new":
            print(create(args.variant, args.hypothesis))
        elif args.operation == "submit":
            cmd = command(args, argv[pos + 1 :])
            print(shlex.join(cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, cwd=ROOT, check=True)
        elif args.jobs:
            reference, before = timed_run(args.reference)
            candidate, after = timed_run(args.candidate)
            compare(reference, candidate, args.exact)
            print(f"Wall time {before:.2f}s -> {after:.2f}s ({before / after:.3f}x)")
        else:
            compare(resolve_run(args.reference, args.env), resolve_run(args.candidate, args.env), args.exact)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
