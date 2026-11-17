"""Population shape benchmark of meta_target v13-v15 (a benchmark, not a training run).

Each (K students, E envs, T steps) configuration runs the real trainer (compiled, CUDA-graphed, real env) in a fresh
subprocess for --windows meta windows after the first, while this process polls nvidia-smi for the child's
whole-process GPU memory. Lifetime budgets are rescaled per shape to 8M/4M/2M/1M env steps per student. Reports
steady SPS and meta-steps per wall-second (both between the first and last meta-step, so capture and compilation
are excluded), peak memory, per-phase seconds per iteration, and the run's meta diagnostics (window KL, clip
fractions, per-update KL cap).

    .venv/bin/python benchmarks/meta_target_v13/benchmark.py --shapes 8x8x512 4x16x256 16x4x512
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUDGETS = (8_000_000, 4_000_000, 2_000_000, 1_000_000)
DIAGNOSTICS = ("meta/window_kl", "meta/clip_fraction_high", "meta/clip_fraction_low", "update/kl_cap_fraction",
               "update/kl_old_new", "update/kl_predicted", "update/kl_requested")


def process_memory_mib(pid):
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    total = 0
    for line in out.strip().splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) == 2 and fields[0].isdigit() and int(fields[0]) == pid:
            total += int(fields[1])
    return total


def summarize(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    meta = accumulator.Scalars("meta/meta_steps")
    first = next(e for e in meta if e.value >= 1)
    last = next(e for e in meta if e.value == meta[-1].value)
    steps = last.value - first.value
    window = [first.step, last.step]
    seconds = last.wall_time - first.wall_time
    phases, iterations = {}, sum(first.step < e.step <= last.step for e in meta)
    tags = accumulator.Tags()["scalars"]
    for tag in tags:
        if tag.startswith("timing/"):
            phases[tag[len("timing/"):]] = sum(e.value for e in accumulator.Scalars(tag)
                                               if first.step < e.step <= last.step) / iterations
    diagnostics = {}
    for tag in DIAGNOSTICS:
        if tag in tags:
            values = [e.value for e in accumulator.Scalars(tag)]
            diagnostics[tag] = sum(values) / len(values)
    return {"meta_steps": steps, "meta_steps_per_s": steps / seconds, "steady_sps": (last.step - first.step) / seconds,
            "measured_steps": window, "phase_s_per_iteration": phases, "diagnostics": diagnostics}


def run(script, shape, windows, extra, workdir):
    students, envs, steps = shape
    per_update = envs * steps
    budgets = [str(round(b / per_update)) for b in BUDGETS]
    inner = 20
    iterations = (windows + 1) * inner + 2
    total = 1000 * students * envs + iterations * students * per_update
    name = f"{Path(script).stem}_{students}x{envs}x{steps}"
    command = [sys.executable, "-u", str(ROOT / script), "--exp-name", name, "--total-timesteps", str(total),
               "--seed", "1", "--env-threads", "2", "--compile", "--compile-mode", "reduce-overhead",
               "--num-students", str(students), "--num-envs", str(envs), "--num-steps", str(steps),
               "--lifetime-updates", *budgets, "--teacher-save", os.path.join(workdir, f"{name}.pt"), *extra]
    started = time.perf_counter()
    child = subprocess.Popen(command, cwd=workdir, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    peak = [0]

    def poll():
        while child.poll() is None:
            peak[0] = max(peak[0], process_memory_mib(child.pid))
            time.sleep(0.25)

    poller = threading.Thread(target=poll, daemon=True)
    poller.start()
    _, stderr = child.communicate()
    poller.join()
    if child.returncode:
        raise RuntimeError(f"{name} failed:\n{stderr[-4000:]}")
    run_dir = max((Path(workdir) / "runs").glob(f"*{name}*"), key=os.path.getmtime)
    return {"script": script, "shape": f"{students}x{envs}x{steps}", "samples_per_update": per_update,
            "lifetime_updates": budgets, "peak_process_mib": peak[0], "wall_s": time.perf_counter() - started,
            **summarize(run_dir)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", default="cleanrl/meta_target/ppo_continuous_action_meta_target_v13.py")
    parser.add_argument("--shapes", nargs="+", default=["8x8x512", "4x16x256", "16x4x512"])
    parser.add_argument("--windows", type=int, default=4, help="meta windows measured after the first")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="trainer args appended to every run")
    parser.add_argument("--output", default=str(Path(__file__).with_name("results.json")))
    options = parser.parse_args()
    results = []
    (ROOT / ".cache").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bench_meta_v13_", dir=ROOT / ".cache") as workdir:
        for shape in options.shapes:
            result = run(options.script, tuple(int(x) for x in shape.split("x")), options.windows, options.extra,
                         workdir)
            print(json.dumps(result), flush=True)
            results.append(result)
    Path(options.output).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
