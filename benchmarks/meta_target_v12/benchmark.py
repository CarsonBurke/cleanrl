"""Throughput and whole-process GPU memory of meta_target_v12 configurations (a benchmark, not a training run).

Each configuration runs the real trainer (compiled, real env) in a fresh subprocess for --iterations rollouts after
phase warmup, while this process polls nvidia-smi for the child's whole-process memory. Reports end-to-end SPS,
the peak footprint and per-phase seconds per iteration (from the run's TensorBoard timing scalars).

    .venv/bin/python benchmarks/meta_target_v12/benchmark.py --iterations 12 --configs default keep_graph eval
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
SCRIPT = ROOT / "cleanrl/meta_target/ppo_continuous_action_meta_target_v12.py"
CONFIGS = {
    "default": [],  # N = 20 inner steps
    "n4": ["--meta-inner-steps", "4"],
    "keep_graph": ["--no-meta-recompute"],  # 24 GB+ at K = 4: OOM on a 32 GB card; small configs and tests only
    "k2": ["--num-students", "2"],
    "n10": ["--meta-inner-steps", "10"],
    "no_pred": ["--prediction-dim", "0"],
    "threads4": ["--env-threads", "4"],
    "eval": ["--num-students", "1", "--freeze-teacher"],
}


def process_memory_mib(pid):
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    total = 0
    for line in out.strip().splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) == 2 and fields[0].isdigit() and int(fields[0]) == pid:
            total += int(fields[1])
    return total


def timing_per_iteration(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    sps_events = accumulator.Scalars("charts/SPS")
    steps = [event.step for event in sps_events]
    walls = [event.wall_time for event in sps_events]
    # steady state: iterations after the third (excludes warmup and compilation); phases summed over them per iteration
    first = steps[2]
    iterations = sum(step > first for step in steps)
    phases = {}
    for tag in accumulator.Tags()["scalars"]:
        if tag.startswith("timing/"):
            phases[tag[len("timing/"):]] = sum(e.value for e in accumulator.Scalars(tag) if e.step > first) / iterations
    sps = [event.value for event in sps_events]
    steady = (steps[-1] - first) / (walls[-1] - walls[2])
    return phases, sps[-1], steady


def run(name, extra, iterations, workdir):
    num_students = int(extra[extra.index("--num-students") + 1]) if "--num-students" in extra else 4
    per_iteration = num_students * 16 * 1024
    total = 1000 * num_students * 16 + iterations * per_iteration
    command = [sys.executable, "-u", str(SCRIPT), "--exp-name", f"bench_v12_{name}", "--total-timesteps", str(total),
               "--seed", "1", *([] if "--env-threads" in extra else ["--env-threads", "2"]), "--teacher-save", os.path.join(workdir, f"{name}.pt"), *extra]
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
    run_dir = max((Path(workdir) / "runs").glob(f"*bench_v12_{name}*"), key=os.path.getmtime)
    phases, final_sps, steady_sps = timing_per_iteration(run_dir)
    return {"config": name, "args": extra, "peak_process_mib": peak[0], "final_sps": final_sps,
            "steady_sps": steady_sps, "wall_s": time.perf_counter() - started, "phase_s_per_iteration": phases}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--configs", nargs="+", default=["default", "eval"])
    parser.add_argument("--output", default=str(Path(__file__).with_name("results.json")))
    options = parser.parse_args()
    results = []
    with tempfile.TemporaryDirectory(prefix="bench_v12_", dir=ROOT / ".cache") as workdir:
        for name in options.configs:
            result = run(name, CONFIGS[name], options.iterations, workdir)
            print(json.dumps(result), flush=True)
            results.append(result)
    Path(options.output).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
