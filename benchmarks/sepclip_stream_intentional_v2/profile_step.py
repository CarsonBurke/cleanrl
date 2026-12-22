"""Where one Intentional step's time goes, on the real path and under whatever load the box has. Records load with results.

Passes (each over the same trainer and weights; submit through mlq, no learning signal here):
  loop     the real transition with every link timed, wall and CPU, split into dispatch / event record / sync
  gpu      GPU-side timestamps around each replay: execution as the GPU saw it, against what the host waited
  prefix   cumulative graphs ending after each phase of the step, tight replay; differences attribute the graph
  gap      the full graph, tight against separated by the real env's idle gap (a launch after idle may cost more)
  synth    the full graph on the benchmark's own synthetic input, the condition of the earlier 182-295 us figures
Result JSON goes to --out; graph dumps give kernel counts.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_v2 as trial
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime


def summary(values, unit=1e6):
    values = np.asarray(values, dtype=np.float64) * unit
    return {"mean": float(values.mean()), "p10": float(np.percentile(values, 10)), "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)), "p99": float(np.percentile(values, 99)), "min": float(values.min()),
            "n": int(values.size)}


def load_record():
    """Who else is on the box; contention is a condition of every figure here."""
    def query(*command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError) as error:
            return f"unavailable: {error}"
    status = query("mlq", "status")
    return {"time": time.strftime("%F %T"), "gpu": query("nvidia-smi", "--query-gpu=utilization.gpu,memory.used,clocks.sm,power.draw",
                                                         "--format=csv,noheader"),
            "compute_processes": query("nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader").count("\n") + 1,
            "mlq_running": sum(" running " in line for line in status.splitlines()), "loadavg": open("/proc/loadavg").read().strip()}


def real_loop(trainer, steps):
    """The transition, with its update split open. Same order as Trainer.transition, no diagnostics window."""
    names = ("sample", "env", "normalize", "stage", "dispatch", "event_record", "sync", "total")
    wall = {name: [] for name in names}
    cpu = {name: 0.0 for name in names}
    runner = trainer.runner
    stream = torch.cuda.current_stream(runner.device)
    clock, thread = time.perf_counter, time.thread_time
    process_start = time.process_time()
    wall_start = clock()
    logits = trainer.logits

    def mark(name, started, started_cpu):
        now, now_cpu = clock(), thread()
        wall[name].append(now - started)
        cpu[name] += now_cpu - started_cpu
        return now, now_cpu

    for _ in range(steps):
        first = now = clock()
        now_cpu = thread()
        native, host_action = trainer.sample_actions(logits, trainer.sampler)
        action = host_action.reshape((1,) + trainer.agent.action_shape)
        now, now_cpu = mark("sample", now, now_cpu)
        raw_obs, raw_reward, terms, truncs, infos = trainer.envs.step(action)
        now, now_cpu = mark("env", now, now_cpu)
        reward, next_obs, transition_obs = trial.normalize_transition(trainer.obs_norm, trainer.rew_norm, raw_obs, raw_reward,
                                                                      terms, truncs, infos)
        done = np.logical_or(terms, truncs)
        now, now_cpu = mark("normalize", now, now_cpu)
        runner.stage(next_obs[0], transition_obs[0], native[0], reward[0], float(terms[0]), float(done[0]))
        now, now_cpu = mark("stage", now, now_cpu)
        runner._graph.replay()
        now, now_cpu = mark("dispatch", now, now_cpu)
        runner._event.record(stream)
        now, now_cpu = mark("event_record", now, now_cpu)
        runner._event.synchronize()
        mark("sync", now, now_cpu)
        logits = runner.logits
        wall["total"].append(clock() - first)
    elapsed = clock() - wall_start
    trainer.logits = logits
    trainer.global_step += steps
    return {"wall_us": {name: summary(values) for name, values in wall.items() if values},
            "cpu_us_per_step": {name: value / steps * 1e6 for name, value in cpu.items() if name != "total"},
            "process_cpu_us_per_step": (time.process_time() - process_start) / steps * 1e6,
            "wall_us_per_step": elapsed / steps * 1e6, "sps": steps / elapsed}


def gpu_timestamps(runner, steps):
    """GPU's own clock between events bracketing each replay; a preempting context shows up inside it, hence p10 and min."""
    stream = torch.cuda.current_stream(runner.device)
    before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    gpu, host = [], []
    for _ in range(steps):
        started = time.perf_counter()
        before.record(stream)
        runner._graph.replay()
        after.record(stream)
        after.synchronize()
        host.append(time.perf_counter() - started)
        gpu.append(before.elapsed_time(after) * 1e-3)
    return {"gpu_us": summary(gpu), "host_us": summary(host), "host_minus_gpu_p50_us": float(np.median(host) - np.median(gpu)) * 1e6}


def replay_times(graph, stream, steps, gap_us=0.0):
    event = torch.cuda.Event()
    samples = []
    for _ in range(steps):
        started = time.perf_counter()
        graph()
        event.record(stream)
        event.synchronize()
        now = time.perf_counter()
        samples.append(now - started)
        if gap_us:
            while time.perf_counter() - now < gap_us * 1e-6:
                pass
    return summary(samples)


def capture(body, device):
    """A manual capture the way StepRunner does it: warm on a private stream, record, return graph."""
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(3):
            body()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)  # Instantiation otherwise frees what debug_dump reads, and it writes nothing.
    with torch.cuda.graph(graph, stream=stream), torch.no_grad():
        body()
    stream.synchronize()
    torch.cuda.current_stream(device).wait_stream(stream)
    return graph


def kernel_counts(graph, path):
    """Node kinds from CUDA's own dump of the graph."""
    graph.debug_dump(str(path))
    text = Path(path).read_text()
    kinds = re.findall(r'label="\{?([A-Z_]+)', text)
    names = re.findall(r"(?:nvkernels?|kernel)[^\\\"]*?(_?Z?[A-Za-z_0-9]{8,})", text)
    Path(path).unlink()
    counts = {}
    for kind in kinds:
        counts[kind] = counts.get(kind, 0) + 1
    return counts, len(names)


def prefix_bodies(runner):
    """Cumulative step prefixes, each returning everything it computed so that nothing is eliminated."""
    learner, static = runner.learner, runner.static
    d, a = runner.dim_x, runner.dim_a

    def unpack():
        return (static[:d][None], static[d:2 * d][None], static[2 * d:2 * d + a][None], static[2 * d + a], static[2 * d + a + 1],
                static[2 * d + a + 2])

    def td():
        x_next, x_transition, native, reward, terminated, done = unpack()
        return learner.td_error(x_transition, reward, terminated), native

    def grads():
        delta, native = td()
        return delta, native, learner.gradients(delta, native)

    def plans():
        delta, native = td()
        return delta, learner.plans(delta, native)

    def commit():
        delta, planned = plans()
        for label in trial.LABELS:
            learner.heads[label].commit(planned[label])
        return delta, planned

    def retract():
        delta, planned = commit()
        learner.agent.normalize_matrices()
        return delta, planned

    def advance():
        delta, planned = retract()
        x_next, *_, done = unpack()
        learner.advance(x_next, done)
        return delta, planned

    def row():
        x_next, x_transition, native, reward, terminated, done = unpack()
        return learner.step(x_next, x_transition, native, reward, terminated, done)

    return [("td_error_forward", td), ("gradients_vjp", grads), ("plan_math", plans), ("commit", commit), ("retract", retract),
            ("advance_two_forwards", advance), ("step_row", row)]


def prefix_pass(runner, steps, dump_dir):
    """Time differences of cumulative graphs. Parts are not independent kernels on a GPU, so differences are an attribution."""
    device, static, pinned = runner.device, runner.static, runner.pinned
    stream = torch.cuda.current_stream(device)
    saved = [t.clone() for t in runner.learner.state_tensors()]
    results = {}

    def timed(name, body):
        graph = capture(body, device)
        runner.learner.load_state_tensors(saved)
        results[name] = replay_times(graph.replay, stream, steps)
        results[name]["kernels"], results[name]["kernel_names"] = kernel_counts(graph, dump_dir / f"{name}.dot")
        runner.learner.load_state_tensors(saved)

    timed("00_empty_copy", lambda: static.copy_(pinned, non_blocking=True))
    for index, (name, fn) in enumerate(prefix_bodies(runner), 1):
        compiled = graph_compile(fn)

        def body(compiled=compiled):
            static.copy_(pinned, non_blocking=True)
            return compiled()
        timed(f"{index:02d}_{name}", body)
    results["whole_captured"] = replay_times(runner._graph.replay, stream, steps)
    results["whole_captured"]["kernels"] = None  # The runner's graph is not kept; step_row records the same body's counts.
    runner.learner.load_state_tensors(saved)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="a final_state.pt, so that the data and statistics are realistic")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    args = trial.validate_args(trial.Args(exp_name="profile", resume_from=options.checkpoint, env_threads=1, diag_interval_steps=0))
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    trainer = trial.Trainer(args, "profile")
    try:
        trainer.start()
        record = {"steps": options.steps, "checkpoint": options.checkpoint, "load_before": load_record()}
        real_loop(trainer, 500)  # Warm: the first replays after capture are not representative.
        record["loop_1"] = real_loop(trainer, options.steps)
        record["gpu_tight"] = gpu_timestamps(trainer.runner, options.steps)
        stream = torch.cuda.current_stream(trainer.runner.device)
        replay = trainer.runner._graph.replay
        record["gap"] = {f"{gap}us": replay_times(replay, stream, options.steps, gap_us=gap) for gap in (0, 40, 200)}
        record["load_mid"] = load_record()
        record["loop_2"] = real_loop(trainer, options.steps)
        prefix_steps = max(options.steps // 4, 500)
        record["prefix"] = prefix_pass(trainer.runner, prefix_steps, out.parent)
        record["loop_3"] = real_loop(trainer, options.steps)
        record["load_after"] = load_record()
        out.write_text(json.dumps(record, indent=1))
        for key in ("loop_1", "loop_2", "loop_3"):
            loop = record[key]
            print(key, f"{loop['wall_us_per_step']:.1f} us/step wall, {loop['process_cpu_us_per_step']:.1f} CPU us/step",
                  {name: round(value["p50"], 1) for name, value in loop["wall_us"].items()})
        print("gpu", record["gpu_tight"]["gpu_us"]["p50"], record["gpu_tight"]["gpu_us"]["min"], record["gpu_tight"]["host_us"]["p50"])
        print("gap", {name: round(value["p50"], 1) for name, value in record["gap"].items()})
        for name, value in record["prefix"].items():
            print(name, round(value["p50"], 1), round(value["min"], 1), value["kernels"])
    finally:
        trainer.envs.close()


if __name__ == "__main__":
    main()
