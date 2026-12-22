"""Per-step cost of v6's captured learner step at K replicas, against v3's one-stream graph. Synthetic inputs, no env, no training.

Two numbers per K, on HalfCheetah shapes (obs 17, act 6), FP32:
  host_us   stage + replay + event wait, as the trainer pays it per step (includes the H2D/D2H copies and one sync);
  gpu_us    back-to-back replays timed by CUDA events, i.e. the graph's device time without host latency.
Usage: python benchmarks/stream_update_credit_v6/bench_captured_step.py [--replicas 1 8 16] [--steps 3000]
"""
import argparse
import json
import os
import time
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_v3 as v3
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_update_credit_v6 as v6

D, A = 17, 6


def spaces():
    return SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                           single_action_space=gym.spaces.Box(-1.0, 1.0, (A,)))


def make_inputs(rng, rows, count):
    return [(rng.normal(size=(rows, D)).astype(np.float32), rng.normal(size=(rows, D)).astype(np.float32),
             rng.uniform(0.01, 0.99, size=(rows, A)).astype(np.float32), rng.normal(size=rows).astype(np.float32) * 0.3,
             np.zeros(rows, np.float32), (rng.uniform(size=rows) < 1e-3).astype(np.float32)) for _ in range(count)]


def time_runner(runner, stage, rows, steps):
    rng = np.random.default_rng(0)
    inputs = make_inputs(rng, rows, 64)
    for i in range(200):
        stage(runner, inputs[i % 64])
        runner.step()
    start = time.perf_counter()
    for i in range(steps):
        stage(runner, inputs[i % 64])
        runner.step()
    host_us = (time.perf_counter() - start) / steps * 1e6
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(steps):
        runner._graph.replay()
    end.record()
    end.synchronize()
    return host_us, begin.elapsed_time(end) / steps * 1e3


def stage_v6(runner, item):
    runner.stage(*item)


def stage_v3(runner, item):
    x_next, x_transition, native, reward, terminated, done = item
    runner.stage(x_next[0], x_transition[0], native[0], float(reward[0]), float(terminated[0]), float(done[0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicas", type=int, nargs="+", default=[1, 8, 16])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--out", default="benchmarks/stream_update_credit_v6/results/captured_step.json")
    cli = parser.parse_args()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    results = {}
    torch.manual_seed(1)
    agent = v3.Agent(spaces()).to("cuda")
    agent.normalize_matrices()
    runner = v3.StepRunner(v3.StreamLearner(agent, v3.Args()), "captured", 16384)
    runner.begin(np.ones((1, D), np.float32))
    host, gpu = time_runner(runner, stage_v3, 1, cli.steps)
    results["v3"] = {"host_us": host, "gpu_us": gpu}
    print(f"v3      host {host:7.1f} us/step  gpu {gpu:7.1f} us/step", flush=True)
    for K in cli.replicas:
        betas = tuple(0.5 for _ in range(K))
        rhos = tuple(0.99 for _ in range(K))
        args = v6.validate_args(v6.Args(replicas=K, credit_betas=betas, credit_rhos=rhos))
        agent = v6.build_agent(spaces(), [1 + i for i in range(K)], torch.device("cuda"), torch.float32)
        runner = v6.StepRunner(v6.StreamLearner(agent, args), "captured", 16384)
        runner.begin(np.ones((K, D), np.float32))
        host, gpu = time_runner(runner, stage_v6, K, cli.steps)
        results[f"v6_K{K}"] = {"host_us": host, "gpu_us": gpu, "host_us_per_replica_step": host / K}
        print(f"v6 K={K:<3d} host {host:7.1f} us/step  gpu {gpu:7.1f} us/step  ({host / K:6.1f} us per replica-step)", flush=True)
    os.makedirs(os.path.dirname(cli.out), exist_ok=True)
    with open(cli.out, "w") as handle:
        json.dump({"device": torch.cuda.get_device_name(), "steps": cli.steps, "results": results}, handle, indent=2)


if __name__ == "__main__":
    main()
