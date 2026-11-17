"""Per-step host actor cost for meta_writer's per-env-weights actor: NumPy (v3) vs fused native.

Measures wall (perf_counter) and main-thread CPU (thread_time) per call, median of
several rounds with the variants interleaved so box contention hits all of them alike.
Also times the fused Beta sampler at the same width, for the rest of the "rollout" phase.

    .venv/bin/python -u benchmarks/meta_writer_fast/bench_actor.py [--envs 64] [--calls 2000]
"""

import argparse
import statistics
import time

import numpy as np
import torch

from cleanrl.shared.host_population_actor import FusedPopulationActor, NumpyPopulationActor
from cleanrl.shared.sampling import make_beta_sampler

OBS, ACT, HIDDEN, WIDTH = 17, 6, 43, 64


def weights(n, seed=0):
    g = torch.Generator().manual_seed(seed)

    def rows(*shape):
        return torch.nn.functional.normalize(torch.randn(*shape, generator=g), dim=-1)

    return {"first_gate": rows(n, HIDDEN, OBS), "first_up": rows(n, HIDDEN, OBS),
            "first_down": rows(n, HIDDEN, WIDTH), "second_gate": rows(n, HIDDEN, WIDTH),
            "second_up": rows(n, HIDDEN, WIDTH), "second_down": rows(n, HIDDEN, WIDTH),
            "head": rows(n, 2 * ACT, WIDTH), "log_gain": 0.3 * torch.randn(n, 2 * ACT, generator=g),
            "bias": 0.5 * torch.randn(n, 2 * ACT, generator=g)}


def timed(fn, observations, calls):
    wall, cpu = time.perf_counter(), time.thread_time()
    for i in range(calls):
        fn(observations[i % len(observations)])
    return (time.perf_counter() - wall) / calls * 1e6, (time.thread_time() - cpu) / calls * 1e6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--calls", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    n, half = args.envs, args.envs // 2
    w = weights(n)
    numpy_actor, fused = NumpyPopulationActor(n), FusedPopulationActor(n, OBS, 2 * ACT, HIDDEN, WIDTH)
    numpy_actor.load(w)
    fused.load(w)
    rng = np.random.default_rng(0)
    observations = [np.clip(rng.standard_normal((n, OBS)), -10, 10).astype(np.float32) for _ in range(64)]
    halves = [(np.ascontiguousarray(o[:half]), np.ascontiguousarray(o[half:])) for o in observations]
    worst = max(float(np.abs(fused(o) - numpy_actor(o)).max()) for o in observations)
    sampler = make_beta_sampler(n, ACT, -np.ones(ACT, np.float32), np.ones(ACT, np.float32))
    logits = [numpy_actor(o) for o in observations]
    draw_rng = np.random.default_rng(1)

    def two_halves(pair):  # as the pipelined rollout issues them
        fused.forward_rows(pair[0], 0)
        fused.forward_rows(pair[1], half)

    cases = {
        "numpy_v3": (numpy_actor, observations, args.calls // 4),
        "fused": (fused, observations, args.calls),
        "fused_2x_half": (two_halves, halves, args.calls),
        "beta_sampler": (lambda z: sampler(z, draw_rng), logits, args.calls),
    }
    results = {name: [] for name in cases}
    for _ in range(args.rounds):
        for name, (fn, inputs, calls) in cases.items():
            results[name].append(timed(fn, inputs, calls))
    print(f"envs={n} obs={OBS} logits={2 * ACT} hidden={HIDDEN} width={WIDTH} "
          f"weights={fused.stride * n * 4 / 2**20:.2f} MiB packed; fused vs numpy max|dy|={worst:.2e}")
    print(f"{'variant':<16}{'wall us/call':>14}{'cpu us/call':>14}   (median of {args.rounds} rounds)")
    base = statistics.median(r[0] for r in results["numpy_v3"])
    for name, rounds in results.items():
        wall = statistics.median(r[0] for r in rounds)
        cpu = statistics.median(r[1] for r in rounds)
        speed = f"  {base / wall:5.1f}x vs numpy" if name.startswith("fused") else ""
        print(f"{name:<16}{wall:>14.1f}{cpu:>14.1f}{speed}")


if __name__ == "__main__":
    main()
