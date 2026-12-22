"""Top CUDA kernels of v7's compiled (uncaptured) learner step at K replicas: attributes the per-replica GPU cost.

Usage: python benchmarks/lesson_credit_v7/profile_step.py [--replicas 6] [--steps 200]
"""
import argparse

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from benchmarks.lesson_credit_v7.bench_captured_step import D, make_inputs, spaces, stage_v7
from cleanrl.shared.runtime import configure_runtime
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_lesson_credit_v7 as v7


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicas", type=int, default=6)
    parser.add_argument("--steps", type=int, default=200)
    cli = parser.parse_args()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    K = cli.replicas
    args = v7.validate_args(v7.Args(replicas=K, seed_groups=K, lesson_betas=(1.0,) * K, lesson_modes=("contrast",) * K,
                                    critic_parts=(0,) * K))
    agent = v7.build_agent(spaces(), [1 + i for i in range(K)], torch.device("cuda"), torch.float32)
    runner = v7.StepRunner(v7.StreamLearner(agent, args), "compiled", 16384)
    runner.begin(np.ones((K, D), np.float32))
    inputs = make_inputs(np.random.default_rng(0), K, 64)
    for i in range(50):
        stage_v7(runner, inputs[i % 64])
        runner.step()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for i in range(cli.steps):
            stage_v7(runner, inputs[i % 64])
            runner.step()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15, max_name_column_width=90))


if __name__ == "__main__":
    main()
