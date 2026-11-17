"""Per-step rollout loop cost (env + actor + Beta sampler + normalization), sequential vs pipelined.

Variants, all on the same env count / physics thread budget:
  env_only      native physics + bookkeeping with fixed actions (the physics floor)
  seq_numpy     meta_writer_v3's loop: NumPy population actor, one vector env
  seq_fused     the same loop with the fused population actor
  pipe2_fused   PipelinedRollout, 2 env groups on one shared pool (fused actor)
  pipe4_fused   PipelinedRollout, 4 env groups
  pipe2_numpy   PipelinedRollout with the NumPy actor (overlap with a heavy actor)
  pipe2_fused_t+1  pipe2_fused with threads + 1 pool workers (8 helpers + the main thread)

Reports per-step wall time and process CPU time (all threads: what a busy box pays),
median over rounds with the variants interleaved.

    .venv/bin/python -u benchmarks/meta_writer_fast/bench_rollout.py [--envs 64] [--threads 8]
"""

import argparse
import os
import statistics
import time

import numpy as np

from cleanrl.shared.host_population_actor import FusedPopulationActor, NumpyPopulationActor
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.pipelined_rollout import (
    GroupedBetaPolicy, PipelinedRollout, SplitObsNorm, SplitRewardNorm, make_split_mujoco_vector_env,
)
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm
from bench_actor import ACT, HIDDEN, OBS, WIDTH, weights


def make_actor(kind, n, w):
    actor = FusedPopulationActor(n, OBS, 2 * ACT, HIDDEN, WIDTH) if kind == "fused" else NumpyPopulationActor(n)
    actor.load(w)
    return actor


class Sequential:
    def __init__(self, env_id, n, threads, kind, w, env_only=False):
        self.envs = make_mujoco_vector_env(env_id, n, backend="native", num_threads=threads)
        space = self.envs.single_action_space
        self.actor, self.env_only = make_actor(kind, n, w), env_only
        self.sampler = make_beta_sampler(n, ACT, space.low, space.high)
        self.rng = np.random.default_rng(1)
        self.obs_norm, self.rew_norm = VectorObsNorm(n, (OBS,)), VectorRewardNorm(n, 0.99)
        self.next_obs = self.obs_norm.normalize(self.envs.reset(seed=1)[0])
        self.fixed = np.zeros((n, ACT), dtype=np.float32)

    def run(self, steps):
        for _ in range(steps):
            if self.env_only:
                action = self.fixed
            else:
                native, action = self.sampler(self.actor(self.next_obs), self.rng)
            raw_obs, raw_reward, terms, truncs, infos = self.envs.step(action)
            self.rew_norm.normalize(raw_reward, terms)
            self.next_obs, _ = self.obs_norm.normalize_step(raw_obs, terms, truncs, infos)

    def close(self):
        self.envs.close()


class Pipelined:
    def __init__(self, env_id, n, threads, kind, w, groups):
        self.envs = make_split_mujoco_vector_env(env_id, n, num_groups=groups, num_threads=threads)
        space = self.envs.single_action_space
        self.actor = make_actor(kind, n, w)
        policy = GroupedBetaPolicy(self.actor, np.random.default_rng(1), self.envs.bounds, ACT, space.low, space.high)
        obs_norm = SplitObsNorm(self.envs.group_sizes, (OBS,))
        self.rollout = PipelinedRollout(self.envs, policy, obs_norm, SplitRewardNorm(self.envs.group_sizes, 0.99))
        self.rollout.start(obs_norm.normalize(self.envs.reset(seed=1)[0]))

    def run(self, steps):
        for step in range(steps):
            self.rollout.step(prefetch=step < steps - 1)

    def close(self):
        self.rollout.close()
        self.envs.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="HalfCheetah-v4")
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    n, w = args.envs, weights(args.envs)
    variants = {
        "env_only": lambda: Sequential(args.env_id, n, args.threads, "fused", w, env_only=True),
        "seq_numpy": lambda: Sequential(args.env_id, n, args.threads, "numpy", w),
        "seq_fused": lambda: Sequential(args.env_id, n, args.threads, "fused", w),
        "pipe2_fused": lambda: Pipelined(args.env_id, n, args.threads, "fused", w, 2),
        "pipe4_fused": lambda: Pipelined(args.env_id, n, args.threads, "fused", w, 4),
        "pipe2_numpy": lambda: Pipelined(args.env_id, n, args.threads, "numpy", w, 2),
        # One more pool worker: the main thread steps physics only while it waits.
        "pipe2_fused_t+1": lambda: Pipelined(args.env_id, n, args.threads + 1, "fused", w, 2),
    }
    loops = {name: make() for name, make in variants.items()}
    results = {name: [] for name in variants}
    try:
        for loop in loops.values():
            loop.run(64)  # warm caches, park/wake paths and the kernels' first calls
        for _ in range(args.rounds):
            for name, loop in loops.items():
                wall, cpu = time.perf_counter(), time.process_time()
                loop.run(args.steps)
                results[name].append(((time.perf_counter() - wall) / args.steps * 1e6,
                                      (time.process_time() - cpu) / args.steps * 1e6))
    finally:
        for loop in loops.values():
            loop.close()
    print(f"{args.env_id} envs={n} physics_threads={args.threads} steps/round={args.steps} "
          f"CLEANRL_ENV_SPIN={os.environ.get('CLEANRL_ENV_SPIN', '0')} loadavg={os.getloadavg()[0]:.1f}")
    print(f"{'variant':<17}{'wall us/step':>14}{'cpu us/step':>14}{'wall range':>18}   (median of {args.rounds})")
    base = statistics.median(r[0] for r in results["seq_numpy"])
    for name, rounds in results.items():
        walls = [r[0] for r in rounds]
        wall, cpu = statistics.median(walls), statistics.median(r[1] for r in rounds)
        print(f"{name:<17}{wall:>14.1f}{cpu:>14.1f}{min(walls):>9.1f}-{max(walls):<8.1f}"
              f"  {base / wall:4.2f}x vs seq_numpy")


if __name__ == "__main__":
    main()
