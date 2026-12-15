"""Batched native evaluation of squared-ReLU writer monitoring centers."""
from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation


@torch.no_grad()
def prepare_evaluator(args, k, population=SquaredPopulation):
    n = k * 16
    pop = population(n, args["hidden"], args["width"])
    return pop, RolloutStepGraph(pop.step, 1, n, (18,), "cuda")


@torch.no_grad()
def evaluate_centers(args, bank, evaluator=None):
    k, lanes = len(bank), 16
    n = k * lanes
    pop, graph = evaluator or prepare_evaluator(args, k)
    pop.reset(bank.repeat_interleave(lanes, dim=0))
    starts = np.random.default_rng(args["seed"]).integers(2_000_000_000, 2_140_000_000, (5, 64))[:, :lanes]
    inputs = np.empty((n, 18), np.float32)
    returns = np.zeros((5, k, lanes))
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=16,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        for i, seeds in enumerate(starts):
            obs, _ = env.reset(seed=seeds.tolist()*k)
            pop.boundary()
            inputs[:, :17], inputs[:, 17] = obs, 0
            for _ in range(1000):
                obs, raw, term, trunc, _ = advance(graph.step(inputs))
                if term.any() or trunc.any() or not np.isfinite(raw).all():
                    raise RuntimeError("Invalid native episode")
                returns[i] += raw.reshape(k, lanes)
                inputs[:, :17], inputs[:, 17] = obs, raw
            graph.step(inputs)
    return starts, returns


def log_native(log, steps, returns):
    for j, step in enumerate(steps):
        scores = returns[:, j].mean(1)
        for group in ("charts", "eval"):
            log.add_scalar(f"{group}/episodic_return", scores[-1], step)
            log.add_scalar(f"{group}/episodic_length", 1000, step)
        log.add_scalar("eval/first_episode_return", scores[0], step)
        print(f"native step={step} episodic_return={scores[-1]:.2f} length=1000 first={scores[0]:.2f}", flush=True)
    log.flush()
