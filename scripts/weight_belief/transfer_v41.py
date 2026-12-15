"""Test whether V40/V41 lifetime writes carry actuator-specific information.

Each of 32 independent blocks has four recipients with identical physical
resets, gains and W0. Two unmodified donors share the block's W0 but get a
second reset sequence. They differ only in actuator gains. Transplant after
terminal feedback, immediately before the next episode's first decision.
"""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v35 import LocalPopulation

N = 32
MODES = ("live", "erase", "same", "different", "donor_same", "donor_different")
LIVE, ERASE, SAME, DIFFERENT, DONOR_SAME, DONOR_DIFFERENT = range(len(MODES))


def schedule():
    # Separate streams from training and native monitoring, common to all checkpoints.
    rng = np.random.default_rng(np.random.SeedSequence([1, 41, 1000, 32]))
    starts = rng.choice(7_483_647, size=(5, 2, N), replace=False) + 2_140_000_000
    gains = rng.uniform(.5, 1., (2, N, 6)).astype(np.float32)
    direction = rng.standard_normal((N, 124)).astype(np.float32)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return starts, gains, direction


def reward_for_commands(raw, applied, commanded):
    # Match native float32 square and reduction followed by float64 scaling.
    paid = np.square(applied).sum(1).astype(np.float64)
    due = np.square(commanded).sum(1).astype(np.float64)
    return raw + .1 * (paid - due)


def report(returns):
    for name, r in zip(MODES, returns.transpose(1, 0, 2), strict=True):
        print(name, "mean", r.mean(1).round(2))
    for left, right in ((LIVE, ERASE), (LIVE, SAME), (LIVE, DIFFERENT), (SAME, DIFFERENT)):
        diff = returns[:, left] - returns[:, right]
        for label, deltas in (("episodes_2_to_5", diff[1:].mean(0)), ("episode_5", diff[-1])):
            print(f"{MODES[left]} minus {MODES[right]} {label} mean={deltas.mean():.2f} "
                  f"paired_SE={deltas.std(ddof=1)/np.sqrt(N):.2f} positive={np.sum(deltas > 0)}/{N}")


@torch.no_grad()
def evaluate(path):
    obj = torch.load(path, map_location="cuda", weights_only=True)
    args = obj["args"]
    if obj["version"] not in (40, 41) or not args.get("local_inputs", True):
        raise ValueError("Expected a V40 or V41 checkpoint with local inputs")
    starts, gains, direction = schedule()
    n = len(MODES) * N
    pop = LocalPopulation(n, 4, 32, local_inputs=True)
    center = obj["center"]
    if center.shape != (pop.genes,):
        raise ValueError("Unexpected genome layout")
    randomized = args.get("random_weights", False)
    bank = center.repeat(N, 1)
    if randomized:
        bank[:, :124] = torch.as_tensor(direction, device=center.device) * center[:124].norm()
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    pop.reset(bank.repeat(len(MODES), 1))
    weights = pop.w.view(len(MODES), N, 31, 4)
    initial = pop.initial.view_as(weights)
    actuator = np.broadcast_to(gains[0], (len(MODES), N, 6)).copy()
    actuator[DONOR_DIFFERENT] = gains[1]
    actuator = actuator.reshape(n, 6)
    applied = np.empty_like(actuator)
    inputs = np.empty((n, 18), np.float32)
    returns = np.zeros((5, len(MODES), N))
    print(path, "random_weights", randomized, "initial_radius", float(center[:124].norm()))
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=12,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        for ep, (recipient, donor) in enumerate(starts):
            seeds = recipient.tolist()*4 + donor.tolist()*2
            obs, _ = env.reset(seed=seeds)
            pop.boundary()
            weights[ERASE].copy_(initial[ERASE])
            weights[SAME].copy_(weights[DONOR_SAME])
            weights[DIFFERENT].copy_(weights[DONOR_DIFFERENT])
            inputs[:, :17], inputs[:, 17] = obs, 0
            for _ in range(1000):
                commands = graph.step(inputs)
                np.multiply(commands, actuator, out=applied)
                obs, raw, term, trunc, _ = advance(applied)
                reward = reward_for_commands(raw, applied, commands)
                if term.any() or trunc.any() or not np.isfinite(reward).all():
                    raise RuntimeError("Invalid native episode")
                returns[ep] += reward.reshape(len(MODES), N)
                inputs[:, :17], inputs[:, 17] = obs, reward
            graph.step(inputs)
            if ep == 0:
                for idx in (ERASE, SAME, DIFFERENT):
                    np.testing.assert_array_equal(returns[0, idx], returns[0, LIVE])
    report(returns)
    np.savez(path.parent / f"transfer_v41_{obj['generation']}.npz",
             returns=returns, starts=starts, gains=gains, modes=MODES,
             initial=bank[:, :124].cpu().numpy(), random_weights=randomized)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    for checkpoint in parser.parse_args().checkpoints:
        evaluate(checkpoint)
