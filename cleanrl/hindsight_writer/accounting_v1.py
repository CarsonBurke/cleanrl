"""Where does each update's gain go? Replays saved policies of hindsight_writer_v2 in the simulator, on common seeds.

Rollout n moves the behavior law in three steps, and the last state of n is the first state of n + 1:
    start --(observation statistics)--> stats --(encoder switch and distillation)--> switched --(natural step)--> deployed
so the mean returns telescope exactly over a window. Also measured: the natural step split into its action-mode and
concentration parts, and step n transplanted onto the policies of rollouts n + 1 ... n + 20. Nothing is trained."""
import argparse
import multiprocessing
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ENVS, STEPS, HORIZON, CHUNK = 64, 250, 1000, 512
LAGS = (1, 2, 5, 10, 20)
STATE = {}


def network(weights):
    layer = lambda w, b: SimpleNamespace(weight=w, bias=b)  # noqa: E731
    w1, b1, w2, b2, w3, b3 = weights
    return SimpleNamespace(stem=[layer(w1, b1)], trunk=[layer(w2, b2)], head=layer(w3, b3))


def compose(mode, concentration):
    """One actor whose action modes come from the first policy and whose concentrations come from the second."""
    (a1, c1, a2, c2, a3, c3), (b1, d1, b2, d2, b3, d3) = mode, concentration
    w, d = a1.shape[0], a3.shape[0] // 2
    zero = torch.zeros(w, w)
    trunk = torch.cat((torch.cat((a2[:, :w], zero, a2[:, w:]), 1), torch.cat((zero, b2[:, :w], b2[:, w:]), 1)))
    head = torch.cat((torch.cat((a3[:d], torch.zeros(d, w)), 1), torch.cat((torch.zeros(d, w), b3[d:]), 1)))
    return [torch.cat((a1, b1)), torch.cat((c1, d1)), trunk, torch.cat((c2, d2)), head, torch.cat((c3[:d], d3[d:]))]


def start_worker():
    torch.set_num_threads(1)
    from cleanrl.hindsight_writer.ppo_continuous_action_hindsight_writer_v2 import Args
    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
    from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2 import validate_args

    STATE["envs"] = make_training_env(validate_args(Args(num_envs=ENVS, env_threads=1)), "accounting")


def evaluate(task):
    """Raw returns of CHUNK full episodes with sampled actions under frozen statistics."""
    index, weights, encoder, (mean, variance, count), seed = task
    from cleanrl.hindsight_writer.headroom_v1 import host_buffers
    from cleanrl.hindsight_writer.hw_fused_rollout_v1 import FusedCheetahRollout
    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import TrackingObsNorm
    from cleanrl.shared.vector_norm import VectorRewardNorm

    envs, norm = STATE["envs"], TrackingObsNorm(ENVS, (17,))
    norm.means[...], norm.variances[...], norm.counts[...] = mean, variance, count
    raw, _ = envs.reset(seed=seed)
    norm.raw[...] = raw
    first = ((raw - mean) / np.sqrt(variance + norm.epsilon)).clip(-norm.clip, norm.clip).astype(np.float32)
    coder = SimpleNamespace(**{name: SimpleNamespace(weight=encoder[f"{name}.weight"], bias=encoder[f"{name}.bias"]) for name in ("zs1", "zs2", "zs3")})
    engine = FusedCheetahRollout(envs, network(weights), coder, norm, VectorRewardNorm(ENVS, 0.99), host_buffers(), first,
                                 np.zeros(ENVS, bool), -np.ones(6, np.float32), np.ones(6, np.float32),
                                 beta_head="mode_softplus", seed=seed, num_threads=1, freeze_norm=True)
    out = np.full((CHUNK // ENVS, ENVS), np.nan)
    for i in range(len(out)):
        for _ in range(HORIZON // STEPS):
            _, _, env, returns, lengths = engine.run(STEPS)
            assert (lengths == HORIZON).all()
            out[i, env] = returns
    engine.close()
    assert np.isfinite(out).all()
    return index, seed, out.ravel()


def build(replay, first, length, transplants):
    """{key: (weights, encoder, statistics)} for one window."""
    policies = {}
    for n in range(first, first + length):
        row, before = replay[n], replay[n - 1]
        for a, b in zip(row["start"], before["deployed"]):
            assert torch.equal(a, b), "a rollout must be collected with the previously deployed policy"
        assert all(np.array_equal(a, b) for a, b in zip(row["stats_before"], before["stats_after"]))
        if n == first:
            policies["start", n] = (row["start"], before["encoder"], row["stats_before"])
        policies["stats", n] = (row["start"], before["encoder"], row["stats_after"])
        policies["switched", n] = (row["switched"], row["encoder"], row["stats_after"])
        policies["deployed", n] = (row["deployed"], row["encoder"], row["stats_after"])
        policies["mode", n] = (compose(row["deployed"], row["switched"]), row["encoder"], row["stats_after"])
        policies["concentration", n] = (compose(row["switched"], row["deployed"]), row["encoder"], row["stats_after"])
    for n in range(first, first + transplants):
        step = [a - b for a, b in zip(replay[n]["deployed"], replay[n]["switched"])]
        for lag in LAGS:
            row = replay[n + lag - 1]  # its deployed policy is the one rollout n + lag starts from
            policies.setdefault(("deployed", n + lag - 1), (row["deployed"], row["encoder"], row["stats_after"]))
            policies["transplant", n, lag] = ([w + s for w, s in zip(row["deployed"], step)], row["encoder"], row["stats_after"])
    return policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--transplants", type=int, default=12)
    parser.add_argument("--episodes", type=int, default=4096)
    options = parser.parse_args()
    replay = {}
    for file in sorted((options.run / "replay").glob("upto_*.pt")):
        if int(file.stem[5:]) >= options.first - 1 and int(file.stem[5:]) - 25 <= options.first + options.length + max(LAGS):
            replay.update({row["rollout"]: row for row in torch.load(file, map_location="cpu", weights_only=False)})
    policies = build(replay, options.first, options.length, options.transplants)
    keys = list(policies)
    seeds = [50_000 + options.first * 100 + i for i in range(options.episodes // CHUNK)]
    # Seed by seed over all policies, so a stopped job still leaves complete common-seed blocks.
    tasks = [(i, *policies[key], seed) for seed in seeds for i, key in enumerate(keys)]
    returns = np.full((len(keys), len(seeds), CHUNK), np.nan)
    torch.multiprocessing.set_sharing_strategy("file_system")
    begin, workers = time.perf_counter(), len(os.sched_getaffinity(0))
    out = options.run / f"accounting_{options.first:04d}.npz"
    with multiprocessing.get_context("spawn").Pool(workers, start_worker) as pool:
        for done, (index, seed, values) in enumerate(pool.imap_unordered(evaluate, tasks), 1):
            returns[index, seeds.index(seed)] = values
            if done % len(keys) == 0:
                np.savez(out, returns=returns, keys=np.array(["/".join(map(str, k)) for k in keys]))
                print(f"{done}/{len(tasks)} tasks, {time.perf_counter() - begin:.0f}s, {workers} workers", flush=True)


if __name__ == "__main__":
    main()
