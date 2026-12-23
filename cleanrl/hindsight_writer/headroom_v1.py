"""Simulator returns of the equal-KL policies saved by hindsight_writer_v1. Measurement only: nothing is trained.

Every policy of a checkpoint gets the same start states and per-env action streams and the observation statistics
frozen at that rollout. Actions are sampled, as in training. Runs on the CPU rollout engine; no network runs in torch."""
import argparse
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from cleanrl.hindsight_writer.hw_engine_v1 import HWAgent
from cleanrl.hindsight_writer.hw_fused_rollout_v1 import FusedCheetahRollout
from cleanrl.hindsight_writer.ppo_continuous_action_hindsight_writer_v1 import Args
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import TrackingObsNorm, make_training_env
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2 import validate_args
from cleanrl.shared.vector_norm import VectorRewardNorm

ENVS, STEPS, HORIZON = 64, 250, 1000
ARMS = ("none", "ordinary", "future", "writer", "greal")


def host_buffers(d=6, s=17):
    row = lambda *shape: np.zeros((STEPS, ENVS, *shape), np.float32)  # noqa: E731
    extra = {"observations": row(s), "native_actions": row(d), "behavior_alpha": row(d), "behavior_beta": row(d),
             "raw_observations": row(s), "raw_next": row(s), "raw_rewards": row(1), "env_ids": row(1)}
    return SimpleNamespace(_upload_pending=False, _upload_event=None, _host_fields=[row(), row(), row()],
                           _host_transitions=row(s), _host_extra=extra)


def evaluate(envs, agent, saved, weights, episodes, seed, threads):
    """Returns [episodes // 64, 64] raw episodic returns."""
    agent.actor_encoder.load_state_dict(saved["encoder"])
    with torch.no_grad():
        for parameter, value in zip(agent.actor.parameters(), weights):
            parameter.copy_(value)
    norm = TrackingObsNorm(ENVS, (17,))
    for buffer, name in ((norm.means, "obs_mean"), (norm.variances, "obs_var"), (norm.counts, "obs_count")):
        assert (saved[name] == saved[name][:1]).all(), "the statistics are pooled, so every env row is the same"
        buffer[...] = saved[name][:1]
    raw, _ = envs.reset(seed=seed)
    norm.raw[...] = raw
    first = ((raw - norm.means) / np.sqrt(norm.variances + norm.epsilon)).clip(-norm.clip, norm.clip).astype(np.float32)
    engine = FusedCheetahRollout(envs, agent.actor, agent.actor_encoder, norm, VectorRewardNorm(ENVS, 0.99), host_buffers(),
                                 first, np.zeros(ENVS, bool), -np.ones(6, np.float32), np.ones(6, np.float32),
                                 beta_head="mode_softplus", seed=seed, num_threads=threads, freeze_norm=True)
    out = np.full((episodes // ENVS, ENVS), np.nan)
    for i in range(len(out)):
        for _ in range(HORIZON // STEPS):
            count, _, env, returns, lengths = engine.run(STEPS)
            assert (lengths == HORIZON).all()
            out[i, env] = returns
    engine.close()
    assert np.isfinite(out).all()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="run_dir/headroom")
    parser.add_argument("--episodes", type=int, default=4096)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    threads = len(os.sched_getaffinity(0))
    args = validate_args(Args(num_envs=ENVS))
    envs = make_training_env(args, "headroom")
    agent = HWAgent(envs, args)
    files = sorted(options.folder.glob("rollout_*.pt"))
    table, rollouts = [], []
    for index, file in enumerate(files):
        start = time.perf_counter()
        saved = torch.load(file, map_location="cpu", weights_only=False)
        rows = [evaluate(envs, agent, saved, saved["policies"][arm][0], options.episodes, 10_000 + index, threads) for arm in ARMS]
        table.append(np.stack(rows).reshape(len(ARMS), -1))
        rollouts.append(saved["rollout"])
        paired = table[-1] - table[-1][0]
        text = " ".join(f"{arm}={paired[k].mean():+.1f}±{paired[k].std(ddof=1) / math.sqrt(paired.shape[1]):.1f}"
                        for k, arm in enumerate(ARMS) if k)
        print(f"rollout={saved['rollout']} none={table[-1][0].mean():.0f} sd={table[-1][0].std():.0f} {text} "
              f"[{time.perf_counter() - start:.0f}s, {threads} threads]", flush=True)
        np.savez(options.out, returns=np.stack(table), rollouts=np.array(rollouts), arms=np.array(ARMS))
    envs.close()


if __name__ == "__main__":
    main()
