"""Compare first-episode native return at matched starts and horizons."""
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v1 import Population
from cleanrl.weight_belief.evolved_writer_hc_v17 import WriterPopulation


@torch.no_grad()
def main(static: Path, v17: Path, v18: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    n = 64
    seeds = np.random.default_rng(1).integers(2_000_000_000, 2_140_000_000, n).tolist()
    donors = np.random.default_rng(1).integers(2_140_000_000, 2_147_483_647, n).tolist()
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=16,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        for path in (static, v17, v18):
            obj = torch.load(path, map_location="cuda", weights_only=False)
            fixed = path == static
            if fixed:
                assert not obj["args"]["plastic"]
            pop = Population(n) if fixed else WriterPopulation(n)
            graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
            inputs = np.empty((n, 18), np.float32)
            tape = np.empty((1000, n, 6), np.float32)
            print(path.parent.name)
            with SummaryWriter(str(path.parent)) as log:
                for mode in ("record", "live", "replay"):
                    obs, _ = env.reset(seed=donors if mode == "record" else seeds)
                    pop.reset(obj["center" if fixed else "selected"].expand(n, -1))
                    if fixed:
                        pop.enabled.zero_()
                    inputs[:, :17], inputs[:, 17] = obs, 0
                    returns = np.zeros(n)
                    effort = np.zeros(n)
                    for t in range(1, 1001):
                        action = tape[t-1] if mode == "replay" else graph.step(inputs)
                        if mode == "record":
                            tape[t-1] = action
                        obs, raw, term, trunc, _ = advance(action)
                        assert not (term.any() or trunc.any())
                        inputs[:, :17], inputs[:, 17] = obs, raw
                        returns += raw
                        effort += 0.1 * np.square(action).sum(1)
                        if mode != "record" and t in (64, 250, 500, 1000):
                            print(mode, t, round(returns.mean(), 2), "SE",
                                  round(returns.std(ddof=1)/np.sqrt(n), 2), "cost", round(effort.mean(), 2))
                            log.add_scalar(f"matched_native/{mode}_{t}", returns.mean(),
                                           obj.get("steps", 8_000_000))


            # Preserve donor timing and vary only command amplitude.
            if path == v18:
                gains = np.array([0.75, 1., 1.25, 1.5, 2., 3., 4.], np.float32)
                with closing(make_mujoco_vector_env("HalfCheetah-v4", n*len(gains), num_threads=16,
                                                   max_episode_steps=1001, copy=False)) as scale_env:
                    scaled_step = make_rollout_step(scale_env)
                    scale_env.reset(seed=seeds * len(gains))
                    totals = np.zeros((len(gains), n))
                    print("gains", gains)
                    for t, commands in enumerate(tape, 1):
                        scaled = (commands[None] * gains[:, None, None]).clip(-1, 1)
                        _, raw, term, trunc, _ = scaled_step(scaled.reshape(-1, 6))
                        assert not (term.any() or trunc.any())
                        totals += raw.reshape(len(gains), n)
                        if t in (64, 1000):
                            print("amplitude", t, totals.mean(1).round(1), "SE",
                                  (totals.std(1, ddof=1)/np.sqrt(n)).round(1))
                            with SummaryWriter(str(path.parent)) as log:
                                for g, score in zip(gains, totals.mean(1), strict=True):
                                    log.add_scalar(f"matched_native/amplitude_{g}_{t}", score, obj["steps"])


if __name__ == "__main__":
    tyro.cli(main)
