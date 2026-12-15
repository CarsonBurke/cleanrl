"""Matched native learning curve and open-loop action replay for v20.

The first 64 lanes of each checkpoint control their own bodies. The second
64 control independent donors. A third group starts from exactly the first
64 states and executes the donors' actions at every transition.
"""
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights
from cleanrl.weight_belief.evolved_writer_hc_v17 import WriterPopulation


@torch.no_grad()
def main(folder: Path, compare_rates: bool = False, compare_geometry: bool = False):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    gens = (100, 125, 150, 175, 200, 225, 250)
    paths = [folder / f"center_{g}.pt" for g in gens]
    if compare_geometry:
        gens = ("v20_rate_v1", "v21_global", "v21_output")
        paths = []
        for label in gens:
            run, = folder.parent.glob(f"HCNewton64-torch32__{label}__1__*")
            paths.append(run / "center_125.pt")
    elif compare_rates:
        gens = ("original", "0.006", "0.035", "v1")
        paths = [folder / "center_125.pt"]
        for label in gens[1:]:
            run, = folder.parent.glob(f"HCNewton64-torch32__v20_rate_{label}__1__*")
            paths.append(run / "center_125.pt")
    checkpoints = [torch.load(p, map_location="cuda", weights_only=False) for p in paths]
    n = len(gens)*64
    bank = torch.stack([obj["center"] for obj in checkpoints]).repeat_interleave(64, dim=0)
    pop = WriterPopulation(2*n)
    graph = RolloutStepGraph(pop.step, 1, 2*n, (18,), "cuda")
    inputs = np.empty((2*n, 18), np.float32)
    actions = np.empty((3*n, 6), np.float32)
    starts = np.random.default_rng(1).integers(2_000_000_000, 2_140_000_000, (5, 64))
    donors = np.random.default_rng(1).integers(2_140_000_000, 2_147_483_647, (5, 64))
    results = {}
    with closing(make_mujoco_vector_env("HalfCheetah-v4", 3*n, num_threads=16,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        for horizon, episodes in ((64, 5), (1000, 1)):
            pop.reset(bank.repeat(2, 1))
            returns = np.zeros((episodes, 3, len(gens), 64))
            for i in range(episodes):
                seeds = [s.tolist()*len(gens) for s in (starts[i], donors[i])]
                obs, _ = env.reset(seed=seeds[0] + seeds[1] + seeds[0])
                np.testing.assert_array_equal(obs[:n], obs[2*n:])
                pop.boundary()
                inputs[:, :17], inputs[:, 17] = obs[:2*n], 0
                for t in range(horizon):
                    actions[:2*n] = graph.step(inputs)
                    actions[2*n:] = actions[n:2*n]
                    obs, raw, term, trunc, _ = advance(actions)
                    if term.any() or trunc.any() or not np.isfinite(raw).all():
                        raise RuntimeError("Invalid trajectory")
                    returns[i] += raw.reshape(3, len(gens), 64)
                    inputs[:, :17], inputs[:, 17] = obs[:2*n], raw[:2*n]
                graph.step(inputs)
            results[str(horizon)] = returns
    with SummaryWriter(str(folder)) as log:
        short = np.einsum("i,ijkl->jkl", episode_weights(), results["64"])
        for j, gen in enumerate(gens):
            print("gen", gen)
            for key, data in (("short_weighted", short), ("full_first", results["1000"][0])):
                live, _, replay = data[:, j]
                delta = live - replay
                print(key, "live", round(live.mean(), 2), "replay", round(replay.mean(), 2),
                      "diff", round(delta.mean(), 2), "SE", round(delta.std(ddof=1)/8, 2))
                for mode, values in (("live", live), ("replay", replay)):
                    prefix = f"rate_comparison/{gen}" if compare_rates else "transfer"
                    if compare_geometry:
                        prefix = f"geometry/{gen}"
                    log.add_scalar(f"{prefix}/{key}_{mode}", values.mean(), checkpoints[j]["steps"])
    filename = "rate_comparison.npz" if compare_rates else "transfer.npz"
    if compare_geometry:
        filename = "geometry.npz"
    np.savez(folder / filename, labels=gens, starts=starts, donors=donors, **results)


if __name__ == "__main__":
    tyro.cli(main)
