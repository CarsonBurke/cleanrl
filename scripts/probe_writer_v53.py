"""Measure effects of history length and reward pairing on a common fifth episode."""
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_mixed_v49 import Lifetimes, TASKS
from cleanrl.weight_belief.evolved_writer_mixed_v53 import AdaptivePopulation


class Probe(AdaptivePopulation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shuffle = self.w.new_zeros((), dtype=torch.bool)
        self.intervene = False

    def reset(self, genomes):
        super().reset(genomes)
        self.start_stream = self.counter.clone()

    def boundary(self):
        super().boundary()
        self.shuffle.fill_(self.intervene and self.episode < 5)
        if self.episode == 5:
            # Equalize fifth-episode write noise even after different history lengths.
            self.counter.copy_(self.start_stream + (8192 << 24))

    def step(self, x):
        # Compute the real motor command without writing. Replay from the same
        # pre-action state with swapped reward only for the write computation.
        previous, counter, enabled = self.previous.clone(), self.counter.clone(), self.enabled.clone()
        self.enabled.zero_()
        action = super().step(x)["action"].clone()
        self.previous.copy_(previous)
        self.counter.copy_(counter)
        self.enabled.copy_(enabled)
        altered = x.clone()
        altered[:, 17] = torch.where(self.shuffle, x[:, 17].roll(1), x[:, 17])
        super().step(altered)
        self.previous.copy_(action)
        return {"action": action}


@torch.no_grad()
def main(source: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    probe = Lifetimes(16, 1, native=True, population=Probe)
    seeds = np.random.default_rng(1).integers(2_000_000_000, 2_140_000_000, (5, 64))[:, :16]
    with SummaryWriter(str(source / "history_probe")) as log:
        for task in TASKS:
            with closing(make_mujoco_vector_env(task, 16, num_threads=4, max_episode_steps=1001, copy=False)) as env:
                for gen in (400, 1000, 1500, 2000):
                    bank = torch.load(source / f"center_{gen}.pt", weights_only=True)["center"].expand(16, -1)
                    results = {}
                    cases = [("erase", 148), ("short", 148), ("long", 1000)]
                    # HC has no early falls. Every donor reward comes from a live lane.
                    if task == TASKS[0]:
                        cases.append(("shuffled", 148))
                    for label, length in cases:
                        probe.pop.intervene = label == "shuffled"
                        scores, _ = probe.run(env, bank, seeds, [length]*4 + [1000], erase=label == "erase")
                        if label == "long":
                            ref = np.load(source / f"{task}_live_{gen}.npy")
                            np.testing.assert_allclose(scores[:4], ref[:4], atol=1e-5, rtol=0)
                        results[label] = scores[-1]
                        short_scores, _ = probe.run(env, bank, seeds, [length]*4 + [148], erase=label == "erase")
                        results[label + "_148"] = short_scores[-1]
                        log.add_scalar(f"{task}/{label}_148", short_scores[-1].mean(), gen)
                        log.add_scalar(f"{task}/{label}", scores[-1].mean(), gen)
                    for label, values in results.items():
                        diff = results["short_148" if label.endswith("_148") else "short"] - values
                        print(task, gen, label, round(values.mean(), 1), "short minus condition",
                              round(diff.mean(), 1), "paired SE", round(diff.std(ddof=1)/4, 1), flush=True)
                    np.savez(source / "history_probe" / f"{task}_{gen}.npz", **results)
                    log.flush()


if __name__ == "__main__":
    tyro.cli(main)
