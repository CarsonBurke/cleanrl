from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v36 import CountRollouts, episode_metrics, trial_fitness


class Recorder:
    def __init__(self):
        self.writes = torch.zeros(1, device="cuda")

    def reset(self, bank):
        self.boundaries = 0
        self.writes.zero_()

    def boundary(self):
        self.boundaries += 1

    def step(self, x):
        self.writes.add_(1)
        return {"action": torch.zeros(len(x), 6, device=x.device)}


def test_count_and_final_only():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    model = Recorder()
    bank = torch.zeros(2, 1, device="cuda")
    rng = np.random.default_rng(np.random.SeedSequence([1, 36]))
    with closing(CountRollouts(model, 2, 2, 1)) as runner:
        for _ in range(5):
            scores = runner.run(bank, bank[0])
            count = rng.integers(3, 8)
            assert scores.shape == (count, 8)
            assert model.boundaries == count
            assert model.writes.item() == runner.lengths.sum() + count
            assert np.all((runner.lengths >= 40) & (runner.lengths <= 256))
            np.testing.assert_array_equal(scores[:, :1], scores[:, 1:2])
    for count in range(3, 8):
        scores = np.full((count, 274), np.nan)
        scores[-1, :256] = np.arange(256)
        np.testing.assert_array_equal(trial_fitness(scores), np.arange(256).reshape(2, 128))
        lengths = np.arange(count) + 40
        metrics = episode_metrics(np.repeat(lengths[:, None], 16, 1), lengths)
        assert metrics["per_step/last_minus_first"] == 0
        assert metrics[f"per_step/ep_{count}_minus_previous"] == 0
