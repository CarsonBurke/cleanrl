from contextlib import closing

import gymnasium as gym
import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_short_rollouts import ShortRollouts
from cleanrl.weight_belief.evolved_writer_hc_v15 import HORIZON, EPISODES


class Recorder:
    def __init__(self):
        self.records = torch.zeros(5*65, 8, 18, device="cuda")
        self.count = torch.zeros(1, device="cuda", dtype=torch.long)
        self.resets = self.boundaries = 0

    def reset(self, bank):
        self.resets += 1
        self.count.zero_()

    def boundary(self):
        self.boundaries += 1

    def step(self, x):
        self.records.index_copy_(0, self.count, x.unsqueeze(0))
        self.count.add_(1).remainder_(5*65)
        return {"action": torch.zeros(len(x), 6, device=x.device)}


def test_exact_short_episodes_and_last_transition():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    assert (HORIZON, EPISODES) == (64, 5)
    model = Recorder()
    bank = torch.zeros(2, 1, device="cuda")
    with closing(ShortRollouts(model, 2, 2, 1)) as runner:
        scores = runner.run(bank, bank[0])
        assert not runner.costs.any()
        assert (runner.env.ages == 64).all()
        torch.testing.assert_close(model.records[-1, :, :17], runner.env.obs)
    assert model.resets == 1 and model.boundaries == 5
    x = model.records.cpu().numpy().reshape(5, 65, 8, 18)
    assert not x[:, 0, :, 17].any()
    np.testing.assert_array_equal(x[:, 1:, :, 17].sum(1, dtype=np.float64), scores)
    np.testing.assert_array_equal(x[:, :, 0], x[:, :, 1])
    np.testing.assert_array_equal(x[:, :, 2], x[:, :, 3])
    rng = np.random.default_rng(1)
    with gym.make("HalfCheetah-v4") as env:
        for i in range(5):
            seeds = rng.integers(0, 1_000_000_000, size=2).repeat(2).tolist()
            seeds.extend(rng.integers(1_000_000_000, 2_000_000_000, size=4).tolist())
            for j, seed in enumerate(seeds):
                np.testing.assert_array_equal(x[i, 0, j, :17], env.reset(seed=seed)[0].astype(np.float32))
