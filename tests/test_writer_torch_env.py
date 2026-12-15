from contextlib import closing

import gymnasium as gym
import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_torch_env import TorchRollouts


class Probe:
    """Count control calls and preserve the exact inputs at episode boundaries."""
    def __init__(self, n):
        self.count = torch.zeros((), dtype=torch.long, device="cuda")
        self.records = torch.zeros(5005, n, 18, device="cuda")

    def reset(self, bank):
        self.count.zero_()

    def boundary(self):
        pass

    def step(self, x):
        self.records.index_copy_(0, self.count.view(1), x.unsqueeze(0))
        self.count.add_(1).remainder_(5005)
        return {"action": torch.zeros(len(x), 6, device=x.device)}


def test_device_five_episodes_native_seed_alignment_and_terminal_feedback():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    probe = Probe(8)
    bank = torch.zeros(2, 1, device="cuda")
    with closing(TorchRollouts(probe, 2, 2, 1)) as runner:
        scores = runner.run(bank, bank[0])
        assert not np.any(runner.costs)
    records = probe.records.cpu().numpy().reshape(5, 1001, 8, 18)
    assert not records[:, 0, :, 17].any()
    np.testing.assert_allclose(records[:, 1:, :, 17].sum(1, dtype=np.float64), scores, atol=1e-6)
    np.testing.assert_array_equal(records[:, :, 0], records[:, :, 1])
    np.testing.assert_array_equal(records[:, :, 2], records[:, :, 3])
    rng = np.random.default_rng(1)
    with gym.make("HalfCheetah-v4") as env:
        for i in range(5):
            seeds = rng.integers(0, 1_000_000_000, size=2).repeat(2).tolist()
            seeds.extend(rng.integers(1_000_000_000, 2_000_000_000, size=4).tolist())
            for j, seed in enumerate(seeds):
                obs, _ = env.reset(seed=seed)
                np.testing.assert_array_equal(records[i, 0, j, :17], obs.astype(np.float32))
                next_obs, r, *_ = env.step(np.zeros(6, dtype=np.float32))
                np.testing.assert_allclose(records[i, 1, j, :17], next_obs, atol=1e-4)
                np.testing.assert_allclose(records[i, 1, j, 17], r, atol=1e-5)
    assert not np.allclose(records[0, -1, :, :17], records[1, 0, :, :17])
