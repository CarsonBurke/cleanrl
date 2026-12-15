from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.standard_writer_rollouts import StandardRollouts
from cleanrl.shared.writer_metrics import gains
from cleanrl.weight_belief.evolved_writer_hc_v7 import GENES, Population


def test_paired_metrics():
    x = np.arange(5)[:, None] * np.array([[1., 3., -1.]])
    s = gains(x)
    assert s["last_minus_first"] == 4 and s["median_gain"] == 4
    assert s["improved_fraction"] == 2/3 and s["linear_slope"] == 1


def test_standard_raw_rewards_and_distinct_lifetimes():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    n, m = 8, 2
    model = Population(2*(n+m))
    bank = torch.randn(1, GENES, device="cuda").expand(n, -1) * .1
    with closing(StandardRollouts(model, n, m, 2, 1)) as runner:
        actual = runner.advance
        rewards = []

        def observe(actions):
            result = actual(actions)
            rewards.append(result[1].copy())
            return result

        runner.advance = observe
        score = runner.run(bank, bank[0])
        assert len(rewards) == 5000
        np.testing.assert_allclose(score, np.asarray(rewards).reshape(5, 1000, -1).sum(1))
        np.testing.assert_array_equal(score[:, :n], np.repeat(score[:, :1], n, axis=1))
        assert not np.array_equal(score[:, 0], score[:, n])
        assert np.unique(score[0, -2*m:]).size == 2*m
