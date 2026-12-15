"""Paired timing and full-lifetime GPU/native contracts for standard HC."""

from contextlib import closing
import time

import numpy as np
import pytest
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.standard_writer_overlap import OverlapRollouts
from cleanrl.shared.standard_writer_rollouts import EPISODES, HORIZON, StandardRollouts
from cleanrl.weight_belief.evolved_writer_hc_v10 import GENES, Population as Deterministic
from cleanrl.weight_belief.evolved_writer_hc_v13 import Population as Stochastic


CANDIDATES, PAIRS = 128, 8
N = 2 * (CANDIDATES + PAIRS)


def measure(evaluator, population, bank, incumbent, generations):
    torch.manual_seed(1)
    model = population(N) if population is Deterministic else population(N, action_head="tanh")
    with closing(evaluator(model, CANDIDATES, PAIRS, 16, 1)) as runner:
        records = []
        for generation in range(generations):
            start = time.perf_counter()
            scores = runner.run(bank, incumbent)
            elapsed = time.perf_counter() - start
            timing = runner.timer.summary()
            runner.timer.reset()
            print(f"{population.__module__} {evaluator.__name__} gen={generation+1} "
                  f"SPS={EPISODES * HORIZON * N / elapsed:.0f} wall={elapsed:.4f} "
                  f"env={timing['env']['total_s']:.4f} rollout={timing['rollout']['total_s']:.4f}", flush=True)
            assert scores.shape == (5, 272) and scores.dtype == np.float64
            assert np.isfinite(scores).all() and np.isfinite(runner.costs).all()
            assert np.unique(scores[0, -2 * PAIRS:]).size == 2 * PAIRS
            records.append((scores, runner.costs.copy(), model.w.clone(), model.previous.clone()))
            if population is Stochastic:
                assert torch.isfinite(model.stats).all()
                torch.testing.assert_close(model.w.flatten(1).norm(dim=1), model.radius.flatten())
        return records, runner.rng.bit_generator.state


@pytest.mark.parametrize("population", [Deterministic, Stochastic], ids=["v10", "v13"])
@torch.no_grad()
def test_paired_standard_writer_lifetimes(population):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    bank = torch.randn(CANDIDATES, GENES, device="cuda") * 0.15
    incumbent = torch.randn(GENES, device="cuda") * 0.15
    generations = 1 if population is Deterministic else 2
    expected, rng = measure(StandardRollouts, population, bank, incumbent, generations)
    actual, actual_rng = measure(OverlapRollouts, population, bank, incumbent, generations)
    assert actual_rng == rng
    if population is Stochastic:
        # The control law is unchanged, but a different graph partition uses
        # different Philox subsequences. Repeat the partition to check seeding.
        assert not np.array_equal(actual[0][0], expected[0][0])
        expected, rng = measure(OverlapRollouts, population, bank, incumbent, generations)
        assert actual_rng == rng
    for (scores, costs, weights, previous), ref in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(scores, ref[0])
        np.testing.assert_array_equal(costs, ref[1])
        torch.testing.assert_close(weights, ref[2], rtol=0, atol=0)
        torch.testing.assert_close(previous, ref[3], rtol=0, atol=0)
