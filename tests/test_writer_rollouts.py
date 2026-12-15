"""End-to-end paired physics and recurrent state parity with the v10 protocol."""

from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.writer_rollouts import WriterRollouts
from cleanrl.weight_belief.evolved_writer_hc_v10 import CANDIDATES, GENES, Population, lifetime


@torch.no_grad()
def test_full_lifetime_preserves_every_score_and_final_write():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    m = 8
    n = 2 * (CANDIDATES + m)
    bank = torch.randn(CANDIDATES, GENES, device="cuda") * 0.15
    incumbent = torch.randn(GENES, device="cuda") * 0.15
    reference = Population(n)
    policy = RolloutStepGraph(reference.step, 1, n, (18,), "cuda")
    reference.reset(torch.cat((bank.repeat(2, 1), incumbent.expand(2 * m, -1))))
    rng = np.random.default_rng(1)
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=8)) as env:
        expected = lifetime(env, make_rollout_step(env), reference, policy, rng, m, PhaseTimer())

    model = Population(n)
    with closing(WriterRollouts(model, CANDIDATES, m, 8, 1)) as evaluator:
        actual = evaluator.run(bank, incumbent)
        assert actual.shape == (5, n) and actual.dtype == np.float64
        np.testing.assert_array_equal(actual, expected)
        assert evaluator.rng.bit_generator.state == rng.bit_generator.state
        torch.testing.assert_close(model.w, reference.w, rtol=0, atol=0)
        torch.testing.assert_close(model.previous, reference.previous, rtol=0, atol=0)
        assert np.all(evaluator.env._episode_lengths == 1000)
        assert set(evaluator.timer.summary()) == {"env", "rollout"}
