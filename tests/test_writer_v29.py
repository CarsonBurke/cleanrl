"""Full lifetimes must survive solver and graph scheduling changes exactly."""
from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_fast_rollouts import FastRollouts
from cleanrl.shared.writer_short_rollouts import ShortRollouts
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation
from cleanrl.weight_belief.evolved_writer_hc_v29 import mirrored


@torch.no_grad()
def test_local_rows_preserve_lifetimes():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    pop = SquaredPopulation(274)
    center = torch.randn(pop.genes, device="cuda")
    center[:pop.writable] *= .15
    center[pop.writable:pop.split] *= pop.features ** -.5
    center[pop.split:] *= 32 ** -.5
    bank = mirrored(center, torch.randn(64, pop.genes, device="cuda"), .06)
    expected = []
    with closing(ShortRollouts(pop, 128, 9, 1)) as reference:
        for _ in range(3):
            expected.append((reference.run(bank, center), reference.costs.copy(), pop.w.clone()))
    with closing(FastRollouts(pop, 128, 9, 1)) as fast:
        for scores, costs, weights in expected:
            np.testing.assert_array_equal(fast.run(bank, center), scores)
            np.testing.assert_array_equal(fast.costs, costs)
            torch.testing.assert_close(pop.w, weights, atol=0, rtol=0)


@torch.no_grad()
def test_odd_batch_all_contacts():
    import gymnasium as gym
    from cleanrl.shared.hc_newton_v1 import HalfCheetahVector
    from cleanrl.shared.writer_fast_rollouts import LocalNewton

    with gym.make("HalfCheetah-v4") as env:
        model = env.unwrapped.model
        original = HalfCheetahVector(model, 3, dtype=torch.float32)
        local = LocalNewton(model, 3, dtype=torch.float32)
        original.state[:, 1] = -2
        original.state[:, 3:9] = 1.5
        local.state.copy_(original.state)
        action = torch.zeros(3, 6, device="cuda")
        original.step(action)
        local.step(action)
        assert torch.isfinite(local.state).all()
        torch.testing.assert_close(local.state, original.state, atol=0, rtol=0)


@torch.no_grad()
def test_native_queue_reuse_and_rng(tmp_path):
    from torch.utils.tensorboard import SummaryWriter
    from cleanrl.shared.writer_fast_rollouts import NativeQueue
    from cleanrl.shared.writer_native_eval import evaluate_centers

    args = dict(hidden=4, width=32, seed=1)
    bank = torch.randn(1, SquaredPopulation(1).genes, device="cuda") * .15
    _, expected = evaluate_centers(args, bank)
    rng = torch.cuda.get_rng_state()
    with SummaryWriter(str(tmp_path)) as log, NativeQueue(args, log) as queue:
        for step in (1, 2):
            queue.steps.append(step)
            queue.submit(bank)
    assert torch.equal(rng, torch.cuda.get_rng_state())
    with np.load(tmp_path / "native_episodes.npz") as data:
        np.testing.assert_array_equal(data["returns"], np.repeat(expected, 2, axis=1))
        np.testing.assert_array_equal(data["steps"], [1, 2])
