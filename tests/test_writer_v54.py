from contextlib import closing
from functools import partial

import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_mixed_v49 import Lifetimes
from cleanrl.weight_belief.evolved_writer_mixed_v54 import CreditPopulation


def test_reward_aligned_trace_and_mask():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    p = CreditPopulation(16, native=True)
    ctrl = CreditPopulation(16, native=True, history=False)
    g = torch.randn(16, 176, device="cuda") * .15
    for m in (p, ctrl):
        m.reset(g)
        m.boundary()
    incoming = torch.zeros_like(g)
    for t in range(3):
        x = torch.randn(16, 18, device="cuda")
        w = p.w.clone()
        f = torch.cat((x[:, :8], .1*x[:, 8:17], p.previous, x[:, 17:], x.new_ones(16, 1)), 1)
        h = (f[:, None] @ w[:, :25]).tanh().squeeze(1)
        for m in (p, ctrl):
            m.step(x)
        trace = p.history.view(16, 3, 44, 4)
        torch.testing.assert_close(trace[:, 0, :25], f.unsqueeze(-1).expand(-1, -1, 4))
        torch.testing.assert_close(trace[:, 1, :25], h[:, None].expand(-1, 25, -1))
        torch.testing.assert_close(trace[:, 0, 32:38], h[:, None].expand(-1, 6, -1))
        torch.testing.assert_close(trace[:, 1, 32:38], p.previous.unsqueeze(-1).expand(-1, -1, 4))
        torch.testing.assert_close(p.history[:, 2], incoming, atol=0, rtol=0)
        incoming = (p.w - w).flatten(1)
        if t == 0:
            assert torch.equal(p.w, ctrl.w)
        if t == 1:
            assert torch.equal(p.previous, ctrl.previous)
            assert not torch.equal(p.w, ctrl.w)
    p.boundary()
    assert not p.history.any()
    p.enabled[0].zero_()
    p.step(x)
    assert not p.history[0].any()
    assert torch.equal(p.incoming[0].flatten(), incoming[0])
    assert torch.equal(p.history[1:, 2], incoming[1:])
    p.reset(g)
    assert not p.history.any() and not p.incoming.any()


def test_erase_removes_all_history_after_falls():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    runner = Lifetimes(16, 1, native=True, population=partial(CreditPopulation, history=True))
    bank = torch.randn(16, 176, device="cuda") * .15
    seeds = np.random.default_rng(1).integers(10000000, size=(5, 16))
    with closing(make_mujoco_vector_env("Hopper-v4", 16, num_threads=2, max_episode_steps=1001, copy=False)) as env:
        runner.pop.reset(bank)
        start = runner.pop.counter.clone()
        scores, ages = runner.run(env, bank, seeds, [256]*5, erase=True)
        assert (ages < 256).any()
        assert torch.equal(runner.pop.counter - start,
                           torch.as_tensor(ages.sum(0)+5, device="cuda") * 2**24)
        repeated, _ = runner.run(env, bank, seeds, [256]*5, erase=True)
        np.testing.assert_array_equal(scores, repeated)


