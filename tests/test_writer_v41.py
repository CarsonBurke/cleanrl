from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v41 import BirthPopulation, MotorRollouts, restore_command_cost


@torch.no_grad()
def test_birth_and_hidden_gains():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    p = BirthPopulation(274, 4, 32, seed=1, random_weights=True)
    g = torch.randn(p.genes, device="cuda")*.1
    with closing(MotorRollouts(p, 128, 9, 1)) as runner:
        bank = g.repeat(128, 1)
        for _ in range(2):
            scores = runner.run(bank, g)
            assert scores.shape == (5, 274)
            for a in [runner.gain, p.initial]:
                assert torch.equal(a[:128], a[0].expand_as(a[:128]))
                assert torch.equal(a[128:256], a[128].expand_as(a[128:256]))
                assert not torch.equal(a[0], a[128])
            np.testing.assert_array_equal(scores[:, 0], scores[:, 127])
            torch.testing.assert_close(p.w.flatten(1).norm(dim=1), g[:124].norm().expand(274))
            assert (runner.gain >= .5).all() and (runner.gain <= 1).all()
            if _:
                assert not torch.equal(old, p.initial)
                assert not torch.equal(gain, runner.gain)
            old, gain = p.initial.clone(), runner.gain.clone()
    q = BirthPopulation(32, 4, 32, seed=1, random_weights=True, native=True)
    q.reset(g.repeat(32, 1))
    old = q.initial.clone()
    q.reset(g.repeat(32, 1))
    assert torch.equal(q.w, old) and torch.equal(old[:16], old[16:])
    assert not torch.equal(old[0], old[1])
    command = torch.rand_like(gain)
    applied = command*gain
    actual = restore_command_cost(1-.1*applied.square().sum(1), command, applied)
    torch.testing.assert_close(actual, 1-.1*command.square().sum(1))
