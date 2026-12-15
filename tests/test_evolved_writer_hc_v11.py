import numpy as np
import pytest
import torch

from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v11 import GENES, RADIUS, Population, ball_step, mutate, select


def test_interior_can_reach_arbitrary_other_interior():
    torch.manual_seed(1)
    w, target = torch.randn(2, 256, GENES, device="cuda") * .8
    direction = torch.nn.functional.normalize(target - w)
    end = ball_step(w, direction, torch.ones_like(w[:, :1]))
    torch.testing.assert_close(end.norm(dim=1), w.new_full((256,), RADIUS))
    fraction = (target - w).norm(dim=1, keepdim=True) / (end - w).norm(dim=1, keepdim=True)
    assert (fraction < 1).all()
    torch.testing.assert_close(ball_step(w, direction, fraction), target)


@pytest.mark.parametrize("head", ["tanh", "beta"])
def test_feedback_is_executed_action_and_weights_carry_across_boundaries(head):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    p = Population(32, action_head=head)
    graph = RolloutStepGraph(p.step, 1, 32, (18,), "cuda")
    genomes = torch.randn(32, GENES, device="cuda") * .15
    p.reset(genomes)
    x = np.random.default_rng(1).normal(size=(32, 18)).astype(np.float32)
    for _ in range(100):
        action = graph.step(x)
    assert np.abs(action).max() <= 1
    np.testing.assert_array_equal(action, p.previous.cpu().numpy())
    old = p.w.clone()
    assert (old.flatten(1).norm(dim=1) <= RADIUS + 1e-4).all()
    assert not torch.allclose(old.flatten(1), genomes)
    p.boundary()
    assert not p.previous.count_nonzero()
    assert torch.equal(old, p.w)
    p.reset(genomes)
    assert torch.equal(p.w.flatten(1), genomes)


def test_128_population_global_selection_and_reproduction():
    torch.manual_seed(1)
    bank = torch.randn(128, GENES, device="cuda") * .15
    scores = np.zeros((5, 272))
    scores[-1, 128:256] = np.arange(128)
    scores[:, 256:] = 1.e6
    parents, _, ids = select(bank, scores)
    np.testing.assert_array_equal(ids, np.arange(127, 95, -1))
    assert torch.equal(mutate(parents)[:32], bank[ids])
