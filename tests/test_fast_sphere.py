"""Matched write, graph replay and state contracts for the v13 controller."""

import numpy as np
import pytest
import torch

from cleanrl.shared.fast_sphere import FastPopulation
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v12 import GENES, Population


@pytest.mark.parametrize("n,midpoint", [(136, False), (272, False), (136, True)])
def test_matched_draw_and_replay(n, midpoint):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    genomes = torch.randn(n, GENES, device="cuda") * .15
    genomes[0].zero_()
    genomes[1, GENES // 2:].zero_()
    # Nonzero radius but zero output, to exercise the location fallback.
    genomes[2::5].mul_(3.)
    previous = torch.randn(n, 6, device="cuda").tanh()
    x = np.random.default_rng(1).standard_normal((n, 18), dtype=np.float32)
    fast = FastPopulation(n, midpoint=midpoint)
    ref = Population(n, action_head="tanh", midpoint=midpoint)
    graph = RolloutStepGraph(fast.step, 1, n, (18,), "cuda")

    def reset(model):
        model.reset(genomes)
        model.previous.copy_(previous)
        model.enabled[3::7].zero_()

    reset(ref)
    reset(fast)
    state = torch.cuda.get_rng_state()
    ref.step(torch.as_tensor(x, device="cuda"))
    end = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(state)
    action = graph.step(x).copy()
    assert torch.equal(end, torch.cuda.get_rng_state())
    assert torch.equal(fast.w.flatten(1)[3::7], genomes[3::7])
    np.testing.assert_array_equal(action, fast.previous.cpu().numpy())
    for name in ("previous", "w", "stats"):
        actual, expected = getattr(fast, name), getattr(ref, name)
        print(n, midpoint, name, "max error", (actual - expected).abs().max().item())
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1.e-5)

    first = fast.w.clone()
    reset(fast)
    graph.step(x)
    assert not torch.equal(fast.w, first)
    torch.cuda.set_rng_state(state)
    reset(fast)
    np.testing.assert_array_equal(graph.step(x), action)
    assert torch.equal(fast.w, first)
    for _ in range(128):
        graph.step(x)
    assert torch.equal(fast.w.flatten(1)[3::7], genomes[3::7])
    torch.testing.assert_close(fast.w.flatten(1).norm(dim=1), fast.radius[:, 0], atol=0., rtol=1.e-5)
    old = fast.w.clone()
    fast.boundary()
    assert torch.equal(fast.w, old)
    assert not fast.previous.count_nonzero()
