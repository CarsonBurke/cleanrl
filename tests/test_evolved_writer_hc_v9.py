"""CUDA contracts for a fully mutable inherited matrix and global survival."""
import numpy as np
import pytest
import torch

from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v9 import D, GENES, Population, reproduce, select


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def test_every_coordinate_is_writable_and_disabled_lanes_preserve_inheritance():
    n = 16
    assert D == 25 and GENES == 2 * D * D
    p = Population(n, device="cuda")
    genomes = torch.randn(n, GENES, device="cuda") * 0.15
    inherited = genomes.view(n, 2 * D, D).clone()
    p.reset(genomes)
    assert torch.equal(p.w, inherited)
    p.enabled[::2].zero_()
    changed = torch.zeros_like(inherited[0], dtype=torch.bool)
    for x in torch.randn(8, n, 18, device="cuda"):
        action = p.step(x)["action"]
        assert action.shape == (n, 6)
        assert action.isfinite().all() and action.abs().max() <= 1
        assert torch.isfinite(p.w).all()
        assert torch.equal(p.w[::2], inherited[::2])
        changed |= (p.w[1::2] != inherited[1::2]).any(0)
    assert changed.all(), (~changed).nonzero().tolist()
    assert torch.equal(genomes, inherited.flatten(1))
    adapted = p.w.clone()
    assert p.previous.count_nonzero()
    p.boundary()
    assert not p.previous.count_nonzero()
    assert torch.equal(p.w, adapted)
    p.reset(genomes)
    assert torch.equal(p.w, inherited)
    assert (p.enabled == 1).all()


def test_graph_matches_eager_across_new_genomes_and_physical_resets():
    n = 16
    eager = Population(n, device="cuda")
    captured = Population(n, device="cuda")
    banks = torch.randn(2, n, GENES, device="cuda") * 0.15
    captured.reset(banks[0])
    graph = RolloutStepGraph(captured.step, 1, n, (18,), "cuda")
    inputs = torch.randn(6, n, 18, device="cuda")
    inputs[::3, :, -1] = 0
    host = inputs.cpu().numpy()
    for offset, genomes in enumerate(banks):
        graph.reset()
        for p in (eager, captured):
            p.reset(genomes)
            p.enabled[offset::2].zero_()
        for t, x in enumerate(inputs):
            if t == 3:
                eager.boundary()
                captured.boundary()
            expected = eager.step(x)["action"]
            actual = torch.from_numpy(graph.step(host[t]).copy()).cuda()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(captured.w, eager.w)
            torch.testing.assert_close(captured.previous, eager.previous)


def test_current_action_precedes_self_modification():
    # The twins act from identical weights. Only the enabled twin writes
    # changes that survive a physical reset and alter its next action.
    n = 8
    p = Population(2 * n, device="cuda")
    p.reset((torch.randn(n, GENES, device="cuda") * 0.15).repeat(2, 1))
    p.enabled[n:].zero_()
    x = torch.randn(n, 18, device="cuda").repeat(2, 1)
    live, frozen = p.step(x)["action"].chunk(2)
    torch.testing.assert_close(live, frozen)
    assert not torch.equal(p.w[:n], p.w[n:])
    p.boundary()
    live, frozen = p.step(x)["action"].chunk(2)
    assert not torch.allclose(live, frozen)


def test_reproduction_preserves_eight_initial_genomes():
    parents = torch.randn(8, GENES, device="cuda") * 0.15
    original = parents.clone()
    bank = reproduce(parents)
    assert bank.shape == (32, GENES)
    assert torch.equal(parents, original)
    assert torch.equal(bank[:8], original)
    assert torch.isfinite(bank).all()
    assert torch.unique(bank, dim=0).shape[0] == 32


def test_global_selection_uses_both_signs_and_repeats_and_ignores_evaluation():
    bank = torch.randn(32, GENES, device="cuda")
    scores = np.zeros((4, 160))
    # All eight winners come from one former v5 breeding group. The two
    # reset sequences disagree, and individual sign returns are misleading.
    winners = np.array([9, 25, 0, 17, 8, 1, 24, 16])
    merit = np.zeros(32)
    merit[winners] = np.arange(8, 0, -1)
    offset = 100 * np.arange(32)
    scores[0, :32] = offset
    scores[1, 32:64] = -3 * offset
    scores[2, 64:96] = 4 * merit - offset
    scores[3, 96:128] = 3 * offset
    expected = np.stack((-offset, 2 * merit + offset))
    original = bank[winners].clone()
    for sign in (-1, 1):
        scores[:, 128:] = sign * 1e9 * np.arange(32)
        parents, paired, indices = select(bank, scores)
        np.testing.assert_array_equal(paired, expected)
        np.testing.assert_array_equal(indices, winners)
        assert torch.equal(parents, original)
    bank.zero_()
    assert torch.equal(parents, original)


def test_global_projection_keeps_relative_layer_changes_and_handles_zero_proposal():
    from cleanrl.weight_belief.evolved_writer_hc_v9 import project
    w = torch.ones(2, 2, 2, device="cuda")
    proposed = torch.zeros_like(w)
    proposed[0, 0] = 3.
    radius = torch.linalg.vector_norm(w, dim=(1, 2), keepdim=True)
    result = project(w, proposed, radius, torch.ones_like(radius))
    assert result[0, 1].count_nonzero() == 0
    torch.testing.assert_close(result[1], w[1])
    torch.testing.assert_close(result.flatten(1).norm(dim=1), radius.flatten())


def test_inherited_radius_survives_sustained_writes():
    p = Population(16)
    p.reset(torch.randn(16, GENES, device="cuda") * .15)
    for _ in range(260):
        p.step(torch.randn(16, 18, device="cuda"))
    torch.testing.assert_close(p.w.flatten(1).norm(dim=1), p.initial.flatten(1).norm(dim=1))
    assert not torch.allclose(p.w[:, :D].norm(), p.initial[:, :D].norm())


def test_exactly_v6_with_one_projection():
    from cleanrl.weight_belief.evolved_writer_hc_v6 import Population as Unbounded
    a, b = Population(16), Unbounded(16)
    genomes = torch.randn(16, GENES, device="cuda") * .15
    a.reset(genomes)
    b.reset(genomes)
    x = torch.randn(16, 18, device="cuda")
    torch.testing.assert_close(a.step(x)["action"], b.step(x)["action"])
    torch.testing.assert_close(a.w, b.w * a.radius / b.w.norm(dim=(1, 2), keepdim=True))
