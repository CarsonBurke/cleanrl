"""GPU contracts for dense online writes across paired HalfCheetah episodes."""
import numpy as np
import pytest
import torch

from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v2 import signed_reward
from cleanrl.weight_belief.evolved_writer_hc_v3 import GENES, Population


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def test_every_weight_can_affect_every_other_written_weight():
    # One matched pair per input coordinate. Across draws, each output must
    # respond to each isolated intervention, including across actuator rows.
    dim = 6 * 18
    p = Population(2 * dim, device="cuda")
    peak = torch.zeros(dim, dim, device="cuda")
    for _ in range(5):
        bank = torch.randn(dim, GENES, device="cuda") * 0.15
        p.reset(bank.repeat(2, 1))
        p.step(torch.randn(dim, 18, device="cuda").repeat(2, 1))
        torch.testing.assert_close(p.w[:dim], p.w[dim:], rtol=0, atol=0)
        changes = torch.rand(dim, device="cuda") + 0.25
        p.w[dim:].add_(torch.diag(changes).view(dim, 6, 18))
        p.step(torch.randn(dim, 18, device="cuda").repeat(2, 1))
        effect = (p.w[dim:] - p.w[:dim]).abs().flatten(1)
        peak = torch.maximum(peak, effect)
    assert peak.isfinite().all()
    assert (peak > 1e-7).all(), (peak <= 1e-7).nonzero().tolist()


def test_boundary_preserves_adapted_weights_and_reset_restores_inheritance():
    n = 16
    p = Population(n, device="cuda")
    genomes = torch.randn(n, GENES, device="cuda") * 0.15
    p.reset(genomes)
    inherited = p.w.clone()
    inputs = torch.randn(4, n, 18, device="cuda")
    first = torch.stack([p.step(x)["action"].clone() for x in inputs])
    adapted = p.w.clone()
    assert not torch.allclose(adapted, inherited)
    assert p.previous.count_nonzero()
    p.boundary()
    assert not p.previous.count_nonzero()
    assert torch.equal(p.w, adapted)
    p.reset(genomes)
    assert torch.equal(p.w, inherited)
    assert not p.previous.count_nonzero()
    replay = torch.stack([p.step(x)["action"].clone() for x in inputs])
    torch.testing.assert_close(replay, first)
    torch.testing.assert_close(p.w, adapted)


def test_reward_changes_actions_only_when_writes_are_enabled():
    n = 8
    p = Population(4 * n, device="cuda")
    bank = torch.randn(n, GENES, device="cuda") * 0.15
    p.reset(bank.repeat(4, 1))
    p.enabled[2 * n:].zero_()
    frozen = p.w[2 * n:].clone()
    x = torch.randn(n, 18, device="cuda").repeat(4, 1)
    x[:, -1] = 0
    initial = p.step(x)["action"]
    torch.testing.assert_close(initial[:n], initial[n:2 * n])

    # Both pairs receive identical states, with opposite preceding rewards.
    x[:, -1].view(4, n)[::2].fill_(1)
    x[:, -1].view(4, n)[1::2].fill_(-1)
    positive, negative, fixed_positive, fixed_negative = p.step(x)["action"].chunk(4)
    assert not torch.allclose(p.w[:n], p.w[n:2 * n])
    assert not torch.allclose(positive, negative)
    assert torch.equal(p.w[2 * n:], frozen)
    torch.testing.assert_close(fixed_positive, fixed_negative)


def test_captured_steps_use_current_genomes_masks_and_boundary_state():
    n = 16
    p = Population(n, device="cuda")
    bank = torch.randn(n, GENES, device="cuda") * 0.15
    p.reset(bank)
    graph = RolloutStepGraph(p.step, 1, n, (18,), "cuda")
    inputs = torch.randn(6, n, 18, device="cuda")
    host = inputs.cpu().numpy()
    for offset, genomes in enumerate((bank, -bank)):
        p.reset(genomes)
        p.enabled[offset::2].zero_()
        expected = []
        for t, x in enumerate(inputs):
            if t == 3:
                p.boundary()
            expected.append((p.step(x)["action"].clone(), p.w.clone(), p.previous.clone()))

        graph.reset()
        p.reset(genomes)
        p.enabled[offset::2].zero_()
        for t, (action, weights, previous) in enumerate(expected):
            if t == 3:
                p.boundary()
            actual = torch.from_numpy(graph.step(host[t]).copy()).cuda()
            torch.testing.assert_close(actual, action)
            torch.testing.assert_close(p.w, weights)
            torch.testing.assert_close(p.previous, previous)


def test_reversing_velocity_reward_keeps_the_control_cost_negative():
    action = np.array([[1, -1, 0, 0, 0, 0], [0.5] * 6, [0] * 6, [1] * 6], dtype=np.float32)
    forward = np.array([4.0, -3.0, -2.0, 0.0])
    cost = 0.1 * np.square(action).sum(axis=1)
    raw = forward - cost
    signs = np.array([1, -1, -1, -1])
    np.testing.assert_allclose(signed_reward(raw, action, signs), signs * forward - cost, atol=1e-7)
    np.testing.assert_allclose(signed_reward(raw, action, np.ones_like(signs)), raw, atol=1e-7)


def test_final_intervention_isolates_history():
    from cleanrl.weight_belief.evolved_writer_hc_v2 import intervene
    m = 3
    pop = Population(4 + 8*m)
    pop.reset(torch.randn_like(pop.genomes))
    pop.w.normal_()
    before = pop.w.clone()
    intervene(pop, m)
    torch.testing.assert_close(pop.w[:-6*m], before[:-6*m])
    torch.testing.assert_close(pop.w[-6*m:-4*m], pop.initial[-6*m:-4*m])
    torch.testing.assert_close(pop.w[-4*m:-2*m], before[-4*m:-2*m].roll(m, 0))
    torch.testing.assert_close(pop.w[-2*m:], before[-2*m:])


def test_no_passive_forgetting_and_full_rank_local_write():
    p = Population(109)
    p.reset(torch.zeros(109, GENES, device="cuda"))
    p.w[1:].copy_(torch.eye(108, device="cuda").view(108, 6, 18))
    before = p.w.clone()
    x = torch.zeros(109, 18, device="cuda")
    p.step(x)
    torch.testing.assert_close(p.w, before, rtol=0, atol=0)
    p.local[:, 0].fill_(1)
    p.step(x)
    torch.testing.assert_close(p.w - before, .02 * before)
