"""CUDA contracts for per-lane evolved writers and antithetic credit."""
import pytest
import torch

from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v1 import GENES, Population, estimate


@pytest.fixture
def population():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    n = 16
    genomes = torch.randn(n, GENES, device="cuda") * 0.15
    inputs = torch.randn(6, n, 18, device="cuda")
    inputs[0, :, -1] = 0  # No preceding reward at reset.
    return Population(n, device="cuda"), genomes, inputs


def rollout(p, genomes, inputs, *, enabled=True):
    p.reset(genomes)
    if not enabled:
        p.enabled.zero_()
    actions, deltas = [], []
    for x in inputs:
        actions.append(p.step(x)["action"].clone())
        deltas.append(p.delta.clone())
    return torch.stack(actions), torch.stack(deltas)


def test_reset_removes_history_and_reproduces_the_trajectory(population):
    p, genomes, inputs = population
    expected = rollout(p, genomes, inputs)
    actions, deltas = expected
    assert actions.shape == (6, 16, 6)
    assert deltas.shape == (6, 16, 6, 18)
    assert actions.isfinite().all() and actions.abs().max() <= 1
    assert deltas.isfinite().all() and deltas[-1].count_nonzero()
    rollout(p, -genomes, -inputs)
    p.reset(genomes)
    assert not p.delta.count_nonzero()
    assert (p.enabled == 1).all()
    torch.testing.assert_close(rollout(p, genomes, inputs), expected)


def test_changing_one_genome_and_its_experience_is_local(population):
    p, genomes, inputs = population
    actions, deltas = rollout(p, genomes, inputs)
    changed, perturbed = genomes.clone(), inputs.clone()
    changed[0].neg_()
    perturbed[:, 0].neg_()
    other_actions, other_deltas = rollout(p, changed, perturbed)
    torch.testing.assert_close(actions[:, 1:], other_actions[:, 1:])
    torch.testing.assert_close(deltas[:, 1:], other_deltas[:, 1:])
    assert not torch.equal(actions[:, 0], other_actions[:, 0])
    assert not torch.equal(deltas[:, 0], other_deltas[:, 0])


def test_previous_reward_changes_actions_through_writes(population):
    p, genomes, inputs = population
    positive, negative = inputs.clone(), inputs.clone()
    positive[2, :, -1] = 1
    negative[2, :, -1] = -1
    a, delta_a = rollout(p, genomes, positive)
    b, delta_b = rollout(p, genomes, negative)
    torch.testing.assert_close(a[:2], b[:2])
    torch.testing.assert_close(delta_a[:2], delta_b[:2])
    assert not torch.allclose(delta_a[2], delta_b[2])
    assert not torch.allclose(a[2], b[2])

    frozen_a, zero_a = rollout(p, genomes, positive, enabled=False)
    frozen_b, zero_b = rollout(p, genomes, negative, enabled=False)
    assert not zero_a.count_nonzero() and not zero_b.count_nonzero()
    torch.testing.assert_close(frozen_a, frozen_b)


def test_graph_replay_reads_new_genomes_and_enable_mask_after_reset(population):
    p, genomes, inputs = population
    p.reset(genomes)
    graph = RolloutStepGraph(p.step, 1, len(genomes), (18,), "cuda")
    host = inputs.cpu().numpy()
    for bank in (genomes, -genomes):
        p.reset(bank)
        p.enabled[::2].zero_()
        actions, deltas = [], []
        for row in inputs:
            actions.append(p.step(row)["action"].clone())
            deltas.append(p.delta.clone())
        p.reset(bank)
        p.enabled[::2].zero_()
        graph.reset()
        for row, action, delta in zip(host, actions, deltas):
            actual = torch.from_numpy(graph.step(row).copy()).cuda()
            torch.testing.assert_close(actual, action)
            torch.testing.assert_close(p.delta, delta)
        assert not p.delta[::2].count_nonzero() and p.delta[1::2].count_nonzero()


def test_antithetic_estimate_ascends_linear_return_and_reverses_on_swap():
    torch.manual_seed(1)
    noise = torch.randn(64, GENES, device="cuda")
    gradient = torch.randn(GENES, device="cuda")
    plus = noise @ gradient
    minus = -plus
    direction = estimate(noise, plus, minus)
    assert direction.shape == (GENES,) and direction.isfinite().all()
    assert direction @ gradient > 0
    torch.testing.assert_close(estimate(noise, minus, plus), -direction)


def test_equal_payoffs_give_no_direction():
    torch.manual_seed(1)
    noise = torch.randn(64, GENES, device="cuda")
    constant = noise.new_full((len(noise),), 3.0)
    torch.testing.assert_close(estimate(noise, constant, constant), noise.new_zeros(GENES), rtol=0, atol=0)
