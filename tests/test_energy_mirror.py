"""Contracts of the energy mirror step (v5): advantage critic field, eta solve, distillation."""
import numpy as np
import pytest
import torch

from cleanrl.shared.energy_gibbs import EnergyGibbs
from cleanrl.shared.energy_sweep import head_size


def heads(rows, act_dim, seed):
    generator = torch.Generator().manual_seed(seed)
    return (1.5 * torch.randn(rows, head_size(act_dim), generator=generator, dtype=torch.float64),
            torch.randn(rows, head_size(act_dim), generator=generator, dtype=torch.float64))


def test_field_is_the_advantage_change_of_each_single_cell_move():
    from cleanrl.ppo_continuous_action_sepclip_energy_mirror_v5 import advantage_terms

    rows, act_dim, bins = 32, 4, 9
    energy = EnergyGibbs(act_dim, bins).double()
    old_head, advantage_head = heads(rows, act_dim, 0)
    cells = torch.randint(bins, (rows, act_dim), generator=torch.Generator().manual_seed(1))
    field, value = advantage_terms(energy, old_head, advantage_head, cells)
    for i in range(act_dim):
        for k in range(bins):
            moved = cells.clone()
            moved[:, i] = k
            _, moved_value = advantage_terms(energy, old_head, advantage_head, moved)
            torch.testing.assert_close(moved_value - value, field[:, i, k] - field.gather(-1, cells.unsqueeze(-1))[:, i, 0])


def test_advantage_is_centered_under_the_independent_base():
    from cleanrl.ppo_continuous_action_sepclip_energy_mirror_v5 import advantage_terms
    import itertools

    act_dim, bins = 3, 5
    energy = EnergyGibbs(act_dim, bins).double()
    old_head, advantage_head = heads(1, act_dim, 2)
    joint = torch.tensor(list(itertools.product(range(bins), repeat=act_dim)))
    n = len(joint)
    _, value = advantage_terms(energy, old_head.expand(n, -1), advantage_head.expand(n, -1), joint)
    base, _ = energy.features(old_head)
    prob = base.softmax(-1)[0]
    weight = prob[0, joint[:, 0]] * prob[1, joint[:, 1]] * prob[2, joint[:, 2]]
    assert abs((weight * value).sum().item()) < 1e-9


def test_mirror_targets_hit_the_kl_budget():
    from cleanrl.ppo_continuous_action_sepclip_energy_mirror_v5 import mirror_targets

    generator = torch.Generator().manual_seed(3)
    old_log_q = torch.randn(512, 6, 64, generator=generator).log_softmax(-1)
    field = 0.1 * torch.randn(512, 6, 64, generator=generator)
    target, inverse_temperature, kl = mirror_targets(old_log_q, field, 0.02, 40)
    assert abs(kl.item() - 0.02) < 1e-4
    torch.testing.assert_close(target, (old_log_q + inverse_temperature * field).log_softmax(-1))


def test_trainer_losses_are_finite_and_advantage_starts_at_zero():
    import gymnasium as gym

    from cleanrl.ppo_continuous_action_sepclip_energy_mirror_v5 import Agent, Args, advantage_loss, distill_loss

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    class Spaces:
        single_action_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        single_observation_space = gym.spaces.Box(-np.inf, np.inf, (17,), np.float64)

    torch.manual_seed(0)
    args = Args()
    agent = Agent(Spaces(), args).cuda()
    agent.normalize_matrices()
    observations = torch.randn(256, 17, device="cuda")
    cells = torch.randint(args.bins, (256, 6), device="cuda")
    with torch.no_grad():
        old_head = agent.actor(observations)
        old_log_q = agent.energy.conditional_logits(old_head, cells).log_softmax(-1)
    assert torch.count_nonzero(agent.advantage(observations)) == 0
    loss, _ = advantage_loss(agent, observations, cells, old_head, torch.randn(256, device="cuda"))
    loss.backward()
    assert agent.advantage.readout_gain.grad.abs().sum() > 0
    zeros = torch.zeros(256, device="cuda")
    loss, metrics = distill_loss(agent, observations, cells, old_log_q, zeros, zeros, args)
    assert abs(metrics[0].item()) < 1e-5 and torch.isfinite(metrics).all()
