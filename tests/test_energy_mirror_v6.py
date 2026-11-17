"""Contracts of the cross-fit, reliability-shrunk mirror step (v6)."""
import numpy as np
import pytest
import torch


def test_reliability_is_one_for_equal_fields_and_near_zero_for_independent_ones():
    from cleanrl.ppo_continuous_action_sepclip_energy_mirror_v6 import reliability

    generator = torch.Generator().manual_seed(0)
    old_log_q = torch.randn(4096, 6, 16, generator=generator).log_softmax(-1)
    field = torch.randn(4096, 6, 16, generator=generator)
    assert abs(reliability(old_log_q, torch.stack((field, 3 * field + 1))).item() - 1) < 1e-5
    other = torch.randn(4096, 6, 16, generator=generator)
    assert abs(reliability(old_log_q, torch.stack((field, other))).item()) < 0.03
    signal = torch.stack((field + 1.0 * other, field + 1.0 * torch.randn(4096, 6, 16, generator=generator)))
    assert abs(reliability(old_log_q, signal).item() - 0.5) < 0.03  # var(s) / (var(s) + var(e))


def test_shrink_scales_the_solved_inverse_temperature():
    from cleanrl.ppo_continuous_action_sepclip_energy_mirror_v6 import mirror_targets

    generator = torch.Generator().manual_seed(1)
    old_log_q = torch.randn(512, 6, 64, generator=generator).log_softmax(-1)
    field = 0.1 * torch.randn(512, 6, 64, generator=generator)
    full, inverse_temperature, kl_full = mirror_targets(old_log_q, field, 0.02, 40)
    shrunk, same, kl_shrunk = mirror_targets(old_log_q, field, 0.02, 40, torch.tensor(0.5))
    torch.testing.assert_close(same, inverse_temperature)
    torch.testing.assert_close(shrunk, (old_log_q + 0.5 * inverse_temperature * field).log_softmax(-1))
    assert kl_shrunk < 0.3 * kl_full  # ~ quadratic in the step


def test_each_head_fits_only_its_fold():
    import gymnasium as gym

    from cleanrl.ppo_continuous_action_sepclip_energy_mirror_v6 import Agent, Args, advantage_loss

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    class Spaces:
        single_action_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        single_observation_space = gym.spaces.Box(-np.inf, np.inf, (17,), np.float64)

    torch.manual_seed(0)
    agent = Agent(Spaces(), Args()).cuda()
    agent.normalize_matrices()
    observations = torch.randn(256, 17, device="cuda")
    cells = torch.randint(64, (256, 6), device="cuda")
    with torch.no_grad():
        old_head = agent.actor(observations)
    fold = torch.zeros(256, dtype=torch.bool, device="cuda")  # everything in fold 0
    loss, _ = advantage_loss(agent, observations, cells, old_head, torch.randn(256, device="cuda"), fold)
    loss.backward()
    half = agent.advantage.readout_gain.numel() // 2
    gain = agent.advantage.readout_gain.grad
    assert gain[:half].abs().sum() > 0 and gain[half:].abs().sum() == 0
