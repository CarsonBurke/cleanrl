"""Contracts of the coupled Beta chain: its control limit, host/device agreement and host draws."""
import numpy as np
import pytest
import torch
from scipy import stats
from torch.distributions import Beta

from cleanrl.shared.beta_chain import BetaChain, BetaChainSampler, head_size, pair_count


def random_head(rows, act_dim, scale, seed):
    head = scale * torch.randn(rows, head_size(act_dim), generator=torch.Generator().manual_seed(seed))
    head[:, :2 * act_dim] = head[:, :2 * act_dim].abs() * 3.0  # concentrations from ~2 to ~20
    return head


def test_without_coupling_every_conditional_is_the_base_beta():
    act_dim = 6
    head = random_head(32, act_dim, 1.5, seed=0).double()
    native = torch.rand(32, act_dim, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    head[:, 2 * act_dim:] = 0.0
    chain = BetaChain(act_dim)
    alpha, beta = chain.conditionals(head, native)
    sa, sb = chain.base(head)
    torch.testing.assert_close(alpha, 1 + sa)
    torch.testing.assert_close(beta, 1 + sb)
    log_prob, _ = chain.log_prob_entropy(head, native)
    torch.testing.assert_close(log_prob, Beta(1 + sa, 1 + sb).log_prob(native).sum(-1))


def test_conditionals_depend_only_on_earlier_cells():
    act_dim = 5
    head = random_head(8, act_dim, 1.0, seed=2).double()
    native = torch.rand(8, act_dim, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    jacobian = torch.autograd.functional.jacobian(
        lambda u: torch.stack(BetaChain(act_dim).conditionals(head, u)).sum(1), native)  # (2, d, B, d)
    influence = jacobian.abs().sum((0, 2))  # [i, j]: does cell j move cell i's conditional
    lower = torch.ones(act_dim, act_dim, dtype=torch.bool).tril(-1)
    assert torch.all(influence[~lower] == 0) and torch.all(influence[lower] > 0)


@pytest.mark.parametrize("flags", [(True, True), (True, False), (False, True)])
def test_host_concentrations_match_device_conditionals(flags):
    rows, act_dim = 256, 6
    head = random_head(rows, act_dim, 1.0, seed=4)
    sampler = BetaChainSampler(rows, act_dim, -np.ones(act_dim), np.ones(act_dim), seed=5,
                               mode_coupling=flags[0], precision_coupling=flags[1])
    native, actions = sampler(np.ascontiguousarray(head.numpy()))
    alpha, beta = BetaChain(act_dim, *flags).double().conditionals(head.double(), torch.as_tensor(native).double())
    np.testing.assert_allclose(sampler.concentrations[..., 0], alpha.numpy(), rtol=2e-4)
    np.testing.assert_allclose(sampler.concentrations[..., 1], beta.numpy(), rtol=2e-4)
    np.testing.assert_allclose(actions, -1.0 + 2.0 * native, atol=1e-6)


def test_host_draws_follow_their_conditionals():
    """Probability integral transform of every draw under its own conditional is uniform."""
    rows, act_dim = 20000, 4
    head = random_head(rows, act_dim, 1.0, seed=6)
    sampler = BetaChainSampler(rows, act_dim, np.zeros(act_dim), np.ones(act_dim), seed=7)
    native, _ = sampler(np.ascontiguousarray(head.numpy()))
    concentrations = sampler.concentrations.astype(np.float64)
    pit = stats.beta.cdf(native, concentrations[..., 0], concentrations[..., 1])
    for i in range(act_dim):
        assert stats.kstest(pit[:, i], "uniform").pvalue > 1e-3


def test_sampler_stream_is_seeded_and_advances():
    act_dim = 3
    head = np.ascontiguousarray(random_head(16, act_dim, 1.0, seed=8).numpy())
    first = [BetaChainSampler(16, act_dim, np.zeros(act_dim), np.ones(act_dim), seed=9)(head)[0].copy()
             for _ in range(2)]
    np.testing.assert_array_equal(first[0], first[1])
    sampler = BetaChainSampler(16, act_dim, np.zeros(act_dim), np.ones(act_dim), seed=9)
    assert not np.array_equal(sampler(head)[0].copy(), sampler(head)[0])


def test_trainer_host_mirror_matches_device_actor():
    import gymnasium as gym

    from cleanrl.ppo_continuous_action_sepclip_beta_chain_v3 import Agent, Args, ResidualHostMirror

    if not torch.cuda.is_available():
        return

    class Spaces:
        single_action_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        single_observation_space = gym.spaces.Box(-np.inf, np.inf, (17,), np.float64)

    torch.manual_seed(0)
    agent = Agent(Spaces(), Args()).cuda()
    agent.normalize_matrices()
    assert agent.actor.head[0].out_features == head_size(6) == 12 + 2 * pair_count(6)
    observations = np.random.default_rng(5).standard_normal((16, 17)).astype(np.float32)
    host = ResidualHostMirror(agent.actor, 16)(observations)
    device = agent.actor(torch.as_tensor(observations, device="cuda"))
    np.testing.assert_allclose(host, device.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)
    native = torch.rand(16, 6, device="cuda")
    log_prob, entropy = agent.log_prob_entropy(device, native)
    alpha, beta = agent.chain.base(device)
    control = Beta(1 + alpha, 1 + beta).log_prob(native).sum(-1) - agent.log_action_scale_sum
    torch.testing.assert_close(log_prob.squeeze(-1), control)  # zero coupling gain at init
    assert entropy.shape == (16,)


def test_boundary_cells_and_large_couplings_stay_finite_and_agree():
    """Cells pinned near a bound (alpha ~ 1) with large G, K: bounded shifts, host == device."""
    rows, act_dim = 512, 6
    head = 10.0 * torch.randn(rows, head_size(act_dim), generator=torch.Generator().manual_seed(10))
    head[:, :2 * act_dim] = 12.0 * torch.randn(rows, 2 * act_dim, generator=torch.Generator().manual_seed(11))
    sampler = BetaChainSampler(rows, act_dim, np.zeros(act_dim), np.ones(act_dim), seed=12)
    native, _ = sampler(np.ascontiguousarray(head.numpy()))
    assert np.isfinite(native).all() and np.isfinite(sampler.concentrations).all()
    chain = BetaChain(act_dim).double()
    alpha, beta = chain.conditionals(head.double(), torch.as_tensor(native).double())
    np.testing.assert_allclose(sampler.concentrations[..., 0], alpha.numpy(), rtol=1e-3)
    np.testing.assert_allclose(sampler.concentrations[..., 1], beta.numpy(), rtol=1e-3)
    nu = sum(chain.base(head.double()))
    nu_ratio = ((alpha + beta - 2) / nu)[nu > 1e-6]  # 1 + m nu - 1 cancels below that
    assert torch.all(nu_ratio < np.exp(2) * (1 + 1e-6)) and torch.all(nu_ratio > np.exp(-2) * (1 - 1e-6))
    log_prob, _ = chain.log_prob_entropy(head.double(), torch.as_tensor(native).double())
    assert torch.isfinite(log_prob).all()


def test_nonfinite_concentrations_surface_as_nan_actions():
    act_dim = 2
    head = np.zeros((1, head_size(act_dim)), dtype=np.float32)
    head[0, 0] = np.inf
    native, actions = BetaChainSampler(1, act_dim, np.zeros(act_dim), np.ones(act_dim), seed=13)(head)
    assert not np.isfinite(actions).all()
