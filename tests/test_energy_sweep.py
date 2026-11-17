"""Contracts of the ordered pairwise-energy distribution and its host sampler."""
import itertools

import numpy as np
import pytest
import torch

from cleanrl.shared.energy_sweep import EnergySweep, EnergySweepSampler, head_size


class FixedUniforms:
    """Stands in for ``numpy.random.Generator`` so the inverse CDF can be checked exactly."""

    def __init__(self, values):
        self.values = values

    def random(self, dtype, out):
        out[...] = self.values.astype(dtype)


def random_head(rows, act_dim, scale, seed):
    generator = torch.Generator().manual_seed(seed)
    return scale * torch.randn(rows, head_size(act_dim), generator=generator)


@pytest.mark.parametrize("unary,coupling", [(True, True), (False, True), (True, False), (False, False)])
def test_host_draws_follow_device_conditionals(unary, coupling):
    rows, act_dim, bins = 64, 6, 64
    head = random_head(rows, act_dim, 2.0, seed=0)
    head[:, :2 * act_dim] = 4.0 * head[:, :2 * act_dim].abs()  # include narrow policies
    uniforms = np.random.default_rng(1).random((rows, act_dim, 2))
    sampler = EnergySweepSampler(rows, act_dim, -np.ones(act_dim), np.ones(act_dim), bins,
                                 unary=unary, coupling=coupling)
    drawn, actions = sampler(np.ascontiguousarray(head.numpy()), FixedUniforms(uniforms))
    model = EnergySweep(act_dim, bins, unary=unary, coupling=coupling)
    indices = torch.as_tensor(drawn).long()
    probs = model.conditional_logits(head.double(), indices).softmax(-1)
    cdf = probs.cumsum(-1)
    lower = torch.cat((torch.zeros_like(cdf[..., :1]), cdf[..., :-1]), -1)
    u = torch.as_tensor(uniforms[..., 0], dtype=torch.float64).unsqueeze(-1)
    picked_lower = lower.gather(-1, indices.unsqueeze(-1))
    picked_upper = cdf.gather(-1, indices.unsqueeze(-1))
    assert torch.all(picked_lower <= u + 1e-4) and torch.all(u < picked_upper + 1e-4)
    expected = -1.0 + 2.0 * (drawn + uniforms[..., 1].astype(np.float32)) / bins
    np.testing.assert_allclose(actions, expected, atol=1e-6)


def test_joint_is_normalized_and_entropy_follows_chain_rule():
    act_dim, bins = 3, 6
    model = EnergySweep(act_dim, bins).double()
    head = random_head(1, act_dim, 1.5, seed=2).double()
    joint = torch.tensor(list(itertools.product(range(bins), repeat=act_dim)))
    log_prob, conditional_entropy = model.log_prob_entropy(head.expand(len(joint), -1), joint)
    log_mass = log_prob - act_dim * np.log(bins)
    assert torch.isclose(log_mass.exp().sum(), torch.tensor(1.0, dtype=torch.float64))
    joint_entropy = -(log_mass.exp() * log_mass).sum() - act_dim * np.log(bins)
    chain = (log_mass.exp() * conditional_entropy).sum()
    assert torch.isclose(joint_entropy, chain)


def test_disabled_terms_reduce_to_discretized_beta():
    act_dim, bins = 4, 32
    head = random_head(16, act_dim, 1.0, seed=3)
    bins_drawn = torch.randint(bins, (16, act_dim), generator=torch.Generator().manual_seed(4))
    plain = EnergySweep(act_dim, bins, unary=False, coupling=False)
    base, _ = plain.features(head)
    expected = base.log_softmax(-1).gather(-1, bins_drawn.unsqueeze(-1)).squeeze(-1).sum(-1)
    log_prob, _ = plain.log_prob_entropy(head, bins_drawn)
    torch.testing.assert_close(log_prob, expected + act_dim * np.log(bins))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the trainer's agent runs on CUDA")
def test_trainer_host_mirror_matches_device_actor_at_control_init():
    import gymnasium as gym

    from cleanrl.ppo_continuous_action_sepclip_energy_sweep_v1 import Agent, Args, ResidualHostMirror

    class Spaces:
        single_action_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        single_observation_space = gym.spaces.Box(-np.inf, np.inf, (17,), np.float64)

    torch.manual_seed(0)
    agent = Agent(Spaces(), Args()).cuda()
    agent.normalize_matrices()
    observations = np.random.default_rng(5).standard_normal((16, 17)).astype(np.float32)
    host = ResidualHostMirror(agent.actor, 16)(observations)
    device = agent.actor(torch.as_tensor(observations, device="cuda")).detach().cpu().numpy()
    np.testing.assert_allclose(host, device, rtol=1e-4, atol=1e-5)
    assert np.all(host[:, 24:] == 0.0)  # unary and pair rows start at zero gain
