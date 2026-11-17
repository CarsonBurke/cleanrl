"""Contracts of the advantage-weighted pseudolikelihood update (energy AWR-PL v4)."""
import numpy as np
import pytest
import torch


@pytest.fixture
def setup():
    import gymnasium as gym

    from cleanrl.ppo_continuous_action_sepclip_energy_awr_pl_v4 import Agent, Args

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    class Spaces:
        single_action_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        single_observation_space = gym.spaces.Box(-np.inf, np.inf, (17,), np.float64)

    torch.manual_seed(0)
    args = Args()
    agent = Agent(Spaces(), args).cuda()
    with torch.no_grad():
        agent.actor.readout_gain.normal_()  # switch the energy terms on
    observations = torch.randn(256, 17, device="cuda")
    cells = torch.randint(args.bins, (256, 6), device="cuda")
    return agent, args, observations, cells


def test_gradient_at_old_policy_is_the_advantage_weighted_pseudolikelihood(setup):
    from cleanrl.ppo_continuous_action_sepclip_energy_awr_pl_v4 import advantage_force, awr_pl_loss

    agent, args, observations, cells = setup
    with torch.no_grad():
        old_log_q = agent.energy.conditional_logits(agent.actor(observations), cells).log_softmax(-1)
    force, _ = advantage_force(torch.randn(256, device="cuda"), args)
    zeros = torch.zeros(256, device="cuda")
    loss, metrics = awr_pl_loss(agent, observations, cells, old_log_q, force, zeros, zeros, args)
    assert abs(metrics[3].item()) < 1e-6  # KL to itself
    actor = tuple(agent.actor.parameters())
    got = torch.autograd.grad(loss, actor, retain_graph=True)
    log_q = agent.energy.conditional_logits(agent.actor(observations), cells).log_softmax(-1)
    pl = log_q.gather(-1, cells.unsqueeze(-1)).squeeze(-1).sum(-1)
    want = torch.autograd.grad(-(force * pl).mean(), actor)
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-6)
    (alpha_grad,) = torch.autograd.grad(loss, agent.log_alpha)
    assert alpha_grad > 0  # under the KL target the dual shrinks alpha


def test_kl_brake_is_the_exact_conditional_kl(setup):
    from cleanrl.ppo_continuous_action_sepclip_energy_awr_pl_v4 import awr_pl_loss

    agent, args, observations, cells = setup
    with torch.no_grad():
        old_log_q = agent.energy.conditional_logits(agent.actor(observations), cells).log_softmax(-1)
        agent.actor.readout_gain.mul_(1.3)
        new_log_q = agent.energy.conditional_logits(agent.actor(observations), cells).log_softmax(-1)
    zeros = torch.zeros(256, device="cuda")
    _, metrics = awr_pl_loss(agent, observations, cells, old_log_q, zeros, zeros, zeros, args)
    exact = torch.distributions.kl_divergence(torch.distributions.Categorical(logits=old_log_q),
                                              torch.distributions.Categorical(logits=new_log_q)).sum(-1).mean()
    torch.testing.assert_close(metrics[3], exact, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("weighting", ["chi2", "exp"])
def test_target_weights_are_a_density_ratio(weighting):
    from cleanrl.ppo_continuous_action_sepclip_energy_awr_pl_v4 import Args, advantage_force

    advantages = torch.distributions.StudentT(2.0).sample((4096,))
    weights, ess = advantage_force(advantages, Args(weighting=weighting))
    assert weights.min() >= 0 and abs(weights.mean().item() - 1) < 1e-4 and 0 < ess.item() < 1
