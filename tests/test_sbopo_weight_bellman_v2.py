"""V2 changes the posterior center and preserves v1's frozen-design perturbations."""
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_weight_bellman_v1 as v1
from cleanrl.sbopo import ppo_continuous_action_sbopo_weight_bellman_v2 as v2
from cleanrl.shared.runtime import configure_runtime


def test_point_control_matches_both_td_heads_and_the_actor_gradient():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    agent = v2.Agent(17, 6, v2.Args()).cuda()
    weights, stats = v2.fit_weights(agent, {}, torch.randn_like(agent.weights), 1., 256, False)
    assert stats.failures == 0
    agent.install(weights)
    obs = torch.randn(128, 17, device="cuda")
    draw = torch.arange(len(obs), device="cuda") % 8
    action = agent.actor(obs, torch.zeros_like(agent.codes[draw]))
    q = agent.q_values(obs, action, target=True)
    torch.testing.assert_close((agent.phi(obs, action) * agent.weights[draw]).sum(-1), q)
    expected = -q.min(1).values.mean()
    params = list(agent.actor.parameters())
    torch.testing.assert_close(torch.autograd.grad(v2.actor_loss(agent, obs, draw), params),
                               torch.autograd.grad(expected, params))
    assert agent.codes.count_nonzero() == 0


@torch.no_grad()
def test_perturbations_preserve_v1_covariance_and_ignore_reward_offsets():
    torch.manual_seed(1)
    agent = v2.Agent(17, 6, v2.Args(hidden_dim=32, draws=4)).cuda()
    prior = torch.randn_like(agent.weights) * agent.tau
    agent.install(prior)
    n = 259
    data = dict(obs=torch.randn(n, 17, device="cuda"), action=torch.randn(n, 6, device="cuda").tanh(),
                next_obs=torch.randn(n, 17, device="cuda"), discount=torch.full((n,), .99, device="cuda"),
                reward=torch.zeros(n, device="cuda"), noise=torch.randn(n, 4, 2, device="cuda"))
    delta, _ = v1.fit_weights(agent, data, prior, .3, 128, True)
    data["reward"].fill_(100.)
    fitted, stats = v2.fit_weights(agent, data, prior, .3, 128, True)
    assert stats.max_residual <= 1e-10
    torch.testing.assert_close(fitted - agent.readout(), delta)
