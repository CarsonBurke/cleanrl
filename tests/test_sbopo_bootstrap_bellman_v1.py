"""Check consistent draw selection through both sides of the Bellman equation."""
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_bootstrap_bellman_v1 as bb
from cleanrl.shared.runtime import configure_runtime


def test_weighted_bellman_and_policy_gradient():
    configure_runtime()
    torch.manual_seed(1)
    agent = bb.Agent(17, 6, bb.Args(draws=4)).cuda()
    obs, nxt = torch.randn(2, 256, 17, device="cuda")
    action = torch.randn(256, 6, device="cuda").tanh()
    reward, mass = torch.randn(2, 256, device="cuda")
    mass = mass.exp()
    row = torch.arange(256, device="cuda")
    draw = row % 4
    discount = (row % 5 != 0) * 0.99
    compiled = torch.compile(bb.critic_loss, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    _, loss, _, _ = compiled(agent, obs, action, nxt, reward, discount, draw, mass)
    with torch.no_grad():
        successor = agent.actor(nxt, agent.codes[draw])
        target = reward + discount * agent.q_values(nxt, successor, target=True)[row, draw].amin(-1)
    error = agent.q_values(obs, action)[row, draw] - target[:, None]
    expected = (error.square().mean(1) * mass).mean()
    torch.testing.assert_close(loss, expected)
    params = list(agent.critic.parameters())
    torch.testing.assert_close(torch.autograd.grad(loss, params), torch.autograd.grad(expected, params),
                               atol=1e-5, rtol=1e-4)
    policy = agent.actor(obs, agent.codes[draw])
    expected = -agent.q_values(obs, policy, target=True)[row, draw].amin(-1).mean()
    params = list(agent.actor.parameters())
    torch.testing.assert_close(torch.autograd.grad(bb.actor_loss(agent, obs, draw), params),
                               torch.autograd.grad(expected, params))


def test_identical_policies_have_zero_matching_gain():
    agent = bb.Agent(17, 6, bb.Args(draws=4)).cuda()
    with torch.no_grad():
        agent.actor.net[0].weight[:, 17:].zero_()
    metrics = bb.disagreement(agent, torch.randn(128, 17, device="cuda"))
    assert metrics["belief/action_disagreement"] < 1e-6
    assert abs(metrics["belief/own_draw_gain"]) < 1e-6
