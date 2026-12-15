"""Contracts for the single posterior-conditioned actor on ROCm."""
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_local_posterior_v1 as local
from cleanrl.shared.runtime import configure_runtime


def test_local_action_differences():
    torch.manual_seed(1)
    features = local.Features(17, 6, 3, 5).cuda()
    weights = torch.randn(4, 8, 30, device="cuda")
    offset = torch.randn(4, 8, 6, device="cuda").repeat_interleave(5, -1)
    codes = local.local_codes(features, weights)
    torch.testing.assert_close(codes, local.local_codes(features, weights + offset))
    a, b = torch.randn(2, 4, 8, 6, device="cuda").tanh()
    delta = features.hats(a) - features.hats(b)
    torch.testing.assert_close((weights * delta).sum(-1), (codes.sinh() * delta).sum(-1) / features.scale)


def test_draw_bootstrap_and_actor_gradient():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    agent = local.Agent(17, 6, local.Args(hash_planes=3)).cuda()
    raw = torch.randn(512, 17, device="cuda")
    agent.features.start(raw)
    cell = agent.features.cell(raw)
    host = local.Features(17, 6, 3, 5)
    host.load_state_dict(agent.features.state_dict())
    assert (local.host_cells(host, raw.cpu().numpy()) == cell.cpu().numpy()).all()
    weights = torch.randn(4, 8, 30, device="cuda")
    weights[1].copy_(weights[0])
    codes = local.local_codes(agent.features, weights)
    compiled = torch.compile(local.bootstrap_chunk, dynamic=False, fullgraph=True, options={"triton.cudagraphs": False})
    with torch.no_grad():
        actions, values = compiled(agent, raw, codes, cell)
        torch.testing.assert_close(actions[0], actions[1])
        for k in range(4):
            action = agent.actor(raw, codes[k, cell])
            torch.testing.assert_close(actions[k], action)
            torch.testing.assert_close(values[k], agent.q_values(raw, action, target=True).min(1).values)
    sample = torch.arange(len(raw), device="cuda") % 4
    loss = local.actor_loss(agent, raw, cell, sample, codes, weights)[0]
    action = agent.actor(raw, codes[sample, cell])
    residual = local.epistemic(weights, cell, agent.features.hats(action))
    expected = -(agent.q_values(raw, action, target=True).min(1).values + residual.gather(0, sample[None])[0]).mean()
    params = list(agent.actor.parameters())
    torch.testing.assert_close(torch.autograd.grad(loss, params), torch.autograd.grad(expected, params))


def test_shared_critic_uses_sampled_successor_and_gain_cancels_base():
    torch.manual_seed(1)
    agent = local.Agent(17, 6, local.Args(hash_planes=3)).cuda()
    obs, nxt = torch.randn(2, 128, 17, device="cuda")
    cell = agent.features.cell(nxt)
    weights = torch.randn(4, 8, 30, device="cuda")
    codes = local.local_codes(agent.features, weights)
    draw = torch.arange(128, device="cuda") % 4
    action = torch.randn(128, 6, device="cuda").tanh()
    reward = torch.randn(128, device="cuda")
    discount = 0.99 * (draw != 2).float()
    with torch.no_grad():
        actions, values = local.bootstrap_chunk(agent, nxt, codes, cell)
        target = reward + discount * values.gather(0, draw[None])[0]
        expected = (agent.q_values(obs, action) - target[:, None]).square().mean()
        actual = local.critic_loss(agent, obs, action, nxt, reward, discount, codes[draw, cell])[1]
        torch.testing.assert_close(actual, expected)

        hats = agent.features.hats(actions)
        # [policy, scoring draw, state]
        scores = values[:, None, :] + torch.stack([local.epistemic(weights, cell, h) for h in hats])
        advantage = scores.diagonal(dim1=0, dim2=1).mean() - scores.mean()
        gain = local.epistemic(weights, cell, hats - hats.mean(0)).mean()
        torch.testing.assert_close(gain, advantage)
