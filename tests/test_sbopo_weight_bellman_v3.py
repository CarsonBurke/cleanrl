"""Compact weight codes preserve current-draw geometry. TD still clips the twins."""
import pytest
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_weight_bellman_v2 as v2
from cleanrl.sbopo import ppo_continuous_action_sbopo_weight_bellman_v3 as v3


@pytest.mark.parametrize("draws", [1, 8, 16])
def test_compact_geometry(draws):
    torch.manual_seed(1)
    raw = torch.randn(draws, 513, device="cuda")
    raw[0].copy_(raw[-1])
    raw -= raw.mean(0)
    code = v3.compact_codes(raw)
    assert code.shape == (draws, 16)
    torch.testing.assert_close(code.double() @ code.double().T, raw.double() @ raw.double().T,
                               rtol=2e-6, atol=2e-5)
    torch.testing.assert_close(code[0], code[-1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v3.compact_codes(torch.zeros_like(raw)), torch.zeros_like(code))


def test_full_width_minimum_reproduces_v2():
    torch.manual_seed(1)
    prev = v2.Agent(17, 6, v2.Args()).cuda()
    curr = v3.Agent(17, 6, v3.Args(compact=False, actor_average=False)).cuda()
    curr.load_state_dict(prev.state_dict())
    obs = torch.randn(128, 17, device="cuda")
    draw = torch.arange(128, device="cuda") % 8
    weights = torch.randn_like(prev.weights)
    prev.install(weights)
    curr.install(weights)
    torch.testing.assert_close(curr.codes, prev.codes)
    torch.testing.assert_close(v2.actor_loss(prev, obs, draw), v3.actor_loss(curr, obs, draw))


def test_mean_actor_and_clipped_backup():
    torch.manual_seed(1)
    agent = v3.Agent(17, 6, v3.Args()).cuda()
    agent.install(torch.randn_like(agent.weights))
    obs, nxt = torch.randn(2, 128, 17, device="cuda")
    draw = torch.arange(128, device="cuda") % 8
    r, discount = torch.rand(2, 128, device="cuda")
    a = agent.actor(obs, agent.codes[draw])
    q = (agent.phi(obs, a) * agent.weights[draw]).sum(-1)
    torch.testing.assert_close(v3.actor_loss(agent, obs, draw), -q.mean())
    nxt_a = agent.actor(nxt, agent.codes[draw])
    target = r + discount * agent.q_values(nxt, nxt_a, target=True).amin(1)
    td = agent.q_values(obs, a) - target[:, None]
    loss = v3.critic_loss(agent, obs, a, nxt, r, discount, draw)[1]
    torch.testing.assert_close(loss, td.square().mean())


def test_delayed_payoff_counts_and_discount():
    import numpy as np
    diff = np.zeros((4, 448))
    diff[:, 0] = [-1, -1, 1, 0]
    diff[:, 10] = [2, 0, -2, 0]
    panel = dict(first=diff, policy=diff, sample_q=np.ones(4), center_q=np.zeros(4))
    metrics = v3.payoff_metrics(panel, .99)
    assert metrics["first/gain_10"] == -.25
    assert metrics["first/cost_rate"] == .5
    assert metrics["first/payback_rate"] == .25
    assert metrics["first/reverse_rate"] == .25
    assert v3.payoff_metrics(panel, .9)["first/payback_rate"] == 0


def test_frozen_branches_coincide_for_identical_draws():
    from contextlib import ExitStack
    import numpy as np
    args = v3.Args(num_envs=2)
    agent = v3.Agent(17, 6, args).cuda()
    with ExitStack() as stack:
        live = v3.make_mujoco_vector_env(args.env_id, 2, num_threads=2)
        stack.callback(live.close)
        raw, _ = live.reset(seed=1)
        original = live.envs[0].unwrapped.data.qpos.copy()
        audit = v3.PairedAudit(agent, args, stack, "native")
        mu = torch.zeros(17, device="cuda")
        panel = audit.run(agent, live, raw, mu, mu + 1, np.array([0, 1]))
        np.testing.assert_array_equal(original, live.envs[0].unwrapped.data.qpos)
        np.testing.assert_array_equal(panel["first"], 0)
        np.testing.assert_array_equal(panel["policy"], 0)
        agent.install(torch.randn_like(agent.weights))
        panel = audit.run(agent, live, raw, mu, mu + 1, np.array([0, 1]))
        assert np.abs(panel["first"]).sum() > 0
        np.testing.assert_array_equal(panel["first"][:, 0], panel["policy"][:, 0])
        assert np.isfinite(audit.evaluate_center(agent, mu, mu + 1)).all()
