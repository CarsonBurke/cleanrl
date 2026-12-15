"""CUDA contracts for SBOPO with an indexed TD(0) residual. Run through mlq."""

import numpy as np
import pytest
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_epinet_v1 as sb
from cleanrl.shared.runtime import configure_runtime


@pytest.fixture
def model():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    args = sb.Args()
    agent = sb.Agent(17, 6, args).cuda()
    # Exercise both the action and embedding paths even if the learned output
    # and the policy's index columns start at zero.
    with torch.no_grad():
        for parameter in agent.epinet.learned.parameters():
            parameter.normal_(std=0.07)
        agent.actor.net[0].weight[:, 17:].normal_(std=0.1)
    agent.refresh_targets()
    return agent, args


def test_antithetic_values_and_derivatives_cancel_at_the_same_action(model):
    agent, args = model
    obs = torch.randn(37, 17, device="cuda")
    action = torch.randn(37, 6, device="cuda", requires_grad=True)
    zsa = torch.randn(37, args.zs_dim, device="cuda", requires_grad=True)
    z = torch.randn(37, args.zeta_dim, device="cuda")

    def score(index):
        return agent.epinet(obs, action, zsa, index)

    plus, minus, zero = score(z), score(-z), score(torch.zeros_like(z))
    assert plus.shape == (len(obs),) and plus.std() > 0
    torch.testing.assert_close(plus, -minus)
    torch.testing.assert_close(zero, torch.zeros_like(zero))
    # A linear noise head would also satisfy oddness.
    assert not torch.allclose(score(2 * z), 2 * plus)
    for a, b, c in zip(*(torch.autograd.grad(x.sum(), (action, zsa)) for x in (plus, minus, zero))):
        assert a.abs().sum() > 0
        torch.testing.assert_close(a, -b)
        torch.testing.assert_close(c, torch.zeros_like(c))


def test_frozen_prior_and_in_place_target_refresh(model):
    agent, args = model
    online, target = agent.epinet, agent.epinet_target
    assert all(not p.requires_grad for p in online.prior.parameters())
    assert all(not p.requires_grad for p in target.parameters())
    pointers = [p.data_ptr() for p in target.parameters()]
    prior = {k: v.clone() for k, v in online.prior.state_dict().items()}
    x = tuple(torch.randn(32, width, device="cuda") for width in (17, 6, args.zs_dim, args.zeta_dim))
    before = target(*x)
    torch.testing.assert_close(online(*x), before)
    online(*x).square().mean().backward()
    assert all(p.grad is None for p in online.prior.parameters())
    with torch.no_grad():
        for parameter in online.learned.parameters():
            parameter.add_(parameter.grad, alpha=-0.01)
    assert not torch.allclose(online(*x), before)
    torch.testing.assert_close(target(*x), before)
    agent.refresh_targets()
    assert pointers == [p.data_ptr() for p in target.parameters()]
    torch.testing.assert_close(online.prior.state_dict(), prior, rtol=0, atol=0)
    torch.testing.assert_close(target(*x), online(*x))


@pytest.mark.parametrize("bonus_enabled", [True, False])
def test_actor_gradient_matches_separate_exploit_and_indexed_objectives(model, bonus_enabled):
    agent, args = model
    agent.bonus = bonus_enabled
    # Force the online critic, embedding, and correction out of sync. The
    # complete actor objective must use the same frozen snapshot.
    with torch.no_grad():
        for layer in (agent.fixed_encoder.zsa3, agent.critic.q3, agent.epinet.learned.out):
            layer.weight.add_(0.1)
    obs, raw = torch.randn(2, 128, 17, device="cuda")
    z = torch.randn(len(obs), args.zeta_dim, device="cuda")
    exploit = agent.actor(obs, torch.zeros_like(z))
    sample = agent.actor(obs, z)
    encoder = agent.fixed_encoder_target
    zsa = encoder.zsa(encoder.zs(obs), sample)
    bonus = agent.epinet_target(raw, sample, zsa, z)
    q0 = agent.q_values(obs, exploit, target=True).mean(1)
    qz = agent.q_values(obs, sample, target=True).mean(1)
    expected = -0.5 * (q0 + qz + bonus_enabled * bonus).mean()
    actual, q, spread, distance = sb.actor_loss(agent, obs, raw, z)
    torch.testing.assert_close((actual, q, spread, distance),
                               (expected, q0.mean(), bonus.std(), (sample - exploit).abs().mean()))
    params = tuple(agent.actor.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual, params), torch.autograd.grad(expected, params))


@pytest.mark.parametrize("bootstrap", [True, False])
def test_one_step_indexed_target_and_persistent_wild_bootstrap(model, bootstrap):
    agent, args = model
    agent.bootstrap = bootstrap
    n = 48
    obs, raw, nxt, raw_next = torch.randn(4, n, 17, device="cuda")
    action = torch.randn(n, 6, device="cuda").tanh()
    reward = torch.randn(n, device="cuda")
    discount = torch.full_like(reward, args.gamma)
    discount[::3] = 0
    z = torch.randn(n, args.zeta_dim, device="cuda")
    # The sampled sign is known exactly and alternates within terminal and
    # nonterminal subsets. The same row sign must recur on replay.
    signs = torch.ones_like(reward)
    signs[::2] = -1
    context = z * signs[:, None]
    with torch.no_grad():
        agent.epinet.learned.out.weight.add_(0.03)
        nxt_action = agent.actor(nxt, torch.zeros_like(z))
        enc = agent.fixed_encoder_target
        zsa = enc.zsa(enc.zs(obs), action)
        nsa = enc.zsa(enc.zs(nxt), nxt_action)
        label = discount * agent.epinet_target(raw_next, nxt_action, nsa, z)
        if bootstrap:
            td = reward - agent.q_values(obs, action, target=True).mean(1)
            td += discount * agent.q_values(nxt, nxt_action, target=True).amin(1)
            label += signs * td
    expected = (agent.epinet(raw, action, zsa, z) - label).square().mean()
    inputs = (agent, obs, raw, action, nxt, raw_next, nxt_action, reward, discount, context)
    actual = sb.epinet_loss(*inputs, z)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(sb.epinet_loss(*inputs, z), expected)
    torch.testing.assert_close(sb.epinet_loss(*inputs, -z), expected)
    # An arbitrary successor value cannot enter a terminal row.
    raw_next[::3].add_(10)
    nxt[::3].sub_(10)
    torch.testing.assert_close(sb.epinet_loss(*inputs, z), expected)
    params = tuple(agent.epinet.learned.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual, params), torch.autograd.grad(expected, params))


def test_final_observations_survive_autoreset_without_modifying_rollout():
    reset = np.arange(9, dtype=np.float32).reshape(3, 3)
    original = reset.copy()
    terminated = np.array([False, True, False])
    truncated = np.array([False, False, True])
    info = {"final_observation": [None, -np.ones(3), np.full(3, 42)]}
    next_obs = sb.raw_transition_observations(reset, terminated, truncated, info)
    np.testing.assert_array_equal(reset, original)
    np.testing.assert_array_equal(next_obs, [[0, 1, 2], [-1, -1, -1], [42, 42, 42]])


def test_initial_policy_is_index_independent_and_target_encoders_are_paired():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    args = sb.Args()
    agent = sb.Agent(17, 6, args).cuda()
    obs = torch.randn(64, 17, device="cuda")
    z = torch.randn(len(obs), args.zeta_dim, device="cuda")
    with torch.no_grad():
        action = agent.actor(obs, z)
        torch.testing.assert_close(action, agent.actor(obs, torch.zeros_like(z)), rtol=0, atol=0)
        torch.testing.assert_close(agent.q_values(obs, action), agent.q_values(obs, action, target=True))
        torch.testing.assert_close(agent.fixed_encoder.state_dict(), agent.encoder.state_dict())
        torch.testing.assert_close(agent.fixed_encoder_target.state_dict(), agent.encoder.state_dict())
        for _ in range(2):
            old_zs = agent.fixed_encoder.zs(obs)
            old_q = agent.q_values(obs, action)
            agent.encoder.zs3.weight.add_(torch.randn_like(agent.encoder.zs3.weight) * 0.01)
            agent.critic.q3.bias.add_(1)
            updated_q = agent.q_values(obs, action)
            agent.refresh_targets()
            torch.testing.assert_close(agent.fixed_encoder_target.zs(obs), old_zs)
            torch.testing.assert_close(agent.fixed_encoder.zs(obs), agent.encoder.zs(obs))
            torch.testing.assert_close(agent.q_values(obs, action, target=True), updated_q)
            assert not torch.allclose(updated_q, old_q)


def test_captured_epinet_replays_follow_rng_and_live_replay_rows(model):
    agent, args = model
    n = 2048
    shapes = {"obs": 17, "raw_obs": 17, "action": 6, "next_obs": 17, "raw_next": 17,
              "next_action": 6, "context": args.zeta_dim}
    data = {key: torch.randn(n, dim, device="cuda") for key, dim in shapes.items()}
    data.update(reward=torch.randn(n, device="cuda"), discount=torch.full((n,), args.gamma, device="cuda"))
    data["discount"][::7] = 0
    fields = ("obs", "raw_obs", "action", "next_obs", "raw_next", "next_action", "reward", "discount", "context")
    metrics = torch.zeros(8, device="cuda")
    filled = metrics.new_tensor(n // 2)
    before = torch.cuda.get_rng_state()
    graphs, optimizers, block = sb.capture_updates(args, agent, data, filled, metrics)
    assert torch.equal(before, torch.cuda.get_rng_state())
    assert metrics.count_nonzero() == 0
    window = sb.ReplayWindow()
    for step in (1, 2):
        rng = torch.cuda.get_rng_state()
        i = (torch.rand(args.epinet_batch_size, device="cuda") * filled).long()
        z = torch.randn(args.epinet_batch_size, args.zeta_dim, device="cuda")
        expected_rng = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(rng)
        with torch.no_grad():
            expected = sb.epinet_loss(agent, *(data[key][i] for key in fields), z)
        metrics.zero_()
        window.replay(graphs[2])
        torch.testing.assert_close(metrics[7], expected)
        assert torch.equal(expected_rng, torch.cuda.get_rng_state())
        assert all(s["step"].item() == step for s in optimizers[2].state.values())
        if step == 1:
            filled.fill_(n)
            data["reward"][n // 2:] += 2
            data["context"][n // 2:].neg_()
            agent.refresh_targets()


def test_blocked_critic_targets_match_direct_td_and_preserve_adam():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    rows = 4096
    data = {key: torch.randn(rows, width, device="cuda") for key, width in (
        ("obs", 17), ("raw_obs", 17), ("next_obs", 17), ("raw_next", 17),
        ("action", 6), ("next_action", 6), ("context", 16))}
    data.update(reward=torch.randn(rows, device="cuda"), discount=torch.full((rows,), 0.99, device="cuda"))
    data["discount"][::5] = 0

    def run(block_size):
        torch.manual_seed(1)
        args = sb.Args(target_block=block_size, target_refresh=16, critic_updates=32)
        agent = sb.Agent(17, 6, args).cuda()
        metrics = torch.zeros(8, device="cuda")
        filled = metrics.new_tensor(rows // 2)
        graphs, opts, block = sb.capture_updates(args, agent, data, filled, metrics)
        window = sb.ReplayWindow()
        for step in range(args.critic_updates):
            if step % block_size == 0:
                window.replay(graphs[0])
                with torch.no_grad():
                    i = block.index.flatten()
                    successor = agent.q_values(data["next_obs"][i], data["next_action"][i], target=True)
                    label = data["reward"][i] + data["discount"][i] * successor.amin(1)
                    torch.testing.assert_close(block.target.flatten(), label)
            window.replay(graphs[1])
            if (step + 1) % args.target_refresh == 0:
                agent.refresh_targets()
                filled.fill_(rows)
        assert all(state["step"].item() == args.critic_updates
                   for opt in opts[:2] for state in opt.state.values())
        return agent.state_dict(), metrics, torch.cuda.get_rng_state()

    baseline, reference, rng = run(1)
    actual, metrics, blocked_rng = run(16)
    assert torch.equal(rng, blocked_rng)
    torch.testing.assert_close(metrics, reference, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(actual, baseline, rtol=2e-4, atol=2e-5)
