"""CUDA contracts for the persistent one-step Epinet. Run via mlq."""

import pytest
import torch
from torch.nn import functional as F

from cleanrl.shared.epinet_q import EpinetQ, IndexedMLP, Learner, td_objective
from cleanrl.shared.runtime import configure_runtime


@pytest.fixture(autouse=True)
def cuda():
    assert torch.cuda.is_available()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def test_index_enters_both_mlp_and_output_projection():
    net = IndexedMLP(5).cuda()
    x = torch.randn(11, 5, device="cuda")
    z = torch.randn(7, 2, device="cuda")
    weight = torch.cat((net.features.weight, net.index.weight), dim=1)
    expected = []
    for index in z:
        inputs = torch.cat((x, index.expand(len(x), -1)), dim=1)
        hidden = F.relu(F.linear(inputs, weight, net.features.bias))
        expected.append(net.out(hidden) @ index)
    full = torch.stack(expected)
    torch.testing.assert_close(net(x, z), full)
    torch.testing.assert_close(net(x[:len(z)], z, paired=True), full.diagonal())


def test_prior_scale_and_gradient_isolation():
    q = EpinetQ(5).cuda()
    x, z = torch.randn(19, 5, device="cuda"), torch.randn(23, 2, device="cuda")
    q.calibrate(x, z, 1.75)
    prior = q(x, z) - q.readout(q.trunk(x)).flatten()
    torch.testing.assert_close(prior.mean(), x.new_tensor(0.))
    torch.testing.assert_close(prior.std(unbiased=False), x.new_tensor(1.75))
    assert all(not p.requires_grad for p in q.prior.parameters())
    # Exercise the stop gradient after the zero-initialized correction can
    # propagate gradients. Cancel the mean exactly with opposite weights.
    torch.nn.init.xavier_uniform_(q.learned.out.weight)
    a, b = q(x, z[:2]).unbind()
    (a - b).sum().backward()
    assert all(p.grad is None or not p.grad.any() for p in q.trunk.parameters())
    assert q.learned.features.weight.grad[:, 5:].abs().sum() > 0


def test_same_index_backup_and_target_stop_gradient():
    online, target = EpinetQ(5).cuda(), EpinetQ(5).cuda()
    x, successor = torch.randn(2, 9, 5, device="cuda")
    z = torch.randn(4, 2, device="cuda")
    reward = torch.randn(9, device="cuda")
    continuation = reward.new_full((9,), 0.99)
    continuation[::2] = 0
    loss = td_objective(online, target, x, successor, reward, continuation, z)
    with torch.no_grad():
        errors = []
        for index in z:
            rows = index.expand(len(x), -1)
            label = reward.clone()
            label[1::2] += 0.99 * target(successor, rows, paired=True)[1::2]
            errors.append(online(x, rows, paired=True) - label)
        torch.testing.assert_close(loss, torch.stack(errors).square().mean())
    loss.backward()
    assert online.readout.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in target.parameters())


def test_replay_wrap_preserves_actions_terminal_masks_and_prior():
    learner = Learner(3, 2, capacity=7, batch_size=4)
    obs, nxt = torch.randn(2, 11, 3, device="cuda")
    act, future = torch.rand(2, 11, 2, device="cuda")
    reward = torch.arange(11, device="cuda", dtype=torch.float32)
    done = reward > 8
    fields = (obs, act, reward, nxt, done, future)
    learner.add(*(f[:5] for f in fields))
    gain = learner.online.prior_gain.clone()
    learner.add(*(f[5:] for f in fields))
    expected = torch.cat((obs, 2*act - 1, nxt, 2*future - 1, reward[:, None],
                          learner.gamma * (~done)[:, None]), dim=1)
    assert learner.position == 4 and learner.size == learner.live == 7
    torch.testing.assert_close(learner.replay.roll(-4, 0), expected[-7:])
    torch.testing.assert_close(learner.online.prior_gain, gain)
    torch.testing.assert_close(learner.target.state_dict(), learner.online.state_dict())


def test_graph_replays_draw_fresh_indices_and_update_target_once_per_step():
    learner = Learner(3, 2, tau=0.25)
    obs, nxt = torch.randn(2, 256, 3, device="cuda")
    act, future = torch.rand(2, 256, 2, device="cuda")
    rewards = torch.randn(256, device="cuda")
    learner.add(obs, act, rewards, nxt, rewards > 1, future)
    frozen = [p.clone() for p in learner.online.prior.parameters()]
    for step in (1, 2):
        # Compute the exact expected draw, then restore the stream. This also
        # checks that capture warmup consumed neither RNG nor optimizer steps.
        rng = torch.cuda.get_rng_state()
        batch = learner.replay[(torch.rand(128, device="cuda") * 256).long()]
        z = torch.randn(20, 2, device="cuda")
        after = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(rng)
        with torch.no_grad():
            expected = td_objective(learner.online, learner.target, batch[:, :5], batch[:, 5:10],
                                    batch[:, -2], batch[:, -1], z)
            old = learner.target.readout.weight.clone()
            loss = learner.train_steps(1)
        torch.testing.assert_close(loss, expected)
        assert torch.equal(torch.cuda.get_rng_state(), after)
        weight = learner.online.readout.weight
        assert learner.optimizer.state[weight]["step"] == step
        assert not torch.equal(old, weight)
        torch.testing.assert_close(learner.target.readout.weight, old.lerp(weight, 0.25))
    for before, current in zip(frozen, learner.online.prior.parameters()):
        assert torch.equal(before, current)


def test_indexed_successor_conditions_policy_and_target_on_same_draw():
    from cleanrl.shared.epinet_q import indexed_backup

    class Policy:
        def __call__(self, x):
            self.inputs = x
            return x[:, -2:]

    class Target:
        def __call__(self, x, z, *, paired):
            assert paired
            self.indices = z
            assert x[:, -1].abs().max() <= 1
            return x[:, 0] + z[:, 1]

    obs = torch.randn(11, 3, device="cuda")
    z = torch.randn(5, 2, device="cuda")
    policy, target = Policy(), Target()
    actual = indexed_backup(policy, target, obs, z)
    torch.testing.assert_close(actual, obs[:, 0] + z[:, 1:2])
    torch.testing.assert_close(policy.inputs[:, -2:], target.indices)
    torch.testing.assert_close(policy.inputs[:, :-2], obs.repeat(len(z), 1))


def test_persistent_contexts_survive_unrelated_insertions():
    learner = Learner(3, 2, capacity=10, batch_size=4, bootstrap=True)
    obs, nxt = torch.randn(2, 8, 3, device="cuda")
    act, future = torch.rand(2, 8, 2, device="cuda")
    reward = torch.randn(8, device="cuda")
    learner.add(obs, act, reward, nxt, reward > 1, future)
    original = learner.contexts[:8].clone()
    learner.add(obs[:4], act[:4], reward[:4], nxt[:4], reward[:4] > 1, future[:4])
    torch.testing.assert_close(learner.contexts[2:8], original[2:])
    assert not torch.equal(learner.contexts[:2], original[:2])


def test_conditional_graph_reads_live_policy_without_policy_gradients():
    actor = torch.nn.Linear(5, 4).cuda()
    learner = Learner(3, 2, policy=actor, bootstrap=True)
    obs, nxt = torch.randn(2, 256, 3, device="cuda")
    act = torch.rand(256, 2, device="cuda")
    reward = torch.randn(256, device="cuda")
    learner.add(obs, act, reward, nxt, reward > 1)
    learner.train_steps(1)
    with torch.no_grad():
        actor.bias.add_(torch.tensor([10., -5., -5., 10.], device="cuda"))
        from cleanrl.shared.epinet_q import indexed_backup
        rng = torch.cuda.get_rng_state()
        ids = (torch.rand(128, device="cuda") * 256).long()
        z = torch.randn(20, 2, device="cuda")
        rows = learner.replay[ids]
        label = rows[:, -2] + rows[:, -1] * indexed_backup(actor, learner.target, rows[:, 5:-2], z)
        err = (learner.online(rows[:, :5], z) - label).square()
        expected = (err * (2.0 * (z @ learner.contexts[ids].T > 0))).mean()
        torch.cuda.set_rng_state(rng)
        actual = learner.train_steps(1)
    torch.testing.assert_close(actual, expected)
    assert all(p.grad is None for p in actor.parameters())
