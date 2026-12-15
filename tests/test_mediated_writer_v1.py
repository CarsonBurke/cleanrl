"""GPU contracts for terminal credit mediated by the last PPO write."""
from types import SimpleNamespace

import gymnasium as gym
import torch

from cleanrl.ppo_continuous_action_mediated_writer_v1 import Agent, Args, MediatedWriter, lane_returns
from cleanrl.shared.direct_writer import propose
from cleanrl.shared.runtime import configure_runtime


def make_writer(*, control=True):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    env = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1, 1, (6,)),
        single_observation_space=gym.spaces.Box(-10, 10, (17,)),
    )
    agent = Agent(env).cuda()
    agent.normalize_matrices()
    args = Args(seed=1, num_steps=16, num_envs=4, update_epochs=2, lifetime_writes=2, use_control=control)
    return agent, MediatedWriter(agent, args, "cuda")


def rollout(agent, mean):
    raw = torch.randn(16, 4, device="cuda") + mean
    obs = torch.randn(raw.numel(), 17, device="cuda")
    with torch.no_grad():
        alpha, beta, _ = agent.get_policy_and_value(obs)
        native = torch.distributions.Beta(alpha, beta).sample()
    return raw, obs, native


def snapshot(agent):
    return torch.nn.utils.parameters_to_vector(agent.parameters()).detach()


def write(agent, direct, last):
    for p in agent.parameters():
        p.grad = torch.randn_like(p) * 0.001
    direct.select_epoch(last=last)
    direct.step()
    return snapshot(agent)


def test_lane_returns_include_current_reward_and_do_not_mix_lanes():
    raw = torch.tensor([[2., 4.], [0., 7.], [5., 1.]], device="cuda")
    before = raw.new_tensor(2.)
    expected = raw.new_tensor([[1., 6.], [1., 4.], [3., -1.]]) / 6
    actual = lane_returns(raw, before)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[0].sum(), raw.mean() - before)


def test_only_last_epoch_uses_the_sampled_rule():
    def run(seed):
        agent, direct = make_writer()
        direct.rng.manual_seed(seed)
        direct.observe_rollout(*rollout(agent, 0.5))
        prior = write(agent, direct, last=False)
        applied = write(agent, direct, last=True)
        metrics = direct.observe_rollout(*rollout(agent, 1.0), final=True)
        assert metrics["direct/replay_error"] < 1e-6
        return prior, applied

    prior, applied = run(1)
    other_prior, other_applied = run(2)
    assert torch.equal(prior, other_prior)
    assert not torch.equal(applied, other_applied)


def test_matched_trajectories_until_boundary_and_partial_final_block():
    def run(control):
        agent, direct = make_writer(control=control)
        initial = direct.rule.clone()
        trajectory = []
        for i, mean in enumerate((0.25, -0.7)):
            direct.lr.fill_(direct.initial_lr / (i + 1))
            direct.observe_rollout(*rollout(agent, mean))
            trajectory.append(write(agent, direct, last=False))
            trajectory.append(write(agent, direct, last=True))
            assert torch.equal(direct.rule, initial)

        metrics = direct.observe_rollout(*rollout(agent, 2.0))
        assert metrics["direct/writes"] == 2
        assert metrics["direct/first_slope"] == 0.5
        key = "direct/corrected" if control else "direct/raw"
        torch.testing.assert_close(metrics["direct/gradient"], metrics[key])
        assert metrics["direct/replay_error"] < 1e-6
        assert torch.equal(trajectory[-1], snapshot(agent))
        updated = direct.rule.clone()
        assert updated.isfinite().all() and not torch.equal(initial, updated)

        write(agent, direct, last=False)
        applied = write(agent, direct, last=True)
        metrics = direct.observe_rollout(*rollout(agent, -0.5), final=True)
        assert metrics["direct/writes"] == 1
        assert metrics["direct/replay_error"] < 1e-6
        assert torch.equal(applied, snapshot(agent))
        assert not torch.equal(updated, direct.rule)
        assert direct.pending is None and not direct.history
        return trajectory

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


def test_no_lifetime_graph_through_rollout_or_parameter_writes():
    agent, direct = make_writer()
    inputs = []
    for i in range(3):
        batch = [field.requires_grad_() for field in rollout(agent, float(i))]
        inputs.extend(batch)
        direct.observe_rollout(*batch, final=i == 2)
        if i < 2:
            write(agent, direct, last=False)
            write(agent, direct, last=True)
        assert all(t.grad_fn is None for t in direct.capture_tensors())
        assert all(t.grad_fn is None for row in direct.history for t in row if isinstance(t, torch.Tensor))
        assert all(p.is_leaf and p.grad_fn is None for p in agent.parameters())
    assert all(t.grad is None for t in inputs)
    assert direct.rule.grad_fn is None


def test_one_write_gradient_matches_live_actor_score_and_has_zero_residual():
    agent, direct = make_writer()
    first = rollout(agent, 0.5)
    direct.observe_rollout(*first)
    write(agent, direct, last=False)
    applied = write(agent, direct, last=True)
    torch.testing.assert_close(applied, direct.proposed)
    raw, obs, native = rollout(agent, 1.0)
    alpha, beta, _ = agent.get_policy_and_value(obs)
    logp = agent.action_logprob(alpha, beta, native).view_as(raw)
    # Equivalent forward sum: each reward multiplies all previous scores
    # within the same lane, including the action that earned the reward.
    objective = ((raw - first[0].mean()) * logp.cumsum(0)).mean()
    gradients = torch.autograd.grad(objective, tuple(agent.actor.parameters()))
    actor_grad = dict(zip(agent.actor.parameters(), gradients, strict=True))
    cotangent = torch.cat([actor_grad.get(p, torch.zeros_like(p)).flatten() for p in agent.parameters()])
    rule = direct.sampled.detach().clone().requires_grad_()
    flat = direct.normalize(propose(direct.features, rule, direct.lr))
    expected, = torch.autograd.grad(flat, rule, cotangent)
    metrics = direct.observe_rollout(raw, obs, native, final=True)
    assert metrics["direct/residual"] == 0
    assert metrics["direct/gradient"] > 0
    beta1 = direct.outer.param_groups[0]["betas"][0]
    moment = direct.outer.state[direct.rule]["exp_avg"]
    torch.testing.assert_close(moment, -(1 - beta1) * expected, rtol=1e-4, atol=1e-7)
