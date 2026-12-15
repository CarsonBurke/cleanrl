"""CUDA contracts for terminal scores and immediate-reward control variates."""
from itertools import product
from types import SimpleNamespace

import gymnasium as gym
import torch

from cleanrl.ppo_continuous_action_mediated_writer_v1 import Agent
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.stream_mediated import StreamCredit, StreamMediated


def test_credit_with_distinct_baselines_slopes_and_reset():
    torch.manual_seed(1)
    scores, paths = torch.randn(2, 5, 7, device="cuda")
    before, immediate = torch.randn(2, 5, device="cuda")
    slopes = torch.tensor([0.0, 1.0, -0.25, 2.0, 0.4], device="cuda")
    terminal = scores.new_tensor(1.75)
    credit = StreamCredit(7, "cuda")
    for row in zip(scores, paths, before, immediate, slopes):
        credit.add(*row)
    raw, corrected = credit.gradients(terminal)
    expected = (terminal - before) @ scores
    correction = slopes @ (paths - scores * immediate[:, None])
    torch.testing.assert_close(raw, expected)
    torch.testing.assert_close(corrected, expected + correction)

    credit.reset()
    for value in credit.gradients(-terminal):
        torch.testing.assert_close(value, torch.zeros_like(expected), rtol=0, atol=0)
    credit.add(scores[0], paths[0], before[0], immediate[0], slopes[0])
    for value in credit.gradients(-terminal):
        torch.testing.assert_close(value, scores[0] * (-terminal - before[0]))


def test_two_write_expectation_matches_exact_terminal_derivative():
    # Independent Bernoulli writes interact in the terminal reward. The second
    # baseline and slope may depend on the first outcome, never the second.
    logits = torch.tensor([-0.7, 0.4], device="cuda", requires_grad=True)
    probs = logits.sigmoid()
    outcomes = list(product((0, 1), repeat=2))
    actions = logits.new_tensor(outcomes)
    mass = torch.where(actions.bool(), probs, 1 - probs).prod(1)
    first, second = actions.unbind(1)
    rewards = 2 * first - second + 4 * first * second
    expected, = torch.autograd.grad(mass @ rewards, logits)

    probabilities = probs.detach()
    basis = torch.eye(2, device="cuda")
    averages = torch.zeros_like(basis)
    for action, probability, terminal in zip(actions, mass.detach(), rewards):
        credit = StreamCredit(2, "cuda")
        for j in range(2):
            history = action[0] if j else action.new_zeros(())
            before = 0.3 + history
            slope = 0.8 - 1.5 * history
            scale = 2.0 + history
            immediate = scale * action[j] - before
            p = probabilities[j]
            score = basis[j] * (action[j] - p)
            # Exact derivative of the expected immediate reward at fixed history.
            path = basis[j] * scale * p * (1 - p)
            credit.add(score, path, before, immediate, slope)
        averages += probability * torch.stack(credit.gradients(terminal))
    torch.testing.assert_close(averages, expected.expand_as(averages))


def assert_detached(value):
    if isinstance(value, torch.Tensor):
        assert value.grad_fn is None
    elif isinstance(value, (dict, StreamCredit)):
        state = vars(value) if isinstance(value, StreamCredit) else value
        for item in state.values():
            assert_detached(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            assert_detached(item)


def test_stream_writes_immediately_but_grades_rule_only_on_final_raw_rewards():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    env = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1, 1, (6,)),
        single_observation_space=gym.spaces.Box(-10, 10, (17,)),
    )
    agent = Agent(env).cuda()
    agent.normalize_matrices()
    args = SimpleNamespace(learn_rule=True, use_control=True, num_envs=16, learning_rate=0.00035,
                           lifetime_steps=8, verify_steps=3, seed=1, gamma=0.99)
    direct = StreamMediated(agent, args, "cuda")
    initial = {name: p.detach().clone() for name, p in agent.named_parameters()}
    rule = direct.rule.detach().clone()
    lanes = torch.arange(args.num_envs, device="cuda")
    raw = torch.arange(args.lifetime_steps, device="cuda").float()[:, None].square() + lanes[None, :] / 4
    direct.start_block(args.lifetime_steps)
    for i, raw_reward in enumerate(raw):
        obs, nxt = torch.randn(2, args.num_envs, 17, device="cuda")
        native = torch.rand(args.num_envs, 6, device="cuda") * 0.98 + 0.01
        reward = torch.randn_like(raw_reward)
        direct.step(obs, native, reward, nxt, lanes == 0, lanes == 1, raw_reward)
        assert torch.equal(direct.rule, rule)
        assert_detached(vars(direct))
        for name, p in agent.named_parameters():
            assert p.is_leaf and torch.isfinite(p).all(), name
            assert_detached(p.grad)
            if i == 0:
                assert not torch.equal(p, initial[name]), name

    applied = torch.nn.utils.parameters_to_vector(agent.parameters()).detach()
    metrics = direct.finish_block()
    torch.testing.assert_close(metrics["stream/terminal"], raw[-args.verify_steps:].mean())
    assert torch.isfinite(direct.rule).all() and not torch.equal(direct.rule, rule)
    assert torch.equal(applied, torch.nn.utils.parameters_to_vector(agent.parameters()).detach())
    assert_detached(vars(direct))


def test_captured_writes_grade_each_response_once_across_blocks():
    import numpy as np
    from cleanrl.ppo_continuous_action_stream_mediated_v1 import Args, OnlineUpdate, make_policy

    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    env = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1, 1, (6,)),
        single_observation_space=gym.spaces.Box(-10, 10, (17,)),
    )
    args = Args(num_envs=16, lifetime_steps=8, verify_steps=3)
    agent = Agent(env).cuda()
    agent.normalize_matrices()
    direct = StreamMediated(agent, args, "cuda")
    policy = make_policy(agent, 16, (17,), "cuda")
    update = None
    rng = np.random.default_rng(1)
    flags = np.zeros(16, dtype=bool)
    count = 0
    for length in (8, 5):
        direct.start_block(length)
        records = []
        for i in range(length):
            policy.step(rng.standard_normal((16, 17), dtype=np.float32))
            raw = rng.standard_normal(16, dtype=np.float32) + i
            data = (raw / 10, rng.standard_normal((16, 17), dtype=np.float32), flags, flags, raw)
            if update is None:
                update = OnlineUpdate(agent, direct, policy, example=data)
            update(*data)
            count += 1
            records.append(raw.mean())
            assert direct.metrics[2] == count
            assert direct.metrics[1] < 1e-6
            assert torch.isfinite(direct.metrics).all()
        result = direct.finish_block()
        assert result["stream/graded_writes"] == length - 1
        assert result["stream/movement"] > 0
        assert abs(result["stream/terminal"].item() - np.mean(records[-3:])) < 1e-5
