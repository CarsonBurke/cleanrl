"""Contracts of lifetime_q_v1: one memory that survives resets, one uncut Bellman equation."""

import math

import numpy as np
import pytest
import torch

from cleanrl import ppo_continuous_action_lifetime_q_v1 as m
from cleanrl.shared.ppo_loop import get_gae_fn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICE = "cuda"


def make_agent():
    torch.manual_seed(0)
    agent = m.Agent(9, 3, width=32, layers=2, heads=4, head_dim=8).to(DEVICE)
    torch.nn.init.normal_(agent.critic.weight, std=0.5)
    torch.nn.init.normal_(agent.actor.weight, std=0.5)
    return agent


def unroll(agent, x, state):
    outputs = []
    for t in range(x.shape[1]):
        logits, value, state = agent(x[:, t], state, False)
        outputs.append((logits, value))
    return *(torch.stack(side, 1) for side in zip(*outputs)), state


def flat(state):
    return [t for layer in state for t in layer]


def test_core_matches_published_recurrence():
    # S_t = (I - beta k k^T) Diag(alpha) S_{t-1} + beta k v^T, evaluated literally in FP64.
    torch.manual_seed(1)
    b, h, t, d = 2, 3, 128, 8
    q, k = (torch.nn.functional.normalize(torch.randn(b, h, t, d, device=DEVICE), dim=-1) for _ in range(2))
    v, beta = torch.randn(b, h, t, d, device=DEVICE), torch.rand(b, h, t, device=DEVICE)
    log_decay = -torch.logspace(-5, 1, d, device=DEVICE) * torch.rand(b, h, t, d, device=DEVICE)
    state = torch.randn(b, h, d, d, device=DEVICE)
    out, final = m.kda_sequence(q, k, v, beta, log_decay, state)
    s, eye = state.double(), torch.eye(d, device=DEVICE, dtype=torch.float64)
    for i in range(t):
        ki, bi = k[:, :, i, :, None].double(), beta[:, :, i, None, None].double()
        s = (eye - bi * ki @ ki.mT) @ torch.diag_embed(log_decay[:, :, i].double().exp()) @ s
        s = s + bi * ki @ v[:, :, i, None, :].double()
        torch.testing.assert_close(out[:, :, i].double(), (q[:, :, i, None].double() @ s)[:, :, 0], atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(final.double(), s, atol=2e-5, rtol=1e-4)


def test_step_and_sequence_agree_across_resets_and_split_points():
    agent = make_agent()
    x = torch.randn(3, 128, 9, device=DEVICE)
    x[..., -1] = 0
    x[:, 40, -1] = 1
    state = agent.initial_state(3, DEVICE)
    with torch.no_grad():
        logits, value, end = unroll(agent, x, state)
        logits_seq, value_seq, end_seq = agent(x, state, True)
        first = agent(x[:, :64], state, True)
        second = agent(x[:, 64:], first[2], True)
    torch.testing.assert_close(logits, logits_seq, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(value, value_seq, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(torch.cat((first[1], second[1]), 1), value_seq, atol=2e-5, rtol=1e-4)
    for a, b, c in zip(flat(end), flat(end_seq), flat(second[2])):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(c, b, atol=2e-5, rtol=1e-4)


def test_memory_is_causal_separate_per_env_and_survives_resets():
    agent = make_agent()
    x = torch.randn(2, 128, 9, device=DEVICE)
    x[..., -1] = 0
    x[:, 30, -1] = 1
    x[:, 90, -1] = 1
    state = agent.initial_state(2, DEVICE)
    changed = x.clone()
    changed[0, 20, :-1] += 3.0  # before both resets, env 0 only
    with torch.no_grad():
        base, other = agent(x, state, True)[1], agent(changed, state, True)[1]
    moved = (base - other).abs()
    assert moved[0, :20].max() < 1e-5  # no future leakage
    assert moved[1].max() < 1e-5  # no leakage between lifetimes
    assert moved[0, 91:].max() > 1e-4  # information crosses two resets


def test_half_lives_and_long_products_are_accurate():
    layer = m.KimiDeltaLayer(32, 8, 32).to(DEVICE)
    half_life = layer.half_life()
    torch.testing.assert_close(half_life.min().item(), 20.0, rtol=1e-3, atol=0)
    torch.testing.assert_close(half_life.max().item(), 40_000.0, rtol=1e-3, atol=0)
    assert (half_life > 1000).float().mean() > 0.45
    # Ten rollouts of pure decay (beta = 0) in 64-step chunks and in single steps, against the exact power.
    log_decay = -(math.log(2) / half_life).view(1, 8, 32)
    exact = torch.exp(log_decay.double() * 10_240)
    zeros, ones = torch.zeros(1, 8, 32, device=DEVICE), torch.ones(1, 8, 32, 1, device=DEVICE)
    stepped = ones
    for _ in range(10_240):
        stepped = m.kda_step(zeros, zeros, zeros[..., :1], zeros[..., 0], log_decay, stepped)[1]
    chunked, z = ones, zeros[:, :, None].expand(-1, -1, 1024, -1)
    for _ in range(10):
        chunked = m.kda_sequence(z, z, z[..., :1], z[..., 0], log_decay[:, :, None].expand_as(z), chunked)[1]
    slow = exact > 1e-3
    for product in (stepped, chunked):
        torch.testing.assert_close(product[..., 0].double()[slow], exact[slow], rtol=5e-3, atol=0)


def test_initial_memory_outlasts_an_episode_under_continual_writing():
    # Overwriting, not only decay, must leave S alive across many resets.
    torch.manual_seed(2)
    layer = m.KimiDeltaLayer(32, 8, 32).to(DEVICE)
    state = (torch.randn(1, 8, 32, 32, device=DEVICE), torch.zeros(1, 3, 768, device=DEVICE))
    other = (torch.zeros_like(state[0]), state[1])
    start = (state[0] - other[0]).square().sum((2, 3)).sqrt()
    with torch.no_grad():
        for _ in range(5):
            x = torch.randn(1, 1024, 32, device=DEVICE)
            state, other = layer.sequence(x, state)[1], layer.sequence(x, other)[1]
    kept = (state[0] - other[0]).square().sum((2, 3)).sqrt() / start
    assert kept[0, 0] < 1e-3
    assert kept[0, -1] > 0.5


@pytest.mark.parametrize("compiled", [False, True])
def test_value_crosses_a_reset_hand_computed(compiled):
    # Reset between steps 1 and 2. With gamma = 0.5, lambda = 1, V = 0, tail = 8:
    # G3 = 0+4 = 4, G2 = 8+2 = 10, G1 = 0+5 = 5, G0 = 1+2.5 = 3.5.
    rewards = torch.tensor([[1.0], [0.0], [8.0], [0.0]], device=DEVICE)
    values, tail = torch.zeros_like(rewards), torch.tensor([8.0], device=DEVICE)
    gae = get_gae_fn(compiled=compiled, mode="default")
    advantage, returns = m.lifetime_gae(gae, rewards, values, tail, 0.5, 1.0)
    assert advantage.flatten().tolist() == [3.5, 5.0, 10.0, 4.0]
    # One step (lambda = 0): V at the first post-reset state alone pays the last pre-reset action.
    values = torch.tensor([[0.0], [2.0], [6.0], [0.0]], device=DEVICE)
    advantage, _ = m.lifetime_gae(gae, torch.zeros_like(rewards), values, tail, 0.5, 0.0)
    assert advantage.flatten().tolist() == [1.0, 1.0, -6.0, 4.0]


def test_reward_baseline_and_rescaling_are_exact():
    gae = get_gae_fn(compiled=False)
    torch.manual_seed(3)
    rewards, values = torch.randn(64, 2, device=DEVICE).double(), torch.randn(64, 2, device=DEVICE).double()
    tail, mean, gamma = values[0].clone(), 1234.0, 0.9999
    plain = m.lifetime_gae(gae, rewards, values + mean, tail + mean, gamma, 0.95)[0]
    centered = m.lifetime_gae(gae, rewards - (1 - gamma) * mean, values, tail, gamma, 0.95)[0]
    torch.testing.assert_close(plain, centered, atol=1e-8, rtol=1e-8)

    agent = make_agent()
    h = torch.randn(16, 32, device=DEVICE)
    before = agent.critic(h) * agent.value_scale
    for spread in (30.0, 2.0):
        agent.rescale_value(torch.tensor(spread, device=DEVICE), 0.5)
        torch.testing.assert_close(agent.critic(h) * agent.value_scale, before, rtol=1e-5, atol=1e-5)


def test_value_level_solves_the_bellman_intercept():
    # Exact values of a known stream, stripped of their level, must get that level back.
    gamma = 0.9999
    torch.manual_seed(5)
    rewards = 3.0 + torch.randn(256, 4, device=DEVICE).double()
    value = torch.full((4,), 3.0 / (1 - gamma), device=DEVICE).double()
    values, tail = torch.empty_like(rewards), value - 12_345.0
    for t in range(255, -1, -1):
        value = rewards[t] + gamma * value
        values[t] = value - 12_345.0
    assert m.value_level(rewards, values, tail, gamma).item() == pytest.approx(12_345.0, rel=1e-6)


def batch(agent, args, rows=2):
    torch.manual_seed(4)
    fields = {
        "x": torch.randn(rows, args.window, 9, device=DEVICE),
        "next_x": torch.randn(rows, 9, device=DEVICE),
        "native": torch.rand(rows, args.window, 3, device=DEVICE).clamp(0.05, 0.95),
        "log_prob": torch.zeros(rows, args.window, device=DEVICE),
        "advantage": torch.randn(rows, args.window, device=DEVICE),
        "target": torch.randn(rows, args.window, device=DEVICE),
        "write_scale": torch.full((rows,), 0.3, device=DEVICE),
    }
    for i, (memory, lags) in enumerate(agent.initial_state(rows, DEVICE)):
        fields[f"memory{i}"], fields[f"lags{i}"] = memory, lags
    return fields


def test_write_gradient_trains_writes_and_never_the_critic():
    agent, args = make_agent(), m.Args(window=64)
    fields = batch(agent, args)
    state = agent.initial_state(2, DEVICE)
    final = agent(fields["x"], state, True)[2]
    m.write_value(agent, final, fields["next_x"]).sum().backward()
    assert agent.critic.weight.grad is None and agent.critic.bias.grad is None
    assert agent.actor.weight.grad is None
    last = agent.memories[-1]
    # Nothing used only to evaluate moves: the last layer's read-out, its MLP, the final norm.
    for p in (last.out.weight, last.gate[1].weight, last.norm_scale, agent.mlps[-1][1].weight, agent.norm.weight):
        assert p.grad is None or p.grad.abs().max() == 0
    for layer in agent.memories:
        for p in (layer.qkv.weight, layer.rate.weight, layer.rate.bias, layer.forget[1].bias, layer.conv):
            assert p.grad.abs().max() > 0


def test_write_gradient_matches_finite_difference():
    agent = make_agent().double()
    x, next_x = torch.randn(1, 64, 9, device=DEVICE).double(), torch.randn(1, 9, device=DEVICE).double()
    state = tuple(tuple(t.double() for t in layer) for layer in agent.initial_state(1, DEVICE))
    m.write_value(agent, agent(x, state, True)[2], next_x).sum().backward()
    # A last-layer write bias, perturbed in the window only while the evaluator stays fixed.
    bias = agent.memories[-1].rate.bias
    evaluate = lambda s: agent(next_x, s, False)[1].item()  # noqa: E731
    results = []
    with torch.no_grad():
        for sign in (1, -1):
            bias[1] += sign * 1e-5
            final = agent(x, state, True)[2]
            bias[1] -= sign * 1e-5
            results.append(evaluate(final))
    assert (results[0] - results[1]) / 2e-5 == pytest.approx(bias.grad[1].item(), rel=1e-4)


def test_window_objective_combines_policy_and_terminal_value_at_ratio_one():
    # Loss gradient = -(1/n) [ sum_t A_t grad log pi + scale * grad V(S_n) ] with A already divided by its std.
    agent, args = make_agent(), m.Args(window=64, vf_coef=0.0)
    fields = batch(agent, args)
    state = agent.initial_state(2, DEVICE)
    logits, _, final = agent(fields["x"], state, True)
    log_prob, _ = m.beta_log_prob(logits, fields["native"])
    fields["log_prob"], fields["write_scale"] = log_prob.detach(), torch.full((2,), 7.0 / args.window, device=DEVICE)
    params = [layer.qkv.weight for layer in agent.memories]
    expected = -((fields["advantage"] * log_prob).sum(1) + 7.0 * m.write_value(agent, final, fields["next_x"])).mean()
    expected = torch.autograd.grad(expected / args.window, params)
    actual = torch.autograd.grad(m.make_loss(agent, args)(**fields)[0], params)
    ablated = m.Args(window=64, vf_coef=0.0, write_value_grad=False)
    without = torch.autograd.grad(m.make_loss(agent, ablated)(**fields)[0], params)
    for a, e, w in zip(actual, expected, without):
        torch.testing.assert_close(a, e, atol=1e-6, rtol=1e-3)
        assert (a - w).abs().max() > 1e-5


def test_windows_and_input_layout():
    steps, envs = 8, 3
    grid = torch.arange(steps * envs).view(steps, envs)
    windows = m.as_windows(grid, 4)
    assert windows.shape == (6, 4)
    assert windows[4].tolist() == [grid[t, 1].item() for t in range(4, 8)]
    row = m.encode_input(np.zeros((1, 6), np.float32), np.ones((1, 2)), np.array([[0.0, 1.0]]), np.array([-1.0]), np.ones(1))
    np.testing.assert_allclose(row[0], [1, 1, -1, 1, -math.log(2), 1], rtol=1e-6)


def test_calibration_detects_inflated_values():
    tracker, gamma = m.Calibration(3, 0.5), 0.5
    seen = {}
    for _ in range(3):
        seen = tracker.update(np.array([12.0, 13.0]), np.array([4.0, 5.0]), np.array([8.0, 10.0]))
    # realized = (4 + 2 + 1) + 0.125 * 8 = 8 and (5 + 2.5 + 1.25) + 1.25 = 10
    assert gamma == 0.5 and seen["lifetime/realized"] == pytest.approx(9.0)
    assert seen["lifetime/inflation"] == pytest.approx(3.5)
    assert seen["lifetime/across_env_corr"] == pytest.approx(1.0)


def test_captured_update_changes_every_parameter_and_matches_eager_loss():
    from cleanrl.shared.rollout_update import RolloutUpdate

    agent, args = make_agent(), m.Args(window=64)
    fields = {name: t.contiguous() for name, t in batch(agent, args, rows=4).items()}
    fields["log_prob"] = m.beta_log_prob(agent(fields["x"], agent.initial_state(4, DEVICE), True)[0], fields["native"])[0].detach()
    index = torch.tensor([2, 0], device=DEVICE)
    eager = m.make_loss(agent, args)(**{name: t[index] for name, t in fields.items()})[1].clone()
    before = {name: p.detach().clone() for name, p in agent.named_parameters()}
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3, eps=1e-5, fused=True)
    update = RolloutUpdate(
        m.make_loss(agent, args), optimizer, fields, 2,
        modules=(agent,), clip_groups=(tuple(agent.parameters()),), max_grad_norm=0.5,
    )
    update.stage(**fields)
    torch.testing.assert_close(update(index)[0].clone(), eager, atol=1e-4, rtol=1e-3)
    unchanged = [name for name, p in agent.named_parameters() if torch.equal(p, before[name])]
    assert not unchanged
