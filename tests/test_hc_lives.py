import numpy as np
import pytest
import torch

from cleanrl.shared.hc_lives import Bodies
from cleanrl.td7.selves import td7_practice_value_v11 as single
from cleanrl.td7.selves.td7_practice_value_v11_fine import make_env

SENSE = single.make_sense(range(8))


def flat_policy(encoder, actor):
    parts = [encoder.zs1, encoder.zs2, encoder.zs3, actor.l0, actor.l1, actor.l2]
    flat = [x for layer in parts for x in (layer.weight.T, layer.bias)]
    flat += [torch.cat([actor.l3.weight, actor.l3_logstd.weight]).T, torch.cat([actor.l3.bias, actor.l3_logstd.bias])]
    return torch.cat([x.detach().reshape(-1) for x in flat]).numpy().astype(np.float32)


def networks(seed=0):
    torch.manual_seed(seed)
    return single.Encoder(25, 6), single.Actor(25, 6, 18, state_dependent=True)


def reference(divide, seed, episodes, act, stop):
    """The single trainer's loop: rows as it stages them, rewards, breaks."""
    env = make_env("HalfCheetah-v4", divide)
    env.reset(seed=seed)
    breaks, out = single.Breaks(env), []
    for episode in range(episodes):
        raw, _ = env.reset()
        breaks.reset()
        rows, rewards, broken = [], [], False
        for t in range(1000):
            action = act(episode, t, raw)
            next_raw, reward, *_ = env.step(action)
            broke = breaks.step(action)
            broken |= broke
            if broke and stop:
                rows.append(np.concatenate([SENSE(raw), action, SENSE(raw), np.zeros(17), [0, 0]]).astype(np.float32))
                break
            rows.append(np.concatenate([SENSE(raw), action, SENSE(next_raw), next_raw - raw, [reward, 1]]).astype(np.float32))
            rewards.append(reward)
            raw = next_raw
        out.append((np.stack(rows), np.array(rewards), broken, raw))
    return out


@pytest.mark.parametrize("divide", [1, 8])
def test_given_actions_reproduce_the_gym_loop_bit_for_bit(divide):
    rng = np.random.default_rng(0)
    actions = [np.sign(rng.standard_normal((2, 1000, 6))).astype(np.float32), rng.uniform(-1, 1, (2, 1000, 6)).astype(np.float32)]
    bodies = Bodies([3, 4], [divide] * 2)
    want = np.eye(18, dtype=np.float32)[0]
    expected = [reference(divide, 3 + b, 2, lambda e, t, raw, b=b: actions[b][e, t], True) for b in range(2)]
    for episode in range(2):
        rows, rewards = np.zeros((2, 1000, 75), np.float32), np.zeros((2, 1000))
        lives, _, final = bodies.live([0, 1], policy=None, wants=[want] * 2, threads=2, actions=[a[episode] for a in actions], rows=rows, rewards=rewards, stop_when_broken=True)
        for b in range(2):
            r_rows, r_rewards, broke, raw = expected[b][episode]
            assert lives[b].lived == len(r_rows) and bool(lives[b].broke) == broke
            np.testing.assert_array_equal(rows[b, : len(r_rows)], r_rows)
            np.testing.assert_array_equal(rewards[b, : len(r_rewards)], r_rewards)
            np.testing.assert_array_equal(final[b], raw)


@pytest.mark.parametrize("coarser", [6, 8])
def test_break_ends_the_life_where_the_gym_loop_says(coarser):
    """A body thrown beyond what the integrator holds: both see the same break at the same step."""
    actions = np.sign(np.sin(np.arange(6000).reshape(1000, 6) * 1.7)).astype(np.float32)
    env = make_env("HalfCheetah-v4", 1)
    bodies = Bodies([5], [1])
    for body in (env, bodies.envs[0]):
        body.unwrapped.model.opt.timestep *= coarser  # so coarse that it fails
    bodies.energy_models[0].opt.timestep = bodies.envs[0].unwrapped.model.opt.timestep
    env.reset(seed=5)
    breaks, broke_at = single.Breaks(env), None
    env.reset()
    breaks.reset()
    for t in range(1000):
        env.step(actions[t])
        if breaks.step(actions[t]):
            broke_at = t
            break
    rows = np.zeros((1, 1000, 75), np.float32)
    lives, *_ = bodies.live([0], policy=None, wants=[np.eye(18, dtype=np.float32)[0]], threads=1, actions=[actions], rows=rows, stop_when_broken=True)
    assert broke_at is not None, "this setting no longer breaks; choose another"
    assert lives[0].lived == broke_at + 1 and lives[0].broke
    assert rows[0, broke_at, -1] == 0 and rows[0, broke_at, -2] == 0


def test_policy_matches_the_numpy_mirror():
    encoder, actor = networks()
    policy = single.HostPolicy(encoder, actor)
    policy.refresh()
    rng = np.random.default_rng(1)
    noise = rng.standard_normal((1000, 6), dtype=np.float32)
    wants = np.repeat(np.eye(18, dtype=np.float32)[[0, 2, 7, 0]], 250, 0)
    rows = np.zeros((1, 1000, 75), np.float32)
    bodies = Bodies([3], [1])
    bodies.live([0], policy=[flat_policy(encoder, actor)], wants=[wants], threads=1, noise=[noise], rows=rows)
    mu, log_std = policy(rows[0, :, :25], wants)
    np.testing.assert_allclose(rows[0, :, 25:31], np.clip(mu + np.exp(log_std) * noise, -1, 1), atol=2e-6)
    bodies.live([0], policy=[flat_policy(encoder, actor)], wants=[wants[-1]], threads=1, rows=rows)
    np.testing.assert_allclose(rows[0, :, 25:31], policy(rows[0, :, :25], wants[-1:].repeat(1000, 0))[0], atol=2e-6)


def test_a_habit_adds_its_function_of_the_state_to_the_mean():
    encoder, actor = networks()
    policy = single.HostPolicy(encoder, actor)
    policy.refresh()
    rng = np.random.default_rng(2)
    noise, want = rng.standard_normal((1000, 6), dtype=np.float32), np.eye(18, dtype=np.float32)[0]
    first, last = rng.standard_normal((26, 40), dtype=np.float32) / 5, rng.standard_normal((3, 41, 6), dtype=np.float32) / 20
    which = np.repeat(np.array([-1, 2, 0, -1, 1], np.int32), 200)
    rows, plain = (np.zeros((1, 1000, 75), np.float32) for _ in range(2))
    act = lambda rows, habits: Bodies([3], [1]).live([0], policy=[flat_policy(encoder, actor)], wants=[want], threads=1, noise=[noise], rows=rows, habits=habits)  # noqa: E731
    act(rows, [(first.ravel(), last.reshape(3, -1), which)])
    states = rows[0, :, :25]
    mu, log_std = policy(states, want[None].repeat(1000, 0))
    features = np.cos(states @ first[:25] + first[25])
    push = np.stack([features[t] @ last[i, :40] + last[i, 40] if i >= 0 else np.zeros(6) for t, i in enumerate(which)])
    assert np.abs(push).max() > 0.1
    np.testing.assert_allclose(rows[0, :, 25:31], np.clip(mu + push + np.exp(log_std) * noise, -1, 1), atol=5e-6)
    act(rows, [(first.ravel(), last.reshape(3, -1), np.full(1000, -1, np.int32))])
    act(plain, None)
    np.testing.assert_array_equal(rows, plain)
