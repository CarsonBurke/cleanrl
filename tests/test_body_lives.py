import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.shared import hc_lives
from cleanrl.shared.body_lives import KINDS, Bodies
from cleanrl.td7.selves import td7_practice_value_v11 as single

FALLING = ["Hopper-v4", "Walker2d-v4"]


def reference(env_id, seed, episodes, act):
    """Gymnasium's own loop: rows, rewards, whether it fell, whether the simulator broke, the last observation. The first episode starts from the seeded reset."""
    env, kind = gym.make(env_id), KINDS[env_id]
    sense, breaks, out = single.make_sense(range(kind.positions)), single.Breaks(env), []
    for episode in range(episodes):
        raw, _ = env.reset(seed=seed if episode == 0 else None)
        breaks.reset()
        rows, rewards, broke, fell, t = [], [], False, False, 0
        while not fell and t < 1000:
            action = act(episode, t, raw)
            next_raw, reward, fell, *_ = env.step(action)
            broke |= breaks.step(action) and kind.energy
            rows.append(np.concatenate([sense(raw), action, sense(next_raw), next_raw - raw, [reward, not fell]]).astype(np.float32))
            rewards.append(reward)
            raw, t = next_raw, t + 1
        out.append((np.stack(rows), np.array(rewards), fell, broke, raw))
    return out


def widths(env_id):
    kind = KINDS[env_id]
    return kind.obs + kind.positions, kind.act, 1 + kind.obs, 2 * (kind.obs + kind.positions) + kind.act + kind.obs + 2


@pytest.mark.parametrize("env_id", KINDS)
@pytest.mark.parametrize("size", [0.0, 0.1, 1.0])  # small acts stand longer
def test_given_actions_reproduce_gym_bit_for_bit(env_id, size):
    _, act, want, width = widths(env_id)
    actions = (size * np.random.default_rng(0).uniform(-1, 1, (4, 1000, act))).astype(np.float32)
    expected = reference(env_id, 7, 4, lambda e, t, raw: actions[e, t])
    bodies = Bodies(env_id, [7], [1], seeded_start=True)
    for episode, (e_rows, e_rewards, fell, broke, last) in enumerate(expected):
        rows, rewards = np.zeros((1, 1000, width), np.float32), np.zeros((1, 1000))
        (life,), first, final = bodies.live([0], policy=None, wants=[np.eye(want, dtype=np.float32)[0]], threads=1, actions=actions[episode : episode + 1], rows=rows, rewards=rewards)
        assert (life.lived, bool(life.fell), bool(life.broke)) == (len(e_rows), fell, broke) and fell == (env_id in FALLING)
        np.testing.assert_array_equal(rows[0, : life.lived], e_rows)
        np.testing.assert_array_equal(rewards[0, : life.lived], e_rewards)
        np.testing.assert_array_equal(final[0], last)
        assert not rows[0, life.lived :].any() and life.pay == sum(e_rewards.tolist())


@pytest.mark.parametrize("env_id", FALLING)
def test_speeds_beyond_the_limit_are_read_as_gym_reads_them(env_id):
    """One act held for the whole life throws the joints about; some of these lives go beyond the limit."""
    _, act, want, width = widths(env_id)
    kind, held, beyond = KINDS[env_id], np.random.default_rng(1).choice([-1, 1], (20, act)).astype(np.float32), 0
    expected = reference(env_id, 11, 20, lambda e, t, raw: held[e])
    bodies = Bodies(env_id, [11], [1], seeded_start=True)
    for episode, (e_rows, *_, last) in enumerate(expected):
        rows = np.zeros((1, 1000, width), np.float32)
        (life,), _, final = bodies.live([0], policy=None, wants=[np.eye(want, dtype=np.float32)[0]], threads=1, actions=[held[episode : episode + 1].repeat(1000, 0)], rows=rows)
        np.testing.assert_array_equal(rows[0, : life.lived], e_rows)
        np.testing.assert_array_equal(final[0], last)
        beyond += life.speed > kind.speed_limit
    assert beyond


@pytest.mark.parametrize("env_id", KINDS)
def test_policy_matches_the_numpy_mirror(env_id):
    state, act, want, width = widths(env_id)
    torch.manual_seed(0)
    encoder, actor = single.Encoder(state, act), single.Actor(state, act, want, state_dependent=True)
    policy = single.HostPolicy(encoder, actor)
    policy.refresh()
    parts = [x for layer in (encoder.zs1, encoder.zs2, encoder.zs3, actor.l0, actor.l1, actor.l2) for x in (layer.weight.T, layer.bias)]
    parts += [torch.cat([actor.l3.weight, actor.l3_logstd.weight]).T, torch.cat([actor.l3.bias, actor.l3_logstd.bias])]
    flat = torch.cat([x.detach().reshape(-1) for x in parts]).numpy().astype(np.float32)
    noise, wants = np.random.default_rng(1).standard_normal((1000, act), dtype=np.float32), np.repeat(np.eye(want, dtype=np.float32)[[0, 2, 7, 0]], 250, 0)
    rows = np.zeros((1, 1000, width), np.float32)
    (life,), *_ = Bodies(env_id, [3], [1]).live([0], policy=[flat], wants=[wants], threads=1, noise=[noise], rows=rows)
    n = life.lived
    mu, log_std = policy(rows[0, :n, :state], wants[:n])
    np.testing.assert_allclose(rows[0, :n, state : state + act], np.clip(mu + np.exp(log_std) * noise[:n], -1, 1), atol=2e-6)


@pytest.mark.parametrize("divide", [1, 8])
def test_half_cheetah_is_hc_lives(divide):
    actions = np.sign(np.random.default_rng(2).standard_normal((1, 1000, 6))).astype(np.float32)
    out = []
    for bodies in (Bodies("HalfCheetah-v4", [5], [divide]), hc_lives.Bodies([5], [divide])):
        rows = np.zeros((1, 1000, 75), np.float32)
        (life,), _, final = bodies.live([0], policy=None, wants=[np.eye(18, dtype=np.float32)[0]], threads=1, actions=actions, rows=rows, stop_when_broken=True)
        out.append((rows, final, life.lived, life.broke, life.pay))
    for a, b in zip(*out):
        np.testing.assert_array_equal(a, b)
