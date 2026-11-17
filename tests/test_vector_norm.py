"""Parity + perf tests for the shared vectorized normalization standard.

- Math/behavior must match the legacy per-env gym wrapper stack exactly
  (independent per-env stats, terminated-only reward returns, +-10 clip,
  final-before-reset ordering on autoreset boundaries).
- Perf test prints wrapper-stack vs vectorized throughput; it asserts parity,
  not timing (timing asserts are flaky on shared machines).
"""

import time

import gymnasium as gym
import numpy as np
import pytest

from cleanrl.shared.vector_norm import (
    VectorObsNorm,
    VectorRewardNorm,
    make_raw_continuous_env,
)

OBS_SHAPE = (17,)
N_ENVS = 4
GAMMA = 0.99


def _legacy_thunk(seed):
    def thunk():
        env = gym.make("HalfCheetah-v4")
        env = gym.wrappers.FlattenObservation(env)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)
        env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.TransformObservation(env, lambda o: np.clip(o, -10, 10))
        env = gym.wrappers.NormalizeReward(env, gamma=GAMMA)
        env = gym.wrappers.TransformReward(env, lambda r: np.clip(r, -10, 10))
        return env

    return thunk


def test_obs_math_matches_gym_running_mean_std():
    rng = np.random.default_rng(0)
    n, dim = 5, 7
    vec = VectorObsNorm(n, (dim,))
    rms = [gym.wrappers.normalize.RunningMeanStd(shape=(dim,)) for _ in range(n)]
    for _ in range(50):
        batch = rng.normal(size=(n, dim))
        out = vec.normalize(batch, out_dtype=np.float64)
        for i in range(n):
            rms[i].update(batch[i : i + 1])
            expected = np.clip(
                (batch[i] - rms[i].mean) / np.sqrt(rms[i].var + 1e-8), -10, 10
            )
            np.testing.assert_allclose(out[i], expected, rtol=0, atol=1e-12)
            np.testing.assert_allclose(vec.means[i], rms[i].mean, rtol=0, atol=1e-12)
            np.testing.assert_allclose(vec.variances[i], rms[i].var, rtol=0, atol=1e-12)
            assert vec.counts[i] == pytest.approx(rms[i].count)


def test_obs_subset_rows_match_sequential_wrapper_order():
    rng = np.random.default_rng(1)
    n, dim = 4, 5
    vec = VectorObsNorm(n, (dim,))
    rms = [gym.wrappers.normalize.RunningMeanStd(shape=(dim,)) for _ in range(n)]
    # Full-batch update, then a boundary second pass on rows 1 and 3 --
    # the autoreset order normalize_step() must reproduce.
    batch = rng.normal(size=(n, dim))
    vec.normalize(batch, out_dtype=np.float64)
    for i in range(n):
        rms[i].update(batch[i : i + 1])
    resets = rng.normal(size=(2, dim))
    out = vec.normalize(resets, rows=np.array([1, 3]), out_dtype=np.float64)
    for k, i in enumerate([1, 3]):
        rms[i].update(resets[k : k + 1])
        expected = np.clip(
            (resets[k] - rms[i].mean) / np.sqrt(rms[i].var + 1e-8), -10, 10
        )
        np.testing.assert_allclose(out[k], expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(vec.means[i], rms[i].mean, rtol=0, atol=1e-12)
        np.testing.assert_allclose(vec.variances[i], rms[i].var, rtol=0, atol=1e-12)


def test_reward_math_matches_gym_normalize_reward():
    rng = np.random.default_rng(2)
    n = 6
    vec = VectorRewardNorm(n, gamma=GAMMA)
    wraps = [
        gym.wrappers.NormalizeReward(gym.make("CartPole-v1"), gamma=GAMMA)
        for _ in range(n)
    ]
    for _ in range(100):
        raw = rng.normal(size=n)
        terms = rng.random(size=n) < 0.05
        out = vec.normalize(raw, terms, out_dtype=np.float64)
        for i in range(n):
            w = wraps[i]
            # Reproduce the wrapper scalar update for env i.
            w.returns = w.returns * GAMMA * (1.0 - float(terms[i])) + raw[i]
            w.return_rms.update(np.array([w.returns], dtype=np.float64))
            expected = np.clip(raw[i] / np.sqrt(w.return_rms.var + 1e-8), -10, 10)
            assert out[i] == pytest.approx(expected, abs=1e-12)
            assert vec.returns[i] == pytest.approx(float(np.asarray(w.returns)))
            assert vec.means[i] == pytest.approx(float(w.return_rms.mean))
            assert vec.variances[i] == pytest.approx(float(w.return_rms.var))


def test_boundary_ordering_matches_wrapper_sequence():
    rng = np.random.default_rng(3)
    n, dim = 4, 6
    vec = VectorObsNorm(n, (dim,))
    rms = [gym.wrappers.normalize.RunningMeanStd(shape=(dim,)) for _ in range(n)]
    raw_next = rng.normal(size=(n, dim))
    finals = rng.normal(size=(n, dim))
    boundaries = np.array([1, 3])
    infos = {
        "final_observation": [None, finals[1], None, finals[3]],
        "_final_observation": np.array([False, True, False, True]),
    }
    next_obs, trans_obs = vec.normalize_step(
        raw_next,
        np.array([False, True, False, False]),
        np.array([False, False, False, True]),
        infos,
    )
    # Expected wrapper order: transition batch (finals at boundaries) for all
    # rows, then reset batch for boundary rows.
    transition = raw_next.copy()
    transition[boundaries] = finals[boundaries]
    for i in range(n):
        rms[i].update(transition[i : i + 1])
    expected_trans = np.clip(
        (transition - np.array([r.mean for r in rms]))
        / np.sqrt(np.array([r.var for r in rms]) + 1e-8),
        -10,
        10,
    )
    np.testing.assert_allclose(trans_obs, expected_trans.astype(np.float32), atol=1e-6)
    for k, i in enumerate(boundaries):
        rms[i].update(raw_next[i : i + 1])
    expected_next = expected_trans.copy()
    for i in boundaries:
        expected_next[i] = np.clip(
            (raw_next[i] - rms[i].mean) / np.sqrt(rms[i].var + 1e-8), -10, 10
        )
    np.testing.assert_allclose(next_obs, expected_next.astype(np.float32), atol=1e-6)
    for i in range(n):
        np.testing.assert_allclose(vec.means[i], rms[i].mean, rtol=0, atol=1e-12)
        np.testing.assert_allclose(vec.variances[i], rms[i].var, rtol=0, atol=1e-12)


def _rollout_equal(steps=200, num_envs=16, seed=1):
    legacy = gym.vector.SyncVectorEnv([_legacy_thunk(seed) for _ in range(num_envs)])
    raw = gym.vector.SyncVectorEnv(
        [make_raw_continuous_env("HalfCheetah-v4", i, False, "test") for i in range(num_envs)]
    )
    obs_norm = VectorObsNorm(num_envs, (17,))
    rew_norm = VectorRewardNorm(num_envs, gamma=GAMMA)
    try:
        legacy_obs, _ = legacy.reset(seed=seed)
        raw_obs, _ = raw.reset(seed=seed)
        next_obs = obs_norm.normalize(raw_obs)
        np.testing.assert_allclose(next_obs, legacy_obs, atol=1e-6)
        rng = np.random.default_rng(seed)
        t_legacy, t_vec = 0.0, 0.0
        for _ in range(steps):
            actions = rng.uniform(-1.0, 1.0, size=(num_envs, 6)).astype(np.float32)
            t = time.perf_counter()
            l_obs, l_rew, _, _, _ = legacy.step(actions)
            t_legacy += time.perf_counter() - t
            t = time.perf_counter()
            r_obs, r_rew, terms, truncs, infos = raw.step(actions)
            v_rew = rew_norm.normalize(r_rew, terms)
            v_obs, _ = obs_norm.normalize_step(r_obs, terms, truncs, infos)
            t_vec += time.perf_counter() - t
            np.testing.assert_allclose(v_obs, l_obs, atol=1e-6)
            np.testing.assert_allclose(v_rew, l_rew, atol=1e-6)
        return t_legacy, t_vec
    finally:
        legacy.close()
        raw.close()


def test_same_step_autoreset_assumption():
    """Guard the ordering contract: SyncVectorEnv must return reset (not
    final) obs at boundaries, with the final obs stashed in infos."""
    envs = gym.vector.SyncVectorEnv(
        [
            lambda: gym.wrappers.TimeLimit(gym.make("CartPole-v1"), max_episode_steps=5),
            lambda: gym.wrappers.TimeLimit(gym.make("CartPole-v1"), max_episode_steps=5),
        ]
    )
    try:
        envs.reset(seed=0)
        saw_boundary = False
        for _ in range(8):
            obs, _, terms, truncs, infos = envs.step(np.zeros(2, dtype=int))
            if np.any(np.logical_or(terms, truncs)):
                saw_boundary = True
                assert infos.get("final_observation") is not None
                for i in np.flatnonzero(np.logical_or(terms, truncs)):
                    # Same-step autoreset: live obs differs from stashed final.
                    assert not np.array_equal(obs[i], infos["final_observation"][i])
        assert saw_boundary
    finally:
        envs.close()


def test_halfcheetah_parity_and_report_speedup(capsys):
    t_legacy, t_vec = _rollout_equal()
    with capsys.disabled():
        print(
            f"\n[vector_norm] legacy wrappers: {t_legacy:.3f}s, "
            f"vectorized: {t_vec:.3f}s, speedup: {t_legacy / t_vec:.2f}x"
        )


def test_reset_rows_match_a_fresh_normalizer_and_leave_others_alone():
    rng = np.random.default_rng(5)
    n, rows = 6, np.array([1, 4])
    obs_norm, rew_norm = VectorObsNorm(n, OBS_SHAPE), VectorRewardNorm(n, gamma=GAMMA)
    for _ in range(50):
        obs_norm.normalize(rng.normal(size=(n,) + OBS_SHAPE).astype(np.float32))
        rew_norm.normalize(rng.normal(size=n), np.zeros(n, dtype=bool))
    kept = [s.copy() for s in (obs_norm.means, obs_norm.variances, rew_norm.returns, rew_norm.variances)]
    obs_norm.reset(rows)
    rew_norm.reset(rows)
    others = np.setdiff1d(np.arange(n), rows)
    for before, after in zip(kept, (obs_norm.means, obs_norm.variances, rew_norm.returns, rew_norm.variances)):
        np.testing.assert_array_equal(before[others], after[others])
    # The native kernel holds the arrays' addresses: reset rows must now evolve exactly as fresh ones.
    fresh_obs, fresh_rew = VectorObsNorm(len(rows), OBS_SHAPE), VectorRewardNorm(len(rows), gamma=GAMMA)
    for _ in range(20):
        obs = rng.normal(size=(n,) + OBS_SHAPE).astype(np.float32)
        raw, terms = rng.normal(size=n), rng.random(n) < 0.1
        np.testing.assert_array_equal(obs_norm.normalize(obs)[rows], fresh_obs.normalize(obs[rows]))
        np.testing.assert_array_equal(rew_norm.normalize(raw, terms)[rows], fresh_rew.normalize(raw[rows], terms[rows]))
    obs_norm.reset()
    np.testing.assert_array_equal(obs_norm.counts, VectorObsNorm(n, OBS_SHAPE).counts)


def test_pooled_obs_matches_gym_batch_running_mean_std_and_boundary_order():
    from cleanrl.shared.vector_norm import PooledObsNorm

    rng = np.random.default_rng(3)
    n, dim = 6, 7
    pooled = PooledObsNorm(n, (dim,))
    rms = gym.wrappers.normalize.RunningMeanStd(shape=(dim,))
    for step in range(40):
        batch = rng.normal(loc=3.0, scale=2.0, size=(n, dim))
        if step % 7 == 3:  # autoreset boundary: final rows first, then the reset rows
            terms = np.zeros(n, dtype=bool); terms[[1, 4]] = True
            finals = np.empty(n, dtype=object); finals[[1, 4]] = list(rng.normal(size=(2, dim)))
            infos = {"final_observation": finals, "_final_observation": terms.copy()}
            next_obs, trans_obs = pooled.normalize_step(batch, terms, np.zeros(n, dtype=bool), infos)
            transition = batch.copy(); transition[[1, 4]] = np.stack(finals[[1, 4]])
            rms.update(transition)
            np.testing.assert_allclose(trans_obs, np.clip((transition - rms.mean) / np.sqrt(rms.var + 1e-8), -10, 10), atol=1e-6)
            rms.update(batch[[1, 4]])
            out = next_obs[[1, 4]]; batch = batch[[1, 4]]
        else:
            out = pooled.normalize(batch, out_dtype=np.float64)
            rms.update(batch)
        np.testing.assert_allclose(out, np.clip((batch - rms.mean) / np.sqrt(rms.var + 1e-8), -10, 10), rtol=0, atol=1e-6)
        np.testing.assert_allclose(pooled.means, np.broadcast_to(rms.mean, (n, dim)), rtol=0, atol=1e-12)
        np.testing.assert_allclose(pooled.variances, np.broadcast_to(rms.var, (n, dim)), rtol=0, atol=1e-12)
        assert np.all(pooled.counts == pytest.approx(rms.count))


def test_pooled_obs_is_env_permutation_equivariant_and_resets_whole():
    from cleanrl.shared.vector_norm import PooledObsNorm

    rng = np.random.default_rng(4)
    n = 5
    a, b = PooledObsNorm(n, OBS_SHAPE), PooledObsNorm(n, OBS_SHAPE)
    perm = rng.permutation(n)
    for _ in range(30):
        batch = rng.normal(size=(n,) + OBS_SHAPE)
        np.testing.assert_allclose(a.normalize(batch)[perm], b.normalize(batch[perm]), rtol=0, atol=1e-6)
    with pytest.raises(ValueError):
        a.reset(np.array([0, 2]))
    a.reset()
    np.testing.assert_array_equal(a.counts, PooledObsNorm(n, OBS_SHAPE).counts)


def _twin_trace(make, step, steps, rng):
    """Drive a native-backed normalizer and a reference-only twin through one trace."""
    native, reference = make(), make()
    for t in range(steps):
        args = step(t, rng)
        for dtype in (np.float32, np.float64):
            if dtype is np.float64 and t % 2:
                continue
            a = native.normalize(*args, out_dtype=dtype)
            b = reference._normalize_numpy(*(args + ((None,) if isinstance(native, VectorObsNorm) else ())), dtype)
            np.testing.assert_array_equal(a, b)
    return native, reference


def test_pooled_native_kernels_are_bit_identical_to_reference():
    from cleanrl.shared.vector_norm import PooledObsNorm, PooledRewardNorm

    rng = np.random.default_rng(11)
    n = 16
    obs_native, obs_ref = _twin_trace(
        lambda: PooledObsNorm(n, OBS_SHAPE),
        lambda t, r: (r.normal(loc=r.normal(size=OBS_SHAPE) * 4, scale=3.0, size=(n,) + OBS_SHAPE).astype(np.float32),),
        300, rng)
    rew_native, rew_ref = _twin_trace(
        lambda: PooledRewardNorm(n, gamma=GAMMA),
        lambda t, r: (r.normal(loc=2.0, size=n), r.random(n) < 0.02),
        300, rng)
    for a, b in ((obs_native, obs_ref), (rew_native, rew_ref)):
        np.testing.assert_array_equal(a.means, b.means)
        np.testing.assert_array_equal(a.variances, b.variances)
        np.testing.assert_array_equal(a.counts, b.counts)
    np.testing.assert_array_equal(rew_native.returns, rew_ref.returns)


def test_pooled_reward_matches_shared_running_return_variance():
    from cleanrl.shared.vector_norm import PooledRewardNorm

    rng = np.random.default_rng(12)
    n = 6
    pooled = PooledRewardNorm(n, gamma=GAMMA)
    rms = gym.wrappers.normalize.RunningMeanStd(shape=())
    returns = np.zeros(n)
    for _ in range(200):
        rewards, terms = rng.normal(size=n), rng.random(n) < 0.05
        out = pooled.normalize(rewards, terms, out_dtype=np.float64)
        returns = returns * GAMMA * (1 - terms) + rewards
        rms.update(returns)
        np.testing.assert_allclose(out, np.clip(rewards / np.sqrt(rms.var + 1e-8), -10, 10), rtol=0, atol=1e-10)
        np.testing.assert_allclose(pooled.returns, returns, rtol=0, atol=1e-12)
        assert np.all(pooled.variances == pooled.variances[0])
    with pytest.raises(ValueError):
        pooled.reset(np.array([1]))
