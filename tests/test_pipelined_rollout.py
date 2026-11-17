"""Pipelined (grouped, async-physics) rollout: bit-identical to the sequential v3 rollout loop."""

import numpy as np
import pytest
import torch

from cleanrl.shared.host_population_actor import FusedPopulationActor
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.pipelined_rollout import (
    GroupedBetaPolicy, PipelinedRollout, SplitObsNorm, SplitRewardNorm, make_split_mujoco_vector_env,
    merge_infos,
)
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

HIDDEN, WIDTH = 43, 64


def random_weights(n, obs_dim, logits, seed):
    """Per-env actors with the meta_writer unit-row structure and spread gains/biases."""
    g = torch.Generator().manual_seed(seed)

    def rows(*shape):
        return torch.nn.functional.normalize(torch.randn(*shape, generator=g), dim=-1)

    return {"first_gate": rows(n, HIDDEN, obs_dim), "first_up": rows(n, HIDDEN, obs_dim),
            "first_down": rows(n, HIDDEN, WIDTH), "second_gate": rows(n, HIDDEN, WIDTH),
            "second_up": rows(n, HIDDEN, WIDTH), "second_down": rows(n, HIDDEN, WIDTH),
            "head": rows(n, logits, WIDTH), "log_gain": 0.3 * torch.randn(n, logits, generator=g),
            "bias": 0.5 * torch.randn(n, logits, generator=g)}


def same(a, b, where):
    """Bitwise equality of arrays, info object arrays, dicts and scalars (episode wall time excluded)."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for key in a:
            if key != "t":
                same(a[key], b[key], f"{where}[{key}]")
    elif isinstance(a, np.ndarray) and a.dtype == object:
        assert b.dtype == object and a.shape == b.shape, where
        for i, (x, y) in enumerate(zip(a, b)):
            assert (x is None) == (y is None), f"{where}[{i}]"
            if x is not None:
                same(x, y, f"{where}[{i}]")
    else:
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype and a.shape == b.shape, where
        assert a.tobytes() == b.tobytes(), where


def sequential(env_id, n, iterations, steps, seed, weights, threads):
    """The meta_writer_v3 loop: one vector env, full-width normalizers, one Beta draw per step."""
    envs = make_mujoco_vector_env(env_id, n, backend="native", num_threads=threads)
    try:
        space = envs.single_action_space
        obs_dim, act_dim = envs.single_observation_space.shape[0], space.shape[0]
        actor = FusedPopulationActor(n, obs_dim, 2 * act_dim, HIDDEN, WIDTH)
        actor.load(weights[0])
        rng = np.random.default_rng(seed)
        sampler = make_beta_sampler(n, act_dim, space.low, space.high)
        obs_norm, rew_norm = VectorObsNorm(n, (obs_dim,)), VectorRewardNorm(n, 0.99)

        def act(obs):
            native, action = sampler(actor(obs), rng)
            return native.copy(), action.copy()

        horizon = episode_horizon(env_id)
        warm = run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda o: act(o)[1],
                                horizon=horizon, phase_offsets=compute_phase_offsets(n, horizon, seed),
                                seed=seed)
        next_obs, trace = warm.next_obs, [warm.next_obs]
        for iteration in range(iterations):
            actor.load(weights[iteration])
            for _ in range(steps):
                obs_step = next_obs
                native, action = act(obs_step)
                raw_obs, raw_reward, terms, truncs, infos = envs.step(action)
                reward = rew_norm.normalize(raw_reward, terms)
                next_obs, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                trace.append((obs_step, native, action, raw_reward, reward, terms, truncs, next_obs,
                              transition_obs.copy(), infos))
        stats = (obs_norm.means, obs_norm.variances, obs_norm.counts, rew_norm.returns, rew_norm.means,
                 rew_norm.variances, rew_norm.counts)
        return trace, [s.copy() for s in stats], rng.bit_generator.state
    finally:
        envs.close()


def pipelined(env_id, n, iterations, steps, seed, weights, threads, groups):
    envs = make_split_mujoco_vector_env(env_id, n, num_groups=groups, num_threads=threads)
    try:
        space = envs.single_action_space
        obs_dim, act_dim = envs.single_observation_space.shape[0], space.shape[0]
        actor = FusedPopulationActor(n, obs_dim, 2 * act_dim, HIDDEN, WIDTH)
        actor.load(weights[0])
        rng = np.random.default_rng(seed)
        policy = GroupedBetaPolicy(actor, rng, envs.bounds, act_dim, space.low, space.high)
        obs_norm, rew_norm = SplitObsNorm(envs.group_sizes, (obs_dim,)), SplitRewardNorm(envs.group_sizes, 0.99)
        horizon = episode_horizon(env_id)
        warm = run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm,
                                act_fn=lambda o: policy.full(o)[1], horizon=horizon,
                                phase_offsets=compute_phase_offsets(n, horizon, seed), seed=seed)
        rollout = PipelinedRollout(envs, policy, obs_norm, rew_norm)
        rollout.start(warm.next_obs)
        trace = [warm.next_obs]
        for iteration in range(iterations):
            assert not rollout.pending
            actor.load(weights[iteration])
            for step in range(steps):
                tr = rollout.step(prefetch=step < steps - 1)
                trace.append((tr.observations, tr.native, tr.actions, tr.raw_rewards, tr.rewards,
                              tr.terminations, tr.truncations, tr.next_observations,
                              tr.transition_observations, tr.infos))
        stats = (obs_norm.means, obs_norm.variances, obs_norm.counts, rew_norm.returns, rew_norm.means,
                 rew_norm.variances, rew_norm.counts)
        return trace, stats, rng.bit_generator.state
    finally:
        envs.close()


@pytest.mark.parametrize("env_id,groups,threads", [
    ("HalfCheetah-v4", 2, 4), ("Hopper-v4", 2, 4), ("Walker2d-v4", 4, 3), ("HalfCheetah-v4", 1, 2),
])
def test_pipelined_rollout_is_bit_identical_to_sequential(env_id, groups, threads):
    n, iterations, steps, seed = 16, 3, 100, 1
    probe = make_mujoco_vector_env(env_id, 1, backend="native")
    obs_dim, act_dim = probe.single_observation_space.shape[0], probe.single_action_space.shape[0]
    probe.close()
    weights = [random_weights(n, obs_dim, 2 * act_dim, seed=10 + i) for i in range(iterations)]
    reference, ref_stats, ref_rng = sequential(env_id, n, iterations, steps, seed, weights, threads)
    trace, stats, rng_state = pipelined(env_id, n, iterations, steps, seed, weights, threads, groups)

    assert len(trace) == len(reference) == 1 + iterations * steps
    same(trace[0], reference[0], "warmup next_obs")
    names = ("obs", "native", "action", "raw_reward", "reward", "terms", "truncs", "next_obs",
             "transition_obs", "infos")
    episodes = truncations = terminations = 0
    for t, (got, want) in enumerate(zip(trace[1:], reference[1:])):
        for name, x, y in zip(names, got, want):
            same(x, y, f"step {t} {name}")
        episodes += sum(info is not None for info in want[-1].get("final_info", ()))
        truncations += int(want[6].sum())
        terminations += int(want[5].sum())
    for x, y in zip(stats, ref_stats):
        same(x, y, "normalizer statistics")
    assert rng_state == ref_rng
    # The trace must actually cross episode boundaries for this to mean anything.
    assert episodes > 0
    assert truncations > 0 or terminations > 0
    print(f"{env_id} groups={groups}: {len(trace) - 1} steps, {episodes} episodes, "
          f"{truncations} truncations, {terminations} terminations: bit-identical")


def test_merge_infos_matches_sync_vector_env_defaults():
    a = {"x": np.array([1.0, 2.0]), "_x": np.array([True, True]),
         "final_info": np.array([None, {"r": 1}], dtype=object), "_final_info": np.array([False, True])}
    b = {"x": np.array([3.0]), "_x": np.array([True])}
    merged = merge_infos([(a, 2), (b, 1)])
    same(merged["x"], np.array([1.0, 2.0, 3.0]), "x")
    same(merged["_final_info"], np.array([False, True, False]), "_final_info")
    assert list(merged["final_info"]) == [None, {"r": 1}, None]
    assert merge_infos([({}, 2), (b, 1)])["x"].tolist() == [0.0, 0.0, 3.0]


def test_split_obs_norm_row_updates_match_full_width():
    rng = np.random.default_rng(0)
    full, split = VectorObsNorm(8, (5,)), SplitObsNorm([4, 4], (5,))
    for _ in range(5):
        obs = rng.standard_normal((8, 5))
        same(split.normalize(obs), full.normalize(obs), "batch")
    for rows in (slice(3, 4), slice(2, 6), np.array([7, 1, 4])):
        obs = rng.standard_normal((len(np.arange(8)[rows]), 5))
        same(split.normalize(obs, rows=rows), full.normalize(obs, rows=rows), f"rows={rows}")
    same(split.means, full.means, "means")
    same(split.variances, full.variances, "variances")
    same(split.counts, full.counts, "counts")
    with pytest.raises(TypeError, match="slice"):
        split.normalize(np.zeros(5), rows=5)


def test_misuse_is_rejected():
    envs = make_split_mujoco_vector_env("HalfCheetah-v4", 4, num_groups=2, num_threads=2)
    try:
        envs.reset(seed=0)
        a, b = envs.groups
        a.step_submit(np.zeros((2, 6), dtype=np.float32), envs.runner)
        with pytest.raises(RuntimeError, match="in flight"):
            b.step_submit(np.zeros((2, 6), dtype=np.float32), envs.runner)
        with pytest.raises(RuntimeError, match="in flight"):
            a.step(np.zeros((2, 6), dtype=np.float32))
        a.step_collect()
        with pytest.raises(RuntimeError, match="without a submitted"):
            b.step_collect()
        with pytest.raises(ValueError, match="evenly"):
            make_split_mujoco_vector_env("HalfCheetah-v4", 5, num_groups=2)
    finally:
        envs.close()
