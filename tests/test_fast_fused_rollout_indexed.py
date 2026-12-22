"""Indexed fused HalfCheetah rollout: zero-index parity with the original engine, exact index head, z law.

The engine is CPU C code; the torch reference runs on CPU. `python tests/test_fast_fused_rollout_indexed.py`
prints a run() throughput comparison against FusedCheetahRollout instead of testing.
"""

import math
import time
import types

import numpy as np
import pytest
import torch

E, T, K, IW = 16, 1024, 8, 64
HORIZON = 1000
FIELDS = ("observations", "native_actions", "behavior_alpha", "behavior_beta",
          "raw_observations", "raw_next", "raw_rewards", "env_ids")


def _actor(beta_head, seed=0, index_scale=0.0):
    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import Encoder
    from cleanrl.ppo_continuous_action_qsd_opt_v3 import IndexedZsActor

    torch.manual_seed(seed)
    args = types.SimpleNamespace(actor_width=64, zs_dim=256, beta_head=beta_head, actor_arch="tanh",
                                 actor_blocks=3, ensemble_heads=K, index_width=IW)
    actor = IndexedZsActor(17, 6, args)
    encoder = Encoder(17, 6, 256, 256)
    with torch.no_grad():  # the head is zero at init; move it so actions depend on the state
        actor.head.weight.normal_(0.0, 0.1)
        actor.head.bias.normal_(0.0, 0.1)
        if index_scale:
            for p in (actor.index.x.weight, actor.index.x.bias, actor.index.z.weight, actor.index.out.weight):
                p.normal_(0.0, index_scale)
    return actor, encoder


def _engine(cls, actor, encoder, beta_head, *, seed=7, num_threads=4, num_steps=T, envs=None, **kw):
    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import TrackingObsNorm
    from cleanrl.shared.mujoco_env import make_mujoco_vector_env
    from cleanrl.shared.rollout_transfer import RolloutTransfer
    from cleanrl.shared.vector_norm import VectorRewardNorm

    if envs is None:
        envs = make_mujoco_vector_env("HalfCheetah-v4", E, backend="native", num_threads=1)
    raw, _ = envs.reset(seed=1)
    shape = envs.single_observation_space.shape
    obs_norm = TrackingObsNorm(E, shape)
    rew_norm = VectorRewardNorm(E, 0.99)
    cur = obs_norm.normalize(raw).copy()
    fields = {"observations": shape, "native_actions": (6,), "behavior_alpha": (6,), "behavior_beta": (6,),
              "raw_observations": shape, "raw_next": shape, "raw_rewards": (1,), "env_ids": (1,)}
    transfer = RolloutTransfer(num_steps, E, shape, "cpu", store_transition_observations=True, fields=fields)
    low, high = envs.single_action_space.low, envs.single_action_space.high
    engine = cls(envs, actor, encoder, obs_norm, rew_norm, transfer, cur, np.zeros(E, bool), low, high,
                 beta_head=beta_head, seed=seed, num_threads=num_threads, **kw)
    # Staggered episode ages: env e first truncates after 50(e+1) steps, so both rollouts see resets.
    engine._elapsed[:] = HORIZON - 50 * (np.arange(E) + 1)
    return types.SimpleNamespace(engine=engine, envs=envs, obs_norm=obs_norm, rew_norm=rew_norm, transfer=transfer)


def _bits(x):
    return np.ascontiguousarray(x).view(np.uint8)


def _state(s):
    o, r, n = s.obs_norm, s.rew_norm, s.engine
    return {
        "obs_means": o.means, "obs_vars": o.variances, "obs_counts": o.counts, "obs_raw": o.raw,
        "cur_norm_obs": n.cur_norm_obs, "rew_returns": r.returns, "rew_means": r.means,
        "rew_vars": r.variances, "rew_counts": r.counts, "ep_returns": s.envs._episode_returns,
        "ep_lengths": s.envs._episode_lengths, "elapsed": n._elapsed, "suppress": n.suppress,
    }


def _transfer_arrays(tr):
    out = {"rew": tr._host_fields[0], "term": tr._host_fields[1], "trunc": tr._host_fields[2],
           "trans_obs": tr._host_transitions}
    out.update(tr._host_extra)
    return out


@torch.no_grad()
def _torch_concentrations(actor, encoder, obs, z):
    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import beta_shapes

    a, e = actor.double(), encoder.double()
    try:
        o = torch.from_numpy(obs.reshape(-1, obs.shape[-1])).double()
        zz = None if z is None else torch.from_numpy(z.reshape(-1, z.shape[-1])).double()
        alpha, beta = beta_shapes(a(o, e.zs(o), zz), a.beta_head)
        return alpha.numpy().reshape(obs.shape[:-1] + (-1,)), beta.numpy().reshape(obs.shape[:-1] + (-1,))
    finally:
        actor.float(), encoder.float()


def _rel_err(c, ref):
    return float(np.max(np.abs(c.astype(np.float64) - ref) / np.abs(ref)))


@pytest.mark.parametrize("beta_head", ["softplus", "mode_softplus"])
def test_zero_index_is_bitwise_original(beta_head):
    from cleanrl.shared.fast_fused_rollout import FusedCheetahRollout
    from cleanrl.shared.fast_fused_rollout_indexed import FusedCheetahRolloutIndexed

    actor, encoder = _actor(beta_head)
    assert not actor.index.out.weight.any()
    ref = _engine(FusedCheetahRollout, actor, encoder, beta_head)
    new = _engine(FusedCheetahRolloutIndexed, actor, encoder, beta_head, z_seed=12345)
    try:
        for rollout in range(2):
            got_ref, got_new = ref.engine.run(T), new.engine.run(T)
            assert got_ref[0] == got_new[0] > 0, "need completed episodes in each rollout"
            for a, b in zip(got_ref[1:], got_new[1:]):
                assert np.array_equal(_bits(a), _bits(b))
            for name, a in _transfer_arrays(ref.transfer).items():
                assert np.array_equal(_bits(a), _bits(_transfer_arrays(new.transfer)[name])), (rollout, name)
            for name, a in _state(ref).items():
                assert np.array_equal(_bits(a), _bits(_state(new)[name])), (rollout, name)
            assert ref.transfer._host_fields[2].any()
    finally:
        ref.engine.close(), new.engine.close()


@pytest.fixture(scope="module", params=["softplus", "mode_softplus"])
def indexed_run(request):
    """Two rollouts with random non-zero index weights, recording z before, during and after."""
    from cleanrl.shared.fast_fused_rollout_indexed import FusedCheetahRolloutIndexed

    beta_head = request.param
    actor, encoder = _actor(beta_head, seed=3, index_scale=0.1)
    s = _engine(FusedCheetahRolloutIndexed, actor, encoder, beta_head, z_seed=99)
    z0 = s.engine.z.copy()
    rollouts = []
    try:
        for _ in range(2):
            s.engine.run(T)
            tr = _transfer_arrays(s.transfer)
            rollouts.append({k: tr[k].copy() for k in ("observations", "behavior_alpha", "behavior_beta", "trunc")}
                            | {"z": s.engine.step_z.copy()})
        live = s.engine.z.copy()
    finally:
        s.engine.close()
    return types.SimpleNamespace(actor=actor, encoder=encoder, z0=z0, rollouts=rollouts, live=live, beta_head=beta_head)


def test_index_head_matches_torch(indexed_run):
    from cleanrl.shared.fast_fused_rollout import FusedCheetahRollout

    r = indexed_run
    errs = []
    for ro in r.rollouts:
        alpha, beta = _torch_concentrations(r.actor, r.encoder, ro["observations"], ro["z"])
        errs.append(max(_rel_err(ro["behavior_alpha"], alpha), _rel_err(ro["behavior_beta"], beta)))
        base_alpha, _ = _torch_concentrations(r.actor, r.encoder, ro["observations"], None)
        assert np.median(np.abs(base_alpha - alpha) / base_alpha) > 1e-2, "index head must move the policy"

    # The original engine's own error against torch on its rollout sets the tolerance scale.
    base = _engine(FusedCheetahRollout, r.actor, r.encoder, r.beta_head)
    try:
        base.engine.run(T)
        tr = _transfer_arrays(base.transfer)
        alpha, beta = _torch_concentrations(r.actor, r.encoder, tr["observations"], None)
        base_err = max(_rel_err(tr["behavior_alpha"], alpha), _rel_err(tr["behavior_beta"], beta))
    finally:
        base.engine.close()
    print(f"\n[{r.beta_head}] max rel err vs torch fp64: indexed={max(errs):.2e} original={base_err:.2e}")
    assert base_err < 1e-4
    assert max(errs) < 1e-4


def test_z_law_and_reset_schedule(indexed_run):
    r = indexed_run
    z = np.concatenate([r.z0[None]] + [ro["z"] for ro in r.rollouts])  # [1 + 2T, E, K]
    trunc = np.concatenate([ro["trunc"] for ro in r.rollouts]) > 0       # [2T, E]
    assert trunc.any(0).all() and trunc.sum() >= 2 * E - 2

    np.testing.assert_allclose(z.sum(-1), 0.0, atol=2e-5)
    np.testing.assert_allclose(np.linalg.norm(z.astype(np.float64), axis=-1), math.sqrt(K - 1), rtol=1e-5)

    assert np.array_equal(z[0], z[1]), "the first action uses the create-time index"
    changed = (z[2:] != z[1:-1]).any(-1)                                 # step t+1 vs t, t = 0..2T-2
    assert np.array_equal(changed, trunc[:-1]), "z changes exactly on the step after a truncation"
    last_changed = (r.live != z[-1]).any(-1)
    assert np.array_equal(last_changed, trunc[-1])

    distinct = np.unique(np.concatenate([z.reshape(-1, K), r.live]), axis=0)
    assert len(distinct) == E + trunc.sum(), "every env and every redraw gets its own index"


def test_z_covariance_and_seeding():
    from cleanrl.shared.fast_fused_rollout_indexed import FusedCheetahRolloutIndexed
    from cleanrl.shared.mujoco_env import make_mujoco_vector_env

    actor, encoder = _actor("softplus")
    envs = make_mujoco_vector_env("HalfCheetah-v4", E, backend="native", num_threads=1)
    draws = []
    for z_seed in range(256):
        s = _engine(FusedCheetahRolloutIndexed, actor, encoder, "softplus", num_threads=1, num_steps=1,
                    envs=envs, z_seed=z_seed)
        draws.append(s.engine.z.copy())
        s.engine.close()
    z = np.concatenate(draws).astype(np.float64)
    cov = z.T @ z / len(z)
    target = np.eye(K) - 1.0 / K
    assert np.abs(cov - target).max() < 0.12, np.abs(cov - target).max()
    assert np.abs(z.mean(0)).max() < 0.1

    a = _engine(FusedCheetahRolloutIndexed, actor, encoder, "softplus", num_threads=1, num_steps=1,
                envs=envs, seed=1, z_seed=5)
    b = _engine(FusedCheetahRolloutIndexed, actor, encoder, "softplus", num_threads=1, num_steps=1,
                envs=envs, seed=2, z_seed=5)
    try:
        assert np.array_equal(a.engine.z, b.engine.z), "z depends on z_seed only"
        assert np.array_equal(a.engine.z, draws[5].astype(np.float32))
    finally:
        a.engine.close(), b.engine.close()


def _benchmark(repeats=15, threads=16):
    from cleanrl.shared.fast_fused_rollout import FusedCheetahRollout
    from cleanrl.shared.fast_fused_rollout_indexed import FusedCheetahRolloutIndexed

    # index.out == 0 gives the original trajectories, isolating compute; the random index also moves the
    # physics (different actions, contacts), so its time includes trajectory effects.
    actor, encoder = _actor("mode_softplus")
    actor_rand, encoder_rand = _actor("mode_softplus", index_scale=0.1)
    engines = {
        "original": _engine(FusedCheetahRollout, actor, encoder, "mode_softplus", num_threads=threads),
        "idx_zero": _engine(FusedCheetahRolloutIndexed, actor, encoder, "mode_softplus", num_threads=threads),
        "idx_rand": _engine(FusedCheetahRolloutIndexed, actor_rand, encoder_rand, "mode_softplus",
                            num_threads=threads),
    }
    times = {k: [] for k in engines}
    try:
        for s in engines.values():
            s.engine.run(T)  # warm caches and the thread pool
        for _ in range(repeats):  # interleave so box load drifts hit both equally
            for name, s in engines.items():
                t0 = time.perf_counter()
                s.engine.run(T)
                times[name].append(time.perf_counter() - t0)
    finally:
        for s in engines.values():
            s.engine.close()
    for name, ts in times.items():
        med = float(np.median(ts))
        print(f"{name:8s} run({T}) x {E} envs, {threads} threads: median {med * 1e3:7.1f} ms "
              f"(min {min(ts) * 1e3:.1f}) = {T * E / med / 1e3:6.1f}k SPS")
    for name in ("idx_zero", "idx_rand"):
        print(f"{name} / original median time: {np.median(times[name]) / np.median(times['original']):.3f}")


if __name__ == "__main__":
    _benchmark()
