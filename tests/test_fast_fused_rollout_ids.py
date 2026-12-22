"""IDS fused HalfCheetah rollout: all-explore parity with the indexed engine, exploit mean law, flag schedule.

`python tests/test_fast_fused_rollout_ids.py` prints a run() throughput comparison instead of testing.
"""

import time
import types

import numpy as np
import pytest
import torch

from test_fast_fused_rollout_indexed import E, T, _actor, _bits, _engine, _rel_err, _state, _torch_concentrations, _transfer_arrays


@pytest.mark.parametrize("beta_head", ["softplus", "mode_softplus"])
def test_all_explore_is_bitwise_indexed(beta_head):
    from cleanrl.shared.fast_fused_rollout_ids import FusedCheetahRolloutIDS
    from cleanrl.shared.fast_fused_rollout_indexed import FusedCheetahRolloutIndexed

    actor, encoder = _actor(beta_head, seed=3, index_scale=0.1)
    ref = _engine(FusedCheetahRolloutIndexed, actor, encoder, beta_head, z_seed=99)
    new = _engine(FusedCheetahRolloutIDS, actor, encoder, beta_head, z_seed=99)
    try:
        assert new.engine.explore.all() and new.engine.n_explore == E
        for rollout in range(2):
            got_ref, got_new = ref.engine.run(T), new.engine.run(T, n_explore=E)
            assert got_ref[0] == got_new[0] > 0
            for a, b in zip(got_ref[1:], got_new[1:5]):
                assert np.array_equal(_bits(a), _bits(b))
            assert got_new[5].all()
            for name, a in _transfer_arrays(ref.transfer).items():
                assert np.array_equal(_bits(a), _bits(_transfer_arrays(new.transfer)[name])), (rollout, name)
            for name, a in _state(ref).items():
                assert np.array_equal(_bits(a), _bits(_state(new)[name])), (rollout, name)
            assert np.array_equal(_bits(ref.engine.step_z), _bits(new.engine.step_z))
            assert np.array_equal(_bits(ref.engine.z), _bits(new.engine.z))
            assert new.engine.step_explore.all() and new.engine.explore.all()
    finally:
        ref.engine.close(), new.engine.close()


TARGETS = (4, 12, 2)  # one run each; staggered ages make every env reset at least once per run


@pytest.fixture(scope="module", params=["softplus", "mode_softplus"])
def ids_runs(request):
    from cleanrl.shared.fast_fused_rollout_ids import FusedCheetahRolloutIDS

    beta_head = request.param
    actor, encoder = _actor(beta_head, seed=3, index_scale=0.1)
    s = _engine(FusedCheetahRolloutIDS, actor, encoder, beta_head, z_seed=99)
    runs = []
    try:
        for target in TARGETS:
            out = s.engine.run(T, n_explore=target)
            tr = _transfer_arrays(s.transfer)
            runs.append(types.SimpleNamespace(
                target=target, logs=tuple(np.array(x) for x in out[1:]), live_explore=s.engine.explore.copy(),
                live_z=s.engine.z.copy(), z=s.engine.step_z.copy(), flag=s.engine.step_explore.copy(),
                **{k: tr[k].copy() for k in ("observations", "native_actions", "behavior_alpha", "behavior_beta",
                                             "trunc")}))
    finally:
        s.engine.close()
    return types.SimpleNamespace(actor=actor, encoder=encoder, runs=runs, beta_head=beta_head)


def test_laws_match_torch(ids_runs):
    r = ids_runs
    explore_err = exploit_err = mean_err = 0.0
    for run in r.runs:
        flag = run.flag.astype(bool)
        assert flag.any() and (~flag).any()
        assert not run.z[~flag].any(), "exploit steps record z = 0"
        alpha, beta = _torch_concentrations(r.actor, r.encoder, run.observations, run.z)
        explore_err = max(explore_err, _rel_err(run.behavior_alpha[flag], alpha[flag]),
                          _rel_err(run.behavior_beta[flag], beta[flag]))
        exploit_err = max(exploit_err, _rel_err(run.behavior_alpha[~flag], alpha[~flag]),
                          _rel_err(run.behavior_beta[~flag], beta[~flag]))
        # Exploit native is exactly the clamped mean of the recorded law (FP64, rounded to float32) ...
        a64, b64 = run.behavior_alpha.astype(np.float64), run.behavior_beta.astype(np.float64)
        exact = np.clip(a64 / (a64 + b64), 1e-6, 1 - 1e-6).astype(np.float32)
        assert np.array_equal(run.native_actions[~flag], exact[~flag])
        # ... and the torch z = 0 mean law to float accuracy.
        ref_mean = np.clip(alpha / (alpha + beta), 1e-6, 1 - 1e-6)
        mean_err = max(mean_err, _rel_err(run.native_actions[~flag], ref_mean[~flag]))
        # Explore steps really are draws, not means.
        assert np.median(np.abs(run.native_actions[flag] - exact[flag])) > 1e-3
    print(f"\n[{r.beta_head}] rel err vs torch fp64: explore law={explore_err:.2e} "
          f"exploit law={exploit_err:.2e} exploit mean action={mean_err:.2e}")
    assert explore_err < 1e-4 and exploit_err < 1e-4 and mean_err < 1e-5


def test_flag_schedule(ids_runs):
    runs = ids_runs.runs
    flag = np.concatenate([np.ones((1, E), np.uint8)] + [run.flag for run in runs]
                          + [runs[-1].live_explore[None]])      # [1 + 3T + 1, E]
    trunc = np.concatenate([run.trunc for run in runs]) > 0    # [3T, E]
    assert all((run.trunc > 0).any(0).all() for run in runs), "staggering should reset every env in every run"
    changed = flag[1:] != flag[:-1]                            # transition into step t (t=0..3T)
    assert not changed[0].any(), "initial flags are all 1 and used for the first action"
    assert not (changed[1:] & ~trunc).any(), "flags change only on the step after a truncation"
    for run in runs:
        assert run.live_explore.sum() == run.target, (run.target, run.live_explore)
    # Episode logs carry the flag the finished episode acted with (constant over that episode).
    offset = 0
    for run in runs:
        steps, envs, _, lengths, ep_flag = run.logs
        assert len(steps) == int((run.trunc > 0).sum())
        for step, env, length, f in zip(steps, envs, lengths, ep_flag):
            g = offset + int(step)
            assert flag[1 + g, env] == f
            start = max(0, g - int(length) + 1)
            assert (flag[1 + start:1 + g + 1, env] == f).all()
        offset += T


def _benchmark(repeats=15, threads=16):
    from cleanrl.shared.fast_fused_rollout_ids import FusedCheetahRolloutIDS
    from cleanrl.shared.fast_fused_rollout_indexed import FusedCheetahRolloutIndexed

    actor, encoder = _actor("mode_softplus", index_scale=0.1)
    engines = {
        "indexed": (_engine(FusedCheetahRolloutIndexed, actor, encoder, "mode_softplus", num_threads=threads), None),
        "ids_n16": (_engine(FusedCheetahRolloutIDS, actor, encoder, "mode_softplus", num_threads=threads), 16),
        "ids_n4": (_engine(FusedCheetahRolloutIDS, actor, encoder, "mode_softplus", num_threads=threads), 4),
    }

    def run(s, n):
        return s.engine.run(T) if n is None else s.engine.run(T, n_explore=n)

    times = {k: [] for k in engines}
    try:
        for s, n in engines.values():
            run(s, n)  # warm up; every env resets once, so ids_n4 ends with 4 explorers
        assert engines["ids_n4"][0].engine.explore.sum() == 4
        for _ in range(repeats):
            for name, (s, n) in engines.items():
                t0 = time.perf_counter()
                run(s, n)
                times[name].append(time.perf_counter() - t0)
    finally:
        for s, _ in engines.values():
            s.engine.close()
    for name, ts in times.items():
        med = float(np.median(ts))
        print(f"{name:8s} run({T}) x {E} envs, {threads} threads: median {med * 1e3:7.1f} ms "
              f"(min {min(ts) * 1e3:.1f}) = {T * E / med / 1e3:6.1f}k SPS")
    for name in ("ids_n16", "ids_n4"):
        print(f"{name} / indexed median time: {np.median(times[name]) / np.median(times['indexed']):.3f}")


if __name__ == "__main__":
    _benchmark()
