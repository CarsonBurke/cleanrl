"""v8: an arm's updates don't depend on where its neighbours cut its bursts; the rule ``beyond`` against its definition; episodes that end by falling."""
import json
import types

import numpy as np
import pytest
import torch

from cleanrl.shared import body_lives
from cleanrl.shared.td7_stack import NETS, LearnerArm, StackedTD7
from cleanrl.td7.fast import td7_practice_stack_v8 as v8

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def learner(make):
    arms = [LearnerArm(seed=k, play=k > 0, mean_target=k > 0, target_update_rate=50 if k else 250) for k in range(3)]
    out = make(arms, [v8.initial_networks(k, 16, 3, 12) for k in range(3)], 16, 3, 12, capacity=3000, max_episode_steps=1000, table_rows=64)
    rows = np.random.default_rng(0).standard_normal((3, 1000, out.row_dim), np.float32)
    rows[..., -1] = 1
    out.staging_np[:] = rows
    out.append([1000, 700, 1000])
    return out


@cuda
def test_an_arms_updates_do_not_depend_on_how_its_burst_is_cut():
    whole, cut = learner(StackedTD7), learner(v8.OwnDraws)
    whole.train([300, 300, 300])
    for n in (14, 100, 126, 60):
        cut.learn(n, [0, 1, 2])
    for net in NETS:
        torch.testing.assert_close(whole.S[net], cut.S[net], rtol=0, atol=0)
    alone = learner(v8.OwnDraws)  # arm 1 sits out while the others learn
    alone.learn(14, [0, 2]), alone.learn(300, [1]), alone.learn(286, [0, 2])
    for net in NETS:
        torch.testing.assert_close(whole.S[net], alone.S[net], rtol=0, atol=0)


def life_with(rng, sums, acts, fresh):
    return types.SimpleNamespace(lengths=acts, coords=sums.shape[1], fresh=fresh, share=0.5)


def test_beyond_is_its_definition_in_every_basis():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((5, 5))
    C, S, acts = A @ A.T, 30 * rng.standard_normal((40, 5)), rng.integers(100, 1000, 40)
    rate = rng.standard_normal(5) / 10
    fresh = [(int(n), rate * n + rng.standard_normal(5)) for n in rng.integers(50, 300, 30)]
    life = life_with(rng, S, acts, fresh)
    m, w, seen = v8.DrawnWants._beyond(life, S, np.ones(5), np.linalg.inv(C))
    latest = fresh[-next(i for i in range(1, 31) if sum(n for n, _ in fresh[-i:]) >= 1000) :]
    s = sum(d for _, d in latest) / sum(n for n, _ in latest) * (1 - seen["doubt"])
    assert 0 < seen["doubt"] < 0.2
    dot = lambda a, b: a @ np.linalg.solve(C, b)
    for e in range(40):
        g = S[e] - acts[e] * s
        mended = g - min(0, dot(g, s)) / dot(s, s) * s
        assert w[e] == pytest.approx(min(max(0, dot(S[e], g)), max(0, dot(S[e], mended))))
        assert dot(mended, s) >= -1e-9 and w[e] <= dot(S[e], S[e]) + 1e-9
        np.testing.assert_allclose(m[e], np.linalg.solve(C, mended))
    assert life.left == pytest.approx(w.sum() / sum(dot(x, x) for x in S)) and 0 < life.left < 1
    B = rng.standard_normal((5, 5))  # changes written in other coordinates
    other = life_with(rng, S @ B, acts, [(n, d @ B) for n, d in fresh])
    _, w2, _ = v8.DrawnWants._beyond(other, S @ B, np.ones(5), np.linalg.inv(B.T @ C @ B))
    np.testing.assert_allclose(w, w2, rtol=1e-6)


def test_nothing_is_left_of_what_the_pay_self_does_and_all_of_it_while_it_is_unknown():
    rate, acts = np.array([1.0, 0, 0]), np.full(20, 1000)
    S = 990 * np.eye(3)[[0]].repeat(20, 0)
    life = life_with(None, S, acts, [(100, 100 * rate)] * 20)
    v8.DrawnWants._beyond(life, S, np.ones(3), np.eye(3))
    assert life.left == 0
    life = life_with(None, S, acts, [])
    v8.DrawnWants._beyond(life, S, np.ones(3), np.eye(3))
    assert life.left == 1


@cuda
@pytest.mark.parametrize("env_id", ["Hopper-v4", "Walker2d-v4"])
def test_a_short_life_is_recorded_as_it_was_lived(env_id, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    arms = [dict(rule="control_v2", name="plain", stream=3, own_start=True, learning_starts=1500, stop_at=4000), dict(rule="beyond", name="beyond", stream=3, own_start=True, learning_starts=1500, stop_at=4000)]
    monkeypatch.setattr("sys.argv", ["v8", "--env-id", env_id, "--arms", json.dumps(arms), "--no-compile", "--env-threads", "2"])
    v8.main()
    kind = body_lives.KINDS[env_id]
    for name in ("plain", "beyond"):
        (run,) = tmp_path.glob(f"runs/*_{name}__1__*")
        x, rows = np.load(run / "steps.npy"), [json.loads(line) for line in open(run / "episodes.jsonl")]
        assert not (run / "failed.txt").exists() and rows[-1]["step"] >= 4000 - 1000
        for i, r in enumerate(rows):
            mine = x[x["episode"] == i + 1]
            assert len(mine) == r["steps"] and list(mine["place"]) == list(range(r["steps"])) and r["fell"] == bool(mine["fell"][-1]) and not mine["fell"][:-1].any()
            assert r["fell"] or r["broke"] or r["steps"] == 1000
            np.testing.assert_allclose(mine["change"].sum(0), r["change"], atol=1e-3)
            np.testing.assert_allclose(mine["pay"].sum(), r["pay"], atol=1e-2)
            assert mine["obs"].shape[1] == kind.obs and np.abs(mine["obs"][:, kind.positions :]).max() <= 10
        if name == "beyond":
            spread = [json.loads(line) for line in open(run / "spread.jsonl")]
            assert spread and all(0 <= s["beyond"]["left"] <= 1 for s in spread)
