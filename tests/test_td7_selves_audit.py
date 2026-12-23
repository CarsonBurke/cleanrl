"""Pure CPU unit tests for benchmarks/td7_selves/audit_suite.py."""
from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from benchmarks.td7_selves.audit_suite import (
    CANONICAL_ENV_ORDER,
    OrthogonalObsWrapper,
    _detect_rotated,
    audit_physics,
    compare_runs,
    load_policy_bundle,
    main as audit_main,
    make_orthogonal_matrix,
)
from cleanrl.td7.selves import selves_core, td7_selves_v2


# --------------------------------------------------------------------------- #
# 1. OrthogonalObsWrapper & make_orthogonal_matrix
# --------------------------------------------------------------------------- #
def test_make_orthogonal_matrix_properties_and_determinism():
    for dim in (3, 11, 17, 32):
        q1 = make_orthogonal_matrix(dim, seed=123)
        q2 = make_orthogonal_matrix(dim, seed=123)
        q3 = make_orthogonal_matrix(dim, seed=124)

        assert q1.shape == (dim, dim)
        assert q1.dtype == np.float64
        np.testing.assert_array_equal(q1, q2)
        assert not np.allclose(q1, q3)

        eye = np.eye(dim, dtype=np.float64)
        np.testing.assert_allclose(q1.T @ q1, eye, atol=1e-12)
        np.testing.assert_allclose(q1 @ q1.T, eye, atol=1e-12)
        assert abs(abs(np.linalg.det(q1)) - 1.0) < 1e-12

    # Proper orthogonal (SO(d)) always has det = +1.
    for seed in range(10):
        q_so = make_orthogonal_matrix(17, seed=seed, proper=True)
        assert abs(np.linalg.det(q_so) - 1.0) < 1e-12


@pytest.mark.parametrize("env_id", ["HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"])
def test_orthogonal_wrapper_mujoco_envs(env_id: str):
    raw_env = gym.make(env_id)
    rot_env = OrthogonalObsWrapper(gym.make(env_id), seed=42)
    try:
        dim = raw_env.observation_space.shape[0]
        assert rot_env.Q.shape == (dim, dim)
        assert rot_env.ortho_error < 1e-12
        assert rot_env.max_axis_alignment < 0.99
        with pytest.raises(ValueError):
            rot_env.Q[0, 0] = 0.0  # read-only guard

        raw_obs, _ = raw_env.reset(seed=77)
        rot_obs, _ = rot_env.reset(seed=77)
        assert rot_env.observation_space.contains(rot_obs)
        np.testing.assert_allclose(rot_obs, rot_env.Q @ raw_obs, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(rot_obs), np.linalg.norm(raw_obs), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(rot_env.inverse_transform(rot_obs), raw_obs, atol=1e-12)

        rng = np.random.default_rng(7)
        prev_raw, prev_rot = raw_obs.copy(), rot_obs.copy()
        for _ in range(15):
            act = rng.uniform(-1.0, 1.0, size=raw_env.action_space.shape)
            raw_obs, r_raw, term_raw, trunc_raw, _ = raw_env.step(act)
            rot_obs, r_rot, term_rot, trunc_rot, _ = rot_env.step(act)
            assert r_rot == pytest.approx(r_raw, abs=1e-12)
            assert term_rot == term_raw
            assert trunc_rot == trunc_raw
            np.testing.assert_allclose(np.linalg.norm(rot_obs), np.linalg.norm(raw_obs), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                np.linalg.norm(rot_obs - prev_rot),
                np.linalg.norm(raw_obs - prev_raw),
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(rot_env.inverse_transform(rot_obs), raw_obs, atol=1e-12)
            prev_raw, prev_rot = raw_obs.copy(), rot_obs.copy()
            if term_raw or trunc_raw:
                break

        # Batched transform / inverse_transform roundtrip.
        batch = rng.standard_normal((8, dim))
        batch_rot = rot_env.transform(batch)
        np.testing.assert_allclose(np.linalg.norm(batch_rot, axis=1), np.linalg.norm(batch, axis=1), atol=1e-12)
        np.testing.assert_allclose(rot_env.inverse_transform(batch_rot), batch, atol=1e-12)
    finally:
        raw_env.close()
        rot_env.close()


def test_orthogonal_wrapper_explicit_q_validation_and_finite_bounds():
    class _BoundedEnv(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Box(
                low=np.array([-1.0, -np.inf, 0.0], dtype=np.float32),
                high=np.array([2.0, np.inf, 3.0], dtype=np.float32),
            )
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            return np.array([0.5, 1.0, 1.5], dtype=np.float32), {}

        def step(self, action):
            return np.array([0.5, 1.0, 1.5], dtype=np.float32), 0.0, False, False, {}

    w = OrthogonalObsWrapper(_BoundedEnv(), seed=5)
    obs, _ = w.reset()
    assert not np.any(np.isnan(w.observation_space.low))
    assert not np.any(np.isnan(w.observation_space.high))
    assert w.observation_space.contains(obs)

    # Reject non-orthogonal Q.
    with pytest.raises(ValueError, match="not orthogonal"):
        OrthogonalObsWrapper(_BoundedEnv(), Q=2.0 * np.eye(3))
    # Reject wrong shape.
    with pytest.raises(ValueError, match="shape"):
        OrthogonalObsWrapper(_BoundedEnv(), Q=np.eye(4))
    # Accept valid explicit Q.
    q_custom = make_orthogonal_matrix(3, seed=99)
    w2 = OrthogonalObsWrapper(_BoundedEnv(), Q=q_custom)
    assert w2.seed is None
    np.testing.assert_allclose(w2.Q, q_custom, atol=1e-15)


# --------------------------------------------------------------------------- #
# 2. audit_physics (dummy policy, legacy v2 checkpoint, selves_core ensembles)
# --------------------------------------------------------------------------- #
def test_audit_physics_dummy_random_policy_across_divides():
    class _SeededRandomPolicy:
        def __init__(self, act_dim: int):
            self.act_dim = act_dim
            self.rng = np.random.default_rng(0)

        def reset(self, seed: int = 0) -> None:
            self.rng = np.random.default_rng(seed + 999)

        def __call__(self, obs: np.ndarray) -> np.ndarray:
            return self.rng.uniform(-1.0, 1.0, size=self.act_dim).astype(np.float32)

    report = audit_physics(
        _SeededRandomPolicy(6),
        env_id="HalfCheetah-v4",
        episodes=2,
        divides=(1, 2, 4),
        max_steps=100,
    )
    assert report.env_id == "HalfCheetah-v4"
    assert not report.rotated
    assert "policy" in report.selves
    pol = report.selves["policy"]
    assert set(pol.by_divide.keys()) == {1, 2, 4}
    for div in (1, 2, 4):
        r = pol.by_divide[div]
        assert np.isfinite(r.pay_mean)
        assert np.isfinite(r.turns_mean)
        assert r.peak_joint_speed > 0.0
        assert r.deepest_contact_cm >= 0.0
        assert np.isfinite(r.energy_gain_per_work_mean)
        assert r.total_motor_work_mean > 0.0
    assert pol.survival_ratio is not None and np.isfinite(pol.survival_ratio)
    assert pol.survival_ratio_dt8 is None

    # Table formatting and JSON serialization.
    table = report.format_table()
    assert "Physics Audit" in table
    assert "surv(4/1)" in table
    encoded = json.dumps(report.to_dict())
    assert "survival_ratio" in encoded

    # Zero-action policy must not crash with ZeroDivisionError.
    zero_rep = audit_physics(
        lambda obs: np.zeros(6, dtype=np.float32),
        env_id="HalfCheetah-v4",
        episodes=1,
        divides=(1, 2),
        max_steps=20,
    )
    assert np.isfinite(zero_rep.selves["policy"].by_divide[1].energy_gain_per_work_mean)


def test_audit_physics_rotated_and_hopper_walker():
    rng = np.random.default_rng(1)
    for env_id, act_dim in (("Hopper-v4", 3), ("Walker2d-v4", 6)):
        rep = audit_physics(
            lambda obs, d=act_dim: rng.uniform(-0.5, 0.5, size=d),
            env_id=env_id,
            episodes=1,
            divides=(1, 2, 4),
            ortho_seed=17,
            max_steps=50,
        )
        assert rep.rotated
        assert rep.ortho_seed == 17
        assert set(rep.selves["policy"].by_divide.keys()) == {1, 2, 4}


def test_audit_physics_legacy_v2_checkpoint_parity_and_breakdown(tmp_path: Path):
    torch.manual_seed(0)
    state_dim, action_dim, want_dim = 18, 6, 19  # HalfCheetah with pitch_sincos
    enc = td7_selves_v2.Encoder(state_dim, action_dim, zs_dim=32, hdim=32).eval()
    act = td7_selves_v2.Actor(state_dim, action_dim, want_dim, zs_dim=32, hdim=32, state_dependent=True).eval()
    crit = td7_selves_v2.TwinCritic(state_dim, action_dim, want_dim, zs_dim=32, hdim=32).eval()

    ckpt_path = tmp_path / "td7_selves_v2_dummy.cleanrl_model"
    torch.save(
        {
            "actor": act.state_dict(),
            "encoder": enc.state_dict(),
            "fixed_encoder": enc.state_dict(),
            "critic": crit.state_dict(),
            "sense_mean": torch.zeros(state_dim),
            "sense_scale": torch.ones(state_dim),
        },
        ckpt_path,
    )

    # Verify exact numerical parity with td7_selves_v2.HostPolicy on pay self.
    bundle = load_policy_bundle(ckpt_path, env_id="HalfCheetah-v4")
    assert bundle.obs_mode == "pitch_sincos"
    assert bundle.gpi_policy is not None
    assert len(bundle.niche_policies) > 0

    host = td7_selves_v2.HostPolicy(enc, act)
    host.refresh()
    raw_obs = np.linspace(-0.5, 0.5, 17, dtype=np.float32)
    expected_mu, _ = host(td7_selves_v2.sense(raw_obs)[None], np.eye(want_dim, dtype=np.float32)[:1])
    actual_mu = bundle.pay_policy(raw_obs)
    np.testing.assert_allclose(actual_mu, expected_mu[0], atol=1e-5)

    # Run physics audit with a compact subset of niches for fast CPU test execution.
    bundle.niche_policies = dict(list(bundle.niche_policies.items())[:3])
    bundle._uvfa_refine_fn = None
    report = audit_physics(bundle, env_id="HalfCheetah-v4", episodes=1, divides=(1, 2, 4), max_steps=25)
    assert set(report.selves.keys()) == {"pay", "gpi", "best_niche"}
    assert report.selves["gpi"].by_divide[1].gpi_non_pay_frac is not None
    assert len(report.niche_screening) == 3

    # Anti-cheat warning fires if legacy pitch_sincos is run on rotated obs.
    rot_report = audit_physics(
        bundle, env_id="HalfCheetah-v4", episodes=1, divides=(1,), ortho_seed=7, max_steps=10, include_best_niche=False
    )
    assert rot_report.rotated
    assert any("pitch sin/cos" in w for w in rot_report.checkpoint_info.get("warnings", []))


def test_audit_physics_selves_core_raw_and_decoupled_ensembles(tmp_path: Path):
    torch.manual_seed(1)
    state_dim, action_dim, zs_dim, hdim = 17, 6, 32, 32
    enc = td7_selves_v2.Encoder(state_dim, action_dim, zs_dim=zs_dim, hdim=hdim).eval()

    # 1) Decoupled ensemble (list of M=3 actors + M=3 critics + shared encoder + raw rotated obs).
    m = 3
    actors = [td7_selves_v2.Actor(state_dim, action_dim, want_dim=0, zs_dim=zs_dim, hdim=hdim, state_dependent=True) for _ in range(m)]
    critics = [td7_selves_v2.TwinCritic(state_dim, action_dim, want_dim=0, zs_dim=zs_dim, hdim=hdim) for _ in range(m)]
    # Fix q3 output dim to 1 (scalar Q_pay) to verify scalar decoupled critics work too.
    for c in critics:
        c.q3 = td7_selves_v2.EnsembleLinear(2, hdim, 1)

    list_ckpt = tmp_path / "selves_core_ensemble_list.cleanrl_model"
    torch.save(
        {
            "fixed_encoder": enc.state_dict(),
            "actors": [a.state_dict() for a in actors],
            "critics": [c.state_dict() for c in critics],
            "obs_mode": "raw",
            "ortho_seed": 21,
            "self_names": ["pay", "niche_a", "niche_b"],
        },
        list_ckpt,
    )
    rep_list = audit_physics(list_ckpt, env_id="HalfCheetah-v4", episodes=1, divides=(1, 4), max_steps=20)
    assert rep_list.rotated and rep_list.ortho_seed == 21
    assert rep_list.obs_mode == "raw"
    assert not rep_list.checkpoint_info.get("warnings")
    assert set(rep_list.selves.keys()) == {"pay", "gpi", "best_niche"}
    assert rep_list.selves["best_niche"].self_id in {"niche_a", "niche_b"}

    # 2) Batched 3D-weight EnsembleActor + batched 2*M TwinCritic.
    batched_actor_sd = {
        "l0.weight": torch.stack([a.l0.weight.T for a in actors], dim=0),
        "l0.bias": torch.stack([a.l0.bias.unsqueeze(0) for a in actors], dim=0),
        "l1.weight": torch.stack([a.l1.weight.T for a in actors], dim=0),
        "l1.bias": torch.stack([a.l1.bias.unsqueeze(0) for a in actors], dim=0),
        "l2.weight": torch.stack([a.l2.weight.T for a in actors], dim=0),
        "l2.bias": torch.stack([a.l2.bias.unsqueeze(0) for a in actors], dim=0),
        "l3.weight": torch.stack([a.l3.weight.T for a in actors], dim=0),
        "l3.bias": torch.stack([a.l3.bias.unsqueeze(0) for a in actors], dim=0),
        "l3_logstd.weight": torch.stack([a.l3_logstd.weight.T for a in actors], dim=0),
        "l3_logstd.bias": torch.stack([a.l3_logstd.bias.unsqueeze(0) for a in actors], dim=0),
    }
    batched_critic_sd = {
        "q0.weight": torch.cat([c.q0.weight for c in critics], dim=0),
        "q0.bias": torch.cat([c.q0.bias for c in critics], dim=0),
        "q1.weight": torch.cat([c.q1.weight for c in critics], dim=0),
        "q1.bias": torch.cat([c.q1.bias for c in critics], dim=0),
        "q2.weight": torch.cat([c.q2.weight for c in critics], dim=0),
        "q2.bias": torch.cat([c.q2.bias for c in critics], dim=0),
        "q3.weight": torch.cat([c.q3.weight for c in critics], dim=0),
        "q3.bias": torch.cat([c.q3.bias for c in critics], dim=0),
    }
    batched_ckpt = tmp_path / "selves_core_ensemble_batched.cleanrl_model"
    q_mat = make_orthogonal_matrix(17, seed=55)
    torch.save(
        {
            "fixed_encoder": enc.state_dict(),
            "actor": batched_actor_sd,
            "critic": batched_critic_sd,
            "obs_mode": "raw",
            "ortho_Q": q_mat,
            "self_names": ["pay", "explore_1", "explore_2"],
        },
        batched_ckpt,
    )
    rep_batched = audit_physics(batched_ckpt, env_id="HalfCheetah-v4", episodes=1, divides=(1, 4), max_steps=20)
    assert rep_batched.rotated and rep_batched.ortho_seed is None
    assert set(rep_batched.selves.keys()) == {"pay", "gpi", "best_niche"}
    # Both representations carry identical weights, so pay returns should match closely when given same Q.
    rep_list_same_q = audit_physics(
        list_ckpt, env_id="HalfCheetah-v4", episodes=1, divides=(1,), ortho_Q=q_mat, max_steps=20, include_best_niche=False
    )
    assert rep_batched.selves["pay"].by_divide[1].pay_mean == pytest.approx(
        rep_list_same_q.selves["pay"].by_divide[1].pay_mean, rel=1e-5, abs=1e-4
    )


# --------------------------------------------------------------------------- #
# 3. compare_runs (real existing 7 runs + synthetic multi-env matrix)
# --------------------------------------------------------------------------- #
def test_compare_runs_on_existing_td7_selves_runs():
    runs_root = Path("runs")
    existing = sorted(runs_root.glob("HalfCheetah-v4__td7_selves_*"))
    assert len(existing) >= 7, f"Expected at least 7 existing td7_selves runs, found {len(existing)}"

    report = compare_runs(("td7_selves",), runs_dirs=(runs_root,))
    by_variant = {r.variant: r for r in report.rows}
    for expected in (
        "td7_selves_v1_control",
        "td7_selves_v1_full",
        "td7_selves_v1_play",
        "td7_selves_v2_pitch_oracle",
        "td7_selves_v2_pitch_nobecome",
        "td7_selves_v2_pitch_repeat",
        "td7_selves_v3",
    ):
        assert expected in by_variant

    oracle = by_variant["td7_selves_v2_pitch_oracle"]
    assert oracle.rot_crossover_step == 400_000
    assert oracle.breakout_step == 430_000
    assert oracle.pay_rotating_step == 500_000
    assert oracle.max_joint_speed_peak is not None and oracle.max_joint_speed_peak > 100.0
    assert oracle.matched_returns[800_000].value is not None and oracle.matched_returns[800_000].value > 30_000.0
    assert oracle.matched_returns[1_000_000].value is None  # no extrapolation past 880k

    repeat = by_variant["td7_selves_v2_pitch_repeat"]
    assert repeat.rot_crossover_step == 300_000
    assert repeat.matched_returns[400_000].partial  # ended at 390k inside ±10k window

    v3 = by_variant["td7_selves_v3"]
    assert v3.interest_entropy_last is not None and v3.interest_entropy_last < 0.6
    assert v3.top_interest_last is not None and v3.top_interest_last.startswith("-9:")

    ctrl = by_variant["td7_selves_v1_control"]
    assert not ctrl.has_selves_log
    assert ctrl.matched_returns[1_000_000].value is not None

    md = report.to_markdown()
    assert "td7_selves_v2_pitch_oracle" in md
    assert "400k" in md
    parsed_json = json.loads(report.to_json())
    assert len(parsed_json["rows"]) == len(report.rows)


def test_compare_runs_multi_env_anti_overfitting_matrix(tmp_path: Path):
    def _make_run(dirname: str, returns: list[tuple[int, float]], *, ckpt_meta: dict | None = None, selves: list[dict] | None = None):
        rdir = tmp_path / dirname
        rdir.mkdir(parents=True)
        writer = SummaryWriter(str(rdir))
        for step, val in returns:
            writer.add_scalar("charts/episodic_return", val, step)
        writer.flush()
        writer.close()
        if selves:
            (rdir / "selves.jsonl").write_text("\n".join(json.dumps(r) for r in selves) + "\n")
        if ckpt_meta is not None:
            torch.save(ckpt_meta, rdir / "model.cleanrl_model")

    _make_run("HalfCheetah-v4__selves_v4__1__1000", [(200_000, 12_000), (400_000, 22_000), (410_000, 23_000)])
    # Rotated detected via checkpoint metadata (even without _rot in name!).
    _make_run(
        "HalfCheetah-v4__selves_v4_ortho_s42__1__1001",
        [(200_000, 11_500), (400_000, 20_700)],
        ckpt_meta={"obs_mode": "raw", "ortho_seed": 42},
    )
    _make_run("Hopper-v4__selves_v4__1__1002", [(200_000, 3_200), (400_000, 3_800)])
    _make_run("Walker2d-v4__selves_v4__1__1003", [(200_000, 4_500), (400_000, 5_600)])

    report = compare_runs(("selves_v4",), runs_dirs=(tmp_path,))
    buckets = list(report.by_bucket().keys())
    assert buckets == list(CANONICAL_ENV_ORDER)

    md = report.to_markdown()
    assert "Cross-Environment Anti-Overfitting Matrix" in md
    assert "Rot/Raw" in md
    assert "0.90x" in md  # 20,700 / 23,000 = 0.90x
    assert "yes(rot:42)" in md

    # Verify rotation token detection avoids false positives.
    for neg in ("td7_selves_rotating_v1", "td7_selves_prototype", "td7_selves_v2_pitch_oracle"):
        rot, _, _ = _detect_rotated(tmp_path, "HalfCheetah-v4", neg, [], set(), {})
        assert not rot, f"False positive rotation detection for {neg}"
    for pos, expected_base in (
        ("td7_selves_v4_rot", "td7_selves_v4"),
        ("td7_selves_v4_rotated", "td7_selves_v4"),
        ("td7_selves_v4_ortho_s42", "td7_selves_v4"),
    ):
        rot, _, base = _detect_rotated(tmp_path, "HalfCheetah-v4", pos, [], set(), {})
        assert rot and base == expected_base


def test_cli_subcommands_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    # verify-ortho
    rc = audit_main(["verify-ortho", "--env-id", "HalfCheetah-v4", "--seed", "7"])
    assert rc == 0
    ort_out = json.loads(capsys.readouterr().out)
    assert ort_out["ortho_error"] < 1e-12
    assert ort_out["norm_diff"] < 1e-12

    # compare with JSON and Markdown output files
    json_out = tmp_path / "cmp.json"
    md_out = tmp_path / "cmp.md"
    rc = audit_main(["compare", "td7_selves", "--json-out", str(json_out), "--md-out", str(md_out)])
    assert rc == 0
    assert json_out.is_file() and md_out.is_file()
    cmp_data = json.loads(json_out.read_text())
    assert len(cmp_data["rows"]) >= 7
    assert "td7_selves_v2_pitch_oracle" in md_out.read_text()
    capsys.readouterr()

    # physics CLI on a lightweight saved raw-obs UVFA checkpoint
    torch.manual_seed(2)
    enc = td7_selves_v2.Encoder(17, 6, zs_dim=16, hdim=16).eval()
    act = td7_selves_v2.Actor(17, 6, 3, zs_dim=16, hdim=16, state_dependent=True).eval()
    crit = td7_selves_v2.TwinCritic(17, 6, 3, zs_dim=16, hdim=16).eval()
    ckpt = tmp_path / "cli_model.cleanrl_model"
    torch.save(
        {
            "fixed_encoder": enc.state_dict(),
            "actor": act.state_dict(),
            "critic": crit.state_dict(),
            "obs_mode": "raw",
            "ortho_seed": 3,
            "wants": np.eye(3, dtype=np.float32),
            "want_names": ["pay", "niche_1", "niche_2"],
        },
        ckpt,
    )
    phys_json = tmp_path / "phys.json"
    rc = audit_main(
        [
            "physics",
            str(ckpt),
            "--env-id",
            "HalfCheetah-v4",
            "--episodes",
            "1",
            "--divides",
            "1,4",
            "--json-out",
            str(phys_json),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Physics Audit" in stdout
    phys_data = json.loads(phys_json.read_text())
    assert set(phys_data["selves"].keys()) == {"pay", "gpi", "best_niche"}
    assert phys_data["rotated"] is True
    assert phys_data["ortho_seed"] == 3


def test_selves_core_exact_integration_and_rotinv_invariance(tmp_path: Path):
    # 1) Exact matrix parity between audit_suite and selves_core.
    for seed in (0, 7, 42):
        q_audit = make_orthogonal_matrix(17, seed=seed).astype(np.float32)
        q_core = selves_core.make_orthogonal_matrix(17, seed=seed, dtype=np.float32)
        np.testing.assert_array_equal(q_audit, q_core)

    # 2) Full audit_physics on real selves_core EnsembleActor + EnsembleCritic + ObsEncoder across ALL 7 OBS_MODES.
    assert set(selves_core.OBS_MODES) == {
        "raw",
        "sincos_pitch",
        "perdim_fourier",
        "rotinv_fourier",
        "zca",
        "zca_fourier",
        "drift_fourier",
    }
    whitener = selves_core.OnlineSPDWhitener(17, device="cpu")
    torch.manual_seed(123)
    whitener.init_from_samples(torch.randn(128, 17) * torch.linspace(0.5, 4.0, 17))
    drift_det = selves_core.OnlineDriftDetector(
        17, lag_short=10, lag_long=50, t_skip=10, max_modes=2, ema_tau=0.2, lam_lo=12.0, lam_hi=20.0
    )
    t_arr = np.arange(120, dtype=np.float64)
    drift_ep = np.random.default_rng(123).standard_normal((120, 17)) * 0.2
    drift_ep[:, 1] = 0.8 * t_arr
    drift_det.update_episode(drift_ep)

    for mode in selves_core.OBS_MODES:
        torch.manual_seed(11)
        obs_snap2 = selves_core.ObsEncoder(17, mode=mode, lin_dim=16, n_fourier=16, init_seed=5).eval()
        obs_stale = selves_core.ObsEncoder(17, mode=mode, lin_dim=16, n_fourier=16, init_seed=99).eval()
        if obs_snap2.uses_zca:
            obs_snap2.sync_zca_from_(whitener)
            # Stale encoder keeps identity ZCA buffers to verify obs_snap2 takes priority.
        if obs_snap2.uses_drift:
            obs_snap2.sync_drift_from_(drift_det)
        state_dim = obs_snap2.out_dim
        k, action_dim, zs_dim, hdim, out_dim = 4, 6, 32, 32, 5
        enc = selves_core.Encoder(state_dim, action_dim, zs_dim=zs_dim, hdim=hdim).eval()
        ens_act = selves_core.EnsembleActor(k, state_dim, action_dim, want_dim=0, zs_dim=zs_dim, hdim=hdim, state_dependent=True).eval()
        ens_crit = selves_core.EnsembleCritic(k, state_dim, action_dim, out_dim, want_dim=0, zs_dim=zs_dim, hdim=hdim, num_critics=2).eval()

        ckpt = tmp_path / f"selves_core_{mode}.cleanrl_model"
        torch.save(
            {
                "obs_encoder": obs_stale.state_dict(),
                "obs_snap2": obs_snap2.state_dict(),
                "fixed_obs_encoder": obs_snap2.state_dict(),
                "obs_encoder_config": obs_snap2.config_dict(),
                "fixed_encoder": enc.state_dict(),
                "actor": ens_act.state_dict(),
                "critic": ens_crit.state_dict(),
                "obs_mode": mode,
                "self_names": ["pay", "niche_1", "niche_2", "niche_3"],
            },
            ckpt,
        )
        bundle = load_policy_bundle(ckpt, env_id="HalfCheetah-v4")
        assert bundle.metadata["loader"] == "selves_core_ensemble"
        assert bundle.metadata["obs_snap_key"] == "obs_snap2"
        assert bundle.obs_mode == mode
        assert bundle.gpi_policy is not None

        # Verify GPI action matches selves_core.evaluate_policy_side_gpi using obs_snap2 (not stale obs_encoder).
        raw_obs = np.linspace(-0.4, 0.4, 17, dtype=np.float32)
        gpi_act = bundle.gpi_policy(raw_obs)
        ref = selves_core.evaluate_policy_side_gpi(
            enc, ens_act, ens_crit, torch.from_numpy(raw_obs[None]), obs_encoder=obs_snap2
        )
        np.testing.assert_allclose(gpi_act, ref.best_action[0].numpy(), atol=1e-4)

        # Also verify ZCA / drift_fourier modes load cleanly without obs_encoder_config (shape-inferred from obs_snap2).
        if mode in ("zca", "zca_fourier", "drift_fourier"):
            no_cfg_bundle = load_policy_bundle(
                {
                    "obs_snap2": obs_snap2.state_dict(),
                    "fixed_encoder": enc.state_dict(),
                    "ensemble_actor": ens_act.state_dict(),
                    "ensemble_critic": ens_crit.state_dict(),
                },
                env_id="HalfCheetah-v4",
            )
            assert no_cfg_bundle.obs_mode == mode
            np.testing.assert_allclose(no_cfg_bundle.gpi_policy(raw_obs), ref.best_action[0].numpy(), atol=1e-4)

        rep = audit_physics(
            ckpt,
            env_id="HalfCheetah-v4",
            episodes=1,
            divides=(1, 4),
            ortho_seed=19 if mode in ("rotinv_fourier", "zca", "zca_fourier", "drift_fourier", "sincos_pitch") else None,
            max_steps=15,
        )
        assert set(rep.selves.keys()) == {"pay", "gpi", "best_niche"}
        assert rep.selves["gpi"].by_divide[1].gpi_non_pay_frac is not None
        if mode == "sincos_pitch":
            assert any("pitch sin/cos" in w for w in rep.checkpoint_info.get("warnings", []))
        else:
            assert not rep.checkpoint_info.get("warnings")

    # 3) Exact O(d) invariance check: rotating inputs by Q and ObsEncoder weights by Q^T yields identical closed-loop return!
    torch.manual_seed(99)
    obs_enc_raw = selves_core.ObsEncoder(17, mode="rotinv_fourier", lin_dim=16, n_fourier=16, init_seed=7).eval()
    obs_enc_rot = selves_core.ObsEncoder(17, mode="rotinv_fourier", lin_dim=16, n_fourier=16, init_seed=7).eval()
    obs_enc_rot.load_state_dict(obs_enc_raw.state_dict())
    q_mat = make_orthogonal_matrix(17, seed=42)
    obs_enc_rot.apply_orthogonal_transform_(torch.from_numpy(q_mat.astype(np.float32)))

    state_dim = obs_enc_raw.out_dim
    enc = selves_core.Encoder(state_dim, 6, zs_dim=16, hdim=16).eval()
    ens_act = selves_core.EnsembleActor(2, state_dim, 6, want_dim=0, zs_dim=16, hdim=16, state_dependent=True).eval()
    ens_crit = selves_core.EnsembleCritic(2, state_dim, 6, 4, want_dim=0, zs_dim=16, hdim=16).eval()

    ckpt_raw = {
        "obs_encoder": obs_enc_raw.state_dict(),
        "obs_encoder_config": obs_enc_raw.config_dict(),
        "fixed_encoder": enc.state_dict(),
        "actor": ens_act.state_dict(),
        "critic": ens_crit.state_dict(),
        "obs_mode": "rotinv_fourier",
    }
    ckpt_rot = {
        **ckpt_raw,
        "obs_encoder": obs_enc_rot.state_dict(),
        "ortho_Q": q_mat,
    }
    r_raw = audit_physics(ckpt_raw, env_id="HalfCheetah-v4", episodes=1, divides=(1,), max_steps=25, include_best_niche=False)
    r_rot = audit_physics(ckpt_rot, env_id="HalfCheetah-v4", episodes=1, divides=(1,), max_steps=25, include_best_niche=False)
    assert r_rot.selves["pay"].by_divide[1].pay_mean == pytest.approx(
        r_raw.selves["pay"].by_divide[1].pay_mean, rel=1e-4, abs=1e-3
    )
    assert r_rot.selves["gpi"].by_divide[1].pay_mean == pytest.approx(
        r_raw.selves["gpi"].by_divide[1].pay_mean, rel=1e-4, abs=1e-3
    )

    # 4) Exact td7_selves_v4_repr_check checkpoint layout (`fixed_obs_encoder`, float32 `obs_rotation`, `args.obs_rotation_seed`).
    uvfa_act = selves_core.Actor(state_dim, 6, want_dim=18, zs_dim=16, hdim=16, state_dependent=True).eval()
    uvfa_crit = selves_core.TwinCritic(state_dim, 6, out_dim=18, want_dim=18, zs_dim=16, hdim=16).eval()
    v4_ckpt = tmp_path / "v4_repr_check.cleanrl_model"
    torch.save(
        {
            "actor": uvfa_act.state_dict(),
            "fixed_encoder": enc.state_dict(),
            "critic": uvfa_crit.state_dict(),
            "fixed_obs_encoder": obs_enc_rot.state_dict(),
            "obs_encoder_config": obs_enc_rot.config_dict(),
            "obs_mode": "rotinv_fourier",
            "obs_rotation": selves_core.make_orthogonal_matrix(17, seed=42, dtype=np.float32),
            "args": {"obs_mode": "rotinv_fourier", "obs_rotation_seed": 42, "env_id": "HalfCheetah-v4"},
        },
        v4_ckpt,
    )
    v4_rep = audit_physics(v4_ckpt, env_id="HalfCheetah-v4", episodes=1, divides=(1, 4), max_steps=15, include_best_niche=False)
    assert v4_rep.rotated is True
    assert v4_rep.ortho_seed == 42
    assert v4_rep.obs_mode == "rotinv_fourier"
    assert not v4_rep.checkpoint_info.get("warnings")
    assert set(v4_rep.selves.keys()) == {"pay", "gpi"}


def test_v5_v6_v7_ensemble_checkpoints_with_self_conds_and_zca(tmp_path: Path):
    """Verify v5_repel / v6_explore_incubate / v7_adaptive checkpoint layouts & per-self conditioning."""
    torch.manual_seed(77)
    whitener = selves_core.OnlineSPDWhitener(17, device="cpu")
    whitener.init_from_samples(torch.randn(128, 17) * torch.linspace(0.5, 3.0, 17))
    obs_snap2 = selves_core.ObsEncoder(17, mode="zca_fourier", n_fourier=16, init_seed=3).eval()
    obs_snap2.sync_zca_from_(whitener)
    state_dim = obs_snap2.out_dim
    k, action_dim, want_dim, zs_dim, hdim, out_dim = 4, 6, 2, 24, 24, 3

    enc = selves_core.Encoder(state_dim, action_dim, zs_dim=zs_dim, hdim=hdim).eval()
    ens_act = selves_core.EnsembleActor(k, state_dim, action_dim, want_dim=want_dim, zs_dim=zs_dim, hdim=hdim, state_dependent=True).eval()
    ens_crit_cond = selves_core.EnsembleCritic(k, state_dim, action_dim, out_dim, want_dim=want_dim, zs_dim=zs_dim, hdim=hdim, num_critics=2).eval()
    ens_crit_uncond = selves_core.EnsembleCritic(k, state_dim, action_dim, out_dim, want_dim=0, zs_dim=zs_dim, hdim=hdim, num_critics=2).eval()

    # [1, 0] for theta=0 pay self, [cos(theta), sin(theta)] for niches.
    thetas = [0.0, np.pi / 6.0, np.pi / 3.0, np.pi / 2.0]
    eval_self_conds = torch.tensor([[np.cos(t), np.sin(t)] for t in thetas], dtype=torch.float32)

    # Case A: eval_self_conds + conditioned EnsembleCritic + obs_snap2 + zca_fourier
    ckpt_a = tmp_path / "v6_explore_incubate.cleanrl_model"
    torch.save(
        {
            "ensemble_actor": ens_act.state_dict(),
            "ensemble_critic": ens_crit_cond.state_dict(),
            "fixed_encoder": enc.state_dict(),
            "obs_snap2": obs_snap2.state_dict(),
            "obs_encoder_config": obs_snap2.config_dict(),
            "eval_self_conds": eval_self_conds,
            "obs_rotation": selves_core.make_orthogonal_matrix(17, seed=13, dtype=np.float32),
            "args": {"obs_mode": "zca_fourier", "obs_rotation_seed": 13},
            "self_names": ["pay", "theta_30", "theta_60", "theta_90"],
        },
        ckpt_a,
    )
    bundle_a = load_policy_bundle(ckpt_a, env_id="HalfCheetah-v4")
    assert bundle_a.metadata["loader"] == "selves_core_ensemble"
    assert bundle_a.metadata["obs_snap_key"] == "obs_snap2"
    assert bundle_a.metadata["want_dim"] == 2
    assert bundle_a.metadata["critic_want_dim"] == 2
    assert bundle_a.obs_mode == "zca_fourier"

    raw_obs = np.linspace(-0.3, 0.3, 17, dtype=np.float32)
    ref_a = selves_core.evaluate_policy_side_gpi(
        enc,
        ens_act,
        ens_crit_cond,
        torch.from_numpy(raw_obs[None]),
        obs_encoder=obs_snap2,
        actor_wants=selves_core.expand_self_wants(eval_self_conds, 1),
        critic_wants=selves_core.expand_self_wants(eval_self_conds, 1),
    )
    np.testing.assert_allclose(bundle_a.gpi_policy(raw_obs), ref_a.best_action[0].numpy(), atol=1e-4)

    rep_a = audit_physics(ckpt_a, env_id="HalfCheetah-v4", episodes=1, divides=(1, 4), max_steps=15)
    assert rep_a.rotated and rep_a.ortho_seed == 13
    assert rep_a.obs_mode == "zca_fourier"
    assert set(rep_a.selves.keys()) == {"pay", "gpi", "best_niche"}
    assert rep_a.selves["best_niche"].self_id in {"theta_30", "theta_60", "theta_90"}

    # Case B: actor_wants + unconditioned EnsembleCritic (want_dim=0) + zca mode
    ckpt_b = {
        "ensemble_actor": ens_act.state_dict(),
        "ensemble_critic": ens_crit_uncond.state_dict(),
        "fixed_encoder": enc.state_dict(),
        "obs_snap2": obs_snap2.state_dict(),
        "obs_encoder_config": obs_snap2.config_dict(),
        "actor_wants": eval_self_conds.numpy(),
    }
    bundle_b = load_policy_bundle(ckpt_b, env_id="HalfCheetah-v4")
    ref_b = selves_core.evaluate_policy_side_gpi(
        enc,
        ens_act,
        ens_crit_uncond,
        torch.from_numpy(raw_obs[None]),
        obs_encoder=obs_snap2,
        actor_wants=selves_core.expand_self_wants(eval_self_conds, 1),
        critic_wants=None,
    )
    np.testing.assert_allclose(bundle_b.gpi_policy(raw_obs), ref_b.best_action[0].numpy(), atol=1e-4)

    # Case C: default conditioning fallback when want_dim=2 and no wants saved in checkpoint.
    ckpt_default_cond = {
        "ensemble_actor": ens_act.state_dict(),
        "ensemble_critic": ens_crit_cond.state_dict(),
        "fixed_encoder": enc.state_dict(),
        "obs_snap2": obs_snap2.state_dict(),
        "obs_encoder_config": obs_snap2.config_dict(),
    }
    bundle_def = load_policy_bundle(ckpt_default_cond, env_id="HalfCheetah-v4")
    assert bundle_def.gpi_policy is not None
    assert bundle_def.gpi_policy(raw_obs).shape == (action_dim,)

    # Case D: O(d) equivariance/invariance check for zca_fourier under OrthogonalObsWrapper!
    obs_zca_raw = selves_core.ObsEncoder(17, mode="zca_fourier", n_fourier=16, init_seed=7).eval()
    obs_zca_raw.sync_zca_from_(whitener)
    obs_zca_rot = selves_core.ObsEncoder(17, mode="zca_fourier", n_fourier=16, init_seed=7).eval()
    obs_zca_rot.load_state_dict(obs_zca_raw.state_dict())
    q_mat = make_orthogonal_matrix(17, seed=31)
    obs_zca_rot.apply_orthogonal_transform_(torch.from_numpy(q_mat.astype(np.float32)))
    with torch.no_grad():
        x_test = torch.from_numpy(raw_obs[None])
        y_raw = obs_zca_raw(x_test)[0].numpy()
        y_rot = obs_zca_rot(torch.from_numpy((raw_obs @ q_mat.T).astype(np.float32)[None]))[0].numpy()
    np.testing.assert_allclose(y_rot[:17], q_mat @ y_raw[:17], atol=1e-4)
    np.testing.assert_allclose(y_rot[17:], y_raw[17:], atol=1e-4)
