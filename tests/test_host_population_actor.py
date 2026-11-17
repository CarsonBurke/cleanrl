"""Fused per-env-weights actor: FP32 parity with meta_writer_v3's NumPy mirror and device forward."""

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from cleanrl.shared import host_population_actor as hpa
from cleanrl.shared.host_population_actor import (
    FusedPopulationActor, NumpyPopulationActor, make_population_actor,
)
from cleanrl.shared.runtime import configure_runtime

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "meta_writer_v3_population", ROOT / "cleanrl/meta_writer/ppo_continuous_action_meta_writer_v3.py")
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)

# Measured on the 9900X (see test output with -s): fused vs v3 NumPy and vs CUDA FP32
# agree to ~1e-6 relative of the logit scale. Bounds leave ~10x headroom.
REL_TOL = 2e-5


def sampled_weights(obs_dim, act_dim, num_agents, envs_per_agent, sigma, seed):
    """Per-env weights exactly as meta_writer_v3 draws them: unit rows, antithetic tangent noise."""
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(seed)
    layout = MW.Layout(obs_dim, 2 * act_dim, max(1, round(2.0 * (MW.WIDTH + 1) / 3.0)))
    args = MW.Args(num_agents=num_agents, num_envs=envs_per_agent, noise_init=sigma)
    state = MW.initial_state(layout, args, "cuda")
    # Move the means off their init and give the scalars spread, so every block is exercised.
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for name in ("narrow", "wide"):
        state[name] = torch.nn.functional.normalize(
            state[name] + 0.3 * torch.randn(state[name].shape, device="cuda", generator=generator), dim=-1)
    state["scalars"] = 0.5 * torch.randn(state["scalars"].shape, device="cuda", generator=generator)
    meta = MW.MetaWriter(layout, args, torch.zeros(act_dim, device="cuda")).cuda()
    with torch.no_grad():
        weights = meta.sample(state, meta.draw_noise(num_agents, generator))
    return layout, {key: value.contiguous() for key, value in weights.items()}


def device_logits(weights, obs):
    with torch.no_grad():
        return MW.actor_forward(weights, torch.as_tensor(obs, device="cuda")[:, None, :])["y"][:, 0].cpu().numpy()


def v3_logits(layout, weights, obs):
    actor = MW.HostPopulationActor(layout, len(obs))
    actor.load(weights)
    return actor(obs)


def relative_error(actual, expected):
    scale = max(1.0, float(np.abs(expected).max()))
    return float(np.abs(actual.astype(np.float64) - expected).max()) / scale


@pytest.mark.parametrize("obs_dim,act_dim", [(17, 6), (11, 3)])
def test_fused_matches_v3_numpy_and_device_forward(obs_dim, act_dim):
    layout, weights = sampled_weights(obs_dim, act_dim, num_agents=4, envs_per_agent=16, sigma=0.3, seed=3)
    n = 64
    actor = make_population_actor(n, obs_dim, layout.logits, layout.hidden, layout.width)
    assert actor.fused and actor.fallback_reason is None
    actor.load(weights)
    rng = np.random.default_rng(0)
    for scale in (0.0, 1e-3, 1.0, 3.0, 10.0, 1e3, 1e6):
        obs = (scale * rng.standard_normal((n, obs_dim))).astype(np.float32)
        fused = actor(obs).copy()
        reference = v3_logits(layout, weights, obs)
        device = device_logits(weights, obs)
        abs_numpy = float(np.abs(fused - reference).max())
        rel_numpy, rel_device = relative_error(fused, reference), relative_error(fused, device)
        print(f"obs_dim={obs_dim} scale={scale:g}: max|y|={np.abs(reference).max():.3f} "
              f"vs numpy abs={abs_numpy:.2e} rel={rel_numpy:.2e}; vs device rel={rel_device:.2e}; "
              f"numpy vs device rel={relative_error(reference, device):.2e}")
        assert np.isfinite(fused).all()
        assert rel_numpy < REL_TOL
        # At 1e6-scale inputs the pre-activation sums are ill-conditioned and the CUDA forward
        # parts from both host paths alike; the fused actor must never be farther than v3's mirror.
        assert rel_device < max(REL_TOL, 2.0 * relative_error(reference, device))


def test_zero_observation_reduces_to_gain_times_bias():
    """Every norm hits its 1e-12 clamp: h = b = d = 0, so y = gain * bias exactly."""
    layout, weights = sampled_weights(17, 6, 1, 8, 0.3, seed=4)
    actor = FusedPopulationActor(8, 17, layout.logits, layout.hidden, layout.width)
    actor.load(weights)
    logits = actor(np.zeros((8, 17), dtype=np.float32))
    expected = (weights["log_gain"].exp() * weights["bias"]).cpu().numpy()
    np.testing.assert_allclose(logits, expected, rtol=1e-6, atol=0)


def test_env_index_mapping_rows_permutations_and_antithetic_pairs():
    layout, weights = sampled_weights(17, 6, num_agents=4, envs_per_agent=16, sigma=0.5, seed=5)
    n = 64
    actor = FusedPopulationActor(n, 17, layout.logits, layout.hidden, layout.width)
    actor.load(weights)
    rng = np.random.default_rng(1)
    obs = rng.standard_normal((n, 17)).astype(np.float32)
    full = actor(obs).copy()

    # One observation through every env: rows differ, and row e is env e's own actor alone.
    shared = np.repeat(obs[:1], n, axis=0)
    per_env = actor(shared).copy()
    assert len(np.unique(per_env.round(4), axis=0)) == n
    for e in (0, 1, 7, 8, 15, 16, 31, 32, 47, 63):
        single = {key: value[e:e + 1] for key, value in weights.items()}
        np.testing.assert_allclose(per_env[e], device_logits(single, shared[:1])[0], rtol=0, atol=2e-5)
    # Antithetic partners (k, k + E/2 inside an agent) run mirrored noise: not the same actor.
    assert not np.allclose(per_env[:8], per_env[8:16])

    # Permuting envs (weights and observations together) permutes the logits.
    order = rng.permutation(n)
    permuted = FusedPopulationActor(n, 17, layout.logits, layout.hidden, layout.width)
    permuted.load({key: value[order] for key, value in weights.items()})
    np.testing.assert_array_equal(permuted(np.ascontiguousarray(obs[order])), full[order])

    # Row groups evaluate their own envs and leave the other rows' buffer untouched.
    halves = FusedPopulationActor(n, 17, layout.logits, layout.hidden, layout.width)
    halves.load(weights)
    first = halves.forward_rows(np.ascontiguousarray(obs[:32]), 0).copy()
    second = halves.forward_rows(np.ascontiguousarray(obs[32:]), 32)
    np.testing.assert_array_equal(np.concatenate([first, second]), full)
    np.testing.assert_array_equal(halves.forward_rows(np.ascontiguousarray(obs[40:41]), 40), full[40:41])
    np.testing.assert_array_equal(halves(obs), full)

    numpy_actor = NumpyPopulationActor(n)
    numpy_actor.load(weights)
    np.testing.assert_array_equal(numpy_actor.forward_rows(obs[32:], 32), v3_logits(layout, weights, obs)[32:])


def test_reload_replaces_every_weight():
    layout, before = sampled_weights(17, 6, 1, 16, 0.3, seed=6)
    _, after = sampled_weights(17, 6, 1, 16, 0.3, seed=7)
    actor = FusedPopulationActor(16, 17, layout.logits, layout.hidden, layout.width)
    obs = np.random.default_rng(2).standard_normal((16, 17)).astype(np.float32)
    actor.load(before)
    actor.load(after)
    assert relative_error(actor(obs), device_logits(after, obs)) < REL_TOL


def test_validation_errors():
    layout, weights = sampled_weights(17, 6, 1, 8, 0.3, seed=8)
    actor = FusedPopulationActor(8, 17, layout.logits, layout.hidden, layout.width)
    with pytest.raises(RuntimeError, match="load"):
        actor(np.zeros((8, 17), dtype=np.float32))
    with pytest.raises(ValueError, match="first_gate"):
        FusedPopulationActor(4, 17, layout.logits, layout.hidden, layout.width).load(weights)
    actor.load(weights)
    with pytest.raises(ValueError, match="float32"):
        actor(np.zeros((8, 17), dtype=np.float64))
    with pytest.raises(ValueError, match="rows"):
        actor(np.zeros((7, 17), dtype=np.float32))
    with pytest.raises(ValueError, match="outside"):
        actor.forward_rows(np.zeros((4, 17), dtype=np.float32), 6)


def test_fallback_warns_with_reason(monkeypatch):
    def broken():
        raise RuntimeError("Unable to build the host graph kernel: no compiler")

    monkeypatch.setattr(hpa, "_population_kernels", broken)
    with pytest.warns(RuntimeWarning, match="no compiler"):
        actor = make_population_actor(8, 17, 12, 43, 64)
    assert not actor.fused and "no compiler" in actor.fallback_reason
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = make_population_actor(8, 17, 12, 43, 64, fused=False)
    assert not quiet.fused and quiet.fallback_reason is None
    with pytest.warns(RuntimeWarning, match="width"):
        assert not make_population_actor(8, 17, 12, 43, 60).fused


@pytest.mark.parametrize("hidden,width,logits", [(20, 32, 6), (43, 64, 20), (70, 128, 4)])
def test_portable_kernel_path_matches_numpy_for_other_shapes(hidden, width, logits):
    """Shapes off meta_writer's (43, 64, <=16) take the kernel's portable sweep, not the vector one."""
    n, obs_dim = 12, 9
    g = torch.Generator().manual_seed(hidden)

    def rows(*shape):
        return torch.nn.functional.normalize(torch.randn(*shape, generator=g), dim=-1)

    weights = {"first_gate": rows(n, hidden, obs_dim), "first_up": rows(n, hidden, obs_dim),
               "first_down": rows(n, hidden, width), "second_gate": rows(n, hidden, width),
               "second_up": rows(n, hidden, width), "second_down": rows(n, hidden, width),
               "head": rows(n, logits, width), "log_gain": 0.3 * torch.randn(n, logits, generator=g),
               "bias": torch.randn(n, logits, generator=g)}
    fused, reference = FusedPopulationActor(n, obs_dim, logits, hidden, width), NumpyPopulationActor(n)
    fused.load(weights)
    reference.load(weights)
    obs = (3.0 * np.random.default_rng(3).standard_normal((n, obs_dim))).astype(np.float32)
    assert relative_error(fused(obs), reference(obs)) < REL_TOL
