import importlib.util
import math
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(stem):
    spec = importlib.util.spec_from_file_location(stem, ROOT / f"cleanrl/meta_writer/ppo_continuous_action_{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MW, V4 = load("mw_explore_v5"), load("mw_explore_v4")
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64
NOISES = ("tangent_gaussian", "power_spherical")
E2E = dict(num_agents=2, num_envs=4, num_steps=256, env_threads=2, compile=False, checkpoint_interval=4,
           diagnostic_interval=3, critic_epochs=2)


def build(module=MW, **overrides):
    torch.manual_seed(0)
    args = module.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, **overrides)
    layout = module.Layout(OBS, 2 * ACT, 43)
    state = module.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = module.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    return args, layout, state, meta, torch.Generator(device="cuda").manual_seed(0)


def observations(seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(AGENTS * ENVS, STEPS, OBS, device="cuda", generator=gen)


def spread_kl(meta, state, eps, obs):
    alpha, beta = meta.concentrations(meta.actor(meta.sample(state, eps), obs)["y"])
    return MW.agent_noise_kl(meta, alpha, beta, state, obs)


@pytest.mark.parametrize("noise", NOISES)
def test_unit_spread_and_no_spread_reproduce_v4(noise):
    *_, state, meta, gen = build(noise=noise)
    *_, state4, meta4, gen4 = build(V4, noise=noise)
    meta4.load_state_dict(meta.state_dict())
    eps, eps4 = meta.draw_noise(state, gen), meta4.draw_noise(state4, gen4)
    unit = dict(eps, spread=torch.ones(AGENTS, device="cuda"))
    for mine in (eps, unit):
        for name, value in meta.sample(state, mine).items():
            torch.testing.assert_close(value, meta4.sample(state4, eps4)[name], rtol=0, atol=0)
        torch.testing.assert_close(meta.noise_features(state, mine), meta4.noise_features(state4, eps4),
                                   rtol=0, atol=0)


@pytest.mark.parametrize("noise", NOISES)
def test_spread_scales_the_perturbation_not_the_features(noise):
    *_, state, meta, gen = build(noise=noise)
    eps = meta.draw_noise(state, gen, spread=torch.ones(AGENTS, device="cuda"))
    scaled = dict(eps, spread=torch.tensor([0.5, 3.0], device="cuda"))
    for name in ("narrow", "wide"):
        ratio = MW.length(meta.displacement(state, scaled, name)) / MW.length(meta.displacement(state, eps, name))
        torch.testing.assert_close(ratio, torch.tensor([0.5, 3.0], device="cuda").view(-1, 1, 1).expand_as(ratio),
                                   rtol=1e-5, atol=0)
    # Zero spread is the mean actor: every isotropic perturbation, scalars included, goes through lambda.
    mean = meta.sample(state, dict(eps, spread=torch.zeros(AGENTS, device="cuda")))
    for name, value in MW.mean_weights(meta.layout, state, ENVS).items():
        torch.testing.assert_close(mean[name], value, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(meta.noise_features(state, scaled), meta.noise_features(state, eps), rtol=1e-5,
                               atol=1e-6)


def test_noise_kl_is_quadratic_in_the_spread_and_recalibration_hits_the_target():
    *_, state, meta, gen = build(noise="power_spherical", noise_init=0.02)
    obs = observations()
    eps = meta.draw_noise(state, gen, spread=torch.ones(AGENTS, device="cuda"))
    base = spread_kl(meta, state, eps, obs)
    doubled = spread_kl(meta, state, dict(eps, spread=torch.full((AGENTS,), 2.0, device="cuda")), obs)
    assert (base > 0).all()
    torch.testing.assert_close(doubled / base, torch.full_like(base, 4.0), rtol=0.05, atol=0)
    target = 10.0 * base.mean()
    spread = MW.recalibrate_spread(eps["spread"], base, target)
    hit = spread_kl(meta, state, dict(eps, spread=spread), obs)
    torch.testing.assert_close(hit, torch.full_like(hit, float(target)), rtol=0.1, atol=0)
    clamped = MW.recalibrate_spread(torch.ones(2, device="cuda"), torch.tensor([1e-12, 1e3], device="cuda"), 1.0)
    torch.testing.assert_close(clamped, torch.tensor([MW.SPREAD_RANGE, 1.0 / MW.SPREAD_RANGE], device="cuda"))


def test_spread_is_stored_noise_so_writes_recompute_exactly():
    *_, state, meta, gen = build(noise="power_spherical")
    spread = torch.tensor([0.3, 4.0], device="cuda")
    eps = meta.draw_noise(state, gen, spread=spread)
    spread.fill_(1.0)  # the stored copy must not alias the running multiplier
    assert eps["spread"].tolist() == pytest.approx([0.3, 4.0])
    for k in range(AGENTS):
        rows = MW.agent_rows(eps, k)
        assert rows["spread"].shape == (1,)
        alone = meta.sample(MW.agent_rows(state, k), rows)
        together = meta.sample(state, eps)
        for name, value in alone.items():
            torch.testing.assert_close(value, together[name][k * ENVS:(k + 1) * ENVS], rtol=0, atol=0)


def test_calibrated_meta_training_recomputes_exactly_and_holds_the_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    args = MW.Args(exp_name="s", noise="power_spherical", noise_kl_target=0.005, lifetime_steps=8 * 4 * 256,
                   total_timesteps=12 * 4 * 256, **E2E)
    run = Path(MW.main(args))
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    scalars = {tag: [e.value for e in events.Scalars(tag)] for tag in events.Tags()["scalars"]}
    assert all(math.isfinite(v) for values in scalars.values() for v in values)
    assert max(scalars["meta/recompute_logp_error_max"]) < 1e-3 and max(scalars["meta/recompute_rejected"]) == 0
    assert scalars["explore/spread_log"] and scalars["explore/agent_noise_kl"]
    assert max(abs(v) for v in scalars["explore/spread_log"]) > 0.1  # the multiplier left 1
    assert all(abs(v) <= math.log(MW.SPREAD_RANGE) + 1e-4 for v in scalars["explore/spread_log"])
