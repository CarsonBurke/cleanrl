import importlib.util
import math
from pathlib import Path

import pytest
import torch
from torch.func import functional_call

ROOT = Path(__file__).resolve().parents[1]


def load(stem):
    spec = importlib.util.spec_from_file_location(stem, ROOT / f"cleanrl/meta_writer/ppo_continuous_action_{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MW, V1 = load("mw_explore_v2"), load("mw_explore_v1")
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


def moved(state, angle=0.02, seed=1):
    """`state` with every sphere row rotated by `angle` along a random tangent and the scalars shifted."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    out = dict(state)
    for name in ("narrow", "wide"):
        v = MW.tangent(state[name], torch.randn(state[name].shape, device="cuda", generator=gen))
        out[name] = MW.expmap(state[name], angle * torch.nn.functional.normalize(v, dim=-1))
    out["scalars"] = state["scalars"] + 0.01 * torch.randn(state["scalars"].shape, device="cuda", generator=gen)
    return out


def rollout(seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    n = AGENTS * ENVS
    done = rng.random((STEPS, n)) < 0.02
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    return {"obs": randn(n, STEPS, OBS), "native": torch.rand(n, STEPS, ACT, device="cuda", generator=gen) * 0.98 + 0.01,
            "reward": randn(n, STEPS), "rtg": randn(n, STEPS), "adv": randn(n, STEPS),
            "start": torch.zeros(n, STEPS, device="cuda"), "end": torch.as_tensor(done.T, device="cuda").float(),
            "age": torch.rand(n, STEPS, device="cuda", generator=gen),
            "remaining": torch.rand(n, STEPS, device="cuda", generator=gen),
            "lifetime_age": torch.tensor((0.25, 0.6), device="cuda"), "segments": MW.packed_segments(done, "cuda"),
            "agent_segments": [MW.packed_segments(done[:, k * ENVS:(k + 1) * ENVS], "cuda") for k in range(AGENTS)],
            "outer_adv": randn(n, STEPS)}


@pytest.mark.parametrize("noise", NOISES)
def test_without_a_guide_noise_and_samples_are_v1s(noise):
    *_, state, meta, gen = build(noise=noise)
    *_, state1, meta1, gen1 = build(V1, noise=noise)
    eps, eps1 = meta.draw_noise(state, gen), meta1.draw_noise(state1, gen1)
    for key in eps1:
        torch.testing.assert_close(eps[key], eps1[key], rtol=0, atol=0)
    a, b = meta.sample(state, eps), meta1.sample(state1, eps1)
    for key in b:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    torch.testing.assert_close(meta.noise_features(state, eps), meta1.noise_features(state1, eps1), rtol=0, atol=0)


def test_logmap_inverts_expmap():
    *_, state, _, _ = build()
    new = moved(state)
    for name in ("narrow", "wide"):
        torch.testing.assert_close(MW.expmap(state[name], MW.logmap(state[name], new[name])), new[name],
                                   rtol=0, atol=1e-6)
        torch.testing.assert_close(MW.length(MW.logmap(state[name], new[name])),
                                   torch.full(state[name].shape[:2], 0.02, device="cuda"), rtol=1e-4, atol=0)


@pytest.mark.parametrize("noise", NOISES)
def test_a_unit_probe_replays_the_last_write(noise):
    """Without the isotropic draw, a probe coefficient of +1 runs the written mean."""
    *_, state, meta, gen = build(noise=noise)
    new = moved(state)
    guide = MW.write_guide(state, new, 1.0)
    eps = meta.draw_noise(new, gen, guide)
    assert torch.equal(eps["guide_s"][:, :ENVS // 2], -eps["guide_s"][:, ENVS // 2:])
    eps["guide_s"] = torch.ones_like(eps["guide_s"])
    for name in MW.GROUPS:  # a zero direction has a zero tangent displacement under either law
        eps[name] = torch.zeros_like(eps[name])
    sampled = meta.sample(state, eps)  # the probe from the previous mean along the write lands on the new mean
    target = MW.mean_weights(meta.layout, new, ENVS)
    for key in ("first_gate", "head", "second_down", "bias"):
        torch.testing.assert_close(sampled[key], target[key], rtol=0, atol=2e-5, msg=key)


@pytest.mark.parametrize("noise", NOISES)
def test_guided_noise_stays_antithetic_and_features_carry_the_probe(noise):
    *_, state, meta, gen = build(noise=noise)
    guide = MW.write_guide(state, moved(state), 1.0)
    eps = meta.draw_noise(state, gen, guide)
    for name in ("narrow", "wide"):
        d = meta.displacement(state, eps, name)
        torch.testing.assert_close(d[:, :ENVS // 2], -d[:, ENVS // 2:], rtol=0, atol=1e-7)
    plain = {k: v for k, v in eps.items() if not k.endswith("guide") and k != "guide_s"}
    delta = meta.noise_features(state, eps) - meta.noise_features(state, plain)
    assert delta.abs().amax() > 1.0  # a 0.02-rad probe is ~ the 0.01-rad noise's scale in standardized units


@pytest.mark.parametrize("noise", NOISES)
def test_guided_writes_recompute_exactly(noise):
    *_, state, meta, gen = build(noise=noise, guide_scale=1.0)
    with torch.no_grad():
        for layer in (meta.flat.delta, meta.flat.exploration):
            layer.weight.copy_(2e-3 * torch.randn(layer.weight.shape, device="cuda", generator=gen))
    guide, history = {k: torch.zeros_like(state[k]) for k in MW.GROUPS}, []
    for seed in range(3):
        eps = meta.draw_noise(state, gen, guide)
        rule = {name: p.detach().clone() for name, p in meta.named_parameters()}
        with torch.no_grad():
            new, _ = meta.step(state, meta.sample(state, eps), rollout(seed), eps)
            for p in meta.parameters():
                p.add_(2e-3 * torch.randn_like(p))
        history.append((state, eps, rollout(seed), rule))
        guide, state = MW.write_guide(state, new, 1.0), new
    assert eps["guide_s"].abs().sum() > 0 and guide["wide"].abs().sum() > 0
    leaves = [{n: v.detach().requires_grad_() for n, v in entry[3].items()} for entry in history]
    replay = history[0][0]
    for (_, eps, d, _), leaf in zip(history, leaves):
        replay = functional_call(meta, leaf, (replay, meta.sample(replay, eps), d, eps))[0]
    for name in state:
        torch.testing.assert_close(replay[name], state[name], rtol=1e-4, atol=1e-6, msg=name)


def test_exploration_spread_is_zero_without_noise_and_symmetric_pairs():
    *_, state, meta, gen = build(noise_init=1e-7)
    eps = meta.draw_noise(state, gen)
    weights, data = meta.sample(state, eps), rollout()
    alpha, beta, _ = meta.policy(meta.actor(weights, data["obs"]), data["native"])
    noise_kl, pair_kl = MW.exploration_spread(meta, weights, alpha, beta, state, data["obs"])
    assert noise_kl < 1e-6 and pair_kl < 1e-6
    *_, state, meta, gen = build(noise_init=0.3)
    eps = meta.draw_noise(state, gen)
    weights = meta.sample(state, eps)
    alpha, beta, _ = meta.policy(meta.actor(weights, data["obs"]), data["native"])
    noise_kl, pair_kl = MW.exploration_spread(meta, weights, alpha, beta, state, data["obs"])
    assert 0 < noise_kl < pair_kl  # the mirror sits twice as far from the env as the mean does


@pytest.mark.parametrize("noise", NOISES)
def test_guided_meta_training_runs_and_recomputes_exactly(tmp_path, monkeypatch, noise):
    monkeypatch.chdir(tmp_path)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    args = MW.Args(exp_name="g", noise=noise, guide_scale=1.0, lifetime_steps=8 * 4 * 256,
                   total_timesteps=12 * 4 * 256, **E2E)
    run = Path(MW.main(args))
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    scalars = {tag: [e.value for e in events.Scalars(tag)] for tag in events.Tags()["scalars"]}
    assert all(math.isfinite(v) for values in scalars.values() for v in values)
    assert scalars["explore/noise_kl"] and min(scalars["explore/pair_kl"]) > 0
    assert max(scalars["meta/recompute_logp_error_max"]) < 1e-3 and max(scalars["meta/recompute_rejected"]) == 0


@pytest.mark.parametrize("noise", NOISES)
def test_meta_gradient_differentiates_the_probe_through_the_write_that_made_it(noise, monkeypatch):
    import numpy as np
    *_, state, meta, gen = build(noise=noise, guide_scale=1.0)
    with torch.no_grad():
        for layer in (meta.flat.delta, meta.flat.exploration):
            layer.weight.copy_(2e-3 * torch.randn(layer.weight.shape, device="cuda", generator=gen))
    guide, entries = {k: torch.zeros_like(state[k]) for k in MW.GROUPS}, []
    for seed in range(2):
        eps = meta.draw_noise(state, gen, guide)
        with torch.no_grad():
            new, _ = meta.step(state, meta.sample(state, eps), rollout(seed), eps)
        entries.append(MW.Write(state, eps, rollout(seed), {n: p.detach().clone() for n, p in meta.named_parameters()},
                                np.ones(AGENTS, dtype=bool)))
        guide, state = MW.write_guide(state, new, 1.0), new
    noise_now, now = meta.draw_noise(state, gen, guide), rollout(2)
    with torch.no_grad():
        now["exec_logp"] = meta.logp(meta.sample(state, noise_now), now)
    loss, error, flat = MW.agent_meta_gradient(meta, entries, 0, noise_now, now, ENVS)
    # Batched execution vs the per-agent recompute: bf16 reader kernels round differently (v13 allows tol / 5).
    assert error < MW.Args().recompute_tolerance / 5  # the rebuilt probes are the executed ones
    monkeypatch.setattr(MW, "with_guide", lambda noise, guide: noise)  # the probes held fixed instead
    loss_fixed, error_fixed, flat_fixed = MW.agent_meta_gradient(meta, entries, 0, noise_now, now, ENVS)
    torch.testing.assert_close(loss, loss_fixed, rtol=1e-3, atol=1e-6)  # same value up to recompute rounding
    assert error_fixed < MW.Args().recompute_tolerance / 5
    assert torch.cosine_similarity(flat, flat_fixed, dim=0) < 0.9999 and (flat - flat_fixed).norm() > 1e-3 * flat.norm()
