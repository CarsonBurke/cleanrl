import importlib.util
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"cleanrl/meta_writer/ppo_continuous_action_{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MW, V8 = load("mw_min_v9"), load("mw_min_v8")
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64


def build(module=MW, perturb=False, **overrides):
    torch.manual_seed(0)
    args = module.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, writer_dim=64, **overrides)
    layout = module.Layout(OBS, 2 * ACT, 43)
    state = module.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = module.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    gen = torch.Generator(device="cuda").manual_seed(0)
    if perturb:
        with torch.no_grad():
            for p in meta.flat.parameters():
                p.add_(1e-2 * torch.randn(p.shape, device="cuda", generator=gen))
    noise = meta.draw_noise(AGENTS, gen)
    with torch.no_grad():
        weights = meta.sample(state, noise)
    n = AGENTS * ENVS
    data = {"obs": torch.randn(n, STEPS, OBS, device="cuda", generator=gen),
            "native": torch.rand(n, STEPS, ACT, device="cuda", generator=gen) * 0.98 + 0.01,
            "outer_adv": torch.randn(n, STEPS, device="cuda", generator=gen)}
    with torch.no_grad():
        alpha, beta, logp = meta.policy(meta.actor(weights, data["obs"]), data["native"])
    data.update(alpha=alpha, beta=beta, exec_logp=logp.sum(-1))
    return args, layout, state, meta, noise, weights, data


def adam_extra(args, layout, state, g):
    hand = MW.HandRule(MW.dataclasses.replace(args, write_rule="adam"), (AGENTS, layout.weights), "cuda")
    d = hand.direction(layout, state, g)
    return {"adam_m": MW.unit_rms(hand.m_hat), "adam_v": MW.unit_rms(hand.v_hat), "adam_direction": MW.unit_rms(d)}


def test_defaults_write_what_v8_writes():
    args, layout, state, meta, noise, weights, data = build(perturb=True, adam_features=True)
    _, _, state8, meta8, noise8, weights8, data8 = build(V8, perturb=True, adam_features=True)
    g, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    extra = adam_extra(args, layout, state, g)
    out, _ = MW.write_population(meta, state, g, data, noise, AGENTS, extra)
    out8, _ = V8.write_population(meta8, state8, g, data8, noise8, AGENTS, extra)
    for a, b in zip(out, out8):
        for name in MW.GROUPS:
            assert torch.equal(a[name], b[name])


def test_weight_kinds_follow_the_layout():
    layout = MW.Layout(OBS, 2 * ACT, 43)
    kinds = MW.weight_kinds(layout)
    assert kinds.numel() == layout.weights
    groups = layout.unflatten(kinds[None].float())
    unpacked = layout.unpack(groups["narrow"], groups["wide"], groups["scalars"])
    for k, key in enumerate(("first_gate", "first_up", "first_down", "second_gate", "second_up", "second_down",
                             "head", "log_gain", "bias")):
        assert (unpacked[key] == k).all(), key


def test_pointwise_rule_starts_at_zero_is_shared_and_equivariant():
    args, layout, state, meta, noise, weights, data = build(adam_features=True, pointwise=True)
    g, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    extra = adam_extra(args, layout, state, g)
    out, aux = MW.write_population(meta, state, g, data, noise, AGENTS, extra)
    rule = meta.flat.pointwise
    assert sum(p.numel() for p in rule.parameters()) < 100_000
    with torch.no_grad():
        for p in rule.parameters():
            p.normal_(0, 0.3)
    feats = torch.randn(AGENTS, layout.weights, len(MW.POINTWISE_FEATURES), device="cuda")
    memory = torch.randn(AGENTS, 64, device="cuda")
    base = rule(feats, memory)
    i, j = 0, int((rule.kinds == 0).sum()) - 1  # two first_gate weights
    swapped = feats.clone()
    swapped[:, [i, j]] = feats[:, [j, i]]
    moved = rule(swapped, memory)
    torch.testing.assert_close(moved[:, [i, j]], base[:, [j, i]])
    torch.testing.assert_close(moved[:, 1:j], base[:, 1:j])


def test_untrained_pointwise_writer_is_the_identity():
    args, layout, state, meta, noise, weights, data = build(adam_features=True, pointwise=True)
    g, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    extra = adam_extra(args, layout, state, g)
    extra["weight_value"] = layout.flatten({n: state[n] for n in MW.GROUPS}) * meta.value_scale
    torch.testing.assert_close(extra["weight_value"][:, :layout.sizes[0]].square().mean(1),
                               torch.ones(AGENTS, device="cuda"))
    _, delta, parts = meta.flat(g, state["memory"], extra)
    assert "pointwise_route" in parts and not delta.any()


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


def test_compiled_pointwise_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(exp_name="arm", num_agents=1, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=True, adam_features=True, pointwise=True)
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    assert scalars["meta/meta_steps"][-1][1] == iterations - 1
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
    assert scalars["write/pointwise_route_share"][-1][1] > 0
    assert scalars["meta/grad_norm_pointwise"][-1][1] > 0
