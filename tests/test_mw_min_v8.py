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


MW, V7 = load("mw_min_v8"), load("mw_min_v7")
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


def test_defaults_write_what_v7_writes():
    args, layout, state, meta, noise, weights, data = build(perturb=True, adam_features=True)
    _, _, state7, meta7, noise7, weights7, data7 = build(V7, perturb=True, adam_features=True)
    g, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    extra = adam_extra(args, layout, state, g)
    out, _ = MW.write_population(meta, state, g, data, noise, AGENTS, extra)
    out7, _ = V7.write_population(meta7, state7, g, data7, noise7, AGENTS, extra)
    for a, b in zip(out, out7):
        for name in MW.GROUPS:
            assert torch.equal(a[name], b[name])


def test_no_memory_route_writes_only_through_the_gates():
    args, layout, state, meta, noise, weights, data = build(perturb=True, adam_features=True, memory_route=False)
    assert not hasattr(meta.flat, "delta")
    g, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    extra = adam_extra(args, layout, state, g)
    _, delta, parts = meta.flat(g, state["memory"], extra)
    assert set(parts) == {"gradient_route", "adam_direction_route"}
    torch.testing.assert_close(delta, parts["gradient_route"] + parts["adam_direction_route"])
    _, fresh = build(adam_features=True, memory_route=False)[:4:3]
    assert not fresh.flat(g, state["memory"], extra)[1].any()  # untrained: the identity write


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


def test_compiled_no_memory_route_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(exp_name="arm", num_agents=1, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=True, adam_features=True,
                   memory_route=False)
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    assert scalars["meta/meta_steps"][-1][1] == iterations - 1
    assert all(0.005 <= v <= 0.02 for _, v in scalars["write/kl"][2:])
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
    assert "write/memory_route_share" not in scalars and "write/adam_direction_route_share" in scalars
