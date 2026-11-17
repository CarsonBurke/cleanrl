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


MW, V4 = load("mw_min_v5"), load("mw_min_v4")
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


def test_defaults_write_what_v4_writes():
    _, _, state, meta, noise, weights, data = build(perturb=True)
    _, _, state4, meta4, noise4, weights4, data4 = build(V4, perturb=True)
    g, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    out, aux = MW.write_population(meta, state, g, data, noise, AGENTS)
    out4, aux4 = V4.write_population(meta4, state4, g, data4, noise4, AGENTS)
    for a, b in zip(out, out4):
        for name in MW.GROUPS:
            assert torch.equal(a[name], b[name])


def test_adam_writer_starts_as_the_identity_and_gates_the_adam_direction():
    args, layout, state, meta, noise, weights, data = build(adam_features=True)
    g, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    extra = adam_extra(args, layout, state, g)
    for value in extra.values():
        torch.testing.assert_close(value.square().mean(1), torch.ones(AGENTS, device="cuda"))
    torch.testing.assert_close(extra["adam_direction"], MW.unit_rms(g.sign()), rtol=0, atol=1e-3)  # step 1
    memory, delta, parts = meta.flat(g, state["memory"], extra)
    assert not delta.any() and set(parts) == {"memory_route", "gradient_route", "adam_direction_route"}
    assert not hasattr(meta.flat, "adam_m_gate") and hasattr(meta.flat, "adam_v_in")
    with torch.no_grad():
        meta.flat.adam_direction_gate.bias.fill_(1.0)
    _, delta, _ = meta.flat(g, state["memory"], extra)
    torch.testing.assert_close(delta, extra["adam_direction"])
    out, aux = MW.write_population(meta, state, g, data, noise, AGENTS, extra)
    assert ((aux["written_kl"] / 0.01 - 1).abs() < 0.1).all()


def test_adam_features_are_data_and_the_kept_graph_is_exact():
    args, layout, state, meta, noise, weights, data = build(perturb=True, adam_features=True)
    g, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    extra = adam_extra(args, layout, state, g)
    assert not any(v.requires_grad for v in extra.values())
    graphs, _ = MW.write_population(meta, state, g, data, noise, AGENTS, extra)
    params = dict(meta.named_parameters())
    mean, count, *_ = MW.meta_gradient(meta, params, graphs, noise, data)
    assert count.item() == AGENTS and mean.isfinite().all()
    grads = dict(zip(params, mean.split([p.numel() for p in params.values()])))
    assert grads["flat.adam_direction_gate.weight"].abs().sum() > 0 and grads["flat.adam_v_in.weight"].abs().sum() > 0


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


@pytest.mark.parametrize("unroll", [1, 2])
def test_compiled_adam_features_end_to_end(tmp_path, monkeypatch, unroll):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(exp_name="arm", num_agents=1, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=True, adam_features=True, unroll=unroll)
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    assert scalars["meta/meta_steps"][-1][1] == iterations - 1
    assert all(0.005 <= v <= 0.02 for _, v in scalars["write/kl"][2:])
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
    assert "write/adam_direction_route_share" in scalars and "write/adam_direction_gradient_cosine" in scalars
