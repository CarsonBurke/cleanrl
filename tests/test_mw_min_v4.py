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


MW = load("mw_min_v4")
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64


def build(**overrides):
    torch.manual_seed(0)
    args = MW.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, writer_dim=64, **overrides)
    layout = MW.Layout(OBS, 2 * ACT, 43)
    state = MW.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = MW.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    gen = torch.Generator(device="cuda").manual_seed(0)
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


def tangent_residual(layout, state, flat):
    groups = layout.unflatten(flat)
    return max((state[n] * groups[n]).sum(-1).abs().max().item() for n in ("narrow", "wide"))


def test_transport_is_the_tangent_projection_at_the_current_rows():
    _, layout, state, *_ = build()
    x = torch.randn(AGENTS, layout.weights, device="cuda")
    moved = MW.transport(layout, state, x)
    assert tangent_residual(layout, state, moved) < 1e-5
    torch.testing.assert_close(MW.transport(layout, state, moved), moved, rtol=0, atol=1e-6)
    scalars = layout.sizes[-1]
    assert torch.equal(moved[:, -scalars:], x[:, -scalars:])  # the scalars pass through


def test_momentum_is_nesterov_heavy_ball_on_transported_buffers():
    args, layout, state, *_ = build(write_rule="momentum")
    hand = MW.HandRule(args, (AGENTS, layout.weights), "cuda")
    g1 = MW.transport(layout, state, torch.randn(AGENTS, layout.weights, device="cuda"))
    torch.testing.assert_close(hand.direction(layout, state, g1), 1.9 * g1)
    g2 = MW.transport(layout, state, torch.randn(AGENTS, layout.weights, device="cuda"))
    torch.testing.assert_close(hand.direction(layout, state, g2), g2 + 0.9 * (0.9 * g1 + g2))


def test_adam_matches_torch_adam_on_euclidean_tangents():
    args, layout, state, *_ = build(write_rule="adam")
    hand = MW.HandRule(args, (AGENTS, layout.weights), "cuda")
    p = torch.zeros(AGENTS, layout.weights, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([p], lr=1.0, betas=(0.9, 0.999), eps=1e-8)
    for _ in range(4):  # gradients already tangent at fixed rows: transport is the identity on them
        g = MW.transport(layout, state, torch.randn(AGENTS, layout.weights, device="cuda"))
        before = p.detach().clone()
        p.grad = -g
        opt.step()
        torch.testing.assert_close(hand.direction(layout, state, g), p.detach() - before, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("rule", ["momentum", "adam"])
def test_controls_write_their_direction_at_the_budget(rule):
    args, layout, state, meta, noise, weights, data = build(write_rule=rule)
    hand = MW.HandRule(args, (AGENTS, layout.weights), "cuda")
    g, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    direction = hand.direction(layout, state, g)
    out, aux = MW.write_population(meta, state, direction, data, noise, AGENTS)
    new = {n: torch.cat([o[n] for o in out]) for n in MW.GROUPS}
    step = MW.weight_step(layout, state, new)
    # Adam's elementwise division leaves the tangent space; the write projects it back
    assert (F.cosine_similarity(step, MW.transport(layout, state, direction), dim=1) > 0.999).all()
    assert ((aux["written_kl"] / 0.01 - 1).abs() < 0.1).all()


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


@pytest.mark.parametrize("rule", ["momentum", "adam"])
def test_compiled_controls_end_to_end(tmp_path, monkeypatch, rule):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(exp_name="arm", num_agents=1, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=True, write_rule=rule)
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    assert scalars["meta/meta_steps"][-1][1] == 0
    assert all(0.009 <= v <= 0.011 for _, v in scalars["write/kl"])
    cos = [v for _, v in scalars["write/direction_gradient_cosine"]]
    assert cos[0] > (0.99 if rule == "momentum" else 0.3) and len(cos) == iterations
