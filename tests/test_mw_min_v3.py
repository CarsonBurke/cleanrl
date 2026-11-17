import importlib.util
import math
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"cleanrl/meta_writer/ppo_continuous_action_{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MW, V1 = load("mw_min_v3"), load("mw_min_v1")
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64


def build(module, perturb=True, **overrides):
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


def test_defaults_write_what_v1_writes():
    _, _, state, meta, noise, weights, data = build(MW)
    _, _, state1, meta1, noise1, weights1, data1 = build(V1)
    g, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    g1 = V1.policy_gradient(meta1, weights1, state1, data1, AGENTS)
    torch.testing.assert_close(g, g1, rtol=1e-4, atol=1e-5)
    out, aux = MW.write_population(meta, state, g, data, noise, AGENTS)
    out1, aux1 = V1.write_population(meta1, state1, g1, data1, noise1, AGENTS)
    for a, b in zip(out, out1):
        torch.testing.assert_close(a["wide"], b["wide"], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(aux["written_kl"], aux1["written_kl"], rtol=1e-3, atol=0)
    torch.testing.assert_close(aux["memory_route_share"] + aux["gradient_route_share"],
                               torch.ones(AGENTS, device="cuda"))


def test_snr_is_the_per_weight_mean_over_std_across_envs_at_unit_rms():
    _, layout, state, meta, noise, weights, data = build(MW)
    leaves = {k: v.detach().clone().requires_grad_() for k, v in weights.items()}
    objective = (data["outer_adv"] * meta.logp(leaves, data)).mean(1).sum()
    bias = torch.autograd.grad(objective, leaves["bias"])[0].unflatten(0, (AGENTS, ENVS))
    _, snr = MW.policy_gradient(meta, weights, state, data, AGENTS)
    expected = bias.mean(1) / bias.std(1)
    got = layout.unflatten(snr)["scalars"][:, ACT * 2:, 0]
    ratio = got / expected
    torch.testing.assert_close(ratio, ratio[:, :1].expand_as(ratio), rtol=1e-4, atol=0)
    torch.testing.assert_close(snr.square().mean(1), torch.ones(AGENTS, device="cuda"))


def test_spread_writer_starts_as_the_identity_and_reads_the_snr():
    _, layout, state, meta, noise, weights, data = build(MW, perturb=False, gradient_spread=True)
    g, snr = MW.policy_gradient(meta, weights, state, data, AGENTS)
    memory, delta, parts = meta.flat(g, state["memory"], snr)
    assert not delta.any() and set(parts) == {"memory_route", "gradient_route", "snr_route"}
    with torch.no_grad():
        meta.flat.spread_gate.bias.fill_(1.0)
    _, delta, _ = meta.flat(g, state["memory"], snr)
    torch.testing.assert_close(delta, snr)


def test_gradient_control_writes_along_g_at_the_budget():
    _, layout, state, meta, noise, weights, data = build(MW, write_rule="gradient")
    g, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    out, aux = MW.write_population(meta, state, g, data, noise, AGENTS)
    new = {n: torch.cat([o[n] for o in out]) for n in MW.GROUPS}
    step = MW.weight_step(layout, state, new)
    assert (torch.nn.functional.cosine_similarity(step, g, dim=1) > 0.999).all()
    assert ((aux["written_kl"] / 0.01 - 1).abs() < 0.1).all()
    assert torch.equal(out[0]["memory"], state["memory"][:1])


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


@pytest.mark.parametrize("arm", [dict(write_rule="gradient"), dict(gradient_spread=True), dict(num_agents=1)])
def test_compiled_arms_end_to_end(tmp_path, monkeypatch, arm):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(**{"exp_name": "arm", "num_agents": 2, "num_envs": E, "num_steps": T, "writer_dim": 128,
                      "env_threads": 2, "total_timesteps": E * (1000 + iterations * T), "compile": True, **arm})
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    kls = [v for _, v in scalars["write/kl"]]
    if arm.get("write_rule") == "gradient":
        assert scalars["meta/meta_steps"][-1][1] == 0
        assert all(0.009 <= v <= 0.011 for v in kls)
        assert min(v for _, v in scalars["write/gradient_cosine"]) > 0.99
    else:
        assert scalars["meta/meta_steps"][-1][1] == iterations - 1
        assert all(0.005 <= v <= 0.02 for v in kls[2:])
        assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
        assert "write/memory_route_share" in scalars
