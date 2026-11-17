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


MW, V6 = load("mw_min_v7"), load("mw_min_v6")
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


def test_importance_weighted_gradient_is_ratio_one_at_the_executed_weights():
    _, _, state, meta, noise, weights, data = build(perturb=True)
    _, _, state6, meta6, noise6, weights6, data6 = build(V6, perturb=True)
    g, snr = MW.policy_gradient(meta, weights, state, data, AGENTS)
    g6, snr6 = V6.policy_gradient(meta6, weights6, state6, data6, AGENTS)
    torch.testing.assert_close(g, g6, rtol=1e-5, atol=1e-6)


def test_importance_weighted_gradient_at_moved_weights():
    _, layout, state, meta, noise, weights, data = build(perturb=True)
    g, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    out, _ = MW.write_population(meta, state, g, data, noise, AGENTS)
    moved = {n: torch.cat([o[n] for o in out]) for n in MW.GROUPS}
    w = meta.sample(moved, noise)
    leaves = {k: v.detach().clone().requires_grad_() for k, v in w.items()}
    lp = meta.logp(leaves, data)
    ratio = (lp - data["exec_logp"]).exp()
    assert (ratio - 1).abs().max() > 1e-3  # the write moved the policy
    bias = torch.autograd.grad((data["outer_adv"] * ratio).mean(1).sum(), leaves["bias"])[0]
    expected = bias.unflatten(0, (AGENTS, ENVS)).mean(1)
    gm, _ = MW.policy_gradient(meta, w, moved, data, AGENTS)
    got = layout.unflatten(gm)["scalars"][:, ACT * 2:, 0]
    r = got / expected
    torch.testing.assert_close(r, r[:, :1].expand_as(r), rtol=1e-4, atol=0)


def test_inner_write_budget_is_split():
    args = MW.Args(inner_writes=4)
    layout = MW.Layout(OBS, 2 * ACT, 43)
    meta = MW.MetaWriter(layout, MW.Args(inner_writes=4, writer_dim=32), torch.zeros(ACT, device="cuda"))
    assert meta.write_kl == args.write_kl / 4
    with pytest.raises(ValueError):
        MW.validate_args(MW.Args(inner_writes=2, unroll=2))


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


@pytest.mark.parametrize("arm", [dict(adam_features=True), dict(write_rule="adam")])
def test_compiled_inner_writes_end_to_end(tmp_path, monkeypatch, arm):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(exp_name="arm", num_agents=1, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=True, inner_writes=4, **arm)
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    learned = arm.get("write_rule", "learned") == "learned"
    assert scalars["meta/meta_steps"][-1][1] == (iterations - 1 if learned else 0)
    kls = [v for _, v in scalars["write/kl"]]
    assert all(0.0012 <= v <= 0.005 for v in kls[2:])
    rollout = [v for _, v in scalars["write/rollout_kl"]]
    assert all(v > 0.002 for v in rollout[2:]) and all(v < 0.05 for v in rollout)
    assert "write/inner_gradient_cosine" in scalars
    if learned:
        assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
