"""mw_trust v8 = mw_min v5 with the write KL as a true cap: the learned write is applied as proposed under the cap,
rescaled onto it above, never written above it; the hand controls are v5's; v9_min's entropy diagnostics."""
import importlib.util
import math
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_t8", ROOT / f"cleanrl/meta_writer/ppo_continuous_action_{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MW, V5 = load("mw_trust_v8"), load("mw_min_v5")
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64
TAGS = ("level", "write_change", "pg_write_change", "sign_agreement", "pg_up", "write_up", "pg_up_write_down")


def build(module=MW, perturb=0.0, factor=1.0, seed=0, **overrides):
    """A population, its writer (heads perturbed by `perturb`, zero-init heads then scaled by `factor`), a rollout,
    its unit-rms gradient and v5's Adam features when asked."""
    torch.manual_seed(0)
    args = module.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, writer_dim=64, **overrides)
    layout = module.Layout(OBS, 2 * ACT, 43)
    state = module.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = module.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for name, p in meta.flat.named_parameters():
            p.add_(perturb * torch.randn(p.shape, device="cuda", generator=gen))
            if name.startswith("delta.") or "gate." in name:
                p.mul_(factor)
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
    g, _ = module.policy_gradient(meta, weights, state, data, AGENTS)
    extra = None
    if args.adam_features:
        hand = module.HandRule(module.dataclasses.replace(args, write_rule="adam"), (AGENTS, layout.weights), "cuda")
        d = hand.direction(layout, state, g)
        extra = {"adam_m": module.unit_rms(hand.m_hat), "adam_v": module.unit_rms(hand.v_hat),
                 "adam_direction": module.unit_rms(d)}
    return args, layout, state, meta, noise, weights, data, g, extra


def write(meta, state, g, data, noise, extra, module=MW):
    return module.write_population(meta, state, g, data, noise, AGENTS, extra)


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


@pytest.mark.parametrize("rule", ["gradient", "adam"])
def test_hand_controls_write_what_v5_writes(rule):
    *_, state, meta, noise, weights, data, g, _ = build(write_rule=rule)
    *_, state5, meta5, noise5, weights5, data5, g5, _ = build(V5, write_rule=rule)
    assert torch.equal(g, g5)
    out, aux = write(meta, state, g, data, noise, None)
    out5, _ = write(meta5, state5, g5, data5, noise5, None, V5)
    for a, b in zip(out, out5):
        for name in MW.GROUPS:
            assert torch.equal(a[name], b[name])
    assert aux["at_cap"].all() and not aux["isolated"].any()


def test_untrained_writer_is_the_identity_write():
    *_, state, meta, noise, weights, data, g, extra = build(adam_features=True)
    graphs, aux = write(meta, state, g, data, noise, extra)
    for k, new in enumerate(graphs):
        for name in MW.GROUPS:
            assert torch.equal(new[name].detach(), state[name][k:k + 1])
    assert (aux["trust_scale"] == 1).all() and not aux["at_cap"].any() and (aux["written_kl"].abs() < 1e-12).all()


@pytest.mark.parametrize("size", [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
def test_writes_never_exceed_the_cap_and_small_ones_are_applied_as_proposed(size):
    args, *_, state, meta, noise, weights, data, g, extra = build(perturb=size, seed=3, adam_features=True)
    with torch.no_grad():
        _, aux = write(meta, state, g, data, noise, extra)
    assert (aux["written_kl"] <= args.write_kl).all(), aux["written_kl"]
    under = ~aux["at_cap"]
    assert torch.all(aux["trust_scale"][under] == 1.0)
    torch.testing.assert_close(aux["written_kl"][under], aux["raw_kl"][under])
    assert torch.all(aux["written_kl"][aux["at_cap"]] >= 0.5 * args.write_kl)
    if size >= 1.0:
        assert aux["at_cap"].all()
    if size <= 1e-6:
        assert not aux["at_cap"].any()


def test_magnitude_gets_gradient_below_the_cap_and_none_at_it():
    """Below the cap doubling the heads quadruples the written KL; at the cap the write is scale invariant."""
    def written(size, factor):
        _, layout, state, meta, noise, weights, data, g, extra = build(perturb=size, factor=factor, seed=4,
                                                                       adam_features=True)
        with torch.no_grad():
            graphs, aux = write(meta, state, g, data, noise, extra)
            new = {name: torch.cat([n[name] for n in graphs]) for name in state}
            return MW.weight_step(layout, state, new), aux

    _, small = written(1e-5, 1.0)
    _, small2 = written(1e-5, 2.0)
    assert not small2["at_cap"].any() and torch.all(small2["written_kl"] > 3.0 * small["written_kl"])
    big, big_aux = written(1.0, 1.0)
    big2, big2_aux = written(1.0, 2.0)
    assert big_aux["at_cap"].all() and big2_aux["at_cap"].all()
    # the same direction, each landed in [0.5, 1] x cap by the solve: only the cap, not the heads, sets the size
    assert (torch.nn.functional.cosine_similarity(big, big2, dim=1) > 0.999).all()
    ratio = big2.norm(dim=1) / big.norm(dim=1)
    assert ((ratio > 0.5) & (ratio < 2.0)).all(), ratio


def test_meta_gradient_reaches_every_head_below_the_cap():
    *_, state, meta, noise, weights, data, g, extra = build(perturb=1e-5, adam_features=True)
    graphs, aux = write(meta, state, g, data, noise, extra)
    assert not aux["at_cap"].any() and (aux["written_kl"] > 0).all()
    params = dict(meta.named_parameters())
    mean, count, *_ = MW.meta_gradient(meta, params, graphs, noise, data)
    assert count.item() == AGENTS and mean.isfinite().all()
    grads = dict(zip(params, mean.split([p.numel() for p in params.values()])))
    for name in ("flat.delta.weight", "flat.gate.weight", "flat.adam_direction_gate.weight"):
        assert grads[name].abs().sum() > 0, name


def test_gradient_write_lands_on_the_budget_along_the_gradient():
    args, layout, state, meta, noise, weights, data, g, _ = build()
    after, kl = MW.gradient_write(meta, state, g, data, noise)
    assert ((kl >= 0.5 * args.write_kl) & (kl <= 2.0 * args.write_kl)).all(), kl
    step = MW.weight_step(layout, state, after)
    assert (torch.nn.functional.cosine_similarity(step, g, dim=1) > 0.99).all()


def test_entropy_matches_torch_and_an_unchanged_state_moves_nothing():
    *_, state, meta, noise, weights, data, g, _ = build()
    base, write_change, pg = MW.entropy_changes(meta, state, state, state, noise, data)
    expected = torch.distributions.Beta(data["alpha"], data["beta"]).entropy().sum(-1)
    torch.testing.assert_close(base, expected.unflatten(0, (AGENTS, ENVS)).mean((1, 2)))
    assert write_change.abs().max() == 0 and pg.abs().max() == 0


def test_rates_and_per_kl_changes():
    named = {}
    w = torch.tensor([0.0, -1e-3, 2e-3], device="cuda")
    pg = torch.tensor([1e-3, 1e-3, -1e-3], device="cuda")
    kl = torch.tensor([0.0, 1e-3, 1e-2], device="cuda")
    MW.log_entropy_agreement(named, "e/", torch.zeros(3, device="cuda"), w, pg, torch.ones(3, dtype=torch.bool,
                             device="cuda"), kl, torch.full((3,), 1e-2, device="cuda"))
    assert set(named) == {f"e/{t}" for t in TAGS + ("write_change_per_kl", "pg_change_per_kl")}
    assert float(named["e/pg_up_write_down"]) == pytest.approx(1 / 3)
    assert float(named["e/write_change_per_kl"]) == pytest.approx(((0 - 1e-3 + 2e-3) / 3) / ((1e-3 + 1e-2) / 3))
    assert float(named["e/pg_change_per_kl"]) == pytest.approx((1e-3 / 3) / 1e-2)


@pytest.mark.parametrize("unroll", [1, 2])
def test_compiled_end_to_end_never_writes_above_the_cap(tmp_path, monkeypatch, unroll):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(exp_name="cap", num_agents=2, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=True, adam_features=True, unroll=unroll,
                   entropy_interval=1, meta_learning_rate=1e-3)
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    assert scalars["meta/meta_steps"][-1][1] == iterations - 1
    assert max(v for _, v in scalars["write/kl_max"]) <= args.write_kl
    assert scalars["write/at_cap_fraction"] and scalars["write/raw_kl_log10"]
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
    assert "write/adam_direction_route_share" in scalars
    for prefix in ("entropy/", "entropy/oos_"):
        for tag in TAGS + ("write_change_per_kl", "pg_change_per_kl"):
            assert scalars.get(prefix + tag), prefix + tag


def test_a_huge_finite_proposal_is_capped_not_isolated():
    args, *_, state, meta, noise, weights, data, g, extra = build(perturb=1e3, seed=5, adam_features=True)
    with torch.no_grad():
        _, aux = write(meta, state, g, data, noise, extra)
    assert not aux["isolated"].any() and aux["at_cap"].all()
    assert ((aux["written_kl"] <= args.write_kl) & (aux["written_kl"] >= 0.5 * args.write_kl)).all(), aux
    assert aux["raw_kl"].isfinite().all()


def test_capped_writes_are_trimmed_not_bisected_and_land_near_the_cap():
    for seed in range(4):
        args, *_, state, meta, noise, weights, data, g, extra = build(perturb=1.0, seed=seed, adam_features=True)
        with torch.no_grad():
            _, aux = write(meta, state, g, data, noise, extra)
        assert not aux["cap_bisected"].any() and aux["at_cap"].all()
        assert (aux["written_kl"] <= args.write_kl).all()
        trimmed = aux["cap_trimmed"].bool()
        assert (aux["written_kl"][trimmed] >= 0.99 * args.write_kl).all()


def test_a_nonfinite_row_is_isolated_and_logs_finite():
    *_, state, meta, noise, weights, data, g, extra = build(perturb=1e-2, adam_features=True)
    extra["adam_direction"][1, 0] = math.nan
    with torch.no_grad():
        graphs, aux = write(meta, state, g, data, noise, extra)
    assert aux["isolated"].tolist() == [0.0, 1.0] and float(aux["written_kl"][1]) == 0
    for name in MW.GROUPS:
        assert torch.equal(graphs[1][name], state[name][1:2])
    assert all(v.isfinite().all() for v in aux.values())
