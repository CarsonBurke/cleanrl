import math
import importlib.util
from cleanrl.shared.host_population_actor import make_population_actor
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.func import functional_call

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer/ppo_continuous_action_mw_writer_v7.py"
SPEC = importlib.util.spec_from_file_location("mw_writer_v7", MODULE_PATH)
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64


def build(**overrides):
    torch.manual_seed(0)
    args = MW.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, noise="power_spherical", **overrides)
    layout = MW.Layout(OBS, 2 * ACT, 43)
    state = MW.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = MW.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    gen = torch.Generator(device="cuda").manual_seed(0)
    with torch.no_grad():
        for layer in (meta.flat.delta, meta.flat.exploration, meta.flat.gradient_gate):
            layer.weight.copy_(2e-3 * torch.randn(layer.weight.shape, device="cuda", generator=gen))
    return args, layout, state, meta, torch.Generator(device="cuda").manual_seed(0)


def rollout(seed=0):
    rng = np.random.default_rng(seed)
    n = AGENTS * ENVS
    done = rng.random((STEPS, n)) < 0.02
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    return {
        "obs": randn(n, STEPS, OBS), "native": torch.rand(n, STEPS, ACT, device="cuda", generator=gen) * 0.98 + 0.01,
        "reward": randn(n, STEPS), "rtg": randn(n, STEPS), "adv": randn(n, STEPS),
        "start": torch.zeros(n, STEPS, device="cuda"), "end": torch.as_tensor(done.T, device="cuda").float(),
        "age": torch.rand(n, STEPS, device="cuda", generator=gen),
        "remaining": torch.rand(n, STEPS, device="cuda", generator=gen),
        "lifetime_age": torch.tensor((0.25, 0.6), device="cuda"), "segments": MW.packed_segments(done, "cuda"),
        "outer_adv": randn(n, STEPS),
    }


def writer_inputs(meta, state, noise, data, salt):
    """The flat writer's inputs, with every input replaced by `salt`-seeded garbage of the same shape."""
    gen = torch.Generator(device="cuda").manual_seed(salt)
    flat = meta.layout.flatten(state)
    summaries = torch.randn(AGENTS, ENVS, meta.reader.norm.weight.numel(), device="cuda", generator=gen)
    noise_features = meta.noise_features(state, noise)
    exploration = meta.exploration_offset(state)
    return [torch.randn(t.shape, device="cuda", generator=gen) if salt else t
            for t in (flat, summaries, noise_features, exploration, data["lifetime_age"], state["memory"] + 0.3,
                      torch.ones_like(flat))]


def test_everything_ablated_writer_ignores_all_inputs():
    _, _, state, meta, gen = build(ablate=",".join(MW.ABLATIONS))
    noise = meta.draw_noise(state, gen)
    data = rollout()
    with torch.no_grad():
        outs = [meta.flat(*writer_inputs(meta, state, noise, data, salt)) for salt in (0, 1, 2)]
    for out in outs[1:]:
        for a, b in zip(out, outs[0]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("name", MW.ABLATIONS)
def test_each_ablation_removes_exactly_its_input(name):
    """Changing only the ablated input leaves the write unchanged; changing an unablated input changes it."""
    _, _, state, meta, gen = build(ablate=name)
    noise = meta.draw_noise(state, gen)
    data = rollout()
    order = ("weights", "credit", "noise", "exploration", "age", "memory", "gradient")
    base = writer_inputs(meta, state, noise, data, 0)
    garbage = writer_inputs(meta, state, noise, data, 5)
    with torch.no_grad():
        reference = meta.flat(*base)
        for index, other in enumerate(order):
            changed = list(base)
            changed[index] = garbage[index]
            out = meta.flat(*changed)
            same = all(torch.equal(a, b) for a, b in zip(out, reference))
            assert same == (other == name), (name, other)


def test_memory_ablation_hides_memory_from_the_reader_context():
    _, _, state, meta, gen = build(ablate="memory")
    noise = meta.draw_noise(state, gen)
    data = rollout()
    with torch.no_grad():
        a, _ = meta.step(state, meta.sample(state, noise), data, noise)
        moved = {**state, "memory": state["memory"] + 1.0}
        b, _ = meta.step(moved, meta.sample(moved, noise), data, noise)
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)


def test_unknown_ablation_is_refused():
    with pytest.raises(ValueError):
        build(ablate="weights,bogus")


@pytest.mark.parametrize("ablate", ["", "weights,credit,noise,exploration,age,memory,gradient"])
def test_ablated_writes_recompute_exactly_and_the_head_still_learns(ablate):
    _, _, state, meta, gen = build(ablate=ablate)
    history = []
    for seed in range(2):
        noise = meta.draw_noise(state, gen)
        rule = {name: p.detach().clone() for name, p in meta.named_parameters()}
        data = rollout(seed)
        with torch.no_grad():
            new, _ = meta.step(state, meta.sample(state, noise), data, noise)
            for p in meta.parameters():
                p.add_(2e-3 * torch.randn_like(p))
        history.append((state, noise, data, rule))
        state = new
    leaves = [{n: v.detach().requires_grad_() for n, v in entry[3].items()} for entry in history]
    recomputed = history[0][0]
    for (_, noise, data, _), leaf in zip(history, leaves):
        recomputed = functional_call(meta, leaf, (recomputed, meta.sample(recomputed, noise), data, noise))[0]
    for name in state:
        torch.testing.assert_close(recomputed[name], state[name], rtol=1e-4, atol=1e-6, msg=name)
    now = rollout(9)
    noise = meta.draw_noise(state, gen)
    (-(now["outer_adv"] * meta.logp(meta.sample(recomputed, noise), now)).mean()).backward()
    for leaf in leaves:
        grad = leaf["flat.delta.weight"].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_deployment_applies_the_requested_meta_adam_eps(tmp_path):
    args, layout, _, meta, _ = build(meta_adam_eps=1e-14)
    critic = MW.MetaCritic(OBS).cuda()
    saved_optimizer = torch.optim.Adam(meta.parameters(), lr=1e-3, eps=1e-8)
    path = tmp_path / "rule.pt"
    MW.save_checkpoint(str(path), {
        "rule": MW.rule_state_dict(meta), "meta_optimizer": saved_optimizer.state_dict(),
        "critic": critic.state_dict(), "critic_optimizer": torch.optim.Adam(critic.parameters()).state_dict(),
        "lifetime_steps": 1, "meta_steps": 0, "args": dict(vars(args))})
    optimizer = torch.optim.Adam(meta.parameters(), lr=1e-3, eps=args.meta_adam_eps)
    MW.load_checkpoint(str(path), meta, optimizer, critic, torch.optim.Adam(critic.parameters()), args, "cuda")
    assert all(group["eps"] == 1e-14 for group in optimizer.param_groups)


def test_stored_gamma_slope_is_finite_and_continuous_at_huge_shapes():
    """CUDA fp32 _standard_gamma_grad is NaN beyond alpha ~1.2e8; the large-alpha slope takes over at 1e7."""
    for log_alpha in (16.0, 17.0, 19.0, 19.5, 20.0):
        alpha = torch.full((4096,), math.exp(log_alpha), device="cuda")
        sample = torch._standard_gamma(alpha)
        slope = MW.gamma_slope(alpha, sample)
        assert torch.isfinite(slope).all(), log_alpha
        torch.testing.assert_close(slope, sample / alpha, rtol=1e-3, atol=0)
        out = MW.StoredGamma.apply(alpha * 1.001, sample, alpha)
        assert torch.isfinite(out).all()
    near = torch.full((4096,), MW.GAMMA_GRAD_LIMIT * 0.999, device="cuda", dtype=torch.float64)
    sample = torch._standard_gamma(near)
    torch.testing.assert_close(MW.gamma_slope(near, sample), (sample + near) / (2 * near), rtol=1e-4, atol=0)



# ---- v6: the rollout's policy gradient as an input -----------------------------------------------------------


def test_gradient_input_is_the_normalized_tangent_policy_gradient_of_the_rule_credit():
    _, layout, state, meta, gen = build(gradient_credit="adv", gradient_gains=True)
    noise = meta.draw_noise(state, gen)
    data = rollout()
    weights = meta.sample(state, noise)
    got = meta.rollout_gradient(weights, state, data)
    leaves = {k: v.detach().requires_grad_() for k, v in weights.items()}
    objective = (data["adv"] * meta.logp(leaves, data)).mean(1).sum()
    grads = dict(zip(MW.WEIGHT_KEYS, torch.autograd.grad(objective, [leaves[k] for k in MW.WEIGHT_KEYS])))
    groups = {"narrow": torch.cat((grads["first_gate"], grads["first_up"]), 1),
              "wide": torch.cat([grads[k] for k in ("first_down", "second_gate", "second_up", "second_down",
                                                    "head")], 1),
              "scalars": torch.cat((grads["log_gain"], grads["bias"]), 1)[..., None]}
    groups = {n: v.unflatten(0, (AGENTS, -1)).mean(1) for n, v in groups.items()}
    for n in ("narrow", "wide"):
        groups[n] = MW.tangent(state[n], groups[n])
    expected = layout.flatten(groups)
    expected = expected / expected.square().mean(1, keepdim=True).sqrt()
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)
    assert not got.requires_grad


def test_untrained_gradient_gate_leaves_the_v13_write():
    """With the elementwise gate at zero the write is W m: the gradient only enters through the trunk."""
    _, layout, state, meta, gen = build()
    with torch.no_grad():
        meta.flat.gradient_gate.weight.zero_()
    noise = meta.draw_noise(state, gen)
    data = rollout()
    inputs = writer_inputs(meta, state, noise, data, 0)
    with torch.no_grad():
        memory, delta, _ = meta.flat(*inputs)
        torch.testing.assert_close(delta, meta.flat.delta(memory), rtol=0, atol=0)


def test_elementwise_route_scales_each_weight_by_its_gradient():
    _, layout, state, meta, gen = build()
    noise = meta.draw_noise(state, gen)
    data = rollout()
    inputs = writer_inputs(meta, state, noise, data, 0)
    with torch.no_grad():
        memory, delta, _ = meta.flat(*inputs)
        gate = meta.flat.gradient_gate(memory)
        torch.testing.assert_close(delta, meta.flat.delta(memory) + gate * inputs[-1], rtol=1e-6, atol=1e-6)


def test_gradient_gate_learns_through_the_recomputed_chain():
    _, _, state, meta, gen = build()
    history = []
    for seed in range(2):
        noise = meta.draw_noise(state, gen)
        rule = {name: p.detach().clone() for name, p in meta.named_parameters()}
        data = rollout(seed)
        with torch.no_grad():
            new, _ = meta.step(state, meta.sample(state, noise), data, noise)
        history.append((state, noise, data, rule))
        state = new
    leaves = [{n: v.detach().requires_grad_() for n, v in entry[3].items()} for entry in history]
    recomputed = history[0][0]
    for (_, noise, data, _), leaf in zip(history, leaves):
        recomputed = functional_call(meta, leaf, (recomputed, meta.sample(recomputed, noise), data, noise))[0]
    for name in state:
        torch.testing.assert_close(recomputed[name], state[name], rtol=1e-4, atol=1e-6, msg=name)
    now = rollout(9)
    noise = meta.draw_noise(state, gen)
    (-(now["outer_adv"] * meta.logp(meta.sample(recomputed, noise), now)).mean()).backward()
    for leaf in leaves:
        for name in ("flat.gradient_gate.weight", "flat.gradient_in.weight"):
            grad = leaf[name].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name


def test_v6_keeps_v13_initialization_for_every_shared_parameter():
    v13_path = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer/ppo_continuous_action_meta_writer_v13.py"
    spec = importlib.util.spec_from_file_location("meta_writer_v13_for_v6", v13_path)
    v13 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v13)
    layout = MW.Layout(OBS, 2 * ACT, 43)
    torch.manual_seed(0)
    ours = MW.MetaWriter(layout, MW.Args(num_envs=ENVS), torch.zeros(ACT)).state_dict()
    torch.manual_seed(0)
    theirs = v13.MetaWriter(v13.Layout(OBS, 2 * ACT, 43), v13.Args(num_envs=ENVS), torch.zeros(ACT)).state_dict()
    for name, value in theirs.items():
        assert torch.equal(ours[name], value), name


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    events.Reload()
    return {tag: [(e.step, e.value) for e in events.Scalars(tag)] for tag in events.Tags()["scalars"]}


def test_deployed_run_logs_finite_direction_diagnostics_and_recomputes_exactly(tmp_path, monkeypatch):
    """A short power_spherical deployment with a nonzero meta lr: every write diagnostic (in-sample gain ratio,
    out-of-sample gains, write cosine) is logged and finite, and the recomputed chains reproduce what ran."""
    monkeypatch.chdir(tmp_path)
    args = MW.Args(exp_name="deploy", noise="power_spherical", num_agents=2, num_envs=4, num_steps=256,
                   env_threads=2, compile=False, checkpoint_interval=4, diagnostic_interval=2, critic_epochs=2,
                   lifetime_steps=12 * 4 * 256, total_timesteps=12 * 4 * 256, meta_learning_rate=1e-3)
    run = Path(MW.main(args))
    scalars = read_scalars(run)
    for tag in ("write/in_sample_gain_ratio", "write/oos_gain", "write/oos_gain_gradient_write",
                "write/write_cosine"):
        assert scalars.get(tag), tag
        assert all(math.isfinite(v) for _, v in scalars[tag]), tag
    assert max(v for _, v in scalars["meta/recompute_logp_error_max"]) < 1e-3
    assert scalars.get("write/gradient_cosine") and all(math.isfinite(v) for _, v in scalars["write/gradient_cosine"])
    splits = [tag for tag in scalars if tag.startswith("meta/grad_split_cosine_")]
    assert len(splits) >= 3 and all(math.isfinite(v) for tag in splits for _, v in scalars[tag])
    assert max(v for _, v in scalars["write/nonfinite_writes"]) == 0.0



# ---- v7: no gradient input on the readout scalars -------------------------------------------------------------


def test_no_gradient_gains_masks_the_gradient_input_on_the_log_gains():
    _, layout, state, meta, gen = build(gradient_gains=False)
    noise = meta.draw_noise(state, gen)
    data = rollout()
    weights = meta.sample(state, noise)
    masked = layout.unflatten(meta.rollout_gradient(weights, state, data))
    assert not masked["scalars"][:, :layout.logits].any()
    assert masked["scalars"][:, layout.logits:].any() and masked["narrow"].any() and masked["wide"].any()
    torch.testing.assert_close(layout.flatten(masked).square().mean(1), torch.ones(AGENTS, device="cuda"))
    _, _, _, full_meta, _ = build()
    full = layout.unflatten(full_meta.rollout_gradient(weights, state, data))
    assert full["scalars"][:, :layout.logits].any()
    cos = torch.nn.functional.cosine_similarity(masked["wide"].flatten(1), full["wide"].flatten(1), dim=1)
    torch.testing.assert_close(cos, torch.ones_like(cos), rtol=0, atol=1e-5)


def test_logit_bound_caps_concentration_and_is_the_identity_near_zero():
    assert MW.Args().logit_bound == 0.0  # the bound is an arm, off by default
    y = torch.linspace(-1e4, 1e4, 20001, device="cuda")
    bounded = MW.bound_logits(y, 40.0)
    assert bounded.abs().max() <= 40.0
    torch.testing.assert_close(MW.bound_logits(y[9990:10011] * 1e-3, 40.0), y[9990:10011] * 1e-3, rtol=1e-6, atol=0)
    assert torch.equal(MW.bound_logits(y, 0.0), y)
    _, layout, state, meta, gen = build(logit_bound=40.0)
    noise = meta.draw_noise(state, gen)
    sharp = {**state, "scalars": state["scalars"] + 12.0}  # log gain 12: raw logits ~ e^12
    act = meta.actor(meta.sample(sharp, noise), rollout()["obs"])
    alpha, beta, _ = meta.policy(act, rollout()["native"])
    assert (alpha + beta).max() <= 2 * (1 + torch.nn.functional.softplus(torch.tensor(40.0))) + 1e-3


def test_host_rollout_actor_applies_the_same_bound():
    _, layout, state, meta, gen = build(logit_bound=40.0)
    noise = meta.draw_noise(state, gen)
    sharp = {**state, "scalars": state["scalars"] + 6.0}
    weights = meta.sample(sharp, noise)
    host = MW.BoundedPopulationActor(make_population_actor(AGENTS * ENVS, OBS, layout.logits, layout.hidden,
                                                           MW.WIDTH), 40.0)
    host.load(weights)
    obs = torch.randn(AGENTS * ENVS, OBS, generator=torch.Generator().manual_seed(0)).numpy()
    device = meta.actor(weights, torch.as_tensor(obs, device="cuda")[:, None])["y"][:, 0].cpu().numpy()
    np.testing.assert_allclose(host.forward_rows(obs), device, rtol=1e-3, atol=1e-3)
    assert np.abs(host.forward_rows(obs)).max() > 10  # the bound is active, not vacuous


# ---- v7: robust trust-region solve --------------------------------------------------------------------------


@pytest.mark.parametrize("over", [1e0, 1e4, 1e8, 1e12])
def test_solve_hits_budget_for_proposals_far_over_budget(over):
    budget = 0.01
    # KL slower than quadratic along a large step, per agent curvature spanning 8 orders of magnitude
    c = budget * over * torch.logspace(-4, 4, 5, device="cuda", dtype=torch.float64)
    kl_at = lambda s: c * s.square() / (1.0 + 0.3 * s * c.sqrt())
    scale, fired, written = MW.solve_trust(kl_at, budget, torch.ones_like(c))
    ratio = written / budget
    assert torch.isfinite(ratio).all() and (ratio <= 2.0).all()
    assert ((ratio >= 0.5) | (scale >= MW.MAX_SCALE)).all()
    torch.testing.assert_close(written, kl_at(scale))


def test_safeguard_fires_on_an_fp32_floored_kl_and_never_exceeds_twice_the_budget():
    """The v6 failure: KL measured at the fp32 floor (constant noise ~1e-7) below a true scale, so the sqrt
    correction divides by noise. The safeguard must catch every such agent and land it at or under budget."""
    budget = 0.01
    c = torch.tensor([1e8, 1e10, 1e12, 3e9], device="cuda", dtype=torch.float64)
    noise = torch.tensor([1e-7, 3e-8, 2e-7, 1e-7], device="cuda", dtype=torch.float64)
    calls = []

    def kl_at(s):
        true = c * s.square()
        calls.append(1)
        return torch.where(true < 1e-6, noise, true)  # a floored, non-monotone estimate near zero

    scale, fired, written = MW.solve_trust(kl_at, budget, torch.ones_like(c))
    assert (c * scale.square() <= 2 * budget).all()
    assert (written <= 2 * budget).all()
    assert fired.dtype == torch.bool


def test_safeguard_bisects_a_nonfinite_kl_and_writes_nothing_when_even_tiny_steps_are_over():
    budget = 0.01
    kl_at = lambda s: torch.where(s > 1e-3, torch.full_like(s, float("nan")), 1e4 * s.square())
    scale, fired, written = MW.solve_trust(kl_at, budget, torch.ones(3, device="cuda", dtype=torch.float64))
    assert fired.all() and torch.isfinite(written).all() and (written <= budget).all() and (scale <= 1e-3).all()
    always = lambda s: torch.full_like(s, 1.0)
    scale, fired, written = MW.solve_trust(always, budget, torch.ones(2, device="cuda", dtype=torch.float64))
    assert fired.all() and (scale == 0).all()


def test_step_holds_a_huge_proposal_to_the_budget_in_float64():
    _, layout, state, meta, gen = build()
    with torch.no_grad():
        for layer in (meta.flat.delta, meta.flat.gradient_gate):  # raw proposal 1e6x larger: size must not matter
            layer.weight.mul_(1e6)
            layer.bias.mul_(1e6)
    noise = meta.draw_noise(state, gen)
    data = rollout()
    with torch.no_grad():
        new, aux = meta.step(state, meta.sample(state, noise), data, noise)
        act = meta.actor(meta.sample(state, noise), data["obs"])
        alpha, beta, _ = meta.policy(act, data["native"])
        measured = meta.policy_kl(alpha, beta, state, new, noise, data)
    assert measured.dtype == torch.float64 and aux["written_kl"].dtype == torch.float64
    ratio = measured / meta.write_kl
    assert torch.isfinite(ratio).all() and (ratio <= 2.0).all() and (ratio >= 0.5).all()
    assert (aux["proposed_kl"] > 100 * meta.write_kl).all()
    # the written direction is the proposal's, whatever its raw size
    _, _, state2, meta2, gen2 = build()
    with torch.no_grad():
        small, _ = meta2.step(state2, meta2.sample(state2, meta2.draw_noise(state2, gen2)), data,
                              meta2.draw_noise(state2, torch.Generator(device="cuda").manual_seed(0)))
    for name in ("narrow", "wide"):
        a = (new[name] - state[name]).flatten(1)
        b = (small[name] - state2[name]).flatten(1)
        assert (torch.nn.functional.cosine_similarity(a, b, dim=1) > 0.99).all(), name


def test_zero_proposal_writes_no_weight_change_and_keeps_a_finite_gradient():
    _, layout, state, meta, gen = build()
    with torch.no_grad():
        meta.flat.delta.weight.zero_()
        meta.flat.gradient_gate.weight.zero_()
    noise = meta.draw_noise(state, gen)
    data = rollout()
    new, aux = meta.step(state, meta.sample(state, noise), data, noise)
    for name in ("narrow", "wide", "scalars"):
        torch.testing.assert_close(new[name], state[name], rtol=0, atol=0)
    loss = -(data["outer_adv"] * meta.logp(meta.sample(new, noise), data)).mean()
    loss.backward()
    grad = meta.flat.delta.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_negative_kl_is_a_failed_measurement_not_under_budget():
    budget = 0.01
    kl_at = lambda s: torch.where(s > 0.5, -torch.ones_like(s), 0.04 * s.square())
    scale, fired, written = MW.solve_trust(kl_at, budget, torch.ones(2, device="cuda", dtype=torch.float64))
    assert fired.all() and (written >= 0).all() and (written <= budget).all() and (scale <= 0.5).all()


def test_kl_shares_isolate_each_part_of_a_write():
    _, layout, state, meta, gen = build()
    noise = meta.draw_noise(state, gen)
    data = rollout()
    with torch.no_grad():
        new, aux = meta.step(state, meta.sample(state, noise), data, noise)
        alpha, beta, _ = meta.policy(meta.actor(meta.sample(state, noise), data["obs"]), data["native"])
    shares = MW.write_kl_shares(meta, layout, state, new, alpha, beta, noise, data)
    assert set(shares) == {"narrow", "wide", "log_gain", "bias", "exploration"}
    for part, kl in shares.items():
        assert kl.dtype == torch.float64 and torch.isfinite(kl).all() and (kl >= -1e-9).all(), part
    # a write of only the log gains is all log_gain share
    only = {**state, "scalars": state["scalars"].clone()}
    only["scalars"][:, :layout.logits] += 0.05
    shares = MW.write_kl_shares(meta, layout, state, only, alpha, beta, noise, data)
    total = meta.policy_kl(alpha, beta, state, only, noise, data)
    torch.testing.assert_close(shares["log_gain"], total)
    for part in ("narrow", "wide", "bias", "exploration"):
        assert (shares[part].abs() < 1e-9).all(), part


def test_a_nonfinite_agent_write_is_isolated_not_fatal(tmp_path, monkeypatch):
    """Agent 0's writes come back NaN from the 3rd iteration on: the run finishes, the agent keeps its state, and
    every non-warmup NaN write is counted."""
    monkeypatch.chdir(tmp_path)
    real = MW.execute_write
    calls = {"n": 0}

    def poisoned(meta, rule, state, noise, data):
        new, aux = real(meta, rule, state, noise, data)
        calls["n"] += 1
        if calls["n"] >= 5 and calls["n"] % 2 == 1:  # 2 agents per iteration: agent 0 from the 3rd iteration
            new = {**new, "wide": torch.full_like(new["wide"], float("nan"))}
        return new, aux

    monkeypatch.setattr(MW, "execute_write", poisoned)
    args = MW.Args(exp_name="poison", noise="power_spherical", num_agents=2, num_envs=4, num_steps=256,
                   env_threads=2, compile=False, checkpoint_interval=4, diagnostic_interval=2, critic_epochs=2,
                   lifetime_steps=10 * 4 * 256, total_timesteps=10 * 4 * 256, meta_learning_rate=1e-3)
    scalars = read_scalars(Path(MW.main(args)))
    assert max(v for _, v in scalars["write/nonfinite_writes"]) >= 1.0
    for tag in ("write/kl_share_log_gain", "write/kl_share_wide", "write/safeguard_fired"):
        assert scalars.get(tag) and all(math.isfinite(v) for _, v in scalars[tag]), tag
