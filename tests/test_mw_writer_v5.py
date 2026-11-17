import math
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.func import functional_call

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer/ppo_continuous_action_mw_writer_v5.py"
SPEC = importlib.util.spec_from_file_location("mw_writer_v5", MODULE_PATH)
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
        for layer in (meta.flat.delta, meta.flat.exploration):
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
            for t in (flat, summaries, noise_features, exploration, data["lifetime_age"], state["memory"] + 0.3)]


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
    order = ("weights", "credit", "noise", "exploration", "age", "memory")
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


@pytest.mark.parametrize("ablate", ["", "weights,credit,noise,exploration,age,memory"])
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


# ---- v2: the row-space credit head ----------------------------------------------------------------------------


def perturb_rows(meta, scale=0.05, seed=1):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        layer = meta.row_credit.coefficients
        layer.weight.copy_(scale * torch.randn(layer.weight.shape, device="cuda", generator=gen))
        layer.bias.copy_(scale * torch.randn(layer.bias.shape, device="cuda", generator=gen))


def test_untrained_row_head_adds_nothing():
    _, _, state, meta, gen = build()
    noise = meta.draw_noise(state, gen)
    with torch.no_grad():
        _, aux = meta.step(state, meta.sample(state, noise), rollout(), noise)
    assert not aux["row_delta"].any()
    assert aux["flat_delta"].any()


def test_beta_score_is_the_autograd_score_of_the_policy():
    y = torch.randn(3, 5, 2 * ACT, device="cuda", dtype=torch.float64, requires_grad=True)
    native = torch.rand(3, 5, ACT, device="cuda", dtype=torch.float64) * 0.9 + 0.05
    alpha, beta = (torch.nn.functional.softplus(y) + 1.0).chunk(2, -1)
    logp = torch.distributions.Beta(alpha, beta).log_prob(native).sum()
    expected, = torch.autograd.grad(logp, y)
    torch.testing.assert_close(MW.beta_score(y.detach(), native), expected)


@pytest.mark.parametrize("kind", ["first_gate", "second_down", "head", "bias"])
def test_row_statistics_match_a_per_row_reference(kind):
    _, layout, state, meta, gen = build()
    noise = meta.draw_noise(state, gen)
    data = rollout()
    weights = meta.sample(state, noise)
    act = meta.actor(weights, data["obs"])
    channels = 3
    psi = torch.randn(AGENTS * ENVS, STEPS, channels, device="cuda")
    stats = MW.row_statistics(act, data["native"], psi, AGENTS)
    d = act["d"]
    signals = {**act, "score": MW.beta_score(act["y"], data["native"]), "one": torch.ones_like(act["y"][..., :1]),
               "d_off_h": d - act["h"] * (d * act["h"]).sum(-1, keepdim=True),
               "d_off_b": d - act["b"] * (d * act["b"]).sum(-1, keepdim=True)}
    agent = 1
    vector, first, second = MW.ROW_INPUTS[kind]
    rows = slice(agent * ENVS, (agent + 1) * ENVS)
    x = signals[vector][rows].flatten(0, 1)
    a, b = signals[first][rows].flatten(0, 1), signals[second][rows].flatten(0, 1)
    p = psi[rows].flatten(0, 1)
    reference = torch.zeros(a.shape[1], MW.UNIT_SIGNALS, channels, x.shape[1], device="cuda")
    for j in range(a.shape[1]):
        unit = [s / s.square().mean().sqrt() for s in (a[:, j], b[:, j], a[:, j] * b[:, j])]
        for k, u in enumerate(unit):
            for c in range(channels):
                term = p[:, c, None] * u[:, None] * x
                reference[j, k, c] = term.sum(0) / term.square().sum(0).sqrt() / (MW.UNIT_SIGNALS * channels) ** 0.5
    torch.testing.assert_close(stats[kind][agent], reference, rtol=1e-3, atol=1e-5)


def test_row_statistics_keep_noise_small_and_consistent_signal_large():
    """A z-score: a candidate with no correlation stays ~1/sqrt(K C) per element, a consistent one grows with
    sqrt(steps)."""
    _, layout, state, meta, gen = build()
    noise = meta.draw_noise(state, gen)
    data = rollout()
    act = meta.actor(meta.sample(state, noise), data["obs"])
    g = torch.Generator(device="cuda").manual_seed(1)
    noise_psi = torch.randn(AGENTS * ENVS, STEPS, 1, device="cuda", generator=g)
    aligned = act["obs"][..., :1] * act["g1"][..., :1]  # correlates with first_gate row 0's (k=0) obs[0] statistic
    stats_noise = MW.row_statistics(act, data["native"], noise_psi, AGENTS)["first_gate"]
    stats_signal = MW.row_statistics(act, data["native"], aligned.sign(), AGENTS)["first_gate"]
    scale = (MW.UNIT_SIGNALS * 1) ** -0.5
    assert stats_noise.abs().mean() < 1.5 * scale
    assert stats_signal[:, 0, 0, 0, 0].abs().min() > 0.5 * (ENVS * STEPS) ** 0.5 * scale


def test_credit_ablation_silences_the_row_head():
    _, _, state, meta, gen = build(ablate="credit")
    perturb_rows(meta)
    noise = meta.draw_noise(state, gen)
    with torch.no_grad():
        _, aux = meta.step(state, meta.sample(state, noise), rollout(), noise)
    assert not aux["row_delta"].any()


def test_row_head_is_equivariant_to_permuting_hidden_units():
    """Swapping first-stage hidden units (gate row, up row and down column together) leaves the actor's function
    unchanged and permutes exactly those rows of the row-space delta."""
    _, layout, state, meta, gen = build()
    perturb_rows(meta)
    data = rollout()
    noise = meta.draw_noise(state, gen)
    weights = meta.sample(state, noise)
    perm = torch.randperm(layout.hidden, generator=torch.Generator().manual_seed(3)).cuda()
    permuted = dict(weights)
    for key in ("first_gate", "first_up", "first_down"):
        permuted[key] = weights[key][:, perm]
    memory = torch.randn(AGENTS, meta.row_credit.coefficients.in_features, device="cuda")
    psi = torch.randn(AGENTS * ENVS, STEPS, meta.row_credit.channels, device="cuda")
    outs = []
    for w in (weights, permuted):
        act = meta.actor(w, data["obs"])
        outs.append(layout.unflatten(meta.row_credit(MW.row_statistics(act, data["native"], psi, AGENTS),
                                                     memory, layout)))
    torch.testing.assert_close(meta.actor(permuted, data["obs"])["y"], meta.actor(weights, data["obs"])["y"],
                               rtol=1e-4, atol=1e-5)
    h = layout.hidden
    for block in (slice(0, h), slice(h, 2 * h)):
        torch.testing.assert_close(outs[1]["narrow"][:, block], outs[0]["narrow"][:, block][:, perm],
                                   rtol=1e-4, atol=5e-5)
    torch.testing.assert_close(outs[1]["wide"][:, :h], outs[0]["wide"][:, :h][:, perm], rtol=1e-4, atol=5e-5)
    torch.testing.assert_close(outs[1]["wide"][:, h:], outs[0]["wide"][:, h:], rtol=1e-4, atol=5e-5)
    torch.testing.assert_close(outs[1]["scalars"], outs[0]["scalars"], rtol=1e-4, atol=5e-5)


def test_row_head_writes_recompute_exactly_and_train_the_reader_through_psi():
    _, _, state, meta, gen = build()
    perturb_rows(meta)
    history = []
    for seed in range(2):
        noise = meta.draw_noise(state, gen)
        rule = {name: p.detach().clone() for name, p in meta.named_parameters()}
        data = rollout(seed)
        with torch.no_grad():
            new, aux = meta.step(state, meta.sample(state, noise), data, noise)
            assert aux["row_delta"].any()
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
        for name in ("row_credit.coefficients.weight", "row_credit.project.weight", "row_credit.mix.weight", "reader.embed.weight"):
            grad = leaf[name].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name


def test_rule_component_covers_the_row_head():
    _, _, _, meta, _ = build()
    assert {MW.rule_component(name) for name, _ in meta.named_parameters()} >= {"row_credit", "head", "reader"}


# ---- v4: logit rows only, learned direction share ---------------------------------------------------------------


def test_row_head_writes_only_logit_rows():
    _, layout, state, meta, gen = build()
    perturb_rows(meta)
    noise = meta.draw_noise(state, gen)
    with torch.no_grad():
        _, aux = meta.step(state, meta.sample(state, noise), rollout(), noise)
    rows = layout.unflatten(aux["row_delta"])
    assert not rows["narrow"].any() and not rows["wide"][:, :4 * layout.hidden].any()
    assert rows["wide"][:, 4 * layout.hidden:].any() and rows["scalars"].any()


def test_proposal_is_the_share_weighted_sum_of_unit_directions():
    _, layout, state, meta, gen = build()
    g = torch.Generator(device="cuda").manual_seed(2)
    flat = torch.randn(AGENTS, layout.weights, device="cuda", generator=g) * 7.0
    rows = torch.randn(AGENTS, layout.weights, device="cuda", generator=g) * 1e-3
    memory = torch.randn(AGENTS, meta.row_credit.mix.in_features, device="cuda", generator=g)
    with torch.no_grad():
        meta.row_credit.mix.weight.normal_(0.0, 0.05)
    a = torch.sigmoid(meta.row_credit.mix(memory))
    assert a.std() > 0  # read from each agent's memory
    expected = (1 - a) * flat / flat.norm(dim=1, keepdim=True) + a * rows / rows.norm(dim=1, keepdim=True)
    torch.testing.assert_close(meta.row_credit.combine(flat, rows, memory), expected)
    assert not meta.row_credit.combine(torch.zeros_like(flat), torch.zeros_like(rows), memory).any()


def test_parts_in_aux_sum_to_the_proposal_direction():
    _, layout, state, meta, gen = build()
    perturb_rows(meta)
    noise = meta.draw_noise(state, gen)
    with torch.no_grad():
        _, aux = meta.step(state, meta.sample(state, noise), rollout(), noise)
    torch.testing.assert_close(aux["row_delta"].norm(dim=1), aux["share"], rtol=0.05, atol=1e-4)
    torch.testing.assert_close(aux["share"], torch.full((AGENTS,), torch.sigmoid(torch.tensor(-3.0)).item(),
                                                        device="cuda"))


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
