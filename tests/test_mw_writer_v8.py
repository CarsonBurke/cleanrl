import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from cleanrl.shared.host_population_actor import make_population_actor

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer/ppo_continuous_action_mw_writer_v8.py"
SPEC = importlib.util.spec_from_file_location("mw_writer_v8", MODULE_PATH)
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64


def build(**overrides):
    torch.manual_seed(0)
    args = MW.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, writer_dim=64, **overrides)
    layout = MW.Layout(OBS, 2 * ACT, 43)
    state = MW.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = MW.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    generator = torch.Generator(device="cuda").manual_seed(0)
    return args, layout, state, meta, generator


def perturb_heads(meta, scale=1e-2, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for parameter in meta.flat.parameters():
            parameter.add_(scale * torch.randn(parameter.shape, device="cuda", generator=gen))


def rollout(meta, weights, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    n = AGENTS * ENVS
    data = {"obs": torch.randn(n, STEPS, OBS, device="cuda", generator=gen),
            "native": torch.rand(n, STEPS, ACT, device="cuda", generator=gen) * 0.98 + 0.01,
            "outer_adv": torch.randn(n, STEPS, device="cuda", generator=gen),
            "reward_rate": torch.randn(n, device="cuda", generator=gen)}
    with torch.no_grad():
        alpha, beta, logp = meta.policy(meta.actor(weights, data["obs"]), data["native"])
    data.update(alpha=alpha, beta=beta, exec_logp=logp.sum(-1))
    return data


def setup_write(seed=0, **overrides):
    args, layout, state, meta, generator = build(**overrides)
    perturb_heads(meta, seed=seed)
    noise = meta.draw_noise(AGENTS, generator)
    with torch.no_grad():
        weights = meta.sample(state, noise)
    data = rollout(meta, weights, seed)
    gradient = MW.policy_gradient(meta, weights, state, data, AGENTS)
    return args, layout, state, meta, generator, noise, weights, data, gradient


def test_untrained_writer_is_the_identity_write():
    args, layout, state, meta, generator = build()
    noise = meta.draw_noise(AGENTS, generator)
    with torch.no_grad():
        weights = meta.sample(state, noise)
    data = rollout(meta, weights)
    gradient = MW.policy_gradient(meta, weights, state, data, AGENTS)
    graphs, aux = MW.write_population(meta, state, gradient, data, noise, AGENTS)
    for k, new in enumerate(graphs):
        for name in MW.GROUPS:
            assert torch.equal(new[name], state[name][k:k + 1]), name
    assert torch.equal(aux["written_kl"], torch.zeros_like(aux["written_kl"]))


def test_sampled_rows_stay_on_the_sphere_at_the_noise_angle():
    args, layout, state, meta, generator = build(noise_init=0.05)
    noise = meta.draw_noise(AGENTS, generator)
    with torch.no_grad():
        weights = meta.sample(state, noise)
    wide = torch.cat([weights[k] for k in ("second_gate", "second_up", "head")], 1)
    torch.testing.assert_close(wide.norm(dim=-1), torch.ones_like(wide[..., 0]), rtol=0, atol=1e-5)
    mean = torch.cat([state["wide"][:, 43:86], state["wide"][:, 86:129], state["wide"][:, 172:]], 1)
    angles = torch.acos((wide.unflatten(0, (AGENTS, ENVS)) * mean[:, None]).sum(-1).clamp(-1, 1))
    assert abs(angles.square().mean().sqrt().item() - 0.05) < 0.005  # rms angle = noise_init
    # independent (not antithetic) draws: no env is the mirror image of another
    assert not torch.allclose(noise["wide"][:, 0], -noise["wide"][:, ENVS // 2])


def test_fused_population_actor_matches_device_actor():
    args, layout, state, meta, generator = build()
    noise = meta.draw_noise(AGENTS, generator)
    with torch.no_grad():
        weights = meta.sample(state, noise)
    host = make_population_actor(AGENTS * ENVS, OBS, 2 * ACT, 43, MW.WIDTH)
    host.load(weights)
    obs = torch.randn(AGENTS * ENVS, OBS, device="cuda")
    expected = meta.actor(weights, obs[:, None])[:, 0].cpu().numpy()
    np.testing.assert_allclose(host(obs.cpu().numpy()), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("budget", [1e-4, 1e-2])
def test_trust_region_lands_each_write_at_the_budget_whatever_the_proposal_size(budget):
    results = []
    for gain in (1.0, 1e8):
        args, layout, state, meta, generator, noise, weights, data, gradient = setup_write(write_kl=budget)
        with torch.no_grad():
            meta.flat.delta.weight.mul_(gain)
            meta.flat.delta.bias.mul_(gain)
            meta.flat.gate.weight.mul_(gain)
            meta.flat.gate.bias.mul_(gain)
        graphs, aux = MW.write_population(meta, state, gradient, data, noise, AGENTS)
        ratio = aux["written_kl"] / budget
        assert ((ratio > 0.9) & (ratio < 1.1)).all(), ratio
        assert not aux["safeguard"].any()
        results.append(torch.cat([new["wide"] for new in graphs]))
    # Size-normalized: a 1e8x larger proposal is the same write.
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=1e-6)


def test_safeguard_bisects_a_pathological_kl_into_the_band():
    budget = 0.01

    def kl_at(scale):  # far from quadratic: the square-root rescales overshoot
        return budget * 1e3 * scale ** 0.5

    ones = torch.ones(3, device="cuda", dtype=torch.float64)
    scale, info = MW.solve_trust(kl_at, budget, ones)
    assert info["safeguard"].all()
    assert (info["written_kl"] <= budget).all() and (info["written_kl"] > 0.5 * budget).all()

    def unreachable(scale):  # over budget at every scale: the safeguard writes nothing
        return torch.full_like(scale, 1.0)

    scale, info = MW.solve_trust(unreachable, budget, ones)
    assert info["safeguard"].all() and (scale == 0).all()

    def nonfinite(scale):
        return torch.where(scale > 1e-3, torch.full_like(scale, math.nan), 10.0 * scale ** 2)

    scale, info = MW.solve_trust(nonfinite, budget, ones)
    assert info["safeguard"].all() and torch.isfinite(info["written_kl"]).all()
    assert (info["written_kl"] <= budget).all()


def test_fp64_kl_resolves_steps_below_the_fp32_floor():
    args, layout, state, meta, generator, noise, weights, data, gradient = setup_write()
    direction = layout.unflatten(gradient)
    kls = [meta.policy_kl(MW.retract(state, direction, torch.full((AGENTS,), s, device="cuda"))[0], noise, data)
           for s in (1e-6, 2e-6)]
    assert (kls[0] > 0).all() and (kls[0] < 1e-7).all()
    torch.testing.assert_close(kls[1] / kls[0], torch.full_like(kls[0], 4.0), rtol=0.05, atol=0)


def test_policy_gradient_input_is_the_tangent_autograd_gradient_at_unit_rms():
    args, layout, state, meta, generator, noise, weights, data, gradient = setup_write()
    leaves = {k: v.detach().clone().requires_grad_() for k, v in weights.items()}
    objective = (data["outer_adv"] * meta.logp(leaves, data)).mean(1).sum()
    head = torch.autograd.grad(objective, leaves["head"])[0].unflatten(0, (AGENTS, ENVS)).mean(1)
    mu = state["wide"][:, 4 * 43:]
    expected = MW.tangent(mu, head)
    rms = layout.unflatten(gradient)
    got = rms["wide"][:, 4 * 43:]
    scale = got.flatten(1).norm(dim=1) / expected.flatten(1).norm(dim=1)  # unit rms is per agent
    torch.testing.assert_close(got, expected * scale[:, None, None], rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(gradient.square().mean(1), torch.ones(AGENTS, device="cuda"))
    assert ((got * mu).sum(-1).abs() < 1e-5).all()  # tangent


@pytest.mark.parametrize("memory", ["gru", "none", "attention"])
def test_meta_gradient_through_the_kept_graph_is_exact(memory):
    args, layout, state, meta, generator, noise, weights, data, gradient = setup_write(memory=memory)
    graphs, _ = MW.write_population(meta, state, gradient, data, noise, AGENTS)
    new_state = {name: torch.cat([g[name] for g in graphs]).detach() for name in state}
    next_noise = meta.draw_noise(AGENTS, generator)
    with torch.no_grad():
        next_weights = meta.sample(new_state, next_noise)
    next_data = rollout(meta, next_weights, seed=1)
    params = dict(meta.named_parameters())
    kept = MW.meta_gradient(meta, params, graphs, next_noise, next_data)
    assert kept[5].item() < 1e-5  # the kept graph's policy is the executed one
    fresh_graphs, _ = MW.write_population(meta, state, gradient, data, noise, AGENTS)
    fresh = MW.meta_gradient(meta, params, fresh_graphs, next_noise, next_data)
    torch.testing.assert_close(kept[0], fresh[0], rtol=0, atol=0)
    assert kept[1].item() == AGENTS
    assert kept[0].norm() > 0 and meta.flat.delta.weight.numel() > 0


def test_votes_are_unit_per_agent_and_agents_are_independent():
    args, layout, state, meta, generator, noise, weights, data, gradient = setup_write()
    params = dict(meta.named_parameters())
    graphs, _ = MW.write_population(meta, state, gradient, data, noise, AGENTS)
    mean, count, split, losses, norms, error = MW.meta_gradient(meta, params, graphs, noise, data)
    # with two agents the mean of two unit votes has norm sqrt((1 + cos) / 2)
    torch.testing.assert_close(mean.norm() ** 2, (1 + split) / 2, rtol=1e-4, atol=1e-6)
    # agent 0's vote ignores agent 1's rollout
    altered = {k: v.clone() for k, v in data.items()}
    altered["outer_adv"][ENVS:] = torch.randn_like(altered["outer_adv"][ENVS:])
    graphs, _ = MW.write_population(meta, state, gradient, data, noise, AGENTS)
    graphs_b, _ = MW.write_population(meta, state, gradient, data, noise, AGENTS)
    one = MW.meta_gradient(meta, params, graphs[:1], noise, data)[0]
    two = MW.meta_gradient(meta, params, graphs_b[:1], noise, altered)[0]
    torch.testing.assert_close(one, two, rtol=0, atol=0)


@pytest.mark.parametrize("routes", ["trunk", "elementwise"])
def test_single_routes_build_and_start_as_the_identity(routes):
    args, layout, state, meta, generator = build(gradient_routes=routes)
    assert hasattr(meta.flat, "gate") == (routes == "elementwise")
    assert hasattr(meta.flat, "gradient_in") == (routes == "trunk")
    memory, delta, _ = meta.flat(torch.randn(AGENTS, layout.weights, device="cuda"), {"memory": state["memory"]})
    assert not delta.any()


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


def test_compiled_end_to_end_run_meta_learns_exactly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 10
    args = MW.Args(exp_name="e2e", num_agents=2, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=True)
    run = Path(MW.main(args))
    scalars = read_scalars(run)
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    assert len(scalars["write/kl"]) == iterations
    assert scalars["meta/meta_steps"][-1][1] == iterations - 1
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
    # the first write is the identity; once the heads move every write lands at the budget
    kls = [v for _, v in scalars["write/kl"]]
    assert kls[0] < 1e-10 and all(0.005 <= v <= 0.02 for v in kls[2:])
    assert max(v for _, v in scalars["write/safeguard_fired"]) == 0.0
    lengths = scalars.get("charts/episodic_length", [])
    assert all(v == 1000.0 for _, v in lengths)
    assert len(list(tmp_path.glob("runs/*e2e_a1__*"))) == 1


# ---- v8: memory arms --------------------------------------------------------------------------------------------


def load_min():
    path = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer/ppo_continuous_action_mw_min_v1.py"
    spec = importlib.util.spec_from_file_location("mw_min_v1_for_v8", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gru_memory_is_mw_min_v1_bitwise():
    MIN = load_min()
    args, layout, state, meta, generator, noise, weights, data, gradient = setup_write()
    torch.manual_seed(0)
    theirs = MIN.MetaWriter(layout, MIN.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, writer_dim=64),
                            torch.zeros(ACT, device="cuda")).cuda()
    torch.manual_seed(0)
    fresh = MW.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    for (name, a), (other, b) in zip(fresh.state_dict().items(), theirs.state_dict().items()):
        assert name == other and torch.equal(a, b), name
    theirs.load_state_dict(meta.state_dict())
    ours, _ = MW.write_population(meta, state, gradient, data, noise, AGENTS)
    ref, _ = MIN.write_population(theirs, state, gradient, data, noise, AGENTS)
    for a, b in zip(ours, ref):
        for name in b:
            torch.testing.assert_close(a[name], b[name], rtol=0, atol=0, msg=name)


def test_memoryless_key_is_the_normalized_gradient_embedding():
    args, layout, state, meta, generator, noise, weights, data, gradient = setup_write(memory="none")
    assert not hasattr(meta.flat, "cell")
    with torch.no_grad():
        a, _, _ = meta.flat(gradient, {"memory": state["memory"]})
        b, _, _ = meta.flat(gradient, {"memory": torch.randn_like(state["memory"])})
        torch.testing.assert_close(a["memory"], b["memory"], rtol=0, atol=0)
        torch.testing.assert_close(a["memory"], meta.flat.norm(meta.flat.embed(gradient)), rtol=0, atol=0)


def attention_state(meta, state, gradient, data, writes=3, seed=0):
    """The attention state after `writes` pushes of perturbed gradients (no weight write)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    memory = {key: state[key] for key in meta.memory_keys}
    for _ in range(writes):
        g = gradient + 0.5 * torch.randn(gradient.shape, device="cuda", generator=gen)
        memory = {**memory, **MW.push_token(memory, g, torch.randn(AGENTS, device="cuda", generator=gen))}
    return memory


def test_push_token_shifts_the_history_and_marks_it_valid():
    args, layout, state, meta, generator, noise, weights, data, gradient = setup_write(memory="attention", history=4)
    memory = attention_state(meta, state, gradient, data, writes=2)
    assert memory["valid"].tolist() == [[0, 0, 1, 1]] * AGENTS
    again = {**memory, **MW.push_token(memory, gradient, torch.full((AGENTS,), 2.0, device="cuda"))}
    torch.testing.assert_close(again["history"][:, :-1], memory["history"][:, 1:], rtol=0, atol=0)
    torch.testing.assert_close(again["history"][:, -1], gradient, rtol=0, atol=0)
    torch.testing.assert_close(again["stats"][:, -1, 0], MW.symlog(torch.full((AGENTS,), 2.0, device="cuda")))
    torch.testing.assert_close(again["stats"][:, -1, 1], MW.symlog(2.0 - memory["rate"]))
    first = MW.push_token({key: state[key] for key in meta.memory_keys}, gradient, memory["rate"])
    assert not first["stats"][:, -1, 1].any()  # no change feature without a previous rollout


def test_attention_ignores_empty_slots_and_reads_every_valid_token():
    args, layout, state, meta, generator, noise, weights, data, gradient = setup_write(memory="attention", history=6)
    memory = attention_state(meta, state, gradient, data, writes=3)
    with torch.no_grad():
        base, _, attention = meta.flat(gradient, memory)
        garbage = {**memory, "history": memory["history"].clone(), "stats": memory["stats"].clone()}
        garbage["history"][:, :3] = torch.randn_like(garbage["history"][:, :3])
        garbage["stats"][:, :3] = 7.0
        empty, _, _ = meta.flat(gradient, garbage)
        torch.testing.assert_close(empty["memory"], base["memory"], rtol=0, atol=0)
        old = {**memory, "history": memory["history"].clone()}
        old["history"][:, 3] += 1.0  # the oldest valid token
        moved, _, _ = meta.flat(gradient, old)
        assert not torch.allclose(moved["memory"], base["memory"])
    assert attention.shape == (AGENTS, 2, 8, 6)
    torch.testing.assert_close(attention.sum(-1), torch.ones(AGENTS, 2, 8, device="cuda"))
    assert not attention[..., :3].any()
    entropy, mass, tokens = MW.attention_summary(attention, memory["valid"])
    assert tokens.item() == 3 and (entropy <= math.log(3) + 1e-5).all()
    torch.testing.assert_close(sum(mass.values()), torch.tensor(1.0, device="cuda"))


def test_attention_write_starts_as_the_identity_and_its_blocks_learn():
    args, layout, state, meta, generator = build(memory="attention", history=8)
    noise = meta.draw_noise(AGENTS, generator)
    with torch.no_grad():
        weights = meta.sample(state, noise)
    data = rollout(meta, weights)
    gradient = MW.policy_gradient(meta, weights, state, data, AGENTS)
    graphs, aux = MW.write_population(meta, state, gradient, data, noise, AGENTS)
    for k, new in enumerate(graphs):
        for name in MW.GROUPS:
            torch.testing.assert_close(new[name], state[name][k:k + 1], rtol=0, atol=0)
    perturb_heads(meta)
    graphs, _ = MW.write_population(meta, state, gradient, data, noise, AGENTS)
    params = dict(meta.named_parameters())
    mean = MW.meta_gradient(meta, params, graphs, noise, data)[0]
    grads = dict(zip(params, mean.split([p.numel() for p in params.values()])))
    for name in ("flat.blocks.0.qkv.weight", "flat.blocks.1.mlp.0.weight", "flat.age", "flat.stats_in.weight",
                 "flat.gradient_in.weight"):
        assert torch.isfinite(grads[name]).all() and grads[name].abs().sum() > 0, name


def test_compiled_attention_run_logs_attention_by_age(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 8
    args = MW.Args(exp_name="attn", num_agents=2, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=True, memory="attention", history=4,
                   attention_heads=4)
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
    assert [v for _, v in scalars["memory/tokens"]][-1] == 4.0
    ages = [tag for tag in scalars if tag.startswith("memory/attention_mass_age_")]
    assert "memory/attention_mass_age_0" in ages and len(ages) == 3
    assert scalars["memory/attention_entropy_l1"]
    assert scalars.get("meta/memory_agent_cosine") and scalars.get("meta/memory_step_cosine")
