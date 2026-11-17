import dataclasses
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.func import functional_call

from cleanrl.shared.host_population_actor import make_population_actor
from cleanrl.shared.pipelined_rollout import SplitObsNorm, SplitRewardNorm
from cleanrl.shared.ppo_loop import compute_gae
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.vector_norm import VectorObsNorm

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer/ppo_continuous_action_meta_writer_v11.py"
SPEC = importlib.util.spec_from_file_location("meta_writer_v11", MODULE_PATH)
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64


def build(**overrides):
    torch.manual_seed(0)
    args = MW.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, **overrides)
    layout = MW.Layout(OBS, 2 * ACT, 43)
    state = MW.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = MW.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    generator = torch.Generator(device="cuda").manual_seed(0)
    return args, layout, state, meta, generator


def rollout(done_rate=0.02, seed=0, ages=(0.25, 0.6)):
    rng = np.random.default_rng(seed)
    n = AGENTS * ENVS
    done = rng.random((STEPS, n)) < done_rate
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    return {
        "obs": randn(n, STEPS, OBS), "native": torch.rand(n, STEPS, ACT, device="cuda", generator=gen) * 0.98 + 0.01,
        "reward": randn(n, STEPS), "rtg": randn(n, STEPS), "adv": randn(n, STEPS),
        "start": torch.zeros(n, STEPS, device="cuda"), "end": torch.as_tensor(done.T, device="cuda").float(),
        "age": torch.rand(n, STEPS, device="cuda", generator=gen), "remaining": torch.rand(n, STEPS, device="cuda"),
        "lifetime_age": torch.tensor(ages, device="cuda"), "segments": MW.packed_segments(done, "cuda"),
        "agent_segments": [MW.packed_segments(done[:, k * ENVS:(k + 1) * ENVS], "cuda") for k in range(AGENTS)],
        "outer_adv": randn(n, STEPS),
    }


# ---- ported from v2/v3 ---------------------------------------------------------------------------------------


def test_initial_rows_are_unit_and_sampled_rows_stay_on_the_sphere():
    _, layout, state, meta, generator = build(noise_init=0.3)
    for name in ("narrow", "wide"):
        assert torch.allclose(state[name].norm(dim=-1), torch.ones(()).cuda(), atol=1e-6)
    weights = meta.sample(state, meta.draw_noise(AGENTS, generator))
    for key in ("first_gate", "first_up", "first_down", "second_gate", "second_up", "second_down", "head"):
        assert torch.allclose(weights[key].norm(dim=-1), torch.ones(()).cuda(), atol=1e-5)
    angle = torch.arccos((weights["second_gate"].unflatten(0, (AGENTS, ENVS))
                          * state["wide"][:, None, 43:86]).sum(-1).clamp(-1, 1))
    assert abs(angle.mean().item() - 0.3) < 0.03


def test_learned_backward_pass_is_exact_backprop_at_init():
    _, layout, state, meta, generator = build(noise_init=0.05)
    weights = meta.sample(state, meta.draw_noise(AGENTS, generator))
    data = rollout()
    act = meta.actor(weights, data["obs"])
    alpha, beta, _ = meta.policy(act, data["native"])
    z = torch.randn(AGENTS * ENVS, STEPS, 128, device="cuda")
    embedding = torch.randn(AGENTS * ENVS, layout.tokens, 16, device="cuda")
    deltas, residual = meta.backward_pass(weights, act, alpha, beta, data["native"], z, data["adv"], embedding)
    exact = MW.exact_deltas(meta, weights, data, AGENTS)
    assert residual.item() == 0.0
    for name in MW.GROUPS:
        learned = deltas[name].unflatten(0, (AGENTS, ENVS)).mean(1)
        torch.testing.assert_close(learned, exact[name], rtol=2e-4, atol=1e-7)


def test_fused_population_actor_matches_device_actor():
    _, layout, state, meta, generator = build(noise_init=0.1)
    weights = meta.sample(state, meta.draw_noise(AGENTS, generator))
    host = make_population_actor(AGENTS * ENVS, OBS, layout.logits, layout.hidden, MW.WIDTH)
    assert host.fused, host.fallback_reason
    host.load(weights)
    obs = np.random.default_rng(1).normal(size=(AGENTS * ENVS, OBS)).astype(np.float32)
    device = meta.actor(weights, torch.as_tensor(obs, device="cuda")[:, None])["y"][:, 0].cpu().numpy()
    np.testing.assert_allclose(host(obs), device, rtol=1e-4, atol=1e-5)


def test_packed_segments_cut_at_rollout_and_episode_starts():
    done = np.zeros((5, 2), dtype=bool)
    done[1, 0] = True
    done[4, 1] = True
    segments = MW.packed_segments(done, "cpu")
    assert segments["forward"][1].tolist() == [0, 2, 5, 10]
    assert segments["reverse"][1].tolist() == [0, 5, 8, 10]


def test_first_write_is_v9s_rowwise_adam_and_keeps_unit_rows():
    args, layout, state, meta, generator = build()
    deltas = {name: torch.randn_like(state[name]) for name in MW.GROUPS}
    new, _ = meta.rows(state, deltas, torch.zeros(AGENTS, device="cuda"))
    for name in ("narrow", "wide"):
        assert torch.allclose(new[name].norm(dim=-1), torch.ones(()).cuda(), atol=1e-6)
        direction = MW.tangent(state[name], deltas[name])
        expected = args.step_init * direction / direction.square().mean(-1, keepdim=True).sqrt()
        torch.testing.assert_close(new["angle"][:, layout.slices[name]], expected.norm(dim=-1), rtol=1e-4, atol=1e-7)
    # The scalar group's write is normalized across the group (a 1-vector's own RMS is a gradient-free sign).
    scalars = deltas["scalars"] / deltas["scalars"].square().mean((1, 2), keepdim=True).sqrt()
    torch.testing.assert_close(new["scalars"] - state["scalars"], args.step_init * scalars, rtol=1e-4, atol=1e-6)


def execute(meta, state, noise, data, drift=0.0):
    history = []
    for eps, d in zip(noise, data):
        rule = {name: p.detach().clone() for name, p in meta.named_parameters()}
        with torch.no_grad():
            new, _ = meta.step(state, meta.sample(state, eps), d)
            for p in meta.parameters():
                p.add_(drift * torch.randn_like(p))
        history.append((state, eps, d, rule))
        state = new
    return history, state


def recompute(meta, history):
    leaves = [{name: value.detach().requires_grad_() for name, value in entry[3].items()} for entry in history]
    state = history[0][0]
    for (_, eps, d, _), leaf in zip(history, leaves):
        state = functional_call(meta, leaf, (state, meta.sample(state, eps), d))[0]
    return state, leaves


def test_snapshots_recompute_the_executed_writes_after_the_rule_moved():
    _, layout, state, meta, generator = build()
    data = [rollout(seed=s) for s in range(3)]
    noise = [meta.draw_noise(AGENTS, generator) for _ in data]
    history, executed = execute(meta, state, noise[:2], data[:2], drift=0.02)
    recomputed, leaves = recompute(meta, history)
    for name in MW.GROUPS:
        torch.testing.assert_close(recomputed[name], executed[name], rtol=1e-4, atol=1e-6)
    logp = meta.logp(meta.sample(recomputed, noise[2]), data[2])
    (-(data[2]["outer_adv"] * logp).mean()).backward()
    for index, leaf in enumerate(leaves):
        names = ["backward_pass.credit.weight", "backward_pass.logit_rule.out.weight"]
        # The last write's memory only reaches later writes (v11's controls do not read it).
        names += ["reader.embed.weight"] if index == len(leaves) - 1 else ["rows.cell.weight_ih"]
        for name in names:
            grad = leaf[name].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, (index, name)


def test_compiled_rule_under_snapshots_matches_eager_without_recompiling():
    _, layout, state, meta, generator = build()
    data = [rollout(seed=s) for s in range(4)]
    noise = [meta.draw_noise(AGENTS, generator) for _ in data]
    history, _ = execute(meta, state, noise[:3], data[:3], drift=0.02)
    eager, _ = recompute(meta, history)
    meta.backward_pass = torch.compile(meta.backward_pass, dynamic=False)
    meta.rows = torch.compile(meta.rows, dynamic=False)
    meta.actor = torch.compile(MW.actor_forward, dynamic=False)
    history = [(s, e, d, {name.replace("backward_pass.", "backward_pass._orig_mod.")
                          .replace("rows.", "rows._orig_mod.", 1): v for name, v in rule.items()})
               for s, e, d, rule in history]
    assert set(history[0][3]) == set(dict(meta.named_parameters()))
    for _ in range(2):
        compiled, _ = recompute(meta, history)
        meta.logp(meta.sample(compiled, noise[3]), data[3]).sum().backward()
    for name in MW.GROUPS:
        torch.testing.assert_close(compiled[name], eager[name], rtol=0.0, atol=5e-4)
    torch._dynamo.utils.counters["stats"]["unique_graphs"] = 0
    compiled, _ = recompute(meta, history)
    meta.logp(meta.sample(compiled, noise[3]), data[3]).sum().backward()
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 0, "snapshots must not recompile"


def test_steps_to_cut_counts_through_time_limits_and_the_rollout_end():
    truncated = np.zeros((5, 2), dtype=bool)
    truncated[1, 0] = True
    assert MW.steps_to_cut(truncated)[:, 0].tolist() == [2, 1, 3, 2, 1]
    assert MW.steps_to_cut(truncated)[:, 1].tolist() == [5, 4, 3, 2, 1]


def test_weight_noise_is_antithetic_within_each_agent():
    _, _, _, meta, generator = build()
    for value in meta.draw_noise(AGENTS, generator).values():
        torch.testing.assert_close(value[:, :ENVS // 2], -value[:, ENVS // 2:])


def test_rule_credit_matches_a_per_env_reference():
    rng = np.random.default_rng(0)
    steps, agents, envs, gamma, horizon = 40, 2, 3, 0.9, 10
    n = agents * envs
    rewards = rng.normal(size=(steps, n))
    terms = rng.random((steps, n)) < 0.03
    truncs = (rng.random((steps, n)) < 0.05) & ~terms
    cuda = lambda x: torch.as_tensor(x, dtype=torch.float32, device="cuda")  # noqa: E731
    rtg, adv = MW.rule_credit(cuda(rewards), cuda(terms), cuda(truncs), truncs, compute_gae, agents,
                              gamma, horizon)

    def returns_to_go(tail):
        out, following = np.zeros((n, steps)), np.zeros(n)
        for t in range(steps - 1, -1, -1):
            for e in range(n):
                if terms[t, e]:
                    following[e] = rewards[t, e]
                elif truncs[t, e] or t == steps - 1:
                    following[e] = rewards[t, e] + gamma * tail[e]
                else:
                    following[e] = rewards[t, e] + gamma * following[e]
                out[e, t] = following[e]
        return out

    first = returns_to_go(np.zeros(n))
    complete = MW.steps_to_cut(truncs).T >= horizon
    tail = np.repeat([first[k * envs:(k + 1) * envs][complete[k * envs:(k + 1) * envs]].mean()
                      for k in range(agents)], envs)
    expected = returns_to_go(tail)
    for k in range(agents):
        mine = expected[k * envs:(k + 1) * envs]
        others = (mine.sum(0, keepdims=True) - mine) / (envs - 1)
        loo = mine - others
        np.testing.assert_allclose(adv[k * envs:(k + 1) * envs].cpu(), loo / np.sqrt((loo ** 2).mean()), rtol=1e-4,
                                   atol=1e-5)
        np.testing.assert_allclose(rtg[k * envs:(k + 1) * envs].cpu(), mine / np.sqrt((mine ** 2).mean()),
                                   rtol=1e-4, atol=1e-5)


def test_outer_advantage_is_gae_standardized_per_agent_in_env_major_layout():
    gen = torch.Generator(device="cuda").manual_seed(0)
    steps, agents, envs = 30, 2, 3
    n = agents * envs
    r = lambda: torch.randn(steps, n, device="cuda", generator=gen)  # noqa: E731
    rewards, values, zeros = r(), r(), torch.zeros(steps, n, device="cuda")
    tail = torch.randn(n, device="cuda", generator=gen)
    adv, returns = MW.outer_advantage(compute_gae, rewards, values, zeros, zeros, zeros, tail, 0.99,
                                      0.95, agents)
    raw, raw_returns = compute_gae(rewards, values, zeros, zeros, zeros, tail, 0.99, 0.95)
    torch.testing.assert_close(returns, raw_returns)
    for k in range(agents):
        mine = raw[:, k * envs:(k + 1) * envs].T  # (envs, T): env-major, as the rule's data
        torch.testing.assert_close(adv[k * envs:(k + 1) * envs], (mine - mine.mean()) / (mine.std() + 1e-8))


def test_rule_component_maps_every_rule_parameter_compiled_or_not():
    _, _, _, meta, _ = build()
    names = [name for name, _ in meta.named_parameters()]
    assert {MW.rule_component(name) for name in names} == {"credit", "reader", "local_rules", "row_optimizer"}
    meta.backward_pass = torch.compile(meta.backward_pass, dynamic=False)
    meta.rows = torch.compile(meta.rows, dynamic=False)
    compiled = [name for name, _ in meta.named_parameters()]
    assert [MW.rule_component(name) for name in compiled] == [MW.rule_component(name) for name in names]


# ---- v9: lifetimes -------------------------------------------------------------------------------------------


def test_stagger_cuts_first_lifetimes_to_even_stages_then_runs_full_ones():
    lifetime, per_iteration, slots = 1_000_000, 16 * 1024, 16
    schedule = MW.LifetimeSchedule(slots, lifetime, per_iteration, warmup=1, stagger=True)
    full = lifetime // per_iteration
    assert schedule.full == full == 61
    expected = [min(full, max(2, math.floor((k + 1) * lifetime / (slots * per_iteration) + 0.5))) for k in range(slots)]
    assert schedule.length.tolist() == expected and expected[-1] == full and expected[0] == 4
    ends = [[] for _ in range(slots)]
    for iteration in range(1, 3 * full + 1):
        for slot in np.flatnonzero(schedule.advance()):
            ends[slot].append(iteration)
    for k in range(slots):
        assert ends[k][0] == expected[k]
        assert np.all(np.diff(ends[k]) == full)  # every later lifetime is full
    # After every first lifetime, the slots' stages are spread over the whole lifetime.
    stages = np.sort(schedule.iteration)
    assert stages.max() - stages.min() > 0.8 * full and len(set(stages.tolist())) >= slots - 2
    deployed = MW.LifetimeSchedule(4, 8_000_000, per_iteration, warmup=1, stagger=False)
    assert deployed.length.tolist() == [488] * 4 and deployed.warming.all()


def test_milestones_fire_once_per_lifetime_and_the_last_only_for_full_lifetimes():
    schedule = MW.LifetimeSchedule(2, 8 * 100, 100, warmup=1, stagger=True)  # slot 0 cut to 4 of 8 iterations
    seen = []
    for _ in range(16):
        seen += [(slot, fraction, int(schedule.index[slot])) for slot, fraction in schedule.milestones()]
        schedule.advance()
    slot0 = [(f, i) for s, f, i in seen if s == 0]
    assert slot0 == [(0.125, 0), (0.25, 0), (0.5, 0), (0.125, 1), (0.25, 1), (0.5, 1), (1.0, 1),
                     (0.125, 2), (0.25, 2), (0.5, 2), (1.0, 2)][:len(slot0)]
    assert (1.0, 0) not in slot0  # the cut first lifetime never reaches a full lifetime's end
    assert MW.milestone_label(0.125, 1_000_000) == "0.125M" and MW.milestone_label(1.0, 8_000_000) == "8M"


def test_warmup_resets_leave_each_env_at_its_phase_offset():
    horizon, steps = 1000, 1024
    offsets = MW.compute_phase_offsets(16, horizon, 3)
    warmup = math.ceil(horizon / steps)
    reset_after = MW.warmup_reset_steps(offsets, warmup, steps)
    assert np.all((0 <= reset_after) & (reset_after < warmup * steps))
    # Transitions after the reset, through the end of warmup, are the env's age when recording starts.
    np.testing.assert_array_equal(warmup * steps - 1 - reset_after, offsets)


def test_lifetime_age_is_absolute_and_extrapolates_past_the_meta_trained_horizon():
    steps = np.array([0, 16384, 1_000_000, 2_000_000, 8_000_000, 16_000_000])
    age = MW.lifetime_age(steps)
    assert age[0] == 0.0 and abs(age[4].item() - 1.0) < 1e-6
    assert torch.all(age.diff() > 0) and torch.all(age.diff()[2:] < age.diff()[1])  # smooth, compressive
    # The feature depends on steps alone, never on lifetime_steps or total_timesteps.
    schedule = MW.LifetimeSchedule(1, 1_000_000, 16384, warmup=1, stagger=False)
    for _ in range(3):
        schedule.advance()
    assert MW.lifetime_age(schedule.steps)[0] == MW.lifetime_age(3 * 16384)
    for _ in range(schedule.full - 3):
        schedule.advance()
    assert schedule.steps[0] == 0 and MW.lifetime_age(schedule.steps)[0] == 0.0  # a new lifetime starts young


def test_rule_reads_each_agents_own_lifetime_age():
    _, layout, state, meta, generator = build()
    noise = meta.draw_noise(AGENTS, generator)
    with torch.no_grad():
        weights = meta.sample(state, noise)
        base, _ = meta.step(state, weights, rollout(ages=(0.1, 0.1)))
        moved, _ = meta.step(state, weights, rollout(ages=(0.1, 0.9)))
    torch.testing.assert_close(moved["memory"][0], base["memory"][0], rtol=0, atol=0)
    assert (moved["memory"][1] - base["memory"][1]).abs().max() > 1e-4


def test_meta_critic_rows_are_unit_and_it_reads_the_lifetime_age():
    critic = MW.MetaCritic(OBS).cuda()
    for branch in (critic.first, critic.second):
        assert torch.allclose(branch.gate.weight.norm(dim=1), torch.ones(()).cuda(), atol=1e-6)
        assert torch.allclose(branch.down.weight.norm(dim=0), torch.ones(()).cuda(), atol=1e-6)
    obs = torch.randn(5, OBS, device="cuda")
    young, old = critic(obs, torch.full((5, 1), -1.0, device="cuda")), critic(obs, torch.ones(5, 1, device="cuda"))
    assert young.shape == (5,) and (young - old).abs().max() > 0


def test_lifetime_seeds_draw_fresh_reproducible_actors_without_touching_global_rng():
    _, layout, _, _, _ = build()
    args = MW.Args()
    seeds = [MW.lifetime_seed(1, slot, life) for slot, life in ((0, 0), (0, 1), (1, 0))]
    assert len(set(seeds)) == 3
    torch.manual_seed(123)
    before = torch.get_rng_state()
    a = MW.initial_state(layout, args, "cuda", seeds)
    assert torch.equal(torch.get_rng_state(), before)
    b = MW.initial_state(layout, args, "cuda", seeds[:1])
    torch.testing.assert_close(a["wide"][:1], b["wide"], rtol=0, atol=0)
    assert (a["wide"][0] - a["wide"][1]).abs().max() > 0.1


def test_replace_slots_resets_only_the_ended_agents_full_state():
    args, layout, state, meta, generator = build()
    deltas = {name: torch.randn_like(state[name]) for name in MW.GROUPS}
    moved, _ = meta.rows(state, deltas, torch.zeros(AGENTS, device="cuda"))
    fresh = MW.initial_state(layout, args, "cuda", [99])
    replaced = MW.replace_slots(moved, fresh, [1])
    assert replaced.keys() == moved.keys() == fresh.keys()
    for name in replaced:  # memory, log_step, log_sigma, moments, masses, angle and the actor itself
        torch.testing.assert_close(replaced[name][0], moved[name][0], rtol=0, atol=0)
        torch.testing.assert_close(replaced[name][1], fresh[name][0], rtol=0, atol=0)


def test_slot_normalizer_reset_routes_across_groups_and_matches_a_fresh_normalizer():
    rng = np.random.default_rng(0)
    obs_norm, rew_norm = SplitObsNorm([8, 8], (OBS,)), SplitRewardNorm([8, 8], 0.99)
    for _ in range(30):
        obs_norm.normalize(rng.normal(size=(16, OBS)).astype(np.float32))
        rew_norm.normalize(rng.normal(size=16), np.zeros(16, dtype=bool))
    before = obs_norm.means.copy()
    rows = slice(4, 12)  # a slot straddling both groups
    MW.reset_normalizer_rows(obs_norm, rows)
    MW.reset_normalizer_rows(rew_norm, rows)
    fresh = VectorObsNorm(8, (OBS,))
    np.testing.assert_array_equal(obs_norm.means[rows], fresh.means)
    np.testing.assert_array_equal(obs_norm.variances[rows], fresh.variances)
    np.testing.assert_array_equal(obs_norm.counts[rows], fresh.counts)
    np.testing.assert_array_equal(rew_norm.returns[rows], 0.0)
    np.testing.assert_array_equal(rew_norm.variances[rows], 1.0)
    np.testing.assert_array_equal(obs_norm.means[:4], before[:4])
    np.testing.assert_array_equal(obs_norm.means[12:], before[12:])


def test_meta_gradient_chain_never_crosses_a_lifetime_boundary():
    keep = [np.array([True, True]), np.array([False, True]), np.array([True, True]), np.array([True, False])]
    assert MW.chain_start(keep, 0) == 2  # the reset after write 1 cut agent 0's chain
    assert MW.chain_start(keep, 1) is None  # agent 1's newest write was overwritten: no meta-gradient
    assert MW.chain_start(keep[:3], 1) == 0 and MW.chain_start([], 0) is None


def test_agent_slices_reproduce_the_population_write():
    _, layout, state, meta, generator = build()
    noise, data = meta.draw_noise(AGENTS, generator), rollout()
    rule = {name: p.detach() for name, p in meta.named_parameters()}
    with torch.no_grad():
        population, _ = functional_call(meta, rule, (state, meta.sample(state, noise), data))
        for agent in range(AGENTS):
            sliced, _ = functional_call(meta, rule, (MW.agent_rows(state, agent), meta.sample(
                MW.agent_rows(state, agent), MW.agent_rows(noise, agent)), MW.agent_data(data, agent, ENVS)))
            for name in MW.GROUPS:
                torch.testing.assert_close(sliced[name][0], population[name][agent], rtol=1e-4, atol=1e-5)


def test_agent_meta_gradient_is_that_agents_share_of_the_population_gradient():
    _, layout, state, meta, generator = build()
    data = [rollout(seed=s) for s in range(3)]
    noise = [meta.draw_noise(AGENTS, generator) for _ in data]
    history, executed = execute(meta, state, noise[:2], data[:2], drift=0.02)
    entries = [MW.Write(s, e, d, rule, np.ones(AGENTS, dtype=bool)) for s, e, d, rule in history]
    now = dict(data[2])
    with torch.no_grad():
        now["exec_logp"] = meta.logp(meta.sample(executed, noise[2]), data[2])
    recomputed, leaves = recompute(meta, history)
    logp = meta.logp(meta.sample(recomputed, noise[2]), data[2])
    population = -(data[2]["outer_adv"] * logp).reshape(AGENTS, ENVS * STEPS).mean(1)
    expected_by_agent, flats = [], []
    for agent in range(AGENTS):
        loss, error, flat = MW.agent_meta_gradient(meta, entries, agent, noise[2], now, ENVS)
        grads = torch.autograd.grad(population[agent], [leaf[n] for leaf in leaves for n in leaves[0]],
                                    retain_graph=True, allow_unused=True)
        names = list(leaves[0])
        expected = torch.cat([sum(g for g in grads[j::len(names)] if g is not None).reshape(-1)
                              for j in range(len(names))])
        # Batched here, sliced in the trainer: bf16 kernels of different shapes (and autotuned configs) round
        # differently (~2e-3), far inside the drop tolerance. The trainer executes per agent, which makes the
        # executed and recomputed chains the same kernels.
        torch.testing.assert_close(loss, population[agent].detach(), rtol=2e-3, atol=1e-6)
        assert error.item() < MW.Args().recompute_tolerance / 5
        # bf16 rules round differently at A=1 and A=2 shapes, so agreement is ~0.998, not exact.
        assert torch.cosine_similarity(flat, expected, dim=0) > 0.995
        torch.testing.assert_close(flat.norm(), expected.norm(), rtol=2e-2, atol=0)
        expected_by_agent.append(expected)
        flats.append(flat)
    # Discriminating: an agent's slice does not match the other agent's share.
    assert torch.cosine_similarity(flats[0], expected_by_agent[1], dim=0) < 0.9


def test_per_agent_normalization_gives_every_valid_agent_one_vote():
    gen = torch.Generator().manual_seed(0)
    flat = torch.randn(4, 50, generator=gen)
    flat[2] *= 1e5  # a burst
    valid = torch.tensor([True, True, True, False])
    odd = torch.tensor([False, True, False, True])
    mean, count, split, norms = MW.combine_agent_gradients(flat, valid, odd)
    units = flat / flat.norm(dim=1, keepdim=True)
    torch.testing.assert_close(mean, units[:3].mean(0))
    assert count.item() == 3 and torch.allclose(norms, flat.norm(dim=1))
    torch.testing.assert_close(split, torch.cosine_similarity(units[0] + units[2], units[1], dim=0))
    scaled = flat.clone()
    scaled[0] *= 1e-3
    torch.testing.assert_close(MW.combine_agent_gradients(scaled, valid, odd)[0], mean)  # scale-free
    assert mean.norm() <= 1.0 + 1e-6
    _, none, _, _ = MW.combine_agent_gradients(flat, torch.zeros(4, dtype=torch.bool), odd)
    assert none.item() == 0
    poisoned = flat.clone()
    poisoned[3, 0], poisoned[1, 0] = float("nan"), float("inf")  # dropped, and nonfinite despite passing
    mean, count, _, _ = MW.combine_agent_gradients(poisoned, valid, odd)
    assert count.item() == 2 and torch.isfinite(mean).all()
    torch.testing.assert_close(mean, (units[0] + units[2]) / 2)
    zero = torch.zeros(2, 50)
    mean, count, _, _ = MW.combine_agent_gradients(zero, torch.ones(2, dtype=torch.bool), odd[:2])
    assert torch.equal(mean, torch.zeros(50)) and count.item() == 2


def test_checkpoint_round_trip_restores_rule_optimizers_and_critic(tmp_path):
    args, layout, state, meta, generator = build()
    optimizer = torch.optim.Adam(meta.parameters(), lr=1e-3)
    critic = MW.MetaCritic(OBS).cuda()
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)
    for parameter in list(meta.parameters()) + list(critic.parameters()):
        parameter.grad = torch.randn_like(parameter)
    optimizer.step()
    critic_optimizer.step()
    meta.rows = torch.compile(meta.rows, dynamic=False)  # saved names must not carry _orig_mod
    path = str(tmp_path / "rule.pt")
    es_theta = torch.randn(3, 4, args.es_basis, device="cuda", requires_grad=True)
    es_optimizer = torch.optim.Adam([es_theta], lr=1e-3)
    es_theta.grad = torch.randn_like(es_theta)
    es_optimizer.step()
    MW.save_checkpoint(path, {"rule": MW.rule_state_dict(meta), "meta_optimizer": optimizer.state_dict(),
                              "critic": critic.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
                              "es_theta": es_theta.detach().clone(), "es_optimizer": es_optimizer.state_dict(),
                              "lifetime_steps": 1_000_000, "meta_steps": 1, "args": vars(args)})
    assert not (tmp_path / "rule.pt.tmp").exists()
    _, _, _, other, _ = build(model_dim=128)
    with torch.no_grad():
        for parameter in other.parameters():
            parameter.add_(1.0)
    other_optimizer = torch.optim.Adam(other.parameters(), lr=1e-3)
    other_critic = MW.MetaCritic(OBS).cuda()
    other_critic_optimizer = torch.optim.Adam(other_critic.parameters(), lr=1e-3)
    other_theta = torch.zeros(3, 4, args.es_basis, device="cuda", requires_grad=True)
    other_es_optimizer = torch.optim.Adam([other_theta], lr=1e-3)
    with pytest.raises(ValueError, match="directions"):
        MW.load_checkpoint(path, other, other_optimizer, other_critic, other_critic_optimizer, other_theta,
                           other_es_optimizer, dataclasses.replace(args, directions="bfb"), "cuda")
    deploy = dataclasses.replace(args, meta_learning_rate=7e-6, critic_learning_rate=3e-4, es_learning_rate=2e-4,
                                 total_timesteps=1)
    saved = MW.load_checkpoint(path, other, other_optimizer, other_critic, other_critic_optimizer, other_theta,
                               other_es_optimizer, deploy, "cuda")
    torch.testing.assert_close(other_theta.detach(), es_theta.detach(), rtol=0, atol=0)
    assert other_es_optimizer.param_groups[0]["lr"] == 2e-4
    assert saved["lifetime_steps"] == 1_000_000
    for (name, a), (_, b) in zip(MW.rule_state_dict(meta).items(), MW.rule_state_dict(other).items()):
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=name)
    for a, b in zip(critic.parameters(), other_critic.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    moments = optimizer.state_dict()["state"][0]["exp_avg"]
    torch.testing.assert_close(other_optimizer.state_dict()["state"][0]["exp_avg"], moments, rtol=0, atol=0)
    assert other_optimizer.param_groups[0]["lr"] == 7e-6 and other_critic_optimizer.param_groups[0]["lr"] == 3e-4


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    events.Reload()
    return {tag: [(e.step, e.value) for e in events.Scalars(tag)] for tag in events.Tags()["scalars"]}


def assert_same_checkpoint(actual, expected, path="checkpoint"):
    """Exact equality of two saved checkpoints, tensors bitwise, except the run's own args."""
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=path)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            if (path, key) != ("checkpoint", "args"):
                assert_same_checkpoint(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for index, (a, e) in enumerate(zip(actual, expected)):
            assert_same_checkpoint(a, e, f"{path}[{index}]")
    else:
        assert actual == expected, path


def test_meta_training_resets_slots_and_deployment_runs_the_saved_rule(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    common = dict(num_agents=2, num_envs=4, num_steps=256, env_threads=2, compile=False, checkpoint_interval=4,
                  diagnostic_interval=3, critic_epochs=2)
    # Warmup is ceil(1000 / 256) = 4 iterations; lifetimes are 8. The two slots are one ES pair at one stage,
    # so neither first lifetime is cut.
    train = MW.Args(exp_name="train", lifetime_steps=8 * 4 * 256, total_timesteps=20 * 4 * 256, overlap_meta=True,
                    **common)
    run = Path(MW.main(train))
    saved = torch.load(run / "rule.pt", weights_only=True)
    assert saved["iteration"] == 20 and saved["lifetime_steps"] == 8 * 4 * 256
    assert saved["completed_lifetimes"] == 4  # both slots at 8 and 16
    # The pair's second lifetime (iterations 9-16, recorded 13-16) is a full one: ES stepped the base offsets.
    assert saved["es_theta"].abs().sum() > 0 and saved["es_optimizer"]["state"][0]["step"] > 0
    untrained = torch.load(run / "rule_init.pt", weights_only=True)
    assert untrained["meta_steps"] == 0 and untrained["iteration"] == 0
    assert any(not torch.equal(untrained["rule"][name], value) for name, value in saved["rule"].items())
    scalars = read_scalars(run)
    slot1 = read_scalars(next(tmp_path.glob("runs/*train_a1__*")))
    assert len(list(tmp_path.glob("runs/*train*"))) == 2  # one writer per slot, reused across its lifetimes
    assert [v for _, v in slot1["charts/lifetime_index"]] == [0.0, 1.0, 2.0]
    assert scalars["meta/completed_lifetimes"][-1][1] == 4
    assert max(v for _, v in scalars["meta/meta_steps"]) > 0
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    # Slot 0 lives iterations 1-8, 9-16, 17-20, each opening with 4 warmup iterations of 1024 slot steps.
    warmup_iterations = {1, 2, 3, 4, 9, 10, 11, 12, 17, 18, 19, 20}
    lengths = scalars["charts/episodic_length"]
    assert lengths and all(v == 1000.0 for _, v in lengths)  # no forced partial episode is ever logged
    assert all(math.ceil(step / 1024) not in warmup_iterations for step, _ in lengths)
    assert any(tag.startswith("meta_train/lifetime_return_at_") for tag in scalars)
    assert max(v for _, v in scalars["es/valid_pairs"]) == 1.0 and "es/window_snr" in scalars
    # Every history entry pairs with the weights that ran, across both lifetime resets: the recomputed
    # chains reproduce the executed policies, and nothing is rejected.
    assert max(v for _, v in scalars["meta/recompute_logp_error_max"]) < 1e-3
    assert max(v for _, v in scalars["meta/recompute_rejected"]) == 0.0

    # Overlapping the meta update with the next rollout is a scheduling choice only: the same rule, critic,
    # optimizer states and counters, bit for bit.
    serial = Path(MW.main(dataclasses.replace(train, exp_name="serial", overlap_meta=False)))
    assert_same_checkpoint(torch.load(serial / "rule.pt", weights_only=True), saved)

    deploy = MW.Args(exp_name="deploy", rule_checkpoint=str(run / "rule.pt"), total_timesteps=12 * 4 * 256,
                     meta_learning_rate=0.0, **common)
    deployed = Path(MW.main(deploy))
    after = torch.load(deployed / "rule.pt", weights_only=True)
    assert after["completed_lifetimes"] == 0 and after["lifetime_steps"] == saved["lifetime_steps"]
    torch.testing.assert_close(after["es_theta"], saved["es_theta"], rtol=0, atol=0)  # deployment runs ES-free
    for name, value in saved["rule"].items():  # lr 0: the deployed rule is exactly the loaded one
        torch.testing.assert_close(after["rule"][name], value, rtol=0, atol=0, msg=name)
    past = [v for _, v in read_scalars(deployed)["deploy/past_meta_trained_horizon"]]
    assert past[:8] == [0.0] * 8 and past[8:] == [1.0] * 4  # the trained horizon is 8 iterations



def test_compiled_overlap_matches_compiled_serial(tmp_path, monkeypatch):
    # Overlapped, the compiled differentiable graphs run on the worker thread and the no-grad ones (with the
    # CUDA-graphed GAE scans) on the main thread.
    monkeypatch.chdir(tmp_path)
    args = MW.Args(exp_name="overlap", num_agents=2, num_envs=4, num_steps=256, env_threads=2, compile=True,
                   compile_mode="reduce-overhead", overlap_meta=True, checkpoint_interval=4, diagnostic_interval=3,
                   critic_epochs=2, lifetime_steps=6 * 4 * 256, total_timesteps=9 * 4 * 256)
    overlapped = torch.load(Path(MW.main(args)) / "rule.pt", weights_only=True)
    assert overlapped["meta_steps"] > 0 and overlapped["completed_lifetimes"] == 2
    serial = Path(MW.main(dataclasses.replace(args, exp_name="serial", overlap_meta=False)))
    assert_same_checkpoint(torch.load(serial / "rule.pt", weights_only=True), overlapped)


# ---- v11: lifetime ES over the controls, direction-only trunk, CRN pairs -------------------------------------


def test_controls_are_the_offsets_alone_and_no_rule_parameter_reaches_them():
    args, layout, state, meta, generator = build()
    offsets = torch.randn_like(state["control_offsets"])
    state = dict(state, control_offsets=offsets)
    deltas = {name: torch.randn_like(state[name]) for name in MW.GROUPS}
    age = torch.tensor([0.0, 0.3], device="cuda")
    new, decay = meta.rows(state, deltas, age)
    assert not new["log_step"].requires_grad and not new["log_sigma"].requires_grad and not decay.requires_grad
    # Expected controls: piecewise-linear in age over [0, age_span], per group.
    span = MW.lifetime_age(args.lifetime_steps).item()
    for agent, a in enumerate(age.tolist()):
        u = min(a / span, 1.0) * (args.es_basis - 1)
        weights = torch.clamp(1.0 - (u - torch.arange(args.es_basis, device="cuda")).abs(), min=0.0)
        for g, name in enumerate(MW.GROUPS):
            c = (offsets[agent, g] * weights).sum(-1)
            rows = layout.slices[name]
            expected = math.log(args.step_init) + args.control_range * torch.tanh(c[0])
            torch.testing.assert_close(new["log_step"][agent, rows], expected.expand(rows.stop - rows.start))
            expected = math.log(args.noise_init) + args.control_range * torch.tanh(c[2])
            torch.testing.assert_close(new["log_sigma"][agent, rows], expected.expand(rows.stop - rows.start))
    # Moving every rule parameter leaves the controls exactly where the offsets put them.
    with torch.no_grad():
        for parameter in meta.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    moved, moved_decay = meta.rows(state, deltas, age)
    for key in ("log_step", "log_sigma"):
        torch.testing.assert_close(moved[key], new[key], rtol=0, atol=0)
    torch.testing.assert_close(moved_decay, decay, rtol=0, atol=0)
    assert moved["control_offsets"] is offsets


def test_age_basis_holds_its_last_knot_past_the_meta_trained_span():
    knots = torch.arange(4.0)
    span = torch.tensor(0.5)
    weights = MW.age_basis(torch.tensor([0.0, 0.25, 0.5, 0.9]), span, knots)
    torch.testing.assert_close(weights.sum(1), torch.ones(4))
    torch.testing.assert_close(weights[0], torch.tensor([1.0, 0, 0, 0]))
    torch.testing.assert_close(weights[1], torch.tensor([0, 0.5, 0.5, 0]))
    torch.testing.assert_close(weights[2], weights[3])  # deployment past the span keeps the last controls


def test_write_size_is_the_controls_alone_whatever_the_delta_scale():
    _, layout, state, meta, generator = build()
    deltas = {name: torch.randn_like(state[name]) for name in MW.GROUPS}
    # Any positive scale per sphere row; one per agent for the scalar group, which is normalized as a whole.
    scale = {name: torch.rand(*state[name].shape[:2], 1, device="cuda") * 100 + 0.01 for name in MW.GROUPS}
    scale["scalars"] = scale["scalars"][:, :1]
    age = torch.zeros(AGENTS, device="cuda")
    first, _ = meta.rows(state, deltas, age)
    second, _ = meta.rows(state, {name: deltas[name] * scale[name] for name in MW.GROUPS}, age)
    for name in MW.GROUPS:
        torch.testing.assert_close(second[name], first[name], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(second[f"{name}_momentum"], first[f"{name}_momentum"], rtol=1e-5, atol=1e-6)
    # ... and a second write with the momentum built up stays the same too.
    third, _ = meta.rows(first, deltas, age)
    fourth, _ = meta.rows(second, {name: deltas[name] * scale[name] * 3 for name in MW.GROUPS}, age)
    for name in MW.GROUPS:
        torch.testing.assert_close(fourth[name], third[name], rtol=1e-5, atol=1e-6)


def test_truncated_meta_gradient_has_no_path_to_the_es_offsets():
    _, layout, state, meta, generator = build()
    offsets = torch.randn_like(state["control_offsets"]).requires_grad_()
    state = dict(state, control_offsets=offsets)
    data = [rollout(seed=s) for s in range(3)]
    noise = [meta.draw_noise(AGENTS, generator) for _ in data]
    history, _ = execute(meta, state, noise[:2], data[:2])
    recomputed, leaves = recompute(meta, history)
    logp = meta.logp(meta.sample(recomputed, noise[2]), data[2])
    loss = -(data[2]["outer_adv"] * logp).mean()
    # The offsets do shape the write (a gradient exists in principle) -- the rule just owns no parameter on it.
    assert torch.autograd.grad(loss, offsets, retain_graph=True)[0].abs().sum() > 0
    names = {name for name, _ in meta.named_parameters()}
    assert not any("controls" in name for name in names)


def test_paired_weight_noise_is_shared_within_pairs_and_antithetic_within_agents():
    _, _, _, meta, generator = build()
    noise = meta.draw_noise(4, generator, paired=True)
    for name in MW.GROUPS:
        torch.testing.assert_close(noise[name][0], noise[name][1], rtol=0, atol=0)
        torch.testing.assert_close(noise[name][2], noise[name][3], rtol=0, atol=0)
        assert (noise[name][0] - noise[name][2]).abs().max() > 0.1
        torch.testing.assert_close(noise[name][:, ENVS // 2:], -noise[name][:, :ENVS // 2], rtol=0, atol=0)


def test_pair_offsets_and_es_estimate_are_the_unbiased_antithetic_estimator():
    base, eps = torch.randn(3, 2, 4, 4), torch.randn(3, 2, 4, 4)
    offsets = MW.pair_offsets(base, eps, 0.1)
    torch.testing.assert_close(offsets[0::2], base + 0.1 * eps)
    torch.testing.assert_close(offsets[1::2], base - 0.1 * eps)
    # A quadratic lifetime return plus common noise (CRN) and independent noise: the estimator's mean is the
    # gradient at the base (central differences are exact on quadratics; E[eps eps^T] = I does the rest).
    gen = torch.Generator().manual_seed(0)
    dim, pairs, draws, sigma = 6, 8, 40000, 0.1
    g = torch.randn(dim, generator=gen, dtype=torch.float64)
    h = torch.randn(dim, dim, generator=gen, dtype=torch.float64)
    h = h @ h.T / dim
    x0 = torch.randn(dim, generator=gen, dtype=torch.float64)
    truth = g + h @ x0

    def ret(x):
        return x @ g + 0.5 * ((x @ h) * x).sum(-1)

    total = torch.zeros(dim, dtype=torch.float64)
    for _ in range(draws // pairs):
        e = torch.randn(pairs, dim, generator=gen, dtype=torch.float64)
        common = 3.0 * torch.randn(pairs, generator=gen, dtype=torch.float64)
        x = MW.pair_offsets(x0.expand(pairs, dim), e, sigma)
        r = ret(x) + common.repeat_interleave(2) + 0.05 * torch.randn(2 * pairs, generator=gen, dtype=torch.float64)
        estimate, count = MW.es_estimate(e, r, torch.ones(pairs, dtype=torch.bool), sigma)
        assert count == pairs
        total += estimate
    mean = total / (draws // pairs)
    assert (mean - truth).norm() < 0.1 * truth.norm()
    # Invalid pairs contribute nothing and do not dilute the mean.
    e = torch.randn(2, dim, dtype=torch.float64)
    r = torch.tensor([1.0, 0.0, 5.0, -5.0], dtype=torch.float64)
    estimate, count = MW.es_estimate(e, r, torch.tensor([True, False]), sigma)
    torch.testing.assert_close(estimate, e[0] * 1.0 / (2 * sigma))
    assert count == 1
    none, count = MW.es_estimate(e, r, torch.tensor([False, False]), sigma)
    assert count == 0 and none.abs().sum() == 0


def test_paired_stagger_puts_both_slots_of_a_pair_at_one_stage():
    lifetime, per_iteration, slots = 1_000_000, 16 * 1024, 16
    schedule = MW.LifetimeSchedule(slots, lifetime, per_iteration, warmup=1, stagger=True, group=2)
    lengths = schedule.length.tolist()
    assert lengths[0::2] == lengths[1::2]
    expected = [min(61, max(2, math.floor((j + 1) * lifetime / (8 * per_iteration) + 0.5))) for j in range(8)]
    assert lengths[0::2] == expected and expected[-1] == 61
    for _ in range(3 * 61):
        ended = schedule.advance()
        assert np.array_equal(ended[0::2], ended[1::2])
    stages = schedule.iteration[0::2]
    assert np.array_equal(stages, schedule.iteration[1::2]) and len(set(stages.tolist())) == 8


def test_slot_beta_streams_share_a_pairs_draws_and_keep_slots_apart():
    low, high = -np.ones(ACT, dtype=np.float32), np.ones(ACT, dtype=np.float32)
    sampler = make_beta_sampler(4 * ENVS, ACT, low, high)
    seeds = [MW.lifetime_seed(1, slot // 2, 0) for slot in range(4)]
    streams = [MW.lifetime_beta_stream(seed) for seed in seeds]
    rng = MW.SlotBetaStreams(streams, 0, 4 * ENVS, ENVS)
    logits = np.random.default_rng(0).normal(size=(4 * ENVS, 2 * ACT)).astype(np.float32)
    logits[ENVS:2 * ENVS] = logits[:ENVS]
    logits[3 * ENVS:] = logits[2 * ENVS:3 * ENVS]
    for _ in range(5):
        native, _ = sampler(logits, rng)
        np.testing.assert_array_equal(native[:ENVS], native[ENVS:2 * ENVS])
        np.testing.assert_array_equal(native[2 * ENVS:3 * ENVS], native[3 * ENVS:])
        assert np.abs(native[:ENVS] - native[2 * ENVS:3 * ENVS]).max() > 0.01
    # The streams are the slots' alone: another group's sampler over the same list keeps its own rows' draws.
    with pytest.raises(ValueError, match="whole slots"):
        MW.SlotBetaStreams(streams, 2, ENVS, ENVS)


def test_es_pair_at_zero_perturbation_lives_bitwise_identical_lifetimes(tmp_path, monkeypatch):
    # With the pair's perturbation removed, its two slots share every common random number -- actor init, env
    # seeds, phase offsets, weight noise, Beta streams -- and must run the same lifetime bit for bit, across a
    # lifetime reset. Anything unpaired would split them.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MW, "pair_offsets", lambda base, eps, sigma: torch.cat((base, base)))
    args = MW.Args(exp_name="crn", num_agents=2, num_envs=4, num_steps=256, env_threads=2, compile=False,
                   checkpoint_interval=4, diagnostic_interval=3, critic_epochs=2, lifetime_steps=6 * 4 * 256,
                   total_timesteps=14 * 4 * 256)  # the second lifetime (7-12) records ES at 11 and 12
    run = Path(MW.main(args))
    zero, one = read_scalars(run), read_scalars(next(tmp_path.glob("runs/*crn_a1__*")))
    for tag in ("charts/mean_reward", "charts/episodic_return"):
        assert zero[tag] and zero[tag] == one[tag], tag
    # The pair's rewards agree, so every ES estimate was exactly zero.
    assert all(v == 0.0 for _, v in zero["es/grad_norm"])
