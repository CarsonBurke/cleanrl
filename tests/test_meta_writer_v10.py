import dataclasses
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call

from cleanrl.shared.host_population_actor import make_population_actor
from cleanrl.shared.pipelined_rollout import SplitObsNorm, SplitRewardNorm
from cleanrl.shared.ppo_loop import compute_gae
from cleanrl.shared.vector_norm import VectorObsNorm



def load(version):
    path = Path(__file__).resolve().parents[1] / f"cleanrl/meta_writer/ppo_continuous_action_meta_writer_{version}.py"
    spec = importlib.util.spec_from_file_location(f"meta_writer_{version}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MW = load("v10")
V9 = load("v9")  # the frozen per-agent reference the population meta-step must reproduce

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


def copies(meta):
    return MW.agent_copies(meta.flat_rule(), AGENTS)


def row_update(meta, state, deltas):
    return meta.row_update(state, deltas, torch.zeros(AGENTS, device="cuda"),
                           MW.scope(meta.agent_rule(copies(meta)), "rows."))


ALL = slice(0, AGENTS)


def rollout(done_rate=0.02, seed=0, ages=(0.25, 0.6), chunk=AGENTS):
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
        "lifetime_age": torch.tensor(ages, device="cuda"), "segments": MW.chunk_segments(done, AGENTS, chunk, "cuda"),
        # v9's per-agent layout, for the reference path
        "v9_segments": V9.packed_segments(done, "cuda"),
        "agent_segments": [V9.packed_segments(done[:, k * ENVS:(k + 1) * ENVS], "cuda") for k in range(AGENTS)],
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
    params = MW.scope(meta.agent_rule(copies(meta)), "backward_pass.")
    deltas, residual = meta.learned_backward(weights, act, alpha, beta, data["native"], z, data["adv"], embedding,
                                             params)
    exact = MW.exact_deltas(meta, weights, data, AGENTS)
    assert residual.shape == (AGENTS,) and torch.all(residual == 0.0)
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
    segments = MW.packed_segments(done, 1, "cpu")
    assert segments["forward"][1].tolist() == [0, 2, 5, 10]
    assert segments["reverse"][1].tolist() == [0, 5, 8, 10]
    # Two agents of one env each: forward is unchanged, reverse flips each agent's block in place.
    segments = MW.packed_segments(done, 2, "cpu")
    assert segments["forward"][1].tolist() == [0, 2, 5, 10]
    assert segments["reverse"][1].tolist() == [0, 3, 5, 10]


def test_reverse_segments_are_each_agents_v9_segments_in_its_flipped_block():
    rng = np.random.default_rng(3)
    done = rng.random((64, AGENTS * ENVS)) < 0.05
    population = MW.packed_segments(done, AGENTS, "cpu")
    block = ENVS * 64
    tokens = np.arange(AGENTS * block)
    flipped = MW.flip_blocks(torch.as_tensor(tokens)[None], AGENTS)[0].numpy()
    for name, order in (("forward", tokens), ("reverse", flipped)):
        bounds = population[name][1].numpy()
        segments = [set(order[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
        expected = []
        for k in range(AGENTS):
            own = V9.packed_segments(done[:, k * ENVS:(k + 1) * ENVS], "cpu")[name][1].numpy()
            local = np.arange(block) if name == "forward" else np.arange(block)[::-1]
            expected += [set(k * block + local[a:b]) for a, b in zip(own[:-1], own[1:])]
        assert segments == expected, name


def test_first_write_is_rowwise_adam_and_keeps_unit_rows():
    args, layout, state, meta, generator = build()
    deltas = {name: torch.randn_like(state[name]) for name in MW.GROUPS}
    new, _ = row_update(meta, state, deltas)
    for name in ("narrow", "wide"):
        assert torch.allclose(new[name].norm(dim=-1), torch.ones(()).cuda(), atol=1e-6)
        direction = MW.tangent(state[name], deltas[name])
        expected = args.step_init * direction / direction.square().mean(-1, keepdim=True).sqrt()
        torch.testing.assert_close(new["angle"][:, layout.slices[name]], expected.norm(dim=-1), rtol=1e-4, atol=1e-7)
    torch.testing.assert_close(new["scalars"] - state["scalars"], args.step_init * deltas["scalars"].sign(),
                               rtol=1e-4, atol=1e-6)


def execute(meta, state, noise, data, drift=0.0):
    history = []
    for eps, d in zip(noise, data):
        rule = meta.flat_rule()
        with torch.no_grad():
            new, _ = MW.execute_write(meta, rule, state, eps, d)
            for p in meta.parameters():
                p.add_(drift * torch.randn_like(p))
        history.append((state, eps, d, rule))
        state = new
    return history, state


def recompute(meta, history):
    leaves = [MW.agent_copies(entry[3], AGENTS).requires_grad_() for entry in history]
    state = history[0][0]
    for (_, eps, d, _), leaf in zip(history, leaves):
        state = MW.write_group(meta, leaf, state, eps, MW.group_data(d, 0, ALL, ENVS))[0]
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
        names = ["backward_pass.credit.weight", "backward_pass.logit_rule.out.weight", "rows.controls.weight"]
        if index == len(leaves) - 1:
            names += ["reader.embed.weight", "rows.cell.weight_hh"]
        for name in names:
            grad = meta.agent_rule(leaf.grad)[name]
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, (index, name)


def test_compiled_rule_under_snapshots_matches_eager_without_recompiling():
    _, layout, state, meta, generator = build()
    data = [rollout(seed=s) for s in range(4)]
    noise = [meta.draw_noise(AGENTS, generator) for _ in data]
    history, _ = execute(meta, state, noise[:3], data[:3], drift=0.02)
    eager, _ = recompute(meta, history)
    MW.compile_meta(meta)
    for _ in range(2):
        compiled, _ = recompute(meta, history)
        meta.logp(meta.sample(compiled, noise[3]), data[3]).sum().backward()
    for name in MW.GROUPS:
        torch.testing.assert_close(compiled[name], eager[name], rtol=0.0, atol=5e-4)
    torch._dynamo.utils.counters["stats"]["unique_graphs"] = 0
    compiled, _ = recompute(meta, history)  # other segment counts per rollout: the reader must not recompile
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


def test_rule_component_maps_every_rule_parameter_and_compiling_keeps_v9_names():
    _, _, _, meta, _ = build()
    names = [name for name, _ in meta.named_parameters()]
    assert {MW.rule_component(name) for name in names} == {"credit", "reader", "local_rules", "row_optimizer"}
    assert names == [name for name, _ in V9.MetaWriter(meta.layout, MW.Args(num_envs=ENVS), meta.log_action_scale)
                     .named_parameters()]
    MW.compile_meta(meta)
    assert [name for name, _ in meta.named_parameters()] == names == list(meta.shapes)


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
        base, _ = MW.execute_write(meta, meta.flat_rule(), state, noise, rollout(ages=(0.1, 0.1)))
        moved, _ = MW.execute_write(meta, meta.flat_rule(), state, noise, rollout(ages=(0.1, 0.9)))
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
    moved, _ = row_update(meta, state, deltas)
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


def reference(meta, args, layout):
    """v9's per-agent rule under the same parameters."""
    old = V9.MetaWriter(layout, args, meta.log_action_scale).cuda()
    old.load_state_dict(meta.state_dict())
    return old


def v9_execute(old, state, noise, data):
    """v9's executed write: agent by agent under functional_call, concatenated."""
    history = []
    for eps, d in zip(noise, data):
        rule = {name: p.detach().clone() for name, p in old.named_parameters()}
        with torch.no_grad():
            outputs = [V9.execute_write(old, rule, V9.agent_rows(state, k), V9.agent_rows(eps, k),
                                        V9.agent_data(d, k, ENVS)) for k in range(AGENTS)]
            new = {name: torch.cat([out[name] for out, _ in outputs]) for name in state}
        history.append((state, eps, d, rule))
        state = new
    return history, state


def drifted_histories(meta, old, state, noise, data, drift=0.02):
    """The same executed chain under v10 and under v9, the rule drifting identically between writes."""
    gen = torch.Generator(device="cuda").manual_seed(7)
    ours, theirs, mine, other = [], [], state, state
    for eps, d in zip(noise, data):
        (entry,), mine_next = execute(meta, mine, [eps], [d])
        (old_entry,), other_next = v9_execute(old, other, [eps], [d])
        ours.append(entry)
        theirs.append(old_entry)
        mine, other = mine_next, other_next
        with torch.no_grad():
            for p, q in zip(meta.parameters(), old.parameters()):
                p.add_(drift * torch.randn(p.shape, device="cuda", generator=gen))
                q.copy_(p)
    return ours, theirs, mine, other


def naive_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel, cu_seqlens, cu_seqlens_cpu):
    """fp32 token-by-token gated delta rule over packed varlen segments: shape-independent arithmetic."""
    assert use_qk_l2norm_in_kernel
    q, k = F.normalize(q.float(), dim=-1) * q.shape[-1] ** -0.5, F.normalize(k.float(), dim=-1)
    v, g, beta = v.float(), g.float(), beta.float()
    starts, state, out = set(cu_seqlens_cpu[:-1].tolist()), None, []
    for t in range(q.shape[1]):
        if t in starts:
            state = torch.zeros(q.shape[2], q.shape[3], v.shape[3], device=q.device)
        state = state * g[0, t].exp()[:, None, None]
        error = v[0, t] - torch.einsum("hkv,hk->hv", state, k[0, t])
        state = state + beta[0, t][:, None, None] * torch.einsum("hk,hv->hkv", k[0, t], error)
        out.append(torch.einsum("hkv,hk->hv", state, q[0, t]))
    return torch.stack(out)[None], None


def use_exact_arithmetic(monkeypatch):
    """Both versions in fp32 with a shape-independent recurrence, so v10 vs v9 differs only by fp32 rounding,
    not by bf16 kernels that round differently at different shapes. The explicit bf16 casts become fp32 too:
    one rounding flip there is a 4e-3 error that the rule's sign-like first Adam step can amplify."""
    real = torch.autocast
    monkeypatch.setattr(torch, "bfloat16", torch.float32)

    def disabled(device_type, dtype=None, enabled=True, cache_enabled=None):
        return real(device_type, dtype=dtype, enabled=False)

    monkeypatch.setattr(torch, "autocast", disabled)
    for module in (MW, V9):
        monkeypatch.setattr(module, "chunk_gated_delta_rule", naive_gated_delta_rule)


@pytest.fixture
def exact_arithmetic(monkeypatch):
    use_exact_arithmetic(monkeypatch)


def relative(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def test_population_write_matches_v9_per_agent_writes(exact_arithmetic):
    args, layout, state, meta, generator = build()
    old = reference(meta, args, layout)
    data = [rollout(seed=s) for s in range(2)]
    noise = [meta.draw_noise(AGENTS, generator) for _ in data]
    _, _, mine, theirs = drifted_histories(meta, old, state, noise, data)
    for name in state:
        assert relative(mine[name], theirs[name]) < 1e-5, name
    with torch.no_grad():
        _, aux = MW.execute_write(meta, meta.flat_rule(), mine, noise[0], data[0])
        old_rule = {name: p.detach() for name, p in old.named_parameters()}
        for k in range(AGENTS):
            _, old_aux = V9.execute_write(old, old_rule, V9.agent_rows(theirs, k), V9.agent_rows(noise[0], k),
                                          V9.agent_data(data[0], k, ENVS))
            torch.testing.assert_close(aux["credit_residual"][k], old_aux["credit_residual"], rtol=1e-4, atol=1e-7)
            torch.testing.assert_close(aux["momentum"][k:k + 1], old_aux["momentum"], rtol=1e-5, atol=1e-7)
            for name in MW.GROUPS:
                assert relative(aux["deltas"][name][k:k + 1], old_aux["deltas"][name]) < 1e-5, name


def test_bf16_population_write_is_as_close_to_v9_as_v9_is_to_itself_at_another_shape():
    """With the real bf16 kernels v10 cannot match v9 bitwise; v9 is not shape-stable either. Its own
    population write (functional_call at A=2) vs its per-agent writes sets the tolerance."""
    args, layout, state, meta, generator = build()
    old = reference(meta, args, layout)
    data = [rollout(seed=s) for s in range(2)]
    noise = [meta.draw_noise(AGENTS, generator) for _ in data]
    ours, theirs, mine, other = drifted_histories(meta, old, state, noise, data)
    previous, eps, d, rule = theirs[-1]
    with torch.no_grad():
        population, _ = functional_call(old, rule, (previous, old.sample(previous, eps), dict(d, segments=d["v9_segments"])))
    for name in MW.GROUPS + ("memory",):
        own_spread = relative(population[name], other[name])
        assert relative(mine[name], other[name]) < 3.0 * own_spread + 1e-6, (name, own_spread)


def test_an_agents_write_is_bitwise_independent_of_the_other_agents():
    _, layout, state, meta, generator = build()
    noise, data = meta.draw_noise(AGENTS, generator), rollout()
    other_state = {name: value.clone() for name, value in state.items()}
    other_state["memory"][1] += 1.0
    other_state["wide"][1] = torch.roll(other_state["wide"][1], 1, 0)
    other_data = dict(data)
    for name in ("obs", "reward", "adv"):
        other_data[name] = data[name].clone()
        other_data[name][ENVS:] = torch.randn_like(data[name][ENVS:])
    other_noise = {name: torch.cat((value[:1], -value[1:])) for name, value in noise.items()}
    with torch.no_grad():
        base, _ = MW.execute_write(meta, meta.flat_rule(), state, noise, data)
        moved, _ = MW.execute_write(meta, meta.flat_rule(), other_state, other_noise, other_data)
    for name in base:
        torch.testing.assert_close(moved[name][0], base[name][0], rtol=0, atol=0, msg=name)
    assert not torch.equal(moved["memory"][1], base["memory"][1])  # the perturbation reached agent 1


def test_step_reads_the_rule_only_from_its_copies():
    _, layout, state, meta, generator = build()
    noise, data = meta.draw_noise(AGENTS, generator), rollout()
    rule = meta.flat_rule()
    with torch.no_grad():
        base, _ = MW.execute_write(meta, rule, state, noise, data)
        for p in meta.parameters():
            p.add_(1.0)
        again, _ = MW.execute_write(meta, rule, state, noise, data)
    for name in base:
        torch.testing.assert_close(again[name], base[name], rtol=0, atol=0, msg=name)
    torch.testing.assert_close(meta.agent_rule(meta.flat_rule()[None])["rows.cell.weight_hh"][0],
                               meta.rows.cell.weight_hh.detach(), rtol=0, atol=0)


def meta_gradient_case(drift=0.02, chunk=AGENTS):
    """Three drifted writes under v10 and v9 from the same rule; agent 0's chain is cut after write 0."""
    args, layout, state, meta, generator = build(agent_chunk=chunk)
    old = reference(meta, args, layout)
    data = [rollout(seed=s, chunk=chunk) for s in range(4)]
    noise = [meta.draw_noise(AGENTS, generator) for _ in data]
    ours, theirs, mine, other = drifted_histories(meta, old, state, noise[:3], data[:3], drift)
    keeps = [np.array([False, True]), np.ones(AGENTS, dtype=bool), np.ones(AGENTS, dtype=bool)]
    entries = [MW.Write(s, e, d, rule, keep) for (s, e, d, rule), keep in zip(ours, keeps)]
    old_entries = [V9.Write(s, e, d, rule, keep) for (s, e, d, rule), keep in zip(theirs, keeps)]
    now = dict(data[3])
    with torch.no_grad():
        now["exec_logp"] = meta.logp(meta.sample(mine, noise[3]), data[3])
    old_now = dict(data[3])
    with torch.no_grad():
        old_now["exec_logp"] = old.logp(old.sample(other, noise[3]), data[3])
    return meta, old, entries, old_entries, noise[3], now, old_now


def compare_meta_gradients_with_v9(cosine, norm_rtol, loss_rtol, chunk):
    meta, old, entries, old_entries, noise_now, now, old_now = meta_gradient_case(chunk=chunk)
    agents, losses, errors, flats = MW.population_meta_gradient(meta, entries, noise_now, now)
    assert agents.tolist() == [0, 1]
    keeps = [entry.keep for entry in old_entries]
    for row, agent in enumerate(agents.tolist()):
        start = V9.chain_start(keeps, agent)
        assert start == (1 if agent == 0 else 0)
        loss, error, flat = V9.agent_meta_gradient(old, old_entries[start:], agent, noise_now, old_now, ENVS)
        # Relative to the terms' scale: the loss is a mean of +-adv * logp and largely cancels.
        scale = (now["outer_adv"] * now["exec_logp"]).abs().mean().item()
        assert abs(losses[row].item() - loss.item()) < loss_rtol * scale, (losses[row].item(), loss.item(), scale)
        assert errors[row].item() < 1e-3 and error.item() < 1e-3
        similarity = torch.cosine_similarity(flats[row], flat, dim=0).item()
        assert similarity > cosine, (agent, similarity)
        assert abs(flats[row].norm().item() / flat.norm().item() - 1.0) < norm_rtol, agent
    assert torch.cosine_similarity(flats[0], flats[1], dim=0) < 0.9  # discriminating
    assert all(p.grad is None for p in meta.parameters())


@pytest.mark.parametrize("chunk", [1, AGENTS])
def test_population_meta_gradient_equals_v9_per_agent_reference_in_fp32(exact_arithmetic, chunk):
    compare_meta_gradients_with_v9(cosine=1 - 1e-6, norm_rtol=1e-4, loss_rtol=1e-5, chunk=chunk)


def test_bf16_population_meta_gradient_matches_v9_within_its_shape_tolerance():
    # v9's own batched-vs-sliced test accepted cosine > 0.995, norm rtol 2e-2 and loss rtol 2e-3: bf16 kernels
    # of different shapes round differently, and here the two executed chains differ by that rounding too.
    compare_meta_gradients_with_v9(cosine=0.995, norm_rtol=2e-2, loss_rtol=2e-3, chunk=AGENTS)


def test_population_meta_gradient_rows_are_each_agents_own_chain_gradient():
    """Same kernels, an independent formulation: agent a alone, replayed from its chain start under one shared
    leaf per snapshot (no per-agent copies, no masking)."""
    meta, _, entries, _, noise_now, now, _ = meta_gradient_case()
    agents, losses, errors, flats = MW.population_meta_gradient(meta, entries, noise_now, now)
    keeps = [entry.keep for entry in entries]
    for row, agent in enumerate(agents.tolist()):
        start = MW.chain_start(keeps, agent)
        shared = [entry.rule.clone().requires_grad_() for entry in entries[start:]]
        state = entries[start].previous
        for entry, leaf in zip(entries[start:], shared):
            state = MW.write_group(meta, MW.agent_copies(leaf, AGENTS), state, entry.noise,
                                   MW.group_data(entry.data, 0, ALL, ENVS))[0]
        logp = meta.logp(meta.sample(state, noise_now), now).reshape(AGENTS, -1)
        loss = -(now["outer_adv"].reshape(AGENTS, -1) * logp).mean(1)[agent]
        expected = torch.stack(torch.autograd.grad(loss, shared)).sum(0)
        torch.testing.assert_close(losses[row], loss.detach(), rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(flats[row], expected, rtol=1e-4, atol=1e-4 * expected.abs().max().item())
    # An agent whose newest write was dropped has no chain and no gradient.
    cut = [entry._replace(keep=np.array([True, False]) if index == len(entries) - 1 else entry.keep)
           for index, entry in enumerate(entries)]
    assert MW.population_meta_gradient(meta, cut, noise_now, now)[0].tolist() == [0]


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
    MW.compile_meta(meta)  # saved names are the module's
    path = str(tmp_path / "rule.pt")
    MW.save_checkpoint(path, {"rule": MW.rule_state_dict(meta), "meta_optimizer": optimizer.state_dict(),
                              "critic": critic.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
                              "lifetime_steps": 1_000_000, "meta_steps": 1, "args": vars(args)})
    assert not (tmp_path / "rule.pt.tmp").exists()
    _, _, _, other, _ = build(model_dim=128)
    with torch.no_grad():
        for parameter in other.parameters():
            parameter.add_(1.0)
    other_optimizer = torch.optim.Adam(other.parameters(), lr=1e-3)
    other_critic = MW.MetaCritic(OBS).cuda()
    other_critic_optimizer = torch.optim.Adam(other_critic.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="directions"):
        MW.load_checkpoint(path, other, other_optimizer, other_critic, other_critic_optimizer,
                           dataclasses.replace(args, directions="bfb"), "cuda")
    deploy = dataclasses.replace(args, meta_learning_rate=7e-6, critic_learning_rate=3e-4, total_timesteps=1)
    saved = MW.load_checkpoint(path, other, other_optimizer, other_critic, other_critic_optimizer, deploy, "cuda")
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
    # Warmup is ceil(1000 / 256) = 4 iterations; lifetimes are 8, slot 0's first cut to 5 (its warmup + 1).
    train = MW.Args(exp_name="train", lifetime_steps=8 * 4 * 256, total_timesteps=20 * 4 * 256, overlap_meta=True,
                    **common)
    run = Path(MW.main(train))
    saved = torch.load(run / "rule.pt", weights_only=True)
    assert saved["iteration"] == 20 and saved["lifetime_steps"] == 8 * 4 * 256
    assert saved["completed_lifetimes"] == 4  # slot 0 at 5 and 13, slot 1 at 8 and 16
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
    # Slot 0 lives iterations 1-5, 6-13, 14-20, each opening with 4 warmup iterations of 1024 slot steps.
    warmup_iterations = {1, 2, 3, 4, 6, 7, 8, 9, 14, 15, 16, 17}
    lengths = scalars["charts/episodic_length"]
    assert lengths and all(v == 1000.0 for _, v in lengths)  # no forced partial episode is ever logged
    assert all(math.ceil(step / 1024) not in warmup_iterations for step, _ in lengths)
    assert any(tag.startswith("meta_train/lifetime_return_at_") for tag in scalars)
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
