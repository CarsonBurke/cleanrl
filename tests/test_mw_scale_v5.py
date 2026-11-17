import dataclasses
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import special
from torch.distributions import Beta
from torch.func import functional_call

from cleanrl.shared.host_population_actor import make_population_actor
from cleanrl.shared.pipelined_rollout import SplitObsNorm, SplitRewardNorm
from cleanrl.shared.ppo_loop import compute_gae
from cleanrl.shared.vector_norm import VectorObsNorm

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer/ppo_continuous_action_mw_scale_v5.py"
SPEC = importlib.util.spec_from_file_location("mw_scale_v5", MODULE_PATH)
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64
NOISES = ("tangent_gaussian", "power_spherical")


def build(**overrides):
    torch.manual_seed(0)
    args = MW.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, **overrides)
    layout = MW.Layout(OBS, 2 * ACT, 43)
    state = MW.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = MW.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    generator = torch.Generator(device="cuda").manual_seed(0)
    return args, layout, state, meta, generator


def perturb_heads(meta, scale=2e-3, seed=0):
    """Nonzero write and exploration heads: the untrained writer is the identity write, so nothing would move."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for layer in (meta.flat.delta, meta.flat.exploration):
            layer.weight.copy_(scale * torch.randn(layer.weight.shape, device="cuda", generator=gen))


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
        "age": torch.rand(n, STEPS, device="cuda", generator=gen),
        "remaining": torch.rand(n, STEPS, device="cuda", generator=gen),
        "lifetime_age": torch.tensor(ages, device="cuda"), "segments": MW.packed_segments(done, "cuda"),
        "agent_segments": [MW.packed_segments(done[:, k * ENVS:(k + 1) * ENVS], "cuda") for k in range(AGENTS)],
        "outer_adv": randn(n, STEPS),
    }


def old_policy(meta, weights, data):
    return meta.policy(meta.actor(weights, data["obs"]), data["native"])[:2]


def execute(meta, state, data, generator, drift=0.0):
    """Executed writes, each on noise drawn for the state that runs it; returns the history, the final state and
    the noise of the rollout that follows."""
    history = []
    for d in data:
        eps = meta.draw_noise(state, generator)
        rule = {name: p.detach().clone() for name, p in meta.named_parameters()}
        with torch.no_grad():
            new, _ = meta.step(state, meta.sample(state, eps), d, eps)
            for p in meta.parameters():
                p.add_(drift * torch.randn_like(p))
        history.append((state, eps, d, rule))
        state = new
    with torch.no_grad():
        return history, state, meta.draw_noise(state, generator)


def recompute(meta, history):
    leaves = [{name: value.detach().requires_grad_() for name, value in entry[3].items()} for entry in history]
    state = history[0][0]
    for (_, eps, d, _), leaf in zip(history, leaves):
        state = functional_call(meta, leaf, (state, meta.sample(state, eps), d, eps))[0]
    return state, leaves


# ---- ported from v12 -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("noise", NOISES)
def test_initial_rows_are_unit_and_sampled_rows_stay_on_the_sphere(noise):
    _, layout, state, meta, generator = build(noise_init=0.3, noise=noise)
    for name in ("narrow", "wide"):
        assert torch.allclose(state[name].norm(dim=-1), torch.ones(()).cuda(), atol=1e-6)
    weights = meta.sample(state, meta.draw_noise(state, generator))
    for key in ("first_gate", "first_up", "first_down", "second_gate", "second_up", "second_down", "head"):
        assert torch.allclose(weights[key].norm(dim=-1), torch.ones(()).cuda(), atol=1e-5)
    angle = torch.arccos((weights["second_gate"].unflatten(0, (AGENTS, ENVS))
                          * state["wide"][:, None, 43:86]).sum(-1).clamp(-1, 1))
    # The power-spherical kappa is matched to the tangent Gaussian's mean 1 - cos, i.e. its rms angle.
    assert abs(angle.square().mean().sqrt().item() - 0.3) < 0.03


@pytest.mark.parametrize("noise", NOISES)
def test_untrained_writer_is_the_identity_write(noise):
    _, layout, state, meta, generator = build(noise=noise)
    eps, data = meta.draw_noise(state, generator), rollout()
    with torch.no_grad():
        new, aux = meta.step(state, meta.sample(state, eps), data, eps)
    assert new.keys() == state.keys()
    for name in state:
        if name != "memory":
            assert torch.equal(new[name], state[name]), name
    for name in ("narrow", "wide"):
        assert torch.allclose(new[name].norm(dim=-1), torch.ones(()).cuda(), atol=1e-6)
    assert (aux["angle"] == 0).all() and (aux["trust_scale"] == 1).all()
    assert new["memory"].abs().max() > 0  # the writer still reads the rollout into its memory


def test_fused_population_actor_matches_device_actor():
    _, layout, state, meta, generator = build(noise_init=0.1)
    weights = meta.sample(state, meta.draw_noise(state, generator))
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


def test_layout_flattening_round_trips_group_by_group():
    _, layout, state, _, _ = build()
    assert layout.weights == 86 * OBS + 184 * 64 + 24
    flat = layout.flatten(state)
    assert flat.shape == (AGENTS, layout.weights)
    torch.testing.assert_close(flat[:, :86 * OBS], state["narrow"].flatten(1), rtol=0, atol=0)
    for name, value in layout.unflatten(flat).items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


@pytest.mark.parametrize("noise", NOISES)
def test_snapshots_recompute_the_executed_writes_after_the_rule_moved(noise):
    _, layout, state, meta, generator = build(noise=noise)
    perturb_heads(meta)
    data = [rollout(seed=s) for s in range(3)]
    history, executed, noise_now = execute(meta, state, data[:2], generator, drift=2e-3)
    recomputed, leaves = recompute(meta, history)
    for name in executed:
        torch.testing.assert_close(recomputed[name], executed[name], rtol=1e-4, atol=1e-6, msg=name)
    logp = meta.logp(meta.sample(recomputed, noise_now), data[2])
    (-(data[2]["outer_adv"] * logp).mean()).backward()
    names = ["flat.delta.weight", "flat.exploration.weight", "flat.trunk.0.1.weight", "flat.cell.weight_ih",
             "flat.noise_in.weight", "flat.route_gate.0.weight", "flat.weights_in.weight", "flat.credit_in.weight",
             "flat.age_in.weight", "reader.embed.weight"]
    for index, leaf in enumerate(leaves):
        # The first write starts from an empty memory and the initial exploration, so its recurrent weights,
        # the reader's memory context and the exploration input have nothing to scale yet.
        later = ["flat.cell.weight_hh", "reader.agent.weight", "flat.exploration_in.weight"]
        for name in names + (later if index else []):
            grad = leaf[name].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, (index, name)


def test_compiled_rule_under_snapshots_matches_eager_without_recompiling():
    _, layout, state, meta, generator = build()
    perturb_heads(meta)
    data = [rollout(seed=s) for s in range(4)]
    history, _, noise_now = execute(meta, state, data[:3], generator, drift=2e-3)
    eager, _ = recompute(meta, history)
    meta.flat = torch.compile(meta.flat, dynamic=False)
    meta.actor = torch.compile(MW.actor_forward, dynamic=False)
    history = [(s, e, d, {name.replace("flat.", "flat._orig_mod.", 1): v for name, v in rule.items()})
               for s, e, d, rule in history]
    assert set(history[0][3]) == set(dict(meta.named_parameters()))
    for _ in range(2):
        compiled, _ = recompute(meta, history)
        meta.logp(meta.sample(compiled, noise_now), data[3]).sum().backward()
    for name in MW.GROUPS:
        torch.testing.assert_close(compiled[name], eager[name], rtol=0.0, atol=5e-4)
    torch._dynamo.utils.counters["stats"]["unique_graphs"] = 0
    compiled, _ = recompute(meta, history)
    meta.logp(meta.sample(compiled, noise_now), data[3]).sum().backward()
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 0, "snapshots must not recompile"


def test_steps_to_cut_counts_through_time_limits_and_the_rollout_end():
    truncated = np.zeros((5, 2), dtype=bool)
    truncated[1, 0] = True
    assert MW.steps_to_cut(truncated)[:, 0].tolist() == [2, 1, 3, 2, 1]
    assert MW.steps_to_cut(truncated)[:, 1].tolist() == [5, 4, 3, 2, 1]


@pytest.mark.parametrize("noise", NOISES)
def test_weight_noise_is_antithetic_within_each_agent(noise):
    _, layout, state, meta, generator = build(noise=noise, noise_init=0.3)
    eps = meta.draw_noise(state, generator)
    for name in MW.GROUPS:
        torch.testing.assert_close(eps[name][:, :ENVS // 2], -eps[name][:, ENVS // 2:], rtol=0, atol=0)
    if noise == "power_spherical":
        for name in ("narrow", "wide"):  # the pair shares its angle; only the tangent direction mirrors
            gamma = eps[f"{name}_gamma"]
            torch.testing.assert_close(gamma[:, :ENVS // 2], gamma[:, ENVS // 2:], rtol=0, atol=0)
            assert (gamma > 0).all()
    for name in ("narrow", "wide"):
        displacement = meta.displacement(state, eps, name)
        torch.testing.assert_close(displacement[:, :ENVS // 2], -displacement[:, ENVS // 2:], rtol=0, atol=0)
    features = meta.noise_features(state, eps)
    torch.testing.assert_close(features[:, :ENVS // 2], -features[:, ENVS // 2:], rtol=0, atol=0)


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
    assert {MW.rule_component(name) for name in names} == {"reader", "weights_in", "credit", "noise_route", "trunk",
                                                            "head", "exploration"}
    meta.flat = torch.compile(meta.flat, dynamic=False)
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
    eps = meta.draw_noise(state, generator)
    with torch.no_grad():
        weights = meta.sample(state, eps)
        base, _ = meta.step(state, weights, rollout(ages=(0.1, 0.1)), eps)
        moved, _ = meta.step(state, weights, rollout(ages=(0.1, 0.9)), eps)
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


@pytest.mark.parametrize("noise", NOISES)
def test_replace_slots_resets_only_the_ended_agents_full_state(noise):
    args, layout, state, meta, generator = build(noise=noise)
    perturb_heads(meta)
    eps = meta.draw_noise(state, generator)
    with torch.no_grad():
        moved, _ = meta.step(state, meta.sample(state, eps), rollout(), eps)
    fresh = MW.initial_state(layout, args, "cuda", [99])
    replaced = MW.replace_slots(moved, fresh, [1])
    assert replaced.keys() == moved.keys() == fresh.keys()
    for name in replaced:  # memory, exploration and the actor itself
        assert not torch.equal(moved[name][1], fresh[name][0]), name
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


@pytest.mark.parametrize("noise", NOISES)
def test_agent_slices_reproduce_the_population_write(noise):
    _, layout, state, meta, generator = build(noise=noise)
    perturb_heads(meta)
    eps, data = meta.draw_noise(state, generator), rollout()
    rule = {name: p.detach() for name, p in meta.named_parameters()}
    with torch.no_grad():
        population, _ = functional_call(meta, rule, (state, meta.sample(state, eps), data, eps))
        for agent in range(AGENTS):
            sliced, _ = functional_call(meta, rule, (MW.agent_rows(state, agent), meta.sample(
                MW.agent_rows(state, agent), MW.agent_rows(eps, agent)), MW.agent_data(data, agent, ENVS),
                MW.agent_rows(eps, agent)))
            # The reader's bf16 kernels round differently at A = 1 and A = 2 packings, and its summary now drives
            # the write (measured: ~1e-3 on the memory, ~2e-5 on the rows). Discriminating: the slice must sit
            # 100x closer to its own agent's write than the two agents' writes sit to each other.
            for name in population:
                error = (sliced[name][0] - population[name][agent]).abs().max()
                spread = (population[name][0] - population[name][1]).abs().max()
                assert error < 0.01 * spread, (name, error.item(), spread.item())


def test_agent_meta_gradient_is_that_agents_share_of_the_population_gradient():
    _, layout, state, meta, generator = build()
    perturb_heads(meta)
    data = [rollout(seed=s) for s in range(3)]
    history, executed, noise_now = execute(meta, state, data[:2], generator, drift=2e-3)
    entries = [MW.Write(s, e, d, rule, np.ones(AGENTS, dtype=bool)) for s, e, d, rule in history]
    now = dict(data[2])
    with torch.no_grad():
        now["exec_logp"] = meta.logp(meta.sample(executed, noise_now), data[2])
    recomputed, leaves = recompute(meta, history)
    logp = meta.logp(meta.sample(recomputed, noise_now), data[2])
    population = -(data[2]["outer_adv"] * logp).reshape(AGENTS, ENVS * STEPS).mean(1)
    expected_by_agent, flats = [], []
    names = list(leaves[0])
    for agent in range(AGENTS):
        loss, error, flat = MW.agent_meta_gradient(meta, entries, agent, noise_now, now, ENVS)
        grads = torch.autograd.grad(population[agent], [leaf[n] for leaf in leaves for n in names],
                                    retain_graph=True, allow_unused=True)
        expected = torch.cat([sum(g for g in grads[j::len(names)] if g is not None).reshape(-1)
                              for j in range(len(names))])
        # Batched here, sliced in the trainer: bf16 reader kernels of different shapes round differently, far
        # inside the drop tolerance. The trainer executes per agent, so its two chains run the same kernels.
        torch.testing.assert_close(loss, population[agent].detach(), rtol=2e-3, atol=1e-6)
        assert error.item() < MW.Args().recompute_tolerance / 5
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
    meta.flat = torch.compile(meta.flat, dynamic=False)  # saved names must not carry _orig_mod
    path = str(tmp_path / "rule.pt")
    MW.save_checkpoint(path, {"rule": MW.rule_state_dict(meta), "meta_optimizer": optimizer.state_dict(),
                              "critic": critic.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
                              "lifetime_steps": 1_000_000, "meta_steps": 1, "args": vars(args)})
    assert not (tmp_path / "rule.pt.tmp").exists()
    assert not any("_orig_mod" in name for name in torch.load(path, weights_only=True)["rule"])
    _, _, _, other, _ = build(model_dim=128)
    with torch.no_grad():
        for parameter in other.parameters():
            parameter.add_(1.0)
    other_optimizer = torch.optim.Adam(other.parameters(), lr=1e-3)
    other_critic = MW.MetaCritic(OBS).cuda()
    other_critic_optimizer = torch.optim.Adam(other_critic.parameters(), lr=1e-3)
    for key, value in (("directions", "bfb"), ("noise", "power_spherical")):
        with pytest.raises(ValueError, match=key):
            MW.load_checkpoint(path, other, other_optimizer, other_critic, other_critic_optimizer,
                               dataclasses.replace(args, **{key: value}), "cuda")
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


E2E = dict(num_agents=2, num_envs=4, num_steps=256, env_threads=2, compile=False, checkpoint_interval=4,
           diagnostic_interval=3, critic_epochs=2)


def test_meta_training_resets_slots_and_deployment_runs_the_saved_rule(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Warmup is ceil(1000 / 256) = 4 iterations; lifetimes are 8, slot 0's first cut to 5 (its warmup + 1).
    train = MW.Args(exp_name="train", lifetime_steps=8 * 4 * 256, total_timesteps=20 * 4 * 256, overlap_meta=True,
                    **E2E)
    run = Path(MW.main(train))
    saved = torch.load(run / "rule.pt", weights_only=True)
    assert saved["iteration"] == 20 and saved["lifetime_steps"] == 8 * 4 * 256
    assert saved["completed_lifetimes"] == 4  # slot 0 at 5 and 13, slot 1 at 8 and 16
    untrained = torch.load(run / "rule_init.pt", weights_only=True)
    assert untrained["meta_steps"] == 0 and untrained["iteration"] == 0
    assert not untrained["rule"]["flat.delta.weight"].any()
    assert saved["rule"]["flat.delta.weight"].any()  # meta-learning moved the write head off the identity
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
    # Every recorded diagnostic here follows meta-steps (the first measured rank was 4), so the head has left zero:
    # a nonzero rank, growing as Adam's steps stop sharing one sign pattern, and some gradient in its span.
    fractions = [v for _, v in scalars["write/head_span_gradient_fraction"]]
    ranks = [v for _, v in scalars["write/head_rank"]]
    assert len(fractions) >= 2 and all(0.0 < v <= 1.0 + 1e-6 for v in fractions)
    assert all(v > 0 for v in ranks) and ranks[-1] >= ranks[0]
    # Every history entry pairs with the weights that ran, across both lifetime resets: the recomputed
    # chains reproduce the executed policies, and nothing is rejected.
    assert max(v for _, v in scalars["meta/recompute_logp_error_max"]) < 1e-3
    assert max(v for _, v in scalars["meta/recompute_rejected"]) == 0.0

    # Overlapping the meta update with the next rollout is a scheduling choice only: the same rule, critic,
    # optimizer states and counters, bit for bit.
    serial = Path(MW.main(dataclasses.replace(train, exp_name="serial", overlap_meta=False)))
    assert_same_checkpoint(torch.load(serial / "rule.pt", weights_only=True), saved)

    deploy = MW.Args(exp_name="deploy", rule_checkpoint=str(run / "rule.pt"), total_timesteps=12 * 4 * 256,
                     meta_learning_rate=0.0, **E2E)
    deployed = Path(MW.main(deploy))
    after = torch.load(deployed / "rule.pt", weights_only=True)
    assert after["completed_lifetimes"] == 0 and after["lifetime_steps"] == saved["lifetime_steps"]
    for name, value in saved["rule"].items():  # lr 0: the deployed rule is exactly the loaded one
        torch.testing.assert_close(after["rule"][name], value, rtol=0, atol=0, msg=name)
    past = [v for _, v in read_scalars(deployed)["deploy/past_meta_trained_horizon"]]
    assert past[:8] == [0.0] * 8 and past[8:] == [1.0] * 4  # the trained horizon is 8 iterations


def test_power_spherical_meta_training_recomputes_its_writes_exactly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = MW.Args(exp_name="ps", noise="power_spherical", lifetime_steps=8 * 4 * 256, total_timesteps=12 * 4 * 256,
                   **E2E)
    run = Path(MW.main(args))
    saved = torch.load(run / "rule.pt", weights_only=True)
    assert saved["meta_steps"] > 0 and saved["args"]["noise"] == "power_spherical"
    assert saved["rule"]["flat.exploration.weight"].any()  # the concentration head learns through the draws
    scalars = read_scalars(run)
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    assert "meta/wide_log_kappa" in scalars and "meta/scalars_log_sigma" in scalars
    assert max(v for _, v in scalars["meta/recompute_logp_error_max"]) < 1e-3
    assert max(v for _, v in scalars["meta/recompute_rejected"]) == 0.0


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


# ---- v12: policy-space trust region on every write -----------------------------------------------------------


def test_measure_only_write_applies_the_full_proposal():
    _, layout, state, meta, generator = build(write_kl=0.0)
    perturb_heads(meta)
    eps, data = meta.draw_noise(state, generator), rollout()
    with torch.no_grad():
        weights = meta.sample(state, eps)
        new, aux = meta.step(state, weights, data, eps)
    assert (aux["trust_scale"] == 1).all() and (aux["proposed_kl"] > 0).all()
    torch.testing.assert_close(aux["written_kl"], aux["proposed_kl"], rtol=0, atol=0)
    assert (aux["angle"][:, :layout.sphere_rows] > 0).all()


@pytest.mark.parametrize("noise", NOISES)
def test_trust_region_lands_each_agents_write_at_the_budget(noise):
    budget = 1e-4  # far above the ~1e-7 fp32 floor of the closed-form Beta KL, where it is quadratic in the step
    _, layout, state, meta, generator = build(write_kl=budget, noise=noise)
    perturb_heads(meta)
    eps, data = meta.draw_noise(state, generator), rollout()
    with torch.no_grad():
        weights = meta.sample(state, eps)
        new, aux = meta.step(state, weights, data, eps)
        alpha, beta = old_policy(meta, weights, data)
        measured = meta.policy_kl(alpha, beta, state, new, eps, data)
    assert (aux["proposed_kl"] > 10 * budget).all() and (aux["trust_scale"] < 1).all()
    torch.testing.assert_close(measured, aux["written_kl"], rtol=0, atol=0)
    torch.testing.assert_close(measured, torch.full_like(measured, budget), rtol=0.05, atol=0)
    for name in ("narrow", "wide"):
        assert torch.allclose(new[name].norm(dim=-1), torch.ones(()).cuda(), atol=1e-6)
    # The exploration's step shrinks with the weights'; the memory, which never reaches the policy, does not.
    _, _, _, meta_free, _ = build(write_kl=0.0, noise=noise)
    perturb_heads(meta_free)
    with torch.no_grad():
        free, _ = meta_free.step(state, weights, data, eps)
    torch.testing.assert_close(new["memory"], free["memory"], rtol=1e-6, atol=1e-7)
    scale = aux["trust_scale"][:, None]
    for name in set(state) - set(MW.GROUPS) - {"memory"}:
        # Shrunk in the noise's own scale: sigma, or a sphere row's angular scale kappa^(-1/2).
        power = 1.0 if name == "log_sigma" else -0.5
        spread, target = (power * state[name]).exp(), (power * free[name]).exp()
        torch.testing.assert_close((power * new[name]).exp(), spread + scale * (target - spread), rtol=1e-5,
                                   atol=0, msg=name)
        assert not torch.equal(new[name], free[name])
    assert not torch.equal(new["wide"], free["wide"])


@pytest.mark.parametrize("noise", NOISES)
def test_a_pure_exploration_change_is_capped_by_the_trust_region(noise):
    """Widening the noise moves every env's policy as surely as moving the mean: it is not free."""
    budget = 1e-4
    _, layout, state, meta, generator = build(write_kl=budget, noise=noise)
    with torch.no_grad():
        meta.flat.exploration.bias.fill_(3.0)  # every row proposes ~3 nats more noise; the weights stay put
    eps, data = meta.draw_noise(state, generator), rollout()
    with torch.no_grad():
        weights = meta.sample(state, eps)
        new, aux = meta.step(state, weights, data, eps)
        alpha, beta = old_policy(meta, weights, data)
        measured = meta.policy_kl(alpha, beta, state, new, eps, data)
    for name in MW.GROUPS:
        assert torch.equal(new[name], state[name]), name
    assert (aux["proposed_kl"] > 10 * budget).all() and (aux["trust_scale"] < 1).all()
    torch.testing.assert_close(measured, torch.full_like(measured, budget), rtol=0.05, atol=0)
    offset = meta.exploration_offset(new)
    assert (offset > 0).all() and (offset < 0.5).all()  # partway toward the proposal, never all the way


def test_slack_budget_leaves_the_write_unscaled():
    _, layout, state, meta, generator = build(write_kl=1e6)
    _, _, _, free_meta, _ = build(write_kl=0.0)
    perturb_heads(meta)
    perturb_heads(free_meta)
    eps, data = meta.draw_noise(state, generator), rollout()
    with torch.no_grad():
        weights = meta.sample(state, eps)
        new, aux = meta.step(state, weights, data, eps)
        free, _ = free_meta.step(state, weights, data, eps)
    assert (aux["trust_scale"] == 1).all()
    for name in free:
        torch.testing.assert_close(new[name], free[name], rtol=0, atol=0)


def test_meta_gradient_sees_the_trust_scale():
    """A capped write's KL is pinned at the budget, so it is first-order blind to the write head's scale; an
    uncapped write's KL grows with it. Detaching the scale would make the two derivatives equal."""
    grads = {}
    for budget in (0.0, 1e-4):
        _, layout, state, meta, generator = build(write_kl=budget)
        perturb_heads(meta)
        eps, data = meta.draw_noise(state, generator), rollout()
        rule = {name: p.detach().clone().requires_grad_() for name, p in meta.named_parameters()}
        weights = meta.sample(state, eps)
        new, aux = functional_call(meta, rule, (state, weights, data, eps))
        with torch.no_grad():
            alpha, beta = old_policy(meta, weights, data)
        meta.policy_kl(alpha, beta, state, new, eps, data).sum().backward()
        head = rule["flat.delta.weight"]
        grads[budget] = (head.grad * head).sum()  # d KL / d c of the head scaled by c, at c = 1
        assert (aux["proposed_kl"] > 10 * 1e-4).all()
    assert torch.isfinite(grads[0.0]) and grads[0.0] > 0
    assert grads[1e-4].abs() < 0.05 * grads[0.0]


# ---- v13: the flat writer's head span and power-spherical exploration ----------------------------------------


def test_head_span_fraction_is_the_gradient_share_the_head_can_write():
    gen = torch.Generator(device="cuda").manual_seed(0)
    size, dim = 600, 24

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    head = randn(size, dim)
    inside = head @ randn(dim)
    q = torch.linalg.qr(head).Q
    outside = randn(size)
    outside = outside - q @ (q.T @ outside)
    half = inside / inside.norm() + outside / outside.norm()
    fraction, rank = MW.head_span_fraction(head, torch.stack((inside, outside, half, randn(size))))
    assert rank.item() == dim
    torch.testing.assert_close(fraction[:3], torch.tensor([1.0, 0.0, 0.5], device="cuda"), rtol=0, atol=1e-4)
    assert 0.01 < fraction[3].item() < 0.1  # a random direction: Beta(dim / 2, (size - dim) / 2), mean 0.04
    fraction, rank = MW.head_span_fraction(torch.zeros(size, dim, device="cuda"), inside[None])
    assert rank.item() == 0 and fraction.item() == 0.0  # the untrained head writes nothing
    # Rank-revealing: a rank-1 head (Adam's first step on a zero head is a sign outer product) has a 1-d span.
    u, v = randn(size), randn(dim)
    fraction, rank = MW.head_span_fraction(u[:, None] * v, torch.stack((u, outside)))
    assert rank.item() == 1
    assert abs(fraction[0].item() - 1.0) < 1e-4 and fraction[1].item() < 0.05


def test_policy_gradient_is_tangent_and_matches_autograd_through_the_mean_weights():
    _, layout, state, meta, generator = build(noise_init=1e-8)  # per-env weights collapse onto the mean
    eps, data = meta.draw_noise(state, generator), rollout()
    with torch.no_grad():
        weights = meta.sample(state, eps)
    gradient = MW.policy_gradient(meta, weights, state, data, AGENTS)
    assert gradient.shape == (AGENTS, layout.weights)
    groups = layout.unflatten(gradient)
    for name in ("narrow", "wide"):
        assert (groups[name] * state[name]).sum(-1).abs().max() < 1e-5 * groups[name].abs().max()
    leaves = {name: state[name].detach().clone().requires_grad_() for name in MW.GROUPS}
    per_env = (data["outer_adv"] * meta.logp(meta.sample({**state, **leaves}, eps), data)).mean(1)
    reference = torch.autograd.grad(per_env.sum(), [leaves[name] for name in MW.GROUPS])
    # Every per-env weight is the mean weight to first order, so the mean weights' gradient is the sum over the
    # agent's envs (tangent on the spheres, through the sampler's normalization): E times the env average.
    for name, expected in zip(MW.GROUPS, reference):
        torch.testing.assert_close(groups[name] * ENVS, expected, rtol=1e-3, atol=1e-5, msg=name)


def test_stored_gamma_gradient_is_the_implicit_reparameterization():
    alpha = torch.tensor([0.7, 3.0, 8.5, 40.0, 3.4e5, 1.3e6], device="cuda")
    sample = torch._standard_gamma(alpha, generator=torch.Generator(device="cuda").manual_seed(0))
    leaf = alpha.clone().requires_grad_()
    shaped = MW.StoredGamma.apply(leaf, sample, alpha)
    assert torch.equal(shaped, sample)  # recomputed from stored noise, the draw is exactly the executed one
    shaped.sum().backward()
    # d x / d alpha at a fixed CDF level u = P(alpha, x), by central differences of the inverse in float64.
    a, x = alpha.double().cpu().numpy(), sample.double().cpu().numpy()
    level, h = special.gammainc(a, x), 1e-5 * a
    finite = (special.gammaincinv(a + h, level) - special.gammaincinv(a - h, level)) / (2 * h)
    np.testing.assert_allclose(leaf.grad.cpu().numpy(), finite, rtol=2e-3)
    # Off the draw, the same noise moves along its quantile path: at the rows' kappa ~ 1e5-1e6, a 1% change of
    # shape lands on the exact quantile of the new Gamma.
    moved = MW.StoredGamma.apply(1.01 * alpha[4:], sample[4:], alpha[4:]).double().cpu().numpy()
    np.testing.assert_allclose(moved, special.gammaincinv(1.01 * a[4:], level[4:]), rtol=1e-6)


def test_power_spherical_angle_gradient_matches_beta_rsample_statistics():
    """d E[cos angle] / d log kappa three ways: our stored-Gamma pathwise estimator, torch's Beta.rsample on the
    marginal t (cos angle = 2 t - 1), and the closed form of E[cos] = kappa / (kappa + dim - 1)."""
    count, dim, kappa = 1_000_000, 17, 5.0
    gen = torch.Generator(device="cuda").manual_seed(0)
    log_kappa = torch.tensor(math.log(kappa), device="cuda", requires_grad=True)
    shape, base = (dim - 1) / 2 + log_kappa.exp(), (dim - 1) / 2
    draws = torch._standard_gamma(shape.detach().expand(count).contiguous(), generator=gen)
    rest = torch._standard_gamma(torch.full((count,), base, device="cuda"), generator=gen)
    shaped = MW.StoredGamma.apply(shape.expand(count), draws, shape.detach().expand(count))
    angle = 2.0 * torch.atan((rest / shaped).sqrt())
    ours, = torch.autograd.grad(torch.cos(angle).mean(), log_kappa, retain_graph=True)
    torch.manual_seed(0)
    t = Beta(shape, torch.tensor(base, device="cuda")).rsample((count,))
    reference, = torch.autograd.grad((2.0 * t - 1.0).mean(), log_kappa)
    analytic = kappa * (dim - 1) / (kappa + dim - 1) ** 2
    assert abs(torch.cos(angle).mean().item() - kappa / (kappa + dim - 1)) < 2e-3
    assert abs(ours.item() / analytic - 1.0) < 0.02 and abs(reference.item() / analytic - 1.0) < 0.02


def test_power_spherical_rows_follow_their_marginal_and_center_on_the_mean_row():
    _, layout, state, meta, generator = build(noise="power_spherical", noise_init=0.3)
    mu = state["wide"][:, None, 43:86]
    cosines, rows = [], []
    with torch.no_grad():
        for _ in range(50):
            sampled = meta.sample(state, meta.draw_noise(state, generator))["second_gate"].unflatten(0, (AGENTS, ENVS))
            cosines.append((sampled * mu).sum(-1))
            rows.append(sampled)
    kappa = state["log_kappa"][0, layout.slices["wide"]][0].exp().item()  # every wide row: dim 64
    assert abs(torch.cat(cosines).mean().item() - kappa / (kappa + 63)) < 2e-3
    mean_direction = torch.nn.functional.normalize(torch.cat(rows, 1).mean(1), dim=-1)
    assert (mean_direction * mu[:, 0]).sum(-1).min() > 0.999
    _, _, state, meta, generator = build(noise="power_spherical")  # noise_init 0.01: kappa ~ 1e6
    with torch.no_grad():
        sampled = meta.sample(state, meta.draw_noise(state, generator))["second_gate"].unflatten(0, (AGENTS, ENVS))
    assert (sampled * state["wide"][:, None, 43:86]).sum(-1).min() > 0.999


def test_power_spherical_sample_is_recomputed_exactly_and_differentiates_kappa():
    _, layout, state, meta, generator = build(noise="power_spherical", noise_init=0.1)
    eps = meta.draw_noise(state, generator)
    with torch.no_grad():
        executed = meta.sample(state, eps)
    log_kappa = state["log_kappa"].clone().requires_grad_()
    recomputed = meta.sample({**state, "log_kappa": log_kappa}, eps)
    for key in MW.WEIGHT_KEYS:
        assert torch.equal(recomputed[key], executed[key]), key
    data = rollout()
    loss = -(data["outer_adv"] * meta.logp(recomputed, data)).mean()
    grad, = torch.autograd.grad(loss, log_kappa)
    assert torch.isfinite(grad).all() and (grad != 0).float().mean() > 0.9


# --- scale v1: the regime knobs and the write/gradient cosine -------------------------------------------------


def test_default_critic_context_is_v13s_age_and_slots_add_a_one_hot():
    age = torch.tensor([0.0, 0.5, 1.0], device="cuda")
    plain = MW.critic_context(age, 2, 3, slots=False)
    torch.testing.assert_close(plain, torch.tensor([[-1.0], [-1.0], [0.0], [0.0], [1.0], [1.0]], device="cuda"))
    sloted = MW.critic_context(age, 2, 3, slots=True)
    assert sloted.shape == (6, 4)
    torch.testing.assert_close(sloted[:, :1], plain, rtol=0, atol=0)
    torch.testing.assert_close(sloted[:, 1:].argmax(1), torch.tensor([0, 0, 1, 1, 2, 2], device="cuda"))
    assert (sloted[:, 1:].sum(1) == 1).all()
    critic = MW.MetaCritic(OBS, context=4).cuda()
    obs = torch.randn(6, OBS, device="cuda").expand(6, OBS)
    values = critic(obs[:1].expand(6, OBS), sloted)
    assert values.shape == (6,) and (values[0] - values[2]).abs() > 0  # same state and age, another slot


def test_write_displacement_is_the_log_map_the_write_retracted_along():
    args, layout, state, meta, generator = build()
    gen = torch.Generator(device="cuda").manual_seed(3)
    steps = {name: torch.randn(state[name].shape, device="cuda", generator=gen) * 0.05 for name in MW.GROUPS}
    new = {"scalars": state["scalars"] + steps["scalars"]}
    expected = {"scalars": steps["scalars"]}
    for name in ("narrow", "wide"):
        expected[name] = MW.tangent(state[name], steps[name])
        new[name] = MW.expmap(state[name], expected[name])
    torch.testing.assert_close(MW.write_displacement(layout, state, new), layout.flatten(expected), rtol=1e-4,
                               atol=1e-6)
    zero = MW.write_displacement(layout, state, {name: state[name] for name in MW.GROUPS})
    assert torch.isfinite(zero).all() and zero.abs().max() < 1e-6  # an unmoved row: ~0 (fp of unit rows), not nan


def test_deployment_applies_its_meta_betas_over_the_saved_optimizer(tmp_path):
    args, layout, state, meta, generator = build()
    optimizer = torch.optim.Adam(meta.parameters(), lr=1e-3, betas=(0.9, 0.99))
    critic = MW.MetaCritic(OBS).cuda()
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)
    path = str(tmp_path / "rule.pt")
    MW.save_checkpoint(path, {"rule": MW.rule_state_dict(meta), "meta_optimizer": optimizer.state_dict(),
                              "critic": critic.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
                              "lifetime_steps": 1_000_000, "meta_steps": 0, "args": vars(args)})
    deploy = dataclasses.replace(args, meta_beta1=0.99, meta_beta2=0.999)
    MW.load_checkpoint(path, meta, optimizer, critic, critic_optimizer, deploy, "cuda")
    assert optimizer.param_groups[0]["betas"] == (0.99, 0.999)


def test_slot_critic_and_betas_run_end_to_end_and_log_the_gradient_cosine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = MW.Args(exp_name="knobs", critic_slots=True, meta_beta1=0.95, lifetime_steps=8 * 4 * 256,
                   total_timesteps=12 * 4 * 256, **E2E)
    run = Path(MW.main(args))
    saved = torch.load(run / "rule.pt", weights_only=True)
    assert saved["meta_steps"] > 0
    assert saved["critic"]["first.gate.weight"].shape[1] == OBS + 1 + E2E["num_agents"]
    assert saved["meta_optimizer"]["param_groups"][0]["betas"] == [0.95, 0.99] or \
        tuple(saved["meta_optimizer"]["param_groups"][0]["betas"]) == (0.95, 0.99)
    scalars = read_scalars(run)
    cosines = [v for _, v in scalars["write/gradient_cosine"]]
    assert cosines and all(-1.0 <= v <= 1.0 for v in cosines)
    assert max(v for _, v in scalars["meta/recompute_logp_error_max"]) < 1e-3


def test_component_split_cosines_are_logged_for_every_rule_component(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = MW.Args(exp_name="split", lifetime_steps=8 * 4 * 256, total_timesteps=10 * 4 * 256, **E2E)
    scalars = read_scalars(Path(MW.main(args)))
    components = {"reader", "weights_in", "credit", "noise_route", "trunk", "exploration", "head"}
    for component in components:
        values = [v for _, v in scalars[f"meta/grad_split_cosine_{component}"]]
        assert values and all(-1.0 - 1e-6 <= v <= 1.0 + 1e-6 for v in values), component


def test_noise_seed_zero_is_v13s_stream_and_others_offset_it():
    assert MW.noise_generator_seed(MW.Args(seed=3)) == 3
    assert MW.noise_generator_seed(MW.Args(seed=3, noise_seed=2)) == 2003


# --- scale v2: a finite Gamma slope at every concentration ---------------------------------------------------


def test_gamma_slope_is_torchs_below_the_asymptote_and_the_fixed_cdf_derivative_above():
    gen = torch.Generator(device="cuda").manual_seed(0)
    small = torch.full((4096,), 3.0e5, device="cuda")
    x = torch._standard_gamma(small, generator=gen)
    torch.testing.assert_close(MW.gamma_slope(small, x), torch._standard_gamma_grad(small, x), rtol=0, atol=0)
    for log_alpha in (16.0, 17.0, 18.0, 18.68, 19.0, 20.0):
        a = math.exp(log_alpha)
        alpha = torch.full((256,), a, device="cuda")
        x = torch._standard_gamma(alpha, generator=gen)
        slope = MW.gamma_slope(alpha, x) if a >= MW.GAMMA_SLOPE_ASYMPTOTE else (x + alpha) / (2.0 * alpha)
        assert torch.isfinite(slope).all(), log_alpha
        # fp64 reference: the draw's CDF level held fixed, central finite difference in alpha.
        xs = x.double().cpu().numpy()
        level = special.gammainc(a, xs)
        h = 1e-4 * a
        reference = (special.gammaincinv(a + h, level) - special.gammaincinv(a - h, level)) / (2.0 * h)
        error = np.abs(slope.double().cpu().numpy() - reference)
        naive = np.abs((xs / a) - reference)
        assert error.max() < 1e-5, (log_alpha, error.max())  # O(1/alpha) plus fp32 draws and fd noise
        assert error.mean() < 0.05 * naive.mean(), log_alpha  # x / alpha errs by z / (2 sqrt(alpha))


def test_power_spherical_rows_sample_finitely_at_the_top_of_the_concentration_range():
    args, layout, state, meta, generator = build(noise="power_spherical")
    # Every sphere row at its most concentrated allowed kappa: init + 2 control_range.
    state["log_kappa"] = (meta.log_kappa_init + 2.0 * args.control_range).expand_as(state["log_kappa"]).clone()
    assert state["log_kappa"].max() > 19.0  # the wide rows reach past torch's NaN threshold
    noise = meta.draw_noise(state, generator)
    weights = meta.sample(state, noise)
    assert all(torch.isfinite(value).all() for value in weights.values())
    kappa = state["log_kappa"].clone().requires_grad_()
    sampled = meta.sample({**state, "log_kappa": kappa}, noise)
    sum(value.sum() for value in sampled.values()).backward()
    assert torch.isfinite(kappa.grad).all()


# --- scale v3: frozen rule components ------------------------------------------------------------------------


def test_frozen_components_keep_their_loaded_values_while_the_rest_meta_learns(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frozen = ("trunk", "reader", "weights_in", "credit")
    args = MW.Args(exp_name="frozen", meta_frozen=frozen, lifetime_steps=8 * 4 * 256, total_timesteps=12 * 4 * 256,
                   **E2E)
    run = Path(MW.main(args))
    saved = torch.load(run / "rule.pt", weights_only=True)
    init = torch.load(run / "rule_init.pt", weights_only=True)
    assert saved["meta_steps"] > 0
    moved = set()
    for name, value in saved["rule"].items():
        if not (name.startswith("reader.") or name.startswith("flat.")):
            continue  # buffers (log_action_scale, ...) are not rule parameters
        component = MW.rule_component(name)
        if component in frozen:
            torch.testing.assert_close(value, init["rule"][name], rtol=0, atol=0, msg=name)
        elif not torch.equal(value, init["rule"][name]):
            moved.add(component)
    assert {"head", "exploration"} <= moved
    scalars = read_scalars(run)
    assert all(scalars[f"meta/grad_norm_{c}"][-1][1] > 0 for c in frozen)  # still measured, just not applied
    assert max(v for _, v in scalars["meta/recompute_logp_error_max"]) < 1e-3


def test_meta_frozen_rejects_unknown_or_every_component():
    base = dict(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS)
    with pytest.raises(ValueError, match="unknown"):
        MW.validate_args(MW.Args(meta_frozen=("trunks",), **base))
    everything = tuple(set(MW.WRITER_COMPONENTS.values()) | {"reader"})
    with pytest.raises(ValueError, match="not all"):
        MW.validate_args(MW.Args(meta_frozen=everything, **base))
    MW.validate_args(MW.Args(meta_frozen=("trunk",), **base))


def test_deployment_applies_its_meta_eps_over_the_saved_optimizer(tmp_path):
    args, layout, state, meta, generator = build()
    optimizer = torch.optim.Adam(meta.parameters(), lr=1e-3, eps=1e-8)
    critic = MW.MetaCritic(OBS).cuda()
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)
    path = str(tmp_path / "rule.pt")
    MW.save_checkpoint(path, {"rule": MW.rule_state_dict(meta), "meta_optimizer": optimizer.state_dict(),
                              "critic": critic.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
                              "lifetime_steps": 1_000_000, "meta_steps": 0, "args": vars(args)})
    MW.load_checkpoint(path, meta, optimizer, critic, critic_optimizer, dataclasses.replace(args, meta_eps=1e-16),
                       "cuda")
    assert optimizer.param_groups[0]["eps"] == 1e-16


# --- scale v4: shared actor init ------------------------------------------------------------------------------


def test_actor_seed_is_per_slot_by_default_and_slot_zeros_when_shared():
    plain, shared = MW.Args(seed=1), MW.Args(seed=1, shared_init=True)
    assert [MW.actor_seed(plain, k, 2) for k in range(3)] == [MW.lifetime_seed(1, k, 2) for k in range(3)]
    assert [MW.actor_seed(shared, k, 2) for k in range(3)] == [MW.lifetime_seed(1, 0, 2)] * 3
    assert MW.actor_seed(shared, 1, 0) != MW.actor_seed(shared, 1, 1)  # each lifetime still draws a fresh actor


def test_shared_init_starts_every_slot_from_one_actor_with_its_own_noise(tmp_path, monkeypatch):
    args = MW.Args(num_agents=3, num_envs=ENVS, num_steps=STEPS, shared_init=True)
    layout = MW.Layout(OBS, 2 * ACT, 43)
    state = MW.initial_state(layout, args, "cuda", [MW.actor_seed(args, k, 0) for k in range(3)])
    for name in MW.GROUPS:
        assert torch.equal(state[name][0], state[name][1]) and torch.equal(state[name][0], state[name][2])
    meta = MW.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    noise = meta.draw_noise(state, torch.Generator(device="cuda").manual_seed(0))
    assert not torch.equal(noise["wide"][0], noise["wide"][1])
    monkeypatch.chdir(tmp_path)
    run = MW.Args(exp_name="shared", shared_init=True, lifetime_steps=8 * 4 * 256, total_timesteps=10 * 4 * 256,
                  **E2E)
    scalars = read_scalars(Path(MW.main(run)))
    assert max(v for _, v in scalars["meta/recompute_logp_error_max"]) < 1e-3


# --- scale v5: friction on the write head ---------------------------------------------------------------------


def test_head_memory_decays_only_the_write_head_after_each_meta_step(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    common = dict(lifetime_steps=8 * 4 * 256, total_timesteps=10 * 4 * 256, **E2E)
    plain = torch.load(Path(MW.main(MW.Args(exp_name="plain", **common))) / "rule.pt", weights_only=True)
    decayed = torch.load(Path(MW.main(MW.Args(exp_name="decay", head_memory=2.0, **common))) / "rule.pt",
                         weights_only=True)
    assert plain["meta_steps"] == decayed["meta_steps"] > 1
    # Halved after every step, the head stays well below the undecayed head; the rest keeps learning.
    for name in ("flat.delta.weight", "flat.delta.bias"):
        assert decayed["rule"][name].norm() < 0.75 * plain["rule"][name].norm(), name
    assert not torch.equal(decayed["rule"]["flat.trunk.0.1.weight"], plain["rule"]["flat.trunk.0.1.weight"])
    assert MW.rule_component("flat.delta.weight") == "head"
    with pytest.raises(ValueError, match="head_memory"):
        MW.validate_args(MW.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, head_memory=0.5))
