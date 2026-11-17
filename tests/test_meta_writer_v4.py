import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer/ppo_continuous_action_meta_writer_v4.py"
SPEC = importlib.util.spec_from_file_location("meta_writer_v4", MODULE_PATH)
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64


def build(**overrides):
    torch.manual_seed(0)
    args = MW.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, **overrides)
    layout = MW.Layout(OBS, 2 * ACT, 43)
    state = MW.initial_state(layout, args, "cuda")
    meta = MW.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    generator = torch.Generator(device="cuda").manual_seed(0)
    return args, layout, state, meta, generator


def rollout(done_rate=0.02, seed=0):
    rng = np.random.default_rng(seed)
    n = AGENTS * ENVS
    done = rng.random((STEPS, n)) < done_rate
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    data = {
        "obs": randn(n, STEPS, OBS), "native": torch.rand(n, STEPS, ACT, device="cuda", generator=gen) * 0.98 + 0.01,
        "reward": randn(n, STEPS), "rtg": randn(n, STEPS), "adv": randn(n, STEPS),
        "start": torch.zeros(n, STEPS, device="cuda"), "end": torch.as_tensor(done.T, device="cuda").float(),
        "age": torch.rand(n, STEPS, device="cuda", generator=gen), "remaining": torch.rand(n, STEPS, device="cuda"),
        "progress": torch.tensor(0.25, device="cuda"), "segments": MW.packed_segments(done, "cuda"),
        "outer_adv": randn(n, STEPS),
    }
    return data


def test_initial_rows_are_unit_and_sampled_rows_stay_on_the_sphere():
    _, layout, state, meta, generator = build(noise_init=0.3)
    for name in ("narrow", "wide"):
        assert torch.allclose(state[name].norm(dim=-1), torch.ones(()).cuda(), atol=1e-6)
    weights = meta.sample(state, meta.draw_noise(AGENTS, generator))
    for key in ("first_gate", "first_up", "first_down", "second_gate", "second_up", "second_down", "head"):
        assert torch.allclose(weights[key].norm(dim=-1), torch.ones(()).cuda(), atol=1e-5)
    # Angle of a sampled row from its mean is about sigma.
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


def test_host_actor_matches_device_actor():
    _, layout, state, meta, generator = build(noise_init=0.1)
    weights = meta.sample(state, meta.draw_noise(AGENTS, generator))
    host = MW.HostPopulationActor(layout, AGENTS * ENVS)
    host.load(weights)
    obs = np.random.default_rng(1).normal(size=(AGENTS * ENVS, OBS)).astype(np.float32)
    device = meta.actor(weights, torch.as_tensor(obs, device="cuda")[:, None])["y"][:, 0].cpu().numpy()
    np.testing.assert_allclose(host(obs), device, rtol=1e-4, atol=1e-5)


def test_packed_segments_cut_at_rollout_and_episode_starts():
    done = np.zeros((5, 2), dtype=bool)
    done[1, 0] = True  # env 0 restarts at t=2
    done[4, 1] = True  # the last step's boundary belongs to the next rollout
    segments = MW.packed_segments(done, "cpu")
    assert segments["forward"][1].tolist() == [0, 2, 5, 10]
    assert segments["reverse"][1].tolist() == [0, 5, 8, 10]


def test_first_write_is_rowwise_adam_and_keeps_unit_rows():
    args, layout, state, meta, generator = build()
    deltas = {name: torch.randn_like(state[name]) for name in MW.GROUPS}
    new, _ = meta.rows(state, deltas, torch.tensor(0.0, device="cuda"))
    for name in ("narrow", "wide"):
        assert torch.allclose(new[name].norm(dim=-1), torch.ones(()).cuda(), atol=1e-6)
        direction = MW.tangent(state[name], deltas[name])
        expected = args.step_init * direction / direction.square().mean(-1, keepdim=True).sqrt()
        torch.testing.assert_close(new["angle"][:, layout.slices[name]], expected.norm(dim=-1), rtol=1e-4, atol=1e-7)
    scalar = deltas["scalars"]
    torch.testing.assert_close(new["scalars"] - state["scalars"], args.step_init * scalar.sign(), rtol=1e-4, atol=1e-6)


def execute(meta, state, noise, data, drift=0.0):
    """Run executed writes as training does, moving the rule by `drift` between writes."""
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


def test_credited_actor_is_the_executed_actor_and_credits_every_write():
    _, layout, state, meta, generator = build()
    data = [rollout(seed=s) for s in range(4)]
    noise = [meta.draw_noise(AGENTS, generator) for _ in data]
    history, executed = execute(meta, state, noise[:3], data[:3], drift=0.02)
    actor, error, leaves = MW.credited_actor(meta, history, executed, checkpointed=False)
    for name in MW.SAMPLED:
        assert torch.equal(actor[name], executed[name])
    assert error.item() < 1e-5
    logp = meta.logp(meta.sample(actor, noise[3]), data[3])
    (-(data[3]["outer_adv"] * logp).mean()).backward()
    # Write 0 ran the zero-initialized rule, so only its output layers learn; later writes ran a moved rule.
    for index, leaf in enumerate(leaves):
        for name in ("backward_pass.credit.weight", "backward_pass.logit_rule.out.weight",
                     "backward_pass.first_rule.out.weight", "rows.controls.weight",
                     *(("reader.embed.weight",) if index else ())):
            grad = leaf[name].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, (index, name)


def test_each_write_is_credited_only_for_its_direct_effect():
    _, layout, state, meta, generator = build()
    data = [rollout(seed=s) for s in range(3)]
    noise = [meta.draw_noise(AGENTS, generator) for _ in data]
    history, executed = execute(meta, state, noise[:2], data[:2], drift=0.02)

    def oldest_grad(entries):
        actor, _, leaves = MW.credited_actor(meta, entries, executed, checkpointed=False)
        logp = meta.logp(meta.sample(actor, noise[2]), data[2])
        (-(data[2]["outer_adv"] * logp).mean()).backward()
        return leaves[0]["rows.controls.weight"].grad

    # Dropping the newer write does not change the older write's credit: no chain between writes.
    torch.testing.assert_close(oldest_grad(history), oldest_grad(history[:1]))


def test_compiled_checkpointed_credit_matches_eager_without_recompiling():
    _, layout, state, meta, generator = build()
    data = [rollout(seed=s) for s in range(5)]
    noise = [meta.draw_noise(AGENTS, generator) for _ in data]
    history, executed = execute(meta, state, noise[:3], data[:3], drift=0.02)

    def grads():
        actor, error, leaves = MW.credited_actor(meta, history, executed, checkpointed=True)
        logp = meta.logp(meta.sample(actor, noise[3]), data[3])
        (-(data[3]["outer_adv"] * logp).mean()).backward()
        return torch.cat([leaf[name].grad.flatten() for leaf in leaves for name in sorted(leaf)
                          if leaf[name].grad is not None])

    eager = grads()
    meta.backward_pass = torch.compile(meta.backward_pass, dynamic=False)
    meta.rows = torch.compile(meta.rows, dynamic=False)
    meta.actor = torch.compile(MW.actor_forward, dynamic=False)
    rename = lambda name: (name.replace("backward_pass.", "backward_pass._orig_mod.")
                           .replace("rows.", "rows._orig_mod.", 1))
    history = [(s, e, d, {rename(name): v for name, v in rule.items()}) for s, e, d, rule in history]
    assert set(history[0][3]) == set(dict(meta.named_parameters()))
    with torch.no_grad():  # the executed write's graph, as in training
        meta.step(executed, meta.sample(executed, noise[3]), data[3])
    grads()
    torch._dynamo.utils.counters.clear()
    compiled = grads()
    with torch.no_grad():
        meta.step(executed, meta.sample(executed, noise[4]), data[4])
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 0, "steady-state iterations must not recompile"
    # bf16 autocast in the rules: compiled kernels round differently.
    assert F.cosine_similarity(compiled, eager, dim=0) > 0.999


def test_meta_critic_rows_are_unit_and_it_reads_the_agent():
    critic = MW.MetaCritic(OBS, AGENTS).cuda()
    for branch in (critic.first, critic.second):
        assert torch.allclose(branch.gate.weight.norm(dim=1), torch.ones(()).cuda(), atol=1e-6)
        assert torch.allclose(branch.down.weight.norm(dim=0), torch.ones(()).cuda(), atol=1e-6)
    obs = torch.randn(5, OBS, device="cuda")
    codes = torch.eye(AGENTS, device="cuda")
    values = critic(obs[:, None].expand(5, AGENTS, OBS), codes.expand(5, AGENTS, AGENTS))
    assert values.shape == (5, AGENTS) and (values[:, 0] - values[:, 1]).abs().max() > 0


def test_steps_to_cut_counts_through_time_limits_and_the_rollout_end():
    truncated = np.zeros((5, 2), dtype=bool)
    truncated[1, 0] = True
    assert MW.steps_to_cut(truncated)[:, 0].tolist() == [2, 1, 3, 2, 1]
    assert MW.steps_to_cut(truncated)[:, 1].tolist() == [5, 4, 3, 2, 1]


def test_weight_noise_is_antithetic_within_each_agent():
    _, _, _, meta, generator = build()
    noise = meta.draw_noise(AGENTS, generator)
    for value in noise.values():
        torch.testing.assert_close(value[:, :ENVS // 2], -value[:, ENVS // 2:])
