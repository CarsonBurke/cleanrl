import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer/ppo_continuous_action_meta_writer_v6.py"
SPEC = importlib.util.spec_from_file_location("meta_writer_v6", MODULE_PATH)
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
    # The current (moved) rule would not reproduce them: the mismatch v1's replay had to correct.
    with torch.no_grad():
        moved = meta.step(meta.step(state, meta.sample(state, noise[0]), data[0])[0],
                          meta.sample(meta.step(state, meta.sample(state, noise[0]), data[0])[0], noise[1]),
                          data[1])[0]
    assert (moved["wide"] - executed["wide"]).abs().max() > 1e-3

    logp = meta.logp(meta.sample(recomputed, noise[2]), data[2])
    (-(data[2]["outer_adv"] * logp).mean()).backward()
    # Every write is credited. The zero-initialized output layers learn from the first write on; the paths
    # behind them (reader, row GRU) only once the rule has moved off its init, as by the last write here.
    for index, leaf in enumerate(leaves):
        names = ["backward_pass.credit.weight", "backward_pass.logit_rule.out.weight",
                 "backward_pass.first_rule.out.weight", "backward_pass.top_rule.out.weight", "rows.controls.weight"]
        if index == len(leaves) - 1:
            names += ["reader.embed.weight", "rows.cell.weight_hh"]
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
    torch._dynamo.utils.counters.clear()
    for _ in range(2):
        compiled, leaves = recompute(meta, history)
        meta.logp(meta.sample(compiled, noise[3]), data[3]).sum().backward()
        graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    # The rules run under bf16 autocast, and compiled kernels round differently: rows agree to ~1e-4.
    for name in MW.GROUPS:
        torch.testing.assert_close(compiled[name], eager[name], rtol=0.0, atol=5e-4)
    torch._dynamo.utils.counters["stats"]["unique_graphs"] = 0
    compiled, leaves = recompute(meta, history)
    meta.logp(meta.sample(compiled, noise[3]), data[3]).sum().backward()
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 0, "snapshots must not recompile"


def test_rules_off_is_exact_backprop_and_anchoring_is_exact_at_init():
    _, layout, state, meta, generator = build(noise_init=0.05)
    weights = meta.sample(state, meta.draw_noise(AGENTS, generator))
    data = rollout()
    act = meta.actor(weights, data["obs"])
    alpha, beta, _ = meta.policy(act, data["native"])
    exact, _ = meta.backward_pass(weights, act, alpha, beta, data["native"], None, data["adv"], None, learned=False)
    reference = MW.exact_deltas(meta, weights, data, AGENTS)
    for name in MW.GROUPS:
        torch.testing.assert_close(exact[name].unflatten(0, (AGENTS, ENVS)).mean(1), reference[name],
                                   rtol=2e-4, atol=1e-7)
    _, aux = meta.step(state, weights, data)
    for name in MW.GROUPS:
        assert aux["residual_fraction"][name].item() < 1e-5


def test_anchored_write_keeps_its_cosine_with_backprop_for_any_rule():
    _, layout, state, meta, generator = build(noise_init=0.05)
    with torch.no_grad():
        for p in meta.parameters():
            p.add_(0.5 * torch.randn_like(p))
    weights = meta.sample(state, meta.draw_noise(AGENTS, generator))
    data = rollout()
    _, aux = meta.step(state, weights, data)
    reference = MW.exact_deltas(meta, weights, data, AGENTS)
    bound = math.sqrt(1.0 - meta.residual_ratio ** 2)
    for name in MW.GROUPS:
        target = reference[name] if name == "scalars" else MW.tangent(state[name], reference[name])
        cosine = F.cosine_similarity(aux["deltas"][name], target, dim=-1)
        assert cosine.min().item() >= bound - 1e-3, (name, cosine.min().item())
    assert max(aux["residual_fraction"][name].item() for name in MW.GROUPS) > 0.1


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
