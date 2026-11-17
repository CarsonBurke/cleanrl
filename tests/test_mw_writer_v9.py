import importlib.util
import math
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"cleanrl/meta_writer/ppo_continuous_action_{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MW, V5 = load("mw_writer_v9"), load("mw_min_v5")
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64


def build(module=MW, perturb=False, **overrides):
    torch.manual_seed(0)
    args = module.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, writer_dim=64, adam_features=True,
                       **overrides)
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
            "outer_adv": torch.randn(n, STEPS, device="cuda", generator=gen),
            "reward_rate": torch.randn(n, device="cuda", generator=gen)}
    with torch.no_grad():
        alpha, beta, logp = meta.policy(meta.actor(weights, data["obs"]), data["native"])
    data.update(alpha=alpha, beta=beta, exec_logp=logp.sum(-1))
    g, _ = module.policy_gradient(meta, weights, state, data, AGENTS)
    hand = module.HandRule(module.dataclasses.replace(args, write_rule="adam"), (AGENTS, layout.weights), "cuda")
    d = hand.direction(layout, state, g)
    extra = {"adam_m": module.unit_rms(hand.m_hat), "adam_v": module.unit_rms(hand.v_hat),
             "adam_direction": module.unit_rms(d)}
    return args, layout, state, meta, noise, weights, data, g, extra


def test_gru_memory_is_mw_min_v5_bitwise():
    *_, state, meta, noise, weights, data, g, extra = build(perturb=True)
    *_, state5, meta5, noise5, weights5, data5, g5, extra5 = build(V5, perturb=True)
    assert [n for n, _ in meta.named_parameters()] == [n for n, _ in meta5.named_parameters()]
    for (name, a), (_, b) in zip(meta.state_dict().items(), meta5.state_dict().items()):
        assert torch.equal(a, b), name
    out, _ = MW.write_population(meta, state, g, data, noise, AGENTS, extra)
    out5, _ = V5.write_population(meta5, state5, g, data5, noise5, AGENTS, extra)
    for a, b in zip(out, out5):
        for name in b:
            assert torch.equal(a[name], b[name]), name


def test_memoryless_key_is_the_normalized_embedding_of_the_current_inputs():
    *_, state, meta, noise, weights, data, g, extra = build(perturb=True, memory="none")
    assert not hasattr(meta.flat, "cell")
    with torch.no_grad():
        a, _, _, _ = meta.flat(g, {"memory": state["memory"]}, extra)
        b, _, _, _ = meta.flat(g, {"memory": torch.randn_like(state["memory"])}, extra)
        torch.testing.assert_close(a["memory"], b["memory"], rtol=0, atol=0)
        torch.testing.assert_close(a["memory"], meta.flat.norm(meta.flat.embed(meta.flat.stack(g, extra))),
                                   rtol=0, atol=0)


def pushed(meta, state, g, extra, writes, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    memory = {key: state[key] for key in meta.memory_keys}
    for _ in range(writes):
        noisy = {k: v + 0.5 * torch.randn(v.shape, device="cuda", generator=gen) for k, v in extra.items()}
        inputs = meta.flat.stack(g + 0.5 * torch.randn(g.shape, device="cuda", generator=gen), noisy)
        memory = {**memory, **MW.push_token(memory, inputs, torch.randn(AGENTS, device="cuda", generator=gen))}
    return memory


def test_push_token_shifts_the_history_and_stores_every_input():
    *_, state, meta, noise, weights, data, g, extra = build(memory="attention", history=4)
    assert state["history"].shape[1:3] == (4, 4)  # 4 tokens of (g, m_hat, v_hat, direction)
    memory = pushed(meta, state, g, extra, 2)
    assert memory["valid"].tolist() == [[0, 0, 1, 1]] * AGENTS
    inputs = meta.flat.stack(g, extra)
    rate = torch.full((AGENTS,), 2.0, device="cuda")
    again = {**memory, **MW.push_token(memory, inputs, rate)}
    torch.testing.assert_close(again["history"][:, :-1], memory["history"][:, 1:], rtol=0, atol=0)
    torch.testing.assert_close(again["history"][:, -1], inputs, rtol=0, atol=0)
    torch.testing.assert_close(again["stats"][:, -1], torch.stack((MW.symlog(rate), MW.symlog(rate - memory["rate"])), -1))
    first = MW.push_token({key: state[key] for key in meta.memory_keys}, inputs, rate)
    assert not first["stats"][:, -1, 1].any()


def test_attention_ignores_empty_slots_and_reads_every_valid_token():
    *_, state, meta, noise, weights, data, g, extra = build(perturb=True, memory="attention", history=6)
    memory = pushed(meta, state, g, extra, 3)
    with torch.no_grad():
        base, _, _, attention = meta.flat(g, memory, extra)
        garbage = {**memory, "history": memory["history"].clone(), "stats": memory["stats"].clone()}
        garbage["history"][:, :3] = torch.randn_like(garbage["history"][:, :3])
        garbage["stats"][:, :3] = 7.0
        empty, _, _, _ = meta.flat(g, garbage, extra)
        torch.testing.assert_close(empty["memory"], base["memory"], rtol=0, atol=0)
        old = {**memory, "history": memory["history"].clone()}
        old["history"][:, 3, 2] += 1.0  # the oldest valid token's v_hat
        moved, _, _, _ = meta.flat(g, old, extra)
        assert not torch.allclose(moved["memory"], base["memory"])
    assert attention.shape == (AGENTS, 2, 8, 6)
    torch.testing.assert_close(attention.sum(-1), torch.ones(AGENTS, 2, 8, device="cuda"))
    assert not attention[..., :3].any()
    entropy, mass = MW.attention_summary(attention)
    assert (entropy <= math.log(3) + 1e-5).all()
    torch.testing.assert_close(sum(mass.values()), torch.tensor(1.0, device="cuda"))


@pytest.mark.parametrize("memory", ["none", "attention"])
def test_arms_start_as_the_identity_and_every_module_learns_through_the_kept_graph(memory):
    args, layout, state, meta, noise, weights, data, g, extra = build(memory=memory, history=8)
    graphs, _ = MW.write_population(meta, state, g, data, noise, AGENTS, extra)
    for k, new in enumerate(graphs):
        for name in MW.GROUPS:
            torch.testing.assert_close(new[name], state[name][k:k + 1], rtol=0, atol=0)
    *_, state, meta, noise, weights, data, g, extra = build(perturb=True, memory=memory, history=8)
    graphs, _ = MW.write_population(meta, state, g, data, noise, AGENTS, extra)
    params = dict(meta.named_parameters())
    mean, count, *_ = MW.meta_gradient(meta, params, graphs, noise, data)  # exactness: the e2e logp_error_max
    assert count.item() == AGENTS
    grads = dict(zip(params, mean.split([p.numel() for p in params.values()])))
    names = ["flat.gradient_in.weight", "flat.adam_v_in.weight", "flat.adam_direction_gate.weight"]
    if memory == "attention":
        names += ["flat.blocks.0.qkv.weight", "flat.blocks.1.mlp.0.weight", "flat.age", "flat.stats_in.weight"]
    for name in names:
        assert torch.isfinite(grads[name]).all() and grads[name].abs().sum() > 0, name


def test_other_memories_refuse_unroll_and_controls():
    with pytest.raises(ValueError):
        MW.validate_args(MW.Args(memory="attention", unroll=2))
    with pytest.raises(ValueError):
        MW.validate_args(MW.Args(memory="none", write_rule="adam"))


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


@pytest.mark.parametrize("memory", ["none", "attention"])
def test_compiled_memory_arm_end_to_end(tmp_path, monkeypatch, memory):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(exp_name="arm", num_agents=1, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=True, adam_features=True, memory=memory,
                   history=4, attention_heads=4)
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    assert scalars["meta/meta_steps"][-1][1] == iterations - 1
    assert all(0.005 <= v <= 0.02 for _, v in scalars["write/kl"][2:])
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
    assert scalars.get("meta/memory_step_cosine")
    if memory == "attention":
        assert [v for _, v in scalars["memory/tokens"]][-1] == 4.0
        assert "memory/attention_mass_age_0" in scalars and scalars["memory/attention_entropy_l1"]
