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


MW = load("mw_min_v2")
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64


def build():
    torch.manual_seed(0)
    args = MW.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, writer_dim=64)
    layout = MW.Layout(OBS, 2 * ACT, 43)
    state = MW.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = MW.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    gen = torch.Generator(device="cuda").manual_seed(0)
    with torch.no_grad():
        for p in meta.flat.parameters():
            p.add_(1e-2 * torch.randn(p.shape, device="cuda", generator=gen))
    return meta, state, gen


def rollout(meta, state, gen):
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
    return noise, weights, data


def step_rule(meta, gen, scale=1e-3):
    with torch.no_grad():
        for p in meta.parameters():
            p.add_(scale * torch.randn(p.shape, device="cuda", generator=gen))


def test_one_write_chain_under_its_snapshot_matches_the_kept_graph():
    meta, state, gen = build()
    noise, weights, data = rollout(meta, state, gen)
    gradient = MW.policy_gradient(meta, weights, state, data, AGENTS)
    rule = {n: p.detach().clone() for n, p in meta.named_parameters()}
    graphs, _ = MW.write_population(meta, state, gradient, data, noise, AGENTS)
    new = {n: torch.cat([g[n] for g in graphs]).detach() for n in state}
    next_noise, _, next_data = rollout(meta, new, gen)
    params = dict(meta.named_parameters())
    kept = MW.meta_gradient(meta, params, graphs, next_noise, next_data)
    history = [{"previous": state, "gradient": gradient, "data": data, "noise": noise, "rule": rule}]
    chains, leaves = MW.recompute_chains(meta, history, AGENTS)
    recomputed = MW.meta_gradient(meta, params, chains, next_noise, next_data, leaves)
    torch.testing.assert_close(recomputed[0], kept[0], rtol=0, atol=0)


def test_snapshot_chains_reproduce_executed_writes_after_the_rule_moved():
    meta, state, gen = build()
    history, executed = [], []
    for _ in range(3):
        noise, weights, data = rollout(meta, state, gen)
        gradient = MW.policy_gradient(meta, weights, state, data, AGENTS)
        rule = {n: p.detach().clone() for n, p in meta.named_parameters()}
        with torch.no_grad():
            graphs, _ = MW.write_population(meta, state, gradient, data, noise, AGENTS)
        history.append({"previous": state, "gradient": gradient, "data": data, "noise": noise, "rule": rule})
        state = {n: torch.cat([g[n] for g in graphs]) for n in state}
        executed.append(state)
        step_rule(meta, gen)  # the live rule moves after every write
    chains, leaves = MW.recompute_chains(meta, history, AGENTS)
    for k, chain in enumerate(chains):
        for name in MW.GROUPS:
            assert torch.equal(chain[name].detach(), executed[-1][name][k:k + 1]), name
    next_noise, _, next_data = rollout(meta, executed[-1], gen)
    mean, count, *_ = MW.meta_gradient(meta, dict(meta.named_parameters()), chains, next_noise, next_data, leaves)
    assert count.item() == AGENTS and torch.isfinite(mean).all() and mean.norm() > 0
    # every snapshot of the chain contributes
    assert all(rule["flat.delta.weight"].grad is None for rule in leaves)  # grads are returned, not accumulated


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


def test_compiled_unroll_four_end_to_end_recomputes_exactly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 8
    args = MW.Args(exp_name="k4", num_agents=2, num_envs=E, num_steps=T, writer_dim=128, env_threads=2, unroll=4,
                   total_timesteps=E * (1000 + iterations * T), compile=True)
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    assert scalars["meta/meta_steps"][-1][1] == iterations - 1
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
    assert all(0.005 <= v <= 0.02 for _, v in scalars["write/kl"][2:])
