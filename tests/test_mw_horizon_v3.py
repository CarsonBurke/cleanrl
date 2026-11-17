"""MW horizon v3: mw_min v1 with a K-write recomputed meta-gradient, a windowed outer loss, strided meta-steps,
deduplicated rule snapshots and the within-agent env-split cosine."""
import dataclasses
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
from torch.func import functional_call

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dynamo resolves compiled functions' globals through their module
    spec.loader.exec_module(module)
    return module


MW = load("mw_horizon_v3", "cleanrl/meta_writer/ppo_continuous_action_mw_horizon_v3.py")
MIN = load("mw_min_v1", "cleanrl/meta_writer/ppo_continuous_action_mw_min_v1.py")
TMIN = load("test_mw_min_v1_for_horizon_v3", "tests/test_mw_min_v1.py")
TMIN.MW = MW  # mw_min v1's own suite, run against v3 (its helpers and tests read the module global)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
AGENTS, ENVS = TMIN.AGENTS, TMIN.ENVS
read_scalars = TMIN.read_scalars

# Every mw_min v1 test still holds for v3, whose defaults are mw_min v1's meta-step; except the votes test, which
# unpacks meta_gradient's six returns (v3 appends the env-split cosine): v3's meta_gradient is pinned bitwise to
# mw_min v1's below, so that test's claims carry over.
globals().update({f"{name}_min_v1": test for name, test in list(vars(TMIN).items())
                  if name.startswith("test_") and name != "test_votes_are_unit_per_agent_and_agents_are_independent"})


def prepare(seed=0):
    args, layout, state, meta, generator = TMIN.build()
    TMIN.perturb_heads(meta, seed=seed)
    return meta, state, generator


def executed_chain(meta, state, generator, writes, drift=2e-3, share=()):
    """Executed writes as the trainer runs them (live rule, grad on, per agent); between writes the rule drifts as
    a meta-step would, except before writes whose index is in `share`, which reuse the previous snapshot object.
    Returns the entries, and the noise and data of the rollout the last write produced."""
    params = dict(meta.named_parameters())
    entries, snapshot = [], None
    noise = meta.draw_noise(AGENTS, generator)
    for i in range(writes):
        if i not in share:
            if snapshot is not None:
                with torch.no_grad():
                    for p in meta.parameters():
                        p.add_(drift * torch.randn_like(p))
            snapshot = {name: p.detach().clone() for name, p in params.items()}
        with torch.no_grad():
            weights = meta.sample(state, noise)
        data = TMIN.rollout(meta, weights, seed=i)
        gradient = MW.policy_gradient(meta, weights, state, data, AGENTS)
        graphs, _ = MW.write_population(meta, state, gradient, data, noise, AGENTS)
        entries.append(MW.Write(state, gradient, data, noise, snapshot))
        state = {name: torch.cat([g[name] for g in graphs]).detach() for name in state}
        noise = meta.draw_noise(AGENTS, generator)
    with torch.no_grad():
        weights = meta.sample(state, noise)
    return entries, noise, TMIN.rollout(meta, weights, seed=writes)


def reference_gradient(meta, entries, agent, noise_now, data_now, window, envs=None):
    """The window's mean loss (over the agent's `envs` only, if given) through the recomputed chain with one leaf per
    write, by plain autograd; the gradient summed over the leaves."""
    names = [name for name, _ in meta.named_parameters()]
    leaves = [{n: e.rule[n].detach().requires_grad_() for n in names} for e in entries]
    state, losses = MW.agent_rows(entries[0].previous, agent), []
    rollouts = [(e.noise, e.data) for e in entries[1:]] + [(noise_now, data_now)]
    for m, (entry, leaf) in enumerate(zip(entries, leaves)):
        state = functional_call(meta, leaf, (state, entry.gradient[agent:agent + 1],
                                             MW.agent_data(entry.data, agent, ENVS), MW.agent_rows(entry.noise, agent)))[0]
        if m >= len(entries) - window:
            noise, data = rollouts[m]
            now = MW.agent_data(data, agent, ENVS)
            terms = -(now["outer_adv"] * meta.logp(meta.sample(state, MW.agent_rows(noise, agent)), now))
            losses.append((terms if envs is None else terms[list(envs)]).mean())
    grads = torch.autograd.grad(torch.stack(losses).mean(), [leaf[n] for leaf in leaves for n in names],
                                allow_unused=True)
    return torch.cat([sum((g for g in grads[j::len(names)] if g is not None),
                          torch.zeros_like(entries[0].rule[n])).reshape(-1) for j, n in enumerate(names)])


def unit_mean(flats):
    return sum(f / f.norm() for f in flats) / len(flats)


def close_direction(actual, expected, cosine=0.9999, rtol=1e-4):
    assert torch.cosine_similarity(actual, expected, dim=0) > cosine
    torch.testing.assert_close(actual.norm(), expected.norm(), rtol=rtol, atol=0)


def test_kept_graph_meta_gradient_is_mw_min_v1s_bitwise_with_or_without_the_env_split():
    meta, state, generator = prepare()
    entries, noise_now, now = executed_chain(meta, state, generator, 1)
    entry, params = entries[0], dict(meta.named_parameters())

    def graphs():
        return MW.write_population(meta, entry.previous, entry.gradient, entry.data, entry.noise, AGENTS)[0]

    old = MIN.meta_gradient(meta, params, graphs(), noise_now, now)
    for split in (False, True):
        new = MW.meta_gradient(meta, params, graphs(), noise_now, now, split)
        for a, b in zip(new[:6], old):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert (new[6] is None) != split


def test_a_one_write_chain_is_the_kept_graph_meta_gradient():
    meta, state, generator = prepare()
    entries, noise_now, now = executed_chain(meta, state, generator, 1)
    entry, params = entries[0], dict(meta.named_parameters())
    graphs = MW.write_population(meta, entry.previous, entry.gradient, entry.data, entry.noise, AGENTS)[0]
    kept = MW.meta_gradient(meta, params, graphs, noise_now, now)
    chain = MW.chain_meta_gradient(meta, params, entries, noise_now, now, 1)
    close_direction(chain[0], kept[0], cosine=1 - 1e-6, rtol=1e-5)
    torch.testing.assert_close(chain[3], kept[3], rtol=1e-6, atol=0)
    assert chain[5].item() < 1e-5  # the recomputed policy is the executed one


@pytest.mark.parametrize("window", (1, 2, 4))
def test_the_chain_gradient_flows_through_every_write_and_every_window_rollout(window):
    meta, state, generator = prepare()
    entries, noise_now, now = executed_chain(meta, state, generator, 4)
    params = dict(meta.named_parameters())
    mean, count, _, _, _, error, _ = MW.chain_meta_gradient(meta, params, entries, noise_now, now, window)
    assert count.item() == AGENTS
    # Every rollout of the window is recomputed exactly from its stored inputs under the drifted snapshots.
    assert error.item() < 1e-5
    close_direction(mean, unit_mean([reference_gradient(meta, entries, k, noise_now, now, window)
                                     for k in range(AGENTS)]))
    # Discriminating: the last write alone (K = 1) is a different gradient.
    newest = MW.chain_meta_gradient(meta, params, entries[-1:], noise_now, now, 1)[0]
    assert torch.cosine_similarity(mean, newest, dim=0) < 0.999


def test_a_shared_snapshot_is_one_leaf_with_the_summed_gradient():
    meta, state, generator = prepare()
    entries, noise_now, now = executed_chain(meta, state, generator, 4, share=(1, 3))
    assert entries[1].rule is entries[0].rule and entries[3].rule is entries[2].rule
    mean = MW.chain_meta_gradient(meta, dict(meta.named_parameters()), entries, noise_now, now, 2)[0]
    close_direction(mean, unit_mean([reference_gradient(meta, entries, k, noise_now, now, 2) for k in range(AGENTS)]))


def test_env_split_cosine_is_between_the_even_and_odd_envs_and_leaves_the_gradient_bitwise():
    meta, state, generator = prepare()
    entries, noise_now, now = executed_chain(meta, state, generator, 3)
    params = dict(meta.named_parameters())
    plain = MW.chain_meta_gradient(meta, params, entries, noise_now, now, 2)
    split = MW.chain_meta_gradient(meta, params, entries, noise_now, now, 2, split=True)
    assert plain[6] is None
    torch.testing.assert_close(split[0], plain[0], rtol=0, atol=0)
    expected = []
    for k in range(AGENTS):
        halves = [reference_gradient(meta, entries, k, noise_now, now, 2, envs=envs) for envs in ((0, 2), (1, 3))]
        expected.append(torch.cosine_similarity(halves[0], halves[1], dim=0))
    torch.testing.assert_close(split[6], torch.stack(expected).mean(), rtol=1e-3, atol=1e-4)


def test_horizon_arguments_are_validated():
    for bad in (dict(unroll=4, outer_window=5), dict(meta_stride=0), dict(unroll=0, outer_window=0),
                dict(num_envs=3)):
        with pytest.raises(ValueError):
            MW.validate_args(dataclasses.replace(MW.Args(), **bad))


E, T = 4, 128
E2E = dict(num_agents=2, num_envs=E, num_steps=T, writer_dim=128, env_threads=2, critic_epochs=2)


def run(tmp_path, monkeypatch, name, module=MW, iterations=10, **overrides):
    monkeypatch.chdir(tmp_path)
    args = module.Args(exp_name=name, total_timesteps=E * (1000 + iterations * T), **{**E2E, **overrides})
    return read_scalars(Path(module.main(args)))


def test_defaults_train_exactly_as_mw_min_v1(tmp_path, monkeypatch):
    ours = run(tmp_path, monkeypatch, "ours", compile=False, diagnostic_interval=3)
    theirs = run(tmp_path, monkeypatch, "theirs", module=MIN, compile=False)
    assert ours["meta/meta_steps"][-1][1] == 9
    for tag, values in theirs.items():
        if not tag.startswith(("timing/", "charts/SPS", "charts/population_SPS", "perf/")):
            assert ours[tag] == values, tag
    assert len(ours["meta/grad_env_split_cosine"]) == 3  # meta-steps 0, 3, 6: the run is unchanged by it


def test_unrolled_windowed_strided_training_steps_every_stride_and_recomputes_exactly(tmp_path, monkeypatch):
    # 12 rollouts, meta-steps on iterations 3, 6, 9, 12. The large meta lr makes a stale snapshot visible: the
    # executed write runs the live rule and the recompute its snapshot, so they would disagree.
    scalars = run(tmp_path, monkeypatch, "strided", iterations=12, compile=False, unroll=4, outer_window=3,
                  meta_stride=3, diagnostic_interval=2, meta_learning_rate=1e-3)
    assert scalars["meta/meta_steps"][-1][1] == 4
    assert [v for _, v in scalars["meta/chain_writes"]] == [2.0, 4.0, 4.0, 4.0]
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
    assert len(scalars["meta/grad_env_split_cosine"]) == 2  # meta-steps 0 and 2
    assert len(scalars["critic/value_loss"]) == 12  # the critic still updates every rollout
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])


def test_a_meta_step_every_rollout_through_k_writes_recomputes_exactly(tmp_path, monkeypatch):
    scalars = run(tmp_path, monkeypatch, "k3", compile=False, unroll=3, meta_learning_rate=1e-3)
    assert scalars["meta/meta_steps"][-1][1] == 9
    assert [v for _, v in scalars["meta/chain_writes"]][:3] == [1.0, 2.0, 3.0]
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4


def test_compiled_unrolled_training_runs_the_env_split_diagnostic_and_recomputes_exactly(tmp_path, monkeypatch):
    # retain_graph through compiled backward functions: the diagnostic must work under --compile.
    scalars = run(tmp_path, monkeypatch, "compiled", compile=True, unroll=3, outer_window=2,
                  diagnostic_interval=2, meta_learning_rate=1e-3)
    assert len(scalars["meta/grad_env_split_cosine"]) >= 2
    assert scalars["meta/meta_steps"][-1][1] == 9  # every snapshot leaf got a gradient: no vote was dropped
    assert all(v == 2.0 for _, v in scalars["meta/contributing_agents"])
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
    assert all(0.005 <= v <= 0.02 for _, v in scalars["write/kl"][2:])
