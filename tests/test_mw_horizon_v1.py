"""MW horizon v1: windowed outer loss, strided meta-steps and deduplicated rule snapshots on top of v13."""
import dataclasses
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.func import functional_call

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MW = load("mw_horizon_v1", "cleanrl/meta_writer/ppo_continuous_action_mw_horizon_v1.py")
V13 = load("meta_writer_v13", "cleanrl/meta_writer/ppo_continuous_action_meta_writer_v13.py")
T13 = load("test_meta_writer_v13", "tests/test_meta_writer_v13.py")

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
AGENTS, ENVS = T13.AGENTS, T13.ENVS
rollout, perturb_heads, read_scalars, assert_same_checkpoint = (
    T13.rollout, T13.perturb_heads, T13.read_scalars, T13.assert_same_checkpoint)


def build(noise="power_spherical"):
    torch.manual_seed(0)
    args = MW.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=T13.STEPS, noise=noise)
    layout = MW.Layout(T13.OBS, 2 * T13.ACT, 43)
    state = MW.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = MW.MetaWriter(layout, args, torch.zeros(T13.ACT, device="cuda")).cuda()
    perturb_heads(meta)
    return meta, state, torch.Generator(device="cuda").manual_seed(0)


def executed_chain(meta, state, generator, writes, drift=2e-3, share=()):
    """Executed writes with exec_logp on every rollout; writes whose index is in `share` reuse the previous
    write's snapshot object (the rule did not move in between). Returns entries, the final noise and data."""
    data = [rollout(seed=s) for s in range(writes + 1)]
    entries, snapshot = [], None
    for i in range(writes):
        eps = meta.draw_noise(state, generator)
        if i not in share:
            if snapshot is not None:
                with torch.no_grad():
                    for p in meta.parameters():
                        p.add_(drift * torch.randn_like(p))
            snapshot = {name: p.detach().clone() for name, p in meta.named_parameters()}
        with torch.no_grad():
            data[i]["exec_logp"] = meta.logp(meta.sample(state, eps), data[i])
            # Per agent, as the trainer executes: the reader's bf16 kernels round differently per packing.
            outs = [MW.execute_write(meta, snapshot, MW.agent_rows(state, k), MW.agent_rows(eps, k),
                                     MW.agent_data(data[i], k, ENVS))[0] for k in range(AGENTS)]
            new = {name: torch.cat([out[name] for out in outs]) for name in state}
        entries.append(MW.Write(state, eps, data[i], snapshot, np.ones(AGENTS, dtype=bool)))
        state = new
    noise_now = meta.draw_noise(state, generator)
    with torch.no_grad():
        data[-1]["exec_logp"] = meta.logp(meta.sample(state, noise_now), data[-1])
    return entries, noise_now, data[-1]


def reference_gradient(meta, entries, agent, noise_now, data_now, window):
    """Mean of the window's per-rollout losses, recomputed per agent with one leaf per write, by autograd."""
    leaves = [{n: v.detach().requires_grad_() for n, v in e.rule.items()} for e in entries]
    state, losses = MW.agent_rows(entries[0].previous, agent), []
    rollouts = [(e.noise, e.data) for e in entries[1:]] + [(noise_now, data_now)]
    for m, (entry, leaf) in enumerate(zip(entries, leaves)):
        state = functional_call(meta, leaf, (state, meta.sample(state, MW.agent_rows(entry.noise, agent)),
                                             MW.agent_data(entry.data, agent, ENVS), MW.agent_rows(entry.noise, agent)))[0]
        if m >= len(entries) - window:
            noise, data = rollouts[m]
            now = MW.agent_data(data, agent, ENVS)
            losses.append(-(now["outer_adv"] * meta.logp(meta.sample(state, MW.agent_rows(noise, agent)), now)).mean())
    names = list(entries[0].rule)
    grads = torch.autograd.grad(torch.stack(losses).mean(), [leaf[n] for leaf in leaves for n in names],
                                allow_unused=True)
    return torch.cat([sum(g for g in grads[j::len(names)] if g is not None).reshape(-1) for j in range(len(names))])


def test_window_one_is_v13s_meta_gradient():
    meta, state, generator = build()
    entries, noise_now, now = executed_chain(meta, state, generator, 3)
    for agent in range(AGENTS):
        loss, error, flat, _ = MW.agent_meta_gradient(meta, entries, agent, noise_now, now, ENVS)
        old = V13.agent_meta_gradient(meta, entries, agent, noise_now, now, ENVS)
        torch.testing.assert_close(loss, old[0], rtol=0, atol=0)
        torch.testing.assert_close(error, old[1], rtol=0, atol=0)
        torch.testing.assert_close(flat, old[2], rtol=0, atol=0)


@pytest.mark.parametrize("checkpointed", (False, True))
def test_windowed_loss_differentiates_every_window_rollout_under_the_actor_that_ran_it(checkpointed):
    meta, state, generator = build()
    entries, noise_now, now = executed_chain(meta, state, generator, 4)
    for agent in range(AGENTS):
        loss, error, flat, _ = MW.agent_meta_gradient(meta, entries, agent, noise_now, now, ENVS, checkpointed, 3)
        expected = reference_gradient(meta, entries, agent, noise_now, now, 3)
        # Every window rollout is recomputed from its own stored noise: the executed log-probs come back.
        assert error.item() < 1e-4
        assert torch.cosine_similarity(flat, expected, dim=0) > 0.9999
        torch.testing.assert_close(flat.norm(), expected.norm(), rtol=1e-4, atol=0)
        # Discriminating: the newest rollout alone is a different objective.
        newest = MW.agent_meta_gradient(meta, entries, agent, noise_now, now, ENVS)[2]
        assert torch.cosine_similarity(flat, newest, dim=0) < 0.99
    # A window past the chain's length is the whole chain.
    whole = MW.agent_meta_gradient(meta, entries, 0, noise_now, now, ENVS, False, 4)[2]
    torch.testing.assert_close(whole, reference_gradient(meta, entries, 0, noise_now, now, 4), rtol=1e-3, atol=1e-7)


def test_a_shared_snapshot_is_one_leaf_with_the_summed_gradient():
    meta, state, generator = build()
    entries, noise_now, now = executed_chain(meta, state, generator, 4, share=(1, 3))
    assert entries[1].rule is entries[0].rule and entries[3].rule is entries[2].rule
    for agent in range(AGENTS):
        flat = MW.agent_meta_gradient(meta, entries, agent, noise_now, now, ENVS, False, 2)[2]
        # The reference gives every write its own leaf and sums: the same total derivative.
        expected = reference_gradient(meta, entries, agent, noise_now, now, 2)
        torch.testing.assert_close(flat, expected, rtol=1e-4, atol=1e-8)


E2E = dict(T13.E2E, noise="power_spherical")


def test_defaults_train_exactly_as_v13(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    common = dict(lifetime_steps=8 * 4 * 256, total_timesteps=12 * 4 * 256, **E2E)
    ours = torch.load(Path(MW.main(MW.Args(exp_name="ours", **common))) / "rule.pt", weights_only=True)
    theirs = torch.load(Path(V13.main(V13.Args(exp_name="v13", **common))) / "rule.pt", weights_only=True)
    assert ours["meta_steps"] > 0
    assert_same_checkpoint(ours, theirs)


def test_strided_windowed_training_steps_every_stride_and_recomputes_exactly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # 16 iterations of 1024 slot steps; warmup is 4. Slot 0 resets at iteration 8 (stagger), slot 1 never.
    args = MW.Args(exp_name="strided", lifetime_steps=16 * 4 * 256, total_timesteps=16 * 4 * 256, unroll=6,
                   outer_window=3, meta_stride=3, checkpoint_unroll=True, **E2E)
    run = Path(MW.main(args))
    scalars = read_scalars(run)
    steps = [s for s, _ in scalars["meta/grad_split_cosine"]]
    assert len(steps) == 4 and all((s // (4 * 256)) % 3 == 0 for s in steps)  # iterations 6, 9, 12, 15
    assert torch.load(run / "rule.pt", weights_only=True)["meta_steps"] == 4
    assert max(v for _, v in scalars["meta/recompute_logp_error_max"]) < 1e-3
    assert max(v for _, v in scalars["meta/recompute_rejected"]) == 0.0
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    # The env-split diagnostic fires on meta-steps 0 and 3 (diagnostic_interval 3), whatever the stride.
    assert len(scalars["meta/grad_env_split_cosine"]) == 2
    # The critic still updates every rollout.
    assert len(scalars["critic/value_loss"]) == 16


def test_window_must_fit_the_unroll():
    with pytest.raises(ValueError):
        MW.validate_args(dataclasses.replace(MW.Args(), unroll=4, outer_window=5))


def test_env_split_cosine_is_between_the_two_pair_halves_and_leaves_the_gradient_bitwise():
    meta, state, generator = build()
    entries, noise_now, now = executed_chain(meta, state, generator, 3)
    plain = MW.agent_meta_gradient(meta, entries, 0, noise_now, now, ENVS, False, 2)
    loss, _, flat, cosine = MW.agent_meta_gradient(meta, entries, 0, noise_now, now, ENVS, False, 2, split=True)
    assert plain[3] is None
    torch.testing.assert_close(flat, plain[2], rtol=0, atol=0)
    # Reference: each half's gradient by masking the other half's advantages (ENVS = 4: pairs {0, 2}, {1, 3}).
    halves = []
    for envs in ((0, 2), (1, 3)):
        masked = {**now, "outer_adv": now["outer_adv"].clone()}
        mask = torch.ones(AGENTS * ENVS, dtype=torch.bool, device="cuda")
        mask[list(envs)] = False
        masked["outer_adv"][mask] = 0.0
        entries_masked = [e._replace(data={**e.data, "outer_adv": e.data["outer_adv"].masked_fill(mask[:, None], 0.0)})
                          for e in entries]
        halves.append(MW.agent_meta_gradient(meta, entries_masked, 0, noise_now, masked, ENVS, False, 2)[2])
    expected = torch.cosine_similarity(halves[0], halves[1], dim=0)
    torch.testing.assert_close(cosine, expected, rtol=1e-3, atol=1e-4)


def test_noise_seed_moves_only_the_weight_noise_stream(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    common = dict(lifetime_steps=8 * 4 * 256, total_timesteps=6 * 4 * 256, **E2E)
    base = torch.load(Path(MW.main(MW.Args(exp_name="n0", **common))) / "rule.pt", weights_only=True)
    other = torch.load(Path(MW.main(MW.Args(exp_name="n1", noise_seed=1, **common))) / "rule.pt", weights_only=True)
    assert not torch.equal(base["rule"]["flat.delta.weight"], other["rule"]["flat.delta.weight"])


def test_compiled_strided_training_runs_the_env_split_diagnostic(tmp_path, monkeypatch):
    # retain_graph through compiled backward functions: the diagnostic must work under --compile.
    monkeypatch.chdir(tmp_path)
    args = MW.Args(exp_name="compiled", lifetime_steps=16 * 4 * 256, total_timesteps=10 * 4 * 256, unroll=4,
                   outer_window=2, meta_stride=2, checkpoint_unroll=True,
                   **dict(E2E, compile=True, compile_mode="reduce-overhead"))
    scalars = read_scalars(Path(MW.main(args)))
    assert len(scalars["meta/grad_env_split_cosine"]) >= 1
    assert max(v for _, v in scalars["meta/recompute_logp_error_max"]) < 1e-3


@pytest.mark.parametrize("log_alpha", (19.0, 19.5, 20.0))
def test_gamma_slope_is_finite_and_the_large_shape_limit_at_huge_kappa(log_alpha):
    alpha = torch.full((4096,), math.exp(log_alpha), device="cuda")
    sample = torch._standard_gamma(alpha)
    slope = MW.gamma_slope(alpha, sample)
    assert slope.isfinite().all()
    # dx/dalpha ~ x / alpha at huge alpha (x / alpha -> 1); the limit form matches to O(alpha^-1/2).
    torch.testing.assert_close(slope, sample / alpha, rtol=1e-3, atol=0)
    out = MW.StoredGamma.apply(alpha * 1.01, sample, alpha)
    assert out.isfinite().all()


def test_gamma_slope_matches_torch_below_the_switch():
    alpha = torch.logspace(0, 6.9, 64, device="cuda")
    sample = torch._standard_gamma(alpha)
    torch.testing.assert_close(MW.gamma_slope(alpha, sample), torch._standard_gamma_grad(alpha, sample),
                               rtol=0, atol=0)
    # Continuity at the switch: the limit form agrees with the exact slope at 1e7 (to its O(alpha^-1/2) term).
    a = torch.full((4096,), 0.999e7, device="cuda")
    x = torch._standard_gamma(a)
    torch.testing.assert_close((x + a) / (2 * a), torch._standard_gamma_grad(a, x), rtol=1e-3, atol=0)


@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_in_sample_gain_ratio_is_one_for_the_gradient_write_of_the_same_kl(sign):
    meta, state, generator = build()
    data = rollout()
    eps = meta.draw_noise(state, generator)
    with torch.no_grad():
        weights = meta.sample(state, eps)
        alpha, beta, _ = meta.policy(meta.actor(weights, data["obs"]), data["native"])
    gradient = MW.policy_gradient(meta, weights, state, data, AGENTS)
    direction = meta.layout.unflatten(sign * gradient / gradient.norm(dim=1, keepdim=True))
    with torch.no_grad():
        scale = torch.full((AGENTS,), 3e-3, device="cuda")
        rows, _ = MW.retract(state, direction, scale)
        new = {**state, **rows}
        kl = meta.policy_kl(alpha, beta, state, new, eps, data)
        ratio, gradient_step = MW.in_sample_gain_ratio(meta, state, MW.weight_step(meta.layout, state, new), gradient, alpha, beta,
                                        eps, data, kl)
    torch.testing.assert_close(ratio, torch.full_like(ratio, sign), rtol=0, atol=0.05)
    # The returned gradient write is the probe direction at the same KL: (anti)parallel to the step taken.
    cosine = torch.cosine_similarity(gradient_step, MW.weight_step(meta.layout, state, new), dim=1)
    torch.testing.assert_close(cosine, torch.full_like(cosine, sign), rtol=0, atol=1e-3)


def test_trainer_logs_write_cosine_and_gain_ratio(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = MW.Args(exp_name="diag", lifetime_steps=16 * 4 * 256, total_timesteps=12 * 4 * 256, **E2E)
    scalars = read_scalars(Path(MW.main(args)))
    cosines = [v for _, v in scalars["write/write_cosine"]]
    ratios = [v for _, v in scalars["write/in_sample_gain_ratio"]]
    assert cosines and all(-1.0 - 1e-5 <= v <= 1.0 + 1e-5 for v in cosines)
    assert ratios and all(math.isfinite(v) for v in ratios)
    assert scalars["write/oos_gain"] and scalars["write/oos_gain_gradient_write"]
