"""Contracts for q_sale v32: v28 with an adaptive, always-adopt distill switch (snapshot never lags)."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_q_sale_fast_zs_current_distill_v32 as candidate
from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28 as v28
from cleanrl.ppo_continuous_action_q_sale_fast_zs_current_distill_v32 import (
    ActorTrainer,
    Agent,
    Args,
    CriticTrainer,
    LAPBuffer,
    exact_beta_kl,
    validate_args,
)
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v32 mirrors CUDA actors")
ROOT = Path(__file__).resolve().parents[1]/"cleanrl"


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(0)


def _spaces(state_dim, action_dim):
    return SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (action_dim,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), np.float32),
    )


def _definitions(filename):
    return {node.name: node for node in ast.parse((ROOT/filename).read_text()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))}


def test_v32_is_v28_outside_the_actor_trainer_and_configuration():
    # v28's tests pin the Fisher/KL algebra, host actor and critic cache; v32 must not touch them.
    mine = _definitions("ppo_continuous_action_q_sale_fast_zs_current_distill_v32.py")
    base = _definitions("ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28.py")
    changed = {"Args", "ActorTrainer", "validate_args", "checkpoint_payload", "main"}
    assert set(mine) == set(base)
    for name in set(base)-changed:
        assert ast.dump(mine[name]) == ast.dump(base[name]), name
    # Within ActorTrainer only the distill switch and the rollout dispatch/report change.
    methods = lambda cls: {n.name: ast.dump(n) for n in cls.body if isinstance(n, ast.FunctionDef)}
    mine_methods, base_methods = methods(mine["ActorTrainer"]), methods(base["ActorTrainer"])
    assert {n for n in base_methods if mine_methods[n] != base_methods[n]} == {
        "_distill_switch", "train_rollout", "controller_state_dict"}


# ---- actor snapshot modes ----

def _system(head_scale=30., module=candidate, **overrides):
    options = dict(num_envs=2, num_steps=8, actor_gradient_batch_size=8, actor_gradient_passes=2,
                   hidden_dim=16, zs_dim=8, critic_batch_size=4, critic_updates_per_rollout=4,
                   target_update_samples=8, replay_capacity=32, actor_validation_samples=4,
                   actor_validation_batch_size=32, actor_kl_refinements=3, actor_kl_target=.003,
                   actor_cg_iterations=30)
    options.update(overrides)
    args = module.validate_args(module.Args(**options))
    agent = module.Agent(_spaces(4, 2), args).cuda()
    with torch.no_grad():
        agent.actor[4].weight.mul_(head_scale)  # make the policy actually depend on zs
    return args, agent, module.ActorTrainer(agent, args, torch.device("cuda"))


def _stage(agent, args):
    policy = torch.randn(args.batch_size, agent.state_dim, device="cuda")
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(policy))
        native = Beta(alpha, beta, validate_args=False).sample().clamp(1e-6, 1 - 1e-6)
        logprob = (Beta(alpha, beta, validate_args=False).log_prob(native) - agent.log_action_scale).sum(-1)
    return policy, .3 * policy + 2, native, logprob, torch.zeros(args.batch_size, device="cuda"), alpha, beta


def _run(args, agent, actor, gain=1., staged=None, encoder_version=5):
    policy, canonical, native, logprob, labels, alpha, beta = staged or _stage(agent, args)
    actor.expected_q_gain = lambda *a: (torch.tensor(gain, device="cuda"), torch.tensor(.001, device="cuda"))
    generator = torch.Generator(device="cuda").manual_seed(19)
    updates = actor.train_rollout(policy, native, logprob, labels, generator, critic_observations=canonical,
                                  old_alpha=alpha, old_beta=beta, encoder_version=encoder_version)
    with torch.no_grad():
        a, b = agent.policy(policy)
        measured = float(exact_beta_kl(alpha, beta, a, b))
    return updates, measured, policy, alpha, beta


def _snapshot(agent):
    return [p.detach().clone() for p in agent.actor_encoder.parameters()]


def _theta(agent):
    return [p.detach().clone() for p in agent.actor.parameters()]


def _same(left, right):
    return all(torch.equal(a, b) for a, b in zip(left, right))


def _nudge_fixed_encoder(agent, scale=.02):
    with torch.no_grad():
        for p, q in zip(agent.fixed_encoder.parameters(), agent.actor_encoder.parameters()):
            p.copy_(q + scale * torch.randn_like(q))
    return [p.detach().clone() for p in agent.fixed_encoder.parameters()]


def _limit(args):
    return args.actor_kl_target - args.actor_kl_margin


def _prepare_distill(args, agent, actor):
    staged = _stage(agent, args)
    policy, canonical, native, logprob, labels, alpha, beta = staged
    actor.load_rollout(policy, native, logprob, labels, canonical)
    actor.capture()
    for saved, p in zip(actor.behavior_weights, agent.actor.parameters()):
        saved.copy_(p)
    return alpha, beta, _snapshot(agent), _theta(agent)


def _reset(agent, actor, snapshot, theta):
    with torch.no_grad():
        for p, saved in zip(agent.actor_encoder.parameters(), snapshot):
            p.copy_(saved)
        for p, saved in zip(agent.actor.parameters(), theta):
            p.copy_(saved)
        for saved, p in zip(actor.behavior_weights, theta):
            saved.copy_(p)


@pytest.mark.parametrize("nudge,gain,mode", [(.02, 1., "gated"), (.02, -10., "gated"), (1., 1., "gated"),
                                             (.02, 1., "frozen_init")])
def test_gated_and_frozen_init_reproduce_v28_exactly(nudge, gain, mode):
    reports = []
    for module in (v28, candidate):
        torch.manual_seed(11)
        args, agent, actor = _system(module=module, zs_snapshot=mode)
        torch.manual_seed(12)
        _nudge_fixed_encoder(agent, nudge)
        torch.manual_seed(13)
        staged = _stage(agent, args)
        updates, measured, *_ = _run(args, agent, actor, gain=gain, staged=staged)
        reports.append((updates, measured, dict(actor.zs_report), actor.last_report,
                        {k: v.detach().clone() for k, v in agent.state_dict().items()}))
    (u28, m28, z28, l28, s28), (u32, m32, z32, l32, s32) = reports
    assert u28 == u32 and m28 == m32
    same = lambda a, b: a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b))
    assert all(same(z28[k], z32[k]) for k in z28)
    assert np.isnan(z32["zs_q_step_skipped"]) and np.isnan(z32["zs_switch_budget_fraction"])
    assert [a["joint_kl"] for a in l28["attempts"]] == [a["joint_kl"] for a in l32["attempts"]]
    for name, value in s28.items():
        assert torch.equal(value, s32[name]), name


def test_distill_switch_is_charged_to_the_budget_and_the_q_step_spends_the_rest():
    args, agent, actor = _system(actor_kl_target=.01)
    target = _nudge_fixed_encoder(agent, .2)
    updates, measured, *_ = _run(args, agent, actor)
    report = actor.zs_report
    assert updates == 1 and report["zs_switch_accepted"] == 1 and report["zs_distill_fallback"] == 0
    assert report["zs_snapshot_lag"] == 0 and _same(target, _snapshot(agent))
    assert report["zs_q_step_skipped"] == 0 and report["zs_distill_goal_reached"] == 1
    residual = report["zs_distill_kl_after"]
    assert residual < report["zs_distill_kl_before"]
    assert report["zs_q_step_budget"] == pytest.approx(_limit(args) - residual)
    assert report["zs_switch_budget_fraction"] == pytest.approx(residual / args.actor_kl_target)
    assert residual <= measured <= _limit(args)
    assert actor.last_report["joint_kl"] == pytest.approx(measured, rel=1e-6, abs=1e-12)
    # The Q step read the new snapshot's zs and a Fisher linearized at the distilled start point.
    with torch.no_grad():
        torch.testing.assert_close(actor.actor_zs, agent.fixed_encoder.zs(actor.observations), rtol=0, atol=0)
    assert _same(actor.base_weights, actor.rollback_weights)
    assert not _same(actor.rollback_weights, actor.behavior_weights)


def test_adaptive_distill_stops_at_the_goal_and_not_before():
    args, agent, actor = _system(head_scale=300., actor_kl_target=.03)
    _nudge_fixed_encoder(agent, .3)
    alpha, beta, snapshot, theta = _prepare_distill(args, agent, actor)
    goal = args.zs_distill_goal_fraction * args.actor_kl_target
    before, after, steps, adopted = actor._distill_switch(alpha, beta, args.zs_switch_kl_cap, goal)
    assert adopted and before > args.actor_kl_target and after <= goal
    assert 2 <= steps < args.zs_distill_max_steps
    # One step fewer has not reached the goal yet: the loop stopped at the first step that did.
    _reset(agent, actor, snapshot, theta)
    args.zs_distill_max_steps = steps - 1
    _, short, short_steps, _ = actor._distill_switch(alpha, beta, args.zs_switch_kl_cap, goal)
    assert short_steps == steps - 1 and short > goal


def test_distill_stops_after_a_step_that_barely_improves():
    args, agent, actor = _system(head_scale=300., actor_kl_target=.03, zs_distill_min_improvement=.999)
    _nudge_fixed_encoder(agent, .3)
    alpha, beta, *_ = _prepare_distill(args, agent, actor)
    before, after, steps, adopted = actor._distill_switch(alpha, beta, args.zs_switch_kl_cap, 1e-12)
    assert steps == 1 and after < before and after > 1e-12  # accepted, but a 99.9% cut was not achieved


def test_distill_strictly_reduces_kl_with_more_gauss_newton_steps():
    args, agent, actor = _system(actor_kl_target=.03, zs_distill_min_improvement=0.)
    _nudge_fixed_encoder(agent, .3)
    alpha, beta, snapshot, theta = _prepare_distill(args, agent, actor)
    afters = []
    for steps in range(4):
        _reset(agent, actor, snapshot, theta)
        args.zs_distill_max_steps = steps
        before, after, accepted, _ = actor._distill_switch(alpha, beta, args.zs_switch_kl_cap, 1e-12)
        assert accepted == steps
        afters.append(after)
        if not steps:
            assert after == before > 0  # zero steps: the residual is the raw switch KL
    assert all(later < earlier for earlier, later in zip(afters, afters[1:]))


def test_residual_above_the_step_budget_is_kept_under_the_cap_and_skips_the_q_step():
    args, agent, actor = _system(zs_distill_max_steps=0)  # residual = raw switch KL
    target = _nudge_fixed_encoder(agent, .3)
    staged = _stage(agent, args)
    with torch.no_grad():
        raw = float(exact_beta_kl(staged[5], staged[6], *agent.policy(staged[0], agent.fixed_encoder.zs(staged[0]))))
    assert raw > _limit(args) - args.zs_q_skip_fraction * args.actor_kl_target
    args.zs_switch_kl_cap = 2 * raw
    behavior_theta = _theta(agent)
    # A clearly negative gain must not undo the switch: it is not a Q-improvement claim.
    updates, measured, *_ = _run(args, agent, actor, gain=-10., staged=staged)
    report = actor.zs_report
    assert updates == 0 and report["zs_q_step_skipped"] == 1 and report["zs_switch_only"] == 1
    assert report["zs_switch_accepted"] == 1 and report["zs_distill_fallback"] == 0
    assert report["zs_snapshot_lag"] == 0 and _same(target, _snapshot(agent))
    assert _same(behavior_theta, _theta(agent))  # zero distill steps: theta_old under the new zs
    assert [a["phase"] for a in actor.last_report["attempts"]] == ["switch_only"]
    assert report["zs_distill_kl_after"] == pytest.approx(raw, rel=1e-4)
    assert _limit(args) < measured <= args.zs_switch_kl_cap
    assert measured == pytest.approx(report["zs_distill_kl_after"], rel=1e-4)  # fp32 eager vs compiled zs


@pytest.mark.parametrize("gain", [1., -10.])
def test_rejected_q_step_keeps_the_distilled_switch(gain):
    args, agent, actor = _system()
    target = _nudge_fixed_encoder(agent)
    policy, canonical, native, logprob, labels, alpha, beta = _stage(agent, args)

    def gate(*_):  # rejects every Q-step candidate; the distilled start point is the rollback point
        at_start = _same(actor.rollback_weights, list(agent.actor.parameters()))
        value = gain if at_start else -10.
        return torch.tensor(value, device="cuda"), torch.tensor(.001, device="cuda")

    actor.expected_q_gain = gate
    updates = actor.train_rollout(policy, native, logprob, labels, torch.Generator(device="cuda").manual_seed(3),
                                  critic_observations=canonical, old_alpha=alpha, old_beta=beta, encoder_version=2)
    report = actor.zs_report
    assert updates == 0 and report["zs_switch_only"] == 1 and report["zs_switch_accepted"] == 1
    assert report["zs_snapshot_lag"] == 0 and report["zs_q_step_skipped"] == 0
    assert _same(target, _snapshot(agent)) and _same(actor.rollback_weights, _theta(agent))
    assert actor.last_report["joint_kl"] == pytest.approx(report["zs_distill_kl_after"], rel=1e-4)


def test_distill_q_gain_gate_compares_candidates_with_the_distilled_start():
    args, agent, actor = _system()
    _nudge_fixed_encoder(agent, .2)
    policy, canonical, native, logprob, labels, alpha, beta = _stage(agent, args)
    calls = []

    def gate(reference_alpha, reference_beta, candidate_alpha, *_):
        calls.append((reference_alpha.clone(), reference_beta.clone(), reference_alpha is alpha))
        return torch.tensor(-10., device="cuda"), torch.tensor(.001, device="cuda")  # reject every trial

    actor.expected_q_gain = gate
    actor.train_rollout(policy, native, logprob, labels, torch.Generator(device="cuda").manual_seed(3),
                        critic_observations=canonical, old_alpha=alpha, old_beta=beta, encoder_version=2)
    assert len(calls) == args.actor_gain_trials + 1
    with torch.no_grad():  # the actor ended at the distilled start: rejection lands there
        start_alpha, start_beta = agent.policy(policy)
    for reference_alpha, reference_beta, is_behavior in calls[:-1]:
        assert not is_behavior and not torch.allclose(reference_alpha, alpha)
        torch.testing.assert_close(reference_alpha, start_alpha, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(reference_beta, start_beta, rtol=1e-4, atol=1e-5)
    assert calls[-1][2]  # the switch-only diagnostic measures the residual's cost against behavior


def test_q_step_is_skipped_when_the_remaining_budget_is_a_small_fraction():
    args, agent, actor = _system(actor_kl_target=.01, zs_q_skip_fraction=.99, zs_distill_max_steps=0)
    target = _nudge_fixed_encoder(agent, .2)
    updates, measured, *_ = _run(args, agent, actor)
    report = actor.zs_report
    residual = report["zs_distill_kl_after"]
    assert 0 < residual <= _limit(args) and 0 < report["zs_q_step_budget"] <= .99*args.actor_kl_target
    assert updates == 0 and report["zs_q_step_skipped"] == 1 and report["zs_switch_only"] == 1
    assert report["zs_snapshot_lag"] == 0 and _same(target, _snapshot(agent))
    assert measured == pytest.approx(residual, rel=1e-4)


def test_failed_gauss_newton_step_is_undone_and_stops_distillation():
    args, agent, actor = _system(head_scale=300., actor_kl_target=.03)
    _nudge_fixed_encoder(agent, .3)
    alpha, beta, _, theta = _prepare_distill(args, agent, actor)
    descent = actor.kl_descent
    actor.kl_descent = lambda *a: -descent(*a)  # an ascent direction never decreases the KL
    before, after, steps, adopted = actor._distill_switch(alpha, beta, 10., 1e-12)
    assert steps == 0 and after == before and adopted
    assert _same(theta, _theta(agent))


def test_nonfinite_switch_kl_falls_back_to_the_exact_behavior_law():
    args, agent, actor = _system()
    snapshot, theta = _snapshot(agent), _theta(agent)
    with torch.no_grad():
        agent.fixed_encoder.zs3.bias.fill_(float("nan"))
    updates, measured, *_ = _run(args, agent, actor)
    report = actor.zs_report
    assert report["zs_distill_fallback"] == 1 and report["zs_distill_goal_reached"] == 0
    assert report["zs_distill_steps"] == 0 and report["zs_snapshot_lag"] == 5
    assert _same(snapshot, _snapshot(agent)) and not _same(theta, _theta(agent))
    assert updates == 1 and measured <= _limit(args)


def test_gated_rejected_step_and_rejected_switch_restore_behavior_law_exactly():
    args, agent, actor = _system(zs_snapshot="gated")
    _nudge_fixed_encoder(agent)
    before = {name: p.detach().clone() for name, p in agent.named_parameters()}
    updates, measured, *_ = _run(args, agent, actor, gain=-10.)
    assert updates == 0 and actor.zs_report["zs_switch_accepted"] == 0
    for name, p in agent.named_parameters():
        if not name.startswith("fixed_encoder"):
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)
    assert measured < 1e-9


def test_distill_falls_back_only_beyond_the_cap():
    args, agent, actor = _system(head_scale=300., zs_distill_max_steps=1, zs_switch_kl_cap=.003)
    before, theta_old = _snapshot(agent), _theta(agent)
    with torch.no_grad():
        for p in agent.fixed_encoder.parameters():
            p.copy_(3 * torch.randn_like(p))
    staged = _stage(agent, args)
    original, seen = actor._distill_switch, {}

    def spy(*a):
        seen["result"] = original(*a)
        seen["actor"] = _theta(agent)  # the behavior actor is back before the Q step
        return seen["result"]
    actor._distill_switch = spy
    updates, measured, *_ = _run(args, agent, actor, staged=staged)
    report = actor.zs_report
    assert report["zs_distill_kl_after"] > args.zs_switch_kl_cap
    assert report["zs_distill_fallback"] == 1 and report["zs_switch_accepted"] == 0
    assert report["zs_snapshot_lag"] == 5 and report["zs_q_step_skipped"] == 0
    assert report["zs_q_step_budget"] == pytest.approx(_limit(args))  # the full budget, as in v28's fallback
    assert _same(before, _snapshot(agent)) and _same(theta_old, seen["actor"])
    assert updates == 1 and measured <= _limit(args)


def _drifting_rollouts(module, rollouts=6, drift=.3):
    """A random-walk fixed encoder with one refresh per rollout and a fresh on-policy behavior law."""
    torch.manual_seed(5)
    args, agent, actor = _system(head_scale=300., module=module)
    torch.manual_seed(6)
    reports = []
    for version in range(1, rollouts+1):
        with torch.no_grad():
            for p in agent.fixed_encoder.parameters():
                p.add_(drift * torch.randn_like(p))
        updates, measured, *_ = _run(args, agent, actor, encoder_version=version)
        reports.append((dict(actor.zs_report), measured, updates))
    return args, reports


def test_snapshot_lag_stays_zero_under_drift_that_makes_v28_fall_back():
    _, old = _drifting_rollouts(v28)
    assert old[0][0]["zs_distill_fallback"] == 1
    assert [r["zs_snapshot_lag"] for r, *_ in old] == list(range(1, 7))  # absorbing: never recovers
    # The gap compounds: the stale snapshot's raw switch KL keeps growing.
    assert old[-1][0]["zs_distill_kl_before"] > old[0][0]["zs_distill_kl_before"]
    args, new = _drifting_rollouts(candidate)
    goal = args.zs_distill_goal_fraction * args.actor_kl_target
    for report, measured, updates in new:
        assert report["zs_snapshot_lag"] == 0 and report["zs_distill_fallback"] == 0
        assert report["zs_switch_accepted"] == 1 and report["zs_switch_changed"] == 1
        assert report["zs_distill_kl_after"] <= goal and report["zs_q_step_skipped"] == 0
        assert updates == 1 and measured <= _limit(args)
    # Staying current keeps each switch small: later raw switch KLs sit below v28's stale ones.
    assert all(n[0]["zs_distill_kl_before"] < o[0]["zs_distill_kl_before"] for n, o in zip(new[1:], old[1:]))


def test_validate_args_rejects_invalid_distill_settings():
    for overrides, match in (({"zs_snapshot": "always"}, "zs_snapshot"),
                             ({"zs_distill_max_steps": -1}, "zs_distill_max_steps"),
                             ({"zs_distill_cg_iterations": 0}, "zs_distill_cg_iterations"),
                             ({"zs_distill_goal_fraction": 0.}, "zs_distill_goal_fraction"),
                             ({"zs_distill_min_improvement": 1.}, "zs_distill_min_improvement"),
                             ({"zs_q_skip_fraction": 1.}, "zs_q_skip_fraction"),
                             ({"zs_switch_kl_cap": .02}, "zs_switch_kl_cap"),
                             ({"zs_switch_kl_cap": math.inf}, "zs_switch_kl_cap")):
        with pytest.raises(ValueError, match=match):
            validate_args(Args(**overrides))


def test_production_lifecycle_adopts_the_current_encoder_after_every_critic_burst():
    args = validate_args(Args())
    assert args.zs_snapshot == "distill" and args.critic_feature_cache
    assert (args.zs_distill_max_steps, args.zs_distill_goal_fraction, args.zs_switch_kl_cap,
            args.zs_distill_cg_iterations) == (10, .25, .1, 20)
    agent = Agent(_spaces(17, 6), args).cuda()
    device = torch.device("cuda")
    buffer = LAPBuffer(args.batch_size, 17, 6, device)
    critic = CriticTrainer(agent, buffer, args, device)
    actor = ActorTrainer(agent, args, device)
    generator = torch.Generator(device="cuda").manual_seed(37)
    changes = 0
    for rollout in range(3):
        policy, canonical, native, logprob, labels, alpha, beta = _stage(agent, args)
        shape = (args.num_steps, args.num_envs)
        envs = torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(*shape, -1)
        fields = {"raw_observations": canonical.view(*shape, 17),
                  "raw_next": torch.randn(*shape, 17, device="cuda"),
                  "native_actions": native.view(*shape, 6),
                  "raw_rewards": torch.randn(*shape, 1, device="cuda") * .1,
                  "env_ids": envs, "clusters": envs}
        flags = torch.zeros(*shape, device="cuda")
        buffer.add(fields, flags, flags, fresh=True)
        critic.train_rollout()
        assert critic.target_version == 4 * (rollout + 1)
        actor.train_rollout(policy, native, logprob, labels, generator, critic_observations=canonical,
                            old_alpha=alpha, old_beta=beta, encoder_version=critic.target_version)
        torch.cuda.synchronize()
        report = actor.zs_report
        assert report["zs_distill_fallback"] == 0 and report["zs_switch_accepted"] == 1
        assert report["zs_snapshot_lag"] == 0
        assert report["zs_distill_kl_after"] <= report["zs_distill_kl_before"]
        assert _same(_snapshot(agent), list(agent.fixed_encoder.parameters()))
        changes += report["zs_switch_changed"]
        assert actor.last_report["joint_kl"] <= args.zs_switch_kl_cap
        assert torch.isfinite(actor.metrics_history).all()
    assert changes == 3
