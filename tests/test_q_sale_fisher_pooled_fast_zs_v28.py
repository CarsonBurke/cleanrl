"""Contracts for q_sale v28: v22's fast critic + v26's zs actor + distill/frozen_init/gated snapshots."""
import ast
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_v22 as fast22
from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28 as candidate
from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_pooled_zs_actor_v26 as zs26
from cleanrl.ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28 import (
    ActorTrainer,
    Agent,
    Args,
    CriticTrainer,
    LAPBuffer,
    ZsHostActor,
    analytic_beta_fisher_product,
    analytic_beta_kl_descent,
    exact_beta_kl,
    validate_args,
)
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v28 mirrors CUDA actors")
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


def _agent(state_dim=17, action_dim=6):
    args = SimpleNamespace(baseline_samples=4, zs_dim=32, hidden_dim=32)
    return Agent(_spaces(state_dim, action_dim), args).cuda()


def _perturb(module, scale):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale * torch.randn_like(p))


def _definitions(filename):
    return {node.name: node for node in ast.parse((ROOT/filename).read_text()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))}


def test_fast_critic_is_v22_and_zs_model_is_v26():
    mine = _definitions("ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28.py")
    fast = _definitions("ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_v22.py")
    zs = _definitions("ppo_continuous_action_q_sale_pathwise_fisher_pooled_zs_actor_v26.py")
    same = lambda a, b: ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
    for name in ("CriticTrainer", "LAPBuffer", "normalize_rows", "normalized_gae_inputs", "TrackingObsNorm"):
        assert same(mine[name], fast[name]), name
    for name in ("Agent", "ZsActor", "Encoder", "Critic", "ActorQView", "ZsHostActor", "pathwise_actor_loss",
                 "exact_beta_kl", "exact_beta_kl_dimensions"):
        assert same(mine[name], zs[name]), name


def _fisher_reference(seed_obs=2.):
    agent = _agent().double()
    actor = agent.actor
    _perturb(actor, 0.3)  # leave the 0.01 head init so tanh/softplus curvature is exercised
    obs = torch.randn(64, 17, device="cuda", dtype=torch.float64) * seed_obs
    with torch.no_grad():
        zs = agent.actor_encoder.zs(obs)
    weights = tuple(p.detach().clone() for p in actor.parameters())
    w0, b0, w2, b2, w4, b4 = weights
    joint1 = torch.cat((F.linear(obs, w0, b0).tanh(), zs), -1)
    hidden2 = F.linear(joint1, w2, b2).tanh()
    logits = F.linear(hidden2, w4, b4)
    slope = logits.sigmoid()
    alpha, beta = (1 + F.softplus(logits)).chunk(2, -1)
    names = [name for name, _ in actor.named_parameters()]

    def concentrations(flat):
        params, offset = {}, 0
        for name, w in zip(names, weights):
            params[name] = flat[offset:offset + w.numel()].view_as(w)
            offset += w.numel()
        return torch.cat((1 + F.softplus(torch.func.functional_call(actor, params, (obs, zs)))).chunk(2, -1), -1)
    base = torch.cat([w.flatten() for w in weights])
    return obs, joint1, hidden2, slope, weights, alpha, beta, concentrations, base


def test_analytic_fisher_product_matches_autograd_with_zs_input():
    obs, joint1, hidden2, slope, weights, alpha, beta, concentrations, base = _fisher_reference()
    common = -torch.polygamma(1, alpha + beta)
    aa, bb, cross = torch.polygamma(1, alpha) + common, torch.polygamma(1, beta) + common, common
    vector = torch.randn(base.numel(), device="cuda", dtype=torch.float64)
    analytic = analytic_beta_fisher_product(obs, joint1, hidden2, slope, weights, aa, bb, cross, vector)
    tangent = torch.func.jvp(concentrations, (base,), (vector,))[1]
    da, db = tangent.chunk(2, -1)
    ga, gb = (aa * da + cross * db) / obs.shape[0], (cross * da + bb * db) / obs.shape[0]
    (expected,) = torch.func.vjp(concentrations, base)[1](torch.cat((ga, gb), -1))
    torch.testing.assert_close(analytic, expected, rtol=1e-10, atol=1e-12)
    w0, b0, w2 = weights[:3]
    w2_grad = expected[w0.numel() + b0.numel():][:w2.numel()].view_as(w2)
    assert w2_grad[:, w0.shape[0]:].abs().max() > 0


def test_analytic_kl_descent_is_minus_autograd_kl_gradient():
    obs, joint1, hidden2, slope, weights, alpha, beta, concentrations, base = _fisher_reference()
    old_alpha, old_beta = alpha.detach() * (1 + .3 * torch.rand_like(alpha)), beta.detach() + .4 * torch.rand_like(beta)

    def kl(flat):
        a, b = concentrations(flat).chunk(2, -1)
        return candidate.beta_kl(old_alpha, old_beta, a, b).sum(-1).mean()
    expected = -torch.func.grad(kl)(base)
    analytic = analytic_beta_kl_descent(obs, joint1, hidden2, slope, weights, alpha, beta, old_alpha, old_beta)
    torch.testing.assert_close(analytic, expected, rtol=1e-9, atol=1e-12)


def test_host_actor_matches_cuda_actor_and_tracks_snapshot_refresh():
    agent = _agent()
    host = ZsHostActor(agent.actor, agent.actor_encoder, 16)
    rng = np.random.default_rng(2)
    for round_ in range(3):
        _perturb(agent.actor, 0.05)
        _perturb(agent.actor_encoder, 0.05)
        obs = np.clip(rng.normal(size=(16, 17)) * 2, -10, 10).astype(np.float32)
        stale = host(obs).copy()
        host.refresh()
        with torch.no_grad():
            tensor = torch.as_tensor(obs, device="cuda")
            expected = agent.actor(tensor, agent.actor_encoder.zs(tensor)).cpu().numpy()
        np.testing.assert_allclose(host(obs), expected, rtol=1e-4, atol=1e-5)
        if round_:
            assert not np.allclose(stale, expected, rtol=1e-4, atol=1e-5)


# ---- critic feature cache vs the actor snapshot ----

def _critic_system(rows=64, **overrides):
    options = dict(num_envs=2, num_steps=rows // 2, actor_gradient_batch_size=32, actor_gradient_passes=2,
                   hidden_dim=16, zs_dim=8, critic_batch_size=16, critic_updates_per_rollout=4,
                   target_update_samples=32, replay_capacity=rows, actor_cg_iterations=8,
                   actor_validation_samples=4, actor_validation_batch_size=64)
    options.update(overrides)
    args = validate_args(Args(**options))
    agent = Agent(_spaces(4, 2), args).cuda()
    with torch.no_grad():
        agent.actor[4].weight.mul_(30.)
    buffer = LAPBuffer(rows, 4, 2, torch.device("cuda"))
    trainer = CriticTrainer(agent, buffer, args, torch.device("cuda"))
    shape = (args.num_steps, args.num_envs)
    envs = torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(*shape, -1)
    fields = {"raw_observations": torch.randn(*shape, 4, device="cuda"),
              "raw_next": torch.randn(*shape, 4, device="cuda"),
              "native_actions": torch.rand(*shape, 2, device="cuda") * .8 + .1,
              "raw_rewards": torch.randn(*shape, 1, device="cuda") * 3, "env_ids": envs, "clusters": envs}
    flags = torch.zeros(*shape, device="cuda")
    buffer.add(fields, flags, flags, fresh=True)
    trainer.min_target.fill_(-10.)
    trainer.max_target.fill_(10.)
    return args, agent, buffer, trainer


def _rows(trainer, indices=None):
    data = trainer.buffer.data if indices is None else trainer.buffer.data[indices]
    return candidate.normalize_rows(data, trainer.buffer.fields, trainer.obs_means, trainer.obs_scales,
                                    trainer.reward_scales)


def test_cached_next_policy_reads_actor_snapshot_and_critic_features_read_fixed_encoder():
    _, agent, _, trainer = _critic_system()
    _perturb(agent.fixed_encoder, .5)  # actor snapshot and critic encoder now differ
    trainer.refresh_feature_cache(refresh_policy=True)
    observations, actions, next_observations, _, _ = _rows(trainer)
    with torch.no_grad():
        snapshot_alpha, _ = agent.policy(next_observations, agent.actor_encoder.zs(next_observations))
        fixed_alpha, _ = agent.policy(next_observations, agent.fixed_encoder.zs(next_observations))
        torch.testing.assert_close(trainer.cached_alpha, snapshot_alpha, rtol=2e-5, atol=2e-6)
        assert not torch.allclose(trainer.cached_alpha, fixed_alpha, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(trainer.cached_zs, agent.fixed_encoder.zs(observations), rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(trainer.cached_target_zs, agent.fixed_encoder_target.zs(next_observations),
                                   rtol=2e-5, atol=2e-6)
    # The cached loss equals v26's live loss (agent.policy -> snapshot zs, fixed-encoder features).
    indices = torch.tensor([1, 4, 1, 7, 15, 8, 3, 11, 0, 9, 13, 14, 9, 10, 12, 6], device="cuda")
    arguments = _rows(trainer, indices)
    state = torch.cuda.get_rng_state()
    expected = trainer._critic_loss(*arguments)
    torch.cuda.set_rng_state(state)
    actual = trainer._cached_critic_loss(*arguments, indices)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)


def test_snapshot_change_invalidates_cached_next_policy_at_the_next_burst():
    args, agent, _, trainer = _critic_system()
    trainer.train_rollout()
    stale = trainer.cached_alpha.clone()
    _perturb(agent.actor_encoder, .5)  # what a switch/distill does between bursts
    trainer.train_rollout()
    _, _, next_observations, _, _ = _rows(trainer)
    with torch.no_grad():
        alpha, beta = agent.policy(next_observations)
    torch.testing.assert_close(trainer.cached_alpha, alpha, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(trainer.cached_beta, beta, rtol=2e-5, atol=2e-6)
    assert not torch.equal(stale, trainer.cached_alpha)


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


def _run(args, agent, actor, gain=1., staged=None):
    policy, canonical, native, logprob, labels, alpha, beta = staged or _stage(agent, args)
    actor.expected_q_gain = lambda *a: (torch.tensor(gain, device="cuda"), torch.tensor(.001, device="cuda"))
    generator = torch.Generator(device="cuda").manual_seed(19)
    updates = actor.train_rollout(policy, native, logprob, labels, generator, critic_observations=canonical,
                                  old_alpha=alpha, old_beta=beta, encoder_version=5)
    with torch.no_grad():
        a, b = agent.policy(policy)
        measured = float(exact_beta_kl(alpha, beta, a, b))
    return updates, measured, policy, alpha, beta


def _snapshot(agent):
    return [p.detach().clone() for p in agent.actor_encoder.parameters()]


def _same(left, right):
    return all(torch.equal(a, b) for a, b in zip(left, right))


def _nudge_fixed_encoder(agent, scale=.02):
    with torch.no_grad():
        for p, q in zip(agent.fixed_encoder.parameters(), agent.actor_encoder.parameters()):
            p.copy_(q + scale * torch.randn_like(q))
    return [p.detach().clone() for p in agent.fixed_encoder.parameters()]


def test_gated_switch_whose_kl_alone_exceeds_target_keeps_old_snapshot_and_still_steps():
    args, agent, actor = _system(head_scale=300., zs_snapshot="gated")
    before = _snapshot(agent)
    with torch.no_grad():
        for p in agent.fixed_encoder.parameters():
            p.copy_(3 * torch.randn_like(p))
    updates, measured, *_ = _run(args, agent, actor)
    report = actor.zs_report
    assert report["zs_switch_kl"] > args.actor_kl_target
    assert report["zs_switch_accepted"] == 0 and report["zs_switch_feasible"] == 0
    assert report["zs_snapshot_lag"] == 5 and np.isnan(report["zs_distill_kl_after"])
    assert _same(before, _snapshot(agent))
    assert updates == 1 and measured <= args.actor_kl_target - args.actor_kl_margin
    assert actor.last_report["joint_kl"] == pytest.approx(measured, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("mode", ["gated", "distill"])
def test_feasible_switch_is_charged_to_the_trust_budget(mode):
    args, agent, actor = _system(zs_snapshot=mode)
    target = _nudge_fixed_encoder(agent)
    updates, measured, *_ = _run(args, agent, actor)
    report = actor.zs_report
    assert 0 < report["zs_switch_kl"] <= args.actor_kl_target - args.actor_kl_margin
    assert report["zs_switch_accepted"] == 1 and report["zs_snapshot_lag"] == 0
    assert _same(target, _snapshot(agent))
    assert updates == 1 and measured <= args.actor_kl_target - args.actor_kl_margin
    assert actor.last_report["joint_kl"] == pytest.approx(measured, rel=1e-6, abs=1e-12)
    if mode == "distill":
        assert report["zs_distill_fallback"] == 0
        assert report["zs_distill_kl_after"] < report["zs_distill_kl_before"] == report["zs_switch_kl"]


@pytest.mark.parametrize("mode", ["gated", "distill"])
def test_rejected_step_and_rejected_switch_restore_behavior_law_exactly(mode):
    args, agent, actor = _system(zs_snapshot=mode)
    _nudge_fixed_encoder(agent)
    before = {name: p.detach().clone() for name, p in agent.named_parameters()}
    updates, measured, *_ = _run(args, agent, actor, gain=-10.)
    assert updates == 0 and actor.zs_report["zs_switch_accepted"] == 0
    assert any(a["phase"] == "switch_only" for a in actor.last_report["attempts"])
    for name, p in agent.named_parameters():
        if not name.startswith("fixed_encoder"):
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)
    assert measured < 1e-9


@pytest.mark.parametrize("mode", ["gated", "distill"])
def test_failed_switched_step_keeps_switch_alone_when_it_passes_the_gain_gate(mode):
    args, agent, actor = _system(zs_snapshot=mode)
    target = _nudge_fixed_encoder(agent)
    actor_before = [p.detach().clone() for p in agent.actor.parameters()]
    policy, canonical, native, logprob, labels, alpha, beta = _stage(agent, args)
    references = []

    def gain(reference_alpha, reference_beta, *_):
        references.append((reference_alpha, reference_beta))
        # rollback_weights is the switched (in distill: distilled) start point.
        at_start = _same(actor.rollback_weights, list(agent.actor.parameters()))
        return torch.tensor(1. if at_start else -10., device="cuda"), torch.tensor(.001, device="cuda")

    actor.expected_q_gain = gain
    updates = actor.train_rollout(policy, native, logprob, labels, torch.Generator(device="cuda").manual_seed(3),
                                  critic_observations=canonical, old_alpha=alpha, old_beta=beta, encoder_version=2)
    assert updates == 0 and actor.zs_report["zs_switch_only"] == 1 and actor.zs_report["zs_switch_changed"] == 1
    assert _same(target, _snapshot(agent))
    assert _same(actor.rollback_weights, list(agent.actor.parameters()))
    assert _same(actor_before, list(agent.actor.parameters())) == (mode == "gated")
    # Every gain comparison is against the stored behavior law, never the switched point.
    assert references and all(a is alpha and b is beta for a, b in references)
    expected_kl = actor.zs_report["zs_distill_kl_after" if mode == "distill" else "zs_switch_kl"]
    assert actor.last_report["joint_kl"] == pytest.approx(expected_kl, rel=1e-4)  # fp32 eager vs compiled zs


@pytest.mark.parametrize("nudge,gain,branch", [(.02, 1., "switch_and_step"), (.02, -10., "both_rejected"),
                                               (1., 1., "switch_infeasible")])
def test_gated_reproduces_v26_switch_decision_and_update(nudge, gain, branch):
    reports = []
    for module, extra in ((zs26, {}), (candidate, {"zs_snapshot": "gated"})):
        torch.manual_seed(11)
        args, agent, actor = _system(module=module, **extra)
        torch.manual_seed(12)
        _nudge_fixed_encoder(agent, nudge)
        torch.manual_seed(13)
        staged = _stage(agent, args)
        updates, measured, *_ = _run(args, agent, actor, gain=gain, staged=staged)
        reports.append((updates, measured, dict(actor.zs_report), actor.last_report,
                        {k: v.detach().clone() for k, v in agent.state_dict().items()}))
    (u26, m26, z26, l26, s26), (u28, m28, z28, l28, s28) = reports
    observed = {(1, 1, 1): "switch_and_step", (0, 0, 1): "both_rejected", (1, 0, 0): "switch_infeasible"}
    assert observed[(u26, z26["zs_switch_accepted"], z26["zs_switch_feasible"])] == branch
    assert u26 == u28 and m26 == m28
    assert {k: z28[k] for k in z26} == z26
    assert l26["accepted_scale"] == l28["accepted_scale"] and l26["joint_kl"] == l28["joint_kl"]
    assert [a["joint_kl"] for a in l26["attempts"]] == [a["joint_kl"] for a in l28["attempts"]]
    for name, value in s26.items():
        assert torch.equal(value, s28[name]), name


def _signed_permutation_encoder(agent):
    """New fixed encoder whose zs is P_signed @ old zs exactly: AvgL1Norm is invariant to it."""
    dim = agent.actor_encoder.zs3.out_features
    generator = torch.Generator().manual_seed(4)
    permutation = torch.randperm(dim, generator=generator).cuda()
    signs = (torch.randint(0, 2, (dim,), generator=generator)*2-1).float().cuda()
    with torch.no_grad():
        agent.fixed_encoder.load_state_dict(agent.actor_encoder.state_dict())
        agent.fixed_encoder.zs3.weight.copy_(signs[:, None]*agent.actor_encoder.zs3.weight[permutation])
        agent.fixed_encoder.zs3.bias.copy_(signs*agent.actor_encoder.zs3.bias[permutation])


def test_distill_nearly_zeroes_kl_for_an_exact_invertible_linear_zs_map():
    args, agent, actor = _system(head_scale=100., zs_snapshot="distill", actor_kl_target=.03)
    _signed_permutation_encoder(agent)
    policy, canonical, native, logprob, labels, alpha, beta = _stage(agent, args)
    with torch.no_grad():
        old_zs, new_zs = agent.actor_encoder.zs(policy), agent.fixed_encoder.zs(policy)
        assert not torch.allclose(old_zs, new_zs) and torch.allclose(old_zs.abs().sum(1), new_zs.abs().sum(1))
    actor.load_rollout(policy, native, logprob, labels, canonical)
    actor.capture()
    limit = args.actor_kl_target-args.actor_kl_margin
    before, after, steps, adopted = actor._distill_switch(alpha, beta, limit)
    assert before > .03 and adopted and steps == args.zs_distill_steps == 3
    # A raw switch would blow the whole budget; three Gauss-Newton steps leave ~1e-5.
    assert after < 1e-3*before and after < 3e-5
    assert _same(_snapshot(agent), list(agent.fixed_encoder.parameters()))


def test_distill_strictly_reduces_kl_with_more_gauss_newton_steps():
    args, agent, actor = _system(zs_snapshot="distill", actor_kl_target=.03)
    _nudge_fixed_encoder(agent, .3)
    policy, canonical, native, logprob, labels, alpha, beta = _stage(agent, args)
    actor.load_rollout(policy, native, logprob, labels, canonical)
    actor.capture()
    snapshot, theta = _snapshot(agent), [p.detach().clone() for p in agent.actor.parameters()]
    limit = args.actor_kl_target-args.actor_kl_margin
    afters = []
    for steps in range(4):
        with torch.no_grad():
            for p, saved in zip(agent.actor_encoder.parameters(), snapshot):
                p.copy_(saved)
            for p, saved in zip(agent.actor.parameters(), theta):
                p.copy_(saved)
            for saved, p in zip(actor.behavior_weights, theta):
                saved.copy_(p)
        args.zs_distill_steps = steps
        before, after, accepted, _ = actor._distill_switch(alpha, beta, limit)
        assert accepted == steps
        afters.append(after)
        if not steps:
            assert after == before > 0  # zero steps: the residual is the raw switch KL
    assert all(later < earlier for earlier, later in zip(afters, afters[1:]))


def test_distill_falls_back_when_residual_exceeds_target():
    args, agent, actor = _system(head_scale=300., zs_snapshot="distill", zs_distill_steps=1)
    before = _snapshot(agent)
    actor_before = [p.detach().clone() for p in agent.actor.parameters()]
    with torch.no_grad():
        for p in agent.fixed_encoder.parameters():
            p.copy_(3 * torch.randn_like(p))
    staged = _stage(agent, args)
    original = actor._distill_switch
    seen = {}

    def spy(*a):
        seen["result"] = original(*a)
        # On fallback the behavior actor (theta_old, old snapshot) is back before the Q step.
        seen["actor"] = [p.detach().clone() for p in agent.actor.parameters()]
        return seen["result"]
    actor._distill_switch = spy
    updates, measured, *_ = _run(args, agent, actor, staged=staged)
    report = actor.zs_report
    assert report["zs_distill_kl_after"] > args.actor_kl_target
    assert report["zs_distill_fallback"] == 1 and report["zs_switch_accepted"] == 0
    assert report["zs_distill_kl_after"] <= report["zs_distill_kl_before"]
    assert _same(before, _snapshot(agent)) and _same(actor_before, seen["actor"])
    assert updates == 1 and measured <= args.actor_kl_target - args.actor_kl_margin


def test_distill_accepted_update_total_kl_is_within_target():
    args, agent, actor = _system(zs_snapshot="distill", actor_kl_target=.01)
    _nudge_fixed_encoder(agent, .2)
    updates, measured, *_ = _run(args, agent, actor)
    report = actor.zs_report
    assert updates == 1 and report["zs_switch_accepted"] == 1 and report["zs_distill_fallback"] == 0
    assert report["zs_distill_kl_after"] < report["zs_distill_kl_before"]
    assert report["zs_distill_kl_after"] <= measured <= args.actor_kl_target - args.actor_kl_margin
    assert 0 <= report["zs_distill_cg_relative_residual"] < 1
    # The Q step read the new snapshot's zs and a Fisher linearized at the distilled start point.
    with torch.no_grad():
        torch.testing.assert_close(actor.actor_zs, agent.fixed_encoder.zs(actor.observations), rtol=0, atol=0)
    assert _same(actor.base_weights, actor.rollback_weights)
    assert not _same(actor.rollback_weights, actor.behavior_weights)
    assert actor.last_report["joint_kl"] == pytest.approx(measured, rel=1e-6, abs=1e-12)


def test_frozen_init_never_changes_the_snapshot():
    args, agent, actor = _system(zs_snapshot="frozen_init")
    initial = _snapshot(agent)
    for round_ in range(3):
        _nudge_fixed_encoder(agent, .05*(round_+1))
        updates, measured, *_ = _run(args, agent, actor)
        assert _same(initial, _snapshot(agent))
        report = actor.zs_report
        assert np.isnan(report["zs_switch_kl"]) and np.isnan(report["zs_switch_feasible"])
        assert report["zs_switch_accepted"] == 0 and report["zs_snapshot_lag"] == 5
        assert np.isnan(report["zs_distill_kl_before"])
        assert measured <= args.actor_kl_target - args.actor_kl_margin


def test_validate_args_rejects_unknown_snapshot_mode():
    with pytest.raises(ValueError, match="zs_snapshot"):
        validate_args(Args(zs_snapshot="always"))
    with pytest.raises(ValueError, match="zs_distill_steps"):
        validate_args(Args(zs_distill_steps=-1))
    with pytest.raises(ValueError, match="zs_distill_cg_iterations"):
        validate_args(Args(zs_distill_cg_iterations=0))


def test_production_lifecycle_distills_after_every_critic_burst():
    args = validate_args(Args())
    assert args.zs_snapshot == "distill" and args.critic_feature_cache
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
        assert report["zs_distill_kl_after"] <= report["zs_distill_kl_before"]
        assert _same(_snapshot(agent), list(agent.fixed_encoder.parameters()))
        changes += report["zs_switch_changed"]
        assert actor.last_report["joint_kl"] <= args.actor_kl_target - args.actor_kl_margin
        assert torch.isfinite(actor.metrics_history).all()
    assert changes == 3
