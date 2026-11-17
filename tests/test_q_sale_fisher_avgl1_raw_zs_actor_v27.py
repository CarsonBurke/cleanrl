"""Contracts for q_sale v27: raw-frame AvgL1Norm zs-input actor, exact analytic Fisher, host mirror, KL-charged snapshot switch."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_sale_pathwise_fisher_avgl1_raw_zs_actor_v27 import (
    ActorTrainer,
    Agent,
    Args,
    CriticTrainer,
    LAPBuffer,
    AvgL1HostActor,
    analytic_beta_fisher_product,
    exact_beta_kl,
    validate_args,
)
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v27 mirrors CUDA actors")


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


def test_analytic_fisher_product_matches_autograd_through_avgl1norm_with_zs_input():
    agent = _agent().double()
    actor = agent.actor
    _perturb(actor, 0.3)  # leave the 0.01 head init so tanh/softplus curvature is exercised
    # Raw-scale inputs, as v27 feeds them: velocities far outside [-1, 1].
    obs = torch.randn(64, 17, device="cuda", dtype=torch.float64) * torch.linspace(0.3, 12, 17, device="cuda")
    with torch.no_grad():
        zs = agent.actor_encoder.zs(obs)
    weights = tuple(p.detach().clone() for p in actor.parameters())
    w0, b0, w2, b2, w4, b4 = weights
    pre1 = F.linear(obs, w0, b0)
    scale1 = pre1.abs().mean(-1, keepdim=True).clamp(min=1e-8)
    normed1 = pre1 / scale1
    sign1 = pre1.sign()
    joint1 = torch.cat((normed1.tanh(), zs), -1)
    hidden2 = F.linear(joint1, w2, b2).tanh()
    logits = F.linear(hidden2, w4, b4)
    slope = logits.sigmoid()
    alpha, beta = (1 + F.softplus(logits)).chunk(2, -1)
    common = -torch.polygamma(1, alpha + beta)
    aa, bb, cross = torch.polygamma(1, alpha) + common, torch.polygamma(1, beta) + common, common
    vector = torch.randn(sum(w.numel() for w in weights), device="cuda", dtype=torch.float64)

    analytic = analytic_beta_fisher_product(obs, normed1, scale1, sign1, joint1, hidden2, slope,
                                            weights, aa, bb, cross, vector)

    names = [name for name, _ in actor.named_parameters()]
    def concentrations(flat):
        params, offset = {}, 0
        for name, w in zip(names, weights):
            params[name] = flat[offset:offset + w.numel()].view_as(w)
            offset += w.numel()
        return torch.cat((1 + F.softplus(torch.func.functional_call(actor, params, (obs, zs)))).chunk(2, -1), -1)
    base = torch.cat([w.flatten() for w in weights])
    tangent = torch.func.jvp(concentrations, (base,), (vector,))[1]
    da, db = tangent.chunk(2, -1)
    ga, gb = (aa * da + cross * db) / obs.shape[0], (cross * da + bb * db) / obs.shape[0]
    (expected,) = torch.func.vjp(concentrations, base)[1](torch.cat((ga, gb), -1))
    torch.testing.assert_close(analytic, expected, rtol=1e-10, atol=1e-12)
    # zs reaches the second layer's weight columns: the zs block is not trivially zero.
    w2_grad = expected[w0.numel() + b0.numel():][:w2.numel()].view_as(w2)
    assert w2_grad[:, w0.shape[0]:].abs().max() > 0


def test_host_actor_matches_cuda_actor_and_tracks_snapshot_refresh():
    agent = _agent()
    host = AvgL1HostActor(agent.actor, agent.actor_encoder, 16)
    rng = np.random.default_rng(2)
    for round_ in range(3):
        _perturb(agent.actor, 0.05)
        _perturb(agent.actor_encoder, 0.05)
        obs = (rng.normal(size=(16, 17)) * np.linspace(0.3, 12, 17)).astype(np.float32)
        stale = host(obs).copy()
        host.refresh()
        with torch.no_grad():
            tensor = torch.as_tensor(obs, device="cuda")
            expected = agent.actor(tensor, agent.actor_encoder.zs(tensor)).cpu().numpy()
        np.testing.assert_allclose(host(obs), expected, rtol=1e-4, atol=1e-5)
        if round_:
            assert not np.allclose(stale, expected, rtol=1e-4, atol=1e-5)


def _system(head_scale=30., **overrides):
    options = dict(num_envs=2, num_steps=8, actor_gradient_batch_size=8, actor_gradient_passes=2,
                   hidden_dim=16, zs_dim=8, critic_batch_size=4, critic_updates_per_rollout=4,
                   target_update_samples=8, replay_capacity=32, actor_validation_samples=4,
                   actor_validation_batch_size=32, actor_kl_refinements=3, actor_kl_target=.003,
                   actor_cg_iterations=30)
    options.update(overrides)
    args = validate_args(Args(**options))
    agent = Agent(_spaces(4, 2), args).cuda()
    with torch.no_grad():
        agent.actor[5].weight.mul_(head_scale)  # make the policy actually depend on zs
    return args, agent, ActorTrainer(agent, args, torch.device("cuda"))


def _stage(agent, args):
    policy = torch.randn(args.batch_size, agent.state_dim, device="cuda") * 5
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(policy))
        native = Beta(alpha, beta, validate_args=False).sample().clamp(1e-6, 1 - 1e-6)
        logprob = (Beta(alpha, beta, validate_args=False).log_prob(native) - agent.log_action_scale).sum(-1)
    return policy, .3 * policy + 2, native, logprob, torch.zeros(args.batch_size, device="cuda"), alpha, beta


def _run(args, agent, actor, gain=1.):
    policy, canonical, native, logprob, labels, alpha, beta = _stage(agent, args)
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


def test_switch_whose_kl_alone_exceeds_target_keeps_old_snapshot_and_still_steps():
    args, agent, actor = _system(head_scale=300.)
    before = _snapshot(agent)
    with torch.no_grad():
        for p in agent.fixed_encoder.parameters():
            p.copy_(3 * torch.randn_like(p))
    updates, measured, *_ = _run(args, agent, actor)
    report = actor.zs_report
    assert report["zs_switch_kl"] > args.actor_kl_target
    assert report["zs_switch_accepted"] == 0 and report["zs_switch_feasible"] == 0
    assert report["zs_snapshot_lag"] == 5
    assert _same(before, _snapshot(agent))
    assert updates == 1 and measured <= args.actor_kl_target - args.actor_kl_margin
    assert actor.last_report["joint_kl"] == pytest.approx(measured, rel=1e-6, abs=1e-12)


def test_feasible_switch_is_charged_to_the_trust_budget():
    args, agent, actor = _system()
    with torch.no_grad():
        for p, q in zip(agent.fixed_encoder.parameters(), agent.actor_encoder.parameters()):
            p.copy_(q + .02 * torch.randn_like(q))
    target = [p.detach().clone() for p in agent.fixed_encoder.parameters()]
    updates, measured, *_ = _run(args, agent, actor)
    report = actor.zs_report
    assert 0 < report["zs_switch_kl"] <= args.actor_kl_target - args.actor_kl_margin
    assert report["zs_switch_accepted"] == 1 and report["zs_snapshot_lag"] == 0
    assert _same(target, _snapshot(agent))
    # Total KL to the behavior law (switch plus step) respects the same bound.
    assert updates == 1 and measured <= args.actor_kl_target - args.actor_kl_margin
    assert actor.last_report["joint_kl"] == pytest.approx(measured, rel=1e-6, abs=1e-12)


def test_rejected_step_and_rejected_switch_restore_behavior_law_exactly():
    args, agent, actor = _system()
    with torch.no_grad():
        for p, q in zip(agent.fixed_encoder.parameters(), agent.actor_encoder.parameters()):
            p.copy_(q + .02 * torch.randn_like(q))
    before = {name: p.detach().clone() for name, p in agent.named_parameters()}
    updates, measured, *_ = _run(args, agent, actor, gain=-10.)
    assert updates == 0 and actor.zs_report["zs_switch_accepted"] == 0
    assert any(a["phase"] == "switch_only" for a in actor.last_report["attempts"])
    for name, p in agent.named_parameters():
        if not name.startswith("fixed_encoder"):
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)
    assert measured < 1e-9


def test_production_lifecycle_switches_snapshot_after_critic_refreshes():
    args = validate_args(Args())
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
        assert np.isfinite(report["zs_switch_kl"])
        if report["zs_switch_accepted"]:
            assert _same(_snapshot(agent), list(agent.fixed_encoder.parameters()))
        changes += report["zs_switch_changed"]
        assert actor.last_report["joint_kl"] <= args.actor_kl_target - args.actor_kl_margin
        assert torch.isfinite(actor.metrics_history).all()
    # Near-uniform initial heads make every refreshed-encoder switch cheap in KL.
    assert changes == 3


def test_failed_switched_step_keeps_switch_alone_when_it_passes_the_gain_gate():
    args, agent, actor = _system()
    with torch.no_grad():
        for p, q in zip(agent.fixed_encoder.parameters(), agent.actor_encoder.parameters()):
            p.copy_(q + .02 * torch.randn_like(q))
    target = [p.detach().clone() for p in agent.fixed_encoder.parameters()]
    actor_before = [p.detach().clone() for p in agent.actor.parameters()]
    policy, canonical, native, logprob, labels, alpha, beta = _stage(agent, args)
    references = []

    def gain(reference_alpha, reference_beta, *_):
        references.append((reference_alpha, reference_beta))
        at_old_theta = _same(actor_before, list(agent.actor.parameters()))
        return torch.tensor(1. if at_old_theta else -10., device="cuda"), torch.tensor(.001, device="cuda")

    actor.expected_q_gain = gain
    updates = actor.train_rollout(policy, native, logprob, labels, torch.Generator(device="cuda").manual_seed(3),
                                  critic_observations=canonical, old_alpha=alpha, old_beta=beta, encoder_version=2)
    assert updates == 0 and actor.zs_report["zs_switch_only"] == 1 and actor.zs_report["zs_switch_changed"] == 1
    assert _same(target, _snapshot(agent)) and _same(actor_before, list(agent.actor.parameters()))
    # Every gain comparison is against the stored behavior law, never the switched point.
    assert references and all(a is alpha and b is beta for a, b in references)
    assert actor.last_report["joint_kl"] == pytest.approx(actor.zs_report["zs_switch_kl"], rel=1e-4)  # fp32 eager vs compiled zs
