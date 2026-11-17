"""Contracts for q_sale v34: decoupled mean/concentration Beta trust regions and the entropy-target dual.

Carries v26's analytic-Fisher, host-mirror and KL-charged snapshot-switch contracts.
"""
import math
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta, kl_divergence

from cleanrl.ppo_continuous_action_q_sale_decoupled_trust_v34 import (
    ActorTrainer,
    Agent,
    Args,
    CriticTrainer,
    LAPBuffer,
    ZsHostActor,
    action_std,
    analytic_beta_fisher_product,
    beta_split_metrics,
    decoupled_beta_kls,
    validate_args,
)
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v34 mirrors CUDA actors")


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


def _concentrations(n=256, d=3, dtype=torch.float64):
    alpha = 1 + 40 * torch.rand(n, d, device="cuda", dtype=dtype)
    beta = 1 + 40 * torch.rand(n, d, device="cuda", dtype=dtype)
    return alpha, beta


# --------------------------------------------------------------------------- #
# Closed forms
# --------------------------------------------------------------------------- #
def test_decoupled_kls_match_torch_distributions_and_monte_carlo():
    old_a, old_b = _concentrations()
    new_a, new_b = old_a * (1 + .2 * torch.randn_like(old_a)).clamp(.5), old_b * (1 + .2 * torch.randn_like(old_b)).clamp(.5)
    k_old, k_new = old_a + old_b, new_a + new_b
    p_old, p_new = old_a / k_old, new_a / k_new
    old = Beta(old_a, old_b)
    mean_only = Beta(p_new * k_old, (1 - p_new) * k_old)
    conc_only = Beta(p_old * k_new, (1 - p_old) * k_new)
    kl_mean, kl_conc, joint = decoupled_beta_kls(old_a, old_b, new_a, new_b).tolist()
    assert kl_mean == pytest.approx(float(kl_divergence(old, mean_only).sum(-1).mean()), rel=1e-10)
    assert kl_conc == pytest.approx(float(kl_divergence(old, conc_only).sum(-1).mean()), rel=1e-10)
    assert joint == pytest.approx(float(kl_divergence(old, Beta(new_a, new_b)).sum(-1).mean()), rel=1e-10)
    # Independent Monte Carlo check of the mean-only and concentration-only definitions.
    generator = torch.Generator(device="cuda").manual_seed(5)
    x = torch._sample_dirichlet(torch.stack((old_a, old_b), -1)[None].expand(4000, -1, -1, -1).contiguous(),
                                generator=generator)[..., 0].clamp(1e-12, 1 - 1e-12)
    for value, law in ((kl_mean, mean_only), (kl_conc, conc_only)):
        estimate = (old.log_prob(x) - law.log_prob(x)).sum(-1).mean()
        assert float(estimate) == pytest.approx(value, rel=.05)
    # The decomposition is not additive: the p-k cross term survives off p=1/2.
    assert abs(joint - kl_mean - kl_conc) > 1e-4 * joint


def test_split_metrics_are_the_decoupled_kl_hessians_and_sum_to_fisher_minus_cross_term():
    alpha, beta = _concentrations(n=8, d=2)
    mean_aa, mean_bb, mean_cross, conc, information_mean, information_conc = beta_split_metrics(alpha, beta)
    k, p = alpha + beta, alpha / (alpha + beta)
    for i in range(alpha.shape[0]):
        for j in range(alpha.shape[1]):
            a, b, kk, pp = alpha[i, j], beta[i, j], k[i, j], p[i, j]
            # torch.distributions' closed form, independent of the trainer's clamped FP64 one.
            mean_kl = lambda q: kl_divergence(Beta(a, b), Beta(q * kk, (1 - q) * kk))  # noqa: E731
            conc_kl = lambda c: kl_divergence(Beta(a, b), Beta(pp * c, (1 - pp) * c))  # noqa: E731
            h_mean = torch.autograd.functional.hessian(mean_kl, pp.clone())
            h_conc = torch.autograd.functional.hessian(conc_kl, kk.clone())
            torch.testing.assert_close(h_mean, information_mean[i, j], rtol=1e-8, atol=1e-10)
            torch.testing.assert_close(h_conc, information_conc[i, j], rtol=1e-8, atol=1e-10)
    trigamma = lambda x: torch.polygamma(1, x)  # noqa: E731
    joint_aa = trigamma(alpha) - trigamma(k)
    joint_bb = trigamma(beta) - trigamma(k)
    joint_cross = -trigamma(k)
    # Cross information I_pk pulled back: 2 I_pk * dp * dk with dp = (b,-a)/k^2, dk = (1,1).
    cross_information = k * (p * trigamma(alpha) - (1 - p) * trigamma(beta))
    gp_a, gp_b = beta / k.square(), -alpha / k.square()
    torch.testing.assert_close(mean_aa + conc + 2 * cross_information * gp_a, joint_aa, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(mean_bb + conc + 2 * cross_information * gp_b, joint_bb, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(mean_cross + conc + cross_information * (gp_a + gp_b), joint_cross,
                               rtol=1e-9, atol=1e-12)


def test_analytic_fisher_product_matches_autograd_with_zs_input():
    agent = _agent().double()
    actor = agent.actor
    _perturb(actor, 0.3)  # leave the 0.01 head init so tanh/softplus curvature is exercised
    obs = torch.randn(64, 17, device="cuda", dtype=torch.float64) * 2
    with torch.no_grad():
        zs = agent.actor_encoder.zs(obs)
    weights = tuple(p.detach().clone() for p in actor.parameters())
    w0, b0, w2, b2, w4, b4 = weights
    joint1 = torch.cat((F.linear(obs, w0, b0).tanh(), zs), -1)
    hidden2 = F.linear(joint1, w2, b2).tanh()
    logits = F.linear(hidden2, w4, b4)
    slope = logits.sigmoid()
    alpha, beta = (1 + F.softplus(logits)).chunk(2, -1)
    common = -torch.polygamma(1, alpha + beta)
    vector = torch.randn(sum(w.numel() for w in weights), device="cuda", dtype=torch.float64)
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
    mean_aa, mean_bb, mean_cross, conc, _, _ = beta_split_metrics(alpha, beta)
    for aa, bb, cross in ((torch.polygamma(1, alpha) + common, torch.polygamma(1, beta) + common, common),
                          (mean_aa + 7 * conc, mean_bb + 7 * conc, mean_cross + 7 * conc)):
        analytic = analytic_beta_fisher_product(obs, joint1, hidden2, slope, weights, aa, bb, cross, vector)
        ga, gb = (aa * da + cross * db) / obs.shape[0], (cross * da + bb * db) / obs.shape[0]
        (expected,) = torch.func.vjp(concentrations, base)[1](torch.cat((ga, gb), -1))
        torch.testing.assert_close(analytic, expected, rtol=1e-10, atol=1e-12)
    # zs reaches the second layer's weight columns: the zs block is not trivially zero.
    w2_grad = expected[w0.numel() + b0.numel():][:w2.numel()].view_as(w2)
    assert w2_grad[:, w0.shape[0]:].abs().max() > 0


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


# --------------------------------------------------------------------------- #
# Actor trainer
# --------------------------------------------------------------------------- #
def _system(head_scale=30., **overrides):
    options = dict(num_envs=2, num_steps=8, actor_gradient_batch_size=8, actor_gradient_passes=2,
                   hidden_dim=16, zs_dim=8, critic_batch_size=4, critic_updates_per_rollout=4,
                   target_update_samples=8, replay_capacity=32, actor_validation_samples=4,
                   actor_validation_batch_size=32, actor_kl_refinements=3, actor_kl_target=.003,
                   kl_mean_target=.003, kl_conc_target=.0003, actor_cg_iterations=30)
    options.update(overrides)
    args = validate_args(Args(**options))
    agent = Agent(_spaces(4, 2), args).cuda()
    with torch.no_grad():
        agent.actor[4].weight.mul_(head_scale)  # make the policy actually depend on zs
    return args, agent, ActorTrainer(agent, args, torch.device("cuda"))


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
        kl_mean, kl_conc, joint = decoupled_beta_kls(alpha, beta, a, b).tolist()
    return updates, {"mean": kl_mean, "conc": kl_conc, "joint": joint}, policy, alpha, beta


def _limit(args, name):
    return {"mean": args.kl_mean_target, "conc": args.kl_conc_target, "joint": args.actor_kl_target}[name] * (1 - args.actor_kl_relative_margin)


def _snapshot(agent):
    return [p.detach().clone() for p in agent.actor_encoder.parameters()]


def _same(left, right):
    return all(torch.equal(a, b) for a, b in zip(left, right))


@pytest.mark.parametrize("conc_target", [.0003, 1e-5])
def test_decoupled_final_candidate_satisfies_both_constraints(conc_target):
    args, agent, actor = _system(kl_conc_target=conc_target)
    updates, measured, *_ = _run(args, agent, actor)
    report = actor.last_report
    assert updates == 1
    # Independently recomputed on the final theta (eager zs), both budgets hold.
    assert measured["mean"] <= _limit(args, "mean") and measured["conc"] <= _limit(args, "conc")
    for name in ("mean", "conc", "joint"):
        assert report[f"kl_{name}" if name != "joint" else "joint_kl"] == pytest.approx(measured[name], rel=1e-5, abs=1e-12)
    # The step is not timid: one of the two budgets binds (to the test's 3 refinements).
    assert report["budget_utilization"] > .75
    assert report["mean_step_rms_action"] > 0
    if conc_target == 1e-5:
        assert report["kl_conc_utilization"] > .5 and measured["mean"] > 1e-4


def test_decoupled_multiplier_search_maximizes_the_model_gain_over_a_ratio_grid():
    args, agent, actor = _system(actor_multiplier_solves=12, actor_multiplier_tolerance=.01)
    _run(args, agent, actor)
    search = actor.last_report["multiplier_search"]
    best = max(record["model_gain"] for record in search)
    chosen = actor.last_report["multiplier_ratio"]
    budgets = {"mean": _limit(args, "mean"), "conc": _limit(args, "conc")}
    gradient = None
    # Re-solve on a coarse grid from the same basis: no grid ratio beats the searched optimum.
    with torch.no_grad():
        for saved, parameter in zip(actor.rollback_weights, actor.parameters):
            parameter.copy_(saved)
        actor._load_basis()
        raw = actor.gradient_sum
        gradient = raw * (args.max_grad_norm / (raw.norm() + 1e-6)).clamp(max=1)
        for log_ratio in np.linspace(-6, 6, 13):
            ratio = chosen * 10.0 ** log_ratio
            actor._set_metric(ratio)
            direction, _, _ = actor.solve(gradient)
            quadratics = actor._split_quadratics(direction)
            gain = float(gradient @ direction) * actor._model_scale(quadratics, budgets)
            assert gain <= best * (1 + 1e-3)
    record = next(r for r in search if r["multiplier_ratio"] == chosen)
    pressure = (record["q_conc"] / budgets["conc"]) / (record["q_mean"] / budgets["mean"])
    assert abs(math.log(pressure)) <= args.actor_multiplier_tolerance or len(search) == args.actor_multiplier_solves


def test_huge_concentration_budget_reduces_to_a_mean_only_trust_region():
    args, agent, actor = _system(kl_conc_target=1e6)
    updates, measured, *_ = _run(args, agent, actor)
    report = actor.last_report
    assert updates == 1 and math.isfinite(measured["conc"])
    assert measured["mean"] <= _limit(args, "mean") and report["kl_mean_utilization"] > .9
    # Concentration is priced only by damping: the ratio is driven toward zero,
    # and the kept direction is the best-model-gain one along the way.
    assert report["multiplier_ratio"] < 1e-6
    search = report["multiplier_search"]
    assert search[-1]["model_gain"] >= search[0]["model_gain"] > 0


def test_entropy_dual_moves_toward_the_std_target():
    for std_target, direction in ((.9, 1), (1e-3, -1)):
        args, agent, actor = _system(conc_mode="entropy_target", std_target=std_target, entropy_coef_init=1.,
                                     entropy_coef_min=1e-3, entropy_coef_max=1e3, entropy_dual_lr=.5)
        before = actor.log_entropy_coef
        _run(args, agent, actor)
        std = actor.last_report["std_mean"]
        expected = before + .5 * (math.log(std_target) - math.log(std))
        assert actor.log_entropy_coef == pytest.approx(expected)
        assert math.copysign(1, actor.log_entropy_coef - before) == direction
        assert actor.last_report["entropy_coef"] == pytest.approx(1.)
        assert actor.last_report["joint_kl"] <= _limit(args, "joint")
    # The coefficient is clipped to its bounds.
    args, agent, actor = _system(conc_mode="entropy_target", std_target=1e-6, entropy_dual_lr=100.)
    _run(args, agent, actor)
    assert actor.log_entropy_coef == pytest.approx(math.log(args.entropy_coef_min))


def test_entropy_term_raises_entropy_through_concentration_only():
    args, agent, actor = _system(conc_mode="entropy_target", entropy_coef_init=100., entropy_coef_min=100.,
                                 entropy_coef_max=100.)
    staged = _stage(agent, args)
    policy = staged[0]
    with torch.no_grad():
        before = action_std(*agent.policy(policy), agent.log_action_scale).mean()
    actor.load_rollout(policy, staged[2], staged[3], staged[4], staged[1])
    actor.capture()  # as in train_rollout: graphs are captured before any eager actor backward
    gradient = actor._entropy_gradient()
    # Autograd reference with the mean detached.
    alpha, beta = agent.policy(policy, actor.actor_zs)
    total = alpha + beta
    mean = (alpha / total).detach()
    entropy = Beta(mean * total, (1 - mean) * total).entropy().sum(-1).mean()
    expected = torch.cat([g.flatten() for g in torch.autograd.grad(entropy, list(agent.actor.parameters()))])
    torch.testing.assert_close(gradient, expected.double(), rtol=1e-5, atol=1e-7)
    # A dominant entropy coefficient makes the accepted joint-KL step widen the policy.
    updates, measured, *_ = _run(args, agent, actor, staged=staged)
    with torch.no_grad():
        after = action_std(*agent.policy(policy), agent.log_action_scale).mean()
    assert updates == 1 and measured["joint"] <= _limit(args, "joint")
    assert after > before
    assert actor.last_report["effective_entropy_coef"] > 0


def test_entropy_dual_holds_when_the_gain_gate_rejects_the_step():
    args, agent, actor = _system(conc_mode="entropy_target", std_target=.9, entropy_coef_init=1.,
                                 entropy_coef_min=1e-3, entropy_coef_max=1e3)
    before = actor.log_entropy_coef
    updates, measured, *_ = _run(args, agent, actor, gain=-10.)
    assert updates == 0 and measured["joint"] < 1e-9
    assert actor.log_entropy_coef == before


def test_entropy_step_is_the_natural_step_of_the_lagrangian_with_a_fisher_norm_share():
    args, agent, actor = _system(conc_mode="entropy_target", entropy_coef_init=.5, entropy_coef_min=.5,
                                 entropy_coef_max=.5, actor_cg_iterations=200, actor_cg_tolerance=1e-10)
    _run(args, agent, actor)
    report = actor.last_report
    with torch.no_grad():
        for saved, parameter in zip(actor.rollback_weights, actor.parameters):
            parameter.copy_(saved)
        actor._load_basis()
        raw = actor.gradient_sum
        multiplier = float((args.max_grad_norm / (raw.norm() + 1e-6)).clamp(max=1))
    entropy_gradient = actor._entropy_gradient()
    with torch.no_grad():
        q_direction = actor.solve(raw * multiplier)[0].clone()
        h_direction = actor.solve(entropy_gradient)[0].clone()
        coefficient = report["effective_entropy_coef"] * multiplier
        q_norm, h_norm = float(raw * multiplier @ q_direction), float(entropy_gradient @ h_direction)
        assert coefficient**2 * h_norm == pytest.approx(.5**2 * q_norm, rel=1e-6)
        # One solve of the combined Lagrangian gradient gives the same direction.
        combined = actor.solve(raw * multiplier + coefficient * entropy_gradient)[0].clone()
        # Up to the FP32 Fisher product's CG accuracy.
        assert float((combined - actor.best_direction).norm() / combined.norm()) < 1e-3


# --------------------------------------------------------------------------- #
# v26 snapshot-switch contracts, now charged to every active budget
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("conc_mode", ["decoupled", "entropy_target"])
def test_switch_whose_kl_alone_exceeds_target_keeps_old_snapshot_and_still_steps(conc_mode):
    args, agent, actor = _system(head_scale=300., conc_mode=conc_mode)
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
    assert updates == 1
    for name in actor.constraint_names:
        assert measured[name] <= _limit(args, name)
    assert actor.last_report["joint_kl"] == pytest.approx(measured["joint"], rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("conc_mode", ["decoupled", "entropy_target"])
def test_feasible_switch_is_charged_to_the_trust_budgets(conc_mode):
    args, agent, actor = _system(conc_mode=conc_mode, kl_conc_target=.003)
    with torch.no_grad():
        for p, q in zip(agent.fixed_encoder.parameters(), agent.actor_encoder.parameters()):
            p.copy_(q + .02 * torch.randn_like(q))
    target = [p.detach().clone() for p in agent.fixed_encoder.parameters()]
    updates, measured, *_ = _run(args, agent, actor)
    report = actor.zs_report
    assert 0 < report["zs_switch_kl"] <= _limit(args, "joint")
    assert report["zs_switch_accepted"] == 1 and report["zs_snapshot_lag"] == 0
    assert _same(target, _snapshot(agent))
    # Total KLs to the behavior law (switch plus step) respect the same bounds.
    assert updates == 1
    for name in actor.constraint_names:
        assert measured[name] <= _limit(args, name)
    assert actor.last_report["joint_kl"] == pytest.approx(measured["joint"], rel=1e-6, abs=1e-12)


def test_rejected_step_and_rejected_switch_restore_behavior_law_exactly():
    args, agent, actor = _system(kl_conc_target=.003)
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
    assert measured["joint"] < 1e-9


def test_failed_switched_step_keeps_switch_alone_when_it_passes_the_gain_gate():
    args, agent, actor = _system(kl_conc_target=.003)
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


@pytest.mark.parametrize("conc_mode", ["decoupled", "entropy_target"])
def test_production_lifecycle_switches_snapshot_after_critic_refreshes(conc_mode):
    args = validate_args(Args(conc_mode=conc_mode))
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
        last = actor.last_report
        for name in actor.constraint_names:
            measured = last["joint_kl"] if name == "joint" else last[f"kl_{name}"]
            assert measured <= _limit(args, name)
        assert torch.isfinite(actor.metrics_history).all()
    # Near-uniform initial heads make every refreshed-encoder switch cheap in KL.
    assert changes == 3


def test_validate_args_accepts_production_flags_and_rejects_bad_modes():
    for mode in ("decoupled", "entropy_target"):
        args = validate_args(Args(conc_mode=mode, critic_data="fresh", critic_updates_per_rollout=1024,
                                  compile=True, compile_mode="reduce-overhead", env_threads=2, num_envs=16))
        assert args.batch_size == 16 * 1024
    validate_args(Args(kl_conc_target=1e6))  # the concentration budget is uncapped
    for bad in (dict(conc_mode="joint"), dict(kl_mean_target=.05), dict(kl_conc_target=0.),
                dict(entropy_coef_min=1., entropy_coef_init=.1), dict(actor_multiplier_solves=0)):
        with pytest.raises(ValueError):
            validate_args(Args(**bad))
