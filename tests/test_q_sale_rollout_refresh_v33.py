"""Contracts for q_sale v33: once-per-rollout target refresh, fixed precomputed td0/qlambda targets,
plus v26's zs-input actor, analytic Fisher, host mirror and KL-charged snapshot switch."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta

import cleanrl.ppo_continuous_action_q_sale_pathwise_fisher_pooled_zs_actor_v26 as v26
from cleanrl.ppo_continuous_action_q_sale_rollout_refresh_v33 import (
    ActorTrainer,
    Agent,
    Args,
    CriticTrainer,
    LAPBuffer,
    ZsHostActor,
    analytic_beta_fisher_product,
    exact_beta_kl,
    lambda_returns,
    make_gae_fn,
    validate_args,
)
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v33 mirrors CUDA actors")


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
    aa, bb, cross = torch.polygamma(1, alpha) + common, torch.polygamma(1, beta) + common, common
    vector = torch.randn(sum(w.numel() for w in weights), device="cuda", dtype=torch.float64)

    analytic = analytic_beta_fisher_product(obs, joint1, hidden2, slope, weights, aa, bb, cross, vector)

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


def _system(head_scale=30., **overrides):
    options = dict(num_envs=2, num_steps=8, actor_gradient_batch_size=8, actor_gradient_passes=2,
                   hidden_dim=16, zs_dim=8, critic_batch_size=4, critic_updates_per_rollout=4,
                   replay_capacity=32, actor_validation_samples=4,
                   actor_validation_batch_size=32, actor_kl_refinements=3, actor_kl_target=.003,
                   actor_cg_iterations=30)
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


@pytest.mark.parametrize("mode", ["td0", "qlambda"])
def test_production_lifecycle_switches_snapshot_after_critic_refreshes(mode):
    args = validate_args(Args(critic_target=mode))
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
        critic.begin_phase()
        critic.train_rollout()
        assert critic.target_version == rollout + 1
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
    assert torch.isfinite(critic.target_stats).all()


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


# ---------------------------------------------------------------- v33 targets

def _critic(mode="td0", num_steps=8, num_envs=2, **overrides):
    options = dict(num_envs=num_envs, num_steps=num_steps, actor_gradient_batch_size=num_envs * num_steps,
                   hidden_dim=16, zs_dim=8, critic_batch_size=4, critic_updates_per_rollout=6,
                   next_value_samples=4, critic_target=mode, compile=False)
    options.update(overrides)
    args = validate_args(Args(**options))
    agent = Agent(_spaces(4, 2), args).cuda()
    buffer = LAPBuffer(args.batch_size, 4, 2, torch.device("cuda"))
    return args, agent, buffer, CriticTrainer(agent, buffer, args, torch.device("cuda"))


def _fill(args, buffer, terminations=None, truncations=None, reward_scale=1.):
    shape = (args.num_steps, args.num_envs)
    envs = torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(*shape, -1)
    fields = {"raw_observations": torch.randn(*shape, 4, device="cuda"),
              "raw_next": torch.randn(*shape, 4, device="cuda"),
              "native_actions": torch.rand(*shape, 2, device="cuda").clamp(.01, .99),
              "raw_rewards": reward_scale * torch.randn(*shape, 1, device="cuda"),
              "env_ids": envs, "clusters": envs}
    zeros = torch.zeros(*shape, device="cuda")
    terminations = zeros if terminations is None else terminations
    truncations = zeros if truncations is None else truncations
    buffer.add(fields, terminations, truncations, fresh=True)
    return fields, terminations, truncations


def _reference_lambda(rewards, values, terminations, truncations, gamma, lam):
    """Slow per-env, per-step loop written directly from the qlambda definition."""
    steps, envs = rewards.shape
    result = torch.zeros_like(rewards, dtype=torch.float64)
    for env in range(envs):
        following = None
        for t in reversed(range(steps)):
            r, v = float(rewards[t, env]), float(values[t, env])
            if terminations[t, env]:
                y = r
            elif truncations[t, env] or t == steps - 1:
                y = r + gamma * v
            else:
                y = r + gamma * ((1 - lam) * v + lam * following)
            result[t, env] = following = y
    return result


def _flags(steps, envs, generator):
    terminations = (torch.rand(steps, envs, generator=generator) < .08).float()
    truncations = (torch.rand(steps, envs, generator=generator) < .08).float()
    truncations[5, 0] = terminations[5, 0] = 1.  # gymnasium may report both at a time limit
    truncations[-1, 1], terminations[-1, 1] = 1., 0.  # truncation on the rollout's last step
    terminations[-1, 2], truncations[-1, 2] = 1., 0.  # termination on the rollout's last step
    terminations[0, 3] = 1.
    return terminations.cuda(), truncations.cuda()


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("lam", [0., .5, .95, 1.])
def test_lambda_returns_match_slow_reference_with_every_boundary(compiled, lam):
    generator = torch.Generator().manual_seed(4)
    steps, envs = 64, 5
    terminations, truncations = _flags(steps, envs, generator)
    rewards = torch.randn(steps, envs, generator=generator).cuda()
    values = (10 * torch.randn(steps, envs, generator=generator)).cuda()
    gae_fn = make_gae_fn(SimpleNamespace(compile=compiled))
    result = lambda_returns(gae_fn, rewards, values, terminations, truncations, .99, lam)
    expected = _reference_lambda(rewards.cpu(), values.cpu(), terminations.cpu(), truncations.cpu(), .99, lam)
    torch.testing.assert_close(result.double().cpu(), expected, rtol=1e-5, atol=1e-4)


def _stub_values(trainer):
    """Deterministic V(s') = 50*first canonical coordinate, so targets are checkable exactly."""
    trainer.target_value_fn = lambda next_obs: (50 * next_obs[:, 0], torch.zeros_like(next_obs[:, 0]))


@pytest.mark.parametrize("compiled", [False, True])
def test_qlambda_phase_targets_follow_buffer_layout_and_truncation_finals(compiled, monkeypatch):
    args, agent, buffer, trainer = _critic("qlambda", num_steps=32, num_envs=4, td_lambda=.9, compile=compiled)
    if compiled:  # production path: buffer column views must still reach the Triton kernel
        import cleanrl.shared.gae as gae
        launches, launch = [], gae._launch
        monkeypatch.setattr(gae, "_launch", lambda *a: (launches.append(1), launch(*a))[1])
        torch._dynamo.reset()
        trainer.gae_fn = make_gae_fn(args)
    terminations, truncations = _flags(32, 4, torch.Generator().manual_seed(8))
    fields, *_ = _fill(args, buffer, terminations, truncations)
    _stub_values(trainer)
    trainer.min_target.fill_(-30.), trainer.max_target.fill_(30.)
    trainer.running_min.fill_(-30.), trainer.running_max.fill_(30.)
    trainer.begin_phase()
    # raw_next of a truncated row is its true final observation; that is what V reads.
    canonical = fields["raw_next"].clamp(-10, 10)  # identity normalizers
    values = (50 * canonical[..., 0]).clamp(-30, 30)
    expected = _reference_lambda(fields["raw_rewards"][..., 0].cpu(), values.cpu(), terminations.cpu(),
                                 truncations.cpu(), args.gamma, args.td_lambda)
    torch.testing.assert_close(trainer.targets.view(32, 4).double().cpu(), expected, rtol=1e-5, atol=1e-4)
    assert 0 < float(trainer.target_stats[trainer.target_stat_names.index("bootstrap_clip_fraction")]) < 1
    torch.testing.assert_close(trainer.bootstrap_after.view(32, 4), values)
    if compiled:
        assert launches, "qlambda fell back from the Triton GAE kernel"


def test_lambda_zero_equals_td0_and_td0_matches_formula():
    terminations, truncations = _flags(16, 4, torch.Generator().manual_seed(3))
    results = {}
    for mode, lam in (("td0", .95), ("qlambda", 0.)):
        torch.manual_seed(11)
        args, agent, buffer, trainer = _critic(mode, num_steps=16, num_envs=4, td_lambda=lam)
        torch.manual_seed(12)
        fields, *_ = _fill(args, buffer, terminations, truncations)
        _stub_values(trainer)
        trainer.running_min.fill_(-20.), trainer.running_max.fill_(20.)
        trainer.begin_phase()
        results[mode] = trainer.targets.clone()
    torch.testing.assert_close(results["qlambda"], results["td0"], rtol=1e-6, atol=1e-5)
    bootstrap = (50 * fields["raw_next"].clamp(-10, 10)[..., 0]).clamp(-20, 20).reshape(-1, 1)
    formula = fields["raw_rewards"].reshape(-1, 1) + args.gamma * (1 - terminations.reshape(-1, 1)) * bootstrap
    torch.testing.assert_close(results["td0"], formula)


def test_refresh_happens_once_per_rollout_and_targets_stay_fixed_during_the_phase():
    args, agent, buffer, trainer = _critic("qlambda")
    refreshes = []
    original = trainer.hard_update
    trainer.hard_update = lambda: (refreshes.append(trainer.updates), original())[1]
    with pytest.raises(RuntimeError):
        trainer.train_rollout()
    for rollout in range(3):
        _fill(args, buffer, reward_scale=5.)
        trainer.begin_phase()
        assert len(refreshes) == rollout + 1 and refreshes[-1] == trainer.updates  # before any of this phase's steps
        frozen = {name: p.detach().clone() for name, p in agent.named_parameters()
                  if name.startswith(("critic_target", "fixed_encoder"))}
        torch.testing.assert_close(dict(agent.critic_target.named_parameters()),
                                   dict(agent.critic.named_parameters()))
        targets = trainer.targets.clone()
        trainer.train_rollout()
        assert trainer.target_version == rollout + 1
        # The phase's targets, targets nets and fixed encoder never move during its steps.
        torch.testing.assert_close(trainer.targets, targets, rtol=0, atol=0)
        for name, p in agent.named_parameters():
            if name in frozen:
                torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)
        history = trainer.history
        torch.testing.assert_close(history["targets"], targets[history["indices"]], rtol=0, atol=0)
        assert bool((history["target_versions"] == trainer.target_version).all())
        # The critic did train against them.
        assert any(not torch.equal(p, frozen["critic_target." + n]) for n, p in agent.critic.named_parameters())
        with pytest.raises(RuntimeError):
            trainer.train_rollout()  # a second phase without a refresh is refused
    assert refreshes == [0, args.critic_updates_per_rollout, 2 * args.critic_updates_per_rollout]


def test_clip_range_is_zero_first_then_cumulative_range_of_earlier_phase_targets():
    args, agent, buffer, trainer = _critic("td0")
    seen = []
    for rollout in range(3):
        _fill(args, buffer, reward_scale=3. * (rollout + 1))
        trainer.begin_phase()
        if rollout == 0:
            assert float(trainer.min_target) == float(trainer.max_target) == 0.
            rewards = buffer.data[:buffer.size, buffer.fields["raw_rewards"]]
            torch.testing.assert_close(trainer.targets[:buffer.size], rewards)  # V clipped to [0, 0]
        else:
            assert float(trainer.min_target) == min(s.min() for s in seen)
            assert float(trainer.max_target) == max(s.max() for s in seen)
        seen.append(trainer.targets[:buffer.size].clone())
        trainer.train_rollout()


def test_td0_precomputed_target_matches_v26_on_the_fly_target_in_expectation():
    args, agent, buffer, trainer = _critic("td0", num_steps=16, num_envs=4, next_value_samples=8192)
    _fill(args, buffer, terminations=(torch.rand(16, 4, device="cuda") < .2).float())
    for module in (agent.critic, agent.encoder, agent.actor, agent.actor_encoder):
        _perturb(module, .2)
    with torch.no_grad():
        agent.actor[4].weight.mul_(30.)  # a state-dependent, non-uniform next-action law
    trainer.running_min.fill_(-1e6), trainer.running_max.fill_(1e6)  # range inactive: E[clip] = clip(E)
    trainer.begin_phase()  # installs the target nets from the perturbed live nets
    old_args = v26.validate_args(v26.Args(**{k: v for k, v in vars(args).items()
                                             if k not in {"critic_target", "td_lambda", "next_value_samples"}},
                                          next_policy_samples=1))
    old_agent = v26.Agent(_spaces(4, 2), old_args).cuda()
    old_agent.load_state_dict(agent.state_dict())
    old = v26.CriticTrainer(old_agent, buffer, old_args, torch.device("cuda"))
    old.obs_means.copy_(trainer.obs_means), old.obs_scales.copy_(trainer.obs_scales)
    old.min_target.fill_(-1e6), old.max_target.fill_(1e6)
    observations, actions, next_observations, rewards, terminations = v26.normalize_rows(
        buffer.data[:buffer.size], buffer.fields, old.obs_means, old.obs_scales, old.reward_scales)
    draws = []
    with torch.no_grad():
        for _ in range(2048):
            draws.append(old._critic_loss(observations, actions, next_observations, rewards, terminations)[2])
    draws = torch.stack(draws)
    standard_error = draws.std(0) / np.sqrt(draws.shape[0])
    gap = (trainer.targets[:buffer.size] - draws.mean(0)).abs()
    assert float(draws.std(0).max()) > 0  # the single-draw targets are genuinely noisy
    assert bool((gap <= 5 * standard_error + 1e-4).all()), float((gap / standard_error.clamp_min(1e-8)).max())
