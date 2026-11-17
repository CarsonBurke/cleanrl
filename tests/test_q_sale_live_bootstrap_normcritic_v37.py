"""Contracts for q_sale v37: live (target-free) TD bootstrap and the RMSNorm residual twin critic on v26."""
import ast
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_q_sale_live_bootstrap_normcritic_v37 as candidate
from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_pooled_zs_actor_v26 as base
from cleanrl.shared.host_actor import SiTUGLUBranch
from cleanrl.shared.norm_residual import NormResidualTrunk
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v37 trains CUDA critics")
ROOT = Path(__file__).resolve().parents[1]/"cleanrl"
V26 = "ppo_continuous_action_q_sale_pathwise_fisher_pooled_zs_actor_v26.py"
V37 = "ppo_continuous_action_q_sale_live_bootstrap_normcritic_v37.py"
MODES = [(bootstrap, arch) for bootstrap in ("live", "target") for arch in ("rmsnorm_residual", "td7")]
STATE, ACTION = 5, 3


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(0)


def _spaces(state_dim, action_dim):
    return SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (action_dim,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), np.float32),
    )


def _perturb(module, scale):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale*torch.randn_like(p))


SMALL = dict(num_envs=2, num_steps=8, actor_gradient_batch_size=8, actor_gradient_passes=2,
             hidden_dim=16, zs_dim=8, critic_batch_size=4, critic_updates_per_rollout=6,
             target_update_samples=8, replay_capacity=32, actor_validation_samples=4,
             actor_validation_batch_size=32, actor_kl_refinements=3, actor_cg_iterations=30,
             next_policy_samples=3, compile=False)


def _system(module=candidate, **overrides):
    args = module.validate_args(module.Args(**{**SMALL, **overrides}))
    device = torch.device("cuda")
    agent = module.Agent(_spaces(STATE, ACTION), args).cuda()
    buffer = module.LAPBuffer(args.batch_size, STATE, ACTION, device)
    return args, agent, buffer, module.CriticTrainer(agent, buffer, args, device)


def _rollout(args, state_dim=STATE, action_dim=ACTION, seed=11):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (args.num_steps, args.num_envs)

    def normal(*size):
        return torch.randn(*shape, *size, device="cuda", generator=generator)

    envs = torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(*shape, -1)
    fields = {"raw_observations": normal(state_dim), "raw_next": normal(state_dim),
              "native_actions": torch.rand(*shape, action_dim, device="cuda", generator=generator).clamp(1e-6, 1-1e-6),
              "raw_rewards": normal(1), "env_ids": envs, "clusters": envs}
    terminations = (torch.rand(*shape, device="cuda", generator=generator) < .25).float()
    return fields, terminations, torch.zeros(*shape, device="cuda")


def _batch(count=12, seed=3):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    observations = torch.randn(count, STATE, device="cuda", generator=generator)
    actions = 2*torch.rand(count, ACTION, device="cuda", generator=generator)-1
    next_observations = torch.randn(count, STATE, device="cuda", generator=generator)
    rewards = torch.randn(count, 1, device="cuda", generator=generator)
    terminations = (torch.rand(count, 1, device="cuda", generator=generator) < .3).float()
    return observations, actions, next_observations, rewards, terminations


def _definitions(filename):
    return {node.name: node for node in ast.parse((ROOT/filename).read_text()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))}


def _methods(node):
    return {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}


def test_only_the_critic_and_its_wiring_differ_from_v26():
    mine, v26 = _definitions(V37), _definitions(V26)
    changed = {"Args", "Agent", "CriticTrainer", "validate_args", "checkpoint_payload", "main"}
    assert set(mine) == set(v26) | {"NormResidualCritic", "make_critic"}
    for name in set(v26)-changed:  # includes the TD7 Critic, the actor trainer, ActorQView and prefit_snapshot
        assert ast.dump(mine[name]) == ast.dump(v26[name]), name
    for owner, touched, added in (("Agent", {"__init__", "q_values"}, set()),
                                  ("CriticTrainer", {"__init__", "_critic_loss", "hard_update", "train_rollout"},
                                   {"refresh_fixed_encoder"})):
        new, old = _methods(mine[owner]), _methods(v26[owner])
        assert set(new) == set(old) | added
        for name in set(old)-touched:
            assert ast.dump(new[name]) == ast.dump(old[name]), f"{owner}.{name}"
    fresh = {"critic_bootstrap": "live", "critic_arch": "rmsnorm_residual", "critic_blocks": 2}
    assert set(vars(candidate.Args())) == set(vars(base.Args())) | set(fresh)
    for field, value in vars(candidate.Args()).items():
        if field != "exp_name":
            assert value == fresh[field] if field in fresh else value == getattr(base.Args(), field), field
    assert candidate.MATCHED_ZS_V26_SHA256 == base.IMPLEMENTATION_SHA256


def test_validate_args_owns_the_mode_specific_target_settings():
    live = candidate.validate_args(candidate.Args(target_update_samples=1000))  # no clock: need not divide
    assert live.critic_bootstrap == "live" and live.target_range is False
    assert candidate.validate_args(candidate.Args(critic_bootstrap="target")).target_range is True
    for bad in (dict(critic_bootstrap="polyak"), dict(critic_arch="mlp"), dict(critic_blocks=0),
                dict(critic_bootstrap="target", target_update_samples=1000)):
        with pytest.raises(ValueError):
            candidate.validate_args(candidate.Args(**bad))


def test_target_td7_mode_initializes_and_computes_the_critic_loss_exactly_as_v26():
    systems = []
    for module, extra in ((base, {}), (candidate, dict(critic_bootstrap="target", critic_arch="td7"))):
        torch.manual_seed(7)
        systems.append(_system(module, **extra))
    (_, old_agent, _, old), (args, agent, _, new) = systems
    assert list(agent.state_dict()) == list(old_agent.state_dict())
    for (name, value), reference in zip(agent.state_dict().items(), old_agent.state_dict().values()):
        torch.testing.assert_close(value, reference, rtol=0, atol=0, msg=name)
    for system in (old_agent, agent):  # distinct live, fixed and lagged networks
        torch.manual_seed(8)
        for module in (system.critic, system.critic_target, system.fixed_encoder, system.fixed_encoder_target):
            _perturb(module, .2)
    torch.manual_seed(9)
    unclipped = old._critic_loss(*_batch())[5]  # v26's own bootstrap under its initial [0, 0] range
    for trainer in (old, new):  # a range that clips the outer rows and passes the middle ones
        trainer.min_target.copy_(unclipped.quantile(.25))
        trainer.max_target.copy_(unclipped.quantile(.75))
    results = []
    for trainer in (old, new):
        torch.manual_seed(9)
        results.append(trainer._critic_loss(*_batch()))
    assert 0 < float(results[1][4]) < 1  # the clip range is active on some rows
    for mine, reference in zip(results[1], results[0]):
        torch.testing.assert_close(mine, reference, rtol=0, atol=0)


def test_target_td7_mode_trains_exactly_as_v26_through_the_refresh_clock():
    systems = []
    for module, extra in ((base, {}), (candidate, dict(critic_bootstrap="target", critic_arch="td7"))):
        torch.manual_seed(7)
        systems.append(_system(module, **extra))
    for rollout in range(2):
        outputs = []
        for args, agent, buffer, trainer in systems:
            buffer.add(*_rollout(args, seed=20+rollout), fresh=True)
            torch.manual_seed(30+rollout)
            outputs.append(trainer.train_rollout().clone())
        torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
    (_, old_agent, old_buffer, old), (args, agent, buffer, new) = systems
    assert new.target_version == old.target_version == 2*6*args.critic_batch_size//args.target_update_samples
    assert new.next_target_update == old.next_target_update
    for (name, value), reference in zip(agent.state_dict().items(), old_agent.state_dict().values()):
        torch.testing.assert_close(value, reference, rtol=0, atol=0, msg=name)
    torch.testing.assert_close(buffer.priority, old_buffer.priority, rtol=0, atol=0)
    for name in ("min_target", "max_target", "running_min", "running_max"):
        torch.testing.assert_close(getattr(new, name), getattr(old, name), rtol=0, atol=0)


@pytest.mark.parametrize("arch", ["rmsnorm_residual", "td7"])
def test_live_mode_has_no_target_modules_and_bootstraps_from_the_live_critic(arch):
    args, agent, _, trainer = _system(critic_arch=arch)
    assert not hasattr(agent, "critic_target") and not hasattr(agent, "fixed_encoder_target")
    assert not any("target" in name for name in agent.state_dict())
    assert {name.split(".")[0] for name, _ in agent.named_parameters()} == {
        "actor", "critic", "encoder", "fixed_encoder", "actor_encoder"}
    assert trainer.min_target is None and trainer.max_target is None and trainer.next_target_update is None
    _perturb(agent.critic, .2)
    _perturb(agent.fixed_encoder, .2)  # the bootstrap must read the fixed encoder, not the trained one
    _perturb(agent.actor, .2)
    observations, actions, next_observations, rewards, terminations = _batch()
    with pytest.raises(AttributeError):
        agent.q_values(observations, actions, target=True)

    torch.manual_seed(9)
    loss, td, targets, prediction, clip_fraction, before, after = trainer._critic_loss(
        observations, actions, next_observations, rewards, terminations)

    torch.manual_seed(9)
    with torch.no_grad():
        alpha, beta = agent.policy(next_observations)
        native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1-1e-6)
        next_zs = agent.fixed_encoder.zs(next_observations)
        draws = []
        for draw in native:
            action = 2*draw-1
            twins = agent.critic(next_observations, action, agent.fixed_encoder.zsa(next_zs, action), next_zs)
            draws.append(twins.min(1).values)
        next_q = torch.stack(draws).mean(0).unsqueeze(-1)
        expected = rewards+args.gamma*(1-terminations)*next_q
        zs = agent.fixed_encoder.zs(observations)
        expected_prediction = agent.critic(observations, actions, agent.fixed_encoder.zsa(zs, actions), zs)
    assert native.shape[0] == 3 and terminations.sum() > 0 and (1-terminations).sum() > 0
    torch.testing.assert_close(before, next_q, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    torch.testing.assert_close(targets, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(prediction, expected_prediction, rtol=1e-5, atol=1e-6)
    assert float(clip_fraction) == 0
    torch.testing.assert_close(loss, candidate.lap_huber((expected_prediction-expected).abs(), args.min_priority),
                               rtol=1e-5, atol=1e-6)
    # The bootstrap is a constant of the step: the loss graph is the prediction's alone.
    assert not targets.requires_grad and not before.requires_grad
    gradients = torch.autograd.grad(loss, list(agent.critic.parameters()))
    manual = torch.autograd.grad(
        candidate.lap_huber((agent.critic(observations, actions, agent.fixed_encoder.zsa(zs, actions), zs)
                             - expected).abs(), args.min_priority), list(agent.critic.parameters()))
    for mine, reference in zip(gradients, manual):
        torch.testing.assert_close(mine, reference, rtol=1e-4, atol=1e-6)


def test_live_mode_refreshes_the_fixed_encoder_and_version_once_per_rollout():
    args, agent, buffer, trainer = _system()
    trainer.hard_update = lambda: pytest.fail("the live bootstrap has no target rotation")
    buffer.add(*_rollout(args), fresh=True)  # capture warms up on real rows
    trainer.capture()
    replay, frozen, seen = trainer.graph.replay, {}, []

    def checked_replay():
        for name, value in agent.fixed_encoder.state_dict().items():
            torch.testing.assert_close(value, frozen[name], rtol=0, atol=0)
        replay()
        seen.append(trainer.target_version)

    trainer.graph.replay = checked_replay
    for rollout in range(3):
        buffer.add(*_rollout(args, seed=40+rollout), fresh=True)
        frozen = {name: value.clone() for name, value in agent.encoder.state_dict().items()}
        stale = {name: value.clone() for name, value in agent.fixed_encoder.state_dict().items()}
        seen.clear()
        metrics = trainer.train_rollout()
        assert torch.isfinite(metrics).all()
        # Exactly one refresh, before the first step, to the encoder as it stood at the phase start.
        assert trainer.target_version == rollout+1 and seen == [rollout+1]*args.critic_updates_per_rollout
        assert (trainer.history["target_versions"] == rollout+1).all()
        for name, value in agent.fixed_encoder.state_dict().items():
            torch.testing.assert_close(value, frozen[name], rtol=0, atol=0)
        assert any(not torch.equal(value, frozen[name]) for name, value in agent.encoder.state_dict().items())
        if rollout:
            assert any(not torch.equal(stale[name], frozen[name]) for name in frozen)
        assert float(metrics[trainer.metric_names.index("target_clip_fraction")]) == 0
    assert trainer.updates == 3*args.critic_updates_per_rollout
    assert trainer.running_min < trainer.running_max
    # The refresh also re-anchors LAP's running maximum, as TD7's hard update does.
    buffer.max_priority.fill_(99.)
    trainer.refresh_fixed_encoder()
    assert buffer.max_priority == buffer.priority.max() and trainer.target_version == 4


def test_norm_residual_critic_layout_and_unit_rms_head_features():
    critic = candidate.NormResidualCritic(17, 6, zs_dim=32, hdim=64, blocks=3).cuda()
    for q0, trunk, head in zip(critic.q0, critic.trunks, critic.heads):
        assert (q0.in_features, q0.out_features) == (23, 64)
        assert isinstance(trunk, NormResidualTrunk)
        assert (trunk.in_dim, trunk.width, trunk.n_blocks) == (64+2*32, 64, 3)
        assert (trunk.placement, trunk.norm_kind, trunk.activation, trunk.output_scale) == ("pre", "rms", "stiglu", 1.)
        assert all(isinstance(block, SiTUGLUBranch) for block in trunk.blocks)
        assert isinstance(trunk.final_norm, nn.RMSNorm) and not list(trunk.final_norm.parameters())
        assert (head.in_features, head.out_features) == (64, 1)
    assert not any(a is b for a, b in zip(critic.trunks[0].parameters(), critic.trunks[1].parameters()))
    state, action = torch.randn(40, 17, device="cuda"), 2*torch.rand(40, 6, device="cuda")-1
    zsa, zs = torch.randn(40, 32, device="cuda"), torch.randn(40, 32, device="cuda")
    for scale in (0., 5.):  # unit RMS is structural, not a property of the initialization
        _perturb(critic, scale)
        with torch.no_grad():
            features, q = critic.features(state, action, zsa, zs), critic(state, action, zsa, zs)
        assert features.shape == (2, 40, 64) and q.shape == (40, 2)
        assert critic.head_weight.shape == (2, 64) and critic.head_bias.shape == (2,)
        torch.testing.assert_close(features.square().mean(-1), torch.ones(2, 40, device="cuda"), rtol=1e-4, atol=0)
        rebuilt = torch.einsum("tbh,th->bt", features, critic.head_weight)+critic.head_bias
        torch.testing.assert_close(q, rebuilt, rtol=1e-4, atol=1e-4)
        assert not torch.allclose(q[:, 0], q[:, 1])
    args = SimpleNamespace(critic_arch="rmsnorm_residual", zs_dim=32, hidden_dim=64, critic_blocks=2)
    assert len(candidate.make_critic(17, 6, args).trunks[0].blocks) == 2
    args.critic_arch = "td7"
    assert type(candidate.make_critic(17, 6, args)) is candidate.Critic
    args.critic_arch = "mlp"
    with pytest.raises(ValueError):
        candidate.make_critic(17, 6, args)


@pytest.mark.parametrize("arch", ["rmsnorm_residual", "td7"])
def test_actor_q_view_differentiates_both_action_routes_and_tracks_critic_updates(arch):
    _, agent, _, _ = _system(critic_arch=arch)
    _perturb(agent.critic, .1)
    view = candidate.ActorQView(agent)
    assert set(view.parameters) == {name for name, _ in agent.critic.named_parameters()}
    observations, actions, *_ = _batch()
    actions.requires_grad_()
    q = view(observations, actions)
    assert q.shape == (actions.shape[0], 2)
    (total,) = torch.autograd.grad(q.sum(), actions)
    assert all(p.grad is None for p in agent.critic.parameters())  # detached weights: the critic gets no gradient
    zs = agent.fixed_encoder.zs(observations)
    zsa = agent.fixed_encoder.zsa(zs, actions)
    (direct,) = torch.autograd.grad(agent.critic(observations, actions, zsa.detach(), zs).sum(), actions)
    (embedded,) = torch.autograd.grad(agent.critic(observations, actions.detach(), zsa, zs).sum(), actions)
    assert direct.abs().min() > 0 and embedded.abs().min() > 0
    torch.testing.assert_close(total, direct+embedded, rtol=1e-4, atol=1e-6)
    # The views alias the trained tensors: an in-place optimizer step is visible without rebuilding.
    _perturb(agent.critic, .1)
    with torch.no_grad():
        torch.testing.assert_close(view(observations, actions), agent.q_values(observations, actions),
                                   rtol=1e-5, atol=1e-6)
        assert not torch.allclose(view(observations, actions), q)


def _normalizers(num_envs, state_dim):
    return (SimpleNamespace(means=np.zeros((num_envs, state_dim)), variances=np.ones((num_envs, state_dim)),
                            counts=np.ones(num_envs), epsilon=1e-8),
            SimpleNamespace(means=np.zeros(num_envs), variances=np.ones(num_envs), counts=np.ones(num_envs),
                            returns=np.zeros(num_envs), epsilon=1e-8))


@pytest.mark.parametrize("bootstrap,arch", MODES)
def test_checkpoints_hold_exactly_the_modules_of_the_active_mode(bootstrap, arch, tmp_path):
    args, agent, buffer, trainer = _system(critic_bootstrap=bootstrap, critic_arch=arch)
    buffer.add(*_rollout(args), fresh=True)
    obs_norm, rew_norm = _normalizers(args.num_envs, STATE)
    trainer.set_normalizers(obs_norm, rew_norm)
    prefit = candidate.prefit_snapshot(agent, trainer, None, 16)
    trainer.train_rollout()
    payload = candidate.checkpoint_payload(agent, trainer, None, args, obs_norm, rew_norm, 16, 1, None, prefit, None)
    torch.save(payload, tmp_path/"checkpoint.pt")
    loaded = torch.load(tmp_path/"checkpoint.pt", weights_only=False)
    assert loaded["version"] == 37 and loaded["matched_zs_v26_implementation_sha256"] == base.IMPLEMENTATION_SHA256
    assert (loaded["critic_bootstrap"], loaded["critic_arch"]) == (bootstrap, arch)
    lagged = {name.split(".")[0] for name in loaded["agent"] if "target" in name}
    counters, bounds = loaded["counters"], loaded["target_bounds"]
    if bootstrap == "live":
        assert not lagged and counters["next_target_update"] is None and counters["target_version"] == 1
        assert bounds["minimum"] is None and bounds["maximum"] is None
    else:
        assert lagged == {"critic_target", "fixed_encoder_target"}
        assert counters["target_version"] == 3 and counters["next_target_update"] == 32
        assert torch.isfinite(bounds["minimum"]) and torch.isfinite(bounds["maximum"])
    assert torch.isfinite(bounds["running_minimum"]) and bounds["running_minimum"] < bounds["running_maximum"]
    # A fresh agent of the same mode accepts the saved modules strictly, prefit included.
    restored = candidate.Agent(_spaces(STATE, ACTION), args)
    restored.load_state_dict(loaded["agent"])
    restored.critic.load_state_dict(loaded["prefit"]["critic"])
    restored.fixed_encoder.load_state_dict(loaded["prefit"]["fixed_encoder"])


@pytest.mark.parametrize("bootstrap,arch", MODES)
def test_production_shape_critic_and_actor_lifecycle_stays_finite(bootstrap, arch):
    args = candidate.validate_args(candidate.Args(critic_bootstrap=bootstrap, critic_arch=arch))
    state_dim, action_dim = 17, 6
    agent = candidate.Agent(_spaces(state_dim, action_dim), args).cuda()
    device = torch.device("cuda")
    buffer = candidate.LAPBuffer(args.batch_size, state_dim, action_dim, device)
    critic = candidate.CriticTrainer(agent, buffer, args, device)
    actor = candidate.ActorTrainer(agent, args, device)
    generator = torch.Generator(device="cuda").manual_seed(37)
    refreshes = 1 if bootstrap == "live" else 4
    for rollout in range(2):
        fields, terminations, truncations = _rollout(args, state_dim, action_dim, seed=50+rollout)
        policy = torch.randn(args.batch_size, state_dim, device="cuda")
        canonical = fields["raw_observations"].flatten(0, 1)
        with torch.no_grad():
            alpha, beta = (x.clone() for x in agent.policy(policy))
            native = Beta(alpha, beta, validate_args=False).sample().clamp(1e-6, 1-1e-6)
            logprob = (Beta(alpha, beta, validate_args=False).log_prob(native)-agent.log_action_scale).sum(-1)
        fields["native_actions"] = native.view(args.num_steps, args.num_envs, action_dim)
        buffer.add(fields, terminations, truncations, fresh=True)
        metrics = critic.train_rollout()
        assert torch.isfinite(metrics).all(), dict(zip(critic.metric_names, metrics.tolist()))
        assert critic.target_version == refreshes*(rollout+1)
        actor.train_rollout(policy, native, logprob, torch.zeros(args.batch_size, device="cuda"), generator,
                            critic_observations=canonical, old_alpha=alpha, old_beta=beta,
                            encoder_version=critic.target_version)
        torch.cuda.synchronize()
        report = actor.zs_report
        assert np.isfinite(report["zs_switch_kl"])
        if report["zs_switch_accepted"]:
            assert report["zs_snapshot_lag"] == 0
            for mine, fixed in zip(agent.actor_encoder.parameters(), agent.fixed_encoder.parameters()):
                torch.testing.assert_close(mine, fixed, rtol=0, atol=0)
        assert actor.last_report["joint_kl"] <= args.actor_kl_target-args.actor_kl_margin
        assert np.isfinite(actor.last_report["raw_gradient_norm"]) and actor.last_report["raw_gradient_norm"] > 0
        assert torch.isfinite(actor.metrics_history).all()
        assert all(torch.isfinite(p).all() for p in agent.parameters())
        assert torch.isfinite(critic.history["targets"]).all() and torch.isfinite(buffer.priority).all()
