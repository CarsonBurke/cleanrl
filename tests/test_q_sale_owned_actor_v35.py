"""Joint encoder/head curvature, ownership, and behavioral trust for q_sale v35."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_q_sale_owned_actor_v35 as candidate
from cleanrl.shared.runtime import configure_runtime


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v35 requires CUDA")


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(7)


def _spaces(state_dim=4, action_dim=2):
    return SimpleNamespace(
        single_action_space=gym.spaces.Box(-1., 1., (action_dim,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), np.float32),
    )


def _system(dtype=torch.float32, **overrides):
    options = dict(num_envs=2, num_steps=16, actor_gradient_batch_size=16,
                   actor_gradient_passes=2, actor_cg_iterations=30,
                   actor_validation_samples=4, actor_validation_batch_size=32,
                   actor_kl_refinements=4, hidden_dim=16, zs_dim=8,
                   critic_batch_size=8, critic_updates_per_rollout=4,
                   target_update_samples=16, replay_capacity=64, compile=False)
    options.update(overrides)
    args = candidate.validate_args(candidate.Args(**options))
    agent = candidate.Agent(_spaces(), args).to(device="cuda", dtype=dtype)
    with torch.no_grad():
        agent.actor[4].weight.mul_(30.)
    return args, agent, candidate.ActorTrainer(agent, args, torch.device("cuda"))


def _parameters(agent):
    return (*agent.actor.parameters(), *agent.actor_encoder.parameters())


def _perturb(module, scale=.05):
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(scale * torch.randn_like(parameter))


def _stage(args, agent, trainer):
    observations = torch.randn(args.batch_size, agent.state_dim,
                               device="cuda", dtype=next(agent.parameters()).dtype)
    with torch.no_grad():
        alpha, beta = (value.clone() for value in agent.policy(observations))
        law = Beta(alpha, beta, validate_args=False)
        native = law.sample().clamp(1e-6, 1-1e-6)
        logprobs = (law.log_prob(native)-agent.log_action_scale).sum(-1)
    trainer.load_rollout(observations, native, logprobs)
    return observations, native, logprobs, alpha, beta


def _independent_concentrations(observations, shapes):
    """Explicit forward from a flat vector; no candidate curvature helpers."""
    def concentrations(flat):
        weights, offset = [], 0
        for parameter in shapes:
            weights.append(flat[offset:offset+parameter.numel()].view_as(parameter))
            offset += parameter.numel()
        w0, b0, w2, b2, w4, b4, e0, c0, e1, c1, e2, c2 = weights
        z1 = F.elu(F.linear(observations, e0, c0))
        z2 = F.elu(F.linear(z1, e1, c1))
        raw = F.linear(z2, e2, c2)
        zs = raw/raw.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        hidden1 = F.linear(observations, w0, b0).tanh()
        hidden2 = F.linear(torch.cat((hidden1, zs), -1), w2, b2).tanh()
        return 1+F.softplus(F.linear(hidden2, w4, b4))
    return concentrations


@pytest.mark.parametrize("clamped_normalization", [False, True])
def test_joint_fisher_matches_independent_autodiff_including_normalizer(clamped_normalization):
    args, agent, trainer = _system(dtype=torch.float64)
    _perturb(agent.actor, .12)
    _perturb(agent.actor_encoder, .04)
    if clamped_normalization:
        with torch.no_grad():
            agent.actor_encoder.zs3.weight.mul_(1e-11)
            agent.actor_encoder.zs3.bias.mul_(1e-11)
    observations, *_ = _stage(args, agent, trainer)
    parameters = _parameters(agent)
    assert len(parameters) == 12
    base = torch.cat([parameter.detach().flatten() for parameter in parameters])
    concentrations = _independent_concentrations(observations, parameters)
    alpha, beta = concentrations(base).chunk(2, -1)
    with torch.no_grad():
        expected_alpha, expected_beta = agent.policy(observations)
    torch.testing.assert_close(alpha, expected_alpha, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(beta, expected_beta, rtol=1e-12, atol=1e-12)
    common = -torch.polygamma(1, alpha+beta)
    aa, bb = torch.polygamma(1, alpha)+common, torch.polygamma(1, beta)+common
    vector = torch.randn_like(base)
    if clamped_normalization:
        # Stay at useful tangent magnitudes despite the deliberately tiny denominator.
        head_size = sum(parameter.numel() for parameter in agent.actor.parameters())
        vector[head_size:].mul_(1e-8)
    tangent = torch.func.jvp(concentrations, (base,), (vector,))[1]
    da, db = tangent.chunk(2, -1)
    cotangent = torch.cat(((aa*da+common*db)/args.batch_size,
                          (common*da+bb*db)/args.batch_size), -1)
    expected, = torch.func.vjp(concentrations, base)[1](cotangent)
    with torch.no_grad():
        actual = trainer.fisher_product(vector)
    torch.testing.assert_close(actual, expected, rtol=2e-9, atol=2e-10)


def test_joint_fisher_retains_encoder_head_cross_blocks():
    args, agent, trainer = _system(dtype=torch.float64)
    _stage(args, agent, trainer)
    head_size = sum(parameter.numel() for parameter in agent.actor.parameters())
    total = sum(parameter.numel() for parameter in _parameters(agent))
    head_vector = torch.zeros(total, device="cuda", dtype=torch.float64)
    encoder_vector = torch.zeros_like(head_vector)
    head_vector[:head_size].normal_()
    encoder_vector[head_size:].normal_()
    with torch.no_grad():
        from_head = trainer.fisher_product(head_vector)
        from_encoder = trainer.fisher_product(encoder_vector)
    assert from_head[head_size:].norm() > 1e-8
    assert from_encoder[:head_size].norm() > 1e-8
    torch.testing.assert_close(encoder_vector @ from_head, head_vector @ from_encoder,
                               rtol=1e-10, atol=1e-11)


def test_expected_q_trains_owned_encoder_without_training_critic_or_sale():
    args, agent, trainer = _system()
    observations, native, logprobs, *_ = _stage(args, agent, trainer)
    loss, _ = candidate.pathwise_actor_loss(agent, observations, native, logprobs, args,
                                            critic_view=candidate.ActorQView(agent))
    loss.backward()
    assert all(parameter.requires_grad for parameter in agent.actor_encoder.parameters())
    assert all(parameter.grad is not None and parameter.grad.norm() > 0
               for parameter in _parameters(agent))
    for module in (agent.encoder, agent.fixed_encoder, agent.fixed_encoder_target,
                   agent.critic, agent.critic_target):
        assert all(parameter.grad is None for parameter in module.parameters())
    owned_ids = {id(parameter) for parameter in _parameters(agent)}
    assert owned_ids.isdisjoint(id(parameter) for parameter in agent.encoder.parameters())
    assert {id(parameter) for parameter in trainer.parameters} == owned_ids


def test_sale_refresh_cannot_change_actor_representation_or_behavior():
    args, agent, actor = _system()
    observations, *_ = _stage(args, agent, actor)
    with torch.no_grad():
        before = tuple(value.clone() for value in agent.policy(observations))
    owned_before = tuple(parameter.detach().clone() for parameter in _parameters(agent))
    buffer = candidate.LAPBuffer(args.replay_capacity, agent.state_dim, agent.action_dim,
                                  torch.device("cuda"))
    critic = candidate.CriticTrainer(agent, buffer, args, torch.device("cuda"))
    _perturb(agent.encoder, .5)
    critic.hard_update()
    with torch.no_grad():
        after = agent.policy(observations)
    for actual, expected in zip(after, before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(_parameters(agent), owned_before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_candidate_checks_live_encoder_and_rollback_restores_entire_policy():
    args, agent, trainer = _system()
    observations, _, _, alpha, beta = _stage(args, agent, trainer)
    before = tuple(parameter.detach().clone() for parameter in _parameters(agent))
    head_size = sum(parameter.numel() for parameter in agent.actor.parameters())
    direction = torch.randn_like(trainer.gradient_sum)
    direction[:head_size].zero_()
    with torch.no_grad():
        trainer._set_candidate(direction, .05)
        candidate_alpha, candidate_beta = trainer._policy()
        direct_alpha, direct_beta = agent.policy(observations)
        torch.testing.assert_close(candidate_alpha, direct_alpha)
        torch.testing.assert_close(candidate_beta, direct_beta)
        assert candidate.exact_beta_kl(alpha, beta, candidate_alpha, candidate_beta) > 1e-6
        trainer._restore_actor()
        restored_alpha, restored_beta = trainer._policy()
    for actual, expected in zip(_parameters(agent), before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(restored_alpha, alpha, rtol=0, atol=0)
    torch.testing.assert_close(restored_beta, beta, rtol=0, atol=0)


def test_host_mirror_tracks_both_trainable_policy_parts():
    _, agent, _ = _system()
    host = candidate.ZsHostActor(agent.actor, agent.actor_encoder, 16)
    observations = np.random.default_rng(3).normal(size=(16, 4)).astype(np.float32)
    for module in (agent.actor_encoder, agent.actor):
        stale = host(observations).copy()
        _perturb(module, .12)
        host.refresh()
        with torch.no_grad():
            tensor = torch.as_tensor(observations, device="cuda")
            expected = agent.actor(tensor, agent.actor_encoder.zs(tensor)).cpu().numpy()
        actual = host(observations)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        assert not np.allclose(stale, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("gain", [1., -10.])
def test_captured_joint_update_enforces_full_policy_kl_and_rejection_restores_encoder(gain):
    args, agent, trainer = _system()
    observations, native, logprobs, alpha, beta = _stage(args, agent, trainer)
    before = tuple(parameter.detach().clone() for parameter in _parameters(agent))
    critic_before = {name: parameter.detach().clone()
                     for name, parameter in agent.named_parameters()
                     if not name.startswith(("actor.", "actor_encoder."))}
    trainer.expected_q_gain = lambda *unused: (torch.tensor(gain, device="cuda"),
                                              torch.tensor(.001, device="cuda"))
    updates = trainer.train_rollout(observations, native, logprobs,
                                    torch.zeros(args.batch_size, device="cuda"),
                                    torch.Generator(device="cuda").manual_seed(19),
                                    old_alpha=alpha, old_beta=beta)
    with torch.no_grad():
        final_alpha, final_beta = agent.policy(observations)
        measured = float(candidate.exact_beta_kl(alpha, beta, final_alpha, final_beta))
    assert measured <= args.actor_kl_target-args.actor_kl_margin
    if gain > 0:
        assert updates == 1
        assert any(not torch.equal(actual, expected)
                   for actual, expected in zip(agent.actor_encoder.parameters(), before[6:]))
    else:
        assert updates == 0
        for actual, expected in zip(_parameters(agent), before):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert measured < 1e-9
    for name, parameter in agent.named_parameters():
        if name in critic_before:
            torch.testing.assert_close(parameter, critic_before[name], rtol=0, atol=0)


def test_compiled_joint_gradient_and_fisher_graphs_preserve_behavioral_constraint():
    args, agent, trainer = _system(compile=True, actor_gradient_passes=1)

    def linear_q(observations, actions):
        # Independent oracle: an unambiguous action gradient without critic-fitting noise.
        return actions.sum(-1, keepdim=True).expand(-1, 2)

    # The objective closes over trainer.critic_view and has not been compiled yet.
    trainer.critic_view = linear_q
    trainer.validation_q = candidate.graph_compile(linear_q)
    observations, native, logprobs, alpha, beta = _stage(args, agent, trainer)
    before = tuple(parameter.detach().clone() for parameter in agent.actor_encoder.parameters())
    sale_before = tuple(parameter.detach().clone() for parameter in agent.encoder.parameters())
    updates = trainer.train_rollout(observations, native, logprobs,
                                    torch.zeros(args.batch_size, device="cuda"),
                                    torch.Generator(device="cuda").manual_seed(23),
                                    old_alpha=alpha, old_beta=beta)
    with torch.no_grad():
        final_alpha, final_beta = agent.policy(observations)
        measured = candidate.exact_beta_kl(alpha, beta, final_alpha, final_beta)
    assert updates == 1
    assert torch.isfinite(trainer.gradient_sum).all()
    assert torch.isfinite(trainer.cg_x).all()
    assert torch.isfinite(measured) and measured <= args.actor_kl_target-args.actor_kl_margin
    assert any(not torch.equal(actual, expected)
               for actual, expected in zip(agent.actor_encoder.parameters(), before))
    for actual, expected in zip(agent.encoder.parameters(), sale_before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
