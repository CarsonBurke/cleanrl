"""Actual joint clipped objective: change of measure, implicit gradients and CUDA ownership."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_sale_pathwise_clip_v16 import (
    Agent, Args, ActorQView, ActorTrainer, CriticTrainer, LAPBuffer,
    StableSignedExp, clipped_pathwise_actor_loss, clipped_reparameterized_surrogate,
    effective_sample_fraction, exact_beta_kl, old_policy_statistics, old_policy_value, validate_args,
)
from cleanrl.shared.runtime import configure_runtime


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def quadratic_q(native):
    physical = 2*native-1
    return .7*physical-.4*physical.square()


def old_quadratic_baseline(a=2.3, b=3.1):
    mean = 2*a/(a+b)-1
    second = 4*a*(a+1)/((a+b)*(a+b+1))-4*a/(a+b)+1
    return .7*mean-.4*second


def quadrature():
    points, weights = np.polynomial.legendre.leggauss(1024)
    return (torch.as_tensor((points+1)/2, device="cuda", dtype=torch.float64),
            torch.as_tensor(weights/2, device="cuda", dtype=torch.float64))


def test_old_measure_and_current_measure_clipped_objective_and_gradient_agree():
    native, weights = quadrature()
    old_a, old_b = torch.tensor(2.3, device="cuda", dtype=torch.float64), torch.tensor(3.1, device="cuda", dtype=torch.float64)
    alpha = torch.tensor(3.2, device="cuda", dtype=torch.float64, requires_grad=True)
    beta = torch.tensor(2.5, device="cuda", dtype=torch.float64, requires_grad=True)
    old_log = Beta(old_a, old_b).log_prob(native)
    new_log = Beta(alpha, beta).log_prob(native)
    logr = new_log-old_log
    advantage = quadratic_q(native)-old_quadratic_baseline()
    ratio = logr.exp()
    old_integrand = torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage)
    old_objective = (weights*old_log.exp()*old_integrand).sum()
    surrogate, active, _, positive, negative = clipped_reparameterized_surrogate(logr, advantage, .2)
    new_objective = (weights*new_log.exp()*surrogate).sum()
    assert positive.any() and negative.any() and active.any()
    torch.testing.assert_close(new_objective, old_objective, atol=1e-12, rtol=1e-10)
    old_gradient = torch.autograd.grad(old_objective, (alpha, beta), retain_graph=True)
    new_gradient = torch.autograd.grad(new_objective, (alpha, beta))
    for actual, expected in zip(new_gradient, old_gradient):
        torch.testing.assert_close(actual, expected, atol=2e-11, rtol=1e-9)


def test_actual_implicit_reparameterized_clipped_gradient_matches_old_measure_quadrature():
    replicas, samples = 128, 2048
    alpha = torch.full((replicas, 1), 3.2, device="cuda", dtype=torch.float64, requires_grad=True)
    beta = torch.full_like(alpha, 2.5, requires_grad=True)
    old_alpha, old_beta = torch.full_like(alpha, 2.3), torch.full_like(beta, 3.1)
    class Encoder:
        def zs(self, states):
            return torch.zeros_like(states)
        def zsa(self, zs, actions):
            return actions
    class Q(torch.nn.Module):
        def forward(self, states, actions, zsa, zs):
            return (.7*actions-.4*actions.square()).expand(-1, 2)
    agent = SimpleNamespace(policy=lambda obs: (alpha, beta), critic=Q(), fixed_encoder=Encoder(),
                            log_action_scale=torch.tensor([np.log(2.)], device="cuda", dtype=torch.float64))
    args = SimpleNamespace(pathwise_samples=samples, clip_coef=.2)
    states = torch.zeros(replicas, 1, device="cuda", dtype=torch.float64)
    stored_native = torch.full_like(alpha, .4)
    old_logprob = (Beta(old_alpha, old_beta).log_prob(stored_native)-agent.log_action_scale).sum(-1)
    baseline = torch.full((replicas,), old_quadratic_baseline(), device="cuda", dtype=torch.float64)
    loss, metrics = clipped_pathwise_actor_loss(agent, states, stored_native, old_logprob, args,
                                                old_alpha, old_beta, baseline)
    estimates = [gradient.flatten()*replicas for gradient in torch.autograd.grad(-loss, (alpha, beta))]
    native, weights = quadrature()
    a = torch.tensor(3.2, device="cuda", dtype=torch.float64, requires_grad=True)
    b = torch.tensor(2.5, device="cuda", dtype=torch.float64, requires_grad=True)
    old = Beta(torch.tensor(2.3, device="cuda", dtype=torch.float64), torch.tensor(3.1, device="cuda", dtype=torch.float64))
    ratio = (Beta(a, b).log_prob(native)-old.log_prob(native)).exp()
    advantage = quadratic_q(native)-old_quadratic_baseline()
    objective = (weights*old.log_prob(native).exp()*torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage)).sum()
    truth = torch.autograd.grad(objective, (a, b))
    for actual, expected in zip(estimates, truth):
        assert (actual.mean()-expected).abs() <= 6*actual.std()/np.sqrt(replicas)+2e-4
    assert metrics[3] > 0 and metrics[11] > 0 and metrics[12] > 0


def test_behavior_policy_interior_recovers_unclipped_v12_pathwise_gradient():
    alpha = torch.tensor(2.3, device="cuda", dtype=torch.float64, requires_grad=True)
    beta = torch.tensor(3.1, device="cuda", dtype=torch.float64, requires_grad=True)
    native = Beta(alpha, beta).rsample((8192,))
    logr = Beta(alpha, beta).log_prob(native)-Beta(alpha.detach(), beta.detach()).log_prob(native)
    value = quadratic_q(native)
    baseline = old_quadratic_baseline()
    clipped, active, _, _, _ = clipped_reparameterized_surrogate(logr, value-baseline, .2)
    assert not active.any()
    clipped_gradient = torch.autograd.grad(clipped.mean(), (alpha, beta), retain_graph=True)
    pathwise_gradient = torch.autograd.grad(value.mean(), (alpha, beta))
    for actual, expected in zip(clipped_gradient, pathwise_gradient):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)


def test_clipped_gradient_uses_canonical_critic_state_while_policy_law_uses_historical_state():
    alpha = torch.tensor([[2.3]], device="cuda", dtype=torch.float64, requires_grad=True)
    beta = torch.tensor([[3.1]], device="cuda", dtype=torch.float64, requires_grad=True)
    policy_observations = torch.ones(1, 1, device="cuda", dtype=torch.float64)
    canonical = 3*policy_observations
    agent = SimpleNamespace(policy=lambda obs: (alpha*obs, beta*obs),
                            log_action_scale=torch.tensor([np.log(2.)], device="cuda", dtype=torch.float64))
    args = SimpleNamespace(pathwise_samples=8192, clip_coef=.2)
    native = torch.full_like(alpha, .4)
    old_alpha, old_beta = alpha.detach().clone(), beta.detach().clone()
    old_logprob = (Beta(old_alpha, old_beta).log_prob(native)-agent.log_action_scale).sum(-1)
    baseline = torch.zeros(1, device="cuda", dtype=torch.float64)
    def critic_view(states, actions):
        return (states*actions).expand(-1, 2)
    random_state = torch.cuda.get_rng_state()
    historical_loss, historical_metrics = clipped_pathwise_actor_loss(
        agent, policy_observations, native, old_logprob, args, old_alpha, old_beta, baseline,
        critic_view=critic_view,
    )
    historical_gradient = torch.autograd.grad(historical_loss, (alpha, beta))
    torch.cuda.set_rng_state(random_state)
    canonical_loss, canonical_metrics = clipped_pathwise_actor_loss(
        agent, policy_observations, native, old_logprob, args, old_alpha, old_beta, baseline,
        critic_view=critic_view, critic_observations=canonical,
    )
    canonical_gradient = torch.autograd.grad(canonical_loss, (alpha, beta))
    torch.testing.assert_close(canonical_loss, 3*historical_loss)
    for actual, expected in zip(canonical_gradient, historical_gradient):
        torch.testing.assert_close(actual, 3*expected)
    # The law, entropy, density ratio and clipping branches still see old inputs.
    torch.testing.assert_close(canonical_metrics[1:6], historical_metrics[1:6], atol=0, rtol=0)


def test_clipping_is_joint_and_only_activates_the_correct_advantage_sign():
    joint = torch.tensor([2*np.log(1.15), np.log(.5), np.log(2.), np.log(.5)], device="cuda")
    advantage = torch.tensor([1., -1., -1., 1.], device="cuda")
    value, active, _, positive, negative = clipped_reparameterized_surrogate(joint, advantage, .2)
    torch.testing.assert_close(active, torch.tensor([True, True, False, False], device="cuda"))
    torch.testing.assert_close(value, torch.tensor([1.2/1.15**2, -.8/.5, -1., 1.], device="cuda", dtype=torch.float64))
    assert positive.sum() == negative.sum() == 1


def test_stable_weighted_advantage_has_no_hidden_ratio_cap_and_preserves_underflow_derivative():
    value = torch.tensor([0., 1e-300], device="cuda", dtype=torch.float64)
    scale = torch.tensor([1000., 1000.], device="cuda", dtype=torch.float64)
    actual = StableSignedExp.apply(value, scale)
    assert actual[0] == 0 and torch.isfinite(actual).all()
    torch.testing.assert_close(actual[1], torch.exp(torch.tensor(np.log(1e-300)+1000, device="cuda", dtype=torch.float64)))
    tiny = torch.tensor(1e-300, device="cuda", dtype=torch.float64, requires_grad=True)
    output = StableSignedExp.apply(tiny, torch.tensor(-100., device="cuda", dtype=torch.float64))
    assert output == 0
    torch.testing.assert_close(torch.autograd.grad(output, tiny)[0], torch.exp(torch.tensor(-100., device="cuda", dtype=torch.float64)))
    ess = effective_sample_fraction(torch.tensor([1000., 0., -1000.], device="cuda"))
    torch.testing.assert_close(ess, torch.tensor(1/3, device="cuda", dtype=torch.float64))


def system(**overrides):
    options = dict(num_envs=2, num_steps=8, num_minibatches=2, update_epochs=2, hidden_dim=16,
                   zs_dim=8, critic_batch_size=4, critic_updates_per_rollout=4,
                   target_update_samples=8, replay_capacity=32, baseline_samples=4, compile=True)
    options.update(overrides)
    args = validate_args(Args(**options))
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32),
                             single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32))
    return args, Agent(spaces, args).cuda()


def stage(agent, args):
    policy_obs = torch.randn(args.batch_size, agent.state_dim, device="cuda")
    critic_obs = policy_obs*2+1
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(policy_obs))
        native = Beta(alpha, beta, validate_args=False).sample().clamp(1e-6, 1-1e-6)
        logprob = (Beta(alpha, beta, validate_args=False).log_prob(native)-agent.log_action_scale).sum(-1)
        baseline = old_policy_value(agent, critic_obs, alpha, beta, args.baseline_samples)
    return policy_obs, native, logprob, torch.zeros(args.batch_size, device="cuda"), critic_obs, alpha, beta, baseline


def test_captured_clipped_step_advances_rng_and_never_writes_critic_gradients():
    args, agent = system()
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    states, native, logprob, labels, critic_states, alpha, beta, baseline = stage(agent, args)
    for p in agent.critic.parameters():
        p.grad = torch.full_like(p, 3.)
    before = {name: (p.detach().clone(), p.grad.clone(), p.grad.data_ptr()) for name, p in agent.critic.named_parameters()}
    actor.load_rollout(states, native, logprob, labels, critic_states, alpha, beta, baseline)
    actor.set_learning_rate(0.)
    actor.step(torch.arange(args.minibatch_size, device="cuda"))
    actor.step(torch.arange(args.minibatch_size, device="cuda"))
    torch.cuda.synchronize()
    assert not torch.equal(actor.metrics_history[0, 0], actor.metrics_history[1, 0])
    assert torch.isfinite(actor.metrics_history[:2]).all()
    for name, p in agent.critic.named_parameters():
        value, grad, pointer = before[name]
        torch.testing.assert_close(p, value, rtol=0, atol=0)
        torch.testing.assert_close(p.grad, grad, rtol=0, atol=0)
        assert p.grad.data_ptr() == pointer
    torch.testing.assert_close(actor.old_baseline, baseline)
    torch.testing.assert_close(actor.critic_observations, critic_states)


def test_old_policy_baseline_reports_sample_mean_standard_error(monkeypatch):
    # Four Q draws [0, 2, 4, 6] have mean 3 and sample-mean variance 5/3.
    native = torch.tensor([.1, .3, .5, .7], device="cuda", dtype=torch.float64).reshape(4, 1, 1)
    monkeypatch.setattr(Beta, "sample", lambda self, sample_shape: native)
    agent = SimpleNamespace(q_values=lambda states, actions: (5*actions+4).expand(-1, 2))
    states = torch.zeros(1, 1, device="cuda", dtype=torch.float64)
    alpha = torch.full_like(states, 2.)
    mean, sem = old_policy_statistics(agent, states, alpha, alpha, 4)
    torch.testing.assert_close(mean, torch.full_like(mean, 3.))
    torch.testing.assert_close(sem.square(), torch.full_like(sem, 5/3))


def test_fixed_old_baseline_is_independent_of_actor_changes():
    args, agent = system()
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    states, native, logprob, labels, critic_states, alpha, beta, baseline = stage(agent, args)
    actor.load_rollout(states, native, logprob, labels, critic_states, alpha, beta, baseline)
    saved = actor.old_baseline.clone()
    with torch.no_grad():
        agent.actor[-1].bias.add_(1.)
    actor.step(torch.arange(args.minibatch_size, device="cuda"))
    torch.testing.assert_close(actor.old_baseline, saved, rtol=0, atol=0)
    torch.testing.assert_close(actor.old_alpha, alpha, rtol=0, atol=0)
    torch.testing.assert_close(actor.old_beta, beta, rtol=0, atol=0)


def test_full_production_clipped_actor_critic_lifecycle():
    args = validate_args(Args())
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32),
                             single_action_space=gym.spaces.Box(-1., 1., (6,), np.float32))
    agent = Agent(spaces, args).cuda()
    buffer = LAPBuffer(args.batch_size, 17, 6, torch.device("cuda"))
    critic = CriticTrainer(agent, buffer, args, torch.device("cuda"))
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    generator = torch.Generator(device="cuda").manual_seed(37)
    for rollout in range(3):
        states, native, old_logprob, labels, critic_states, alpha, beta, _ = stage(agent, args)
        fields = {"raw_observations": critic_states.view(args.num_steps, args.num_envs, 17),
                  "raw_next": torch.randn(args.num_steps, args.num_envs, 17, device="cuda"),
                  "native_actions": native.view(args.num_steps, args.num_envs, 6),
                  "raw_rewards": torch.randn(args.num_steps, args.num_envs, 1, device="cuda")*.1,
                  "env_ids": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(args.num_steps, -1, -1),
                  "clusters": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(args.num_steps, -1, -1)}
        flags = torch.zeros(args.num_steps, args.num_envs, device="cuda")
        buffer.add(fields, flags, flags, fresh=True)
        critic.train_rollout()
        with torch.no_grad():
            baseline = old_policy_value(agent, critic_states, alpha, beta, args.baseline_samples)
        updates = actor.train_rollout(states, native, old_logprob, labels, generator,
                                       critic_observations=critic_states, old_alpha=alpha, old_beta=beta, old_baseline=baseline)
        torch.cuda.synchronize()
        assert updates == args.update_epochs*args.num_minibatches
        assert torch.isfinite(actor.metrics_history).all()
        with torch.no_grad():
            a, b = agent.policy(states)
            assert torch.isfinite(exact_beta_kl(alpha, beta, a, b))
        assert critic.updates == (rollout+1)*1024
