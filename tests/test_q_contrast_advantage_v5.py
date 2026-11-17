"""Action integration, uncertainty identifiability, and fresh-return correction."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_contrast_advantage_v5 import (
    Agent, Args, ContrastPosterior, PolynomialQ, RawReplay, TrackingObsNorm, action_basis,
    actor_loss, beta_kl, critic_loss, value_loss,
    validate_args,
    beta_raw_moments, local_action_coordinates, local_moments, local_samples,
    normalize_raw_batch, policy_moments, ridge_posterior,
)
from cleanrl.shared.runtime import configure_runtime


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "This research implementation requires CUDA"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def quadrature():
    nodes, weights = np.polynomial.legendre.leggauss(128)
    nodes = torch.tensor((nodes+1)/2, device="cuda", dtype=torch.float64)
    weights = torch.tensor(weights/2, device="cuda", dtype=torch.float64)
    native = torch.cartesian_prod(nodes, nodes)
    weights = (weights[:, None]*weights[None, :]).flatten()
    return native, weights


def test_exact_beta_polynomial_expectation_and_policy_gradient():
    native, weights = quadrature()
    alpha = torch.tensor([[2.3, 3.1]], device="cuda", dtype=torch.float64, requires_grad=True)
    beta = torch.tensor([[2.7, 2.2]], device="cuda", dtype=torch.float64, requires_grad=True)
    left, right = torch.tensor([0], device="cuda"), torch.tensor([1], device="cuda")
    coeff = torch.tensor([0.3, -0.2, 0.8, 0.7, -0.9, 0.4], device="cuda", dtype=torch.float64)
    density = Beta(alpha, beta).log_prob(native).sum(-1).exp()
    integrated = ((action_basis(native, left, right) @ coeff)*density*weights).sum()
    exact = (policy_moments(alpha, beta, left, right)*coeff).sum()
    torch.testing.assert_close(integrated, exact, atol=2e-7, rtol=2e-6)
    quadrature_gradient = torch.autograd.grad(integrated, (alpha, beta))
    exact_gradient = torch.autograd.grad(exact, (alpha, beta))
    for actual, expected in zip(quadrature_gradient, exact_gradient):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_fresh_residual_cancels_wrong_critic_slope_and_curvature():
    native, weights = quadrature()
    old_alpha = torch.tensor([[2.3, 3.1]], device="cuda", dtype=torch.float64)
    old_beta = torch.tensor([[2.7, 2.2]], device="cuda", dtype=torch.float64)
    alpha, beta = old_alpha.clone().requires_grad_(), old_beta.clone().requires_grad_()
    left, right = torch.tensor([0], device="cuda"), torch.tensor([1], device="cuda")
    # Deliberately reverse the true curvature and put a large wrong slope in Q.
    truth = torch.tensor([0., 0.5, -0.2, 0.9, 0.8, 0.2], device="cuda", dtype=torch.float64)
    wrong = torch.tensor([7., -8., 3., -9., -4., 2.], device="cuda", dtype=torch.float64)
    basis = action_basis(native, left, right)
    frozen_weights = (Beta(old_alpha, old_beta).log_prob(native).sum(-1).exp()*weights).detach()
    residual = (basis @ (truth-wrong)).detach()
    score_term = (Beta(alpha, beta).log_prob(native).sum(-1)*residual*frozen_weights).sum()
    expected_q = (policy_moments(alpha, beta, left, right)*wrong).sum()
    corrected_gradient = torch.autograd.grad(score_term+expected_q, (alpha, beta))
    truth_expectation = (policy_moments(alpha, beta, left, right)*truth).sum()
    true_gradient = torch.autograd.grad(truth_expectation, (alpha, beta))
    for actual, expected in zip(corrected_gradient, true_gradient):
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-4)


def test_sparse_local_uncertainty_matches_full_action_contrast_covariance():
    d, batch = 3, 7
    left, right = torch.triu_indices(d, d, 1, device="cuda")
    q = PolynomialQ(4, d, feature_dim=4).cuda()
    posterior = ContrastPosterior(q, d, left, right, 1.0).cuda()
    width = posterior.covariance.shape[0]
    factor = torch.randn(width, width, device="cuda")*0.03
    posterior.covariance.copy_(factor @ factor.T)
    observations = torch.randn(batch, 4, device="cuda")
    alpha, beta = torch.rand(batch, d, device="cuda")+1.5, torch.rand(batch, d, device="cuda")+1.5
    coords = local_action_coordinates(alpha, beta)
    supported, mean, se = posterior.local_coefficients(observations, coords, 1.0)
    h = q.features(observations)
    h = torch.cat((h, torch.ones_like(h[:, :1])), -1)
    coefficients = q(observations)
    k = coefficients.shape[1]
    transform = torch.zeros(batch, k-1, k, device="cuda")
    center, _, scale, regression, quadratic_scale = coords
    for i in range(d):
        transform[:, i, 1+i] = scale[:, i]
        transform[:, i, 1+d+i] = 1.5*regression[:, i]*scale[:, i]
        transform[:, d+i, 1+d+i] = 1.5*quadratic_scale[:, i]
    for pair, (i, j) in enumerate(zip(left, right)):
        transform[:, i, 1+2*d+pair] = scale[:, i]*center[:, j]
        transform[:, j, 1+2*d+pair] = scale[:, j]*center[:, i]
        transform[:, 2*d+pair, 1+2*d+pair] = scale[:, i]*scale[:, j]
    design = (transform.unsqueeze(-1)*h[:, None, None, :]).flatten(2)
    full_variance = torch.einsum("bcp,pq,bcq->bc", design, posterior.covariance, design)
    torch.testing.assert_close(mean, (transform*coefficients[:, None, :]).sum(-1))
    torch.testing.assert_close(se.square(), full_variance, rtol=3e-5, atol=1e-7)
    assert torch.all(supported.abs() <= mean.abs())
    assert torch.all(supported*mean >= 0)
    torch.testing.assert_close(local_moments(alpha, beta, coords, left, right), torch.zeros_like(mean), atol=1e-6, rtol=0)
    native = torch.rand(batch, d, device="cuda")
    local_q = (local_samples(native, coords, left, right)*mean).sum(-1)
    raw_q = ((action_basis(native, left, right)-policy_moments(alpha, beta, left, right))*coefficients).sum(-1)
    torch.testing.assert_close(local_q, raw_q, atol=5e-6, rtol=5e-5)


def test_perfect_fit_does_not_claim_unseen_curvature_is_known():
    # Only the intercept is observed: arbitrary curvature agrees on every target.
    h = torch.ones(128, 1, device="cuda")
    basis = torch.stack((torch.ones(128, device="cuda"), torch.zeros(128, device="cuda")), -1)
    prior = torch.tensor([2., 9.], device="cuda")
    clusters = torch.arange(128, device="cuda")//8
    mean, covariance, metrics = ridge_posterior(h, basis, torch.full((128,), 2., device="cuda"), prior, clusters, 2.)
    torch.testing.assert_close(mean, prior)
    assert metrics[0] == 0
    torch.testing.assert_close(covariance[1, 1], torch.tensor(0.5, device="cuda"))
    assert covariance[0, 0] < 0.001


def test_full_episode_clustering_detects_correlated_errors():
    h = torch.ones(256, 1, device="cuda")
    basis = torch.ones(256, 1, device="cuda")
    targets = torch.arange(16, device="cuda").repeat_interleave(16).float() % 2 * 2-1
    prior = torch.zeros(1, device="cuda")
    _, clustered, _ = ridge_posterior(h, basis, targets, prior, torch.arange(256, device="cuda")//16, 1.)
    _, iid, _ = ridge_posterior(h, basis, targets, prior, torch.arange(256, device="cuda"), 1.)
    assert clustered[0, 0] > 10*iid[0, 0]


def test_raw_replay_uses_current_normalization_and_keeps_episode_ids():
    replay = RawReplay(4, 2, 1, torch.device("cuda"))
    fields = {
        "raw_observations": torch.tensor([[[2., 4.], [6., 8.]]], device="cuda"),
        "raw_next": torch.tensor([[[3., 5.], [7., 9.]]], device="cuda"),
        "native_actions": torch.full((1, 2, 1), 0.5, device="cuda"),
        "raw_rewards": torch.tensor([[[2.], [8.]]], device="cuda"),
        "env_ids": torch.tensor([[[0.], [1.]]], device="cuda"),
        "clusters": torch.tensor([[[10.], [11.]]], device="cuda"),
    }
    replay.add(fields, torch.zeros(2, device="cuda"))
    sampled = replay.sample(32, torch.Generator(device="cuda").manual_seed(1))
    means = torch.tensor([[1., 2.], [3., 4.]], device="cuda")
    scales = torch.tensor([[1., 2.], [3., 4.]], device="cuda")
    rewards = torch.tensor([2., 4.], device="cuda")
    normalized, next_normalized, reward = normalize_raw_batch(sampled, means, scales, rewards)
    torch.testing.assert_close(normalized, torch.ones_like(normalized))
    env = sampled["env_ids"].flatten().long()
    torch.testing.assert_close(reward, torch.where(env == 0, 1., 2.))
    torch.testing.assert_close(sampled["clusters"].flatten(), env.float()+10)
    torch.testing.assert_close(next_normalized, normalized+1/scales[env])


def test_tracking_normalizer_retains_reset_state_and_final_transition():
    norm = TrackingObsNorm(2, (2,))
    reset_states = np.array([[1., 2.], [3., 4.]])
    finals = np.array([None, np.array([20., 30.])], dtype=object)
    _, transition = norm.normalize_step(reset_states, [False, False], [False, True],
                                        {"final_observation": finals, "_final_observation": [False, True]})
    np.testing.assert_array_equal(norm.raw, reset_states)
    assert np.isfinite(transition).all()


def test_closed_form_kl_matches_distribution_value_and_gradient():
    from torch.distributions import kl_divergence
    old_alpha, old_beta = torch.rand(32, 3, device="cuda")+1, torch.rand(32, 3, device="cuda")+1
    alpha = (torch.rand(32, 3, device="cuda")+1).requires_grad_()
    beta = (torch.rand(32, 3, device="cuda")+1).requires_grad_()
    expected = kl_divergence(Beta(old_alpha, old_beta), Beta(alpha, beta))
    actual = beta_kl(old_alpha, old_beta, alpha, beta)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    expected_grad = torch.autograd.grad(expected.sum(), (alpha, beta))
    actual_grad = torch.autograd.grad(actual.sum(), (alpha, beta))
    for expected, actual in zip(expected_grad, actual_grad):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_multistep_targets_cannot_silently_use_uncorrected_replay():
    with pytest.raises(ValueError, match="fresh on-policy"):
        validate_args(Args(critic_data="replay", q_target="lambda"))
    assert validate_args(Args(critic_data="replay", q_target="td")).q_target == "td"


@pytest.mark.parametrize("mode", ["q", "cv", "ppo"])
def test_compiled_actor_forward_backward_matches_eager(mode):
    import gymnasium as gym
    spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
                             single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32))
    args = Args(actor_mode=mode)
    agent = Agent(spaces, args).cuda()
    agent.normalize_matrices()
    observations = torch.randn(64, 4, device="cuda")
    native = torch.rand(64, 2, device="cuda")*0.8+0.1
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(observations))
        logprob = (Beta(alpha, beta).log_prob(native)-agent.log_action_scale).sum(-1)
    coefficients = torch.randn(64, 5, device="cuda")
    advantages = torch.randn(64, device="cuda")

    def objective(obs, actions, old_logprob, old_alpha, old_beta, q, labels):
        return actor_loss(agent, obs, actions, old_logprob, old_alpha, old_beta, q, labels, args, torch.ones((), device=obs.device))

    inputs = observations, native, logprob, alpha, beta, coefficients, advantages
    expected_loss, expected_metrics = objective(*inputs)
    expected_loss.backward()
    expected_gradients = [p.grad.clone() for p in agent.actor.parameters()]
    agent.zero_grad(set_to_none=True)
    compiled = torch.compile(objective, fullgraph=True, dynamic=False, mode="reduce-overhead")
    loss, metrics = compiled(*inputs)
    loss.backward()
    torch.testing.assert_close(loss, expected_loss, atol=5e-6, rtol=5e-5)
    torch.testing.assert_close(metrics, expected_metrics, atol=5e-6, rtol=5e-5)
    for parameter, expected in zip(agent.actor.parameters(), expected_gradients):
        torch.testing.assert_close(parameter.grad, expected, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("mode", ["q", "cv"])
def test_complete_actor_objective_is_invariant_to_reward_units(mode):
    import gymnasium as gym
    spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
                             single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32))
    args = Args(actor_mode=mode)
    agent = Agent(spaces, args).cuda()
    agent.normalize_matrices()
    observations = torch.randn(64, 4, device="cuda")
    native = torch.rand(64, 2, device="cuda")*0.8+0.1
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(observations))
        logprob = (Beta(alpha, beta).log_prob(native)-agent.log_action_scale).sum(-1)
        agent.actor.readout_gain.mul_(1.2)
    coefficients = torch.randn(64, 5, device="cuda")
    advantages = torch.randn(64, device="cuda")
    scale = torch.tensor(0.6, device="cuda")

    def objective(units):
        return actor_loss(agent, observations, native, logprob, alpha, beta,
                          coefficients*units, advantages*units, args, scale*units)[0]

    expected = objective(1.)
    expected.backward()
    expected_gradients = [p.grad.clone() for p in agent.actor.parameters()]
    agent.zero_grad(set_to_none=True)
    actual = objective(13.)
    actual.backward()
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=5e-5)
    for parameter, expected in zip(agent.actor.parameters(), expected_gradients):
        torch.testing.assert_close(parameter.grad, expected, atol=1e-5, rtol=1e-4)



def make_agent():
    import gymnasium as gym
    spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
                             single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32))
    agent = Agent(spaces, Args()).cuda()
    agent.normalize_matrices()
    return agent


def test_state_value_and_action_advantage_gradients_are_independent():
    agent = make_agent()
    observations = torch.randn(64, 4, device="cuda")
    native = torch.rand(64, 2, device="cuda")*0.8+0.1
    with torch.no_grad():
        alpha, beta = agent.policy(observations)
        reference = agent.moments(alpha, beta).detach()
    targets = torch.randn(64, device="cuda")
    q_loss, _ = critic_loss(agent, observations, native, reference, targets)
    q_loss.backward()
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in agent.critic.parameters())
    assert all(p.grad is None for p in agent.value.parameters())
    assert all(p.grad is None for p in agent.actor.parameters())
    agent.zero_grad(set_to_none=True)
    v_loss, _ = value_loss(agent, observations, targets)
    v_loss.backward()
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in agent.value.parameters())
    assert all(p.grad is None for p in agent.critic.parameters())
    assert all(p.grad is None for p in agent.actor.parameters())


def test_policy_conditioned_q_has_exact_value_expectation_and_nonzero_actor_gradient():
    agent = make_agent()
    native, weights = quadrature()
    observation = torch.randn(1, 4, device="cuda")
    with torch.no_grad():
        old_alpha, old_beta = (x.clone() for x in agent.policy(observation))
        reference = agent.moments(old_alpha, old_beta).clone()
        coefficients = agent.critic(observation).double()
        value = agent.get_value(observation).double()
    density = Beta(old_alpha.double(), old_beta.double()).log_prob(native).sum(-1).exp()
    centered = action_basis(native, agent.pair_left, agent.pair_right) - reference.double()
    integrated_advantage = ((centered*coefficients).sum(-1)*density*weights).sum()
    torch.testing.assert_close(integrated_advantage, torch.zeros_like(integrated_advantage), atol=1e-7, rtol=0)
    integrated_q = ((value+(centered*coefficients).sum(-1))*density*weights).sum()
    torch.testing.assert_close(integrated_q, value.squeeze(), atol=3e-6, rtol=3e-6)
    alpha, beta = agent.policy(observation)
    # The reference is fixed. Differentiating a freshly recentered policy
    # expectation instead would identically erase the actor's Q gradient.
    slope_and_curvature = torch.tensor([[0., 1., -.2, .4, .3, .1]], device="cuda")
    gain = ((agent.moments(alpha, beta)-reference)*slope_and_curvature).sum()
    gradients = torch.autograd.grad(gain, tuple(agent.actor.parameters()))
    assert sum(g.square().sum() for g in gradients) > 1e-6


@pytest.mark.parametrize("which", ["advantage", "value"])
def test_compiled_separate_critic_forward_backward_matches_eager(which):
    agent = make_agent()
    observations = torch.randn(64, 4, device="cuda")
    native = torch.rand(64, 2, device="cuda")*0.8+0.1
    with torch.no_grad():
        alpha, beta = agent.policy(observations)
        reference = agent.moments(alpha, beta).detach()
    targets = torch.randn(64, device="cuda")
    if which == "advantage":
        def objective(obs, actions, ref, labels):
            return critic_loss(agent, obs, actions, ref, labels)
        parameters = tuple(agent.critic.parameters())
    else:
        def objective(obs, actions, ref, labels):
            return value_loss(agent, obs, labels)
        parameters = tuple(agent.value.parameters())
    inputs = observations, native, reference, targets
    expected_loss, expected_metric = objective(*inputs)
    expected_loss.backward()
    expected_gradients = [p.grad.clone() for p in parameters]
    agent.zero_grad(set_to_none=True)
    compiled = torch.compile(objective, fullgraph=True, dynamic=False, mode="reduce-overhead")
    loss, metric = compiled(*inputs)
    loss.backward()
    torch.testing.assert_close(loss, expected_loss, atol=5e-6, rtol=5e-5)
    torch.testing.assert_close(metric, expected_metric, atol=5e-6, rtol=5e-5)
    for parameter, expected in zip(parameters, expected_gradients):
        torch.testing.assert_close(parameter.grad, expected, atol=1e-5, rtol=1e-4)
