"""Distribution-Q identification, storage, derivatives, and captured-update contracts."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_sale_distribution_kl_v14 import (
    ActorQView, ActorTrainer, Agent, Args, CriticTrainer, KLActorTrainer, LAPBuffer, actor_loss,
    behavior_distribution_snapshot, beta_distribution_inputs, normalize_critic_observations, normalize_rows,
    exact_beta_kl, validate_args,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "distribution-Q contracts require CUDA"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def small_system(**overrides):
    options = dict(num_envs=2, num_steps=8, num_minibatches=2, update_epochs=2,
                   hidden_dim=16, zs_dim=8, critic_batch_size=4,
                   critic_updates_per_rollout=4, target_update_samples=8,
                   replay_capacity=32, compile=False)
    options.update(overrides)
    args = validate_args(Args(**options))
    spaces = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32),
    )
    agent = Agent(spaces, args).cuda()
    buffer = LAPBuffer(args.replay_capacity, 4, 2, torch.device("cuda"))
    trainer = CriticTrainer(agent, buffer, args, torch.device("cuda"))
    return args, agent, buffer, trainer


def add_data(agent, buffer, *, reward=2.):
    shape = (8, 2)
    observations = torch.randn(*shape, 4, device="cuda")
    with torch.no_grad():
        alpha, beta = agent.policy(observations.flatten(0, 1))
        inputs = agent.distribution_inputs(alpha, beta)
    fields = {
        "raw_observations": observations,
        "raw_next": torch.randn(*shape, 4, device="cuda"),
        "native_actions": torch.rand(*shape, 2, device="cuda")*.8+.1,
        "behavior_alpha": alpha.view(*shape, 2),
        "behavior_beta": beta.view(*shape, 2),
        "distribution_inputs": inputs.view(*shape, 4),
        "raw_rewards": torch.full((*shape, 1), reward, device="cuda"),
        "env_ids": torch.tensor([0., 1.], device="cuda").view(1, 2, 1).expand(8, -1, -1),
        "clusters": torch.arange(16, device="cuda").view(8, 2, 1).float()//4,
    }
    buffer.add(fields, torch.zeros(*shape, device="cuda"), torch.zeros(*shape, device="cuda"), fresh=True)
    return fields


def test_mean_and_std_are_per_actuator_physical_beta_moments():
    alpha = torch.tensor([[2., 4.], [1.3, 2.5]], device="cuda", requires_grad=True)
    beta = torch.tensor([[3., 2.], [4., 1.8]], device="cuda", requires_grad=True)
    low = torch.tensor([-2., 1.], device="cuda")
    high = torch.tensor([4., 5.], device="cuda")
    inputs = beta_distribution_inputs(alpha, beta, low, high)
    distribution = Beta(alpha, beta)
    torch.testing.assert_close(inputs[:, :2], low+(high-low)*distribution.mean)
    torch.testing.assert_close(inputs[:, 2:], (high-low)*distribution.variance.sqrt())
    assert inputs.shape == (2, 4)
    for part in (inputs[:, :2], inputs[:, 2:]):
        for gradient in torch.autograd.grad(part.sum(), (alpha, beta), retain_graph=True):
            assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_host_snapshot_matches_the_actual_fused_sampling_parameters():
    logits = np.array([[.1, 4., -.4, -3.], [2., -2., .8, .2]], dtype=np.float32)
    low, high = np.array([-1., -2.], np.float32), np.array([1., 3.], np.float32)
    alpha, beta, inputs = behavior_distribution_snapshot(logits, low, high)
    expected_alpha, expected_beta = beta_concentrations_host(logits)
    np.testing.assert_array_equal(alpha, expected_alpha)
    np.testing.assert_array_equal(beta, expected_beta)
    sampler = make_beta_sampler(2, 2, low, high)
    native, _ = sampler(logits, np.random.default_rng(17))
    expected_native = np.random.default_rng(17).beta(alpha, beta).astype(np.float32).clip(1e-6, 1-1e-6)
    np.testing.assert_array_equal(native, expected_native)
    expected_inputs = beta_distribution_inputs(torch.as_tensor(alpha, device="cuda"),
        torch.as_tensor(beta, device="cuda"), torch.as_tensor(low, device="cuda"),
        torch.as_tensor(high, device="cuda")).cpu().numpy()
    np.testing.assert_allclose(inputs, expected_inputs, rtol=2e-6, atol=2e-7)
    frozen = tuple(x.copy() for x in (alpha, beta, inputs))
    logits.fill(0)
    sampler(logits, np.random.default_rng(19))
    for stored, original in zip((alpha, beta, inputs), frozen):
        np.testing.assert_array_equal(stored, original)


def test_data_fit_uses_stored_distribution_not_the_executed_action():
    _, agent, buffer, _ = small_system()
    fields = add_data(agent, buffer)
    rows = buffer.data[:buffer.size].clone()
    means = torch.zeros(2, 4, device="cuda")
    scales = torch.ones_like(means)
    result = normalize_rows(rows, buffer.fields, means, scales, torch.ones(2, device="cuda"))
    torch.testing.assert_close(result[1], fields["distribution_inputs"].flatten(0, 1))
    rows[:, buffer.fields["native_actions"]].fill_(.999)
    changed = normalize_rows(rows, buffer.fields, means+10, scales*3, torch.full((2,), 999., device="cuda"))
    torch.testing.assert_close(changed[1], result[1], rtol=0, atol=0)
    torch.testing.assert_close(changed[3], result[3], rtol=0, atol=0)
    assert not torch.equal(changed[0], result[0])
    assert agent.critic.q01.in_features == agent.state_dim+2*agent.action_dim
    assert agent.encoder.zsa1.in_features == 8+2*agent.action_dim
    with pytest.raises(ValueError, match="mean and std"):
        agent.q_values(result[0], torch.zeros(buffer.size, agent.action_dim, device="cuda"))


def test_actor_uses_historical_policy_inputs_and_nonidentity_critic_coordinates():
    args, agent, buffer, _ = small_system()
    fields = add_data(agent, buffer)
    owners = fields["env_ids"]
    means = torch.tensor([[2., 1., -3., 4.], [-1., 3., 2., -4.]], device="cuda")
    scales = torch.tensor([[3., 2., 5., 2.], [2., 4., 3., 5.]], device="cuda")
    canonical = normalize_critic_observations(fields["raw_observations"].flatten(0, 1), owners, means, scales)
    rows = buffer.data[:buffer.size]
    torch.testing.assert_close(canonical,
        normalize_rows(rows, buffer.fields, means, scales, torch.ones(2, device="cuda"))[0])
    historical = fields["raw_observations"].flatten(0, 1)+1.5
    assert not torch.equal(historical, canonical)
    expected_alpha, expected_beta = agent.policy(historical)
    native = fields["native_actions"].flatten(0, 1)
    logp = (Beta(expected_alpha, expected_beta).log_prob(native)-agent.log_action_scale).sum(-1).detach()
    calls = []
    class RecordingValue:
        def __call__(self, states, inputs):
            calls.append((states.detach().clone(), inputs.detach().clone()))
            return (states[:, :1]*inputs[:, :1]+inputs[:, 2:].sum(-1, keepdim=True)).expand(-1, 2)
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    actor.critic_view = RecordingValue()
    actor.load_rollout(historical, native, logp, torch.zeros(16, device="cuda"), canonical)
    actor.indices.copy_(torch.arange(args.minibatch_size, device="cuda"))
    actor._step()
    observed_states, observed_inputs = calls[-1]
    torch.testing.assert_close(observed_states, canonical[:args.minibatch_size])
    torch.testing.assert_close(observed_inputs,
        agent.distribution_inputs(expected_alpha, expected_beta)[:args.minibatch_size])
    torch.testing.assert_close(actor.observations, historical)


def test_value_diagnostics_split_policy_and_critic_inputs_including_next_states(monkeypatch):
    _, agent, _, _ = small_system()
    historical = torch.randn(16, 4, device="cuda")
    canonical = historical*.25-2
    calls = []
    def value(states, inputs, **kwargs):
        calls.append((states.clone(), inputs.clone()))
        return (states[:, :1]+inputs[:, :1]).expand(-1, 2)
    monkeypatch.setattr(agent, "q_values", value)
    alpha, beta = agent.policy(historical)
    inputs = agent.distribution_inputs(alpha, beta)
    result = agent.get_value(historical, canonical)
    torch.testing.assert_close(calls[-1][0], canonical)
    torch.testing.assert_close(calls[-1][1], inputs)
    torch.testing.assert_close(result, (canonical[:, :1]+inputs[:, :1]).flatten())
    native = torch.full_like(alpha, .4)
    stored_alpha, stored_beta = alpha.detach()+.1, beta.detach()+.2
    stored_inputs = agent.distribution_inputs(stored_alpha, stored_beta)
    result, logp, *_ = agent.rollout_statistics(historical, native, stored_alpha,
        stored_beta, stored_inputs, canonical)
    torch.testing.assert_close(calls[-1][0], canonical)
    torch.testing.assert_close(calls[-1][1], stored_inputs)
    torch.testing.assert_close(logp,
        (Beta(stored_alpha, stored_beta).log_prob(native)-agent.log_action_scale).sum(-1))


def test_kl_remains_in_behavior_coordinates_but_distribution_gain_uses_canonical_states():
    args, agent, _, _ = small_system()
    historical = torch.randn(16, 4, device="cuda")
    canonical = historical*.2+3
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(historical))
        wrong_alpha, wrong_beta = agent.policy(canonical)
    assert exact_beta_kl(alpha, beta, wrong_alpha, wrong_beta) > 0
    native = torch.full_like(alpha, .4)
    logp = (Beta(alpha, beta).log_prob(native)-agent.log_action_scale).sum(-1)
    actor = KLActorTrainer(agent, args, torch.device("cuda"))
    actor.load_rollout(historical, native, logp, torch.zeros(16, device="cuda"), canonical)
    current_alpha, current_beta = actor.policy_statistics(actor.observations)
    torch.testing.assert_close(exact_beta_kl(alpha, beta, current_alpha, current_beta),
                               torch.zeros((), device="cuda", dtype=torch.float64), atol=1e-12, rtol=0)
    calls = []
    def value(states, inputs):
        calls.append(states.clone())
        return (states[:, :1]*inputs[:, :1]).expand(-1, 2)
    actor.validation_q = value
    gain, sem = actor.expected_q_gain(alpha, beta, alpha+.1, beta, 4)
    assert torch.isfinite(gain) and sem == 0
    assert len(calls) == 2
    for query in calls:
        torch.testing.assert_close(query, canonical)


def test_rollout_value_likelihood_use_exact_stored_behavior_even_after_actor_changes(monkeypatch):
    _, agent, _, _ = small_system()
    observations = torch.randn(16, 4, device="cuda")
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(observations))
        inputs = agent.distribution_inputs(alpha, beta)
        native = torch.full_like(alpha, .43)
        expected_q = agent.q_values(observations, inputs).mean(1)
        expected_logp = (Beta(alpha, beta).log_prob(native)-agent.log_action_scale).sum(-1)
        agent.actor[-1].bias.add_(1.)
    monkeypatch.setattr(Beta, "sample", lambda *args, **kwargs: pytest.fail("distribution value sampled actions"))
    value, logp, stored_alpha, stored_beta = agent.rollout_statistics(observations, native, alpha, beta, inputs)
    torch.testing.assert_close(value, expected_q)
    torch.testing.assert_close(logp, expected_logp)
    torch.testing.assert_close(stored_alpha, alpha)
    torch.testing.assert_close(stored_beta, beta)
    assert not torch.equal(agent.policy(observations)[0], stored_alpha)


def test_distribution_target_is_exact_expected_next_input_under_frozen_behavior(monkeypatch):
    args, agent, _, trainer = small_system(target_range=False)
    observations = torch.randn(8, 4, device="cuda")
    next_observations = torch.randn_like(observations)
    with torch.no_grad():
        alpha, beta = agent.policy(observations)
        inputs = agent.distribution_inputs(alpha, beta)
        next_alpha, next_beta = agent.policy(next_observations)
        expected_next = agent.distribution_inputs(next_alpha, next_beta)
    trainer.freeze_behavior_policy()
    with torch.no_grad():
        agent.actor[-1].bias.add_(2.)
    seen = []
    def target_q(states, controls, *, target=False):
        assert target
        seen.append(controls.clone())
        return torch.stack((controls.sum(-1), controls.sum(-1)+1), -1)
    monkeypatch.setattr(agent, "q_values", target_q)
    monkeypatch.setattr(Beta, "sample", lambda *args, **kwargs: pytest.fail("target sampled actions"))
    monkeypatch.setattr(Beta, "rsample", lambda *args, **kwargs: pytest.fail("target reparameterized actions"))
    rewards = torch.arange(8, device="cuda").float().unsqueeze(-1)
    terminated = torch.zeros(8, 1, device="cuda")
    terminated[0] = 1
    _, _, targets, _, _, bootstrap, _ = trainer._critic_loss(observations, inputs, next_observations, rewards, terminated)
    torch.testing.assert_close(seen[0], expected_next)
    torch.testing.assert_close(bootstrap, expected_next.sum(-1, keepdim=True))
    torch.testing.assert_close(targets, rewards+args.gamma*(1-terminated)*bootstrap)
    assert targets[0] == rewards[0]


def test_actor_is_deterministic_and_never_uses_action_or_gae_as_its_objective(monkeypatch):
    args, agent, _, _ = small_system()
    observations = torch.randn(16, 4, device="cuda")
    native = torch.full((16, 2), .4, device="cuda")
    old_logp = torch.randn(16, device="cuda")
    class DistributionValue:
        def __call__(self, states, controls):
            value = controls[:, :2].sum(-1)+3*controls[:, 2:].sum(-1)
            return value.unsqueeze(-1).expand(-1, 2)
    monkeypatch.setattr(Beta, "sample", lambda *args, **kwargs: pytest.fail("actor sampled actions"))
    monkeypatch.setattr(Beta, "rsample", lambda *args, **kwargs: pytest.fail("actor reparameterized actions"))
    rng_before = torch.cuda.get_rng_state().clone()
    first, _ = actor_loss(agent, observations, native, old_logp, torch.zeros(16, device="cuda"), args, DistributionValue())
    first.backward()
    gradients = [p.grad.clone() for p in agent.actor.parameters()]
    agent.actor.zero_grad(set_to_none=True)
    second, _ = actor_loss(agent, observations, 1-native, old_logp+10,
                           torch.full((16,), 999., device="cuda"), args, DistributionValue())
    second.backward()
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    for parameter, expected in zip(agent.actor.parameters(), gradients):
        torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0)
    assert sum(float(g.abs().sum()) for g in gradients) > 0
    assert torch.equal(torch.cuda.get_rng_state(), rng_before)


def test_frozen_critic_view_keeps_distribution_derivatives_and_no_parameter_gradients():
    _, agent, _, _ = small_system()
    observations = torch.randn(16, 4, device="cuda")
    controls = torch.randn(16, 4, device="cuda", requires_grad=True)
    views = ActorQView(agent)
    before = {name: p.detach().clone() for name, p in agent.critic.named_parameters()}
    value = views(observations, controls).sum()
    value.backward()
    assert controls.grad[:, :2].abs().sum() > 0
    assert controls.grad[:, 2:].abs().sum() > 0
    assert all(p.grad is None for p in agent.critic.parameters())
    assert all(p.grad is None for p in agent.fixed_encoder.parameters())
    for name, parameter in agent.critic.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


def test_raw_and_sale_routes_both_contribute_to_mean_and_std_gradients():
    _, agent, _, _ = small_system()
    states = torch.randn(16, 4, device="cuda")
    inputs = torch.randn(16, 4, device="cuda", requires_grad=True)
    view = ActorQView(agent)
    zs = agent.fixed_encoder.zs(states)
    zsa = agent.fixed_encoder.zsa(zs, inputs)
    def evaluate(raw_inputs, embedding):
        return torch.func.functional_call(agent.critic, (view.parameters, view.buffers),
                                         (states, raw_inputs, embedding, zs)).sum()
    full = torch.autograd.grad(view(states, inputs).sum(), inputs)[0]
    raw = torch.autograd.grad(evaluate(inputs, zsa.detach()), inputs)[0]
    sale = torch.autograd.grad(evaluate(inputs.detach(), zsa), inputs)[0]
    torch.testing.assert_close(full, raw+sale, rtol=2e-5, atol=1e-7)
    for route in (raw, sale):
        assert route[:, :2].abs().sum() > 0
        assert route[:, 2:].abs().sum() > 0


def test_critic_fits_detached_behavior_inputs_without_optimizing_the_actor():
    _, agent, buffer, trainer = small_system(target_range=False)
    fields = add_data(agent, buffer)
    states = fields["raw_observations"].flatten(0, 1)
    controls = fields["distribution_inputs"].flatten(0, 1)
    next_states = fields["raw_next"].flatten(0, 1)
    trainer.freeze_behavior_policy()
    loss, *_ = trainer._critic_loss(states, controls, next_states,
        fields["raw_rewards"].flatten(0, 1), torch.zeros(16, 1, device="cuda"))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in agent.critic.parameters())
    assert all(p.grad is None for p in agent.actor.parameters())
    assert all(p.grad is None for p in trainer.behavior_actor.parameters())
    assert all(p.grad is None for p in agent.fixed_encoder.parameters())


def test_compiled_distribution_loss_matches_eager_without_rng_or_critic_gradients():
    args, agent, _, _ = small_system()
    observations = torch.randn(16, 4, device="cuda")
    native = torch.full((16, 2), .45, device="cuda")
    with torch.no_grad():
        alpha, beta = agent.policy(observations)
        old_logp = (Beta(alpha, beta).log_prob(native)-agent.log_action_scale).sum(-1)
    advantages = torch.randn(16, device="cuda")
    view = ActorQView(agent)
    def objective(states, draws, logp, labels):
        return actor_loss(agent, states, draws, logp, labels, args, view)
    eager, _ = objective(observations, native, old_logp, advantages)
    expected = torch.autograd.grad(eager, tuple(agent.actor.parameters()))
    compiled = graph_compile(objective)
    result, _ = compiled(observations, native, old_logp, advantages)
    actual = torch.autograd.grad(result, tuple(agent.actor.parameters()))
    torch.testing.assert_close(result, eager)
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, rtol=2e-4, atol=2e-6)
    assert all(p.grad is None for p in agent.critic.parameters())


def test_fresh_distribution_graph_interleaves_behavior_refresh_and_actor_updates():
    args, agent, buffer, trainer = small_system(compile=True, target_range=False)
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    generator = torch.Generator(device="cuda").manual_seed(2)
    for _ in range(3):
        fields = add_data(agent, buffer)
        trainer.freeze_behavior_policy()
        metrics = trainer.train_rollout()
        observations = fields["raw_observations"].flatten(0, 1)
        native = fields["native_actions"].flatten(0, 1)
        with torch.no_grad():
            alpha, beta = fields["behavior_alpha"].flatten(0, 1), fields["behavior_beta"].flatten(0, 1)
            old_logp = (Beta(alpha, beta).log_prob(native)-agent.log_action_scale).sum(-1)
        updates = actor.train_rollout(observations, native, old_logp,
                                      torch.zeros(16, device="cuda"), generator)
        torch.cuda.synchronize()
        assert torch.isfinite(metrics).all() and updates > 0
        assert trainer.history["distribution_inputs"].shape[-1] == 4
    assert trainer.behavior_version == 3
    assert trainer.updates == 3*args.critic_updates_per_rollout


def test_distribution_version_rejects_score_actors_replay_and_entropy_penalties():
    for options in ({"actor_mode": "pathwise"}, {"actor_mode": "gae"},
                    {"critic_data": "replay"}, {"ent_coef": .01}):
        with pytest.raises(ValueError):
            validate_args(Args(**options))
    assert validate_args(Args()).total_timesteps == 50_000_000


def test_distribution_gain_validation_is_deterministic_with_zero_integration_sem():
    args, agent, _, _ = small_system()
    trainer = KLActorTrainer(agent, args, torch.device("cuda"))
    trainer.observations.zero_()
    def value(states, inputs):
        return (inputs[:, :2].sum(-1)+inputs[:, 2:].sum(-1)).unsqueeze(-1).expand(-1, 2)
    trainer.validation_q = value
    reference_alpha = torch.full((16, 2), 2., device="cuda")
    reference_beta = torch.full_like(reference_alpha, 3.)
    candidate_alpha, candidate_beta = reference_alpha+1, reference_beta
    before = torch.cuda.get_rng_state().clone()
    gain, sem = trainer.expected_q_gain(reference_alpha, reference_beta,
                                       candidate_alpha, candidate_beta, 9)
    reference = agent.distribution_inputs(reference_alpha, reference_beta)
    candidate = agent.distribution_inputs(candidate_alpha, candidate_beta)
    torch.testing.assert_close(gain.float(), (candidate-reference).sum(-1).mean())
    assert sem == 0 and torch.equal(before, torch.cuda.get_rng_state())


@pytest.mark.parametrize("trials", [1, 6])
def test_hard_kl_retry_restores_adam_and_rejected_burst_rng_in_place(trials):
    args, agent, _, _ = small_system(actor_max_kl_trials=trials)
    trainer = KLActorTrainer(agent, args, torch.device("cuda"))
    observations = torch.randn(16, 4, device="cuda")
    native = torch.full((16, 2), .45, device="cuda")
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(observations))
        logp = (Beta(alpha, beta).log_prob(native)-agent.log_action_scale).sum(-1)
    labels = torch.zeros(16, device="cuda")
    trainer.load_rollout(observations, native, logp, labels)
    trainer.capture()
    parameters = [p.clone() for p in agent.actor.parameters()]
    moment_tensors = [value for state in trainer.optimizer.state.values()
                      for value in state.values() if isinstance(value, torch.Tensor)]
    moments = [x.clone() for x in moment_tensors]
    addresses = [x.data_ptr() for x in moment_tensors]
    generator = torch.Generator(device="cuda").manual_seed(4)
    shuffle_before = generator.get_state().clone()
    cuda_before = torch.cuda.get_rng_state().clone()
    pattern = torch.tensor([1., -1., .5, -.5], device="cuda")
    def candidate(shuffle):
        with torch.no_grad():
            agent.actor[-1].bias.add_(1e5*trainer.learning_rate*pattern)
            for value in moment_tensors:
                value.add_(1)
            trainer.metrics_history.fill_(7)
            trainer.gradient_norms.fill_(8)
            torch.rand(3, device="cuda")
            torch.rand(3, device="cuda", generator=shuffle)
        return trainer.max_updates
    trainer._run_candidate = candidate
    trainer.expected_q_gain = lambda *values: (torch.ones((), device="cuda"), torch.zeros((), device="cuda"))
    accepted = trainer.train_rollout(observations, native, logp, labels, generator,
                                     old_alpha=alpha, old_beta=beta)
    new_alpha, new_beta = agent.policy(observations)
    assert exact_beta_kl(alpha, beta, new_alpha, new_beta) <= .03
    assert [x.data_ptr() for x in moment_tensors] == addresses
    if trials == 1:
        assert accepted == 0 and trainer.last_report["skipped"] == 1
        for parameter, original in zip(agent.actor.parameters(), parameters):
            torch.testing.assert_close(parameter, original, rtol=0, atol=0)
        for value, original in zip(moment_tensors, moments):
            torch.testing.assert_close(value, original, rtol=0, atol=0)
        assert torch.equal(shuffle_before, generator.get_state())
        assert torch.equal(cuda_before, torch.cuda.get_rng_state())
    else:
        assert accepted > 0 and trainer.last_report["rejected_trials"] > 0
        for value, original in zip(moment_tensors, moments):
            torch.testing.assert_close(value, original+1, rtol=0, atol=0)
