"""Hard rollout KL, optimizer/RNG rollback, and independent value validation."""
import copy
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Beta, kl_divergence

from cleanrl.ppo_continuous_action_q_sale_pathwise_kl_v13 import (
    Agent, Args, ActorTrainer, CriticTrainer, KLActorTrainer, LAPBuffer,
    ActorQView, canonical_observation_pairs, normalize_rows, pathwise_actor_loss,
    exact_beta_kl, exact_beta_kl_dimensions, validate_args,
)
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


class LinearCritic(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2, dim, device="cuda"))
    def forward(self, states, actions, zsa, zs):
        return actions@self.weight.T


class AnalyticGain(KLActorTrainer):
    def __init__(self, *args):
        super().__init__(*args)
        self.candidate_starts = []
    def expected_q_gain(self, a, b, x, y, seed):
        gain = ((2*x/(x+y)-1)-(2*a/(a+b)-1)).sum(-1).double().mean()
        return gain, torch.zeros_like(gain)
    def _run_candidate(self, generator):
        self.candidate_starts.append((torch.cuda.get_rng_state().clone(), generator.get_state().clone(), float(self.learning_rate)))
        return super()._run_candidate(generator)


def system(**overrides):
    options = dict(num_envs=2, num_steps=8, num_minibatches=2, update_epochs=2,
                   hidden_dim=16, zs_dim=8, critic_batch_size=4,
                   critic_updates_per_rollout=4, target_update_samples=8,
                   replay_capacity=32, baseline_samples=3, compile=True,
                   actor_max_kl_trials=8, actor_lr=.1)
    options.update(overrides)
    args = validate_args(Args(**options))
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32),
                             single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32))
    agent = Agent(spaces, args).cuda()
    agent.critic = LinearCritic(2)
    return args, agent


def data(agent, count):
    states = torch.randn(count, agent.state_dim, device="cuda")
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(states))
        native = Beta(alpha, beta, validate_args=False).sample().clamp(1e-6, 1-1e-6)
        logprob = (Beta(alpha, beta, validate_args=False).log_prob(native)-agent.log_action_scale).sum(-1)
    return (states, native, logprob, torch.randn(count, device="cuda")), alpha, beta


def optimizer_tensors(optimizer):
    return {id(p): {key: value.clone() for key, value in state.items() if isinstance(value, torch.Tensor)}
            for p, state in optimizer.state.items()}


def test_fp64_forward_kl_is_full_rollout_mean_not_per_state_cap():
    old_a, old_b = torch.full((200, 2), 2., device="cuda"), torch.full((200, 2), 3., device="cuda")
    new_a, new_b = old_a.clone(), old_b.clone()
    new_a[0] = 6.
    actual = exact_beta_kl(old_a, old_b, new_a, new_b)
    reference = kl_divergence(Beta(old_a.double(), old_b.double()), Beta(new_a.double(), new_b.double())).sum(-1)
    torch.testing.assert_close(actual, reference.mean(), atol=1e-12, rtol=1e-10)
    assert actual.dtype == torch.float64
    assert reference.max() > .03 and actual < .03
    assert not torch.isclose(actual, exact_beta_kl(new_a, new_b, old_a, old_b))


@pytest.mark.parametrize("minibatches", [1, 2])
def test_rejected_trials_restore_adam_and_rng_before_actual_accepted_rerun(minibatches):
    args, agent = system(num_minibatches=minibatches)
    reference = copy.deepcopy(agent)
    staged, alpha, beta = data(agent, args.batch_size)
    trainer = AnalyticGain(agent, args, torch.device("cuda"))
    parameter_pointers = [p.data_ptr() for p in agent.actor.parameters()]
    lr_pointer = trainer.learning_rate.data_ptr()
    generator = torch.Generator(device="cuda").manual_seed(17)
    updates = trainer.train_rollout(*staged, generator, old_alpha=alpha, old_beta=beta)
    assert trainer.last_report["accepted"] == 1
    assert trainer.last_report["rejected_trials"] >= 1
    assert updates == args.update_epochs*args.num_minibatches
    assert trainer.last_report["measured_kl"] <= args.actor_kl_target-args.actor_kl_margin
    assert [p.data_ptr() for p in agent.actor.parameters()] == parameter_pointers
    assert trainer.learning_rate.data_ptr() == lr_pointer
    assert trainer.optimizer.param_groups[0]["lr"] is trainer.learning_rate
    for start in trainer.candidate_starts[1:]:
        assert torch.equal(start[0], trainer.candidate_starts[0][0])
        assert torch.equal(start[1], trainer.candidate_starts[0][1])
    accepted_start = trainer.candidate_starts[-1]
    final_rng, final_shuffle = torch.cuda.get_rng_state().clone(), generator.get_state().clone()
    fresh = ActorTrainer(reference, args, torch.device("cuda"))
    fresh.set_learning_rate(accepted_start[2])
    fresh.load_rollout(*staged)
    fresh.capture()
    torch.cuda.set_rng_state(accepted_start[0])
    reference_generator = torch.Generator(device="cuda")
    reference_generator.set_state(accepted_start[1])
    fresh.train_rollout(*staged, reference_generator)
    torch.cuda.synchronize()
    assert torch.equal(torch.cuda.get_rng_state(), final_rng)
    assert torch.equal(reference_generator.get_state(), final_shuffle)
    torch.testing.assert_close(trainer.metrics_history, fresh.metrics_history, atol=2e-5, rtol=2e-4)
    for actual, expected in zip(agent.actor.parameters(), reference.actor.parameters()):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(trainer.optimizer.state[actual][key], fresh.optimizer.state[expected][key], atol=2e-6, rtol=2e-4)
        assert trainer.optimizer.state[actual]["step"] == updates


def test_all_rejected_candidates_are_exact_optimizer_and_rng_noop():
    class Reject(AnalyticGain):
        def expected_q_gain(self, a, b, x, y, seed):
            return torch.tensor(-1e6, device="cuda"), torch.zeros((), device="cuda")
    args, agent = system(actor_lr=.002, actor_max_kl_trials=3)
    trainer = Reject(agent, args, torch.device("cuda"))
    staged, alpha, beta = data(agent, args.batch_size)
    trainer.load_rollout(*staged)
    trainer.capture()
    parameters = [p.detach().clone() for p in agent.actor.parameters()]
    gradients = [p.grad.clone() for p in agent.actor.parameters()]
    optimizer = optimizer_tensors(trainer.optimizer)
    lr = trainer.learning_rate.clone()
    generator = torch.Generator(device="cuda").manual_seed(41)
    cuda_rng, shuffle_rng = torch.cuda.get_rng_state().clone(), generator.get_state().clone()
    updates = trainer.train_rollout(*staged, generator, old_alpha=alpha, old_beta=beta)
    assert updates == 0 and trainer.last_report["skipped"] == 1
    assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)
    assert torch.equal(generator.get_state(), shuffle_rng)
    torch.testing.assert_close(trainer.learning_rate, lr, rtol=0, atol=0)
    assert torch.count_nonzero(trainer.metrics_history) == 0
    assert torch.count_nonzero(trainer.gradient_norms) == 0
    for p, value, grad in zip(agent.actor.parameters(), parameters, gradients):
        torch.testing.assert_close(p, value, rtol=0, atol=0)
        torch.testing.assert_close(p.grad, grad, rtol=0, atol=0)
        for key, previous in optimizer[id(p)].items():
            torch.testing.assert_close(trainer.optimizer.state[p][key], previous, rtol=0, atol=0)


def test_underused_budget_regrows_rate_without_replacing_lr_storage_or_annealing():
    args, agent = system(actor_lr=.001)
    trainer = AnalyticGain(agent, args, torch.device("cuda"))
    trainer.lr_multiplier = .1
    trainer.set_learning_rate(.001)
    staged, alpha, beta = data(agent, args.batch_size)
    trainer.train_rollout(*staged, torch.Generator(device="cuda").manual_seed(19), old_alpha=alpha, old_beta=beta)
    assert trainer.last_report["accepted"]
    assert trainer.lr_multiplier > .1
    assert trainer.lr_multiplier <= 1
    pointer = trainer.learning_rate.data_ptr()
    trainer.set_learning_rate(.0005)
    torch.testing.assert_close(trainer.learning_rate, torch.tensor(.0005*trainer.lr_multiplier, device="cuda"))
    assert trainer.learning_rate.data_ptr() == pointer


def test_value_validation_has_isolated_rng_and_identical_policy_zero_paired_gain():
    args, agent = system(actor_lr=.001)
    trainer = KLActorTrainer(agent, args, torch.device("cuda"))
    staged, alpha, beta = data(agent, args.batch_size)
    trainer.load_rollout(*staged)
    before = torch.cuda.get_rng_state().clone()
    gain, sem = trainer.expected_q_gain(alpha, beta, alpha, beta, 12345)
    assert torch.equal(torch.cuda.get_rng_state(), before)
    assert gain == 0 and sem == 0


def test_host_beta_parameters_match_the_actual_native_sampling_law():
    logits = np.random.default_rng(7).normal(size=(16, 12)).astype(np.float32)
    alpha, beta = beta_concentrations_host(logits)
    sampler = make_beta_sampler(16, 6, np.full(6, -1., np.float32), np.full(6, 1., np.float32))
    native, _ = sampler(logits, np.random.default_rng(33))
    expected = np.random.default_rng(33).beta(alpha, beta).astype(np.float32)
    np.clip(expected, 1e-6, 1-1e-6, out=expected)
    np.testing.assert_array_equal(native, expected)


def test_full_production_critic_and_kl_actor_lifecycle():
    args = validate_args(Args())
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32),
                             single_action_space=gym.spaces.Box(-1., 1., (6,), np.float32))
    agent = Agent(spaces, args).cuda()
    buffer = LAPBuffer(args.batch_size, 17, 6, torch.device("cuda"))
    critic = CriticTrainer(agent, buffer, args, torch.device("cuda"))
    actor = KLActorTrainer(agent, args, torch.device("cuda"))
    generator = torch.Generator(device="cuda").manual_seed(23)
    for rollout in range(3):
        staged, alpha, beta = data(agent, args.batch_size)
        fields = {"raw_observations": staged[0].view(args.num_steps, args.num_envs, 17),
                  "raw_next": torch.randn(args.num_steps, args.num_envs, 17, device="cuda"),
                  "native_actions": staged[1].view(args.num_steps, args.num_envs, 6),
                  "raw_rewards": torch.randn(args.num_steps, args.num_envs, 1, device="cuda")*.1,
                  "env_ids": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(args.num_steps, -1, -1),
                  "clusters": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(args.num_steps, -1, -1)}
        flags = torch.zeros(args.num_steps, args.num_envs, device="cuda")
        buffer.add(fields, flags, flags, fresh=True)
        critic.train_rollout()
        actor.train_rollout(*staged, generator, old_alpha=alpha, old_beta=beta)
        with torch.no_grad():
            new_alpha, new_beta = agent.policy(staged[0])
            kl = exact_beta_kl(alpha, beta, new_alpha, new_beta)
        assert torch.isfinite(kl) and kl <= .03
        assert critic.updates == (rollout+1)*1024
        assert all(torch.isfinite(parameter).all() for parameter in agent.actor.parameters())



def test_joint_scope_sums_dimensions_without_increasing_budget():
    args, agent = system(actor_lr=.001)
    controller = AnalyticGain(agent, args, torch.device("cuda"))
    old_a, old_b = torch.full((16, 2), 2., device="cuda"), torch.full((16, 2), 3., device="cuda")
    new_a, new_b = old_a.clone(), old_b.clone()
    new_a[:, 0] += .5
    constraint, joint, maximum = controller._measure_kl(old_a, old_b, new_a, new_b)
    dimensions = exact_beta_kl_dimensions(old_a, old_b, new_a, new_b)
    assert constraint == maximum
    assert dimensions[1] == 0
    assert maximum == joint and maximum > .03
    # A 2*0.03 joint limit would incorrectly permit this concentrated violation.
    assert joint < .06
    both_a = old_a+.55
    constraint, joint, maximum = controller._measure_kl(old_a, old_b, both_a, new_b)
    assert constraint == joint
    assert joint > maximum



class StateOnlyCritic(torch.nn.Module):
    def forward(self, states, actions, zsa, zs):
        return states[:, :1].expand(-1, 2)


def test_policy_law_stays_historical_but_value_queries_use_canonical_critic_coordinates():
    args, agent = system(actor_lr=.001)
    agent.critic = StateOnlyCritic()
    staged, old_alpha, old_beta = data(agent, args.batch_size)
    historical = staged[0]
    canonical = historical*3+7
    next_canonical = canonical+2
    with torch.no_grad():
        stats = agent.rollout_statistics(historical, staged[1], canonical)
        value = agent.get_value(historical, canonical)
        next_value = agent.get_value(historical+1, next_canonical)
    torch.testing.assert_close(stats[2], old_alpha)
    torch.testing.assert_close(stats[3], old_beta)
    torch.testing.assert_close(stats[0], canonical[:, 0])
    torch.testing.assert_close(stats[6], canonical[:, 0])
    torch.testing.assert_close(value, canonical[:, 0])
    torch.testing.assert_close(next_value, next_canonical[:, 0])
    assert not torch.allclose(value, historical[:, 0])


def test_canonical_actor_inputs_exactly_match_critic_fit_and_validation_uses_them():
    args, agent = system(actor_lr=.001)
    staged, alpha, beta = data(agent, args.batch_size)
    raw, raw_next = torch.randn(args.batch_size, 4, device="cuda"), torch.randn(args.batch_size, 4, device="cuda")
    owners = torch.arange(args.batch_size, device="cuda")%2
    means = torch.tensor([[4., -2., 1., 3.], [-3., 1., 2., 5.]], device="cuda")
    scales = torch.tensor([[.5, 2., 3., 1.], [2., .5, 4., 2.]], device="cuda")
    canonical, canonical_next = canonical_observation_pairs(raw, raw_next, owners, means, scales)
    buffer = LAPBuffer(args.batch_size, 4, 2, torch.device("cuda"))
    fields = {"raw_observations": raw.view(8, 2, 4), "raw_next": raw_next.view(8, 2, 4),
              "native_actions": staged[1].view(8, 2, 2), "raw_rewards": torch.ones(8, 2, 1, device="cuda"),
              "env_ids": owners.view(8, 2, 1).float(), "clusters": owners.view(8, 2, 1).float()}
    zeros = torch.zeros(8, 2, device="cuda")
    buffer.add(fields, zeros, zeros, fresh=True)
    fit_obs, _, fit_next, _, _ = normalize_rows(buffer.data, buffer.fields, means, scales, torch.ones(2, device="cuda"))
    torch.testing.assert_close(canonical, fit_obs, rtol=0, atol=0)
    torch.testing.assert_close(canonical_next, fit_next, rtol=0, atol=0)
    actor = KLActorTrainer(agent, args, torch.device("cuda"))
    actor.load_rollout(*staged, critic_observations=canonical)
    torch.testing.assert_close(actor.observations, staged[0], rtol=0, atol=0)
    torch.testing.assert_close(actor.critic_observations, canonical, rtol=0, atol=0)
    queries = []
    view = actor.critic_view
    def validation(states, actions):
        queries.append(states.clone())
        return view(states, actions)
    actor.validation_q = validation
    actor.expected_q_gain(alpha, beta, alpha, beta, 91)
    for query in queries:
        torch.testing.assert_close(query.view(args.actor_validation_samples, args.batch_size, 4)[0], canonical)
    with torch.no_grad():
        current_alpha, current_beta = actor.policy_statistics(actor.observations)
    assert exact_beta_kl(alpha, beta, current_alpha, current_beta) < 1e-12


def test_pathwise_gradient_routes_canonical_q_state_and_identical_coordinate_fallback():
    args, agent = system(actor_lr=.001)
    class StateAction(torch.nn.Module):
        def forward(self, states, actions, zsa, zs):
            q = (1+states[:, :1])*actions[:, :1]+states[:, 1:2]
            return q.expand(-1, 2)
    agent.critic = StateAction()
    staged, _, _ = data(agent, args.batch_size)
    historical = staged[0]
    canonical = historical*2+5
    seen = []
    real_view = ActorQView(agent)
    def record(states, actions):
        seen.append(states.detach().clone())
        return real_view(states, actions)
    loss, _ = pathwise_actor_loss(agent, historical, staged[1], staged[2], args,
                                  critic_view=record, critic_observations=canonical)
    gradients = torch.autograd.grad(loss, tuple(agent.actor.parameters()))
    assert sum(g.square().sum() for g in gradients) > 0
    torch.testing.assert_close(seen[0].view(args.pathwise_samples, args.batch_size, 4)[0], canonical)
    actions = torch.randn(args.batch_size, 2, device="cuda", requires_grad=True)
    derivative = torch.autograd.grad(real_view(canonical, actions).mean(1).sum(), actions)[0]
    torch.testing.assert_close(derivative[:, 0], 1+canonical[:, 0])
    rng = torch.cuda.get_rng_state()
    old_loss, _ = pathwise_actor_loss(agent, historical, staged[1], staged[2], args)
    old_gradient = torch.autograd.grad(old_loss, tuple(agent.actor.parameters()))
    torch.cuda.set_rng_state(rng)
    explicit_loss, _ = pathwise_actor_loss(agent, historical, staged[1], staged[2], args,
                                         critic_observations=historical)
    explicit_gradient = torch.autograd.grad(explicit_loss, tuple(agent.actor.parameters()))
    torch.testing.assert_close(old_loss, explicit_loss, rtol=0, atol=0)
    for actual, expected in zip(explicit_gradient, old_gradient):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
