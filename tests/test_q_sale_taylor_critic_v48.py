"""Contracts for q_sale v48: the Taylor critic, its Q(lambda) targets and the closed-form actor gain."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_q_sale_taylor_critic_v48 as candidate
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v48 trains CUDA critics")
STATE, ACTION = 5, 3
SMALL = dict(num_envs=2, num_steps=8, hidden_dim=16, zs_dim=8, critic_epochs=3, critic_minibatches=4,
             encoder_updates_per_rollout=5, encoder_batch_size=4, actor_kl_refinements=3,
             actor_cg_iterations=30, compile=False)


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


def _system(state_dim=STATE, action_dim=ACTION, **overrides):
    args = candidate.validate_args(candidate.Args(**{**SMALL, **overrides}))
    device = torch.device("cuda")
    agent = candidate.Agent(_spaces(state_dim, action_dim), args).cuda()
    return args, agent, candidate.CriticTrainer(agent, args, device), candidate.ActorTrainer(agent, args, device)


def _normalizers(num_envs, state_dim, reward_variance=1.):
    return (SimpleNamespace(means=np.zeros((num_envs, state_dim)), variances=np.ones((num_envs, state_dim)),
                            counts=np.ones(num_envs), epsilon=1e-8),
            SimpleNamespace(means=np.zeros(num_envs), variances=np.full(num_envs, reward_variance),
                            counts=np.ones(num_envs), returns=np.zeros(num_envs), epsilon=1e-8))


def _rollout(args, agent, seed=11, termination_rate=.2, truncation_rate=.2, reward=None, dynamics=None):
    """A (T, N) rollout drawn from the agent's current law; reward(obs, native) overrides noise rewards.

    dynamics=None draws every observation and next observation independently. A matrix makes
    each env a deterministic chain, s' = s @ dynamics, whose next observation is the following
    row except after a boundary, where the following row is a fresh start.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (args.num_steps, args.num_envs)

    def uniform(*size):
        return torch.rand(*shape, *size, device="cuda", generator=generator)

    observations = torch.randn(*shape, agent.state_dim, device="cuda", generator=generator)
    raw_next = torch.randn(*shape, agent.state_dim, device="cuda", generator=generator)
    terminations = (uniform() < termination_rate).float()
    truncations = ((uniform() < truncation_rate).float()*(1-terminations))
    if dynamics is not None:
        boundaries = torch.maximum(terminations, truncations).bool()
        for step in range(args.num_steps):
            raw_next[step] = observations[step]@dynamics
            if step+1 < args.num_steps:
                observations[step+1] = torch.where(boundaries[step, :, None], observations[step+1], raw_next[step])
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(observations.flatten(0, 1)))
        native = Beta(alpha, beta, validate_args=False).sample().clamp(1e-6, 1-1e-6)
    rewards = (torch.randn(*shape, 1, device="cuda", generator=generator) if reward is None
               else reward(observations.flatten(0, 1), native).view(*shape, 1))
    fields = {"observations": observations, "raw_observations": observations,
              "raw_next": raw_next,
              "native_actions": native.view(*shape, -1), "behavior_alpha": alpha.view(*shape, -1),
              "behavior_beta": beta.view(*shape, -1), "raw_rewards": rewards,
              "env_ids": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(*shape, -1)}
    return fields, terminations, truncations


def _brute_force_targets(rewards, q, next_values, terminations, truncations, gamma, lam):
    """The definition, one env and one step at a time, in FP64."""
    rewards, q, next_values, terminations, truncations = (
        x.double().cpu() for x in (rewards, q, next_values, terminations, truncations))
    steps, envs = rewards.shape
    targets = torch.zeros(steps, envs, dtype=torch.float64)
    for env in range(envs):
        for t in reversed(range(steps)):
            cut = t == steps-1 or bool(terminations[t, env]) or bool(truncations[t, env])
            trace = 0. if cut else lam*(targets[t+1, env]-q[t+1, env])
            targets[t, env] = rewards[t, env]+gamma*(1-terminations[t, env])*(next_values[t, env]+trace)
    return targets


def _model(order, states=6, action_dim=ACTION, seed=0):
    """Random FP64 Taylor coefficients and two Beta laws per state."""
    generator = torch.Generator().manual_seed(seed)

    def concentrations():
        return 1.2+6*torch.rand(states, action_dim, dtype=torch.float64, generator=generator)

    slope = torch.randn(states, action_dim, dtype=torch.float64, generator=generator)
    hessian = None
    if order == 2:
        hessian = torch.randn(states, action_dim, action_dim, dtype=torch.float64, generator=generator)
        hessian = hessian+hessian.transpose(-1, -2)
    return (concentrations(), concentrations()), (concentrations(), concentrations()), slope, hessian


def test_defaults_match_v26_compute_and_validate_args_rejects_bad_schedules():
    args = candidate.validate_args(candidate.Args())
    assert (args.critic_lambda, args.critic_epochs, args.critic_minibatches, args.critic_lr) == (.9, 16, 64, 3e-4)
    assert (args.batch_size, args.minibatch_size, args.critic_weight_decay) == (16384, 256, 0.)
    assert args.critic_epochs*args.critic_minibatches == 1024 == args.encoder_updates_per_rollout
    assert (args.taylor_order, args.encoder_batch_size, args.actor_kl_target, args.env_id) == (2, 256, .03, "HalfCheetah-v4")
    assert candidate.validate_args(candidate.Args(critic_minibatches=1)).minibatch_size == 16384
    assert candidate.validate_args(candidate.Args(critic_minibatches=7)).minibatch_size == 16384//7
    for bad in (dict(taylor_order=3), dict(taylor_order=0), dict(critic_lambda=1.1), dict(critic_lambda=-.1),
                dict(critic_epochs=0), dict(critic_minibatches=0), dict(critic_minibatches=16385),
                dict(critic_weight_decay=-1.), dict(reward_norm="raw"), dict(encoder_updates_per_rollout=-1)):
        with pytest.raises(ValueError):
            candidate.validate_args(candidate.Args(**bad))
    # v26's lagged machinery is gone, not disabled.
    agent = candidate.Agent(_spaces(STATE, ACTION), candidate.validate_args(candidate.Args(**SMALL)))
    assert {name for name, _ in agent.named_children()} == {"actor", "critic", "encoder", "fixed_encoder", "actor_encoder"}
    assert not any(hasattr(candidate, name) for name in ("LAPBuffer", "lap_huber", "ActorQView"))


@pytest.mark.parametrize("order", [1, 2])
def test_zero_initialized_advantage_head_gives_q_identical_to_v(order):
    args, agent, _, _ = _system(taylor_order=order)
    observations, zs = torch.randn(32, STATE, device="cuda"), torch.randn(32, args.zs_dim, device="cuda")
    noise = 3*torch.randn(32, ACTION, device="cuda")
    q, value = agent.critic(observations, zs, noise)
    slope, hessian = agent.critic.terms(observations, zs)
    torch.testing.assert_close(q, value, rtol=0, atol=0)
    assert value.shape == (32,) and float(value.abs().max()) > 0
    assert not slope.any() and (hessian is None or not hessian.any())


def test_order_one_has_no_curvature_parameters_and_order_two_builds_a_symmetric_h():
    first = candidate.TaylorCritic(STATE, ACTION, 8, 16, order=1).cuda()
    second = candidate.TaylorCritic(STATE, ACTION, 8, 16, order=2).cuda()
    pairs = ACTION*(ACTION+1)//2
    assert first.advantage.head.out_features == ACTION and not hasattr(first, "pair_index")
    assert second.advantage.head.out_features == ACTION+pairs
    assert sum(p.numel() for p in second.parameters())-sum(p.numel() for p in first.parameters()) == pairs*(16+1)
    for critic in (first, second):
        torch.nn.init.normal_(critic.advantage.head.weight)
        torch.nn.init.normal_(critic.advantage.head.bias)
    observations, zs = torch.randn(9, STATE, device="cuda"), torch.randn(9, 8, device="cuda")
    noise = torch.randn(9, ACTION, device="cuda")
    slope, hessian = first.terms(observations, zs)
    assert hessian is None and slope.shape == (9, ACTION)
    q, value = first(observations, zs, noise)
    torch.testing.assert_close(q-value, (slope*noise).sum(-1), rtol=1e-5, atol=1e-6)
    slope, hessian = second.terms(observations, zs)
    raw = second.advantage(observations, zs)
    torch.testing.assert_close(hessian, hessian.transpose(-1, -2), rtol=0, atol=0)
    torch.testing.assert_close(slope, raw[:, :ACTION], rtol=0, atol=0)
    # Each head entry is one unordered pair: the lower triangle in row-major order.
    rows, columns = torch.tril_indices(ACTION, ACTION)
    torch.testing.assert_close(hessian[:, rows, columns], raw[:, ACTION:], rtol=0, atol=0)
    q, value = second(observations, zs, noise)
    expected = (slope*noise).sum(-1)+.5*sum(
        hessian[:, i, j]*(noise[:, i]*noise[:, j]-float(i == j)) for i in range(ACTION) for j in range(ACTION))
    torch.testing.assert_close(q-value, expected, rtol=1e-4, atol=1e-5)


def test_whitened_noise_is_the_env_scale_standardized_action_for_any_affine_range():
    generator = torch.Generator().manual_seed(4)
    alpha = 1+5*torch.rand(50, ACTION, dtype=torch.float64, generator=generator)
    beta = 1+5*torch.rand(50, ACTION, dtype=torch.float64, generator=generator)
    native = Beta(alpha, beta).sample()
    low, high = torch.tensor([-1., -3., .5], dtype=torch.float64), torch.tensor([1., 2., 4.], dtype=torch.float64)
    law = Beta(alpha, beta)
    action, mean, std = low+(high-low)*native, low+(high-low)*law.mean, (high-low)*law.stddev
    torch.testing.assert_close(candidate.whitened_noise(native, alpha, beta), (action-mean)/std, rtol=1e-10, atol=1e-10)
    moments = candidate.beta_moments(alpha, beta)
    torch.testing.assert_close(moments[0], law.mean, rtol=1e-12, atol=0)
    torch.testing.assert_close(moments[1], law.variance, rtol=1e-12, atol=0)


@pytest.mark.parametrize("order", [1, 2])
def test_behavior_expectation_of_q_is_v_and_the_gain_is_the_expectation_under_another_beta(order):
    (alpha_b, beta_b), (alpha, beta), slope, hessian = _model(order)
    mean_b, variance_b = candidate.beta_moments(alpha_b, beta_b)
    std_b, draws = variance_b.sqrt(), 400000
    torch.manual_seed(5)

    def monte_carlo(a, b):
        native = Beta(a, b).sample((draws,))  # (draws, states, dim)
        noise = candidate.whitened_noise(native, alpha_b, beta_b)
        expand = lambda x: None if x is None else x.expand(draws, *x.shape).flatten(0, 1)  # noqa: E731
        advantage = candidate.taylor_advantage(expand(slope), expand(hessian), noise.flatten(0, 1)).view(draws, -1)
        return advantage.mean(0), advantage.std(0)/draws**.5

    estimate, error = monte_carlo(alpha_b, beta_b)
    assert (estimate.abs() < 5*error).all(), (estimate, error)
    behavior_gain = candidate.taylor_gain(alpha_b, beta_b, mean_b, std_b, slope, hessian)
    assert float(behavior_gain.abs().max()) < 1e-12
    gain = candidate.taylor_gain(alpha, beta, mean_b, std_b, slope, hessian)
    estimate, error = monte_carlo(alpha, beta)
    assert ((estimate-gain).abs() < 5*error).all(), (estimate, gain, error)
    assert float(gain.abs().median()) > 50*float(error.max())  # the check has power
    if order == 2:
        # The curvature terms matter, and dropping H recovers the first-order gain g.m.
        linear = candidate.taylor_gain(alpha, beta, mean_b, std_b, slope, None)
        torch.testing.assert_close(linear, (slope*(candidate.beta_moments(alpha, beta)[0]-mean_b)/std_b).sum(-1))
        assert float((gain-linear).abs().median()) > 20*float(error.max())


@pytest.mark.parametrize("order", [1, 2])
def test_gain_gradient_at_the_behavior_law_is_slope_times_dm_plus_half_curvature_times_dv(order):
    (alpha_b, beta_b), _, slope, hessian = _model(order, seed=2)
    mean_b, variance_b = candidate.beta_moments(alpha_b, beta_b)
    alpha, beta = alpha_b.clone().requires_grad_(), beta_b.clone().requires_grad_()
    gain = candidate.taylor_gain(alpha, beta, mean_b, variance_b.sqrt(), slope, hessian).mean()
    d_alpha, d_beta = torch.autograd.grad(gain, (alpha, beta))
    total = alpha_b+beta_b
    # dm = d(mean)/sigma_b and dv = d(var)/var_b; the m'Hm term is second order at m = 0.
    dm_alpha, dm_beta = beta_b/total.square()/variance_b.sqrt(), -alpha_b/total.square()/variance_b.sqrt()
    dv_alpha, dv_beta = 1/alpha_b-2/total-1/(total+1), 1/beta_b-2/total-1/(total+1)
    diagonal = 0 if hessian is None else hessian.diagonal(dim1=-2, dim2=-1)
    states = alpha_b.shape[0]
    torch.testing.assert_close(d_alpha, (slope*dm_alpha+.5*diagonal*dv_alpha)/states, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(d_beta, (slope*dm_beta+.5*diagonal*dv_beta)/states, rtol=1e-10, atol=1e-12)
    # Through the actor: the captured gradient is that same linear form pulled back to the weights.
    args, agent, _, actor = _system(taylor_order=order)
    _perturb(agent.actor, .2)
    rows = args.batch_size
    observations = torch.randn(rows, STATE, device="cuda")
    with torch.no_grad():
        old_alpha, old_beta = (x.clone() for x in agent.policy(observations))
        native = Beta(old_alpha, old_beta).sample().clamp(1e-6, 1-1e-6)
        logprobs = (Beta(old_alpha, old_beta).log_prob(native)-agent.log_action_scale).sum(-1)
    slope = torch.randn(rows, ACTION, device="cuda")
    hessian = torch.randn(rows, ACTION, ACTION, device="cuda") if order == 2 else None
    hessian = None if hessian is None else hessian+hessian.transpose(-1, -2)
    actor.load_rollout(observations, native, logprobs, old_alpha, old_beta, slope, hessian)
    loss, metrics = actor.objective()
    assert abs(float(loss)) < 1e-9 and loss.dtype == torch.float64  # J(behavior) = 0
    gradient = candidate.flat_actor(torch.autograd.grad(-loss, actor.parameters))
    a, b = old_alpha.double(), old_beta.double()
    total, (_, variance) = a+b, candidate.beta_moments(a, b)
    diagonal = 0 if hessian is None else hessian.double().diagonal(dim1=-2, dim2=-1)
    weight_alpha = slope.double()*b/total.square()/variance.sqrt()+.5*diagonal*(1/a-2/total-1/(total+1))
    weight_beta = -slope.double()*a/total.square()/variance.sqrt()+.5*diagonal*(1/b-2/total-1/(total+1))
    live_alpha, live_beta = agent.policy(observations)
    surrogate = (weight_alpha*live_alpha.double()+weight_beta*live_beta.double()).sum()/rows
    expected = candidate.flat_actor(torch.autograd.grad(surrogate, actor.parameters))
    torch.testing.assert_close(gradient, expected, rtol=1e-4, atol=1e-7)
    assert float(expected.norm()) > 1e-3 and metrics.shape == (4,)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("lam", [0., .5, .9, 1.])
def test_q_lambda_targets_match_the_definition_through_every_cut(compiled, lam):
    gae_fn = candidate.make_gae_fn(SimpleNamespace(compile=compiled))
    generator = torch.Generator(device="cuda").manual_seed(7)
    shape, gamma = (71, 5), .97  # not a multiple of the kernel's 32-step tile
    rewards, q, next_values = (torch.randn(shape, device="cuda", generator=generator) for _ in range(3))
    terminations = (torch.rand(shape, device="cuda", generator=generator) < .08).float()
    truncations = (torch.rand(shape, device="cuda", generator=generator) < .08).float()*(1-terminations)
    terminations[-1], truncations[-1] = 0., 0.
    terminations[-1, 0], truncations[-1, 1] = 1., 1.
    assert terminations.sum() > 5 and truncations.sum() > 5
    targets, residuals = candidate.q_lambda_targets(gae_fn, rewards, q, next_values, terminations, truncations, gamma, lam)
    expected = _brute_force_targets(rewards, q, next_values, terminations, truncations, gamma, lam)
    torch.testing.assert_close(targets.double().cpu(), expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(residuals, targets-q, rtol=1e-5, atol=1e-5)
    one_step = rewards+gamma*(1-terminations)*next_values
    cut = torch.maximum(terminations, truncations).bool()
    cut[-1] = True
    # Every cut row is the one-step target; a termination drops the bootstrap as well.
    torch.testing.assert_close(targets[cut], one_step[cut], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(targets[terminations.bool()], rewards[terminations.bool()], rtol=1e-5, atol=1e-5)
    if lam == 0:
        torch.testing.assert_close(targets, one_step, rtol=1e-5, atol=1e-5)
    else:
        assert float((targets-one_step)[~cut].abs().mean()) > .1


def test_lambda_trace_subtracts_future_action_noise_exactly_when_the_critic_is_right():
    # A deterministic chain with a correct V and a correct slope: every G_{t+1} - Q_{t+1}
    # vanishes, so the target is the one-step target for any lambda, with no return variance.
    gae_fn = candidate.make_gae_fn(SimpleNamespace(compile=False))
    generator = torch.Generator(device="cuda").manual_seed(8)
    shape, gamma = (40, 3), .9
    values = torch.randn(shape[0]+1, shape[1], device="cuda", generator=generator)
    luck = torch.randn(shape, device="cuda", generator=generator)  # the action's effect: g.d
    rewards = values[:-1]+luck-gamma*values[1:]
    q, zeros = values[:-1]+luck, torch.zeros(shape, device="cuda")
    for lam in (0., .9, 1.):
        targets, residuals = candidate.q_lambda_targets(gae_fn, rewards, q, values[1:], zeros, zeros, gamma, lam)
        torch.testing.assert_close(targets, q, rtol=1e-5, atol=1e-5)
        assert float(residuals.abs().max()) < 1e-5
    # TD(lambda) without the control variate would carry the future luck: a value-only critic does.
    targets, _ = candidate.q_lambda_targets(gae_fn, rewards, values[:-1], values[1:], zeros, zeros, gamma, 1.)
    assert float((targets-q).abs().mean()) > .3


def test_raw_transition_observations_restore_the_final_observation_of_finished_envs():
    raw_next = np.arange(12, dtype=np.float32).reshape(4, 3)
    none = np.zeros(4, dtype=bool)
    assert candidate.raw_transition_observations(raw_next, none, none, {}) is raw_next
    terminated, truncated = np.array([0, 1, 0, 0], bool), np.array([0, 0, 0, 1], bool)
    finals = np.empty(4, dtype=object)
    finals[1], finals[3] = np.full(3, -1., np.float32), np.full(3, -2., np.float32)
    infos = {"final_observation": finals, "_final_observation": np.array([0, 1, 0, 1], bool)}
    transition = candidate.raw_transition_observations(raw_next, terminated, truncated, infos)
    np.testing.assert_array_equal(transition[[0, 2]], raw_next[[0, 2]])
    np.testing.assert_array_equal(transition[1], finals[1])
    np.testing.assert_array_equal(transition[3], finals[3])
    with pytest.raises(RuntimeError):
        candidate.raw_transition_observations(raw_next, terminated, truncated, {})


@pytest.mark.parametrize("order", [1, 2])
def test_trainer_stages_the_rollout_and_computes_live_targets_from_final_observation_values(order):
    args, agent, trainer, _ = _system(taylor_order=order, critic_lambda=.8)
    _perturb(agent.actor, .3)
    _perturb(agent.encoder, .05)
    for p in agent.critic.advantage.head.parameters():
        torch.nn.init.normal_(p, std=.3)
    fields, terminations, truncations = _rollout(args, agent)
    fields["raw_rewards"][0, 0] = 1e4  # exercises the clip
    obs_norm, rew_norm = _normalizers(args.num_envs, STATE)
    obs_norm.means[0], obs_norm.means[1], obs_norm.variances[:] = .3, -.2, 4.
    rew_norm.variances[:] = [4., 9.]
    trainer.set_normalizers(obs_norm, rew_norm)
    before = [p.clone() for p in agent.fixed_encoder.parameters()]
    trainer.load_rollout(fields, terminations, truncations)
    # The fixed encoder is the learning encoder at load time, once per rollout.
    assert trainer.encoder_version == 1
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.fixed_encoder.parameters()))
    for fixed, live in zip(agent.fixed_encoder.parameters(), agent.encoder.parameters()):
        torch.testing.assert_close(fixed, live, rtol=0, atol=0)
    flat = lambda name: fields[name].flatten(0, 1)  # noqa: E731
    means = torch.tensor([.3, -.2], device="cuda").view(1, 2, 1)  # each row uses its own env's statistics
    observations = ((fields["raw_observations"]-means)/2).clamp(-10, 10).flatten(0, 1)
    next_observations = ((fields["raw_next"]-means)/2).clamp(-10, 10).flatten(0, 1)
    torch.testing.assert_close(trainer.observations, observations, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(trainer.next_observations, next_observations, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(trainer.actions, 2*flat("native_actions")-1, rtol=0, atol=0)
    law = Beta(flat("behavior_alpha").double(), flat("behavior_beta").double())
    noise = (flat("native_actions").double()-law.mean)/law.stddev
    torch.testing.assert_close(trainer.noise.double(), noise, rtol=1e-4, atol=1e-5)
    scales = torch.tensor([2., 3.], device="cuda")
    rewards = (fields["raw_rewards"].squeeze(-1)/scales).clamp(-10, 10)
    torch.testing.assert_close(trainer.rewards, rewards, rtol=1e-6, atol=1e-6)
    assert float(trainer.rewards[0, 0]) == 10. and float(trainer.reward_clip_fraction) == pytest.approx(1/args.batch_size)
    with torch.no_grad():
        zs, next_zs = agent.fixed_encoder.zs(observations), agent.fixed_encoder.zs(next_observations)
        torch.testing.assert_close(trainer.zs, zs, rtol=1e-6, atol=1e-6)

        def reference():
            q, value = agent.critic(observations, zs, trainer.noise)
            next_value = agent.critic.state_value(next_observations, next_zs)
            shape = (args.num_steps, args.num_envs)
            return q, value, _brute_force_targets(rewards, q.view(shape), next_value.view(shape),
                                                  terminations, truncations, args.gamma, .8).flatten()

        q, value, slope, hessian = trainer.refresh_targets()
        expected_q, expected_value, expected = reference()
        torch.testing.assert_close(q, expected_q, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(value, expected_value, rtol=1e-5, atol=1e-6)
        assert float((q-value).abs().mean()) > .05 and (hessian is None) == (order == 1)
        torch.testing.assert_close(trainer.targets.double().cpu(), expected, rtol=1e-5, atol=1e-5)
        # Live: a critic change moves the next refresh, with no lagged copy in between.
        stale = trainer.targets.clone()
        _perturb(agent.critic, .1)
        trainer.refresh_targets()
        torch.testing.assert_close(trainer.targets.double().cpu(), reference()[2], rtol=1e-5, atol=1e-5)
        assert float((trainer.targets-stale).abs().mean()) > 1e-3


@pytest.mark.parametrize("minibatches", [1, 3, 16])
def test_critic_epochs_sample_without_replacement_for_any_minibatch_count(minibatches):
    args, agent, trainer, _ = _system(critic_minibatches=minibatches, critic_weight_decay=.05)
    rows = args.batch_size//minibatches
    assert args.minibatch_size == rows and trainer.cursor.numel() == rows
    groups = trainer.critic_optimizer.param_groups
    assert [group["weight_decay"] for group in groups] == [.05, 0.]
    assert all(p.ndim == 2 for p in groups[0]["params"]) and all(p.ndim == 1 for p in groups[1]["params"])
    assert len(groups[0]["params"]) == len(groups[1]["params"]) == 8
    fields, terminations, truncations = _rollout(args, agent)
    trainer.set_normalizers(*_normalizers(args.num_envs, STATE))
    trainer.load_rollout(fields, terminations, truncations)
    trainer.refresh_targets()
    # Eager steps: one epoch's windows partition the permutation.
    trainer.permutation.copy_(torch.randperm(args.batch_size, device="cuda"))
    trainer.cursor.copy_(trainer.window)
    seen, before = [], [p.detach().clone() for p in trainer.critic_parameters]
    for _ in range(minibatches):
        seen.append(trainer.permutation.index_select(0, trainer.cursor).clone())
        trainer._critic_step()
    seen = torch.cat(seen)
    assert seen.numel() == rows*minibatches == seen.unique().numel()
    assert int(trainer.cursor.max()) < args.batch_size
    # The zero head passes no gradient to the advantage trunk on the first step; everything else moves.
    moved = {name for (name, p), saved in zip(agent.critic.named_parameters(), before) if not torch.equal(p, saved)}
    assert moved >= {name for name, _ in agent.critic.named_parameters()
                     if name.startswith("value.") or name.startswith("advantage.head.")}
    assert torch.isfinite(trainer.step_metrics).all() and float(trainer.step_metrics[1]) > 0
    # Captured epochs: exact step counts, with targets refreshed each epoch.
    metrics = dict(zip(trainer.metric_names, trainer.fit_critic().tolist()))
    encoder_metrics = trainer.fit_encoder()
    assert trainer.updates == args.critic_epochs*minibatches and trainer.encoder_updates == 5
    assert all(int(trainer.critic_optimizer.state[p]["step"]) == minibatches+trainer.updates
               for p in trainer.critic_parameters)
    assert all(int(trainer.encoder_optimizer.state[p]["step"]) == 5 for p in trainer.encoder_parameters)
    assert all(np.isfinite(value) for value in metrics.values()), metrics
    assert torch.isfinite(encoder_metrics).all() and metrics["target_shift_rms"] > 0
    # fit_encoder moved the learning encoder only: the critic's features stay fixed for the phase.
    assert any(not torch.equal(a, b) for a, b in zip(agent.encoder.parameters(), agent.fixed_encoder.parameters()))
    with torch.no_grad():
        torch.testing.assert_close(trainer.zs, agent.fixed_encoder.zs(trainer.observations), rtol=1e-6, atol=1e-6)


def test_planted_coefficients_are_a_well_conditioned_least_squares_problem():
    # Constant planted (V, g, H) under state-varying Beta noise. The model is linear in its
    # coefficients, so the Gram matrix of its features is the whole conditioning story.
    torch.manual_seed(3)
    rows, pairs = 40000, ACTION*(ACTION+1)//2
    critic = candidate.TaylorCritic(STATE, ACTION, 8, 16, order=2)
    alpha = 2+4*torch.rand(rows, ACTION, dtype=torch.float64)
    beta = 2+4*torch.rand(rows, ACTION, dtype=torch.float64)
    noise = candidate.whitened_noise(Beta(alpha, beta).sample(), alpha, beta)

    def model(coefficients):
        head = coefficients[1:].expand(rows, -1)
        hessian = head[:, ACTION:].index_select(1, critic.pair_index).view(rows, ACTION, ACTION)
        return coefficients[0]+candidate.taylor_advantage(head[:, :ACTION], hessian, noise)

    # Linear in the coefficients: each feature column is the model at one basis vector.
    features = torch.stack([model(basis) for basis in torch.eye(1+ACTION+pairs, dtype=torch.float64)], 1)
    gram = features.T@features/rows
    eigenvalues = torch.linalg.eigvalsh(gram)
    condition = float(eigenvalues[-1]/eigenvalues[0])
    # Level, slope and curvature blocks are nearly uncorrelated: 1 and d exactly, d and dd'-I up to skew.
    correlation = gram/gram.diagonal().sqrt().outer(gram.diagonal().sqrt())
    assert float(correlation[0, 1:].abs().max()) < .03, correlation[0]
    assert float(correlation[1:1+ACTION, 1+ACTION:].abs().max()) < .5, correlation
    assert condition < 12, eigenvalues
    planted = torch.randn(1+ACTION+pairs, dtype=torch.float64)
    targets = model(planted)
    exact = torch.linalg.lstsq(features, targets).solution
    torch.testing.assert_close(exact, planted, rtol=1e-8, atol=1e-8)
    # Plain gradient descent from the zero init (Q = V = 0) recovers all three in a few dozen steps.
    estimate, errors = torch.zeros_like(planted), {}
    for step in range(1, 41):
        estimate = estimate-(features.T@(features@estimate-targets)/rows)/eigenvalues[-1]
        errors[step] = float((estimate-planted).norm()/planted.norm())
    assert errors[10] < .3 and errors[40] < .02, (condition, errors)


def _stage(args, agent, trainer, **rollout):
    fields, terminations, truncations = _rollout(args, agent, **rollout)
    trainer.set_normalizers(*_normalizers(args.num_envs, agent.state_dim))
    trainer.load_rollout(fields, terminations, truncations)
    flat = lambda name: fields[name].flatten(0, 1)  # noqa: E731
    alpha, beta, native = flat("behavior_alpha").clone(), flat("behavior_beta").clone(), flat("native_actions")
    logprobs = (Beta(alpha, beta, validate_args=False).log_prob(native)-agent.log_action_scale).sum(-1)
    return flat("observations"), native, logprobs, alpha, beta


@pytest.mark.parametrize("order", [1, 2])
def test_actor_step_ascends_a_planted_slope_inside_the_kl_budget_and_rejects_a_flat_model(order):
    args, agent, trainer, actor = _system(taylor_order=order, num_steps=64)
    _perturb(agent.actor, .2)
    observations, native, logprobs, alpha, beta = _stage(args, agent, trainer)
    rows = args.batch_size
    slope = torch.zeros(rows, ACTION, device="cuda")
    slope[:, 0], slope[:, 2] = 1., -2.
    hessian = None if order == 1 else -.3*torch.eye(ACTION, device="cuda").expand(rows, -1, -1).contiguous()
    before = [p.detach().clone() for p in actor.parameters]
    assert actor.train_rollout(observations, native, logprobs, alpha, beta, slope, hessian,
                               encoder_version=trainer.encoder_version) == 1
    report, limit = actor.last_report, args.actor_kl_target-args.actor_kl_margin
    assert report["accepted"] and 0 < report["joint_kl"] <= limit and report["budget_utilization"] > .5
    with torch.no_grad():
        new_alpha, new_beta = agent.policy(observations)
        shift = candidate.beta_moments(new_alpha, new_beta)[0]-candidate.beta_moments(alpha, beta)[0]
        mean_b, variance_b = candidate.beta_moments(alpha.double(), beta.double())
        gain = candidate.taylor_gain(new_alpha.double(), new_beta.double(), mean_b, variance_b.sqrt(),
                                     slope.double(), None if hessian is None else hessian.double()).mean()
    assert float(shift[:, 0].mean()) > 0 > float(shift[:, 2].mean())
    assert report["predicted_gain"] == pytest.approx(float(gain), rel=1e-6) and report["predicted_gain"] > 0
    assert report["raw_gradient_norm"] > 0 and torch.isfinite(actor.metrics_history).all()
    assert any(not torch.equal(a, b) for a, b in zip(before, actor.parameters))
    # A flat model has no ascent direction: nothing is accepted and the actor is untouched.
    before = [p.detach().clone() for p in actor.parameters]
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(observations))
    assert actor.train_rollout(observations, native, logprobs, alpha, beta, torch.zeros_like(slope),
                               None if hessian is None else torch.zeros_like(hessian),
                               encoder_version=trainer.encoder_version) == 0
    assert actor.last_report["predicted_gain"] == 0 and actor.last_report["joint_kl"] <= limit
    for saved, parameter in zip(before, actor.parameters):
        torch.testing.assert_close(saved, parameter, rtol=0, atol=0)


def test_actor_retries_from_the_old_zs_snapshot_when_a_budget_eating_switch_costs_gain():
    args, agent, trainer, actor = _system(taylor_order=1, num_steps=64)
    _perturb(agent.actor, .2)
    with torch.no_grad():  # make zs matter to the policy
        agent.actor[2].weight[:, 64:].normal_(std=.3)
    observations, native, logprobs, alpha, beta = _stage(args, agent, trainer)
    limit = args.actor_kl_target-args.actor_kl_margin
    snapshot = [p.detach().clone() for p in agent.actor_encoder.parameters()]
    generator = torch.Generator(device="cuda").manual_seed(21)
    noise = [torch.randn(p.shape, device="cuda", generator=generator) for p in snapshot]

    def switched_law(scale):
        with torch.no_grad():
            for parameter, saved, delta in zip(agent.fixed_encoder.parameters(), snapshot, noise):
                parameter.copy_(saved+scale*delta)
            return agent.policy(observations, agent.fixed_encoder.zs(observations))

    def calibrate(behavior, fraction):
        """Leave the fixed encoder perturbed so the switch alone costs `fraction` of the KL budget."""
        cost = lambda scale: float(candidate.exact_beta_kl(*behavior, *switched_law(scale)))  # noqa: E731
        low, high = 0., 1e-3
        while cost(high) < fraction*limit:
            high *= 2
        for _ in range(80):
            middle = (low+high)/2
            low, high = (middle, high) if cost(middle) < fraction*limit else (low, middle)
        return cost(low), switched_law(low)

    # A switch that leaves ~1e-4 of the budget, and a slope against its mean shift: J(switch) < 0
    # and no step that fits the remaining budget can make it up.
    expected_kl, (new_alpha, new_beta) = calibrate((alpha, beta), 1-1e-4)
    assert (1-1e-3)*limit < expected_kl < limit
    shift = candidate.beta_moments(new_alpha, new_beta)[0]-candidate.beta_moments(alpha, beta)[0]
    slope = -shift/shift.abs().mean()
    assert actor.train_rollout(observations, native, logprobs, alpha, beta, slope, None, encoder_version=3) == 1
    report, zs = actor.last_report, actor.zs_report
    phases = [attempt["phase"] for attempt in report["attempts"]]
    assert phases.count("switch_only") == 1 and phases.index("switch_only") < len(phases)-1
    rejected = report["attempts"][phases.index("switch_only")]
    assert rejected["gain"] < 0 and rejected["joint_kl"] == pytest.approx(expected_kl, rel=1e-9)
    first_search = report["attempts"][:phases.index("switch_only")]
    assert "gain" in phases[:len(first_search)]
    assert all(attempt["gain"] < 0 for attempt in first_search if attempt["phase"] == "gain")
    assert (zs["zs_switch_feasible"], zs["zs_switch_accepted"], zs["zs_switch_retried_without"]) == (1, 0, 1)
    assert zs["zs_snapshot_lag"] == 3 and actor.snapshot_version == 0
    for saved, parameter in zip(snapshot, agent.actor_encoder.parameters()):
        torch.testing.assert_close(saved, parameter, rtol=0, atol=0)
    assert report["predicted_gain"] > 0 and report["joint_kl"] <= limit and report["budget_utilization"] > .5
    # A cheaper switch with the slope along its shift is kept, as in v26, and the step adds to it.
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(observations))
    expected_kl, (new_alpha, new_beta) = calibrate((alpha, beta), .5)
    shift = candidate.beta_moments(new_alpha, new_beta)[0]-candidate.beta_moments(alpha, beta)[0]
    assert actor.train_rollout(observations, native, logprobs, alpha, beta, shift/shift.abs().mean(), None,
                               encoder_version=4) == 1
    assert actor.zs_report["zs_switch_accepted"] == 1 and actor.zs_report["zs_switch_retried_without"] == 0
    assert actor.zs_report["zs_switch_kl"] == pytest.approx(expected_kl, rel=1e-9)
    assert actor.snapshot_version == 4 and actor.zs_report["zs_snapshot_lag"] == 0
    for mine, fixed in zip(agent.actor_encoder.parameters(), agent.fixed_encoder.parameters()):
        torch.testing.assert_close(mine, fixed, rtol=0, atol=0)
    assert expected_kl < actor.last_report["joint_kl"] <= limit and actor.last_report["predicted_gain"] > 0


ARMS = {"heavy": dict(), "light_order1_lam0": dict(critic_epochs=10, critic_minibatches=1, critic_lr=2.4e-3,
                                                   critic_lambda=0., taylor_order=1)}


@pytest.mark.parametrize("arm", ARMS)
def test_production_shape_lifecycle_learns_the_planted_slope_and_stays_inside_its_contracts(arm, tmp_path):
    args = candidate.validate_args(candidate.Args(**ARMS[arm]))
    assert args.compile and args.batch_size == 16384
    state_dim, action_dim = 17, 6
    agent = candidate.Agent(_spaces(state_dim, action_dim), args).cuda()
    device = torch.device("cuda")
    critic = candidate.CriticTrainer(agent, args, device)
    actor = candidate.ActorTrainer(agent, args, device)
    obs_norm, rew_norm = _normalizers(args.num_envs, state_dim, reward_variance=4.)
    generator = torch.Generator(device="cuda").manual_seed(48)
    level = torch.randn(state_dim, device="cuda", generator=generator)
    effect = torch.randn(action_dim, device="cuda", generator=generator)

    # Deterministic transitions, as in MuJoCo: a slow rotation of the state.
    skew = torch.randn(state_dim, state_dim, device="cuda", generator=generator)
    dynamics = torch.linalg.matrix_exp(.05*(skew-skew.T))

    def reward(observations, native):
        # A state level plus an action effect: the action slope is effect*sigma_b in whitened units.
        return 2*torch.tanh(observations@level)+3*(native-.5)@effect

    steps, limit = args.critic_epochs*args.critic_minibatches, args.actor_kl_target-args.actor_kl_margin
    history = []
    for rollout in range(3):
        fields, terminations, truncations = _rollout(args, agent, seed=50+rollout, termination_rate=.01,
                                                     truncation_rate=.01, reward=reward, dynamics=dynamics)
        flat = lambda name: fields[name].flatten(0, 1)  # noqa: E731
        alpha, beta, native = flat("behavior_alpha").clone(), flat("behavior_beta").clone(), flat("native_actions")
        logprobs = (Beta(alpha, beta, validate_args=False).log_prob(native)-agent.log_action_scale).sum(-1)
        critic.set_normalizers(obs_norm, rew_norm)
        encoder_before = [p.detach().clone() for p in agent.encoder.parameters()]
        critic.load_rollout(fields, terminations, truncations)
        metrics = dict(zip(critic.metric_names, critic.fit_critic().tolist()))
        encoder_metrics = critic.fit_encoder()
        assert all(np.isfinite(value) for value in metrics.values()), metrics
        assert torch.isfinite(encoder_metrics).all()
        assert (critic.updates, critic.encoder_updates, critic.encoder_version) == (
            (rollout+1)*steps, (rollout+1)*1024, rollout+1)
        assert all(int(critic.critic_optimizer.state[p]["step"]) == (rollout+1)*steps for p in critic.critic_parameters)
        assert all(int(critic.encoder_optimizer.state[p]["step"]) == (rollout+1)*1024 for p in critic.encoder_parameters)
        for fixed, saved in zip(agent.fixed_encoder.parameters(), encoder_before):
            torch.testing.assert_close(fixed, saved, rtol=0, atol=0)
        # Bootstrapped targets grow as value propagates, so the loss need not fall; the fit must improve.
        assert metrics["target_explained_variance"] > .5, str(metrics)
        assert (metrics["h_diag_rms"] > 0) == (args.taylor_order == 2)
        with torch.no_grad():
            torch.testing.assert_close(critic.slope, critic.agent.critic.terms(critic.observations, critic.zs)[0],
                                       rtol=1e-4, atol=1e-5)
            # The fitted slope against the planted one, in normalized reward units (scale 2).
            planted = 3*effect*candidate.beta_moments(alpha, beta)[1].sqrt()/2
            cosine = float(torch.nn.functional.cosine_similarity(critic.slope.flatten(), planted.flatten(), dim=0))
            ratio = float((critic.slope*planted).sum()/planted.square().sum())
        history.append((round(cosine, 3), round(ratio, 3), {k: round(v, 3) for k, v in metrics.items()}))
        accepted = actor.train_rollout(flat("observations"), native, logprobs, alpha, beta, critic.slope,
                                       critic.hessian, encoder_version=critic.encoder_version)
        torch.cuda.synchronize()
        report, zs = actor.last_report, actor.zs_report
        assert np.isfinite(zs["zs_switch_kl"]) and report["joint_kl"] <= limit
        assert report["accepted"] == accepted and (not accepted or report["predicted_gain"] > 0)
        assert np.isfinite(report["raw_gradient_norm"]) and report["raw_gradient_norm"] > 0
        assert torch.isfinite(actor.metrics_history).all()
        assert all(torch.isfinite(p).all() for p in agent.parameters())
        if zs["zs_switch_accepted"]:
            assert zs["zs_snapshot_lag"] == 0
            for mine, fixed in zip(agent.actor_encoder.parameters(), agent.fixed_encoder.parameters()):
                torch.testing.assert_close(mine, fixed, rtol=0, atol=0)
    print("HISTORY", arm, history)
    # The first fit, from Q = V, resolves the planted action slope's direction; the heavy arm also its scale.
    first_cosine, first_ratio, _ = history[0]
    assert first_cosine > (.9 if arm == "heavy" else .3), str(history)
    if arm == "heavy":
        assert .7 < first_ratio < 1.3, str(history)
    assert cosine > .3, str(history)
    assert accepted and report["budget_utilization"] > .5, report
    payload = candidate.checkpoint_payload(agent, critic, actor, args, obs_norm, rew_norm, 49152, 3)
    candidate.save_checkpoint(tmp_path, payload, "final")
    loaded = torch.load(tmp_path/"checkpoint.pt", weights_only=False)
    assert (tmp_path/"checkpoint_49152.pt").exists()
    assert loaded["version"] == 48 and loaded["implementation_sha256"] == candidate.IMPLEMENTATION_SHA256
    assert loaded["critic"]["order"] == args.taylor_order and loaded["critic"]["rows_per_step"] == args.minibatch_size
    assert loaded["counters"] == {"global_step": 49152, "iteration": 3, "critic_updates": 3*steps,
                                  "encoder_updates": 3*1024, "encoder_version": 3}
    assert ("hessian" in loaded["rollout"]) == (args.taylor_order == 2)
    assert all(not value.is_cuda for value in loaded["rollout"].values())
    restored = candidate.Agent(_spaces(state_dim, action_dim), args).cuda()
    restored.load_state_dict(loaded["agent"])
    fresh = candidate.CriticTrainer(restored, args, device)
    fresh.critic_optimizer.load_state_dict(loaded["optimizers"]["critic"])
    fresh.encoder_optimizer.load_state_dict(loaded["optimizers"]["encoder"])
    assert all(int(fresh.critic_optimizer.state[p]["step"]) == 3*steps for p in fresh.critic_parameters)
    assert all(float(group["lr"]) == pytest.approx(args.critic_lr) for group in fresh.critic_optimizer.param_groups)
