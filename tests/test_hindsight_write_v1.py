"""Hindsight-write math: zero-mean judges, held-out folds, write size, windows."""
import numpy as np
import pytest
import torch

import cleanrl.ppo_continuous_action_hindsight_write_v1 as HW

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
D = dict(device="cuda", dtype=torch.double)
OBS, ACT = 5, 2


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(1)


def make_learner(**overrides):
    args = HW.Args(num_envs=8, num_steps=64, credit_horizon=12, hidden=16, compile=False, **overrides)
    return HW.Learner(args, OBS, ACT, **D)


def make_rollout(learner, cuts=()):
    t, n = learner.args.num_steps, learner.args.num_envs
    obs = torch.randn(t, n, OBS, **D)
    _, z = HW.forward(learner.weights(), HW.with_bias(obs))
    mean, log_sigma = HW.moments(z)
    u = mean + log_sigma.exp() * torch.randn_like(mean)
    truncated = torch.zeros(t, n, **D)
    for step, env in cuts:
        truncated[step, env] = 1
    return HW.Rollout(obs, u, u.sum(-1) + obs[..., 0] + torch.randn(t, n, **D), torch.zeros(t, n, **D), truncated)


def warmed(**overrides):
    learner = make_learner(**overrides)
    assert learner.update(make_rollout(learner)) == {}
    for _ in range(3):
        learner.update(make_rollout(learner))
    return learner


def test_initial_sigma_and_gates():
    learner = make_learner()
    _, z = HW.forward(learner.weights(), torch.zeros(1, OBS + 1, **D))
    torch.testing.assert_close(HW.moments(z)[1].exp(), torch.full((1, ACT), 0.5, **D))
    assert (HW.gates([torch.randn(3, 17, **D)], learner.gate) == 1).all()


def test_rho_has_zero_mean_under_the_acting_policy():
    z, later = torch.randn(2, 4, 2 * ACT, **D)
    mean, log_sigma = HW.moments(z)
    u = mean + log_sigma.exp() * torch.randn(2_000_000, 4, ACT, **D)
    _, rho = HW.hindsight(z, HW.log_prob(z, u), later, u)
    error = rho.std(0) / len(u) ** 0.5
    assert (rho.mean(0).abs() < 4.5 * error).all()
    # Without the KL the opinion is biased by many standard errors.
    ratio = HW.log_prob(later, u) - HW.log_prob(z, u)
    assert (ratio.mean(0).abs() > 50 * error).all()


def test_rho_is_the_advantage_of_an_exponentially_improved_self():
    # A quadratic: then * exp(A / tau) stays Gaussian, so the identity is exact.
    z, later = torch.randn(2, 1, 2 * ACT, **D)
    (m, ls), (mq, lsq) = HW.moments(z), HW.moments(later)
    tau, u = 0.7, 3 * torch.randn(100, ACT, **D)
    curve, slope = 0.5 * ((-2 * ls).exp() - (-2 * lsq).exp()), mq * (-2 * lsq).exp() - m * (-2 * ls).exp()
    q = tau * (curve * u.square() + slope * u).sum(-1)
    value = tau * (curve * (m.square() + (2 * ls).exp()) + slope * m).sum(-1)
    _, rho = HW.hindsight(z, HW.log_prob(z, u), later, u)
    torch.testing.assert_close(tau * rho, q - value)


def test_manual_backward_matches_autograd():
    learner = make_learner()
    x, u = HW.with_bias(torch.randn(7, OBS, **D)), torch.randn(7, ACT, **D)
    target = torch.randn(7, 2 * ACT, **D)
    weights = [(w + 0.1 * torch.randn_like(w)).requires_grad_() for w in learner.weights()]
    inputs, z = HW.forward(weights, x)
    for loss, out in ((HW.log_prob(z, u).sum(), HW.score(z, u)), (-HW.kl(z, target).sum(), HW.kl_descent(z, target))):
        exact = torch.autograd.grad(loss, weights, retain_graph=True)
        for e, h, g in zip(HW.backward(weights, inputs, out), inputs, exact):
            torch.testing.assert_close(e.mT @ h, g)


@pytest.mark.parametrize("precond", ["kfac", "none"])
@pytest.mark.parametrize("budget", [1e-3, 1e6])  # KL scale active and inactive
def test_writer_gradient_matches_finite_differences(precond, budget):
    learner = warmed(precond=precond)
    learner.judge = HW.partial(HW.judge, budget=budget, kfac=precond == "kfac")
    with torch.no_grad():
        learner.gate.normal_(0, 0.2)
        learner.log_rate.normal_(0, 0.3)
        # Keep unscaled writes small enough for a well-conditioned difference.
        learner.log_rate.sub_(4.0 if budget > 1 else 0.0)
    p = learner.prepare(make_rollout(learner))
    c = p["residual"] / learner.credit_var.sqrt()

    def objective():
        ratio, *_, scale = learner.fork(p, "crossfit", learner.gate, learner.log_rate)
        assert (scale == 1).all() if budget > 1 else (scale < 1).all()
        return learner.gain(ratio, c, p["valid"])

    exact = torch.autograd.grad(objective(), (learner.gate, learner.log_rate))
    for parameter, gradient in zip((learner.gate, learner.log_rate), exact):
        direction = torch.randn_like(parameter)
        values = []
        with torch.no_grad():
            for step in (1e-5, -1e-5):
                parameter.add_(step * direction)
                values.append(objective())
                parameter.sub_(step * direction)
        torch.testing.assert_close((values[0] - values[1]) / 2e-5, (gradient * direction).sum(), rtol=1e-5, atol=1e-10)


def test_write_size_is_the_kl_budget():
    learner = warmed()
    gradients = [torch.randn(3, *w.shape, **D) for w in learner.weights()]
    rate = torch.randn(3, **D)

    def size(delta):
        return sum((d * (b @ d @ c)).sum((1, 2)) for d, b, c in zip(delta, learner.metric.out, learner.metric.inp)) / 2

    delta, scale = HW.write(gradients, learner.metric, rate, 0.01, True)
    assert (scale < 1).all()
    torch.testing.assert_close(size(delta), torch.full((3,), 0.01, **D))
    small, scale = HW.write([1e-6 * g for g in gradients], learner.metric, rate, 0.01, True)
    assert (scale == 1).all() and (size(small) < 0.01).all()
    zero, _ = HW.write([0 * g for g in gradients], learner.metric, rate, 0.01, True)
    assert all((d == 0).all() for d in zero)


def test_factors_predict_policy_kl_for_the_output_layer():
    # One layer, constant input: the Kronecker Fisher is exact to second order.
    z = torch.randn(1, 2 * ACT, **D)
    mean, log_sigma = HW.moments(z)
    u = mean + log_sigma.exp() * torch.randn(2_000_000, ACT, **D)
    e = HW.score(z.expand(len(u), -1), u)
    step = 1e-3 * torch.randn_like(z)
    predicted = 0.5 * (step @ (e.mT @ e / len(e)) @ step.mT).squeeze()
    torch.testing.assert_close(predicted, HW.kl(z, z + step).squeeze(), rtol=1e-2, atol=0)


def test_windows_and_masks_around_boundaries():
    steps, horizon, gamma = 20, 5, 0.9
    clock = HW.Clock(steps, horizon, gamma, **D)
    terminated, truncated = torch.zeros(2, steps, 3, **D)
    truncated[9, 1] = 1
    terminated[9, 2] = 1
    truncated[11, 2] = 1  # belongs to the next episode of env 2
    valid = clock.bind(terminated, truncated).cpu().numpy()
    x = torch.randn(steps, 3, **D)
    returns, future = clock.sum(clock.returns, x), clock.sum(clock.future, x)
    credit = x[: clock.used] * torch.as_tensor(valid, device="cuda")
    learning = clock.sum(clock.learning, credit)
    done = (terminated + truncated).cpu().numpy()
    episode = np.cumsum(done, 0) - done
    for n in range(3):
        for t in range(clock.used):
            ahead = [k for k in range(t, t + horizon) if episode[k, n] == episode[t, n]]
            total = sum(gamma ** (k - t) * x[k, n].item() for k in ahead)
            assert returns[t, n].item() == pytest.approx(total)
            assert future[t, n].item() == pytest.approx(total - x[t, n].item())
            cut = any(truncated[k, n] for k in ahead if k < t + horizon - 1)
            assert valid[t, n] == (not cut)
            near = [k for k in range(max(0, t - horizon), min(clock.used, t + horizon + 1))
                    if episode[k, n] == episode[t, n]]
            assert learning[t, n].item() == pytest.approx(
                sum(gamma ** max(k - t, 0) * credit[k, n].item() for k in near))
    assert valid[:, 0].all() and not valid[6:10, 1].any() and valid[5, 1] and valid[6:10, 2].all()


def test_history_features_stop_at_resets_and_exclude_the_present():
    rewards, done, past = torch.randn(40, 1, **D), torch.zeros(40, 1, **D), torch.randn(32, 1, **D)
    done[35] = 1
    f = HW.history_features(rewards, done, past, torch.zeros_like(past))[:, 0]
    torch.testing.assert_close(f[0, 1:], torch.stack((past[-1, 0], past.sum())))
    torch.testing.assert_close(f[35, 1:], torch.stack((rewards[34, 0], rewards[3:35].sum())))
    assert (f[36, 1:] == 0).all()
    torch.testing.assert_close(f[38, 1:], torch.stack((rewards[37, 0], rewards[36:38].sum())))


@pytest.mark.parametrize("baseline", ["history", "ridge"])
@pytest.mark.parametrize("fold", range(4))
def test_no_fold_reaches_its_own_judge(fold, baseline):
    learner = warmed(baseline=baseline)
    data = make_rollout(learner, cuts=[(30, 1)])
    past = learner.past
    own = slice(2 * fold, 2 * fold + 2)

    def writes(changed):
        learner.past = past
        *_, delta, _ = learner.fork(learner.prepare(changed), "crossfit", learner.gate, learner.log_rate)
        return delta

    before = writes(data)
    # Replace everything the held-out envs experienced: states, actions, rewards, cuts.
    changed = HW.Rollout(*(x.clone() for x in data))
    for x in changed[:3]:
        x[:, own] = torch.randn_like(x[:, own])
    changed.truncated[20, own] = 1
    for a, b in zip(before, writes(changed)):
        same = (a - b).abs().amax((1, 2)) <= 1e-9 * a.abs().amax((1, 2))
        assert same.tolist() == [j == fold for j in range(4)]


def test_self_judge_does_see_its_fold():
    learner = warmed()
    data = make_rollout(learner)
    past = learner.past
    *_, before, _ = learner.fork(learner.prepare(data), "self", learner.gate, learner.log_rate)
    data.rewards[:, :2] += torch.randn(64, 2, **D)
    learner.past = past
    *_, after, _ = learner.fork(learner.prepare(data), "self", learner.gate, learner.log_rate)
    assert all((a[0] - b[0]).abs().max() > 1e-6 for a, b in zip(before, after))


def test_hindsight_terms_leave_the_expected_gradient_unchanged():
    # Many draws of the action at fixed states with an independent later self.
    learner = make_learner()
    weights, x = learner.weights(), HW.with_bias(torch.randn(4, OBS, **D))
    later = [w + 0.05 * torch.randn_like(w) for w in weights]
    inputs, z = HW.forward(weights, x)
    _, z_later = HW.forward(later, x)
    mean, log_sigma = HW.moments(z)
    u = mean + log_sigma.exp() * torch.randn(1_000_000, 4, ACT, **D)
    _, rho = HW.hindsight(z, HW.log_prob(z, u), z_later, u)
    sample = -rho[..., None] * HW.score(z.expand(len(u), -1, -1), u) - (-HW.kl_descent(z, z_later))
    error = sample.std(0) / len(u) ** 0.5
    assert (sample.mean(0).abs() < 5 * error).all()


def test_only_the_writer_is_trained_and_switches_hold():
    learner = warmed(freeze_psi=True, kappa=0.0, beta_fut=False, beta_own=False)
    assert (learner.gate == 0).all() and (learner.log_rate == 0).all()
    # With hindsight off the write is the plain return gradient.
    data = make_rollout(learner)
    before, metric, var, past = learner.weights(), learner.metric, learner.credit_var, learner.past
    p = learner.prepare(data)
    learner.past = past
    unused = [e[: learner.clock.used * 8] for e in p["errors"]]
    plain = learner.gradients(p, p["residual"] / var.sqrt(), unused, 0.0)
    delta, _ = HW.write([g.mean(0) for g in plain], metric, learner.log_rate, 0.01, True)
    learner.update(data)
    for a, b, d in zip(before, learner.weights(), delta):
        torch.testing.assert_close(b - a, d)
    trained = warmed()
    assert (trained.gate != 0).any() and all(not m.weight.requires_grad for m in trained.actor[::2])


def test_probe_never_changes_the_write():
    a, b = make_learner(), make_learner()
    b.actor.load_state_dict(a.actor.state_dict())
    b.probe = lambda p, c0: {"write/kl": c0.new_zeros(())}
    for _ in range(4):
        data = make_rollout(a)
        a.update(data)
        b.update(data)
    for x, y in zip(a.weights(), b.weights()):
        assert torch.equal(x, y)
