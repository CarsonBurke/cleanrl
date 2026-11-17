import copy
import importlib.util
import math
import time
from pathlib import Path

import pytest
import torch

from cleanrl.shared.linear_scan import reverse_linear_scan_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
SCRIPT = Path(__file__).resolve().parents[1] / "cleanrl/meta_target/ppo_continuous_action_meta_target_v11.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("meta_target_v11", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_reverse_scan_matches_reference_values_and_gradients(module):
    generator = torch.Generator(device="cuda").manual_seed(0)
    inputs = torch.randn(70, 5, device="cuda", generator=generator)
    coefficients = torch.rand(70, 5, device="cuda", generator=generator)
    coefficients[17, 2] = 0.0  # an episode cut
    weights = torch.randn(70, 5, device="cuda", generator=generator)
    x1, a1 = inputs.clone().requires_grad_(), coefficients.clone().requires_grad_()
    x2, a2 = inputs.clone().requires_grad_(), coefficients.clone().requires_grad_()
    fast = module.ReverseScan.apply(x1, a1)
    slow = reverse_linear_scan_reference(x2, a2)
    torch.testing.assert_close(fast, slow, rtol=1e-5, atol=1e-5)
    (fast * weights).sum().backward()
    (slow * weights).sum().backward()
    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(a1.grad, a2.grad, rtol=1e-5, atol=1e-5)


def test_natural_score_is_the_kl_metric(module):
    """KL(pi || pi moved by eps * F^-1 s) = eps^2 q / 2 to second order: checks F, its inverse and q."""
    generator = torch.Generator(device="cuda").manual_seed(1)
    logits = 2.0 * torch.randn(64, 6, device="cuda", dtype=torch.float64, generator=generator)
    native = torch.rand(64, 3, device="cuda", dtype=torch.float64, generator=generator).clamp(1e-3, 1 - 1e-3)
    step, q, _ = module.natural_score(logits, native)
    alpha, beta = module.beta_parameters(logits)
    # Per element, a move of 1e-4 of the parameters: third-order remainder ~1e-4, far above fp64 cancellation.
    eps = 1e-4 / torch.maximum(step[..., 0].abs() / alpha, step[..., 1].abs() / beta)
    alpha_moved, beta_moved = alpha + eps * step[..., 0], beta + eps * step[..., 1]
    kl = module.beta_kl(alpha, beta, alpha_moved, beta_moved)
    torch.testing.assert_close(kl / (0.5 * eps**2 * q), torch.ones_like(q), rtol=1e-3, atol=0)


def make_data(module, actor, steps, envs, obs_dim):
    obs = torch.randn(steps, envs, obs_dim, device="cuda")
    with torch.no_grad():
        logits = actor(obs)
        alpha, beta = module.beta_parameters(logits)
        native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
    adv = torch.randn(steps, envs, device="cuda")
    flags = (torch.rand(steps, envs, device="cuda") < 0.05).float()
    data = {"logits": logits, "native": native, "advantages": adv, "raw_advantages": adv, "deltas": adv,
            "values": adv, "next_values": adv, "rewards": adv, "terminations": torch.zeros_like(flags),
            "truncations": flags, "dim_logp": torch.distributions.Beta(alpha, beta).log_prob(native)}
    return obs, data


def make_student(module, obs_dim, dims, dtype=torch.float32):
    actor = module.ResidualMLP(obs_dim, 2 * dims, output_std=0.01).cuda().to(dtype)
    module.normalize_module(actor)
    params = {name: p.detach().clone() for name, p in actor.named_parameters()}
    return actor, params


def logp_at(module, actor, params, obs, native):
    alpha, beta = module.beta_parameters(module.functional_call(actor, params, (obs,)))
    return torch.distributions.Beta(alpha, beta, validate_args=False).log_prob(native)


def make_problem(module, seed, steps, envs, obs_dim, dims, dtype=torch.float64):
    """A student, a rollout sampled from it and the per-dim old log-likelihoods, all in dtype."""
    torch.manual_seed(seed)
    actor, params = make_student(module, obs_dim, dims, dtype)
    obs = torch.randn(steps, envs, obs_dim, device="cuda", dtype=dtype)
    with torch.no_grad():
        alpha, beta = module.beta_parameters(actor(obs))
        native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
        old = logp_at(module, actor, params, obs, native)
    return actor, params, obs, native, old


def flat(tensors):
    return torch.cat([value.flatten() for value in tensors.values()])


def test_untrained_teacher_credits_at_noise_level(module):
    torch.manual_seed(4)
    actor, _ = make_student(module, 17, 6)
    meta = module.MetaTarget(16, 32, 1.0, 0.005).cuda()
    _, data = make_data(module, actor, 32, 3, 17)
    credit, memory, info = meta(data, torch.zeros(1, 32, device="cuda"), torch.tensor(0.0, device="cuda"),
                                evidence_odd_fraction=True)
    assert credit.shape == (32, 3, 6) and memory.shape == (1, 32)
    assert 1e-4 < credit.square().mean().sqrt() < 0.1
    assert 0.0 <= info["evidence_odd_fraction"] <= 1.0


def test_evidence_odd_credit_flips_with_the_evidence_and_vanishes_without_it(module):
    torch.manual_seed(6)
    actor, _ = make_student(module, 17, 6)
    meta = module.MetaTarget(16, 32, 1.0, 0.5, evidence_odd=True).cuda()
    _, data = make_data(module, actor, 32, 3, 17)
    memory, progress = torch.zeros(1, 32, device="cuda"), torch.tensor(0.3, device="cuda")
    credit, _, _ = meta(data, memory, progress)
    flipped = {**data, **{key: -data[key] for key in ("advantages", "raw_advantages", "deltas")}}
    torch.testing.assert_close(meta(flipped, memory, progress)[0], -credit)
    silent = {**data, **{key: torch.zeros_like(data[key]) for key in ("advantages", "raw_advantages", "deltas")}}
    assert meta(silent, memory, progress)[0].abs().max() == 0
    assert credit.abs().max() > 0


@pytest.mark.parametrize("damping", [0.0, 0.3])
def test_cg_solve_matches_the_explicit_least_squares_step(module, damping):
    """Enough CG iterations reach the explicit (damped) minimum-norm least-squares step on the materialized J.

    With M = 16 residual rows and P ~ 1e4 parameters, J has rank M and CG on the normal equations terminates in M
    steps in exact arithmetic; 4M iterations cover fp64's loss of conjugacy. The reference: torch.linalg.lstsq
    (gelsd, minimum norm) for damping 0, else the push-through form J^T (J J^T / N + damping I)^-1 r / N. The CG
    error is bounded by ~ eps64 * cond(J)^2 (the normal equations square the condition number); the test asserts
    cond(J) < 1e4, so 1e-6 relative leaves a 1e2 margin over that bound."""
    actor, params, obs, native, old = make_problem(module, 11, 4, 2, 3, 2)
    credit = 0.1 * torch.randn_like(old)
    rows = credit.numel()
    delta, residual = module.tangent_step(actor, params, obs, native, old, credit, 4 * rows, damping)
    delta = flat(delta)

    names, sizes = list(params), [value.numel() for value in params.values()]

    def logp(vector):
        moved = {name: params[name] + chunk.view_as(params[name]) for name, chunk in zip(names, vector.split(sizes))}
        return logp_at(module, actor, module.normalize_parameters(moved), obs, native)

    zero = torch.zeros(sum(sizes), dtype=torch.float64, device="cuda")
    jacobian = torch.func.jacrev(logp)(zero).reshape(rows, -1)
    singular = torch.linalg.svdvals(jacobian)
    assert singular[-1] > 0 and singular[0] / singular[-1] < 1e4
    target = (credit - (logp(zero) - old)).reshape(rows, 1)
    count = native[..., 0].numel()
    if damping == 0.0:
        expected = torch.linalg.lstsq(jacobian.cpu(), target.cpu(), driver="gelsd").solution.cuda()[:, 0]
    else:
        gram = jacobian @ jacobian.T / count + damping * torch.eye(rows, dtype=torch.float64, device="cuda")
        expected = (jacobian.T @ torch.linalg.solve(gram, target) / count)[:, 0]
    # The radial (null-space) part of delta is zero, so the steps agree as vectors, not only through J.
    torch.testing.assert_close(delta, expected, rtol=0, atol=1e-6 * expected.norm().item())
    torch.testing.assert_close(jacobian @ delta, jacobian @ expected, rtol=0,
                               atol=1e-6 * (jacobian @ expected).norm().item())
    assert residual < 1e-6


def test_realize_meta_gradient_matches_finite_differences(module):
    """d(held-out clipped surrogate)/d(credit) through the 10-iteration CG solve is exact (fp64), and the same
    teacher-side chain rule then holds for any teacher upstream of the credit."""
    actor, params, obs, native, old = make_problem(module, 7, 24, 4, 17, 6)
    train, held = slice(0, 3), slice(3, 4)
    credit = 0.05 * torch.randn_like(old[:, train])
    adv = torch.randn(24, 1, device="cuda", dtype=torch.float64)
    zero = torch.zeros((), device="cuda", dtype=torch.float64)

    def outer(c):
        new, _ = module.realize(actor, params, obs[:, train], native[:, train], old[:, train], c, 10)
        objective, alpha, beta = module.surrogate(actor, new, obs[:, held], native[:, held], old[:, held].sum(-1),
                                                  adv, zero, clip=(0.2, 0.28))
        return objective

    c = credit.clone().requires_grad_()
    (grad,) = torch.autograd.grad(outer(c), c)
    assert grad.abs().sum() > 0
    direction = torch.randn_like(credit)
    eps = 1e-5  # central difference: truncation ~eps^2, cancellation ~1e-16 / eps, both far below rtol
    numeric = (outer(credit + eps * direction) - outer(credit - eps * direction)) / (2 * eps)
    torch.testing.assert_close((grad * direction).sum(), numeric, rtol=1e-6, atol=1e-12)


def test_achievable_target_is_realized_within_ten_percent(module):
    """For y the per-dim log-ratio of a small random parameter perturbation, the default 10 CG iterations realize
    90-110% of it (nonlinear evaluation, the realized_fraction the trainer logs)."""
    actor, params, obs, native, old = make_problem(module, 3, 256, 8, 17, 6, torch.float32)
    with torch.no_grad():
        perturbed = module.normalize_parameters({name: value + 0.01 * torch.randn_like(value)
                                                 for name, value in params.items()})
        target = logp_at(module, actor, perturbed, obs, native) - old
        new, residual = module.realize(actor, params, obs, native, old, target, 10)
        realized = logp_at(module, actor, new, obs, native) - old
    fraction = ((realized * target).sum() / target.square().sum()).item()
    ratio = ((realized - target).square().sum() / target.square().sum()).item()
    print(f"realized_fraction {fraction:.4f} residual_ratio {ratio:.4f} cg_residual {residual.item():.3g}")
    assert 0.9 <= fraction <= 1.1


def test_step_is_homogeneous_of_degree_one_in_the_credit(module):
    """At the old policy r = y exactly, and every CG coefficient is invariant to scaling r: 10x credit, 10x delta."""
    actor, params, obs, native, _ = make_problem(module, 8, 24, 2, 17, 6)
    with torch.no_grad():
        # normalize(params + 0), the same ops as the solve's f(0): the offset f(0) - old is exactly 0
        old = logp_at(module, actor, module.normalize_parameters(params), obs, native)
        credit = 1e-3 * torch.randn_like(old)
        small, _ = module.tangent_step(actor, params, obs, native, old, credit, 10)
        large, _ = module.tangent_step(actor, params, obs, native, old, 10.0 * credit, 10)
    small, large = flat(small), flat(large)
    assert small.norm() > 0
    # Exact in real arithmetic; in fp64 the CG recurrences amplify ~1e-16 roundoff (measured ~5e-11 of the norm).
    assert (large - 10.0 * small).norm() / (10.0 * small).norm() < 1e-9
    zero, residual = module.tangent_step(actor, params, obs, native, old, torch.zeros_like(credit), 10)
    assert flat(zero).abs().max() == 0 and residual == 0  # no credit, no step (and no 0 / 0)


@pytest.mark.parametrize("evidence_odd", [False, True])
def test_split_meta_steps_give_finite_rule_gradients(module, evidence_odd):
    """One teacher forward, K held-out splits backpropagated through a shared graph, then a graph-free update."""
    torch.manual_seed(2)
    steps, envs, dims, obs_dim, splits = 48, 4, 6, 17, 2
    zero = torch.zeros((), device="cuda")
    actor, params = make_student(module, obs_dim, dims)
    meta = module.MetaTarget(16, 32, 1.0, 0.005, evidence_odd).cuda()
    memory = torch.zeros(1, 32, device="cuda")
    for cycle in range(2):
        obs, data = make_data(module, actor, steps, envs, obs_dim)
        native, adv, dim_logp = data["native"], data["advantages"], data["dim_logp"]
        alpha_old, beta_old = module.beta_parameters(data["logits"])
        progress = torch.tensor(cycle / 2.0, device="cuda")
        credit, _, _ = meta(data, memory, progress)
        groups = torch.randperm(envs, device="cuda").view(splits, -1)
        meta.zero_grad(set_to_none=True)
        for k in range(splits):
            held, train = groups[k], groups[1 - k]
            trial, _ = module.realize(actor, params, obs[:, train], native[:, train], dim_logp[:, train],
                                      credit[:, train], 3)
            objective, alpha, beta = module.surrogate(actor, trial, obs[:, held], native[:, held],
                                                      dim_logp.sum(-1)[:, held], adv[:, held], zero)
            loss = objective + module.beta_kl(alpha_old[:, held], beta_old[:, held], alpha, beta).sum(-1).mean()
            (loss / splits).backward(retain_graph=k < splits - 1)
        grads = [p.grad for p in meta.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        assert meta.out.weight.grad.abs().sum() > 0 and meta.embed[0].weight.grad.abs().sum() > 0
        with torch.no_grad():
            credit, memory, _ = meta(data, memory, progress)
            params, residual = module.realize(actor, params, obs, native, dim_logp, credit, 3)
        assert not any(value.requires_grad for value in params.values()) and residual.isfinite()
        with torch.no_grad():
            for name, parameter in actor.named_parameters():
                parameter.copy_(params[name])


def test_clip_higher_surrogate_stops_pushing_outside_its_asymmetric_range(module):
    """d/dr of the clipped objective: -A inside (1 - 0.2, 1 + 0.28), and 0 once r is past the side A pushes it to."""
    ratio = torch.tensor([1.1, 1.25, 1.3, 0.85, 0.75, 0.75], device="cuda", requires_grad=True)
    adv = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, 1.0], device="cuda")
    clipped = ratio.clamp(0.8, 1.28)
    (-torch.minimum(adv * ratio, adv * clipped)).sum().backward()
    torch.testing.assert_close(ratio.grad, torch.tensor([-1.0, -1.0, 0.0, 1.0, 0.0, -1.0], device="cuda"))


def test_args_default_to_evidence_odd(module):
    assert module.Args().evidence_odd and module.Args().meta_critic_gamma == 0.98
    assert 0.5 <= module.Args().meta_critic_gate_confidence < 1.0


def test_meta_action_is_differentiable_in_the_credit_through_the_trial_solve(module):
    """Every component of the held-out meta-action, d a / d credit through the 10-iteration CG solve, matches central
    finite differences in fp64."""
    actor, params, obs, native, old = make_problem(module, 9, 24, 4, 17, 6)
    train, held = slice(0, 3), slice(3, 4)
    with torch.no_grad():
        alpha_old, beta_old = module.beta_parameters(actor(obs[:, held]))
    credit = 0.05 * torch.randn_like(old[:, train])

    def action(c):
        new, _ = module.realize(actor, params, obs[:, train], native[:, train], old[:, train], c, 10)
        alpha, beta = module.beta_parameters(module.functional_call(actor, new, (obs[:, held],)))
        return module.meta_action(alpha_old, beta_old, alpha, beta)

    direction = torch.randn_like(credit)
    eps = 1e-5
    numeric = (action(credit + eps * direction) - action(credit - eps * direction)) / (2 * eps)
    for component in range(3):
        c = credit.clone().requires_grad_()
        (grad,) = torch.autograd.grad(action(c)[component], c)
        assert grad.abs().sum() > 0
        torch.testing.assert_close((grad * direction).sum(), numeric[component], rtol=1e-6, atol=1e-12)
    # At zero step the meta-action is zero: no movement, no KL, no entropy or concentration change.
    torch.testing.assert_close(module.meta_action(alpha_old, beta_old, alpha_old, beta_old),
                               torch.zeros(3, dtype=torch.float64, device="cuda"))


def jittered(module, unjittered, sigma=0.2):
    """A meta-action moved along the step-scale curve, to first order (KL ~ lambda^2, the changes ~ lambda), and its
    mirror at 1 / lambda."""
    scale = (sigma * torch.randn((), device=unjittered.device)).exp()
    power = torch.stack((scale.square(), scale, scale))
    return unjittered * power, unjittered / power


def filled_critic(module, transitions, seed=0, **kwargs):
    """A meta-critic that has observed `transitions` + 1 contexts and acted on all of them (so trained)."""
    torch.manual_seed(seed)
    critic = module.MetaCritic(transitions + 4, hidden=16, **kwargs).cuda()
    # Varying improvements: constant ones have std(r) at its 1e-8 floor, and r / std(r) ~ 1e7 swamps the bootstrap.
    levels = (0.1 + 0.05 * torch.randn(transitions + 1, device="cuda")).cumsum(0)
    for k in range(transitions + 1):
        critic.observe(torch.randn(module.CONTEXT_FEATURES, device="cuda"), levels[k])
        unjittered = 1e-3 * torch.rand(module.ACTION_FEATURES, device="cuda")
        action, mirrored = jittered(module, unjittered)
        critic.act(action, unjittered, mirrored)
    return critic


def test_unjittered_step_is_the_realized_step_and_the_tangent_is_exact(module):
    """scaled_parameters(params, delta, 1) is realize's update, and jitter_tangent is d meta_action / d log(lambda)
    of the scaled step (central finite differences in fp64)."""
    actor, params, obs, native, old = make_problem(module, 12, 24, 4, 17, 6)
    with torch.no_grad():
        alpha_old, beta_old = module.beta_parameters(actor(obs))
    credit = 0.05 * torch.randn_like(old)
    delta, _ = module.tangent_step(actor, params, obs, native, old, credit, 10)
    realized, _ = module.realize(actor, params, obs, native, old, credit, 10)
    for name in params:
        torch.testing.assert_close(module.scaled_parameters(params, delta, 1.0)[name], realized[name], rtol=0, atol=0)

    def action(scale):
        new = module.scaled_parameters(params, delta, scale)
        return module.meta_action(alpha_old, beta_old, *module.beta_parameters(module.functional_call(actor, new,
                                                                                                      (obs,))))

    tangent = module.jitter_tangent(actor, params, delta, obs, alpha_old, beta_old)
    eps = 1e-5
    numeric = (action(math.exp(eps)) - action(math.exp(-eps))) / (2 * eps)
    assert not tangent.requires_grad and tangent.abs().min() > 0
    torch.testing.assert_close(tangent, numeric.detach(), rtol=1e-6, atol=1e-12)


def test_identified_gradient_keeps_only_the_jitter_direction(module):
    critic = filled_critic(module, 8, seed=13)
    context, action = critic.contexts[2], critic.actions[2]
    std = critic.action_moments.std()
    gradient = critic.bonus_gradient(context, action)  # per unit of normalized action
    tangent = torch.tensor([3e-4, -1e-4, 2e-4], device="cuda")
    direction, slope = critic.identified_gradient(context, action, tangent)
    assert not direction.requires_grad and gradient.abs().sum() > 0
    # The directional derivative along the jitter survives exactly, d bonus / d log(lambda) = g . t ...
    torch.testing.assert_close((direction * tangent).sum(), slope)
    torch.testing.assert_close(slope, (gradient * tangent / std).sum())
    # ... and nothing orthogonal to it (in the normalized metric) reaches the teacher.
    unit = tangent / std / (tangent / std).norm()
    orthogonal = torch.randn(3, device="cuda")
    orthogonal = (orthogonal - (orthogonal * unit).sum() * unit) * std  # a raw-units move orthogonal to t
    assert (direction * orthogonal).sum().abs() < 1e-6 * direction.norm() * orthogonal.norm()
    assert ((direction * std) / (direction * std).norm() * unit).sum().abs() > 1 - 1e-5  # parallel to t
    zero, zero_slope = critic.identified_gradient(context, action, torch.zeros(3, device="cuda"))
    assert zero.abs().max() == 0 and zero_slope == 0  # no step, no identified direction


def test_teacher_loss_reaches_the_teacher_but_not_the_meta_critic(module):
    torch.manual_seed(5)
    steps, envs, dims, obs_dim = 32, 4, 6, 17
    actor, params = make_student(module, obs_dim, dims)
    meta = module.MetaTarget(16, 32, 1.0, 0.05, evidence_odd=True).cuda()
    obs, data = make_data(module, actor, steps, envs, obs_dim)
    critic = filled_critic(module, 6)
    credit, _, _ = meta(data, torch.zeros(1, 32, device="cuda"), torch.tensor(0.0, device="cuda"))
    train = slice(0, 3)
    delta, _ = module.tangent_step(actor, params, obs[:, train], data["native"][:, train],
                                   data["dim_logp"][:, train], credit[:, train], 3)
    trial = module.scaled_parameters(params, delta, 1.0)
    alpha_old, beta_old = module.beta_parameters(data["logits"][:, train])
    alpha, beta = module.beta_parameters(module.functional_call(actor, trial, (obs[:, train],)))
    query = module.meta_action(alpha_old, beta_old, alpha, beta)  # in-sample, the statistic Q_m is fit on
    tangent = module.jitter_tangent(actor, params, delta, obs[:, train], alpha_old, beta_old)
    direction, _ = critic.identified_gradient(critic.contexts[0], query.detach(), tangent)
    assert direction.shape == (3,) and direction.isfinite().all() and direction.abs().sum() > 0
    critic.optimizer.zero_grad(set_to_none=True)  # fit() leaves its last step's gradients
    (-(direction * query).sum()).backward()
    assert meta.out.weight.grad.abs().sum() > 0 and meta.embed[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in critic.q.parameters())
    assert all(p.grad is None for p in critic.target.parameters())


def test_iv_slope_has_a_null_that_ols_does_not(module):
    torch.manual_seed(14)
    odd, even = torch.randn(10, device="cuda"), 0.3 * torch.randn(10, device="cuda").abs()
    effect = odd + even  # d: the odd part, plus the even part log-normal lambda gives it (positive mean)
    confidence = 0.95
    torch.testing.assert_close(module.iv_slope(effect, effect, odd, confidence)[1], torch.ones((), device="cuda"))
    half = module.iv_slope(0.5 * effect + 2.0, effect, odd, confidence)  # half of it real, and an offset
    torch.testing.assert_close(half[0], torch.tensor(0.5, device="cuda"))
    torch.testing.assert_close(half[1], torch.tensor(0.5, device="cuda"))
    assert module.iv_slope(-effect, effect, odd, confidence)[0] < 0  # wrong sign
    # An outcome with a large mean (a trend) and no action effect: uncorrelated with the instrument.
    outcome = 3.0 + torch.randn(10, device="cuda")
    centred = odd - odd.mean()
    outcome -= ((outcome - outcome.mean()) * centred).sum() / centred.square().sum() * centred
    assert (outcome * effect).sum() / effect.square().sum() > 0.1  # OLS through the origin sees an effect
    slope, lower = module.iv_slope(outcome, effect, odd, confidence)
    assert slope.abs() < 1e-5 and lower < 0
    noisy = effect + 0.3 * torch.randn(10, device="cuda")  # real but noisy: the bound sits below the slope
    slope, lower = module.iv_slope(noisy, effect, odd, confidence)
    assert lower < slope and slope > 0
    # No odd part, i.e. no consistent prediction of an effect: both 0.
    assert module.iv_slope(effect, effect, torch.zeros_like(odd), confidence) == (0, 0)


def test_gate_scores_complete_returns_of_the_recent_holdout(module):
    critic = module.MetaCritic(64, hidden=8, gamma=0.9, holdout=0.2, min_scored=10, gate_horizon=5).cuda()
    torch.manual_seed(15)
    critic.levels[:50] = torch.randn(50, device="cuda").cumsum(0)
    window = slice(3, 7)
    expected = torch.stack([sum(0.9 ** i * (critic.levels[j + i + 1] - critic.levels[j + i]) for i in range(5))
                            for j in range(3, 7)])
    torch.testing.assert_close(critic.returns(window), expected)
    odd = torch.randn(50, device="cuda")
    critic.scored_instrument[:50] = critic.scored_effect[:50] = odd
    critic.observed, critic.acted = 14, 14  # 13 predicted, only 14 - 5 = 9 complete: closed
    assert critic.jitter_slope() == (0, 0) and critic.beta_eff(1.0) == 0
    critic.observed, critic.acted = 50, 50  # 45 complete: the window is transitions 35..44
    returns = critic.returns(slice(35, 45))
    critic.scored_effect[35:45] = critic.scored_instrument[35:45] = returns  # calibrated on the window only
    torch.testing.assert_close(critic.beta_eff(0.7), torch.tensor(0.7, device="cuda"))
    # A Q_m that predicts the reward perfectly, with no action effect: R^2 = 1, the gate stays shut.
    critic.scored_implied[:49] = critic.scored_reward[:49] = torch.randn(49, device="cuda")
    critic.scored_effect.zero_(), critic.scored_instrument.zero_()
    torch.testing.assert_close(critic.r2(), torch.ones((), device="cuda"))
    assert critic.jitter_slope() == (0, 0) and critic.beta_eff(1.0) == 0


def live_critic(module, reward, gamma, transitions=150, seed=0):
    """A meta-critic run through a synthetic lifetime. The teacher's un-jittered action a0 is a function of the
    context (so a0 carries the context's information, as in training); a is a0 jittered along the step-scale curve;
    context slot 2 integrates the jitter (as the entropy does: a consequence of the action that need not matter,
    and which a one-step TD outcome let a misfit Q_target certify: lower bound 0.14 at gamma 0.9);
    r_k = reward(c_k, a_k) + 0.5 (a trend: the outcomes' mean is not 0) plus noise."""
    torch.manual_seed(seed)
    critic = module.MetaCritic(transitions + 4, hidden=32, gamma=gamma, steps=50, gate_horizon=20).cuda()
    level, previous = torch.zeros((), device="cuda"), torch.zeros(module.ACTION_FEATURES, device="cuda")
    consequence = torch.zeros((), device="cuda")
    for _ in range(transitions + 1):
        context = torch.randn(module.CONTEXT_FEATURES, device="cuda")
        context[2] = consequence
        context[module.CONTEXT_FEATURES - module.ACTION_FEATURES:] = previous
        critic.observe(context, level)
        unjittered = 1e-2 * (1.0 + 0.5 * context[:3].tanh())
        previous, mirrored = jittered(module, unjittered)
        critic.act(previous, unjittered, mirrored)
        consequence = 0.8 * consequence + 5.0 * (previous[1] / unjittered[1]).log()
        level = level + reward(context, previous) + 0.5 + 0.05 * torch.randn((), device="cuda")
    return critic


@pytest.mark.parametrize("gamma", [0.0, 0.9])
def test_gate_stays_closed_when_the_reward_is_predictable_from_the_context_alone(module, gamma):
    critic = live_critic(module, lambda context, action: context[0] + 0.5 * context[1], gamma)
    slope, lower = critic.jitter_slope()
    print(f"context-only gamma {gamma}: r2 {critic.r2().item():.3f} slope {slope.item():.3f} "
          f"lower {lower.item():.3f}")
    if gamma == 0.0:
        assert critic.r2() > 0.5  # Q_m predicts the reward well: an R^2 gate would open
    assert critic.beta_eff(1.0) == 0


def test_gate_opens_when_the_reward_depends_on_the_action(module):
    """gamma 0, where 150 transitions fit Q_m. With bootstrapping this Q_m is far from fit and the gate rightly stays
    shut, opening as the fit improves (measured, implied-reward R^2 / lower bound: gamma 0.5 at 50 steps -0.94 /
    -0.25, at 200 steps 0.01 / 0.08; gamma 0.9 -8.4 / -0.31): the gate certifies a fitted Q_m, it does not fit one."""
    gamma = 0.0
    critic = live_critic(module, lambda context, action: 0.5 * context[3] + 50.0 * action[1], gamma)
    slope, lower = critic.jitter_slope()
    print(f"action-dependent gamma {gamma}: r2 {critic.r2().item():.3f} slope {slope.item():.3f} "
          f"lower {lower.item():.3f}")
    assert critic.beta_eff(1.0) > 0.3


def test_td_target_uses_the_target_network_and_the_next_stored_action(module):
    critic = filled_critic(module, 5, seed=3)
    count = critic.acted - 1
    with torch.no_grad():
        for p in critic.target.parameters():
            p.add_(0.3 * torch.randn_like(p))  # the target differs from the online network
        reward = (critic.levels[1:count + 1] - critic.levels[:count]) / critic.reward_moments.std()
        following = critic.target(critic.features(critic.contexts[1:count + 1],
                                                  critic.actions[1:count + 1]))[..., 0]
        online = critic.q(critic.features(critic.contexts[1:count + 1], critic.actions[1:count + 1]))[..., 0]
    targets = critic.td_targets(count)
    torch.testing.assert_close(targets, reward + critic.gamma * following)
    assert (following - online).abs().max() > 1e-3
    with torch.no_grad():
        for p in critic.q.parameters():
            p.add_(torch.randn_like(p))
    torch.testing.assert_close(critic.td_targets(count), targets)  # the online network does not enter
    critic.actions[3] += 5.0 * critic.action_moments.std()  # a_3 is the next action of transition 2 only
    moved = critic.td_targets(count)
    changed = (moved - targets).abs() > 1e-6
    assert changed[2] and not changed[torch.arange(count, device="cuda") != 2].any()


def test_transitions_are_scored_before_they_are_fit(module):
    critic = filled_critic(module, 4, seed=4)
    before = copy.deepcopy(critic)
    critic.observe(torch.randn(module.CONTEXT_FEATURES, device="cuda"), torch.tensor(2.0, device="cuda"))
    unjittered = 1e-3 * torch.rand(module.ACTION_FEATURES, device="cuda")
    action, mirrored = jittered(module, unjittered)
    before.observe(critic.contexts[5], critic.levels[5])
    before.actions[5] = action
    before.action_moments.update(action)
    reward = critic.levels[5] - critic.levels[4]
    before.reward_moments.update(reward)
    critic.act(action, unjittered, mirrored)
    scale = before.reward_moments.std()[0]

    def q(a):
        return before.q(before.features(before.contexts[4], a))[0]

    def following(context):
        return before.target(before.features(context, action))[0]

    with torch.no_grad():
        a4, a0, am = before.actions[4], before.unjittered[4], before.mirrored[4]
        expected = {"implied": q(a4) - before.gamma * following(before.contexts[5]), "effect": q(a4) - q(a0),
                    "instrument": 0.5 * (q(a4) - q(am))}
    for name, value in expected.items():
        torch.testing.assert_close(getattr(critic, f"scored_{name}")[4], value * scale)
    assert critic.scored_effect[4].abs() > 0 and critic.scored_instrument[4].abs() > 0
    torch.testing.assert_close(critic.scored_reward[4], reward)


def test_meta_critic_fit_reduces_the_td_loss(module):
    torch.manual_seed(8)
    critic = module.MetaCritic(64, hidden=32, gamma=0.0, steps=200, tau=0.01).cuda()  # a pure regression
    for k in range(41):  # improvement depends on the action: a learnable reward
        critic.observe(torch.randn(module.CONTEXT_FEATURES, device="cuda"), critic.levels[k - 1] if k else
                       torch.zeros((), device="cuda"))
        if k:
            critic.levels[k] = critic.levels[k - 1] + 10.0 * critic.actions[k - 1, 0]
        action = torch.rand(module.ACTION_FEATURES, device="cuda") * 1e-2
        critic.act(action, action, action)
    loss, _ = critic.fit(40)
    assert loss < 0.05 * critic.td_targets(40).var()


def test_checkpoint_round_trips_teacher_and_meta_critic(module, tmp_path):
    torch.manual_seed(10)
    meta = module.MetaTarget(16, 32, 1.0, 0.005, evidence_odd=True).cuda()
    meta_optimizer = torch.optim.Adam(meta.parameters(), lr=1e-3)
    for p in meta.parameters():
        p.grad = torch.randn_like(p)
    meta_optimizer.step()
    critic = filled_critic(module, 6, seed=10)
    critic.update_gain(torch.tensor(3e-3, device="cuda"))
    path = tmp_path / "teacher.pt"
    module.save_teacher(str(path), meta, meta_optimizer, critic)

    torch.manual_seed(11)
    meta2 = module.MetaTarget(16, 32, 1.0, 0.005, evidence_odd=True).cuda()
    meta_optimizer2 = torch.optim.Adam(meta2.parameters(), lr=1e-3)
    critic2 = module.MetaCritic(10, hidden=16).cuda()
    module.load_teacher(str(path), meta2, meta_optimizer2, critic2)
    for one, two in ((meta, meta2), (critic, critic2)):
        a, b = one.state_dict(), two.state_dict()
        assert a.keys() == b.keys()
        for key in a:
            torch.testing.assert_close(a[key], b[key])
    assert "contexts" not in critic2.state_dict()  # the transition buffer is per lifetime
    torch.testing.assert_close(critic2.gain_scale, torch.tensor(3e-3, device="cuda"))
    for one, two in ((meta_optimizer, meta_optimizer2), (critic.optimizer, critic2.optimizer)):
        a, b = one.state_dict()["state"], two.state_dict()["state"]
        assert a.keys() == b.keys() and a
        for key in a:
            for name in a[key]:
                torch.testing.assert_close(a[key][name], b[key][name])
    # The loaded optimizer drives the loaded network.
    critic2.optimizer.zero_grad()
    critic2.q(torch.zeros(1, 11, device="cuda")).sum().backward()
    critic2.optimizer.step()
    # A v9 checkpoint (teacher only) loads and leaves the meta-critic fresh.
    torch.save({"meta": meta.state_dict(), "meta_optimizer": meta_optimizer.state_dict()}, tmp_path / "v9.pt")
    fresh = module.MetaCritic(10, hidden=16).cuda()
    reference = copy.deepcopy(fresh.state_dict())
    module.load_teacher(str(tmp_path / "v9.pt"), meta2, meta_optimizer2, fresh)
    for key, value in fresh.state_dict().items():
        torch.testing.assert_close(value, reference[key])


def test_meta_critic_overhead_per_rollout(module):
    """Reports (no assertion) the per-rollout meta-critic cost at the end of an 8M lifetime: 487 transitions."""
    critic = module.MetaCritic(489).cuda()
    for k in range(488):
        critic.contexts[k] = torch.randn(module.CONTEXT_FEATURES, device="cuda")
        critic.unjittered[k] = 1e-3 * torch.rand(module.ACTION_FEATURES, device="cuda")
        critic.actions[k], critic.mirrored[k] = jittered(module, critic.unjittered[k])
        critic.levels[k] = 0.01 * k
    critic.observed, critic.acted = 488, 487
    critic.context_moments.update(critic.contexts[:488])
    critic.action_moments.update(critic.actions[:488])
    action = critic.actions[0].clone().requires_grad_()
    for repeat in range(2):  # the first pass warms up kernels
        torch.cuda.synchronize()
        start = time.perf_counter()
        critic.act(critic.actions[487].clone(), critic.unjittered[487].clone(), critic.mirrored[487].clone())
        critic.acted -= 1
        r2, gate = critic.r2(), critic.beta_eff(1.0)
        for _ in range(4):
            direction, _ = critic.identified_gradient(critic.contexts[0], action.detach(), critic.actions[1])
            (direction * action).sum().backward()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    print(f"meta-critic per-rollout overhead {1e3 * elapsed:.1f} ms (r2 {r2.item():.3f}, gate {gate.item():.3f})")
    assert elapsed < 5.0
