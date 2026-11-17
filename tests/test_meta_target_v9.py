import importlib.util
from pathlib import Path

import pytest
import torch

from cleanrl.shared.linear_scan import reverse_linear_scan_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
SCRIPT = Path(__file__).resolve().parents[1] / "cleanrl/meta_target/ppo_continuous_action_meta_target_v9.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("meta_target_v9", SCRIPT)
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
