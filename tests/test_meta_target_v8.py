import importlib.util
from pathlib import Path

import pytest
import torch

from cleanrl.shared.linear_scan import reverse_linear_scan_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
SCRIPT = Path(__file__).resolve().parents[1] / "cleanrl/meta_target/ppo_continuous_action_meta_target_v8.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("meta_target_v8", SCRIPT)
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


def test_unroll_meta_gradient_matches_finite_differences(module):
    """With the preconditioner fixed for the unroll, d(outer)/d(credit) through 10 clipped steps is exact."""
    torch.manual_seed(7)
    steps, envs, dims, obs_dim = 24, 2, 6, 17
    actor, params = make_student(module, obs_dim, dims, torch.float64)
    optimizer = module.StudentAdam(params, 0.0024)
    obs = torch.randn(steps, envs, obs_dim, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        alpha, beta = module.beta_parameters(actor(obs))
        native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
        old = torch.distributions.Beta(alpha, beta).log_prob(native)
    optimizer.refresh([{name: 1e-4 * torch.rand_like(value) for name, value in params.items()}])
    credit = 0.05 * torch.randn(steps, envs, dims, device="cuda", dtype=torch.float64)
    weights = torch.randn(steps, envs, dims, device="cuda", dtype=torch.float64)

    def outer(c):
        leaves = {name: value.detach().requires_grad_() for name, value in params.items()}
        new, _, _ = module.distil(actor, optimizer, leaves, obs, native, old, c, 10)
        a, b = module.beta_parameters(module.functional_call(actor, new, (obs,)))
        return (weights * torch.distributions.Beta(a, b).log_prob(native)).mean()

    c = credit.clone().requires_grad_()
    (grad,) = torch.autograd.grad(outer(c), c)
    direction = torch.randn_like(credit)
    eps = 1e-5
    with torch.enable_grad():
        numeric = (outer(credit + eps * direction) - outer(credit - eps * direction)) / (2 * eps)
    torch.testing.assert_close((grad * direction).sum(), numeric, rtol=1e-5, atol=1e-10)


@pytest.mark.parametrize("evidence_odd", [False, True])
def test_split_meta_steps_give_finite_rule_gradients(module, evidence_odd):
    """One teacher forward, K held-out splits backpropagated through a shared graph, then a graph-free update."""
    torch.manual_seed(2)
    steps, envs, dims, obs_dim, splits = 48, 4, 6, 17, 2
    zero = torch.zeros((), device="cuda")
    actor, params = make_student(module, obs_dim, dims)
    meta = module.MetaTarget(16, 32, 1.0, 0.005, evidence_odd).cuda()
    optimizer = module.StudentAdam(params, 0.0024)
    memory = torch.zeros(1, 32, device="cuda")
    with pytest.raises(AssertionError):
        optimizer.preconditioner()  # no unroll before a probe
    for cycle in range(2):
        obs, data = make_data(module, actor, steps, envs, obs_dim)
        native, adv, dim_logp = data["native"], data["advantages"], data["dim_logp"]
        alpha_old, beta_old = module.beta_parameters(data["logits"])
        progress = torch.tensor(cycle / 2.0, device="cuda")
        count = optimizer.count
        optimizer.probe(actor, params, obs, native, 3)
        assert optimizer.count == count + 3
        credit, _, _ = meta(data, memory, progress)
        groups = torch.randperm(envs, device="cuda").view(splits, -1)
        meta.zero_grad(set_to_none=True)
        for k in range(splits):
            held, train = groups[k], groups[1 - k]
            leaves = {name: value.detach().requires_grad_() for name, value in params.items()}
            trial, _, _ = module.distil(actor, optimizer, leaves, obs[:, train], native[:, train],
                                           dim_logp[:, train], credit[:, train], 3)
            objective, alpha, beta = module.surrogate(actor, trial, obs[:, held], native[:, held],
                                                      dim_logp.sum(-1)[:, held], adv[:, held], zero)
            loss = objective + module.beta_kl(alpha_old[:, held], beta_old[:, held], alpha, beta).sum(-1).mean()
            (loss / splits).backward(retain_graph=k < splits - 1)
        grads = [p.grad for p in meta.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        assert meta.out.weight.grad.abs().sum() > 0 and meta.embed[0].weight.grad.abs().sum() > 0
        count = optimizer.count
        with torch.no_grad():
            credit, memory, _ = meta(data, memory, progress)
        params, _, _ = module.distil(actor, optimizer, params, obs, native, dim_logp, credit, 3, create_graph=False)
        assert optimizer.count == count  # unrolls never touch the preconditioner
        params = {name: value.detach() for name, value in params.items()}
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


def test_student_step_is_linear_in_the_credit_at_a_credit_independent_scale(module):
    """The probe preconditioner does not see the credit, so a 10x credit gives a 10x first step (below the clip)."""
    torch.manual_seed(8)
    actor, params = make_student(module, 17, 6, torch.float64)
    obs = torch.randn(24, 2, 17, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        alpha, beta = module.beta_parameters(actor(obs))
        native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
        old = torch.distributions.Beta(alpha, beta).log_prob(native)
    optimizer = module.StudentAdam(params, 0.0024, max_norm=1e9)
    optimizer.probe(actor, params, obs, native, 10)
    credit = 1e-3 * torch.randn(24, 2, 6, device="cuda", dtype=torch.float64)
    moves = []
    for scale in (1.0, 10.0):
        new, _, _ = module.distil(actor, optimizer, params, obs, native, old, scale * credit, 1, create_graph=False)
        raw = {name: params[name] - new[name].detach() for name in params}
        moves.append(torch.cat([value.flatten() for value in raw.values()]))
    cosine = torch.nn.functional.cosine_similarity(moves[0], moves[1], dim=0)
    assert cosine > 0.999 and 9.0 < moves[1].norm() / moves[0].norm() < 11.0


def test_probe_folds_independent_unit_credit_gradients(module):
    """Each probe step is the squared gradient of 2 * mean_i sum_d s_id log pi_d(a_i) under its own sign draw."""
    actor, params = make_student(module, 17, 6, torch.float64)
    obs = torch.randn(8, 3, 17, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        alpha, beta = module.beta_parameters(actor(obs))
        native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
    optimizer = module.StudentAdam(params, 0.0024)
    torch.manual_seed(5)
    optimizer.probe(actor, params, obs, native, 2)
    torch.manual_seed(5)
    signs = torch.randint(0, 2, (2, *native.shape), device="cuda").mul(2).sub(1).double()
    b2 = optimizer.betas[1]
    expected = {name: torch.zeros_like(value) for name, value in params.items()}
    for draw in signs:
        leaves = {name: value.detach().requires_grad_() for name, value in params.items()}
        alpha, beta = module.beta_parameters(torch.func.functional_call(actor, leaves, (obs,)))
        loss = 2.0 * (draw * torch.distributions.Beta(alpha, beta).log_prob(native)).sum(-1).mean()
        for name, g in zip(leaves, torch.autograd.grad(loss, list(leaves.values()))):
            expected[name] = b2 * expected[name] + (1.0 - b2) * g.square()
    assert not torch.equal(signs[0], signs[1])
    for name in params:
        torch.testing.assert_close(optimizer.v[name], expected[name])


def test_global_log_scale_multiplies_the_credit(module):
    """exp(log_scale) scales the whole credit, and log_scale gets a meta-gradient through it."""
    torch.manual_seed(4)
    actor, _ = make_student(module, 17, 6)
    meta = module.MetaTarget(16, 32, 1.0, 0.005).cuda()
    _, data = make_data(module, actor, 32, 3, 17)
    memory, progress = torch.zeros(1, 32, device="cuda"), torch.tensor(0.0, device="cuda")
    base, _, _ = meta(data, memory, progress)
    with torch.no_grad():
        meta.log_scale.fill_(0.7)
    scaled, _, _ = meta(data, memory, progress)
    torch.testing.assert_close(scaled, base * torch.tensor(0.7).exp().item())
    scaled.square().sum().backward()
    assert meta.log_scale.grad is not None and meta.log_scale.grad.abs() > 0
