import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cleanrl.shared.linear_scan import reverse_linear_scan_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
SCRIPT = Path(__file__).resolve().parents[1] / "cleanrl/meta_target/ppo_continuous_action_meta_target_v5.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("meta_target_v5", SCRIPT)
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


def test_untrained_teacher_shifts_targets_at_noise_level(module):
    """No built-in rule: the untrained target is the policy plus a small random shift, which gives the student's Adam
    a real gradient scale from the first update (a zero shift leaves v ~ 0 and the meta-gradient degenerate)."""
    torch.manual_seed(4)
    actor = module.ResidualMLP(17, 12, output_std=0.01).cuda()
    module.normalize_module(actor)
    meta = module.MetaTarget(16, 32, 1.0, 0.005).cuda()
    obs, data = make_data(module, actor, 32, 3, 17)
    _, _, info = meta(data, torch.zeros(1, 32, device="cuda"), torch.tensor(0.0, device="cuda"))
    assert 0 < info["target_kl"] < 1e-2
    assert 1e-3 < info["move"].square().mean().sqrt() < 0.1


@pytest.mark.parametrize("meta_objective,head", [("pg", "free"), ("bmg", "free"), ("pg", "basis")])
def test_split_meta_steps_give_finite_rule_gradients(module, meta_objective, head):
    """One teacher forward, K held-out splits backpropagated through a shared graph, then a graph-free update."""
    torch.manual_seed(2)
    steps, envs, dims, obs_dim, splits = 48, 4, 6, 17, 2
    zero = torch.zeros((), device="cuda")
    actor = module.ResidualMLP(obs_dim, 2 * dims, output_std=0.01).cuda()
    module.normalize_module(actor)
    meta = module.MetaTarget(16, 32, 1.0, 0.005, head).cuda()
    params = {name: p.detach().clone() for name, p in actor.named_parameters()}
    optimizer = module.DifferentiableAdam(params, 0.0024)
    pg_optimizer = module.DifferentiableAdam(params, 0.0024)
    memory = torch.zeros(1, 32, device="cuda")
    for cycle in range(2):
        obs, data = make_data(module, actor, steps, envs, obs_dim)
        native, adv, old_logp = data["native"], data["advantages"], data["dim_logp"].sum(-1)
        alpha_old, beta_old = module.beta_parameters(data["logits"])
        progress = torch.tensor(cycle / 2.0, device="cuda")
        target, _, _ = meta(data, memory, progress)
        groups = torch.randperm(envs, device="cuda").view(splits, -1)
        meta.zero_grad(set_to_none=True)
        count, moments = optimizer.count, {name: m.clone() for name, m in optimizer.m.items()}
        for k in range(splits):
            held, train = groups[k], groups[1 - k]
            leaves = {name: value.detach().requires_grad_() for name, value in params.items()}
            trial, _, _ = module.distil(actor, optimizer.clone(), leaves, obs[:, train],
                                        (target[0][:, train], target[1][:, train]), 3)
            objective, alpha, beta = module.surrogate(actor, trial, obs[:, held], native[:, held],
                                                      old_logp[:, held], adv[:, held], zero)
            loss = module.beta_kl(alpha_old[:, held], beta_old[:, held], alpha, beta).sum(-1).mean()
            if meta_objective == "pg":
                loss = loss + objective
            else:
                ta, tb = module.bootstrap_target(actor, pg_optimizer, trial, obs[:, held], native[:, held],
                                                 old_logp[:, held], adv[:, held], zero)
                assert not ta.requires_grad
                distance = module.beta_kl(ta, tb, alpha, beta).sum(-1).mean()
                assert distance > 0
                loss = loss + distance
            (loss / splits).backward(retain_graph=k < splits - 1)
        assert optimizer.count == count and all(torch.equal(moments[n], optimizer.m[n]) for n in moments)
        grads = [p.grad for p in meta.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        assert meta.out.weight.grad.abs().sum() > 0 and meta.embed[0].weight.grad.abs().sum() > 0
        with torch.no_grad():
            target, memory, _ = meta(data, memory, progress)
        params, _, _ = module.distil(actor, optimizer, params, obs, target, 3, create_graph=False)
        params = {name: value.detach() for name, value in params.items()}
        assert optimizer.count == count + 3
        with torch.no_grad():
            for name, parameter in actor.named_parameters():
                parameter.copy_(params[name])


def test_basis_head_moves_within_its_directions(module):
    """--head basis: each step's shift is a combination of the unit, score and natural-score directions."""
    torch.manual_seed(5)
    actor = module.ResidualMLP(17, 12, output_std=0.01).cuda()
    module.normalize_module(actor)
    meta = module.MetaTarget(16, 32, 1.0, 0.005, "basis").cuda()
    with torch.no_grad():
        meta.out.weight.zero_()
        meta.out.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.3], device="cuda"))  # natural direction only
    obs, data = make_data(module, actor, 8, 2, 17)
    _, _, info = meta(data, torch.zeros(1, 32, device="cuda"), torch.tensor(0.0, device="cuda"))
    step, q, _ = module.natural_score(data["logits"], data["native"])
    torch.testing.assert_close(info["move"], 0.3 * step / torch.sqrt(1.0 + q)[..., None])


def test_bregman_distillation_has_the_reverse_kl_gradient(module):
    generator = torch.Generator(device="cuda").manual_seed(3)
    alpha, beta, alpha_hat, beta_hat = (1.0 + 4.0 * torch.rand(32, 6, device="cuda", dtype=torch.float64,
                                                              generator=generator) for _ in range(4))
    a1, b1 = alpha.clone().requires_grad_(), beta.clone().requires_grad_()
    a2, b2 = alpha.clone().requires_grad_(), beta.clone().requires_grad_()
    module.bregman_distillation(a1, b1, alpha_hat, beta_hat).sum().backward()
    module.beta_kl(a2, b2, alpha_hat, beta_hat).sum().backward()
    torch.testing.assert_close(a1.grad, a2.grad, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(b1.grad, b2.grad, rtol=1e-10, atol=1e-12)


def test_fresh_moment_step_follows_the_gradient_not_the_momentum(module):
    params = {"w": torch.zeros(4, device="cuda")}
    optimizer = module.DifferentiableAdam(params, 0.1, max_norm=1e9)
    for _ in range(5):
        params, _ = optimizer.step(params, {"w": torch.tensor([1.0, 1.0, -1.0, 2.0], device="cuda")})
    grad = torch.tensor([-1.0, 1.0, 1.0, 0.0], device="cuda")
    new, _ = optimizer.step(params, {"w": grad}, fresh_moment=True)
    v_hat = optimizer.v["w"] / (1.0 - 0.999 ** optimizer.count)
    torch.testing.assert_close(params["w"] - new["w"], 0.1 * grad / (v_hat.sqrt() + 1e-5))


def test_clip_higher_surrogate_stops_pushing_outside_its_asymmetric_range(module):
    """d/dr of the clipped objective: -A inside (1 - 0.2, 1 + 0.28), and 0 once r is past the side A pushes it to."""
    ratio = torch.tensor([1.1, 1.25, 1.3, 0.85, 0.75, 0.75], device="cuda", requires_grad=True)
    adv = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, 1.0], device="cuda")
    clipped = ratio.clamp(0.8, 1.28)
    (-torch.minimum(adv * ratio, adv * clipped)).sum().backward()
    torch.testing.assert_close(ratio.grad, torch.tensor([-1.0, -1.0, 0.0, 1.0, 0.0, -1.0], device="cuda"))
