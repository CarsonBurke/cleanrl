import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cleanrl.shared.linear_scan import reverse_linear_scan_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
SCRIPT = Path(__file__).resolve().parents[1] / "cleanrl/meta_target/ppo_continuous_action_meta_target_v4.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("meta_target_v4", SCRIPT)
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


@pytest.mark.parametrize("objective,bmg_steps", [("pg", 1), ("bmg", 1), ("bmg", 2)])
def test_three_meta_cycles_give_finite_rule_gradients(module, objective, bmg_steps):
    """Rule forward -> distil -> next rollout's meta-loss backward, with the memory carried between cycles."""
    torch.manual_seed(2)
    steps, envs, dims, obs_dim = 48, 3, 6, 17
    args = SimpleNamespace(bmg_steps=bmg_steps, update_epochs=3)
    zero = torch.zeros((), device="cuda")
    actor = module.ResidualMLP(obs_dim, 2 * dims, output_std=0.01).cuda()
    module.normalize_module(actor)
    meta = module.MetaTarget(16, 32, 1.0, 0.005).cuda()
    params = {name: p.detach().clone() for name, p in actor.named_parameters()}
    optimizer = module.DifferentiableAdam(params, 0.0024)
    pg_optimizer = module.DifferentiableAdam(params, 0.0024)
    memory = torch.zeros(1, 32, device="cuda")
    written = target_kl = None
    for cycle in range(3):
        obs, data = make_data(module, actor, steps, envs, obs_dim)
        progress = torch.tensor(cycle / 3.0, device="cuda")
        if written is not None:
            native, adv = data["native"], data["advantages"]
            a, b = module.beta_parameters(module.functional_call(actor, written, (obs,)))
            if objective == "pg":
                policy = torch.distributions.Beta(a, b)
                loss = (-(adv * policy.log_prob(native).sum(-1)).mean() - 0.01 * policy.entropy().sum(-1).mean()
                        + 0.01 * target_kl)
            else:
                moments = {name: m.clone() for name, m in optimizer.m.items()}
                count = optimizer.count
                pg_count = pg_optimizer.count
                target_a, target_b = module.bootstrap_target(actor, meta, optimizer, pg_optimizer, params,
                                                             memory.detach(), data, obs, adv, native, zero, progress,
                                                             args)
                assert pg_optimizer.count == pg_count + 1  # PG second moments persist across iterations
                assert optimizer.count == count  # the bootstrap ran on a copy of the student's Adam
                assert all(torch.equal(moments[name], optimizer.m[name]) for name in moments)
                assert not target_a.requires_grad
                loss = module.beta_kl(target_a, target_b, a, b).sum(-1).mean()
                assert loss > 0  # the policy-gradient step moves the target even before the rule has learned
            meta.zero_grad(set_to_none=True)
            loss.backward()
            grads = [p.grad for p in meta.parameters() if p.grad is not None]
            assert grads and all(g.isfinite().all() for g in grads)
            assert meta.out.weight.grad.abs().sum() > 0
            assert meta.embed[0].weight.grad.abs().sum() > 0  # no dead paths behind the head from the start
        target, memory, info = meta(data, memory.detach(), progress)
        target_kl = info["target_kl"]
        assert memory.shape == (1, 32)
        leaves = {name: value.detach().requires_grad_() for name, value in params.items()}
        written, _, _ = module.distil(actor, optimizer, leaves, obs.clone(), target, 3)
        params = {name: value.detach() for name, value in written.items()}
        optimizer.detach()
        with torch.no_grad():
            for name, parameter in actor.named_parameters():
                parameter.copy_(params[name])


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
