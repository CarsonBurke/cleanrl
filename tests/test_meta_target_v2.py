import importlib.util
from pathlib import Path

import pytest
import torch

from cleanrl.shared.linear_scan import reverse_linear_scan_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
SCRIPT = Path(__file__).resolve().parents[1] / "cleanrl/meta_target/ppo_continuous_action_meta_target_v2.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("meta_target_v2", SCRIPT)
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


def test_two_meta_cycles_give_finite_rule_gradients(module):
    """Rule forward -> distil -> next rollout's -A log pi backward, twice, with the memory carried between them."""
    torch.manual_seed(2)
    steps, envs, dims, obs_dim = 48, 3, 6, 17
    actor = module.ResidualMLP(obs_dim, 2 * dims, output_std=0.01).cuda()
    module.normalize_module(actor)
    meta = module.MetaTarget(16, 32, 0.1).cuda()
    params = {name: p.detach().clone() for name, p in actor.named_parameters()}
    optimizer = module.DifferentiableAdam(params, 0.0024)
    memory = torch.zeros(1, 32, device="cuda")
    written = None
    for cycle in range(3):
        obs = torch.randn(steps, envs, obs_dim, device="cuda")
        with torch.no_grad():
            logits = actor(obs)
            alpha, beta = module.beta_parameters(logits)
            native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
        adv = torch.randn(steps, envs, device="cuda")
        flags = (torch.rand(steps, envs, device="cuda") < 0.05).float()
        if written is not None:
            a, b = module.beta_parameters(module.functional_call(actor, written, (obs,)))
            loss = -(adv * torch.distributions.Beta(a, b).log_prob(native).sum(-1)).mean()
            meta.zero_grad(set_to_none=True)
            loss.backward()
            grads = [p.grad for p in meta.parameters() if p.grad is not None]
            assert grads and all(g.isfinite().all() for g in grads)
            assert meta.out.weight.grad.abs().sum() > 0
        data = {"logits": logits, "native": native, "advantages": adv, "raw_advantages": adv, "deltas": adv,
                "values": adv, "next_values": adv, "rewards": adv, "terminations": torch.zeros_like(flags),
                "truncations": flags, "dim_logp": torch.distributions.Beta(alpha, beta).log_prob(native)}
        target, memory, _ = meta(data, memory.detach(), torch.tensor(cycle / 3.0, device="cuda"))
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
