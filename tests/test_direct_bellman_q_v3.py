import pytest
import torch

from cleanrl.ppo_continuous_action_direct_bellman_q_v3 import (
    fit_advantage,
    moment_gradient,
)
from cleanrl.shared.sampling import mode_beta_concentrations

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_expected_quadratic_gradient():
    torch.manual_seed(1)
    logits = (
        4 * torch.randn(1024, 12, device="cuda", dtype=torch.float64)
    ).requires_grad_()
    linear, quadratic = torch.randn_like(logits).chunk(2, 1)
    policy = torch.distributions.Beta(
        *mode_beta_concentrations(logits, "softplus"), validate_args=False
    )
    shift = policy.mean - policy.mean.detach()
    variance = policy.variance.detach()
    objective = linear * shift / variance.sqrt() + quadratic * (
        (policy.variance + shift.square()) / variance - 1
    )
    (ref,) = torch.autograd.grad(objective.sum(), logits)
    torch.testing.assert_close(
        moment_gradient(logits, linear, quadratic), ref, atol=1e-11, rtol=1e-11
    )


def test_fit_recovers_state_dependent_action_gradient():
    torch.manual_seed(1)
    logits = torch.randn(8192, 12, device="cuda")
    basis = torch.randn(8192, 8, device="cuda")
    coefficients = basis @ torch.randn(8, 12, device="cuda")
    policy = torch.distributions.Beta(
        *mode_beta_concentrations(logits, "softplus"), validate_args=False
    )
    actions = policy.sample()
    z = (actions - policy.mean) / policy.stddev
    target = (coefficients * torch.cat((z, z.square() - 1), 1)).sum(1)
    grad, error, code = fit_advantage(basis, logits, actions, target, 1e-6)
    assert not code and error.std() < 1e-4
    torch.testing.assert_close(
        grad, moment_gradient(logits, *coefficients.chunk(2, 1)), atol=2e-5, rtol=2e-5
    )
