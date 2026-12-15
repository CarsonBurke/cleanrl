"""Independent checks on the delayed-write experiment."""

import torch

from scripts.write_arena.delay_v1 import backup, responses, toeplitz
from scripts.write_arena.delay_v2 import contract, purchase_value, unroll


def test_contract_matches_recurrent_gradient():
    torch.manual_seed(1)
    opts = dict(device="cuda", dtype=torch.float64)
    for delay in (1, 8, 24, 36):
        n = 64
        t = n + delay
        a = (torch.nn.init.orthogonal_(torch.empty(40, 40, **opts)) * .97).requires_grad_()
        b, c = [torch.randn(40, **opts, requires_grad=True) for _ in range(2)]
        x = torch.randn(16, n, **opts)
        y = torch.randn_like(x)
        actual = unroll(torch.nn.functional.pad(x, (0, delay)), a, b, c)[:, delay:]
        ref = torch.autograd.grad((actual-y).square().mean(), (a,b,c))
        with torch.no_grad():
            idx = torch.arange(n, device="cuda")
            lag = (idx[None, :] + delay - idx[:, None]).clamp_min(-1)
            forward = responses(a.T, b, t)
            pred = x @ toeplitz(c @ forward, lag)
            torch.testing.assert_close(actual, pred, atol=1e-10, rtol=1e-10)
            jac = torch.zeros_like(forward)
            for _ in range(t):
                jac = backup(a, c, jac)
            torch.testing.assert_close(jac, responses(a, c, t), atol=1e-10, rtol=1e-10)
            cross = (x.T @ (pred-y)) * (2/y.numel())
            coeff = torch.stack([cross[lag == j].sum() for j in range(t)])
            for g, expected in zip(contract(forward, jac, coeff), ref):
                torch.testing.assert_close(g, expected, atol=1e-10, rtol=1e-10)


def test_randomized_credit_with_interference():
    # Exact population at p=.5. Each purchase yields .8 on its own and
    # loses .4 if both occur, so either marginal is .8 - .4/2 = .6.
    buy = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], device="cuda")
    scores = .8 * buy - .2 * buy.prod(1, keepdim=True)
    # Undo the sample covariance correction for exhaustive enumeration.
    estimate = purchase_value(buy, scores, .5) * 3/4
    torch.testing.assert_close(estimate, estimate.new_tensor(.6))
