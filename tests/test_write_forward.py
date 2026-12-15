"""Differentiation checks independent of whether a trained model scores well."""
import torch

from scripts.write_arena.forward_v1 import BIAS, BUY, D, READ, Sensitivity, online, reference
from scripts.write_arena.rotation_v1 import change, data, initial, logit


def test_fast_sensitivity_matches_exact_one_write_and_direct_read():
    torch.manual_seed(1)
    w = initial().double().detach().expand(5, -1, -1).clone().requires_grad_()
    with torch.no_grad():
        w[:, BIAS].normal_(0, .25)
    x = w.new_tensor([-1., 0., 1., .25, -.75])
    trace = Sensitivity(w)
    with torch.no_grad():
        trace.propagate(w, x)
    after = w + change(w, x)
    v = torch.randn_like(after[:, BIAS])
    exact, = torch.autograd.grad((v*after[:, BIAS]).sum(), w)
    torch.testing.assert_close((v[:, None] @ trace.s).squeeze(1), exact.flatten(1), atol=1e-11, rtol=1e-11)
    trace = Sensitivity(w)
    for row, out in ((BUY, logit(w)), (READ, (w[:, BIAS, :D]*w[:, READ, :D]).sum(1))):
        exact, = torch.autograd.grad(out.sum(), w)
        torch.testing.assert_close(trace.read(w, row), exact.flatten(1))


def test_reordered_score_credit_exact_if_only_fast_row_changes():
    torch.manual_seed(1)
    w = initial().detach().double()
    # At -1000 sigmoid and its derivative are zero in float64, making the
    # identity approximation on every slow row exact for this control.
    w[:BIAS, -1] = -1000.
    w[BIAS+1:, -1] = -1000.
    y, u = data(8)
    for sampled in (True, False):
        args = (w, y.double(), u.double(), 24, sampled)
        exact, score = reference(*args)
        approx, actual = online(*args)
        torch.testing.assert_close(score, actual, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(approx, exact, atol=1e-9, rtol=1e-9)
