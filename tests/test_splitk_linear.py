"""split-K linear: exact forward/input gradient, reordered but equivalent weight gradient."""

import pytest
import torch
import torch.nn.functional as F

from cleanrl.shared.splitk_linear import splitk_linear

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def _case(rows, bias, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, 17, device="cuda", generator=generator)
    weight = torch.randn(43, 17, device="cuda", generator=generator)
    b = torch.randn(43, device="cuda", generator=generator) if bias else None
    grad = torch.randn(rows, 43, device="cuda", generator=generator)
    return x, weight, b, grad


def _grads(fn, x, weight, b, grad):
    leaves = [t.detach().requires_grad_() for t in (x, weight) + ((b,) if b is not None else ())]
    out = fn(*leaves) if b is not None else fn(leaves[0], leaves[1], None)
    out.backward(grad)
    return out.detach(), [t.grad for t in leaves]


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("rows, chunks", [(16384, 64), (1000, 64), (256, 1)])
def test_matches_linear(bias, rows, chunks):
    x, weight, b, grad = _case(rows, bias)
    expected_out, expected = _grads(F.linear, x, weight, b, grad)
    actual_out, actual = _grads(lambda *a: splitk_linear(*a, chunks=chunks), x, weight, b, grad)
    torch.testing.assert_close(actual_out, expected_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)  # input grad: same GEMM
    for got, want in zip(actual[1:], expected[1:]):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-3)


def test_weight_gradient_is_deterministic():
    x, weight, b, grad = _case(16384, True, seed=3)
    runs = [_grads(lambda *a: splitk_linear(*a, chunks=64), x, weight, b, grad)[1] for _ in range(3)]
    for other in runs[1:]:
        for got, want in zip(other, runs[0]):
            assert torch.equal(got, want)


def test_skips_unneeded_input_gradient_and_rejects_non_matrix_input():
    x, weight, _, grad = _case(512, False)
    weight = weight.requires_grad_()
    splitk_linear(x, weight, chunks=8).backward(grad)
    assert x.grad is None and weight.grad is not None
    with pytest.raises(ValueError):
        splitk_linear(x.unsqueeze(0), weight)


def test_disabled_splitk_uses_original_linear():
    x, weight, bias, grad = _case(64, True)
    out, grads = _grads(lambda *args: splitk_linear(*args, chunks=0), x, weight, bias, grad)
    expected, reference = _grads(F.linear, x, weight, bias, grad)
    assert torch.equal(out, expected)
    assert all(torch.equal(a, b) for a, b in zip(grads, reference))
    with pytest.raises(ValueError, match="non-negative"):
        splitk_linear(x, weight, chunks=-1)
