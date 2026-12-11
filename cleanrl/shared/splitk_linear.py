"""Linear layer whose weight gradient is a deterministic split-K reduction.

Why
---
A full-batch PPO update on a 64-wide MLP produces weight-gradient GEMMs of
shape (out, B) @ (B, in) with out, in <= 64 and B = 16384. BLAS assigns one
or two output tiles to such a product, so a single compute unit walks the
whole 16k-long reduction: on the ROCm R9700 each costs 0.4-0.9 ms, and the 14
of them were ~8 of the ~9.2 ms per update (``scripts/benchmark_sepclip_update.py``).
Reducing over ``chunks`` independent row blocks with one batched GEMM and a
fixed-order sum spreads that work across the device: ~7-10x faster per GEMM.

Semantics
---------
The input gradient is exactly ``F.linear``'s, and so is the forward without a
bias (with one, the bias is a separate add rather than ``addmm``'s epilogue).
The weight and bias gradients are mathematically identical but sum in a
different (fixed, deterministic) order, so values differ from the BLAS result
at FP32 rounding level. Same seed -> same run, bit for bit; versus unsplit BLAS, learning is
equivalent up to rounding-order chaos, not bit-identical.
"""

import torch


class _SplitKLinear(torch.autograd.Function):
    @staticmethod
    def forward(x, weight, bias, chunks):
        out = x @ weight.t()
        return out if bias is None else out + bias

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, weight, bias, chunks = inputs
        ctx.save_for_backward(x, weight)
        ctx.chunks = chunks
        ctx.has_bias = bias is not None

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad_x = grad_w = grad_b = None
        if ctx.needs_input_grad[0]:
            grad_x = grad @ weight
        rows = x.shape[0]
        chunks = ctx.chunks if rows % ctx.chunks == 0 else 1
        if ctx.needs_input_grad[1]:
            g = grad.reshape(chunks, rows // chunks, grad.shape[-1])
            xs = x.reshape(chunks, rows // chunks, x.shape[-1])
            grad_w = torch.bmm(g.transpose(1, 2), xs).sum(0)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = grad.reshape(chunks, rows // chunks, grad.shape[-1]).sum(1).sum(0)
        return grad_x, grad_w, grad_b, None


def splitk_linear(x, weight, bias=None, chunks=64):
    """``F.linear`` for 2-D ``x`` with a ``chunks``-way split-K weight gradient."""
    if x.dim() != 2:
        raise ValueError("splitk_linear expects a 2-D (rows, features) input")
    if chunks == 0:
        return torch.nn.functional.linear(x, weight, bias)
    if chunks < 1:
        raise ValueError("chunks must be non-negative")
    return _SplitKLinear.apply(x, weight, bias, int(chunks))
