"""Fixed-feature window statistics for shared-design randomized least squares.

All tensors use FP32. The caller owns the feature definition, slot order and
prior. A slot replacement must contain the full rollout for that slot.
"""

from contextlib import contextmanager

import torch


@contextmanager
def full_precision():
    """Disable autocast and TF32 for Gram, moments and linear algebra."""
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.autocast("cuda", enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(previous)


class WindowGram:
    """One full-precision GEMM per rollout, including after the window wraps.

    Periodic rebasing bounds drift from adding and subtracting FP32 blocks.
    With rebase_every=1, sum the cached blocks on every update.
    """

    def __init__(self, slots, features, device, *, rebase_every=1):
        if min(slots, features, rebase_every) < 1:
            raise ValueError("slots, features and rebase_every must be positive")
        self.blocks = torch.zeros(slots, features, features, device=device, dtype=torch.float32)
        self.gram = torch.zeros_like(self.blocks[0])
        self.rebase_every = rebase_every
        self.updates = 0

    @torch.no_grad()
    def replace(self, slot, psi):
        if psi.dtype != torch.float32 or psi.ndim != 2 or psi.shape[1] != self.gram.shape[0]:
            raise ValueError("expected an FP32 rollout matrix with one column per feature")
        with full_precision():
            block = self.blocks[slot]
            rebase = (self.updates + 1) % self.rebase_every == 0
            if not rebase:
                self.gram.sub_(block)
            torch.mm(psi.T, psi, out=block)
            if rebase:
                torch.sum(self.blocks, dim=0, out=self.gram)
            else:
                self.gram.add_(block)
            self.updates += 1
            return self.gram


def spectral_solve(gram, rhs, prior, ridge, rank_floor):
    """Inputs rhs and prior are [features, samples]. Keep prior in unresolved directions."""
    with full_precision():
        values, vectors = torch.linalg.eigh(gram)
        keep = values > rank_floor * values[-1].clamp_min(0)
        projected = vectors.T @ rhs
        initial = vectors.T @ prior
        coeff = (projected + ridge * initial) / (values.clamp_min(0)[:, None] + ridge)
        return vectors @ torch.where(keep[:, None], coeff, initial), keep.sum()


def ridge_solve(gram, rhs, prior, ridge):
    """Unthresholded ridge only. Cholesky does not enforce a spectral rank floor."""
    with full_precision():
        matrix = gram.clone()
        matrix.diagonal().add_(ridge)
        factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs + ridge * prior, factor)
