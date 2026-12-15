"""ROCm tests for the per-draw FP64 Bellman normal equations."""
import pytest
import torch

from cleanrl.shared.rlsvi_sparse import SolveStats, assemble, solve_draws
from cleanrl.shared.runtime import configure_runtime


@pytest.mark.parametrize("ridge", [1e-6, 0.1])
def test_repeated_indices_match_dense_design(ridge):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    draws, rows, dim = 3, 256, 80
    index = torch.randint(0, dim - 5, (draws, rows, 24), device="cuda", dtype=torch.int32)
    index[:, :, 12:18] = index[:, :, :6]
    values = torch.randn(index.shape, device="cuda", dtype=torch.float64)
    values[:, :32, 12:18] = -values[:, :32, :6]
    y = torch.randn(draws, rows, device="cuda", dtype=torch.float64)
    prior = torch.randn(draws, dim, device="cuda", dtype=torch.float64)
    design = values.new_zeros(draws, rows, dim).scatter_add_(2, index.long(), values)
    gram, rhs = assemble(index, values, y, dim)
    expected_gram = design.mT @ design
    expected_rhs = (design.mT @ y.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(gram, expected_gram.tril(), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(rhs, expected_rhs, atol=1e-10, rtol=1e-10)
    expected_gram.diagonal(dim1=1, dim2=2).add_(ridge)
    result, _ = solve_draws(gram, rhs, prior, ridge)
    torch.testing.assert_close((expected_gram @ result[..., None]).squeeze(-1),
                               expected_rhs + ridge * prior, atol=1e-9, rtol=1e-9)
    assert torch.equal(result[:, -5:], prior[:, -5:])


def test_active_different_support_and_empty_draw():
    torch.manual_seed(1)
    design = torch.randn(3, 90, 60, device="cuda", dtype=torch.float64)
    design[0].zero_()
    design[1, :, 1::2] = 0
    design[2, :, ::3] = 0
    gram = (design.mT @ design).tril()
    rhs = (design.mT @ torch.randn(3, 90, 1, device="cuda", dtype=torch.float64)).squeeze(-1)
    prior = torch.randn_like(rhs)
    result, _ = solve_draws(gram, rhs, prior, 1e-6)
    projected = (design.mT @ (design @ result[..., None])).squeeze(-1)
    torch.testing.assert_close(projected, rhs + 1e-6 * (prior - result), atol=1e-9, rtol=1e-9)
    untouched = gram.diagonal(dim1=-2, dim2=-1) == 0
    assert torch.equal(result[untouched], prior[untouched])


def test_checked_retries_and_refinement(monkeypatch):
    gram = torch.eye(3, device="cuda", dtype=torch.float64)[None]
    rhs = torch.ones(1, 3, device="cuda", dtype=torch.float64)
    stats = SolveStats()
    original = torch.linalg.cholesky_ex
    count = 0

    def intermittent(matrix):
        nonlocal count
        count += 1
        if count == 1:
            return matrix, 1
        return original(matrix * 1.00001)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", intermittent)
    solution, _ = solve_draws(gram, rhs, rhs, 0.1, stats=stats)
    torch.testing.assert_close(solution, rhs, atol=1e-10, rtol=0)
    assert stats.failures == stats.retries == 1 and stats.refinements > 0
    assert stats.max_residual <= 1e-10


@pytest.mark.parametrize("pivot", [0, 1])
def test_checked_raises_on_persistent_fault(monkeypatch, pivot):
    gram = torch.eye(3, device="cuda", dtype=torch.float64)[None]
    rhs = torch.ones(1, 3, device="cuda", dtype=torch.float64)
    stats = SolveStats()
    monkeypatch.setattr(torch.linalg, "cholesky_ex", lambda matrix: (matrix * 2.0, pivot))
    with pytest.raises(FloatingPointError, match="after 3 attempts"):
        solve_draws(gram, rhs, rhs, 0.1, stats=stats)
    assert stats.failures == 3 and stats.retries == 2


@pytest.mark.parametrize("missing_edges", [False, True])
def test_block_cg_with_independent_full_system_check(missing_edges):
    from cleanrl.shared.rlsvi_sparse import solve_cg_checked

    torch.manual_seed(1)
    draws, rows, cells, block = 3, 2048, 8, 4
    dim = cells * block
    cell = torch.randint(cells - 1, (rows,), device="cuda")
    successor = (cell + 1) % (cells - 1)
    columns = torch.arange(block, device="cuda")
    idx = torch.cat((cell[:, None]*block + columns, successor[:, None]*block + columns), dim=1)
    values = torch.randn(draws, rows, 2 * block, device="cuda", dtype=torch.float64)
    y = torch.randn(draws, rows, device="cuda", dtype=torch.float64)
    gram, rhs = assemble(idx.expand(draws, -1, -1), values, y, dim)
    prior = torch.randn_like(rhs)
    stats = SolveStats()
    result, count = solve_cg_checked(gram, rhs, prior, 1e-5, cell, cell if missing_edges else successor, block,
                                     torch.randn_like(prior), True, stats=stats)
    expected, expected_count = solve_draws(gram, rhs, prior, 1e-5, True)
    torch.testing.assert_close(result, expected, atol=1e-9, rtol=1e-9)
    assert torch.equal(result[:, -block:], prior[:, -block:])
    assert count == pytest.approx(expected_count)
    assert stats.cg_iterations > 0 and stats.cg_fallbacks == int(missing_edges)
    assert stats.max_residual <= 1e-10
