"""FP64 normal equations for sparse, per-draw Bellman residuals on ROCm."""

import torch
import triton
import triton.language as tl


@triton.jit
def _accumulate(index, value, y, gram, rhs, rows, DIM: tl.constexpr, NZ: tl.constexpr, TILE: tl.constexpr):
    # Emit only the lower triangle required by potrf. Compare *indices*, not
    # positions: when s and s' share a cell, diagonal entries need both cross terms.
    row = tl.program_id(0)
    draw = tl.program_id(1)
    offset = draw * rows + row
    lane = tl.arange(0, TILE)
    col = tl.load(index + offset * NZ + lane, lane < NZ, 0).to(tl.int32)
    x = tl.load(value + offset * NZ + lane, lane < NZ, 0.).to(tl.float64)
    target = tl.load(y + offset).to(tl.float64)
    tl.atomic_add(rhs + draw * DIM + col, x * target, mask=x != 0., sem="relaxed")
    dest = (draw * DIM + col[:, None]) * DIM + col[None, :]
    prod = x[:, None] * x[None, :]
    tl.atomic_add(gram + dest, prod, mask=(col[:, None] >= col[None, :]) & (prod != 0.), sem="relaxed")


def assemble(index, value, y, dim):
    """[draw,row,entry] design to lower-triangular Gram storage and RHS.

    The feature encoder supplies device indices in [0, dim). Multiple entries
    in a row may share a column, including both halves of a Bellman difference.
    """
    if index.dtype not in (torch.int32, torch.int64) or not index.is_cuda:
        raise ValueError("expected GPU integer indices")
    if index.device != value.device or index.device != y.device:
        raise ValueError("design and targets must be on the same GPU")
    draws, rows, nz = index.shape
    if value.shape != index.shape or y.shape != (draws, rows):
        raise ValueError("sparse entries or target shape mismatch")
    if max(draws * dim * dim, index.numel()) >= 2**31:
        raise ValueError("split draws to stay within int32 address offsets")
    gram = torch.zeros(draws, dim, dim, device=index.device, dtype=torch.float64)
    rhs = torch.zeros(draws, dim, device=index.device, dtype=torch.float64)
    _accumulate[(rows, draws)](index.contiguous(), value.contiguous(), y.contiguous(), gram, rhs, rows,
                               dim, nz, triton.next_power_of_2(nz))
    return gram, rhs


class SolveStats:
    """Per-refit diagnostics across all draw groups."""
    def __init__(self):
        self.retries = 0
        self.failures = 0
        self.refinements = 0
        self.max_residual = 0.0
        self.cg_iterations = 0
        self.cg_fallbacks = 0

    def scalars(self):
        return {f"solver/{name}": value for name, value in vars(self).items()}


def _checked_cholesky(matrix, target, stats, *, attempts=3, tolerance=1e-10):
    """Require a small true FP64 residual even if potrf reports success."""
    scale = target.norm().clamp_min(torch.finfo(torch.float64).tiny)
    reason = ""
    for attempt in range(attempts):
        if attempt:
            stats.retries += 1
        factor, info = torch.linalg.cholesky_ex(matrix.clone() if attempt else matrix)
        pivot = int(info)
        if pivot:
            reason = f"pivot {pivot}"
        else:
            solution = torch.cholesky_solve(target[:, None], factor).squeeze(1)
            for iteration in range(3):
                residual = target - matrix @ solution
                error = float(residual.norm() / scale)
                if error <= tolerance:
                    stats.max_residual = max(stats.max_residual, error)
                    return solution, factor
                reason = f"relative residual {error:.4g}"
                if iteration < 2:
                    solution.add_(torch.cholesky_solve(residual[:, None], factor).squeeze(1))
                    stats.refinements += 1
        stats.failures += 1
    raise FloatingPointError(f"FP64 posterior solve failed after {attempts} attempts ({reason}), {stats.scalars()}")


def solve_draws(gram, rhs, prior, lam, diagnose=False, *, stats=None):
    """Solve each draw independently on active columns. Unobserved coordinates retain the prior."""
    if stats is None:
        stats = SolveStats()
    weights, constrained = prior.double().clone(), 0.0
    for k in range(gram.shape[0]):
        cols = torch.nonzero(gram[k].diagonal() > 0).flatten()
        if not cols.numel():
            continue
        matrix = gram[k][cols[:, None], cols[None, :]]
        matrix.add_(matrix.tril(-1).T)
        matrix.diagonal().add_(lam)
        target = rhs[k, cols] + lam * weights[k, cols]
        solution, factor = _checked_cholesky(matrix, target, stats)
        weights[k, cols] = solution
        if diagnose and k == 0:
            constrained = float(cols.numel() - lam * torch.cholesky_inverse(factor).diagonal().sum())
    return weights, constrained


def block_cg(gram, rhs, prior, ridge, cell, successor, block, initial, limit=96):
    """FP64 block-Jacobi PCG with the same cell edges for every draw."""
    if limit <= 0 or limit % 8:
        raise ValueError("the CG limit must be a positive multiple of eight")
    draws, dim = rhs.shape
    cells = dim // block
    blocks = gram.view(draws, cells, block, cells, block).transpose(2, 3)
    ids = torch.arange(cells, device=gram.device)
    diagonal = blocks[:, ids, ids]
    diagonal.add_(diagonal.tril(-1).mT)
    diagonal.diagonal(dim1=-2, dim2=-1).add_(ridge)
    lower, info = torch.linalg.cholesky_ex(diagonal)
    if bool(info.any()):
        return initial, 0, float("inf")
    eye = torch.eye(block, device=gram.device, dtype=gram.dtype)
    inverse = torch.cholesky_solve(eye.expand_as(lower), lower)
    linked = torch.zeros(cells, cells, dtype=torch.bool, device=gram.device)
    # Every transition sharing an edge writes the same flag.
    edges = torch.maximum(cell, successor) * cells + torch.minimum(cell, successor)
    linked.view(-1).scatter_(0, edges, True)
    linked.fill_diagonal_(False)
    i, j = linked.nonzero(as_tuple=True)
    off = blocks[:, i, j]

    def apply(x):
        ans = diagonal @ x
        ans.index_add_(1, i, off @ x[:, j])
        ans.index_add_(1, j, off.mT @ x[:, i])
        return ans

    def dot(x, y):
        return (x * y).sum((1, 2, 3), keepdim=True)

    target = (rhs + ridge * prior.double()).view(draws, cells, block, 1)
    active = gram.diagonal(dim1=-2, dim2=-1) > 0
    x = torch.where(active, initial.double(), prior.double()).view_as(target)
    r = target - apply(x)
    scale = dot(target, target).clamp_min(torch.finfo(torch.float64).tiny)
    p = inverse @ r
    rz = dot(r, p)
    for iteration in range(1, limit + 1):
        ap = apply(p)
        denom = dot(p, ap)
        alpha = torch.where(denom > 0, rz / denom, 0.)
        x += alpha * p
        r -= alpha * ap
        if iteration % 8 == 0:
            true = target - apply(x)
            error = float((dot(true, true) / scale).max().sqrt())
            if error <= 1e-10:
                break
        z = inverse @ r
        new = dot(r, z)
        p = z + torch.where(rz > 0, new / rz, 0.) * p
        rz = new
    return torch.where(active, x.view(draws, dim), prior.double()), iteration, error


def solve_cg_checked(gram, rhs, prior, ridge, cell, successor, block, initial, diagnose=False, *, stats):
    """Accept only a verified solution of the original full FP64 system."""
    fit, iterations, estimate = block_cg(gram, rhs, prior, ridge, cell, successor, block, initial)
    stats.cg_iterations += iterations
    if estimate <= 1e-10:
        # Independently check against the stored triangle. This also catches
        # incomplete edge lists and errors in the sparse matrix-vector product.
        x = fit.unsqueeze(-1)
        projected = (gram @ x + gram.mT @ x).squeeze(-1) - gram.diagonal(dim1=1, dim2=2) * fit
        target = rhs + ridge * prior.double()
        residual = projected + ridge * fit - target
        error = float((residual.norm(dim=1) / target.norm(dim=1).clamp_min(torch.finfo(torch.float64).tiny)).max())
        if error <= 1e-10:
            stats.max_residual = max(stats.max_residual, error)
            count = 0.0
            if diagnose:
                # Only draw zero needs a factor to compute the trace diagnostic.
                _, count = solve_draws(gram[:1], rhs[:1], prior[:1], ridge, True, stats=stats)
            return fit, count
    stats.cg_fallbacks += 1
    return solve_draws(gram, rhs, prior, ridge, diagnose, stats=stats)
