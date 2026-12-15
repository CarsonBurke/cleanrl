"""Measure 15 cell-hat GPTD systems over a full HalfCheetah window via mlq."""
import argparse
import statistics
import time

import torch

from cleanrl.sbopo.ppo_continuous_action_sbopo_rlsvi_fast_v1 import Agent, Args, bootstrap_chunk
from cleanrl.shared.rlsvi_sparse import SolveStats, assemble, block_cg, solve_draws
from cleanrl.shared.runtime import configure_runtime


# Unchecked historical comparisons are confined to this benchmark.
def solve(gram, rhs, prior, ridge, *, compact=False, lu=False):
    """Cholesky reads the lower triangle only. Zero columns retain the prior."""
    def fit(matrix, moment, initial):
        matrix.diagonal(dim1=-2, dim2=-1).add_(ridge)
        if lu:
            matrix.add_(matrix.tril(-1).mT)
            solution, info = torch.linalg.solve_ex(matrix, moment + ridge * initial)
            if int(info.max()) != 0:
                raise FloatingPointError(f"singular posterior pivot {info.tolist()}")
            return solution
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.max()) != 0:
            raise FloatingPointError(f"nonpositive posterior pivot {info.tolist()}")
        return torch.cholesky_solve((moment + ridge * initial).unsqueeze(-1), factor).squeeze(-1)

    prior = prior.double()
    if not compact:
        return fit(gram.clone(), rhs, prior)
    result = prior.clone()
    for k in range(gram.shape[0]):
        # Ascending indices preserve the lower-triangle convention.
        cols = torch.nonzero(gram[k].diagonal() > 0).flatten()
        if cols.numel():
            sub = gram[k][cols[:, None], cols[None, :]]
            result[k, cols] = fit(sub, rhs[k, cols], prior[k, cols])
    return result


def solve_active(gram, rhs, prior, ridge):
    """One batched potrf, padded to the widest active draw instead of full width."""
    active = gram.diagonal(dim1=-2, dim2=-1) > 0
    width = int(active.sum(1).max())
    if width == 0:
        return prior.double().clone()
    # Stable partition preserves ordering within each draw so only the stored
    # triangle is read. Any padding columns are uncoupled by construction.
    cols = torch.argsort((~active).int(), dim=1, stable=True)[:, :width]
    draw = torch.arange(gram.shape[0], device=gram.device)
    matrix = gram[draw[:, None, None], cols[:, :, None], cols[:, None, :]]
    matrix.diagonal(dim1=1, dim2=2).add_(ridge)
    factor = torch.linalg.cholesky(matrix)
    target = (rhs + ridge * prior.double()).gather(1, cols)
    result = torch.cholesky_solve(target.unsqueeze(-1), factor).squeeze(-1)
    fitted = prior.double().scatter(1, cols, result)
    return torch.where(active, fitted, prior.double())


def timed(name, fn):
    result = fn()
    elapsed = []
    for _ in range(3):
        del result
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - start)
    print(f"{name} median {statistics.median(elapsed):.4f}s")
    return result


def entries(features, cell, actions):
    # Recover the exact two nonzero hats per axis, including knots and boundaries.
    knots = features.knots.numel()
    left = ((actions + 1) / features.spacing).long().clamp_(0, knots - 2)
    pair = torch.stack([left, left + 1], -1)
    height = (1 - (actions[..., None] - features.knots[pair]).abs() / features.spacing).relu() * features.scale
    axis = torch.arange(actions.shape[-1], device=actions.device) * knots
    index = cell[..., None, None] * features.block + axis[:, None] + pair
    return index.flatten(-2).int(), height.flatten(-2).double()


def audit_factorization(gram, rhs, prior, ridge):
    """Replay identical matrices, checking input immutability and true residuals."""
    matrices = []
    for g, b, w in zip(gram, rhs, prior):
        cols = g.diagonal().gt(0).nonzero().flatten()
        a = g[cols[:, None], cols[None, :]]
        a.diagonal().add_(ridge)
        matrices.append((a, b[cols] + ridge * w[cols].double()))
    original = [a.clone() for a, _ in matrices]
    preference = torch.backends.cuda.preferred_linalg_library
    print("initial library", preference(), "magma available", torch.cuda.has_magma)
    for backend in ("default", "magma", "cusolver"):
        try:
            print("preference", preference(backend))
            failures = 0
            worst = 0.
            for rep in range(6):
                for draw, (a, b) in enumerate(matrices):
                    assert torch.equal(a, original[draw]), "modified before potrf"
                    l, info = torch.linalg.cholesky_ex(a)
                    assert torch.equal(a, original[draw]), "potrf modified input"
                    if int(info):
                        failures += 1
                        if failures == 1:
                            print("failure", rep, draw, a.shape, int(info))
                            eig = torch.linalg.eigvalsh(a)
                            print("eigenvalues", float(eig[0]), float(eig[-1]), "ridge", ridge)
                            retry = [int(torch.linalg.cholesky_ex(a.clone())[1]) for _ in range(5)]
                            print("identical clone retries", retry)
                        continue
                    solution = torch.cholesky_solve(b[:, None], l).squeeze(1)
                    assert torch.equal(a, original[draw]), "solve modified input"
                    residual = a @ solution + a.T @ solution - a.diagonal() * solution - b
                    worst = max(worst, float(residual.norm() / b.norm()))
            print(backend, "unchanged inputs, failures", failures, "of", 6 * len(matrices), "worst residual", worst)
        except RuntimeError as exc:
            print(backend, str(exc)[:250])
        finally:
            preference("default")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active-only", action="store_true")
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--lu", action="store_true")
    parser.add_argument("--audit-factor", action="store_true")
    parser.add_argument("--checked", action="store_true")
    parser.add_argument("--pcg", action="store_true")
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    agent = Agent(17, 6, Args()).cuda()
    features = agent.features
    dim, rows, k = features.cells * features.block, 131072, 15
    print(torch.cuda.get_device_name(), torch.__version__, dim, rows, k)
    obs = torch.randn(rows, 17, device="cuda")
    nxt = obs + 0.1 * torch.randn_like(obs)
    features.start(obs[:16384])
    cell, next_cell = features.cell(obs), features.cell(nxt)
    codes = torch.randn(k, 16, device="cuda")
    act = torch.rand(rows, 6, device="cuda") * 0.4
    successor = torch.cat([bootstrap_chunk(agent, chunk, codes)[0] for chunk in nxt.split(16384)], 1)
    y = torch.randn(k, rows, device="cuda")
    prior = 200 * torch.randn(k, dim, device="cuda")
    ridge = 1e-6

    def design():
        i, a = entries(features, cell, act)
        j, b = entries(features, next_cell, successor)
        return torch.cat([i.expand(k, -1, -1), j], -1), torch.cat([a.expand(k, -1, -1), -0.99 * b], -1)

    index, values = timed("sparse design", design)
    gram, rhs = timed("FP64 lower Gram + RHS", lambda: assemble(index, values, y, dim))
    print("active columns per draw", (gram.diagonal(dim1=-2, dim2=-1) > 0).sum(-1).tolist())
    if args.audit_factor:
        audit_factorization(gram, rhs, prior, ridge)
        return
    if args.audit:
        print("ridge/max_abs_G per draw", (ridge / gram.abs().amax(dim=(1,2))).tolist())
        second, _ = assemble(index, values, y, dim)
        print("repeat max Gram deviation", float((gram-second).abs().amax()))
        del second
        for draw in range(k):
            cols = gram[draw].diagonal().gt(0).nonzero().flatten()
            g = gram[draw][cols[:, None], cols[None, :]]
            g.diagonal().add_(ridge)
            _, info = torch.linalg.cholesky_ex(g)
            if draw == 0 or int(info):
                oracle = torch.zeros(dim * dim, device="cuda", dtype=torch.float64)
                for idx, val in zip(index[draw].split(4096), values[draw].split(4096)):
                    pos = idx[:, :, None] * dim + idx[:, None, :]
                    oracle.scatter_add_(0, pos.flatten().long(), (val[:, :, None] * val[:, None, :]).flatten())
                oracle = oracle.view(dim, dim).tril()
                diff = float((oracle - gram[draw]).abs().amax())
                matrix = oracle[cols[:, None], cols[None, :]]
                matrix.diagonal().add_(ridge)
                print(f"draw={draw} info={int(info)} oracle_err={diff:.5g} oracle_info={int(torch.linalg.cholesky_ex(matrix)[1])}")
                assert diff < 1e-9

    def check(label, w):
        projected = gram @ w.unsqueeze(-1) + gram.mT @ w.unsqueeze(-1)
        projected = projected.squeeze(-1) - gram.diagonal(dim1=-2, dim2=-1) * w
        target = rhs + ridge * prior.double()
        error = (projected + ridge * w - target).norm(dim=1) / target.norm(dim=1)
        print(label, "max relative posterior residual", float(error.max()))
        assert error.max() < 1e-10

    if args.pcg:
        torch.backends.cuda.preferred_linalg_library("cusolver")
        reference, _ = timed("direct", lambda: solve_draws(gram, rhs, prior, ridge))
        check("direct", reference)
        # A one-slot roll replaces one eighth of the rows. Previous weights
        # are meaningful only for continuing draws with the same prior.
        old_gram, old_rhs = assemble(index[:, :-16384], values[:, :-16384], y[:, :-16384], dim)
        old, _ = solve_draws(old_gram, old_rhs, prior, ridge)
        del old_gram, old_rhs
        for label, initial in (("prior", prior), ("seven-slot fit", old)):
            result, iters, error = timed(label, lambda: block_cg(
                gram, rhs, prior, ridge, cell, next_cell, features.block, initial))
            print(label, "iterations", iters, "relative residual", error,
                  "relative weight error", float((result-reference).norm()/reference.norm()))
            if error <= 1e-10:
                check(label, result)
        return
    if args.checked:
        torch.backends.cuda.preferred_linalg_library("cusolver")
        stats = SolveStats()
        result, _ = timed("checked serial FP64", lambda: solve_draws(gram, rhs, prior, ridge, stats=stats))
        print(stats.scalars())
        check("checked serial FP64", result)
        return
    if args.lu:
        solution = timed("serial active LU", lambda: solve(gram, rhs, prior, ridge, compact=True, lu=True))
        check("serial active LU", solution)
        return
    if not args.active_only:
        compact = timed("serial active FP64", lambda: solve(gram, rhs, prior, ridge, compact=True))
        check("serial active", compact)
        serial = timed("serial full FP64", lambda: torch.stack([
            solve(gram[j:j+1], rhs[j:j+1], prior[j:j+1], ridge)[0] for j in range(k)]))
        check("serial full", serial)
        print("relative serial difference", float((compact - serial).norm() / serial.norm()))
    if not args.serial:
        packed = timed("batched active FP64", lambda: solve_active(gram, rhs, prior, ridge))
        check("batched active", packed)
        if not args.active_only:
            dense = timed("batched full FP64", lambda: solve(gram, rhs, prior, ridge))
            check("batched full", dense)
            for name, candidate in (("compact", compact), ("batched", packed)):
                print(name, "relative solve difference", float((candidate - dense).norm() / dense.norm()))
                torch.testing.assert_close(candidate, dense, rtol=1e-6, atol=1e-5)
    print(f"peak allocation {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
