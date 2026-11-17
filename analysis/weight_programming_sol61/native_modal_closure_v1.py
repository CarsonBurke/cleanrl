"""Compare temporal-coordinate trust metrics in one bounded native calculation.

Cyclic position differences amplify high temporal frequencies. Coordinatewise
column scaling does not resolve this. A complete real Fourier basis allows
column equilibration by temporal mode without restricting the position space.
Both proposals use the same native Jacobian, damping, and actual force-cost
acceptance. This is a force-closure diagnostic, not a validated forward gait.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from analysis.weight_programming_sol61.native_position_cycle_v1 import BudgetExpired, Q_SCALE
from analysis.weight_programming_sol61.native_position_cycle_v2 import summarize
from analysis.weight_programming_sol61.native_position_cycle_v3 import ContactCycle, changes, contacts


def temporal_basis(n):
    phase = np.arange(n) * (2 * np.pi / n)
    columns = [np.ones(n) / np.sqrt(n)]
    for k in range(1, (n + 1) // 2):
        columns.extend((np.sqrt(2 / n) * np.cos(k * phase), np.sqrt(2 / n) * np.sin(k * phase)))
    if n % 2 == 0:
        columns.append(np.cos((n // 2) * phase) / np.sqrt(n))
    basis = np.column_stack(columns)
    if np.max(abs(basis.T @ basis - np.eye(n))) > 1e-12:
        raise ValueError("Temporal basis is not complete and orthonormal")
    # Omit only the translation gauge, then fix q[0,rootx] exactly. Subtracting
    # a uniform root-x translation leaves all physical forces invariant.
    expanded = np.kron(basis, np.eye(9))[:, 1:]
    expanded[::9] -= expanded[0].copy()
    return expanded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--damping", type=float, default=1e-3)
    parser.add_argument("--budget-ms", type=float, default=250.)
    args = parser.parse_args()
    if not 0 < args.budget_ms <= 250 or args.damping <= 0:
        raise ValueError("Require positive damping and a native budget <=250ms")
    source = np.load(args.source)
    env = gymnasium.make("HalfCheetah-v4")
    before = time.perf_counter()
    cycle = ContactCycle(env.unwrapped.model, source["q"], np.zeros_like(source["u"]),
                         0, before + (args.budget_ms - 5) / 1000)
    point = np.zeros(cycle.n * 9)
    best_point = point.copy()
    best_residual = best_info = None
    report = dict(protocol="Same-Jacobian trust-metric diagnostic; no forward or benchmark claim",
                  source=str(args.source), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  damping=args.damping, budget_ms=args.budget_ms, pitch_winding=0, arms={},
                  blas_environment={k: os.environ.get(k) for k in
                                    ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    directions = {}
    try:
        residual, info = cycle.projected_residual(point)
        best_residual, best_info = residual, info
        old = best_cost = .5 * float(residual @ residual)
        report["initial"] = {**summarize(cycle, residual, info), **contacts(info)}
        jacobian = cycle.projected_jacobian(point, info)[0].toarray()
        coordinate = np.eye(len(point))[:, 1:]
        fourier = temporal_basis(cycle.n)
        for name, basis in (("coordinate", coordinate), ("temporal_fourier", fourier)):
            cycle.check(.04)
            tick = time.perf_counter()
            j = jacobian @ basis
            norms = np.maximum(np.linalg.norm(j, axis=0), 1e-6)
            matrix = j / norms
            h = matrix.T @ matrix
            h.flat[::len(h) + 1] += args.damping
            gradient = matrix.T @ residual
            scaled = cho_solve(cho_factor(h, lower=True, check_finite=False), -gradient, check_finite=False)
            delta = basis @ (scaled / norms)
            mapped = jacobian @ delta
            directions[name] = delta
            row = dict(normal_residual=float(np.linalg.norm(h @ scaled + gradient)),
                       column_norm_range=[float(norms.min()), float(norms.max())],
                       residual_dot_Jdelta=float(residual @ mapped), checks=[])
            report["arms"][name] = row
            epsilon = min(1e-5, 1e-7 / max(float(abs(delta.reshape(-1, 9) * Q_SCALE).max()), 1e-12))
            tiny, tiny_info = cycle.projected_residual(epsilon * delta)
            actual = (tiny - residual) / epsilon
            row["directional_check"] = dict(step=epsilon,
                relative_error=float(np.linalg.norm(actual - mapped) / max(np.linalg.norm(actual), 1e-12)),
                **changes(info, tiny_info))
            if row["directional_check"]["relative_error"] > 1e-2:
                row["status"] = "native_locality_failed"
                continue
            for backtrack in range(25):
                cycle.check(.006)
                alpha = .5 ** backtrack
                candidate = alpha * delta
                following, following_info = cycle.projected_residual(candidate)
                cost = .5 * float(following @ following)
                predicted = -alpha * float(residual @ mapped) - .5 * alpha**2 * float(mapped @ mapped)
                row["checks"].append(dict(alpha=alpha, actual_reduction=old-cost,
                    predicted_reduction=predicted, **summarize(cycle, following, following_info),
                    **contacts(following_info), **changes(info, following_info)))
                if cost < old - 1e-12:
                    row.update(status="actual_native_descent", accepted_alpha=alpha)
                    if cost < best_cost:
                        best_point, best_residual, best_info, best_cost = candidate, following, following_info, cost
                        report["selected_arm"] = name
                    break
            else:
                row["status"] = "no_descent_to_alpha_2^-24"
            row["native_ms"] = (time.perf_counter() - tick) * 1000
        report["status"] = "bounded_same_start_comparison_complete"
    except BudgetExpired:
        report["status"] = "wall_budget_partial_comparison"
    finally:
        q = cycle.q + best_point.reshape(-1, 9) * Q_SCALE
        v, a, _, _ = cycle.derivatives(q)
        artifact = args.output.with_suffix(".npz")
        if best_residual is not None:
            report["final"] = {**summarize(cycle, best_residual, best_info), **contacts(best_info)}
        np.savez_compressed(artifact, q=np.vstack((q, q[0]+cycle.wrap)), v=np.vstack((v, v[0])),
                            a=a, u=best_info["action"] if best_info is not None else source["u"],
                            projected_force_residual=best_residual if best_residual is not None else np.array([]),
                            point=best_point, **{f"{k}_direction": value for k, value in directions.items()})
        report["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        report["native_ms"] = (time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report, indent=2)+"\n")
        env.close()
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
