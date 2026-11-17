"""Check whether the shooting Jacobian predicts real local native changes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.weight_programming_sol61.orbit_free_shoot_v1 import Shooting
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("homotopy", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epsilon", type=float, default=0.0002)
    args = p.parse_args()
    from analysis.weight_programming_sol61 import periodic_lqr_v1
    periodic_lqr_v1.EPSILON = args.epsilon
    saved = json.loads(args.homotopy.read_text())
    orbit = saved["design_stages"][-1]["orbit"]
    model = Shooting(orbit, len(orbit["path"]))
    model.shape_prior, model.control_prior, model.speed_weight = 0.00001, 0.00001, 0.05
    try:
        point = model.initial.ravel()
        f = model.fun(point, 20.0)
        jac = model.jac(point, 20.0).toarray()
        # Solve a regularized local correction rather than selecting favorable probes.
        direction = -np.linalg.lstsq(jac, f, rcond=1e-7)[0]
        maximum = max(float(abs(direction).max()), 1e-9)
        direction /= maximum
        records = []
        for distance in (0.001, 0.00001, 0.0000001, 0.00000001):
            candidate = np.clip(point + distance * direction, model.lower.ravel(), model.upper.ravel())
            step = candidate - point
            actual = model.fun(candidate, 20.0) - f
            predicted = jac @ step
            records.append(dict(distance=distance, predicted_norm=float(np.linalg.norm(f + predicted)),
                                actual_norm=float(np.linalg.norm(f + actual)),
                                change_norm=float(np.linalg.norm(actual)),
                                derivative_relative_error=float(np.linalg.norm(actual - predicted)
                                                                / max(np.linalg.norm(actual), 1e-12))))
        gradient = jac.T @ f
        index = int(abs(gradient).argmax())
        numerical = {}
        for epsilon in (0.0002, 0.00002, 0.000002):
            plus, minus = point.copy(), point.copy()
            plus[index] = min(point[index] + epsilon, model.upper.ravel()[index])
            minus[index] = max(point[index] - epsilon, model.lower.ravel()[index])
            finite = (model.fun(plus, 20) - model.fun(minus, 20)) / (plus[index] - minus[index])
            numerical[str(epsilon)] = dict(norm=float(np.linalg.norm(finite)),
                                           error=float(np.linalg.norm(finite - jac[:, index])))
        report = dict(homotopy_sha256=core.sha256(args.homotopy), epsilon=args.epsilon, initial_norm=float(np.linalg.norm(f)),
                      largest_gradient_column=index, analytic_column_norm=float(np.linalg.norm(jac[:, index])),
                      direction_trials=records, numerical_columns=numerical)
    finally:
        model.close()
    core.write_json(args.output, report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
