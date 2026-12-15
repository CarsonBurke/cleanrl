"""Is the bootstrap useful beyond just selecting the full backward passes?

Fit at a frozen writer. Compare at the same expected backward-step budget,
including a zero-backward-cost prediction of the current gradient. Simulate
audit coins analytically so rare inversely weighted terms are counted.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .credit_v2 import (BLOCK, END, FIT, GROUPS, REPEATS, collect, fit, fit_model,
                        gradient, predict, stats, suffix, zero_tail)
from .credit_v3 import design_variance, diagnostics, probabilities


def corrected(approx, selected_full, p, selected):
    # Only the selected rows require exact gradients.
    out = approx.clone()
    out[selected] += (selected_full-approx[selected])/p[selected, None]
    return out


def evaluate(start, writer):
    torch.manual_seed(1)
    bank = collect(start, FIT)
    baseline = suffix(collect(start, FIT)[-1]).mean(0)
    models = fit(bank, baseline)
    def boot(batch):
        return gradient(batch, BLOCK, 2*BLOCK, predict(models[2*BLOCK], batch[0][2*BLOCK]), baseline)

    def full(batch):
        return gradient(batch, BLOCK, END, zero_tail(batch), baseline)[:, 1:]

    current = fit_model(bank[0][BLOCK], boot(bank))
    del bank
    calibration = collect(start, 2048)
    exact = full(calibration)
    # Include a direct regression with the same 2,048 long trajectories.
    # Use a disjoint subset to fit its residual estimator.
    direct = fit_model(calibration[0][BLOCK][:1024], exact[:1024])
    def candidates(batch):
        w = batch[0][BLOCK]
        return {"selection_only": torch.zeros_like(w.flatten(1)),
                "bellman": predict(current, w)[:, 1:],
                "direct": predict(direct, w),
                "eight": boot(batch)[:, 1:]}

    def regress(batch):
        x = diagnostics(batch)
        return (x-center)/scale

    x = diagnostics(calibration)[1024:]
    center, scale = x.mean(0), x.std(0).clamp_min(1e-5)
    x = regress(calibration)[1024:]
    gram = x.T @ x
    gram.diagonal().add_(20.)
    projections = {}
    for name, approx in candidates(calibration).items():
        a = approx[1024:]
        f = exact[1024:]
        factor = ((a*f).sum()/a.square().sum().clamp_min(1e-12)).clamp(0, 2)
        target = (f-factor*a).norm(dim=1).clamp_min(1e-10).log()
        coeff = torch.linalg.solve(gram, x.T @ (target-target.mean()))
        projections[name] = factor, coeff
    del calibration
    results = {}
    # Fresh disjoint evaluation cohorts. Keep the calibrated models fixed.
    rng = torch.Generator(device="cuda").manual_seed(1)
    for repeat in range(3):
        test = collect(start, GROUPS*REPEATS, paired=True)
        ref = full(test).reshape(GROUPS, REPEATS, -1)
        metrics = {}
        for name, estimate in candidates(test).items():
            factor, coeff = projections[name]
            weights = (regress(test) @ coeff).clamp(-12, 12).exp()
            approx = factor*estimate
            summary = stats(approx.reshape_as(ref), ref)
            summary["scale"] = float(factor)
            prefix = BLOCK if name == "eight" else 0
            for cost in (17, 44):
                p = probabilities(weights, (cost-prefix)/(END-BLOCK-prefix)).float()
                ratio = design_variance(ref, approx.reshape_as(ref), p)
                summary[f"relative_{cost}"] = ratio*cost/(END-BLOCK)
                # Illustration charging a full rollout at half the price
                # of its backward pass. Neither is a wall-clock measurement.
                summary[f"plus_forward_{cost}"] = ratio*(cost+40)/120
                selected = torch.rand(len(p), device="cuda", generator=rng) < p
                sample = corrected(approx, ref.flatten(0, 1)[selected], p, selected)
                summary[f"sample_cos_{cost}"] = stats(sample.reshape_as(ref), ref)["empirical_cosine"]
                writer.add_scalar(f"{name}/relative_{cost}", summary[f"relative_{cost}"], repeat)
            metrics[name] = summary
            print(repeat, name, {k:round(v,4) for k,v in summary.items()}, flush=True)
        results[repeat] = metrics
        del test
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    folder = Path("runs") / f"Toy__credit_v4__1__{int(time.time())}"
    with SummaryWriter(str(folder)) as writer:
        results = evaluate(torch.load(args.checkpoint, weights_only=True, map_location="cuda"), writer)
        (folder/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
