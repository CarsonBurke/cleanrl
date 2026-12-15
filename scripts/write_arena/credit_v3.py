"""Audit selective exact gradients using only forward-pass information.

An independent calibration batch shrinks the continuation coefficient.
A second regression predicts the residual norm from forward diagnostics.
The correction is inverse-probability weighted, including for rare failures.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .credit_v2 import (BIAS, BLOCK, COST, D, DELAY, END, FIT, GROUPS, READ,
                        REPEATS, collect, fit, gradient, initial, predict, stats,
                        suffix, zero_tail)


def diagnostics(batch):
    states, _, buys, _, integrated = batch
    # Squared prediction errors under the conditional mean label.
    err = (buys[:, :-DELAY] - integrated[:, DELAY:] - COST*buys[:, DELAY:]).clamp_min(0)
    w = torch.stack([s[:, BIAS] for s in states.values()], 1)
    h = w[:, :, :D]
    signals = [err, buys, integrated, h.norm(dim=2), h.abs().amax(2),
               w[:, :, -2].abs(), w[:, :, -1].sigmoid()]
    columns = []
    for value in signals:
        columns.extend([value.mean(1), value.std(1), value.amax(1), value.amin(1), value[:, -1]])
    x = torch.stack(columns, 1)
    return torch.cat((x, torch.log(x.abs()+1e-4)), 1)


def probabilities(weights, budget):
    # Bisection for the multiplier that meets the desired expected budget.
    weights = weights.double().clamp_min(1e-12)
    lo, hi = weights.new_zeros(()), 1/weights.min()
    for _ in range(64):
        mid = (lo+hi)/2
        cost = (weights*mid).clamp(.01, 1).mean()
        lo, hi = torch.where(cost < budget, mid, lo), torch.where(cost < budget, hi, mid)
    return (weights*hi).clamp(.01, 1)


def design_variance(ref, approx, p):
    # Law of total variance over future trajectories and the audit coin.
    base = ref.var(1).sum(-1).mean()
    residual2 = (ref-approx).square().sum(-1).flatten()
    return float(1 + ((1/p-1)*residual2).mean()/base)


def evaluate(name, start, writer):
    torch.manual_seed(1)
    bank = collect(start, FIT)
    baseline = suffix(collect(start, FIT)[-1]).mean(0)
    models = fit(bank, baseline)
    del bank
    calibration = collect(start, 2048)
    x = diagnostics(calibration)
    center, scale = x.mean(0), x.std(0).clamp_min(1e-5)
    x = (x-center)/scale
    gram = x.T @ x
    gram.diagonal().add_(20.)
    def gradients(batch):
        exact = gradient(batch, BLOCK, END, zero_tail(batch), baseline)[:, 1:]
        approx = gradient(batch, BLOCK, 2*BLOCK, predict(models[2*BLOCK], batch[0][2*BLOCK]), baseline)[:, 1:]
        return exact, approx
    full, boot = gradients(calibration)
    factor = ((full*boot).sum()/boot.square().sum()).clamp(0, 2)
    # Fit in log space to avoid one extreme trajectory determining the fit.
    magnitude = (full-factor*boot).norm(dim=1).clamp_min(1e-10).log()
    coeff = torch.linalg.solve(gram, x.T @ (magnitude-magnitude.mean()))
    del calibration, full, boot
    print(name, "calibrated scale", float(factor), flush=True)
    results = {"scale": float(factor)}
    for repeat in range(3):
        test = collect(start, GROUPS*REPEATS, paired=True)
        x_test = (diagnostics(test)-center)/scale
        weighted = (x_test @ coeff).clamp(-12, 12).exp()
        errors = (test[2][:, :-DELAY]-test[-1][:, DELAY:]-COST*test[2][:, DELAY:]).clamp_min(0)
        full, boot = gradients(test)
        ref = full.reshape(GROUPS, REPEATS, -1)
        approx = (factor*boot).reshape_as(ref)
        metrics = stats(approx, ref)
        weights = dict(uniform=torch.ones_like(weighted), error=errors.mean(1).sqrt(),
                       learned=weighted, ideal=(full-factor*boot).norm(dim=1))
        for budget in (.125, .5):
            for scheme, weight in weights.items():
                p = probabilities(weight, budget)
                ratio = design_variance(ref, approx, p)
                key = f"{scheme}_{budget}"
                metrics[key] = ratio*(BLOCK+(END-2*BLOCK)*budget)/(END-BLOCK)
        print(name, repeat, {k:round(v,5) for k,v in metrics.items()}, flush=True)
        for k, v in metrics.items():
            writer.add_scalar(f"{name}/{k}", v, repeat)
        results[repeat] = metrics
        del test, full, boot, ref, approx
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    folder = Path("runs") / f"Toy__credit_v3__1__{int(time.time())}"
    with SummaryWriter(str(folder)) as writer:
        results = {}
        for name, start in (("trained", torch.load(args.checkpoint, weights_only=True, map_location="cuda")), ("initial", initial().detach())):
            results[name] = evaluate(name, start, writer)
            (folder/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
