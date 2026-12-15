"""Measure the incremental cost of selecting actual long backward passes.

Both arms roll out without a tape and then replay the selected trajectories.
The full arm replays all trajectories. Fit costs are recorded separately.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .credit_v2 import BLOCK, END, FIT, GROUPS, REPEATS, collect, gradient, suffix, zero_tail
from .credit_v3 import design_variance, diagnostics, probabilities


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def subset(batch, rows):
    # A single adjoint from W8 only needs the snapshot at that boundary.
    return ({BLOCK: batch[0][BLOCK].index_select(0, rows)}, *(x.index_select(0, rows) for x in batch[1:]))


def run(start, writer):
    torch.manual_seed(1)
    started = now()
    bank = collect(start, FIT)
    baseline = suffix(collect(start, FIT)[-1]).mean(0)
    del bank

    def full(batch):
        return gradient(batch, BLOCK, END, zero_tail(batch), baseline)[:, 1:]

    cal = collect(start, 2048)
    target = full(cal)[1024:].norm(dim=1).clamp_min(1e-10).log()
    x = diagnostics(cal)[1024:]
    center, scale = x.mean(0), x.std(0).clamp_min(1e-5)
    x = (x-center)/scale
    gram = x.T @ x
    gram.diagonal().add_(20.)
    coeff = torch.linalg.solve(gram, x.T @ (target-target.mean()))
    del cal
    print("setup_seconds", now()-started, flush=True)
    rng = torch.Generator(device="cuda").manual_seed(1)
    results = []
    for repeat in range(3):
        t0 = now()
        batch = collect(start, GROUPS*REPEATS, paired=True)
        forward = now()-t0
        times = {}
        saved = {}
        # Rotate order across cohorts.
        arms = [1., .55, .2125]
        for budget in arms[repeat:]+arms[:repeat]:
            before = now()
            if budget == 1.:
                ref = full(batch)
                mean = ref.mean(0)
            else:
                features = (diagnostics(batch)-center)/scale
                weights = (features @ coeff).clamp(-12, 12).exp()
                p = probabilities(weights, budget).float()
                rows = (torch.rand(len(p), generator=rng, device="cuda") < p).nonzero().flatten()
                selected = full(subset(batch, rows))
                mean = (selected/p[rows, None]).sum(0)/len(p)
                saved[budget] = p, rows, selected
            times[budget] = forward + now()-before
            assert torch.isfinite(mean).all()
        for budget, (p, rows, selected) in saved.items():
            error = (ref[rows]-selected).norm()/ref[rows].norm()
            assert error < 1e-4
            g = ref.view(GROUPS, REPEATS, -1)
            ratio = design_variance(g, torch.zeros_like(g), p)
            record = dict(cohort=repeat, fraction=budget, count=len(rows), forward=forward,
                          full_s=times[1.], select_s=times[budget], variance_ratio=ratio,
                          variance_time_ratio=ratio*times[budget]/times[1.], replay_error=float(error))
            results.append(record)
            print(record, flush=True)
            writer.add_scalar(f"variance_time/{budget}", record["variance_time_ratio"], repeat)
        del batch, saved, ref, g
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    folder = Path("runs") / f"Toy__credit_timing__1__{int(time.time())}"
    with SummaryWriter(str(folder)) as writer:
        results = run(torch.load(args.checkpoint, weights_only=True, map_location="cuda"), writer)
        (folder/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
