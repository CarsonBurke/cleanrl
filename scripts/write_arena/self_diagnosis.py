"""Paired interventions for self-writer gates and environment gradients."""
import argparse
import json
from pathlib import Path

import torch

from cleanrl.shared.runtime import configure_runtime
from . import self_v3 as base
from . import self_v4, self_v5


@torch.no_grad()
def row_effects(start):
    torch.manual_seed(1)
    y, _ = base.data(2048)
    # All three interventions use a fresh donor from the same time step.
    groups = {
        "input": [base.INPUT], "read": [base.READ], "buy": [base.BUY],
        "offset": [base.OFFSET], "mix": [base.MIX], "rate": [base.RATE],
        "controls": [base.MIX, base.RATE], "intact": [],
    }
    scores = {}
    for name, rows in groups.items():
        donor = w = start.expand(len(y), -1, -1)
        score = y.new_zeros(len(y))
        for t in range(base.N + 24):
            x = z = torch.zeros_like(score)
            if t < base.N:
                a = (base.logit(w) > 0).float()
                x = a * y[:, t]
                z = (base.logit(donor) > 0) * y[:, t]
                score -= base.COST * a
            w = w + base.change(w, x)
            donor = donor + base.change(donor, z)
            for row in rows:
                w[:, row] = donor[:, row].roll(1, 0)
            if t >= 24:
                pred = (w[:, base.BIAS, :base.D] * w[:, base.READ, :base.D]).sum(1)
                score += 1 - (pred - y[:, t-24]).square()
        scores[name] = float(score.mean()/base.N)
        print(name, scores[name], flush=True)
    return scores


def gradient_check(start):
    torch.manual_seed(1)
    start.requires_grad_()
    y, u = self_v4.data(128)
    grads = {}
    for model in (self_v4, self_v5):
        pred, a, l, _, values = model.rollout(start, y, u, 24)
        if model is self_v4:
            ref = pred.detach()
        else:
            torch.testing.assert_close(ref, pred)
        loss = model.objective(pred, a, l, values, y, 24)
        grad, = torch.autograd.grad(loss, start)
        grads[model.__name__] = float(grad.double().norm())
    print("norms", grads, flush=True)
    return grads


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("v3", type=Path)
    parser.add_argument("v4", type=Path)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    for folder, probe in ((args.v3, row_effects), (args.v4, gradient_check)):
        checkpoint = torch.load(folder/"start.pt", map_location="cuda", weights_only=True)
        result = probe(checkpoint)
        (folder/"diagnosis.json").write_text(json.dumps(result, indent=2))
