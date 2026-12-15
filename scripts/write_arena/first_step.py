"""Measure actual first-update effects at W0 with paired counterfactuals."""
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .rethink_v1 import initialize
from .self_v3 import BATCH, COST, data, objective, rollout

REPS, TEST = 32, 512


def audit(arm, run=rollout):
    torch.manual_seed(1)
    start = initialize(arm)
    gradients, shares = [], []
    for _ in range(REPS):
        w = start.detach().expand(BATCH, -1, -1).requires_grad_()
        y, u = data(BATCH)
        pred, a, l, _ = run(w, y, u, 24)
        g, = torch.autograd.grad(objective(pred, a, l, y, 24), w)
        energy = g.double().square().sum((1, 2))
        shares.append(energy.max()/energy.sum())
        gradients.append(g.sum(0))
    g = torch.stack(gradients)
    # One Adam step from empty moment buffers, with per-replica clipping.
    norm = g.double().flatten(1).norm(dim=1)
    clipped = g * (.5/(norm+1e-6)).clamp_max(1).float()[:, None, None]
    update = -.002 * clipped / (clipped.abs()+1e-8)
    result = {"median_peak_share": float(torch.stack(shares).median()),
              "median_gradient": float(norm.median()), "overflow_count": int((norm>1.84e19).sum())}
    with torch.no_grad():
        for mode in ("sampled", "forced"):
            # Independent evaluation per replica, common draws across directions.
            y, u = data(REPS*TEST)
            if mode == "forced":
                u.fill_(-1.)
            def score(direction):
                w = (start + direction*update).repeat_interleave(TEST, 0)
                returns = []
                for wi, yi, ui in zip(w.split(2048), y.split(2048), u.split(2048)):
                    pred, a, _, _ = run(wi, yi, ui, 24)
                    returns.append((1-(pred-yi).square()-COST*a).mean(1))
                return torch.cat(returns).view(REPS, TEST).mean(1)
            base = score(0)
            for label, sign in (("forward", 1), ("reverse", -1)):
                gain = score(sign)-base
                result[mode+"_"+label] = dict(mean=float(gain.mean()), median=float(gain.median()),
                    se=float(gain.std()/REPS**.5), wins=int((gain>0).sum()))
    return result


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    folder = Path("runs")/f"Toy__first_step__1__{int(time.time())}"
    records = {}
    with SummaryWriter(str(folder)) as writer:
        for arm in ("original", "mix", "rate"):
            records[arm] = audit(arm)
            print(arm, records[arm], flush=True)
            writer.add_scalar(arm+"/peak_share", records[arm]["median_peak_share"], 1)
            (folder/"results.json").write_text(json.dumps(records, indent=2, allow_nan=False))
