"""Initialization-only interventions on self_v3. Every entry stays writable."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .self_v3 import BATCH, BIAS, COST, D, MIX, OFFSET, RATE, data, initial, objective, rollout


@torch.no_grad()
def initialize(arm):
    w = initial()
    if arm in ("mix", "rate"):
        k = int(arm == "rate")
        w[BIAS, -2+k] = 5. if k else 0.
        w[(MIX, RATE)[k], :D] = 0
        w[OFFSET, 1+k] = 0
    return w


def train(arm, folder):
    torch.manual_seed(1)
    start = initialize(arm)
    opt = torch.optim.Adam([start], lr=.002, fused=True)
    test, u = data(1024)
    y, draws = data(BATCH)
    records = {}
    norms = []
    with SummaryWriter(str(folder)) as writer:
        for step in range(1, 1201):
            y.random_(2).mul_(2).sub_(1)
            draws.uniform_()
            opt.zero_grad(set_to_none=True)
            pred, a, l, _ = rollout(start, y, draws, 24)
            objective(pred, a, l, y, 24).backward()
            norm = start.grad.double().norm()
            start.grad.mul_((.5/(norm+1e-6)).float().clamp_max(1))
            norms.append(norm)
            opt.step()
            if step in (1, 32, 100, 200, 400, 800, 1200):
                with torch.no_grad():
                    record = {}
                    for mode in ("all", "no_dynamics", "bias") if step == 1200 else ("all",):
                        for greedy in (True, False):
                            pred, a, _, _ = rollout(start, test, u, 24, greedy, mode)
                            label = mode if greedy else mode+"_sampled"
                            record[label] = float((1-(pred-test).square()-COST*a).mean())
                            record[label+"_buy"] = float(a.mean())
                    sizes = torch.stack(norms)
                    record.update(median=float(sizes.median()), max=float(sizes.max()))
                    norms.clear()
                    print(arm, step, record, flush=True)
                    for k,v in record.items():
                        writer.add_scalar(k, v, step)
                    records[step] = record
                    torch.save(start.detach().cpu(), folder/f"step_{step}.pt")
                    (folder/"results.json").write_text(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("original", "mix", "rate"))
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    train(args.arm, Path("runs")/f"Toy__rethink_v1_{args.arm}__1__{int(time.time())}")
