"""Train the rotational self-writer without BPTT. Anneal the outer step after update 400."""
import math
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .forward_v1 import online
from .rotation_v1 import BATCH, COST, data, initial, rollout


@torch.no_grad()
def train(folder, steps=1200):
    torch.manual_seed(1)
    start = initial()
    opt = torch.optim.Adam([start], lr=.002, fused=True)
    test, u = data(1024)
    y, draws = data(BATCH)
    records = {}
    with SummaryWriter(str(folder)) as writer:
        before = time.perf_counter()
        for step in range(1, steps+1):
            y.random_(2).mul_(2).sub_(1)
            draws.uniform_()
            grad, reward = online(start, y, draws, 24)
            start.grad = grad.mean(0).view_as(start)
            norm = start.grad.double().norm()
            start.grad.mul_((.5/(norm+1e-6)).clamp_max(1).float())
            if step > 400:
                opt.param_groups[0]["lr"] = .001 * (1 + math.cos(math.pi*(step-400)/(steps-400)))
            opt.step()
            if step in (1, 32, 100, 200, 400, 800, steps):
                record = dict(norm=float(norm), train_reward=float(reward.mean()))
                for mode in ("all", "no_dynamics", "bias", "none") if step == steps else ("all",):
                    pred, a, _, _ = rollout(start, test, u, 24, True, mode)
                    record[mode] = float((1-(pred-test).square()-COST*a).mean())
                    record[mode+"_buy"] = float(a.mean())
                record["elapsed"] = time.perf_counter()-before
                print(step, record, flush=True)
                for k,v in record.items():
                    writer.add_scalar(k, v, step)
                torch.save(start.detach().cpu(), folder/f"step_{step}.pt")
                records[step] = record
                (folder/"results.json").write_text(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    train(Path("runs") / f"Toy__train_forward_v2__1__{int(time.time())}")
