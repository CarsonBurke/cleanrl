"""Local update credit with and without retrospective verification.

At a boundary we keep the actual matrix and approximate its derivative
with respect to W0 by the identity. Each four-write segment is then
differentiated exactly. Probes are discarded for evaluation.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .rotation_v1 import BATCH, BIAS, COST, D, N, READ, change, data, initial, logit, objective, rollout

BLOCK, DELAY = 4, 24
END = N + DELAY


@torch.no_grad()
def collect(start, y, u):
    states, actions = [], []
    w = start.expand(len(y), -1, -1)
    for i in range(END):
        if i % BLOCK == 0:
            states.append(w)
        if i < N:
            act = (u[:, i] < logit(w).sigmoid()).float()
            actions.append(act)
            x = act*y[:, i]
        else:
            x = torch.zeros_like(y[:, 0])
        w = w + change(w, x)
    return torch.stack(states, 1).flatten(0, 1), torch.stack(actions, 1)


def replay(start, states, observations):
    w = states + (start - start.detach())
    x = observations.reshape(-1, BLOCK)
    logits, pred, memories = [], [], []
    for obs in x.unbind(1):
        logits.append(logit(w))
        w = w + change(w, obs)
        h = w[:, BIAS, :D]
        memories.append(h)
        pred.append((h*w[:, READ, :D]).sum(-1))
    return (torch.stack(logits, 1).view(-1, END)[:, :N],
            torch.stack(pred, 1).view(-1, END)[:, DELAY:],
            torch.stack(memories, 1).view(-1, END, D))


def train(arm, folder):
    torch.manual_seed(1)
    start = initial()
    ages = 8 if arm == "recent" else DELAY
    probe = torch.nn.Parameter(start.new_zeros(D, ages))
    opt = torch.optim.Adam([start, probe], lr=.002, fused=True)
    test, u = data(1024)
    y, draws = data(BATCH)
    records = {}
    with SummaryWriter(str(folder)) as writer:
        for step in range(1, 1201):
            y.random_(2).mul_(2).sub_(1)
            draws.uniform_()
            states, buy = collect(start, y, draws)
            x = F.pad(y*buy, (0, DELAY))
            l, pred, h = replay(start, states, x)
            loss = objective(pred, buy, l, y, DELAY)
            if arm != "plain":
                # Every target is an already observed bit or a known skip.
                targets = F.pad(x, (ages, 0)).unfold(1, ages, 1)[:, :END]
                if arm == "shuffle":
                    targets = targets.roll(1, 0)
                loss = loss + (h @ probe - targets).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = start.grad.double().norm()
            start.grad.mul_((.5/(norm+1e-6)).float().clamp_max(1))
            opt.step()
            if step in (32, 100, 400, 800, 1200):
                with torch.no_grad():
                    record = {}
                    for name, uniform, greedy in (("greedy", u, True), ("forced", -torch.ones_like(u), False)):
                        p, a, _, _ = rollout(start, test, uniform, DELAY, greedy)
                        record[name] = float((1-(p-test).square()-COST*a).mean())
                        record[name+"_buy"] = float(a.mean())
                    print(arm, step, record, flush=True)
                    for k, v in record.items():
                        writer.add_scalar(k, v, step)
                    records[step] = record
                    (folder/"results.json").write_text(json.dumps(records, indent=2, allow_nan=False))
        torch.save(start.detach().cpu(), folder/"start.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("plain", "probe", "shuffle", "recent"))
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    train(args.arm, Path("runs")/f"Toy__verify_v1_{args.arm}__1__{int(time.time())}")
