"""Online credit for a fully self-writing matrix, without a trajectory tape.

Carry the fast row's derivative with respect to *every* initial coefficient.
Approximate the remaining rows' derivative by identity. The model itself
and its sequence of actions are unchanged. Compare against exact BPTT.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .rotation_v1 import BIAS, BUY, COST, D, INPUT, MIX, N, OFFSET, RATE, READ, change, data, initial, logit, objective, rollout

K, P = D+2, (D+7)*(D+2)


def perpendicular(h):
    a, b = h.chunk(2, -1)
    return torch.cat((-b, a), -1)


class Sensitivity:
    def __init__(self, w):
        batch = len(w)
        self.s = w.new_zeros(batch, K, P)
        self.indices = torch.arange(K, device=w.device)
        self.s[:, self.indices, BIAS*K+self.indices] = 1
        # Flattened W indices of each column of the fast row's write map.
        grid = torch.arange(P, device=w.device).view(-1, K)
        self.matrix = torch.cat((grid[:D, :D].T, grid[MIX:RATE+1, :D]), 0)
        self.input = torch.cat((grid[INPUT, :D], grid[OFFSET, 1:3]))

    def propagate(self, w, x):
        h = w[:, BIAS, :D]
        m = w[:, BIAS, D:D+1]
        g = w[:, BIAS, -1:].sigmoid()
        u = m.cos()*h + m.sin()*perpendicular(h)
        a = torch.cat((w[:, :D, :D], w[:, MIX:RATE+1, :D].mT), 2)
        b = torch.cat((w[:, INPUT, :D], w[:, OFFSET, 1:3]), 1)
        z = ((u.unsqueeze(1) @ a).squeeze(1) + x[:, None]*b).tanh()
        gain = g*(1-z.square())
        # Input-by-output Jacobian of the fast row given the slow rows.
        j = w.new_empty(len(w), K, K)
        j[:, :D] = (m.cos()[:, :, None]*a - m.sin()[:, :, None]*perpendicular(a.mT).mT)*gain[:, None]
        j[:, D] = (perpendicular(u).unsqueeze(1) @ a).squeeze(1)*gain
        j[:, D+1] = g*(1-g)*(z-F.pad(h, (0, 2)))
        j.diagonal(dim1=1, dim2=2)[:, :D] += 1-g
        j.diagonal(dim1=1, dim2=2)[:, D:] += 1
        self.s = j.mT @ self.s
        # Direct paths through the current transition, controls and input.
        self.s[:, self.indices[:, None], self.matrix] += gain[:, :, None]*u[:, None, :]
        self.s[:, self.indices, self.input] += gain*x[:, None]

    def read(self, w, row):
        derivative = (w[:, row:row+1, :D] @ self.s[:, :D]).squeeze(1)
        derivative[:, row*K:row*K+D] += w[:, BIAS, :D]
        if row == BUY:
            derivative[:, OFFSET*K] += 1
        return derivative


@torch.no_grad()
def online(start, y, draws, delay, sampled=True, truncate=None, trace_type=Sensitivity):
    w = start.expand(len(y), -1, -1)
    trace = trace_type(w)
    grad = w.new_zeros(len(w), P)
    eligibility = torch.zeros_like(grad)
    reward_sum = w.new_zeros(len(w))
    for t in range(N+delay):
        if truncate and t and not t % truncate:
            trace = trace_type(w)
        if t < N:
            if sampled:
                prob = logit(w).sigmoid()
                a = (draws[:, t] < prob).to(y.dtype)
                eligibility.addcmul_(trace.read(w, BUY), (prob-a)[:, None])
            else:
                a = torch.ones_like(y[:, t])
            x = a*y[:, t]
            reward = -COST*a
        else:
            x = reward = w.new_zeros(len(w))
        trace.propagate(w, x)
        w = w + change(w, x)
        if t >= delay:
            error = (w[:, BIAS, :D]*w[:, READ, :D]).sum(-1)-y[:, t-delay]
            grad.addcmul_(trace.read(w, READ), 2*error[:, None])
            reward = reward+1-error.square()
        if sampled:
            # Reordering the score times future returns makes credit online.
            centered = (reward-reward.mean())*(len(y)/(len(y)-1))
            grad.addcmul_(eligibility, centered[:, None])
        reward_sum += reward
    return grad/N, reward_sum/N


def reference(start, y, draws, delay, sampled):
    w = start.detach().expand(len(y), -1, -1).requires_grad_()
    pred, a, l, _ = rollout(w, y, draws if sampled else -torch.ones_like(draws), delay)
    # The rollout emits float32 bits. Keep BCE and costs in the audit dtype.
    a = a.to(y.dtype)
    loss = objective(pred, a, l, y, delay) if sampled else (pred-y).square().mean()
    grad, = torch.autograd.grad(loss*len(y), w)
    return grad.flatten(1), (1-(pred.detach()-y).square()-COST*a).mean(1)


def metrics(estimate, exact):
    a, b = estimate.mean(0), exact.mean(0)
    return dict(mean_cos=float(F.cosine_similarity(a,b,dim=0)),
                mean_error=float((a-b).norm()/b.norm()),
                lane_cos=float(F.cosine_similarity(estimate, exact).mean()),
                lane_error=float((estimate-exact).norm()/exact.norm()),
                variance_ratio=float(estimate.var(0).sum()/exact.var(0).sum()))


def audit(start, label, writer, variants):
    torch.manual_seed(1)
    summary = {}
    for sampled in (False, True):
        outputs = {name: [] for name in ("exact", *variants)}
        for _ in range(4):
            y, u = data(128)
            exact, scores = reference(start, y, u, 24, sampled)
            outputs["exact"].append(exact)
            for name, kwargs in variants.items():
                grad, actual = online(start, y, u, 24, sampled, **kwargs)
                torch.testing.assert_close(actual, scores, atol=2e-5, rtol=1e-4)
                outputs[name].append(grad)
        ref = torch.cat(outputs.pop("exact"))
        for name, batches in outputs.items():
            key = ("sampled_" if sampled else "forced_")+name
            summary[key] = metrics(torch.cat(batches), ref)
            for k,v in summary[key].items():
                writer.add_scalar(f"{label}/{key}/{k}", v, 0)
            print(label, key, summary[key], flush=True)
    return summary


def main(name, variants):
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    folder = Path("runs")/f"Toy__{name}__1__{int(time.time())}"
    with SummaryWriter(str(folder)) as writer:
        results = {}
        for label, start in (("initial", initial().detach()), ("trained", torch.load(args.checkpoint, map_location="cuda", weights_only=True))):
            results[label] = audit(start, label, writer, variants)
            (folder/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main("forward_v1", dict(stream={}, short=dict(truncate=8)))
