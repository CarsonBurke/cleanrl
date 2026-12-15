"""One writable matrix. Its rows include its own transition, input, bias,
prediction and purchase weights. Each row emits its own dense change,
including the coefficient controlling its next change. Only W0 is trained.
Add previous payoff as an online observation and settle the same network's
continuation estimates against realized rewards with an undiscounted trace.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime

D, N, BATCH, COST = 48, 64, 128, .30
INPUT, BIAS, READ, BUY, OFFSET, MIX, RATE = range(D, D+7)


PAYOFF, VALUE = D+7, D+8


def initial():
    w = torch.randn(D+7, D+2, device="cuda") * .05
    w[:D, :D] = 1.02 * torch.nn.init.orthogonal_(torch.empty(D, D, device="cuda"))
    w[BIAS, :D] = 0
    w[OFFSET, 0] = 0
    # Start from a fast bias and slow coefficients. All rates are writable.
    w[:, -1] = -7.5
    w[BIAS, -1] = 5.
    heads = torch.zeros(2, D+2, device="cuda")
    heads[:, -1] = -7.5
    return torch.nn.Parameter(torch.cat((w, heads)))


def change(w, obs, previous_reward):
    # Each row controls how much of the current bias to mix into its own
    # write. Both mixing and update logits are themselves updated.
    features = w[:, :, :D] + w[:, :, -2:-1] * w[:, BIAS:BIAS+1, :D]
    # Predict changes to the two control logits with writable output
    # weights, so writing a new bias need not erase its own update rate.
    matrix = torch.cat((w[:, :D, :D], w[:, MIX:RATE+1, :D].mT), 2)
    z = features @ matrix + obs[:, None, None] * torch.cat((w[:, INPUT, :D], w[:, OFFSET, 1:3]), 1)[:, None]
    reward_input = torch.cat((w[:, PAYOFF, :D], w[:, OFFSET, 4:6]), 1)
    z = z + previous_reward[:, None, None] * reward_input[:, None]
    target = z.tanh()
    delta = torch.cat((target[:, :, :D] - w[:, :, :D], target[:, :, D:]), 2)
    return w[:, :, -1:].sigmoid() * delta


def logit(w):
    return (w[:, BIAS, :D] * w[:, BUY, :D]).sum(-1) + w[:, OFFSET, 0]


def rollout(start, y, u, delay, greedy=False, intervention="all"):
    w = start.expand(len(y), -1, -1)
    prices, logits, predictions, values = [], [], [], []
    previous_reward = torch.zeros_like(y[:, 0])
    if intervention != "all":
        mask = torch.zeros_like(start)
        if intervention == "bias":
            mask[BIAS] = 1
        elif intervention == "no_dynamics":
            mask[D:] = 1
        elif intervention != "none":
            raise ValueError(intervention)
    for i in range(N+delay):
        values.append((w[:, BIAS, :D] * w[:, VALUE, :D]).sum(-1) + w[:, OFFSET, 3])
        if i < N:
            l = logit(w)
            logits.append(l)
            a = (l > 0 if greedy else u[:, i] < l.sigmoid()).float()
            prices.append(a)
            x = a*y[:, i]
        else:
            x = torch.zeros_like(y[:, 0])
            a = x
        delta = change(w, x, previous_reward)
        if intervention != "all":
            delta = delta * mask
        w = w + delta
        previous_reward = -COST*a
        if i >= delay:
            predictions.append((w[:, BIAS, :D] * w[:, READ, :D]).sum(-1))
            previous_reward = previous_reward + 1 - (predictions[-1]-y[:, i-delay]).square()
    return torch.stack(predictions, 1), torch.stack(prices, 1), torch.stack(logits, 1), w, torch.stack(values, 1)


def objective(pred, buy, logits, values, y, delay):
    error = (pred-y).square()
    reward = F.pad(1-error.detach(), (delay, 0)) - COST*F.pad(buy, (0, delay))
    # V is expressed in units of eight reward points. Terminal V is zero.
    # Sum all future TD errors. Each interim prediction cancels exactly.
    baseline = 8 * values.detach()
    td = reward + F.pad(baseline[:, 1:], (0, 1)) - baseline
    credit = td.flip(1).cumsum(1).flip(1)
    target = (credit + baseline) / 8
    adv = credit[:, :N]
    adv = (adv-adv.mean(0)) * len(y)/(len(y)-1)
    score = F.binary_cross_entropy_with_logits(logits, buy, reduction="none")
    return (error + score * adv).mean() + .01 * (values-target).square().mean()


def data(n):
    return torch.randint(2, (n, N), device="cuda").float()*2-1, torch.rand(n, N, device="cuda")


def train(delay, steps, folder):
    torch.manual_seed(1)
    start = initial()
    opt = torch.optim.Adam([start], lr=.002, fused=True)
    writer = SummaryWriter(str(folder))
    test, u = data(1024)
    y, draws = data(BATCH)

    def update():
        opt.zero_grad(set_to_none=True)
        pred, a, l, _, values = rollout(start, y, draws, delay)
        objective(pred, a, l, values, y, delay).backward()
        # Individual gradients fit in FP32 but their sum of squares can
        # overflow. Preserve the same global clipping rule in FP64.
        norm = start.grad.double().norm()
        start.grad.mul_((.5 / (norm+1e-6)).clamp_max(1).float())
        opt.step()
        return norm

    @torch.no_grad()
    def evaluate(step, mode):
        pred, a, _, end, values = rollout(start, test, u, delay, True, mode)
        gross = 1-(pred-test).square().mean()
        report = dict(start_value=float(8*values[:, 0].mean()/N), net=float(gross-COST*a.mean()), buy=float(a.mean()), gross=float(gross),
                      dynamics_change=float((end[:, :D]-start[:D]).flatten(1).norm(dim=1).mean()))
        for key, v in report.items():
            writer.add_scalar(mode+"/"+key, v, step)
        print(delay, step, mode, report, flush=True)
        return report

    for step in range(1, steps+1):
        y.random_(2).mul_(2).sub_(1)
        draws.uniform_()
        norm = update()
        if step in (32, 100, 400, 800, steps):
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite gradient norm")
            writer.add_scalar("grad_norm", float(norm), step)
            print("grad_norm", step, float(norm), flush=True)
            main = evaluate(step, "all")
    results = {"all": main}
    for mode in ("no_dynamics", "bias", "none"):
        results[mode] = evaluate(steps, mode)
    torch.save(start.detach().cpu(), folder / "start.pt")
    writer.close()
    (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=int, default=24)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    train(args.delay, 1200, Path("runs") / f"Toy__self_v6_d{args.delay}__1__{int(time.time())}")
