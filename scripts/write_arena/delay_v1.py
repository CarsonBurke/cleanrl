"""Learn a delayed impulse response from externally scored predictions.

A dense linear writer changes a fixed-size vector of fast weights. A single
Bellman backup per batch predicts the effect of a write at every future lag.
Compare its gradient with full differentiation and truncated credit.
"""
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime

N, WIDTH, BATCH, STEPS = 64, 40, 256, 1200
COST = .3


def responses(a, c, length):
    # Row-vector state convention. Column k is A^k c.
    cols = c[:, None]
    power = a
    while cols.size(1) < length:
        cols = torch.cat((cols, power @ cols), 1)
        power = power @ power
    return cols[:, :length]


def backup(a, c, prior):
    return torch.cat((c[:, None], a @ prior[:, :-1]), 1)


def toeplitz(v, index):
    return F.pad(v, (0, 1))[index]


def train(delay, method, folder):
    torch.manual_seed(1)
    gen = torch.Generator(device="cuda").manual_seed(1)
    length = N + delay
    idx = torch.arange(length, device="cuda")
    lag = idx[None, :] - idx[:, None]
    index = lag.clamp_min(-1)
    # Initialise dense, untied dynamics with no preferred delay.
    a = torch.nn.Parameter(torch.nn.init.orthogonal_(torch.empty(WIDTH, WIDTH, device="cuda")) * .93)
    b, c = [torch.nn.Parameter(torch.randn(WIDTH, device="cuda") * .08) for _ in range(2)]
    params = [a, b, c]
    opt = torch.optim.Adam(params, lr=.002, fused=True)
    prior = a.new_zeros(WIDTH, length)
    value = a.new_zeros(())
    writer = SummaryWriter(str(folder / f"{delay}_{method}"))

    def sample(batch, rng):
        y = torch.randint(2, (batch, N), device="cuda", generator=rng).float()*2-1
        u = torch.rand(y.shape, device="cuda", generator=rng)
        return y, u

    def step(y, u):
        # Persistent random exploration identifies the purchase benefit.
        buy = u < torch.where(value > COST, .9, .25)
        x = F.pad(y * buy, (0, delay))
        opt.zero_grad(set_to_none=True)
        if method == "bptt":
            h = x.new_zeros(len(x), WIDTH)
            states = []
            for obs in x.unbind(1):
                h = h @ a + obs[:, None] * b
                states.append(h)
            output = torch.stack(states, 1) @ c
            loss = (output[:, delay:] - y).square().mean()
            loss.backward()
            output = output.detach()
        with torch.no_grad():
            # Forward dynamics via the impulse response of the dense writer.
            exact = responses(a, c, length)
            impulse = b @ exact
            if method != "bptt":
                output = x @ toeplitz(impulse, index)
            residual = F.pad(output[:, delay:] - y, (delay, 0))
            grad = 2 * residual / y.numel()
            # Under linear dynamics, removing a purchased observation changes
            # each later output by x_i * impulse[j-i]. Score this intervention
            # using the actual settled quadratic reward, including interference.
            influence = toeplitz(impulse, index)[:N, delay:]
            if method == "myopic":
                influence = influence * (lag[:N, delay:] == 0)
            gain = influence.square().sum(1) - 2*y*(residual[:, delay:] @ influence.T)
            value.lerp_((gain * buy).sum()/buy.sum().clamp_min(1), .05)
            # Compute the exact local states with a second forward scan.
            if method != "bptt" or method == "bptt" and not hasattr(step, "checked"):
                kernels = responses(a.T, b, length).T
                history = (x @ F.pad(kernels, (0, 0, 0, 1))[index].flatten(1)).view(len(x), length, WIDTH)
                if method == "bootstrap":
                    prior.copy_(backup(a, c, prior))
                    jac = prior
                elif method in ("short", "myopic"):
                    jac = exact * (idx < (4 if method == "short" else 1))
                else:
                    jac = exact
                # dL/dh_i = sum over later errors times the predicted read derivative.
                weights = F.pad(jac.T, (0, 0, 0, 1))[index.T]
                adj = (grad @ weights.flatten(1)).view(len(x), length, WIDTH)
                ga = history[:, :-1].flatten(0, 1).T @ adj[:, 1:].flatten(0, 1)
                gb = x.flatten() @ adj.flatten(0, 1)
                gc = grad.flatten() @ history.flatten(0, 1)
                if method == "bptt":
                    for param, g in zip(params, (ga, gb, gc)):
                        torch.testing.assert_close(param.grad, g, atol=1e-5, rtol=1e-4)
                    step.checked = True
                else:
                    a.grad, b.grad, c.grad = ga, gb, gc
            torch.nn.utils.clip_grad_norm_(params, .5)
            opt.step()

    @torch.no_grad()
    def evaluate(count):
        y, _ = sample(4096, torch.Generator(device="cuda").manual_seed(11))
        impulse = b @ responses(a, c, length)
        pred = y @ toeplitz(impulse, index)[:N, delay:]
        forced = 1 - (pred - y).square().mean() - COST
        metrics = dict(net=torch.where(value > COST, forced, 0.), forced=forced,
                       gain=value, peak=impulse[delay], leakage=impulse.square().sum()-impulse[delay].square())
        record = {k: float(v) for k,v in metrics.items()}
        for k,v in record.items():
            writer.add_scalar(k, v, count)
        print(delay, method, count, record, flush=True)
        return record

    for i in range(1, STEPS+1):
        step(*sample(BATCH, gen))
        if i in (100, 400, 800, STEPS):
            result = evaluate(i)
    writer.close()
    return result


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    folder = Path("runs") / f"Toy__write_delay_v1__1__{int(time.time())}"
    results = {}
    for delay in (24, 8):
        for method in ("bootstrap", "short", "bptt", "myopic"):
            results[f"{delay}_{method}"] = train(delay, method, folder)
            (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
