"""Delayed credit with a fixed-size dense writer and randomized purchase credit.

For row state w' = w A + x b and prediction w' c, the impulse at lag k
is b A^k c. Learn the read sensitivity J[k+1] from A J[k] once per batch.
Contract external prediction errors with earlier inputs first. The resulting
gradient needs no per-example state tape or backward recurrent pass.
"""
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .delay_v1 import COST, N, WIDTH, backup, responses, toeplitz

BATCH, STEPS = 256, 1200


def check_relative(actual, expected):
    # The forward scans sum in a different order. Compare total gradient
    # error relative to the tensor norm, including near-cancelling entries.
    relative = (actual - expected).norm() / expected.norm().clamp_min(1e-6)
    if not relative < 1e-4:
        raise AssertionError(f"relative L2 error {relative}")


def contract(forward, jac, coefficients):
    # For impulse lag i+j+1, d/dA contributes outer(b A^i, A^j c).
    size = len(coefficients)
    hankel = F.pad(coefficients[1:], (0, size)).unfold(0, size, 1)
    return forward @ hankel @ jac.T, jac @ coefficients, forward @ coefficients


def purchase_value(buy, scores, prob):
    # Covariance of count with externally settled gross return. For iid
    # purchases, normalization gives the mean buy-vs-skip effect per offer.
    return ((buy.sum(1) - buy.sum(1).mean()) * scores.sum(1)).sum() / (
        (len(scores)-1) * buy.size(1) * prob * (1-prob)
    )


def unroll(x, a, b, c):
    h = x.new_zeros(len(x), len(b))
    states = []
    for obs in x.unbind(1):
        h = h @ a + obs[:, None] * b
        states.append(h)
    return torch.stack(states, 1) @ c


def train(delay, method, folder, *, depth=1):
    torch.manual_seed(1)
    gen = torch.Generator(device="cuda").manual_seed(1)
    length = N + delay
    idx = torch.arange(length, device="cuda")
    lag = idx[None, :] - idx[:, None]
    index = lag[:N, delay:].clamp_min(-1)
    a = torch.nn.Parameter(torch.nn.init.orthogonal_(torch.empty(WIDTH, WIDTH, device="cuda")) * .93)
    b, c = [torch.nn.Parameter(torch.randn(WIDTH, device="cuda") * .08) for _ in range(2)]
    params = [a, b, c]
    opt = torch.optim.Adam(params, lr=.002, fused=True)
    prior = a.new_zeros(WIDTH, length)
    value = a.new_zeros(())
    writer = SummaryWriter(str(folder / f"{delay}_{method}"))
    test = torch.randint(2, (4096, N), device="cuda", generator=torch.Generator(device="cuda").manual_seed(11)).float()*2-1
    off = torch.arange(N, device="cuda")
    diagonals = off[:, None] + idx[None, :] - delay
    valid = (diagonals >= 0) & (diagonals < N)
    gather = diagonals.clamp(0, N-1)

    @torch.no_grad()
    def evaluate(step, cosine):
        # Evaluate by actually updating the vector, independently of training's scan.
        pred = unroll(F.pad(test, (0, delay)), a, b, c)[:, delay:]
        forced = 1 - (pred - test).square().mean() - COST
        impulse = b @ responses(a, c, length)
        metrics = dict(net=torch.where(value > COST, forced, 0.), forced=forced,
                       gain=value, peak=impulse[delay], leakage=impulse.square().sum()-impulse[delay].square(),
                       cosine=cosine)
        record = {k: round(float(v), 7) for k,v in metrics.items()}
        for k,v in record.items():
            writer.add_scalar(k, v, step)
        print(delay, method, step, record, flush=True)
        return record

    for step in range(1, STEPS+1):
        audit = step in (1, 32, 100, 400, 800, STEPS)
        y = torch.randint(2, (BATCH, N), device="cuda", generator=gen).float()*2-1
        prob = torch.where(value > COST, .9, .25)
        buy = (torch.rand(y.shape, device="cuda", generator=gen) < prob).float()
        x = y * buy
        opt.zero_grad(set_to_none=True)
        if audit or method == "bptt":
            actual = unroll(F.pad(x, (0, delay)), a, b, c)[:, delay:]
            (actual - y).square().mean().backward()
        with torch.no_grad():
            forward = responses(a.T, b, length)
            pred = x @ toeplitz(c @ forward, index)
            if audit:
                check_relative(actual, pred)
            residual = pred - y
            scores = 1 - residual.square()
            if method == "myopic":
                # Only contemporaneous gross reward, with zero before scoring starts.
                now = F.pad(scores, (delay, 0))[:, :N]
                gain = ((buy-prob)*now).mean()/(prob*(1-prob))
            else:
                gain = purchase_value(buy, scores, prob)
            value.lerp_(gain, .05)
            # Sum correlations on each causal diagonal without storing a trajectory.
            cross = x.T @ residual * (2 / y.numel())
            coefficients = (cross.gather(1, gather) * valid).sum(0)
            if method == "bootstrap":
                for _ in range(depth):
                    prior.copy_(backup(a, c, prior))
                jac = prior
            elif method in ("short", "local", "myopic"):
                jac = responses(a, c, length) * (idx < (4 if method == "short" else 1))
            else:
                jac = responses(a, c, length)
            estimate = contract(forward, jac, coefficients)
            if audit:
                if method == "exact":
                    for param, g in zip(params, estimate):
                        check_relative(param.grad, g)

                def flat(grads):
                    return torch.cat([g.flatten() for g in grads])
                cosine = F.cosine_similarity(flat(estimate), flat([p.grad for p in params]), dim=0)
            if method != "bptt":
                a.grad, b.grad, c.grad = estimate
            torch.nn.utils.clip_grad_norm_(params, .5)
            opt.step()
        if audit:
            result = evaluate(step, cosine)
    writer.close()
    return result


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    folder = Path("runs") / f"Toy__write_delay_v2__1__{int(time.time())}"
    results = {}
    for delay in (24, 36):
        for method in ("bootstrap", "bptt", "local", "myopic", "short"):
            results[f"{delay}_{method}"] = train(delay, method, folder)
            (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
