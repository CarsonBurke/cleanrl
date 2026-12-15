"""Conditional gradient audit on the fully writable v3 model.

Fit continuation values and their derivatives by backward regression.
Use one-step policy scores and pathwise derivatives through every write.
Compare short, corrected, and full credit on independent continuations.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .self_v3 import BIAS, COST, D, N, READ, change, data, initial, logit

DELAY, BLOCK, END = 24, 8, N+24
FIT, GROUPS, REPEATS, CHUNK = 4096, 16, 512, 512


@torch.no_grad()
def collect(start, n, paired=False, transition=change):
    y, u = data(n)
    if paired:
        for v in (y, u):
            v[:, :BLOCK] = v[::REPEATS, :BLOCK].clone().repeat_interleave(REPEATS, 0)
    fresh = torch.randint(2, (n, BLOCK), device="cuda").float()*2-1
    w = start.expand(n, -1, -1)
    states, buys, scores, expected = {}, [], [], []
    for t in range(END):
        if t % BLOCK == 0 and t:
            states[t] = w
        sign = y[:, t] if t < N else y.new_zeros(n)
        a = (u[:, t] < logit(w).sigmoid()).float() if t < N else torch.zeros_like(sign)
        if paired and t < BLOCK:
            y[:, t] = torch.where(a.bool(), sign, fresh[:, t])
        buys.append(a)
        w = w + transition(w, a*sign)
        reward = conditional = -COST*a
        if t >= DELAY:
            pred = (w[:, BIAS, :D]*w[:, READ, :D]).sum(-1)
            label = y[:, t-DELAY]
            reward = reward + 1 - (pred-label).square()
            # Skipped fair signs never enter the v3 model. Integrate them out.
            conditional = conditional + 2*pred*label*buys[t-DELAY] - pred.square()
        scores.append(reward)
        expected.append(conditional)
    return states, F.pad(y, (0, DELAY)), torch.stack(buys, 1), torch.stack(scores, 1), torch.stack(expected, 1)


def suffix(r):
    return r.flip(1).cumsum(1).flip(1)


def gradient(batch, start, stop, tail, baseline, marginal=True, transition=change):
    states, signs, buys, raw, integrated = batch
    scores = integrated if marginal else raw
    results = []
    for i in range(0, len(scores), CHUNK):
        ix = slice(i, i+CHUNK)
        w0 = states[start][ix].detach().requires_grad_()
        w = w0
        returns = suffix(scores[ix, start:stop]) + tail[ix, :1]
        loss = w.new_zeros(len(w))
        for t in range(start, stop):
            a = buys[ix, t]
            if t < N:
                # Negative log probability times advantage has the correct
                # sign for minimizing expected negative return.
                nll = F.binary_cross_entropy_with_logits(logit(w), a, reduction="none")
                loss = loss + nll*(returns[:, t-start]-baseline[t])
            w = w + transition(w, a*signs[ix, t])
            if t >= DELAY:
                pred = (w[:, BIAS, :D]*w[:, READ, :D]).sum(-1)
                target = signs[ix, t-DELAY]
                if marginal:
                    target = target*buys[ix, t-DELAY]
                loss = loss + (pred-target).square()
        loss = loss + (w.flatten(1)*tail[ix, 1:]).sum(1)
        g, = torch.autograd.grad(loss.sum(), w0)
        results.append(torch.cat((returns[:, :1], g.flatten(1)), 1))
    return torch.cat(results)


def features(w):
    h = w[:, BIAS, :D].contiguous()
    r, c = torch.triu_indices(D, D, device=w.device)
    return torch.cat((h, h[:, r]*h[:, c]), 1)


def fit_model(w, targets):
    x = features(w)
    center, scale = x.mean(0), x.std(0).clamp_min(1e-5)
    x = (x-center)/scale
    mean = targets.mean(0)
    gram = x.T @ x
    gram.diagonal().add_(len(x)*.1)
    coeff = torch.linalg.solve(gram, x.T @ (targets-mean))
    return center, scale, mean, coeff


def predict(model, w):
    center, scale, mean, coeff = model
    return mean + ((features(w)-center)/scale) @ coeff


def zero_tail(batch):
    states = batch[0][BLOCK]
    return states.new_zeros(len(states), 1+states[0].numel())


def fit(batch, baseline, transition=change):
    tail = zero_tail(batch)
    models = {}
    for t in reversed(range(2*BLOCK, END, BLOCK)):
        target = gradient(batch, t, t+BLOCK, tail, baseline, transition=transition)
        state = batch[0][t]
        models[t] = fit_model(state, target)
        tail = predict(models[t], state)
    return models


def stats(est, ref):
    # Empirical means are always measurable. Separately report the signed
    # variance-corrected estimate, which can be unresolved for noisy fits.
    def within(x):
        return x.var(1).sum(1).mean()
    def power(x):
        return x.mean(1).square().sum(1).mean()
    a, b = est.mean(1).flatten(), ref.mean(1).flatten()
    variance = within(ref)
    signal = power(ref) - variance / ref.size(1)
    norms = ref.square().sum(-1).flatten()
    bias2 = power(est-ref) - within(est-ref)/ref.size(1)
    return dict(empirical_relative_error=float((a-b).norm()/b.norm()),
                empirical_cosine=float(F.cosine_similarity(a,b,dim=0)),
                variance=float(within(est)/variance),
                signal_over_variance=float(signal/variance),
                bias2_over_variance=float(bias2/variance),
                largest_share=float(norms.max()/norms.sum()))


def evaluate(model_name, start, writer):
    torch.manual_seed(1)
    bank = collect(start, FIT)
    independent = collect(start, FIT)
    baseline = suffix(independent[-1]).mean(0)
    del independent
    models = fit(bank, baseline)
    del bank
    test = collect(start, GROUPS*REPEATS, paired=True)
    assert (test[0][BLOCK][::REPEATS].repeat_interleave(REPEATS, 0) == test[0][BLOCK]).all()
    empty = zero_tail(test)
    def grad(t, tail, marginal=True):
        return gradient(test, BLOCK, t, tail, baseline, marginal)[:, 1:].reshape(GROUPS, REPEATS, -1)

    ref = grad(END, empty)
    report = {}
    def record(name, estimate, cost):
        metrics = stats(estimate, ref)
        metrics["backward_steps"] = cost
        metrics["variance_cost_ratio"] = metrics["variance"]*cost/(report.get("full", metrics)["variance"]*(END-BLOCK))
        report[name] = metrics
        print(model_name, name, {k:round(v,5) for k,v in metrics.items()}, flush=True)
        for k,v in metrics.items():
            writer.add_scalar(model_name+"/"+k+"/"+name, v, 0)

    record("full", ref, END-BLOCK)
    record("raw", grad(END, empty, False), END-BLOCK)
    for horizon in (8, 24, 40):
        t = BLOCK+horizon
        neutral = empty.clone()
        neutral[:, 0] = baseline[t]  # center only the truncated return
        record(f"short{horizon}", grad(t, neutral), horizon)
        approx = grad(t, predict(models[t], test[0][t]))
        record(f"boot{horizon}", approx, horizon)
        # Exact design variance of Bernoulli residual correction conditional
        # on the samples, integrated over the independent audit coin.
        ratio = (ref-approx).square().sum(-1).mean()/ref.var(1).sum(-1).mean()
        for p in (.125, .5):
            inflation = 1+(1/p-1)*float(ratio)
            cost = horizon+p*(END-BLOCK-horizon)
            key = f"corrected{horizon}_p{p}"
            report[key] = dict(variance_ratio=inflation, backward_steps=cost,
                               variance_cost_ratio=inflation*cost/(END-BLOCK))
            print(model_name, key, report[key], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    folder = Path("runs") / f"Toy__credit_v2__1__{int(time.time())}"
    with SummaryWriter(str(folder)) as writer:
        results = {}
        for name, w in (("trained", torch.load(args.checkpoint, weights_only=True, map_location="cuda")), ("initial", initial().detach())):
            results[name] = evaluate(name, w, writer)
            (folder/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
