"""Bias and variance of the meta-gradient estimators at a fixed rule theta, against the finite-difference
ground truth of the lifetime objective J = mean executed reward over a lifetime.

  tbptt K:  v9's estimator averaged over many lifetimes and all stages (its expectation), raw and per-agent
            unit-normalized (v9), K in 1..16 and 'all' (chain back to lifetime start, data still held fixed).
  ES:       antithetic CRN pairs, NRES at frozen theta: cosine of the average of n meta-steps' estimates
            with the truth (n meta-steps = n x 8 pair-writes, the toy population), ES on the 12 control
            coordinates vs on all 126 rule coordinates (projected on the control coordinates).
usage: bias.py [--theta init|PATH.json] [--out FILE]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meta import P, batched, flat_keys, paired_fresh, paired_rollout  # noqa: E402
from toy import T, evaluate, fresh_state, init_theta, logp, rollout, true_gradient, write  # noqa: E402


def cos(a, b):
    return (a @ b / (a.norm() * b.norm() + 1e-30)).item()


def tbptt_expectation(th, Ks, B=1024, seed=5):
    gen = torch.Generator().manual_seed(seed)
    state = fresh_state(B, gen)
    states, datas = [state], []
    with torch.no_grad():
        for _ in range(T):
            d = rollout(state, gen)
            datas.append(d)
            state = write(th, state, d)
            states.append(state)
    out = {}
    for K in Ks:
        raw, unit, per_stage = torch.zeros(12), torch.zeros(12), []
        for t in range(1, T):
            k = min(K, t)
            leaf = th["sched"].expand(B, 3, 4).clone().requires_grad_()
            thb = {**th, "sched": leaf}
            s = states[t - k]
            for j in range(t - k, t):
                s = write(thb, s, datas[j])
            loss = -(datas[t]["adv"] * logp(s, datas[t])).mean(1).sum()
            g = torch.autograd.grad(loss, leaf)[0].reshape(B, -1)
            raw += g.sum(0)
            unit += (g / g.norm(dim=1, keepdim=True).clamp_min(1e-30)).sum(0)
            per_stage.append(g.mean(0))
        out[K] = (-raw, -unit, [-x for x in per_stage])  # ascent directions
    return out


def es_draws(th, keys, sigma, steps, seed=7):
    """Per-meta-step NRES estimates (ascent) with theta frozen, P staggered workers in CRN pairs."""
    gen, ng = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 1)
    npair = P // 2
    dim = sum(th[k].numel() for k in keys)
    centre = flat_keys(th, keys)
    state = paired_fresh(P, gen, True)
    end = ((torch.arange(P) // 2 * 2 + 2) * T // P)
    eps = torch.randn(npair, dim, generator=ng)
    draws = []
    with torch.no_grad():
        for _ in range(steps):
            per = torch.stack((centre + sigma * eps, centre - sigma * eps), 1).reshape(P, -1)
            thw = batched(th, per, keys)
            d = paired_rollout(state, gen, True)
            r = d["r"].mean(1).view(npair, 2)
            draws.append((eps * ((r[:, 0] - r[:, 1]) / (2 * sigma))[:, None]).mean(0))
            state = write(thw, state, d)
            done = state["t"] >= end
            if done.any():
                fresh = paired_fresh(P, gen, True)
                state = {k: torch.where(done.view(-1, *[1] * (v.dim() - 1)), fresh[k], v) for k, v in state.items()}
                end = torch.where(done, torch.full_like(end, T), end)
                pd = done.view(npair, 2)[:, 0]
                eps = torch.where(pd[:, None], torch.randn(npair, dim, generator=ng), eps)
    return torch.stack(draws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", default="init")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    th = init_theta()
    if a.theta != "init":
        th["sched"] = torch.tensor(json.loads(Path(a.theta).read_text())["sched"])
    J = evaluate(th, 8192, 3)[0].mean().item()
    truth = true_gradient(th, ["sched"])
    print(f"theta={a.theta} J={J:.3f} |truth|={truth.norm():.3f}")
    print("truth (rows: log step, log sigma, momentum; cols: age basis 0..1):")
    print(truth.view(3, 4).numpy().round(3))
    res = {"J": J, "truth": truth.tolist(), "tbptt": {}, "es": {}}
    exp = tbptt_expectation(th, [1, 2, 4, 8, 16, 60])
    for K, (raw, unit, stages) in exp.items():
        print(f"tbptt K={K:2d}: cos(raw mean, truth)={cos(raw, truth):+.3f} cos(unit mean, truth)={cos(unit, truth):+.3f}"
              f"  sign(log sigma row) {raw.view(3, 4)[1].sign().tolist()} vs truth {truth.view(3, 4)[1].sign().tolist()}")
        res["tbptt"][K] = {"cos_raw": cos(raw, truth), "cos_unit": cos(unit, truth), "raw": raw.tolist()}
    for keys, sig in ((["sched"], 0.1), (["sched", "W1", "b1", "W2", "b2"], 0.1)):
        draws = es_draws(th, keys, sig, 2000)[:, :12]
        line = []
        for n in (1, 10, 30, 100, 300, 1000, 2000):
            line.append(f"n={n}:{cos(draws[:n].mean(0), truth):+.2f}")
        snr = (draws.mean(0).norm() / (draws.std(0).norm() + 1e-30)).item()
        print(f"ES dims={sum(th[k].numel() for k in keys)}: " + " ".join(line) + f" per-step SNR={snr:.3f}")
        res["es"][str(len(keys))] = {"cos": line, "snr": snr}
    if a.out:
        Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
