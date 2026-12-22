"""Toy 2: does a learner-time value fix the myopia of one-step expected improvement?

Same final-game bandit as toy 1. Q(b, i) predicts the improvement-to-go E[Phi_N - Phi_k | belief b, pull i, then follow Q]:
the sum of all future one-step improvements of the calibrated potential Phi = max posterior mean. It is trained only on
imagined lifetimes sampled from the prior (the agent's own belief dynamics), never on the evaluation bandits.
Permutation-invariant over arms (DeepSets). Budget varies per lifetime so the remaining budget is an input.
"""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn

import bandit_final as base  # noqa: E402  (same directory, run with the folder on sys.path)

P = argparse.ArgumentParser()
P.add_argument("--arms", type=int, default=10)
P.add_argument("--noise", type=float, default=3.0)
P.add_argument("--budgets", type=int, nargs="+", default=[30, 100, 300, 1000])
P.add_argument("--iterations", type=int, default=60)
P.add_argument("--sims", type=int, default=4096)
P.add_argument("--record-frac", type=float, default=0.03)
P.add_argument("--eval-trials", type=int, default=20000)
P.add_argument("--out", default="benchmarks/improvement_toys_v1/results/bandit_learner_value.json")
ARGS, _ = P.parse_known_args()
DEV = "cuda"
F = 6


def features(b, remaining):
    m, prec = b.mean, b.prec
    sd = prec.rsqrt()
    sd_change = torch.sqrt(1.0 / prec - 1.0 / (prec + b.prec_obs))
    top2 = m.topk(2, dim=1).values
    best_other = torch.where(m >= top2[:, :1], top2[:, 1:2], top2[:, :1])
    gap = m - best_other
    r = remaining.float()[:, None].expand_as(m)
    return torch.stack([gap, sd, sd_change, gap / sd_change, torch.log1p(r), r * sd_change], -1)


class QNet(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(F, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.rho = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, x):  # (T, K, F) -> (T, K)
        e = self.phi(x)
        pooled = e.mean(1, keepdim=True).expand_as(e)
        return self.rho(torch.cat([e, pooled], -1)).squeeze(-1)


def simulate(q, budgets, noise, gen, eps, record_frac=0.0, mu=None):
    T = budgets.numel()
    K = ARGS.arms
    mu = torch.randn(T, K, device=DEV, generator=gen) if mu is None else mu
    b = base.Beliefs(T, K, noise)
    rows = torch.arange(T, device=DEV)
    rec_x, rec_a, rec_phi, rec_t = [], [], [], []
    phi_final = torch.zeros(T, device=DEV)
    for k in range(int(budgets.max())):
        live = k < budgets
        x = features(b, budgets - k)
        with torch.no_grad():
            qv = q(x)
        arm = (qv + 1e-6 * torch.rand_like(qv)).argmax(1)
        explore = torch.rand(T, device=DEV, generator=gen) < eps
        arm = torch.where(explore, torch.randint(0, K, (T,), device=DEV, generator=gen), arm)
        if record_frac:
            pick = live & (torch.rand(T, device=DEV, generator=gen) < record_frac)
            idx = pick.nonzero().squeeze(1)
            rec_x.append(x[idx]); rec_a.append(arm[idx]); rec_phi.append(b.phi()[idx]); rec_t.append(idx)
        obs = mu[rows, arm] + noise * torch.randn(T, device=DEV, generator=gen)
        obs = torch.where(live, obs, torch.zeros_like(obs))
        arm = torch.where(live, arm, torch.zeros_like(arm))
        n_before, s_before = b.n.clone(), b.s.clone()
        b.update(arm, obs)
        b.n = torch.where(live[:, None], b.n, n_before)
        b.s = torch.where(live[:, None], b.s, s_before)
    phi_final = b.phi()
    commit = b.mean.argmax(1)
    if record_frac:
        t = torch.cat(rec_t)
        target = phi_final[t] - torch.cat(rec_phi)  # Monte Carlo improvement-to-go
        return torch.cat(rec_x), torch.cat(rec_a), target
    return mu, commit


def main():
    gen = torch.Generator(device=DEV).manual_seed(1)
    q = QNet().to(DEV)
    opt = torch.optim.Adam(q.parameters(), lr=1e-3)
    log = []
    for it in range(ARGS.iterations):
        eps = max(0.05, 0.5 * (1 - it / (0.6 * ARGS.iterations)))
        budgets = torch.exp(torch.empty(ARGS.sims, device=DEV).uniform_(math.log(20), math.log(1200), generator=gen)).long()
        X, A, Y = simulate(q, budgets, ARGS.noise, gen, eps, ARGS.record_frac)
        for epoch in range(4):
            perm = torch.randperm(Y.numel(), device=DEV, generator=gen)
            for chunk in perm.split(4096):
                pred = q(X[chunk]).gather(1, A[chunk, None]).squeeze(1)
                loss = (pred - Y[chunk]).pow(2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        log.append({"it": it, "eps": eps, "loss": loss.item(), "n": Y.numel()})
        print(f"it {it} eps {eps:.2f} loss {loss.item():.4f} samples {Y.numel()}", flush=True)
    out = {"args": vars(ARGS), "train": log, "eval": {}}
    eval_gen = torch.Generator(device=DEV).manual_seed(1)
    for N in ARGS.budgets:
        mu = torch.randn(ARGS.eval_trials, ARGS.arms, device=DEV, generator=eval_gen)
        budgets = torch.full((ARGS.eval_trials,), N, device=DEV, dtype=torch.long)
        mu, commit = simulate(q, budgets, ARGS.noise, gen, 0.0, 0.0, mu=mu)
        rows = torch.arange(mu.shape[0], device=DEV)
        sr = (mu.max(1).values - mu[rows, commit]).mean().item()
        refs = {p: base.run(p, N, mu, ARGS.noise, gen)["simple_regret"] for p in ("knowledge_gradient", "top_two_thompson", "uniform")}
        out["eval"][N] = {"learner_value": sr, **refs}
        print(f"N={N} learner_value {sr:.3f} " + " ".join(f"{k} {v:.3f}" for k, v in refs.items()), flush=True)
    Path(ARGS.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
