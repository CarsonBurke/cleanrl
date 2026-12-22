"""Toy 1: practice for the final game. Gaussian K-armed bandit, N practice pulls, score = true mean of the arm committed to
after practice (simple regret). Normal RL maximizes reward *during* practice; the goal here is only the final commitment.

Questions it answers:
  V1  Does a cumulative-reward practice objective (what RL optimizes) lose to a final-performance one, and by how much?
  V2  Improvement potential Phi_k = believed value of the arm we would commit to now. Its one-step improvements telescope
      to the final objective only if beliefs are calibrated: E[mu_commit] == E[Phi_N]. Point-estimate beliefs (sample
      means, no epistemic uncertainty) overstate Phi (winner's curse), so an improvement objective on them is gameable.
  V3  Learning the practice policy from *realized* improvements (noisy) versus scoring experiments by *expected*
      improvement under the model (the knowledge gradient, noiseless given beliefs).
"""
import argparse
import json
import math
from pathlib import Path

import torch

P = argparse.ArgumentParser()
P.add_argument("--arms", type=int, default=10)
P.add_argument("--noise", type=float, default=3.0)
P.add_argument("--budgets", type=int, nargs="+", default=[30, 100, 300, 1000])
P.add_argument("--trials", type=int, default=20000)
P.add_argument("--out", default="benchmarks/improvement_toys_v1/results/bandit_final.json")
ARGS, _ = P.parse_known_args()
DEV = "cuda"
SQ2 = math.sqrt(2.0)


def normal_pdf(z):
    return torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def normal_cdf(z):
    return 0.5 * (1 + torch.erf(z / SQ2))


class Beliefs:
    """Conjugate N(0,1) prior, known noise. Also tracks plain sample means (the point-estimate learner's beliefs)."""

    def __init__(self, T, K, noise):
        self.prec_obs = 1.0 / noise ** 2
        self.n = torch.zeros(T, K, device=DEV)
        self.s = torch.zeros(T, K, device=DEV)

    def update(self, arm, x):
        self.n.scatter_add_(1, arm[:, None], torch.ones_like(x)[:, None])
        self.s.scatter_add_(1, arm[:, None], x[:, None])

    @property
    def prec(self):
        return 1.0 + self.n * self.prec_obs

    @property
    def mean(self):
        return self.s * self.prec_obs / self.prec

    @property
    def sample_mean(self):
        return torch.where(self.n > 0, self.s / self.n.clamp(min=1), torch.zeros_like(self.s))

    def phi(self):
        return self.mean.max(1).values

    def phi_point(self):
        return self.sample_mean.max(1).values

    def knowledge_gradient(self):
        """E[max_a m_{k+1}(a) - max_a m_k(a) | pull i], closed form for Gaussian beliefs."""
        m, prec = self.mean, self.prec
        sd_change = torch.sqrt(1.0 / prec - 1.0 / (prec + self.prec_obs))
        top2 = m.topk(2, dim=1).values
        best_other = torch.where(m >= top2[:, :1], top2[:, 1:2], top2[:, :1])
        z = -(m - best_other).abs() / sd_change
        return sd_change * (z * normal_cdf(z) + normal_pdf(z))


def run(policy, N, mu, noise, gen):
    T, K = mu.shape
    b = Beliefs(T, K, noise)
    logits = torch.zeros(T, K, device=DEV)  # learned practice policies only
    baseline = torch.zeros(T, device=DEV)
    lr = 0.5
    cum = torch.zeros(T, device=DEV)
    rows = torch.arange(T, device=DEV)
    for k in range(N):
        if policy == "uniform":
            arm = torch.full((T,), k % K, device=DEV, dtype=torch.long)
        elif policy == "greedy":
            arm = (b.mean + 1e-6 * torch.rand(T, K, device=DEV, generator=gen)).argmax(1)
        elif policy == "thompson":
            arm = (b.mean + torch.randn(T, K, device=DEV, generator=gen) / b.prec.sqrt()).argmax(1)
        elif policy == "top_two_thompson":
            first = (b.mean + torch.randn(T, K, device=DEV, generator=gen) / b.prec.sqrt()).argmax(1)
            draws = b.mean[:, None, :] + torch.randn(T, 16, K, device=DEV, generator=gen) / b.prec.sqrt()[:, None, :]
            alt = draws.argmax(2)
            differs = alt != first[:, None]
            pick = differs.float().argmax(1)
            second = torch.where(differs.any(1), alt[rows, pick], first)
            arm = torch.where(torch.rand(T, device=DEV, generator=gen) < 0.5, first, second)
        elif policy == "knowledge_gradient":
            arm = (b.knowledge_gradient() + 1e-9 * torch.rand(T, K, device=DEV, generator=gen)).argmax(1)
        elif policy.startswith("pg_"):
            arm = torch.distributions.Categorical(logits=logits).sample()
        x = mu[rows, arm] + noise * torch.randn(T, device=DEV, generator=gen)
        phi0, phip0 = b.phi(), b.phi_point()
        b.update(arm, x)
        cum += x
        if policy.startswith("pg_"):
            # REINFORCE on the practice policy within the lifetime, reward = the signal named in the policy
            signal = {"pg_reward": x, "pg_realized_improvement": b.phi() - phi0,
                      "pg_point_improvement": b.phi_point() - phip0}[policy]
            probs = logits.softmax(1)
            grad = -probs
            grad[rows, arm] += 1.0
            logits += lr * (signal - baseline)[:, None] * grad / (1 + k) ** 0.5
            baseline += 0.05 * (signal - baseline)
    commit = b.mean.argmax(1)
    commit_point = b.sample_mean.argmax(1)
    best = mu.max(1).values
    return {
        "simple_regret": (best - mu[rows, commit]).mean().item(),
        "p_correct": (commit == mu.argmax(1)).float().mean().item(),
        "practice_reward_per_pull": (cum / N).mean().item(),
        "E_mu_commit": mu[rows, commit].mean().item(),
        "E_phi_N": b.phi().mean().item(),
        "E_mu_commit_point": mu[rows, commit_point].mean().item(),
        "E_phi_point_N": b.phi_point().mean().item(),
    }


def main():
    gen = torch.Generator(device=DEV).manual_seed(1)
    policies = ["uniform", "greedy", "thompson", "top_two_thompson", "knowledge_gradient",
                "pg_reward", "pg_realized_improvement", "pg_point_improvement"]
    out = {"args": vars(ARGS), "results": {}}
    for N in ARGS.budgets:
        mu = torch.randn(ARGS.trials, ARGS.arms, device=DEV, generator=gen)
        out["results"][N] = {}
        for p in policies:
            r = run(p, N, mu, ARGS.noise, gen)
            out["results"][N][p] = r
            print(f"N={N:5d} {p:24s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items()), flush=True)
    Path(ARGS.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ARGS.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
