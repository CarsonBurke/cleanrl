# Exact Bayes-regret anchor: two-armed Bernoulli bandit, Beta(1,1) priors, horizon T.
#
# Every policy is a function of the posterior state (n1, s1, s2) at round t, so its
# Bayes-expected reward is computed exactly by backward induction -- no Monte Carlo.
# This is the simplest BAMDP; it measures how far the endpoint-VOI family (which in
# the linear-Gaussian regime *is* the online knowledge gradient) sits from the
# Bayes-optimal policy, and how the endpoint operator (term 0 vs full) matters.
#
# Policies: bayes (DP-optimal), greedy, ts (exact P(theta1 > theta2)),
#   okg        exact Beta one-datum endpoint, score p_a + (T-t-1) KG_a
#   okg_gauss  linearised-Laplace KG: shift sd = v_a / sqrt(p(1-p)), v = Beta variance
#   okg_infl   influence-function endpoint: shift (y-p)/(n+2) instead of (y-p)/(n+3)
#   okg_term0  Neumann term 0 with eta = 1/lambda_max(H) = 1/(max_a n_a + 2): one
#              shared SGD step, so the less-pulled arm's information is under-valued.

import json
import math
import os
from dataclasses import dataclass

import torch
import tyro


@dataclass
class Args:
    horizons: tuple[int, ...] = (25, 50, 100)
    out: str = "research/implicit_voi/results/bernoulli_exact.json"


dev, f64 = torch.device("cuda"), torch.float64


def lbeta(a, b):
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)


def p_first_greater(a1, b1, a2, b2, imax):
    """Exact P(X > Y), X~Beta(a1,b1), Y~Beta(a2,b2), integer params (Evan Miller's sum)."""
    i = torch.arange(imax, device=dev, dtype=f64)
    ii = i.view(*([1] * a1.dim()), -1)
    a1_, b1_, a2_, b2_ = (q.unsqueeze(-1) for q in (a1, b1, a2, b2))
    terms = lbeta(a2_ + ii, b1_ + b2_) - torch.log(b1_ + ii) - lbeta(1 + ii, b1_) - lbeta(a2_, b2_)
    terms = torch.where(ii < a1_, terms, torch.full_like(terms, -math.inf))
    return torch.logsumexp(terms, -1).exp().clamp(0, 1)


def gauss_kg(gap, sd):
    """E[max(m + sd Z, other)] - max(m, other) for |m - other| = gap."""
    zeta = -gap / sd.clamp_min(1e-300)
    nd = torch.distributions.Normal(torch.zeros((), dtype=f64, device=dev), torch.ones((), dtype=f64, device=dev))
    return torch.where(sd > 0, sd * (zeta * nd.cdf(zeta) + nd.log_prob(zeta).exp()), torch.zeros_like(sd))


def two_point_kg(p_a, p_b, up, down):
    """Shift p_a -> p_a+up w.p. p_a, p_a-down w.p. 1-p_a; gain in max(p_a, p_b)."""
    after = p_a * torch.maximum(p_a + up, p_b) + (1 - p_a) * torch.maximum(p_a - down, p_b)
    return after - torch.maximum(p_a, p_b)


def policy_prob_arm1(name, t, T, n1, s1, s2):
    n2 = t - n1
    p1, p2 = (s1 + 1) / (n1 + 2), (s2 + 1) / (n2 + 2)
    if name == "greedy":
        return torch.where(p1 > p2, 1.0, torch.where(p1 < p2, 0.0, 0.5))
    if name == "ts":
        return p_first_greater(s1 + 1, n1 - s1 + 1, s2 + 1, n2 - s2 + 1, T + 2)
    rem = T - t - 1
    if name == "okg":
        k1 = two_point_kg(p1, p2, (1 - p1) / (n1 + 3), p1 / (n1 + 3))
        k2 = two_point_kg(p2, p1, (1 - p2) / (n2 + 3), p2 / (n2 + 3))
    elif name == "okg_infl":
        k1 = two_point_kg(p1, p2, (1 - p1) / (n1 + 2), p1 / (n1 + 2))
        k2 = two_point_kg(p2, p1, (1 - p2) / (n2 + 2), p2 / (n2 + 2))
    elif name == "okg_term0":
        eta = 1.0 / (torch.maximum(n1, n2) + 2)
        k1 = two_point_kg(p1, p2, eta * (1 - p1), eta * p1)
        k2 = two_point_kg(p2, p1, eta * (1 - p2), eta * p2)
    elif name == "okg_gauss":
        v1, v2 = p1 * (1 - p1) / (n1 + 3), p2 * (1 - p2) / (n2 + 3)
        k1 = gauss_kg((p1 - p2).abs(), v1 / (p1 * (1 - p1)).sqrt())
        k2 = gauss_kg((p1 - p2).abs(), v2 / (p2 * (1 - p2)).sqrt())
    else:
        raise ValueError(name)
    q1, q2 = p1 + rem * k1, p2 + rem * k2
    return torch.where(q1 > q2, 1.0, torch.where(q1 < q2, 0.0, 0.5))


def evaluate(name, T):
    """Bayes-expected total reward of a posterior-state policy (or the Bayes-optimal one)."""
    S = T + 2
    grid = torch.arange(S, device=dev, dtype=f64)
    n1 = grid.view(S, 1, 1)
    s1 = grid.view(1, S, 1)
    s2 = grid.view(1, 1, S)
    V = torch.zeros(S, S, S, device=dev, dtype=f64)  # V_{t+1}[n1, s1, s2]
    for t in range(T - 1, -1, -1):
        n2 = t - n1
        valid = (s1 <= n1) & (s2 <= n2) & (n2 >= 0)
        p1, p2 = (s1 + 1) / (n1 + 2), (s2 + 1) / (n2.clamp_min(0) + 2)
        Vp = torch.nn.functional.pad(V, (0, 1, 0, 1, 0, 1))
        q1 = p1 * (1 + Vp[1:, 1:, :-1]) + (1 - p1) * Vp[1:, :-1, :-1]
        q2 = p2 * (1 + Vp[:-1, :-1, 1:]) + (1 - p2) * Vp[:-1, :-1, :-1]
        if name == "bayes":
            Vt = torch.maximum(q1, q2)
        else:
            n1c, s1c, s2c = (q.expand(S, S, S).clone() for q in (n1, s1, s2))
            n1c = torch.where(valid, n1c, 0.0)
            s1c = torch.where(valid, s1c, 0.0)
            s2c = torch.where(valid, s2c, 0.0)
            pi = torch.zeros(S, S, S, device=dev, dtype=f64)
            # TS needs a large per-state reduction; chunk over n1.
            for c in range(0, min(t + 1, S)):
                sl = (slice(c, c + 1), slice(0, c + 1), slice(0, t - c + 1))
                pi[sl] = policy_prob_arm1(name, t, T, n1c[sl], s1c[sl], s2c[sl])
            Vt = pi * q1 + (1 - pi) * q2
        V = torch.where(valid, Vt, 0.0)
    return V[0, 0, 0].item()


def main():
    args = tyro.cli(Args)
    names = ["bayes", "greedy", "ts", "okg", "okg_gauss", "okg_infl", "okg_term0"]
    out = {}
    for T in args.horizons:
        oracle = T * 2.0 / 3.0  # E[max(theta1, theta2)] = 2/3 under U(0,1)^2
        row = {}
        for nm in names:
            row[nm] = oracle - evaluate(nm, T)
        out[T] = row
        print(T, json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
