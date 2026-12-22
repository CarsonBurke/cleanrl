"""Can a one-step (H=1) credit be unbiased? Learner-time bootstrapping with an oracle value of the learner's state.

Same bandit learner as meta_gradient_check.py. W_t(theta) = E[J(theta_N) | theta_t = theta] is computed by Monte Carlo
continuations. The learner-time advantage of sample i, W_{i+1}(theta_{i+1}) - W_i(theta_i), is a one-step credit whose
expectation equals the exact score part (W_i is a valid baseline, E[J_N | theta_{i+1}] = W_{i+1}). This measures the
ceiling of one-step credit when the far grounding is carried by a value of the learner state instead of by waiting H steps.
Compared against the exact J(theta_N) - b and realized J(theta_{i+H}) - J(theta_i).
"""
import argparse
import json
from pathlib import Path

import torch

P = argparse.ArgumentParser()
P.add_argument("--lifetimes", type=int, default=2048)
P.add_argument("--continuations", type=int, default=64)
P.add_argument("--K", type=int, default=10)
P.add_argument("--noise", type=float, default=1.0)
P.add_argument("--out", default="benchmarks/improvement_toys_v1/results/learner_time_bootstrap_check.json")
ARGS, _ = P.parse_known_args()
DEV = "cuda"
F = torch.float64


def problem(kind, gen):
    K = ARGS.K
    if kind == "easy":
        return torch.randn(K, device=DEV, generator=gen, dtype=F), torch.zeros(K, device=DEV, dtype=F)
    m = 0.3 * torch.randn(K, device=DEV, generator=gen, dtype=F)
    m[0] = 1.5
    th0 = torch.zeros(K, device=DEV, dtype=F)
    th0[0] = -3.0
    return m, th0


def step(theta, m, alpha, gen):
    p = torch.softmax(theta, 1)
    a = torch.multinomial(p, 1, generator=gen).squeeze(1)
    oh = torch.nn.functional.one_hot(a, theta.shape[1]).to(F)
    r = m[a] + ARGS.noise * torch.randn(a.shape[0], device=DEV, generator=gen, dtype=F)
    return theta + alpha * r[:, None] * (oh - p), oh - p


def J_of(theta, m):
    return (torch.softmax(theta, 1) * m).sum(1)


def run(kind, alpha, N, gen):
    B, M = ARGS.lifetimes, ARGS.continuations
    m, th0 = problem(kind, gen)
    theta = th0.expand(B, -1).clone()
    Th, S = [theta], []
    for _ in range(N):
        theta, s = step(theta, m, alpha, gen)
        Th.append(theta)
        S.append(s)
    Th, S = torch.stack(Th), torch.stack(S)  # (N+1,B,K), (N,B,K)
    W = torch.empty(N + 1, B, device=DEV, dtype=F)
    W[N] = J_of(Th[N], m)
    for t in range(N):  # oracle value of the learner state: mean final score over M continuations
        c = Th[t].repeat_interleave(M, 0)
        for _ in range(N - t):
            c, _ = step(c, m, alpha, gen)
        W[t] = J_of(c, m).view(B, M).mean(1)
    Jt = torch.stack([J_of(t, m) for t in Th])
    center = lambda v: v - v.mean(1, keepdim=True)
    values = {"exact_zeroth_order": center(Jt[N].expand(N, B)),
              "learner_time_advantage_H1": center(W[1:] - W[:-1]),
              "realized_H1": center(Jt[torch.clamp(torch.arange(N, device=DEV) + 2, max=N)] - Jt[:-1])}
    # value-only bootstrap without the immediate term, and the W baseline alone with the far grounding (variance check)
    values["exact_with_W_baseline"] = center(Jt[N][None] - W[:-1])
    per_life = {k: (S * v[..., None]).sum(0) for k, v in values.items()}
    ref = per_life["exact_zeroth_order"].mean(0)
    out = {"score_norm": ref.norm().item(), "E_J_final": Jt[N].mean().item(), "estimators": {}}
    for k, v in per_life.items():
        mean = v.mean(0)
        out["estimators"][k] = {"cos_to_exact": torch.nn.functional.cosine_similarity(mean, ref, 0).item(),
                                "norm_ratio": (mean.norm() / ref.norm()).item(),
                                "lifetimes_for_snr1": ((v.std(0).norm() / mean.norm()) ** 2).item()}
    return out


def main():
    res = {}
    for kind in ("easy", "hard"):
        for alpha, N in ((0.1, 200), (1.0, 50), (1.0, 200)):
            gen = torch.Generator(device=DEV).manual_seed(1)
            key = f"{kind}/alpha{alpha}/N{N}"
            res[key] = r = run(kind, alpha, N, gen)
            print(key, f"|score| {r['score_norm']:.2e} J_final {r['E_J_final']:.3f}", flush=True)
            for k, e in r["estimators"].items():
                print(f"   {k:28s} cos {e['cos_to_exact']:+.3f} ratio {e['norm_ratio']:.3f} lifetimes/SNR1 {e['lifetimes_for_snr1']:.1f}", flush=True)
    Path(ARGS.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
