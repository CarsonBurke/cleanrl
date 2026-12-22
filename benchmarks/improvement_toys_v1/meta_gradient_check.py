"""Exact check of the improvement-objective gradient before building it.

Final score E[J(theta_N)] of a commit head pi = softmax(theta) learned off-policy from data sampled by a practice head
mu = softmax(theta + phi) on one fixed K-armed Gaussian bandit, N streaming updates
    theta <- theta + alpha * r * (pi(a)/mu(a)) * grad log pi(a).
The exact d E[J(theta_N)] / d phi = pathwise part (through the importance ratio) + score part
    E[ sum_i grad log mu(a_i) * (J(theta_N) - b) ]                      (zeroth order: carries "this sample changed
                                                                          what I explored later")
Candidate low-noise replacements for J(theta_N) - b in the score part (the learning value of sample i):
    first_order_exact   <G_i, u_i>, G_i = dJ(theta_N)/dtheta_{i+1} through the real learning dynamics (later actions fixed)
    first_order_final   <grad J(theta_N), u_i>                           (identity learning Jacobian)
    next_step           <grad J(theta_{i+1}), u_i>                       (one-step, myopic)
    past_trend          <theta_i - theta_{i-H}, u_i>                     (v6's forecast: recent updates continue)
    realized_H          J(theta_{i+H}) - J(theta_i)                      (grounded H updates ahead, zeroth order)
    sum_future_improvement_H  sum_{k=i..i+H} <grad J(theta_k), u_k>     (telescoped first-order improvements, each one-step)
Reported: cosine and norm ratio of each estimator's mean against the exact score part, and its per-lifetime noise.
"""
import argparse
import json
from pathlib import Path

import torch

P = argparse.ArgumentParser()
P.add_argument("--lifetimes", type=int, default=1 << 14)
P.add_argument("--K", type=int, default=10)
P.add_argument("--noise", type=float, default=1.0)
P.add_argument("--H", type=int, nargs="+", default=[1, 10, 50])
P.add_argument("--out", default="benchmarks/improvement_toys_v1/results/meta_gradient_check.json")
ARGS, _ = P.parse_known_args()
DEV = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False


def problem(kind, gen):
    K = ARGS.K
    if kind == "easy":  # random arms, uniform start
        return torch.randn(K, device=DEV, generator=gen, dtype=torch.float64), torch.zeros(K, device=DEV, dtype=torch.float64)
    # hard: the best arm starts unlikely; finding it is an exploration event
    m = 0.3 * torch.randn(K, device=DEV, generator=gen, dtype=torch.float64)
    m[0] = 1.5
    th0 = torch.zeros(K, device=DEV, dtype=torch.float64)
    th0[0] = -3.0
    return m, th0


def run(kind, alpha, N, gen):
    B, K = ARGS.lifetimes, ARGS.K
    m, th0 = problem(kind, gen)
    eye = torch.eye(K, device=DEV, dtype=torch.float64)
    phi = torch.zeros(K, device=DEV, dtype=torch.float64, requires_grad=True)
    theta = th0.expand(B, K)
    thetas, us, scores = [theta], [], []
    for _ in range(N):
        logpi = torch.log_softmax(theta, 1)
        logmu = torch.log_softmax(theta + phi, 1)
        a = torch.multinomial(logmu.detach().exp(), 1, generator=gen).squeeze(1)
        oh = eye[a]
        r = m[a] + ARGS.noise * torch.randn(B, device=DEV, generator=gen, dtype=torch.float64)
        rho = (logpi - logmu).gather(1, a[:, None]).squeeze(1).exp()
        u = alpha * (r * rho)[:, None] * (oh - logpi.exp())
        scores.append((oh - logmu.exp()).detach())
        us.append(u.detach())
        theta = theta + u
        thetas.append(theta)
    J_of = lambda th: (torch.softmax(th, 1) * m).sum(1)
    J = J_of(theta)
    grads = torch.autograd.grad(J.sum(), [phi] + thetas[1:])
    pathwise = grads[0] / B
    G_exact = grads[1:]  # dJ_b / dtheta_{t+1}, per lifetime
    S = torch.stack(scores)  # (N, B, K)
    U = torch.stack(us)
    Th = torch.stack([t.detach() for t in thetas])  # (N+1, B, K)
    Jt = torch.stack([J_of(t) for t in Th])  # (N+1, B)
    gradJ = lambda th: (p := torch.softmax(th, -1)) * (m - (p * m).sum(-1, keepdim=True))
    imp = (gradJ(Th[:-1]) * U).sum(2)  # first-order improvement made by each update (critic-estimable in RL)
    cimp = torch.cat([torch.zeros_like(imp[:1]), imp.cumsum(0)])

    def center(v):  # baseline: per-step batch mean (independent of a_i up to 1/B)
        return v - v.mean(1, keepdim=True)

    values = {"exact_zeroth_order": (J.detach() - J.detach().mean()).expand(N, B)}
    values["first_order_exact"] = center(torch.stack([(g.detach() * u).sum(1) for g, u in zip(G_exact, U)]))
    values["first_order_final"] = center((gradJ(Th[-1])[None] * U).sum(2))
    values["next_step"] = center((gradJ(Th[1:]) * U).sum(2))
    for H in ARGS.H:
        past = Th[:-1] - Th[torch.clamp(torch.arange(N, device=DEV) - H, min=0)]
        values[f"past_trend_H{H}"] = center((past * U).sum(2))
        ahead = Jt[torch.clamp(torch.arange(N, device=DEV) + 1 + H, max=N)] - Jt[:-1]
        values[f"realized_H{H}"] = center(ahead)
        end = torch.clamp(torch.arange(N, device=DEV) + 1 + H, max=N)
        values[f"sum_future_improvement_H{H}"] = center(cimp[end] - cimp[:-1])
    per_life = {k: (S * v[..., None]).sum(0) for k, v in values.items()}  # (B, K)
    ref = per_life["exact_zeroth_order"].mean(0)
    ref_se = per_life["exact_zeroth_order"].std(0) / B ** 0.5
    out = {"E_J_final": J.mean().item(), "E_J_start": Jt[0].mean().item(), "p_best_final": torch.softmax(theta, 1)[:, m.argmax()].mean().item(),
           "pathwise_norm": pathwise.norm().item(), "score_norm": ref.norm().item(), "score_se_norm": ref_se.norm().item(),
           "estimators": {}}
    for k, v in per_life.items():
        mean = v.mean(0)
        se = (v.std(0) / B ** 0.5).norm().item()
        out["estimators"][k] = {"cos_to_exact": torch.nn.functional.cosine_similarity(mean, ref, 0).item(),
                                "norm_ratio": (mean.norm() / ref.norm()).item(),
                                "lifetimes_for_snr1": ((v.std(0).norm() / mean.norm()) ** 2).item()}
    return out


def main():
    res = {}
    for kind in ("easy", "hard"):
        for alpha in (0.1, 1.0):
            for N in (50, 200):
                gen = torch.Generator(device=DEV).manual_seed(1)
                key = f"{kind}/alpha{alpha}/N{N}"
                res[key] = run(kind, alpha, N, gen)
                r = res[key]
                print(key, f"J {r['E_J_start']:.3f}->{r['E_J_final']:.3f} p_best {r['p_best_final']:.3f} "
                      f"|score| {r['score_norm']:.2e} (se {r['score_se_norm']:.1e}) |pathwise| {r['pathwise_norm']:.2e}", flush=True)
                for k, e in r["estimators"].items():
                    print(f"   {k:20s} cos {e['cos_to_exact']:+.3f} ratio {e['norm_ratio']:.3f} lifetimes/SNR1 {e['lifetimes_for_snr1']:.1f}", flush=True)
    Path(ARGS.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
