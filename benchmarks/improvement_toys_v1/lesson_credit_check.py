"""Does the v7 delayed lesson-credit step help final performance? Bandit check before HalfCheetah.

On-policy softmax bandit learner, theta += alpha (r - b) (onehot - p). Each sample t's update u_t is scored at age H by
  agreement: c_t = <u_t/|u_t|, sum_{k=t+1..t+H} g_k>
  contrast:  c_t = <u_t/|u_t|, sum_{k=t+L..t+H} g_k - sum_{k=t-H..t-L} g_k>
g_k = PG estimate (r_k - b)(onehot_k - p_k) ("est") or the exact grad J(theta_k) ("exact"). At age H the policy takes a delayed
step beta * c_hat_t * clip(ratio) * (onehot_t - p_now), c_hat = running-normalized c. Metric: final simple regret E[max m - J].
"""
import argparse
import json
from pathlib import Path

import torch

P = argparse.ArgumentParser()
P.add_argument("--lifetimes", type=int, default=4096)
P.add_argument("--K", type=int, default=10)
P.add_argument("--N", type=int, default=2000)
P.add_argument("--H", type=int, default=100)
P.add_argument("--L", type=int, default=5)
P.add_argument("--alpha", type=float, default=0.1)
P.add_argument("--betas", type=float, nargs="+", default=[0.03, 0.1])
ARGS, _ = P.parse_known_args()
DEV = "cuda"


def problem(kind, gen):
    K = ARGS.K
    if kind == "easy":
        return torch.randn(K, device=DEV, generator=gen), torch.zeros(K, device=DEV)
    m = 0.3 * torch.randn(K, device=DEV, generator=gen)
    m[0] = 1.5
    th0 = torch.zeros(K, device=DEV)
    th0[0] = -3.0
    return m, th0


def run(kind, mode, gsrc, beta, gen):
    B, K, N, H, L = ARGS.lifetimes, ARGS.K, ARGS.N, ARGS.H, ARGS.L
    m, th0 = problem(kind, gen)
    eye = torch.eye(K, device=DEV)
    th = th0.expand(B, K).clone()
    b = torch.zeros(B, device=DEV)
    G = torch.zeros(N + 1, B, K, device=DEV)  # cumulative sum of g: G[k] = sum_{j<k} g_j
    U, A, LP = [], [], []
    cm, cs = torch.zeros(B, device=DEV), torch.ones(B, device=DEV)
    for t in range(N):
        p = torch.softmax(th, 1)
        a = torch.multinomial(p, 1, generator=gen).squeeze(1)
        oh = eye[a]
        r = m[a] + torch.randn(B, device=DEV, generator=gen)
        g = (r - b)[:, None] * (oh - p) if gsrc == "est" else p * (m - (p * m).sum(1, keepdim=True))
        u = ARGS.alpha * (r - b)[:, None] * (oh - p)
        b += 0.01 * (r - b)
        G[t + 1] = G[t] + g
        U.append(u / u.norm(dim=1, keepdim=True).clamp_min(1e-12))
        A.append(a)
        LP.append(p.gather(1, a[:, None]).squeeze(1))
        th = th + u
        s = t - H  # sample whose window [s+1, s+H] (agreement) or [s+L, s+H] closed at step t
        if beta > 0 and s >= 0:
            fut = G[t + 1] - G[s + (1 if mode == "agreement" else L)]
            if mode == "contrast":
                lo, hi = max(s - H, 0), max(s - L + 1, 0)
                fut = fut - (G[hi] - G[lo])
            c = (U[s] * fut).sum(1)
            cm += 0.01 * (c - cm)
            cs += 0.01 * ((c - cm) ** 2 - cs)
            ch = ((c - cm) / cs.sqrt().clamp_min(1e-8)).clamp(-5, 5)
            pn = torch.softmax(th, 1)
            ratio = (pn.gather(1, A[s][:, None]).squeeze(1) / LP[s]).clamp(0.8, 1.25)
            th = th + beta * (ch * ratio)[:, None] * (eye[A[s]] - pn)
    J = (torch.softmax(th, 1) * m).sum(1)
    return {"regret": (m.max() - J).mean().item(), "se": (J.std() / B ** 0.5).item(),
            "p_best": torch.softmax(th, 1)[:, m.argmax()].mean().item()}


def main():
    res = {}
    for kind in ("easy", "hard"):
        gen = torch.Generator(device=DEV).manual_seed(1)
        res[f"{kind}/base"] = r = run(kind, "agreement", "est", 0.0, gen)
        print(f"{kind:4s} base                     regret {r['regret']:.4f} se {r['se']:.4f} p_best {r['p_best']:.3f}", flush=True)
        for gsrc in ("exact", "est"):
            for mode in ("agreement", "contrast"):
                for beta in ARGS.betas:
                    gen = torch.Generator(device=DEV).manual_seed(1)
                    res[f"{kind}/{mode}/{gsrc}/b{beta}"] = r = run(kind, mode, gsrc, beta, gen)
                    print(f"{kind:4s} {mode:9s} {gsrc:5s} b{beta:<6} regret {r['regret']:.4f} se {r['se']:.4f} p_best {r['p_best']:.3f}", flush=True)
    Path("benchmarks/improvement_toys_v1/results/lesson_credit_check.json").write_text(json.dumps({"args": vars(ARGS), "results": res}, indent=1))


if __name__ == "__main__":
    main()
