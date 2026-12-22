"""Toy: practice credited by the change in the learner's own prediction of its final performance, W, learned in-lifetime.

Hard bandit (best arm starts unlikely). Each lifetime is one independent learner (lifetimes are only parallel copies for
statistics; nothing is shared). Learner state: commit logits l, practice logits nu, critic Q (per-arm running means), counts n.
  commit:   l <- l + alpha * rho * (r - Jhat) * grad log pi(a),  rho = pi(a)/mu(a)
  W(x) = Jhat(x) + R_psi(x),  Jhat = sum pi_l Q,  x = (pi_l, Q, 1/sqrt(1+n), t/N),  R forced to 0 at t = N
  R learned by learner-time TD: R(x_t) <- [Jhat(l_{t+1}, Q_{t+1}) - Jhat(l_t, Q_{t+1})] + R(x_{t+1})
  practice: nu <- nu + beta * norm(c_t - cbar) * grad log mu(a),  c_t = W(x_{t+1}) - W(x_t) (same improvement split)
Arms: on_policy PG (mu = pi), uniform practice, practice credited by dJhat only (R = 0), practice credited by dW.
Gaming check: corr and bias of W(x_t) at t = N/4, N/2 against the real final J(l_N).
"""
import argparse
import json
from pathlib import Path

import torch

P = argparse.ArgumentParser()
P.add_argument("--lifetimes", type=int, default=4096)
P.add_argument("--K", type=int, default=10)
P.add_argument("--noise", type=float, default=1.0)
P.add_argument("--budgets", type=int, nargs="+", default=[200, 1000])
P.add_argument("--alpha", type=float, default=0.5)
P.add_argument("--beta", type=float, default=0.5)
P.add_argument("--w-lr", type=float, default=0.02)
P.add_argument("--hidden", type=int, default=32)
P.add_argument("--rho-max", type=float, default=10.0)
P.add_argument("--commit", choices=["sampled", "expected", "natural"], default="natural",
               help="sampled: IS-corrected PG on the reward; expected: l follows grad sum pi Q (commit exploits the critic); natural: l += alpha (Q - Jhat) (natural PG, no vanishing softmax gradient)")
P.add_argument("--consistent-W", type=int, default=1,
               help="1: credit = W_{t+1}(x_{t+1}) - W_t(x_t), each W with its weights at that time, so R's own corrections count and credits telescope")
P.add_argument("--improvement", choices=["policy_only", "telescoping"], default="telescoping",
               help="policy_only: Jhat(l1,Q1)-Jhat(l,Q1) (drops critic corrections, does not telescope); telescoping: Jhat(l1,Q1)-Jhat(l,Q)")
P.add_argument("--out", default=None)
ARGS, _ = P.parse_known_args()
DEV = "cuda"


class RNet:
    """Per-lifetime MLP R_psi(x), batched over lifetimes; semi-gradient TD with Adam."""

    def __init__(self, B, D, H, gen):
        self.p = [torch.randn(B, D, H, device=DEV, generator=gen) * (1.0 / D) ** 0.5, torch.zeros(B, 1, H, device=DEV),
                  torch.zeros(B, H, 1, device=DEV), torch.zeros(B, 1, 1, device=DEV)]
        for t in self.p:
            t.requires_grad_()
        self.opt = torch.optim.Adam(self.p, lr=ARGS.w_lr)

    def __call__(self, x, tfrac):  # x (B, D) -> (B,)
        h = torch.tanh(torch.baddbmm(self.p[1], x[:, None], self.p[0]))
        return torch.baddbmm(self.p[3], h, self.p[2]).view(-1) * (1 - tfrac)

    def td(self, x, tf, target):
        loss = 0.5 * ((self(x, tf) - target.detach()) ** 2).sum()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()


def run(agent, N, gen):
    B, K = ARGS.lifetimes, ARGS.K
    m = 0.3 * torch.randn(K, device=DEV, generator=gen)
    m[0] = 1.5
    l = torch.zeros(B, K, device=DEV)
    l[:, 0] = -3.0
    nu = torch.zeros(B, K, device=DEV)
    Q = torch.zeros(B, K, device=DEV)
    n = torch.zeros(B, K, device=DEV)
    eye = torch.eye(K, device=DEV)
    rnet = RNet(B, 3 * K + 1, ARGS.hidden, gen)
    c_mean = torch.zeros(B, device=DEV)
    W_prev = None
    c_sq = torch.ones(B, device=DEV) * 1e-4
    found = torch.zeros(B, device=DEV)
    feat = lambda l_, Q_, n_, t: torch.cat([torch.softmax(l_, 1), Q_, (1 + n_).rsqrt(), torch.full((B, 1), t / N, device=DEV)], 1)
    Jhat = lambda l_, Q_: (torch.softmax(l_, 1) * Q_).sum(1)
    preds = {}
    for t in range(N):
        pi = torch.softmax(l, 1)
        mu = pi if agent == "on_policy" else (torch.full_like(pi, 1 / K) if agent == "uniform" else torch.softmax(nu, 1))
        a = torch.multinomial(mu, 1, generator=gen).squeeze(1)
        oh = eye[a]
        found = torch.maximum(found, (a == 0).float())
        r = m[a] + ARGS.noise * torch.randn(B, device=DEV, generator=gen)
        x0 = feat(l, Q, n, t)
        J0 = Jhat(l, Q)
        n1 = n + oh
        Q1 = Q + oh * (r[:, None] - Q) / n1.clamp(min=1)
        rho = (pi.gather(1, a[:, None]) / mu.gather(1, a[:, None])).squeeze(1).clamp(max=ARGS.rho_max)
        if ARGS.commit == "sampled":
            l1 = l + ARGS.alpha * (rho * (r - J0))[:, None] * (oh - pi)
        elif ARGS.commit == "expected":
            l1 = l + ARGS.alpha * pi * (Q1 - Jhat(l, Q1)[:, None])
        else:
            l1 = l + ARGS.alpha * (Q1 - Jhat(l, Q1)[:, None])
        x1 = feat(l1, Q1, n1, t + 1)
        dJ = Jhat(l1, Q1) - (Jhat(l, Q1) if ARGS.improvement == "policy_only" else J0)
        with torch.no_grad():
            R0, R1 = rnet(x0, t / N), rnet(x1, (t + 1) / N)
        if agent == "dW":
            rnet.td(x0, t / N, dJ + R1)
        if agent in ("dW", "dJ_only"):
            c = dJ + (R1 - R0 if agent == "dW" else 0)
            if agent == "dW" and ARGS.consistent_W:
                with torch.no_grad():
                    W_now = Jhat(l1, Q1) + rnet(x1, (t + 1) / N)  # R after this step's TD update
                c = W_now - (Jhat(l, Q) + R0 if W_prev is None else W_prev)
                W_prev = W_now
            c_mean += 0.01 * (c - c_mean)
            c_sq += 0.01 * (c * c - c_sq)
            adv = (c - c_mean) / (c_sq - c_mean ** 2).clamp(min=1e-8).sqrt()
            nu = nu + ARGS.beta * adv[:, None] * (oh - mu)
        l, Q, n = l1, Q1, n1
        if t + 1 in (N // 4, N // 2):
            with torch.no_grad():
                preds[t + 1] = Jhat(l, Q) + rnet(feat(l, Q, n, t + 1), (t + 1) / N)
    J = (torch.softmax(l, 1) * m).sum(1)
    out = {"E_J_final": J.mean().item(), "p_best": torch.softmax(l, 1)[:, 0].mean().item(), "ever_found": found.mean().item(),
           "solved": (torch.softmax(l, 1)[:, 0] > 0.5).float().mean().item()}
    for k, p in preds.items():
        out[f"W@{k}_bias"] = (p - J).mean().item()
        out[f"W@{k}_corr"] = torch.corrcoef(torch.stack([p, J]))[0, 1].item()
    return out


def main():
    res = {}
    for N in ARGS.budgets:
        for agent in ("on_policy", "uniform", "dJ_only", "dW"):
            gen = torch.Generator(device=DEV).manual_seed(1)
            res[f"N{N}/{agent}"] = r = run(agent, N, gen)
            print(f"N={N:5d} {agent:10s} " + " ".join(f"{k} {v:+.3f}" for k, v in r.items()), flush=True)
    Path(ARGS.out or f"benchmarks/improvement_toys_v1/results/self_predicted_W_{ARGS.commit}_{ARGS.improvement}_cw{ARGS.consistent_W}.json").write_text(json.dumps({"args": vars(ARGS), "results": res}, indent=1))


if __name__ == "__main__":
    main()
