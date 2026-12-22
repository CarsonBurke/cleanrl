"""Lead (a): does the moving critic's learner-time change carry learning potential for the actor?

Online actor-critic, TD(0) linear critic V = w.phi(s) with d < S (so updates generalize), softmax tabular actor, on paired
random continuing MDPs. Identity: delta'_k = r + g V_{k+1}(s') - V_k(s) = delta_k + g dV_k(s'), dV_k(s') = a delta_k phi(s).phi(s').
So the Delta-W credit is delta_k (1 + a g kappa_k), kappa_k = phi(s_k).phi(s_{k+1}). Arms (same MDPs, same seeds):
  std      delta_k                          (ordinary online AC)
  dW       delta_k + g dV_k(s')             (learner-time advantage, the prior)
  flip     delta_k - g dV_k(s')             (opposite sign)
  scale    delta_k (1 + a g mean(kappa))    (state-independent step-size control)
Prediction if the term is only a kernel reweighting: dW - scale ~ 0 within SE, flip mirrors dW about std.
"""
import json
from pathlib import Path

import torch

DEV, F = "cuda", torch.float64
B, S, A, D, G = 1024, 16, 4, 6, 0.95
ALPHA, ETA, STEPS = 0.5, 0.2, 40000
ARMS = ["std", "dW", "flip", "scale"]
gen = torch.Generator(device=DEV).manual_seed(1)

P = torch.distributions.Dirichlet(torch.full((S,), 0.3, device=DEV, dtype=F)).sample((B, S, A))
R = torch.randn(B, S, A, device=DEV, dtype=F, generator=gen)
PHI = torch.randn(B, S, D, device=DEV, dtype=F, generator=gen)
PHI = PHI / PHI.norm(dim=-1, keepdim=True)
NA = len(ARMS)
rep = lambda x: x.repeat(NA, *([1] * (x.dim() - 1)))
P, R, PHI = rep(P), rep(R), rep(PHI)
BB = NA * B
idx = torch.arange(BB, device=DEV)
arm = torch.arange(NA, device=DEV).repeat_interleave(B)

theta = torch.zeros(BB, S, A, device=DEV, dtype=F)
w = torch.zeros(BB, D, device=DEV, dtype=F)
s = torch.randint(0, S, (B,), device=DEV, generator=gen).repeat(NA)
kbar = torch.zeros(BB, device=DEV, dtype=F)


def J(theta):
    pi = theta.softmax(-1)
    Pp = torch.einsum("bsa,bsat->bst", pi, P)
    rp = (pi * R).sum(-1)
    V = torch.linalg.solve(torch.eye(S, device=DEV, dtype=F) - G * Pp, rp.unsqueeze(-1)).squeeze(-1)
    return V.mean(-1) * (1 - G)


curve = {}
for k in range(STEPS):
    pi = theta[idx, s].softmax(-1)
    a = torch.multinomial(pi, 1, generator=gen).squeeze(-1)
    s2 = torch.multinomial(P[idx, s, a], 1, generator=gen).squeeze(-1)
    r = R[idx, s, a]
    f, f2 = PHI[idx, s], PHI[idx, s2]
    delta = r + G * (w * f2).sum(-1) - (w * f).sum(-1)
    w = w + ALPHA * delta.unsqueeze(-1) * f
    kap = (f * f2).sum(-1)
    dV = ALPHA * delta * kap  # V_{k+1}(s') - V_k(s'), exact for linear TD(0)
    kbar = kbar + (kap - kbar) / (k + 1)
    c = torch.stack([delta, delta + G * dV, delta - G * dV, delta * (1 + ALPHA * G * kbar)])[arm, idx]
    g = -pi
    g[idx, a] += 1
    theta[idx, s] += ETA * c.unsqueeze(-1) * g
    s = s2
    if (k + 1) in (2000, 10000, 40000):
        curve[k + 1] = J(theta).view(NA, B)

out = {"mean_kappa_x_ag": float(ALPHA * G * kbar.mean())}
for t, Jt in curve.items():
    row = {}
    for i, n in enumerate(ARMS):
        d = Jt[i] - Jt[0]
        row[n] = {"J": float(Jt[i].mean()), "vs_std": float(d.mean()), "se": float(d.std() / B ** 0.5)}
    d = Jt[1] - Jt[3]
    row["dW_minus_scale"] = {"mean": float(d.mean()), "se": float(d.std() / B ** 0.5)}
    out[t] = row
print(json.dumps(out, indent=1))
Path("benchmarks/improvement_toys_v1/results").mkdir(parents=True, exist_ok=True)
Path("benchmarks/improvement_toys_v1/results/moving_critic_credit.json").write_text(json.dumps(out, indent=1))
