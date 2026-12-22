"""Subleading, state-dependent learning-potential term D(s) = V^L(s) - V^{pi_t}(s).

Learner: online softmax-tabular actor (credit delta), linear TD(lambda) critic (d < S), random MDPs. After T0 steps, from every
start state run M paired continuations of (a) the learner continuing to learn and (b) a frozen copy, same uniforms (CRN).
D(s) = mean disc. return difference. Decompose D = c + D_dev (c = mu-weighted mean). Prediction from the performance-difference
lemma: D ~ gamma P (I - gamma P)^-2 u, u(s) = eta mu(s) sum_a pi A^2 (expected per-step improvement at s); the constant part
grows ~ 1/(1-gamma)^2, D_dev saturates at the mixing time. Also: the actor-gradient component carried by D_dev versus the
ordinary policy gradient (norm ratio and cosine), and corr(D_dev, predicted D_dev).
"""
import json
from pathlib import Path

import torch

DEV, F = "cuda", torch.float64
NB, S, A, D, M, T0 = 32, 12, 3, 5, 48, 3000
ALPHA, ETA = 0.05, 0.1
gen = torch.Generator(device=DEV).manual_seed(1)
eye = torch.eye(S, device=DEV, dtype=F)


def mdp(sticky):
    P = torch.distributions.Dirichlet(torch.full((S,), 0.3, device=DEV, dtype=F)).sample((NB, S, A))
    if sticky:
        P = 0.92 * eye.view(1, S, 1, S) + 0.08 * P
    R = torch.randn(NB, S, A, device=DEV, dtype=F, generator=gen)
    PHI = torch.randn(NB, S, D, device=DEV, dtype=F, generator=gen)
    return P, R, PHI / PHI.norm(dim=-1, keepdim=True)


def step(P, R, PHI, mdp_i, theta, w, e, s, u1, u2, g, lam, eta):
    n = theta.shape[0]
    i = torch.arange(n, device=DEV)
    pi = theta[i, s].softmax(-1)
    a = (pi.cumsum(-1) < u1.unsqueeze(-1)).sum(-1).clamp(max=A - 1)
    s2 = (P[mdp_i, s, a].cumsum(-1) < u2.unsqueeze(-1)).sum(-1).clamp(max=S - 1)
    r = R[mdp_i, s, a]
    f, f2 = PHI[mdp_i, s], PHI[mdp_i, s2]
    delta = r + g * (w * f2).sum(-1) - (w * f).sum(-1)
    e = g * lam * e + f
    w = w + ALPHA * delta.unsqueeze(-1) * e
    gr = -pi
    gr[i, a] += 1
    theta = theta.clone()
    theta[i, s] += eta * delta.unsqueeze(-1) * gr
    return theta, w, e, s2, r


def exact(P, R, theta, g):
    pi = theta.softmax(-1)
    Pp = torch.einsum("bsa,bsat->bst", pi, P)
    V = torch.linalg.solve(eye - g * Pp, (pi * R).sum(-1).unsqueeze(-1)).squeeze(-1)
    Q = R + g * torch.einsum("bsat,bt->bsa", P, V)
    evals, evecs = torch.linalg.eig(Pp.transpose(1, 2))
    mu = evecs[..., evals.real.argmax(-1)[0]] if False else None
    mu = torch.full((P.shape[0], S), 1.0 / S, device=DEV, dtype=F)
    for _ in range(2000):
        mu = torch.einsum("bs,bst->bt", mu, Pp)
    return pi, Pp, V, Q, mu


out = {}
for sticky in (False, True):
    P, R, PHI = mdp(sticky)
    for g in (0.9, 0.99, 0.999):
        for lam in (0.0, 0.95):
            mi = torch.arange(NB, device=DEV)
            theta = torch.zeros(NB, S, A, device=DEV, dtype=F)
            w = torch.zeros(NB, D, device=DEV, dtype=F)
            e = torch.zeros(NB, D, device=DEV, dtype=F)
            s = torch.randint(0, S, (NB,), device=DEV, generator=gen)
            for _ in range(T0):
                u = torch.rand(2, NB, device=DEV, dtype=F, generator=gen)
                theta, w, e, s, _ = step(P, R, PHI, mi, theta, w, e, s, u[0], u[1], g, lam, ETA)
            pi, Pp, V, Q, mu = exact(P, R, theta, g)
            # continuations: NB x S starts x M, learning vs frozen with shared uniforms
            n = NB * S * M
            cm = mi.repeat_interleave(S * M)
            cs = torch.arange(S, device=DEV).repeat_interleave(M).repeat(NB)
            th0, w0, e0 = theta[cm], w[cm], torch.zeros(n, D, device=DEV, dtype=F)
            st = [(th0, w0, e0, cs.clone()), (th0, w0, e0, cs.clone())]
            ret = torch.zeros(2, n, device=DEV, dtype=F)
            disc = 1.0
            for _ in range(int(5 / (1 - g))):
                u = torch.rand(2, n, device=DEV, dtype=F, generator=gen)
                for k, eta in ((0, ETA), (1, 0.0)):
                    th, ww, ee, ss = st[k]
                    th, ww, ee, ss, r = step(P, R, PHI, cm, th, ww, ee, ss, u[0], u[1], g, lam, eta)
                    st[k] = (th, ww, ee, ss)
                    ret[k] += disc * r
                disc *= g
            Dm = (ret[0] - ret[1]).view(NB, S, M)
            Ds, Dse = Dm.mean(-1), Dm.std(-1) / M ** 0.5
            c = (mu * Ds).sum(-1, keepdim=True)
            Ddev = Ds - c
            # prediction
            Adv = Q - V.unsqueeze(-1)
            uimp = ETA * mu * (pi * Adv ** 2).sum(-1)
            Minv = torch.linalg.inv(eye - g * Pp)
            Dpred = torch.einsum("bst,bt->bs", g * Pp @ Minv @ Minv, uimp)
            Dpdev = Dpred - (mu * Dpred).sum(-1, keepdim=True)
            corr = torch.nn.functional.cosine_similarity(Ddev - Ddev.mean(-1, keepdim=True), Dpdev - Dpdev.mean(-1, keepdim=True), dim=-1)
            # actor-gradient components (tabular softmax, mu-weighted)
            Bq = g * torch.einsum("bsat,bt->bsa", P, Ddev)
            gL = mu.unsqueeze(-1) * pi * (Bq - (pi * Bq).sum(-1, keepdim=True))
            gJ = mu.unsqueeze(-1) * pi * Adv
            ratio = gL.flatten(1).norm(dim=-1) / gJ.flatten(1).norm(dim=-1)
            cos = torch.nn.functional.cosine_similarity(gL.flatten(1), gJ.flatten(1), dim=-1)
            # direction w.r.t. "where learning happens": does D_dev point toward states with high improvement rate u?
            cu = torch.nn.functional.cosine_similarity(Ddev - Ddev.mean(-1, keepdim=True), uimp - uimp.mean(-1, keepdim=True), dim=-1)
            key = f"{'sticky' if sticky else 'mixing'}_g{g}_lam{lam}"
            out[key] = {
                "const_c": float(c.mean()), "const_pred": float((mu * Dpred).sum(-1).mean()),
                "dev_rms": float(Ddev.pow(2).mean().sqrt()), "dev_pred_rms": float(Dpdev.pow(2).mean().sqrt()),
                "mc_se_rms": float(Dse.pow(2).mean().sqrt()),
                "corr_dev_pred": float(corr.mean()), "cos_dev_u": float(cu.mean()),
                "gradL_over_gradJ": float(ratio.mean()), "cos_gradL_gradJ": float(cos.mean()),
                "V_spread": float(V.std(-1).mean()),
            }
            print(key, json.dumps({k: round(v, 4) for k, v in out[key].items()}), flush=True)
Path("benchmarks/improvement_toys_v1/results").mkdir(parents=True, exist_ok=True)
Path("benchmarks/improvement_toys_v1/results/learner_value_state_term.json").write_text(json.dumps(out, indent=1))
