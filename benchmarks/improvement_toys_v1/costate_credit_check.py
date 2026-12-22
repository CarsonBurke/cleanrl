"""Costate credit: is the exact slope of final performance along the learner's own dynamics worth following, and can it be
estimated online from one lifetime?

Learner state z = (theta actor, w critic). The learning rule is known, so the slope of W(z_t) = J(theta_N) obeys the adjoint
    lambda_N = (grad J(theta_N), 0),   lambda_t = (d z_{t+1} / d z_t)^T lambda_{t+1}.
Toy: contextual bandit, C contexts x A actions, shared features phi(c,a) in R^D, reward mean m = phi.beta* + unrepresentable part.
Linear softmax actor, linear Q critic, EXPECTED updates under the data distribution pi_d (deterministic; problems are random):
    d theta = alpha  mean_c sum_a pi_d(a|c) (Q - V_d)(c,a) grad log pi_theta(a|c)
    d w     = alpha_w mean_c sum_a pi_d(a|c) (m - Q)(c,a) phi(c,a)
Practice (single acting policy, so pi_d = pi_theta): theta += beta |d theta| P/|P|,
    P = grad_{theta_d} <stopgrad lambda_{t+1}, Delta z(theta, w; pi_{theta_d})> at theta_d = theta
i.e. steer the data distribution toward data whose updates move the weights along lambda. Arms differ only in lambda.
Stage A (ceiling): exact lambda (from a base pass; and a fixed-point pass on the practiced trajectory), myopic lambda = (grad J, 0),
critic-block-only exact lambda, base, uniform-data critic control. Stage B (fidelity, base trajectory): cos of the online
time-shift estimate lambda_hat_H(t) = (d z_t / d z_{t-H})^T (grad J(theta_t), 0) and of myopic against exact, per block.
Stage C: lambda_hat_H driving practice online. Final regret paired by problem against base.
"""
import argparse
import json
from pathlib import Path

import torch

P = argparse.ArgumentParser()
P.add_argument("--B", type=int, default=256)
P.add_argument("--C", type=int, default=16)
P.add_argument("--A", type=int, default=6)
P.add_argument("--D", type=int, default=12)
P.add_argument("--N", type=int, default=1000)
P.add_argument("--alpha", type=float, default=0.5)
P.add_argument("--alpha-w", type=float, default=0.1)
P.add_argument("--unrep", type=float, default=0.7, help="std of the reward part the linear critic cannot represent")
P.add_argument("--betas", type=float, nargs="+", default=[0.1, 0.3])
P.add_argument("--H", type=int, nargs="+", default=[10, 50, 200])
P.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 3.0], help="reward noise; observed mean of n_a = K pi_d(a) draws")
P.add_argument("--K", type=float, default=2.0)
P.add_argument("--mixes", type=float, nargs="+", default=[0.1, 0.3, 1.0], help="critic data = (1-eps) pi + eps uniform controls")
ARGS, _ = P.parse_known_args()
DEV = "cuda"
F = torch.float64
torch.backends.cuda.matmul.allow_tf32 = False


def make_problem(gen):
    B, C, A, D = ARGS.B, ARGS.C, ARGS.A, ARGS.D
    phi = torch.randn(B, C, A, D, device=DEV, dtype=F, generator=gen) / D ** 0.5
    bstar = torch.randn(B, D, device=DEV, dtype=F, generator=gen)
    m = torch.einsum("bcad,bd->bca", phi, bstar) + ARGS.unrep * torch.randn(B, C, A, device=DEV, dtype=F, generator=gen)
    m = m / m.flatten(1).std(1)[:, None, None]
    return phi, m


def policy(th, phi):
    return torch.softmax(torch.einsum("bcad,bd->bca", phi, th), -1)


def J_of(th, prob):
    phi, m = prob
    return (policy(th, phi) * m).sum(-1).mean(-1)


def regret(th, prob):
    return prob[1].max(-1).values.mean(-1) - J_of(th, prob)


SIGMA = 0.0
EPS = []  # common random numbers: EPS[t] (B, C, A), shared by every arm


def delta(th, w, thd, prob, t, mix=0.0):
    phi, m = prob
    pi, pd = policy(th, phi), policy(thd, phi)
    Q = torch.einsum("bcad,bd->bca", phi, w)
    V = (pd * Q).sum(-1, keepdim=True)
    glp = phi - torch.einsum("bca,bcad->bcd", pi, phi)[:, :, None]
    dth = ARGS.alpha * torch.einsum("bca,bcad->bd", pd * (Q - V), glp) / ARGS.C
    pw = (1 - mix) * pd + mix / ARGS.A
    rhat = m + SIGMA * EPS[t] / (ARGS.K * pw + 0.5).sqrt()  # pathwise in pi_d: fewer draws, noisier mean
    dw = ARGS.alpha_w * torch.einsum("bca,bcad->bd", pw * (rhat - Q), phi) / ARGS.C
    return dth, dw


def split(z):
    return z[:, :ARGS.D], z[:, ARGS.D:]


def base_step(z, prob, t, mix=0.0):
    th, w = split(z)
    dth, dw = delta(th, w, th, prob, t, mix)
    return z + torch.cat([dth, dw], 1)


def practice_dir(z, lam, prob, t):
    th, w = (x.detach() for x in split(z))
    thd = th.clone().requires_grad_()
    dth, dw = delta(th, w, thd, prob, t)
    lt, lw = split(lam)
    (P,) = torch.autograd.grad((dth * lt + dw * lw).sum(), thd)
    return P, dth.norm(dim=1, keepdim=True)


def grad_J(th, prob):
    th = th.detach().requires_grad_()
    (g,) = torch.autograd.grad(J_of(th, prob).sum(), th)
    return g


def pullback(Z, t0, t1, lam, prob):
    """(d z_{t1} / d z_{t0})^T lam through the base dynamics, from stored states Z."""
    for t in range(t1 - 1, t0 - 1, -1):
        z = Z[t].detach().requires_grad_()
        (lam,) = torch.autograd.grad(base_step(z, prob, t), z, lam)
    return lam


def exact_costates(Z, prob):
    N = len(Z) - 1
    L = [None] * (N + 1)
    L[N] = torch.cat([grad_J(split(Z[N])[0], prob), torch.zeros_like(split(Z[N])[1])], 1)
    for t in range(N - 1, -1, -1):
        z = Z[t].detach().requires_grad_()
        (L[t],) = torch.autograd.grad(base_step(z, prob, t), z, L[t + 1])
    return L


def myopic_lam(z, prob):
    th, w = split(z)
    return torch.cat([grad_J(th, prob), torch.zeros_like(w)], 1)


def online_lam(Z, t, H, prob):
    """time-shift proxy with the remaining budget respected: H_t = min(H, t, N - t)."""
    h = min(H, t, ARGS.N - t)
    lam = myopic_lam(Z[t], prob)
    return pullback(Z, t - h, t, lam, prob) if h > 0 else lam


def run(prob, mode, beta=0.0, lams=None, H=None, mix=0.0, gen=None):
    """mode: base | mix | exact_P (data channel, lams[t+1]) | exact_full (theta += lambda_t^theta) | myopic_P | online_P | random."""
    B, D = ARGS.B, ARGS.D
    z = torch.zeros(B, 2 * D, device=DEV, dtype=F)
    Z = [z]
    lam_hat, refresh = None, max(1, (H or 1) // 4)
    for t in range(ARGS.N):
        z_next = base_step(z, prob, t, mix).detach()
        if beta > 0:
            th, w = split(z)
            un = delta(th, w, th, prob, t)[0].norm(dim=1, keepdim=True)
            if mode == "exact_full":
                Pd = lams[t][:, :D]
            elif mode == "myopic_full":  # matched-norm extra policy-gradient step: is exact_full just a bigger actor lr?
                Pd = grad_J(th, prob)
            elif mode == "online_full":
                if lam_hat is None or t % refresh == 0:
                    lam_hat = online_lam(Z, t, H, prob)
                Pd = lam_hat[:, :D]
            elif mode == "random":
                Pd = torch.randn(B, D, device=DEV, dtype=F, generator=gen)
            else:
                if mode == "exact_P":
                    lam = lams[t + 1]
                elif mode == "myopic_P":
                    lam = myopic_lam(z, prob)
                else:
                    if lam_hat is None or t % refresh == 0:
                        lam_hat = online_lam(Z, t, H, prob)
                        if mode == "online_P_critic":
                            lam_hat = torch.cat([torch.zeros_like(lam_hat[:, :D]), lam_hat[:, D:]], 1)
                    lam = lam_hat
                Pd, _ = practice_dir(z, lam, prob, t)
            z_next[:, :D] += beta * un * Pd / Pd.norm(dim=1, keepdim=True).clamp_min(1e-30)
        z = z_next
        Z.append(z)
    return Z


def summarize(Z, prob, ref=None):
    r = regret(split(Z[-1])[0], prob)
    out = {"regret": r.mean().item(), "se": (r.std() / len(r) ** 0.5).item()}
    for f in (4, 2):
        out[f"regret@N/{f}"] = regret(split(Z[len(Z) // f])[0], prob).mean().item()
    if ref is not None:
        d = r - ref
        out["win_frac"] = (d < 0).double().mean().item()
        out["paired_diff"] = d.mean().item()
        out["paired_se"] = (d.std() / len(d) ** 0.5).item()
    return out, r


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=1, eps=1e-30).mean().item()


def regime(prob, sigma, gen, res):
    global SIGMA, EPS
    SIGMA = sigma
    EPS = [torch.randn(ARGS.B, ARGS.C, ARGS.A, device=DEV, dtype=F, generator=gen) for _ in range(ARGS.N)]
    tag = f"s{sigma}"
    D = ARGS.D

    def report(key, Z, ref):
        res[f"{tag}/{key}"], r = summarize(Z, prob, ref)
        o = res[f"{tag}/{key}"]
        extra = f" diff {o['paired_diff']:+.4f} +- {o['paired_se']:.4f} win {o['win_frac']:.2f}" if "paired_diff" in o else ""
        print(f"{tag} {key:26s} regret {o['regret']:.4f} (N/4 {o['regret@N/4']:.4f}, N/2 {o['regret@N/2']:.4f}){extra}", flush=True)
        return r

    Zb = run(prob, "base")
    rb = report("base", Zb, None)
    for mix in ARGS.mixes:
        report(f"critic_mix{mix}", run(prob, "mix", mix=mix), rb)
    L = exact_costates(Zb, prob)
    # Stage B: fidelity where lambda is used, cos(P_hat, P_exact) in theta space, per time bin; block share diagnostic
    fid = {}
    N = ARGS.N
    for t in (N // 20, N // 10, N // 4, N // 2, 3 * N // 4, 19 * N // 20):
        Pe, _ = practice_dir(Zb[t], L[t + 1], prob, t)
        row = {"w_share": (L[t][:, D:].norm(dim=1) / L[t].norm(dim=1)).mean().item(),
               "myopic": cos(practice_dir(Zb[t], myopic_lam(Zb[t], prob), prob, t)[0], Pe)}
        for H in ARGS.H:
            row[f"H{H}"] = cos(practice_dir(Zb[t], online_lam(Zb, t, H, prob), prob, t)[0], Pe)
        row["full_vs_P"] = cos(L[t][:, :D], Pe)
        fid[t] = row
        print(f"{tag} fidelity cos(P_hat,P_exact) t={t:5d} " + " ".join(f"{k} {v:+.3f}" for k, v in row.items()), flush=True)
    res[f"{tag}/fidelity"] = fid
    for beta in ARGS.betas:
        report(f"random/b{beta}", run(prob, "random", beta, gen=gen), rb)
        report(f"myopic_P/b{beta}", run(prob, "myopic_P", beta), rb)
        report(f"myopic_full/b{beta}", run(prob, "myopic_full", beta), rb)
        report(f"exact_full/b{beta}", run(prob, "exact_full", beta, L), rb)
        for H in ARGS.H:
            report(f"online_full_H{H}/b{beta}", run(prob, "online_full", beta, H=H), rb)
            report(f"online_P_critic_H{H}/b{beta}", run(prob, "online_P_critic", beta, H=H), rb)
        Ze = run(prob, "exact_P", beta, L)
        report(f"exact_P/b{beta}", Ze, rb)
        report(f"exact_P_fixedpt/b{beta}", run(prob, "exact_P", beta, exact_costates(Ze, prob)), rb)
        Lw = [torch.cat([torch.zeros_like(l[:, :D]), l[:, D:]], 1) for l in L]
        report(f"exact_P_critic_only/b{beta}", run(prob, "exact_P", beta, Lw), rb)


def main():
    gen = torch.Generator(device=DEV).manual_seed(1)
    prob = make_problem(gen)
    res = {}
    for sigma in ARGS.sigmas:
        regime(prob, sigma, gen, res)
    Path("benchmarks/improvement_toys_v1/results/costate_credit_check.json").write_text(json.dumps({"args": vars(ARGS), "results": res}, indent=1, default=str))


if __name__ == "__main__":
    main()
