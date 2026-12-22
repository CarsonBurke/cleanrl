"""Which streaming update rule maximizes final-policy return J(theta_N)? (toy 11)

Claim under test: under the final-score objective the Bayes-optimal streaming rule is the posterior mean, i.e. a
Kalman/natural-gradient step with a horizon-free gain (~1/t when the target is stationary, constant when it drifts).
Horizon dependence of tuned LR schedules (linear decay, tail averaging) is then an artifact of wrong preconditioning,
and what Adam + schedules leave on the table is non-diagonal conditioning, not horizon awareness.
Predictions: (P1) kappa=1: NG ties the best tuned Adam schedule+averaging. (P2) kappa=100 rotated contexts: NG wins.
(P3) within NG, horizon-free inverse-time gain ties the horizon-tuned linear decay / tail average; within Adam/SGD
the horizon-aware schedules gain more.

Problem: streaming contextual bandit, one sample per update, linear Gaussian policy a ~ N(W [x;1], diag sigma^2) with
learned state-independent log-std (as in PPO), Gaussian-bump reward r = exp(-|a - f*(z)|^2 / 2) + 0.3 noise, linear
online critic baseline (lagging, misspecified). x = R S z with S log-spaced to condition number kappa and R a random
rotation per lifetime; the target f* = M z + b* is equally important in every whitened direction. J is the exact
expected reward of the stochastic policy over 256 held-out contexts. All configs in a phase share contexts, action
noise and reward noise per lifetime (common random numbers). Hyperparameters are tuned on one seed set and reported
on a disjoint one.
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import torch

P = argparse.ArgumentParser()
P.add_argument("--N", type=int, default=20000)
P.add_argument("--tune-lifetimes", type=int, default=1024)
P.add_argument("--eval-lifetimes", type=int, default=4096)
P.add_argument("--kappas", type=float, nargs="+", default=[1.0, 100.0])
P.add_argument("--out", default=str(Path(__file__).parent / "results" / "surviving_update_rule.json"))
ARGS = P.parse_args()
DEV = "cuda"
D, M_ACT, NOISE, LR_V = 8, 2, 0.3, 0.01
F = D + 1

# lr grids (10 values over 3 decades) per preconditioner. The natural gradient factors into an action-space Fisher
# part (W rows * sig^2, log-std / 2) and an input-whitening part (C^-1 phi); "sig2" and "cinv" apply one each, "ng" both.
# "*rms" = Adam (beta1=0.9) applied on top of that direction; "rms" alone = RMSprop (Adam with beta1=0).
_LO, _HI = torch.logspace(-4, -1, 10).tolist(), torch.logspace(-4.5, -1.5, 10).tolist()
GRIDS = {"sgd": _LO, "adam": _HI, "rms": _HI, "ng": _LO, "ngrms": _HI,
         "sig2": _LO, "sig2rms": _HI, "cinv": _LO, "cinvrms": _HI}
T0S = [100.0, 1000.0, 5000.0]  # inverse-time gain lr / (1 + t / t0), t0 in absolute steps (horizon-free)
TAILS = [0.5, 0.2]


def all_configs():
    cfgs = []
    for pre, grid in GRIDS.items():
        for lr in grid:
            cfgs.append(dict(pre=pre, sched="const", lr=lr, t0=0.0))
            cfgs.append(dict(pre=pre, sched="lin", lr=lr, t0=0.0))
            for t0 in T0S:
                cfgs.append(dict(pre=pre, sched="inv", lr=lr, t0=t0))
    return cfgs


def run(cfgs, B, kappa, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    C, N = len(cfgs), ARGS.N
    S = kappa ** (-torch.arange(D, device=DEV) / (2 * (D - 1)))  # std of x along principal axes: 1 .. 1/sqrt(kappa)
    R = torch.linalg.qr(torch.randn(B, D, D, device=DEV, generator=g))[0]
    Mt = 1.2 * torch.randn(B, M_ACT, D, device=DEV, generator=g) / math.sqrt(D)
    bt = 0.5 * torch.randn(B, M_ACT, device=DEV, generator=g)

    def ctx(z):  # z (B, n, D) -> phi (B, n, F), f* (B, n, M)
        x = torch.einsum("bij,bnj->bni", R, z * S)
        phi = torch.cat([x, torch.ones_like(x[..., :1])], -1)
        return phi, torch.einsum("bmd,bnd->bnm", Mt, z) + bt[:, None]

    pre = [c["pre"] for c in cfgs]
    lr0 = torch.tensor([c["lr"] for c in cfgs], device=DEV)[:, None]
    t0 = torch.tensor([max(c["t0"], 1e-9) for c in cfgs], device=DEV)[:, None]
    sched = [c["sched"] for c in cfgs]
    is_lin = torch.tensor([s == "lin" for s in sched], device=DEV)[:, None]
    is_inv = torch.tensor([s == "inv" for s in sched], device=DEV)[:, None]
    use_fa = torch.tensor([p.startswith(("ng", "sig2")) for p in pre], device=DEV)[:, None, None]  # action Fisher
    use_wh = torch.tensor([p.startswith(("ng", "cinv")) for p in pre], device=DEV)[:, None, None]  # input whitening
    use_mom = torch.tensor([p in ("adam", "ngrms", "sig2rms", "cinvrms") for p in pre], device=DEV)[:, None, None]
    use_rms = torch.tensor([p == "rms" or p.endswith("rms") for p in pre], device=DEV)[:, None, None]
    dead = torch.zeros(C, B, dtype=torch.bool, device=DEV)
    b1 = torch.where(use_mom, 0.9, 0.0)
    b2 = 0.999

    NP = M_ACT * F + M_ACT
    th = torch.zeros(C, B, NP, device=DEV)  # [W (M*F) | log_std (M)]
    v = torch.zeros(C, B, F, device=DEV)
    m1 = torch.zeros_like(th)
    m2 = torch.zeros_like(th)
    tails = {q: torch.zeros_like(th) for q in TAILS}
    n0 = 20.0
    Csum = n0 * torch.eye(F, device=DEV).expand(B, F, F).clone()
    for t in range(N):
        z = torch.randn(B, 1, D, device=DEV, generator=g)
        phi, fs = ctx(z)
        phi, fs = phi[:, 0], fs[:, 0]  # (B,F), (B,M)
        eps = torch.randn(B, M_ACT, device=DEV, generator=g)
        rn = NOISE * torch.randn(B, device=DEV, generator=g)
        Csum += phi[:, :, None] * phi[:, None, :]
        cphi = torch.linalg.solve(Csum / (n0 + t + 1), phi)  # C^-1 phi, shared across configs (context-only)

        W = th[..., : M_ACT * F].view(C, B, M_ACT, F)
        ls = th[..., M_ACT * F :]
        sig = ls.exp()
        mu = torch.einsum("cbmf,bf->cbm", W, phi)
        a = mu + sig * eps
        r = torch.exp(-0.5 * ((a - fs) ** 2).sum(-1)) + rn
        A = r - (v * phi).sum(-1)
        v += LR_V * A[..., None] * phi
        # vanilla grad: W: A (a-mu)/sig^2 phi ; log_std: A (eps^2 - 1). Natural grad: W: A (a-mu) C^-1 phi ; ls: /2
        gW = (A[..., None] * eps * torch.where(use_fa, sig, 1 / sig))[..., None] * torch.where(
            use_wh[..., None], cphi[:, None, :], phi[:, None, :])
        gl = A[..., None] * (eps ** 2 - 1) * torch.where(use_fa, 0.5, 1.0)
        gr = torch.cat([gW.flatten(2), gl], -1)
        m1.mul_(b1).add_((1 - b1) * gr)
        m2.mul_(b2).add_((1 - b2) * gr * gr)
        bc1 = torch.where(use_mom, 1 - 0.9 ** (t + 1), 1.0)
        mhat = m1 / bc1
        step = torch.where(use_rms, mhat / ((m2 / (1 - b2 ** (t + 1))).sqrt() + 1e-8), gr)
        lr = torch.where(is_lin, lr0 * (1 - t / N), torch.where(is_inv, lr0 / (1 + t / t0), lr0))
        th += lr[..., None] * step
        th[..., M_ACT * F :].clamp_(-6.0, 2.0)
        if t % 64 == 63 or t == N - 1:  # a non-finite lifetime is dead: J=0 at eval, state zeroed so it stays inert
            bad = ~(th.isfinite().all(-1) & v.isfinite().all(-1) & m2.isfinite().all(-1))
            dead |= bad
            for x_ in (th, v, m1, m2, *tails.values()):
                x_.masked_fill_(dead[..., None], 0.0)
        for q in TAILS:
            if t >= (1 - q) * N:
                tails[q] += th
    deployed = {"iter": th, **{f"tail{q}": tails[q] / round(q * N) for q in TAILS}}

    ze = torch.randn(B, 256, D, device=DEV, generator=g)
    phie, fse = ctx(ze)
    out = {}
    for name, p in deployed.items():
        Js = []
        for c in range(C):
            W = p[c, :, : M_ACT * F].view(B, M_ACT, F)
            s2 = p[c, :, M_ACT * F :].exp() ** 2  # (B,M)
            mu = torch.einsum("bmf,bnf->bnm", W, phie)
            var = 1 + s2[:, None]
            J = (var ** -0.5).prod(-1) * torch.exp(-0.5 * ((mu - fse) ** 2 / var).sum(-1))
            Js.append(J.mean(1).nan_to_num(0.0).masked_fill(dead[c], 0.0))
        out[name] = torch.stack(Js)  # (C,B)
    out["dead"] = dead.float()
    return out


def main():
    cfgs = all_configs()
    res = {}
    for kappa in ARGS.kappas:
        tune = run(cfgs, ARGS.tune_lifetimes, kappa, seed=1)
        best = {}
        for (pre, sched), dep in itertools.product(
            itertools.product(GRIDS, ["const", "lin", "inv"]), ["iter"] + [f"tail{q}" for q in TAILS]
        ):
            idx = [i for i, c in enumerate(cfgs) if c["pre"] == pre and c["sched"] == sched]
            means = tune[dep][idx].mean(1)
            k = int(means.argmax())
            c = cfgs[idx[k]]
            edge = c["lr"] in (GRIDS[pre][0], GRIDS[pre][-1])
            best[(pre, sched, dep)] = (idx[k], float(means[k]), edge)
        sel = sorted({i for i, _, _ in best.values()})
        ev = run([cfgs[i] for i in sel], ARGS.eval_lifetimes, kappa, seed=2)
        pos = {i: j for j, i in enumerate(sel)}
        key_ref = max((k for k in best if k[0] in ("adam", "rms")), key=lambda k: best[k][1])  # best tuned Adam variant
        ref = ev[key_ref[2]][pos[best[key_ref][0]]]
        rows = []
        for k, (i, tune_mean, edge) in best.items():
            J = ev[k[2]][pos[i]]
            d = J - ref
            n = J.numel()
            rows.append(dict(pre=k[0], sched=k[1], deploy=k[2], lr=cfgs[i]["lr"], t0=cfgs[i]["t0"], edge=edge,
                             tune_J=tune_mean, J=float(J.mean()), se=float(J.std() / n ** 0.5),
                             dJ_vs_best_adam=float(d.mean()), se_d=float(d.std() / n ** 0.5),
                             dead=float(ev["dead"][pos[i]].mean())))
        rows.sort(key=lambda r: -r["J"])
        res[str(kappa)] = dict(ref=list(key_ref), rows=rows)
        print(f"\n=== kappa={kappa}  ref(best tuned Adam)={key_ref}  eval lifetimes={ARGS.eval_lifetimes}")
        print(f"{'pre':8s} {'sched':5s} {'deploy':8s} {'lr':>8s} {'t0':>5s} {'J':>7s} {'se':>6s} {'dJ':>8s} {'se_d':>6s} {'dead':>5s}")
        for r in rows:
            print(f"{r['pre']:8s} {r['sched']:5s} {r['deploy']:8s} {r['lr']:8.2e} {r['t0']:5.0f} {r['J']:7.4f} "
                  f"{r['se']:6.4f} {r['dJ_vs_best_adam']:+8.4f} {r['se_d']:6.4f} {r['dead']:5.3f}{'  EDGE' if r['edge'] else ''}")
    Path(ARGS.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
