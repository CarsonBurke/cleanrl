"""Stage 1: projected-final marginal VOI as behavior credit, exact linear-Gaussian bandit.

Credit c_a = V(P + T F + x_a x_a^T / s^2) - V(P + T F), where P is the posterior precision now, F = sum_b pi_b x_b x_b^T / s^2 the
information rate of the current behavior, T the number of pulls left after this one, and V(P') = E[max_b x_b.w'] with w' the
posterior mean after information P' - P arrives (preposterior: w' - w_hat ~ N(0, Sigma - P'^-1)). T = 0 gives the myopic
knowledge gradient. Exact rank-1 split: Cov(Z_{A+a}) = Cov(Z_A) + v_a v_a^T with v_a = M x_a / sqrt(s^2 + x_a^T M x_a),
M = (P + A)^-1, so both terms share eps and the difference is low-variance; (eps, eta) are antithetic.
Final commit for every behavior: argmax_a x_a.w_hat_N. Metric: simple regret, paired by problem (common reward streams).
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--problems", type=int, default=4096)
p.add_argument("--arms", type=int, default=20)
p.add_argument("--dim", type=int, default=5)
p.add_argument("--noise", type=float, default=1.0)
p.add_argument("--budgets", type=int, nargs="+", default=[30, 100, 300])
p.add_argument("--draws", type=int, default=32, help="MC draws for V (antithetic pairs = draws/2)")
p.add_argument("--chunk", type=int, default=2048)
p.add_argument("--estimator", choices=["mc", "exact"], default="exact",
               help="exact: eta integrated in closed form given eps, eps from scrambled Sobol (--draws points)")
p.add_argument("--exact-chunk", type=int, default=128)
p.add_argument("--temps", type=float, nargs="+", default=[0.03, 0.1, 0.3], help="pi = softmax(c / (temp * mean_a c))")
p.add_argument("--betas", type=float, nargs="+", default=[3.0, 10.0, 30.0])
p.add_argument("--taus", type=float, nargs="+", default=[0.0, 0.03, 0.1, 0.3])
p.add_argument("--policies", nargs="+", default=None, help="filter by policy name")
p.add_argument("--out", default="benchmarks/improvement_toys_v1/results/linear_voi_credit.json")
ARGS = p.parse_args()
DEV = torch.device("cuda")
K, D, S2 = ARGS.arms, ARGS.dim, ARGS.noise ** 2


def row_corr(c1, c2):
    """Mean across problems of the across-arm correlation, skipping rows where either credit has underflowed (solved)."""
    d1, d2 = c1.double() - c1.double().mean(-1, keepdim=True), c2.double() - c2.double().mean(-1, keepdim=True)
    n = d1.norm(dim=-1) * d2.norm(dim=-1)
    ok = n > 1e-24
    return ((d1 * d2).sum(-1)[ok] / n[ok]).mean().item()


def entropy(pi):
    return -(pi * pi.clamp_min(1e-30).log()).sum(-1)


def psd_sqrt(S):
    ev, U = torch.linalg.eigh(S)
    return U * ev.clamp_min(0).sqrt().unsqueeze(-2)


def draws(B, gen):
    if ARGS.estimator == "exact":
        sob = torch.quasirandom.SobolEngine(D, scramble=True, seed=int(torch.randint(2 ** 31, (1,), generator=gen, device=DEV)))
        u = sob.draw(ARGS.draws).to(DEV).clamp(1e-6, 1 - 1e-6)
        sign = torch.randint(2, (B, 1, D), device=DEV, generator=gen) * 2.0 - 1  # per-problem randomization
        return (math.sqrt(2) * torch.erfinv(2 * u - 1))[None] * sign, None
    h = ARGS.draws // 2
    eps = torch.randn(B, h, D, device=DEV, generator=gen)
    eta = torch.randn(B, h, device=DEV, generator=gen)
    return torch.cat([eps, -eps], 1), torch.cat([eta, -eta], 1)


def credit(X, w, Sigma, P, A, eps, eta):
    """Marginal VOI of one more pull of each arm at added information A. Returns (B, K) in reward units."""
    M = torch.linalg.inv(P + A)
    L = psd_sqrt(Sigma - M).float()  # sqrt of Cov(Z_A)
    Mx = (M @ X.transpose(1, 2)).transpose(1, 2)  # (B, K, D): M x_a
    v = Mx / (S2 + (Mx * X).sum(-1, keepdim=True)).sqrt()
    Xf = X.float()
    sab = (v.float() @ Xf.transpose(1, 2))  # (B, Ka, Kb): x_b . v_a
    m = (Xf @ w.float().unsqueeze(-1)).squeeze(-1)  # (B, K)
    out = torch.empty(X.shape[0], K, device=DEV)
    if eta is None:
        myopic = not bool((A != 0).any())
        e = eps[:, :1] * 0 if myopic else eps  # T = 0: Cov(Z_A) = 0, eps is irrelevant
        for i in range(0, X.shape[0], ARGS.exact_chunk):
            j = slice(i, i + ARGS.exact_chunk)
            z = m[j, None] + torch.einsum("bkd,bde,bne->bnk", Xf[j], L[j], e[j])
            out[j] = expected_max_gain(z, sab[j]).mean(1)
        return out
    ch = max(1, min(ARGS.chunk, 2 ** 27 // (eps.shape[1] * K * K)))
    for i in range(0, X.shape[0], ch):
        j = slice(i, i + ch)
        z = m[j, None] + torch.einsum("bkd,bde,bne->bnk", Xf[j], L[j], eps[j])  # (b, n, Kb): m + X L eps
        base = z.amax(-1)  # (b, n)
        top = (z[:, :, None, :] + sab[j, None] * eta[j, :, None, None]).amax(-1)  # (b, n, Ka)
        out[j] = (top - base[..., None]).mean(1)
    return out


def expected_max_gain(z, s):
    """Exact E_eta[max_b (z_b + s_ab eta)] - max_b z_b, eta ~ N(0,1). z (b, n, Kb), s (b, Ka, Kb) -> (b, n, Ka).
    Line b is the max on the interval [lo_b, hi_b]: lo from crossings with flatter lines, hi from steeper ones."""
    a = z - z.amax(-1, keepdim=True)  # shift so the result is the gain directly
    a, sl = a[:, :, None, :], s[:, None]  # (b, n, 1, Kb), (b, 1, Ka, Kb)
    ds = sl[..., :, None] - sl[..., None, :]  # (b, 1, Ka, Kb, Kb'): s_b - s_b'
    da = a[..., None, :] - a[..., :, None]  # (b, n, 1, Kb, Kb'): a_b' - a_b
    r = da / ds
    lo = torch.where(ds > 0, r, -math.inf).amax(-1)
    hi = torch.where(ds < 0, r, math.inf).amin(-1)
    eye = torch.eye(z.shape[-1], dtype=torch.bool, device=DEV)
    idx = torch.arange(z.shape[-1], device=DEV)
    beaten = (da > 0) | ((da == 0) & (idx[None, :] < idx[:, None]))  # equal slope: higher line (lower index on ties) wins
    dead = ((ds == 0) & ~eye & beaten).any(-1)
    live = (hi > lo) & ~dead
    nd = torch.special.ndtr
    pdf = lambda x: torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    val = a * (nd(hi) - nd(lo)) + sl * (pdf(lo) - pdf(hi))
    return torch.where(live, val, 0.0).sum(-1)


class Problems:
    def __init__(self, N, seed):
        g = torch.Generator(device=DEV).manual_seed(seed)
        self.X = torch.randn(ARGS.problems, K, D, device=DEV, generator=g, dtype=torch.float64) / math.sqrt(D)
        self.beta = torch.randn(ARGS.problems, D, device=DEV, generator=g, dtype=torch.float64)
        self.m = (self.X @ self.beta.unsqueeze(-1)).squeeze(-1)
        self.eps = torch.randn(ARGS.problems, K, N, device=DEV, generator=g, dtype=torch.float64)  # n-th pull of arm a


def ttts(X, w, Sigma, gen, tries=64, rounds=16):
    """Top-two Thompson, beta 0.5: leader from one posterior draw, challenger = argmax of the first redraw that differs."""
    B = X.shape[0]
    Lc = torch.linalg.cholesky(Sigma)
    samp = lambda n: (X @ (w.unsqueeze(1) + torch.randn(B, n, D, device=DEV, generator=gen, dtype=torch.float64)
                           @ Lc.transpose(1, 2)).transpose(1, 2)).argmax(1)
    lead = samp(1)[:, 0]
    chal = torch.full_like(lead, -1)
    for _ in range(rounds):  # resample unresolved rows; the leader is used only if all rounds fail
        rest = samp(tries)
        diff = rest != lead[:, None]
        got = rest.gather(1, diff.float().argmax(1, keepdim=True)).squeeze(1)
        chal = torch.where((chal < 0) & diff.any(1), got, chal)
        if bool((chal >= 0).all()):
            break
    chal = torch.where(chal < 0, lead, chal)
    coin = torch.rand(B, device=DEV, generator=gen) < 0.5
    return torch.where(coin, lead, chal)


def run(pol, N, prob, seed, par=None, stop=None):
    """pol in uniform, greedy (par=tau), thompson, ttts, kg, derived_argmax, derived_softmax (par=temp), derived_score (par=beta)."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    X, B = prob.X, ARGS.problems
    P = torch.eye(D, device=DEV, dtype=torch.float64).repeat(B, 1, 1)
    bv = torch.zeros(B, D, device=DEV, dtype=torch.float64)
    cnt = torch.zeros(B, K, device=DEV, dtype=torch.long)
    phi = torch.zeros(B, K, device=DEV)
    pi_prev = torch.full((B, K), 1.0 / K, device=DEV)
    ar = torch.arange(B, device=DEV)
    diag = {"ent": [], "dH_der": [], "dH_kg": [], "corr": [], "agree": [], "der_eq_kg_last": None}
    for t in range(N):
        Sigma = torch.linalg.inv(P)
        w = (Sigma @ bv.unsqueeze(-1)).squeeze(-1)
        if t == stop:
            return w, Sigma, P, cnt
        T = N - t - 1
        if pol == "uniform":
            a = torch.randint(K, (B,), device=DEV, generator=gen)
        elif pol == "greedy":
            mu = (X @ w.unsqueeze(-1)).squeeze(-1).float()
            if par == 0:
                a = (mu + 1e-6 * torch.rand(B, K, device=DEV, generator=gen)).argmax(1)
            else:
                a = torch.multinomial(torch.softmax(mu / par, -1), 1, generator=gen).squeeze(1)
        elif pol == "thompson":
            z = torch.randn(B, D, 1, device=DEV, generator=gen, dtype=torch.float64)
            a = (X @ (w.unsqueeze(-1) + torch.linalg.cholesky(Sigma) @ z)).squeeze(-1).argmax(1)
        elif pol == "ttts":
            a = ttts(X, w, Sigma, gen)
        else:
            eps, eta = draws(B, gen)
            if pol == "kg":
                c = credit(X, w, Sigma, P, torch.zeros_like(P), eps, eta)
                a = (c + (1e-6 * c.amax(-1, keepdim=True) + 1e-30) * torch.rand(B, K, device=DEV, generator=gen)).argmax(1)
            else:
                if pol == "derived_argmax":
                    beh = (cnt.float() + 1) / (t + K)
                elif pol == "derived_score":
                    beh = torch.softmax(phi, -1)
                else:
                    beh = pi_prev
                F = torch.einsum("bk,bkd,bke->bde", beh.double(), X, X) / S2
                c = credit(X, w, Sigma, P, T * F, eps, eta)
                if pol == "derived_argmax":
                    ckg = credit(X, w, Sigma, P, torch.zeros_like(P), eps, eta)
                    diag["agree"].append((c.argmax(1) == ckg.argmax(1)).float().mean().item())
                    diag["corr"].append(row_corr(c, ckg))
                    a = (c + (1e-6 * c.amax(-1, keepdim=True) + 1e-30) * torch.rand(B, K, device=DEV, generator=gen)).argmax(1)
                elif pol == "derived_softmax":
                    pi = torch.softmax(c / (par * c.mean(-1, keepdim=True) + 1e-30), -1)
                    pi_prev = pi
                    a = torch.multinomial(pi, 1, generator=gen).squeeze(1)
                else:  # score delivery, exact expectation over arms: sum_a pi_a (c_a - cbar)(e_a - pi) = pi * (c - cbar)
                    pi = beh
                    a = torch.multinomial(pi, 1, generator=gen).squeeze(1)
                    # direction diagnostics against myopic KG on the same state and same draws
                    ckg = credit(X, w, Sigma, P, torch.zeros_like(P), eps, eta)
                    lp = pi.clamp_min(1e-30).log()
                    Hn = entropy(pi)
                    for key, cc in (("dH_der", c), ("dH_kg", ckg)):
                        g = pi * (cc - (pi * cc).sum(-1, keepdim=True))
                        diag[key].append((-(pi * (lp + Hn[:, None])) * g).sum(-1))  # dH along the credit's score step
                    diag["corr"].append(row_corr(c, ckg))
                    if T == 0:
                        diag["der_eq_kg_last"] = (c - ckg).abs().max().item()
                    ce = c - (pi * c).sum(-1, keepdim=True)
                    g = pi * ce / ((pi * ce ** 2).sum(-1, keepdim=True).sqrt() + 1e-30)
                    phi = phi + par * g
                if pol != "derived_argmax":
                    diag["ent"].append(entropy(pi).mean().item())
        y = prob.m[ar, a] + ARGS.noise * prob.eps[ar, a, cnt[ar, a]]
        x = X[ar, a]
        P = P + x.unsqueeze(-1) * x.unsqueeze(-2) / S2
        bv = bv + x * (y / S2).unsqueeze(-1)
        cnt[ar, a] += 1
    w = torch.linalg.solve(P, bv.unsqueeze(-1)).squeeze(-1)
    commit = (X @ w.unsqueeze(-1)).squeeze(-1).argmax(1)
    reg = prob.m.max(1).values - prob.m[ar, commit]
    out = {"reg": reg}
    if diag["ent"]:
        out["ent"] = [diag["ent"][min(N - 1, int(f * N))] for f in (0, .25, .5, .75, .95)]
    if diag["agree"]:
        q = lambda v, a, b: sum(v[a:b]) / max(1, len(v[a:b]))
        out.update(agree_kg_early=q(diag["agree"], 0, N // 4), agree_kg_late=q(diag["agree"], 3 * N // 4, N),
                   corr_kg_early=q(diag["corr"], 0, N // 4), corr_kg_late=q(diag["corr"], 3 * N // 4, N))
    if diag["dH_der"]:
        late = slice(3 * N // 4, N)
        dHd, dHk = torch.stack(diag["dH_der"][late]), torch.stack(diag["dH_kg"][late])
        early = slice(0, N // 4)
        e_d, e_k = torch.stack(diag["dH_der"][early]), torch.stack(diag["dH_kg"][early])
        out.update(less_late_der=(dHd > 0).float().mean().item(), less_late_kg=(dHk > 0).float().mean().item(),
                   less_early_der=(e_d > 0).float().mean().item(), less_early_kg=(e_k > 0).float().mean().item(),
                   corr_early=sum(diag["corr"][early]) / len(diag["corr"][early]),
                   corr_late=sum(diag["corr"][late]) / len(diag["corr"][late]), der_eq_kg_last=diag["der_eq_kg_last"])
    return out


def credit_noise_check(prob, N):
    """Repeatability and bias of the credit on a mid-run TTTS state (t = N/2, T = N/2 - 1, F from the empirical allocation).
    corr: centered credit across two independent draw sets; agree: argmax agreement; bias vs a 4096-draw plain MC reference."""
    w, Sigma, P, cnt = run("ttts", N, prob, seed=99, stop=N // 2)
    F = torch.einsum("bk,bkd,bke->bde", (cnt.double() + 1) / (N // 2 + K), prob.X, prob.X) / S2
    res, saved = {}, (ARGS.estimator, ARGS.draws)
    for T in (0, N // 2 - 1):
        A = T * F
        cs = {}
        for est, n, seeds in (("exact", 32, (5, 6)), ("mc", 128, (7, 8)), ("mc", 4096, (9,))):
            ARGS.estimator, ARGS.draws = est, n
            for sd in seeds:
                cs[(est, n, sd)] = credit(prob.X, w, Sigma, P, A, *draws(ARGS.problems, torch.Generator(device=DEV).manual_seed(sd)))
        ref = cs[("mc", 4096, 9)]
        out = {}
        for est, n, (s1, s2) in (("exact", 32, (5, 6)), ("mc", 128, (7, 8))):
            c1, c2 = cs[(est, n, s1)], cs[(est, n, s2)]
            d1, d2 = c1 - c1.mean(-1, keepdim=True), c2 - c2.mean(-1, keepdim=True)
            out[f"{est}{n}"] = {"corr": round(((d1 * d2).sum(-1) / (d1.norm(dim=-1) * d2.norm(dim=-1) + 1e-30)).mean().item(), 3),
                                "agree": round((c1.argmax(1) == c2.argmax(1)).float().mean().item(), 3),
                                "mean_c": float(f"{c1.mean().item():.3g}"),
                                "rel_bias_vs_mc4096": float(f"{((c1 - ref).mean() / ref.mean()).item():.3g}")}
        res[T] = out
    ARGS.estimator, ARGS.draws = saved
    return res


def main():
    res = {"args": vars(ARGS), "results": {}}
    for N in ARGS.budgets:
        t0 = time.time()
        prob = Problems(N, 1000 + N)
        res.setdefault("credit_noise", {})[N] = cn = credit_noise_check(prob, N)
        print(f"N={N} credit check at t=N/2 (TTTS state):", cn, flush=True)
        regs = {}
        r = res["results"][N] = {}
        specs = [("uniform", None), ("thompson", None), ("ttts", None), ("kg", None), ("derived_argmax", None)]
        specs += [("greedy", x) for x in ARGS.taus] + [("derived_softmax", x) for x in ARGS.temps]
        specs += [("derived_score", x) for x in ARGS.betas]
        if ARGS.policies:
            specs = [sp for sp in specs if sp[0] in ARGS.policies]
        for i, (pol, par) in enumerate(specs):
            key = pol if par is None else f"{pol}@{par:g}"
            o = run(pol, N, prob, seed=7 * N + i, par=par)
            regs[key] = o.pop("reg")
            r[key] = {"regret": regs[key].mean().item(), "se": (regs[key].std() / math.sqrt(ARGS.problems)).item(), **o}
        ref = regs["ttts"]
        torch.save({k: v.cpu() for k, v in regs.items()}, ARGS.out.replace(".json", f"_regrets_N{N}.pt"))
        for key in r:
            d = regs[key] - ref
            r[key]["diff_vs_ttts"], r[key]["diff_se"] = d.mean().item(), (d.std() / math.sqrt(ARGS.problems)).item()
            if "kg" in regs:
                dk = regs[key] - regs["kg"]
                r[key]["diff_vs_kg"], r[key]["diff_kg_se"] = dk.mean().item(), (dk.std() / math.sqrt(ARGS.problems)).item()
            extra = {k: (round(v, 3) if isinstance(v, float) else [round(e, 3) for e in v] if isinstance(v, list) else v)
                     for k, v in r[key].items() if k not in ("regret", "se", "diff_vs_ttts", "diff_se")}
            if "diff_vs_kg" in r[key]:
                extra = {"vsKG": f"{r[key]['diff_vs_kg']:+.4f}+-{r[key]['diff_kg_se']:.4f}", **extra}
            print(f"N={N:4d} {key:24s} {r[key]['regret']:.4f} +- {r[key]['se']:.4f}  vs TTTS {r[key]['diff_vs_ttts']:+.4f}"
                  f" +- {r[key]['diff_se']:.4f} {extra}", flush=True)
        print(f"N={N} done in {time.time() - t0:.0f}s", flush=True)
        Path(ARGS.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
