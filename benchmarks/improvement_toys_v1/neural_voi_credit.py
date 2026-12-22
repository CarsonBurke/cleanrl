"""Stage 2: projected-final marginal VOI credit with the learner's own Fisher as uncertainty, nonlinear bandit.

Means m_a = g(x_a), g a random tanh MLP (unit variance per problem). Learner: 1-hidden-layer tanh MLP (width 32, p = 225), Adam on
replayed minibatches of its own lifetime data, anchored to its init (the Laplace prior). Uncertainty: the accumulated Fisher of the
learner's per-sample output-gradient stream, P = Lambda0 + sum_t u_t u_t^T (u = J(x_t)/s: GGN; u = J(x_t) r_t/s^2: empirical), kept as
Sigma = P^-1 by Sherman-Morrison with the Jacobian at observation time. Variants: full network, last layer, diagonal, empirical.
Credit (stage 1 formula) in arm space: with C = J_now Sigma J_now^T, D = diag(T pi / s^2), projected-final arm covariance
C_M = C - C D^1/2 (I + D^1/2 C D^1/2)^-1 D^1/2 C, Cov(Z_A) = C - C_M, slope of arm a's extra pull on arm b = C_M[a,b] / sqrt(s^2 + C_M[a,a]).
Commit for every behavior: argmax of the main learner's output. References: 8-member bootstrapped anchored ensemble Thompson, greedy, uniform.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--problems", type=int, default=1024)
p.add_argument("--arms", type=int, default=20)
p.add_argument("--dim", type=int, default=5)
p.add_argument("--hidden", type=int, default=32)
p.add_argument("--teacher-hidden", type=int, default=16)
p.add_argument("--teacher-gain", type=float, default=2.0)
p.add_argument("--noise", type=float, default=1.0)
p.add_argument("--budgets", type=int, nargs="+", default=[30, 100, 300])
p.add_argument("--ensemble", type=int, default=8)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--sgd-steps", type=int, default=2)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--draws", type=int, default=64, help="scrambled Sobol points over the arm-space preposterior")
p.add_argument("--chunk", type=int, default=64)
p.add_argument("--beta", type=float, default=10.0, help="score-delivery step (stage 1 best)")
p.add_argument("--policies", nargs="+", default=None)
p.add_argument("--out", default="benchmarks/improvement_toys_v1/results/neural_voi_credit.json")
ARGS = p.parse_args()
DEV = torch.device("cuda")
K, D, H, S2, E = ARGS.arms, ARGS.dim, ARGS.hidden, ARGS.noise ** 2, ARGS.ensemble
NP = H * D + 3 * H + 1  # [W1, b1, w2, b2]
LL = slice(H * D + H, NP)  # last layer [w2, b2]
POLICIES = ["uniform", "greedy", "ens_ts", "fisher_ts", "kg_full", "derived_full", "derived_ll", "derived_diag", "derived_emp",
            "derived_score_full"]
VARIANTS = ("full", "ll", "diag", "emp")


# ---------------------------------------------------------------- credit (arm space, exact eta integration)
def expected_max_gain(z, s):
    """Exact E_eta[max_b (z_b + s_ab eta)] - max_b z_b, eta ~ N(0,1). z (b, n, Kb), s (b, Ka, Kb) -> (b, n, Ka)."""
    a = z - z.amax(-1, keepdim=True)
    a, sl = a[:, :, None, :], s[:, None]
    ds = sl[..., :, None] - sl[..., None, :]
    da = a[..., None, :] - a[..., :, None]
    r = da / ds
    lo = torch.where(ds > 0, r, -math.inf).amax(-1)
    hi = torch.where(ds < 0, r, math.inf).amin(-1)
    eye = torch.eye(z.shape[-1], dtype=torch.bool, device=DEV)
    idx = torch.arange(z.shape[-1], device=DEV)
    beaten = (da > 0) | ((da == 0) & (idx[None, :] < idx[:, None]))
    dead = ((ds == 0) & ~eye & beaten).any(-1)
    live = (hi > lo) & ~dead
    pdf = lambda x: torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    val = a * (torch.special.ndtr(hi) - torch.special.ndtr(lo)) + sl * (pdf(lo) - pdf(hi))
    return torch.where(live, val, 0.0).sum(-1)


def psd_sqrt(S):
    ev, U = torch.linalg.eigh(S)
    return U * ev.clamp_min(0).sqrt().unsqueeze(-2)


def projected_cov(C, Tpi):
    """Arm covariance after adding information sum_b Tpi_b x_b x_b^T / s^2 (Woodbury in arm space)."""
    d = (Tpi / S2).clamp_min(0).sqrt()
    G = d[:, :, None] * C * d[:, None, :] + torch.eye(K, device=DEV, dtype=C.dtype)
    Cd = C * d[:, None, :]
    return C - Cd @ torch.linalg.solve(G, Cd.transpose(1, 2))


def credit(m, C, Tpi, gen):
    """c_a = V(final + one pull of a) - V(final). m (B,K) means, C (B,K,K) current arm covariance, Tpi (B,K) projected pulls."""
    CM = projected_cov(C.double(), Tpi.double())
    myopic = not bool((Tpi != 0).any())
    sab = (CM / (S2 + torch.diagonal(CM, dim1=1, dim2=2)).sqrt()[:, :, None]).float()  # row a: slopes on arms b
    B = m.shape[0]
    if myopic:
        eps = torch.zeros(B, 1, K, device=DEV)
        L = torch.zeros(B, K, K, device=DEV)
    else:
        L = psd_sqrt(C.double() - CM).float()
        sob = torch.quasirandom.SobolEngine(K, scramble=True, seed=int(torch.randint(2 ** 31, (1,), generator=gen, device=DEV)))
        u = sob.draw(ARGS.draws).to(DEV).clamp(1e-6, 1 - 1e-6)
        sign = torch.randint(2, (B, 1, K), device=DEV, generator=gen) * 2.0 - 1
        eps = (math.sqrt(2) * torch.erfinv(2 * u - 1))[None] * sign
    out = torch.empty(B, K, device=DEV)
    mf = m.float()
    for i in range(0, B, ARGS.chunk):
        j = slice(i, i + ARGS.chunk)
        z = mf[j, None] + torch.einsum("bke,bne->bnk", L[j], eps[j])
        out[j] = expected_max_gain(z, sab[j]).mean(1)
    return out


def woodbury_check():
    """Arm-space projected covariance equals X (P + T F)^-1 X^T computed in parameter space (linear-Gaussian)."""
    g = torch.Generator(device=DEV).manual_seed(3)
    X = torch.randn(64, K, D, device=DEV, generator=g, dtype=torch.float64)
    Pm = torch.eye(D, device=DEV, dtype=torch.float64) + X.transpose(1, 2) @ X * 0.3
    pi = torch.softmax(torch.randn(64, K, device=DEV, generator=g, dtype=torch.float64), -1)
    Tpi = 37 * pi
    C = X @ torch.linalg.inv(Pm) @ X.transpose(1, 2)
    ref = X @ torch.linalg.inv(Pm + torch.einsum("bk,bkd,bke->bde", Tpi, X, X) / S2) @ X.transpose(1, 2)
    return (projected_cov(C, Tpi) - ref).abs().max().item()


# ---------------------------------------------------------------- batched MLP (manual forward and Jacobian)
def unpack(th):  # th (B, M, NP) -> W1 (B,M,H,D), b1, w2, b2
    W1 = th[..., :H * D].unflatten(-1, (H, D))
    return W1, th[..., H * D:H * D + H], th[..., H * D + H:H * D + 2 * H], th[..., -1]


def forward(th, x):
    """th (B, M, NP), x (B, M, n, D) -> f (B, M, n), J (B, M, n, NP)."""
    W1, b1, w2, b2 = unpack(th)
    h = torch.tanh(torch.einsum("bmhd,bmnd->bmnh", W1, x) + b1[:, :, None])
    f = (h * w2[:, :, None]).sum(-1) + b2[..., None]
    gpre = w2[:, :, None] * (1 - h * h)  # (B,M,n,H)
    J = torch.cat([(gpre[..., :, None] * x[..., None, :]).flatten(-2), gpre, h, torch.ones_like(f)[..., None]], -1)
    return f, J


def init_params(B, M, gen):
    th = torch.cat([torch.randn(B, M, H * D, device=DEV, generator=gen) / math.sqrt(D),
                    torch.randn(B, M, H, device=DEV, generator=gen),
                    torch.randn(B, M, H, device=DEV, generator=gen) / math.sqrt(H),
                    torch.randn(B, M, 1, device=DEV, generator=gen)], -1)
    prior_var = torch.cat([torch.full((H * D,), 1.0 / D), torch.ones(H), torch.full((H,), 1.0 / H), torch.ones(1)]).to(DEV)
    return th, prior_var


class Problems:
    def __init__(self, N, seed):
        g = torch.Generator(device=DEV).manual_seed(seed)
        B, Th = ARGS.problems, ARGS.teacher_hidden
        self.X = torch.randn(B, K, D, device=DEV, generator=g)
        W = torch.randn(B, Th, D, device=DEV, generator=g) * ARGS.teacher_gain / math.sqrt(D)
        c = torch.randn(B, Th, device=DEV, generator=g)
        v = torch.randn(B, Th, device=DEV, generator=g)
        raw = (torch.tanh(torch.einsum("bhd,bkd->bkh", W, self.X) + c[:, None]) * v[:, None]).sum(-1)
        self.m = (raw - raw.mean(1, keepdim=True)) / raw.std(1, keepdim=True)
        self.eps = torch.randn(B, K, N, device=DEV, generator=g)  # n-th pull of arm a: common across behaviors
        self.lin = self.linear_r2()

    def linear_r2(self):
        """Fraction of arm-mean variance a linear model of x explains (nonlinearity of the problem)."""
        Xa = torch.cat([self.X, torch.ones_like(self.X[..., :1])], -1)
        w = torch.linalg.lstsq(Xa, self.m.unsqueeze(-1)).solution
        res = self.m - (Xa @ w).squeeze(-1)
        return 1 - (res.var(1) / self.m.var(1)).mean().item()


# ---------------------------------------------------------------- one behavior, all lifetimes in parallel
def run(pol, N, prob, seed, init_seed):
    gen = torch.Generator(device=DEV).manual_seed(seed)  # behavior randomness and minibatch draws
    gi = torch.Generator(device=DEV).manual_seed(init_seed)  # learner init, anchors and bootstrap: shared across behaviors
    B = ARGS.problems
    ar = torch.arange(B, device=DEV)
    M = 1 + E  # member 0 = main learner (commits); 1..E = bootstrapped anchored ensemble
    th, prior_var = init_params(B, M, gi)
    th0 = th.clone()
    m1, m2 = torch.zeros_like(th), torch.zeros_like(th)
    step = 0
    hist_a = torch.zeros(B, N, dtype=torch.long, device=DEV)
    hist_y = torch.zeros(B, N, device=DEV)
    boot = (torch.rand(B, M, N, device=DEV, generator=gi) < 0.5).float() * 2
    boot[:, 0] = 1.0
    Xm = prob.X[:, None].expand(B, M, K, D)
    pv = prior_var.double()
    Sig = {"full": torch.diag(pv).repeat(B, 1, 1), "emp": torch.diag(pv).repeat(B, 1, 1),
           "ll": torch.diag(pv[LL]).repeat(B, 1, 1)}
    prec_diag = (1 / pv).repeat(B, 1)
    cnt = torch.zeros(B, K, device=DEV)
    phi = torch.zeros(B, K, device=DEV)
    ent, calib = [], {}
    for t in range(N):
        f, J = forward(th, Xm)  # (B,M,K), (B,M,K,NP)
        fm, Jm = f[:, 0].double(), J[:, 0].double()
        T = N - t - 1

        def arm_cov(var):
            if var == "diag":
                return (Jm / prec_diag[:, None]) @ Jm.transpose(1, 2)
            Jv = Jm[..., LL] if var == "ll" else Jm
            return Jv @ Sig[var] @ Jv.transpose(1, 2)

        if t in (N // 2, N - 1):  # key t<n>: after n observations  # calibration of predicted arm-mean sd against the actual error of the main learner
            err = (fm - prob.m.double()).abs()
            cal = {}
            for var in VARIANTS:
                sd = torch.diagonal(arm_cov(var), dim1=1, dim2=2).clamp_min(1e-12).sqrt()
                cal[var] = (sd, err)
            ens = f[:, 1:].double()
            cal["ens"] = (ens.std(1), (ens.mean(1) - prob.m.double()).abs())
            cal["ens_main"] = (ens.std(1) * math.sqrt(1 + 1 / E), err)  # ensemble spread as a predictor of member 0's error
            calib[f"t{t}"] = {k: {"z2": ((e / s) ** 2).mean().item(), "sd": s.mean().item(), "err": e.mean().item(),
                                      "corr_sd_err": batch_corr(s, e)} for k, (s, e) in cal.items()}
        if pol == "uniform":
            a = torch.randint(K, (B,), device=DEV, generator=gen)
        elif pol == "greedy":
            a = (fm + 1e-6 * torch.rand(B, K, device=DEV, generator=gen, dtype=torch.float64)).argmax(1)
        elif pol == "ens_ts":
            k = torch.randint(1, M, (B,), device=DEV, generator=gen)
            a = f[ar, k].argmax(1)
        elif pol == "fisher_ts":
            C = arm_cov("full")
            Lc = psd_sqrt(C)
            a = (fm + (Lc @ torch.randn(B, K, 1, device=DEV, generator=gen, dtype=torch.float64)).squeeze(-1)).argmax(1)
        elif pol == "derived_score_full":
            pi = torch.softmax(phi, -1)
            c = credit(fm, arm_cov("full"), T * pi, gen)
            ce = c - (pi * c).sum(-1, keepdim=True)
            phi = phi + ARGS.beta * pi * ce / ((pi * ce ** 2).sum(-1, keepdim=True).sqrt() + 1e-30)
            a = torch.multinomial(pi, 1, generator=gen).squeeze(1)
            ent.append(-(pi * pi.clamp_min(1e-30).log()).sum(-1).mean().item())
        elif pol == "kg_full":
            c = credit(fm, arm_cov("full"), torch.zeros_like(fm), gen)
            a = (c + (1e-6 * c.amax(-1, keepdim=True) + 1e-30) * torch.rand(B, K, device=DEV, generator=gen, dtype=torch.float64)).argmax(1)
        else:
            var = pol.split("_")[1]
            beh = (cnt + 1) / (t + K)
            c = credit(fm, arm_cov(var), T * beh, gen)
            a = (c + (1e-6 * c.amax(-1, keepdim=True) + 1e-30) * torch.rand(B, K, device=DEV, generator=gen)).argmax(1)
        y = prob.m[ar, a] + ARGS.noise * prob.eps[ar, a, cnt[ar, a].long()]
        cnt[ar, a] += 1
        hist_a[:, t], hist_y[:, t] = a, y
        # Fisher stream: Jacobian of the main learner at observation time, before training on it
        g = Jm[ar, a]
        r = (y.double() - fm[ar, a])
        for var, u in (("full", g / ARGS.noise), ("emp", g * r[:, None] / S2), ("ll", g[:, LL] / ARGS.noise)):
            Su = (Sig[var] @ u.unsqueeze(-1)).squeeze(-1)
            Sig[var] = Sig[var] - Su[:, :, None] * Su[:, None, :] / (1 + (u * Su).sum(-1))[:, None, None]
        prec_diag = prec_diag + g * g / S2
        # learner update: Adam on replayed minibatches, anchored to init (MAP under the Laplace prior)
        for _ in range(ARGS.sgd_steps):
            idx = (torch.rand(B, M, ARGS.batch, device=DEV, generator=gen) * (t + 1)).long()
            ai = hist_a[ar[:, None, None], idx]
            xb = prob.X[ar[:, None, None], ai]
            fb, Jb = forward(th, xb)
            wgt = boot[ar[:, None, None], torch.arange(M, device=DEV)[None, :, None], idx]
            res = (fb - hist_y[ar[:, None, None], idx]) * wgt
            grad = (res[..., None] * Jb).mean(2) / S2 + (th - th0) / prior_var / (t + 1)
            m1.mul_(0.9).add_(grad, alpha=0.1)
            m2.mul_(0.999).add_(grad * grad, alpha=0.001)
            step += 1
            th = th - ARGS.lr * (m1 / (1 - 0.9 ** step)) / ((m2 / (1 - 0.999 ** step)).sqrt() + 1e-8)
    f, _ = forward(th, Xm)
    commit = f[:, 0].argmax(1)
    reg = prob.m.max(1).values - prob.m[ar, commit]
    out = {"reg": reg, "calib": calib}
    if ent:
        out["ent"] = [ent[min(N - 1, int(q * N))] for q in (0, .25, .5, .75, .95)]
    return out


def batch_corr(x, y):
    x, y = x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
    return ((x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1) + 1e-12)).mean().item()


def main():
    res = {"args": vars(ARGS), "woodbury_err": woodbury_check(), "results": {}}
    print(f"woodbury arm-space vs parameter-space max abs err {res['woodbury_err']:.2e}", flush=True)
    for N in ARGS.budgets:
        t0 = time.time()
        prob = Problems(N, 2000 + N)
        print(f"N={N} problem nonlinearity: linear R^2 of arm means {prob.lin:.3f}", flush=True)
        regs, r = {}, {}
        res["results"][N] = r
        for i, pol in enumerate(ARGS.policies or POLICIES):
            o = run(pol, N, prob, seed=11 * N + i, init_seed=3000 + N)
            regs[pol] = o.pop("reg")
            r[pol] = {"regret": regs[pol].mean().item(), "se": (regs[pol].std() / math.sqrt(ARGS.problems)).item(), **o}
            print(f"N={N:4d} {pol:20s} {r[pol]['regret']:.4f} +- {r[pol]['se']:.4f} ({time.time() - t0:.0f}s)"
                  + (f" ent {[round(e, 2) for e in o['ent']]}" if "ent" in o else ""), flush=True)
        torch.save({k: v.cpu() for k, v in regs.items()}, ARGS.out.replace(".json", f"_regrets_N{N}.pt"))
        for refname in ("ens_ts", "kg_full"):
            if refname not in regs:
                continue
            for pol in r:
                d = regs[pol] - regs[refname]
                r[pol][f"diff_vs_{refname}"] = [d.mean().item(), (d.std() / math.sqrt(ARGS.problems)).item()]
                print(f"N={N:4d} {pol:20s} vs {refname} {d.mean().item():+.4f} +- {(d.std() / math.sqrt(ARGS.problems)).item():.4f}", flush=True)
        cal = r[(ARGS.policies or POLICIES)[0]]["calib"]
        for tk, cv in cal.items():
            print(f"N={N} calibration [{ARGS.policies[0] if ARGS.policies else POLICIES[0]}] {tk}: " + "  ".join(
                f"{k} z2 {v['z2']:.2f} sd {v['sd']:.2f} err {v['err']:.2f} corr {v['corr_sd_err']:+.2f}" for k, v in cv.items()), flush=True)
        print(f"N={N} done in {time.time() - t0:.0f}s", flush=True)
        Path(ARGS.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
