"""Stage 3: VOI credit for a Beta policy on a continuous contextual bandit with a deceptive optimum (the bridge to HalfCheetah).

Problem (per lifetime): x ~ N(0, I_4), a in [-1,1]^2, r = 1.0 exp(-|a - a_loc(x)|^2 / (2 .35^2)) + 2.0 exp(-|a - a_glob(x)|^2 / (2 .15^2)) +
N(0, 1). a_loc is near the centre (wide basin), a_glob is 0.55-0.9 away (clamped to the box; narrow, higher). Each iteration draws M contexts, acts with the
policy, and takes one PG step. Score = J of the final Beta policy (noiseless, MC over held-out contexts). Arms:
  pg      on-policy PG, learned V baseline, entropy bonus grid (a)
  qvoi    + kappa * c_Q: critic Q(x,a) with its own full Fisher; c = projected-final VOI of the sampled (x,a) for
          V = sum over batch contexts of E[max over candidate actions Q] (stage 2's credit with candidates = policy + uniform actions) (b)
  pvoi_c  + kappa * c_pi: Q-free compatible-feature VOI, c = s^T Sigma_N F Sigma_N s / (1 + s^T Sigma_N s), information s s^T (c1)
  pvoi_e  same with the empirical PG Fisher (delta s)(delta s)^T as the information (c2)
  fts     Fisher-Thompson in policy space: act with theta~ ~ N(theta, nu P^-1), P = I + sum g g^T, g = delta s (d)
All lifetimes run in parallel (torch.func vmap). Init, contexts and reward noise are common across arms (paired by problem).
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.func import grad, vmap

p = argparse.ArgumentParser()
p.add_argument("--problems", type=int, default=1024)
p.add_argument("--batch", type=int, default=16, help="samples per iteration")
p.add_argument("--budgets", type=int, nargs="+", default=[100, 300, 1000], help="iterations")
p.add_argument("--hidden", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-2)
p.add_argument("--gain", type=float, default=4.0, help="alpha = 1 + softplus(gain * o): concentration learnable at PG speed")
p.add_argument("--esc", type=float, default=1.5, help="escape: E_pi r(x) above this (local optimum <= ~1.0, global >= 2.0)")
p.add_argument("--ents", type=float, nargs="+", default=[0.0, 0.003, 0.01, 0.03])
p.add_argument("--kappas", type=float, nargs="+", default=[0.3, 1.0])
p.add_argument("--nus", type=float, nargs="+", default=[0.01, 0.1])
p.add_argument("--cnorm", choices=["frozen", "batch", "anneal", "persist"], default="frozen",
               help="credit scale: frozen early RMS (keeps its time profile), per-batch RMS, per-batch x T/N, or persist: A * p_t + kappa * c / frozen RMS with p_t = exp(-T/tau), the cost of a behavior shift that survives to N")
p.add_argument("--taus", type=float, nargs="+", default=[100.0, 300.0], help="persistence timescale (iterations) for --cnorm persist")
p.add_argument("--cands", type=int, default=12, help="candidate actions per context for the Q credit (half policy, half uniform)")
p.add_argument("--draws", type=int, default=8)
p.add_argument("--arms", nargs="+", default=["pg", "qvoi", "pvoi_c", "pvoi_e", "fts"])
p.add_argument("--out", default="benchmarks/improvement_toys_v1/results/beta_voi_bandit.json")
ARGS = p.parse_args()
DEV = torch.device("cuda")
B, M, H, S2 = ARGS.problems, ARGS.batch, ARGS.hidden, 1.0
PI_SIZES, V_SIZES, Q_SIZES = [4, H, H, 4], [4, H, 1], [6, H, H, 1]
nparam = lambda sz: sum(o * i + o for i, o in zip(sz[:-1], sz[1:]))
P_PI, P_V, P_Q = nparam(PI_SIZES), nparam(V_SIZES), nparam(Q_SIZES)


# ---------------------------------------------------------------- functional networks
def mlp(th, x, sizes):
    k = 0
    for li, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
        W = th[k:k + o * i].reshape(o, i); k += o * i
        b = th[k:k + o]; k += o
        x = W @ x + b
        if li < len(sizes) - 2:
            x = torch.tanh(x)
    return x


def beta_params(th, x):
    o = mlp(th, x, PI_SIZES)
    return 1 + torch.nn.functional.softplus(ARGS.gain * o[:2]), 1 + torch.nn.functional.softplus(ARGS.gain * o[2:])


def logp(th, x, a):
    al, be = beta_params(th, x)
    u = ((a + 1) / 2).clamp(1e-5, 1 - 1e-5)
    return ((al - 1) * u.log() + (be - 1) * (1 - u).log() - torch.lgamma(al) - torch.lgamma(be) + torch.lgamma(al + be)).sum()


def entropy(th, x):
    al, be = beta_params(th, x)
    lnb = torch.lgamma(al) + torch.lgamma(be) - torch.lgamma(al + be)
    return (lnb - (al - 1) * torch.digamma(al) - (be - 1) * torch.digamma(be) + (al + be - 2) * torch.digamma(al + be)).sum()


def pg_loss(th, X, A, adv, ent):
    return -(adv * vmap(logp, (None, 0, 0))(th, X, A)).mean() - ent * vmap(entropy, (None, 0))(th, X).mean()


pg_grad = vmap(grad(pg_loss), (0, 0, 0, 0, None))
scores = vmap(vmap(grad(logp), (None, 0, 0)), (0, 0, 0))  # (B, n, P_PI)
pi_params = vmap(vmap(beta_params, (None, 0)), (0, 0))
v_fn = lambda th, x: mlp(th, x, V_SIZES)[0]
q_fn = lambda th, x, a: mlp(th, torch.cat([x, a]), Q_SIZES)[0]
v_batch = vmap(vmap(v_fn, (None, 0)), (0, 0))
q_batch = vmap(vmap(q_fn, (None, 0, 0)), (0, 0, 0))
q_jac = vmap(vmap(grad(q_fn), (None, 0, 0)), (0, 0, 0))


def mse_anchor(th, X, y, th0, pv, n):
    return 0.5 * ((vmap(v_fn, (None, 0))(th, X) - y) ** 2).mean() / S2 + 0.5 * (((th - th0) ** 2) / pv).sum() / n


def mse_anchor_q(th, X, A, y, th0, pv, n):
    return 0.5 * ((vmap(q_fn, (None, 0, 0))(th, X, A) - y) ** 2).mean() / S2 + 0.5 * (((th - th0) ** 2) / pv).sum() / n


v_grad = vmap(grad(mse_anchor), (0, 0, 0, 0, None, None))
q_grad = vmap(grad(mse_anchor_q), (0, 0, 0, 0, 0, None, None))


def init(sizes, gen, last_scale=1.0):
    parts, pv = [], []
    for li, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
        s = (last_scale if li == len(sizes) - 2 else 1.0) / math.sqrt(i)
        parts += [torch.randn(B, o * i, device=DEV, generator=gen) * s, torch.zeros(B, o, device=DEV)]
        pv += [torch.full((o * i,), 1.0 / i), torch.ones(o)]
    return torch.cat(parts, 1), torch.cat(pv).to(DEV)


class Adam:
    def __init__(self, th, lr):
        self.m, self.v, self.k, self.lr = torch.zeros_like(th), torch.zeros_like(th), 0, lr

    def __call__(self, g):
        self.k += 1
        self.m.mul_(0.9).add_(g, alpha=0.1)
        self.v.mul_(0.999).add_(g * g, alpha=0.001)
        return -self.lr * (self.m / (1 - 0.9 ** self.k)) / ((self.v / (1 - 0.999 ** self.k)).sqrt() + 1e-8)


# ---------------------------------------------------------------- problem
class Problems:
    def __init__(self, N, seed):
        g = torch.Generator(device=DEV).manual_seed(seed)
        self.A1 = torch.randn(B, 2, 4, device=DEV, generator=g)
        self.A2 = torch.randn(B, 2, 4, device=DEV, generator=g)
        self.b2 = torch.randn(B, 2, device=DEV, generator=g)
        self.X = torch.randn(B, N, M, 4, device=DEV, generator=g)
        self.noise = torch.randn(B, N, M, device=DEV, generator=g)
        self.Xe = torch.randn(B, 64, 4, device=DEV, generator=g)
        self.init_seed = seed + 1

    def optima(self, X):  # X (B, n, 4)
        aloc = 0.35 * torch.tanh(torch.einsum("bij,bnj->bni", self.A1, X) / 2)
        d = torch.einsum("bij,bnj->bni", self.A2, X) + self.b2[:, None]
        aglob = (aloc + 0.9 * d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(-0.9, 0.9)
        return aloc, aglob

    def reward(self, X, A):  # X (B, n, 4), A (B, n, k, 2) -> (B, n, k)
        aloc, aglob = self.optima(X)
        dl = ((A - aloc[:, :, None]) ** 2).sum(-1)
        dg = ((A - aglob[:, :, None]) ** 2).sum(-1)
        return torch.exp(-dl / (2 * 0.35 ** 2)) + 2.0 * torch.exp(-dg / (2 * 0.15 ** 2))


def sample_actions(th, X, k):
    al, be = pi_params(th, X)  # (B, n, 2)
    u = torch.distributions.Beta(al[:, :, None].expand(-1, -1, k, -1), be[:, :, None].expand(-1, -1, k, -1)).sample()
    return 2 * u - 1  # (B, n, k, 2)


def evaluate(th, prob):
    torch.manual_seed(prob.init_seed + 7)  # common evaluation draws across arms
    A = sample_actions(th, prob.Xe, 64)
    er = prob.reward(prob.Xe, A).mean(-1)  # (B, 64): E_pi r(x)
    return er.mean(1), (er > ARGS.esc).float().mean(1)


# ---------------------------------------------------------------- credit pieces
def chol_solve_rhs(L, R):
    """L^-1 R for lower-triangular L (B, p, p), R (B, p, k)."""
    return torch.linalg.solve_triangular(L, R, upper=False)


def woodbury_arm(C, Co, Coo, w):
    """Projected covariance among points given extra information sum_j w_j g_j g_j^T on the observation rows.
    C (B,n,n) among points, Co (B,n,m) points x obs, Coo (B,m,m), w (B or scalar) weight per obs row. w is a python scalar. Returns CM (B,n,n), CMo, CMoo."""
    d = math.sqrt(w)
    G = torch.eye(Coo.shape[-1], device=DEV) + d * d * Coo
    Gi = torch.linalg.inv(G)
    CM = C - d * d * Co @ Gi @ Co.transpose(1, 2)
    CMo = Co - d * d * Co @ Gi @ Coo
    CMoo = Coo - d * d * Coo @ Gi @ Coo
    return CM, CMo, CMoo


def psd_sqrt(S):
    ev, U = torch.linalg.eigh(S)
    return U * ev.clamp_min(0).sqrt().unsqueeze(-2)


def expected_max_gain(z, s):
    """Exact E_eta[max_b (z_b + s_ab eta)] - max_b z_b. z (r, n, Kb), s (r, Ka, Kb) -> (r, n, Ka)."""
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
    live = (hi > lo) & ~((ds == 0) & ~eye & beaten).any(-1)
    pdf = lambda x: torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    val = a * (torch.special.ndtr(hi) - torch.special.ndtr(lo)) + sl * (pdf(lo) - pdf(hi))
    return torch.where(live, val, 0.0).sum(-1)


def q_credit(thq, Lq, thpi, X, A, w, gen):
    """Projected-final VOI of each sampled (x_j, a_j) for sum over batch contexts of E[max over candidates Q]. Returns (B, M)."""
    Kc = ARGS.cands
    cand = torch.cat([sample_actions(thpi, X, Kc // 2),
                      torch.rand(B, M, Kc - Kc // 2, 2, device=DEV, generator=gen) * 2 - 1], 2)  # (B, M, Kc, 2)
    Xc = X[:, :, None].expand(-1, -1, Kc, -1).reshape(B, M * Kc, 4)
    Jc = q_jac(thq, Xc, cand.reshape(B, M * Kc, 2))  # (B, M Kc, P_Q)
    Jo = q_jac(thq, X, A)  # (B, M, P_Q)
    Uc, Uo = chol_solve_rhs(Lq, Jc.transpose(1, 2)), chol_solve_rhs(Lq, Jo.transpose(1, 2))  # Sigma = P^-1 = L^-T L^-1
    C, Co, Coo = Uc.transpose(1, 2) @ Uc, Uc.transpose(1, 2) @ Uo, Uo.transpose(1, 2) @ Uo
    if w > 0:
        CM, CMo, CMoo = woodbury_arm(C, Co, Coo, w)
    else:
        CM, CMo, CMoo = C, Co, Coo
    blk = lambda Z: Z.reshape(B, M, Kc, M, Kc).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)  # per-context (B, M, Kc, Kc)
    Sz = blk(C) - blk(CM)  # Cov(Z_A) of candidate values within each context
    slopes = CMo.reshape(B, M, Kc, M) / (S2 + torch.diagonal(CMoo, dim1=1, dim2=2)).sqrt()[:, None, None, :]
    slopes = slopes.permute(0, 1, 3, 2).reshape(B * M, M, Kc)  # (ctx, obs, cand)
    m = q_batch(thq, Xc, cand.reshape(B, M * Kc, 2)).reshape(B * M, Kc)
    if w > 0:
        L = psd_sqrt(Sz.reshape(B * M, Kc, Kc))
        sob = torch.quasirandom.SobolEngine(Kc, scramble=True, seed=int(torch.randint(2 ** 31, (1,), generator=gen, device=DEV)))
        u = sob.draw(ARGS.draws).to(DEV).clamp(1e-6, 1 - 1e-6)
        sign = torch.randint(2, (B * M, 1, Kc), device=DEV, generator=gen) * 2.0 - 1
        z = m[:, None] + torch.einsum("rke,rne->rnk", L, (math.sqrt(2) * torch.erfinv(2 * u - 1))[None] * sign)
    else:
        z = m[:, None]
    out = torch.empty(B * M, M, device=DEV)
    ch = 1024
    for i in range(0, B * M, ch):
        out[i:i + ch] = expected_max_gain(z[i:i + ch], slopes[i:i + ch]).mean(1)
    return out.reshape(B, M, M).sum(1)  # sum over contexts -> per observation


def pi_credit(Lp, S, w):
    """Q-free compatible-feature VOI: c_i = |S Sigma_N s_i|^2 / M / (1 + s_i^T Sigma_N s_i), all in batch space."""
    U = chol_solve_rhs(Lp, S.transpose(1, 2))
    Kb = U.transpose(1, 2) @ U  # S Sigma S^T
    KN = woodbury_arm(Kb, Kb, Kb, w)[0] if w > 0 else Kb
    return (KN ** 2).sum(1) / M / (S2 + torch.diagonal(KN, dim1=1, dim2=2))


# ---------------------------------------------------------------- one arm
def run(arm, N, prob, par, ent, seed, tau=1.0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    torch.manual_seed(prob.init_seed + 3)  # action draws: same global stream for every arm
    gi = torch.Generator(device=DEV).manual_seed(prob.init_seed)
    th, _ = init(PI_SIZES, gi, last_scale=0.1)
    thv, pvv = init(V_SIZES, gi)
    thq, pvq = init(Q_SIZES, gi)
    thv0, thq0 = thv.clone(), thq.clone()
    opt, optv, optq = Adam(th, ARGS.lr), Adam(thv, 1e-2), Adam(thq, 3e-3)
    need_q, need_p = arm == "qvoi", arm in ("pvoi_c", "pvoi_e", "fts")
    if need_q:
        Pq = torch.diag(1 / pvq).repeat(B, 1, 1)
        hX, hA, hR = (torch.zeros(B, N * M, k, device=DEV) for k in (4, 2, 1))
    if need_p:
        Pp = torch.eye(P_PI, device=DEV).repeat(B, 1, 1)
    scale, sc_hist, cmean = None, [], []
    t_credit = t_step = 0.0
    for it in range(N):
        X = prob.X[:, it]
        w = (N - it - 1) / S2  # projected future information weight per batch row (M samples per future iteration)
        th_act = th
        if arm == "fts":
            Lp = torch.linalg.cholesky(Pp)
            xi = torch.randn(B, P_PI, 1, device=DEV, generator=gen)
            th_act = th + math.sqrt(par) * torch.linalg.solve_triangular(Lp.transpose(1, 2), xi, upper=True).squeeze(-1)
        A = sample_actions(th_act, X, 1)[:, :, 0]
        r = prob.reward(X, A[:, :, None])[..., 0] + prob.noise[:, it]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        adv = r - v_batch(thv, X)
        adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-6)
        if ARGS.cnorm == "persist":
            adv = adv * math.exp(-(N - it - 1) / tau)  # cost weight: the share of a behavior shift that persists to N
        g = pg_grad(th_act, X, A, adv, ent)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        t_step += t1 - t0
        c = None
        if need_q:
            Lq = torch.linalg.cholesky(Pq)
            c = q_credit(thq, Lq, th, X, A, w, gen)
            Jo = q_jac(thq, X, A)
            Pq = Pq + Jo.transpose(1, 2) @ Jo / S2
            n0 = it * M
            hX[:, n0:n0 + M], hA[:, n0:n0 + M], hR[:, n0:n0 + M, 0] = X, A, r
            for _ in range(2):
                idx = (torch.rand(B, 64, device=DEV, generator=gen) * (n0 + M)).long()
                gq = q_grad(thq, hX.gather(1, idx[..., None].expand(-1, -1, 4)), hA.gather(1, idx[..., None].expand(-1, -1, 2)),
                            hR.gather(1, idx[..., None]).squeeze(-1), thq0, pvq, float(n0 + M))
                thq = thq + optq(gq)
        if need_p:
            S = scores(th_act, X, A)
            if arm != "fts":
                Lp = torch.linalg.cholesky(Pp)
                c = pi_credit(Lp, S, w)
            G = S if arm == "pvoi_c" else S * adv[..., None]  # information rows
            Pp = Pp + G.transpose(1, 2) @ G / S2
        if c is not None:
            cmean.append(c.mean().item())
            cc = c - c.mean(1, keepdim=True)
            sd = cc.std(1, keepdim=True)
            if ARGS.cnorm in ("frozen", "persist"):
                if it < 10:
                    sc_hist.append(sd)
                    scale = torch.stack(sc_hist).mean(0) + 1e-12
                wgt = par / scale
            else:
                wgt = par / (sd + 1e-12) * ((N - it - 1) / N if ARGS.cnorm == "anneal" else 1.0)
            adv = adv + wgt * cc  # frozen early RMS: the credit's time profile (it grows as T -> 0) survives delivery
            g = pg_grad(th_act, X, A, adv, ent)
        torch.cuda.synchronize(); t_credit += time.perf_counter() - t1
        th = th + opt(g)
        # V baseline on the current batch
        for _ in range(2):
            thv = thv + optv(v_grad(thv, X, r, thv0, pvv, float((it + 1) * M)))
    J, esc = evaluate(th, prob)
    out = {"J": J, "esc": esc, "ms_step": 1e3 * t_step / N, "ms_extra": 1e3 * t_credit / N}
    if cmean:
        out["c_mean_traj"] = [cmean[min(N - 1, int(f * N))] for f in (0, .25, .5, .75, .95)]
    return out


def main():
    res = {"args": vars(ARGS), "params": {"pi": P_PI, "v": P_V, "q": P_Q}, "results": {}}
    print(f"params: policy {P_PI}, V {P_V}, Q {P_Q}", flush=True)
    for N in ARGS.budgets:
        t0 = time.time()
        prob = Problems(N, 5000 + N)
        Js, r = {}, {}
        res["results"][N] = r
        i = 0

        def go(arm, par, ent, tau=None):
            nonlocal i
            key = f"{arm}@{par:g}" if arm != "pg" else f"pg@ent{ent:g}"
            if tau is not None:
                key += f"/tau{tau:g}"
            o = run(arm, N, prob, par, ent, seed=13 * N + i, tau=tau or 1.0)
            i += 1
            Js[key] = (o.pop("J"), o.pop("esc"))
            r[key] = {"J": Js[key][0].mean().item(), "J_se": (Js[key][0].std() / math.sqrt(B)).item(),
                      "esc": Js[key][1].mean().item(), "esc_problems": (Js[key][1] > 0.5).float().mean().item(), **o}
            print(f"N={N:5d} {key:16s} J {r[key]['J']:.4f} +- {r[key]['J_se']:.4f} esc {r[key]['esc']:.3f} "
                  f"(prob>50% {r[key]['esc_problems']:.3f}) step {o['ms_step']:.1f}ms extra {o['ms_extra']:.1f}ms"
                  + (f" c {['%.2g' % v for v in o['c_mean_traj']]}" if "c_mean_traj" in o else "")
                  + f" [{time.time() - t0:.0f}s]", flush=True)

        persist = ARGS.cnorm == "persist"
        saved = ARGS.cnorm
        ARGS.cnorm = "frozen"  # the PG reference is always plain
        for ent in ARGS.ents:
            go("pg", 0.0, ent)
        ARGS.cnorm = saved
        best = max((k for k in r if k.startswith("pg@")), key=lambda k: r[k]["J"])
        ent = float(best.split("ent")[1])
        res["results"][N]["best_ent"] = ent
        for arm in ARGS.arms:
            if arm == "pg":
                continue
            for tau in (ARGS.taus if persist else [None]):
                if arm == "pgp":  # persistence-weighted A alone (no credit): separates the cost weight from c
                    go("pgp", 0.0, ent, tau)
                    continue
                for par in (ARGS.nus if arm == "fts" else ARGS.kappas):
                    go(arm, par, ent, tau)
        for key in [k for k in Js]:
            d = Js[key][0] - Js[best][0]
            de = Js[key][1] - Js[best][1]
            r[key]["dJ_vs_pg"] = [d.mean().item(), (d.std() / math.sqrt(B)).item()]
            r[key]["desc_vs_pg"] = [de.mean().item(), (de.std() / math.sqrt(B)).item()]
            print(f"N={N:5d} {key:16s} vs {best}: dJ {d.mean().item():+.4f} +- {(d.std() / math.sqrt(B)).item():.4f}  "
                  f"desc {de.mean().item():+.3f} +- {(de.std() / math.sqrt(B)).item():.3f}", flush=True)
        print(f"N={N} done in {time.time() - t0:.0f}s", flush=True)
        Path(ARGS.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
