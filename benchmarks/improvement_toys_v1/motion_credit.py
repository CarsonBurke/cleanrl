"""Toy 14: motion credit. Can the learner's own policy-space motion replace action noise as the PG probe?

Derivation (deterministic mean mu_theta, fixed behaviour width sigma, lagged mean mu_lag = mu_{theta_{t-1}}):
  PDL: J(new) - J(old) = E_{s~d_new}[A_old(s, mu_new(s))], so the old critic's delta on new-policy data carries
  <grad_a Q_old, dmu(s)> with dmu = mu - mu_lag. Gaussian PG's lagged score is (a - mu_lag)/sigma^2 = (eps*sigma + dmu)/sigma^2;
  standard PG keeps only the eps part. Motion credit keeps both: per-sample action credit c = delta * d / Nrm, d = a - mu_lag.
  Nrm (replaces sigma^2) = the second moment of the total deviation over the noise, sigma^2 + mean_b |dmu|^2 / A. To first order
  E[c] = (sigma^2 I + dmu dmu^T) grad_a Q / Nrm: a PSD-preconditioned gradient for every sigma, exactly standard PG at dmu = 0,
  and a rank-1 projection onto the motion at sigma = 0 (the lead's predicted collapse for A > 1).
  belief arm (coordinator): sampling sigma = 0, c = delta * dmu / sb^2 with sb learned through the same update by the Gaussian
  log-sigma score at the lagged deviation, delta * (|d|^2/sb^2 - 1) (Fisher 2 per dim): uncertainty in the metric, no noise.
  Caveat: with a learned critic, delta also carries the critic's misfit b(s), credited along dmu (b dmu / Nrm), which is zero-mean
  for the noise term but not for the motion term; *_oracle arms use the lagged policy's exact value to separate method from critic.
Choices: lag = one update (minimal, no knob); critic = forgetting ridge regression on fixed random features (gamma 0.9),
  fitted only through t-1 when the actor uses it, shared by every arm (it is the "old critic"; its own lag is ~5 updates);
  step = natural gradient in the sigma-free mean metric J^T J / B (exact Woodbury, Toy 13), so lr is in action units and arms with
  different sigma move the policy at comparable speed; momentum = policy-space heavy-ball v <- beta v + (1-beta) lr_eff nat,
  beta 0.9 (Toy 10 hb0.9), so beta = 0 and 0.9 at the same lr_eff are drift-matched. All arms start with the same small random
  initial motion (rms 0.01 in action units) so sigma = 0 is not 0/0 at t = 0.
Problems: P1, P3 (Toy 12, 1-D action), P4 (Toy 12 follow-up, 2-D action, s = 0.8) for the multi-dimensional collapse test, and the
  a = 0.99 integrator retention fork (Toy 10 phase 1 reused; phase 2 = streaming AC with a Gaussian probe around the Beta net's mean).
Speed: one process, every arm x sigma x lr x lifetime on the batch dimension, CUDA-graphed steps, no host syncs in the loops;
  selection (sigma* = best standard-PG sigma, lr per arm on tuning lifetimes) is post hoc. Belief width starts at 1 (Toy 12's init).
Final score = deterministic mean policy (noise has no direct final cost). Tuning/test lifetimes split, common random numbers.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import optimizer_escape as oe  # noqa: E402  (disables autograd globally)

DEV = oe.DEV
CK = 10
BETA = 0.9
SB0 = 1.0  # belief width init (unit, as Toy 12's log sigma = 0); learned thereafter, never tuned
POW = lambda ks: [10 ** k for k in ks]


def gen(s):
    return torch.Generator(device=DEV).manual_seed(s)


def erank(ev):
    p = ev.clamp_min(0)
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
    return torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum(-1))


_SIDE = []


def graphs(fns, Z):
    """CUDA-graph each fn (in place on Z) into one shared pool; warm-up mutations are undone from one snapshot."""
    if not _SIDE:
        _SIDE.append(torch.cuda.Stream())
    s, pool = _SIDE[0], torch.cuda.graph_pool_handle()
    snap = {k: v.clone() for k, v in Z.items()}
    out = []
    for fn in fns:
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=s):
            fn()
        out.append(g)
    for k, v in snap.items():
        Z[k].copy_(v)
    del snap
    return out


# ---------------------------------------------------------------- bandit adapters (flat params (M,P), actions (M,n,A))
class Bumps:
    """Gaussian-bump reward; jsm = reward smoothed by an isotropic Gaussian of width sig (sig = 0 gives the reward), gsm = d jsm / d mu."""

    def _terms(self, x, mu, sig):
        var = (sig ** 2).view(-1, *([1] * (mu.dim() - 1)))
        for h, w, c in self.bumps(x, mu):
            q = w * w + var
            yield h * (w / q.sqrt() * torch.exp(-(mu - c) ** 2 / (2 * q))).prod(-1), (mu - c) / q

    def jsm(self, x, mu, sig):
        return sum(t for t, _ in self._terms(x, mu, sig))

    def gsm(self, x, mu, sig):
        return sum(-t[..., None] * u for t, u in self._terms(x, mu, sig))

    def reward(self, x, a):
        return self.jsm(x, a, torch.zeros(a.shape[0], device=DEV))


class Scalar1(Bumps):
    key, A, B, N, Lt, Le, D, ne, rows = "p1", 1, 16, 2000, 128, 512, 1, 1, 140000
    lrs = POW([-3, -2.5, -2, -1.5, -1, -0.5])

    def __init__(self):
        self.b = oe.P1()

    def bumps(self, x, mu):
        return [(h, w, c) for h, c, w in zip(self.b.H, self.b.C, self.b.S)]

    def init(self, L, g):
        return torch.zeros(L, 1, device=DEV)

    def draw(self, L, g=None):
        return None, torch.randn(L, self.B, 1, generator=g, device=DEV)

    def fwd(self, th, x, n=None):
        return th[:, None, :].expand(-1, self.B if n is None else n, -1), None

    def fwd_e(self, th):
        return self.fwd(th, None, 1)[0]

    def xe_(self, M):
        return None

    def nat(self, th, cache, c):
        return c.mean(1)

    def rand_tangent(self, th, g, rms):
        return rms * (torch.randint(0, 2, th.shape, generator=g, device=DEV).float() * 2 - 1)

    def feats(self, x, M):
        return torch.ones(M, self.B, 1, device=DEV)

    def jdet(self, th):
        return self.reward(None, self.fwd_e(th))[:, 0]

    def outcome(self, th):
        return dict(esc=((th[:, 0] - 2.5).abs() < 0.3).float())

    def project(self, th):
        th.clamp_(-10, 10)


class MLP(Bumps):
    """d-H-H-A tanh MLP mean (Toy 12 P3/P4 init); sigma-free natural gradient by exact Woodbury on the batch."""
    Lt, Le, D, ne = 64, 192, 32, 32
    lrs = POW([-3, -2.5, -2, -1.5, -1, -0.5])

    def __init__(self, prob, A, key, rows):
        self.b, self.A, self.key, self.rows = prob, A, key, rows
        d, H = prob.d, prob.Hd
        self.B, self.N = prob.B, prob.N
        self.shapes = [(H, d), (H,), (H, H), (H,), (A, H), (A,)]
        self.sizes = [math.prod(s) for s in self.shapes]
        g = gen(5)
        self.Wc, self.bc = torch.randn(d, 31, generator=g, device=DEV), torch.randn(31, generator=g, device=DEV)
        self.xe = prob.xe

    def bumps(self, x, mu):
        if self.A == 2:
            return self.b.bumps(x)
        return [(h, w, c[..., None]) for h, w, c in zip(self.b.Hh, self.b.S, self.b.peaks(x))]

    def init(self, L, g):
        return torch.cat([p.flatten(1) for p in self.b.init(L, g)[:6]], 1)

    def draw(self, L, g=None):
        return (torch.randn(L, self.B, self.b.d, generator=g, device=DEV),
                torch.randn(L, self.B, self.A, generator=g, device=DEV))

    def unflat(self, th):
        out, i = [], 0
        for s, n in zip(self.shapes, self.sizes):
            out.append(th[:, i:i + n].view(th.shape[0], *s))
            i += n
        return out

    def fwd(self, th, x, n=None):
        W1, b1, W2, b2, W3, b3 = self.unflat(th)
        h1 = torch.tanh(torch.baddbmm(b1.unsqueeze(1), x, W1.transpose(1, 2)))
        h2 = torch.tanh(torch.baddbmm(b2.unsqueeze(1), h1, W2.transpose(1, 2)))
        return torch.baddbmm(b3.unsqueeze(1), h2, W3.transpose(1, 2)), (x, h1, h2)

    def xe_(self, M, n=None):
        return self.xe[:n or self.ne].expand(M, -1, -1)

    def fwd_e(self, th, n=None):
        return self.fwd(th, self.xe_(th.shape[0], n))[0]

    def vjp(self, th, cache, c):
        x, h1, h2 = cache
        _, _, W2, _, W3, _ = self.unflat(th)
        d2 = torch.einsum("mba,mah->mbh", c, W3) * (1 - h2 ** 2)
        d1 = (d2 @ W2) * (1 - h1 ** 2)
        parts = [torch.einsum("mbh,mbd->mhd", d1, x), d1.sum(1), torch.einsum("mbh,mbj->mhj", d2, h1), d2.sum(1),
                 torch.einsum("mba,mbh->mah", c, h2), c.sum(1)]
        return torch.cat([p.flatten(1) for p in parts], 1)

    def nat(self, th, cache, c):
        x, h1, h2 = cache
        _, _, W2, _, W3, _ = self.unflat(th)
        M, B, A = c.shape
        D2 = W3.unsqueeze(1) * (1 - h2 ** 2).unsqueeze(2)  # (M,B,A,H): d mu_bk / d pre2
        D1 = torch.einsum("mbai,mij->mbaj", D2, W2) * (1 - h1 ** 2).unsqueeze(2)
        gram = lambda z: z @ z.transpose(1, 2)
        ex = lambda Gm: Gm.repeat_interleave(A, 1).repeat_interleave(A, 2)
        IA = torch.eye(A, device=DEV).repeat(B, B)
        K = IA * (ex(gram(h2)) + 1) + gram(D2.reshape(M, B * A, -1)) * (ex(gram(h1)) + 1) \
            + gram(D1.reshape(M, B * A, -1)) * (ex(gram(x)) + 1)
        lam = 1e-3 * K.diagonal(dim1=1, dim2=2).mean(-1) / B
        Am = K / B + lam[:, None, None] * torch.eye(B * A, device=DEV)
        Lc, _ = torch.linalg.cholesky_ex(Am)
        z = torch.cholesky_solve(c.reshape(M, B * A, 1), Lc)
        return self.vjp(th, cache, z.view(M, B, A)) / B

    def rand_tangent(self, th, g, rms):
        u = 1e-4 * torch.randn(th.shape, generator=g, device=DEV)
        m = (self.fwd_e(th + u) - self.fwd_e(th)).pow(2).mean((1, 2)).sqrt()
        return u * (rms / m.clamp_min(1e-12))[:, None]

    def feats(self, x, M):
        return torch.cat([torch.ones(*x.shape[:2], 1, device=DEV), torch.tanh(x @ self.Wc + self.bc)], -1)

    def jdet(self, th):
        x = self.xe_(th.shape[0], 128)
        return self.reward(x, self.fwd(th, x)[0]).mean(1)

    def outcome(self, th):
        if self.A == 1:
            return dict(esc=(self.jdet(th) > 1.5).float())
        x = self.xe_(th.shape[0], 128)
        m = self.fwd(th, x)[0]
        dist = torch.stack([(m - c).pow(2).sum(-1) for _, _, c in self.b.bumps(x)], -1)
        bas = torch.nn.functional.one_hot(dist.argmin(-1), 3).float().mean(1)
        return dict(esc=(bas[:, 1:].sum(-1) > 0.5).float(), F1=bas[:, 1], F2=bas[:, 2])

    def project(self, th):
        pass


def critic_update(Ac, bc, w, Phi, r, gamma=0.9, lam=1.0):
    Ac.mul_(gamma).add_(Phi.transpose(1, 2) @ Phi)
    bc.mul_(gamma).add_((Phi.transpose(1, 2) @ r[..., None])[..., 0])
    Lc, _ = torch.linalg.cholesky_ex(Ac + lam * torch.eye(Ac.shape[-1], device=DEV))
    w.copy_(torch.cholesky_solve(bc[..., None], Lc)[..., 0])


# ---------------------------------------------------------------- arms: every type x sigma x lr in one batch
def arm_grid(sig_pos, lrs, oracle):
    S0 = sig_pos + [0.0]
    types = [("a_std", "std", 0.0, sig_pos), ("b_hb", "std", BETA, sig_pos), ("c_mot", "motion", BETA, S0),
             ("c0_mot", "motion", 0.0, S0), ("belief", "belief", BETA, [SB0])]
    if oracle:
        types += [("c_mot_orc", "motion", BETA, S0), ("belief_orc", "belief", BETA, [SB0])]
    return [dict(type=n, kind=k, beta=b, sigma=s, lr=lr, oracle=n.endswith("_orc")) for n, k, b, ss in types for s in ss for lr in lrs]


# ---------------------------------------------------------------- bandit runner (CUDA-graphed step, no host syncs in the loop)
def run_bandit(P, cfgs, seed):
    L = P.Lt + P.Le
    G, N, A = len(cfgs), P.N, P.A
    M = G * L
    col = lambda k: torch.tensor([float(c[k]) for c in cfgs], device=DEV).repeat_interleave(L)
    kind = [c["kind"] for c in cfgs]
    is_mot = torch.tensor([k in ("motion", "belief") for k in kind], device=DEV).repeat_interleave(L)
    is_bel = torch.tensor([k == "belief" for k in kind], device=DEV).repeat_interleave(L)
    is_orc = col("oracle").bool()
    any_orc = bool(is_orc.any())
    beta = col("beta")
    sig = torch.where(is_bel, torch.zeros(M, device=DEV), col("sigma"))  # belief arms sample nothing
    lr = col("lr") * (1 - beta)
    s3 = sig[:, None, None]
    th = P.init(L, gen(seed * 1000 + 7)).repeat(G, 1).contiguous()
    u0 = P.rand_tangent(th[:L], gen(seed * 1000 + 17), 0.01).repeat(G, 1)
    z = lambda: torch.zeros(M, device=DEV)
    Z = dict(th=th, thp=th - u0, v=torch.zeros_like(th), lsb=torch.where(is_bel, torch.log(col("sigma")), z()), vls=z(),
             Ac=torch.zeros(M, P.D, P.D, device=DEV), bc=torch.zeros(M, P.D, device=DEV), w=torch.zeros(M, P.D, device=DEV),
             hit=torch.zeros(M, dtype=torch.bool, device=DEV))
    for k in ("path", "mf_n", "mf_d", "cos_e", "cos_l", "erA_e", "erA_l", "cap_l", "al_l", "sb_l"):
        Z[k] = z()
    nf = 16 * A
    if P.key != "p1":
        Z["Ce"], Z["Cl"] = torch.zeros(M, nf, nf, device=DEV), torch.zeros(M, nf, nf, device=DEV)
    de0 = P.fwd_e(Z["th"]) - P.fwd_e(Z["thp"])  # the initial motion, on eval contexts
    gw = gen(seed * 1000 + 19)  # old critic warm-up: 10 batches at theta_0, no learner updates
    for _ in range(10):
        x, eps = P.draw(L, gw)
        x = None if x is None else x.repeat(G, 1, 1)
        a = P.fwd(Z["th"], x)[0] + s3 * eps.repeat(G, 1, 1)
        critic_update(Z["Ac"], Z["bc"], Z["w"], P.feats(x, M), P.reward(x, a))

    def body(diag):
        x, eps = P.draw(L)
        x = None if x is None else x.repeat(G, 1, 1)
        eps = eps.repeat(G, 1, 1)
        th = Z["th"]
        mu, cache = P.fwd(th, x)
        mul = P.fwd(Z["thp"], x)[0]
        dmu = mu - mul
        a = mu + s3 * eps
        r = P.reward(x, a)
        Phi = P.feats(x, M)
        delta = r - (Phi @ Z["w"][..., None])[..., 0]
        if any_orc:  # exact old critic: the lagged policy's true value at each context
            delta = torch.where(is_orc[:, None], r - P.jsm(x, mul, sig), delta)
        d = dmu + s3 * eps
        Nrm = sig ** 2 + dmu.pow(2).mean((1, 2))  # E_eps |d|^2 / A: exactly sigma^2 (standard PG) at dmu = 0
        sb2 = torch.exp(2 * Z["lsb"])
        c_std = delta[..., None] * eps / s3.clamp_min(1e-30)
        c_mot = delta[..., None] * d / torch.where(is_bel, sb2, Nrm).clamp_min(1e-30)[:, None, None]
        c = torch.where(is_mot[:, None, None], c_mot, c_std)
        nat = P.nat(th, cache, c)
        Z["v"].mul_(beta[:, None]).add_(lr[:, None] * nat)
        Z["thp"].copy_(th)
        Z["th"].add_(Z["v"])
        P.project(Z["th"])
        # belief width: Gaussian log-sigma score at the lagged deviation, natural gradient (Fisher 2 per dim), same momentum
        gls = (delta * (d.pow(2).sum(-1) / sb2[:, None] - A)).mean(1) / (2 * A)
        Z["vls"].mul_(beta).add_(lr * gls)
        ln = (Z["lsb"] + Z["vls"]).clamp(-12, 2)
        Z["vls"].copy_(torch.where(ln != Z["lsb"] + Z["vls"], torch.zeros_like(ln), Z["vls"]))
        Z["lsb"].copy_(torch.where(is_bel, ln, Z["lsb"]))
        critic_update(Z["Ac"], Z["bc"], Z["w"], Phi, r)
        Z["hit"].logical_or_((r > 1.2).any(1))
        m2 = dmu.pow(2).mean((1, 2))
        Z["path"].add_(m2.sqrt())
        Z["mf_n"].add_(m2)
        Z["mf_d"].add_(Nrm)
        if diag:
            ew = "e" if diag == 1 else "l"
            gA = P.gsm(x, mu, sig)
            cs = (c * gA).flatten(1).sum(1) / (c.flatten(1).norm(dim=1) * gA.flatten(1).norm(dim=1)).clamp_min(1e-30)
            Z["cos_" + ew].add_(torch.nan_to_num(cs))
            me = P.fwd_e(Z["th"])
            de = me - P.fwd_e(Z["thp"])
            if A == 2:
                M2 = torch.einsum("mna,mnb->mab", de, de) / de.shape[1]
                tr_, det = M2[:, 0, 0] + M2[:, 1, 1], M2[:, 0, 0] * M2[:, 1, 1] - M2[:, 0, 1] ** 2
                disc = (tr_ ** 2 / 4 - det).clamp_min(0).sqrt()
                Z["erA_" + ew].add_(torch.nan_to_num(erank(torch.stack([tr_ / 2 + disc, tr_ / 2 - disc], -1)), nan=1.0))
            if ew == "l":
                Z["sb_l"].add_(torch.exp(Z["lsb"]))
                if A == 2:
                    gE = P.gsm(P.xe_(M), me, sig)
                    num = (gE * de).sum(-1).pow(2).sum(1)
                    den = (gE.pow(2).sum(-1) * de.pow(2).sum(-1)).sum(1)
                    Z["cap_l"].add_(torch.nan_to_num(num / den.clamp_min(1e-30)))
                    cos0 = (de * de0).sum(-1).abs() / (de.norm(dim=-1) * de0.norm(dim=-1)).clamp_min(1e-30)
                    Z["al_l"].add_(torch.nan_to_num(cos0.mean(1)))
            if P.key != "p1":
                uf = de[:, :16].flatten(1)
                uf = torch.nan_to_num(uf / uf.norm(dim=1, keepdim=True).clamp_min(1e-30))
                Z["C" + ew].add_(uf[:, :, None] * uf[:, None, :])

    gs = graphs([lambda d_=d_: body(d_) for d_ in (0, 1, 2)], Z)
    torch.manual_seed(seed * 1000 + 11)  # identical draw stream for every chunk (CRN)
    early, late = N // 5, N // 2
    ne = nl = 0
    for t in range(N):
        dg = 0 if t % CK else (1 if t < early else 2 if t >= late else 0)
        ne, nl = ne + (dg == 1), nl + (dg == 2)
        gs[dg].replay()
    th = Z["th"]
    dead = ~torch.isfinite(th).all(1)
    thc = torch.nan_to_num(th, nan=0.0)
    out = dict(J=torch.nan_to_num(P.jdet(thc)) * (~dead).float(), dead=dead.float(), hit=Z["hit"].float(), path=Z["path"],
               mf=Z["mf_n"] / Z["mf_d"].clamp_min(1e-30), ccos_e=Z["cos_e"] / ne, ccos_l=Z["cos_l"] / nl, sb_l=Z["sb_l"] / nl)
    out.update(P.outcome(thc))
    out["esc"] = out["esc"] * (~dead).float()
    if A == 2:
        out.update(erA_e=Z["erA_e"] / ne, erA_l=Z["erA_l"] / nl, cap_l=Z["cap_l"] / nl, align0_l=Z["al_l"] / nl)
    if P.key != "p1":
        out["erF_e"] = erank(torch.linalg.eigvalsh(torch.nan_to_num(Z["Ce"])))
        out["erF_l"] = erank(torch.linalg.eigvalsh(torch.nan_to_num(Z["Cl"])))
    res = {k: v.float().view(G, L).cpu() for k, v in out.items()}
    del Z, gs
    torch.cuda.empty_cache()
    return [{k: v[j] for k, v in res.items()} for j in range(G)]


# ---------------------------------------------------------------- selection and reporting (shared by bandits and integrator)
def se(x):
    return float(x.mean()), float(x.std() / math.sqrt(len(x)))


def summarize_arm(rows, cfgs, tr, te, ref_rows=None):
    """Best lr on tuning lifetimes; test-lifetime stats. ref_rows: (a) at sigma*, reported at the lr whose tuning-lifetime median path
    length is closest to this arm's (matched policy-space step)."""
    i = max(range(len(rows)), key=lambda k: float(rows[k]["J"][tr].mean()))
    R = rows[i]
    o = dict(cfg={k: cfgs[i][k] for k in ("type", "kind", "sigma", "beta", "lr")},
             lr_curve=[dict(lr=cfgs[k]["lr"], J=float(rows[k]["J"][te].mean()), esc=float(rows[k]["esc"][te].mean()))
                       for k in range(len(rows))])
    for k, v in R.items():
        if k in ("J", "esc", "keep", "F1", "F2"):
            o[k] = se(v[te])
        elif k in ("dead", "hit"):
            o[k] = float(v[te].mean())
        else:
            o[k] = float(torch.nan_to_num(v[te]).median())
    if ref_rows is not None:
        p = float(torch.nan_to_num(R["path"][tr]).median())
        lp = lambda k: abs(math.log(max(float(torch.nan_to_num(ref_rows[k]["path"][tr]).median()), 1e-12) / max(p, 1e-12)))
        j = min(range(len(ref_rows)), key=lp)
        o["a_at_path"] = dict(J=se(ref_rows[j]["J"][te]), esc=se(ref_rows[j]["esc"][te]),
                              path=float(ref_rows[j]["path"][te].median()))
    return o


def report(cfgs, rows, tr, te, sig_pos, oracle):
    grp = {}
    for c, r in zip(cfgs, rows):
        grp.setdefault((c["type"], c["sigma"]), []).append((c, r))
    best = {s: max(float(r["J"][tr].mean()) for _, r in grp[("a_std", s)]) for s in sig_pos}
    sstar = max(best, key=lambda s: (best[s], s))
    near = lambda s: min(sig_pos, key=lambda q: abs(math.log(q / s)))
    s3, s10 = near(sstar / math.sqrt(10)), near(sstar / 10)
    want = [("a_std", sstar), ("a_std_s/10", ("a_std", s10)), ("b_hb", sstar), ("b_hb_s/10", ("b_hb", s10)),
            ("c_mot_s1", ("c_mot", sstar)), ("c_mot_s/3", ("c_mot", s3)), ("c_mot_s/10", ("c_mot", s10)), ("c_mot_s0", ("c_mot", 0.0)),
            ("c0_mot_s1", ("c0_mot", sstar)), ("c0_mot_s0", ("c0_mot", 0.0)), ("belief_s0", ("belief", SB0))]
    if oracle:
        want += [("c_mot_orc_s/10", ("c_mot_orc", s10)), ("c_mot_orc_s0", ("c_mot_orc", 0.0)), ("belief_orc_s0", ("belief_orc", SB0))]
    ref = [r for _, r in grp[("a_std", sstar)]]
    out = {}
    for name, key in want:
        key = key if isinstance(key, tuple) else (name, key)
        cs, rs = zip(*grp[key])
        out[name] = summarize_arm(list(rs), list(cs), tr, te, ref_rows=None if name == "a_std" else ref)
    return dict(sigma_star=sstar, best_J_tune_per_sigma={f"{s:.3g}": v for s, v in best.items()}, arms=out)


def bandit_study(P, seed):
    t0 = time.time()
    sig_pos = POW([-k / 2 for k in range(6)])  # 1 .. 0.00316
    cfgs = arm_grid(sig_pos, P.lrs, oracle=True)
    L = P.Lt + P.Le
    per = max(1, P.rows // L)
    rows = []
    for i in range(0, len(cfgs), per):
        rows += run_bandit(P, cfgs[i:i + per], seed)
    tr, te = slice(0, P.Lt), slice(P.Lt, L)
    res = report(cfgs, rows, tr, te, sig_pos, oracle=True)
    res["wall_s"] = time.time() - t0
    res["rows"] = len(cfgs) * L
    print(f"[{P.key}] {len(cfgs)} configs x {L} lifetimes in {res['wall_s']:.1f}s", flush=True)
    return res


# ---------------------------------------------------------------- integrator (Toy 10 phase 1 reused, phase 2 = Gaussian probe AC)
def integrator_study(seed, lifetimes):
    sys.argv = [sys.argv[0], "--stage", "retention", "--a", "0.99", "--lifetimes", str(lifetimes), "--seed", str(seed), "--episodes", "120"]
    import integrator_commitment as ic
    torch.set_grad_enabled(False)
    A_, T = 0.99, ic.T
    ARGS = ic.ARGS
    torch.manual_seed(seed)
    # ---- phase 1, verbatim from ic.retention_main: held Fisher-shaped parameter perturbation until the first far visit
    S, meta = ic.make_state([dict(arm="fixed100", a=A_, ent=ARGS.ent, kappa=ARGS.kappas[0], k=100, hf=ARGS.hf)])
    meta.update(NK=0, KG0=meta["NP"])
    Lc = meta["L"]
    ic.refresh_sigma(S, False)
    snap0 = {k: v.clone() for k, v in S.items()}
    run = ic.capture(lambda: ic.step(S, meta))
    for k, v in snap0.items():
        S[k].copy_(v)
    del snap0
    keys = ("theta", "phi", "theta_m", "theta_v", "phi_m", "phi_v")
    fork = {k: torch.zeros_like(S[k]) for k in keys}
    fork_k = torch.zeros(Lc, device=DEV)
    forked = torch.zeros(Lc, dtype=torch.bool, device=DEV)
    t0 = time.time()
    for it in range(ARGS.episodes * T):
        S["slot"].fill_(it if it < ic.BUF else ic.RANK + (it - ic.BUF) % ic.RANK)
        run()
        if (it + 1) >= ic.BUF and (it + 1 - ic.BUF) % ic.RANK == 0:
            ic.refresh_sigma(S, shrink=True)
        elif (it + 1) % ic.RANK == 0:
            ic.refresh_sigma(S, shrink=False)
        if (it + 1) % T == 0:
            ic.refresh_rho(S, 0)
            new = S["visited_far"] & ~forked
            if new.any():
                for k in keys:
                    fork[k][new] = S[k][new]
                fork_k[new] = it + 1
                forked |= new
            if forked.all():
                break
    del run, S
    torch.cuda.empty_cache()
    idx = forked.nonzero()[:, 0]
    Lf = len(idx)
    F = {k: v[idx] for k, v in fork.items()}
    fk = fork_k[idx]
    J0, x0 = ic.deterministic_eval(F["theta"], torch.full((Lf,), A_, device=DEV))
    print(f"[int] phase 1: {Lf}/{Lc} forked ({time.time() - t0:.0f}s); fork J {J0.mean():.1f}, far {float((x0 > ic.X_VALLEY).float().mean()):.3f}",
          flush=True)
    # the learner's real last motion at the fork (Adam step) seeds the one-update lag
    step0 = ARGS.lr_actor * (F["theta_m"] / (1 - 0.9 ** fk[:, None])) / ((F["theta_v"] / (1 - 0.999 ** fk[:, None])).sqrt() + 1e-8)
    tr = torch.arange(Lf) % 2 == 0
    te = ~tr
    sig_pos = POW([-k / 2 for k in range(5)])  # 1 .. 0.01
    lr_grid = POW([-6.5 + 0.5 * k for k in range(9)])

    def phase2(cfgs):
        nC = len(cfgs)
        L2 = nC * Lf
        colv = lambda k: torch.tensor([float(c[k]) for c in cfgs], device=DEV).repeat_interleave(Lf)
        kind = [c["kind"] for c in cfgs]
        mot = torch.tensor([k in ("motion", "belief") for k in kind], device=DEV).repeat_interleave(Lf)
        bel = torch.tensor([k == "belief" for k in kind], device=DEV).repeat_interleave(Lf)
        sig = torch.where(bel, torch.zeros(L2, device=DEV), colv("sigma"))
        rep = lambda v: v.repeat(nC, *([1] * (v.dim() - 1))).contiguous()
        th = rep(F["theta"])
        pA = th.shape[1]
        Z = dict(th=th, thp=th - rep(step0), v=torch.zeros_like(th), G=torch.zeros_like(th), e=torch.zeros_like(th),
                 phi=rep(F["phi"]), phi_m=rep(F["phi_m"]), phi_v=rep(F["phi_v"]), ev=torch.zeros(L2, ic.CRITIC.p, device=DEV),
                 kad=rep(fk), kG=torch.zeros((), device=DEV), x=torch.zeros(L2, device=DEV), t=torch.zeros((), device=DEV),
                 Nm=torch.zeros(L2, device=DEV), sig=sig, beta=colv("beta"), lr=colv("lr") * (1 - colv("beta")),
                 mot=mot, bel=bel, lsb=torch.where(bel, torch.log(colv("sigma").clamp_min(1e-6)), torch.zeros(L2, device=DEV)),
                 els=torch.zeros(L2, device=DEV), vls=torch.zeros(L2, device=DEV),
                 mf_n=torch.zeros(L2, device=DEV), mf_d=torch.zeros(L2, device=DEV), path=torch.zeros(L2, device=DEV),
                 avec=torch.full((L2,), A_, device=DEV))

        def stp():
            t, x = Z["t"], Z["x"]
            X = torch.stack([x, (2 * t / T - 1).expand(L2)], -1)[:, None]
            o, cache = ic.ACTOR.forward(Z["th"], X)
            al, be = ic.head(o[:, 0])
            mu = 2 * al / (al + be) - 1
            s = al + be
            gmu = torch.stack([2 * be / s ** 2 * torch.sigmoid(o[:, 0, 0]), -2 * al / s ** 2 * torch.sigmoid(o[:, 0, 1])], -1)
            al2, be2 = ic.head(ic.ACTOR.forward(Z["thp"], X)[0][:, 0])
            mul = 2 * al2 / (al2 + be2) - 1
            eps = torch.randn(Lf, device=DEV).repeat(nC)
            a = mu + Z["sig"] * eps
            x2 = Z["avec"] * x + (1 - Z["avec"]) * a.clamp(-1, 1)
            r = ic.f_reward(x2) + ARGS.noise * torch.randn(Lf, device=DEV).repeat(nC)
            ov, cv = ic.CRITIC.forward(Z["phi"], X)
            V = (T - t) * ov[:, 0, 0]
            X2 = torch.stack([x2, (2 * (t + 1) / T - 1).expand(L2)], -1)[:, None]
            V2 = (T - t - 1) * ic.CRITIC.forward(Z["phi"], X2)[0][:, 0, 0]
            delta = r + V2 - V
            gV = ic.CRITIC.backward(cv, torch.full((L2, 1, 1), 1.0, device=DEV) * (T - t))[:, 0]
            Z["ev"].mul_(ARGS.lam).add_(gV)
            d = a - mul
            Z["kG"].add_(1)
            Z["Nm"].mul_(1 - 1 / T).add_((mu - mul) ** 2 / T)
            Nh = Z["sig"] ** 2 + Z["Nm"] / (1 - (1 - 1 / T) ** Z["kG"])
            sb2 = torch.exp(2 * Z["lsb"])
            c = torch.where(Z["mot"], d / torch.where(Z["bel"], sb2, Nh).clamp_min(1e-30), eps / Z["sig"].clamp_min(1e-30))
            Jm = ic.ACTOR.backward(cache, gmu[:, None, :])[:, 0]
            Z["e"].mul_(ARGS.lam).add_(Jm * c[:, None])
            Z["els"].mul_(ARGS.lam).add_(d * d / sb2 - 1)
            Z["G"].mul_(0.999).add_(0.001 * Jm * Jm)
            Gh = Z["G"] / (1 - 0.999 ** Z["kG"])
            step = delta[:, None] * Z["e"] / (pA * (Gh + 1e-3 * Gh.mean(-1, keepdim=True)))
            Z["v"].mul_(Z["beta"][:, None]).add_(Z["lr"][:, None] * step)
            Z["thp"].copy_(Z["th"])
            Z["th"].add_(Z["v"])
            # belief width: log-sigma score trace, natural gradient (Fisher 2), same momentum
            Z["vls"].mul_(Z["beta"]).add_(Z["lr"] * delta * Z["els"] / 2)
            ln = (Z["lsb"] + Z["vls"]).clamp(-12, 2)
            Z["vls"].copy_(torch.where(ln != Z["lsb"] + Z["vls"], torch.zeros_like(ln), Z["vls"]))
            Z["lsb"].copy_(torch.where(Z["bel"], ln, Z["lsb"]))
            # critic: TD(lambda) + Adam, as Toy 10
            Z["kad"].add_(1)
            g_ = delta[:, None] * Z["ev"]
            Z["phi_m"].mul_(0.9).add_(0.1 * g_)
            Z["phi_v"].mul_(0.999).add_(0.001 * g_ * g_)
            k_ = Z["kad"][:, None]
            Z["phi"].add_(ARGS.lr_critic * (Z["phi_m"] / (1 - 0.9 ** k_)) / ((Z["phi_v"] / (1 - 0.999 ** k_)).sqrt() + 1e-8))
            dm = mu - mul
            Z["mf_n"].add_(dm * dm)
            Z["mf_d"].add_(d * d)
            Z["path"].add_(dm.abs())
            done = t >= T - 1
            Z["x"].copy_(torch.where(done, torch.zeros_like(x2), x2))
            keep = (~done).float()
            Z["e"].mul_(keep)
            Z["els"].mul_(keep)
            Z["ev"].mul_(keep)
            Z["t"].copy_(torch.where(done, torch.zeros_like(t), t + 1))

        g2 = graphs([stp], Z)[0]
        run2 = g2.replay
        gx, gt = torch.meshgrid(torch.tensor([0.0, 0.2, 0.4, 0.6], device=DEV), torch.tensor([-0.75, -0.25, 0.25, 0.75], device=DEV), indexing="ij")
        Xr = torch.stack([gx.flatten(), gt.flatten()], -1)[None].expand(L2, -1, -1)
        mref = lambda th_: (lambda ab: 2 * ab[0] / (ab[0] + ab[1]) - 1)(ic.head(ic.ACTOR.forward(th_, Xr)[0]))
        torch.manual_seed(seed + 101)  # common random numbers across every phase-2 call (graph RNG reads the global state)
        prev = mref(Z["th"])
        lastd = torch.zeros_like(prev)
        C = torch.zeros(L2, 16, 16, device=DEV)
        epc, eps_n = torch.zeros(L2, device=DEV), 0
        for ep in range(ARGS.post_episodes):
            for _ in range(T):
                run2()
            cur = mref(Z["th"])
            dd = cur - prev
            u = torch.nan_to_num(dd / dd.norm(dim=1, keepdim=True).clamp_min(1e-30))
            C += u[:, :, None] * u[:, None, :]
            if ep > 0:
                epc += (u * lastd).sum(1)
                eps_n += 1
            lastd, prev = u, cur
        J, xT = ic.deterministic_eval(Z["th"], Z["avec"])
        dead = ~torch.isfinite(Z["th"]).all(1)
        J = torch.nan_to_num(J, nan=0.0)
        keepf = ((xT > ic.X_VALLEY) & ~dead).float()
        o = dict(J=J, esc=keepf, keep=keepf, dead=dead.float(), path=Z["path"] / (ARGS.post_episodes * T),
                 mf=Z["mf_n"] / Z["mf_d"].clamp_min(1e-30), erF=erank(torch.linalg.eigvalsh(torch.nan_to_num(C))),
                 ep_cos=epc / max(eps_n, 1), sb=torch.exp(Z["lsb"]))
        return {k: v.float().view(nC, Lf).cpu() for k, v in o.items()}

    cfgs = arm_grid(sig_pos, lr_grid, oracle=False)
    rows = []
    for i in range(0, len(cfgs), 70):
        r = phase2(cfgs[i:i + 70])
        rows += [{k: v[j] for k, v in r.items()} for j in range(len(cfgs[i:i + 70]))]
        torch.cuda.empty_cache()
    res = report(cfgs, rows, tr, te, sig_pos, oracle=False)
    res.update(forks=Lf, fork_J=float(J0.mean()), wall_s=time.time() - t0, rows=len(cfgs) * Lf)
    print(f"[int] {len(cfgs)} configs x {Lf} forks in {res['wall_s']:.1f}s (phase 1 included)", flush=True)
    return res


def fmt(o):
    return f"{o[0]:.3f}+-{o[1]:.3f}"


def table(key, res):
    print(f"\n== {key}: sigma* = {res['sigma_star']:.3g}  wall {res['wall_s']:.1f}s  best J(tune) per sigma {res['best_J_tune_per_sigma']}")
    for n, o in res["arms"].items():
        cfg = o["cfg"]
        diag = " ".join(f"{k}={o[k]:.3g}" for k in ("path", "mf", "ccos_e", "ccos_l", "erA_e", "erA_l", "cap_l", "align0_l",
                                                      "erF_e", "erF_l", "erF", "ep_cos", "sb_l", "sb", "hit", "dead") if k in o)
        extra = f" F1={fmt(o['F1'])} F2={fmt(o['F2'])}" if "F1" in o else ""
        ap = o.get("a_at_path")
        ap = f" | a@path J={fmt(ap['J'])} esc={fmt(ap['esc'])}" if ap else ""
        print(f"  {n:15s} s={cfg['sigma']:.3g} b={cfg['beta']} lr={cfg['lr']:.2g}  J={fmt(o['J'])} esc={fmt(o['esc'])}{extra}  {diag}{ap}",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", default="p1,p3,p4,int")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lifetimes", type=int, default=192, help="integrator phase-1 lifetimes")
    ap.add_argument("--out", default=str(HERE / "results/motion_credit.json"))
    args = ap.parse_args()
    t0 = time.time()
    torch.backends.cuda.preferred_linalg_library("cusolver")  # MAGMA's batched solve allocates during graph capture
    res = {}
    for key in args.problems.split(","):
        if key == "int":
            res[key] = integrator_study(args.seed, args.lifetimes)
        else:
            P = {"p1": Scalar1, "p3": lambda: MLP(oe.P3(), 1, "p3", 20000), "p4": lambda: MLP(oe.P4(0.8), 2, "p4", 10000)}[key]()
            res[key] = bandit_study(P, args.seed)
        table(key, res[key])
    res["wall_total_s"] = time.time() - t0
    print(f"\nTOTAL wall {res['wall_total_s']:.1f}s, peak VRAM alloc {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
