"""Toy 12: do optimizer dynamics escape policy-gradient traps, or only information does?

Three bandits, each with a deceptive local optimum and a known global one:
  P1  1-D Gaussian policy (mu, log sigma), reward = broad near bump (h=1 at 0) + narrow far bump (h=2 at 2.5).
  P2  10-arm softmax, best arm (r=1) starts at logit -4, decoy (r=0.8) and the rest at logit 0, reward noise 0.3.
  P3  contextual P1: a 4->32->32->1 tanh MLP mean, global log sigma, far-bump side set by sign(x1).
Each arm is an optimizer x gradient-source pair. The sources are:
  pg      on-policy score function, using the policy's own samples
  exact   analytic gradient of the same smoothed J (the supervised twin, where the data is not the policy's)
  exactN  exact + fixed isotropic noise matched to the PG noise at init (SL minibatch noise, not annealed)
  info    a critic or memory that keeps information about alternatives:
          P1: ddpg (pathwise through an RBF ridge Q on all past samples), sil (self-imitation on a top-K archive)
          P2: allq (all-action PG on a tabular Q memory), sil (cross-entropy toward softmax(Q/alpha))
          P3: sil. The *_batch variants have the same operator but no memory.
Lookahead arms (PG only): nestbeh acts and differentiates at theta + beta*v (behavior = extrapolated self);
nestis behaves at theta and estimates the lookahead gradient by importance weighting; hb is heavy-ball at theta.
Protocol: every hyperparameter grid point runs on the same tuning lifetimes (seed A) and held-out lifetimes
(seed B) with common random numbers. Hyperparameters are picked by tuning mean final J. Test lifetimes report the result.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

DEV = torch.device("cuda")
HERE = Path(__file__).resolve().parent
torch.set_grad_enabled(False)
LOG2PIE = 0.5 * math.log(2 * math.pi * math.e)


def ns_orth(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7)
    tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.transpose(-2, -1)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        X = a * X + (b * A + c * A @ A) @ X
    return X.transpose(-2, -1) if tr else X


def bc(x, p):
    return x.view(-1, *([1] * (p.dim() - 1))) if torch.is_tensor(x) else x


class Opt:
    """Ascent optimizers with per-row hyperparameters over params with a leading lifetime dim."""

    def __init__(self, kind, lr, beta=None, T=None, adam_lr=None):
        self.kind, self.lr, self.beta, self.T, self.adam_lr = kind, lr, beta, T, adam_lr
        self.t, self.st = 0, {}

    def adam(self, i, g, lr):
        s = self.st.setdefault(("adam", i), {})
        if not s:
            s["m"], s["v"] = torch.zeros_like(g), torch.zeros_like(g)
        s["m"].mul_(0.9).add_(g, alpha=0.1)
        s["v"].mul_(0.999).addcmul_(g, g, value=0.001)
        mh, vh = s["m"] / (1 - 0.9 ** self.t), s["v"] / (1 - 0.999 ** self.t)
        return bc(lr, g) * mh / (vh.sqrt() + 1e-8)

    def step(self, params, grads, aux):
        self.t += 1
        tot = 0.0
        for i, (p, g) in enumerate(zip(params, grads)):
            k, lr = self.kind, bc(self.lr, p)
            if k in ("sgd", "ng"):
                d = lr * g
            elif k in ("hb", "nest"):
                beta = bc(self.beta, p)
                s = self.st.setdefault(i, {})
                s["v"] = g.clone() if "v" not in s else s["v"] * beta + g
                d = lr * (s["v"] if k == "hb" else g + beta * s["v"])
            elif k == "adam":
                d = self.adam(i, g, self.lr)
            elif k == "sign":
                d = lr * torch.sign(g)
            elif k == "lion":
                s = self.st.setdefault(i, {"m": torch.zeros_like(g)})
                d = lr * torch.sign(0.9 * s["m"] + 0.1 * g)
                s["m"].mul_(0.99).add_(g, alpha=0.01)
            elif k == "langevin":
                T = bc(self.T, p)
                d = lr * g + (2 * lr * T).sqrt() * torch.randn(p.shape, generator=aux, device=DEV)
            elif k == "muon":
                if p.dim() == 3:
                    s = self.st.setdefault(i, {"m": torch.zeros_like(g)})
                    s["m"].mul_(0.95).add_(g)
                    d = lr * ns_orth(g + 0.95 * s["m"]) * math.sqrt(max(1.0, p.size(1) / p.size(2)))
                else:
                    d = self.adam(i, g, self.adam_lr)
            else:
                raise ValueError(k)
            p.add_(d)
            tot = tot + d.pow(2).flatten(1).sum(1)
        return tot


def batch_stats(c, B):
    """c: per-sample gradient contributions (M,B,P) -> mean gradient, trace Cov of the mean, ||g||^2."""
    g = c.mean(1)
    return g, c.var(1).sum(-1) / B, g.pow(2).sum(-1)


def loo(r):
    B = r.shape[1]
    return r - (r.sum(1, keepdim=True) - r) / (B - 1)


# ---------------------------------------------------------------- P1
class P1:
    name, B, N, Lt, Le, thr = "P1 gauss-bimodal", 16, 2000, 1024, 4096, 1.5
    H, C, S = (1.0, 2.0), (0.0, 2.5), (0.6, 0.15)
    lrs = [10 ** e for e in torch.arange(-3.5, 1.01, 0.5).tolist()]
    Ts = [1e-3, 1e-2, 3e-2, 1e-1]
    base_ests = ["pg", "exact", "exactN"]
    info_ests = ["ddpg", "ddpg_batch", "sil", "sil_batch"]
    has_ng = True
    centers = torch.linspace(-4, 6, 26, device=DEV)
    hq, lam, K, alpha = 0.3, 1e-2, 64, 0.1

    def init(self, L, gen):
        return [torch.zeros(L, 2, device=DEV)]

    def draw(self, gen, L):
        return {"eps": torch.randn(L, self.B, generator=gen, device=DEV)}

    def reward(self, a):
        return sum(h * torch.exp(-(a - c) ** 2 / (2 * s * s)) for h, c, s in zip(self.H, self.C, self.S))

    def J(self, ps):
        mu, var = ps[0][:, 0], torch.exp(2 * ps[0][:, 1])
        return sum(h * s / torch.sqrt(s * s + var) * torch.exp(-(mu - c) ** 2 / (2 * (s * s + var)))
                   for h, c, s in zip(self.H, self.C, self.S))

    def entropy(self, ps):
        return ps[0][:, 1] + LOG2PIE

    def arrived(self, ps):
        return (ps[0][:, 0] - 2.5).abs() < 0.3

    def project(self, ps):
        ps[0][:, 0].clamp_(-10, 10)
        ps[0][:, 1].clamp_(-7, 2)

    def precond(self, ps, gs):
        return [gs[0] * torch.stack([torch.exp(2 * ps[0][:, 1]), torch.full_like(ps[0][:, 1], 0.5)], -1)]

    def make_est(self, name, M):
        st = {}
        B = self.B

        def est(ps, nz, aux, tgt=None):
            th = ps[0]
            mu, ls = th[:, 0:1], th[:, 1:2]
            sig = ls.exp()
            eps = nz["eps"]
            a = mu + sig * eps
            r = self.reward(a)
            hit = ((a - 2.5).abs() < 0.45).any(1)
            if name == "pg":
                adv = loo(r)
                if tgt is None:
                    c = torch.stack([adv * eps / sig, adv * (eps ** 2 - 1)], -1)
                else:  # importance-weighted gradient at the lookahead params, behavior at ps
                    mu2, ls2 = tgt[0][:, 0:1], tgt[0][:, 1:2]
                    sig2 = ls2.exp()
                    z2 = (a - mu2) / sig2
                    logw = (-0.5 * z2 ** 2 - ls2) - (-0.5 * eps ** 2 - ls)
                    w = logw.clamp(max=30).exp()
                    c = torch.stack([w * adv * z2 / sig2, w * adv * (z2 ** 2 - 1)], -1)
                g, ntr, gn = batch_stats(c, B)
                return [g], ntr, gn, hit
            if name in ("exact", "exactN"):
                with torch.enable_grad():
                    x = th.detach().requires_grad_()
                    (g,) = torch.autograd.grad(self.J([x]).sum(), x)
                ntr = torch.zeros(M, device=DEV)
                if name == "exactN":
                    g = g + self.n0 * torch.randn(g.shape, generator=aux, device=DEV)
                    ntr = ntr + self.n0.pow(2).sum()
                return [g], ntr, g.pow(2).sum(-1), hit
            if name.startswith("ddpg"):
                phi = torch.exp(-(a.unsqueeze(-1) - self.centers) ** 2 / (2 * self.hq ** 2))
                A = torch.einsum("mbk,mbj->mkj", phi, phi)
                bb = torch.einsum("mbk,mb->mk", phi, r)
                if name == "ddpg":
                    if "A" not in st:
                        st["A"], st["b"] = torch.zeros_like(A), torch.zeros_like(bb)
                    st["A"] += A
                    st["b"] += bb
                    A, bb = st["A"], st["b"]
                eye = torch.eye(len(self.centers), device=DEV)
                w, _ = torch.linalg.solve_ex(A + self.lam * eye, bb)
                dq = (phi * (-(a.unsqueeze(-1) - self.centers) / self.hq ** 2) * w.unsqueeze(1)).sum(-1)
                c = torch.stack([dq, dq * sig * eps], -1)
                g, ntr, gn = batch_stats(c, B)
                return [g], ntr, gn, hit
            if name.startswith("sil"):
                if name == "sil":
                    if "a" not in st:
                        st["a"] = torch.zeros(M, self.K, device=DEV)
                        st["r"] = torch.full((M, self.K), -float("inf"), device=DEV)
                    aa, rr = torch.cat([st["a"], a], 1), torch.cat([st["r"], r], 1)
                    top = rr.topk(self.K, dim=1)
                    st["r"], st["a"] = top.values, aa.gather(1, top.indices)
                    aa, rr = st["a"], st["r"]
                else:
                    aa, rr = a, r
                w = torch.softmax(rr / self.alpha, 1)
                z = (aa - mu) / sig
                g = torch.stack([(w * z / sig).sum(1), (w * (z * z - 1)).sum(1)], -1)
                return [g], torch.full((M,), float("nan"), device=DEV), g.pow(2).sum(-1), hit
            raise ValueError(name)

        return est


# ---------------------------------------------------------------- P2
class P2:
    name, B, N, Lt, Le, thr = "P2 softmax-10", 8, 2000, 1024, 4096, 0.9
    lrs = P1.lrs
    Ts = P1.Ts
    base_ests = ["pg", "exact", "exactN"]
    info_ests = ["allq", "allq_batch", "sil", "sil_batch"]
    has_ng = True
    MU = torch.tensor([1.0, 0.8, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15], device=DEV)
    K, sd, alpha, damp = 10, 0.3, 0.05, 1e-3

    def init(self, L, gen):
        z = torch.zeros(L, self.K, device=DEV)
        z[:, 0] = -4.0
        return [z]

    def draw(self, gen, L):
        return {"u": torch.rand(L, self.B, generator=gen, device=DEV),
                "z": torch.randn(L, self.B, generator=gen, device=DEV)}

    def J(self, ps):
        return (torch.softmax(ps[0], -1) * self.MU).sum(-1)

    def entropy(self, ps):
        lp = torch.log_softmax(ps[0], -1)
        return -(lp.exp() * lp).sum(-1)

    def arrived(self, ps):
        return ps[0].argmax(-1) == 0

    def project(self, ps):
        pass

    def precond(self, ps, gs):
        pi = torch.softmax(ps[0], -1)
        Fm = torch.diag_embed(pi) - pi.unsqueeze(-1) * pi.unsqueeze(-2) + self.damp * torch.eye(self.K, device=DEV)
        x, _ = torch.linalg.solve_ex(Fm, gs[0])
        return [x]

    def make_est(self, name, M):
        st = {}
        B, K = self.B, self.K

        def est(ps, nz, aux, tgt=None):
            logits = ps[0]
            pi = torch.softmax(logits, -1)
            cdf = pi.cumsum(-1)
            act = (nz["u"].unsqueeze(-1) > cdf.unsqueeze(1)).sum(-1).clamp(max=K - 1)
            r = self.MU[act] + self.sd * nz["z"]
            oh = F.one_hot(act, K).float()
            hit = (act == 0).any(1)
            nanv = torch.full((M,), float("nan"), device=DEV)
            if name in ("pg", "pg_ema"):
                if name == "pg":
                    adv = loo(r)
                else:  # running-mean baseline: advantages no longer sum to zero within a batch
                    if "b" not in st:
                        st["b"] = torch.zeros(M, 1, device=DEV)
                    adv = r - st["b"]
                    st["b"].mul_(0.9).add_(r.mean(1, keepdim=True), alpha=0.1)
                if tgt is None:
                    c = adv.unsqueeze(-1) * (oh - pi.unsqueeze(1))
                else:
                    pi2 = torch.softmax(tgt[0], -1)
                    w = (pi2.gather(1, act) / pi.gather(1, act)).clamp(max=1e12)
                    c = (w * adv).unsqueeze(-1) * (oh - pi2.unsqueeze(1))
                g, ntr, gn = batch_stats(c, B)
                return [g], ntr, gn, hit
            if name in ("exact", "exactN"):
                g = pi * (self.MU - (pi * self.MU).sum(-1, keepdim=True))
                ntr = torch.zeros(M, device=DEV)
                if name == "exactN":
                    g = g + self.n0 * torch.randn(g.shape, generator=aux, device=DEV)
                    ntr = ntr + self.n0.pow(2).sum()
                return [g], ntr, g.pow(2).sum(-1), hit
            nb, sb = oh.sum(1), (oh * r.unsqueeze(-1)).sum(1)
            if name in ("allq", "sil"):
                if "n" not in st:
                    st["n"], st["s"] = torch.zeros(M, K, device=DEV), torch.zeros(M, K, device=DEV)
                st["n"] += nb
                st["s"] += sb
                n, s = st["n"], st["s"]
            else:
                n, s = nb, sb
            if name.startswith("allq"):
                fill = r.mean(1, keepdim=True).expand(-1, K) if name == "allq_batch" else torch.zeros(M, K, device=DEV)
                Q = torch.where(n > 0, s / n.clamp(min=1), fill)
                g = pi * (Q - (pi * Q).sum(-1, keepdim=True))
            else:
                tl = torch.where(n > 0, s / n.clamp(min=1) / self.alpha, torch.full_like(n, -float("inf")))
                g = torch.softmax(tl, -1) - pi
            return [g], nanv, g.pow(2).sum(-1), hit

        return est


# ---------------------------------------------------------------- P3
class P3:
    name, B, N, Lt, Le, thr = "P3 contextual-MLP", 32, 1500, 256, 1024, 1.5
    lrs = [10 ** e for e in torch.arange(-3.5, 0.01, 0.5).tolist()]
    Ts = [1e-4, 1e-3, 1e-2]
    base_ests = ["pg", "exact"]
    info_ests = ["sil", "sil_batch"]
    has_ng = False
    d, Hd, K, alpha = 4, 32, 64, 0.1
    S = (0.6, 0.15)
    Hh = (1.0, 2.0)

    def __init__(self):
        g = torch.Generator(device=DEV).manual_seed(99)
        self.xe = torch.randn(128, self.d, generator=g, device=DEV)

    def init(self, L, gen):
        d, H = self.d, self.Hd
        rn = lambda *s: torch.randn(*s, generator=gen, device=DEV)
        return [rn(L, H, d) / math.sqrt(d), torch.zeros(L, H, device=DEV),
                rn(L, H, H) / math.sqrt(H), torch.zeros(L, H, device=DEV),
                rn(L, 1, H) * 0.01 / math.sqrt(H), torch.zeros(L, 1, device=DEV),
                torch.zeros(L, 1, device=DEV)]

    def draw(self, gen, L):
        return {"x": torch.randn(L, self.B, self.d, generator=gen, device=DEV),
                "eps": torch.randn(L, self.B, generator=gen, device=DEV)}

    @staticmethod
    def mu(ps, x):
        W1, b1, W2, b2, W3, b3, _ = ps
        h = torch.tanh(torch.baddbmm(b1.unsqueeze(1), x, W1.transpose(1, 2)))
        h = torch.tanh(torch.baddbmm(b2.unsqueeze(1), h, W2.transpose(1, 2)))
        return torch.baddbmm(b3.unsqueeze(1), h, W3.transpose(1, 2)).squeeze(-1)

    def peaks(self, x):
        u = 0.5 * torch.tanh(x[..., 0])
        return u, u + 2.5 * torch.sign(x[..., 1])

    def reward(self, x, a):
        cs = self.peaks(x)
        return sum(h * torch.exp(-(a - c) ** 2 / (2 * s * s)) for h, c, s in zip(self.Hh, cs, self.S))

    def Jx(self, x, mu, ls):
        var = torch.exp(2 * ls)
        cs = self.peaks(x)
        return sum(h * s / torch.sqrt(s * s + var) * torch.exp(-(mu - c) ** 2 / (2 * (s * s + var)))
                   for h, c, s in zip(self.Hh, cs, self.S))

    def J(self, ps):
        out = []
        M = ps[0].shape[0]
        for i in range(0, M, 4096):
            sub = [p[i:i + 4096] for p in ps]
            x = self.xe.expand(sub[0].shape[0], -1, -1)
            out.append(self.Jx(x, self.mu(sub, x), sub[6]).mean(1))
        return torch.cat(out)

    def entropy(self, ps):
        return ps[6][:, 0] + LOG2PIE

    def arrived(self, ps):
        return self.J(ps) > 1.5

    def project(self, ps):
        ps[6].clamp_(-7, 2)

    def make_est(self, name, M):
        st = {}
        B, hb = self.B, self.B // 2

        def halves(sA, sB, leaves):
            gA = torch.autograd.grad(sA.sum(), leaves, retain_graph=True)
            gB = torch.autograd.grad(sB.sum(), leaves)
            g = [(u + v) / 2 for u, v in zip(gA, gB)]
            ntr = sum((u - v).pow(2).flatten(1).sum(1) for u, v in zip(gA, gB)) / 4
            return g, ntr, sum(t.pow(2).flatten(1).sum(1) for t in g)

        def est(ps, nz, aux, tgt=None):
            x, eps = nz["x"], nz["eps"]
            mu0 = self.mu(ps, x)
            ls0 = ps[6]
            a = mu0 + ls0.exp() * eps
            r = self.reward(x, a)
            hit = (r > 1.2).any(1)
            with torch.enable_grad():
                leaves = [p.detach().requires_grad_() for p in (ps if tgt is None else tgt)]
                if name == "pg":
                    adv = loo(r)
                    mu, ls = self.mu(leaves, x), leaves[6]
                    logp = -0.5 * ((a - mu) / ls.exp()) ** 2 - ls
                    if tgt is not None:
                        logw = logp.detach() - (-0.5 * eps ** 2 - ls0)
                        adv = adv * logw.clamp(max=30).exp()
                    s = adv * logp
                    return (*halves(s[:, :hb].mean(1), s[:, hb:].mean(1), leaves), hit)
                if name == "exact":
                    s = self.Jx(x, self.mu(leaves, x), leaves[6])
                    return (*halves(s[:, :hb].mean(1), s[:, hb:].mean(1), leaves), hit)
                if name == "sil":
                    if "x" not in st:
                        st["x"] = torch.zeros(M, self.K, self.d, device=DEV)
                        st["a"] = torch.zeros(M, self.K, device=DEV)
                        st["r"] = torch.full((M, self.K), -float("inf"), device=DEV)
                    xx, aa, rr = torch.cat([st["x"], x], 1), torch.cat([st["a"], a], 1), torch.cat([st["r"], r], 1)
                    top = rr.topk(self.K, dim=1)
                    st["r"], st["a"] = top.values, aa.gather(1, top.indices)
                    st["x"] = xx.gather(1, top.indices.unsqueeze(-1).expand(-1, -1, self.d))
                    xx, aa, rr = st["x"], st["a"], st["r"]
                else:
                    xx, aa, rr = x, a, r
                w = torch.softmax(rr / self.alpha, 1)
                mu, ls = self.mu(leaves, xx), leaves[6]
                obj = (w * (-0.5 * ((aa - mu) / ls.exp()) ** 2 - ls)).sum(1)
                g = torch.autograd.grad(obj.sum(), leaves)
            return list(g), torch.full((M,), float("nan"), device=DEV), sum(t.pow(2).flatten(1).sum(1) for t in g), hit

        return est


# ---------------------------------------------------------------- driver
BETAS = [0.9, 0.97, 0.99]


def calib_n0(prob, seed):
    """Per-coordinate std of the on-policy PG batch gradient at init (the SL-noise level for exactN)."""
    L = 16384
    gen = torch.Generator(device=DEV).manual_seed(seed)
    ps = prob.init(L, gen)
    est = prob.make_est("pg", L)
    c_list = []
    for _ in range(8):
        g, *_ = est(ps, prob.draw(gen, L), None)
        c_list.append(g[0])
    G = torch.stack(c_list)  # (8,L,P): batch-mean gradients at the same init
    return G.var(0).mean(0).sqrt()


def run(prob, est_name, kind, seed, adam_lr=None):
    L = prob.Lt + prob.Le
    hp = []
    for lr in prob.lrs:
        if kind == "langevin":
            hp += [dict(lr=lr, T=T) for T in prob.Ts]
        elif kind in ("hb", "nest", "nestbeh", "nestis"):
            hp += [dict(lr=lr, beta=b) for b in BETAS]
        else:
            hp.append(dict(lr=lr))
    G = len(hp)
    M = G * L
    col = lambda k: torch.tensor([h.get(k, 0.0) for h in hp], device=DEV).repeat_interleave(L)
    lr, beta, T = col("lr"), col("beta"), col("T")
    gi = torch.Generator(device=DEV).manual_seed(seed * 1000 + 7)
    ps = [p.repeat(G, *[1] * (p.dim() - 1)).contiguous() for p in prob.init(L, gi)]
    est = prob.make_est(est_name, M)
    opt = Opt(kind if kind not in ("nestbeh", "nestis") else "sgd", lr, beta, T, adam_lr)
    vel = [torch.zeros_like(p) for p in ps]
    gen = torch.Generator(device=DEV).manual_seed(seed * 1000 + 11)
    aux = torch.Generator(device=DEV).manual_seed(seed * 1000 + 13)
    N = prob.N
    ck = sorted(set([0] + [int(round(N * f)) - 1 for f in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)]))
    t_hit = torch.full((M,), N + 1, device=DEV)
    t_arr = torch.full((M,), N + 1, device=DEV)
    nhit_pre = torch.zeros(M, device=DEV)
    curves = []
    for t in range(N):
        nz = {k: v.repeat(G, *[1] * (v.dim() - 1)) for k, v in prob.draw(gen, L).items()}
        if kind in ("nestbeh", "nestis"):
            look = [p + bc(beta, p) * v for p, v in zip(ps, vel)]
            prob.project(look)
            if kind == "nestbeh":
                g, ntr, gn, hit = est(look, nz, aux)
            else:
                g, ntr, gn, hit = est(ps, nz, aux, tgt=look)
            upd = 0.0
            for p, v, gg in zip(ps, vel, g):
                v.mul_(bc(beta, p)).add_(bc(lr, p) * gg)
                p.add_(v)
                upd = upd + v.pow(2).flatten(1).sum(1)
        else:
            g, ntr, gn, hit = est(ps, nz, aux)
            if kind == "ng":
                g = prob.precond(ps, g)
            upd = opt.step(ps, g, aux)
        prob.project(ps)
        pre = t_arr > t
        nhit_pre += (hit & pre).float()
        t_hit = torch.where(hit & (t_hit > N), torch.full_like(t_hit, t), t_hit)
        if t % 5 == 4 or t == N - 1:  # arrival is checked every 5 steps
            t_arr = torch.where(prob.arrived(ps) & pre, torch.full_like(t_arr, t), t_arr)
        if t in ck:
            Jv = torch.nan_to_num(prob.J(ps), nan=0.0).view(G, L)[:, prob.Lt:]
            med = lambda x: torch.nan_to_num(x.view(G, L)[:, prob.Lt:].float(), nan=float("nan")).median(1).values
            curves.append(dict(t=t + 1, J=Jv.mean(1), succ=(Jv > prob.thr).float().mean(1),
                               ent=prob.entropy(ps).view(G, L)[:, prob.Lt:].mean(1),
                               noise=med(ntr), gn2=med(gn), upd=med(torch.as_tensor(upd).expand(M))))
    Jf = prob.J(ps)
    dead = ~torch.isfinite(Jf)
    Jf = torch.nan_to_num(Jf, nan=0.0).view(G, L)
    tune = Jf[:, :prob.Lt]
    best = int(tune.mean(1).argmax())
    test = Jf[best, prob.Lt:]
    sl = slice(best * L + prob.Lt, (best + 1) * L)
    out = dict(est=est_name, opt=kind, hp=hp[best], J=test.cpu(), succ_any_hp=float((tune > prob.thr).float().mean(1).max()),
               dead=float(dead.view(G, L)[best, prob.Lt:].float().mean()),
               hit_before_arrive=float((t_hit[sl] < t_arr[sl]).float().mean()),
               ever_hit=float((t_hit[sl] <= N).float().mean()),
               hits_pre=float(nhit_pre[sl].mean()),
               curve=[{k: (v[best].item() if torch.is_tensor(v) else v) for k, v in c.items()} for c in curves])
    if kind == "sgd":  # large constant LR, no clipping: one decade above the tuned SGD lr
        big = min(best + 2, G - 1)
        out["sgd10x"] = dict(hp=hp[big], J=Jf[big, prob.Lt:].cpu(),
                             dead=float(dead.view(G, L)[big, prob.Lt:].float().mean()))
    return out


def summarize(prob, rows):
    ref = next(r for r in rows if r["est"] == "pg" and r["opt"] == "sgd")["J"]
    lines = []
    for r in rows:
        J = r["J"]
        s = (J > prob.thr).float()
        dJ = J - ref
        n = len(J)
        lines.append(dict(problem=prob.name, est=r["est"], opt=r["opt"], hp=r["hp"],
                          J=float(J.mean()), J_se=float(J.std() / math.sqrt(n)),
                          succ=float(s.mean()), succ_se=float(s.std() / math.sqrt(n)),
                          dJ=float(dJ.mean()), dJ_se=float(dJ.std() / math.sqrt(n)),
                          succ_any_hp=r.get("succ_any_hp"), dead=r["dead"],
                          ever_hit=r.get("ever_hit"), hit_before_arrive=r.get("hit_before_arrive"),
                          hits_pre=r.get("hits_pre"), curve=r.get("curve")))
    return lines


# ---------------------------------------------------------------- follow-up: reflected-momentum fork + SGHMC (--study fork)
class P4:
    """Contextual MLP bandit with a 2-D action and two escape routes from the near bump:
    F1 (h=1.5, w=0.3) at +1.6*s along coordinate 0, closer and wider; F2 (h=2.0, w=0.2, global) at 2.2*s along coordinate 1."""
    d, Hd, A, B, N, Lt, Le = 4, 32, 2, 32, 1500, 256, 512
    lrs = [10 ** e for e in torch.arange(-3.5, -0.49, 0.5).tolist()]
    NB = ("near", "F1", "F2")

    def __init__(self, scale):
        self.s = scale
        g = torch.Generator(device=DEV).manual_seed(99)
        self.xe = torch.randn(128, self.d, generator=g, device=DEV)

    def init(self, L, gen):
        d, H = self.d, self.Hd
        rn = lambda *s: torch.randn(*s, generator=gen, device=DEV)
        return [rn(L, H, d) / math.sqrt(d), torch.zeros(L, H, device=DEV), rn(L, H, H) / math.sqrt(H),
                torch.zeros(L, H, device=DEV), rn(L, 2, H) * 0.01 / math.sqrt(H), torch.zeros(L, 2, device=DEV),
                torch.zeros(L, 2, device=DEV)]

    def draw(self, gen, L):
        return {"x": torch.randn(L, self.B, self.d, generator=gen, device=DEV),
                "eps": torch.randn(L, self.B, 2, generator=gen, device=DEV),
                "rho": torch.randint(0, 2, (L, self.B), generator=gen, device=DEV).float() * 2 - 1}

    @staticmethod
    def mu(ps, x):
        W1, b1, W2, b2, W3, b3 = ps[:6]
        h = torch.tanh(torch.baddbmm(b1.unsqueeze(1), x, W1.transpose(1, 2)))
        h = torch.tanh(torch.baddbmm(b2.unsqueeze(1), h, W2.transpose(1, 2)))
        return torch.baddbmm(b3.unsqueeze(1), h, W3.transpose(1, 2))  # (M,n,2)

    def bumps(self, x):
        u, z = 0.5 * torch.tanh(x[..., 0]), torch.zeros_like(x[..., 0])
        return [(1.0, 0.6, torch.stack([u, z], -1)),
                (1.5, 0.3, torch.stack([u + 1.6 * self.s * torch.sign(x[..., 1]), z], -1)),
                (2.0, 0.2, torch.stack([u, 2.2 * self.s * torch.sign(x[..., 2])], -1))]

    def reward(self, x, a):
        return sum(h * torch.exp(-(a - c).pow(2).sum(-1) / (2 * w * w)) for h, w, c in self.bumps(x))

    def Jx(self, x, mu, ls):
        var = torch.exp(2 * ls).unsqueeze(1)
        return sum(h * (w / torch.sqrt(w * w + var) * torch.exp(-(mu - c) ** 2 / (2 * (w * w + var)))).prod(-1)
                   for h, w, c in self.bumps(x))

    def _chunks(self, ps, fn, n=128):
        out = []
        for i in range(0, ps[0].shape[0], 4096):
            sub = [p[i:i + 4096] for p in ps]
            x = self.xe[:n].expand(sub[0].shape[0], -1, -1)
            out.append(fn(sub, x))
        return torch.cat(out)

    def J(self, ps):
        return self._chunks(ps, lambda q, x: self.Jx(x, self.mu(q, x), q[6]).mean(1))

    def basin(self, ps):
        def f(q, x):
            m = self.mu(q, x)
            dist = torch.stack([(m - c).pow(2).sum(-1) for _, _, c in self.bumps(x)], -1)  # (M,n,3)
            return F.one_hot(dist.argmin(-1), 3).float().mean(1)
        return self._chunks(ps, f)  # (M,3) fraction of eval contexts nearest each bump

    def grads(self, ps, nz, mode):
        x, eps, rho = nz["x"], nz["eps"], nz["rho"]
        hb = self.B // 2
        with torch.enable_grad():
            lv = [p.detach().requires_grad_() for p in ps]
            mu, ls = self.mu(lv, x), lv[6]
            sig = ls.exp().unsqueeze(1)
            a = (mu + sig * eps).detach()
            logp = (-0.5 * ((a - mu) / sig) ** 2 - ls.unsqueeze(1)).sum(-1)
            s = loo(self.reward(x, a)) * logp if mode == "pg" else self.Jx(x, mu, ls)
            gA = torch.autograd.grad(s[:, :hb].mean(1).sum(), lv, retain_graph=True)
            gB = torch.autograd.grad(s[:, hb:].mean(1).sum(), lv, retain_graph=True)
            gr = torch.autograd.grad((rho * logp).mean(1).sum(), lv)
        g = [(u + v) / 2 for u, v in zip(gA, gB)]
        V = [(u - v) ** 2 / 4 for u, v in zip(gA, gB)]  # per-coordinate variance of the batch gradient
        Fd = [self.B * t ** 2 for t in gr]  # unbiased diagonal Fisher (Rademacher probe)
        return g, V, Fd

    # exact Gauss-Newton Fisher-vector product on the eval contexts (the Fisher of the Gaussian policy)
    def fvp(self, ps, v):
        x = self.xe.expand(ps[0].shape[0], -1, -1)
        with torch.enable_grad():
            lv = [p.detach().requires_grad_() for p in ps[:6]]
            out = self.mu(lv + [ps[6]], x)
            u = torch.zeros_like(out, requires_grad=True)
            jtu = torch.autograd.grad((out * u).sum(), lv, create_graph=True)
            (jv,) = torch.autograd.grad(sum((a * b).sum() for a, b in zip(jtu, v[:6])), u)
            w = jv / torch.exp(2 * ps[6]).unsqueeze(1) / x.shape[1]
            fv = torch.autograd.grad((out * w).sum(), lv)
        return list(fv) + [2 * v[6]]


def flat(ts):
    return torch.cat([t.flatten(1) for t in ts], 1)


def unflat(f, like):
    out, i = [], 0
    for t in like:
        n = t[0].numel()
        out.append(f[:, i:i + n].view_as(t))
        i += n
    return out


def reflect(prob, ps, vel, lam=1e-3, iters=60):
    """Twin-2 velocity: keep the component along the natural gradient n=(F+lam)^-1 g and reflect the (F+lam)-orthogonal
    component. Fisher energy and the first-order change in J (g.v) are then exactly preserved."""
    with torch.enable_grad():
        lv = [p.detach().requires_grad_() for p in ps]
        g = torch.autograd.grad(prob.J(lv).sum(), lv)
    Fl = lambda v: flat(prob.fvp(ps, unflat(v, ps))) + lam * v
    b = flat(g)
    xk = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = (r * r).sum(1, keepdim=True)
    for _ in range(iters):
        Ap = Fl(p)
        al = rs / (p * Ap).sum(1, keepdim=True).clamp(min=1e-30)
        xk, r = xk + al * p, r - al * Ap
        rn = (r * r).sum(1, keepdim=True)
        p, rs = r + rn / rs.clamp(min=1e-30) * p, rn
    n, v = xk, flat(vel)
    Fn, Fv = Fl(n), Fl(v)
    vpar = (v * Fn).sum(1, keepdim=True) / (n * Fn).sum(1, keepdim=True) * n
    v2 = 2 * vpar - v
    E1, E2 = (v * Fv).sum(1), (v2 * Fl(v2)).sum(1)
    d1, d2 = (b * v).sum(1), (b * v2).sum(1)
    cosang = (v * Fv).sum(1) * 0 + ((v * Fl(v2)).sum(1) / E1.clamp(min=1e-30))
    diag = dict(energy_rel_err=float(((E2 - E1).abs() / E1.clamp(min=1e-30)).median()),
                dJ_rel_err=float(((d2 - d1).abs() / d1.abs().clamp(min=1e-30)).median()),
                cg_resid=float(((Fl(n) - b).norm(dim=1) / b.norm(dim=1)).median()),
                frac_parallel_energy=float((((vpar * Fl(vpar)).sum(1)) / E1.clamp(min=1e-30)).median()),
                twin_cos_F=float(cosang.median()))
    return unflat(v2, ps), diag


def gauss_kl(ps0, ps1, prob):
    x = prob.xe[:32].expand(ps0[0].shape[0], -1, -1)
    m0, m1 = prob.mu(ps0, x), prob.mu(ps1, x)
    l0, l1 = ps0[6].unsqueeze(1), ps1[6].unsqueeze(1)
    return (l1 - l0 + (torch.exp(2 * l0) + (m0 - m1) ** 2) / (2 * torch.exp(2 * l1)) - 0.5).sum(-1).mean(1)


def fork_run(prob, mode, kind, hps, L0, L, seed, forks=(), track=False):
    """kind: hb (Euclidean heavy-ball), sgd, fhb (diag-Fisher heavy-ball), sghmc (diag-Fisher momentum, friction 0.5*lr*V).
    hps: list of dicts; rows = len(hps) * len(blocks) * L lifetimes starting at lifetime offset L0 of the lifetime stream.
    forks: list of fork steps; block 0 is unforked, block j>0 reflects the velocity at forks[j-1]."""
    blocks = 1 + len(forks)
    G = len(hps)
    per = blocks * L
    M = G * per
    col = lambda k, d=0.0: torch.tensor([h.get(k, d) for h in hps], device=DEV).repeat_interleave(per)
    lr, beta = col("lr"), col("beta")
    gi = torch.Generator(device=DEV).manual_seed(seed * 1000 + 7)
    base = [p[L0:L0 + L] for p in prob.init(L0 + L, gi)]
    ps = [p.repeat(G * blocks, *[1] * (p.dim() - 1)).contiguous() for p in base]
    vel = [torch.zeros_like(p) for p in ps]
    Fe = [torch.zeros_like(p) for p in ps]
    Ve = [torch.zeros_like(p) for p in ps]
    gen = torch.Generator(device=DEV).manual_seed(seed * 1000 + 11)
    pathkl = torch.zeros(M, device=DEV)
    klwin = torch.zeros(M, device=DEV)
    fric = []
    diags = {}
    for t in range(prob.N):
        nz = {k: v[L0:L0 + L].repeat(G * blocks, *[1] * (v.dim() - 1)) for k, v in prob.draw(gen, L0 + L).items()}
        for j, tf in enumerate(forks):
            if t == tf:
                rows = torch.arange(M, device=DEV).view(G, blocks, L)[:, j + 1].reshape(-1)
                sub = [p[rows] for p in ps]
                v2, diags[tf] = reflect(prob, sub, [v[rows] for v in vel])
                for v, nv in zip(vel, v2):
                    v[rows] = nv
        g, V, Fd = prob.grads(ps, nz, mode)
        old = [p.clone() for p in ps] if track else None
        bias = 1 - 0.99 ** (t + 1)
        f_rec = []
        for i, p in enumerate(ps):
            Fe[i].mul_(0.99).add_(Fd[i], alpha=0.01)
            Ve[i].mul_(0.99).add_(V[i], alpha=0.01)
            lrb = bc(lr, p)
            if kind in ("fhb", "sghmc"):
                lrb = lrb / (Fe[i] / bias + 1e-3)
            if kind == "sghmc":
                bt = (1 - 0.5 * lrb * Ve[i] / bias).clamp(0, 1)
                f_rec.append((1 - bt).flatten(1))
            elif kind == "sgd":
                bt = 0.0
            else:
                bt = bc(beta, p)
            vel[i].mul_(bt).add_(lrb * g[i])
            p.add_(vel[i])
        ps[6].clamp_(-7, 2)
        if track:
            kl = torch.nan_to_num(gauss_kl(old, ps, prob), nan=0.0)
            pathkl += kl
            if 200 <= t < 500:
                klwin += kl
        if f_rec and t % 50 == 0:
            fric.append((t, float(torch.cat(f_rec, 1).median(1).values.median())))
    Jf = torch.nan_to_num(prob.J(ps), nan=0.0).view(G, blocks, L)
    bas = prob.basin(ps).view(G, blocks, L, 3)
    return dict(J=Jf.cpu(), basin=bas.cpu(), pathkl=pathkl.view(G, blocks, L).cpu(), klwin=klwin.view(G, blocks, L).cpu(), fric=fric, diags=diags)


def fork_study(args):
    res = {}
    t0 = time.time()
    for scale in (0.6, 0.8, 1.0):
        prob = P4(scale)
        Lt, Le = prob.Lt, prob.Le
        for mode in ("exact", "pg"):
            key = f"s{scale}_{mode}"
            out = {}
            grids = {"hb": [dict(lr=lr, beta=b) for lr in prob.lrs for b in (0.9, 0.97)],
                     "fhb": [dict(lr=lr, beta=b) for lr in prob.lrs for b in (0.9, 0.97, 0.99)],
                     "sghmc": [dict(lr=lr) for lr in prob.lrs]}
            best = {}
            for kind, hp in grids.items():  # tune on lifetimes [0, Lt)
                r = fork_run(prob, mode, kind, hp, 0, Lt, args.seed)
                best[kind] = hp[int(r["J"][:, 0].mean(1).argmax())]
            hbh = best["hb"]
            runs = {"hb_fork": ("hb", [hbh], (50, 200)),
                    "sgd_drift": ("sgd", [dict(lr=hbh["lr"] / (1 - hbh["beta"]))], ()),
                    "fhb": ("fhb", [best["fhb"]], ()), "sghmc": ("sghmc", [best["sghmc"]], ()),
                    "fhb_matched": ("fhb", [dict(lr=best["sghmc"]["lr"], beta=b) for b in (0.9, 0.97, 0.99)], ())}
            for name, (kind, hp, forks) in runs.items():  # held-out lifetimes [Lt, Lt+Le)
                r = fork_run(prob, mode, kind, hp, Lt, Le, args.seed, forks=forks, track=True)
                for gi_, h in enumerate(hp):
                    for bi in range(1 + len(forks)):
                        J, bas, kl, kw = r["J"][gi_, bi], r["basin"][gi_, bi], r["pathkl"][gi_, bi], r["klwin"][gi_, bi]
                        lab = name + ("" if len(hp) == 1 else f"_b{h['beta']}") + ("" if bi == 0 else f"_refl@{forks[bi - 1]}")
                        out[lab] = dict(hp=h, J=float(J.mean()), J_se=float(J.std() / math.sqrt(len(J))),
                                        basin=bas.mean(0).tolist(), mode_basin=bas.argmax(-1).tolist(),
                                        pathkl=float(kl.mean()), pathkl_se=float(kl.std() / math.sqrt(len(kl))),
                                        pathkl_med=float(kl.median()), klwin_med=float(kw.median()))
                if forks:
                    for tf in forks:
                        bi = forks.index(tf) + 1
                        J0, J1 = r["J"][0, 0], r["J"][0, bi]
                        b0, b1 = r["basin"][0, 0].argmax(-1), r["basin"][0, bi].argmax(-1)
                        tm = torch.zeros(3, 3)
                        for i, j in zip(b0.tolist(), b1.tolist()):
                            tm[i, j] += 1
                        sp = (b0 != b1).float()
                        dJ = J1 - J0
                        out[f"fork@{tf}"] = dict(split=float(sp.mean()), split_se=float(sp.std() / math.sqrt(len(sp))),
                                                 dJ=float(dJ.mean()), dJ_se=float(dJ.std() / math.sqrt(len(dJ))),
                                                 transitions=tm.tolist(), diag=r["diags"][tf])
                if r["fric"]:
                    out[name + "_friction"] = r["fric"]
            res[key] = out
            print(f"== scale {scale} mode {mode} [{time.time() - t0:.0f}s]", flush=True)
            for k, v in out.items():
                if k.startswith("fork@"):
                    print(f"  {k}: split={v['split']:.3f}+-{v['split_se']:.3f} dJ={v['dJ']:+.3f}+-{v['dJ_se']:.3f} "
                          f"trans(row=keep,col=refl; near,F1,F2)={v['transitions']} diag={ {a: round(b, 4) for a, b in v['diag'].items()} }")
                elif k.endswith("_friction"):
                    print(f"  {k}: " + " ".join(f"{t}:{f:.2g}" for t, f in v[::6]))
                else:
                    hp = ",".join(f"{a}={b:.3g}" for a, b in v["hp"].items())
                    print(f"  {k:26s} {hp:20s} J={v['J']:.3f}+-{v['J_se']:.3f} basin(near,F1,F2)="
                          f"{[round(z, 3) for z in v['basin']]} pathKL med={v['pathkl_med']:.3g} win200-500 med={v['klwin_med']:.3g}")
    Path(args.out_fork).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_fork).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", default="p1,p2,p3")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(HERE / "results/optimizer_escape.json"))
    ap.add_argument("--study", default="main", choices=["main", "fork", "p2base"])
    ap.add_argument("--out-fork", default=str(HERE / "results/optimizer_escape_fork.json"))
    args = ap.parse_args()
    if args.study == "fork":
        return fork_study(args)
    if args.study == "p2base":  # robustness of the P2 escapes to the baseline choice
        prob = P2()
        rows = [run(prob, "pg_ema", k, args.seed) for k in ("sgd", "adam", "hb", "sign", "lion", "ng")]
        for r in rows:
            J = r["J"]; sc = (J > prob.thr).float(); n = len(J)
            print(f"pg_ema {r['opt']:6s} hp={r['hp']} J={J.mean():.3f}+-{J.std() / n ** .5:.3f} "
                  f"succ={sc.mean():.3f}+-{sc.std() / n ** .5:.3f} any={r['succ_any_hp']:.3f} hits_pre={r['hits_pre']:.2f}")
        return
    allres = []
    for key in args.problems.split(","):
        prob = {"p1": P1, "p2": P2, "p3": P3}[key]()
        if hasattr(prob, "base_ests") and "exactN" in prob.base_ests:
            prob.n0 = calib_n0(prob, args.seed * 1000 + 3)
            print(f"[{prob.name}] exactN noise std per coord: {prob.n0.tolist()}", flush=True)
        opts = ["sgd", "adam", "hb", "nest", "sign", "lion"] + (["ng"] if prob.has_ng else []) + \
               (["muon"] if key == "p3" else []) + ["langevin"]
        rows = []
        t0 = time.time()
        for est in prob.base_ests:
            adam_lr = None
            for kind in opts + (["nestbeh", "nestis"] if est == "pg" else ["nestbeh"] if est == "exact" else []):
                r = run(prob, est, kind, args.seed, adam_lr=adam_lr)
                if kind == "adam":
                    adam_lr = r["hp"]["lr"]
                rows.append(r)
                if "sgd10x" in r:
                    rows.append(dict(est=est, opt="sgd10x", **r.pop("sgd10x")))
                print(f"  {est:10s} {kind:9s} hp={r['hp']} J={r['J'].mean():.3f} succ={(r['J'] > prob.thr).float().mean():.3f} "
                      f"any={r['succ_any_hp']:.3f} [{time.time() - t0:.0f}s]", flush=True)
        for est in prob.info_ests:
            for kind in ["sgd", "adam"]:
                r = run(prob, est, kind, args.seed)
                r.pop("sgd10x", None)
                rows.append(r)
                print(f"  {est:10s} {kind:9s} hp={r['hp']} J={r['J'].mean():.3f} succ={(r['J'] > prob.thr).float().mean():.3f} "
                      f"any={r['succ_any_hp']:.3f} [{time.time() - t0:.0f}s]", flush=True)
        lines = summarize(prob, rows)
        allres += lines
        print(f"\n== {prob.name}: test lifetimes={prob.Le}, J_local/J_global thresholds succ: J>{prob.thr}")
        print(f"{'est':11s} {'opt':9s} {'hp':28s} {'J':>14s} {'succ':>13s} {'dJ vs sgd-pg':>15s} {'anyHP':>6s} {'hit<arr':>7s} {'dead':>5s}")
        for l in lines:
            hp = ",".join(f"{k}={v:.3g}" for k, v in l["hp"].items())
            print(f"{l['est']:11s} {l['opt']:9s} {hp:28s} {l['J']:7.3f}+-{l['J_se']:.3f} {l['succ']:6.3f}+-{l['succ_se']:.3f} "
                  f"{l['dJ']:+7.3f}+-{l['dJ_se']:.3f} {l['succ_any_hp'] if l['succ_any_hp'] is not None else float('nan'):6.3f} "
                  f"{l['hit_before_arrive'] if l['hit_before_arrive'] is not None else float('nan'):7.3f} {l['dead']:5.3f}")
        print("curves (t: ent / noise trCov / ||g||^2 / upd^2):")
        for l in lines:
            if l["curve"] and l["est"] in ("pg", "exact") and l["opt"] in ("sgd", "adam", "hb", "nestbeh", "langevin", "ng"):
                cs = " | ".join(f"{c['t']}:{c['ent']:.2f}/{c['noise']:.2g}/{c['gn2']:.2g}/{c['upd']:.2g}" for c in l["curve"][::2])
                print(f"  {l['est']:6s} {l['opt']:8s} {cs}")
        print(f"[{prob.name}] done in {time.time() - t0:.0f}s\n", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(allres, indent=1, default=float))


if __name__ == "__main__":
    main()
