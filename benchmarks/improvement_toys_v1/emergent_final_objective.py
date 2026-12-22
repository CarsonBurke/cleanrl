"""Toy 13: does a final-score meta-objective make a learned update rule remember alternatives and escape traps?

A learned per-parameter update rule (shared-weight GRU, its own recurrent state, no buffer, no top-K, no argmax over
history) sees only what a streaming PG learner sees each step: its per-sample score functions, the rewards, and its
previous output. It is meta-trained over randomized instances of Toy 12's deceptive problems with one of:
  A   E[J(theta_N)]                      full-lifetime ES (antithetic, common random numbers)
  B   E[mean_t J(theta_t)]               same ES, same compute (ordinary cumulative RL)
  C   one-step learned dW                W(learner state) is TD(lambda)-trained in learner time with terminal J(theta_N);
                                         the rule ascends W(s_{t+1}) by exact one-step gradients (no unroll)
  An  objective A, recurrent state and previous output zeroed every step (memoryless control)
Instance families vary the number, side, distance, depth and existence of the far optimum, including no-deception
instances, so "a far peak always exists" cannot pass as emergence. OOD families are held out of meta-training.
Stages: train (A/B/An via ES, C via TD+one-step), hand (tuned Adam/Lion/NG/SGD/SIL baselines), eval (held-out metrics,
state ablation, probes, impulse responses, interpretable fits).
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
OUT = HERE / "results" / "emergent_final_objective"
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_grad_enabled(False)


def U(L, lo, hi, g):
    return lo + (hi - lo) * torch.rand(L, generator=g, device=DEV)


def loo(r):
    B = r.shape[-1]
    return r - (r.sum(-1, keepdim=True) - r) / (B - 1)


# ---------------------------------------------------------------- problems
class P1:
    """1-D Gaussian policy (mu, log sigma). Reward = sum of up to 3 Gaussian bumps; bump 0 is the broad near bump."""
    name, P, NT, B, N, eta0 = "p1", 2, 2, 16, 150, 0.03
    TRAIN = {"none": .2, "deceptive": .4, "decoy": .2, "two": .2}
    OOD = {"far": 1 / 3, "two-high": 1 / 3, "shallow": 1 / 3}
    FAM = ["none", "deceptive", "decoy", "two", "far", "two-high", "shallow"]

    def instances(self, L, g, split, diff=1.0):
        """diff<1 (meta-training curriculum only): far bumps closer and wider. Validation/test always use diff=1."""
        fams = self.TRAIN if split != "ood" else self.OOD
        names = list(fams)
        fid = torch.multinomial(torch.tensor(list(fams.values()), device=DEV), L, True, generator=g)
        h = torch.zeros(L, 3, device=DEV)
        c = torch.zeros(L, 3, device=DEV)
        w = torch.ones(L, 3, device=DEV)
        h[:, 0], c[:, 0], w[:, 0] = U(L, .8, 1.2, g), U(L, -.5, .5, g), U(L, .45, .75, g)
        side = torch.where(torch.rand(L, generator=g, device=DEV) < .5, -1.0, 1.0)
        d1, d2 = U(L, 2.2, 2.8, g), U(L, 2.2, 2.8, g)
        w1, w2 = U(L, .1, .2, g), U(L, .1, .2, g)
        hi, lo = h[:, 0] * U(L, 1.3, 2.2, g), h[:, 0] * U(L, .4, .8, g)
        fam = torch.tensor([self.FAM.index(n) for n in names], device=DEV)[fid]
        one = torch.zeros(L, dtype=torch.bool, device=DEV)
        two = torch.zeros(L, dtype=torch.bool, device=DEV)
        h1 = torch.zeros(L, device=DEV)
        h2 = torch.zeros(L, device=DEV)
        for k, n in enumerate(self.FAM):
            m = fam == k
            if n == "deceptive":
                one |= m; h1 = torch.where(m, hi, h1)
            elif n == "decoy":
                one |= m; h1 = torch.where(m, lo, h1)
            elif n == "two":
                two |= m; h1 = torch.where(m, hi, h1); h2 = torch.where(m, lo, h2)
            elif n == "far":
                one |= m; h1 = torch.where(m, hi, h1)
                d1 = torch.where(m, U(L, 3.0, 3.6, g), d1); w1 = torch.where(m, U(L, .08, .12, g), w1)
            elif n == "two-high":
                two |= m; h1 = torch.where(m, hi, h1); h2 = torch.where(m, h[:, 0] * U(L, 1.15, 1.25, g), h2)
            elif n == "shallow":
                one |= m; h1 = torch.where(m, h[:, 0] * U(L, 1.1, 1.25, g), h1)
        h[:, 1] = torch.where(one | two, h1, 0.0)
        h[:, 2] = torch.where(two, h2, 0.0)
        dk, wk = 0.4 + 0.6 * diff, 1 + 2 * (1 - diff)
        c[:, 1], c[:, 2] = c[:, 0] + side * d1 * dk, c[:, 0] - side * d2 * dk
        w[:, 1], w[:, 2] = w1 * wk, w2 * wk
        top = h.sort(1, descending=True).values
        return {"h": h, "c": c, "w": w, "fam": fam, "jstar": top[:, 0], "j2": top[:, 1],
                "gi": h.argmax(1), "mu0": U(L, -.3, .3, g), "ls0": U(L, -.3, .3, g)}

    def init(self, inst):
        return torch.stack([inst["mu0"], inst["ls0"]], -1)

    def draw(self, L, g):
        return {"eps": torch.randn(L, self.B, generator=g, device=DEV)}

    def reward(self, a, inst):
        h, c, w = (inst[k].unsqueeze(1) for k in "hcw")
        return (h * torch.exp(-(a.unsqueeze(-1) - c) ** 2 / (2 * w * w))).sum(-1)

    def act(self, th, inst, nz):
        mu, ls = th[:, :1], th[:, 1:2]
        sig = ls.exp()
        eps = nz["eps"]
        a = mu + sig * eps
        r = self.reward(a, inst)
        s = torch.stack([eps / sig, eps * eps - 1], -1)
        gc = inst["c"].gather(1, inst["gi"][:, None])
        gw = inst["w"].gather(1, inst["gi"][:, None])
        return r, s, {"a": a, "ghit": ((a - gc).abs() < 2 * gw).float().mean(1)}

    def J(self, th, inst):
        mu, var = th[:, :1], torch.exp(2 * th[:, 1:2])
        h, c, w = inst["h"], inst["c"], inst["w"]
        return (h * w / torch.sqrt(w * w + var) * torch.exp(-(mu - c) ** 2 / (2 * (w * w + var)))).sum(-1)

    def project(self, th):
        th[:, 0].clamp_(-10, 10)
        th[:, 1].clamp_(-7, 2)
        return th

    def wfeat(self, th):
        return th.unsqueeze(-1)

    def explore(self, th):
        return th[:, 1]

    def types(self):
        return torch.eye(2, device=DEV)

    def precond(self, th, g):
        return g * torch.stack([torch.exp(2 * th[:, 1]), torch.full_like(th[:, 1], .5)], -1)

    # top-K self-imitation (Toy 12 info arm)
    def sil(self, st, th, r, aux, K=64, alpha=0.1):
        a = aux["a"]
        if "a" not in st:
            st["a"] = torch.zeros(a.shape[0], K, device=DEV)
            st["r"] = torch.full((a.shape[0], K), -float("inf"), device=DEV)
        aa, rr = torch.cat([st["a"], a], 1), torch.cat([st["r"], r], 1)
        top = rr.topk(K, dim=1)
        st["r"], st["a"] = top.values, aa.gather(1, top.indices)
        wgt = torch.softmax(st["r"] / alpha, 1)
        mu, sig = th[:, :1], th[:, 1:2].exp()
        z = (st["a"] - mu) / sig
        return torch.stack([(wgt * z / sig).sum(1), (wgt * (z * z - 1)).sum(1)], -1)


class P2:
    """10-arm softmax, reward noise 0.3. Hidden arms start at a very low logit."""
    name, P, NT, B, N, eta0, K, sd = "p2", 10, 1, 8, 200, 0.3, 10, 0.3
    TRAIN = {"hidden-best": .5, "hidden-bad": .25, "no-hidden": .25}
    OOD = {"deep-hidden": 1 / 3, "two-hidden": 1 / 3, "small-gap": 1 / 3}
    FAM = ["hidden-best", "hidden-bad", "no-hidden", "deep-hidden", "two-hidden", "small-gap"]

    def instances(self, L, g, split, diff=1.0):
        fams = self.TRAIN if split != "ood" else self.OOD
        names = list(fams)
        fid = torch.multinomial(torch.tensor(list(fams.values()), device=DEV), L, True, generator=g)
        fam = torch.tensor([self.FAM.index(n) for n in names], device=DEV)[fid]
        K = self.K
        best = U(L, .9, 1.1, g)
        gap = torch.where(fam == 5, U(L, .05, .1, g), U(L, .12, .3, g))
        dec = best - gap
        rest = .1 + (dec - .15 - .1).unsqueeze(1) * torch.rand(L, K - 2, generator=g, device=DEV)
        mu_sorted = torch.cat([best[:, None], dec[:, None], rest], 1)  # slot 0 best, 1 decoy, 2.. rest
        lg = torch.zeros(L, K, device=DEV)
        hid = -U(L, 3, 5, g)
        bad = .1 + .3 * torch.rand(L, generator=g, device=DEV)
        f = lambda n: fam == self.FAM.index(n)
        lg[:, 0] = torch.where(f("hidden-best") | f("two-hidden") | f("small-gap"), hid, lg[:, 0])
        lg[:, 0] = torch.where(f("deep-hidden"), -U(L, 5, 6.5, g), lg[:, 0])
        hb = f("hidden-bad") | f("two-hidden")
        mu_sorted[:, 2] = torch.where(hb, bad, mu_sorted[:, 2])
        lg[:, 2] = torch.where(hb, -U(L, 3, 5, g), lg[:, 2])
        perm = torch.rand(L, K, generator=g, device=DEV).argsort(1)
        MU = torch.empty_like(mu_sorted).scatter_(1, perm, mu_sorted)
        LG = torch.empty_like(lg).scatter_(1, perm, lg)
        top = MU.sort(1, descending=True).values
        return {"MU": MU, "lg0": LG, "fam": fam, "jstar": top[:, 0], "j2": top[:, 1], "gi": MU.argmax(1)}

    def init(self, inst):
        return inst["lg0"].clone()

    def draw(self, L, g):
        return {"u": torch.rand(L, self.B, generator=g, device=DEV),
                "z": torch.randn(L, self.B, generator=g, device=DEV)}

    def act(self, th, inst, nz):
        pi = torch.softmax(th, -1)
        cdf = pi.cumsum(-1)
        a = (nz["u"].unsqueeze(-1) > cdf.unsqueeze(1)).sum(-1).clamp(max=self.K - 1)
        r = inst["MU"].gather(1, a) + self.sd * nz["z"]
        if "force" in nz:
            a[:, 0] = nz["force"]
            r = inst["MU"].gather(1, a) + self.sd * nz["z"]
        oh = F.one_hot(a, self.K).float()
        s = oh - pi.unsqueeze(1)
        return r, s, {"a": a, "oh": oh, "ghit": (a == inst["gi"][:, None]).float().mean(1)}

    def J(self, th, inst):
        return (torch.softmax(th, -1) * inst["MU"]).sum(-1)

    def project(self, th):
        th = th - th.mean(-1, keepdim=True)
        return th.clamp(-30, 30)

    def wfeat(self, th):
        return torch.log_softmax(th, -1).clamp(min=-30).unsqueeze(-1) / 10

    def explore(self, th):
        lp = torch.log_softmax(th, -1)
        return -(lp.exp() * lp).sum(-1)

    def types(self):
        return torch.ones(10, 1, device=DEV)

    def precond(self, th, g):
        pi = torch.softmax(th, -1)
        Fm = torch.diag_embed(pi) - pi.unsqueeze(-1) * pi.unsqueeze(-2) + 1e-3 * torch.eye(self.K, device=DEV)
        return torch.linalg.solve_ex(Fm, g)[0]

    def sil(self, st, th, r, aux, alpha=0.05):
        oh = aux["oh"]
        if "n" not in st:
            st["n"], st["s"] = torch.zeros_like(th), torch.zeros_like(th)
        st["n"] += oh.sum(1)
        st["s"] += (oh * r.unsqueeze(-1)).sum(1)
        n = st["n"]
        tl = torch.where(n > 0, st["s"] / n.clamp(min=1) / alpha, torch.full_like(n, -float("inf")))
        return torch.softmax(tl, -1) - torch.softmax(th, -1)


PROBS = {"p1": P1, "p2": P2}


def rep(inst, n):
    return {k: v.repeat(n, *[1] * (v.dim() - 1)) for k, v in inst.items()}


# ---------------------------------------------------------------- learned rule
H, E, D1, HP = 16, 8, 32, 8


def spec(NT):
    gin = E + NT + 4
    return [("hp_w", (H, HP)), ("hp_b", (HP,)), ("m1s", (4, D1)), ("m1c", (HP + 2 + NT, D1)), ("m1b", (D1,)),
            ("m2", (D1, D1)), ("m2b", (D1,)), ("m3", (D1, 1 + E)), ("m3b", (1 + E,)),
            ("gx", (gin, 3 * H)), ("gh", (H, 3 * H)), ("gb", (3 * H,)), ("ho", (H + 2, 2)), ("hob", (2,))]


def init_phi(NT, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    parts = []
    for n, s in spec(NT):
        if n in ("m3", "m3b", "ho", "hob") or n.endswith("b"):
            parts.append(torch.zeros(s, device=DEV).flatten())
        else:
            parts.append((torch.randn(s, generator=g, device=DEV) / math.sqrt(s[0])).flatten())
    return torch.cat(parts)


def unflat(flat, NT):
    """flat (Pop, D) -> dict of (Pop, *shape)."""
    out, i = {}, 0
    for n, s in spec(NT):
        k = math.prod(s)
        out[n] = flat[:, i:i + k].view(flat.shape[0], *s)
        i += k
    return out


def mm(x, Wt):
    Pop = Wt.shape[0]
    sh = x.shape
    return torch.bmm(x.reshape(Pop, -1, sh[-1]), Wt).view(*sh[:-1], Wt.shape[-1])


def addb(x, b):
    return x + b.view(b.shape[0], *([1] * (x.dim() - 2)), b.shape[-1])


def rule_step(Wd, typ, h, prev, s, r, eta0):
    """h (Pop,K,P,H) prev (Pop,K,P) s (Pop,K,B,P) r (Pop,K,B) -> step (Pop,K,P), h', prev'."""
    Pop, K, B, P = s.shape
    rms = s.pow(2).mean(2).clamp_min(1e-12).sqrt()
    sh = (s / rms.unsqueeze(2)).transpose(2, 3)  # Pop,K,P,B
    adv = loo(r)
    rs = r.unsqueeze(2).expand_as(sh)
    ad = adv.unsqueeze(2).expand_as(sh)
    lr_ = (rms.log() / 5).clamp(-3, 3)
    hp = torch.tanh(addb(mm(h, Wd["hp_w"]), Wd["hp_b"]))
    ty = typ.expand(Pop, K, P, typ.shape[-1])
    ctx = torch.cat([hp, lr_.unsqueeze(-1), ty, prev.unsqueeze(-1)], -1)
    z = mm(torch.stack([sh, rs, ad, sh * ad], -1), Wd["m1s"]) + addb(mm(ctx, Wd["m1c"]), Wd["m1b"]).unsqueeze(-2)
    z = torch.tanh(addb(mm(torch.tanh(z), Wd["m2"]), Wd["m2b"]))
    o = addb(mm(z, Wd["m3"]), Wd["m3b"])
    w = ad + o[..., 0]
    Gh = (w * sh).mean(-1)
    G = Gh * rms
    m = o[..., 1:].mean(-2)
    rm = r.mean(-1)[:, :, None, None].expand(Pop, K, P, 1)
    rsd = r.std(-1)[:, :, None, None].expand(Pop, K, P, 1)
    gin = torch.cat([m, Gh.unsqueeze(-1), lr_.unsqueeze(-1), ty, rm, rsd], -1)
    gx = addb(mm(gin, Wd["gx"]), Wd["gb"])
    gh = mm(h, Wd["gh"])
    xr, xz, xn = gx.chunk(3, -1)
    hr, hz, hn = gh.chunk(3, -1)
    rg, zg = torch.sigmoid(xr + hr), torch.sigmoid(xz + hz)
    h2 = (1 - zg) * torch.tanh(xn + rg * hn) + zg * h
    ho = addb(mm(torch.cat([h2, Gh.unsqueeze(-1), lr_.unsqueeze(-1)], -1), Wd["ho"]), Wd["hob"])
    u, v = ho[..., 0], ho[..., 1]
    step = torch.exp((math.log(eta0) + v).clamp(-14, 3)) * (G + u * rms)
    return step.clamp(-3, 3), h2, torch.tanh(Gh + u)


def lifetime(prob, flat, inst, N, seed, nomem=False, ablate=False, rec=None, inject=None):
    """Run Pop rules (flat (Pop,D)) on the K instances in inst (shared across Pop, CRN). Returns J_N/J*, mean_t J/J*.
    rec: dict to fill with diagnostics (Pop must be 1)."""
    Pop, K, P = flat.shape[0], inst["jstar"].shape[0], prob.P
    Wd = unflat(flat, prob.NT)
    ir = rep(inst, Pop)
    typ = prob.types()
    th = prob.init(ir)
    h = torch.zeros(Pop, K, P, H, device=DEV)
    prev = torch.zeros(Pop, K, P, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(seed)
    js = ir["jstar"]
    Jsum = torch.zeros(Pop * K, device=DEV)
    for t in range(N):
        nz = rep(prob.draw(K, g), Pop)
        if inject is not None:
            inject(t, th, nz, ir)
        r, s, aux = prob.act(th, ir, nz)
        if nomem or ablate:
            h, prev = torch.zeros_like(h), torch.zeros_like(prev)
        if rec is not None:
            rec["hook"](t, th, h, prev, r, s, aux)
        step, h, prev = rule_step(Wd, typ, h, prev, s.view(Pop, K, *s.shape[1:]), r.view(Pop, K, -1), prob.eta0)
        th = prob.project(th + step.view(Pop * K, P))
        th = torch.nan_to_num(th)
        Jt = prob.J(th, ir) / js
        Jsum += Jt
        if rec is not None:
            rec["post"](t, th, step.view(Pop * K, P), Jt, h)
    return Jt.view(Pop, K), (Jsum / N).view(Pop, K)


# ---------------------------------------------------------------- ES trainer (A, B, An)
def train_es(prob, obj, seed, gens, pairs, K, sig, lr, log, curr0=1.0):
    D = sum(math.prod(s) for _, s in spec(prob.NT))
    phi = init_phi(prob.NT, seed)
    m_, v_ = torch.zeros(D, device=DEV), torch.zeros(D, device=DEV)
    gv = torch.Generator(device=DEV).manual_seed(10_000 + seed)
    val = prob.instances(1024, gv, "train")
    ge = torch.Generator(device=DEV).manual_seed(20_000 + seed)
    best, best_phi, steps = -1e9, phi.clone(), 0
    t0 = time.time()
    for it in range(gens + 1):
        if it % 20 == 0 or it == gens:
            JA, JB = lifetime(prob, phi[None], val, prob.N, 777)
            fv = (JA if obj in ("A", "An") else JB).mean().item()
            nm = obj == "An"
            if nm:
                JA, JB = lifetime(prob, phi[None], val, prob.N, 777, nomem=True)
                fv = JA.mean().item()
            if fv > best:
                best, best_phi = fv, phi.clone()
            log(dict(it=it, valA=JA.mean().item(), valB=JB.mean().item(), best=best, steps=steps,
                     sec=round(time.time() - t0, 1)))
            if it == gens:
                break
        eps = torch.randn(pairs, D, generator=ge, device=DEV)
        mem = torch.cat([phi + sig * eps, phi - sig * eps])
        inst = prob.instances(K, ge, "train", diff=min(1.0, curr0 + (1 - curr0) * it / (0.5 * gens)))
        JA, JB = lifetime(prob, mem, inst, prob.N, 1_000_000 + it, nomem=(obj == "An"))
        f = (JA if obj in ("A", "An") else JB).mean(1)
        f = torch.nan_to_num(f, nan=-1.0)
        rk = f.argsort().argsort().float()
        u = rk / (2 * pairs - 1) - 0.5
        grad = ((u[:pairs] - u[pairs:]).unsqueeze(1) * eps).sum(0) / (2 * pairs * sig)
        m_ = 0.9 * m_ + 0.1 * grad
        v_ = 0.999 * v_ + 0.001 * grad * grad
        phi = phi + lr * (m_ / (1 - 0.9 ** (it + 1))) / ((v_ / (1 - 0.999 ** (it + 1))).sqrt() + 1e-8) - lr * 1e-3 * phi
        steps += 2 * pairs * K * prob.N
    return best_phi, phi, steps


# ---------------------------------------------------------------- C: TD-trained W + one-step dW ascent
class WNet(torch.nn.Module):
    """W(learner state): deep set over coordinates of [theta feature, h, prev, type], plus [EMA batch reward, t/N]."""

    def __init__(self, NT, Fw):
        super().__init__()
        self.enc = torch.nn.Sequential(torch.nn.Linear(Fw + H + 1 + NT, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64),
                                       torch.nn.Tanh())
        self.out = torch.nn.Sequential(torch.nn.Linear(128 + 2, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))

    def forward(self, wf, h, prev, typ, rbar, tn):
        L, P = wf.shape[:2]
        x = torch.cat([wf, h, prev.unsqueeze(-1), typ.expand(L, P, typ.shape[-1])], -1)
        e = self.enc(x)
        return self.out(torch.cat([e.mean(1), e.max(1).values, rbar.unsqueeze(-1), tn.unsqueeze(-1)], -1)).squeeze(-1)


def train_c(prob, seed, budget, M, lam, log, val_every, w_frac=0.5, pol_steps=8, pol_mb=4096, plr=2e-4, curr0=1.0):
    torch.manual_seed(seed)
    phi = init_phi(prob.NT, seed).clone().requires_grad_()
    popt = torch.optim.Adam([phi], lr=plr)
    W = WNet(prob.NT, 1).to(DEV)
    wopt = torch.optim.Adam(W.parameters(), lr=1e-3)
    typ = prob.types()
    N, P = prob.N, prob.P
    gv = torch.Generator(device=DEV).manual_seed(10_000 + seed)
    val = prob.instances(1024, gv, "train")
    ge = torch.Generator(device=DEV).manual_seed(30_000 + seed)
    best, best_phi, steps, it, next_val = -1e9, phi.detach().clone(), 0, 0, 0
    t0 = time.time()
    while True:
        if steps >= next_val or steps >= budget:
            next_val += val_every
            JA, JB = lifetime(prob, phi.detach()[None], val, N, 777)
            fv = JA.mean().item()
            if fv > best:
                best, best_phi = fv, phi.detach().clone()
            log(dict(it=it, valA=fv, valB=JB.mean().item(), best=best, steps=steps, sec=round(time.time() - t0, 1)))
            if steps >= budget:
                break
        # 1. rollout with current rule, store states
        inst = prob.instances(M, ge, "train", diff=min(1.0, curr0 + (1 - curr0) * steps / (0.5 * budget)))
        Wd = unflat(phi.detach()[None], prob.NT)
        th = prob.init(inst)
        h = torch.zeros(1, M, P, H, device=DEV)
        prev = torch.zeros(1, M, P, device=DEV)
        rbar = torch.zeros(M, device=DEV)
        S = {"th": [], "h": [], "prev": [], "rbar": []}
        for t in range(N):
            for k, v in (("th", th), ("h", h[0]), ("prev", prev[0]), ("rbar", rbar)):
                S[k].append(v)
            r, s, _ = prob.act(th, inst, prob.draw(M, ge))
            step, h, prev = rule_step(Wd, typ, h, prev, s[None], r[None], prob.eta0)
            th = torch.nan_to_num(prob.project(th + step[0]))
            rbar = 0.9 * rbar + 0.1 * r.mean(1)
        JN = prob.J(th, inst) / inst["jstar"]
        S = {k: torch.stack(v) for k, v in S.items()}  # (N, M, ...)
        steps += M * N
        tn = (torch.arange(N, device=DEV).float() / N)[:, None].expand(N, M)

        def Wof(sl):
            return W(prob.wfeat(S["th"][sl].flatten(0, 1)), S["h"][sl].flatten(0, 1), S["prev"][sl].flatten(0, 1), typ,
                     S["rbar"][sl].flatten(0, 1), tn[sl].flatten(0, 1))

        # 2. TD(lambda) targets in learner time, terminal J(theta_N)
        with torch.no_grad():
            Wv = torch.cat([Wof(slice(i, i + 25)) for i in range(0, N, 25)]).view(N, M)
            G = torch.empty(N, M, device=DEV)
            nxt_G, nxt_W = JN, JN
            for t in range(N - 1, -1, -1):
                G[t] = (1 - lam) * nxt_W + lam * nxt_G
                nxt_G, nxt_W = G[t], Wv[t]
        idx_all = torch.randperm(N * M, device=DEV)[:int(w_frac * N * M)]
        with torch.enable_grad():
            for _ in range(1):
                for j in range(0, idx_all.numel(), 8192):
                    ix = idx_all[j:j + 8192]
                    tt, mm_ = ix // M, ix % M
                    pred = W(prob.wfeat(S["th"][tt, mm_]), S["h"][tt, mm_], S["prev"][tt, mm_], typ, S["rbar"][tt, mm_],
                             tt.float() / N)
                    loss = (pred - G[tt, mm_]).pow(2).mean()
                    wopt.zero_grad()
                    loss.backward()
                    wopt.step()
            # 3. one-step dW ascent from on-policy states with fresh data
            for _ in range(pol_steps):
                ix = torch.randint(0, N * M, (pol_mb,), device=DEV, generator=ge)
                tt, mm_ = ix // M, ix % M
                sub = {k: v[mm_] for k, v in inst.items()}
                th0 = S["th"][tt, mm_]
                r, s, _ = prob.act(th0, sub, prob.draw(pol_mb, ge))
                Wd = unflat(phi[None], prob.NT)
                step, h2, pv2 = rule_step(Wd, typ, S["h"][tt, mm_][None], S["prev"][tt, mm_][None], s[None], r[None],
                                          prob.eta0)
                th1 = prob.project(th0 + step[0])
                rb1 = 0.9 * S["rbar"][tt, mm_] + 0.1 * r.mean(1)
                last = tt == N - 1
                Wn = W(prob.wfeat(th1), h2[0], pv2[0], typ, rb1, (tt + 1).float() / N)
                Jn = prob.J(th1, sub) / sub["jstar"]
                val1 = torch.where(last, Jn, Wn)
                popt.zero_grad()
                (-val1.mean()).backward()
                torch.nn.utils.clip_grad_norm_([phi], 1.0)
                popt.step()
                W.zero_grad()
                steps += 3 * pol_mb
        it += 1
        if it % 10 == 0:
            log(dict(it=it, w_loss=loss.item(), JN=JN.mean().item(), W0=Wv[0].mean().item(),
                     resid_last=(Wv[-1] - JN).pow(2).mean().sqrt().item()))
    return best_phi, phi.detach(), steps, W


# ---------------------------------------------------------------- hand baselines
LRS = [10 ** e for e in torch.arange(-3.5, 1.01, 0.5).tolist()]


def run_hand(prob, kind, lr, inst, N, seed, ckpts=()):
    L = inst["jstar"].shape[0]
    th = prob.init(inst)
    g = torch.Generator(device=DEV).manual_seed(seed)
    lr = lr.view(L, 1)
    st, m, v, sil = {}, torch.zeros_like(th), torch.zeros_like(th), {}
    Jsum = torch.zeros(L, device=DEV)
    out = {}
    for t in range(N):
        r, s, aux = prob.act(th, inst, prob.draw(L, g))
        gr = (loo(r).unsqueeze(-1) * s).mean(1)
        if kind.startswith("sil"):
            gr = prob.sil(sil, th, r, aux)
        if kind in ("sgd", "sil_sgd"):
            d = lr * gr
        elif kind == "ng":
            d = lr * prob.precond(th, gr)
        elif kind in ("adam", "sil_adam"):
            m = 0.9 * m + 0.1 * gr
            v = 0.999 * v + 0.001 * gr * gr
            d = lr * (m / (1 - .9 ** (t + 1))) / ((v / (1 - .999 ** (t + 1))).sqrt() + 1e-8)
        elif kind == "lion":
            d = lr * torch.sign(0.9 * m + 0.1 * gr)
            m = 0.99 * m + 0.01 * gr
        th = torch.nan_to_num(prob.project(th + d))
        Jt = prob.J(th, inst) / inst["jstar"]
        Jsum += Jt
        if t + 1 in ckpts:
            out[t + 1] = (Jt.clone(), (Jsum / (t + 1)).clone(), th.clone())
    return Jt, Jsum / N, out


def summarize(Jn, Jmid, th, prob, inst):
    succ = (Jn * inst["jstar"] > 0.5 * (inst["jstar"] + inst["j2"])).float()
    se = lambda x: (x.std() / math.sqrt(x.numel())).item()
    res = {"J": Jn.mean().item(), "J_se": se(Jn), "succ": succ.mean().item(), "succ_se": se(succ),
           "Jmid": Jmid.mean().item(), "Jmid_se": se(Jmid), "fam": {}}
    for k, n in enumerate(prob.FAM):
        msk = inst["fam"] == k
        if msk.any():
            res["fam"][n] = {"J": Jn[msk].mean().item(), "J_se": se(Jn[msk]), "succ": succ[msk].mean().item(),
                             "succ_se": se(succ[msk]), "n": int(msk.sum())}
    return res


def stage_hand(prob, args):
    gt = torch.Generator(device=DEV).manual_seed(5)
    tune = prob.instances(512, gt, "train")
    gs = torch.Generator(device=DEV).manual_seed(6)
    tests = {"id": prob.instances(4096, gs, "train"), "ood": prob.instances(4096, gs, "ood")}
    res = {}
    kinds = ["sgd", "adam", "lion", "ng", "sil_sgd", "sil_adam"]
    for kind in kinds:
        G = len(LRS)
        inst = rep(tune, G)
        lr = torch.tensor(LRS, device=DEV).repeat_interleave(512)
        Jn, _, _ = run_hand(prob, kind, lr, inst, prob.N, 11)
        sc = Jn.view(G, 512).mean(1)
        bi = int(sc.argmax())
        res[kind] = {"lr": LRS[bi], "tune": sc.tolist()}
        for nm, ti in tests.items():
            L = ti["jstar"].shape[0]
            _, _, out = run_hand(prob, kind, torch.full((L,), LRS[bi], device=DEV), ti, 2 * prob.N, 12,
                                 ckpts=(prob.N, 2 * prob.N))
            res[kind][nm] = {str(n): summarize(o[0], o[1], o[2], prob, ti) for n, o in out.items()}
        print(kind, res[kind]["lr"], {nm: res[kind][nm][str(prob.N)]["succ"] for nm in tests}, flush=True)
    return res


# ---------------------------------------------------------------- evaluation of learned rules
def ridge_r2(X, y, lam=1e-2):
    n = X.shape[0]
    tr, te = slice(0, n // 2), slice(n // 2, n)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xs = torch.cat([(X - mu) / sd, torch.ones(n, 1, device=DEV)], 1)
    A = Xs[tr].T @ Xs[tr] + lam * n / 2 * torch.eye(Xs.shape[1], device=DEV)
    w = torch.linalg.solve(A, Xs[tr].T @ y[tr])
    pred = Xs[te] @ w
    return (1 - (pred - y[te]).pow(2).mean() / y[te].var().clamp_min(1e-12)).item(), pred


def fit_r2(feats, y):
    """Least-squares fit of y on each feature alone (with scale) and on all; pooled. R^2."""
    out = {}
    for k, f in feats.items():
        ok = torch.isfinite(f) & torch.isfinite(y)
        f_, y_ = f[ok], y[ok]
        X1 = torch.stack([f_, torch.ones_like(f_)], -1)
        w1 = torch.linalg.lstsq(X1, y_.unsqueeze(-1)).solution
        out[k] = round((1 - (y_ - (X1 @ w1).squeeze(-1)).pow(2).sum() / (y_ - y_.mean()).pow(2).sum()).item(), 3)
    X = torch.stack(list(feats.values()), -1)
    ok = torch.isfinite(X).all(-1) & torch.isfinite(y)
    X, y_ = X[ok], y[ok]
    X = torch.cat([X, torch.ones_like(X[:, :1])], 1)
    w = torch.linalg.lstsq(X, y_.unsqueeze(-1)).solution
    out["all"] = round((1 - (y_ - (X @ w).squeeze(-1)).pow(2).sum() / (y_ - y_.mean()).pow(2).sum()).item(), 3)
    return out


def eval_rule(prob, phi, tests, nomem=False):
    N = prob.N
    res = {}
    flat = phi[None]
    for nm, ti in tests.items():
        res[nm] = {}
        for ab in (False, True):
            if ab and nomem:
                continue
            JN, JmN = lifetime(prob, flat, ti, N, 4242, nomem=nomem, ablate=ab)
            J2, Jm2 = lifetime(prob, flat, ti, 2 * N, 4242, nomem=nomem, ablate=ab)
            key = "ablate" if ab else "full"
            res[nm][key] = {str(N): summarize(JN[0], JmN[0], None, prob, ti),
                            str(2 * N): summarize(J2[0], Jm2[0], None, prob, ti)}
            res[nm][key + "_JN"] = JN[0]
    for nm in tests:
        if "ablate_JN" in res[nm]:
            d = res[nm]["full_JN"] - res[nm]["ablate_JN"]
            res[nm]["ablate_drop"] = {"mean": d.mean().item(), "se": (d.std() / math.sqrt(d.numel())).item()}
    return res


def behaviour(prob, phi, ti, nomem=False):
    """Exploration / J / global-basin sampling over life; probes of h; data for interpretable fits."""
    N, P = prob.N, prob.P
    L = ti["jstar"].shape[0]
    R = min(512, L)
    T = sorted({N // 10, N // 4, N // 2, N - 1})
    curve = {k: torch.zeros(N, device=DEV) for k in ("explore", "J", "ghit")}
    snap = {}
    st = {"rbest": torch.full((L,), -1e9, device=DEV), "abest": torch.zeros(L, device=DEV),
          "n": torch.zeros(L, P, device=DEV), "s": torch.zeros(L, P, device=DEV)}
    st.update({k + "_prev": v.clone() for k, v in list(st.items())})
    fitd = {"th": [], "step": [], "r": [], "a": [], "s": []}

    def hook(t, th, h, prev, r, s, aux):
        curve["explore"][t] = prob.explore(th).mean()
        curve["ghit"][t] = aux["ghit"].mean()
        if prob.name == "p1":
            mx, ix = r.max(1)
            newb = mx > st["rbest"]
            st["abest_prev"], st["rbest_prev"] = st["abest"].clone(), st["rbest"].clone()
            st["abest"] = torch.where(newb, aux["a"].gather(1, ix[:, None])[:, 0], st["abest"])
            st["rbest"] = torch.maximum(st["rbest"], mx)
        else:
            st["n_prev"], st["s_prev"] = st["n"].clone(), st["s"].clone()
            st["rbest_prev"], st["abest_prev"] = st["rbest"], st["abest"]
            st["n"] += aux["oh"].sum(1)
            st["s"] += (aux["oh"] * r.unsqueeze(-1)).sum(1)
        fitd["th"].append(th[:R].clone()); fitd["r"].append(r[:R].clone()); fitd["a"].append(aux["a"][:R].clone())
        fitd["s"].append(s[:R].clone())
        if t in T:
            snap[t] = {"h": h[0].clone(), "prev": prev[0].clone(), "th": th.clone(),
                       **{k[:-5]: v.clone() for k, v in st.items() if k.endswith("_prev")}}

    def post(t, th, step, Jt, h):
        curve["J"][t] = Jt.mean()
        fitd["step"].append(step[:R].clone())

    lifetime(prob, phi[None], ti, N, 999, nomem=nomem, rec={"hook": hook, "post": post})
    out = {"curve": {k: [round(x, 4) for x in v[[0, N // 20, N // 10, N // 5, N // 2, N - 1]].tolist()]
                     for k, v in curve.items()},
           "curve_t": [1, N // 20, N // 10, N // 5, N // 2, N]}
    # probes
    pr = {}
    for t, sn in snap.items():
        th = sn["th"]
        if prob.name == "p1":
            mu = th[:, 0]
            Xh = torch.cat([sn["h"].flatten(1), sn["prev"]], 1)
            Xt = th
            far = (sn["rbest"] > ti["h"][:, 0] * 1.05).float()
            tg = {"abest_rel": sn["abest"] - mu, "rbest": sn["rbest"], "far_seen": far}
            row = {}
            for k, y in tg.items():
                r_t, _ = ridge_r2(Xt, y)
                r_b, _ = ridge_r2(torch.cat([Xt, Xh], 1), y)
                r_h, _ = ridge_r2(Xh, y)
                row[k] = {"theta": round(r_t, 3), "h": round(r_h, 3), "theta+h": round(r_b, 3)}
            pr[t + 1] = row
        else:
            n, s = sn["n"], sn["s"]
            ok = n > 0
            mean = torch.where(ok, s / n.clamp(min=1), torch.zeros_like(s))
            Xh = torch.cat([sn["h"], sn["prev"].unsqueeze(-1)], -1)  # L,P,H+1
            Xt = torch.log_softmax(th, -1).unsqueeze(-1)
            row = {}
            for k, y in {"arm_mean": mean, "arm_count": n.clamp(max=50).log1p()}.items():
                sel = ok.flatten() if k == "arm_mean" else torch.ones_like(ok.flatten())
                yy = y.flatten()[sel]
                r_t, _ = ridge_r2(Xt.flatten(0, 1)[sel], yy)
                r_b, _ = ridge_r2(torch.cat([Xt, Xh], -1).flatten(0, 1)[sel], yy)
                r_h, _ = ridge_r2(Xh.flatten(0, 1)[sel], yy)
                row[k] = {"theta": round(r_t, 3), "h": round(r_h, 3), "theta+h": round(r_b, 3)}
            pr[t + 1] = row
    out["probe"] = pr
    # interpretable fits of the learned step
    TH, ST, RR, AA, SS = (torch.stack(fitd[k]) for k in ("th", "step", "r", "a", "s"))  # (N,R,...)
    if prob.name == "p1":
        mu, sig = TH[..., 0:1], TH[..., 1:2].exp()
        adv = loo(RR)
        rb = RR.max(-1).values.cummax(0).values  # best reward seen through step t (inclusive)
        rb_prev = torch.cat([torch.full_like(rb[:1], -1e9), rb[:-1]])
        ia = RR.argmax(-1, keepdim=True)
        abest_t = AA.gather(-1, ia)[..., 0]
        # best-so-far action (inclusive)
        ab = abest_t.clone()
        for t in range(1, N):
            ab[t] = torch.where(rb[t] > rb[t - 1], abest_t[t], ab[t - 1])
        feats = {
            "pg": (adv * (AA - mu) / sig ** 2).mean(-1),
            "ng_pg": (adv * (AA - mu)).mean(-1),
            "sil_batch": (torch.softmax(RR / 0.1, -1) * (AA - mu)).sum(-1),
            "to_best_so_far": ab - mu[..., 0],
            "runmax_adv": ((RR - rb_prev.unsqueeze(-1)).clamp(min=0) * (AA - mu)).sum(-1),
        }
        y = ST[..., 0]
        out["fit_mu"] = {"early": fit_r2({k: v[:N // 4].flatten() for k, v in feats.items()}, y[:N // 4].flatten()),
                         "late": fit_r2({k: v[N // 4:].flatten() for k, v in feats.items()}, y[N // 4:].flatten())}
        ent = TH[..., 1]
        out["fit_logsig"] = fit_r2({"pg": (adv * (((AA - mu) / sig) ** 2 - 1)).mean(-1),
                                    "logsig": ent, "const": torch.ones_like(ent)}, ST[..., 1])
    else:
        pi = torch.softmax(TH, -1)
        oh = F.one_hot(AA, prob.K).float()
        adv = loo(RR)
        pg = (adv.unsqueeze(-1) * (oh - pi.unsqueeze(2))).mean(2)
        n = oh.sum(2).cumsum(0)
        s = (oh * RR.unsqueeze(-1)).sum(2).cumsum(0)
        Q = torch.where(n > 0, s / n.clamp(min=1), torch.zeros_like(s))
        Qc = torch.where(n > 0, Q - (pi * Q).sum(-1, keepdim=True), torch.zeros_like(Q))
        tl = torch.where(n > 0, Q / 0.05, torch.full_like(Q, -1e9))
        y = ST - ST.mean(-1, keepdim=True)
        feats = {"pg": pg, "ng_pg": pg / pi.clamp_min(1e-6), "Q_memory": Qc, "sil_Q": torch.softmax(tl, -1) - pi}
        feats = {k: v - v.mean(-1, keepdim=True) for k, v in feats.items()}
        out["fit_logit"] = {"early": fit_r2({k: v[:N // 4].flatten() for k, v in feats.items()}, y[:N // 4].flatten()),
                            "late": fit_r2({k: v[N // 4:].flatten() for k, v in feats.items()}, y[N // 4:].flatten())}
    return out


def impulse(prob, phi, ti, t0=10):
    """Inject one optimal sample at t0 (P1: action at the global peak; P2: the best arm with its mean reward)."""
    N = prob.N
    msk = ti["gi"] != (0 if prob.name == "p1" else -1)
    if prob.name == "p2":
        msk = ti["fam"] == 0
    sub = {k: v[msk] for k, v in ti.items()}
    L = sub["jstar"].shape[0]
    traj = {}

    def mk(tag, inj):
        traj[tag] = []

        def post(t, th, step, Jt, h):
            if t + 1 in (t0 + 1, t0 + 5, t0 + 20, t0 + 50, N):
                traj[tag].append((t + 1, th.clone(), h.clone(), Jt.clone()))

        def inject(t, th, nz, ir):
            if inj and t == t0:
                if prob.name == "p1":
                    gc = ir["c"].gather(1, ir["gi"][:, None])[:, 0]
                    nz["eps"][:, 0] = (gc - th[:, 0]) / th[:, 1].exp()
                else:
                    nz["force"] = ir["gi"]
                    nz["z"][:, 0] = 0
        return {"hook": lambda *a: None, "post": post}, inject

    for tag, inj in (("ctrl", False), ("inj", True)):
        rec, inject = mk(tag, inj)
        lifetime(prob, phi[None], sub, N, 31337, rec=rec, inject=inject)
    out = []
    for (t, th0, h0, J0), (_, th1, h1, J1) in zip(traj["ctrl"], traj["inj"]):
        if prob.name == "p1":
            gc = sub["c"].gather(1, sub["gi"][:, None])[:, 0]
            toward = torch.sign(gc - th0[:, 0])
            dpos = ((th1[:, 0] - th0[:, 0]) * toward)
        else:
            gi = sub["gi"][:, None]
            dpos = torch.log_softmax(th1, -1).gather(1, gi)[:, 0] - torch.log_softmax(th0, -1).gather(1, gi)[:, 0]
        thr = 0.5 * (sub["jstar"] + sub["j2"]) / sub["jstar"]
        out.append({"t": t, "dpos": round(dpos.median().item(), 4), "dpos_mean": round(dpos.mean().item(), 4),
                    "dh": round((h1 - h0).norm(dim=-1).mean().item(), 4),
                    "succ_ctrl": round((J0 > thr).float().mean().item(), 3),
                    "succ_inj": round((J1 > thr).float().mean().item(), 3)})
    return out


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if not torch.is_tensor(v)}
    if isinstance(x, list):
        return [jsonable(v) for v in x]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "hand", "eval"], required=True)
    ap.add_argument("--prob", choices=list(PROBS), default="p1")
    ap.add_argument("--obj", choices=["A", "B", "C", "An"], default="A")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gens", type=int, default=2000)
    ap.add_argument("--pairs", type=int, default=128)
    ap.add_argument("--K", type=int, default=48)
    ap.add_argument("--sig", type=float, default=0.06)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument("--c-rollout", type=int, default=8192)
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--curr0", type=float, default=1.0, help="initial curriculum difficulty (1 = none)")
    args = ap.parse_args()
    prob = PROBS[args.prob]()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        tag = f"{args.prob}_{args.obj}_s{args.seed}"
        logf = open(OUT / f"{tag}.log.jsonl", "w")

        def log(d):
            print(json.dumps(d), flush=True)
            logf.write(json.dumps(d) + "\n")
            logf.flush()

        if args.obj == "C":
            per_gen = 2 * args.pairs * args.K * prob.N
            best, last, steps, _ = train_c(prob, args.seed, args.gens * per_gen, args.c_rollout, args.lam, log,
                                           val_every=20 * per_gen, curr0=args.curr0)
        else:
            best, last, steps = train_es(prob, args.obj, args.seed, args.gens, args.pairs, args.K, args.sig, args.lr, log,
                                         curr0=args.curr0)
        torch.save({"best": best.cpu(), "last": last.cpu(), "steps": steps, "args": vars(args)}, OUT / f"{tag}.pt")
        log({"done": True, "learner_steps": steps})
    elif args.stage == "hand":
        res = stage_hand(prob, args)
        (OUT / f"{args.prob}_hand.json").write_text(json.dumps(jsonable(res), indent=1))
    else:
        gs = torch.Generator(device=DEV).manual_seed(6)
        tests = {"id": prob.instances(4096, gs, "train"), "ood": prob.instances(4096, gs, "ood")}
        res = {}
        for obj in ("A", "B", "C", "An"):
            for sd in [int(s) for s in args.seeds.split(",")]:
                f = OUT / f"{args.prob}_{obj}_s{sd}.pt"
                if not f.exists():
                    continue
                ck = torch.load(f)
                phi = ck["best"].to(DEV)
                nm = obj == "An"
                r = eval_rule(prob, phi, tests, nomem=nm)
                r["steps"] = ck["steps"]
                r["behaviour"] = behaviour(prob, phi, tests["id"], nomem=nm)
                if not nm:
                    r["impulse"] = impulse(prob, phi, tests["id"])
                res[f"{obj}_s{sd}"] = r
                print(obj, sd, {k: r[k]["full"][str(prob.N)]["succ"] for k in tests}, flush=True)
        # paired A-vs-B ablation-drop difference (per seed pairing, on identical test instances)
        for sd in [int(s) for s in args.seeds.split(",")]:
            a, b = res.get(f"A_s{sd}"), res.get(f"B_s{sd}")
            for nm in tests:
                for other in ("B", "C"):
                    o = res.get(f"{other}_s{sd}")
                    if a and o:
                        da = a[nm]["full_JN"] - a[nm]["ablate_JN"]
                        db = o[nm]["full_JN"] - o[nm]["ablate_JN"]
                        d = da - db
                        res.setdefault("ablate_diff", {})[f"A-{other}_s{sd}_{nm}"] = {
                            "mean": d.mean().item(), "se": (d.std() / math.sqrt(d.numel())).item()}
        (OUT / f"{args.prob}_eval.json").write_text(json.dumps(jsonable(res), indent=1))


if __name__ == "__main__":
    main()
