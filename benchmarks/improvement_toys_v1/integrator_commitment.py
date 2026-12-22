"""Toy 10: committed parameter-space tests vs per-step dithering on an integrating plant.

Plant x_{t+1} = a x_t + (1-a) u_t, x_0 = 0, u in [-1, 1] from a Beta-head MLP on (x, time-in-episode), episodes of T=200.
Reward r_t = f(x_{t+1}) + noise, f = near peak (height 1 at x=0) + far peak (height 3 at x=0.55), with a valley between them.
Final score J = sum_t f(x_{t+1}) of the final policy's MEAN action, noiseless, so exploration has no direct final cost.

Arms (each lifetime is independent; all configs and lifetimes are batched, lifetime j shares its init across configs):
  dither   streaming AC (TD(lambda) critic, score-trace actor, Adam), entropy coefficient tuned.
  fixed k  behavior params theta + beta * Sigma^1/2 z, z held for k steps (k=1 is per-step parameter dithering).
  emerg    same, z resampled when q * s0 >= 1. s0 = n^T Sigma n and q = sum_window (n.g_k)^2 / sigma_delta^2, with
           n = Sigma^1/2 z / |.|. The feature g is either the per-step score s ("s") or the plant-filtered score
           h_k = rho h_{k-1} + (1-rho) s_k ("h"), where rho is the learner's own least-squares fit of x_{k+1} on (x_k, u_k).
  kg       emerg, with the direction chosen among m candidates by the largest n^T Sigma n / (sigma^2 + n^T Sigma n),
           i.e. the largest s0.
Sigma is the inverse of the precision Lambda = lam0 + diag residual + B^T B. B is a Frequent Directions sketch (rank 8,
buffer 16) of the decayed accumulated score Fisher sum_k s_k s_k^T / sigma_delta^2 (horizon --hf; hf=0 gives the
prior only), and lam0 is a unit-information prior (EMA of the per-step diagonal Fisher). beta is set per hypothesis
so that the mean KL(pi_theta' || pi_theta) over 16 reference states from the last episode equals kappa nats/step.
Learning for every param arm is the ordinary stream AC update on theta: the score is taken at theta for actions
drawn from theta'. Gradient-equivalent to an ES-style credit of the held offset, without importance correction.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--stage", choices=["dither", "main", "controls", "retention", "diagnose", "selftest"], default="main")
p.add_argument("--a", type=float, nargs="+", default=[0.0, 0.9, 0.99])
p.add_argument("--lifetimes", type=int, default=128)
p.add_argument("--episodes", type=int, default=250)
p.add_argument("--T", type=int, default=200)
p.add_argument("--hidden", type=int, default=28)
p.add_argument("--noise", type=float, default=1.0)
p.add_argument("--lam", type=float, default=0.95)
p.add_argument("--lr-actor", type=float, default=3e-4)
p.add_argument("--lr-critic", type=float, default=1e-3)
p.add_argument("--ents", type=float, nargs="+", default=[0.0, 0.01, 0.03, 0.1, 0.3], help="dither stage sweep")
p.add_argument("--ent", type=float, default=0.03, help="entropy coefficient for every arm in the main stage")
p.add_argument("--kappas", type=float, nargs="+", default=[0.03, 0.1])
p.add_argument("--windows", type=int, nargs="+", default=[1, 10, 30, 100, 300])
p.add_argument("--hf", type=int, default=200, help="Fisher accumulation horizon (steps) for the main param arms")
p.add_argument("--hf-sens", type=int, nargs="+", default=[0, 1000], help="extra horizons for the emergent arms")
p.add_argument("--ref-states", type=int, default=16)
p.add_argument("--kg-m", type=int, default=4)
p.add_argument("--cap", type=int, default=4096)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--evals", type=int, default=10)
p.add_argument("--post-episodes", type=int, default=125, help="retention stage: episodes after the fork")
p.add_argument("--ret-set", choices=["default", "sghmc"], default="default",
               help="retention arms: the optimizer set of job 29676, or SGHMC vs Langevin vs lr x10 at matched update KL")
p.add_argument("--no-graph", action="store_true")
p.add_argument("--tag", default="")
ARGS = p.parse_args()
DEV = torch.device("cuda")
T, HID, R, RANK, BUF = ARGS.T, ARGS.hidden, ARGS.ref_states, 8, 16
C1, S1, H1, C2, S2, H2 = 0.0, 0.12, 1.0, 0.55, 0.18, 3.0
NBIN = 49  # window histogram: bin = floor(4 log2 c)


def f_reward(x):
    return H1 * torch.exp(-(x - C1) ** 2 / (2 * S1 * S1)) + H2 * torch.exp(-(x - C2) ** 2 / (2 * S2 * S2))


_g = torch.linspace(C1, C2, 10001, device=DEV)
X_VALLEY = _g[f_reward(_g).argmin()].item()


class Net:
    """2-H-H-out tanh MLP with a flat per-lifetime parameter vector and a hand-written single-sample backward."""

    def __init__(self, out):
        self.shapes = [("W1", (2, HID)), ("b1", (HID,)), ("W2", (HID, HID)), ("b2", (HID,)), ("W3", (HID, out)), ("b3", (out,))]
        self.offs, o = {}, 0
        for k, s in self.shapes:
            n = math.prod(s)
            self.offs[k] = (o, n, s)
            o += n
        self.p = o

    def views(self, th):
        return {k: th[..., o:o + n].reshape(*th.shape[:-1], *s) for k, (o, n, s) in self.offs.items()}

    def init(self, n, gen, out_scale):
        th = torch.zeros(n, self.p, device=DEV)
        v = self.views(th)
        for k, fan in (("W1", 2), ("W2", HID), ("W3", HID)):
            o, m, s = self.offs[k]
            scale = out_scale if k == "W3" else 1.0
            th[:, o:o + m] = torch.randn(n, m, device=DEV, generator=gen) * scale / math.sqrt(fan)
        return th

    def forward(self, th, X):  # th [L, p], X [L, R, 2] -> o [L, R, out]
        v = self.views(th)
        h1 = torch.tanh(torch.einsum("lri,lih->lrh", X, v["W1"]) + v["b1"][:, None])
        h2 = torch.tanh(torch.einsum("lri,lih->lrh", h1, v["W2"]) + v["b2"][:, None])
        return torch.einsum("lri,lih->lrh", h2, v["W3"]) + v["b3"][:, None], (X, h1, h2, v)

    def backward(self, cache, go):  # R == 1; go [L, K, out] -> d(go . o)/d theta [L, K, p]
        X, h1, h2, v = cache
        X, h1, h2 = X[:, 0], h1[:, 0], h2[:, 0]
        L, K = go.shape[:2]
        gW3 = torch.einsum("lh,lko->lkho", h2, go)
        ga2 = torch.einsum("lko,lho->lkh", go, v["W3"]) * (1 - h2 * h2)[:, None]
        gW2 = torch.einsum("lh,lkj->lkhj", h1, ga2)
        ga1 = torch.einsum("lkj,lhj->lkh", ga2, v["W2"]) * (1 - h1 * h1)[:, None]
        gW1 = torch.einsum("li,lkh->lkih", X, ga1)
        return torch.cat([gW1.reshape(L, K, -1), ga1, gW2.reshape(L, K, -1), ga2, gW3.reshape(L, K, -1), go], -1)


ACTOR, CRITIC = Net(2), Net(1)


def head(o):
    return 1 + F.softplus(o[..., 0]), 1 + F.softplus(o[..., 1])


def lnB(a, b):
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)


def beta_kl(a1, b1, a2, b2):  # KL(Beta(a1, b1) || Beta(a2, b2))
    return (lnB(a2, b2) - lnB(a1, b1) + (a1 - a2) * torch.digamma(a1) + (b1 - b2) * torch.digamma(b1)
            + (a2 - a1 + b2 - b1) * torch.digamma(a1 + b1))


def beta_entropy(a, b):
    return lnB(a, b) - (a - 1) * torch.digamma(a) - (b - 1) * torch.digamma(b) + (a + b - 2) * torch.digamma(a + b)


def head_grads(o, y):
    """d log Beta(y; a, b) / d o and d H / d o, stacked [L, 2, 2]."""
    a, b = head(o[:, 0])
    sa, sb = torch.sigmoid(o[:, 0, 0]), torch.sigmoid(o[:, 0, 1])
    dab = torch.digamma(a + b)
    da, db = torch.log(y) - torch.digamma(a) + dab, torch.log1p(-y) - torch.digamma(b) + dab
    t = (a + b - 2) * torch.polygamma(1, a + b)
    ha, hb = -(a - 1) * torch.polygamma(1, a) + t, -(b - 1) * torch.polygamma(1, b) + t
    return torch.stack([torch.stack([da * sa, db * sb], -1), torch.stack([ha * sa, hb * sb], -1)], 1)


def mean_action(th, X):
    a, b = head(ACTOR.forward(th, X)[0])
    return 2 * a / (a + b) - 1


@torch.no_grad()
def deterministic_eval(theta, a_vec):
    x = torch.zeros(theta.shape[0], device=DEV)
    J = torch.zeros_like(x)
    for t in range(T):
        X = torch.stack([x, torch.full_like(x, 2 * t / T - 1)], -1)[:, None]
        x = a_vec * x + (1 - a_vec) * mean_action(theta, X)[:, 0]
        J += f_reward(x)
    return J, x


def reference_J(a):
    """Best open-loop J by gradient ascent from a near start (u=0) and a far start (u=0.9)."""
    out = {}
    for name, u0 in (("near", 0.0), ("far", 0.9)):
        w = torch.full((T,), math.atanh(u0), device=DEV, requires_grad=True)
        opt = torch.optim.Adam([w], lr=0.03)
        for _ in range(1500):
            x, J = torch.zeros((), device=DEV), 0.0
            for t in range(T):
                x = a * x + (1 - a) * torch.tanh(w[t])
                J = J + f_reward(x)
            opt.zero_grad()
            (-J).backward()
            opt.step()
        out[name] = J.item()
    return out


# ----------------------------------------------------------------------------------------------- configs
def build_configs():
    cfgs = []
    if ARGS.stage == "dither":
        for a in ARGS.a:
            for e in ARGS.ents:
                cfgs.append(dict(arm="dither", a=a, ent=e))
        return cfgs
    if ARGS.stage == "controls":
        return control_configs()
    for a in ARGS.a:
        cfgs.append(dict(arm="dither", a=a, ent=ARGS.ent))
    later = []
    for a in ARGS.a:
        for kap in ARGS.kappas:
            for k in ARGS.windows:
                cfgs.append(dict(arm=f"fixed{k}", a=a, ent=ARGS.ent, kappa=kap, k=k, hf=ARGS.hf))
            for feat in ("s", "h"):
                for hf in [ARGS.hf] + ARGS.hf_sens:
                    cfgs.append(dict(arm=f"emerg_{feat}", a=a, ent=ARGS.ent, kappa=kap, feat=feat, hf=hf))
                later.append(dict(arm=f"kg_{feat}", a=a, ent=ARGS.ent, kappa=kap, feat=feat, hf=ARGS.hf, kg=True))
    return cfgs + later  # KG configs last so they form one contiguous slice


def control_configs():
    """Coordinator controls at one kappa: fixed windows, two emergent sources, and for each source an isotropic-direction
    twin (same rule, s0 still from the Fisher Sigma) and a random-duration twin (Fisher directions, lengths drawn online
    from the source's recent window-length histogram); plus temporally correlated action noise (OU 10, OU 100, pink)."""
    kap, cfgs = ARGS.kappas[0], []
    for a in ARGS.a:
        cfgs.append(dict(arm="dither", a=a, ent=ARGS.ent))
    for a in ARGS.a:
        base = dict(a=a, ent=ARGS.ent, kappa=kap)
        for k in ARGS.windows:
            cfgs.append(dict(base, arm=f"fixed{k}", k=k, hf=ARGS.hf))
        srcs = {"s": dict(base, arm="emerg_s", feat="s", hf=ARGS.hf), "h": dict(base, arm="emerg_h", feat="h", hf=0)}
        for f_, c in srcs.items():
            cfgs.append(c)
            cfgs.append(dict(c, arm=f"iso_{f_}", iso=True))
            cfgs.append(dict(c, arm=f"rand_{f_}", feat="s", rand=True, k=1, src_of=(a, f_)))
        for name, tau in (("ou10", 10), ("ou100", 100), ("pink", 0)):
            cfgs.append(dict(base, arm=name, act=True, tau=tau, hf=ARGS.hf))
    for c in cfgs:
        if "src_of" in c:
            a, f_ = c.pop("src_of")
            c["src"] = next(i for i, d in enumerate(cfgs) if d["a"] == a and d["arm"] == f"emerg_{f_}")
    return cfgs


def make_state(cfgs):
    Lc, n_cfg = ARGS.lifetimes, len(cfgs)
    L = Lc * n_cfg
    gen = torch.Generator(device=DEV).manual_seed(ARGS.seed)
    th0, ph0 = ACTOR.init(Lc, gen, 0.01), CRITIC.init(Lc, gen, 0.0)
    rep = lambda v: v.repeat(n_cfg, *([1] * (v.dim() - 1)))
    col = lambda key, default: torch.tensor([c.get(key, default) for c in cfgs for _ in range(Lc)], device=DEV, dtype=torch.float32)
    S = dict(theta=rep(th0), phi=rep(ph0))
    for k in ("theta", "phi"):
        S[k + "_m"], S[k + "_v"] = torch.zeros_like(S[k]), torch.zeros_like(S[k])
    S.update(e=torch.zeros_like(S["theta"]), ev=torch.zeros_like(S["phi"]), x=torch.zeros(L, device=DEV),
             t=torch.zeros((), device=DEV), k=torch.zeros((), device=DEV), a=col("a", 0.0), ent=col("ent", 0.0),
             sd2=torch.ones(L, device=DEV), visited_far=torch.zeros(L, dtype=torch.bool, device=DEV),
             kl_sum=torch.zeros(L, device=DEV), du_sum=torch.zeros(L, device=DEV), beta_sum=torch.zeros(L, device=DEV),
             cfg_id=torch.arange(n_cfg, device=DEV).repeat_interleave(Lc))
    is_param = [c["arm"] != "dither" for c in cfgs]
    n_d = sum(1 for c in is_param if not c)
    assert all(is_param[n_d:]), "dither configs must come first"
    NP = L - n_d * Lc
    meta = dict(L=L, Lc=Lc, n_cfg=n_cfg, P0=n_d * Lc, NP=NP)
    if NP:
        sl = slice(n_d * Lc, L)
        pc = [c for c in cfgs if c["arm"] != "dither"]
        pcol = lambda key, default: torch.tensor([c.get(key, default) for c in pc for _ in range(Lc)], device=DEV, dtype=torch.float32)
        hf = pcol("hf", 0)
        n_kg = sum(1 for c in pc if c.get("kg"))
        meta.update(KG0=NP - n_kg * Lc, NK=n_kg * Lc)
        pa = ACTOR.p
        S.update(kappa=pcol("kappa", 0.1), fixed_k=pcol("k", 0),
                 decay=torch.where(hf > 0, 1 - 1 / hf.clamp_min(1), torch.zeros_like(hf)),
                 d=torch.zeros(NP, pa, device=DEV), n=torch.zeros(NP, pa, device=DEV), s0=torch.ones(NP, device=DEV),
                 beta=torch.full((NP,), 1e-2, device=DEV), q=torch.zeros(NP, device=DEV), c=torch.zeros(NP, device=DEV),
                 flag=torch.ones(NP, dtype=torch.bool, device=DEV), h=torch.zeros(NP, pa, device=DEV),
                 rho=torch.zeros(NP, device=DEV), rls_A=torch.zeros(NP, 3, 3, device=DEV), rls_b=torch.zeros(NP, 3, device=DEV),
                 B=torch.zeros(NP, BUF, pa, device=DEV), diagacc=torch.zeros(NP, pa, device=DEV),
                 lam0_raw=torch.zeros(NP, pa, device=DEV), slot=torch.zeros((), dtype=torch.long, device=DEV),
                 Pinv=torch.ones(NP, pa, device=DEV), sqrtP=torch.ones(NP, pa, device=DEV), Bs=torch.zeros(NP, BUF, pa, device=DEV),
                 Cinv=torch.eye(BUF, device=DEV).repeat(NP, 1, 1), ref_x=torch.zeros(NP, R, device=DEV),
                 ref_buf=torch.zeros(NP, R, device=DEV), hist=torch.zeros(n_cfg * 3 * NBIN, device=DEV),
                 phase=torch.zeros((), dtype=torch.long, device=DEV), n_win=torch.zeros(NP, device=DEV),
                 len_sum=torch.zeros(NP, device=DEV), len_sq=torch.zeros(NP, device=DEV), caps=torch.zeros(NP, device=DEV))
        S["is_emerg"] = torch.tensor([c["arm"].startswith(("emerg", "kg", "iso")) for c in pc for _ in range(Lc)], device=DEV)
        S["feat_h"] = torch.tensor([c.get("feat") == "h" for c in pc for _ in range(Lc)], device=DEV)
        bcol = lambda key: torch.tensor([bool(c.get(key)) for c in pc for _ in range(Lc)], device=DEV)
        S.update(iso=bcol("iso"), rand=bcol("rand"), act=bcol("act"),
                 src=torch.tensor([c.get("src", 0) for c in pc for _ in range(Lc)], device=DEV),
                 src_hist=torch.zeros(n_cfg * NBIN, device=DEV), gain=torch.zeros(NP, device=DEV), kl_ema=S["kappa"].clone(),
                 xi_c=torch.zeros(NP, 10, device=DEV))
        # action noise: OU = one AR(1) component with time constant tau; pink = 10 equal-variance octaves, tau = 1..512
        j = torch.arange(10, device=DEV, dtype=torch.float32)
        rho_pink, w_pink = 1 - 1 / 2 ** j, torch.full((10,), 10 ** -0.5, device=DEV)
        rows_r, rows_w = [], []
        for c in pc:
            if c.get("act") and c["tau"] > 0:
                r_, w_ = torch.zeros(10, device=DEV), torch.zeros(10, device=DEV)
                r_[0], w_[0] = 1 - 1 / c["tau"], 1.0
            else:
                r_, w_ = rho_pink, w_pink
            rows_r += [r_] * Lc
            rows_w += [w_] * Lc
        S["xi_rho"], S["xi_w"] = torch.stack(rows_r), torch.stack(rows_w)
        S["ref_t"] = torch.linspace(0, T - 1, R, device=DEV).round()
    return S, meta


# ----------------------------------------------------------------------------------------------- Sigma machinery
def sig_mul(S, v, sl=slice(None)):
    """Sigma v by Woodbury on the snapshot; v [n, ..., p] with optional middle dims."""
    Pinv, Bs, Cinv = S["Pinv"][sl], S["Bs"][sl], S["Cinv"][sl]
    extra = v.dim() - 2
    Pi = Pinv.view(Pinv.shape[0], *([1] * extra), -1)
    w = Pi * v
    t = torch.einsum("lrp,l...p->l...r", Bs, w)
    sol = torch.einsum("lrs,l...s->l...r", Cinv, t)
    return w - Pi * torch.einsum("lrp,l...r->l...p", Bs, sol)


def sig_sample(S, shape_mid=(), sl=slice(None)):
    n = S["Pinv"][sl].shape[0]
    pa = ACTOR.p
    z1 = torch.randn(n, *shape_mid, pa, device=DEV)
    z2 = torch.randn(n, *shape_mid, BUF, device=DEV)
    sq = S["sqrtP"][sl].view(n, *([1] * len(shape_mid)), pa)
    return sig_mul(S, sq * z1 + torch.einsum("lrp,l...r->l...p", S["Bs"][sl], z2), sl)


@torch.no_grad()
def refresh_sigma(S, shrink):
    """Eager, every 8 steps: optional FD shrink of the live buffer, then snapshot P^-1, B, (I + B P^-1 B^T)^-1."""
    B = S["B"]
    if shrink:
        G = B @ B.transpose(1, 2)
        ev, U = torch.linalg.eigh(G.double())
        ev = ev.clamp_min(0)
        rows = (U.transpose(1, 2).double() @ B.double())  # row i has norm sqrt(ev_i)
        new_ev = (ev - ev[:, BUF - RANK - 1:BUF - RANK]).clamp_min(0)
        scale = torch.where(ev > 1e-30, (new_ev / ev.clamp_min(1e-30)).sqrt(), torch.zeros_like(ev))
        rows = (rows * scale[..., None]).float()
        B.zero_()
        B[:, :RANK] = rows[:, BUF - RANK:]
    k = S["k"].clamp_min(1)
    lam0 = S["lam0_raw"] / (1 - (1 - 1 / 200) ** k)
    lam0 = lam0 + 1e-2 * lam0.mean(-1, keepdim=True) + 1e-8
    P = lam0 + (S["diagacc"] - (B * B).sum(1)).clamp_min(0)
    S["Pinv"].copy_(1 / P)
    S["sqrtP"].copy_(P.sqrt())
    S["Bs"].copy_(B)
    C = torch.eye(BUF, device=DEV) + (B * S["Pinv"][:, None]) @ B.transpose(1, 2)
    S["Cinv"].copy_(torch.cholesky_inverse(torch.linalg.cholesky(C.double())).float())


@torch.no_grad()
def refresh_rho(S, P0):
    A = S["rls_A"] + 1e-4 * torch.eye(3, device=DEV)
    sol = torch.linalg.solve(A, S["rls_b"][..., None])[..., 0]
    S["rho"].copy_(sol[:, 0].clamp(0, 0.999))


def policy_ref(th, ref_x):  # mean KL helper inputs: th [n, p], ref_x [n, R]
    tau = (2 * torch.linspace(0, T - 1, R, device=DEV).round() / T - 1).expand_as(ref_x)
    return head(ACTOR.forward(th, torch.stack([ref_x, tau], -1))[0])


# ----------------------------------------------------------------------------------------------- one step
def step(S, meta):
    L, P0, NP = meta["L"], meta["P0"], meta["NP"]
    a_vec, t = S["a"], S["t"]
    x = S["x"]
    X = torch.stack([x, (2 * t / T - 1).expand(L)], -1)[:, None]
    theta = S["theta"]
    o, cache = ACTOR.forward(theta, X)
    al, be = head(o[:, 0])
    th_b = theta
    if NP:
        sl = slice(P0, L)
        thp = theta[sl]
        # candidate hypotheses (masked in below)
        d_new = sig_sample(S)
        if meta["NK"]:
            k0 = meta["KG0"]
            cand = sig_sample(S, (ARGS.kg_m,), slice(k0, NP))
            Sc = sig_mul(S, cand, slice(k0, NP))
            s0c = (cand * Sc).sum(-1) / (cand * cand).sum(-1)
            pick = s0c.argmax(-1)
            d_new = torch.cat([d_new[:k0], cand[torch.arange(cand.shape[0], device=DEV), pick]], 0)
        d_new = torch.where(S["iso"][:, None], torch.randn_like(d_new), d_new)  # isotropic-direction control
        Sd = sig_mul(S, d_new)
        dd = (d_new * d_new).sum(-1)
        s0_new, n_new = (d_new * Sd).sum(-1) / dd, d_new / dd.sqrt()[:, None]
        # beta: two secant steps on KL(beta) ~ beta^2 toward kappa, mean over reference states
        # warm start keeps |beta d| from the previous hypothesis (Sigma's scale moves with the evidence), then 4 secant steps
        a_r, b_r = policy_ref(thp, S["ref_x"])
        dn_prev = S["d"].norm(dim=-1)
        bt = torch.where(dn_prev > 0, S["beta"] * dn_prev / dd.sqrt(), S["beta"])
        for _ in range(4):
            ab, bb = policy_ref(thp + bt[:, None] * d_new, S["ref_x"])
            kl = beta_kl(ab, bb, a_r, b_r).mean(-1).clamp_min(1e-12)
            bt = bt * (S["kappa"] / kl).sqrt().clamp(0.01, 100)
        # no perturbation until the unit-information prior and the first sketch exist (k < BUF)
        active = S["k"] >= BUF
        flag = S["flag"]
        fl = flag[:, None]
        # window bookkeeping for the window that just ended
        ended = flag & (S["c"] > 0) & (S["k"] > BUF)
        cfg = S["cfg_id"][sl]
        b_idx = (4 * torch.log2(S["c"].clamp_min(1))).floor().long().clamp(0, NBIN - 1)
        S["hist"].index_add_(0, (cfg * 3 + S["phase"]) * NBIN + b_idx, ended.float())
        S["n_win"].add_(ended.float())
        S["len_sum"].add_(torch.where(ended, S["c"], 0))
        S["len_sq"].add_(torch.where(ended, S["c"] ** 2, 0))
        # random-duration control: draw the next length from the source's recent (horizon 5000 steps) window histogram
        S["src_hist"].mul_(1 - 1 / 5000).index_add_(0, cfg * NBIN + b_idx, ended.float())
        cdf = S["src_hist"].view(-1, NBIN)[S["src"]].cumsum(-1)
        bsel = torch.searchsorted(cdf, torch.rand(NP, 1, device=DEV) * cdf[:, -1:]).squeeze(-1).clamp(max=NBIN - 1)
        cont = 2 ** ((bsel + torch.rand(NP, device=DEV)) / 4)
        draw = torch.ceil(cont - 1e-6)
        draw = torch.where((4 * torch.log2(draw)).floor() == bsel, draw, torch.floor(cont)).clamp(1, ARGS.cap)
        draw = torch.where(cdf[:, -1] > 0, draw, torch.ones_like(draw))
        S["fixed_k"].copy_(torch.where(flag & S["rand"], draw, S["fixed_k"]))
        S["d"].copy_(torch.where(fl, d_new, S["d"]))
        S["n"].copy_(torch.where(fl, n_new, S["n"]))
        S["s0"].copy_(torch.where(flag, s0_new, S["s0"]))
        S["beta"].copy_(torch.where(flag, bt, S["beta"]))
        S["q"].masked_fill_(flag, 0)
        S["c"].masked_fill_(flag, 0)
        S["h"].masked_fill_(fl, 0)  # q only counts evidence gathered under the current offset
        # closed-loop scale: log-gain drives the EMA of realized per-step KL to kappa for every perturbation type
        gainf = torch.exp(S["gain"]) * active.float()
        th_b = torch.cat([theta[:P0], thp + (gainf * S["beta"] * (~S["act"]).float())[:, None] * S["d"]], 0)
        ob = ACTOR.forward(th_b, X)[0]
        S["xi_c"].mul_(S["xi_rho"]).add_((1 - S["xi_rho"] ** 2).sqrt() * torch.randn(NP, 10, device=DEV))
        amp = gainf * S["act"].float() * (S["xi_w"] * S["xi_c"]).sum(-1)
        ob = torch.cat([ob[:P0], ob[P0:] + torch.stack([amp, -amp], -1)[:, None]], 0)
        ab_, bb_ = head(ob[:, 0])
        kl_now = beta_kl(ab_, bb_, al, be)
        af = active.float()
        S["kl_ema"].mul_(1 - 0.01 * af).add_(0.01 * af * kl_now[sl])
        S["gain"].add_(0.003 * active.float() * (S["kappa"].log() - S["kl_ema"].clamp_min(1e-12).log())).clamp_(-8, 8)
        S["du_sum"][sl].add_((2 * ab_ / (ab_ + bb_) - 2 * al / (al + be))[sl].abs() * active.float())
        S["kl_sum"][sl].add_(kl_now[sl] * active.float())
        S["beta_sum"][sl].add_(S["beta"] * active.float())
    else:
        ab_, bb_ = al, be
    g1, g2 = torch._standard_gamma(ab_), torch._standard_gamma(bb_)
    y = (g1 / (g1 + g2)).clamp(1e-6, 1 - 1e-6)
    u = 2 * y - 1
    grads = ACTOR.backward(cache, head_grads(o, y))
    s, gH = grads[:, 0], grads[:, 1]
    x2 = a_vec * x + (1 - a_vec) * u
    r = f_reward(x2) + ARGS.noise * torch.randn(meta["Lc"], device=DEV).repeat(meta["n_cfg"])  # common reward noise per lifetime j
    S["visited_far"].logical_or_(x2 > X_VALLEY)
    # critic, V(x, t) = (T - t) * o_v
    ov, cv = CRITIC.forward(S["phi"], X)
    V = (T - t) * ov[:, 0, 0]
    X2 = torch.stack([x2, (2 * (t + 1) / T - 1).expand(L)], -1)[:, None]
    V2 = (T - t - 1) * CRITIC.forward(S["phi"], X2)[0][:, 0, 0]
    delta = r + V2 - V
    gV = CRITIC.backward(cv, torch.full((L, 1, 1), 1.0, device=DEV) * (T - t))[:, 0]
    S["ev"].mul_(ARGS.lam).add_(gV)
    S["e"].mul_(ARGS.lam).add_(s)
    S["k"].add_(1)
    for name, g, lr in (("phi", delta[:, None] * S["ev"], ARGS.lr_critic),
                        ("theta", delta[:, None] * S["e"] + S["ent"][:, None] * gH, ARGS.lr_actor)):
        m, v = S[name + "_m"], S[name + "_v"]
        m.mul_(0.9).add_(0.1 * g)
        v.mul_(0.999).add_(0.001 * g * g)
        mh, vh = m / (1 - 0.9 ** S["k"]), v / (1 - 0.999 ** S["k"])
        S[name].add_(lr * mh / (vh.sqrt() + 1e-8))
    S["sd2"].mul_(0.999).add_(0.001 * delta * delta)
    if NP:
        sl = slice(P0, L)
        sp = s[sl]
        sdn = S["sd2"][sl].sqrt()
        rho = S["rho"]
        S["h"].mul_(rho[:, None]).add_((1 - rho)[:, None] * sp)
        feat = torch.where(S["feat_h"][:, None], S["h"], sp)
        S["q"].add_((S["n"] * feat).sum(-1) ** 2 / S["sd2"][sl])
        row = sp / sdn[:, None]
        S["B"].index_copy_(1, S["slot"].view(1), row[:, None])
        dec = S["decay"]
        S["B"].mul_(dec.sqrt()[:, None, None])
        S["diagacc"].add_(row * row).mul_(dec[:, None])
        S["lam0_raw"].mul_(1 - 1 / 200).add_((1 / 200) * row * row)
        phi3 = torch.stack([x[sl], u[sl], torch.ones(NP, device=DEV)], -1)
        S["rls_A"].add_(phi3[:, :, None] * phi3[:, None, :])
        S["rls_b"].add_(phi3 * x2[sl][:, None])
        S["c"].add_(1)
        fixed = S["fixed_k"] > 0
        hit_cap = S["is_emerg"] & (S["c"] >= ARGS.cap)
        S["caps"].add_(hit_cap.float())
        new_flag = torch.where(fixed, S["c"] >= S["fixed_k"], S["is_emerg"] & ((S["q"] * S["s0"] >= 1) | hit_cap))
        S["flag"].copy_(new_flag | (S["k"] < BUF))
        # reference states: record x at the reference times of this episode
        S["ref_buf"].copy_(torch.where(S["ref_t"][None] == t, x[sl][:, None], S["ref_buf"]))
    # episode boundary
    done = t >= T - 1
    S["x"].copy_(torch.where(done, torch.zeros_like(x2), x2))
    keep = (~done).float()
    S["e"].mul_(keep)
    S["ev"].mul_(keep)
    if NP:
        S["h"].mul_(keep)
        S["ref_x"].copy_(torch.where(done, S["ref_buf"], S["ref_x"]))
    S["t"].copy_(torch.where(done, torch.zeros_like(t), t + 1))


# ----------------------------------------------------------------------------------------------- driver
def selftest():
    torch.manual_seed(0)
    n = 5
    th = ACTOR.init(n, torch.Generator(device=DEV).manual_seed(0), 1.0).requires_grad_()
    X = torch.randn(n, 1, 2, device=DEV)
    o, cache = ACTOR.forward(th, X)
    y = torch.rand(n, device=DEV).clamp(0.05, 0.95)
    a, b = head(o[:, 0])
    lp = torch.distributions.Beta(a, b).log_prob(y).sum()
    H = torch.distributions.Beta(a, b).entropy().sum()
    g_lp, = torch.autograd.grad(lp, th, retain_graph=True)
    g_H, = torch.autograd.grad(H, th)
    gm = ACTOR.backward(cache, head_grads(o.detach(), y))
    print("score grad err", (gm[:, 0] - g_lp).abs().max().item(), "scale", g_lp.abs().max().item())
    print("entropy grad err", (gm[:, 1] - g_H).abs().max().item(), "scale", g_H.abs().max().item())
    a2, b2 = a.detach() * 1.3, b.detach() * 0.8
    print("KL err", (beta_kl(a2, b2, a.detach(), b.detach())
                     - torch.distributions.kl_divergence(torch.distributions.Beta(a2, b2), torch.distributions.Beta(a.detach(), b.detach()))).abs().max().item())
    print("entropy err", (beta_entropy(a, b) - torch.distributions.Beta(a, b).entropy()).abs().max().item())
    # Woodbury and FD on a small random instance
    global ARGS
    S = dict(B=torch.randn(3, BUF, ACTOR.p, device=DEV) * 0.3, diagacc=torch.zeros(3, ACTOR.p, device=DEV),
             lam0_raw=torch.rand(3, ACTOR.p, device=DEV), k=torch.tensor(1e6, device=DEV),
             Pinv=torch.zeros(3, ACTOR.p, device=DEV), sqrtP=torch.zeros(3, ACTOR.p, device=DEV),
             Bs=torch.zeros(3, BUF, ACTOR.p, device=DEV), Cinv=torch.zeros(3, BUF, BUF, device=DEV))
    S["diagacc"] = (S["B"] ** 2).sum(1) + torch.rand(3, ACTOR.p, device=DEV)
    full = S["B"].transpose(1, 2) @ S["B"]
    refresh_sigma(S, shrink=False)
    P = 1 / S["Pinv"]
    Sigma = torch.linalg.inv((torch.diag_embed(P) + S["Bs"].transpose(1, 2) @ S["Bs"]).double()).float()
    v = torch.randn(3, ACTOR.p, device=DEV)
    print("woodbury rel err", ((sig_mul(S, v) - (Sigma @ v[..., None])[..., 0]).norm() / (Sigma @ v[..., None]).norm()).item())
    zs = sig_sample(S, (4000,))
    emp = torch.einsum("lmp,lmq->lpq", zs, zs) / 4000
    print("sample cov rel err (4000 draws)", ((emp - Sigma).norm() / Sigma.norm()).item())
    refresh_sigma(S, shrink=True)
    after = S["B"].transpose(1, 2) @ S["B"]
    ev_gap = torch.linalg.eigvalsh((full - after).double())
    print("FD: B^TB <= before (min eig of diff)", ev_gap.min().item(), "rank kept", (S["B"].norm(dim=-1) > 0).sum(-1).tolist())
    for a in (0.0, 0.9, 0.99):
        print("reference J", a, reference_J(a))


def main():
    cfgs = build_configs()
    S, meta = make_state(cfgs)
    L, NP = meta["L"], meta["NP"]
    N = ARGS.episodes * T
    print(f"configs {len(cfgs)}  lifetimes {L}  param {NP}  actor p {ACTOR.p}  critic p {CRITIC.p}  steps {N}  x_valley {X_VALLEY:.3f}", flush=True)
    graph = None

    def run_step():
        if graph is None:
            step(S, meta)
        else:
            graph.replay()

    if NP:
        refresh_sigma(S, False)
    if not ARGS.no_graph:
        snap = {k: v.clone() for k, v in S.items()}
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    step(S, meta)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                step(S, meta)
            graph = g
            print("cuda graph captured", flush=True)
        except Exception as ex:  # noqa: BLE001
            print("graph capture failed, running eager:", repr(ex)[:300], flush=True)
            graph = None
        finally:
            for k, v in snap.items():
                S[k].copy_(v)
            del snap
    curve = []
    eval_at = set(int(round(N * (i + 1) / ARGS.evals)) for i in range(ARGS.evals))
    t0 = time.time()
    with torch.no_grad():
        for it in range(N):
            if NP:
                S["slot"].fill_(it if it < BUF else RANK + (it - BUF) % RANK)
                S["phase"].fill_(min(2, 3 * it // N))
            run_step()
            if NP:
                if (it + 1) >= BUF and (it + 1 - BUF) % RANK == 0:
                    refresh_sigma(S, shrink=True)
                elif (it + 1) % RANK == 0:
                    refresh_sigma(S, shrink=False)
                if (it + 1) % T == 0:
                    refresh_rho(S, meta["P0"])
            if (it + 1) in eval_at:
                J, xT = deterministic_eval(S["theta"], S["a"])
                Jc = J.view(meta["n_cfg"], -1)
                far = (xT > X_VALLEY).float().view(meta["n_cfg"], -1)
                curve.append(dict(step=it + 1, J=Jc.mean(1).tolist(), far=far.mean(1).tolist()))
                print(f"step {it + 1} {time.time() - t0:.0f}s  J by cfg " + " ".join(f"{v:.0f}" for v in curve[-1]["J"]), flush=True)
    torch.cuda.synchronize()
    wall = time.time() - t0
    if NP:  # windows still open at the end are right-censored; count them at their current length
        c_open = S["c"]
        S["open_len"] = c_open.clone()
        S["len_sum"].add_(c_open)
        S["len_sq"].add_(c_open ** 2)
        S["n_win"].add_((c_open > 0).float())
    J, xT = deterministic_eval(S["theta"], S["a"])
    res = dict(args=vars(ARGS), x_valley=X_VALLEY, wall=wall, configs=[], curve=curve,
               refJ={a: reference_J(a) for a in sorted(set(c["a"] for c in cfgs))})
    Lc = meta["Lc"]
    hist = S["hist"].view(meta["n_cfg"], 3, NBIN).cpu() if NP else None
    for i, c in enumerate(cfgs):
        sl = slice(i * Lc, (i + 1) * Lc)
        Ji = J[sl]
        row = dict(c, J=Ji.tolist(), far=(xT[sl] > X_VALLEY).tolist(), visited_far=S["visited_far"][sl].float().mean().item())
        if c["arm"] != "dither":
            ps = slice(i * Lc - meta["P0"], (i + 1) * Lc - meta["P0"])
            row.update(kl=(S["kl_sum"][sl].sum() / (Lc * N)).item(), du=(S["du_sum"][sl].sum() / (Lc * N)).item(),
                       gain=S["gain"][ps].exp().mean().item(), beta=(S["beta_sum"][sl].sum() / (Lc * N)).item(),
                       n_win=S["n_win"][ps].sum().item(), len_mean=(S["len_sum"][ps].sum() / S["n_win"][ps].sum().clamp_min(1)).item(),
                       len_timew=(S["len_sq"][ps].sum() / S["len_sum"][ps].sum().clamp_min(1)).item(),
                       caps=S["caps"][ps].sum().item(), open_frac=(S["open_len"][ps].sum() / (Lc * N)).item(), rho=S["rho"][ps].mean().item(), hist=hist[i].tolist())
        res["configs"].append(row)
        print(f"{c['arm']:>10} a={c['a']:<5} ent={c['ent']:<5} kap={c.get('kappa', '-')!s:<5} hf={c.get('hf', '-')!s:<5} "
              f"J {Ji.mean().item():6.1f} +- {Ji.std().item() / math.sqrt(Lc):4.1f}  far {row['far'].count(True) / Lc:.3f}  "
              f"visited {row['visited_far']:.3f}" + (f"  win mean {row['len_mean']:.1f} timew {row['len_timew']:.1f} kl {row['kl']:.3f}" if c["arm"] != "dither" else ""),
              flush=True)
    out = Path(__file__).parent / "results" / f"integrator_commitment_{ARGS.stage}{ARGS.tag}.json"
    out.write_text(json.dumps(res))
    print("wrote", out, f"wall {wall:.0f}s")


# ----------------------------------------------------------------------------------------------- retention stage
RET_ARMS = [  # name, lr multiplier, heavy-ball mu, nesterov, natural gradient (KL target as a multiple of the baseline twin's)
    ("base", 1, 0.0, False, 0), ("hb0.9", 1, 0.9, False, 0), ("hb0.99", 1, 0.99, False, 0), ("nest0.9", 1, 0.9, True, 0),
    ("nat_x1", 1, 0.0, False, 1), ("nat_x10", 1, 0.0, False, 10), ("lr_x10", 10, 0.0, False, 0), ("lr_x100", 100, 0.0, False, 0)]
# SGHMC set: the extra arms live in the natural-gradient slice and target the lr_x10 twin's update KL.
#   sghmc     u <- (1-gamma) u + eps2 Sigma g, theta += u, gamma = 0.5 eps2 tr(Sigma V)/p (V = intrinsic gradient noise,
#             tr(Sigma V) ~ EMA(g' Sigma g)); friction is derived from the noise, never tuned. sghmc_f0: gamma = 0.
#   lang_fis  base Adam step + c Sigma^1/2 z (undirected, Fisher-shaped); lang_iso: base Adam step + c z (isotropic).
SGHMC_ARMS = [("base", 1, 0.0, False, 0), ("hb0.9", 1, 0.9, False, 0), ("lr_x10", 10, 0.0, False, 0),
              ("sghmc", 1, 0.0, False, 1), ("sghmc_f0", 1, 0.0, False, 1), ("lang_fis", 1, 0.0, False, 1),
              ("lang_iso", 1, 0.0, False, 1)]
EXTRA_KIND = {"sghmc": 1, "sghmc_f0": 2, "lang_fis": 3, "lang_iso": 4}
SNAP_KEYS = ("theta", "phi", "theta_m", "theta_v", "phi_m", "phi_v", "sd2", "B", "diagacc", "lam0_raw")


def capture(fn):
    if ARGS.no_graph:
        return fn
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        fn()
    return g.replay


def retention_step(S, meta):
    """Plain on-policy stream AC after the fork; only the optimizer differs across arms."""
    L, Lc, nA = meta["L"], meta["Lc"], meta["nA"]
    t, x = S["t"], S["x"]
    X = torch.stack([x, (2 * t / T - 1).expand(L)], -1)[:, None]
    lr = ARGS.lr_actor * S["lr_mult"]
    th_e = S["theta"] + (S["nest"].float() * lr * S["mu"])[:, None] * S["vel"]  # Nesterov look-ahead, else theta
    o, cache = ACTOR.forward(th_e, X)
    al, be = head(o[:, 0])
    a0, b0 = head(ACTOR.forward(S["theta"], X)[0][:, 0])
    S["kl_beh"].add_(beta_kl(al, be, a0, b0))
    g1, g2 = torch._standard_gamma(al), torch._standard_gamma(be)
    y = (g1 / (g1 + g2)).clamp(1e-6, 1 - 1e-6)
    u = 2 * y - 1
    grads = ACTOR.backward(cache, head_grads(o, y))
    s, gH = grads[:, 0], grads[:, 1]
    x2 = S["a"] * x + (1 - S["a"]) * u
    r = f_reward(x2) + ARGS.noise * torch.randn(Lc, device=DEV).repeat(nA)
    S["visited_far"].logical_or_(x2 > X_VALLEY)
    ov, cv = CRITIC.forward(S["phi"], X)
    V = (T - t) * ov[:, 0, 0]
    X2 = torch.stack([x2, (2 * (t + 1) / T - 1).expand(L)], -1)[:, None]
    V2 = (T - t - 1) * CRITIC.forward(S["phi"], X2)[0][:, 0, 0]
    delta = r + V2 - V
    gV = CRITIC.backward(cv, torch.full((L, 1, 1), 1.0, device=DEV) * (T - t))[:, 0]
    S["ev"].mul_(ARGS.lam).add_(gV)
    S["e"].mul_(ARGS.lam).add_(s)
    S["kad"].add_(1)
    kad = S["kad"][:, None]
    dirs = {}
    for name, g, lr_n in (("phi", delta[:, None] * S["ev"], None), ("theta", delta[:, None] * S["e"] + S["ent"][:, None] * gH, None)):
        m, v = S[name + "_m"], S[name + "_v"]
        m.mul_(0.9).add_(0.1 * g)
        v.mul_(0.999).add_(0.001 * g * g)
        dirs[name] = (m / (1 - 0.9 ** kad)) / ((v / (1 - 0.999 ** kad)).sqrt() + 1e-8)
        if name == "theta":
            g_theta = g
            S["g_acc"].add_(g)  # learner's raw policy-gradient estimate, summed over the diagnostic window
    S["phi"].add_(ARGS.lr_critic * dirs["phi"])
    # actor: Adam direction through heavy-ball velocity (mu = 0 gives plain Adam); natural-gradient arms replace the step
    S["vel"].mul_(S["mu"][:, None]).add_(dirs["theta"])
    step_ = lr[:, None] * S["vel"]
    n0 = meta["N0"]
    N = S["natS"]
    gn = g_theta[n0:]
    nd = sig_mul(N, gn)
    S["n2"].add_(1)
    S["nat_q"].mul_(0.99).add_(0.01 * (gn * nd).sum(-1).clamp_min(0))
    nat_q = S["nat_q"] / (1 - 0.99 ** S["n2"])  # bias-corrected
    nat_step = S["lr_n"][:, None] * nd / (nat_q.sqrt()[:, None] + 1e-12)
    if meta.get("extra"):
        kind = S["kind"]
        eps2 = (S["lr_n"] / (nat_q.sqrt() + 1e-12))[:, None]
        gam = (0.5 * eps2[:, 0] * nat_q / ACTOR.p).clamp(0, 1) * (kind == 1).float()
        S["fric_acc"].add_(gam)
        S["hv"].mul_(1 - gam[:, None]).add_(eps2 * nd)
        base_ = step_[n0:]
        lang_f = base_ + S["lr_n"][:, None] * sig_sample(N)
        lang_i = base_ + S["lr_n"][:, None] * torch.randn_like(base_)
        k_ = kind[:, None]
        nat_step = torch.where(k_ == 0, nat_step, torch.where(k_ <= 2, S["hv"], torch.where(k_ == 3, lang_f, lang_i)))
    step_ = torch.cat([step_[:n0], nat_step], 0)
    if meta.get("extra"):  # per-action credit: realized first-order change of log pi(u_t) vs the noise-free TD advantage
        c = (step_ * s).sum(-1)
        dbar = f_reward(x2) + V2 - V
        for nm, v in (("c", c), ("d", delta)):
            S["cr_" + nm].add_(v)
            S["cr_" + nm + "2"].add_(v * v)
            S["cr_" + nm + "b"].add_(v * dbar)
        S["cr_b"].add_(dbar)
        S["cr_b2"].add_(dbar * dbar)
        S["rew_acc"].add_(f_reward(x2))
    a_r, b_r = policy_ref(S["theta"], S["ref_x"])
    S["theta"].add_(step_)
    a_n, b_n = policy_ref(S["theta"], S["ref_x"])
    kl_u = beta_kl(a_n.double(), b_n.double(), a_r.double(), b_r.double()).mean(-1).float()  # f32 KL cancels below ~1e-7
    S["kl_upd"].add_(kl_u)
    S["kl_upd_ema"].mul_(0.99).add_(0.01 * kl_u)
    target = S["nat_mult"] * S["kl_upd_ema"][meta["ref_rows"]]  # reference twin of the same lifetime
    S["lr_n"].mul_(torch.exp(0.01 * (target.clamp_min(1e-14).log() - S["kl_upd_ema"][n0:].clamp_min(1e-14).log()).clamp(-1, 1)))
    # Fisher sketch for the natural-gradient arms (same recipe as the discovery phase, hf = ARGS.hf)
    row = s[n0:] / S["sd2"][n0:].sqrt()[:, None]
    N["B"].index_copy_(1, S["slot"].view(1), row[:, None])
    dec = 1 - 1 / ARGS.hf
    N["B"].mul_(dec ** 0.5)
    N["diagacc"].add_(row * row).mul_(dec)
    N["lam0_raw"].mul_(1 - 1 / 200).add_((1 / 200) * row * row)
    S["sd2"].mul_(0.999).add_(0.001 * delta * delta)
    S["ref_buf"].copy_(torch.where(S["ref_t"][None] == t, x[:, None], S["ref_buf"]))
    done = t >= T - 1
    S["x"].copy_(torch.where(done, torch.zeros_like(x2), x2))
    keep = (~done).float()
    S["e"].mul_(keep)
    S["ev"].mul_(keep)
    S["ref_x"].copy_(torch.where(done, S["ref_buf"], S["ref_x"]))
    S["t"].copy_(torch.where(done, torch.zeros_like(t), t + 1))


def retention_main(arms=None, hook1=None, hook2=None, every2=25):
    if arms is not None:
        RET_ARMS[:] = arms
    elif ARGS.ret_set == "sghmc":
        RET_ARMS[:] = SGHMC_ARMS
    assert len(ARGS.a) == 1
    a = ARGS.a[0]
    # ---- phase 1: baseline learner + Fisher-shaped parameter perturbation held 100 steps (KL 0.03) until first far visit
    cfgs = [dict(arm="fixed100", a=a, ent=ARGS.ent, kappa=ARGS.kappas[0], k=100, hf=ARGS.hf)]
    S, meta = make_state(cfgs)
    meta.update(NK=0, KG0=meta["NP"])
    Lc = meta["L"]
    refresh_sigma(S, False)
    snap0 = {k: v.clone() for k, v in S.items()}
    run = capture(lambda: step(S, meta))
    for k, v in snap0.items():
        S[k].copy_(v)
    del snap0
    fork = {k: torch.zeros_like(S[k]) for k in SNAP_KEYS}
    fork_k = torch.zeros(Lc, device=DEV)
    forked = torch.zeros(Lc, dtype=torch.bool, device=DEV)
    fork_ep = torch.full((Lc,), -1.0, device=DEV)
    t0 = time.time()
    with torch.no_grad():
        for it in range(ARGS.episodes * T):
            S["slot"].fill_(it if it < BUF else RANK + (it - BUF) % RANK)
            run()
            if (it + 1) >= BUF and (it + 1 - BUF) % RANK == 0:
                refresh_sigma(S, shrink=True)
            elif (it + 1) % RANK == 0:
                refresh_sigma(S, shrink=False)
            if (it + 1) % T == 0:
                refresh_rho(S, 0)
                new = S["visited_far"] & ~forked
                if hook1 is not None:
                    hook1(S, (it + 1) // T, forked.clone(), new.clone())
                if new.any():
                    for k in SNAP_KEYS:
                        src = S[k]
                        if k == "lam0_raw":  # store the bias-corrected EMA
                            src = src / (1 - (1 - 1 / 200) ** (it + 1))
                        fork[k][new] = src[new]
                    fork_k[new] = it + 1
                    fork_ep[new] = (it + 1) / T
                    forked |= new
                if forked.all():
                    break
    for k in SNAP_KEYS:  # never-discovered lifetimes continue from their final state (excluded from every metric)
        src = S[k] / (1 - (1 - 1 / 200) ** (it + 1)) if k == "lam0_raw" else S[k]
        fork[k][~forked] = src[~forked]
    fork_k[~forked] = it + 1
    print(f"phase 1: {forked.float().mean().item():.3f} of {Lc} discovered by episode {(it + 1) // T}; "
          f"fork episode median {fork_ep[forked].median().item():.0f}  ({time.time() - t0:.0f}s)", flush=True)
    # ---- phase 2: twins from the fork snapshot, same budget, on-policy Beta sampling, CRN reward noise
    nA = len(RET_ARMS)
    L2 = Lc * nA
    rep = lambda v: v.repeat(nA, *([1] * (v.dim() - 1)))
    col = lambda i: torch.tensor([arm[i] for arm in RET_ARMS for _ in range(Lc)], device=DEV, dtype=torch.float32)
    S2 = {k: rep(fork[k]) for k in ("theta", "phi", "theta_m", "theta_v", "phi_m", "phi_v", "sd2")}
    nat_idx = [i for i, arm in enumerate(RET_ARMS) if arm[4]]
    assert nat_idx == list(range(nat_idx[0], nat_idx[0] + len(nat_idx))), "natural-gradient arms must be contiguous"
    n0, n1 = nat_idx[0] * Lc, (nat_idx[-1] + 1) * Lc
    assert n1 > n0
    # put the natural-gradient arms last so one slice [n0:] covers them
    assert n1 == L2 or all(arm[4] == 0 for arm in RET_ARMS[nat_idx[-1] + 1:])
    order = [i for i, arm in enumerate(RET_ARMS) if not arm[4]] + nat_idx
    arms = [RET_ARMS[i] for i in order]
    RET_ARMS[:] = arms
    n0 = sum(1 for arm in arms if not arm[4]) * Lc
    S2.update(a=torch.full((L2,), a, device=DEV), ent=torch.full((L2,), ARGS.ent, device=DEV),
              lr_mult=col(1), mu=col(2), nest=col(3).bool(), nat_mult=col(4)[n0:],
              kad=rep(fork_k), vel=torch.zeros(L2, ACTOR.p, device=DEV), e=torch.zeros(L2, ACTOR.p, device=DEV),
              ev=torch.zeros(L2, CRITIC.p, device=DEV), x=torch.zeros(L2, device=DEV), t=torch.zeros((), device=DEV),
              visited_far=torch.zeros(L2, dtype=torch.bool, device=DEV), kl_beh=torch.zeros(L2, device=DEV),
              kl_upd=torch.zeros(L2, device=DEV), kl_upd_ema=torch.full((L2,), 1e-6, device=DEV), g_acc=torch.zeros(L2, ACTOR.p, device=DEV),
              lr_n=torch.full((L2 - n0,), 1e-2, device=DEV), nat_q=torch.zeros(L2 - n0, device=DEV), n2=torch.zeros((), device=DEV),
              ref_x=torch.zeros(L2, R, device=DEV), ref_buf=torch.zeros(L2, R, device=DEV),
              ref_t=torch.linspace(0, T - 1, R, device=DEV).round(), slot=torch.zeros((), dtype=torch.long, device=DEV))
    nn_ = L2 - n0
    pa = ACTOR.p
    natfork = lambda k: fork[k].repeat(nA, *([1] * (fork[k].dim() - 1)))[n0:].clone()
    S2["natS"] = dict(B=natfork("B"), diagacc=natfork("diagacc"), lam0_raw=natfork("lam0_raw"), k=torch.tensor(1e9, device=DEV),
                      Pinv=torch.ones(nn_, pa, device=DEV), sqrtP=torch.ones(nn_, pa, device=DEV),
                      Bs=torch.zeros(nn_, BUF, pa, device=DEV), Cinv=torch.eye(BUF, device=DEV).repeat(nn_, 1, 1))
    refresh_sigma(S2["natS"], shrink=False)
    names = [arm[0] for arm in RET_ARMS]
    extra = any(nm in EXTRA_KIND for nm in names)
    lif = torch.arange(L2, device=DEV)[n0:] % Lc
    ref_arm = torch.tensor([names.index("lr_x10") if arm[0] in EXTRA_KIND else 0 for arm in RET_ARMS[n0 // Lc:]
                            for _ in range(Lc)], device=DEV)
    meta2 = dict(L=L2, Lc=Lc, N0=n0, nA=nA, extra=extra, ref_rows=ref_arm * Lc + lif)
    if extra:
        S2["kind"] = torch.tensor([EXTRA_KIND.get(arm[0], 0) for arm in RET_ARMS[n0 // Lc:] for _ in range(Lc)], device=DEV)
        S2["lr_n"] = torch.where(S2["kind"] >= 3, torch.full_like(S2["lr_n"], 1e-4), S2["lr_n"])
        S2["hv"] = torch.zeros(nn_, pa, device=DEV)
        S2["fric_acc"] = torch.zeros(nn_, device=DEV)
        for k in ("cr_c", "cr_c2", "cr_cb", "cr_d", "cr_d2", "cr_db", "cr_b", "cr_b2", "rew_acc"):
            S2[k] = torch.zeros(L2, device=DEV)
    J0, x0 = deterministic_eval(S2["theta"][:Lc], S2["a"][:Lc])
    snap = {k: v.clone() for k, v in S2.items() if torch.is_tensor(v)}
    snapN = {k: v.clone() for k, v in S2["natS"].items()}
    run2 = capture(lambda: retention_step(S2, meta2))
    for k, v in snap.items():
        S2[k].copy_(v)
    for k, v in snapN.items():
        S2["natS"][k].copy_(v)
    N2 = ARGS.post_episodes * T
    curve = []
    if hook2 is not None:
        hook2(S2, 0, forked)
    with torch.no_grad():
        for it in range(N2):
            # slots: rows 8..15 are free after every shrink (the fork is taken right after a shrink)
            S2["slot"].fill_(RANK + it % RANK)
            run2()
            if (it + 1) % RANK == 0:
                refresh_sigma(S2["natS"], shrink=True)
            if hook2 is not None and (it + 1) % (every2 * T) == 0:
                hook2(S2, (it + 1) // T, forked)
            if (it + 1) % (25 * T) == 0:
                J, xT = deterministic_eval(S2["theta"], S2["a"])
                ok = forked.repeat(nA).view(nA, Lc)
                Jv, fv = J.view(nA, Lc), (xT > X_VALLEY).float().view(nA, Lc)
                curve.append(dict(ep=(it + 1) // T, J=[Jv[i][ok[i]].mean().item() for i in range(nA)],
                                  ret=[fv[i][ok[i]].mean().item() for i in range(nA)]))
                print(f"post ep {(it + 1) // T}  ret " + " ".join(f"{arm[0]}={v:.2f}" for arm, v in zip(RET_ARMS, curve[-1]['ret'])), flush=True)
    J, xT = deterministic_eval(S2["theta"], S2["a"])
    m = forked
    res = dict(args=vars(ARGS), a=a, discovered=m.float().mean().item(), fork_ep=fork_ep[m].tolist(),
               J_fork=J0[m].tolist(), ret_fork=(x0 > X_VALLEY)[m].float().mean().item(), curve=curve, arms=[])
    for i, arm in enumerate(RET_ARMS):
        sl = slice(i * Lc, (i + 1) * Lc)
        res["arms"].append(dict(name=arm[0], J=J[sl][m].tolist(), ret=(xT[sl] > X_VALLEY)[m].float().tolist(),
                                kl_upd=(S2["kl_upd"][sl][m] / N2).mean().item(), kl_beh=(S2["kl_beh"][sl][m] / N2).mean().item(),
                                visited=S2["visited_far"][sl][m].float().mean().item()))
        if extra:
            n_ = float(N2)
            def snr(pre):
                mc, mb = S2[pre][sl] / n_, S2["cr_b"][sl] / n_
                cov = S2[pre + "b"][sl] / n_ - mc * mb
                vc, vb = S2[pre + "2"][sl] / n_ - mc * mc, S2["cr_b2"][sl] / n_ - mb * mb
                r2 = (cov * cov / (vc * vb).clamp_min(1e-30)).clamp(0, 1 - 1e-9)
                return (r2 / (1 - r2))[m]
            rew = S2["rew_acc"][sl][m] / ARGS.post_episodes
            paid = S2["rew_acc"][:Lc][m] / ARGS.post_episodes - rew
            ni = i - n0 // Lc
            fr = (S2["fric_acc"][ni * Lc:(ni + 1) * Lc][m] / N2).mean().item() if ni >= 0 else 0.0
            res["arms"][-1].update(ep_return=rew.tolist(), J_paid=paid.tolist(), snr_credit=snr("cr_c").tolist(),
                                   snr_adv=snr("cr_d").tolist(), friction=fr)
            print(f"{arm[0]:>8} crossing: ep_return {rew.mean().item():6.1f}  J_paid vs base {paid.mean().item():+6.1f} "
                  f"+- {paid.std().item() / len(paid) ** 0.5:.1f}  credit SNR med {snr('cr_c').median().item():.3g} "
                  f"(plain adv {snr('cr_d').median().item():.3g})  friction/step {fr:.2e}", flush=True)
        r_ = res["arms"][-1]
        print(f"{arm[0]:>8} J {J[sl][m].mean().item():6.1f}  ret {sum(r_['ret']) / len(r_['ret']):.3f}  "
              f"kl_upd {r_['kl_upd']:.2e}  kl_beh {r_['kl_beh']:.2e}  visited {r_['visited']:.2f}", flush=True)
    if hook2 is not None:
        return res
    out = Path(__file__).parent / "results" / f"integrator_retention{ARGS.tag}.json"
    out.write_text(json.dumps(res))
    print("wrote", out, f"total {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------------------------- diagnose stage (figures)
def rollout_J(theta, a, M, stochastic, seed=0):
    """Expected (stochastic, pathwise via Beta.rsample with fixed seed = common random numbers) or deterministic J per lifetime."""
    n = theta.shape[0]
    x = torch.zeros(n, M, device=DEV)
    J = torch.zeros(n, M, device=DEV)
    for t in range(T):
        X = torch.stack([x, torch.full_like(x, 2 * t / T - 1)], -1)
        al, be = head(ACTOR.forward(theta, X)[0])
        u = 2 * torch.distributions.Beta(al, be).rsample() - 1 if stochastic else 2 * al / (al + be) - 1
        x = a * x + (1 - a) * u
        J = J + f_reward(x)
    return J.mean(-1)


def true_grads(theta, a, M=128, seed=0):
    with torch.enable_grad():
        th = theta.detach().clone().requires_grad_()
        Js = rollout_J(th, a, M, True, seed)
        gS, = torch.autograd.grad(Js.sum(), th)
        th2 = theta.detach().clone().requires_grad_()
        Jd = rollout_J(th2, a, 1, False)
        gD, = torch.autograd.grad(Jd.sum(), th2)
    return Js.detach(), gS, Jd.detach(), gD


@torch.no_grad()
def policy_summary(theta, phi, a):
    """Deterministic rollout of the mean policy: time-averaged mean action, time-averaged concentration a+b, J, x_T,
    plus the critic's per-step value gap o_v(x=0.55) - o_v(x=0) at t = 50."""
    n = theta.shape[0]
    x = torch.zeros(n, device=DEV)
    mu_s, c_s, J = torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x)
    for t in range(T):
        X = torch.stack([x, torch.full_like(x, 2 * t / T - 1)], -1)[:, None]
        al, be = head(ACTOR.forward(theta, X)[0][:, 0])
        m = 2 * al / (al + be) - 1
        mu_s += m / T
        c_s += (al + be).log() / T
        x = a * x + (1 - a) * m
        J += f_reward(x)
    tau = torch.full((n,), 2 * 50 / T - 1, device=DEV)
    v = lambda xx: CRITIC.forward(phi, torch.stack([torch.full((n,), xx, device=DEV), tau], -1)[:, None])[0][:, 0, 0]
    return dict(mu=mu_s, logc=c_s, J=J, xT=x, vgap=v(C2) - v(0.0))


@torch.no_grad()
def landscape(a, n_mu=73, n_c=25, M=256):
    """J of a constant-mean Beta policy: u_t ~ Beta with mean mu and concentration c = a+b, i.i.d. per step."""
    mu = torch.linspace(-0.95, 0.95, n_mu, device=DEV)
    lc = torch.linspace(math.log(2.5), math.log(3000), n_c, device=DEV)
    MU, LC = torch.meshgrid(mu, lc, indexing="ij")
    m01 = (MU.reshape(-1) + 1) / 2
    c = LC.reshape(-1).exp()
    al, be = (m01 * c)[:, None].expand(-1, M), ((1 - m01) * c)[:, None].expand(-1, M)
    torch.manual_seed(0)
    x = torch.zeros(al.shape, device=DEV)
    J = torch.zeros_like(x)
    for _ in range(T):
        x = a * x + (1 - a) * (2 * torch.distributions.Beta(al, be).sample() - 1)
        J += f_reward(x)
    mud = torch.linspace(-1, 1, 801, device=DEV)
    xd, Jd = torch.zeros_like(mud), torch.zeros_like(mud)
    for _ in range(T):
        xd = a * xd + (1 - a) * mud
        Jd += f_reward(xd)
    return dict(mu=mu.tolist(), logc=lc.tolist(), J=J.mean(-1).view(n_mu, n_c).tolist(), mu_det=mud.tolist(), J_det=Jd.tolist())


def diagnose_main():
    a = ARGS.a[0]
    t0 = time.time()
    out = dict(a=a, lam=ARGS.lam, gamma=1.0, T=T, x_valley=X_VALLEY, f=dict(C1=C1, S1=S1, H1=H1, C2=C2, S2=S2, H2=H2),
               landscape={str(aa): landscape(aa) for aa in (0.0, 0.9, 0.99)})
    print(f"landscape done {time.time() - t0:.0f}s", flush=True)
    p1 = []

    def hook1(S, ep, forked, new):
        sm = policy_summary(S["theta"], S["phi"], a)
        p1.append(dict(ep=ep, forked=forked.tolist(), new=new.tolist(), **{k: v.tolist() for k, v in sm.items()}))

    p2, prev = [], {}

    def hook2(S2, ep, forked):
        th = S2["theta"]
        Js, gS, Jd, gD = true_grads(th, a)
        sm = policy_summary(th, S2["phi"], a)
        cos = lambda u, v: ((u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1)).clamp_min(1e-30))
        rec = dict(ep=ep, Js=Js.tolist(), Jd=Jd.tolist(), gS_norm=gS.norm(dim=-1).tolist(), gD_norm=gD.norm(dim=-1).tolist(),
                   cos_gS_gD=cos(gS, gD).tolist(), **{k: v.tolist() for k, v in sm.items()})
        if prev:
            g, dth = S2["g_acc"], th - prev["theta"]
            gw = prev["gS"].abs()
            rec.update(cos_g_gS=cos(g, prev["gS"]).tolist(), cos_g_gD=cos(g, prev["gD"]).tolist(), cos_dth_gS=cos(dth, prev["gS"]).tolist(),
                       sign_agree_w=(((g.sign() == prev["gS"].sign()).float() * gw).sum(-1) / gw.sum(-1)).tolist(),
                       dth_norm=dth.norm(dim=-1).tolist(), pred_dJ=(prev["gS"] * dth).sum(-1).tolist(),
                       actual_dJ=(Js - prev["Js"]).tolist(), kl_upd_cum=S2["kl_upd"].tolist())
        prev.update(theta=th.clone(), gS=gS, gD=gD, Js=Js)
        S2["g_acc"].zero_()
        p2.append(rec)
        if ep == 0:
            prev["fork_theta"] = th.clone()
        print(f"diag ep {ep}  {time.time() - t0:.0f}s", flush=True)

    arms = [RET_ARMS[0], ("hb0.9", 1, 0.9, False, 0), ("lr_x10", 10, 0.0, False, 0), ("nat_x1", 1, 0.0, False, 1)]
    res = retention_main(arms=arms, hook1=hook1, hook2=hook2, every2=5)
    out.update(arms=[arm[0] for arm in RET_ARMS], phase1=p1, phase2=p2, final=res)
    # oracle: exact gradient ascent on the expected return from each fork (base twin), Adam lr 1e-3, 300 steps
    Lc = ARGS.lifetimes
    th = prev["fork_theta"][:Lc].clone().requires_grad_()
    opt = torch.optim.Adam([th], lr=1e-3)
    orc = []
    for i in range(301):
        if i % 10 == 0:
            sm = policy_summary(th.detach(), torch.zeros(Lc, CRITIC.p, device=DEV), a)
            orc.append(dict(it=i, **{k: v.tolist() for k, v in sm.items() if k != "vgap"}))
        if i == 300:
            break
        with torch.enable_grad():
            J = rollout_J(th, a, 128, True, seed=i)
            opt.zero_grad()
            (-J.sum()).backward()
        opt.step()
    out["oracle_ascent"] = orc
    path = Path(__file__).parent / "results" / f"integrator_diagnose{ARGS.tag}.json"
    path.write_text(json.dumps(out))
    print("wrote", path, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    {"selftest": selftest, "retention": retention_main, "diagnose": diagnose_main}.get(ARGS.stage, main)()
