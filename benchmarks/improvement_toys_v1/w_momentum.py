"""Toy 13, Stage 1: policy-space heavy-ball (Fisher mass, natural-gradient force) on Toy 12's trap problems.

Learner state (theta, v), with v a velocity in policy space stored as a parameter-space tangent vector:
    v <- beta * v + eta * F^-1 ghat,     theta <- theta + v
ghat is the on-policy score-function PG (LOO baseline, Toy 12's estimator), and F is the policy Fisher:
    P1  exact, diag(1/sigma^2, 2) over (mu, log sigma)
    P2  exact softmax Fisher diag(pi) - pi pi^T + 1e-3 I (Toy 12's damping)
    P3  exact empirical Fisher of the batch, J^T J / (B sigma^2) + lam I on the MLP mean weights (Woodbury, B x B solve,
        lam = 1e-3 x mean nonzero eigenvalue), 2 on log sigma. PG's mean gradient lies in the row space of the batch
        Jacobian, so F^-1 ghat = J^T (J J^T / (B sigma^2) + lam)^-1 c is exact in that span.
Transport of v when F changes (theta moves):
    param   v is kept as the same parameter vector (trivial connection; heavy-ball on the preconditioned gradient)
    energy  v is rescaled after each step so its Fisher kinetic energy v^T F v is unchanged from theta_t to theta_t+1
            (norm-preserving transport: between kicks the policy keeps moving at the same KL speed; friction is beta only)
Grid: beta in {0, .9, .99, .999} x effective step eta/(1-beta) over Toy 12's lr grid, so beta=0 at the same effective
step IS the matched-step plain NG control (same lifetimes, common random numbers). Controls: plain PG (SGD) and Adam-PG
on the same harness. Tuning/held-out split and CRN as in optimizer_escape.run.
Hypothesis under test (user): momentum in policy space escapes where PG cannot. Prediction (auditor): it lands at the
matched-step control.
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
import optimizer_escape as oe  # noqa: E402  (also disables autograd globally)

DEV = oe.DEV
LOG2PIE = oe.LOG2PIE
BETAS = [0.0, 0.9, 0.99, 0.999]
CK = 10  # path statistics every CK steps


# ---------------------------------------------------------------- problem adapters (flat parameters, (M, P))
class A1:
    def __init__(self):
        self.b = oe.P1()
        self.key, self.P = "p1", 2

    def init(self, L, gen):
        return self.b.init(L, gen)[0]

    def pg(self, th, nz):
        mu, ls = th[:, 0:1], th[:, 1:2]
        sig, eps = ls.exp(), nz["eps"]
        r = self.b.reward(mu + sig * eps)
        adv = oe.loo(r)
        return torch.stack([(adv * eps / sig).mean(1), (adv * (eps ** 2 - 1)).mean(1)], -1), {}

    def nat(self, th, g, c):
        return g * torch.stack([torch.exp(2 * th[:, 1]), torch.full_like(th[:, 1], 0.5)], -1)

    def energy(self, th, v, c):
        return v[:, 0] ** 2 * torch.exp(-2 * th[:, 1]) + 2 * v[:, 1] ** 2

    def J(self, th):
        return self.b.J([th])

    def arrived(self, th):
        return self.b.arrived([th])

    def project(self, th):
        self.b.project([th])


class A2:
    def __init__(self):
        self.b = oe.P2()
        self.key, self.P = "p2", self.b.K

    def init(self, L, gen):
        return self.b.init(L, gen)[0]

    def pg(self, th, nz):
        K = self.b.K
        pi = torch.softmax(th, -1)
        act = (nz["u"].unsqueeze(-1) > pi.cumsum(-1).unsqueeze(1)).sum(-1).clamp(max=K - 1)
        r = self.b.MU[act] + self.b.sd * nz["z"]
        adv = oe.loo(r)
        g = (adv.unsqueeze(-1) * (torch.nn.functional.one_hot(act, K).float() - pi.unsqueeze(1))).mean(1)
        return g, {"pi": pi}

    def _F(self, pi):
        return torch.diag_embed(pi) - pi.unsqueeze(-1) * pi.unsqueeze(-2) + self.b.damp * torch.eye(self.b.K, device=DEV)

    def nat(self, th, g, c):
        x, _ = torch.linalg.solve_ex(self._F(c["pi"]), g)
        return x

    def energy(self, th, v, c):
        pi = torch.softmax(th, -1)
        pv = (pi * v).sum(-1)
        return (pi * v * v).sum(-1) - pv ** 2 + self.b.damp * (v * v).sum(-1)

    def J(self, th):
        return self.b.J([th])

    def arrived(self, th):
        return self.b.arrived([th])

    def project(self, th):
        pass


class A3:
    """4-32-32-1 tanh MLP mean, global log sigma; parameters flattened in optimizer_escape.P3.init order."""
    damp = 1e-3

    def __init__(self):
        self.b = oe.P3()
        d, H = self.b.d, self.b.Hd
        self.shapes = [(H, d), (H,), (H, H), (H,), (1, H), (1,), (1,)]
        self.sizes = [math.prod(s) for s in self.shapes]
        self.key, self.P = "p3", sum(self.sizes)

    def init(self, L, gen):
        return torch.cat([p.flatten(1) for p in self.b.init(L, gen)], 1)

    def unflat(self, th):
        out, i = [], 0
        for s, n in zip(self.shapes, self.sizes):
            out.append(th[:, i:i + n].view(th.shape[0], *s))
            i += n
        return out

    def fwd(self, th, x):
        W1, b1, W2, b2, W3, b3, _ = self.unflat(th)
        h1 = torch.tanh(torch.baddbmm(b1.unsqueeze(1), x, W1.transpose(1, 2)))
        h2 = torch.tanh(torch.baddbmm(b2.unsqueeze(1), h1, W2.transpose(1, 2)))
        return torch.baddbmm(b3.unsqueeze(1), h2, W3.transpose(1, 2)).squeeze(-1), h1, h2

    def jvp(self, th, v, x, h1, h2):
        _, _, W2, _, W3, _, _ = self.unflat(th)
        dW1, db1, dW2, db2, dW3, db3, _ = self.unflat(v)
        t1 = torch.baddbmm(db1.unsqueeze(1), x, dW1.transpose(1, 2)) * (1 - h1 ** 2)
        t2 = (torch.baddbmm(db2.unsqueeze(1), h1, dW2.transpose(1, 2)) + t1 @ W2.transpose(1, 2)) * (1 - h2 ** 2)
        return (torch.baddbmm(db3.unsqueeze(1), h2, dW3.transpose(1, 2)) + t2 @ W3.transpose(1, 2)).squeeze(-1)

    def vjp(self, th, c, x, h1, h2):
        """J^T c for c (M,B): gradient of sum_b c_b mu_b w.r.t. the mean parameters (log sigma slot = 0)."""
        _, _, W2, _, W3, _, _ = self.unflat(th)
        d2 = c.unsqueeze(-1) * W3 * (1 - h2 ** 2)
        d1 = (d2 @ W2) * (1 - h1 ** 2)
        parts = [d1.transpose(1, 2) @ x, d1.sum(1), d2.transpose(1, 2) @ h1, d2.sum(1),
                 (c.unsqueeze(-1) * h2).sum(1, keepdim=True), c.sum(1, keepdim=True), torch.zeros_like(c[:, :1])]
        return torch.cat([p.flatten(1) for p in parts], 1)

    def kern(self, th, x, h1, h2):
        """J J^T over the batch without materializing J (per-sample gradient inner products, layer by layer)."""
        _, _, W2, _, W3, _, _ = self.unflat(th)
        D2 = W3 * (1 - h2 ** 2)
        D1 = (D2 @ W2) * (1 - h1 ** 2)
        gram = lambda a: a @ a.transpose(1, 2)
        return gram(h2) + gram(D2) * (gram(h1) + 1) + gram(D1) * (gram(x) + 1) + 1

    def pg(self, th, nz):
        x, eps = nz["x"], nz["eps"]
        B = x.shape[1]
        mu, h1, h2 = self.fwd(th, x)
        sig = th[:, -1:].exp()
        r = self.b.reward(x, mu + sig * eps)
        adv = oe.loo(r)
        c = adv * eps / (sig * B)
        g = self.vjp(th, c, x, h1, h2)
        g[:, -1] = (adv * (eps ** 2 - 1)).mean(1)
        K = self.kern(th, x, h1, h2)
        s = B * sig[:, 0] ** 2
        lam = self.damp * K.diagonal(dim1=1, dim2=2).sum(-1) / (B * s)
        return g, dict(x=x, h1=h1, h2=h2, K=K, s=s, lam=lam, c=c)

    def nat(self, th, g, cc):
        """Exact for ghat (it lies in the batch Jacobian row space): F^-1 J^T c = J^T (K/s + lam I)^-1 c."""
        B = cc["c"].shape[1]
        A = cc["K"] / cc["s"].view(-1, 1, 1) + cc["lam"].view(-1, 1, 1) * torch.eye(B, device=DEV)
        z, _ = torch.linalg.solve_ex(A, cc["c"])
        n = self.vjp(th, z, cc["x"], cc["h1"], cc["h2"])
        n[:, -1] = g[:, -1] / 2
        return n

    def energy(self, th, v, cc):
        x = cc["x"]
        _, h1, h2 = self.fwd(th, x)
        dmu = self.jvp(th, v, x, h1, h2)
        sig2 = torch.exp(2 * th[:, -1])
        return dmu.pow(2).sum(1) / (x.shape[1] * sig2) + cc["lam"] * v[:, :-1].pow(2).sum(1) + 2 * v[:, -1] ** 2

    def J(self, th):
        return self.b.J(self.unflat(th))

    def arrived(self, th):
        return self.J(th) > self.b.thr

    def project(self, th):
        th[:, -1].clamp_(-7, 2)


ADAPT = {"p1": A1, "p2": A2, "p3": A3}


# ---------------------------------------------------------------- one grid chunk: rows = configs x lifetimes, CRN
def run_chunk(A, cfgs, seed):
    """cfgs: dicts with kind in {hb, sgd, adam}; hb has beta, lr_eff, transport. Returns per-row tensors."""
    b = A.b
    L, N = b.Lt + b.Le, b.N
    G, M = len(cfgs), len(cfgs) * L
    col = lambda k, d=0.0: torch.tensor([float(c.get(k, d)) for c in cfgs], device=DEV).repeat_interleave(L)
    kind = [c["kind"] for c in cfgs]
    is_hb = torch.tensor([k == "hb" for k in kind], device=DEV).repeat_interleave(L)
    is_adam = torch.tensor([k == "adam" for k in kind], device=DEV).repeat_interleave(L)
    is_en = torch.tensor([c.get("transport") == "energy" for c in cfgs], device=DEV).repeat_interleave(L)
    beta = col("beta")
    lr = torch.where(is_hb, col("lr_eff") * (1 - beta), col("lr"))
    any_hb, any_adam, any_en = bool(is_hb.any()), bool(is_adam.any()), bool(is_en.any())
    gi = torch.Generator(device=DEV).manual_seed(seed * 1000 + 7)
    gen = torch.Generator(device=DEV).manual_seed(seed * 1000 + 11)
    th = A.init(L, gi).repeat(G, 1).contiguous()
    v = torch.zeros_like(th)
    m2 = torch.zeros_like(th) if any_adam else None
    Jsum = torch.zeros(M, device=DEV)
    klsum = torch.zeros(M, device=DEV)
    ever = torch.zeros(M, dtype=torch.bool, device=DEV)
    t_first = torch.full((M,), float(N), device=DEV)
    npt = 0
    for t in range(N):
        nz = {k: x.repeat(G, *[1] * (x.dim() - 1)) for k, x in b.draw(gen, L).items()}
        g, cc = A.pg(th, nz)
        if any_hb:
            n = A.nat(th, g, cc)
        if any_adam:  # Adam(0.9, 0.999, 1e-8) with bias correction, as optimizer_escape.Opt
            v_ad = v.mul(0.9).add(g, alpha=0.1)
            m2_new = m2.mul(0.999).addcmul(g, g, value=0.001)
            d_ad = v_ad / (1 - 0.9 ** (t + 1)) / ((m2_new / (1 - 0.999 ** (t + 1))).sqrt() + 1e-8)
        step = lr.unsqueeze(1) * g  # sgd
        if any_hb:
            v_hb = beta.unsqueeze(1) * v + lr.unsqueeze(1) * n
            step = torch.where(is_hb.unsqueeze(1), v_hb, step)
        if any_adam:
            step = torch.where(is_adam.unsqueeze(1), lr.unsqueeze(1) * d_ad, step)
            m2 = torch.where(is_adam.unsqueeze(1), m2_new, m2)
        if t % CK == 0:  # per-step Fisher KL of the displacement, at theta_t (P2/P3 damped metric)
            klsum += 0.5 * A.energy(th, step, cc)
        th_new = th + step
        A.project(th_new)
        if any_hb:
            if any_en:  # energy transport of the carried velocity, same batch contexts for both metrics
                e0, e1 = A.energy(th, v_hb, cc), A.energy(th_new, v_hb, cc)
                sc = torch.where(e1 > 0, (e0 / e1.clamp(min=1e-30)).sqrt(), torch.ones_like(e0))
                v_hb = torch.where(is_en.unsqueeze(1), v_hb * sc.unsqueeze(1), v_hb)
            v = torch.where(is_hb.unsqueeze(1), v_hb, v)
        if any_adam:
            v = torch.where(is_adam.unsqueeze(1), v_ad, v)
        th = th_new
        if t % CK == CK - 1:
            Jt = torch.nan_to_num(A.J(th), nan=0.0)
            Jsum += Jt
            arr = (Jt > b.thr) if A.key == "p3" else A.arrived(th)
            t_first = torch.where(arr & ~ever, torch.full_like(t_first, t + 1), t_first)
            ever |= arr
            npt += 1
    Jf = A.J(th)
    dead = ~torch.isfinite(Jf)
    return dict(Jf=torch.nan_to_num(Jf, nan=0.0), dead=dead, Jpath=Jsum / npt, kl=klsum / math.ceil(N / CK),
                ever=ever, t_first=t_first, final_arr=A.arrived(th) & ~dead)


def stats(x):
    x = x.float()
    return float(x.mean()), float(x.std() / math.sqrt(len(x)))


# ---------------------------------------------------------------- P1 fork: carry vs damp the velocity at matched first-step KL
FORK_BETAS = [0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
FORK_BASES = [(0.9, 1.0), (0.99, 0.1)]  # the tuned Stage-1 P1 heavy-ball arms (beta, lr_eff), param transport


def fork_study(args):
    """At each held-out lifetime's LAST far-bump sample (|a-2.5|<0.45) while mu<1, replace the base step
    v' = beta_b v + eta n by beta v + eta n rescaled to the base step's Fisher length (matched policy KL), then continue
    with the base learner's own dynamics. K continuations per fork, CRN across beta. Reversal(beta): immediate dJ below
    the beta=0 twin's AND mean final J above it. All bases, forks, betas and continuations are one batch."""
    t_start = time.time()
    A = A1()
    b = A.b
    L, N, B, Lt = b.Lt + b.Le, b.N, b.B, b.Lt
    nB = len(FORK_BASES)
    gi = torch.Generator(device=DEV).manual_seed(args.seed * 1000 + 7)
    gen = torch.Generator(device=DEV).manual_seed(args.seed * 1000 + 11)
    bb = torch.tensor([x[0] for x in FORK_BASES], device=DEV).repeat_interleave(L)
    ee = torch.tensor([x[1] * (1 - x[0]) for x in FORK_BASES], device=DEV).repeat_interleave(L)

    def step(th, v, eps, be_b, eta, beta_row=None):
        g, cc = A.pg(th, {"eps": eps})
        n = A.nat(th, g, cc)
        vb = be_b.unsqueeze(1) * v + eta.unsqueeze(1) * n
        vn = vb
        if beta_row is not None:  # matched Fisher length of the base step
            vn = beta_row.unsqueeze(1) * v + eta.unsqueeze(1) * n
            vn = vn * (A.energy(th, vb, cc) / A.energy(th, vn, cc).clamp(min=1e-30)).sqrt().unsqueeze(1)
        th2 = th + vn
        A.project(th2)
        return th2, vn, g, n

    th = A.init(L, gi).repeat(nB, 1)
    v = torch.zeros_like(th)
    hit_t = torch.full((nB * L,), -1, dtype=torch.long, device=DEV)
    s_th, s_v, s_eps = torch.zeros_like(th), torch.zeros_like(v), torch.zeros(nB * L, B, device=DEV)
    held = (torch.arange(nB * L, device=DEV) % L) >= Lt
    for t in range(N):
        eps = b.draw(gen, L)["eps"].repeat(nB, 1)
        a = th[:, 0:1] + th[:, 1:2].exp() * eps
        hit = ((a - 2.5).abs() < 0.45).any(1) & (th[:, 0] < 1.0) & held
        hit_t = torch.where(hit, t, hit_t)
        h1 = hit.unsqueeze(1)
        s_th, s_v, s_eps = torch.where(h1, th, s_th), torch.where(h1, v, s_v), torch.where(h1, eps, s_eps)
        th, v, _, _ = step(th, v, eps, bb, ee)
    base_esc = (A.J(th) > b.thr).view(nB, L)[:, Lt:].float().mean(1)
    idx = (hit_t >= 0).nonzero().squeeze(1)  # forks, grouped by base
    Fk, K, nb = len(idx), args.fork_k, len(FORK_BETAS)
    rep = lambda x: x[idx].repeat_interleave(K, 0).repeat(nb, *[1] * (x.dim() - 1))
    th0, v0, e0, t0, b0, et0 = rep(s_th), rep(s_v), rep(s_eps), rep(hit_t), rep(bb), rep(ee)
    beta_row = torch.tensor(FORK_BETAS, device=DEV).repeat_interleave(Fk * K)
    J0 = A.J(th0)
    th1, v1, g, n = step(th0, v0, e0, b0, et0, beta_row=beta_row)
    dJ_imm = A.J(th1) - J0
    cosF = (g * v0).sum(-1) / ((g * n).sum(-1) * A.energy(th0, v0, {})).clamp(min=1e-30).sqrt()
    vr = A.energy(th0, v0, {}).sqrt() / (et0 ** 2 * (g * n).sum(-1)).clamp(min=1e-30).sqrt()  # |v|_F / |eta n|_F
    gc = torch.Generator(device=DEV).manual_seed(args.seed * 1000 + 101)
    thc, vc = th1, v1
    for t in range(1, N):
        eps = torch.randn(Fk * K, B, generator=gc, device=DEV).repeat(nb, 1)
        act = ((t0 + t) < N).unsqueeze(1)
        th2, v2, _, _ = step(thc, vc, eps, b0, et0)
        thc, vc = torch.where(act, th2, thc), torch.where(act, v2, vc)
    Jf = A.J(thc).view(nb, Fk, K)
    Jm, esc = Jf.mean(2), (Jf > b.thr).float().mean(2)
    dI = dJ_imm.view(nb, Fk, K)[:, :, 0]
    base_of = (idx // L)
    out = dict(K=K, wall_s=None, bases=[])
    for bi, (be_b, lr_eff) in enumerate(FORK_BASES):
        f = base_of == bi
        ht = hit_t[idx][f].float()
        o = dict(beta=be_b, lr_eff=lr_eff, forks=int(f.sum()), base_esc=float(base_esc[bi]),
                 hit_step_med=float(ht.median()), hit_step_q90=float(ht.quantile(0.9)),
                 cosF_med=float(cosF.view(nb, Fk, K)[0, f, 0].median()),
                 v_over_force_med=float(vr.view(nb, Fk, K)[0, f, 0].median()), per_beta=[])
        print(f"[fork] base beta={be_b} lr_eff={lr_eff}: forks={o['forks']} base_esc={o['base_esc']:.3f} "
              f"last-hit step med={o['hit_step_med']:.0f} q90={o['hit_step_q90']:.0f} cosF(v,force) med={o['cosF_med']:+.3f} "
              f"|v|/|eta n| med={o['v_over_force_med']:.2f}", flush=True)
        for i, be in enumerate(FORK_BETAS):
            lower, higher = dI[i, f] < dI[0, f], Jm[i, f] > Jm[0, f]
            d_fin = Jm[i, f] - Jm[0, f]
            se_pair = (Jf[i, f] - Jf[0, f]).std(1) / math.sqrt(K)
            row = dict(beta=be, dJ_imm=stats(dI[i, f]), J_final=stats(Jm[i, f]), esc=stats(esc[i, f]),
                       d_imm_vs0=stats(dI[i, f] - dI[0, f]), d_final_vs0=stats(d_fin),
                       d_esc_vs0=stats(esc[i, f] - esc[0, f]), frac_lower_imm=stats(lower),
                       frac_reversal=stats(lower & higher), frac_reversal_sig=stats(lower & (d_fin > 2 * se_pair)),
                       frac_carry_better_sig=stats(d_fin > 2 * se_pair), frac_carry_worse_sig=stats(d_fin < -2 * se_pair))
            o["per_beta"].append(row)
            print(f"  beta={be:5.2f} dJ_imm={row['dJ_imm'][0]:+.5f} Jfin={row['J_final'][0]:.4f} esc={row['esc'][0]:.4f} "
                  f"d_imm={row['d_imm_vs0'][0]:+.5f}+-{row['d_imm_vs0'][1]:.5f} d_fin={row['d_final_vs0'][0]:+.5f}"
                  f"+-{row['d_final_vs0'][1]:.5f} d_esc={row['d_esc_vs0'][0]:+.4f}+-{row['d_esc_vs0'][1]:.4f} "
                  f"lower={row['frac_lower_imm'][0]:.3f} rev={row['frac_reversal'][0]:.3f}+-{row['frac_reversal'][1]:.3f} "
                  f"rev_sig={row['frac_reversal_sig'][0]:.3f}+-{row['frac_reversal_sig'][1]:.3f} "
                  f"better_sig={row['frac_carry_better_sig'][0]:.3f} worse_sig={row['frac_carry_worse_sig'][0]:.3f}",
                  flush=True)
        out["bases"].append(o)
    out["wall_s"] = time.time() - t_start
    print(f"[fork] wall {out['wall_s']:.0f}s", flush=True)
    Path(args.out_fork).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_fork).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", default="p1,p2,p3")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(HERE / "results/w_momentum_stage1.json"))
    ap.add_argument("--study", default="main", choices=["main", "fork"])
    ap.add_argument("--fork-k", type=int, default=8)
    ap.add_argument("--out-fork", default=str(HERE / "results/w_momentum_fork.json"))
    args = ap.parse_args()
    if args.study == "fork":
        return fork_study(args)
    out = {}
    for key in args.problems.split(","):
        A = ADAPT[key]()
        b = A.b
        L = b.Lt + b.Le
        t0 = time.time()
        lr_eff = oe.P1.lrs  # Toy 12's NG grid, used as the effective step for every beta
        arms = {"ng" if be == 0 else f"hb{be}_{tr}": [dict(kind="hb", beta=be, lr_eff=lr, transport=tr) for lr in lr_eff]
                for be in BETAS for tr in (["param"] if be == 0 else ["param", "energy"])}
        arms["pg_sgd"] = [dict(kind="sgd", lr=lr) for lr in b.lrs]
        arms["pg_adam"] = [dict(kind="adam", lr=lr) for lr in b.lrs]
        chunk = 10 if key == "p3" else 80
        flat = [(a, i, c) for a, cs in arms.items() for i, c in enumerate(cs)]
        res = {}
        for s in range(0, len(flat), chunk):
            part = flat[s:s + chunk]
            r = run_chunk(A, [c for _, _, c in part], args.seed)
            for j, (a, i, _) in enumerate(part):
                res[(a, i)] = {k: x[j * L:(j + 1) * L].cpu() for k, x in r.items()}
            print(f"[{key}] {s + len(part)}/{len(flat)} configs [{time.time() - t0:.0f}s]", flush=True)
        tr_, te = slice(0, b.Lt), slice(b.Lt, L)
        best = {a: max(range(len(cs)), key=lambda i: float(res[(a, i)]["Jf"][tr_].mean())) for a, cs in arms.items()}
        ref = res[("ng", best["ng"])]  # J-paid reference: tuned plain NG on the same lifetimes
        rows = {}
        for a, cs in arms.items():
            i = best[a]
            R = res[(a, i)]
            esc = R["Jf"][te] > b.thr
            row = dict(hp=cs[i], J=stats(R["Jf"][te]), esc=stats(esc), dead=float(R["dead"][te].float().mean()),
                       esc_any_hp=max(float((res[(a, k)]["Jf"][tr_] > b.thr).float().mean()) for k in range(len(cs))),
                       ever=stats(R["ever"][te]),
                       retention=float(esc.sum() / max(1, int(R["ever"][te].sum()))),
                       J_paid_vs_ng=stats(ref["Jpath"][te] - R["Jpath"][te]),
                       Jpath=stats(R["Jpath"][te]), kl_med=float(R["kl"][te].median()))
            if cs[i]["kind"] == "hb" and cs[i]["beta"] > 0:  # matched effective step: plain NG at the same lr_eff
                M_ = res[("ng", i)]
                mesc = M_["Jf"][te] > b.thr
                row["matched_ng"] = dict(J=stats(M_["Jf"][te]), esc=stats(mesc), kl_med=float(M_["kl"][te].median()),
                                         dJ=stats(R["Jf"][te] - M_["Jf"][te]),
                                         desc=stats(esc.float() - mesc.float()),
                                         J_paid=stats(M_["Jpath"][te] - R["Jpath"][te]),
                                         dead=float(M_["dead"][te].float().mean()))
            # the full effective-step curve on test lifetimes, for "momentum vs step size" across the grid
            row["curve"] = [dict(lr=cs[k].get("lr_eff", cs[k].get("lr")), J=float(res[(a, k)]["Jf"][te].mean()),
                                 esc=float((res[(a, k)]["Jf"][te] > b.thr).float().mean()),
                                 dead=float(res[(a, k)]["dead"][te].float().mean())) for k in range(len(cs))]
            rows[a] = row
            mm = row.get("matched_ng")
            print(f"  {a:18s} hp={ {k: round(v, 5) if isinstance(v, float) else v for k, v in cs[i].items()} } "
                  f"J={row['J'][0]:.3f}+-{row['J'][1]:.3f} esc={row['esc'][0]:.3f}+-{row['esc'][1]:.3f} "
                  f"any={row['esc_any_hp']:.3f} ever={row['ever'][0]:.3f} ret={row['retention']:.3f} "
                  f"paid={row['J_paid_vs_ng'][0]:+.3f}+-{row['J_paid_vs_ng'][1]:.3f} kl={row['kl_med']:.2e} dead={row['dead']:.3f}"
                  + (f" | matchedNG J={mm['J'][0]:.3f} esc={mm['esc'][0]:.3f} dJ={mm['dJ'][0]:+.3f}+-{mm['dJ'][1]:.3f} "
                     f"desc={mm['desc'][0]:+.3f}+-{mm['desc'][1]:.3f} kl={mm['kl_med']:.2e} dead={mm['dead']:.3f}" if mm else ""),
                  flush=True)
        out[key] = rows
        print(f"[{key}] done in {time.time() - t0:.0f}s", flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
