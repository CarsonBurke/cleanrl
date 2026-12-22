"""Ground-truth learner-time value W on Toy 12's P1, and learner-time policy iteration.

W_L(theta, n) = E[J(theta_n)] when learner L starts at theta with n steps left. Here it is measured by brute force:
R independent lifetimes per (mu, log sigma) grid point, with common random numbers (CRN). Every grid point and every
learner sees the same per-step action-noise stream, so differences across theta and across k are paired.

Learners (all use Toy 12's tuned P1 PG setup: SGD lr 0.316, B=16, LOO baseline, 2000 steps, clamps mu [-10,10],
log sigma [-7,2]):
  pg (learner 0)  the plain score-function PG.
  k >= 1 (time)   ghat_PG + grad L_{k-1}(theta, n-1), where L = W - J is the learning potential, measured on the
                  grid, Gaussian-smoothed and finite-differenced, then bilinear in theta and log-linear in the budget.
                  Its mean step is grad W_{k-1}, its noise is the policy's own sampling noise, and its step size is
                  PG's. This is finite-horizon policy iteration in learner time.
  k >= 1 (stat)   the same, but always uses the N-budget field (a time-free learner, so one run gives W at every n).
  det1            noiseless ascent on grad J + grad L_0(theta, n-1). It tests whether ascent on W stalls where W
                  is flat.
  exact           noiseless ascent on grad J (Toy 12's supervised twin).

Stages: --stage 0 (J, W_0), --stage k (k=1..3, needs stage k-1), --stage plot.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "figures"
torch.set_grad_enabled(False)

# ---- P1 (identical to optimizer_escape.P1)
H, C, S = (1.0, 2.0), (0.0, 2.5), (0.6, 0.15)
B, N, LR, THR = 16, 2000, 10 ** -0.5, 1.5
TAG = ""  # "" = tuned Toy 12 lr; otherwise "_lr<value>"
MU_LO, MU_HI, DMU = -2.5, 5.0, 0.025
LS_LO, LS_HI, DLS = -7.0, 2.0, 0.1
MUS = np.round(np.arange(MU_LO, MU_HI + 1e-9, DMU), 6)
LSS = np.round(np.arange(LS_LO, LS_HI + 1e-9, DLS), 6)
NM, NL = len(MUS), len(LSS)
BUDGETS = [1, 2, 4, 8, 16, 32, 63, 125, 250, 500, 1000, 2000]
R, NG = 256, 8  # lifetimes per grid point, CRN groups for standard errors
R0 = 16384  # lifetimes from the canonical start theta0 = (0, 0)
SMOOTH = (2.0, 1.5)  # Gaussian smoothing of L in cells (mu, log sigma) before finite differences


def reward(a):
    return sum(h * torch.exp(-(a - c) ** 2 / (2 * s * s)) for h, c, s in zip(H, C, S))


def Jfun(mu, ls):
    var = torch.exp(2 * ls)
    return sum(h * s / torch.sqrt(s * s + var) * torch.exp(-(mu - c) ** 2 / (2 * (s * s + var))) for h, c, s in zip(H, C, S))


def gradJ(mu, ls):
    with torch.enable_grad():
        m, l = mu.detach().requires_grad_(), ls.detach().requires_grad_()
        gm, gl = torch.autograd.grad(Jfun(m, l).sum(), (m, l))
    return gm, gl


def lookup(Fd, mu, ls):
    """Bilinear lookup of a (2, NM, NL) field at theta; outside the grid the edge value is used."""
    x = ((mu - MU_LO) / DMU).clamp(0, NM - 1 - 1e-4)
    y = ((ls - LS_LO) / DLS).clamp(0, NL - 1 - 1e-4)
    i, j = x.floor().long(), y.floor().long()
    fx, fy = x - i, y - j
    flat = Fd.reshape(2, -1)
    k = i * NL + j

    def g(kk):
        return flat[:, kk.reshape(-1)].reshape(2, *kk.shape)

    return ((1 - fx) * (1 - fy) * g(k) + fx * (1 - fy) * g(k + NL) + (1 - fx) * fy * g(k + 1) + fx * fy * g(k + NL + 1))


def _pg_step(mu, ls, eps, cm, cl):
    sig = ls.exp()
    a = mu.unsqueeze(-1) + sig.unsqueeze(-1) * eps
    r = reward(a)
    adv = r - (r.sum(-1, keepdim=True) - r) / (B - 1)
    gm = (adv * eps).mean(-1) / sig
    gl = (adv * (eps * eps - 1)).mean(-1)
    mu = (mu + LR * (gm + cm)).clamp(-10, 10)
    ls = (ls + LR * (gl + cl)).clamp(-7, 2)
    return mu, ls


pg_step = torch.compile(_pg_step, dynamic=False)


def smooth(x):
    """Separable Gaussian smoothing over the last two dims (NM, NL), replicate padding."""
    out = x.reshape(-1, 1, NM, NL)
    for ax, s in enumerate(SMOOTH):
        rad = int(math.ceil(3 * s))
        t = torch.arange(-rad, rad + 1, device=x.device, dtype=x.dtype)
        k = torch.exp(-t ** 2 / (2 * s * s))
        k = k / k.sum()
        if ax == 0:
            out = F.conv2d(F.pad(out, (0, 0, rad, rad), mode="replicate"), k.view(1, 1, -1, 1))
        else:
            out = F.conv2d(F.pad(out, (rad, rad, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return out.reshape(x.shape)


def grad_field(L):
    """L: (..., NM, NL) -> (..., 2, NM, NL) gradient of the smoothed field."""
    Ls = smooth(L)
    gm, gl = torch.gradient(Ls, spacing=(DMU, DLS), dim=(-2, -1))
    return torch.stack([gm, gl], -3)


class Field:
    """grad L_{k-1}(theta, m) at the measured budgets, log-linear in m; m = 0 -> 0 (W = J)."""

    def __init__(self, gL, budgets, stationary=False):
        self.g, self.b, self.stat = gL, budgets, stationary

    def at(self, m):
        if self.stat:
            return self.g[-1]
        if m <= 0:
            return torch.zeros_like(self.g[0])
        b = self.b
        if m >= b[-1]:
            return self.g[-1]
        j = max(i for i in range(len(b)) if b[i] <= m)
        if b[j] == m:
            return self.g[j]
        w = (math.log(m) - math.log(b[j])) / (math.log(b[j + 1]) - math.log(b[j]))
        return (1 - w) * self.g[j] + w * self.g[j + 1]


def simulate(mu0, ls0, Rr, n, field, rec, seed, noise=True, ng=NG, track=False):
    """Run n steps from starts (S,), Rr lifetimes each (CRN: one noise stream shared by all starts).
    field: Field or None (plain PG). At step t (n - t steps left) the correction is grad L(theta, n - t - 1).
    rec: steps (as steps done) at which to record group-mean J and P(J > THR). Returns dict of (len(rec), S, ng)."""
    dev = mu0.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    mu = mu0.view(-1, 1).repeat(1, Rr).contiguous()
    ls = ls0.view(-1, 1).repeat(1, Rr).contiguous()
    out = {"J": [], "far": []}
    traj = []
    rec = set(rec)
    for t in range(n + 1):
        if t in rec:
            Jv = Jfun(mu, ls)
            out["J"].append(Jv.view(Jv.shape[0], ng, -1).mean(-1))
            out["far"].append((Jv > THR).float().view(Jv.shape[0], ng, -1).mean(-1))
            if track:
                traj.append(dict(t=t, mu=float(mu.mean()), ls=float(ls.mean()), ls_med=float(ls.median()),
                                 J=float(Jv.mean()), far=float((Jv > THR).float().mean()),
                                 near_mu=float((mu.abs() < 0.5).float().mean())))
        if t == n:
            break
        eps = torch.randn(Rr, B, generator=gen, device=dev)
        if field is None:
            cm = cl = torch.zeros((), device=dev)
        else:
            c = lookup(field.at(n - t - 1), mu, ls)
            cm, cl = c[0], c[1]
        if noise:
            mu, ls = pg_step(mu, ls, eps, cm, cl)
        else:  # noiseless ascent on grad J + correction
            gm, gl = gradJ(mu, ls)
            mu = (mu + LR * (gm + cm)).clamp(-10, 10)
            ls = (ls + LR * (gl + cl)).clamp(-7, 2)
    res = {k: torch.stack(v).cpu() for k, v in out.items()}
    if track:
        res["traj"] = traj
    return res


def grid_starts(dev):
    m = torch.tensor(MUS, device=dev, dtype=torch.float32)
    l = torch.tensor(LSS, device=dev, dtype=torch.float32)
    M, L = torch.meshgrid(m, l, indexing="ij")
    return M.reshape(-1), L.reshape(-1)


def run_learner(name, field, dev, seed, time_dependent, noise=True):
    """W at every budget for one learner, on the grid and from theta0."""
    mu, ls = grid_starts(dev)
    z = torch.zeros(1, device=dev)
    t0 = time.time()
    Rg, ngg = (R, NG) if noise else (1, 1)
    if not time_dependent:  # time-homogeneous: one run, record at every budget
        g = simulate(mu, ls, Rg, N, field, BUDGETS, seed, noise=noise, ng=ngg)
        o = simulate(z, z, R0 if noise else 1, N, field, [0] + BUDGETS, seed + 1, noise=noise, ng=ngg, track=True)
        Wg, Fg = g["J"], g["far"]
        W0J, W0F, traj = o["J"][1:], o["far"][1:], {N: o["traj"]}
    else:
        Wg, Fg, W0J, W0F, traj = [], [], [], [], {}
        for n in BUDGETS:
            g = simulate(mu, ls, Rg, n, field, [n], seed, noise=noise, ng=ngg)
            o = simulate(z, z, R0 if noise else 1, n, field, sorted({0, n} | {b for b in BUDGETS if b < n}),
                         seed + 1, noise=noise, ng=ngg, track=n in (N, N // 4, N // 16))
            Wg.append(g["J"][0]); Fg.append(g["far"][0]); W0J.append(o["J"][-1]); W0F.append(o["far"][-1])
            if "traj" in o:
                traj[n] = o["traj"]
            print(f"  [{name}] budget {n}: theta0 J={float(o['J'][-1].mean()):.3f} far={float(o['far'][-1].mean()):.4f} "
                  f"[{time.time() - t0:.0f}s]", flush=True)
        Wg, Fg, W0J, W0F = map(torch.stack, (Wg, Fg, W0J, W0F))
    shp = lambda x: x.view(len(BUDGETS), NM, NL, -1)
    res = dict(W=shp(Wg), far=shp(Fg), W0J=W0J.view(len(BUDGETS), -1), W0F=W0F.view(len(BUDGETS), -1), traj=traj)
    print(f"[{name}] done [{time.time() - t0:.0f}s]; theta0 at N: J={float(res['W0J'][-1].mean()):.4f} "
          f"far={float(res['W0F'][-1].mean()):.4f}", flush=True)
    return res


def L_grad_fields(res, dev):
    """Per-budget smoothed grad L of the group-mean W (mean field), (nb, 2, NM, NL)."""
    mu, ls = grid_starts(dev)
    J = Jfun(mu, ls).view(NM, NL)
    L = res["W"].to(dev).mean(-1) - J
    return grad_field(L)


def load(name):
    return torch.load(RES / f"learner_time_pi{TAG}_{name}.pt", weights_only=False)


def save(name, obj):
    RES.mkdir(exist_ok=True)
    torch.save(obj, RES / f"learner_time_pi{TAG}_{name}.pt")


def stage(k, seed):
    dev = torch.device("cuda")
    if k == 0:
        save("pg", run_learner("pg", None, dev, seed, time_dependent=False))
        save("exact", run_learner("exact", None, dev, seed, time_dependent=False, noise=False))
        return
    prev_t = load("pg" if k == 1 else f"time{k - 1}")
    prev_s = load("pg" if k == 1 else f"stat{k - 1}")
    ft = Field(L_grad_fields(prev_t, dev), BUDGETS)
    fs = Field(L_grad_fields(prev_s, dev), BUDGETS, stationary=True)
    save(f"time{k}", run_learner(f"time{k}", ft, dev, seed, time_dependent=True))
    save(f"stat{k}", run_learner(f"stat{k}", fs, dev, seed, time_dependent=False))
    if k == 1:
        save("det1", run_learner("det1", ft, dev, seed, time_dependent=True, noise=False))


# ------------------------------------------------------------------------------------------------- analysis
def widest_pass(Wm, src, dst, cell=False):
    """Mountain-pass value: max over 4-connected grid paths src -> dst region of min W along the path (union-find,
    cells activated in descending W; dst cells are joined to a virtual sink)."""
    nr, nc = Wm.shape
    flat = Wm.ravel()
    sink = flat.size
    parent = -np.ones(flat.size + 1, dtype=np.int64)
    parent[sink] = sink
    dflat = dst.ravel()

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    s = src[0] * nc + src[1]
    for c in np.argsort(-flat, kind="stable"):
        c = int(c)
        parent[c] = c
        if dflat[c]:
            union(c, sink)
        i, j = divmod(c, nc)
        for ii, jj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= ii < nr and 0 <= jj < nc and parent[ii * nc + jj] >= 0:
                union(c, ii * nc + jj)
        if parent[s] >= 0 and find(s) == find(sink):
            return (float(flat[c]), divmod(c, nc)) if cell else float(flat[c])
    return (float("nan"), None) if cell else float("nan")


def analysis():
    names = ["pg", "time1", "time2", "time3", "stat1", "stat2", "stat3", "det1", "exact"]
    data = {n: load(n) for n in names if (RES / f"learner_time_pi{TAG}_{n}.pt").exists()}
    dev = torch.device("cuda")
    mu, ls = grid_starts(dev)
    J = Jfun(mu, ls).view(NM, NL)
    gJm, gJl = gradJ(mu, ls)
    gJ = torch.stack([gJm.view(NM, NL), gJl.view(NM, NL)])
    i0, j0 = int(np.argmin(np.abs(MUS))), int(np.argmin(np.abs(LSS)))
    farmask = (J > THR).cpu().numpy()
    out = {"J": J.cpu().numpy(), "gJ": gJ.cpu().numpy(), "learners": {}}
    lines = []
    for n, d in data.items():
        W = d["W"].to(dev)  # (nb, NM, NL, ng)
        ng = W.shape[-1]
        Wm = W.mean(-1)
        Wse = W.std(-1) / math.sqrt(ng) if ng > 1 else torch.zeros_like(Wm)
        Pf = d["far"].to(dev).mean(-1)
        gLm = grad_field(Wm - J)  # (nb, 2, NM, NL)
        gW = gLm + gJ
        if ng > 1:
            gLg = grad_field(W.permute(0, 3, 1, 2) - J)  # (nb, ng, 2, NM, NL)
            gse = gLg.std(1) / math.sqrt(ng)
        else:
            gse = torch.zeros_like(gLm)
        cos = (gW * gJ).sum(1) / (gW.norm(dim=1) * gJ.norm(dim=0)).clamp(min=1e-12)
        ang = torch.rad2deg(torch.acos(cos.clamp(-1, 1)))
        L = {}
        for bi, b in enumerate(BUDGETS):
            wm, pf = Wm[bi], Pf[bi]
            near_in, far_in = pf < 0.05, pf > 0.95
            sep = ~near_in & ~far_in
            gn = gW[bi].norm(dim=0)
            # flatness in basin interiors: spread of W across interior cells vs mean MC SE of a cell
            def spread(mask):
                if mask.sum() < 2:
                    return (float("nan"),) * 3
                v = wm[mask]
                return float(v.std()), float(Wse[bi][mask].mean()), float(v.mean())
            # where grad W has mass
            mass = gn.sum()
            sig_ls = gW[bi][1] > 2 * gse[bi][1]
            neg_ls = gW[bi][1] < -2 * gse[bi][1]
            sigL_ls = gLm[bi][1] > 2 * gse[bi][1]
            gnear = near_in & (torch.tensor(LSS, device=dev).view(1, -1) > -6.5)
            Wn = wm.cpu().numpy()
            pas = widest_pass(Wn, (i0, j0), farmask)
            pasJ = widest_pass(J.cpu().numpy(), (i0, j0), farmask)
            L[b] = dict(
                W0=float(wm[i0, j0]), W0_se=float(Wse[bi][i0, j0]),
                theta0_J=float(d["W0J"][bi].mean()), theta0_J_se=float(d["W0J"][bi].std() / math.sqrt(d["W0J"].shape[1])),
                theta0_far=float(d["W0F"][bi].mean()), theta0_far_se=float(d["W0F"][bi].std() / math.sqrt(d["W0F"].shape[1])),
                frac_start_far=float((pf > 0.5).float().mean()), frac_start_far_area_mu_ls=float(pf.mean()),
                near_spread=spread(near_in), far_spread=spread(far_in), frac_sep=float(sep.float().mean()),
                gmass_sep=float(gn[sep].sum() / mass), gmass_near=float(gn[near_in].sum() / mass),
                gmass_far=float(gn[far_in].sum() / mass),
                near_ls_up=float(sig_ls[gnear].float().mean()) if gnear.any() else float("nan"),
                near_ls_down=float(neg_ls[gnear].float().mean()) if gnear.any() else float("nan"),
                near_Lls_up=float(sigL_ls[gnear].float().mean()) if gnear.any() else float("nan"),
                near_gW_med=float(gn[gnear].median()) if gnear.any() else float("nan"),
                near_gJ_med=float(gJ.norm(dim=0)[gnear].median()) if gnear.any() else float("nan"),
                near_gse_med=float(gse[bi].norm(dim=0)[gnear].median()) if gnear.any() else float("nan"),
                valley=float(Wn[i0, j0] - pas), valley_J=float(J[i0, j0] - pasJ), pass_W=pas,
                ang_med_signif=float(ang[bi][(gLm[bi].norm(dim=0) > 2 * gse[bi].norm(dim=0)) & (gJ.norm(dim=0) > 1e-3)].median())
                if ng > 1 else float(ang[bi].median()),
            )
        out["learners"][n] = dict(Wm=Wm.cpu().numpy(), Wse=Wse.cpu().numpy(), Pf=Pf.cpu().numpy(),
                                  gW=gW.cpu().numpy(), gse=gse.cpu().numpy(), ang=ang.cpu().numpy(), stats=L,
                                  traj=d["traj"])
        for b in (N, N // 4, N // 16, 32, 8):
            s = L[b]
            lines.append(f"{n:6s} n={b:5d} W(th0)={s['W0']:.3f}+-{s['W0_se']:.3f} th0[J={s['theta0_J']:.3f}+-{s['theta0_J_se']:.3f} "
                         f"far={s['theta0_far']:.3f}+-{s['theta0_far_se']:.3f}] start-far={s['frac_start_far']:.3f} "
                         f"near-spread(sd,se,mean)={tuple(round(x, 3) for x in s['near_spread'])} "
                         f"far-spread={tuple(round(x, 3) for x in s['far_spread'])} sepfrac={s['frac_sep']:.3f} "
                         f"gmass sep/near/far={s['gmass_sep']:.2f}/{s['gmass_near']:.2f}/{s['gmass_far']:.2f} "
                         f"near dWdls>0:{s['near_ls_up']:.2f} <0:{s['near_ls_down']:.2f} dLdls>0:{s['near_Lls_up']:.2f} "
                         f"|gW|/|gJ|/se med={s['near_gW_med']:.3g}/{s['near_gJ_med']:.3g}/{s['near_gse_med']:.3g} "
                         f"valley W={s['valley']:.3f} (J {s['valley_J']:.3f}) ang={s['ang_med_signif']:.0f}")
    (RES / f"learner_time_pi{TAG}_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    np.save(RES / f"learner_time_pi{TAG}_analysis.npy", out, allow_pickle=True)


# ------------------------------------------------------------------------------------------------- figures
BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
        "#1c5cab", "#184f95", "#104281", "#0d366b"]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
NEUTRAL = "#f0efec"


def _style(plt):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlecolor": INK,
                         "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5})


def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    _style(plt)
    FIG.mkdir(exist_ok=True)
    A = np.load(RES / f"learner_time_pi{TAG}_analysis.npy", allow_pickle=True).item()
    J, Ls = A["J"], A["learners"]
    i0, j0 = int(np.argmin(np.abs(MUS))), int(np.argmin(np.abs(LSS)))
    _, (pi, pj) = widest_pass(J, (i0, j0), J > THR, cell=True)
    ext = [MUS[0] - DMU / 2, MUS[-1] + DMU / 2, LSS[0] - DLS / 2, LSS[-1] + DLS / 2]
    bidx = {b: i for i, b in enumerate(BUDGETS)}
    cmapW = LinearSegmentedColormap.from_list("blue", BLUE)
    orange = ["#fde3d6", "#f9c4ab", "#f4a47f", "#ee8656", "#eb6834", "#c9521f", "#a54115", "#82320e"]
    cmapA = LinearSegmentedColormap.from_list("orange", orange)
    marks = [(0.0, -6.7, "near peak", "o"), (2.5, -6.7, "far peak", "*"), (MUS[pi], LSS[pj], "J pass", "X"),
             (0.0, 0.0, "start", "s")]

    def decorate(ax, label):
        for x, y, t, m in marks:
            ax.plot(x, y, m, ms=8 if m != "*" else 11, mfc=INK, mec=SURF, mew=1.5, zorder=5)
            if label:
                ax.annotate(t, (x, y), xytext=(6, 5 if t != "far peak" else 8), textcoords="offset points",
                            fontsize=7.5, color=INK, zorder=6,
                            bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec="none", alpha=0.8))
        ax.set_xlim(-2, 4.5)

    # (a) J vs W_k heatmaps, rows = remaining budget
    rows = [N, N // 4, N // 16]
    cols = ["J", "pg", "time1", "time2", "time3"]
    titles = {"J": "J(theta)", "pg": "W_0 (plain PG)", "time1": "W_1", "time2": "W_2", "time3": "W_3"}
    fig, axs = plt.subplots(3, 5, figsize=(15, 8.4), sharex=True, sharey=True, constrained_layout=True)
    for r, b in enumerate(rows):
        for c, name in enumerate(cols):
            ax = axs[r, c]
            M = J if name == "J" else Ls[name]["Wm"][bidx[b]]
            im = ax.imshow(M.T, origin="lower", extent=ext, aspect="auto", cmap=cmapW, vmin=0, vmax=2,
                           interpolation="nearest")
            if name != "J":
                ax.contour(MUS, LSS, Ls[name]["Pf"][bidx[b]].T, levels=[0.5], colors=[INK], linewidths=1.0,
                           linestyles="--")
                s = Ls[name]["stats"][b]
                ax.text(0.98, 0.97, f"W(start) {s['W0']:.3f} +- {s['W0_se']:.3f}", transform=ax.transAxes,
                        ha="right", va="top", fontsize=7.5, color=INK,
                        bbox=dict(boxstyle="round,pad=0.2", fc=SURF, ec="none", alpha=0.85))
            decorate(ax, r == 0 and c == 0)
            if r == 0:
                ax.set_title(titles[name])
            if c == 0:
                ax.set_ylabel(f"n = {b} steps left\nlog sigma")
            if r == 2:
                ax.set_xlabel("mu")
    cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.01)
    cb.set_label("value (expected final J)", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("P1: J and ground-truth learner-time value W_k (256 CRN lifetimes per cell); "
                 "dashed = P(final J > 1.5) = 0.5", color=INK, fontsize=10.5)
    fig.savefig(FIG / f"ltpi_a_W_maps{TAG}.png", dpi=130)
    plt.close(fig)

    # (b) angle between grad W_k and grad J
    cols = ["pg", "time1", "time2", "time3"]
    fig, axs = plt.subplots(3, 4, figsize=(13, 8.4), sharex=True, sharey=True, constrained_layout=True)
    for r, b in enumerate(rows):
        for c, name in enumerate(cols):
            ax = axs[r, c]
            d = Ls[name]
            bi = bidx[b]
            gL = d["gW"][bi] - A["gJ"]
            sig = np.linalg.norm(gL, axis=0) > 2 * np.linalg.norm(d["gse"][bi], axis=0)
            ang = np.where(sig, d["ang"][bi], np.nan)
            ax.imshow(np.where(sig, np.nan, 1).T, origin="lower", extent=ext, aspect="auto",
                      cmap=ListedColormap([NEUTRAL]), interpolation="nearest")
            im = ax.imshow(ang.T, origin="lower", extent=ext, aspect="auto", cmap=cmapA, vmin=0, vmax=180,
                           interpolation="nearest")
            ax.contour(MUS, LSS, d["Pf"][bi].T, levels=[0.5], colors=[INK], linewidths=1.0, linestyles="--")
            decorate(ax, r == 0 and c == 0)
            if r == 0:
                ax.set_title(f"angle(grad {titles[name].split(' ')[0]}, grad J)")
            if c == 0:
                ax.set_ylabel(f"n = {b} steps left\nlog sigma")
            if r == 2:
                ax.set_xlabel("mu")
    cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.01)
    cb.set_label("degrees (gray: grad L within 2 SE of 0)", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("Where grad W departs from grad J (raw (mu, log sigma) coordinates; grad L = grad W - grad J, smoothed FD)",
                 color=INK, fontsize=10.5)
    fig.savefig(FIG / f"ltpi_b_angle{TAG}.png", dpi=130)
    plt.close(fig)

    # (c) escape vs k, (d) budget dependence
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.0), constrained_layout=True)
    ks = [0, 1, 2, 3]
    fams = [("time-dependent learner_k", lambda k: "pg" if k == 0 else f"time{k}"),
            ("stationary learner_k (N-budget field)", lambda k: "pg" if k == 0 else f"stat{k}")]
    for fi, (lab, f) in enumerate(fams):
        y = [Ls[f(k)]["stats"][N]["theta0_J"] for k in ks]
        e = [Ls[f(k)]["stats"][N]["theta0_J_se"] for k in ks]
        axs[0].errorbar(ks, y, yerr=e, color=SERIES[fi], marker="o", ms=6, lw=2, capsize=0, label=lab)
        y2 = [Ls[f(k)]["stats"][N]["frac_start_far_area_mu_ls"] for k in ks]
        axs[1].plot(ks, y2, color=SERIES[fi], marker="o", ms=6, lw=2, label=lab)
    if "det1" in Ls:
        axs[0].plot([1], [Ls["det1"]["stats"][N]["theta0_J"]], "D", color=SERIES[2], ms=7, label="noiseless ascent on W_0")
        axs[1].plot([1], [Ls["det1"]["stats"][N]["frac_start_far_area_mu_ls"]], "D", color=SERIES[2], ms=7,
                    label="noiseless ascent on W_0")
    axs[0].axhline(2.0, color=MUTED, lw=1, ls=":")
    axs[0].text(3, 1.95, "far peak J = 2", ha="right", va="top", fontsize=7.5, color=INK2)
    axs[0].set_title("(c) final J from the start (0, 0), n = N; P(far) = 0 for every arm")
    axs[0].set_xlabel("policy-iteration round k (0 = plain PG)")
    axs[0].set_ylabel("E[J(theta_N)] +- SE")
    axs[0].set_ylim(0, 2.1)
    axs[1].set_title("(c) share of grid starts ending at the far peak, n = N")
    axs[1].set_xlabel("policy-iteration round k")
    axs[1].set_ylabel("mean P(final J > 1.5) over grid")
    for ax in axs[:2]:
        ax.set_xticks(ks)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.legend(frameon=False, fontsize=7.5)
    for k in ks:
        n = "pg" if k == 0 else f"time{k}"
        y = [Ls[n]["stats"][b]["valley"] for b in BUDGETS]
        axs[2].plot(BUDGETS, y, color=SERIES[k], marker="o", ms=4, lw=2, label=f"W_{k}" + (" (PG)" if k == 0 else ""))
    axs[2].axhline(Ls["pg"]["stats"][N]["valley_J"], color=MUTED, lw=1.5, ls="--")
    axs[2].text(BUDGETS[0], Ls["pg"]["stats"][N]["valley_J"] + 0.02, "J's valley depth", fontsize=7.5, color=INK2)
    axs[2].axhline(0, color=AXIS, lw=0.8)
    axs[2].set_xscale("log")
    axs[2].set_title("(d) valley depth: W(start) - mountain pass to the far peak")
    axs[2].set_xlabel("remaining budget n (steps)")
    axs[2].set_ylabel("depth (<= 0: no valley)")
    axs[2].grid(axis="y", color=GRID, lw=0.6)
    axs[2].legend(frameon=False, fontsize=7.5)
    fig.savefig(FIG / f"ltpi_cd_escape_budget{TAG}.png", dpi=130)
    plt.close(fig)
    print("figures written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None, help="step size for every learner (default: tuned Toy 12 PG lr)")
    a = ap.parse_args()
    global LR, TAG
    if a.lr is not None:
        LR, TAG = a.lr, f"_lr{a.lr:g}"
    if a.stage == "all":
        for k in range(4):
            stage(k, a.seed * 1000 + 17)
        return analysis()
    if a.stage == "analyze":
        return analysis()
    if a.stage == "plot":
        return plots()
    stage(int(a.stage), a.seed * 1000 + 17)


if __name__ == "__main__":
    main()
