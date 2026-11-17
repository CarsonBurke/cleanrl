"""Toy: pairwise chunk-Q energy vs. a per-step Q with a gradient-ascent actor.

System: 2D point mass (double integrator, dt=0.2, |accel| <= 2 per axis) that
starts below a disk obstacle while drifting left, and must reach a goal above
it. A chunk A = (a_0..a_3) is 4 steps x 2 dims, each cell on a 64-bin grid over
[-1, 1]. Dynamics are deterministic, so the true chunk Q is exact:

    Q(s, A) = sum_k gamma^k r_k + gamma^4 V(s_4)
    r_k     = -20 * penetration(obstacle) - 0.05 |a_k|^2
    V(s)    = -geodesic distance to goal around the disk

Going left or right of the obstacle are two separate optima; the drift makes
left the easy-to-find local mode and right the global one.

Q_pair(A) = b + sum_cells u_c . P1..4(a_c) + sum_banded_pairs P1..2(a_c)^T W P1..2(a_c')
with pairs = both dims within a step + all dims of adjacent steps.

Run: .venv/bin/python benchmarks/cram_q_chunk_toy/toy.py   (writes PNGs + results.json here)
"""

import json
import time
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.polynomial import legendre

OUT = Path(__file__).resolve().parent
H, D, NB = 4, 2, 64
NC = H * D
GRID = np.linspace(-1.0, 1.0, NB)
DT, AMAX, GAMMA = 0.2, 2.0, 0.99
P0, V0 = np.array([0.0, -1.2]), np.array([-0.4, 0.8])
OBS_C, OBS_R, GOAL = np.array([-0.2, 0.0]), 0.5, np.array([0.0, 1.5])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Colors: fixed categorical order (blue, orange, aqua, yellow, magenta); heatmaps single-hue.
C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
TXT2 = "#52514e"
CMAP = "Greys"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": "#0b0b0b",
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})


# ----------------------------------------------------------------------------- true Q
def geodesic(p):
    """Shortest path length from points p (N,2) to GOAL around the disk."""
    to_goal = GOAL[None] - p
    t = np.clip(((OBS_C - p) * to_goal).sum(-1) / ((to_goal**2).sum(-1) + 1e-12), 0, 1)
    blocked = np.linalg.norm(p + t[:, None] * to_goal - OBS_C, axis=-1) < OBS_R
    d1 = np.maximum(np.linalg.norm(p - OBS_C, axis=-1), OBS_R)
    d2 = np.linalg.norm(GOAL - OBS_C)
    ang = np.arccos(np.clip(((p - OBS_C) * (GOAL - OBS_C)).sum(-1) / (d1 * d2), -1, 1))
    arc = np.maximum(ang - np.arccos(OBS_R / d1) - np.arccos(OBS_R / d2), 0)
    wrapped = np.sqrt(d1**2 - OBS_R**2) + np.sqrt(d2**2 - OBS_R**2) + OBS_R * arc
    return np.where(blocked, wrapped, np.linalg.norm(to_goal, axis=-1))


def rollout(p, v, acts):
    """acts (N,h,2) in [-1,1]; returns (Q, final p, final v, positions (N,h+1,2))."""
    n = acts.shape[0]
    p = np.broadcast_to(p, (n, 2)).copy()
    v = np.broadcast_to(v, (n, 2)).copy()
    q = np.zeros(n)
    path = [p.copy()]
    for k in range(acts.shape[1]):
        a = acts[:, k]
        v = v + AMAX * a * DT
        p = p + v * DT
        pen = np.maximum(0.0, OBS_R - np.linalg.norm(p - OBS_C, axis=-1))
        q += GAMMA**k * (-20.0 * pen - 0.05 * (a**2).sum(-1))
        path.append(p.copy())
    q += GAMMA ** acts.shape[1] * -geodesic(p)
    return q, p, v, np.stack(path, 1)


def q_true(idx, p=P0, v=V0):
    return rollout(p, v, GRID[idx])[0]


# ----------------------------------------------------------------------------- pairwise Q
LEG = np.stack([legendre.legval(GRID, np.eye(5)[n]) for n in range(5)], 1)  # (64, 5): P0..P4
BAND_PAIRS = [(k * D, k * D + 1) for k in range(H)] + [
    (k * D + i, (k + 1) * D + j) for k in range(H - 1) for i in range(D) for j in range(D)]
FULL_PAIRS = list(combinations(range(NC), 2))


def features(idx, pairs):
    """idx (N,H,D) bins -> (N, 1 + 4*NC + 4*len(pairs)) Legendre features."""
    flat = idx.reshape(len(idx), NC)
    unary = LEG[flat][..., 1:5].reshape(len(idx), -1)
    if not pairs:
        return np.concatenate([np.ones((len(idx), 1)), unary], 1)
    u2 = LEG[flat][..., 1:3]
    i1, i2 = np.array(pairs).T
    pair = (u2[:, i1, :, None] * u2[:, i2, None, :]).reshape(len(idx), -1)
    return np.concatenate([np.ones((len(idx), 1)), unary, pair], 1)


def fit_lstsq(idx, y, pairs, ridge=1e-6):
    X = features(idx, pairs)
    return np.linalg.solve(X.T @ X + ridge * len(X) * np.eye(X.shape[1]), X.T @ y)


def q_fit_fn(theta, pairs):
    return lambda idx: features(idx, pairs) @ theta


def r2(pred, y):
    return 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()


# ----------------------------------------------------------------------------- search
def cell_variants(idx, k, j):
    c = np.repeat(idx[:, None], NB, 1)
    c[:, :, k, j] = np.arange(NB)
    return c.reshape(-1, H, D)


def coord_ascent(qf, idx, free=None, sweeps=6):
    """Greedy exact coordinate maximization over free cells (tau -> 0 Gibbs)."""
    idx = idx.copy()
    free = free if free is not None else [(k, j) for k in range(H) for j in range(D)]
    for _ in range(sweeps):
        for k, j in free:
            idx[:, k, j] = qf(cell_variants(idx, k, j)).reshape(len(idx), NB).argmax(1)
    return idx, qf(idx)


def gibbs(qf, m, k_sweeps, rng, tau0=0.3, tau1=0.003, fixed_tau=None, init=None, record=False):
    """M chains x K systematic sweeps; each cell drawn from its exact 64-way softmax of Q/tau.
    Annealed geometrically tau0 -> tau1 unless fixed_tau. Returns best-by-energy chunk."""
    idx = rng.integers(0, NB, (m, H, D)) if init is None else init.copy()
    cur = qf(idx)
    best_idx, best_q = idx.copy(), cur.copy()
    taus = ([fixed_tau] * k_sweeps if fixed_tau is not None else
            np.geomspace(tau0, tau1, k_sweeps) if k_sweeps > 1 else [tau1])
    trace = [GRID[idx[:, :2, 0]].copy()] if record else None
    evals = m
    for tau in taus:
        for k in range(H):
            for j in range(D):
                q = qf(cell_variants(idx, k, j)).reshape(m, NB)
                logits = q / tau
                pr = np.exp(logits - logits.max(1, keepdims=True))
                pr /= pr.sum(1, keepdims=True)
                choice = (pr.cumsum(1) > rng.random((m, 1))).argmax(1)
                idx[:, k, j] = choice
                cur = q[np.arange(m), choice]
                better = cur > best_q
                best_q[better], best_idx[better] = cur[better], idx[better]
                evals += m * NB
                if record:
                    trace.append(GRID[idx[:, :2, 0]].copy())
    i = best_q.argmax()
    out = (best_idx[i], best_q[i], evals)
    return out + (np.stack(trace, 1),) if record else out


def random_best(qf, n, rng, chunk=65536):
    best_q, best = -np.inf, None
    for s in range(0, n, chunk):
        idx = rng.integers(0, NB, (min(chunk, n - s), H, D))
        q = qf(idx)
        if q.max() > best_q:
            best_q, best = q.max(), idx[q.argmax()]
    return best, best_q


# ----------------------------------------------------------------------------- per-step Q
def per_step_qstar_map(p, v, h, tails):
    """Q*(s, a) on the 64x64 grid of a: max over the remaining h-1 steps (warm-started
    coordinate ascent from several tails, keep best)."""
    ax, ay = np.meshgrid(np.arange(NB), np.arange(NB), indexing="ij")
    first = np.stack([ax.ravel(), ay.ravel()], 1)  # (4096, 2)
    if h == 1:
        return rollout(p, v, GRID[first][:, None])[0].reshape(NB, NB)
    best = np.full(NB * NB, -np.inf)
    qf = lambda idx: rollout(p, v, GRID[idx])[0]
    for tail in tails:
        idx = np.concatenate([first[:, None], np.broadcast_to(tail[: h - 1], (NB * NB, h - 1, D))], 1)
        free = [(k, j) for k in range(1, h) for j in range(D)]
        idx = idx.copy()
        for _ in range(4):
            for k, j in free:
                c = np.repeat(idx[:, None], NB, 1)
                c[:, :, k, j] = np.arange(NB)
                idx[:, k, j] = qf(c.reshape(-1, h, D)).reshape(len(idx), NB).argmax(1)
        best = np.maximum(best, qf(idx))
    return best.reshape(NB, NB)


def interp(qmap_t, a):
    """Bilinear interpolation of a (64,64) map (index [x,y]) at actions a (n,2) in [-1,1]."""
    g = torch.stack([a[:, 1], a[:, 0]], -1).view(1, -1, 1, 2)  # grid_sample: x->W (y dim), y->H (x dim)
    return torch.nn.functional.grid_sample(qmap_t.view(1, 1, NB, NB), g, align_corners=True).view(-1)


def actor_ascent(qmap, init, steps=400, lr=0.02):
    """TD3-style deterministic actor: a = tanh(z), gradient ascent on Q(s, a)."""
    qt = torch.tensor(qmap, dtype=torch.float32)
    z = torch.atanh(torch.tensor(np.clip(init, -0.99, 0.99), dtype=torch.float32)).requires_grad_()
    opt = torch.optim.Adam([z], lr=lr)
    path = [torch.tanh(z).detach().numpy().copy()]
    for _ in range(steps):
        opt.zero_grad()
        (-interp(qt, torch.tanh(z)).sum()).backward()
        opt.step()
        path.append(torch.tanh(z).detach().numpy().copy())
    return np.stack(path, 1)  # (n, steps+1, 2)


def gaussian_actor(qmap, mu0, log_std0, alpha, steps=600, lr=0.02, n_samp=256, seed=0):
    """SAC-style Gaussian actor (pre-tanh), reparameterized ascent on E[Q] + alpha * entropy."""
    g = torch.Generator().manual_seed(seed)
    qt = torch.tensor(qmap, dtype=torch.float32)
    mu = torch.tensor(mu0, dtype=torch.float32).requires_grad_()
    ls = torch.full((2,), float(log_std0)).requires_grad_()
    opt = torch.optim.Adam([mu, ls], lr=lr)
    hist = []
    for _ in range(steps):
        eps = torch.randn(n_samp, 2, generator=g)
        u = mu + ls.exp() * eps
        a = torch.tanh(u)
        logp = (-0.5 * eps**2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - torch.log(1 - a**2 + 1e-6).sum(-1)
        loss = -(interp(qt, a) - alpha * logp).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append((torch.tanh(mu).detach().numpy().copy(), ls.exp().detach().numpy().copy()))
    return hist


def nearest_bin(a):
    return np.abs(GRID[None, None] - np.asarray(a)[..., None]).argmin(-1)


def per_step_policy_chunk(choose):
    """Execute a per-step policy for H steps; choose(p, v, h) -> action (2,)."""
    p, v, acts = P0.copy(), V0.copy(), []
    for k in range(H):
        a = choose(p, v, H - k)
        acts.append(a)
        _, p, v, _ = rollout(p, v, np.asarray(a)[None, None])
        p, v = p[0], v[0]
    return np.array(acts)


# ----------------------------------------------------------------------------- PL fit
def fit_pl(idx, y, pairs, lam, tau, theta0, n_pl=None):
    """min mean (Q - y)^2 + lam * mean_data sum_cells [tau*logsumexp_v Q(A_c<-v)/tau - Q(A)]
    (the PL conservative term, written in Q units). Convex in theta (Q is linear in theta).
    The PL term uses the first n_pl data chunks (memory: n_pl x 8 cells x 64 feature rows)."""
    n = min(len(idx), n_pl or len(idx))
    X = torch.tensor(features(idx, pairs), dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y, dtype=torch.float32, device=DEVICE)
    var = torch.cat([torch.tensor(features(cell_variants(idx[:n], k, j), pairs), dtype=torch.float32)
                     .view(n, 1, NB, -1) for k in range(H) for j in range(D)], 1).to(DEVICE)
    th = torch.tensor(theta0, dtype=torch.float32, device=DEVICE).requires_grad_()
    opt = torch.optim.LBFGS([th], max_iter=500, line_search_fn="strong_wolfe", tolerance_grad=1e-9)

    def closure():
        opt.zero_grad()
        q = X @ th
        loss = ((q - yt) ** 2).mean() + 1e-6 * (th**2).sum()
        if lam > 0:
            qv = var @ th  # (n, cells, 64)
            loss = loss + lam * (tau * torch.logsumexp(qv / tau, -1) - q[:n, None]).sum(1).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return th.detach().cpu().numpy().astype(np.float64)


# ============================================================================= main
def main():
    t0 = time.time()
    rng = np.random.default_rng(1)
    res = {}

    # ---- ground-truth optima: coordinate ascent from many starts, split by mode
    idx, q = coord_ascent(q_true, rng.integers(0, NB, (400, H, D)), sweeps=8)
    big = [gibbs(q_true, 64, 64, np.random.default_rng(s))[0] for s in range(4)]  # annealed polish
    idx, q = np.concatenate([idx, big]), np.concatenate([q, q_true(np.stack(big))])
    side = GRID[idx][:, :, 0].sum(1)
    opt_right, opt_left = idx[np.where(side > 0, q, -np.inf).argmax()], idx[np.where(side < 0, q, -np.inf).argmax()]
    q_right, q_left = q_true(opt_right[None])[0], q_true(opt_left[None])[0]
    opt = opt_right if q_right > q_left else opt_left
    q_opt = max(q_right, q_left)
    q_zero = q_true(np.full((1, H, D), NB // 2))[0]
    rand_q = q_true(rng.integers(0, NB, (100000, H, D)))
    res["true"] = dict(q_opt=q_opt, q_right_mode=q_right, q_left_mode=q_left,
                       basin_frac_right=float((side > 0).mean()), q_zero_chunk=q_zero,
                       q_random_mean=rand_q.mean(), q_random_p99=np.quantile(rand_q, 0.99),
                       opt_right=GRID[opt_right].round(3).tolist(), opt_left=GRID[opt_left].round(3).tolist())
    print("true", res["true"])

    # ---- fit Q_pair on random + perturbed chunks
    def perturbed(center, n, sig):
        return nearest_bin(np.clip(GRID[center][None] + sig * rng.standard_normal((n, H, D)), -1, 1))

    def dataset(n):
        parts = [rng.integers(0, NB, (n, H, D))]
        for c in (opt_right, opt_left):
            for s in (0.05, 0.15, 0.3):
                parts.append(perturbed(c, n // 3, s))
        return np.concatenate(parts)

    tr, te_rand, te_near = dataset(20000), rng.integers(0, NB, (5000, H, D)), np.concatenate(
        [perturbed(c, 2500, 0.15) for c in (opt_right, opt_left)])
    ytr = q_true(tr)
    fits = {}
    for name, pairs in [("unary", []), ("band", BAND_PAIRS), ("full", FULL_PAIRS)]:
        qf = q_fit_fn(fit_lstsq(tr, ytr, pairs), pairs)
        fits[name] = qf
        res[f"r2_{name}"] = dict(random=r2(qf(te_rand), q_true(te_rand)), near_opt=r2(qf(te_near), q_true(te_near)),
                                 n_params=int(1 + 4 * NC + 4 * len(pairs)))
    q_band = fits["band"]
    # fitted argmax
    fa, fa_q, _ = gibbs(q_band, 64, 64, rng)
    fa_true = q_true(fa[None])[0]
    res["fitted_argmax"] = dict(believed=fa_q, true=fa_true, regret=q_opt - fa_true,
                                linf_to_opt=float(np.abs(GRID[fa] - GRID[opt]).max()),
                                same_side=bool(np.sign(GRID[fa][:, 0].sum()) == np.sign(GRID[opt][:, 0].sum())),
                                chunk=GRID[fa].round(3).tolist())
    print("r2", {k: v for k, v in res.items() if k.startswith("r2")}, "\nfitted argmax", res["fitted_argmax"])

    # ---- Fig 1: slices at the optimum, true vs fitted
    def slice_map(qf, base, c1, c2):
        a, b = np.meshgrid(np.arange(NB), np.arange(NB), indexing="ij")
        idx = np.repeat(base[None], NB * NB, 0)
        idx[:, c1[0], c1[1]], idx[:, c2[0], c2[1]] = a.ravel(), b.ravel()
        return qf(idx).reshape(NB, NB)

    slices = [((0, 0), (1, 0), "a_0[x]", "a_1[x]"), ((0, 0), (0, 1), "a_0[x]", "a_0[y]")]
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6), constrained_layout=True)
    ext = [-1, 1, -1, 1]
    for r, (c1, c2, l1, l2) in enumerate(slices):
        mt, mf = slice_map(q_true, opt, c1, c2), slice_map(q_band, opt, c1, c2)
        lo, hi = q_opt - 2.0, q_opt
        for c, (m, ttl) in enumerate([(mt, "true chunk Q"), (mf, "fitted Q_pair (banded)")]):
            im = axs[r, c].imshow(m.T, origin="lower", extent=ext, cmap=CMAP, vmin=lo, vmax=hi, aspect="auto")
            axs[r, c].contour(GRID, GRID, m.T, levels=np.linspace(lo, hi, 9), colors=TXT2, linewidths=0.4)
            i, j = np.unravel_index(m.argmax(), m.shape)
            axs[r, c].plot(GRID[i], GRID[j], "o", ms=9, mfc=C2, mec="white", mew=1.5, label="argmax of this map")
            axs[r, c].plot(GRID[opt[c1]], GRID[opt[c2]], "x", ms=9, color=C1, mew=2, label="true chunk optimum")
            axs[r, c].set(xlabel=l1, ylabel=l2, title=f"{ttl}: {l1} vs {l2}")
            fig.colorbar(im, ax=axs[r, c], shrink=0.85, label="Q (clipped below opt - 2)")
        axs[r, 0].legend(loc="lower right", fontsize=7, framealpha=0.9)
        err = mf - mt
        im = axs[r, 2].imshow(err.T, origin="lower", extent=ext, cmap="RdBu_r", vmin=-np.abs(err).max(),
                              vmax=np.abs(err).max(), aspect="auto")
        axs[r, 2].set(xlabel=l1, ylabel=l2, title="fitted - true")
        fig.colorbar(im, ax=axs[r, 2], shrink=0.85, label="Q error")
    fig.suptitle(f"Fig 1. Slices through the optimum (other 6 cells fixed). Held-out R^2: banded "
                 f"{res['r2_band']['random']:.3f} random / {res['r2_band']['near_opt']:.3f} near-opt; "
                 f"unary-only {res['r2_unary']['random']:.3f} / {res['r2_unary']['near_opt']:.3f}")
    fig.savefig(OUT / "fig1_landscape.png", dpi=130)
    plt.close(fig)

    # ---- Fig 2: Gibbs chains over the profile landscape (max over the other 6 cells)
    def profile_map(qf):
        a, b = np.meshgrid(np.arange(NB), np.arange(NB), indexing="ij")
        best = np.full(NB * NB, -np.inf)
        free = [(k, j) for k in range(H) for j in range(D) if (k, j) not in [(0, 0), (1, 0)]]
        for base in (opt_right, opt_left):
            idx = np.repeat(base[None], NB * NB, 0)
            idx[:, 0, 0], idx[:, 1, 0] = a.ravel(), b.ravel()
            best = np.maximum(best, coord_ascent(qf, idx, free, sweeps=3)[1])
        return best.reshape(NB, NB)

    prof = profile_map(q_true)
    lo = q_opt - 1.0
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3), constrained_layout=True)
    settings = [("fixed tau = 0.003 (greedy)", dict(fixed_tau=0.003)),
                ("fixed tau = 0.1 (hot)", dict(fixed_tau=0.1)),
                ("annealed tau 0.3 -> 0.003", dict(tau0=0.3, tau1=0.003))]
    gib_cols = [C1, C2, C3, C4, C5, TXT2]
    res["fig2"] = {}
    for ax, (ttl, kw) in zip(axs, settings):
        ax.imshow(prof.T, origin="lower", extent=ext, cmap=CMAP, vmin=lo, vmax=q_opt, aspect="auto")
        ax.contour(GRID, GRID, prof.T, levels=np.linspace(lo, prof.max(), 9), colors=TXT2, linewidths=0.4)
        r = np.random.default_rng(7)
        bi, bq, _, tr_ = gibbs(q_true, 6, 12, r, record=True, **kw)
        finals = []
        for c in range(6):
            pts = tr_[c]
            ax.plot(pts[:, 0], pts[:, 1], "-", color=gib_cols[c], lw=1.0, alpha=0.8)
            ax.plot(pts[0, 0], pts[0, 1], "s", ms=6, color=gib_cols[c], mec="white")
            ax.plot(pts[-1, 0], pts[-1, 1], "o", ms=8, color=gib_cols[c], mec="white", mew=1.5)
            finals.append(float(pts[-1, 0] + pts[-1, 1]))
        ax.plot(GRID[opt_right[0, 0]], GRID[opt_right[1, 0]], "*", ms=14, color="white", mec="k", label="right mode (global)")
        ax.plot(GRID[opt_left[0, 0]], GRID[opt_left[1, 0]], "P", ms=11, color="white", mec="k", label="left mode (local)")
        ax.set(xlabel="a_0[x]", ylabel="a_1[x]", title=f"{ttl}\nbest Q = {bq:.3f} (opt {q_opt:.3f})")
        res["fig2"][ttl] = dict(best_q=bq, n_chains_end_right=int(sum(f > 0 for f in finals)))
    axs[0].legend(loc="lower right", fontsize=7)
    fig.suptitle("Fig 2. Six Gibbs chains (12 sweeps over all 8 cells), projected on (a_0[x], a_1[x]). "
                 "Background = true Q maximized over the other 6 cells. Square = start, circle = end.")
    fig.savefig(OUT / "fig2_gibbs_chains.png", dpi=130)
    plt.close(fig)
    print("fig2", res["fig2"])

    # ---- Fig 3: what a per-step Q sees at s_0
    tails = [opt_right[1:], opt_left[1:], np.full((H - 1, D), NB // 2)] + list(
        np.random.default_rng(11).integers(0, NB, (5, H - 1, D)))
    qstar0 = per_step_qstar_map(P0, V0, H, tails)
    a, b = np.meshgrid(np.arange(NB), np.arange(NB), indexing="ij")
    first = np.stack([a.ravel(), b.ravel()], 1)
    coast = q_true(np.concatenate([first[:, None], np.full((NB * NB, H - 1, D), NB // 2)], 1)).reshape(NB, NB)
    # per-step Q of a policy that commits to each route with prob 1/2 for the rest of the chunk
    mix = 0.5 * (q_true(np.concatenate([first[:, None], np.broadcast_to(opt_right[1:], (NB * NB, H - 1, D))], 1))
                 + q_true(np.concatenate([first[:, None], np.broadcast_to(opt_left[1:], (NB * NB, H - 1, D))], 1))
                 ).reshape(NB, NB)
    inits = np.concatenate([np.zeros((1, 2)), np.random.default_rng(3).normal(0, 0.3, (7, 2)),
                            np.array([[0.8, 0.5], [0.6, -0.6]])])
    det_paths = actor_ascent(qstar0, inits)
    det_end = det_paths[:, -1]
    det_q = interp(torch.tensor(qstar0, dtype=torch.float32), torch.tensor(det_end, dtype=torch.float32)).numpy()
    gau = gaussian_actor(qstar0, [0.0, 0.0], np.log(1.0), alpha=0.05)
    gau_mu = np.array([h[0] for h in gau])
    gau_mu_pre = np.arctanh(np.clip(gau_mu, -0.999, 0.999))
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, (m, ttl) in zip(axs, [(qstar0, "Q*(s, a_0) = max over a_1..a_3"),
                                  (coast, "Q(s, a_0), then coast (a=0)"),
                                  (mix, "Q(s, a_0), rest = 50/50 left/right route")]):
        lo, hi = m.max() - 1.0, m.max()  # per-panel range: top 1.0 Q units of each map
        im = ax.imshow(m.T, origin="lower", extent=ext, cmap=CMAP, vmin=lo, vmax=hi, aspect="auto")
        ax.contour(GRID, GRID, m.T, levels=np.linspace(lo, hi, 9), colors=TXT2, linewidths=0.4)
        fig.colorbar(im, ax=ax, shrink=0.85, label=f"Q (max {hi:.3f})")
        i, j = np.unravel_index(m.argmax(), m.shape)
        ax.plot(GRID[i], GRID[j], "o", ms=9, mfc=C2, mec="white", mew=1.5, label="argmax of this Q")
        ax.plot(*GRID[opt[0]], "*", ms=14, color="white", mec="k", label="a_0 of true chunk optimum")
        ax.set(xlabel="a_0[x]", ylabel="a_0[y]", title=ttl)
    for n in range(len(inits)):
        axs[0].plot(det_paths[n, :, 0], det_paths[n, :, 1], "-", color=C1, lw=1.2)
        axs[0].plot(*det_paths[n, -1], "o", ms=6, color=C1, mec="white")
    gs = np.tanh(gau_mu_pre[-1] + gau[-1][1] * np.random.default_rng(5).standard_normal((300, 2)))
    axs[0].scatter(gs[:, 0], gs[:, 1], s=4, color=C3, alpha=0.5, label="final Gaussian actor samples")
    axs[0].plot(gau_mu[:, 0], gau_mu[:, 1], "-", color=C3, lw=2, label="Gaussian actor mean (SAC-style)")
    axs[0].plot([], [], "-o", color=C1, label="TD3 actor ascent (10 inits)")
    axs[0].legend(loc="lower left", fontsize=7, framealpha=0.9)
    n_right = int((det_end[:, 0] > 0).sum())
    res["fig3"] = dict(det_actor_end_right=f"{n_right}/{len(inits)}", det_actor_q_mean=float(det_q.mean()),
                       det_actor_from_zero=det_end[0].round(3).tolist(),
                       gauss_final_mu=gau_mu[-1].round(3).tolist(), gauss_final_std=gau[-1][1].round(3).tolist(),
                       qstar0_max=float(qstar0.max()),
                       coast_argmax=GRID[list(np.unravel_index(coast.argmax(), coast.shape))].round(3).tolist(),
                       mix_argmax=GRID[list(np.unravel_index(mix.argmax(), mix.shape))].round(3).tolist(),
                       mix_max=float(mix.max()))
    fig.suptitle(f"Fig 3. Per-step views at s_0. Actor ascent ends on the global (right) side for {n_right}/"
                 f"{len(inits)} inits; the init at a=0 goes to {det_end[0].round(2)}.")
    fig.savefig(OUT / "fig3_per_step_q.png", dpi=130)
    plt.close(fig)
    print("fig3", res["fig3"])

    # ---- Fig 4: test-time scaling
    # per-step baselines, executed step by step (each re-plans from the real next state)
    def greedy_coast(p, v, h):
        c = np.concatenate([first[:, None], np.full((NB * NB, h - 1, D), NB // 2)], 1)
        return GRID[first[rollout(p, v, GRID[c])[0].argmax()]]

    def td3_actor(p, v, h, init=np.zeros(2)):
        tails_h = [opt_right[H - h + 1:], opt_left[H - h + 1:], np.full((h - 1, D), NB // 2)] + list(
            np.random.default_rng(11).integers(0, NB, (5, h - 1, D)))
        m = per_step_qstar_map(p, v, h, tails_h)
        return actor_ascent(m, init[None])[0, -1]

    greedy_q = q_true(nearest_bin(per_step_policy_chunk(greedy_coast))[None])[0]
    actor_qs = []
    for init in inits[:5]:
        ch = per_step_policy_chunk(lambda p, v, h, init=init: td3_actor(p, v, h, init))
        actor_qs.append(q_true(nearest_bin(ch)[None])[0])
    res["baselines"] = dict(greedy_coast=greedy_q, td3_actor_from_inits=[round(x, 4) for x in actor_qs])
    print("baselines", res["baselines"])

    Ks, Ms, seeds = [1, 2, 4, 8, 16, 32], [1, 4, 16], 16
    WARM = dict(tau0=0.03, tau1=0.003)  # warm-started search: short, cold anneal

    def warm_init(r, m):
        """Previous plan on the left (local) route, perturbed: stands in for the shifted chunk."""
        return nearest_bin(np.clip(GRID[opt_left][None] + 0.12 * r.standard_normal((m, H, D)), -1, 1))

    def run_search(qf, m, k, warm, seed):
        r = np.random.default_rng(seed)
        idx, believed, ev = gibbs(qf, m, k, r, init=warm_init(r, m) if warm else None, **(WARM if warm else {}))
        return q_true(idx[None])[0], believed, ev

    th_band_pl = fit_pl(tr, ytr, BAND_PAIRS, 0.3, 0.05, fit_lstsq(tr, ytr, BAND_PAIRS), n_pl=4000)
    q_band_pl = q_fit_fn(th_band_pl, BAND_PAIRS)
    res["r2_band_pl"] = dict(random=r2(q_band_pl(te_rand), q_true(te_rand)), near_opt=r2(q_band_pl(te_near), q_true(te_near)))
    curves = {}
    for M in Ms:
        for K in Ks:
            row = {}
            for name, qf, warm in [("true", q_true, False), ("true_warm", q_true, True),
                                   ("fit", q_band, False), ("fit_warm", q_band, True),
                                   ("fitpl", q_band_pl, False), ("fitpl_warm", q_band_pl, True)]:
                out = np.array([run_search(qf, M, K, warm, 1000 + s) for s in range(seeds)])
                row[name], row[name + "_believed"], row["evals"] = out[:, 0].mean(), out[:, 1].mean(), out[0, 2]
            curves[(M, K)] = row
    rand = {}
    for n in sorted({int(v["evals"]) for v in curves.values()}):
        rt, rf, rfb = [], [], []
        for s in range(seeds):
            r = np.random.default_rng(5000 + s)
            rt.append(random_best(q_true, n, r)[1])
            i2, b2 = random_best(q_band, n, r)
            rf.append(q_true(i2[None])[0])
            rfb.append(b2)
        rand[n] = dict(true=np.mean(rt), fit=np.mean(rf), fit_believed=np.mean(rfb))
    res["scaling"] = {f"M{M}_K{K}": {k: round(float(x), 4) for k, x in v.items()} for (M, K), v in curves.items()}
    res["random_best_of_n"] = {str(n): {k: round(float(x), 4) for k, x in v.items()} for n, v in rand.items()}

    fig, axs = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    mcols = {1: C1, 4: C2, 16: C3}
    ns = sorted(rand)
    evs = lambda M: [curves[(M, K)]["evals"] for K in Ks]

    def refs(ax):
        ax.axhline(q_opt, color="k", lw=1, ls="--", label=f"true optimum {q_opt:.3f}")
        ax.axhline(q_left, color=TXT2, lw=1, ls="-.", label=f"left (local) mode {q_left:.3f}")
        ax.axhline(greedy_q, color=C5, lw=2, label=f"per-step greedy on coast-Q {greedy_q:.3f}")
        ax.axhline(np.mean(actor_qs), color=TXT2, lw=2, ls=(0, (1, 1)),
                   label=f"TD3 actor on exact Q*, 5 inits {np.mean(actor_qs):.3f}")

    ax = axs[0]
    for M in Ms:
        ax.plot(evs(M), [curves[(M, K)]["true"] for K in Ks], "-o", color=mcols[M], lw=2, ms=5,
                label=f"Gibbs M={M}, K=1..32 (random init)")
    ax.plot(evs(16), [curves[(16, K)]["true_warm"] for K in Ks], "--^", color=C3, lw=1.5, ms=5,
            label="Gibbs M=16, warm start on left route")
    ax.plot(ns, [rand[n]["true"] for n in ns], "-s", color=C4, lw=2, ms=5, label="best-of-N random (same evals)")
    refs(ax)
    ax.set(title="(a) search on the TRUE chunk Q (oracle energy)", ylabel="true Q of selected chunk")
    ax.set_ylim(min(rand[ns[0]]["true"], greedy_q) - 0.05, q_opt + 0.03)
    ax.legend(fontsize=7, loc="lower right")
    ax = axs[1]
    for M in Ms:
        ax.plot(evs(M), [curves[(M, K)]["fit"] for K in Ks], "-o", color=mcols[M], lw=2, ms=5,
                label=f"Gibbs M={M} on fit (random init)")
    ax.plot(evs(16), [curves[(16, K)]["fit_warm"] for K in Ks], "--^", color=C3, lw=1.5, ms=5,
            label="Gibbs M=16 on fit, warm start")
    ax.plot(evs(16), [curves[(16, K)]["fitpl_warm"] for K in Ks], "--D", color=C5, lw=1.5, ms=5,
            label="Gibbs M=16 on fit+PL(0.3), warm start")
    ax.plot(evs(16), [curves[(16, K)]["fitpl"] for K in Ks], "-D", color=C5, lw=1.5, ms=5,
            label="Gibbs M=16 on fit+PL(0.3), random init")
    ax.plot(ns, [rand[n]["fit"] for n in ns], "-s", color=C4, lw=2, ms=5, label="best-of-N random on fit")
    refs(ax)
    ax.set(title="(b) search on the FITTED banded Q_pair, scored on true Q", ylabel="true Q of selected chunk")
    ax.legend(fontsize=6.5, loc="center right", framealpha=0.95)
    ax = axs[2]
    for M in Ms:
        ax.plot(evs(M), [curves[(M, K)]["fit_believed"] - curves[(M, K)]["fit"] for K in Ks], "-o",
                color=mcols[M], lw=2, ms=5, label=f"Gibbs M={M}, random init")
    ax.plot(evs(16), [curves[(16, K)]["fit_warm_believed"] - curves[(16, K)]["fit_warm"] for K in Ks], "--^",
            color=C3, lw=1.5, ms=5, label="Gibbs M=16, warm start")
    for key, ls in [("fitpl_warm", "--D"), ("fitpl", "-D")]:
        ax.plot(evs(16), [curves[(16, K)][key + "_believed"] - curves[(16, K)][key] for K in Ks], ls,
                color=C5, lw=1.5, ms=5, label=f"Gibbs M=16 on fit+PL, {'warm' if 'warm' in key else 'random init'}")
    ax.plot(ns, [rand[n]["fit_believed"] - rand[n]["fit"] for n in ns], "-s", color=C4, lw=2, ms=5,
            label="best-of-N random")
    ax.axhline(0, color=TXT2, lw=1)
    ax.set(title="(c) exploitation gap = believed (fitted) - true", ylabel="Q units")
    ax.legend(fontsize=7, loc="upper left")
    for ax in axs:
        ax.set(xscale="log", xlabel="Q evaluations (M chains x K sweeps x 8 cells x 64)")
    fig.suptitle(f"Fig 4. Test-time scaling, {seeds} seeds per point. Random init anneals tau 0.3 -> 0.003; "
                 f"warm start anneals 0.03 -> 0.003 from a perturbed left-route chunk.")
    fig.savefig(OUT / "fig4_scaling.png", dpi=130)
    plt.close(fig)

    # ---- Fig 5: narrow data, with / without the PL conservative term
    n_data = 1500
    data = perturbed(opt_left, n_data, 0.12)  # behaviour policy took the left route, with noise
    ydata = q_true(data)
    held = perturbed(opt_left, 2000, 0.12)
    th_mse = fit_lstsq(data, ydata, BAND_PAIRS)
    tau_pl = 0.05
    lams = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]
    pl = {}
    for lam in lams:
        th = th_mse if lam == 0 else fit_pl(data, ydata, BAND_PAIRS, lam, tau_pl, th_mse)
        qf = q_fit_fn(th, BAND_PAIRS)
        row = dict(r2_in_dist=r2(qf(held), q_true(held)), theta=th)
        for name, warm, k in [("rand", False, 32), ("warm", True, 8)]:
            out = np.array([run_search(qf, 16, k, warm, 9000 + s) for s in range(8)])
            row[f"{name}_true"], row[f"{name}_believed"] = out[:, 0].mean(), out[:, 1].mean()
            row[f"{name}_gap"] = row[f"{name}_believed"] - row[f"{name}_true"]
        pl[lam] = row
    res["pl"] = {str(k): {kk: round(float(vv), 4) for kk, vv in v.items() if kk != "theta"} for k, v in pl.items()}
    res["pl_data"] = dict(n=n_data, sigma=0.12, max_return=ydata.max(), tau=tau_pl)
    print("pl", res["pl"])

    fig, axs = plt.subplots(1, 4, figsize=(17, 4.4), constrained_layout=True)
    x = np.arange(len(lams))
    for ax, name, ttl in [(axs[0], "warm", "(a) warm-started Gibbs (M=16, K=8)"),
                          (axs[1], "rand", "(b) random-init Gibbs (M=16, K=32)")]:
        ax.plot(x, [pl[l][f"{name}_believed"] for l in lams], "-o", color=C1, lw=2, label="believed (fitted Q)")
        ax.plot(x, [pl[l][f"{name}_true"] for l in lams], "-s", color=C2, lw=2, label="true Q")
        ax.axhline(ydata.max(), color=TXT2, ls=":", lw=1, label=f"best data chunk {ydata.max():.3f}")
        ax.set(xticks=x, xticklabels=[str(l) for l in lams], xlabel="PL weight lambda (tau = 0.05)",
               ylabel="Q of search result", title=ttl, yscale="symlog")
        ax.legend(fontsize=7)
    mt = slice_map(q_true, opt_left, (0, 0), (1, 0))
    for ax, lam, ttl in [(axs[2], 0.0, "(c) MSE only"), (axs[3], 1.0, "(d) MSE + PL, lambda = 1")]:
        mf = slice_map(q_fit_fn(pl[lam]["theta"], BAND_PAIRS), opt_left, (0, 0), (1, 0))
        im = ax.imshow((mf - mt).T, origin="lower", extent=ext, cmap="RdBu_r", aspect="auto",
                       norm=matplotlib.colors.SymLogNorm(0.1, vmin=-100, vmax=100))
        ax.contour(GRID, GRID, mf.T, levels=[ydata.max()], colors="k", linewidths=1.5)
        ax.scatter(GRID[data[:300, 0, 0]], GRID[data[:300, 1, 0]], s=4, color="#0b0b0b", alpha=0.35)
        ax.plot([], [], "o", ms=4, color="#0b0b0b", alpha=0.5, label="data chunks")
        ax.plot([], [], color="k", lw=1.5, label="fit = best data return")
        ax.set(xlabel="a_0[x]", ylabel="a_1[x]", title=f"{ttl}: fitted - true Q")
        fig.colorbar(im, ax=ax, shrink=0.85, label="overestimate (red) / under (blue), symlog")
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Fig 5. Fit from {n_data} chunks near the left route only (sigma 0.12). Warm-start exploitation gap: "
                 f"MSE {pl[0.0]['warm_gap']:.2f}, PL(1) {pl[1.0]['warm_gap']:.2f}; random init: "
                 f"MSE {pl[0.0]['rand_gap']:.1f}, PL(1) {pl[1.0]['rand_gap']:.1f}")
    fig.savefig(OUT / "fig5_pl_conservative.png", dpi=130)
    plt.close(fig)

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return round(float(o), 4) if isinstance(o, (float, np.floating)) else o

    (OUT / "results.json").write_text(json.dumps(clean(res), indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
