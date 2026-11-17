"""Signal/noise, chaos-vs-K, component and normalization statistics from gram.py's Grams and harness stats.

Signal model: u_v = s(t_v) + n_v, agents independent. The population's expected direction at ages t, t' has
kernel S(t, t') = E <u_v, u_w> over DISTINCT agents (same-agent pairs carry persistent noise and are excluded),
estimated by averaging the Gram over distinct-agent pairs in age bins. For any estimator X = sum_v w_v u_v:
|X|^2 = w^T G w exactly, and its alignment with the age-averaged expected direction sbar over an age window W is
<X, sbar> / (|X| |sbar|), with <u_v, sbar> = mean over w in W of distinct-agent G_vw, |sbar|^2 = mean of S over W.
"""
import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--gram", required=True)
p.add_argument("--stats", nargs="+", required=True)
p.add_argument("--out", required=True)
opts = p.parse_args()
Z = np.load(opts.gram)
G4, its, P, Ks = Z["gram"].astype(np.float64), Z["iterations"], int(Z["P"]), list(Z["Ks"])
G = G4.sum(0)
nT, nK = len(its), len(Ks)
V = nT * P * nK
T_, A_, K_ = np.unravel_index(np.arange(V), (nT, P, nK))
steps = (its[T_] - 1) * 16 * 1024  # lifetime steps before the rollout (no stagger, warmup 1)
valid = G.diagonal() > 0.5
# per-agent exact records
rec = {}
for path in opts.stats:
    z = np.load(path)
    for j in range(len(z["iteration"])):
        rec[(int(z["iteration"][j]), int(z["agent"][j]))] = {k: z[k][j] for k in
                                                              ("norm", "comp_norm", "error", "controls",
                                                               "per_snapshot_norm", "chain")}
out = {"iterations": [int(its[0]), int(its[-1])], "V": int(V)}


def idx(k, t_mask=None):
    m = valid & (K_ == Ks.index(k))
    if t_mask is not None:
        m &= t_mask[T_]
    return np.flatnonzero(m)


def distinct(a, b):
    return A_[a][:, None] != A_[b][None, :]


BIN = 8  # iterations per age bin (131k steps)
bins = (its - its[0]) // BIN
nb = bins.max() + 1
bin_steps = [float(np.mean((its[bins == b] - 1) * 16384)) for b in range(nb)]
out["bin_steps_M"] = [round(s / 1e6, 3) for s in bin_steps]


def kernel(Gm, k, k2=None):
    """Bin-level distinct-agent mean Gram between K=k and K=k2 vectors: (nb, nb)."""
    k2 = k2 or k
    S = np.full((nb, nb), np.nan)
    for a in range(nb):
        ia = idx(k, bins == a)
        for b in range(nb):
            ib = idx(k2, bins == b)
            if len(ia) and len(ib):
                S[a, b] = Gm[np.ix_(ia, ib)][distinct(ia, ib)].mean()
    return S


# ---- 1. signal vs noise ------------------------------------------------------------------------------------
res1 = {}
for k in Ks:
    S = kernel(G, k)
    d = np.diag(S)
    res1[k] = {"c_same_age": np.sqrt(np.clip(d, 0, None)).round(4).tolist(), "S_diag": d.round(5).tolist()}
    if k == 4:
        res1["S_K4_cos_between_bins"] = (S / np.sqrt(np.outer(np.clip(d, 1e-12, None), np.clip(d, 1e-12, None)))
                                         ).round(3).tolist()
        # c w.r.t. the age-averaged mean over 0-1M and 0-2M
        for name, hi in (("0_1M", 1e6), ("0_2M", 2.2e6)):
            W = np.array([s < hi for s in bin_steps])
            sbar2 = np.nanmean(S[np.ix_(W, W)])
            c_glob = [float(np.nanmean(S[b, W]) / np.sqrt(sbar2)) for b in range(nb)]
            res1[f"c_vs_agemean_{name}"] = np.round(c_glob, 4).tolist()
            res1[f"sbar_norm_{name}"] = float(np.sqrt(max(sbar2, 0)))
        # within-iteration LOO cosine, raw
        loo = []
        for t in range(nT):
            ii = idx(4, np.arange(nT) == t)
            if len(ii) < 3:
                loo.append(np.nan)
                continue
            g = G[np.ix_(ii, ii)]
            tot = g.sum(1)
            S_all = g.sum()
            c = (tot - 1) / np.sqrt(S_all - 2 * tot + 1)
            loo.append(float(c.mean()))
        res1["loo_cos_by_iteration"] = np.round(loo, 4).tolist()
        # temporal structure: same-agent vs distinct-agent cosine at lag L (in meta-steps)
        same, cross, mean_ac = {}, {}, {}
        i4 = idx(4)
        for L in (1, 2, 4, 8, 16, 32):
            a_, b_ = [], []
            dt = its[T_[i4]][:, None] - its[T_[i4]][None, :]
            sub = G[np.ix_(i4, i4)]
            sa = (A_[i4][:, None] == A_[i4][None, :]) & (dt == L)
            da = (A_[i4][:, None] != A_[i4][None, :]) & (dt == L)
            same[L], cross[L] = float(sub[sa].mean()) if sa.any() else None, float(sub[da].mean()) if da.any() else None
            # mean-gradient (16-agent unit mean) autocorrelation at lag L
            M = np.zeros((nT, len(i4)))
            for t in range(nT):
                sel = T_[i4] == t
                M[t, sel] = 1.0 / max(sel.sum(), 1)
            MG = M @ sub @ M.T
            dd = np.sqrt(np.clip(np.diag(MG), 1e-12, None))
            C = MG / np.outer(dd, dd)
            pos = {int(x): i for i, x in enumerate(its)}
            mean_ac[L] = float(np.nanmean([C[pos[x], pos[x + L]] for x in pos if x + L in pos]))
        res1["same_agent_cos_at_lag"] = same
        res1["distinct_agent_cos_at_lag"] = cross
        res1["mean16_cos_at_lag"] = mean_ac
out["1_signal"] = res1


# ---- staggered synthetic meta-steps and estimator accuracy (1 and 4) -----------------------------------------
def kappa(k, W):
    """<u_v, sbar_W> estimates for every v (distinct agents only) and |sbar_W|^2."""
    iw = idx(k, W)
    allv = np.flatnonzero(valid)
    cross = G[np.ix_(allv, iw)]
    mask = distinct(allv, iw)
    kap = np.full(V, np.nan)
    kap[allv] = (cross * mask).sum(1) / mask.sum(1)
    sub = G[np.ix_(iw, iw)]
    return kap, float(sub[distinct(iw, iw)].mean())


lifetime_iters = 61  # 1M / 16384
W1 = (its - 1) * 16384 < 1e6
kap, sbar2 = kappa(4, W1)
k4 = Ks.index(4)


def v_of(t_idx, a, k=k4):
    return (t_idx * P + a) * nK + k


# norms per v
norm_v = np.zeros(V)
for v in np.flatnonzero(valid):
    r = rec.get((int(its[T_[v]]), int(A_[v])))
    if r is not None:
        norm_v[v] = r["norm"][K_[v]]
it_index = {int(t): i for i, t in enumerate(its)}


def staggered_step(s):
    """v9-like meta-step s: slot a at lifetime iteration 2 + ((a + 1) * 61 // 16 + s) % 59."""
    vs = []
    for a in range(P):
        it = 3 + ((a + 1) * lifetime_iters // P + s) % (lifetime_iters - 3)
        if it in it_index and valid[v_of(it_index[it], a)]:
            vs.append(v_of(it_index[it], a))
    return np.array(vs)


def rms_weights(beta):
    """Per-agent running RMS of its own norm (EMA over its past meta-steps, synchronous data)."""
    w = np.zeros(V)
    for a in range(P):
        m2 = None
        for t in range(nT):
            v = v_of(t, a)
            if not valid[v]:
                continue
            m2 = norm_v[v] ** 2 if m2 is None else beta * m2 + (1 - beta) * norm_v[v] ** 2
            w[v] = norm_v[v] / np.sqrt(m2)
    return w


schemes = {"unit_mean": np.ones(V), "raw_mean": norm_v, "rms_0.9": rms_weights(0.9), "rms_0.99": rms_weights(0.99)}
res4 = {}
max_s = lifetime_iters - 3
for name, w in schemes.items():
    single, cum_acc = [], {}
    X = []  # per-step weight vectors (sparse as index, weight)
    for s in range(max_s):
        vs = staggered_step(s)
        if len(vs) == 0:
            continue
        ws = w[vs]
        num = float(ws @ kap[vs])
        den = float(np.sqrt(ws @ G[np.ix_(vs, vs)] @ ws))
        single.append(num / den / np.sqrt(sbar2))
        X.append((vs, ws, den))
    res4[name] = {"single_step_acc_mean": float(np.mean(single))}
    for per_step_norm in (False, True):  # True: each step's combined vector clipped/normalized (raw+clip)
        accs = {}
        for S_ in (1, 4, 16, 58):
            vals = []
            for start in range(0, len(X) - S_ + 1, max(1, S_ // 2)):
                vs = np.concatenate([x[0] for x in X[start:start + S_]])
                ws = np.concatenate([x[1] / (x[2] if per_step_norm else 1.0) for x in X[start:start + S_]])
                vals.append(float(ws @ kap[vs]) / float(np.sqrt(ws @ G[np.ix_(vs, vs)] @ ws)) / np.sqrt(sbar2))
            accs[S_] = float(np.mean(vals))
        res4[name]["window_acc_per_step_normed" if per_step_norm else "window_acc"] = accs
out["4_normalization_staggered_K4_vs_sbar_0_1M"] = res4
out["sbar2_K4_0_1M"] = sbar2

# ---- 2. chaos vs K --------------------------------------------------------------------------------------------
res2 = {}
norms = np.array([r["norm"] for r in rec.values()])
errs = np.array([r["error"] for r in rec.values()])
psn = np.array([r["per_snapshot_norm"] for r in rec.values()])
chains = np.array([r["chain"] for r in rec.values()])
full = chains == 16
res2["median_norm_by_K"] = dict(zip(map(str, Ks), np.nanmedian(norms[full], 0).tolist()))
res2["log10_norm_p10_p90_by_K"] = {str(k): np.nanpercentile(np.log10(norms[full, i]), [10, 50, 90]).round(2).tolist()
                                   for i, k in enumerate(Ks)}
# per-snapshot contribution norm by lag j (1 = newest write)
res2["median_snapshot_norm_by_lag"] = np.nanmedian(psn[full][:, ::-1], 0).tolist()
res2["error_median_by_K"] = dict(zip(map(str, Ks), np.nanmedian(errs[full], 0).tolist()))
res2["error_max_by_K"] = dict(zip(map(str, Ks), np.nanmax(errs[full], 0).tolist()))
res2["frac_over_0.05_by_K"] = dict(zip(map(str, Ks), np.nanmean(errs[full] > 0.05, 0).tolist()))
# per-agent cosine between K and K'
cosKK = np.full((nK, nK), np.nan)
for i in range(nK):
    for j in range(nK):
        a = np.flatnonzero(valid & (K_ == i))
        b = a - i + j
        ok = valid[b]
        cosKK[i, j] = np.mean(G[a[ok], b[ok]])
res2["per_agent_cos_K_vs_K"] = cosKK.round(3).tolist()
# signal per vote and truncation bias vs K=16 (age-averaged over 0-1M; K=16 needs chain 16, i.e. iteration >= 18)
W16 = W1 & (its >= 18)
cross = {}
for k in Ks:
    S_kk = kernel(G, k)
    S_k16 = kernel(G, k, 16)
    S_1616 = kernel(G, 16)
    m = np.array([s < 1e6 for s in bin_steps]) & np.array([its[bins == b].min() >= 18 for b in range(nb)])
    skk, s16, sk16 = (np.nanmean(x[np.ix_(m, m)]) for x in (S_kk, S_1616, S_k16))
    cross[k] = {"c_vs_own_agemean": float(np.sqrt(max(skk, 0))),
                "cos_agemean_K_vs_K16": float(sk16 / np.sqrt(max(skk, 1e-12) * max(s16, 1e-12)))}
res2["signal_and_bias_by_K_0_1M_iter18plus"] = cross
out["2_chaos"] = res2

# ---- 3. components and controls -------------------------------------------------------------------------------
comps = ("reader", "credit", "local_rules", "row_optimizer")
res3 = {"c_same_age_by_component_K4": {}, "share_of_sq_norm_K4": {}}
i4 = idx(4)
for c, name in enumerate(comps):
    dc = np.sqrt(np.clip(G4[c].diagonal(), 1e-30, None))
    Gc = G4[c] / np.outer(dc, dc)
    S = kernel(Gc, 4)
    res3["c_same_age_by_component_K4"][name] = np.sqrt(np.clip(np.diag(S), 0, None)).round(3).tolist()
    res3["share_of_sq_norm_K4"][name] = float(np.mean(G4[c].diagonal()[i4]))
ctrl = np.array([r["controls"] for r in rec.values()])        # (R, nK, 260): weight (4x64) then bias (4)
ages = np.array([(it - 1) * 16384 for (it, _a) in rec.keys()])
bias = ctrl[:, k4, 256:]                                       # gradients; descent moves bias by -grad
names = ("log_step", "momentum_logit", "log_sigma", "direct")
by_age = {}
edges = [0, 2.5e5, 5e5, 1e6, 1.5e6, 2.3e6]
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (ages >= lo) & (ages < hi) & np.isfinite(bias[:, 0])
    if not m.any():
        continue
    b = -bias[m]
    by_age[f"{lo / 1e6:g}-{hi / 1e6:g}M"] = {
        n: {"frac_descent_positive": float(np.mean(b[:, i] > 0)), "mean": float(b[:, i].mean()),
            "t": float(b[:, i].mean() / (b[:, i].std() / np.sqrt(len(b)) + 1e-30)), "n": int(m.sum())}
        for i, n in enumerate(names)}
res3["controls_bias_descent_by_age_K4"] = by_age
for kk in (1, 16):
    m = np.isfinite(ctrl[:, Ks.index(kk), 256])
    b = -ctrl[m, Ks.index(kk), 256:]
    res3[f"controls_bias_descent_all_K{kk}"] = {n: {"frac_pos": float(np.mean(b[:, i] > 0)),
                                                   "t": float(b[:, i].mean() / (b[:, i].std() / np.sqrt(len(b))))}
                                               for i, n in enumerate(names)}
# weight rows: cross-agent mean cosine per control row, same iteration and across all
w = ctrl[:, k4, :256].reshape(-1, 4, 64)
okw = np.isfinite(w[:, 0, 0])
w = w[okw]
wn = w / (np.linalg.norm(w, axis=-1, keepdims=True) + 1e-30)
mean_dir = wn.mean(0)
res3["controls_weight_row_meanvec_norm"] = dict(zip(names, np.linalg.norm(mean_dir, axis=-1).round(3).tolist()))
res3["controls_weight_row_chance_norm"] = float(1 / np.sqrt(len(w)))
out["3_components"] = res3


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


Path(opts.out).write_text(json.dumps(clean(out), indent=1))
print(json.dumps(clean({k: out[k] for k in ("1_signal",)})["1_signal"].get("4", {}), indent=None)[:2000])
