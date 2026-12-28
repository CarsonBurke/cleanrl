"""Within-life forward-in-time test: does local memory z foretell IMPROVEMENT? (Lead 769f07da).

Corpus: all 33 untouched non-handover 100-ep lives of the v5 Q-critic family (12 settings, seed=1).
Meanings, strict causality rules, baselines, and blind guesses pre-registered in
/var/tmp/oab/neon/reply_769f_prereg.md BEFORE running.

Includes two mandatory synthetic unit tests run BEFORE real data:
  UT1: Zero-improvement stationary life (y_100 = f(s) + noise) -> verifies (a),(b),(c) get R2_oos <= 0
       (zero temporal leakage!).
  UT2: Planted memory-driven improvement (Delta y driven by 1/(1+N_near) and rule_move, independent of
       place alone and turns lived alone) -> verifies (c) beats no_change, (a), and (b) cleanly, INCLUDING
       on the well-practised -> little-practised transfer split!
"""
import glob
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, DEV, T_MAX, short_life_name, config_group, classify_life_end

K_NB = 16
D_NEAR = 0.50
SUB_STRIDE = 5  # 180 evenly spaced turns per episode (t=0,5,...,895) for clean memory & fast exact ridge
LAM_GRID = (1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)
N_RFF = 256


def compute_y100_per_turn(R_ep: np.ndarray) -> np.ndarray:
    """R_ep: (E, 1000) -> (E, 900) mean per-turn reward over next 100 turns."""
    E, T = R_ep.shape
    cs = np.concatenate([np.zeros((E, 1), dtype=np.float64), np.cumsum(R_ep, axis=1, dtype=np.float64)], axis=1)
    return ((cs[:, 100 : T_MAX + 100] - cs[:, :T_MAX]) / 100.0).astype(np.float32)


@torch.no_grad()
def build_life_causal_table(S_ep: np.ndarray, A_ep: np.ndarray, R_ep: np.ndarray, er: np.ndarray):
    """
    Build strictly causal features and targets for subsampled turns (E, M=180) of ONE life.
    Every memory feature at episode e uses ONLY episodes < e (NEVER episode e or future!).
    State distance metric uses causal running std up to episode e-1 (so zero future scale leakage!).
    """
    E = len(S_ep)
    Y100 = compute_y100_per_turn(R_ep)  # (E, 900)
    sub_t = np.arange(0, T_MAX, SUB_STRIDE)  # M = 180 turns/ep
    M = len(sub_t)

    # Full-resolution pools on GPU for accurate k-NN lookup (use stride 2 = 450 ref turns/ep to keep 45k refs fast!)
    ref_stride = 2
    ref_t = np.arange(0, T_MAX, ref_stride)
    Mr = len(ref_t)

    S_q = torch.from_numpy(S_ep[:, sub_t, :]).to(DEV)      # (E, M, 17)
    UP_q = torch.cos(S_q[:, :, 1]) >= 0.0                  # (E, M)
    Y100_q = torch.from_numpy(Y100[:, sub_t]).to(DEV)      # (E, M)

    S_r = torch.from_numpy(S_ep[:, ref_t, :]).to(DEV)      # (E, Mr, 17)
    A_r = torch.from_numpy(A_ep[:, ref_t, :]).to(DEV)      # (E, Mr, 6)
    UP_r = torch.cos(S_r[:, :, 1]) >= 0.0                  # (E, Mr)
    Y100_r = torch.from_numpy(Y100[:, ref_t]).to(DEV)      # (E, Mr)

    # First pass (causal): compute b_100 and err_100 on every ref turn (p, u) for p = 1..E-1
    # using ONLY [max(0, p-5), p-1] so causal forecast errors in [e-5..e-1] are 100% strictly causal!
    err_r = torch.zeros((E, Mr), device=DEV, dtype=torch.float32)

    # Output arrays on CPU (E, M, ...)
    b100_q = np.full((E, M), np.nan, dtype=np.float32)
    b100_d = np.full((E, M), np.nan, dtype=np.float32)
    mem_feats = np.zeros((E, M, 8), dtype=np.float32)
    # mem_feats columns:
    #  0: log(1 + N_near)   (all prior episodes < e within d <= 0.50)
    #  1: d_NN_all          (median dist to K=16 nearest neighbors across all < e)
    #  2: recency_frac      (fraction of N_near from [e-5..e-1])
    #  3: rule_move_rms     (||h_recent - h_prev||_rms)
    #  4: act_spread_loc    (rms act SD in [e-5..e-1] neighbors)
    #  5: err_signed_loc    (mean causal err_100 in [e-5..e-1] neighbors = recent local trend!)
    #  6: err_abs_loc       (mean |err_100| in [e-5..e-1] neighbors)
    #  7: y100_sd_loc       (local SD of y_100 in [e-5..e-1] neighbors)

    # Future place-revisit targets (L_1ep, L_10ep)
    fut_1ep_y = np.full((E, M), np.nan, dtype=np.float32)
    fut_1ep_d = np.full((E, M), np.nan, dtype=np.float32)
    fut_10ep_y = np.full((E, M), np.nan, dtype=np.float32)
    fut_10ep_d = np.full((E, M), np.nan, dtype=np.float32)

    def knn_basic(qs, qu, rs, ru, k=K_NB):
        d2 = torch.cdist(qs, rs, p=2.0).pow(2) / 17.0
        d2 = d2.masked_fill(qu[:, None] != ru[None, :], 1e9)
        k_eff = min(k, rs.shape[0])
        vals, idx = torch.topk(d2, k=k_eff, dim=1, largest=False)
        d_med = vals.sqrt().median(dim=1).values
        return d2, d_med, idx

    for e in range(1, E):
        # Strictly causal state scale from S_r[0:e]
        s_past_all = S_r[:e].reshape(-1, 17)
        scale_e = s_past_all.std(dim=0, unbiased=True).clamp(min=1e-2)

        # Recent prior window [max(0, e-5), e-1]
        p_lo = max(0, e - 5)
        rs_rec = S_r[p_lo:e].reshape(-1, 17) / scale_e
        ru_rec = UP_r[p_lo:e].reshape(-1)
        ra_rec = A_r[p_lo:e].reshape(-1, 6)
        ry_rec = Y100_r[p_lo:e].reshape(-1)
        re_rec = err_r[p_lo:e].reshape(-1)

        # Update causal err_r[e] for ref turns in episode e (for use by later episodes > e!)
        qs_re = S_r[e] / scale_e
        _, _, idx_re = knn_basic(qs_re, UP_r[e], rs_rec, ru_rec, K_NB)
        err_r[e] = Y100_r[e] - ry_rec[idx_re].mean(dim=1)

        # Now compute features & baselines for query turns S_q[e]
        qs = S_q[e] / scale_e
        qu = UP_q[e]

        # 1. Recent prior [e-5..e-1] neighbors -> b_100, act_spread, forecast errors, recent count
        d2_rec, d_rec, idx_rec = knn_basic(qs, qu, rs_rec, ru_rec, K_NB)
        n_near_rec = (d2_rec <= (D_NEAR ** 2)).sum(dim=1).float()
        b_y = ry_rec[idx_rec].mean(dim=1)
        b_sd = ry_rec[idx_rec].std(dim=1, unbiased=True)
        a_nb = ra_rec[idx_rec]
        a_mean = a_nb.mean(dim=1)
        a_sd = ((a_nb - a_mean[:, None, :]).pow(2).mean(dim=(1, 2))).sqrt()
        # Exclude ep 0 from err_r stats (ep 0 has no prior error!)
        if p_lo == 0 and e == 1:
            e_sgn = torch.zeros_like(b_y)
            e_abs = torch.zeros_like(b_y)
        else:
            e_nb = re_rec[idx_rec]
            e_sgn = e_nb.mean(dim=1)
            e_abs = e_nb.abs().mean(dim=1)

        # 2. All prior episodes [0..e-1] -> N_near, d_NN_all, recency_frac
        if p_lo == 0:
            n_near_all = n_near_rec
            d_all = d_rec
        else:
            # Chunk over older episodes [0..p_lo-1] if needed, or single cdist (max 45k x 180 = 32 MB FP32, super fast!)
            rs_all = s_past_all / scale_e
            ru_all = UP_r[:e].reshape(-1)
            d2_all, d_all, _ = knn_basic(qs, qu, rs_all, ru_all, K_NB)
            n_near_all = (d2_all <= (D_NEAR ** 2)).sum(dim=1).float()
        rec_frac = n_near_rec / (n_near_all + 1.0)

        # 3. Recent rule movement: h([max(0,e-3)..e-1]) vs h([max(0,e-8)..max(1,e-3)-1])
        if e >= 2:
            r_hi = max(1, e - 3) if e >= 4 else e - 1
            r_lo = max(0, r_hi - 5)
            rs_r1 = S_r[r_hi:e].reshape(-1, 17) / scale_e
            ru_r1 = UP_r[r_hi:e].reshape(-1)
            ra_r1 = A_r[r_hi:e].reshape(-1, 6)
            rs_r0 = S_r[r_lo:r_hi].reshape(-1, 17) / scale_e
            ru_r0 = UP_r[r_lo:r_hi].reshape(-1)
            ra_r0 = A_r[r_lo:r_hi].reshape(-1, 6)
            _, _, idx_r1 = knn_basic(qs, qu, rs_r1, ru_r1, K_NB)
            _, _, idx_r0 = knn_basic(qs, qu, rs_r0, ru_r0, K_NB)
            h_diff = ra_r1[idx_r1].mean(dim=1) - ra_r0[idx_r0].mean(dim=1)
            rule_move = h_diff.pow(2).mean(dim=1).sqrt()
        else:
            rule_move = torch.zeros_like(b_y)

        b100_q[e] = b_y.cpu().numpy()
        b100_d[e] = d_rec.cpu().numpy()
        mem_feats[e, :, 0] = torch.log1p(n_near_all).cpu().numpy()
        mem_feats[e, :, 1] = d_all.clamp(max=5.0).cpu().numpy()
        mem_feats[e, :, 2] = rec_frac.cpu().numpy()
        mem_feats[e, :, 3] = rule_move.cpu().numpy()
        mem_feats[e, :, 4] = a_sd.cpu().numpy()
        mem_feats[e, :, 5] = e_sgn.cpu().numpy()
        mem_feats[e, :, 6] = e_abs.cpu().numpy()
        mem_feats[e, :, 7] = b_sd.cpu().numpy()

        # 4. Future place-revisit pay (used strictly as LABELS, NEVER as inputs!)
        if e + 1 < E:
            rs_f1 = S_r[e + 1] / scale_e
            _, df1, idxf1 = knn_basic(qs, qu, rs_f1, UP_r[e + 1], K_NB)
            fut_1ep_y[e] = Y100_r[e + 1][idxf1].mean(dim=1).cpu().numpy()
            fut_1ep_d[e] = df1.cpu().numpy()
        if e + 10 < E:
            rs_f10 = S_r[e + 1 : e + 11].reshape(-1, 17) / scale_e
            ru_f10 = UP_r[e + 1 : e + 11].reshape(-1)
            ry_f10 = Y100_r[e + 1 : e + 11].reshape(-1)
            _, df10, idxf10 = knn_basic(qs, qu, rs_f10, ru_f10, K_NB)
            fut_10ep_y[e] = ry_f10[idxf10].mean(dim=1).cpu().numpy()
            fut_10ep_d[e] = df10.cpu().numpy()

    # Episode-level trajectory pay & trends (per-turn units = er / 1000)
    ep_rate = (er / 1000.0).astype(np.float32)
    T_100 = Y100[:, sub_t] - b100_q  # (E, M)
    L_1ep = fut_1ep_y - b100_q
    L_10ep = fut_10ep_y - b100_q

    T_1ep = np.full((E, M), np.nan, dtype=np.float32)
    T_10ep = np.full((E, M), np.nan, dtype=np.float32)
    trend_1ep = np.zeros((E, M), dtype=np.float32)
    trend_10ep = np.zeros((E, M), dtype=np.float32)
    for e in range(1, E):
        if e + 1 < E:
            T_1ep[e, :] = ep_rate[e + 1] - ep_rate[e - 1]
        if e + 10 < E:
            T_10ep[e, :] = float(ep_rate[e + 1 : e + 11].mean()) - ep_rate[e - 1]
        # Causal recent episode trend (observed strictly before e!)
        e_prev = max(0, e - 3)
        trend_1ep[e, :] = ep_rate[e - 1] - ep_rate[e_prev]
        lo2 = max(0, e - 5)
        lo1 = max(0, lo2 - 5)
        if lo2 > lo1:
            trend_10ep[e, :] = float(ep_rate[lo2:e].mean() - ep_rate[lo1:lo2].mean())
        else:
            trend_10ep[e, :] = trend_1ep[e, :]

    # Turns lived features: [t_lived/100k, log(1 + e + t/1000)]
    e_grid = np.arange(E, dtype=np.float32)[:, None]
    t_grid = sub_t.astype(np.float32)[None, :]
    age_feats = np.stack([
        (e_grid * 1000.0 + t_grid) / 100000.0,
        np.log1p(e_grid + t_grid / 1000.0),
    ], axis=-1)  # (E, M, 2)

    return dict(
        S_q=S_ep[:, sub_t, :].astype(np.float32),
        age_feats=age_feats,
        mem_feats=mem_feats,
        b100_d=b100_d,
        fut_1ep_d=fut_1ep_d,
        fut_10ep_d=fut_10ep_d,
        targets=dict(T_100=T_100, T_1ep=T_1ep, T_10ep=T_10ep, L_1ep=L_1ep, L_10ep=L_10ep),
        trends=dict(
            T_100=mem_feats[:, :, 5],
            L_1ep=mem_feats[:, :, 5],
            L_10ep=mem_feats[:, :, 5],
            T_1ep=trend_1ep,
            T_10ep=trend_10ep,
        ),
    )


def make_rff_basis(X_tr: np.ndarray, X_te: np.ndarray, seed: int = 0, use_rff: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Standardize using X_tr ONLY, append fixed RFFs (lengthscale = sqrt(d)) + bias."""
    mu = X_tr.mean(axis=0)
    sd = np.maximum(X_tr.std(axis=0), 1e-4)
    Ztr = (X_tr - mu) / sd
    Zte = (X_te - mu) / sd
    if not use_rff:
        return np.column_stack([np.ones(len(Ztr)), Ztr]), np.column_stack([np.ones(len(Zte)), Zte])
    d = Ztr.shape[1]
    rng = np.random.default_rng(seed + d * 17)
    W = rng.normal(0.0, 1.0 / math.sqrt(d), size=(d, N_RFF))
    b = rng.uniform(0.0, 2.0 * math.pi, size=(1, N_RFF))
    s = math.sqrt(2.0 / N_RFF)
    Ftr = s * np.cos(Ztr @ W + b)
    Fte = s * np.cos(Zte @ W + b)
    return np.column_stack([np.ones(len(Ztr)), Ztr, Ftr]), np.column_stack([np.ones(len(Zte)), Zte, Fte])


def fit_predict_causal_ridge(
    X_tr: np.ndarray, y_tr: np.ndarray, ep_tr: np.ndarray, X_te: np.ndarray,
    use_rff: bool = True, seed: int = 0,
) -> np.ndarray:
    """
    Fit closed-form Ridge on (X_tr, y_tr) choosing lambda in LAM_GRID strictly by forward-in-time
    inner validation (earliest 70% of unique training episodes -> latest 30% of training episodes).
    """
    Ftr, Fte = make_rff_basis(X_tr, X_te, seed=seed, use_rff=use_rff)
    p = Ftr.shape[1]
    eye_p = np.eye(p, dtype=np.float64)
    eye_p[0, 0] = 0.0  # do not shrink intercept

    uniq_ep = np.unique(ep_tr)
    if len(uniq_ep) >= 3:
        split_idx = max(1, int(math.floor(0.70 * len(uniq_ep))))
        if split_idx >= len(uniq_ep):
            split_idx = len(uniq_ep) - 1
        cut_e = uniq_ep[split_idx]
        m_in = ep_tr < cut_e
        m_va = ~m_in
        Fi, yi = Ftr[m_in].astype(np.float64), y_tr[m_in].astype(np.float64)
        Fv, yv = Ftr[m_va].astype(np.float64), y_tr[m_va].astype(np.float64)
        G_in = Fi.T @ Fi
        rhs_in = Fi.T @ yi
        best_lam, best_mse = LAM_GRID[-1], float("inf")
        for lam in LAM_GRID:
            w = np.linalg.solve(G_in + lam * eye_p, rhs_in)
            mse = float(np.mean((Fv @ w - yv) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_lam = lam
    else:
        best_lam = 100.0

    Ftr64 = Ftr.astype(np.float64)
    ytr64 = y_tr.astype(np.float64)
    w_full = np.linalg.solve(Ftr64.T @ Ftr64 + best_lam * eye_p, Ftr64.T @ ytr64)
    return (Fte.astype(np.float64) @ w_full).astype(np.float64)


def eval_cut_target(
    tbl: dict, cut: int, tgt_name: str, use_rff: bool = True,
    ep_test_max: int = 89, harder_mode: bool = False, lp_quantile: float = 0.25,
) -> dict | None:
    """
    Strictly causal train (< cut with complete target before cut) -> test (e in [cut..ep_test_max]).
    If harder_mode=True: train on top 50% well-practised (highest log(1+N_near)) rows in train,
    test on post-cut rows with log(1+N_near) <= quantile(train, lp_quantile).
    """
    E, M, _ = tbl["S_q"].shape
    y_mat = tbl["targets"][tgt_name]
    tr_mat = tbl["trends"][tgt_name]

    # Strict causal training episode upper bound (target MUST finish strictly before episode `cut`!)
    if tgt_name == "T_100":
        e_tr_max = cut - 1
    elif tgt_name in ("T_1ep", "L_1ep"):
        e_tr_max = cut - 2
    elif tgt_name in ("T_10ep", "L_10ep"):
        e_tr_max = cut - 11
    else:
        raise ValueError(tgt_name)

    if e_tr_max < 1:
        return None

    # Validity masks (same-place gate for local targets)
    valid = np.isfinite(y_mat)
    if tgt_name in ("T_100", "L_1ep", "L_10ep"):
        valid &= np.isfinite(tbl["b100_d"]) & (tbl["b100_d"] <= D_NEAR)
    if tgt_name == "L_1ep":
        valid &= np.isfinite(tbl["fut_1ep_d"]) & (tbl["fut_1ep_d"] <= D_NEAR)
    if tgt_name == "L_10ep":
        valid &= np.isfinite(tbl["fut_10ep_d"]) & (tbl["fut_10ep_d"] <= D_NEAR)

    ep_idx = np.broadcast_to(np.arange(E)[:, None], (E, M))
    m_tr = valid & (ep_idx >= 1) & (ep_idx <= e_tr_max)
    m_te = valid & (ep_idx >= cut) & (ep_idx <= min(ep_test_max, E - 1))

    if harder_mode:
        # Rank places by causal N_near(e, t) WITHIN each episode e so well-practised vs little-practised
        # splits by PLACE familiarity rather than trivially splitting late episodes from early episodes!
        n_mat = tbl["mem_feats"][:, :, 0]
        m_tr_new = np.zeros_like(m_tr)
        m_te_new = np.zeros_like(m_te)
        for e in range(1, e_tr_max + 1):
            row_ok = m_tr[e]
            if row_ok.sum() >= 8:
                q50 = float(np.median(n_mat[e, row_ok]))
                m_tr_new[e] = row_ok & (n_mat[e] >= q50)
        for e in range(cut, min(ep_test_max, E - 1) + 1):
            row_ok = m_te[e]
            if row_ok.sum() >= 8:
                qlp = float(np.quantile(n_mat[e, row_ok], lp_quantile))
                m_te_new[e] = row_ok & (n_mat[e] <= qlp)
        m_tr, m_te = m_tr_new, m_te_new

    if m_tr.sum() < 30 or m_te.sum() < 20:
        return None

    S_tr, S_te = tbl["S_q"][m_tr], tbl["S_q"][m_te]
    A_tr, A_te = tbl["age_feats"][m_tr], tbl["age_feats"][m_te]
    M_tr, M_te = tbl["mem_feats"][m_tr], tbl["mem_feats"][m_te]
    y_tr, y_te = y_mat[m_tr].astype(np.float64), y_mat[m_te].astype(np.float64)
    ep_tr = ep_idx[m_tr]
    t_tr, t_te = tr_mat[m_tr].astype(np.float64), tr_mat[m_te].astype(np.float64)

    mse0 = float(np.mean(y_te ** 2))
    mae0 = float(np.mean(np.abs(y_te)))
    if mse0 < 1e-10:
        return None

    # Baselines: no_change (0), trend_raw (t_te), trend_damped (OLS on < cut)
    preds = {
        "no_change": np.zeros_like(y_te),
        "trend_raw": t_te,
    }
    # Causal damped trend: y ~ c0 + c1 * trend (2 params, fitted on < cut)
    Xt_tr = np.column_stack([np.ones(len(t_tr)), t_tr])
    Xt_te = np.column_stack([np.ones(len(t_te)), t_te])
    wt = np.linalg.solve(Xt_tr.T @ Xt_tr + 1.0 * np.diag([0.0, 1.0]), Xt_tr.T @ y_tr)
    preds["trend_fit"] = Xt_te @ wt

    # Models (a), (b), (c), (b+c)
    feat_sets = {
        "a_place": (S_tr, S_te),
        "b_age":   (np.hstack([S_tr, A_tr]), np.hstack([S_te, A_te])),
        "c_mem":   (np.hstack([S_tr, M_tr]), np.hstack([S_te, M_te])),
        "bc_both": (np.hstack([S_tr, A_tr, M_tr]), np.hstack([S_te, A_te, M_te])),
    }
    for k, (Xtr, Xte) in feat_sets.items():
        preds[k] = fit_predict_causal_ridge(Xtr, y_tr, ep_tr, Xte, use_rff=use_rff, seed=cut)

    out = dict(n_tr=int(m_tr.sum()), n_te=int(m_te.sum()), mse0=mse0, mae0=mae0, r2={}, mae_gain={})
    for k, p in preds.items():
        mse = float(np.mean((p - y_te) ** 2))
        mae = float(np.mean(np.abs(p - y_te)))
        out["r2"][k] = 1.0 - mse / mse0
        out["mae_gain"][k] = mae0 - mae
    return out


def cluster_stats(vals: list[float], grps: list[str]) -> tuple[float, float, float, float]:
    """
    Return (mean_across_lives, setting_clustered_SE, MDE_2.8, median_across_lives).
    Setting-clustered SE treats each distinct config setting as 1 cluster (honest against nudged twins).
    """
    a = np.array(vals, dtype=np.float64)
    med = float(np.median(a))
    # Average within each setting cluster first
    by_g = defaultdict(list)
    for v, g in zip(vals, grps):
        by_g[g].append(v)
    g_means = np.array([np.mean(vs) for vs in by_g.values()], dtype=np.float64)
    mean_v = float(a.mean())
    if len(g_means) >= 2:
        se = float(g_means.std(ddof=1) / math.sqrt(len(g_means)))
    else:
        se = float("nan")
    return mean_v, se, 2.8 * se, med


def run_unit_tests():
    print("================ UNIT TESTS (SYNTHETIC) ================")
    rng = np.random.default_rng(7)
    E = 55
    phases = np.arange(1000) % 20
    centers = rng.normal(0, 1.0, size=(20, 17)).astype(np.float32)
    centers[:, 1] = 0.0
    S = centers[phases][None, :, :] + rng.normal(0, 0.05, size=(E, 1000, 17)).astype(np.float32)
    S[:, :, 1] = 0.0
    A = rng.normal(0, 0.1, size=(E, 1000, 6)).astype(np.float32)

    # UT1: Stationary reward f(s) + i.i.d. noise (ZERO true improvement!)
    w_true = rng.normal(0, 0.5, size=(17,)).astype(np.float32)
    R1 = (S @ w_true) + rng.normal(0, 0.5, size=(E, 1000)).astype(np.float32)
    tbl1 = build_life_causal_table(S, A, R1, R1.sum(axis=1))
    res1 = eval_cut_target(tbl1, cut=20, tgt_name="T_100", use_rff=True, ep_test_max=44)
    print(f"UT1 (stationary zero-improvement null, C=20 T_100): "
          f"R2(a)={res1['r2']['a_place']:+.3f}, R2(b)={res1['r2']['b_age']:+.3f}, R2(c)={res1['r2']['c_mem']:+.3f}")
    assert res1["r2"]["c_mem"] < 0.05 and res1["r2"]["a_place"] < 0.05

    # UT2: Planted memory-driven improvement!
    # Give each phase p a different visit frequency & different episode when its rule starts moving!
    # Phase p in 0..9 visited frequently (high N_near), phase p in 10..19 visited rarely (low N_near),
    # and improvement Delta y(e, t) = +0.8 * rule_move_rms(s) + 0.4 * (6 - log(1+N_near)) + noise 0.15!
    # We inject a rule jump at random subsets of phases so rule_move varies orthogonally to s and e!
    S2 = np.zeros((E, 1000, 17), dtype=np.float32)
    A2 = rng.normal(0, 0.08, size=(E, 1000, 6)).astype(np.float32)
    # 10 common phases (85% of turns) and 10 rarer phases (15% of turns)
    probs = np.array([0.085] * 10 + [0.015] * 10)
    ph2 = rng.choice(20, size=(E, 1000), p=probs)
    for e in range(E):
        S2[e] = centers[ph2[e]] + rng.normal(0, 0.04, size=(1000, 17)).astype(np.float32)
        S2[e, :, 1] = 0.0
        # Every 6 episodes, shift actions on a rotating subset of phases
        for p_idx in range(20):
            if e >= (p_idx % 5) * 8 + 4:
                A2[e, ph2[e] == p_idx] += 0.40
    # Build causal table once with dummy R to read exact causal rule_move & log(1+N_near), then plant true R!
    R_dum = np.zeros((E, 1000), dtype=np.float32)
    tbl_d = build_life_causal_table(S2, A2, R_dum, R_dum.sum(axis=1))
    # Plant Y100 directly in tbl_d for clean UT2 check (exact memory-driven target!)
    # True target: 1.2 * rule_move_rms - 0.5 * (log(1+N_near) - 6.0) + noise 0.25
    mem = tbl_d["mem_feats"]
    y_plant = 1.5 * mem[:, :, 3] - 0.5 * (mem[:, :, 0] - 6.0) + rng.normal(0, 0.20, size=(E, 180)).astype(np.float32)
    tbl_d["targets"]["T_100"] = y_plant
    res2 = eval_cut_target(tbl_d, cut=20, tgt_name="T_100", use_rff=True, ep_test_max=44, harder_mode=False)
    res2_h = eval_cut_target(tbl_d, cut=20, tgt_name="T_100", use_rff=False, ep_test_max=44, harder_mode=True)
    print(f"UT2 (planted memory signal, C=20 all):   R2(a)={res2['r2']['a_place']:+.3f}, R2(b)={res2['r2']['b_age']:+.3f}, R2(c)={res2['r2']['c_mem']:+.3f}")
    print(f"UT2 (planted well->little, linear C=20): R2(a)={res2_h['r2']['a_place']:+.3f}, R2(b)={res2_h['r2']['b_age']:+.3f}, R2(c)={res2_h['r2']['c_mem']:+.3f}")
    assert res2["r2"]["c_mem"] > 0.50 and res2["r2"]["c_mem"] > res2["r2"]["b_age"] + 0.10
    assert res2_h["r2"]["c_mem"] > 0.50 and res2_h["r2"]["c_mem"] > res2_h["r2"]["b_age"] + 0.50
    print("UNIT TESTS PASSED!\n")


def main():
    t0 = time.time()
    configure_runtime()
    run_unit_tests()

    paths = sorted(p for p in glob.glob(f"{LEAD}/*/life_rows.pt") if "handover" not in p)
    lives = []
    for p in paths:
        dname = os.path.basename(os.path.dirname(p))
        if any(tok in dname for tok in ("neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")):
            continue
        D = torch.load(p, map_location="cpu", weights_only=False)
        S_raw = D["S"].numpy()
        n_eps = len(S_raw) // 1000
        if n_eps < 80:
            continue
        A_raw = D["A"].numpy()
        R_raw = D["R"].numpy()
        er = np.array(D["ep_returns"], dtype=np.float64)
        S_ep = S_raw[: n_eps * 1000].reshape(n_eps, 1000, 17)
        A_ep = A_raw[: n_eps * 1000].reshape(n_eps, 1000, 6)
        R_ep = R_raw[: n_eps * 1000].reshape(n_eps, 1000)
        name = short_life_name(dname)
        tbl = build_life_causal_table(S_ep, A_ep, R_ep, er)
        lives.append(dict(name=name, grp=config_group(name), end_cls=classify_life_end(S_raw, er), tbl=tbl))

    print(f"Built strictly causal memory tables for all {len(lives)} lives in {time.time()-t0:.1f}s\n")

    GROUPS = [("RISEN (level)", "level"), ("BACK (on_back)", "on_back"), ("NOSE (tilted)", "nose_tilted")]
    MODELS = ("trend_raw", "trend_fit", "a_place", "b_age", "c_mem", "bc_both")

    def run_suite(title: str, cuts: list[int], targets: list[str], use_rff: bool, ep_window: int | None, harder: bool, lp_q: float = 0.25):
        print(f"================ {title} ================")
        for tgt in targets:
            print(f"\n--- TARGET: {tgt} ---")
            for cut in cuts:
                ep_max = min(89, cut + ep_window - 1) if ep_window is not None else 89
                for glbl, gcls in GROUPS:
                    sub = [lv for lv in lives if lv["end_cls"] == gcls]
                    res_list, grps = [], []
                    for lv in sub:
                        r = eval_cut_target(lv["tbl"], cut, tgt, use_rff=use_rff, ep_test_max=ep_max, harder_mode=harder, lp_quantile=lp_q)
                        if r is not None:
                            res_list.append(r); grps.append(lv["grp"])
                    if not res_list:
                        if gcls == "level":
                            print(f"  C={cut:2d} [{glbl}]: NOT CAUSALLY TRAINABLE (target needs future beyond C)")
                        continue
                    # Summary of R2_oos for each model + paired (c - b) and (c - a) + setting-clustered MDE_2.8!
                    parts = []
                    for m in MODELS:
                        mv, se, mde, med = cluster_stats([x["r2"][m] for x in res_list], grps)
                        parts.append(f"{m}:{mv:+.3f}(med{med:+.3f})")
                    # Paired c vs no_change, c vs b, bc vs b
                    c_vs_0 = cluster_stats([x["r2"]["c_mem"] for x in res_list], grps)
                    c_vs_b = cluster_stats([x["r2"]["c_mem"] - x["r2"]["b_age"] for x in res_list], grps)
                    bc_vs_b = cluster_stats([x["r2"]["bc_both"] - x["r2"]["b_age"] for x in res_list], grps)
                    c_mae = cluster_stats([x["mae_gain"]["c_mem"] for x in res_list], grps)
                    print(f"  C={cut:2d} {glbl:14s} (n={len(res_list):2d}/{len(sub):2d}, n_te~{int(np.median([x['n_te'] for x in res_list])):4d}):")
                    print("    R2: " + " | ".join(parts[:3]))
                    print("        " + " | ".join(parts[3:]))
                    print(f"    c vs 0: {c_vs_0[0]:+.3f}±{c_vs_0[1]:.3f} (MDE2.8={c_vs_0[2]:.3f}) | "
                          f"c-b: {c_vs_b[0]:+.3f}±{c_vs_b[1]:.3f} (MDE={c_vs_b[2]:.3f}) | "
                          f"bc-b: {bc_vs_b[0]:+.3f}±{bc_vs_b[1]:.3f} | c MAE_gain: {c_mae[0]:+.4f}±{c_mae[1]:.4f}")

    # 1. PRIMARY: RFF+Linear Ridge, ALL remaining life (e in C..89)
    run_suite("1. PRIMARY FORWARD TEST (RFF+Linear Ridge, test e in C..89)", [5, 10, 20, 40, 60], ["T_100", "T_1ep", "T_10ep", "L_1ep", "L_10ep"], use_rff=True, ep_window=None, harder=False)

    # 2. NEAR WINDOW: RFF+Linear Ridge, next 10 episodes after cut (e in C..C+9)
    run_suite("2. NEAR POST-CUT WINDOW (RFF+Linear Ridge, test e in C..C+9)", [10, 20, 40], ["T_100", "T_1ep", "T_10ep", "L_10ep"], use_rff=True, ep_window=10, harder=False)

    # 3. LINEAR RIDGE CHECK (same features, no RFFs — checks if RFFs overfit!)
    run_suite("3. LINEAR RIDGE CHECK (no RFFs, test e in C..89)", [10, 20, 40], ["T_100", "T_1ep", "T_10ep", "L_10ep"], use_rff=False, ep_window=None, harder=False)

    # 4. HARDER CARRY-OVER TEST: fit on top 50% well-practised (< C), foretell bottom 25% little-practised (>= C)
    run_suite("4a. HARDER CARRY-OVER (well>=p50 -> little<=p25, RFF+Lin, e in C..89)", [10, 20, 40], ["T_100", "L_1ep", "L_10ep", "T_10ep"], use_rff=True, ep_window=None, harder=True, lp_q=0.25)
    run_suite("4b. HARDER CARRY-OVER (well>=p50 -> little<=p25, LINEAR, e in C..89)", [10, 20, 40], ["T_100", "L_1ep", "L_10ep", "T_10ep"], use_rff=False, ep_window=None, harder=True, lp_q=0.25)
    run_suite("4c. HARDER CARRY-OVER SENSITIVITY (well>=p50 -> little<=p50, RFF+Lin)", [20, 40], ["T_100", "L_10ep"], use_rff=True, ep_window=None, harder=True, lp_q=0.50)

    print(f"\nDONE in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
