"""Does a small-climb start-to-end tie exist within a life, and does it carry across scale to running?
(Lead e6f4cf64 & 37b635a5; pre-registered in reply_e6f4_prereg.md; saved rows only, zero simulator calls).

Eliminates all traps by construction:
  1. Shared middle reading (-1/2 bias): 4 strictly disjoint whole-episode blocks B0, B1, B2, B3 ->
       y_now = y(B2), d_recent = y(B1) - y(B0), target y_end = y(B3).
  2. Errors-in-variables on noisy drifting level (Lead 37b635a5): reads B2 TWICE from disjoint rows
       (symmetric disjoint episodes for W>=3: {0,2} vs {1} for W=3, {0,2,4} vs {1,3} for W=5 -> identical
       center epoch!; first-half vs second-half turns for W=1 with shared-episode-luck caveat noted),
       and runs exact symmetrized IV (y_2b instruments y_2a) alongside plain OLS!
       A tie present in OLS and gone after IV means "a rise tells where you are now", not "a rise goes on".
  3. Abandoned/missing-end stretches: eligibility strictly on B0, B1, B2 before seeing B3; reports
       abandonment rates + exact Manski worst/best bounds (no IPW).
  4. Non-overlapping stretches on disjoint grid e = k*(4W); parts global drift from local cell rise.
  5. Shared birth seed & MDE: aggregates across n=12 distinct settings; exact 95% CI & 80%-power MDE (2.8*SE).

Mandatory synthetic unit tests (run before loading real data):
  UT1: Noisy stationary AR(1) level (y_t = x_t + e_t, x_t = 0.7 x_{t-1} + u_t, ZERO climb momentum!):
       verifies (a) naive 3-block gives strong negative bias (<-0.30),
                (b) disjoint 4-block OLS gives FALSE POSITIVE b_raw_OLS > +0.06 (Lead 37b635a5!),
                (c) symmetrized split-y2 IV eliminates the false positive: |b_raw_IV| < 0.05 (~0).
  UT2: Planted persistent climb + reading noise + 20% abandonment:
       verifies BOTH OLS and split-y2 IV recover b_rise > +0.30 (p < 0.001), positive OOS dR^2,
       and Manski bounds bracket true full-population difference.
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
from small_cases_vs_escape import LEAD, short_life_name, config_group, classify_life_end, compute_r100
from onset_hazard_audit import detect_onset_life

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")


# =============================================================================
# MATH HELPERS (OLS, SYMMETRIZED SPLIT-Y2 IV, CLUSTERED SE, AUROC, MANSKI)
# =============================================================================
def ols_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X.astype(np.float64), y.astype(np.float64), rcond=None)
    return beta


def ols_clustered_se(X: np.ndarray, y: np.ndarray, cluster_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X64 = X.astype(np.float64); y64 = y.astype(np.float64)
    beta = ols_fit(X64, y64)
    resid = y64 - X64 @ beta
    XtX_inv = np.linalg.pinv(X64.T @ X64)
    uniq_c = np.unique(cluster_ids)
    G, p, N = len(uniq_c), X64.shape[1], len(y64)
    if G <= p:
        return beta, np.full(p, float("nan"))
    meat = np.zeros((p, p), dtype=np.float64)
    for c in uniq_c:
        m = (cluster_ids == c)
        sc = X64[m].T @ resid[m]
        meat += np.outer(sc, sc)
    corr = (G / max(G - 1, 1)) * ((N - 1) / max(N - p, 1))
    cov = corr * (XtX_inv @ meat @ XtX_inv)
    return beta, np.sqrt(np.maximum(np.diag(cov), 0.0))


def iv_sym_clustered_se(
    y2a: np.ndarray, y2b: np.ndarray, exog_cols: np.ndarray, y_end: np.ndarray, cluster_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact symmetrized split-y2 IV for y_end ~ [1, x2, exog_cols] where y2a = x2 + e_a, y2b = x2 + e_b
    with independent errors e_a _|_ e_b.
    Uses Z_1 = [1, y2b, exog] to instrument X_1 = [1, y2a, exog] AND symmetrically Z_2 = [1, y2a, exog]
    for X_2 = [1, y2b, exog]: M = 0.5*(Z1'X1 + Z2'X2), rhs = 0.5*(Z1'y + Z2'y).
    Returns (beta_iv, cluster_se_iv, first_stage_r)."""
    N = len(y_end)
    ones = np.ones((N, 1), dtype=np.float64)
    ex = exog_cols.reshape(N, -1).astype(np.float64)
    X1 = np.column_stack([ones, y2a.astype(np.float64), ex])
    X2 = np.column_stack([ones, y2b.astype(np.float64), ex])
    y64 = y_end.astype(np.float64)

    r_fs = float(np.corrcoef(y2a, y2b)[0, 1]) if (np.std(y2a) > 1e-10 and np.std(y2b) > 1e-10) else float("nan")
    M = 0.5 * (X2.T @ X1 + X1.T @ X2)
    rhs = 0.5 * (X2.T @ y64 + X1.T @ y64)
    p = M.shape[0]
    try:
        M_inv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        M_inv = np.linalg.pinv(M)
    beta = M_inv @ rhs

    # Cluster-robust sandwich SE for exact moment condition g_i = 0.5*(X2_i (y_i - X1_i b) + X1_i (y_i - X2_i b))
    r1 = y64 - X1 @ beta
    r2 = y64 - X2 @ beta
    G_i = 0.5 * (X2 * r1[:, None] + X1 * r2[:, None])  # (N, p)
    uniq_c = np.unique(cluster_ids)
    G = len(uniq_c)
    if G <= p:
        return beta, np.full(p, float("nan")), r_fs
    meat = np.zeros((p, p), dtype=np.float64)
    for c in uniq_c:
        sc = G_i[cluster_ids == c].sum(axis=0)
        meat += np.outer(sc, sc)
    corr = (G / max(G - 1, 1)) * ((N - 1) / max(N - p, 1))
    cov = corr * (M_inv @ meat @ M_inv.T)
    return beta, np.sqrt(np.maximum(np.diag(cov), 0.0)), r_fs


def auroc_score(y_bin: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y_bin, dtype=bool); s = np.asarray(score, dtype=np.float64)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def manski_diff_bounds(
    d_recent: np.ndarray, y_end: np.ndarray, obs_mask: np.ndarray, y_lo: float, y_hi: float
) -> dict:
    pos = d_recent > 0.0; neg = ~pos
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return dict(ok=False)
    o_pos = pos & obs_mask; o_neg = neg & obs_mask
    obs_diff = (float(y_end[o_pos].mean()) - float(y_end[o_neg].mean())) if (o_pos.any() and o_neg.any()) else float("nan")
    s_pos, m_pos = float(y_end[o_pos].sum()), n_pos - int(o_pos.sum())
    s_neg, m_neg = float(y_end[o_neg].sum()), n_neg - int(o_neg.sum())
    return dict(
        ok=True, n_pos=n_pos, n_neg=n_neg,
        p_ab_pos=1.0 - float(o_pos.sum()) / n_pos, p_ab_neg=1.0 - float(o_neg.sum()) / n_neg,
        obs_diff=obs_diff,
        manski_lo=(s_pos + m_pos * y_lo) / n_pos - (s_neg + m_neg * y_hi) / n_neg,
        manski_hi=(s_pos + m_pos * y_hi) / n_pos - (s_neg + m_neg * y_lo) / n_neg,
    )


# =============================================================================
# BIRTH-FIXED PLACE GROUPINGS
# =============================================================================
def make_birth_hyperplanes(dim: int = 17, n_planes: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(dim, n_planes)))
    return Q.astype(np.float32)


def assign_cells_rand(S_ep: np.ndarray, Q: np.ndarray, mu0: np.ndarray, sd0: np.ndarray) -> np.ndarray:
    Sn = (S_ep - mu0[None, None, :]) / sd0[None, None, :]
    bits = (Sn @ Q) >= 0.0
    w = (1 << np.arange(Q.shape[1], dtype=np.int32))[None, None, :]
    return (bits.astype(np.int32) * w).sum(axis=-1)


def assign_cells_phys(S_ep: np.ndarray) -> np.ndarray:
    b0 = (np.cos(S_ep[:, :, 1]) >= 0.0).astype(np.int32)
    b1 = (np.sin(S_ep[:, :, 1]) >= 0.0).astype(np.int32)
    b2 = (S_ep[:, :, 8] >= 0.5).astype(np.int32)
    return b0 + 2 * b1 + 4 * b2


# =============================================================================
# NON-OVERLAPPING 4-BLOCK STRETCH EXTRACTOR WITH DISJOINT SPLIT OF B2 (y2a, y2b)
# =============================================================================
def extract_4block_stretches(
    cell_ep: np.ndarray, pay_ep: np.ndarray, n_cells: int, W: int,
    ep_lo: int, ep_hi: int, m_min: int = 10, H_end: int | None = None,
) -> dict:
    """Strictly NON-OVERLAPPING 4-block stretches e = ep_lo + k*(4*W):
      B0=[e, e+W), B1=[e+W, e+2W), B2=[e+2W, e+3W) split into disjoint (B2a, B2b), B3=[e+3W, e+3W+end_w).
    Split of B2 for exact IV:
      - W=3: B2a={e+6, e+8}, B2b={e+7}       (symmetric center epoch e+7, 100% disjoint episodes!)
      - W=5: B2a={e+10,e+12,e+14}, B2b={e+11,e+13} (symmetric center epoch e+12, 100% disjoint episodes!)
      - W=1: B2a=first half turns (t<T/2), B2b=second half turns (t>=T/2) (note: shares episode luck!).
    Eligibility decided STRICTLY on B0, B1, B2a, B2b BEFORE seeing B3!"""
    end_w = W if H_end is None else H_end
    stride = 4 * W
    T_use = pay_ep.shape[1]
    m_half = max(5, m_min // 2)

    y0_l, y1_l, y2_l, y2a_l, y2b_l, y3_l, obs3_l = [], [], [], [], [], [], []
    rb0_l, rb1_l, rb2_l, rb2a_l, rb2b_l, rb3_l = [], [], [], [], [], []
    start_l, cell_l = [], []

    for e in range(ep_lo, ep_hi - (3 * W + end_w) + 1, stride):
        b0 = slice(e, e + W); b1 = slice(e + W, e + 2 * W)
        b2 = slice(e + 2 * W, e + 3 * W); b3 = slice(e + 3 * W, e + 3 * W + end_w)
        c0, p0 = cell_ep[b0, :T_use].reshape(-1), pay_ep[b0, :T_use].reshape(-1)
        c1, p1 = cell_ep[b1, :T_use].reshape(-1), pay_ep[b1, :T_use].reshape(-1)
        c2, p2 = cell_ep[b2, :T_use].reshape(-1), pay_ep[b2, :T_use].reshape(-1)
        c3, p3 = cell_ep[b3, :T_use].reshape(-1), pay_ep[b3, :T_use].reshape(-1)

        if W >= 3:
            ep2 = list(range(e + 2 * W, e + 3 * W))
            ep2a = ep2[0::2]; ep2b = ep2[1::2]  # exact symmetric center epoch for W=3 & W=5!
            c2a, p2a = cell_ep[ep2a, :T_use].reshape(-1), pay_ep[ep2a, :T_use].reshape(-1)
            c2b, p2b = cell_ep[ep2b, :T_use].reshape(-1), pay_ep[ep2b, :T_use].reshape(-1)
        else:
            mid = T_use // 2
            c2a, p2a = cell_ep[b2, :mid].reshape(-1), pay_ep[b2, :mid].reshape(-1)
            c2b, p2b = cell_ep[b2, mid:T_use].reshape(-1), pay_ep[b2, mid:T_use].reshape(-1)

        rb0, rb1, rb2, rb3 = float(p0.mean()), float(p1.mean()), float(p2.mean()), float(p3.mean())
        rb2a, rb2b = float(p2a.mean()), float(p2b.mean())

        for g in range(n_cells):
            m0 = (c0 == g); m1 = (c1 == g); m2a = (c2a == g); m2b = (c2b == g)
            if m0.sum() >= m_min and m1.sum() >= m_min and m2a.sum() >= m_half and m2b.sum() >= m_half:
                m2 = (c2 == g); m3 = (c3 == g)
                has3 = bool(m3.sum() >= m_min)
                y0_l.append(float(p0[m0].mean()))
                y1_l.append(float(p1[m1].mean()))
                y2_l.append(float(p2[m2].mean()))
                y2a_l.append(float(p2a[m2a].mean()))
                y2b_l.append(float(p2b[m2b].mean()))
                y3_l.append(float(p3[m3].mean()) if has3 else float("nan"))
                obs3_l.append(has3)
                rb0_l.append(rb0); rb1_l.append(rb1); rb2_l.append(rb2)
                rb2a_l.append(rb2a); rb2b_l.append(rb2b); rb3_l.append(rb3)
                start_l.append(e); cell_l.append(g)

    return dict(
        y0=np.array(y0_l, np.float64), y1=np.array(y1_l, np.float64),
        y2=np.array(y2_l, np.float64), y2a=np.array(y2a_l, np.float64), y2b=np.array(y2b_l, np.float64),
        y3=np.array(y3_l, np.float64), obs3=np.array(obs3_l, bool),
        rbar0=np.array(rb0_l, np.float64), rbar1=np.array(rb1_l, np.float64),
        rbar2=np.array(rb2_l, np.float64), rbar2a=np.array(rb2a_l, np.float64),
        rbar2b=np.array(rb2b_l, np.float64), rbar3=np.array(rb3_l, np.float64),
        start_ep=np.array(start_l, np.int32), cell=np.array(cell_l, np.int32),
    )


def fit_and_score_4block(tr: dict, te: dict | None = None) -> dict:
    """Fits BOTH plain OLS AND symmetrized split-y2 IV (Lead 37b635a5) for raw, global+local, and demeaned local."""
    om = tr["obs3"]
    if om.sum() < 20:
        return dict(ok=False)
    y0, y1, y2, y2a, y2b, y3 = tr["y0"][om], tr["y1"][om], tr["y2"][om], tr["y2a"][om], tr["y2b"][om], tr["y3"][om]
    rb0, rb1, rb2, rb2a, rb2b, rb3 = tr["rbar0"][om], tr["rbar1"][om], tr["rbar2"][om], tr["rbar2a"][om], tr["rbar2b"][om], tr["rbar3"][om]
    cl = tr["start_ep"][om]

    d_rec = y1 - y0
    d_glob = rb1 - rb0
    d_loc = d_rec - d_glob
    y2_rel, y2a_rel, y2b_rel, y3_rel = y2 - rb2, y2a - rb2a, y2b - rb2b, y3 - rb3

    # Naive 3-block shared-middle slope
    b_naive = float(ols_fit(np.column_stack([np.ones(len(y0)), d_rec]), y2 - y1)[1])

    # Plain OLS models
    X0 = np.column_stack([np.ones(len(y0)), y2])
    X_raw = np.column_stack([np.ones(len(y0)), y2, d_rec])
    X_jnt = np.column_stack([np.ones(len(y0)), y2, d_glob, d_loc])
    X_loc0 = np.column_stack([np.ones(len(y0)), y2_rel])
    X_loc = np.column_stack([np.ones(len(y0)), y2_rel, d_loc])

    b0 = ols_fit(X0, y3)
    b_raw, se_raw = ols_clustered_se(X_raw, y3, cl)
    b_jnt, se_jnt = ols_clustered_se(X_jnt, y3, cl)
    b_loc0 = ols_fit(X_loc0, y3_rel)
    b_loc, se_loc = ols_clustered_se(X_loc, y3_rel, cl)

    # Exact symmetrized split-y2 IV models (removing errors-in-variables attenuation on y2!)
    b_raw_iv, se_raw_iv, r_fs_raw = iv_sym_clustered_se(y2a, y2b, d_rec, y3, cl)
    b_jnt_iv, se_jnt_iv, _ = iv_sym_clustered_se(y2a, y2b, np.column_stack([d_glob, d_loc]), y3, cl)
    b_loc_iv, se_loc_iv, r_fs_loc = iv_sym_clustered_se(y2a_rel, y2b_rel, d_loc, y3_rel, cl)

    out = dict(
        ok=True, n_elig=len(tr["obs3"]), n_obs=int(om.sum()), n_cl=len(np.unique(cl)),
        b_naive=b_naive,
        b_raw=float(b_raw[2]), se_raw=float(se_raw[2]),
        b_raw_iv=float(b_raw_iv[2]), se_raw_iv=float(se_raw_iv[2]), r_fs_raw=r_fs_raw,
        b_glob=float(b_jnt[2]), b_glob_iv=float(b_jnt_iv[2]),
        b_loc=float(b_loc[2]), se_loc=float(se_loc[2]),
        b_loc_iv=float(b_loc_iv[2]), se_loc_iv=float(se_loc_iv[2]), r_fs_loc=r_fs_loc,
    )

    if te is not None and te["obs3"].sum() >= 15:
        omt = te["obs3"]
        ty0, ty1, ty2, ty3 = te["y0"][omt], te["y1"][omt], te["y2"][omt], te["y3"][omt]
        trb0, trb1, trb2, trb3 = te["rbar0"][omt], te["rbar1"][omt], te["rbar2"][omt], te["rbar3"][omt]
        td_rec = ty1 - ty0; td_glob = trb1 - trb0; td_loc = td_rec - td_glob
        ty2_rel, ty3_rel = ty2 - trb2, ty3 - trb3

        def r2(y, p):
            v = float(np.var(y))
            return 1.0 - float(np.mean((y - p) ** 2)) / v if v > 1e-10 else float("nan")

        m0 = float(np.mean((ty3 - np.column_stack([np.ones(len(ty0)), ty2]) @ b0) ** 2))
        m1 = float(np.mean((ty3 - np.column_stack([np.ones(len(ty0)), ty2, td_rec]) @ b_raw) ** 2))
        ml0 = float(np.mean((ty3_rel - np.column_stack([np.ones(len(ty0)), ty2_rel]) @ b_loc0) ** 2))
        ml1 = float(np.mean((ty3_rel - np.column_stack([np.ones(len(ty0)), ty2_rel, td_loc]) @ b_loc) ** 2))
        r2_0 = r2(ty3, np.column_stack([np.ones(len(ty0)), ty2]) @ b0)
        r2_raw = r2(ty3, np.column_stack([np.ones(len(ty0)), ty2, td_rec]) @ b_raw)
        r2_l0 = r2(ty3_rel, np.column_stack([np.ones(len(ty0)), ty2_rel]) @ b_loc0)
        r2_loc = r2(ty3_rel, np.column_stack([np.ones(len(ty0)), ty2_rel, td_loc]) @ b_loc)
        out.update(oos_ok=True, r2_0=r2_0, dr2_raw=r2_raw - r2_0, r2_l0=r2_l0, dr2_loc=r2_loc - r2_l0,
                   mse_rat_raw=m1 / max(m0, 1e-12), mse_rat_loc=ml1 / max(ml0, 1e-12))
    else:
        out["oos_ok"] = False
    return out


# =============================================================================
# MANDATORY SYNTHETIC UNIT TESTS (UT1: NOISY AR(1) FALSE POSITIVE + IV CURE; UT2: PLANTED CLIMB)
# =============================================================================
def run_unit_tests():
    print("================ UNIT TESTS (SYNTHETIC) ================", flush=True)
    rng = np.random.default_rng(42)

    # UT1 (Lead 37b635a5): Noisy drifting level with ZERO climb momentum:
    #   UT1a: stationary AR(1) phi=0.7 (sd_x=2, sd_e=1.5 -> exact theoretical OLS bias +0.0312, IV = 0).
    #   UT1b: noisy random walk phi=1.0 (sd_u=2, sd_e=1.5 -> exact theoretical OLS bias +0.1265, IV = 0).
    # Must show: naive 3-block < -0.30, plain 4-block OLS FALSE POSITIVE (>0, z>3), split-y2 IV CURES BOTH (~0)!
    n_st, G = 800, 16
    phi = 0.7
    x_all = np.zeros((4 * n_st, G))
    st = rng.normal(0.0, 2.0, size=G)
    for t in range(4 * n_st):
        st = phi * st + rng.normal(0.0, math.sqrt(1.0 - phi**2) * 2.0, size=G)
        x_all[t] = st
    y0 = (x_all[0::4] + rng.normal(0.0, 1.5, size=(n_st, G))).reshape(-1)
    y1 = (x_all[1::4] + rng.normal(0.0, 1.5, size=(n_st, G))).reshape(-1)
    y2a = (x_all[2::4] + rng.normal(0.0, math.sqrt(2.0) * 1.5, size=(n_st, G))).reshape(-1)
    y2b = (x_all[2::4] + rng.normal(0.0, math.sqrt(2.0) * 1.5, size=(n_st, G))).reshape(-1)
    y2 = 0.5 * (y2a + y2b)
    y3 = (x_all[3::4] + rng.normal(0.0, 1.5, size=(n_st, G))).reshape(-1)
    st_id = np.repeat(np.arange(n_st), G)
    rb = np.zeros_like(y0)
    tr1 = dict(y0=y0, y1=y1, y2=y2, y2a=y2a, y2b=y2b, y3=y3, obs3=np.ones_like(y0, bool),
               rbar0=rb, rbar1=rb, rbar2=rb, rbar2a=rb, rbar2b=rb, rbar3=rb, start_ep=st_id)
    f1 = fit_and_score_4block(tr1)
    assert f1["b_naive"] < -0.30, f"UT1a naive bias too small: {f1['b_naive']}"
    assert f1["b_raw"] > 0.015 and f1["b_raw"] / f1["se_raw"] > 3.0, f"UT1a expected EIV false positive in OLS, got {f1['b_raw']} (SE={f1['se_raw']})"
    assert abs(f1["b_raw_iv"]) < 0.03 and abs(f1["b_raw_iv"]) < 2.5 * f1["se_raw_iv"], f"UT1a IV failed to cure EIV: {f1['b_raw_iv']}"

    # UT1b: noisy random walk (fresh per 4-block, sd_u=2, sd_e=1.5 -> large EIV false positive +0.127, IV=0!)
    x0 = np.zeros((n_st, G))
    x1 = x0 + rng.normal(0.0, 2.0, size=(n_st, G))
    x2 = x1 + rng.normal(0.0, 2.0, size=(n_st, G))
    x3 = x2 + rng.normal(0.0, 2.0, size=(n_st, G))
    w0 = (x0 + rng.normal(0.0, 1.5, size=(n_st, G))).reshape(-1)
    w1 = (x1 + rng.normal(0.0, 1.5, size=(n_st, G))).reshape(-1)
    w2a = (x2 + rng.normal(0.0, math.sqrt(2.0) * 1.5, size=(n_st, G))).reshape(-1)
    w2b = (x2 + rng.normal(0.0, math.sqrt(2.0) * 1.5, size=(n_st, G))).reshape(-1)
    w2 = 0.5 * (w2a + w2b)
    w3 = (x3 + rng.normal(0.0, 1.5, size=(n_st, G))).reshape(-1)
    tr1b = dict(y0=w0, y1=w1, y2=w2, y2a=w2a, y2b=w2b, y3=w3, obs3=np.ones_like(w0, bool),
                rbar0=rb, rbar1=rb, rbar2=rb, rbar2a=rb, rbar2b=rb, rbar3=rb, start_ep=st_id)
    f1b = fit_and_score_4block(tr1b)
    assert f1b["b_raw"] > 0.09 and f1b["b_raw"] / f1b["se_raw"] > 8.0, f"UT1b expected large EIV false pos, got {f1b['b_raw']}"
    assert abs(f1b["b_raw_iv"]) < 0.03 and abs(f1b["b_raw_iv"]) < 2.5 * f1b["se_raw_iv"], f"UT1b IV failed: {f1b['b_raw_iv']}"
    print(f"UT1a PASS (AR1 phi=0.7, 0 climb): naive3={f1['b_naive']:+.3f} | OLS FP b_raw={f1['b_raw']:+.3f} (SE={f1['se_raw']:.3f}) | "
          f"IV CURED b_iv={f1['b_raw_iv']:+.3f} (SE={f1['se_raw_iv']:.3f}, r_fs={f1['r_fs_raw']:.2f}).", flush=True)
    print(f"UT1b PASS (RW  phi=1.0, 0 climb): naive3={f1b['b_naive']:+.3f} | OLS FP b_raw={f1b['b_raw']:+.3f} (SE={f1b['se_raw']:.3f}) | "
          f"IV CURED b_iv={f1b['b_raw_iv']:+.3f} (SE={f1b['se_raw_iv']:.3f}, r_fs={f1b['r_fs_raw']:.2f}).", flush=True)

    # UT2: Planted persistent climb (fresh per 4-block: lvl0 ~ N(0,2), v1 ~ N(0,1), v2=0.75*v1+u2, v3=0.75*v2+u3)
    # + reading noise + 20% abandonment -> BOTH OLS and IV recover b_rise > +0.30 and OOS dR2 > 0.02!
    n_st2 = 200
    st_id2 = np.repeat(np.arange(n_st2), G)
    rb2 = np.zeros(n_st2 * G)
    l0 = rng.normal(0.0, 2.0, size=(n_st2, G))
    v1 = rng.normal(0.0, 1.5, size=(n_st2, G))
    v2 = 0.75 * v1 + rng.normal(0.0, 0.5, size=(n_st2, G))
    v3 = 0.75 * v2 + rng.normal(0.0, 0.5, size=(n_st2, G))
    l1 = l0 + v1; l2 = l1 + v2; l3 = l2 + v3
    c0 = (l0 + rng.normal(0.0, 0.4, size=(n_st2, G))).reshape(-1)
    c1 = (l1 + rng.normal(0.0, 0.4, size=(n_st2, G))).reshape(-1)
    c2a = (l2 + rng.normal(0.0, 0.56, size=(n_st2, G))).reshape(-1)
    c2b = (l2 + rng.normal(0.0, 0.56, size=(n_st2, G))).reshape(-1)
    c2 = 0.5 * (c2a + c2b)
    c3 = (l3 + rng.normal(0.0, 0.4, size=(n_st2, G))).reshape(-1)
    obs = c2 > np.percentile(c2, 20)
    half = len(c0) // 2
    tr2 = dict(y0=c0[:half], y1=c1[:half], y2=c2[:half], y2a=c2a[:half], y2b=c2b[:half], y3=c3[:half], obs3=obs[:half],
               rbar0=rb2[:half], rbar1=rb2[:half], rbar2=rb2[:half], rbar2a=rb2[:half], rbar2b=rb2[:half], rbar3=rb2[:half], start_ep=st_id2[:half])
    te2 = dict(y0=c0[half:], y1=c1[half:], y2=c2[half:], y2a=c2a[half:], y2b=c2b[half:], y3=c3[half:], obs3=obs[half:],
               rbar0=rb2[half:], rbar1=rb2[half:], rbar2=rb2[half:], rbar2a=rb2[half:], rbar2b=rb2[half:], rbar3=rb2[half:], start_ep=st_id2[half:])
    f2 = fit_and_score_4block(tr2, te2)
    true_diff = float(c3[(c1 - c0) > 0].mean() - c3[(c1 - c0) <= 0].mean())
    mb = manski_diff_bounds(c1 - c0, c3, obs, float(c3.min()), float(c3.max()))
    assert f2["b_raw"] > 0.30 and f2["b_raw_iv"] > 0.30 and f2["b_raw_iv"] / f2["se_raw_iv"] > 5.0 and f2["dr2_raw"] > 0.01, f"UT2 fail: {f2}"
    assert mb["manski_lo"] <= true_diff <= mb["manski_hi"]
    print(f"UT2 PASS (planted climb): OLS b_raw={f2['b_raw']:+.3f}, split-y2 IV b_iv={f2['b_raw_iv']:+.3f} (SE={f2['se_raw_iv']:.3f}), "
          f"OOS dR2={f2['dr2_raw']:+.4f}, true_diff={true_diff:+.3f} in Manski [{mb['manski_lo']:+.2f},{mb['manski_hi']:+.2f}].", flush=True)
    print("UNIT TESTS PASSED!\n", flush=True)


def main():
    t0 = time.perf_counter()
    run_unit_tests()

    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd = os.path.dirname(p); bname = os.path.basename(rd)
        if any(k in bname for k in SKIP):
            continue
        row = torch.load(p, map_location="cpu", weights_only=False)
        S = row["S"].numpy()
        if len(S) < 80000:
            continue
        R = row["R"].numpy()
        er = np.asarray(row["ep_returns"], dtype=np.float64)
        S_ep = S[:100000].reshape(100, 1000, 17).astype(np.float32)
        R_ep = R[:100000].reshape(100, 1000).astype(np.float32)
        R100_ep = compute_r100(R_ep) / 100.0
        name = short_life_name(bname); cfg = config_group(name); cls = classify_life_end(S, er)
        up90 = np.cos(S_ep[:, :, 1]) >= 0.0
        ron = detect_onset_life(S_ep[:, :, 8], up90, 50, 1.0)
        mu0 = S_ep[0].mean(0); sd0 = np.maximum(S_ep[0].std(0), 1e-2)
        lives.append(dict(
            name=name, cfg=cfg, cls=cls, S_ep=S_ep, R_ep=R_ep, R100_ep=R100_ep, er=er[:100] / 1000.0,
            has_on=ron["has_on"], ep_on=ron["ep_on"] if ron["has_on"] else 100,
            t_on=ron["t_on"] if ron["has_on"] else 0, mu0=mu0, sd0=sd0,
        ))
    cfgs_all = sorted({l["cfg"] for l in lives})
    print(f"Loaded {len(lives)} lives across {len(cfgs_all)} distinct settings in {time.perf_counter()-t0:.1f}s\n", flush=True)

    Qs = [make_birth_hyperplanes(17, 4, seed=10 + s) for s in range(3)]
    for lv in lives:
        lv["cells_rand"] = [assign_cells_rand(lv["S_ep"], Q, lv["mu0"], lv["sd0"]) for Q in Qs]
        lv["cells_phys"] = assign_cells_phys(lv["S_ep"])

    # =========================================================================
    # PART 1: WITHIN A LIFE — 4-BLOCK DISJOINT STRETCHES (OLS vs SPLIT-Y2 IV)
    # =========================================================================
    print("==========================================================================================")
    print("PART 1: WITHIN-LIFE SMALL-CLIMB TIE (4 disjoint whole-ep blocks; OLS vs split-y2 IV; ep 0..49 -> 50..99)")
    print("==========================================================================================")

    for g_tag, p_tag, pay_key, W, H_end in [
        ("G_rand16", "R100", "R100_ep", 1, None),
        ("G_rand16", "R100", "R100_ep", 3, None),
        ("G_rand16", "R100", "R100_ep", 5, None),
        ("G_rand16", "R100", "R100_ep", 1, 10),
        ("G_rand16", "r1",   "R_ep",    3, None),
        ("G_phys8",  "R100", "R100_ep", 3, None),
        ("G_phys8",  "r1",   "R_ep",    3, None),
    ]:
        by_cfg = defaultdict(list)
        by_cls_cfg = defaultdict(lambda: defaultdict(list))
        for lv in lives:
            cell_list = lv["cells_rand"] if g_tag == "G_rand16" else [lv["cells_phys"]]
            nc = 16 if g_tag == "G_rand16" else 8
            seed_outs = []
            for cel in cell_list:
                tr = extract_4block_stretches(cel, lv[pay_key], nc, W, 0, 50, m_min=10, H_end=H_end)
                te = extract_4block_stretches(cel, lv[pay_key], nc, W, 50, 100, m_min=10, H_end=H_end)
                full = extract_4block_stretches(cel, lv[pay_key], nc, W, 0, 100, m_min=10, H_end=H_end)
                fo = fit_and_score_4block(tr, te)
                ff = fit_and_score_4block(full, None)
                if ff["ok"]:
                    y_p05, y_p95 = float(np.percentile(lv["er"], 5)), float(np.percentile(lv["er"], 95))
                    mb90 = manski_diff_bounds(full["y1"] - full["y0"], full["y3"], full["obs3"], y_p05, y_p95)
                    mbmm = manski_diff_bounds(full["y1"] - full["y0"], full["y3"], full["obs3"], float(lv["er"].min()), float(lv["er"].max()))
                    seed_outs.append(dict(fo=fo, ff=ff, mb90=mb90, mbmm=mbmm))
            if seed_outs:
                rec_l = dict(
                    b_naive=np.nanmean([x["ff"]["b_naive"] for x in seed_outs]),
                    b_raw_all=np.nanmean([x["ff"]["b_raw"] for x in seed_outs]),
                    b_raw_iv=np.nanmean([x["ff"]["b_raw_iv"] for x in seed_outs]),
                    r_fs_raw=np.nanmean([x["ff"]["r_fs_raw"] for x in seed_outs]),
                    b_glob_all=np.nanmean([x["ff"]["b_glob"] for x in seed_outs]),
                    b_glob_iv=np.nanmean([x["ff"]["b_glob_iv"] for x in seed_outs]),
                    b_loc_all=np.nanmean([x["ff"]["b_loc"] for x in seed_outs]),
                    b_loc_iv=np.nanmean([x["ff"]["b_loc_iv"] for x in seed_outs]),
                    r_fs_loc=np.nanmean([x["ff"]["r_fs_loc"] for x in seed_outs]),
                    dr2_raw=np.nanmean([x["fo"]["dr2_raw"] for x in seed_outs if x["fo"]["ok"] and x["fo"]["oos_ok"]]) if any(x["fo"]["ok"] and x["fo"]["oos_ok"] for x in seed_outs) else float("nan"),
                    dr2_loc=np.nanmean([x["fo"]["dr2_loc"] for x in seed_outs if x["fo"]["ok"] and x["fo"]["oos_ok"]]) if any(x["fo"]["ok"] and x["fo"]["oos_ok"] for x in seed_outs) else float("nan"),
                    mrat_raw=np.nanmean([x["fo"]["mse_rat_raw"] for x in seed_outs if x["fo"]["ok"] and x["fo"]["oos_ok"]]) if any(x["fo"]["ok"] and x["fo"]["oos_ok"] for x in seed_outs) else float("nan"),
                    mrat_loc=np.nanmean([x["fo"]["mse_rat_loc"] for x in seed_outs if x["fo"]["ok"] and x["fo"]["oos_ok"]]) if any(x["fo"]["ok"] and x["fo"]["oos_ok"] for x in seed_outs) else float("nan"),
                    n_obs=np.mean([x["ff"]["n_obs"] for x in seed_outs]),
                    n_cl=np.mean([x["ff"]["n_cl"] for x in seed_outs]),
                    p_ab_pos=np.nanmean([x["mb90"]["p_ab_pos"] for x in seed_outs if x["mb90"]["ok"]]),
                    p_ab_neg=np.nanmean([x["mb90"]["p_ab_neg"] for x in seed_outs if x["mb90"]["ok"]]),
                    obs_diff=np.nanmean([x["mb90"]["obs_diff"] for x in seed_outs if x["mb90"]["ok"]]),
                    m90_lo=np.nanmean([x["mb90"]["manski_lo"] for x in seed_outs if x["mb90"]["ok"]]),
                    m90_hi=np.nanmean([x["mb90"]["manski_hi"] for x in seed_outs if x["mb90"]["ok"]]),
                    mmm_lo=np.nanmean([x["mbmm"]["manski_lo"] for x in seed_outs if x["mbmm"]["ok"]]),
                    mmm_hi=np.nanmean([x["mbmm"]["manski_hi"] for x in seed_outs if x["mbmm"]["ok"]]),
                )
                by_cfg[lv["cfg"]].append(rec_l)
                by_cls_cfg[lv["cls"]][lv["cfg"]].append(rec_l)

        def summarize_cfg(d_cfg):
            cs = sorted(d_cfg.keys())
            out = {"n_cfg": len(cs)}
            for k in ("b_naive", "b_raw_all", "b_raw_iv", "r_fs_raw", "b_glob_all", "b_glob_iv",
                      "b_loc_all", "b_loc_iv", "r_fs_loc", "dr2_raw", "dr2_loc", "mrat_raw", "mrat_loc",
                      "n_obs", "n_cl", "p_ab_pos", "p_ab_neg", "obs_diff", "m90_lo", "m90_hi", "mmm_lo", "mmm_hi"):
                vs = np.array([float(np.nanmean([x[k] for x in d_cfg[c]])) for c in cs])
                vs = vs[np.isfinite(vs)]
                m = float(vs.mean()) if len(vs) else float("nan")
                med = float(np.median(vs)) if len(vs) else float("nan")
                se = float(vs.std(ddof=1) / math.sqrt(len(vs))) if len(vs) > 1 else float("nan")
                out[k] = (m, se, 2.8 * se, med)
            return out

        sm = summarize_cfg(by_cfg)
        h_s = f"H{H_end}" if H_end else f"H{W}"
        iv_note = " (W=1 half-ep split: shares ep luck)" if W == 1 else " (disjoint symmetric eps)"
        print(f"\n  [{g_tag:8s} | {p_tag:4s} | W={W}ep {h_s:3s} | n={sm['n_cfg']} cfg | stretches={sm['n_obs'][0]:.0f} in {sm['n_cl'][0]:.1f} disjoint blocks]{iv_note}")
        print(f"    Naive 3-block (shared-mid trap) : b_naive = {sm['b_naive'][0]:+.3f} (SE={sm['b_naive'][1]:.3f})")
        print(f"    4-block RAW   OLS vs IV         : OLS={sm['b_raw_all'][0]:+.3f}+/-{1.96*sm['b_raw_all'][1]:.3f} (MDE={sm['b_raw_all'][2]:.3f}) | "
              f"IV={sm['b_raw_iv'][0]:+.3f}+/-{1.96*sm['b_raw_iv'][1]:.3f} (MDE={sm['b_raw_iv'][2]:.3f}, r_fs={sm['r_fs_raw'][0]:.2f}) | OOS med_dR2={sm['dr2_raw'][3]:+.4f} MSE_rat={sm['mrat_raw'][3]:.3f}")
        print(f"    Drift-parted  LOCAL OLS vs IV   : OLS={sm['b_loc_all'][0]:+.3f}+/-{1.96*sm['b_loc_all'][1]:.3f} (MDE={sm['b_loc_all'][2]:.3f}) | "
              f"IV={sm['b_loc_iv'][0]:+.3f}+/-{1.96*sm['b_loc_iv'][1]:.3f} (MDE={sm['b_loc_iv'][2]:.3f}, r_fs={sm['r_fs_loc'][0]:.2f}) | OOS med_dR2={sm['dr2_loc'][3]:+.4f} MSE_rat={sm['mrat_loc'][3]:.3f}")
        print(f"    Global drift  GLOBAL OLS vs IV  : OLS={sm['b_glob_all'][0]:+.3f} | IV={sm['b_glob_iv'][0]:+.3f}")
        print(f"    Abandonment & Manski (rise-non) : p_ab(+/-)={100*sm['p_ab_pos'][0]:.1f}%/{100*sm['p_ab_neg'][0]:.1f}% | "
              f"obs_diff={sm['obs_diff'][0]:+.3f} | Manski[p05,p95]=[{sm['m90_lo'][0]:+.2f},{sm['m90_hi'][0]:+.2f}] | [min,max]=[{sm['mmm_lo'][0]:+.2f},{sm['mmm_hi'][0]:+.2f}]")
        if g_tag == "G_rand16" and p_tag == "R100" and W == 3 and H_end is None:
            for cl_n in ("level", "on_back"):
                sc = summarize_cfg(by_cls_cfg[cl_n])
                print(f"      -> {cl_n:8s} (n={sc['n_cfg']} cfg): RAW OLS={sc['b_raw_all'][0]:+.3f} / IV={sc['b_raw_iv'][0]:+.3f} (MDE={sc['b_raw_iv'][2]:.3f}) | "
                      f"LOCAL OLS={sc['b_loc_all'][0]:+.3f} / IV={sc['b_loc_iv'][0]:+.3f} (MDE={sc['b_loc_iv'][2]:.3f}) | OOS dR2={sc['dr2_raw'][0]:+.4f}/{sc['dr2_loc'][0]:+.4f}")

    # Whole-episode global 4-block (OLS vs split-y2 IV for W=3 and W=5!)
    print("\n  [WHOLE-EPISODE GLOBAL 4-BLOCK (no cells): OLS vs split-y2 IV (disjoint eps for W=3,5; halves for W=1)]")
    for W in (1, 3, 5):
        b_ols_c, b_iv_c, rfs_c, dr2_c = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for lv in lives:
            er = lv["er"]
            def mk_ep4(lo, hi):
                y0, y1, y2, y2a, y2b, y3 = [], [], [], [], [], []
                for e in range(lo, hi - 4 * W + 1, 4 * W):
                    y0.append(er[e : e + W].mean()); y1.append(er[e + W : e + 2 * W].mean())
                    y2.append(er[e + 2 * W : e + 3 * W].mean()); y3.append(er[e + 3 * W : e + 4 * W].mean())
                    if W >= 3:
                        ep2 = list(range(e + 2 * W, e + 3 * W))
                        y2a.append(er[ep2[0::2]].mean()); y2b.append(er[ep2[1::2]].mean())
                    else:
                        y2a.append(float(lv["R_ep"][e + 2 * W, :500].mean()))
                        y2b.append(float(lv["R_ep"][e + 2 * W, 500:].mean()))
                return map(np.array, (y0, y1, y2, y2a, y2b, y3))
            a0, a1, a2, a2a, a2b, a3 = mk_ep4(0, 100)
            if len(a0) >= 5:
                bt = ols_fit(np.column_stack([np.ones(len(a0)), a2, a1 - a0]), a3)
                biv, _, rfs = iv_sym_clustered_se(a2a, a2b, a1 - a0, a3, np.arange(len(a0)))
                b_ols_c[lv["cfg"]].append(float(bt[2])); b_iv_c[lv["cfg"]].append(float(biv[2])); rfs_c[lv["cfg"]].append(rfs)
            t0_, t1_, t2_, _, _, t3_ = mk_ep4(0, 50); e0_, e1_, e2_, _, _, e3_ = mk_ep4(50, 100)
            if len(t0_) >= 4 and len(e0_) >= 4:
                b0 = ols_fit(np.column_stack([np.ones(len(t0_)), t2_]), t3_)
                b1 = ols_fit(np.column_stack([np.ones(len(t0_)), t2_, t1_ - t0_]), t3_)
                v = float(np.var(e3_))
                if v > 1e-8:
                    r0 = 1.0 - float(np.mean((e3_ - np.column_stack([np.ones(len(e0_)), e2_]) @ b0) ** 2)) / v
                    r1 = 1.0 - float(np.mean((e3_ - np.column_stack([np.ones(len(e0_)), e2_, e1_ - e0_]) @ b1) ** 2)) / v
                    dr2_c[lv["cfg"]].append(r1 - r0)
        vo = np.array([np.mean(b_ols_c[c]) for c in sorted(b_ols_c)])
        vi = np.array([np.nanmean(b_iv_c[c]) for c in sorted(b_iv_c)]); vi = vi[np.isfinite(vi)]
        vr = np.array([np.nanmean(rfs_c[c]) for c in sorted(rfs_c)])
        dv = np.array([np.nanmean(dr2_c[c]) for c in sorted(dr2_c)]); dv = dv[np.isfinite(dv)]
        so = vo.std(ddof=1) / math.sqrt(len(vo)); si = vi.std(ddof=1) / math.sqrt(len(vi))
        ds_s = f"{dv.mean():+.4f}" if len(dv) else "n/a"
        print(f"    W={W}ep (n={len(vo)} cfg, n_blks={100//(4*W)}): OLS={vo.mean():+.3f}+/-{1.96*so:.3f} (MDE={2.8*so:.3f}) | "
              f"IV={vi.mean():+.3f}+/-{1.96*si:.3f} (MDE={2.8*si:.3f}, r_fs={np.nanmean(vr):.2f}) | OOS dR2={ds_s}")

    # =========================================================================
    # PART 2: ACROSS SCALE — FIT ONLY ON SMALL NON-ONSET CLIMBS, LOSO TEST ON RUNNING
    # =========================================================================
    print("\n==========================================================================================")
    print("PART 2: ACROSS SCALE — FIT ONLY ON SMALL NON-ONSET CHANGES (OLS & IV) -> LOSO TEST ON RUNNING")
    print("==========================================================================================")

    small_2A_by_cfg = defaultdict(list)  # (y2, y2a, y2b, d_rec, y3)
    small_2B_by_cfg = defaultdict(list)  # (y2, y2a, y2b, d_rec, y3)
    for lv in lives:
        for W in (1, 3):
            lo_e = 0 if lv["cls"] == "on_back" else min(lv["ep_on"] + 5, 90)
            st = extract_4block_stretches(lv["cells_rand"][0], lv["R100_ep"], 16, W, lo_e, 100, m_min=10)
            om = st["obs3"] & (np.abs(st["y1"] - st["y0"]) < 0.5)
            if om.sum() > 0:
                small_2A_by_cfg[lv["cfg"]].append((st["y2"][om], st["y2a"][om], st["y2b"][om], (st["y1"] - st["y0"])[om], st["y3"][om]))

        e_lim = min(lv["ep_on"], 4) if lv["has_on"] else 5
        y0b, y1b, y2b, y2ab, y2bb, y3b = [], [], [], [], [], []
        for e in range(e_lim + 1):
            t_max = lv["t_on"] if (lv["has_on"] and e == lv["ep_on"]) else 1000
            for t in range(0, t_max - 40 + 1, 40):
                if lv["S_ep"][e, t : t + 30, 8].mean() < 1.0:
                    y0b.append(lv["R_ep"][e, t : t + 10].mean())
                    y1b.append(lv["R_ep"][e, t + 10 : t + 20].mean())
                    y2b.append(lv["R_ep"][e, t + 20 : t + 30].mean())
                    y2ab.append(lv["R_ep"][e, t + 20 : t + 30 : 2].mean())
                    y2bb.append(lv["R_ep"][e, t + 21 : t + 30 : 2].mean())
                    y3b.append(lv["R_ep"][e, t + 30 : t + 40].mean())
        if y0b:
            y0b, y1b, y2b, y2ab, y2bb, y3b = map(np.array, (y0b, y1b, y2b, y2ab, y2bb, y3b))
            small_2B_by_cfg[lv["cfg"]].append((y2b, y2ab, y2bb, y1b - y0b, y3b))

    def fit_small_tie_excl(pool_by_cfg: dict, excl_cfg: str, use_iv: bool = False) -> np.ndarray:
        y2s, y2as, y2bs, drs, y3s = [], [], [], [], []
        for c, lst in pool_by_cfg.items():
            if c == excl_cfg:
                continue
            for a, aa, ab, b, d in lst:
                y2s.append(a); y2as.append(aa); y2bs.append(ab); drs.append(b); y3s.append(d)
        Y2, Y2a, Y2b, DR, Y3 = map(np.concatenate, (y2s, y2as, y2bs, drs, y3s))
        if use_iv:
            biv, _, _ = iv_sym_clustered_se(Y2a, Y2b, DR, Y3, np.arange(len(Y2)))
            return biv
        return ols_fit(np.column_stack([np.ones(len(Y2)), Y2, DR]), Y3)

    for p_name, pool in [("2A (ep-scale small within-way)", small_2A_by_cfg), ("2B (turn-scale pre-onset 4x10t)", small_2B_by_cfg)]:
        b_ols, b_iv = [], []
        n_tot = 0
        for c in cfgs_all:
            if not pool[c]: continue
            Y2 = np.concatenate([x[0] for x in pool[c]]); Y2a = np.concatenate([x[1] for x in pool[c]])
            Y2b = np.concatenate([x[2] for x in pool[c]]); DR = np.concatenate([x[3] for x in pool[c]])
            Y3 = np.concatenate([x[4] for x in pool[c]])
            n_tot += len(Y2)
            if len(Y2) >= 20:
                b_ols.append(float(ols_fit(np.column_stack([np.ones(len(Y2)), Y2, DR]), Y3)[2]))
                biv, _, _ = iv_sym_clustered_se(Y2a, Y2b, DR, Y3, np.arange(len(Y2)))
                b_iv.append(float(biv[2]))
        bo, bi = np.array(b_ols), np.array(b_iv)
        so = bo.std(ddof=1) / math.sqrt(len(bo)); si = bi.std(ddof=1) / math.sqrt(len(bi))
        print(f"  Small-climb fit {p_name:32s}: N={n_tot:6d} ({len(bo)} cfg) | "
              f"OLS b_rise={bo.mean():+.3f}+/-{1.96*so:.3f} (MDE={2.8*so:.3f}) | "
              f"IV b_rise={bi.mean():+.3f}+/-{1.96*si:.3f} (MDE={2.8*si:.3f})")

    print("\n  --- Test 2-life: Predicting running (level vs back) & final pay (ep 80..99), LOSO across 12 cfg ---")
    for cut_name, feat_fn in [
        ("ep 0..2   (y_now=ep2, d=ep1-ep0)", lambda lv: (lv["er"][2], lv["er"][1] - lv["er"][0])),
        ("ep 0 t<300 (y_now=[200:300], d=[100:200]-[0:100])", lambda lv: (float(lv["R_ep"][0, 200:300].mean()), float(lv["R_ep"][0, 100:200].mean() - lv["R_ep"][0, 0:100].mean()))),
    ]:
        y_final = np.array([float(lv["er"][80:100].mean()) for lv in lives])
        is_lvl = np.array([lv["cls"] == "level" for lv in lives])
        lvl_vs_bk = is_lvl | np.array([lv["cls"] == "on_back" for lv in lives])
        feats = np.array([feat_fn(lv) for lv in lives])
        y_now_all, d_rec_all = feats[:, 0], feats[:, 1]
        cfg_arr = np.array([lv["cfg"] for lv in lives])

        pred_now, pred_2Ao, pred_2Ai, pred_2Bi, pred_free = [np.zeros(len(lives)) for _ in range(5)]
        sc_now, sc_2Ao, sc_2Ai, sc_2Bi = [np.zeros(len(lives)) for _ in range(4)]
        for i, lv in enumerate(lives):
            tr_m = (cfg_arr != lv["cfg"])
            b0 = ols_fit(np.column_stack([np.ones(tr_m.sum()), y_now_all[tr_m]]), y_final[tr_m])
            bf = ols_fit(np.column_stack([np.ones(tr_m.sum()), y_now_all[tr_m], d_rec_all[tr_m]]), y_final[tr_m])
            bt2Ao = fit_small_tie_excl(small_2A_by_cfg, lv["cfg"], use_iv=False)
            bt2Ai = fit_small_tie_excl(small_2A_by_cfg, lv["cfg"], use_iv=True)
            bt2Bi = fit_small_tie_excl(small_2B_by_cfg, lv["cfg"], use_iv=True)

            def map_score(bt):
                s_tr = bt[0] + bt[1] * y_now_all[tr_m] + bt[2] * d_rec_all[tr_m]
                s_i = bt[0] + bt[1] * y_now_all[i] + bt[2] * d_rec_all[i]
                c_cal = ols_fit(np.column_stack([np.ones(tr_m.sum()), s_tr]), y_final[tr_m])
                return s_i, c_cal[0] + c_cal[1] * s_i

            sc_now[i], pred_now[i] = y_now_all[i], b0[0] + b0[1] * y_now_all[i]
            sc_2Ao[i], pred_2Ao[i] = map_score(bt2Ao)
            sc_2Ai[i], pred_2Ai[i] = map_score(bt2Ai)
            sc_2Bi[i], pred_2Bi[i] = map_score(bt2Bi)
            pred_free[i] = bf[0] + bf[1] * y_now_all[i] + bf[2] * d_rec_all[i]

        r2_f = lambda p: 1.0 - float(np.mean((y_final - p) ** 2)) / float(np.var(y_final))
        auc_0 = auroc_score(is_lvl[lvl_vs_bk], sc_now[lvl_vs_bk])
        auc_2Ao = auroc_score(is_lvl[lvl_vs_bk], sc_2Ao[lvl_vs_bk])
        auc_2Ai = auroc_score(is_lvl[lvl_vs_bk], sc_2Ai[lvl_vs_bk])
        auc_2Bi = auroc_score(is_lvl[lvl_vs_bk], sc_2Bi[lvl_vs_bk])
        auc_fr = auroc_score(is_lvl[lvl_vs_bk], pred_free[lvl_vs_bk])

        rng_b = np.random.default_rng(7)
        d_aucs, d_r2s = [], []
        for _ in range(500):
            bc = rng_b.choice(cfgs_all, size=len(cfgs_all), replace=True)
            idx_b = np.concatenate([np.nonzero(cfg_arr == c)[0] for c in bc])
            m_lb = lvl_vs_bk[idx_b]
            if is_lvl[idx_b][m_lb].sum() > 0 and (~is_lvl[idx_b][m_lb]).sum() > 0:
                d_aucs.append(auroc_score(is_lvl[idx_b][m_lb], sc_2Ai[idx_b][m_lb]) - auroc_score(is_lvl[idx_b][m_lb], sc_now[idx_b][m_lb]))
            v_b = float(np.var(y_final[idx_b]))
            if v_b > 1e-8:
                r0b = 1.0 - float(np.mean((y_final[idx_b] - pred_now[idx_b]) ** 2)) / v_b
                r2b = 1.0 - float(np.mean((y_final[idx_b] - pred_2Ai[idx_b]) ** 2)) / v_b
                d_r2s.append(r2b - r0b)
        mde_a = 2.8 * float(np.std(d_aucs, ddof=1)) if d_aucs else float("nan")
        mde_r = 2.8 * float(np.std(d_r2s, ddof=1)) if d_r2s else float("nan")
        print(f"    {cut_name}:")
        print(f"      AUROC (level vs back): y_now={auc_0:.3f} | +2A_OLS={auc_2Ao:.3f} ({auc_2Ao-auc_0:+.3f}) | "
              f"+2A_IV={auc_2Ai:.3f} ({auc_2Ai-auc_0:+.3f}, MDE={mde_a:.3f}) | +2B_IV={auc_2Bi:.3f} ({auc_2Bi-auc_0:+.3f}) | free={auc_fr:.3f}")
        print(f"      Final pay R^2 (33)   : y_now={r2_f(pred_now):+.3f} | +2A_OLS={r2_f(pred_2Ao):+.3f} ({r2_f(pred_2Ao)-r2_f(pred_now):+.3f}) | "
              f"+2A_IV={r2_f(pred_2Ai):+.3f} ({r2_f(pred_2Ai)-r2_f(pred_now):+.3f}, MDE={mde_r:.3f}) | +2B_IV={r2_f(pred_2Bi):+.3f} | free={r2_f(pred_free):+.3f}")

    # Test 2-stretch: Pre-onset upright openings >= 30t
    print("\n  --- Test 2-stretch: Pre-onset upright openings (>=30t upright) -> runs after t=30 & future pay [30:100], LOSO ---")
    st_recs = []
    for lv in lives:
        e_lim = min(lv["ep_on"], 10) if lv["has_on"] else 20
        for e in range(e_lim + 1):
            up = np.cos(lv["S_ep"][e, :, 1]) >= 0.0
            t = 0
            while t < 960:
                if not up[t]:
                    t += 1; continue
                t_end = t
                while t_end < 1000 and up[t_end]:
                    t_end += 1
                L_up = t_end - t
                pre_ok = (not lv["has_on"]) or (e < lv["ep_on"]) or (e == lv["ep_on"] and t + 30 <= lv["t_on"])
                if L_up >= 30 and pre_ok and lv["S_ep"][e, t : t + 30, 8].mean() < 1.0:
                    y0 = float(lv["R_ep"][e, t : t + 10].mean())
                    y1 = float(lv["R_ep"][e, t + 10 : t + 20].mean())
                    y2 = float(lv["R_ep"][e, t + 20 : t + 30].mean())
                    ran_later = False
                    if L_up >= 50:
                        vx_rem = lv["S_ep"][e, t + 30 : t_end, 8]
                        if len(vx_rem) >= 20:
                            cs = np.concatenate([[0.0], np.cumsum(vx_rem)])
                            ran_later = bool(((cs[20:] - cs[:-20]) / 20.0 >= 1.0).any())
                    has_100 = bool(L_up >= 100)
                    y_fut = float(lv["R_ep"][e, t + 30 : t + 100].mean()) if has_100 else float("nan")
                    y_unc = float(lv["R_ep"][e, t + 30 : min(t + 100, 1000)].mean())
                    st_recs.append(dict(cfg=lv["cfg"], y2=y2, d=y1 - y0, ran=ran_later, has100=has_100, y_fut=y_fut, y_unc=y_unc))
                t = t_end + 1

    n_st_o = len(st_recs); n_ran = sum(x["ran"] for x in st_recs); n_h100 = sum(x["has100"] for x in st_recs)
    st_cfg = np.array([x["cfg"] for x in st_recs])
    st_y2 = np.array([x["y2"] for x in st_recs]); st_d = np.array([x["d"] for x in st_recs])
    st_ran = np.array([x["ran"] for x in st_recs], bool); st_h100 = np.array([x["has100"] for x in st_recs], bool)
    st_yfut = np.array([x["y_fut"] for x in st_recs]); st_yunc = np.array([x["y_unc"] for x in st_recs])
    sc_2Ai, sc_2Bi, pr_now_u, pr_2Bi_u, pr_fr_u = [np.zeros(n_st_o) for _ in range(5)]
    for i, rec in enumerate(st_recs):
        tr_m = (st_cfg != rec["cfg"])
        bt2Ai = fit_small_tie_excl(small_2A_by_cfg, rec["cfg"], use_iv=True)
        bt2Bi = fit_small_tie_excl(small_2B_by_cfg, rec["cfg"], use_iv=True)
        sc_2Ai[i] = bt2Ai[0] + bt2Ai[1] * st_y2[i] + bt2Ai[2] * st_d[i]
        sc_2Bi[i] = bt2Bi[0] + bt2Bi[1] * st_y2[i] + bt2Bi[2] * st_d[i]
        b0 = ols_fit(np.column_stack([np.ones(tr_m.sum()), st_y2[tr_m]]), st_yunc[tr_m])
        bf = ols_fit(np.column_stack([np.ones(tr_m.sum()), st_y2[tr_m], st_d[tr_m]]), st_yunc[tr_m])
        s2B_tr = bt2Bi[0] + bt2Bi[1] * st_y2[tr_m] + bt2Bi[2] * st_d[tr_m]
        c2B = ols_fit(np.column_stack([np.ones(tr_m.sum()), s2B_tr]), st_yunc[tr_m])
        pr_now_u[i] = b0[0] + b0[1] * st_y2[i]; pr_2Bi_u[i] = c2B[0] + c2B[1] * sc_2Bi[i]
        pr_fr_u[i] = bf[0] + bf[1] * st_y2[i] + bf[2] * st_d[i]

    auc_s0 = auroc_score(st_ran, st_y2); auc_s2A = auroc_score(st_ran, sc_2Ai); auc_s2B = auroc_score(st_ran, sc_2Bi)
    r2_u = lambda p: 1.0 - float(np.mean((st_yunc - p) ** 2)) / float(np.var(st_yunc))
    mb_st = manski_diff_bounds(st_d, st_yfut, st_h100, float(np.nanmin(st_yfut)), float(np.nanmax(st_yfut)))
    print(f"    Eligible pre-onset upright openings: N={n_st_o} ({len(np.unique(st_cfg))} cfg) | ran_later={n_ran} ({100*n_ran/n_st_o:.1f}%) | stayed_100t={n_h100} ({100*n_h100/n_st_o:.1f}%)")
    print(f"    AUROC (opening runs later) : y_now={auc_s0:.3f} | +2A_IV={auc_s2A:.3f} ({auc_s2A-auc_s0:+.3f}) | +2B_IV={auc_s2B:.3f} ({auc_s2B-auc_s0:+.3f})")
    print(f"    Uncond pay [30:100] R^2    : y_now={r2_u(pr_now_u):+.3f} | +2B_IV={r2_u(pr_2Bi_u):+.3f} ({r2_u(pr_2Bi_u)-r2_u(pr_now_u):+.3f}) | free_LOSO={r2_u(pr_fr_u):+.3f}")
    if mb_st["ok"]:
        print(f"    Stayed-up [30:100] Manski  : fell<100t (+d/-d)={100*mb_st['p_ab_pos']:.1f}%/{100*mb_st['p_ab_neg']:.1f}% | "
              f"obs_diff={mb_st['obs_diff']:+.3f} | Manski=[{mb_st['manski_lo']:+.2f}, {mb_st['manski_hi']:+.2f}]")

    # =========================================================================
    # PART 3: CLAIM ON STUCK LIVES' UPRIGHT TRIES + SHARE THAT TURNS THE CHOICE!
    # =========================================================================
    print("\n==========================================================================================")
    print("PART 3: CLAIM ON STUCK LIVES' UPRIGHT TRIES vs CRAWL & SHARE TURNING THE CHOICE (n=4 stuck cfg)")
    print("==========================================================================================")
    stuck_lives = [lv for lv in lives if lv["cls"] == "on_back"]
    # Print pooled small-climb coefficients used by LOSO transfer
    bt_2Ao_all = fit_small_tie_excl(small_2A_by_cfg, "__none__", use_iv=False)
    bt_2Ai_all = fit_small_tie_excl(small_2A_by_cfg, "__none__", use_iv=True)
    bt_2Bi_all = fit_small_tie_excl(small_2B_by_cfg, "__none__", use_iv=True)
    print(f"  Pooled small-climb fits [a0, b_now, b_rise]: 2A_OLS={np.round(bt_2Ao_all,3)} | 2A_IV={np.round(bt_2Ai_all,3)} | 2B_IV={np.round(bt_2Bi_all,3)}")

    for age in (1, 3, 5, 10, 20):
        rows_cfg = defaultdict(list)
        all_op_now, all_op_full_2Ai, all_op_flip_2Ai, all_op_flip_2Bi = [], [], [], []
        post3_op_now, post3_op_full_2Ai, post3_op_flip_2Ai, post3_op_flip_2Bi = [], [], [], []
        for lv in stuck_lives:
            e_cur = age - 1
            bk_m = np.cos(lv["S_ep"][e_cur, :, 1]) < 0.0
            y_crawl = float(lv["R_ep"][e_cur, bk_m].mean()) if bk_m.any() else float(lv["er"][e_cur])
            up_ep_means = [float(lv["R_ep"][e, np.cos(lv["S_ep"][e, :, 1]) >= 0.0].mean())
                           if (np.cos(lv["S_ep"][e, :, 1]) >= 0.0).any() else float("nan") for e in range(age)]
            y_now_up = up_ep_means[age - 1]
            d_ep_up = (up_ep_means[age - 2] - up_ep_means[age - 3]) if age >= 3 else float("nan")

            # Also scan ALL upright openings >=30t in ep 0..age-1 to measure exact share of tries turning choice!
            bt2Ao = fit_small_tie_excl(small_2A_by_cfg, lv["cfg"], use_iv=False)
            bt2Ai = fit_small_tie_excl(small_2A_by_cfg, lv["cfg"], use_iv=True)
            bt2Bi = fit_small_tie_excl(small_2B_by_cfg, lv["cfg"], use_iv=True)

            y_now_in, d_in_up = float("nan"), float("nan")
            for e in range(age - 1, -1, -1):
                up_e = np.cos(lv["S_ep"][e, :, 1]) >= 0.0
                t_fall = int(np.argmin(up_e)) if (~up_e).any() else 1000
                if t_fall >= 30:
                    yi = float(lv["R_ep"][e, 20:30].mean())
                    di = float(lv["R_ep"][e, 10:20].mean() - lv["R_ep"][e, 0:10].mean())
                    if not math.isfinite(y_now_in):
                        y_now_in, d_in_up = yi, di
                    bk_e = ~up_e
                    yc_e = float(lv["R_ep"][e, bk_e].mean()) if bk_e.any() else y_crawl
                    now_ok = (bt2Ai[0] + bt2Ai[1] * yi) > yc_e
                    f2A_ok = (bt2Ai[0] + bt2Ai[1] * yi + bt2Ai[2] * di) > yc_e
                    now_b = (bt2Bi[0] + bt2Bi[1] * yi) > yc_e
                    f2B_ok = (bt2Bi[0] + bt2Bi[1] * yi + bt2Bi[2] * di) > yc_e
                    all_op_now.append(now_ok); all_op_full_2Ai.append(f2A_ok)
                    all_op_flip_2Ai.append((not now_ok) and f2A_ok); all_op_flip_2Bi.append((not now_b) and f2B_ok)
                    if e >= 3:
                        post3_op_now.append(now_ok); post3_op_full_2Ai.append(f2A_ok)
                        post3_op_flip_2Ai.append((not now_ok) and f2A_ok); post3_op_flip_2Bi.append((not now_b) and f2B_ok)

            b_own_iv = float("nan")
            if age >= 12:
                st_own = extract_4block_stretches(lv["cells_rand"][0], lv["R100_ep"], 16, 1, 0, age, m_min=5)
                fo_own = fit_and_score_4block(st_own)
                if fo_own["ok"]:
                    b_own_iv = fo_own["b_raw_iv"]

            lift_2Ao = bt2Ao[2] * d_ep_up if math.isfinite(d_ep_up) else float("nan")
            lift_2Ai = bt2Ai[2] * d_ep_up if math.isfinite(d_ep_up) else float("nan")
            hat_now_2Ai = (bt2Ai[0] + bt2Ai[1] * y_now_up) if math.isfinite(y_now_up) else float("nan")
            hat_2Ai = (hat_now_2Ai + lift_2Ai) if math.isfinite(d_ep_up) else float("nan")
            flip_ep = bool((hat_now_2Ai <= y_crawl) and (hat_2Ai > y_crawl)) if math.isfinite(hat_2Ai) else False
            turn_ep = bool(hat_2Ai > y_crawl) if math.isfinite(hat_2Ai) else False
            lift_own = b_own_iv * d_ep_up if (math.isfinite(b_own_iv) and math.isfinite(d_ep_up)) else float("nan")
            lift_2Bi = bt2Bi[2] * d_in_up if math.isfinite(d_in_up) else float("nan")
            hat_2Bi = (bt2Bi[0] + bt2Bi[1] * y_now_in + bt2Bi[2] * d_in_up) if math.isfinite(d_in_up) else float("nan")
            rows_cfg[lv["cfg"]].append(dict(
                y_crawl=y_crawl, y_now_up=y_now_up, d_ep_up=d_ep_up, lift_2Ao=lift_2Ao, lift_2Ai=lift_2Ai,
                hat_2Ai=hat_2Ai, turn_ep=float(turn_ep), flip_ep=float(flip_ep), lift_own=lift_own,
                y_now_in=y_now_in, d_in_up=d_in_up, lift_2Bi=lift_2Bi, hat_2Bi=hat_2Bi,
            ))

        cs = sorted(rows_cfg.keys())
        gm = lambda k: float(np.nanmean([np.nanmean([x[k] for x in rows_cfg[c]]) for c in cs]))
        yc, yu, de = gm("y_crawl"), gm("y_now_up"), gm("d_ep_up")
        l2Ao, l2Ai, h2Ai, lown = gm("lift_2Ao"), gm("lift_2Ai"), gm("hat_2Ai"), gm("lift_own")
        yi, di, l2Bi, h2Bi = gm("y_now_in"), gm("d_in_up"), gm("lift_2Bi"), gm("hat_2Bi")
        n_tr_op = len(all_op_now); n_p3 = len(post3_op_now)
        sh_ep = 100 * gm("turn_ep"); fl_ep = 100 * gm("flip_ep")
        sh_all_now = 100 * np.mean(all_op_now) if n_tr_op else float("nan")
        sh_all_full = 100 * np.mean(all_op_full_2Ai) if n_tr_op else float("nan")
        fl_all_2A = 100 * np.mean(all_op_flip_2Ai) if n_tr_op else float("nan")
        fl_all_2B = 100 * np.mean(all_op_flip_2Bi) if n_tr_op else float("nan")
        fl_p3_2A = 100 * np.mean(post3_op_flip_2Ai) if n_p3 else float("nan")
        fl_p3_full = 100 * np.mean(post3_op_full_2Ai) if n_p3 else float("nan")
        d_neg_cfg = sum(1 for c in cs if np.nanmean([x["d_in_up"] for x in rows_cfg[c]]) <= 0)
        print(f"  ep {age:2d} | crawl={yc:+.3f} | ep-up: y={yu:+.3f}, d={de:+.3f} -> lift_OLS/IV={l2Ao:+.3f}/{l2Ai:+.3f} (ownIV={lown:+.3f}), "
              f"hat_IV={h2Ai:+.3f} (gap={h2Ai-yc:+.3f}, beat={sh_ep:3.0f}%, flip={fl_ep:3.0f}%)")
        print(f"        | in-open(n={n_tr_op:2d}, d<=0:{d_neg_cfg}/4 cfg): y={yi:+.3f}, d={di:+.3f}, lift_2B={l2Bi:+.3f}, gap={h2Bi-yc:+.3f} | "
              f"all_ep beat(now/full)={sh_all_now:.1f}%/{sh_all_full:.1f}% flip(2A/2B)={fl_all_2A:.1f}%/{fl_all_2B:.1f}% | "
              f"ep>=3(n={n_p3:2d}) beat={fl_p3_full:.1f}% flip_2A={fl_p3_2A:.1f}%")

    print(f"\nTotal time: {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
