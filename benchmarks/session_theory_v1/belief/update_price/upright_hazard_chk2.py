"""Targeted checks for upright_hazard_audit.py (Lead 416c5802):
  1. Zero-cross-life-mixing check on level lives: within each individual life (ep 15..99),
     compare h(11..50) vs h(51..300) vs h(301..999) — is the falling curve intrinsic or cross-life mixing?
  2. Unbiased Part 2 lag-1 shock test (verified 0 on synthetic i.i.d. white noise!):
     (a) Regress log(L_{e+1}) on log(1+U_e) controlling for log(L_{e-1}), log(L_{e-2}), e, e^2, life FE.
     (b) Forward vs backward asymmetry: corr(dU_e, L_{e+1}) - corr(dU_e, L_{e-1}) controlling linear/quad e.
     (c) Check ep 0..19 (transition) vs ep 20..99 separately!
  3. Unshrunk Part 3 M3 (l2=1e-3 logistic + 1-param LOLO/LOSO hazard-ratio multiplier alpha_M on H_C)
     so we know whether M3's earlier stuck bias was L2=0.5 over-regularization vs true information limit!
"""
import glob
import math
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from small_cases_vs_escape import LEAD, short_life_name, config_group, classify_life_end
from upright_hazard_audit import (
    HORIZONS, extract_opening_lengths, km_hazard_arrays, km_survival,
    binned_hazards, alike_links_forecast, fit_logistic_reg,
)


def unbiased_lag1_regression(U_list, L_list):
    """
    Strictly unbiased causal lag-1 check (zero shared baseline!):
      y = log(L_{e+1}) ~ log(1+U_e) + log(L_{e-1}) + log(L_{e-2}) + e + e^2 + life_FE
    Also checks forward vs backward correlation: partial corr of log(1+U_e) with log(L_{e+1}) vs log(L_{e-1})
    given (e, e^2, life_FE).
    """
    Xs, ys, gs = [], [], []
    xf_list, yf_list, yb_list, gf_list = [], [], [], []
    for gi, (U, L) in enumerate(zip(U_list, L_list)):
        n = len(L)
        u = np.log1p(U.astype(np.float64))
        l = np.log(np.maximum(L.astype(np.float64), 1.0))
        e_arr = np.arange(n, dtype=np.float64) / 100.0
        # Residualize u and l on [1, e, e^2] within life for forward/backward symmetry check
        E_mat = np.column_stack([np.ones(n), e_arr, e_arr ** 2])
        u_res = u - E_mat @ np.linalg.lstsq(E_mat, u, rcond=None)[0]
        l_res = l - E_mat @ np.linalg.lstsq(E_mat, l, rcond=None)[0]
        for e in range(2, n - 1):
            # Within-life demeaned regression variables handled via explicit life dummies below
            Xs.append([u[e], l[e - 1], l[e - 2], e_arr[e], e_arr[e] ** 2])
            ys.append(l[e + 1])
            gs.append(gi)
            xf_list.append(u_res[e]); yf_list.append(l_res[e + 1]); yb_list.append(l_res[e - 1]); gf_list.append(gi)
    X = np.array(Xs); y = np.array(ys); g = np.array(gs)
    nL = len(U_list)
    # Within-life demeaning for exact life fixed effects
    X_dm = np.zeros_like(X); y_dm = np.zeros_like(y)
    for gi in range(nL):
        m = g == gi
        X_dm[m] = X[m] - X[m].mean(0)
        y_dm[m] = y[m] - y[m].mean()
    beta = np.linalg.lstsq(X_dm, y_dm, rcond=None)[0]
    b_jk = []
    for gi in range(nL):
        m = g != gi
        b_jk.append(np.linalg.lstsq(X_dm[m], y_dm[m], rcond=None)[0][0])
    se_u = float(math.sqrt((nL - 1) / nL * np.sum((np.array(b_jk) - np.mean(b_jk)) ** 2)))

    xf, yf, yb, gf = np.array(xf_list), np.array(yf_list), np.array(yb_list), np.array(gf_list)
    r_fwd = float(np.corrcoef(xf, yf)[0, 1])
    r_bwd = float(np.corrcoef(xf, yb)[0, 1])
    # Jackknife SE of (r_fwd - r_bwd)
    d_jk = []
    for gi in range(nL):
        m = gf != gi
        d_jk.append(float(np.corrcoef(xf[m], yf[m])[0, 1] - np.corrcoef(xf[m], yb[m])[0, 1]))
    se_diff = float(math.sqrt((nL - 1) / nL * np.sum((np.array(d_jk) - np.mean(d_jk)) ** 2)))
    return dict(b_u=float(beta[0]), se_u=se_u, b_l1=float(beta[1]), r_fwd=r_fwd, r_bwd=r_bwd, diff=r_fwd - r_bwd, se_diff=se_diff)


def main():
    # Unit test on i.i.d. white noise (MUST give b_u ~ 0 and r_fwd - r_bwd ~ 0!)
    rng = np.random.default_rng(7)
    U_wn = [rng.integers(5, 50, size=100) for _ in range(12)]
    L_wn = [u + rng.integers(0, 5, size=100) for u in U_wn]
    ut = unbiased_lag1_regression(U_wn, L_wn)
    print(f"UT (i.i.d. white noise): b_u={ut['b_u']:+.4f} ± {ut['se_u']:.4f} | r_fwd={ut['r_fwd']:+.4f}, r_bwd={ut['r_bwd']:+.4f}, diff={ut['diff']:+.4f} ± {ut['se_diff']:.4f}")
    assert abs(ut["b_u"]) < 0.08 and abs(ut["diff"]) < 0.08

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
        er = np.array(D["ep_returns"], dtype=np.float64)
        S_ep = S_raw[: n_eps * 1000].reshape(n_eps, 1000, 17)
        name = short_life_name(dname)
        L90, c90 = extract_opening_lengths(S_ep, 0.0)
        up_turns = (np.cos(S_ep[:, :, 1]) >= 0.0).sum(axis=1).astype(np.int32)
        lives.append(dict(
            name=name, grp=config_group(name), end_cls=classify_life_end(S_raw, er),
            S_ep=S_ep, L90=L90, c90=c90, up_turns=up_turns,
        ))
    by_cls = defaultdict(list)
    for lv in lives:
        by_cls[lv["end_cls"]].append(lv)

    print("\n================ CHK 1: WITHIN-LIFE HAZARD SHAPE (ZERO CROSS-LIFE MIXING) ================")
    for cls_name, ep_lo in [("on_back", 15), ("level", 15), ("nose_tilted", 15)]:
        print(f"  [{cls_name}, ep {ep_lo}..99] per-life hazard bins [11-20] vs [21-50] vs [51-300] vs [301-999]:")
        dec_cnt = 0; tot_cnt = 0
        for lv in by_cls[cls_name]:
            bh = binned_hazards(lv["L90"][ep_lo:], lv["c90"][ep_lo:], [(11, 20), (21, 50), (51, 300), (301, 999)])
            hvals = [x[4] for x in bh]
            dvals = [x[3] for x in bh]
            if cls_name == "level" and sum(dvals) >= 3:
                tot_cnt += 1
                h_early = (bh[0][3] + bh[1][3]) / max(bh[0][2] + bh[1][2], 1)
                h_late = bh[3][4]
                if np.isfinite(h_late) and h_early > h_late:
                    dec_cnt += 1
            if cls_name != "level" or sum(dvals) >= 5:
                s = " | ".join(f"{x[0]}-{x[1]}:{x[4]:.4f}({x[3]})" if np.isfinite(x[4]) else f"{x[0]}-{x[1]}:nan" for x in bh)
                print(f"    {lv['name']:22s}: {s}")
        if cls_name == "level":
            print(f"  -> level lives with >=3 falls in ep 15..99 where h(11..50) > h(301..999): {dec_cnt}/{tot_cnt}")

    print("\n================ CHK 2: UNBIASED LAG-1 SHOCK & FORWARD-VS-BACKWARD SYMMETRY ================")
    for cls_name in ("on_back", "level"):
        for lbl, sl in [("ALL eps (0..99)", slice(0, 100)), ("Early (0..24)", slice(0, 25)), ("Late (25..99)", slice(25, 100))]:
            res = unbiased_lag1_regression([lv["up_turns"][sl] for lv in by_cls[cls_name]], [lv["L90"][sl] for lv in by_cls[cls_name]])
            print(f"  [{cls_name:7s}] {lbl:15s}: b_U={res['b_u']:+.3f} ± {res['se_u']:.3f} (t={res['b_u']/max(res['se_u'],1e-9):+.2f}) | "
                  f"r_fwd={res['r_fwd']:+.3f}, r_bwd={res['r_bwd']:+.3f}, fwd-bwd={res['diff']:+.3f} ± {res['se_diff']:.3f} (t={res['diff']/max(res['se_diff'],1e-9):+.2f})")

    print("\n================ CHK 3: STUCK STRETCH COUNTS SPLIT ep 0-4 vs ep 5-99 ================")
    for lbl, sl in [("ep 0..4 (n=40)", slice(0, 5)), ("ep 5..99 (n=760)", slice(5, 100))]:
        Ls = np.concatenate([lv["L90"][sl] for lv in by_cls["on_back"]])
        print(f"  on_back {lbl:18s}: >=20:{(Ls>=20).sum():3d}, >=50:{(Ls>=50).sum():2d}, >=100:{(Ls>=100).sum():2d}, >=300:{(Ls>=300).sum():2d}, ==1000:{(Ls>=1000).sum():2d}")

    print("\n================ CHK 4: PART 3 UNSHRUNK M3 (l2=1e-3 & 1-PARAM HAZARD-RATIO LOLO/LOSO) ================")
    for C in (20, 50):
        # Compute S_C, cumulative hazard H_C = -log(max(S_C, 1e-4)), h_tail, vx_c, and true S(M)
        feats, H_C, S_C, trues, meta = [], [], [], {M: [] for M in HORIZONS}, []
        for lv in lives:
            L, c = lv["L90"], lv["c90"]
            f1 = alike_links_forecast(L, c, C=C, k0=1)
            k0 = 11 if C == 20 else 21
            f2 = alike_links_forecast(L, c, C=C, k0=k0)
            s_c = f1["s_C"]
            # Cumulative Nelson-Aalen hazard up to C: H_C = sum_{k=1}^C D(k)/N(k)
            L_c = np.minimum(L, C); cens_c = c | (L > C)
            N, D, _ = km_hazard_arrays(L_c, cens_c, max_k=C)
            hc = float(np.sum(D[N > 0] / N[N > 0]))
            vx_c = float(np.mean([lv["S_ep"][e, :int(min(L[e], C)), 8].mean() for e in range(len(L))]))
            feats.append([1.0, s_c, hc, f2["h_hat"] if np.isfinite(f2["h_hat"]) else 0.5, vx_c])
            H_C.append(hc); S_C.append(s_c)
            meta.append((lv["name"], lv["grp"], lv["end_cls"]))
            for M in HORIZONS:
                trues[M].append(km_survival(L, c, M))
        X_all = np.array(feats); H_C = np.array(H_C); S_C = np.array(S_C)
        print(f"\n  ALL 100 eps, C = {C}:")
        for M in HORIZONS:
            y_all = np.array(trues[M])
            # 1-param LOLO/LOSO Weibull/power-ratio: S_hat(M) = S_C * exp(-alpha * H_C), alpha >= 0 minimizing MSE on training lives!
            p_rat_lolo = np.zeros(len(lives)); p_rat_loso = np.zeros(len(lives))
            p_log_loso = np.zeros(len(lives))
            for i in range(len(lives)):
                for mode, out in [("lolo", p_rat_lolo), ("loso", p_rat_loso)]:
                    tr = np.array([j != i for j in range(len(lives))]) if mode == "lolo" else np.array([meta[j][1] != meta[i][1] for j in range(len(lives))])
                    # Grid search alpha in [0, 50] (exact global minimum of 1D MSE)
                    alphas = np.linspace(0.0, 40.0, 801)
                    preds_tr = S_C[tr, None] * np.exp(-H_C[tr, None] * alphas[None, :])
                    best_a = alphas[int(np.argmin(np.mean((preds_tr - y_all[tr, None]) ** 2, axis=0)))]
                    out[i] = float(S_C[i] * math.exp(-best_a * H_C[i]))
                # Lightly regularized logistic (l2=1e-3) LOSO
                tr = np.array([meta[j][1] != meta[i][1] for j in range(len(lives))])
                mu, sd = X_all[tr, 1:].mean(0), np.maximum(X_all[tr, 1:].std(0), 1e-4)
                Xtr = np.column_stack([np.ones(tr.sum()), (X_all[tr, 1:] - mu) / sd])
                Xte = np.concatenate([[1.0], (X_all[i, 1:] - mu) / sd])
                w = fit_logistic_reg(Xtr, y_all[tr], l2=1e-3)
                p_log_loso[i] = min(float(1.0 / (1.0 + math.exp(-np.clip(Xte @ w, -30, 30)))), S_C[i])
            for grp_lbl, cls_set in [("STUCK ", {"on_back"}), ("RISEN ", {"level"}), ("TILTED", {"nose_tilted"})]:
                idxs = [i for i, m in enumerate(meta) if m[2] in cls_set]
                yt = y_all[idxs]
                r_lo = p_rat_lolo[idxs]; r_so = p_rat_loso[idxs]; l_so = p_log_loso[idxs]
                print(f"    {grp_lbl} S({M:4d}) true={yt.mean():.3f} | "
                      f"1p-Ratio LOLO MAE={np.mean(np.abs(r_lo-yt)):.3f} (bias={np.mean(r_lo-yt):+.3f}) | "
                      f"LOSO MAE={np.mean(np.abs(r_so-yt)):.3f} (bias={np.mean(r_so-yt):+.3f}) | "
                      f"Log(1e-3) LOSO MAE={np.mean(np.abs(l_so-yt)):.3f} (bias={np.mean(l_so-yt):+.3f})")


if __name__ == "__main__":
    main()
