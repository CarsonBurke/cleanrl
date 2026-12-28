"""Surgical ablation of within_life_memory_forecast.py (Lead 769f07da).

Tests two critical hypotheses behind the C=40/60 c_mem win (+0.24..+0.40 on L_1ep/L_10ep)
and the massive b_age blowup (-1000..):
  1. Was b_age's blowup caused by LINEAR t_lived extrapolating wildly? Compare against bounded
     age baselines b_log (place + log(1+e) only) and b_inv (place + 1/(1+e/10)).
  2. Which memory features drive c_mem's C=40/60 gain:
     - c_dens: density only [log(1+N_near), d_NN_all, recency] (possible log(e) proxy!)
     - c_move: rule movement only [rule_move_rms, act_spread_loc]
     - c_err_abs: unsigned forecast error only [err_abs_loc, y100_sd_loc]
     - c_err_sgn: signed forecast error only [err_signed_loc] (possible b_100 mean-reversion!)
     - c_no_sgn: all memory EXCEPT err_signed_loc
     - blog_c_nosgn: b_log + c_no_sgn (true incremental gain of memory over bounded age!)
  Also reports weight signs / correlations on test rows and tests well->little transfer with b_log.
"""
import glob
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, short_life_name, config_group, classify_life_end
from within_life_memory_forecast import (
    D_NEAR, build_life_causal_table, fit_predict_causal_ridge, cluster_stats,
)


def eval_ablation(tbl: dict, cut: int, tgt_name: str, harder: bool = False):
    E, M, _ = tbl["S_q"].shape
    y_mat = tbl["targets"][tgt_name]
    if tgt_name == "T_100":
        e_tr_max = cut - 1
    elif tgt_name in ("T_1ep", "L_1ep"):
        e_tr_max = cut - 2
    else:
        e_tr_max = cut - 11
    if e_tr_max < 1:
        return None

    valid = np.isfinite(y_mat)
    if tgt_name in ("T_100", "L_1ep", "L_10ep"):
        valid &= np.isfinite(tbl["b100_d"]) & (tbl["b100_d"] <= D_NEAR)
    if tgt_name == "L_1ep":
        valid &= np.isfinite(tbl["fut_1ep_d"]) & (tbl["fut_1ep_d"] <= D_NEAR)
    if tgt_name == "L_10ep":
        valid &= np.isfinite(tbl["fut_10ep_d"]) & (tbl["fut_10ep_d"] <= D_NEAR)

    ep_idx = np.broadcast_to(np.arange(E)[:, None], (E, M))
    m_tr = valid & (ep_idx >= 1) & (ep_idx <= e_tr_max)
    m_te = valid & (ep_idx >= cut) & (ep_idx <= 89)

    if harder:
        n_mat = tbl["mem_feats"][:, :, 0]
        m_tr_new = np.zeros_like(m_tr); m_te_new = np.zeros_like(m_te)
        for e in range(1, e_tr_max + 1):
            ok = m_tr[e]
            if ok.sum() >= 8:
                m_tr_new[e] = ok & (n_mat[e] >= float(np.median(n_mat[e, ok])))
        for e in range(cut, 90):
            ok = m_te[e]
            if ok.sum() >= 8:
                m_te_new[e] = ok & (n_mat[e] <= float(np.quantile(n_mat[e, ok], 0.25)))
        m_tr, m_te = m_tr_new, m_te_new

    if m_tr.sum() < 30 or m_te.sum() < 20:
        return None

    S_tr, S_te = tbl["S_q"][m_tr], tbl["S_q"][m_te]
    log_e_tr = tbl["age_feats"][:, :, 1:2][m_tr]
    log_e_te = tbl["age_feats"][:, :, 1:2][m_te]
    inv_e_tr = 1.0 / (1.0 + (ep_idx[m_tr, None].astype(np.float32)) / 10.0)
    inv_e_te = 1.0 / (1.0 + (ep_idx[m_te, None].astype(np.float32)) / 10.0)
    M_tr, M_te = tbl["mem_feats"][m_tr], tbl["mem_feats"][m_te]
    y_tr, y_te = y_mat[m_tr].astype(np.float64), y_mat[m_te].astype(np.float64)
    ep_tr = ep_idx[m_tr]

    mse0 = float(np.mean(y_te ** 2))
    if mse0 < 1e-10:
        return None

    # Correlations on test set (diagnostic!)
    r_esgn_y = float(np.corrcoef(M_te[:, 5], y_te)[0, 1]) if np.std(M_te[:, 5]) > 1e-8 else 0.0
    r_nnear_loge = float(np.corrcoef(M_te[:, 0], log_e_te[:, 0])[0, 1]) if np.std(M_te[:, 0]) > 1e-8 else 0.0
    r_move_y = float(np.corrcoef(M_te[:, 3], y_te)[0, 1]) if np.std(M_te[:, 3]) > 1e-8 else 0.0
    r_eabs_y = float(np.corrcoef(M_te[:, 6], y_te)[0, 1]) if np.std(M_te[:, 6]) > 1e-8 else 0.0

    # Test with linear ridge (exact same behavior as RFF in 49544, 5x faster, plus RFF on key ones)
    nosgn_idx = [0, 1, 2, 3, 4, 6, 7]
    feat_sets = {
        "a_place":    (S_tr, S_te),
        "b_log":      (np.hstack([S_tr, log_e_tr]), np.hstack([S_te, log_e_te])),
        "b_inv":      (np.hstack([S_tr, inv_e_tr]), np.hstack([S_te, inv_e_te])),
        "c_dens":     (np.hstack([S_tr, M_tr[:, :3]]), np.hstack([S_te, M_te[:, :3]])),
        "c_move":     (np.hstack([S_tr, M_tr[:, 3:5]]), np.hstack([S_te, M_te[:, 3:5]])),
        "c_err_abs":  (np.hstack([S_tr, M_tr[:, 6:8]]), np.hstack([S_te, M_te[:, 6:8]])),
        "c_err_sgn":  (np.hstack([S_tr, M_tr[:, 5:6]]), np.hstack([S_te, M_te[:, 5:6]])),
        "c_no_sgn":   (np.hstack([S_tr, M_tr[:, nosgn_idx]]), np.hstack([S_te, M_te[:, nosgn_idx]])),
        "c_full":     (np.hstack([S_tr, M_tr]), np.hstack([S_te, M_te])),
        "binv_cnosgn":(np.hstack([S_tr, inv_e_tr, M_tr[:, nosgn_idx]]), np.hstack([S_te, inv_e_te, M_te[:, nosgn_idx]])),
        "binv_cfull": (np.hstack([S_tr, inv_e_tr, M_tr]), np.hstack([S_te, inv_e_te, M_te])),
    }
    r2 = {}
    for k, (Xtr, Xte) in feat_sets.items():
        pred = fit_predict_causal_ridge(Xtr, y_tr, ep_tr, Xte, use_rff=True, seed=cut)
        r2[k] = 1.0 - float(np.mean((pred - y_te) ** 2)) / mse0
    # Also pure 2-param bounded age intercept+1/(1+e/10) (ZERO place features!)
    p_inv_only = fit_predict_causal_ridge(inv_e_tr, y_tr, ep_tr, inv_e_te, use_rff=False, seed=cut)
    r2["inv_age_only"] = 1.0 - float(np.mean((p_inv_only - y_te) ** 2)) / mse0
    return dict(r2=r2, r_esgn_y=r_esgn_y, r_nnear_loge=r_nnear_loge, r_move_y=r_move_y, r_eabs_y=r_eabs_y)


def main():
    t0 = time.time()
    configure_runtime()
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
        S_ep = S_raw[: n_eps * 1000].reshape(n_eps, 1000, 17)
        A_ep = D["A"].numpy()[: n_eps * 1000].reshape(n_eps, 1000, 6)
        R_ep = D["R"].numpy()[: n_eps * 1000].reshape(n_eps, 1000)
        er = np.array(D["ep_returns"], dtype=np.float64)
        name = short_life_name(dname)
        tbl = build_life_causal_table(S_ep, A_ep, R_ep, er)
        lives.append(dict(name=name, grp=config_group(name), end_cls=classify_life_end(S_raw, er), tbl=tbl))
    print(f"Tables built in {time.time()-t0:.1f}s\n")

    GROUPS = [("RISEN", "level"), ("BACK ", "on_back"), ("NOSE ", "nose_tilted")]
    KEYS = ("inv_age_only", "a_place", "b_log", "b_inv", "c_dens", "c_move", "c_err_abs", "c_err_sgn", "c_no_sgn", "c_full", "binv_cnosgn", "binv_cfull")

    for mode_lbl, harder, cuts, tgts in [
        ("MAIN ABLATION (all test e in C..89, RFF+Lin)", False, [20, 40, 60], ["T_100", "L_1ep", "L_10ep", "T_10ep"]),
        ("HARDER CARRY-OVER ABLATION (well>=p50 -> little<=p25, RFF+Lin)", True, [20, 40], ["T_100", "L_10ep"]),
    ]:
        print(f"================ {mode_lbl} ================")
        for tgt in tgts:
            print(f"\n--- {tgt} ---")
            for cut in cuts:
                for glbl, gcls in GROUPS:
                    sub = [lv for lv in lives if lv["end_cls"] == gcls]
                    res, grps = [], []
                    for lv in sub:
                        r = eval_ablation(lv["tbl"], cut, tgt, harder=harder)
                        if r is not None:
                            res.append(r); grps.append(lv["grp"])
                    if not res:
                        continue
                    print(f"  C={cut:2d} {glbl} (n={len(res):2d}) | corr_te: (err_sgn,y)={np.mean([x['r_esgn_y'] for x in res]):+.3f}, "
                          f"(N_near,log_e)={np.mean([x['r_nnear_loge'] for x in res]):+.3f}, "
                          f"(move,y)={np.mean([x['r_move_y'] for x in res]):+.3f}, (err_abs,y)={np.mean([x['r_eabs_y'] for x in res]):+.3f}")
                    row1 = [f"{k}:{cluster_stats([x['r2'][k] for x in res], grps)[0]:+.3f}" for k in KEYS[:6]]
                    row2 = [f"{k}:{cluster_stats([x['r2'][k] for x in res], grps)[0]:+.3f}" for k in KEYS[6:]]
                    print("    " + " | ".join(row1))
                    print("    " + " | ".join(row2))
                    # Key paired contrasts with setting-clustered SE & MDE2.8
                    d_nosgn = cluster_stats([x["r2"]["binv_cnosgn"] - x["r2"]["b_inv"] for x in res], grps)
                    d_full  = cluster_stats([x["r2"]["binv_cfull"]  - x["r2"]["b_inv"] for x in res], grps)
                    d_c_bi  = cluster_stats([x["r2"]["c_full"]      - x["r2"]["b_inv"] for x in res], grps)
                    d_bi_0  = cluster_stats([x["r2"]["b_inv"] for x in res], grps)
                    print(f"    b_inv vs 0: {d_bi_0[0]:+.3f}±{d_bi_0[1]:.3f} (MDE={d_bi_0[2]:.3f}) | "
                          f"c_full - b_inv: {d_c_bi[0]:+.3f}±{d_c_bi[1]:.3f} (MDE={d_c_bi[2]:.3f}) | "
                          f"(b_inv+c_no_sgn) - b_inv: {d_nosgn[0]:+.3f}±{d_nosgn[1]:.3f} (MDE={d_nosgn[2]:.3f}) | "
                          f"(b_inv+c_full) - b_inv: {d_full[0]:+.3f}±{d_full[1]:.3f}")
    print(f"\nDONE in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
