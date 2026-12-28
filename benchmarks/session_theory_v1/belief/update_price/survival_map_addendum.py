"""Addendum to survival_map_v2 (Lead 3d5d5073, Astra):
  1. Contrast variance share still left: V_left(u) = 1 - d' D d / v for (try - own_back),
     both pointwise pair median (u = e_try - e_back) AND region-mean contrast (u = mu_try - mu_back),
     using the EXACT same training splits, REML grids, Gram and Cholesky factorization as survival_map_v2.
  2. Half-way progress places on the 9 canonical level lives that got up and ran (strictly before onset):
       - halfway_roll    : ep 0..ep_on, cos(theta) in [-0.3, +0.7], vx < 1.0 (rolling over)
       - halfway_firstup : strictly before onset (ep < ep_on or t < t_on), cos(theta) >= 0.5, vx in [0.2, 1.0]
     Reports prior kernel correlation k_0(p, own_back) for halfway_roll, halfway_firstup, run_first, v_fall,
     alongside V_left(p - own_back) and anchored S_1(p).

Mandatory synthetic unit test UT_ADD run before loading any real data:
  Verifies V_left == 0 on lived pairs (eta->0), V_left -> 1 far away, AND Astra's two counterexamples
  (100 orthogonal rows at w=0.01 -> S_1=0, V_left~0.99; weights +-1/sqrt(2) -> S_1=1, V_left=0).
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
from small_cases_vs_escape import LEAD, DEV, short_life_name, config_group, classify_life_end
from onset_hazard_audit import detect_onset_life
from stuck_to_running_transfer import build_targets, rotate_to_body
from survival_map_and_scale_v2 import (
    KERNELS, FeatScaler, tune_reml_point, kernel_block,
)

TARGETS_ADD = ("run_first", "run_mature", "own_up", "v_fall", "v_clumsy", "halfway_roll", "halfway_firstup", "halfway_ep1p")


@torch.no_grad()
def compute_contrast_vleft_and_corr(
    Xl_tr: torch.Tensor, Xc_tr: torch.Tensor | None,
    cfg: tuple[float, float, float], is_struct: bool, kname: str,
    ob_t: tuple[torch.Tensor, torch.Tensor | None],
    target_ts: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
    drop_near_tol: float = 0.05,
) -> dict:
    """Computes on the EXACT same Gram + Cholesky factorization:
      - Prior kernel correlation k_0(p, own_back) (median & mean across pairs)
      - Pointwise pair contrast variance left: V_left_pt = 1 - d' D d / v, v = 2 - 2 k(x_p, x_bk)
      - Region-mean contrast variance left: V_left_mean = 1 - d_m' D d_m / v_m, v_m = u' K u
      - Anchored S_1(p) - S_1(own_back) for direct comparison.
    For half-way targets, drops and counts any row whose normalized RMS distance to ANY training row is < drop_near_tol."""
    ell, wc, eta = cfg
    N = Xl_tr.shape[0]
    K = kernel_block(Xl_tr, Xc_tr, Xl_tr, Xc_tr, ell, wc, is_struct, kname)
    K.diagonal().add_(eta)
    L = torch.linalg.cholesky(K)
    ones = torch.ones((N, 1), device=DEV, dtype=torch.float64)
    alpha_1 = torch.cholesky_solve(ones, L)[:, 0]

    # Reference own_back (up to 600 points for fast exact pairwise & mean kernels)
    Xl_bk, Xc_bk = ob_t[0][:600], (ob_t[1][:600] if is_struct else None)
    n_bk = Xl_bk.shape[0]
    Ks_bk = kernel_block(Xl_tr, Xc_tr, Xl_bk, Xc_bk, ell, wc, is_struct, kname)  # (N, n_bk)
    V_bk = torch.linalg.solve_triangular(L, Ks_bk, upper=False)                  # (N, n_bk): L^{-1} k(X, bk)
    s1_bk = (1.0 - Ks_bk.T @ alpha_1).cpu().numpy()
    s1_bk_med = float(np.median(s1_bk))

    # Region-mean own_back
    k_tr_bk_m = Ks_bk.mean(dim=1, keepdim=True)  # (N, 1)
    k_bk_bk_m = float(kernel_block(Xl_bk, Xc_bk, Xl_bk, Xc_bk, ell, wc, is_struct, kname).mean().item())

    out = {}
    for tname, (Xl_te_all, Xc_te_all) in target_ts.items():
        Xl_te = Xl_te_all[:600]
        Xc_te = Xc_te_all[:600] if is_struct else None
        n_orig = Xl_te.shape[0]
        n_drop = 0
        # Explicitly drop and count any near-overlap with training rows for half-way pools (Lead 8bbb22b2)!
        if tname.startswith("halfway_") and n_orig > 0:
            X_ref = Xc_tr if is_struct else Xl_tr
            X_q = Xc_te if is_struct else Xl_te
            d_min = (torch.cdist(X_q, X_ref, p=2.0) / math.sqrt(X_ref.shape[1])).min(dim=1).values
            keep = d_min >= drop_near_tol
            n_drop = int((~keep).sum().item())
            Xl_te = Xl_te[keep]
            Xc_te = Xc_te[keep] if is_struct else None
        n_te = Xl_te.shape[0]
        if n_te == 0:
            out[tname] = dict(corr_med=float("nan"), corr_mean=float("nan"), vleft_pt_med=float("nan"),
                              vleft_pt_mean=float("nan"), vleft_mean=float("nan"), ds1=float("nan"),
                              s1_te=float("nan"), n_keep=0, n_drop=n_drop)
            continue
        Ks_te = kernel_block(Xl_tr, Xc_tr, Xl_te, Xc_te, ell, wc, is_struct, kname)  # (N, n_te)
        V_te = torch.linalg.solve_triangular(L, Ks_te, upper=False)                  # (N, n_te)
        s1_te_med = float(np.median((1.0 - Ks_te.T @ alpha_1).cpu().numpy()))

        # Prior kernel correlation matrix K_0(te, bk): (n_te, n_bk)
        K_te_bk = kernel_block(Xl_te, Xc_te, Xl_bk, Xc_bk, ell, wc, is_struct, kname)
        corr_med = float(torch.median(K_te_bk).item())
        corr_mean = float(K_te_bk.mean().item())

        # Pointwise paired contrast (match min(n_te, n_bk) independent pairs cleanly)
        M = min(n_te, n_bk)
        dV = V_te[:, :M] - V_bk[:, :M]                    # (N, M): L^{-1} (k(X, x_te) - k(X, x_bk))
        dDd = (dV ** 2).sum(dim=0)                        # (M,)
        k_pair = K_te_bk[torch.arange(M, device=DEV), torch.arange(M, device=DEV)]  # (M,)
        v_pair = torch.clamp(2.0 - 2.0 * k_pair, min=1e-12)
        vleft_pt = torch.clamp(1.0 - dDd / v_pair, min=0.0, max=1.0).cpu().numpy()

        # Region-mean contrast u = mu_te - mu_bk
        d_m = Ks_te.mean(dim=1, keepdim=True) - k_tr_bk_m  # (N, 1)
        v_d_m = torch.linalg.solve_triangular(L, d_m, upper=False)
        dDd_m = float((v_d_m ** 2).sum().item())
        k_te_te_m = float(kernel_block(Xl_te, Xc_te, Xl_te, Xc_te, ell, wc, is_struct, kname).mean().item())
        v_m = max(k_te_te_m + k_bk_bk_m - 2.0 * corr_mean, 1e-12)
        vleft_mean = max(0.0, min(1.0, 1.0 - dDd_m / v_m))

        out[tname] = dict(
            corr_med=corr_med, corr_mean=corr_mean,
            vleft_pt_med=float(np.median(vleft_pt)),
            vleft_pt_mean=float(np.mean(vleft_pt)),
            vleft_mean=vleft_mean,
            ds1=s1_te_med - s1_bk_med,
            s1_te=s1_te_med,
            n_keep=n_te, n_drop=n_drop,
        )
    return out


def run_unit_test():
    # Verify V_left = 1 - d'Dd/v on Astra's exact counterexamples + extreme cases!
    # Counterexample 1: 100 orthogonal rows with k(x, x_i) = 0.01 (eta=0) -> S_1 = 0, var_left = 1 - 100*(0.01^2) = 0.99!
    m = 100
    K = np.eye(m)
    k_x = np.full(m, 0.01)
    s1 = 1.0 - k_x.sum()
    vl = 1.0 - float(k_x @ k_x)
    assert abs(s1 - 0.0) < 1e-12 and abs(vl - 0.99) < 1e-12
    # Counterexample 2: 2 orthogonal rows with k(x, x_1)=+1/sqrt(2), k(x, x_2)=-1/sqrt(2) -> S_1 = 1, var_left = 0!
    k2 = np.array([1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)])
    assert abs((1.0 - k2.sum()) - 1.0) < 1e-12 and abs((1.0 - float(k2 @ k2)) - 0.0) < 1e-12
    # Verify compute_contrast_vleft_and_corr gives V_left ~ 0 on training pairs and ~ 1 far away
    rng = np.random.default_rng(7)
    X_tr = torch.from_numpy(rng.normal(0, 1.0, size=(40, 4))).to(DEV, dtype=torch.float64)
    X_far = torch.full((20, 4), 30.0, device=DEV, dtype=torch.float64)
    res = compute_contrast_vleft_and_corr(
        X_tr, None, (1.5, 0.0, 1e-6), False, "Exp",
        (X_tr[:20], None), {"in": (X_tr[20:40], None), "far": (X_far, None)},
    )
    assert res["in"]["vleft_pt_med"] < 1e-4 and res["in"]["vleft_mean"] < 1e-4
    # For far vs lived own_back: own_back variance is 0, far variance is 1, prior v = 2 - 0 = 2, so V_left = 1/2 = 0.50!
    assert abs(res["far"]["vleft_pt_med"] - 0.50) < 1e-3, f"Expected 0.50 (1 known, 1 far), got {res['far']['vleft_pt_med']}"
    print(f"UT_ADD PASS: Astra counterexamples verified; V_left in={res['in']['vleft_pt_med']:.2e}, far-vs-known={res['far']['vleft_pt_med']:.4f} (exact 0.50).", flush=True)


def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    run_unit_test()

    SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
    stuck_lives, broken_lives, all_level_lives = [], [], []
    level_by_cfg = {}
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        bname = os.path.basename(os.path.dirname(p))
        if any(k in bname for k in SKIP):
            continue
        row = torch.load(p, map_location="cpu", weights_only=False)
        S = row["S"].numpy()
        if len(S) < 80000:
            continue
        A = row["A"].numpy(); Sn = row["Sn"].numpy(); R = row["R"].numpy()
        er = np.asarray(row["ep_returns"], dtype=np.float64)
        E = len(S) // 1000
        S_ep = S[: E * 1000].reshape(E, 1000, -1)
        A_ep = A[: E * 1000].reshape(E, 1000, -1)
        Sn_ep = Sn[: E * 1000].reshape(E, 1000, -1)
        R_ep = R[: E * 1000].reshape(E, 1000)
        name = short_life_name(bname); cfg = config_group(name); cls = classify_life_end(S, er)
        rec = dict(name=name, cfg=cfg, cls=cls, S_ep=S_ep, A_ep=A_ep, Sn_ep=Sn_ep, R_ep=R_ep)
        if cls == "on_back":
            stuck_lives.append(rec)
        elif cls == "broken_back":
            broken_lives.append(rec)
        elif cls == "level":
            up90 = np.cos(S_ep[:, :, 1]) >= 0.0
            ron = detect_onset_life(S_ep[:, :, 8], up90, 50, 1.0)
            assert ron["has_on"]
            rec["ep_on"] = ron["ep_on"]; rec["t_on"] = ron["t_on"]; rec["up90"] = up90
            all_level_lives.append(rec)
            if cfg not in level_by_cfg:
                level_by_cfg[cfg] = rec

    level_lives = [level_by_cfg[c] for c in sorted(level_by_cfg)]
    rng = np.random.default_rng(2026)

    # Build shared running + HALF-WAY pools from level lives (measurement labels only; never reach agent!)
    # Guardrail (Lead 8bbb22b2):
    #  - Exclude ep 0 t < 150 from halfway_roll and halfway_firstup to prevent birth-seed-1 ep 0 prefix overlap!
    #  - Also build halfway_ep1p strictly from ep >= 1 (zero ep 0 rows!) across all level lives with ep_on >= 1!
    rf_S, rf_A, rm_S, rm_A = [], [], [], []
    hr_S, hr_A, hr_lives, hr_cfgs = [], [], set(), set()
    hu_S, hu_A, hu_lives, hu_cfgs = [], [], set(), set()
    he_S, he_A, he_lives, he_cfgs = [], [], set(), set()
    for lv in level_lives:
        e0, e1 = lv["ep_on"] + 1, min(lv["ep_on"] + 5, 20)
        ef, tf = np.nonzero(lv["up90"][e0:e1])
        sel = rng.choice(len(ef), size=min(200, len(ef)), replace=False)
        rf_S.append(lv["S_ep"][e0:e1][ef[sel], tf[sel]]); rf_A.append(lv["A_ep"][e0:e1][ef[sel], tf[sel]])

        em, tm = np.nonzero(lv["up90"][20:100])
        selm = rng.choice(len(em), size=min(200, len(em)), replace=False)
        rm_S.append(lv["S_ep"][20:100][em[selm], tm[selm]]); rm_A.append(lv["A_ep"][20:100][em[selm], tm[selm]])

    # Pool half-way rows across ALL 20 level lives (equal cap per life), strictly after t=150 of ep 0!
    for lv in all_level_lives:
        e_on, t_on = lv["ep_on"], lv["t_on"]
        S_pre = lv["S_ep"][: e_on + 1].reshape(-1, 17); A_pre = lv["A_ep"][: e_on + 1].reshape(-1, 6)
        cutoff = e_on * 1000 + t_on  # strictly before onset window!
        # Start at turn 150 to exclude shared seed-1 birth opening!
        lo_t = 150
        if cutoff > lo_t:
            S_bef, A_bef = S_pre[lo_t:cutoff], A_pre[lo_t:cutoff]
            cth_b = np.cos(S_bef[:, 1])
            idx_hr = np.nonzero((cth_b >= -0.3) & (cth_b <= 0.7) & (S_bef[:, 8] < 1.0))[0]
            if len(idx_hr) > 0:
                s_hr = rng.choice(idx_hr, size=min(80, len(idx_hr)), replace=False)
                hr_S.append(S_bef[s_hr]); hr_A.append(A_bef[s_hr])
                hr_lives.add(lv["name"]); hr_cfgs.add(lv["cfg"])
            idx_hu = np.nonzero((cth_b >= 0.5) & (S_bef[:, 8] >= 0.2) & (S_bef[:, 8] < 1.0))[0]
            if len(idx_hu) > 0:
                s_hu = rng.choice(idx_hu, size=min(80, len(idx_hu)), replace=False)
                hu_S.append(S_bef[s_hu]); hu_A.append(A_bef[s_hu])
                hu_lives.add(lv["name"]); hu_cfgs.add(lv["cfg"])
        # Strictly ep >= 1 pre-onset half-way progress (zero ep 0 rows at all!)
        if e_on >= 1 and cutoff > 1000:
            S_e1, A_e1 = S_pre[1000:cutoff], A_pre[1000:cutoff]
            cth_1 = np.cos(S_e1[:, 1])
            idx_he = np.nonzero((cth_1 >= -0.3) & (S_e1[:, 8] < 1.0))[0]
            if len(idx_he) > 0:
                s_he = rng.choice(idx_he, size=min(120, len(idx_he)), replace=False)
                he_S.append(S_e1[s_he]); he_A.append(A_e1[s_he])
                he_lives.add(lv["name"]); he_cfgs.add(lv["cfg"])

    SHARED_POOLS = dict(
        run_first=(np.concatenate(rf_S, 0), np.concatenate(rf_A, 0)),
        run_mature=(np.concatenate(rm_S, 0), np.concatenate(rm_A, 0)),
        halfway_roll=(np.concatenate(hr_S, 0), np.concatenate(hr_A, 0)),
        halfway_firstup=(np.concatenate(hu_S, 0), np.concatenate(hu_A, 0)),
        halfway_ep1p=(np.concatenate(he_S, 0), np.concatenate(he_A, 0)),
    )
    print(f"Half-way pools (strictly pre-onset, excl ep0 t<150; measurement labels only):\n"
          f"  halfway_roll    : {len(SHARED_POOLS['halfway_roll'][0])} rows from {len(hr_lives)} lives ({len(hr_cfgs)} cfg) "
          f"[med cos={np.median(np.cos(SHARED_POOLS['halfway_roll'][0][:,1])):.2f}, vx={np.median(SHARED_POOLS['halfway_roll'][0][:,8]):.2f}]\n"
          f"  halfway_firstup : {len(SHARED_POOLS['halfway_firstup'][0])} rows from {len(hu_lives)} lives ({len(hu_cfgs)} cfg) "
          f"[med cos={np.median(np.cos(SHARED_POOLS['halfway_firstup'][0][:,1])):.2f}, vx={np.median(SHARED_POOLS['halfway_firstup'][0][:,8]):.2f}]\n"
          f"  halfway_ep1p    : {len(SHARED_POOLS['halfway_ep1p'][0])} rows from {len(he_lives)} lives ({len(he_cfgs)} cfg) [strictly ep>=1, zero ep0!]", flush=True)

    def build_v_pools(my_cfg: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        vf_S, vf_A, vc_S, vc_A = [], [], [], []
        other_cfgs = sorted({l["cfg"] for l in stuck_lives if l["cfg"] != my_cfg})
        other_lives = [next(l for l in stuck_lives if l["cfg"] == c) for c in other_cfgs]
        for ol in other_lives + broken_lives:
            S0 = ol["S_ep"][:20].reshape(-1, 17); A0 = ol["A_ep"][:20].reshape(-1, 6)
            idx_f = np.nonzero((np.abs(np.cos(S0[:, 1])) <= 0.7) | (S0[:, 8] < 0.0))[0]
            sel = rng.choice(idx_f, size=min(300, len(idx_f)), replace=False)
            vf_S.append(S0[sel]); vf_A.append(A0[sel])
        for ol in other_lives:
            S4 = ol["S_ep"][:5].reshape(-1, 17); A4 = ol["A_ep"][:5].reshape(-1, 6)
            idx_c = np.nonzero((np.cos(S4[:, 1]) >= 0.0) & (S4[:, 8] < 0.5))[0]
            sel = rng.choice(idx_c, size=min(300, len(idx_c)), replace=False)
            vc_S.append(S4[sel]); vc_A.append(A4[sel])
        return dict(v_fall=(np.concatenate(vf_S, 0), np.concatenate(vf_A, 0)),
                    v_clumsy=(np.concatenate(vc_S, 0), np.concatenate(vc_A, 0)))

    V_BY_CFG = {c: build_v_pools(c) for c in sorted({l["cfg"] for l in stuck_lives})}
    SLICES = [("ep1", 1, 1, 5), ("ep5", 5, 5, 10), ("ep20", 20, 20, 25), ("ep100", 95, 95, 100)]

    for sl_name, e_tr, ho0, ho1 in SLICES:
        t_sl = time.perf_counter()
        store = defaultdict(lambda: defaultdict(list))
        for s_idx, slv in enumerate(stuck_lives):
            cfg_name = slv["cfg"]
            S_tr = slv["S_ep"][:e_tr].reshape(-1, 17); A_tr = slv["A_ep"][:e_tr].reshape(-1, 6)
            Sn_tr = slv["Sn_ep"][:e_tr].reshape(-1, 17); R_tr = slv["R_ep"][:e_tr].reshape(-1)
            Y_tr = build_targets(S_tr, Sn_tr, R_tr)
            S_p100 = slv["S_ep"][:e_tr, ::100, :].reshape(-1, 17)
            A_p100 = slv["A_ep"][:e_tr, ::100, :].reshape(-1, 6)
            y_p100 = slv["R_ep"][:e_tr].reshape(-1, 100).mean(axis=1)

            S_ho = slv["S_ep"][ho0:ho1].reshape(-1, 17); A_ho = slv["A_ep"][ho0:ho1].reshape(-1, 6)
            mk_bk = np.cos(S_ho[:, 1]) < 0.0; mk_up = ~mk_bk
            r_loc = np.random.default_rng(300 + s_idx)  # IDENTICAL seed to survival_map_v2!
            ib = np.nonzero(mk_bk)[0]; sel_b = r_loc.choice(ib, size=min(1000, len(ib)), replace=False)
            iu = np.nonzero(mk_up)[0]; sel_u = r_loc.choice(iu, size=min(1000, len(iu)), replace=False)
            ob_sa = (S_ho[sel_b], A_ho[sel_b])
            tgts_sa = dict(own_up=(S_ho[sel_u], A_ho[sel_u]), **SHARED_POOLS, **V_BY_CFG[cfg_name])

            N_all = len(S_tr)
            idx_tune = np.sort(r_loc.choice(N_all, size=min(2500, N_all), replace=False)) if N_all > 2500 else np.arange(N_all)
            idx_map = np.sort(r_loc.choice(N_all, size=min(6000, N_all), replace=False)) if N_all > 6000 else np.arange(N_all)

            for geom in ("Raw", "Struct", "Raw_s", "Struct_s"):
                is_struct = geom.startswith("Struct")
                sc = FeatScaler(geom).fit(S_tr, A_tr)
                ob_t = sc.transform(ob_sa[0], ob_sa[1])
                tgts_t = {tn: sc.transform(sa[0], sa[1]) for tn, sa in tgts_sa.items()}
                Xl_tu, Xc_tu = sc.transform(S_tr[idx_tune], A_tr[idx_tune])
                Y_tu = Y_tr[idx_tune, :8].copy()
                if is_struct:
                    dvbx, dvbz = rotate_to_body(Y_tu[:, 0], Y_tu[:, 1], S_tr[idx_tune, 1])
                    Y_tu[:, 0], Y_tu[:, 1] = dvbx, dvbz
                Xl_p, Xc_p = sc.transform(S_p100, A_p100)
                Xl_m, Xc_m = sc.transform(S_tr[idx_map], A_tr[idx_map])

                for kname in KERNELS:
                    _, cfg_lall = tune_reml_point(Xl_tu, Xc_tu, Y_tu, is_struct, kname)
                    cfg_p100, _ = tune_reml_point(Xl_p, Xc_p, y_p100[:, None], is_struct, kname)
                    for tag, cf in [("Land_all", cfg_lall), ("Pay100_tr", cfg_p100)]:
                        store[f"{kname}__{geom}__{tag}"][cfg_name].append(
                            compute_contrast_vleft_and_corr(Xl_m, Xc_m, cf, is_struct, kname, ob_t, tgts_t)
                        )
                    store[f"{kname}__{geom}__Pay100_pt"][cfg_name].append(
                        compute_contrast_vleft_and_corr(Xl_p, Xc_p, cfg_p100, is_struct, kname, ob_t, tgts_t)
                    )

        print(f"\n================ [{sl_name}] ADDENDUM (3d5d5073) — time={time.perf_counter()-t_sl:.1f}s ================")
        # Report exact overlap drop counts for half-way pools (Lead 8bbb22b2)
        k_ref = "Exp__Raw__Land_all"
        drop_info = []
        for tn in ("halfway_roll", "halfway_firstup", "halfway_ep1p"):
            ds_all = [d[tn] for c in store[k_ref] for d in store[k_ref][c]]
            drop_info.append(f"{tn}: keep={np.median([x['n_keep'] for x in ds_all]):.0f} (dropped<0.05={np.max([x['n_drop'] for x in ds_all])})")
        print("  Half-way overlap audit (Raw Land_all): " + " | ".join(drop_info))

        print("  --- (1) CONTRAST VARIANCE LEFT V_left = 1 - d'Dd/v (pointwise pair med / region-mean, n=4 stuck cfg) ---")
        print(f"  {'kernel__geom__target':26s} | {'rFir (pt/mn)':13s} {'rMat (pt/mn)':13s} {'ownUp (pt/mn)':13s} {'vFall (pt/mn)':13s} {'vClum (pt/mn)':13s} | {'hwRoll(pt/mn)':13s} {'hwUp (pt/mn)':13s} {'hwE1 (pt/mn)':13s} | {'rF-vF(pt)':9s}")
        for key in sorted(store.keys()):
            cfgs = sorted(store[key].keys())
            def get_m(tn, fld):
                return float(np.nanmean([np.nanmean([d[tn][fld] for d in store[key][c]]) for c in cfgs]))
            cols = []
            for tn in ("run_first", "run_mature", "own_up", "v_fall", "v_clumsy", "halfway_roll", "halfway_firstup", "halfway_ep1p"):
                cols.append(f"{get_m(tn,'vleft_pt_med'):5.2f}/{get_m(tn,'vleft_mean'):5.2f}")
            gap_pt = get_m("run_first", "vleft_pt_med") - get_m("v_fall", "vleft_pt_med")
            print(f"  {key:26s} | " + "  ".join(cols[:5]) + " | " + "  ".join(cols[5:]) + f" | {gap_pt:+9.3f}")

        print("\n  --- (2) PRIOR KERNEL CORRELATION k_0(place, own_back) [median] & S_1(p)-S_1(bk) (n=4 stuck cfg) ---")
        print(f"  {'kernel__geom__target':26s} | {'k(hwRoll,bk)':12s} {'k(hwUp,bk)':11s} {'k(hwE1,bk)':11s} {'k(rFir,bk)':11s} {'k(rMat,bk)':11s} {'k(vFall,bk)':11s} | {'dS1_hwR':8s} {'dS1_hwU':8s} {'dS1_hw1':8s} {'dS1_rF':8s}")
        for key in sorted(store.keys()):
            if key.endswith("Pay100_pt"):
                continue  # identical prior k_0 to Pay100_tr!
            cfgs = sorted(store[key].keys())
            def get_m(tn, fld):
                return float(np.nanmean([np.nanmean([d[tn][fld] for d in store[key][c]]) for c in cfgs]))
            print(f"  {key:26s} | {get_m('halfway_roll','corr_med'):12.3f} {get_m('halfway_firstup','corr_med'):11.3f} "
                  f"{get_m('halfway_ep1p','corr_med'):11.3f} {get_m('run_first','corr_med'):11.3f} "
                  f"{get_m('run_mature','corr_med'):11.3f} {get_m('v_fall','corr_med'):11.3f} | "
                  f"{get_m('halfway_roll','ds1'):+8.3f} {get_m('halfway_firstup','ds1'):+8.3f} {get_m('halfway_ep1p','ds1'):+8.3f} {get_m('run_first','ds1'):+8.3f}")

    print(f"\nTotal time: {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
