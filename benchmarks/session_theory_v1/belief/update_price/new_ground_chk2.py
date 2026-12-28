"""Complete red-team & simulated-null verification for new_ground_onset_audit (Lead 5fba8d83 + f9b962a1):
  1. Lead's exact simulated constant-hazard null (B=4000 MC draws per clock) for Z_Lap, D_KS, G^2,
     under BOTH censoring rules for onset lives:
       (a) cens_med: onset lives censored at median of censored lives' full-life clocks;
       (b) cens_inf: onset lives uncensored (very large), censored lives at their own full-life clock.
     Uses discrete geometric draws for integer clocks (U_pre, C_r) and continuous exponential for continuous clocks.
  2. Matched-shift log-turns null L_c = log(1 + U_pre / c) (c = 1..5000) & U^0.70 vs I_birth(0.01, 0.1, 1, 10)
     — checks whether I_birth beats a matched-shift pure function of turns U alone!
  3. Matched-U check (U = 100..2000) and pure-log(1+U/c) diminishing-returns check for stuck ep 5..99 dI_birth.
  4. Equal-turn pre-onset LOSO check at ep 0 t = 0..69 (n=33, U=70) AND t = 0..99 (strictly pre-O_50_1.0/O_20_1.5).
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
from cleanrl.one_life_neural_v5_lives import WorthNet
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, DEV, short_life_name, config_group, classify_life_end
from onset_hazard_audit import detect_onset_life
from new_ground_onset_audit import (
    exact_coverage_indicators,
    exact_logdet_increments_f64,
    evaluate_clock_flatness,
    loso_concordance,
)


def fast_ttt_stats(X: np.ndarray, ev: np.ndarray) -> tuple[float, float, float]:
    """Fast (Z_Lap, D_KS, G2) identical to evaluate_clock_flatness for MC null simulation."""
    n_on = int(ev.sum())
    E_tot = float(X.sum())
    if n_on < 2 or E_tot <= 0:
        return float("nan"), float("nan"), float("nan")
    ev_X = np.sort(X[ev])
    # Vectorized E(x) = sum_i min(X_i, x) via sorted X!
    Xs = np.sort(X)
    cs = np.concatenate([[0.0], np.cumsum(Xs)])
    idx = np.searchsorted(Xs, ev_X, side="right")  # count of Xs <= x
    E_at_ev = cs[idx] + (len(Xs) - idx) * ev_X
    u = np.clip(E_at_ev / E_tot, 0.0, 1.0)
    u_bar = float(u.mean())
    Z_Lap = (u_bar - 0.5) * math.sqrt(12.0 * n_on)
    # Exact two-sided KS against Uniform(0,1)
    j = np.arange(1, n_on + 1, dtype=np.float64)
    D_KS = float(max(np.max(j / n_on - u), np.max(u - (j - 1.0) / n_on)))
    # 4 equal-exposure quartile counts
    q0 = int(np.sum(u < 0.25))
    q1 = int(np.sum((u >= 0.25) & (u < 0.50)))
    q2 = int(np.sum((u >= 0.50) & (u < 0.75)))
    q3 = n_on - q0 - q1 - q2
    exp_q = n_on / 4.0
    G2 = 2.0 * sum(c * math.log(c / exp_q) for c in (q0, q1, q2, q3) if c > 0)
    return Z_Lap, D_KS, G2


def sim_const_hazard_null(X_obs: np.ndarray, ev_obs: np.ndarray, discrete: bool, mode: str, B: int = 4000, seed: int = 2026) -> dict:
    """
    Simulate B replicates under constant hazard rate = d_obs / E_tot_obs.
      mode == 'med': censored lives keep own X_obs; onset lives get censoring clock = median(X_obs[~ev_obs]).
      mode == 'inf': censored lives keep own X_obs; onset lives get censoring clock = 1e12 (uncensored).
    Returns simulated null mean(Z_Lap), p_sim(Z_Lap two-sided around null mean AND raw |Z|>=|Z_obs|), p_sim(D_KS), p_sim(G2).
    """
    rng = np.random.default_rng(seed)
    n = len(X_obs)
    d_obs = int(ev_obs.sum())
    E_tot = float(X_obs.sum())
    rate = d_obs / E_tot
    z_obs, ks_obs, g2_obs = fast_ttt_stats(X_obs, ev_obs)

    cens_vals = X_obs[~ev_obs]
    med_c = float(np.median(cens_vals)) if len(cens_vals) > 0 else float(np.max(X_obs))
    C = X_obs.copy()
    if mode == "med":
        C[ev_obs] = med_c
    elif mode == "inf":
        C[ev_obs] = 1e12
    else:
        raise ValueError(mode)

    zs, kss, g2s, ns = [], [], [], []
    p_geom = min(max(rate, 1e-12), 1.0 - 1e-12)
    for _ in range(B):
        if discrete:
            # Geometric(p) on 1,2,... shifted by -1 for pre-onset count (or 1..: pre-onset turns >= 0)
            T = rng.geometric(p_geom, size=n).astype(np.float64) - 1.0
            ev_s = T < C
            X_s = np.where(ev_s, T, C)
        else:
            T = rng.exponential(scale=1.0 / rate, size=n)
            ev_s = T <= C
            X_s = np.where(ev_s, T, C)
        if int(ev_s.sum()) < 5 or float(X_s.sum()) <= 0:
            continue
        z, ks, g2 = fast_ttt_stats(X_s, ev_s)
        zs.append(z); kss.append(ks); g2s.append(g2); ns.append(int(ev_s.sum()))
    zs, kss, g2s = np.array(zs), np.array(kss), np.array(g2s)
    z_mean = float(zs.mean())
    # Exact two-sided p-value for Z_Lap centered at simulated null mean, AND raw |Z| >= |z_obs|
    p_z = float((1 + np.sum(np.abs(zs - z_mean) >= abs(z_obs - z_mean))) / (len(zs) + 1))
    p_z_raw = float((1 + np.sum(np.abs(zs) >= abs(z_obs))) / (len(zs) + 1))
    p_ks = float((1 + np.sum(kss >= ks_obs)) / (len(kss) + 1))
    p_g2 = float((1 + np.sum(g2s >= g2_obs)) / (len(g2s) + 1))
    return dict(z_obs=z_obs, ks_obs=ks_obs, g2_obs=g2_obs, z_null_mean=z_mean,
                n_sim_mean=float(np.mean(ns)), p_z=p_z, p_z_raw=p_z_raw, p_ks=p_ks, p_g2=p_g2)


def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)

    # Quick sanity check that fast_ttt_stats matches evaluate_clock_flatness to <1e-12
    rng_t = np.random.default_rng(0)
    xt = rng_t.exponential(10.0, size=33); evt = xt < 15.0; xt = np.minimum(xt, 15.0)
    ref = evaluate_clock_flatness(xt, evt)
    zf, ksf, g2f = fast_ttt_stats(xt, evt)
    assert abs(zf - ref["Z_Lap"]) < 1e-12 and abs(ksf - ref["D_KS"]) < 1e-12 and abs(g2f - ref["G2"]) < 1e-12
    print("SANITY PASS: fast_ttt_stats matches evaluate_clock_flatness to <1e-12", flush=True)

    paths = sorted(p for p in glob.glob(os.path.join(LEAD, "*", "life_rows.pt")) if "handover" not in p)
    lives = []
    for p in paths:
        d = os.path.dirname(p)
        bname = os.path.basename(d)
        if any(tok in bname for tok in ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")):
            continue
        row = torch.load(p, map_location="cpu", weights_only=False)
        S = row["S"].numpy()
        if len(S) < 80000:
            continue
        A = row["A"].numpy()
        er = np.asarray(row["ep_returns"], dtype=np.float64)
        E = len(S) // 1000
        S_ep = S[: E * 1000].reshape(E, 1000, -1)
        A_ep = A[: E * 1000].reshape(E, 1000, -1)
        up90 = np.cos(S_ep[:, :, 1]) >= 0.0
        vx_ep = S_ep[:, :, 8]
        name = short_life_name(bname)
        lives.append(dict(
            name=name, cfg=config_group(name), cls=classify_life_end(S, er),
            E=E, S_ep=S_ep, A_ep=A_ep, vx_ep=vx_ep, up90=up90,
        ))

    S_pre70 = np.concatenate([lv["S_ep"][0, :70, :] for lv in lives], axis=0)
    A_pre70 = np.concatenate([lv["A_ep"][0, :70, :] for lv in lives], axis=0)
    up_pre70 = np.cos(S_pre70[:, 1]) >= 0.0
    sig_s = np.maximum(S_pre70[up_pre70].std(axis=0), 0.05).astype(np.float32)
    mu_s = S_pre70[up_pre70].mean(axis=0).astype(np.float32)
    sig_a = np.maximum(A_pre70[up_pre70].std(axis=0), 0.05).astype(np.float32)
    mu_a = A_pre70[up_pre70].mean(axis=0).astype(np.float32)

    torch.manual_seed(1)
    birth_trunk = WorthNet(17, 6, 256).to(DEV).eval().net[:-1]

    DEFS = [("O_50_1.0", 50, 1.0), ("O_20_1.5", 20, 1.5), ("O_20_1.0", 20, 1.0)]
    on_info = {dname: [] for dname, _, _ in DEFS}
    for lv in lives:
        for dname, w, thr in DEFS:
            rec = detect_onset_life(lv["vx_ep"], lv["up90"], w, thr)
            if rec["has_on"]:
                t_start = rec["t_on"] - w + 1
                ep_on = rec["ep_on"]
                u_pre = int(lv["up90"][:ep_on].sum() + lv["up90"][ep_on, :t_start].sum())
            else:
                ep_on, t_start = -1, -1
                u_pre = int(lv["up90"].sum())
            on_info[dname].append(dict(
                has_on=rec["has_on"], ep_on=ep_on, u_pre=u_pre,
                m_pre_frac=(ep_on + t_start / 1000.0 if rec["has_on"] else float(lv["E"])),
            ))

    seq_ib, seq_ir, seq_cov = [], [], []
    for i, lv in enumerate(lives):
        max_ep = lv["E"] if lv["cls"] == "on_back" else min(lv["E"], max(5, max((on_info[d][i]["ep_on"] for d, _, _ in DEFS if on_info[d][i]["has_on"]), default=0) + 1))
        up_sub = lv["up90"][:max_ep]
        ep_ids, t_ids = np.nonzero(up_sub)
        S_u, A_u = lv["S_ep"][ep_ids, t_ids], lv["A_ep"][ep_ids, t_ids]
        sn = np.clip((S_u - mu_s) / sig_s, -10.0, 10.0)
        Z = np.concatenate([(S_u - mu_s) / sig_s, (A_u - mu_a) / sig_a], axis=1)
        Phi_raw = np.concatenate([Z, np.ones((len(Z), 1), dtype=np.float32)], axis=1)
        with torch.no_grad():
            h = (birth_trunk(torch.from_numpy(np.concatenate([sn, A_u], 1).astype(np.float32)).to(DEV)) / math.sqrt(256.0)).cpu().numpy()
        seq_ib.append({lam: np.concatenate([[0.0], np.cumsum(exact_logdet_increments_f64(h, lam))]) for lam in (0.01, 0.1, 1.0, 10.0)})
        seq_ir.append({lam: np.concatenate([[0.0], np.cumsum(exact_logdet_increments_f64(Phi_raw, lam))]) for lam in (1.0, 10.0)})
        cov_d = exact_coverage_indicators(Z, (0.35, 0.70, 1.20))
        seq_cov.append({r: np.concatenate([[0.0], np.cumsum(cov_d[r])]) for r in (0.35, 0.70, 1.20)})

    # =========================================================================
    # CHK1: EXACT SIMULATED CONSTANT-HAZARD NULL (B=4000, cens_med & cens_inf) + MATCHED-SHIFT LOG NULLS
    # =========================================================================
    print("\n================ CHK1: SIMULATED CONSTANT-HAZARD NULL (B=4000) + MATCHED-SHIFT LOG NULLS ================")
    for dname in ["O_50_1.0", "O_20_1.5", "O_20_1.0"]:
        ois = on_info[dname]
        u_arr = np.array([oi["u_pre"] for oi in ois], dtype=np.float64)
        ev = np.array([oi["has_on"] for oi in ois], dtype=bool)
        print(f"\n--- [{dname}] (n_on={int(ev.sum())}/33) ---")
        print(f"  {'clock':20s} | {'Z_Lap':6s} {'D_KS':5s} {'G^2':5s} {'k_W':4s} | "
              f"{'cens_med: Z0  pZ    pKS   pG2':30s} | {'cens_inf: Z0  pZ    pKS   pG2':30s} | {'corr(L_c)':12s}")
        clocks = [
            ("U_pre (turns)",     u_arr, True),
            ("M_pre (openings)",  np.array([oi["m_pre_frac"] for oi in ois]), False),
            ("L_1 = log(1+U)",    np.log1p(u_arr), False),
            ("L_50 = log(1+U/50)",np.log1p(u_arr / 50.0), False),
            ("L_250=log(1+U/250)",np.log1p(u_arr / 250.0), False),
            ("L_500=log(1+U/500)",np.log1p(u_arr / 500.0), False),
            ("L_1k =log(1+U/1k)", np.log1p(u_arr / 1000.0), False),
            ("L_2k =log(1+U/2k)", np.log1p(u_arr / 2000.0), False),
            ("U^0.70 (turns)",    u_arr ** 0.70, False),
            ("C_0.35 (cov fine)", np.array([seq_cov[i][0.35][ois[i]["u_pre"]] for i in range(33)]), True),
            ("C_0.70 (cov med*)", np.array([seq_cov[i][0.70][ois[i]["u_pre"]] for i in range(33)]), True),
            ("C_1.20 (cov crs)",  np.array([seq_cov[i][1.20][ois[i]["u_pre"]] for i in range(33)]), True),
            ("I_raw (lam=1*)",    np.array([seq_ir[i][1.0][ois[i]["u_pre"]] for i in range(33)]), False),
            ("I_raw (lam=10)",    np.array([seq_ir[i][10.0][ois[i]["u_pre"]] for i in range(33)]), False),
            ("I_birth (lam=0.01)",np.array([seq_ib[i][0.01][ois[i]["u_pre"]] for i in range(33)]), False),
            ("I_birth (lam=0.1)", np.array([seq_ib[i][0.1][ois[i]["u_pre"]] for i in range(33)]), False),
            ("I_birth (lam=1*)",  np.array([seq_ib[i][1.0][ois[i]["u_pre"]] for i in range(33)]), False),
            ("I_birth (lam=10)",  np.array([seq_ib[i][10.0][ois[i]["u_pre"]] for i in range(33)]), False),
        ]
        for cname, xs, is_disc in clocks:
            st = evaluate_clock_flatness(xs, ev)
            sm = sim_const_hazard_null(xs, ev, discrete=is_disc, mode="med", B=4000, seed=101)
            si = sim_const_hazard_null(xs, ev, discrete=is_disc, mode="inf", B=4000, seed=202)
            best_r = max((float(np.corrcoef(xs, np.log1p(u_arr / float(c)))[0, 1]), c) for c in (1, 10, 50, 100, 250, 500, 1000, 2000, 5000))
            cstr = f"{best_r[0]:.4f}@{best_r[1]}" if cname.startswith("I_") or cname.startswith("C_") else ""
            print(f"  {cname:20s} | {st['Z_Lap']:+5.2f} {st['D_KS']:.3f} {st['G2']:5.2f} {st['k_weib']:.2f} | "
                  f"{sm['z_null_mean']:+5.2f} {sm['p_z']:.3f} {sm['p_ks']:.3f} {sm['p_g2']:.3f}     | "
                  f"{si['z_null_mean']:+5.2f} {si['p_z']:.3f} {si['p_ks']:.3f} {si['p_g2']:.3f}     | {cstr}")

    # =========================================================================
    # CHK2: AT MATCHED U, DO STUCK LIVES HAVE LESS OR MORE I_birth & C_0.70 THAN RISERS?
    # =========================================================================
    print("\n================ CHK2: AT MATCHED U (STRICTLY PRE-O_50_1.0), STUCK vs NON-BACK ================")
    ois50 = on_info["O_50_1.0"]
    for U_chk in (100, 200, 300, 500, 1000, 1500, 2000):
        bk_ib1, nb_ib1, bk_c70, nb_c70 = [], [], [], []
        for i, lv in enumerate(lives):
            if ois50[i]["u_pre"] < U_chk:
                continue
            v_ib = float(seq_ib[i][1.0][U_chk])
            v_c = float(seq_cov[i][0.70][U_chk])
            if lv["cls"] == "on_back":
                bk_ib1.append(v_ib); bk_c70.append(v_c)
            else:
                nb_ib1.append(v_ib); nb_c70.append(v_c)
        if bk_ib1 and nb_ib1:
            print(f"  U={U_chk:4d} (bk n={len(bk_ib1)}, non-bk n={len(nb_ib1):2d}): "
                  f"I_bir1 bk={np.median(bk_ib1):6.2f} vs non-bk={np.median(nb_ib1):6.2f} (ratio {np.median(bk_ib1)/np.median(nb_ib1):.3f}) | "
                  f"C_0.70 bk={np.median(bk_c70):6.1f} vs non-bk={np.median(nb_c70):6.1f} (ratio {np.median(bk_c70)/np.median(nb_c70):.3f})")

    # =========================================================================
    # CHK3: DOES STUCK ep5..99 DROP IN dI_birth/100U EXCEED PURE LOG(1+U/c) DIMINISHING RETURNS?
    # =========================================================================
    print("\n================ CHK3: STUCK ep5..99 dI_birth vs PURE log(1+U/c) FIT ON EARLY RISEN PRE-ONSET ================")
    u_ris = np.array([ois50[i]["u_pre"] for i, lv in enumerate(lives) if lv["cls"] == "level"], dtype=np.float64)
    y_ris = np.array([seq_ib[i][1.0][ois50[i]["u_pre"]] for i, lv in enumerate(lives) if lv["cls"] == "level"], dtype=np.float64)
    for c in (250.0, 500.0, 1000.0):
        f_r = np.log1p(u_ris / c)
        a_fit = float(np.dot(f_r, y_ris) / np.dot(f_r, f_r))
        r2_r = 1.0 - float(np.sum((y_ris - a_fit * f_r) ** 2) / np.sum((y_ris - y_ris.mean()) ** 2))
        act_tot, pred_tot = 0.0, 0.0
        for i, lv in enumerate(lives):
            if lv["cls"] != "on_back":
                continue
            u4 = int(lv["up90"][:5].sum())
            ut = int(lv["up90"].sum())
            act_tot += float(seq_ib[i][1.0][ut] - seq_ib[i][1.0][u4])
            pred_tot += a_fit * (math.log1p(ut / c) - math.log1p(u4 / c))
        print(f"  Fit a*log(1+U/{c:.0f}) on risen pre-O50_1.0 (a={a_fit:.2f}, R^2={r2_r:.4f}): "
              f"stuck ep5..99 actual dI_bir1={act_tot:.1f} vs pure-log(U) pred={pred_tot:.1f} (actual/pred={act_tot/pred_tot:.2f}x)")

    # =========================================================================
    # CHK4: EQUAL-TURN PRE-ONSET LOSO CHECK AT ep 0 t = 0..69 AND t = 0..82 (ALL 33 LIVES PRE-O_50_1.0!)
    # =========================================================================
    print("\n================ CHK4: EQUAL-TURN PRE-ONSET LOSO CONCORDANCE (ZERO LOCK-IN ARTIFACT) ================")
    cfgs_all = [lv["cfg"] for lv in lives]
    for T_cut in (69, 82, 100):
        # Strictly pre-onset for ALL 33 lives on O_50_1.0 (earliest t_start = 83) and O_20_1.5 (earliest t_start = 111)!
        # For T_cut=100, filter to lives still pre-onset (32/33 on O_50_1.0, 33/33 on O_20_1.5; diag fell at 69 -> U=69).
        for dname in ("O_50_1.0", "O_20_1.5"):
            ois = on_info[dname]
            idx_ok = [i for i in range(33) if ois[i]["u_pre"] >= min(T_cut, int(lives[i]["up90"][0, :T_cut].sum()))]
            # Restrict to strictly equal U = T_cut (lives that haven't fallen yet by T_cut!)
            idx_eq = [i for i in idx_ok if int(lives[i]["up90"][0, :T_cut].sum()) == T_cut]
            t_ev = np.array([ois[i]["u_pre"] for i in idx_eq], dtype=np.float64)
            h_ev = np.array([ois[i]["has_on"] for i in idx_eq], dtype=bool)
            cfgs = [lives[i]["cfg"] for i in idx_eq]
            res_s = []
            for lbl, arr in [
                ("C_0.35", [seq_cov[i][0.35][T_cut] for i in idx_eq]),
                ("C_0.70", [seq_cov[i][0.70][T_cut] for i in idx_eq]),
                ("C_1.20", [seq_cov[i][1.20][T_cut] for i in idx_eq]),
                ("I_raw1", [seq_ir[i][1.0][T_cut] for i in idx_eq]),
                ("I_bir0.1", [seq_ib[i][0.1][T_cut] for i in idx_eq]),
                ("I_bir1", [seq_ib[i][1.0][T_cut] for i in idx_eq]),
            ]:
                c_v, se_v, _ = loso_concordance(np.array(arr, float), t_ev, h_ev, cfgs)
                res_s.append(f"{lbl}={c_v:.3f}±{se_v:.3f}")
            print(f"  ep0 t<={T_cut:3d} (strict equal U={T_cut:3d}, n={len(idx_eq):2d}) [{dname}]: " + " | ".join(res_s))

    print(f"\nDone in {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
