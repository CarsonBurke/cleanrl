"""Fast diagnostic chk2 for 49558 (stuck_to_running_transfer) + pay_unit.py k=2 check.
Verifies mechanisms behind 49558 without changing any pre-registered result:
  1. SO(2) sign-flip test: plain Ridge_raw vs SO(2) Struct_Ridge on ep100_bk -> RUN_FIRST & RUN_MATURE,
     plus negating Ridge_raw (-pred) to prove the 19% sign accuracy is literally the cos(theta)=-1 flip!
  2. Struct_GP fitted (ell, wc, eta, sf2) on dv_bx, dv_bz, ddq, pay + whether predicting pay from rotated dvx fixes R2_pay.
  3. Struct_Net learned w_pay (confirms lr=1e-3 / 600 steps prevented w_pay[vx] from reaching 1.0).
  4. Exact SD(dvx) on stuck_ho vs run_first vs run_mature (explains shared-scale tau RMS(z) ~ 1.4-2.5).
  5. Exact pay_unit.py re-check on the 8 stuck lives: k=2 distinct ways (standing ep0/birth vs back crawl) vs k=5,10,20,50,90.
"""
import glob, math, os, sys, time
import numpy as np
import torch
from scipy.stats import t as T

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, short_life_name, config_group, classify_life_end
from onset_hazard_audit import detect_onset_life
from stuck_to_running_transfer import (
    build_targets, rotate_to_body, rotate_to_world, build_struct_features,
    BayesRidgeModel, StructGPModel, StructNetEnsemble, score_predictions,
)

def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)

    SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
    stuck_lives = []
    level_by_cfg = {}
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        bname = os.path.basename(os.path.dirname(p))
        if any(k in bname for k in SKIP): continue
        row = torch.load(p, map_location="cpu", weights_only=False)
        S = row["S"].numpy()
        if len(S) < 80000: continue
        A = row["A"].numpy(); Sn = row["Sn"].numpy(); R = row["R"].numpy()
        er = np.asarray(row["ep_returns"], dtype=np.float64)
        E = len(S) // 1000
        S_ep = S[:E*1000].reshape(E, 1000, -1); A_ep = A[:E*1000].reshape(E, 1000, -1)
        Sn_ep = Sn[:E*1000].reshape(E, 1000, -1); R_ep = R[:E*1000].reshape(E, 1000)
        name = short_life_name(bname); cfg = config_group(name); cls = classify_life_end(S, er)
        if cls == "on_back":
            stuck_lives.append(dict(name=name, cfg=cfg, S_ep=S_ep, A_ep=A_ep, Sn_ep=Sn_ep, R_ep=R_ep))
        elif cls == "level" and cfg not in level_by_cfg:
            up90 = np.cos(S_ep[:, :, 1]) >= 0.0
            rec = detect_onset_life(S_ep[:, :, 8], up90, 50, 1.0)
            level_by_cfg[cfg] = dict(name=name, cfg=cfg, ep_on=rec["ep_on"], S_ep=S_ep, A_ep=A_ep, Sn_ep=Sn_ep, R_ep=R_ep, up90=up90)
    level_lives = [level_by_cfg[c] for c in sorted(level_by_cfg)]

    # Build eval sets (same seed 777)
    rng = np.random.default_rng(777)
    eval_sets = {}
    for lv in level_lives:
        S_m = lv["S_ep"][20:100]; A_m = lv["A_ep"][20:100]; Sn_m = lv["Sn_ep"][20:100]; R_m = lv["R_ep"][20:100]
        ei, ti = np.nonzero(lv["up90"][20:100])
        sel = rng.choice(len(ei), size=min(2000, len(ei)), replace=False)
        Sm, Am, Snm, Rm = S_m[ei[sel], ti[sel]], A_m[ei[sel], ti[sel]], Sn_m[ei[sel], ti[sel]], R_m[ei[sel], ti[sel]]
        e0, e1 = lv["ep_on"] + 1, min(lv["ep_on"] + 5, 20)
        S_f = lv["S_ep"][e0:e1]; A_f = lv["A_ep"][e0:e1]; Sn_f = lv["Sn_ep"][e0:e1]; R_f = lv["R_ep"][e0:e1]
        ef, tf = np.nonzero(lv["up90"][e0:e1])
        self_i = rng.choice(len(ef), size=min(1000, len(ef)), replace=False)
        Sf, Af, Snf, Rf = S_f[ef[self_i], tf[self_i]], A_f[ef[self_i], tf[self_i]], Sn_f[ef[self_i], tf[self_i]], R_f[ef[self_i], tf[self_i]]
        eval_sets[lv["name"]] = dict(
            mature=(Sm, Am, build_targets(Sm, Snm, Rm), Am[rng.permutation(len(Am))]),
            first=(Sf, Af, build_targets(Sf, Snf, Rf), Af[rng.permutation(len(Af))]),
        )

    # 1. Check SD(dvx) on stuck_ho (ep95..99), ep5_ho, run_first, run_mature + SO(2) Struct_Ridge on ep100_bk!
    print("=== 1. SO(2) SIGN-FLIP CHECK (ep100_bk, ZERO upright rows, 1 canonical stuck life per 4 settings) ===", flush=True)
    seen_cfg = set()
    canon_stuck = []
    for slv in stuck_lives:
        if slv["cfg"] not in seen_cfg:
            seen_cfg.add(slv["cfg"]); canon_stuck.append(slv)

    sd_stuck_list = []
    raw_sgn, neg_sgn, sridge_r2f, sridge_sgnf, sridge_dr2af = [], [], [], [], []
    sridge_r2m, sridge_sgnm, sridge_dr2am = [], [], []
    sgp_cfgs_dvbx, sgp_cfgs_ddq0, sgp_cfgs_pay = [], [], []
    sgp_r2pay_fixed_f, sgp_r2pay_fixed_m = [], []
    w_pay_list = []

    for idx, slv in enumerate(canon_stuck):
        S_tr = slv["S_ep"][:95].reshape(-1, 17); A_tr = slv["A_ep"][:95].reshape(-1, 6)
        Sn_tr = slv["Sn_ep"][:95].reshape(-1, 17); R_tr = slv["R_ep"][:95].reshape(-1)
        mk = np.cos(S_tr[:, 1]) < 0.0
        S_bk, A_bk, Sn_bk, R_bk = S_tr[mk], A_tr[mk], Sn_tr[mk], R_tr[mk]
        Y_bk = build_targets(S_bk, Sn_bk, R_bk)

        S_ho = slv["S_ep"][95:100].reshape(-1, 17); Sn_ho = slv["Sn_ep"][95:100].reshape(-1, 17)
        sd_stuck_list.append(float(np.std(Sn_ho[:, 8] - S_ho[:, 8])))

        # Raw Ridge vs SO(2) Struct_Ridge (linear on x_limb ONLY -> body frame dv_bx, dv_bz, ddq!)
        m_raw = BayesRidgeModel().fit(np.concatenate([S_bk, A_bk], 1), Y_bk)
        xl_bk, _ = build_struct_features(S_bk, A_bk)
        dvbx_bk, dvbz_bk = rotate_to_body(Y_bk[:, 0], Y_bk[:, 1], S_bk[:, 1])
        Yb_bk = Y_bk.copy(); Yb_bk[:, 0], Yb_bk[:, 1] = dvbx_bk, dvbz_bk
        m_sridge = BayesRidgeModel().fit(xl_bk, Yb_bk[:, :8])
        # Also test Struct_GP & Struct_Net on this canonical stuck life
        m_sgp = StructGPModel(max_n=2500).fit(S_bk, A_bk, Y_bk, seed=100 + idx)
        sgp_cfgs_dvbx.append(m_sgp.best_cfg[0])
        sgp_cfgs_ddq0.append(m_sgp.best_cfg[2])
        sgp_cfgs_pay.append(m_sgp.best_cfg[8])
        # Fit linear pay [1, vx, dvx, ||a||^2] on stuck back rows using true/predicted dvx
        H_p = np.column_stack([np.ones(len(S_bk)), S_bk[:, 8], Y_bk[:, 0], np.sum(A_bk**2, 1)])
        w_ols, *_ = np.linalg.lstsq(H_p, Y_bk[:, 8], rcond=None)

        m_snet = StructNetEnsemble(K=4, width=192, steps=600).fit(S_bk, A_bk, Y_bk, seed=100 + idx)
        w_pay_list.append(m_snet.w_pay.detach().cpu().numpy().mean(axis=0)[0])

        # Eval across 9 level lives
        rs_f, ns_f, sr2_f, ss_f, sdr_f, pfix_f = [], [], [], [], [], []
        sr2_m, ss_m, sdr_m, pfix_m = [], [], [], []
        for lv in level_lives:
            for tk in ("first", "mature"):
                St, At, Yt, At_sh = eval_sets[lv["name"]][tk]
                mu_r, _ = m_raw.predict(np.concatenate([St, At], 1))
                xlt, _ = build_struct_features(St, At)
                xlt_sh, _ = build_struct_features(St, At_sh)
                mub, _ = m_sridge.predict(xlt)
                mub_sh, _ = m_sridge.predict(xlt_sh)
                dvx_sr, _ = rotate_to_world(mub[:, 0], mub[:, 1], St[:, 1])
                dvx_sr_sh, _ = rotate_to_world(mub_sh[:, 0], mub_sh[:, 1], St[:, 1])
                r2_sr = 1.0 - float(np.mean((Yt[:, 0] - dvx_sr)**2)) / float(np.var(Yt[:, 0]))
                r2_sr_sh = 1.0 - float(np.mean((Yt[:, 0] - dvx_sr_sh)**2)) / float(np.var(Yt[:, 0]))
                big = np.abs(Yt[:, 0]) > 0.1
                sgn_sr = float(np.mean(np.sign(dvx_sr[big]) == np.sign(Yt[big, 0])))
                # Struct_GP pay using OLS w_ols applied to rotated dvx_sgp!
                mu_sgp, _ = m_sgp.predict(St, At)
                r_fix = w_ols[0] + w_ols[1]*St[:, 8] + w_ols[2]*mu_sgp[:, 0] + w_ols[3]*np.sum(At**2, 1)
                r2_pfix = 1.0 - float(np.mean((Yt[:, 8] - r_fix)**2)) / float(np.var(Yt[:, 8]))
                if tk == "first":
                    rs_f.append(float(np.mean(np.sign(mu_r[big, 0]) == np.sign(Yt[big, 0]))))
                    ns_f.append(float(np.mean(np.sign(-mu_r[big, 0]) == np.sign(Yt[big, 0]))))
                    sr2_f.append(r2_sr); ss_f.append(sgn_sr); sdr_f.append(r2_sr - r2_sr_sh); pfix_f.append(r2_pfix)
                else:
                    sr2_m.append(r2_sr); ss_m.append(sgn_sr); sdr_m.append(r2_sr - r2_sr_sh); pfix_m.append(r2_pfix)
        raw_sgn.append(np.mean(rs_f)); neg_sgn.append(np.mean(ns_f))
        sridge_r2f.append(np.mean(sr2_f)); sridge_sgnf.append(np.mean(ss_f)); sridge_dr2af.append(np.mean(sdr_f))
        sridge_r2m.append(np.mean(sr2_m)); sridge_sgnm.append(np.mean(ss_m)); sridge_dr2am.append(np.mean(sdr_m))
        sgp_r2pay_fixed_f.append(np.mean(pfix_f)); sgp_r2pay_fixed_m.append(np.mean(pfix_m))
        print(f"  {slv['name']:22s} | Ridge_raw sgn={np.mean(rs_f):.2f} (-pred={np.mean(ns_f):.2f}) | "
              f"Struct_Ridge(limb-only) fir R2={np.mean(sr2_f):+.3f} dR2a={np.mean(sdr_f):+.3f} sgn={np.mean(ss_f):.2f} | "
              f"mat R2={np.mean(sr2_m):+.3f} dR2a={np.mean(sdr_m):+.3f} sgn={np.mean(ss_m):.2f}", flush=True)

    print(f"\n  MEAN (4 settings, ep100_bk):")
    print(f"    Ridge_raw sgn(|>.1) on RUN_FIRST  = {np.mean(raw_sgn):.3f} | NEGATED (-pred) = {np.mean(neg_sgn):.3f}")
    print(f"    Struct_Ridge (linear limb-only + SO(2)) RUN_FIRST : R2_dvx={np.mean(sridge_r2f):+.3f}, dR2_a={np.mean(sridge_dr2af):+.3f}, sgn={np.mean(sridge_sgnf):.3f}")
    print(f"    Struct_Ridge (linear limb-only + SO(2)) RUN_MATURE: R2_dvx={np.mean(sridge_r2m):+.3f}, dR2_a={np.mean(sridge_dr2am):+.3f}, sgn={np.mean(sridge_sgnm):.3f}")
    print(f"    Struct_GP fitted (ell, wc, eta, sf2) dv_bx: {[(c[0], c[1], c[2], round(c[3],3)) for c in sgp_cfgs_dvbx]}")
    print(f"    Struct_GP fitted (ell, wc, eta, sf2) ddq0 : {[(c[0], c[1], c[2], round(c[3],3)) for c in sgp_cfgs_ddq0]}")
    print(f"    Struct_GP fitted (ell, wc, eta, sf2) pay  : {[(c[0], c[1], c[2], round(c[3],3)) for c in sgp_cfgs_pay]}")
    print(f"    Struct_GP pay from OLS[1,vx,dvx_hat,||a||^2]: RUN_FIRST R2_pay={np.mean(sgp_r2pay_fixed_f):+.3f}, RUN_MATURE R2_pay={np.mean(sgp_r2pay_fixed_m):+.3f}")
    print(f"    Struct_Net learned w_pay [1, vx, dvx, ||a||^2] (true ~ [0, 1, 0.5, -0.1]): mean={np.round(np.mean(w_pay_list, 0), 3)}")
    print(f"    SD(dvx) stuck_ho (ep95..99) = {np.mean(sd_stuck_list):.3f} (vs run_first 0.937, run_mature 1.054 -> ratio {0.937/np.mean(sd_stuck_list):.2f}x / {1.054/np.mean(sd_stuck_list):.2f}x)")

    # 2. Exact pay_unit.py re-check on all 8 stuck lives: k=2 distinct ways vs k=5,10,50,90!
    print("\n=== 2. PAY_UNIT.PY RE-CHECK ON 8 STUCK LIVES: k=2 DISTINCT WAYS vs k=5,10,50,90 ===", flush=True)
    # Standing/birth upright opening pay (first upright stretch of ep 0 before first fall, or ep 0 upright mean) vs back crawl at ep k
    for k in (5, 10, 50, 90):
        p_orig, p_k2, p_k3, ratio_orig, ratio_truecost = [], [], [], [], []
        for slv in stuck_lives:
            er = slv["R_ep"].mean(axis=1)  # per-turn mean pay of each ep (0..99)
            # Original pay_unit.py:
            x = er[:k]; now = x[-1]; m = x.mean(); s = x.std(ddof=1) * math.sqrt(1 + 1/k); nu = k - 1
            z = (now - m) / s
            up = s * (T.pdf(z, nu) * (nu + z*z) / (nu - 1) - z * T.sf(z, nu))
            down = up + (now - m)
            p_orig.append(T.sf((5.83 - m) / s, nu))
            ratio_orig.append(up * (len(er) - k - 1) / max(down, 1e-9))
            # k=2 distinct ways: way 1 = upright turns lived in ep 0..k-1, way 2 = back turns lived in ep k-1 (current crawl)
            up_mk = np.cos(slv["S_ep"][:k, :, 1]) >= 0.0
            r_up = float(slv["R_ep"][:k][up_mk].mean())
            bk_mk = np.cos(slv["S_ep"][k-1, :, 1]) < 0.0
            r_bk = float(slv["R_ep"][k-1][bk_mk].mean()) if bk_mk.any() else float(now)
            m2 = 0.5 * (r_up + r_bk)
            s2 = abs(r_bk - r_up) / math.sqrt(2.0) * math.sqrt(1.5)  # ddof=1 * sqrt(1 + 1/2)
            p_k2.append(T.sf((5.83 - m2) / s2, 1))
            # k=3 ways: add early clumsy crawl (ep 1 mean)
            x3 = np.array([r_up, float(er[1]), r_bk])
            m3 = x3.mean(); s3 = x3.std(ddof=1) * math.sqrt(1 + 1/3)
            p_k3.append(T.sf((5.83 - m3) / s3, 2))
            # Actual cost of trying upright for 1 ep = r_bk - r_up (instead of down = up + (now - m)!)
            # Also deduct 15-ep ramp-up (effective gain eps = max(0, len(er) - k - 15))
            ratio_truecost.append(up * max(0, len(er) - k - 15) / max(r_bk - r_up, 1e-9))
        print(f"  ep={k:2d} | orig P(>=5.83)={np.median(p_orig):.2e} | k=2 (up vs bk, df=1) P={np.median(p_k2):.3f} [{np.min(p_k2):.3f},{np.max(p_k2):.3f}] | "
              f"k=3 (df=2) P={np.median(p_k3):.4f} | orig gain/price={np.median(ratio_orig):5.1f}x vs true-cost&ramp={np.median(ratio_truecost):5.2f}x")

    print(f"\nDone in {time.perf_counter()-t0:.1f}s.", flush=True)

if __name__ == "__main__":
    main()
