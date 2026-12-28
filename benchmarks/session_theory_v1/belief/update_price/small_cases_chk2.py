"""Diagnostic follow-up for small_cases_vs_escape.py (Lead b9abe6cd).

Three targeted checks on the same 33 untouched saved v5 lives (no new selection, pure diagnostics):
  1. Resolve Apure tow/awy = 3.60x surprise:
     (a) Check turn-of-episode t distribution of Apure_tow vs Apure_awy (within-episode drift check).
     (b) On the 24 verified seed=1 twin lives with exact replayed z_t (check_v5_rng_replay.py),
         test the EXACT true random departure u_z = 0.1 * z_t (zero state bias, zero intra-ep drift!)
         against Delta1_e = h_p1 - h_sameB and Delta2_e = h_p2 - h_sameB: compute tow/awy ratio & mean cos!
  2. Proper same-episode fixed-place control for g100_loc on B_tow:
     Compare g100_loc of B_tow (||u_ep|| >= 0.15, persisted) vs B_stay (||u_ep|| < 0.06, same episode e,
     same d_NN <= 0.50), removing the state-speed artifact in bg_trend_100! Also inspect top behind-habit
     B_tow cases (do they occur in stumble episodes where ep_ret dipped below W_pre?).
  3. Stuck lives' own prior pay & spread at ep 5..10 and ep 40..49 (same 33 saved lives):
     Quantify why untouched lives cannot decide where an escape from a paying crawl sits on the scale.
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
from check_v5_rng_replay import replay_act_noise
from small_cases_vs_escape import (
    LEAD, DEV, K_PRE, K_SAME, T_MAX, D_GATE,
    short_life_name, config_group, classify_episode, classify_life_end,
    compute_r100, knn_query_gpu, compute_pre_spreads, analyze_episode_small_cases,
)

VERIFIED_24_PREFIXES = (
    "one_life_neural_v5_lives_v5_g99_nudge",
    "one_life_windows_v5_windows_v5_carry0_n",
    "one_life_windows_v5_windows_v5_carry1_n",
    "one_life_windows_v3_windows_v3_w1_g1_n",
    "one_life_windows_v3_windows_v3_w8_g1_n",
    "one_life_windows_v3_windows_v3_w32_g99_n",
)


def main():
    t0 = time.time()
    configure_runtime()

    # Replay exact seed=1 act noise once (verified <=2.2e-6 across all 24 twin lives)
    z_full = replay_act_noise(seed=1, u_q=8, u_act=4, batch_size=256, total_timesteps=100000, act_dim=6, device=DEV, D=4, d_idx=0).cpu().numpy()  # (100000, 6)
    z_ep_all = z_full.reshape(100, 1000, 6)[:, :T_MAX, :]   # (100, 900, 6)

    paths = sorted(p for p in glob.glob(f"{LEAD}/*/life_rows.pt") if "handover" not in p)

    # Accumulators
    ap_tow_t, ap_awy_t = [], []
    # Exact z_t test on verified 24 lives
    z_tow_cnt = z_awy_cnt = 0
    z_tow_z100, z_awy_z100, z_tow_z1, z_awy_z1 = [], [], [], []
    z_cos_all_sum = 0.0
    z_cos_all_n = 0
    # Also test Apure split into early-in-ep (t<300) vs late-in-ep (t>=600) AND same-ep neighbors restricted to [t-150..t+150]
    ap_early_tow = ap_early_awy = ap_late_tow = ap_late_awy = 0
    # Exact-z check on Apure_tow vs Apure_awy (how aligned is u_s with true 0.1*z_t?)
    ap_tow_cosz, ap_awy_cosz = [], []

    # Diagnostic 2: B_tow vs B_stay (same episode control) & episode dip check
    b_vs_stay_all = []       # (g100_loc(B_tow) - mean g100_loc(B_stay in same ep))
    b_vs_stay_behind = []    # same for z100_S1 < -0.5
    b_vs_stay_behind1 = []   # same for z100_S1 < -1.0
    b_behind_ep_dip = []     # (er[e] - mean(er[W_pre])) for z100_S1 < -1.0
    b_behind_r100_self = []  # whether the episode itself dipped at that episode

    # Diagnostic 3: Stuck lives' prior window stats at e=10 and e=50
    stuck_stats = []
    esc_pre_stats = []

    for p in paths:
        dname = os.path.basename(os.path.dirname(p))
        if any(tok in dname for tok in ("neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")):
            continue
        L = torch.load(p, map_location="cpu", weights_only=False)
        S_raw = L["S"].numpy()
        n_eps = len(S_raw) // 1000
        if n_eps < 80:
            continue
        A_raw = L["A"].numpy()
        R_raw = L["R"].numpy()
        er = np.array(L["ep_returns"], dtype=np.float64)
        name = short_life_name(dname)
        end_cls = classify_life_end(S_raw, er)
        is_v24 = any(dname.startswith(pref) for pref in VERIFIED_24_PREFIXES) and n_eps == 100

        S_ep = S_raw[: n_eps * 1000].reshape(n_eps, 1000, 17)
        A_ep = A_raw[: n_eps * 1000].reshape(n_eps, 1000, 6)
        R_ep = R_raw[: n_eps * 1000].reshape(n_eps, 1000)
        R100 = compute_r100(R_ep)
        ep_cls = [classify_episode(S_ep[e])["cls"] for e in range(n_eps)]

        S_t = torch.from_numpy(S_ep[:, :T_MAX]).to(DEV)
        A_t = torch.from_numpy(A_ep[:, :T_MAX]).to(DEV)
        R1_t = torch.from_numpy(R_ep[:, :T_MAX]).to(DEV)
        R100_t = torch.from_numpy(R100).to(DEV)
        UP_t = torch.cos(S_t[:, :, 1]) >= 0.0

        # Diagnostic 3: stuck lives' stats at e=10 and e=50
        if end_cls == "on_back":
            sp10 = compute_pre_spreads(S_t, A_t, R1_t, R100_t, UP_t, list(range(5, 10)))
            sp50 = compute_pre_spreads(S_t, A_t, R1_t, R100_t, UP_t, list(range(45, 50)))
            stuck_stats.append((
                name, float(er[5:10].mean()), sp10["glob_r100_mean"], sp10["glob_r100_sd"], sp10["sigma_100"],
                float(er[45:50].mean()), sp50["glob_r100_mean"], sp50["glob_r100_sd"], sp50["sigma_100"],
            ))
        elif end_cls == "level":
            e_up = next((e for e in range(n_eps) if ep_cls[e] in ("level_run", "tilted_run")), None)
            if e_up is not None and e_up >= 5:
                esc_pre_stats.append((name, e_up, float(er[e_up-5:e_up].mean()), float(er[e_up]), float(er[:e_up].max())))

        # Scan settled episodes e in 10..74 (stride 2 for speed? No, full 10..74 takes ~12s total!)
        for e in range(10, min(75, n_eps - 22)):
            span_cls = set(ep_cls[e - 5 : e + 22])
            if len(span_cls) != 1:
                continue
            way = next(iter(span_cls))
            if way not in ("on_back", "level_run", "tilted_run"):
                continue

            pre_eps = list(range(e - 5, e))
            p1_eps = list(range(e + 2, e + 7))
            p2_eps = list(range(e + 12, e + 22))
            sp = compute_pre_spreads(S_t, A_t, R1_t, R100_t, UP_t, pre_eps)
            scale = sp["scale"]
            q_s = S_t[e] / scale
            q_up = UP_t[e]

            def stack_w(eps, parity=None):
                idx = torch.tensor(eps, device=DEV, dtype=torch.long)
                Sw, Uw, Aw, R1w, R100w = S_t[idx], UP_t[idx], A_t[idx], R1_t[idx], R100_t[idx]
                if parity is not None:
                    Sw, Uw, Aw, R1w, R100w = Sw[:, parity::2], Uw[:, parity::2], Aw[:, parity::2], R1w[:, parity::2], R100w[:, parity::2]
                return Sw.reshape(-1, 17) / scale, Uw.reshape(-1), Aw.reshape(-1, 6), R1w.reshape(-1), R100w.reshape(-1)

            nb_pre = knn_query_gpu(q_s, q_up, *stack_w(pre_eps), K_PRE)
            nb_preA = knn_query_gpu(q_s, q_up, *stack_w(pre_eps, 0), K_PRE // 2)
            nb_preB = knn_query_gpu(q_s, q_up, *stack_w(pre_eps, 1), K_PRE // 2)
            nb_p1 = knn_query_gpu(q_s, q_up, *stack_w(p1_eps), K_PRE)
            nb_p2 = knn_query_gpu(q_s, q_up, *stack_w(p2_eps), K_PRE)

            t_idx = torch.arange(T_MAX, device=DEV)
            excl_same = (t_idx[:, None] - t_idx[None, :]).abs() <= 20
            nb_same = knn_query_gpu(q_s, q_up, q_s, q_up, A_t[e], R1_t[e], R100_t[e], K_SAME, exclude_mask=excl_same)
            ev_idx = torch.arange(0, T_MAX, 2, device=DEV)
            od_idx = torch.arange(1, T_MAX, 2, device=DEV)
            nb_sameA = knn_query_gpu(q_s, q_up, q_s[ev_idx], q_up[ev_idx], A_t[e, ev_idx], R1_t[e, ev_idx], R100_t[e, ev_idx], K_SAME // 2, exclude_mask=(t_idx[:, None] - ev_idx[None, :]).abs() <= 20)
            nb_sameB = knn_query_gpu(q_s, q_up, q_s[od_idx], q_up[od_idx], A_t[e, od_idx], R1_t[e, od_idx], R100_t[e, od_idx], K_SAME // 2, exclude_mask=(t_idx[:, None] - od_idx[None, :]).abs() <= 20)

            sp_ok = (nb_pre["valid"] & nb_preA["valid"] & nb_preB["valid"] & nb_p1["valid"] & nb_p2["valid"]
                     & (nb_pre["d_med"] <= D_GATE) & (nb_p1["d_med"] <= D_GATE) & (nb_p2["d_med"] <= D_GATE)).cpu().numpy()
            same_ok = (nb_same["valid"] & nb_sameA["valid"] & nb_sameB["valid"] & (nb_same["d_med"] <= D_GATE)).cpu().numpy()

            a_e = A_t[e].cpu().numpy()
            r1_e = R1_t[e].cpu().numpy()
            r100_e = R100_t[e].cpu().numpy()
            h_preA = nb_preA["h"].cpu().numpy()
            h_preB = nb_preB["h"].cpu().numpy()
            h_p1 = nb_p1["h"].cpu().numpy()
            h_p2 = nb_p2["h"].cpu().numpy()
            h_same = nb_same["h"].cpu().numpy()
            h_sameA = nb_sameA["h"].cpu().numpy()
            h_sameB = nb_sameB["h"].cpu().numpy()
            act_sd_same = nb_same["act_sd"].cpu().numpy()
            r1_pre = nb_pre["r1_mean"].cpu().numpy()
            r100_pre = nb_pre["r100_mean"].cpu().numpy()
            r100_same = nb_same["r100_mean"].cpu().numpy()
            r100_p2 = nb_p2["r100_mean"].cpu().numpy()

            # Check Apure turn-of-episode t and alignment with true z_t
            u_s = a_e - h_sameA
            us_norm = np.linalg.norm(u_s, axis=1)
            us_rms = us_norm / math.sqrt(6.0)
            us_hat = u_s / (us_norm[:, None] + 1e-12)
            d1_e = h_p1 - h_sameB
            d2_e = h_p2 - h_sameB
            d2_e_norm = np.linalg.norm(d2_e, axis=1) + 1e-12
            proj1_s = np.sum(d1_e * us_hat, axis=1)
            proj2_s = np.sum(d2_e * us_hat, axis=1)
            cos2_s = proj2_s / d2_e_norm

            pure_dep = sp_ok & same_ok & (us_rms >= np.maximum(0.18, 1.8 * act_sd_same))
            tow_Ap = pure_dep & (proj1_s >= 0.25 * us_norm) & (proj2_s >= 0.25 * us_norm) & (cos2_s >= 0.50)
            awy_Ap = pure_dep & (proj1_s <= -0.25 * us_norm) & (proj2_s <= -0.25 * us_norm) & (cos2_s <= -0.50)

            for blk in range(0, T_MAX, 100):
                for msk, t_list, cosz_list, is_tow in [(tow_Ap, ap_tow_t, ap_tow_cosz, True), (awy_Ap, ap_awy_t, ap_awy_cosz, False)]:
                    idxs = np.where(msk[blk:blk+100])[0] + blk
                    if len(idxs) == 0:
                        continue
                    t = int(idxs[np.argmax(us_rms[idxs])])
                    t_list.append(t)
                    if t < 300:
                        if is_tow: ap_early_tow += 1
                        else: ap_early_awy += 1
                    elif t >= 600:
                        if is_tow: ap_late_tow += 1
                        else: ap_late_awy += 1
                    if is_v24:
                        zt = 0.1 * z_ep_all[e, t]
                        cosz_list.append(float(np.dot(u_s[t], zt) / (np.linalg.norm(u_s[t]) * np.linalg.norm(zt) + 1e-12)))

            # Exact true random noise departure u_z = 0.1 * z_t on verified 24 lives!
            if is_v24:
                uz = 0.1 * z_ep_all[e]  # (900, 6)
                uz_norm = np.linalg.norm(uz, axis=1)
                uz_rms = uz_norm / math.sqrt(6.0)
                uz_hat = uz / (uz_norm[:, None] + 1e-12)
                p1_z = np.sum(d1_e * uz_hat, axis=1)
                p2_z = np.sum(d2_e * uz_hat, axis=1)
                c2_z = p2_z / d2_e_norm
                valid_z = sp_ok & same_ok
                if valid_z.any():
                    z_cos_all_sum += float(c2_z[valid_z].sum())
                    z_cos_all_n += int(valid_z.sum())
                dep_z = valid_z & (uz_rms >= 0.18)  # 1.8 * act_std (0.10)
                tow_z = dep_z & (p1_z >= 0.25 * uz_norm) & (p2_z >= 0.25 * uz_norm) & (c2_z >= 0.50)
                awy_z = dep_z & (p1_z <= -0.25 * uz_norm) & (p2_z <= -0.25 * uz_norm) & (c2_z <= -0.50)
                for blk in range(0, T_MAX, 100):
                    for msk, is_t in [(tow_z, True), (awy_z, False)]:
                        idxs = np.where(msk[blk:blk+100])[0] + blk
                        if len(idxs) == 0:
                            continue
                        t = int(idxs[np.argmax(uz_rms[idxs])])
                        z1 = float((r1_e[t] - r1_pre[t]) / sp["sigma_1"])
                        z100 = float((r100_e[t] - r100_pre[t]) / sp["sigma_100"])
                        if is_t:
                            z_tow_cnt += 1; z_tow_z1.append(z1); z_tow_z100.append(z100)
                        else:
                            z_awy_cnt += 1; z_awy_z1.append(z1); z_awy_z100.append(z100)

            # Diagnostic 2: Same-episode B_tow vs B_stay local gain comparison
            u_ep = h_same - h_preA
            uep_norm = np.linalg.norm(u_ep, axis=1)
            uep_rms = uep_norm / math.sqrt(6.0)
            uep_hat = u_ep / (uep_norm[:, None] + 1e-12)
            d1_v = h_p1 - h_preB
            d2_v = h_p2 - h_preB
            d2_vn = np.linalg.norm(d2_v, axis=1) + 1e-12
            p1_ep = np.sum(d1_v * uep_hat, axis=1)
            p2_ep = np.sum(d2_v * uep_hat, axis=1)
            c2_ep = p2_ep / d2_vn

            cand_B = sp_ok & same_ok & (uep_rms >= 0.15) & (p1_ep >= 0.50 * uep_norm) & (p2_ep >= 0.50 * uep_norm) & (c2_ep >= 0.50)
            stay_B = sp_ok & same_ok & (uep_rms < 0.06) & (np.linalg.norm(d2_v, axis=1) / math.sqrt(6.0) < 0.08)
            if cand_B.any() and stay_B.any():
                g100_loc = r100_p2 - r100_pre
                stay_mean_g = float(g100_loc[stay_B].mean())
                z100_b = (r100_same - r100_pre) / sp["sigma_100"]
                ep_dip = float(er[e] - er[pre_eps].mean())
                for t in np.where(cand_B)[0]:
                    diff_g = float(g100_loc[t] - stay_mean_g)
                    b_vs_stay_all.append(diff_g)
                    if z100_b[t] < -0.5:
                        b_vs_stay_behind.append(diff_g)
                    if z100_b[t] < -1.0:
                        b_vs_stay_behind1.append(diff_g)
                        b_behind_ep_dip.append(ep_dip)
                        b_behind_r100_self.append(float(r100_e[t] - r100_pre[t]))

    print(f"Diagnostics finished in {time.time()-t0:.1f}s\n")
    print("================ DIAG 1: RESOLVING Apure tow/awy = 3.60x ================")
    print(f"  Apure_tow mean turn t = {np.mean(ap_tow_t):.1f} (med {np.median(ap_tow_t):.0f}) | "
          f"Apure_awy mean turn t = {np.mean(ap_awy_t):.1f} (med {np.median(ap_awy_t):.0f})")
    print(f"  Split by turn-of-episode: early (t<300) tow={ap_early_tow} vs awy={ap_early_awy} (ratio {ap_early_tow/max(ap_early_awy,1):.2f}) | "
          f"late (t>=600) tow={ap_late_tow} vs awy={ap_late_awy} (ratio {ap_late_tow/max(ap_late_awy,1):.2f})")
    print(f"  On 24 verified twin lives — cos(u_s, true 0.1*z_t): Apure_tow mean={np.mean(ap_tow_cosz):.3f} (med {np.median(ap_tow_cosz):.3f}) | "
          f"Apure_awy mean={np.mean(ap_awy_cosz):.3f} (med {np.median(ap_awy_cosz):.3f})")
    z_ratio = z_tow_cnt / max(z_awy_cnt, 1)
    z_bin = (z_tow_cnt - z_awy_cnt) / math.sqrt(max(z_tow_cnt + z_awy_cnt, 1))
    print(f"  EXACT TRUE NOISE (u_z = 0.1*z_t, zero state/drift bias) on 24 verified lives:")
    print(f"    tow={z_tow_cnt} vs awy={z_awy_cnt} (ratio={z_ratio:.3f}, binomial z={z_bin:+.2f})")
    print(f"    ALL valid turns mean cos(z_t, Delta2_e) = {z_cos_all_sum/max(z_cos_all_n,1):+.5f} (n={z_cos_all_n})")
    if z_tow_z100 and z_awy_z100:
        print(f"    exact-z TOWARD: mean z1={np.mean(z_tow_z1):+.3f}, mean z100={np.mean(z_tow_z100):+.3f}, med z100={np.median(z_tow_z100):+.3f}")
        print(f"    exact-z AWAY  : mean z1={np.mean(z_awy_z1):+.3f}, mean z100={np.mean(z_awy_z100):+.3f}, med z100={np.median(z_awy_z100):+.3f}")

    print("\n================ DIAG 2: B_tow vs SAME-EPISODE B_stay CONTROL ================")
    for lbl, arr in [("ALL B_tow - B_stay", b_vs_stay_all),
                     ("B_tow(z100<-0.5) - B_stay", b_vs_stay_behind),
                     ("B_tow(z100<-1.0) - B_stay", b_vs_stay_behind1)]:
        if arr:
            a = np.array(arr)
            print(f"  {lbl:28s}: n={len(a):6d} | p10={np.percentile(a,10):+6.1f} p25={np.percentile(a,25):+6.1f} "
                  f"med={np.median(a):+6.1f} mean={a.mean():+6.1f} p75={np.percentile(a,75):+6.1f} p90={np.percentile(a,90):+6.1f}")
    if b_behind_ep_dip:
        a = np.array(b_behind_ep_dip)
        print(f"  B_tow(z100<-1.0) whole-ep dip (er[e]-preR): med={np.median(a):+.1f}, frac<0={(a<0).mean():.3f}, frac<-200={(a<-200).mean():.3f}")

    print("\n================ DIAG 3: STUCK LIVES vs UNTOUCHED ESCAPERS (WHY UNTOUCHED CANNOT DECIDE STUCK ESCAPE) ================")
    print("  Stuck lives (on_back, n=8):")
    for s in stuck_stats:
        print(f"    {s[0]:20s} | ep5-9: epR={s[1]:6.0f} R100={s[2]:5.1f} (sd_glob={s[3]:4.1f}, sig100={s[4]:4.1f}) | "
              f"ep45-49: epR={s[5]:6.0f} R100={s[6]:5.1f} (sd_glob={s[7]:4.1f}, sig100={s[8]:4.1f})")
    print(f"  Settled level escapers (e_up>=5, n={len(esc_pre_stats)}): preR range=[{min(x[2] for x in esc_pre_stats):.0f}, {max(x[2] for x in esc_pre_stats):.0f}], "
          f"epR range=[{min(x[3] for x in esc_pre_stats):.0f}, {max(x[3] for x in esc_pre_stats):.0f}], "
          f"max prior epR=[{min(x[4] for x in esc_pre_stats):.0f}, {max(x[4] for x in esc_pre_stats):.0f}]")


if __name__ == "__main__":
    main()
