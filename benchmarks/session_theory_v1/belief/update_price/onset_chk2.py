"""Tiny follow-up for onset_hazard_audit (Lead 2217fcb0):
  1. Inspect the 3 stuck-life O_20_1.0 hits (vx, pitch, opening length, fall turn).
  2. Conditioned on k_elig eligible openings (L_open >= w) without onset -> next eligible opening hazard
     (promised in pre-registration reply_2217_prereg.md).
  3. Exact shifted-ramp 90-ep gain: sum(level[0:90]) - sum(back[10:100]) and sum(on50[0:90]) - sum(back[10:100]).
"""
import glob
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from small_cases_vs_escape import LEAD, short_life_name, config_group, classify_life_end
from early_upright_dropped_audit import opening_upright_len
from onset_hazard_audit import detect_onset_life, clopper_pearson_ci, clopper_pearson_ucl95


def main():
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
        er = np.asarray(row["ep_returns"], dtype=np.float64)
        E = len(S) // 1000
        S_ep = S[: E * 1000].reshape(E, 1000, -1)
        up90 = np.cos(S_ep[:, :, 1]) >= 0.0
        vx_ep = S_ep[:, :, 8]
        name = short_life_name(bname)
        lives.append(dict(
            name=name, cfg=config_group(name), cls=classify_life_end(S, er),
            gamma=float(row["args"].get("gamma", 1.0)),
            S_ep=S_ep, er=er, vx_ep=vx_ep, up90=up90,
            L_open=np.array([opening_upright_len(up90[e]) for e in range(E)], dtype=np.int32),
        ))

    print("================ 1. ANATOMY OF THE 3 STUCK-LIFE O_20_1.0 HITS ================")
    for lv in lives:
        if lv["cls"] != "on_back":
            continue
        rec = detect_onset_life(lv["vx_ep"], lv["up90"], 20, 1.0)
        if not rec["has_on"]:
            continue
        e, t = rec["ep_on"], rec["t_on"]
        vx_w = lv["vx_ep"][e, t - 19 : t + 1]
        p_w = np.degrees(np.arctan2(np.sin(lv["S_ep"][e, t - 19 : t + 1, 1]), np.cos(lv["S_ep"][e, t - 19 : t + 1, 1])))
        L = int(lv["L_open"][e])
        # Count total episodes in whole life that have any 20t upright window > 1.0
        n_eps_hit = 0
        for ee in range(len(lv["er"])):
            r_ee = detect_onset_life(lv["vx_ep"][ee : ee + 1], lv["up90"][ee : ee + 1], 20, 1.0)
            if r_ee["has_on"]:
                n_eps_hit += 1
        print(f"  {lv['name']:18s} ep={e:2d} t_on={t:2d} (win {t-19}..{t}) | L_open={L:3d} (falls {L-1-t}t after!) | "
              f"win mean_vx={vx_w.mean():+.2f}, max_vx={vx_w.max():+.2f}, pitch_deg=[{p_w.min():+.0f},{p_w.max():+.0f}] (med {np.median(p_w):+.0f}) | "
              f"ep_ret={lv['er'][e]:+.0f} | total eps w/ O20_1.0 in whole life={n_eps_hit}/100")

    print("\n================ 2. CONDITIONED ON k_elig ELIGIBLE OPENINGS (L_open >= w) WITHOUT ONSET ================")
    for dname, w, thr in [("O_20_1.0", 20, 1.0), ("O_20_1.5", 20, 1.5), ("O_50_1.0", 50, 1.0)]:
        # For each life, map onset to its eligible-opening index (0-indexed among openings with L_open >= w)
        # Note: if onset happens mid-episode (in_open=False), count how many eligible openings preceded it (treat as event at that count or note).
        recs = []
        for lv in lives:
            rec = detect_onset_life(lv["vx_ep"], lv["up90"], w, thr)
            elig_eps = np.flatnonzero(lv["L_open"] >= w)
            n_elig_tot = len(elig_eps)
            if rec["has_on"]:
                # number of eligible openings strictly before ep_on
                k_before = int(np.sum(elig_eps < rec["ep_on"]))
                on_in_elig = bool(rec["in_open"])  # if in_open, L_open[ep_on] >= w is guaranteed!
                recs.append(dict(cls=lv["cls"], cfg=lv["cfg"], has_on=True, k_on=k_before, in_elig=on_in_elig, n_tot=n_elig_tot))
            else:
                recs.append(dict(cls=lv["cls"], cfg=lv["cfg"], has_on=False, k_on=-1, in_elig=False, n_tot=n_elig_tot))
        print(f"\n  [{dname}] (L_open >= {w}) — binned by eligible-opening count k_elig:")
        print(f"    {'k_elig':8s} | {'lives_in':8s} {'elOp_risk':9s} {'d':3s} {'h/elOp (95% CI)':22s} {'Lap':7s} {'[lvl/nos/bk/br]':15s}")
        for klo, khi in [(0, 0), (1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 99)]:
            lives_in = [r for r in recs if (r["k_on"] >= klo if r["has_on"] else r["n_tot"] > klo)]
            if not lives_in:
                continue
            cc = [sum(r["cls"] == c for r in lives_in) for c in ("level", "nose_tilted", "on_back", "broken_back")]
            el_risk = 0; d_bin = 0
            for r in lives_in:
                max_k = min(khi, r["k_on"]) if r["has_on"] else min(khi, r["n_tot"] - 1)
                if max_k >= klo:
                    el_risk += (max_k - klo + 1)
                if r["has_on"] and klo <= r["k_on"] <= khi:
                    d_bin += 1
            lo, hi = clopper_pearson_ci(d_bin, el_risk) if d_bin > 0 else (0.0, clopper_pearson_ucl95(0, el_risk))
            print(f"    {klo:2d}..{khi:2d}   | {len(lives_in):8d} {el_risk:9d} {d_bin:3d} {d_bin/el_risk:.4f} [{lo:.4f},{hi:.4f}] "
                  f"{(d_bin+1)/(el_risk+2):.4f}  [{cc[0]:2d}/{cc[1]:2d}/{cc[2]:2d}/{cc[3]:1d}]")

    print("\n================ 3. EXACT SHIFTED-RAMP GAIN (RISING AT ep 10 vs ALREADY RUNNING AT ep 10) ================")
    lv_lvl = [lv for lv in lives if lv["cls"] == "level"]
    lv_bk = [lv for lv in lives if lv["cls"] == "on_back"]
    lv_on50 = [lv for lv in lives if detect_onset_life(lv["vx_ep"], lv["up90"], 50, 1.0)["has_on"]]
    lv_lvl_g99 = [lv for lv in lv_lvl if abs(lv["gamma"] - 0.99) < 1e-6]
    lv_bk_g99 = [lv for lv in lv_bk if abs(lv["gamma"] - 0.99) < 1e-6]

    for lbl, rem in [("90 eps left (ep 10..99)", 90), ("50 eps left (ep 50..99)", 50), ("10 eps left (ep 90..99)", 10)]:
        # Shifted ramp: a riser starting from scratch at ep (100-rem) earns R[0:rem], vs back earning R[100-rem:100]
        s_l = np.array([lv["er"][:rem].sum() for lv in lv_lvl])
        s_o = np.array([lv["er"][:rem].sum() for lv in lv_on50])
        s_b = np.array([lv["er"][100 - rem : 100].sum() for lv in lv_bk])
        s_lg = np.array([lv["er"][:rem].sum() for lv in lv_lvl_g99])
        s_bg = np.array([lv["er"][100 - rem : 100].sum() for lv in lv_bk_g99])
        g_l = np.median(s_l) - np.median(s_b)
        g_o = np.median(s_o) - np.median(s_b)
        g_g = np.median(s_lg) - np.median(s_bg)
        c_bk = float(np.median([lv["er"][100 - rem] for lv in lv_bk])) + 150.0  # back pay at fork - (-150 upright)
        print(f"  {lbl}: lvl[0:{rem}] med={np.median(s_l):+7.0f} vs bk[{100-rem}:100] med={np.median(s_b):+7.0f} | "
              f"shifted gap lvl={g_l:+8.0f} (on50={g_o:+8.0f}, g99={g_g:+8.0f}) | C_fork={c_bk:5.0f} -> "
              + (f"C/G = 1 in {g_l/c_bk:.0f} (on50: 1 in {g_o/c_bk:.0f}, g99: 1 in {g_g/c_bk:.0f})" if g_l > 0 else "GAIN <= 0 (NEVER PAYS!)"))


if __name__ == "__main__":
    main()
