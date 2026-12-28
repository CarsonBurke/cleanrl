"""Focused follow-up checks for early_upright_dropped_audit (Lead 2ebe8782):
  1. Leave-one-setting-out (LOSO) cosine of actor moves m_ep02 - m_birth on upright openings
     (checks whether cos(dm02, back) = +0.516 is twin-inflation from carry0_n0..3 or genuine across settings).
  2. Fixed pre-fall horizons in ep 0 (t=50, 100, 148, and excluding last 20 turns before first fall):
     removes stopping-time selection on L_open(0) to test whether back lives were already slower BEFORE falling!
  3. Anatomy of ALL >=100-turn upright openings in back lives during ep 0..4 (n=14 openings across the 8 lives):
     were those 100-338t openings standing/wobbling (vx~0) or forward running?
  4. Per-life ckpt_ep05 table for all 8 back lives + UP60 sensitivity on matched-U_cum at e_pre_U.
"""
import glob
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, DEV, short_life_name, config_group, classify_life_end
from early_upright_dropped_audit import (
    best_contiguous_upright_mean,
    best_contiguous_upright_prefix,
    opening_upright_len,
    turn_at_cum_upright,
    pct_rank,
    auroc_greater,
    load_ckpt_nets,
    eval_actor_worth,
    find_settling_eps,
    prefix_upright_metrics,
)


def cos_sim(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(np.dot(u, v) / (nu * nv)) if nu > 0 and nv > 0 else float("nan")


def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)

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
        R = row["R"].numpy()
        er = np.asarray(row["ep_returns"], dtype=np.float64)
        E = len(S) // 1000
        S_ep = S[: E * 1000].reshape(E, 1000, -1)
        A_ep = A[: E * 1000].reshape(E, 1000, -1)
        R_ep = R[: E * 1000].reshape(E, 1000)
        cos_p = np.cos(S_ep[:, :, 1])
        up90 = cos_p >= 0.0
        up60 = cos_p >= 0.5
        vx_ep = S_ep[:, :, 8]
        name = short_life_name(bname)
        lives.append(dict(
            dir=d, name=name, cfg=config_group(name), cls=classify_life_end(S, er),
            gamma=float(row["args"].get("gamma", 1.0)),
            q_width=int(row["args"].get("q_width", 256)),
            act_width=int(row["args"].get("act_width", 128)),
            S_ep=S_ep, A_ep=A_ep, R_ep=R_ep, er=er,
            up90=up90, up60=up60, vx_ep=vx_ep,
            U_ep=up90.sum(axis=1), U60_ep=up60.sum(axis=1),
            bk_frac=(~up90).mean(axis=1),
            L_open=np.array([opening_upright_len(up90[e]) for e in range(E)], dtype=np.int32),
        ))
    by_cls = defaultdict(list)
    for lv in lives:
        by_cls[lv["cls"]].append(lv)

    # 1. LOSO cosine of dm02 = m_ep02 - m_birth on canonical upright opening bank
    print("================ CHK1: LOSO ACTOR-MOVE COSINES (REMOVING TWIN INFLATION) ================")
    S_bank_open = np.concatenate([lv["S_ep"][:3, :20, :].reshape(-1, 17) for lv in lives], axis=0)
    S_bank_open = S_bank_open[np.cos(S_bank_open[:, 1]) >= 0.0]
    g_rng = torch.Generator(device=DEV).manual_seed(12345)
    half_e = torch.randn(8, 6, device=DEV, generator=g_rng)
    eps_bank = torch.cat([half_e, -half_e], dim=0)

    birth_actors = {}
    for qw, aw in sorted({(lv["q_width"], lv["act_width"]) for lv in lives}):
        torch.manual_seed(1)
        _ = WorthNet(17, 6, qw).to(DEV)
        birth_actors[(qw, aw)] = ActorNet(17, 6, aw).to(DEV).eval()

    dm02 = {}
    for lv in lives:
        ba = birth_actors[(lv["q_width"], lv["act_width"])]
        with torch.no_grad():
            sb = torch.from_numpy(S_bank_open.astype(np.float32)).to(DEV)
            mb = ba.net(sb.clamp(-10.0, 10.0)).clamp(-1.0, 1.0).cpu().numpy()
        a, w, om, os_, _, _, _, _, _ = load_ckpt_nets(os.path.join(lv["dir"], "ckpt_ep02.pt"))
        m02, _, _, _ = eval_actor_worth(a, w, om, os_, S_bank_open, None, eps_bank)
        dm02[lv["name"]] = (m02 - mb).reshape(-1)

    # Setting-averaged dm02 vectors to remove twin weights
    back_cfgs = sorted({lv["cfg"] for lv in by_cls["on_back"]})
    risen_cfgs = sorted({lv["cfg"] for lv in by_cls["level"]})
    print(f"  Distinct settings: back={len(back_cfgs)} {back_cfgs}, risen={len(risen_cfgs)}")

    mean_risen_cfg = np.mean([np.mean([dm02[lv["name"]] for lv in by_cls["level"] if lv["cfg"] == c], axis=0) for c in risen_cfgs], axis=0)
    mean_back_cfg = np.mean([np.mean([dm02[lv["name"]] for lv in by_cls["on_back"] if lv["cfg"] == c], axis=0) for c in back_cfgs], axis=0)

    print("  Per-back-life LOSO cosines (excluding own setting from back mean, and own setting from risen mean):")
    loso_bb, loso_br, within_bb = [], [], []
    for lv in by_cls["on_back"]:
        v = dm02[lv["name"]]
        oth_b = [dm02[x["name"]] for x in by_cls["on_back"] if x["cfg"] != lv["cfg"]]
        same_b = [dm02[x["name"]] for x in by_cls["on_back"] if x["cfg"] == lv["cfg"] and x["name"] != lv["name"]]
        oth_r = [dm02[x["name"]] for x in by_cls["level"] if x["cfg"] != lv["cfg"]]
        cb = cos_sim(v, np.mean(oth_b, axis=0))
        cr = cos_sim(v, np.mean(oth_r, axis=0))
        cs = cos_sim(v, np.mean(same_b, axis=0)) if same_b else float("nan")
        loso_bb.append(cb); loso_br.append(cr)
        if np.isfinite(cs):
            within_bb.append(cs)
        print(f"    {lv['name']:20s} ({lv['cfg']:16s}): cos(LOSO_back)={cb:+.3f} | cos(same_cfg_back)={cs:+.3f} | cos(LOSO_risen)={cr:+.3f}")
    loso_rr = []
    for lv in by_cls["level"]:
        v = dm02[lv["name"]]
        oth_r = [dm02[x["name"]] for x in by_cls["level"] if x["cfg"] != lv["cfg"]]
        loso_rr.append(cos_sim(v, np.mean(oth_r, axis=0)))
    print(f"  SUMMARY LOSO: back->other_back med={np.median(loso_bb):+.3f} (mean={np.mean(loso_bb):+.3f}) | "
          f"same-cfg back twins mean={np.mean(within_bb):+.3f}")
    print(f"  SUMMARY LOSO: back->other_risen med={np.median(loso_br):+.3f} (mean={np.mean(loso_br):+.3f}) | "
          f"risen->other_risen med={np.median(loso_rr):+.3f} (mean={np.mean(loso_rr):+.3f})")

    # 2. Fixed pre-fall horizons in ep 0 (no stopping-time selection on L_open!)
    print("\n================ CHK2: FIXED PRE-FALL HORIZONS IN EP 0 (NO STOPPING-TIME SELECTION) ================")
    for T_fix in [50, 100, 148, 200]:
        b_b20, r_b20, b_mvx, r_mvx, b_up, r_up = [], [], [], [], [], []
        for lv in by_cls["on_back"]:
            u = lv["up90"][0, :T_fix]
            b_up.append(int(u.sum()))
            b_b20.append(best_contiguous_upright_mean(lv["vx_ep"][0, :T_fix], u, 20))
            b_mvx.append(float(lv["vx_ep"][0, :T_fix][u].mean()))
        for lv in by_cls["level"]:
            u = lv["up90"][0, :T_fix]
            r_up.append(int(u.sum()))
            r_b20.append(best_contiguous_upright_mean(lv["vx_ep"][0, :T_fix], u, 20))
            r_mvx.append(float(lv["vx_ep"][0, :T_fix][u].mean()))
        b_b20 = np.array(b_b20); r_b20 = np.array(r_b20); b_mvx = np.array(b_mvx); r_mvx = np.array(r_mvx)
        n_still_up_b = sum(lv["L_open"][0] >= T_fix for lv in by_cls["on_back"])
        n_still_up_r = sum(lv["L_open"][0] >= T_fix for lv in by_cls["level"])
        # Also restrict to lives that haven't fallen yet by T_fix
        b_b20_nf = np.array([best_contiguous_upright_mean(lv["vx_ep"][0, :T_fix], lv["up90"][0, :T_fix], 20)
                             for lv in by_cls["on_back"] if lv["L_open"][0] >= T_fix])
        r_b20_nf = np.array([best_contiguous_upright_mean(lv["vx_ep"][0, :T_fix], lv["up90"][0, :T_fix], 20)
                             for lv in by_cls["level"] if lv["L_open"][0] >= T_fix])
        print(f"  ep0 t=0..{T_fix:3d} (not-yet-fallen: bk {n_still_up_b}/8, ris {n_still_up_r}/20): "
              f"b20 bk={np.median(b_b20):+.2f} vs ris={np.median(r_b20):+.2f} (AUROC={auroc_greater(r_b20, b_b20):.3f}; "
              f"not-fallen-only bk={np.median(b_b20_nf):+.2f} vs ris={np.median(r_b20_nf):+.2f}, AUROC={auroc_greater(r_b20_nf, b_b20_nf):.3f}) | "
              f"mvx bk={np.median(b_mvx):+.2f} vs ris={np.median(r_mvx):+.2f} (AUROC={auroc_greater(r_mvx, b_mvx):.3f})")

    # Exclude last 20 turns before first fall (t=0..L_open[0]-20) to eliminate fall-approach artifact
    b_nf20, r_nf20_med = [], []
    pcts = []
    for lv in by_cls["on_back"]:
        T_c = max(20, int(lv["L_open"][0]) - 20)
        bv = best_contiguous_upright_mean(lv["vx_ep"][0, :T_c], lv["up90"][0, :T_c], 20)
        rvs = np.array([best_contiguous_upright_mean(r["vx_ep"][0, :T_c], r["up90"][0, :T_c], 20) for r in by_cls["level"]])
        b_nf20.append(bv); r_nf20_med.append(float(np.nanmedian(rvs))); pcts.append(pct_rank(bv, rvs))
    print(f"  ep0 t=0..L_open-20 (excluding 20t pre-fall): b20 bk med={np.median(b_nf20):+.2f} vs ris med={np.median(r_nf20_med):+.2f} | "
          f"pct med={np.median(pcts):.1f}%, AUROC={np.mean(1.0 - np.array(pcts)/100.0):.3f}")

    # 3. Anatomy of ALL >=100-turn upright openings in back lives during ep 0..4
    print("\n================ CHK3: ANATOMY OF ALL >=100t UPRIGHT OPENINGS IN BACK LIVES (EP 0..4) ================")
    print(f"  {'life':20s} ep  L_open | b20    b50    | vx[0:20] vx[20:50] vx[50:100] vx[100:] | R[0:100] | frac(vx>1) frac(cos>=0.5)")
    cnt = 0
    for lv in by_cls["on_back"]:
        for e in range(5):
            L = int(lv["L_open"][e])
            if L < 100:
                continue
            cnt += 1
            vx = lv["vx_ep"][e, :L]
            r = lv["R_ep"][e, :L]
            up = lv["up90"][e, :L]
            u60 = lv["up60"][e, :L]
            b20 = best_contiguous_upright_mean(vx, up, 20)
            b50 = best_contiguous_upright_mean(vx, up, 50)
            v100 = float(vx[100:].mean()) if L > 100 else float("nan")
            print(f"  {lv['name']:20s} {e:2d}  {L:4d}   | {b20:+5.2f}  {b50:+5.2f}  | "
                  f"{vx[:20].mean():+7.2f}  {vx[20:50].mean():+8.2f}  {vx[50:100].mean():+9.2f}  {v100:+8.2f} | "
                  f"{r[:100].sum():+8.1f} | {float((vx>1.0).mean()):9.3f}  {float(u60.mean()):9.3f}")
    print(f"  Total >=100t upright openings in back lives (ep 0..4): {cnt}/40 ({cnt/40:.3f})")

    # 4. Per-life ckpt_ep05 table for all 8 back lives + UP60 sensitivity on matched-U_cum at e_pre_U
    print("\n================ CHK4: PER-LIFE CKPT_EP05 FOR ALL 8 BACK LIVES ================")
    print(f"  {'life':20s} gam  n_up n_bk | rho     q_up     q_bk     Dq=up-bk  Dq/qsd | r_up5  r_bk5")
    for lv in by_cls["on_back"]:
        a, w, om, os_, rho, gam, step, aw, qw = load_ckpt_nets(os.path.join(lv["dir"], "ckpt_ep05.pt"))
        S_all = lv["S_ep"][:6].reshape(-1, 17)
        up_all = lv["up90"][:6].reshape(-1)
        _, q_all, _, _ = eval_actor_worth(a, w, om, os_, S_all, None, eps_bank)
        q_std = float(np.std(q_all))
        q_up = float(q_all[up_all].mean())
        q_bk = float(q_all[~up_all].mean())
        dq = q_up - q_bk
        u5 = lv["up90"][5]
        r_u5 = float(lv["R_ep"][5, u5].mean()) if u5.sum() else float("nan")
        r_b5 = float(lv["R_ep"][5, ~u5].mean()) if (~u5).sum() else float("nan")
        print(f"  {lv['name']:20s} {gam:.3f} {int(up_all.sum()):4d} {int((~up_all).sum()):4d} | {rho:+7.3f} {q_up:+8.2f} {q_bk:+8.2f} {dq:+9.2f} {dq/q_std:+7.2f} | {r_u5:+6.2f} {r_b5:+6.2f}")

    # UP60 sensitivity at e_pre_U
    print("\n================ CHK5: UP60 SENSITIVITY FOR MATCHED U_cum AT e_pre_U ================")
    for lv in lives:
        lv["up60_flat"] = lv["up60"].reshape(-1)
        lv["vx_flat"] = lv["vx_ep"].reshape(-1)
        lv["r_flat"] = lv["R_ep"].reshape(-1)
        lv["e_set_U"], lv["e_pre_U"], _, _ = find_settling_eps(lv["U_ep"], lv["bk_frac"], lv["er"])
    for k in ["b20", "b50", "mvx100", "f_gt1"]:
        bv, rev, ruv, pe, pu = [], [], [], [], []
        for lv in by_cls["on_back"]:
            T_b = (lv["e_pre_U"] + 1) * 1000
            U60_b = int(lv["up60_flat"][:T_b].sum())
            mb = prefix_upright_metrics(lv["vx_flat"], lv["r_flat"], lv["up60_flat"], T_b)
            mre = [prefix_upright_metrics(r["vx_flat"], r["r_flat"], r["up60_flat"], T_b)[k] for r in by_cls["level"]]
            mru = [prefix_upright_metrics(r["vx_flat"], r["r_flat"], r["up60_flat"], turn_at_cum_upright(r["up60_flat"], U60_b))[k] for r in by_cls["level"]]
            mre, mru = np.array(mre, float), np.array(mru, float)
            bv.append(mb[k]); rev.append(float(np.nanmedian(mre))); ruv.append(float(np.nanmedian(mru)))
            pe.append(pct_rank(mb[k], mre)); pu.append(pct_rank(mb[k], mru))
        bv, rev, ruv, pe, pu = map(np.array, (bv, rev, ruv, pe, pu))
        g_ep = float(np.nanmedian(rev - bv)); g_u = float(np.nanmedian(ruv - bv))
        print(f"  UP60 {k:7s}: bk={np.nanmedian(bv):+.3f} | ris(ep)={np.nanmedian(rev):+.3f} (pct={np.nanmedian(pe):4.1f}%, AUC={np.nanmean(1-pe/100):.3f}) | "
              f"ris(U60)={np.nanmedian(ruv):+.3f} (pct={np.nanmedian(pu):4.1f}%, AUC={np.nanmean(1-pu/100):.3f}) | closed={100*(1-g_u/g_ep):+.1f}%")

    print(f"\nDone in {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
