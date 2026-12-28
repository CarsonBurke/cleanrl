"""Onset of running hazard, survival, persistence, predictive belief, and break-even referee
(Lead 2217fcb0; saved lives only, meanings & blind guesses pre-registered in reply_2217_prereg.md).

Corpus: all 33 untouched non-handover 100-ep v5 lives (12 settings, seed=1, act_std=0.1).
  - level: 20, on_back: 8 (4 distinct settings), nose_tilted: 4, broken_back: 1.

Mandatory synthetic unit tests run BEFORE any real life is loaded:
  UT1: onset detector never crosses episode boundaries, detects mid-episode vs opening onset,
       and counts exact cumulative upright & eligible upright turns.
  UT2: discrete-time survival hazard on geometric constant-hazard synthetic lives with mixed
       right-censoring recovers flat true hazard + exact Clopper-Pearson upper limit.
  UT3: frailty mixture (50% fast risers, 50% stuck) produces falling pooled hazard despite
       constant per-life hazards.
"""
import glob
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import beta as beta_dist
from scipy.stats import chi2

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from small_cases_vs_escape import LEAD, short_life_name, config_group, classify_life_end
from early_upright_dropped_audit import opening_upright_len, find_settling_eps


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1-alpha) binomial CI, or one-sided upper when k==0 (using alpha for 95% UCL)."""
    if n <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def clopper_pearson_ucl95(k: int, n: int) -> float:
    """Exact one-sided 95% upper confidence limit (when k=0, equals 1 - 0.05^(1/n))."""
    if n <= 0:
        return float("nan")
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(0.95, k + 1, n - k))


def poisson_ci(k: int, exposure: float, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Poisson rate CI (k / exposure); for k=0, returns (0, one-sided 95% UCL = 2.996/exposure)."""
    if exposure <= 0:
        return float("nan"), float("nan")
    if k == 0:
        return 0.0, float(0.5 * chi2.ppf(1.0 - alpha, 2) / exposure)
    lo = float(0.5 * chi2.ppf(alpha / 2.0, 2 * k) / exposure)
    hi = float(0.5 * chi2.ppf(1.0 - alpha / 2.0, 2 * (k + 1)) / exposure)
    return lo, hi


def detect_onset_life(vx_ep: np.ndarray, up_ep: np.ndarray, w: int, thr: float) -> dict:
    """
    Find first turn (ep_on, t_on) where w contiguous strictly-upright turns [t_on-w+1..t_on]
    inside the same episode have mean vx > thr. Never crosses episode boundaries.
    Also returns exact cumulative upright turns, eligible upright turns, and opening counts.
    """
    E, T = vx_ep.shape
    L_open = np.array([opening_upright_len(up_ep[e]) for e in range(E)], dtype=np.int32)
    u_cum = 0
    u_elig_cum = 0
    m_elig_open = 0
    m_long100 = 0

    for e in range(E):
        up = up_ep[e]
        vx = vx_ep[e]
        # Compute running upright streak length within episode e
        streak = np.zeros(T, dtype=np.int32)
        cur = 0
        for t in range(T):
            if up[t]:
                cur += 1
            else:
                cur = 0
            streak[t] = cur
        elig = streak >= w  # turns completing a >=w strictly-upright window

        # Contiguous window means for windows ending at t = w-1..T-1
        cs = np.concatenate([[0.0], np.cumsum(vx, dtype=np.float64)])
        win_mean = (cs[w:] - cs[:-w]) / w  # index j corresponds to window ending at t = j + w - 1
        elig_tail = elig[w - 1 :]
        hits = np.flatnonzero(elig_tail & (win_mean > thr))

        if len(hits) > 0:
            t_on = int(hits[0] + w - 1)
            u_on = u_cum + int(up[: t_on + 1].sum())
            u_elig_on = u_elig_cum + int(elig[: t_on + 1].sum())
            in_open = bool(t_on < L_open[e])
            m_elig_this = m_elig_open + (1 if L_open[e] >= w else 0)
            m_long_this = m_long100 + (1 if L_open[e] >= 100 else 0)
            return dict(
                has_on=True, ep_on=e, t_on=t_on, in_open=in_open,
                u_risk=u_on, u_elig_risk=u_elig_on,
                m_open_risk=e + 1, m_elig_open_risk=m_elig_this, m_long100_risk=m_long_this,
                u_tot=int(up_ep.sum()),
            )
        u_cum += int(up.sum())
        u_elig_cum += int(elig.sum())
        if L_open[e] >= w:
            m_elig_open += 1
        if L_open[e] >= 100:
            m_long100 += 1

    return dict(
        has_on=False, ep_on=-1, t_on=-1, in_open=False,
        u_risk=u_cum, u_elig_risk=u_elig_cum,
        m_open_risk=E, m_elig_open_risk=m_elig_open, m_long100_risk=m_long100,
        u_tot=u_cum,
    )


def binned_turn_hazard(records: list[dict], bins: list[tuple[int, int]], use_elig: bool = False):
    """Exact discrete-time survival hazard across cumulative upright-turn bins [lo, hi] (1-indexed inclusive)."""
    out = []
    key = "u_elig_risk" if use_elig else "u_risk"
    for lo, hi in bins:
        d = 0
        t_risk = 0
        n_enter = 0
        for rec in records:
            u = rec[key]
            if u >= lo:
                n_enter += 1
                t_risk += min(u, hi) - lo + 1
                if rec["has_on"] and lo <= u <= hi:
                    d += 1
        rate = d / t_risk if t_risk > 0 else float("nan")
        ci_lo, ci_hi = poisson_ci(d, t_risk)
        out.append(dict(lo=lo, hi=hi, n_enter=n_enter, d=d, t_risk=t_risk, rate=rate, ci_lo=ci_lo, ci_hi=ci_hi))
    return out


def run_unit_tests():
    print("================ UNIT TESTS (SYNTHETIC) ================", flush=True)
    # UT1: onset detector boundary safety & exact cumulative upright/eligible counting
    E, T = 3, 100
    up = np.zeros((E, T), dtype=bool)
    vx = np.zeros((E, T), dtype=np.float32)
    up[0, :] = True; vx[0, 90:100] = 1.5  # max 20t mean inside ep 0 is 0.75 (<1.0); crossing into ep 1 would give 1.5!
    up[1, :] = True; vx[1, 0:10] = 1.5    # max 20t mean inside ep 1 is 0.75 (<1.0)
    up[2, 0:10] = True; up[2, 10] = False; up[2, 11:31] = True; vx[2, 11:31] = 1.2
    res = detect_onset_life(vx, up, w=20, thr=1.0)
    assert res["has_on"] and res["ep_on"] == 2 and res["t_on"] == 30, f"UT1 wrong onset: {res}"
    assert res["in_open"] is False, f"UT1 should be mid-ep, not opening: {res}"
    assert res["u_risk"] == 100 + 100 + 10 + 20, f"UT1 u_risk={res['u_risk']}"
    # Eligible turns: ep0 has 81 (t=19..99), ep1 has 81, ep2 has 1 (t=30) = 163
    assert res["u_elig_risk"] == 81 + 81 + 1, f"UT1 u_elig_risk={res['u_elig_risk']}"
    print(f"UT1 PASS: ep_on={res['ep_on']}, t_on={res['t_on']}, in_open={res['in_open']}, u={res['u_risk']}, u_elig={res['u_elig_risk']}", flush=True)

    # UT2: geometric constant-hazard survival + mixed censoring + exact Clopper-Pearson UCL
    rng = np.random.default_rng(42)
    N = 5000
    p_true = 0.01
    recs = []
    for i in range(N):
        censor = 50 if i < N // 2 else 100
        g = int(rng.geometric(p_true))  # 1-indexed
        if g <= censor:
            recs.append(dict(has_on=True, u_risk=g, u_elig_risk=g))
        else:
            recs.append(dict(has_on=False, u_risk=censor, u_elig_risk=censor))
    bh = binned_turn_hazard(recs, [(1, 25), (26, 50), (51, 100)])
    for b in bh:
        assert abs(b["rate"] - p_true) < 0.0015, f"UT2 hazard off: {b}"
    ucl_100 = clopper_pearson_ucl95(0, 100)
    assert abs(ucl_100 - (1.0 - 0.05 ** (1.0 / 100.0))) < 1e-12
    print(f"UT2 PASS: geometric p=0.0100 -> bins={[round(b['rate'], 4) for b in bh]}, UCL95(0/100)={ucl_100:.6f}", flush=True)

    # UT3: frailty mixture (50% p=0.05, 50% p=0) -> pooled hazard falls despite constant per-life hazards
    recs_f = []
    for i in range(N):
        if i < N // 2:
            g = int(rng.geometric(0.05))
            recs_f.append(dict(has_on=(g <= 200), u_risk=min(g, 200), u_elig_risk=min(g, 200)))
        else:
            recs_f.append(dict(has_on=False, u_risk=200, u_elig_risk=200))
    bh_f = binned_turn_hazard(recs_f, [(1, 10), (11, 50), (51, 100), (101, 200)])
    assert bh_f[0]["rate"] > 0.018 and bh_f[-1]["rate"] < 0.001, f"UT3 frailty failed: {bh_f}"
    print(f"UT3 PASS: frailty mix -> bins={[round(b['rate'], 5) for b in bh_f]} (falls monotonically)", flush=True)
    print("UNIT TESTS PASSED!\n", flush=True)


def main():
    t0 = time.perf_counter()
    run_unit_tests()

    # Load all 33 untouched non-handover 100-ep v5 lives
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
        R = row["R"].numpy()
        er = np.asarray(row["ep_returns"], dtype=np.float64)
        E = len(S) // 1000
        S_ep = S[: E * 1000].reshape(E, 1000, -1)
        R_ep = R[: E * 1000].reshape(E, 1000)
        cos_p = np.cos(S_ep[:, :, 1])
        up90 = cos_p >= 0.0
        up60 = cos_p >= 0.5
        vx_ep = S_ep[:, :, 8]
        name = short_life_name(bname)
        cls = classify_life_end(S, er)
        U_ep = up90.sum(axis=1)
        bk_frac = (~up90).mean(axis=1)
        L_open = np.array([opening_upright_len(up90[e]) for e in range(E)], dtype=np.int32)
        L_open60 = np.array([opening_upright_len(up60[e]) for e in range(E)], dtype=np.int32)
        e_set_U, e_pre_U, e_set_R, e_pre_R = find_settling_eps(U_ep, bk_frac, er)
        lives.append(dict(
            name=name, cfg=config_group(name), cls=cls,
            gamma=float(row["args"].get("gamma", 1.0)),
            E=E, S_ep=S_ep, R_ep=R_ep, er=er, vx_ep=vx_ep,
            up90=up90, up60=up60, U_ep=U_ep, bk_frac=bk_frac,
            L_open=L_open, L_open60=L_open60,
            e_set_U=e_set_U, e_pre_U=e_pre_U, e_set_R=e_set_R, e_pre_R=e_pre_R,
        ))

    assert len(lives) == 33, f"Expected 33 lives, got {len(lives)}"
    by_cls = defaultdict(list)
    for lv in lives:
        by_cls[lv["cls"]].append(lv)
    all_cfgs = sorted({lv["cfg"] for lv in lives})
    back_cfgs = sorted({lv["cfg"] for lv in by_cls["on_back"]})
    print(f"Loaded {len(lives)} lives ({len(all_cfgs)} settings): "
          + ", ".join(f"{k}={len(v)}" for k, v in sorted(by_cls.items()))
          + f" ({time.perf_counter()-t0:.1f}s)\n", flush=True)

    DEFS = [
        ("O_20_1.0",    "up90", 20, 1.0),
        ("O_20_1.5",    "up90", 20, 1.5),
        ("O_50_1.0",    "up90", 50, 1.0),
        ("O_50_1.5",    "up90", 50, 1.5),
        ("UP60_20_1.0", "up60", 20, 1.0),
        ("UP60_50_1.0", "up60", 50, 1.0),
    ]
    BINS = [(1, 100), (101, 200), (201, 350), (351, 600), (601, 1000), (1001, 2000), (2001, 5000), (5001, 100000)]

    # Compute onset records for all 33 lives under all 6 definitions
    onsets = {}
    for dname, ukey, w, thr in DEFS:
        recs = []
        for lv in lives:
            rec = detect_onset_life(lv["vx_ep"], lv[ukey], w, thr)
            rec["name"] = lv["name"]
            rec["cfg"] = lv["cfg"]
            rec["cls"] = lv["cls"]
            rec["lv"] = lv
            recs.append(rec)
        onsets[dname] = recs

    # =========================================================================
    # SECTION 1: POOLED ONSET (ALL 33 LIVES FROM BIRTH)
    # =========================================================================
    print("================ SECTION 1: ONSET OF RUNNING — ALL 33 LIVES POOLED FROM BIRTH ================")
    print(f"  {'def':12s} | {'onsets (cfg)':13s} {'in_op':6s} | {'U_risk':8s} {'rate/turn (95% CI)':24s} {'per 1k U':9s} | "
          f"{'U_elig':8s} {'rate/elig':10s} | {'M_open':6s} {'rate/open (95% CI)':22s} | {'M_elOp':6s} {'rate/elOp':9s}")
    for dname, _, w, thr in DEFS:
        recs = onsets[dname]
        k = sum(r["has_on"] for r in recs)
        k_op = sum(r["has_on"] and r["in_open"] for r in recs)
        k_cfg = len({r["cfg"] for r in recs if r["has_on"]})
        U_r = sum(r["u_risk"] for r in recs)
        Ue_r = sum(r["u_elig_risk"] for r in recs)
        Mo_r = sum(r["m_open_risk"] for r in recs)
        Meo_r = sum(r["m_elig_open_risk"] for r in recs)
        rt = k / U_r
        lo_t, hi_t = poisson_ci(k, U_r)
        ro = k / Mo_r
        lo_o, hi_o = clopper_pearson_ci(k, Mo_r)
        print(f"  {dname:12s} | {k:2d}/33 ({k_cfg:2d}/12) {k_op:2d}/{k:2d}  | {U_r:8d} {rt:.5f} [{lo_t:.5f},{hi_t:.5f}] {1000*rt:8.3f}  | "
              f"{Ue_r:8d} {k/Ue_r:10.5f} | {Mo_r:6d} {ro:.4f} [{lo_o:.4f},{hi_o:.4f}] | {Meo_r:6d} {k/Meo_r:9.4f}")

    # Binned hazard by cumulative upright turns lived U
    for dname in ["O_20_1.0", "O_20_1.5", "O_50_1.0", "O_50_1.5"]:
        recs = onsets[dname]
        print(f"\n--- 1B. Binned hazard by cumulative upright turns U [{dname}] (ALL 33 lives) ---")
        print(f"  {'U bin':13s} | {'enter':5s} {'d':3s} {'U_risk':8s} {'h/turn':9s} {'per 1k U (95% CI)':24s} | {'non-back only (enter, d, per 1k U)':35s}")
        bh_all = binned_turn_hazard(recs, BINS, use_elig=False)
        bh_nb = binned_turn_hazard([r for r in recs if r["cls"] != "on_back"], BINS, use_elig=False)
        for ba, bn in zip(bh_all, bh_nb):
            lbl = f"[{ba['lo']:4d},{ba['hi']:5d}]" if ba["hi"] < 100000 else f"[{ba['lo']:4d}+     ]"
            nb_str = f"n={bn['n_enter']:2d}, d={bn['d']:2d}, {1000*bn['rate']:6.2f}" if bn["t_risk"] > 0 else "n= 0"
            print(f"  {lbl:13s} | {ba['n_enter']:5d} {ba['d']:3d} {ba['t_risk']:8d} {ba['rate']:.6f}  "
                  f"{1000*ba['rate']:6.2f} [{1000*ba['ci_lo']:5.2f}, {1000*ba['ci_hi']:6.2f}] | {nb_str}")
        # Early vs late comparison (U in [101..600] vs U > 1000)
        e_d = sum(b["d"] for b in bh_all if 101 <= b["lo"] <= 351)
        e_t = sum(b["t_risk"] for b in bh_all if 101 <= b["lo"] <= 351)
        l_d = sum(b["d"] for b in bh_all if b["lo"] >= 1001)
        l_t = sum(b["t_risk"] for b in bh_all if b["lo"] >= 1001)
        print(f"  Trend check: U=101..600 rate={1000*e_d/e_t:.3f}/1k U ({e_d}/{e_t}) vs U>1000 rate={1000*l_d/l_t:.3f}/1k U ({l_d}/{l_t}), ratio={(e_d/e_t)/max(l_d/l_t,1e-12):.1f}x")

    print("\n--- 1C. Per-life onset listing (all 33 lives, sorted by O_20_1.0 U_on) ---")
    recs20 = onsets["O_20_1.0"]
    recs50 = {r["name"]: r for r in onsets["O_50_1.0"]}
    recs15 = {r["name"]: r for r in onsets["O_20_1.5"]}
    order = sorted(recs20, key=lambda r: (0 if r["has_on"] else 1, r["u_risk"], r["name"]))
    print(f"  {'life':20s} {'cfg':16s} {'cls':11s} | {'O20_1.0: ep(t) U_on op':24s} | {'O20_1.5: ep U_on':16s} | {'O50_1.0: ep U_on':16s}")
    for r in order:
        r15 = recs15[r["name"]]; r50 = recs50[r["name"]]
        s20 = f"ep{r['ep_on']:2d}({r['t_on']:3d}) U={r['u_risk']:5d} {'Y' if r['in_open'] else 'N'}" if r["has_on"] else f"NONE (U_tot={r['u_tot']:5d})    "
        s15 = f"ep{r15['ep_on']:2d} U={r15['u_risk']:5d}" if r15["has_on"] else f"NONE ({r15['u_tot']:5d})"
        s50 = f"ep{r50['ep_on']:2d} U={r50['u_risk']:5d}" if r50["has_on"] else f"NONE ({r50['u_tot']:5d})"
        print(f"  {r['name']:20s} {r['cfg']:16s} {r['cls']:11s} | {s20:24s} | {s15:16s} | {s50:16s}")

    # =========================================================================
    # SECTION 2: STUCK LIVES ALONE (on_back, n=8, 4 settings) + MULTI-GRANULARITY UPPER LIMITS
    # =========================================================================
    print("\n================ SECTION 2: STUCK LIVES ALONE (on_back, n=8, 4 settings) ================")
    print("  NOTE: Naive per-turn / per-opening limits assume independence; whole-life (n=8) and distinct-setting (n=4) limits are also shown.")
    for dname, ukey, w, thr in DEFS:
        recs_b = [r for r in onsets[dname] if r["cls"] == "on_back"]
        k = sum(r["has_on"] for r in recs_b)
        k_cfg = len({r["cfg"] for r in recs_b if r["has_on"]})
        U_r = sum(r["u_risk"] for r in recs_b)
        Ue_r = sum(r["u_elig_risk"] for r in recs_b)
        Mo_r = sum(r["m_open_risk"] for r in recs_b)
        Meo_r = sum(r["m_elig_open_risk"] for r in recs_b)
        Ml_r = sum(r["m_long100_risk"] for r in recs_b)
        # Also split ep 0..4 vs ep 5..99 for back lives
        U_early = sum(int(r["lv"][ukey][:5].sum()) for r in recs_b)
        U_late = sum(int(r["lv"][ukey][5:].sum()) for r in recs_b)
        # Upper bounds (exact 95% one-sided Clopper-Pearson)
        ucl_turn = clopper_pearson_ucl95(k, U_r)
        ucl_elig = clopper_pearson_ucl95(k, Ue_r)
        ucl_1k = poisson_ci(k, U_r / 1000.0)[1] if k == 0 else poisson_ci(k, U_r / 1000.0)[1]
        # Exact binomial UCL on 1000-turn blocks (floor(U_r / 1000) blocks)
        n_1k_blk = U_r // 1000
        ucl_1k_bin = clopper_pearson_ucl95(k, n_1k_blk) if n_1k_blk > 0 else float("nan")
        ucl_open = clopper_pearson_ucl95(k, Mo_r)
        ucl_elop = clopper_pearson_ucl95(k, Meo_r)
        ucl_l100 = clopper_pearson_ucl95(k, Ml_r)
        ucl_life = clopper_pearson_ucl95(k, 8)
        ucl_cfg = clopper_pearson_ucl95(k_cfg, 4)
        # Laplace & Jeffreys per opening
        lap_op = (k + 1.0) / (Mo_r + 2.0)
        jef_op = (k + 0.5) / (Mo_r + 1.0)
        print(f"\n  [{dname}] onsets = {k}/8 lives ({k_cfg}/4 settings) | U_risk={U_r} (ep0-4:{U_early}, ep5-99:{U_late}), U_elig={Ue_r}")
        if k > 0:
            hits = [r for r in recs_b if r["has_on"]]
            print("    Hits: " + ", ".join(f"{h['name']}@ep{h['ep_on']}(t={h['t_on']},U={h['u_risk']},in_op={h['in_open']})" for h in hits))
        print(f"    Per upright turn        : {k}/{U_r:5d} -> 95% UCL = {ucl_turn:.6f} (1 in {1/ucl_turn:,.0f}) | eligible ({Ue_r}): UCL = {ucl_elig:.6f} (1 in {1/ucl_elig:,.0f})")
        print(f"    Per 1,000 upright turns : {k}/{U_r/1000:.2f} ep-eq -> Poisson 95% UCL = {ucl_1k:.4f} (1 in {1/ucl_1k:.1f}) | bin({n_1k_blk} blks): {ucl_1k_bin:.4f} (1 in {1/ucl_1k_bin:.1f})")
        print(f"    Per opening (all)       : {k}/{Mo_r:3d}   -> 95% UCL = {ucl_open:.5f} (1 in {1/ucl_open:.0f}) | Laplace={lap_op:.5f}, Jeffreys={jef_op:.5f}")
        print(f"    Per opening (L>={w:2d})     : {k}/{Meo_r:3d}   -> 95% UCL = {ucl_elop:.5f} (1 in {1/ucl_elop:.0f}) | L>=100 ({Ml_r}): UCL = {ucl_l100:.4f} (1 in {1/ucl_l100:.1f})")
        print(f"    Per whole life / setting: life ({k}/8) 95% UCL = {ucl_life:.3f} (1 in {1/ucl_life:.1f}) | setting ({k_cfg}/4) 95% UCL = {ucl_cfg:.3f} (1 in {1/ucl_cfg:.1f})")

    # =========================================================================
    # SECTION 3: DOES ONSET LEAD TO LASTING RUNNING?
    # =========================================================================
    print("\n================ SECTION 3: DOES ONSET LEAD TO LASTING RUNNING? ================")
    print(f"  {'def':12s} | {'n_on':4s} | {'level (95% CI)':22s} {'nose':5s} {'back (95% CI)':21s} {'brok':4s} | {'no_on -> lvl/nos/bk/br':22s} | {'cfg: lvl/on':11s}")
    for dname, _, _, _ in DEFS:
        recs = onsets[dname]
        yes = [r for r in recs if r["has_on"]]
        no = [r for r in recs if not r["has_on"]]
        n_on = len(yes)
        c_y = {c: sum(r["cls"] == c for r in yes) for c in ("level", "nose_tilted", "on_back", "broken_back")}
        c_n = {c: sum(r["cls"] == c for r in no) for c in ("level", "nose_tilted", "on_back", "broken_back")}
        lo_l, hi_l = clopper_pearson_ci(c_y["level"], n_on)
        lo_b, hi_b = clopper_pearson_ci(c_y["on_back"], n_on)
        cfg_on = len({r["cfg"] for r in yes})
        cfg_lvl = len({r["cfg"] for r in yes if r["cls"] == "level"})
        print(f"  {dname:12s} | {n_on:4d} | {c_y['level']:2d}/{n_on:2d}={c_y['level']/n_on:.2f} [{lo_l:.2f},{hi_l:.2f}] "
              f"{c_y['nose_tilted']:2d}/{n_on:2d} {c_y['on_back']:2d}/{n_on:2d}={c_y['on_back']/n_on:.2f} [{lo_b:.2f},{hi_b:.2f}] "
              f"{c_y['broken_back']:2d}   | {c_n['level']:2d}/{c_n['nose_tilted']:2d}/{c_n['on_back']:2d}/{c_n['broken_back']:2d} (n={len(no):2d})       | {cfg_lvl:2d}/{cfg_on:2d}")
    print("\n  Non-level lives that hit O_20_1.0 onset (detail):")
    for r in onsets["O_20_1.0"]:
        if r["has_on"] and r["cls"] != "level":
            lv = r["lv"]
            ep_on = r["ep_on"]
            up_after = float((lv["bk_frac"][ep_on + 1 :] < 0.5).mean()) if ep_on + 1 < lv["E"] else float("nan")
            print(f"    {r['name']:20s} ({r['cls']:11s}): ep_on={ep_on:2d} t={r['t_on']:3d} U_on={r['u_risk']:5d} in_op={r['in_open']} | "
                  f"upright eps after onset={up_after:.2f} | last20 ret={lv['er'][80:].mean():+.0f}")

    # =========================================================================
    # SECTION 4: GIVEN k UPRIGHT OPENINGS WITHOUT ONSET, CHANCE AT NEXT OPENING
    # =========================================================================
    print("\n================ SECTION 4: GIVEN k OPENINGS WITHOUT ONSET -> CHANCE AT NEXT ================")
    for dname in ["O_20_1.0", "O_20_1.5", "O_50_1.0"]:
        recs = onsets[dname]
        w = 50 if "50" in dname else 20
        print(f"\n--- 4A. Pointwise k openings without onset [{dname}] ---")
        print(f"  {'k':3s} | {'at_risk (cfg)':13s} {'[lvl/nos/bk/br]':15s} | {'d_nxt':5s} {'h_nxt (95% CI)':22s} {'Lap':6s} {'Jef':6s} | "
              f"{'d_evr':5s} {'P_evr (95% CI)':22s} {'Lap_e':6s} | {'med L_open(k)':13s}")
        for k in [0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 75, 99]:
            at_risk = [r for r in recs if (not r["has_on"]) or (r["ep_on"] >= k)]
            n = len(at_risk)
            n_cfg = len({r["cfg"] for r in at_risk})
            cc = [sum(r["cls"] == c for r in at_risk) for c in ("level", "nose_tilted", "on_back", "broken_back")]
            d_nxt = sum(r["has_on"] and r["ep_on"] == k for r in at_risk)
            d_evr = sum(r["has_on"] and r["ep_on"] >= k for r in at_risk)
            lo_n, hi_n = clopper_pearson_ci(d_nxt, n) if d_nxt > 0 else (0.0, clopper_pearson_ucl95(0, n))
            lo_e, hi_e = clopper_pearson_ci(d_evr, n) if d_evr > 0 else (0.0, clopper_pearson_ucl95(0, n))
            l_med = float(np.median([r["lv"]["L_open"][k] for r in at_risk])) if n else float("nan")
            print(f"  {k:3d} | {n:2d} ({n_cfg:2d} cfg)   [{cc[0]:2d}/{cc[1]:2d}/{cc[2]:2d}/{cc[3]:1d}]     | "
                  f"{d_nxt:2d}/{n:2d} {d_nxt/n:.3f} [{lo_n:.3f},{hi_n:.3f}]   {(d_nxt+1)/(n+2):.3f}  {(d_nxt+0.5)/(n+1):.3f}  | "
                  f"{d_evr:2d}/{n:2d} {d_evr/n:.3f} [{lo_e:.3f},{hi_e:.3f}]   {(d_evr+1)/(n+2):.3f}  | {l_med:6.0f} turns")

        # Binned per-opening hazard across k intervals
        print(f"\n  Binned per-opening hazard [{dname}] (total opening-episodes at risk in bin):")
        print(f"    {'k bin':8s} | {'lives_in':8s} {'open_risk':9s} {'d':3s} {'h/open (95% CI)':22s} {'Lap':7s} {'Jef':7s} | {'mean L_open':11s} {'mean U_ep':9s}")
        for klo, khi in [(0, 0), (1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 99)]:
            lives_in = [r for r in recs if (not r["has_on"]) or (r["ep_on"] >= klo)]
            open_risk = 0; d_bin = 0; l_list = []; u_list = []
            for r in lives_in:
                end_e = min(khi, r["ep_on"]) if r["has_on"] else khi
                for e in range(klo, end_e + 1):
                    open_risk += 1
                    l_list.append(r["lv"]["L_open"][e])
                    u_list.append(r["lv"]["U_ep"][e])
                if r["has_on"] and klo <= r["ep_on"] <= khi:
                    d_bin += 1
            lo_b, hi_b = clopper_pearson_ci(d_bin, open_risk) if d_bin > 0 else (0.0, clopper_pearson_ucl95(0, open_risk))
            print(f"    {klo:2d}..{khi:2d}   | {len(lives_in):8d} {open_risk:9d} {d_bin:3d} {d_bin/open_risk:.4f} [{lo_b:.4f},{hi_b:.4f}] "
                  f"{(d_bin+1)/(open_risk+2):.4f}  {(d_bin+0.5)/(open_risk+1):.4f}  | {np.mean(l_list):11.1f} {np.mean(u_list):9.1f}")

        # Where data runs out
        eps_on = [r["ep_on"] for r in recs if r["has_on"]]
        us_on = [r["u_risk"] for r in recs if r["has_on"]]
        k_max_on = max(eps_on) if eps_on else -1
        u_max_on = max(us_on) if us_on else -1
        first_lt10 = next((k for k in range(100) if sum((not r["has_on"]) or r["ep_on"] >= k for r in recs) < 10), 100)
        first_only_bk = next((k for k in range(100) if all(r["cls"] == "on_back" for r in recs if (not r["has_on"]) or r["ep_on"] >= k)), 100)
        print(f"  Data-exhaustion landmarks [{dname}]: last observed onset at k={k_max_on} (U={u_max_on}) | "
              f"n_at_risk < 10 from k={first_lt10} | ONLY on_back lives left at risk from k={first_only_bk}")

    # Also Section 4B: conditioned on cumulative upright turns U without onset (O_20_1.0)
    print("\n--- 4B. Given U cumulative upright turns without onset -> chance in next 1,000 upright turns & ever [O_20_1.0] ---")
    recs = onsets["O_20_1.0"]
    print(f"  {'U_so_far':8s} | {'at_risk (cfg)':13s} {'[lvl/nos/bk/br]':15s} | {'d_next1k':8s} {'h_next1k (95% CI)':22s} | {'d_evr':5s} {'P_evr (95% CI)':22s}")
    for U0 in [0, 100, 200, 300, 500, 1000, 1500, 2000, 3000]:
        at_risk = [r for r in recs if r["u_risk"] > U0]
        n = len(at_risk)
        if n == 0:
            print(f"  {U0:8d} |  0 ( 0 cfg)")
            continue
        n_cfg = len({r["cfg"] for r in at_risk})
        cc = [sum(r["cls"] == c for r in at_risk) for c in ("level", "nose_tilted", "on_back", "broken_back")]
        d_evr = sum(r["has_on"] for r in at_risk)
        # Exposure in (U0, U0+1000]
        t_win = sum(min(r["u_risk"], U0 + 1000) - U0 for r in at_risk)
        d_win = sum(r["has_on"] and (U0 < r["u_risk"] <= U0 + 1000) for r in at_risk)
        # Per-1000-U Poisson rate in window
        r_win = d_win / (t_win / 1000.0) if t_win > 0 else float("nan")
        lo_w, hi_w = poisson_ci(d_win, t_win / 1000.0)
        lo_e, hi_e = clopper_pearson_ci(d_evr, n) if d_evr > 0 else (0.0, clopper_pearson_ucl95(0, n))
        print(f"  {U0:8d} | {n:2d} ({n_cfg:2d} cfg)   [{cc[0]:2d}/{cc[1]:2d}/{cc[2]:2d}/{cc[3]:1d}]     | "
              f"{d_win:2d}/{t_win/1000:5.1f}k {r_win:.3f} [{lo_w:.3f},{hi_w:.3f}]   | "
              f"{d_evr:2d}/{n:2d} {d_evr/n:.3f} [{lo_e:.3f},{hi_e:.3f}]")

    # =========================================================================
    # SECTION 5: EMPIRICAL AUDIT OF LEAD'S 610, 370,000, AND 1 IN 600 (AND 1 IN 70)
    # =========================================================================
    print("\n================ SECTION 5: REFEREE OF 610, 370,000, AND 1 IN 600 (EXACT SAVED RETURNS) ================")
    lv_lvl = by_cls["level"]
    lv_bk = by_cls["on_back"]
    lv_nonbk = [lv for lv in lives if lv["cls"] != "on_back"]
    lv_on20 = [r["lv"] for r in onsets["O_20_1.0"] if r["has_on"]]

    print("\n--- 5A. Actual per-episode pay trajectory of BACK vs LEVEL lives (checking 610 vs ep 10 & late cost) ---")
    for lbl, sl in [("ep 0", slice(0, 1)), ("ep 1", slice(1, 2)), ("ep 2", slice(2, 3)), ("ep 3", slice(3, 4)),
                    ("ep 5", slice(5, 6)), ("ep 10 (90 left)", slice(10, 11)), ("ep 20", slice(20, 21)),
                    ("ep 50 (50 left)", slice(50, 51)), ("ep 80-99 (last20)", slice(80, 100)), ("ep 90 (10 left)", slice(90, 91))]:
        bk_p = [lv["er"][sl].mean() for lv in lv_bk]
        lv_p = [lv["er"][sl].mean() for lv in lv_lvl]
        # Actual back-minus-upright per 1000 turns in back lives (if upright turns exist)
        up_r = [1000.0 * lv["R_ep"][sl][lv["up90"][sl]].mean() for lv in lv_bk if lv["up90"][sl].sum() > 0]
        bk_r = [1000.0 * lv["R_ep"][sl][~lv["up90"][sl]].mean() for lv in lv_bk if (~lv["up90"][sl]).sum() > 0]
        print(f"  {lbl:18s}: back ep_ret med={np.median(bk_p):+6.0f} (mean {np.mean(bk_p):+6.0f}, [{np.min(bk_p):+.0f},{np.max(bk_p):+.0f}]) | "
              f"level ep_ret med={np.median(lv_p):+6.0f} (mean {np.mean(lv_p):+6.0f}) | "
              f"1000t (bk-up) in back={np.median(bk_r)-np.median(up_r):+6.0f}")

    print("\n--- 5B. Actual remaining-life total pay sum_{e=E0..99} R_e (checking 370,000!) ---")
    print(f"  {'Horizon (eps left)':18s} | {'level med (mean)':18s} {'on20 med (mean)':18s} {'back med (mean)':18s} | "
          f"{'gap lvl-bk med(mn)':19s} {'gap on20-bk med(mn)':19s} | {'Lead steady-state':17s}")
    for E0 in [0, 2, 3, 5, 10, 50, 90]:
        rem = 100 - E0
        s_l = np.array([lv["er"][E0:100].sum() for lv in lv_lvl])
        s_o = np.array([lv["er"][E0:100].sum() for lv in lv_on20])
        s_b = np.array([lv["er"][E0:100].sum() for lv in lv_bk])
        gl_med = np.median(s_l) - np.median(s_b); gl_mn = np.mean(s_l) - np.mean(s_b)
        go_med = np.median(s_o) - np.median(s_b); go_mn = np.mean(s_o) - np.mean(s_b)
        lead_ss = rem * (5827 - 1738)
        print(f"  ep {E0:2d}..99 ({rem:3d} left) | {np.median(s_l):7.0f} ({np.mean(s_l):7.0f})  {np.median(s_o):7.0f} ({np.mean(s_o):7.0f})  "
              f"{np.median(s_b):7.0f} ({np.mean(s_b):7.0f})  | {gl_med:+8.0f} ({gl_mn:+8.0f}) {go_med:+8.0f} ({go_mn:+8.0f}) | {lead_ss:+8.0f} ({gl_med/lead_ss:.2f}x)")

    # Within-setting remaining-life pay gap (removes cross-setting bias: gamma=1 level lives score higher!)
    print("\n--- 5C. Within-setting remaining-life gap (gamma=0.99 only & exact twin families) ---")
    lvl_g99 = [lv for lv in lv_lvl if abs(lv["gamma"] - 0.99) < 1e-6]
    bk_g99 = [lv for lv in lv_bk if abs(lv["gamma"] - 0.99) < 1e-6]
    for E0 in [2, 10, 50, 90]:
        rem = 100 - E0
        sl = np.array([lv["er"][E0:100].sum() for lv in lvl_g99])
        sb = np.array([lv["er"][E0:100].sum() for lv in bk_g99])
        print(f"  gamma=0.99 ONLY (10 lvl vs 7 bk) ep {E0:2d}..99 ({rem:2d} left): "
              f"lvl med={np.median(sl):7.0f} (mean {np.mean(sl):7.0f}) vs bk med={np.median(sb):7.0f} (mean {np.mean(sb):7.0f}) | "
              f"gap med={np.median(sl)-np.median(sb):+8.0f} (mean {np.mean(sl)-np.mean(sb):+8.0f})")
    for cfg in ["v5_g99", "w5_carry1"]:
        sl = [lv for lv in lv_lvl if lv["cfg"] == cfg]
        sb = [lv for lv in lv_bk if lv["cfg"] == cfg]
        for E0 in [2, 10]:
            gl = np.mean([lv["er"][E0:100].sum() for lv in sl]) - np.mean([lv["er"][E0:100].sum() for lv in sb])
            print(f"  Twin setting {cfg:10s} ep {E0:2d}..99 ({len(sl)} lvl vs {len(sb)} bk): mean gap = {gl:+8.0f}")

    # Also check: first 10 episodes of a brand-new level life (ep 0..9) vs 10 episodes of late back life (ep 90..99)!
    # (Relevant to Lead's "1 in 70 with ten episodes left"!)
    s_l_first10 = np.array([lv["er"][0:10].sum() for lv in lv_lvl])
    s_b_last10 = np.array([lv["er"][90:100].sum() for lv in lv_bk])
    print(f"\n  10-ep reality check (for L1457 '1 in 70 with 10 eps left'):")
    print(f"    Brand-new level life's FIRST 10 eps (ep 0..9) total pay : med={np.median(s_l_first10):+7.0f} (mean {np.mean(s_l_first10):+7.0f}, max {np.max(s_l_first10):+7.0f})")
    print(f"    Settled back life's LAST 10 eps (ep 90..99) total pay   : med={np.median(s_b_last10):+7.0f} (mean {np.mean(s_b_last10):+7.0f})")
    print(f"    Even a brand-new level life's first 10 eps minus settled back's 10 eps: med={np.median(s_l_first10)-np.median(s_b_last10):+7.0f}!")

    # Compute exact revised break-even probabilities
    print("\n--- 5D. Exact break-even table (C / G) across matched timing, outcome mix, and unit ---")
    c_settle = 611.0
    c_ep10 = float(np.median([lv["er"][10] for lv in lv_bk]) - (-150.0))  # ep 10 back pay minus -150 upright standing
    c_ep10_zero = float(np.median([lv["er"][10] for lv in lv_bk]))        # vs 0-pay standing
    g_ep2_lvl = float(np.median([lv["er"][2:100].sum() for lv in lv_lvl]) - np.median([lv["er"][2:100].sum() for lv in lv_bk]))
    g_ep2_on = float(np.median([lv["er"][2:100].sum() for lv in lv_on20]) - np.median([lv["er"][2:100].sum() for lv in lv_bk]))
    g_ep10_lvl = float(np.median([lv["er"][10:100].sum() for lv in lv_lvl]) - np.median([lv["er"][10:100].sum() for lv in lv_bk]))
    g_ep10_on = float(np.median([lv["er"][10:100].sum() for lv in lv_on20]) - np.median([lv["er"][10:100].sum() for lv in lv_bk]))
    g_ep10_g99 = float(np.median([lv["er"][10:100].sum() for lv in lvl_g99]) - np.median([lv["er"][10:100].sum() for lv in bk_g99]))
    g_ep2_g99 = float(np.median([lv["er"][2:100].sum() for lv in lvl_g99]) - np.median([lv["er"][2:100].sum() for lv in bk_g99]))
    for desc, C, G in [
        ("Lead rough (ep2 cost 610 / 90*4089 steady-state)", 610.0, 368010.0),
        ("Settling ep2 (C=611 / real ep2..99 level-back all)", c_settle, g_ep2_lvl),
        ("Settling ep2 (C=611 / real ep2..99 onset-mix-back all)", c_settle, g_ep2_on),
        ("Settling ep2 (C=611 / real ep2..99 gamma=.99 level-back)", c_settle, g_ep2_g99),
        ("Ep 10 (90 left, C=ep10 bk-0 / real ep10..99 level-back)", c_ep10_zero, g_ep10_lvl),
        ("Ep 10 (90 left, C=ep10 bk-(-150) / real ep10..99 onset-mix)", c_ep10, g_ep10_on),
        ("Ep 10 (90 left, C=ep10 bk-(-150) / real ep10..99 g=.99 lvl)", c_ep10, g_ep10_g99),
        ("Ep 50 (50 left, C=1740 / actual handover med +31k; best +83k)", 1740.0, 31000.0),
        ("Ep 50 best handover (C=1740 / nudge2 +83k)", 1740.0, 83000.0),
        ("Natural 40t opening at ep2 (C=24 / real ep2..99 g=.99 lvl)", 24.4, g_ep2_g99),
    ]:
        print(f"  {desc:62s}: C={C:6.0f}, G={G:7.0f} -> C/G = {C/G:.5f} (1 in {G/C:5.0f})")

    print(f"\nDone in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
