"""Offline audit of flat-for-h-uses practice curves and early-slope prediction (cagents f30f8d03).

All 33 saved non-handover whole 100-ep v5 lives (12 settings, seed=1).
1. Whole-life curves (flagging way changes vs same-way rises) AND strictly same-way practice curves
   (u = 0, 1, ... indexing episodes spent in way w in {level, nose, back}, zero way switches):
   - For h in {1, 2, 3, 5, 10, 20}: share of flat spells that later rise lastingly, size of rise,
     and latency (lag after t+h).
   - Both (A) from start t=0 (0 -> h) and (B) first flat spell of length h anywhere with >=20 eps left.
   - Both Def 1 (primary: net<=+200 & peak-start<=+300; lasting +500) and Def 2 (alt: slope<=+25/ep,
     net<=+100, range<=400; lasting +max(1000, 25%|B|)).
2. Early slope foretelling later gain (R_end - P_now) once P_now is held fixed, via leave-one-setting-out
   (LOSO) CV across the 12 config groups at t_0 in {2, 3, 5, 10, 20}:
   - Both whole-life (all 33 lives, mixing ways) and strictly within-way (level n=20; on_back n=8).
   - Both smoothed trailing-3-ep P_now (primary) and raw r(t_0) (sensitivity).
3. Explicit census of way changes vs same-way rises AND right-censored/abandoned ways (what saved
   lives cannot tell).
"""
import glob
import math
import os
import sys
import time

import numpy as np
import torch

LEAD = "/var/tmp/oab/lead"


def short_name(dname: str) -> str:
    return (
        dname.replace("one_life_neural_v5_lives_", "")
        .replace("one_life_windows_v3_windows_v3_", "w3_")
        .replace("one_life_windows_v5_windows_v5_", "w5_")
        .replace("one_life_", "")
        .replace("_s1_std0.1", "")
    )


def config_group(name: str) -> str:
    for sfx in ("_n0", "_n1", "_n2", "_n3", "_nudge0", "_nudge1", "_nudge2", "_nudge3"):
        if name.endswith(sfx):
            return name[: -len(sfx)]
    return name


def classify_ep_ways(S: np.ndarray) -> list[str]:
    """Per-episode by-eye posture way (level: -60..+35, nose: +35..+90, back: cos<0, else other)."""
    S_ep = S[:100000].reshape(100, 1000, -1)
    ang = np.arctan2(np.sin(S_ep[:, :, 1]), np.cos(S_ep[:, :, 1]))
    deg = np.degrees(ang)
    c = np.cos(ang)
    ways = []
    for e in range(100):
        f_bk = float((c[e] < 0.0).mean())
        f_lvl = float(((deg[e] >= -60.0) & (deg[e] <= 35.0)).mean())
        f_nose = float(((deg[e] > 35.0) & (deg[e] <= 90.0)).mean())
        if f_bk >= 0.50:
            ways.append("back")
        elif f_lvl >= 0.50:
            ways.append("level")
        elif f_nose >= 0.50:
            ways.append("nose")
        else:
            ways.append("other")
    return ways


def classify_terminal_end(S: np.ndarray, er: np.ndarray) -> str:
    S80 = S[80000:100000]
    ang = np.arctan2(np.sin(S80[:, 1]), np.cos(S80[:, 1]))
    deg = np.degrees(ang)
    bk80 = float((np.cos(ang) < 0.0).mean())
    ret80 = float(er[80:100].mean())
    if bk80 >= 0.5:
        return "broken_back" if ret80 < 800.0 else "on_back"
    if float(np.median(deg)) > 35.0:
        return "nose_tilted"
    return "level"


def ols_slope(y: np.ndarray) -> float:
    n = len(y)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    xm = x - x.mean()
    return float(np.dot(xm, y - y.mean()) / max(np.dot(xm, xm), 1e-12))


def is_flat(seg: np.ndarray, def_id: int) -> bool:
    """seg has length h+1 (t .. t+h)."""
    net = float(seg[-1] - seg[0])
    peak_above = float(np.max(seg) - seg[0])
    if def_id == 1:
        return (net <= 200.0) and (peak_above <= 300.0)
    else:
        sl = ols_slope(seg)
        rng = float(np.max(seg) - np.min(seg))
        return (sl <= 25.0) and (net <= 100.0) and (rng <= 400.0)


def check_lasting_rise(r: np.ndarray, t_end_flat: int, B: float, def_id: int) -> tuple[bool, float, int | None]:
    """Check if r[t_end_flat+1:] rises lastingly above plateau level B."""
    rem = r[t_end_flat + 1 :]
    if len(rem) < 10:
        return False, float("nan"), None
    final10 = float(r[-10:].mean())
    gain = final10 - B
    thresh = 500.0 if def_id == 1 else max(1000.0, 0.25 * abs(B))
    if gain < thresh:
        return False, gain, None
    # Earliest tau > t_end_flat where 5-ep forward mean >= B + thresh and all subsequent 5-ep means >= B + 0.5*thresh
    half_th = 0.5 * thresh
    lag = None
    n = len(r)
    f5 = np.array([float(r[i : min(n, i + 5)].mean()) for i in range(n)])
    for tau in range(t_end_flat + 1, n - 4):
        if f5[tau] >= B + thresh and np.all(f5[tau : n - 4] >= B + half_th):
            lag = tau - t_end_flat
            break
    if lag is None:
        # Fallback if it only crosses near the final 5 eps
        for tau in range(t_end_flat + 1, n):
            if float(r[tau:].mean()) >= B + thresh:
                lag = tau - t_end_flat
                break
    return True, gain, lag


def eval_flat_table(curves: list[dict], Hs=(1, 2, 3, 5, 10, 20), mode="start", def_id=1, min_rem=20):
    """
    curves: list of dicts with keys: name, grp, end, r (1D array), ways (list[str] same len as r).
    mode="start": test ONLY t=0 (0 -> h).
    mode="first_any": test first t >= 0 with len(r) - 1 - (t+h) >= min_rem where r[t:t+h+1] is flat.
    """
    results = {}
    for h in Hs:
        events = []
        n_eligible = 0
        for c in curves:
            r = c["r"]
            ways = c["ways"]
            if len(r) < h + 1 + min_rem:
                continue
            n_eligible += 1
            t_found = None
            if mode == "start":
                if is_flat(r[: h + 1], def_id):
                    t_found = 0
            else:
                for t in range(0, len(r) - h - min_rem):
                    if is_flat(r[t : t + h + 1], def_id):
                        t_found = t
                        break
            if t_found is None:
                continue
            B = float(r[t_found : t_found + h + 1].mean())
            rose, gain, lag = check_lasting_rise(r, t_found + h, B, def_id)
            # Dominant way during flat spell vs final 10 eps
            flat_ways = ways[t_found : t_found + h + 1]
            end_ways = ways[-10:]
            w_flat = max(set(flat_ways), key=flat_ways.count)
            w_end = max(set(end_ways), key=end_ways.count)
            way_changed = (w_flat != w_end)
            events.append(dict(
                name=c["name"], grp=c["grp"], end=c["end"],
                t0=t_found, B=B, rose=rose, gain=gain, lag=lag,
                w_flat=w_flat, w_end=w_end, way_changed=way_changed,
            ))
        results[h] = (n_eligible, events)
    return results


def print_flat_summary(title: str, res_d1: dict, res_d2: dict, Hs=(1, 2, 3, 5, 10, 20), show_details_h=()):
    print(f"\n=== {title} ===")
    print("   h | Def1 flat/elig | Def1 rose (%) [same-way / way-chg] | gain med (rng)   | lag med (rng) || Def2 flat | Def2 rose (%) [same / chg] | gain med")
    for h in Hs:
        ne1, ev1 = res_d1[h]
        ne2, ev2 = res_d2[h]
        r1 = [e for e in ev1 if e["rose"]]
        r1_sw = [e for e in r1 if not e["way_changed"]]
        r1_wc = [e for e in r1 if e["way_changed"]]
        r2 = [e for e in ev2 if e["rose"]]
        r2_sw = [e for e in r2 if not e["way_changed"]]
        r2_wc = [e for e in r2 if e["way_changed"]]
        pct1 = f"{100*len(r1)/len(ev1):5.1f}%" if ev1 else "  n/a "
        pct2 = f"{100*len(r2)/len(ev2):5.1f}%" if ev2 else "  n/a "
        if r1:
            g1 = [e["gain"] for e in r1]
            l1 = [e["lag"] for e in r1 if e["lag"] is not None]
            g1_s = f"{np.median(g1):5.0f} ({min(g1):.0f}..{max(g1):.0f})"
            l1_s = f"{np.median(l1):4.1f} ({min(l1)}..{max(l1)})" if l1 else "n/a"
        else:
            g1_s = "       -        "; l1_s = "     -     "
        g2_s = f"{np.median([e['gain'] for e in r2]):5.0f}" if r2 else "  -  "
        print(
            f"  {h:2d} |  {len(ev1):2d}/{ne1:2d}        | {len(r1):2d}/{len(ev1):2d} ({pct1}) [{len(r1_sw):2d} / {len(r1_wc):2d}]       "
            f"| {g1_s:16s} | {l1_s:13s} ||   {len(ev2):2d}/{ne2:2d}   | {len(r2):2d}/{len(ev2):2d} ({pct2}) [{len(r2_sw):2d}/{len(r2_wc):2d}]  | {g2_s}"
        )
        if h in show_details_h and ev1:
            for e in ev1:
                tag = "RISE" if e["rose"] else "flat"
                sw = f"{e['w_flat']}->{e['w_end']}"
                print(f"       h={h:2d} {e['name']:18s} ({e['end']:11s}) t={e['t0']:2d} B={e['B']:5.0f} | {tag} gain={e['gain']:+6.0f} lag={str(e['lag']):>4s} [{sw}]")


def loso_ridge_reg(X: np.ndarray, y: np.ndarray, grps: list[str], l2: float = 1.0) -> tuple[float, float, np.ndarray]:
    """Leave-one-setting-out ridge regression (no penalty on intercept). Returns LOSO R2, RMSE, preds."""
    n = len(y)
    uniq_g = sorted(set(grps))
    preds = np.zeros(n, dtype=np.float64)
    for g in uniq_g:
        te = np.array([lg == g for lg in grps])
        tr = ~te
        mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-8
        Xtr = np.column_stack([np.ones(tr.sum()), (X[tr] - mu) / sd])
        Xte = np.column_stack([np.ones(te.sum()), (X[te] - mu) / sd])
        reg = np.full(Xtr.shape[1], l2, dtype=np.float64); reg[0] = 1e-8
        w = np.linalg.solve(Xtr.T @ Xtr + np.diag(reg), Xtr.T @ y[tr])
        preds[te] = Xte @ w
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rmse = math.sqrt(ss_res / n)
    return r2, rmse, preds


def main():
    t0 = time.time()
    paths = sorted(p for p in glob.glob(f"{LEAD}/*/life_rows.pt") if "handover" not in p)
    lives = []
    for p in paths:
        dname = os.path.basename(os.path.dirname(p))
        if any(tok in dname for tok in ("neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")):
            continue
        sn = short_name(dname); grp = config_group(sn)
        d = torch.load(p, map_location="cpu", weights_only=False)
        S = d["S"].numpy()[:100000].astype(np.float32)
        er = np.array(d["ep_returns"][:100], dtype=np.float64)
        ways = classify_ep_ways(S)
        end = classify_terminal_end(S, er)
        lives.append(dict(name=sn, grp=grp, end=end, r=er, ways=ways))

    print(f"Loaded {len(lives)} v5 lives across {len(set(l['grp'] for l in lives))} settings in {time.time()-t0:.1f}s.")

    # Build same-way practice curves (Item 3: strictly episodes in way w, zero way switches!)
    same_way_curves = {"level": [], "nose": [], "back": []}
    abandoned = []
    for l in lives:
        for w in ("level", "nose", "back"):
            idxs = [e for e, ew in enumerate(l["ways"]) if ew == w]
            if not idxs:
                continue
            r_w = l["r"][idxs]
            # Check if this way was ABANDONED (not the terminal way in ep80..99)
            term_w = "back" if l["end"] in ("on_back", "broken_back") else ("nose" if l["end"] == "nose_tilted" else "level")
            if w != term_w:
                abandoned.append((l["name"], l["end"], w, len(idxs), float(r_w.mean()), float(r_w.max()), idxs[0], idxs[-1]))
            else:
                same_way_curves[w].append(dict(
                    name=l["name"], grp=l["grp"], end=l["end"],
                    r=r_w, ways=[w] * len(r_w),
                ))

    # =========================================================================
    # PART 1: FLAT FOR h EPISODES -> LASTING RISE (WHOLE-LIFE vs SAME-WAY)
    # =========================================================================
    print("\n================ 1. FLAT FOR h EPISODES -> LASTING RISE (Def 1 primary vs Def 2 strict) ================")
    Hs = (1, 2, 3, 5, 10, 20)

    # 1A. Whole-life from start t=0 (0 -> h): shows mix of way-changes & same-way rises!
    wl_s_d1 = eval_flat_table(lives, Hs=Hs, mode="start", def_id=1, min_rem=20)
    wl_s_d2 = eval_flat_table(lives, Hs=Hs, mode="start", def_id=2, min_rem=20)
    print_flat_summary("1A. WHOLE-LIFE FROM START (t=0 -> h) [all 33 lives, way changes vs same-way separated]", wl_s_d1, wl_s_d2, Hs=Hs, show_details_h=(3, 5, 10))

    # 1B. Whole-life FIRST flat spell anywhere (t <= 79 - h)
    wl_a_d1 = eval_flat_table(lives, Hs=Hs, mode="first_any", def_id=1, min_rem=20)
    wl_a_d2 = eval_flat_table(lives, Hs=Hs, mode="first_any", def_id=2, min_rem=20)
    print_flat_summary("1B. WHOLE-LIFE FIRST FLAT SPELL ANYWHERE (>=20 eps left) [all 33 lives]", wl_a_d1, wl_a_d2, Hs=Hs, show_details_h=(10, 20))

    # 1C. Strictly SAME-WAY practice curves (Item 3: zero way switches!)
    all_sw = same_way_curves["level"] + same_way_curves["nose"] + [c for c in same_way_curves["back"] if c["end"] == "on_back"]
    sw_s_d1 = eval_flat_table(all_sw, Hs=Hs, mode="start", def_id=1, min_rem=15)
    sw_s_d2 = eval_flat_table(all_sw, Hs=Hs, mode="start", def_id=2, min_rem=15)
    print_flat_summary("1C. SAME-WAY FROM START (u=0 -> h, ZERO way changes) [32 stable-end lives: 20L, 4N, 8B]", sw_s_d1, sw_s_d2, Hs=Hs, show_details_h=(2, 3, 5))

    for wname, clist in (
        ("LEVEL same-way (n=20)", same_way_curves["level"]),
        ("NOSE  same-way (n=4)",  same_way_curves["nose"]),
        ("ON_BACK same-way (n=8)", [c for c in same_way_curves["back"] if c["end"] == "on_back"]),
        ("ALL 32 SAME-WAY pooled", all_sw),
    ):
        d1 = eval_flat_table(clist, Hs=Hs, mode="first_any", def_id=1, min_rem=15)
        d2 = eval_flat_table(clist, Hs=Hs, mode="first_any", def_id=2, min_rem=15)
        print_flat_summary(f"1D. {wname} — FIRST FLAT PLATEAU ANYWHERE (>=15 same-way uses left)", d1, d2, Hs=Hs, show_details_h=(10, 20) if "pooled" not in wname else ())

    # Also check: from start u=0, how many total episodes (0..h-1) stayed <= +200 or <= +400 (h=1 check!)
    print("\n=== 1E. STARTING-LEVEL CHECK (first h episodes ALL <= 400, same-way u=0..h-1) ===")
    for wname, clist in (("level (20)", same_way_curves["level"]), ("nose (4)", same_way_curves["nose"]), ("on_back (8)", [c for c in same_way_curves["back"] if c["end"] == "on_back"])):
        parts = []
        for h in (1, 2, 3, 5, 10):
            cnt = sum(1 for c in clist if len(c["r"]) >= h and np.all(c["r"][:h] <= 400.0))
            parts.append(f"h={h}:{cnt}/{len(clist)}")
        print(f"  {wname:12s} | " + "  ".join(parts))

    # =========================================================================
    # PART 2: DOES EARLY SLOPE FORETELL LATER GAIN ONCE PRESENT PAY IS FIXED? (LOSO)
    # =========================================================================
    print("\n================ 2. DOES EARLY SLOPE FORETELL LATER GAIN GIVEN PRESENT PAY? (LOSO across 12 settings) ================")
    print("  Target: later_gain = R_end - P_now. Compare LOSO R^2 of [P_now] vs [P_now, OLS_slope(0..t0)] (also partial r).")
    for scope_name, clist, use_smooth in (
        ("ALL 33 WHOLE LIVES (mixes ways!) [smooth P_now]",  lives, True),
        ("ALL 33 WHOLE LIVES (mixes ways!) [raw r(t0)]",     lives, False),
        ("LEVEL ONLY (n=20, same-way u)    [smooth P_now]",  same_way_curves["level"], True),
        ("LEVEL ONLY (n=20, same-way u)    [raw r(t0)]",     same_way_curves["level"], False),
        ("ON_BACK ONLY (n=8, same-way u)   [smooth P_now]",  [c for c in same_way_curves["back"] if c["end"] == "on_back"], True),
        ("UP ONLY (20L+4N, same-way u)     [smooth P_now]",  same_way_curves["level"] + same_way_curves["nose"], True),
    ):
        print(f"\n  --- {scope_name} ---")
        print("    t0 | n  grps | r_part(sl,gain|Pnow) | LOSO R2(Pnow) -> R2(Pnow+sl) [dR2]     | RMSE(Pnow)->(+sl) | r(Pnow,gain)")
        for t0_ep in (2, 3, 5, 10, 20):
            sub = [c for c in clist if len(c["r"]) >= t0_ep + 15]
            grps = [c["grp"] for c in sub]
            if len(set(grps)) < 3:
                continue
            p_now = np.array([
                float(c["r"][max(0, t0_ep - 2) : t0_ep + 1].mean()) if use_smooth else float(c["r"][t0_ep])
                for c in sub
            ], dtype=np.float64)
            sl = np.array([ols_slope(c["r"][: t0_ep + 1]) for c in sub], dtype=np.float64)
            r_end = np.array([float(c["r"][-10:].mean()) for c in sub], dtype=np.float64)
            gain = r_end - p_now

            # Partial corr of slope with gain controlling for P_now (linear)
            Xp = np.column_stack([np.ones(len(sub)), p_now])
            sl_r = sl - Xp @ np.linalg.lstsq(Xp, sl, rcond=None)[0]
            g_r = gain - Xp @ np.linalg.lstsq(Xp, gain, rcond=None)[0]
            r_part = float(np.corrcoef(sl_r, g_r)[0, 1]) if np.std(sl_r) > 1e-9 and np.std(g_r) > 1e-9 else 0.0
            r_pg = float(np.corrcoef(p_now, gain)[0, 1])

            r2_p, rmse_p, _ = loso_ridge_reg(p_now[:, None], gain, grps, l2=1.0)
            r2_ps, rmse_ps, _ = loso_ridge_reg(np.column_stack([p_now, sl]), gain, grps, l2=1.0)
            # Also check with linear+quadratic P_now vs +slope
            r2_pq, _, _ = loso_ridge_reg(np.column_stack([p_now, p_now ** 2]), gain, grps, l2=1.0)
            r2_pqs, _, _ = loso_ridge_reg(np.column_stack([p_now, p_now ** 2, sl]), gain, grps, l2=1.0)
            print(
                f"    {t0_ep:2d} | {len(sub):2d}  {len(set(grps)):2d}  |       {r_part:+.3f}          "
                f"|    {r2_p:+.3f}     ->    {r2_ps:+.3f}   [{r2_ps-r2_p:+.3f}] (q:{r2_pqs-r2_pq:+.3f}) | {rmse_p:5.0f} -> {rmse_ps:5.0f}  |   {r_pg:+.3f}"
            )

    # =========================================================================
    # PART 3: CENSORED / ABANDONED WAYS (WHAT SAVED LIVES CANNOT TELL!)
    # =========================================================================
    print("\n================ 3. RIGHT-CENSORED / ABANDONED WAYS IN THE 33 LIVES ================")
    for w in ("level", "nose", "back"):
        sub = [x for x in abandoned if x[2] == w]
        lens = [x[3] for x in sub]
        print(f"  Abandoned [{w:5s}]: {len(sub):2d} lives | eps practised before stopping: med={np.median(lens):.1f} (rng {min(lens)}..{max(lens)})" if sub else f"  Abandoned [{w:5s}]: 0 lives")
        for x in sorted(sub, key=lambda z: -z[3])[:8]:
            print(f"    {x[0]:18s} (ended {x[1]:11s}): practised {w:5s} for {x[3]:2d} eps (e{x[6]}..e{x[7]}), mean={x[4]:5.0f}, max={x[5]:5.0f}")

    # Also check: in the 8 stuck lives, how many INDIVIDUAL upright turns (not whole eps) did they ever practice?
    print("\n  Check: how many whole upright episodes (level/nose) did the 8 on_back lives EVER complete?")
    for l in lives:
        if l["end"] == "on_back":
            n_up_ep = sum(1 for w in l["ways"] if w in ("level", "nose"))
            print(f"    {l['name']:18s}: whole upright eps = {n_up_ep}/100")

    print(f"\nDone in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
