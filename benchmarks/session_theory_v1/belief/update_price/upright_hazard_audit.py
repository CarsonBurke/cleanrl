"""Saved-lives audit: upright survival hazard, experience vs age, truncated-stretch extrapolation,
and upright speed trajectory (Lead 416c5802).

Corpus: all 33 untouched non-handover 100-ep lives of the v5 Q-critic family (12 settings, seed=1).
Meanings and blind guesses pre-registered in /var/tmp/oab/neon/reply_416c_prereg.md BEFORE running.

Includes two mandatory unit tests run BEFORE real data:
  UT1: Synthetic geometric (constant hazard h=0.05) with right-censoring at 1000 -> verifies exact
       KM hazard recovery, M1/M2 exact survival extrapolation from C=20/50 to 100/300/1000!
  UT2: Synthetic 50/50 mixture of h=0.10 and h=0.01 -> verifies pooled hazard falls sharply while
       within-stratum hazard is flat (verifying our heterogeneity/frailty stratification catches mixing!).
"""
import glob
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from small_cases_vs_escape import LEAD, short_life_name, config_group, classify_life_end

BINS = [(1, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 50), (51, 100), (101, 300), (301, 999)]
EPOCHS = [(0, 4), (5, 14), (15, 34), (35, 69), (70, 99)]
HORIZONS = (100, 300, 1000)


def extract_opening_lengths(S_ep: np.ndarray, cos_thr: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    S_ep: (E, 1000, 17).
    Returns L (E,) int in [0..1000], censored (E,) bool (True iff upright all 1000 turns).
    L is the number of consecutive upright turns from t=0: turns 0..L-1 upright; if L<1000, turn L fell.
    """
    up = np.cos(S_ep[:, :, 1]) >= cos_thr  # (E, 1000)
    E, T = up.shape
    L = np.full(E, T, dtype=np.int32)
    cens = np.ones(E, dtype=bool)
    for e in range(E):
        bad = np.where(~up[e])[0]
        if len(bad) > 0:
            L[e] = int(bad[0])
            cens[e] = False
    return L, cens


def extract_mid_stretches(S_ep: np.ndarray, cos_thr: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Extract mid-episode upright stretches starting at t > 0 after at least one non-upright turn."""
    up = np.cos(S_ep[:, :, 1]) >= cos_thr
    E, T = up.shape
    Ls, cs = [], []
    for e in range(E):
        u = up[e]
        bad = np.where(~u)[0]
        if len(bad) == 0:
            continue
        t = int(bad[0]) + 1
        while t < T:
            if u[t]:
                s0 = t
                while t < T and u[t]:
                    t += 1
                Ls.append(t - s0)
                cs.append(t == T)
            else:
                t += 1
    return np.array(Ls, dtype=np.int32), np.array(cs, dtype=bool)


def km_hazard_arrays(L: np.ndarray, cens: np.ndarray, max_k: int = 999) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For k = 1..max_k (1-indexed stored at index k-1):
      N[k-1] = count(L >= k)  (at risk of failing at transition k-1 -> k)
      D[k-1] = count((L == k) & (~cens))  (failed on transition k-1 -> k)
      h[k-1] = D[k-1] / N[k-1] (nan if N == 0)
    Note: L == 0 (failed at t=0) is rare/impossible at MuJoCo reset; we verify (L >= 1).all().
    """
    N = np.zeros(max_k, dtype=np.int64)
    D = np.zeros(max_k, dtype=np.int64)
    if len(L) > 0:
        # Vectorized bincount
        L_clip = np.clip(L, 0, max_k + 1)
        bc_all = np.bincount(L_clip, minlength=max_k + 2)
        # N(k) = sum_{j >= k} bc_all[j]
        N = np.cumsum(bc_all[::-1])[::-1][1 : max_k + 1]
        fails = L[(~cens) & (L >= 1) & (L <= max_k)]
        D = np.bincount(fails, minlength=max_k + 1)[1 : max_k + 1]
    h = np.where(N > 0, D / np.maximum(N, 1), np.nan)
    return N, D, h


def km_survival(L: np.ndarray, cens: np.ndarray, M: int) -> float:
    """Exact Kaplan-Meier S(M) = P(L >= M) = prod_{k=1}^{M-1} (1 - D(k)/N(k))."""
    if len(L) == 0:
        return float("nan")
    N, D, h = km_hazard_arrays(L, cens, max_k=M - 1)
    # Also account for any L == 0
    s0 = float((L >= 1).mean())
    valid = N > 0
    if not valid.any():
        return s0
    return float(s0 * np.prod(1.0 - D[valid] / N[valid]))


def binned_hazards(L: np.ndarray, cens: np.ndarray, bins=BINS) -> list[tuple[int, int, int, int, float]]:
    """Return list of (a, b, N_at_risk_turns, D_falls, pooled_h) for each bin [a, b]."""
    N, D, _ = km_hazard_arrays(L, cens, max_k=999)
    out = []
    for a, b in bins:
        nt = int(N[a - 1 : b].sum())
        df = int(D[a - 1 : b].sum())
        h = df / nt if nt > 0 else float("nan")
        out.append((a, b, nt, df, h))
    return out


def alike_links_forecast(L: np.ndarray, cens: np.ndarray, C: int, k0: int = 1) -> dict:
    """
    Truncate / right-censor all stretches at C turns: only (min(L, C), cens | (L > C)) is seen!
    Estimate constant per-turn hazard h_hat on k in [k0..C] (MLE under right-censoring at C):
      h_hat = sum_{k=k0}^C D_c(k) / sum_{k=k0}^C N_c(k)
    Forecast S_hat(M) for M in (100, 300, 1000):
      if k0 == 1: (1 - h_hat)^(M - 1)  (exact alike-links from turn 1)
      if k0 >  1: S_emp(C) * (1 - h_hat)^(M - C)  (post-inertia tail extrapolation)
    """
    # Strictly enforce censoring at C
    L_c = np.minimum(L, C)
    cens_c = cens | (L > C)
    # Wait: if L == C and ~cens, it fell at turn C (k = C)! If L > C, it was upright at turn C, so censored at C (does NOT fail at k=C)!
    N, D, _ = km_hazard_arrays(L_c, cens_c, max_k=C)
    # Notice: for L > C, L_c == C and cens_c == True -> contributes to N(1..C), D(k) = 0 for k=1..C!
    # Wait: for k = C, a stretch with L > C survived transition C-1 -> C! So it IS at risk at k=C and did NOT fail at k=C!
    # Double-check: L_c = min(L, C) with cens_c = (L > C) | cens.
    #   - If L = 25, C = 20: L_c = 20, cens_c = True -> N(1..20) += 1, D(1..20) += 0! (Turn 0..19 upright, turn 20 upright!)
    #   - If L = 20, ~cens, C = 20: L_c = 20, cens_c = False -> N(1..20) += 1, D(20) += 1! (Turn 0..19 upright, turn 20 fell!)
    #   - If L = 19, ~cens, C = 20: L_c = 19, cens_c = False -> N(1..19) += 1, D(19) += 1!
    # Exact!
    nt = int(N[k0 - 1 : C].sum())
    df = int(D[k0 - 1 : C].sum())
    h_hat = df / nt if nt > 0 else float("nan")
    s_C = float(np.prod(1.0 - D[N > 0] / N[N > 0])) if (N > 0).any() else 0.0
    # s_C = P(L > C) = prod_{k=1}^C (1 - D(k)/N(k))!
    preds = {}
    for M in HORIZONS:
        if not np.isfinite(h_hat):
            preds[M] = 0.0
        elif k0 == 1:
            preds[M] = float((1.0 - h_hat) ** (M - 1))
        else:
            preds[M] = float(s_C * ((1.0 - h_hat) ** max(M - 1 - C, 0)))
    return dict(h_hat=h_hat, s_C=s_C, nt=nt, df=df, preds=preds)


def fit_logistic_reg(X: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> np.ndarray:
    """Simple L2-regularized logistic regression (BFGS) for binary/fractional targets y in [0, 1]."""
    n, d = X.shape
    def loss_grad(w):
        z = np.clip(X @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Binary cross-entropy works identically for fractional targets y in [0, 1]
        ll = -np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        reg = 0.5 * l2 * float(np.sum(w[1:] ** 2))
        g = (X.T @ (p - y)) / n
        g[1:] += l2 * w[1:]
        return ll + reg, g
    res = minimize(loss_grad, np.zeros(d), jac=True, method="BFGS")
    return res.x


def run_unit_tests():
    print("================ UNIT TESTS (SYNTHETIC) ================")
    rng = np.random.default_rng(123)
    # UT1: Pure geometric (constant hazard h=0.05) with right-censoring at 1000
    n_s = 20000
    h_true = 0.05
    # L = number of upright turns before first failure (L>=1; P(L=k) = (1-h)^(k-1) * h)
    L_geo = rng.geometric(h_true, size=n_s)
    cens_geo = L_geo >= 1000
    L_geo = np.minimum(L_geo, 1000).astype(np.int32)
    bh = binned_hazards(L_geo, cens_geo)
    h_1_20 = sum(x[3] for x in bh[:4]) / sum(x[2] for x in bh[:4])
    h_21_100 = sum(x[3] for x in bh[4:7]) / sum(x[2] for x in bh[4:7])
    f20 = alike_links_forecast(L_geo, cens_geo, C=20, k0=1)
    f50 = alike_links_forecast(L_geo, cens_geo, C=50, k0=21)
    s100_true = km_survival(L_geo, cens_geo, 100)
    s100_exact = (1.0 - h_true) ** 99
    print(f"UT1 (geometric h=0.05, n={n_s}): h(1..20)={h_1_20:.4f}, h(21..100)={h_21_100:.4f} | "
          f"S(100): true={s100_true:.5f} (exact {s100_exact:.5f}), M1(C=20)={f20['preds'][100]:.5f}, M2(C=50)={f50['preds'][100]:.5f}")
    assert abs(h_1_20 - h_true) < 0.002 and abs(h_21_100 - h_true) < 0.003
    assert abs(f20["preds"][100] - s100_exact) < 0.002 and abs(f50["preds"][100] - s100_exact) < 0.002

    # UT2: 50/50 mixture of easy (h=0.01) and hard (h=0.15) starts -> pooled falls, strata flat
    L_easy = np.minimum(rng.geometric(0.01, size=10000), 1000).astype(np.int32)
    c_easy = L_easy >= 1000
    L_hard = np.minimum(rng.geometric(0.15, size=10000), 1000).astype(np.int32)
    c_hard = L_hard >= 1000
    L_mix = np.concatenate([L_easy, L_hard])
    c_mix = np.concatenate([c_easy, c_hard])
    bh_m = binned_hazards(L_mix, c_mix)
    bh_e = binned_hazards(L_easy, c_easy)
    bh_h = binned_hazards(L_hard, c_hard)
    print(f"UT2 (50/50 mix h=0.01/0.15): pooled h(1..5)={bh_m[0][4]:.4f} -> h(21..30)={bh_m[4][4]:.4f} (falls!); "
          f"easy={bh_e[0][4]:.4f}->{bh_e[4][4]:.4f}, hard={bh_h[0][4]:.4f}->{bh_h[4][4]:.4f} (flat!)")
    assert bh_m[0][4] > 2.5 * bh_m[4][4]
    assert abs(bh_e[0][4] - 0.01) < 0.003 and abs(bh_e[4][4] - 0.01) < 0.003
    assert abs(bh_h[0][4] - 0.15) < 0.010 and abs(bh_h[4][4] - 0.15) < 0.025
    print("UNIT TESTS PASSED!\n")


def print_hazard_table(label: str, L: np.ndarray, cens: np.ndarray):
    bh = binned_hazards(L, cens)
    parts = [f"{a}-{b}:{h:.4f}({df}/{nt})" if np.isfinite(h) else f"{a}-{b}:nan(0/0)" for a, b, nt, df, h in bh]
    s100 = km_survival(L, cens, 100)
    s300 = km_survival(L, cens, 300)
    s1000 = km_survival(L, cens, 1000)
    print(f"  {label:28s} (n={len(L):4d}, S100={s100:.3f}, S300={s300:.3f}, S1k={s1000:.3f}):")
    print("    " + " | ".join(parts[:5]))
    print("    " + " | ".join(parts[5:]))


def main():
    t0 = time.time()
    run_unit_tests()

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
        R_raw = D["R"].numpy()
        er = np.array(D["ep_returns"], dtype=np.float64)
        S_ep = S_raw[: n_eps * 1000].reshape(n_eps, 1000, 17)
        R_ep = R_raw[: n_eps * 1000].reshape(n_eps, 1000)
        name = short_life_name(dname)
        grp = config_group(name)
        end_cls = classify_life_end(S_raw, er)
        L90, c90 = extract_opening_lengths(S_ep, cos_thr=0.0)
        L60, c60 = extract_opening_lengths(S_ep, cos_thr=0.5)
        assert (L90 >= 1).all(), f"Found L90 == 0 in {name}"
        # Total upright turns in each episode (not just opening)
        up_ep_turns = (np.cos(S_ep[:, :, 1]) >= 0.0).sum(axis=1).astype(np.int32)
        U_cum = np.concatenate([[0], np.cumsum(up_ep_turns)[:-1]])
        # First upright running episode e_up
        e_up = None
        for e in range(n_eps):
            if (np.cos(S_ep[e, :, 1]) >= 0.0).mean() >= 0.50 and S_ep[e, :, 8].mean() >= 1.0:
                e_up = e
                break
        lives.append(dict(
            name=name, grp=grp, end_cls=end_cls, n_eps=n_eps,
            S_ep=S_ep, R_ep=R_ep, er=er, L90=L90, c90=c90, L60=L60, c60=c60,
            up_ep_turns=up_ep_turns, U_cum=U_cum, e_up=e_up,
        ))

    by_cls = defaultdict(list)
    for lv in lives:
        by_cls[lv["end_cls"]].append(lv)
    print(f"Loaded {len(lives)} lives: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(by_cls.items())) + f" ({time.time()-t0:.1f}s)\n")

    # =========================================================================
    # PART 1: HAZARD BY STRETCH AGE k, SPLIT BY GROUP, EPOCH, AND STARTING STATE
    # =========================================================================
    print("================ PART 1: HAZARD PER TURN BY STRETCH AGE k ================")
    for cls_name in ("on_back", "level", "nose_tilted"):
        L_all = np.concatenate([lv["L90"] for lv in by_cls[cls_name]])
        c_all = np.concatenate([lv["c90"] for lv in by_cls[cls_name]])
        print_hazard_table(f"{cls_name} ALL (UP90)", L_all, c_all)
        L60_all = np.concatenate([lv["L60"] for lv in by_cls[cls_name]])
        c60_all = np.concatenate([lv["c60"] for lv in by_cls[cls_name]])
        print_hazard_table(f"{cls_name} ALL (UP60)", L60_all, c60_all)

        # Turn-by-turn k=1..30 to inspect "one special link"
        N, D, h = km_hazard_arrays(L_all, c_all, max_k=30)
        print(f"  {cls_name} turn-by-turn h(k), k=1..30:")
        for row0 in (0, 10, 20):
            s = " ".join(f"{k+1:2d}:{h[k]:.3f}" if np.isfinite(h[k]) else f"{k+1:2d}:  nan" for k in range(row0, row0 + 10))
            print("    " + s)

        # Split by episode epochs
        print(f"  {cls_name} split by episode epoch:")
        for ea, eb in EPOCHS:
            Le = np.concatenate([lv["L90"][ea : eb + 1] for lv in by_cls[cls_name]])
            ce = np.concatenate([lv["c90"][ea : eb + 1] for lv in by_cls[cls_name]])
            print_hazard_table(f"  ep {ea:2d}-{eb:2d}", Le, ce)

        # Mid-episode re-upright stretches (kept separate)
        Lm = np.concatenate([extract_mid_stretches(lv["S_ep"], 0.0)[0] for lv in by_cls[cls_name]])
        cm = np.concatenate([extract_mid_stretches(lv["S_ep"], 0.0)[1] for lv in by_cls[cls_name]])
        print_hazard_table(f"{cls_name} mid-ep re-upright", Lm, cm)
        print()

    # Risen (level) split relative to own e_up (pre-escape, early post-escape, mid, settled)
    print("  level lives split relative to own first upright episode e_up:")
    for lbl, fn in [
        ("pre-escape (e < e_up)", lambda lv: np.arange(0, lv["e_up"] or 0)),
        ("early up (e_up..+9)", lambda lv: np.arange(lv["e_up"], min(lv["e_up"] + 10, lv["n_eps"]))),
        ("mid up (+10..+39)", lambda lv: np.arange(lv["e_up"] + 10, min(lv["e_up"] + 40, lv["n_eps"]))),
        ("late up (+40..end)", lambda lv: np.arange(lv["e_up"] + 40, lv["n_eps"])),
    ]:
        Ls, cs = [], []
        for lv in by_cls["level"]:
            idx = fn(lv)
            if len(idx) > 0:
                Ls.append(lv["L90"][idx]); cs.append(lv["c90"][idx])
        if Ls:
            print_hazard_table(f"  {lbl}", np.concatenate(Ls), np.concatenate(cs))

    # Heterogeneity / frailty control: split by starting state s_0 WITHIN fixed (life, settled epoch)
    print("\n--- PART 1b: STARTING-STATE FRAILTY CONTROL (fixed life & settled epoch ep 30..99) ---")
    for cls_name, ep_lo in [("on_back", 30), ("level", 10)]:
        # For each life, fit out-of-fold ridge score of s_0 -> log(L) on even/odd episodes,
        # split into easy (top half predicted L) vs hard (bottom half), and also pitch_0 / wy_0 halves!
        easy_L, easy_c, hard_L, hard_c = [], [], [], []
        p_pos_L, p_pos_c, p_neg_L, p_neg_c = [], [], [], []
        wy_pos_L, wy_pos_c, wy_neg_L, wy_neg_c = [], [], [], []
        oof_r_list = []
        for lv in by_cls[cls_name]:
            S0 = lv["S_ep"][ep_lo:, 0, :]  # (M, 17)
            Ls = lv["L90"][ep_lo:]
            cs = lv["c90"][ep_lo:]
            # Out-of-fold 2-fold linear prediction of log(L) from standardized s_0
            y = np.log(Ls.astype(np.float64))
            pred = np.zeros_like(y)
            for fold in (0, 1):
                tr = np.arange(len(y)) % 2 == fold
                te = ~tr
                mu, sd = S0[tr].mean(0), np.maximum(S0[tr].std(0), 1e-4)
                Xtr = np.column_stack([np.ones(tr.sum()), (S0[tr] - mu) / sd])
                Xte = np.column_stack([np.ones(te.sum()), (S0[te] - mu) / sd])
                w = np.linalg.solve(Xtr.T @ Xtr + 10.0 * np.eye(18), Xtr.T @ y[tr])
                pred[te] = Xte @ w
            if np.std(y) > 1e-6 and np.std(pred) > 1e-6:
                oof_r_list.append(float(np.corrcoef(pred, y)[0, 1]))
            med_p = np.median(pred)
            m_easy = pred >= med_p
            easy_L.append(Ls[m_easy]); easy_c.append(cs[m_easy])
            hard_L.append(Ls[~m_easy]); hard_c.append(cs[~m_easy])

            m_ppos = S0[:, 1] >= np.median(S0[:, 1])
            p_pos_L.append(Ls[m_ppos]); p_pos_c.append(cs[m_ppos])
            p_neg_L.append(Ls[~m_ppos]); p_neg_c.append(cs[~m_ppos])

            m_wpos = S0[:, 10] >= np.median(S0[:, 10])
            wy_pos_L.append(Ls[m_wpos]); wy_pos_c.append(cs[m_wpos])
            wy_neg_L.append(Ls[~m_wpos]); wy_neg_c.append(cs[~m_wpos])

        print(f"  [{cls_name}, ep {ep_lo}..99] OOF corr(hat_r(s0), log L): med={np.median(oof_r_list):+.3f} "
              f"(range [{min(oof_r_list):+.3f}, {max(oof_r_list):+.3f}])")
        print_hazard_table("    s0 OOF easy half", np.concatenate(easy_L), np.concatenate(easy_c))
        print_hazard_table("    s0 OOF hard half", np.concatenate(hard_L), np.concatenate(hard_c))
        print_hazard_table("    pitch_0 high half", np.concatenate(p_pos_L), np.concatenate(p_pos_c))
        print_hazard_table("    pitch_0 low  half", np.concatenate(p_neg_L), np.concatenate(p_neg_c))
        print_hazard_table("    wy_0    high half", np.concatenate(wy_pos_L), np.concatenate(wy_pos_c))
        print_hazard_table("    wy_0    low  half", np.concatenate(wy_neg_L), np.concatenate(wy_neg_c))

    # Also check SINGLE stuck life settled (v5_g99_nudge2 ep 50..99) and SINGLE transitioning risen life!
    print("\n  Single-life late settled check (zero cross-life mixing):")
    for lv in [x for x in by_cls["on_back"] if "nudge2" in x["name"] or "carry0_n0" in x["name"]]:
        print_hazard_table(f"    {lv['name']} ep50-99", lv["L90"][50:], lv["c90"][50:])

    # =========================================================================
    # PART 2: DOES HAZARD FALL WITH UPRIGHT TURNS ALREADY LIVED (EPISODE AGE HELD APART)?
    # =========================================================================
    print("\n================ PART 2: UPRIGHT TURNS ALREADY LIVED vs EPISODE AGE ================")
    for cls_name in ("on_back", "level"):
        # 2a. Within-life collinearity r(log(1+U_cum), log(1+e))
        corrs = [float(np.corrcoef(np.log1p(lv["U_cum"][1:]), np.log1p(np.arange(1, lv["n_eps"])))[0, 1]) for lv in by_cls[cls_name]]
        print(f"  [{cls_name}] within-life corr(log(1+U_cum), log(1+e)): med={np.median(corrs):.4f}, range=[{min(corrs):.4f}, {max(corrs):.4f}]")

        # 2b. Within-life fixed-effects regression of log(L_e) on log(1+U_cum) + log(1+e) (OLS + cluster SE by life)
        rows_X, rows_y, rows_g = [], [], []
        for gi, lv in enumerate(by_cls[cls_name]):
            e_arr = np.arange(1, lv["n_eps"], dtype=np.float64)
            u_arr = np.log1p(lv["U_cum"][1:].astype(np.float64))
            le_arr = np.log1p(e_arr)
            y_arr = np.log(lv["L90"][1:].astype(np.float64))
            # Demean within each life (exact life fixed effects!)
            u_dm = u_arr - u_arr.mean()
            le_dm = le_arr - le_arr.mean()
            y_dm = y_arr - y_arr.mean()
            rows_X.append(np.column_stack([u_dm, le_dm]))
            rows_y.append(y_dm)
            rows_g.append(np.full(len(y_dm), gi))
        X_fe = np.vstack(rows_X)
        y_fe = np.concatenate(rows_y)
        g_fe = np.concatenate(rows_g)
        beta = np.linalg.lstsq(X_fe, y_fe, rcond=None)[0]
        # Leave-one-life-out jackknife SE for beta
        nL = len(by_cls[cls_name])
        b_jk = []
        for gi in range(nL):
            m = g_fe != gi
            b_jk.append(np.linalg.lstsq(X_fe[m], y_fe[m], rcond=None)[0])
        b_jk = np.array(b_jk)
        se_jk = np.sqrt((nL - 1) / nL * np.sum((b_jk - b_jk.mean(0)) ** 2, axis=0))
        # Also marginal (U_cum alone, and e alone)
        b_u_only = float(np.dot(X_fe[:, 0], y_fe) / np.dot(X_fe[:, 0], X_fe[:, 0]))
        b_e_only = float(np.dot(X_fe[:, 1], y_fe) / np.dot(X_fe[:, 1], X_fe[:, 1]))
        # VIF between demeaned log(1+U_cum) and log(1+e)
        r_dm = float(np.corrcoef(X_fe[:, 0], X_fe[:, 1])[0, 1])
        vif = 1.0 / max(1.0 - r_dm ** 2, 1e-12)
        print(f"    Within-life FE log(L) ~ log(1+U_cum) + log(1+e): r_dm={r_dm:.4f} (VIF={vif:.1f})")
        print(f"      Joint:  b_U={beta[0]:+.3f} ± {se_jk[0]:.3f} (t={beta[0]/max(se_jk[0],1e-9):+.2f}), "
              f"b_e={beta[1]:+.3f} ± {se_jk[1]:.3f} (t={beta[1]/max(se_jk[1],1e-9):+.2f})")
        print(f"      Single: b_U_only={b_u_only:+.3f}, b_e_only={b_e_only:+.3f}  (positive b => LONGER stretch = LOWER hazard)")

        # 2c. Exact episode-age matched cross-life split: at fixed e bands, split lives by median U_cum(e)
        print(f"    Cross-life at EXACT fixed episode band (split by median U_cum at band start):")
        for ea, eb in [(5, 9), (10, 19), (20, 39), (50, 79)]:
            uc = np.array([lv["U_cum"][ea] for lv in by_cls[cls_name]])
            med_u = np.median(uc)
            hi_L, hi_c, lo_L, lo_c = [], [], [], []
            for lv, uval in zip(by_cls[cls_name], uc):
                if uval > med_u:
                    hi_L.append(lv["L90"][ea : eb + 1]); hi_c.append(lv["c90"][ea : eb + 1])
                else:
                    lo_L.append(lv["L90"][ea : eb + 1]); lo_c.append(lv["c90"][ea : eb + 1])
            if hi_L and lo_L:
                h_hi = binned_hazards(np.concatenate(hi_L), np.concatenate(hi_c), [(1, 999)])[0][4]
                h_lo = binned_hazards(np.concatenate(lo_L), np.concatenate(lo_c), [(1, 999)])[0][4]
                Lhi_m = float(np.median(np.concatenate(hi_L)))
                Llo_m = float(np.median(np.concatenate(lo_L)))
                print(f"      ep {ea:2d}-{eb:2d} (med U={med_u:6.0f}): high-U h={h_hi:.5f} (medL={Lhi_m:5.0f}) vs low-U h={h_lo:.5f} (medL={Llo_m:5.0f})")

        # 2d. Lag-1 shock test: regress delta_logL = log(L_{e+1}) - log(L_{e-1}) on shock_U = log(1+U_e) - 0.5*(log(1+U_{e-1})+log(1+U_{e+1}))?
        # No! Strictly causal shock: reg log(L_{e+1}) - log(L_{e-1}) on (log(1+U_e) - mean(log(1+U_{e-3..e-1})))!
        # Wait: even cleaner, causal: y = log(L_{e+1}) - mean(log(L_{e-3..e-1})), x = log(1+U_e) - mean(log(1+U_{e-3..e-1}))!
        xs_s, ys_s, gs_s = [], [], []
        for gi, lv in enumerate(by_cls[cls_name]):
            for e in range(4, lv["n_eps"] - 1):
                pre_u = np.mean(np.log1p(lv["up_ep_turns"][e - 3 : e]))
                pre_l = np.mean(np.log(lv["L90"][e - 3 : e]))
                x = math.log1p(lv["up_ep_turns"][e]) - pre_u
                y = math.log(lv["L90"][e + 1]) - pre_l
                xs_s.append(x); ys_s.append(y); gs_s.append(gi)
        xs_s, ys_s, gs_s = np.array(xs_s), np.array(ys_s), np.array(gs_s)
        slp = float(np.dot(xs_s, ys_s) / max(np.dot(xs_s, xs_s), 1e-12))
        s_jk = [float(np.dot(xs_s[gs_s != gi], ys_s[gs_s != gi]) / max(np.dot(xs_s[gs_s != gi], xs_s[gs_s != gi]), 1e-12)) for gi in range(nL)]
        s_se = float(math.sqrt((nL - 1) / nL * np.sum((np.array(s_jk) - np.mean(s_jk)) ** 2)))
        print(f"    Lag-1 causal shock test (d log L_(e+1) vs shock log(1+U_e)): slope={slp:+.3f} ± {s_se:.3f} (t={slp/max(s_se,1e-9):+.2f})\n")

    # =========================================================================
    # PART 3: HONEST EXTRAPOLATION FROM <=20 (THEN <=50) TURNS TO 100, 300, 1000
    # =========================================================================
    print("================ PART 3: HONEST TEST — <=20 AND <=50 TURNS -> S(100), S(300), S(1000) ================")
    print("Stretch survival counts across ALL openings:")
    for cls_name in ("on_back", "level", "nose_tilted"):
        L_all = np.concatenate([lv["L90"] for lv in by_cls[cls_name]])
        n_tot = len(L_all)
        cnts = {M: int((L_all >= M).sum()) for M in (20, 50, 100, 300, 1000)}
        per_life_100 = [int((lv["L90"] >= 100).sum()) for lv in by_cls[cls_name]]
        per_life_300 = [int((lv["L90"] >= 300).sum()) for lv in by_cls[cls_name]]
        per_life_1k = [int((lv["L90"] >= 1000).sum()) for lv in by_cls[cls_name]]
        print(f"  {cls_name:12s} (n_open={n_tot:4d}): >=20:{cnts[20]:4d}, >=50:{cnts[50]:4d}, "
              f">=100:{cnts[100]:4d} (per-life {per_life_100}), >=300:{cnts[300]:4d}, ==1000:{cnts[1000]:4d}")

    # Build per-life dataset (all 33 lives; evaluate on stuck vs risen separately, AND on early/transition windows ep 0..19!)
    for scope_name, ep_slice in [("ALL 100 eps per life", slice(0, 100)), ("EARLY/TRANSITION ep 0..19 per life", slice(0, 20))]:
        print(f"\n--- PART 3 SCOPE: {scope_name} ---")
        for C, k0_tail in [(20, 11), (50, 21)]:
            # Precompute truncated features & true S(M) for every life
            feats = []
            trues = {M: [] for M in HORIZONS}
            m1_preds = {M: [] for M in HORIZONS}
            m2_preds = {M: [] for M in HORIZONS}
            meta = []
            for lv in lives:
                L = lv["L90"][ep_slice]
                c = lv["c90"][ep_slice]
                f1 = alike_links_forecast(L, c, C=C, k0=1)
                f2 = alike_links_forecast(L, c, C=C, k0=k0_tail)
                # Strictly <= C observables ONLY for M3 (LOLO / LOSO)
                L_c = np.minimum(L, C)
                cens_c = c | (L > C)
                bh_c = binned_hazards(L_c, cens_c, [(1, 10), (11, C)] if C == 20 else [(1, 10), (11, 20), (21, 50)])
                h_early = bh_c[0][4] if np.isfinite(bh_c[0][4]) else 0.0
                h_mid = bh_c[1][4] if np.isfinite(bh_c[1][4]) else 0.5
                h_late = bh_c[-1][4] if np.isfinite(bh_c[-1][4]) else 0.5
                # Also mean upright speed at turns <= min(L, C) (no >C info!)
                vx_c = []
                for e_idx in range(len(L)):
                    k_end = int(min(L[e_idx], C))
                    vx_c.append(float(lv["S_ep"][ep_slice][e_idx, :k_end, 8].mean()))
                feat = np.array([1.0, f1["s_C"], math.log(max(f1["s_C"], 1e-4)), h_early, h_mid, h_late, float(np.mean(vx_c))], dtype=np.float64)
                feats.append(feat)
                meta.append((lv["name"], lv["grp"], lv["end_cls"]))
                for M in HORIZONS:
                    trues[M].append(km_survival(L, c, M))
                    m1_preds[M].append(f1["preds"][M])
                    m2_preds[M].append(f2["preds"][M])

            X_all = np.stack(feats)
            # LOLO and LOSO predictions for M3 (logistic regression on standardized <=C features, clipped to <= s_C!)
            # Wait: survival is monotone so S(M) <= S(C)! Predict conditional ratio r(M|C) = S(M)/S(C) when S(C)>0,
            # OR direct logistic S(M) capped at s_C! Direct logistic on y = S(M), capped at s_C, is super clean & zero div-by-0.
            m3_lolo = {M: np.zeros(len(lives)) for M in HORIZONS}
            m3_loso = {M: np.zeros(len(lives)) for M in HORIZONS}
            for M in HORIZONS:
                y_all = np.array(trues[M], dtype=np.float64)
                for i in range(len(lives)):
                    for mode, out_arr in [("lolo", m3_lolo[M]), ("loso", m3_loso[M])]:
                        if mode == "lolo":
                            tr = np.array([j != i for j in range(len(lives))])
                        else:
                            tr = np.array([meta[j][1] != meta[i][1] for j in range(len(lives))])
                        mu = X_all[tr, 1:].mean(0)
                        sd = np.maximum(X_all[tr, 1:].std(0), 1e-4)
                        Xtr = np.column_stack([np.ones(tr.sum()), (X_all[tr, 1:] - mu) / sd])
                        Xte = np.concatenate([[1.0], (X_all[i, 1:] - mu) / sd])
                        w = fit_logistic_reg(Xtr, y_all[tr], l2=0.5)
                        p_hat = float(1.0 / (1.0 + math.exp(-np.clip(Xte @ w, -30.0, 30.0))))
                        out_arr[i] = min(p_hat, X_all[i, 1])  # S(M) <= S(C)

            print(f"\n  Truncation C = {C} turns (M2 tail k={k0_tail}..{C}):")
            for grp_lbl, cls_set in [("STUCK (on_back, n=8)", {"on_back"}), ("RISEN (level, n=20)", {"level"}), ("TILTED (n=4)", {"nose_tilted"})]:
                idxs = [i for i, m in enumerate(meta) if m[2] in cls_set]
                print(f"    [{grp_lbl}]")
                for M in HORIZONS:
                    yt = np.array([trues[M][i] for i in idxs])
                    for mname, parr in [("M1_alike(1..C) ", m1_preds[M]), ("M2_tail(k0..C) ", m2_preds[M]),
                                        ("M3_LOLO(<=C)   ", m3_lolo[M]), ("M3_LOSO(<=C)   ", m3_loso[M])]:
                        yp = np.array([parr[i] for i in idxs])
                        err = yp - yt
                        mae = float(np.mean(np.abs(err)))
                        bias = float(np.mean(err))
                        maxe = float(np.max(np.abs(err)))
                        if mname.startswith("M1"):
                            prefix = f"      S({M:4d}) true={yt.mean():.3f} (med {np.median(yt):.3f}) | "
                        else:
                            prefix = f"      {'':28s} | "
                        print(f"{prefix}{mname}: pred={yp.mean():.3f}, bias={bias:+.3f}, MAE={mae:.3f}, max|e|={maxe:.3f}")

    # =========================================================================
    # PART 4: UPRIGHT SPEED (vx) ALONG THE STRETCH + EXTRAPOLATION FROM <=20 / <=50
    # =========================================================================
    print("\n================ PART 4: UPRIGHT SPEED (vx) AS THE STRETCH GOES ON ================")
    V_BINS = [(0, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, 299), (300, 999)]  # 0-indexed turns t
    for cls_name in ("on_back", "level", "nose_tilted"):
        print(f"\n  [{cls_name}] Pooled vx(t | upright through t):")
        parts = []
        for a, b in V_BINS:
            vals = []
            n_st = 0
            for lv in by_cls[cls_name]:
                for e in range(lv["n_eps"]):
                    if lv["L90"][e] > a:
                        end = min(b + 1, int(lv["L90"][e]))
                        vals.append(lv["S_ep"][e, a:end, 8])
                        n_st += 1
            if vals:
                vc = np.concatenate(vals)
                parts.append(f"{a}-{b}:{vc.mean():+.2f}±{vc.std():.2f}(st={n_st})")
            else:
                parts.append(f"{a}-{b}:n=0")
        print("    " + " | ".join(parts[:4]))
        print("    " + " | ".join(parts[4:]))

        # Paired within-stretch growth on FIXED surviving cohorts (eliminates survival selection!)
        for M_coh in (50, 100, 300, 1000):
            coh_vals = defaultdict(list)
            n_coh = 0
            for lv in by_cls[cls_name]:
                for e in range(lv["n_eps"]):
                    if lv["L90"][e] >= M_coh:
                        n_coh += 1
                        vx = lv["S_ep"][e, :, 8]
                        for a, b in V_BINS:
                            if b < M_coh:
                                coh_vals[(a, b)].append(float(vx[a : b + 1].mean()))
            if n_coh == 0:
                print(f"    Paired cohort L >= {M_coh:4d}: n=0 (too few!)")
            else:
                ps = [f"{a}-{b}:{np.mean(coh_vals[(a,b)]):+.2f}" for a, b in V_BINS if b < M_coh]
                print(f"    Paired cohort L >= {M_coh:4d} (n={n_coh:4d}): " + " -> ".join(ps))

        # Split risen paired cohort L==1000 by episode epoch (early vs settled)
        if cls_name == "level":
            for lbl, ea, eb in [("ep 0-9", 0, 9), ("ep 10-29", 10, 29), ("ep 50-99", 50, 99)]:
                cv = defaultdict(list)
                nc = 0
                for lv in by_cls[cls_name]:
                    for e in range(ea, min(eb + 1, lv["n_eps"])):
                        if lv["L90"][e] >= 1000:
                            nc += 1
                            vx = lv["S_ep"][e, :, 8]
                            for a, b in V_BINS:
                                cv[(a, b)].append(float(vx[a : b + 1].mean()))
                if nc > 0:
                    ps = [f"{a}-{b}:{np.mean(cv[(a,b)]):+.2f}" for a, b in V_BINS]
                    print(f"      level {lbl:8s} L==1000 (n={nc:4d}): " + " -> ".join(ps))

    # Part 4b: Honest speed extrapolation on stretches surviving to >= 300 (or >= 1000):
    # From turns 0..C-1 ONLY (C=20, then C=50), predict mean vx on [100..299] and [300..999] (LOLO & LOSO)!
    print("\n--- PART 4b: HONEST SPEED EXTRAPOLATION FROM <=20 AND <=50 TURNS (LOLO / LOSO) ---")
    for cls_name in ("on_back", "level"):
        for tgt_name, t_a, t_b, min_L in [("vx(100..299)", 100, 300, 300), ("vx(300..999)", 300, 1000, 1000)]:
            rows_meta, rows_y = [], []
            rows_X20, rows_X50 = [], []
            const20, const50 = [], []
            lin20, lin50 = [], []
            for lv in by_cls[cls_name]:
                for e in range(lv["n_eps"]):
                    if lv["L90"][e] >= min_L:
                        vx = lv["S_ep"][e, :, 8]
                        pit = lv["S_ep"][e, :, 1]
                        y = float(vx[t_a:t_b].mean())
                        rows_meta.append((lv["name"], lv["grp"]))
                        rows_y.append(y)
                        # C=20 features (turns 0..19 only)
                        v15_19 = float(vx[15:20].mean())
                        v5_9 = float(vx[5:10].mean())
                        slp20 = (v15_19 - v5_9) / 10.0
                        rows_X20.append([1.0, float(vx[:20].mean()), v15_19, slp20, float(pit[15:20].mean()), float(np.cos(pit[15:20]).mean())])
                        const20.append(v15_19)
                        # C=50 features (turns 0..49 only)
                        v40_49 = float(vx[40:50].mean())
                        v20_29 = float(vx[20:30].mean())
                        slp50 = (v40_49 - v20_29) / 20.0
                        rows_X50.append([1.0, float(vx[:50].mean()), v40_49, slp50, float(pit[40:50].mean()), float(np.cos(pit[40:50]).mean())])
                        const50.append(v40_49)
            n_st = len(rows_y)
            if n_st < 10:
                print(f"  [{cls_name}] {tgt_name}: n={n_st} surviving stretches -> TOO FEW TO TEST!")
                continue
            y_arr = np.array(rows_y)
            print(f"  [{cls_name}] {tgt_name} (n={n_st} stretches, true mean={y_arr.mean():.2f}, sd={y_arr.std():.2f}):")
            for C, Xm, c_arr in [(20, np.array(rows_X20), np.array(const20)), (50, np.array(rows_X50), np.array(const50))]:
                # Naive constant speed vx(end of C)
                ce = c_arr - y_arr
                # LOLO and LOSO ridge regression (strictly leaving out whole life / whole setting!)
                pred_lolo = np.zeros(n_st)
                pred_loso = np.zeros(n_st)
                life_names = np.array([m[0] for m in rows_meta])
                grp_names = np.array([m[1] for m in rows_meta])
                for uniq_l in np.unique(life_names):
                    te = life_names == uniq_l
                    tr = ~te
                    mu, sd = Xm[tr, 1:].mean(0), np.maximum(Xm[tr, 1:].std(0), 1e-4)
                    Xtr = np.column_stack([np.ones(tr.sum()), (Xm[tr, 1:] - mu) / sd])
                    Xte = np.column_stack([np.ones(te.sum()), (Xm[te, 1:] - mu) / sd])
                    w = np.linalg.solve(Xtr.T @ Xtr + 10.0 * np.eye(Xtr.shape[1]), Xtr.T @ y_arr[tr])
                    pred_lolo[te] = Xte @ w
                for uniq_g in np.unique(grp_names):
                    te = grp_names == uniq_g
                    tr = ~te
                    mu, sd = Xm[tr, 1:].mean(0), np.maximum(Xm[tr, 1:].std(0), 1e-4)
                    Xtr = np.column_stack([np.ones(tr.sum()), (Xm[tr, 1:] - mu) / sd])
                    Xte = np.column_stack([np.ones(te.sum()), (Xm[te, 1:] - mu) / sd])
                    w = np.linalg.solve(Xtr.T @ Xtr + 10.0 * np.eye(Xtr.shape[1]), Xtr.T @ y_arr[tr])
                    pred_loso[te] = Xte @ w
                r2_lolo = 1.0 - np.mean((pred_lolo - y_arr) ** 2) / np.var(y_arr)
                r2_loso = 1.0 - np.mean((pred_loso - y_arr) ** 2) / np.var(y_arr)
                print(f"    C={C:2d}: const vx(end) bias={ce.mean():+.2f}, MAE={np.mean(np.abs(ce)):.2f} | "
                      f"LOLO MAE={np.mean(np.abs(pred_lolo-y_arr)):.2f} (R2={r2_lolo:+.3f}) | "
                      f"LOSO MAE={np.mean(np.abs(pred_loso-y_arr)):.2f} (R2={r2_loso:+.3f})")

    print(f"\nDONE in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
