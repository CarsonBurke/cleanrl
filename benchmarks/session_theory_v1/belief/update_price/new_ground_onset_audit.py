"""New-ground onset audit: coverage (a) & log-det information (b) vs turns, openings, and log(turns) null
(Lead 5fba8d83; saved lives only, meanings, scaling, radii, ridges, MDEs, and blind guesses
pre-registered in /var/tmp/oab/neon/reply_5fba_prereg.md BEFORE running).

Corpus: all 33 untouched non-handover 100-ep v5 lives (12 settings, seed=1, act_std=0.1).
Onsets: O_50_1.0 (25/33, 0 back), O_20_1.5 (25/33, 0 back), O_20_1.0 (28/33, 3 transient back).
Strict cutoff: every clock counts ONLY upright rows strictly BEFORE the onset window starts (t < t_start).

Mandatory synthetic unit tests run BEFORE any real life is loaded:
  UT1: exact online rank-1 Sherman-Morrison 0.5*logdet(I + X'X/lam) matches slogdet to <1e-10,
       and exact pairwise-min-distance coverage matches O(N^2) brute-force reference to 0 diffs.
  UT2: homogeneous Poisson onset in clock X produces Uniform(0,1) rescaled TTT exposures
       (Z_Lap ~ 0, Weibull k ~ 1, G^2 small) while a 5x falling hazard yields Z_Lap << -2, k < 1.
  UT3: synthetic log-compression trap: if true hazard is constant in turns U, transforming to log(1+U)
       produces a strongly RISING hazard (Z_Lap >> 0); if true hazard falls like 1/(c+U), log(1+U/c)
       is EXACTLY flat (Z_Lap ~ 0, k ~ 1) — verifying why beating L_c is the exact right null!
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
from scipy.stats import chi2, kstest

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from cleanrl.one_life_neural_v5_lives import WorthNet
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, DEV, short_life_name, config_group, classify_life_end
from onset_hazard_audit import detect_onset_life


@torch.no_grad()
def exact_coverage_indicators(Z_np: np.ndarray, radii: tuple[float, ...]) -> dict[float, np.ndarray]:
    """
    Z_np: (N, D) standardized upright rows in chronological order.
    For each row t, computes exact min_{j < t} ||Z[t] - Z[j]||_2 / sqrt(D) on GPU in blocks,
    and returns boolean indicator arrays (N,) of rows farther than r from ALL earlier rows.
    """
    N, D = Z_np.shape
    if N == 0:
        return {r: np.zeros(0, dtype=np.bool_) for r in radii}
    Z = torch.from_numpy(Z_np.astype(np.float32)).to(DEV)
    inv_d = 1.0 / float(D)
    min_d = np.full(N, float("inf"), dtype=np.float32)
    BLK = 2048
    for i0 in range(0, N, BLK):
        i1 = min(N, i0 + BLK)
        zi = Z[i0:i1]  # (B, D)
        # Distances to ALL rows [0 : i1]
        d2 = torch.cdist(zi, Z[:i1], p=2.0).pow(2) * inv_d  # (B, i1)
        # Mask out j >= global_i (i.e. current and future rows)
        rows = torch.arange(i0, i1, device=DEV)[:, None]
        cols = torch.arange(0, i1, device=DEV)[None, :]
        d2 = d2.masked_fill(cols >= rows, float("inf"))
        md = d2.min(dim=1).values.sqrt().cpu().numpy()
        min_d[i0:i1] = md
    min_d[0] = float("inf")  # first row is always new!
    return {r: (min_d > r) for r in radii}


def exact_logdet_increments_f64(Phi_np: np.ndarray, lam: float) -> np.ndarray:
    """
    Exact sequential 0.5 * log det(I + (1/lam) sum_{j<=t} phi_j phi_j') increments in float64
    via exact Sherman-Morrison update P_t = P_{t-1} - (P phi)(P phi)' / (1 + phi' P phi),
    where P_0 = (1/lam) I.
    Complexity O(N * D^2): for N=4000, D=256 on GPU float64, runs in ~0.04s!
    """
    N, D = Phi_np.shape
    if N == 0:
        return np.zeros(0, dtype=np.float64)
    Phi = torch.from_numpy(Phi_np.astype(np.float64)).to(DEV)
    P = (1.0 / float(lam)) * torch.eye(D, device=DEV, dtype=torch.float64)
    inc = torch.empty(N, device=DEV, dtype=torch.float64)
    # Process one row at a time with GPU float64 BLAS (D=24 or 256 -> tiny & bit-accurate!)
    # For D=256 and N=4000, block-Woodbury (B=64) is 20x faster AND still gives exact per-step increments?
    # Wait: inside a block of B=32, sequential loop of 32 is identical; even pure Python loop of 4000 is ~0.08s on GPU?
    # Let's check: block-Cholesky of exact B=64 Gram gives exact per-row logdet increments via Cholesky diag!
    # Wait: let's verify! Let S_0 = I + M_{t0}, and within a block B of rows Phi_blk (B, D):
    #   G = I_B + Phi_blk @ P @ Phi_blk.T  (B x B SPD matrix!)
    #   Let L = cholesky(G) (lower triangular B x B).
    #   THEOREM: For EVERY row b = 0..B-1 in the block, the exact sequential increment is:
    #     0.5 * log(det(G_{:b+1,:b+1}) / det(G_{:b,:b})) = log(L[b, b])!!
    #   AND the exact block Woodbury update of P after the whole block is:
    #     W = solve_triangular(L, Phi_blk @ P, upper=False)  (B x D)
    #     P <- P - W.T @ W!!
    # WHOA!! That is 100% BIT-EXACT (to float64 rounding ~1e-13) AND 50x faster than rank-1 loop!!
    BLK = 64
    eye_cache = {}
    for i0 in range(0, N, BLK):
        i1 = min(N, i0 + BLK)
        B = i1 - i0
        if B not in eye_cache:
            eye_cache[B] = torch.eye(B, device=DEV, dtype=torch.float64)
        X = Phi[i0:i1]            # (B, D)
        XP = X @ P                # (B, D)
        G = eye_cache[B] + XP @ X.T  # (B, B) SPD
        L = torch.linalg.cholesky(G)
        inc[i0:i1] = torch.log(torch.diagonal(L))
        W = torch.linalg.solve_triangular(L, XP, upper=False)  # (B, D)
        P = P - W.T @ W
        # Symmetrize to prevent float64 drift over thousands of steps
        P = 0.5 * (P + P.T)
    return inc.cpu().numpy()


def evaluate_clock_flatness(X_vals: np.ndarray, has_on: np.ndarray) -> dict:
    """
    Scale-free exact time-rescaling (TTT) + 4-equal-exposure-quartile deviance + Weibull shape k
    for survival times X_vals (>= 0) with event indicator has_on (bool).
    """
    X = np.asarray(X_vals, dtype=np.float64)
    ev = np.asarray(has_on, dtype=bool)
    n_on = int(ev.sum())
    E_tot = float(np.sum(X))
    if n_on < 2 or E_tot <= 0:
        return dict(n_on=n_on, E_tot=E_tot, u_bar=float("nan"), Z_Lap=float("nan"),
                    D_KS=float("nan"), p_KS=float("nan"), Q_cnt=(0, 0, 0, 0),
                    G2=float("nan"), p_G2=float("nan"), Q1_Q4=float("nan"),
                    k_weib=float("nan"), LRT_weib=float("nan"))

    # Exact cumulative population exposure E(x) = sum_i min(X_i, x) at each onset event X_j
    ev_X = np.sort(X[ev])
    E_at_ev = np.array([float(np.sum(np.minimum(X, x))) for x in ev_X], dtype=np.float64)
    u = E_at_ev / E_tot  # Under constant hazard, exact i.i.d. Uniform(0,1) order stats!
    u = np.clip(u, 0.0, 1.0)

    u_bar = float(np.mean(u))
    Z_Lap = float((u_bar - 0.5) * math.sqrt(12.0 * n_on))
    ks_res = kstest(u, "uniform")
    D_KS, p_KS = float(ks_res.statistic), float(ks_res.pvalue)

    # 4 equal-exposure quartile bins: [0, .25), [.25, .5), [.5, .75), [.75, 1.0]
    q_cnt = [
        int(np.sum(u < 0.25)),
        int(np.sum((u >= 0.25) & (u < 0.50))),
        int(np.sum((u >= 0.50) & (u < 0.75))),
        int(np.sum(u >= 0.75)),
    ]
    exp_q = n_on / 4.0
    G2 = 2.0 * sum(c * math.log(c / exp_q) for c in q_cnt if c > 0)
    p_G2 = float(1.0 - chi2.cdf(G2, df=3))
    q1_q4 = float(q_cnt[0] / q_cnt[3]) if q_cnt[3] > 0 else float("inf")

    # Weibull MLE: S(x) = exp(-(x / scale)^k), profile out scale!
    # For fixed k > 0, optimal scale^k = sum(X^k) / n_on.
    # Profile log-likelihood: LL(k) = n_on * log(k) + (k - 1) * sum_{ev} log(X) - n_on * log(sum(X^k) / n_on) - n_on
    # Guard any X == 0 with tiny eps = 1e-9 * median(X[X>0])
    pos = X[X > 0]
    eps = 1e-9 * float(np.median(pos)) if len(pos) > 0 else 1e-9
    Xp = np.maximum(X, eps)
    log_Xp = np.log(Xp)
    sum_log_ev = float(np.sum(log_Xp[ev]))

    def prof_ll(log_k):
        k = math.exp(float(log_k))
        # Use log-sum-exp for stability: log(sum Xp^k)
        lk = k * log_Xp
        m = float(np.max(lk))
        log_sum = m + math.log(float(np.sum(np.exp(lk - m))))
        return n_on * math.log(k) + (k - 1.0) * sum_log_ev - n_on * (log_sum - math.log(n_on)) - n_on

    ll_exp = prof_ll(0.0)
    res_w = minimize(lambda lk: -prof_ll(lk[0]), x0=[0.0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8})
    k_hat = math.exp(float(res_w.x[0]))
    ll_w = -float(res_w.fun)
    lrt_w = max(0.0, 2.0 * (ll_w - ll_exp))

    return dict(
        n_on=n_on, E_tot=E_tot, u_bar=u_bar, Z_Lap=Z_Lap,
        D_KS=D_KS, p_KS=p_KS, Q_cnt=tuple(q_cnt),
        G2=G2, p_G2=p_G2, Q1_Q4=q1_q4,
        k_weib=k_hat, LRT_weib=lrt_w,
    )


def loso_concordance(score: np.ndarray, time_ev: np.ndarray, has_ev: np.ndarray, cfgs: list[str], n_boot: int = 500) -> tuple[float, float, int]:
    """
    Strictly between-setting (LOSO) concordance P(score_i > score_j | cfg_i != cfg_j, i hits onset strictly before j).
    For ties in score: +0.5. Also computes setting-cluster bootstrap SE!
    """
    n = len(score)
    num = 0.0
    den = 0
    # Store pair outcomes keyed by (cfg_i, cfg_j) for fast cluster bootstrap
    uniq_cfgs = sorted(set(cfgs))
    cfg_to_idx = {c: idx for idx, c in enumerate(uniq_cfgs)}
    c_idx = np.array([cfg_to_idx[c] for c in cfgs], dtype=np.int32)
    C = len(uniq_cfgs)
    pair_num = np.zeros((C, C), dtype=np.float64)
    pair_den = np.zeros((C, C), dtype=np.float64)

    for i in range(n):
        if not has_ev[i] or not np.isfinite(score[i]):
            continue
        for j in range(n):
            if c_idx[i] == c_idx[j] or not np.isfinite(score[j]):
                continue
            # Comparable iff i has event strictly before j's event/censoring time (or j is censored at >= time_ev[i])
            if (has_ev[j] and time_ev[i] < time_ev[j]) or ((not has_ev[j]) and time_ev[i] <= time_ev[j]):
                den += 1
                pair_den[c_idx[i], c_idx[j]] += 1.0
                if score[i] > score[j]:
                    num += 1.0
                    pair_num[c_idx[i], c_idx[j]] += 1.0
                elif score[i] == score[j]:
                    num += 0.5
                    pair_num[c_idx[i], c_idx[j]] += 0.5
    if den == 0:
        return float("nan"), float("nan"), 0
    c_val = num / den
    rng = np.random.default_rng(123)
    boots = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, C, size=C), minlength=C).astype(np.float64)
        # Reweight between-distinct-setting pairs: w[a]*w[b] for a != b (already 0 on diagonal)
        W = np.outer(w, w)
        bd = float(np.sum(W * pair_den))
        if bd > 0:
            boots.append(float(np.sum(W * pair_num) / bd))
    se = float(np.std(boots, ddof=1)) if len(boots) > 10 else float("nan")
    return c_val, se, den


def run_unit_tests():
    print("================ UNIT TESTS (SYNTHETIC) ================", flush=True)
    rng = np.random.default_rng(7)
    # UT1: block-Cholesky logdet matches exact slogdet to <1e-10 & exact coverage matches brute force
    N, D = 300, 32
    Phi = rng.normal(size=(N, D))
    lam = 1.7
    inc = exact_logdet_increments_f64(Phi, lam)
    cs = np.cumsum(inc)
    # Verify at checkpoints t=1, 31, 64, 100, 299
    max_err = 0.0
    for t in [1, 31, 64, 100, 299]:
        M = np.eye(D) + (Phi[: t + 1].T @ Phi[: t + 1]) / lam
        _, ld = np.linalg.slogdet(M)
        max_err = max(max_err, abs(cs[t] - 0.5 * ld))
    assert max_err < 1e-10, f"UT1 logdet err={max_err}"
    # Brute-force coverage verification
    Z = rng.normal(size=(120, 10)).astype(np.float32)
    cov = exact_coverage_indicators(Z, (0.8, 1.4))
    for r in (0.8, 1.4):
        bf = np.ones(120, dtype=bool)
        for t in range(1, 120):
            dists = np.sqrt(np.mean((Z[:t] - Z[t]) ** 2, axis=1))
            bf[t] = np.min(dists) > r
        assert np.array_equal(cov[r], bf), f"UT1 coverage mismatch at r={r}"
    print(f"UT1 PASS: block-Cholesky logdet max_err={max_err:.2e} (<1e-10); exact coverage 0 diffs vs brute force", flush=True)

    # UT2: TTT flatness on constant hazard vs falling hazard
    N_syn = 2000
    x_const = rng.exponential(scale=10.0, size=N_syn)
    censor = rng.uniform(5.0, 25.0, size=N_syn)
    x_obs = np.minimum(x_const, censor)
    ev_obs = x_const <= censor
    st_const = evaluate_clock_flatness(x_obs, ev_obs)
    assert abs(st_const["Z_Lap"]) < 2.5 and abs(st_const["k_weib"] - 1.0) < 0.08, f"UT2 const failed: {st_const}"
    # 5x falling hazard via Weibull k=0.5
    x_fall = (rng.exponential(scale=1.0, size=N_syn)) ** 2.0  # k=0.5!
    x_fobs = np.minimum(x_fall, 5.0)
    ev_fobs = x_fall <= 5.0
    st_fall = evaluate_clock_flatness(x_fobs, ev_fobs)
    assert st_fall["Z_Lap"] < -10.0 and abs(st_fall["k_weib"] - 0.5) < 0.05, f"UT2 fall failed: {st_fall}"
    print(f"UT2 PASS: const hazard -> Z_Lap={st_const['Z_Lap']:+.2f}, k={st_const['k_weib']:.3f}; "
          f"falling (k=0.5) -> Z_Lap={st_fall['Z_Lap']:+.2f}, k={st_fall['k_weib']:.3f}", flush=True)

    # UT3: log-compression null check!
    # (a) If hazard is constant in U, log(1+U) looks strongly RISING (Z_Lap >> 0).
    st_log_of_const = evaluate_clock_flatness(np.log1p(x_obs), ev_obs)
    # (b) If hazard falls like 1/(10+U) (so exact constant hazard in log(1 + U/10)!):
    #     U = 10 * (exp(Exp(rate=1.5)) - 1), censored at U=200
    t_log = rng.exponential(scale=1.0 / 1.5, size=N_syn)
    u_1over = 10.0 * (np.exp(t_log) - 1.0)
    u_obs = np.minimum(u_1over, 200.0)
    ev_u = u_1over <= 200.0
    st_u_raw = evaluate_clock_flatness(u_obs, ev_u)
    st_u_log10 = evaluate_clock_flatness(np.log1p(u_obs / 10.0), ev_u)
    assert st_log_of_const["Z_Lap"] > 5.0, f"UT3a failed: {st_log_of_const}"
    assert st_u_raw["Z_Lap"] < -10.0 and abs(st_u_log10["Z_Lap"]) < 2.5 and abs(st_u_log10["k_weib"] - 1.0) < 0.08
    print(f"UT3 PASS: log(const) Z_Lap={st_log_of_const['Z_Lap']:+.2f} | "
          f"1/(10+U) raw Z_Lap={st_u_raw['Z_Lap']:+.2f} -> log(1+U/10) Z_Lap={st_u_log10['Z_Lap']:+.2f}, k={st_u_log10['k_weib']:.3f}", flush=True)
    print("UNIT TESTS PASSED!\n", flush=True)


def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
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
            q_width=int(row["args"].get("q_width", 256)),
        ))
    assert len(lives) == 33
    print(f"Loaded {len(lives)} lives ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 1. Fixed pre-onset global scaling S_pre70 (ep 0, t=0..69 across all 33 lives — strictly pre-onset for 33/33!)
    S_pre70 = np.concatenate([lv["S_ep"][0, :70, :] for lv in lives], axis=0)
    A_pre70 = np.concatenate([lv["A_ep"][0, :70, :] for lv in lives], axis=0)
    # Verify all S_pre70 are upright (or almost all: note diag_actlr1e3 fell at t=69!)
    up_pre70 = np.cos(S_pre70[:, 1]) >= 0.0
    sig_s_pre70 = np.maximum(S_pre70[up_pre70].std(axis=0), 0.05).astype(np.float32)
    sig_a_pre70 = np.maximum(A_pre70[up_pre70].std(axis=0), 0.05).astype(np.float32)
    mu_s_pre70 = S_pre70[up_pre70].mean(axis=0).astype(np.float32)
    mu_a_pre70 = A_pre70[up_pre70].mean(axis=0).astype(np.float32)

    # Sensitivity scaling S_ep0_4 (all upright turns of ep 0..4 across all 33 lives)
    S_e04 = np.concatenate([lv["S_ep"][:5][lv["up90"][:5]] for lv in lives], axis=0)
    A_e04 = np.concatenate([lv["A_ep"][:5][lv["up90"][:5]] for lv in lives], axis=0)
    sig_s_e04 = np.maximum(S_e04.std(axis=0), 0.05).astype(np.float32)
    sig_a_e04 = np.maximum(A_e04.std(axis=0), 0.05).astype(np.float32)
    mu_s_e04 = S_e04.mean(axis=0).astype(np.float32)
    mu_a_e04 = A_e04.mean(axis=0).astype(np.float32)

    print(f"Fixed S_pre70 scale: n_up={int(up_pre70.sum())}/{len(up_pre70)} | "
          f"sig_s range=[{sig_s_pre70.min():.3f}, {sig_s_pre70.max():.3f}] | sig_a range=[{sig_a_pre70.min():.3f}, {sig_a_pre70.max():.3f}]", flush=True)

    # Exact birth WorthNet(17, 6, 256) trunk (net[:-1] -> 256-dim LayerNorm+SiLU features, same seed=1 as lives!)
    torch.manual_seed(1)
    birth_worth = WorthNet(17, 6, 256).to(DEV).eval()
    birth_trunk = birth_worth.net[:-1]

    @torch.no_grad()
    def extract_birth_feats(S_np: np.ndarray, A_np: np.ndarray) -> np.ndarray:
        if len(S_np) == 0:
            return np.zeros((0, 256), dtype=np.float32)
        sn = np.clip((S_np - mu_s_pre70) / sig_s_pre70, -10.0, 10.0)
        x = torch.from_numpy(np.concatenate([sn, A_np], axis=1).astype(np.float32)).to(DEV)
        # Scale by 1/sqrt(256) so ||phi||^2 = O(1)
        h = birth_trunk(x) / math.sqrt(256.0)
        return h.cpu().numpy()

    # 2. Precompute onset times for O_50_1.0, O_20_1.5, O_20_1.0 AND max pre-onset upright slice per life!
    DEFS = [("O_50_1.0", 50, 1.0), ("O_20_1.5", 20, 1.5), ("O_20_1.0", 20, 1.0)]
    on_info = {dname: [] for dname, _, _ in DEFS}
    for lv in lives:
        for dname, w, thr in DEFS:
            rec = detect_onset_life(lv["vx_ep"], lv["up90"], w, thr)
            if rec["has_on"]:
                t_start = rec["t_on"] - w + 1
                assert t_start >= 0
                ep_on = rec["ep_on"]
                # Strict pre-onset cutoff: all upright turns in eps < ep_on PLUS turns < t_start in ep_on!
                u_pre = int(lv["up90"][:ep_on].sum() + lv["up90"][ep_on, :t_start].sum())
            else:
                ep_on = -1; t_start = -1
                u_pre = int(lv["up90"].sum())
            on_info[dname].append(dict(
                has_on=rec["has_on"], ep_on=ep_on, t_on=rec["t_on"], t_start=t_start,
                u_pre=u_pre, m_pre_int=(ep_on + 1 if rec["has_on"] else lv["E"]),
                m_pre_frac=(ep_on + t_start / 1000.0 if rec["has_on"] else float(lv["E"])),
            ))

    # For each life, we only need exact sequential coverage & logdet up to max(u_pre across DEFS, all of ep 0..99 for back lives)!
    # Note: for level/nose/broken lives, max u_pre across all 3 DEFS is <= 4,104 upright turns;
    # for on_back lives, total upright turns across all 100 eps is <= 4,203!
    # So computing exact coverage & exact logdet over the ENTIRE needed upright prefix of ALL 33 lives is tiny (max 4,203 rows/life)!
    RADII = (0.35, 0.70, 1.20)
    LAM_RAW = (1.0, 10.0)
    LAM_BIR = (0.1, 1.0, 10.0)

    life_seq = []
    t_feat = time.perf_counter()
    for idx, lv in enumerate(lives):
        # Determine how many upright turns we need sequentially:
        # - For on_back: ALL 100 episodes (needed for Section 5 post-ep4 analysis too!)
        # - For others: up to max(u_pre across DEFS, end of ep 4 if needed for comparison)
        max_u_need = max(on_info[d][idx]["u_pre"] for d, _, _ in DEFS)
        if lv["cls"] == "on_back":
            max_ep_need = lv["E"]
        else:
            # Ensure we cover at least up to max onset episode + 1 (always <= ep 16)
            max_ep_on = max((on_info[d][idx]["ep_on"] for d, _, _ in DEFS if on_info[d][idx]["has_on"]), default=0)
            max_ep_need = min(lv["E"], max(5, max_ep_on + 1))

        # Flatten upright rows up to max_ep_need with episode & turn indices
        up_sub = lv["up90"][:max_ep_need]
        ep_ids, t_ids = np.nonzero(up_sub)
        S_u = lv["S_ep"][ep_ids, t_ids]
        A_u = lv["A_ep"][ep_ids, t_ids]
        # Verify prefix covers max_u_need
        assert len(S_u) >= max_u_need

        # Standardized (place, act) under primary S_pre70 and sensitivity S_ep0_4
        Z_p70 = np.concatenate([(S_u - mu_s_pre70) / sig_s_pre70, (A_u - mu_a_pre70) / sig_a_pre70], axis=1)
        Z_e04 = np.concatenate([(S_u - mu_s_e04) / sig_s_e04, (A_u - mu_a_e04) / sig_a_e04], axis=1)

        # (a) Exact coverage indicators (primary S_pre70, plus sensitivity S_ep0_4 at r=0.70)
        cov_p70 = exact_coverage_indicators(Z_p70, RADII)
        cov_e04 = exact_coverage_indicators(Z_e04, (0.70,))

        # (b) Exact information increments in float64
        Phi_raw = np.concatenate([Z_p70, np.ones((len(Z_p70), 1), dtype=np.float32)], axis=1)
        inc_raw = {lam: exact_logdet_increments_f64(Phi_raw, lam) for lam in LAM_RAW}
        Phi_bir = extract_birth_feats(S_u, A_u)
        inc_bir = {lam: exact_logdet_increments_f64(Phi_bir, lam) for lam in LAM_BIR}

        # Cumulative arrays (length N_u + 1, index 0 = 0.0, index u = value after first u upright rows!)
        def cum0(arr):
            return np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])

        cum = dict(
            U=np.arange(len(S_u) + 1, dtype=np.float64),
            C_035=cum0(cov_p70[0.35]),
            C_070=cum0(cov_p70[0.70]),
            C_120=cum0(cov_p70[1.20]),
            C_070_e04=cum0(cov_e04[0.70]),
            I_raw_1=cum0(inc_raw[1.0]),
            I_raw_10=cum0(inc_raw[10.0]),
            I_bir_01=cum0(inc_bir[0.1]),
            I_bir_1=cum0(inc_bir[1.0]),
            I_bir_10=cum0(inc_bir[10.0]),
        )
        # Episode boundary upright counts: ep_end_u[e] = cumulative upright turns at end of episode e (0..max_ep_need-1)
        ep_end_u = np.cumsum(up_sub.sum(axis=1))
        life_seq.append(dict(lv=lv, ep_ids=ep_ids, t_ids=t_ids, ep_end_u=ep_end_u, cum=cum))
    print(f"Computed exact coverage & float64 log-det sequences for all 33 lives in {time.perf_counter()-t_feat:.1f}s\n", flush=True)

    # =========================================================================
    # SECTION 1: HAZARD FLATNESS COMPARISON ACROSS ALL CLOCKS
    # =========================================================================
    print("================ SECTION 1: HAZARD FLATNESS — NEW GROUND vs TURNS, OPENINGS, & LOG(TURNS) NULL ================")
    print("  Scale-free exact TTT tests (constant hazard => u_bar=0.50, Z_Lap=0, D_KS~0, G^2~0, Q1=Q2=Q3=Q4, Weibull k=1.00)")
    print("  MDE (80% power, n_on=25..28): |Z_Lap|>=2.8 (u_bar<=0.34 or >=0.66), early/late HR>=3.1x, Weibull k<=0.63 or >=1.58, D_KS>=0.33")

    CLOCK_KEYS = [
        ("U_pre (turns)",     lambda i, oi: float(oi["u_pre"])),
        ("M_pre (openings)",  lambda i, oi: float(oi["m_pre_frac"])),
        ("L_1 = log(1+U)",    lambda i, oi: math.log1p(oi["u_pre"])),
        ("L_10 = log(1+U/10)",lambda i, oi: math.log1p(oi["u_pre"] / 10.0)),
        ("L_50 = log(1+U/50)",lambda i, oi: math.log1p(oi["u_pre"] / 50.0)),
        ("C_0.35 (cov fine)", lambda i, oi: float(life_seq[i]["cum"]["C_035"][oi["u_pre"]])),
        ("C_0.70 (cov med*)", lambda i, oi: float(life_seq[i]["cum"]["C_070"][oi["u_pre"]])),
        ("C_1.20 (cov crs)",  lambda i, oi: float(life_seq[i]["cum"]["C_120"][oi["u_pre"]])),
        ("C_0.70 (S_ep0_4)",  lambda i, oi: float(life_seq[i]["cum"]["C_070_e04"][oi["u_pre"]])),
        ("I_raw (lam=1*)",    lambda i, oi: float(life_seq[i]["cum"]["I_raw_1"][oi["u_pre"]])),
        ("I_raw (lam=10)",    lambda i, oi: float(life_seq[i]["cum"]["I_raw_10"][oi["u_pre"]])),
        ("I_birth (lam=0.1)", lambda i, oi: float(life_seq[i]["cum"]["I_bir_01"][oi["u_pre"]])),
        ("I_birth (lam=1*)",  lambda i, oi: float(life_seq[i]["cum"]["I_bir_1"][oi["u_pre"]])),
        ("I_birth (lam=10)",  lambda i, oi: float(life_seq[i]["cum"]["I_bir_10"][oi["u_pre"]])),
    ]

    for dname, w, thr in DEFS:
        ois = on_info[dname]
        has_on = np.array([oi["has_on"] for oi in ois], dtype=bool)
        print(f"\n--- 1A. Flatness across clocks [{dname}] (n_on={int(has_on.sum())}/33, strict pre-window cutoff) ---")
        print(f"  {'clock':20s} | {'u_bar':6s} {'Z_Lap':7s} | {'D_KS (p)':14s} | {'Q1,Q2,Q3,Q4':13s} {'G^2 (p)':14s} {'Q1/Q4':6s} | {'k_W (LRT)':13s}")
        for cname, fn in CLOCK_KEYS:
            xs = np.array([fn(i, ois[i]) for i in range(len(lives))], dtype=np.float64)
            st = evaluate_clock_flatness(xs, has_on)
            qstr = f"{st['Q_cnt'][0]:2d},{st['Q_cnt'][1]:2d},{st['Q_cnt'][2]:2d},{st['Q_cnt'][3]:2d}"
            q14 = f"{st['Q1_Q4']:5.1f}x" if np.isfinite(st["Q1_Q4"]) else "  inf "
            print(f"  {cname:20s} | {st['u_bar']:.3f}  {st['Z_Lap']:+6.2f}  | {st['D_KS']:.3f} ({st['p_KS']:.3f})  | "
                  f"{qstr:13s} {st['G2']:5.2f} ({st['p_G2']:.3f})  {q14} | {st['k_weib']:.2f} ({st['LRT_weib']:5.2f})")

        # Also show non-back lives alone (n=25) for O_50_1.0 to separate frailty/back-lockin from intrinsic warm-up!
        if dname == "O_50_1.0":
            nb_idx = [i for i, lv in enumerate(lives) if lv["cls"] != "on_back"]
            print(f"\n  [Diagnostic: non-back lives ONLY (n=25, all 25 hit {dname}) — separates lock-in from intrinsic shape]")
            print(f"  {'clock':20s} | {'u_bar':6s} {'Z_Lap':7s} | {'D_KS (p)':14s} | {'Q1,Q2,Q3,Q4':13s} {'G^2 (p)':14s} | {'k_W':5s}")
            for cname, fn in CLOCK_KEYS:
                if cname not in ("U_pre (turns)", "M_pre (openings)", "L_1 = log(1+U)", "L_10 = log(1+U/10)",
                                 "C_0.35 (cov fine)", "C_0.70 (cov med*)", "C_1.20 (cov crs)", "I_raw (lam=1*)", "I_birth (lam=0.1)", "I_birth (lam=1*)"):
                    continue
                xs = np.array([fn(i, ois[i]) for i in nb_idx], dtype=np.float64)
                st = evaluate_clock_flatness(xs, np.ones(len(nb_idx), dtype=bool))
                qstr = f"{st['Q_cnt'][0]:2d},{st['Q_cnt'][1]:2d},{st['Q_cnt'][2]:2d},{st['Q_cnt'][3]:2d}"
                print(f"  {cname:20s} | {st['u_bar']:.3f}  {st['Z_Lap']:+6.2f}  | {st['D_KS']:.3f} ({st['p_KS']:.3f})  | "
                      f"{qstr:13s} {st['G2']:5.2f} ({st['p_G2']:.3f})  | {st['k_weib']:.2f}")

    # =========================================================================
    # SECTION 2: MATCHED OPENING COUNT — DID LIVES WITH MORE NEW GROUND GET ONSET SOONER? (LOSO)
    # =========================================================================
    print("\n================ SECTION 2: AT MATCHED OPENING COUNT, DOES MORE NEW GROUND PREDICT SOONER ONSET? (LOSO) ================")
    PRED_KEYS = [
        ("U (upright turns)",  lambda i, u: float(u)),
        ("C_0.35",             lambda i, u: float(life_seq[i]["cum"]["C_035"][u])),
        ("C_0.70",             lambda i, u: float(life_seq[i]["cum"]["C_070"][u])),
        ("C_1.20",             lambda i, u: float(life_seq[i]["cum"]["C_120"][u])),
        ("I_raw (lam=1)",      lambda i, u: float(life_seq[i]["cum"]["I_raw_1"][u])),
        ("I_birth (lam=0.1)",  lambda i, u: float(life_seq[i]["cum"]["I_bir_01"][u])),
        ("I_birth (lam=1)",    lambda i, u: float(life_seq[i]["cum"]["I_bir_1"][u])),
        ("eff: C_0.70 / U",    lambda i, u: float(life_seq[i]["cum"]["C_070"][u] / max(u, 1))),
        ("eff: C_1.20 / U",    lambda i, u: float(life_seq[i]["cum"]["C_120"][u] / max(u, 1))),
        ("eff: I_bir1/log(1+U)",lambda i, u: float(life_seq[i]["cum"]["I_bir_1"][u] / max(math.log1p(u), 1e-6))),
    ]

    for dname in ["O_50_1.0", "O_20_1.0", "O_20_1.5"]:
        ois = on_info[dname]
        print(f"\n--- 2A. Zero-leakage LOSO concordance [{dname}] (higher = more new ground -> sooner onset; 0.50 = chance) ---")

        # Cut 0: ep 0, t = 0..69 (all 33 lives strictly pre-onset! Equal opening=0, U=69..70!)
        u_at_70 = [int(lives[i]["up90"][0, :70].sum()) for i in range(len(lives))]
        t_ev = np.array([oi["u_pre"] for oi in ois], dtype=np.float64)
        h_ev = np.array([oi["has_on"] for oi in ois], dtype=bool)
        cfgs_all = [lv["cfg"] for lv in lives]

        # Cut 1: end of ep 0 (k=1 opening completed without onset -> predict onset timing in ep >= 1)
        idx_k1 = [i for i in range(len(lives)) if (not ois[i]["has_on"]) or (ois[i]["ep_on"] >= 1)]
        # Cut 2: end of ep 1 (k=2 openings completed without onset -> predict onset timing in ep >= 2)
        idx_k2 = [i for i in range(len(lives)) if (not ois[i]["has_on"]) or (ois[i]["ep_on"] >= 2)]

        print(f"  At-risk counts: ep0 t=0..69 n=33 (on={int(h_ev.sum())}) | "
              f"end ep0 (k>=1) n={len(idx_k1)} (on={sum(ois[i]['has_on'] for i in idx_k1)}) | "
              f"end ep1 (k>=2) n={len(idx_k2)} (on={sum(ois[i]['has_on'] for i in idx_k2)})")
        print(f"  {'predictor':22s} | {'ep0 t<70 (U=70, n=33)':22s} | {'end ep0 (k>=1)':22s} | {'end ep1 (k>=2)':22s} | {'pooled matched-k>=1':22s}")

        # Precompute pooled matched-k risk-set events (for every onset at ep_on >= 1, compare pre-opening X(0..ep_on-1)
        # against all OTHER-SETTING lives still at risk at ep_on!)
        for pname, pfn in PRED_KEYS:
            # Cut 0
            s0 = np.array([pfn(i, u_at_70[i]) for i in range(len(lives))], dtype=np.float64)
            c0, se0, _ = loso_concordance(s0, t_ev, h_ev, cfgs_all)
            # Cut 1 (end of ep 0)
            s1 = np.array([pfn(i, int(life_seq[i]["ep_end_u"][0])) for i in idx_k1], dtype=np.float64)
            t1 = np.array([ois[i]["m_pre_frac"] for i in idx_k1], dtype=np.float64)
            h1 = np.array([ois[i]["has_on"] for i in idx_k1], dtype=bool)
            c1, se1, _ = loso_concordance(s1, t1, h1, [lives[i]["cfg"] for i in idx_k1])
            # Cut 2 (end of ep 1)
            s2 = np.array([pfn(i, int(life_seq[i]["ep_end_u"][1])) for i in idx_k2], dtype=np.float64)
            t2 = np.array([ois[i]["m_pre_frac"] for i in idx_k2], dtype=np.float64)
            h2 = np.array([ois[i]["has_on"] for i in idx_k2], dtype=bool)
            c2, se2, _ = loso_concordance(s2, t2, h2, [lives[i]["cfg"] for i in idx_k2])
            # Pooled matched-k Cox-style risk-set concordance over all events at ep_on >= 1
            p_num = 0.0; p_den = 0
            uniq_c = sorted({lv["cfg"] for lv in lives})
            c_map = {c: ii for ii, c in enumerate(uniq_c)}
            C = len(uniq_c)
            pm_num = np.zeros((C, C)); pm_den = np.zeros((C, C))
            for i in range(len(lives)):
                if not ois[i]["has_on"] or ois[i]["ep_on"] < 1:
                    continue
                k_ev = ois[i]["ep_on"]
                si = pfn(i, int(life_seq[i]["ep_end_u"][k_ev - 1]))
                ci = c_map[lives[i]["cfg"]]
                for j in range(len(lives)):
                    cj = c_map[lives[j]["cfg"]]
                    if ci == cj:
                        continue
                    # j still at risk strictly beyond k_ev (either censored, or ep_on(j) > k_ev)
                    if (not ois[j]["has_on"]) or (ois[j]["ep_on"] > k_ev):
                        # Ensure ep_end_u covers k_ev - 1
                        if k_ev - 1 >= len(life_seq[j]["ep_end_u"]):
                            continue
                        sj = pfn(j, int(life_seq[j]["ep_end_u"][k_ev - 1]))
                        p_den += 1; pm_den[ci, cj] += 1.0
                        if si > sj:
                            p_num += 1.0; pm_num[ci, cj] += 1.0
                        elif si == sj:
                            p_num += 0.5; pm_num[ci, cj] += 0.5
            cp = p_num / p_den if p_den > 0 else float("nan")
            rng = np.random.default_rng(123)
            boots = []
            for _ in range(500):
                ww = np.bincount(rng.integers(0, C, size=C), minlength=C).astype(np.float64)
                W = np.outer(ww, ww)
                bd = float(np.sum(W * pm_den))
                if bd > 0:
                    boots.append(float(np.sum(W * pm_num) / bd))
            sep = float(np.std(boots, ddof=1)) if len(boots) > 10 else float("nan")
            print(f"  {pname:22s} | {c0:.3f} ± {se0:.3f}          | {c1:.3f} ± {se1:.3f}          | {c2:.3f} ± {se2:.3f}          | {cp:.3f} ± {sep:.3f} (n={p_den})")

    # =========================================================================
    # SECTION 3: POST-EP4 STUCK LIVES NEW GROUND vs EARLY RISEN PRE-ONSET
    # =========================================================================
    print("\n================ SECTION 3: NEW UPRIGHT GROUND PER EPISODE — STUCK (ep 5..99) vs RISEN PRE-ONSET ================")
    # Helper to compute per-episode increments for a life over episodes [e_lo .. e_hi)
    def ep_increments_stuck(e_lo: int, e_hi: int):
        rows = defaultdict(list)
        for i, lv in enumerate(lives):
            if lv["cls"] != "on_back":
                continue
            cum = life_seq[i]["cum"]
            eeu = life_seq[i]["ep_end_u"]
            for e in range(e_lo, min(e_hi, len(eeu))):
                u0 = int(eeu[e - 1]) if e > 0 else 0
                u1 = int(eeu[e])
                du = u1 - u0
                rows["dU"].append(du)
                for k in ("C_035", "C_070", "C_120", "I_raw_1", "I_bir_01", "I_bir_1"):
                    dv = float(cum[k][u1] - cum[k][u0])
                    rows[k].append(dv)
                    if du > 0:
                        rows[k + "/U"].append(dv / du)
        return rows

    # Early risen (level, n=20) strictly before onset window starts!
    # Report BOTH: total pre-onset new ground in their first pre-onset period (mean ~1 ep, or per 100 upright turns!)
    # AND per-episode rate on episodes strictly before ep_on (or ep 0 pre-onset scaled to 100 upright turns & raw per ep0 pre-onset)
    for dname in ["O_50_1.0", "O_20_1.0"]:
        ois = on_info[dname]
        ris_rows = defaultdict(list)
        ris_tot_U = 0.0
        ris_tot = defaultdict(float)
        for i, lv in enumerate(lives):
            if lv["cls"] != "level":
                continue
            u_pre = ois[i]["u_pre"]
            cum = life_seq[i]["cum"]
            ris_tot_U += u_pre
            ris_rows["U_pre"].append(u_pre)
            for k in ("C_035", "C_070", "C_120", "I_raw_1", "I_bir_01", "I_bir_1"):
                v = float(cum[k][u_pre])
                ris_tot[k] += v
                ris_rows[k].append(v)
                ris_rows[k + "/100U"].append(100.0 * v / max(u_pre, 1))
        print(f"\n  [Reference: EARLY RISEN (level, n=20) strictly BEFORE {dname} onset window]")
        print(f"    Pre-onset upright turns per life: med={np.median(ris_rows['U_pre']):.0f}, mean={np.mean(ris_rows['U_pre']):.0f} (total={ris_tot_U:.0f})")
        print(f"    Total pre-onset per life (med / mean) [rate per 100 upright turns]:")
        for k in ("C_035", "C_070", "C_120", "I_raw_1", "I_bir_01", "I_bir_1"):
            print(f"      {k:10s}: med={np.median(ris_rows[k]):7.2f} (mean={np.mean(ris_rows[k]):7.2f}) | "
                  f"per 100 U: med={np.median(ris_rows[k+'/100U']):6.2f} (pooled={100*ris_tot[k]/ris_tot_U:6.2f})")

    print("\n  [STUCK LIVES (on_back, n=8) per-episode new upright ground across epochs]")
    print(f"    {'epoch':12s} | {'dU/ep':7s} | {'dC_0.35 (per100U)':18s} | {'dC_0.70 (per100U)':18s} | {'dC_1.20 (per100U)':18s} | "
          f"{'dI_raw1 (per100U)':18s} | {'dI_bir1 (per100U)':18s}")
    for lbl, e0, e1 in [("ep 0..4", 0, 5), ("ep 5..99 ALL", 5, 100), ("ep 5..14", 5, 15), ("ep 15..34", 15, 35),
                        ("ep 35..69", 35, 70), ("ep 70..99", 70, 100)]:
        rw = ep_increments_stuck(e0, e1)
        du_m = float(np.mean(rw["dU"]))
        def fmt_k(k):
            m = float(np.mean(rw[k]))
            p100 = 100.0 * sum(rw[k]) / max(sum(rw["dU"]), 1)
            return f"{m:6.2f} ({p100:6.2f})"
        print(f"    {lbl:12s} | {du_m:6.1f}  | {fmt_k('C_035'):18s} | {fmt_k('C_070'):18s} | {fmt_k('C_120'):18s} | "
              f"{fmt_k('I_raw_1'):18s} | {fmt_k('I_bir_1'):18s}")

    # Direct ratio summary: early risen pre-onset (O_50_1.0) vs stuck ep 5..99 per episode AND per 100 upright turns!
    rw_late = ep_increments_stuck(5, 100)
    ois50 = on_info["O_50_1.0"]
    print("\n  [Direct Ratio: Early Risen pre-O_50_1.0 (per life total / per 100 U) vs Stuck ep 5..99 (per ep / per 100 U)]")
    ris_u_tot = sum(ois50[i]["u_pre"] for i, lv in enumerate(lives) if lv["cls"] == "level")
    stk_u_tot = sum(rw_late["dU"])
    for k in ("C_035", "C_070", "C_120", "I_raw_1", "I_bir_01", "I_bir_1"):
        ris_per_life = np.mean([float(life_seq[i]["cum"][k][ois50[i]["u_pre"]]) for i, lv in enumerate(lives) if lv["cls"] == "level"])
        ris_p100 = 100.0 * sum(float(life_seq[i]["cum"][k][ois50[i]["u_pre"]]) for i, lv in enumerate(lives) if lv["cls"] == "level") / ris_u_tot
        stk_per_ep = float(np.mean(rw_late[k]))
        stk_p100 = 100.0 * sum(rw_late[k]) / stk_u_tot
        # Also: how many ep 5..99 stuck episodes equal ONE early risen pre-onset life's new ground?
        eq_eps = ris_per_life / max(stk_per_ep, 1e-12)
        print(f"    {k:10s}: risen pre-onset={ris_per_life:7.2f}/life ({ris_p100:5.2f}/100U) | "
              f"stuck ep5..99={stk_per_ep:6.2f}/ep ({stk_p100:5.2f}/100U) | "
              f"per-ep ratio={eq_eps:6.1f}x | per-100U ratio={ris_p100/max(stk_p100,1e-12):5.2f}x")

    # Total new ground accumulated by all 8 stuck lives across ep 5..99 combined (in units of early risen pre-onset lives!)
    print("\n  [Total new upright ground across ALL 8 stuck lives in ep 5..99 (760 eps) in units of mean early-risen pre-O50_1.0 life]:")
    for k in ("C_035", "C_070", "C_120", "I_raw_1", "I_bir_01", "I_bir_1"):
        ris_per_life = np.mean([float(life_seq[i]["cum"][k][ois50[i]["u_pre"]]) for i, lv in enumerate(lives) if lv["cls"] == "level"])
        stk_760 = float(sum(rw_late[k]))
        stk_all800 = sum(float(life_seq[i]["cum"][k][-1]) for i, lv in enumerate(lives) if lv["cls"] == "on_back")
        print(f"    {k:10s}: 8 stuck ep5..99 total={stk_760:8.1f} = {stk_760/ris_per_life:5.1f} risen-onset-equivalents | "
              f"all 800 eps={stk_all800:8.1f} = {stk_all800/ris_per_life:5.1f} risen-onset-equivalents")

    print(f"\nDone in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
