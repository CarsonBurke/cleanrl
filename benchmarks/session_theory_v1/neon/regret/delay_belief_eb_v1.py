"""Item 244-245 Empirical-Bayes Delay-Belief Test & Overshoot Audit (Lead efe4c286, a44ecfe2).

Tests joint delay-covariance weighting (K + V) w = K 1 (Item 244) against fixed-reach estimators
on the 8 saved ep-99 actors of 50216 (one_life_shared_q_v2_b256), at sample budgets n = 1k, 10k, 100k turns,
and measures noise-debiased overshoot M (Item 244) for delays up to H_read in {30, 100, 200, 1000}.

Setup (100% causal estimation, exact unbiased split-half MSE against held-out fresh rollouts):
  - Collect 1,100 fresh episodes/life (+16 warmup eps for causal prev-ep baseline) across all 8 lives
    (= 11 disjoint 100k-turn blocks/life). Every estimation turn uses strictly causal baseline
    rt = r_t - r_bar_prev_ep (exact match to Item 242 pay_delay_noise_check.py).
  - Orthonormalized zero-mean unit-variance directions z_{t,j} = psi_w(s_t) x u_t (whitened strictly
    on prior traj_life.pt ep 75..99, zero leakage):
      * Primary: M = 108 linear state x act directions ([1, s_hat] x u), shared physical basis.
      * Secondary: M = 768 actor last-layer directions (top-128 whitened [1, h_act] x u), real PG weights.
  - Per-delay episode-contribution vector y_d = (1/n) sum_{t+d-1 < 1000} z_t * rt_{t+d-1} for d = 1..1000:
      * Exact telescoping: sum_{d=1}^k y_d == Lead's fixed-k estimator; sum_{d=1}^{1000} y_d == 1-ep PG.
      * Exact conditional noise covariance given realized rewards: V_n = (1/(E_n * L^2)) sum_e R_e^T R_e.
  - Delay representation:
      * Primary: B = 24 contiguous bands covering ALL delays 1..1000 (zero cutoff; exact boundaries at
        1..8, 10, 13, 17, 22, 30, 40, 55, 75, 100, 140, 200, 300, 450, 650, 850, 1000).
        [Explicit structural note: averaging delays inside wide late bands is a smoothness assumption.]
      * Raw H = 1000 check (no banding) on M = 108 to test the raw dimensionality wall directly.
  - Arms (all evaluated by exact unbiased split-half MSE E[(hat_A - ref1)(hat_A - ref2)] over disjoint
    500k + 500k held-out references, LOO over directions for K learnt so y^{(j)} never enters K_{-j}):
      1. Best fixed k in hindsight (over k in {1,2,3,5,8,10,15,20,30,50,75,100,150,200,300,500,750,1000}),
         plus best single fixed k across all three n.
      2. K told (from the other 7 lives, symmetrized split-half PSD cross-covariance) + V_n from lived rows.
      3. K learnt (from the SAME n turns of the SAME life, zero free dials):
           - 245_invS : Astra's exact Item 245 estimator 1'y - c (V 1)' S^{-1} y, c = m(m-3)/(N-1), m = N - B.
           - eb_mle   : Exact PSD Type-II ML enforcing C = K + V >= V: eigval shrinkage max(1 - 1/lam, 0).
           - eb_mp    : Exact Marchenko-Pastur / BBP spiked-covariance shrinker for aspect ratio gamma = B / N.
      4. Diagnostics (clearly labelled): K same-life oracle, K told with population V_pop, Diag per-delay
         (Item 242 broken version), Best shrunk fixed k (alpha* sum_{d<=k} y_d), and K told weight profile w.
  - Overshoot M (Item 244, Lead a44ecfe2):
      Exact split-half cross-selected signed overshoot M^2_split = mean_j m^(1)_j * m^(2)_j (provably <= 0
      on every monotone curve and identically 0 on pure noise; verified in UT4), reported as RMS(M)/RMS(A_tot)
      and RMS(M)/sqrt(noise at best fixed k) with life-level SEs, beside raw (un-debiased) overshoot & null floor.

PRE-REGISTERED GUESSES (fixed BEFORE running):
  - Lead (efe4c286, a44ecfe2):
      (L1) K told beats best fixed k in hindsight at every n in {1k, 10k, 100k}.
      (L2) K learnt is within 20% of K told at 100k and loses to best fixed k at 1k.
      (L3) Overshoot RMS(M) is about as large as the total (~1.0x RMS(A_tot)) for delays up to 100.
  - Neon (rival predictions):
      (N1) K told beats best fixed k at every n by >= 25% MSE at 1k & 10k and >= 15% at 100k, driven
           largely by V^{-1} placing NEGATIVE weights (min(w) < 0) on late delays to cancel shared ep drift.
      (N2) Astra's Item 245 (1 - c b' S^{-1} y) BREAKS at 1k & 10k on M=108, B=24 (>5x worse than best
           fixed k) and misses Lead's 20% at 100k (>40% worse than K told), because ignoring C >= V leaks
           (B/N) * (1' V 1) of plain-sum variance.
      (N3) Enforcing C >= V (eb_mp / eb_mle) beats 245_invS dramatically at 1k & 10k; at 1k still loses
           to best fixed k; at 100k on M=108 misses Lead's 20% (+20% to +60% over K told), getting to
           +15%..+35% on M=768, while beating any single fixed k across all three n. Raw H=1000 K learnt
           fails (>2x worse than K told even at 100k).
      (N4) Noise-debiased split-half overshoot RMS(M)/RMS(A_tot) at H=100 is MODERATE (0.20..0.60, <0.75,
           challenging Lead's ~1.0x), while raw un-debiased overshoot looks inflated (~0.8..1.2x) from noise.

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/delay_belief_eb_v1.py
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from grade_live_shared_q_v1 import A, AW, DEV, Dh, H_EP, O, SIG, clipped_gauss_rb_score  # noqa: E402

DEFAULT_DIR = "/var/tmp/oab/neon/one_life_shared_q_v2/one_life_shared_q_v2_b256"

# 24 contiguous bands covering ALL 1,000 delays [0..999] (1-indexed 1..1000), zero cutoff.
BAND_EDGES = [
    0, 1, 2, 3, 4, 5, 6, 7, 8,
    10, 13, 17, 22, 30, 40, 55, 75, 100,
    140, 200, 300, 450, 650, 850, 1000,
]
B_BANDS = len(BAND_EDGES) - 1  # 24
FIXED_KS = (1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000)


def make_band_matrix(edges=BAND_EDGES) -> np.ndarray:
    """Return P of shape (B, H) where P[b, d] = 1 iff d in [edges[b], edges[b+1])."""
    H = edges[-1]
    B = len(edges) - 1
    P = np.zeros((B, H), dtype=np.float64)
    for b in range(B):
        P[b, edges[b] : edges[b + 1]] = 1.0
    return P


def band_reduce(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Sum last axis (H=1000) into B bands: (..., H) -> (..., B)."""
    return Y @ P.T


def psd_project(M: np.ndarray, floor: float = 0.0) -> np.ndarray:
    Ms = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(Ms)
    vals = np.maximum(vals, floor)
    return (vecs * vals[None, :]) @ vecs.T


def inv_sqrt_psd(M: np.ndarray, jitter_rel: float = 1e-10):
    """Return (M^{1/2}, M^{-1/2}) for symmetric PSD matrix M."""
    Ms = 0.5 * (M + M.T)
    tr = float(np.trace(Ms))
    eps = max(jitter_rel * tr / max(Ms.shape[0], 1), 1e-15)
    vals, vecs = np.linalg.eigh(Ms)
    vals = np.maximum(vals, eps)
    s_pos = np.sqrt(vals)
    s_inv = 1.0 / s_pos
    return (vecs * s_pos[None, :]) @ vecs.T, (vecs * s_inv[None, :]) @ vecs.T


def joint_weights(K: np.ndarray, V: np.ndarray, jitter_rel: float = 1e-12) -> np.ndarray:
    """Exact Item 244 weights solving (K + V) w = K 1."""
    d = K.shape[0]
    C = 0.5 * ((K + V) + (K + V).T)
    tr = float(np.trace(C))
    eps = max(jitter_rel * tr / max(d, 1), 1e-15)
    C = C + eps * np.eye(d)
    rhs = K.sum(axis=1)
    return np.linalg.solve(C, rhs)


def diag_weights(K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Broken Item 242 diagonal per-band weights: K_bb / (K_bb + V_bb)."""
    kd = np.maximum(np.diag(K), 0.0)
    vd = np.maximum(np.diag(V), 1e-15)
    return kd / (kd + vd)


def eb_weights_from_S(S_sum: np.ndarray, N: int, V: np.ndarray, mode: str, V_fac=None) -> np.ndarray:
    """Compute zero-dial empirical-Bayes weights w from unnormalized S_sum = sum_{j=1}^N y_j y_j^T.

    Modes:
      - '245_invS': Astra Item 245 exact 1 - c S^{-1} V 1, c = m(m-3)/(N-1), m = N - d (requires m > 3).
      - 'eb_mle'  : Exact PSD Type-II ML enforcing C = K + V >= V: eta(lam) = max(1 - 1/lam, 0).
      - 'eb_mp'   : Exact Marchenko-Pastur / BBP spiked-covariance optimal shrinker for gamma = d / N.
    """
    d = V.shape[0]
    ones = np.ones(d, dtype=np.float64)
    if mode == "245_invS":
        m = N - d
        if m <= 3:
            return np.zeros(d, dtype=np.float64)
        c = float(m * (m - 3)) / float(N - 1)
        b = V @ ones
        Ss = 0.5 * (S_sum + S_sum.T)
        tr = float(np.trace(Ss))
        eps = max(1e-10 * tr / max(d, 1), 1e-15)
        sol = np.linalg.solve(Ss + eps * np.eye(d), b)
        return ones - c * sol

    V_half, V_invhalf = inv_sqrt_psd(V) if V_fac is None else V_fac
    S_avg = (0.5 * (S_sum + S_sum.T)) / float(max(N, 1))
    St = V_invhalf @ S_avg @ V_invhalf
    St = 0.5 * (St + St.T)
    lams, Q = np.linalg.eigh(St)
    if mode == "eb_mle":
        eta = np.maximum(1.0 - 1.0 / np.maximum(lams, 1e-15), 0.0)
    elif mode == "eb_mp":
        gamma = float(d) / float(max(N, 1))
        lam_plus = (1.0 + math.sqrt(gamma)) ** 2
        eta = np.zeros_like(lams)
        mask = lams > lam_plus
        if np.any(mask):
            lm = lams[mask]
            disc = np.maximum((lm + 1.0 - gamma) ** 2 - 4.0 * lm, 0.0)
            ell = 0.5 * ((lm + 1.0 - gamma) + np.sqrt(disc)) - 1.0
            # Exact BBP optimal weight c^2(lam) * ell / (ell + 1)
            c2 = np.maximum(1.0 - gamma / np.maximum(ell * ell, 1e-15), 0.0) / (1.0 + gamma / np.maximum(ell, 1e-15))
            eta[mask] = c2 * (ell / (ell + 1.0))
    else:
        raise ValueError(f"unknown mode: {mode}")
    v1 = V_half @ ones
    q_v1 = Q.T @ v1
    return V_invhalf @ (Q @ (eta * q_v1))


def compute_V_hankel_bands_exact(rt_eps: np.ndarray, edges=BAND_EDGES) -> np.ndarray:
    """Exact conditional noise covariance V_n = (1/(E_n*L)^2) sum_e R_e^T R_e, shape (B, B)."""
    E_n, L = rt_eps.shape
    B = len(edges) - 1
    cs = np.zeros((E_n, L + 1), dtype=np.float64)
    cs[:, 1:] = np.cumsum(rt_eps, axis=1)
    t_idx = np.arange(L)
    R_blk = np.empty((E_n, L, B), dtype=np.float64)
    for b in range(B):
        d0, d1 = edges[b], edges[b + 1]
        hi = np.minimum(t_idx + d1, L)
        lo = np.minimum(t_idx + d0, L)
        R_blk[:, :, b] = cs[:, hi] - cs[:, lo]
    R_flat = R_blk.reshape(E_n * L, B)
    return (R_flat.T @ R_flat) / float((E_n * L) ** 2)


def compute_V_hankel_raw(rt_eps: np.ndarray) -> np.ndarray:
    """Exact raw H x H conditional noise covariance V_n = (1/(E_n*L)^2) sum_e R_e^T R_e via GPU matmul."""
    E_n, L = rt_eps.shape
    # Build (E_n, L, L) upper-left triangular matrix R[e, t, d] = rt[e, t+d] if t+d<L else 0?
    # Faster: V_n[d, d'] = (1/(E_n*L)^2) sum_e sum_{t=0}^{L-1-max(d,d')} rt[e, t+d] rt[e, t+d'].
    # Notice: for u = t+d, v = t+d', with lag h = d'-d >= 0:
    # V_n[d, d+h] = (1/(E_n*L)^2) sum_{u=d}^{L-1-h} (sum_e rt[e, u] rt[e, u+h])!
    # That's a REVERSE CUMSUM over u for each lag h = 0..L-1! O(L^2) exact, < 5ms!
    rt_t = torch.from_numpy(rt_eps).to(DEV, dtype=torch.float64)
    V = torch.zeros((L, L), device=DEV, dtype=torch.float64)
    # Vectorized over lag h:
    for h in range(L):
        prod = (rt_t[:, : L - h] * rt_t[:, h:]).sum(dim=0)  # length L - h
        # reverse cumsum: entry d (0..L-1-h) is sum_{u=d}^{L-1-h} prod[u]
        rc = torch.flip(torch.cumsum(torch.flip(prod, dims=[0]), dim=0), dims=[0])
        idx = torch.arange(L - h, device=DEV)
        V[idx, idx + h] = rc
        if h > 0:
            V[idx + h, idx] = rc
    return (V / float((E_n * L) ** 2)).cpu().numpy()


def split_half_overshoot(S1: np.ndarray, S2: np.ndarray):
    """Noise-debiased split-half overshoot for partial-sum curves S1, S2 of shape (M, H).

    For each direction j, Half 1 selects (k*, side, sign_A) attaining max overshoot outside [min(0,A1), max(0,A1)].
    Half 2 evaluates the linear signed excess at that fixed (k*, side, sign_A), so E[m1 * m2] == 0 identically
    on pure noise and <= 0 on every monotone curve (zero false-positive overshoot!).
    Symmetrized over (1->2) and (2->1). Returns (m2_split_mean, per_dir_m2, raw_m2_full).
    """
    M, H = S1.shape

    def one_way(Sa, Sb):
        Aa = Sa[:, -1]
        Ab = Sb[:, -1]
        hi_a = np.maximum(0.0, Aa)
        lo_a = np.minimum(0.0, Aa)
        up_exc = Sa - hi_a[:, None]   # > 0 means above max(0, A)
        dn_exc = lo_a[:, None] - Sa   # > 0 means below min(0, A)
        k_up = np.argmax(up_exc, axis=1)
        k_dn = np.argmax(dn_exc, axis=1)
        v_up = up_exc[np.arange(M), k_up]
        v_dn = dn_exc[np.arange(M), k_dn]
        is_up = v_up >= v_dn
        m_a = np.maximum(0.0, np.where(is_up, v_up, v_dn))
        pos_a = Aa > 0.0
        # Linear evaluation on independent Half b at fixed (k*, side, pos_a):
        hi_b = np.where(pos_a, Ab, 0.0)
        lo_b = np.where(pos_a, 0.0, Ab)
        m_b_up = Sb[np.arange(M), k_up] - hi_b
        m_b_dn = lo_b - Sb[np.arange(M), k_dn]
        m_b = np.where(m_a > 0.0, np.where(is_up, m_b_up, m_b_dn), 0.0)
        return m_a * m_b

    prod = 0.5 * (one_way(S1, S2) + one_way(S2, S1))
    Sfull = 0.5 * (S1 + S2)
    Afull = Sfull[:, -1]
    raw_up = np.max(Sfull - np.maximum(0.0, Afull)[:, None], axis=1)
    raw_dn = np.max(np.minimum(0.0, Afull)[:, None] - Sfull, axis=1)
    raw_m2 = np.maximum(0.0, np.maximum(raw_up, raw_dn)) ** 2
    return float(prod.mean()), prod, float(raw_m2.mean())


def run_unit_tests():
    """UT1-UT4: exact Astra 244 checks, FFT/Hankel V check, Item 245 & MP EB check, Overshoot null/monotone check."""
    rng = np.random.default_rng(42)

    # UT1: Astra Item 244 breaks & exact Bayes optimality
    H = 64
    v = 1.0
    # 1a: Lasting shift var v/sqrt(H) + own noise v*I -> diag loses ~sqrt(H)x vs joint
    K1 = (v / math.sqrt(H)) * np.ones((H, H))
    V1 = v * np.eye(H)
    w_j1 = joint_weights(K1, V1)
    w_d1 = diag_weights(K1, V1)
    ones = np.ones(H)
    r_j1 = float((ones - w_j1) @ K1 @ (ones - w_j1) + w_j1 @ V1 @ w_j1)
    r_d1 = float((ones - w_d1) @ K1 @ (ones - w_d1) + w_d1 @ V1 @ w_d1)
    ratio_1a = r_d1 / r_j1
    assert ratio_1a > 0.4 * math.sqrt(H), f"UT1a failed: ratio={ratio_1a}"
    # 1b: Own effects v*I + shared noise v*11^T -> diag loses ~H/4 vs joint, and joint uses negative weights?
    K2 = v * np.eye(H)
    V2 = v * np.ones((H, H)) + 1e-6 * np.eye(H)
    w_j2 = joint_weights(K2, V2)
    w_d2 = diag_weights(K2, V2)
    r_j2 = float((ones - w_j2) @ K2 @ (ones - w_j2) + w_j2 @ V2 @ w_j2)
    r_d2 = float((ones - w_d2) @ K2 @ (ones - w_d2) + w_d2 @ V2 @ w_d2)
    ratio_1b = r_d2 / r_j2
    assert ratio_1b > 0.2 * H, f"UT1b failed: ratio={ratio_1b}"
    # 1c: General PSD K, correlated V: exact excess formula (x-w)'(K+V)(x-w) vs every fixed k
    A0 = rng.normal(size=(H, H)) / math.sqrt(H)
    B0 = rng.normal(size=(H, H)) / math.sqrt(H)
    Kg = A0 @ A0.T + 0.05 * np.eye(H)
    Vg = B0 @ B0.T + 0.5 * np.ones((H, H)) + 0.1 * np.eye(H)
    wg = joint_weights(Kg, Vg, jitter_rel=0.0)
    rg = float((ones - wg) @ Kg @ (ones - wg) + wg @ Vg @ wg)
    for k in (1, 5, 16, 32, H):
        xk = np.zeros(H); xk[:k] = 1.0
        rk = float((ones - xk) @ Kg @ (ones - xk) + xk @ Vg @ xk)
        exc_form = float((xk - wg) @ (Kg + Vg) @ (xk - wg))
        assert abs((rk - rg) - exc_form) < 1e-10 and rk >= rg - 1e-12

    # UT2: FFT cross-correlation & exact Hankel V_n calibration on synthetic correlated rewards
    L = 1000
    P = make_band_matrix()
    E_t = 4
    rt = np.cumsum(rng.normal(0.0, 0.2, size=(E_t, L)), axis=1)
    rt -= rt.mean(axis=1, keepdims=True)
    rt += rng.normal(0.0, 0.8, size=(E_t, 1))  # shared ep offset
    z_one = rng.normal(size=(E_t, L))
    # Brute force lags 0..999 for ep 0
    bf = np.array([np.dot(z_one[0, : L - d], rt[0, d:]) / L for d in range(L)])
    fz = np.fft.rfft(z_one[0], n=2048)
    fr = np.fft.rfft(rt[0], n=2048)
    ff = np.fft.irfft(np.conj(fz) * fr, n=2048)[:L] / L
    assert np.max(np.abs(bf - ff)) < 1e-10, f"UT2 FFT mismatch: {np.max(np.abs(bf - ff))}"
    # Check exact Hankel V_n against 4000 null draws of z given FIXED rt
    V_band = compute_V_hankel_bands_exact(rt)
    V_raw = compute_V_hankel_raw(rt)
    V_raw_proj = P @ V_raw @ P.T
    assert np.max(np.abs(V_band - V_raw_proj)) < 1e-10, "UT2 V_band vs P V_raw P' mismatch"
    n_mc = 4000
    z_mc = rng.normal(size=(n_mc, E_t, L))
    F_z = np.fft.rfft(z_mc, n=2048, axis=-1)
    F_r = np.fft.rfft(rt, n=2048, axis=-1)[None, :, :]
    y_mc = np.fft.irfft(np.conj(F_z) * F_r, n=2048, axis=-1)[:, :, :L].mean(axis=1) / L
    yb_mc = y_mc @ P.T
    V_emp = (yb_mc.T @ yb_mc) / n_mc
    rel_v = np.linalg.norm(V_emp - V_band) / np.linalg.norm(V_band)
    assert rel_v < 0.08, f"UT2 Hankel V calibration failed: rel={rel_v:.4f}"

    # UT3: Astra Item 245 exact Wishart gain factor + high-noise V>>K break vs eb_mp
    d_t = 24
    N_t = 107
    m_t = N_t - d_t
    expected_frac = float(m_t * (m_t - 3)) / float((m_t - 1) * (N_t - 1))
    # Synthetic high-noise V >> K (like HalfCheetah n=1k)
    Kt = np.zeros((d_t, d_t)); Kt[:6, :6] = 0.05 * np.eye(6)
    Vt = 0.2 * np.eye(d_t) + 0.6 * np.ones((d_t, d_t))  # 1'V1 = 350.4, 1'K1 = 0.30
    Ct = Kt + Vt
    Lt = np.linalg.cholesky(Ct)
    w_told = joint_weights(Kt, Vt)
    o_t = np.ones(d_t)
    r_sum = float(o_t @ Vt @ o_t)
    r_told = float((o_t - w_told) @ Kt @ (o_t - w_told) + w_told @ Vt @ w_told)
    err_245, err_mle, err_mp = [], [], []
    for _ in range(300):
        Y_tr = (Lt @ rng.normal(size=(d_t, N_t))).T
        S_tr = Y_tr.T @ Y_tr
        w245 = eb_weights_from_S(S_tr, N_t, Vt, "245_invS")
        wmle = eb_weights_from_S(S_tr, N_t, Vt, "eb_mle")
        wmp = eb_weights_from_S(S_tr, N_t, Vt, "eb_mp")
        err_245.append(float((o_t - w245) @ Kt @ (o_t - w245) + w245 @ Vt @ w245))
        err_mle.append(float((o_t - wmle) @ Kt @ (o_t - wmle) + wmle @ Vt @ wmle))
        err_mp.append(float((o_t - wmp) @ Kt @ (o_t - wmp) + wmp @ Vt @ wmp))
    obs_frac = (r_sum - np.mean(err_245)) / (r_sum - r_told)
    assert abs(obs_frac - expected_frac) < 0.04, f"UT3 Item 245 frac {obs_frac:.3f} vs {expected_frac:.3f}"
    assert np.mean(err_mp) < 0.1 * np.mean(err_245), f"UT3 eb_mp {np.mean(err_mp):.2f} should crush 245 {np.mean(err_245):.2f}"

    # UT4: Split-half overshoot zero-false-positive on pure noise & monotone curve, exact recovery on known overshoot
    M_u, H_u = 400, 100
    # 4a: pure noise -> E[m2_split] ~ 0 (raw > 0)
    e1 = np.cumsum(rng.normal(0.0, 0.05, size=(M_u, H_u)), axis=1)
    e2 = np.cumsum(rng.normal(0.0, 0.05, size=(M_u, H_u)), axis=1)
    m2_null, _, raw_null = split_half_overshoot(e1, e2)
    assert abs(m2_null) < 0.015 and raw_null > 0.03, f"UT4a null failed: split={m2_null:.4f} raw={raw_null:.4f}"
    # 4b: monotone positive curve + noise -> E[m2_split] <= 0 (with tiny sampling tol)
    mono = np.linspace(0.0, 2.0, H_u)[None, :] * np.ones((M_u, 1))
    m2_mono, _, _ = split_half_overshoot(mono + e1, mono + e2)
    assert m2_mono < 0.05, f"UT4b monotone failed: split={m2_mono:.4f}"
    # 4c: true overshoot M = 3.0 (rises to 4.0 at k=20, ends at 1.0)
    ov = np.zeros((M_u, H_u))
    ov[:, :20] = np.linspace(0.0, 4.0, 20)[None, :]
    ov[:, 20:] = np.linspace(4.0, 1.0, H_u - 20)[None, :]
    m2_ov, _, _ = split_half_overshoot(ov + e1, ov + e2)
    assert abs(math.sqrt(max(m2_ov, 0.0)) - 3.0) < 0.15, f"UT4c overshoot recovery failed: {math.sqrt(max(m2_ov,0)):.3f}"

    print(
        f"UT1-UT4 PASSED | 244 breaks: shift={ratio_1a:.1f}x, shared={ratio_1b:.1f}x | "
        f"Hankel V rel={rel_v:.3f} | 245 frac={obs_frac:.3f} (exact {expected_frac:.3f}) | "
        f"high-noise MSE: 245={np.mean(err_245):.1f}, mle={np.mean(err_mle):.2f}, mp={np.mean(err_mp):.2f} (told={r_told:.2f}) | "
        f"UT4 ov: null={m2_null:+.4f}, mono={m2_mono:+.4f}, true3={math.sqrt(max(m2_ov,0)):.2f}",
        flush=True,
    )


def actor_fwd_with_hidden(act_lay: FlatLayout, P: torch.Tensor, x: torch.Tensor):
    """Exact match to mlp_fwd_only (LayerNorm + SiLU), returning (mu_clamped, last_hidden) for x (Dh, N, O)."""
    Ws, bs, lws, lbs = act_lay.unpack(P)
    h = x
    for l in range(len(lws)):
        u = torch.bmm(h, Ws[l]) + bs[l]
        xc = u - u.mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + 1e-5)
        g = (xc * inv) * lws[l] + lbs[l]
        h = g * torch.sigmoid(g)
    out = (torch.bmm(h, Ws[-1]) + bs[-1]).clamp(-1.0, 1.0)
    return out, h


def fit_intercept_whitener(X: torch.Tensor, k_rest: int, eps: float = 1e-4):
    """Keep col 0 = exact intercept 1, center & whiten remaining features to k_rest orthonormal coords.

    Returns (mean_x (Dh, D_in), W_rest (Dh, D_in, k_rest), min_eigs) so [1, (x - mean_x) @ W_rest]
    has exact identity second moment I_{1+k_rest} AND indices 0..5 after tensor with u are pure 1 x u!
    """
    Dh_l, N, D_in = X.shape
    mean_x = X.mean(dim=1, keepdim=True)  # (Dh, 1, D_in)
    Xc = X - mean_x
    W_out = torch.zeros((Dh_l, D_in, k_rest), dtype=torch.float64, device=X.device)
    min_eigs = []
    for l in range(Dh_l):
        cov = (Xc[l].T @ Xc[l]) / float(N)
        cov = 0.5 * (cov + cov.T)
        vals, vecs = torch.linalg.eigh(cov)
        idx = torch.argsort(vals, descending=True)[:k_rest]
        top_v = vals[idx].clamp(min=eps)
        top_q = vecs[:, idx]
        W_out[l] = top_q / torch.sqrt(top_v).unsqueeze(0)
        min_eigs.append(float(vals[idx[-1]].item()))
    return mean_x.squeeze(1), W_out, min_eigs


def make_strict_indep_ref(Y_r0_blks: np.ndarray, Z_rmp_blks: np.ndarray, blk_rbar: np.ndarray, ids: list) -> np.ndarray:
    """Form strictly zero-bias, within-subset LOO-baselined mean over block indices `ids` (shape (M, D)).

    Never touches any block outside `ids`, so ref1 (ids1), ref2 (ids2), and est (blk_id) are 100% independent!
    """
    k = len(ids)
    r_sub = blk_rbar[ids]  # (k,)
    r_sum = float(r_sub.sum())
    acc = np.zeros_like(Y_r0_blks[ids[0]])
    for i, bi in enumerate(ids):
        rbar_other = (r_sum - float(r_sub[i])) / float(k - 1)
        acc += Y_r0_blks[bi] - rbar_other * Z_rmp_blks[bi]
    return acc / float(k)


def eval_arms_for_feature_set(
    label: str,
    Y_blk: np.ndarray,      # (Dh, 11, M, B)
    Y_10k: np.ndarray,      # (Dh, 30, M, B)
    Y_1k: np.ndarray,       # (Dh, 100, M, B)
    Y_blk_raw: np.ndarray,  # (Dh, 11, M, 1000) or None
    Y_10k_raw: np.ndarray,  # (Dh, 30, M, 1000) or None
    Y_1k_raw: np.ndarray,   # (Dh, 100, M, 1000) or None
    rt_all: np.ndarray,     # (Dh, 1100, 1000) causal baselined rewards
    Y_blk_r0: np.ndarray,   # (Dh, 11, M, B) unbaselined block cross-corr
    Z_blk_rmp: np.ndarray,  # (Dh, 11, M, B) block score ramp
    blk_rbar: np.ndarray,   # (Dh, 11) per-block mean reward
    P_band: np.ndarray,
    run_raw_1000: bool = False,
):
    """Evaluate all arms at n = 1k, 10k, 100k with exact unbiased strictly-independent split-half MSE."""
    Dh_l, n_blk, M, B = Y_blk.shape
    assert n_blk == 11

    # Full 10-block split-half PSD covariance K_life[l] for each life l (for K_told = mean of other 7 lives)
    K_life = np.zeros((Dh_l, B, B), dtype=np.float64)
    A_tot_var_life = np.zeros(Dh_l, dtype=np.float64)
    A_pure_var_life = np.zeros(Dh_l, dtype=np.float64)
    m_sq_ratio = np.zeros(Dh_l, dtype=np.float64)
    for l in range(Dh_l):
        ya = make_strict_indep_ref(Y_blk_r0[l], Z_blk_rmp[l], blk_rbar[l], list(range(0, 5)))
        yb = make_strict_indep_ref(Y_blk_r0[l], Z_blk_rmp[l], blk_rbar[l], list(range(5, 10)))
        C_ab = (ya.T @ yb + yb.T @ ya) / (2.0 * M)
        K_life[l] = psd_project(C_ab, floor=0.0)
        ta = ya.sum(axis=1); tb = yb.sum(axis=1)
        A_tot_var_life[l] = float((ta * tb).mean())
        A_pure_var_life[l] = float((ta[:6] * tb[:6]).mean())
        m_sq_ratio[l] = float((ta.mean() * tb.mean()) / max(A_tot_var_life[l], 1e-12))

    # K_told[l] = average K_life of the OTHER 7 lives (strictly out-of-life!)
    K_told = np.zeros_like(K_life)
    for l in range(Dh_l):
        others = [j for j in range(Dh_l) if j != l]
        K_told[l] = K_life[others].mean(axis=0)

    # Also compute population V_1ep[l] across all 1,100 episodes (diagnostic for K_told V_pop)
    V_pop_1ep = np.zeros((Dh_l, B, B), dtype=np.float64)
    for l in range(Dh_l):
        V_pop_1ep[l] = compute_V_hankel_bands_exact(rt_all[l]) * 1100.0  # variance of 1 episode

    band_ks = tuple(BAND_EDGES[1:])

    print(f"\n================ [{label} | M={M}, B={B} bands] ================", flush=True)
    print(
        f"  True signal E[A_tot^2] = {A_tot_var_life.mean():.4f} (RMS={math.sqrt(max(A_tot_var_life.mean(),0)):.3f}) | "
        f"pure-act 6-dir RMS = {math.sqrt(max(A_pure_var_life.mean(),0)):.3f} | "
        f"mean^2/E[A^2] = {m_sq_ratio.mean():.4f} (confirms m~0)",
        flush=True,
    )

    arm_names = [
        "K_told",
        "K_told_Vpop",
        "K_oracle_same",
        "245_invS",
        "eb_mle",
        "eb_mp",
        "diag_told",
    ]
    summary = {}
    for n_label, n_eps in (("1k", 1), ("10k", 10), ("100k", 100)):
        n_tr = 100 if n_eps == 1 else (30 if n_eps == 10 else 11)

        mse_arm_life = {a: np.zeros(Dh_l, dtype=np.float64) for a in arm_names}
        ks_eval = FIXED_KS if Y_blk_raw is not None else band_ks
        mse_fk_life = np.zeros((Dh_l, len(ks_eval)), dtype=np.float64)
        mse_sfk_life = np.zeros((Dh_l, len(ks_eval)), dtype=np.float64)
        mse_fk_pure_life = np.zeros((Dh_l, len(ks_eval)), dtype=np.float64)
        mse_arm_pure_life = {a: np.zeros(Dh_l, dtype=np.float64) for a in ("K_told", "eb_mp", "245_invS")}
        w_told_acc = np.zeros((Dh_l, B), dtype=np.float64)

        for l in range(Dh_l):
            # Cache strictly-independent (A_r1, A_r2, K_or) per held-out blk_id in 0..10
            ref_cache = {}
            for blk_id in range(n_blk):
                other_blks = [b for b in range(n_blk) if b != blk_id]
                r1_ids, r2_ids = other_blks[:5], other_blks[5:]
                yr1 = make_strict_indep_ref(Y_blk_r0[l], Z_blk_rmp[l], blk_rbar[l], r1_ids)
                yr2 = make_strict_indep_ref(Y_blk_r0[l], Z_blk_rmp[l], blk_rbar[l], r2_ids)
                K_or = psd_project((yr1.T @ yr2 + yr2.T @ yr1) / (2.0 * M), floor=0.0)
                ref_cache[blk_id] = (yr1.sum(axis=1), yr2.sum(axis=1), K_or)

            for tr in range(n_tr):
                if n_eps == 1:
                    blk_id = 0
                    Y_tr = Y_1k[l, tr].astype(np.float64)
                    Y_tr_raw = Y_1k_raw[l, tr].astype(np.float64) if Y_1k_raw is not None else None
                    rt_slice = rt_all[l, tr : tr + 1]
                elif n_eps == 10:
                    blk_id = tr // 10
                    Y_tr = Y_10k[l, tr].astype(np.float64)
                    Y_tr_raw = Y_10k_raw[l, tr].astype(np.float64) if Y_10k_raw is not None else None
                    e0 = tr * 10
                    rt_slice = rt_all[l, e0 : e0 + 10]
                else:
                    blk_id = tr
                    Y_tr = Y_blk[l, tr].astype(np.float64)
                    Y_tr_raw = Y_blk_raw[l, tr].astype(np.float64) if Y_blk_raw is not None else None
                    e0 = tr * 100
                    rt_slice = rt_all[l, e0 : e0 + 100]

                A_r1, A_r2, K_or = ref_cache[blk_id]

                V_n = compute_V_hankel_bands_exact(rt_slice)
                V_fac = inv_sqrt_psd(V_n)
                V_pop_n = V_pop_1ep[l] / float(n_eps)

                w_kt = joint_weights(K_told[l], V_n)
                w_kt_vp = joint_weights(K_told[l], V_pop_n)
                w_ko = joint_weights(K_or, V_n)
                w_dg = diag_weights(K_told[l], V_n)
                w_told_acc[l] += w_kt / n_tr

                preds = {
                    "K_told": Y_tr @ w_kt,
                    "K_told_Vpop": Y_tr @ w_kt_vp,
                    "K_oracle_same": Y_tr @ w_ko,
                    "diag_told": Y_tr @ w_dg,
                }

                # Strictly out-of-fold / LOO over directions for K learnt
                S_all = Y_tr.T @ Y_tr
                n_folds = M if M <= 128 else 16
                fold_ids = np.arange(M) % n_folds
                for mode in ("245_invS", "eb_mle", "eb_mp"):
                    p_vec = np.empty(M, dtype=np.float64)
                    for fi in range(n_folds):
                        mask = fold_ids == fi
                        Yf = Y_tr[mask]
                        S_sub = S_all - Yf.T @ Yf
                        N_sub = int(M - mask.sum())
                        w_sub = eb_weights_from_S(S_sub, N_sub, V_n, mode, V_fac=V_fac)
                        p_vec[mask] = Yf @ w_sub
                    preds[mode] = p_vec

                for a in arm_names:
                    pa = preds[a]
                    mse_j = (pa - A_r1) * (pa - A_r2)
                    mse_arm_life[a][l] += float(mse_j.mean()) / n_tr
                    if a in mse_arm_pure_life:
                        mse_arm_pure_life[a][l] += float(mse_j[:6].mean()) / n_tr

                if Y_tr_raw is not None:
                    cs_y = np.cumsum(Y_tr_raw, axis=1)
                else:
                    cs_y = np.cumsum(Y_tr, axis=1)
                    edge_to_idx = {e: idx for idx, e in enumerate(BAND_EDGES[1:])}
                for ki, kv in enumerate(ks_eval):
                    pk = cs_y[:, kv - 1] if Y_tr_raw is not None else cs_y[:, edge_to_idx[kv]]
                    mse_k_j = (pk - A_r1) * (pk - A_r2)
                    mse_fk_life[l, ki] += float(mse_k_j.mean()) / n_tr
                    mse_fk_pure_life[l, ki] += float(mse_k_j[:6].mean()) / n_tr
                    num_s = float(0.5 * ((pk * A_r1).mean() + (pk * A_r2).mean()))
                    den_s = max(float((pk * pk).mean()), 1e-12)
                    alpha_s = np.clip(num_s / den_s, 0.0, 2.0)
                    pks = alpha_s * pk
                    mse_sfk_life[l, ki] += float(((pks - A_r1) * (pks - A_r2)).mean()) / n_tr

        fk_means = mse_fk_life.mean(axis=0)
        best_ki = int(np.argmin(fk_means))
        best_k = ks_eval[best_ki]
        best_fk_per_life = mse_fk_life[:, best_ki]
        sfk_means = mse_sfk_life.mean(axis=0)
        best_ski = int(np.argmin(sfk_means))
        fk_pure_means = mse_fk_pure_life.mean(axis=0)
        best_pki = int(np.argmin(fk_pure_means))

        def fmt_arm(vals):
            mu = float(vals.mean())
            se = float(vals.std(ddof=1) / math.sqrt(Dh_l))
            return mu, se

        mu_bfk, se_bfk = fmt_arm(best_fk_per_life)
        mu_kt, se_kt = fmt_arm(mse_arm_life["K_told"])
        print(f"\n  --- n = {n_label} ({n_tr} trials/life x {Dh_l} lives) | best fixed k*={best_k} ---", flush=True)
        print(f"    {'best_fixed_k (k=' + str(best_k) + ')':22s}: MSE = {mu_bfk:8.4f} ± {se_bfk:.4f}  (1.000x best_fk)", flush=True)
        print(f"    {'shrunk_fixed_k (k=' + str(ks_eval[best_ski]) + ')':22s}: MSE = {sfk_means[best_ski]:8.4f} ± {fmt_arm(mse_sfk_life[:, best_ski])[1]:.4f}  ({sfk_means[best_ski]/mu_bfk:.3f}x best_fk) [diag]", flush=True)
        for a in arm_names:
            mu, se = fmt_arm(mse_arm_life[a])
            w_bfk = int((mse_arm_life[a] < best_fk_per_life).sum())
            print(
                f"    {a:22s}: MSE = {mu:8.4f} ± {se:.4f}  ({mu/mu_bfk:6.3f}x best_fk, {mu/mu_kt:6.3f}x K_told | beats fk {w_bfk}/8)",
                flush=True,
            )
        print(
            f"    pure-act 6-dir (1xu)  : best_fk(k={ks_eval[best_pki]})={fk_pure_means[best_pki]:.3f} | "
            f"K_told={mse_arm_pure_life['K_told'].mean():.3f} | eb_mp={mse_arm_pure_life['eb_mp'].mean():.3f} | "
            f"245={mse_arm_pure_life['245_invS'].mean():.3f}",
            flush=True,
        )
        w_avg = w_told_acc.mean(axis=0)
        print(
            f"    K_told weight profile w_b: d1={w_avg[0]:+.3f}, d5={w_avg[4]:+.3f}, d10={w_avg[8]:+.3f}, "
            f"d23-30={w_avg[12]:+.3f}, d76-100={w_avg[16]:+.3f}, d201-300={w_avg[19]:+.3f}, "
            f"d651-850={w_avg[22]:+.3f}, d851-1000={w_avg[23]:+.3f} | min(w)={w_avg.min():+.3f}, sum_d(w)={(w_avg * np.diff(BAND_EDGES)).sum():+.1f}",
            flush=True,
        )
        snap_ks = [k for k in (1, 3, 10, 30, 100, 300, 1000) if k in ks_eval]
        snap_str = "  ".join(f"k={k}:{fk_means[ks_eval.index(k)]:.3f}" for k in snap_ks)
        print(f"    fixed-k curve         : {snap_str}", flush=True)

        summary[n_label] = {
            "best_k": best_k,
            "best_fk": best_fk_per_life,
            "fk_life": mse_fk_life,
            "ks_eval": ks_eval,
            "arms": mse_arm_life,
            "pure_arms": mse_arm_pure_life,
            "pure_fk": mse_fk_pure_life,
            "w_told": w_told_acc,
        }

    ks_eval = summary["1k"]["ks_eval"]
    fk_1k = summary["1k"]["fk_life"].mean(0)
    fk_10k = summary["10k"]["fk_life"].mean(0)
    fk_100k = summary["100k"]["fk_life"].mean(0)
    rel_fk = (fk_1k / fk_1k.min()) * (fk_10k / fk_10k.min()) * (fk_100k / fk_100k.min())
    best_single_idx = int(np.argmin(rel_fk))
    best_single_k = ks_eval[best_single_idx]
    print(f"\n  --- Best SINGLE fixed k across (1k, 10k, 100k): k={best_single_k} ---", flush=True)
    for nl in ("1k", "10k", "100k"):
        sfk = float(summary[nl]["fk_life"][:, best_single_idx].mean())
        bfk = float(summary[nl]["best_fk"].mean())
        kt = float(summary[nl]["arms"]["K_told"].mean())
        emp = float(summary[nl]["arms"]["eb_mp"].mean())
        e245 = float(summary[nl]["arms"]["245_invS"].mean())
        print(
            f"    n={nl:4s}: single_k={best_single_k} {sfk:.4f} | best_fk {bfk:.4f} | K_told {kt:.4f} | "
            f"eb_mp {emp:.4f} ({emp/sfk:.3f}x single_k) | 245_invS {e245:.4f}",
            flush=True,
        )

    if run_raw_1000 and Y_blk_raw is not None:
        print(f"\n  --- Raw H=1000 (NO banding) dimensionality-wall check at n=100k (M={M}) ---", flush=True)
        K_life_raw = np.zeros((Dh_l, 1000, 1000), dtype=np.float64)
        for l in range(Dh_l):
            ya = Y_blk_raw[l, :5].mean(axis=0)
            yb = Y_blk_raw[l, 5:10].mean(axis=0)
            K_life_raw[l] = psd_project((ya.T @ yb + yb.T @ ya) / (2.0 * M), floor=0.0)
        mse_raw_kt = np.zeros(Dh_l)
        mse_raw_mp = np.zeros(Dh_l)
        mse_raw_mle = np.zeros(Dh_l)
        for l in range(Dh_l):
            K_t_raw = K_life_raw[[j for j in range(Dh_l) if j != l]].mean(axis=0)
            for tr in range(3):
                Y_tr = Y_blk_raw[l, tr].astype(np.float64)
                other_blks = [b for b in range(n_blk) if b != tr]
                A_r1 = make_strict_indep_ref(Y_blk_r0[l], Z_blk_rmp[l], blk_rbar[l], other_blks[:5]).sum(axis=1)
                A_r2 = make_strict_indep_ref(Y_blk_r0[l], Z_blk_rmp[l], blk_rbar[l], other_blks[5:]).sum(axis=1)
                V_raw = compute_V_hankel_raw(rt_all[l, tr * 100 : (tr + 1) * 100])
                V_raw_fac = inv_sqrt_psd(V_raw)
                w_kt = joint_weights(K_t_raw, V_raw)
                p_kt = Y_tr @ w_kt
                mse_raw_kt[l] += float(((p_kt - A_r1) * (p_kt - A_r2)).mean()) / 3.0
                S_all = Y_tr.T @ Y_tr
                p_mp = np.empty(M); p_mle = np.empty(M)
                for fi in range(6):
                    mask = (np.arange(M) % 6) == fi
                    Yf = Y_tr[mask]
                    S_sub = S_all - Yf.T @ Yf
                    N_sub = int(M - mask.sum())
                    p_mp[mask] = Yf @ eb_weights_from_S(S_sub, N_sub, V_raw, "eb_mp", V_fac=V_raw_fac)
                    p_mle[mask] = Yf @ eb_weights_from_S(S_sub, N_sub, V_raw, "eb_mle", V_fac=V_raw_fac)
                mse_raw_mp[l] += float(((p_mp - A_r1) * (p_mp - A_r2)).mean()) / 3.0
                mse_raw_mle[l] += float(((p_mle - A_r1) * (p_mle - A_r2)).mean()) / 3.0
        b_kt = float(summary["100k"]["arms"]["K_told"].mean())
        print(
            f"    Raw H=1000 (n=100k): K_told={mse_raw_kt.mean():.4f}±{mse_raw_kt.std(ddof=1)/math.sqrt(Dh_l):.4f} "
            f"({mse_raw_kt.mean()/b_kt:.3f}x banded K_told) | "
            f"eb_mp={mse_raw_mp.mean():.4f} ({mse_raw_mp.mean()/b_kt:.3f}x) | "
            f"eb_mle={mse_raw_mle.mean():.4f} ({mse_raw_mle.mean()/b_kt:.3f}x) | 245_invS=N/A (M<H)",
            flush=True,
        )
        summary["raw1000_100k"] = {
            "K_told": mse_raw_kt,
            "eb_mp": mse_raw_mp,
            "eb_mle": mse_raw_mle,
        }

    return summary


def eval_overshoot(
    Y_blk_raw_r0: np.ndarray,   # (Dh, 11, M, 1000)
    Z_blk_raw_rmp: np.ndarray,  # (Dh, 11, M, 1000)
    blk_rbar: np.ndarray,       # (Dh, 11)
    rt_all: np.ndarray,         # (Dh, 1100, 1000)
    summary_lin: dict,
):
    """Measure noise-debiased split-half overshoot M (Item 244, Lead a44ecfe2) at H_read in {30, 100, 200, 1000}."""
    Dh_l, n_blk, M, H = Y_blk_raw_r0.shape
    print(f"\n================ [ITEM 244 OVERSHOOT AUDIT | M={M}, strictly-indep 500k vs 500k halves] ================", flush=True)
    Y1 = np.stack([make_strict_indep_ref(Y_blk_raw_r0[l], Z_blk_raw_rmp[l], blk_rbar[l], list(range(0, 5))) for l in range(Dh_l)])
    Y2 = np.stack([make_strict_indep_ref(Y_blk_raw_r0[l], Z_blk_raw_rmp[l], blk_rbar[l], list(range(5, 10))) for l in range(Dh_l)])
    S1_all = np.cumsum(Y1, axis=2)
    S2_all = np.cumsum(Y2, axis=2)

    # Also compute exact noise at best fixed k for n=1k, 10k, 100k (per life, from Hankel V_n)
    noise_bfk = {}
    for nl, ne in (("1k", 1), ("10k", 10), ("100k", 100)):
        bk = summary_lin[nl]["best_k"]
        # Variance of sum_{d=1}^{bk} y_d at n_eps episodes = mean over eps of (sum_{d<=bk} rt_{t+d})^2 / (n_eps * L)
        v_life = np.zeros(Dh_l)
        for l in range(Dh_l):
            cs = np.zeros((1100, H + 1), dtype=np.float64)
            cs[:, 1:] = np.cumsum(rt_all[l], axis=1)
            t_idx = np.arange(H)
            hi = np.minimum(t_idx + bk, H)
            ret_k = cs[:, hi] - cs[:, t_idx]  # (1100, 1000)
            # Variance of (1/(ne*L)) sum_{e,t} z_t ret_k = (1/(ne*L)) mean(ret_k^2)
            v_life[l] = float((ret_k ** 2).mean()) / float(ne * H)
        noise_bfk[nl] = (bk, v_life)

    ov_out = {}
    rng = np.random.default_rng(12345)
    for H_read in (30, 100, 200, 1000):
        m2_split_l = np.zeros(Dh_l)
        m2_raw_l = np.zeros(Dh_l)
        a2_split_l = np.zeros(Dh_l)
        m2_null_l = np.zeros(Dh_l)
        for l in range(Dh_l):
            S1 = S1_all[l, :, :H_read]
            S2 = S2_all[l, :, :H_read]
            m2_s, _, m2_r = split_half_overshoot(S1, S2)
            m2_split_l[l] = m2_s
            m2_raw_l[l] = m2_r
            a2_split_l[l] = float((S1[:, -1] * S2[:, -1]).mean())
            # Pure-noise raw overshoot floor for 1000-ep mean curve: simulate diff (S1 - S2)/2
            # Note: (S1 - S2)/2 has the EXACT same noise law as (S1 + S2)/2 - S_true!
            D_noise = 0.5 * (S1 - S2)
            Dn_A = D_noise[:, -1]
            dn_up = np.max(D_noise - np.maximum(0.0, Dn_A)[:, None], axis=1)
            dn_dn = np.max(np.minimum(0.0, Dn_A)[:, None] - D_noise, axis=1)
            m2_null_l[l] = float((np.maximum(0.0, np.maximum(dn_up, dn_dn)) ** 2).mean())

        m2_mu = float(m2_split_l.mean())
        m2_se = float(m2_split_l.std(ddof=1) / math.sqrt(Dh_l))
        a2_mu = float(a2_split_l.mean())
        a2_se = float(a2_split_l.std(ddof=1) / math.sqrt(Dh_l))
        rms_M = math.sqrt(max(m2_mu, 0.0))
        rms_M_se = 0.5 * m2_se / max(rms_M, 1e-9) if m2_mu > 0 else float("nan")
        rms_A = math.sqrt(max(a2_mu, 0.0))
        rms_A_se = 0.5 * a2_se / max(rms_A, 1e-9) if a2_mu > 0 else float("nan")
        # Ratio RMS(M)/RMS(A) with delta-method SE across 8 lives
        ratio_l = np.sqrt(np.maximum(m2_split_l, 0.0)) / np.sqrt(np.maximum(a2_split_l, 1e-9))
        ratio_pool = rms_M / max(rms_A, 1e-9)
        ratio_se = float(ratio_l.std(ddof=1) / math.sqrt(Dh_l))
        rms_raw = math.sqrt(max(float(m2_raw_l.mean()), 0.0))
        rms_null = math.sqrt(max(float(m2_null_l.mean()), 0.0))
        # Also ratio vs noise SD at best fixed k (n=1k, 10k, 100k)
        vs_noise_str = " | ".join(
            f"n={nl}(k*={noise_bfk[nl][0]},sd={math.sqrt(noise_bfk[nl][1].mean()):.3f}): {rms_M/math.sqrt(noise_bfk[nl][1].mean()):.2f}x"
            for nl in ("1k", "10k", "100k")
        )
        print(
            f"  H={H_read:4d}: RMS(M)_split={rms_M:.4f}±{rms_M_se:.4f} (M^2={m2_mu:+.4f}±{m2_se:.4f}) | "
            f"RMS(A)={rms_A:.4f}±{rms_A_se:.4f} | RMS(M)/RMS(A)={ratio_pool:.3f} (life-mean {ratio_l.mean():.3f}±{ratio_se:.3f})",
            flush=True,
        )
        print(
            f"          raw_RMS(M)={rms_raw:.4f} (raw/A={rms_raw/max(rms_A,1e-9):.3f}, null_floor={rms_null:.4f}) | vs noise@best_fk: {vs_noise_str}",
            flush=True,
        )
        ov_out[H_read] = {
            "m2_split_l": m2_split_l,
            "a2_split_l": a2_split_l,
            "m2_raw_l": m2_raw_l,
            "m2_null_l": m2_null_l,
            "ratio_pool": ratio_pool,
            "ratio_se": ratio_se,
        }
    return ov_out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=str, default=DEFAULT_DIR)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--k-act-pca", type=int, default=128)
    args = p.parse_args()

    configure_runtime()
    t0 = time.time()
    run_unit_tests()

    ckpt = torch.load(os.path.join(args.run_dir, "ckpt_ep099.pt"), map_location="cpu", weights_only=False)
    traj = torch.load(os.path.join(args.run_dir, "traj_life.pt"), map_location="cpu", weights_only=False)

    act_lay = FlatLayout(O, (AW, AW), A)
    act_P = ckpt["act_P"].to(DEV)  # (8, 20102)
    sm = torch.from_numpy(ckpt["s_norms"][:, :O]).to(DEV).unsqueeze(1)
    ss = torch.from_numpy(ckpt["s_norms"][:, O : 2 * O]).to(DEV).unsqueeze(1)

    # Fit strictly PRIOR whiteners & u_std from traj_life.pt ep 75..99 (zero leakage into fresh rollouts!)
    life_late = traj["life"][:, 75000:].to(DEV)  # (8, 25000, 41)
    NS_late = ((life_late[:, :, :O] - sm) / ss).clamp(-10.0, 10.0)
    A_late = life_late[:, :, O : O + A]
    with torch.no_grad():
        mu_late, h_late = actor_fwd_with_hidden(act_lay, act_P, NS_late)
        u_late = clipped_gauss_rb_score(A_late, mu_late, SIG) * SIG  # ~N(0, 0.91)
        u_std_prior = u_late.double().pow(2).mean(dim=1).sqrt().clamp(min=0.1)  # (8, 6)
        mu_lin, W_lin, min_e_lin = fit_intercept_whitener(NS_late.double(), O, eps=1e-4)
        k_act_rest = min(args.k_act_pca - 1, AW)
        mu_act, W_act, min_e_act = fit_intercept_whitener(h_late.double(), k_act_rest, eps=1e-3)
        k_act = 1 + k_act_rest
    del life_late, NS_late, A_late, mu_late, h_late, u_late, traj
    print(
        f"Prior whiteners fitted on traj_life ep75..99 | u_std mean={u_std_prior.mean().item():.3f} | "
        f"min_eig lin={min(min_e_lin):.3e}, act(k={k_act})={min(min_e_act):.3e}",
        flush=True,
    )

    # Collect 1 warmup chunk (16 eps) + 69 eval chunks (1,104 eps, take first 1,100 = 11 x 100 blocks)
    t_sim = time.time()
    R_COL = 16
    N_EPS = 1100
    N_CHUNKS = (N_EPS + R_COL - 1) // R_COL  # 69 chunks -> 1,104 eps
    n_env = Dh * R_COL
    env = make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=args.threads)
    gen_col = torch.Generator(device=DEV).manual_seed(244000)

    M_lin = (O + 1) * A       # 108 (indices 0..5 = exact pure-act 1 x u!)
    M_act = k_act * A         # 768 (indices 0..5 = exact pure-act 1 x u!)
    P_band = make_band_matrix()
    P_band_t = torch.from_numpy(P_band).to(DEV, dtype=torch.float32)

    Y_blk_lin_raw = np.zeros((Dh, 11, M_lin, H_EP), dtype=np.float64)
    Y_10k_lin_raw = np.zeros((Dh, 30, M_lin, H_EP), dtype=np.float64)
    Y_1k_lin_raw = np.zeros((Dh, 100, M_lin, H_EP), dtype=np.float32)
    Y_blk_lin_raw_r0 = np.zeros((Dh, 11, M_lin, H_EP), dtype=np.float64)
    Z_blk_lin_ramp = np.zeros((Dh, 11, M_lin, H_EP), dtype=np.float64)

    Y_blk_act = np.zeros((Dh, 11, M_act, B_BANDS), dtype=np.float64)
    Y_10k_act = np.zeros((Dh, 30, M_act, B_BANDS), dtype=np.float64)
    Y_1k_act = np.zeros((Dh, 100, M_act, B_BANDS), dtype=np.float32)
    Y_blk_act_r0 = np.zeros((Dh, 11, M_act, B_BANDS), dtype=np.float64)
    Z_blk_act_ramp = np.zeros((Dh, 11, M_act, B_BANDS), dtype=np.float64)

    r_raw_all = np.zeros((Dh, N_EPS, H_EP), dtype=np.float64)
    rt_causal_all = np.zeros((Dh, N_EPS, H_EP), dtype=np.float64)
    prev_ep_mean = np.zeros((Dh, R_COL), dtype=np.float64)

    mu_lin_f = mu_lin.float().unsqueeze(1)
    W_lin_f = W_lin.float()
    mu_act_f = mu_act.float().unsqueeze(1)
    W_act_f = W_act.float()
    u_inv_std = (1.0 / u_std_prior).float().unsqueeze(1).unsqueeze(1)  # (8, 1, 1, 6)
    ones_r_ramp = torch.ones((1, 1, H_EP), device=DEV, dtype=torch.float32)
    F_ones = torch.fft.rfft(ones_r_ramp, n=2048, dim=-1)  # (1, 1, 1025)

    for ch in range(-1, N_CHUNKS):  # ch = -1 is warmup chunk for strictly causal prev_ep_mean!
        obs, _ = env.reset(seed=[244000 + (ch + 1) * n_env + i for i in range(n_env)])
        env._episode_lengths[:] = 0
        S_ch = torch.empty((Dh, R_COL, H_EP, O), device=DEV, dtype=torch.float32)
        A_ch = torch.empty((Dh, R_COL, H_EP, A), device=DEV, dtype=torch.float32)
        R_ch = torch.empty((Dh, R_COL, H_EP), device=DEV, dtype=torch.float32)
        with torch.no_grad():
            for t in range(H_EP):
                s_t = torch.from_numpy(obs.astype(np.float32).reshape(Dh, R_COL, O)).to(DEV)
                ns_t = ((s_t - sm) / ss).clamp(-10.0, 10.0)
                mu_t = mlp_fwd_only(*act_lay.unpack(act_P), ns_t).clamp(-1.0, 1.0)
                a_t = (mu_t + SIG * torch.randn(Dh, R_COL, A, generator=gen_col, device=DEV)).clamp(-1.0, 1.0)
                obs, pay, term, trunc, _ = env.step(a_t.cpu().numpy().reshape(n_env, A))
                if t < H_EP - 1:
                    assert not np.any(term) and not np.any(trunc)
                S_ch[:, :, t] = s_t
                A_ch[:, :, t] = a_t
                R_ch[:, :, t] = torch.from_numpy(pay.astype(np.float32).reshape(Dh, R_COL)).to(DEV)

        r_np = R_ch.double().cpu().numpy()
        if ch == -1:
            prev_ep_mean = r_np.mean(axis=2)  # (Dh, R_COL)
            continue

        e0 = ch * R_COL
        n_use = min(R_COL, N_EPS - e0)
        rt_np = r_np[:, :n_use] - prev_ep_mean[:, :n_use, None]
        r_raw_all[:, e0 : e0 + n_use] = r_np[:, :n_use]
        rt_causal_all[:, e0 : e0 + n_use] = rt_np
        prev_ep_mean = r_np.mean(axis=2)

        # Compute whitened directions and exact FFT per-delay cross-correlations on GPU
        with torch.no_grad():
            S_u = S_ch[:, :n_use].reshape(Dh, n_use * H_EP, O)
            A_u = A_ch[:, :n_use].reshape(Dh, n_use * H_EP, A)
            NS_u = ((S_u - sm) / ss).clamp(-10.0, 10.0)
            mu_u, h_u = actor_fwd_with_hidden(act_lay, act_P, NS_u)
            u_u = (clipped_gauss_rb_score(A_u, mu_u, SIG) * SIG).reshape(Dh, n_use, H_EP, A) * u_inv_std
            ones_u = torch.ones((Dh, n_use * H_EP, 1), device=DEV, dtype=torch.float32)

            # 1) Linear features M_lin = 108 (col 0 = exact intercept 1 -> dirs 0..5 = pure 1 x u)
            psi_l = torch.cat((ones_u, torch.bmm(NS_u - mu_lin_f, W_lin_f)), dim=-1).reshape(Dh, n_use, H_EP, O + 1)
            z_lin = (psi_l.unsqueeze(-1) * u_u.unsqueeze(-2)).reshape(Dh, n_use, H_EP, M_lin).permute(0, 1, 3, 2)

            rt_t = torch.from_numpy(rt_np.astype(np.float32)).to(DEV)   # (Dh, n_use, H_EP)
            r0_t = R_ch[:, :n_use]                                      # (Dh, n_use, H_EP)
            F_rt = torch.fft.rfft(rt_t, n=2048, dim=-1).unsqueeze(2)    # (Dh, n_use, 1, 1025)
            F_r0 = torch.fft.rfft(r0_t, n=2048, dim=-1).unsqueeze(2)
            F_zl = torch.fft.rfft(z_lin, n=2048, dim=-1)                # (Dh, n_use, M_lin, 1025)
            y_l_c = (torch.fft.irfft(torch.conj(F_zl) * F_rt, n=2048, dim=-1)[..., :H_EP] / H_EP).cpu().numpy()
            y_l_0 = (torch.fft.irfft(torch.conj(F_zl) * F_r0, n=2048, dim=-1)[..., :H_EP] / H_EP).cpu().numpy()
            z_l_rmp = (torch.fft.irfft(torch.conj(F_zl) * F_ones.unsqueeze(2), n=2048, dim=-1)[..., :H_EP] / H_EP).cpu().numpy()
            del psi_l, z_lin, F_zl

            # 2) Actor last-layer features M_act = 768 (project straight to B_BANDS on GPU!)
            psi_a = torch.cat((ones_u, torch.bmm(h_u - mu_act_f, W_act_f)), dim=-1).reshape(Dh, n_use, H_EP, k_act)
            z_act = (psi_a.unsqueeze(-1) * u_u.unsqueeze(-2)).reshape(Dh, n_use, H_EP, M_act).permute(0, 1, 3, 2)
            F_za = torch.fft.rfft(z_act, n=2048, dim=-1)
            y_a_c_raw = torch.fft.irfft(torch.conj(F_za) * F_rt, n=2048, dim=-1)[..., :H_EP] / H_EP
            y_a_0_raw = torch.fft.irfft(torch.conj(F_za) * F_r0, n=2048, dim=-1)[..., :H_EP] / H_EP
            z_a_rmp_raw = torch.fft.irfft(torch.conj(F_za) * F_ones.unsqueeze(2), n=2048, dim=-1)[..., :H_EP] / H_EP
            y_a_c = (y_a_c_raw @ P_band_t.T).cpu().numpy()
            y_a_0 = (y_a_0_raw @ P_band_t.T).cpu().numpy()
            z_a_rmp = (z_a_rmp_raw @ P_band_t.T).cpu().numpy()
            del psi_a, z_act, F_za, y_a_c_raw, y_a_0_raw, z_a_rmp_raw

        # Accumulate into blocks, 10k sub-blocks, and 1k episodes
        for i in range(n_use):
            ep_i = e0 + i
            blk_i = ep_i // 100
            Y_blk_lin_raw[:, blk_i] += y_l_c[:, i] / 100.0
            Y_blk_lin_raw_r0[:, blk_i] += y_l_0[:, i] / 100.0
            Z_blk_lin_ramp[:, blk_i] += z_l_rmp[:, i] / 100.0

            Y_blk_act[:, blk_i] += y_a_c[:, i] / 100.0
            Y_blk_act_r0[:, blk_i] += y_a_0[:, i] / 100.0
            Z_blk_act_ramp[:, blk_i] += z_a_rmp[:, i] / 100.0

            if ep_i < 300:
                Y_10k_lin_raw[:, ep_i // 10] += y_l_c[:, i] / 10.0
                Y_10k_act[:, ep_i // 10] += y_a_c[:, i] / 10.0
            if ep_i < 100:
                Y_1k_lin_raw[:, ep_i] = y_l_c[:, i].astype(np.float32)
                Y_1k_act[:, ep_i] = y_a_c[:, i].astype(np.float32)

    env.close()
    ep_rets = r_raw_all.sum(axis=2)
    print(
        f"Collected {N_EPS} fresh eps x {Dh} lives (+16 warmup) in {time.time()-t_sim:.1f}s | "
        f"mean ret={ep_rets.mean():.0f}, causal rt_ep SD={rt_causal_all.sum(2).std(1).mean():.0f}",
        flush=True,
    )

    blk_rbar = r_raw_all.reshape(Dh, 11, 100, H_EP).mean(axis=(2, 3))  # (Dh, 11)

    # Banded versions for M_lin
    Y_blk_lin = band_reduce(Y_blk_lin_raw, P_band)
    Y_10k_lin = band_reduce(Y_10k_lin_raw, P_band)
    Y_1k_lin = band_reduce(Y_1k_lin_raw.astype(np.float64), P_band).astype(np.float32)
    Y_blk_lin_r0 = band_reduce(Y_blk_lin_raw_r0, P_band)
    Z_blk_lin_rmp_b = band_reduce(Z_blk_lin_ramp, P_band)

    # Evaluate M_lin = 108 (primary, with exact fixed-k + raw H=1000 check) and M_act = 768
    t_eval = time.time()
    sum_lin = eval_arms_for_feature_set(
        "PRIMARY: Linear state x act [1, s_hat] x u",
        Y_blk_lin, Y_10k_lin, Y_1k_lin,
        Y_blk_lin_raw, Y_10k_lin_raw, Y_1k_lin_raw,
        rt_causal_all, Y_blk_lin_r0, Z_blk_lin_rmp_b, blk_rbar, P_band,
        run_raw_1000=True,
    )
    sum_act = eval_arms_for_feature_set(
        f"SECONDARY: Actor last-layer [1, h_act](top {k_act}) x u",
        Y_blk_act, Y_10k_act, Y_1k_act,
        None, None, None,
        rt_causal_all, Y_blk_act_r0, Z_blk_act_ramp, blk_rbar, P_band,
        run_raw_1000=False,
    )
    ov_res = eval_overshoot(Y_blk_lin_raw_r0, Z_blk_lin_ramp, blk_rbar, rt_causal_all, sum_lin)

    out_path = os.path.join(args.run_dir, "delay_belief_eb_v1.pt")
    torch.save(
        {
            "args": vars(args),
            "ep_rets_mean": ep_rets.mean(axis=1),
            "sum_lin": sum_lin,
            "sum_act": sum_act,
            "overshoot": ov_res,
        },
        out_path,
    )
    print(f"\nSaved {out_path} | eval {time.time()-t_eval:.1f}s | total wall {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
