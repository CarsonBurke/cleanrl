"""
Exact trace-conserving gauge-block & in-plane cross test on the EXACT SAME 200 lives and
16,000 rows as fast_slow_plane_v1.py (seed=1, verified by identical told_sum).

Why v2: in fast_slow_plane_v1.py, project_cheap_gauge contracted off-plane variance by
(P_perp)_{ii}^2 on every row (shrinking off-plane claim -> 1e-18). The exact trace-conserving,
fixed-point projection onto col(M) x I_d + per-input col(M)^perp is:
  C_i = [(P_perp x I_d) R (P_perp x I_d)]_{ii},   D_i = C_i / (P_perp)_{ii},
  R_new = (Q_M x I_d) R_par (Q_M' x I_d) + (P_perp x I_d) block_diag(D_1..D_k) (P_perp x I_d).
This is:
  - 100% PSD for every R >= 0,
  - EXACT fixed point on R = (Q_M x I_d) R_par (Q_M' x I_d) + P_perp x Sig (0 shrinkage!),
  - EXACTLY conserves off-plane trace tr((P_perp x I_d) R (P_perp x I_d)) to machine precision,
  - Uses O(k d^2 + d^4) slow-covariance memory (same as "each" + one d^2 x d^2 on-plane block).

Compares 3 arms on the exact same 200 lives & 16,000 rows as fast_slow_plane_v1.py:
  1. full_inpl - Full O(k^2 d^2) slow cov, ONLY d^3 in-plane cross (P_par x I_d) P_{Lg}.
  2. gauge_k   - O(k d^2 + d^4) trace-conserving gauge-block cov + full k*d^2 cross.
  3. gauge_d3  - O(k d^2 + d^4) trace-conserving gauge-block cov + ONLY d^3 in-plane cross.

Pre-registered guesses (written before running):
1. At d=1,2,4 and c=0.99, 0.999, gauge_k cures BOTH 558's wrong-length drift AND each's rising
   /ln n (bringing late /ln n right down near full's ~1.2-1.6x with |M|^2/d ~ 1.00 and honest
   claimed/true plane error ~1.0x), while keeping each's 0/200 stuck lives.
2. full_inpl (d^3 cross on full cov) and gauge_d3 (d^3 cross + O(k d^2 + d^4) cov) achieve
   nearly the same late /ln n as full / gauge_k (showing the (k-d)d^2 off-plane cross can go
   late, with only a modest early cost before col(M) aligns with U).

Usage: python fast_slow_gauge_v2.py <d> <c> [lives]
"""

import math
import sys
import time
import numpy as np
from benchmarks.session_theory_v1.neon.regret.fast_slow_plane_v1 import (
    T,
    tr,
    orth,
    mv,
    dot,
    out,
    MomentIntegrator,
    project_inplane_cross,
    plane_err_and_claimed,
)


def project_gauge_v2(M, P_gg, P_Lg, P_LL):
    """
    Exact PSD, trace-conserving, fixed-point O(k d^2 + d^4) projection of P_LL:
      P_LL_new = tie + (Q_M x I_d) R_par (Q_M' x I_d) + (P_perp x I_d) block_diag(D_i) (P_perp x I_d),
    where D_i = [(P_perp x I_d) R (P_perp x I_d)]_{ii} / (P_perp)_{ii}.
    """
    L, k, d = M.shape
    eye_d = np.eye(d)
    P_gg_inv = np.linalg.inv(0.5 * (P_gg + T(P_gg)) + 1e-12 * eye_d)
    tie = P_Lg @ P_gg_inv @ T(P_Lg)
    R = 0.5 * ((P_LL - tie) + T(P_LL - tie))

    Q_M = orth(M)                                                     # (L, k, d)
    P_perp = np.eye(k)[None] - Q_M @ T(Q_M)                           # (L, k, k)
    p_diag = np.diagonal(P_perp, axis1=-2, axis2=-1)                  # (L, k)

    # (a) Exact on-plane d^2 x d^2 gauge block
    tmp_l = (T(Q_M) @ R.reshape(L, k, d * k * d)).reshape(L, d * d, k, d)
    tmp_r = (np.swapaxes(tmp_l, -2, -1).reshape(L, d * d * d, k) @ Q_M).reshape(L, d, d, d, d)
    R_par = np.swapaxes(tmp_r, -2, -1).reshape(L, d * d, d * d)
    R_par = 0.5 * (R_par + T(R_par))
    ep, Vp = np.linalg.eigh(R_par)
    R_par = (Vp * np.maximum(ep, 0.0)[..., None, :]) @ T(Vp)

    lift_l = (Q_M @ R_par.reshape(L, d, d * d * d)).reshape(L, k * d, d, d)
    lift_r = (np.swapaxes(lift_l, -2, -1).reshape(L, k * d * d, d) @ T(Q_M)).reshape(L, k, d, d, k)
    R_on = np.swapaxes(lift_r, -2, -1).reshape(L, k * d, k * d)

    # (b) Exact trace-conserving off-plane per-input D_i = C_i / (P_perp)_{ii}
    RP = (P_perp @ R.reshape(L, k, d * k * d)).reshape(L, k, d, k, d)
    C_diag = (np.swapaxes(RP, -2, -1) @ P_perp[:, :, None, :, None])[..., 0]  # (L, k, d, d)
    C_diag = 0.5 * (C_diag + T(C_diag))
    safe_p = np.where(p_diag > 1e-8, p_diag, 1.0)
    mask_p = (p_diag > 1e-8).astype(np.float64)
    D = C_diag * (mask_p / safe_p)[:, :, None, None]                  # (L, k, d, d)

    # Reconstruct (P_perp x I_d) block_diag(D_1..D_k) (P_perp x I_d) via 1 BLAS matmul:
    # R_off[l, i, b, j, c] = sum_p P_perp[l, i, p] * P_perp[l, j, p] * D[l, p, b, c]
    P2 = (P_perp[:, :, None, :] * P_perp[:, None, :, :]).reshape(L, k * k, k)
    R_off = (P2 @ D.reshape(L, k, d * d)).reshape(L, k, k, d, d)
    R_off = R_off.transpose(0, 1, 3, 2, 4).reshape(L, k * d, k * d)

    P_LL_new = tie + R_on + R_off
    return 0.5 * (P_LL_new + T(P_LL_new))


def run_v2_assertions():
    rng = np.random.default_rng(13)
    L, k, d = 6, 12, 2
    N = d + k * d
    M = rng.standard_normal((L, k, d))
    Q_M = orth(M)
    P_perp = np.eye(k)[None] - Q_M @ T(Q_M)

    # 1. Exact fixed point on tie + R_on(R_par) + P_perp x Sig (ZERO shrinkage!)
    A = rng.standard_normal((L, d, d)) * 0.4
    Pgg = A @ T(A) + 0.2 * np.eye(d)
    PLg = rng.standard_normal((L, k * d, d)) * 0.2
    tie = PLg @ np.linalg.inv(Pgg) @ T(PLg)
    Rp = rng.standard_normal((L, d * d, d * d)) * 0.3
    Rp = Rp @ T(Rp) + 0.1 * np.eye(d * d)
    lift_l = (Q_M @ Rp.reshape(L, d, d * d * d)).reshape(L, k * d, d, d)
    lift_r = (np.swapaxes(lift_l, -2, -1).reshape(L, k * d * d, d) @ T(Q_M)).reshape(L, k, d, d, k)
    R_on = np.swapaxes(lift_r, -2, -1).reshape(L, k * d, k * d)
    S = rng.standard_normal((L, d, d)) * 0.3
    Sig = S @ T(S) + 0.05 * np.eye(d)
    R_iso_off = (P_perp[:, :, None, :, None] * Sig[:, None, :, None, :]).reshape(L, k * d, k * d)
    PLL_exact = tie + R_on + R_iso_off
    PLL_proj = project_gauge_v2(M, Pgg, PLg, PLL_exact)
    assert np.max(np.abs(PLL_proj - PLL_exact)) < 1e-11, f"fixed point err {np.max(np.abs(PLL_proj - PLL_exact))}"

    # 2. Exact PSD + exact on-plane preservation + exact off-plane trace conservation on arbitrary P
    B = rng.standard_normal((L, N, N)) * 0.3
    P = B @ T(B) + 0.05 * np.eye(N)
    PLL_g = project_gauge_v2(M, P[:, :d, :d], P[:, d:, :d], P[:, d:, d:])
    Pg = P.copy()
    Pg[:, d:, d:] = PLL_g
    assert np.min(np.linalg.eigvalsh(Pg)) > -1e-10
    # Exact off-plane trace conservation: tr((P_perp x I_d) (P_LL - tie)) unchanged!
    tie2 = P[:, d:, :d] @ np.linalg.inv(P[:, :d, :d]) @ P[:, :d, d:]
    R_old = (P[:, d:, d:] - tie2).reshape(L, k, d, k, d)
    R_new = (PLL_g - tie2).reshape(L, k, d, k, d)
    tr_old = np.einsum("lij,libjb->l", P_perp, R_old)
    tr_new = np.einsum("lij,libjb->l", P_perp, R_new)
    assert np.max(np.abs(tr_old - tr_new)) < 1e-11, f"trace err {np.max(np.abs(tr_old - tr_new))}"


def run_experiment(d, c, lives=200, rows=16000, k=20, r=0.1, seed=1):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    U = orth(rng.standard_normal((lives, k, d)))
    g = rng.standard_normal((lives, d))
    M0 = orth(rng.standard_normal((lives, k, d))) * math.sqrt(d / k)
    v0 = (1.0 - d / k) / k

    NAMES = ("full_inpl", "gauge_k", "gauge_d3")
    nF = len(NAMES)
    N = d + k * d
    idx_g = np.arange(d)
    idx_L = np.arange(d, N)
    muF = np.zeros((nF, lives, N), dtype=np.float64)
    muF[:, :, d:] = M0.reshape(lives, k * d)[None]
    PF = np.zeros((nF, lives, N, N), dtype=np.float64)
    PF[:, :, idx_g, idx_g] = 1.0
    PF[:, :, idx_L, idx_L] = v0

    mt = np.zeros((lives, d))
    St = np.broadcast_to(np.eye(d), (lives, d, d)).copy()
    told_nll_sum = 0.0

    integrator = MomentIntegrator(d, eta_thresh=0.40)
    log_ex = np.zeros((nF, lives), dtype=np.float64)
    last_log = None
    nxt = 1000
    eye_d = np.eye(d)
    eye_2d = np.eye(2 * d)
    nll = lambda e, v: 0.5 * (np.log(2.0 * math.pi * v) + (e * e) / v)

    def filt_t(m, S, h, y_v, r_v):
        Sh = mv(S, h)
        vv = (dot(h, Sh) + r_v)[:, None]
        return m + Sh * (y_v[:, None] - dot(h, m)[:, None]) / vv, S - out(Sh, Sh) / vv[..., None]

    for t in range(rows):
        x = rng.standard_normal((lives, k))
        hU = np.einsum("lki,lk->li", U, x)
        y = dot(hU, g) + math.sqrt(r) * rng.standard_normal(lives)

        vt = dot(hU, mv(St, hU)) + r
        nll_told = nll(y - dot(hU, mt), vt)
        told_nll_sum += float(nll_told.sum())

        mg = muF[:, :, :d]
        M_cur = muF[:, :, d:].reshape(nF, lives, k, d)
        mu_u = np.einsum("alij,li->alj", M_cur, x)
        Pgg = PF[:, :, :d, :d]
        PLg = PF[:, :, d:, :d].reshape(nF, lives, k, d, d)
        Pug = np.einsum("alikj,li->alkj", PLg, x)
        Pgu = T(Pug)
        PLL_5 = PF[:, :, d:, d:].reshape(nF, lives, k * d, k, d)
        PLu = np.einsum("alpkj,lk->alpj", PLL_5, x)
        Puu = np.einsum("alikj,li->alkj", PLu.reshape(nF, lives, k, d, d), x)

        log_pyF, g1, u1, Qn = integrator(mg, mu_u, Pgg, Pgu, Puu, y[None], r)
        log_ex += (-log_pyF) - nll_told[None]

        Q_old = np.empty((nF, lives, 2 * d, 2 * d), dtype=np.float64)
        Q_old[:, :, :d, :d], Q_old[:, :, :d, d:], Q_old[:, :, d:, :d], Q_old[:, :, d:, d:] = Pgg, Pgu, Pug, Puu
        Q_old = 0.5 * (Q_old + T(Q_old)) + 1e-12 * eye_2d
        C_zw = np.empty((nF, lives, N, 2 * d), dtype=np.float64)
        C_zw[:, :, :d, :d], C_zw[:, :, :d, d:], C_zw[:, :, d:, :d], C_zw[:, :, d:, d:] = Pgg, Pgu, PF[:, :, d:, :d], PLu
        B = C_zw @ np.linalg.inv(Q_old)
        dm = np.concatenate([g1 - mg, u1 - mu_u], axis=-1)
        muF = muF + (B @ dm[..., None])[..., 0]
        PF = PF - B @ (Q_old - Qn) @ T(B)
        PF = 0.5 * (PF + T(PF))

        # Arm 0 (full_inpl): d^3 in-plane cross, full P_LL
        M0a = muF[0, :, d:].reshape(lives, k, d)
        PLg0, PLL0 = project_inplane_cross(M0a, PF[0, :, :d, :d], PF[0, :, d:, :d], PF[0, :, d:, d:])
        PF[0, :, d:, :d], PF[0, :, :d, d:], PF[0, :, d:, d:] = PLg0, T(PLg0), PLL0
        # Arm 1 (gauge_k): full cross + exact trace-conserving gauge_v2 cov
        PF[1, :, d:, d:] = project_gauge_v2(
            muF[1, :, d:].reshape(lives, k, d), PF[1, :, :d, :d], PF[1, :, d:, :d], PF[1, :, d:, d:]
        )
        # Arm 2 (gauge_d3): d^3 in-plane cross + exact trace-conserving gauge_v2 cov
        M2a = muF[2, :, d:].reshape(lives, k, d)
        PLg2, PLL2 = project_inplane_cross(M2a, PF[2, :, :d, :d], PF[2, :, d:, :d], PF[2, :, d:, d:])
        PF[2, :, d:, :d], PF[2, :, :d, d:] = PLg2, T(PLg2)
        PF[2, :, d:, d:] = project_gauge_v2(M2a, PF[2, :, :d, :d], PLg2, PLL2)

        # Drift
        muF[:, :, :d] *= c
        PF[:, :, :d, :] *= c
        PF[:, :, :, :d] *= c
        PF[:, :, idx_g, idx_g] += 1.0 - c * c

        mt, St = filt_t(mt, St, hU, y, r)
        mt, St = c * mt, c * c * St + (1.0 - c * c) * eye_d
        g = c * g + math.sqrt(1.0 - c * c) * rng.standard_normal((lives, d))

        if t + 1 == nxt:
            least = d * (k - d) / 2.0
            if nxt in (4000, 8000, 16000):
                print(f"\n--- k={k} d={d} c={c} r={r} rows={nxt} L={lives} grp=gauge_v2 (least={least:.1f}/ln n, elapsed={time.time()-t0:.1f}s) ---", flush=True)
                for ai, name in enumerate(NAMES):
                    gr = np.zeros(lives) if last_log is None else (log_ex[ai] - last_log[ai]) / math.log(2.0)
                    M_a = muF[ai, :, d:].reshape(lives, k, d)
                    terr, cerr = plane_err_and_claimed(M_a, PF[ai, :, d:, d:], U)
                    norm2_d = np.sum(M_a * M_a, axis=(-1, -2)) / d
                    stuck_abs = int(np.sum(terr > 0.1))
                    stuck_rel = int(np.sum(terr / d > 0.1))
                    print(f"  {name:9s} | logEx {log_ex[ai].mean():7.1f}+-{log_ex[ai].std()/lives**.5:4.1f} "
                          f"med {np.median(log_ex[ai]):6.1f} max {log_ex[ai].max():7.1f} | "
                          f"/ln n {gr.mean():5.1f}+-{gr.std()/lives**.5:3.1f} ({gr.mean()/least:4.2f}x) | "
                          f"stuck {stuck_abs:3d}/{lives} (rel {stuck_rel:3d}) | "
                          f"plane true {np.median(terr):.2e} claim {np.median(cerr):.2e} ({np.median(cerr/np.maximum(terr,1e-15)):.2f}x) | "
                          f"|M|^2/d {np.median(norm2_d):.2f}",
                          flush=True)
            last_log = log_ex.copy()
            nxt *= 2

    print(f"\nDONE k={k} d={d} c={c} r={r} rows={rows} L={lives} grp=gauge_v2 told_sum={told_nll_sum:.6f}. Total elapsed: {time.time()-t0:.1f}s", flush=True)


def main():
    run_v2_assertions()
    d = int(sys.argv[1])
    c = float(sys.argv[2])
    lives = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    run_experiment(d=d, c=c, lives=lives, rows=16000, k=20, r=0.1, seed=1)


if __name__ == "__main__":
    main()
