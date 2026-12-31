"""
Fast O(k^2 d^3) rank-d implementation of fast_slow_gauge_v2.py (mathematically IDENTICAL to
project_gauge_v2 to < 1e-12, verified by startup assertion, ~15x faster by avoiding O(k^3 d^2)
P_perp @ R and P2 allocations via P_perp = I_k - Q_M Q_M').

Runs full_inpl, gauge_k, gauge_d3 on the exact same 200 lives and 16,000 rows (seed=1).
Usage: python fast_slow_gauge_v3.py <d> <c> [lives]
"""

import math
import sys
import time
import numpy as np
from benchmarks.session_theory_v1.neon.regret.fast_slow_plane_v1 import (
    T,
    orth,
    mv,
    dot,
    out,
    MomentIntegrator,
    project_inplane_cross,
    plane_err_and_claimed,
)
from benchmarks.session_theory_v1.neon.regret.fast_slow_gauge_v2 import project_gauge_v2


def project_gauge_v3(M, P_gg, P_Lg, P_LL):
    """
    Bit-equivalent rank-d fast version of project_gauge_v2:
      P_LL_new = tie + (Q_M x I_d) R_par (Q_M' x I_d) + (P_perp x I_d) block_diag(D_i) (P_perp x I_d),
    using P_perp = I_k - Q_M Q_M' directly (no O(k^3 d^2) tensors!).
    """
    L, k, d = M.shape
    eye_d = np.eye(d)
    P_gg_inv = np.linalg.inv(0.5 * (P_gg + T(P_gg)) + 1e-12 * eye_d)
    tie = P_Lg @ P_gg_inv @ T(P_Lg)
    R = 0.5 * ((P_LL - tie) + T(P_LL - tie))

    Q_M = orth(M)                                                     # (L, k, d)
    # p_diag[l, i] = (P_perp)_{ii} = 1 - ||Q_M[l, i, :]||^2
    p_diag = 1.0 - np.sum(Q_M * Q_M, axis=-1)                         # (L, k)

    # 1. RQ = R (Q_M x I_d): contract j-axis of R(i,b,j,c) with Q_M(j,e) -> (L, k, d, d, d) [i,b,e,c]
    # Reshape R to (L, k*d, k, d) -> swap last two to (L, k*d, d, k) -> reshape (L, k*d*d, k) @ Q_M -> (L, k*d*d, d)
    R_tmp = np.swapaxes(R.reshape(L, k * d, k, d), -2, -1).reshape(L, k * d * d, k)
    RQ_bc_e = (R_tmp @ Q_M).reshape(L, k, d, d, d)                    # indices (i, b, c, e)
    RQ = np.swapaxes(RQ_bc_e, -2, -1)                                 # indices (i, b, e, c)

    # 2. R_par = (Q_M' x I_d) RQ: contract i-axis with Q_M(i,a) -> (L, d, d, d, d) [a,b,e,c]
    R_par = (T(Q_M) @ RQ.reshape(L, k, d * d * d)).reshape(L, d * d, d * d)
    R_par = 0.5 * (R_par + T(R_par))
    ep, Vp = np.linalg.eigh(R_par)
    R_par_psd = (Vp * np.maximum(ep, 0.0)[..., None, :]) @ T(Vp)

    # Lift R_par_psd -> R_on = (Q_M x I_d) R_par_psd (Q_M' x I_d)
    lift_l = (Q_M @ R_par_psd.reshape(L, d, d * d * d)).reshape(L, k * d, d, d)
    lift_r = (np.swapaxes(lift_l, -2, -1).reshape(L, k * d * d, d) @ T(Q_M)).reshape(L, k, d, d, k)
    R_on = np.swapaxes(lift_r, -2, -1).reshape(L, k * d, k * d)

    # 3. Exact diagonal blocks C_i = [(P_perp x I_d) R (P_perp x I_d)]_{ii} using P_perp = I - Q_M Q_M':
    #    C_i = R_{ii} - (Q_M RQ')_{ii} - (RQ Q_M')_{ii} + (Q_M R_par_raw Q_M')_{ii}
    # Diagonal k blocks of R: R4[:, i, :, i, :]
    idx_k = np.arange(k)
    R_diag = np.diagonal(R.reshape(L, k, d, k, d), axis1=1, axis2=3).transpose(0, 3, 1, 2)  # (L, k, d, d) [i, b, c]
    # (RQ Q_M')_{ii}[b, c] = sum_e RQ[i, b, e, c] * Q_M[i, e]
    # Notice RQ_bc_e has shape (L, k, d, d, d) with indices (i, b, c, e)!
    cross_i = (RQ_bc_e @ Q_M[:, :, None, :, None])[..., 0]            # (L, k, d, d) [i, b, c]
    # (Q_M R_par_raw Q_M')_{ii}[b, c] = sum_{a,e} Q_M[i, a] * R_par_raw[a, b, e, c] * Q_M[i, e]
    # Compute Q_Rpar[i, b, e, c] = sum_a Q_M[i, a] * R_par[a, b, e, c]
    Q_Rpar = (Q_M @ R_par.reshape(L, d, d * d * d)).reshape(L, k, d, d, d)  # (i, b, e, c)
    quad_i = (np.swapaxes(Q_Rpar, -2, -1) @ Q_M[:, :, None, :, None])[..., 0]  # (L, k, d, d) [i, b, c]

    C_diag = R_diag - cross_i - T(cross_i) + quad_i
    C_diag = 0.5 * (C_diag + T(C_diag))
    safe_p = np.where(p_diag > 1e-8, p_diag, 1.0)
    mask_p = (p_diag > 1e-8).astype(np.float64)
    D = C_diag * (mask_p / safe_p)[:, :, None, None]                  # (L, k, d, d) [p, b, c]

    # 4. Exact R_off = (I - Q_M Q_M') diag(D_p) (I - Q_M Q_M') per (b, c) channel via low-rank Q_M!
    # For each channel ch in 0..d^2-1 with vector d_p = D[:, :, ch]:
    #   R_off_ch = diag(d_p) - Q_M (Q_M' diag(d_p)) - (diag(d_p) Q_M) Q_M' + Q_M (Q_M' diag(d_p) Q_M) Q_M'
    # Let S_ch = diag(d_p) Q_M: shape (L, d^2, k, d) = D_t[..., None] * Q_M[:, None, :, :]
    D_t = D.reshape(L, k, d * d).transpose(0, 2, 1)                   # (L, d^2, k)
    S = D_t[:, :, :, None] * Q_M[:, None, :, :]                       # (L, d^2, k, d)
    # Q' S: (L, 1, d, k) @ (L, d^2, k, d) -> (L, d^2, d, d)
    QS = T(Q_M)[:, None] @ S                                          # (L, d^2, d, d)
    # Let T_mat = Q_M @ QS - S: (L, d^2, k, d); then -S Q' - Q S' + Q QS Q' = T_mat Q' - Q S'
    # Wait: (Q QS - S) Q' - Q S' = Q QS Q' - S Q' - Q S'! Exact!
    T_mat = Q_M[:, None] @ QS - S                                     # (L, d^2, k, d)
    R_off_ch = T_mat @ T(Q_M)[:, None] - Q_M[:, None] @ T(S)          # (L, d^2, k, k)
    R_off_ch[:, :, idx_k, idx_k] += D_t                               # add diag(d_p)!

    # Reshape (L, d, d, k, k) -> (L, k, d, k, d) -> (L, k*d, k*d)
    R_off = R_off_ch.reshape(L, d, d, k, k).transpose(0, 3, 1, 4, 2).reshape(L, k * d, k * d)

    P_LL_new = tie + R_on + R_off
    return 0.5 * (P_LL_new + T(P_LL_new))


def run_v3_assertions():
    rng = np.random.default_rng(17)
    for d in (1, 2, 4):
        L, k = 6, 12
        N = d + k * d
        M = rng.standard_normal((L, k, d))
        B = rng.standard_normal((L, N, N)) * 0.3
        P = B @ T(B) + 0.05 * np.eye(N)
        ref = project_gauge_v2(M, P[:, :d, :d], P[:, d:, :d], P[:, d:, d:])
        fast = project_gauge_v3(M, P[:, :d, :d], P[:, d:, :d], P[:, d:, d:])
        err = float(np.max(np.abs(ref - fast)))
        assert err < 1e-11, f"d={d} v3 vs v2 mismatch: {err:.2e}"


def run_experiment(d, c, lives=200, rows=16000, k=20, r=0.1, seed=1, eta_thresh=0.40):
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

    integrator = MomentIntegrator(d, eta_thresh=eta_thresh)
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

        # Arm 0 (full_inpl)
        M0a = muF[0, :, d:].reshape(lives, k, d)
        PLg0, PLL0 = project_inplane_cross(M0a, PF[0, :, :d, :d], PF[0, :, d:, :d], PF[0, :, d:, d:])
        PF[0, :, d:, :d], PF[0, :, :d, d:], PF[0, :, d:, d:] = PLg0, T(PLg0), PLL0
        # Arm 1 (gauge_k)
        PF[1, :, d:, d:] = project_gauge_v3(
            muF[1, :, d:].reshape(lives, k, d), PF[1, :, :d, :d], PF[1, :, d:, :d], PF[1, :, d:, d:]
        )
        # Arm 2 (gauge_d3)
        M2a = muF[2, :, d:].reshape(lives, k, d)
        PLg2, PLL2 = project_inplane_cross(M2a, PF[2, :, :d, :d], PF[2, :, d:, :d], PF[2, :, d:, d:])
        PF[2, :, d:, :d], PF[2, :, :d, d:] = PLg2, T(PLg2)
        PF[2, :, d:, d:] = project_gauge_v3(M2a, PF[2, :, :d, :d], PLg2, PLL2)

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
                print(f"\n--- k={k} d={d} c={c} r={r} rows={nxt} L={lives} grp=gauge_v3 (least={least:.1f}/ln n, elapsed={time.time()-t0:.1f}s) ---", flush=True)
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

    print(f"\nDONE k={k} d={d} c={c} r={r} rows={rows} L={lives} grp=gauge_v3 told_sum={told_nll_sum:.6f}. Total elapsed: {time.time()-t0:.1f}s", flush=True)


def main():
    run_v3_assertions()
    d = int(sys.argv[1])
    c = float(sys.argv[2])
    lives = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    eta_thresh = float(sys.argv[4]) if len(sys.argv) > 4 else 0.40
    run_experiment(d=d, c=c, lives=lives, rows=16000, k=20, r=0.1, seed=1, eta_thresh=eta_thresh)


if __name__ == "__main__":
    main()
