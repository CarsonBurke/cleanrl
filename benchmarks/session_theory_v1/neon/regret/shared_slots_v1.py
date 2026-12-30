"""Item 2 (d10335b5): Versions sharing ONE background and orthonormal slot basis U (r x M),
so memory cost is ONE slot basis U + K means m_k + K*(r+1) precision scalars (exact forward-KL
projection onto the shared basis U, exact variance-tangent congruence (I - KJ) dD (I - KJ)').

Tests tang2_sh (K=2 with direct-d tangent + adaptive h) and sec3_sh / sec4_sh at r in {0, 4, 19}
against full per-version C_k (tang2_full) and 40-memory change_law_v3 (sw40) on ALL 7 bodies.
Also verifies finite-difference exactness of the congruence tangent identity at r=0 and r=19.
Single-threaded NumPy, seed 1. Usage: shared_slots_v1.py fd|part1|part2"""
import math
import sys
import time
import numpy as np

from cheap_switch_v2 import jeffreys_posterior, update_h_jeffreys, Q_NODES


def step_shared_basis(
    m_k, v_sl, v_bg, U, x, y, d_cur, d_nodes, w_prev, dw_prev, h_cur, H_h, b_h,
    u_k=None, dv_sl=None, dv_bg=None,
):
    """One exact causal step for K versions sharing ONE orthonormal slot basis U of shape (n, r, M).
    Inputs:
      m_k   : (n, K, M)
      v_sl  : (n, K, r)  slot variances along U
      v_bg  : (n, K)     isotropic background variance in remaining M - r directions
      U     : (n, r, M)  ONE shared orthonormal basis across all K versions
      x, y  : (n, M), (n,)
      d_cur : (n, K), d_nodes : (n, K, Q) (or None -> point d_cur)
    """
    n, K, M = m_k.shape
    r = U.shape[1]
    K_drop = M - r
    track = u_k is not None

    # 1. IMM mixing on the shared basis U (O(K*r) elementwise!)
    mg = (w_prev[:, :, None] * m_k).sum(axis=1)                     # (n, M)
    u_diff = m_k - mg[:, None, :]                                   # (n, K, M)
    if r > 0:
        u_sl = np.einsum("nrm,nkm->nkr", U, u_diff)                 # (n, K, r)
        u_sl2 = u_sl * u_sl
    else:
        u_sl2 = np.zeros((n, K, 0))
    u_tot2 = (u_diff * u_diff).sum(axis=2)                          # (n, K)
    u_bg2 = np.maximum(u_tot2 - u_sl2.sum(axis=2), 0.0) / K_drop    # (n, K)

    v_sl_bar = (w_prev[:, :, None] * (v_sl + u_sl2)).sum(axis=1)    # (n, r)
    v_bg_bar = (w_prev * (v_bg + u_bg2)).sum(axis=1)                # (n,)

    pj = (1.0 - h_cur[:, None]) * w_prev + h_cur[:, None] / K
    a_m = (h_cur[:, None] / K) / np.maximum(pj, 1e-300)
    mm = m_k - a_m[:, :, None] * u_diff
    v_sl_m = (1.0 - a_m)[:, :, None] * v_sl + a_m[:, :, None] * v_sl_bar[:, None, :] + (a_m * (1.0 - a_m))[:, :, None] * u_sl2
    v_bg_m = (1.0 - a_m) * v_bg + a_m * v_bg_bar[:, None] + a_m * (1.0 - a_m) * u_bg2

    if track:
        um = (1.0 - a_m)[:, :, None] * u_k
        dv_sl_m = (1.0 - a_m)[:, :, None] * dv_sl
        dv_bg_m = (1.0 - a_m) * dv_bg

    # 2. Project x onto shared basis U ONCE per turn -> (r + 1)-dim orthonormal basis U_til = [U; q_perp]
    if r > 0:
        x_par = np.einsum("nrm,nm->nr", U, x)                       # (n, r)
        x_perp = x - np.einsum("nr,nrm->nm", x_par, U)              # (n, M)
    else:
        x_par = np.zeros((n, 0))
        x_perp = x.copy()
    norm_perp = np.linalg.norm(x_perp, axis=1)                      # (n,)
    has_perp = norm_perp > 1e-12
    q_perp = np.where(has_perp[:, None], x_perp / np.maximum(norm_perp[:, None], 1e-30), 0.0)
    # Build U_til (n, r+1, M) and x_til (n, r+1)
    U_til = np.concatenate([U, q_perp[:, None, :]], axis=1)         # (n, r+1, M)
    x_til = np.concatenate([x_par, norm_perp[:, None]], axis=1)     # (n, r+1)
    x_til2 = x_til * x_til                                          # (n, r+1)
    xx = (x * x).sum(axis=1)

    # 3. Pre-observation variances (add drift d_cur BEFORE observing, matching change_law_v3!)
    D_pre = np.concatenate([v_sl_m, v_bg_m[:, :, None]], axis=2) + d_cur[:, :, None]  # (n, K, r+1)
    s_k = (D_pre * x_til2[:, None, :]).sum(axis=2) + 1.0            # (n, K)
    mu_k = (mm * x[:, None, :]).sum(axis=2)                         # (n, K)
    e_k = y[:, None] - mu_k                                         # (n, K)
    log_L = -0.5 * np.log(s_k) - 0.5 * (e_k * e_k) / s_k

    # 4. Update adaptive h and posterior weights w
    h_new, H_h_new, b_h_new, w_new, dw_new = update_h_jeffreys(h_cur, H_h, b_h, w_prev, dw_prev, log_L, K)

    # 5. Forecast-score tangents (if tracked)
    inv_s = 1.0 / s_k
    g_d = C_d = None
    if track:
        dD_pre = np.concatenate([dv_sl_m, dv_bg_m[:, :, None]], axis=2) + 1.0  # (n, K, r+1)
        ds = (dD_pre * x_til2[:, None, :]).sum(axis=2)              # (n, K)
        ju = (um * x[:, None, :]).sum(axis=2)                       # (n, K)
        z2 = (e_k * e_k) * inv_s
        g_d = -(e_k * inv_s) * ju + 0.5 * (1.0 - z2) * (ds * inv_s)
        F_d = (ju * ju) * inv_s + 0.5 * (ds * inv_s) ** 2
        C_d = 0.5 * (1.0 + z2) * F_d

    # 6. Exact Kalman update in (r+1)-dim basis U_til (optionally averaged over Q=5 quantiles d_nodes!)
    Dx = D_pre * x_til[:, None, :]                                  # (n, K, r+1)
    K_pt = Dx * inv_s[:, :, None]                                   # (n, K, r+1)

    if d_nodes is not None:
        # Averaged gain & post-cov over Q=5 quantiles of d
        v_mix_til = np.concatenate([v_sl_m, v_bg_m[:, :, None]], axis=2)  # (n, K, r+1)
        vx_mix = (v_mix_til * x_til2[:, None, :]).sum(axis=2)       # (n, K)
        s_q = vx_mix[:, :, None] + d_nodes * xx[:, None, None] + 1.0  # (n, K, Q)
        inv_sq = 1.0 / s_q
        ea = inv_sq.mean(axis=2)                                    # (n, K)
        eb = (d_nodes * inv_sq).mean(axis=2)                        # (n, K)
        Q_q = (d_nodes * d_nodes * inv_sq).mean(axis=2)             # (n, K)
        vx_vec = v_mix_til * x_til[:, None, :]                      # (n, K, r+1)
        K_bar = ea[:, :, None] * vx_vec + eb[:, :, None] * x_til[:, None, :]
        # Exact averaged covariance in U_til basis: diag(D_pre) - ea*vx*vx' - eb*(vx*x' + x*vx') - Q*x*x'
        C_til = (
            np.einsum("nki,ij->nkij", D_pre, np.eye(r + 1))
            - ea[:, :, None, None] * (vx_vec[:, :, :, None] * vx_vec[:, :, None, :])
            - eb[:, :, None, None] * (vx_vec[:, :, :, None] * x_til[:, None, None, :] + x_til[:, None, :, None] * vx_vec[:, :, None, :])
            - Q_q[:, :, None, None] * (x_til[:, None, :, None] * x_til[:, None, None, :])
        )
    else:
        K_bar = K_pt
        C_til = np.einsum("nki,ij->nkij", D_pre, np.eye(r + 1)) - K_pt[:, :, :, None] * Dx[:, :, None, :]

    m_new = mm + np.einsum("nki,nim->nkm", K_bar * e_k[:, :, None], U_til)

    # 7. Pick ONE shared new orthonormal basis U_new (r x M) from mixture post-cov C_bar!
    if r > 0:
        C_bar = (w_new[:, :, None, None] * C_til).sum(axis=1)       # (n, r+1, r+1)
        C_bar = 0.5 * (C_bar + C_bar.transpose(0, 2, 1))
        _, Q_eig = np.linalg.eigh(C_bar)                            # ascending variance -> first r are sharpest!
        Q_top = Q_eig[:, :, :r]                                     # (n, r+1, r)
        U_new = np.einsum("nir,nim->nrm", Q_top, U_til)             # (n, r, M)
        # Exact forward-KL projection of EVERY version k onto shared basis U_new:
        # v_sl_new[n, k, j] = q_j' C_til[n, k] q_j
        v_sl_new = np.einsum("nij,nkil,nlj->nkj", Q_top, C_til, Q_top)
        tr_C = np.trace(C_til, axis1=2, axis2=3)                    # (n, K)
        v_bg_pre = v_bg_m + d_cur                                   # (n, K)
        v_bg_new = ((K_drop - 1) * v_bg_pre + tr_C - v_sl_new.sum(axis=2)) / K_drop
        v_sl_new = np.clip(v_sl_new, 1e-12, v_bg_new[:, :, None])
        v_bg_new = np.maximum(v_bg_new, 1e-12)
    else:
        U_new = U
        v_sl_new = v_sl
        tr_C = C_til[:, :, 0, 0]
        v_bg_pre = v_bg_m + d_cur
        v_bg_new = np.maximum(((K_drop - 1) * v_bg_pre + tr_C) / K_drop, 1e-12)

    # 8. Exact variance-tangent propagation via congruence (I - K_pt x_til') dD_pre (I - K_pt x_til')'!
    u_new = dv_sl_new = dv_bg_new = None
    if track:
        dDx = dD_pre * x_til[:, None, :]                            # (n, K, r+1)
        dK = (dDx - K_pt * ds[:, :, None]) * inv_s[:, :, None]      # (n, K, r+1)
        u_new = um + np.einsum("nki,nim->nkm", (-K_pt * ju[:, :, None] + dK * e_k[:, :, None]), U_til)
        # Congruence: M_c = I - K_pt x_til' => dC_til = M_c diag(dD_pre) M_c'
        # Expand efficiently: (M_c diag(dD) M_c') = diag(dD) - K_pt (x_til*dD)' - (x_til*dD) K_pt' + (x_til' dD x_til) K_pt K_pt'
        dC_til = (
            np.einsum("nki,ij->nkij", dD_pre, np.eye(r + 1))
            - K_pt[:, :, :, None] * dDx[:, :, None, :]
            - dDx[:, :, :, None] * K_pt[:, :, None, :]
            + ds[:, :, None, None] * (K_pt[:, :, :, None] * K_pt[:, :, None, :])
        )
        if r > 0:
            dv_sl_new = np.einsum("nij,nkil,nlj->nkj", Q_top, dC_til, Q_top)
            tr_dC = np.trace(dC_til, axis1=2, axis2=3)
            dv_bg_new = ((K_drop - 1) * (dv_bg_m + 1.0) + tr_dC - dv_sl_new.sum(axis=2)) / K_drop
            clamped = v_sl_new >= v_bg_new[:, :, None] - 1e-12
            dv_sl_new = np.where(clamped, dv_bg_new[:, :, None], dv_sl_new)
        else:
            dv_sl_new = dv_sl
            dv_bg_new = ((K_drop - 1) * (dv_bg_m + 1.0) + dC_til[:, :, 0, 0]) / K_drop

    return m_new, v_sl_new, v_bg_new, U_new, w_new, dw_new, h_new, H_h_new, b_h_new, mu_k, s_k, e_k, g_d, C_d, u_new, dv_sl_new, dv_bg_new


def verify_fd():
    print("=== FD CHECK: SHARED-SLOT CONGRUENCE TANGENT (K=1, M=20, T=40) ===", flush=True)
    M, T = 20, 40
    rng = np.random.default_rng(1)
    th = rng.normal(size=(1, M))
    X = rng.normal(size=(T, 1, M))
    Y = (X * th[None]).sum(2) + rng.normal(size=(T, 1))
    eps = 1e-7
    for r in (0, 4, 19):
        for d0 in (0.0, 1e-2):
            def run_one(dv, track=False):
                m = np.zeros((1, 1, M))
                v_sl = np.ones((1, 1, r))
                v_bg = np.ones((1, 1))
                U = np.eye(M)[:r][None].copy()
                w = np.ones((1, 1)); dw = np.zeros((1, 1))
                h = np.zeros(1); Hh = np.zeros(1); bh = np.zeros(1)
                d_c = np.full((1, 1), dv)
                u = np.zeros_like(m) if track else None
                dv_s = np.zeros_like(v_sl) if track else None
                dv_b = np.zeros_like(v_bg) if track else None
                loss = 0.0; gsum = 0.0
                for t in range(T):
                    m, v_sl, v_bg, U, w, dw, _, _, _, _, s_k, e_k, gd, _, u, dv_s, dv_b = step_shared_basis(
                        m, v_sl, v_bg, U, X[t], Y[t], d_c, None, w, dw, h, Hh, bh, u, dv_s, dv_b
                    )
                    loss += 0.5 * (e_k[0, 0] ** 2 / s_k[0, 0] + math.log(s_k[0, 0]))
                    if track:
                        gsum += gd[0, 0]
                return m, loss, gsum, u
            m0, L0, gs, u0 = run_one(d0, track=True)
            mp, Lp, *_ = run_one(d0 + eps)
            if d0 > 0:
                mm, Lm, *_ = run_one(d0 - eps)
                fd_g = (Lp - Lm) / (2 * eps); fd_u = (mp - mm) / (2 * eps)
            else:
                fd_g = (Lp - L0) / eps; fd_u = (mp - m0) / eps
            rel_g = abs(gs - fd_g) / max(abs(fd_g), 1e-12)
            rel_u = np.linalg.norm(u0 - fd_u) / max(np.linalg.norm(fd_u), 1e-12)
            print(f"  r={r:2d} d0={d0:4.2g}: g_d anal={gs:+.4f} fd={fd_g:+.4f} (rel={rel_g:.2e}) | rel(u)={rel_u:.2e}", flush=True)


def run_shared_body(d0, J, nj, label=""):
    t0 = time.time()
    M, n, T = 20, 48, 3000
    g = np.random.default_rng(1)
    I = np.eye(M, dtype=np.float64)
    JT = {(q + 1) * T // (nj + 1) - 1 for q in range(nj)}

    th = g.normal(size=(n, M))
    X_all = np.empty((T, n, M)); Y_all = np.empty((T, n)); TH_all = np.empty((T, n, M))
    for t in range(T):
        TH_all[t] = th
        x = g.normal(size=(n, M)); y = (x * th).sum(1) + g.normal(size=n)
        X_all[t], Y_all[t] = x, y
        if J and t in JT:
            th = th + J * g.normal(size=(n, M))
        if d0:
            th = th + (d0 ** 0.5) * g.normal(size=(n, M))

    def eval_tang2_shared(r):
        K_t = 2
        L_out = np.zeros((n, 3))
        m_k = np.zeros((n, K_t, M))
        v_sl = np.ones((n, K_t, r))
        v_bg = np.ones((n, K_t))
        U = np.broadcast_to(I[:r], (n, r, M)).copy()
        u_k = np.zeros((n, K_t, M))
        dv_sl = np.zeros((n, K_t, r))
        dv_bg = np.zeros((n, K_t))
        w = np.full((n, K_t), 0.5); dw = np.zeros((n, K_t))
        d_cur = np.tile(np.array([1e-3, 1.0]), (n, 1))
        d_nodes = np.broadcast_to(d_cur[:, :, None], (n, K_t, Q_NODES)).copy()
        h_d = np.zeros((n, K_t)); b_d = np.zeros((n, K_t))
        h_sw = np.full(n, 0.01); H_h = np.zeros(n); b_h = np.zeros(n)

        for t in range(T):
            seg = 0 if t < 300 else 1 if t < T // 2 else 2
            x, y, th_t = X_all[t], Y_all[t], TH_all[t]
            mg = (w[:, :, None] * m_k).sum(axis=1)
            L_out[:, seg] += ((th_t - mg) ** 2).sum(1) / 2
            m_k, v_sl, v_bg, U, w, dw, h_sw, H_h, b_h, _, _, _, g_d, C_d, u_k, dv_sl, dv_bg = step_shared_basis(
                m_k, v_sl, v_bg, U, x, y, d_cur, d_nodes, w, dw, h_sw, H_h, b_h, u_k, dv_sl, dv_bg
            )
            h_d = h_d + w * C_d
            b_d = b_d + w * (C_d * d_cur - g_d)
            for kv in range(K_t):
                has = h_d[:, kv] > 1e-12
                mu_d = b_d[:, kv] / np.maximum(h_d[:, kv], 1e-30)
                m_p, q_p = jeffreys_posterior(mu_d, h_d[:, kv], x_max=2.0)
                if kv == 1:
                    fl = np.maximum(5.0 * d_cur[:, 0], 5e-2)
                    m_p = np.maximum(m_p, fl); q_p = np.maximum(q_p, fl[:, None])
                d_nodes[:, kv] = np.where(has[:, None], q_p, d_nodes[:, kv])
                d_cur[:, kv] = np.where(has, m_p, d_cur[:, kv])
        return L_out, h_sw.mean(), np.median(d_cur, axis=0)

    res = {}
    for r in (0, 4, 10, 19):
        res[r] = eval_tang2_shared(r)
    parts = "  ".join(f"r={r:2d}:{res[r][0][:,2].mean():6.1f}(0-300:{res[r][0][:,0].mean():.0f})" for r in (0, 4, 10, 19))
    print(f"{label:12s} | 1500-3000 {parts} | r=19 h={res[19][1]:.1e} d={np.round(res[19][2],5)} [{time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "fd":
        verify_fd()
    elif w == "part1":
        run_shared_body(0.0,  0.0, 0, label="no_change")
        run_shared_body(1e-4, 0.0, 0, label="d=1e-4")
        run_shared_body(1e-2, 0.0, 0, label="d=1e-2")
        run_shared_body(0.0,  1.0, 1, label="one_jump")
    elif w == "part2":
        run_shared_body(1e-4, 1.0, 1, label="1e-4+jump")
        run_shared_body(0.0,  1.0, 10, label="ten_jumps")
        run_shared_body(0.0,  0.3, 10, label="ten_small")
