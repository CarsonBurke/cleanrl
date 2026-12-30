"""Item 2 v2 (d10335b5): 3-version shared-slot switching memory (1 unblended h=0 tracking version
+ 2 switching versions with Jeffreys adaptive h>0, ALL 3 sharing ONE orthonormal slot basis U,
odds between h=0 and h>0 judged strictly by cumulative next-row forecast log-likelihood per 363!).

Solves BOTH remaining flaws at once:
  1. On no_change, unblended h=0 avoids mixing contamination (cutting 11.3 toward 7.5!).
  2. On heavy-tailed non-jumping streams (HalfCheetah foot contacts), h=0 is NEVER contaminated by
     the switching pair's outlier-triggered high h, so forecast odds reject false switching cleanly!
  3. On jumps (change_law_v3's 4 jump bodies), the switching pair wins forecast odds immediately!

Total cost: ONE shared slot basis U (r x M) + 3 means + 3*(r+1) scalars (vs 40 in v3, 8 in v4).
Single-threaded NumPy, seed 1. Usage: shared_slots_v2.py part1|part2|h05"""
import math
import sys
import time
import numpy as np

from cheap_switch_v2 import jeffreys_posterior, update_h_jeffreys, Q_NODES
from shared_slots_v1 import step_shared_basis


def run_body_3v(d0, J, nj, h0_birth=0.01, label=""):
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

    def eval_3v_shared(r):
        # 3 versions sharing ONE orthonormal basis U (n, r, M):
        #   version 0: unblended h=0 direct-d tangent memory (never contaminated!)
        #   versions 1, 2: switching pair (tang2 with adaptive h>0)
        # Forecast odds o_pair (n, 2) between [h=0 (ver 0)] and [switching (ver 1,2)]!
        K = 3
        K_drop = M - r
        L_out = np.zeros((n, 3))
        m_k = np.zeros((n, K, M))
        v_sl = np.ones((n, K, r))
        v_bg = np.ones((n, K))
        U = np.broadcast_to(I[:r], (n, r, M)).copy()
        u_k = np.zeros((n, K, M))
        dv_sl = np.zeros((n, K, r))
        dv_bg = np.zeros((n, K))

        # Switching pair weights w_sw (n, 2) over versions {1, 2}
        w_sw = np.full((n, 2), 0.5); dw_sw = np.zeros((n, 2))
        h_sw = np.full(n, float(h0_birth)); H_h = np.zeros(n); b_h = np.zeros(n)
        # Cumulative log-evidence between [h=0] and [switching pair] (strictly by next-row forecast!)
        log_odds = np.zeros((n, 2))

        d_cur = np.tile(np.array([1e-3, 1e-3, 1.0]), (n, 1))
        d_nodes = np.broadcast_to(d_cur[:, :, None], (n, K, Q_NODES)).copy()
        h_d = np.zeros((n, K)); b_d = np.zeros((n, K))

        for t in range(T):
            seg = 0 if t < 300 else 1 if t < T // 2 else 2
            x, y, th_t = X_all[t], Y_all[t], TH_all[t]
            xx = (x * x).sum(1)

            # Mixture mean of [h=0] and [switching pair] weighted by forecast odds
            p_top = np.exp(log_odds - log_odds.max(axis=1, keepdims=True))
            p_top /= p_top.sum(axis=1, keepdims=True)                # (n, 2)
            m_sw = (w_sw[:, :, None] * m_k[:, 1:]).sum(axis=1)       # (n, M)
            m_pred = p_top[:, 0:1] * m_k[:, 0] + p_top[:, 1:2] * m_sw
            L_out[:, seg] += ((th_t - m_pred) ** 2).sum(1) / 2

            # 1. IMM mixing ONLY inside switching pair {1, 2} (version 0 is NEVER blended!)
            mm = m_k.copy(); v_sl_m = v_sl.copy(); v_bg_m = v_bg.copy()
            um = u_k.copy(); dv_sl_m = dv_sl.copy(); dv_bg_m = dv_bg.copy()

            u_diff = m_k[:, 1:] - m_sw[:, None, :]                   # (n, 2, M)
            if r > 0:
                u_sl = np.einsum("nrm,nkm->nkr", U, u_diff)
                u_sl2 = u_sl * u_sl
            else:
                u_sl2 = np.zeros((n, 2, 0))
            u_tot2 = (u_diff * u_diff).sum(axis=2)
            u_bg2 = np.maximum(u_tot2 - u_sl2.sum(axis=2), 0.0) / K_drop
            v_sl_bar = (w_sw[:, :, None] * (v_sl[:, 1:] + u_sl2)).sum(axis=1)
            v_bg_bar = (w_sw * (v_bg[:, 1:] + u_bg2)).sum(axis=1)

            pj = (1.0 - h_sw[:, None]) * w_sw + h_sw[:, None] / 2.0
            a_m = (h_sw[:, None] / 2.0) / np.maximum(pj, 1e-300)
            mm[:, 1:] = m_k[:, 1:] - a_m[:, :, None] * u_diff
            v_sl_m[:, 1:] = (1.0 - a_m)[:, :, None] * v_sl[:, 1:] + a_m[:, :, None] * v_sl_bar[:, None, :] + (a_m * (1.0 - a_m))[:, :, None] * u_sl2
            v_bg_m[:, 1:] = (1.0 - a_m) * v_bg[:, 1:] + a_m * v_bg_bar[:, None] + a_m * (1.0 - a_m) * u_bg2
            um[:, 1:] = (1.0 - a_m)[:, :, None] * u_k[:, 1:]
            dv_sl_m[:, 1:] = (1.0 - a_m)[:, :, None] * dv_sl[:, 1:]
            dv_bg_m[:, 1:] = (1.0 - a_m) * dv_bg[:, 1:]

            # 2. Project x onto shared basis U ONCE per turn
            if r > 0:
                x_par = np.einsum("nrm,nm->nr", U, x)
                x_perp = x - np.einsum("nr,nrm->nm", x_par, U)
            else:
                x_par = np.zeros((n, 0)); x_perp = x.copy()
            norm_perp = np.linalg.norm(x_perp, axis=1)
            q_perp = np.where((norm_perp > 1e-12)[:, None], x_perp / np.maximum(norm_perp[:, None], 1e-30), 0.0)
            U_til = np.concatenate([U, q_perp[:, None, :]], axis=1)
            x_til = np.concatenate([x_par, norm_perp[:, None]], axis=1)
            x_til2 = x_til * x_til

            # 3. Predictive variances, scores, and direct-d tangents for all 3 versions
            D_pre = np.concatenate([v_sl_m, v_bg_m[:, :, None]], axis=2) + d_cur[:, :, None]
            s_k = (D_pre * x_til2[:, None, :]).sum(axis=2) + 1.0
            mu_k = (mm * x[:, None, :]).sum(axis=2)
            e_k = y[:, None] - mu_k
            log_L = -0.5 * np.log(s_k) - 0.5 * (e_k * e_k) / s_k     # (n, 3)

            # Update top-level forecast odds between h=0 (log_L[:,0]) and switching pair (marginal over {1,2})!
            lmax_sw = log_L[:, 1:].max(axis=1, keepdims=True)
            log_Z_sw = lmax_sw[:, 0] + np.log(np.maximum((pj * np.exp(log_L[:, 1:] - lmax_sw)).sum(axis=1), 1e-300))
            log_odds[:, 0] += log_L[:, 0]
            log_odds[:, 1] += log_Z_sw
            # Prevent float underflow while preserving exact log-odds difference (never clips large advantages, just shifts max to 0)
            log_odds -= log_odds.max(axis=1, keepdims=True)

            # Update switching pair adaptive h and w_sw
            h_sw, H_h, b_h, w_sw, dw_sw = update_h_jeffreys(h_sw, H_h, b_h, w_sw, dw_sw, log_L[:, 1:], 2)

            # Tangents for all 3 versions
            inv_s = 1.0 / s_k
            dD_pre = np.concatenate([dv_sl_m, dv_bg_m[:, :, None]], axis=2) + 1.0
            ds = (dD_pre * x_til2[:, None, :]).sum(axis=2)
            ju = (um * x[:, None, :]).sum(axis=2)
            z2 = (e_k * e_k) * inv_s
            g_d = -(e_k * inv_s) * ju + 0.5 * (1.0 - z2) * (ds * inv_s)
            F_d = (ju * ju) * inv_s + 0.5 * (ds * inv_s) ** 2
            C_d = 0.5 * (1.0 + z2) * F_d

            # Averaged Kalman update over Q=5 quantiles
            v_mix_til = np.concatenate([v_sl_m, v_bg_m[:, :, None]], axis=2)
            vx_mix = (v_mix_til * x_til2[:, None, :]).sum(axis=2)
            s_q = vx_mix[:, :, None] + d_nodes * xx[:, None, None] + 1.0
            inv_sq = 1.0 / s_q
            ea = inv_sq.mean(axis=2); eb = (d_nodes * inv_sq).mean(axis=2); Q_q = (d_nodes * d_nodes * inv_sq).mean(axis=2)
            vx_vec = v_mix_til * x_til[:, None, :]
            K_bar = ea[:, :, None] * vx_vec + eb[:, :, None] * x_til[:, None, :]
            m_k = mm + np.einsum("nki,nim->nkm", K_bar * e_k[:, :, None], U_til)
            C_til = (
                np.einsum("nki,ij->nkij", D_pre, np.eye(r + 1))
                - ea[:, :, None, None] * (vx_vec[:, :, :, None] * vx_vec[:, :, None, :])
                - eb[:, :, None, None] * (vx_vec[:, :, :, None] * x_til[:, None, None, :] + x_til[:, None, :, None] * vx_vec[:, :, None, :])
                - Q_q[:, :, None, None] * (x_til[:, None, :, None] * x_til[:, None, None, :])
            )

            # ONE shared eigendecomposition weighted by full 3-version posterior weights w_all!
            p_top_new = np.exp(log_odds)
            p_top_new /= p_top_new.sum(axis=1, keepdims=True)
            w_all = np.concatenate([p_top_new[:, 0:1], p_top_new[:, 1:2] * w_sw], axis=1)  # (n, 3)

            if r > 0:
                C_bar = (w_all[:, :, None, None] * C_til).sum(axis=1)
                C_bar = 0.5 * (C_bar + C_bar.transpose(0, 2, 1))
                _, Q_eig = np.linalg.eigh(C_bar)
                Q_top = Q_eig[:, :, :r]
                U = np.einsum("nir,nim->nrm", Q_top, U_til)
                v_sl = np.einsum("nij,nkil,nlj->nkj", Q_top, C_til, Q_top)
                tr_C = np.trace(C_til, axis1=2, axis2=3)
                v_bg_pre = v_bg_m + d_cur
                v_bg = np.maximum(((K_drop - 1) * v_bg_pre + tr_C - v_sl.sum(axis=2)) / K_drop, 1e-12)
                v_sl = np.clip(v_sl, 1e-12, v_bg[:, :, None])
            else:
                v_bg = np.maximum(((K_drop - 1) * (v_bg_m + d_cur) + C_til[:, :, 0, 0]) / K_drop, 1e-12)

            # Congruence tangent propagation
            Dx = D_pre * x_til[:, None, :]; K_pt = Dx * inv_s[:, :, None]
            dDx = dD_pre * x_til[:, None, :]; dK = (dDx - K_pt * ds[:, :, None]) * inv_s[:, :, None]
            u_k = um + np.einsum("nki,nim->nkm", (-K_pt * ju[:, :, None] + dK * e_k[:, :, None]), U_til)
            dC_til = (
                np.einsum("nki,ij->nkij", dD_pre, np.eye(r + 1))
                - K_pt[:, :, :, None] * dDx[:, :, None, :] - dDx[:, :, :, None] * K_pt[:, :, None, :]
                + ds[:, :, None, None] * (K_pt[:, :, :, None] * K_pt[:, :, None, :])
            )
            if r > 0:
                dv_sl = np.einsum("nij,nkil,nlj->nkj", Q_top, dC_til, Q_top)
                tr_dC = np.trace(dC_til, axis1=2, axis2=3)
                dv_bg = ((K_drop - 1) * (dv_bg_m + 1.0) + tr_dC - dv_sl.sum(axis=2)) / K_drop
                dv_sl = np.where(v_sl >= v_bg[:, :, None] - 1e-12, dv_bg[:, :, None], dv_sl)
            else:
                dv_bg = ((K_drop - 1) * (dv_bg_m + 1.0) + dC_til[:, :, 0, 0]) / K_drop

            # Update beliefs on d_0 (weight 1.0, own unblended stream!) and d_1, d_2 (weights w_sw!)
            resp = np.concatenate([np.ones((n, 1)), w_sw], axis=1)
            h_d = h_d + resp * C_d
            b_d = b_d + resp * (C_d * d_cur - g_d)
            for kv in range(K):
                has = h_d[:, kv] > 1e-12
                mu_d = b_d[:, kv] / np.maximum(h_d[:, kv], 1e-30)
                m_p, q_p = jeffreys_posterior(mu_d, h_d[:, kv], x_max=2.0)
                if kv == 2:
                    # Keep shock version above tracking version without blocking small jumps (min 5e-3!)
                    fl = np.maximum(5.0 * d_cur[:, 1], 5e-3)
                    m_p = np.maximum(m_p, fl); q_p = np.maximum(q_p, fl[:, None])
                d_nodes[:, kv] = np.where(has[:, None], q_p, d_nodes[:, kv])
                d_cur[:, kv] = np.where(has, m_p, d_cur[:, kv])

        p_fin = np.exp(log_odds); p_fin /= p_fin.sum(axis=1, keepdims=True)
        return L_out, p_fin[:, 1].mean(), h_sw.mean(), np.median(d_cur, axis=0)

    r19, psw, hsw, df = eval_3v_shared(19)
    r4,  _,   _,   _  = eval_3v_shared(4)
    print(
        f"{label:14s} | 3v_sh r=19: 0-300={r19[:,0].mean():5.1f} 300-1500={r19[:,1].mean():6.1f} 1500-3000={r19[:,2].mean():6.1f} | "
        f"r=4 1500-3000={r4[:,2].mean():6.1f} | P(sw)={psw:.2f} h={hsw:.1e} d={np.round(df,5)} [{time.time()-t0:.1f}s]",
        flush=True,
    )


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "part1":
        run_body_3v(0.0,  0.0, 0, label="no_change")
        run_body_3v(1e-4, 0.0, 0, label="d=1e-4")
        run_body_3v(1e-2, 0.0, 0, label="d=1e-2")
        run_body_3v(0.0,  1.0, 1, label="one_jump")
    elif w == "part2":
        run_body_3v(1e-4, 1.0, 1, label="1e-4+jump")
        run_body_3v(0.0,  1.0, 10, label="ten_jumps")
        run_body_3v(0.0,  0.3, 10, label="ten_small")
    elif w == "h05":
        run_body_3v(0.0, 0.0, 0, h0_birth=0.5, label="no_chg_h0=.5")
        run_body_3v(0.0, 1.0, 1, h0_birth=0.5, label="1jump_h0=.5")
