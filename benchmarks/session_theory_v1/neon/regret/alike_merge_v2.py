"""Alike Versions v2 with Priced Merging and Symmetric Rare-Change / Rare-Luck Laws (f39d9595).
Fixes two exact bugs diagnosed in alike_merge_v1.py:
  1. Jeffreys x_max=50 / 1e4 jumped d_big -> 13 and r_big -> 1200 on turn 0 (blinding ten_small).
  2. Fisher 1/s_O^2 curvature weighting caused a positive-feedback collapse r_big -> 1.1 on rare_luck
     (causing 2/48 lives to mistake later outliers for jumps while 46/48 scored median 8.9).
Replaced by the exact, symmetric, bound-free conjugate excess-variance accumulators (prior weight N_0=1):
  d_big = (d_big0 + sum w_J * max(0, (e^2 - s_0)/||x||^2)) / (1 + sum w_J)
  r_big = (r_big0 + sum w_O * max(0,  e^2 - s_0))          / (1 + sum w_O)
Zero x_max caps and zero variance floors on (d_big, r_big); all K versions remain 100% alike.

Single-threaded NumPy, seed 1.
Usage: alike_merge_v2.py b0|b1|b2|b3|b4|s1|s2|s3"""
import sys
import time
import numpy as np

from alike_merge_v1 import generate_body_9, logdet_spd, run_ref_sw40_and_told
from cheap_switch_v2 import jeffreys_posterior


def run_alike_v2(
    X_all, Y_all, TH_all, K=3,
    d0_birth=1e-3, p0_birth=1e-2, d_big0=1.0, r_big0=100.0, p_max=0.45, q_nodes=5,
):
    """Alike versions with Astra's exact log-det pair-merge price and symmetric learnt laws for
    rare change (p_J, d_big) and rare luck (p_O, r_big). ALL K versions identical in type & role."""
    T, n, M = X_all.shape
    I = np.eye(M, dtype=np.float64)
    L_out = np.zeros((n, 3))

    # Start from K_live = 1 single version (versions are born only when a row has multiple live explanations!)
    w = np.zeros((n, K)); w[:, 0] = 1.0
    dlt_J = np.zeros((n, K))
    dlt_O = np.zeros((n, K))
    m = np.zeros((n, K, M))
    C = np.tile(I, (n, K, 1, 1))
    u = np.zeros((n, K, M))
    dC = np.zeros((n, K, M, M))
    d_cur = np.full((n, K), float(d0_birth))
    h_d = np.zeros((n, K))
    b_d = np.zeros((n, K))

    # Symmetric rare-event laws (prior weight N_0 = 1 turn / 1 event)
    p_J = np.full(n, float(p0_birth)); A_J = np.zeros(n)
    p_O = np.full(n, float(p0_birth)); A_O = np.zeros(n)
    d_big = np.full(n, float(d_big0)); N_J = np.zeros(n); S_J = np.zeros(n)
    r_big = np.full(n, float(r_big0)); N_O = np.zeros(n); S_O = np.zeros(n)

    C3 = 3 * K
    pair_i, pair_j = np.triu_indices(C3, k=1)
    n_idx = np.arange(n)

    for t in range(T):
        seg = 0 if t < 300 else 1 if t < T // 2 else 2
        x, y, th_t = X_all[t], Y_all[t], TH_all[t]
        xx = (x * x).sum(1)                                         # (n,)

        # Exact mixture prediction before seeing y
        m_bar = (w[:, :, None] * m).sum(axis=1)                     # (n, M)
        L_out[:, seg] += ((th_t - m_bar) ** 2).sum(1) / 2

        # 1. Symmetric 3-way branching for EVERY live version k in {0..K-1}:
        #    (0) normal      : prob 1 - p_J - p_O, change = d_k,          luck = 1
        #    (J) rare change : prob p_J,           change = d_k + d_big,  luck = 1
        #    (O) rare luck   : prob p_O,           change = d_k,          luck = 1 + r_big
        p_norm = np.maximum(1.0 - p_J - p_O, 1e-6)
        sJ = p_J * (1.0 - p_J)
        sO = p_O * (1.0 - p_O)
        w_pr = np.concatenate([w * p_norm[:, None], w * p_J[:, None], w * p_O[:, None]], axis=1)
        dltJ_pr = np.concatenate([
            dlt_J * p_norm[:, None] - sJ[:, None] * w,
            dlt_J * p_J[:, None] + sJ[:, None] * w,
            dlt_J * p_O[:, None],
        ], axis=1)
        dltO_pr = np.concatenate([
            dlt_O * p_norm[:, None] - sO[:, None] * w,
            dlt_O * p_J[:, None],
            dlt_O * p_O[:, None] + sO[:, None] * w,
        ], axis=1)

        cx = np.einsum("nkij,nj->nki", C, x)                        # (n, K, M)
        v_p = (cx * x[:, None, :]).sum(2)                           # (n, K)
        mu_p = (m * x[:, None, :]).sum(2)                           # (n, K)
        e_p = y[:, None] - mu_p                                     # (n, K)

        d_big_t = d_big.copy()
        s_0 = v_p + d_cur * xx[:, None] + 1.0
        s_J = v_p + (d_cur + d_big_t[:, None]) * xx[:, None] + 1.0
        s_O = v_p + d_cur * xx[:, None] + (1.0 + r_big[:, None])
        s_all = np.concatenate([s_0, s_J, s_O], axis=1)
        e_all = np.concatenate([e_p, e_p, e_p], axis=1)

        log_L = -0.5 * np.log(s_all) - 0.5 * (e_all * e_all) / s_all
        live_c = w_pr > 1e-300
        lmax = np.where(live_c, log_L, -1e30).max(axis=1, keepdims=True)
        L_sc = np.where(live_c, np.exp(log_L - lmax), 0.0)
        Z = np.maximum((w_pr * L_sc).sum(axis=1), 1e-300)
        w_post = (w_pr * L_sc) / Z[:, None]

        # 2. Exact telescoping multi-turn effective event counts for (p_J, p_O)
        dN_J = (dltJ_pr * L_sc).sum(axis=1) / Z
        dN_O = (dltO_pr * L_sc).sum(axis=1) / Z
        dltJ_post = (dltJ_pr * L_sc) / Z[:, None] - w_post * dN_J[:, None]
        dltO_post = (dltO_pr * L_sc) / Z[:, None] - w_post * dN_O[:, None]
        mJ = np.abs(dltJ_post).max(axis=1, keepdims=True)
        dltJ_post = np.where(mJ > 5.0, dltJ_post * (5.0 / np.maximum(mJ, 1e-30)), dltJ_post)
        mO = np.abs(dltO_post).max(axis=1, keepdims=True)
        dltO_post = np.where(mO > 5.0, dltO_post * (5.0 / np.maximum(mO, 1e-30)), dltO_post)

        A_J = np.maximum(A_J + p_J + dN_J, 0.0)
        A_O = np.maximum(A_O + p_O + dN_O, 0.0)
        denom = 1.0 + (t + 1)
        p_J = np.clip((p0_birth + A_J) / denom, 1e-6, p_max)
        p_O = np.clip((p0_birth + A_O) / denom, 1e-6, p_max)
        psum = p_J + p_O
        over = psum > 2.0 * p_max
        if np.any(over):
            sc = (2.0 * p_max) / np.maximum(psum, 1e-12)
            p_J = np.where(over, p_J * sc, p_J)
            p_O = np.where(over, p_O * sc, p_O)

        # 3. Exact symmetric conjugate excess-variance updates for (d_big, r_big) (zero x_max, zero 1/s^2 collapse!)
        w_J_ch = w_post[:, K:2 * K]
        w_O_ch = w_post[:, 2 * K:]
        ex_var = np.maximum(e_p * e_p - s_0, 0.0)
        N_J = N_J + w_J_ch.sum(axis=1)
        S_J = S_J + (w_J_ch * (ex_var / np.maximum(xx[:, None], 1e-12))).sum(axis=1)
        d_big = (d_big0 + S_J) / (1.0 + N_J)

        N_O = N_O + w_O_ch.sum(axis=1)
        S_O = S_O + (w_O_ch * ex_var).sum(axis=1)
        r_big = (r_big0 + S_O) / (1.0 + N_O)

        # 4. Exact Kalman updates & direct-d tangent updates for all 3K children
        dcx = np.einsum("nkij,nj->nki", dC, x) + x[:, None, :]
        ds_0 = (dcx * x[:, None, :]).sum(2)
        ju_0 = (u * x[:, None, :]).sum(2)
        inv_s0 = 1.0 / s_0
        z2_0 = (e_p * e_p) * inv_s0
        g_d0 = -(e_p * inv_s0) * ju_0 + 0.5 * (1.0 - z2_0) * (ds_0 * inv_s0)
        F_d0 = (ju_0 * ju_0) * inv_s0 + 0.5 * (ds_0 * inv_s0) ** 2
        C_d0 = 0.5 * (1.0 + z2_0) * F_d0

        if q_nodes > 1:
            d0_nodes = np.empty((n, K, 5))
            for kv in range(K):
                has_dk = h_d[:, kv] > 1e-12
                _, qp = jeffreys_posterior(b_d[:, kv] / np.maximum(h_d[:, kv], 1e-30), h_d[:, kv], x_max=2.0)
                d0_nodes[:, kv] = np.where(has_dk[:, None], qp, d_cur[:, kv:kv + 1])
            s_q = v_p[:, :, None] + d0_nodes * xx[:, None, None] + 1.0
            inv_sq = 1.0 / s_q
            d_mean_q = d0_nodes.mean(axis=2)
            ea = inv_sq.mean(axis=2); eb = (d0_nodes * inv_sq).mean(axis=2); Qq = (d0_nodes * d0_nodes * inv_sq).mean(axis=2)
            K_0 = ea[:, :, None] * cx + eb[:, :, None] * x[:, None, :]
            m_0 = m + K_0 * e_p[:, :, None]
            C_0 = (
                C + d_mean_q[:, :, None, None] * I[None, None]
                - ea[:, :, None, None] * (cx[:, :, :, None] * cx[:, :, None, :])
                - eb[:, :, None, None] * (cx[:, :, :, None] * x[:, None, None, :] + x[:, None, :, None] * cx[:, :, None, :])
                - Qq[:, :, None, None] * (x[:, None, :, None] * x[:, None, None, :])
            )
        else:
            q_0 = cx + d_cur[:, :, None] * x[:, None, :]
            K_0 = q_0 * inv_s0[:, :, None]
            m_0 = m + K_0 * e_p[:, :, None]
            C_0 = C + d_cur[:, :, None, None] * I[None, None] - K_0[:, :, :, None] * q_0[:, :, None, :]
        C_0 = 0.5 * (C_0 + C_0.transpose(0, 1, 3, 2))

        q_0pt = cx + d_cur[:, :, None] * x[:, None, :]
        K_0pt = q_0pt * inv_s0[:, :, None]
        dK_0 = (dcx - K_0pt * ds_0[:, :, None]) * inv_s0[:, :, None]
        u_0 = u - K_0pt * ju_0[:, :, None] + dK_0 * e_p[:, :, None]
        dC_0 = (
            dC + I[None, None]
            - (dcx[:, :, :, None] * q_0pt[:, :, None, :] + q_0pt[:, :, :, None] * dcx[:, :, None, :]) * inv_s0[:, :, None, None]
            + (ds_0 * inv_s0 * inv_s0)[:, :, None, None] * (q_0pt[:, :, :, None] * q_0pt[:, :, None, :])
        )
        dC_0 = 0.5 * (dC_0 + dC_0.transpose(0, 1, 3, 2))

        h_d0 = h_d + C_d0
        b_d0 = b_d + C_d0 * d_cur - g_d0
        d_0_new = d_cur.copy()
        for kv in range(K):
            has_dk = h_d0[:, kv] > 1e-12
            mp, _ = jeffreys_posterior(b_d0[:, kv] / np.maximum(h_d0[:, kv], 1e-30), h_d0[:, kv], x_max=2.0)
            d_0_new[:, kv] = np.where(has_dk, mp, d_cur[:, kv])

        # Branch 1 (rare change)
        d_J_eff = d_cur + d_big_t[:, None]
        q_J = cx + d_J_eff[:, :, None] * x[:, None, :]
        K_J = q_J / s_J[:, :, None]
        m_J = m + K_J * e_p[:, :, None]
        C_J_post = C + d_J_eff[:, :, None, None] * I[None, None] - K_J[:, :, :, None] * q_J[:, :, None, :]
        C_J_post = 0.5 * (C_J_post + C_J_post.transpose(0, 1, 3, 2))
        u_J = u - K_J * ju_0[:, :, None]
        dCx = np.einsum("nkij,nj->nki", dC, x)
        xdCx = (dCx * x[:, None, :]).sum(2)
        dC_J = (
            dC - K_J[:, :, :, None] * dCx[:, :, None, :] - dCx[:, :, :, None] * K_J[:, :, None, :]
            + xdCx[:, :, None, None] * (K_J[:, :, :, None] * K_J[:, :, None, :])
        )
        dC_J = 0.5 * (dC_J + dC_J.transpose(0, 1, 3, 2))

        # Branch 2 (rare luck)
        q_O = cx + d_cur[:, :, None] * x[:, None, :]
        K_O = q_O / s_O[:, :, None]
        m_O = m + K_O * e_p[:, :, None]
        C_O_post = C + d_cur[:, :, None, None] * I[None, None] - K_O[:, :, :, None] * q_O[:, :, None, :]
        C_O_post = 0.5 * (C_O_post + C_O_post.transpose(0, 1, 3, 2))
        u_O = u - K_O * ju_0[:, :, None]
        dC_O = (
            dC + I[None, None]
            - K_O[:, :, :, None] * dcx[:, :, None, :] - dcx[:, :, :, None] * K_O[:, :, None, :]
            + ds_0[:, :, None, None] * (K_O[:, :, :, None] * K_O[:, :, None, :])
        )
        dC_O = 0.5 * (dC_O + dC_O.transpose(0, 1, 3, 2))

        mc = np.concatenate([m_0, m_J, m_O], axis=1)
        Cc = np.concatenate([C_0, C_J_post, C_O_post], axis=1)
        uc = np.concatenate([u_0, u_J, u_O], axis=1)
        dCc = np.concatenate([dC_0, dC_J, dC_O], axis=1)
        dc = np.concatenate([d_0_new, d_cur, d_cur], axis=1)
        hdc = np.concatenate([h_d0, h_d, h_d], axis=1)
        bdc = np.concatenate([b_d0, b_d, b_d], axis=1)
        wc = w_post.copy()
        dltJc = dltJ_post.copy()
        dltOc = dltO_post.copy()

        # 5. PRICED MERGING via Astra's exact log-det pair-merge cost
        ld = logdet_spd(Cc + 1e-12 * I[None, None])
        active = np.ones((n, C3), dtype=bool)
        cost_mat = np.full((n, C3, C3), np.inf)

        wi0 = wc[:, pair_i]; wj0 = wc[:, pair_j]
        nz_n, nz_p = np.nonzero((wi0 > 1e-16) & (wj0 > 1e-16))
        c_init = np.zeros_like(wi0)
        if nz_n.size > 0:
            pi_nz = pair_i[nz_p]; pj_nz = pair_j[nz_p]
            w1 = wc[nz_n, pi_nz]; w2 = wc[nz_n, pj_nz]; w12 = w1 + w2
            al = w1 / w12
            dm = mc[nz_n, pi_nz] - mc[nz_n, pj_nz]
            V = (
                al[:, None, None] * Cc[nz_n, pi_nz]
                + (1.0 - al)[:, None, None] * Cc[nz_n, pj_nz]
                + (al * (1.0 - al))[:, None, None] * (dm[:, :, None] * dm[:, None, :])
            )
            ld_v = logdet_spd(V + 1e-12 * I[None])
            c_init[nz_n, nz_p] = np.maximum(0.5 * (w12 * ld_v - w1 * ld[nz_n, pi_nz] - w2 * ld[nz_n, pj_nz]), 0.0)
        cost_mat[:, pair_i, pair_j] = c_init

        for _ in range(C3 - K):
            flat_best = cost_mat.reshape(n, C3 * C3).argmin(axis=1)
            bi = flat_best // C3
            bj = flat_best % C3

            w1 = wc[n_idx, bi]; w2 = wc[n_idx, bj]; w12 = w1 + w2
            a1 = np.where(w12 > 1e-300, w1 / np.maximum(w12, 1e-300), 0.5)
            a2 = 1.0 - a1
            dm = mc[n_idx, bi] - mc[n_idx, bj]
            m12 = a1[:, None] * mc[n_idx, bi] + a2[:, None] * mc[n_idx, bj]
            C12 = (
                a1[:, None, None] * Cc[n_idx, bi]
                + a2[:, None, None] * Cc[n_idx, bj]
                + (a1 * a2)[:, None, None] * (dm[:, :, None] * dm[:, None, :])
            )
            C12 = 0.5 * (C12 + C12.transpose(0, 2, 1))

            wc[n_idx, bi] = w12
            dltJc[n_idx, bi] = dltJc[n_idx, bi] + dltJc[n_idx, bj]
            dltOc[n_idx, bi] = dltOc[n_idx, bi] + dltOc[n_idx, bj]
            mc[n_idx, bi] = m12
            Cc[n_idx, bi] = C12
            ld[n_idx, bi] = logdet_spd(C12 + 1e-12 * I[None])
            uc[n_idx, bi] = a1[:, None] * uc[n_idx, bi] + a2[:, None] * uc[n_idx, bj]
            dCc[n_idx, bi] = a1[:, None, None] * dCc[n_idx, bi] + a2[:, None, None] * dCc[n_idx, bj]
            dc[n_idx, bi] = a1 * dc[n_idx, bi] + a2 * dc[n_idx, bj]
            hdc[n_idx, bi] = a1 * hdc[n_idx, bi] + a2 * hdc[n_idx, bj]
            bdc[n_idx, bi] = a1 * bdc[n_idx, bi] + a2 * bdc[n_idx, bj]
            active[n_idx, bj] = False
            wc[n_idx, bj] = 0.0

            cost_mat[n_idx, bj, :] = np.inf
            cost_mat[n_idx, :, bj] = np.inf

            w_bi = wc[n_idx, bi][:, None]
            upd_mask = active.copy()
            upd_mask[n_idx, bi] = False
            both_nz = (w_bi > 1e-16) & (wc > 1e-16)
            tiny_mask = upd_mask & (~both_nz)
            tn, tk = np.nonzero(tiny_mask)
            if tn.size > 0:
                tbi = bi[tn]
                lo = np.minimum(tbi, tk); hi = np.maximum(tbi, tk)
                cost_mat[tn, lo, hi] = 0.0
            nz_mask = upd_mask & both_nz
            un, uk = np.nonzero(nz_mask)
            if un.size > 0:
                ubi = bi[un]
                w1u = wc[un, ubi]; w2u = wc[un, uk]; w12u = w1u + w2u
                alu = w1u / w12u
                dmu = mc[un, ubi] - mc[un, uk]
                Vu = (
                    alu[:, None, None] * Cc[un, ubi]
                    + (1.0 - alu)[:, None, None] * Cc[un, uk]
                    + (alu * (1.0 - alu))[:, None, None] * (dmu[:, :, None] * dmu[:, None, :])
                )
                ld_vu = logdet_spd(Vu + 1e-12 * I[None])
                cu = np.maximum(0.5 * (w12u * ld_vu - w1u * ld[un, ubi] - w2u * ld[un, uk]), 0.0)
                lo = np.minimum(ubi, uk); hi = np.maximum(ubi, uk)
                cost_mat[un, lo, hi] = cu

        idx_k = np.argsort(~active, axis=1)[:, :K]
        w = wc[n_idx[:, None], idx_k]
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
        dlt_J = dltJc[n_idx[:, None], idx_k]
        dlt_O = dltOc[n_idx[:, None], idx_k]
        m = mc[n_idx[:, None], idx_k]
        C = Cc[n_idx[:, None], idx_k]
        u = uc[n_idx[:, None], idx_k]
        dC = dCc[n_idx[:, None], idx_k]
        d_cur = dc[n_idx[:, None], idx_k]
        h_d = hdc[n_idx[:, None], idx_k]
        b_d = bdc[n_idx[:, None], idx_k]

    info = {
        "p_J": float(np.median(p_J)),
        "p_O": float(np.median(p_O)),
        "d_big": float(np.median(d_big)),
        "r_big": float(np.median(r_big)),
        "d_k": float(np.median((w * d_cur).sum(axis=1))),
    }
    return L_out, info


def eval_body_v2(label, d0, J, nj, p_out=0.0, sig_out=10.0, Ks=(2, 3, 4)):
    t0 = time.time()
    X, Y, TH, JT, OUT = generate_body_9(d0, J, nj, p_out=p_out, sig_out=sig_out)
    L_ref = run_ref_sw40_and_told(X, Y, TH, d0, J, JT, OUT, sig_out=sig_out)
    sw2 = L_ref["sw40"][:, 2].mean()
    parts = []
    inf3 = None
    for K in Ks:
        Lk, inf = run_alike_v2(X, Y, TH, K=K)
        m0, m2, med2 = Lk[:, 0].mean(), Lk[:, 2].mean(), float(np.median(Lk[:, 2]))
        parts.append(f"K={K}:{m2:6.1f}(m{med2:.1f},{m2/sw2:.2f}x,0:{m0:.0f})")
        if K == 3:
            inf3 = inf
    print(
        f"{label:12s} | 1500-3000: toldA={L_ref['toldA'][:,2].mean():6.1f} bank={L_ref['bank'][:,2].mean():6.1f} sw40={sw2:6.1f} | "
        + "  ".join(parts)
        + f" | K3(pJ={inf3['p_J']:.1e} pO={inf3['p_O']:.1e} dB={inf3['d_big']:.2g} rB={inf3['r_big']:.2g} d={inf3['d_k']:.1e}) [{time.time()-t0:.1f}s]",
        flush=True,
    )


def run_sens_slice(slice_id):
    """10x constant sensitivity sweep split into 3 fast (~90s) jobs across 4 diagnostic bodies (K=3, n=48)."""
    bodies = [
        ("no_change",  0.0, 0.0, 0, 0.0),
        ("one_jump",   0.0, 1.0, 1, 0.0),
        ("rare_luck",  0.0, 0.0, 0, 0.02),
        ("luck+jumps", 0.0, 1.0, 5, 0.02),
    ]
    data = {nm: generate_body_9(d0, J, nj, p_out=po) for nm, d0, J, nj, po in bodies}
    tests = [
        ("BASE",        dict()),
        ("d0=1e-4",     dict(d0_birth=1e-4)),
        ("d0=1e-2",     dict(d0_birth=1e-2)),
        ("p0=1e-3",     dict(p0_birth=1e-3)),
        ("p0=1e-1",     dict(p0_birth=1e-1)),
        ("d_big0=0.1",  dict(d_big0=0.1)),
        ("d_big0=10",   dict(d_big0=10.0)),
        ("r_big0=10",   dict(r_big0=10.0)),
        ("r_big0=1000", dict(r_big0=1000.0)),
        ("p_max=0.15",  dict(p_max=0.15)),
        ("Q=1",         dict(q_nodes=1)),
    ]
    slices = {1: tests[0:4], 2: tests[4:8], 3: tests[8:11]}
    print(f"=== 10x CONSTANT SENSITIVITY v2 slice={slice_id} (K=3 alike, n=48, 1500-3000 [0-300]) ===", flush=True)
    for tname, kw in slices[slice_id]:
        t0 = time.time()
        cols = []
        for nm, *_ in bodies:
            X, Y, TH, _, _ = data[nm]
            Lk, _ = run_alike_v2(X, Y, TH, K=3, **kw)
            cols.append(f"{nm}:{Lk[:,2].mean():6.1f}[{Lk[:,0].mean():.0f}]")
        print(f"  {tname:12s} | " + "  ".join(cols) + f" [{time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "b0":
        eval_body_v2("no_change", 0.0,  0.0, 0)
        eval_body_v2("d=1e-4",    1e-4, 0.0, 0)
    elif w == "b1":
        eval_body_v2("d=1e-2",    1e-2, 0.0, 0)
        eval_body_v2("one_jump",  0.0,  1.0, 1)
    elif w == "b2":
        eval_body_v2("1e-4+jump", 1e-4, 1.0, 1)
        eval_body_v2("ten_jumps", 0.0,  1.0, 10)
    elif w == "b3":
        eval_body_v2("ten_small", 0.0,  0.3, 10)
        eval_body_v2("rare_luck", 0.0,  0.0, 0, p_out=0.02, sig_out=10.0)
    elif w == "b4":
        eval_body_v2("luck+jumps", 0.0, 1.0, 5, p_out=0.02, sig_out=10.0)
    elif w == "s1":
        run_sens_slice(1)
    elif w == "s2":
        run_sens_slice(2)
    elif w == "s3":
        run_sens_slice(3)
