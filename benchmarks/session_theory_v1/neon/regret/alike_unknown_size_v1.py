"""Item 1 (10513ec5): Alike Versions with Unknown Rare-Event Size (Continuous Log-Normal Law).
Replaces alike_merge_v2's point plug-in (d_big, r_big) by learnt continuous log-normal size laws:
  log(q_t) ~ N(mu_J, sig_J^2)  for rare change,
  log(r_t) ~ N(mu_O, sig_O^2)  for rare luck,
born with wide prior spread sig_0 = log(10) (covering 0.1x to 10x at +-1 sigma, NO menu of sizes!).
Each rare branch:
  1. Scores exact marginal likelihood L_J = E_q[N(e; 0, s_0 + q||x||^2)], L_O = E_r[N(e; 0, s_0 + r)]
     via exact Q_s=7 Gauss-Hermite quadrature whose nodes move & shrink with learnt (mu, sig).
  2. Creates the rare child by exact posterior averaging over THIS row's size p(q_t | e_t) and p(r_t | e_t)
     (exact law of total expectation + law of total covariance, guaranteed strictly SPD, O(1) extra matrix ops!).
  3. Updates (mu_J, sig_J^2) and (mu_O, sig_O^2) via exact posterior moments of log(q_t) and log(r_t)
     weighted by branch posterior w_J, w_O (prior weight N_0 = 1 event).

Single-threaded NumPy, seed 1. Usage: alike_unknown_size_v1.py ts|oj|rl|extra"""
import math
import sys
import time
import numpy as np

from alike_merge_v1 import generate_body_9, logdet_spd, run_ref_sw40_and_told
from cheap_switch_v2 import jeffreys_posterior

# Exact Q_s=7 Gauss-Hermite nodes for standard normal Z ~ N(0, 1) (covers +-3.75 sigma)
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(7)
GH_Z = _GH_X * math.sqrt(2.0)                  # (7,)
GH_LOGW = np.log(_GH_W / math.sqrt(math.pi))   # (7,)


def run_alike_unk(
    X_all, Y_all, TH_all, K=3,
    d0_birth=1e-3, p0_birth=1e-2, d_big0=1.0, r_big0=100.0,
    sig0_log=math.log(10.0), p_max=0.45, q_nodes=5,
):
    """All-alike versions with continuous learnt log-normal size laws for rare change & rare luck."""
    T, n, M = X_all.shape
    I = np.eye(M, dtype=np.float64)
    L_out = np.zeros((n, 3))

    # Start from K_live = 1 single version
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

    # Rare-event chances (prior weight N_0 = 1 turn)
    p_J = np.full(n, float(p0_birth)); A_J = np.zeros(n)
    p_O = np.full(n, float(p0_birth)); A_O = np.zeros(n)

    # Continuous log-normal size laws (prior weight N_0 = 1 event at (mu0, sig0^2))
    muJ0 = math.log(float(d_big0))
    muO0 = math.log(float(r_big0))
    var0 = float(sig0_log) ** 2
    mu_J = np.full(n, muJ0); sig_J = np.full(n, float(sig0_log))
    N_J = np.zeros(n); M1_J = np.zeros(n); M2_J = np.zeros(n)
    mu_O = np.full(n, muO0); sig_O = np.full(n, float(sig0_log))
    N_O = np.zeros(n); M1_O = np.zeros(n); M2_O = np.zeros(n)

    C3 = 3 * K
    pair_i, pair_j = np.triu_indices(C3, k=1)
    n_idx = np.arange(n)

    for t in range(T):
        seg = 0 if t < 300 else 1 if t < T // 2 else 2
        x, y, th_t = X_all[t], Y_all[t], TH_all[t]
        xx = (x * x).sum(1)                                         # (n,)

        m_bar = (w[:, :, None] * m).sum(axis=1)                     # (n, M)
        L_out[:, seg] += ((th_t - m_bar) ** 2).sum(1) / 2

        # 1. Symmetric 3-way branching with exact marginal likelihood over unknown rare size!
        p_norm = np.maximum(1.0 - p_J - p_O, 1e-6)
        sJ_logit = p_J * (1.0 - p_J)
        sO_logit = p_O * (1.0 - p_O)
        w_pr = np.concatenate([w * p_norm[:, None], w * p_J[:, None], w * p_O[:, None]], axis=1)
        dltJ_pr = np.concatenate([
            dlt_J * p_norm[:, None] - sJ_logit[:, None] * w,
            dlt_J * p_J[:, None] + sJ_logit[:, None] * w,
            dlt_J * p_O[:, None],
        ], axis=1)
        dltO_pr = np.concatenate([
            dlt_O * p_norm[:, None] - sO_logit[:, None] * w,
            dlt_O * p_J[:, None],
            dlt_O * p_O[:, None] + sO_logit[:, None] * w,
        ], axis=1)

        cx = np.einsum("nkij,nj->nki", C, x)                        # (n, K, M)
        v_p = (cx * x[:, None, :]).sum(2)                           # (n, K)
        mu_p = (m * x[:, None, :]).sum(2)                           # (n, K)
        e_p = y[:, None] - mu_p                                     # (n, K)
        e2 = e_p * e_p                                              # (n, K)

        # Normal branch log-likelihood
        s_0 = v_p + d_cur * xx[:, None] + 1.0                       # (n, K)
        logL_0 = -0.5 * np.log(s_0) - 0.5 * e2 / s_0                # (n, K)

        # Rare-change branch: integrate over log(q) ~ N(mu_J, sig_J^2)
        lq_J = mu_J[:, None] + sig_J[:, None] * GH_Z[None, :]       # (n, 7)
        q_J_g = np.exp(np.clip(lq_J, -20.0, 20.0))                  # (n, 7)
        s_J_g = s_0[:, :, None] + q_J_g[:, None, :] * xx[:, None, None]  # (n, K, 7)
        lp_J_g = GH_LOGW[None, None, :] - 0.5 * np.log(s_J_g) - 0.5 * e2[:, :, None] / s_J_g
        lmax_J = lp_J_g.max(axis=2, keepdims=True)
        z_J_g = np.exp(lp_J_g - lmax_J)
        sum_J_g = np.maximum(z_J_g.sum(axis=2), 1e-300)
        logL_J = lmax_J[:, :, 0] + np.log(sum_J_g)                  # (n, K) exact marginal log-lik!
        pi_J = z_J_g / sum_J_g[:, :, None]                          # (n, K, 7) exact row posterior over q!

        # Rare-luck branch: integrate over log(r) ~ N(mu_O, sig_O^2)
        lr_O = mu_O[:, None] + sig_O[:, None] * GH_Z[None, :]       # (n, 7)
        r_O_g = np.exp(np.clip(lr_O, -20.0, 20.0))                  # (n, 7)
        s_O_g = s_0[:, :, None] + r_O_g[:, None, :]                 # (n, K, 7)
        lp_O_g = GH_LOGW[None, None, :] - 0.5 * np.log(s_O_g) - 0.5 * e2[:, :, None] / s_O_g
        lmax_O = lp_O_g.max(axis=2, keepdims=True)
        z_O_g = np.exp(lp_O_g - lmax_O)
        sum_O_g = np.maximum(z_O_g.sum(axis=2), 1e-300)
        logL_O = lmax_O[:, :, 0] + np.log(sum_O_g)                  # (n, K) exact marginal log-lik!
        pi_O = z_O_g / sum_O_g[:, :, None]                          # (n, K, 7) exact row posterior over r!

        log_L = np.concatenate([logL_0, logL_J, logL_O], axis=1)    # (n, 3K)
        live_c = w_pr > 1e-300
        lmax = np.where(live_c, log_L, -1e30).max(axis=1, keepdims=True)
        L_sc = np.where(live_c, np.exp(log_L - lmax), 0.0)
        Z = np.maximum((w_pr * L_sc).sum(axis=1), 1e-300)
        w_post = (w_pr * L_sc) / Z[:, None]

        # 2. Exact telescoping multi-turn effective counts for (p_J, p_O)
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

        # 3. Exact posterior moment updates for learnt continuous size laws (mu_J, sig_J) and (mu_O, sig_O)
        w_J_ch = w_post[:, K:2 * K]                                 # (n, K)
        w_O_ch = w_post[:, 2 * K:]                                  # (n, K)
        el1_J = (pi_J * lq_J[:, None, :]).sum(axis=2)               # (n, K)
        el2_J = (pi_J * (lq_J[:, None, :] ** 2)).sum(axis=2)        # (n, K)
        N_J = N_J + w_J_ch.sum(axis=1)
        M1_J = M1_J + (w_J_ch * el1_J).sum(axis=1)
        M2_J = M2_J + (w_J_ch * el2_J).sum(axis=1)
        mu_J = (muJ0 + M1_J) / (1.0 + N_J)
        var_J = np.maximum((var0 + muJ0 * muJ0 + M2_J) / (1.0 + N_J) - mu_J * mu_J, 0.04)
        sig_J = np.sqrt(var_J)

        el1_O = (pi_O * lr_O[:, None, :]).sum(axis=2)
        el2_O = (pi_O * (lr_O[:, None, :] ** 2)).sum(axis=2)
        N_O = N_O + w_O_ch.sum(axis=1)
        M1_O = M1_O + (w_O_ch * el1_O).sum(axis=1)
        M2_O = M2_O + (w_O_ch * el2_O).sum(axis=1)
        mu_O = (muO0 + M1_O) / (1.0 + N_O)
        var_O = np.maximum((var0 + muO0 * muO0 + M2_O) / (1.0 + N_O) - mu_O * mu_O, 0.04)
        sig_O = np.sqrt(var_O)

        # 4. Exact Kalman updates & direct-d tangent updates for all 3K children!
        #    Branch 0 (normal)
        dcx = np.einsum("nkij,nj->nki", dC, x) + x[:, None, :]
        ds_0 = (dcx * x[:, None, :]).sum(2)
        ju_0 = (u * x[:, None, :]).sum(2)
        inv_s0 = 1.0 / s_0
        z2_0 = e2 * inv_s0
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

        # Branch 1 (rare change): EXACT posterior average over THIS row's size p(q_t | e_t)!
        # Exact law of total expectation & covariance (strictly SPD!)
        d_tot_g = d_cur[:, :, None] + q_J_g[:, None, :]             # (n, K, 7)
        inv_sJg = 1.0 / s_J_g                                       # (n, K, 7)
        a_g = inv_sJg
        b_g = d_tot_g * inv_sJg
        c_g = d_tot_g * b_g
        a_bar = (pi_J * a_g).sum(axis=2)                            # (n, K)
        b_bar = (pi_J * b_g).sum(axis=2)                            # (n, K)
        c_bar = (pi_J * c_g).sum(axis=2)                            # (n, K)
        d_bar = (pi_J * d_tot_g).sum(axis=2)                        # (n, K)
        va = (pi_J * ((a_g - a_bar[:, :, None]) ** 2)).sum(axis=2)
        vb = (pi_J * ((b_g - b_bar[:, :, None]) ** 2)).sum(axis=2)
        cab = (pi_J * (a_g - a_bar[:, :, None]) * (b_g - b_bar[:, :, None])).sum(axis=2)

        K_J = a_bar[:, :, None] * cx + b_bar[:, :, None] * x[:, None, :]
        m_J = m + K_J * e_p[:, :, None]
        C_J_post = (
            C + d_bar[:, :, None, None] * I[None, None]
            - (a_bar - e2 * va)[:, :, None, None] * (cx[:, :, :, None] * cx[:, :, None, :])
            - (b_bar - e2 * cab)[:, :, None, None] * (cx[:, :, :, None] * x[:, None, None, :] + x[:, None, :, None] * cx[:, :, None, :])
            - (c_bar - e2 * vb)[:, :, None, None] * (x[:, None, :, None] * x[:, None, None, :])
        )
        C_J_post = 0.5 * (C_J_post + C_J_post.transpose(0, 1, 3, 2))
        u_J = u - K_J * ju_0[:, :, None]
        dCx = np.einsum("nkij,nj->nki", dC, x)
        xdCx = (dCx * x[:, None, :]).sum(2)
        dC_J = (
            dC - K_J[:, :, :, None] * dCx[:, :, None, :] - dCx[:, :, :, None] * K_J[:, :, None, :]
            + xdCx[:, :, None, None] * (K_J[:, :, :, None] * K_J[:, :, None, :])
        )
        dC_J = 0.5 * (dC_J + dC_J.transpose(0, 1, 3, 2))

        # Branch 2 (rare luck): EXACT posterior average over THIS row's luck size p(r_t | e_t)!
        eta_g = 1.0 / s_O_g                                         # (n, K, 7)
        eta_bar = (pi_O * eta_g).sum(axis=2)                        # (n, K)
        v_eta = (pi_O * ((eta_g - eta_bar[:, :, None]) ** 2)).sum(axis=2)
        q_O = cx + d_cur[:, :, None] * x[:, None, :]
        K_O = eta_bar[:, :, None] * q_O
        m_O = m + K_O * e_p[:, :, None]
        C_O_post = (
            C + d_cur[:, :, None, None] * I[None, None]
            - (eta_bar - e2 * v_eta)[:, :, None, None] * (q_O[:, :, :, None] * q_O[:, :, None, :])
        )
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
        "pJ": float(np.median(p_J)),
        "pO": float(np.median(p_O)),
        "dB": float(np.exp(np.median(mu_J))),
        "sJ": float(np.median(sig_J)),
        "rB": float(np.exp(np.median(mu_O))),
        "sO": float(np.median(sig_O)),
        "d": float(np.median((w * d_cur).sum(axis=1))),
    }
    return L_out, info


def run_suite(label, d0, J, nj, p_out=0.0):
    X, Y, TH, JT, OUT = generate_body_9(d0, J, nj, p_out=p_out, sig_out=10.0)
    L_ref = run_ref_sw40_and_told(X, Y, TH, d0, J, JT, OUT, sig_out=10.0)
    sw2 = L_ref["sw40"][:, 2].mean()
    print(f"=== {label} (toldA={L_ref['toldA'][:,2].mean():.1f}, bank={L_ref['bank'][:,2].mean():.1f}, sw40={sw2:.1f}) ===", flush=True)
    configs = [
        ("BASE(1,100)",   dict(d_big0=1.0,  r_big0=100.0)),
        ("dB=0.1",        dict(d_big0=0.1,  r_big0=100.0)),
        ("dB=10",         dict(d_big0=10.0, r_big0=100.0)),
        ("rB=10",         dict(d_big0=1.0,  r_big0=10.0)),
        ("rB=1000",       dict(d_big0=1.0,  r_big0=1000.0)),
    ]
    for cname, kw in configs:
        t0 = time.time()
        Lk, inf = run_alike_unk(X, Y, TH, K=3, **kw)
        m0, m2, med2 = Lk[:, 0].mean(), Lk[:, 2].mean(), float(np.median(Lk[:, 2]))
        print(
            f"  {cname:12s} | K=3: {m2:6.1f} (m{med2:.1f}, {m2/sw2:.2f}x, 0:{m0:.0f})"
            f" | pJ={inf['pJ']:.1e} pO={inf['pO']:.1e} dB={inf['dB']:.2g}(s{inf['sJ']:.1f}) rB={inf['rB']:.2g}(s{inf['sO']:.1f}) d={inf['d']:.1e} [{time.time()-t0:.1f}s]",
            flush=True,
        )


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "ts":
        run_suite("ten_small",  0.0, 0.3, 10, 0.0)
    elif w == "oj":
        run_suite("one_jump",   0.0, 1.0,  1, 0.0)
    elif w == "rl":
        run_suite("rare_luck",  0.0, 0.0,  0, 0.02)
    elif w == "extra":
        run_suite("no_change",  0.0, 0.0,  0, 0.0)
        run_suite("luck+jumps", 0.0, 1.0,  5, 0.02)
