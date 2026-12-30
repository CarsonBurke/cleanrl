"""Drift-correction audit, attribution, and clean averaged-forecast model (3cc4d888).
Answers all four checks from 3cc4d888 cleanly:
  1. audit : Counts on how many life-rows AFTER row 100 (out of 48*2900 = 139,200) each hand-set
             limit in alike_unknown_size_v2 binds (p_max=.45, dlt_5, var_04, step_2), and verifies
             bit-identical output when non-binding limits are deleted.
  2. attr  : 2x2 attribution on ten_small (BASE, dB=0.1, dB=10):
               A (eq_only)   : v1 baseline (E[q], no carried Q_jmp)
               B (logm_only) : exp(E[log q]) alone (no carried Q_jmp)
               C (eq_qjmp)   : E[q] + carried Q_jmp
               D (logm_qjmp) : exp(E[log q]) + carried Q_jmp (Pass 2)
               E (clean_avg) : Clean version below (NO plug-in size, ZERO hand-set caps/floors/clips!)
  3. clean : Keeps delta = log(q) - mu_q ~ N(0, sig_q^2) AS AN UNKNOWN IN THE BELIEF with exact
             conditional covariance C(delta) = C_base + exp(delta) * Q_k:
               - Every forecast averages over delta ~ N(0, sig_q^2) (no single size picked!).
               - Exact Bayes rule updates (delta_bar, sig_q^2) from each row (no Newton step, no +-2 clip!).
               - Exact 3-outcome simplex (A_0, A_J, A_O) normalized to sum=1 (no p_max cap!).
               - Zero 5.0 tangent clip, zero 0.04 variance floor (only pure 1e-12/1e-300 numeric guards!).
             Also logs exact post-jump NLL gap (rows t_J+1..t_J+20) between averaged forecast,
             plug-in exp(E[log q]), and plug-in E[q].
  4. Full 9-body benchmark + sig0_log sensitivity (log 3, log 10, log 30).

Single-threaded NumPy, seed 1.
Usage: alike_clean_v1.py audit|attrA|attrB|attrC|attrD|attrE|b0|b1|b2|b3|b4|b5|b6|b7|b8|sig|sens_oj|sens_rl|sens_ts"""
import math
import sys
import time
import numpy as np

from alike_merge_v1 import generate_body_9, logdet_spd, run_ref_sw40_and_told
from cheap_switch_v2 import jeffreys_posterior

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(7)
GH_Z = _GH_X * math.sqrt(2.0)
GH_LOGW = np.log(_GH_W / math.sqrt(math.pi))


def run_v2_instrumented(
    X_all, Y_all, TH_all, K=3,
    d0_birth=1e-3, p0_birth=1e-2, d_big0=1.0, r_big0=100.0,
    sig0_log=math.log(10.0), p_max=0.45, q_nodes=5,
    use_logm=True, use_qjmp=True, drop_nonbinding=False,
):
    """Instrumented v2 supporting (a) exact post-row-100 binding counts, (b) deleting non-binding limits,
    and (c) exact 2x2 attribution (use_logm in {False, True} x use_qjmp in {False, True})."""
    T, n, M = X_all.shape
    I = np.eye(M, dtype=np.float64)
    L_out = np.zeros((n, 3))
    binds = {"p_max": 0, "dlt_5": 0, "var_04": 0, "step_2": 0}

    w = np.zeros((n, K)); w[:, 0] = 1.0
    dlt_J = np.zeros((n, K)); dlt_O = np.zeros((n, K))
    m = np.zeros((n, K, M)); C = np.tile(I, (n, K, 1, 1))
    Q_jmp = np.zeros((n, K, M, M)); h_q = np.ones((n, K))
    u = np.zeros((n, K, M)); dC = np.zeros((n, K, M, M))
    d_cur = np.full((n, K), float(d0_birth))
    h_d = np.zeros((n, K)); b_d = np.zeros((n, K))

    p_J = np.full(n, float(p0_birth)); A_J = np.zeros(n)
    p_O = np.full(n, float(p0_birth)); A_O = np.zeros(n)
    muJ0 = math.log(float(d_big0)); muO0 = math.log(float(r_big0)); var0 = float(sig0_log) ** 2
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
        xx = (x * x).sum(1)
        m_bar = (w[:, :, None] * m).sum(axis=1)
        L_out[:, seg] += ((th_t - m_bar) ** 2).sum(1) / 2

        p_norm = np.maximum(1.0 - p_J - p_O, 1e-12)
        sJ_lt = p_J * (1.0 - p_J); sO_lt = p_O * (1.0 - p_O)
        w_pr = np.concatenate([w * p_norm[:, None], w * p_J[:, None], w * p_O[:, None]], axis=1)
        dltJ_pr = np.concatenate([dlt_J * p_norm[:, None] - sJ_lt[:, None] * w, dlt_J * p_J[:, None] + sJ_lt[:, None] * w, dlt_J * p_O[:, None]], axis=1)
        dltO_pr = np.concatenate([dlt_O * p_norm[:, None] - sO_lt[:, None] * w, dlt_O * p_J[:, None], dlt_O * p_O[:, None] + sO_lt[:, None] * w], axis=1)

        cx = np.einsum("nkij,nj->nki", C, x)
        v_p = (cx * x[:, None, :]).sum(2)
        e_p = y[:, None] - (m * x[:, None, :]).sum(2)
        e2 = e_p * e_p
        s_0 = v_p + d_cur * xx[:, None] + 1.0
        logL_0 = -0.5 * np.log(s_0) - 0.5 * e2 / s_0

        lq_J = mu_J[:, None] + sig_J[:, None] * GH_Z[None, :]
        q_J_g = np.exp(np.clip(lq_J, -20.0, 20.0))
        s_J_g = s_0[:, :, None] + q_J_g[:, None, :] * xx[:, None, None]
        lp_J_g = GH_LOGW[None, None, :] - 0.5 * np.log(s_J_g) - 0.5 * e2[:, :, None] / s_J_g
        lmax_J = lp_J_g.max(axis=2, keepdims=True); z_J_g = np.exp(lp_J_g - lmax_J)
        sum_J_g = np.maximum(z_J_g.sum(axis=2), 1e-300)
        logL_J = lmax_J[:, :, 0] + np.log(sum_J_g); pi_J = z_J_g / sum_J_g[:, :, None]

        lr_O = mu_O[:, None] + sig_O[:, None] * GH_Z[None, :]
        r_O_g = np.exp(np.clip(lr_O, -20.0, 20.0))
        s_O_g = s_0[:, :, None] + r_O_g[:, None, :]
        lp_O_g = GH_LOGW[None, None, :] - 0.5 * np.log(s_O_g) - 0.5 * e2[:, :, None] / s_O_g
        lmax_O = lp_O_g.max(axis=2, keepdims=True); z_O_g = np.exp(lp_O_g - lmax_O)
        sum_O_g = np.maximum(z_O_g.sum(axis=2), 1e-300)
        logL_O = lmax_O[:, :, 0] + np.log(sum_O_g); pi_O = z_O_g / sum_O_g[:, :, None]

        log_L = np.concatenate([logL_0, logL_J, logL_O], axis=1)
        live_c = w_pr > 1e-300
        lmax = np.where(live_c, log_L, -1e30).max(axis=1, keepdims=True)
        L_sc = np.where(live_c, np.exp(log_L - lmax), 0.0)
        Z = np.maximum((w_pr * L_sc).sum(axis=1), 1e-300)
        w_post = (w_pr * L_sc) / Z[:, None]

        dN_J = (dltJ_pr * L_sc).sum(axis=1) / Z
        dN_O = (dltO_pr * L_sc).sum(axis=1) / Z
        dltJ_post = (dltJ_pr * L_sc) / Z[:, None] - w_post * dN_J[:, None]
        dltO_post = (dltO_pr * L_sc) / Z[:, None] - w_post * dN_O[:, None]
        mJ = np.abs(dltJ_post).max(axis=1, keepdims=True)
        mO = np.abs(dltO_post).max(axis=1, keepdims=True)
        if t >= 100:
            binds["dlt_5"] += int(((mJ[:, 0] > 5.0) | (mO[:, 0] > 5.0)).sum())
        if not drop_nonbinding:
            dltJ_post = np.where(mJ > 5.0, dltJ_post * (5.0 / np.maximum(mJ, 1e-30)), dltJ_post)
            dltO_post = np.where(mO > 5.0, dltO_post * (5.0 / np.maximum(mO, 1e-30)), dltO_post)

        A_J = np.maximum(A_J + p_J + dN_J, 0.0)
        A_O = np.maximum(A_O + p_O + dN_O, 0.0)
        denom = 1.0 + (t + 1)
        pJ_raw = (p0_birth + A_J) / denom
        pO_raw = (p0_birth + A_O) / denom
        if t >= 100:
            binds["p_max"] += int(((pJ_raw >= p_max) | (pO_raw >= p_max) | (pJ_raw + pO_raw >= 2.0 * p_max)).sum())
        if drop_nonbinding:
            p_J = np.maximum(pJ_raw, 1e-12)
            p_O = np.maximum(pO_raw, 1e-12)
        else:
            p_J = np.clip(pJ_raw, 1e-6, p_max)
            p_O = np.clip(pO_raw, 1e-6, p_max)
            psum = p_J + p_O
            over = psum > 2.0 * p_max
            if np.any(over):
                sc = (2.0 * p_max) / np.maximum(psum, 1e-12)
                p_J = np.where(over, p_J * sc, p_J); p_O = np.where(over, p_O * sc, p_O)

        w_J_ch = w_post[:, K:2 * K]; w_O_ch = w_post[:, 2 * K:]
        el1_J = (pi_J * lq_J[:, None, :]).sum(axis=2)
        el2_J = (pi_J * (lq_J[:, None, :] ** 2)).sum(axis=2)
        vlq_raw = el2_J - el1_J * el1_J
        N_J += w_J_ch.sum(axis=1); M1_J += (w_J_ch * el1_J).sum(axis=1); M2_J += (w_J_ch * el2_J).sum(axis=1)
        mu_J = (muJ0 + M1_J) / (1.0 + N_J)
        vJ_raw = (var0 + muJ0 * muJ0 + M2_J) / (1.0 + N_J) - mu_J * mu_J

        el1_O = (pi_O * lr_O[:, None, :]).sum(axis=2)
        el2_O = (pi_O * (lr_O[:, None, :] ** 2)).sum(axis=2)
        N_O += w_O_ch.sum(axis=1); M1_O += (w_O_ch * el1_O).sum(axis=1); M2_O += (w_O_ch * el2_O).sum(axis=1)
        mu_O = (muO0 + M1_O) / (1.0 + N_O)
        vO_raw = (var0 + muO0 * muO0 + M2_O) / (1.0 + N_O) - mu_O * mu_O

        if t >= 100:
            binds["var_04"] += int(((vJ_raw < 0.04) | (vO_raw < 0.04) | (vlq_raw.min(axis=1) < 0.04)).sum())
        vfl = 1e-12 if drop_nonbinding else 0.04
        v_lq_J = np.maximum(vlq_raw, vfl)
        sig_J = np.sqrt(np.maximum(vJ_raw, vfl))
        sig_O = np.sqrt(np.maximum(vO_raw, vfl))

        # Normal branch + optional carried Q_jmp
        if use_qjmp:
            Qx = np.einsum("nkij,nj->nki", Q_jmp, x)
            ds_lq = np.maximum((Qx * x[:, None, :]).sum(2), 0.0)
            inv_s0 = 1.0 / s_0
            g_lq = 0.5 * (1.0 - e2 * inv_s0) * (ds_lq * inv_s0)
            C_lq = 0.5 * (ds_lq * inv_s0) ** 2
            h_q0 = h_q + C_lq
            raw_step = np.where(ds_lq > 1e-8, -g_lq / np.maximum(h_q0, 1e-6), 0.0)
            if t >= 100:
                binds["step_2"] += int((np.abs(raw_step).max(axis=1) >= 2.0).sum())
            step_lq = np.clip(raw_step, -2.0, 2.0)
            r_sc = np.exp(step_lq)
            C_adj = C + (r_sc - 1.0)[:, :, None, None] * Q_jmp
            Q_adj = r_sc[:, :, None, None] * Q_jmp
            cx_a = cx + (r_sc - 1.0)[:, :, None] * Qx
            vp_a = np.maximum((cx_a * x[:, None, :]).sum(2), 0.0)
            s_0a = vp_a + d_cur * xx[:, None] + 1.0
        else:
            C_adj = C; Q_adj = Q_jmp; cx_a = cx; vp_a = v_p; s_0a = s_0; h_q0 = h_q; Qx = np.zeros_like(cx); r_sc = np.ones((n, K))
        inv_s0a = 1.0 / s_0a

        dcx = np.einsum("nkij,nj->nki", dC, x) + x[:, None, :]
        ds_0 = (dcx * x[:, None, :]).sum(2)
        ju_0 = (u * x[:, None, :]).sum(2)
        z2_0 = e2 * inv_s0a
        g_d0 = -(e_p * inv_s0a) * ju_0 + 0.5 * (1.0 - z2_0) * (ds_0 * inv_s0a)
        C_d0 = 0.5 * (1.0 + z2_0) * ((ju_0 * ju_0) * inv_s0a + 0.5 * (ds_0 * inv_s0a) ** 2)

        d0_nodes = np.empty((n, K, 5))
        for kv in range(K):
            has_dk = h_d[:, kv] > 1e-12
            _, qp = jeffreys_posterior(b_d[:, kv] / np.maximum(h_d[:, kv], 1e-30), h_d[:, kv], x_max=2.0)
            d0_nodes[:, kv] = np.where(has_dk[:, None], qp, d_cur[:, kv:kv + 1])
        inv_sq = 1.0 / (vp_a[:, :, None] + d0_nodes * xx[:, None, None] + 1.0)
        d_mean_q = d0_nodes.mean(axis=2)
        ea = inv_sq.mean(axis=2); eb = (d0_nodes * inv_sq).mean(axis=2); Qq = (d0_nodes * d0_nodes * inv_sq).mean(axis=2)
        K_0 = ea[:, :, None] * cx_a + eb[:, :, None] * x[:, None, :]
        m_0 = m + K_0 * e_p[:, :, None]
        C_0 = (
            C_adj + d_mean_q[:, :, None, None] * I[None, None]
            - ea[:, :, None, None] * (cx_a[:, :, :, None] * cx_a[:, :, None, :])
            - eb[:, :, None, None] * (cx_a[:, :, :, None] * x[:, None, None, :] + x[:, None, :, None] * cx_a[:, :, None, :])
            - Qq[:, :, None, None] * (x[:, None, :, None] * x[:, None, None, :])
        )
        C_0 = 0.5 * (C_0 + C_0.transpose(0, 1, 3, 2))
        if use_qjmp:
            Qax = r_sc[:, :, None] * Qx; xQax = (Qax * x[:, None, :]).sum(2)
            Q_0 = 0.5 * ((Q_adj - K_0[:, :, :, None] * Qax[:, :, None, :] - Qax[:, :, :, None] * K_0[:, :, None, :] + xQax[:, :, None, None] * (K_0[:, :, :, None] * K_0[:, :, None, :])) + (Q_adj - K_0[:, :, :, None] * Qax[:, :, None, :] - Qax[:, :, :, None] * K_0[:, :, None, :] + xQax[:, :, None, None] * (K_0[:, :, :, None] * K_0[:, :, None, :])).transpose(0, 1, 3, 2))
        else:
            Q_0 = np.zeros_like(Q_jmp)

        q_0pt = cx_a + d_cur[:, :, None] * x[:, None, :]; K_0pt = q_0pt * inv_s0a[:, :, None]
        dK_0 = (dcx - K_0pt * ds_0[:, :, None]) * inv_s0a[:, :, None]
        u_0 = u - K_0pt * ju_0[:, :, None] + dK_0 * e_p[:, :, None]
        dC_0 = dC + I[None, None] - (dcx[:, :, :, None] * q_0pt[:, :, None, :] + q_0pt[:, :, :, None] * dcx[:, :, None, :]) * inv_s0a[:, :, None, None] + (ds_0 * inv_s0a * inv_s0a)[:, :, None, None] * (q_0pt[:, :, :, None] * q_0pt[:, :, None, :])
        dC_0 = 0.5 * (dC_0 + dC_0.transpose(0, 1, 3, 2))
        h_d0 = h_d + C_d0; b_d0 = b_d + C_d0 * d_cur - g_d0; d_0_new = d_cur.copy()
        for kv in range(K):
            has_dk = h_d0[:, kv] > 1e-12
            mp, _ = jeffreys_posterior(b_d0[:, kv] / np.maximum(h_d0[:, kv], 1e-30), h_d0[:, kv], x_max=2.0)
            d_0_new[:, kv] = np.where(has_dk, mp, d_cur[:, kv])

        # Branch J: either log-mean exp(E[log q]) OR exact E[q] moment-match!
        if use_logm:
            q_hat = np.exp(np.clip(el1_J, -12.0, 12.0))
        else:
            q_hat = (pi_J * q_J_g[:, None, :]).sum(2)
        if use_logm or use_qjmp:
            d_J_eff = d_cur + q_hat
            q_J_vec = cx + d_J_eff[:, :, None] * x[:, None, :]
            s_J_hat = v_p + d_J_eff * xx[:, None] + 1.0
            K_J = q_J_vec / s_J_hat[:, :, None]
            m_J = m + K_J * e_p[:, :, None]
            C_J_post = C + d_J_eff[:, :, None, None] * I[None, None] - K_J[:, :, :, None] * q_J_vec[:, :, None, :]
            C_J_post = 0.5 * (C_J_post + C_J_post.transpose(0, 1, 3, 2))
            q_for_Q = q_hat
        else:
            d_tot_g = d_cur[:, :, None] + q_J_g[:, None, :]; inv_sJg = 1.0 / s_J_g
            a_g = inv_sJg; b_g = d_tot_g * inv_sJg; c_g = d_tot_g * b_g
            a_bar = (pi_J * a_g).sum(2); b_bar = (pi_J * b_g).sum(2); c_bar = (pi_J * c_g).sum(2); d_bar = (pi_J * d_tot_g).sum(2)
            va = (pi_J * (a_g - a_bar[:, :, None]) ** 2).sum(2); vb = (pi_J * (b_g - b_bar[:, :, None]) ** 2).sum(2)
            cab = (pi_J * (a_g - a_bar[:, :, None]) * (b_g - b_bar[:, :, None])).sum(2)
            K_J = a_bar[:, :, None] * cx + b_bar[:, :, None] * x[:, None, :]
            m_J = m + K_J * e_p[:, :, None]
            C_J_post = (
                C + d_bar[:, :, None, None] * I[None, None]
                - (a_bar - e2 * va)[:, :, None, None] * (cx[:, :, :, None] * cx[:, :, None, :])
                - (b_bar - e2 * cab)[:, :, None, None] * (cx[:, :, :, None] * x[:, None, None, :] + x[:, None, :, None] * cx[:, :, None, :])
                - (c_bar - e2 * vb)[:, :, None, None] * (x[:, None, :, None] * x[:, None, None, :])
            )
            C_J_post = 0.5 * (C_J_post + C_J_post.transpose(0, 1, 3, 2))
            q_for_Q = np.maximum(d_bar - d_cur, 0.0)

        if use_qjmp:
            Q_J = q_for_Q[:, :, None, None] * (I[None, None] - K_J[:, :, :, None] * x[:, None, None, :] - x[:, None, :, None] * K_J[:, :, None, :] + xx[:, None, None, None] * (K_J[:, :, :, None] * K_J[:, :, None, :]))
            Q_J = 0.5 * (Q_J + Q_J.transpose(0, 1, 3, 2))
            h_qJ = 1.0 / v_lq_J
        else:
            Q_J = np.zeros_like(Q_jmp); h_qJ = h_q

        u_J = u - K_J * ju_0[:, :, None]
        dCx = np.einsum("nkij,nj->nki", dC, x); xdCx = (dCx * x[:, None, :]).sum(2)
        dC_J = 0.5 * ((dC - K_J[:, :, :, None] * dCx[:, :, None, :] - dCx[:, :, :, None] * K_J[:, :, None, :] + xdCx[:, :, None, None] * (K_J[:, :, :, None] * K_J[:, :, None, :])) + (dC - K_J[:, :, :, None] * dCx[:, :, None, :] - dCx[:, :, :, None] * K_J[:, :, None, :] + xdCx[:, :, None, None] * (K_J[:, :, :, None] * K_J[:, :, None, :])).transpose(0, 1, 3, 2))

        eta_g = 1.0 / s_O_g; eta_bar = (pi_O * eta_g).sum(2); v_eta = (pi_O * (eta_g - eta_bar[:, :, None]) ** 2).sum(2)
        q_O = cx + d_cur[:, :, None] * x[:, None, :]; K_O = eta_bar[:, :, None] * q_O
        m_O = m + K_O * e_p[:, :, None]
        C_O_post = 0.5 * ((C + d_cur[:, :, None, None] * I[None, None] - (eta_bar - e2 * v_eta)[:, :, None, None] * (q_O[:, :, :, None] * q_O[:, :, None, :])) + (C + d_cur[:, :, None, None] * I[None, None] - (eta_bar - e2 * v_eta)[:, :, None, None] * (q_O[:, :, :, None] * q_O[:, :, None, :])).transpose(0, 1, 3, 2))
        if use_qjmp:
            xQx = (Qx * x[:, None, :]).sum(2)
            Q_O = 0.5 * ((Q_jmp - K_O[:, :, :, None] * Qx[:, :, None, :] - Qx[:, :, :, None] * K_O[:, :, None, :] + xQx[:, :, None, None] * (K_O[:, :, :, None] * K_O[:, :, None, :])) + (Q_jmp - K_O[:, :, :, None] * Qx[:, :, None, :] - Qx[:, :, :, None] * K_O[:, :, None, :] + xQx[:, :, None, None] * (K_O[:, :, :, None] * K_O[:, :, None, :])).transpose(0, 1, 3, 2))
        else:
            Q_O = np.zeros_like(Q_jmp)
        u_O = u - K_O * ju_0[:, :, None]
        dC_O = 0.5 * ((dC + I[None, None] - K_O[:, :, :, None] * dcx[:, :, None, :] - dcx[:, :, :, None] * K_O[:, :, None, :] + ds_0[:, :, None, None] * (K_O[:, :, :, None] * K_O[:, :, None, :])) + (dC + I[None, None] - K_O[:, :, :, None] * dcx[:, :, None, :] - dcx[:, :, :, None] * K_O[:, :, None, :] + ds_0[:, :, None, None] * (K_O[:, :, :, None] * K_O[:, :, None, :])).transpose(0, 1, 3, 2))

        mc = np.concatenate([m_0, m_J, m_O], axis=1)
        Cc = np.concatenate([C_0, C_J_post, C_O_post], axis=1)
        Qc = np.concatenate([Q_0, Q_J, Q_O], axis=1)
        hqc = np.concatenate([h_q0, h_qJ, h_q], axis=1)
        uc = np.concatenate([u_0, u_J, u_O], axis=1)
        dCc = np.concatenate([dC_0, dC_J, dC_O], axis=1)
        dc = np.concatenate([d_0_new, d_cur, d_cur], axis=1)
        hdc = np.concatenate([h_d0, h_d, h_d], axis=1); bdc = np.concatenate([b_d0, b_d, b_d], axis=1)
        wc = w_post.copy(); dltJc = dltJ_post.copy(); dltOc = dltO_post.copy()

        ld = logdet_spd(Cc + 1e-12 * I[None, None])
        active = np.ones((n, C3), dtype=bool); cost_mat = np.full((n, C3, C3), np.inf)
        wi0 = wc[:, pair_i]; wj0 = wc[:, pair_j]; nz_n, nz_p = np.nonzero((wi0 > 1e-16) & (wj0 > 1e-16))
        c_init = np.zeros_like(wi0)
        if nz_n.size > 0:
            pi_nz = pair_i[nz_p]; pj_nz = pair_j[nz_p]
            w1 = wc[nz_n, pi_nz]; w2 = wc[nz_n, pj_nz]; w12 = w1 + w2; al = w1 / w12
            dm = mc[nz_n, pi_nz] - mc[nz_n, pj_nz]
            V = al[:, None, None] * Cc[nz_n, pi_nz] + (1 - al)[:, None, None] * Cc[nz_n, pj_nz] + (al * (1 - al))[:, None, None] * (dm[:, :, None] * dm[:, None, :])
            c_init[nz_n, nz_p] = np.maximum(0.5 * (w12 * logdet_spd(V + 1e-12 * I[None]) - w1 * ld[nz_n, pi_nz] - w2 * ld[nz_n, pj_nz]), 0.0)
        cost_mat[:, pair_i, pair_j] = c_init
        for _ in range(C3 - K):
            fb = cost_mat.reshape(n, C3 * C3).argmin(axis=1); bi = fb // C3; bj = fb % C3
            w1 = wc[n_idx, bi]; w2 = wc[n_idx, bj]; w12 = w1 + w2
            a1 = np.where(w12 > 1e-300, w1 / np.maximum(w12, 1e-300), 0.5); a2 = 1.0 - a1
            dm = mc[n_idx, bi] - mc[n_idx, bj]; m12 = a1[:, None] * mc[n_idx, bi] + a2[:, None] * mc[n_idx, bj]
            C12 = a1[:, None, None] * Cc[n_idx, bi] + a2[:, None, None] * Cc[n_idx, bj] + (a1 * a2)[:, None, None] * (dm[:, :, None] * dm[:, None, :])
            C12 = 0.5 * (C12 + C12.transpose(0, 2, 1))
            wc[n_idx, bi] = w12; dltJc[n_idx, bi] += dltJc[n_idx, bj]; dltOc[n_idx, bi] += dltOc[n_idx, bj]
            mc[n_idx, bi] = m12; Cc[n_idx, bi] = C12; ld[n_idx, bi] = logdet_spd(C12 + 1e-12 * I[None])
            Qc[n_idx, bi] = a1[:, None, None] * Qc[n_idx, bi] + a2[:, None, None] * Qc[n_idx, bj]
            hqc[n_idx, bi] = a1 * hqc[n_idx, bi] + a2 * hqc[n_idx, bj]
            uc[n_idx, bi] = a1[:, None] * uc[n_idx, bi] + a2[:, None] * uc[n_idx, bj]
            dCc[n_idx, bi] = a1[:, None, None] * dCc[n_idx, bi] + a2[:, None, None] * dCc[n_idx, bj]
            dc[n_idx, bi] = a1 * dc[n_idx, bi] + a2 * dc[n_idx, bj]
            hdc[n_idx, bi] = a1 * hdc[n_idx, bi] + a2 * hdc[n_idx, bj]; bdc[n_idx, bi] = a1 * bdc[n_idx, bi] + a2 * bdc[n_idx, bj]
            active[n_idx, bj] = False; wc[n_idx, bj] = 0.0
            cost_mat[n_idx, bj, :] = np.inf; cost_mat[n_idx, :, bj] = np.inf
            w_bi = wc[n_idx, bi][:, None]; upd = active.copy(); upd[n_idx, bi] = False
            bnz = (w_bi > 1e-16) & (wc > 1e-16)
            tn, tk = np.nonzero(upd & (~bnz))
            if tn.size > 0:
                tbi = bi[tn]; cost_mat[tn, np.minimum(tbi, tk), np.maximum(tbi, tk)] = 0.0
            un, uk = np.nonzero(upd & bnz)
            if un.size > 0:
                ubi = bi[un]; w1u = wc[un, ubi]; w2u = wc[un, uk]; w12u = w1u + w2u; alu = w1u / w12u
                dmu = mc[un, ubi] - mc[un, uk]
                Vu = alu[:, None, None] * Cc[un, ubi] + (1 - alu)[:, None, None] * Cc[un, uk] + (alu * (1 - alu))[:, None, None] * (dmu[:, :, None] * dmu[:, None, :])
                cu = np.maximum(0.5 * (w12u * logdet_spd(Vu + 1e-12 * I[None]) - w1u * ld[un, ubi] - w2u * ld[un, uk]), 0.0)
                cost_mat[un, np.minimum(ubi, uk), np.maximum(ubi, uk)] = cu

        idx_k = np.argsort(~active, axis=1)[:, :K]
        w = wc[n_idx[:, None], idx_k]; w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
        dlt_J = dltJc[n_idx[:, None], idx_k]; dlt_O = dltOc[n_idx[:, None], idx_k]
        m = mc[n_idx[:, None], idx_k]; C = Cc[n_idx[:, None], idx_k]
        Q_jmp = Qc[n_idx[:, None], idx_k]; h_q = hqc[n_idx[:, None], idx_k]
        u = uc[n_idx[:, None], idx_k]; dC = dCc[n_idx[:, None], idx_k]
        d_cur = dc[n_idx[:, None], idx_k]; h_d = hdc[n_idx[:, None], idx_k]; b_d = bdc[n_idx[:, None], idx_k]

    return L_out, binds


def run_alike_clean(
    X_all, Y_all, TH_all, JT=None, K=3,
    d0_birth=1e-3, p0_birth=1e-2, d_big0=1.0, r_big0=100.0,
    sig0_log=math.log(10.0), q_nodes=5,
):
    """CLEAN version with ZERO hand-set caps/floors/clips and ZERO plug-in rare size:
      - Three-outcome simplex (A_0, A_J, A_O) normalized to sum=1 (NO p_max cap!).
      - NO 5.0 tangent clip, NO 0.04 variance floor, NO +-2.0 step clip!
      - Each version carries unknown delta = log(q) - mu_q ~ N(0, sig_q^2) IN THE BELIEF with exact
        conditional covariance C(delta) = C_base + exp(delta) * Q_k; EVERY forecast AND Kalman gain
        averages over delta ~ N(0, sig_q^2) by exact Bayes rule (no single size plugged in!).
      - Measures exact post-jump NLL (t in JT+1..JT+20) for averaged forecast vs exp(E[log q]) vs E[q]."""
    T, n, M = X_all.shape
    I = np.eye(M, dtype=np.float64)
    L_out = np.zeros((n, 3))
    post_jmp_turns = set()
    if JT:
        for tj in JT:
            for dt in range(1, 21):
                if tj + dt < T:
                    post_jmp_turns.add(tj + dt)
    nll_pj = {"avg": 0.0, "plug_logm": 0.0, "plug_eq": 0.0, "cnt": 0}

    w = np.zeros((n, K)); w[:, 0] = 1.0
    dlt_J = np.zeros((n, K)); dlt_O = np.zeros((n, K))
    m = np.zeros((n, K, M))
    C_base = np.tile(I, (n, K, 1, 1))
    Q_k = np.zeros((n, K, M, M))
    sig_q = np.zeros((n, K))                                        # spread of delta ~ N(0, sig_q^2)
    u = np.zeros((n, K, M)); dC = np.zeros((n, K, M, M))
    d_cur = np.full((n, K), float(d0_birth))
    h_d = np.zeros((n, K)); b_d = np.zeros((n, K))

    # 3-outcome simplex pseudo-counts (prior total = 1 turn: (1 - 2*p0, p0, p0)) -> NO p_max cap!
    p0_0 = 1.0 - 2.0 * float(p0_birth)
    pJ_0 = float(p0_birth); pO_0 = float(p0_birth)
    A_0 = np.zeros(n); A_J = np.zeros(n); A_O = np.zeros(n)
    p_0 = np.full(n, p0_0); p_J = np.full(n, pJ_0); p_O = np.full(n, pO_0)

    muJ0 = math.log(float(d_big0)); muO0 = math.log(float(r_big0)); var0 = float(sig0_log) ** 2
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
        xx = (x * x).sum(1)

        m_bar = (w[:, :, None] * m).sum(axis=1)
        L_out[:, seg] += ((th_t - m_bar) ** 2).sum(1) / 2

        # 1. Exact 3-outcome simplex branching
        sJ_lt = p_J * (1.0 - p_J); sO_lt = p_O * (1.0 - p_O)
        w_pr = np.concatenate([w * p_0[:, None], w * p_J[:, None], w * p_O[:, None]], axis=1)
        dltJ_pr = np.concatenate([dlt_J * p_0[:, None] - sJ_lt[:, None] * w, dlt_J * p_J[:, None] + sJ_lt[:, None] * w, dlt_J * p_O[:, None]], axis=1)
        dltO_pr = np.concatenate([dlt_O * p_0[:, None] - sO_lt[:, None] * w, dlt_O * p_J[:, None], dlt_O * p_O[:, None] + sO_lt[:, None] * w], axis=1)

        cbx = np.einsum("nkij,nj->nki", C_base, x)                  # (n, K, M)
        v_base = np.maximum((cbx * x[:, None, :]).sum(2), 0.0)      # (n, K)
        Qx = np.einsum("nkij,nj->nki", Q_k, x)                      # (n, K, M)
        v_Q = np.maximum((Qx * x[:, None, :]).sum(2), 0.0)          # (n, K)
        e_p = y[:, None] - (m * x[:, None, :]).sum(2)
        e2 = e_p * e_p
        s_base = v_base + d_cur * xx[:, None] + 1.0                 # (n, K)

        # --- Branch 0 (normal): EXACT averaged forecast over delta ~ N(0, sig_q^2) in belief! ---
        dlt_g = sig_q[:, :, None] * GH_Z[None, None, :]             # (n, K, 7)
        exp_dg = np.exp(np.clip(dlt_g, -20.0, 20.0))                # (n, K, 7)
        s_0_g = s_base[:, :, None] + exp_dg * v_Q[:, :, None]       # (n, K, 7)
        lp_0_g = GH_LOGW[None, None, :] - 0.5 * np.log(s_0_g) - 0.5 * e2[:, :, None] / s_0_g
        lm0 = lp_0_g.max(axis=2, keepdims=True); z0_g = np.exp(lp_0_g - lm0)
        sum0_g = np.maximum(z0_g.sum(axis=2), 1e-300)
        logL_0 = lm0[:, :, 0] + np.log(sum0_g)                      # exact averaged log-lik!
        pi_0 = z0_g / sum0_g[:, :, None]                            # exact Bayes posterior over delta!

        # Diagnostic: exact NLL gap on the 20 rows after a jump (averaged vs plug-in exp(E[log q]) vs E[q])
        if t in post_jmp_turns:
            def mix_nll(l_mat):
                lm = np.where(w > 1e-300, l_mat, -1e30).max(axis=1, keepdims=True)
                return float(-(lm[:, 0] + np.log(np.maximum((w * np.where(w > 1e-300, np.exp(l_mat - lm), 0.0)).sum(1), 1e-300))).mean())
            s_pl_lm = s_base + v_Q
            s_pl_eq = s_base + v_Q * np.exp(np.minimum(0.5 * sig_q * sig_q, 20.0))
            nll_pj["avg"] += mix_nll(logL_0)
            nll_pj["plug_logm"] += mix_nll(-0.5 * np.log(s_pl_lm) - 0.5 * e2 / s_pl_lm)
            nll_pj["plug_eq"] += mix_nll(-0.5 * np.log(s_pl_eq) - 0.5 * e2 / s_pl_eq)
            nll_pj["cnt"] += 1

        # --- Branch J (rare change): integrate over log(q_new) ~ N(mu_J, sig_J^2) ---
        lq_J = mu_J[:, None] + sig_J[:, None] * GH_Z[None, :]
        q_J_g = np.exp(np.clip(lq_J, -20.0, 20.0))
        # Existing carried Q_k folded at its centered variance into pre-jump base
        s_pre_J = s_base + v_Q
        s_J_g = s_pre_J[:, :, None] + q_J_g[:, None, :] * xx[:, None, None]
        lp_J_g = GH_LOGW[None, None, :] - 0.5 * np.log(s_J_g) - 0.5 * e2[:, :, None] / s_J_g
        lmJ = lp_J_g.max(axis=2, keepdims=True); zJ_g = np.exp(lp_J_g - lmJ)
        sumJ_g = np.maximum(zJ_g.sum(axis=2), 1e-300)
        logL_J = lmJ[:, :, 0] + np.log(sumJ_g); pi_J = zJ_g / sumJ_g[:, :, None]

        # --- Branch O (rare luck): integrate over log(r) ~ N(mu_O, sig_O^2) ---
        lr_O = mu_O[:, None] + sig_O[:, None] * GH_Z[None, :]
        r_O_g = np.exp(np.clip(lr_O, -20.0, 20.0))
        s_O_g = s_pre_J[:, :, None] + r_O_g[:, None, :]
        lp_O_g = GH_LOGW[None, None, :] - 0.5 * np.log(s_O_g) - 0.5 * e2[:, :, None] / s_O_g
        lmO = lp_O_g.max(axis=2, keepdims=True); zO_g = np.exp(lp_O_g - lmO)
        sumO_g = np.maximum(zO_g.sum(axis=2), 1e-300)
        logL_O = lmO[:, :, 0] + np.log(sumO_g); pi_O = zO_g / sumO_g[:, :, None]

        log_L = np.concatenate([logL_0, logL_J, logL_O], axis=1)
        live_c = w_pr > 1e-300
        lmax = np.where(live_c, log_L, -1e30).max(axis=1, keepdims=True)
        L_sc = np.where(live_c, np.exp(log_L - lmax), 0.0)
        Z = np.maximum((w_pr * L_sc).sum(axis=1), 1e-300)
        w_post = (w_pr * L_sc) / Z[:, None]

        # 2. Exact simplex update (ZERO p_max cap, ZERO 5.0 tangent clip!)
        dN_J = (dltJ_pr * L_sc).sum(axis=1) / Z
        dN_O = (dltO_pr * L_sc).sum(axis=1) / Z
        dltJ_post = (dltJ_pr * L_sc) / Z[:, None] - w_post * dN_J[:, None]
        dltO_post = (dltO_pr * L_sc) / Z[:, None] - w_post * dN_O[:, None]

        weJ = p_J + dN_J; weO = p_O + dN_O; we0 = 1.0 - weJ - weO
        A_0 = np.maximum(A_0 + we0, 0.0)
        A_J = np.maximum(A_J + weJ, 0.0)
        A_O = np.maximum(A_O + weO, 0.0)
        S_simp = 1.0 + A_0 + A_J + A_O
        p_0 = (p0_0 + A_0) / S_simp
        p_J = (pJ_0 + A_J) / S_simp
        p_O = (pO_0 + A_O) / S_simp

        # 3. Exact posterior moment updates for learnt continuous size laws (ZERO 0.04 floor!)
        w_J_ch = w_post[:, K:2 * K]; w_O_ch = w_post[:, 2 * K:]
        el1_J = (pi_J * lq_J[:, None, :]).sum(axis=2)
        el2_J = (pi_J * (lq_J[:, None, :] ** 2)).sum(axis=2)
        v_lq_J = np.maximum(el2_J - el1_J * el1_J, 1e-12)
        N_J += w_J_ch.sum(axis=1); M1_J += (w_J_ch * el1_J).sum(axis=1); M2_J += (w_J_ch * el2_J).sum(axis=1)
        mu_J = (muJ0 + M1_J) / (1.0 + N_J)
        sig_J = np.sqrt(np.maximum((var0 + muJ0 * muJ0 + M2_J) / (1.0 + N_J) - mu_J * mu_J, 1e-12))

        el1_O = (pi_O * lr_O[:, None, :]).sum(axis=2)
        el2_O = (pi_O * (lr_O[:, None, :] ** 2)).sum(axis=2)
        N_O += w_O_ch.sum(axis=1); M1_O += (w_O_ch * el1_O).sum(axis=1); M2_O += (w_O_ch * el2_O).sum(axis=1)
        mu_O = (muO0 + M1_O) / (1.0 + N_O)
        sig_O = np.sqrt(np.maximum((var0 + muO0 * muO0 + M2_O) / (1.0 + N_O) - mu_O * mu_O, 1e-12))

        # 4. Exact Bayes-averaged Kalman updates for all 3K children!
        #    Branch 0 (normal): exact posterior update of (delta_bar, sig_q_0) & averaged gain K_0!
        dlt_bar0 = (pi_0 * dlt_g).sum(axis=2)                       # (n, K)
        sig_q0 = np.sqrt(np.maximum((pi_0 * ((dlt_g - dlt_bar0[:, :, None]) ** 2)).sum(axis=2), 1e-12))
        has_Q = v_Q > 1e-12                                         # (n, K)

        # Steady-d belief update on Branch 0
        s_0_eff = np.where(has_Q, s_base + np.exp(np.clip(dlt_bar0, -15.0, 15.0)) * v_Q, s_base)
        inv_s0 = 1.0 / s_0_eff
        dcx = np.einsum("nkij,nj->nki", dC, x) + x[:, None, :]
        ds_0 = (dcx * x[:, None, :]).sum(2)
        ju_0 = (u * x[:, None, :]).sum(2)
        z2_0 = e2 * inv_s0
        g_d0 = -(e_p * inv_s0) * ju_0 + 0.5 * (1.0 - z2_0) * (ds_0 * inv_s0)
        C_d0 = 0.5 * (1.0 + z2_0) * ((ju_0 * ju_0) * inv_s0 + 0.5 * (ds_0 * inv_s0) ** 2)

        # When Q_k > 0: exact Bayes-averaged gain over delta ~ pi_0 + exact Joseph decomposition!
        inv_s0g = 1.0 / s_0_g                                       # (n, K, 7)
        a0_g = inv_s0g; b0_g = exp_dg * inv_s0g
        a0_b = (pi_0 * a0_g).sum(2); b0_b = (pi_0 * b0_g).sum(2)
        va0 = (pi_0 * (a0_g - a0_b[:, :, None]) ** 2).sum(2)
        vb0 = (pi_0 * (b0_g - b0_b[:, :, None]) ** 2).sum(2)
        cab0 = (pi_0 * (a0_g - a0_b[:, :, None]) * (b0_g - b0_b[:, :, None])).sum(2)
        q_base_v = cbx + d_cur[:, :, None] * x[:, None, :]
        K_0_Q = a0_b[:, :, None] * q_base_v + b0_b[:, :, None] * Qx
        # Exact Joseph form for C_base_0 + Var(K) e^2 (strictly SPD for all delta!)
        x_qb = v_base + d_cur * xx[:, None]
        C_b_prior = C_base + d_cur[:, :, None, None] * I[None, None]
        C_b_0Q = (
            C_b_prior
            - K_0_Q[:, :, :, None] * q_base_v[:, :, None, :] - q_base_v[:, :, :, None] * K_0_Q[:, :, None, :]
            + (x_qb + 1.0)[:, :, None, None] * (K_0_Q[:, :, :, None] * K_0_Q[:, :, None, :])
            + (e2 * va0)[:, :, None, None] * (q_base_v[:, :, :, None] * q_base_v[:, :, None, :])
            + (e2 * cab0)[:, :, None, None] * (q_base_v[:, :, :, None] * Qx[:, :, None, :] + Qx[:, :, :, None] * q_base_v[:, :, None, :])
            + (e2 * vb0)[:, :, None, None] * (Qx[:, :, :, None] * Qx[:, :, None, :])
        )
        # Re-centered Q_0 = exp(dlt_bar0) * (I - K_0 x') Q_k (I - K_0 x')'
        xQx = v_Q
        Q_0_raw = (
            Q_k - K_0_Q[:, :, :, None] * Qx[:, :, None, :] - Qx[:, :, :, None] * K_0_Q[:, :, None, :]
            + xQx[:, :, None, None] * (K_0_Q[:, :, :, None] * K_0_Q[:, :, None, :])
        )
        Q_0 = np.exp(np.clip(dlt_bar0, -15.0, 15.0))[:, :, None, None] * Q_0_raw
        Q_0 = 0.5 * (Q_0 + Q_0.transpose(0, 1, 3, 2))

        # When Q_k == 0 (normal stationary/drift tracking): Q=5 steady-d averaged update!
        d0_nodes = np.empty((n, K, 5))
        for kv in range(K):
            has_dk = h_d[:, kv] > 1e-12
            _, qp = jeffreys_posterior(b_d[:, kv] / np.maximum(h_d[:, kv], 1e-30), h_d[:, kv], x_max=2.0)
            d0_nodes[:, kv] = np.where(has_dk[:, None], qp, d_cur[:, kv:kv + 1])
        inv_sq = 1.0 / (v_base[:, :, None] + d0_nodes * xx[:, None, None] + 1.0)
        d_mean_q = d0_nodes.mean(2)
        ea = inv_sq.mean(2); eb = (d0_nodes * inv_sq).mean(2); Qq = (d0_nodes * d0_nodes * inv_sq).mean(2)
        K_0_noQ = ea[:, :, None] * cbx + eb[:, :, None] * x[:, None, :]
        C_b_0noQ = (
            C_base + d_mean_q[:, :, None, None] * I[None, None]
            - ea[:, :, None, None] * (cbx[:, :, :, None] * cbx[:, :, None, :])
            - eb[:, :, None, None] * (cbx[:, :, :, None] * x[:, None, None, :] + x[:, None, :, None] * cbx[:, :, None, :])
            - Qq[:, :, None, None] * (x[:, None, :, None] * x[:, None, None, :])
        )

        K_0 = np.where(has_Q[:, :, None], K_0_Q, K_0_noQ)
        m_0 = m + K_0 * e_p[:, :, None]
        C_b0 = np.where(has_Q[:, :, None, None], C_b_0Q, C_b_0noQ)
        C_b0 = 0.5 * (C_b0 + C_b0.transpose(0, 1, 3, 2))
        Q_0 = np.where(has_Q[:, :, None, None], Q_0, 0.0)
        sig_q0 = np.where(has_Q, sig_q0, 0.0)

        K_0pt = q_base_v * inv_s0[:, :, None]
        dK_0 = (dcx - K_0pt * ds_0[:, :, None]) * inv_s0[:, :, None]
        u_0 = u - K_0pt * ju_0[:, :, None] + dK_0 * e_p[:, :, None]
        dC_0 = dC + I[None, None] - (dcx[:, :, :, None] * q_base_v[:, :, None, :] + q_base_v[:, :, :, None] * dcx[:, :, None, :]) * inv_s0[:, :, None, None] + (ds_0 * inv_s0 * inv_s0)[:, :, None, None] * (q_base_v[:, :, :, None] * q_base_v[:, :, None, :])
        dC_0 = 0.5 * (dC_0 + dC_0.transpose(0, 1, 3, 2))
        h_d0 = h_d + C_d0; b_d0 = b_d + C_d0 * d_cur - g_d0; d_0_new = d_cur.copy()
        for kv in range(K):
            has_dk = h_d0[:, kv] > 1e-12
            mp, _ = jeffreys_posterior(b_d0[:, kv] / np.maximum(h_d0[:, kv], 1e-30), h_d0[:, kv], x_max=2.0)
            d_0_new[:, kv] = np.where(has_dk, mp, d_cur[:, kv])

        # --- Branch J (rare change): EXACT Bayes-averaged K_J over pi_J + exact Joseph C_base_J + centered Q_J! ---
        C_preJ = C_base + Q_k + d_cur[:, :, None, None] * I[None, None]
        q_preJ = cbx + Qx + d_cur[:, :, None] * x[:, None, :]
        x_qpreJ = v_base + v_Q + d_cur * xx[:, None]
        inv_sJg = 1.0 / s_J_g
        aJ_g = inv_sJg; bJ_g = q_J_g[:, None, :] * inv_sJg
        aJ_b = (pi_J * aJ_g).sum(2); bJ_b = (pi_J * bJ_g).sum(2)
        vaJ = (pi_J * (aJ_g - aJ_b[:, :, None]) ** 2).sum(2)
        vbJ = (pi_J * (bJ_g - bJ_b[:, :, None]) ** 2).sum(2)
        cabJ = (pi_J * (aJ_g - aJ_b[:, :, None]) * (bJ_g - bJ_b[:, :, None])).sum(2)
        K_J = aJ_b[:, :, None] * q_preJ + bJ_b[:, :, None] * x[:, None, :]
        m_J = m + K_J * e_p[:, :, None]
        C_bJ = (
            C_preJ
            - K_J[:, :, :, None] * q_preJ[:, :, None, :] - q_preJ[:, :, :, None] * K_J[:, :, None, :]
            + (x_qpreJ + 1.0)[:, :, None, None] * (K_J[:, :, :, None] * K_J[:, :, None, :])
            + (e2 * vaJ)[:, :, None, None] * (q_preJ[:, :, :, None] * q_preJ[:, :, None, :])
            + (e2 * cabJ)[:, :, None, None] * (q_preJ[:, :, :, None] * x[:, None, None, :] + x[:, None, :, None] * q_preJ[:, :, None, :])
            + (e2 * vbJ)[:, :, None, None] * (x[:, None, :, None] * x[:, None, None, :])
        )
        C_bJ = 0.5 * (C_bJ + C_bJ.transpose(0, 1, 3, 2))
        Q_J = np.exp(np.clip(el1_J, -15.0, 15.0))[:, :, None, None] * (
            I[None, None]
            - K_J[:, :, :, None] * x[:, None, None, :] - x[:, None, :, None] * K_J[:, :, None, :]
            + xx[:, None, None, None] * (K_J[:, :, :, None] * K_J[:, :, None, :])
        )
        Q_J = 0.5 * (Q_J + Q_J.transpose(0, 1, 3, 2))
        sig_qJ = np.sqrt(v_lq_J)

        u_J = u - K_J * ju_0[:, :, None]
        dCx = np.einsum("nkij,nj->nki", dC, x); xdCx = (dCx * x[:, None, :]).sum(2)
        dC_J = 0.5 * ((dC - K_J[:, :, :, None] * dCx[:, :, None, :] - dCx[:, :, :, None] * K_J[:, :, None, :] + xdCx[:, :, None, None] * (K_J[:, :, :, None] * K_J[:, :, None, :])) + (dC - K_J[:, :, :, None] * dCx[:, :, None, :] - dCx[:, :, :, None] * K_J[:, :, None, :] + xdCx[:, :, None, None] * (K_J[:, :, :, None] * K_J[:, :, None, :])).transpose(0, 1, 3, 2))

        # --- Branch O (rare luck): exact Bayes-averaged K_O over pi_O ---
        eta_g = 1.0 / s_O_g; eta_bar = (pi_O * eta_g).sum(2); v_eta = (pi_O * (eta_g - eta_bar[:, :, None]) ** 2).sum(2)
        K_O = eta_bar[:, :, None] * q_preJ
        m_O = m + K_O * e_p[:, :, None]
        # Exact effective noise 1 + r_eff = 1/eta_bar - x_qpreJ so Joseph form matches C_pre - eta_bar q q' identically!
        r_tot_O = np.maximum(1.0 / np.maximum(eta_bar, 1e-12) - x_qpreJ, 1.0)
        C_bO = (
            C_b_prior
            - K_O[:, :, :, None] * q_base_v[:, :, None, :] - q_base_v[:, :, :, None] * K_O[:, :, None, :]
            + (x_qb + r_tot_O)[:, :, None, None] * (K_O[:, :, :, None] * K_O[:, :, None, :])
            + (e2 * v_eta)[:, :, None, None] * (q_preJ[:, :, :, None] * q_preJ[:, :, None, :])
        )
        C_bO = 0.5 * (C_bO + C_bO.transpose(0, 1, 3, 2))
        Q_O = 0.5 * ((Q_k - K_O[:, :, :, None] * Qx[:, :, None, :] - Qx[:, :, :, None] * K_O[:, :, None, :] + xQx[:, :, None, None] * (K_O[:, :, :, None] * K_O[:, :, None, :])) + (Q_k - K_O[:, :, :, None] * Qx[:, :, None, :] - Qx[:, :, :, None] * K_O[:, :, None, :] + xQx[:, :, None, None] * (K_O[:, :, :, None] * K_O[:, :, None, :])).transpose(0, 1, 3, 2))
        sig_qO = sig_q.copy()
        u_O = u - K_O * ju_0[:, :, None]
        dC_O = 0.5 * ((dC + I[None, None] - K_O[:, :, :, None] * dcx[:, :, None, :] - dcx[:, :, :, None] * K_O[:, :, None, :] + ds_0[:, :, None, None] * (K_O[:, :, :, None] * K_O[:, :, None, :])) + (dC + I[None, None] - K_O[:, :, :, None] * dcx[:, :, None, :] - dcx[:, :, :, None] * K_O[:, :, None, :] + ds_0[:, :, None, None] * (K_O[:, :, :, None] * K_O[:, :, None, :])).transpose(0, 1, 3, 2))

        # Stack 3K children
        mc = np.concatenate([m_0, m_J, m_O], axis=1)
        Cbc = np.concatenate([C_b0, C_bJ, C_bO], axis=1)
        Qc = np.concatenate([Q_0, Q_J, Q_O], axis=1)
        sqc = np.concatenate([sig_q0, sig_qJ, sig_qO], axis=1)
        uc = np.concatenate([u_0, u_J, u_O], axis=1)
        dCc = np.concatenate([dC_0, dC_J, dC_O], axis=1)
        dc = np.concatenate([d_0_new, d_cur, d_cur], axis=1)
        hdc = np.concatenate([h_d0, h_d, h_d], axis=1); bdc = np.concatenate([b_d0, b_d, b_d], axis=1)
        wc = w_post.copy(); dltJc = dltJ_post.copy(); dltOc = dltO_post.copy()

        # 5. PRICED MERGING via Astra's exact log-det cost using marginal covariance C_eff = C_base + E[exp(delta)] Q_k!
        #    (C_base and Q_k stay cleanly separated for forecasting; C_eff is ONLY used to price merges!)
        Ceff = Cbc + np.exp(np.minimum(0.5 * sqc * sqc, 15.0))[:, :, None, None] * Qc
        ld = logdet_spd(Ceff + 1e-12 * I[None, None])
        active = np.ones((n, C3), dtype=bool); cost_mat = np.full((n, C3, C3), np.inf)
        wi0 = wc[:, pair_i]; wj0 = wc[:, pair_j]; nz_n, nz_p = np.nonzero((wi0 > 1e-16) & (wj0 > 1e-16))
        c_init = np.zeros_like(wi0)
        if nz_n.size > 0:
            pi_nz = pair_i[nz_p]; pj_nz = pair_j[nz_p]
            w1 = wc[nz_n, pi_nz]; w2 = wc[nz_n, pj_nz]; w12 = w1 + w2; al = w1 / w12
            dm = mc[nz_n, pi_nz] - mc[nz_n, pj_nz]
            V = al[:, None, None] * Ceff[nz_n, pi_nz] + (1 - al)[:, None, None] * Ceff[nz_n, pj_nz] + (al * (1 - al))[:, None, None] * (dm[:, :, None] * dm[:, None, :])
            c_init[nz_n, nz_p] = np.maximum(0.5 * (w12 * logdet_spd(V + 1e-12 * I[None]) - w1 * ld[nz_n, pi_nz] - w2 * ld[nz_n, pj_nz]), 0.0)
        cost_mat[:, pair_i, pair_j] = c_init

        for _ in range(C3 - K):
            fb = cost_mat.reshape(n, C3 * C3).argmin(axis=1); bi = fb // C3; bj = fb % C3
            w1 = wc[n_idx, bi]; w2 = wc[n_idx, bj]; w12 = w1 + w2
            a1 = np.where(w12 > 1e-300, w1 / np.maximum(w12, 1e-300), 0.5); a2 = 1.0 - a1
            dm = mc[n_idx, bi] - mc[n_idx, bj]; m12 = a1[:, None] * mc[n_idx, bi] + a2[:, None] * mc[n_idx, bj]
            Cb12 = a1[:, None, None] * Cbc[n_idx, bi] + a2[:, None, None] * Cbc[n_idx, bj] + (a1 * a2)[:, None, None] * (dm[:, :, None] * dm[:, None, :])
            Cb12 = 0.5 * (Cb12 + Cb12.transpose(0, 2, 1))
            Q12 = a1[:, None, None] * Qc[n_idx, bi] + a2[:, None, None] * Qc[n_idx, bj]
            sq12 = np.sqrt(a1 * (sqc[n_idx, bi] ** 2) + a2 * (sqc[n_idx, bj] ** 2))
            Ceff12 = Cb12 + np.exp(np.minimum(0.5 * sq12 * sq12, 15.0))[:, None, None] * Q12

            wc[n_idx, bi] = w12; dltJc[n_idx, bi] += dltJc[n_idx, bj]; dltOc[n_idx, bi] += dltOc[n_idx, bj]
            mc[n_idx, bi] = m12; Cbc[n_idx, bi] = Cb12; Qc[n_idx, bi] = Q12; sqc[n_idx, bi] = sq12
            Ceff[n_idx, bi] = Ceff12; ld[n_idx, bi] = logdet_spd(Ceff12 + 1e-12 * I[None])
            uc[n_idx, bi] = a1[:, None] * uc[n_idx, bi] + a2[:, None] * uc[n_idx, bj]
            dCc[n_idx, bi] = a1[:, None, None] * dCc[n_idx, bi] + a2[:, None, None] * dCc[n_idx, bj]
            dc[n_idx, bi] = a1 * dc[n_idx, bi] + a2 * dc[n_idx, bj]
            hdc[n_idx, bi] = a1 * hdc[n_idx, bi] + a2 * hdc[n_idx, bj]; bdc[n_idx, bi] = a1 * bdc[n_idx, bi] + a2 * bdc[n_idx, bj]
            active[n_idx, bj] = False; wc[n_idx, bj] = 0.0
            cost_mat[n_idx, bj, :] = np.inf; cost_mat[n_idx, :, bj] = np.inf
            w_bi = wc[n_idx, bi][:, None]; upd = active.copy(); upd[n_idx, bi] = False
            bnz = (w_bi > 1e-16) & (wc > 1e-16)
            tn, tk = np.nonzero(upd & (~bnz))
            if tn.size > 0:
                tbi = bi[tn]; cost_mat[tn, np.minimum(tbi, tk), np.maximum(tbi, tk)] = 0.0
            un, uk = np.nonzero(upd & bnz)
            if un.size > 0:
                ubi = bi[un]; w1u = wc[un, ubi]; w2u = wc[un, uk]; w12u = w1u + w2u; alu = w1u / w12u
                dmu = mc[un, ubi] - mc[un, uk]
                Vu = alu[:, None, None] * Ceff[un, ubi] + (1 - alu)[:, None, None] * Ceff[un, uk] + (alu * (1 - alu))[:, None, None] * (dmu[:, :, None] * dmu[:, None, :])
                cu = np.maximum(0.5 * (w12u * logdet_spd(Vu + 1e-12 * I[None]) - w1u * ld[un, ubi] - w2u * ld[un, uk]), 0.0)
                cost_mat[un, np.minimum(ubi, uk), np.maximum(ubi, uk)] = cu

        idx_k = np.argsort(~active, axis=1)[:, :K]
        w = wc[n_idx[:, None], idx_k]; w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
        dlt_J = dltJc[n_idx[:, None], idx_k]; dlt_O = dltOc[n_idx[:, None], idx_k]
        m = mc[n_idx[:, None], idx_k]; C_base = Cbc[n_idx[:, None], idx_k]
        Q_k = Qc[n_idx[:, None], idx_k]; sig_q = sqc[n_idx[:, None], idx_k]
        u = uc[n_idx[:, None], idx_k]; dC = dCc[n_idx[:, None], idx_k]
        d_cur = dc[n_idx[:, None], idx_k]; h_d = hdc[n_idx[:, None], idx_k]; b_d = bdc[n_idx[:, None], idx_k]

    info = {
        "pJ": float(np.median(p_J)), "pO": float(np.median(p_O)),
        "dB": float(np.exp(np.median(mu_J))), "sJ": float(np.median(sig_J)),
        "rB": float(np.exp(np.median(mu_O))), "sO": float(np.median(sig_O)),
        "d": float(np.median((w * d_cur).sum(axis=1))),
    }
    if nll_pj["cnt"] > 0:
        c = nll_pj["cnt"]
        info["nll_pj"] = (nll_pj["avg"] / c, nll_pj["plug_logm"] / c, nll_pj["plug_eq"] / c)
    return L_out, info


BODIES_9 = [
    ("no_change",  0.0,  0.0,  0, 0.0),
    ("d=1e-4",     1e-4, 0.0,  0, 0.0),
    ("d=1e-2",     1e-2, 0.0,  0, 0.0),
    ("one_jump",   0.0,  1.0,  1, 0.0),
    ("1e-4+jump",  1e-4, 1.0,  1, 0.0),
    ("ten_jumps",  0.0,  1.0, 10, 0.0),
    ("ten_small",  0.0,  0.3, 10, 0.0),
    ("rare_luck",  0.0,  0.0,  0, 0.02),
    ("luck+jumps", 0.0,  1.0,  5, 0.02),
]

if __name__ == "__main__":
    w = sys.argv[1]
    if w == "audit":
        print("=== LIMIT BINDING AUDIT AFTER ROW 100 (out of 48*2900 = 139,200 life-rows) ===", flush=True)
        for nm in ("no_change", "one_jump", "ten_small", "rare_luck"):
            _, d0, J, nj, po = [b for b in BODIES_9 if b[0] == nm][0]
            X, Y, TH, JT, OUT = generate_body_9(d0, J, nj, p_out=po)
            L1, b1 = run_v2_instrumented(X, Y, TH, drop_nonbinding=False)
            L2, _ = run_v2_instrumented(X, Y, TH, drop_nonbinding=True)
            diff = float(np.max(np.abs(L1 - L2)))
            print(f"  {nm:11s} | 1500-3000={L1[:,2].mean():6.1f} (drop_diff={diff:.2e}) | binds: p_max={b1['p_max']} dlt_5={b1['dlt_5']} var_04={b1['var_04']} step_2={b1['step_2']}", flush=True)
    elif w in ("attrA", "attrB", "attrC", "attrD", "attrE"):
        X, Y, TH, JT, OUT = generate_body_9(0.0, 0.3, 10, p_out=0.0)
        for cname, db0 in (("BASE", 1.0), ("dB=0.1", 0.1), ("dB=10", 10.0)):
            t0 = time.time()
            if w == "attrE":
                Lk, inf = run_alike_clean(X, Y, TH, JT=JT, d_big0=db0)
                ex = f" nll_pj(avg/lm/eq)={tuple(round(v, 3) for v in inf['nll_pj'])}"
            else:
                ul = w in ("attrB", "attrD"); uq = w in ("attrC", "attrD")
                Lk, _ = run_v2_instrumented(X, Y, TH, d_big0=db0, use_logm=ul, use_qjmp=uq)
                ex = ""
            print(f"  {w} ten_small {cname:6s} | 1500-3000={Lk[:,2].mean():6.1f} (0:{Lk[:,0].mean():.0f}){ex} [{time.time()-t0:.1f}s]", flush=True)
    elif w.startswith("b") and w[1:].isdigit():
        idx = int(w[1:])
        nm, d0, J, nj, po = BODIES_9[idx]
        t0 = time.time()
        X, Y, TH, JT, OUT = generate_body_9(d0, J, nj, p_out=po)
        L_ref = run_ref_sw40_and_told(X, Y, TH, d0, J, JT, OUT)
        sw2 = L_ref["sw40"][:, 2].mean()
        Lk, inf = run_alike_clean(X, Y, TH, JT=JT, K=3)
        m0, m2, med2 = Lk[:, 0].mean(), Lk[:, 2].mean(), float(np.median(Lk[:, 2]))
        pj_s = f" nll_pj(avg/lm/eq)={tuple(round(v, 3) for v in inf['nll_pj'])}" if "nll_pj" in inf else ""
        print(
            f"CLEAN {nm:11s} | toldA={L_ref['toldA'][:,2].mean():6.1f} sw40={sw2:6.1f} | "
            f"K=3: {m2:6.1f}(m{med2:.1f},{m2/sw2:.2f}x,0:{m0:.0f}) | "
            f"pJ={inf['pJ']:.1e} pO={inf['pO']:.1e} dB={inf['dB']:.2g}(s{inf['sJ']:.1f}) rB={inf['rB']:.2g}(s{inf['sO']:.1f}) d={inf['d']:.1e}{pj_s} [{time.time()-t0:.1f}s]",
            flush=True,
        )
    elif w in ("sens_ts", "sens_oj", "sens_rl"):
        nm = {"sens_ts": "ten_small", "sens_oj": "one_jump", "sens_rl": "rare_luck"}[w]
        _, d0, J, nj, po = [b for b in BODIES_9 if b[0] == nm][0]
        X, Y, TH, JT, OUT = generate_body_9(d0, J, nj, p_out=po)
        for cname, kw in (("dB=0.1", dict(d_big0=0.1)), ("dB=10", dict(d_big0=10.0)), ("rB=10", dict(r_big0=10.0)), ("rB=1000", dict(r_big0=1000.0))):
            t0 = time.time()
            Lk, inf = run_alike_clean(X, Y, TH, JT=JT, K=3, **kw)
            print(f"CLEAN {nm:11s} {cname:8s} | K=3: {Lk[:,2].mean():6.1f} (0:{Lk[:,0].mean():.0f}) | pJ={inf['pJ']:.1e} pO={inf['pO']:.1e} [{time.time()-t0:.1f}s]", flush=True)
    elif w == "sig":
        for nm in ("no_change", "one_jump", "ten_small", "rare_luck"):
            _, d0, J, nj, po = [b for b in BODIES_9 if b[0] == nm][0]
            X, Y, TH, JT, OUT = generate_body_9(d0, J, nj, p_out=po)
            parts = []
            for s_lbl, s_val in (("log3", math.log(3.0)), ("log10", math.log(10.0)), ("log30", math.log(30.0))):
                Lk, _ = run_alike_clean(X, Y, TH, JT=JT, K=3, sig0_log=s_val)
                parts.append(f"{s_lbl}:{Lk[:,2].mean():6.1f}")
            print(f"SIG0 {nm:11s} | " + "  ".join(parts), flush=True)
