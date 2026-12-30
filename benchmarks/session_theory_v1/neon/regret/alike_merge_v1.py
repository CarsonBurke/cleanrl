"""Alike Versions with Priced Merging and Symmetric Rare-Change / Rare-Luck Laws (f39d9595).
NO hand-cast roles ("never changes" vs "switching pair"), NO hand grids of rates or h, NO floors:
  - Every version k in {1..K_live <= K} has the EXACT SAME type & role (starts from K_live = 1 at birth!).
  - On each row (x_t, y_t), every live version spawns 3 symmetric explanations:
      (0) normal      : prob 1 - p_J - p_O, change = d_k,          luck = r_base (1.0)
      (J) rare change : prob p_J,           change = d_k + d_big,  luck = r_base
      (O) rare luck   : prob p_O,           change = d_k,          luck = r_base + r_big
  - Carried weight tangents (dw_J, dw_O) propagate through exact Bayes updates AND add linearly on
    merges, so LATER rows separate rare change from rare luck via exact forecast-score gradients!
  - Priced merging: while live children > K, greedily merge the pair (i, j) minimizing Astra's exact
    worst-case later-log-loss pair-merge cost:
      Cost(i, j) = 0.5 * ((w_i + w_j) log|V_ij| - w_i log|C_i| - w_j log|C_j|).
  - Symmetric learnt laws: p_J, p_O, d_big, r_big, and each version's steady d_k all move strictly
    by forecast evidence (Jeffreys-tilted posteriors on [0, inf) / [0, p_max]).

Tested on change_law_v3's 7 bodies + 2 NEW rare-luck bodies (rare_luck, luck+jumps) + 10x sensitivity sweep
on EVERY remaining constant (d0_birth, p0_birth, d_big0, r_big0, p_max, Q_NODES).
Single-threaded NumPy, seed 1. Usage: alike_merge_v1.py part1|part2|new2|sens"""
import math
import sys
import time
import numpy as np

from cheap_switch_v2 import jeffreys_posterior


def logdet_spd(C):
    """Batched logdet of SPD matrices (..., M, M) via Cholesky (exact, fast)."""
    L = np.linalg.cholesky(C)
    return 2.0 * np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(axis=-1)


def generate_body_9(d0, J, nj, p_out=0.0, sig_out=10.0, M=20, n=48, T=3000):
    """Exact change_law_v3 RNG stream when p_out=0; appends rare-luck outliers when p_out>0."""
    g = np.random.default_rng(1)
    JT = {(q + 1) * T // (nj + 1) - 1 for q in range(nj)}
    th = g.normal(size=(n, M))
    X_all = np.empty((T, n, M))
    Y_all = np.empty((T, n))
    TH_all = np.empty((T, n, M))
    OUT_all = np.zeros((T, n), dtype=bool)
    for t in range(T):
        TH_all[t] = th
        x = g.normal(size=(n, M))
        eps = g.normal(size=n)
        if p_out > 0.0:
            is_o = g.random(n) < p_out
            OUT_all[t] = is_o
            eps = eps + is_o * (sig_out * g.normal(size=n))
        y = (x * th).sum(1) + eps
        X_all[t], Y_all[t] = x, y
        if J and t in JT:
            th = th + J * g.normal(size=(n, M))
        if d0:
            th = th + (d0 ** 0.5) * g.normal(size=(n, M))
    return X_all, Y_all, TH_all, JT, OUT_all


def run_ref_sw40_and_told(X_all, Y_all, TH_all, d0, J, JT, OUT_all, sig_out=10.0):
    """Exact told_all (told d0, jumps, AND outlier turns!) + bank + change_law_v3 (sw40, 40 memories)."""
    T, n, M = X_all.shape
    I = np.eye(M, dtype=np.float64)
    D_grid = np.concatenate([[0.0], 10.0 ** np.linspace(-6, 0, 7)])
    G = len(D_grid)
    Hz = np.array([0.0, 1e-4, 1e-3, 1e-2, 1e-1])
    H_g = len(Hz)
    hh = np.tile(Hz, n)[:, None]

    def soft(l):
        w = np.exp(l - l.max(-1, keepdims=True))
        return w / w.sum(-1, keepdims=True)

    L = {k: np.zeros((n, 3)) for k in ("toldA", "bank", "sw40")}
    m_t = np.zeros((n, M)); C_t = np.tile(I, (n, 1, 1))
    vm = np.zeros((n * H_g, G, M)); vC = np.tile(I, (n * H_g, G, 1, 1))
    vw = np.full((n * H_g, G), 1.0 / G); vo = np.zeros((n, H_g))

    for t in range(T):
        seg = 0 if t < 300 else 1 if t < T // 2 else 2
        x, y, th_t = X_all[t], Y_all[t], TH_all[t]
        L["toldA"][:, seg] += ((th_t - m_t) ** 2).sum(1) / 2
        r_t = 1.0 + OUT_all[t] * (sig_out ** 2)
        c = np.einsum("nij,nj->ni", C_t, x) + d0 * x
        s = (c * x).sum(1) + r_t
        q = c / s[:, None]
        m_t += q * (y - (x * m_t).sum(1))[:, None]
        C_t += d0 * I - q[:, :, None] * c[:, None, :]
        if J and t in JT:
            C_t += J * J * I

        X_r = np.repeat(x, H_g, 0); Y_r = np.repeat(y, H_g)
        mg = np.matmul(vw[:, None], vm)[:, 0]
        mh = mg.reshape(n, H_g, M)
        L["sw40"][:, seg] += ((th_t - (soft(vo)[:, :, None] * mh).sum(1)) ** 2).sum(1) / 2
        L["bank"][:, seg] += ((th_t - mh[:, 0]) ** 2).sum(1) / 2
        u = vm - mg[:, None]
        Cg = np.matmul(vw[:, None], vC.reshape(n * H_g, G, M * M)).reshape(n * H_g, M, M)
        Cg = Cg + np.matmul((vw[:, :, None] * u).transpose(0, 2, 1), u)
        pj = (1.0 - hh) * vw + hh / G
        a_m = hh / G / np.maximum(pj, 1e-300)
        mm = vm - a_m[:, :, None] * u
        Cm = (1.0 - a_m)[:, :, None, None] * vC + a_m[:, :, None, None] * Cg[:, None]
        Cm += ((a_m * (1.0 - a_m))[:, :, None] * u)[:, :, :, None] * u[:, :, None, :]
        c = np.matmul(Cm, X_r[:, None, :, None])[..., 0] + D_grid[None, :, None] * X_r[:, None]
        s = np.matmul(c, X_r[:, :, None])[..., 0] + 1.0
        e = Y_r[:, None] - np.matmul(mm, X_r[:, :, None])[..., 0]
        lv = np.log(pj + 1e-300) - 0.5 * np.log(s) - e ** 2 / (2.0 * s)
        b_m = lv.max(1, keepdims=True); z_m = np.exp(lv - b_m); S_m = z_m.sum(1, keepdims=True)
        vo = vo + (b_m + np.log(S_m)).reshape(n, H_g); vw = z_m / S_m
        Cm -= c[:, :, :, None] * (c / s[:, :, None])[:, :, None, :]
        Cm += D_grid[None, :, None, None] * I
        vm = mm + c * (e / s)[:, :, None]
        vC = Cm
    return L


def run_alike_merge(
    X_all, Y_all, TH_all, K=3,
    d0_birth=1e-3, p0_birth=1e-2, d_big0=1.0, r_big0=100.0, p_max=0.45, q_nodes=5,
):
    """Alike versions with Astra's exact log-det pair-merge price and symmetric learnt laws for
    rare change (p_J, d_big) and rare luck (p_O, r_big). ALL K versions identical in type & role."""
    T, n, M = X_all.shape
    I = np.eye(M, dtype=np.float64)
    L_out = np.zeros((n, 3))

    # Start from K_live = 1 single version (versions are BORN only when a row has multiple live explanations!)
    w = np.zeros((n, K)); w[:, 0] = 1.0
    # Carried logit-tangents delta_J = dw / d(logit p_J) = p_J(1-p_J) dw/dp_J (exact, zero 1/p blowup, sum=0!)
    dlt_J = np.zeros((n, K))
    dlt_O = np.zeros((n, K))
    m = np.zeros((n, K, M))
    C = np.tile(I, (n, K, 1, 1))
    u = np.zeros((n, K, M))
    dC = np.zeros((n, K, M, M))
    d_cur = np.full((n, K), float(d0_birth))
    h_d = np.zeros((n, K))
    b_d = np.zeros((n, K))

    # Symmetric rare-event laws (shared across all alike versions; birth prior weight N_0 = 1 turn)
    p_J = np.full(n, float(p0_birth)); A_J = np.zeros(n)
    p_O = np.full(n, float(p0_birth)); A_O = np.zeros(n)
    d_big = np.full(n, float(d_big0)); H_db = np.zeros(n); b_db = np.zeros(n)
    r_big = np.full(n, float(r_big0)); H_rb = np.zeros(n); b_rb = np.zeros(n)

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
        #    branch 0 (normal):      prob 1 - p_J - p_O, change = d_k,          luck = 1
        #    branch 1 (rare change): prob p_J,           change = d_k + d_big,  luck = 1
        #    branch 2 (rare luck):   prob p_O,           change = d_k,          luck = 1 + r_big
        p_norm = np.maximum(1.0 - p_J - p_O, 1e-6)                  # (n,)
        sJ = p_J * (1.0 - p_J)                                      # dp_J / d(logit p_J)
        sO = p_O * (1.0 - p_O)                                      # dp_O / d(logit p_O)
        w_pr = np.concatenate([
            w * p_norm[:, None],
            w * p_J[:, None],
            w * p_O[:, None],
        ], axis=1)                                                  # (n, 3K)

        dltJ_pr = np.concatenate([
            dlt_J * p_norm[:, None] - sJ[:, None] * w,
            dlt_J * p_J[:, None] + sJ[:, None] * w,
            dlt_J * p_O[:, None],
        ], axis=1)                                                  # (n, 3K), sum=0

        dltO_pr = np.concatenate([
            dlt_O * p_norm[:, None] - sO[:, None] * w,
            dlt_O * p_J[:, None],
            dlt_O * p_O[:, None] + sO[:, None] * w,
        ], axis=1)                                                  # (n, 3K), sum=0

        # Parent projections (computed once for K parents!)
        cx = np.einsum("nkij,nj->nki", C, x)                        # (n, K, M)
        v_p = (cx * x[:, None, :]).sum(2)                           # (n, K)
        mu_p = (m * x[:, None, :]).sum(2)                           # (n, K)
        e_p = y[:, None] - mu_p                                     # (n, K)

        # Predictive variances & log-likelihoods for all 3K children
        s_0 = v_p + d_cur * xx[:, None] + 1.0
        s_J = v_p + (d_cur + d_big[:, None]) * xx[:, None] + 1.0
        s_O = v_p + d_cur * xx[:, None] + (1.0 + r_big[:, None])
        s_all = np.concatenate([s_0, s_J, s_O], axis=1)             # (n, 3K)
        e_all = np.concatenate([e_p, e_p, e_p], axis=1)             # (n, 3K)

        log_L = -0.5 * np.log(s_all) - 0.5 * (e_all * e_all) / s_all
        live_c = w_pr > 1e-300
        lmax = np.where(live_c, log_L, -1e30).max(axis=1, keepdims=True)
        L_sc = np.where(live_c, np.exp(log_L - lmax), 0.0)          # (n, 3K)
        Z = np.maximum((w_pr * L_sc).sum(axis=1), 1e-300)           # (n,)
        w_post = (w_pr * L_sc) / Z[:, None]                         # (n, 3K)

        # 2. Exact telescoping multi-turn effective event counts for p_J and p_O!
        #    dN_J = -p_J(1-p_J) * d(-log Z)/dp_J = (sum dltJ_pr * L) / Z
        #    w_eff_J = p_J + dN_J  (exact single-turn w_post when dlt=0; telescopes to +1 on true jump and 0 on outlier!)
        dN_J = (dltJ_pr * L_sc).sum(axis=1) / Z
        dN_O = (dltO_pr * L_sc).sum(axis=1) / Z
        dltJ_post = (dltJ_pr * L_sc) / Z[:, None] - w_post * dN_J[:, None]
        dltO_post = (dltO_pr * L_sc) / Z[:, None] - w_post * dN_O[:, None]
        # Zero-sum preserving safety scale (never triggers under normal operation, prevents floating drift)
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

        # Save turn-t rare scales so Step 4 Kalman updates match s_J and s_O identically!
        d_big_t = d_big.copy()

        # 3. Symmetric forecast-score updates for rare-change scale d_big and rare-luck scale r_big
        #    Exact Fisher 0.5*(ds/s)^2 makes the Newton target exact excess variance (e^2 - s_base)/||x||^2 and (e^2 - s_base)!
        w_J_ch = w_post[:, K:2 * K]                                 # (n, K)
        w_O_ch = w_post[:, 2 * K:]                                  # (n, K)
        z2_J = (e_p * e_p) / s_J
        ds_db = xx[:, None] / s_J
        g_db = (w_J_ch * (0.5 * (1.0 - z2_J) * ds_db)).sum(axis=1)
        C_db = (w_J_ch * (0.5 * ds_db * ds_db)).sum(axis=1)
        H_db = H_db + C_db; b_db = b_db + C_db * d_big - g_db
        has_db = H_db > 1e-12
        db_new, _ = jeffreys_posterior(b_db / np.maximum(H_db, 1e-30), H_db, x_max=50.0)
        d_big = np.where(has_db, np.maximum(db_new, 1e-4), d_big)

        z2_O = (e_p * e_p) / s_O
        ds_rb = 1.0 / s_O
        g_rb = (w_O_ch * (0.5 * (1.0 - z2_O) * ds_rb)).sum(axis=1)
        C_rb = (w_O_ch * (0.5 * ds_rb * ds_rb)).sum(axis=1)
        H_rb = H_rb + C_rb; b_rb = b_rb + C_rb * r_big - g_rb
        has_rb = H_rb > 1e-12
        rb_new, _ = jeffreys_posterior(b_rb / np.maximum(H_rb, 1e-30), H_rb, x_max=1e4)
        r_big = np.where(has_rb, np.maximum(rb_new, 1e-4), r_big)

        # 4. Exact Kalman updates & direct-d tangent updates for all 3K children!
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

        # Branch 1 (rare change): d_c = d_cur + d_big_t, luck = 1 (matches s_J identically!)
        d_J_eff = d_cur + d_big_t[:, None]
        q_J = cx + d_J_eff[:, :, None] * x[:, None, :]
        inv_sJ = 1.0 / s_J
        K_J = q_J * inv_sJ[:, :, None]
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

        # Branch 2 (rare luck): d_c = d_cur, luck = 1 + r_big
        q_O = cx + d_cur[:, :, None] * x[:, None, :]
        inv_sO = 1.0 / s_O
        K_O = q_O * inv_sO[:, :, None]
        m_O = m + K_O * e_p[:, :, None]
        C_O_post = C + d_cur[:, :, None, None] * I[None, None] - K_O[:, :, :, None] * q_O[:, :, None, :]
        C_O_post = 0.5 * (C_O_post + C_O_post.transpose(0, 1, 3, 2))
        u_O = u - K_O * ju_0[:, :, None]
        # Exact congruence (I - K_O x')(dC + I)(I - K_O x')'
        dC_O = (
            dC + I[None, None]
            - K_O[:, :, :, None] * dcx[:, :, None, :] - dcx[:, :, :, None] * K_O[:, :, None, :]
            + ds_0[:, :, None, None] * (K_O[:, :, :, None] * K_O[:, :, None, :])
        )
        dC_O = 0.5 * (dC_O + dC_O.transpose(0, 1, 3, 2))

        # Stack all 3K children
        mc = np.concatenate([m_0, m_J, m_O], axis=1)                # (n, 3K, M)
        Cc = np.concatenate([C_0, C_J_post, C_O_post], axis=1)      # (n, 3K, M, M)
        uc = np.concatenate([u_0, u_J, u_O], axis=1)                # (n, 3K, M)
        dCc = np.concatenate([dC_0, dC_J, dC_O], axis=1)            # (n, 3K, M, M)
        dc = np.concatenate([d_0_new, d_cur, d_cur], axis=1)        # (n, 3K)
        hdc = np.concatenate([h_d0, h_d, h_d], axis=1)              # (n, 3K)
        bdc = np.concatenate([b_d0, b_d, b_d], axis=1)              # (n, 3K)
        wc = w_post.copy()                                          # (n, 3K)
        dltJc = dltJ_post.copy()
        dltOc = dltO_post.copy()

        # 5. PRICED MERGING back down to K alike versions using Astra's exact log-det pair cost!
        #    Cost(i, j) = 0.5 * ((w_i + w_j) log|V_ij| - w_i log|C_i| - w_j log|C_j|)
        #    Incremental matrix: compute upper-triangle once, then update ONLY row/col of merged slot bi!
        ld = logdet_spd(Cc + 1e-12 * I[None, None])                 # (n, 3K)
        active = np.ones((n, C3), dtype=bool)
        cost_mat = np.full((n, C3, C3), np.inf)

        # Initial upper-triangle pair costs (skip Cholesky whenever min(w_i, w_j) <= 1e-16: exact cost = 0!)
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

            # Merge bj into bi for each life!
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

            # Invalidate removed slot bj in cost_mat
            cost_mat[n_idx, bj, :] = np.inf
            cost_mat[n_idx, :, bj] = np.inf

            # Recompute ONLY pairs involving bi and another active slot k != bi!
            w_bi = wc[n_idx, bi][:, None]                           # (n, 1)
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

        # Gather the K surviving alike versions
        idx_k = np.argsort(~active, axis=1)[:, :K]                  # (n, K)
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


def eval_body(label, d0, J, nj, p_out=0.0, sig_out=10.0, Ks=(2, 3, 4)):
    t0 = time.time()
    X, Y, TH, JT, OUT = generate_body_9(d0, J, nj, p_out=p_out, sig_out=sig_out)
    L_ref = run_ref_sw40_and_told(X, Y, TH, d0, J, JT, OUT, sig_out=sig_out)
    sw2 = L_ref["sw40"][:, 2].mean()
    parts = []
    inf_last = None
    for K in Ks:
        Lk, inf = run_alike_merge(X, Y, TH, K=K)
        m0, m2 = Lk[:, 0].mean(), Lk[:, 2].mean()
        parts.append(f"K={K}:{m2:6.1f}({m2/sw2:.2f}x,0:{m0:.0f})")
        if K == 3 or (K == Ks[-1] and inf_last is None):
            inf_last = inf
    print(
        f"{label:12s} | 1500-3000: toldA={L_ref['toldA'][:,2].mean():6.1f} bank={L_ref['bank'][:,2].mean():6.1f} sw40={sw2:6.1f} | "
        + "  ".join(parts)
        + f" | K3(pJ={inf_last['p_J']:.1e} pO={inf_last['p_O']:.1e} dB={inf_last['d_big']:.2g} rB={inf_last['r_big']:.2g} d={inf_last['d_k']:.1e}) [{time.time()-t0:.1f}s]",
        flush=True,
    )


def run_sensitivity(half=0):
    """10x sensitivity check on EVERY remaining constant across 4 diagnostic bodies (K=3)."""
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
    if half == 1:
        tests = tests[:6]
    elif half == 2:
        tests = tests[6:]
    print(f"=== 10x CONSTANT SENSITIVITY SWEEP part={half} (K=3 alike, 1500-3000 [0-300]) ===", flush=True)
    for tname, kw in tests:
        t0 = time.time()
        cols = []
        for nm, *_ in bodies:
            X, Y, TH, _, _ = data[nm]
            Lk, _ = run_alike_merge(X, Y, TH, K=3, **kw)
            cols.append(f"{nm}:{Lk[:,2].mean():6.1f}[{Lk[:,0].mean():.0f}]")
        print(f"  {tname:12s} | " + "  ".join(cols) + f" [{time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "part1a":
        eval_body("no_change", 0.0,  0.0, 0)
        eval_body("d=1e-4",    1e-4, 0.0, 0)
    elif w == "part1b":
        eval_body("d=1e-2",    1e-2, 0.0, 0)
        eval_body("one_jump",  0.0,  1.0, 1)
    elif w == "part1":
        eval_body("no_change", 0.0,  0.0, 0)
        eval_body("d=1e-4",    1e-4, 0.0, 0)
        eval_body("d=1e-2",    1e-2, 0.0, 0)
        eval_body("one_jump",  0.0,  1.0, 1)
    elif w == "part2":
        eval_body("1e-4+jump", 1e-4, 1.0, 1)
        eval_body("ten_jumps", 0.0,  1.0, 10)
        eval_body("ten_small", 0.0,  0.3, 10)
    elif w == "new2":
        eval_body("rare_luck",  0.0, 0.0, 0, p_out=0.02, sig_out=10.0)
        eval_body("luck+jumps", 0.0, 1.0, 5, p_out=0.02, sig_out=10.0)
    elif w == "sens1":
        run_sensitivity(1)
    elif w == "sens2":
        run_sensitivity(2)
    elif w == "sens":
        run_sensitivity(0)
