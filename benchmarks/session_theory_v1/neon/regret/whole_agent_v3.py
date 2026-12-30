"""Part 2 (cd0f7e92): Separating Suspect A (bent h = max_a q_a, each q_a smooth & learnt from rows of
act a, pay centred) vs Suspect B (355 shared belief-landing law: one law over all places & arms for
how the agent's own write moves its belief).

2x2 design on SPREAD_LAND, NARROW_LAND (r=2 and r=0), NARROW_FRESH, ANISO (353 break), NOSTART:
  lin_joint   - v2 baseline: linear h + full per-act landing B_all
  lin_shared  - Fix B only: linear h + 355 shared belief landing (picked vs idle, pooled over places/arms)
  bent_q      - Fix A only: bent h = max_a q_a, q_a = (rhat_a - rho) + theta_a' phi(s) via exact SARSA-LSTD
  bent_shared - Fix A + B: bent h = max_a q_a projected onto belief slope + 355 shared belief landing

All variants strictly causal, one-pass, zero bonus/luck/reach, bit-exact +-1 pay-shift invariant.
Usage: whole_agent_v3.py spread|narrow|narrow_fresh|aniso|nostart"""
import sys
import time
import numpy as np

from whole_agent_v1 import step_354_np, gen_body


def run_whole_agent_v3(
    X_all, TH_all, SAFE_all, EPS_all, U_rand,
    feat_mode, arch="bent_shared", r_zero=False, pay_shift=0.0, beta_ucb=0.0, temp_sm=0.0,
):
    T, n, D = X_all.shape
    K_arm = TH_all.shape[2]
    K = 1 + K_arm
    N = np.arange(n)
    I_D = np.eye(D)
    I_2 = np.eye(2)

    m_arm = np.zeros((n, K_arm, D))
    C_arm = np.broadcast_to(I_D, (n, K_arm, D, D)).copy()
    u_d = np.zeros((n, K_arm, D))
    u_s = np.zeros((n, K_arm, D))
    dC_d = np.zeros((n, K_arm, D, D))
    dC_s = np.zeros((n, K_arm, D, D))

    psi = np.zeros((n, 2))
    H_data = np.zeros((n, 2, 2))
    c0 = np.zeros(n)
    c0_safe = np.zeros(n)
    seen_safe = np.zeros(n, dtype=bool)

    tri_i, tri_j = np.triu_indices(D)
    tri_n = len(tri_i)
    is_baseline = feat_mode in ("pay_only", "oracle_th", "ucb_best", "sm_best")

    # Feature layout for state f(s) AND per-arm belief slice indices inside f(s)
    # Every mode puts arm-specific belief blocks at known contiguous positions so shared landing maps cleanly!
    # Layout:
    #   h_no_u    : [k, x(D), mx(K_arm)]                        -> per-arm b = [mx_j] (db=1), z = [1, b]
    #   h_u       : [k, mx(K_arm), u(K_arm)]                    -> per-arm b = [mx_j, u_j] (db=2), z = [1, b]
    #   h_u_scram : [k, mx(K_arm), u_scram(K_arm)]              -> per-arm b = [mx_j, u_sc_j] (db=2), z = [1, b]
    #   h_x_u     : [k, x(D), mx(K_arm), u(K_arm)]              -> per-arm b = [mx_j, u_j] (db=2), z = [1, b]
    #   h_cov     : [k, x(D), mx(K_arm), C_tri(K_arm*tri_n), u(K_arm)] -> per-arm b = [mx_j, C_tri_j, u_j] (db=2+tri_n), z = [1, x, b]
    if not is_baseline:
        if feat_mode == "h_no_u":
            F = 1 + D + K_arm
            db, dz = 1, 2
            arm_idx = [[1 + D + j] for j in range(K_arm)]
        elif feat_mode in ("h_u", "h_u_scram"):
            F = 1 + 2 * K_arm
            db, dz = 2, 3
            arm_idx = [[1 + j, 1 + K_arm + j] for j in range(K_arm)]
        elif feat_mode == "h_x_u":
            F = 1 + D + 2 * K_arm
            db, dz = 2, 3
            arm_idx = [[1 + D + j, 1 + D + K_arm + j] for j in range(K_arm)]
        elif feat_mode == "h_cov":
            F = 1 + D + K_arm + K_arm * tri_n + K_arm
            db = 2 + tri_n
            dz = 1 + D + db
            arm_idx = [
                [1 + D + j] + list(range(1 + D + K_arm + j * tri_n, 1 + D + K_arm + (j + 1) * tri_n)) + [1 + D + K_arm + K_arm * tri_n + j]
                for j in range(K_arm)
            ]
        else:
            raise ValueError(feat_mode)
        arm_idx_arr = np.array(arm_idx, dtype=int)  # (K_arm, db)

        # Allocate sufficient statistics depending on arch
        if arch in ("lin_joint", "lin_shared"):
            A_h = np.zeros((n, 1 + F, 1 + F))
            A_h[:, 1:, 1:] = np.eye(F)
            b_h = np.zeros((n, 1 + F))
            w_h = np.zeros((n, F))
        if arch == "lin_joint":
            X_land = np.broadcast_to(np.eye(1 + F), (n, K, 1 + F, 1 + F)).copy()
            Y_land = np.zeros((n, K, 1 + F, F))
            W_act = np.zeros((n, K, 1 + F))
        if arch in ("lin_shared", "bent_shared"):
            # Shared belief-landing law over all places and arms: picked in {0, 1}
            X_sh = np.broadcast_to(np.eye(dz), (n, 2, dz, dz)).copy()
            Y_sh = np.zeros((n, 2, dz, db))
            B_sh_diff = np.zeros((n, dz, db))  # B_sh(picked=1) - B_sh(picked=0)
        if arch in ("bent_q", "bent_shared"):
            # Exact SARSA-LSTD for q_a(s) = (rhat_a(s) - rho) + theta_a' [1, f(s)]
            P_q = K * (1 + F)
            A_q = np.zeros((n, 1 + P_q, 1 + P_q))
            A_q[:, 1:, 1:] = np.eye(P_q)
            b_q = np.zeros((n, 1 + P_q))
            theta_q = np.zeros((n, K, 1 + F))
            rho_q = np.zeros(n)
            if arch == "bent_shared":
                # One-pass projection of exact bent h(s') onto [1, f(s')]
                G_ff = np.zeros((n, 1 + F, 1 + F))
                G_ff[:, 1:, 1:] = np.eye(F)
                G_fr = np.zeros((n, 1 + F))
                G_f1 = np.zeros((n, 1 + F))
                G_fPhi = np.zeros((n, 1 + F, P_q))
                w_bent = np.zeros((n, F))

    def make_feat_and_b(x, k_safe, mx, C_a):
        u_vec = np.einsum("ni,nkij,nj->nk", x, C_a, x)
        if feat_mode == "h_no_u":
            f = np.concatenate([k_safe[:, None], x, mx], axis=1)
            b_a = mx[:, :, None]  # (n, K_arm, 1)
            z_a = np.concatenate([np.ones((n, K_arm, 1)), b_a], axis=2)
        elif feat_mode == "h_u":
            f = np.concatenate([k_safe[:, None], mx, u_vec], axis=1)
            b_a = np.stack([mx, u_vec], axis=2)
            z_a = np.concatenate([np.ones((n, K_arm, 1)), b_a], axis=2)
        elif feat_mode == "h_u_scram":
            u_sc = np.roll(u_vec, 1, axis=0)
            f = np.concatenate([k_safe[:, None], mx, u_sc], axis=1)
            b_a = np.stack([mx, u_sc], axis=2)
            z_a = np.concatenate([np.ones((n, K_arm, 1)), b_a], axis=2)
        elif feat_mode == "h_x_u":
            f = np.concatenate([k_safe[:, None], x, mx, u_vec], axis=1)
            b_a = np.stack([mx, u_vec], axis=2)
            z_a = np.concatenate([np.ones((n, K_arm, 1)), b_a], axis=2)
        elif feat_mode == "h_cov":
            c_tri = C_a[:, :, tri_i, tri_j]  # (n, K_arm, tri_n)
            f = np.concatenate([k_safe[:, None], x, mx, c_tri.reshape(n, K_arm * tri_n), u_vec], axis=1)
            b_a = np.concatenate([mx[:, :, None], c_tri, u_vec[:, :, None]], axis=2)  # (n, K_arm, db)
            x_rep = np.broadcast_to(x[:, None, :], (n, K_arm, D))
            z_a = np.concatenate([np.ones((n, K_arm, 1)), x_rep, b_a], axis=2)
        else:
            return None, None, None
        return f, b_a, z_a

    def choose_act(t, rhat_all, f_cur, z_cur, x_cur, k_cur, u_cur):
        if feat_mode == "oracle_th":
            true_all = np.concatenate([k_cur[:, None], np.einsum("nkd,nd->nk", TH_all[t], x_cur)], axis=1)
            return true_all.argmax(axis=1)
        if feat_mode == "pay_only":
            return rhat_all.argmax(axis=1)
        if feat_mode == "ucb_best":
            bonus = np.concatenate([np.zeros((n, 1)), beta_ucb * np.sqrt(np.maximum(u_cur, 0.0))], axis=1)
            return (rhat_all + bonus).argmax(axis=1)
        if feat_mode == "sm_best":
            lg = (rhat_all - rhat_all.max(axis=1, keepdims=True)) / max(temp_sm, 1e-6)
            pr = np.exp(lg)
            pr /= pr.sum(axis=1, keepdims=True)
            return np.minimum((pr.cumsum(axis=1) < U_rand[t, :, None]).sum(axis=1), K - 1)

        if t < 2:
            return rhat_all.argmax(axis=1)

        if arch == "lin_joint":
            one = np.concatenate([np.ones((n, 1)), f_cur], axis=1)
            dh = np.einsum("ni,nki->nk", one, W_act)
            return (rhat_all + dh).argmax(axis=1)
        elif arch == "lin_shared":
            # db_diff[n, ka, db] = z_cur[n, ka] @ B_sh_diff[n]
            db_diff = np.einsum("nkz,nzb->nkb", z_cur, B_sh_diff)
            w_b = w_h[:, arm_idx_arr]  # (n, K_arm, db)
            dh_arms = (db_diff * w_b).sum(axis=2)  # (n, K_arm)
            dh = np.concatenate([np.zeros((n, 1)), dh_arms], axis=1)
            return (rhat_all + dh).argmax(axis=1)
        elif arch == "bent_q":
            one = np.concatenate([np.ones((n, 1)), f_cur], axis=1)  # (n, 1+F)
            v_all = np.einsum("nki,ni->nk", theta_q, one)
            return (rhat_all + v_all).argmax(axis=1)
        elif arch == "bent_shared":
            db_diff = np.einsum("nkz,nzb->nkb", z_cur, B_sh_diff)
            w_b = w_bent[:, arm_idx_arr]  # (n, K_arm, db)
            dh_arms = (db_diff * w_b).sum(axis=2)
            dh = np.concatenate([np.zeros((n, 1)), dh_arms], axis=1)
            return (rhat_all + dh).argmax(axis=1)
        raise ValueError(arch)

    tot_pay = np.zeros(n)
    p500 = np.zeros(n)
    p2000 = np.zeros(n)
    try_sub = np.zeros(n)
    aniso_cnt = np.zeros((3, 2))

    x_cur = X_all[0]
    k_cur = SAFE_all[0]
    mx_cur = np.einsum("nkd,nd->nk", m_arm, x_cur)
    u_cur = np.einsum("ni,nkij,nj->nk", x_cur, C_arm, x_cur)
    f_cur, b_cur, z_cur = make_feat_and_b(x_cur, k_cur, mx_cur, C_arm) if not is_baseline else (None, None, None)

    rhat_cur_raw = np.concatenate([k_cur[:, None], mx_cur], axis=1)
    off0 = np.where(seen_safe, c0_safe, c0)
    rhat_cur = np.concatenate([(k_cur + off0)[:, None], mx_cur + c0[:, None]], axis=1)
    act_cur = choose_act(0, rhat_cur, f_cur, z_cur, x_cur, k_cur, u_cur)

    for t in range(T):
        act = act_cur
        if t >= T // 2:
            best_now = rhat_cur.max(axis=1)
            try_sub += (rhat_cur[N, act] < best_now - 1e-12)
            if D == 2 and K_arm == 1:
                m_e1 = x_cur[:, 0] > 0.9
                m_e2 = x_cur[:, 1] > 0.9
                m_pr = (~m_e1) & (~m_e2)
                for idx_d, msk in enumerate((m_e1, m_e2, m_pr)):
                    aniso_cnt[idx_d, 0] += msk.sum()
                    aniso_cnt[idx_d, 1] += (msk & (act == 1)).sum()

        true_arms = np.einsum("nkd,nd->nk", TH_all[t], x_cur)
        true_all = np.concatenate([k_cur[:, None], true_arms], axis=1)
        mu_pay = true_all[N, act]
        is_arm = act > 0
        obs_pay = mu_pay + is_arm * EPS_all[t] + pay_shift
        tot_pay += mu_pay
        if t + 1 == 500:
            p500 = tot_pay.copy()
        elif t + 1 == 2000:
            p2000 = tot_pay.copy()

        # Shift-equivariant offset tracker c0 (exact under obs_pay -> obs_pay + pay_shift)
        pred_no_c0 = np.where(is_arm, mx_cur[N, np.maximum(act - 1, 0)], k_cur)
        if t == 0:
            c0 = obs_pay - pred_no_c0
        else:
            c0 = np.where(~is_arm, obs_pay - k_cur, np.where(seen_safe, c0_safe, c0 + (obs_pay - pred_no_c0 - c0) / (t + 1)))
        c0_safe = np.where(~is_arm, obs_pay - k_cur, c0_safe)
        seen_safe |= (~is_arm)

        # 354 memory update
        d_cur = np.exp(psi[:, 0])
        s2_cur = np.exp(psi[:, 1])
        g_psi_sum = np.zeros((n, 2))
        C_psi_sum = np.zeros((n, 2, 2))
        y_arm_all = obs_pay - np.where(seen_safe, c0_safe, c0)

        for ka in range(K_arm):
            ch = act == (ka + 1)
            if np.any(ch):
                m_u, C_u, ud_u, us_u, dCd_u, dCs_u, gp, Cp = step_354_np(
                    m_arm[:, ka], C_arm[:, ka], u_d[:, ka], u_s[:, ka], dC_d[:, ka], dC_s[:, ka],
                    x_cur, y_arm_all, d_cur, s2_cur, r_zero=r_zero,
                )
                C_dr = C_arm[:, ka] + d_cur[:, None, None] * I_D[None]
                dCd_dr = dC_d[:, ka] + d_cur[:, None, None] * I_D[None]
                m_arm[:, ka] = np.where(ch[:, None], m_u, m_arm[:, ka])
                C_arm[:, ka] = np.where(ch[:, None, None], C_u, C_dr)
                u_d[:, ka] = np.where(ch[:, None], ud_u, u_d[:, ka])
                u_s[:, ka] = np.where(ch[:, None], us_u, u_s[:, ka])
                dC_d[:, ka] = np.where(ch[:, None, None], dCd_u, dCd_dr)
                dC_s[:, ka] = np.where(ch[:, None, None], dCs_u, dC_s[:, ka])
                if t >= 1:
                    g_psi_sum += np.where(ch[:, None], gp, 0.0)
                    C_psi_sum += np.where(ch[:, None, None], Cp, 0.0)
            else:
                C_arm[:, ka] += d_cur[:, None, None] * I_D[None]
                dC_d[:, ka] += d_cur[:, None, None] * I_D[None]

        if t >= 1 and np.any(is_arm):
            H_data += C_psi_sum
            dpsi = np.linalg.solve(I_2[None] + H_data, g_psi_sum[..., None])[..., 0]
            psi_new = np.clip(psi - dpsi, -30.0, 30.0)
            j_tr = np.exp(0.25 * ((psi_new[:, 0] - psi[:, 0]) - (psi_new[:, 1] - psi[:, 1])))
            H_data[:, 0, 0] *= j_tr * j_tr
            H_data[:, 0, 1] *= j_tr
            H_data[:, 1, 0] *= j_tr
            psi = psi_new

        if t + 1 < T:
            x_next = X_all[t + 1]
            k_next = SAFE_all[t + 1]
            mx_next = np.einsum("nkd,nd->nk", m_arm, x_next)
            u_next = np.einsum("ni,nkij,nj->nk", x_next, C_arm, x_next)
            rhat_next_raw = np.concatenate([k_next[:, None], mx_next], axis=1)
            off0_n = np.where(seen_safe, c0_safe, c0)
            rhat_next = np.concatenate([(k_next + off0_n)[:, None], mx_next + c0[:, None]], axis=1)

            if not is_baseline:
                f_next, b_next, z_next = make_feat_and_b(x_next, k_next, mx_next, C_arm)
                # Choose next act BEFORE SARSA update using current parameters (strictly causal!)
                act_next = choose_act(t + 1, rhat_next, f_next, z_next, x_next, k_next, u_next)

                one = np.concatenate([np.ones((n, 1)), f_cur], axis=1)
                one_n = np.concatenate([np.ones((n, 1)), f_next], axis=1)
                df = f_next - f_cur

                if arch in ("lin_joint", "lin_shared"):
                    A_h += one[:, :, None] * np.concatenate([np.ones((n, 1)), -df], axis=1)[:, None, :]
                    b_h += one * obs_pay[:, None]
                if arch == "lin_joint":
                    for ak in range(K):
                        mk = (act == ak).astype(float)
                        X_land[:, ak] += mk[:, None, None] * one[:, :, None] * one[:, None, :]
                        Y_land[:, ak] += mk[:, None, None] * one[:, :, None] * df[:, None, :]
                if arch in ("lin_shared", "bent_shared"):
                    # 355 shared belief-landing law: pool across all arms j=0..K_arm-1!
                    # Note: db_j = b_next[:, j] - b_cur[:, j] uses ONLY the belief change!
                    for ka in range(K_arm):
                        pk = (act == (ka + 1)).astype(int)  # 0 or 1
                        zk = z_cur[:, ka]                   # (n, dz)
                        dbk = b_next[:, ka] - b_cur[:, ka]  # (n, db)
                        zz = zk[:, :, None] * zk[:, None, :]
                        zy = zk[:, :, None] * dbk[:, None, :]
                        m1 = (pk == 1).astype(float)
                        m0 = 1.0 - m1
                        X_sh[:, 1] += m1[:, None, None] * zz
                        Y_sh[:, 1] += m1[:, None, None] * zy
                        X_sh[:, 0] += m0[:, None, None] * zz
                        Y_sh[:, 0] += m0[:, None, None] * zy
                if arch in ("bent_q", "bent_shared"):
                    # Exact SARSA-LSTD (pay-shift invariant at ALL t >= 0 including t = 0!):
                    # rho + Phi_t' theta - Phi_{t+1}' theta = obs_pay - rhat_raw_{a_t} + rhat_raw_{a_{t+1}}
                    # Under obs_pay -> obs_pay + c: rho -> rho + c, theta -> theta (bit-exact!).
                    Phi_t = np.zeros((n, P_q))
                    Phi_n = np.zeros((n, P_q))
                    for ak in range(K):
                        s0 = ak * (1 + F)
                        s1 = (ak + 1) * (1 + F)
                        Phi_t[:, s0:s1] = (act == ak)[:, None] * one
                        Phi_n[:, s0:s1] = (act_next == ak)[:, None] * one_n
                    tPhi = np.concatenate([np.ones((n, 1)), Phi_t], axis=1)
                    dPhi = Phi_t - Phi_n
                    rhs_q = obs_pay - rhat_cur_raw[N, act] + rhat_next_raw[N, act_next]
                    A_q += tPhi[:, :, None] * np.concatenate([np.ones((n, 1)), dPhi], axis=1)[:, None, :]
                    b_q += tPhi * rhs_q[:, None]
                    if arch == "bent_shared":
                        G_ff += one_n[:, :, None] * one_n[:, None, :]
                        G_fr += one_n * rhat_next_raw[N, act_next][:, None]
                        G_f1 += one_n
                        G_fPhi += one_n[:, :, None] * Phi_n[:, None, :]

                # Solve periodically (exact every step for t<150, then every 10 steps for speed)
                if t >= 1 and (t < 150 or t % 10 == 0):
                    if arch in ("lin_joint", "lin_shared"):
                        sol_h = np.linalg.solve(A_h, b_h[..., None])[..., 0]
                        w_h = sol_h[:, 1:]
                    if arch == "lin_joint":
                        B_all = np.linalg.solve(X_land, Y_land)
                        W_act = np.einsum("nkij,nj->nki", B_all, w_h)
                    if arch in ("lin_shared", "bent_shared"):
                        B_sh = np.linalg.solve(X_sh, Y_sh)  # (n, 2, dz, db)
                        B_sh_diff = B_sh[:, 1] - B_sh[:, 0]
                    if arch in ("bent_q", "bent_shared"):
                        sol_q = np.linalg.solve(A_q, b_q[..., None])[..., 0]
                        rho_q = sol_q[:, 0]
                        th_flat = sol_q[:, 1:]
                        theta_q = th_flat.reshape(n, K, 1 + F)
                        if arch == "bent_shared":
                            # Unregularized intercept in G_ff absorbs any constant shift, so w_bent = sol[:, 1:] is shift-invariant
                            rhs_b = G_fr + np.einsum("nij,nj->ni", G_fPhi, th_flat)
                            w_bent = np.linalg.solve(G_ff, rhs_b[..., None])[..., 0][:, 1:]

                f_cur, b_cur, z_cur = f_next, b_next, z_next
                act_cur = act_next
            else:
                act_cur = choose_act(t + 1, rhat_next, None, None, x_next, k_next, u_next)

            x_cur, k_cur, mx_cur, u_cur, rhat_cur, rhat_cur_raw = x_next, k_next, mx_next, u_next, rhat_next, rhat_next_raw

    w_out = None
    if not is_baseline:
        if arch in ("lin_joint", "lin_shared"):
            w_out = np.median(w_h, axis=0)
        elif arch == "bent_shared":
            w_out = np.median(w_bent, axis=0)
        elif arch == "bent_q":
            # Difference in u-weights between arm 1 and safe act
            w_out = np.median(theta_q[:, 1, 1:] - theta_q[:, 0, 1:], axis=0)
    return p500 / 500.0, p2000 / 2000.0, tot_pay / T, float((try_sub / (T - T // 2)).mean()), w_out, aniso_cnt


def eval_body(label, X, TH, SAFE, EPS, UR, r_zero=False, is_aniso=False):
    t0 = time.time()
    T, n, D = X.shape
    K_arm = TH.shape[2]
    print(f"\n=== [{label}] n={n}, T={T}, D={D}, K_arm={K_arm}, r_zero={r_zero} ===", flush=True)

    # Exact shift-invariance check on ALL 4 architectures
    for arch in ("lin_joint", "lin_shared", "bent_q", "bent_shared"):
        fm = "h_cov" if is_aniso else "h_u"
        outs = [run_whole_agent_v3(X[:400, :8], TH[:400, :8], SAFE[:400, :8], EPS[:400, :8], UR[:400, :8], fm, arch=arch, r_zero=r_zero, pay_shift=sh)[2] for sh in (-1.0, 0.0, 1.0)]
        diff = max(np.max(np.abs(outs[0] - outs[1])), np.max(np.abs(outs[2] - outs[1])))
        assert diff < 1e-11, f"NOT shift-invariant ({arch}): {diff}"
    print(f"  SHIFT +-1 CHECK (all 4 archs): max|Δpay| < 1e-11 OK", flush=True)

    # Baselines: pay_only, sm_best, ucb_best, oracle_th
    res = {}
    z0 = run_whole_agent_v3(X, TH, SAFE, EPS, UR, "pay_only", r_zero=r_zero)
    res["pay_only"] = z0
    best_sm = max(((run_whole_agent_v3(X, TH, SAFE, EPS, UR, "sm_best", r_zero=r_zero, temp_sm=tp), tp) for tp in (0.05, 0.1, 0.2, 0.4, 0.8)), key=lambda x: x[0][2].mean())
    best_ucb = max(((run_whole_agent_v3(X, TH, SAFE, EPS, UR, "ucb_best", r_zero=r_zero, beta_ucb=b), b) for b in (0.1, 0.3, 0.6, 1.0, 1.5, 2.5)), key=lambda x: x[0][2].mean())
    ora = run_whole_agent_v3(X, TH, SAFE, EPS, UR, "oracle_th", r_zero=r_zero)
    gap = (best_ucb[0][2] - z0[2]).mean()

    def show(tag, o, show_share=True):
        p5, p20, pT, tsub, wm, ac = o
        sh_s = ""
        if show_share and abs(gap) > 1e-4:
            d = pT - z0[2]
            sh_s = f" | gap={d.mean()/gap:+.2f}±{d.std()/np.sqrt(n)/gap:.2f}"
        elif show_share:
            d = pT - z0[2]
            sh_s = f" | Δ={d.mean():+.4f}±{d.std()/np.sqrt(n):.4f}"
        ex = ""
        if is_aniso and tag != "oracle_th":
            rates = ac[:, 1] / np.maximum(ac[:, 0], 1.0)
            ex += f" | try=({rates[0]:.2f},{rates[1]:.2f},{rates[2]:.2f})"
            if "h_cov" in tag and wm is not None:
                ex += f" wC={np.round(wm[4:8], 2)}"
        print(f"  {tag:20s}: 500={p5.mean():.4f} 2000={p20.mean():.4f} {T}={pT.mean():.4f}±{pT.std()/np.sqrt(n):.4f} sub={tsub:.2f}{sh_s}{ex}", flush=True)

    show("pay_only", z0, show_share=False)
    show(f"sm({best_sm[1]})", best_sm[0])
    show(f"ucb({best_ucb[1]})", best_ucb[0], show_share=False)
    show("oracle_th", ora, show_share=False)

    fmodes = ("h_no_u", "h_u", "h_cov", "h_u_scram") if is_aniso else ("h_no_u", "h_u", "h_u_scram")
    for arch in ("lin_joint", "lin_shared", "bent_q", "bent_shared"):
        for fm in fmodes:
            if arch == "lin_joint" and fm == "h_u_scram" and not is_aniso:
                continue  # already tested in v2; focus compute
            o = run_whole_agent_v3(X, TH, SAFE, EPS, UR, fm, arch=arch, r_zero=r_zero)
            show(f"{arch}:{fm}", o)
    print(f"  [done in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "spread":
        X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.5, k_lo=-0.2, k_hi=0.8)
        eval_body("SPREAD_LAND (rho_x=0.5, k[-0.2,0.8])", X, TH, SAFE, EPS, UR, r_zero=False)
    elif w == "narrow":
        X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.5, k_lo=0.2, k_hi=0.55)
        eval_body("NARROW_LAND (rho_x=0.5, k[0.2,0.55], r=2)", X, TH, SAFE, EPS, UR, r_zero=False)
    elif w == "narrow_r0":
        X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.5, k_lo=0.2, k_hi=0.55)
        eval_body("NARROW_LAND (rho_x=0.5, k[0.2,0.55], r=0)", X, TH, SAFE, EPS, UR, r_zero=True)
    elif w == "narrow_fresh":
        X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.0, k_lo=0.2, k_hi=0.55)
        eval_body("NARROW_FRESH (rho_x=0.0, k[0.2,0.55], r=2)", X, TH, SAFE, EPS, UR, r_zero=False)
    elif w == "aniso":
        X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=2, K_arm=1, d_true=0.015, sd=0.4, k_lo=0.0, k_hi=0.5, aniso=True)
        eval_body("ANISO_353_BREAK (80/5/15)", X, TH, SAFE, EPS, UR, r_zero=False, is_aniso=True)
    elif w == "nostart":
        X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.5, k_lo=0.5, k_hi=0.5)
        eval_body("NOSTART (k=0.5)", X, TH, SAFE, EPS, UR, r_zero=False)
