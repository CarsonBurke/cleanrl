"""Item 3 (10513ec5): Clock-broken shuffle control for whole_agent_v3.py.
Replaces the cross-life roll (h_u_scram, which preserved the +d idle time trend and woke 54/100 lives)
by a time-and-life permuted u (h_u_clk_break: random time permutation per life of another life's u,
matching the exact marginal distribution of u while breaking the +d idle clock!).
Tests NARROW_LAND (r=2 and r=0), NARROW_FRESH (r=2), and ANISO (353 break).
Single-threaded NumPy, seed 1."""
import time
import numpy as np

from whole_agent_v1 import gen_body
from whole_agent_v3 import run_whole_agent_v3


def run_with_u_override(X, TH, SAFE, EPS, UR, u_source, arch="lin_shared", r_zero=False):
    """Run lin_shared / bent_shared on NARROW/ANISO using a fixed external u_source(t, n, K_arm)
    (e.g. time-permuted real u from another life, breaking the +d idle clock!)."""
    T, n, D = X.shape
    K_arm = TH.shape[2]
    K = 1 + K_arm
    N = np.arange(n)
    I_D = np.eye(D)
    I_2 = np.eye(2)
    from whole_agent_v1 import step_354_np

    m_arm = np.zeros((n, K_arm, D))
    C_arm = np.broadcast_to(I_D, (n, K_arm, D, D)).copy()
    u_d = np.zeros((n, K_arm, D)); u_s = np.zeros((n, K_arm, D))
    dC_d = np.zeros((n, K_arm, D, D)); dC_s = np.zeros((n, K_arm, D, D))
    psi = np.zeros((n, 2)); H_data = np.zeros((n, 2, 2))
    c0 = np.zeros(n); c0_safe = np.zeros(n); seen_safe = np.zeros(n, dtype=bool)

    F = 1 + 2 * K_arm
    db, dz = 2, 3
    arm_idx_arr = np.array([[1 + j, 1 + K_arm + j] for j in range(K_arm)], dtype=int)
    A_h = np.zeros((n, 1 + F, 1 + F)); A_h[:, 1:, 1:] = np.eye(F)
    b_h = np.zeros((n, 1 + F)); w_h = np.zeros((n, F))
    X_sh = np.broadcast_to(np.eye(dz), (n, 2, dz, dz)).copy()
    Y_sh = np.zeros((n, 2, dz, db)); B_sh_diff = np.zeros((n, dz, db))

    def mk(t_idx, k_safe, mx):
        uv = u_source[t_idx]
        f = np.concatenate([k_safe[:, None], mx, uv], axis=1)
        b_a = np.stack([mx, uv], axis=2)
        z_a = np.concatenate([np.ones((n, K_arm, 1)), b_a], axis=2)
        return f, b_a, z_a

    tot_pay = np.zeros(n); try_sub = np.zeros(n); ever_arm = np.zeros(n, dtype=bool)
    x_cur = X[0]; k_cur = SAFE[0]
    mx_cur = np.einsum("nkd,nd->nk", m_arm, x_cur)
    f_cur, b_cur, z_cur = mk(0, k_cur, mx_cur)
    rhat_cur = np.concatenate([k_cur[:, None], mx_cur], axis=1)
    act_cur = rhat_cur.argmax(axis=1)

    for t in range(T):
        act = act_cur
        ever_arm |= (act > 0)
        if t >= T // 2:
            try_sub += (rhat_cur[N, act] < rhat_cur.max(axis=1) - 1e-12)
        true_all = np.concatenate([k_cur[:, None], np.einsum("nkd,nd->nk", TH[t], x_cur)], axis=1)
        mu_pay = true_all[N, act]
        is_arm = act > 0
        obs_pay = mu_pay + is_arm * EPS[t]
        tot_pay += mu_pay

        pred_no_c0 = np.where(is_arm, mx_cur[N, np.maximum(act - 1, 0)], k_cur)
        c0 = (obs_pay - pred_no_c0) if t == 0 else np.where(~is_arm, obs_pay - k_cur, np.where(seen_safe, c0_safe, c0 + (obs_pay - pred_no_c0 - c0) / (t + 1)))
        c0_safe = np.where(~is_arm, obs_pay - k_cur, c0_safe)
        seen_safe |= (~is_arm)

        d_cur = np.exp(psi[:, 0]); s2_cur = np.exp(psi[:, 1])
        g_psi_sum = np.zeros((n, 2)); C_psi_sum = np.zeros((n, 2, 2))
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
            H_data[:, 0, 0] *= j_tr * j_tr; H_data[:, 0, 1] *= j_tr; H_data[:, 1, 0] *= j_tr
            psi = psi_new

        if t + 1 < T:
            x_next = X[t + 1]; k_next = SAFE[t + 1]
            mx_next = np.einsum("nkd,nd->nk", m_arm, x_next)
            off0_n = np.where(seen_safe, c0_safe, c0)
            rhat_next = np.concatenate([(k_next + off0_n)[:, None], mx_next + c0[:, None]], axis=1)
            f_next, b_next, z_next = mk(t + 1, k_next, mx_next)
            if t + 1 < 2:
                act_next = rhat_next.argmax(axis=1)
            else:
                db_diff = np.einsum("nkz,nzb->nkb", z_next, B_sh_diff)
                w_b = w_h[:, arm_idx_arr]
                dh = np.concatenate([np.zeros((n, 1)), (db_diff * w_b).sum(axis=2)], axis=1)
                act_next = (rhat_next + dh).argmax(axis=1)
            one = np.concatenate([np.ones((n, 1)), f_cur], axis=1)
            df = f_next - f_cur
            A_h += one[:, :, None] * np.concatenate([np.ones((n, 1)), -df], axis=1)[:, None, :]
            b_h += one * obs_pay[:, None]
            for ka in range(K_arm):
                pk = (act == (ka + 1)).astype(float)
                zk = z_cur[:, ka]; dbk = b_next[:, ka] - b_cur[:, ka]
                zz = zk[:, :, None] * zk[:, None, :]; zy = zk[:, :, None] * dbk[:, None, :]
                X_sh[:, 1] += pk[:, None, None] * zz; Y_sh[:, 1] += pk[:, None, None] * zy
                X_sh[:, 0] += (1 - pk)[:, None, None] * zz; Y_sh[:, 0] += (1 - pk)[:, None, None] * zy
            if t >= 1 and (t < 150 or t % 10 == 0):
                w_h = np.linalg.solve(A_h, b_h[..., None])[..., 0][:, 1:]
                B_sh = np.linalg.solve(X_sh, Y_sh)
                B_sh_diff = B_sh[:, 1] - B_sh[:, 0]
            f_cur, b_cur, z_cur, act_cur = f_next, b_next, z_next, act_next
            x_cur, k_cur, mx_cur, rhat_cur = x_next, k_next, mx_next, rhat_next

    return tot_pay / T, float((try_sub / (T - T // 2)).mean()), int(ever_arm.sum())


def record_real_u(X, TH, SAFE, EPS, UR, r_zero=False):
    """Record the exact u(t, n, K_arm) trajectory of lin_shared:h_u so we can time-permute it."""
    # Even simpler: record u trajectory from a quick pass with identical RNG; return (T, n, K_arm)
    from whole_agent_v1 import step_354_np
    T, n, D = X.shape; K_arm = TH.shape[2]; N = np.arange(n); I_D = np.eye(D); I_2 = np.eye(2)
    m_arm = np.zeros((n, K_arm, D)); C_arm = np.broadcast_to(I_D, (n, K_arm, D, D)).copy()
    u_d = np.zeros((n, K_arm, D)); u_s = np.zeros((n, K_arm, D))
    dC_d = np.zeros((n, K_arm, D, D)); dC_s = np.zeros((n, K_arm, D, D))
    psi = np.zeros((n, 2)); H_data = np.zeros((n, 2, 2))
    c0 = np.zeros(n); c0_safe = np.zeros(n); seen_safe = np.zeros(n, dtype=bool)
    F = 1 + 2 * K_arm; db, dz = 2, 3
    arm_idx_arr = np.array([[1 + j, 1 + K_arm + j] for j in range(K_arm)], dtype=int)
    A_h = np.zeros((n, 1 + F, 1 + F)); A_h[:, 1:, 1:] = np.eye(F); b_h = np.zeros((n, 1 + F)); w_h = np.zeros((n, F))
    X_sh = np.broadcast_to(np.eye(dz), (n, 2, dz, dz)).copy(); Y_sh = np.zeros((n, 2, dz, db)); B_sh_diff = np.zeros((n, dz, db))
    U_rec = np.empty((T, n, K_arm))
    x_cur = X[0]; k_cur = SAFE[0]; mx_cur = np.einsum("nkd,nd->nk", m_arm, x_cur)
    u_cur = np.einsum("ni,nkij,nj->nk", x_cur, C_arm, x_cur); U_rec[0] = u_cur
    f_cur = np.concatenate([k_cur[:, None], mx_cur, u_cur], 1); b_cur = np.stack([mx_cur, u_cur], 2); z_cur = np.concatenate([np.ones((n, K_arm, 1)), b_cur], 2)
    act_cur = np.concatenate([k_cur[:, None], mx_cur], 1).argmax(1)
    for t in range(T):
        act = act_cur
        true_all = np.concatenate([k_cur[:, None], np.einsum("nkd,nd->nk", TH[t], x_cur)], 1)
        is_arm = act > 0; obs_pay = true_all[N, act] + is_arm * EPS[t]
        pred_no_c0 = np.where(is_arm, mx_cur[N, np.maximum(act - 1, 0)], k_cur)
        c0 = (obs_pay - pred_no_c0) if t == 0 else np.where(~is_arm, obs_pay - k_cur, np.where(seen_safe, c0_safe, c0 + (obs_pay - pred_no_c0 - c0) / (t + 1)))
        c0_safe = np.where(~is_arm, obs_pay - k_cur, c0_safe); seen_safe |= (~is_arm)
        d_cur = np.exp(psi[:, 0]); s2_cur = np.exp(psi[:, 1])
        g_psi_sum = np.zeros((n, 2)); C_psi_sum = np.zeros((n, 2, 2)); y_arm_all = obs_pay - np.where(seen_safe, c0_safe, c0)
        for ka in range(K_arm):
            ch = act == (ka + 1)
            if np.any(ch):
                m_u, C_u, ud_u, us_u, dCd_u, dCs_u, gp, Cp = step_354_np(
                    m_arm[:, ka], C_arm[:, ka], u_d[:, ka], u_s[:, ka], dC_d[:, ka], dC_s[:, ka],
                    x_cur, y_arm_all, d_cur, s2_cur, r_zero=r_zero,
                )
                m_arm[:, ka] = np.where(ch[:, None], m_u, m_arm[:, ka])
                C_arm[:, ka] = np.where(ch[:, None, None], C_u, C_arm[:, ka] + d_cur[:, None, None] * I_D[None])
                u_d[:, ka] = np.where(ch[:, None], ud_u, u_d[:, ka]); u_s[:, ka] = np.where(ch[:, None], us_u, u_s[:, ka])
                dC_d[:, ka] = np.where(ch[:, None, None], dCd_u, dC_d[:, ka] + d_cur[:, None, None] * I_D[None])
                dC_s[:, ka] = np.where(ch[:, None, None], dCs_u, dC_s[:, ka])
                if t >= 1:
                    g_psi_sum += np.where(ch[:, None], gp, 0.0); C_psi_sum += np.where(ch[:, None, None], Cp, 0.0)
            else:
                C_arm[:, ka] += d_cur[:, None, None] * I_D[None]; dC_d[:, ka] += d_cur[:, None, None] * I_D[None]
        if t >= 1 and np.any(is_arm):
            H_data += C_psi_sum; dpsi = np.linalg.solve(I_2[None] + H_data, g_psi_sum[..., None])[..., 0]
            psi_new = np.clip(psi - dpsi, -30.0, 30.0)
            j_tr = np.exp(0.25 * ((psi_new[:, 0] - psi[:, 0]) - (psi_new[:, 1] - psi[:, 1])))
            H_data[:, 0, 0] *= j_tr * j_tr; H_data[:, 0, 1] *= j_tr; H_data[:, 1, 0] *= j_tr; psi = psi_new
        if t + 1 < T:
            x_next = X[t + 1]; k_next = SAFE[t + 1]; mx_next = np.einsum("nkd,nd->nk", m_arm, x_next)
            u_next = np.einsum("ni,nkij,nj->nk", x_next, C_arm, x_next); U_rec[t + 1] = u_next
            off0_n = np.where(seen_safe, c0_safe, c0)
            rhat_next = np.concatenate([(k_next + off0_n)[:, None], mx_next + c0[:, None]], 1)
            f_next = np.concatenate([k_next[:, None], mx_next, u_next], 1); b_next = np.stack([mx_next, u_next], 2); z_next = np.concatenate([np.ones((n, K_arm, 1)), b_next], 2)
            if t + 1 < 2: act_next = rhat_next.argmax(1)
            else:
                db_diff = np.einsum("nkz,nzb->nkb", z_next, B_sh_diff)
                act_next = (rhat_next + np.concatenate([np.zeros((n, 1)), (db_diff * w_h[:, arm_idx_arr]).sum(2)], 1)).argmax(1)
            one = np.concatenate([np.ones((n, 1)), f_cur], 1); df = f_next - f_cur
            A_h += one[:, :, None] * np.concatenate([np.ones((n, 1)), -df], 1)[:, None, :]; b_h += one * obs_pay[:, None]
            for ka in range(K_arm):
                pk = (act == (ka + 1)).astype(float); zk = z_cur[:, ka]; dbk = b_next[:, ka] - b_cur[:, ka]
                zz = zk[:, :, None] * zk[:, None, :]; zy = zk[:, :, None] * dbk[:, None, :]
                X_sh[:, 1] += pk[:, None, None] * zz; Y_sh[:, 1] += pk[:, None, None] * zy
                X_sh[:, 0] += (1 - pk)[:, None, None] * zz; Y_sh[:, 0] += (1 - pk)[:, None, None] * zy
            if t >= 1 and (t < 150 or t % 10 == 0):
                w_h = np.linalg.solve(A_h, b_h[..., None])[..., 0][:, 1:]
                B_sh = np.linalg.solve(X_sh, Y_sh); B_sh_diff = B_sh[:, 1] - B_sh[:, 0]
            f_cur, b_cur, z_cur, act_cur, x_cur, k_cur, mx_cur = f_next, b_next, z_next, act_next, x_next, k_next, mx_next
    return U_rec


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(1)
    specs = [
        ("NARROW_LAND r=2",  dict(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.5, k_lo=0.2, k_hi=0.55), False),
        ("NARROW_LAND r=0",  dict(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.5, k_lo=0.2, k_hi=0.55), True),
        ("NARROW_FRESH r=2", dict(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.0, k_lo=0.2, k_hi=0.55), False),
        ("ANISO 80/5/15",    dict(n=100, T=5000, D=2, K_arm=1, d_true=0.015, sd=0.4, k_lo=0.0, k_hi=0.5, aniso=True), False),
    ]
    for name, gkw, rz in specs:
        X, TH, SAFE, EPS, UR = gen_body(**gkw)
        z0 = run_whole_agent_v3(X, TH, SAFE, EPS, UR, "pay_only", r_zero=rz)[2].mean()
        hu = run_whole_agent_v3(X, TH, SAFE, EPS, UR, "h_u", arch="lin_shared", r_zero=rz)
        sc_old = run_whole_agent_v3(X, TH, SAFE, EPS, UR, "h_u_scram", arch="lin_shared", r_zero=rz)
        U_real = record_real_u(X, TH, SAFE, EPS, UR, r_zero=rz)
        # Clock-broken shuffle: roll across lives AND independently shuffle time indices per life!
        U_roll = np.roll(U_real, 1, axis=1)
        U_clk = np.empty_like(U_roll)
        for li in range(U_roll.shape[1]):
            U_clk[:, li] = U_roll[rng.permutation(U_roll.shape[0]), li]
        p_clk, sub_clk, aw_clk = run_with_u_override(X, TH, SAFE, EPS, UR, U_clk, r_zero=rz)
        print(
            f"{name:18s} | pay_only={z0:.4f} | h_u={hu[2].mean():.4f} (sub={hu[3]:.2f}) "
            f"| old_scram={sc_old[2].mean():.4f} (sub={sc_old[3]:.2f}) "
            f"| clk_broken={p_clk.mean():.4f}±{p_clk.std()/10:.4f} (Δ={p_clk.mean()-z0:+.4f}, sub={sub_clk:.2f}, awake={aw_clk}/100)",
            flush=True,
        )
    print(f"[done in {time.time()-t0:.1f}s]", flush=True)
