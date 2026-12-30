"""Whole agent v2 (a1ab0b3b): fixes h_u_scram (batch-rolled across lives instead of linear-invariant column swap)
and runs the full control suite on the real renewal-gap body (NARROW_k[0.2, 0.55], both rho_x=0.5 & 0.0, exact r=2 & compressed r=0),
plus SPREAD_k[-0.2, 0.8] (with fixed batch-rolled scram) and ANISO_353_BREAK (printing learnt weights on C_11 vs C_22).
~45s total, single-threaded NumPy, seed 1."""
import sys
import time
import numpy as np

from whole_agent_v1 import step_354_np, gen_body


def run_whole_agent_v2(X_all, TH_all, SAFE_all, EPS_all, U_rand, mode, r_zero=False, pay_shift=0.0, beta_ucb=0.0, temp_sm=0.0):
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
    F_map = {
        "pay_only": 0, "oracle_th": 0, "ucb_best": 0, "sm_best": 0,
        "h_no_u": 1 + D + K_arm,
        "h_u": 1 + 2 * K_arm,
        "h_u_scram": 1 + 2 * K_arm,
        "h_x_u": 1 + D + 2 * K_arm,
        "h_xu": 1 + D + 3 * K_arm,
        "h_cov": 1 + D + K_arm + K_arm * tri_n + K_arm,
    }
    F = F_map[mode]
    use_h = F > 0
    if use_h:
        A_h = np.zeros((n, 1 + F, 1 + F))
        A_h[:, 1:, 1:] = np.eye(F)
        b_h = np.zeros((n, 1 + F))
        X_land = np.broadcast_to(np.eye(1 + F), (n, K, 1 + F, 1 + F)).copy()
        Y_land = np.zeros((n, K, 1 + F, F))
        W_act = np.zeros((n, K, 1 + F))
        w_h = np.zeros((n, F))

    def make_feat(x, k_safe, mx, C_a):
        u_vec = np.einsum("ni,nkij,nj->nk", x, C_a, x)
        if mode == "h_no_u":
            return np.concatenate([k_safe[:, None], x, mx], axis=1)
        if mode == "h_u":
            return np.concatenate([k_safe[:, None], mx, u_vec], axis=1)
        if mode == "h_u_scram":
            # Batch-rolled u from ANOTHER life (exact same distribution/scale, zero info about this life's arms!)
            u_sc = np.roll(u_vec, 1, axis=0)
            return np.concatenate([k_safe[:, None], mx, u_sc], axis=1)
        if mode == "h_x_u":
            return np.concatenate([k_safe[:, None], x, mx, u_vec], axis=1)
        if mode == "h_xu":
            tr_vec = np.trace(C_a, axis1=2, axis2=3)
            return np.concatenate([k_safe[:, None], x, mx, u_vec, tr_vec], axis=1)
        if mode == "h_cov":
            c_tri = C_a[:, :, tri_i, tri_j].reshape(n, K_arm * tri_n)
            return np.concatenate([k_safe[:, None], x, mx, c_tri, u_vec], axis=1)
        return None

    tot_pay = np.zeros(n)
    p500 = np.zeros(n)
    p2000 = np.zeros(n)
    try_sub = np.zeros(n)
    aniso_cnt = np.zeros((3, 2))

    x_cur = X_all[0]
    k_cur = SAFE_all[0]
    mx_cur = np.einsum("nkd,nd->nk", m_arm, x_cur)
    u_cur = np.einsum("ni,nkij,nj->nk", x_cur, C_arm, x_cur)
    f_cur = make_feat(x_cur, k_cur, mx_cur, C_arm) if use_h else None

    for t in range(T):
        off0 = np.where(seen_safe, c0_safe, c0)
        rhat_all = np.concatenate([(k_cur + off0)[:, None], mx_cur + c0[:, None]], axis=1)

        if mode == "oracle_th":
            true_all = np.concatenate([k_cur[:, None], np.einsum("nkd,nd->nk", TH_all[t], x_cur)], axis=1)
            act = true_all.argmax(axis=1)
        elif mode == "pay_only":
            act = rhat_all.argmax(axis=1)
        elif mode == "ucb_best":
            bonus = np.concatenate([np.zeros((n, 1)), beta_ucb * np.sqrt(np.maximum(u_cur, 0.0))], axis=1)
            act = (rhat_all + bonus).argmax(axis=1)
        elif mode == "sm_best":
            lg = (rhat_all - rhat_all.max(axis=1, keepdims=True)) / max(temp_sm, 1e-6)
            pr = np.exp(lg)
            pr /= pr.sum(axis=1, keepdims=True)
            act = np.minimum((pr.cumsum(axis=1) < U_rand[t, :, None]).sum(axis=1), K - 1)
        else:
            one = np.concatenate([np.ones((n, 1)), f_cur], axis=1)
            dh = np.einsum("ni,nki->nk", one, W_act) if t >= 2 else np.zeros((n, K))
            act = (rhat_all + dh).argmax(axis=1)

        if t >= T // 2:
            best_now = rhat_all.max(axis=1)
            try_sub += (rhat_all[N, act] < best_now - 1e-12)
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

        pred_no_c0 = np.where(is_arm, mx_cur[N, np.maximum(act - 1, 0)], k_cur)
        if t == 0:
            c0 = obs_pay - pred_no_c0
        else:
            c0 = np.where(~is_arm, obs_pay - k_cur, np.where(seen_safe, c0_safe, c0 + (obs_pay - pred_no_c0 - c0) / (t + 1)))
        c0_safe = np.where(~is_arm, obs_pay - k_cur, c0_safe)
        seen_safe |= (~is_arm)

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
            if use_h:
                f_next = make_feat(x_next, k_next, mx_next, C_arm)
                one = np.concatenate([np.ones((n, 1)), f_cur], axis=1)
                df = f_next - f_cur
                A_h += one[:, :, None] * np.concatenate([np.ones((n, 1)), -df], axis=1)[:, None, :]
                b_h += one * obs_pay[:, None]
                for ak in range(K):
                    mk = (act == ak).astype(float)
                    X_land[:, ak] += mk[:, None, None] * one[:, :, None] * one[:, None, :]
                    Y_land[:, ak] += mk[:, None, None] * one[:, :, None] * df[:, None, :]
                if t >= 1 and (t < 150 or t % 10 == 0):
                    sol_h = np.linalg.solve(A_h, b_h[..., None])[..., 0]
                    w_h = sol_h[:, 1:]
                    B_all = np.linalg.solve(X_land, Y_land)
                    W_act = np.einsum("nkij,nj->nki", B_all, w_h)
                f_cur = f_next
            x_cur, k_cur, mx_cur, u_cur = x_next, k_next, mx_next, u_next

    d_med = float(np.median(np.exp(psi[:, 0])))
    s2_med = float(np.median(np.exp(psi[:, 1])))
    w_med = np.median(w_h, axis=0) if use_h else None
    return p500 / 500.0, p2000 / 2000.0, tot_pay / T, float((try_sub / (T - T // 2)).mean()), d_med, s2_med, w_med, aniso_cnt


def eval_suite(label, X, TH, SAFE, EPS, UR, modes, r_zero=False, check_shift=False):
    t0 = time.time()
    T, n, D = X.shape
    K_arm = TH.shape[2]
    print(f"\n=== [{label}] n={n}, T={T}, D={D}, K_arm={K_arm}, r_zero={r_zero} ===", flush=True)
    if check_shift:
        outs = [run_whole_agent_v2(X[:500, :10], TH[:500, :10], SAFE[:500, :10], EPS[:500, :10], UR[:500, :10], "h_u", r_zero=r_zero, pay_shift=sh)[2] for sh in (-1.0, 0.0, 1.0)]
        diff = max(np.max(np.abs(outs[0] - outs[1])), np.max(np.abs(outs[2] - outs[1])))
        print(f"  SHIFT-INVARIANCE CHECK (c in {{-1,0,+1}} on h_u): max|Δpay| = {diff:.2e}", flush=True)
        assert diff < 1e-11, f"NOT shift-invariant: diff={diff}"

    res = {}
    for md in modes:
        if md == "ucb_best":
            best = None
            for b in (0.1, 0.3, 0.6, 1.0, 1.5, 2.5):
                o = run_whole_agent_v2(X, TH, SAFE, EPS, UR, "ucb_best", r_zero=r_zero, beta_ucb=b)
                if best is None or o[2].mean() > best[0][2].mean():
                    best = (o, b)
            res[md], tag = best[0], f"ucb({best[1]})"
        elif md == "sm_best":
            best = None
            for tp in (0.05, 0.1, 0.2, 0.4, 0.8):
                o = run_whole_agent_v2(X, TH, SAFE, EPS, UR, "sm_best", r_zero=r_zero, temp_sm=tp)
                if best is None or o[2].mean() > best[0][2].mean():
                    best = (o, tp)
            res[md], tag = best[0], f"sm({best[1]})"
        else:
            res[md], tag = run_whole_agent_v2(X, TH, SAFE, EPS, UR, md, r_zero=r_zero), md

        p5, p20, pT, tsub, dm, sm, wm, ac = res[md]
        extra = ""
        if md == "h_cov" and D == 2 and K_arm == 1 and wm is not None:
            # feat = [k, x0, x1, mx, C11, C12, C22, u]
            extra = f" | w(C11,C12,C22,u)={np.round(wm[4:8], 2)}"
        elif md in ("h_u", "h_u_scram", "h_x_u", "h_xu") and wm is not None:
            extra = f" | w_u={np.round(wm[-K_arm:], 2)}"
        if D == 2 and K_arm == 1 and md != "oracle_th":
            rates = ac[:, 1] / np.maximum(ac[:, 0], 1.0)
            extra += f" | try(e1,e2,pr)=({rates[0]:.2f},{rates[1]:.2f},{rates[2]:.2f})"
        print(
            f"  {tag:11s}: 500={p5.mean():.4f} 2000={p20.mean():.4f} {T}={pT.mean():.4f}±{pT.std()/np.sqrt(n):.4f} "
            f"| sub={tsub:.2f} d={dm:.2g} s2={sm:.2g}{extra}",
            flush=True,
        )

    if "pay_only" in res and "ucb_best" in res:
        z0, zu = res["pay_only"][2], res["ucb_best"][2]
        gap = (zu - z0).mean()
        if abs(gap) > 1e-6:
            shares = [
                f"{md}:{(res[md][2]-z0).mean()/gap:+.2f}±{(res[md][2]-z0).std()/np.sqrt(n)/gap:.2f}"
                for md in modes if md not in ("pay_only", "ucb_best", "oracle_th")
            ]
            print(f"  -> Share of (ucb_best - pay_only = {gap:+.4f}): " + "  ".join(shares) + f" [{time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "narrow":
        X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.5, k_lo=0.2, k_hi=0.55)
        eval_suite("NARROW_LAND (rho_x=0.5, k[0.2,0.55], exact r=2)", X, TH, SAFE, EPS, UR,
                   modes=("pay_only", "h_no_u", "h_u", "h_xu", "h_cov", "h_u_scram", "sm_best", "ucb_best", "oracle_th"),
                   r_zero=False, check_shift=True)
        eval_suite("NARROW_LAND (rho_x=0.5, k[0.2,0.55], compressed r=0)", X, TH, SAFE, EPS, UR,
                   modes=("pay_only", "h_u", "h_u_scram", "ucb_best"), r_zero=True)
    elif w == "narrow_fresh":
        X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.0, k_lo=0.2, k_hi=0.55)
        eval_suite("NARROW_FRESH (rho_x=0.0, k[0.2,0.55], exact r=2)", X, TH, SAFE, EPS, UR,
                   modes=("pay_only", "h_no_u", "h_u", "h_xu", "h_u_scram", "sm_best", "ucb_best", "oracle_th"),
                   r_zero=False)
    elif w == "aniso_scram":
        X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=2, K_arm=1, d_true=0.015, sd=0.4, k_lo=0.0, k_hi=0.5, aniso=True)
        eval_suite("ANISO_353_BREAK (v2 batch-rolled scram)", X, TH, SAFE, EPS, UR,
                   modes=("pay_only", "h_no_u", "h_u", "h_x_u", "h_cov", "h_u_scram", "sm_best", "ucb_best", "oracle_th"),
                   r_zero=False, check_shift=True)
        # Also test SPREAD with fixed batch-rolled scram
        Xs, THs, SAFEs, EPSs, URs = gen_body(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.5, k_lo=-0.2, k_hi=0.8)
        eval_suite("SPREAD_LAND (v2 batch-rolled scram)", Xs, THs, SAFEs, EPSs, URs,
                   modes=("pay_only", "h_no_u", "h_u", "h_u_scram", "sm_best", "ucb_best"), r_zero=False)
