"""Whole agent (a1ab0b3b): joins 354's memory rule (learnt d and s^2 from forecast score, NO floor/window/rate)
with 352/353's state = (place, belief) average-pay worth h and belief-landing facts learnt from lived rows.
No bonus, no added luck, no discount/reach, no worked-out VOI, no drawn worlds.
Fast vectorized NumPy implementation (~20-40s per job, single-threaded maths):
  - For full-rank r=D-1 (exact A=aI+B'B with K_drop=1): exact Sherman-Morrison covariance C and exact tangents (u_d, u_s, dC_d, dC_s) with zero eigh!
  - Also supports compressed r=0 (scalar certainty A=aI) to verify behavior under compression.
Exact pay-shift invariance (c in {-1, 0, +1}) verified to < 1e-11.

Bodies (CLI arg: main_land | main_fresh | nostart | aniso):
  main_land  : K=3 acts (act 0 = varied safe pay k_t ~ U[-0.2, 0.8]; acts 1,2 = OU-drifting linear arms in R^3,
               d_true=0.015, sd=0.5), persistent contexts (rho_x=0.5), both exact (r=2) and compressed (r=0).
  main_fresh : same body with fresh i.i.d. contexts (rho_x=0.0).
  nostart    : Variety sweep on main_land: k_t == 0.5 (constant, no-start), narrow [0.2, 0.55], spread [-0.2, 0.8].
  aniso      : 353's break where one scalar variance u = x'A^-1 x fails: D=2, act 0 = safe k_t ~ U[0, 0.5],
               act 1 = OU-drifting linear arm (d=0.015, sd=0.4); x = e1 (80%), e2 (5%), (e1+e2)/sqrt(2) (15%)."""
import sys
import time
import numpy as np


def step_354_np(m, C, u_d, u_s, dC_d, dC_s, x, y, d, s2, r_zero=False):
    """Exact causal 354 step on batched (n, D) vectors in NumPy.
    When r_zero=False (exact r=D-1 full covariance C=A^-1): exact Sherman-Morrison + exact tangent (0 dropped rotation!).
    When r_zero=True (compressed r=0 scalar certainty A=aI, C=(1/a)I): exact harmonic drop + exact tangent."""
    n, D = x.shape
    e = y - (x * m).sum(1)  # (n,)
    Cx = np.einsum("nij,nj->ni", C, x)
    xCx = (x * Cx).sum(1)
    S = s2 + xCx            # predictive variance (n,)
    invS = 1.0 / S
    invS_e = e * invS
    z2 = e * invS_e

    # dS_d, dS_s and score gradient/curvature from L_t = 0.5*(e^2/S + log S)
    dCx_d = np.einsum("nij,nj->ni", dC_d, x)
    dCx_s = np.einsum("nij,nj->ni", dC_s, x)
    dS_d = (x * dCx_d).sum(1)
    dS_s = s2 + (x * dCx_s).sum(1)

    ju_d = (x * u_d).sum(1)
    ju_s = (x * u_s).sum(1)
    g_d = -invS_e * ju_d + 0.5 * (1.0 - z2) * (dS_d * invS)
    g_s = -invS_e * ju_s + 0.5 * (1.0 - z2) * (dS_s * invS)
    g_psi = np.stack([g_d, g_s], axis=1)

    ju = np.stack([ju_d, ju_s], axis=1)
    dS_n = np.stack([dS_d * invS, dS_s * invS], axis=1)
    F_t = (ju[:, :, None] * ju[:, None, :]) * invS[:, None, None] + 0.5 * (dS_n[:, :, None] * dS_n[:, None, :])
    C_psi = (0.5 * (1.0 + z2))[:, None, None] * F_t

    # Exact mean update & exact mean tangents:
    # m_new = m + (Cx / S) * e
    # dm/dpsi = u - (Cx/S)*(x.u) + (dCx/S)*e - (dS/S^2)*Cx*e
    K_gain = Cx * invS[:, None]
    m_new = m + K_gain * e[:, None]
    u_d_new = u_d - K_gain * ju_d[:, None] + (dCx_d * invS[:, None] - Cx * (dS_d * invS * invS)[:, None]) * e[:, None]
    u_s_new = u_s - K_gain * ju_s[:, None] + (dCx_s * invS[:, None] - Cx * (dS_s * invS * invS)[:, None]) * e[:, None]

    # Exact covariance update + drift d I
    # C_post = C - (Cx)(Cx)' / S
    # dC_post = dC - (dCx Cx' + Cx dCx') / S + (dS/S^2) Cx Cx'
    I_D = np.eye(D)
    if not r_zero:
        C_post = C - (Cx[:, :, None] * Cx[:, None, :]) * invS[:, None, None]
        dC_d_post = (
            dC_d
            - (dCx_d[:, :, None] * Cx[:, None, :] + Cx[:, :, None] * dCx_d[:, None, :]) * invS[:, None, None]
            + (Cx[:, :, None] * Cx[:, None, :]) * (dS_d * invS * invS)[:, None, None]
        )
        dC_s_post = (
            dC_s
            - (dCx_s[:, :, None] * Cx[:, None, :] + Cx[:, :, None] * dCx_s[:, None, :]) * invS[:, None, None]
            + (Cx[:, :, None] * Cx[:, None, :]) * (dS_s * invS * invS)[:, None, None]
        )
        C_new = C_post + d[:, None, None] * I_D[None]
        dC_d_new = dC_d_post + d[:, None, None] * I_D[None]
        dC_s_new = dC_s_post
    else:
        # Compressed r=0: C = v * I, harmonic drop replaces eigenvalues with trace(C_post)/D!
        # tr(C_post) = tr(C) - ||Cx||^2 / S, exact derivative:
        tr_post = np.trace(C, axis1=1, axis2=2) - (Cx * Cx).sum(1) * invS
        v_new = tr_post / D + d
        dtr_d = np.trace(dC_d, axis1=1, axis2=2) - (2.0 * (dCx_d * Cx).sum(1) * invS - (Cx * Cx).sum(1) * dS_d * invS * invS)
        dtr_s = np.trace(dC_s, axis1=1, axis2=2) - (2.0 * (dCx_s * Cx).sum(1) * invS - (Cx * Cx).sum(1) * dS_s * invS * invS)
        dv_d = dtr_d / D + d
        dv_s = dtr_s / D
        C_new = v_new[:, None, None] * I_D[None]
        dC_d_new = dv_d[:, None, None] * I_D[None]
        dC_s_new = dv_s[:, None, None] * I_D[None]

    return m_new, C_new, u_d_new, u_s_new, dC_d_new, dC_s_new, g_psi, C_psi


def run_whole_agent(X_all, TH_all, SAFE_all, EPS_all, U_rand, mode, r_zero=False, pay_shift=0.0, beta_ucb=0.0, temp_sm=0.0):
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

    u_fake_v = np.ones(n)

    def make_feat(x, k_safe, mx, C_a):
        u_vec = np.einsum("ni,nkij,nj->nk", x, C_a, x)
        if mode == "h_no_u":
            return np.concatenate([k_safe[:, None], x, mx], axis=1)
        if mode == "h_u":
            return np.concatenate([k_safe[:, None], mx, u_vec], axis=1)
        if mode == "h_u_scram":
            u_sc = np.roll(u_vec, 1, axis=1) if K_arm >= 2 else ((x * x).sum(1, keepdims=True) * u_fake_v[:, None])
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
            # Drift for unchosen arms: C -> C + d I, dC_d -> dC_d + d I (exact!)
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

        if mode == "h_u_scram" and K_arm == 1:
            fake_hit = (U_rand[t] < 0.5).astype(float)
            u_fake_v = 1.0 / (1.0 / u_fake_v + fake_hit / s2_cur) + d_cur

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


def gen_body(n, T, D, K_arm, d_true, sd, rho_x=0.5, k_lo=-0.2, k_hi=0.8, aniso=False, seed=1):
    rng = np.random.default_rng(seed)
    X = np.zeros((T, n, D))
    if aniso:
        u = rng.random((T, n))
        X[u < 0.80] = np.array([1.0, 0.0])
        X[(u >= 0.80) & (u < 0.85)] = np.array([0.0, 1.0])
        X[u >= 0.85] = np.array([1.0, 1.0]) / np.sqrt(2.0)
    else:
        x = rng.normal(size=(n, D))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        for t in range(T):
            X[t] = x
            x = (rho_x * x + np.sqrt(1.0 - rho_x * rho_x) * rng.normal(size=(n, D))) if rho_x > 0 else rng.normal(size=(n, D))
            x /= np.linalg.norm(x, axis=1, keepdims=True)

    TH = np.zeros((T, n, K_arm, D))
    th = rng.normal(size=(n, K_arm, D))
    for t in range(T):
        TH[t] = th
        th = np.sqrt(1.0 - d_true) * th + np.sqrt(d_true) * rng.normal(size=(n, K_arm, D))

    SAFE = rng.uniform(k_lo, k_hi, size=(T, n))
    EPS = sd * rng.normal(size=(T, n))
    UR = rng.random((T, n))
    return X, TH, SAFE, EPS, UR


def run_benchmark(label, X, TH, SAFE, EPS, UR, modes, r_zero=False, check_shift=False):
    t0 = time.time()
    T, n, D = X.shape
    K_arm = TH.shape[2]
    print(f"\n=== [{label}] n={n}, T={T}, D={D}, K_arm={K_arm}, r_zero={r_zero} ===", flush=True)
    if check_shift:
        outs = [run_whole_agent(X[:500, :10], TH[:500, :10], SAFE[:500, :10], EPS[:500, :10], UR[:500, :10], "h_u", r_zero=r_zero, pay_shift=sh)[2] for sh in (-1.0, 0.0, 1.0)]
        diff = max(np.max(np.abs(outs[0] - outs[1])), np.max(np.abs(outs[2] - outs[1])))
        print(f"  SHIFT-INVARIANCE CHECK (c in {{-1,0,+1}} on h_u): max|Δpay| = {diff:.2e}", flush=True)
        assert diff < 1e-11, f"NOT shift-invariant: diff={diff}"

    res = {}
    for md in modes:
        if md == "ucb_best":
            best = None
            for b in (0.1, 0.3, 0.6, 1.0, 1.5, 2.5):
                o = run_whole_agent(X, TH, SAFE, EPS, UR, "ucb_best", r_zero=r_zero, beta_ucb=b)
                if best is None or o[2].mean() > best[0][2].mean():
                    best = (o, b)
            res[md], tag = best[0], f"ucb({best[1]})"
        elif md == "sm_best":
            best = None
            for tp in (0.05, 0.1, 0.2, 0.4, 0.8):
                o = run_whole_agent(X, TH, SAFE, EPS, UR, "sm_best", r_zero=r_zero, temp_sm=tp)
                if best is None or o[2].mean() > best[0][2].mean():
                    best = (o, tp)
            res[md], tag = best[0], f"sm({best[1]})"
        else:
            res[md], tag = run_whole_agent(X, TH, SAFE, EPS, UR, md, r_zero=r_zero), md

        p5, p20, pT, tsub, dm, sm, wm, ac = res[md]
        extra = ""
        if md in ("h_u", "h_u_scram", "h_x_u", "h_xu", "h_cov") and wm is not None:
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
    which = sys.argv[1]
    if which == "main_land":
        X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.5, k_lo=-0.2, k_hi=0.8)
        run_benchmark("MAIN_LAND (rho_x=0.5, exact r=2)", X, TH, SAFE, EPS, UR,
                      modes=("pay_only", "h_no_u", "h_u", "h_xu", "h_u_scram", "sm_best", "ucb_best", "oracle_th"),
                      r_zero=False, check_shift=True)
        run_benchmark("MAIN_LAND (rho_x=0.5, compressed r=0)", X, TH, SAFE, EPS, UR,
                      modes=("pay_only", "h_u", "h_u_scram", "ucb_best"), r_zero=True)
    elif which == "main_fresh":
        X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.0, k_lo=-0.2, k_hi=0.8)
        run_benchmark("MAIN_FRESH (rho_x=0.0, exact r=2)", X, TH, SAFE, EPS, UR,
                      modes=("pay_only", "h_no_u", "h_u", "h_xu", "h_u_scram", "sm_best", "ucb_best", "oracle_th"),
                      r_zero=False)
    elif which == "nostart":
        for lbl, lo, hi in (("NOSTART_k=0.5", 0.5, 0.5), ("NARROW_k[0.2,0.55]", 0.2, 0.55), ("SPREAD_k[-0.2,0.8]", -0.2, 0.8)):
            X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.5, k_lo=lo, k_hi=hi)
            run_benchmark(lbl, X, TH, SAFE, EPS, UR, modes=("pay_only", "h_u", "h_xu", "ucb_best", "oracle_th"))
    elif which == "aniso":
        X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=2, K_arm=1, d_true=0.015, sd=0.4, k_lo=0.0, k_hi=0.5, aniso=True)
        run_benchmark("ANISO_353_BREAK (80% e1, 5% e2, 15% probe)", X, TH, SAFE, EPS, UR,
                      modes=("pay_only", "h_no_u", "h_u", "h_x_u", "h_cov", "h_u_scram", "sm_best", "ucb_best", "oracle_th"),
                      r_zero=False, check_shift=True)
