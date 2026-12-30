"""Verify Decoupled O(rM) Causal Recurrent Oja (open-loop y-driven state w_t = A~_{t-1} R_{t-1} w_{t-1} + B_{t-1} y_t)
against direct causal slope traps, 1-step teacher-forced traps, interior ties, and sharp failure boundaries.

Pure CPU linear-algebra experiment; run via `mlq submit --vram 0 --cpus 2`.
"""
import numpy as np


def rand_orth(rng, M):
    Z = rng.normal(size=(M, M))
    Q, R = np.linalg.qr(Z)
    Q *= np.sign(np.diag(R) + 1e-30)
    return Q


def polar_orth(M_mat):
    U, _, Vt = np.linalg.svd(M_mat, full_matrices=False)
    return U @ Vt


def sym_sqrt_pinv(S, tol=1e-12):
    vals, vecs = np.linalg.eigh(0.5 * (S + S.T))
    max_v = max(float(vals.max()), 0.0)
    inv_sqrt = np.where(vals > tol * max(max_v, 1e-30), 1.0 / np.sqrt(np.maximum(vals, 1e-30)), 0.0)
    return (vecs * inv_sqrt[None, :]) @ vecs.T


def run_causal_recurrent_oja(
    g, c, Qx, Qy, r, T, U0, rng, oja_mode="linear", weight_mode="linear"
):
    """
    Model:
      y_t = Qy @ ytilde_t,  ytilde_t ~ N(0, I_M) iid
      th_t = g * th_{t-1} + ytilde_t
      x_t = Qx @ (sqrt(c) * th_t)

    Agent (O(rM) slow memory; strictly r fast numbers in open-loop predictor w_t):
      Before seeing x_t:
        w_t = A_tilde @ (R_prev @ w_{t-1}) + B @ y_t   (pure open-loop, NEVER reads x_{t-1})
        xhat_t = U @ w_t
      Also tracks teacher-forced reference xhat_tf_t = U @ (A_tilde @ (R_prev @ s_{t-1}) + B @ y_t).
      After x_t is shown:
        Update U via trap-free linear Oja (ShownDirections Eq. 1) or AdaOja.
        Gauge transport R = polar(U_new^T U_old) in O(r).
        Update symmetric Yule-Walker accumulators S_sym, S1_sym (r x r) and B_acc (r x M).
        A_tilde = S_sym^{+1/2} S1_sym S_sym^{+1/2}  (guaranteed ||A_tilde||_2 < 1 a.s. for all t >= 1).
    """
    M = len(g)
    F = c / (1.0 - g * g)
    top_F = np.sort(F)[::-1][:r].sum()
    total_F = F.sum()
    opt_mse = 0.5 * (total_F - top_F)  # best fixed causal r-number linear memory MSE per turn

    th = rng.normal(size=M) / np.sqrt(1.0 - g * g)
    U = U0.copy()
    b2 = 0.0

    # Slow accumulators in current U frame
    S_sym = np.zeros((r, r))
    S1_sym = np.zeros((r, r))
    S_B = np.zeros((r, M))
    W_sum = 0.0

    A_tilde = np.zeros((r, r))
    B = np.zeros((r, M))

    # Fast state (strictly r numbers for open-loop predictor) & training register s_prev (r numbers)
    w = np.zeros(r)
    s_prev = np.zeros(r)
    R_prev = np.eye(r)

    cum_stat_ex = 0.0
    cum_open_ex = 0.0
    cum_tf_ex = 0.0
    cum_track = 0.0
    max_A_norm = 0.0

    # Stationary exact oracle for U at snapshots
    Sigma_x = (Qx * F[None, :]) @ Qx.T
    sqrt_c = np.sqrt(c)
    Sigma_xy = (Qx * sqrt_c[None, :]) @ Qy.T

    snaps = {}
    snap_ts = {2000, 8000, 32000, T}

    for t in range(1, T + 1):
        ytilde = rng.normal(size=M)
        y = Qy @ ytilde
        th = g * th + ytilde
        x = Qx @ (sqrt_c * th)

        # 1. Predict BEFORE seeing x_t
        w = A_tilde @ (R_prev @ w) + B @ y
        w_tf = A_tilde @ (R_prev @ s_prev) + B @ y

        s_cur_oldU = U.T @ x
        stat_mse = 0.5 * float(np.sum(x * x) - np.sum(s_cur_oldU * s_cur_oldU))
        track_mse = 0.5 * float(np.sum((w - s_cur_oldU) ** 2))
        open_mse = stat_mse + track_mse  # exact Pythagorean identity
        tf_mse = stat_mse + 0.5 * float(np.sum((w_tf - s_cur_oldU) ** 2))

        # Exact expected static excess for current U (noiseless comparator)
        stat_pop_ex = 0.5 * (top_F - float(np.trace(U.T @ Sigma_x @ U)))
        cum_stat_ex += stat_pop_ex
        cum_track += track_mse
        cum_open_ex += stat_pop_ex + track_mse
        cum_tf_ex += stat_pop_ex + 0.5 * float(np.sum((w_tf - s_cur_oldU) ** 2))

        # 2. Update U via Oja (after x_t is shown)
        U_old = U
        xu = U_old.T @ x  # (r,)
        if oja_mode == "linear":
            x_norm2 = float(np.dot(x, x))
            b2 += x_norm2 * x_norm2
            bt = np.sqrt(b2) if b2 > 0 else 1.0
            Z = bt * U_old + np.outer(x, xu)
            U, _ = np.linalg.qr(Z)
        elif oja_mode == "ada":
            grad = np.outer(x, xu) - U_old @ np.outer(xu, xu)
            b2 += float(np.sum(grad * grad))
            bt = np.sqrt(b2) if b2 > 0 else 1.0
            U, _ = np.linalg.qr(U_old + grad / bt)
        else:
            raise ValueError(oja_mode)

        # 3. Gauge transport R_t = polar(U_new^T U_old)
        R_t = polar_orth(U.T @ U_old)
        s_new = U.T @ x
        s_prev_rot = R_t @ s_prev

        wt = float(t) if weight_mode == "linear" else 1.0
        S_sym = R_t @ S_sym @ R_t.T + 0.5 * wt * (np.outer(s_new, s_new) + np.outer(s_prev_rot, s_prev_rot))
        S1_sym = R_t @ S1_sym @ R_t.T + 0.5 * wt * (np.outer(s_new, s_prev_rot) + np.outer(s_prev_rot, s_new))
        S_B = R_t @ S_B + wt * np.outer(s_new, y)
        W_sum += wt

        if t >= 2:
            S_isqrt = sym_sqrt_pinv(S_sym)
            A_tilde = S_isqrt @ S1_sym @ S_isqrt
            A_tilde = 0.5 * (A_tilde + A_tilde.T)
            normA = float(np.linalg.norm(A_tilde, 2))
            if normA > max_A_norm:
                max_A_norm = normA
        B = S_B / W_sum

        s_prev = s_new
        R_prev = R_t

        if t in snap_ts:
            # Evaluate exact stationary open-loop pay of frozen (U, A_tilde, B)
            # Compute stationary covariance of (th, w) jointly or directly:
            # w = A_tilde w + B Qy ytilde, th = G th + ytilde
            # V_w solves V_w - A V_w A^T = B B^T
            # C_{w,th} solves C - A C G = B Qy
            # Explained worth = 2 tr(U^T Qx diag(sqrt c) C^T) - tr(V_w)
            B_eff = B @ Qy  # (r, M)
            # Solve Lyapunov via Kronecker (r is small <= 4)
            I_rr = np.eye(r * r)
            Vw = np.linalg.solve(I_rr - np.kron(A_tilde, A_tilde), (B_eff @ B_eff.T).ravel()).reshape(r, r)
            # C[:, i] = (I - g_i A_tilde)^{-1} B_eff[:, i]
            C_wt = np.zeros((r, M))
            I_r = np.eye(r)
            for i in range(M):
                C_wt[:, i] = np.linalg.solve(I_r - g[i] * A_tilde, B_eff[:, i])
            D_true = U.T @ (Qx * sqrt_c[None, :])  # (r, M)
            # Exact steady-state explained pay of predictor xhat = U w:
            # E[||x||^2] - E[||x - U w||^2] = 2 E[x^T U w] - E[||w||^2]
            open_pay = 2.0 * float(np.sum(D_true * C_wt)) - float(np.trace(Vw))
            stat_pay = float(np.trace(U.T @ Sigma_x @ U))
            snaps[t] = {
                "stat_share": stat_pay / top_F,
                "open_share": open_pay / top_F,
                "cum_stat_ex": cum_stat_ex,
                "cum_track": cum_track,
                "cum_open_ex": cum_open_ex,
                "cum_tf_ex": cum_tf_ex,
                "max_A_norm": max_A_norm,
            }

    return snaps


def test_1step_trap_and_boundaries():
    print("=== 1. Exact 1-Step Teacher-Forced Trap & Failure Boundaries ===")
    # 1a. 1-step teacher-forced barrier: F_2(1 - (g1-g2)^2) < F_1 < F_2
    g1, g2 = 0.0, 0.9
    F1, F2 = 0.5, 1.0
    def E_1step(p):
        R = p * (1 - p) * F1 * F2 * (g1 - g2) ** 2 / (p * F1 + (1 - p) * F2)
        return p * F1 + (1 - p) * F2 - R
    print(f"1-step trap (g=0,0.9; F=0.5,1.0; window F1/F2 > {1-(g1-g2)**2:.2f}):")
    for p in [1.0, 0.99, 0.9, 0.7, 0.5, 0.0]:
        print(f"  p={p:.2f}: E_1step={E_1step(p):.6f}")
    # Check derivative at p=1: E'(1) = F1 - F2*(1 - (g1-g2)^2) = 0.5 - 0.19 = +0.31 > 0 -> strict local max at p=1!
    print(f"  E'(1) exact = {F1 - F2*(1-(g1-g2)**2):.4f} > 0 (strict local max at worse habit E_1!)")

    # 1b. Cutoff tie with distinct timescales: F1=F2=1, g1=0, g2=0.99, u=(1,1)/sqrt(2)
    g1, g2 = 0.0, 0.99
    F1, F2 = 1.0, 1.0
    c1, c2 = F1 * (1 - g1**2), F2 * (1 - g2**2)
    R_tie = 0.25 * (g1 - g2) ** 2 * F1
    # Best 1-number open-loop pay for u=(1,1)/sqrt(2) is max_a 0.5 * [(1-a^2)(c1/(1-a g1)^2 + c2/(1-a g2)^2)]
    # Wait: predicting s_t = (1/sqrt(2))*(sqrt(c1) th1 + sqrt(c2) th2) from w_t = a w_{t-1} + b^T y_t:
    # By Cauchy-Schwarz over b, explained variance of s_t is 0.5 * (1-a^2) * [c1/(1-a g1)^2 + c2/(1-a g2)^2]
    grid = np.linspace(-0.999, 0.999, 20001)
    open_tie = np.max(0.5 * (1 - grid**2) * (c1 / (1 - grid * g1) ** 2 + c2 / (1 - grid * g2) ** 2))
    print(f"Cutoff tie (F1=F2=1, g=0,0.99, u=(1,1)/sqrt2): static loss=0.000, 1-step loss={R_tie:.6f}, open-loop loss={1.0 - open_tie:.6f} (open pay={open_tie:.6f}/1.0)")

    # 1c. Scalar target x_t = sqrt(c1) th1 + sqrt(c2) th2: (c1,g1)=(1,0), (c2,g2)=(0.05,0.99)
    c1, g1 = 1.0, 0.0
    c2, g2 = 0.05, 0.99
    F1, F2 = c1 / (1 - g1**2), c2 / (1 - g2**2)
    def J_scalar(a):
        return (1 - a**2) * (c1 / (1 - a * g1) ** 2 + c2 / (1 - a * g2) ** 2)
    a_ar1 = (g1 * F1 + g2 * F2) / (F1 + F2)
    a_opt = grid[np.argmax(J_scalar(grid))]
    print(f"Scalar target ((1,0) + (0.05,0.99)): local max J(0)={J_scalar(0):.4f}, valley J(0.5)={J_scalar(0.5):.4f}, "
          f"global max J({a_opt:.4f})={J_scalar(a_opt):.4f}, lag-1 AR1 a={a_ar1:.4f} -> J={J_scalar(a_ar1):.4f} (< local trap!)")


def main():
    test_1step_trap_and_boundaries()

    # 2. Exact 2D WriteRuleTrap basin start: (1, 0.5) vs (0.3, 0.9), start AT E_1 (plus 1e-3 noise, rotated!)
    print("\n=== 2. 2D WriteRuleTrap Escape (c=(1,0.3), g=(0.5,0.9), F=(1.333,1.579), start at E_1) ===")
    rng = np.random.default_rng(1)
    g = np.array([0.5, 0.9])
    c = np.array([1.0, 0.3])
    Qx = rand_orth(rng, 2)
    Qy = rand_orth(rng, 2)
    # Start right inside the E_1 trap (within 1e-3 of q_1)
    u0 = Qx[:, 0] + 1e-3 * Qx[:, 1]
    u0 = (u0 / np.linalg.norm(u0))[:, None]
    for oja_mode in ("linear", "ada"):
        for w_mode in ("uniform", "linear"):
            snaps = run_causal_recurrent_oja(g, c, Qx, Qy, r=1, T=32000, U0=u0, rng=np.random.default_rng(42),
                                             oja_mode=oja_mode, weight_mode=w_mode)
            s2, s8, s32 = snaps[2000], snaps[8000], snaps[32000]
            print(f"  {oja_mode:6s}/{w_mode:7s}: open_share(2k/8k/32k)={s2['open_share']:.4f}/{s8['open_share']:.4f}/{s32['open_share']:.4f} | "
                  f"cum_open(2k/8k/32k)={s2['cum_open_ex']:.1f}/{s8['cum_open_ex']:.1f}/{s32['cum_open_ex']:.1f} | "
                  f"cum_stat(32k)={s32['cum_stat_ex']:.1f} | cum_track(32k)={s32['cum_track']:.1f} | max||A~||={s32['max_A_norm']:.4f}")

    # 3. Interior ties with distinct g_i and strict cutoff gap: M=4, r=2, F=(2,2,0.5,0.5), g=(0.1,0.95,0.3,0.8)
    print("\n=== 3. Interior Top-r Ties with Distinct g_i (M=4, r=2, F=(2,2,0.5,0.5), g=(0.1,0.95,0.3,0.8)) ===")
    g = np.array([0.1, 0.95, 0.3, 0.8])
    F = np.array([2.0, 2.0, 0.5, 0.5])
    c = F * (1.0 - g * g)
    Qx = rand_orth(rng, 4)
    Qy = rand_orth(rng, 4)
    # Start in the WRONG bottom-2 subspace!
    U0 = Qx[:, 2:4].copy()
    for oja_mode in ("linear", "ada"):
        snaps = run_causal_recurrent_oja(g, c, Qx, Qy, r=2, T=32000, U0=U0, rng=np.random.default_rng(7),
                                         oja_mode=oja_mode, weight_mode="linear")
        s32 = snaps[32000]
        print(f"  {oja_mode:6s}/linear : stat_share={s32['stat_share']:.5f}, open_share={s32['open_share']:.5f}, "
              f"cum_stat={s32['cum_stat_ex']:.1f}, cum_track={s32['cum_track']:.1f}, max||A~||={s32['max_A_norm']:.4f}")

    # 4. 20 random rotated heterogeneous M=8, r=2 bodies from hold_by_evidence_v1.py distribution, start at WORST r habits!
    print("\n=== 4. 20 Rotated Heterogeneous Bodies (M=8, r=2, g~U[0,0.97], Qx!=Qy, start=holds bottom-2) ===")
    rng_b = np.random.default_rng(1)
    M, r, n_bodies, T = 8, 2, 20, 32000
    g_all = rng_b.uniform(0.0, 0.97, (n_bodies, M))
    F_all = np.exp(rng_b.normal(0.0, 0.5, (n_bodies, M)))
    c_all = F_all * (1.0 - g_all * g_all)
    for oja_mode in ("linear", "ada"):
        open_shares, stat_shares, max_As, ratios = [], [], [], []
        for idx in range(n_bodies):
            Qx = rand_orth(rng_b, M)
            Qy = rand_orth(rng_b, M)
            order = np.argsort(F_all[idx])  # start at the 2 WORST habits!
            U0 = Qx[:, order[:r]].copy()
            snaps = run_causal_recurrent_oja(g_all[idx], c_all[idx], Qx, Qy, r=r, T=T, U0=U0,
                                             rng=np.random.default_rng(100 + idx),
                                             oja_mode=oja_mode, weight_mode="linear")
            s = snaps[T]
            open_shares.append(s["open_share"])
            stat_shares.append(s["stat_share"])
            max_As.append(s["max_A_norm"])
            ratios.append(s["cum_open_ex"] / max(s["cum_stat_ex"], 1e-9))
        open_shares = np.array(open_shares)
        stat_shares = np.array(stat_shares)
        print(f"  {oja_mode:6s}: stat_share mean={stat_shares.mean():.4f} min={stat_shares.min():.4f} | "
              f"open_share mean={open_shares.mean():.4f} min={open_shares.min():.4f} (<0.95: {(open_shares<0.95).mean():.2f}) | "
              f"max||A~|| overall={max(max_As):.5f} | med(cum_open/cum_stat)={np.median(ratios):.2f}")


if __name__ == "__main__":
    main()
