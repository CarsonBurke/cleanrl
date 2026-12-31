"""
Noisy shared-line belief learner (r > 0, R >= 2 rows per task, k unknowns):
Derives both the k^2 Bingham belief and the O(k) (k+1 numbers: unit v, scalar precision kappa)
belief directly from the ONE objective: exact task negative log-likelihood with g integrated out:
  l(u; X, y) = 1/2 log(r + ||X u||^2) - (y' X u)^2 / (2 r (r + ||X u||^2)) + ||y||^2 / (2 r)
             = [1/2 log(r + ||X u||^2) + ||y||^2 / (2(r + ||X u||^2))]          (O(1) Size)
             + [||y||^2 ||P_{y^perp} X u||^2 / (2 r (r + ||X u||^2))]           (O(1/r) Constraint).

Pre-registered guesses (written before running):
1. r -> 0 check (r = 1e-8, k = 25, R = 2): ok_con (constraint-only O(k)) reduces to 530's exact
   projection and spread e_t = (k-1)(1 - 1/(k-1))^t (<1e-5); ok_exact (full Constraint + Size)
   still satisfies c.v = 0 but differs from 530 due to the O(1) Size term (guessing slight gain
   or close match).
2. r = 0.01 (k = 25, 50, 100, 25k tasks): ok_exact and ok_con behave like 530 (excess SE ~
   1.7-2.5 * k ln k, ~6-10x k2_bingham); ok_sure is much worse (finite only because r > 0).
3. r = 0.3 (k = 25, 50, 100, 25k tasks): cumulative excess grows as O(k r ln T) for k2_bingham;
   ok_exact beats ok_con using the Size signal; HOWEVER, during early-to-mid tasks (t ~ 2k-5k),
   ok_exact's O(k) forward-KL spread kappa_t grows at ~1/(k-1) per task while noise on c.u*
   erodes alignment by ~r/((1+r)k), so carried_off / true_off will dip below 1 (moderate
   overconfidence ~1.5-4x at k=100, r=0.3), hurting log loss vs k2_bingham.
4. R = 4 (k = 50, r = 0.3): learning is ~3x faster in tasks than R = 2 (R-1 = 3 constraints).

Chosen items (marked explicitly):
- Prior kappa_0 = 1 in projective coordinates u = (v + w)/sqrt(1 + ||w||^2) (gives exact prior
  p_0 = 1/(1 + (k-1)/kappa_0) = 1/k and exact 530 e_t at r -> 0).
- 40 lives per (k, r) cell (20 for k=100 to stay ~1 min total); TASKS = 25 * k matching 530.
- No learning rates, no guards, no floors on kappa or p (except float64 log safety 1e-15).
"""

import math
import time
import numpy as np


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-15)


def orthonormalize_subspace(v, X):
    """
    Batched Modified Gram-Schmidt on [v, x_1, ..., x_R] for L lives.
    v: (L, k) unit vectors; X: (L, R, k).
    Returns U_S: (L, R+1, k) orthonormal basis with U_S[:, 0] = v,
            X_S: (L, R, R+1) coordinates of X in U_S.
    """
    L, R, k = X.shape
    U = np.zeros((L, R + 1, k), dtype=np.float64)
    U[:, 0, :] = v
    for m in range(R):
        w = X[:, m, :].copy()
        for j in range(m + 1):
            proj = np.einsum("lk,lk->l", w, U[:, j, :])
            w -= proj[:, None] * U[:, j, :]
        # Re-orthogonalize once for float64 precision
        for j in range(m + 1):
            proj = np.einsum("lk,lk->l", w, U[:, j, :])
            w -= proj[:, None] * U[:, j, :]
        nrm = np.linalg.norm(w, axis=-1, keepdims=True)
        U[:, m + 1, :] = w / np.maximum(nrm, 1e-15)
    X_S = np.einsum("lrk,lpk->lrp", X, U)  # (L, R, R+1)
    return U, X_S


def eval_energy_and_grad(w, kappa, X_S, y, r, mode="exact"):
    """
    Batched energy E(w) and Euclidean gradient grad_w E(w) on w in S^R (L, D_s):
      E(w) = 0.5 * kappa * (1 - w_0^2) + l(X_S w; y, r)
    where v_S = e_0 = (1, 0, ..., 0).
    mode="exact": full l(u) = 0.5 log(r + ||z||^2) + (||y||^2 - (y'z)^2/(r+||z||^2)) / (2r) - ...
                = 0.5 log(r + ||z||^2) + ||y||^2/(2(r+||z||^2)) + (||y||^2 ||z||^2 - (y'z)^2)/(2 r (r+||z||^2))
    mode="con": constraint term only = (||y||^2 ||z||^2 - (y'z)^2) / (2 r (r + ||z||^2)).
    """
    z = np.einsum("lrp,lp->lr", X_S, w)  # (L, R)
    z2 = np.sum(z * z, axis=-1)          # (L,)
    y2 = np.sum(y * y, axis=-1)          # (L,)
    a = np.sum(y * z, axis=-1)           # (L,)
    s = r + z2                           # (L,)

    prior_E = 0.5 * kappa * (1.0 - w[:, 0] ** 2)
    prior_g = np.zeros_like(w)
    prior_g[:, 0] = -kappa * w[:, 0]

    if mode == "exact":
        # Exact l(u) up to constant ||y||^2/(2r) - wait: include ||y||^2/(2r) so E >= 0 is well-scaled!
        # l(u) = 0.5 log(s) + (y2 * s - a^2) / (2 r s)
        # Check: (y2*s - a^2)/(2 r s) = y2/(2 s) + (y2*z2 - a^2)/(2 r s) >= 0!
        E = prior_E + 0.5 * np.log(s) + (y2 * s - a * a) / (2.0 * r * s)
        # dE/dz = (1/s + a^2/(r s^2)) z - (a/(r s)) y
        c_z = (1.0 / s) + (a * a) / (r * s * s)
        c_y = -a / (r * s)
        gz = c_z[:, None] * z + c_y[:, None] * y
    else:
        # Constraint-only: (y2 * z2 - a^2) / (2 r s)
        num = np.maximum(y2 * z2 - a * a, 0.0)
        E = prior_E + num / (2.0 * r * s)
        # d/dz [ (y2*z2 - a^2)/(2 r s) ] = (y2/(r s) - num/(r s^2)) z - (a/(r s)) y
        c_z = (y2 / (r * s)) - (num / (r * s * s))
        c_y = -a / (r * s)
        gz = c_z[:, None] * z + c_y[:, None] * y

    g = prior_g + np.einsum("lrp,lr->lp", X_S, gz)
    return E, g


def solve_spherical_map(kappa, X_S, y, r, mode="exact"):
    """
    Exact batched minimization of E(w) on S^R (dimension R+1, e.g. 3D for R=2).
    Initializes from the better of (a) v_S = e_0 and (b) exact projection of e_0 onto
    the constraint subspace {X_S w || y} (exact minimizer as r -> 0!), then runs
    backtracking Riemannian L-BFGS / Newton steps on S^R to < 1e-10 accuracy.
    """
    L, R, Ds = X_S.shape
    w0 = np.zeros((L, Ds), dtype=np.float64)
    w0[:, 0] = 1.0

    # Candidate 2: project e_0 onto constraint nullspace {P_{y^perp} X_S w = 0}
    y_hat = unit(y)  # (L, R)
    # Build C_perp = P_{y^perp} X_S (rank R-1): remove components of e_0 along rows of C_perp
    y_dot_X = np.einsum("lr,lrp->lp", y_hat, X_S)            # (L, Ds)
    C_p = X_S - y_hat[:, :, None] * y_dot_X[:, None, :]      # (L, R, Ds)
    # Project w0 onto nullspace of C_p via SVD/pinv (tiny R x (R+1) matrix!)
    # Faster exact Gram-Schmidt on rows of C_p for R=2..4:
    w_proj = w0.copy()
    # Orthonormalize rows of C_p (at most R-1 nonzero rows)
    Q_c = np.zeros((L, R, Ds), dtype=np.float64)
    for m in range(R):
        row = C_p[:, m, :].copy()
        for j in range(m):
            row -= np.einsum("lp,lp->l", row, Q_c[:, j, :])[:, None] * Q_c[:, j, :]
        nrm = np.linalg.norm(row, axis=-1, keepdims=True)
        valid = nrm[:, 0] > 1e-10
        Q_c[valid, m, :] = row[valid] / nrm[valid]
        # Subtract projection from w_proj
        w_proj -= np.einsum("lp,lp->l", w_proj, Q_c[:, m, :])[:, None] * Q_c[:, m, :]
    w_proj = unit(w_proj)

    E0, _ = eval_energy_and_grad(w0, kappa, X_S, y, r, mode=mode)
    Ep, _ = eval_energy_and_grad(w_proj, kappa, X_S, y, r, mode=mode)
    w = np.where((Ep < E0)[:, None], w_proj, w0)

    # Exact Riemannian Newton with Levenberg-Marquardt damping on tiny S^R (R+1 <= 5)
    # Compute exact Hessian by central FD on the tiny (R+1)-dim gradient (exact to 1e-11, super clean & fast!)
    eps_fd = 1e-6
    I_ds = np.eye(Ds)[None, :, :]
    for _ in range(12):
        E, g = eval_energy_and_grad(w, kappa, X_S, y, r, mode=mode)
        wg = np.sum(w * g, axis=-1)              # (L,)
        g_tan = g - wg[:, None] * w              # Riemannian gradient (L, Ds)
        gnorm = np.linalg.norm(g_tan, axis=-1)
        if np.max(gnorm) < 1e-10:
            break

        # Build (L, Ds, Ds) Euclidean Hessian of E at w via Ds gradient evals
        H_euc = np.zeros((L, Ds, Ds), dtype=np.float64)
        for d in range(Ds):
            wp = w.copy(); wp[:, d] += eps_fd
            wm = w.copy(); wm[:, d] -= eps_fd
            _, gp = eval_energy_and_grad(wp, kappa, X_S, y, r, mode=mode)
            _, gm = eval_energy_and_grad(wm, kappa, X_S, y, r, mode=mode)
            H_euc[:, :, d] = (gp - gm) / (2.0 * eps_fd)
        H_euc = 0.5 * (H_euc + np.swapaxes(H_euc, -1, -2))

        # Riemannian Hessian on tangent space: P_w (H_euc - (w.g) I) P_w + w w' (make invertible on R^{Ds})
        P_w = I_ds - w[:, :, None] * w[:, None, :]
        H_r = P_w @ (H_euc - wg[:, None, None] * I_ds) @ P_w + w[:, :, None] * w[:, None, :]
        H_r = 0.5 * (H_r + np.swapaxes(H_r, -1, -2))

        # Ensure positive definite via spectral shift ONLY on negative eigenvalues (exact LM on S^R)
        eig_w, eig_V = np.linalg.eigh(H_r)
        eig_pos = np.maximum(eig_w, 1e-6)
        # Step d_tan = - H_r^{-1} g_tan (automatically tangent since g_tan perp w and w is eigenvector with eig 1)
        rhs = np.einsum("lji,lj->li", eig_V, -g_tan)
        d_tan = np.einsum("lij,lj->li", eig_V, rhs / eig_pos)
        d_tan -= np.sum(d_tan * w, axis=-1, keepdims=True) * w

        # Vectorized Armijo backtracking on geodesics of S^R: w(alpha) = cos(alpha||d||) w + sin(alpha||d||) d/||d||
        gd = np.sum(g_tan * d_tan, axis=-1)  # < 0
        dn = np.linalg.norm(d_tan, axis=-1)
        d_hat = d_tan / np.maximum(dn[:, None], 1e-15)
        alpha = np.ones(L, dtype=np.float64)
        # Cap initial geodesic step at pi/2
        alpha = np.minimum(alpha, (0.5 * math.pi) / np.maximum(dn, 1e-15))
        done = gnorm < 1e-10
        w_next = w.copy()
        for _ in range(18):
            if np.all(done):
                break
            ang = alpha * dn
            w_try = np.cos(ang)[:, None] * w + np.sin(ang)[:, None] * d_hat
            w_try = unit(w_try)
            E_try, _ = eval_energy_and_grad(w_try, kappa, X_S, y, r, mode=mode)
            ok = (~done) & (E_try <= E + 1e-4 * alpha * gd + 1e-13)
            w_next[ok] = w_try[ok]
            done |= ok
            alpha[~done] *= 0.5
        w = w_next

    E_fin, _ = eval_energy_and_grad(w, kappa, X_S, y, r, mode=mode)
    # Assert MAP step never rises above starting point v_S
    assert np.all(E_fin <= E0 + 1e-7 * np.maximum(1.0, np.abs(E0))), (
        f"MAP rose above v_S! max diff {np.max(E_fin - E0):.2e}"
    )
    return w


def fisher_tan_eigs(X_S, w, r, mode="exact"):
    """
    Exact conditional Fisher eigenvalues gamma_1..gamma_R on the R-dim tangent space w^perp in R^{R+1}:
      F(X_S, w) = X_S' [ (||z||^2 / (r (r + ||z||^2))) P_{z^perp} + (2 / (r + ||z||^2)^2) z z' ] X_S
    (constraint term only when mode == "con").
    Returns gamma: (L, Ds) nonnegative eigenvalues of P_w F P_w (one zero along w, R on w^perp).
    """
    L, R, Ds = X_S.shape
    z = np.einsum("lrp,lp->lr", X_S, w)  # (L, R)
    z2 = np.sum(z * z, axis=-1)          # (L,)
    s = r + z2                           # (L,)
    z_hat = unit(z)                      # (L, R)
    I_R = np.eye(R)[None, :, :]
    P_zperp = I_R - z_hat[:, :, None] * z_hat[:, None, :]

    M_con = (z2 / (r * s))[:, None, None] * P_zperp
    if mode == "exact":
        M_size = (2.0 / (s * s))[:, None, None] * (z[:, :, None] * z[:, None, :])
        M = M_con + M_size
    else:
        M = M_con

    F = np.einsum("lri,lrq,lqj->lij", X_S, M, X_S)
    I_ds = np.eye(Ds)[None, :, :]
    P_w = I_ds - w[:, :, None] * w[:, None, :]
    F_tan = P_w @ F @ P_w
    F_tan = 0.5 * (F_tan + np.swapaxes(F_tan, -1, -2))
    gam = np.maximum(np.linalg.eigvalsh(F_tan), 0.0)  # (L, Ds), smallest is 0 along w
    return gam


def score_task_linear(X, y, r, Sigma_u=None, v_hat=None, p=None):
    """
    Compute exact sequential predictive log loss (all rows 1..R, nats) and squared error
    (rows 2..R) under Gaussian task weight covariance Cov(w) = Sigma_u.
    Either pass full Sigma_u (L, k, k) OR rank-1+iso (v_hat: (L, k), p: (L,)).
    Returns: (log_loss_all_rows (L,), sq_err_rows_2_to_R (L,)).
    """
    L, R, k = X.shape
    if Sigma_u is not None:
        # K_mat = X Sigma_u X' + r I_R: (L, R, R)
        K_mat = np.einsum("lri,lij,lqj->lrq", X, Sigma_u, X)
    else:
        h = np.einsum("lrk,lk->lr", X, v_hat)              # (L, R)
        XX = np.einsum("lrk,lqk->lrq", X, X)               # (L, R, R)
        s_perp = (1.0 - p) / (k - 1)                       # (L,)
        K_mat = s_perp[:, None, None] * XX + (p - s_perp)[:, None, None] * (h[:, :, None] * h[:, None, :])
    K_mat = 0.5 * (K_mat + np.swapaxes(K_mat, -1, -2)) + r * np.eye(R)[None, :, :]

    # Exact joint negative log-likelihood = sum_{m=1}^R (-log p(y_m | y_{1:m-1}, x_{1:m}))
    # via Cholesky: K = L_c L_c' => log det K = 2 sum log diag(L_c), y' K^{-1} y = ||L_c^{-1} y||^2
    L_c = np.linalg.cholesky(K_mat)
    # Solve L_c alpha = y
    alpha = np.linalg.solve(L_c, y[:, :, None])[:, :, 0]
    logdet = 2.0 * np.sum(np.log(np.diagonal(L_c, axis1=-2, axis2=-1)), axis=-1)
    ll = 0.5 * (logdet + np.sum(alpha * alpha, axis=-1) + R * math.log(2.0 * math.pi))

    # Sequential squared error for rows m = 1..R-1 (0-indexed; row 0 has mean 0 for all learners)
    se = np.zeros(L, dtype=np.float64)
    for m in range(1, R):
        # y_m | y_{0:m-1}: mean = K_{m, :m} K_{:m, :m}^{-1} y_{:m}
        K_sub = K_mat[:, :m, :m]
        k_vec = K_mat[:, m, :m]
        coef = np.linalg.solve(K_sub, y[:, :m, None])[:, :, 0]
        yhat = np.sum(k_vec * coef, axis=-1)
        se += (y[:, m] - yhat) ** 2
    return ll, se


def run_cell(k, r, R=2, lives=40, seed=1, check_530_limit=False):
    t0 = time.time()
    tasks = 25 * k
    rng = np.random.default_rng(seed)
    u = unit(rng.standard_normal((lives, k)))
    v0 = unit(rng.standard_normal((lives, k)))

    # States for learners:
    # 1. k2_bingham: accumulated k x k constraint matrix J_t (J_0 = 0), Sigma_u initialized to I/k
    J_b = np.zeros((lives, k, k), dtype=np.float64)
    Sig_b = np.broadcast_to(np.eye(k) / k, (lives, k, k)).copy()

    # 2. ok_exact: (v_ex, kappa_ex)
    v_ex = v0.copy()
    kap_ex = np.ones(lives, dtype=np.float64)

    # 3. ok_con: (v_cn, kappa_cn)
    v_cn = v0.copy()
    kap_cn = np.ones(lives, dtype=np.float64)

    # 4. 530 reference (only checked when check_530_limit=True, R=2)
    v_530 = v0.copy() * math.sqrt(k)

    # Cumulative excess over told_u: [k2_bingham, ok_exact, ok_con, ok_sure]
    ex_ll = np.zeros((4, lives), dtype=np.float64)
    ex_se = np.zeros((4, lives), dtype=np.float64)

    marks = [k, 2 * k, 5 * k, 10 * k, tasks]
    honesty_log = {}
    max_v530_diff = 0.0
    max_e530_diff = 0.0

    for t in range(1, tasks + 1):
        g = rng.standard_normal(lives)
        X = rng.standard_normal((lives, R, k))
        eps = rng.standard_normal((lives, R)) * math.sqrt(r)
        y = g[:, None] * np.einsum("lrk,lk->lr", X, u) + eps

        # Score all learners BEFORE updating from task t
        ll_u, se_u = score_task_linear(X, y, r, v_hat=u, p=np.ones(lives))
        ll_b, se_b = score_task_linear(X, y, r, Sigma_u=Sig_b)

        p_ex = 1.0 / (1.0 + (k - 1.0) / kap_ex)
        ll_ex, se_ex = score_task_linear(X, y, r, v_hat=v_ex, p=p_ex)

        p_cn = 1.0 / (1.0 + (k - 1.0) / kap_cn)
        ll_cn, se_cn = score_task_linear(X, y, r, v_hat=v_cn, p=p_cn)

        ll_su, se_su = score_task_linear(X, y, r, v_hat=v_ex, p=np.ones(lives))

        ex_ll[0] += ll_b - ll_u; ex_se[0] += se_b - se_u
        ex_ll[1] += ll_ex - ll_u; ex_se[1] += se_ex - se_u
        ex_ll[2] += ll_cn - ll_u; ex_se[2] += se_cn - se_u
        ex_ll[3] += ll_su - ll_u; ex_se[3] += se_su - se_u

        # --- Update k2_bingham ---
        # s_hat = tr(X Sig_b X')
        s_hat = np.einsum("lri,lij,lrj->l", X, Sig_b, X)
        y_hat = unit(y)
        y2 = np.sum(y * y, axis=-1)
        # X' P_{y^perp} X = X'X - (X' y_hat)(X' y_hat)'
        Xy = np.einsum("lrk,lr->lk", X, y_hat)
        C_mat = np.einsum("lrk,lrj->lkj", X, X) - Xy[:, :, None] * Xy[:, None, :]
        wt_b = y2 / (r * (r + s_hat))
        J_b += wt_b[:, None, None] * C_mat
        J_b = 0.5 * (J_b + np.swapaxes(J_b, -1, -2))
        eig_l, eig_V = np.linalg.eigh(J_b)
        d_l = np.maximum(eig_l - eig_l[:, :1], 0.0)
        inv_w = 1.0 / (1.0 + d_l)
        inv_w /= np.sum(inv_w, axis=-1, keepdims=True)
        Sig_b = np.einsum("lik,lk,ljk->lij", eig_V, inv_w, eig_V)

        # --- Update ok_exact (k+1 numbers, exact spherical precision lam_eff = kappa + k - 1) ---
        lam_ex = kap_ex + (k - 1.0)
        U_ex, X_Sex = orthonormalize_subspace(v_ex, X)
        w_ex = solve_spherical_map(lam_ex, X_Sex, y, r, mode="exact")
        v_ex = unit(np.einsum("lpk,lp->lk", U_ex, w_ex))
        gam_ex = fisher_tan_eigs(X_Sex, w_ex, r, mode="exact")
        frac_ex = np.sum(gam_ex / (lam_ex[:, None] + gam_ex), axis=-1) / (k - 1.0)
        kap_ex = kap_ex / np.maximum(1.0 - frac_ex, 1e-12)

        # --- Update ok_con (k+1 numbers, constraint-only, lam_eff = kappa + k - 1) ---
        lam_cn = kap_cn + (k - 1.0)
        U_cn, X_Scn = orthonormalize_subspace(v_cn, X)
        w_cn = solve_spherical_map(lam_cn, X_Scn, y, r, mode="con")
        v_cn = unit(np.einsum("lpk,lp->lk", U_cn, w_cn))
        gam_cn = fisher_tan_eigs(X_Scn, w_cn, r, mode="con")
        frac_cn = np.sum(gam_cn / (lam_cn[:, None] + gam_cn), axis=-1) / (k - 1.0)
        kap_cn = kap_cn / np.maximum(1.0 - frac_cn, 1e-12)

        if check_530_limit and R == 2 and t <= 5 * k:
            c = unit(y[:, 0:1] * X[:, 1, :] - y[:, 1:2] * X[:, 0, :])
            v_530 -= c * np.sum(c * v_530, axis=-1, keepdims=True)
            v530_u = unit(v_530)
            sgn = np.sign(np.sum(v530_u * v_cn, axis=-1, keepdims=True))
            sgn[sgn == 0] = 1.0
            max_v530_diff = max(max_v530_diff, float(np.max(np.linalg.norm(v_cn - sgn * v530_u, axis=-1))))
            e_530 = (k - 1.0) * (1.0 - 1.0 / (k - 1.0)) ** t
            e_cn = (k - 1.0) / kap_cn
            max_e530_diff = max(max_e530_diff, float(np.max(np.abs(e_cn - e_530)) / max(1.0, e_530)))

        if t in marks:
            true_off_ex = 1.0 - np.sum(v_ex * u, axis=-1) ** 2
            car_off_ex = 1.0 - (1.0 / (1.0 + (k - 1.0) / kap_ex))
            true_off_b = 1.0 - np.einsum("li,lij,lj->l", u, Sig_b, u)  # Wait: off-line of top evec e_1:
            v_b = eig_V[:, :, 0]
            true_off_b = 1.0 - np.sum(v_b * u, axis=-1) ** 2
            car_off_b = 1.0 - inv_w[:, 0]
            honesty_log[t] = (
                float(np.median(car_off_ex / np.maximum(true_off_ex, 1e-12))),
                float(np.median(true_off_ex)),
                float(np.median(car_off_b / np.maximum(true_off_b, 1e-12))),
                float(np.median(true_off_b)),
            )

    dt = time.time() - t0
    m_ll = ex_ll.mean(axis=1)
    se_ll = ex_ll.std(axis=1) / math.sqrt(lives)
    m_se = ex_se.mean(axis=1)
    se_se = ex_se.std(axis=1) / math.sqrt(lives)

    print(f"k={k:3d} r={r:5.2g} R={R} T={tasks:4d} L={lives:2d} ({dt:4.1f}s) | "
          f"ExLogLoss(nats): k2={m_ll[0]:6.1f}+-{se_ll[0]:3.1f}  ok_ex={m_ll[1]:6.1f}+-{se_ll[1]:3.1f}  "
          f"ok_con={m_ll[2]:6.1f}+-{se_ll[2]:3.1f}  sure={m_ll[3]:7.1f} | "
          f"ExSE: k2={m_se[0]:6.1f}  ok_ex={m_se[1]:6.1f}  ok_con={m_se[2]:6.1f}  sure={m_se[3]:7.1f}")
    h_str = "  ".join(
        f"t={t}:ex({honesty_log[t][0]:.2f}x,off={honesty_log[t][1]:.1e})/k2({honesty_log[t][2]:.2f}x,off={honesty_log[t][3]:.1e})"
        for t in [k, 5 * k, tasks]
    )
    print(f"   spread honesty (carried/true): {h_str}")
    if check_530_limit:
        print(f"   r->0 vs 530 check (k={k}, r={r}): max|v_con - v_530|={max_v530_diff:.2e}, max|e_con - e_530|/max(1,e)={max_e530_diff:.2e}")
        assert max_v530_diff < 1e-4, f"ok_con failed r->0 v match: {max_v530_diff}"
        assert max_e530_diff < 1e-4, f"ok_con failed r->0 e match: {max_e530_diff}"


def main():
    t_all = time.time()
    print("=" * 128)
    print("Noisy Shared-Line Belief Check: k2_bingham vs ok_exact (k+1) vs ok_con (k+1) vs ok_sure, excess over told_u")
    print("=" * 128)

    # 0. Exact r -> 0 reduction check against 530 (over t <= 5k where e_t >> r = 1e-10)
    run_cell(k=25, r=1e-10, R=2, lives=20, seed=1, check_530_limit=True)
    print("-" * 128)

    # 1. Primary grid requested by Lead: k = 25, 50, 100 x r = 0.01, 0.3 (R = 2)
    for r in [0.01, 0.3]:
        for k in [25, 50, 100]:
            lives = 40 if k <= 50 else 20
            run_cell(k=k, r=r, R=2, lives=lives, seed=1)
        print("-" * 128)

    # 2. General R > 2 verification: R = 4 at k = 50, r = 0.3
    run_cell(k=50, r=0.3, R=4, lives=30, seed=1)
    print("=" * 128)
    print(f"ALL ASSERTIONS PASSED. Total elapsed: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
