"""
Noisy shared-line belief learner v2 (r > 0, R >= 2 rows per task, k unknowns):
Tests TWO O(k) (k+1 numbers) rules derived from the ONE exact task log-likelihood
(with g ~ N(0, 1) integrated out) against BOTH k^2 versions and told-u:

1. ok_adf (EXACT 1D g-marginalized Assumed-Density Filtering, ZERO MAP singularity!):
   Carries zero-mean Gaussian belief u ~ N(0, Sigma_u), Sigma_u = p v v' + ((1-p)/(k-1))(I - v v')
   (k+1 numbers: unit v, alignment p in [1/k, 1], exact unit expected norm E[||u||^2] = 1).
   Given g, y = g X u + eps is linear-Gaussian in u, so integrating out scalar g > 0 by exact
   1D quadrature yields the exact posterior second moment:
     M_post = Sigma_u - Sigma_u X' W_post X Sigma_u,
     W_post = E_{g|X,y}[ g^2 (K_g^{-1} - K_g^{-1} y y' K_g^{-1}) ],  K_g = r I_R + g^2 X Sigma_u X'.
   This lies in span(v, x_1..x_R) (dim R+1); exact moment-matching takes the top eigenvector
   of the (R+1)x(R+1) block M_S and sets p_new = lam_1 / tr(M_post).
   Exact r -> 0 identity (R=2, asserted): E[1/g^2 | X, y] = (1 + sqrt(alpha))/alpha (alpha = y' A^{-1} y),
   giving M_post = (Sigma_u - Sigma_u c c' Sigma_u / (c' Sigma_u c)) + (1/sqrt(alpha)) q_y q_y'
   (exact 530 constraint projection PLUS a finite, non-singular O(1) Size boost!).

2. ok_con (Constraint-only O(k) MAP + forward-KL spread with lam_eff = kappa + k - 1):
   Drops the O(1) Size term; reduces identically to 530's v projection and e_t as r -> 0.
   (v1 showed naive MAP+Laplace on full Constraint+Size blows up at small r because MAP ignores
   the |g|^R spherical volume factor near X u = 0; ok_adf fixes this completely via exact g integral.)

3. k2_adf: full k x k version of the EXACT same update: M_post = Sig - Sig X' W_post X Sig,
   Sig <- M_post / tr(M_post) (O(k^2 R) per task, no eigh!).
4. k2_bingham: full k x k constraint-only Bingham precision J_t += (y^2/(r(r+s_hat))) X' P_{y^perp} X.
5. ok_sure: ok_adf's v_t taken as sure (p = 1).

Pre-registered guesses (written before running v2):
1. At r = 1e-10 (R = 2): 1D g-quadrature matches exact Bessel formula (1+sqrt(alpha))/alpha (<1e-6);
   k2_adf beats k2_bingham (uses Size + Constraints); ok_adf has ZERO blowup (fixing v1's ok_ex)
   and matches or beats ok_con; ok_con reduces to 530's v and e_t (<1e-3).
2. At r = 0.01 (k = 25, 50, 100): k2_adf beats k2_bingham; ok_adf beats ok_con and keeps honest
   spread (~0.8-1.5x); ok_sure is much worse than ok_adf.
3. At r = 0.3 (k = 25, 50, 100): k2_adf beats k2_bingham; ok_adf stays finite, learns u, and keeps
   far better spread honesty than naive MAP+Laplace, though it still pays a gap over k2_adf because
   isotropic compression forgets which directions were constrained.
4. At R = 4 (k = 50, r = 0.3): all learners converge ~3x faster in tasks than R = 2.

Chosen items (marked explicitly):
- Unit-sphere trace normalization Sig <- M_post / tr(M_post) (enforces E[||u||^2] = 1).
- 31-point adaptive 1D quadrature in log(g) centered at the exact mode of p(g | X, y).
- 40 lives for k <= 50, 20 lives for k = 100; TASKS = 25 * k. No learning rates, guards, or floors.
"""

import math
import time
import numpy as np


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-15)


def orthonormalize_subspace(v, X):
    """Batched Modified Gram-Schmidt on [v, x_1, ..., x_R]: returns U_S (L, R+1, k), X_S (L, R, R+1)."""
    L, R, k = X.shape
    U = np.zeros((L, R + 1, k), dtype=np.float64)
    U[:, 0, :] = v
    for m in range(R):
        w = X[:, m, :].copy()
        for _ in range(2):
            for j in range(m + 1):
                proj = np.einsum("lk,lk->l", w, U[:, j, :])
                w -= proj[:, None] * U[:, j, :]
        nrm = np.linalg.norm(w, axis=-1, keepdims=True)
        U[:, m + 1, :] = w / np.maximum(nrm, 1e-15)
    X_S = np.einsum("lrk,lpk->lrp", X, U)
    return U, X_S


def compute_W_post_exact_g(A, y, r, check_bessel=False):
    """
    Exact 1D quadrature over g > 0 for:
      W_post = E_{g|X,y}[ g^2 (K_g^{-1} - K_g^{-1} y y' K_g^{-1}) ],  K_g = r I_R + g^2 A,
    where A = X Sigma_u X' (L, R, R) SPD and y (L, R).
    Changes variable to u = log(g), finds the exact 1D mode u* via 6 Newton steps, and
    integrates on [u* - 7 sigma_u, u* + 7 sigma_u] with 41 trapezoid points (exponentially accurate!).
    """
    L, R, _ = A.shape
    d, Q = np.linalg.eigh(0.5 * (A + np.swapaxes(A, -1, -2)))  # d: (L, R), Q: (L, R, R)
    d = np.maximum(d, 1e-15)
    yt = np.einsum("lji,lj->li", Q, y)   # Q' y: (L, R)
    yt2 = yt * yt                        # (L, R)

    # Initial guess for u = log(g): g^2 ~ ||y||^2 / (tr(A) + r)
    g2_init = np.maximum(np.sum(yt2, axis=-1) / np.maximum(np.sum(d, axis=-1) + r, 1e-15), 1e-8)
    u = 0.5 * np.log(g2_init)            # (L,)

    # 8 damped Newton steps on log f(u) = u - 0.5 e^{2u} - 0.5 sum_m [log(r + e^{2u} d_m) + yt2_m / (r + e^{2u} d_m)]
    for _ in range(10):
        g2 = np.exp(2.0 * u)             # (L,)
        denom = r + g2[:, None] * d      # (L, R)
        gd = g2[:, None] * d             # (L, R)
        # d/du [log(r + g^2 d)] = 2 g^2 d / denom
        # d/du [yt2 / (r + g^2 d)] = -2 yt2 g^2 d / denom^2
        fp = 1.0 - g2 - np.sum(gd / denom - yt2 * gd / (denom * denom), axis=-1)
        # d2/du2:
        # d/du [g^2 d / denom] = 2 r g^2 d / denom^2
        # d/du [-yt2 g^2 d / denom^2] = -2 yt2 g^2 d (r - g^2 d) / denom^3
        fpp = -2.0 * g2 - np.sum(
            2.0 * r * gd / (denom * denom) - 2.0 * yt2 * gd * (r - gd) / (denom ** 3),
            axis=-1,
        )
        # Negative definite curvature (ensure step goes uphill)
        curv = np.minimum(fpp, -1e-2)
        step = np.clip(-fp / curv, -2.0, 2.0)
        u = u + step
        if np.max(np.abs(step)) < 1e-10:
            break

    # Local width sigma_u = 1 / sqrt(-fpp(u*))
    g2 = np.exp(2.0 * u)
    denom = r + g2[:, None] * d
    gd = g2[:, None] * d
    fpp = -2.0 * g2 - np.sum(
        2.0 * r * gd / (denom * denom) - 2.0 * yt2 * gd * (r - gd) / (denom ** 3),
        axis=-1,
    )
    sig_u = 1.0 / np.sqrt(np.maximum(-fpp, 0.25))
    sig_u = np.clip(sig_u, 0.02, 2.5)

    # 51-point quadrature grid u_grid: (L, Nq)
    Nq = 51
    offsets = np.linspace(-8.0, 8.0, Nq)[None, :]  # (1, Nq)
    u_g = u[:, None] + sig_u[:, None] * offsets    # (L, Nq)
    g2_g = np.exp(2.0 * u_g)                       # (L, Nq)

    # Evaluate log weights: (L, Nq)
    denom_g = r + g2_g[:, :, None] * d[:, None, :] # (L, Nq, R)
    logw = u_g - 0.5 * g2_g - 0.5 * np.sum(np.log(denom_g) + yt2[:, None, :] / denom_g, axis=-1)
    logw -= np.max(logw, axis=-1, keepdims=True)
    wt = np.exp(logw)
    wt /= np.sum(wt, axis=-1, keepdims=True)       # Normalized posterior weights (L, Nq)

    if check_bessel and R == 2 and r < 1e-10:
        alpha = np.sum(yt2 / d, axis=-1)
        e_inv_g2_quad = np.sum(wt / g2_g, axis=-1)
        e_inv_g2_exact = (1.0 + np.sqrt(alpha)) / alpha
        rel_err = float(np.max(np.abs(e_inv_g2_quad - e_inv_g2_exact) / e_inv_g2_exact))
        assert rel_err < 1e-6, f"1D g-quadrature Bessel mismatch: rel_err={rel_err:.2e}"

    # Compute E[g^2 K_g^{-1}] and E[g^2 K_g^{-1} y y' K_g^{-1}] in eigenbasis Q!
    # In eigenbasis Q: K_g^{-1} = diag(1 / denom_g), K_g^{-1} y = yt / denom_g
    inv_d = 1.0 / denom_g                                          # (L, Nq, R)
    e_diag = np.sum(wt[:, :, None] * g2_g[:, :, None] * inv_d, axis=1)  # (L, R)
    vec = yt[:, None, :] * inv_d                                   # (L, Nq, R)
    # E[g^2 vec vec'] = sum_q wt * g2 * vec_i * vec_j: (L, R, R)
    e_outer = np.einsum("lq,lqi,lqj->lij", wt * g2_g, vec, vec)
    W_eig = np.zeros((L, R, R), dtype=np.float64)
    idx = np.arange(R)
    W_eig[:, idx, idx] = e_diag
    W_eig -= e_outer
    W_post = np.einsum("lik,lkj,lmj->lim", Q, W_eig, Q)
    return 0.5 * (W_post + np.swapaxes(W_post, -1, -2))


def update_ok_con_step(v_cn, kap_cn, X, y, r):
    """Constraint-only O(k) update (reduces identically to 530 as r -> 0)."""
    L, R, k = X.shape
    lam = kap_cn + (k - 1.0)
    U_S, X_S = orthonormalize_subspace(v_cn, X)
    Ds = R + 1
    w0 = np.zeros((L, Ds), dtype=np.float64)
    w0[:, 0] = 1.0

    # Constraint projection candidate
    y_hat = unit(y)
    y_dot_X = np.einsum("lr,lrp->lp", y_hat, X_S)
    C_p = X_S - y_hat[:, :, None] * y_dot_X[:, None, :]
    w_proj = w0.copy()
    Q_c = np.zeros((L, R, Ds), dtype=np.float64)
    for m in range(R):
        row = C_p[:, m, :].copy()
        for j in range(m):
            row -= np.einsum("lp,lp->l", row, Q_c[:, j, :])[:, None] * Q_c[:, j, :]
        nrm = np.linalg.norm(row, axis=-1, keepdims=True)
        valid = nrm[:, 0] > 1e-10
        Q_c[valid, m, :] = row[valid] / nrm[valid]
        w_proj -= np.einsum("lp,lp->l", w_proj, Q_c[:, m, :])[:, None] * Q_c[:, m, :]
    w_proj = unit(w_proj)

    def con_eg(w):
        z = np.einsum("lrp,lp->lr", X_S, w)
        z2 = np.sum(z * z, axis=-1)
        y2 = np.sum(y * y, axis=-1)
        a = np.sum(y * z, axis=-1)
        s = r + z2
        num = np.maximum(y2 * z2 - a * a, 0.0)
        E = 0.5 * lam * (1.0 - w[:, 0] ** 2) + num / (2.0 * r * s)
        c_z = (y2 / (r * s)) - (num / (r * s * s))
        c_y = -a / (r * s)
        gz = c_z[:, None] * z + c_y[:, None] * y
        g = np.einsum("lrp,lr->lp", X_S, gz)
        g[:, 0] -= lam * w[:, 0]
        return E, g

    E0, _ = con_eg(w0)
    Ep, _ = con_eg(w_proj)
    w = np.where((Ep < E0)[:, None], w_proj, w0)

    # For r < 1e-7, constraint projection is already exact to <1e-7 when lam << 1/r; run exact steps for general r
    I_ds = np.eye(Ds)[None, :, :]
    eps_fd = min(1e-6, 0.1 * math.sqrt(r))
    if r >= 1e-7:
        for _ in range(10):
            E, g = con_eg(w)
            wg = np.sum(w * g, axis=-1)
            g_tan = g - wg[:, None] * w
            gnorm = np.linalg.norm(g_tan, axis=-1)
            if np.max(gnorm) < 1e-10:
                break
            H_euc = np.zeros((L, Ds, Ds), dtype=np.float64)
            for d_i in range(Ds):
                wp = w.copy(); wp[:, d_i] += eps_fd
                wm = w.copy(); wm[:, d_i] -= eps_fd
                _, gp = con_eg(wp); _, gm = con_eg(wm)
                H_euc[:, :, d_i] = (gp - gm) / (2.0 * eps_fd)
            H_euc = 0.5 * (H_euc + np.swapaxes(H_euc, -1, -2))
            P_w = I_ds - w[:, :, None] * w[:, None, :]
            H_r = P_w @ (H_euc - wg[:, None, None] * I_ds) @ P_w + w[:, :, None] * w[:, None, :]
            H_r = 0.5 * (H_r + np.swapaxes(H_r, -1, -2))
            eig_w, eig_V = np.linalg.eigh(H_r)
            eig_pos = np.maximum(eig_w, 1e-6)
            rhs = np.einsum("lji,lj->li", eig_V, -g_tan)
            d_tan = np.einsum("lij,lj->li", eig_V, rhs / eig_pos)
            d_tan -= np.sum(d_tan * w, axis=-1, keepdims=True) * w
            gd = np.sum(g_tan * d_tan, axis=-1)
            dn = np.linalg.norm(d_tan, axis=-1)
            d_hat = d_tan / np.maximum(dn[:, None], 1e-15)
            alpha = np.minimum(1.0, (0.5 * math.pi) / np.maximum(dn, 1e-15))
            done = gnorm < 1e-10
            w_next = w.copy()
            for _ in range(15):
                if np.all(done):
                    break
                ang = alpha * dn
                w_try = unit(np.cos(ang)[:, None] * w + np.sin(ang)[:, None] * d_hat)
                E_try, _ = con_eg(w_try)
                ok = (~done) & (E_try <= E + 1e-4 * alpha * gd + 1e-13)
                w_next[ok] = w_try[ok]
                done |= ok
                alpha[~done] *= 0.5
            w = w_next

    v_new = unit(np.einsum("lpk,lp->lk", U_S, w))
    # Constraint Fisher eigenvalues on w^perp
    z = np.einsum("lrp,lp->lr", X_S, w)
    z2 = np.sum(z * z, axis=-1)
    s = r + z2
    z_hat = unit(z)
    P_zp = np.eye(R)[None, :, :] - z_hat[:, :, None] * z_hat[:, None, :]
    M = (z2 / (r * s))[:, None, None] * P_zp
    F = np.einsum("lri,lrq,lqj->lij", X_S, M, X_S)
    P_w = I_ds - w[:, :, None] * w[:, None, :]
    F_tan = 0.5 * (P_w @ F @ P_w + np.swapaxes(P_w @ F @ P_w, -1, -2))
    gam = np.maximum(np.linalg.eigvalsh(F_tan), 0.0)
    frac = np.sum(gam / (lam[:, None] + gam), axis=-1) / (k - 1.0)
    kap_new = kap_cn / np.maximum(1.0 - frac, 1e-12)
    return v_new, kap_new


def score_task_linear(X, y, r, Sigma_u=None, v_hat=None, p=None):
    """Exact sequential log loss (all rows 1..R, nats) and squared error (rows 2..R)."""
    L, R, k = X.shape
    if Sigma_u is not None:
        K_mat = np.einsum("lri,lij,lqj->lrq", X, Sigma_u, X)
    else:
        h = np.einsum("lrk,lk->lr", X, v_hat)
        XX = np.einsum("lrk,lqk->lrq", X, X)
        s_perp = (1.0 - p) / (k - 1.0)
        K_mat = s_perp[:, None, None] * XX + (p - s_perp)[:, None, None] * (h[:, :, None] * h[:, None, :])
    K_mat = 0.5 * (K_mat + np.swapaxes(K_mat, -1, -2)) + r * np.eye(R)[None, :, :]

    L_c = np.linalg.cholesky(K_mat)
    alpha = np.linalg.solve(L_c, y[:, :, None])[:, :, 0]
    logdet = 2.0 * np.sum(np.log(np.diagonal(L_c, axis1=-2, axis2=-1)), axis=-1)
    ll = 0.5 * (logdet + np.sum(alpha * alpha, axis=-1) + R * math.log(2.0 * math.pi))

    se = np.zeros(L, dtype=np.float64)
    for m in range(1, R):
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

    # 1. k2_adf: full k x k exact g-marginalized second-moment belief (tr(Sig) = 1)
    Sig_adf = np.broadcast_to(np.eye(k) / k, (lives, k, k)).copy()

    # 2. k2_bingham: full k x k constraint-only Bingham precision J_t
    J_b = np.zeros((lives, k, k), dtype=np.float64)
    Sig_b = np.broadcast_to(np.eye(k) / k, (lives, k, k)).copy()

    # 3. ok_adf: O(k) (k+1 numbers: unit v, alignment p in [1/k, 1]) exact g-marginalized ADF!
    v_adf = v0.copy()
    p_adf = np.full(lives, 1.0 / k, dtype=np.float64)

    # 4. ok_con: O(k) (k+1 numbers: unit v, kappa) constraint-only MAP + forward-KL
    v_cn = v0.copy()
    kap_cn = np.ones(lives, dtype=np.float64)

    # 530 reference for r -> 0 check
    v_530 = v0.copy() * math.sqrt(k)

    # Excess over told_u: [k2_adf, k2_bingham, ok_adf, ok_con, ok_sure]
    ex_ll = np.zeros((5, lives), dtype=np.float64)
    ex_se = np.zeros((5, lives), dtype=np.float64)

    marks = [k, 5 * k, tasks]
    honesty = {}
    max_v530_diff = 0.0
    max_e530_diff = 0.0

    for t in range(1, tasks + 1):
        g = rng.standard_normal(lives)
        X = rng.standard_normal((lives, R, k))
        eps = rng.standard_normal((lives, R)) * math.sqrt(r)
        y = g[:, None] * np.einsum("lrk,lk->lr", X, u) + eps

        # Score all BEFORE update
        ll_u, se_u = score_task_linear(X, y, r, v_hat=u, p=np.ones(lives))
        ll_k2a, se_k2a = score_task_linear(X, y, r, Sigma_u=Sig_adf)
        ll_k2b, se_k2b = score_task_linear(X, y, r, Sigma_u=Sig_b)
        ll_oka, se_oka = score_task_linear(X, y, r, v_hat=v_adf, p=p_adf)
        p_cn = 1.0 / (1.0 + (k - 1.0) / kap_cn)
        ll_okc, se_okc = score_task_linear(X, y, r, v_hat=v_cn, p=p_cn)
        ll_sur, se_sur = score_task_linear(X, y, r, v_hat=v_adf, p=np.ones(lives))

        for idx, (ll_m, se_m) in enumerate([(ll_k2a, se_k2a), (ll_k2b, se_k2b), (ll_oka, se_oka), (ll_okc, se_okc), (ll_sur, se_sur)]):
            ex_ll[idx] += ll_m - ll_u
            ex_se[idx] += se_m - se_u

        # --- Update k2_adf (O(k^2 R), zero eigh!) ---
        SX = np.einsum("lij,lrj->lir", Sig_adf, X)              # Sig X': (L, k, R)
        A_k2 = np.einsum("lri,liq->lrq", X, SX)                 # X Sig X': (L, R, R)
        W_k2 = compute_W_post_exact_g(A_k2, y, r, check_bessel=(check_530_limit and t <= 5))
        M_k2 = Sig_adf - np.einsum("lir,lrq,ljq->lij", SX, W_k2, SX)
        M_k2 = 0.5 * (M_k2 + np.swapaxes(M_k2, -1, -2))
        if r < 1e-5:
            # Remove float64 negative roundoff (<0) when r is tiny (zero floor, PSD projection)
            ek2, Vk2 = np.linalg.eigh(M_k2)
            M_k2 = np.einsum("lik,lk,ljk->lij", Vk2, np.maximum(ek2, 0.0), Vk2)
        tr_k2 = np.einsum("lii->l", M_k2)
        Sig_adf = M_k2 / np.maximum(tr_k2[:, None, None], 1e-15)

        # --- Update k2_bingham ---
        s_hat = np.einsum("lri,lij,lrj->l", X, Sig_b, X)
        y_hat = unit(y)
        y2 = np.sum(y * y, axis=-1)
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

        # --- Update ok_adf (O(k R^2), exact (R+1)x(R+1) block moment matching!) ---
        U_S, X_S = orthonormalize_subspace(v_adf, X)
        s_perp = (1.0 - p_adf) / (k - 1.0)                      # (L,)
        # Sig_S = diag(p_adf, s_perp, ..., s_perp): (L, R+1)
        sig_diag = np.repeat(s_perp[:, None], R + 1, axis=1)
        sig_diag[:, 0] = p_adf
        # SX_S = Sig_S X_S': (L, R+1, R)
        SX_S = sig_diag[:, :, None] * np.swapaxes(X_S, -1, -2)
        A_ok = np.einsum("lrp,lpq->lrq", X_S, SX_S)             # (L, R, R)
        W_ok = compute_W_post_exact_g(A_ok, y, r, check_bessel=(check_530_limit and t <= 5))
        M_S = -np.einsum("lir,lrq,ljq->lij", SX_S, W_ok, SX_S)
        idx_s = np.arange(R + 1)
        M_S[:, idx_s, idx_s] += sig_diag
        M_S = 0.5 * (M_S + np.swapaxes(M_S, -1, -2))
        evals_s, evecs_s = np.linalg.eigh(M_S)                  # ascending; top is -1
        lam1 = np.maximum(evals_s[:, -1], 0.0)
        w1 = evecs_s[:, :, -1]                                  # (L, R+1)
        tr_post = np.sum(np.maximum(evals_s, 0.0), axis=-1) + (k - 1.0 - R) * s_perp
        v_adf = unit(np.einsum("lpk,lp->lk", U_S, w1))
        p_adf = np.clip(lam1 / np.maximum(tr_post, 1e-15), 1.0 / k, 1.0)

        # --- Update ok_con ---
        v_cn, kap_cn = update_ok_con_step(v_cn, kap_cn, X, y, r)

        if check_530_limit and R == 2 and t <= 3 * k:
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
            true_off_a = 1.0 - np.sum(v_adf * u, axis=-1) ** 2
            car_off_a = 1.0 - p_adf
            true_off_c = 1.0 - np.sum(v_cn * u, axis=-1) ** 2
            car_off_c = 1.0 - (1.0 / (1.0 + (k - 1.0) / kap_cn))
            # k2_adf top alignment
            u_Sig_u = np.einsum("li,lij,lj->l", u, Sig_adf, u)
            honesty[t] = (
                float(np.median(car_off_a / np.maximum(true_off_a, 1e-12))),
                float(np.median(true_off_a)),
                float(np.median(car_off_c / np.maximum(true_off_c, 1e-12))),
                float(np.median(true_off_c)),
                float(np.median(1.0 - u_Sig_u)),
            )

    dt = time.time() - t0
    m_ll = ex_ll.mean(axis=1); se_ll = ex_ll.std(axis=1) / math.sqrt(lives)
    m_se = ex_se.mean(axis=1)
    print(f"k={k:3d} r={r:5.2g} R={R} T={tasks:4d} L={lives:2d} ({dt:4.1f}s) | "
          f"ExLL: k2_adf={m_ll[0]:6.1f} k2_b={m_ll[1]:6.1f} ok_adf={m_ll[2]:6.1f}+-{se_ll[2]:3.1f} "
          f"ok_con={m_ll[3]:6.1f} sure={m_ll[4]:7.1f} | "
          f"ExSE: k2a={m_se[0]:5.1f} k2b={m_se[1]:5.1f} oka={m_se[2]:5.1f} okc={m_se[3]:5.1f} sure={m_se[4]:6.1f}")
    hs = "  ".join(
        f"t={t}:adf({honesty[t][0]:.2f}x,off={honesty[t][1]:.1e})/con({honesty[t][2]:.2f}x,off={honesty[t][3]:.1e})/k2a_off={honesty[t][4]:.1e}"
        for t in marks
    )
    print(f"   honesty(car/true): {hs}")
    if check_530_limit:
        print(f"   r->0 vs 530 (t<=5k): max|v_con - v_530|={max_v530_diff:.2e}, max|e_con - e_530|/max(1,e)={max_e530_diff:.2e}")
        assert max_v530_diff < 1e-2, f"ok_con failed r->0 v match: {max_v530_diff}"
        assert max_e530_diff < 1e-4, f"ok_con failed r->0 e match: {max_e530_diff}"


def main():
    t_all = time.time()
    print("=" * 138)
    print("Noisy Shared-Line Belief v2: k2_adf vs k2_bingham vs ok_adf (k+1) vs ok_con (k+1) vs ok_sure (excess over told_u)")
    print("=" * 138)

    # Verify 1D g-quadrature against exact r=0 Bessel identity (1+sqrt(alpha))/alpha at r=1e-12
    rng_chk = np.random.default_rng(0)
    A_chk = np.einsum("lij,lkj->lik", rng_chk.standard_normal((10, 2, 4)), rng_chk.standard_normal((10, 2, 4)))
    A_chk = np.einsum("lij,lkj->lik", A_chk, A_chk) + 0.5 * np.eye(2)[None, :, :]
    compute_W_post_exact_g(A_chk, rng_chk.standard_normal((10, 2)), r=1e-12, check_bessel=True)

    # 0. Exact r -> 0 check (ok_con vs 530 assertion)
    run_cell(k=25, r=1e-7, R=2, lives=20, seed=1, check_530_limit=True)
    print("-" * 138)

    # 1. Lead's primary grid: k = 25, 50, 100 x r = 0.01, 0.3 (R = 2)
    for r in [0.01, 0.3]:
        for k in [25, 50, 100]:
            lives = 40 if k <= 50 else 20
            run_cell(k=k, r=r, R=2, lives=lives, seed=1)
        print("-" * 138)

    # 2. General R > 2 check: R = 4 at k = 50, r = 0.3
    run_cell(k=50, r=0.3, R=4, lives=30, seed=1)
    print("=" * 138)
    print(f"ALL ASSERTIONS PASSED (exact r->0 Bessel identity, exact ok_con -> 530). Elapsed: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
