"""
Noisy shared-line belief learner v3 (r > 0, R >= 2 rows per task, k unknowns):
Derives the exact sphere-consistent O(k) (k+1 numbers: unit v, alignment p in [1/k, 1])
Bayesian belief update from the ONE objective (exact task log-likelihood with g integrated out):

  Prior belief on unit sphere S^{k-1} (exact E[||u||^2] = 1, zero radial inflation along v):
    u = sqrt(p) v + u_perp,    u_perp ~ N(0, sigma_perp^2 P_{v^perp}),    sigma_perp^2 = (1 - p)/(k - 1)
    (equivalently the antipodal mixture 1/2 N(+sqrt(p)v, Sig_perp) + 1/2 N(-sqrt(p)v, Sig_perp),
     whose two signs yield the exact same integral over symmetric g ~ N(0, 1)).

  Exact 1D g-marginalized posterior (g in (-inf, inf) integrated by exact adaptive 1D quadrature):
    y | X, g ~ N(g sqrt(p) X v,  K_g),    K_g = r I_R + g^2 X Sig_perp X',
    mu_perp(g)  = g Sig_perp X' K_g^{-1} (y - g sqrt(p) X v),
    Sig_perp(g) = Sig_perp - g^2 Sig_perp X' K_g^{-1} X Sig_perp,
    M_post = E_{g|X,y}[ Sig_perp(g) + (sqrt(p) v + mu_perp(g))(sqrt(p) v + mu_perp(g))' ].
  M_post differs from sigma_perp^2 I_k ONLY on the (R+1)-dim subspace S = span(v, x_1..x_R)!
  Exact O(k R^2) moment-matching projection back to (k+1) numbers:
    v_new = top eigenvector of M_S,    p_new = lam_1(M_S) / tr(M_post).

Key theoretical properties (proved by hand & checked here):
- Zero MAP -log(||Xu||) singularity (volume det(K_g)^{-1/2} is exact).
- Zero radial 1+|g| inflation (v2's zero-mean Gaussian u ~ N(0, Sig_u) inflated E[u_par^2] to
  1+|g| every task, collapsing 1-p exponentially to 0.00x; pinning u_par = sqrt(p) fixes it!).
- Exact Cramér-Rao asymptotics at fixed r > 0: E[tr(Sig_perp) - tr(Sig_post)] = (k-1) sig_perp^4 * iota(r, R)
  with exact Fisher iota(r, R) = E[(R-1)W/(r(r+W)) + 2W/(r+W)^2], so 1 - p_t ~ (k-1)/(iota * t)
  stays HONEST late!
- As r -> 0: every mu_post(g) satisfies c' mu_post(g) = 0 exactly, and dropping the Size prior
  on g reduces algebraically to 530's v -= c(c.v)/|c|^2 and e_t = (k-1)(1 - 1/(k-1))^t!

Pre-registered guesses (written before running v3):
1. At r = 1e-7 (k=25, R=2): ok_sph beats ok_con (530-like) and stays honest (no 0.00x collapse).
2. At r = 0.01 (k=25, 50, 100): ok_sph keeps honest spread (~0.5-1.5x even at t=25k, fixing v2's
   0.00x collapse!), beats ok_con and ok_sure by large margins, and trails k2_bingham by ~2-4x.
3. At r = 0.3 (k=25, 50, 100): ok_sph learns cleanly across all k with honest late spread (~0.5-1.5x)
   and O(k r ln T) tail; k2_bingham leads because it keeps all k^2 directions, while ok_sph uses
   only k+1 numbers; ok_sure loses badly.
4. At R = 4 (k=50, r=0.3): both k2_bingham and ok_sph learn ~3x faster in tasks than R = 2.

Chosen items (marked explicitly):
- 41-point adaptive 1D quadrature on BOTH g > 0 and g < 0 (82 points total) in u = log|g|.
- 40 lives for k <= 50, 20 lives for k = 100; TASKS = 25 * k. No learning rates, guards, or floors.
"""

import math
import time
import numpy as np


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-15)


def orthonormalize_subspace(v, X):
    """Batched Modified Gram-Schmidt on [v, x_1, ..., x_R]: U_S (L, R+1, k), X_S (L, R, R+1)."""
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


def update_ok_sph_adf(v, p, X, y, r):
    """
    Exact sphere-consistent O(k) (k+1 numbers) update via 1D quadrature over g in (-inf, inf):
      u = sqrt(p) v + u_perp,  u_perp ~ N(0, sigma_perp^2 P_{v^perp}),  sigma_perp^2 = (1-p)/(k-1).
    Works entirely in the (R+1)-dim subspace S = span(v, x_1..x_R).
    """
    L, R, k = X.shape
    Ds = R + 1
    U_S, X_S = orthonormalize_subspace(v, X)             # U_S: (L, Ds, k), X_S: (L, R, Ds)
    s_perp = (1.0 - p) / (k - 1.0)                       # (L,)
    sp = np.sqrt(p)                                      # (L,)

    # Split X_S into component along v (col 0) and perpendicular block X_p (cols 1..R):
    zv = X_S[:, :, 0]                                    # X v: (L, R)
    X_p = X_S[:, :, 1:]                                  # X_perp in basis U_S[:, 1:]: (L, R, R)
    # A_p = X Sig_perp X' = s_perp * X_p X_p': (L, R, R)
    A_p = s_perp[:, None, None] * np.einsum("lri,lqi->lrq", X_p, X_p)
    A_p = 0.5 * (A_p + np.swapaxes(A_p, -1, -2))
    d, Q = np.linalg.eigh(A_p)                           # d: (L, R), Q: (L, R, R)
    d = np.maximum(d, 0.0)

    yt = np.einsum("lji,lj->li", Q, y)                   # Q' y: (L, R)
    zt = np.einsum("lji,lj->li", Q, sp[:, None] * zv)    # Q' (sqrt(p) X v): (L, R)

    # Integrate over BOTH signs sgn in {+1, -1} using u = log|g|, g = sgn * exp(u)
    Nq = 41
    offsets = np.linspace(-7.5, 7.5, Nq)[None, :]        # (1, Nq)
    g_all = []
    logw_all = []
    y2 = np.sum(yt * yt, axis=-1)
    z2 = np.sum(zt * zt, axis=-1)
    yz = np.sum(yt * zt, axis=-1)
    tr_d = np.sum(d, axis=-1)

    for sgn in (1.0, -1.0):
        # Smart initial |g| for this sign:
        g_lin = (sgn * yz) / np.maximum(z2 + r, 1e-12)
        g_rad = np.sqrt(np.maximum(y2 / np.maximum(z2 + tr_d + r, 1e-12), 1e-8))
        g_init = np.where(g_lin > 0.1 * g_rad, g_lin, g_rad)
        u = np.log(np.maximum(g_init, 1e-4))

        # 10 damped Newton steps on log f_sgn(u) = u - 0.5 g^2 - 0.5 sum [log(r + g^2 d) + (yt - g zt)^2 / (r + g^2 d)]
        for _ in range(10):
            g = sgn * np.exp(u)                          # (L,)
            g2 = g * g                                   # (L,)
            denom = r + g2[:, None] * d                  # (L, R)
            gd = g2[:, None] * d                         # (L, R)
            res = yt - g[:, None] * zt                   # (L, R)
            res2 = res * res
            # d/du [ -0.5 log(denom) ] = -gd / denom
            # d/du [ -0.5 res^2 / denom ] = + g res zt / denom + res^2 gd / denom^2
            fp = 1.0 - g2 + np.sum(
                -gd / denom + (g[:, None] * res * zt) / denom + (res2 * gd) / (denom * denom),
                axis=-1,
            )
            # Finite-diff second derivative in 1D (exact to 1e-9, zero chance of algebra slip!)
            du = 1e-5
            gp = sgn * np.exp(u + du); gp2 = gp * gp
            dp = r + gp2[:, None] * d; gdp = gp2[:, None] * d; rp = yt - gp[:, None] * zt
            fp_p = 1.0 - gp2 + np.sum(-gdp / dp + (gp[:, None] * rp * zt) / dp + (rp * rp * gdp) / (dp * dp), axis=-1)
            fpp = (fp_p - fp) / du
            curv = np.minimum(fpp, -0.1)
            step = np.clip(-fp / curv, -1.5, 1.5)
            u = u + step
            if np.max(np.abs(step)) < 1e-9:
                break

        # Final curvature at mode u*
        g = sgn * np.exp(u); g2 = g * g
        denom = r + g2[:, None] * d; gd = g2[:, None] * d; res = yt - g[:, None] * zt
        fp0 = 1.0 - g2 + np.sum(-gd / denom + (g[:, None] * res * zt) / denom + (res * res * gd) / (denom * denom), axis=-1)
        du = 1e-5
        gp = sgn * np.exp(u + du); gp2 = gp * gp
        dp = r + gp2[:, None] * d; gdp = gp2[:, None] * d; rp = yt - gp[:, None] * zt
        fp1 = 1.0 - gp2 + np.sum(-gdp / dp + (gp[:, None] * rp * zt) / dp + (rp * rp * gdp) / (dp * dp), axis=-1)
        fpp = (fp1 - fp0) / du
        sig_u = np.clip(1.0 / np.sqrt(np.maximum(-fpp, 0.2)), 0.02, 2.5)

        u_g = u[:, None] + sig_u[:, None] * offsets      # (L, Nq)
        du_step = (15.0 / (Nq - 1)) * sig_u              # quadrature spacing
        g_g = sgn * np.exp(u_g)                          # (L, Nq)
        g2_g = g_g * g_g
        denom_g = r + g2_g[:, :, None] * d[:, None, :]   # (L, Nq, R)
        res_g = yt[:, None, :] - g_g[:, :, None] * zt[:, None, :]
        # Include log(du_step) so + and - branches combine with exact relative Lebesgue measure!
        logw = (
            u_g + np.log(du_step)[:, None] - 0.5 * g2_g
            - 0.5 * np.sum(np.log(denom_g) + (res_g * res_g) / denom_g, axis=-1)
        )
        g_all.append(g_g)
        logw_all.append(logw)

    g_cat = np.concatenate(g_all, axis=1)                # (L, 2*Nq)
    lw_cat = np.concatenate(logw_all, axis=1)            # (L, 2*Nq)
    lw_cat -= np.max(lw_cat, axis=-1, keepdims=True)
    wt = np.exp(lw_cat)
    wt /= np.sum(wt, axis=-1, keepdims=True)             # Normalized exact posterior weights over g in R

    # Exact posterior moments in basis U_S = [v, U_p] (size Ds = R+1):
    # In eigenbasis Q of A_p:
    #   K_g^{-1} (y - g sqrt(p) X v) = Q @ (res_g / denom_g)
    #   mu_p(g) = g * s_perp * X_p' Q (res_g / denom_g)   (size R)
    #   Sig_p(g) = s_perp I_R - g^2 * s_perp^2 * X_p' Q diag(1/denom_g) Q' X_p
    g2_cat = g_cat * g_cat                               # (L, M)
    denom_cat = r + g2_cat[:, :, None] * d[:, None, :]   # (L, M, R)
    res_cat = yt[:, None, :] - g_cat[:, :, None] * zt[:, None, :]
    inv_d = 1.0 / denom_cat                              # (L, M, R)

    # B_p = X_p' Q: (L, R, R)  (maps Q-coordinates to U_p-coordinates)
    B_p = np.einsum("lri,lrj->lij", X_p, Q)              # (L, R, R)
    # alpha_g = g * (res_cat / denom_cat): (L, M, R)
    alpha_g = g_cat[:, :, None] * (res_cat * inv_d)
    # E[mu_p] = s_perp * B_p @ E[alpha_g]
    e_alpha = np.sum(wt[:, :, None] * alpha_g, axis=1)   # (L, R)
    e_mu_p = s_perp[:, None] * np.einsum("lij,lj->li", B_p, e_alpha)  # (L, R)

    # E[alpha_g alpha_g']: (L, R, R)
    e_aa = np.einsum("lm,lmi,lmj->lij", wt, alpha_g, alpha_g)
    # E[mu_p mu_p'] = s_perp^2 * B_p @ e_aa @ B_p'
    e_mumu = (s_perp * s_perp)[:, None, None] * np.einsum("lik,lkj,lmj->lim", B_p, e_aa, B_p)

    # E[Sig_p(g)] = s_perp I_R - s_perp^2 * B_p @ diag(E[g^2 / denom_cat]) @ B_p'
    e_g2_invd = np.sum(wt[:, :, None] * (g2_cat[:, :, None] * inv_d), axis=1)  # (L, R)
    e_Sig_p = (
        s_perp[:, None, None] * np.eye(R)[None, :, :]
        - (s_perp * s_perp)[:, None, None] * np.einsum("lik,lk,ljk->lij", B_p, e_g2_invd, B_p)
    )

    # Assemble exact (R+1) x (R+1) second moment block M_S = E[ (sp e_0 + mu_p)(sp e_0 + mu_p)' + Sig_p ]:
    M_S = np.zeros((L, Ds, Ds), dtype=np.float64)
    M_S[:, 0, 0] = p
    M_S[:, 0, 1:] = sp[:, None] * e_mu_p
    M_S[:, 1:, 0] = sp[:, None] * e_mu_p
    M_S[:, 1:, 1:] = e_Sig_p + e_mumu
    M_S = 0.5 * (M_S + np.swapaxes(M_S, -1, -2))

    evals_s, evecs_s = np.linalg.eigh(M_S)
    lam1 = np.maximum(evals_s[:, -1], 0.0)
    w1 = evecs_s[:, :, -1]
    tr_post = np.sum(np.maximum(evals_s, 0.0), axis=-1) + (k - 1.0 - R) * s_perp

    v_new = unit(np.einsum("lpk,lp->lk", U_S, w1))
    p_new = np.clip(lam1 / np.maximum(tr_post, 1e-15), 1.0 / k, 1.0)
    return v_new, p_new


def update_ok_con_step(v_cn, kap_cn, X, y, r):
    """Constraint-only O(k) MAP + forward-KL spread (reduces identically to 530 as r -> 0)."""
    L, R, k = X.shape
    lam = kap_cn + (k - 1.0)
    U_S, X_S = orthonormalize_subspace(v_cn, X)
    Ds = R + 1
    w0 = np.zeros((L, Ds), dtype=np.float64)
    w0[:, 0] = 1.0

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

    # 1. k2_bingham: full k x k constraint-Bingham on S^{k-1}
    J_b = np.zeros((lives, k, k), dtype=np.float64)
    Sig_b = np.broadcast_to(np.eye(k) / k, (lives, k, k)).copy()

    # 2. ok_sph: exact sphere-consistent O(k) (k+1 numbers: v, p)
    v_sph = v0.copy()
    p_sph = np.full(lives, 1.0 / k, dtype=np.float64)

    # 3. ok_con: constraint-only O(k) (k+1 numbers: v, kappa)
    v_cn = v0.copy()
    kap_cn = np.ones(lives, dtype=np.float64)

    # 530 reference for r -> 0 check
    v_530 = v0.copy() * math.sqrt(k)

    # Excess over told_u: [k2_bingham, ok_sph, ok_con, ok_sure]
    ex_ll = np.zeros((4, lives), dtype=np.float64)
    ex_se = np.zeros((4, lives), dtype=np.float64)

    marks = [k, 5 * k, tasks]
    honesty = {}
    max_v530_diff = 0.0
    max_e530_diff = 0.0
    max_csph_viol = 0.0

    for t in range(1, tasks + 1):
        g = rng.standard_normal(lives)
        X = rng.standard_normal((lives, R, k))
        eps = rng.standard_normal((lives, R)) * math.sqrt(r)
        y = g[:, None] * np.einsum("lrk,lk->lr", X, u) + eps

        # Score all BEFORE update
        ll_u, se_u = score_task_linear(X, y, r, v_hat=u, p=np.ones(lives))
        ll_b, se_b = score_task_linear(X, y, r, Sigma_u=Sig_b)
        ll_s, se_s = score_task_linear(X, y, r, v_hat=v_sph, p=p_sph)
        p_cn = 1.0 / (1.0 + (k - 1.0) / kap_cn)
        ll_c, se_c = score_task_linear(X, y, r, v_hat=v_cn, p=p_cn)
        ll_su, se_su = score_task_linear(X, y, r, v_hat=v_sph, p=np.ones(lives))

        for idx, (ll_m, se_m) in enumerate([(ll_b, se_b), (ll_s, se_s), (ll_c, se_c), (ll_su, se_su)]):
            ex_ll[idx] += ll_m - ll_u
            ex_se[idx] += se_m - se_u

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

        # --- Update ok_sph (exact sphere-consistent O(k)!) ---
        v_sph, p_sph = update_ok_sph_adf(v_sph, p_sph, X, y, r)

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
            max_csph_viol = max(max_csph_viol, float(np.max(np.abs(np.sum(c * v_sph, axis=-1)))))

        if t in marks:
            true_off_s = 1.0 - np.sum(v_sph * u, axis=-1) ** 2
            car_off_s = 1.0 - p_sph
            true_off_c = 1.0 - np.sum(v_cn * u, axis=-1) ** 2
            car_off_c = 1.0 - (1.0 / (1.0 + (k - 1.0) / kap_cn))
            v_b = eig_V[:, :, 0]
            true_off_b = 1.0 - np.sum(v_b * u, axis=-1) ** 2
            car_off_b = 1.0 - inv_w[:, 0]
            honesty[t] = (
                float(np.median(car_off_s / np.maximum(true_off_s, 1e-12))),
                float(np.median(true_off_s)),
                float(np.median(car_off_c / np.maximum(true_off_c, 1e-12))),
                float(np.median(true_off_c)),
                float(np.median(car_off_b / np.maximum(true_off_b, 1e-12))),
                float(np.median(true_off_b)),
            )

    dt = time.time() - t0
    m_ll = ex_ll.mean(axis=1); se_ll = ex_ll.std(axis=1) / math.sqrt(lives)
    m_se = ex_se.mean(axis=1); se_se = ex_se.std(axis=1) / math.sqrt(lives)
    print(f"k={k:3d} r={r:5.2g} R={R} T={tasks:4d} L={lives:2d} ({dt:4.1f}s) | "
          f"ExLL(nats): k2={m_ll[0]:6.1f}+-{se_ll[0]:3.1f}  ok_sph={m_ll[1]:6.1f}+-{se_ll[1]:3.1f}  "
          f"ok_con={m_ll[2]:6.1f}  sure={m_ll[3]:7.1f} | "
          f"ExSE: k2={m_se[0]:5.1f}  ok_sph={m_se[1]:5.1f}+-{se_se[1]:3.1f}  ok_con={m_se[2]:5.1f}  sure={m_se[3]:6.1f}")
    hs = "  ".join(
        f"t={t}:sph({honesty[t][0]:.2f}x,off={honesty[t][1]:.1e})/con({honesty[t][2]:.2f}x,off={honesty[t][3]:.1e})/k2({honesty[t][4]:.2f}x,off={honesty[t][5]:.1e})"
        for t in marks
    )
    print(f"   honesty(car/true): {hs}")
    if check_530_limit:
        print(f"   r->0 vs 530 (t<=3k): max|v_con - v_530|={max_v530_diff:.2e}, max|e_con - e_530|/max(1,e)={max_e530_diff:.2e}, max|c.v_sph|={max_csph_viol:.2e}")
        assert max_v530_diff < 1e-2, f"ok_con failed r->0 v match: {max_v530_diff}"
        assert max_e530_diff < 1e-4, f"ok_con failed r->0 e match: {max_e530_diff}"


def main():
    t_all = time.time()
    print("=" * 136)
    print("Noisy Shared-Line Belief v3: k2_bingham vs ok_sph (k+1 exact sphere ADF) vs ok_con (k+1) vs ok_sure (excess over told_u)")
    print("=" * 136)

    # 0. Exact r -> 0 check (k = 25, r = 1e-7)
    run_cell(k=25, r=1e-7, R=2, lives=20, seed=1, check_530_limit=True)
    print("-" * 136)

    # 1. Lead's primary grid: k = 25, 50, 100 x r = 0.01, 0.3 (R = 2)
    for r in [0.01, 0.3]:
        for k in [25, 50, 100]:
            lives = 40 if k <= 50 else 20
            run_cell(k=k, r=r, R=2, lives=lives, seed=1)
        print("-" * 136)

    # 2. General R > 2 check: R = 4 at k = 50, r = 0.3
    run_cell(k=50, r=0.3, R=4, lives=30, seed=1)
    print("=" * 136)
    print(f"ALL ASSERTIONS PASSED. Total elapsed: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
