"""
One unbroken life for d > 1 (response to Lead 15c1e1b4 + 560 correction ebc723a9):
  y_t = x_t . (L g_t) + sqrt(r) noise,   g_{t+1} = c g_t + sqrt(1 - c^2) fresh,
  L (k x d) orthonormal for life, x_t ~ N(0, I_k), c and r = 0.1 told, K = d, 16,000 rows,
  200 lives (per 560 so stuck-life counts are reliable).

Compares 8 learners on the EXACT SAME rows against the told-L exact Kalman filter:
  Full-covariance slow shape (O(k^2 d^2)):
    1. full      - ONE joint Gaussian on (g, vec(L)), full O(k^2 d^2) cov, full k*d^2 cross.
    2. full_prod - Identical to full except P_{g, L} = 0 after every row (exact cross ablation).
  Per-input slow shape (Lead's 560 cheap shape, native O(k d^2) memory, O(k d^3) per row):
    3. each      - Per-input R_i = Cov(L_i | g) (k blocks of d x d) + full k*d^2 link K_i = Cov(L_i,g) P_gg^{-1}.
    4. each_diag - Per-input R_i + PSD-safe k*d same-column link K_{i,j,j} = Cov(L_{ij},g_j)/Var(g_j)
                   (drops j != l rotation-gauge cross).
    5. each_inpl - Per-input R_i + PSD-safe d^3 in-plane link (P_par x I_d) K (drops ALL off-plane cross).
  Gauge-preserving linear-in-k shapes (fixes 558's wrong-length bug without O(k^2 d^2) memory):
    6. gauge_k   - O(k*d^2 + d^4): full k*d^2 cross + exact Schur tie + exact d^2 x d^2 on-plane
                   gauge block on col(M) x I_d + per-input w_i Sig on col(M)^perp.
    7. gauge_d3  - O(k*d + d^4): ONLY d^3 in-plane cross + exact d^2 x d^2 on-plane gauge block
                   + per-input w_i Sig on col(M)^perp (same linear-in-k*d order as 546).
  Baseline:
    8. 546       - Exact no_borders_v2.py baseline (independent g and L = M + E, w_i Sig, 4-pass write).

Per-row moment write (exact 2d reduction):
  Given g in R^d, y = g.(L'x) + eps is linear-Gaussian in u = L'x in R^d.
  - d = 1: exact 161-pt 1D grid on [-8, 8].
  - d = 2: belief-state hybrid (no row counter): exact 31x31 2D grid when nonlinearity ratio
    eta = (tr(Sig_{u|g}(P_gg + m_g m_g')) + 2 tr(C P_gg C' P_gg)) / r > 0.15 (early/bimodal),
    Laplace-centered 7x7 Gauss-Hermite (49 pts) when eta <= 0.15 (smooth; < 1e-4 bias).
  - d = 4: belief-state hybrid: defensive antithetic Sobol Laplace-QMC (256 prior + 256 Laplace,
    bounded ratio <= 2) when eta > 0.15, Laplace-centered 3^4=81 Gauss-Hermite when eta <= 0.15
    (checked against 24k QMC ref: bias ~ 1e-5 late, 1e-4 early).
  Propagating (g, u) posterior moments back to (g, L) by linear regression is exact.

Pre-registered guesses (written before running):
1. At c = 0.99 and 0.999, full and each both slash growth/ln n from 546's 4-10x over d(k-d)/2
   down toward ~1.1-1.8x (20-30 vs 18 at d=2; 38-58 vs 32 at d=4), while full_prod and 546 stay
   3-8x above the floor and severely overconfident on claimed/true plane error.
2. Per 560, at c = 0.9 (and possibly 0.99), each has FAR FEWER stuck lives (terr > 0.1) than full,
   while each may hold a slightly drifted length (|M|^2/d != 1, as in 558 at d=1) unless protected
   by the on-plane gauge block (gauge_k).
3. Cutting k*d^2 cross (on each):
   - each_diag (k*d cross) trails each at c >= 0.99 (especially d=4) because dropping j != l breaks
     SO(d) rotation-gauge links between columns.
   - each_inpl (d^3 cross, independent of k) retains most of each's late /ln n gain once col(M)
     aligns with U, because all GL(d) gauge uncertainty delta L = M Delta lies in col(M).
4. gauge_k (O(k*d^2 + d^4)) fixes 558's wrong-length drift at d=1,2,4 while closely matching full
   on late growth and having fewer stuck lives than full.

Usage: python fast_slow_plane_v1.py <d> <c> [lives]
Chosen items (marked explicitly):
- Quadrature switch threshold eta = 0.15, fixed Sobol seeds (42, 43) for d=4 defensive QMC,
  Laplace inflation 1.05 (GH) / 1.15 (QMC), 4 damped Gauss-Newton steps.
- Starting belief: M_0 = orth(randn(k, d)) * sqrt(d / k) (same start as 546), prior P_LL = ((1 - d/k)/k) I.
- No learning rates, no schedules, no windows.
"""

import math
import sys
import time
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.stats import norm
from scipy.stats.qmc import Sobol


T = lambda A: np.swapaxes(A, -1, -2)
tr = lambda A: np.trace(A, axis1=-2, axis2=-1)
orth = lambda A: np.linalg.qr(A)[0]
mv = lambda A, b: np.einsum("...ij,...j->...i", A, b)
dot = lambda p, q: (p * q).sum(-1)
out = lambda p, q: p[..., :, None] * q[..., None, :]


# ---------------------------------------------------------------------------
# Quadrature nodes & exact/hybrid moment integrators for (g, u) | y
# ---------------------------------------------------------------------------

def make_grid_1d(n1=161, lim=8.0):
    z1 = np.linspace(-lim, lim, n1)
    dz = z1[1] - z1[0]
    Z = z1[:, None]
    log_base = -0.5 * (z1 * z1) - 0.5 * math.log(2.0 * math.pi) + math.log(dz)
    return Z, log_base


def make_grid_2d(n1=31, lim=6.5):
    z1 = np.linspace(-lim, lim, n1)
    dz = z1[1] - z1[0]
    g1, g2 = np.meshgrid(z1, z1, indexing="ij")
    Z = np.stack([g1.ravel(), g2.ravel()], axis=-1)
    log_base = -0.5 * np.sum(Z * Z, axis=-1) - math.log(2.0 * math.pi) + 2.0 * math.log(dz)
    return Z, log_base


def make_gh_nd(d, deg):
    z1, w1 = hermegauss(deg)
    w1 = w1 / math.sqrt(2.0 * math.pi)
    grids = np.meshgrid(*([z1] * d), indexing="ij")
    wgrids = np.meshgrid(*([w1] * d), indexing="ij")
    Z = np.stack([g.ravel() for g in grids], axis=-1)
    W = np.ones(Z.shape[0])
    for wg in wgrids:
        W *= wg.ravel()
    log_gh_corr = np.log(W) + 0.5 * np.sum(Z * Z, axis=-1) + 0.5 * d * math.log(2.0 * math.pi)
    return Z, log_gh_corr


def make_antithetic_sobol(d, n_total_pow2, seed=42):
    eng = Sobol(d=d, scramble=True, seed=seed)
    u = np.clip(eng.random(n_total_pow2 // 2), 1e-6, 1.0 - 1e-6)
    z = norm.ppf(u)
    return np.concatenate([z, -z], axis=0)


def _cond_u_given_g(Pgg, Pgu, Puu):
    d = Pgg.shape[-1]
    eye_d = np.eye(d)
    Pgg_s = 0.5 * (Pgg + T(Pgg)) + 1e-12 * eye_d
    Lg0 = np.linalg.cholesky(Pgg_s)
    Pgg_inv = np.linalg.inv(Pgg_s)
    C = T(Pgu) @ Pgg_inv
    Sig_ug = 0.5 * ((Puu - C @ Pgu) + T(Puu - C @ Pgu))
    ew, eV = np.linalg.eigh(Sig_ug)
    Sig_ug = (eV * np.maximum(ew, 0.0)[..., None, :]) @ T(eV)
    return Pgg_s, Lg0, Pgg_inv, C, Sig_ug


def _laplace_mode(mg, mu_u, Pgg_inv, C, Sig_ug, y, r, n_iter=4):
    d = mg.shape[-1]
    eye_d = np.eye(d)
    g = mg.copy()
    for _ in range(n_iter):
        dg = g - mg
        a = mu_u + mv(C, dg)
        Sg = mv(Sig_ug, g)
        v = np.maximum(dot(g, Sg) + r, 1e-12)
        e = y - dot(g, a)
        grad_f = a + mv(T(C), g)
        grad = (
            -mv(Pgg_inv, dg)
            + (e / v)[..., None] * grad_f
            - ((1.0 / v - (e * e) / (v * v))[..., None]) * Sg
        )
        H = Pgg_inv + out(grad_f, grad_f) / v[..., None, None] + 2.0 * out(Sg, Sg) / (v * v)[..., None, None]
        H = 0.5 * (H + T(H)) + 1e-10 * eye_d
        step = np.linalg.solve(H, grad[..., None])[..., 0]
        sn = np.linalg.norm(step, axis=-1, keepdims=True)
        g = g + step * np.minimum(1.0, 2.0 / np.maximum(sn, 1e-12))
    return g, np.linalg.inv(H)


def _moments_from_weights(G, A, Sg, v, e, Sig_ug, lw):
    d = G.shape[-1]
    top = np.max(lw, axis=-1, keepdims=True)
    W = np.exp(lw - top)
    tot = np.sum(W, axis=-1, keepdims=True)
    W /= tot
    log_py = (top + np.log(tot))[..., 0]

    ug = A + (e / v)[..., None] * Sg
    g1 = np.sum(W[..., None] * G, axis=-2)
    u1 = np.sum(W[..., None] * ug, axis=-2)
    Dg = G - g1[..., None, :]
    Du = ug - u1[..., None, :]

    WDg = W[..., None] * Dg
    Qgg = T(WDg) @ Dg
    Qgu = T(WDg) @ Du
    Quu = T(W[..., None] * Du) @ Du + Sig_ug - T((W / v)[..., None] * Sg) @ Sg

    Q_new = np.empty(G.shape[:-2] + (2 * d, 2 * d), dtype=np.float64)
    Q_new[..., :d, :d] = Qgg
    Q_new[..., :d, d:] = Qgu
    Q_new[..., d:, :d] = T(Qgu)
    Q_new[..., d:, d:] = Quu
    return log_py, g1, u1, 0.5 * (Q_new + T(Q_new))


def exact_moments_grid_core(mg, mu_u, Lg0, C, Sig_ug, y, r, Z_grid, log_base):
    dg = Z_grid @ T(Lg0)
    G = mg[..., None, :] + dg
    A = mu_u[..., None, :] + dg @ T(C)
    Sg = G @ T(Sig_ug)
    v = np.maximum(np.sum(G * Sg, axis=-1) + r, 1e-15)
    e = y[..., None] - np.sum(G * A, axis=-1)
    lw = log_base - 0.5 * (np.log(2.0 * math.pi * v) + (e * e) / v)
    return _moments_from_weights(G, A, Sg, v, e, Sig_ug, lw)


def moments_laplace_gh_core(mg, mu_u, Lg0, Pgg_inv, C, Sig_ug, y, r, Z_gh, log_gh_corr, inflate=1.05):
    d = mg.shape[-1]
    eye_d = np.eye(d)
    ld0 = 2.0 * np.sum(np.log(np.diagonal(Lg0, axis1=-2, axis2=-1)), axis=-1)
    g, S_lap = _laplace_mode(mg, mu_u, Pgg_inv, C, Sig_ug, y, r)
    Sp = 0.5 * (inflate * S_lap + T(inflate * S_lap)) + 1e-12 * eye_d
    Lg1 = np.linalg.cholesky(Sp)
    ld1 = 2.0 * np.sum(np.log(np.diagonal(Lg1, axis1=-2, axis2=-1)), axis=-1)

    G = g[..., None, :] + Z_gh @ T(Lg1)
    dg0 = G - mg[..., None, :]
    lp0 = -0.5 * d * math.log(2.0 * math.pi) - 0.5 * ld0[..., None] - 0.5 * np.sum((dg0 @ Pgg_inv) * dg0, axis=-1)
    A = mu_u[..., None, :] + dg0 @ T(C)
    Sg = G @ T(Sig_ug)
    v = np.maximum(np.sum(G * Sg, axis=-1) + r, 1e-15)
    e = y[..., None] - np.sum(G * A, axis=-1)
    ll_y = -0.5 * (np.log(2.0 * math.pi * v) + (e * e) / v)
    lw = log_gh_corr + 0.5 * ld1[..., None] + lp0 + ll_y
    return _moments_from_weights(G, A, Sg, v, e, Sig_ug, lw)


def moments_laplace_qmc_core(mg, mu_u, Lg0, Pgg_inv, C, Sig_ug, y, r, Z0, Z1, inflate=1.15):
    d = mg.shape[-1]
    eye_d = np.eye(d)
    ld0 = 2.0 * np.sum(np.log(np.diagonal(Lg0, axis1=-2, axis2=-1)), axis=-1)
    g, S_lap = _laplace_mode(mg, mu_u, Pgg_inv, C, Sig_ug, y, r)
    Sp = 0.5 * (inflate * S_lap + T(inflate * S_lap)) + 1e-12 * eye_d
    Lg1 = np.linalg.cholesky(Sp)
    ld1 = 2.0 * np.sum(np.log(np.diagonal(Lg1, axis1=-2, axis2=-1)), axis=-1)
    S1_inv = np.linalg.inv(Sp)

    G = np.concatenate([mg[..., None, :] + Z0 @ T(Lg0), g[..., None, :] + Z1 @ T(Lg1)], axis=-2)
    M0, M1 = Z0.shape[0], Z1.shape[0]
    M_tot = M0 + M1
    w0 = M0 / M_tot

    dg0 = G - mg[..., None, :]
    dg1 = G - g[..., None, :]
    c0 = -0.5 * d * math.log(2.0 * math.pi)
    lp0 = c0 - 0.5 * ld0[..., None] - 0.5 * np.sum((dg0 @ Pgg_inv) * dg0, axis=-1)
    lp1 = c0 - 0.5 * ld1[..., None] - 0.5 * np.sum((dg1 @ S1_inv) * dg1, axis=-1)
    lm = np.maximum(lp0, lp1)
    lq = lm + np.log(w0 * np.exp(lp0 - lm) + (1.0 - w0) * np.exp(lp1 - lm))

    A = mu_u[..., None, :] + dg0 @ T(C)
    Sg = G @ T(Sig_ug)
    v = np.maximum(np.sum(G * Sg, axis=-1) + r, 1e-15)
    e = y[..., None] - np.sum(G * A, axis=-1)
    ll_y = -0.5 * (np.log(2.0 * math.pi * v) + (e * e) / v)
    lw = (lp0 - lq) + ll_y - math.log(M_tot)
    return _moments_from_weights(G, A, Sg, v, e, Sig_ug, lw)


class MomentIntegrator:
    """Belief-state hybrid integrator (exact 1D grid for d=1; hybrid grid/QMC + Laplace-GH for d>=2)."""
    def __init__(self, d, eta_thresh=0.15):
        self.d = d
        self.eta_thresh = eta_thresh
        if d == 1:
            self.Z1d, self.lb1d = make_grid_1d(161, 8.0)
        elif d == 2:
            self.Z2d, self.lb2d = make_grid_2d(31, 6.5)
            self.Zgh, self.lgc = make_gh_nd(2, 7)
        else:
            self.Z0 = make_antithetic_sobol(d, 256, seed=42)
            self.Z1 = make_antithetic_sobol(d, 256, seed=43)
            self.Zgh, self.lgc = make_gh_nd(d, 3)

    def __call__(self, mg, mu_u, Pgg, Pgu, Puu, y, r):
        """Accepts arbitrary batch shape (..., d)."""
        orig_shape = mg.shape[:-1]
        d = self.d
        B = int(np.prod(orig_shape))
        mg_f = mg.reshape(B, d)
        mu_f = mu_u.reshape(B, d)
        Pgg_f = Pgg.reshape(B, d, d)
        Pgu_f = Pgu.reshape(B, d, d)
        Puu_f = Puu.reshape(B, d, d)
        y_f = np.broadcast_to(y, orig_shape).reshape(B)

        Pgg_s, Lg0, Pgg_inv, C, Sig_ug = _cond_u_given_g(Pgg_f, Pgu_f, Puu_f)
        if d == 1:
            lp, g1, u1, Qn = exact_moments_grid_core(mg_f, mu_f, Lg0, C, Sig_ug, y_f, r, self.Z1d, self.lb1d)
        else:
            # Pure belief-state nonlinearity ratio eta (zero row counter!)
            CP = C @ Pgg_s
            eta = (
                tr(Sig_ug @ (Pgg_s + out(mg_f, mg_f)))
                + 2.0 * tr(CP @ T(CP))
            ) / r
            nonlin = eta > self.eta_thresh
            if np.all(nonlin):
                if d == 2:
                    lp, g1, u1, Qn = exact_moments_grid_core(mg_f, mu_f, Lg0, C, Sig_ug, y_f, r, self.Z2d, self.lb2d)
                else:
                    lp, g1, u1, Qn = moments_laplace_qmc_core(mg_f, mu_f, Lg0, Pgg_inv, C, Sig_ug, y_f, r, self.Z0, self.Z1)
            elif not np.any(nonlin):
                lp, g1, u1, Qn = moments_laplace_gh_core(mg_f, mu_f, Lg0, Pgg_inv, C, Sig_ug, y_f, r, self.Zgh, self.lgc)
            else:
                lp = np.empty(B, dtype=np.float64)
                g1 = np.empty((B, d), dtype=np.float64)
                u1 = np.empty((B, d), dtype=np.float64)
                Qn = np.empty((B, 2 * d, 2 * d), dtype=np.float64)
                idx_nl = np.where(nonlin)[0]
                idx_sm = np.where(~nonlin)[0]
                if d == 2:
                    lp[idx_nl], g1[idx_nl], u1[idx_nl], Qn[idx_nl] = exact_moments_grid_core(
                        mg_f[idx_nl], mu_f[idx_nl], Lg0[idx_nl], C[idx_nl], Sig_ug[idx_nl], y_f[idx_nl], r, self.Z2d, self.lb2d
                    )
                else:
                    lp[idx_nl], g1[idx_nl], u1[idx_nl], Qn[idx_nl] = moments_laplace_qmc_core(
                        mg_f[idx_nl], mu_f[idx_nl], Lg0[idx_nl], Pgg_inv[idx_nl], C[idx_nl], Sig_ug[idx_nl], y_f[idx_nl], r, self.Z0, self.Z1
                    )
                lp[idx_sm], g1[idx_sm], u1[idx_sm], Qn[idx_sm] = moments_laplace_gh_core(
                    mg_f[idx_sm], mu_f[idx_sm], Lg0[idx_sm], Pgg_inv[idx_sm], C[idx_sm], Sig_ug[idx_sm], y_f[idx_sm], r, self.Zgh, self.lgc
                )
        return (
            lp.reshape(orig_shape),
            g1.reshape(orig_shape + (d,)),
            u1.reshape(orig_shape + (d,)),
            Qn.reshape(orig_shape + (2 * d, 2 * d)),
        )


# ---------------------------------------------------------------------------
# Native O(k d^2)-memory, O(k d^3)-flop per-input shape ("each" + cross cuts)
# ---------------------------------------------------------------------------

def each_step_and_drift(mg, Pgg, M, K, R, x, y, r, c, integrator, cross_mode="full"):
    """
    Exact native O(k d^2) step + drift for per-input conditional covariance shape:
      L_i | g ~ N(M_i + K_i (g - mg), R_i), independent across i=1..k given g.
    Shapes: mg (L, d), Pgg (L, d, d), M (L, k, d), K (L, k, d, d), R (L, k, d, d).
    cross_mode in {"full", "diag", "inplane"}.
    """
    L, k, d = M.shape
    eye_d = np.eye(d)

    # 1. Exact joint law of (g, u = sum_i x_i L_i)
    mu_u = np.einsum("lij,li->lj", M, x)                             # (L, d)
    C = np.einsum("likj,li->lkj", K, x)                              # (L, d, d) = P_ug P_gg^{-1}
    Pgu = Pgg @ T(C)                                                 # (L, d, d)
    Sig_ug = np.einsum("likj,li->lkj", R, x * x)                     # (L, d, d) = sum_i x_i^2 R_i
    Sig_ug = 0.5 * (Sig_ug + T(Sig_ug))
    Puu = Sig_ug + C @ Pgu

    # 2. Exact/hybrid moments of (g, u) | y
    log_py, g1, u1, Qn = integrator(mg, mu_u, Pgg, Pgu, Puu, y, r)

    # 3. Transform (g, u) moments to orthogonal (g, e_u = u - mu_u - C(g - mg))
    dg = g1 - mg                                                     # (L, d)
    de = (u1 - mu_u) - mv(C, dg)                                     # (L, d)
    Qgg = Qn[:, :d, :d]
    Qgu = Qn[:, :d, d:]
    Quu = Qn[:, d:, d:]
    Qge = Qgu - Qgg @ T(C)                                           # (L, d, d)
    Qeg = T(Qge)
    Qee = Quu - C @ Qgu - T(Qgu) @ T(C) + C @ Qgg @ T(C)
    Qee = 0.5 * (Qee + T(Qee))

    # 4. Exact per-input regression update via Schur identity (O(k d^3), zero (L,k,d,d) eigh!)
    Sig_inv = np.linalg.inv(Sig_ug + 1e-14 * eye_d)                  # (L, d, d)
    A = (R * x[:, :, None, None]) @ Sig_inv[:, None]                 # (L, k, d, d)

    M_new = M + np.einsum("likj,lj->lik", K, dg) + np.einsum("likj,lj->lik", A, de)

    # P_{L_i, g}^{new} = K_i Qgg + A_i Qeg
    PLg_new = K @ Qgg[:, None] + A @ Qeg[:, None]                    # (L, k, d, d)
    Qgg_s = 0.5 * (Qgg + T(Qgg)) + 1e-12 * eye_d
    Qgg_inv = np.linalg.inv(Qgg_s)
    K_new = PLg_new @ Qgg_inv[:, None]                               # (L, k, d, d)

    # Exact Schur identity: Cov(L_i | g, y) = R_i - A_i (Sig_ug - S_{e|g}) A_i',
    # where S_{e|g} = Qee - Qeg Qgg^{-1} Qge >= 0 (only L tiny d x d eigh clamps, not L*k!).
    S_eg = Qee - Qeg @ Qgg_inv @ Qge
    S_eg = 0.5 * (S_eg + T(S_eg))
    es, Vs = np.linalg.eigh(S_eg)
    S_eg = (Vs * np.maximum(es, 0.0)[..., None, :]) @ T(Vs)
    dSig = Sig_ug - S_eg                                             # (L, d, d)
    R_new = R - A @ dSig[:, None] @ T(A)
    R_new = 0.5 * (R_new + T(R_new))

    # 5. Optional PSD-safe cross cut (before drift)
    if cross_mode == "diag":
        var_g = np.maximum(np.diagonal(Qgg_s, axis1=-2, axis2=-1), 1e-15)  # (L, d)
        diag_cov = np.diagonal(PLg_new, axis1=-2, axis2=-1)                # (L, k, d)
        K_proj = np.zeros_like(K_new)
        idx = np.arange(d)
        K_proj[:, :, idx, idx] = diag_cov / var_g[:, None, :]
        dK = K_new - K_proj
        R_new = R_new + dK @ Qgg_s[:, None] @ T(dK)
        K_new = K_proj
    elif cross_mode == "inplane":
        Q_M = orth(M_new)                                            # (L, k, d)
        K_flat = K_new.reshape(L, k, d * d)
        K_par = (Q_M @ (T(Q_M) @ K_flat)).reshape(L, k, d, d)
        K_perp = K_new - K_par
        R_new = R_new + K_perp @ Qgg_s[:, None] @ T(K_perp)
        K_new = K_par

    # 6. Exact drift g <- c g + sqrt(1 - c^2) fresh:
    # P_{L_i, L_i} = R_i + K_i Qgg K_i' stays unchanged; P_{L_i, g} <- c K_i Qgg;
    # Pgg_d = c^2 Qgg + (1 - c^2) I; K_d = c K_i Qgg Pgg_d^{-1};
    # R_d = R_i + K_i (Qgg - c^2 Qgg Pgg_d^{-1} Qgg) K_i'
    mg_d = c * g1
    Pgg_d = c * c * Qgg_s + (1.0 - c * c) * eye_d
    Pgg_d = 0.5 * (Pgg_d + T(Pgg_d))
    Pgg_d_inv = np.linalg.inv(Pgg_d)
    Q_to_d = Qgg_s @ Pgg_d_inv                                       # (L, d, d)
    K_d = c * (K_new @ Q_to_d[:, None])
    dQ_drift = Qgg_s - (c * c) * (Q_to_d @ Qgg_s)
    dQ_drift = 0.5 * (dQ_drift + T(dQ_drift))
    R_d = R_new + K_new @ dQ_drift[:, None] @ T(K_new)
    R_d = 0.5 * (R_d + T(R_d))
    return log_py, mg_d, Pgg_d, M_new, K_d, R_d


def each_plane_err_and_claimed(M, Pgg, K, R, U):
    """Exact basis-free true and claimed plane error for native O(k d^2) per-input state."""
    L, k, d = M.shape
    Q_M = orth(M)
    true_err = d - np.sum((T(Q_M) @ U) ** 2, axis=(-1, -2))
    P_perp = np.eye(k)[None] - Q_M @ T(Q_M)
    MtM_inv = np.linalg.inv(T(M) @ M + 1e-12 * np.eye(d))
    # Term 1: tie = K Pgg K' -> tr((P_perp x MtM_inv) K Pgg K') = sum_i tr(MtM_inv (K_perp_i Pgg K_perp_i'))
    K_perp = (P_perp @ K.reshape(L, k, d * d)).reshape(L, k, d, d)
    tie_diag = K_perp @ Pgg[:, None] @ T(K_perp)                     # (L, k, d, d)
    c_tie = np.einsum("lbc,licb->l", MtM_inv, tie_diag)
    # Term 2: block_diag(R_i) -> sum_i (P_perp)_{ii} tr(MtM_inv R_i)
    p_diag = np.diagonal(P_perp, axis1=-2, axis2=-1)                 # (L, k)
    c_R = np.einsum("li,lbc,licb->l", p_diag, MtM_inv, R)
    return true_err, c_tie + c_R


# ---------------------------------------------------------------------------
# Full-matrix projections (gauge_k, gauge_d3) & basis-free plane metric
# ---------------------------------------------------------------------------

def project_cross_psd(P_gg, P_Lg, P_LL, K_proj):
    KPgg = K_proj @ P_gg
    KPgL = K_proj @ T(P_Lg)
    KPggKt = KPgg @ T(K_proj)
    Sigma_eps = 0.5 * ((P_LL - KPgL - T(KPgL) + KPggKt) + T(P_LL - KPgL - T(KPgL) + KPggKt))
    return KPgg, 0.5 * ((KPggKt + Sigma_eps) + T(KPggKt + Sigma_eps))


def project_inplane_cross(M, P_gg, P_Lg, P_LL):
    L, k, d = M.shape
    Q_M = orth(M)
    P_gg_inv = np.linalg.inv(0.5 * (P_gg + T(P_gg)) + 1e-12 * np.eye(d))
    PLg_par = (Q_M @ (T(Q_M) @ P_Lg.reshape(L, k, d * d))).reshape(L, k * d, d)
    K_par = PLg_par @ P_gg_inv
    return project_cross_psd(P_gg, P_Lg, P_LL, K_par)


def project_cheap_gauge(M, P_gg, P_Lg, P_LL):
    """
    Linear-in-k O(k d^2 + d^4) projection preserving exact Schur tie, exact d^2 x d^2 on-plane
    gauge block on col(M) x I_d (fixes 558 wrong-length drift), and per-input w_i Sig on col(M)^perp.
    """
    L, k, d = M.shape
    eye_d = np.eye(d)
    P_gg_inv = np.linalg.inv(0.5 * (P_gg + T(P_gg)) + 1e-12 * eye_d)
    tie = P_Lg @ P_gg_inv @ T(P_Lg)
    R = 0.5 * ((P_LL - tie) + T(P_LL - tie))

    Q_M = orth(M)
    P_perp = np.eye(k)[None] - Q_M @ T(Q_M)

    # (a) Exact on-plane d^2 x d^2 gauge block via 2 BLAS matmuls
    tmp_l = (T(Q_M) @ R.reshape(L, k, d * k * d)).reshape(L, d * d, k, d)
    tmp_r = (np.swapaxes(tmp_l, -2, -1).reshape(L, d * d * d, k) @ Q_M).reshape(L, d, d, d, d)
    R_par = np.swapaxes(tmp_r, -2, -1).reshape(L, d * d, d * d)
    R_par = 0.5 * (R_par + T(R_par))
    ep, Vp = np.linalg.eigh(R_par)
    R_par = (Vp * np.maximum(ep, 0.0)[..., None, :]) @ T(Vp)

    lift_l = (Q_M @ R_par.reshape(L, d, d * d * d)).reshape(L, k * d, d, d)
    lift_r = (np.swapaxes(lift_l, -2, -1).reshape(L, k * d * d, d) @ T(Q_M)).reshape(L, k, d, d, k)
    R_on = np.swapaxes(lift_r, -2, -1).reshape(L, k * d, k * d)

    # (b) Off-plane per-input w_i Sig on P_perp
    RP = (P_perp @ R.reshape(L, k, d * k * d)).reshape(L, k, d, k, d)
    C_diag = (np.swapaxes(RP, -2, -1) @ P_perp[:, :, None, :, None])[..., 0]
    C_diag = 0.5 * (C_diag + T(C_diag))
    ec, Vc = np.linalg.eigh(C_diag)
    C_diag = (Vc * np.maximum(ec, 0.0)[..., None, :]) @ T(Vc)

    Sig = np.mean(C_diag, axis=1)
    es, Vs = np.linalg.eigh(0.5 * (Sig + T(Sig)))
    Sig = (Vs * np.maximum(es, 1e-12 * np.maximum(es[:, -1:], 1e-15))[:, None, :]) @ T(Vs)
    for _ in range(2):
        Sig_inv = np.linalg.inv(Sig)
        w = np.maximum(np.einsum("lbc,licb->li", Sig_inv, C_diag) / d, 1e-15)
        Sig = np.mean(C_diag / w[:, :, None, None], axis=1)
        es, Vs = np.linalg.eigh(0.5 * (Sig + T(Sig)))
        Sig = (Vs * np.maximum(es, 1e-12 * np.maximum(es[:, -1:], 1e-15))[:, None, :]) @ T(Vs)

    W_perp = (P_perp * w[:, None, :]) @ P_perp
    R_off = (W_perp[:, :, None, :, None] * Sig[:, None, :, None, :]).reshape(L, k * d, k * d)
    P_LL_new = tie + R_on + R_off
    return 0.5 * (P_LL_new + T(P_LL_new))


def plane_err_and_claimed(M, P_LL, U):
    L, k, d = M.shape
    Q_M = orth(M)
    true_err = d - np.sum((T(Q_M) @ U) ** 2, axis=(-1, -2))
    P_perp = np.eye(k)[None] - Q_M @ T(Q_M)
    MtM_inv = np.linalg.inv(T(M) @ M + 1e-12 * np.eye(d))
    P4 = P_LL.reshape(L, k, d, k, d)
    claimed = np.einsum("lij,lbc,libjc->l", P_perp, MtM_inv, P4, optimize=True)
    return true_err, claimed


# ---------------------------------------------------------------------------
# Startup mathematical assertions (hybrid integrator, native each, PSD, GL(d))
# ---------------------------------------------------------------------------

def run_startup_assertions():
    rng = np.random.default_rng(7)
    L, k, d = 8, 10, 2

    # 1. Hybrid integrator vs 101x101 ground truth at d=2 (both early nonlin & late smooth!)
    Z101, lb101 = make_grid_2d(101, 7.5)
    integ2 = MomentIntegrator(2, eta_thresh=0.15)
    for puu_s, pgg_s in [(0.5, 0.5), (0.004, 0.08)]:
        mg = rng.standard_normal((L, d)) * 0.6
        mu_u = rng.standard_normal((L, d)) * 1.0
        Ag = rng.standard_normal((L, d, d)) * math.sqrt(pgg_s / d)
        Au = rng.standard_normal((L, d, d)) * math.sqrt(puu_s / d)
        Pgg = Ag @ T(Ag) + 0.3 * pgg_s * np.eye(d)
        Puu = Au @ T(Au) + 0.3 * puu_s * np.eye(d)
        Lg, Lu = np.linalg.cholesky(Pgg), np.linalg.cholesky(Puu)
        Pgu = Lg @ (rng.standard_normal((L, d, d)) * 0.2) @ T(Lu)
        y = np.sum((mg + mv(Lg, rng.standard_normal((L, d)))) * mu_u, axis=-1) + math.sqrt(0.1) * rng.standard_normal(L)
        _, Lg0, _, C, Sig_ug = _cond_u_given_g(Pgg, Pgu, Puu)
        lp_ref, g_ref, u_ref, Q_ref = exact_moments_grid_core(mg, mu_u, Lg0, C, Sig_ug, y, 0.1, Z101, lb101)
        lp_hy, g_hy, u_hy, Q_hy = integ2(mg, mu_u, Pgg, Pgu, Puu, y, 0.1)
        assert np.max(np.abs(lp_hy - lp_ref)) < 2e-3, f"lp err {np.max(np.abs(lp_hy - lp_ref))}"
        assert max(np.max(np.abs(g_hy - g_ref)), np.max(np.abs(u_hy - u_ref))) < 3e-3
        assert np.max(np.abs(Q_hy - Q_ref)) < 3e-3

    # 2. Native O(k d^2) each_step_and_drift == full-matrix update + block-diag Schur projection + drift to < 1e-11!
    N = d + k * d
    Pgg = rng.standard_normal((L, d, d)) * 0.3
    Pgg = Pgg @ T(Pgg) + 0.2 * np.eye(d)
    K_init = rng.standard_normal((L, k, d, d)) * 0.2
    R_init = rng.standard_normal((L, k, d, d)) * 0.2
    R_init = R_init @ T(R_init) + 0.05 * np.eye(d)
    mg = rng.standard_normal((L, d)) * 0.5
    M = rng.standard_normal((L, k, d)) * 0.5
    U = orth(rng.standard_normal((L, k, d)))
    x = rng.standard_normal((L, k))
    y = rng.standard_normal(L)

    # Assemble equivalent full P
    PLg_full = (K_init @ Pgg[:, None]).reshape(L, k * d, d)
    PLL_full = PLg_full @ np.linalg.inv(Pgg) @ T(PLg_full)
    for i in range(k):
        PLL_full[:, i * d:(i + 1) * d, i * d:(i + 1) * d] += R_init[:, i]
    P_full = np.zeros((L, N, N))
    P_full[:, :d, :d] = Pgg
    P_full[:, d:, :d] = PLg_full
    P_full[:, :d, d:] = T(PLg_full)
    P_full[:, d:, d:] = PLL_full

    # Check claimed plane error identity to < 1e-12
    te_f, ce_f = plane_err_and_claimed(M, PLL_full, U)
    te_e, ce_e = each_plane_err_and_claimed(M, Pgg, K_init, R_init, U)
    assert np.max(np.abs(te_f - te_e)) < 1e-12 and np.max(np.abs(ce_f - ce_e)) < 1e-12

    # Step native each vs full + block-diag projection
    lp_e, mg_e, Pgg_e, M_e, K_e, R_e = each_step_and_drift(mg, Pgg, M, K_init, R_init, x, y, 0.1, 0.99, integ2, "full")
    mu_u = np.einsum("lij,li->lj", M, x)
    Pug = np.einsum("likj,li->lkj", PLg_full.reshape(L, k, d, d), x)
    Pgu = T(Pug)
    PLu = np.einsum("lpkj,lk->lpj", PLL_full.reshape(L, k * d, k, d), x)
    Puu = np.einsum("likj,li->lkj", PLu.reshape(L, k, d, d), x)
    lp_f, g1, u1, Qn = integ2(mg, mu_u, Pgg, Pgu, Puu, y, 0.1)
    Q_old = np.zeros((L, 2 * d, 2 * d))
    Q_old[:, :d, :d], Q_old[:, :d, d:], Q_old[:, d:, :d], Q_old[:, d:, d:] = Pgg, Pgu, Pug, Puu
    C_zw = np.zeros((L, N, 2 * d))
    C_zw[:, :d, :d], C_zw[:, :d, d:], C_zw[:, d:, :d], C_zw[:, d:, d:] = Pgg, Pgu, PLg_full, PLu
    B = C_zw @ np.linalg.inv(Q_old + 1e-12 * np.eye(2 * d))
    mu_f = np.concatenate([mg, M.reshape(L, k * d)], axis=-1) + (B @ np.concatenate([g1 - mg, u1 - mu_u], axis=-1)[..., None])[..., 0]
    Pf = P_full - B @ (Q_old - Qn) @ T(B)
    Pf = 0.5 * (Pf + T(Pf))
    # Drift full, then apply post-drift block-diag Schur projection (matching native O(k d^2) closure)
    mu_f[:, :d] *= 0.99
    Pf[:, :d, :] *= 0.99
    Pf[:, :, :d] *= 0.99
    Pf[:, np.arange(d), np.arange(d)] += 1.0 - 0.99 ** 2
    tie_f = Pf[:, d:, :d] @ np.linalg.inv(Pf[:, :d, :d]) @ Pf[:, :d, d:]
    Rf = Pf[:, d:, d:] - tie_f
    Rf_bd = np.zeros_like(Rf)
    for i in range(k):
        Rf_bd[:, i * d:(i + 1) * d, i * d:(i + 1) * d] = Rf[:, i * d:(i + 1) * d, i * d:(i + 1) * d]
    Pf[:, d:, d:] = tie_f + Rf_bd
    # Reconstruct full P from native each output and compare!
    PLg_e = (K_e @ Pgg_e[:, None]).reshape(L, k * d, d)
    PLL_e = PLg_e @ np.linalg.inv(Pgg_e) @ T(PLg_e)
    for i in range(k):
        PLL_e[:, i * d:(i + 1) * d, i * d:(i + 1) * d] += R_e[:, i]
    assert np.max(np.abs(lp_e - lp_f)) < 1e-11
    assert np.max(np.abs(mg_e - mu_f[:, :d])) < 1e-11
    assert np.max(np.abs(M_e.reshape(L, k * d) - mu_f[:, d:])) < 1e-11
    assert np.max(np.abs(Pgg_e - Pf[:, :d, :d])) < 1e-11
    assert np.max(np.abs(PLg_e - Pf[:, d:, :d])) < 1e-11
    assert np.max(np.abs(PLL_e - Pf[:, d:, d:])) < 1e-11

    # 3. cheap_gauge PSD + exact on-plane block + GL(d) invariance of plane metric
    Bmat = rng.standard_normal((L, N, N)) * 0.3
    P_arb = Bmat @ T(Bmat) + 0.05 * np.eye(N)
    PLL_g = project_cheap_gauge(M, P_arb[:, :d, :d], P_arb[:, d:, :d], P_arb[:, d:, d:])
    Pg = P_arb.copy()
    Pg[:, d:, d:] = PLL_g
    assert np.min(np.linalg.eigvalsh(Pg)) > -1e-10
    Q_M = orth(M)
    on_old = np.einsum("lia,libjc,lje->labec", Q_M, P_arb[:, d:, d:].reshape(L, k, d, k, d), Q_M, optimize=True)
    on_new = np.einsum("lia,libjc,lje->labec", Q_M, PLL_g.reshape(L, k, d, k, d), Q_M, optimize=True)
    assert np.max(np.abs(on_old - on_new)) < 1e-11

    G_mat = rng.standard_normal((L, d, d)) + 2.0 * np.eye(d)
    kron_G = np.zeros((L, k * d, k * d))
    for i in range(k):
        kron_G[:, i * d:(i + 1) * d, i * d:(i + 1) * d] = T(G_mat)
    te1, ce1 = plane_err_and_claimed(M, P_arb[:, d:, d:], U)
    te2, ce2 = plane_err_and_claimed(M @ G_mat, kron_G @ P_arb[:, d:, d:] @ T(kron_G), U)
    assert np.max(np.abs(te1 - te2)) < 1e-9 and np.max(np.abs(ce1 - ce2)) < 1e-9, (
        f"GL(d) invariance err: te={np.max(np.abs(te1 - te2)):.2e}, ce={np.max(np.abs(ce1 - ce2)):.2e}"
    )


# ---------------------------------------------------------------------------
# Main 8-arm experiment on the exact same 200 lives and 16,000 rows
# ---------------------------------------------------------------------------

def run_experiment(d, c, lives=200, rows=16000, k=20, r=0.1, seed=1, group="all", eta_thresh=0.40):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    U = orth(rng.standard_normal((lives, k, d)))
    g = rng.standard_normal((lives, d))
    M0 = orth(rng.standard_normal((lives, k, d))) * math.sqrt(d / k)
    v0 = (1.0 - d / k) / k

    # Select active learner groups while keeping the EXACT same rng stream (U, g, M0, x, y)
    if group == "all":
        FULL_NAMES = ("full", "full_prod", "gauge_k", "gauge_d3")
        EACH_SPECS = (("each", "full"), ("each_diag", "diag"), ("each_inpl", "inplane"))
        run_546 = True
    elif group == "full":
        FULL_NAMES = ("full", "full_prod")
        EACH_SPECS = ()
        run_546 = True
    elif group == "each":
        FULL_NAMES = ()
        EACH_SPECS = (("each", "full"), ("each_diag", "diag"), ("each_inpl", "inplane"))
        run_546 = False
    elif group == "gauge":
        FULL_NAMES = ("gauge_k", "gauge_d3")
        EACH_SPECS = ()
        run_546 = False
    else:
        raise ValueError(f"Unknown group: {group}")

    nF = len(FULL_NAMES)
    nE = len(EACH_SPECS)
    N = d + k * d
    idx_g = np.arange(d)
    idx_L = np.arange(d, N)
    if nF > 0:
        muF = np.zeros((nF, lives, N), dtype=np.float64)
        muF[:, :, d:] = M0.reshape(lives, k * d)[None]
        PF = np.zeros((nF, lives, N, N), dtype=np.float64)
        PF[:, :, idx_g, idx_g] = 1.0
        PF[:, :, idx_L, idx_L] = v0

    if nE > 0:
        mgE = [np.zeros((lives, d), dtype=np.float64) for _ in range(nE)]
        PggE = [np.broadcast_to(np.eye(d), (lives, d, d)).copy() for _ in range(nE)]
        ME = [M0.copy() for _ in range(nE)]
        KE = [np.zeros((lives, k, d, d), dtype=np.float64) for _ in range(nE)]
        RE = [np.broadcast_to(v0 * np.eye(d), (lives, k, d, d)).copy() for _ in range(nE)]

    if run_546:
        M5 = M0.copy()
        w5 = np.full((lives, k), v0)
        Sig5 = np.broadcast_to(np.eye(d), (lives, d, d)).copy()
        m5 = np.zeros((lives, d))
        S5 = np.broadcast_to(np.eye(d), (lives, d, d)).copy()

    # Told-L exact Kalman filter
    mt = np.zeros((lives, d))
    St = np.broadcast_to(np.eye(d), (lives, d, d)).copy()
    told_nll_sum = 0.0

    integrator = MomentIntegrator(d, eta_thresh=eta_thresh)
    ALL_NAMES = FULL_NAMES + tuple(s[0] for s in EACH_SPECS) + (("546",) if run_546 else ())
    nTot = len(ALL_NAMES)
    log_ex = np.zeros((nTot, lives), dtype=np.float64)
    last_log = None
    nxt = 1000
    eye_d = np.eye(d)
    eye_2d = np.eye(2 * d)
    nll = lambda e, v: 0.5 * (np.log(2.0 * math.pi * v) + (e * e) / v)

    def filt_546(m, S, h, y_v, r_v):
        Sh = mv(S, h)
        vv = (dot(h, Sh) + r_v)[:, None]
        return m + Sh * (y_v[:, None] - dot(h, m)[:, None]) / vv, S - out(Sh, Sh) / vv[..., None]

    for t in range(rows):
        x = rng.standard_normal((lives, k))
        hU = np.einsum("lki,lk->li", U, x)
        y = dot(hU, g) + math.sqrt(r) * rng.standard_normal(lives)

        vt = dot(hU, mv(St, hU)) + r
        nll_told = nll(y - dot(hU, mt), vt)
        told_nll_sum += float(nll_told.sum())

        # --- Group A: full-matrix arms ---
        if nF > 0:
            mg = muF[:, :, :d]
            M_cur = muF[:, :, d:].reshape(nF, lives, k, d)
            mu_u = np.einsum("alij,li->alj", M_cur, x)
            Pgg = PF[:, :, :d, :d]
            PLg = PF[:, :, d:, :d].reshape(nF, lives, k, d, d)
            Pug = np.einsum("alikj,li->alkj", PLg, x)
            Pgu = T(Pug)
            PLL_5 = PF[:, :, d:, d:].reshape(nF, lives, k * d, k, d)
            PLu = np.einsum("alpkj,lk->alpj", PLL_5, x)
            Puu = np.einsum("alikj,li->alkj", PLu.reshape(nF, lives, k, d, d), x)

            log_pyF, g1, u1, Qn = integrator(mg, mu_u, Pgg, Pgu, Puu, y[None], r)
            log_ex[:nF] += (-log_pyF) - nll_told[None]

            Q_old = np.empty((nF, lives, 2 * d, 2 * d), dtype=np.float64)
            Q_old[:, :, :d, :d], Q_old[:, :, :d, d:], Q_old[:, :, d:, :d], Q_old[:, :, d:, d:] = Pgg, Pgu, Pug, Puu
            Q_old = 0.5 * (Q_old + T(Q_old)) + 1e-12 * eye_2d
            C_zw = np.empty((nF, lives, N, 2 * d), dtype=np.float64)
            C_zw[:, :, :d, :d], C_zw[:, :, :d, d:], C_zw[:, :, d:, :d], C_zw[:, :, d:, d:] = Pgg, Pgu, PF[:, :, d:, :d], PLu
            B = C_zw @ np.linalg.inv(Q_old)
            dm = np.concatenate([g1 - mg, u1 - mu_u], axis=-1)
            muF = muF + (B @ dm[..., None])[..., 0]
            PF = PF - B @ (Q_old - Qn) @ T(B)
            PF = 0.5 * (PF + T(PF))

            for fi, fname in enumerate(FULL_NAMES):
                if fname == "full_prod":
                    PF[fi, :, :d, d:] = 0.0
                    PF[fi, :, d:, :d] = 0.0
                elif fname == "gauge_k":
                    PF[fi, :, d:, d:] = project_cheap_gauge(
                        muF[fi, :, d:].reshape(lives, k, d), PF[fi, :, :d, :d], PF[fi, :, d:, :d], PF[fi, :, d:, d:]
                    )
                elif fname == "gauge_d3":
                    Mg3 = muF[fi, :, d:].reshape(lives, k, d)
                    PLg_g3, PLL_g3 = project_inplane_cross(Mg3, PF[fi, :, :d, :d], PF[fi, :, d:, :d], PF[fi, :, d:, d:])
                    PF[fi, :, d:, :d], PF[fi, :, :d, d:] = PLg_g3, T(PLg_g3)
                    PF[fi, :, d:, d:] = project_cheap_gauge(Mg3, PF[fi, :, :d, :d], PLg_g3, PLL_g3)

            muF[:, :, :d] *= c
            PF[:, :, :d, :] *= c
            PF[:, :, :, :d] *= c
            PF[:, :, idx_g, idx_g] += 1.0 - c * c

        # --- Group B: native O(k d^2) per-input arms ---
        for ei, (_, cmode) in enumerate(EACH_SPECS):
            lp_e, mgE[ei], PggE[ei], ME[ei], KE[ei], RE[ei] = each_step_and_drift(
                mgE[ei], PggE[ei], ME[ei], KE[ei], RE[ei], x, y, r, c, integrator, cross_mode=cmode
            )
            log_ex[nF + ei] += (-lp_e) - nll_told

        # --- Group C: Exact 546 baseline ---
        if run_546:
            h5 = np.einsum("lki,lk->li", M5, x)
            vb5 = dot(h5, mv(S5, h5)) + dot(x * x, w5) * tr(Sig5 @ (out(m5, m5) + S5)) + r
            log_ex[nF + nE] += nll(y - dot(h5, m5), vb5) - nll_told

            v5 = dot(x * x, w5)
            G5 = out(m5, m5) + S5
            for _ in range(4):
                q5 = tr(Sig5 @ G5)
                m5_1, S5_1 = filt_546(m5, S5, h5, y, v5 * q5 + r)
                G5 = out(m5_1, m5_1) + S5_1
            V5 = 1.0 / (v5 * tr(Sig5 @ G5) + r)
            step5 = out(w5 * x, mv(Sig5, y[:, None] * m5_1 - mv(G5, h5)) * V5[:, None])
            Sh5, e5 = mv(S5_1, h5), y - dot(h5, m5_1)
            F5 = (e5 ** 2 + dot(h5, Sh5))[:, None, None] * G5 + 2.0 * out(Sh5, Sh5) - 2.0 * e5[:, None, None] * (out(Sh5, m5_1) + out(m5_1, Sh5))
            SGS5, SFS5 = Sig5 @ G5 @ Sig5, Sig5 @ F5 @ Sig5
            C5 = w5[..., None, None] * Sig5[:, None] + ((w5 * x) ** 2)[..., None, None] * (
                (V5 ** 2)[:, None, None] * SFS5 - V5[:, None, None] * SGS5)[:, None] - step5[..., None] * step5[..., None, :]
            M5 = M5 + step5
            for _ in range(2):
                w5 = np.maximum((np.linalg.inv(Sig5)[:, None] * C5).sum((-1, -2)) / d, 1e-30)
                Sig5 = (C5 / w5[..., None, None]).mean(1)
                e_, Q_ = np.linalg.eigh((Sig5 + T(Sig5)) / 2)
                Sig5 = (Q_ * np.maximum(e_, 1e-12 * e_[:, -1:])[:, None]) @ T(Q_)
            m5, S5 = c * m5_1, c * c * S5_1 + (1.0 - c * c) * eye_d

        # --- Told-L filter and true state g ---
        mt, St = filt_546(mt, St, hU, y, r)
        mt, St = c * mt, c * c * St + (1.0 - c * c) * eye_d
        g = c * g + math.sqrt(1.0 - c * c) * rng.standard_normal((lives, d))

        if t + 1 == nxt:
            least = d * (k - d) / 2.0
            if nxt in (4000, 8000, 16000):
                print(f"\n--- k={k} d={d} c={c} r={r} rows={nxt} L={lives} grp={group} (least={least:.1f}/ln n, elapsed={time.time()-t0:.1f}s) ---", flush=True)
                for ai, name in enumerate(ALL_NAMES):
                    gr = np.zeros(lives) if last_log is None else (log_ex[ai] - last_log[ai]) / math.log(2.0)
                    if ai < nF:
                        M_a = muF[ai, :, d:].reshape(lives, k, d)
                        terr, cerr = plane_err_and_claimed(M_a, PF[ai, :, d:, d:], U)
                    elif ai < nF + nE:
                        ei = ai - nF
                        M_a = ME[ei]
                        terr, cerr = each_plane_err_and_claimed(M_a, PggE[ei], KE[ei], RE[ei], U)
                    else:
                        M_a = M5
                        Q5 = orth(M5)
                        terr = d - np.sum((T(Q5) @ U) ** 2, axis=(-1, -2))
                        P_p5 = np.eye(k)[None] - Q5 @ T(Q5)
                        MtM5_inv = np.linalg.inv(T(M5) @ M5 + 1e-12 * eye_d)
                        cerr = np.einsum("lii,li->l", P_p5, w5) * tr(MtM5_inv @ Sig5)
                    norm2_d = np.sum(M_a * M_a, axis=(-1, -2)) / d
                    stuck_abs = int(np.sum(terr > 0.1))
                    stuck_rel = int(np.sum(terr / d > 0.1))
                    print(f"  {name:9s} | logEx {log_ex[ai].mean():7.1f}+-{log_ex[ai].std()/lives**.5:4.1f} "
                          f"med {np.median(log_ex[ai]):6.1f} max {log_ex[ai].max():7.1f} | "
                          f"/ln n {gr.mean():5.1f}+-{gr.std()/lives**.5:3.1f} ({gr.mean()/least:4.2f}x) | "
                          f"stuck {stuck_abs:3d}/{lives} (rel {stuck_rel:3d}) | "
                          f"plane true {np.median(terr):.2e} claim {np.median(cerr):.2e} ({np.median(cerr/np.maximum(terr,1e-15)):.2f}x) | "
                          f"|M|^2/d {np.median(norm2_d):.2f}",
                          flush=True)
            last_log = log_ex.copy()
            nxt *= 2

    print(f"\nDONE k={k} d={d} c={c} r={r} rows={rows} L={lives} grp={group} told_sum={told_nll_sum:.6f}. Total elapsed: {time.time()-t0:.1f}s", flush=True)


def main():
    run_startup_assertions()
    d = int(sys.argv[1])
    c = float(sys.argv[2])
    lives = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    group = sys.argv[4] if len(sys.argv) > 4 else "all"
    eta_thresh = float(sys.argv[5]) if len(sys.argv) > 5 else 0.40
    run_experiment(d=d, c=c, lives=lives, rows=16000, k=20, r=0.1, seed=1, group=group, eta_thresh=eta_thresh)


if __name__ == "__main__":
    main()
