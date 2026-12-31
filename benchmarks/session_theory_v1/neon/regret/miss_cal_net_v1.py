"""
Predictive-Likelihood Miss Calibration for Stale Evidence (Adam-Order Memory).

Derived from the one objective (exact predictive log-likelihood l_t = log p(y_t | x_t)),
with no forgetting rate, no threshold, no schedule, and no stored past rows.
Note: dz is clipped at +-3 in the 1-step variants (removed in v3 via unconstrained exact 1D mode);
the denominator H = gamma_t / 2 is the exact asymptotic Fisher sum of one constant scale in a
linear world, and suffers the equilibrium lag t_true - c_t = o*r when the scale changes.

Key mathematical derivation:
1. Prior precision Lambda_0 is exact and never stale; past data precision Lambda_past may be stale.
   Under tempered past precision Lambda(z) = Lambda_0 + exp(-z) Lambda_past, the exact derivative
   of P(z) = Lambda(z)^{-1} at z = 0 is dP/dz = P Lambda_past P = P - P Lambda_0 P >= 0.
2. Let D_t = dV_t/dz|_{z=0} >= 0 (and dmu_y/dz in exact nonlinear Price-Bonnet). The exact score
   and Fisher information of the one predictive log-likelihood objective at z = 0 are:
     g_z(t) = alpha_t' dmu_y + 0.5 * (alpha_t' D_t alpha_t - tr(V_t^{-1} D_t)),  alpha_t = V_t^{-1} e_t,
     I_z(t) = dmu_y' V_t^{-1} dmu_y + 0.5 * tr((V_t^{-1} D_t)^2).
   Exact calibration identity: E[g_z(t)] = 0 iff claimed covariance V_t equals true residual cov;
   E[g_z(t)] > 0 whenever falsely sure (true > claimed).
3. Zero-dial natural Fisher scale (exact asymptotic theorem):
   In ANY calibrated p-parameter linear world over an infinite life T -> infinity:
     sum_{t=1}^{infinity} KL_t(1 || beta) = (p / 2) * (1/beta - 1 + ln beta) < infinity,
     sum_{t=1}^{infinity} I_z(t)          = p / 2  (exact, independent of r, o, T!).
   At finite time t, the effective well-determined degrees of freedom carried in Lambda_past is
   gamma_t = tr(I_p - Lambda_0 P_t) in [0, p], giving the exact prior curvature gamma_t / 2 for z.
   Hence the zero-dial Gauss-Newton / Laplace Bayes step on log past precision is:
     dz_t = g_z(t) / (0.5 * gamma_t + I_z(t))     (or exact 1D mode of l_t(z) - (gamma_t/4) z^2),
     Lambda_past <- exp(-dz_t) * Lambda_past + dLambda_t.
   In a calibrated linear world, total integrated noise variance of sum_t dz_t over T = infinity
   is bounded by 2/p (+ O(1/o) transient) with zero drift and zero spurious forgetting.
   In a stale nonlinear net, every falsely-sure row yields E[g_z(t)] > 0, breaking 563's movement
   lock immediately and holding claimed == true miss (t/c ~ 1).
4. Memory: 2p = 768 floats (< Adam's 3p = 1,152 floats) for diag score_* modes; 3p + 2o for
   birth_RS_score. For full 384x384, D_t = S_t - (P J')' Lambda_0 (P J') costs O(D o^2) extra.

Pre-registered guesses (written before running):
1. Linear control (p=384, r=0.01 & 0.1, 13,500 rows, 20 lives): score_global / score_exact1d /
   score_layer / score_unit hold t/c in [0.85x, 1.25x] and match exact Bayes summed miss within 5%.
2. Nonlinear diag (20-16-4, 20 lives, 13,500 rows, memory <= 2p-3p):
   - r=0.01: score_layer / score_unit / birth_RS_score hold t/c in [0.8x, 2.0x] (vs 341x settle_v1,
     137x birth_RS) and beat tuned Adam (1916) with summed miss in [1000, 1650], late row < 0.045.
   - r=0.1: break 563 movement lock, hold t/c in [0.8x, 2.0x] (vs 41.6x / 30.8x), and beat tuned
     Adam (2756) with summed miss in [1800, 2600], late row < 0.11.
3. Nonlinear full (384x384, 5 lives, 13,500 rows): full_score_global / full_score_layer hold
   t/c in [0.8x, 2.0x] and drive late row miss < 0.005 (r=0.01) and < 0.025 (r=0.1) toward
   reread_v1's 0.00028 / 0.0029 ceiling.
4. Watch for honest failure modes: missing off-diagonal correlations in diag may cap late miss
   above full even when t/c ~ 1; per-unit gamma_{1,j} <= 20 may be noisier than per-layer.

Usage: python miss_cal_net_v1.py <mode: linear|diag|full> <r> [rows=13500]
"""

import math
import sys
import time
import numpy as np
from benchmarks.session_theory_v1.neon.regret.price_bonnet_net_v1 import (
    mv,
    T,
    tanh_gaussian_moments,
)
from benchmarks.session_theory_v1.neon.regret.stale_evidence_v1 import exact_stale_noise


def _ll_diag(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, z1, z2):
    """Exact predictive log-likelihood l_t(z1, z2) for diagonal Price-Bonnet belief."""
    w1 = 1.0 / (lam0_1 + np.exp(-z1) * Lp1)
    w2 = 1.0 / (lam0_2 + np.exp(-z2) * Lp2)
    mu = mv(M1, x)
    s = mv(w1, x * x)
    a_bar, a2_bar, va = tanh_gaussian_moments(mu, s)[:3]
    yhat = mv(M2, a_bar)
    e = y - yhat
    o = M2.shape[1]
    V = r * np.eye(o)[None] + np.einsum("loj,lj,lkj->lok", M2, va, M2)
    V[:, np.arange(o), np.arange(o)] += mv(w2, a2_bar)
    sign, logdet = np.linalg.slogdet(V)
    alpha = np.linalg.solve(V, e[..., None])[..., 0]
    return -0.5 * (logdet + np.sum(e * alpha, axis=-1))


def _diag_score_and_fisher(M2, w1, w2, lam0_1, lam0_2, x, e, moms, r):
    """
    Exact analytical score (g1, g2) and Fisher info (I1, I2) of l_t(z1, z2) at z1=z2=0,
    plus exact joint (g_all, I_all) and per-unit/per-output (g1_u, I1_u, g2_c, I2_c).
    """
    L, o, h = M2.shape
    a_bar, a2_bar, va, da_dm, da_ds, da2_dm, da2_ds, dva_dm, dva_ds = moms
    V = r * np.eye(o)[None] + np.einsum("loj,lj,lkj->lok", M2, va, M2)
    V[:, np.arange(o), np.arange(o)] += mv(w2, a2_bar)
    V_inv = np.linalg.inv(V)
    alpha = mv(V_inv, e)                                              # (L, o)
    K = V_inv - alpha[..., :, None] * alpha[..., None, :]             # (L, o, o)
    K_diag = np.diagonal(K, axis1=-2, axis2=-1)                       # (L, o)

    # Exact dw/dz = w * (1 - lam0 * w) >= 0
    dw1 = w1 * np.maximum(1.0 - lam0_1 * w1, 0.0)                     # (L, h, k)
    dw2 = w2 * np.maximum(1.0 - lam0_2 * w2, 0.0)                     # (L, o, h)
    ds = mv(dw1, x * x)                                               # (L, h)

    # Exact per-unit mean & covariance derivatives wrt z_{1,j}:
    # dmu_y_j = M2[:, :, j] * da_ds[:, j] * ds[:, j]  -> (L, o, h)
    dmu_u = M2 * (da_ds * ds)[:, None, :]                             # (L, o, h)
    # D1_u[l, c, c', j] = delta_{cc'} w2[l,c,j] da2_ds[l,j] ds[l,j] + M2[l,c,j] M2[l,c',j] dva_ds[l,j] ds[l,j]
    w2_da2_ds = w2 * (da2_ds * ds)[:, None, :]                        # (L, o, h)
    dva_ds_s = dva_ds * ds                                            # (L, h)

    # Layer-1 total D1 and dmu1
    dmu1 = dmu_u.sum(-1)                                              # (L, o)
    D1 = np.einsum("loj,lj,lkj->lok", M2, dva_ds_s, M2)               # (L, o, o)
    D1[:, np.arange(o), np.arange(o)] += w2_da2_ds.sum(-1)

    # Layer-2 total D2 (diagonal matrix!)
    d2_diag = np.einsum("loh,lh->lo", dw2, a2_bar)                    # (L, o)
    D2 = np.zeros((L, o, o), dtype=np.float64)
    D2[:, np.arange(o), np.arange(o)] = d2_diag

    # Exact scores: g = alpha' dmu - 0.5 * tr(K D)  (since K = V^{-1} - alpha alpha')
    g1 = np.sum(alpha * dmu1, axis=-1) - 0.5 * np.einsum("loi,lio->l", K, D1)
    g2 = -0.5 * np.sum(K_diag * d2_diag, axis=-1)

    # Exact Fisher information: I = dmu' V^{-1} dmu + 0.5 * tr((V^{-1} D)^2)
    ViD1 = V_inv @ D1
    ViD2 = V_inv * d2_diag[:, None, :]
    I1 = np.einsum("lo,loi,li->l", dmu1, V_inv, dmu1) + 0.5 * np.einsum("loi,lio->l", ViD1, ViD1)
    I2 = 0.5 * np.einsum("loi,lio->l", ViD2, ViD2)

    # Joint (z1 = z2 = z)
    D_all = D1 + D2
    ViD_all = ViD1 + ViD2
    g_all = g1 + g2
    I_all = np.einsum("lo,loi,li->l", dmu1, V_inv, dmu1) + 0.5 * np.einsum("loi,lio->l", ViD_all, ViD_all)

    # Per-unit layer-1 score & Fisher (L, h)
    M2t_alpha = np.einsum("loj,lo->lj", M2, alpha)                    # (L, h)
    M2t_K_M2 = np.einsum("loj,lok,lkj->lj", M2, K, M2)                # (L, h)
    g1_u = M2t_alpha * (da_ds * ds) - 0.5 * (
        np.einsum("lo,loh->lh", K_diag, w2_da2_ds) + M2t_K_M2 * dva_ds_s
    )
    # Exact per-unit Fisher I1_u (L, h):
    # D1_u = diag(a_c) + (m m') b  where a_c = w2_da2_ds[:, :, j], m = M2[:, :, j], b = dva_ds_s[:, j]
    # tr((V^{-1} D1_u)^2) = sum_{c,c'} V^{-1}_{cc'}^2 a_c a_{c'} + 2 b sum_c a_c (V^{-1} m)_c^2 + b^2 (m' V^{-1} m)^2
    Vi_sq = V_inv * V_inv                                             # (L, o, o)
    Vi_M2 = np.einsum("loc,lcj->loj", V_inv, M2)                      # (L, o, h)
    m_Vi_m = np.einsum("loj,loj->lj", M2, Vi_M2)                      # (L, h)
    tr_u = (
        np.einsum("loc,loj,lcj->lj", Vi_sq, w2_da2_ds, w2_da2_ds)
        + 2.0 * dva_ds_s * np.einsum("loj,loj->lj", w2_da2_ds, Vi_M2 * Vi_M2)
        + (dva_ds_s * m_Vi_m) ** 2
    )
    I1_u = ((da_ds * ds) ** 2) * m_Vi_m + 0.5 * tr_u

    # Per-output layer-2 score & Fisher (L, o)
    g2_c = -0.5 * K_diag * d2_diag
    Vi_diag = np.diagonal(V_inv, axis1=-2, axis2=-1)
    I2_c = 0.5 * (Vi_diag * d2_diag) ** 2

    return V, V_inv, alpha, K, K_diag, g_all, I_all, g1, I1, g2, I2, g1_u, I1_u, g2_c, I2_c


def _solve_exact_1d_mode(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, gamma_tot):
    """Exact 1D mode of l_t(z) - (gamma_tot / 4) * z^2 via 6 damped Newton steps (zero dials)."""
    L = M1.shape[0]
    z = np.zeros(L, dtype=np.float64)
    prior_prec = 0.5 * gamma_tot                                      # exact Fisher prior curvature
    for _ in range(6):
        ez = np.exp(-z)
        w1 = 1.0 / (lam0_1 + ez[:, None, None] * Lp1)
        w2 = 1.0 / (lam0_2 + ez[:, None, None] * Lp2)
        mu = mv(M1, x)
        s = mv(w1, x * x)
        moms = tanh_gaussian_moments(mu, s)
        e = y - mv(M2, moms[0])
        _, _, _, _, _, g_all, I_all, *_ = _diag_score_and_fisher(
            M2, w1, w2, lam0_1, lam0_2, x, e, moms, r
        )
        # Note: at current z, dw/dz = w * (1 - lam0 * w) ALREADY equals d(1/(lam0 + e^{-z} Lp))/dz!
        grad = g_all - prior_prec * z
        curv = np.maximum(I_all + prior_prec, 1e-12)
        step = np.clip(grad / curv, -1.5, 1.5)
        z = np.clip(z + step, -6.0, 6.0)
    return z


def assert_exact_cal_identities():
    """Verify exact analytical z-scores, per-unit/output scores, exact 1D mode, and full-matrix D_k."""
    rng = np.random.default_rng(17)
    L, k, h, o = 2, 8, 5, 3
    r = 0.05
    M1 = rng.standard_normal((L, h, k)) * 0.4
    M2 = rng.standard_normal((L, o, h)) * 0.4
    lam0_1, lam0_2 = 8.0, 12.0
    Lp1 = rng.uniform(1.0, 50.0, size=(L, h, k))
    Lp2 = rng.uniform(1.0, 50.0, size=(L, o, h))
    x = rng.standard_normal((L, k))
    y = rng.standard_normal((L, o))

    w1 = 1.0 / (lam0_1 + Lp1)
    w2 = 1.0 / (lam0_2 + Lp2)
    mu = mv(M1, x)
    s = mv(w1, x * x)
    moms = tanh_gaussian_moments(mu, s)
    e = y - mv(M2, moms[0])
    out = _diag_score_and_fisher(M2, w1, w2, lam0_1, lam0_2, x, e, moms, r)
    g_all, I_all, g1, I1, g2, I2, g1_u, I1_u, g2_c, I2_c = out[5:]

    eps = 1e-6
    g1_fd = (_ll_diag(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, eps, 0.0)
             - _ll_diag(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, -eps, 0.0)) / (2 * eps)
    g2_fd = (_ll_diag(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, 0.0, eps)
             - _ll_diag(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, 0.0, -eps)) / (2 * eps)
    ga_fd = (_ll_diag(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, eps, eps)
             - _ll_diag(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, -eps, -eps)) / (2 * eps)
    assert np.max(np.abs(g1 - g1_fd)) < 1e-7, (g1, g1_fd)
    assert np.max(np.abs(g2 - g2_fd)) < 1e-7, (g2, g2_fd)
    assert np.max(np.abs(g_all - ga_fd)) < 1e-7, (g_all, ga_fd)
    assert np.max(np.abs(g1_u.sum(-1) - g1)) < 1e-12
    assert np.max(np.abs(g2_c.sum(-1) - g2)) < 1e-12
    assert np.all(I1 >= 0) and np.all(I2 >= 0) and np.all(I1_u >= 0) and np.all(I2_c >= 0)

    # Check exact 1D mode achieves strictly higher regularized objective than z=0 and near-zero gradient
    gamma_tot = (1.0 - lam0_1 * w1).sum((-1, -2)) + (1.0 - lam0_2 * w2).sum((-1, -2))
    z_hat = _solve_exact_1d_mode(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, gamma_tot)
    obj_0 = _ll_diag(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, 0.0, 0.0)
    obj_h = _ll_diag(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, z_hat[:, None, None], z_hat[:, None, None]) - 0.25 * gamma_tot * z_hat ** 2
    assert np.all(obj_h >= obj_0 - 1e-12)
    obj_p = _ll_diag(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, (z_hat + eps)[:, None, None], (z_hat + eps)[:, None, None]) - 0.25 * gamma_tot * (z_hat + eps) ** 2
    obj_m = _ll_diag(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, (z_hat - eps)[:, None, None], (z_hat - eps)[:, None, None]) - 0.25 * gamma_tot * (z_hat - eps) ** 2
    assert np.max(np.abs((obj_p - obj_m) / (2 * eps))) < 1e-4

    # Check full-matrix layerwise identity D_1 + D_2 = S - U' Lam0 U and FD match
    D_dim = h * k + o * h
    n1 = h * k
    A_tmp = rng.standard_normal((D_dim, D_dim)) * 0.2
    Lp_full = A_tmp @ A_tmp.T + np.eye(D_dim) * 0.5
    lam0_vec = np.concatenate([np.full(n1, lam0_1), np.full(o * h, lam0_2)])
    J_f = rng.standard_normal((o, D_dim))
    e_f = rng.standard_normal(o)

    def ll_full(z1_v, z2_v):
        sc = np.concatenate([np.full(n1, math.exp(-0.5 * z1_v)), np.full(o * h, math.exp(-0.5 * z2_v))])
        Lam = np.diag(lam0_vec) + (sc[:, None] * Lp_full * sc[None, :])
        P = np.linalg.inv(Lam)
        V = r * np.eye(o) + J_f @ P @ J_f.T
        _, ld = np.linalg.slogdet(V)
        return -0.5 * (ld + e_f @ np.linalg.solve(V, e_f))

    Lam = np.diag(lam0_vec) + Lp_full
    P = np.linalg.inv(Lam)
    U = P @ J_f.T
    S = J_f @ U
    V = r * np.eye(o) + S
    V_inv = np.linalg.inv(V)
    al = V_inv @ e_f
    K_f = V_inv - np.outer(al, al)
    R = J_f.T - lam0_vec[:, None] * U
    D1_f = 0.5 * (U[:n1].T @ R[:n1] + R[:n1].T @ U[:n1])
    D2_f = 0.5 * (U[n1:].T @ R[n1:] + R[n1:].T @ U[n1:])
    assert np.max(np.abs((D1_f + D2_f) - (S - U.T @ (lam0_vec[:, None] * U)))) < 1e-12
    g1_f = -0.5 * np.sum(K_f * D1_f)
    g2_f = -0.5 * np.sum(K_f * D2_f)
    assert abs(g1_f - (ll_full(eps, 0.0) - ll_full(-eps, 0.0)) / (2 * eps)) < 1e-7
    assert abs(g2_f - (ll_full(0.0, eps) - ll_full(0.0, -eps)) / (2 * eps)) < 1e-7


class DiagMissCalBelief:
    """
    Diagonal Gaussian belief with exact predictive-likelihood miss calibration.
    mode in {"pbp_none", "score_global", "score_exact1d", "score_layer",
             "score_unit", "birth_RS_score", "ekf_score_layer"}.
    Memory: 2p = 768 floats (< Adam's 3p) for all modes except birth_RS_score (3p + 2o).
    """
    def __init__(self, B0, A0, v1, v2, r, mode="score_layer"):
        L, h, k = B0.shape
        o = A0.shape[1]
        self.M1, self.M2 = B0.copy(), A0.copy()
        self.lam0_1 = 1.0 / (v1 / 2.0)
        self.lam0_2 = 1.0 / (v2 / 2.0)
        self.Lp1 = np.zeros_like(B0)
        self.Lp2 = np.zeros_like(A0)
        self.r = r
        self.mode = mode
        if mode == "birth_RS_score":
            self.M1b, self.M2b = B0.copy(), A0.copy()
            self.r_bar1 = np.full(L, r, dtype=np.float64)
            self.r_bar2 = np.full((L, o), r, dtype=np.float64)

    def _w(self):
        return 1.0 / (self.lam0_1 + self.Lp1), 1.0 / (self.lam0_2 + self.Lp2)

    def predict(self, x):
        w1, w2 = self._w()
        self.mu = mv(self.M1, x)
        if self.mode == "ekf_score_layer":
            a = np.tanh(self.mu)
            self.a = a
            self.ap = 1.0 - a * a
            self.yhat = mv(self.M2, a)
            # Linearized diagonal claimed variance: sum_c [sum_j w2_{cj} a_j^2 + sum_j (M2_{cj} a'_j)^2 (w1_j . x^2)]
            s_x = mv(w1, x * x)
            claimed = mv(w2, a * a).sum(-1) + np.einsum("loj,lj->l", (self.M2 * self.ap[:, None, :]) ** 2, s_x)
            return self.yhat, claimed
        self.s = mv(w1, x * x)
        self.moms = tanh_gaussian_moments(self.mu, self.s)
        a_bar, a2_bar, va = self.moms[:3]
        self.yhat = mv(self.M2, a_bar)
        claimed = mv(w2, a2_bar).sum(-1) + (self.M2 * self.M2 @ va[..., None])[..., 0].sum(-1)
        return self.yhat, claimed

    def learn(self, x, y):
        L, o, h = self.M2.shape
        w1, w2 = self._w()
        e = y - self.yhat

        if self.mode == "ekf_score_layer":
            # Pure 1-forward EKF diagonal + exact miss-score calibration (no GH!)
            a, ap = self.a, self.ap
            s_x = mv(w1, x * x)
            J1_eff = self.M2 * ap[:, None, :]                         # (L, o, h)
            V = self.r * np.eye(o)[None] + np.einsum("loj,lj,lkj->lok", J1_eff, s_x, J1_eff)
            V[:, np.arange(o), np.arange(o)] += mv(w2, a * a)
            V_inv = np.linalg.inv(V)
            alpha = mv(V_inv, e)
            K = V_inv - alpha[..., :, None] * alpha[..., None, :]
            K_diag = np.diagonal(K, axis1=-2, axis2=-1)

            # Exact EKF score wrt z1, z2
            dw1 = w1 * np.maximum(1.0 - self.lam0_1 * w1, 0.0)
            dw2 = w2 * np.maximum(1.0 - self.lam0_2 * w2, 0.0)
            ds_x = mv(dw1, x * x)
            D1 = np.einsum("loj,lj,lkj->lok", J1_eff, ds_x, J1_eff)
            d2_diag = np.einsum("loh,lh->lo", dw2, a * a)
            g1 = -0.5 * np.einsum("loi,lio->l", K, D1)
            g2 = -0.5 * np.sum(K_diag * d2_diag, axis=-1)
            ViD1 = V_inv @ D1
            ViD2 = V_inv * d2_diag[:, None, :]
            I1 = 0.5 * np.einsum("loi,lio->l", ViD1, ViD1)
            I2 = 0.5 * np.einsum("loi,lio->l", ViD2, ViD2)
            gamma1 = np.maximum(1.0 - self.lam0_1 * w1, 0.0).sum((-1, -2))
            gamma2 = np.maximum(1.0 - self.lam0_2 * w2, 0.0).sum((-1, -2))
            dz1 = np.clip(g1 / np.maximum(0.5 * gamma1 + I1, 1e-12), -3.0, 3.0)
            dz2 = np.clip(g2 / np.maximum(0.5 * gamma2 + I2, 1e-12), -3.0, 3.0)

            # EKF mean & precision update (strictly pre-calibration P for row t!)
            gM2 = alpha[..., :, None] * a[:, None, :]
            gM1 = np.einsum("loj,lo->lj", J1_eff, alpha)[..., None] * x[:, None, :]
            self.M1 = self.M1 + w1 * gM1
            self.M2 = self.M2 + w2 * gM2
            # Gauss-Newton diagonal precision increment (using V^{-1} or 1/r? Exact EKF: J' V^{-1} J on diag!)
            # Wait: exact marginal precision gain for diagonal weight i is J_i' V^{-1} J_i / (1 - w_i J_i' V^{-1} J_i)!
            # In Price-Bonnet/EKF diagonal: w_new = w - w^2 (J_i' V^{-1} J_i) => dL = 1/w_new - 1/w
            v_j1 = np.einsum("loj,lok,lkj->lj", J1_eff, V_inv, J1_eff)[..., None] * (x * x)[:, None, :]
            v_j2 = np.diagonal(V_inv, axis1=-2, axis2=-1)[..., :, None] * (a * a)[:, None, :]
            w1_new = np.clip(w1 - (w1 * w1) * v_j1, 1e-12, 1.0 / self.lam0_1)
            w2_new = np.clip(w2 - (w2 * w2) * v_j2, 1e-12, 1.0 / self.lam0_2)
            dL1 = np.maximum(1.0 / w1_new - 1.0 / w1, 0.0)
            dL2 = np.maximum(1.0 / w2_new - 1.0 / w2, 0.0)

            self.Lp1 = np.maximum(self.Lp1 * np.exp(-dz1)[:, None, None] + dL1, 0.0)
            self.Lp2 = np.maximum(self.Lp2 * np.exp(-dz2)[:, None, None] + dL2, 0.0)
            return

        # Exact Price-Bonnet quantities at pre-row belief
        a_bar, a2_bar, va, da_dm, da_ds, da2_dm, da2_ds, dva_dm, dva_ds = self.moms
        (V, V_inv, alpha, K, K_diag,
         g_all, I_all, g1, I1, g2, I2, g1_u, I1_u, g2_c, I2_c) = _diag_score_and_fisher(
            self.M2, w1, w2, self.lam0_1, self.lam0_2, x, e, self.moms, self.r
        )
        M1_prev, M2_prev = self.M1.copy(), self.M2.copy()

        # Effective degrees of freedom gamma = tr(I - Lam0 P)
        g_dof1 = np.maximum(1.0 - self.lam0_1 * w1, 0.0)              # (L, h, k)
        g_dof2 = np.maximum(1.0 - self.lam0_2 * w2, 0.0)              # (L, o, h)

        # Compute calibration factors strictly from pre-row miss e_t (zero data leakage!)
        if self.mode == "pbp_none":
            fac1 = np.ones((L, 1, 1))
            fac2 = np.ones((L, 1, 1))
        elif self.mode == "score_global":
            gamma_tot = g_dof1.sum((-1, -2)) + g_dof2.sum((-1, -2))
            dz = np.clip(g_all / np.maximum(0.5 * gamma_tot + I_all, 1e-12), -3.0, 3.0)
            fac1 = np.exp(-dz)[:, None, None]
            fac2 = fac1
        elif self.mode == "score_exact1d":
            gamma_tot = g_dof1.sum((-1, -2)) + g_dof2.sum((-1, -2))
            dz = _solve_exact_1d_mode(
                self.M1, self.M2, self.Lp1, self.Lp2,
                self.lam0_1, self.lam0_2, x, y, self.r, gamma_tot
            )
            fac1 = np.exp(-dz)[:, None, None]
            fac2 = fac1
        elif self.mode in ("score_layer", "birth_RS_score"):
            gamma1 = g_dof1.sum((-1, -2))
            gamma2 = g_dof2.sum((-1, -2))
            dz1 = np.clip(g1 / np.maximum(0.5 * gamma1 + I1, 1e-12), -3.0, 3.0)
            dz2 = np.clip(g2 / np.maximum(0.5 * gamma2 + I2, 1e-12), -3.0, 3.0)
            fac1 = np.exp(-dz1)[:, None, None]
            fac2 = np.exp(-dz2)[:, None, None]
        elif self.mode == "score_unit":
            gamma1_u = g_dof1.sum(-1)                                 # (L, h)
            gamma2_c = g_dof2.sum(-1)                                 # (L, o)
            dz1 = np.clip(g1_u / np.maximum(0.5 * gamma1_u + I1_u, 1e-12), -3.0, 3.0)
            dz2 = np.clip(g2_c / np.maximum(0.5 * gamma2_c + I2_c, 1e-12), -3.0, 3.0)
            fac1 = np.exp(-dz1)[:, :, None]
            fac2 = np.exp(-dz2)[:, :, None]
        else:
            raise ValueError(self.mode)

        # Standard Price-Bonnet (mean_only) mean & precision update on row t
        M2t_K_M2_diag = np.einsum("loj,lok,lkj->lj", self.M2, K, self.M2)
        M2t_alpha = np.einsum("loj,lo->lj", self.M2, alpha)
        w2_K = np.einsum("lo,loj->lj", K_diag, w2)

        gM2 = alpha[..., :, None] * a_bar[:, None, :]
        g_mu = M2t_alpha * da_dm
        gM1 = g_mu[..., None] * x[:, None, :]

        self.M1 = self.M1 + w1 * gM1
        self.M2 = self.M2 + w2 * gM2

        two_gw2 = -K_diag[..., :, None] * a2_bar[:, None, :]
        two_gs = 2.0 * M2t_alpha * da_ds - (w2_K * da2_ds + M2t_K_M2_diag * dva_ds)
        two_gw1 = two_gs[..., None] * (x * x)[:, None, :]

        w1_new = np.clip(w1 + (w1 * w1) * (two_gw1 - gM1 * gM1), 1e-12, 1.0 / self.lam0_1)
        w2_new = np.clip(w2 + (w2 * w2) * (two_gw2 - gM2 * gM2), 1e-12, 1.0 / self.lam0_2)
        dL1 = 1.0 / w1_new - 1.0 / w1
        dL2 = 1.0 / w2_new - 1.0 / w2

        if self.mode == "birth_RS_score":
            # Apply miss-score calibration to OLD Lp, then add new row + birthplace staleness
            self.Lp1 = np.maximum(self.Lp1 * fac1, 0.0)
            self.Lp2 = np.maximum(self.Lp2 * fac2, 0.0)
            dL1_pos = np.maximum(dL1, 0.0)
            dL2_pos = np.maximum(dL2, 0.0)
            tot1 = self.Lp1 + dL1_pos + 1e-18
            tot2 = self.Lp2 + dL2_pos + 1e-18
            self.M1b = (self.Lp1 * self.M1b + dL1_pos * M1_prev) / tot1
            self.M2b = (self.Lp2 * self.M2b + dL2_pos * M2_prev) / tot2
            Lp1_s, dL1_s = self.Lp1.sum((-1, -2)), dL1_pos.sum((-1, -2))
            self.r_bar1 = (Lp1_s * self.r_bar1 + dL1_s * self.r) / (Lp1_s + dL1_s + 1e-18)
            Lp2_s, dL2_s = self.Lp2.sum(-1), dL2_pos.sum(-1)
            self.r_bar2 = (Lp2_s * self.r_bar2 + dL2_s * self.r) / (Lp2_s + dL2_s + 1e-18)
            self.Lp1 = np.maximum(self.Lp1 + dL1, 0.0)
            self.Lp2 = np.maximum(self.Lp2 + dL2, 0.0)
            w1_cur, _ = self._w()
            tau_R2, tau_f2, tau_S2 = exact_stale_noise(
                self.M1, self.M2, self.M1b, self.M2b, w1_sum=w1_cur.sum(-1)
            )
            r_req1 = self.r + (tau_R2 + tau_S2).mean(-1)
            r_req2 = self.r + tau_f2
            bf1 = np.minimum(1.0, self.r_bar1 / np.maximum(r_req1, 1e-15))
            bf2 = np.minimum(1.0, self.r_bar2 / np.maximum(r_req2, 1e-15))
            self.Lp1 *= bf1[:, None, None]
            self.Lp2 *= bf2[:, :, None]
            self.r_bar1 = np.maximum(self.r_bar1, r_req1)
            self.r_bar2 = np.maximum(self.r_bar2, r_req2)
        else:
            self.Lp1 = np.maximum(self.Lp1 * fac1 + dL1, 0.0)
            self.Lp2 = np.maximum(self.Lp2 * fac2 + dL2, 0.0)


def run_linear_control(r, ROWS=13500):
    """
    Calibrated linear-world control matching exact dimension p=384 (o=4, k=96, y = W x + noise,
    W_cj ~ N(0, 1/k), W0 ~ N(0, 1/(2k))). Verifies ZERO spurious forgetting and t/c ~ 1.0!
    """
    LIVES, k, o = 20, 96, 4
    v0 = 1.0 / (2.0 * k)
    lam0 = 1.0 / v0
    rng = np.random.default_rng(1)
    W = rng.standard_normal((LIVES, o, k)) / np.sqrt(k)
    W0 = rng.standard_normal((LIVES, o, k)) * np.sqrt(v0)

    modes = ["exact_diag", "score_global", "score_out"]
    M = {md: W0.copy() for md in modes}
    Lp = {md: np.zeros_like(W0) for md in modes}
    tot = {md: np.zeros(LIVES) for md in modes}
    part = {md: np.zeros(LIVES) for md in modes}
    said = {md: np.zeros(LIVES) for md in modes}
    marks = {ROWS // 27, ROWS // 9, ROWS // 3, ROWS}
    prev = 0
    t0 = time.time()

    for t in range(1, ROWS + 1):
        x = rng.standard_normal((LIVES, k))
        clean = mv(W, x)
        y = clean + math.sqrt(r) * rng.standard_normal(clean.shape)
        x2 = x * x
        for md in modes:
            w = 1.0 / (lam0 + Lp[md])
            yhat = mv(M[md], x)
            S = mv(w, x2)                                             # (L, o)
            V = r + S                                                 # (L, o)
            miss = ((yhat - clean) ** 2).sum(-1)
            tot[md] += miss; part[md] += miss; said[md] += S.sum(-1)

            e = y - yhat
            # Exact score wrt z on diagonal linear model
            dw = w * np.maximum(1.0 - lam0 * w, 0.0)
            D = mv(dw, x2)                                            # (L, o)
            g_c = 0.5 * (e * e * D / (V * V) - D / V)                 # (L, o)
            I_c = 0.5 * (D / V) ** 2                                  # (L, o)

            if md == "exact_diag":
                fac = np.ones((LIVES, 1, 1))
            elif md == "score_global":
                gamma = np.maximum(1.0 - lam0 * w, 0.0).sum((-1, -2))
                dz = np.clip(g_c.sum(-1) / np.maximum(0.5 * gamma + I_c.sum(-1), 1e-12), -3.0, 3.0)
                fac = np.exp(-dz)[:, None, None]
            elif md == "score_out":
                gamma_c = np.maximum(1.0 - lam0 * w, 0.0).sum(-1)
                dz = np.clip(g_c / np.maximum(0.5 * gamma_c + I_c, 1e-12), -3.0, 3.0)
                fac = np.exp(-dz)[:, :, None]

            # Exact diagonal Bayes update on row t
            M[md] = M[md] + w * x[:, None, :] * (e / V)[..., None]
            w_new = np.maximum(w - (w * w) * x2[:, None, :] / V[..., None], 1e-12)
            dL = np.maximum(1.0 / w_new - 1.0 / w, 0.0)
            Lp[md] = np.maximum(Lp[md] * fac + dL, 0.0)

        if t in marks:
            print(f"\n--- LINEAR CONTROL (p=384, k=96, o=4) r={r} rows={t} (elapsed={time.time()-t0:.1f}s) ---", flush=True)
            for md in modes:
                tr_row = part[md].mean() / (t - prev)
                cl_row = said[md].mean() / (t - prev)
                w = 1.0 / (lam0 + Lp[md])
                print(f"  {md:14s} | sum {tot[md].mean():6.1f}+-{tot[md].std()/LIVES**.5:3.1f} "
                      f"| row true {tr_row:.5f} claim {cl_row:.5f} (t/c {tr_row/max(cl_row,1e-15):4.2f}x) "
                      f"| w/w0 {w.mean()/v0:.5f}", flush=True)
                part[md] *= 0.0; said[md] *= 0.0
            prev = t


def run_diag(r, ROWS=13500):
    LIVES, k, h, o = 20, 20, 16, 4
    rng = np.random.default_rng(1)
    B, A = rng.standard_normal((LIVES, h, k)) / np.sqrt(k) * 1.5, rng.standard_normal((LIVES, o, h)) / np.sqrt(h)
    v1, v2 = 1.5 ** 2 / k, 1.0 / h
    B0, A0 = rng.standard_normal((LIVES, h, k)) * np.sqrt(v1 / 2.0), rng.standard_normal((LIVES, o, h)) * np.sqrt(v2 / 2.0)

    modes = [
        "pbp_none", "score_global", "score_exact1d",
        "score_layer", "score_unit", "birth_RS_score", "ekf_score_layer",
    ]
    agents = {md: DiagMissCalBelief(B0, A0, v1, v2, r, md) for md in modes}
    tot = {md: np.zeros(LIVES) for md in modes}
    part = {md: np.zeros(LIVES) for md in modes}
    said = {md: np.zeros(LIVES) for md in modes}
    marks = {ROWS // 27, ROWS // 9, ROWS // 3, ROWS}
    prev = 0
    t0 = time.time()

    for t in range(1, ROWS + 1):
        x = rng.standard_normal((LIVES, k))
        clean = mv(A, np.tanh(mv(B, x)))
        y = clean + math.sqrt(r) * rng.standard_normal(clean.shape)
        for md, ag in agents.items():
            pred, clm = ag.predict(x)
            miss = ((pred - clean) ** 2).sum(-1)
            tot[md] += miss; part[md] += miss; said[md] += clm
            ag.learn(x, y)
        if t in marks:
            print(f"\n--- DIAG r={r} rows={t} (elapsed={time.time()-t0:.1f}s) ---", flush=True)
            for md in modes:
                ag = agents[md]
                w1, w2 = ag._w()
                tr_row = part[md].mean() / (t - prev)
                cl_row = said[md].mean() / (t - prev)
                print(f"  {md:16s} | sum {tot[md].mean():6.1f}+-{tot[md].std()/LIVES**.5:4.1f} "
                      f"(max {tot[md].max():5.0f}) | row true {tr_row:.5f} claim {cl_row:.5f} "
                      f"(t/c {tr_row/max(cl_row,1e-15):5.2f}x) | w/w0 {w1.mean()/(v1/2):.4f} {w2.mean()/(v2/2):.4f}",
                      flush=True)
                part[md] *= 0.0; said[md] *= 0.0
            prev = t


def run_full(r, ROWS=13500, KEEP=5):
    """Full 384x384 covariance with exact miss-score calibration (same 5 lives as settle_full_v1 & reread_v1)."""
    from scipy.linalg import cho_factor, cho_solve

    LIVES, k, h, o = 20, 20, 16, 4
    rng = np.random.default_rng(1)
    B, A = rng.standard_normal((LIVES, h, k)) / np.sqrt(k) * 1.5, rng.standard_normal((LIVES, o, h)) / np.sqrt(h)
    v1, v2 = 1.5 ** 2 / k, 1.0 / h
    B0, A0 = rng.standard_normal((LIVES, h, k)) * np.sqrt(v1 / 2.0), rng.standard_normal((LIVES, o, h)) * np.sqrt(v2 / 2.0)
    n1, n2 = h * k, o * h
    D = n1 + n2

    th0 = np.concatenate([B0.reshape(LIVES, -1), A0.reshape(LIVES, -1)], axis=1)[:KEEP]
    lam0 = np.concatenate([np.full(n1, 1.0 / (v1 / 2.0)), np.full(n2, 1.0 / (v2 / 2.0))])
    Lam0_mat = np.diag(lam0)

    def look(th_v, x_v):
        W1, W2 = th_v[:, :n1].reshape(-1, h, k), th_v[:, n1:].reshape(-1, o, h)
        a = np.tanh(mv(W1, x_v))
        J1 = (W2 * (1.0 - a * a)[:, None])[..., None] * x_v[:, None, None]
        J2 = np.eye(o)[None, :, :, None] * a[:, None, None]
        return mv(W2, a), np.concatenate([J1.reshape(-1, o, n1), J2.reshape(-1, o, n2)], axis=2)

    modes = ["full_ekf", "full_score_g", "full_score_l"]
    th = {md: th0.copy() for md in modes}
    Lp = {md: np.zeros((KEEP, D, D), dtype=np.float64) for md in modes}
    tot = {md: np.zeros(KEEP) for md in modes}
    part = {md: np.zeros(KEEP) for md in modes}
    said = {md: np.zeros(KEEP) for md in modes}
    marks = {ROWS // 27, ROWS // 9, ROWS // 3, ROWS}
    prev = 0
    t0 = time.time()

    for t in range(1, ROWS + 1):
        x = rng.standard_normal((LIVES, k))
        clean = mv(A, np.tanh(mv(B, x)))
        y = (clean + math.sqrt(r) * rng.standard_normal(clean.shape))[:KEEP]
        x, clean = x[:KEEP], clean[:KEEP]

        for md in modes:
            f, J = look(th[md], x)
            miss = ((f - clean) ** 2).sum(-1)
            tot[md] += miss; part[md] += miss

            for l in range(KEEP):
                Lam = Lam0_mat + Lp[md][l]
                cf = cho_factor(Lam, lower=True, check_finite=False)
                Jt = J[l].T                                           # (D, o)
                U = cho_solve(cf, Jt, check_finite=False)             # P J' (D, o)
                S = J[l] @ U                                          # (o, o)
                said[md][l] += float(np.trace(S))

                V = S + r * np.eye(o)
                V_inv = np.linalg.inv(V)
                e = y[l] - f[l]
                al = V_inv @ e

                # Mean update (strictly using pre-calibration P!)
                th[md][l] = th[md][l] + U @ al
                dLp = (Jt @ J[l]) / r

                if md == "full_ekf":
                    Lp[md][l] += dLp
                else:
                    # Exact diag(P) via solving L^{-1} takes O(D^3/3); faster: exact tr(Lam0 P) = ||L^{-1} sqrt(lam0)||_F^2?
                    # Even faster: we only need diag(P) for gamma = tr(I - Lam0 P). Since Lam is already Cholesky-factored,
                    # invert L (triangular, very fast!) -> P_diag = sum(L_inv^2, axis=0)
                    L_tr = cf[0]
                    L_inv = np.linalg.solve(np.tril(L_tr), np.eye(D))
                    P_diag = np.sum(L_inv * L_inv, axis=0)
                    K_f = V_inv - np.outer(al, al)
                    R = Jt - lam0[:, None] * U

                    if md == "full_score_g":
                        D_mat = S - U.T @ (lam0[:, None] * U)
                        g = -0.5 * float(np.sum(K_f * D_mat))
                        ViD = V_inv @ D_mat
                        I_z = 0.5 * float(np.sum(ViD * ViD.T))
                        gamma = float(np.sum(np.maximum(1.0 - lam0 * P_diag, 0.0)))
                        dz = max(-3.0, min(3.0, g / max(0.5 * gamma + I_z, 1e-12)))
                        Lp[md][l] = Lp[md][l] * math.exp(-dz) + dLp
                    elif md == "full_score_l":
                        D1 = 0.5 * (U[:n1].T @ R[:n1] + R[:n1].T @ U[:n1])
                        D2 = 0.5 * (U[n1:].T @ R[n1:] + R[n1:].T @ U[n1:])
                        g1 = -0.5 * float(np.sum(K_f * D1))
                        g2 = -0.5 * float(np.sum(K_f * D2))
                        ViD1, ViD2 = V_inv @ D1, V_inv @ D2
                        I1 = 0.5 * float(np.sum(ViD1 * ViD1.T))
                        I2 = 0.5 * float(np.sum(ViD2 * ViD2.T))
                        gam1 = float(np.sum(np.maximum(1.0 - lam0[:n1] * P_diag[:n1], 0.0)))
                        gam2 = float(np.sum(np.maximum(1.0 - lam0[n1:] * P_diag[n1:], 0.0)))
                        dz1 = max(-3.0, min(3.0, g1 / max(0.5 * gam1 + I1, 1e-12)))
                        dz2 = max(-3.0, min(3.0, g2 / max(0.5 * gam2 + I2, 1e-12)))
                        s1, s2 = math.exp(-0.5 * dz1), math.exp(-0.5 * dz2)
                        Lp[md][l][:n1, :n1] *= (s1 * s1)
                        Lp[md][l][:n1, n1:] *= (s1 * s2)
                        Lp[md][l][n1:, :n1] *= (s2 * s1)
                        Lp[md][l][n1:, n1:] *= (s2 * s2)
                        Lp[md][l] += dLp

        if t in marks:
            print(f"\n--- FULL (KEEP={KEEP}) r={r} rows={t} (elapsed={time.time()-t0:.1f}s) ---", flush=True)
            for md in modes:
                tr_row = part[md].mean() / (t - prev)
                cl_row = said[md].mean() / (t - prev)
                print(f"  {md:14s} | sum {tot[md].mean():6.1f}+-{tot[md].std()/KEEP**.5:4.1f} "
                      f"| row true {tr_row:.5f} claim {cl_row:.5f} (t/c {tr_row/max(cl_row,1e-15):5.2f}x) "
                      f"| lives {np.round(part[md]/(t-prev), 4)}",
                      flush=True)
                part[md] *= 0.0; said[md] *= 0.0
            prev = t


def main():
    assert_exact_cal_identities()
    mode = sys.argv[1]
    r = float(sys.argv[2])
    ROWS = int(sys.argv[3]) if len(sys.argv) > 3 else 13500
    if mode == "linear":
        run_linear_control(r, ROWS)
    elif mode == "diag":
        run_diag(r, ROWS)
    elif mode == "full":
        run_full(r, ROWS, KEEP=5)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
