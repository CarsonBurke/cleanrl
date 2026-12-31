"""
Predictive-Likelihood Miss Calibration v2 — Menu Comparison of Scale Curvature H (Chosen H).

Exact theoretical finding from v1 (53503/53504):
  With denominator H in dz_t = g_z(t) / (H + I_z(t)), two exact theorems govern all scales H:
    1. Calibrated linear-world OU stationary variance (independent of p, r, o, T):
         Var(z_t) = 1 / (2 H - I_z(t)) ~ 1 / (2 H).
    2. Stale nonlinear-world inflow-outflow balance (inflow c_t / (p r) = outflow E[dz_t]):
         t_true - c_t = (2 o r / p) * H.
  In v1, H = gamma_t / 2 ~ p / 2 is the honest information about one constant scale and gives lag
  t_true - c_t = o * r (0.04 at r=.01, 0.40 at r=.1), matching 53503 and 53504 quantitatively.
  CHOSEN ITEMS (not derived from the objective here — see miss_cal_net_v3.py for derived H):
    - H in {gamma/2, sqrt(gamma/2), 1} was chosen from a menu asserting how fast the scale may move.
    - 1-step dz is clipped at +-3 (1D modes clipped at +-6); removed in v3.

This script compares those chosen H settings head-to-head on linear control (p=384), nonlinear diag
(2p memory < Adam's 3p, 20 lives), and nonlinear full (384x384, 5 lives):
  - gamma_half:   v1 baseline H = gamma/2 + I_z (lag = o*r, linear Var = 1/p)
  - sqrt_gamma:   H = sqrt(gamma/2) + I_z (lag = 0.29*r, linear Var = 0.036)
  - unit_1step:   H = 1 + I_z (exact unit-prior Laplace; lag = 0.021*r, linear Var ~ 0.5)
  - unit_exact1d: exact 1D mode argmax_z [l_t(z) - 0.5 z^2] (zero outlier overshoot)
  - exp1_exact1d: exact 1D mode argmax_z [l_t(z) - z - exp(-z)] (MaxEnt beta ~ Exp(1) prior)
  - unit_layer:   per-layer H = 1 + I_{z,k} (2p memory, zero dials)
  - ekf_unit:     pure 1-forward EKF diagonal + H = 1 + I_z (no GH, 2p memory, zero dials)

Pre-registered guesses (written before running):
1. Linear control (p=384, 20 lives, 13,500 rows, r in {0.01, 0.1}):
   - unit_1step / unit_exact1d: mean t/c in [0.8x, 1.5x], summed miss within 5% of exact_diag,
     wider per-life t/c spread (~0.5x-2.0x) than gamma_half (0.99x).
   - sqrt_gamma: mean t/c in [0.90x, 1.15x], summed miss within 2% of exact_diag.
   - exp1_exact1d: watch for slight upward z drift (higher claim) from Gumbel skewness.
2. Nonlinear diag (20-16-4, 20 lives, 13,500 rows, 2p memory < Adam's 3p):
   - r=0.01: unit_1step / unit_exact1d / sqrt_gamma slash t/c from 6.3x to [0.8x, 2.0x] and
     cut summed miss into [700, 1050] (vs Adam 1916, v1 1094).
   - r=0.1: slash t/c from 14.1x to [0.8x, 2.5x] and cut summed miss into [1700, 2300]
     (vs Adam 2756, v1 2461).
3. Nonlinear full (384x384, 5 lives, 13,500 rows):
   - full_unit / full_sqrt slash t/c to [0.8x, 2.0x] and drive late miss near reread_v1's
     0.00028 (r=.01) / 0.0029 (r=.1).

Usage: python miss_cal_net_v2.py <mode: linear|diag|full> <r> [rows=13500]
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
from benchmarks.session_theory_v1.neon.regret.miss_cal_net_v1 import (
    _ll_diag,
    _diag_score_and_fisher,
    assert_exact_cal_identities,
)


def _solve_1d_mode_prior(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, prior="unit"):
    """Exact 1D mode of l_t(z) + log p(z) for prior in {'unit' (-0.5 z^2), 'exp1' (-z - e^{-z})}."""
    L = M1.shape[0]
    z = np.zeros(L, dtype=np.float64)
    for _ in range(15):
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
        if prior == "unit":
            grad = g_all - z
            curv = np.maximum(I_all + 1.0, 1e-12)
        elif prior == "exp1":
            grad = g_all - 1.0 + ez
            curv = np.maximum(I_all + ez, 1e-12)
        else:
            raise ValueError(prior)
        step = np.clip(grad / curv, -1.5, 1.5)
        z = np.clip(z + step, -6.0, 6.0)
        if np.max(np.abs(grad)) < 1e-5:
            break
    return z


def assert_v2_modes():
    """Verify exact 1D modes for unit and exp1 priors achieve near-zero gradient."""
    assert_exact_cal_identities()
    rng = np.random.default_rng(23)
    L, k, h, o = 2, 8, 5, 3
    r = 0.05
    M1 = rng.standard_normal((L, h, k)) * 0.4
    M2 = rng.standard_normal((L, o, h)) * 0.4
    lam0_1, lam0_2 = 8.0, 12.0
    Lp1 = rng.uniform(5.0, 50.0, size=(L, h, k))
    Lp2 = rng.uniform(5.0, 50.0, size=(L, o, h))
    x = rng.standard_normal((L, k))
    y = rng.standard_normal((L, o))
    eps = 1e-6
    for prior in ("unit", "exp1"):
        z = _solve_1d_mode_prior(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, prior)
        def obj(zv):
            ll = _ll_diag(M1, M2, Lp1, Lp2, lam0_1, lam0_2, x, y, r, zv[:, None, None], zv[:, None, None])
            return ll - (0.5 * zv * zv if prior == "unit" else zv + np.exp(-zv))
        assert np.all(obj(z) >= obj(np.zeros(L)) - 1e-12)
        grad_fd = (obj(z + eps) - obj(z - eps)) / (2 * eps)
        assert np.max(np.abs(grad_fd)) < 1e-4, (prior, z, grad_fd)


class DiagMissCalV2:
    """
    2p-memory (< Adam's 3p) diagonal Gaussian belief with zero-dial miss calibration.
    mode in {"gamma_half", "sqrt_gamma", "unit_1step", "unit_exact1d", "exp1_exact1d",
             "unit_layer", "ekf_unit"}.
    """
    def __init__(self, B0, A0, v1, v2, r, mode="unit_1step"):
        self.M1, self.M2 = B0.copy(), A0.copy()
        self.lam0_1 = 1.0 / (v1 / 2.0)
        self.lam0_2 = 1.0 / (v2 / 2.0)
        self.Lp1 = np.zeros_like(B0)
        self.Lp2 = np.zeros_like(A0)
        self.r = r
        self.mode = mode

    def _w(self):
        return 1.0 / (self.lam0_1 + self.Lp1), 1.0 / (self.lam0_2 + self.Lp2)

    def predict(self, x):
        w1, w2 = self._w()
        self.mu = mv(self.M1, x)
        if self.mode == "ekf_unit":
            a = np.tanh(self.mu)
            self.a = a
            self.ap = 1.0 - a * a
            self.yhat = mv(self.M2, a)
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

        if self.mode == "ekf_unit":
            a, ap = self.a, self.ap
            s_x = mv(w1, x * x)
            J1_eff = self.M2 * ap[:, None, :]
            V = self.r * np.eye(o)[None] + np.einsum("loj,lj,lkj->lok", J1_eff, s_x, J1_eff)
            V[:, np.arange(o), np.arange(o)] += mv(w2, a * a)
            V_inv = np.linalg.inv(V)
            alpha = mv(V_inv, e)
            K = V_inv - alpha[..., :, None] * alpha[..., None, :]
            dw1 = w1 * np.maximum(1.0 - self.lam0_1 * w1, 0.0)
            dw2 = w2 * np.maximum(1.0 - self.lam0_2 * w2, 0.0)
            ds_x = mv(dw1, x * x)
            D = np.einsum("loj,lj,lkj->lok", J1_eff, ds_x, J1_eff)
            D[:, np.arange(o), np.arange(o)] += np.einsum("loh,lh->lo", dw2, a * a)
            g = -0.5 * np.einsum("loi,lio->l", K, D)
            ViD = V_inv @ D
            I_z = 0.5 * np.einsum("loi,lio->l", ViD, ViD)
            dz = np.clip(g / (1.0 + I_z), -3.0, 3.0)
            fac = np.exp(-dz)[:, None, None]

            gM2 = alpha[..., :, None] * a[:, None, :]
            gM1 = np.einsum("loj,lo->lj", J1_eff, alpha)[..., None] * x[:, None, :]
            self.M1 = self.M1 + w1 * gM1
            self.M2 = self.M2 + w2 * gM2
            v_j1 = np.einsum("loj,lok,lkj->lj", J1_eff, V_inv, J1_eff)[..., None] * (x * x)[:, None, :]
            v_j2 = np.diagonal(V_inv, axis1=-2, axis2=-1)[..., :, None] * (a * a)[:, None, :]
            w1_new = np.clip(w1 - (w1 * w1) * v_j1, 1e-12, 1.0 / self.lam0_1)
            w2_new = np.clip(w2 - (w2 * w2) * v_j2, 1e-12, 1.0 / self.lam0_2)
            dL1 = np.maximum(1.0 / w1_new - 1.0 / w1, 0.0)
            dL2 = np.maximum(1.0 / w2_new - 1.0 / w2, 0.0)
            self.Lp1 = np.maximum(self.Lp1 * fac + dL1, 0.0)
            self.Lp2 = np.maximum(self.Lp2 * fac + dL2, 0.0)
            return

        a_bar, a2_bar, va, da_dm, da_ds, da2_dm, da2_ds, dva_dm, dva_ds = self.moms
        (V, V_inv, alpha, K, K_diag,
         g_all, I_all, g1, I1, g2, I2, *_) = _diag_score_and_fisher(
            self.M2, w1, w2, self.lam0_1, self.lam0_2, x, e, self.moms, self.r
        )
        g_dof1 = np.maximum(1.0 - self.lam0_1 * w1, 0.0)
        g_dof2 = np.maximum(1.0 - self.lam0_2 * w2, 0.0)
        gamma_tot = g_dof1.sum((-1, -2)) + g_dof2.sum((-1, -2))

        if self.mode == "gamma_half":
            dz = np.clip(g_all / np.maximum(0.5 * gamma_tot + I_all, 1e-12), -3.0, 3.0)
            fac1 = fac2 = np.exp(-dz)[:, None, None]
        elif self.mode == "sqrt_gamma":
            dz = np.clip(g_all / np.maximum(np.sqrt(np.maximum(0.5 * gamma_tot, 1.0)) + I_all, 1e-12), -3.0, 3.0)
            fac1 = fac2 = np.exp(-dz)[:, None, None]
        elif self.mode == "unit_1step":
            dz = np.clip(g_all / (1.0 + I_all), -3.0, 3.0)
            fac1 = fac2 = np.exp(-dz)[:, None, None]
        elif self.mode == "unit_exact1d":
            dz = _solve_1d_mode_prior(self.M1, self.M2, self.Lp1, self.Lp2, self.lam0_1, self.lam0_2, x, y, self.r, "unit")
            fac1 = fac2 = np.exp(-dz)[:, None, None]
        elif self.mode == "exp1_exact1d":
            dz = _solve_1d_mode_prior(self.M1, self.M2, self.Lp1, self.Lp2, self.lam0_1, self.lam0_2, x, y, self.r, "exp1")
            fac1 = fac2 = np.exp(-dz)[:, None, None]
        elif self.mode == "unit_layer":
            dz1 = np.clip(g1 / (1.0 + I1), -3.0, 3.0)
            dz2 = np.clip(g2 / (1.0 + I2), -3.0, 3.0)
            fac1 = np.exp(-dz1)[:, None, None]
            fac2 = np.exp(-dz2)[:, None, None]
        else:
            raise ValueError(self.mode)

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

        self.Lp1 = np.maximum(self.Lp1 * fac1 + dL1, 0.0)
        self.Lp2 = np.maximum(self.Lp2 * fac2 + dL2, 0.0)


def run_linear_control(r, ROWS=13500):
    LIVES, k, o = 20, 96, 4
    v0 = 1.0 / (2.0 * k)
    lam0 = 1.0 / v0
    rng = np.random.default_rng(1)
    W = rng.standard_normal((LIVES, o, k)) / np.sqrt(k)
    W0 = rng.standard_normal((LIVES, o, k)) * np.sqrt(v0)

    modes = ["exact_diag", "gamma_half", "sqrt_gamma", "unit_1step", "exp1_1d"]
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
            S = mv(w, x2)
            V = r + S
            miss = ((yhat - clean) ** 2).sum(-1)
            tot[md] += miss; part[md] += miss; said[md] += S.sum(-1)

            e = y - yhat
            dw = w * np.maximum(1.0 - lam0 * w, 0.0)
            D = mv(dw, x2)
            g = (0.5 * (e * e * D / (V * V) - D / V)).sum(-1)
            I_z = (0.5 * (D / V) ** 2).sum(-1)
            gamma = np.maximum(1.0 - lam0 * w, 0.0).sum((-1, -2))

            if md == "exact_diag":
                fac = np.ones((LIVES, 1, 1))
            elif md == "gamma_half":
                dz = np.clip(g / np.maximum(0.5 * gamma + I_z, 1e-12), -3.0, 3.0)
                fac = np.exp(-dz)[:, None, None]
            elif md == "sqrt_gamma":
                dz = np.clip(g / np.maximum(np.sqrt(np.maximum(0.5 * gamma, 1.0)) + I_z, 1e-12), -3.0, 3.0)
                fac = np.exp(-dz)[:, None, None]
            elif md == "unit_1step":
                dz = np.clip(g / (1.0 + I_z), -3.0, 3.0)
                fac = np.exp(-dz)[:, None, None]
            elif md == "exp1_1d":
                z = np.zeros(LIVES)
                for _ in range(5):
                    ez = np.exp(-z)
                    wz = 1.0 / (lam0 + ez[:, None, None] * Lp[md])
                    Sz = mv(wz, x2); Vz = r + Sz
                    Dz = mv(wz * np.maximum(1.0 - lam0 * wz, 0.0), x2)
                    gz = (0.5 * (e * e * Dz / (Vz * Vz) - Dz / Vz)).sum(-1)
                    Iz = (0.5 * (Dz / Vz) ** 2).sum(-1)
                    z = np.clip(z + np.clip((gz - 1.0 + ez) / (Iz + ez), -1.5, 1.5), -6.0, 6.0)
                fac = np.exp(-z)[:, None, None]

            M[md] = M[md] + w * x[:, None, :] * (e / V)[..., None]
            w_new = np.maximum(w - (w * w) * x2[:, None, :] / V[..., None], 1e-12)
            dL = np.maximum(1.0 / w_new - 1.0 / w, 0.0)
            Lp[md] = np.maximum(Lp[md] * fac + dL, 0.0)

        if t in marks:
            print(f"\n--- LINEAR CONTROL (p=384) r={r} rows={t} (elapsed={time.time()-t0:.1f}s) ---", flush=True)
            for md in modes:
                tr_row = part[md].mean() / (t - prev)
                cl_row = said[md].mean() / (t - prev)
                ratios = (part[md] / np.maximum(said[md], 1e-15))
                print(f"  {md:14s} | sum {tot[md].mean():6.1f}+-{tot[md].std()/LIVES**.5:3.1f} "
                      f"| row true {tr_row:.5f} claim {cl_row:.5f} (t/c {tr_row/max(cl_row,1e-15):4.2f}x, "
                      f"per-life [{ratios.min():.2f}, {ratios.max():.2f}])", flush=True)
                part[md] *= 0.0; said[md] *= 0.0
            prev = t


def run_diag(r, ROWS=13500):
    LIVES, k, h, o = 20, 20, 16, 4
    rng = np.random.default_rng(1)
    B, A = rng.standard_normal((LIVES, h, k)) / np.sqrt(k) * 1.5, rng.standard_normal((LIVES, o, h)) / np.sqrt(h)
    v1, v2 = 1.5 ** 2 / k, 1.0 / h
    B0, A0 = rng.standard_normal((LIVES, h, k)) * np.sqrt(v1 / 2.0), rng.standard_normal((LIVES, o, h)) * np.sqrt(v2 / 2.0)

    modes = ["gamma_half", "sqrt_gamma", "unit_1step", "unit_exact1d", "exp1_exact1d", "unit_layer", "ekf_unit"]
    agents = {md: DiagMissCalV2(B0, A0, v1, v2, r, md) for md in modes}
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
            print(f"\n--- DIAG v2 r={r} rows={t} (elapsed={time.time()-t0:.1f}s) ---", flush=True)
            for md in modes:
                ag = agents[md]
                w1, w2 = ag._w()
                tr_row = part[md].mean() / (t - prev)
                cl_row = said[md].mean() / (t - prev)
                ratios = part[md] / np.maximum(said[md], 1e-15)
                print(f"  {md:14s} | sum {tot[md].mean():6.1f}+-{tot[md].std()/LIVES**.5:4.1f} "
                      f"(max {tot[md].max():5.0f}) | row true {tr_row:.5f} claim {cl_row:.5f} "
                      f"(t/c {tr_row/max(cl_row,1e-15):5.2f}x, med {np.median(ratios):4.2f}x) "
                      f"| w/w0 {w1.mean()/(v1/2):.4f} {w2.mean()/(v2/2):.4f}",
                      flush=True)
                part[md] *= 0.0; said[md] *= 0.0
            prev = t


def run_full(r, ROWS=13500, KEEP=5):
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

    modes = ["full_sqrt", "full_unit"]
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
                Jt = J[l].T
                U = cho_solve(cf, Jt, check_finite=False)
                S = J[l] @ U
                said[md][l] += float(np.trace(S))

                V = S + r * np.eye(o)
                V_inv = np.linalg.inv(V)
                e = y[l] - f[l]
                al = V_inv @ e
                th[md][l] = th[md][l] + U @ al
                dLp = (Jt @ J[l]) / r

                K_f = V_inv - np.outer(al, al)
                D_mat = S - U.T @ (lam0[:, None] * U)
                g = -0.5 * float(np.sum(K_f * D_mat))
                ViD = V_inv @ D_mat
                I_z = 0.5 * float(np.sum(ViD * ViD.T))

                if md == "full_unit":
                    dz = max(-3.0, min(3.0, g / (1.0 + I_z)))
                else:
                    L_inv = np.linalg.solve(np.tril(cf[0]), np.eye(D))
                    P_diag = np.sum(L_inv * L_inv, axis=0)
                    gamma = float(np.sum(np.maximum(1.0 - lam0 * P_diag, 0.0)))
                    dz = max(-3.0, min(3.0, g / max(math.sqrt(max(0.5 * gamma, 1.0)) + I_z, 1e-12)))
                Lp[md][l] = Lp[md][l] * math.exp(-dz) + dLp

        if t in marks:
            print(f"\n--- FULL v2 (KEEP={KEEP}) r={r} rows={t} (elapsed={time.time()-t0:.1f}s) ---", flush=True)
            for md in modes:
                tr_row = part[md].mean() / (t - prev)
                cl_row = said[md].mean() / (t - prev)
                print(f"  {md:12s} | sum {tot[md].mean():6.1f}+-{tot[md].std()/KEEP**.5:4.1f} "
                      f"| row true {tr_row:.5f} claim {cl_row:.5f} (t/c {tr_row/max(cl_row,1e-15):5.2f}x) "
                      f"| lives {np.round(part[md]/(t-prev), 5)}",
                      flush=True)
                part[md] *= 0.0; said[md] *= 0.0
            prev = t


def main():
    assert_v2_modes()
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
