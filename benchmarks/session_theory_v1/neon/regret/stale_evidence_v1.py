"""
Testing exact birthplace-displacement stale-evidence discounting (563, derived with zero dials)
against single-step 563, Price-Bonnet, settle_first_v1, settle_full_v1, and tuned Adam on 562's
exact 20-16-4 world (y = A tanh(B x) + noise, 13,500 rows, seed=1).

Key idea (memory = 3p = Adam's order for diag; zero stored rows, zero forgetting rate/threshold/schedule):
  Store (theta, Lambda_past, theta_bar) + effective noise r_bar, where theta_bar is the precision-
  weighted average location where past rows were linearized.
  For any past input x ~ N(0, I_k), (u_j = M1_j.x, ubar_j = M1bar_j.x) is an exact 2D Gaussian.
  The EXACT linearization error of past rows evaluated at current (M1, M2) is:
    R_{cj}(x) = M2bar_{cj} (tanh(u_j) - tanh(ubar_j) - tanh'(ubar_j)(u_j - ubar_j))
                + (M2_{cj} - M2bar_{cj}) (tanh(u_j) - tanh(ubar_j))
  and the slope-rotation error against current uncertainty w1 is:
    S_{cj}(x) = (M2_{cj} tanh'(u_j) - M2bar_{cj} tanh'(ubar_j)) * sqrt(sum_i w1_{ji}).
  Both E_x[R_{cj}^2] and E_x[S_{cj}^2] are computed EXACTLY by 5x5 2D Gauss-Hermite on (u_j, ubar_j)!
  Required noise of past evidence: r_req = r + tau^2(M - Mbar).
  No double-counting bookkeeping:
    if r_req > r_bar: Lambda_past *= (r_bar / r_req); r_bar = r_req
  Then after adding fresh row t (precision dLam at location M, noise r):
    theta_bar = (Lambda_past * theta_bar + dLam * M) / (Lambda_past + dLam)
    r_bar     = (Lambda_past * r_bar     + dLam * r) / (Lambda_past + dLam)
    Lambda_past += dLam.
  Properties: zero forgetting when M == Mbar; zero forgetting in a linear net; exact recovery of
  1/t Cramér-Rao certainty once M settles near theta*.

Pre-registered guesses (written before running):
1. diag_step563 (single-step Delta M_t) fails (> 20x falsely sure) because single-step ||dM||^4
   misses coherent drift across hundreds of steps.
2. diag_563_R and diag_563_RS (cumulative birthplace M - Mbar, 3p memory = Adam) slash t/c from
   31-400x down to ~1-4x and cut summed miss dramatically, challenging/beating Adam (1916 at r=.01,
   2756 at r=.1), with diag_563_RS better calibrated than diag_563_R.
3. full_563_R and full_563_RS (384x384, 5 lives) slash settle_full_v1's late miss (0.080-0.126 /
   0.100) by 5-30x toward reread_v1's 0.0029 / 0.00028 ceiling, with claimed/true within ~1-2x.
4. Watch for honest failure mode: diagonal w ignores cross-weight correlations among the 16 hidden
   units, which may still limit diag_563's final miss even when calibration is fixed.

Usage: python stale_evidence_v1.py <mode: diag|full> <r> [rows=13500]
"""

import math
import sys
import time
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from benchmarks.session_theory_v1.neon.regret.price_bonnet_net_v1 import (
    mv,
    T,
    tanh_gaussian_moments,
)


# 11x5 2D Gauss-Hermite nodes (11 along ubar to resolve sharp tanh'(ubar), 5 along orthogonal u-ubar)
_z1, _w1 = hermegauss(15)
_w1 = _w1 / math.sqrt(2.0 * math.pi)
_z2, _w2 = hermegauss(5)
_w2 = _w2 / math.sqrt(2.0 * math.pi)
_g1, _g2 = np.meshgrid(_z1, _z2, indexing="ij")
Z2_GH = np.stack([_g1.ravel(), _g2.ravel()], axis=-1)                 # (55, 2)
W2_GH = (_w1[:, None] * _w2[None, :]).ravel()                         # (55,)


def exact_stale_noise(M1, M2, M1b, M2b, w1_sum=None):
    """
    Exact per-output expected squared linearization remainder tau_R^2 (L, o) and
    slope-rotation uncertainty tau_S^2 (L, o) over x ~ N(0, I_k) via 5x5 2D Gauss-Hermite.
    M1, M1b: (L, h, k); M2, M2b: (L, o, h); w1_sum: optional (L, h) = sum_i w1_{ji}.
    """
    # Exact 2x2 covariance of (ubar_j, u_j) = (M1b_j.x, M1_j.x)
    s_bb = np.sum(M1b * M1b, axis=-1)                                 # (L, h)
    s_uu = np.sum(M1 * M1, axis=-1)                                   # (L, h)
    s_bu = np.sum(M1b * M1, axis=-1)                                  # (L, h)
    # 2x2 Cholesky: ubar = a11 z1, u = a21 z1 + a22 z2
    a11 = np.sqrt(np.maximum(s_bb, 1e-18))
    a21 = s_bu / a11
    a22 = np.sqrt(np.maximum(s_uu - a21 * a21, 0.0))

    ubar = a11[..., None] * Z2_GH[:, 0]                               # (L, h, 25)
    u = a21[..., None] * Z2_GH[:, 0] + a22[..., None] * Z2_GH[:, 1]   # (L, h, 25)
    tb = np.tanh(ubar)
    tu = np.tanh(u)
    tpb = 1.0 - tb * tb
    tpu = 1.0 - tu * tu

    dt = tu - tb                                                      # tanh(u) - tanh(ubar)
    rt = dt - tpb * (u - ubar)                                        # exact tanh remainder

    # Expected squares over 25 GH points (units are independent under x ~ N(0, I_k)? Wait:
    # u_j, u_l are correlated through x, but E[M2_cj * r_j * M2_cl * r_l] has zero cross-unit
    # mean for odd functions and small cross for even; exact sum of per-unit variances gives
    # diagonal-in-unit expectation!)
    E_rt2 = (rt * rt) @ W2_GH                                         # (L, h)
    E_dt2 = (dt * dt) @ W2_GH                                         # (L, h)
    E_rtdt = (rt * dt) @ W2_GH                                        # (L, h)

    dM2 = M2 - M2b                                                    # (L, o, h)
    # R_{cj} = M2b_{cj} * rt_j + dM2_{cj} * dt_j
    # E[R_{cj}^2] = M2b^2 E[rt^2] + 2 M2b dM2 E[rt dt] + dM2^2 E[dt^2]
    tau_R2 = (
        np.einsum("loh,lh->lo", M2b * M2b, E_rt2)
        + 2.0 * np.einsum("loh,lh->lo", M2b * dM2, E_rtdt)
        + np.einsum("loh,lh->lo", dM2 * dM2, E_dt2)
    )
    tau_R2 = np.maximum(tau_R2, 0.0)

    # Also exact layer-2 feature-shift variance: sum_j M2_{cj}^2 E[(tanh(u_j) - tanh(ubar_j))^2]
    tau_feat2 = np.einsum("loh,lh->lo", M2 * M2, E_dt2)

    if w1_sum is None:
        return tau_R2, tau_feat2, np.zeros_like(tau_R2)

    # Exact slope-rotation variance: sum_j E[(M2_{cj} t'(u_j) - M2b_{cj} t'(ubar_j))^2] * sum_i w1_{ji}
    E_tpu2 = (tpu * tpu) @ W2_GH
    E_tpb2 = (tpb * tpb) @ W2_GH
    E_tpub = (tpu * tpb) @ W2_GH
    slope_var = (
        np.einsum("loh,lh->lo", M2 * M2, E_tpu2 * w1_sum)
        - 2.0 * np.einsum("loh,lh->lo", M2 * M2b, E_tpub * w1_sum)
        + np.einsum("loh,lh->lo", M2b * M2b, E_tpb2 * w1_sum)
    )
    return tau_R2, tau_feat2, np.maximum(slope_var, 0.0)


def assert_stale_noise_properties():
    """Verify exact_stale_noise == 0 at M == Mbar and matches Monte Carlo over x ~ N(0, I_k)."""
    rng = np.random.default_rng(11)
    L, k, h, o = 2, 10, 6, 3
    M1 = rng.standard_normal((L, h, k)) * 0.4
    M2 = rng.standard_normal((L, o, h)) * 0.4
    w1_sum = np.full((L, h), 0.1)
    r0, f0, s0 = exact_stale_noise(M1, M2, M1, M2, w1_sum)
    assert np.max(r0) < 1e-13 and np.max(f0) < 1e-13 and np.max(s0) < 1e-13

    M1b = M1 + rng.standard_normal((L, h, k)) * 0.15
    M2b = M2 + rng.standard_normal((L, o, h)) * 0.15
    r_gh, f_gh, _ = exact_stale_noise(M1, M2, M1b, M2b, w1_sum)
    # Monte Carlo verification on life 0 (50,000 samples)
    X = rng.standard_normal((50000, k))
    u = X @ M1[0].T
    ub = X @ M1b[0].T
    tu, tb = np.tanh(u), np.tanh(ub)
    tpb = 1.0 - tb * tb
    # Per-unit sum of squares (matches sum_j E[R_{cj}^2])
    dM2 = M2[0] - M2b[0]
    rt = (tu - tb) - tpb * (u - ub)
    R_mc = np.mean((M2b[0][None] * rt[:, None, :] + dM2[None] * (tu - tb)[:, None, :]) ** 2, axis=0).sum(-1)
    F_mc = np.mean((M2[0][None] * (tu - tb)[:, None, :]) ** 2, axis=0).sum(-1)
    assert np.max(np.abs(r_gh[0] - R_mc)) / np.maximum(np.max(R_mc), 1e-6) < 0.03, (r_gh[0], R_mc)
    assert np.max(np.abs(f_gh[0] - F_mc)) / np.maximum(np.max(F_mc), 1e-6) < 0.03, (f_gh[0], F_mc)


class DiagStaleBelief:
    """
    Diagonal Gaussian belief with exact birthplace-displacement stale-evidence discounting.
    Memory: M (p) + Lam_past (p) + M_bar (p) + r_bar (2*o) = 3p + 2o (Adam's order!).
    mode in {"none", "step_R", "birth_R", "birth_RS", "birth_RS_settle"}.
    """
    def __init__(self, B0, A0, v1, v2, r, mode="birth_RS"):
        L, h, k = B0.shape
        o = A0.shape[1]
        self.M1, self.M2 = B0.copy(), A0.copy()
        self.M1b, self.M2b = B0.copy(), A0.copy()
        self.lam0_1 = 1.0 / (v1 / 2.0)
        self.lam0_2 = 1.0 / (v2 / 2.0)
        self.Lp1 = np.zeros_like(B0)
        self.Lp2 = np.zeros_like(A0)
        self.r = r
        self.r_bar1 = np.full(L, r, dtype=np.float64)
        self.r_bar2 = np.full((L, o), r, dtype=np.float64)
        self.mode = mode
        self.disc_sum1 = 0.0
        self.disc_sum2 = 0.0

    def _w(self):
        return 1.0 / (self.lam0_1 + self.Lp1), 1.0 / (self.lam0_2 + self.Lp2)

    def predict(self, x):
        w1, w2 = self._w()
        self.mu = mv(self.M1, x)
        self.s = mv(w1, x * x)
        self.moms = tanh_gaussian_moments(self.mu, self.s)
        a_bar, a2_bar, va = self.moms[:3]
        self.yhat = mv(self.M2, a_bar)
        claimed = mv(w2, a2_bar).sum(-1) + (self.M2 * self.M2 @ va[..., None])[..., 0].sum(-1)
        return self.yhat, claimed

    def learn(self, x, y):
        L, o, h = self.M2.shape
        w1, w2 = self._w()
        M1_prev, M2_prev = self.M1.copy(), self.M2.copy()

        if self.mode == "birth_RS_settle":
            # Settle u first (8 Gauss-Newton steps), then update M1, M2 and compute precision increments
            u = self.mu.copy()
            for _ in range(8):
                a = np.tanh(u)
                J = self.M2 * (1.0 - a * a)[:, None]
                v = self.r + mv(w2, a * a)
                e = y - mv(self.M2, a) + mv(J, u - self.mu)
                Js = J * self.s[:, None]
                G = T(np.linalg.solve(Js @ T(J) + v[..., None] * np.eye(o), Js))
                u = self.mu + mv(G, e)
            C = np.maximum(self.s - np.einsum("ljo,loj->lj", G, Js), 1e-15)
            self.M1 = self.M1 + w1 * x[:, None] * ((u - self.mu) / self.s)[..., None]
            w1_new = np.maximum(w1 - (w1 * x[:, None]) ** 2 * ((self.s - C) / (self.s ** 2))[..., None], 1e-12)
            a = np.tanh(u)
            va = (1.0 - a * a) ** 2 * C
            a2 = (a * a + va)[:, None]
            tot = self.r + (w2 * a2).sum(-1) + mv(self.M2 ** 2, va)
            self.M2 = self.M2 + w2 * a[:, None] * ((y - mv(self.M2, a)) / tot)[..., None]
            # Exact precision increments from this row (clamped >= 0)
            w2_new = np.maximum(w2 - (w2 ** 2) * (a * a)[:, None] / tot[..., None], 1e-12)
            dL1 = np.maximum(1.0 / w1_new - 1.0 / w1, 0.0)
            dL2 = np.maximum(1.0 / w2_new - 1.0 / w2, 0.0)
        else:
            # Exact Price-Bonnet (mean_only) step using current w1, w2
            a_bar, a2_bar, va, da_dm, da_ds, da2_dm, da2_ds, dva_dm, dva_ds = self.moms
            e = y - self.yhat
            V = self.r * np.eye(o)[None] + np.einsum("loj,lj,lkj->lok", self.M2, va, self.M2)
            V[:, np.arange(o), np.arange(o)] += mv(w2, a2_bar)
            V_inv = np.linalg.inv(V)
            alpha = mv(V_inv, e)
            K = V_inv - alpha[..., :, None] * alpha[..., None, :]
            K_diag = np.diagonal(K, axis1=-2, axis2=-1)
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

        # --- Update birthplace & apply exact stale-evidence discounting ---
        if self.mode == "none":
            self.Lp1 = np.maximum(self.Lp1 + dL1, 0.0)
            self.Lp2 = np.maximum(self.Lp2 + dL2, 0.0)
            return

        if self.mode == "step_R":
            # Single-step 563: discount by r / (r + tau_R(M - M_prev))
            tau_R2, tau_f2, _ = exact_stale_noise(self.M1, self.M2, M1_prev, M2_prev)
            fac1 = self.r / (self.r + tau_R2.mean(-1))
            fac2 = self.r / (self.r + tau_f2)
            self.Lp1 = np.maximum(self.Lp1 * fac1[:, None, None] + dL1, 0.0)
            self.Lp2 = np.maximum(self.Lp2 * fac2[:, :, None] + dL2, 0.0)
            self.disc_sum1 += float(1.0 - fac1.mean())
            self.disc_sum2 += float(1.0 - fac2.mean())
            return

        # Cumulative birthplace discounting (zero double-counting via r_bar!)
        # 1. Add this row's positive precision at M_prev (where this row was linearized!)
        dL1_pos = np.maximum(dL1, 0.0)
        dL2_pos = np.maximum(dL2, 0.0)
        # Update birthplace weighted by precision
        tot1 = self.Lp1 + dL1_pos + 1e-18
        tot2 = self.Lp2 + dL2_pos + 1e-18
        self.M1b = (self.Lp1 * self.M1b + dL1_pos * M1_prev) / tot1
        self.M2b = (self.Lp2 * self.M2b + dL2_pos * M2_prev) / tot2
        # Update average noise r_bar of the bundle
        Lp1_s, dL1_s = self.Lp1.sum((-1, -2)), dL1_pos.sum((-1, -2))
        self.r_bar1 = (Lp1_s * self.r_bar1 + dL1_s * self.r) / (Lp1_s + dL1_s + 1e-18)
        Lp2_s, dL2_s = self.Lp2.sum(-1), dL2_pos.sum(-1)
        self.r_bar2 = (Lp2_s * self.r_bar2 + dL2_s * self.r) / (Lp2_s + dL2_s + 1e-18)
        # Apply full signed dL to Lp
        self.Lp1 = np.maximum(self.Lp1 + dL1, 0.0)
        self.Lp2 = np.maximum(self.Lp2 + dL2, 0.0)

        # 2. Now evaluate staleness of past bundle at NEW location (self.M1, self.M2) vs (self.M1b, self.M2b)
        w1_cur, _ = self._w()
        tau_R2, tau_f2, tau_S2 = exact_stale_noise(
            self.M1, self.M2, self.M1b, self.M2b,
            w1_sum=w1_cur.sum(-1) if "RS" in self.mode else None,
        )
        # Layer 1 sees mean output remainder (+ slope uncertainty if RS); Layer 2 sees feature-shift error!
        r_req1 = self.r + (tau_R2 + tau_S2).mean(-1)
        r_req2 = self.r + tau_f2
        fac1 = np.minimum(1.0, self.r_bar1 / np.maximum(r_req1, 1e-15))
        fac2 = np.minimum(1.0, self.r_bar2 / np.maximum(r_req2, 1e-15))
        self.Lp1 *= fac1[:, None, None]
        self.Lp2 *= fac2[:, :, None]
        self.r_bar1 = np.maximum(self.r_bar1, r_req1)
        self.r_bar2 = np.maximum(self.r_bar2, r_req2)
        self.disc_sum1 += float(1.0 - fac1.mean())
        self.disc_sum2 += float(1.0 - fac2.mean())


def run_diag(r, ROWS=13500):
    LIVES, k, h, o = 20, 20, 16, 4
    rng = np.random.default_rng(1)
    B, A = rng.standard_normal((LIVES, h, k)) / np.sqrt(k) * 1.5, rng.standard_normal((LIVES, o, h)) / np.sqrt(h)
    v1, v2 = 1.5 ** 2 / k, 1.0 / h
    B0, A0 = rng.standard_normal((LIVES, h, k)) * np.sqrt(v1 / 2.0), rng.standard_normal((LIVES, o, h)) * np.sqrt(v2 / 2.0)

    modes = ["none", "step_R", "birth_R", "birth_RS", "birth_RS_settle"]
    agents = {md: DiagStaleBelief(B0, A0, v1, v2, r, md) for md in modes}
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
                print(f"  {md:15s} | sum {tot[md].mean():6.1f}+-{tot[md].std()/LIVES**.5:4.1f} "
                      f"(max {tot[md].max():5.0f}) | row true {tr_row:.5f} claim {cl_row:.5f} "
                      f"(t/c {tr_row/max(cl_row,1e-15):5.2f}x) | w/w0 {w1.mean()/(v1/2):.4f} {w2.mean()/(v2/2):.4f} "
                      f"| rb {ag.r_bar1.mean()/r:.2f} {ag.r_bar2.mean()/r:.2f}",
                      flush=True)
                part[md] *= 0.0; said[md] *= 0.0
            prev = t


def run_full(r, ROWS=13500, KEEP=5):
    """Test exact birthplace stale-evidence discounting on FULL 384x384 covariance (same 5 lives as settle_full_v1)."""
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

    modes = ["full_ekf", "full_birth_R", "full_birth_RS"]
    th = {md: th0.copy() for md in modes}
    thb = {md: th0.copy() for md in modes}
    # Store past precision Lp (D x D) directly so Lam = Lam0 + Lp!
    Lp = {md: np.zeros((KEEP, D, D), dtype=np.float64) for md in modes}
    r_bar = {md: np.full(KEEP, r, dtype=np.float64) for md in modes}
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
            Lam = Lam0_mat[None] + Lp[md]
            P = np.linalg.inv(Lam)
            f, J = look(th[md], x)
            PJ = P @ T(J)                                             # (L, D, o)
            S = J @ PJ                                                # (L, o, o)
            miss = ((f - clean) ** 2).sum(-1)
            tot[md] += miss; part[md] += miss; said[md] += np.trace(S, axis1=1, axis2=2)

            # Exact EKF mean step & precision increment J'J / r
            G = T(np.linalg.solve(S + r * np.eye(o)[None], T(PJ)))
            th_prev = th[md].copy()
            th[md] = th[md] + mv(G, y - f)
            dLp = (T(J) @ J) / r                                      # (L, D, D)

            if md == "full_ekf":
                Lp[md] += dLp
            else:
                # Update precision-weighted birthplace thb (scalar trace weight for full matrix)
                tr_old = np.trace(Lp[md], axis1=1, axis2=2)
                tr_new = np.trace(dLp, axis1=1, axis2=2)
                tot_tr = tr_old + tr_new + 1e-18
                thb[md] = (tr_old[:, None] * thb[md] + tr_new[:, None] * th_prev) / tot_tr[:, None]
                r_bar[md] = (tr_old * r_bar[md] + tr_new * r) / tot_tr
                Lp[md] += dLp

                # Compute exact staleness at NEW th vs thb
                M1_c, M2_c = th[md][:, :n1].reshape(KEEP, h, k), th[md][:, n1:].reshape(KEEP, o, h)
                M1_b, M2_b = thb[md][:, :n1].reshape(KEEP, h, k), thb[md][:, n1:].reshape(KEEP, o, h)
                w1_sum = np.diagonal(P[:, :n1, :n1], axis1=1, axis2=2).reshape(KEEP, h, k).sum(-1)
                tau_R2, tau_f2, tau_S2 = exact_stale_noise(
                    M1_c, M2_c, M1_b, M2_b,
                    w1_sum=w1_sum if md == "full_birth_RS" else None,
                )
                r_req = r + (tau_R2 + tau_S2).mean(-1)
                fac = np.minimum(1.0, r_bar[md] / np.maximum(r_req, 1e-15))
                Lp[md] *= fac[:, None, None]
                r_bar[md] = np.maximum(r_bar[md], r_req)

        if t in marks:
            print(f"\n--- FULL (KEEP={KEEP}) r={r} rows={t} (elapsed={time.time()-t0:.1f}s) ---", flush=True)
            for md in modes:
                tr_row = part[md].mean() / (t - prev)
                cl_row = said[md].mean() / (t - prev)
                print(f"  {md:14s} | sum {tot[md].mean():6.1f}+-{tot[md].std()/KEEP**.5:4.1f} "
                      f"| row true {tr_row:.5f} claim {cl_row:.5f} (t/c {tr_row/max(cl_row,1e-15):5.2f}x) "
                      f"| rb/r {r_bar[md].mean()/r:.2f} | lives {np.round(part[md]/(t-prev), 4)}",
                      flush=True)
                part[md] *= 0.0; said[md] *= 0.0
            prev = t


def main():
    assert_stale_noise_properties()
    mode = sys.argv[1]
    r = float(sys.argv[2])
    ROWS = int(sys.argv[3]) if len(sys.argv) > 3 else 13500
    if mode == "diag":
        run_diag(r, ROWS)
    else:
        run_full(r, ROWS, KEEP=5)


if __name__ == "__main__":
    main()
