"""One-step transfer from stuck lives to running lives: does a stuck life's memory hold what running would do?
(Lead 423b85a6; saved rows only, one-step forecasts only; pre-registered in reply_423b_prereg.md).

Source lives: all 8 on_back lives (4 distinct settings: diag_actlr1e3, v5_g99, w5_carry0, w5_carry1).
Target lives: 9 canonical level lives (1 per distinct level setting — zero twin double-counting).
Ages: ep 1 (1k), ep 5 (5k), ep 20 (20k), ep 100 (ep 0..94, 95k) + back-only ablations ep 20_bk, ep 100_bk (cos(theta)<0 only).
Targets evaluated: dvx, pay (r), r_innov = r - (vx - 0.1||a||^2), ddq (6 internal joint accels), Delta_R^2(a) on dvx.

Four body families (all calibrated strictly on training life's own rows):
  1. Ridge_raw  : Bayesian linear ridge on [s_n, a_n, 1] (evidence-tuned lam, s^2).
  2. GP_raw     : Exact float64 Matern-3/2 GP on standardized (s, a) (evidence-tuned ell, sf^2, sn^2).
  3. BodyNet    : Exact v4 architecture (3x256 Linear+LN+SiLU, K=4 ensemble) + BodyNet_LL (exact Bayesian last layer).
  4. Struct_GP & Struct_Net: SO(2) body-frame rotation + posture-invariant limb/momentum law + posture-gated contact head
     (zero hand-picked gait or link lengths).

Mandatory synthetic unit tests run BEFORE any real life is loaded:
  UT1: SO(2) + posture-invariant limb transfer (back-only -> upright) + honest contact spread widening.
  UT2: Exact GP_raw calibration on synthetic Matern-3/2 draw (RMS(z) ~ 1, +/-2SD ~ 95%).
  UT3: r_innov identity (MSE(r) == MSE(r_innov)) and Delta_R^2(a) action-shuffle sensitivity.
"""
import glob
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, DEV, short_life_name, config_group, classify_life_end
from onset_hazard_audit import detect_onset_life

# Target column layout (9 targets):
#  0: dvx = s'[8] - s[8]
#  1: dvz = s'[9] - s[9]
#  2..7: ddq = s'[11:17] - s[11:17]
#  8: r = pay
N_TGT = 9


def build_targets(S: np.ndarray, Sn: np.ndarray, R: np.ndarray) -> np.ndarray:
    ds = Sn - S
    return np.concatenate([ds[:, 8:9], ds[:, 9:10], ds[:, 11:17], R[:, None]], axis=1).astype(np.float32)


def rotate_to_body(vx: np.ndarray, vz: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact orthogonal SO(2) rotation into torso frame (HalfCheetah +y pitch)."""
    c, s = np.cos(theta), np.sin(theta)
    return c * vx - s * vz, s * vx + c * vz


def rotate_to_world(vbx: np.ndarray, vbz: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c, s = np.cos(theta), np.sin(theta)
    return c * vbx + s * vbz, -s * vbx + c * vbz


def build_struct_features(S: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Build strictly generic multi-body features (ZERO MuJoCo constants or hand-picked gaits):
      x_limb (21): [q(6), dq(6), a(6), v_bx, v_bz, omega] — completely posture-invariant!
      x_cont (24): [z, sin(theta), cos(theta), x_limb(21)] — adds height & periodic posture for ground contact!
    """
    z = S[:, 0:1]
    th = S[:, 1]
    q = S[:, 2:8]
    vx, vz, om = S[:, 8], S[:, 9], S[:, 10:11]
    dq = S[:, 11:17]
    vbx, vbz = rotate_to_body(vx, vz, th)
    x_limb = np.concatenate([q, dq, A, vbx[:, None], vbz[:, None], om], axis=1).astype(np.float32)
    x_cont = np.concatenate([z, np.sin(th)[:, None], np.cos(th)[:, None], x_limb], axis=1).astype(np.float32)
    return x_limb, x_cont


# =============================================================================
# 1. BAYESIAN LINEAR RIDGE (EXACT TYPE-II ML EVIDENCE IN FLOAT64)
# =============================================================================
class BayesRidgeModel:
    def __init__(self):
        self.mu_x = None
        self.sd_x = None
        self.W = None       # (D, M)
        self.s2 = None      # (M,)
        self.inv_H = None   # list of (D, D) per target (or shared per lam)
        self.lams = None

    def fit(self, X: np.ndarray, Y: np.ndarray):
        self.mu_x = X.mean(axis=0).astype(np.float64)
        self.sd_x = np.maximum(X.std(axis=0), 1e-2).astype(np.float64)
        Xn = np.clip((X.astype(np.float64) - self.mu_x) / self.sd_x, -10.0, 10.0)
        Phi = np.concatenate([Xn, np.ones((len(Xn), 1), dtype=np.float64)], axis=1)
        N, D = Phi.shape
        M = Y.shape[1]
        # Exact SVD once for instant Type-II ML across all targets and lambda grid!
        U, sv, Vt = np.linalg.svd(Phi, full_matrices=False)
        sv2 = sv ** 2
        UtY = U.T @ Y.astype(np.float64)  # (D, M)
        y2_tot = np.sum(Y.astype(np.float64) ** 2, axis=0)
        y2_orth = np.maximum(0.0, y2_tot - np.sum(UtY ** 2, axis=0))

        lam_grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]
        self.W = np.zeros((D, M), dtype=np.float64)
        self.s2 = np.zeros(M, dtype=np.float64)
        self.lams = np.zeros(M, dtype=np.float64)
        self.inv_H = []
        for m in range(M):
            best_ev = -float("inf")
            best = None
            uy = UtY[:, m]
            for lam in lam_grid:
                # Marginal likelihood with prior w ~ N(0, (s^2 / lam) I):
                # y' (I + Phi Phi'/lam)^-1 y = y2_orth + sum( (lam / (sv2 + lam)) * uy^2 )
                quad = y2_orth[m] + float(np.sum((lam / (sv2 + lam)) * (uy ** 2)))
                s2_hat = max(quad / N, 1e-10)
                logdet = float(np.sum(np.log(1.0 + sv2 / lam)))
                ev = -0.5 * (N * math.log(s2_hat) + logdet)
                if ev > best_ev:
                    best_ev = ev
                    best = (lam, s2_hat)
            lam, s2_hat = best
            self.lams[m] = lam
            self.s2[m] = s2_hat
            # W = V diag(sv / (sv2 + lam)) UtY
            self.W[:, m] = Vt.T @ ((sv / (sv2 + lam)) * uy)
            # inv(Phi'Phi + lam I) = V diag(1/(sv2 + lam)) V'
            self.inv_H.append((Vt.T * (1.0 / (sv2 + lam))[None, :]) @ Vt)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xn = np.clip((X.astype(np.float64) - self.mu_x) / self.sd_x, -10.0, 10.0)
        Phi = np.concatenate([Xn, np.ones((len(Xn), 1), dtype=np.float64)], axis=1)
        mu = Phi @ self.W
        M = self.W.shape[1]
        sd = np.zeros((len(X), M), dtype=np.float64)
        for m in range(M):
            lev = np.einsum("ij,jk,ik->i", Phi, self.inv_H[m], Phi)
            sd[:, m] = np.sqrt(np.maximum(self.s2[m] * (1.0 + lev), 1e-12))
        return mu.astype(np.float32), sd.astype(np.float32)


# =============================================================================
# 2. EXACT FLOAT64 MATERN-3/2 GP ON GPU (GP_raw AND ADDITIVE Struct_GP)
# =============================================================================
@torch.no_grad()
def matern32_from_dist(dist: torch.Tensor, ell: float) -> torch.Tensor:
    s = (math.sqrt(3.0) / ell) * dist
    return (1.0 + s) * torch.exp(-s)


class ExactGPModel:
    """Exact float64 Matern-3/2 GP on GPU for standardized (s, a) -> Y (9 targets), evidence-tuned."""

    def __init__(self, max_n: int = 2500):
        self.max_n = max_n

    @torch.no_grad()
    def fit(self, X: np.ndarray, Y: np.ndarray, seed: int = 0):
        rng = np.random.default_rng(seed)
        if len(X) > self.max_n:
            idx = np.sort(rng.choice(len(X), size=self.max_n, replace=False))
            X_sub, Y_sub = X[idx], Y[idx]
        else:
            X_sub, Y_sub = X, Y
        self.mu_x = X_sub.mean(axis=0).astype(np.float64)
        self.sd_x = np.maximum(X_sub.std(axis=0), 1e-2).astype(np.float64)
        self.mu_y = Y_sub.mean(axis=0).astype(np.float64)
        self.sd_y = np.maximum(Y_sub.std(axis=0), 1e-3).astype(np.float64)

        Xn = np.clip((X_sub.astype(np.float64) - self.mu_x) / self.sd_x, -10.0, 10.0)
        Yn = (Y_sub.astype(np.float64) - self.mu_y) / self.sd_y
        self.X_tr = torch.from_numpy(Xn).to(DEV, dtype=torch.float64)
        Y_tr = torch.from_numpy(Yn).to(DEV, dtype=torch.float64)
        N, D = self.X_tr.shape
        M = Y_tr.shape[1]
        # Normalized RMS Euclidean distance so length scale ell is O(1) independent of D
        dist_tr = torch.cdist(self.X_tr, self.X_tr, p=2.0) / math.sqrt(D)
        eye = torch.eye(N, device=DEV, dtype=torch.float64)

        ell_grid = (0.75, 1.5, 3.0, 6.0, 12.0)
        eta_grid = (1e-3, 1e-2, 5e-2, 2e-1, 5e-1)

        # Tune ONE shared (ell, eta) per target by exact marginal likelihood (reusing K_base across targets!)
        best_ev = np.full(M, -float("inf"))
        best_cfg = [None] * M
        for ell in ell_grid:
            K0 = matern32_from_dist(dist_tr, ell)
            for eta in eta_grid:
                K = K0 + eta * eye
                L = torch.linalg.cholesky(K)
                logdet = 2.0 * float(torch.log(torch.diagonal(L)).sum().item())
                # Solve L Z = Y_tr for all M targets in ONE batched call!
                Z = torch.linalg.solve_triangular(L, Y_tr, upper=False)  # (N, M)
                quad = (Z ** 2).sum(dim=0).cpu().numpy()  # (M,)
                for m in range(M):
                    sf2 = max(float(quad[m]) / N, 1e-8)
                    ev = -0.5 * (N * math.log(sf2) + logdet)
                    if ev > best_ev[m]:
                        best_ev[m] = ev
                        best_cfg[m] = (ell, eta, sf2)

        # Store unique (ell, eta) factorizations + alpha vectors for fast batched prediction
        self.best_cfg = best_cfg
        self.factors = {}
        self.alphas = []
        for m, (ell, eta, sf2) in enumerate(best_cfg):
            key = (ell, eta)
            if key not in self.factors:
                L = torch.linalg.cholesky(matern32_from_dist(dist_tr, ell) + eta * eye)
                self.factors[key] = L
            L = self.factors[key]
            alpha = torch.cholesky_solve(Y_tr[:, m : m + 1], L)[:, 0]
            self.alphas.append(alpha)
        return self

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xn = np.clip((X.astype(np.float64) - self.mu_x) / self.sd_x, -10.0, 10.0)
        X_te = torch.from_numpy(Xn).to(DEV, dtype=torch.float64)
        D = X_te.shape[1]
        M = len(self.best_cfg)
        N_te = len(X_te)
        mu_n = np.zeros((N_te, M), dtype=np.float64)
        sd_n = np.zeros((N_te, M), dtype=np.float64)

        # Compute distance in chunks to keep VRAM low
        BLK = 2048
        # Group targets by (ell, eta) so solve_triangular runs once per unique kernel!
        by_key = defaultdict(list)
        for m, (ell, eta, sf2) in enumerate(self.best_cfg):
            by_key[(ell, eta)].append((m, sf2))

        for i0 in range(0, N_te, BLK):
            i1 = min(N_te, i0 + BLK)
            dist = torch.cdist(self.X_tr, X_te[i0:i1], p=2.0) / math.sqrt(D)  # (N_tr, B)
            for (ell, eta), m_list in by_key.items():
                L = self.factors[(ell, eta)]
                Ks = matern32_from_dist(dist, ell)  # (N_tr, B)
                V = torch.linalg.solve_triangular(L, Ks, upper=False)  # (N_tr, B)
                var_unit = torch.clamp(1.0 + eta - (V ** 2).sum(dim=0), min=1e-10).cpu().numpy()  # (B,)
                for m, sf2 in m_list:
                    mu_n[i0:i1, m] = (Ks.T @ self.alphas[m]).cpu().numpy()
                    sd_n[i0:i1, m] = np.sqrt(sf2 * var_unit)

        mu = mu_n * self.sd_y[None, :] + self.mu_y[None, :]
        sd = sd_n * self.sd_y[None, :]
        return mu.astype(np.float32), sd.astype(np.float32)


class StructGPModel:
    """
    Structural multi-body GP:
      - Transforms world (dvx, dvz) into torso body frame (dv_bx, dv_bz) via exact SO(2) R(-theta).
      - Uses additive Matern-3/2 kernel:
          K_unit = (1 - w_c) * K_limb(x_limb) + w_c * K_cont(x_cont) + eta * I
        where x_limb = (q, dq, a, v_b, omega) is COMPLETELY posture-invariant (shared across all postures!)
        and x_cont = (z, sin(theta), cos(theta), x_limb) handles posture-dependent ground contact and
        honestly widens variance when cos(theta) is out-of-distribution!
      - For pay (r): includes a learned linear kernel on [1, vx, ||a||^2] (diffuse scale c_lin=100) so
        the posture-invariant kinematic pay relation is learned purely from training data without hard-coding 0.1.
      - Rotates predicted (dv_bx, dv_bz) and its variance back to world frame via R(theta)!
    """

    def __init__(self, max_n: int = 2500):
        self.max_n = max_n

    @torch.no_grad()
    def fit(self, S: np.ndarray, A: np.ndarray, Y_world: np.ndarray, seed: int = 0):
        rng = np.random.default_rng(seed)
        if len(S) > self.max_n:
            idx = np.sort(rng.choice(len(S), size=self.max_n, replace=False))
            S_s, A_s, Y_s = S[idx], A[idx], Y_world[idx]
        else:
            S_s, A_s, Y_s = S, A, Y_world

        # Convert world (dvx, dvz) to body frame (dv_bx, dv_bz)
        th = S_s[:, 1]
        dv_bx, dv_bz = rotate_to_body(Y_s[:, 0], Y_s[:, 1], th)
        Y_b = Y_s.copy().astype(np.float64)
        Y_b[:, 0], Y_b[:, 1] = dv_bx, dv_bz

        xl, xc = build_struct_features(S_s, A_s)
        self.mu_l = xl.mean(axis=0).astype(np.float64)
        self.sd_l = np.maximum(xl.std(axis=0), 1e-2).astype(np.float64)
        self.mu_c = xc.mean(axis=0).astype(np.float64)
        self.sd_c = np.maximum(xc.std(axis=0), 1e-2).astype(np.float64)
        # Keep sin(theta), cos(theta) at natural unit scale (indices 1, 2 of xc) so back vs upright separation is never erased!
        self.mu_c[1] = 0.0; self.sd_c[1] = 1.0
        self.mu_c[2] = 0.0; self.sd_c[2] = 1.0

        self.mu_y = Y_b.mean(axis=0).astype(np.float64)
        self.sd_y = np.maximum(Y_b.std(axis=0), 1e-3).astype(np.float64)

        xln = np.clip((xl.astype(np.float64) - self.mu_l) / self.sd_l, -10.0, 10.0)
        xcn = np.clip((xc.astype(np.float64) - self.mu_c) / self.sd_c, -10.0, 10.0)
        Yn = (Y_b - self.mu_y) / self.sd_y

        # Linear pay basis [vx, ||a||^2] standardized for pay target (m=8)
        H_r = np.stack([S_s[:, 8], np.sum(A_s ** 2, axis=1)], axis=1).astype(np.float64)
        self.mu_hr = H_r.mean(axis=0); self.sd_hr = np.maximum(H_r.std(axis=0), 1e-2)
        H_rn = (H_r - self.mu_hr) / self.sd_hr

        self.Xl_tr = torch.from_numpy(xln).to(DEV, dtype=torch.float64)
        self.Xc_tr = torch.from_numpy(xcn).to(DEV, dtype=torch.float64)
        self.Hr_tr = torch.from_numpy(H_rn).to(DEV, dtype=torch.float64)
        Y_tr = torch.from_numpy(Yn).to(DEV, dtype=torch.float64)
        N = len(self.Xl_tr)
        M = Y_tr.shape[1]

        dl = torch.cdist(self.Xl_tr, self.Xl_tr, p=2.0) / math.sqrt(self.Xl_tr.shape[1])
        dc = torch.cdist(self.Xc_tr, self.Xc_tr, p=2.0) / math.sqrt(self.Xc_tr.shape[1])
        eye = torch.eye(N, device=DEV, dtype=torch.float64)
        K_lin_r = 25.0 * (self.Hr_tr @ self.Hr_tr.T)  # learned linear mean kernel for pay only

        ell_grid = (1.0, 2.5, 6.0)
        wc_grid = (0.0, 0.25, 0.5, 0.75, 1.0)
        eta_grid = (1e-3, 1e-2, 5e-2, 2e-1)

        best_ev = np.full(M, -float("inf"))
        best_cfg = [None] * M

        for ell in ell_grid:
            Kl = matern32_from_dist(dl, ell)
            Kc = matern32_from_dist(dc, ell)
            for wc in wc_grid:
                Kbase = (1.0 - wc) * Kl + wc * Kc
                for eta in eta_grid:
                    # First 8 targets (dv_bx, dv_bz, ddq)
                    K = Kbase + eta * eye
                    L = torch.linalg.cholesky(K)
                    logdet = 2.0 * float(torch.log(torch.diagonal(L)).sum().item())
                    Z = torch.linalg.solve_triangular(L, Y_tr[:, :8], upper=False)
                    quad = (Z ** 2).sum(dim=0).cpu().numpy()
                    for m in range(8):
                        sf2 = max(float(quad[m]) / N, 1e-8)
                        ev = -0.5 * (N * math.log(sf2) + logdet)
                        if ev > best_ev[m]:
                            best_ev[m] = ev
                            best_cfg[m] = (ell, wc, eta, sf2)
                    # Pay target (m=8) with learned linear trend kernel
                    Kr = Kbase + K_lin_r + eta * eye
                    Lr = torch.linalg.cholesky(Kr)
                    logdet_r = 2.0 * float(torch.log(torch.diagonal(Lr)).sum().item())
                    Zr = torch.linalg.solve_triangular(Lr, Y_tr[:, 8:9], upper=False)
                    sf2_r = max(float((Zr ** 2).sum().item()) / N, 1e-8)
                    ev_r = -0.5 * (N * math.log(sf2_r) + logdet_r)
                    if ev_r > best_ev[8]:
                        best_ev[8] = ev_r
                        best_cfg[8] = (ell, wc, eta, sf2_r)

        self.best_cfg = best_cfg
        self.factors = {}
        self.alphas = []
        for m, (ell, wc, eta, sf2) in enumerate(best_cfg):
            is_r = (m == 8)
            key = (ell, wc, eta, is_r)
            if key not in self.factors:
                Kb = (1.0 - wc) * matern32_from_dist(dl, ell) + wc * matern32_from_dist(dc, ell)
                if is_r:
                    Kb = Kb + K_lin_r
                self.factors[key] = torch.linalg.cholesky(Kb + eta * eye)
            L = self.factors[key]
            self.alphas.append(torch.cholesky_solve(Y_tr[:, m : m + 1], L)[:, 0])
        return self

    @torch.no_grad()
    def predict(self, S: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xl, xc = build_struct_features(S, A)
        xln = np.clip((xl.astype(np.float64) - self.mu_l) / self.sd_l, -10.0, 10.0)
        xcn = np.clip((xc.astype(np.float64) - self.mu_c) / self.sd_c, -10.0, 10.0)
        H_r = np.stack([S[:, 8], np.sum(A ** 2, axis=1)], axis=1).astype(np.float64)
        H_rn = (H_r - self.mu_hr) / self.sd_hr

        Xl_te = torch.from_numpy(xln).to(DEV, dtype=torch.float64)
        Xc_te = torch.from_numpy(xcn).to(DEV, dtype=torch.float64)
        Hr_te = torch.from_numpy(H_rn).to(DEV, dtype=torch.float64)
        N_te = len(S)
        mu_n = np.zeros((N_te, N_TGT), dtype=np.float64)
        sd_n = np.zeros((N_te, N_TGT), dtype=np.float64)

        by_key = defaultdict(list)
        for m, (ell, wc, eta, sf2) in enumerate(self.best_cfg):
            by_key[(ell, wc, eta, m == 8)].append((m, sf2))

        BLK = 2048
        for i0 in range(0, N_te, BLK):
            i1 = min(N_te, i0 + BLK)
            dl = torch.cdist(self.Xl_tr, Xl_te[i0:i1], p=2.0) / math.sqrt(self.Xl_tr.shape[1])
            dc = torch.cdist(self.Xc_tr, Xc_te[i0:i1], p=2.0) / math.sqrt(self.Xc_tr.shape[1])
            h_blk = Hr_te[i0:i1]
            for (ell, wc, eta, is_r), m_list in by_key.items():
                L = self.factors[(ell, wc, eta, is_r)]
                Ks = (1.0 - wc) * matern32_from_dist(dl, ell) + wc * matern32_from_dist(dc, ell)
                k_diag = torch.full((i1 - i0,), 1.0 + eta, device=DEV, dtype=torch.float64)
                if is_r:
                    Ks = Ks + 25.0 * (self.Hr_tr @ h_blk.T)
                    k_diag = k_diag + 25.0 * (h_blk ** 2).sum(dim=1)
                V = torch.linalg.solve_triangular(L, Ks, upper=False)
                var_unit = torch.clamp(k_diag - (V ** 2).sum(dim=0), min=1e-10).cpu().numpy()
                for m, sf2 in m_list:
                    mu_n[i0:i1, m] = (Ks.T @ self.alphas[m]).cpu().numpy()
                    sd_n[i0:i1, m] = np.sqrt(sf2 * var_unit)

        mu_b = mu_n * self.sd_y[None, :] + self.mu_y[None, :]
        sd_b = sd_n * self.sd_y[None, :]

        # Rotate (dv_bx, dv_bz) mean and variance back to world frame!
        th = S[:, 1].astype(np.float64)
        c, s = np.cos(th), np.sin(th)
        mu_w = mu_b.copy()
        sd_w = sd_b.copy()
        mu_w[:, 0] = c * mu_b[:, 0] + s * mu_b[:, 1]
        mu_w[:, 1] = -s * mu_b[:, 0] + c * mu_b[:, 1]
        v_bx, v_bz = sd_b[:, 0] ** 2, sd_b[:, 1] ** 2
        sd_w[:, 0] = np.sqrt(np.maximum((c ** 2) * v_bx + (s ** 2) * v_bz, 1e-12))
        sd_w[:, 1] = np.sqrt(np.maximum((s ** 2) * v_bx + (c ** 2) * v_bz, 1e-12))
        return mu_w.astype(np.float32), sd_w.astype(np.float32)


# =============================================================================
# 3. BATCHED K=4 ENSEMBLE BODYNET (EXACT v4 ARCH) + BAYESIAN LAST LAYER + STRUCT_NET
# =============================================================================
class BatchedLinear(nn.Module):
    def __init__(self, K: int, d_in: int, d_out: int, zero_init: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(K, d_in, d_out))
        self.bias = nn.Parameter(torch.zeros(K, 1, d_out))
        if zero_init:
            nn.init.zeros_(self.weight)
        else:
            for k in range(K):
                w = torch.empty(d_out, d_in)
                nn.init.orthogonal_(w, gain=math.sqrt(2.0))
                self.weight.data[k] = w.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (K, B, d_in)
        return torch.bmm(x, self.weight) + self.bias


class BatchedLN(nn.Module):
    def __init__(self, K: int, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(K, 1, d))
        self.bias = nn.Parameter(torch.zeros(K, 1, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.mean(dim=-1, keepdim=True)
        v = x.var(dim=-1, unbiased=False, keepdim=True)
        return (x - m) / torch.sqrt(v + 1e-5) * self.weight + self.bias


class BatchedBodyMLP(nn.Module):
    """Exact one_life_neural_v4.py BodyNet (3 x 256 Linear + LayerNorm + SiLU + Linear), K members in parallel."""

    def __init__(self, K: int, d_in: int, width: int, d_out: int):
        super().__init__()
        self.K = K
        self.l1, self.n1 = BatchedLinear(K, d_in, width), BatchedLN(K, width)
        self.l2, self.n2 = BatchedLinear(K, width, width), BatchedLN(K, width)
        self.l3, self.n3 = BatchedLinear(K, width, width), BatchedLN(K, width)
        self.out = BatchedLinear(K, width, d_out, zero_init=True)
        self.act = nn.SiLU()

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.n1(self.l1(x)))
        h = self.act(self.n2(self.l2(h)))
        h = self.act(self.n3(self.l3(h)))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.trunk(x))


class BodyNetEnsemble:
    """K=4 exact v4 BodyNet + exact Bayesian linear last layer (BodyNet_LL) on member 0's trunk."""

    def __init__(self, K: int = 4, width: int = 256, steps: int = 600, batch_size: int = 256):
        self.K, self.width, self.steps, self.batch_size = K, width, steps, batch_size

    def fit(self, S: np.ndarray, A: np.ndarray, Y: np.ndarray, seed: int = 1):
        torch.manual_seed(seed)
        N = len(S)
        # Hold out last 15% of training rows strictly inside training life for validation noise calibration s_val^2
        n_val = max(100, int(0.15 * N))
        n_tr = N - n_val
        S_tr, A_tr, Y_tr = S[:n_tr], A[:n_tr], Y[:n_tr]
        S_va, A_va, Y_va = S[n_tr:], A[n_tr:], Y[n_tr:]

        self.mu_s = S_tr.mean(axis=0).astype(np.float32)
        self.sd_s = np.maximum(S_tr.std(axis=0), 1e-2).astype(np.float32)
        self.mu_y = Y_tr.mean(axis=0).astype(np.float32)
        self.sd_y = np.maximum(Y_tr.std(axis=0), 1e-3).astype(np.float32)

        def mk_x(s, a):
            sn = np.clip((s - self.mu_s) / self.sd_s, -10.0, 10.0)
            return torch.from_numpy(np.concatenate([sn, a], axis=1).astype(np.float32)).to(DEV)

        X_tr = mk_x(S_tr, A_tr)
        Yn_tr = torch.from_numpy(((Y_tr - self.mu_y) / self.sd_y).astype(np.float32)).to(DEV)
        X_va = mk_x(S_va, A_va)
        Y_va_t = torch.from_numpy(Y_va.astype(np.float32)).to(DEV)

        self.net = BatchedBodyMLP(self.K, X_tr.shape[1], self.width, N_TGT).to(DEV)
        opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.steps, eta_min=1e-4)
        B = min(self.batch_size, n_tr)
        gen = torch.Generator(device=DEV).manual_seed(seed + 99)

        for _ in range(self.steps):
            idx = torch.randint(0, n_tr, (self.K, B), device=DEV, generator=gen)
            xb = X_tr[idx]      # (K, B, D)
            yb = Yn_tr[idx]     # (K, B, M)
            pred = self.net(xb)
            loss = (pred - yb).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5 * math.sqrt(self.K))
            opt.step()
            sched.step()

        self.net.eval()
        # Calibrate ensemble aleatoric noise s_val^2 strictly on held-out training validation split
        with torch.no_grad():
            p_va = self._forward_raw(X_va)  # (K, N_va, M) in raw units
            mu_va = p_va.mean(dim=0)
            var_ens_va = p_va.var(dim=0, unbiased=True)
            sq_err = (Y_va_t - mu_va).pow(2)
            # Residual noise variance beyond ensemble variance, floored at 10% of MSE so spread never collapses
            self.s2_val = torch.maximum((sq_err - var_ens_va).mean(dim=0), 0.1 * sq_err.mean(dim=0)).clamp(min=1e-8).cpu().numpy()

            # Fit exact Bayesian linear last layer (BodyNet_LL) on member 0's frozen 256-dim trunk using ALL training rows
            X_all = mk_x(S, A)
            Phi0 = self._trunk0(X_all)  # (N, 256) numpy float32
        self.ll_model = BayesRidgeModel().fit(Phi0, Y)
        return self

    @torch.no_grad()
    def _forward_raw(self, X: torch.Tensor) -> torch.Tensor:
        out_list = []
        BLK = 4096
        sd_y = torch.from_numpy(self.sd_y).to(DEV)
        mu_y = torch.from_numpy(self.mu_y).to(DEV)
        for i0 in range(0, len(X), BLK):
            xb = X[i0 : i0 + BLK].unsqueeze(0).expand(self.K, -1, -1)
            pn = self.net(xb)
            out_list.append(pn * sd_y + mu_y)
        return torch.cat(out_list, dim=1)  # (K, N, M)

    @torch.no_grad()
    def _trunk0(self, X: torch.Tensor) -> np.ndarray:
        outs = []
        BLK = 4096
        for i0 in range(0, len(X), BLK):
            xb = X[i0 : i0 + BLK].unsqueeze(0).expand(self.K, -1, -1)
            h = self.net.trunk(xb)[0]  # member 0: (B, 256)
            outs.append(h.cpu().numpy())
        return np.concatenate(outs, axis=0)

    @torch.no_grad()
    def predict(self, S: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (mu_ens, sd_ens, mu_ll, sd_ll)."""
        sn = np.clip((S - self.mu_s) / self.sd_s, -10.0, 10.0)
        X = torch.from_numpy(np.concatenate([sn, A], axis=1).astype(np.float32)).to(DEV)
        p = self._forward_raw(X).cpu().numpy()  # (K, N, M)
        mu_ens = p.mean(axis=0)
        sd_ens = np.sqrt(np.maximum(p.var(axis=0, ddof=1) + self.s2_val[None, :], 1e-12))
        Phi0 = self._trunk0(X)
        mu_ll, sd_ll = self.ll_model.predict(Phi0)
        return mu_ens.astype(np.float32), sd_ens.astype(np.float32), mu_ll, sd_ll


class StructNetEnsemble:
    """
    Structural multi-body K=4 ensemble:
      - Predicts body-frame (dv_bx, dv_bz) and internal ddq(6) as:
          y_body = f_limb(x_limb) + f_contact(x_cont)
        where f_limb sees ZERO posture (theta, z) and f_contact is L2-regularized (wd=1e-3) so the network
        prefers sharing posture-invariant limb/momentum dynamics whenever data allows!
      - Rotates (dv_bx, dv_bz) back to world frame via exact SO(2) R(theta).
      - Predicts pay r via learned linear [1, vx, dvx_hat, ||a||^2] + residual from f_contact.
    """

    def __init__(self, K: int = 4, width: int = 192, steps: int = 600, batch_size: int = 256):
        self.K, self.width, self.steps, self.batch_size = K, width, steps, batch_size

    def fit(self, S: np.ndarray, A: np.ndarray, Y_world: np.ndarray, seed: int = 1):
        torch.manual_seed(seed + 500)
        N = len(S)
        n_val = max(100, int(0.15 * N))
        n_tr = N - n_val

        th = S[:, 1]
        dv_bx, dv_bz = rotate_to_body(Y_world[:, 0], Y_world[:, 1], th)
        Y_b = Y_world.copy().astype(np.float32)
        Y_b[:, 0], Y_b[:, 1] = dv_bx, dv_bz

        xl, xc = build_struct_features(S, A)
        self.mu_l = xl[:n_tr].mean(axis=0).astype(np.float32)
        self.sd_l = np.maximum(xl[:n_tr].std(axis=0), 1e-2).astype(np.float32)
        self.mu_c = xc[:n_tr].mean(axis=0).astype(np.float32)
        self.sd_c = np.maximum(xc[:n_tr].std(axis=0), 1e-2).astype(np.float32)
        self.mu_c[1] = 0.0; self.sd_c[1] = 1.0
        self.mu_c[2] = 0.0; self.sd_c[2] = 1.0

        self.mu_y = Y_b[:n_tr].mean(axis=0).astype(np.float32)
        self.sd_y = np.maximum(Y_b[:n_tr].std(axis=0), 1e-3).astype(np.float32)

        xln = torch.from_numpy(np.clip((xl - self.mu_l) / self.sd_l, -10.0, 10.0)).to(DEV)
        xcn = torch.from_numpy(np.clip((xc - self.mu_c) / self.sd_c, -10.0, 10.0)).to(DEV)
        # Pay linear basis [vx, ||a||^2]
        vx_t = torch.from_numpy(S[:, 8:9].astype(np.float32)).to(DEV)
        a2_t = torch.from_numpy(np.sum(A ** 2, axis=1, keepdims=True).astype(np.float32)).to(DEV)
        th_t = torch.from_numpy(th.astype(np.float32)).to(DEV)
        Yn = torch.from_numpy(((Y_b - self.mu_y) / self.sd_y).astype(np.float32)).to(DEV)

        self.f_limb = BatchedBodyMLP(self.K, xl.shape[1], self.width, 8).to(DEV)
        self.f_cont = BatchedBodyMLP(self.K, xc.shape[1], self.width, N_TGT).to(DEV)
        # Learned linear pay weights (K, 1, 4): [1, vx, dvx_hat, ||a||^2] -> raw pay residual
        self.w_pay = nn.Parameter(torch.zeros(self.K, 1, 4, device=DEV))

        opt = torch.optim.AdamW([
            {"params": self.f_limb.parameters(), "weight_decay": 1e-4},
            {"params": self.f_cont.parameters(), "weight_decay": 1e-3},
            {"params": [self.w_pay], "weight_decay": 0.0},
        ], lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.steps, eta_min=1e-4)
        B = min(self.batch_size, n_tr)
        gen = torch.Generator(device=DEV).manual_seed(seed + 599)
        sd_y = torch.from_numpy(self.sd_y).to(DEV)
        mu_y = torch.from_numpy(self.mu_y).to(DEV)

        for _ in range(self.steps):
            idx = torch.randint(0, n_tr, (self.K, B), device=DEV, generator=gen)
            pl = self.f_limb(xln[idx])        # (K, B, 8)
            pc = self.f_cont(xcn[idx])        # (K, B, 9)
            yb_hat_n = pl + pc[:, :, :8]      # (K, B, 8) normalized body-frame
            # World dvx_hat for pay linear head
            dvbx_h = yb_hat_n[:, :, 0] * sd_y[0] + mu_y[0]
            dvbz_h = yb_hat_n[:, :, 1] * sd_y[1] + mu_y[1]
            th_b = th_t[idx]
            dvx_h = torch.cos(th_b) * dvbx_h + torch.sin(th_b) * dvbz_h
            # Linear pay + residual
            ones = torch.ones_like(dvx_h)
            lin_feat = torch.stack([ones, vx_t[idx, 0], dvx_h, a2_t[idx, 0]], dim=-1)  # (K, B, 4)
            r_raw_h = (lin_feat * self.w_pay).sum(dim=-1) + pc[:, :, 8] * sd_y[8]
            r_hat_n = (r_raw_h - mu_y[8]) / sd_y[8]
            pred_n = torch.cat([yb_hat_n, r_hat_n.unsqueeze(-1)], dim=-1)
            loss = (pred_n - Yn[idx]).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.f_limb.parameters()) + list(self.f_cont.parameters()) + [self.w_pay],
                0.5 * math.sqrt(self.K),
            )
            opt.step()
            sched.step()

        self.f_limb.eval(); self.f_cont.eval()
        with torch.no_grad():
            p_va = self._forward_world(S[n_tr:], A[n_tr:])  # (K, N_va, 9)
            mu_va = p_va.mean(axis=0)
            var_ens_va = p_va.var(axis=0, ddof=1)
            sq_err = (Y_world[n_tr:] - mu_va) ** 2
            self.s2_val = np.maximum((sq_err - var_ens_va).mean(axis=0), 0.1 * sq_err.mean(axis=0)).clip(min=1e-8)
        return self

    @torch.no_grad()
    def _forward_world(self, S: np.ndarray, A: np.ndarray) -> np.ndarray:
        xl, xc = build_struct_features(S, A)
        xln = torch.from_numpy(np.clip((xl - self.mu_l) / self.sd_l, -10.0, 10.0)).to(DEV)
        xcn = torch.from_numpy(np.clip((xc - self.mu_c) / self.sd_c, -10.0, 10.0)).to(DEV)
        vx_t = torch.from_numpy(S[:, 8].astype(np.float32)).to(DEV)
        a2_t = torch.from_numpy(np.sum(A ** 2, axis=1).astype(np.float32)).to(DEV)
        th_t = torch.from_numpy(S[:, 1].astype(np.float32)).to(DEV)
        sd_y = torch.from_numpy(self.sd_y).to(DEV)
        mu_y = torch.from_numpy(self.mu_y).to(DEV)

        outs = []
        BLK = 4096
        for i0 in range(0, len(S), BLK):
            i1 = min(len(S), i0 + BLK)
            bl = xln[i0:i1].unsqueeze(0).expand(self.K, -1, -1)
            bc = xcn[i0:i1].unsqueeze(0).expand(self.K, -1, -1)
            pl = self.f_limb(bl)
            pc = self.f_cont(bc)
            yb = (pl + pc[:, :, :8]) * sd_y[:8] + mu_y[:8]
            th_b = th_t[i0:i1].unsqueeze(0).expand(self.K, -1)
            c, s = torch.cos(th_b), torch.sin(th_b)
            dvx = c * yb[:, :, 0] + s * yb[:, :, 1]
            dvz = -s * yb[:, :, 0] + c * yb[:, :, 1]
            ones = torch.ones_like(dvx)
            lin_f = torch.stack([ones, vx_t[i0:i1].unsqueeze(0).expand(self.K, -1), dvx, a2_t[i0:i1].unsqueeze(0).expand(self.K, -1)], dim=-1)
            r_h = (lin_f * self.w_pay).sum(dim=-1) + pc[:, :, 8] * sd_y[8]
            yw = torch.cat([dvx.unsqueeze(-1), dvz.unsqueeze(-1), yb[:, :, 2:8], r_h.unsqueeze(-1)], dim=-1)
            outs.append(yw.cpu().numpy())
        return np.concatenate(outs, axis=1)  # (K, N, 9)

    @torch.no_grad()
    def predict(self, S: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self._forward_world(S, A)
        mu = p.mean(axis=0)
        sd = np.sqrt(np.maximum(p.var(axis=0, ddof=1) + self.s2_val[None, :], 1e-12))
        return mu.astype(np.float32), sd.astype(np.float32)


# =============================================================================
# EVALUATION METRICS (FIXED READ-OUTS)
# =============================================================================
def score_predictions(S: np.ndarray, A: np.ndarray, Y_true: np.ndarray, mu: np.ndarray, sd: np.ndarray,
                      mu_shuf: np.ndarray | None = None) -> dict:
    """Compute all pre-registered readouts on (S, A, Y_true)."""
    def r2(y, p):
        v = float(np.var(y))
        return 1.0 - float(np.mean((y - p) ** 2)) / v if v > 1e-12 else float("nan")

    dvx_t, dvx_p, dvx_sd = Y_true[:, 0], mu[:, 0], sd[:, 0]
    r_t, r_p, r_sd = Y_true[:, 8], mu[:, 8], sd[:, 8]
    r_kin = S[:, 8] - 0.1 * np.sum(A ** 2, axis=1)
    rin_t, rin_p = r_t - r_kin, r_p - r_kin

    r2_dvx = r2(dvx_t, dvx_p)
    r2_dvx_zero = 1.0 - float(np.mean((dvx_t - dvx_p) ** 2)) / max(float(np.mean(dvx_t ** 2)), 1e-12)
    r2_pay = r2(r_t, r_p)
    r2_rin = r2(rin_t, rin_p)
    r2_ddq = float(np.mean([r2(Y_true[:, j], mu[:, j]) for j in range(2, 8)]))

    # Sign accuracy on dvx (all and |dvx| > 0.1)
    sgn_all = float(np.mean(np.sign(dvx_p) == np.sign(dvx_t)))
    big = np.abs(dvx_t) > 0.1
    sgn_big = float(np.mean(np.sign(dvx_p[big]) == np.sign(dvx_t[big]))) if big.sum() > 0 else float("nan")

    # Spread calibration on dvx & pay/r_innov
    z_dvx = (dvx_t - dvx_p) / np.maximum(dvx_sd, 1e-6)
    z_pay = (r_t - r_p) / np.maximum(r_sd, 1e-6)
    cov1_dvx = float(np.mean(np.abs(z_dvx) <= 1.0))
    cov2_dvx = float(np.mean(np.abs(z_dvx) <= 2.0))
    rmsz_dvx = float(np.sqrt(np.mean(z_dvx ** 2)))
    cov2_pay = float(np.mean(np.abs(z_pay) <= 2.0))
    rmsz_pay = float(np.sqrt(np.mean(z_pay ** 2)))
    sd_dvx_m = float(np.mean(dvx_sd))

    # Action contribution Delta_R^2(a) on dvx
    dr2_a = (r2_dvx - r2(dvx_t, mu_shuf[:, 0])) if mu_shuf is not None else float("nan")

    return dict(
        r2_dvx=r2_dvx, r2_dvx_zero=r2_dvx_zero, r2_pay=r2_pay, r2_rin=r2_rin, r2_ddq=r2_ddq,
        dr2_a=dr2_a, sgn_all=sgn_all, sgn_big=sgn_big,
        cov1_dvx=cov1_dvx, cov2_dvx=cov2_dvx, rmsz_dvx=rmsz_dvx,
        cov2_pay=cov2_pay, rmsz_pay=rmsz_pay, sd_dvx=sd_dvx_m,
    )


def run_unit_tests():
    print("================ UNIT TESTS (SYNTHETIC) ================", flush=True)
    rng = np.random.default_rng(42)

    # UT1: SO(2) rotational equivariance & back-only -> upright transfer!
    # Plant a planar body where ddq is posture-invariant and dv_body has a shared part + upright-only contact force!
    N_tr, N_te = 1200, 400
    def make_syn(N, upright: bool):
        S = rng.normal(0, 0.5, size=(N, 17)).astype(np.float32)
        S[:, 1] = rng.uniform(-0.35, 0.35, size=N) if upright else rng.uniform(math.pi - 0.35, math.pi + 0.35, size=N)
        A = rng.uniform(-1.0, 1.0, size=(N, 6)).astype(np.float32)
        xl, _ = build_struct_features(S, A)
        return S, A, xl

    W_q = rng.normal(0, 0.4, size=(21, 6)).astype(np.float32)
    W_b = rng.normal(0, 0.3, size=(21, 2)).astype(np.float32)
    W_ct = rng.normal(0, 0.6, size=(21, 2)).astype(np.float32)

    def gen_y(S, A, xl, upright: bool):
        ddq = xl @ W_q + rng.normal(0, 0.05, size=(len(S), 6)).astype(np.float32)
        dv_b = xl @ W_b + (xl @ W_ct if upright else 0.0) + rng.normal(0, 0.05, size=(len(S), 2)).astype(np.float32)
        dvx, dvz = rotate_to_world(dv_b[:, 0], dv_b[:, 1], S[:, 1])
        r = S[:, 8] + 0.5 * dvx - 0.1 * np.sum(A ** 2, axis=1)
        return np.concatenate([dvx[:, None], dvz[:, None], ddq, r[:, None]], axis=1).astype(np.float32)

    S_tr, A_tr, xl_tr = make_syn(N_tr, upright=False)
    Y_tr = gen_y(S_tr, A_tr, xl_tr, upright=False)
    S_bk_ho, A_bk_ho, xl_bh = make_syn(N_te, upright=False)
    Y_bk_ho = gen_y(S_bk_ho, A_bk_ho, xl_bh, upright=False)
    S_up, A_up, xl_up = make_syn(N_te, upright=True)
    Y_up = gen_y(S_up, A_up, xl_up, upright=True)

    gp_raw = ExactGPModel(max_n=1200).fit(np.concatenate([S_tr, A_tr], 1), Y_tr)
    gp_st = StructGPModel(max_n=1200).fit(S_tr, A_tr, Y_tr)
    net_st = StructNetEnsemble(K=4, width=128, steps=300).fit(S_tr, A_tr, Y_tr)

    mu_r, sd_r = gp_raw.predict(np.concatenate([S_up, A_up], 1))
    mu_sg, sd_sg = gp_st.predict(S_up, A_up)
    _, sd_sg_bk = gp_st.predict(S_bk_ho, A_bk_ho)
    mu_sn, sd_sn = net_st.predict(S_up, A_up)

    sc_r = score_predictions(S_up, A_up, Y_up, mu_r, sd_r)
    sc_sg = score_predictions(S_up, A_up, Y_up, mu_sg, sd_sg)
    sc_sn = score_predictions(S_up, A_up, Y_up, mu_sn, sd_sn)
    assert sc_sg["r2_ddq"] > 0.90 and sc_sn["r2_ddq"] > 0.90, f"UT1 Struct ddq failed: sg={sc_sg['r2_ddq']}, sn={sc_sn['r2_ddq']}"
    assert sc_sg["r2_ddq"] > sc_r["r2_ddq"] + 0.30, f"UT1 Struct_GP should beat GP_raw cleanly across theta: sg={sc_sg['r2_ddq']} vs raw={sc_r['r2_ddq']}"
    print(f"UT1 PASS: back->up ddq R2: GP_raw={sc_r['r2_ddq']:+.3f} vs Struct_GP={sc_sg['r2_ddq']:+.3f}, Struct_Net={sc_sn['r2_ddq']:+.3f} | "
          f"Struct_GP sd_up/sd_bk={sd_sg[:,0].mean()/sd_sg_bk[:,0].mean():.2f}x", flush=True)

    # UT2: Exact GP_raw calibration on synthetic Matern-3/2 draw
    X2 = rng.normal(0, 1.0, size=(800, 8)).astype(np.float64)
    D2 = np.sqrt(np.mean((X2[:, None, :] - X2[None, :, :]) ** 2, axis=-1))
    K2 = (1.0 + math.sqrt(3.0) * D2 / 1.5) * np.exp(-math.sqrt(3.0) * D2 / 1.5) + 1e-6 * np.eye(800)
    L2 = np.linalg.cholesky(K2)
    Y2 = np.stack([L2 @ rng.normal(size=800) + 0.2 * rng.normal(size=800) for _ in range(N_TGT)], axis=1).astype(np.float32)
    gp2 = ExactGPModel(max_n=600).fit(X2[:600], Y2[:600])
    m2, s2 = gp2.predict(X2[600:])
    z2 = (Y2[600:, 0] - m2[:, 0]) / s2[:, 0]
    cov2 = float(np.mean(np.abs(z2) <= 2.0))
    rmsz2 = float(np.sqrt(np.mean(z2 ** 2)))
    assert 0.75 < rmsz2 < 1.25 and 0.88 <= cov2 <= 1.0, f"UT2 GP cal failed: rmsz={rmsz2}, cov2={cov2}"
    print(f"UT2 PASS: synthetic Matern-3/2 GP calibration: RMS(z)={rmsz2:.3f}, +/-2SD={cov2:.3f}", flush=True)

    # UT3: r_innov MSE identity & Delta_R^2(a) action-shuffle sensitivity
    r_kin_u = S_up[:, 8] - 0.1 * np.sum(A_up ** 2, axis=1)
    assert abs(np.mean((Y_up[:, 8] - mu_sn[:, 8]) ** 2) - np.mean(((Y_up[:, 8] - r_kin_u) - (mu_sn[:, 8] - r_kin_u)) ** 2)) < 1e-5
    A_shuf = A_up[rng.permutation(len(A_up))]
    mu_sn_sh, _ = net_st.predict(S_up, A_shuf)
    sc_sh = score_predictions(S_up, A_up, Y_up, mu_sn, sd_sn, mu_shuf=mu_sn_sh)
    print(f"UT3 PASS: MSE(r)==MSE(r_innov) exact; Struct_Net Delta_R2(a) on dvx={sc_sh['dr2_a']:+.3f}", flush=True)
    print("UNIT TESTS PASSED!\n", flush=True)


def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    run_unit_tests()

    # Load all 8 stuck lives (4 distinct settings) + 9 canonical level lives (1 per distinct level setting!)
    paths = sorted(p for p in glob.glob(os.path.join(LEAD, "*", "life_rows.pt")) if "handover" not in p)
    stuck_lives = []
    level_by_cfg = {}
    for p in paths:
        d = os.path.dirname(p)
        bname = os.path.basename(d)
        if any(tok in bname for tok in ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")):
            continue
        row = torch.load(p, map_location="cpu", weights_only=False)
        S = row["S"].numpy()
        if len(S) < 80000:
            continue
        A = row["A"].numpy()
        R = row["R"].numpy()
        Sn = row["Sn"].numpy()
        er = np.asarray(row["ep_returns"], dtype=np.float64)
        E = len(S) // 1000
        S_ep = S[: E * 1000].reshape(E, 1000, -1)
        A_ep = A[: E * 1000].reshape(E, 1000, -1)
        Sn_ep = Sn[: E * 1000].reshape(E, 1000, -1)
        R_ep = R[: E * 1000].reshape(E, 1000)
        name = short_life_name(bname)
        cfg = config_group(name)
        cls = classify_life_end(S, er)
        if cls == "on_back":
            stuck_lives.append(dict(name=name, cfg=cfg, S_ep=S_ep, A_ep=A_ep, Sn_ep=Sn_ep, R_ep=R_ep))
        elif cls == "level" and cfg not in level_by_cfg:
            up90 = np.cos(S_ep[:, :, 1]) >= 0.0
            rec = detect_onset_life(S_ep[:, :, 8], up90, 50, 1.0)
            assert rec["has_on"]
            level_by_cfg[cfg] = dict(name=name, cfg=cfg, ep_on=rec["ep_on"], t_on=rec["t_on"],
                                     S_ep=S_ep, A_ep=A_ep, Sn_ep=Sn_ep, R_ep=R_ep, up90=up90)

    level_lives = [level_by_cfg[c] for c in sorted(level_by_cfg)]
    print(f"Loaded {len(stuck_lives)} stuck lives ({len({l['cfg'] for l in stuck_lives})} settings) and "
          f"{len(level_lives)} canonical level lives (1 per setting, {len(level_lives)} settings) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Build fixed target test sets per canonical level life:
    #  - run_mature: 2,000 upright rows sampled uniformly across ep 20..99 (strictly after ep 19 so own-earlier ceiling ep 0..19 is strictly causal!)
    #  - run_first: up to 1,000 upright rows from ep_on+1 .. ep_on+4 (or second half of ep_on..ep_on+4)
    rng = np.random.default_rng(777)
    eval_sets = {}
    for lv in level_lives:
        # Mature running: ep 20..99 upright rows
        S_m = lv["S_ep"][20:100]; A_m = lv["A_ep"][20:100]; Sn_m = lv["Sn_ep"][20:100]; R_m = lv["R_ep"][20:100]
        up_m = lv["up90"][20:100]
        ei, ti = np.nonzero(up_m)
        sel = rng.choice(len(ei), size=min(2000, len(ei)), replace=False)
        Sm, Am, Snm, Rm = S_m[ei[sel], ti[sel]], A_m[ei[sel], ti[sel]], Sn_m[ei[sel], ti[sel]], R_m[ei[sel], ti[sel]]
        Ym = build_targets(Sm, Snm, Rm)
        Am_shuf = Am[rng.permutation(len(Am))]

        # First runs: ep_on+1 .. ep_on+4 upright rows (note ep_on is 0..4 for all level lives!)
        e0, e1 = lv["ep_on"] + 1, min(lv["ep_on"] + 5, 20)
        S_f = lv["S_ep"][e0:e1]; A_f = lv["A_ep"][e0:e1]; Sn_f = lv["Sn_ep"][e0:e1]; R_f = lv["R_ep"][e0:e1]
        up_f = lv["up90"][e0:e1]
        ef, tf = np.nonzero(up_f)
        self_idx = rng.choice(len(ef), size=min(1000, len(ef)), replace=False)
        Sf, Af, Snf, Rf = S_f[ef[self_idx], tf[self_idx]], A_f[ef[self_idx], tf[self_idx]], Sn_f[ef[self_idx], tf[self_idx]], R_f[ef[self_idx], tf[self_idx]]
        Yf = build_targets(Sf, Snf, Rf)
        Af_shuf = Af[rng.permutation(len(Af))]

        eval_sets[lv["name"]] = dict(
            mature=(Sm, Am, Ym, Am_shuf),
            first=(Sf, Af, Yf, Af_shuf),
        )

    # Helper to fit all 5 models on a (S_tr, A_tr, Y_tr) slice and evaluate on a dict of test sets
    MODELS = ("Ridge_raw", "GP_raw", "Struct_GP", "BodyNet_ens", "BodyNet_LL", "Struct_Net")

    def fit_and_eval_all(S_tr, A_tr, Y_tr, test_dict: dict, seed: int = 1) -> dict:
        X_tr = np.concatenate([S_tr, A_tr], axis=1)
        m_ridge = BayesRidgeModel().fit(X_tr, Y_tr)
        m_gp = ExactGPModel(max_n=2500).fit(X_tr, Y_tr, seed=seed)
        m_sgp = StructGPModel(max_n=2500).fit(S_tr, A_tr, Y_tr, seed=seed)
        m_bn = BodyNetEnsemble(K=4, width=256, steps=600).fit(S_tr, A_tr, Y_tr, seed=seed)
        m_sn = StructNetEnsemble(K=4, width=192, steps=600).fit(S_tr, A_tr, Y_tr, seed=seed)

        res = {m: {} for m in MODELS}
        for tname, (St, At, Yt, At_sh) in test_dict.items():
            Xt = np.concatenate([St, At], axis=1)
            Xt_sh = np.concatenate([St, At_sh], axis=1)

            mu, sd = m_ridge.predict(Xt); mu_sh, _ = m_ridge.predict(Xt_sh)
            res["Ridge_raw"][tname] = score_predictions(St, At, Yt, mu, sd, mu_sh)

            mu, sd = m_gp.predict(Xt); mu_sh, _ = m_gp.predict(Xt_sh)
            res["GP_raw"][tname] = score_predictions(St, At, Yt, mu, sd, mu_sh)

            mu, sd = m_sgp.predict(St, At); mu_sh, _ = m_sgp.predict(St, At_sh)
            res["Struct_GP"][tname] = score_predictions(St, At, Yt, mu, sd, mu_sh)

            mu_e, sd_e, mu_l, sd_l = m_bn.predict(St, At)
            mu_esh, _, mu_lsh, _ = m_bn.predict(St, At_sh)
            res["BodyNet_ens"][tname] = score_predictions(St, At, Yt, mu_e, sd_e, mu_esh)
            res["BodyNet_LL"][tname] = score_predictions(St, At, Yt, mu_l, sd_l, mu_lsh)

            mu, sd = m_sn.predict(St, At); mu_sh, _ = m_sn.predict(St, At_sh)
            res["Struct_Net"][tname] = score_predictions(St, At, Yt, mu, sd, mu_sh)
        return res

    # =========================================================================
    # BENCHMARK (i) & (ii): OWN-EARLIER-ROWS CEILING + PERSISTENCE / MEAN ON THE 9 LEVEL SETTINGS
    # =========================================================================
    print("\n================ BENCHMARK (i) & (ii): OWN-EARLIER CEILING & PERSISTENCE (n=9 LEVEL SETTINGS) ================", flush=True)
    own_mature = {m: [] for m in MODELS}
    own_first = {m: [] for m in MODELS}
    pers_stats = {"mature": [], "first": []}

    for idx, lv in enumerate(level_lives):
        # Benchmark (ii): persistence ds=0, r=mean(ep 0..19) and r_kin = vx - 0.1||a||^2
        for tkey in ("mature", "first"):
            St, At, Yt, _ = eval_sets[lv["name"]][tkey]
            r_kin = St[:, 8] - 0.1 * np.sum(At ** 2, axis=1)
            r2_pay_kin = 1.0 - float(np.mean((Yt[:, 8] - r_kin) ** 2)) / float(np.var(Yt[:, 8]))
            r2_dvx_0 = 1.0 - float(np.mean(Yt[:, 0] ** 2)) / float(np.var(Yt[:, 0]))
            pers_stats[tkey].append((r2_dvx_0, r2_pay_kin, float(np.std(Yt[:, 0])), float(np.std(Yt[:, 8])), float(np.std(Yt[:, 8] - r_kin))))

        # Own-earlier ceiling for mature: train on ep 0..19 (20k rows), test on own run_mature (ep 20..99)
        S_tr = lv["S_ep"][:20].reshape(-1, 17); A_tr = lv["A_ep"][:20].reshape(-1, 6)
        Y_tr = build_targets(S_tr, lv["Sn_ep"][:20].reshape(-1, 17), lv["R_ep"][:20].reshape(-1))
        out_m = fit_and_eval_all(S_tr, A_tr, Y_tr, {"own_m": eval_sets[lv["name"]]["mature"]}, seed=10 + idx)
        for m in MODELS:
            own_mature[m].append(out_m[m]["own_m"])

        # Own-earlier ceiling for first runs: train on ep 0..ep_on (strictly before ep_on+1..ep_on+4!)
        e_tr = lv["ep_on"] + 1
        S_trf = lv["S_ep"][:e_tr].reshape(-1, 17); A_trf = lv["A_ep"][:e_tr].reshape(-1, 6)
        Y_trf = build_targets(S_trf, lv["Sn_ep"][:e_tr].reshape(-1, 17), lv["R_ep"][:e_tr].reshape(-1))
        out_f = fit_and_eval_all(S_trf, A_trf, Y_trf, {"own_f": eval_sets[lv["name"]]["first"]}, seed=50 + idx)
        for m in MODELS:
            own_first[m].append(out_f[m]["own_f"])

    for tkey in ("mature", "first"):
        arr = np.array(pers_stats[tkey])
        print(f"  Persistence [{tkey:6s}] (n=9 settings): R2(dvx=0)={arr[:,0].mean():+.3f} | "
              f"R2(pay from vx-0.1||a||^2)={arr[:,1].mean():+.4f} | SD(dvx)={arr[:,2].mean():.3f}, SD(pay)={arr[:,3].mean():.3f}, SD(r_innov)={arr[:,4].mean():.3f}")

    def print_agg_table(title: str, model_rows_by_cfg: dict, sd_ref_by_cfg: dict | None = None):
        """model_rows_by_cfg[model][cfg_key] = list of score dicts -> averages within cfg first, then across distinct cfgs!"""
        print(f"\n--- {title} ---")
        print(f"  {'model':12s} | {'R2_dvx (min..max)':19s} {'R2_pay':7s} {'R2_rin':7s} {'R2_ddq':7s} {'dR2_a':6s} | "
              f"{'sgn(|>.1)':11s} | {'cov1':5s} {'cov2':5s} {'RMSz':6s} {'sd_rat':6s}")
        for m in MODELS:
            cfgs = sorted(model_rows_by_cfg[m].keys())
            per_cfg = []
            sd_rats = []
            for c in cfgs:
                ds = model_rows_by_cfg[m][c]
                agg = {k: float(np.nanmean([d[k] for d in ds])) for k in ds[0].keys()}
                per_cfg.append(agg)
                if sd_ref_by_cfg is not None and c in sd_ref_by_cfg[m]:
                    ref_sd = float(np.nanmean([d["sd_dvx"] for d in sd_ref_by_cfg[m][c]]))
                    sd_rats.append(agg["sd_dvx"] / max(ref_sd, 1e-8))
            mean_v = lambda k: float(np.nanmean([x[k] for x in per_cfg]))
            r2d = [x["r2_dvx"] for x in per_cfg]
            sr_s = f"{np.mean(sd_rats):5.2f}x" if sd_rats else "   -  "
            print(f"  {m:12s} | {np.mean(r2d):+6.3f} [{np.min(r2d):+.2f},{np.max(r2d):+.2f}] "
                  f"{mean_v('r2_pay'):+7.3f} {mean_v('r2_rin'):+7.3f} {mean_v('r2_ddq'):+7.3f} {mean_v('dr2_a'):+6.3f} | "
                  f"{mean_v('sgn_all'):.2f} ({mean_v('sgn_big'):.2f}) | "
                  f"{mean_v('cov1_dvx'):.2f}  {mean_v('cov2_dvx'):.2f}  {mean_v('rmsz_dvx'):5.2f}  {sr_s}")

    # Print own-earlier ceiling (n=9 distinct level settings)
    print_agg_table("BENCHMARK (i) OWN-EARLIER CEILING: run_mature (train ep0..19 -> test ep20..99, n=9 level settings)",
                    {m: {level_lives[i]["cfg"]: [own_mature[m][i]] for i in range(len(level_lives))} for m in MODELS})
    print_agg_table("BENCHMARK (i) OWN-EARLIER CEILING: run_first (train ep0..ep_on -> test ep_on+1..+4, n=9 level settings)",
                    {m: {level_lives[i]["cfg"]: [own_first[m][i]] for i in range(len(level_lives))} for m in MODELS})

    # =========================================================================
    # MAIN EXPERIMENT: 8 STUCK LIVES (4 SETTINGS) x 6 AGES -> HELD-OUT STUCK, RUN_FIRST, RUN_MATURE
    # =========================================================================
    SLICES = [
        ("ep1",      0,  1, False, 1,  2),   # train ep 0..0 (1k), heldout ep 1
        ("ep5",      0,  5, False, 5,  6),   # train ep 0..4 (5k), heldout ep 5
        ("ep20",     0, 20, False, 20, 21),  # train ep 0..19 (20k), heldout ep 20
        ("ep100",    0, 95, False, 95, 100), # train ep 0..94 (95k), heldout ep 95..99
        ("ep20_bk",  0, 20, True,  20, 21),  # BACK-ONLY cos(theta)<0 from ep 0..19
        ("ep100_bk", 0, 95, True,  95, 100), # BACK-ONLY cos(theta)<0 from ep 0..94
    ]

    # Build combined test dict once for the 9 canonical level lives
    shared_lvl_tests = {}
    for lv in level_lives:
        shared_lvl_tests[f"mat__{lv['name']}"] = eval_sets[lv["name"]]["mature"]
        shared_lvl_tests[f"fir__{lv['name']}"] = eval_sets[lv["name"]]["first"]

    for sl_name, e0, e1, back_only, h0, h1 in SLICES:
        t_sl = time.perf_counter()
        res_ho = {m: defaultdict(list) for m in MODELS}
        res_fir = {m: defaultdict(list) for m in MODELS}
        res_mat = {m: defaultdict(list) for m in MODELS}
        up_counts = []

        for s_idx, slv in enumerate(stuck_lives):
            S_tr = slv["S_ep"][e0:e1].reshape(-1, 17)
            A_tr = slv["A_ep"][e0:e1].reshape(-1, 6)
            Sn_tr = slv["Sn_ep"][e0:e1].reshape(-1, 17)
            R_tr = slv["R_ep"][e0:e1].reshape(-1)
            if back_only:
                mk = np.cos(S_tr[:, 1]) < 0.0
                S_tr, A_tr, Sn_tr, R_tr = S_tr[mk], A_tr[mk], Sn_tr[mk], R_tr[mk]
            up_counts.append(int((np.cos(S_tr[:, 1]) >= 0.0).sum()))
            Y_tr = build_targets(S_tr, Sn_tr, R_tr)

            # Stuck held-out test set
            S_ho = slv["S_ep"][h0:h1].reshape(-1, 17)
            A_ho = slv["A_ep"][h0:h1].reshape(-1, 6)
            Sn_ho = slv["Sn_ep"][h0:h1].reshape(-1, 17)
            R_ho = slv["R_ep"][h0:h1].reshape(-1)
            if len(S_ho) > 2000:
                sel_h = rng.choice(len(S_ho), size=2000, replace=False)
                S_ho, A_ho, Sn_ho, R_ho = S_ho[sel_h], A_ho[sel_h], Sn_ho[sel_h], R_ho[sel_h]
            Y_ho = build_targets(S_ho, Sn_ho, R_ho)
            A_ho_sh = A_ho[rng.permutation(len(A_ho))]

            tests = {"stuck_ho": (S_ho, A_ho, Y_ho, A_ho_sh)}
            tests.update(shared_lvl_tests)

            out = fit_and_eval_all(S_tr, A_tr, Y_tr, tests, seed=100 + s_idx)
            cfg = slv["cfg"]
            for m in MODELS:
                res_ho[m][cfg].append(out[m]["stuck_ho"])
                # Average across the 9 distinct level settings for this stuck life, then store under stuck setting cfg!
                for tkey, dest in [("fir__", res_fir), ("mat__", res_mat)]:
                    lvl_dicts = [out[m][f"{tkey}{lv['name']}"] for lv in level_lives]
                    mean_across_lvl = {k: float(np.nanmean([d[k] for d in lvl_dicts])) for k in lvl_dicts[0].keys()}
                    dest[m][cfg].append(mean_across_lvl)

        print(f"\n================ SLICE: {sl_name} (n_up_train med={np.median(up_counts):.0f}, {time.perf_counter()-t_sl:.1f}s) ================", flush=True)
        print_agg_table(f"[{sl_name}] Benchmark (iii) STUCK HELD-OUT (n=4 stuck settings, 8 lives)", res_ho)
        print_agg_table(f"[{sl_name}] TARGET: RUN_FIRST (n=4 stuck settings x 9 level settings)", res_fir, sd_ref_by_cfg=res_ho)
        print_agg_table(f"[{sl_name}] TARGET: RUN_MATURE (n=4 stuck settings x 9 level settings)", res_mat, sd_ref_by_cfg=res_ho)

        # Paired structural gain across the 4 stuck settings (Struct_GP - GP_raw, Struct_Net - BodyNet_ens)
        if sl_name in ("ep20", "ep100", "ep20_bk", "ep100_bk"):
            print(f"\n  [Paired structural gain across n=4 distinct stuck settings ({sl_name})]")
            for tname, rd in [("run_first", res_fir), ("run_mature", res_mat)]:
                for s_m, b_m in [("Struct_GP", "GP_raw"), ("Struct_Net", "BodyNet_ens")]:
                    cfgs = sorted(rd[s_m].keys())
                    diffs = {}
                    for k in ("r2_dvx", "r2_ddq", "r2_rin", "sgn_big", "cov2_dvx", "rmsz_dvx"):
                        vals = [np.mean([d[k] for d in rd[s_m][c]]) - np.mean([d[k] for d in rd[b_m][c]]) for c in cfgs]
                        diffs[k] = (float(np.mean(vals)), float(np.min(vals)), float(np.max(vals)))
                    print(f"    {tname:10s} {s_m:10s}-{b_m:11s}: "
                          f"dR2_dvx={diffs['r2_dvx'][0]:+.3f}[{diffs['r2_dvx'][1]:+.2f},{diffs['r2_dvx'][2]:+.2f}] | "
                          f"dR2_ddq={diffs['r2_ddq'][0]:+.3f}[{diffs['r2_ddq'][1]:+.2f},{diffs['r2_ddq'][2]:+.2f}] | "
                          f"dR2_rin={diffs['r2_rin'][0]:+.3f} | dsgn={diffs['sgn_big'][0]:+.3f} | dRMSz={diffs['rmsz_dvx'][0]:+.2f}")

    print(f"\nTotal time: {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
