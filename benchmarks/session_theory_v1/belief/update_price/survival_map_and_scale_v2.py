"""Anchored survival map S_1 + Astra's multi-step d_h/h at h_left + Exp vs Mat32 + Astra Student-t contrast.
(Lead 729e2c48, 0117281a, bec730f5 & Astra d3068bad; saved rows only, closed form; pre-registered in
reply_729e_prereg.md & reply_bec7_addendum.md).

Kernels compared side-by-side:
  - Exp   : rough exponential (Matern-1/2), exp(-d / ell)
  - Mat32 : smooth Matern-3/2, (1 + sqrt(3) d / ell) * exp(-sqrt(3) d / ell)

Headline (bec730f5):
  Exact O(log h) evaluation of Astra's anchored triangular recursion d_h(p) = h - W_p (I + A + ... + A^{h-1}) 1
  at h_left = 100,000 - age*1,000 (99k at ep1, 95k at ep5, 80k at ep20, 5k at ep100; plus h=1, 100, 1000),
  reporting BOTH share gap (d_h(try) - d_h(own_back))/h AND raw turns-of-c0 gap d_h(try) - d_h(own_back),
  for try in {run_first, run_mature, own_up, v_fall, v_clumsy}, plus spectral stability (max |d_h(ch)/h|).

Mandatory synthetic unit tests (run before loading real data):
  UT1: Free intercept 1 - sum w_free === 0 (<1e-12) vs anchored fixed-level S_1(x).
  UT2: Fast O(log h) d_h/h matches brute-force GP refits (h=1..20) AND hope_leaks_back.py closed form (h=200, 90k) to <1e-10.
  UT3: Exact shift+scale invariance (y -> 7.3 y + 1000, beta -> 7.3^2 beta) of Student-t z (<1e-11) + eta=0 exact dedup.
"""
import glob
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import t as T_dist

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, DEV, short_life_name, config_group, classify_life_end
from onset_hazard_audit import detect_onset_life
from stuck_to_running_transfer import build_targets, rotate_to_body

ELL_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
ETA_GRID = (1e-4, 1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0)
WC_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
KERNELS = ("Exp", "Mat32")
REGIONS = ("own_back", "own_up", "run_first", "run_mature", "v_fall", "v_clumsy", "v_bk_oth")


@torch.no_grad()
def ker_from_dist(dist: torch.Tensor, ell: float, kname: str) -> torch.Tensor:
    if kname == "Exp":
        return torch.exp(-dist / ell)
    s = (math.sqrt(3.0) / ell) * dist
    return (1.0 + s) * torch.exp(-s)


def struct_feats_sa(S: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = S[:, 0:1]; th = S[:, 1]; q = S[:, 2:8]
    vx, vz, om = S[:, 8], S[:, 9], S[:, 10:11]; dq = S[:, 11:17]
    vbx, vbz = rotate_to_body(vx, vz, th)
    xl = np.concatenate([q, dq, A, vbx[:, None], vbz[:, None], om], axis=1).astype(np.float64)
    xc = np.concatenate([z, np.sin(th)[:, None], np.cos(th)[:, None], xl], axis=1).astype(np.float64)
    return xl, xc


def struct_feats_s(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = S[:, 0:1]; th = S[:, 1]; q = S[:, 2:8]
    vx, vz, om = S[:, 8], S[:, 9], S[:, 10:11]; dq = S[:, 11:17]
    vbx, vbz = rotate_to_body(vx, vz, th)
    xl = np.concatenate([q, dq, vbx[:, None], vbz[:, None], om], axis=1).astype(np.float64)
    xc = np.concatenate([z, np.sin(th)[:, None], np.cos(th)[:, None], xl], axis=1).astype(np.float64)
    return xl, xc


class FeatScaler:
    def __init__(self, geom: str):
        self.geom = geom  # 'Raw', 'Struct', 'Raw_s', 'Struct_s'

    def fit(self, S: np.ndarray, A: np.ndarray):
        if self.geom == "Raw":
            X = np.concatenate([S, A], axis=1).astype(np.float64)
            self.mu = X.mean(0); self.sd = np.maximum(X.std(0), 1e-2)
        elif self.geom == "Raw_s":
            X = S.astype(np.float64)
            self.mu = X.mean(0); self.sd = np.maximum(X.std(0), 1e-2)
        else:
            xl, xc = struct_feats_sa(S, A) if self.geom == "Struct" else struct_feats_s(S)
            self.mu_l = xl.mean(0); self.sd_l = np.maximum(xl.std(0), 1e-2)
            self.mu_c = xc.mean(0); self.sd_c = np.maximum(xc.std(0), 1e-2)
            self.mu_c[1] = 0.0; self.sd_c[1] = 1.0  # sin(theta)
            self.mu_c[2] = 0.0; self.sd_c[2] = 1.0  # cos(theta)
        return self

    def transform(self, S: np.ndarray, A: np.ndarray | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.geom == "Raw":
            X = np.concatenate([S, A], axis=1).astype(np.float64)
            Xn = np.clip((X - self.mu) / self.sd, -10.0, 10.0)
            return torch.from_numpy(Xn).to(DEV, dtype=torch.float64), None
        elif self.geom == "Raw_s":
            Xn = np.clip((S.astype(np.float64) - self.mu) / self.sd, -10.0, 10.0)
            return torch.from_numpy(Xn).to(DEV, dtype=torch.float64), None
        else:
            xl, xc = struct_feats_sa(S, A) if self.geom == "Struct" else struct_feats_s(S)
            xln = np.clip((xl - self.mu_l) / self.sd_l, -10.0, 10.0)
            xcn = np.clip((xc - self.mu_c) / self.sd_c, -10.0, 10.0)
            return (
                torch.from_numpy(xln).to(DEV, dtype=torch.float64),
                torch.from_numpy(xcn).to(DEV, dtype=torch.float64),
            )


@torch.no_grad()
def reml_score_from_chol(L: torch.Tensor, Yc: torch.Tensor, ones: torch.Tensor) -> np.ndarray:
    N = L.shape[0]
    B = torch.cat([Yc, ones], dim=1)
    Z = torch.linalg.solve_triangular(L, B, upper=False)
    z1 = Z[:, -1:]
    zy = Z[:, :-1]
    s11 = float((z1 * z1).sum().item())
    m_hat = (z1 * zy).sum(dim=0, keepdim=True) / s11
    quad = ((zy - m_hat * z1) ** 2).sum(dim=0).clamp(min=1e-18).cpu().numpy()
    logdet = 2.0 * float(torch.log(torch.diagonal(L)).sum().item())
    return -0.5 * ((N - 1) * np.log(quad / max(N - 1, 1)) + logdet + math.log(max(s11, 1e-18)))


@torch.no_grad()
def tune_reml_point(
    Xl: torch.Tensor, Xc: torch.Tensor | None, Y: np.ndarray, is_struct: bool, kname: str
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    N = Xl.shape[0]
    Yc_np = Y.astype(np.float64) - Y.astype(np.float64).mean(axis=0, keepdims=True)
    Yc = torch.from_numpy(Yc_np).to(DEV, dtype=torch.float64)
    ones = torch.ones((N, 1), device=DEV, dtype=torch.float64)
    eye = torch.eye(N, device=DEV, dtype=torch.float64)

    dl = torch.cdist(Xl, Xl, p=2.0) / math.sqrt(Xl.shape[1])
    dc = (torch.cdist(Xc, Xc, p=2.0) / math.sqrt(Xc.shape[1])) if is_struct else None
    wc_list = WC_GRID if is_struct else (0.0,)

    best_ev0, best_cfg0 = -float("inf"), None
    best_eva, best_cfga = -float("inf"), None
    for ell in ELL_GRID:
        Kl = ker_from_dist(dl, ell, kname)
        Kc = ker_from_dist(dc, ell, kname) if is_struct else None
        for wc in wc_list:
            Kb = ((1.0 - wc) * Kl + wc * Kc) if is_struct else Kl
            for eta in ETA_GRID:
                L = torch.linalg.cholesky(Kb + eta * eye)
                evs = reml_score_from_chol(L, Yc, ones)
                ev0, eva = float(evs[0]), float(evs.sum())
                if ev0 > best_ev0:
                    best_ev0 = ev0; best_cfg0 = (ell, wc, eta)
                if eva > best_eva:
                    best_eva = eva; best_cfga = (ell, wc, eta)
    return best_cfg0, best_cfga


@torch.no_grad()
def build_seg_gram(X_seg: torch.Tensor, ell: float, kname: str) -> torch.Tensor:
    n_seg, P, D = X_seg.shape
    Xf = X_seg.reshape(n_seg * P, D)
    inv_sd = 1.0 / math.sqrt(D)
    K_seg = torch.empty((n_seg, n_seg), device=DEV, dtype=torch.float64)
    BLK = 64
    for i0 in range(0, n_seg, BLK):
        i1 = min(n_seg, i0 + BLK)
        dist = torch.cdist(Xf[i0 * P : i1 * P], Xf, p=2.0) * inv_sd
        K_seg[i0:i1] = ker_from_dist(dist, ell, kname).reshape(i1 - i0, P, n_seg, P).mean(dim=(1, 3))
    return 0.5 * (K_seg + K_seg.T)


@torch.no_grad()
def build_seg_cross(X_tr_seg: torch.Tensor, X_te_pts: torch.Tensor, ell: float, kname: str) -> torch.Tensor:
    n_tr, P, D = X_tr_seg.shape
    Xf = X_tr_seg.reshape(n_tr * P, D)
    inv_sd = 1.0 / math.sqrt(D)
    n_te = X_te_pts.shape[0]
    out = torch.empty((n_tr, n_te), device=DEV, dtype=torch.float64)
    BLK = 512
    for j0 in range(0, n_te, BLK):
        j1 = min(n_te, j0 + BLK)
        dist = torch.cdist(Xf, X_te_pts[j0:j1], p=2.0) * inv_sd
        out[:, j0:j1] = ker_from_dist(dist, ell, kname).reshape(n_tr, P, j1 - j0).mean(dim=1)
    return out


@torch.no_grad()
def tune_reml_seg(
    Xl_seg: torch.Tensor, Xc_seg: torch.Tensor | None, y: np.ndarray, is_struct: bool, kname: str
) -> tuple[float, float, float]:
    n = len(y)
    yc = torch.from_numpy((y - y.mean()).astype(np.float64)[:, None]).to(DEV, dtype=torch.float64)
    ones = torch.ones((n, 1), device=DEV, dtype=torch.float64)
    eye = torch.eye(n, device=DEV, dtype=torch.float64)
    wc_list = WC_GRID if is_struct else (0.0,)
    best_ev, best_cfg = -float("inf"), None
    for ell in ELL_GRID:
        Kl = build_seg_gram(Xl_seg, ell, kname)
        Kc = build_seg_gram(Xc_seg, ell, kname) if is_struct else None
        for wc in wc_list:
            Kb = ((1.0 - wc) * Kl + wc * Kc) if is_struct else Kl
            for eta in ETA_GRID:
                L = torch.linalg.cholesky(Kb + eta * eye)
                ev = float(reml_score_from_chol(L, yc, ones)[0])
                if ev > best_ev:
                    best_ev = ev; best_cfg = (ell, wc, eta)
    return best_cfg


@torch.no_grad()
def kernel_block(
    Xl_a: torch.Tensor, Xc_a: torch.Tensor | None,
    Xl_b: torch.Tensor, Xc_b: torch.Tensor | None,
    ell: float, wc: float, is_struct: bool, kname: str,
) -> torch.Tensor:
    dl = torch.cdist(Xl_a, Xl_b, p=2.0) / math.sqrt(Xl_a.shape[1])
    Kl = ker_from_dist(dl, ell, kname)
    if not is_struct:
        return Kl
    dc = torch.cdist(Xc_a, Xc_b, p=2.0) / math.sqrt(Xc_a.shape[1])
    return (1.0 - wc) * Kl + wc * ker_from_dist(dc, ell, kname)


@torch.no_grad()
def compute_survival_map(
    Xl_tr: torch.Tensor, Xc_tr: torch.Tensor | None,
    cfg: tuple[float, float, float], is_struct: bool, kname: str,
    region_tensors: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
) -> dict[str, dict]:
    """Anchored (fixed birth level) one-fit survival S_1(x) = 1 - sum w(x) and latent SD survival sd_frac(x)."""
    ell, wc, eta = cfg
    N = Xl_tr.shape[0]
    K = kernel_block(Xl_tr, Xc_tr, Xl_tr, Xc_tr, ell, wc, is_struct, kname)
    K.diagonal().add_(eta)
    L = torch.linalg.cholesky(K)
    ones = torch.ones((N, 1), device=DEV, dtype=torch.float64)
    alpha_1 = torch.cholesky_solve(ones, L)[:, 0]

    out = {}
    BLK = 1024
    for rname, (Xl_te, Xc_te) in region_tensors.items():
        M = Xl_te.shape[0]
        s1 = np.empty(M, dtype=np.float64)
        sdf = np.empty(M, dtype=np.float64)
        for i0 in range(0, M, BLK):
            i1 = min(M, i0 + BLK)
            Ks = kernel_block(Xl_tr, Xc_tr, Xl_te[i0:i1], Xc_te[i0:i1] if is_struct else None, ell, wc, is_struct, kname)
            s1[i0:i1] = (1.0 - Ks.T @ alpha_1).cpu().numpy()
            V = torch.linalg.solve_triangular(L, Ks, upper=False)
            sdf[i0:i1] = torch.sqrt(torch.clamp(1.0 - (V ** 2).sum(dim=0), min=0.0)).cpu().numpy()
        out[rname] = dict(
            med=float(np.median(s1)), mean=float(np.mean(s1)),
            frac_neg=float(np.mean(s1 < 0.0)), frac_gt1=float(np.mean(s1 > 1.0)),
            sdf_med=float(np.median(sdf)),
        )
    return out


@torch.no_grad()
def geom_sum_vec_fast(A: torch.Tensor, h: int) -> tuple[torch.Tensor | None, bool]:
    """Exact O(log h) binary exponentiation for G(h) = (I + A + A^2 + ... + A^{h-1}) @ 1_N.
    Returns (G(h), exploded). Stops early if entries blow past 1e14."""
    N = A.shape[0]
    ones = torch.ones(N, device=A.device, dtype=A.dtype)
    if h == 1:
        return ones, False
    M = A.clone()
    v = ones.clone()
    acc = torch.zeros(N, device=A.device, dtype=A.dtype)
    rem = h
    step_pow = 1
    while rem > 0:
        if rem & 1:
            acc = v + M @ acc
            m_acc = float(torch.max(torch.abs(acc)).item())
            if (not math.isfinite(m_acc)) or m_acc > 1e14:
                return None, True
        rem >>= 1
        if rem > 0:
            v = v + M @ v
            M = M @ M
            step_pow <<= 1
            m_v = float(torch.max(torch.abs(v)).item())
            m_M = float(torch.max(torch.abs(M)).item())
            if (not math.isfinite(m_v)) or (not math.isfinite(m_M)) or m_v > 1e14 or m_M > 1e12:
                return None, True
    return acc, False


@torch.no_grad()
def compute_triangular_dh(
    Xl_s: torch.Tensor, Xc_s: torch.Tensor | None,
    Xl_sn: torch.Tensor, Xc_sn: torch.Tensor | None,
    cfg: tuple[float, float, float], is_struct: bool, kname: str,
    region_tensors: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
    horizons: tuple[int, ...],
) -> dict:
    """Exact O(log h) evaluation of Astra's anchored triangular recursion:
       d_h(p) = h - W_p @ G(h),  G(h) = (I + A + ... + A^{h-1}) 1,  A = K(S', S) K_eta^{-1}.
    Returns d_h/h medians & means per region at each h, exact ch_max = max_i |d_h(s'_i)/h|,
    and spectral norm estimate (1-step row L1 norm max_i sum_j |A_ij| & top |eig| via 30 power steps)."""
    ell, wc, eta = cfg
    N = Xl_s.shape[0]
    K = kernel_block(Xl_s, Xc_s, Xl_s, Xc_s, ell, wc, is_struct, kname)
    K.diagonal().add_(eta)
    L = torch.linalg.cholesky(K)
    K_s_sn = kernel_block(Xl_s, Xc_s, Xl_sn, Xc_sn, ell, wc, is_struct, kname)
    A = torch.cholesky_solve(K_s_sn, L).T  # (N, N): row i = alpha(s'_i)'

    # Precompute row L1 norm max & median of |alpha|, plus negative weight mass!
    row_l1 = A.abs().sum(dim=1)
    neg_mass = torch.clamp(-A, min=0.0).sum(dim=1)
    row_l1_max = float(row_l1.max().item())
    row_l1_med = float(row_l1.median().item())
    neg_med = float(neg_mass.median().item())

    # Precompute K(S, P) for each region
    reg_Ks = {
        rn: kernel_block(Xl_s, Xc_s, Xl_te, Xc_te if is_struct else None, ell, wc, is_struct, kname)
        for rn, (Xl_te, Xc_te) in region_tensors.items()
    }

    out = {}
    ch_max = {}
    exploded = {}
    for h in horizons:
        G_h, expl = geom_sum_vec_fast(A, h)
        exploded[h] = expl
        if expl or G_h is None:
            ch_max[h] = float("inf")
            out[h] = {rn: dict(med=float("nan"), mean=float("nan"), raw_med=float("nan")) for rn in region_tensors}
            continue
        # d_h(S') = h - A @ G_h
        d_ch = float(h) - A @ G_h
        cm = float(torch.max(torch.abs(d_ch / float(h))).item())
        ch_max[h] = cm
        if (not math.isfinite(cm)) or cm > 1e12:
            exploded[h] = True
            out[h] = {rn: dict(med=float("nan"), mean=float("nan"), raw_med=float("nan")) for rn in region_tensors}
            continue
        w_g = torch.cholesky_solve(G_h[:, None], L)[:, 0]  # K_eta^{-1} G(h)
        out[h] = {}
        for rn, Ks in reg_Ks.items():
            dh = (float(h) - Ks.T @ w_g).cpu().numpy()
            out[h][rn] = dict(
                med=float(np.median(dh / float(h))),
                mean=float(np.mean(dh / float(h))),
                raw_med=float(np.median(dh)),
                raw_mean=float(np.mean(dh)),
            )
    return dict(regions=out, ch_max=ch_max, exploded=exploded, row_l1_max=row_l1_max, row_l1_med=row_l1_med, neg_med=neg_med)


@torch.no_grad()
def astra_student_t_contrast(
    K_tr: torch.Tensor, y_tr: np.ndarray, k_tr_u: torch.Tensor, k_uu: float,
    true_contrast: float, eta: float, alpha: float = 1.0, beta: float = 1e-2, piv_tol: float = 1e-10,
) -> dict:
    n = len(y_tr)
    y_t = torch.from_numpy(y_tr.astype(np.float64)).to(DEV, dtype=torch.float64)
    if eta == 0.0:
        L_buf = torch.zeros((n, n), device=DEV, dtype=torch.float64)
        act_idx = []; r = 0
        for i in range(n):
            k_ii = float(K_tr[i, i].item())
            if r == 0:
                if k_ii > piv_tol:
                    L_buf[0, 0] = math.sqrt(k_ii); act_idx.append(i); r = 1
            else:
                sol = torch.linalg.solve_triangular(L_buf[:r, :r], K_tr[act_idx, i : i + 1], upper=False)[:, 0]
                v_i = k_ii - float((sol * sol).sum().item())
                if v_i > piv_tol:
                    L_buf[r, :r] = sol; L_buf[r, r] = math.sqrt(v_i); act_idx.append(i); r += 1
        L = L_buf[:r, :r]; y_act = y_t[act_idx]; ku_act = k_tr_u[act_idx]
    else:
        r = n
        K_e = K_tr.clone(); K_e.diagonal().add_(eta)
        L = torch.linalg.cholesky(K_e)
        y_act = y_t; ku_act = k_tr_u

    yc = (y_act - y_act.mean())[:, None]
    ones = torch.ones((r, 1), device=DEV, dtype=torch.float64)
    Z = torch.linalg.solve_triangular(L, torch.cat([yc, ones, ku_act[:, None]], dim=1), upper=False)
    zy, z1, zu = Z[:, 0], Z[:, 1], Z[:, 2]
    s11 = float((z1 * z1).sum().item())
    res_z = zy - (float((z1 * zy).sum().item()) / s11) * z1
    quad = float((res_z * res_z).sum().item())
    mean_u = float((zu * res_z).sum().item())
    one_w_u = float((z1 * zu).sum().item())
    v_post_u = max(float(k_uu) - float((zu * zu).sum().item()) + (one_w_u ** 2) / s11, 1e-14)
    nu = 2.0 * alpha + float(r - 1)
    s_post2 = (2.0 * beta + quad) / nu
    ell_u = math.sqrt(s_post2 * v_post_u)
    z_val = (true_contrast - mean_u) / max(ell_u, 1e-14)
    return dict(r=r, nu=nu, s_post=math.sqrt(s_post2), true_c=true_contrast, mean_u=mean_u,
                ell_u=ell_u, z=z_val, p_upper=float(T_dist.sf(z_val, df=nu)))


# =============================================================================
# MANDATORY SYNTHETIC UNIT TESTS (BOTH Exp AND Mat32)
# =============================================================================
def run_unit_tests():
    print("================ UNIT TESTS (SYNTHETIC) ================", flush=True)
    rng = np.random.default_rng(123)

    # UT1: Free intercept 1 - sum w_free === 0 vs anchored S_1(x)
    N = 40
    X_tr = torch.from_numpy(rng.normal(0, 1.0, size=(N, 4))).to(DEV, dtype=torch.float64)
    X_near = X_tr[:5] + 0.01 * torch.randn((5, 4), device=DEV, dtype=torch.float64)
    X_far = torch.full((5, 4), 25.0, device=DEV, dtype=torch.float64)
    for kn in KERNELS:
        K = kernel_block(X_tr, None, X_tr, None, 1.5, 0.0, False, kn) + 1e-4 * torch.eye(N, device=DEV, dtype=torch.float64)
        L = torch.linalg.cholesky(K)
        a1 = torch.cholesky_solve(torch.ones((N, 1), device=DEV, dtype=torch.float64), L)[:, 0]
        s11 = float(a1.sum().item())
        for label, Xq in [("near", X_near), ("far", X_far)]:
            Ks = kernel_block(X_tr, None, Xq, None, 1.5, 0.0, False, kn)
            w_fix = torch.cholesky_solve(Ks, L)
            w_free = w_fix + a1[:, None] * ((1.0 - w_fix.sum(0, keepdim=True)) / s11)
            assert float(torch.max(torch.abs(1.0 - w_free.sum(0))).item()) < 1e-12
            s1_fix = (1.0 - w_fix.sum(0)).cpu().numpy()
            if label == "near":
                assert np.mean(s1_fix) < 0.10
            else:
                assert np.min(s1_fix) > 0.999
    print("UT1 PASS (Exp & Mat32): free-intercept 1-sum(w) < 1e-12; anchored S_1 near~0, far~1.", flush=True)

    # UT2: Fast O(log h) d_h/h vs brute-force GP refits (h=1..20) AND hope_leaks_back closed form (h=90,000)!
    N2 = 30
    S2 = torch.from_numpy(rng.normal(0, 1.0, size=(N2, 3))).to(DEV, dtype=torch.float64)
    Sn2 = S2 + 0.2 * torch.from_numpy(rng.normal(0, 1.0, size=(N2, 3))).to(DEV, dtype=torch.float64)
    P2 = torch.from_numpy(rng.normal(0, 2.0, size=(10, 3))).to(DEV, dtype=torch.float64)
    r2 = torch.from_numpy(rng.normal(0, 1.0, size=(N2,))).to(DEV, dtype=torch.float64)
    for kn in KERNELS:
        bh_out = compute_triangular_dh(S2, None, Sn2, None, (2.0, 0.0, 0.05), False, kn, {"P": (P2, None)}, horizons=(1, 5, 10, 20))
        K2 = kernel_block(S2, None, S2, None, 2.0, 0.0, False, kn) + 0.05 * torch.eye(N2, device=DEV, dtype=torch.float64)
        L2 = torch.linalg.cholesky(K2)
        Ks_sn = kernel_block(S2, None, Sn2, None, 2.0, 0.0, False, kn)
        Ks_p = kernel_block(S2, None, P2, None, 2.0, 0.0, False, kn)
        def run_bf(c0):
            v_ch = torch.zeros(N2, device=DEV, dtype=torch.float64)
            res = {}
            for h in range(1, 21):
                al = torch.cholesky_solve((r2 + v_ch - h * c0)[:, None], L2)[:, 0]
                v_ch = h * c0 + Ks_sn.T @ al
                if h in (1, 5, 10, 20):
                    res[h] = (h * c0 + Ks_p.T @ al).cpu().numpy()
            return res
        bf5, bf0 = run_bf(5.0), run_bf(0.0)
        max_d = max(abs(float(np.median((bf5[h] - bf0[h]) / (5.0 * h))) - bh_out["regions"][h]["P"]["med"]) for h in (1, 5, 10, 20))
        assert max_d < 1e-10, f"UT2 mismatch ({kn}): {max_d}"
    # Check hope_leaks_back exact closed form at h=90,000 for uniform substochastic A with leak p=1e-4!
    p_test = 1e-4
    A_sub = torch.full((6, 6), (1.0 - p_test) / 6.0, device=DEV, dtype=torch.float64)
    G90k, expl = geom_sum_vec_fast(A_sub, 90_000)
    assert not expl
    d90k_h = float(((90_000.0 - A_sub @ G90k) / 90_000.0).mean().item())
    exact_cf = 1.0 - (1.0 - p_test) * (1.0 - (1.0 - p_test) ** 90_000) / (90_000.0 * p_test)
    assert abs(d90k_h - exact_cf) < 1e-10, f"UT2 hope_leaks_back mismatch: {d90k_h} vs {exact_cf}"
    print(f"UT2 PASS (Exp & Mat32): O(log h) d_h/h matches brute-force (<1e-10) & hope_leaks_back@90k ({d90k_h:.6f} vs {exact_cf:.6f}).", flush=True)

    # UT3: Exact shift+scale invariance of Student-t z & eta=0 exact deduplication
    N3 = 60
    X3 = torch.from_numpy(rng.normal(0, 1.0, size=(N3, 4))).to(DEV, dtype=torch.float64)
    X3_dup = torch.cat([X3, X3[:5]], dim=0)
    K3 = kernel_block(X3_dup, None, X3_dup, None, 1.5, 0.0, False, "Exp")
    K3_c = kernel_block(X3, None, X3, None, 1.5, 0.0, False, "Exp") + 1e-12 * torch.eye(N3, device=DEV, dtype=torch.float64)
    f3 = (torch.linalg.cholesky(K3_c) @ torch.from_numpy(rng.normal(size=N3)).to(DEV, dtype=torch.float64)).cpu().numpy()
    y3_dup = np.concatenate([f3, f3[:5]])
    Xa = torch.from_numpy(rng.normal(1.5, 0.5, size=(15, 4))).to(DEV, dtype=torch.float64)
    Xb = torch.from_numpy(rng.normal(-1.5, 0.5, size=(15, 4))).to(DEV, dtype=torch.float64)
    ku = kernel_block(X3_dup, None, Xa, None, 1.5, 0.0, False, "Exp").mean(1) - kernel_block(X3_dup, None, Xb, None, 1.5, 0.0, False, "Exp").mean(1)
    kuu = float(kernel_block(Xa, None, Xa, None, 1.5, 0.0, False, "Exp").mean()
                + kernel_block(Xb, None, Xb, None, 1.5, 0.0, False, "Exp").mean()
                - 2.0 * kernel_block(Xa, None, Xb, None, 1.5, 0.0, False, "Exp").mean())
    c_sc, d_sh, tc = 7.3, 1000.0, 2.5
    s0 = astra_student_t_contrast(K3, y3_dup, ku, kuu, tc, eta=0.0, alpha=1.0, beta=0.01)
    s0t = astra_student_t_contrast(K3, c_sc * y3_dup + d_sh, ku, kuu, c_sc * tc, eta=0.0, alpha=1.0, beta=(c_sc ** 2) * 0.01)
    s1 = astra_student_t_contrast(K3, y3_dup, ku, kuu, tc, eta=0.05, alpha=1.0, beta=0.01)
    s1t = astra_student_t_contrast(K3, c_sc * y3_dup + d_sh, ku, kuu, c_sc * tc, eta=0.05, alpha=1.0, beta=(c_sc ** 2) * 0.01)
    assert s0["r"] == N3 and abs(s0["z"] - s0t["z"]) < 1e-10 and abs(s1["z"] - s1t["z"]) < 1e-11
    print(f"UT3 PASS: exact dedup r={s0['r']}/{len(y3_dup)}, affine invariance dz={abs(s1['z']-s1t['z']):.2e} (eta=0 dz={abs(s0['z']-s0t['z']):.2e}).", flush=True)
    print("UNIT TESTS PASSED!\n", flush=True)


def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    run_unit_tests()

    SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
    stuck_lives, broken_lives = [], []
    level_by_cfg = {}

    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        bname = os.path.basename(os.path.dirname(p))
        if any(k in bname for k in SKIP):
            continue
        row = torch.load(p, map_location="cpu", weights_only=False)
        S = row["S"].numpy()
        if len(S) < 80000:
            continue
        A = row["A"].numpy(); Sn = row["Sn"].numpy(); R = row["R"].numpy()
        er = np.asarray(row["ep_returns"], dtype=np.float64)
        E = len(S) // 1000
        S_ep = S[: E * 1000].reshape(E, 1000, -1)
        A_ep = A[: E * 1000].reshape(E, 1000, -1)
        Sn_ep = Sn[: E * 1000].reshape(E, 1000, -1)
        R_ep = R[: E * 1000].reshape(E, 1000)
        name = short_life_name(bname); cfg = config_group(name); cls = classify_life_end(S, er)
        rec = dict(name=name, cfg=cfg, cls=cls, S_ep=S_ep, A_ep=A_ep, Sn_ep=Sn_ep, R_ep=R_ep)
        if cls == "on_back":
            stuck_lives.append(rec)
        elif cls == "broken_back":
            broken_lives.append(rec)
        elif cls == "level" and cfg not in level_by_cfg:
            up90 = np.cos(S_ep[:, :, 1]) >= 0.0
            ron = detect_onset_life(S_ep[:, :, 8], up90, 50, 1.0)
            assert ron["has_on"]
            rec["ep_on"] = ron["ep_on"]; rec["up90"] = up90
            level_by_cfg[cfg] = rec

    level_lives = [level_by_cfg[c] for c in sorted(level_by_cfg)]
    print(f"Loaded {len(stuck_lives)} stuck ({len({l['cfg'] for l in stuck_lives})} cfg), "
          f"{len(level_lives)} canonical level ({len(level_lives)} cfg), {len(broken_lives)} broken_back in {time.perf_counter()-t0:.1f}s", flush=True)

    rng = np.random.default_rng(2026)
    rf_S, rf_A, rf_R100, rf_segS, rf_segA, rf_segR = [], [], [], [], [], []
    rm_S, rm_A, rm_R100, rm_segS, rm_segA, rm_segR = [], [], [], [], [], []
    for lv in level_lives:
        R_blk = lv["R_ep"].reshape(len(lv["R_ep"]), 10, 100).mean(axis=2)
        e0, e1 = lv["ep_on"] + 1, min(lv["ep_on"] + 5, 20)
        ef, tf = np.nonzero(lv["up90"][e0:e1])
        sel = rng.choice(len(ef), size=min(200, len(ef)), replace=False)
        rf_S.append(lv["S_ep"][e0:e1][ef[sel], tf[sel]]); rf_A.append(lv["A_ep"][e0:e1][ef[sel], tf[sel]])
        for e in range(e0, e1):
            for b in range(10):
                t_s = b * 100
                if np.cos(lv["S_ep"][e, t_s, 1]) >= 0.0:
                    rf_R100.append((lv["S_ep"][e, t_s], lv["A_ep"][e, t_s], float(R_blk[e, b])))
                    rf_segS.append(lv["S_ep"][e, t_s + 5 : t_s + 100 : 10])
                    rf_segA.append(lv["A_ep"][e, t_s + 5 : t_s + 100 : 10])
                    rf_segR.append(float(R_blk[e, b]))

        em, tm = np.nonzero(lv["up90"][20:100])
        selm = rng.choice(len(em), size=min(200, len(em)), replace=False)
        rm_S.append(lv["S_ep"][20:100][em[selm], tm[selm]]); rm_A.append(lv["A_ep"][20:100][em[selm], tm[selm]])
        cand_m = [(e, b) for e in range(20, 100) for b in range(10) if np.cos(lv["S_ep"][e, b * 100, 1]) >= 0.0]
        for idx_c in rng.choice(len(cand_m), size=min(25, len(cand_m)), replace=False):
            e, b = cand_m[idx_c]; t_s = b * 100
            rm_R100.append((lv["S_ep"][e, t_s], lv["A_ep"][e, t_s], float(R_blk[e, b])))
            rm_segS.append(lv["S_ep"][e, t_s + 5 : t_s + 100 : 10])
            rm_segA.append(lv["A_ep"][e, t_s + 5 : t_s + 100 : 10])
            rm_segR.append(float(R_blk[e, b]))

    RUN_FIRST_SA = (np.concatenate(rf_S, 0), np.concatenate(rf_A, 0))
    RUN_MATURE_SA = (np.concatenate(rm_S, 0), np.concatenate(rm_A, 0))
    RF_STRETCH = (np.array([x[0] for x in rf_R100]), np.array([x[1] for x in rf_R100]), np.array([x[2] for x in rf_R100]),
                  np.array(rf_segS), np.array(rf_segA), np.array(rf_segR))
    RM_STRETCH = (np.array([x[0] for x in rm_R100]), np.array([x[1] for x in rm_R100]), np.array([x[2] for x in rm_R100]),
                  np.array(rm_segS), np.array(rm_segA), np.array(rm_segR))

    def build_v_pools(my_cfg: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        vf_S, vf_A, vc_S, vc_A, vb_S, vb_A = [], [], [], [], [], []
        other_cfgs = sorted({l["cfg"] for l in stuck_lives if l["cfg"] != my_cfg})
        other_lives = [next(l for l in stuck_lives if l["cfg"] == c) for c in other_cfgs]
        for ol in other_lives + broken_lives:
            S0 = ol["S_ep"][:20].reshape(-1, 17); A0 = ol["A_ep"][:20].reshape(-1, 6)
            idx_f = np.nonzero((np.abs(np.cos(S0[:, 1])) <= 0.7) | (S0[:, 8] < 0.0))[0]
            sel = rng.choice(idx_f, size=min(300, len(idx_f)), replace=False)
            vf_S.append(S0[sel]); vf_A.append(A0[sel])
        for ol in other_lives:
            S4 = ol["S_ep"][:5].reshape(-1, 17); A4 = ol["A_ep"][:5].reshape(-1, 6)
            idx_c = np.nonzero((np.cos(S4[:, 1]) >= 0.0) & (S4[:, 8] < 0.5))[0]
            sel = rng.choice(idx_c, size=min(300, len(idx_c)), replace=False)
            vc_S.append(S4[sel]); vc_A.append(A4[sel])
            S20 = ol["S_ep"][20:100].reshape(-1, 17); A20 = ol["A_ep"][20:100].reshape(-1, 6)
            idx_b = np.nonzero(np.cos(S20[:, 1]) < 0.0)[0]
            selb = rng.choice(idx_b, size=min(300, len(idx_b)), replace=False)
            vb_S.append(S20[selb]); vb_A.append(A20[selb])
        return dict(
            v_fall=(np.concatenate(vf_S, 0), np.concatenate(vf_A, 0)),
            v_clumsy=(np.concatenate(vc_S, 0), np.concatenate(vc_A, 0)),
            v_bk_oth=(np.concatenate(vb_S, 0), np.concatenate(vb_A, 0)),
        )

    V_BY_CFG = {c: build_v_pools(c) for c in sorted({l["cfg"] for l in stuck_lives})}

    # (slice_name, train_e1, ho_e0, ho_e1, h_left)
    SLICES = [
        ("ep1",   1,  1,   5, 99_000),
        ("ep5",   5,  5,  10, 95_000),
        ("ep20",  20, 20, 25, 80_000),
        ("ep100", 95, 95, 100, 5_000),
    ]

    for sl_name, e_tr, ho0, ho1, h_left in SLICES:
        t_sl = time.perf_counter()
        print(f"\n==========================================================================================", flush=True)
        print(f"SLICE: {sl_name} (train ep 0..{e_tr-1}, held-out ep {ho0}..{ho1-1}, h_left={h_left:,})", flush=True)
        print(f"==========================================================================================", flush=True)

        surv_store = defaultdict(lambda: defaultdict(list))
        cfg_store = defaultdict(lambda: defaultdict(list))
        dh_store = defaultdict(lambda: defaultdict(list))
        t_store = defaultdict(lambda: defaultdict(list))
        sens_store = defaultdict(lambda: defaultdict(list))
        ho_up_counts = []
        horizons = (1, 100, 1000, h_left)

        for s_idx, slv in enumerate(stuck_lives):
            cfg_name = slv["cfg"]
            S_tr = slv["S_ep"][:e_tr].reshape(-1, 17)
            A_tr = slv["A_ep"][:e_tr].reshape(-1, 6)
            Sn_tr = slv["Sn_ep"][:e_tr].reshape(-1, 17)
            R_tr = slv["R_ep"][:e_tr].reshape(-1)
            Y_tr = build_targets(S_tr, Sn_tr, R_tr)
            # In-episode next action for (s,a) lived-child check (t < 999)
            S_ep_tr = slv["S_ep"][:e_tr]; A_ep_tr = slv["A_ep"][:e_tr]; Sn_ep_tr = slv["Sn_ep"][:e_tr]
            S_sa_c = S_ep_tr[:, :-1, :].reshape(-1, 17); A_sa_c = A_ep_tr[:, :-1, :].reshape(-1, 6)
            Sn_sa_c = Sn_ep_tr[:, :-1, :].reshape(-1, 17); An_sa_c = A_ep_tr[:, 1:, :].reshape(-1, 6)

            S_p100 = slv["S_ep"][:e_tr, ::100, :].reshape(-1, 17)
            A_p100 = slv["A_ep"][:e_tr, ::100, :].reshape(-1, 6)
            y_p100 = slv["R_ep"][:e_tr].reshape(-1, 100).mean(axis=1)
            S_seg = slv["S_ep"][:e_tr].reshape(-1, 100, 17)[:, 5::10, :]
            A_seg = slv["A_ep"][:e_tr].reshape(-1, 100, 6)[:, 5::10, :]

            # Strictly future held-out own_back & own_up
            S_ho = slv["S_ep"][ho0:ho1].reshape(-1, 17); A_ho = slv["A_ep"][ho0:ho1].reshape(-1, 6)
            mk_bk = np.cos(S_ho[:, 1]) < 0.0; mk_up = ~mk_bk
            ho_up_counts.append(int(mk_up.sum()))
            r_loc = np.random.default_rng(300 + s_idx)
            ib = np.nonzero(mk_bk)[0]; sel_b = r_loc.choice(ib, size=min(1000, len(ib)), replace=False)
            iu = np.nonzero(mk_up)[0]; sel_u = r_loc.choice(iu, size=min(1000, len(iu)), replace=False)

            R_ho_blk = slv["R_ep"][ho0:ho1].reshape(-1, 100).mean(axis=1)
            S_ho_st = slv["S_ep"][ho0:ho1, ::100, :].reshape(-1, 17)
            A_ho_st = slv["A_ep"][ho0:ho1, ::100, :].reshape(-1, 6)
            S_ho_seg = slv["S_ep"][ho0:ho1].reshape(-1, 100, 17)[:, 5::10, :]
            A_ho_seg = slv["A_ep"][ho0:ho1].reshape(-1, 100, 6)[:, 5::10, :]
            bk_st_mk = np.cos(S_ho_st[:, 1]) < 0.0
            OB_STRETCH = (S_ho_st[bk_st_mk], A_ho_st[bk_st_mk], R_ho_blk[bk_st_mk],
                          S_ho_seg[bk_st_mk], A_ho_seg[bk_st_mk])

            reg_raw_sa = dict(
                own_back=(S_ho[sel_b], A_ho[sel_b]),
                own_up=(S_ho[sel_u], A_ho[sel_u]),
                run_first=RUN_FIRST_SA,
                run_mature=RUN_MATURE_SA,
                **V_BY_CFG[cfg_name],
            )

            N_all = len(S_tr)
            idx_tune = np.sort(r_loc.choice(N_all, size=min(2500, N_all), replace=False)) if N_all > 2500 else np.arange(N_all)
            idx_map = np.sort(r_loc.choice(N_all, size=min(6000, N_all), replace=False)) if N_all > 6000 else np.arange(N_all)
            idx_dh = np.sort(r_loc.choice(N_all, size=min(3000, N_all), replace=False)) if N_all > 3000 else np.arange(N_all)
            idx_2500 = np.sort(r_loc.choice(N_all, size=min(2500, N_all), replace=False)) if N_all > 2500 else np.arange(N_all)
            N_sa = len(S_sa_c)
            idx_dh_sa = np.sort(r_loc.choice(N_sa, size=min(3000, N_sa), replace=False)) if N_sa > 3000 else np.arange(N_sa)

            for geom in ("Raw", "Struct", "Raw_s", "Struct_s"):
                is_struct = geom.startswith("Struct")
                is_state_only = geom.endswith("_s")
                sc = FeatScaler(geom).fit(S_tr, A_tr)
                reg_t = {rn: sc.transform(sa[0], sa[1]) for rn, sa in reg_raw_sa.items()}

                Xl_tu, Xc_tu = sc.transform(S_tr[idx_tune], A_tr[idx_tune])
                Y_tu = Y_tr[idx_tune, :8].copy()
                if is_struct:
                    dvbx, dvbz = rotate_to_body(Y_tu[:, 0], Y_tu[:, 1], S_tr[idx_tune, 1])
                    Y_tu[:, 0], Y_tu[:, 1] = dvbx, dvbz
                Xl_p, Xc_p = sc.transform(S_p100, A_p100)
                Xl_m, Xc_m = sc.transform(S_tr[idx_map], A_tr[idx_map])

                for kname in KERNELS:
                    cfg_ldvx, cfg_lall = tune_reml_point(Xl_tu, Xc_tu, Y_tu, is_struct, kname)
                    cfg_p100, _ = tune_reml_point(Xl_p, Xc_p, y_p100[:, None], is_struct, kname)

                    for tag, cf in [("Land_dvx", cfg_ldvx), ("Land_all", cfg_lall), ("Pay100_tr", cfg_p100)]:
                        key = f"{kname}__{geom}__{tag}"
                        cfg_store[key][cfg_name].append(cf)
                        surv_store[key][cfg_name].append(compute_survival_map(Xl_m, Xc_m, cf, is_struct, kname, reg_t))

                    key_pt = f"{kname}__{geom}__Pay100_pt"
                    cfg_store[key_pt][cfg_name].append(cfg_p100)
                    surv_store[key_pt][cfg_name].append(compute_survival_map(Xl_p, Xc_p, cfg_p100, is_struct, kname, reg_t))

                    if (not is_state_only) and sl_name in ("ep20", "ep100"):
                        Xl_25, Xc_25 = sc.transform(S_tr[idx_2500], A_tr[idx_2500])
                        sens_store[f"{kname}__{geom}__N2500"][cfg_name].append(
                            compute_survival_map(Xl_25, Xc_25, cfg_lall, is_struct, kname, reg_t)
                        )

                    # Astra's triangular d_h/h at h_left (exact state-only Raw_s/Struct_s + lived-child Raw (s,a)!)
                    if is_state_only:
                        Xl_b, Xc_b = sc.transform(S_tr[idx_dh], A_tr[idx_dh])
                        Xl_bn, Xc_bn = sc.transform(Sn_tr[idx_dh], A_tr[idx_dh])
                        for tag, cf in [("Land_all", cfg_lall), ("Pay100", cfg_p100)]:
                            dh_store[f"{kname}__{geom}__{tag}"][cfg_name].append(
                                compute_triangular_dh(Xl_b, Xc_b, Xl_bn, Xc_bn, cf, is_struct, kname, reg_t, horizons)
                            )
                    elif geom == "Raw":
                        Xl_b, Xc_b = sc.transform(S_sa_c[idx_dh_sa], A_sa_c[idx_dh_sa])
                        Xl_bn, Xc_bn = sc.transform(Sn_sa_c[idx_dh_sa], An_sa_c[idx_dh_sa])
                        for tag, cf in [("Land_all", cfg_lall), ("Pay100", cfg_p100)]:
                            dh_store[f"{kname}__Raw_sa__{tag}"][cfg_name].append(
                                compute_triangular_dh(Xl_b, Xc_b, Xl_bn, Xc_bn, cf, False, kname, reg_t, horizons)
                            )

                    # Astra shared-scale Student-t contrast (ab7d52d7) on Pay100_pt & Pay100_seg
                    if geom in ("Raw", "Struct", "Raw_s"):
                        ell_p, wc_p, eta_p = cfg_p100
                        K_tr_pt = kernel_block(Xl_p, Xc_p, Xl_p, Xc_p, ell_p, wc_p, is_struct, kname)
                        Xl_ob, Xc_ob = sc.transform(OB_STRETCH[0], OB_STRETCH[1])
                        for cname, st_pack in [("mature", RM_STRETCH), ("first", RF_STRETCH)]:
                            Xl_ru, Xc_ru = sc.transform(st_pack[0], st_pack[1])
                            k_tr_u = (
                                kernel_block(Xl_p, Xc_p, Xl_ru, Xc_ru, ell_p, wc_p, is_struct, kname).mean(1)
                                - kernel_block(Xl_p, Xc_p, Xl_ob, Xc_ob, ell_p, wc_p, is_struct, kname).mean(1)
                            )
                            k_uu = float(
                                kernel_block(Xl_ru, Xc_ru, Xl_ru, Xc_ru, ell_p, wc_p, is_struct, kname).mean()
                                + kernel_block(Xl_ob, Xc_ob, Xl_ob, Xc_ob, ell_p, wc_p, is_struct, kname).mean()
                                - 2.0 * kernel_block(Xl_ru, Xc_ru, Xl_ob, Xc_ob, ell_p, wc_p, is_struct, kname).mean()
                            )
                            true_c = float(st_pack[2].mean() - OB_STRETCH[2].mean())
                            for mode, ev_eta, b_val in [("etaML", eta_p, 1e-2), ("etaML_b1e4", eta_p, 1e-4), ("eta0", 0.0, 1e-2)]:
                                t_store[f"{kname}__{geom}__pt__{cname}__{mode}"][cfg_name].append(
                                    astra_student_t_contrast(K_tr_pt, y_p100, k_tr_u, k_uu, true_c, eta=ev_eta, alpha=1.0, beta=b_val)
                                )

                        if geom in ("Raw", "Struct"):
                            n_s, P_s = S_seg.shape[0], S_seg.shape[1]
                            Xl_sf, Xc_sf = sc.transform(S_seg.reshape(-1, 17), A_seg.reshape(-1, 6))
                            Xl_seg_t = Xl_sf.reshape(n_s, P_s, -1)
                            Xc_seg_t = Xc_sf.reshape(n_s, P_s, -1) if is_struct else None
                            cfg_seg = tune_reml_seg(Xl_seg_t, Xc_seg_t, y_p100, is_struct, kname)
                            cfg_store[f"{kname}__{geom}__Pay100_seg"][cfg_name].append(cfg_seg)
                            ell_s, wc_s, eta_s = cfg_seg
                            K_seg = build_seg_gram(Xl_seg_t, ell_s, kname)
                            if is_struct:
                                K_seg = (1.0 - wc_s) * K_seg + wc_s * build_seg_gram(Xc_seg_t, ell_s, kname)
                            Xl_ob_sf, Xc_ob_sf = sc.transform(OB_STRETCH[3].reshape(-1, 17), OB_STRETCH[4].reshape(-1, 6))
                            surv_store[f"{kname}__{geom}__Pay100_seg_tr"][cfg_name].append(
                                compute_survival_map(Xl_m, Xc_m, cfg_seg, is_struct, kname, reg_t)
                            )
                            for cname, st_pack in [("mature", RM_STRETCH), ("first", RF_STRETCH)]:
                                Xl_ru_sf, Xc_ru_sf = sc.transform(st_pack[3].reshape(-1, 17), st_pack[4].reshape(-1, 6))
                                k_tr_ru = build_seg_cross(Xl_seg_t, Xl_ru_sf, ell_s, kname).mean(1)
                                k_tr_ob = build_seg_cross(Xl_seg_t, Xl_ob_sf, ell_s, kname).mean(1)
                                if is_struct:
                                    k_tr_ru = (1.0 - wc_s) * k_tr_ru + wc_s * build_seg_cross(Xc_seg_t, Xc_ru_sf, ell_s, kname).mean(1)
                                    k_tr_ob = (1.0 - wc_s) * k_tr_ob + wc_s * build_seg_cross(Xc_seg_t, Xc_ob_sf, ell_s, kname).mean(1)
                                k_tr_u = k_tr_ru - k_tr_ob
                                def pool_mean_k(X1l, X1c, X2l, X2c):
                                    r1, r2 = X1l[:1500], X2l[:1500]
                                    c1 = X1c[:1500] if is_struct else None; c2 = X2c[:1500] if is_struct else None
                                    return float(kernel_block(r1, c1, r2, c2, ell_s, wc_s, is_struct, kname).mean().item())
                                k_uu = (pool_mean_k(Xl_ru_sf, Xc_ru_sf, Xl_ru_sf, Xc_ru_sf)
                                        + pool_mean_k(Xl_ob_sf, Xc_ob_sf, Xl_ob_sf, Xc_ob_sf)
                                        - 2.0 * pool_mean_k(Xl_ru_sf, Xc_ru_sf, Xl_ob_sf, Xc_ob_sf))
                                true_c = float(st_pack[5].mean() - OB_STRETCH[2].mean())
                                for mode, ev_eta in [("etaML", eta_s), ("eta0", 0.0)]:
                                    t_store[f"{kname}__{geom}__seg__{cname}__{mode}"][cfg_name].append(
                                        astra_student_t_contrast(K_seg, y_p100, k_tr_u, k_uu, true_c, eta=ev_eta, alpha=1.0, beta=1e-2)
                                    )

        # ---- PRINT TABLES (SETTING-AVERAGED OVER n=4 STUCK SETTINGS) ----
        print(f"  Held-out own_up count: med={np.median(ho_up_counts):.0f} [{min(ho_up_counts)}..{max(ho_up_counts)}] | slice time={time.perf_counter()-t_sl:.1f}s")

        # HEADLINE TABLE 1: Multi-step d_h / h AND (d_h(try) - d_h(own_back))/h + raw turns gap at h_left!
        print(f"\n  *** [{sl_name}] HEADLINE: MULTI-STEP d_h / h AT h_left={h_left:,} & GAP vs STAY (own_back) (n=4 stuck cfg) ***")
        print(f"  {'kernel__geom__target':26s} | {'ownBk':7s} {'ownUp':7s} {'rFir':7s} {'rMat':7s} {'vFall':7s} {'vClum':7s} | "
              f"{'dShare rF-Bk':12s} {'dTurns rF-Bk':12s} {'dTurns up-Bk':12s} {'dTurns f-Bk':11s} | {'ch_max (expl)':14s} {'L1/neg':11s}")
        for key in sorted(dh_store.keys()):
            cfgs = sorted(dh_store[key].keys())
            all_d = [d for c in cfgs for d in dh_store[key][c]]
            n_ex = sum(1 for d in all_d if d["exploded"][h_left] or d["ch_max"][h_left] > 10.0)
            med_ch = float(np.median([min(d["ch_max"][h_left], 1e12) if math.isfinite(d["ch_max"][h_left]) else 1e12 for d in all_d]))
            l1m = float(np.median([d["row_l1_max"] for d in all_d]))
            negm = float(np.median([d["neg_med"] for d in all_d]))
            def avg_f(rn, fld):
                cv = [np.nanmean([d["regions"][h_left][rn][fld] for d in dh_store[key][c]]) for c in cfgs]
                return float(np.nanmean(cv))
            ob, ou, rf, rm, vf, vc = [avg_f(rn, "med") for rn in ("own_back", "own_up", "run_first", "run_mature", "v_fall", "v_clumsy")]
            rob, rou, rrf, rvf = [avg_f(rn, "raw_med") for rn in ("own_back", "own_up", "run_first", "v_fall")]
            print(f"  {key:26s} | {ob:+7.3f} {ou:+7.3f} {rf:+7.3f} {rm:+7.3f} {vf:+7.3f} {vc:+7.3f} | "
                  f"{rf-ob:+12.4f} {rrf-rob:+12.1f} {rou-rob:+12.1f} {rvf-rob:+11.1f} | {med_ch:7.3g} ({n_ex}/{len(all_d)}) | {l1m:5.2f}/{negm:4.2f}")

        # Progression across h = 1, 100, 1000, h_left for Exp vs Mat32 (Raw_s & Struct_s, Land_all & Pay100)
        print(f"\n  --- [{sl_name}] Multi-step d_h/h progression (h = 1, 100, 1000, {h_left:,}) [ownBk / rFir / rF-Bk_turns] ---")
        for key in sorted(dh_store.keys()):
            if "Raw_sa" in key:
                continue
            cfgs = sorted(dh_store[key].keys())
            segs = []
            for hh in horizons:
                ob = float(np.nanmean([np.nanmean([d["regions"][hh]["own_back"]["med"] for d in dh_store[key][c]]) for c in cfgs]))
                rf = float(np.nanmean([np.nanmean([d["regions"][hh]["run_first"]["med"] for d in dh_store[key][c]]) for c in cfgs]))
                rob = float(np.nanmean([np.nanmean([d["regions"][hh]["own_back"]["raw_med"] for d in dh_store[key][c]]) for c in cfgs]))
                rrf = float(np.nanmean([np.nanmean([d["regions"][hh]["run_first"]["raw_med"] for d in dh_store[key][c]]) for c in cfgs]))
                segs.append(f"h={hh:<5d}: {ob:+.3f}/{rf:+.3f} ({rrf-rob:+.1f}t)")
            print(f"    {key:24s} | " + " | ".join(segs))

        # Table 2: REML Hyperparameters + edge hits
        print(f"\n  --- [{sl_name}] REML Hyperparameters (ell in 0.25..256, eta in 1e-4..5.0; edge hits shown) ---")
        print(f"  {'key':30s} | {'ell med [min..max]':23s} {'edge':5s} | {'wc':5s} | {'eta med [min..max]':22s} {'edge':5s}")
        for key in sorted(cfg_store.keys()):
            if key.endswith("Land_dvx") and ("_s__" in key):
                continue
            all_cf = [c for cfgs in cfg_store[key].values() for c in cfgs]
            ells = [c[0] for c in all_cf]; wcs = [c[1] for c in all_cf]; etas = [c[2] for c in all_cf]
            e_ell = sum(1 for e in ells if e in (ELL_GRID[0], ELL_GRID[-1]))
            e_eta = sum(1 for e in etas if e in (ETA_GRID[0], ETA_GRID[-1]))
            print(f"  {key:30s} | {np.median(ells):6.2f} [{min(ells):5.2f}..{max(ells):6.1f}] {e_ell:2d}/{len(all_cf):<2d} | "
                  f"{np.median(wcs):5.2f} | {np.median(etas):7.4f} [{min(etas):.0e}..{max(etas):.0e}] {e_eta:2d}/{len(all_cf):<2d}")

        # Table 3: Anchored one-fit survival S_1(x) = 1 - sum w(x) (children held)
        print(f"\n  --- [{sl_name}] ANCHORED ONE-FIT SURVIVAL S_1(x) = 1 - sum w(x) (children held, n=4 stuck cfg) ---")
        print(f"  {'kernel__geom__target':30s} | {'(i)ownBk':8s} {'(ii)ownUp':9s} {'(iii)rFir':9s} {'(iv)rMat':9s} | "
              f"{'(v)fall':8s} {'(v)clum':8s} {'(v)bkOth':8s} | {'iii-fall':8s} {'iii-clum':8s} | {'rF<0':5s} {'sdf_rF':6s} {'good':4s}")
        for key in sorted(surv_store.keys()):
            if key.endswith("Land_dvx") and ("_s__" in key):
                continue
            cfgs = sorted(surv_store[key].keys())
            agg = {rn: float(np.mean([np.mean([d[rn]["med"] for d in surv_store[key][c]]) for c in cfgs])) for rn in REGIONS}
            fneg = float(np.mean([np.mean([d["run_first"]["frac_neg"] for d in surv_store[key][c]]) for c in cfgs]))
            sdf_rf = float(np.mean([np.mean([d["run_first"]["sdf_med"] for d in surv_store[key][c]]) for c in cfgs]))
            n_good = 0
            for c in cfgs:
                mc = {rn: float(np.mean([d[rn]["med"] for d in surv_store[key][c]])) for rn in REGIONS}
                if (mc["own_back"] <= 0.25 and mc["own_up"] <= 0.25 and mc["run_first"] >= 0.50
                        and mc["run_first"] - mc["v_fall"] >= 0.20 and mc["run_first"] - mc["v_clumsy"] >= 0.20):
                    n_good += 1
            print(f"  {key:30s} | {agg['own_back']:+8.3f} {agg['own_up']:+9.3f} {agg['run_first']:+9.3f} {agg['run_mature']:+9.3f} | "
                  f"{agg['v_fall']:+8.3f} {agg['v_clumsy']:+8.3f} {agg['v_bk_oth']:+8.3f} | "
                  f"{agg['run_first']-agg['v_fall']:+8.3f} {agg['run_first']-agg['v_clumsy']:+8.3f} | {fneg:5.2f} {sdf_rf:6.3f} {n_good}/4")

        if sens_store:
            print(f"\n  --- [{sl_name}] Subsample sensitivity N=2500 vs N=6000 (Land_all) ---")
            for kn in KERNELS:
                for g in ("Raw", "Struct"):
                    k25, k60 = f"{kn}__{g}__N2500", f"{kn}__{g}__Land_all"
                    cfgs = sorted(sens_store[k25].keys())
                    parts = []
                    for rn in ("own_back", "own_up", "run_first", "run_mature", "v_fall"):
                        v25 = float(np.mean([np.mean([d[rn]["med"] for d in sens_store[k25][c]]) for c in cfgs]))
                        v60 = float(np.mean([np.mean([d[rn]["med"] for d in surv_store[k60][c]]) for c in cfgs]))
                        parts.append(f"{rn}:{v25:+.3f}->{v60:+.3f}")
                    print(f"    {kn:5s} {g:6s}: " + " | ".join(parts))

        # Table 4: Astra shared-scale Student-t contrast (ab7d52d7)
        print(f"\n  --- [{sl_name}] ASTRA SHARED-SCALE STUDENT-T CONTRAST u = mu_run - mu_own_back (n=4 stuck cfg) ---")
        print(f"  {'key':36s} | {'r':4s} {'nu':5s} | {'true_c':6s} {'mean_u':6s} {'s_post':7s} {'ell_u':7s} | {'z [min..max]':19s} | {'P(T>=z) med':11s}")
        for key in sorted(t_store.keys()):
            if ("__first__" in key) and ("b1e4" in key):
                continue
            cfgs = sorted(t_store[key].keys())
            per_c = [{k: float(np.mean([d[k] for d in t_store[key][c]])) for k in ("r", "nu", "true_c", "mean_u", "s_post", "ell_u", "z")} for c in cfgs]
            all_p = [d["p_upper"] for c in cfgs for d in t_store[key][c]]
            zs = [x["z"] for x in per_c]
            mv = lambda k: float(np.mean([x[k] for x in per_c]))
            print(f"  {key:36s} | {mv('r'):4.0f} {mv('nu'):5.0f} | {mv('true_c'):+6.2f} {mv('mean_u'):+6.2f} {mv('s_post'):7.3f} {mv('ell_u'):7.3f} | "
                  f"{np.mean(zs):+6.2f} [{np.min(zs):+5.1f},{np.max(zs):+5.1f}] | {np.median(all_p):.2e}")

    print(f"\nTotal time: {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
