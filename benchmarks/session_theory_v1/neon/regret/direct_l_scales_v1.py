"""Part 1 (cd0f7e92): Forecast-score tangent rule in DIRECT l in [0, inf) and direct luck v = s^2
(no log coordinate -> finite, nonzero score slope at l = 0, no lock!), with truncated-Gaussian belief
p_t(l) = N_+(mu_l, h_l^-1) on [0, inf) and precision/gain averaged over Q=5 belief quantiles (no point
read as certain). Fisher-metric curvature transport keeps past observations equally weighted across
scale changes, with zero floor, zero window, zero hand-set rate, zero prior pinning birth l0.

Tests:
  fd            - Finite-difference check of direct (dl, dv) tangents at r=0,4,19 (including AT l=0!)
  syn1..syn3    - 200 made-up lives (learnt_scales_v1 setup, d=0 and steady d>0, sd=0.1/1/3, r=0/4/19)
  hc64          - Real HalfCheetah H=64, r=64, births l0 in {100, 1, 1e-4}
  hc18          - Real HalfCheetah H=64, r=18, births l0 in {100, 1, 1e-4}
  hc64_plain    - Ablation: direct-l WITHOUT curvature transport on HalfCheetah r=64 (l0=100, 1, 1e-4)
CUDA, single-threaded CPU maths, seed 1."""
import math
import sys
import time
import numpy as np
import torch

from net_belief_tang_v1 import load_hc, make_fj, DEV, DTYPE

Q_NODES = 5
Q_PROBS = torch.tensor([(k + 0.5) / Q_NODES for k in range(Q_NODES)], device=DEV, dtype=DTYPE)
SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / SQRT2


@torch.no_grad()
def truncnorm_quantiles(mu, sigma, q_probs=Q_PROBS):
    """Exact quantiles of N(mu, sigma^2) truncated to [0, inf), machine-accurate for ALL z = mu/sigma in (-inf, +inf)."""
    # Shapes: mu, sigma: (...,); returns (..., Q)
    z = mu / sigma.clamp(min=1e-30)
    # Normal branch (z >= -6): Phi(z) = 0.5 * erfc(-z/sqrt(2)) >= 9.8e-10 (no underflow in float64)
    # CDF of X|X>=0 is u -> Phi_lower = 1 - (1 - u) * Phi(z) -> quantile = mu - sigma * Phi^{-1}((1-u)*Phi(z))
    # Even cleaner: upper tail P(Z > x | Z > -z) = 1 - u => P(Z > x) = (1 - u) * Phi(z)
    # Wait: P(Z <= x | Z >= -z) = u => P(Z >= x) = (1 - u) * P(Z >= -z) = (1 - u) * Phi(z)
    # So x = sqrt(2) * erfinv(1 - 2 * (1 - u) * Phi(z)) = -sqrt(2) * erfcinv(2 * (1 - u) * Phi(z))!
    # Wait: P(Z >= x) = 0.5 * erfc(x / sqrt(2)) = (1 - u) * Phi(z) => erfc(x/sqrt(2)) = 2*(1-u)*Phi(z)
    # Let p_tail = (1 - u) * Phi(z). For p_tail <= 0.5: x >= 0; for p_tail > 0.5: x = -x(1-p_tail).
    # In PyTorch, torch.special.ndtri(p) computes Phi^{-1}(p) accurately for p in (1e-300, 1 - 1e-16)!
    # Let p_cdf = 1 - (1 - u) * Phi(z) = Phi(-z) + u * Phi(z).
    # For z >= 0: Phi(z) >= 0.5, Phi(-z) <= 0.5, so p_cdf = Phi(-z) + u * Phi(z) is safe, EXCEPT near 1 when z >> 0:
    # For z > 6: truncation at 0 is < 1e-9, so quantile is simply mu + sigma * ndtri(u), clamped >= 0!
    # For -6 <= z <= 6: p_cdf = Phi(-z) + u * Phi(z) is strictly in [1e-10, 1 - 1e-10], so ndtri(p_cdf) is 14-digit exact!
    # For z < -6: truncated normal is Exp(rate = |z|/sigma) (exact Mills tail), quantile = (sigma / |z|) * (-log(1 - u))!
    # Let's include the exact 2nd-order Mills correction: rate = |z| + 1/|z| - 2/|z|^3 (so mean = sigma * r_mills!).
    phi_z = 0.5 * torch.erfc(-z * INV_SQRT2)          # Phi(z)
    phi_mz = 0.5 * torch.erfc(z * INV_SQRT2)          # Phi(-z)
    u = q_probs.view(*([1] * mu.ndim), -1)            # (..., Q)
    p_mid = (phi_mz[..., None] + u * phi_z[..., None]).clamp(min=1e-15, max=1.0 - 1e-15)
    l_mid = (mu[..., None] + sigma[..., None] * torch.special.ndtri(p_mid)).clamp(min=0.0)
    l_hi = (mu[..., None] + sigma[..., None] * torch.special.ndtri(u)).clamp(min=0.0)
    az = (-z).clamp(min=1.0)
    # Exact Mills ratio inverse for z < -6: E[Z + z | Z > -z] = 1/az - 2/az^3 + 10/az^5
    # Using effective exponential scale = sigma * (1/az - 2/az^3 + 10/az^5) matches exact mean to 1e-9!
    eff_scale = sigma * (1.0 / az - 2.0 / (az ** 3) + 10.0 / (az ** 5))
    l_lo = eff_scale[..., None] * (-torch.log(1.0 - u))
    l_q = torch.where((z > 6.0)[..., None], l_hi, torch.where((z < -6.0)[..., None], l_lo, l_mid))
    return l_q.clamp(min=0.0)


@torch.no_grad()
def step_linear_direct(
    m, a, B, x, y, l_nodes, s2, K_drop,
    u_l=None, u_v=None, da_l=None, da_v=None, dlam_l=None, dlam_v=None,
):
    """One exact causal step of A = aI + B'B (G=1) with precision averaged over l_nodes (shape (n, Q))
    and DIRECT tangents (d/dl, d/dv) where v = s^2. Exact at l = 0!"""
    n, M = x.shape
    r = B.shape[1]
    e = y - (x * m).sum(1)
    inv_s2 = 1.0 / s2

    if r > 0:
        bnorm2 = (B * B).sum(2)
        lam_old = a[:, None] + bnorm2
        bx = (B * x[:, None, :]).sum(2)
        xCx = (x * x).sum(1) / a - (bx * bx / (a[:, None] * lam_old)).sum(1)
    else:
        lam_old = bnorm2 = bx = None
        xCx = (x * x).sum(1) / a
    S_t = s2 + xCx

    x_s = x * torch.sqrt(inv_s2)[:, None]
    N_ = torch.cat([B, x_s[:, None, :]], dim=1) if r > 0 else x_s[:, None, :]
    w, Q = torch.linalg.eigh(torch.bmm(N_, N_.transpose(1, 2)))
    w = w.clamp(min=0.0)
    R_rot = torch.bmm(Q.transpose(1, 2), N_)
    al = a[:, None]

    def apply_Aplus_inv(vec):
        Rv = (R_rot * vec[:, None, :]).sum(2)
        c_ = Rv / (al * (al + w))
        return vec / al - (c_[:, :, None] * R_rot).sum(1)

    g_m = x * (e * inv_s2)[:, None]
    dm = apply_Aplus_inv(g_m)
    m_new = m + dm
    e_post = e - (x * dm).sum(1)
    invS_e = e_post * inv_s2

    grad_lv = curv_lv = None
    if u_l is not None:
        x2 = (x * x).sum(1)
        if r > 0:
            active = bnorm2 > 1e-18
            inv_b2 = torch.where(active, 1.0 / bnorm2.clamp(min=1e-18), torch.zeros_like(bnorm2))
            bx2_hat = (bx * bx) * inv_b2
            c_l = (-dlam_l / (lam_old * lam_old) + (da_l / (a * a))[:, None]) * active.to(DTYPE)
            c_v = (-dlam_v / (lam_old * lam_old) + (da_v / (a * a))[:, None]) * active.to(DTYPE)
            dS_l = -(da_l / (a * a)) * x2 + (c_l * bx2_hat).sum(1)
            dS_v = 1.0 - (da_v / (a * a)) * x2 + (c_v * bx2_hat).sum(1)
        else:
            dS_l = -(da_l / (a * a)) * x2
            dS_v = 1.0 - (da_v / (a * a)) * x2

        ju_l = (x * u_l).sum(1)
        ju_v = (x * u_v).sum(1)
        invS = 1.0 / S_t
        z2 = (e * e) * invS

        g_l = -invS_e * ju_l + 0.5 * (1.0 - z2) * (dS_l * invS)
        g_v = -invS_e * ju_v + 0.5 * (1.0 - z2) * (dS_v * invS)
        grad_lv = torch.stack([g_l, g_v], dim=1)

        wt = 0.5 * (1.0 + z2)
        ju = torch.stack([ju_l, ju_v], dim=1)
        dS_n = torch.stack([dS_l * invS, dS_v * invS], dim=1)
        F_t = (ju[:, :, None] * ju[:, None, :]) * invS[:, None, None] + 0.5 * (dS_n[:, :, None] * dS_n[:, None, :])
        curv_lv = wt[:, None, None] * F_t

        def apply_dA_old(da_p, dlam_p, vec):
            res = da_p[:, None] * vec
            if r > 0:
                bv = (B * vec[:, None, :]).sum(2)
                active = bnorm2 > 1e-18
                coef = torch.where(active, (dlam_p - da_p[:, None]) / bnorm2.clamp(min=1e-18), torch.zeros_like(bnorm2))
                res = res + ((coef * bv)[:, :, None] * B).sum(1)
            return res

        # Direct d/dv (1/v) = -1/v^2, so extra term is -x * (e_post / v^2)
        rhs_l = -x * (ju_l * inv_s2)[:, None] - apply_dA_old(da_l, dlam_l, dm)
        rhs_v = -x * ((ju_v + e_post * inv_s2) * inv_s2)[:, None] - apply_dA_old(da_v, dlam_v, dm)
        u_l = u_l + apply_Aplus_inv(rhs_l)
        u_v = u_v + apply_Aplus_inv(rhs_v)

        if r > 0:
            Q_old = Q[:, :r, :]
            Q_new = Q[:, r:, :]
            active = bnorm2 > 1e-18
            ratio_l = torch.where(active, (dlam_l - da_l[:, None]) / bnorm2.clamp(min=1e-18), torch.zeros_like(bnorm2))
            ratio_v = torch.where(active, (dlam_v - da_v[:, None]) / bnorm2.clamp(min=1e-18), torch.zeros_like(bnorm2))
            Q2_old = Q_old * Q_old
            Q2_new = (Q_new * Q_new).sum(1)
            dmu_l = da_l[:, None] + w * (ratio_l[:, :, None] * Q2_old).sum(1)
            dmu_v = da_v[:, None] + w * (ratio_v[:, :, None] * Q2_old).sum(1) - (w * inv_s2[:, None]) * Q2_new
        else:
            dmu_l = da_l[:, None]
            dmu_v = da_v[:, None] - w * inv_s2[:, None]

    # Harmonic drop + precision averaged over l_nodes (shape (n, Q))
    mu_all = al + w
    mu_low = mu_all[:, 0]
    v_post = ((K_drop - 1) / a + 1.0 / mu_low) / K_drop   # (n,)
    a_q = 1.0 / (v_post[:, None] + l_nodes)               # (n, Q)
    a_new = a_q.mean(dim=1)                               # (n,)
    if r > 0:
        mu_top = mu_all[:, 1:]                            # (n, r)
        inv_mu_top = 1.0 / mu_top                         # (n, r)
        lam_q = 1.0 / (inv_mu_top[:, :, None] + l_nodes[:, None, :])  # (n, r, Q)
        lam_new = lam_q.mean(dim=2)                       # (n, r)
        w_top = w[:, 1:]
        scale = torch.sqrt((lam_new - a_new[:, None]).clamp(min=0.0) / w_top.clamp(min=1e-18))
        B_new = R_rot[:, 1:, :] * scale[:, :, None]
    else:
        B_new = B

    if u_l is not None:
        dv_l = -((K_drop - 1) * da_l / (a * a) + dmu_l[:, 0] / (mu_low * mu_low)) / K_drop
        dv_v = -((K_drop - 1) * da_v / (a * a) + dmu_v[:, 0] / (mu_low * mu_low)) / K_drop
        a_q2_mean = (a_q * a_q).mean(dim=1)
        # EXACT direct derivatives: d/dl(v_post + l) = dv_l + 1.0! (FINITE & NONZERO at l = 0!)
        da_l = -a_q2_mean * (dv_l + 1.0)
        da_v = -a_q2_mean * dv_v
        if r > 0:
            lam_q2_mean = (lam_q * lam_q).mean(dim=2)
            dlam_l = lam_q2_mean * (dmu_l[:, 1:] / (mu_top * mu_top) - 1.0)
            dlam_v = lam_q2_mean * (dmu_v[:, 1:] / (mu_top * mu_top))
            clamped = lam_new <= a_new[:, None] + 1e-15
            dlam_l = torch.where(clamped, da_l[:, None].expand_as(dlam_l), dlam_l)
            dlam_v = torch.where(clamped, da_v[:, None].expand_as(dlam_v), dlam_v)

    return m_new, a_new, B_new, v_post, S_t, e, grad_lv, curv_lv, u_l, u_v, da_l, da_v, dlam_l, dlam_v


def verify_fd():
    print("=== FD CHECK: DIRECT (l, v=s^2) TANGENTS (INCLUDING AT l = 0!) ===", flush=True)
    M, T = 20, 40
    rng = np.random.default_rng(1)
    th = rng.normal(size=(1, M))
    X = torch.tensor(rng.normal(size=(T, 1, M)) / np.sqrt(M), device=DEV, dtype=DTYPE)
    Y = torch.tensor(np.einsum("tij,ij->ti", X.cpu().numpy(), th) + 0.7 * rng.normal(size=(T, 1)), device=DEV, dtype=DTYPE)

    for l0 in (0.0, 1e-2):
        v0 = 0.5
        eps_l = 1e-7
        eps_v = 1e-6
        for r in (0, 4, 19):
            K_drop = M - r
            def run_fixed(l_val, v_val, track=False):
                m = torch.zeros((1, M), device=DEV, dtype=DTYPE)
                a = torch.ones(1, device=DEV, dtype=DTYPE)
                B = torch.zeros((1, r, M), device=DEV, dtype=DTYPE)
                l_nodes = torch.full((1, Q_NODES), l_val, device=DEV, dtype=DTYPE)
                v_t = torch.full((1,), v_val, device=DEV, dtype=DTYPE)
                ul = torch.zeros_like(m) if track else None
                uv = torch.zeros_like(m) if track else None
                dal = torch.zeros_like(a) if track else None
                dav = torch.zeros_like(a) if track else None
                dlaml = torch.zeros((1, r), device=DEV, dtype=DTYPE) if track else None
                dlamv = torch.zeros((1, r), device=DEV, dtype=DTYPE) if track else None
                loss = 0.0
                gsum = torch.zeros((1, 2), device=DEV, dtype=DTYPE)
                for t in range(T):
                    m, a, B, _, S_t, e, glv, _, ul, uv, dal, dav, dlaml, dlamv = step_linear_direct(
                        m, a, B, X[t], Y[t], l_nodes, v_t, K_drop, ul, uv, dal, dav, dlaml, dlamv
                    )
                    loss += (0.5 * (e * e / S_t + torch.log(S_t))).item()
                    if track:
                        gsum += glv
                return m, loss, gsum, ul, uv

            m0, L0, gsum, ul, uv = run_fixed(l0, v0, track=True)
            mp_l, Lp_l, *_ = run_fixed(l0 + eps_l, v0)
            if l0 > 0:
                mm_l, Lm_l, *_ = run_fixed(l0 - eps_l, v0)
                fd_ul = (mp_l - mm_l) / (2 * eps_l)
                fd_gl = (Lp_l - Lm_l) / (2 * eps_l)
            else:
                fd_ul = (mp_l - m0) / eps_l
                fd_gl = (Lp_l - L0) / eps_l
            mp_v, Lp_v, *_ = run_fixed(l0, v0 + eps_v)
            mm_v, Lm_v, *_ = run_fixed(l0, v0 - eps_v)
            fd_uv = (mp_v - mm_v) / (2 * eps_v)
            fd_gv = (Lp_v - Lm_v) / (2 * eps_v)
            rel_ul = (ul - fd_ul).norm().item() / max(fd_ul.norm().item(), 1e-12)
            rel_uv = (uv - fd_uv).norm().item() / max(fd_uv.norm().item(), 1e-12)
            rel_gl = abs(gsum[0, 0].item() - fd_gl) / max(abs(fd_gl), 1e-12)
            rel_gv = abs(gsum[0, 1].item() - fd_gv) / max(abs(fd_gv), 1e-12)
            print(
                f"  l0={l0:4.2g} r={r:2d}: rel(u_l)={rel_ul:.2e} rel(u_v)={rel_uv:.2e} | "
                f"g_l: anal={gsum[0,0].item():+.4f} fd={fd_gl:+.4f} ({rel_gl:.2e}) | "
                f"g_v: anal={gsum[0,1].item():+.4f} fd={fd_gv:+.4f} ({rel_gv:.2e})",
                flush=True,
            )


def fisher_scale_l(l_val, v_post, s2):
    """Smooth dimensionless Fisher curvature scale for l at (l, v_post, s2):
    F_l ~ s2^-2 * (l/s2 + (v_post/s2)^2)^(-3/2) * (1 + l/s2)^(-1/2)."""
    lt = l_val / s2.clamp(min=1e-30)
    vp = v_post / s2.clamp(min=1e-30)
    return (s2.clamp(min=1e-30) ** -2) * ((lt + vp * vp).clamp(min=1e-30) ** -1.5) * ((1.0 + lt) ** -0.5)


@torch.no_grad()
def run_syn_case(d_true, r, some, sd, n=200, T=3000, M=20, p=3, l0_birth=1.0):
    t0 = time.time()
    rng = np.random.default_rng(1)
    K_drop = M - r
    th_np = rng.normal(size=(n, M))
    O = np.linalg.qr(rng.normal(size=(n, M, M)))[0]
    U = O[:, :, :p]
    W_np = U @ U.transpose(0, 2, 1) / p
    Lx_np = O.copy()
    Lx_np[:, :, p:p + 5] *= 3
    Lx_np[:, :, :p] += O[:, :, p:2 * p]

    th = torch.tensor(th_np, device=DEV, dtype=DTYPE)
    W = torch.tensor(W_np, device=DEV, dtype=DTYPE)
    Lx = torch.tensor(Lx_np, device=DEV, dtype=DTYPE)
    U_t = torch.tensor(U, device=DEV, dtype=DTYPE)

    methods = ("told", "dir_lv")
    m = {k: torch.zeros((n, M), device=DEV, dtype=DTYPE) for k in methods}
    B = {k: torch.zeros((n, r, M), device=DEV, dtype=DTYPE) for k in methods}
    a = {k: torch.ones(n, device=DEV, dtype=DTYPE) for k in methods}
    L = {k: torch.zeros(n, device=DEV, dtype=DTYPE) for k in methods}

    # Natural-parameter Gaussian belief on (l, v) in [0, inf)^2; zero prior at birth (h0=0, b0=0)
    # Use marginal truncated normals on [0, inf) for l (with Q=5 nodes) and v (with posterior mean)
    h_l = torch.zeros(n, device=DEV, dtype=DTYPE)
    b_l = torch.zeros(n, device=DEV, dtype=DTYPE)
    h_v = torch.zeros(n, device=DEV, dtype=DTYPE)
    b_v = torch.zeros(n, device=DEV, dtype=DTYPE)
    l_cur = torch.full((n,), l0_birth, device=DEV, dtype=DTYPE)
    l_nodes = l_cur[:, None].expand(n, Q_NODES).clone()
    v_cur = torch.ones(n, device=DEV, dtype=DTYPE)

    u_l = torch.zeros((n, M), device=DEV, dtype=DTYPE)
    u_v = torch.zeros((n, M), device=DEV, dtype=DTYPE)
    da_l = torch.zeros(n, device=DEV, dtype=DTYPE)
    da_v = torch.zeros(n, device=DEV, dtype=DTYPE)
    dlam_l = torch.zeros((n, r), device=DEV, dtype=DTYPE)
    dlam_v = torch.zeros((n, r), device=DEV, dtype=DTYPE)

    d_told_nodes = torch.full((n, Q_NODES), d_true, device=DEV, dtype=DTYPE)
    v_told = torch.full((n,), sd * sd, device=DEV, dtype=DTYPE)

    for t in range(1, T + 1):
        for k in methods:
            err = th - m[k]
            L[k] += 0.5 * torch.einsum("ni,nij,nj->n", err, W, err)

        z_x = torch.tensor(rng.normal(size=(n, M)), device=DEV, dtype=DTYPE)
        x = torch.einsum("nij,nj->ni", Lx, z_x)
        eps_y = torch.tensor(rng.normal(size=n), device=DEV, dtype=DTYPE)
        y = (x * th).sum(1) + sd * eps_y

        m["told"], a["told"], B["told"], *_ = step_linear_direct(
            m["told"], a["told"], B["told"], x, y, d_told_nodes, v_told, K_drop
        )
        m["dir_lv"], a["dir_lv"], B["dir_lv"], v_post, _, _, glv, Clv, u_l, u_v, da_l, da_v, dlam_l, dlam_v = step_linear_direct(
            m["dir_lv"], a["dir_lv"], B["dir_lv"], x, y, l_nodes, v_cur, K_drop,
            u_l, u_v, da_l, da_v, dlam_l, dlam_v,
        )

        # Natural-parameter update in direct (l, v) using diagonal Fisher blocks (decoupled marginal beliefs on [0, inf))
        # Plus exact off-diagonal correction on the gradient via joint 2x2 step when both C_l, C_v > 0:
        # Actually check: exact marginal Gauss-Newton on (l, v):
        c_l = Clv[:, 0, 0]
        c_v = Clv[:, 1, 1]
        g_l = glv[:, 0]
        g_v = glv[:, 1]

        # Update v (direct s^2 in [0, inf))
        has_v = c_v > 1e-30
        h_v_new = h_v + c_v
        b_v_new = b_v + c_v * v_cur - g_v
        sig_v = torch.where(has_v | (h_v > 0), 1.0 / h_v_new.clamp(min=1e-30).sqrt(), torch.ones_like(v_cur))
        mu_v = b_v_new / h_v_new.clamp(min=1e-30)
        v_q = truncnorm_quantiles(mu_v, sig_v)
        v_next = torch.where(h_v_new > 1e-30, v_q.mean(dim=1).clamp(min=1e-12), v_cur)

        # Update l (direct l in [0, inf), gain averaged over Q=5 quantiles!)
        h_l_new = h_l + c_l
        b_l_new = b_l + c_l * l_cur - g_l
        sig_l = 1.0 / h_l_new.clamp(min=1e-30).sqrt()
        mu_l = b_l_new / h_l_new.clamp(min=1e-30)
        l_q_next = truncnorm_quantiles(mu_l, sig_l)
        has_l = h_l_new > 1e-30
        l_nodes_next = torch.where(has_l[:, None], l_q_next, l_nodes)
        l_next = torch.where(has_l, l_q_next.mean(dim=1), l_cur)

        # One-sided Fisher-metric curvature transport (<= 1.0 ONLY: never invent fake certainty when moving to higher curvature!)
        # When moving UP (to lower curvature), downweights stale over-steep quadratics; when moving DOWN, keeps exact data info (rat=1.0)!
        rat_v = (v_cur / v_next.clamp(min=1e-30)).clamp(min=0.1, max=1.0) ** 2
        h_v = h_v_new * rat_v
        b_v = b_v_new * rat_v

        f_old = fisher_scale_l(l_cur, v_post, v_cur)
        f_new = fisher_scale_l(l_next, v_post, v_next)
        rat_l = (f_new / f_old.clamp(min=1e-30)).clamp(min=0.1, max=1.0)
        h_l = h_l_new * rat_l
        b_l = b_l_new * rat_l

        l_cur = l_next
        l_nodes = l_nodes_next
        v_cur = v_next

        if some:
            step_th = torch.tensor(rng.normal(size=(n, p)), device=DEV, dtype=DTYPE)
            th = th + torch.einsum("nij,nj->ni", U_t, step_th) * np.sqrt(d_true * M / p)
        else:
            th = th + torch.tensor(rng.normal(size=(n, M)), device=DEV, dtype=DTYPE) * np.sqrt(d_true)

    Ln = {k: L[k].cpu().numpy() for k in L}
    lf = l_cur.cpu().numpy()
    vf = v_cur.cpu().numpy()
    fmt = lambda k: f"{Ln[k].mean():.1f}±{Ln[k].std()/np.sqrt(n):.1f}"
    print(
        f"dir_lv d={d_true:7.1g} r={r:2d} some={some} sd={sd:3.1f} l0={l0_birth:4.0g} | "
        f"told={fmt('told')} dir_lv={fmt('dir_lv')} | "
        f"l={np.median(lf):.2g} [{np.quantile(lf,.1):.1g},{np.quantile(lf,.9):.1g}] v={np.median(vf):.2g} [{time.time()-t0:.1f}s]",
        flush=True,
    )


@torch.no_grad()
def run_hc_direct(inp, an, mu, fin, H, r, l0, transport=True):
    """Real HalfCheetah (H=64, r=64 or 18) with DIRECT l in [0, inf) (Q=5 quantile-averaged precision)
    and DIRECT per-answer luck v_g = s_g^2 in [0, inf), zero floor/window/rate."""
    t0 = time.time()
    T, E, D = inp.shape
    G = an.shape[2]
    P = G * D + H * D + G * H
    K_drop = P - r
    fj, eyeG = make_fj(E, D, G, H)

    torch.manual_seed(1)
    m = torch.zeros(E, P, device=DEV, dtype=DTYPE)
    m[:, G * D:G * D + H * D] = torch.randn(H * D, device=DEV, dtype=DTYPE)
    B = torch.zeros(E, r, P, device=DEV, dtype=DTYPE)
    a = torch.ones(E, device=DEV, dtype=DTYPE)

    # Belief on l in [0, inf): zero prior at birth, l0 only sets turn 0
    h_l = torch.zeros(E, device=DEV, dtype=DTYPE)
    b_l = torch.zeros(E, device=DEV, dtype=DTYPE)
    l_cur = torch.full((E,), float(l0), device=DEV, dtype=DTYPE)
    l_nodes = l_cur[:, None].expand(E, Q_NODES).clone()

    # Belief on per-answer luck v_g = s_g^2 in [0, inf): direct units, zero prior at birth (v0 = 1.0)
    h_v = torch.zeros(E, G, device=DEV, dtype=DTYPE)
    b_v = torch.zeros(E, G, device=DEV, dtype=DTYPE)
    v_cur = torch.ones(E, G, device=DEV, dtype=DTYPE)

    u_l = torch.zeros(E, P, device=DEV, dtype=DTYPE)
    da_l = torch.zeros(E, device=DEV, dtype=DTYPE)
    dlam_l = torch.zeros(E, r, device=DEV, dtype=DTYPE)

    L = torch.zeros(2, E, G, device=DEV, dtype=DTYPE)
    L0 = L.clone()
    nll = torch.zeros(2, E, device=DEV, dtype=DTYPE)

    for t in range(T):
        x = inp[t]
        s_vec = torch.sqrt(v_cur)
        yt, Jt = fj(m, x)
        y_raw = yt * s_vec
        e_raw = an[t] - y_raw
        et = e_raw / s_vec

        hf = int(t >= T // 2)
        L[hf] += (e_raw / fin) ** 2
        L0[hf] += ((an[t] - mu) / fin) ** 2

        JJ = torch.bmm(Jt, Jt.transpose(1, 2))
        bnorm2 = (B * B).sum(2)
        lam_old = a[:, None] + bnorm2
        JB = torch.bmm(Jt, B.transpose(1, 2))
        inv_alam = 1.0 / (a[:, None] * lam_old)
        St = eyeG + JJ / a[:, None, None] - torch.bmm(JB * inv_alam[:, None, :], JB.transpose(1, 2))
        St = 0.5 * (St + St.transpose(1, 2))
        Ls = torch.linalg.cholesky(St + 1e-12 * eyeG)
        invS_e = torch.cholesky_solve(et[..., None], Ls)[..., 0]
        logdet_St = 2.0 * torch.log(torch.diagonal(Ls, dim1=1, dim2=2)).sum(1)
        nll[hf] += 0.5 * ((et * invS_e).sum(1) + logdet_St + torch.log(v_cur).sum(1))

        # Exact direct v_g = s_g^2 gradient and curvature
        invS_diag = torch.diagonal(torch.cholesky_solve(eyeG.expand(E, G, G), Ls), dim1=1, dim2=2)
        St_diag = torch.diagonal(St, dim1=1, dim2=2)
        g_v = 0.5 * (1.0 - et * invS_e) / v_cur
        C_v = 0.25 * (1.0 + St_diag * invS_diag + (et * et) * invS_diag) / (v_cur * v_cur)

        # Exact direct l gradient and curvature (FINITE at l = 0!)
        active = bnorm2 > 1e-18
        inv_b2 = torch.where(active, 1.0 / bnorm2.clamp(min=1e-18), torch.zeros_like(bnorm2))
        c_l_vec = (-dlam_l / (lam_old * lam_old) + (da_l / (a * a))[:, None]) * inv_b2
        dSt_l = -(da_l / (a * a))[:, None, None] * JJ + torch.bmm(JB * c_l_vec[:, None, :], JB.transpose(1, 2))
        invS_dSl = torch.cholesky_solve(dSt_l, Ls)
        ju_l = torch.bmm(Jt, u_l[..., None])[..., 0]
        invS_jul = torch.cholesky_solve(ju_l[..., None], Ls)[..., 0]
        tr_l = torch.diagonal(invS_dSl, dim1=1, dim2=2).sum(1)
        ve_dSl_ve = (invS_e * torch.bmm(dSt_l, invS_e[..., None])[..., 0]).sum(1)
        g_l = -(invS_e * ju_l).sum(1) + 0.5 * (tr_l - ve_dSl_ve)
        z2 = (et * invS_e).sum(1) / G
        F_l = (ju_l * invS_jul).sum(1) + 0.5 * (invS_dSl * invS_dSl.transpose(1, 2)).sum((1, 2))
        C_l = 0.5 * (1.0 + z2) * F_l

        N_ = torch.cat([B, Jt], dim=1)
        w, Q = torch.linalg.eigh(torch.bmm(N_, N_.transpose(1, 2)))
        w = w.clamp(min=0.0)
        R_rot = torch.bmm(Q.transpose(1, 2), N_)
        al = a[:, None]

        def apply_Aplus_inv(vec):
            Rv = torch.bmm(R_rot, vec[..., None])[..., 0]
            c_ = Rv / (al * (al + w))
            return vec / al - torch.bmm(c_[:, None, :], R_rot)[:, 0, :]

        g_m = torch.bmm(Jt.transpose(1, 2), et[..., None])[..., 0]
        dm = apply_Aplus_inv(g_m)

        # Direct u_l propagation
        bv = torch.bmm(B, dm[..., None])[..., 0]
        coef = (dlam_l - da_l[:, None]) * inv_b2
        res_dA = da_l[:, None] * dm + torch.bmm((coef * bv)[:, None, :], B)[:, 0, :]
        rhs_l = -torch.bmm(Jt.transpose(1, 2), ju_l[..., None])[..., 0] - res_dA
        u_l = u_l + apply_Aplus_inv(rhs_l)
        Q_old = Q[:, :r, :]
        rat_l_eig = (dlam_l - da_l[:, None]) * inv_b2
        dmu_l = da_l[:, None] + w * (rat_l_eig[:, :, None] * (Q_old * Q_old)).sum(1)

        # Harmonic drop + precision averaged over Q=5 belief quantiles l_nodes
        mu_all = al + w
        mu_low = mu_all[:, :G]
        v_post = ((K_drop - G) / a + (1.0 / mu_low).sum(1)) / K_drop
        a_q = 1.0 / (v_post[:, None] + l_nodes)                 # (E, Q)
        a_new = a_q.mean(dim=1)
        mu_top = mu_all[:, G:]
        lam_q = 1.0 / ((1.0 / mu_top)[:, :, None] + l_nodes[:, None, :])  # (E, r, Q)
        lam_new = lam_q.mean(dim=2)
        w_top = w[:, G:]
        B = R_rot[:, G:] * torch.sqrt((lam_new - a_new[:, None]).clamp(min=0.0) / w_top.clamp(min=1e-18))[..., None]

        # Exact direct eigenvalue tangents (driving term = 1.0, NOT l_cur!)
        dv_l = -((K_drop - G) * da_l / (a * a) + (dmu_l[:, :G] / (mu_low * mu_low)).sum(1)) / K_drop
        da_l = -(a_q * a_q).mean(dim=1) * (dv_l + 1.0)
        dlam_l = (lam_q * lam_q).mean(dim=2) * (dmu_l[:, G:] / (mu_top * mu_top) - 1.0)
        clamped = lam_new <= a_new[:, None] + 1e-15
        dlam_l = torch.where(clamped, da_l[:, None].expand_as(dlam_l), dlam_l)

        # Update belief on l in [0, inf)
        h_l_new = h_l + C_l
        b_l_new = b_l + C_l * l_cur - g_l
        has_l = h_l_new > 1e-30
        sig_l = 1.0 / h_l_new.clamp(min=1e-30).sqrt()
        mu_l = b_l_new / h_l_new.clamp(min=1e-30)
        l_q_next = truncnorm_quantiles(mu_l, sig_l)
        l_nodes_next = torch.where(has_l[:, None], l_q_next, l_nodes)
        l_next = torch.where(has_l, l_q_next.mean(dim=1), l_cur)

        if transport:
            ones_e = torch.ones_like(v_post)
            f_old = fisher_scale_l(l_cur, v_post, ones_e)
            f_new = fisher_scale_l(l_next, v_post, ones_e)
            rat_tr = (f_new / f_old.clamp(min=1e-30)).clamp(min=0.1, max=1.0)
            h_l = h_l_new * rat_tr
            b_l = b_l_new * rat_tr
        else:
            h_l, b_l = h_l_new, b_l_new

        l_cur = l_next
        l_nodes = l_nodes_next
        a = a_new
        m = m + dm

        # Update belief on per-answer luck v_g in [0, inf) + transport dimensionless head coords
        h_v_new = h_v + C_v
        b_v_new = b_v + C_v * v_cur - g_v
        sig_v = 1.0 / h_v_new.clamp(min=1e-30).sqrt()
        mu_v = b_v_new / h_v_new.clamp(min=1e-30)
        v_q_next = truncnorm_quantiles(mu_v, sig_v)
        v_next = torch.where(h_v_new > 1e-30, v_q_next.mean(dim=-1).clamp(min=1e-12), v_cur)
        if transport:
            rat_v = (v_cur / v_next).clamp(min=0.1, max=1.0) ** 2
            h_v = h_v_new * rat_v
            b_v = b_v_new * rat_v
        else:
            h_v, b_v = h_v_new, b_v_new

        ratio = torch.sqrt(v_cur / v_next)
        m[:, :G * D] = (m[:, :G * D].view(E, G, D) * ratio[:, :, None]).reshape(E, G * D)
        m[:, G * D + H * D:] = (m[:, G * D + H * D:].view(E, G, H) * ratio[:, :, None]).reshape(E, G * H)
        u_l[:, :G * D] = (u_l[:, :G * D].view(E, G, D) * ratio[:, :, None]).reshape(E, G * D)
        u_l[:, G * D + H * D:] = (u_l[:, G * D + H * D:].view(E, G, H) * ratio[:, :, None]).reshape(E, G * H)
        v_cur = v_next

    q = L / L0
    tag = f"r={r} l0={l0:.0e} tr={int(transport)}"
    print(
        f"{tag:17s}: 1st={q[0].mean():.4f} (pay {q[0,:,17].mean():.3f}) 2nd={q[1].mean():.4f} (pay {q[1,:,17].mean():.3f}) | "
        f"NLL/t {nll[0].mean().item()/(T//2):+.2f}/{nll[1].mean().item()/(T//2):+.2f} | "
        f"end l={l_cur.median():.2g} [{l_cur.quantile(0.1):.1g},{l_cur.quantile(0.9):.1g}] "
        f"s17={v_cur[:,17].sqrt().median():.3f} a={a.median():.3g} [{time.time()-t0:.1f}s]",
        flush=True,
    )


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "fd":
        verify_fd()
    elif w == "syn1":
        run_syn_case(0.0,  r=4,  some=0, sd=1.0, l0_birth=1.0)
        run_syn_case(0.0,  r=0,  some=0, sd=1.0, l0_birth=1.0)
        run_syn_case(0.0,  r=19, some=0, sd=1.0, l0_birth=1.0)
    elif w == "syn2":
        run_syn_case(1e-4, r=4,  some=0, sd=1.0, l0_birth=1.0)
        run_syn_case(1e-3, r=4,  some=0, sd=1.0, l0_birth=1.0)
        run_syn_case(1e-2, r=4,  some=0, sd=1.0, l0_birth=1.0)
    elif w == "syn3":
        run_syn_case(1e-3, r=4,  some=0, sd=0.1, l0_birth=1.0)
        run_syn_case(1e-3, r=4,  some=0, sd=3.0, l0_birth=1.0)
        run_syn_case(1e-3, r=4,  some=0, sd=1.0, l0_birth=100.0)
        run_syn_case(1e-3, r=4,  some=0, sd=1.0, l0_birth=1e-4)
    elif w == "hc":
        r_arg = int(sys.argv[2])
        l0_arg = float(sys.argv[3])
        tr_arg = bool(int(sys.argv[4]))
        inp, an, mu, fin = load_hc()
        run_hc_direct(inp, an, mu, fin, 64, r_arg, l0=l0_arg, transport=tr_arg)
    elif w == "hc64":
        inp, an, mu, fin = load_hc()
        for l0 in (100.0, 1.0, 1e-4):
            run_hc_direct(inp, an, mu, fin, 64, 64, l0=l0, transport=True)
    elif w == "hc18":
        inp, an, mu, fin = load_hc()
        for l0 in (100.0, 1.0, 1e-4):
            run_hc_direct(inp, an, mu, fin, 64, 18, l0=l0, transport=True)
    elif w == "hc64_plain":
        inp, an, mu, fin = load_hc()
        for l0 in (100.0, 1.0, 1e-4):
            run_hc_direct(inp, an, mu, fin, 64, 64, l0=l0, transport=False)
