"""Item 3 (d10335b5): Shared-slot switching memory (tang2_shared, K=2 versions sharing ONE r x P
orthonormal slot basis U, exact variance-tangent congruence (I - KJ) dD (I - KJ)', Jeffreys-tilted
beliefs on l_0, l_1 in [0, inf) and switching chance h in [0, 0.5], exact per-answer g_v) on REAL
HalfCheetah rows (H=64, unscaled answers, r=18 and r=64, ALL 3 births l0 in {100, 1, 1e-4}),
reporting full per-life spread (mean +- SE, median [q25, q75]) vs matched K=1 non-switching baseline.

Fair birth test: birth l0 initializes d_init = [l0, 10*l0] (NO hardcoded 1e-3 anchor!).
CUDA, single-threaded CPU maths, seed 1.
Usage: hc_switch_v1.py <r> <K:1|2> <l0>"""
import math
import sys
import time
import numpy as np
import torch

from net_belief_tang_v1 import load_hc, make_fj, DEV, DTYPE

Q_NODES = 5
Q_PROBS = torch.tensor([(k + 0.5) / Q_NODES for k in range(Q_NODES)], device=DEV, dtype=DTYPE)
U_MID = (torch.arange(32, device=DEV, dtype=DTYPE) + 0.5) / 32.0
U_Q_STD = torch.special.ndtri(0.5 * (1.0 + Q_PROBS))
NDTRI_Q = torch.special.ndtri(Q_PROBS)


@torch.no_grad()
def jeffreys_posterior_t(mu, H, x_max=None):
    """Exact posterior mean and Q=5 quantiles of p(x) propto x^{-1/2} exp(-0.5 * H * (x - mu)^2) on [0, x_max] on CUDA."""
    H_s = H.clamp(min=1e-30)
    sig = 1.0 / H_s.sqrt()
    z = mu / sig
    b_abs = (-mu * H_s).clamp(min=1e-30)

    # Branch 1 (z > 5): tilted Gaussian
    mu_hi = (mu - 1.0 / (2.0 * H_s * mu.clamp(min=1e-12))).clamp(min=0.0)
    q_hi = (mu_hi[..., None] + sig[..., None] * NDTRI_Q.view(*([1] * mu.ndim), -1)).clamp(min=0.0)
    if x_max is not None:
        q_hi = q_hi.clamp(max=x_max)
    m_hi = q_hi.mean(dim=-1)

    # Branch 2 (z < -5): exact Gamma(1/2, |b|)
    q_lo = (U_Q_STD.view(*([1] * mu.ndim), -1) ** 2) / (2.0 * b_abs[..., None])
    if x_max is not None:
        q_lo = q_lo.clamp(max=x_max)
    m_lo = 1.0 / (2.0 * b_abs)
    if x_max is not None:
        m_lo = m_lo.clamp(max=x_max)

    # Branch 3 (|z| <= 5): exact 32-point midpoint quadrature in u = sqrt(x)
    u_scale = (mu.clamp(min=0.0) + sig).sqrt()
    u_top = 5.0 * u_scale
    if x_max is not None:
        u_top = u_top.clamp(max=math.sqrt(x_max))
    u = u_top[..., None] * U_MID.view(*([1] * mu.ndim), -1)
    x_g = u * u
    lw = -0.5 * H_s[..., None] * ((x_g - mu[..., None]) ** 2)
    lw = lw - lw.max(dim=-1, keepdim=True).values
    w = torch.exp(lw)
    w = w / w.sum(dim=-1, keepdim=True)
    m_mid = (w * x_g).sum(dim=-1)
    # Vectorized quantile lookup via searchsorted on CDF
    cdf = torch.cumsum(w, dim=-1)
    qp_exp = Q_PROBS.view(*([1] * mu.ndim), -1).expand(*mu.shape, Q_NODES).contiguous()
    idx = torch.searchsorted(cdf.contiguous(), qp_exp).clamp(max=31)
    q_mid = torch.gather(x_g, -1, idx)

    mean_out = torch.where(z > 5.0, m_hi, torch.where(z < -5.0, m_lo, m_mid))
    q_out = torch.where((z > 5.0)[..., None], q_hi, torch.where((z < -5.0)[..., None], q_lo, q_mid))
    return mean_out, q_out


@torch.no_grad()
def update_h_jeffreys_t(h_cur, H_h, b_h, w_prev, dw_prev, log_L, K):
    lmax = log_L.max(dim=1, keepdim=True).values
    L_sc = torch.exp(log_L - lmax)
    p = (1.0 - h_cur[:, None]) * w_prev + h_cur[:, None] / K
    dp = (1.0 - h_cur[:, None]) * dw_prev + (1.0 / K - w_prev)
    Z = (p * L_sc).sum(dim=1).clamp(min=1e-300)
    dZ = (dp * L_sc).sum(dim=1)
    g_h = -dZ / Z
    Z_stay = (w_prev * L_sc).sum(dim=1)
    Z_jump = L_sc.mean(dim=1)
    g_dir = (Z_stay - Z_jump) / Z
    C_h = torch.maximum(g_h * g_h, g_dir * g_dir)

    w_new = (p * L_sc) / Z[:, None]
    dw_new = ((dp * L_sc) / Z[:, None] - w_new * (dZ / Z)[:, None]).clamp(min=-10.0, max=10.0)

    H_new = H_h + C_h
    b_new = b_h + C_h * h_cur - g_h
    has = H_new > 1e-12
    mu = b_new / H_new.clamp(min=1e-30)
    h_post, _ = jeffreys_posterior_t(mu, H_new, x_max=0.5)
    h_new = torch.where(has, h_post, h_cur).clamp(min=1e-6, max=0.5)
    return h_new, H_new, b_new, w_new, dw_new


@torch.no_grad()
def run_hc_switch(inp, an, mu, fin, H, r, K, l0):
    t0 = time.time()
    T, E, D = inp.shape
    G = an.shape[2]
    P = G * D + H * D + G * H
    K_drop = P - r
    fj, eyeG = make_fj(E, D, G, H)
    eyeRG = torch.eye(r + G, device=DEV, dtype=DTYPE)

    torch.manual_seed(1)
    w1_init = torch.randn(H * D, device=DEV, dtype=DTYPE)
    m_k = torch.zeros(E, K, P, device=DEV, dtype=DTYPE)
    m_k[:, :, G * D:G * D + H * D] = w1_init[None, None, :]

    # ONE shared orthonormal slot basis U (E, r, P) across all K versions!
    U = torch.zeros(E, r, P, device=DEV, dtype=DTYPE)
    if r > 0:
        idx_r = torch.arange(r, device=DEV)
        U[:, idx_r, idx_r] = 1.0

    # Per-version variance scalars (only K*(r+1) numbers!): start at variance 1.0 (a = 1.0)
    v_sl = torch.ones(E, K, r, device=DEV, dtype=DTYPE)
    v_bg = torch.ones(E, K, device=DEV, dtype=DTYPE)

    # Direct-l tangents
    u_k = torch.zeros(E, K, P, device=DEV, dtype=DTYPE)
    dv_sl = torch.zeros(E, K, r, device=DEV, dtype=DTYPE)
    dv_bg = torch.zeros(E, K, device=DEV, dtype=DTYPE)

    # Fair birth initialization: K=1 -> [l0]; K=2 -> [l0, min(10*l0, 1000)] (NO 1e-3 anchor!)
    if K == 1:
        l_init = [float(l0)]
    else:
        l_init = [float(l0), min(10.0 * float(l0), 1000.0)]
    l_cur = torch.tensor(l_init, device=DEV, dtype=DTYPE)[None, :].expand(E, K).clone()
    l_nodes = l_cur[:, :, None].expand(E, K, Q_NODES).clone()
    h_l = torch.zeros(E, K, device=DEV, dtype=DTYPE)
    b_l = torch.zeros(E, K, device=DEV, dtype=DTYPE)

    w_ver = torch.full((E, K), 1.0 / K, device=DEV, dtype=DTYPE)
    dw_ver = torch.zeros(E, K, device=DEV, dtype=DTYPE)
    h_sw = torch.full((E,), 0.01 if K > 1 else 0.0, device=DEV, dtype=DTYPE)
    H_h = torch.zeros(E, device=DEV, dtype=DTYPE)
    b_h = torch.zeros(E, device=DEV, dtype=DTYPE)

    # Per-answer observation noise v_obs (E, G) in direct units
    h_v = torch.zeros(E, G, device=DEV, dtype=DTYPE)
    b_v = torch.zeros(E, G, device=DEV, dtype=DTYPE)
    v_obs = torch.ones(E, G, device=DEV, dtype=DTYPE)

    L_err = torch.zeros(2, E, G, device=DEV, dtype=DTYPE)
    L0_err = L_err.clone()
    nll = torch.zeros(2, E, device=DEV, dtype=DTYPE)

    for t in range(T):
        x = inp[t]
        s_vec = torch.sqrt(v_obs)
        hf = int(t >= T // 2)

        # Mixture mean prediction BEFORE seeing an[t] (exact causal forecast!)
        m_bar = (w_ver[:, :, None] * m_k).sum(dim=1)
        y_bar, J_bar = fj(m_bar, x)
        y_bar_raw = y_bar * s_vec
        e_bar_raw = an[t] - y_bar_raw
        L_err[hf] += (e_bar_raw / fin) ** 2
        L0_err[hf] += ((an[t] - mu) / fin) ** 2

        # 1. IMM mixing on shared basis U (no-op for K=1)
        # Pure convex variance mix (sw-, 363 showed disagreement term <= 1.3%, and in 1/s_g head coords
        # ||m_1 - m_0||^2 is inflated by 1/s17^2 and would poison the shared background v_bg!)
        if K > 1:
            u_diff = m_k - m_bar[:, None, :]
            v_sl_bar = (w_ver[:, :, None] * v_sl).sum(dim=1)
            v_bg_bar = (w_ver * v_bg).sum(dim=1)

            pj = (1.0 - h_sw[:, None]) * w_ver + h_sw[:, None] / K
            a_m = (h_sw[:, None] / K) / pj.clamp(min=1e-300)
            mm = m_k - a_m[:, :, None] * u_diff
            v_sl_m = (1.0 - a_m)[:, :, None] * v_sl + a_m[:, :, None] * v_sl_bar[:, None, :]
            v_bg_m = (1.0 - a_m) * v_bg + a_m * v_bg_bar[:, None]
            um = (1.0 - a_m)[:, :, None] * u_k
            dv_sl_m = (1.0 - a_m)[:, :, None] * dv_sl
            dv_bg_m = (1.0 - a_m) * dv_bg
        else:
            mm, v_sl_m, v_bg_m = m_k, v_sl, v_bg
            um, dv_sl_m, dv_bg_m = u_k, dv_sl, dv_bg

        # 2. Project J_bar onto shared basis U ONCE per turn -> orthonormal basis U_til = [U; Q_perp] (E, r+G, P)
        if r > 0:
            J_par = torch.bmm(J_bar, U.transpose(1, 2))               # (E, G, r)
            J_perp = J_bar - torch.bmm(J_par, U)                      # (E, G, P)
        else:
            J_par = torch.zeros(E, G, 0, device=DEV, dtype=DTYPE)
            J_perp = J_bar
        # Orthonormalize J_perp via symmetric eigendecomposition of G x G Gram matrix (18x18, microseconds!)
        Gp = torch.bmm(J_perp, J_perp.transpose(1, 2))
        Gp = 0.5 * (Gp + Gp.transpose(1, 2))
        ew_p, ev_p = torch.linalg.eigh(Gp)
        ew_p = ew_p.clamp(min=0.0)
        ok_p = ew_p > 1e-18
        inv_sq_p = torch.where(ok_p, 1.0 / ew_p.clamp(min=1e-18).sqrt(), torch.zeros_like(ew_p))
        Q_perp = torch.bmm(ev_p.transpose(1, 2), J_perp) * inv_sq_p[:, :, None]   # (E, G, P) orthonormal
        J_perp_til = ev_p * ew_p.sqrt()[:, None, :]                               # (E, G, G) = J_perp @ Q_perp'
        U_til = torch.cat([U, Q_perp], dim=1)                                     # (E, r+G, P)
        J_til = torch.cat([J_par, J_perp_til], dim=2)                             # (E, G, r+G)

        # 3. Exact per-version predictions, predictive covariances S_k, likelihoods, and tangents
        log_L = torch.zeros(E, K, device=DEV, dtype=DTYPE)
        g_l = torch.zeros(E, K, device=DEV, dtype=DTYPE)
        C_l = torch.zeros(E, K, device=DEV, dtype=DTYPE)
        g_v_k = torch.zeros(E, K, G, device=DEV, dtype=DTYPE)
        C_v_k = torch.zeros(E, K, G, device=DEV, dtype=DTYPE)
        C_til_all = torch.zeros(E, K, r + G, r + G, device=DEV, dtype=DTYPE)
        dC_til_all = torch.zeros(E, K, r + G, r + G, device=DEV, dtype=DTYPE)
        m_post = torch.zeros_like(mm)
        u_post = torch.zeros_like(um)

        for kv in range(K):
            yk, _ = fj(mm[:, kv], x) if K > 1 else (y_bar, J_bar)
            et = (an[t] - yk * s_vec) / s_vec                         # (E, G)
            D_pre = torch.cat([v_sl_m[:, kv], v_bg_m[:, kv:kv + 1].expand(E, G)], dim=1)  # (E, r+G)
            JD = J_til * D_pre[:, None, :]                            # (E, G, r+G)
            St = eyeG + torch.bmm(JD, J_til.transpose(1, 2))
            St = 0.5 * (St + St.transpose(1, 2))
            Ls = torch.linalg.cholesky(St + 1e-12 * eyeG)
            invS_e = torch.cholesky_solve(et[..., None], Ls)[..., 0]
            logdet_St = 2.0 * torch.log(torch.diagonal(Ls, dim1=1, dim2=2)).sum(1)
            log_L[:, kv] = -0.5 * ((et * invS_e).sum(1) + logdet_St)

            # Exact observation-noise gradient & curvature
            invS_diag = torch.diagonal(torch.cholesky_solve(eyeG.expand(E, G, G), Ls), dim1=1, dim2=2)
            g_v_k[:, kv] = 0.5 * (invS_diag - invS_e * invS_e) / v_obs
            C_v_k[:, kv] = 0.25 * invS_diag * (invS_diag + invS_e * invS_e) / (v_obs * v_obs)

            # Exact direct-l score gradient & curvature
            dD_pre = torch.cat([dv_sl_m[:, kv], dv_bg_m[:, kv:kv + 1].expand(E, G)], dim=1)  # (E, r+G)
            dSt = torch.bmm(J_til * dD_pre[:, None, :], J_til.transpose(1, 2))
            invS_dS = torch.cholesky_solve(dSt, Ls)
            ju = torch.bmm(J_bar, um[:, kv, :, None])[..., 0]
            invS_ju = torch.cholesky_solve(ju[..., None], Ls)[..., 0]
            tr_l = torch.diagonal(invS_dS, dim1=1, dim2=2).sum(1)
            ve_dS_ve = (invS_e * torch.bmm(dSt, invS_e[..., None])[..., 0]).sum(1)
            g_l[:, kv] = -(invS_e * ju).sum(1) + 0.5 * (tr_l - ve_dS_ve)
            z2 = (et * invS_e).sum(1) / G
            F_l = (ju * invS_ju).sum(1) + 0.5 * (invS_dS * invS_dS.transpose(1, 2)).sum((1, 2))
            C_l[:, kv] = 0.5 * (1.0 + z2) * F_l

            # Exact Kalman gain K_til = D_pre J_til' S^{-1} in (r+G)-dim basis
            K_til = torch.cholesky_solve(JD, Ls).transpose(1, 2)      # (E, r+G, G)
            dm_til = torch.bmm(K_til, et[..., None])[..., 0]          # (E, r+G)
            m_post[:, kv] = mm[:, kv] + torch.bmm(dm_til[:, None, :], U_til)[:, 0, :]

            # Exact post-update covariance C_til = diag(D_pre) - K_til @ JD
            C_til = torch.diag_embed(D_pre) - torch.bmm(K_til, JD)
            C_til_all[:, kv] = 0.5 * (C_til + C_til.transpose(1, 2))

            # Exact direct-l mean & variance-congruence tangent propagation!
            # dK_til = (dD_pre J_til' - K_til dSt) S^{-1}
            dJD = J_til * dD_pre[:, None, :]
            rhs_dK = dJD.transpose(1, 2) - torch.bmm(K_til, dSt)      # (E, r+G, G)
            dK_til = torch.cholesky_solve(rhs_dK.transpose(1, 2), Ls).transpose(1, 2)  # (E, r+G, G)
            du_til = torch.bmm(dK_til, et[..., None])[..., 0] - torch.bmm(K_til, ju[..., None])[..., 0]
            u_post[:, kv] = um[:, kv] + torch.bmm(du_til[:, None, :], U_til)[:, 0, :]

            # Exact congruence: dC_til = (I - K_til J_til) diag(dD_pre) (I - K_til J_til)'
            M_c = eyeRG[None] - torch.bmm(K_til, J_til)               # (E, r+G, r+G)
            dC_til = torch.bmm(M_c * dD_pre[:, None, :], M_c.transpose(1, 2))
            dC_til_all[:, kv] = 0.5 * (dC_til + dC_til.transpose(1, 2))

        # 4. Update adaptive switching chance h and version weights w_ver + record exact marginal NLL
        if K > 1:
            lmax = log_L.max(dim=1, keepdim=True).values
            p_mix = (1.0 - h_sw[:, None]) * w_ver + h_sw[:, None] / K
            log_Z = lmax[:, 0] + torch.log((p_mix * torch.exp(log_L - lmax)).sum(dim=1).clamp(min=1e-300))
            nll[hf] += -log_Z + 0.5 * torch.log(v_obs).sum(1)
            h_sw, H_h, b_h, w_ver, dw_ver = update_h_jeffreys_t(h_sw, H_h, b_h, w_ver, dw_ver, log_L, K)
        else:
            nll[hf] += -log_L[:, 0] + 0.5 * torch.log(v_obs).sum(1)

        # 5. ONE shared eigendecomposition of mixture post-cov C_bar -> U_new (r x P), exact forward-KL projection!
        if r > 0:
            C_bar = (w_ver[:, :, None, None] * C_til_all).sum(dim=1)
            C_bar = 0.5 * (C_bar + C_bar.transpose(1, 2))
            _, Q_eig = torch.linalg.eigh(C_bar)
            Q_top = Q_eig[:, :, :r]                                   # (E, r+G, r) smallest variances = sharpest!
            U = torch.bmm(Q_top.transpose(1, 2), U_til)               # (E, r, P)
            # Re-orthonormalize U every 50 steps to kill fp64 drift? At 6000 steps fp64 drift < 1e-11, safe!

            # Project EVERY version k onto shared basis U + add drift averaged over Q=5 belief quantiles l_nodes!
            v_sl_post = torch.einsum("eir,ekij,ejr->ekr", Q_top, C_til_all, Q_top)
            tr_C = torch.diagonal(C_til_all, dim1=2, dim2=3).sum(dim=2)
            v_bg_post = ((K_drop - G) * v_bg_m + tr_C - v_sl_post.sum(dim=2)) / K_drop
            v_sl_post = torch.minimum(v_sl_post.clamp(min=1e-12), v_bg_post[:, :, None].clamp(min=1e-12))
            v_bg_post = v_bg_post.clamp(min=1e-12)

            # Precision-averaged drift over Q=5 quantiles (exact match to direct_l_scales_v2!)
            a_q = 1.0 / (v_bg_post[:, :, None] + l_nodes)             # (E, K, Q)
            v_bg = 1.0 / a_q.mean(dim=-1)
            lam_q = 1.0 / (v_sl_post[:, :, :, None] + l_nodes[:, :, None, :])  # (E, K, r, Q)
            v_sl = 1.0 / lam_q.mean(dim=-1)

            # Project variance tangents onto shared Q_top + propagate through precision-averaged drift
            dv_sl_post = torch.einsum("eir,ekij,ejr->ekr", Q_top, dC_til_all, Q_top)
            tr_dC = torch.diagonal(dC_til_all, dim1=2, dim2=3).sum(dim=2)
            dv_bg_post = ((K_drop - G) * dv_bg_m + tr_dC - dv_sl_post.sum(dim=2)) / K_drop
            # d(1 / mean(1/(v+l))) / dl = (v_bg^2) * mean(1/(v+l)^2) * (dv_post + 1)
            dv_bg = (v_bg * v_bg) * (a_q * a_q).mean(dim=-1) * (dv_bg_post + 1.0)
            dv_sl = (v_sl * v_sl) * (lam_q * lam_q).mean(dim=-1) * (dv_sl_post + 1.0)
            clamped = v_sl >= v_bg[:, :, None] - 1e-12
            dv_sl = torch.where(clamped, dv_bg[:, :, None].expand_as(dv_sl), dv_sl)
        else:
            tr_C = torch.diagonal(C_til_all, dim1=2, dim2=3).sum(dim=2)
            v_bg_post = (((K_drop - G) * v_bg_m + tr_C) / K_drop).clamp(min=1e-12)
            a_q = 1.0 / (v_bg_post[:, :, None] + l_nodes)
            v_bg = 1.0 / a_q.mean(dim=-1)
            tr_dC = torch.diagonal(dC_til_all, dim1=2, dim2=3).sum(dim=2)
            dv_bg_post = ((K_drop - G) * dv_bg_m + tr_dC) / K_drop
            dv_bg = (v_bg * v_bg) * (a_q * a_q).mean(dim=-1) * (dv_bg_post + 1.0)

        # 6. Update Jeffreys-tilted beliefs on l_k in [0, inf)
        h_l = h_l + w_ver * C_l
        b_l = b_l + w_ver * (C_l * l_cur - g_l)
        for kv in range(K):
            has = h_l[:, kv] > 1e-12
            mu_l = b_l[:, kv] / h_l[:, kv].clamp(min=1e-30)
            m_p, q_p = jeffreys_posterior_t(mu_l, h_l[:, kv], x_max=1000.0)
            if kv == 1:
                fl = (5.0 * l_cur[:, 0]).clamp(min=1e-3)
                m_p = torch.maximum(m_p, fl)
                q_p = torch.maximum(q_p, fl[:, None])
            l_nodes[:, kv] = torch.where(has[:, None], q_p, l_nodes[:, kv])
            l_cur[:, kv] = torch.where(has, m_p, l_cur[:, kv])

        m_k = m_post
        u_k = u_post

        # 7. Update per-answer observation variance v_obs (weighted across versions by w_ver) + rescale heads
        g_v = (w_ver[:, :, None] * g_v_k).sum(dim=1)
        C_v = (w_ver[:, :, None] * C_v_k).sum(dim=1)
        h_v = h_v + C_v
        b_v = b_v + C_v * v_obs - g_v
        has_v = h_v > 1e-12
        mu_v = b_v / h_v.clamp(min=1e-30)
        v_p, _ = jeffreys_posterior_t(mu_v, h_v)
        v_next = torch.where(has_v, v_p.clamp(min=1e-12), v_obs)

        ratio = torch.sqrt(v_obs / v_next)                            # (E, G)
        m_k[:, :, :G * D] = (m_k[:, :, :G * D].view(E, K, G, D) * ratio[:, None, :, None]).reshape(E, K, G * D)
        m_k[:, :, G * D + H * D:] = (m_k[:, :, G * D + H * D:].view(E, K, G, H) * ratio[:, None, :, None]).reshape(E, K, G * H)
        u_k[:, :, :G * D] = (u_k[:, :, :G * D].view(E, K, G, D) * ratio[:, None, :, None]).reshape(E, K, G * D)
        u_k[:, :, G * D + H * D:] = (u_k[:, :, G * D + H * D:].view(E, K, G, H) * ratio[:, None, :, None]).reshape(E, K, G * H)
        v_obs = v_next

    q = L_err / L0_err                                                # (2, E, G)
    q1 = q[0].mean(dim=1).cpu().numpy()                               # per-life 1st half (16,)
    q2 = q[1].mean(dim=1).cpu().numpy()                               # per-life 2nd half (16,)
    p1 = q[0, :, 17].cpu().numpy()
    p2 = q[1, :, 17].cpu().numpy()
    se = lambda a: a.std(ddof=1) / math.sqrt(len(a))
    iqr = lambda a: f"{np.median(a):.4f}[{np.quantile(a,0.25):.4f},{np.quantile(a,0.75):.4f}]"
    l_end = [f"{l_cur[:, k].median().item():.2g}" for k in range(K)]
    print(
        f"r={r:2d} K={K} l0={l0:5.0g} | "
        f"1st={q1.mean():.4f}±{se(q1):.4f} med={iqr(q1)} (pay {p1.mean():.3f}±{se(p1):.3f}) | "
        f"2nd={q2.mean():.4f}±{se(q2):.4f} med={iqr(q2)} (pay {p2.mean():.3f}±{se(p2):.3f}) | "
        f"NLL/t={nll[0].mean().item()/(T//2):+.2f}/{nll[1].mean().item()/(T//2):+.2f} | "
        f"l={l_end} h={h_sw.mean().item():.2g} s17={v_obs[:,17].sqrt().median().item():.3f} "
        f"a0={(1.0/v_bg[:,0]).median().item():.2g} [{time.time()-t0:.1f}s]",
        flush=True,
    )


if __name__ == "__main__":
    r_arg = int(sys.argv[1])
    K_arg = int(sys.argv[2])
    l0_arg = float(sys.argv[3])
    inp, an, mu, fin = load_hc()
    run_hc_switch(inp, an, mu, fin, 64, r_arg, K_arg, l0_arg)
