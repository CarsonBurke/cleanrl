"""Item 3 v2 (d10335b5): 3-version shared-slot switching memory on REAL HalfCheetah rows (H=64,
r=18 and r=64, all 3 births l0 in {100, 1, 1e-4}, per-life spread):
  - version 0: unblended h=0 direct-l tracking memory (NEVER contaminated by outlier-triggered h!)
  - versions 1, 2: switching pair (adaptive h>0), ALL 3 sharing ONE orthonormal slot basis U!
  - Top-level odds between [h=0] and [switching] judged strictly by cumulative next-row forecast
    log-likelihood (per 363!), so if HalfCheetah's foot-contact outliers hurt switching, forecast
    odds automatically place weight on h=0; if switching helps, odds place weight on switching!
  - Fair birth test: d_init = [l0, l0, min(10*l0, 1000)] (NO 1e-3 anchor!).

CUDA, single-threaded CPU maths, seed 1. Usage: hc_switch_v2.py <r> <l0>"""
import math
import sys
import time
import numpy as np
import torch

from net_belief_tang_v1 import load_hc, make_fj, DEV, DTYPE
from hc_switch_v1 import jeffreys_posterior_t, update_h_jeffreys_t, Q_NODES


@torch.no_grad()
def run_hc_3v(inp, an, mu, fin, H, r, l0):
    t0 = time.time()
    T, E, D = inp.shape
    G = an.shape[2]
    P = G * D + H * D + G * H
    K = 3
    K_drop = P - r
    fj, eyeG = make_fj(E, D, G, H)
    eyeRG = torch.eye(r + G, device=DEV, dtype=DTYPE)

    torch.manual_seed(1)
    w1_init = torch.randn(H * D, device=DEV, dtype=DTYPE)
    m_k = torch.zeros(E, K, P, device=DEV, dtype=DTYPE)
    m_k[:, :, G * D:G * D + H * D] = w1_init[None, None, :]

    U = torch.zeros(E, r, P, device=DEV, dtype=DTYPE)
    if r > 0:
        idx_r = torch.arange(r, device=DEV)
        U[:, idx_r, idx_r] = 1.0

    v_sl = torch.ones(E, K, r, device=DEV, dtype=DTYPE)
    v_bg = torch.ones(E, K, device=DEV, dtype=DTYPE)
    u_k = torch.zeros(E, K, P, device=DEV, dtype=DTYPE)
    dv_sl = torch.zeros(E, K, r, device=DEV, dtype=DTYPE)
    dv_bg = torch.zeros(E, K, device=DEV, dtype=DTYPE)

    l_init = [float(l0), float(l0), min(10.0 * float(l0), 1000.0)]
    l_cur = torch.tensor(l_init, device=DEV, dtype=DTYPE)[None, :].expand(E, K).clone()
    l_nodes = l_cur[:, :, None].expand(E, K, Q_NODES).clone()
    h_l = torch.zeros(E, K, device=DEV, dtype=DTYPE)
    b_l = torch.zeros(E, K, device=DEV, dtype=DTYPE)

    w_sw = torch.full((E, 2), 0.5, device=DEV, dtype=DTYPE)
    dw_sw = torch.zeros(E, 2, device=DEV, dtype=DTYPE)
    h_sw = torch.full((E,), 0.01, device=DEV, dtype=DTYPE)
    H_h = torch.zeros(E, device=DEV, dtype=DTYPE)
    b_h = torch.zeros(E, device=DEV, dtype=DTYPE)
    log_odds = torch.zeros(E, 2, device=DEV, dtype=DTYPE)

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

        p_top = torch.softmax(log_odds, dim=1)                        # (E, 2)
        m_sw = (w_sw[:, :, None] * m_k[:, 1:]).sum(dim=1)             # (E, P)
        m_bar = p_top[:, 0:1] * m_k[:, 0] + p_top[:, 1:2] * m_sw      # (E, P)
        y_bar, J_bar = fj(m_bar, x)
        e_bar_raw = an[t] - y_bar * s_vec
        L_err[hf] += (e_bar_raw / fin) ** 2
        L0_err[hf] += ((an[t] - mu) / fin) ** 2

        # 1. IMM mixing ONLY inside switching pair {1, 2} (pure convex variance mix; version 0 unblended!)
        mm = m_k.clone(); v_sl_m = v_sl.clone(); v_bg_m = v_bg.clone()
        um = u_k.clone(); dv_sl_m = dv_sl.clone(); dv_bg_m = dv_bg.clone()

        u_diff = m_k[:, 1:] - m_sw[:, None, :]
        v_sl_bar = (w_sw[:, :, None] * v_sl[:, 1:]).sum(dim=1)
        v_bg_bar = (w_sw * v_bg[:, 1:]).sum(dim=1)
        pj = (1.0 - h_sw[:, None]) * w_sw + h_sw[:, None] / 2.0
        a_m = (h_sw[:, None] / 2.0) / pj.clamp(min=1e-300)
        mm[:, 1:] = m_k[:, 1:] - a_m[:, :, None] * u_diff
        v_sl_m[:, 1:] = (1.0 - a_m)[:, :, None] * v_sl[:, 1:] + a_m[:, :, None] * v_sl_bar[:, None, :]
        v_bg_m[:, 1:] = (1.0 - a_m) * v_bg[:, 1:] + a_m * v_bg_bar[:, None]
        um[:, 1:] = (1.0 - a_m)[:, :, None] * u_k[:, 1:]
        dv_sl_m[:, 1:] = (1.0 - a_m)[:, :, None] * dv_sl[:, 1:]
        dv_bg_m[:, 1:] = (1.0 - a_m) * dv_bg[:, 1:]

        # 2. Project J_bar onto shared basis U ONCE per turn
        if r > 0:
            J_par = torch.bmm(J_bar, U.transpose(1, 2))
            J_perp = J_bar - torch.bmm(J_par, U)
        else:
            J_par = torch.zeros(E, G, 0, device=DEV, dtype=DTYPE)
            J_perp = J_bar
        Gp = torch.bmm(J_perp, J_perp.transpose(1, 2))
        Gp = 0.5 * (Gp + Gp.transpose(1, 2))
        ew_p, ev_p = torch.linalg.eigh(Gp)
        ew_p = ew_p.clamp(min=0.0)
        inv_sq_p = torch.where(ew_p > 1e-18, 1.0 / ew_p.clamp(min=1e-18).sqrt(), torch.zeros_like(ew_p))
        Q_perp = torch.bmm(ev_p.transpose(1, 2), J_perp) * inv_sq_p[:, :, None]
        J_perp_til = ev_p * ew_p.sqrt()[:, None, :]
        U_til = torch.cat([U, Q_perp], dim=1)
        J_til = torch.cat([J_par, J_perp_til], dim=2)

        # 3. Per-version predictions, likelihoods, Kalman updates, and congruence tangents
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
            yk, _ = fj(mm[:, kv], x)
            et = (an[t] - yk * s_vec) / s_vec
            D_pre = torch.cat([v_sl_m[:, kv], v_bg_m[:, kv:kv + 1].expand(E, G)], dim=1)
            JD = J_til * D_pre[:, None, :]
            St = eyeG + torch.bmm(JD, J_til.transpose(1, 2))
            St = 0.5 * (St + St.transpose(1, 2))
            Ls = torch.linalg.cholesky(St + 1e-12 * eyeG)
            invS_e = torch.cholesky_solve(et[..., None], Ls)[..., 0]
            logdet_St = 2.0 * torch.log(torch.diagonal(Ls, dim1=1, dim2=2)).sum(1)
            log_L[:, kv] = -0.5 * ((et * invS_e).sum(1) + logdet_St)

            invS_diag = torch.diagonal(torch.cholesky_solve(eyeG.expand(E, G, G), Ls), dim1=1, dim2=2)
            g_v_k[:, kv] = 0.5 * (invS_diag - invS_e * invS_e) / v_obs
            C_v_k[:, kv] = 0.25 * invS_diag * (invS_diag + invS_e * invS_e) / (v_obs * v_obs)

            dD_pre = torch.cat([dv_sl_m[:, kv], dv_bg_m[:, kv:kv + 1].expand(E, G)], dim=1)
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

            K_til = torch.cholesky_solve(JD, Ls).transpose(1, 2)
            dm_til = torch.bmm(K_til, et[..., None])[..., 0]
            m_post[:, kv] = mm[:, kv] + torch.bmm(dm_til[:, None, :], U_til)[:, 0, :]
            C_til = torch.diag_embed(D_pre) - torch.bmm(K_til, JD)
            C_til_all[:, kv] = 0.5 * (C_til + C_til.transpose(1, 2))

            dJD = J_til * dD_pre[:, None, :]
            rhs_dK = dJD.transpose(1, 2) - torch.bmm(K_til, dSt)
            dK_til = torch.cholesky_solve(rhs_dK.transpose(1, 2), Ls).transpose(1, 2)
            du_til = torch.bmm(dK_til, et[..., None])[..., 0] - torch.bmm(K_til, ju[..., None])[..., 0]
            u_post[:, kv] = um[:, kv] + torch.bmm(du_til[:, None, :], U_til)[:, 0, :]
            M_c = eyeRG[None] - torch.bmm(K_til, J_til)
            dC_til = torch.bmm(M_c * dD_pre[:, None, :], M_c.transpose(1, 2))
            dC_til_all[:, kv] = 0.5 * (dC_til + dC_til.transpose(1, 2))

        # 4. Update forecast odds between [h=0] and [switching pair] + record exact marginal NLL
        lmax_sw = log_L[:, 1:].max(dim=1, keepdim=True).values
        log_Z_sw = lmax_sw[:, 0] + torch.log((pj * torch.exp(log_L[:, 1:] - lmax_sw)).sum(dim=1).clamp(min=1e-300))
        log_Z_top = torch.stack([log_L[:, 0], log_Z_sw], dim=1)
        lmax_t = log_Z_top.max(dim=1, keepdim=True).values
        log_Z_marg = lmax_t[:, 0] + torch.log((p_top * torch.exp(log_Z_top - lmax_t)).sum(dim=1).clamp(min=1e-300))
        nll[hf] += -log_Z_marg + 0.5 * torch.log(v_obs).sum(1)

        log_odds = log_odds + log_Z_top
        log_odds = log_odds - log_odds.max(dim=1, keepdim=True).values
        h_sw, H_h, b_h, w_sw, dw_sw = update_h_jeffreys_t(h_sw, H_h, b_h, w_sw, dw_sw, log_L[:, 1:], 2)

        p_top_new = torch.softmax(log_odds, dim=1)
        w_all = torch.cat([p_top_new[:, 0:1], p_top_new[:, 1:2] * w_sw], dim=1)  # (E, 3)

        # 5. ONE shared eigendecomposition of C_bar -> U_new, exact forward-KL projection
        C_bar = (w_all[:, :, None, None] * C_til_all).sum(dim=1)
        C_bar = 0.5 * (C_bar + C_bar.transpose(1, 2))
        _, Q_eig = torch.linalg.eigh(C_bar)
        Q_top = Q_eig[:, :, :r]
        U = torch.bmm(Q_top.transpose(1, 2), U_til)

        v_sl_post = torch.einsum("eir,ekij,ejr->ekr", Q_top, C_til_all, Q_top)
        tr_C = torch.diagonal(C_til_all, dim1=2, dim2=3).sum(dim=2)
        v_bg_post = ((K_drop - G) * v_bg_m + tr_C - v_sl_post.sum(dim=2)) / K_drop
        v_sl_post = torch.minimum(v_sl_post.clamp(min=1e-12), v_bg_post[:, :, None].clamp(min=1e-12))
        v_bg_post = v_bg_post.clamp(min=1e-12)

        a_q = 1.0 / (v_bg_post[:, :, None] + l_nodes)
        v_bg = 1.0 / a_q.mean(dim=-1)
        lam_q = 1.0 / (v_sl_post[:, :, :, None] + l_nodes[:, :, None, :])
        v_sl = 1.0 / lam_q.mean(dim=-1)

        dv_sl_post = torch.einsum("eir,ekij,ejr->ekr", Q_top, dC_til_all, Q_top)
        tr_dC = torch.diagonal(dC_til_all, dim1=2, dim2=3).sum(dim=2)
        dv_bg_post = ((K_drop - G) * dv_bg_m + tr_dC - dv_sl_post.sum(dim=2)) / K_drop
        dv_bg = (v_bg * v_bg) * (a_q * a_q).mean(dim=-1) * (dv_bg_post + 1.0)
        dv_sl = (v_sl * v_sl) * (lam_q * lam_q).mean(dim=-1) * (dv_sl_post + 1.0)
        dv_sl = torch.where(v_sl >= v_bg[:, :, None] - 1e-12, dv_bg[:, :, None].expand_as(dv_sl), dv_sl)

        # 6. Update beliefs on l_0 (own unblended stream) and l_1, l_2 (switching pair)
        resp = torch.cat([torch.ones(E, 1, device=DEV, dtype=DTYPE), w_sw], dim=1)
        h_l = h_l + resp * C_l
        b_l = b_l + resp * (C_l * l_cur - g_l)
        for kv in range(K):
            has = h_l[:, kv] > 1e-12
            mu_l = b_l[:, kv] / h_l[:, kv].clamp(min=1e-30)
            m_p, q_p = jeffreys_posterior_t(mu_l, h_l[:, kv], x_max=1000.0)
            if kv == 2:
                fl = (5.0 * l_cur[:, 1]).clamp(min=5e-3)
                m_p = torch.maximum(m_p, fl)
                q_p = torch.maximum(q_p, fl[:, None])
            l_nodes[:, kv] = torch.where(has[:, None], q_p, l_nodes[:, kv])
            l_cur[:, kv] = torch.where(has, m_p, l_cur[:, kv])

        m_k = m_post
        u_k = u_post

        # 7. Update per-answer observation noise v_obs weighted by w_all (winning stream dominates!)
        g_v = (w_all[:, :, None] * g_v_k).sum(dim=1)
        C_v = (w_all[:, :, None] * C_v_k).sum(dim=1)
        h_v = h_v + C_v
        b_v = b_v + C_v * v_obs - g_v
        has_v = h_v > 1e-12
        mu_v = b_v / h_v.clamp(min=1e-30)
        v_p, _ = jeffreys_posterior_t(mu_v, h_v)
        v_next = torch.where(has_v, v_p.clamp(min=1e-12), v_obs)

        ratio = torch.sqrt(v_obs / v_next)
        m_k[:, :, :G * D] = (m_k[:, :, :G * D].view(E, K, G, D) * ratio[:, None, :, None]).reshape(E, K, G * D)
        m_k[:, :, G * D + H * D:] = (m_k[:, :, G * D + H * D:].view(E, K, G, H) * ratio[:, None, :, None]).reshape(E, K, G * H)
        u_k[:, :, :G * D] = (u_k[:, :, :G * D].view(E, K, G, D) * ratio[:, None, :, None]).reshape(E, K, G * D)
        u_k[:, :, G * D + H * D:] = (u_k[:, :, G * D + H * D:].view(E, K, G, H) * ratio[:, None, :, None]).reshape(E, K, G * H)
        v_obs = v_next

    q = L_err / L0_err
    q1 = q[0].mean(dim=1).cpu().numpy(); q2 = q[1].mean(dim=1).cpu().numpy()
    p1 = q[0, :, 17].cpu().numpy(); p2 = q[1, :, 17].cpu().numpy()
    se = lambda a: a.std(ddof=1) / math.sqrt(len(a))
    iqr = lambda a: f"{np.median(a):.4f}[{np.quantile(a,0.25):.4f},{np.quantile(a,0.75):.4f}]"
    l_end = [f"{l_cur[:, k].median().item():.2g}" for k in range(K)]
    p_sw_end = torch.softmax(log_odds, dim=1)[:, 1].mean().item()
    print(
        f"3v r={r:2d} l0={l0:5.0g} | "
        f"1st={q1.mean():.4f}±{se(q1):.4f} med={iqr(q1)} (pay {p1.mean():.3f}±{se(p1):.3f}) | "
        f"2nd={q2.mean():.4f}±{se(q2):.4f} med={iqr(q2)} (pay {p2.mean():.3f}±{se(p2):.3f}) | "
        f"NLL/t={nll[0].mean().item()/(T//2):+.2f}/{nll[1].mean().item()/(T//2):+.2f} | "
        f"P(sw)={p_sw_end:.2f} l={l_end} h={h_sw.mean().item():.2g} s17={v_obs[:,17].sqrt().median().item():.3f} [{time.time()-t0:.1f}s]",
        flush=True,
    )


if __name__ == "__main__":
    r_arg = int(sys.argv[1])
    l0_arg = float(sys.argv[2])
    inp, an, mu, fin = load_hc()
    run_hc_3v(inp, an, mu, fin, 64, r_arg, l0_arg)
