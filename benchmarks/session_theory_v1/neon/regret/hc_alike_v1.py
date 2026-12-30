"""Item 2 (10513ec5): Shared-Slot Alike Versions + Symmetric Rare-Change / Rare-Luck on REAL
HalfCheetah rows (H=64, P=3120, G=18 unscaled heads, r=18 and 64, births l0 in {100, 1, 1e-4}):
  - ALL K=2 versions identical in type & role (born as 1 version w=[1, 0], zero hand-cast spread!).
  - ONE shared orthonormal slot basis U (r x P) + per-version diagonal v_sl, v_bg, steady l_k + tangents.
  - Symmetric 3-way row explanations per live version:
      (0) normal      : change = l_k (Q=5 averaged),    luck = v_obs
      (J) rare change : change = l_k + q_t (unknown log-normal size!), luck = v_obs
      (O) rare luck   : change = l_k,                   luck = (1 + r_t) * v_obs (dimensionless multiplier!)
  - Carried logit-tangents (dlt_J, dlt_O) update (p_J, p_O) from multi-turn forecast evidence.
  - Exact P x P (3120 x 3120) Astra log-det pair-merge price in shared (r+G) subspace + matrix-det lemma
    on the P - r - G isotropic background merges 3K=6 children back to K=2 alike versions.
  - Exact ms/row timing next to the network's own forward+backward (both scalar loss and full G=18 Jacobian).

CUDA, single-threaded CPU maths, seed 1. Usage: hc_alike_v1.py <r> <l0> | bench"""
import math
import sys
import time
import numpy as np
import torch

from net_belief_tang_v1 import load_hc, make_fj, DEV, DTYPE
from hc_switch_v1 import jeffreys_posterior_t, Q_NODES

# Exact Q_s=5 Gauss-Hermite nodes for continuous unknown rare-event size laws
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(5)
GH_Z = torch.tensor(_GH_X * math.sqrt(2.0), device=DEV, dtype=DTYPE)
GH_LOGW = torch.tensor(np.log(_GH_W / math.sqrt(math.pi)), device=DEV, dtype=DTYPE)


def logdet_spd_t(C, eye_d):
    L = torch.linalg.cholesky(C + 1e-12 * eye_d)
    return 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(dim=-1)


@torch.no_grad()
def run_hc_alike(
    inp, an, mu, fin, H, r, l0, K=2,
    p0_birth=1e-2, l_big0=1.0, r_mul0=100.0, sig0_log=math.log(10.0), p_max=0.45,
):
    t0 = time.time()
    T, E, D = inp.shape
    G = an.shape[2]
    P = G * D + H * D + G * H
    K_drop = P - r
    K_rem = P - r - G
    C3 = 3 * K
    fj, eyeG = make_fj(E, D, G, H)
    eyeRG = torch.eye(r + G, device=DEV, dtype=DTYPE)
    e_idx = torch.arange(E, device=DEV)

    pi_np, pj_np = np.triu_indices(C3, k=1)
    pair_i = torch.tensor(pi_np, device=DEV, dtype=torch.long)
    pair_j = torch.tensor(pj_np, device=DEV, dtype=torch.long)

    torch.manual_seed(1)
    w1_init = torch.randn(H * D, device=DEV, dtype=DTYPE)
    m_k = torch.zeros(E, K, P, device=DEV, dtype=DTYPE)
    m_k[:, :, G * D:G * D + H * D] = w1_init[None, None, :]

    U = torch.zeros(E, r, P, device=DEV, dtype=DTYPE)
    if r > 0:
        idx_r = torch.arange(r, device=DEV)
        U[:, idx_r, idx_r] = 1.0

    # Born as 1 single version! All K slots identical in type & role.
    w = torch.zeros(E, K, device=DEV, dtype=DTYPE); w[:, 0] = 1.0
    dlt_J = torch.zeros(E, K, device=DEV, dtype=DTYPE)
    dlt_O = torch.zeros(E, K, device=DEV, dtype=DTYPE)

    v_sl = torch.ones(E, K, r, device=DEV, dtype=DTYPE)
    v_bg = torch.ones(E, K, device=DEV, dtype=DTYPE)
    u_k = torch.zeros(E, K, P, device=DEV, dtype=DTYPE)
    dv_sl = torch.zeros(E, K, r, device=DEV, dtype=DTYPE)
    dv_bg = torch.zeros(E, K, device=DEV, dtype=DTYPE)

    l_cur = torch.full((E, K), float(l0), device=DEV, dtype=DTYPE)
    l_nodes = l_cur[:, :, None].expand(E, K, Q_NODES).clone()
    h_l = torch.zeros(E, K, device=DEV, dtype=DTYPE)
    b_l = torch.zeros(E, K, device=DEV, dtype=DTYPE)

    # Symmetric rare-event laws (chances + continuous log-normal unknown sizes)
    p_J = torch.full((E,), float(p0_birth), device=DEV, dtype=DTYPE); A_J = torch.zeros(E, device=DEV, dtype=DTYPE)
    p_O = torch.full((E,), float(p0_birth), device=DEV, dtype=DTYPE); A_O = torch.zeros(E, device=DEV, dtype=DTYPE)
    muJ0 = math.log(float(l_big0)); muO0 = math.log(float(r_mul0)); var0 = float(sig0_log) ** 2
    mu_J = torch.full((E,), muJ0, device=DEV, dtype=DTYPE); sig_J = torch.full((E,), float(sig0_log), device=DEV, dtype=DTYPE)
    N_J = torch.zeros(E, device=DEV, dtype=DTYPE); M1_J = torch.zeros(E, device=DEV, dtype=DTYPE); M2_J = torch.zeros(E, device=DEV, dtype=DTYPE)
    mu_O = torch.full((E,), muO0, device=DEV, dtype=DTYPE); sig_O = torch.full((E,), float(sig0_log), device=DEV, dtype=DTYPE)
    N_O = torch.zeros(E, device=DEV, dtype=DTYPE); M1_O = torch.zeros(E, device=DEV, dtype=DTYPE); M2_O = torch.zeros(E, device=DEV, dtype=DTYPE)

    h_v = torch.zeros(E, G, device=DEV, dtype=DTYPE)
    b_v = torch.zeros(E, G, device=DEV, dtype=DTYPE)
    v_obs = torch.ones(E, G, device=DEV, dtype=DTYPE)

    L_err = torch.zeros(2, E, G, device=DEV, dtype=DTYPE)
    L0_err = L_err.clone()
    nll = torch.zeros(2, E, device=DEV, dtype=DTYPE)

    # Track time spent in fj (network fwd+Jacobian) vs memory update!
    t_fj = 0.0
    t_mem = 0.0
    torch.cuda.synchronize()

    for t in range(T):
        x = inp[t]
        s_vec = torch.sqrt(v_obs)
        hf = int(t >= T // 2)

        t_a = time.perf_counter()
        m_bar = (w[:, :, None] * m_k).sum(dim=1)
        y_bar, J_bar = fj(m_bar, x)
        t_b = time.perf_counter()
        t_fj += (t_b - t_a)

        e_bar_raw = an[t] - y_bar * s_vec
        L_err[hf] += (e_bar_raw / fin) ** 2
        L0_err[hf] += ((an[t] - mu) / fin) ** 2

        # 1. Project J_bar onto shared orthonormal basis U ONCE per turn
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
        U_til = torch.cat([U, Q_perp], dim=1)                         # (E, r+G, P)
        J_til = torch.cat([J_par, J_perp_til], dim=2)                 # (E, G, r+G)
        JJt = torch.bmm(J_til, J_til.transpose(1, 2))                 # (E, G, G)
        JJt = 0.5 * (JJt + JJt.transpose(1, 2))

        # 2. Symmetric 3-way branching probabilities & carried logit-tangents
        p_norm = (1.0 - p_J - p_O).clamp(min=1e-6)
        sJ_lt = p_J * (1.0 - p_J)
        sO_lt = p_O * (1.0 - p_O)
        w_pr = torch.cat([w * p_norm[:, None], w * p_J[:, None], w * p_O[:, None]], dim=1)
        dltJ_pr = torch.cat([
            dlt_J * p_norm[:, None] - sJ_lt[:, None] * w,
            dlt_J * p_J[:, None] + sJ_lt[:, None] * w,
            dlt_J * p_O[:, None],
        ], dim=1)
        dltO_pr = torch.cat([
            dlt_O * p_norm[:, None] - sO_lt[:, None] * w,
            dlt_O * p_J[:, None],
            dlt_O * p_O[:, None] + sO_lt[:, None] * w,
        ], dim=1)

        # Quadrature grids for continuous unknown rare-change (q_J_g) and rare-luck (r_O_g) sizes
        lq_J = mu_J[:, None] + sig_J[:, None] * GH_Z[None, :]         # (E, 5)
        q_J_g = torch.exp(lq_J.clamp(-14.0, 10.0))                    # (E, 5)
        lr_O = mu_O[:, None] + sig_O[:, None] * GH_Z[None, :]         # (E, 5)
        r_O_g = torch.exp(lr_O.clamp(-6.0, 14.0))                     # (E, 5)

        log_L = torch.full((E, C3), -1e30, device=DEV, dtype=DTYPE)
        mc = torch.zeros(E, C3, P, device=DEV, dtype=DTYPE)
        C_til_c = torch.zeros(E, C3, r + G, r + G, device=DEV, dtype=DTYPE)
        v_bg_c = torch.zeros(E, C3, device=DEV, dtype=DTYPE)
        uc = torch.zeros(E, C3, P, device=DEV, dtype=DTYPE)
        dC_til_c = torch.zeros(E, C3, r + G, r + G, device=DEV, dtype=DTYPE)
        dv_bg_c = torch.zeros(E, C3, device=DEV, dtype=DTYPE)
        l_c = l_cur.repeat(1, 3)
        ln_c = l_nodes.repeat(1, 3, 1)
        hl_c = h_l.repeat(1, 3)
        bl_c = b_l.repeat(1, 3)

        g_v_c = torch.zeros(E, C3, G, device=DEV, dtype=DTYPE)
        C_v_c = torch.zeros(E, C3, G, device=DEV, dtype=DTYPE)
        el1_J_k = torch.zeros(E, K, device=DEV, dtype=DTYPE)
        el2_J_k = torch.zeros(E, K, device=DEV, dtype=DTYPE)
        el1_O_k = torch.zeros(E, K, device=DEV, dtype=DTYPE)
        el2_O_k = torch.zeros(E, K, device=DEV, dtype=DTYPE)

        for kv in range(K):
            yk, _ = fj(m_k[:, kv], x)
            et = (an[t] - yk * s_vec) / s_vec                         # (E, G)
            D_pre = torch.cat([v_sl[:, kv], v_bg[:, kv:kv + 1].expand(E, G)], dim=1)
            dD_pre = torch.cat([dv_sl[:, kv], dv_bg[:, kv:kv + 1].expand(E, G)], dim=1)
            JD = J_til * D_pre[:, None, :]
            Bk = torch.bmm(JD, J_til.transpose(1, 2))                 # (E, G, G)
            Bk = 0.5 * (Bk + Bk.transpose(1, 2))

            # --- Branch 0 (normal): exact Kalman + direct-l tangent ---
            St = eyeG + Bk
            Ls = torch.linalg.cholesky(St + 1e-12 * eyeG)
            invS_e = torch.cholesky_solve(et[..., None], Ls)[..., 0]
            logdet_St = 2.0 * torch.log(torch.diagonal(Ls, dim1=1, dim2=2)).sum(1)
            log_L[:, kv] = -0.5 * ((et * invS_e).sum(1) + logdet_St)

            invS_diag = torch.diagonal(torch.cholesky_solve(eyeG.expand(E, G, G), Ls), dim1=1, dim2=2)
            g_v_c[:, kv] = 0.5 * (invS_diag - invS_e * invS_e) / v_obs
            C_v_c[:, kv] = 0.25 * invS_diag * (invS_diag + invS_e * invS_e) / (v_obs * v_obs)

            dSt = torch.bmm(J_til * dD_pre[:, None, :], J_til.transpose(1, 2))
            invS_dS = torch.cholesky_solve(dSt, Ls)
            ju = torch.bmm(J_bar, u_k[:, kv, :, None])[..., 0]
            invS_ju = torch.cholesky_solve(ju[..., None], Ls)[..., 0]
            tr_l = torch.diagonal(invS_dS, dim1=1, dim2=2).sum(1)
            ve_dS_ve = (invS_e * torch.bmm(dSt, invS_e[..., None])[..., 0]).sum(1)
            g_lk = -(invS_e * ju).sum(1) + 0.5 * (tr_l - ve_dS_ve)
            z2 = (et * invS_e).sum(1) / G
            F_lk = (ju * invS_ju).sum(1) + 0.5 * (invS_dS * invS_dS.transpose(1, 2)).sum((1, 2))
            C_lk = 0.5 * (1.0 + z2) * F_lk

            K_til = torch.cholesky_solve(JD, Ls).transpose(1, 2)
            mc[:, kv] = m_k[:, kv] + torch.bmm(torch.bmm(K_til, et[..., None])[..., 0][:, None, :], U_til)[:, 0, :]
            C_til_0 = torch.diag_embed(D_pre) - torch.bmm(K_til, JD)
            C_til_c[:, kv] = 0.5 * (C_til_0 + C_til_0.transpose(1, 2))
            v_bg_c[:, kv] = v_bg[:, kv]

            dJD = J_til * dD_pre[:, None, :]
            rhs_dK = dJD.transpose(1, 2) - torch.bmm(K_til, dSt)
            dK_til = torch.cholesky_solve(rhs_dK.transpose(1, 2), Ls).transpose(1, 2)
            du_til = torch.bmm(dK_til, et[..., None])[..., 0] - torch.bmm(K_til, ju[..., None])[..., 0]
            uc[:, kv] = u_k[:, kv] + torch.bmm(du_til[:, None, :], U_til)[:, 0, :]
            M_c = eyeRG[None] - torch.bmm(K_til, J_til)
            dC_til_0 = torch.bmm(M_c * dD_pre[:, None, :], M_c.transpose(1, 2))
            dC_til_c[:, kv] = 0.5 * (dC_til_0 + dC_til_0.transpose(1, 2))
            dv_bg_c[:, kv] = dv_bg[:, kv]

            hl_new = h_l[:, kv] + C_lk
            bl_new = b_l[:, kv] + C_lk * l_cur[:, kv] - g_lk
            has_l = hl_new > 1e-12
            mp, qp = jeffreys_posterior_t(bl_new / hl_new.clamp(min=1e-30), hl_new, x_max=1000.0)
            hl_c[:, kv] = hl_new; bl_c[:, kv] = bl_new
            l_c[:, kv] = torch.where(has_l, mp, l_cur[:, kv])
            ln_c[:, kv] = torch.where(has_l[:, None], qp, l_nodes[:, kv])

            # --- Branch J (rare change): marginal likelihood over log-normal q_J_g + posterior log-mean update ---
            lp_Jg = torch.empty(E, 5, device=DEV, dtype=DTYPE)
            for qm in range(5):
                Sq = St + q_J_g[:, qm, None, None] * JJt
                Sq = 0.5 * (Sq + Sq.transpose(1, 2))
                Lq = torch.linalg.cholesky(Sq + 1e-12 * eyeG)
                ise_q = torch.cholesky_solve(et[..., None], Lq)[..., 0]
                ld_q = 2.0 * torch.log(torch.diagonal(Lq, dim1=1, dim2=2)).sum(1)
                lp_Jg[:, qm] = GH_LOGW[qm] - 0.5 * ((et * ise_q).sum(1) + ld_q)
            lmJ = lp_Jg.max(dim=1, keepdim=True).values
            zJ = torch.exp(lp_Jg - lmJ)
            sumJ = zJ.sum(dim=1).clamp(min=1e-300)
            log_L[:, K + kv] = lmJ[:, 0] + torch.log(sumJ)
            pi_J = zJ / sumJ[:, None]
            el1_J_k[:, kv] = (pi_J * lq_J).sum(dim=1)
            el2_J_k[:, kv] = (pi_J * (lq_J * lq_J)).sum(dim=1)

            q_hat = torch.exp(el1_J_k[:, kv].clamp(-12.0, 8.0))
            D_J = D_pre + q_hat[:, None]
            JD_J = J_til * D_J[:, None, :]
            SJ = eyeG + torch.bmm(JD_J, J_til.transpose(1, 2))
            SJ = 0.5 * (SJ + SJ.transpose(1, 2))
            LJ = torch.linalg.cholesky(SJ + 1e-12 * eyeG)
            invSJ_e = torch.cholesky_solve(et[..., None], LJ)[..., 0]
            invSJ_diag = torch.diagonal(torch.cholesky_solve(eyeG.expand(E, G, G), LJ), dim1=1, dim2=2)
            g_v_c[:, K + kv] = 0.5 * (invSJ_diag - invSJ_e * invSJ_e) / v_obs
            C_v_c[:, K + kv] = 0.25 * invSJ_diag * (invSJ_diag + invSJ_e * invSJ_e) / (v_obs * v_obs)

            KJ_til = torch.cholesky_solve(JD_J, LJ).transpose(1, 2)
            mc[:, K + kv] = m_k[:, kv] + torch.bmm(torch.bmm(KJ_til, et[..., None])[..., 0][:, None, :], U_til)[:, 0, :]
            C_til_J = torch.diag_embed(D_J) - torch.bmm(KJ_til, JD_J)
            C_til_c[:, K + kv] = 0.5 * (C_til_J + C_til_J.transpose(1, 2))
            v_bg_c[:, K + kv] = v_bg[:, kv] + q_hat
            uc[:, K + kv] = u_k[:, kv] - torch.bmm(torch.bmm(KJ_til, ju[..., None])[..., 0][:, None, :], U_til)[:, 0, :]
            MJ_c = eyeRG[None] - torch.bmm(KJ_til, J_til)
            dC_til_J = torch.bmm(MJ_c * dD_pre[:, None, :], MJ_c.transpose(1, 2))
            dC_til_c[:, K + kv] = 0.5 * (dC_til_J + dC_til_J.transpose(1, 2))
            dv_bg_c[:, K + kv] = dv_bg[:, kv]

            # --- Branch O (rare luck): exact diagonalization of Bk gives ALL 5 Gauss-Hermite nodes with ZERO Choleskies! ---
            lam_B, Q_B = torch.linalg.eigh(Bk)
            lam_B = lam_B.clamp(min=0.0)
            e_rot = torch.bmm(Q_B.transpose(1, 2), et[..., None])[..., 0]  # (E, G)
            e_rot2 = e_rot * e_rot
            # s_Og[e, g, m] = 1 + r_O_g[e, m] + lam_B[e, g]
            s_Og = 1.0 + r_O_g[:, None, :] + lam_B[:, :, None]             # (E, G, 5)
            lp_Og = GH_LOGW[None, :] - 0.5 * (torch.log(s_Og).sum(dim=1) + (e_rot2[:, :, None] / s_Og).sum(dim=1))
            lmO = lp_Og.max(dim=1, keepdim=True).values
            zO = torch.exp(lp_Og - lmO)
            sumO = zO.sum(dim=1).clamp(min=1e-300)
            log_L[:, 2 * K + kv] = lmO[:, 0] + torch.log(sumO)
            pi_O = zO / sumO[:, None]
            el1_O_k[:, kv] = (pi_O * lr_O).sum(dim=1)
            el2_O_k[:, kv] = (pi_O * (lr_O * lr_O)).sum(dim=1)

            r_hat = torch.exp(el1_O_k[:, kv].clamp(-4.0, 12.0))
            alpha_O = 1.0 + r_hat                                     # (E,)
            inv_lam_O = 1.0 / (alpha_O[:, None] + lam_B)              # (E, G)
            invSO_e = torch.bmm(Q_B, (inv_lam_O * e_rot)[..., None])[..., 0]
            # Exact observation-noise derivative wrt v_obs under V_O = alpha_O * diag(v_obs)!
            invSO_diag = (Q_B * Q_B * inv_lam_O[:, None, :]).sum(dim=2)
            g_v_c[:, 2 * K + kv] = 0.5 * alpha_O[:, None] * (invSO_diag - invSO_e * invSO_e) / v_obs
            C_v_c[:, 2 * K + kv] = 0.25 * (alpha_O[:, None] ** 2) * invSO_diag * (invSO_diag + invSO_e * invSO_e) / (v_obs * v_obs)

            # Exact Kalman update on outlier branch in Q_B eigenbasis
            QBt_JD = torch.bmm(Q_B.transpose(1, 2), JD)               # (E, G, r+G)
            KO_til = torch.bmm(Q_B * inv_lam_O[:, None, :], QBt_JD).transpose(1, 2)  # (E, r+G, G)
            mc[:, 2 * K + kv] = m_k[:, kv] + torch.bmm(torch.bmm(KO_til, et[..., None])[..., 0][:, None, :], U_til)[:, 0, :]
            C_til_O = torch.diag_embed(D_pre) - torch.bmm(KO_til, JD)
            C_til_c[:, 2 * K + kv] = 0.5 * (C_til_O + C_til_O.transpose(1, 2))
            v_bg_c[:, 2 * K + kv] = v_bg[:, kv]
            uc[:, 2 * K + kv] = u_k[:, kv] - torch.bmm(torch.bmm(KO_til, ju[..., None])[..., 0][:, None, :], U_til)[:, 0, :]
            MO_c = eyeRG[None] - torch.bmm(KO_til, J_til)
            dC_til_O = torch.bmm(MO_c * dD_pre[:, None, :], MO_c.transpose(1, 2))
            dC_til_c[:, 2 * K + kv] = 0.5 * (dC_til_O + dC_til_O.transpose(1, 2))
            dv_bg_c[:, 2 * K + kv] = dv_bg[:, kv]

        # 3. Bayes posterior over all 3K children + exact marginal NLL
        live_c = w_pr > 1e-300
        lmax = torch.where(live_c, log_L, torch.full_like(log_L, -1e30)).max(dim=1, keepdim=True).values
        L_sc = torch.where(live_c, torch.exp(log_L - lmax), torch.zeros_like(log_L))
        Z = (w_pr * L_sc).sum(dim=1).clamp(min=1e-300)
        w_post = (w_pr * L_sc) / Z[:, None]
        log_Z_marg = lmax[:, 0] + torch.log(Z)
        nll[hf] += -log_Z_marg + 0.5 * torch.log(v_obs).sum(1)

        # 4. Exact carried-tangent effective counts for (p_J, p_O) & moment updates for (mu_J, sig_J, mu_O, sig_O)
        dN_J = (dltJ_pr * L_sc).sum(dim=1) / Z
        dN_O = (dltO_pr * L_sc).sum(dim=1) / Z
        dltJ_post = (dltJ_pr * L_sc) / Z[:, None] - w_post * dN_J[:, None]
        dltO_post = (dltO_pr * L_sc) / Z[:, None] - w_post * dN_O[:, None]
        mJ = dltJ_post.abs().max(dim=1, keepdim=True).values
        dltJ_post = torch.where(mJ > 5.0, dltJ_post * (5.0 / mJ.clamp(min=1e-30)), dltJ_post)
        mO = dltO_post.abs().max(dim=1, keepdim=True).values
        dltO_post = torch.where(mO > 5.0, dltO_post * (5.0 / mO.clamp(min=1e-30)), dltO_post)

        A_J = (A_J + p_J + dN_J).clamp(min=0.0)
        A_O = (A_O + p_O + dN_O).clamp(min=0.0)
        denom = 1.0 + (t + 1)
        p_J = ((p0_birth + A_J) / denom).clamp(1e-6, p_max)
        p_O = ((p0_birth + A_O) / denom).clamp(1e-6, p_max)
        psum = p_J + p_O
        over = psum > 2.0 * p_max
        if over.any():
            sc = (2.0 * p_max) / psum.clamp(min=1e-12)
            p_J = torch.where(over, p_J * sc, p_J)
            p_O = torch.where(over, p_O * sc, p_O)

        w_J_ch = w_post[:, K:2 * K]
        w_O_ch = w_post[:, 2 * K:]
        N_J = N_J + w_J_ch.sum(dim=1)
        M1_J = M1_J + (w_J_ch * el1_J_k).sum(dim=1)
        M2_J = M2_J + (w_J_ch * el2_J_k).sum(dim=1)
        mu_J = (muJ0 + M1_J) / (1.0 + N_J)
        sig_J = ((var0 + muJ0 * muJ0 + M2_J) / (1.0 + N_J) - mu_J * mu_J).clamp(min=0.04).sqrt()

        N_O = N_O + w_O_ch.sum(dim=1)
        M1_O = M1_O + (w_O_ch * el1_O_k).sum(dim=1)
        M2_O = M2_O + (w_O_ch * el2_O_k).sum(dim=1)
        mu_O = (muO0 + M1_O) / (1.0 + N_O)
        sig_O = ((var0 + muO0 * muO0 + M2_O) / (1.0 + N_O) - mu_O * mu_O).clamp(min=0.04).sqrt()

        # 5. Update per-answer base observation noise v_obs weighted by w_post (outliers downweighted by alpha_O!)
        g_v = (w_post[:, :, None] * g_v_c).sum(dim=1)
        C_v = (w_post[:, :, None] * C_v_c).sum(dim=1)
        h_v = h_v + C_v
        b_v = b_v + C_v * v_obs - g_v
        has_v = h_v > 1e-12
        v_p, _ = jeffreys_posterior_t(b_v / h_v.clamp(min=1e-30), h_v)
        v_next = torch.where(has_v, v_p.clamp(min=1e-12), v_obs)

        # 6. EXACT P x P (3120 x 3120) PRICED MERGING in shared (r+G) subspace + isotropic matrix-det lemma!
        wc = w_post.clone()
        dltJc = dltJ_post.clone()
        dltOc = dltO_post.clone()
        ld_c = logdet_spd_t(C_til_c, eyeRG) + K_rem * torch.log(v_bg_c.clamp(min=1e-12))  # (E, 3K)
        active = torch.ones(E, C3, device=DEV, dtype=torch.bool)

        for _ in range(C3 - K):
            # Evaluate all C(3K, 2) = 15 pairs for K=2 in one vectorized GPU batch!
            wi = wc[:, pair_i]; wj = wc[:, pair_j]; wij = wi + wj
            valid = active[:, pair_i] & active[:, pair_j]
            both_nz = valid & (wi > 1e-16) & (wj > 1e-16)
            al = torch.where(both_nz, wi / wij.clamp(min=1e-300), torch.full_like(wi, 0.5))
            dm = mc[:, pair_i] - mc[:, pair_j]                        # (E, P_pairs, P)
            # Project dm onto U_til: (E, P_pairs, r+G)
            dm_til = torch.einsum("epp,erp->epr", dm, U_til) if False else torch.bmm(dm, U_til.transpose(1, 2))
            dm_perp2 = ((dm * dm).sum(dim=2) - (dm_til * dm_til).sum(dim=2)).clamp(min=0.0)
            vbg_ij = (al * v_bg_c[:, pair_i] + (1.0 - al) * v_bg_c[:, pair_j]).clamp(min=1e-12)
            V_til = (
                al[:, :, None, None] * C_til_c[:, pair_i]
                + (1.0 - al)[:, :, None, None] * C_til_c[:, pair_j]
                + (al * (1.0 - al))[:, :, None, None] * (dm_til[:, :, :, None] * dm_til[:, :, None, :])
            )
            ld_v = logdet_spd_t(V_til, eyeRG) + (K_rem - 1) * torch.log(vbg_ij) + torch.log(vbg_ij + al * (1.0 - al) * dm_perp2)
            cost = 0.5 * (wij * ld_v - wi * ld_c[:, pair_i] - wj * ld_c[:, pair_j])
            cost = torch.where(both_nz, cost.clamp(min=0.0), torch.zeros_like(cost))
            cost = torch.where(valid, cost, torch.full_like(cost, float("inf")))

            best_p = cost.argmin(dim=1)
            bi = pair_i[best_p]; bj = pair_j[best_p]

            w1 = wc[e_idx, bi]; w2 = wc[e_idx, bj]; w12 = w1 + w2
            a1 = torch.where(w12 > 1e-300, w1 / w12.clamp(min=1e-300), torch.full_like(w1, 0.5))
            a2 = 1.0 - a1
            dm_b = mc[e_idx, bi] - mc[e_idx, bj]
            dm_til_b = torch.bmm(U_til, dm_b[..., None])[..., 0]
            dm_perp2_b = ((dm_b * dm_b).sum(dim=1) - (dm_til_b * dm_til_b).sum(dim=1)).clamp(min=0.0)
            m12 = a1[:, None] * mc[e_idx, bi] + a2[:, None] * mc[e_idx, bj]
            C12 = (
                a1[:, None, None] * C_til_c[e_idx, bi]
                + a2[:, None, None] * C_til_c[e_idx, bj]
                + (a1 * a2)[:, None, None] * (dm_til_b[:, :, None] * dm_til_b[:, None, :])
            )
            C12 = 0.5 * (C12 + C12.transpose(1, 2))
            vbg12 = (a1 * v_bg_c[e_idx, bi] + a2 * v_bg_c[e_idx, bj] + (a1 * a2) * dm_perp2_b / K_rem).clamp(min=1e-12)

            wc[e_idx, bi] = w12
            dltJc[e_idx, bi] = dltJc[e_idx, bi] + dltJc[e_idx, bj]
            dltOc[e_idx, bi] = dltOc[e_idx, bi] + dltOc[e_idx, bj]
            mc[e_idx, bi] = m12
            C_til_c[e_idx, bi] = C12
            v_bg_c[e_idx, bi] = vbg12
            ld_c[e_idx, bi] = logdet_spd_t(C12, eyeRG) + K_rem * torch.log(vbg12)
            uc[e_idx, bi] = a1[:, None] * uc[e_idx, bi] + a2[:, None] * uc[e_idx, bj]
            dC_til_c[e_idx, bi] = a1[:, None, None] * dC_til_c[e_idx, bi] + a2[:, None, None] * dC_til_c[e_idx, bj]
            dv_bg_c[e_idx, bi] = a1 * dv_bg_c[e_idx, bi] + a2 * dv_bg_c[e_idx, bj]
            l_c[e_idx, bi] = a1 * l_c[e_idx, bi] + a2 * l_c[e_idx, bj]
            ln_c[e_idx, bi] = a1[:, None] * ln_c[e_idx, bi] + a2[:, None] * ln_c[e_idx, bj]
            hl_c[e_idx, bi] = a1 * hl_c[e_idx, bi] + a2 * hl_c[e_idx, bj]
            bl_c[e_idx, bi] = a1 * bl_c[e_idx, bi] + a2 * bl_c[e_idx, bj]
            active[e_idx, bj] = False
            wc[e_idx, bj] = 0.0

        # Gather the K surviving alike versions
        idx_k = torch.argsort((~active).to(torch.int64), dim=1)[:, :K]
        w = wc.gather(1, idx_k)
        w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-300)
        dlt_J = dltJc.gather(1, idx_k)
        dlt_O = dltOc.gather(1, idx_k)
        idx_k_P = idx_k[:, :, None].expand(E, K, P)
        m_k = mc.gather(1, idx_k_P)
        u_k = uc.gather(1, idx_k_P)
        idx_k_M = idx_k[:, :, None, None].expand(E, K, r + G, r + G)
        C_til_k = C_til_c.gather(1, idx_k_M)
        dC_til_k = dC_til_c.gather(1, idx_k_M)
        v_bg_m = v_bg_c.gather(1, idx_k)
        dv_bg_m = dv_bg_c.gather(1, idx_k)
        l_cur = l_c.gather(1, idx_k)
        l_nodes = ln_c.gather(1, idx_k[:, :, None].expand(E, K, Q_NODES))
        h_l = hl_c.gather(1, idx_k)
        b_l = bl_c.gather(1, idx_k)

        # 7. ONE shared eigendecomposition of C_bar -> U_new, exact forward-KL projection
        C_bar = (w[:, :, None, None] * C_til_k).sum(dim=1)
        C_bar = 0.5 * (C_bar + C_bar.transpose(1, 2))
        _, Q_eig = torch.linalg.eigh(C_bar)
        Q_top = Q_eig[:, :, :r]
        U = torch.bmm(Q_top.transpose(1, 2), U_til)

        v_sl_post = torch.einsum("eir,ekij,ejr->ekr", Q_top, C_til_k, Q_top)
        tr_C = torch.diagonal(C_til_k, dim1=2, dim2=3).sum(dim=2)
        v_bg_post = (K_rem * v_bg_m + tr_C - v_sl_post.sum(dim=2)) / K_drop
        v_sl_post = torch.minimum(v_sl_post.clamp(min=1e-12), v_bg_post[:, :, None].clamp(min=1e-12))
        v_bg_post = v_bg_post.clamp(min=1e-12)

        a_q = 1.0 / (v_bg_post[:, :, None] + l_nodes)
        v_bg = 1.0 / a_q.mean(dim=-1)
        lam_q = 1.0 / (v_sl_post[:, :, :, None] + l_nodes[:, :, None, :])
        v_sl = 1.0 / lam_q.mean(dim=-1)

        dv_sl_post = torch.einsum("eir,ekij,ejr->ekr", Q_top, dC_til_k, Q_top)
        tr_dC = torch.diagonal(dC_til_k, dim1=2, dim2=3).sum(dim=2)
        dv_bg_post = (K_rem * dv_bg_m + tr_dC - dv_sl_post.sum(dim=2)) / K_drop
        dv_bg = (v_bg * v_bg) * (a_q * a_q).mean(dim=-1) * (dv_bg_post + 1.0)
        dv_sl = (v_sl * v_sl) * (lam_q * lam_q).mean(dim=-1) * (dv_sl_post + 1.0)
        dv_sl = torch.where(v_sl >= v_bg[:, :, None] - 1e-12, dv_bg[:, :, None].expand_as(dv_sl), dv_sl)

        # Rescale output head weights/tangents for updated v_obs
        ratio = torch.sqrt(v_obs / v_next)
        m_k[:, :, :G * D] = (m_k[:, :, :G * D].view(E, K, G, D) * ratio[:, None, :, None]).reshape(E, K, G * D)
        m_k[:, :, G * D + H * D:] = (m_k[:, :, G * D + H * D:].view(E, K, G, H) * ratio[:, None, :, None]).reshape(E, K, G * H)
        u_k[:, :, :G * D] = (u_k[:, :, :G * D].view(E, K, G, D) * ratio[:, None, :, None]).reshape(E, K, G * D)
        u_k[:, :, G * D + H * D:] = (u_k[:, :, G * D + H * D:].view(E, K, G, H) * ratio[:, None, :, None]).reshape(E, K, G * H)
        v_obs = v_next
        t_mem += (time.perf_counter() - t_b)

    torch.cuda.synchronize()
    total_s = time.time() - t0
    q = L_err / L0_err
    q1 = q[0].mean(dim=1).cpu().numpy(); q2 = q[1].mean(dim=1).cpu().numpy()
    p1 = q[0, :, 17].cpu().numpy(); p2 = q[1, :, 17].cpu().numpy()
    se = lambda a: a.std(ddof=1) / math.sqrt(len(a))
    iqr = lambda a: f"{np.median(a):.4f}[{np.quantile(a,0.25):.4f},{np.quantile(a,0.75):.4f}]"
    l_end = float((w * l_cur).sum(dim=1).median().item())
    print(
        f"alike K={K} r={r:2d} l0={l0:5.0g} | "
        f"1st={q1.mean():.4f}±{se(q1):.4f} med={iqr(q1)} (pay {p1.mean():.3f}±{se(p1):.3f}) | "
        f"2nd={q2.mean():.4f}±{se(q2):.4f} med={iqr(q2)} (pay {p2.mean():.3f}±{se(p2):.3f}) | "
        f"NLL/t={nll[0].mean().item()/(T//2):+.2f}/{nll[1].mean().item()/(T//2):+.2f} | "
        f"pJ={p_J.median().item():.1e} pO={p_O.median().item():.1e} lB={mu_J.exp().median().item():.2g} rM={mu_O.exp().median().item():.2g} l={l_end:.2g} s17={v_obs[:,17].sqrt().median().item():.3f} | "
        f"ms/step(16env): fj={1e3*t_fj/T:.2f} mem={1e3*t_mem/T:.2f} tot={1e3*total_s/T:.2f} [{total_s:.1f}s]",
        flush=True,
    )


def bench_net_fwd_bwd(inp, an, H=64, n_iters=1000):
    """Exact wall-clock ms/step of the network's own scalar-loss forward+backward pass AND full G=18 Jacobian fj."""
    T, E, D = inp.shape
    G = an.shape[2]
    P = G * D + H * D + G * H
    fj, _ = make_fj(E, D, G, H)
    w_flat = torch.randn(E, P, device=DEV, dtype=DTYPE, requires_grad=True)
    x = inp[0]; y_t = an[0]
    # Warmup
    for _ in range(50):
        W0 = w_flat[:, :G * D].view(E, G, D)
        W1 = w_flat[:, G * D:G * D + H * D].view(E, H, D)
        W2 = w_flat[:, G * D + H * D:].view(E, G, H)
        h = torch.tanh(torch.bmm(W1, x[..., None])[..., 0])
        y = torch.bmm(W0, x[..., None])[..., 0] + torch.bmm(W2, h[..., None])[..., 0]
        loss = ((y - y_t) ** 2).sum()
        loss.backward()
        w_flat.grad = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n_iters):
        xi = inp[i % T]; yi = an[i % T]
        W0 = w_flat[:, :G * D].view(E, G, D)
        W1 = w_flat[:, G * D:G * D + H * D].view(E, H, D)
        W2 = w_flat[:, G * D + H * D:].view(E, G, H)
        h = torch.tanh(torch.bmm(W1, xi[..., None])[..., 0])
        y = torch.bmm(W0, xi[..., None])[..., 0] + torch.bmm(W2, h[..., None])[..., 0]
        loss = ((y - yi) ** 2).sum()
        loss.backward()
        w_flat.grad = None
    torch.cuda.synchronize()
    ms_fb = 1e3 * (time.perf_counter() - t0) / n_iters

    w_ng = w_flat.detach()
    for _ in range(50):
        fj(w_ng, x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n_iters):
        fj(w_ng, inp[i % T])
    torch.cuda.synchronize()
    ms_fj = 1e3 * (time.perf_counter() - t0) / n_iters
    print(f"BENCH (16 parallel lives, H={H}, P={P}, G={G}, CUDA): net_fwd+bwd={ms_fb:.3f} ms/step ({ms_fb/E:.4f} ms/row) | full_G18_Jacobian={ms_fj:.3f} ms/step ({ms_fj/E:.4f} ms/row)", flush=True)


if __name__ == "__main__":
    inp, an, mu, fin = load_hc()
    if sys.argv[1] == "bench":
        bench_net_fwd_bwd(inp, an, H=64)
    else:
        r_arg = int(sys.argv[1])
        l0_arg = float(sys.argv[2])
        run_hc_alike(inp, an, mu, fin, 64, r_arg, l0_arg, K=2)
