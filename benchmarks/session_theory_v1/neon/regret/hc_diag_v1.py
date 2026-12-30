"""HalfCheetah MSE-vs-NLL Refutation Protocol (82a15bfe) + Astra's 3 fixes (ee116296).
Tests lead's guess ("misses the network could learn from are booked as luck, so the write moves less"):
  - profile : Synchronized CUDA ms/step breakdown (fj / proj / branches / merge / eigh) over 200 turns.
  - k1      : Control — SAME script with K=1 and both rare explanations OFF (must reproduce .0969/.0660!).
  - j_only  : Rare change ONLY (K=2, branches {0, J}, exact 2-outcome simplex, no p_max/dlt_5/var_04!).
  - o_only  : Rare luck ONLY   (K=2, branches {0, O}, exact 2-outcome simplex, + Step 3 same-sign test!).
  - both    : Both {0, J, O}   (K=2, exact 3-outcome simplex + Astra's written-cov logdet + Step 3 test!).

Step 3 direct test on rows booked as luck (w_O > 0.5) in 2nd half (t in [T/2, T-200]):
  For each row t, finds the nearest similar later row t' in [t+5, t+200] AND [t+20, t+200] (skipping
  adjacent frames so stride-return similarity is tested, not contact duration!), plus unrelated t+100.
  Reports dominant-head same-sign rate, 18-head same-sign rate, pay-head same-sign rate, and cos(e_t, e_t').

Fixes from Astra (ee116296):
  1. Merge ranking uses exact written-covariance logdet: logdet(V_til) + K_rem*log(vbg_ij + al*(1-al)*dm_perp2/K_rem).
  2. Incremental sparse merge (only Cholesky on non-tiny active pairs, updating only merged row bi -> ~10x faster!).
  3. All profiling timers CUDA-synchronized.

CUDA, single-threaded CPU maths, seed 1. Usage: hc_diag_v1.py profile|k1|j_only|o_only|both [r=64] [l0=1.0]"""
import math
import sys
import time
import numpy as np
import torch

from net_belief_tang_v1 import load_hc, make_fj, DEV, DTYPE
from hc_switch_v1 import jeffreys_posterior_t, Q_NODES

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(5)
GH_Z = torch.tensor(_GH_X * math.sqrt(2.0), device=DEV, dtype=DTYPE)
GH_LOGW = torch.tensor(np.log(_GH_W / math.sqrt(math.pi)), device=DEV, dtype=DTYPE)


def logdet_spd_t(C, eye_d):
    L = torch.linalg.cholesky(C + 1e-12 * eye_d)
    return 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(dim=-1)


@torch.no_grad()
def run_hc_diag(
    inp, an, mu, fin, H, r, l0, mode="both",
    p0_birth=1e-2, l_big0=1.0, r_mul0=100.0, sig0_log=math.log(10.0),
    max_turns=None, sync_profile=False,
):
    use_J = mode in ("j_only", "both", "profile")
    use_O = mode in ("o_only", "both", "profile")
    K = 1 if mode == "k1" else 2
    n_br = 1 + int(use_J) + int(use_O)
    C3 = n_br * K

    T_full, E, D = inp.shape
    T = min(T_full, max_turns) if max_turns is not None else T_full
    G = an.shape[2]
    P = G * D + H * D + G * H
    K_drop = P - r
    K_rem = P - r - G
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

    # Exact simplex over active outcomes (NO p_max cap, NO 5.0 clip, NO 0.04 floor!)
    pJ_0 = float(p0_birth) if use_J else 0.0
    pO_0 = float(p0_birth) if use_O else 0.0
    p0_0 = 1.0 - pJ_0 - pO_0
    A_0 = torch.zeros(E, device=DEV, dtype=DTYPE)
    A_J = torch.zeros(E, device=DEV, dtype=DTYPE)
    A_O = torch.zeros(E, device=DEV, dtype=DTYPE)
    p_0 = torch.full((E,), p0_0, device=DEV, dtype=DTYPE)
    p_J = torch.full((E,), pJ_0, device=DEV, dtype=DTYPE)
    p_O = torch.full((E,), pO_0, device=DEV, dtype=DTYPE)

    muJ0 = math.log(float(l_big0)); muO0 = math.log(float(r_mul0)); var0 = float(sig0_log) ** 2
    mu_J = torch.full((E,), muJ0, device=DEV, dtype=DTYPE); sig_J = torch.full((E,), float(sig0_log), device=DEV, dtype=DTYPE)
    N_J = torch.zeros(E, device=DEV, dtype=DTYPE); M1_J = torch.zeros(E, device=DEV, dtype=DTYPE); M2_J = torch.zeros(E, device=DEV, dtype=DTYPE)
    mu_O = torch.full((E,), muO0, device=DEV, dtype=DTYPE); sig_O = torch.full((E,), float(sig0_log), device=DEV, dtype=DTYPE)
    N_O = torch.zeros(E, device=DEV, dtype=DTYPE); M1_O = torch.zeros(E, device=DEV, dtype=DTYPE); M2_O = torch.zeros(E, device=DEV, dtype=DTYPE)

    h_v = torch.zeros(E, G, device=DEV, dtype=DTYPE)
    b_v = torch.zeros(E, G, device=DEV, dtype=DTYPE)
    v_obs = torch.ones(E, G, device=DEV, dtype=DTYPE)

    L_err = torch.zeros(2, E, G, device=DEV, dtype=DTYPE)
    L_mix = torch.zeros(2, E, G, device=DEV, dtype=DTYPE)
    L_top = torch.zeros(2, E, G, device=DEV, dtype=DTYPE)
    L0_err = L_err.clone()
    nll = torch.zeros(2, E, device=DEV, dtype=DTYPE)
    dist_f_sum = torch.zeros(2, E, device=DEV, dtype=DTYPE)
    rel_J_sum = torch.zeros(2, E, device=DEV, dtype=DTYPE)
    w_min_sum = torch.zeros(2, E, device=DEV, dtype=DTYPE)

    # Step 3 storage for 2nd half (t >= T // 2)
    T2 = T - T // 2
    rec_x = torch.empty(T2, E, D, device=DEV, dtype=DTYPE) if use_O and not sync_profile else None
    rec_e = torch.empty(T2, E, G, device=DEV, dtype=DTYPE) if use_O and not sync_profile else None
    rec_wO = torch.empty(T2, E, device=DEV, dtype=DTYPE) if use_O and not sync_profile else None

    prof = {"fj": 0.0, "proj": 0.0, "branches": 0.0, "merge": 0.0, "eigh": 0.0}
    def tick():
        if sync_profile:
            torch.cuda.synchronize()
        return time.perf_counter()

    torch.cuda.synchronize()
    t_wall0 = time.perf_counter()

    # Branch offsets inside 0..C3-1
    off_J = K if use_J else -1
    off_O = (2 * K if use_J else K) if use_O else -1

    for t in range(T):
        x = inp[t]
        s_vec = torch.sqrt(v_obs)
        hf = int(t >= T // 2)

        t0 = tick()
        m_bar = (w[:, :, None] * m_k).sum(dim=1)
        y_bar, J_bar = fj(m_bar, x)
        t1 = tick()
        if sync_profile: prof["fj"] += t1 - t0

        e_bar_raw = an[t] - y_bar * s_vec
        e_norm = e_bar_raw / fin
        L_err[hf] += e_norm ** 2
        L0_err[hf] += ((an[t] - mu) / fin) ** 2

        # 1. Shared basis projection ONCE per turn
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
        if use_J:
            JJt = torch.bmm(J_til, J_til.transpose(1, 2))
            JJt = 0.5 * (JJt + JJt.transpose(1, 2))
        t2 = tick()
        if sync_profile: prof["proj"] += t2 - t1

        # 2. Branch priors & carried logit-tangents
        w_parts = [w * p_0[:, None]]
        dJ_parts = [dlt_J * p_0[:, None] - (p_J * (1.0 - p_J))[:, None] * w]
        dO_parts = [dlt_O * p_0[:, None] - (p_O * (1.0 - p_O))[:, None] * w]
        if use_J:
            w_parts.append(w * p_J[:, None])
            dJ_parts.append(dlt_J * p_J[:, None] + (p_J * (1.0 - p_J))[:, None] * w)
            dO_parts.append(dlt_O * p_J[:, None])
        if use_O:
            w_parts.append(w * p_O[:, None])
            dJ_parts.append(dlt_J * p_O[:, None])
            dO_parts.append(dlt_O * p_O[:, None] + (p_O * (1.0 - p_O))[:, None] * w)
        w_pr = torch.cat(w_parts, dim=1)
        dltJ_pr = torch.cat(dJ_parts, dim=1)
        dltO_pr = torch.cat(dO_parts, dim=1)

        if use_J:
            lq_J = mu_J[:, None] + sig_J[:, None] * GH_Z[None, :]
            q_J_g = torch.exp(lq_J.clamp(-14.0, 10.0))
        if use_O:
            lr_O = mu_O[:, None] + sig_O[:, None] * GH_Z[None, :]
            r_O_g = torch.exp(lr_O.clamp(-6.0, 14.0))

        log_L = torch.full((E, C3), -1e30, device=DEV, dtype=DTYPE)
        mc = torch.zeros(E, C3, P, device=DEV, dtype=DTYPE)
        C_til_c = torch.zeros(E, C3, r + G, r + G, device=DEV, dtype=DTYPE)
        v_bg_c = torch.zeros(E, C3, device=DEV, dtype=DTYPE)
        uc = torch.zeros(E, C3, P, device=DEV, dtype=DTYPE)
        dC_til_c = torch.zeros(E, C3, r + G, r + G, device=DEV, dtype=DTYPE)
        dv_bg_c = torch.zeros(E, C3, device=DEV, dtype=DTYPE)
        l_c = l_cur.repeat(1, n_br); ln_c = l_nodes.repeat(1, n_br, 1)
        hl_c = h_l.repeat(1, n_br); bl_c = b_l.repeat(1, n_br)
        g_v_c = torch.zeros(E, C3, G, device=DEV, dtype=DTYPE)
        C_v_c = torch.zeros(E, C3, G, device=DEV, dtype=DTYPE)
        el1_J_k = torch.zeros(E, K, device=DEV, dtype=DTYPE)
        el2_J_k = torch.zeros(E, K, device=DEV, dtype=DTYPE)
        el1_O_k = torch.zeros(E, K, device=DEV, dtype=DTYPE)
        el2_O_k = torch.zeros(E, K, device=DEV, dtype=DTYPE)

        yk_all = torch.empty(E, K, G, device=DEV, dtype=DTYPE)
        rel_J_step = torch.zeros(E, device=DEV, dtype=DTYPE)
        for kv in range(K):
            if K == 1:
                yk, Jk = y_bar, J_bar
            else:
                yk, Jk = fj(m_k[:, kv], x)
                rel_J_step += w[:, kv] * ((Jk - J_bar).norm(dim=(1, 2)) / Jk.norm(dim=(1, 2)).clamp(min=1e-12))
            yk_all[:, kv] = yk
            et = (an[t] - yk * s_vec) / s_vec
            D_pre = torch.cat([v_sl[:, kv], v_bg[:, kv:kv + 1].expand(E, G)], dim=1)
            dD_pre = torch.cat([dv_sl[:, kv], dv_bg[:, kv:kv + 1].expand(E, G)], dim=1)
            JD = J_til * D_pre[:, None, :]
            Bk = torch.bmm(JD, J_til.transpose(1, 2))
            Bk = 0.5 * (Bk + Bk.transpose(1, 2))

            # Branch 0 (normal)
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

            # Branch J (rare change)
            if use_J:
                ci = off_J + kv
                lp_Jg = torch.empty(E, 5, device=DEV, dtype=DTYPE)
                for qm in range(5):
                    Sq = St + q_J_g[:, qm, None, None] * JJt
                    Sq = 0.5 * (Sq + Sq.transpose(1, 2))
                    Lq = torch.linalg.cholesky(Sq + 1e-12 * eyeG)
                    ise_q = torch.cholesky_solve(et[..., None], Lq)[..., 0]
                    ld_q = 2.0 * torch.log(torch.diagonal(Lq, dim1=1, dim2=2)).sum(1)
                    lp_Jg[:, qm] = GH_LOGW[qm] - 0.5 * ((et * ise_q).sum(1) + ld_q)
                lmJ = lp_Jg.max(dim=1, keepdim=True).values
                zJ = torch.exp(lp_Jg - lmJ); sumJ = zJ.sum(dim=1).clamp(min=1e-300)
                log_L[:, ci] = lmJ[:, 0] + torch.log(sumJ)
                pi_J = zJ / sumJ[:, None]
                el1_J_k[:, kv] = (pi_J * lq_J).sum(dim=1)
                el2_J_k[:, kv] = (pi_J * (lq_J * lq_J)).sum(dim=1)

                q_hat = torch.exp(el1_J_k[:, kv].clamp(-12.0, 8.0))
                D_J = D_pre + q_hat[:, None]; JD_J = J_til * D_J[:, None, :]
                SJ = eyeG + torch.bmm(JD_J, J_til.transpose(1, 2)); SJ = 0.5 * (SJ + SJ.transpose(1, 2))
                LJ = torch.linalg.cholesky(SJ + 1e-12 * eyeG)
                invSJ_e = torch.cholesky_solve(et[..., None], LJ)[..., 0]
                invSJ_diag = torch.diagonal(torch.cholesky_solve(eyeG.expand(E, G, G), LJ), dim1=1, dim2=2)
                g_v_c[:, ci] = 0.5 * (invSJ_diag - invSJ_e * invSJ_e) / v_obs
                C_v_c[:, ci] = 0.25 * invSJ_diag * (invSJ_diag + invSJ_e * invSJ_e) / (v_obs * v_obs)
                KJ_til = torch.cholesky_solve(JD_J, LJ).transpose(1, 2)
                mc[:, ci] = m_k[:, kv] + torch.bmm(torch.bmm(KJ_til, et[..., None])[..., 0][:, None, :], U_til)[:, 0, :]
                C_til_J = torch.diag_embed(D_J) - torch.bmm(KJ_til, JD_J)
                C_til_c[:, ci] = 0.5 * (C_til_J + C_til_J.transpose(1, 2))
                v_bg_c[:, ci] = v_bg[:, kv] + q_hat
                uc[:, ci] = u_k[:, kv] - torch.bmm(torch.bmm(KJ_til, ju[..., None])[..., 0][:, None, :], U_til)[:, 0, :]
                MJ_c = eyeRG[None] - torch.bmm(KJ_til, J_til)
                dC_til_J = torch.bmm(MJ_c * dD_pre[:, None, :], MJ_c.transpose(1, 2))
                dC_til_c[:, ci] = 0.5 * (dC_til_J + dC_til_J.transpose(1, 2))
                dv_bg_c[:, ci] = dv_bg[:, kv]

            # Branch O (rare luck)
            if use_O:
                ci = off_O + kv
                lam_B, Q_B = torch.linalg.eigh(Bk)
                lam_B = lam_B.clamp(min=0.0)
                e_rot = torch.bmm(Q_B.transpose(1, 2), et[..., None])[..., 0]
                e_rot2 = e_rot * e_rot
                s_Og = 1.0 + r_O_g[:, None, :] + lam_B[:, :, None]
                lp_Og = GH_LOGW[None, :] - 0.5 * (torch.log(s_Og).sum(dim=1) + (e_rot2[:, :, None] / s_Og).sum(dim=1))
                lmO = lp_Og.max(dim=1, keepdim=True).values
                zO = torch.exp(lp_Og - lmO); sumO = zO.sum(dim=1).clamp(min=1e-300)
                log_L[:, ci] = lmO[:, 0] + torch.log(sumO)
                pi_O = zO / sumO[:, None]
                el1_O_k[:, kv] = (pi_O * lr_O).sum(dim=1)
                el2_O_k[:, kv] = (pi_O * (lr_O * lr_O)).sum(dim=1)

                r_hat = torch.exp(el1_O_k[:, kv].clamp(-4.0, 12.0))
                alpha_O = 1.0 + r_hat
                inv_lam_O = 1.0 / (alpha_O[:, None] + lam_B)
                invSO_e = torch.bmm(Q_B, (inv_lam_O * e_rot)[..., None])[..., 0]
                invSO_diag = (Q_B * Q_B * inv_lam_O[:, None, :]).sum(dim=2)
                g_v_c[:, ci] = 0.5 * alpha_O[:, None] * (invSO_diag - invSO_e * invSO_e) / v_obs
                C_v_c[:, ci] = 0.25 * (alpha_O[:, None] ** 2) * invSO_diag * (invSO_diag + invSO_e * invSO_e) / (v_obs * v_obs)
                QBt_JD = torch.bmm(Q_B.transpose(1, 2), JD)
                KO_til = torch.bmm(Q_B * inv_lam_O[:, None, :], QBt_JD).transpose(1, 2)
                mc[:, ci] = m_k[:, kv] + torch.bmm(torch.bmm(KO_til, et[..., None])[..., 0][:, None, :], U_til)[:, 0, :]
                C_til_O = torch.diag_embed(D_pre) - torch.bmm(KO_til, JD)
                C_til_c[:, ci] = 0.5 * (C_til_O + C_til_O.transpose(1, 2))
                v_bg_c[:, ci] = v_bg[:, kv]
                uc[:, ci] = u_k[:, kv] - torch.bmm(torch.bmm(KO_til, ju[..., None])[..., 0][:, None, :], U_til)[:, 0, :]
                MO_c = eyeRG[None] - torch.bmm(KO_til, J_til)
                dC_til_O = torch.bmm(MO_c * dD_pre[:, None, :], MO_c.transpose(1, 2))
                dC_til_c[:, ci] = 0.5 * (dC_til_O + dC_til_O.transpose(1, 2))
                dv_bg_c[:, ci] = dv_bg[:, kv]

        y_mix = (w[:, :, None] * yk_all).sum(dim=1)
        L_mix[hf] += ((an[t] - y_mix * s_vec) / fin) ** 2
        top_k = w.argmax(dim=1)
        y_top = yk_all[e_idx, top_k]
        L_top[hf] += ((an[t] - y_top * s_vec) / fin) ** 2
        if K >= 2:
            df_rms = (((yk_all[:, 0] - yk_all[:, 1]) * s_vec / fin) ** 2).mean(dim=1).sqrt()
            dist_f_sum[hf] += df_rms
            rel_J_sum[hf] += rel_J_step
            w_min_sum[hf] += w.min(dim=1).values

        live_c = w_pr > 1e-300
        lmax = torch.where(live_c, log_L, torch.full_like(log_L, -1e30)).max(dim=1, keepdim=True).values
        L_sc = torch.where(live_c, torch.exp(log_L - lmax), torch.zeros_like(log_L))
        Z = (w_pr * L_sc).sum(dim=1).clamp(min=1e-300)
        w_post = (w_pr * L_sc) / Z[:, None]
        log_Z_marg = lmax[:, 0] + torch.log(Z)
        nll[hf] += -log_Z_marg + 0.5 * torch.log(v_obs).sum(1)

        if rec_wO is not None and t >= T // 2:
            i2 = t - T // 2
            rec_x[i2] = x
            rec_e[i2] = e_norm
            rec_wO[i2] = w_post[:, off_O:off_O + K].sum(dim=1)

        # Exact simplex update (NO p_max cap, NO 5.0 clip, NO 0.04 floor!)
        dN_J = (dltJ_pr * L_sc).sum(dim=1) / Z if use_J else torch.zeros_like(p_J)
        dN_O = (dltO_pr * L_sc).sum(dim=1) / Z if use_O else torch.zeros_like(p_O)
        dltJ_post = (dltJ_pr * L_sc) / Z[:, None] - w_post * dN_J[:, None] if use_J else torch.zeros_like(w_post)
        dltO_post = (dltO_pr * L_sc) / Z[:, None] - w_post * dN_O[:, None] if use_O else torch.zeros_like(w_post)
        if use_J or use_O:
            weJ = (p_J + dN_J) if use_J else torch.zeros_like(p_J)
            weO = (p_O + dN_O) if use_O else torch.zeros_like(p_O)
            we0 = 1.0 - weJ - weO
            A_0 = (A_0 + we0).clamp(min=0.0)
            A_J = (A_J + weJ).clamp(min=0.0)
            A_O = (A_O + weO).clamp(min=0.0)
            S_s = 1.0 + A_0 + A_J + A_O
            p_0 = (p0_0 + A_0) / S_s
            p_J = (pJ_0 + A_J) / S_s if use_J else p_J
            p_O = (pO_0 + A_O) / S_s if use_O else p_O

        if use_J:
            w_J_ch = w_post[:, off_J:off_J + K]
            N_J = N_J + w_J_ch.sum(dim=1)
            M1_J = M1_J + (w_J_ch * el1_J_k).sum(dim=1)
            M2_J = M2_J + (w_J_ch * el2_J_k).sum(dim=1)
            mu_J = (muJ0 + M1_J) / (1.0 + N_J)
            sig_J = ((var0 + muJ0 * muJ0 + M2_J) / (1.0 + N_J) - mu_J * mu_J).clamp(min=1e-12).sqrt()
        if use_O:
            w_O_ch = w_post[:, off_O:off_O + K]
            N_O = N_O + w_O_ch.sum(dim=1)
            M1_O = M1_O + (w_O_ch * el1_O_k).sum(dim=1)
            M2_O = M2_O + (w_O_ch * el2_O_k).sum(dim=1)
            mu_O = (muO0 + M1_O) / (1.0 + N_O)
            sig_O = ((var0 + muO0 * muO0 + M2_O) / (1.0 + N_O) - mu_O * mu_O).clamp(min=1e-12).sqrt()

        g_v = (w_post[:, :, None] * g_v_c).sum(dim=1)
        C_v = (w_post[:, :, None] * C_v_c).sum(dim=1)
        h_v = h_v + C_v; b_v = b_v + C_v * v_obs - g_v
        has_v = h_v > 1e-12
        v_p, _ = jeffreys_posterior_t(b_v / h_v.clamp(min=1e-30), h_v)
        v_next = torch.where(has_v, v_p.clamp(min=1e-12), v_obs)
        t3 = tick()
        if sync_profile: prof["branches"] += t3 - t2

        # 3. FAST SPARSE INCREMENTAL MERGE using Astra's exact WRITTEN-COVARIANCE logdet!
        wc = w_post.clone(); dltJc = dltJ_post.clone(); dltOc = dltO_post.clone()
        if C3 > K:
            ld_c = logdet_spd_t(C_til_c, eyeRG) + K_rem * torch.log(v_bg_c.clamp(min=1e-12))
            active = torch.ones(E, C3, device=DEV, dtype=torch.bool)
            cost_mat = torch.full((E, C3, C3), float("inf"), device=DEV, dtype=DTYPE)

            wi0 = wc[:, pair_i]; wj0 = wc[:, pair_j]
            nz_e, nz_p = torch.nonzero((wi0 > 1e-16) & (wj0 > 1e-16), as_tuple=True)
            c_init = torch.zeros_like(wi0)
            if nz_e.numel() > 0:
                pi_n = pair_i[nz_p]; pj_n = pair_j[nz_p]
                w1 = wc[nz_e, pi_n]; w2 = wc[nz_e, pj_n]; w12 = w1 + w2; al = w1 / w12
                dm = mc[nz_e, pi_n] - mc[nz_e, pj_n]
                dm_til = torch.bmm(U_til[nz_e], dm[..., None])[..., 0]
                dm_perp2 = ((dm * dm).sum(dim=1) - (dm_til * dm_til).sum(dim=1)).clamp(min=0.0)
                vbg_w = (al * v_bg_c[nz_e, pi_n] + (1.0 - al) * v_bg_c[nz_e, pj_n] + al * (1.0 - al) * dm_perp2 / K_rem).clamp(min=1e-12)
                V_til = (
                    al[:, None, None] * C_til_c[nz_e, pi_n]
                    + (1.0 - al)[:, None, None] * C_til_c[nz_e, pj_n]
                    + (al * (1.0 - al))[:, None, None] * (dm_til[:, :, None] * dm_til[:, None, :])
                )
                ld_v = logdet_spd_t(V_til, eyeRG) + K_rem * torch.log(vbg_w)
                c_init[nz_e, nz_p] = (0.5 * (w12 * ld_v - w1 * ld_c[nz_e, pi_n] - w2 * ld_c[nz_e, pj_n])).clamp(min=0.0)
            cost_mat[:, pair_i, pair_j] = c_init

            for _ in range(C3 - K):
                fb = cost_mat.view(E, C3 * C3).argmin(dim=1)
                bi = fb // C3; bj = fb % C3
                w1 = wc[e_idx, bi]; w2 = wc[e_idx, bj]; w12 = w1 + w2
                a1 = torch.where(w12 > 1e-300, w1 / w12.clamp(min=1e-300), torch.full_like(w1, 0.5))
                a2 = 1.0 - a1
                dm_b = mc[e_idx, bi] - mc[e_idx, bj]
                dm_til_b = torch.bmm(U_til, dm_b[..., None])[..., 0]
                dm_perp2_b = ((dm_b * dm_b).sum(dim=1) - (dm_til_b * dm_til_b).sum(dim=1)).clamp(min=0.0)
                m12 = a1[:, None] * mc[e_idx, bi] + a2[:, None] * mc[e_idx, bj]
                C12 = a1[:, None, None] * C_til_c[e_idx, bi] + a2[:, None, None] * C_til_c[e_idx, bj] + (a1 * a2)[:, None, None] * (dm_til_b[:, :, None] * dm_til_b[:, None, :])
                C12 = 0.5 * (C12 + C12.transpose(1, 2))
                vbg12 = (a1 * v_bg_c[e_idx, bi] + a2 * v_bg_c[e_idx, bj] + (a1 * a2) * dm_perp2_b / K_rem).clamp(min=1e-12)

                wc[e_idx, bi] = w12; dltJc[e_idx, bi] += dltJc[e_idx, bj]; dltOc[e_idx, bi] += dltOc[e_idx, bj]
                mc[e_idx, bi] = m12; C_til_c[e_idx, bi] = C12; v_bg_c[e_idx, bi] = vbg12
                ld_c[e_idx, bi] = logdet_spd_t(C12, eyeRG) + K_rem * torch.log(vbg12)
                uc[e_idx, bi] = a1[:, None] * uc[e_idx, bi] + a2[:, None] * uc[e_idx, bj]
                dC_til_c[e_idx, bi] = a1[:, None, None] * dC_til_c[e_idx, bi] + a2[:, None, None] * dC_til_c[e_idx, bj]
                dv_bg_c[e_idx, bi] = a1 * dv_bg_c[e_idx, bi] + a2 * dv_bg_c[e_idx, bj]
                l_c[e_idx, bi] = a1 * l_c[e_idx, bi] + a2 * l_c[e_idx, bj]
                ln_c[e_idx, bi] = a1[:, None] * ln_c[e_idx, bi] + a2[:, None] * ln_c[e_idx, bj]
                hl_c[e_idx, bi] = a1 * hl_c[e_idx, bi] + a2 * hl_c[e_idx, bj]
                bl_c[e_idx, bi] = a1 * bl_c[e_idx, bi] + a2 * bl_c[e_idx, bj]
                active[e_idx, bj] = False; wc[e_idx, bj] = 0.0
                cost_mat[e_idx, bj, :] = float("inf"); cost_mat[e_idx, :, bj] = float("inf")

                w_bi = wc[e_idx, bi][:, None]
                upd = active.clone(); upd[e_idx, bi] = False
                bnz = (w_bi > 1e-16) & (wc > 1e-16)
                tn, tk = torch.nonzero(upd & (~bnz), as_tuple=True)
                if tn.numel() > 0:
                    tbi = bi[tn]
                    cost_mat[tn, torch.minimum(tbi, tk), torch.maximum(tbi, tk)] = 0.0
                un, uk = torch.nonzero(upd & bnz, as_tuple=True)
                if un.numel() > 0:
                    ubi = bi[un]; w1u = wc[un, ubi]; w2u = wc[un, uk]; w12u = w1u + w2u; alu = w1u / w12u
                    dmu = mc[un, ubi] - mc[un, uk]
                    dmt = torch.bmm(U_til[un], dmu[..., None])[..., 0]
                    dmp2 = ((dmu * dmu).sum(dim=1) - (dmt * dmt).sum(dim=1)).clamp(min=0.0)
                    vbg_u = (alu * v_bg_c[un, ubi] + (1.0 - alu) * v_bg_c[un, uk] + alu * (1.0 - alu) * dmp2 / K_rem).clamp(min=1e-12)
                    Vu = alu[:, None, None] * C_til_c[un, ubi] + (1.0 - alu)[:, None, None] * C_til_c[un, uk] + (alu * (1.0 - alu))[:, None, None] * (dmt[:, :, None] * dmt[:, None, :])
                    ld_vu = logdet_spd_t(Vu, eyeRG) + K_rem * torch.log(vbg_u)
                    cu = (0.5 * (w12u * ld_vu - w1u * ld_c[un, ubi] - w2u * ld_c[un, uk])).clamp(min=0.0)
                    cost_mat[un, torch.minimum(ubi, uk), torch.maximum(ubi, uk)] = cu

            idx_k = torch.argsort((~active).to(torch.int64), dim=1)[:, :K]
            w = wc.gather(1, idx_k); w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-300)
            dlt_J = dltJc.gather(1, idx_k); dlt_O = dltOc.gather(1, idx_k)
            idx_k_P = idx_k[:, :, None].expand(E, K, P)
            m_k = mc.gather(1, idx_k_P); u_k = uc.gather(1, idx_k_P)
            idx_k_M = idx_k[:, :, None, None].expand(E, K, r + G, r + G)
            C_til_k = C_til_c.gather(1, idx_k_M); dC_til_k = dC_til_c.gather(1, idx_k_M)
            v_bg_m = v_bg_c.gather(1, idx_k); dv_bg_m = dv_bg_c.gather(1, idx_k)
            l_cur = l_c.gather(1, idx_k); l_nodes = ln_c.gather(1, idx_k[:, :, None].expand(E, K, Q_NODES))
            h_l = hl_c.gather(1, idx_k); b_l = bl_c.gather(1, idx_k)
        else:
            w = wc; m_k = mc; u_k = uc; C_til_k = C_til_c; dC_til_k = dC_til_c
            v_bg_m = v_bg_c; dv_bg_m = dv_bg_c; l_cur = l_c; l_nodes = ln_c; h_l = hl_c; b_l = bl_c
        t4 = tick()
        if sync_profile: prof["merge"] += t4 - t3

        # 4. Shared eigendecomposition -> U_new, projection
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

        ratio = torch.sqrt(v_obs / v_next)
        m_k[:, :, :G * D] = (m_k[:, :, :G * D].view(E, K, G, D) * ratio[:, None, :, None]).reshape(E, K, G * D)
        m_k[:, :, G * D + H * D:] = (m_k[:, :, G * D + H * D:].view(E, K, G, H) * ratio[:, None, :, None]).reshape(E, K, G * H)
        u_k[:, :, :G * D] = (u_k[:, :, :G * D].view(E, K, G, D) * ratio[:, None, :, None]).reshape(E, K, G * D)
        u_k[:, :, G * D + H * D:] = (u_k[:, :, G * D + H * D:].view(E, K, G, H) * ratio[:, None, :, None]).reshape(E, K, G * H)
        v_obs = v_next
        t5 = tick()
        if sync_profile: prof["eigh"] += t5 - t4

    torch.cuda.synchronize()
    total_s = time.perf_counter() - t_wall0

    if sync_profile:
        print(f"SYNC PROFILE (mode={mode}, K={K}, r={r}, T={T}, 16 lives):", flush=True)
        for k_p, v_p in prof.items():
            print(f"  {k_p:10s}: {1e3*v_p/T:6.3f} ms/step ({1e3*v_p/(T*E):.4f} ms/row, {100*v_p/total_s:4.1f}%)", flush=True)
        print(f"  {'TOTAL':10s}: {1e3*total_s/T:6.3f} ms/step ({1e3*total_s/(T*E):.4f} ms/row) [net_fwd+bwd=0.330 ms/step = 0.0206 ms/row]", flush=True)
        return

    q = L_err / L0_err
    qm = L_mix / L0_err
    qt = L_top / L0_err
    q1 = q[0].mean(dim=1).cpu().numpy(); q2 = q[1].mean(dim=1).cpu().numpy()
    qm1 = qm[0].mean(dim=1).cpu().numpy(); qm2 = qm[1].mean(dim=1).cpu().numpy()
    qt1 = qt[0].mean(dim=1).cpu().numpy(); qt2 = qt[1].mean(dim=1).cpu().numpy()
    p1 = q[0, :, 17].cpu().numpy(); p2 = q[1, :, 17].cpu().numpy()
    se = lambda a: a.std(ddof=1) / math.sqrt(len(a))
    l_end = float((w * l_cur).sum(dim=1).median().item())
    hT = T // 2
    df1, df2 = dist_f_sum[0].mean().item() / hT, dist_f_sum[1].mean().item() / (T - hT)
    rJ1, rJ2 = rel_J_sum[0].mean().item() / hT, rel_J_sum[1].mean().item() / (T - hT)
    wm1, wm2 = w_min_sum[0].mean().item() / hT, w_min_sum[1].mean().item() / (T - hT)
    print(
        f"HC_DIAG {mode:6s} E={E:2d} K={K} r={r:2d} l0={l0:5.0g} | "
        f"1st: avgW={q1.mean():.4f}±{se(q1):.4f} mixF={qm1.mean():.4f}±{se(qm1):.4f} topK={qt1.mean():.4f}±{se(qt1):.4f} (pay {p1.mean():.3f}) | "
        f"2nd: avgW={q2.mean():.4f}±{se(q2):.4f} mixF={qm2.mean():.4f}±{se(qm2):.4f} topK={qt2.mean():.4f}±{se(qt2):.4f} (pay {p2.mean():.3f}) | "
        f"NLL/t={nll[0].mean().item()/hT:+.2f}/{nll[1].mean().item()/(T-hT):+.2f} | "
        f"distF={df1:.3f}/{df2:.3f} relJ={rJ1:.3f}/{rJ2:.3f} wMin={wm1:.3f}/{wm2:.3f} | "
        f"pJ={p_J.median().item():.1e}(fJ={N_J.median().item()/T:.3f}) pO={p_O.median().item():.1e}(fO={N_O.median().item()/T:.3f}) lB={mu_J.exp().median().item():.2g} rM={mu_O.exp().median().item():.2g} l={l_end:.2g} s17={v_obs[:,17].sqrt().median().item():.3f} | "
        f"tot={1e3*total_s/T:.2f}ms/step ({1e3*total_s/(T*E):.3f}ms/row) [{total_s:.1f}s]",
        flush=True,
    )
    if E == 16 and mode == "k1":
        print(
            f"  [first 8 lives subset]: 1st={q1[:8].mean():.4f}±{se(q1[:8]):.4f} | 2nd={q2[:8].mean():.4f}±{se(q2[:8]):.4f} | "
            f"NLL/t={nll[0,:8].mean().item()/(T//2):+.2f}/{nll[1,:8].mean().item()/(T//2):+.2f}",
            flush=True,
        )

    # Step 3: Direct learnability test on rows booked as luck (w_O > 0.5) vs normal (w_O < 0.1)!
    if rec_wO is not None:
        X_n = rec_x / rec_x.norm(dim=2, keepdim=True).clamp(min=1e-12)   # (T2, E, D)
        E_r = rec_e                                                      # (T2, E, G)
        E_n = E_r / E_r.norm(dim=2, keepdim=True).clamp(min=1e-12)
        T_eval = T2 - 200
        # Compute similarity matrix per life: S[e, t, tau] = x_t . x_tau
        X_e = X_n.permute(1, 0, 2)                                       # (E, T2, D)
        Sim = torch.bmm(X_e, X_e.transpose(1, 2))                        # (E, T2, T2)
        wO_e = rec_wO[:T_eval].T                                         # (E, T_eval)
        is_luck = wO_e > 0.5
        is_norm = wO_e < 0.1
        print(f"  STEP 3 LEARNABILITY (2nd half, {T_eval*E} rows: luck(wO>.5)={int(is_luck.sum())} [{100*is_luck.float().mean():.1f}%], norm(wO<.1)={int(is_norm.sum())}):", flush=True)
        for lag_name, d_min, d_max in (("next_sim[+5..+200]", 5, 200), ("next_sim[+20..+200]", 20, 200), ("unrelated[+100]", 100, 101)):
            idx_t = torch.arange(T_eval, device=DEV)
            # Extract best matching future turn t' in [t + d_min, t + d_max)
            best_sim = torch.full((E, T_eval), -2.0, device=DEV, dtype=DTYPE)
            best_tp = torch.zeros((E, T_eval), device=DEV, dtype=torch.long)
            for dt in range(d_min, d_max):
                s_dt = Sim[:, idx_t, idx_t + dt]
                better = s_dt > best_sim
                best_sim = torch.where(better, s_dt, best_sim)
                best_tp = torch.where(better, idx_t[None, :] + dt, best_tp)
            # Gather e_t and e_{t'}
            et0 = E_r[:T_eval].permute(1, 0, 2)                          # (E, T_eval, G)
            et1 = E_r.permute(1, 0, 2).gather(1, best_tp[:, :, None].expand(E, T_eval, G))
            en0 = E_n[:T_eval].permute(1, 0, 2)
            en1 = E_n.permute(1, 0, 2).gather(1, best_tp[:, :, None].expand(E, T_eval, G))
            cos_e = (en0 * en1).sum(dim=2)                               # (E, T_eval)
            # Dominant error head at turn t
            g_dom = et0.abs().argmax(dim=2)                              # (E, T_eval)
            same_dom = ((et0.gather(2, g_dom[:, :, None])[..., 0] * et1.gather(2, g_dom[:, :, None])[..., 0]) > 0).float()
            same_all = ((et0 * et1) > 0).float().mean(dim=2)
            same_pay = ((et0[:, :, 17] * et1[:, :, 17]) > 0).float()
            for grp_nm, msk in (("LUCK(wO>.5)", is_luck), ("NORM(wO<.1)", is_norm)):
                if msk.sum() > 0:
                    print(
                        f"    {lag_name:20s} {grp_nm:11s} | mean_cosX={best_sim[msk].mean():.3f} "
                        f"| same_sign(dom={100*same_dom[msk].mean():.1f}%, all18={100*same_all[msk].mean():.1f}%, pay={100*same_pay[msk].mean():.1f}%) "
                        f"| cos(e_t,e_t')={cos_e[msk].mean():+.3f}",
                        flush=True,
                    )


if __name__ == "__main__":
    mode = sys.argv[1]
    r_arg = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    l0_arg = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    e_arg = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    inp, an, mu, fin = load_hc()
    if e_arg < inp.shape[1]:
        inp = inp[:, :e_arg].contiguous()
        an = an[:, :e_arg].contiguous()
        if mu.ndim >= 1 and mu.shape[0] == 16:
            mu = mu[:e_arg].contiguous()
        if fin.ndim >= 1 and fin.shape[0] == 16:
            fin = fin[:e_arg].contiguous()
    if mode == "profile":
        run_hc_diag(inp, an, mu, fin, 64, r_arg, l0_arg, mode="profile", max_turns=200, sync_profile=True)
    else:
        run_hc_diag(inp, an, mu, fin, 64, r_arg, l0_arg, mode=mode)
