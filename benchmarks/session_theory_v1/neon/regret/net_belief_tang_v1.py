"""Part 3b (3be88a42): Forecast-score tangent memory rule on real HalfCheetah rows (H=64, answers unscaled, r=0/18/64).
No floor, no window, no hand-set rate; strictly one causal pass.
Tests two causal variants derived from the ONE Gaussian log-predictive forecast score L_t = 0.5*(e' S^{-1} e + log det S):
  - tang_1s : ONE shared luck s^2 and ONE change d, carrying two P-vectors (u_d, u_s) + r+1 eigenvalue tangents each,
              with exact Fisher/observed curvature H_t + Jeffreys metric transport on log d.
  - tang_Gs : PER-ANSWER luck s_1^2..s_G^2 from the SAME forecast score (diagonal score dL/d(log s_g^2) = 0.5*(1 - e_tilde_g (S_tilde^{-1} e_tilde)_g)),
              dimensionless head coordinates (W0_g/s_g, W2_g/s_g) preserving f(x) continuously as s_g updates,
              and ONE dimensionless change rate l = d/s^2 with one tangent vector u_l.
Usage: net_belief_tang_v1.py r [1s|Gs|both]"""
import sys
import time
import numpy as np
import torch

DEV = torch.device("cuda")
DTYPE = torch.float64


def load_hc():
    T = 6000
    f = np.load("benchmarks/sepclip_stream_ac_v1/mechanism_diagnostic_records.npz")
    X, Ac, Rw = (f[k].astype(float) for k in ("x", "native", "reward"))
    end = (f["term"] + f["trunc"]) > 0
    E, D, G = X.shape[1], 24, 18
    inp = np.zeros((T, E, D))
    an = np.zeros((T, E, G))
    for e in range(E):
        i = np.flatnonzero(~end[:-1, e])[:T]
        inp[:, e] = np.concatenate([X[i, e], Ac[i, e], np.ones((T, 1))], 1)
        an[:, e] = np.concatenate([X[i + 1, e] - X[i, e], Rw[i, e, None]], 1)
    tt = lambda q: torch.as_tensor(q, device=DEV, dtype=DTYPE)
    return tt(inp) / D**0.5, tt(an), tt(an.mean(0)), tt(an.std(0))


def make_fj(E, D, G, H):
    eyeG = torch.eye(G, device=DEV, dtype=DTYPE)

    def fj(m, x):
        W0 = m[:, :G * D].view(E, G, D)
        y = (W0 @ x[..., None])[..., 0]
        Js = [torch.einsum("gk,ei->egki", eyeG, x).reshape(E, G, G * D)]
        if H:
            W1 = m[:, G * D:G * D + H * D].view(E, H, D)
            W2 = m[:, G * D + H * D:].view(E, G, H)
            h = torch.tanh((W1 @ x[..., None])[..., 0])
            y = y + (W2 @ h[..., None])[..., 0] / H**0.5
            Js += [
                ((W2 * (1 - h * h)[:, None])[..., None] * x[:, None, None] / H**0.5).reshape(E, G, H * D),
                torch.einsum("gk,ei->egki", eyeG, h / H**0.5).reshape(E, G, G * H),
            ]
        return y, torch.cat(Js, 2)

    return fj, eyeG


@torch.no_grad()
def run_tang_1s(inp, an, mu, fin, H, r):
    t0 = time.time()
    T, E, D = inp.shape
    G = an.shape[2]
    P = G * D + H * D + G * H
    K_drop = P - r
    fj, eyeG = make_fj(E, D, G, H)

    torch.manual_seed(1)
    m = torch.zeros(E, P, device=DEV, dtype=DTYPE)
    if H:
        m[:, G * D:G * D + H * D] = torch.randn(H * D, device=DEV, dtype=DTYPE)
    B = torch.zeros(E, r, P, device=DEV, dtype=DTYPE)
    a = torch.ones(E, device=DEV, dtype=DTYPE)

    # Forecast-score tangent state: psi = [log d, log s^2] starting neutrally at (0, 0) -> d=1, s2=1
    psi = torch.zeros(E, 2, device=DEV, dtype=DTYPE)
    I_2 = torch.eye(2, device=DEV, dtype=DTYPE)
    H_psi = I_2[None].expand(E, 2, 2).clone()
    u_d = torch.zeros(E, P, device=DEV, dtype=DTYPE)
    u_s = torch.zeros(E, P, device=DEV, dtype=DTYPE)
    da_d = torch.zeros(E, device=DEV, dtype=DTYPE)
    da_s = torch.zeros(E, device=DEV, dtype=DTYPE)
    dlam_d = torch.zeros(E, r, device=DEV, dtype=DTYPE)
    dlam_s = torch.zeros(E, r, device=DEV, dtype=DTYPE)

    L = torch.zeros(2, E, G, device=DEV, dtype=DTYPE)
    L0 = L.clone()

    for t in range(T):
        x = inp[t]
        y, J = fj(m, x)
        e = an[t] - y
        hf = int(t >= T // 2)
        L[hf] += (e / fin) ** 2
        L0[hf] += ((an[t] - mu) / fin) ** 2

        d_cur = torch.exp(psi[:, 0])
        s2_cur = torch.exp(psi[:, 1])
        inv_s2 = 1.0 / s2_cur

        # Predictive covariance S_t = s2 I + J C_{t-1} J' and dS_d, dS_s
        JJ = torch.bmm(J, J.transpose(1, 2))  # (E, G, G)
        if r > 0:
            bnorm2 = (B * B).sum(2)           # (E, r)
            lam_old = a[:, None] + bnorm2     # (E, r)
            JB = torch.bmm(J, B.transpose(1, 2))  # (E, G, r)
            inv_alam = 1.0 / (a[:, None] * lam_old)
            S_t = s2_cur[:, None, None] * eyeG + JJ / a[:, None, None] - torch.bmm(JB * inv_alam[:, None, :], JB.transpose(1, 2))
            active = bnorm2 > 1e-18
            inv_b2 = torch.where(active, 1.0 / bnorm2.clamp(min=1e-18), torch.zeros_like(bnorm2))
            c_d = (-dlam_d / (lam_old * lam_old) + (da_d / (a * a))[:, None]) * inv_b2
            c_s = (-dlam_s / (lam_old * lam_old) + (da_s / (a * a))[:, None]) * inv_b2
            dS_d = -(da_d / (a * a))[:, None, None] * JJ + torch.bmm(JB * c_d[:, None, :], JB.transpose(1, 2))
            dS_s = s2_cur[:, None, None] * eyeG - (da_s / (a * a))[:, None, None] * JJ + torch.bmm(JB * c_s[:, None, :], JB.transpose(1, 2))
        else:
            S_t = s2_cur[:, None, None] * eyeG + JJ / a[:, None, None]
            dS_d = -(da_d / (a * a))[:, None, None] * JJ
            dS_s = s2_cur[:, None, None] * eyeG - (da_s / (a * a))[:, None, None] * JJ

        # Symmetrize + Cholesky of S_t (G x G)
        S_t = 0.5 * (S_t + S_t.transpose(1, 2))
        Ls = torch.linalg.cholesky(S_t + 1e-12 * s2_cur[:, None, None] * eyeG)
        invS_e = torch.cholesky_solve(e[..., None], Ls)[..., 0]            # (E, G)
        invS_dSd = torch.cholesky_solve(dS_d, Ls)                          # (E, G, G)
        invS_dSs = torch.cholesky_solve(dS_s, Ls)                          # (E, G, G)

        ju_d = torch.bmm(J, u_d[..., None])[..., 0]                        # (E, G)
        ju_s = torch.bmm(J, u_s[..., None])[..., 0]                        # (E, G)
        invS_jud = torch.cholesky_solve(ju_d[..., None], Ls)[..., 0]
        invS_jus = torch.cholesky_solve(ju_s[..., None], Ls)[..., 0]

        tr_d = torch.diagonal(invS_dSd, dim1=1, dim2=2).sum(1)
        tr_s = torch.diagonal(invS_dSs, dim1=1, dim2=2).sum(1)
        ve_dSd_ve = (invS_e * torch.bmm(dS_d, invS_e[..., None])[..., 0]).sum(1)
        ve_dSs_ve = (invS_e * torch.bmm(dS_s, invS_e[..., None])[..., 0]).sum(1)

        g_d = -(invS_e * ju_d).sum(1) + 0.5 * (tr_d - ve_dSd_ve)
        g_s = -(invS_e * ju_s).sum(1) + 0.5 * (tr_s - ve_dSs_ve)
        g_psi = torch.stack([g_d, g_s], dim=1)

        # Exact PSD Fisher/observed curvature C_t = 0.5*(1 + z2)*F_t
        z2 = (e * invS_e).sum(1) / G
        F00 = (ju_d * invS_jud).sum(1) + 0.5 * (invS_dSd * invS_dSd.transpose(1, 2)).sum((1, 2))
        F01 = (ju_d * invS_jus).sum(1) + 0.5 * (invS_dSd * invS_dSs.transpose(1, 2)).sum((1, 2))
        F11 = (ju_s * invS_jus).sum(1) + 0.5 * (invS_dSs * invS_dSs.transpose(1, 2)).sum((1, 2))
        F_t = torch.stack([torch.stack([F00, F01], dim=1), torch.stack([F01, F11], dim=1)], dim=1)
        C_t = (0.5 * (1.0 + z2))[:, None, None] * F_t

        # Exact A^+ update & Woodbury mean step
        J_s = J * torch.sqrt(inv_s2)[:, None, None]
        N_ = torch.cat([B, J_s], dim=1) if r > 0 else J_s
        w, Q = torch.linalg.eigh(torch.bmm(N_, N_.transpose(1, 2)))
        w = w.clamp(min=0.0)
        R_rot = torch.bmm(Q.transpose(1, 2), N_)
        al = a[:, None]

        def apply_Aplus_inv(vec):
            Rv = torch.bmm(R_rot, vec[..., None])[..., 0]
            c_ = Rv / (al * (al + w))
            return vec / al - torch.bmm(c_[:, None, :], R_rot)[:, 0, :]

        g_m = torch.bmm(J.transpose(1, 2), (e * inv_s2[:, None])[..., None])[..., 0]
        dm = apply_Aplus_inv(g_m)
        e_post = e - torch.bmm(J, dm[..., None])[..., 0]

        def apply_dA_old(da_p, dlam_p, vec):
            res = da_p[:, None] * vec
            if r > 0:
                bv = torch.bmm(B, vec[..., None])[..., 0]
                coef = (dlam_p - da_p[:, None]) * inv_b2
                res = res + torch.bmm((coef * bv)[:, None, :], B)[:, 0, :]
            return res

        rhs_d = -torch.bmm(J.transpose(1, 2), (ju_d * inv_s2[:, None])[..., None])[..., 0] - apply_dA_old(da_d, dlam_d, dm)
        rhs_s = -torch.bmm(J.transpose(1, 2), ((ju_s + e_post) * inv_s2[:, None])[..., None])[..., 0] - apply_dA_old(da_s, dlam_s, dm)
        u_d = u_d + apply_Aplus_inv(rhs_d)
        u_s = u_s + apply_Aplus_inv(rhs_s)

        # Hellmann-Feynman eigenvalue tangents
        if r > 0:
            Q_old = Q[:, :r, :]
            Q_new = Q[:, r:, :]
            Q2_old = Q_old * Q_old
            Q2_new = (Q_new * Q_new).sum(1)
            rat_d = (dlam_d - da_d[:, None]) * inv_b2
            rat_s = (dlam_s - da_s[:, None]) * inv_b2
            dmu_d = da_d[:, None] + w * (rat_d[:, :, None] * Q2_old).sum(1)
            dmu_s = da_s[:, None] + w * (rat_s[:, :, None] * Q2_old).sum(1) - w * Q2_new
        else:
            dmu_d = da_d[:, None].expand_as(w)
            dmu_s = da_s[:, None] - w

        # Harmonic drop + drift d_cur
        mu_all = al + w
        mu_low = mu_all[:, :G]
        v_post = ((K_drop - G) / a + (1.0 / mu_low).sum(1)) / K_drop
        a_new = 1.0 / (v_post + d_cur)
        if r > 0:
            mu_top = mu_all[:, G:]
            lam_new = 1.0 / (1.0 / mu_top + d_cur[:, None])
            w_top = w[:, G:]
            B = R_rot[:, G:] * torch.sqrt((lam_new - a_new[:, None]).clamp(min=0.0) / w_top.clamp(min=1e-18))[..., None]

        # Propagate eigenvalue tangents
        dv_d = -((K_drop - G) * da_d / (a * a) + (dmu_d[:, :G] / (mu_low * mu_low)).sum(1)) / K_drop
        dv_s = -((K_drop - G) * da_s / (a * a) + (dmu_s[:, :G] / (mu_low * mu_low)).sum(1)) / K_drop
        da_d = -(a_new * a_new) * (dv_d + d_cur)
        da_s = -(a_new * a_new) * dv_s
        if r > 0:
            dlam_d = (lam_new * lam_new) * (dmu_d[:, G:] / (mu_top * mu_top) - d_cur[:, None])
            dlam_s = (lam_new * lam_new) * (dmu_s[:, G:] / (mu_top * mu_top))
            clamped = lam_new <= a_new[:, None] + 1e-15
            dlam_d = torch.where(clamped, da_d[:, None].expand_as(dlam_d), dlam_d)
            dlam_s = torch.where(clamped, da_s[:, None].expand_as(dlam_s), dlam_s)

        a = a_new
        m = m + dm

        # Update psi = [log d, log s^2] with Jeffreys curvature transport on log d
        H_psi = H_psi + C_t
        dpsi = torch.linalg.solve(H_psi, g_psi[..., None])[..., 0]
        psi_new = (psi - dpsi).clamp(min=-30.0, max=30.0)
        d_eta = psi_new[:, 0] - psi[:, 0]
        j_tr = torch.exp(0.25 * d_eta)  # Jeffreys metric transport (F_{eta,eta} ~ sqrt(d) = e^{eta/2})
        H_psi[:, 0, 0] *= j_tr * j_tr
        H_psi[:, 0, 1] *= j_tr
        H_psi[:, 1, 0] *= j_tr
        psi = psi_new

    q = L / L0
    d_fin = torch.exp(psi[:, 0])
    s2_fin = torch.exp(psi[:, 1])
    print(
        f"tang_1s H={H} r={r:2d}: "
        + " ".join(f"{k} half {q[i].mean():.4f}±{q[i].mean(1).std()/4:.4f} (med {q[i].mean(1).median():.4f}, pay {q[i,:,17].mean():.3f})" for i, k in enumerate(("first", "second")))
        + f" | d={d_fin.median():.2g} s2={s2_fin.median():.2g} a={a.median():.3g} [{time.time()-t0:.1f}s]",
        flush=True,
    )


@torch.no_grad()
def run_tang_Gs(inp, an, mu, fin, H, r):
    """Per-answer luck s_1^2..s_G^2 from the SAME forecast score, dimensionless head coordinates (W0_g/s_g, W2_g/s_g),
    and ONE dimensionless change ratio l = d/s^2 with one tangent vector u_l."""
    t0 = time.time()
    T, E, D = inp.shape
    G = an.shape[2]
    P = G * D + H * D + G * H
    K_drop = P - r
    fj, eyeG = make_fj(E, D, G, H)

    torch.manual_seed(1)
    m = torch.zeros(E, P, device=DEV, dtype=DTYPE)  # stores dimensionless [W0/s, W1, W2/s]
    if H:
        m[:, G * D:G * D + H * D] = torch.randn(H * D, device=DEV, dtype=DTYPE)
    B = torch.zeros(E, r, P, device=DEV, dtype=DTYPE)
    a = torch.ones(E, device=DEV, dtype=DTYPE)

    # Dimensionless log-change eta = log(l) (start 0 -> l=1) and per-answer log-luck zeta_g = log(s_g^2) (start 0 -> s_g=1)
    eta = torch.zeros(E, device=DEV, dtype=DTYPE)
    H_eta = torch.ones(E, device=DEV, dtype=DTYPE)
    zeta = torch.zeros(E, G, device=DEV, dtype=DTYPE)
    H_zeta = torch.ones(E, G, device=DEV, dtype=DTYPE)

    u_l = torch.zeros(E, P, device=DEV, dtype=DTYPE)
    da_l = torch.zeros(E, device=DEV, dtype=DTYPE)
    dlam_l = torch.zeros(E, r, device=DEV, dtype=DTYPE)

    L = torch.zeros(2, E, G, device=DEV, dtype=DTYPE)
    L0 = L.clone()

    for t in range(T):
        x = inp[t]
        s_vec = torch.exp(0.5 * zeta)  # (E, G) causal per-answer luck sd s_g
        yt, Jt = fj(m, x)              # dimensionless prediction yt and Jacobian Jt (unit noise R_tilde = I_G!)
        y_raw = yt * s_vec
        e_raw = an[t] - y_raw
        et = e_raw / s_vec             # whitened miss (E, G)

        hf = int(t >= T // 2)
        L[hf] += (e_raw / fin) ** 2
        L0[hf] += ((an[t] - mu) / fin) ** 2

        l_cur = torch.exp(eta)

        # Dimensionless predictive covariance S_tilde = I_G + Jt C_{t-1} Jt' and dS_l
        JJ = torch.bmm(Jt, Jt.transpose(1, 2))
        if r > 0:
            bnorm2 = (B * B).sum(2)
            lam_old = a[:, None] + bnorm2
            JB = torch.bmm(Jt, B.transpose(1, 2))
            inv_alam = 1.0 / (a[:, None] * lam_old)
            St = eyeG + JJ / a[:, None, None] - torch.bmm(JB * inv_alam[:, None, :], JB.transpose(1, 2))
            active = bnorm2 > 1e-18
            inv_b2 = torch.where(active, 1.0 / bnorm2.clamp(min=1e-18), torch.zeros_like(bnorm2))
            c_l = (-dlam_l / (lam_old * lam_old) + (da_l / (a * a))[:, None]) * inv_b2
            dSt_l = -(da_l / (a * a))[:, None, None] * JJ + torch.bmm(JB * c_l[:, None, :], JB.transpose(1, 2))
        else:
            St = eyeG + JJ / a[:, None, None]
            dSt_l = -(da_l / (a * a))[:, None, None] * JJ

        St = 0.5 * (St + St.transpose(1, 2))
        Ls = torch.linalg.cholesky(St + 1e-12 * eyeG)
        invS_e = torch.cholesky_solve(et[..., None], Ls)[..., 0]            # (E, G)
        invS_dSl = torch.cholesky_solve(dSt_l, Ls)                          # (E, G, G)
        invS_diag = torch.diagonal(torch.cholesky_solve(eyeG.expand(E, G, G), Ls), dim1=1, dim2=2)  # (E, G)
        St_diag = torch.diagonal(St, dim1=1, dim2=2)                        # (E, G)

        ju_l = torch.bmm(Jt, u_l[..., None])[..., 0]
        invS_jul = torch.cholesky_solve(ju_l[..., None], Ls)[..., 0]

        tr_l = torch.diagonal(invS_dSl, dim1=1, dim2=2).sum(1)
        ve_dSl_ve = (invS_e * torch.bmm(dSt_l, invS_e[..., None])[..., 0]).sum(1)

        # 1) Score gradient & curvature for dimensionless log-change eta = log(l)
        g_eta = -(invS_e * ju_l).sum(1) + 0.5 * (tr_l - ve_dSl_ve)
        z2 = (et * invS_e).sum(1) / G
        F_eta = (ju_l * invS_jul).sum(1) + 0.5 * (invS_dSl * invS_dSl.transpose(1, 2)).sum((1, 2))
        C_eta = 0.5 * (1.0 + z2) * F_eta

        # 2) Score gradient & PSD curvature for per-answer log-luck zeta_g = log(s_g^2) from SAME L_t
        # dL/dzeta_g = 0.5 * (1 - et_g * (St^{-1} et)_g), E = 0 at truth!
        g_zeta = 0.5 * (1.0 - et * invS_e)
        C_zeta = 0.25 * (1.0 + St_diag * invS_diag + (et * et) * invS_diag)

        # Exact A^+ update & Woodbury mean step in dimensionless coordinates (unit noise)
        N_ = torch.cat([B, Jt], dim=1) if r > 0 else Jt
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

        # Exact tangent propagation for u_l
        res_dA = da_l[:, None] * dm
        if r > 0:
            bv = torch.bmm(B, dm[..., None])[..., 0]
            coef = (dlam_l - da_l[:, None]) * inv_b2
            res_dA = res_dA + torch.bmm((coef * bv)[:, None, :], B)[:, 0, :]
        rhs_l = -torch.bmm(Jt.transpose(1, 2), ju_l[..., None])[..., 0] - res_dA
        u_l = u_l + apply_Aplus_inv(rhs_l)

        # Hellmann-Feynman eigenvalue tangents
        if r > 0:
            Q_old = Q[:, :r, :]
            Q2_old = Q_old * Q_old
            rat_l = (dlam_l - da_l[:, None]) * inv_b2
            dmu_l = da_l[:, None] + w * (rat_l[:, :, None] * Q2_old).sum(1)
        else:
            dmu_l = da_l[:, None].expand_as(w)

        # Harmonic drop + dimensionless drift l_cur
        mu_all = al + w
        mu_low = mu_all[:, :G]
        v_post = ((K_drop - G) / a + (1.0 / mu_low).sum(1)) / K_drop
        a_new = 1.0 / (v_post + l_cur)
        if r > 0:
            mu_top = mu_all[:, G:]
            lam_new = 1.0 / (1.0 / mu_top + l_cur[:, None])
            w_top = w[:, G:]
            B = R_rot[:, G:] * torch.sqrt((lam_new - a_new[:, None]).clamp(min=0.0) / w_top.clamp(min=1e-18))[..., None]

        dv_l = -((K_drop - G) * da_l / (a * a) + (dmu_l[:, :G] / (mu_low * mu_low)).sum(1)) / K_drop
        da_l = -(a_new * a_new) * (dv_l + l_cur)
        if r > 0:
            dlam_l = (lam_new * lam_new) * (dmu_l[:, G:] / (mu_top * mu_top) - l_cur[:, None])
            clamped = lam_new <= a_new[:, None] + 1e-15
            dlam_l = torch.where(clamped, da_l[:, None].expand_as(dlam_l), dlam_l)

        a = a_new
        m = m + dm

        # Update eta = log(l) with Jeffreys transport
        H_eta = H_eta + C_eta
        d_eta = g_eta / H_eta
        eta_new = (eta - d_eta).clamp(min=-30.0, max=30.0)
        H_eta = H_eta * torch.exp(0.5 * (eta_new - eta))
        eta = eta_new

        # Update per-answer zeta_g = log(s_g^2) and continuously rescale head weights (W0_g, W2_g) so y_raw is unchanged!
        H_zeta = H_zeta + C_zeta
        zeta_new = (zeta - g_zeta / H_zeta).clamp(min=-30.0, max=30.0)
        ratio = torch.exp(0.5 * (zeta - zeta_new))  # s_old / s_new (E, G)
        m[:, :G * D] = (m[:, :G * D].view(E, G, D) * ratio[:, :, None]).reshape(E, G * D)
        u_l[:, :G * D] = (u_l[:, :G * D].view(E, G, D) * ratio[:, :, None]).reshape(E, G * D)
        if H:
            m[:, G * D + H * D:] = (m[:, G * D + H * D:].view(E, G, H) * ratio[:, :, None]).reshape(E, G * H)
            u_l[:, G * D + H * D:] = (u_l[:, G * D + H * D:].view(E, G, H) * ratio[:, :, None]).reshape(E, G * H)
        zeta = zeta_new

    q = L / L0
    l_fin = torch.exp(eta)
    s_fin = torch.exp(0.5 * zeta)
    print(
        f"tang_Gs H={H} r={r:2d}: "
        + " ".join(f"{k} half {q[i].mean():.4f}±{q[i].mean(1).std()/4:.4f} (med {q[i].mean(1).median():.4f}, pay {q[i,:,17].mean():.3f})" for i, k in enumerate(("first", "second")))
        + f" | l={l_fin.median():.2g} s17={s_fin[:,17].median():.3g} s15={s_fin[:,15].median():.3g} a={a.median():.3g} [{time.time()-t0:.1f}s]",
        flush=True,
    )


if __name__ == "__main__":
    r = int(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "both"
    inp, an, mu, fin = load_hc()
    if mode in ("both", "1s"):
        run_tang_1s(inp, an, mu, fin, H=64, r=r)
    if mode in ("both", "Gs"):
        run_tang_Gs(inp, an, mu, fin, H=64, r=r)
