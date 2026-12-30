"""Lock-or-truth check for 354's learnt change l -> 1e-10 on HalfCheetah (H=64, r=64).
Tests birth values l_0 in {1e-4, 1.0, 100.0} (learnt) and fixed l in {1e-10, 1e-4, 1e-3},
reporting BOTH normalized MSE (first/second half, pay) AND exact Gaussian log-predictive forecast score L_T.
Usage: hc_lock_check_v1.py b1|b2|b3"""
import sys
import time
import numpy as np
import torch

from net_belief_tang_v1 import load_hc, make_fj, DEV, DTYPE


@torch.no_grad()
def run_one(inp, an, mu, fin, H, r, l0, fixed_l=False):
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

    eta = torch.full((E,), float(np.log(l0)), device=DEV, dtype=DTYPE)
    H_data_eta = torch.zeros(E, device=DEV, dtype=DTYPE)
    zeta = torch.zeros(E, G, device=DEV, dtype=DTYPE)
    H_zeta = torch.ones(E, G, device=DEV, dtype=DTYPE)

    u_l = torch.zeros(E, P, device=DEV, dtype=DTYPE)
    da_l = torch.zeros(E, device=DEV, dtype=DTYPE)
    dlam_l = torch.zeros(E, r, device=DEV, dtype=DTYPE)

    L = torch.zeros(2, E, G, device=DEV, dtype=DTYPE)
    L0 = L.clone()
    nll = torch.zeros(2, E, device=DEV, dtype=DTYPE)

    for t in range(T):
        x = inp[t]
        s_vec = torch.exp(0.5 * zeta)
        yt, Jt = fj(m, x)
        y_raw = yt * s_vec
        e_raw = an[t] - y_raw
        et = e_raw / s_vec

        hf = int(t >= T // 2)
        L[hf] += (e_raw / fin) ** 2
        L0[hf] += ((an[t] - mu) / fin) ** 2

        l_cur = torch.exp(eta)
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
        # Exact Gaussian log-predictive score per turn (raw units): 0.5*(et' St^-1 et + log|St| + sum zeta_g)
        nll[hf] += 0.5 * ((et * invS_e).sum(1) + logdet_St + zeta.sum(1))

        invS_diag = torch.diagonal(torch.cholesky_solve(eyeG.expand(E, G, G), Ls), dim1=1, dim2=2)
        St_diag = torch.diagonal(St, dim1=1, dim2=2)
        g_zeta = 0.5 * (1.0 - et * invS_e)
        C_zeta = 0.25 * (1.0 + St_diag * invS_diag + (et * et) * invS_diag)

        if not fixed_l:
            active = bnorm2 > 1e-18
            inv_b2 = torch.where(active, 1.0 / bnorm2.clamp(min=1e-18), torch.zeros_like(bnorm2))
            c_l = (-dlam_l / (lam_old * lam_old) + (da_l / (a * a))[:, None]) * inv_b2
            dSt_l = -(da_l / (a * a))[:, None, None] * JJ + torch.bmm(JB * c_l[:, None, :], JB.transpose(1, 2))
            invS_dSl = torch.cholesky_solve(dSt_l, Ls)
            ju_l = torch.bmm(Jt, u_l[..., None])[..., 0]
            invS_jul = torch.cholesky_solve(ju_l[..., None], Ls)[..., 0]
            tr_l = torch.diagonal(invS_dSl, dim1=1, dim2=2).sum(1)
            ve_dSl_ve = (invS_e * torch.bmm(dSt_l, invS_e[..., None])[..., 0]).sum(1)
            g_eta = -(invS_e * ju_l).sum(1) + 0.5 * (tr_l - ve_dSl_ve)
            z2 = (et * invS_e).sum(1) / G
            F_eta = (ju_l * invS_jul).sum(1) + 0.5 * (invS_dSl * invS_dSl.transpose(1, 2)).sum((1, 2))
            C_eta = 0.5 * (1.0 + z2) * F_eta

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

        if not fixed_l:
            bv = torch.bmm(B, dm[..., None])[..., 0]
            coef = (dlam_l - da_l[:, None]) * inv_b2
            res_dA = da_l[:, None] * dm + torch.bmm((coef * bv)[:, None, :], B)[:, 0, :]
            rhs_l = -torch.bmm(Jt.transpose(1, 2), ju_l[..., None])[..., 0] - res_dA
            u_l = u_l + apply_Aplus_inv(rhs_l)
            Q_old = Q[:, :r, :]
            rat_l = (dlam_l - da_l[:, None]) * inv_b2
            dmu_l = da_l[:, None] + w * (rat_l[:, :, None] * (Q_old * Q_old)).sum(1)

        mu_all = al + w
        mu_low = mu_all[:, :G]
        v_post = ((K_drop - G) / a + (1.0 / mu_low).sum(1)) / K_drop
        a_new = 1.0 / (v_post + l_cur)
        mu_top = mu_all[:, G:]
        lam_new = 1.0 / (1.0 / mu_top + l_cur[:, None])
        w_top = w[:, G:]
        B = R_rot[:, G:] * torch.sqrt((lam_new - a_new[:, None]).clamp(min=0.0) / w_top.clamp(min=1e-18))[..., None]

        if not fixed_l:
            dv_l = -((K_drop - G) * da_l / (a * a) + (dmu_l[:, :G] / (mu_low * mu_low)).sum(1)) / K_drop
            da_l = -(a_new * a_new) * (dv_l + l_cur)
            dlam_l = (lam_new * lam_new) * (dmu_l[:, G:] / (mu_top * mu_top) - l_cur[:, None])
            clamped = lam_new <= a_new[:, None] + 1e-15
            dlam_l = torch.where(clamped, da_l[:, None].expand_as(dlam_l), dlam_l)
            H_data_eta = H_data_eta + C_eta
            eta_new = (eta - g_eta / (1.0 + H_data_eta)).clamp(min=-30.0, max=30.0)
            H_data_eta = H_data_eta * torch.exp(0.5 * (eta_new - eta))
            eta = eta_new

        a = a_new
        m = m + dm
        H_zeta = H_zeta + C_zeta
        zeta_new = (zeta - g_zeta / H_zeta).clamp(min=-30.0, max=30.0)
        ratio = torch.exp(0.5 * (zeta - zeta_new))
        m[:, :G * D] = (m[:, :G * D].view(E, G, D) * ratio[:, :, None]).reshape(E, G * D)
        m[:, G * D + H * D:] = (m[:, G * D + H * D:].view(E, G, H) * ratio[:, :, None]).reshape(E, G * H)
        if not fixed_l:
            u_l[:, :G * D] = (u_l[:, :G * D].view(E, G, D) * ratio[:, :, None]).reshape(E, G * D)
            u_l[:, G * D + H * D:] = (u_l[:, G * D + H * D:].view(E, G, H) * ratio[:, :, None]).reshape(E, G * H)
        zeta = zeta_new

    q = L / L0
    tag = f"fixed l={l0:.0e}" if fixed_l else f"birth l0={l0:.0e}"
    print(
        f"{tag:14s}: 1st={q[0].mean():.4f} (pay {q[0,:,17].mean():.3f}) 2nd={q[1].mean():.4f} (pay {q[1,:,17].mean():.3f}) | "
        f"NLL/t 1st={nll[0].mean().item()/(T//2):+.3f} 2nd={nll[1].mean().item()/(T//2):+.3f} | "
        f"end l={torch.exp(eta).median():.2g} a={a.median():.3g} [{time.time()-t0:.1f}s]",
        flush=True,
    )


if __name__ == "__main__":
    w = sys.argv[1]
    inp, an, mu, fin = load_hc()
    if w == "b1":
        run_one(inp, an, mu, fin, 64, 64, l0=100.0, fixed_l=False)
        run_one(inp, an, mu, fin, 64, 64, l0=1e-4, fixed_l=False)
    elif w == "b2":
        run_one(inp, an, mu, fin, 64, 64, l0=1e-4, fixed_l=True)
        run_one(inp, an, mu, fin, 64, 64, l0=1e-3, fixed_l=True)
    elif w == "b3":
        run_one(inp, an, mu, fin, 64, 64, l0=1e-10, fixed_l=True)
