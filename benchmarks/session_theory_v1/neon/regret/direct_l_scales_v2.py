"""Part 1 v2 (cd0f7e92): Direct l in [0, inf) and direct luck v = s^2 in [0, inf) — PURE Bayesian
natural-parameter accumulation (ZERO transport ratchet, ZERO floor, ZERO window, ZERO rate):
  1. Synthetic (G=1): exact 2x2 joint natural parameters H += C_lv, b += C_lv @ [l, v] - g_lv,
     with truncated-Gaussian marginals on [0, inf) and Q=5 quantile-averaged precision for l.
  2. HalfCheetah (G=18): exact observation-noise score g_v = 0.5*(invS_diag - invS_e^2)/v_cur and
     C_v = 0.25*invS_diag*(invS_diag + invS_e^2)/v_cur^2 (holding weight uncertainty J A^-1 J' fixed
     so huge birth l0=100 does NOT collapse v_g into the degenerate l=1.1/s17=0.001 trap!), plus
     pure natural-parameter belief on l in [0, inf) with Q=5 averaged precision.

Usage: direct_l_scales_v2.py syn_d0|syn_dpos|syn_sd|syn_l0|hc <r> <l0>
CUDA, single-threaded CPU maths, seed 1."""
import sys
import time
import numpy as np
import torch

from net_belief_tang_v1 import load_hc, make_fj, DEV, DTYPE
from direct_l_scales_v1 import truncnorm_quantiles, step_linear_direct, Q_NODES


@torch.no_grad()
def run_syn_v2(d_true, r, some, sd, n=200, T=3000, M=20, p=3, l0_birth=1.0):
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

    methods = ("told", "dir2")
    m = {k: torch.zeros((n, M), device=DEV, dtype=DTYPE) for k in methods}
    B = {k: torch.zeros((n, r, M), device=DEV, dtype=DTYPE) for k in methods}
    a = {k: torch.ones(n, device=DEV, dtype=DTYPE) for k in methods}
    L = {k: torch.zeros(n, device=DEV, dtype=DTYPE) for k in methods}

    # Pure exact 2x2 natural-parameter belief on (l, v) in [0, inf)^2 (zero prior, zero ratchet!)
    H = torch.zeros((n, 2, 2), device=DEV, dtype=DTYPE)
    b = torch.zeros((n, 2), device=DEV, dtype=DTYPE)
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
        m["dir2"], a["dir2"], B["dir2"], _, _, _, glv, Clv, u_l, u_v, da_l, da_v, dlam_l, dlam_v = step_linear_direct(
            m["dir2"], a["dir2"], B["dir2"], x, y, l_nodes, v_cur, K_drop,
            u_l, u_v, da_l, da_v, dlam_l, dlam_v,
        )

        # Accumulate exact 2x2 natural parameters (theta = [l_cur, v_cur])
        th_cur = torch.stack([l_cur, v_cur], dim=1)
        H = H + Clv
        b = b + torch.bmm(Clv, th_cur[..., None])[..., 0] - glv

        # Exact 2x2 inverse when well-conditioned, else marginal diagonal (turn 1 has C_l = 0)
        h00 = H[:, 0, 0]
        h01 = H[:, 0, 1]
        h11 = H[:, 1, 1]
        det = h00 * h11 - h01 * h01
        ok2 = (h00 > 1e-30) & (h11 > 1e-30) & (det > 1e-12 * h00 * h11)

        inv_det = torch.where(ok2, 1.0 / det.clamp(min=1e-30), torch.zeros_like(det))
        mu_l_2 = (h11 * b[:, 0] - h01 * b[:, 1]) * inv_det
        mu_v_2 = (-h01 * b[:, 0] + h00 * b[:, 1]) * inv_det
        sig_l_2 = (h11 * inv_det).clamp(min=1e-30).sqrt()
        sig_v_2 = (h00 * inv_det).clamp(min=1e-30).sqrt()

        mu_l_1 = b[:, 0] / h00.clamp(min=1e-30)
        sig_l_1 = (1.0 / h00.clamp(min=1e-30)).sqrt()
        mu_v_1 = b[:, 1] / h11.clamp(min=1e-30)
        sig_v_1 = (1.0 / h11.clamp(min=1e-30)).sqrt()

        mu_l = torch.where(ok2, mu_l_2, mu_l_1)
        sig_l = torch.where(ok2, sig_l_2, sig_l_1)
        mu_v = torch.where(ok2, mu_v_2, mu_v_1)
        sig_v = torch.where(ok2, sig_v_2, sig_v_1)

        l_q = truncnorm_quantiles(mu_l, sig_l)
        has_l = h00 > 1e-30
        l_nodes = torch.where(has_l[:, None], l_q, l_nodes)
        l_cur = torch.where(has_l, l_q.mean(dim=-1), l_cur)

        v_q = truncnorm_quantiles(mu_v, sig_v)
        has_v = h11 > 1e-30
        v_cur = torch.where(has_v, v_q.mean(dim=-1).clamp(min=1e-12), v_cur)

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
        f"dir2 d={d_true:7.1g} r={r:2d} some={some} sd={sd:3.1f} l0={l0_birth:4.0g} | "
        f"told={fmt('told')} dir2={fmt('dir2')} | "
        f"l={np.median(lf):.2g} [{np.quantile(lf,.1):.1g},{np.quantile(lf,.9):.1g}] v={np.median(vf):.2g} [{time.time()-t0:.1f}s]",
        flush=True,
    )


@torch.no_grad()
def run_hc_v2(inp, an, mu, fin, H, r, l0):
    """Real HalfCheetah (H=64, r=64 or 18) with:
      - DIRECT l in [0, inf), pure natural-parameter belief, precision averaged over Q=5 quantiles
      - EXACT observation-noise score g_v = 0.5*(invS_diag - invS_e^2)/v_cur (does NOT conflate v_g with weight uncertainty!)
      - Zero floor, zero window, zero rate, zero transport ratchet."""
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

    h_l = torch.zeros(E, device=DEV, dtype=DTYPE)
    b_l = torch.zeros(E, device=DEV, dtype=DTYPE)
    l_cur = torch.full((E,), float(l0), device=DEV, dtype=DTYPE)
    l_nodes = l_cur[:, None].expand(E, Q_NODES).clone()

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

        # EXACT derivative of raw-unit forecast score w.r.t. observation variance v_g (holding weight uncertainty fixed!):
        # S_raw = diag(v) + Sigma_w => d(NLL)/dv_g = 0.5*((S_raw^-1)_gg - (S_raw^-1 e_raw)_g^2)
        # In dimensionless coords: = 0.5*(invS_diag - invS_e^2) / v_cur!
        invS_diag = torch.diagonal(torch.cholesky_solve(eyeG.expand(E, G, G), Ls), dim1=1, dim2=2)
        g_v = 0.5 * (invS_diag - invS_e * invS_e) / v_cur
        C_v = 0.25 * invS_diag * (invS_diag + invS_e * invS_e) / (v_cur * v_cur)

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

        bv = torch.bmm(B, dm[..., None])[..., 0]
        coef = (dlam_l - da_l[:, None]) * inv_b2
        res_dA = da_l[:, None] * dm + torch.bmm((coef * bv)[:, None, :], B)[:, 0, :]
        rhs_l = -torch.bmm(Jt.transpose(1, 2), ju_l[..., None])[..., 0] - res_dA
        u_l = u_l + apply_Aplus_inv(rhs_l)
        Q_old = Q[:, :r, :]
        rat_l_eig = (dlam_l - da_l[:, None]) * inv_b2
        dmu_l = da_l[:, None] + w * (rat_l_eig[:, :, None] * (Q_old * Q_old)).sum(1)

        mu_all = al + w
        mu_low = mu_all[:, :G]
        v_post = ((K_drop - G) / a + (1.0 / mu_low).sum(1)) / K_drop
        a_q = 1.0 / (v_post[:, None] + l_nodes)
        a_new = a_q.mean(dim=1)
        mu_top = mu_all[:, G:]
        lam_q = 1.0 / ((1.0 / mu_top)[:, :, None] + l_nodes[:, None, :])
        lam_new = lam_q.mean(dim=2)
        w_top = w[:, G:]
        B = R_rot[:, G:] * torch.sqrt((lam_new - a_new[:, None]).clamp(min=0.0) / w_top.clamp(min=1e-18))[..., None]

        dv_l = -((K_drop - G) * da_l / (a * a) + (dmu_l[:, :G] / (mu_low * mu_low)).sum(1)) / K_drop
        da_l = -(a_q * a_q).mean(dim=1) * (dv_l + 1.0)
        dlam_l = (lam_q * lam_q).mean(dim=2) * (dmu_l[:, G:] / (mu_top * mu_top) - 1.0)
        clamped = lam_new <= a_new[:, None] + 1e-15
        dlam_l = torch.where(clamped, da_l[:, None].expand_as(dlam_l), dlam_l)

        # Pure Bayesian natural-parameter update for l in [0, inf) (no ratchet!)
        h_l = h_l + C_l
        b_l = b_l + C_l * l_cur - g_l
        has_l = h_l > 1e-30
        sig_l = 1.0 / h_l.clamp(min=1e-30).sqrt()
        mu_l = b_l / h_l.clamp(min=1e-30)
        l_q_next = truncnorm_quantiles(mu_l, sig_l)
        l_nodes = torch.where(has_l[:, None], l_q_next, l_nodes)
        l_cur = torch.where(has_l, l_q_next.mean(dim=-1), l_cur)

        a = a_new
        m = m + dm

        # Pure Bayesian natural-parameter update for per-answer luck v_g in [0, inf)
        h_v = h_v + C_v
        b_v = b_v + C_v * v_cur - g_v
        has_v = h_v > 1e-30
        sig_v = 1.0 / h_v.clamp(min=1e-30).sqrt()
        mu_v = b_v / h_v.clamp(min=1e-30)
        v_q_next = truncnorm_quantiles(mu_v, sig_v)
        v_next = torch.where(has_v, v_q_next.mean(dim=-1).clamp(min=1e-12), v_cur)

        ratio = torch.sqrt(v_cur / v_next)
        m[:, :G * D] = (m[:, :G * D].view(E, G, D) * ratio[:, :, None]).reshape(E, G * D)
        m[:, G * D + H * D:] = (m[:, G * D + H * D:].view(E, G, H) * ratio[:, :, None]).reshape(E, G * H)
        u_l[:, :G * D] = (u_l[:, :G * D].view(E, G, D) * ratio[:, :, None]).reshape(E, G * D)
        u_l[:, G * D + H * D:] = (u_l[:, G * D + H * D:].view(E, G, H) * ratio[:, :, None]).reshape(E, G * H)
        v_cur = v_next

    q = L / L0
    tag = f"v2 r={r} l0={l0:.0e}"
    print(
        f"{tag:14s}: 1st={q[0].mean():.4f} (pay {q[0,:,17].mean():.3f}) 2nd={q[1].mean():.4f} (pay {q[1,:,17].mean():.3f}) | "
        f"NLL/t {nll[0].mean().item()/(T//2):+.2f}/{nll[1].mean().item()/(T//2):+.2f} | "
        f"end l={l_cur.median():.2g} [{l_cur.quantile(0.1):.1g},{l_cur.quantile(0.9):.1g}] "
        f"s17={v_cur[:,17].sqrt().median():.3f} s15={v_cur[:,15].sqrt().median():.3f} a={a.median():.3g} [{time.time()-t0:.1f}s]",
        flush=True,
    )


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "syn_d0":
        run_syn_v2(0.0, r=4,  some=0, sd=1.0)
        run_syn_v2(0.0, r=0,  some=0, sd=1.0)
        run_syn_v2(0.0, r=19, some=0, sd=1.0)
    elif w == "syn_dpos":
        run_syn_v2(1e-4, r=4, some=0, sd=1.0)
        run_syn_v2(1e-3, r=4, some=0, sd=1.0)
        run_syn_v2(1e-2, r=4, some=0, sd=1.0)
    elif w == "syn_sd":
        run_syn_v2(1e-3, r=4, some=0, sd=0.1)
        run_syn_v2(1e-3, r=4, some=0, sd=3.0)
    elif w == "syn_l0":
        run_syn_v2(1e-3, r=4, some=0, sd=1.0, l0_birth=100.0)
        run_syn_v2(1e-3, r=4, some=0, sd=1.0, l0_birth=1e-4)
    elif w == "hc":
        r_arg = int(sys.argv[2])
        l0_arg = float(sys.argv[3])
        inp, an, mu, fin = load_hc()
        run_hc_v2(inp, an, mu, fin, 64, r_arg, l0=l0_arg)
