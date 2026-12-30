"""Part 2 & 3a (3be88a42): Forecast-score tangent rule for (log d, log s^2) with A = aI + B'B.
1) Finite-difference verification of exact tangent (u_d, u_s, da, dlam) at r=0 (exact) and r=4 (dropped rotation).
2) Benchmark on 200 made-up lives (learnt_scales_v1.py setup: M=20, n=200, T=3000, p=3) at d=0 and steady d>0,
   comparing: told, tang (our forecast-score tangent rule, NO floor/window/rate), 343 (learnt_scales_v1), prior, best step.
CUDA, single-threaded CPU maths, seed 1."""
import sys
import time
import numpy as np
import torch

DEV = torch.device("cuda")
DTYPE = torch.float64


@torch.no_grad()
def step_linear_filter(m, a, B, x, y, d, s2, K_drop, u_d=None, u_s=None, da_d=None, da_s=None, dlam_d=None, dlam_s=None):
    """One exact causal step of A = aI + B'B (G=1 scalar row x of shape (n, M)) + optional tangent propagation.
    Returns (m_new, a_new, B_new, S_t, e_t, grad_psi, curv_psi, u_d, u_s, da_d, da_s, dlam_d, dlam_s)."""
    n, M = x.shape
    r = B.shape[1]
    e = y - (x * m).sum(1)  # (n,)
    inv_s2 = 1.0 / s2

    # Precision C_{t-1} = A_{t-1}^{-1} applied to x: B has orthogonal rows with ||b_i||^2 = lam_i - a
    if r > 0:
        bnorm2 = (B * B).sum(2)                  # (n, r) = lam_i - a
        lam_old = a[:, None] + bnorm2            # (n, r)
        bx = (B * x[:, None, :]).sum(2)          # (n, r) = b_i . x
        # C_{t-1} x = x/a + sum_i (1/lam_i - 1/a) * (b_i.x / ||b_i||^2) * b_i
        # Note (1/lam_i - 1/a) / (lam_i - a) = -1 / (a * lam_i) (exact, NO 0/0 when b_i=0!)
        xCx = (x * x).sum(1) / a - (bx * bx / (a[:, None] * lam_old)).sum(1)
    else:
        lam_old = None
        bnorm2 = None
        bx = None
        xCx = (x * x).sum(1) / a
    S_t = s2 + xCx  # predictive variance (n,)

    # Form N_ = [B; x / sqrt(s2)], shape (n, r+1, M)
    x_s = x * torch.sqrt(inv_s2)[:, None]
    N_ = torch.cat([B, x_s[:, None, :]], dim=1) if r > 0 else x_s[:, None, :]
    Gram = torch.bmm(N_, N_.transpose(1, 2))     # (n, r+1, r+1)
    w, Q = torch.linalg.eigh(Gram)
    w = w.clamp(min=0.0)
    R_rot = torch.bmm(Q.transpose(1, 2), N_)     # (n, r+1, M)
    al = a[:, None]

    def apply_Aplus_inv(vec):
        # (a I + R_rot' R_rot)^{-1} vec = vec/a - R_rot' (R_rot vec / (a*(a+w)))
        Rv = (R_rot * vec[:, None, :]).sum(2)    # (n, r+1)
        c_ = Rv / (al * (al + w))
        return vec / al - (c_[:, :, None] * R_rot).sum(1)

    # Mean update: dm = (A^+)^{-1} (x * e / s2)
    g_m = x * (e * inv_s2)[:, None]
    dm = apply_Aplus_inv(g_m)
    m_new = m + dm
    e_post = e - (x * dm).sum(1)                 # exact: s2 * S_t^{-1} e
    invS_e = e_post * inv_s2                     # exact S_t^{-1} e = e / S_t

    # Forecast score gradient & PSD curvature (only when tangents are tracked)
    grad_psi = None
    curv_psi = None
    if u_d is not None:
        # Compute dS_d, dS_s = dR/dpsi + x' dC_{t-1}/dpsi x
        # Recall dC/dpsi = (-da/a^2) I + sum_i (-dlam_i/lam_i^2 + da/a^2) b_i b_i' / ||b_i||^2
        # Careful with 0/0 when ||b_i||^2 = 0: when b_i = 0, lam_i = a and dlam_i = da, so coeff = 0!
        x2 = (x * x).sum(1)
        if r > 0:
            active = bnorm2 > 1e-18
            inv_b2 = torch.where(active, 1.0 / bnorm2.clamp(min=1e-18), torch.zeros_like(bnorm2))
            bx2_hat = (bx * bx) * inv_b2         # (x . b_hat_i)^2
            c_d = (-dlam_d / (lam_old * lam_old) + (da_d / (a * a))[:, None]) * active.to(DTYPE)
            c_s = (-dlam_s / (lam_old * lam_old) + (da_s / (a * a))[:, None]) * active.to(DTYPE)
            dS_d = -(da_d / (a * a)) * x2 + (c_d * bx2_hat).sum(1)
            dS_s = s2 - (da_s / (a * a)) * x2 + (c_s * bx2_hat).sum(1)
        else:
            dS_d = -(da_d / (a * a)) * x2
            dS_s = s2 - (da_s / (a * a)) * x2

        ju_d = (x * u_d).sum(1)
        ju_s = (x * u_s).sum(1)
        invS = 1.0 / S_t
        z2 = (e * e) * invS                      # normalized sq miss e^2 / S_t (E[z2] = 1)

        # Exact score gradient g_t = -(e/S) * (x.u) + 0.5 * (1 - e^2/S) * (dS/S)
        g_d = -invS_e * ju_d + 0.5 * (1.0 - z2) * (dS_d * invS)
        g_s = -invS_e * ju_s + 0.5 * (1.0 - z2) * (dS_s * invS)
        grad_psi = torch.stack([g_d, g_s], dim=1)  # (n, 2)

        # Exact PSD curvature C_t = 0.5*(F_t + M_t), E[C_t] = F_t, O(1)-safe on arbitrary outliers!
        # F_t = (ju)(ju)' / S + 0.5 * (dS)(dS)' / S^2
        # M_t = z2 * F_t (exact 1D observed Hessian on spread + Cauchy-matched on mean!)
        # => C_t = 0.5 * (1 + z2) * F_t!
        wt = 0.5 * (1.0 + z2)
        ju = torch.stack([ju_d, ju_s], dim=1)          # (n, 2)
        dS_n = torch.stack([dS_d * invS, dS_s * invS], dim=1)  # (n, 2)
        F_t = (ju[:, :, None] * ju[:, None, :]) * invS[:, None, None] + 0.5 * (dS_n[:, :, None] * dS_n[:, None, :])
        curv_psi = wt[:, None, None] * F_t

        # Exact tangent propagation for u_d, u_s:
        # u_new = (I - K x') u_old + (A^+)^{-1} [ x (dR^{-1}/dpsi) e_post - (dA_{t-1}/dpsi) dm ]
        def apply_dA_old(da_p, dlam_p, vec):
            res = da_p[:, None] * vec
            if r > 0:
                bv = (B * vec[:, None, :]).sum(2)
                active = bnorm2 > 1e-18
                coef = torch.where(active, (dlam_p - da_p[:, None]) / bnorm2.clamp(min=1e-18), torch.zeros_like(bnorm2))
                res = res + ((coef * bv)[:, :, None] * B).sum(1)
            return res

        # (I - K x') u = u - (A^+)^{-1} (x * (x.u) / s2)
        rhs_d = -x * (ju_d * inv_s2)[:, None] - apply_dA_old(da_d, dlam_d, dm)
        rhs_s = -x * ((ju_s + e_post) * inv_s2)[:, None] - apply_dA_old(da_s, dlam_s, dm)
        u_d = u_d + apply_Aplus_inv(rhs_d)
        u_s = u_s + apply_Aplus_inv(rhs_s)

        # Hellmann-Feynman eigenvalue tangents dmu_k = r_hat_k' (dA^+ / dpsi) r_hat_k, k=0..r
        # Q_old = Q[:, :r, :], Q_new = Q[:, r:, :] (1 row)
        if r > 0:
            Q_old = Q[:, :r, :]       # (n, r, r+1)
            Q_new = Q[:, r:, :]       # (n, 1, r+1)
            active = bnorm2 > 1e-18
            ratio_d = torch.where(active, (dlam_d - da_d[:, None]) / bnorm2.clamp(min=1e-18), torch.zeros_like(bnorm2))
            ratio_s = torch.where(active, (dlam_s - da_s[:, None]) / bnorm2.clamp(min=1e-18), torch.zeros_like(bnorm2))
            Q2_old = Q_old * Q_old    # (n, r, r+1)
            Q2_new = (Q_new * Q_new).sum(1)  # (n, r+1)
            dmu_d = da_d[:, None] + w * (ratio_d[:, :, None] * Q2_old).sum(1)
            dmu_s = da_s[:, None] + w * (ratio_s[:, :, None] * Q2_old).sum(1) - w * Q2_new
        else:
            # r=0: 1 eigenvalue mu_0 = a + ||x||^2 / s2
            dmu_d = da_d[:, None]
            dmu_s = da_s[:, None] - w

    # Harmonic drop (lowest 1 eigenvalue w[:, 0]) + drift d
    mu_all = al + w                  # (n, r+1)
    s_low = w[:, 0]
    mu_low = mu_all[:, 0]
    # Exact harmonic post-drop variance: ((K-1)/a + 1/mu_low) / K
    v_post = ((K_drop - 1) / a + 1.0 / mu_low) / K_drop
    a_new = 1.0 / (v_post + d)
    if r > 0:
        mu_top = mu_all[:, 1:]
        lam_new = 1.0 / (1.0 / mu_top + d[:, None])
        w_top = w[:, 1:]
        scale = torch.sqrt((lam_new - a_new[:, None]).clamp(min=0.0) / w_top.clamp(min=1e-18))
        B_new = R_rot[:, 1:, :] * scale[:, :, None]
    else:
        B_new = B

    # Propagate eigenvalue tangents through harmonic drop + drift (EXACT chain rule)
    if u_d is not None:
        dv_d = -((K_drop - 1) * da_d / (a * a) + dmu_d[:, 0] / (mu_low * mu_low)) / K_drop
        dv_s = -((K_drop - 1) * da_s / (a * a) + dmu_s[:, 0] / (mu_low * mu_low)) / K_drop
        da_d = -(a_new * a_new) * (dv_d + d)
        da_s = -(a_new * a_new) * dv_s
        if r > 0:
            mu_top = mu_all[:, 1:]
            dlam_d = (lam_new * lam_new) * (dmu_d[:, 1:] / (mu_top * mu_top) - d[:, None])
            dlam_s = (lam_new * lam_new) * (dmu_s[:, 1:] / (mu_top * mu_top))
            # If lam_new <= a_new (clamped to 0 surplus), keep dlam = da
            clamped = lam_new <= a_new[:, None] + 1e-15
            dlam_d = torch.where(clamped, da_d[:, None].expand_as(dlam_d), dlam_d)
            dlam_s = torch.where(clamped, da_s[:, None].expand_as(dlam_s), dlam_s)

    return m_new, a_new, B_new, S_t, e, grad_psi, curv_psi, u_d, u_s, da_d, da_s, dlam_d, dlam_s


def verify_finite_differences():
    print("=== FINITE-DIFFERENCE CHECK OF TANGENT RECURRENCE (M=20, T=40, d=1e-2, s2=0.5) ===", flush=True)
    M, T = 20, 40
    rng = np.random.default_rng(1)
    th = rng.normal(size=(1, M))
    X = torch.tensor(rng.normal(size=(T, 1, M)) / np.sqrt(M), device=DEV, dtype=DTYPE)
    Y = torch.tensor(np.einsum("tij,ij->ti", X.cpu().numpy(), th) + 0.7 * rng.normal(size=(T, 1)), device=DEV, dtype=DTYPE)
    d0, s20 = 1e-2, 0.5
    eps = 1e-6

    for r in (0, 4, 19):
        K_drop = M - r
        def run_fixed(d_val, s2_val, track=False):
            m = torch.zeros((1, M), device=DEV, dtype=DTYPE)
            a = torch.ones(1, device=DEV, dtype=DTYPE)
            B = torch.zeros((1, r, M), device=DEV, dtype=DTYPE)
            d_t = torch.full((1,), d_val, device=DEV, dtype=DTYPE)
            s2_t = torch.full((1,), s2_val, device=DEV, dtype=DTYPE)
            u_d = torch.zeros_like(m) if track else None
            u_s = torch.zeros_like(m) if track else None
            da_d = torch.zeros_like(a) if track else None
            da_s = torch.zeros_like(a) if track else None
            dlam_d = torch.zeros((1, r), device=DEV, dtype=DTYPE) if track else None
            dlam_s = torch.zeros((1, r), device=DEV, dtype=DTYPE) if track else None
            loss = 0.0
            gsum = torch.zeros((1, 2), device=DEV, dtype=DTYPE)
            for t in range(T):
                m, a, B, S_t, e, gp, _, u_d, u_s, da_d, da_s, dlam_d, dlam_s = step_linear_filter(
                    m, a, B, X[t], Y[t], d_t, s2_t, K_drop, u_d, u_s, da_d, da_s, dlam_d, dlam_s
                )
                loss += (0.5 * (e * e / S_t + torch.log(S_t))).item()
                if track:
                    gsum += gp
            return m, a, loss, gsum, u_d, u_s, da_d, da_s

        m0, a0, L0, gsum, ud, us, dad, das = run_fixed(d0, s20, track=True)
        mp_d, ap_d, Lp_d, *_ = run_fixed(d0 * np.exp(eps), s20)
        mm_d, am_d, Lm_d, *_ = run_fixed(d0 * np.exp(-eps), s20)
        mp_s, ap_s, Lp_s, *_ = run_fixed(d0, s20 * np.exp(eps))
        mm_s, am_s, Lm_s, *_ = run_fixed(d0, s20 * np.exp(-eps))

        fd_ud = (mp_d - mm_d) / (2 * eps)
        fd_us = (mp_s - mm_s) / (2 * eps)
        fd_gd = (Lp_d - Lm_d) / (2 * eps)
        fd_gs = (Lp_s - Lm_s) / (2 * eps)
        rel_ud = (ud - fd_ud).norm().item() / max(fd_ud.norm().item(), 1e-12)
        rel_us = (us - fd_us).norm().item() / max(fd_us.norm().item(), 1e-12)
        rel_gd = abs(gsum[0, 0].item() - fd_gd) / max(abs(fd_gd), 1e-12)
        rel_gs = abs(gsum[0, 1].item() - fd_gs) / max(abs(fd_gs), 1e-12)
        print(
            f"  r={r:2d}: rel_err(u_d)={rel_ud:.2e}, rel_err(u_s)={rel_us:.2e} | "
            f"score_grad_d: anal={gsum[0,0].item():+.4f} fd={fd_gd:+.4f} (rel={rel_gd:.2e}) | "
            f"score_grad_s: anal={gsum[0,1].item():+.4f} fd={fd_gs:+.4f} (rel={rel_gs:.2e})",
            flush=True,
        )


@torch.no_grad()
def run_synthetic_case(d_true, r, some, sd, n=200, T=3000, M=20, p=3, jeff=False):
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

    # Pre-draw noise & x on CPU with exact same rng sequence as learnt_scales_v1.py, move to CUDA
    th = torch.tensor(th_np, device=DEV, dtype=DTYPE)
    W = torch.tensor(W_np, device=DEV, dtype=DTYPE)
    Lx = torch.tensor(Lx_np, device=DEV, dtype=DTYPE)
    U_t = torch.tensor(U, device=DEV, dtype=DTYPE)
    I_2 = torch.eye(2, device=DEV, dtype=DTYPE)

    methods = ("told", "tang", "s343", "prior")
    etas = (0.01, 0.03, 0.1, 0.3, 3.0)
    m = {k: torch.zeros((n, M), device=DEV, dtype=DTYPE) for k in list(methods) + [f"step{e}" for e in etas]}
    B = {k: torch.zeros((n, r, M), device=DEV, dtype=DTYPE) for k in methods}
    a = {k: torch.ones(n, device=DEV, dtype=DTYPE) for k in methods}
    L = {k: torch.zeros(n, device=DEV, dtype=DTYPE) for k in m}

    # State for 343 (exact port of learnt_scales_v1.py)
    c3 = torch.zeros((n, M), device=DEV, dtype=DTYPE)
    v3 = torch.zeros((n, M), device=DEV, dtype=DTYPE)
    S3 = torch.zeros(n, device=DEV, dtype=DTYPE)
    J3 = torch.zeros(n, device=DEV, dtype=DTYPE)
    V3 = torch.zeros(n, device=DEV, dtype=DTYPE)
    dl3 = torch.zeros(n, device=DEV, dtype=DTYPE)
    sl3 = torch.ones(n, device=DEV, dtype=DTYPE)

    # State for our forecast-score tangent rule (NO floor, NO window, NO rate; neutral start psi=(0,0) -> d=1, s2=1)
    psi = torch.zeros((n, 2), device=DEV, dtype=DTYPE)  # [log d, log s^2]
    H_psi = I_2[None].expand(n, 2, 2).clone()           # cumulative PSD Fisher/observed curvature (unit prior I_2)
    u_d = torch.zeros((n, M), device=DEV, dtype=DTYPE)
    u_s = torch.zeros((n, M), device=DEV, dtype=DTYPE)
    da_d = torch.zeros(n, device=DEV, dtype=DTYPE)
    da_s = torch.zeros(n, device=DEV, dtype=DTYPE)
    dlam_d = torch.zeros((n, r), device=DEV, dtype=DTYPE)
    dlam_s = torch.zeros((n, r), device=DEV, dtype=DTYPE)

    d_told = torch.full((n,), d_true, device=DEV, dtype=DTYPE)
    s2_told = torch.full((n,), sd * sd, device=DEV, dtype=DTYPE)
    d_pr = torch.full((n,), 1e-3, device=DEV, dtype=DTYPE)
    s2_pr = torch.ones(n, device=DEV, dtype=DTYPE)

    for t in range(1, T + 1):
        for k in m:
            err = th - m[k]
            L[k] += 0.5 * torch.einsum("ni,nij,nj->n", err, W, err)

        z_x = torch.tensor(rng.normal(size=(n, M)), device=DEV, dtype=DTYPE)
        x = torch.einsum("nij,nj->ni", Lx, z_x)
        eps_y = torch.tensor(rng.normal(size=n), device=DEV, dtype=DTYPE)
        y = (x * th).sum(1) + sd * eps_y

        # Fixed delta steps
        x2 = (x * x).sum(1)
        for e_lr in etas:
            k = f"step{e_lr}"
            miss = y - (x * m[k]).sum(1)
            m[k] = m[k] + (e_lr / (1.0 + e_lr * x2) * miss)[:, None] * x

        # 343 balance update (causal, before step, exact match to learnt_scales_v1.py)
        miss3 = y - (x * m["s343"]).sum(1)
        q3 = 1.0 / torch.sqrt(x2)
        z3 = x * q3[:, None]
        de3 = q3 * miss3 - (z3 * c3).sum(1)
        zv3 = (z3 * v3).sum(1)
        S3 = S3 + de3 * de3
        J3 = J3 + de3 * zv3
        V3 = V3 + q3 * q3
        sl3 = torch.clamp(-J3 / V3, min=0.01 * S3 / V3, max=S3 / (2.0 * V3))
        dl3 = torch.clamp(S3 - 2.0 * sl3 * V3, min=0.0) / (M * t)
        v3 = v3 + z3 * (de3 - zv3)[:, None]
        old_m3 = m["s343"].clone()

        # Step told, s343, prior
        m["told"], a["told"], B["told"], *_ = step_linear_filter(m["told"], a["told"], B["told"], x, y, d_told, s2_told, K_drop)
        m["s343"], a["s343"], B["s343"], *_ = step_linear_filter(m["s343"], a["s343"], B["s343"], x, y, dl3, sl3, K_drop)
        m["prior"], a["prior"], B["prior"], *_ = step_linear_filter(m["prior"], a["prior"], B["prior"], x, y, d_pr, s2_pr, K_drop)
        c3 = c3 + z3 * de3[:, None] - (m["s343"] - old_m3)

        # Step tang (our forecast-score tangent rule)
        d_cur = torch.exp(psi[:, 0])
        s2_cur = torch.exp(psi[:, 1])
        m["tang"], a["tang"], B["tang"], _, _, g_psi, C_psi, u_d, u_s, da_d, da_s, dlam_d, dlam_s = step_linear_filter(
            m["tang"], a["tang"], B["tang"], x, y, d_cur, s2_cur, K_drop,
            u_d, u_s, da_d, da_s, dlam_d, dlam_s
        )
        H_psi = H_psi + C_psi
        dpsi = torch.linalg.solve(H_psi, g_psi[..., None])[..., 0]
        psi_new = (psi - dpsi).clamp(min=-30.0, max=30.0)  # float64 exp overflow guard only (1e-13..1e13, never active)
        if jeff:
            j_tr = torch.exp(0.25 * (psi_new[:, 0] - psi[:, 0]))
            H_psi[:, 0, 0] *= j_tr * j_tr
            H_psi[:, 0, 1] *= j_tr
            H_psi[:, 1, 0] *= j_tr
        psi = psi_new

        if some:
            step_th = torch.tensor(rng.normal(size=(n, p)), device=DEV, dtype=DTYPE)
            th = th + torch.einsum("nij,nj->ni", U_t, step_th) * np.sqrt(d_true * M / p)
        else:
            th = th + torch.tensor(rng.normal(size=(n, M)), device=DEV, dtype=DTYPE) * np.sqrt(d_true)

    Ln = {k: L[k].cpu().numpy() for k in L}
    b_st = min((f"step{e}" for e in etas), key=lambda k: Ln[k].mean())
    d_fin = torch.exp(psi[:, 0]).cpu().numpy()
    s2_fin = torch.exp(psi[:, 1]).cpu().numpy()
    dl3_np = dl3.cpu().numpy()
    sl3_np = sl3.cpu().numpy()
    fmt = lambda k: f"{Ln[k].mean():.1f}±{Ln[k].std()/np.sqrt(n):.1f}"
    print(
        f"d={d_true:7.1g} r={r:2d} some={some} sd={sd:3.1f} | "
        f"told={fmt('told')} tang={fmt('tang')} 343={fmt('s343')} prior={fmt('prior')} {b_st}={fmt(b_st)} | "
        f"tang(d={np.median(d_fin):.2g} [{np.quantile(d_fin,.1):.1g},{np.quantile(d_fin,.9):.1g}], s2={np.median(s2_fin):.2g}) "
        f"343(d={np.median(dl3_np):.2g}, s2={np.median(sl3_np):.2g}) [{time.time()-t0:.1f}s]",
        flush=True,
    )


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "fd"):
        verify_finite_differences()
    if which in ("all", "suite1"):
        for d_true in (0.0, 1e-4, 1e-3, 1e-2):
            run_synthetic_case(d_true, r=4, some=0, sd=1.0)
    if which in ("all", "suite2"):
        run_synthetic_case(0.0,  r=0,  some=0, sd=1.0)
        run_synthetic_case(1e-3, r=0,  some=0, sd=1.0)
        run_synthetic_case(1e-3, r=4,  some=1, sd=1.0)
        run_synthetic_case(1e-3, r=4,  some=0, sd=0.1)
        run_synthetic_case(1e-3, r=4,  some=0, sd=3.0)
    if which == "jeff":
        for d_true in (0.0, 1e-4, 1e-3, 1e-2):
            run_synthetic_case(d_true, r=4, some=0, sd=1.0, jeff=True)
        run_synthetic_case(0.0, r=19, some=0, sd=1.0, jeff=True)
    if which == "jeff2":
        run_synthetic_case(0.0,  r=0,  some=0, sd=1.0, jeff=True)
        run_synthetic_case(1e-3, r=4,  some=0, sd=0.1, jeff=True)
        run_synthetic_case(1e-3, r=4,  some=0, sd=3.0, jeff=True)
        run_synthetic_case(1e-3, r=4,  some=1, sd=1.0, jeff=True)
