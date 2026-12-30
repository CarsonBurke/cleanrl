"""v2 of forecast-score tangent rule on 200 made-up lives (learnt_scales_v1.py setup):
Fixes v1's Jeffreys-transport runaway bug by separating unit prior I_2 from accumulated data curvature H_data
(solving (I_2 + H_data) dpsi = g_psi and transporting ONLY H_data by j_tr = exp(0.25 * (d_eta - d_zeta))).
No floor, no window, no hand-set rate; strictly one causal pass.
Split into tiny ~45s jobs via CLI arg: c1..c4."""
import sys
import time
import numpy as np
import torch

from tangent_scales_v1 import step_linear_filter, DEV, DTYPE


@torch.no_grad()
def run_case(d_true, r, some, sd, n=200, T=3000, M=20, p=3):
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
    I_2 = torch.eye(2, device=DEV, dtype=DTYPE)

    methods = ("told", "tang2", "s343")
    m = {k: torch.zeros((n, M), device=DEV, dtype=DTYPE) for k in methods}
    B = {k: torch.zeros((n, r, M), device=DEV, dtype=DTYPE) for k in methods}
    a = {k: torch.ones(n, device=DEV, dtype=DTYPE) for k in methods}
    L = {k: torch.zeros(n, device=DEV, dtype=DTYPE) for k in methods}

    c3 = torch.zeros((n, M), device=DEV, dtype=DTYPE)
    v3 = torch.zeros((n, M), device=DEV, dtype=DTYPE)
    S3 = torch.zeros(n, device=DEV, dtype=DTYPE)
    J3 = torch.zeros(n, device=DEV, dtype=DTYPE)
    V3 = torch.zeros(n, device=DEV, dtype=DTYPE)
    dl3 = torch.zeros(n, device=DEV, dtype=DTYPE)
    sl3 = torch.ones(n, device=DEV, dtype=DTYPE)

    psi = torch.zeros((n, 2), device=DEV, dtype=DTYPE)        # [log d, log s^2]
    H_data = torch.zeros((n, 2, 2), device=DEV, dtype=DTYPE)  # accumulated data curvature only; prior I_2 never shrunk!
    u_d = torch.zeros((n, M), device=DEV, dtype=DTYPE)
    u_s = torch.zeros((n, M), device=DEV, dtype=DTYPE)
    da_d = torch.zeros(n, device=DEV, dtype=DTYPE)
    da_s = torch.zeros(n, device=DEV, dtype=DTYPE)
    dlam_d = torch.zeros((n, r), device=DEV, dtype=DTYPE)
    dlam_s = torch.zeros((n, r), device=DEV, dtype=DTYPE)

    d_told = torch.full((n,), d_true, device=DEV, dtype=DTYPE)
    s2_told = torch.full((n,), sd * sd, device=DEV, dtype=DTYPE)

    for t in range(1, T + 1):
        for k in methods:
            err = th - m[k]
            L[k] += 0.5 * torch.einsum("ni,nij,nj->n", err, W, err)

        z_x = torch.tensor(rng.normal(size=(n, M)), device=DEV, dtype=DTYPE)
        x = torch.einsum("nij,nj->ni", Lx, z_x)
        eps_y = torch.tensor(rng.normal(size=n), device=DEV, dtype=DTYPE)
        y = (x * th).sum(1) + sd * eps_y

        x2 = (x * x).sum(1)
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

        m["told"], a["told"], B["told"], *_ = step_linear_filter(m["told"], a["told"], B["told"], x, y, d_told, s2_told, K_drop)
        m["s343"], a["s343"], B["s343"], *_ = step_linear_filter(m["s343"], a["s343"], B["s343"], x, y, dl3, sl3, K_drop)
        c3 = c3 + z3 * de3[:, None] - (m["s343"] - old_m3)

        d_cur = torch.exp(psi[:, 0])
        s2_cur = torch.exp(psi[:, 1])
        m["tang2"], a["tang2"], B["tang2"], _, _, g_psi, C_psi, u_d, u_s, da_d, da_s, dlam_d, dlam_s = step_linear_filter(
            m["tang2"], a["tang2"], B["tang2"], x, y, d_cur, s2_cur, K_drop,
            u_d, u_s, da_d, da_s, dlam_d, dlam_s
        )
        H_data = H_data + C_psi
        dpsi = torch.linalg.solve(I_2[None] + H_data, g_psi[..., None])[..., 0]
        psi_new = (psi - dpsi).clamp(min=-30.0, max=30.0)
        j_tr = torch.exp(0.25 * ((psi_new[:, 0] - psi[:, 0]) - (psi_new[:, 1] - psi[:, 1])))
        H_data[:, 0, 0] *= j_tr * j_tr
        H_data[:, 0, 1] *= j_tr
        H_data[:, 1, 0] *= j_tr
        psi = psi_new

        if some:
            step_th = torch.tensor(rng.normal(size=(n, p)), device=DEV, dtype=DTYPE)
            th = th + torch.einsum("nij,nj->ni", U_t, step_th) * np.sqrt(d_true * M / p)
        else:
            th = th + torch.tensor(rng.normal(size=(n, M)), device=DEV, dtype=DTYPE) * np.sqrt(d_true)

    Ln = {k: L[k].cpu().numpy() for k in L}
    d_fin = torch.exp(psi[:, 0]).cpu().numpy()
    s2_fin = torch.exp(psi[:, 1]).cpu().numpy()
    fmt = lambda k: f"{Ln[k].mean():.1f}±{Ln[k].std()/np.sqrt(n):.1f}"
    print(
        f"v2 d={d_true:7.1g} r={r:2d} some={some} sd={sd:3.1f} | "
        f"told={fmt('told')} tang2={fmt('tang2')} 343={fmt('s343')} | "
        f"tang2(d={np.median(d_fin):.2g} [{np.quantile(d_fin,.1):.1g},{np.quantile(d_fin,.9):.1g}], s2={np.median(s2_fin):.2g}) [{time.time()-t0:.1f}s]",
        flush=True,
    )


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "c1":
        run_case(0.0,    r=4,  some=0, sd=1.0)
        run_case(1e-4,   r=4,  some=0, sd=1.0)
    elif w == "c2":
        run_case(1e-3,   r=4,  some=0, sd=1.0)
        run_case(1e-2,   r=4,  some=0, sd=1.0)
    elif w == "c3":
        run_case(1e-3,   r=4,  some=0, sd=0.1)
        run_case(1e-3,   r=4,  some=0, sd=3.0)
    elif w == "c4":
        run_case(0.0,    r=0,  some=0, sd=1.0)
        run_case(0.0,    r=19, some=0, sd=1.0)
        run_case(1e-3,   r=4,  some=1, sd=1.0)
