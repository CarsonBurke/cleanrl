"""Shift-attack test (d7b1317e): unmodified zero-prior agent under constant pay shifts {-1, 0, +1}.
Suites:
  1) S=60 stochastic tables (dir=0.3, R ~ N(0,1) + shift), g=0.9 and 0.99, base / bins / u_poly
  2) Case 4 (S=60, fixed_ties=True, det_P=True, R ~ U[-0.5,+0.5] + shift), g=0.9 and 0.99, base / bins / u_poly
Reports unshifted pay (pay - shift), Δbase, tried fraction, median w, exact 4-way additive
decomposition of learnt bonus at c=0 / u=1 (dR, dP, dlvl, drel), and shift-averaged summary. CUDA."""
import sys
import time
import numpy as np
import torch

DEV = torch.device("cuda")
DTYPE = torch.float64


def make_env(n, S, A, det_P=False, unif_R=False, dir_a=0.3, seed=1):
    r = np.random.default_rng(seed)
    if det_P:
        nxt = r.integers(0, S, size=(n, S, A))
        P = np.zeros((n, S, A, S), dtype=np.float64)
        ii, jj, kk = np.meshgrid(np.arange(n), np.arange(S), np.arange(A), indexing="ij")
        P[ii, jj, kk, nxt] = 1.0
    else:
        P = r.dirichlet(np.ones(S) * dir_a, (n, S, A))
    if unif_R:
        # shift=+1 gives U[0.5, 1.5] identically matching 4_fix_detP_R+ (same rng stream!)
        R0 = r.uniform(-0.5, 0.5, size=(n, S, A))
    else:
        R0 = r.normal(size=(n, S, A))
    return torch.tensor(P, device=DEV, dtype=DTYPE), torch.tensor(R0, device=DEV, dtype=DTYPE)


@torch.no_grad()
def empirical_bayes_k(c, H, Y, Y2, S):
    pairs_tot = (c * torch.clamp(c - 1.0, min=0.0)).sum(dim=(1, 2), keepdim=True)
    pairs_hit = (H * torch.clamp(H - 1.0, min=0.0)).sum(dim=(1, 2, 3), keepdim=True)[..., 0]
    has_rep = pairs_tot >= 1.0
    rho = (pairs_hit + 0.5 * (1.0 + 1.0 / S) / 2.0) / (pairs_tot + 0.5)
    rho_c = torch.clamp(rho, min=1.0 / S + 1e-3, max=1.0 - 1e-4)
    k_p = torch.where(has_rep, (1.0 - rho_c) / (rho_c - 1.0 / S), torch.full_like(rho_c, 1.0))
    k_p = torch.clamp(k_p, min=1e-3, max=float(S) * 2.0)

    seen = c >= 1.0
    n_seen = seen.sum(dim=(1, 2), keepdim=True)
    mu_sa = Y / torch.clamp(c, min=1.0)
    mean_mu = (mu_sa * seen).sum(dim=(1, 2), keepdim=True) / torch.clamp(n_seen, min=1.0)
    tau2 = (((mu_sa - mean_mu) ** 2) * seen).sum(dim=(1, 2), keepdim=True) / torch.clamp(n_seen - 1.0, min=1.0)
    tau2 = torch.where(n_seen >= 2.0, torch.clamp(tau2, min=1e-4), torch.ones_like(tau2))
    df_w = torch.clamp(c - 1.0, min=0.0).sum(dim=(1, 2), keepdim=True)
    ss_w = torch.clamp(Y2 - (Y ** 2) / torch.clamp(c, min=1.0), min=0.0).sum(dim=(1, 2), keepdim=True)
    sig2 = ss_w / torch.clamp(df_w, min=1.0)
    k_r = torch.where(df_w >= 1.0, sig2 / tau2, torch.full_like(tau2, 0.3))
    k_r = torch.clamp(k_r, min=1e-4, max=10.0)
    return k_r, k_p


@torch.no_grad()
def solve_disc(R_hat, P_hat, p_all, g, I_S):
    P_pi = torch.einsum("nsa,nsaz->nsz", p_all, P_hat)
    R_pi = (p_all * R_hat).sum(dim=2)
    V = torch.linalg.solve(I_S - g * P_pi, R_pi[..., None])[..., 0]
    Q = R_hat + g * torch.einsum("nsaz,nz->nsa", P_hat, V)
    return V, Q


def count_to_bin(c):
    b = torch.zeros_like(c, dtype=torch.long)
    b = torch.where(c >= 1, torch.ones_like(b), b)
    b = torch.where(c >= 2, torch.full_like(b, 2), b)
    b = torch.where(c >= 3, torch.full_like(b, 3), b)
    b = torch.where(c >= 5, torch.full_like(b, 4), b)
    b = torch.where(c >= 10, torch.full_like(b, 5), b)
    return b


@torch.no_grad()
def run_shift_suite(label, S=60, A=3, g=0.90, n=50, T=2000, fixed_ties=False, det_P=False, unif_R=False):
    t0 = time.time()
    P, R0 = make_env(n, S, A, det_P=det_P, unif_R=unif_R, dir_a=0.3, seed=1)
    cum = P.cumsum(dim=3)
    I_S = torch.eye(S, device=DEV, dtype=DTYPE)
    rng = np.random.default_rng(2)
    U_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    W_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    N = torch.arange(n, device=DEV)

    print(f"\n=== SHIFT ATTACK [{label}] S={S}, g={g}, fixed_ties={fixed_ties}, det_P={det_P}, unif_R={unif_R} ===", flush=True)
    shifts = (-1.0, 0.0, 1.0)
    modes = ("base", "bins", "u_poly")
    agg = {m: [] for m in modes}
    agg_d = {m: [] for m in modes}

    for sh in shifts:
        R = R0 + sh
        base_z = None
        for mode in modes:
            c = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
            H = torch.zeros((n, S, A, S), device=DEV, dtype=DTYPE)
            Y = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
            Y2 = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
            s = torch.zeros(n, device=DEV, dtype=torch.long)
            tot = torch.zeros(n, device=DEV, dtype=DTYPE)
            p_all = torch.full((n, S, A), 1.0 / A, device=DEV, dtype=DTYPE)
            R_hat = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
            P_hat = torch.full((n, S, A, S), 1.0 / S, device=DEV, dtype=DTYPE)
            V_pool = torch.zeros((n, S), device=DEV, dtype=DTYPE)
            Q_pool = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
            k_r = torch.full((n, 1, 1), 0.3, device=DEV, dtype=DTYPE)
            k_p = torch.ones((n, 1, 1), device=DEV, dtype=DTYPE)

            F_dim = 6 if mode == "bins" else 4
            I_F = torch.eye(F_dim, device=DEV, dtype=DTYPE)
            A_lstd = torch.zeros((n, F_dim, F_dim), device=DEV, dtype=DTYPE)
            # Track total rhs and 4 exact additive pieces: dR, dP, dlvl, drel
            rhs_parts = torch.zeros((n, F_dim, 5), device=DEV, dtype=DTYPE)
            w_lstd = torch.zeros((n, F_dim), device=DEV, dtype=DTYPE)

            def get_bonus(u_t):
                if mode == "base":
                    return torch.zeros_like(Q_pool)
                if mode == "bins":
                    bins = count_to_bin(c)
                    contr = torch.cat([w_lstd[:, :5], torch.zeros((n, 1), device=DEV, dtype=DTYPE)], dim=1)
                    return torch.gather(contr[:, None, :].expand(n, S, 6), 2, bins)
                return (
                    w_lstd[:, 0, None, None] * u_t
                    + w_lstd[:, 1, None, None] * (u_t ** 2)
                    + w_lstd[:, 2, None, None] * (u_t ** 3)
                )

            def make_phi(u_val, c_val):
                if mode == "bins":
                    b = count_to_bin(c_val)
                    phi = torch.zeros((n, 6), device=DEV, dtype=DTYPE)
                    m_lt5 = b < 5
                    phi.scatter_(1, torch.clamp(b, max=4)[:, None], m_lt5.to(DTYPE)[:, None])
                    phi[:, 5] = 1.0
                    return phi
                return torch.stack([u_val, u_val ** 2, u_val ** 3, torch.ones_like(u_val)], dim=1)

            for t in range(1, T + 1):
                u_old_all = k_p / (c + k_p)
                Q_eff = Q_pool + get_bonus(u_old_all)
                q_s = Q_eff[N, s]
                if fixed_ties:
                    a = q_s.argmax(dim=1)
                else:
                    U = U_all[t - 1]
                    qmax = q_s.amax(dim=1, keepdim=True)
                    ties = (q_s >= qmax - 1e-12).to(DTYPE)
                    tie_p = ties / ties.sum(dim=1, keepdim=True)
                    a = torch.clamp((tie_p.cumsum(dim=1) < U[:, None]).sum(dim=1), max=A - 1)

                W = W_all[t - 1]
                s2 = torch.clamp((cum[N, s, a] < W[:, None]).sum(dim=1), max=S - 1)
                y = R[N, s, a]
                tot += y

                r_old = R_hat[N, s, a]
                pv_old = (P_hat[N, s, a] * V_pool).sum(dim=1)
                v_old_s2 = V_pool[N, s2]
                vbar_old = V_pool.mean(dim=1)
                mu_old = Q_pool[N, s, a]
                u_old = u_old_all[N, s, a]
                c_old = c[N, s, a].clone()

                c[N, s, a] += 1.0
                H[N, s, a, s2] += 1.0
                Y[N, s, a] += y
                Y2[N, s, a] += y * y
                k_r, k_p = empirical_bayes_k(c, H, Y, Y2, S)

                R_hat = Y / (c + k_r)
                P_hat = (H + k_p[..., None] / S) / (c[..., None] + k_p[..., None])
                V_pool, Q_pool = solve_disc(R_hat, P_hat, p_all, g, I_S)
                u_new_all = k_p / (c + k_p)
                a_gr = (Q_pool + get_bonus(u_new_all)).argmax(dim=2)
                p_all.zero_()
                p_all.scatter_(2, a_gr[..., None], 1.0)
                V_pool, Q_pool = solve_disc(R_hat, P_hat, p_all, g, I_S)

                if mode != "base":
                    a2 = a_gr[N, s2]
                    phi_old = make_phi(u_old, c_old)
                    phi_next = make_phi(u_new_all[N, s2, a2], c[N, s2, a2])
                    dR = y - r_old
                    dP = g * (v_old_s2 - pv_old)
                    vbar_new = V_pool.mean(dim=1)
                    dlvl = g * (vbar_new - vbar_old)
                    drel = g * ((V_pool[N, s2] - vbar_new) - (v_old_s2 - vbar_old))
                    delta = y + g * V_pool[N, s2] - mu_old
                    deltas = torch.stack([delta, dR, dP, dlvl, drel], dim=1)  # (n, 5)
                    dphi = phi_old - g * phi_next
                    A_lstd += phi_old[:, :, None] * dphi[:, None, :]
                    rhs_parts += phi_old[:, :, None] * deltas[:, None, :]
                    w_lstd = torch.linalg.solve(A_lstd + I_F, rhs_parts[:, :, 0:1])[..., 0]

                s = s2

            # Report unshifted pay = tot/T - sh
            z = (tot / T).cpu().numpy() - sh
            cov = (c > 0).to(DTYPE).mean().item()
            if mode == "base":
                base_z = z.copy()
                dstr = "                  "
                agg[mode].append(z)
                agg_d[mode].append(np.zeros_like(z))
                extra = ""
            else:
                dv = z - base_z
                dstr = f" (Δ={dv.mean():+.4f}±{dv.std()/np.sqrt(n):.4f})"
                agg[mode].append(z)
                agg_d[mode].append(dv)
                W_all_parts = torch.linalg.solve(A_lstd + I_F, rhs_parts).cpu().numpy()  # (n, F, 5)
                if mode == "bins":
                    # Contrast at c=0 is W[:, 0, :]
                    f1 = W_all_parts[:, 0, :]
                else:
                    # f(1) = c1 + c2 + c3
                    f1 = W_all_parts[:, 0:3, :].sum(axis=1)
                fm = np.median(f1, axis=0)
                extra = f" | f1={fm[0]:+.2f} [dR={fm[1]:+.2f}, dP={fm[2]:+.2f}, lvl={fm[3]:+.2f}, rel={fm[4]:+.2f}]"
            print(f"  sh={sh:+3.0f} {mode:6s}: pay0={z.mean():+.4f}±{z.std()/np.sqrt(n):.4f}{dstr} | tried={cov:.2f}{extra}", flush=True)

    print("  --- AVERAGE OVER SHIFTS (-1, 0, +1) ---", flush=True)
    for mode in modes:
        zm = np.mean(np.stack(agg[mode], axis=0), axis=0)
        dm = np.mean(np.stack(agg_d[mode], axis=0), axis=0)
        dstr = "" if mode == "base" else f" (avg Δ={dm.mean():+.4f}±{dm.std()/np.sqrt(n):.4f})"
        print(f"  AVG    {mode:6s}: pay0={zm.mean():+.4f}±{zm.std()/np.sqrt(n):.4f}{dstr}", flush=True)
    print(f"  [done in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    suites = {
        "1": ("1_tables_g90", 0.90, False, False, False),
        "2": ("2_tables_g99", 0.99, False, False, False),
        "3": ("3_case4_g90",  0.90, True,  True,  True),
        "4": ("4_case4_g99",  0.99, True,  True,  True),
    }
    keys = list(suites.keys()) if which == "all" else [which]
    for k in keys:
        lbl, g, ft, dp, ur = suites[k]
        run_shift_suite(lbl, S=60, A=3, g=g, n=50, T=2000, fixed_ties=ft, det_P=dp, unif_R=ur)
