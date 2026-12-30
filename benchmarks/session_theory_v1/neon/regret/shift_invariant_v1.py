"""Shift-invariant forms (d7b1317e): pay shift C drops out by construction, plus exact lived-row attribution.
Constructions (all start from 0, LSTD updated from t>=2 so t=1 sets the pay zero-point):
  - inv_seen      : shrink unseen R_hat to unbiased EB mean of seen pairs mu0 = mean(Y/c | c>=1)
  - inv_rbar      : shrink unseen R_hat to running average lived pay rbar = mean(y_1..y_t)
  - inv_rbar_tilde: same R_hat shrunk to rbar, AND subtract rbar from pay in value equation (pay - avg pay, 333)
  - inv_rho_tilde : shrink R_hat to seen mean mu0, subtract learnt policy avg pay rho=(1-g)*mean(V) in TD
First verifies exact shift invariance across C in {-1, 0, +1} to < 1e-11.
Decomposes surviving learnt f(1)/contr[0] linearly into:
  dR (pay surprise) + dP (landing surprise) + dlvl_mu0 (prior-mean drift) + dlvl_write (pure write/policy jump) + drel (local V jump).
Runs on S=60 stochastic tables (g=.9, .99) and Case 4 det_P U[-0.5,+0.5] (g=.9, .99). CUDA."""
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
    R0 = r.uniform(-0.5, 0.5, size=(n, S, A)) if unif_R else r.normal(size=(n, S, A))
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
    # Shift-invariant within-pair sum of squares: sum (y - mu_sa)^2 = Y2 - Y^2/c
    ss_w = torch.clamp(Y2 - (Y ** 2) / torch.clamp(c, min=1.0), min=0.0).sum(dim=(1, 2), keepdim=True)
    sig2 = ss_w / torch.clamp(df_w, min=1.0)
    k_r = torch.where(df_w >= 1.0, sig2 / tau2, torch.full_like(tau2, 0.3))
    k_r = torch.clamp(k_r, min=1e-4, max=10.0)
    return k_r, k_p, mean_mu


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
def run_one(P, R, g, T, inv_mode, read_mode, fixed_ties, U_all, W_all, perm_t):
    """Run one shift-invariant variant and return unshifted stats & linear attribution."""
    n, S, A, _ = P.shape
    M = S * A
    cum = P.cumsum(dim=3)
    I_S = torch.eye(S, device=DEV, dtype=DTYPE)
    N = torch.arange(n, device=DEV)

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
    mu0_prev = torch.zeros((n, 1, 1), device=DEV, dtype=DTYPE)

    is_bins = read_mode in ("bins", "bins_scram")
    is_scram = read_mode in ("bins_scram", "u_scram")
    F_dim = 6 if is_bins else 4
    I_F = torch.eye(F_dim, device=DEV, dtype=DTYPE)
    A_lstd = torch.zeros((n, F_dim, F_dim), device=DEV, dtype=DTYPE)
    # 6 additive columns: [total, dR, dP, dlvl_mu0, dlvl_write, drel]
    rhs_parts = torch.zeros((n, F_dim, 6), device=DEV, dtype=DTYPE)
    w_lstd = torch.zeros((n, F_dim), device=DEV, dtype=DTYPE)

    def get_u_c():
        u_t = k_p / (c + k_p)
        c_t = c
        if is_scram:
            u_t = torch.gather(u_t.reshape(n, M), 1, perm_t).reshape(n, S, A)
            c_t = torch.gather(c_t.reshape(n, M), 1, perm_t).reshape(n, S, A)
        return u_t, c_t

    def get_bonus(u_t, c_t):
        if read_mode == "base":
            return torch.zeros_like(Q_pool)
        if is_bins:
            bins = count_to_bin(c_t)
            contr = torch.cat([w_lstd[:, :5], torch.zeros((n, 1), device=DEV, dtype=DTYPE)], dim=1)
            return torch.gather(contr[:, None, :].expand(n, S, 6), 2, bins)
        return (
            w_lstd[:, 0, None, None] * u_t
            + w_lstd[:, 1, None, None] * (u_t ** 2)
            + w_lstd[:, 2, None, None] * (u_t ** 3)
        )

    def make_phi(u_val, c_val):
        if is_bins:
            b = count_to_bin(c_val)
            phi = torch.zeros((n, 6), device=DEV, dtype=DTYPE)
            m_lt5 = b < 5
            phi.scatter_(1, torch.clamp(b, max=4)[:, None], m_lt5.to(DTYPE)[:, None])
            phi[:, 5] = 1.0
            return phi
        return torch.stack([u_val, u_val ** 2, u_val ** 3, torch.ones_like(u_val)], dim=1)

    for t in range(1, T + 1):
        u_old_all, c_old_all = get_u_c()
        Q_eff = Q_pool + get_bonus(u_old_all, c_old_all)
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
        c_old = c_old_all[N, s, a].clone()
        p_all_old = p_all.clone()

        c[N, s, a] += 1.0
        H[N, s, a, s2] += 1.0
        Y[N, s, a] += y
        Y2[N, s, a] += y * y
        k_r, k_p, mean_mu = empirical_bayes_k(c, H, Y, Y2, S)

        rbar = (tot / t)[:, None, None]
        if inv_mode in ("inv_seen", "inv_rho_tilde"):
            mu0 = mean_mu
        else:  # inv_rbar, inv_rbar_tilde
            mu0 = rbar

        # Shift-equivariant reward estimate: R_hat = mu0 + (Y - c*mu0)/(c + k_r)
        R_hat = mu0 + (Y - c * mu0) / (c + k_r)
        P_hat = (H + k_p[..., None] / S) / (c[..., None] + k_p[..., None])

        # Exact attribution helper: what would V_bar be if only mu0 changed (holding Y,H,c,p_all fixed)?
        # Since R_hat shifts by (k_r/(c+k_r))*(mu0 - mu0_prev), compute exact V_after_mu0 only for t>=2 when learning
        if read_mode != "base" and t >= 2:
            R_hat_hold_mu0 = mu0_prev + (Y - c * mu0_prev) / (c + k_r)
            # We also track how much mu0 drift moves V_pool after policy update
        V_pool, Q_pool = solve_disc(R_hat, P_hat, p_all, g, I_S)
        u_new_all, c_new_all = get_u_c()
        a_gr = (Q_pool + get_bonus(u_new_all, c_new_all)).argmax(dim=2)
        p_all.zero_()
        p_all.scatter_(2, a_gr[..., None], 1.0)
        V_pool, Q_pool = solve_disc(R_hat, P_hat, p_all, g, I_S)

        if read_mode != "base" and t >= 2:
            a2 = a_gr[N, s2]
            phi_old = make_phi(u_old, c_old)
            phi_next = make_phi(u_new_all[N, s2, a2], c_new_all[N, s2, a2])

            vbar_new = V_pool.mean(dim=1)
            # Pure write/policy jump holding mu0 at mu0_prev:
            V_hold_mu0, _ = solve_disc(R_hat_hold_mu0, P_hat, p_all, g, I_S)
            vbar_hold = V_hold_mu0.mean(dim=1)

            dR = y - r_old
            dP = g * (v_old_s2 - pv_old)
            dlvl_mu0 = g * (vbar_new - vbar_hold)
            dlvl_write = g * (vbar_hold - vbar_old)
            drel = g * ((V_pool[N, s2] - vbar_new) - (v_old_s2 - vbar_old))
            delta = y + g * V_pool[N, s2] - mu_old

            if inv_mode == "inv_rbar_tilde":
                # Subtract running average pay rbar in the value equation:
                # tilde_delta = (y - rbar_t) + g*(V_t - rbar_t/(1-g)) - (Q_{t-1} - rbar_{t-1}/(1-g))
                #             = delta - (rbar_t - rbar_{t-1}) / (1 - g)
                shift_term = (mu0[:, 0, 0] - mu0_prev[:, 0, 0]) / (1.0 - g)
                delta = delta - shift_term
                dlvl_mu0 = dlvl_mu0 - shift_term
            elif inv_mode == "inv_rho_tilde":
                # Subtract learnt policy average pay rho_t = (1-g)*vbar_new in the value equation:
                # tilde_delta = (y - rho_t) + g*(V_t - vbar_t) - (Q_{t-1} - vbar_{t-1})
                #             = delta - (vbar_new - vbar_old)  (Wait: exact algebra!)
                # Check: (y - (1-g)*vbar_new) + g*(V_new - vbar_new) - (mu_old - vbar_old)
                #      = y + g*V_new - mu_old - vbar_new + vbar_old = delta - (vbar_new - vbar_old)!
                shift_term = (vbar_new - vbar_old)
                delta = delta - shift_term
                dlvl_write = dlvl_write - (vbar_hold - vbar_old)
                dlvl_mu0 = dlvl_mu0 - (vbar_new - vbar_hold)

            deltas = torch.stack([delta, dR, dP, dlvl_mu0, dlvl_write, drel], dim=1)
            dphi = phi_old - g * phi_next
            A_lstd += phi_old[:, :, None] * dphi[:, None, :]
            rhs_parts += phi_old[:, :, None] * deltas[:, None, :]
            w_lstd = torch.linalg.solve(A_lstd + I_F, rhs_parts[:, :, 0:1])[..., 0]

        mu0_prev = mu0.clone()
        s = s2

    z = (tot / T).cpu().numpy()
    cov = (c > 0).to(DTYPE).mean().item()
    W_parts = torch.linalg.solve(A_lstd + I_F, rhs_parts).cpu().numpy() if read_mode != "base" else None
    return z, cov, W_parts


def verify_shift_invariance():
    print("=== SHIFT-INVARIANCE CHECK (max |diff| across C in {-1, 0, +1}, n=10, T=300) ===", flush=True)
    S, A, n, T = 60, 3, 10, 300
    P, R0 = make_env(n, S, A, det_P=False, unif_R=False, seed=1)
    rng = np.random.default_rng(2)
    U_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    W_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    prng = np.random.default_rng(12345)
    perm_t = torch.tensor(np.stack([prng.permutation(S * A) for _ in range(n)], axis=0), device=DEV, dtype=torch.long)
    for inv_mode in ("inv_seen", "inv_rbar", "inv_rbar_tilde", "inv_rho_tilde"):
        for read_mode in ("bins", "u_poly"):
            outs = []
            for sh in (-1.0, 0.0, 1.0):
                z, cov, Wp = run_one(P, R0 + sh, 0.90, T, inv_mode, read_mode, False, U_all, W_all, perm_t)
                outs.append((z - sh, Wp[:, :, 0]))
            dz = max(np.max(np.abs(outs[i][0] - outs[1][0])) for i in (0, 2))
            dw = max(np.max(np.abs(outs[i][1] - outs[1][1])) for i in (0, 2))
            print(f"  {inv_mode:14s} {read_mode:6s}: max|Δpay0|={dz:.2e}, max|Δw|={dw:.2e}", flush=True)
            assert dz < 1e-10 and dw < 1e-10, f"NOT shift-invariant: {inv_mode} {read_mode} dz={dz} dw={dw}"


def run_inv_suite(label, S=60, A=3, g=0.90, n=50, T=2000, fixed_ties=False, det_P=False, unif_R=False):
    t0 = time.time()
    M = S * A
    P, R0 = make_env(n, S, A, det_P=det_P, unif_R=unif_R, dir_a=0.3, seed=1)
    rng = np.random.default_rng(2)
    U_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    W_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    prng = np.random.default_rng(12345)
    perm_t = torch.tensor(np.stack([prng.permutation(M) for _ in range(n)], axis=0), device=DEV, dtype=torch.long)

    print(f"\n=== SHIFT-INVARIANT [{label}] S={S}, g={g}, fixed_ties={fixed_ties}, det_P={det_P}, unif_R={unif_R} ===", flush=True)
    plan = [
        ("inv_seen",       ("base", "bins", "bins_scram", "u_poly", "u_scram")),
        ("inv_rbar",       ("base", "bins", "bins_scram", "u_poly", "u_scram")),
        ("inv_rbar_tilde", ("bins", "u_poly")),
        ("inv_rho_tilde",  ("bins", "u_poly")),
    ]
    base_seen = None
    base_rbar = None
    for inv_mode, reads in plan:
        for rmode in reads:
            z, cov, Wp = run_one(P, R0, g, T, inv_mode, rmode, fixed_ties, U_all, W_all, perm_t)
            if rmode == "base":
                if inv_mode == "inv_seen":
                    base_seen = z.copy()
                elif inv_mode == "inv_rbar":
                    base_rbar = z.copy()
                dstr = "" if inv_mode == "inv_seen" else f" (Δseen={(z - base_seen).mean():+.4f}±{(z - base_seen).std()/np.sqrt(n):.4f})"
                extra = ""
            else:
                ref = base_rbar if inv_mode in ("inv_rbar", "inv_rbar_tilde") else base_seen
                dv = z - ref
                dstr = f" (Δbase={dv.mean():+.4f}±{dv.std()/np.sqrt(n):.4f})"
                if rmode in ("bins", "bins_scram"):
                    f1 = Wp[:, 0, :]
                else:
                    f1 = Wp[:, 0:3, :].sum(axis=1)
                fm = np.median(f1, axis=0)
                extra = (
                    f" | f1={fm[0]:+.2f} "
                    f"[dR={fm[1]:+.2f}, dP={fm[2]:+.2f}, mu0={fm[3]:+.2f}, wr={fm[4]:+.2f}, rel={fm[5]:+.2f}]"
                )
            print(f"  {inv_mode:14s} {rmode:10s}: pay0={z.mean():+.4f}±{z.std()/np.sqrt(n):.4f}{dstr} | tried={cov:.2f}{extra}", flush=True)
    print(f"  [done in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "1"):
        verify_shift_invariance()
    suites = {
        "1": ("1_tables_g90", 0.90, False, False, False),
        "2": ("2_tables_g99", 0.99, False, False, False),
        "3": ("3_case4_g90",  0.90, True,  True,  True),
        "4": ("4_case4_g99",  0.99, True,  True,  True),
    }
    keys = list(suites.keys()) if which == "all" else [which]
    for k in keys:
        lbl, g, ft, dp, ur = suites[k]
        run_inv_suite(lbl, S=60, A=3, g=g, n=50, T=2000, fixed_ties=ft, det_P=dp, unif_R=ur)
