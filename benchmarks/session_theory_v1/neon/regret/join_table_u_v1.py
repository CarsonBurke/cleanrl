"""Part 1a (6303edbb): S=60 tables (g=.9 and .99) replacing count bins with smooth polynomial f(u)
where u = x' A^-1 x comes from 340's certainty matrix A, both full A and 339's harmonic drop (r=6, 20, 60 of M=180).
All coefficients start at 0, shared intercept absorbs global climb (as in b3_shared), noise-free greedy, CUDA."""
import time
import numpy as np
import torch

DEV = torch.device("cuda")
DTYPE = torch.float64


def make_tables(n, S, A, dir_a=0.3, seed=1):
    r = np.random.default_rng(seed)
    P = r.dirichlet(np.ones(S) * dir_a, (n, S, A))
    R = r.normal(size=(n, S, A))
    return torch.tensor(P, device=DEV, dtype=DTYPE), torch.tensor(R, device=DEV, dtype=DTYPE)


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
def solve_disc_from_facts(R_hat, P_hat, p_all, g, I_S):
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
def run_table_suite(S=60, A=3, g=0.90, n=50, T=2000):
    t0 = time.time()
    M = S * A
    P, R = make_tables(n, S, A, dir_a=0.3, seed=1)
    cum = P.cumsum(dim=3)
    I_S = torch.eye(S, device=DEV, dtype=DTYPE)
    rng = np.random.default_rng(2)
    U_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    W_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)

    prng = np.random.default_rng(12345)
    perm_t = torch.tensor(np.stack([prng.permutation(M) for _ in range(n)], axis=0), device=DEV, dtype=torch.long)
    N = torch.arange(n, device=DEV)

    print(f"\n=== PART 1a TABLES S={S}, A={A}, M={M}, g={g}, n={n}, T={T} ===", flush=True)
    # Full-A methods (EB neutral prior) + 339 harmonic-drop certainty A = a I + B' B (r=6, 20, 60)
    methods = [
        ("base_full",  "full", "none",  0),
        ("bins_full",  "full", "bins",  0),
        ("u_full",     "full", "poly",  0),
        ("u_scram",    "full", "scram", 0),
        ("base_r6",    "drop", "none",  6),
        ("u_r6",       "drop", "poly",  6),
        ("base_r20",   "drop", "none",  20),
        ("u_r20",      "drop", "poly",  20),
        ("base_r60",   "drop", "none",  60),
        ("u_r60",      "drop", "poly",  60),
    ]
    ref = {}
    for name, mem_mode, read_mode, r_slots in methods:
        # Full-A uses exact counts + EB; 339-drop uses 340 matrix memory m (S+1, M) + A = a I + B'B (init a=1.0)
        c = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
        H = torch.zeros((n, S, A, S), device=DEV, dtype=DTYPE)
        Y = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
        Y2 = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)

        # 339/340 memory state (for mem_mode == "drop"): m stores [P - 1/S; R], shape (n, S+1, M)
        a_bg = torch.ones(n, device=DEV, dtype=DTYPE)  # initial certainty a_0 = 1.0 (matches k=1 neutral prior)
        B = torch.zeros((n, r_slots, M), device=DEV, dtype=DTYPE) if r_slots > 0 else None
        m_facts = torch.zeros((n, S + 1, M), device=DEV, dtype=DTYPE)
        I_r = torch.eye(r_slots, device=DEV, dtype=DTYPE) if r_slots > 0 else None
        K_drop = M - r_slots

        s = torch.zeros(n, device=DEV, dtype=torch.long)
        tot = torch.zeros(n, device=DEV, dtype=DTYPE)
        p_all = torch.full((n, S, A), 1.0 / A, device=DEV, dtype=DTYPE)
        V_pool = torch.zeros((n, S), device=DEV, dtype=DTYPE)
        Q_pool = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
        k_r = torch.full((n, 1, 1), 0.3, device=DEV, dtype=DTYPE)
        k_p = torch.ones((n, 1, 1), device=DEV, dtype=DTYPE)

        # LSTD(0) feature dimension: 6 for bins_shared, 4 for poly [u, u^2, u^3, 1_const]
        F_dim = 6 if read_mode == "bins" else 4
        I_F = torch.eye(F_dim, device=DEV, dtype=DTYPE)
        A_lstd = torch.zeros((n, F_dim, F_dim), device=DEV, dtype=DTYPE)
        rhs_lstd = torch.zeros((n, F_dim), device=DEV, dtype=DTYPE)
        w_lstd = torch.zeros((n, F_dim), device=DEV, dtype=DTYPE)

        def get_u_norm():
            # Returns normalized uncertainty u_tilde in (0, 1] of shape (n, S, A)
            if mem_mode == "full":
                # A_diag = c + k_p, initial u_0 = 1/k_p => u_tilde = k_p / (c + k_p)
                u_t = k_p / (c + k_p)
            else:
                # Diagonal of A^-1 for A = a_bg I + B' B via Woodbury:
                # (A^-1)_{ii} = (1/a_bg) * (1 - b_i' (a_bg I_r + B B')^-1 b_i), normalized by u_0 = 1.0
                if r_slots == 0:
                    u_flat = (1.0 / a_bg)[:, None].expand(n, M)
                else:
                    G_r = a_bg[:, None, None] * I_r + torch.bmm(B, B.transpose(1, 2))  # (n, r, r)
                    Z = torch.linalg.solve(G_r, B)  # (n, r, M)
                    quad = (B * Z).sum(dim=1)       # (n, M)
                    u_flat = torch.clamp((1.0 - quad) / a_bg[:, None], min=0.0)
                u_t = u_flat.reshape(n, S, A)
            if read_mode == "scram":
                u_t = torch.gather(u_t.reshape(n, M), 1, perm_t).reshape(n, S, A)
            return u_t

        def get_bonus(u_t):
            if read_mode == "none":
                return torch.zeros_like(Q_pool)
            if read_mode == "bins":
                bins = count_to_bin(c)
                contr = torch.cat([w_lstd[:, :5], torch.zeros((n, 1), device=DEV, dtype=DTYPE)], dim=1)
                return torch.gather(contr[:, None, :].expand(n, S, 6), 2, bins)
            # Smooth polynomial f(u) = c1*u + c2*u^2 + c3*u^3 (intercept w_lstd[:, 3] dropped in act!)
            return (
                w_lstd[:, 0, None, None] * u_t
                + w_lstd[:, 1, None, None] * (u_t ** 2)
                + w_lstd[:, 2, None, None] * (u_t ** 3)
            )

        def make_phi(u_val, c_val):
            if read_mode == "bins":
                b = count_to_bin(c_val)
                phi = torch.zeros((n, 6), device=DEV, dtype=DTYPE)
                m_lt5 = b < 5
                phi.scatter_(1, torch.clamp(b, max=4)[:, None], m_lt5.to(DTYPE)[:, None])
                phi[:, 5] = 1.0
                return phi
            return torch.stack([u_val, u_val ** 2, u_val ** 3, torch.ones_like(u_val)], dim=1)

        for t in range(1, T + 1):
            u_old_all = get_u_norm()
            Q_eff = Q_pool + get_bonus(u_old_all)

            U = U_all[t - 1]
            W = W_all[t - 1]
            q_s = Q_eff[N, s]
            qmax = q_s.amax(dim=1, keepdim=True)
            ties = (q_s >= qmax - 1e-12).to(DTYPE)
            tie_p = ties / ties.sum(dim=1, keepdim=True)
            a = torch.clamp((tie_p.cumsum(dim=1) < U[:, None]).sum(dim=1), max=A - 1)

            s2 = torch.clamp((cum[N, s, a] < W[:, None]).sum(dim=1), max=S - 1)
            y = R[N, s, a]
            tot += y

            mu_old = Q_pool[N, s, a]
            u_old = u_old_all[N, s, a]
            c_old = c[N, s, a].clone()

            c[N, s, a] += 1.0
            H[N, s, a, s2] += 1.0
            Y[N, s, a] += y
            Y2[N, s, a] += y * y

            if mem_mode == "full":
                k_r, k_p = empirical_bayes_k(c, H, Y, Y2, S)
                R_hat = Y / (c + k_r)
                P_hat = (H + k_p[..., None] / S) / (c[..., None] + k_p[..., None])
            else:
                # 340 write + 339 harmonic drop on one-hot x = e_{idx}
                idx = s * A + a  # (n,)
                x_vec = torch.zeros((n, M), device=DEV, dtype=DTYPE)
                x_vec.scatter_(1, idx[:, None], 1.0)
                # Append x to B: N_mat shape (n, r+1, M)
                N_mat = torch.cat([B, x_vec[:, None, :]], dim=1) if r_slots > 0 else x_vec[:, None, :]
                # Compute k_gain = (a_bg I + N' N)^-1 x via Woodbury on (r+1)x(r+1)
                I_rp1 = torch.eye(r_slots + 1, device=DEV, dtype=DTYPE)
                G_rp1 = a_bg[:, None, None] * I_rp1 + torch.bmm(N_mat, N_mat.transpose(1, 2))
                Nx = N_mat[N, :, idx]  # (n, r+1) = N_mat @ x
                z_sol = torch.linalg.solve(G_rp1, Nx[..., None])[..., 0]  # (n, r+1)
                k_gain = (x_vec - torch.bmm(z_sol[:, None, :], N_mat)[:, 0, :]) / a_bg[:, None]  # (n, M)

                # Answer vector ans = [e_{s2} - 1/S, y], shape (n, S+1)
                ans = torch.full((n, S + 1), -1.0 / S, device=DEV, dtype=DTYPE)
                ans.scatter_add_(1, s2[:, None], torch.ones((n, 1), device=DEV, dtype=DTYPE))
                ans[:, S] = y
                pred = m_facts[N, :, idx]  # (n, S+1) = m_facts @ x
                m_facts += (ans - pred)[:, :, None] * k_gain[:, None, :]

                # 339 harmonic drop of quietest eigenvalue of N N'
                Gram = torch.bmm(N_mat, N_mat.transpose(1, 2))  # (n, r+1, r+1)
                evals, evecs = torch.linalg.eigh(Gram)
                evals = torch.clamp(evals, min=0.0)
                R_rot = torch.bmm(evecs.transpose(1, 2), N_mat)  # (n, r+1, M)
                d_min = evals[:, 0]
                D_shift = a_bg * d_min / (K_drop * a_bg + (K_drop - 1) * d_min)
                a_bg = a_bg + D_shift
                if r_slots > 0:
                    scale = torch.sqrt(torch.clamp(evals[:, 1:] - D_shift[:, None], min=0.0) / torch.clamp(evals[:, 1:], min=1e-12))
                    B = R_rot[:, 1:, :] * scale[:, :, None]

                R_hat = m_facts[:, S, :].reshape(n, S, A)
                # Recover P_hat = 1/S + m[:S] (keep strictly linear as in 340, clamp tiny negatives only if unstable? No, linear!)
                P_hat = (1.0 / S + m_facts[:, :S, :].transpose(1, 2)).reshape(n, S, A, S)

            # 1-step evaluate -> greedy policy -> re-evaluate
            V_pool, Q_pool = solve_disc_from_facts(R_hat, P_hat, p_all, g, I_S)
            u_new_all = get_u_norm()
            a_gr = (Q_pool + get_bonus(u_new_all)).argmax(dim=2)
            p_all.zero_()
            p_all.scatter_(2, a_gr[..., None], 1.0)
            V_pool, Q_pool = solve_disc_from_facts(R_hat, P_hat, p_all, g, I_S)

            if read_mode != "none":
                a2 = a_gr[N, s2]
                phi_old = make_phi(u_old, c_old)
                phi_next = make_phi(u_new_all[N, s2, a2], c[N, s2, a2])
                delta = y + g * V_pool[N, s2] - mu_old
                dphi = phi_old - g * phi_next
                A_lstd += phi_old[:, :, None] * dphi[:, None, :]
                rhs_lstd += phi_old * delta[:, None]
                w_lstd = torch.linalg.solve(A_lstd + I_F, rhs_lstd[..., None])[..., 0]

            s = s2

            if t in (100, 500, 2000):
                z = (tot / t).cpu().numpy()
                if name == "base_full":
                    ref[t] = z.copy()
                    dstr = ""
                else:
                    dv = z - ref[t]
                    dstr = f" (Δfull={dv.mean():+.4f}±{dv.std()/np.sqrt(n):.4f})"
                wstr = ""
                if read_mode != "none":
                    meds = np.median(w_lstd.cpu().numpy(), axis=0)
                    wstr = " | w=" + ",".join(f"{x:+.2f}" for x in meds)
                if mem_mode == "drop":
                    wstr += f" | a={a_bg.median().item():.2f}"
                print(f"  {name:10s} t={t:4d}: pay={z.mean():.4f}±{z.std()/np.sqrt(n):.4f}{dstr}{wstr}", flush=True)
    print(f"  [suite done in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    run_table_suite(S=60, A=3, g=0.90, n=50, T=2000)
    run_table_suite(S=60, A=3, g=0.99, n=50, T=2000)
