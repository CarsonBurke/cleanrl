"""Part 1b (6303edbb): Small shared-feature linear MDP (S=24, A=8, M=12 shared features, g=0.9, T=2000).
Facts matrix m (S+1, M) stores [P - 1/S; R] in the M=12 shared directions under ONE certainty matrix A (340),
both full A and 339's harmonic drop (r=0, 2, 4, 6 slots).
Compares base (no doubt), per-(s,a) count bins, smooth u = x' A^-1 x polynomial f(u) (all from 0, shared intercept),
and scrambled u control. Noise-free greedy, CUDA."""
import time
import numpy as np
import torch

DEV = torch.device("cuda")
DTYPE = torch.float64


def make_linear_mdp(n, S=24, A=8, M=12, seed=1):
    # Linear MDP: P(.|s,a) = sum_k phi_k(s,a) mu_k(.), R(s,a) = phi(s,a) . theta_R
    # phi(s,a) lies in the M-simplex (Dir(0.5)) so P is an exact valid probability distribution and M=12 << S*A=192!
    r = np.random.default_rng(seed)
    phi = r.dirichlet(np.ones(M) * 0.5, (n, S, A))       # (n, S, A, M), each row sums to 1
    mu = r.dirichlet(np.ones(S) * 0.3, (n, M))           # (n, M, S), each row sums to 1
    theta_R = r.normal(size=(n, M)) * 2.0                # (n, M)
    P = np.einsum("nsam,nms->nsas", phi, mu) if False else np.einsum("nsam,nmz->nsaz", phi, mu)
    R = np.einsum("nsam,nm->nsa", phi, theta_R)
    return (
        torch.tensor(phi, device=DEV, dtype=DTYPE),
        torch.tensor(P, device=DEV, dtype=DTYPE),
        torch.tensor(R, device=DEV, dtype=DTYPE),
    )


@torch.no_grad()
def opt_pay(P, R, g=0.9):
    n, S, A = R.shape
    Q = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
    for _ in range(400):
        Q = R + g * torch.einsum("nsaz,nz->nsa", P, Q.amax(dim=2))
    pi = Q.argmax(dim=2)
    PP = torch.gather(P, 2, pi[:, :, None, None].expand(n, S, 1, S))[:, :, 0, :]
    Rpi = torch.gather(R, 2, pi[:, :, None])[:, :, 0]
    mu = torch.full((n, S), 1.0 / S, device=DEV, dtype=DTYPE)
    for _ in range(2000):
        mu = 0.5 * mu + 0.5 * torch.einsum("ns,nsz->nz", mu, PP)
    return (mu * Rpi).sum(dim=1).mean().item()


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
def run_linear_suite(S=24, A=8, M=12, g=0.90, n=50, T=2000):
    t0 = time.time()
    phi_all, P, R = make_linear_mdp(n, S=S, A=A, M=M, seed=1)
    opt = opt_pay(P, R, g)
    cum = P.cumsum(dim=3)
    I_S = torch.eye(S, device=DEV, dtype=DTYPE)
    I_M = torch.eye(M, device=DEV, dtype=DTYPE)
    rng = np.random.default_rng(2)
    U_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    W_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)

    prng = np.random.default_rng(12345)
    perm_t = torch.tensor(np.stack([prng.permutation(S * A) for _ in range(n)], axis=0), device=DEV, dtype=torch.long)
    N = torch.arange(n, device=DEV)

    # Initial u_0 scale per life (mean ||phi||^2 / a_0 with a_0 = 1.0)
    phi_flat = phi_all.reshape(n, S * A, M)  # (n, SA, M)
    phi_norm2 = (phi_flat ** 2).sum(dim=2)   # (n, SA)

    print(f"\n=== PART 1b LINEAR MDP S={S}, A={A} (SA={S*A}), M={M}, g={g}, n={n}, T={T} (opt={opt:.4f}) ===", flush=True)
    methods = [
        ("base_full", "full", "none",  0),
        ("bins_full", "full", "bins",  0),
        ("u_full",    "full", "poly",  0),
        ("u_scram",   "full", "scram", 0),
        ("base_r0",   "drop", "none",  0),
        ("u_r0",      "drop", "poly",  0),
        ("base_r2",   "drop", "none",  2),
        ("u_r2",      "drop", "poly",  2),
        ("base_r4",   "drop", "none",  4),
        ("u_r4",      "drop", "poly",  4),
        ("base_r6",   "drop", "none",  6),
        ("u_r6",      "drop", "poly",  6),
    ]
    ref = {}

    for name, mem_mode, read_mode, r_slots in methods:
        # 340 facts matrix m: (n, S+1, M) storing [P - 1/S; R] in M shared directions
        m_facts = torch.zeros((n, S + 1, M), device=DEV, dtype=DTYPE)
        A_full = I_M.unsqueeze(0).expand(n, M, M).clone()  # init A_0 = I_M (a_0 = 1.0)
        A_inv = I_M.unsqueeze(0).expand(n, M, M).clone()

        a_bg = torch.ones(n, device=DEV, dtype=DTYPE)
        B = torch.zeros((n, r_slots, M), device=DEV, dtype=DTYPE) if r_slots > 0 else None
        I_r = torch.eye(r_slots, device=DEV, dtype=DTYPE) if r_slots > 0 else None
        K_drop = M - r_slots

        c = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
        s = torch.zeros(n, device=DEV, dtype=torch.long)
        tot = torch.zeros(n, device=DEV, dtype=DTYPE)
        p_all = torch.full((n, S, A), 1.0 / A, device=DEV, dtype=DTYPE)
        V_pool = torch.zeros((n, S), device=DEV, dtype=DTYPE)
        Q_pool = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)

        F_dim = 6 if read_mode == "bins" else 4
        I_F = torch.eye(F_dim, device=DEV, dtype=DTYPE)
        A_lstd = torch.zeros((n, F_dim, F_dim), device=DEV, dtype=DTYPE)
        rhs_lstd = torch.zeros((n, F_dim), device=DEV, dtype=DTYPE)
        w_lstd = torch.zeros((n, F_dim), device=DEV, dtype=DTYPE)

        def get_u_all():
            # Raw u = phi' A^-1 phi (bounded in [0, 1] since ||phi||^2 <= 1 and A >= I!)
            if mem_mode == "full":
                # (n, SA, M) @ (n, M, M) -> (n, SA, M)
                u_flat = (torch.bmm(phi_flat, A_inv) * phi_flat).sum(dim=2)
            else:
                if r_slots == 0:
                    u_flat = phi_norm2 / a_bg[:, None]
                else:
                    G_r = a_bg[:, None, None] * I_r + torch.bmm(B, B.transpose(1, 2))  # (n, r, r)
                    BX = torch.bmm(B, phi_flat.transpose(1, 2))                        # (n, r, SA)
                    Z = torch.linalg.solve(G_r, BX)                                    # (n, r, SA)
                    quad = (BX * Z).sum(dim=1)                                         # (n, SA)
                    u_flat = torch.clamp((phi_norm2 - quad) / a_bg[:, None], min=0.0)
            u_t = u_flat.reshape(n, S, A)
            if read_mode == "scram":
                u_t = torch.gather(u_t.reshape(n, S * A), 1, perm_t).reshape(n, S, A)
            return u_t

        def get_bonus(u_t):
            if read_mode == "none":
                return torch.zeros_like(Q_pool)
            if read_mode == "bins":
                bins = count_to_bin(c)
                contr = torch.cat([w_lstd[:, :5], torch.zeros((n, 1), device=DEV, dtype=DTYPE)], dim=1)
                return torch.gather(contr[:, None, :].expand(n, S, 6), 2, bins)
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
            u_old_all = get_u_all()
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

            x_vec = phi_all[N, s, a]  # (n, M)
            ans = torch.full((n, S + 1), -1.0 / S, device=DEV, dtype=DTYPE)
            ans.scatter_add_(1, s2[:, None], torch.ones((n, 1), device=DEV, dtype=DTYPE))
            ans[:, S] = y
            pred = torch.bmm(m_facts, x_vec[..., None])[..., 0]  # (n, S+1)

            if mem_mode == "full":
                # Exact Sherman-Morrison update of A_inv = (A + x x')^-1
                Ax = torch.bmm(A_inv, x_vec[..., None])[..., 0]  # (n, M)
                denom = 1.0 + (x_vec * Ax).sum(dim=1)            # (n,)
                k_gain = Ax / denom[:, None]                     # (n, M) = A_new^-1 x
                A_inv = A_inv - k_gain[:, :, None] * Ax[:, None, :]
                m_facts += (ans - pred)[:, :, None] * k_gain[:, None, :]
            else:
                N_mat = torch.cat([B, x_vec[:, None, :]], dim=1) if r_slots > 0 else x_vec[:, None, :]
                I_rp1 = torch.eye(r_slots + 1, device=DEV, dtype=DTYPE)
                G_rp1 = a_bg[:, None, None] * I_rp1 + torch.bmm(N_mat, N_mat.transpose(1, 2))
                Nx = torch.bmm(N_mat, x_vec[..., None])[..., 0]
                z_sol = torch.linalg.solve(G_rp1, Nx[..., None])[..., 0]
                k_gain = (x_vec - torch.bmm(z_sol[:, None, :], N_mat)[:, 0, :]) / a_bg[:, None]
                m_facts += (ans - pred)[:, :, None] * k_gain[:, None, :]

                Gram = torch.bmm(N_mat, N_mat.transpose(1, 2))
                evals, evecs = torch.linalg.eigh(Gram)
                evals = torch.clamp(evals, min=0.0)
                R_rot = torch.bmm(evecs.transpose(1, 2), N_mat)
                d_min = evals[:, 0]
                D_shift = a_bg * d_min / (K_drop * a_bg + (K_drop - 1) * d_min)
                a_bg = a_bg + D_shift
                if r_slots > 0:
                    scale = torch.sqrt(torch.clamp(evals[:, 1:] - D_shift[:, None], min=0.0) / torch.clamp(evals[:, 1:], min=1e-12))
                    B = R_rot[:, 1:, :] * scale[:, :, None]

            # Read R_hat and P_hat from shared facts m_facts (340!)
            R_hat = torch.bmm(phi_flat, m_facts[:, S, :, None])[..., 0].reshape(n, S, A)
            P_hat = (1.0 / S + torch.bmm(phi_flat, m_facts[:, :S, :].transpose(1, 2))).reshape(n, S, A, S)

            V_pool, Q_pool = solve_disc(R_hat, P_hat, p_all, g, I_S)
            u_new_all = get_u_all()
            a_gr = (Q_pool + get_bonus(u_new_all)).argmax(dim=2)
            p_all.zero_()
            p_all.scatter_(2, a_gr[..., None], 1.0)
            V_pool, Q_pool = solve_disc(R_hat, P_hat, p_all, g, I_S)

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
                    dstr = f" (Δbase={dv.mean():+.4f}±{dv.std()/np.sqrt(n):.4f})"
                wstr = ""
                if read_mode != "none":
                    meds = np.median(w_lstd.cpu().numpy(), axis=0)
                    wstr = " | w=" + ",".join(f"{x:+.2f}" for x in meds)
                if mem_mode == "drop":
                    wstr += f" | a={a_bg.median().item():.2f}"
                print(f"  {name:10s} t={t:4d}: pay={z.mean():.4f}±{z.std()/np.sqrt(n):.4f}{dstr}{wstr}", flush=True)
    print(f"  [suite done in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    run_linear_suite(S=24, A=8, M=12, g=0.90, n=50, T=2000)
    run_linear_suite(S=24, A=8, M=12, g=0.99, n=50, T=2000)
