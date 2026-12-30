"""Part 2 (6303edbb): Determinism & No-Go ablation — how much of the smooth-u / count-bin gain comes from
random tie-breaks, stochastic landings, and negative-reward switching?
Tests on S=60 (g=.9 and .99, n=50, T=2000):
  1. rand_ties + stoch_P  (baseline from Part 1a)
  2. fixed_ties + stoch_P (argmax picks lowest index 0 on ties — zero tie luck!)
  3. fixed_ties + det_P   (certain 1-hot landings — zero tie luck, zero landing luck!)
  4. fixed_ties + det_P + pos_R (R ~ U[0.5, 1.5] > 0 everywhere — no negative-reward switching!)
  5. Astra's 0-trap body: pay = s - a^2/2, mean next sign = b*a (b=0.8), a in {-1, 0, +1},
     from m=0 and w_lstd=0 with fixed ties (both stochastic and deterministic next s)."""
import time
import numpy as np
import torch

DEV = torch.device("cuda")
DTYPE = torch.float64


def make_tables(n, S, A, det_P=False, pos_R=False, seed=1):
    r = np.random.default_rng(seed)
    if det_P:
        nxt = r.integers(0, S, size=(n, S, A))
        P = np.zeros((n, S, A, S), dtype=np.float64)
        np.put_along_axis(P, nxt[..., None], 1.0, axis=3)
    else:
        P = r.dirichlet(np.ones(S) * 0.3, (n, S, A))
    R = r.uniform(0.5, 1.5, size=(n, S, A)) if pos_R else r.normal(size=(n, S, A))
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
def solve_disc(c, H, Y, p_all, g, k_r, k_p, I_S):
    S = c.shape[1]
    R_hat = Y / (c + k_r)
    P_hat = (H + k_p[..., None] / S) / (c[..., None] + k_p[..., None])
    P_pi = torch.einsum("nsa,nsaz->nsz", p_all, P_hat)
    R_pi = (p_all * R_hat).sum(dim=2)
    V = torch.linalg.solve(I_S - g * P_pi, R_pi[..., None])[..., 0]
    Q = R_hat + g * torch.einsum("nsaz,nz->nsa", P_hat, V)
    return V, Q


@torch.no_grad()
def run_det_suite(label, S, A, g, n, T, fixed_ties, det_P, pos_R):
    t0 = time.time()
    P, R = make_tables(n, S, A, det_P=det_P, pos_R=pos_R, seed=1)
    cum = P.cumsum(dim=3)
    I_S = torch.eye(S, device=DEV, dtype=DTYPE)
    I_F = torch.eye(4, device=DEV, dtype=DTYPE)
    rng = np.random.default_rng(2)
    U_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    W_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    N = torch.arange(n, device=DEV)

    print(f"\n=== PART 2 [{label}] S={S}, g={g}, fixed_ties={fixed_ties}, det_P={det_P}, pos_R={pos_R} ===", flush=True)
    ref = {}
    for mode in ("base", "u_poly"):
        c = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
        H = torch.zeros((n, S, A, S), device=DEV, dtype=DTYPE)
        Y = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
        Y2 = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
        s = torch.zeros(n, device=DEV, dtype=torch.long)
        tot = torch.zeros(n, device=DEV, dtype=DTYPE)
        p_all = torch.full((n, S, A), 1.0 / A, device=DEV, dtype=DTYPE)
        V_pool = torch.zeros((n, S), device=DEV, dtype=DTYPE)
        Q_pool = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
        k_r = torch.full((n, 1, 1), 0.3, device=DEV, dtype=DTYPE)
        k_p = torch.ones((n, 1, 1), device=DEV, dtype=DTYPE)
        A_lstd = torch.zeros((n, 4, 4), device=DEV, dtype=DTYPE)
        rhs_lstd = torch.zeros((n, 4), device=DEV, dtype=DTYPE)
        w_lstd = torch.zeros((n, 4), device=DEV, dtype=DTYPE)

        def bonus(u_t):
            if mode == "base":
                return torch.zeros_like(Q_pool)
            return w_lstd[:, 0, None, None] * u_t + w_lstd[:, 1, None, None] * (u_t ** 2) + w_lstd[:, 2, None, None] * (u_t ** 3)

        for t in range(1, T + 1):
            u_old_all = k_p / (c + k_p)
            Q_eff = Q_pool + bonus(u_old_all)
            q_s = Q_eff[N, s]
            if fixed_ties:
                a = q_s.argmax(dim=1)  # deterministic lowest-index argmax!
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

            mu_old = Q_pool[N, s, a]
            u_old = u_old_all[N, s, a]
            c[N, s, a] += 1.0
            H[N, s, a, s2] += 1.0
            Y[N, s, a] += y
            Y2[N, s, a] += y * y
            k_r, k_p = empirical_bayes_k(c, H, Y, Y2, S)

            V_pool, Q_pool = solve_disc(c, H, Y, p_all, g, k_r, k_p, I_S)
            u_new_all = k_p / (c + k_p)
            a_gr = (Q_pool + bonus(u_new_all)).argmax(dim=2)
            p_all.zero_()
            p_all.scatter_(2, a_gr[..., None], 1.0)
            V_pool, Q_pool = solve_disc(c, H, Y, p_all, g, k_r, k_p, I_S)

            if mode == "u_poly":
                a2 = a_gr[N, s2]
                u_next = u_new_all[N, s2, a2]
                phi_old = torch.stack([u_old, u_old ** 2, u_old ** 3, torch.ones_like(u_old)], dim=1)
                phi_next = torch.stack([u_next, u_next ** 2, u_next ** 3, torch.ones_like(u_next)], dim=1)
                delta = y + g * V_pool[N, s2] - mu_old
                dphi = phi_old - g * phi_next
                A_lstd += phi_old[:, :, None] * dphi[:, None, :]
                rhs_lstd += phi_old * delta[:, None]
                w_lstd = torch.linalg.solve(A_lstd + I_F, rhs_lstd[..., None])[..., 0]

            s = s2
            if t in (100, 500, 2000):
                z = (tot / t).cpu().numpy()
                if mode == "base":
                    ref[t] = z.copy()
                    dstr = ""
                else:
                    dv = z - ref[t]
                    dstr = f" (Δbase={dv.mean():+.4f}±{dv.std()/np.sqrt(n):.4f})"
                # Also report share of S*A pairs tried at least once
                cov = (c > 0).to(DTYPE).mean().item()
                wstr = " | w=" + ",".join(f"{x:+.2f}" for x in np.median(w_lstd.cpu().numpy(), axis=0)) if mode == "u_poly" else ""
                print(f"  {mode:7s} t={t:4d}: pay={z.mean():.4f}±{z.std()/np.sqrt(n):.4f}{dstr} | tried={cov:.2f}{wstr}", flush=True)
    print(f"  [done in {time.time()-t0:.1f}s]", flush=True)


def run_astra_zero_trap():
    # Astra's body: state s in {-1, +1}, act a in {-1, 0, +1}, pay = s - a^2/2, mean next sign = b*a (b=0.8)
    # 340 linear facts over x = [s, a] (M=2), A = I + sum x x', m = [P_s, P_a; R_s, R_a] starting at 0
    # Smooth f(u) = c1*u + c2*u^2 + c3*u^3 starting at 0, greedy act maximizing R_hat + g V_hat + f(u)
    print("\n=== PART 2 [Astra 0-trap body: r = s - a^2/2, E[s'|a] = 0.8*a, a in {-1,0,+1}] ===", flush=True)
    b_true, g, T = 0.8, 0.9, 2000
    acts = np.array([-1.0, 0.0, 1.0])
    for stoch in (False, True):
        rng = np.random.default_rng(1)
        A_inv = np.eye(2)
        m = np.zeros((2, 2))  # row 0: next s = m[0] @ [s, a]; row 1: pay_adj (or known -a^2/2, here raw r + known -a^2/2)
        A_lstd = np.eye(4)
        rhs_lstd = np.zeros(4)
        w_lstd = np.zeros(4)
        s = 1.0
        nonzero_acts = 0
        tot_pay = 0.0
        for t in range(1, T + 1):
            # Known cost -a^2/2 + linear fact read m[1]@[s,a] + g * h_s * (m[0]@[s,a])
            # h_s solves h_s = m[1,0] + g * m[0,0] * h_s => h_s = m[1,0] / (1 - g * m[0,0])
            h_s = m[1, 0] / max(1.0 - g * m[0, 0], 1e-6)
            xs = np.stack([np.full(3, s), acts], axis=1)  # (3, 2)
            us = np.einsum("ai,ij,aj->a", xs, A_inv, xs)
            q_pool = -0.5 * (acts ** 2) + xs @ m[1] + g * h_s * (xs @ m[0])
            f_u = w_lstd[0] * us + w_lstd[1] * (us ** 2) + w_lstd[2] * (us ** 3)
            ai = int(np.argmax(q_pool + f_u))
            a = acts[ai]
            if a != 0.0:
                nonzero_acts += 1
            r = s - 0.5 * (a ** 2)
            tot_pay += r
            s2 = (1.0 if rng.random() < (1.0 + b_true * a) / 2.0 else -1.0) if stoch else (b_true * a)

            x = np.array([s, a])
            u_old = us[ai]
            mu_old = q_pool[ai]
            Ax = A_inv @ x
            k_gain = Ax / (1.0 + x @ Ax)
            A_inv = A_inv - np.outer(k_gain, Ax)
            ans = np.array([s2, r + 0.5 * (a ** 2)])
            m += np.outer(ans - m @ x, k_gain)

            h_s2 = m[1, 0] / max(1.0 - g * m[0, 0], 1e-6)
            xs2 = np.stack([np.full(3, s2), acts], axis=1)
            us2 = np.einsum("ai,ij,aj->a", xs2, A_inv, xs2)
            q2 = -0.5 * (acts ** 2) + xs2 @ m[1] + g * h_s2 * (xs2 @ m[0])
            f2 = w_lstd[0] * us2 + w_lstd[1] * (us2 ** 2) + w_lstd[2] * (us2 ** 3)
            ai2 = int(np.argmax(q2 + f2))
            phi_old = np.array([u_old, u_old ** 2, u_old ** 3, 1.0])
            phi_next = np.array([us2[ai2], us2[ai2] ** 2, us2[ai2] ** 3, 1.0])
            delta = r + g * q2[ai2] - mu_old
            A_lstd += np.outer(phi_old, phi_old - g * phi_next)
            rhs_lstd += phi_old * delta
            w_lstd = np.linalg.solve(A_lstd, rhs_lstd)
            s = s2
        print(
            f"  stoch={str(stoch):5s}: nonzero_acts={nonzero_acts}/{T}, mean_pay={tot_pay/T:+.4f} (opt={g*b_true-0.5:+.4f}), w={np.round(w_lstd, 4)}",
            flush=True,
        )


if __name__ == "__main__":
    run_det_suite("1_rand_stoch",  S=60, A=3, g=0.90, n=50, T=2000, fixed_ties=False, det_P=False, pos_R=False)
    run_det_suite("2_fix_stoch",   S=60, A=3, g=0.90, n=50, T=2000, fixed_ties=True,  det_P=False, pos_R=False)
    run_det_suite("3_fix_detP",    S=60, A=3, g=0.90, n=50, T=2000, fixed_ties=True,  det_P=True,  pos_R=False)
    run_det_suite("4_fix_detP_R+", S=60, A=3, g=0.90, n=50, T=2000, fixed_ties=True,  det_P=True,  pos_R=True)
    run_det_suite("5_fix_detP_99", S=60, A=3, g=0.99, n=50, T=2000, fixed_ties=True,  det_P=True,  pos_R=False)
    run_astra_zero_trap()
