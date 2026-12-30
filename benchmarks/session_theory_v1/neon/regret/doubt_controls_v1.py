"""CUDA controls (a), (b), (c) requested by Lead (e00df04f) on noise-free greedy free-shape count-bin critic.
All methods use online empirical-Bayes pooling (zero hand-set k), greedy acting (zero eta / action noise),
all bin weights initialized at exact 0, no sign clip, no bonus.

Suites: S=6 g=0.90 (n=100), S=60 g=0.90 (n=50), S=60 g=0.99 (n=50), all dir=0.30, T=2000.

Methods:
  base       : eb_pool_gr (greedy on Q_pool, no bins)
  free       : eb_free_gr (6 free count bins, standard discounted lived target)
  a_scram    : Control (a) -- fixed random permutation of (s,a) indices at birth; each (s,a) reads
               c[perm(s,a)] in BOTH the act rule and the 6D LSTD fit (same climb/count history, no knowledge)
  b1_actcon  : Control (b1) -- fit bins ONLY on act-contrast write change at s2:
               (Q_{t+1}(s2,a2) - mean_a Q_{t+1}(s2)) - (Q_t(s2,a2) - mean_a Q_t(s2))
  b2_noclimb : Control (b2) -- strip global climb g*(mean V_{t+1} - mean V_t) from the discounted target:
               r_t + g*(V_{t+1}(s2) - mean V_{t+1}) - (Q_t(s,a) - g*mean V_t)
  b3_shared  : Control (b3) -- add a shared intercept phi_const = 1 + 5 contrast bins (pinning c>=10 to 0)
               so global level climb is absorbed by intercept instead of creating a bin-5 cliff at g=0.99
  c0_avg     : Control (c0) -- average-pay Poisson solve (rho, h, zero discount g), greedy on Q_avg
  c1_avgpure : Control (c1) -- average-pay (rho, h) + 5 contrast bins fitted on pure r - rho_{t+1} + h_{t+1}(s2) - Q_avg
  c2_avghor  : Control (c2) -- average-pay (rho, h) + horizon-free rate yield y[bin] learnt from lived (rho_{t+1} - rho_t),
               acting on Q_avg + (L - 1) * y[bin] with L = T - t (vanishes identically at end of life L=1, zero g!)
  c2_scram   : Control (c2) with scrambled counts (control on c2 itself!)."""
import time
import numpy as np
import torch

DEV = torch.device("cuda")
DTYPE = torch.float64
NBINS = 6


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
def solve_avg(c, H, Y, p_all, k_r, k_p, I_S):
    # Exact average-pay Poisson solve: rho * 1 + (I - P_pi) h = R_pi, sum(h) = 0 (ZERO discount g!)
    # Assemble (S+1)x(S+1) system for [h_0..h_{S-1}, rho]
    n, S, A = c.shape
    R_hat = Y / (c + k_r)
    P_hat = (H + k_p[..., None] / S) / (c[..., None] + k_p[..., None])
    P_pi = torch.einsum("nsa,nsaz->nsz", p_all, P_hat)
    R_pi = (p_all * R_hat).sum(dim=2)

    M = torch.zeros((n, S + 1, S + 1), device=DEV, dtype=DTYPE)
    M[:, :S, :S] = I_S - P_pi
    M[:, :S, S] = 1.0
    M[:, S, :S] = 1.0
    rhs = torch.zeros((n, S + 1), device=DEV, dtype=DTYPE)
    rhs[:, :S] = R_pi
    sol = torch.linalg.solve(M, rhs[..., None])[..., 0]
    h = sol[:, :S]
    rho = sol[:, S]
    Q = R_hat - rho[:, None, None] + torch.einsum("nsaz,nz->nsa", P_hat, h)
    return rho, h, Q


def count_to_bin(c):
    b = torch.zeros_like(c, dtype=torch.long)
    b = torch.where(c >= 1, torch.ones_like(b), b)
    b = torch.where(c >= 2, torch.full_like(b, 2), b)
    b = torch.where(c >= 3, torch.full_like(b, 3), b)
    b = torch.where(c >= 5, torch.full_like(b, 4), b)
    b = torch.where(c >= 10, torch.full_like(b, 5), b)
    return b


@torch.no_grad()
def run_suite(S, A, g, n, T, run_avg=True):
    t0 = time.time()
    P, R = make_tables(n, S, A, dir_a=0.3, seed=1)
    cum = P.cumsum(dim=3)
    I_S = torch.eye(S, device=DEV, dtype=DTYPE)
    I_B = torch.eye(NBINS, device=DEV, dtype=DTYPE)
    rng = np.random.default_rng(2)
    U_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    W_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)

    # Fixed per-life random permutation of the S*A state-action pairs for scrambled control (a)
    prng = np.random.default_rng(12345)
    perms = np.stack([prng.permutation(S * A) for _ in range(n)], axis=0)
    perm_t = torch.tensor(perms, device=DEV, dtype=torch.long)  # (n, S*A)

    print(f"\n=== CONTROLS S={S}, A={A}, g={g}, n={n}, T={T} ===", flush=True)
    methods = ["base", "free", "a_scram", "b1_actcon", "b2_noclimb", "b3_shared"]
    if run_avg:
        methods += ["c0_avg", "c1_avgpure", "c2_avghor", "c2_scram"]

    ref = {}
    N = torch.arange(n, device=DEV)

    for m in methods:
        is_avg = m.startswith("c")
        is_scram = m in ("a_scram", "c2_scram")
        use_bins = m not in ("base", "c0_avg")

        c = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
        H = torch.zeros((n, S, A, S), device=DEV, dtype=DTYPE)
        Y = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
        Y2 = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
        s = torch.zeros(n, device=DEV, dtype=torch.long)
        tot = torch.zeros(n, device=DEV, dtype=DTYPE)

        A_mat = torch.zeros((n, NBINS, NBINS), device=DEV, dtype=DTYPE)
        rhs = torch.zeros((n, NBINS), device=DEV, dtype=DTYPE)
        b_w = torch.zeros((n, NBINS), device=DEV, dtype=DTYPE)
        # For c2_avghor / c2_scram: simple per-bin running average of (rho_{t+1} - rho_t) (or ridge regression)
        bin_cnt = torch.zeros((n, NBINS), device=DEV, dtype=DTYPE)
        bin_sum = torch.zeros((n, NBINS), device=DEV, dtype=DTYPE)

        p_all = torch.full((n, S, A), 1.0 / A, device=DEV, dtype=DTYPE)
        V_pool = torch.zeros((n, S), device=DEV, dtype=DTYPE)
        rho_pool = torch.zeros(n, device=DEV, dtype=DTYPE)
        h_pool = torch.zeros((n, S), device=DEV, dtype=DTYPE)
        Q_pool = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
        k_r = torch.full((n, 1, 1), 0.3, device=DEV, dtype=DTYPE)
        k_p = torch.ones((n, 1, 1), device=DEV, dtype=DTYPE)

        def read_bins(c_arr):
            if is_scram:
                c_flat = c_arr.reshape(n, S * A)
                c_read = torch.gather(c_flat, 1, perm_t).reshape(n, S, A)
            else:
                c_read = c_arr
            return count_to_bin(c_read)

        def bonus_from_bw(bins_arr, t_cur):
            if not use_bins:
                return torch.zeros_like(Q_pool)
            if m == "b3_shared" or m == "c1_avgpure":
                # b_w[:, 0..4] are contrasts relative to bin 5 (= 0); b_w[:, 5] is shared intercept (dropped in act!)
                contr = torch.cat([b_w[:, : NBINS - 1], torch.zeros((n, 1), device=DEV, dtype=DTYPE)], dim=1)
                return torch.gather(contr[:, None, :].expand(n, S, NBINS), 2, bins_arr)
            if m in ("c2_avghor", "c2_scram"):
                L_rem = max(T - t_cur, 0)  # remaining turns AFTER this turn: vanishes at t=T!
                return L_rem * torch.gather(b_w[:, None, :].expand(n, S, NBINS), 2, bins_arr)
            return torch.gather(b_w[:, None, :].expand(n, S, NBINS), 2, bins_arr)

        for t in range(1, T + 1):
            bins_old_all = read_bins(c)
            Q_eff = Q_pool + bonus_from_bw(bins_old_all, t)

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

            # Save pre-write values
            mu_old = Q_pool[N, s, a]
            V_old_mean = V_pool.mean(dim=1)
            Q_old_s2 = Q_pool[N, s2].clone()
            rho_old = rho_pool.clone()
            bin_old = bins_old_all[N, s, a]

            # Update sufficient statistics
            c[N, s, a] += 1.0
            H[N, s, a, s2] += 1.0
            Y[N, s, a] += y
            Y2[N, s, a] += y * y
            k_r, k_p = empirical_bayes_k(c, H, Y, Y2, S)

            # 1-step evaluate -> greedy policy -> re-evaluate current greedy policy
            if is_avg:
                rho_pool, h_pool, Q_pool = solve_avg(c, H, Y, p_all, k_r, k_p, I_S)
                bins_new_all = read_bins(c)
                a_gr = (Q_pool + bonus_from_bw(bins_new_all, t + 1)).argmax(dim=2)
                p_all.zero_()
                p_all.scatter_(2, a_gr[..., None], 1.0)
                rho_pool, h_pool, Q_pool = solve_avg(c, H, Y, p_all, k_r, k_p, I_S)
            else:
                V_pool, Q_pool = solve_disc(c, H, Y, p_all, g, k_r, k_p, I_S)
                bins_new_all = read_bins(c)
                a_gr = (Q_pool + bonus_from_bw(bins_new_all, t + 1)).argmax(dim=2)
                p_all.zero_()
                p_all.scatter_(2, a_gr[..., None], 1.0)
                V_pool, Q_pool = solve_disc(c, H, Y, p_all, g, k_r, k_p, I_S)

            if use_bins:
                a2 = a_gr[N, s2]
                bin_next = bins_new_all[N, s2, a2]

                if m in ("c2_avghor", "c2_scram"):
                    # Horizon-free rate yield y[bin] = E[rho_{t+1} - rho_t | bin_old]
                    drho = rho_pool - rho_old
                    oh = torch.zeros((n, NBINS), device=DEV, dtype=DTYPE)
                    oh.scatter_(1, bin_old[:, None], 1.0)
                    bin_cnt += oh
                    bin_sum += oh * drho[:, None]
                    # Ridge of 1 virtual zero-yield observation to avoid t=1 division by zero (starts at 0!)
                    b_w = bin_sum / (bin_cnt + 1.0)
                elif m in ("b3_shared", "c1_avgpure"):
                    # Features: [I(bin=0), I(bin=1), I(bin=2), I(bin=3), I(bin=4), 1_const]
                    # With b_w[5] = shared level, difference dphi has:
                    # - for discounted b3_shared: phi_old - g * phi_next (intercept has 1 - g!)
                    # - for average-pay c1_avgpure: [oh_old - oh_next (0..4), 1] (intercept = rate residual!)
                    phi_old = torch.zeros((n, NBINS), device=DEV, dtype=DTYPE)
                    m_lt5 = bin_old < NBINS - 1
                    idx_o = torch.clamp(bin_old, max=NBINS - 2)
                    phi_old.scatter_(1, idx_o[:, None], m_lt5.to(DTYPE)[:, None])
                    phi_old[:, NBINS - 1] = 1.0

                    phi_next = torch.zeros((n, NBINS), device=DEV, dtype=DTYPE)
                    m_lt5_n = bin_next < NBINS - 1
                    idx_n = torch.clamp(bin_next, max=NBINS - 2)
                    phi_next.scatter_(1, idx_n[:, None], m_lt5_n.to(DTYPE)[:, None])
                    phi_next[:, NBINS - 1] = 1.0

                    if m == "b3_shared":
                        delta = y + g * V_pool[N, s2] - mu_old
                        dphi = phi_old - g * phi_next
                    else:
                        delta = y - rho_pool + h_pool[N, s2] - mu_old
                        dphi = phi_old - phi_next
                        dphi[:, NBINS - 1] = 1.0  # shared rate offset Delta_rho

                    A_mat += phi_old[:, :, None] * dphi[:, None, :]
                    rhs += phi_old * delta[:, None]
                    b_w = torch.linalg.solve(A_mat + I_B, rhs[..., None])[..., 0]
                else:
                    phi_old = torch.zeros((n, NBINS), device=DEV, dtype=DTYPE)
                    phi_old.scatter_(1, bin_old[:, None], 1.0)
                    phi_next = torch.zeros((n, NBINS), device=DEV, dtype=DTYPE)
                    phi_next.scatter_(1, bin_next[:, None], 1.0)

                    if m == "b1_actcon":
                        # Only how the write changed act-contrasts at s2: (Q(s2,a2)-mean_a Q(s2))_{t+1} - ditto_t
                        Q_new_s2 = Q_pool[N, s2]
                        c_new = Q_new_s2[N, a2] - Q_new_s2.mean(dim=1)
                        c_old = Q_old_s2[N, a2] - Q_old_s2.mean(dim=1)
                        delta = g * (c_new - c_old)
                    elif m == "b2_noclimb":
                        # Strip global climb g*(mean V_{t+1} - mean V_t) from the discounted target
                        V_new_mean = V_pool.mean(dim=1)
                        delta = y + g * (V_pool[N, s2] - V_new_mean) - (mu_old - g * V_old_mean)
                    else:
                        delta = y + g * V_pool[N, s2] - mu_old

                    dphi = phi_old - g * phi_next
                    A_mat += phi_old[:, :, None] * dphi[:, None, :]
                    rhs += phi_old * delta[:, None]
                    b_w = torch.linalg.solve(A_mat + I_B, rhs[..., None])[..., 0]

            s = s2

            if t in (100, 500, 2000):
                z = (tot / t).cpu().numpy()
                if m == "base":
                    ref[t] = z.copy()
                    dstr = ""
                else:
                    dv = z - ref[t]
                    dstr = f" (Δbase={dv.mean():+.4f}±{dv.std()/np.sqrt(n):.4f})"
                bstr = ""
                if use_bins:
                    meds = np.median(b_w.cpu().numpy(), axis=0)
                    if m in ("c2_avghor", "c2_scram"):
                        # Print effective bonus at t=500/2000 and raw y*1000
                        bstr = " | 1000*y=" + ",".join(f"{1000*x:+.2f}" for x in meds)
                    elif m in ("b3_shared", "c1_avgpure"):
                        bstr = " | contr[0..4],lvl=" + ",".join(f"{x:+.2f}" for x in meds)
                    else:
                        bstr = " | bins[0..5]=" + ",".join(f"{x:+.2f}" for x in meds)
                print(f"  {m:10s} t={t:4d}: pay={z.mean():.4f}±{z.std()/np.sqrt(n):.4f}{dstr}{bstr}", flush=True)
    print(f"  [suite done in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    run_suite(S=6,  A=3, g=0.90, n=100, T=2000, run_avg=True)
    run_suite(S=60, A=3, g=0.90, n=50,  T=2000, run_avg=True)
    run_suite(S=60, A=3, g=0.99, n=50,  T=2000, run_avg=False)
