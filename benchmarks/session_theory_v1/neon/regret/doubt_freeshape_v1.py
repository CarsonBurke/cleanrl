"""CUDA test of Lead's drift check (4a658f82): FREE-SHAPE count-level critic Q(s,a; w) = Q_pool(s,a) + b[bin(c(s,a))]
with NO hand-chosen 1/sqrt(c+k) bonus shape, all bin weights b initialized at EXACT ZERO, no sign clip, no optimism.

Bins (6 free scalars, all starting at 0):
  bin 0: c == 0 (untried)
  bin 1: c == 1
  bin 2: c == 2
  bin 3: c in [3, 4]
  bin 4: c in [5, 9]
  bin 5: c >= 10

Learnt strictly online from lived transitions (s, w_t, a, r, s', w_{t+1}) via 6D LSTD(0):
  A += phi_old @ (phi_old - g * phi_next)^T
  rhs += phi_old * (r + g * V_pool_next - Q_pool_old)
  b = solve(A + I, rhs)     (tiny ridge I only for invertibility from t=1; b_0 = 0, NO positivity constraint!)

Compares online empirical-Bayes pooling (zero hand-set k) with and without free-shape count critic,
under both softmax (`eb_pool_sm` vs `eb_free_sm`) and noise-free greedy (`eb_pool_gr` vs `eb_free_gr`)."""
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


def pol(x):
    p = torch.exp(x - x.amax(dim=-1, keepdim=True))
    return p / p.sum(dim=-1, keepdim=True)


@torch.no_grad()
def solve_pool(c, H, Y, p_all, g, k_r, k_p, I_S):
    S = c.shape[2]
    R_hat = Y / (c + k_r)
    P_hat = (H + k_p[..., None] / S) / (c[..., None] + k_p[..., None])
    P_pi = torch.einsum("ncsa,ncsaz->ncsz", p_all, P_hat)
    R_pi = (p_all * R_hat).sum(dim=3)
    V = torch.linalg.solve(I_S - g * P_pi, R_pi[..., None])[..., 0]
    Q = R_hat + g * torch.einsum("ncsaz,ncz->ncsa", P_hat, V)
    return V, Q


@torch.no_grad()
def empirical_bayes_k(c, H, Y, Y2, S):
    pairs_tot = (c * torch.clamp(c - 1.0, min=0.0)).sum(dim=(2, 3), keepdim=True)
    pairs_hit = (H * torch.clamp(H - 1.0, min=0.0)).sum(dim=(2, 3, 4), keepdim=True)[..., 0]
    has_rep = pairs_tot >= 1.0
    rho = (pairs_hit + 0.5 * (1.0 + 1.0 / S) / 2.0) / (pairs_tot + 0.5)
    rho_c = torch.clamp(rho, min=1.0 / S + 1e-3, max=1.0 - 1e-4)
    k_p = torch.where(has_rep, (1.0 - rho_c) / (rho_c - 1.0 / S), torch.full_like(rho_c, 1.0))
    k_p = torch.clamp(k_p, min=1e-3, max=float(S) * 2.0)

    seen = c >= 1.0
    n_seen = seen.sum(dim=(2, 3), keepdim=True)
    mu_sa = Y / torch.clamp(c, min=1.0)
    mean_mu = (mu_sa * seen).sum(dim=(2, 3), keepdim=True) / torch.clamp(n_seen, min=1.0)
    tau2 = (((mu_sa - mean_mu) ** 2) * seen).sum(dim=(2, 3), keepdim=True) / torch.clamp(n_seen - 1.0, min=1.0)
    tau2 = torch.where(n_seen >= 2.0, torch.clamp(tau2, min=1e-4), torch.ones_like(tau2))
    df_w = torch.clamp(c - 1.0, min=0.0).sum(dim=(2, 3), keepdim=True)
    ss_w = torch.clamp(Y2 - (Y ** 2) / torch.clamp(c, min=1.0), min=0.0).sum(dim=(2, 3), keepdim=True)
    sig2 = ss_w / torch.clamp(df_w, min=1.0)
    k_r = torch.where(df_w >= 1.0, sig2 / tau2, torch.full_like(tau2, 0.3))
    k_r = torch.clamp(k_r, min=1e-4, max=10.0)
    return k_r, k_p


def count_to_bin(c):
    # Returns integer bin index in {0..5}: 0, 1, 2, 3-4, 5-9, 10+
    b = torch.zeros_like(c, dtype=torch.long)
    b = torch.where(c >= 1, torch.ones_like(b), b)
    b = torch.where(c >= 2, torch.full_like(b, 2), b)
    b = torch.where(c >= 3, torch.full_like(b, 3), b)
    b = torch.where(c >= 5, torch.full_like(b, 4), b)
    b = torch.where(c >= 10, torch.full_like(b, 5), b)
    return b


@torch.no_grad()
def run_suite(S, A, g, dir_a, n, T, et_grid):
    t0 = time.time()
    P, R = make_tables(n, S, A, dir_a=dir_a, seed=1)
    cum = P.cumsum(dim=3)
    I_S = torch.eye(S, device=DEV, dtype=DTYPE)
    I_B = torch.eye(NBINS, device=DEV, dtype=DTYPE)
    rng = np.random.default_rng(2)
    U_all = torch.tensor(rng.random((T, n, 1)), device=DEV, dtype=DTYPE)
    W_all = torch.tensor(rng.random((T, n, 1)), device=DEV, dtype=DTYPE)

    print(f"\n=== FREE-SHAPE S={S}, A={A}, g={g}, dir={dir_a}, n={n}, T={T} ===", flush=True)
    configs = [
        ("eb_pool_sm", False, False),
        ("eb_free_sm", True,  False),
        ("eb_pool_gr", False, True),
        ("eb_free_gr", True,  True),
    ]
    ref_sm = {}
    ref_gr = {}

    for name, use_free, is_greedy in configs:
        E = torch.tensor([0.0] if is_greedy else et_grid, device=DEV, dtype=DTYPE)
        C = len(E)
        N = torch.arange(n, device=DEV)[:, None]
        L = torch.arange(C, device=DEV)[None, :]

        th = torch.zeros((n, C, S, A), device=DEV, dtype=DTYPE)
        c = torch.zeros((n, C, S, A), device=DEV, dtype=DTYPE)
        H = torch.zeros((n, C, S, A, S), device=DEV, dtype=DTYPE)
        Y = torch.zeros((n, C, S, A), device=DEV, dtype=DTYPE)
        Y2 = torch.zeros((n, C, S, A), device=DEV, dtype=DTYPE)
        s = torch.zeros((n, C), device=DEV, dtype=torch.long)
        tot = torch.zeros((n, C), device=DEV, dtype=DTYPE)

        # 6D LSTD(0) stats for free count-bin weights (initialized at exact 0!)
        A_mat = torch.zeros((n, C, NBINS, NBINS), device=DEV, dtype=DTYPE)
        rhs = torch.zeros((n, C, NBINS), device=DEV, dtype=DTYPE)
        b_w = torch.zeros((n, C, NBINS), device=DEV, dtype=DTYPE)

        p_all = torch.full((n, C, S, A), 1.0 / A, device=DEV, dtype=DTYPE)
        V_pool = torch.zeros((n, C, S), device=DEV, dtype=DTYPE)
        Q_pool = torch.zeros((n, C, S, A), device=DEV, dtype=DTYPE)
        k_r = torch.full((n, C, 1, 1), 0.3, device=DEV, dtype=DTYPE)
        k_p = torch.ones((n, C, 1, 1), device=DEV, dtype=DTYPE)

        for t in range(1, T + 1):
            if use_free:
                bins_all = count_to_bin(c)  # (n, C, S, A)
                bonus_all = torch.gather(b_w[:, :, None, :].expand(n, C, S, NBINS), 3, bins_all)
                Q_eff = Q_pool + bonus_all
            else:
                Q_eff = Q_pool

            U = U_all[t - 1]
            W = W_all[t - 1]
            if is_greedy:
                q_s = Q_eff[N, L, s]
                qmax = q_s.amax(dim=2, keepdim=True)
                ties = (q_s >= qmax - 1e-12).to(DTYPE)
                tie_p = ties / ties.sum(dim=2, keepdim=True)
                a = torch.clamp((tie_p.cumsum(dim=2) < U[:, :, None]).sum(dim=2), max=A - 1)
            else:
                p_s = pol(th[N, L, s])
                a = torch.clamp((p_s.cumsum(dim=2) < U[:, :, None]).sum(dim=2), max=A - 1)

            s2 = torch.clamp((cum[N, s, a] < W[:, :, None]).sum(dim=2), max=S - 1)
            y = R[N, s, a]
            tot += y

            mu_old = Q_pool[N, L, s, a]
            bin_old = count_to_bin(c[N, L, s, a])  # (n, C)

            c[N, L, s, a] += 1.0
            H[N, L, s, a, s2] += 1.0
            Y[N, L, s, a] += y
            Y2[N, L, s, a] += y * y
            k_r, k_p = empirical_bayes_k(c, H, Y, Y2, S)

            if not is_greedy:
                q_s = Q_eff[N, L, s]
                p_s = pol(th[N, L, s])
                th[N, L, s] += E[None, :, None] * (q_s - (p_s * q_s).sum(dim=2, keepdim=True))
                p_all = pol(th)
                V_pool, Q_pool = solve_pool(c, H, Y, p_all, g, k_r, k_p, I_S)
            else:
                V_pool, Q_pool = solve_pool(c, H, Y, p_all, g, k_r, k_p, I_S)
                if use_free:
                    bins_all = count_to_bin(c)
                    bonus_all = torch.gather(b_w[:, :, None, :].expand(n, C, S, NBINS), 3, bins_all)
                    q_tmp = Q_pool + bonus_all
                else:
                    q_tmp = Q_pool
                a_gr = q_tmp.argmax(dim=3)
                p_all.zero_()
                p_all.scatter_(3, a_gr[..., None], 1.0)
                V_pool, Q_pool = solve_pool(c, H, Y, p_all, g, k_r, k_p, I_S)

            if use_free:
                # Build one-hot phi_old (n,C,NBINS) and expected phi_next (n,C,NBINS) at s2 under p_all
                phi_old = torch.zeros((n, C, NBINS), device=DEV, dtype=DTYPE)
                phi_old.scatter_(2, bin_old[..., None], 1.0)

                bins_s2 = count_to_bin(c[N, L, s2])  # (n, C, A)
                p_s2 = p_all[N, L, s2]               # (n, C, A)
                phi_next = torch.zeros((n, C, NBINS), device=DEV, dtype=DTYPE)
                phi_next.scatter_add_(2, bins_s2, p_s2)

                delta_mu = y + g * V_pool[N, L, s2] - mu_old
                dphi = phi_old - g * phi_next
                A_mat += phi_old[..., :, None] * dphi[..., None, :]
                rhs += phi_old * delta_mu[..., None]
                b_w = torch.linalg.solve(A_mat + I_B, rhs[..., None])[..., 0]

            s = s2

            if t in (100, 500, 2000):
                z = (tot / t).cpu().numpy()
                qmean = z.mean(0)
                bi = int(qmean.argmax())
                se = z[:, bi].std() / np.sqrt(n)
                if name == "eb_pool_sm":
                    ref_sm[t] = z[:, bi].copy()
                    dstr = ""
                elif name == "eb_free_sm":
                    dv = z[:, bi] - ref_sm[t]
                    dstr = f" (vs pool_sm {dv.mean():+.4f}±{dv.std()/np.sqrt(n):.4f})"
                elif name == "eb_pool_gr":
                    ref_gr[t] = z[:, bi].copy()
                    dv = z[:, bi] - ref_sm[t]
                    dstr = f" (vs pool_sm {dv.mean():+.4f}±{dv.std()/np.sqrt(n):.4f})"
                else:
                    dv_gr = z[:, bi] - ref_gr[t]
                    dv_sm = z[:, bi] - ref_sm[t]
                    dstr = f" (vs pool_gr {dv_gr.mean():+.4f}±{dv_gr.std()/np.sqrt(n):.4f}, vs pool_sm {dv_sm.mean():+.4f}±{dv_sm.std()/np.sqrt(n):.4f})"

                bstr = ""
                if use_free:
                    meds = np.median(b_w[:, bi].cpu().numpy(), axis=0)
                    bstr = " | bins[0,1,2,3-4,5-9,10+]=" + ",".join(f"{x:+.2f}" for x in meds)
                print(f"  {name:10s} t={t:4d}: (η={E[bi].item():g}) pay={qmean[bi]:.4f}±{se:.4f}{dstr}{bstr}", flush=True)
    print(f"  [done in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    run_suite(S=6,  A=3, g=0.90, dir_a=0.30, n=100, T=2000, et_grid=[0.3, 1.0, 3.0])
    run_suite(S=60, A=3, g=0.90, dir_a=0.30, n=50,  T=2000, et_grid=[1.0, 3.0])
    run_suite(S=60, A=3, g=0.99, dir_a=0.30, n=50,  T=2000, et_grid=[1.0, 3.0])
    run_suite(S=60, A=3, g=0.99, dir_a=0.03, n=50,  T=2000, et_grid=[1.0, 3.0])
