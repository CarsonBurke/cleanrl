"""CUDA test of Lead's Point 4: critic Q(x; mu, v) = Q_pool(s,a) + beta * d(s,a) learnt from lived pay
within one life, starting at beta_0 = 0 (no optimism, no bonus, no closed-form VoI, no beta >= 0 clip).

Suites (exact 332 table generator, seed=1, same RNG draws across all methods):
  1. S=6,  A=3, g=0.90, dir=0.30 (n=100, T=2000) -- exact 332 tables (true alpha0=1.8)
  2. S=60, A=3, g=0.90, dir=0.30 (n=50,  T=2000) -- 10x states, fixed g=0.90 (true alpha0=18.0)
  3. S=60, A=3, g=0.99, dir=0.30 (n=50,  T=2000) -- 10x states, horizon matched to S (g/(S(1-g))=1.65)
  4. S=60, A=3, g=0.99, dir=0.03 (n=50,  T=2000) -- 10x states, matched sparsity (true alpha0=1.8)

Methods:
  - pool_sm    : neutral-prior pooling, softmax th += eta*(Q-V), beta=0 (fixed k grid)
  - doubt_sm   : same + beta * 1/sqrt(c+k), beta learnt via 1D LSTD(0) on lived rows (beta_0=0)
  - doubt_std  : same + beta * plug-in posterior std sd(R + g V(s')), beta learnt via 1D LSTD(0)
  - eb_pool_sm : online empirical-Bayes (k_R, alpha_0) from repeat counts (zero hand-set k!), beta=0
  - eb_doubt_sm: online empirical-Bayes (k_R, alpha_0) + beta * posterior std, beta learnt via 1D LSTD(0)
  - eb_pool_gr : deterministic greedy on empirical-Bayes Q_pool (noise-free, beta=0)
  - eb_doubt_gr: deterministic greedy on empirical-Bayes Q_pool + beta * posterior std (noise-free, beta_0=0)
"""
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


def pol(x):
    p = torch.exp(x - x.amax(dim=-1, keepdim=True))
    return p / p.sum(dim=-1, keepdim=True)


@torch.no_grad()
def opt_pay(P, R, g):
    n, S, A = R.shape
    Q = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
    iters = 400 if g <= 0.91 else 1500
    for _ in range(iters):
        Q = R + g * torch.einsum("nsaz,nz->nsa", P, Q.amax(dim=2))
    pi = Q.argmax(dim=2)
    idx = pi[:, :, None, None].expand(n, S, 1, S)
    PP = torch.gather(P, 2, idx)[:, :, 0, :]
    Rpi = torch.gather(R, 2, pi[:, :, None])[:, :, 0]
    mu = torch.full((n, S), 1.0 / S, device=DEV, dtype=DTYPE)
    for _ in range(2000):
        mu = 0.5 * mu + 0.5 * torch.einsum("ns,nsz->nz", mu, PP)
    return (mu * Rpi).sum(dim=1).mean().item()


@torch.no_grad()
def solve_pool(c, H, Y, p_all, g, k_r, k_p, I_S):
    # c: (n,C,S,A), H: (n,C,S,A,S), Y: (n,C,S,A), k_r/k_p: broadcastable to (n,C,1,1)
    S = c.shape[2]
    R_hat = Y / (c + k_r)
    P_hat = (H + k_p[..., None] / S) / (c[..., None] + k_p[..., None])
    P_pi = torch.einsum("ncsa,ncsaz->ncsz", p_all, P_hat)
    R_pi = (p_all * R_hat).sum(dim=3)
    V = torch.linalg.solve(I_S - g * P_pi, R_pi[..., None])[..., 0]
    Q = R_hat + g * torch.einsum("ncsaz,ncz->ncsa", P_hat, V)
    return V, Q, R_hat, P_hat


@torch.no_grad()
def empirical_bayes_k(c, H, Y, Y2, S):
    # Method-of-moments online empirical Bayes from lived repeats (zero hand-set k after 1st repeat!):
    # 1) Transition concentration alpha_0 from repeat-landing collision rate rho = (1 + alpha0/S)/(1 + alpha0)
    #    => alpha0 = (1 - rho) / (rho - 1/S).
    pairs_tot = (c * torch.clamp(c - 1.0, min=0.0)).sum(dim=(2, 3), keepdim=True)
    pairs_hit = (H * torch.clamp(H - 1.0, min=0.0)).sum(dim=(2, 3, 4), keepdim=True)[..., 0]
    has_rep = pairs_tot >= 1.0
    # Regularize collision rate only by 1/2 virtual pair before repeats arrive
    rho = (pairs_hit + 0.5 * (1.0 + 1.0 / S) / 2.0) / (pairs_tot + 0.5)
    # Clip rho strictly inside (1/S + 1e-4, 1 - 1e-4) to avoid division by zero
    rho_c = torch.clamp(rho, min=1.0 / S + 1e-3, max=1.0 - 1e-4)
    k_p = torch.where(has_rep, (1.0 - rho_c) / (rho_c - 1.0 / S), torch.full_like(rho_c, 1.0))
    k_p = torch.clamp(k_p, min=1e-3, max=float(S) * 2.0)

    # 2) Reward noise-to-signal k_r = sigma_within^2 / tau_between^2
    # Within-pair sum of squared residuals: sum(y^2) - Y^2 / c over c >= 2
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
    return k_r, k_p, sig2, tau2


@torch.no_grad()
def compute_doubt(c, V, R_hat, P_hat, g, k_r, k_p, sig2, tau2, kind):
    if kind == "inv_sqrt":
        return 1.0 / torch.sqrt(c + k_p)
    # Exact plug-in posterior std of R(s,a) + g P(.|s,a) V:
    # Var(R | data) = tau2 * sig2 / (c * tau2 + sig2) = tau2 / (c / k_r + 1)
    # For deterministic rewards (k_r -> 0), Var(R|c=0)=tau2 and Var(R|c>=1) -> 0!
    var_R_post = tau2 / (c / k_r + 1.0)
    EV = torch.einsum("ncsaz,ncz->ncsa", P_hat, V)
    EV2 = torch.einsum("ncsaz,ncz->ncsa", P_hat, V ** 2)
    var_V = torch.clamp(EV2 - EV ** 2, min=0.0)
    var_P_post = (g ** 2) * var_V / (c + k_p + 1.0)
    return torch.sqrt(torch.clamp(var_R_post + var_P_post, min=1e-12))


@torch.no_grad()
def run_suite(S, A, g, dir_a, n, T, et_grid, k_grid):
    t0 = time.time()
    P, R = make_tables(n, S, A, dir_a=dir_a, seed=1)
    opt = opt_pay(P, R, g)
    cum = P.cumsum(dim=3)
    I_S = torch.eye(S, device=DEV, dtype=DTYPE)
    # Pre-generate identical RNG draws for all methods (exact match to numpy seed=2)
    rng = np.random.default_rng(2)
    U_all = torch.tensor(rng.random((T, n, 1)), device=DEV, dtype=DTYPE)
    W_all = torch.tensor(rng.random((T, n, 1)), device=DEV, dtype=DTYPE)

    print(f"\n=== S={S}, A={A}, g={g}, dir={dir_a}, n={n}, T={T} (best fixed={opt:.4f}) ===", flush=True)
    configs = [
        # (name, use_doubt, is_greedy, use_eb, d_kind)
        ("pool_sm",     False, False, False, "inv_sqrt"),
        ("doubt_sm",    True,  False, False, "inv_sqrt"),
        ("doubt_std",   True,  False, False, "post_std"),
        ("eb_pool_sm",  False, False, True,  "post_std"),
        ("eb_doubt_sm", True,  False, True,  "post_std"),
        ("eb_pool_gr",  False, True,  True,  "post_std"),
        ("eb_doubt_gr", True,  True,  True,  "post_std"),
    ]
    ref_z = {}
    for name, use_doubt, is_greedy, use_eb, d_kind in configs:
        et = [0.0] if is_greedy else et_grid
        ks = [1.0] if use_eb else k_grid
        E_np, K_np = np.meshgrid(et, ks, indexing="ij")
        E = torch.tensor(E_np.ravel(), device=DEV, dtype=DTYPE)
        K = torch.tensor(K_np.ravel(), device=DEV, dtype=DTYPE)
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

        num = torch.zeros((n, C), device=DEV, dtype=DTYPE)
        den = torch.zeros((n, C), device=DEV, dtype=DTYPE)
        beta = torch.zeros((n, C), device=DEV, dtype=DTYPE)

        p_all = torch.full((n, C, S, A), 1.0 / A, device=DEV, dtype=DTYPE)
        V_pool = torch.zeros((n, C, S), device=DEV, dtype=DTYPE)
        Q_pool = torch.zeros((n, C, S, A), device=DEV, dtype=DTYPE)
        R_hat = torch.zeros((n, C, S, A), device=DEV, dtype=DTYPE)
        P_hat = torch.full((n, C, S, A, S), 1.0 / S, device=DEV, dtype=DTYPE)
        kk = K[None, :, None, None]
        sig2 = torch.ones((n, C, 1, 1), device=DEV, dtype=DTYPE)
        tau2 = torch.ones((n, C, 1, 1), device=DEV, dtype=DTYPE)
        k_r, k_p = (torch.full_like(sig2, 0.3), torch.ones_like(sig2)) if use_eb else (kk, kk)
        d_all = compute_doubt(c, V_pool, R_hat, P_hat, g, k_r, k_p, sig2, tau2, d_kind)

        for t in range(1, T + 1):
            Q_eff = Q_pool + beta[:, :, None, None] * d_all if use_doubt else Q_pool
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
            d_old = d_all[N, L, s, a]

            c[N, L, s, a] += 1.0
            H[N, L, s, a, s2] += 1.0
            Y[N, L, s, a] += y
            Y2[N, L, s, a] += y * y

            if use_eb:
                k_r, k_p, sig2, tau2 = empirical_bayes_k(c, H, Y, Y2, S)

            if not is_greedy:
                q_s = Q_eff[N, L, s]
                p_s = pol(th[N, L, s])
                th[N, L, s] += E[None, :, None] * (q_s - (p_s * q_s).sum(dim=2, keepdim=True))
                p_all = pol(th)
                V_pool, Q_pool, R_hat, P_hat = solve_pool(c, H, Y, p_all, g, k_r, k_p, I_S)
                d_all = compute_doubt(c, V_pool, R_hat, P_hat, g, k_r, k_p, sig2, tau2, d_kind)
            else:
                # 1-step policy evaluation -> greedy update -> re-evaluate current greedy policy
                V_pool, Q_pool, R_hat, P_hat = solve_pool(c, H, Y, p_all, g, k_r, k_p, I_S)
                d_all = compute_doubt(c, V_pool, R_hat, P_hat, g, k_r, k_p, sig2, tau2, d_kind)
                q_tmp = Q_pool + beta[:, :, None, None] * d_all if use_doubt else Q_pool
                a_gr = q_tmp.argmax(dim=3)
                p_all.zero_()
                p_all.scatter_(3, a_gr[..., None], 1.0)
                V_pool, Q_pool, R_hat, P_hat = solve_pool(c, H, Y, p_all, g, k_r, k_p, I_S)
                d_all = compute_doubt(c, V_pool, R_hat, P_hat, g, k_r, k_p, sig2, tau2, d_kind)

            if use_doubt:
                V_next = V_pool[N, L, s2]
                d_next = (p_all[N, L, s2] * d_all[N, L, s2]).sum(dim=2)
                delta_mu = y + g * V_next - mu_old
                delta_d = d_old - g * d_next
                num += d_old * delta_mu
                den += d_old * delta_d
                beta = num / torch.clamp(den + 1.0, min=1.0)

            s = s2

            if t in (100, 500, 2000):
                z = (tot / t).cpu().numpy()
                qmean = z.mean(0)
                bi = int(qmean.argmax())
                se = z[:, bi].std() / np.sqrt(n)
                if name == "pool_sm":
                    ref_z[t] = z[:, bi].copy()
                    diff_str = ""
                else:
                    dv = z[:, bi] - ref_z[t]
                    diff_str = f" (Δ={dv.mean():+.4f}±{dv.std()/np.sqrt(n):.4f})"
                b_vec = beta[:, bi].cpu().numpy()
                b_str = f" | β med={np.median(b_vec):+.3f} >0:{(b_vec>0).mean():.2f}" if use_doubt else ""
                eb_str = (
                    f" | kR={k_r[:, bi].median().item():.3f} kP={k_p[:, bi].median().item():.2f}"
                    if use_eb
                    else ""
                )
                print(
                    f"  {name:11s} t={t:4d}: (η={E[bi].item():g},k={K[bi].item():g}) pay={qmean[bi]:.4f}±{se:.4f}{diff_str}{b_str}{eb_str}",
                    flush=True,
                )
    print(f"  [suite done in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    run_suite(S=6,  A=3, g=0.90, dir_a=0.30, n=100, T=2000, et_grid=[0.1, 0.3, 1.0, 3.0], k_grid=[0.03, 0.3, 1.0])
    run_suite(S=60, A=3, g=0.90, dir_a=0.30, n=50,  T=2000, et_grid=[0.1, 0.3, 1.0, 3.0], k_grid=[0.3, 1.0, 10.0])
    run_suite(S=60, A=3, g=0.99, dir_a=0.30, n=50,  T=2000, et_grid=[0.1, 0.3, 1.0, 3.0], k_grid=[0.3, 1.0, 10.0])
    run_suite(S=60, A=3, g=0.99, dir_a=0.03, n=50,  T=2000, et_grid=[0.1, 0.3, 1.0, 3.0], k_grid=[0.3, 1.0, 3.0])
