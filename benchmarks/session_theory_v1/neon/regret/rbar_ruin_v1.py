"""Questions 2 & 3 (8703741f):
  Suite 1 (Q2a): Cost once everything is known (c >= 1 everywhere, T=4000, early [1..1000] & late [2001..4000]):
                 noiseless vs noisy rewards, homogeneous vs heterogeneous state baselines.
  Suite 2 (Q2b + Q3):
    - Ruinous rows: many-cliffs bodies (S=60 A=10 and S=6 A=20: 1 act +1, 1 act 0, rest -10)
                    and heterogeneous-state bodies (S=60 A=10: mu_s ~ N(0,3) + eps).
    - Minimal separating bodies (Q3):
        * S=2, A=2 alternating: s_hi=(+10,+100), s_lo=(0,-100) [separates rho/rbar from Bayes!]
        * S=2, A=10 alternating: s_hi=(all +10), s_lo=(0, 9 cliffs at -100) [separates rho from rbar!]
        * S=1, A=10 bandit: (+1, +2, 8 cliffs at -50) [separates rbar vs rho vs seen!]
All CUDA, single-threaded CPU maths, seed 1."""
import sys
import time
import numpy as np
import torch

DEV = torch.device("cuda")
DTYPE = torch.float64


@torch.no_grad()
def true_opt_pay(P, R, g):
    n, S, A, _ = P.shape
    I_S = torch.eye(S, device=DEV, dtype=DTYPE)
    pi = torch.zeros((n, S), device=DEV, dtype=torch.long)
    N = torch.arange(n, device=DEV)[:, None]
    Ss = torch.arange(S, device=DEV)[None, :]
    for _ in range(40):
        P_pi = P[N, Ss, pi]
        R_pi = R[N, Ss, pi]
        V = torch.linalg.solve(I_S - g * P_pi, R_pi[..., None])[..., 0]
        Q = R + g * torch.einsum("nsaz,nz->nsa", P, V)
        pi_new = Q.argmax(dim=2)
        if torch.equal(pi_new, pi):
            break
        pi = pi_new
    P_pi = P[N, Ss, pi]
    R_pi = R[N, Ss, pi]
    d = torch.full((n, S), 1.0 / S, device=DEV, dtype=DTYPE)
    for _ in range(200):
        d = torch.bmm(d[:, None, :], P_pi)[:, 0, :]
    return (d * R_pi).sum(dim=1).cpu().numpy()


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
    df_w = torch.clamp(c - 1.0, min=0.0).sum(dim=(1, 2), keepdim=True)
    ss_w = torch.clamp(Y2 - (Y ** 2) / torch.clamp(c, min=1.0), min=0.0).sum(dim=(1, 2), keepdim=True)
    sig2 = ss_w / torch.clamp(df_w, min=1.0)
    k_r = torch.where((df_w >= 1.0) & (n_seen >= 2.0), sig2 / torch.clamp(tau2, min=1e-18), torch.full_like(tau2, 0.3))
    k_r = torch.clamp(k_r, min=1e-4, max=10.0)
    return k_r, k_p, mean_mu, mu_sa, seen, n_seen


@torch.no_grad()
def seen_quantile(mu_sa, seen, n_seen, q):
    n = mu_sa.shape[0]
    vals = torch.where(seen, mu_sa, torch.full_like(mu_sa, float("inf"))).reshape(n, -1)
    svals, _ = torch.sort(vals, dim=1)
    ns = n_seen.reshape(n).to(torch.long)
    pos = q * torch.clamp(ns - 1, min=0).to(DTYPE)
    lo = torch.floor(pos).to(torch.long)
    hi = torch.ceil(pos).to(torch.long)
    frac = pos - lo.to(DTYPE)
    N = torch.arange(n, device=DEV)
    v = (1.0 - frac) * svals[N, lo] + frac * svals[N, hi]
    return v[:, None, None]


@torch.no_grad()
def solve_disc(R_hat, P_hat, p_all, g, I_S):
    P_pi = torch.einsum("nsa,nsaz->nsz", p_all, P_hat)
    R_pi = (p_all * R_hat).sum(dim=2)
    V = torch.linalg.solve(I_S - g * P_pi, R_pi[..., None])[..., 0]
    Q = R_hat + g * torch.einsum("nsaz,nz->nsa", P_hat, V)
    return V, Q


@torch.no_grad()
def run_agent(P, R, g, T, prior_mode, U_all, W_all, noise_all=None, eta=None, prefill_one=False, fixed_ties=False):
    n, S, A, _ = P.shape
    cum = P.cumsum(dim=3)
    I_S = torch.eye(S, device=DEV, dtype=DTYPE)
    N = torch.arange(n, device=DEV)

    c = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
    H = torch.zeros((n, S, A, S), device=DEV, dtype=DTYPE)
    Y = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
    Y2 = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
    s = torch.zeros(n, device=DEV, dtype=torch.long)
    tot = torch.zeros(n, device=DEV, dtype=DTYPE)
    tot_late = torch.zeros(n, device=DEV, dtype=DTYPE)
    p_all = torch.full((n, S, A), 1.0 / A, device=DEV, dtype=DTYPE)
    Q_pool = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
    rho_prev = torch.zeros((n, 1, 1), device=DEV, dtype=DTYPE)
    t_eff = 0

    if prefill_one:
        # Visit every (s,a) once so everything is "known" (c>=1 everywhere) before measuring cost
        prng = np.random.default_rng(777)
        W_pre = torch.tensor(prng.random((S, A, n)), device=DEV, dtype=DTYPE)
        eps_pre = torch.tensor(prng.normal(size=(S, A, n)), device=DEV, dtype=DTYPE) if noise_all is not None else None
        for ss in range(S):
            for aa in range(A):
                s2p = torch.clamp((cum[:, ss, aa] < W_pre[ss, aa, :, None]).sum(dim=1), max=S - 1)
                yp = R[:, ss, aa] + (eps_pre[ss, aa] if eps_pre is not None else 0.0)
                c[:, ss, aa] += 1.0
                H[N, ss, aa, s2p] += 1.0
                Y[:, ss, aa] += yp
                Y2[:, ss, aa] += yp * yp
                tot += yp
                t_eff += 1
        k_r, k_p, mean_mu, mu_sa, seen, n_seen = empirical_bayes_k(c, H, Y, Y2, S)
        mu0 = mean_mu if prior_mode in ("seen", "rho") else (tot / t_eff)[:, None, None]
        if prior_mode.startswith("q"):
            mu0 = seen_quantile(mu_sa, seen, n_seen, float(prior_mode[1:]) / 100.0)
        R_hat = mu0 + (Y - c * mu0) / (c + k_r)
        P_hat = (H + k_p[..., None] / S) / (c[..., None] + k_p[..., None])
        V_pool, Q_pool = solve_disc(R_hat, P_hat, p_all, g, I_S)
        a_gr = Q_pool.argmax(dim=2)
        p_all.zero_()
        p_all.scatter_(2, a_gr[..., None], 1.0)
        V_pool, Q_pool = solve_disc(R_hat, P_hat, p_all, g, I_S)
        rho_prev = ((1.0 - g) * V_pool.mean(dim=1))[:, None, None]
        tot_run = torch.zeros(n, device=DEV, dtype=DTYPE)
    else:
        tot_run = tot

    half = T // 2
    for t in range(1, T + 1):
        U = U_all[t - 1]
        W = W_all[t - 1]
        if eta is None:
            q_s = Q_pool[N, s]
            if fixed_ties:
                a = q_s.argmax(dim=1)
            else:
                qmax = q_s.amax(dim=1, keepdim=True)
                ties = (q_s >= qmax - 1e-12 * torch.clamp(qmax.abs(), min=1.0)).to(DTYPE)
                probs = ties / ties.sum(dim=1, keepdim=True)
                a = torch.clamp((probs.cumsum(dim=1) < U[:, None]).sum(dim=1), max=A - 1)
        else:
            probs = p_all[N, s]
            a = torch.clamp((probs.cumsum(dim=1) < U[:, None]).sum(dim=1), max=A - 1)
        s2 = torch.clamp((cum[N, s, a] < W[:, None]).sum(dim=1), max=S - 1)
        y_true = R[N, s, a]
        y = y_true + (noise_all[t - 1] if noise_all is not None else 0.0)
        tot = tot + y
        if prefill_one:
            tot_run = tot_run + y_true
        else:
            tot_run = tot_run + y_true
        if t > half:
            tot_late = tot_late + y_true
        t_eff += 1

        c[N, s, a] += 1.0
        H[N, s, a, s2] += 1.0
        Y[N, s, a] += y
        Y2[N, s, a] += y * y

        k_r, k_p, mean_mu, mu_sa, seen, n_seen = empirical_bayes_k(c, H, Y, Y2, S)
        if prior_mode == "seen":
            mu0 = mean_mu
        elif prior_mode == "rbar":
            mu0 = (tot / t_eff)[:, None, None]
        elif prior_mode == "rho":
            mu0 = (tot / t_eff)[:, None, None] if t_eff == 1 else rho_prev
        elif prior_mode.startswith("q"):
            mu0 = seen_quantile(mu_sa, seen, n_seen, float(prior_mode[1:]) / 100.0)
        else:
            raise ValueError(prior_mode)

        R_hat = mu0 + (Y - c * mu0) / (c + k_r)
        P_hat = (H + k_p[..., None] / S) / (c[..., None] + k_p[..., None])
        V_pool, Q_pool = solve_disc(R_hat, P_hat, p_all, g, I_S)

        if eta is None:
            a_gr = Q_pool.argmax(dim=2)
            p_all.zero_()
            p_all.scatter_(2, a_gr[..., None], 1.0)
        else:
            logp = torch.log(torch.clamp(p_all, min=1e-30)) + eta * Q_pool
            logp = logp - logp.amax(dim=2, keepdim=True)
            p_all = torch.softmax(logp, dim=2)
        V_pool, Q_pool = solve_disc(R_hat, P_hat, p_all, g, I_S)
        rho_prev = ((1.0 - g) * V_pool.mean(dim=1))[:, None, None]
        s = s2

    return (tot_run / T).cpu().numpy(), (tot_late / (T - half)).cpu().numpy(), (c > 0).to(DTYPE).mean().item()


def eval_suite(label, P, R, g=0.90, T=2000, noise_std=0.0, prefill_one=False, fixed_ties=False, etas=(0.03, 0.3, 3.0)):
    t0 = time.time()
    n, S, A, _ = P.shape
    opt = true_opt_pay(P, R, g)
    rng = np.random.default_rng(2)
    U_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    W_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    noise_all = torch.tensor(rng.normal(0.0, noise_std, size=(T, n)), device=DEV, dtype=DTYPE) if noise_std > 0 else None

    print(f"\n=== [{label}] S={S}, A={A}, g={g}, T={T}, n={n}, noise={noise_std}, prefill={prefill_one} (opt={opt.mean():+.4f}) ===", flush=True)
    res = {}
    for pm in ("seen", "rbar", "rho", "q90"):
        z, zl, cov = run_agent(P, R, g, T, pm, U_all, W_all, noise_all=noise_all, prefill_one=prefill_one, fixed_ties=fixed_ties)
        res[pm] = (z, zl)
        if pm == "seen":
            dstr = ""
        else:
            dv = z - res["seen"][0]
            dvl = zl - res["seen"][1]
            dstr = f" (Δ={dv.mean():+.4f}±{dv.std()/np.sqrt(n):.4f}, Δlate={dvl.mean():+.4f})"
        print(f"  {pm:7s}: all={z.mean():+.4f} late={zl.mean():+.4f}{dstr} | tried={cov:.2f}", flush=True)

    r_std = float(R.std().item())
    best_z, best_zl, best_eta, best_cov = None, None, None, 0.0
    for eb in etas:
        eta = eb / max(r_std, 1e-6) * (1.0 - g) / 0.1
        z, zl, cov = run_agent(P, R, g, T, "seen", U_all, W_all, noise_all=noise_all, eta=eta, prefill_one=prefill_one)
        if best_z is None or z.mean() > best_z.mean():
            best_z, best_zl, best_eta, best_cov = z, zl, eb, cov
    dv_sm = res["rbar"][0] - best_z
    print(f"  sm_best: all={best_z.mean():+.4f} late={best_zl.mean():+.4f} (eta*={best_eta}) | tried={best_cov:.2f}", flush=True)
    print(f"  -> rbar - sm_best = {dv_sm.mean():+.4f}±{dv_sm.std()/np.sqrt(n):.4f} [{time.time()-t0:.1f}s]", flush=True)


def run_suite_1():
    # Q2a: Cost once everything is known (c >= 1 everywhere, T=4000)
    r = np.random.default_rng(1)
    # 1) S=6, A=3 noiseless homogeneous
    P6 = torch.tensor(r.dirichlet(np.ones(6) * 0.3, (50, 6, 3)), device=DEV, dtype=DTYPE)
    R6 = torch.tensor(r.normal(size=(50, 6, 3)), device=DEV, dtype=DTYPE)
    eval_suite("Q2a_known_S6_noiseless", P6, R6, g=0.90, T=4000, noise_std=0.0, prefill_one=True)
    eval_suite("Q2a_known_S6_noisy1",    P6, R6, g=0.90, T=4000, noise_std=1.0, prefill_one=True)

    # 2) S=6, A=3 noisy heterogeneous state baselines (mu_s ~ N(0, 3) + eps ~ N(0, 1))
    mu6 = r.normal(0.0, 3.0, size=(50, 6, 1))
    R6h = torch.tensor(mu6 + r.normal(size=(50, 6, 3)), device=DEV, dtype=DTYPE)
    eval_suite("Q2a_known_S6_hetero_noisy1", P6, R6h, g=0.90, T=4000, noise_std=1.0, prefill_one=True)
    eval_suite("Q2a_birth_S6_hetero_noisy1", P6, R6h, g=0.90, T=4000, noise_std=1.0, prefill_one=False)

    # 3) S=60, A=3 noisy heterogeneous (prefill c>=1)
    P60 = torch.tensor(r.dirichlet(np.ones(60) * 0.3, (50, 60, 3)), device=DEV, dtype=DTYPE)
    mu60 = r.normal(0.0, 3.0, size=(50, 60, 1))
    R60h = torch.tensor(mu60 + r.normal(size=(50, 60, 3)), device=DEV, dtype=DTYPE)
    eval_suite("Q2a_known_S60_hetero_noisy1", P60, R60h, g=0.90, T=2000, noise_std=1.0, prefill_one=True)


def run_suite_2():
    r = np.random.default_rng(1)
    # Q2b-1: Many-cliffs body (S=60, A=10: 1 act +1, 1 act 0, 8 cliffs -10, shuffled per state)
    P60_10 = torch.tensor(r.dirichlet(np.ones(60) * 0.3, (50, 60, 10)), device=DEV, dtype=DTYPE)
    R_cliff = np.full((50, 60, 10), -10.0)
    for i in range(50):
        for s in range(60):
            perm = r.permutation(10)
            R_cliff[i, s, perm[0]] = 1.0
            R_cliff[i, s, perm[1]] = 0.0
    eval_suite("Q2b_manycliffs_S60_A10", P60_10, torch.tensor(R_cliff, device=DEV, dtype=DTYPE), g=0.90, T=2000)

    # Q2b-2: Many-cliffs small body (S=6, A=20: 1 act +1, 1 act 0, 18 cliffs -10)
    P6_20 = torch.tensor(r.dirichlet(np.ones(6) * 0.3, (50, 6, 20)), device=DEV, dtype=DTYPE)
    R_cl6 = np.full((50, 6, 20), -10.0)
    for i in range(50):
        for s in range(6):
            perm = r.permutation(20)
            R_cl6[i, s, perm[0]] = 1.0
            R_cl6[i, s, perm[1]] = 0.0
    eval_suite("Q2b_manycliffs_S6_A20", P6_20, torch.tensor(R_cl6, device=DEV, dtype=DTYPE), g=0.90, T=2000)

    # Q2b-3: Heterogeneous state baselines (S=60, A=10: mu_s ~ N(0,3) + eps ~ N(0,1))
    mu60 = r.normal(0.0, 3.0, size=(50, 60, 1))
    R_het = torch.tensor(mu60 + r.normal(size=(50, 60, 10)), device=DEV, dtype=DTYPE)
    eval_suite("Q2b_hetero_S60_A10", P60_10, R_het, g=0.90, T=2000)

    # Q3-a: Minimal 2-state, 2-act separating body (s_hi <-> s_lo deterministic alternation)
    # s_hi (s=0): a0=+10, a1=+100; s_lo (s=1): a0=0, a1=-100. Fixed tie order (a0 first).
    P22 = np.zeros((5, 2, 2, 2))
    P22[:, 0, :, 1] = 1.0
    P22[:, 1, :, 0] = 1.0
    R22 = np.zeros((5, 2, 2))
    R22[:, 0, 0] = 10.0
    R22[:, 0, 1] = 100.0
    R22[:, 1, 0] = 0.0
    R22[:, 1, 1] = -100.0
    eval_suite("Q3a_sep_S2_A2_fix", torch.tensor(P22, device=DEV, dtype=DTYPE), torch.tensor(R22, device=DEV, dtype=DTYPE), g=0.90, T=2000, fixed_ties=True)

    # Q3-b: Minimal 2-state, 10-act body separating inv_rho from inv_rbar
    # s_hi (s=0): all +10; s_lo (s=1): a0=0, a1..a9=-100.
    P210 = np.zeros((5, 2, 10, 2))
    P210[:, 0, :, 1] = 1.0
    P210[:, 1, :, 0] = 1.0
    R210 = np.full((5, 2, 10), -100.0)
    R210[:, 0, :] = 10.0
    R210[:, 1, 0] = 0.0
    eval_suite("Q3b_sep_rho_v_rbar_S2_A10", torch.tensor(P210, device=DEV, dtype=DTYPE), torch.tensor(R210, device=DEV, dtype=DTYPE), g=0.90, T=2000, fixed_ties=True)
    eval_suite("Q3b_sep_rho_v_rbar_S2_A10_T100", torch.tensor(P210, device=DEV, dtype=DTYPE), torch.tensor(R210, device=DEV, dtype=DTYPE), g=0.90, T=100, fixed_ties=True)

    # Q3-c: Minimal 1-state bandit (a0=+1, a1=+2, a2..a9=-50), random tie-breaks
    P110 = np.ones((50, 1, 10, 1))
    R110 = np.full((50, 1, 10), -50.0)
    R110[:, 0, 0] = 1.0
    R110[:, 0, 1] = 2.0
    eval_suite("Q3c_sep_bandit_S1_A10", torch.tensor(P110, device=DEV, dtype=DTYPE), torch.tensor(R110, device=DEV, dtype=DTYPE), g=0.90, T=2000, fixed_ties=False)


def run_fast_q3():
    r = np.random.default_rng(1)
    # Q2a noisy hetero S=6 (n=25, T=4000)
    P6 = torch.tensor(r.dirichlet(np.ones(6) * 0.3, (25, 6, 3)), device=DEV, dtype=DTYPE)
    mu6 = r.normal(0.0, 3.0, size=(25, 6, 1))
    R6h = torch.tensor(mu6 + r.normal(size=(25, 6, 3)), device=DEV, dtype=DTYPE)
    eval_suite("Q2a_known_S6_hetero_noisy1", P6, R6h, g=0.90, T=4000, noise_std=1.0, prefill_one=True, etas=(0.1, 1.0, 10.0))

    # Q2b many-cliffs S=6, A=20 (n=25, T=2000)
    P6_20 = torch.tensor(r.dirichlet(np.ones(6) * 0.3, (25, 6, 20)), device=DEV, dtype=DTYPE)
    R_cl6 = np.full((25, 6, 20), -10.0)
    for i in range(25):
        for s in range(6):
            perm = r.permutation(20)
            R_cl6[i, s, perm[0]] = 1.0
            R_cl6[i, s, perm[1]] = 0.0
    eval_suite("Q2b_manycliffs_S6_A20", P6_20, torch.tensor(R_cl6, device=DEV, dtype=DTYPE), g=0.90, T=2000, etas=(0.03, 0.3, 3.0))

    # Q3a: S=2, A=2 deterministic alternating s_hi=(+10,+100), s_lo=(0,-100)
    P22 = np.zeros((5, 2, 2, 2))
    P22[:, 0, :, 1] = 1.0
    P22[:, 1, :, 0] = 1.0
    R22 = np.zeros((5, 2, 2))
    R22[:, 0, 0], R22[:, 0, 1] = 10.0, 100.0
    R22[:, 1, 0], R22[:, 1, 1] = 0.0, -100.0
    eval_suite("Q3a_sep_S2_A2_fix", torch.tensor(P22, device=DEV, dtype=DTYPE), torch.tensor(R22, device=DEV, dtype=DTYPE), g=0.90, T=2000, fixed_ties=True, etas=(0.03, 0.3))

    # Q3b: S=2, A=10 separating rho from rbar
    P210 = np.zeros((5, 2, 10, 2))
    P210[:, 0, :, 1] = 1.0
    P210[:, 1, :, 0] = 1.0
    R210 = np.full((5, 2, 10), -100.0)
    R210[:, 0, :] = 10.0
    R210[:, 1, 0] = 0.0
    eval_suite("Q3b_sep_rho_v_rbar_S2_A10_T100",  torch.tensor(P210, device=DEV, dtype=DTYPE), torch.tensor(R210, device=DEV, dtype=DTYPE), g=0.90, T=100,  fixed_ties=True, etas=(0.03, 0.3))
    eval_suite("Q3b_sep_rho_v_rbar_S2_A10_T2000", torch.tensor(P210, device=DEV, dtype=DTYPE), torch.tensor(R210, device=DEV, dtype=DTYPE), g=0.90, T=2000, fixed_ties=True, etas=(0.03, 0.3))

    # Q3c: S=1, A=10 bandit (+1, +2, 8 cliffs -50)
    P110 = np.ones((25, 1, 10, 1))
    R110 = np.full((25, 1, 10), -50.0)
    R110[:, 0, 0], R110[:, 0, 1] = 1.0, 2.0
    eval_suite("Q3c_sep_bandit_S1_A10", torch.tensor(P110, device=DEV, dtype=DTYPE), torch.tensor(R110, device=DEV, dtype=DTYPE), g=0.90, T=2000, fixed_ties=False, etas=(0.03, 0.3))


def run_fast_s60(sub):
    r = np.random.default_rng(1)
    P60_10 = torch.tensor(r.dirichlet(np.ones(60) * 0.3, (25, 60, 10)), device=DEV, dtype=DTYPE)
    if sub == "cliffs":
        R_cliff = np.full((25, 60, 10), -10.0)
        for i in range(25):
            for s in range(60):
                perm = r.permutation(10)
                R_cliff[i, s, perm[0]] = 1.0
                R_cliff[i, s, perm[1]] = 0.0
        eval_suite("Q2b_manycliffs_S60_A10", P60_10, torch.tensor(R_cliff, device=DEV, dtype=DTYPE), g=0.90, T=2000, etas=(0.03, 0.3))
    elif sub == "hetero":
        mu60 = r.normal(0.0, 3.0, size=(25, 60, 1))
        R_het = torch.tensor(mu60 + r.normal(size=(25, 60, 10)), device=DEV, dtype=DTYPE)
        eval_suite("Q2b_hetero_S60_A10", P60_10, R_het, g=0.90, T=2000, etas=(0.03, 0.3))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "1"):
        run_suite_1()
    if which in ("all", "2"):
        run_suite_2()
    if which == "fast_q3":
        run_fast_q3()
    if which == "fast_cliffs":
        run_fast_s60("cliffs")
    if which == "fast_hetero":
        run_fast_s60("hetero")
