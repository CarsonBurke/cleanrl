"""Question 1 (8703741f): Stress-test inv_rbar (untried = running average pay) vs inv_seen, inv_rho,
fixed seen-pay quantiles (q50, q75, q90, q95), and best tuned hindsight softmax (sm_best).
Suites (--suite 1..4):
  1: S=6, A in {3,10}, g in {.9,.99}
  2: S=60, A=3, g=.9 at scale in {0.1, 1.0, 10.0} (plus scale-invariance check) + g=.99
  3: S=60, A=10, g in {.9,.99}
  4: Skewed reward bodies (S=60, A in {3,10}, g=.9):
       - pos_skew (Exp(1)-1, 63% worse than mean) & rare_jackpot (10% +3, 90% 0)
       - neg_skew (-(Exp(1)-1), 63% better than mean) & rare_cliff (10% -3, 90% 0)
All CUDA, single-threaded CPU maths, seed 1, n=50, T=2000."""
import sys
import time
import numpy as np
import torch

DEV = torch.device("cuda")
DTYPE = torch.float64


def make_body(n, S, A, dist="normal", dir_a=0.3, scale=1.0, seed=1):
    r = np.random.default_rng(seed)
    P = r.dirichlet(np.ones(S) * dir_a, (n, S, A))
    if dist == "normal":
        R = r.normal(size=(n, S, A))
    elif dist == "pos_skew":
        R = r.exponential(1.0, size=(n, S, A)) - 1.0
    elif dist == "neg_skew":
        R = -(r.exponential(1.0, size=(n, S, A)) - 1.0)
    elif dist == "rare_jackpot":
        R = (r.random((n, S, A)) < 0.10).astype(np.float64) * 3.0
    elif dist == "rare_cliff":
        R = (r.random((n, S, A)) < 0.10).astype(np.float64) * (-3.0)
    else:
        raise ValueError(dist)
    R = R * scale
    return torch.tensor(P, device=DEV, dtype=DTYPE), torch.tensor(R, device=DEV, dtype=DTYPE)


@torch.no_grad()
def true_opt_pay(P, R, g):
    """Policy iteration for discounted optimal policy, then exact stationary average pay."""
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
    # Stationary average pay via power iteration on P_pi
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
    # Scale-invariant floor: relative to max(mean(mu^2), 1e-18) so scale 0.1/10 is exact!
    df_w = torch.clamp(c - 1.0, min=0.0).sum(dim=(1, 2), keepdim=True)
    ss_w = torch.clamp(Y2 - (Y ** 2) / torch.clamp(c, min=1.0), min=0.0).sum(dim=(1, 2), keepdim=True)
    sig2 = ss_w / torch.clamp(df_w, min=1.0)
    # When sig2==0 (noiseless), k_r hits 1e-4 regardless of scale
    k_r = torch.where((df_w >= 1.0) & (n_seen >= 2.0), sig2 / torch.clamp(tau2, min=1e-18), torch.full_like(tau2, 0.3))
    k_r = torch.clamp(k_r, min=1e-4, max=10.0)
    return k_r, k_p, mean_mu, mu_sa, seen, n_seen


@torch.no_grad()
def seen_quantile(mu_sa, seen, n_seen, q):
    n = mu_sa.shape[0]
    vals = torch.where(seen, mu_sa, torch.full_like(mu_sa, float("inf"))).reshape(n, -1)
    svals, _ = torch.sort(vals, dim=1)
    ns = n_seen.reshape(n).to(torch.long)
    # Linear interpolation between floor and ceil rank in [0, ns-1]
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
def run_agent(P, R, g, T, prior_mode, U_all, W_all, eta=None):
    """Run greedy (eta=None) or softmax (eta>0) with shift+scale-invariant prior_mode."""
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
    p_all = torch.full((n, S, A), 1.0 / A, device=DEV, dtype=DTYPE)
    Q_pool = torch.zeros((n, S, A), device=DEV, dtype=DTYPE)
    rho_prev = torch.zeros((n, 1, 1), device=DEV, dtype=DTYPE)

    for t in range(1, T + 1):
        U = U_all[t - 1]
        W = W_all[t - 1]
        if eta is None:
            q_s = Q_pool[N, s]
            qmax = q_s.amax(dim=1, keepdim=True)
            ties = (q_s >= qmax - 1e-12 * torch.clamp(qmax.abs(), min=1.0)).to(DTYPE)
            probs = ties / ties.sum(dim=1, keepdim=True)
        else:
            probs = p_all[N, s]
        a = torch.clamp((probs.cumsum(dim=1) < U[:, None]).sum(dim=1), max=A - 1)
        s2 = torch.clamp((cum[N, s, a] < W[:, None]).sum(dim=1), max=S - 1)
        y = R[N, s, a]
        tot += y

        c[N, s, a] += 1.0
        H[N, s, a, s2] += 1.0
        Y[N, s, a] += y
        Y2[N, s, a] += y * y

        k_r, k_p, mean_mu, mu_sa, seen, n_seen = empirical_bayes_k(c, H, Y, Y2, S)
        if prior_mode == "seen":
            mu0 = mean_mu
        elif prior_mode == "rbar":
            mu0 = (tot / t)[:, None, None]
        elif prior_mode == "rho":
            mu0 = (tot / t)[:, None, None] if t == 1 else rho_prev
        elif prior_mode.startswith("q"):
            q = float(prior_mode[1:]) / 100.0
            mu0 = seen_quantile(mu_sa, seen, n_seen, q)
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
            # Softmax mirror-ascent step (same as 332/338): p <- softmax(log p + eta * Q)
            logp = torch.log(torch.clamp(p_all, min=1e-30)) + eta * Q_pool
            logp = logp - logp.amax(dim=2, keepdim=True)
            p_all = torch.softmax(logp, dim=2)
        V_pool, Q_pool = solve_disc(R_hat, P_hat, p_all, g, I_S)
        rho_prev = ((1.0 - g) * V_pool.mean(dim=1))[:, None, None]
        s = s2

    return (tot / T).cpu().numpy(), (c > 0).to(DTYPE).mean().item()


def eval_body(label, S, A, g, dist="normal", scale=1.0, n=50, T=2000):
    t0 = time.time()
    P, R = make_body(n, S, A, dist=dist, scale=scale, seed=1)
    opt = true_opt_pay(P, R, g) / scale
    rng = np.random.default_rng(2)
    U_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    W_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)

    print(f"\n=== [{label}] S={S}, A={A}, g={g}, dist={dist}, scale={scale} (opt/scale={opt.mean():.4f}) ===", flush=True)
    # Greedy priors
    res = {}
    for pm in ("seen", "rbar", "rho", "q50", "q75", "q90", "q95"):
        z, cov = run_agent(P, R, g, T, pm, U_all, W_all, eta=None)
        z = z / scale
        res[pm] = z
        if pm == "seen":
            dstr = ""
        else:
            dv = z - res["seen"]
            dstr = f" (Δseen={dv.mean():+.4f}±{dv.std()/np.sqrt(n):.4f})"
        print(f"  {pm:7s}: pay/sc={z.mean():+.4f}±{z.std()/np.sqrt(n):.4f}{dstr} | tried={cov:.2f}", flush=True)

    # Best tuned softmax in hindsight on inv_seen (scale-normalized eta)
    r_std = float(R.std().item())
    best_z, best_eta, best_cov = None, None, 0.0
    for eta_base in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
        eta = eta_base / max(r_std, 1e-6) * (1.0 - g) / 0.1
        z, cov = run_agent(P, R, g, T, "seen", U_all, W_all, eta=eta)
        z = z / scale
        if best_z is None or z.mean() > best_z.mean():
            best_z, best_eta, best_cov = z, eta_base, cov
    dv_sm = res["rbar"] - best_z
    dv_q = res["rbar"] - max((res[q] for q in ("q50", "q75", "q90", "q95")), key=lambda x: x.mean())
    print(f"  sm_best: pay/sc={best_z.mean():+.4f}±{best_z.std()/np.sqrt(n):.4f} (eta*={best_eta}) | tried={best_cov:.2f}", flush=True)
    print(f"  -> rbar - sm_best = {dv_sm.mean():+.4f}±{dv_sm.std()/np.sqrt(n):.4f} | rbar - q_best = {dv_q.mean():+.4f}±{dv_q.std()/np.sqrt(n):.4f} [{time.time()-t0:.1f}s]", flush=True)


def check_scale_invariance():
    print("=== SCALE-INVARIANCE CHECK (scale in {0.1, 1.0, 10.0}, S=60, A=3, g=0.9, n=10, T=300) ===", flush=True)
    S, A, n, T = 60, 3, 10, 300
    P, R1 = make_body(n, S, A, dist="normal", scale=1.0, seed=1)
    rng = np.random.default_rng(2)
    U_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    W_all = torch.tensor(rng.random((T, n)), device=DEV, dtype=DTYPE)
    for pm in ("seen", "rbar", "rho", "q90"):
        outs = [run_agent(P, R1 * sc, 0.9, T, pm, U_all, W_all, eta=None)[0] / sc for sc in (0.1, 1.0, 10.0)]
        diff = max(np.max(np.abs(outs[0] - outs[1])), np.max(np.abs(outs[2] - outs[1])))
        print(f"  {pm:5s}: max|Δ(pay/scale)| = {diff:.2e}", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "1"):
        eval_body("S6_A3_g90",  6,  3, 0.90)
        eval_body("S6_A3_g99",  6,  3, 0.99)
        eval_body("S6_A10_g90", 6, 10, 0.90)
        eval_body("S6_A10_g99", 6, 10, 0.99)
    if which in ("all", "2"):
        check_scale_invariance()
        eval_body("S60_A3_g90_sc0.1", 60, 3, 0.90, scale=0.1)
        eval_body("S60_A3_g90_sc10",  60, 3, 0.90, scale=10.0)
        eval_body("S60_A3_g99",       60, 3, 0.99, scale=1.0)
    if which in ("all", "3"):
        eval_body("S60_A10_g90", 60, 10, 0.90)
        eval_body("S60_A10_g99", 60, 10, 0.99)
    if which in ("all", "4a"):
        eval_body("S60_A3_pos_skew",     60,  3, 0.90, dist="pos_skew")
        eval_body("S60_A3_neg_skew",     60,  3, 0.90, dist="neg_skew")
        eval_body("S60_A3_rare_jackpot", 60,  3, 0.90, dist="rare_jackpot")
        eval_body("S60_A3_rare_cliff",   60,  3, 0.90, dist="rare_cliff")
    if which in ("all", "4b"):
        eval_body("S60_A10_pos_skew",    60, 10, 0.90, dist="pos_skew")
        eval_body("S60_A10_neg_skew",    60, 10, 0.90, dist="neg_skew")
