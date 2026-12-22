"""Toy (b): Continuous Correlated GP / Linear-Feature Bandit BAMDP Benchmark.

Tests correlated continuous actions a in [-1, 1] with exact Bayesian last-layer posterior
Q(a) = w^T psi(a), w ~ N(0, I_p), y = Q(a) + eps, eps ~ N(0, sigma_ale^2).

Three regimes (vectorized on GPU):
  1. Standard multi-modal GP (sigma_ale=0.5, T=30): local vs global optima.
  2. High-noise gambling stress test (sigma_ale=2.0, T=50): aleatoric vs epistemic calibration.
  3. Symmetric 2-peak saddle test (center a=0 pre-sampled 8x, unsampled peaks near +-0.7, T=25):
     directly tests saddle escape for continuous Gaussian actors & M=8 vs dense grid.

Compares:
  - greedy_mean: argmax_a mu(a)
  - thompson_gp: draw w ~ N(mu_w, Sigma), argmax_a w^T psi(a)
  - indep_brezzi_lai: independent-arm Brezzi-Lai Gittins (ignores cross-action correlation)
  - indep_gauss_kg1: independent-arm depth-1 Gaussian EVSI
  - indep_gauss_kg_star: independent-arm O(log H) multi-pull Gaussian KG*
  - corr_kg1: Frazier / Claude P1 exact correlated KG (depth 1, via 31-pt Gauss-Hermite)
  - corr_kg_star: O(log H) multi-pull correlated KG* (single c_1 matmul, alpha_k rescaling!)
  - corr_kg_star_M8_unif: corr_kg_star restricted to M=8 random actions (Claude's Open Q iii)
  - pg_mean_gauss: continuous Gaussian actor N(mu, sigma^2) integrating pathwise grad E[Q_bar]
  - pg_pm_gauss: Posterior-Risk Natural PG (M = F + kappa * Sigma_u) on Q_bar
  - pg_corr_kg_star: continuous Gaussian actor optimizing E_pi[Q_corr_kg_star]
  - proj_gauss_kg_star: memoryless projection onto corr_kg_star (argmax over M=8 actor + 2-std probes)
"""

import argparse
import math

import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_rbf_basis(num_centers: int = 16, lengthscale: float = 0.25, device=DEV):
    """Smooth correlated RBF feature map psi(a) in R^p with unit prior variance psi(a)^T psi(a) = 1."""
    centers = torch.linspace(-1.0, 1.0, num_centers, device=device, dtype=torch.float64)

    def psi(a: torch.Tensor) -> torch.Tensor:
        # a: (...) -> (..., num_centers)
        diff = (a.unsqueeze(-1) - centers) / lengthscale
        raw = torch.exp(-0.5 * diff * diff)
        return raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    return psi


def gauss_hermite_nodes_weights(n_pts: int = 31, device=DEV):
    """Nodes z and weights w such that sum_i w_i f(z_i) = E_{z ~ N(0,1)}[f(z)]."""
    x, w = np.polynomial.hermite.hermgauss(n_pts)
    z = torch.as_tensor(x * math.sqrt(2.0), device=device, dtype=torch.float64)
    wt = torch.as_tensor(w / math.sqrt(math.pi), device=device, dtype=torch.float64)
    return z, wt


def normal_ei(z: torch.Tensor) -> torch.Tensor:
    z = z.clamp_min(0.0)
    phi = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    tail = 0.5 * torch.erfc(z / math.sqrt(2.0))
    return (phi - z * tail).clamp_min(0.0)


def exact_correlated_kg_values(
    mu_cand: torch.Tensor,
    psi_cand: torch.Tensor,
    mu_dec: torch.Tensor,
    psi_dec: torch.Tensor,
    Sigma: torch.Tensor,
    sigma_ale: float,
    rem: int,
    gh_z: torch.Tensor,
    gh_w: torch.Tensor,
    depths=(1,),
) -> torch.Tensor:
    """Compute exact correlated KG* value for each candidate action in psi_cand.

    mu_cand: (N, C) posterior means of candidate actions to pull
    psi_cand: (N, C, P) features of candidate actions
    mu_dec: (N, D) posterior means of future decision set
    psi_dec: (N, D, P) features of future decision set
    Sigma: (N, P, P) posterior covariance of w
    Returns: (N, C) net H-step value Delta V(a; k*) over immediate exploitation.
    """
    mu_max = mu_dec.amax(-1, keepdim=True)  # (N, 1)
    regret = (mu_max - mu_cand).clamp_min(0.0)  # (N, C)
    if rem <= 1:
        return -regret
    # Sigma @ psi_cand^T -> (N, P, C)
    S_psi = torch.bmm(Sigma, psi_cand.transpose(1, 2))  # (N, P, C)
    var_cand = (psi_cand.transpose(1, 2) * S_psi).sum(1).clamp_min(1e-15)  # (N, C)
    # Cross-covariance cov[n, d, c] = psi_dec[n, d]^T Sigma psi_cand[n, c]
    cov_dc = torch.bmm(psi_dec, S_psi)  # (N, D, C)
    noise_var = sigma_ale * sigma_ale
    # Base c_1 for k=1: (N, C, D)
    c1 = (cov_dc / torch.sqrt(noise_var + var_cand[:, None, :])).transpose(1, 2)  # (N, C, D)
    base_max = mu_dec.amax(-1, keepdim=True)  # (N, 1)
    best = -regret
    for k in depths:
        if k >= rem:
            continue
        # Scalar multiplier alpha_k = sqrt((sigma^2 + v) / (sigma^2/k + v))
        alpha_k = torch.sqrt((noise_var + var_cand) / (noise_var / float(k) + var_cand))  # (N, C)
        ck = c1 * alpha_k.unsqueeze(-1)  # (N, C, D)
        # E_z[max_d (mu_dec[d] + ck[d] * z)] via 1D Gauss-Hermite: (N, C, D, Q) -> max over D -> dot gh_w
        vals = mu_dec[:, None, :, None] + ck.unsqueeze(-1) * gh_z[None, None, None, :]  # (N, C, D, Q)
        e_max = (vals.amax(dim=2) * gh_w[None, None, :]).sum(dim=-1)  # (N, C)
        evsi_k = (e_max - base_max).clamp_min(0.0)
        val_k = -float(k) * regret + float(rem - k) * evsi_k
        best = torch.maximum(best, val_k)
    return best


def independent_kg_values(mu: torch.Tensor, var_epi: torch.Tensor, sigma_ale: float, rem: int, depths=(1,)) -> torch.Tensor:
    mu_max = mu.amax(-1, keepdim=True)
    regret = (mu_max - mu).clamp_min(0.0)
    if rem <= 1:
        return -regret
    # Incumbent alternative v_alt for each action j: max_{j' != j} mu_{j'}
    top2_val, top2_idx = mu.topk(2, dim=-1)
    is_best = torch.arange(mu.shape[-1], device=mu.device)[None, :] == top2_idx[:, 0:1]
    v_alt = torch.where(is_best, top2_val[:, 1:2], top2_val[:, 0:1])
    gap = (mu - v_alt).abs()
    noise_var = sigma_ale * sigma_ale
    best = -regret
    for k in depths:
        if k >= rem:
            continue
        sigma_k = var_epi / torch.sqrt(var_epi + noise_var / float(k))
        evsi_k = sigma_k * normal_ei(gap / sigma_k.clamp_min(1e-15))
        val_k = -float(k) * regret + float(rem - k) * evsi_k
        best = torch.maximum(best, val_k)
    return best


def brezzi_lai_values(mu: torch.Tensor, var_epi: torch.Tensor, sigma_ale: float, rem: int) -> torch.Tensor:
    h = float(rem - 1)
    if h <= 0.0:
        return mu
    s = (h * var_epi / (sigma_ale * sigma_ale)).clamp_min(1e-12)
    inv_sqrt_s = torch.rsqrt(s)
    psi = torch.where(
        s <= 0.2,
        torch.sqrt(0.5 * s),
        torch.where(
            s <= 1.0,
            0.49 - 0.11 * inv_sqrt_s,
            torch.where(
                s <= 5.0,
                0.63 - 0.26 * inv_sqrt_s,
                torch.where(
                    s <= 15.0,
                    0.77 - 0.58 * inv_sqrt_s,
                    torch.sqrt(
                        (2.0 * torch.log(s) - torch.log(torch.log(s).clamp_min(1.0001)) - math.log(16.0 * math.pi)).clamp_min(1e-12)
                    ),
                ),
            ),
        ),
    )
    return mu + torch.sqrt(var_epi.clamp_min(1e-15)) * psi.clamp_min(0.0)


@torch.no_grad()
def run_regime(name: str, w_true: torch.Tensor, sigma_ale: float, T: int, psi_fn, init_actions=None, seed: int = 1):
    N, P = w_true.shape
    grid_a = torch.linspace(-1.0, 1.0, 65, device=DEV, dtype=torch.float64)
    grid_psi = psi_fn(grid_a)  # (G, P)
    G = grid_a.shape[0]
    true_q_grid = w_true @ grid_psi.T  # (N, G)
    opt_q = true_q_grid.amax(-1)  # (N,)
    gh_z, gh_w = gauss_hermite_nodes_weights(31, device=DEV)

    # Precompute initial posterior state if init_actions are provided (e.g., Regime 3: center pre-sampled!)
    eye_p = torch.eye(P, device=DEV, dtype=torch.float64)[None].expand(N, P, P).clone()
    Lambda_init = eye_p.clone()
    rhs_init = torch.zeros(N, P, device=DEV, dtype=torch.float64)
    noise_var = sigma_ale * sigma_ale
    if init_actions is not None:
        gen_init = torch.Generator(device=DEV).manual_seed(seed + 999)
        for a0 in init_actions:
            a_vec = torch.full((N,), float(a0), device=DEV, dtype=torch.float64)
            p0 = psi_fn(a_vec)  # (N, P)
            y0 = (w_true * p0).sum(-1) + sigma_ale * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen_init)
            Lambda_init = Lambda_init + torch.bmm(p0.unsqueeze(2), p0.unsqueeze(1)) / noise_var
            rhs_init = rhs_init + (y0 / noise_var).unsqueeze(-1) * p0

    def eval_method(method: str):
        gen = torch.Generator(device=DEV).manual_seed(seed)
        Lambda = Lambda_init.clone()
        rhs = rhs_init.clone()
        cum_regret = torch.zeros(N, device=DEV, dtype=torch.float64)
        # Continuous Gaussian actor parameters (mu_pi, log_std) for PG methods
        mu_pi = torch.zeros(N, device=DEV, dtype=torch.float64)
        log_std = torch.full((N,), math.log(0.4), device=DEV, dtype=torch.float64)
        if init_actions is not None:
            # Start continuous actor tightened at the saddle a=0 to stress-test saddle escape!
            log_std.fill_(math.log(0.15))

        for t in range(T):
            rem = T - t
            L = torch.linalg.cholesky(Lambda)
            Sigma = torch.cholesky_inverse(L)
            mu_w = torch.bmm(Sigma, rhs.unsqueeze(-1)).squeeze(-1)  # (N, P)
            grid_mu = mu_w @ grid_psi.T  # (N, G)
            # grid_var[n, g] = psi_g^T Sigma_n psi_g
            S_g = torch.matmul(Sigma, grid_psi.T)  # (N, P, G)
            grid_var = (grid_psi.T[None] * S_g).sum(1).clamp_min(1e-15)  # (N, G)
            grid_psi_b = grid_psi[None].expand(N, G, P)

            if method == "greedy_mean":
                idx = grid_mu.argmax(-1)
                a = grid_a[idx]
            elif method == "thompson_gp":
                eps = torch.randn(N, P, device=DEV, dtype=torch.float64, generator=gen)
                L_cov = torch.linalg.cholesky(Sigma + 1e-12 * eye_p)
                w_draw = mu_w + torch.bmm(L_cov, eps.unsqueeze(-1)).squeeze(-1)
                idx = (w_draw @ grid_psi.T).argmax(-1)
                a = grid_a[idx]
            elif method == "indep_brezzi_lai":
                scores = brezzi_lai_values(grid_mu, grid_var, sigma_ale, rem)
                a = grid_a[scores.argmax(-1)]
            elif method == "indep_gauss_kg1":
                scores = independent_kg_values(grid_mu, grid_var, sigma_ale, rem, depths=(1,))
                a = grid_a[scores.argmax(-1)]
            elif method == "indep_gauss_kg_star":
                scores = independent_kg_values(grid_mu, grid_var, sigma_ale, rem, depths=(1, 2, 4, 8, 16))
                a = grid_a[scores.argmax(-1)]
            elif method == "corr_kg1":
                scores = exact_correlated_kg_values(grid_mu, grid_psi_b, grid_mu, grid_psi_b, Sigma, sigma_ale, rem, gh_z, gh_w, depths=(1,))
                a = grid_a[scores.argmax(-1)]
            elif method == "corr_kg_star":
                scores = exact_correlated_kg_values(
                    grid_mu, grid_psi_b, grid_mu, grid_psi_b, Sigma, sigma_ale, rem, gh_z, gh_w, depths=(1, 2, 4, 8, 16)
                )
                a = grid_a[scores.argmax(-1)]
            elif method == "corr_kg_star_M8_unif":
                # Sample M=8 candidate actions uniformly in [-1, 1]; decision set is those same M=8 actions!
                a_cand = torch.empty(N, 8, device=DEV, dtype=torch.float64).uniform_(-1.0, 1.0, generator=gen)
                psi_c = psi_fn(a_cand)  # (N, 8, P)
                mu_c = torch.bmm(psi_c, mu_w.unsqueeze(-1)).squeeze(-1)  # (N, 8)
                scores = exact_correlated_kg_values(
                    mu_c, psi_c, mu_c, psi_c, Sigma, sigma_ale, rem, gh_z, gh_w, depths=(1, 2, 4, 8, 16)
                )
                best_m = scores.argmax(-1)
                a = a_cand[torch.arange(N, device=DEV), best_m]
            elif method in ("pg_mean_gauss", "pg_pm_gauss", "pg_corr_kg_star"):
                # Sample action from current Gaussian policy N(mu_pi, std^2) clipped to [-1, 1]
                std = log_std.exp().clamp(0.03, 0.8)
                a = (mu_pi + std * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen)).clamp(-1.0, 1.0)
            elif method == "proj_actor_M8":
                # Memoryless projection actor: evaluate corr_kg_star on 8 draws from N(mu_pi, std^2) + global probes,
                # pick best action & refit (mu_pi, std) directly toward top-weighted actions (no double-integration!).
                std = log_std.exp().clamp(0.05, 0.8)
                a_local = (mu_pi[:, None] + std[:, None] * torch.randn(N, 6, device=DEV, dtype=torch.float64, generator=gen)).clamp(-1.0, 1.0)
                a_glob = torch.empty(N, 2, device=DEV, dtype=torch.float64).uniform_(-1.0, 1.0, generator=gen)
                a_cand = torch.cat((a_local, a_glob), dim=-1)  # (N, 8)
                psi_c = psi_fn(a_cand)
                mu_c = torch.bmm(psi_c, mu_w.unsqueeze(-1)).squeeze(-1)
                scores = exact_correlated_kg_values(
                    mu_c, psi_c, mu_c, psi_c, Sigma, sigma_ale, rem, gh_z, gh_w, depths=(1, 2, 4, 8, 16)
                )
                best_m = scores.argmax(-1)
                a = a_cand[torch.arange(N, device=DEV), best_m]
                # Memoryless refit of actor toward posterior-weighted candidate distribution
                w_soft = torch.softmax(10.0 * (scores - scores.amax(-1, keepdim=True)), dim=-1)
                mu_pi = (w_soft * a_cand).sum(-1)
                var_pi = (w_soft * (a_cand - mu_pi[:, None]).square()).sum(-1).clamp_min(0.04**2)
                log_std = 0.5 * var_pi.log()
            else:
                raise ValueError(method)

            # Observe noisy reward and accumulate exact regret
            psi_a = psi_fn(a)  # (N, P)
            true_r = (w_true * psi_a).sum(-1)
            y = true_r + sigma_ale * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen)
            cum_regret += opt_q - true_r
            Lambda = Lambda + torch.bmm(psi_a.unsqueeze(2), psi_a.unsqueeze(1)) / noise_var
            rhs = rhs + (y / noise_var).unsqueeze(-1) * psi_a

            # Natural PG update for continuous Gaussian actors on the updated posterior
            if method in ("pg_mean_gauss", "pg_pm_gauss", "pg_corr_kg_star"):
                L2 = torch.linalg.cholesky(Lambda)
                Sigma2 = torch.cholesky_inverse(L2)
                mu_w2 = torch.bmm(Sigma2, rhs.unsqueeze(-1)).squeeze(-1)
                std = log_std.exp().clamp(0.03, 0.8)
                # Reparameterized pathwise gradients with 16 antithetic Gauss-Hermite nodes!
                z_pts = gh_z[:15]  # use full 31-pt quadrature for exact zero-variance pathwise grad!
                a_q = (mu_pi[:, None] + std[:, None] * gh_z[None, :]).clamp(-1.0, 1.0)  # (N, Q)
                # Compute objective f(a_q) and finite-diff / exact pathwise gradient w.r.t. (mu_pi, log_std)
                eps_fd = 1e-4
                a_p = (a_q + eps_fd).clamp(-1.0, 1.0)
                a_m = (a_q - eps_fd).clamp(-1.0, 1.0)
                if method in ("pg_mean_gauss", "pg_pm_gauss"):
                    f_p = torch.bmm(psi_fn(a_p), mu_w2.unsqueeze(-1)).squeeze(-1)
                    f_m = torch.bmm(psi_fn(a_m), mu_w2.unsqueeze(-1)).squeeze(-1)
                    df_da = (f_p - f_m) / (a_p - a_m).clamp_min(1e-8)
                else:
                    # Pathwise grad of correlated KG* evaluated on decision grid!
                    grid_mu2 = mu_w2 @ grid_psi.T
                    psi_p, psi_m = psi_fn(a_p), psi_fn(a_m)
                    mu_p = torch.bmm(psi_p, mu_w2.unsqueeze(-1)).squeeze(-1)
                    mu_m = torch.bmm(psi_m, mu_w2.unsqueeze(-1)).squeeze(-1)
                    # Use 15-pt inner GH for fast evaluation
                    gh_z_in, gh_w_in = gauss_hermite_nodes_weights(15, device=DEV)
                    f_p = exact_correlated_kg_values(mu_p, psi_p, grid_mu2, grid_psi_b, Sigma2, sigma_ale, max(rem - 1, 1), gh_z_in, gh_w_in, depths=(1, 2, 4, 8))
                    f_m = exact_correlated_kg_values(mu_m, psi_m, grid_mu2, grid_psi_b, Sigma2, sigma_ale, max(rem - 1, 1), gh_z_in, gh_w_in, depths=(1, 2, 4, 8))
                    df_da = (f_p - f_m) / (a_p - a_m).clamp_min(1e-8)
                g_mu = (df_da * gh_w[None, :]).sum(-1)
                g_ls = (df_da * (std[:, None] * gh_z[None, :]) * gh_w[None, :]).sum(-1)
                # Exact Gaussian Fisher in (mu, log_std): F_mu = 1/std^2, F_ls = 2
                F_mu = 1.0 / (std * std)
                F_ls = torch.full_like(F_mu, 2.0)
                if method == "pg_pm_gauss":
                    # Exact full-rank Posterior-Risk Metric: add Var_w(df/dmu) / s_Q^2 to F_mu!
                    dpsi_da = (psi_fn(a_p) - psi_fn(a_m)) / (a_p - a_m).clamp_min(1e-8).unsqueeze(-1)  # (N, Q, P)
                    e_dpsi = (dpsi_da * gh_w[None, :, None]).sum(1)  # (N, P)
                    var_g_mu = (e_dpsi * torch.bmm(Sigma2, e_dpsi.unsqueeze(-1)).squeeze(-1)).sum(-1).clamp_min(0.0)
                    sig_pow = (g_mu.square() / F_mu).mean()
                    epi_pow = (var_g_mu / F_mu).mean()
                    F_mu = F_mu + var_g_mu / (sig_pow + epi_pow).clamp_min(1e-12)
                # Natural step with exact KL trust region eps=0.25
                d_mu = g_mu / F_mu
                d_ls = g_ls / F_ls
                kl_quad = 0.5 * (d_mu.square() * (1.0 / (std * std)) + 2.0 * d_ls.square())
                scale = torch.sqrt((0.25 / kl_quad.clamp_min(1e-12))).clamp_max(1.0)
                mu_pi = (mu_pi + scale * d_mu).clamp(-1.0, 1.0)
                log_std = (log_std + scale * d_ls).clamp(math.log(0.03), math.log(0.8))

        mean_reg = cum_regret.mean().item()
        se_reg = (cum_regret.std() / math.sqrt(N)).item()
        return mean_reg, se_reg

    methods = [
        "corr_kg_star",
        "corr_kg1",
        "thompson_gp",
        "indep_gauss_kg_star",
        "indep_gauss_kg1",
        "indep_brezzi_lai",
        "corr_kg_star_M8_unif",
        "proj_actor_M8",
        "pg_corr_kg_star",
        "pg_pm_gauss",
        "pg_mean_gauss",
        "greedy_mean",
    ]
    print(f"\n=== {name} (N={N}, T={T}, sigma_ale={sigma_ale}) ===")
    for m in methods:
        reg, se = eval_method(m)
        print(f"  {m:<24} cum_regret={reg:7.3f} +/- {se:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()
    psi_fn = make_rbf_basis(num_centers=16, lengthscale=0.25, device=DEV)

    gen = torch.Generator(device=DEV).manual_seed(42)
    # Regime 1: Standard multi-modal correlated GP
    w1 = torch.randn(args.n, 16, device=DEV, dtype=torch.float64, generator=gen)
    run_regime("Regime 1: Multi-modal Correlated GP", w1, sigma_ale=0.5, T=30, psi_fn=psi_fn)

    # Regime 2: High-noise gambling stress test
    w2 = torch.randn(args.n, 16, device=DEV, dtype=torch.float64, generator=gen)
    run_regime("Regime 2: High-Noise Gambling GP", w2, sigma_ale=2.0, T=50, psi_fn=psi_fn)

    # Regime 3: Symmetric 2-peak saddle (center a=0 sampled 8x, true peak randomly at +0.7 or -0.7!)
    # Construct w3 from GP prior conditioned to have high peak at +0.7 or -0.7 and moderate value at 0
    side = (torch.randint(0, 2, (args.n,), device=DEV, generator=gen) * 2 - 1).double()  # +-1
    w3 = 0.25 * torch.randn(args.n, 16, device=DEV, dtype=torch.float64, generator=gen)
    w3 = w3 + 2.0 * psi_fn(0.7 * side) - 1.5 * psi_fn(-0.7 * side) + 0.5 * psi_fn(torch.zeros(args.n, device=DEV, dtype=torch.float64))
    run_regime("Regime 3: Symmetric 2-Peak Saddle (center pre-sampled 8x)", w3, sigma_ale=0.5, T=25, psi_fn=psi_fn, init_actions=[0.0] * 8)


if __name__ == "__main__":
    main()
