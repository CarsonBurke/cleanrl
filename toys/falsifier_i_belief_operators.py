"""Falsifier (i): Does optimizer-derived Sigma predict realized critic changes & switch outcomes
as well as recomputed last-layer Lambda (or exact full-network NTK)?

Tests Claude's thesis ("the optimizer is the belief update") directly on the Neural P1 Bridge
(2D multi-modal landscape, real Adam-trained 2-layer ELU MLP, CUDA, 48 worlds x 8 held-out probes = 384 events).

For each trained critic (at t=20 observations) and held-out probe (a_new, y_new), we measure BOTH:
  - Target A (1-step Adam): actual critic change Delta Q(S'') and switch gain after 1 Adam step on (a_new, y_new).
  - Target B (Full refit): actual critic change Delta Q(S'') and switch gain after 15 Adam steps on A_t U {a_new}.

And score 6 candidate belief operators P on:
  1. cos(pred_dQ, real_dQ): directional accuracy of cross-state update prediction across |S''|=64 probes
  2. R^2(pred_dQ, real_dQ): variance explained of cross-state critic change (after exact innovation scaling)
  3. corr(pred_switch, real_switch) & calib_ratio = mean(pred_switch) / mean(real_switch)
  4. ood/vis epistemic std ratio (distance > 0.5 vs visited points)

Candidates:
  - adam_precond  : P = diag(1 / (sqrt(v_t) + eps))  [raw Adam preconditioner]
  - adam_inv_v    : P = diag(1 / (lam0 + v_t))        [raw Adam exp_avg_sq as precision]
  - ivon_diag_gn  : P = diag(1 / (lam0 + sum g^2 / sigma^2))  [fresh full-network Diagonal Gauss-Newton / IVON]
  - full_ntk      : Exact full-network Empirical NTK posterior via exact t x t dual kernel K_ij = g_i^T g_j
  - last_lam_mlp  : Recomputed full last-layer Empirical-Bayes Lambda on plain MLP
  - last_lam_rff  : Recomputed full last-layer Empirical-Bayes Lambda on RFF-skip MLP
"""

import copy
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("cuda")

_Q25 = -0.6744897501960817
_PHI_Q = math.exp(-0.5 * _Q25 * _Q25) / math.sqrt(2.0 * math.pi)
_PHI_0 = 1.0 / math.sqrt(2.0 * math.pi)
_Z4 = torch.tensor(
    [-_PHI_Q / 0.25, -(_PHI_0 - _PHI_Q) / 0.25, (_PHI_0 - _PHI_Q) / 0.25, _PHI_Q / 0.25],
    device=DEV,
    dtype=torch.float64,
)
_W4 = torch.full((4,), 0.25, device=DEV, dtype=torch.float64)


def make_world(seed: int, dim: int = 2):
    g = torch.Generator(device=DEV).manual_seed(seed)
    centers = torch.empty(4, dim, device=DEV).uniform_(-0.85, 0.85, generator=g)
    heights = torch.tensor([2.2, 1.3, 1.1, 0.9], device=DEV)
    widths = torch.tensor([0.28, 0.35, 0.35, 0.35], device=DEV)

    def reward_fn(a: torch.Tensor) -> torch.Tensor:
        d2 = ((a.unsqueeze(-2) - centers) ** 2).sum(-1)
        return (heights * torch.exp(-0.5 * d2 / (widths**2))).sum(-1)

    return reward_fn


class MLPCritic(nn.Module):
    def __init__(self, in_dim: int = 2, hdim: int = 32, rff_dim: int = 0, seed: int = 0):
        super().__init__()
        g = torch.Generator(device=DEV).manual_seed(seed + 1000)
        self.fc1 = nn.Linear(in_dim, hdim)
        self.fc2 = nn.Linear(hdim, hdim)
        self.rff_dim = rff_dim
        if rff_dim > 0:
            self.register_buffer("rff_w", torch.randn(in_dim, rff_dim, device=DEV, generator=g) * 2.5)
            self.register_buffer("rff_b", torch.empty(rff_dim, device=DEV).uniform_(0.0, 2.0 * math.pi, generator=g))
        self.head = nn.Linear(hdim + rff_dim, 1)

    def features(self, a: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.fc2(F.elu(self.fc1(a))))
        if self.rff_dim > 0:
            rff = math.sqrt(2.0 / self.rff_dim) * torch.cos(a @ self.rff_w + self.rff_b)
            return torch.cat((h, rff), dim=-1)
        return h

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(a)).squeeze(-1)


def per_sample_grads(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Compute exact Jacobian J[i, :] = grad_theta model(x[i]) in float64 using torch.func.vmap(grad)."""
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    def single_out(p, xi):
        return torch.func.functional_call(model, (p, buffers), (xi.unsqueeze(0),)).squeeze(0)

    grads = torch.func.vmap(torch.func.grad(single_out), in_dims=(None, 0))(params, x)
    return torch.cat([grads[name].reshape(x.shape[0], -1) for name in params], dim=-1).double()


def flat_adam_v(model: nn.Module, opt: torch.optim.Adam) -> torch.Tensor:
    chunks = []
    for p in model.parameters():
        st = opt.state.get(p, {})
        v = st.get("exp_avg_sq", torch.zeros_like(p))
        chunks.append(v.reshape(-1).double())
    return torch.cat(chunks)


def predicted_switch_from_c(mu_s: torch.Tensor, c_s: torch.Tensor) -> float:
    """B=4 Blackwell Switch expected gain E_z[max_m(mu_m + c_m z) - (mu_inc + c_inc z)]."""
    inc = int(mu_s.argmax())
    vals = mu_s[:, None] + c_s[:, None] * _Z4[None, :]  # (M, 4)
    inc_v = mu_s[inc] + c_s[inc] * _Z4  # (4,)
    return float(((vals.amax(0) - inc_v) * _W4).sum().clamp_min(0.0))


def spearman_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    rx = x.argsort().argsort().double()
    ry = y.argsort().argsort().double()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    return float((rx @ ry) / (rx.norm() * ry.norm()).clamp_min(1e-12))


def pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x - x.mean()
    y = y - y.mean()
    return float((x @ y) / (x.norm() * y.norm()).clamp_min(1e-12))


def evaluate_arch(rff_dim: int, n_worlds: int = 48, t_hist: int = 20, n_probes: int = 8, sigma_ale: float = 0.25):
    t0 = time.perf_counter()
    op_names = (
        ["adam_precond", "adam_inv_v", "ivon_diag_gn", "full_ntk", "last_lam_rff"]
        if rff_dim > 0
        else ["adam_precond", "adam_inv_v", "ivon_diag_gn", "full_ntk", "last_lam_mlp"]
    )
    stats = {
        name: {
            "cos_1step": [],
            "cos_refit": [],
            "r2_refit": [],
            "pred_sw": [],
            "real_sw_1step": [],
            "real_sw_refit": [],
            "ood_ratio": [],
        }
        for name in op_names
    }
    nv = sigma_ale**2

    for w_idx in range(n_worlds):
        reward_fn = make_world(seed=100 + w_idx, dim=2)
        g = torch.Generator(device=DEV).manual_seed(700 + w_idx)
        torch.manual_seed(300 + w_idx)

        model = MLPCritic(in_dim=2, hdim=32, rff_dim=rff_dim, seed=w_idx).to(DEV)
        opt = torch.optim.Adam(model.parameters(), lr=3e-2)

        # Cluster 75% of training data near one region + 25% random so there is real OOD structure!
        a_clust = (torch.empty(1, 2, device=DEV).uniform_(-0.5, 0.5, generator=g) + 0.35 * torch.randn(15, 2, device=DEV, generator=g)).clamp(-1.0, 1.0)
        a_rand = torch.empty(t_hist - 15, 2, device=DEV).uniform_(-1.0, 1.0, generator=g)
        A = torch.cat((a_clust, a_rand), dim=0)
        Y = reward_fn(A) + sigma_ale * torch.randn(t_hist, device=DEV, generator=g)

        # Train MLP with Adam for 60 steps (converged enough that residuals shrink, exposing Adam's r_t^2 behavior!)
        for _ in range(60):
            opt.zero_grad(set_to_none=True)
            F.mse_loss(model(A), Y).backward()
            opt.step()

        # Evaluation decision set S'' (64 uniform points) and n_probes held-out observations
        S_probe = torch.empty(64, 2, device=DEV).uniform_(-1.0, 1.0, generator=g)
        A_new = torch.empty(n_probes, 2, device=DEV).uniform_(-1.0, 1.0, generator=g)
        Y_new = reward_fn(A_new) + sigma_ale * torch.randn(n_probes, device=DEV, generator=g)

        with torch.no_grad():
            mu_A = model(A).double()
            mu_S = model(S_probe).double()
            mu_new = model(A_new).double()
            inc_idx = int(mu_S.argmax())
            sigma2_emp = float((Y.double() - mu_A).square().mean().clamp(min=0.02, max=4.0))
            v_adam = flat_adam_v(model, opt)

        # Compute exact Jacobians for A, S_probe, A_new
        J_A = per_sample_grads(model, A)          # (t, P_full)
        J_S = per_sample_grads(model, S_probe)    # (64, P_full)
        J_new = per_sample_grads(model, A_new)    # (n_probes, P_full)
        P_full = J_A.shape[1]

        # Build the 5 belief operators' predictive covariance K_post(x, x') = Cov(Q(x), Q(x'))
        # 1. adam_precond: P = diag(lr / (sqrt(v) + 1e-8))
        P_adam_pre = 3e-2 / (torch.sqrt(v_adam) + 1e-8)
        # 2. adam_inv_v: P = diag(1 / (lam + v / sigma2))
        lam_a = max(1e-4, float(v_adam.mean()) * 0.1)
        P_adam_inv = 1.0 / (lam_a + v_adam / sigma2_emp)
        # 3. ivon_diag_gn: P = diag(1 / (lam_gn + sum_tau J_A^2 / sigma2_emp))
        h_gn = (J_A.square().sum(0)) / sigma2_emp
        # Empirical-Bayes prior precision across all weights: lam_gn = P_full * sigma2 / ||theta||^2
        theta_norm2 = sum(float(p.double().square().sum()) for p in model.parameters())
        lam_gn = max(1e-2, (P_full * sigma2_emp) / max(theta_norm2, 1e-4))
        P_ivon = 1.0 / (lam_gn + h_gn)
        # 4. full_ntk: exact dual posterior covariance!
        #    Prior Cov(Q(x), Q(x')) = (1/lam_gn) J(x) J(x')^T
        #    Posterior Cov(Q(x), Q(x')) = k(x,x') - k(x,A) (K_AA + sigma2 I)^{-1} k(A,x')
        K_AA = (J_A @ J_A.T) / lam_gn
        L_ntk = torch.linalg.cholesky(K_AA + sigma2_emp * torch.eye(t_hist, device=DEV, dtype=torch.float64))
        K_SA = (J_S @ J_A.T) / lam_gn
        K_newA = (J_new @ J_A.T) / lam_gn
        # Posterior cross-cov between S and A_new, and self-var of A_new and S and A:
        ntk_cov_S_new = (J_S @ J_new.T) / lam_gn - K_SA @ torch.cholesky_solve(K_newA.T, L_ntk)  # (64, n_probes)
        ntk_var_new = ((J_new.square().sum(1)) / lam_gn - (K_newA * torch.cholesky_solve(K_newA.T, L_ntk).T).sum(1)).clamp_min(1e-12)
        ntk_var_S = ((J_S.square().sum(1)) / lam_gn - (K_SA * torch.cholesky_solve(K_SA.T, L_ntk).T).sum(1)).clamp_min(1e-12)
        ntk_var_A = ((J_A.square().sum(1)) / lam_gn - (K_AA * torch.cholesky_solve(K_AA.T, L_ntk).T).sum(1)).clamp_min(1e-12)

        # 5. last_lam: recomputed full last-layer Empirical-Bayes Lambda
        with torch.no_grad():
            psi_A = model.features(A).double()
            psi_S = model.features(S_probe).double()
            psi_new = model.features(A_new).double()
            p_last = psi_A.shape[1]
            w_norm2 = float(model.head.weight.double().square().sum().clamp_min(1e-4))
            lam_last = max(1e-3, (p_last * sigma2_emp) / w_norm2)
            Lam_last = lam_last * torch.eye(p_last, device=DEV, dtype=torch.float64) + (psi_A.T @ psi_A) / sigma2_emp
            Sig_last = torch.cholesky_inverse(torch.linalg.cholesky(Lam_last))
            last_cov_S_new = psi_S @ Sig_last @ psi_new.T  # (64, n_probes)
            last_var_new = ((psi_new @ Sig_last) * psi_new).sum(1).clamp_min(1e-12)
            last_var_S = ((psi_S @ Sig_last) * psi_S).sum(1).clamp_min(1e-12)
            last_var_A = ((psi_A @ Sig_last) * psi_A).sum(1).clamp_min(1e-12)

        # Helper to compute diag-P posterior cov(S, new), var(new), var(S), var(A)
        def diag_covs(P_vec):
            cov_sn = (J_S * P_vec[None, :]) @ J_new.T
            v_new = ((J_new * P_vec[None, :]) * J_new).sum(1).clamp_min(1e-12)
            v_S = ((J_S * P_vec[None, :]) * J_S).sum(1).clamp_min(1e-12)
            v_A = ((J_A * P_vec[None, :]) * J_A).sum(1).clamp_min(1e-12)
            return cov_sn, v_new, v_S, v_A

        op_data = {
            "adam_precond": diag_covs(P_adam_pre),
            "adam_inv_v": diag_covs(P_adam_inv),
            "ivon_diag_gn": diag_covs(P_ivon),
            "full_ntk": (ntk_cov_S_new, ntk_var_new, ntk_var_S, ntk_var_A),
            op_names[-1]: (last_cov_S_new, last_var_new, last_var_S, last_var_A),
        }

        # OOD / Visited epistemic std ratio on S_probe (dist > 0.5 vs visited A)
        dists = torch.cdist(S_probe, A).amin(-1)
        far = dists > 0.5
        if far.any():
            for name in op_names:
                _, _, v_S, v_A = op_data[name]
                stats[name]["ood_ratio"].append(float(v_S[far].sqrt().mean() / v_A.sqrt().mean()))

        # For each held-out probe, execute REAL 1-step Adam AND REAL 15-step refit, and compare against all 5 operators!
        base_sd = copy.deepcopy(model.state_dict())
        base_opt_sd = copy.deepcopy(opt.state_dict())
        for j in range(n_probes):
            aj = A_new[j : j + 1]
            yj = Y_new[j : j + 1]
            innov = float(yj.double() - mu_new[j])

            # (A) Real 1-step Adam on single new obs
            m1 = MLPCritic(in_dim=2, hdim=32, rff_dim=rff_dim, seed=w_idx).to(DEV)
            m1.load_state_dict(base_sd)
            o1 = torch.optim.Adam(m1.parameters(), lr=3e-2)
            o1.load_state_dict(base_opt_sd)
            o1.zero_grad(set_to_none=True)
            F.mse_loss(m1(aj), yj).backward()
            o1.step()
            with torch.no_grad():
                q_1step = m1(S_probe).double()
                dq_1step = q_1step - mu_S
                sw_1step = float((q_1step.max() - q_1step[inc_idx]).clamp_min(0.0))

            # (B) Real 15-step refit on A U {aj}
            m2 = MLPCritic(in_dim=2, hdim=32, rff_dim=rff_dim, seed=w_idx).to(DEV)
            m2.load_state_dict(base_sd)
            o2 = torch.optim.Adam(m2.parameters(), lr=3e-2)
            o2.load_state_dict(base_opt_sd)
            A_aug = torch.cat((A, aj), dim=0)
            Y_aug = torch.cat((Y, yj), dim=0)
            for _ in range(15):
                o2.zero_grad(set_to_none=True)
                F.mse_loss(m2(A_aug), Y_aug).backward()
                o2.step()
            with torch.no_grad():
                q_refit = m2(S_probe).double()
                dq_refit = q_refit - mu_S
                sw_refit = float((q_refit.max() - q_refit[inc_idx]).clamp_min(0.0))

            for name in op_names:
                cov_sn, v_new, _, _ = op_data[name]
                cov_j = cov_sn[:, j]  # (64,)
                vj = float(v_new[j])
                # Exact Gaussian rank-1 predicted change: cov(S, new) / (sigma2 + v_new) * (y_new - mu_new)
                pred_dq = (cov_j / (sigma2_emp + vj)) * innov
                # Cosine similarity with real 1-step & real refit change vectors
                cos1 = float((pred_dq @ dq_1step) / (pred_dq.norm() * dq_1step.norm()).clamp_min(1e-12))
                cos2 = float((pred_dq @ dq_refit) / (pred_dq.norm() * dq_refit.norm()).clamp_min(1e-12))
                # R^2 for predicting dq_refit
                sse = float((dq_refit - pred_dq).square().sum())
                sst = float(dq_refit.square().sum().clamp_min(1e-12))
                r2 = 1.0 - sse / sst
                # Predictive spread vector c_j = cov(S, new) / sqrt(sigma2 + v_new) -> expected switch
                c_j = cov_j / math.sqrt(sigma2_emp + vj)
                pred_sw = predicted_switch_from_c(mu_S, c_j)

                stats[name]["cos_1step"].append(cos1)
                stats[name]["cos_refit"].append(cos2)
                stats[name]["r2_refit"].append(r2)
                stats[name]["pred_sw"].append(pred_sw)
                stats[name]["real_sw_1step"].append(sw_1step)
                stats[name]["real_sw_refit"].append(sw_refit)

    arch = f"RFF-skip MLP (rff={rff_dim})" if rff_dim > 0 else "Plain ELU MLP (rff=0)"
    print(f"\n=== Falsifier (i) on {arch} ({n_worlds} worlds x {n_probes} probes = {n_worlds*n_probes} events, {time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"  {'Operator':<16} {'cos(1step)':>10} {'cos(refit)':>10} {'R2(refit)':>10} {'rho(sw_rf)':>10} {'calib(rf)':>10} {'ood/vis':>8}", flush=True)
    for name in op_names:
        s = stats[name]
        c1 = sum(s["cos_1step"]) / len(s["cos_1step"])
        c2 = sum(s["cos_refit"]) / len(s["cos_refit"])
        r2 = sum(s["r2_refit"]) / len(s["r2_refit"])
        psw = torch.tensor(s["pred_sw"], dtype=torch.float64)
        rsw = torch.tensor(s["real_sw_refit"], dtype=torch.float64)
        rho = spearman_corr(psw, rsw)
        calib = float(psw.mean() / rsw.mean().clamp_min(1e-9))
        ood = sum(s["ood_ratio"]) / max(1, len(s["ood_ratio"]))
        print(f"  {name:<16} {c1:10.3f} {c2:10.3f} {r2:10.3f} {rho:10.3f} {calib:10.2f}x {ood:8.2f}", flush=True)


if __name__ == "__main__":
    evaluate_arch(rff_dim=0, n_worlds=48, t_hist=20, n_probes=8, sigma_ale=0.25)
    evaluate_arch(rff_dim=32, n_worlds=48, t_hist=20, n_probes=8, sigma_ale=0.25)
