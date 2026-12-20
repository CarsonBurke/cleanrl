"""Unified continuous-noisy structural equilibrium and exact Knowledge Gradient (V5b).

Upgrades V5 after adversarial review:
1. Additive Bilateral Tangent Lifting (TangentCircuit):
   Instead of the rank-r^2 harmonic lifting (which freezes all 2r(m-r) rotational
   tangent directions of the rank-r manifold), use the exact jointly convex
   infimal-convolution bilateral lifting:
       min_{W1+W2=W, M_L, M_R >= 0} tr(W1' M_L^+ W1) + tr(W2 M_R^+ W2')
                                    + (lambda^2/4)(tr(M_L) + tr(M_R)) = lambda ||W||_*.
   Holding (M_L, M_R) fixed yields the left-right symmetric additive covariance
       P_add = 0.5 * (M_L (x) I_R + I_L (x) M_R),
   whose support is the EXACT rank-r tangent space (dim r(m_L + m_R - r) = 31 for r=1),
   preserving R_add h = v and exact cut-swap invariance (~1e-15).
2. BatchedStructuralMixture:
   Vectorizes all (n_tasks x n_cuts) branches into a single batched CUDA SVD & Cholesky,
   with Bayes-consistent prior scaling P_Bayes = (v_birth / d_feat) I + (sigma^2 / n) P_add
   and theoretically grounded noise-floor thresholding lambda(n) = c_lam * sigma * sqrt(m / n).
3. Exact vectorized branch-free Frazier-Powell-Dayanik Knowledge Gradient (exact_correlated_kg).
"""
import math

import torch

from equilibrium_v1 import Circuit


class SymmetricCircuit(Circuit):
    """Circuit equilibrium supporting both harmonic (rank r^2) and additive tangent (rank r(mL+mR-r)) metrics."""

    def harmonic_factor(self):
        """Harmonic bilateral factor B with B B' = K_harm (rank sum_j r_j^2)."""
        u, _, vh = self.modes(self.z)
        factors = []
        for uj, mass_j, vhj, idx in zip(u, self.mass, vh, self.inverse):
            active = mass_j > 0
            if not active.any():
                continue
            ua = uj[:, active]
            va = vhj[active, :].T
            sa = mass_j[active]
            kappa = (2.0 / self.cost) * (sa[:, None] * sa[None, :]) / (sa[:, None] + sa[None, :])
            atoms = torch.einsum("ia,jb,ab->ijab", ua, va, kappa.sqrt()).reshape(-1, sa.numel() ** 2)
            factors.append(atoms[idx])
        if not factors:
            return self.gram.new_zeros(len(self.drive), 0)
        return torch.cat(factors, dim=1)

    def tangent_factor(self):
        """Additive bilateral tangent factor B with B B' = 0.5 * sum_j P_j'(M_L (x) I + I (x) M_R)P_j.

        Exact support is the full rank-r tangent space (dim r(m_L + m_R - r)),
        invariant to swapping cut halves and satisfying R_add h = v exactly.
        """
        u, _, vh = self.modes(self.z)
        right_w = self.w.size(1) // self.width
        eye_l = torch.eye(self.width, device=u.device, dtype=u.dtype)
        eye_r = torch.eye(right_w, device=u.device, dtype=u.dtype)
        inv_sqrt2 = math.sqrt(0.5)
        factors = []
        for uj, mass_j, vhj, idx in zip(u, self.mass, vh, self.inverse):
            active = mass_j > 0
            if not active.any():
                continue
            scale = (mass_j[active] / self.cost).sqrt() * inv_sqrt2
            left_a = uj[:, active] * scale[None, :]     # [m_L, r]
            right_a = vhj[active, :].T * scale[None, :] # [m_R, r]
            b_left = torch.einsum("ia,jq->ijaq", left_a, eye_r).reshape(self.width * right_w, -1)[idx]
            b_right = torch.einsum("ip,ja->ijpa", eye_l, right_a).reshape(self.width * right_w, -1)[idx]
            factors.append(b_left)
            factors.append(b_right)
        if not factors:
            return self.gram.new_zeros(len(self.drive), 0)
        return torch.cat(factors, dim=1)

    def _response_from_factor(self, b):
        if not b.size(1):
            return torch.zeros_like(self.gram)
        h = b.T @ (self.gram / self.n) @ b
        h.diagonal().add_(1.0)
        return b @ torch.cholesky_solve(b.T, torch.linalg.cholesky(h))

    def susceptibility(self, mode="tangent"):
        b = self.tangent_factor() if mode == "tangent" else self.harmonic_factor()
        return self._response_from_factor(b)


def exact_correlated_kg(mu, sig_cols):
    """Exact 1-step Gaussian Knowledge Gradient E_z[max_a (mu_a + c_a z)] - max_a mu_a.

    Branch-free vectorized Frazier-Powell-Dayanik upper convex envelope using
    exact IEEE-754 total ordering (no eps, zero transitivity cycles, zero 0/0 NaNs).
    """
    orig_shape = mu.shape[:-1]
    a_dim = mu.shape[-1]
    m = mu.reshape(-1, a_dim)
    c = sig_cols.reshape(-1, a_dim)
    device, dtype = m.device, m.dtype

    if a_dim <= 1:
        return torch.zeros(orig_shape, device=device, dtype=dtype)

    dc = c[:, None, :] - c[:, :, None]
    dm = m[:, :, None] - m[:, None, :]
    pos = dc > 0.0
    neg = dc < 0.0
    eq = dc == 0.0

    idx = torch.arange(a_dim, device=device)
    tie_lose = eq & (
        (m[:, None, :] > m[:, :, None])
        | ((m[:, None, :] == m[:, :, None]) & (idx[None, None, :] > idx[None, :, None]))
    )
    dominated_tie = tie_lose.any(dim=2)

    safe_dc = torch.where(pos | neg, dc, torch.ones_like(dc))
    ratio = dm / safe_dc
    low = torch.where(neg, ratio, torch.full_like(ratio, -float("inf"))).amax(dim=2)
    high = torch.where(pos, ratio, torch.full_like(ratio, float("inf"))).amin(dim=2)
    active = (~dominated_tie) & (high > low)

    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_2 = 1.0 / math.sqrt(2.0)

    def norm_cdf(x):
        return 0.5 * (1.0 + torch.erf(x * inv_sqrt_2))

    def norm_pdf(x):
        return torch.where(
            torch.isfinite(x),
            inv_sqrt_2pi * torch.exp(-0.5 * x.clamp(-40.0, 40.0).square()),
            torch.zeros_like(x),
        )

    low_clean = torch.where(active, low, torch.zeros_like(low))
    high_clean = torch.where(active, high, torch.zeros_like(high))

    prob = (norm_cdf(high_clean) - norm_cdf(low_clean)).clamp_min(0.0)
    z_int = norm_pdf(low_clean) - norm_pdf(high_clean)
    expected_max = torch.where(active, m * prob + c * z_int, torch.zeros_like(m)).sum(dim=1)
    return (expected_max - m.amax(dim=1)).clamp_min(0.0).view(orig_shape)


class BatchedStructuralMixture:
    """Vectorized continuous-noisy structural mixture across T tasks and J cuts on CUDA.

    Runs a single batched [T*J, m, m] CUDA SVD and batched [T, J, d, d] Cholesky
    for ~100x speedup over sequential single-branch solves. Uses:
    - Noise-floor threshold lambda(n) = c_lambda * sigma * sqrt(m / n)
    - Bayes-consistent prior P_Bayes = (birth_pred_var / x_norm2) I + (sigma^2 / n) P_metric
      where P_metric is either 'tangent' (additive bilateral, rank r(2m-r)) or 'harmonic' (rank r^2)
    - Exact prequential (one-step-ahead) marginal log-likelihood for p(cut | D).
    """

    def __init__(
        self,
        n_tasks,
        shape,
        cuts,
        *,
        noise_std=0.25,
        c_lambda=1.25,
        birth_pred_var=0.5,
        x_norm2=256.0,
        metric_scale=1.0,
        metric_mode="tangent",
    ):
        self.n_tasks = int(n_tasks)
        self.shape = shape
        self.cuts = list(cuts)
        self.n_cuts = len(self.cuts)
        self.noise_std = float(noise_std)
        self.noise_var = float(noise_std) ** 2
        self.c_lambda = float(c_lambda)
        self.birth_var = float(birth_pred_var) / float(x_norm2)
        self.metric_scale = float(metric_scale)
        self.metric_mode = metric_mode

        grid = torch.arange(math.prod(shape), device="cuda").reshape(shape)
        self.order = torch.stack([grid.permute(c).flatten() for c in self.cuts])  # [J, d]
        self.inverse = self.order.argsort(1)                                      # [J, d]
        self.m = shape[cuts[0][0]] * shape[cuts[0][1]]                            # 16
        self.d = grid.numel()                                                     # 256
        if self.m * self.m != self.d:
            raise ValueError("BatchedStructuralMixture expects square cuts (m x m = d)")

        dtype = torch.float64
        self.z = torch.zeros((n_tasks, self.n_cuts, self.m, self.m), device="cuda", dtype=dtype)
        self.x_sum = torch.zeros((n_tasks, self.d, self.d), device="cuda", dtype=dtype)
        self.xy_sum = torch.zeros((n_tasks, self.d), device="cuda", dtype=dtype)
        self.log_evidence = torch.zeros((n_tasks, self.n_cuts), device="cuda", dtype=dtype)
        self.n = 0

        self.eye_d = torch.eye(self.d, device="cuda", dtype=dtype)
        self.eye_m = torch.eye(self.m, device="cuda", dtype=dtype)
        self.mu = torch.zeros((n_tasks, self.n_cuts, self.d), device="cuda", dtype=dtype)
        self.sigma = self.birth_var * self.eye_d.view(1, 1, self.d, self.d).expand(n_tasks, self.n_cuts, -1, -1).clone()

    @property
    def cut_probs(self):
        return torch.softmax(self.log_evidence, dim=1)  # [T, J]

    def current_lambda(self):
        return self.c_lambda * self.noise_std * math.sqrt(self.m / max(self.n, 1))

    def _settle_and_build_priors(self, dr_iters=48):
        """Solve single-cut nuclear-norm equilibria across all (T, J) in one batched CUDA SVD."""
        t_dim, j_dim, m, d = self.n_tasks, self.n_cuts, self.m, self.d
        lam = self.current_lambda()
        g_mean = self.x_sum / self.n     # [T, d, d]
        h_mean = self.xy_sum / self.n    # [T, d]

        # Single-cut DR with adaptive step based on mean trace scale so convergence is fast at all n.
        # For orthogonal ||x||^2 = 256, trace(g_mean) = 256, mean nonzero eig = 256 / n.
        step = max(1.0, float(self.n) / 256.0)
        sys = step * g_mean + self.eye_d[None, :, :]
        chol_sys = torch.linalg.cholesky(sys)  # [T, d, d]
        threshold = step * lam

        # Gather/scatter indices for batched cuts: order [J, d], inverse [J, d]
        ord_exp = self.order[None, :, :].expand(t_dim, -1, -1)     # [T, J, d]
        inv_exp = self.inverse[None, :, :].expand(t_dim, -1, -1)   # [T, J, d]

        z = self.z.reshape(t_dim * j_dim, m, m)
        for _ in range(dr_iters):
            u, s, vh = torch.linalg.svd(z, full_matrices=False, driver="gesvdj")
            mass = (s - threshold).relu()
            w = (u * mass.unsqueeze(1)) @ vh  # [T*J, m, m]

            # Reflect in cut order, scatter to canonical order [T, J, d]
            refl_cut = (2.0 * w - z).reshape(t_dim, j_dim, d)
            refl_canon = refl_cut.gather(2, inv_exp)  # [T, J, d]
            # Compute h_mean - g_mean @ refl_canon for all J cuts simultaneously: [T, d, J]
            rhs = h_mean[:, :, None] - torch.bmm(g_mean, refl_canon.transpose(1, 2))
            msg_canon = torch.cholesky_solve(rhs, chol_sys).transpose(1, 2)  # [T, J, d]
            msg_cut = msg_canon.gather(2, ord_exp).reshape(t_dim * j_dim, m, m)
            z = w + step * msg_cut

        u, s, vh = torch.linalg.svd(z, full_matrices=False, driver="gesvdj")
        mass = (s - threshold).relu()
        self.z = z.reshape(t_dim, j_dim, m, m)

        # Build Bayes-consistent symmetric prior P_Bayes [T, J, d, d]
        bayes_scale = self.metric_scale * (self.noise_var / self.n)
        if self.metric_mode == "tangent":
            # M_L = (1/lam) U diag(mass) U', M_R = (1/lam) V diag(mass) V'
            # P_add = 0.5 * (M_L (x) I + I (x) M_R)
            m_l = (u * (mass / lam).unsqueeze(1)) @ u.mT                    # [TJ, m, m]
            v = vh.mT
            m_r = (v * (mass / lam).unsqueeze(1)) @ vh                      # [TJ, m, m]
            eye_m = self.eye_m[None, :, :]
            p_cut = 0.5 * (
                torch.einsum("bik,bjl->bijkl", m_l, eye_m.expand_as(m_l))
                + torch.einsum("bik,bjl->bijkl", eye_m.expand_as(m_r), m_r)
            ).reshape(t_dim, j_dim, d, d)
        elif self.metric_mode == "harmonic":
            # kappa_{ab} = (2/lam) s_a s_b / (s_a + s_b) on u_a (x) v_b
            sa = mass
            denom = (sa[:, :, None] + sa[:, None, :]).clamp_min(1e-30)
            kappa = torch.where(
                (sa[:, :, None] > 0) & (sa[:, None, :] > 0),
                (2.0 / lam) * (sa[:, :, None] * sa[:, None, :]) / denom,
                torch.zeros_like(denom),
            )
            v = vh.mT
            # P_cut[(i,j), (k,l)] = sum_{a,b} kappa_{ab} u_{ia} u_{ka} v_{jb} v_{lb}
            # Factor via U_sq[i,k,a] = u_{ia} u_{ka} and V_sq[j,l,b] = v_{jb} v_{lb}
            # Equivalently: let Q[b, i, j, a, b'] -> compute via gram of atoms:
            atoms = torch.einsum("nia,njb,nab->nijab", u, v, kappa.sqrt()).reshape(t_dim * j_dim, d, m * m)
            p_cut = torch.bmm(atoms, atoms.transpose(1, 2)).reshape(t_dim, j_dim, d, d)
        else:
            raise ValueError(f"Unknown metric_mode: {self.metric_mode}")

        # Permute from cut order to canonical order along BOTH matrix axes:
        # p_canon[t, j, a, b] = p_cut[t, j, inv[j, a], inv[j, b]]
        p_row = p_cut.gather(2, inv_exp[:, :, :, None].expand(-1, -1, -1, d))
        p_canon = p_row.gather(3, inv_exp[:, :, None, :].expand(-1, -1, d, -1))
        prior = bayes_scale * p_canon + self.birth_var * self.eye_d[None, None, :, :]
        return prior, (mass.reshape(t_dim, j_dim, m) > 1e-9).sum(dim=2)

    def observe_and_update(self, x, y, *, dr_iters=48):
        """Score incoming block [T, B, d], [T, B] prequentially, then update all posteriors."""
        t_dim, b_dim, _ = x.shape
        # 1. Exact prequential (out-of-sample) block log-likelihood under current belief
        # pred_mean: [T, J, B]
        pred_mean = torch.einsum("tbd,tjd->tjb", x, self.mu)
        # pred_cov: [T, J, B, B]
        pred_cov = torch.einsum("tbd,tjde,tce->tjbc", x, self.sigma, x)
        pred_cov.diagonal(dim1=-2, dim2=-1).add_(self.noise_var)
        chol = torch.linalg.cholesky(pred_cov)
        resid = (y[:, None, :] - pred_mean).unsqueeze(-1)  # [T, J, B, 1]
        quad = (resid * torch.cholesky_solve(resid, chol)).sum(dim=(-2, -1))
        logdet = 2.0 * chol.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
        self.log_evidence = self.log_evidence - 0.5 * (quad + logdet + b_dim * math.log(2.0 * math.pi))

        # 2. Accumulate sufficient statistics and settle all (T, J) branches
        self.x_sum = self.x_sum + torch.bmm(x.transpose(1, 2), x)
        self.xy_sum = self.xy_sum + torch.bmm(x.transpose(1, 2), y.unsqueeze(-1)).squeeze(-1)
        self.n += b_dim

        prior, ranks = self._settle_and_build_priors(dr_iters=dr_iters)
        # Posterior: Sigma = (P^-1 + X'X / sigma^2)^-1, mu = Sigma (X'y / sigma^2)
        chol_p = torch.linalg.cholesky(prior)
        inv_p = torch.cholesky_inverse(chol_p)
        prec = inv_p + (self.x_sum / self.noise_var)[:, None, :, :]
        chol_prec = torch.linalg.cholesky(prec)
        self.sigma = torch.cholesky_inverse(chol_prec)
        rhs = (self.xy_sum / self.noise_var)[:, None, :, None].expand(-1, self.n_cuts, -1, -1)
        self.mu = torch.cholesky_solve(rhs, chol_prec).squeeze(-1)
        return ranks

    def mixture_moments(self, features):
        """Predictive mean [T, M] and full cross-query covariance [T, M, M] across all cuts.

        Args:
            features: [T, M, d] feature matrix per task.
        """
        probs = self.cut_probs  # [T, J]
        means = torch.einsum("tmd,tjd->tjm", features, self.mu)       # [T, J, M]
        mean = (probs[:, :, None] * means).sum(dim=1)                 # [T, M]
        covs = torch.einsum("tmd,tjde,tne->tjmn", features, self.sigma, features)  # [T, J, M, M]
        within = (probs[:, :, None, None] * covs).sum(dim=1)          # [T, M, M]
        diff = means - mean[:, None, :]                               # [T, J, M]
        between = torch.einsum("tj,tjm,tjn->tmn", probs, diff, diff)  # [T, M, M]
        return mean, within + between
