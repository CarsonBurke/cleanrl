"""Neon's BAMDP learners plugin for toys/bamdp_bench.py.

Tests Open Questions A, B, and C's theoretical predictions directly against exact DP:
  - gaussian_evsi: 1-step closed-form Gaussian EVSI (isolates moment-aliasing gap vs Beta KG1)
  - gauss_kg_star: O(log H) closed-form optimal-batch-depth Gaussian KG:
        nu_a = max_{k in {1,2,4,8,16,32}} [ mu_a + ((H-k)/k) * sigma_tilde(k) * f(|mu_a - V_alt| / sigma_tilde(k)) ]
    where sigma_tilde(k) = sigma_epi^2 / sqrt(sigma_epi^2 + sigma_ale^2 / k).
    Zero tree search, uses only (mu, sigma_epi, sigma_ale, V_alt, H) -> transfers verbatim to continuous critics!
  - beta_kg_star: exact Beta-Binomial optimal-batch-depth KG over k in {1,2,4,8,16,32} (k+1 outcomes, no 2^k tree)
  - brezzi_lai: Brezzi-Lai (2002) closed-form Gaussian Gittins index psi(H * sigma_epi^2 / sigma_ale^2)
  - ids_beta: Information-Directed Sampling minimizing Delta_a^2 / I(A*; R_a)
  - proj_gauss_kg_star: memoryless projection actor pi = softmax(nu_gauss_kg_star / tau)
"""

import math

import torch

from toys.bamdp_bench import DEV, Learner


def normal_ei(z: torch.Tensor) -> torch.Tensor:
    """f(z) = phi(z) - z * Phi(-z) for z >= 0."""
    z = z.clamp_min(0.0)
    phi = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    tail = 0.5 * torch.erfc(z / math.sqrt(2.0))
    return (phi - z * tail).clamp_min(0.0)


def _gauss_kg_batch_score(counts: torch.Tensor, rem: int, depths=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32)) -> torch.Tensor:
    """Exact H-step optimal-batch-depth Gaussian Knowledge Gradient value V_*(a).

    rem = T - t (total remaining pulls including current pull).
    Committing to k pulls on arm a (1 <= k < rem) then exploiting max(mu_a^{(k)}, V_alt)
    for (rem - k) pulls has exact net H-step gain over immediate exploitation:
        Delta V(a; k) = -k * (mu_max - mu_a) + (rem - k) * EVSI_k(a),
    where sigma_k = sigma_epi^2 / sqrt(sigma_epi^2 + sigma_ale^2 / k).
    """
    a = counts[..., 0] + 1.0
    b = counts[..., 1] + 1.0
    n = a + b
    mu = a / n
    if rem <= 1:
        return mu
    mu_max = mu.amax(-1, keepdim=True)
    regret = mu_max - mu
    var_epi = (a * b) / (n * n * (n + 1.0))
    var_ale = (mu * (1.0 - mu)).clamp_min(1e-8)
    v_alt = torch.stack((mu[:, 1], mu[:, 0]), dim=-1)
    gap = (mu - v_alt).abs()
    best = -regret  # k=0 fallback preserves mu ordering when all EVSI_k == 0
    for k in depths:
        if k >= rem:
            continue
        sigma_k = var_epi / torch.sqrt(var_epi + var_ale / float(k))
        evsi_k = sigma_k * normal_ei(gap / sigma_k.clamp_min(1e-12))
        val_k = -float(k) * regret + float(rem - k) * evsi_k
        best = torch.maximum(best, val_k)
    return best


def _beta_kg_batch_score(counts: torch.Tensor, rem: int, depths=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32)) -> torch.Tensor:
    """Exact H-step Beta-Binomial optimal-batch-depth KG over k pulls (k+1 outcomes, no 2^k tree)."""
    a = counts[..., 0] + 1.0
    b = counts[..., 1] + 1.0
    n = a + b
    mu = a / n
    if rem <= 1:
        return mu
    mu_max = mu.amax(-1, keepdim=True)
    regret = mu_max - mu
    v_alt = torch.stack((mu[:, 1], mu[:, 0]), dim=-1)
    base_max = torch.maximum(mu, v_alt)
    best = -regret
    lg_a = torch.lgamma(a)
    lg_b = torch.lgamma(b)
    lg_n = torch.lgamma(n)
    for k in depths:
        if k >= rem:
            continue
        s = torch.arange(k + 1, device=counts.device, dtype=counts.dtype)
        log_comb = torch.lgamma(torch.tensor(k + 1.0, device=counts.device, dtype=counts.dtype)) - torch.lgamma(s + 1.0) - torch.lgamma(k - s + 1.0)
        log_pmf = (
            log_comb[None, None, :]
            + torch.lgamma(a[..., None] + s)
            + torch.lgamma(b[..., None] + (k - s))
            - torch.lgamma(n[..., None] + k)
            - (lg_a + lg_b - lg_n)[..., None]
        )
        pmf = torch.exp(log_pmf)
        mu_post = (a[..., None] + s) / (n[..., None] + k)
        e_max = (pmf * torch.maximum(mu_post, v_alt[..., None])).sum(-1)
        evsi_k = (e_max - base_max).clamp_min(0.0)
        val_k = -float(k) * regret + float(rem - k) * evsi_k
        best = torch.maximum(best, val_k)
    return best


class GaussianEVSI(Learner):
    """Depth-1 closed-form Gaussian EVSI (Knowledge Gradient)."""

    name = "gaussian_evsi"

    def act(self, t):
        return _gauss_kg_batch_score(self.counts, self.T - t, depths=(1,)).argmax(-1)


class OptimalBatchGaussianKG(Learner):
    """O(log H) closed-form optimal-batch-depth Gaussian KG (k in 1,2,4,8,16,32)."""

    name = "gauss_kg_star"

    def act(self, t):
        return _gauss_kg_batch_score(self.counts, self.T - t, depths=(1, 2, 4, 8, 16, 32)).argmax(-1)


class OptimalBatchBetaKG(Learner):
    """Exact Beta-Binomial optimal-batch-depth KG (k in 1,2,4,8,16,32; exact moments + skew)."""

    name = "beta_kg_star"

    def act(self, t):
        return _beta_kg_batch_score(self.counts, self.T - t, depths=(1, 2, 4, 8, 16, 32)).argmax(-1)


class BrezziLaiGittins(Learner):
    """Brezzi-Lai (2002) closed-form Gaussian Gittins index with s = H * sigma_epi^2 / sigma_ale^2."""

    name = "brezzi_lai"

    def act(self, t):
        h = float(self.T - 1 - t)
        a = self.counts[..., 0] + 1.0
        b = self.counts[..., 1] + 1.0
        n = a + b
        mu = a / n
        if h <= 0.0:
            return mu.argmax(-1)
        var_epi = (a * b) / (n * n * (n + 1.0))
        var_ale = (mu * (1.0 - mu)).clamp_min(1e-8)
        s = (h * var_epi / var_ale).clamp_min(1e-12)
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
                            (2.0 * torch.log(s) - torch.log(torch.log(s).clamp_min(1.0001)) - math.log(16.0 * math.pi)).clamp_min(1e-8)
                        ),
                    ),
                ),
            ),
        )
        return (mu + torch.sqrt(var_epi) * psi.clamp_min(0.0)).argmax(-1)


class ExactBetaIDS(Learner):
    """Information-Directed Sampling minimizing Delta_a^2 / I(A*; R_a) (64 Beta draws)."""

    name = "ids_beta"

    def act(self, t):
        a = self.counts[..., 0] + 1.0
        b = self.counts[..., 1] + 1.0
        mu = a / (a + b)
        samples = torch.distributions.Beta(a, b).sample((64,))
        e_max = samples.amax(-1).mean(0)
        delta = (e_max[:, None] - mu).clamp_min(1e-8)
        a1_wins = (samples[..., 1] > samples[..., 0]).float()
        p1 = a1_wins.mean(0).clamp(1e-6, 1.0 - 1e-6)
        h_prior = -(p1 * p1.log() + (1.0 - p1) * (1.0 - p1).log())
        p_r1 = samples.mean(0).clamp(1e-6, 1.0 - 1e-6)
        p1_r1 = ((a1_wins[..., None] * samples).mean(0) / p_r1).clamp(1e-6, 1.0 - 1e-6)
        p1_r0 = ((a1_wins[..., None] * (1.0 - samples)).mean(0) / (1.0 - p_r1)).clamp(1e-6, 1.0 - 1e-6)
        h_r1 = -(p1_r1 * p1_r1.log() + (1.0 - p1_r1) * (1.0 - p1_r1).log())
        h_r0 = -(p1_r0 * p1_r0.log() + (1.0 - p1_r0) * (1.0 - p1_r0).log())
        info = (h_prior[:, None] - (p_r1 * h_r1 + (1.0 - p_r1) * h_r0)).clamp_min(1e-10)
        return ((delta * delta) / info).argmin(-1)


class ProjectionGaussKGStar(Learner):
    """Memoryless projection actor pi = softmax(lr * gauss_kg_star) (lr = inverse temperature)."""

    name = "proj_gauss_kg_star"
    has_lr = True

    def act(self, t):
        scores = _gauss_kg_batch_score(self.counts, self.T - t, depths=(1, 2, 4, 8, 16, 32))
        probs = torch.softmax(self.lr * scores, dim=-1)
        return torch.multinomial(probs, 1).squeeze(-1)


LEARNERS = [
    GaussianEVSI,
    OptimalBatchGaussianKG,
    OptimalBatchBetaKG,
    BrezziLaiGittins,
    ExactBetaIDS,
    ProjectionGaussKGStar,
]
