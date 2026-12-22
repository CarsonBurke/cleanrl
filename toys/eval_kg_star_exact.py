"""Zero-variance exact DP evaluation of O(log H) closed-form optimal-batch KG_star vs exact DP.

Reuses Astra's exact colexicographic lattice from toys/decision_depth.py so every policy's
exact Bayesian regret gap (V* - V^pi) is computed in float64 with ZERO Monte Carlo noise.
"""

import math
from math import comb

import torch

from toys.decision_depth import backup, lattice, select


def normal_ei(z: torch.Tensor) -> torch.Tensor:
    z = z.clamp_min(0.0)
    phi = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    tail = 0.5 * torch.erfc(z / math.sqrt(2.0))
    return (phi - z * tail).clamp_min(0.0)


def gauss_kg_star_scores(a: torch.Tensor, b: torch.Tensor, rem: int, depths) -> torch.Tensor:
    """a, b: (n, 2) float64 Beta params; rem = T - t."""
    n = a + b
    mu = a / n
    if rem <= 1:
        return mu
    mu_max = mu.amax(-1, keepdim=True)
    regret = mu_max - mu
    var_epi = (a * b) / (n * n * (n + 1.0))
    var_ale = (mu * (1.0 - mu)).clamp_min(1e-12)
    v_alt = mu.flip(-1)
    gap = (mu - v_alt).abs()
    best = -regret
    for k in depths:
        if k >= rem:
            continue
        sigma_k = var_epi / torch.sqrt(var_epi + var_ale / float(k))
        evsi_k = sigma_k * normal_ei(gap / sigma_k.clamp_min(1e-15))
        val_k = -float(k) * regret + float(rem - k) * evsi_k
        best = torch.maximum(best, val_k)
    return best


def beta_kg_star_scores(a: torch.Tensor, b: torch.Tensor, rem: int, depths) -> torch.Tensor:
    n = a + b
    mu = a / n
    if rem <= 1:
        return mu
    mu_max = mu.amax(-1, keepdim=True)
    regret = mu_max - mu
    v_alt = mu.flip(-1)
    base_max = torch.maximum(mu, v_alt)
    best = -regret
    lg_a = torch.lgamma(a)
    lg_b = torch.lgamma(b)
    lg_n = torch.lgamma(n)
    for k in depths:
        if k >= rem:
            continue
        s = torch.arange(k + 1, device=a.device, dtype=a.dtype)
        log_comb = torch.lgamma(torch.tensor(k + 1.0, device=a.device, dtype=a.dtype)) - torch.lgamma(s + 1.0) - torch.lgamma(k - s + 1.0)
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


def brezzi_lai_scores(a: torch.Tensor, b: torch.Tensor, rem: int) -> torch.Tensor:
    n = a + b
    mu = a / n
    h = float(rem - 1)
    if h <= 0.0:
        return mu
    var_epi = (a * b) / (n * n * (n + 1.0))
    var_ale = (mu * (1.0 - mu)).clamp_min(1e-12)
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
                        (2.0 * torch.log(s) - torch.log(torch.log(s).clamp_min(1.0001)) - math.log(16.0 * math.pi)).clamp_min(1e-12)
                    ),
                ),
            ),
        ),
    )
    return mu + torch.sqrt(var_epi) * psi.clamp_min(0.0)


@torch.no_grad()
def eval_all(horizon: int, prior=((1, 1), (1, 1))):
    (a0, b0), (c0, d0) = prior
    i, j, k, children = lattice(horizon)
    names = [
        "greedy",
        "beta_kg1",
        "gauss_kg1",
        "gauss_kg_star_p2",
        "gauss_kg_star_all",
        "beta_kg_star_p2",
        "brezzi_lai",
        "exact_opt",
    ]
    returns = i.new_zeros((i.numel(), len(names)))
    p2_depths = tuple(2**m for m in range(7))  # 1, 2, 4, 8, 16, 32, 64
    for t in reversed(range(horizon)):
        n = comb(t + 3, 3)
        rem = horizon - t
        # counts from colexicographic bars: s1=i, f1=j-1-i, s2=k-j-1, f2=t-(k-2)
        s1 = i[:n]
        f1 = j[:n] - 1.0 - i[:n]
        s2 = k[:n] - j[:n] - 1.0
        f2 = float(t) + 2.0 - k[:n]
        a = torch.stack((s1 + a0, s2 + c0), dim=1)
        b = torch.stack((f1 + b0, f2 + d0), dim=1)
        means = a / (a + b)

        actual = backup(returns, children[:n], means)  # (n, 2, len(names))
        all_depths = tuple(range(1, min(rem, 33)))
        s_greedy = means
        s_bkg1 = beta_kg_star_scores(a, b, rem, (1,))
        s_gkg1 = gauss_kg_star_scores(a, b, rem, (1,))
        s_gkg_p2 = gauss_kg_star_scores(a, b, rem, p2_depths)
        s_gkg_all = gauss_kg_star_scores(a, b, rem, all_depths)
        s_bkg_p2 = beta_kg_star_scores(a, b, rem, p2_depths)
        s_bl = brezzi_lai_scores(a, b, rem)

        scores = torch.stack((s_greedy, s_bkg1, s_gkg1, s_gkg_p2, s_gkg_all, s_bkg_p2, s_bl), dim=2)
        next_returns = select(scores, actual[:, :, :-1])
        opt_val = actual[:, :, -1].amax(1, keepdim=True)
        returns = torch.cat((next_returns, opt_val), dim=1)

    opt = float(returns[0, -1])
    gaps = (returns[0, -1] - returns[0, :-1]).tolist()
    print(f"prior={prior} T={horizon:3d} V*={opt:.6f}")
    for name, gap in zip(names[:-1], gaps):
        print(f"  {name:<20} exact_gap={gap:.6f}")


if __name__ == "__main__":
    for prior in (((1, 1), (1, 1)), ((6, 4), (1, 1)), ((2, 4), (5, 5))):
        for T in (20, 50, 100):
            eval_all(T, prior)
