"""qsd_bayes_trust_v7: the SOCP cone multiplier lives in the gradient, not the CG metric."""
import torch

import cleanrl.ppo_continuous_action_qsd_bayes_trust_v7 as module


def test_metric_gradient_reproduce_block_optimum_with_bounded_metric():
    device, dtype = torch.device("cuda"), torch.float64
    gen = torch.Generator(device=device).manual_seed(7)
    n, k = 256, 8
    alpha = torch.empty(n, device=device, dtype=dtype).uniform_(1.5, 120.0, generator=gen)
    beta = torch.empty(n, device=device, dtype=dtype).uniform_(1.5, 120.0, generator=gen)
    common = -torch.polygamma(1, alpha + beta)
    fisher = torch.stack(
        (torch.stack((torch.polygamma(1, alpha) + common, common), -1), torch.stack((common, torch.polygamma(1, beta) + common), -1)), -2
    )
    heads = torch.randn(n, k, 2, device=device, dtype=dtype, generator=gen)
    centered = heads - heads.mean(1, keepdim=True)
    sigma = centered.transpose(-1, -2) @ centered / (k - 1)
    gbar = torch.randn(n, 2, device=device, dtype=dtype, generator=gen)
    lam_kl, lam_epi, kappa = 3.0, 1.7, 0.6
    metric, g_eff, active = module.posterior_metric_blocks(fisher, sigma, gbar, lam_kl, lam_epi, kappa, newton_steps=16)
    H = lam_kl * fisher + lam_epi * sigma
    _, d_star, active_ref = module.socp_kkt_nu(H, sigma, gbar, kappa, newton_steps=16)
    d = torch.linalg.solve(lam_kl * metric, g_eff.unsqueeze(-1)).squeeze(-1)
    assert torch.equal(active, active_ref) and active.any() and (~active).any()
    torch.testing.assert_close(d, d_star, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(g_eff[~active], torch.zeros_like(g_eff[~active]), rtol=0, atol=1e-12)
    torch.testing.assert_close(metric, fisher + (lam_epi / lam_kl) * sigma, rtol=0, atol=0)
