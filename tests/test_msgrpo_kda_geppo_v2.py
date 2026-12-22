"""Unit tests for MS-GRPO Fork 3 v2: Decoupled Beta-KL Mirror Descent + SPO + Pre-Step Brake GePPO."""
import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Beta, kl_divergence

from cleanrl.msgrpo.msgrpo_kda_geppo_v2 import (
    Args,
    decoupled_beta_kl,
    exact_beta_kl,
    geppo_v2_actor_loss,
)
from cleanrl.msgrpo.msgrpo_kda_lstd_v1 import ActorOnlyAgent


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def test_exact_and_decoupled_beta_kl_identities_and_orthogonality_cuda():
    """Verify exact Beta KL matches torch.distributions.kl_divergence, vanishes with zero grad at identity, and separates mean vs conc."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    B, D = 128, 6
    a0 = torch.rand(B, D, device=device) * 15.0 + 1.5
    b0 = torch.rand(B, D, device=device) * 15.0 + 1.5
    a1 = (torch.rand(B, D, device=device) * 15.0 + 1.5).requires_grad_(True)
    b1 = (torch.rand(B, D, device=device) * 15.0 + 1.5).requires_grad_(True)

    # 1. Exact parity with PyTorch's analytical kl_divergence(Beta, Beta)
    got = exact_beta_kl(a0, b0, a1, b1)
    ref = kl_divergence(Beta(a0, b0), Beta(a1, b1)).sum(-1)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)

    # 2. Identity: zero value and zero gradient at (a, b) == (a0, b0) -> ZERO steady-state bias!
    a_id = a0.detach().clone().requires_grad_(True)
    b_id = b0.detach().clone().requires_grad_(True)
    kl_ex, kl_m, kl_c = decoupled_beta_kl(a0, b0, a_id, b_id)
    assert kl_ex.abs().max().item() < 1e-6
    assert kl_m.abs().max().item() < 1e-6
    assert kl_c.abs().max().item() < 1e-6
    (kl_ex + kl_m + kl_c).sum().backward()
    assert a_id.grad.abs().max().item() < 1e-4
    assert b_id.grad.abs().max().item() < 1e-4

    # 3. Pure concentration scaling (same mean m0, 2x concentration k = 2*k0): kl_mean == 0, kl_conc == kl_exact > 0!
    kl_ex_c, kl_m_c, kl_c_c = decoupled_beta_kl(a0, b0, 2.0 * a0, 2.0 * b0)
    assert kl_m_c.abs().max().item() < 1e-5
    assert kl_c_c.min().item() > 0.05
    torch.testing.assert_close(kl_c_c, kl_ex_c, rtol=1e-5, atol=1e-5)

    # 4. Pure mean shift (same concentration k0, shifted mean): kl_conc == 0, kl_mean == kl_exact > 0!
    k0 = a0 + b0
    m_shift = (a0 / k0 * 0.7 + 0.15).clamp(0.05, 0.95)
    a_shift = m_shift * k0
    b_shift = k0 - a_shift
    kl_ex_m, kl_m_m, kl_c_m = decoupled_beta_kl(a0, b0, a_shift, b_shift)
    assert kl_c_m.abs().max().item() < 5e-5
    assert kl_m_m.mean().item() > 0.05
    torch.testing.assert_close(kl_m_m, kl_ex_m, rtol=1e-4, atol=5e-5)

    # 5. High-kappa (k0=1000) small-perturbation FP64 gradient parity (zero dead gradients!)
    m_hi = torch.rand(B, D, device=device) * 0.9 + 0.05
    a_hi0 = m_hi * 1000.0
    b_hi0 = (1.0 - m_hi) * 1000.0
    a_hi1 = (a_hi0 * (1.0 + 1e-3 * torch.randn_like(a_hi0))).detach().requires_grad_(True)
    b_hi1 = (b_hi0 * (1.0 + 1e-3 * torch.randn_like(b_hi0))).detach().requires_grad_(True)
    _, klm_f32, klc_f32 = decoupled_beta_kl(a_hi0, b_hi0, a_hi1, b_hi1)
    (klm_f32 + klc_f32).sum().backward()
    a_hi1_64 = a_hi1.detach().double().requires_grad_(True)
    b_hi1_64 = b_hi1.detach().double().requires_grad_(True)
    _, klm_f64, klc_f64 = decoupled_beta_kl(a_hi0.double(), b_hi0.double(), a_hi1_64, b_hi1_64)
    (klm_f64 + klc_f64).sum().backward()
    assert (a_hi1.grad == 0.0).float().mean().item() == 0.0
    torch.testing.assert_close(a_hi1.grad, a_hi1_64.grad.float(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(b_hi1.grad, b_hi1_64.grad.float(), rtol=1e-4, atol=1e-5)


def test_compiled_reduce_overhead_geppo_v2_spo_and_ppo_cuda():
    """Verify fullgraph reduce-overhead torch.compile on SPO+Decoupled-MD & PPO, SPO restoring pull, and advantage-scale invariance."""
    torch.manual_seed(1)
    device = torch.device("cuda")
    B, obs_dim, act_dim = 256, 17, 6

    for surrogate, c_m, c_c in (("spo", 0.15, 2.0), ("ppo", 0.0, 0.0)):
        args = Args(surrogate=surrogate, kl_mean_coef=c_m, kl_conc_coef=c_c, clip_coef=0.2)
        agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim)).to(device)
        opt = torch.optim.Adam(agent.parameters(), lr=1e-3, fused=True)

        def fn(o, n, lp, aa, ab, adv, wp, ascale):
            return geppo_v2_actor_loss(agent, o, n, lp, aa, ab, adv, wp, ascale, args)

        c_fn = torch.compile(fn, mode="reduce-overhead", fullgraph=True, dynamic=False)
        obs = torch.randn(B, obs_dim, device=device)
        with torch.no_grad():
            alp, bet = agent.get_policy(obs)
            nat = Beta(alp, bet).sample().clamp(1e-6, 1.0 - 1e-6)
            anc_lp = agent.action_logprob(alp, bet, nat)

        adv = torch.randn(B, device=device) * 0.1
        w_pool = torch.rand(B, device=device) * 1.5
        adv_scale = adv.std(unbiased=False)

        # At step 0, exact analytical KL, kl_mean, kl_conc must all be ~0!
        for step_i in range(4):
            torch.compiler.cudagraph_mark_step_begin()
            loss, metrics = c_fn(obs, nat, anc_lp, alp, bet, adv, w_pool, adv_scale)
            if step_i == 0:
                assert metrics[2].item() < 1e-6  # kl_exact == 0
                assert metrics[5].item() < 1e-6  # kl_mean == 0
                assert metrics[6].item() < 1e-6  # kl_conc == 0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            assert torch.isfinite(gn) and gn.item() > 0.0
            assert torch.isfinite(metrics).all()
            opt.step()

        # After 4 steps, kl_exact must be strictly positive and finite
        torch.compiler.cudagraph_mark_step_begin()
        _, metrics_end = c_fn(obs, nat, anc_lp, alp, bet, adv, w_pool, adv_scale)
        assert metrics_end[2].item() > 0.0 and torch.isfinite(metrics_end).all()

        # Verify global pool_weight scaling invariance & advantage-scale homogeneity!
        l1, _ = geppo_v2_actor_loss(agent, obs, nat, anc_lp, alp, bet, adv, w_pool, adv_scale, args)
        l2, _ = geppo_v2_actor_loss(agent, obs, nat, anc_lp, alp, bet, adv, w_pool * 5.0, adv_scale, args)
        torch.testing.assert_close(l1, l2, rtol=1e-5, atol=1e-6)
        l3, _ = geppo_v2_actor_loss(agent, obs, nat, anc_lp, alp, bet, adv * 3.0, w_pool, adv_scale * 3.0, args)
        torch.testing.assert_close(l3, l1 * 3.0, rtol=1e-5, atol=1e-6)

    # Explicit SPO restoring-pull check: for A > 0, loss increases for r > 1.2; for A < 0, loss increases for r < 0.8
    args_spo = Args(surrogate="spo", kl_mean_coef=0.0, kl_conc_coef=0.0, clip_coef=0.2)
    agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim)).to(device)
    obs = torch.randn(B, obs_dim, device=device)
    with torch.no_grad():
        alp, bet = agent.get_policy(obs)
        nat = Beta(alp, bet).sample().clamp(1e-6, 1.0 - 1e-6)
        anc_lp = agent.action_logprob(alp, bet, nat)
    w_one = torch.ones(B, device=device)
    s_one = torch.ones((), device=device)
    # A > 0: optimal ratio is 1.2 (logratio=log(1.2)~0.182); pushing to logratio=0.5 (r=1.65) must have HIGHER loss than r=1.2!
    l_opt_pos, _ = geppo_v2_actor_loss(agent, obs, nat, anc_lp - float(np.log(1.2)), alp, bet, torch.ones(B, device=device), w_one, s_one, args_spo)
    l_over_pos, _ = geppo_v2_actor_loss(agent, obs, nat, anc_lp - 0.5, alp, bet, torch.ones(B, device=device), w_one, s_one, args_spo)
    assert l_over_pos.item() > l_opt_pos.item() + 0.1
    # A < 0: optimal ratio is 0.8 (logratio=log(0.8)~-0.223); pushing to logratio=-0.7 (r=0.50) must have HIGHER loss than r=0.8!
    l_opt_neg, _ = geppo_v2_actor_loss(agent, obs, nat, anc_lp - float(np.log(0.8)), alp, bet, -torch.ones(B, device=device), w_one, s_one, args_spo)
    l_over_neg, _ = geppo_v2_actor_loss(agent, obs, nat, anc_lp + 0.7, alp, bet, -torch.ones(B, device=device), w_one, s_one, args_spo)
    assert l_over_neg.item() > l_opt_neg.item() + 0.1
