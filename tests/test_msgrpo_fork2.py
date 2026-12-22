"""Unit tests for MS-GRPO Track 1 (WideStaticLogit) & Fork 2 (DeepKernelFWLKDAValue, DeepKernelKDALSTD)."""
from collections import deque

import gymnasium as gym
import numpy as np
import torch

from cleanrl.msgrpo.fast_ops import FastBatchSnapshotObsNorm, WideStaticHostMirror
from cleanrl.msgrpo.msgrpo_ctrl_wide_logit_v1 import (
    Args as LogitCtrlArgs,
    WideStaticLogitGRPOAgent,
)
from cleanrl.msgrpo.msgrpo_kda_lstd_v1 import DeepKernelKDALSTD
from cleanrl.msgrpo.msgrpo_kda_rloo_v1 import DeepKernelFWLKDAValue


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def test_wide_static_logit_host_mirror_parity():
    torch.manual_seed(0)
    device = torch.device("cuda")
    args = LogitCtrlArgs()
    agent = WideStaticLogitGRPOAgent(_DummyEnv(17, 6), args).to(device)
    agent.normalize_matrices()
    mirror = WideStaticHostMirror(agent.actor, num_envs=8, logit_injection=True, apply_soft_l2=False)
    x_np = np.random.default_rng(0).standard_normal((8, 17)).astype(np.float32)
    with torch.no_grad():
        gpu_out = agent.actor(torch.from_numpy(x_np).to(device)).cpu().numpy()
    cpu_out = mirror(x_np)
    np.testing.assert_allclose(cpu_out, gpu_out, rtol=1e-5, atol=1e-5)


def test_fwl_kda_rloo_zero_leakage_and_unbiased_mean():
    torch.manual_seed(1)
    T, N, obs_dim = 40, 8, 17
    model = DeepKernelFWLKDAValue(obs_dim=obs_dim, feat_dim=32, hidden_dim=32, ridge_lam=0.25)
    obs_norm = FastBatchSnapshotObsNorm(N, (obs_dim,), torch.device("cpu"))
    obs_norm.snapshot()

    raw_obs = torch.randn(T, N, obs_dim)
    age_norm = torch.linspace(0.0, 1.0, T)[:, None].expand(T, N)
    # Large O(500) time-varying mean + env-specific variation
    time_curve = torch.linspace(500.0, 50.0, T)[:, None]
    returns = time_curve + 15.0 * torch.randn(T, N)

    ring_buf = deque([
        {"raw_obs": torch.randn(T, N, obs_dim), "age_norm": age_norm, "returns": time_curve + 10.0 * torch.randn(T, N)}
    ])

    # 1. Exact env-0 independence (perturb env 0 returns by 1000x AND env 0 obs by 10x -> env 0 baseline weights unchanged!)
    base1, mu1, resid1, w1 = model.compute_loo_fwl_baseline(raw_obs, age_norm, returns, ring_buf, obs_norm, decay=0.6)
    returns_pert = returns.clone()
    returns_pert[:, 0] = returns_pert[:, 0] * 1000.0 + 1e5
    base2, mu2, resid2, w2 = model.compute_loo_fwl_baseline(raw_obs, age_norm, returns_pert, ring_buf, obs_norm, decay=0.6)

    torch.testing.assert_close(mu1[:, 0], mu2[:, 0], rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(w1[0], w2[0], rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(base1[:, 0], base2[:, 0], rtol=1e-5, atol=1e-4)

    # 2. Pure time-dependent returns (zero env variance) -> residual prediction must be identically 0!
    const_returns = time_curve.expand(T, N).clone()
    base_c, mu_c, resid_c, _ = model.compute_loo_fwl_baseline(
        raw_obs, age_norm, const_returns, deque(), obs_norm, decay=0.6
    )
    assert resid_c.abs().max().item() < 1e-4
    torch.testing.assert_close(base_c, const_returns, rtol=1e-5, atol=1e-4)

    # 3. Differentiable gradients flow cleanly into phi_theta
    base_g, _, _, _ = model.compute_loo_fwl_baseline(raw_obs, age_norm, returns, ring_buf, obs_norm, decay=0.6, y_scale=0.05)
    loss = ((returns * 0.05 - base_g) ** 2).mean()
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) == len(list(model.parameters()))
    assert all(np.isfinite(g) and g > 0.0 for g in grad_norms)


def test_kda_lstd_trace_parity_zero_dc_shrinkage_and_zero_leakage():
    torch.manual_seed(2)
    T, N, obs_dim, D = 32, 8, 11, 24
    gamma, lam = 0.99, 0.95
    model = DeepKernelKDALSTD(
        obs_dim=obs_dim, num_steps=T, gamma=gamma, gae_lambda=lam,
        feat_dim=D, hidden_dim=32, lstd_lambda=0.02, phi_ridge_lambda=0.1,
    )
    obs = torch.randn(T, N, obs_dim)
    tail_obs = torch.randn(N, obs_dim)
    terms = torch.zeros(T, N)
    truncs = torch.zeros(T, N)
    terms[10, 1] = 1.0
    truncs[18, 2] = 1.0
    truncs[5, 0] = 1.0
    trunc_slots = torch.tensor([5 * N + 0, 18 * N + 2], dtype=torch.long)
    trunc_obs = torch.randn(2, obs_dim)

    # 1. Zero-loop GPU bmm trace vs explicit step-by-step recurrence
    with torch.no_grad():
        Phi_n, _, Z_n, _, _, _ = model._build_phi_and_traces(obs, tail_obs, trunc_obs, trunc_slots, terms, truncs)
        Z_ref = torch.zeros_like(Z_n)
        for t in range(T):
            if t == 0:
                Z_ref[:, t] = Phi_n[:, t]
            else:
                nonterm = (1.0 - torch.maximum(terms[t - 1], truncs[t - 1])).unsqueeze(-1)
                Z_ref[:, t] = gamma * lam * nonterm * Z_ref[:, t - 1] + Phi_n[:, t]
        torch.testing.assert_close(Z_n, Z_ref, rtol=1e-5, atol=1e-5)

    # 2. Zero DC shrinkage: constant reward = 1.0, no terminations -> V(s) == 1/(1-gamma) == 100.0
    rewards_const = torch.ones(T, N)
    zeros = torch.zeros(T, N)
    empty_obs = torch.empty(0, obs_dim)
    empty_slots = torch.empty(0, dtype=torch.long)
    (vals, _, tail_v, w_loo, min_sv), _ = model.solve_loo_lstd(
        obs, tail_obs, empty_obs, empty_slots, rewards_const, zeros, zeros, deque(), decay=0.5, cur_rew_inv_std=1.0
    )
    assert vals.is_contiguous() and tail_v.is_contiguous()
    assert abs(vals.mean().item() - 100.0) < 0.5, f"DC shrinkage detected: mean V = {vals.mean().item()}"
    assert abs(tail_v.mean().item() - 100.0) < 0.5
    assert min_sv.item() > 1e-6

    # 3. Strict zero env-0 leakage: perturb env 0 rewards 500x -> w_loo[0] must be identical
    rewards = torch.randn(T, N)
    (_, _, _, w1, _), _ = model.solve_loo_lstd(
        obs, tail_obs, trunc_obs, trunc_slots, rewards, terms, truncs, deque(), decay=0.5, cur_rew_inv_std=1.0
    )
    rewards_pert = rewards.clone()
    rewards_pert[:, 0] = rewards_pert[:, 0] * 500.0 + 1e4
    (_, _, _, w2, _), _ = model.solve_loo_lstd(
        obs, tail_obs, trunc_obs, trunc_slots, rewards_pert, terms, truncs, deque(), decay=0.5, cur_rew_inv_std=1.0
    )
    torch.testing.assert_close(w1[0], w2[0], rtol=1e-4, atol=1e-4)

    # 4. Causal elliptical bonus u_b(s_{t+1}) + V_int + Option (ii) Cholesky phi_theta gradients
    ring_buf = deque([{
        "obs": obs.clone(),
        "tail_obs": tail_obs.clone(),
        "trunc_obs": trunc_obs.clone(),
        "trunc_slots": trunc_slots.clone(),
        "rewards": rewards.clone(),
        "terms": terms.clone(),
        "truncs": truncs.clone(),
        "gae_returns": torch.randn(T, N),
        "rew_inv_std": 1.0,
    }])
    _, (r_int, v_int_pack, u_mean, u_std) = model.solve_loo_lstd(
        obs, tail_obs, trunc_obs, trunc_slots, rewards, terms, truncs, ring_buf,
        decay=0.5, cur_rew_inv_std=1.0, epistemic_coef=0.05, epistemic_lambda=0.1,
    )
    assert r_int is not None and v_int_pack is not None
    assert r_int.is_contiguous() and v_int_pack[0].is_contiguous() and v_int_pack[2].is_contiguous()
    assert abs(r_int.mean().item()) < 1e-5
    assert abs(r_int.std(unbiased=False).item() - 0.05 * rewards.std(unbiased=False).item()) < 1e-4
    assert u_mean.item() > 0.0 and np.isfinite(u_std.item())

    # Option (ii) Cholesky loss gradients
    phi_loss = model.meta_loo_ridge_loss(obs, torch.randn(T, N), ring_buf, decay=0.5, cur_rew_inv_std=1.0)
    phi_loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) == len(list(model.parameters()))
    assert all(np.isfinite(g) and g > 0.0 for g in grad_norms)
