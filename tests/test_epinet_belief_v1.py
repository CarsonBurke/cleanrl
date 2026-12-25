"""Comprehensive GPU unit test suite for cleanrl/epinet_belief/epinet_belief_v1.py."""

from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl.epinet_belief.epinet_belief_v1 import (
    Args,
    BilinearEpinet,
    EpinetBeliefAgent,
    FrozenPriorMLP,
    ProjectedBoxClamp,
    SALEEncoder,
    SiTUGLUActorLayout,
    SiTUGLUHostPolicy,
    TrackingPooledObsNorm,
    TwinQCritic,
    _action_covariance_diagnostics,
    evaluate,
    lift_obs_np,
    save_checkpoint,
    train,
)
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import make_raw_continuous_env

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module", autouse=True)
def _init_runtime():
    configure_runtime()


def _device() -> torch.device:
    return torch.device("cuda")


# ---------------------------------------------------------------------------
# 1. ProjectedBoxClamp exact KKT forward/backward verification
# ---------------------------------------------------------------------------


def test_projected_box_clamp_exact_kkt():
    dev = _device()
    # Cover all 6 (region, grad_sign) cases + exact boundary points (-1.0, +1.0)
    u_vals = [1.5, 1.0, 1.5, 1.0, -1.5, -1.0, -1.5, -1.0, 0.25, -0.35]
    g_vals = [-2.0, -2.5, 2.0, 2.5, 3.0, 3.5, -3.0, -3.5, 4.0, -5.0]
    # Expected KKT backward:
    # push_hi (u>=1, g<0) -> 0; pull_hi (u>=1, g>0) -> g
    # push_lo (u<=-1, g>0) -> 0; pull_lo (u<=-1, g<0) -> g
    # interior -> g
    expected_g = [0.0, 0.0, 2.0, 2.5, 0.0, 0.0, -3.0, -3.5, 4.0, -5.0]

    u = torch.tensor(u_vals, device=dev, dtype=torch.float32, requires_grad=True)
    g_out = torch.tensor(g_vals, device=dev, dtype=torch.float32)

    y = ProjectedBoxClamp.apply(u)
    torch.testing.assert_close(y.detach(), u.detach().clamp(-1.0, 1.0), atol=0.0, rtol=0.0)

    y.backward(g_out)
    torch.testing.assert_close(
        u.grad,
        torch.tensor(expected_g, device=dev, dtype=torch.float32),
        atol=1e-7,
        rtol=0.0,
    )

    # Also verify torch.compile(fullgraph=True) compatibility
    compiled_fn = torch.compile(
        lambda x: ProjectedBoxClamp.apply(x),
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False},
    )
    u2 = torch.tensor(u_vals, device=dev, dtype=torch.float32, requires_grad=True)
    y2 = compiled_fn(u2)
    y2.backward(g_out)
    torch.testing.assert_close(y2.detach(), u2.detach().clamp(-1.0, 1.0), atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        u2.grad,
        torch.tensor(expected_g, device=dev, dtype=torch.float32),
        atol=1e-7,
        rtol=0.0,
    )


# ---------------------------------------------------------------------------
# 2. SiTU-GLU functional weight parity & W(z) = mu + U z autograd
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("output_bound", ["proj_box", "tanh"])
def test_situglu_functional_weight_parity(output_bound: str):
    dev = _device()
    torch.manual_seed(7)
    layout = SiTUGLUActorLayout(obs_dim=17, act_dim=6, hidden_dim=64)
    assert layout.branch_hidden == 43
    assert layout.total_params == 12_860

    k, n = 5, 16
    w_batch = torch.stack([layout.init_single(dev, readout_gain=0.35) for _ in range(k)], dim=0)
    x = torch.randn(n, 17, device=dev)

    # Compare forward_single vs forward_batched (broadcast & explicit 3D) vs forward_per_sample
    a_single = torch.stack([layout.forward_single(x, w_batch[i], output_bound) for i in range(k)], dim=0)
    a_batched_2d = layout.forward_batched(x, w_batch, output_bound)
    a_batched_3d = layout.forward_batched(x.unsqueeze(0).expand(k, -1, -1), w_batch, output_bound)
    a_per_sample = layout.forward_per_sample(
        x.unsqueeze(0).expand(k, -1, -1).reshape(k * n, 17),
        w_batch.unsqueeze(1).expand(k, n, -1).reshape(k * n, -1),
        output_bound,
    ).view(k, n, 6)

    # Under default TF32 matmuls, parity holds within 1e-3
    assert (a_single - a_batched_2d).abs().max().item() < 1e-3
    # Under exact FP32 matmuls, algebraic parity holds to < 1e-5
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        a_single = torch.stack([layout.forward_single(x, w_batch[i], output_bound) for i in range(k)], dim=0)
        a_batched_2d = layout.forward_batched(x, w_batch, output_bound)
        a_batched_3d = layout.forward_batched(x.unsqueeze(0).expand(k, -1, -1), w_batch, output_bound)
        a_per_sample = layout.forward_per_sample(
            x.unsqueeze(0).expand(k, -1, -1).reshape(k * n, 17),
            w_batch.unsqueeze(1).expand(k, n, -1).reshape(k * n, -1),
            output_bound,
        ).view(k, n, 6)
        assert (a_single - a_batched_2d).abs().max().item() < 1e-5
        assert (a_single - a_batched_3d).abs().max().item() < 1e-5
        assert (a_single - a_per_sample).abs().max().item() < 1e-5

        # NumPy host mirror parity (both forward_single and forward_per_env)
        host = SiTUGLUHostPolicy(
            layout, num_envs=k, mode="e2", output_bound=output_bound, w_modes_src=w_batch, num_modes=k
        )
        host.refresh()
        x_np = x.cpu().numpy()
        host_single = host.forward_single(x_np, w_batch[0].cpu().numpy())
        assert np.max(np.abs(host_single - a_single[0].cpu().numpy())) < 1e-5

        # Per-env parity with distinct weights per row
        x_k = x[:k]
        w_env_np = w_batch.cpu().numpy()
        host_per_env = host.forward_per_env(x_k.cpu().numpy(), w_env_np)
        gpu_per_env = layout.forward_per_sample(x_k, w_batch, output_bound).cpu().numpy()
        assert np.max(np.abs(host_per_env - gpu_per_env)) < 1e-5

        # Verify W(z) = mu + U z parity of forward_antithetic_lowrank vs forward_per_sample
        # AND exact autograd gradients into (mu, U) via directional FD in the strictly interior region.
        d_z = 8
        mu = torch.nn.Parameter(layout.init_single(dev, readout_gain=0.05))
        U = torch.nn.Parameter(torch.randn(layout.total_params, d_z, device=dev) * 0.01)
        z = torch.randn(n, d_z, device=dev)
        target = torch.randn(n, 6, device=dev) * 0.2

        with torch.no_grad():
            a0_lr, apair_lr = layout.forward_antithetic_lowrank(x, mu, U, z, output_bound)
            a0_ref = layout.forward_single(x, mu, output_bound)
            dw = z @ U.T
            w_pair = torch.cat([mu.unsqueeze(0) + dw, mu.unsqueeze(0) - dw], dim=0)
            apair_ref = layout.forward_per_sample(torch.cat([x, x], dim=0), w_pair, output_bound)
            assert (a0_lr - a0_ref).abs().max().item() < 1e-5
            assert (apair_lr - apair_ref).abs().max().item() < 1e-5
            assert apair_ref.abs().max().item() < 0.95  # strictly interior (no boundary KKT kink)

        def loss_of(mu_t, u_t):
            _, a_pair = layout.forward_antithetic_lowrank(x, mu_t, u_t, z, output_bound)
            return 0.5 * (a_pair[:n] - target).square().mean()

        loss = loss_of(mu, U)
        loss.backward()
        assert mu.grad is not None and torch.isfinite(mu.grad).all() and mu.grad.norm().item() > 0.0
        assert U.grad is not None and torch.isfinite(U.grad).all() and U.grad.norm().item() > 0.0

        # Also check gradients of forward_antithetic_lowrank match forward_per_sample exactly
        mu_ref = torch.nn.Parameter(mu.detach().clone())
        u_ref = torch.nn.Parameter(U.detach().clone())
        w_ref = mu_ref.unsqueeze(0) + z @ u_ref.T
        (0.5 * (layout.forward_per_sample(x, w_ref, output_bound) - target).square().mean()).backward()
        assert (mu.grad - mu_ref.grad).abs().max().item() < 1e-5
        assert (U.grad - u_ref.grad).abs().max().item() < 1e-5

        # Directional finite-difference check in FP32
        d_mu = torch.randn_like(mu)
        d_mu = d_mu / d_mu.norm()
        d_u = torch.randn_like(U)
        d_u = d_u / d_u.norm()
        eps = 1e-3
        with torch.no_grad():
            fd_mu = (loss_of(mu + eps * d_mu, U) - loss_of(mu - eps * d_mu, U)).item() / (2.0 * eps)
            fd_u = (loss_of(mu, U + eps * d_u) - loss_of(mu, U - eps * d_u)).item() / (2.0 * eps)
        ad_mu = (mu.grad * d_mu).sum().item()
        ad_u = (U.grad * d_u).sum().item()
        assert abs(fd_mu - ad_mu) < 1e-3 * (1.0 + abs(ad_mu))
        assert abs(fd_u - ad_u) < 1e-3 * (1.0 + abs(ad_u))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# 3. Epinet isolation, FrozenPriorMLP norm calibration, cap <= 1.5, OOD contrast
# ---------------------------------------------------------------------------


def test_epinet_isolation_and_ood_contrast():
    dev = _device()
    torch.manual_seed(11)
    obs_dim, act_dim, feat_dim, d_z = 8, 4, 64, 16

    prior = FrozenPriorMLP(obs_dim, act_dim, d_z=d_z).to(dev)
    assert all(not p.requires_grad for p in prior.parameters())

    # Fresh probe calibration check: E[||p_prior||_2] ~= 1.0
    with torch.no_grad():
        s_p = torch.randn(4096, obs_dim, device=dev)
        a_p = torch.rand(4096, act_dim, device=dev) * 2.0 - 1.0
        mean_norm = prior(s_p, a_p).norm(dim=-1).mean().item()
    assert 0.95 <= mean_norm <= 1.05, f"expected E[||p_prior||_2] ~ 1.0, got {mean_norm:.4f}"

    # Verify p_prior still passes action gradients d(p_prior)/da for actor backprop
    a_req = (torch.rand(32, act_dim, device=dev) * 2.0 - 1.0).requires_grad_(True)
    prior(torch.randn(32, obs_dim, device=dev), a_req).square().sum().backward()
    assert a_req.grad is not None and a_req.grad.norm().item() > 0.0

    # Strict gradient isolation between Critic/Encoder and Epinet
    enc = SALEEncoder(obs_dim, act_dim, zs_dim=32, hdim=feat_dim).to(dev)
    critic = TwinQCritic(obs_dim, act_dim, zs_dim=32, hdim=feat_dim).to(dev)
    epi = BilinearEpinet(obs_dim, act_dim, feat_dim, d_z=d_z, hidden=128).to(dev)
    epi_targ = BilinearEpinet(obs_dim, act_dim, feat_dim, d_z=d_z, hidden=128, shared_prior=epi.prior).to(dev)
    epi_targ.f_learn.load_state_dict(epi.f_learn.state_dict())
    epi_targ.requires_grad_(False)

    s = torch.randn(64, obs_dim, device=dev)
    a = torch.rand(64, act_dim, device=dev) * 2.0 - 1.0
    zs = enc.zs(s)
    zsa = enc.zsa(zs, a)
    q, phi = critic.forward_with_feat(s, a, zsa, zs)

    # (a) epinet_loss -> zero grad on critic & encoder
    g_pred = epi(s, a, phi)
    epi_loss = F.mse_loss(g_pred, torch.zeros_like(g_pred))
    epi_loss.backward()
    assert all(p.grad is None for p in critic.parameters())
    assert all(p.grad is None for p in enc.parameters())
    assert any(p.grad is not None and p.grad.norm().item() > 0.0 for p in epi.f_learn.parameters())
    assert all(p.grad is None for p in epi.prior.parameters())

    # (b) critic_loss -> zero grad on epinet
    epi.zero_grad(set_to_none=True)
    critic.zero_grad(set_to_none=True)
    q2, _ = critic.forward_with_feat(s, a, zsa.detach(), zs.detach())
    F.mse_loss(q2, torch.ones_like(q2)).backward()
    assert all(p.grad is None for p in epi.parameters())
    assert any(p.grad is not None and p.grad.norm().item() > 0.0 for p in critic.parameters())

    # (c) 1D-manifold episodic synthetic dataset (horizon=5): 300 steps -> g_ood / g_id > 2.5x and cap <= 1.5
    n_traj, horizon = 256, 5
    n_data = n_traj * horizon
    w_s = torch.randn(1, obs_dim, device=dev)
    w_a = torch.randn(1, act_dim, device=dev)
    w_phi = torch.randn(obs_dim, feat_dim, device=dev) * 0.3
    u0 = torch.randn(n_traj, 1, device=dev) * 0.8
    s_list, a_list, sn_list, an_list, nd_list = [], [], [], [], []
    u_cur = u0
    for t in range(horizon):
        s_t = u_cur @ w_s + 0.02 * torch.randn(n_traj, obs_dim, device=dev)
        a_t = torch.tanh(u_cur @ w_a)
        u_nxt = u_cur + 0.25
        sn_t = u_nxt @ w_s + 0.02 * torch.randn(n_traj, obs_dim, device=dev)
        an_t = torch.tanh(u_nxt @ w_a)
        nd_t = torch.zeros(n_traj, 1, device=dev) if t == horizon - 1 else torch.ones(n_traj, 1, device=dev)
        s_list.append(s_t)
        a_list.append(a_t)
        sn_list.append(sn_t)
        an_list.append(an_t)
        nd_list.append(nd_t)
        u_cur = u_nxt
    s_id = torch.cat(s_list, dim=0)
    a_id = torch.cat(a_list, dim=0)
    s_next_id = torch.cat(sn_list, dim=0)
    a_next_id = torch.cat(an_list, dim=0)
    not_done_id = torch.cat(nd_list, dim=0)
    phi_id_fixed = torch.tanh(s_id @ w_phi)
    phi_next_fixed = torch.tanh(s_next_id @ w_phi)
    xi_buf = torch.randn(n_data, d_z, device=dev)
    sigma_coord = 0.15 / math.sqrt(d_z)
    gamma = 0.99
    cap = 1.5

    # Verify cap enforces <= 1.5 even on artificially huge g_next
    huge_g = torch.randn(64, d_z, device=dev) * 10.0
    capped_huge = huge_g * (cap / huge_g.norm(dim=-1, keepdim=True).clamp_min(cap))
    assert capped_huge.norm(dim=-1).max().item() <= cap + 1e-5

    opt_epi = torch.optim.AdamW(epi.f_learn.parameters(), lr=3e-3, weight_decay=1e-4)
    max_targ_norm = 0.0
    for step in range(300):
        idx = torch.randint(0, n_data, (256,), device=dev)
        with torch.no_grad():
            g_nxt = epi_targ(s_next_id[idx], a_next_id[idx], phi_next_fixed[idx])
            g_nxt_cap = g_nxt * (cap / g_nxt.norm(dim=-1, keepdim=True).clamp_min(cap))
            max_targ_norm = max(max_targ_norm, g_nxt_cap.norm(dim=-1).max().item())
            y_g = gamma * not_done_id[idx] * g_nxt_cap + sigma_coord * xi_buf[idx]
        opt_epi.zero_grad(set_to_none=True)
        loss = F.mse_loss(epi(s_id[idx], a_id[idx], phi_id_fixed[idx]), y_g)
        loss.backward()
        opt_epi.step()
        if (step + 1) % 15 == 0:
            epi_targ.f_learn.load_state_dict(epi.f_learn.state_dict())

    assert max_targ_norm <= cap + 1e-5
    with torch.no_grad():
        g_id_norm = epi(s_id[:256], a_id[:256], phi_id_fixed[:256]).norm(dim=-1).mean().item()
        a_ood = torch.rand(256, act_dim, device=dev) * 2.0 - 1.0
        g_ood_norm = epi(s_id[:256], a_ood, phi_id_fixed[:256]).norm(dim=-1).mean().item()
    ratio = g_ood_norm / max(g_id_norm, 1e-8)
    print(f"[Test3 Epinet] g_id={g_id_norm:.4f} g_ood={g_ood_norm:.4f} ratio={ratio:.2f}x max_cap={max_targ_norm:.3f}")
    assert ratio > 2.5, f"expected g_ood/g_id > 2.5x, got {ratio:.2f}x"


# ---------------------------------------------------------------------------
# 4. E1 emergent non-diagonal 6x6 action covariance on rotated quadratic critic
# ---------------------------------------------------------------------------


def test_e1_emergent_covariance_non_diagonal():
    dev = _device()
    torch.manual_seed(42)
    obs_dim, act_dim, d_z = 17, 6, 16

    # Rotated 6x6 positive-definite Hessian with strong off-diagonal structure
    eigvals = torch.tensor([24.0, 14.0, 7.0, 3.0, 1.5, 0.8], device=dev)
    q_orth, _ = torch.linalg.qr(torch.randn(act_dim, act_dim, device=dev))
    H = q_orth @ torch.diag(eigvals) @ q_orth.T
    H = 0.5 * (H + H.T)
    w_ctx, _ = torch.linalg.qr(torch.randn(obs_dim, act_dim, device=dev), mode="reduced")

    def a_star(s):
        return 0.5 * torch.tanh(0.8 * (s @ w_ctx))

    def q_quad(s, a):
        diff = a - a_star(s)
        return 10.0 - 0.5 * torch.einsum("bi,ij,bj->b", diff, H, diff)

    # Fit BilinearEpinet on interior buffer so g(s, a) provides authentic state-action epistemic drive
    n_buf = 2048
    s_buf = torch.randn(n_buf, obs_dim, device=dev)
    a_buf = (a_star(s_buf) + 0.35 * torch.randn(n_buf, act_dim, device=dev)).clamp(-1.0, 1.0)
    phi_zero = torch.zeros(n_buf, 16, device=dev)
    epi = BilinearEpinet(obs_dim, act_dim, feat_dim=16, d_z=d_z, hidden=128).to(dev)
    opt_e = torch.optim.AdamW(epi.f_learn.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(300):
        idx = torch.randint(0, n_buf, (256,), device=dev)
        opt_e.zero_grad(set_to_none=True)
        F.mse_loss(epi(s_buf[idx], a_buf[idx], phi_zero[idx]), torch.zeros(256, d_z, device=dev)).backward()
        opt_e.step()
    epi.requires_grad_(False)

    # E1 actor with SiTU-GLU + ProjectedBoxClamp, ZERO ent_coef
    layout = SiTUGLUActorLayout(obs_dim, act_dim, hidden_dim=64)
    mu = torch.nn.Parameter(layout.init_single(dev, readout_gain=0.05))
    U = torch.nn.Parameter(torch.randn(layout.total_params, d_z, device=dev) * (0.03 / math.sqrt(d_z)))
    opt_a = torch.optim.Adam([mu, U], lr=2e-3)

    alpha = 4.0
    beta_lcb = 0.10
    lambda_u_rel = 1e-2
    last_loss = float("nan")
    for _ in range(500):
        idx = torch.randint(0, n_buf, (256,), device=dev)
        x = s_buf[idx]
        phi_b = torch.zeros(256, 16, device=dev)

        a0 = layout.forward_single(x, mu, "proj_box")
        g0 = epi(x, a0, phi_b)
        j0 = (q_quad(x, a0) - beta_lcb * alpha * g0.square().sum(dim=-1).clamp_min(1e-12).sqrt()).mean()

        z = torch.randn(256, d_z, device=dev)
        dw = z @ U.T
        w_pair = torch.cat([mu.unsqueeze(0) + dw, mu.unsqueeze(0) - dw], dim=0)
        x_pair = torch.cat([x, x], dim=0)
        z_pair = torch.cat([z, -z], dim=0)
        phi_pair = torch.zeros(512, 16, device=dev)
        a_pair = layout.forward_per_sample(x_pair, w_pair, "proj_box")
        g_pair = epi(x_pair, a_pair, phi_pair)
        jz = (q_quad(x_pair, a_pair) + alpha * (g_pair * z_pair).sum(dim=-1)).mean()

        prior_pen = 0.5 * (lambda_u_rel * alpha) * U.square().sum()
        loss = -(0.5 * j0 + 0.5 * jz) + prior_pen
        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        opt_a.step()
        last_loss = loss.item()

    assert math.isfinite(last_loss)
    with torch.no_grad():
        s_eval = torch.randn(128, obs_dim, device=dev)
        z_eval = torch.randn(128, d_z, device=dev)
        w_eval = mu.unsqueeze(0) + z_eval @ U.T
        a_samples = layout.forward_batched(s_eval, w_eval, "proj_box")
        diag = _action_covariance_diagnostics(a_samples)
        u_norm = U.norm().item()
        off_corr = diag["belief/offdiag_corr_mean"].item()
        act_std = diag["belief/act_std"].item()

    print(f"[Test4 E1 Cov] ||U||={u_norm:.3f} act_std={act_std:.4f} offdiag_corr={off_corr:.3f} loss={last_loss:.3f}")
    assert off_corr > 0.15, f"expected offdiag_corr_mean > 0.15, got {off_corr:.4f}"
    assert 0.05 < u_norm < 50.0, f"expected bounded ||U||, got {u_norm:.3f}"
    assert act_std > 0.02


# ---------------------------------------------------------------------------
# 5. E2 in-support Q_LCB non-local mode jump & decoy safety
# ---------------------------------------------------------------------------


def test_e2_insupport_mode_jump_and_lcb_safety():
    dev = _device()
    torch.manual_seed(99)
    obs_dim, act_dim, k_modes = 8, 4, 4
    layout = SiTUGLUActorLayout(obs_dim, act_dim, hidden_dim=64)
    s_eval = torch.randn(128, obs_dim, device=dev)
    s_eval = s_eval / s_eval.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    a_trap = torch.full((1, act_dim), -0.7, device=dev)
    a_glob = torch.full((1, act_dim), +0.7, device=dev)

    def make_modes(w0_bias: float, exp_bias: float) -> torch.nn.Parameter:
        ws = [layout.init_single(dev, readout_gain=0.005) for _ in range(k_modes)]
        ws[0][layout.sl_b3] = w0_bias
        for i in range(1, k_modes):
            ws[i][layout.sl_b3] = exp_bias
        return torch.nn.Parameter(torch.stack(ws, dim=0))

    # --- Part A: explorer sits in strictly higher-Q_LCB (+20) basin across a -10 valley ---
    def q_lcb_bimodal(a: torch.Tensor) -> torch.Tensor:
        d_trap = (a - a_trap).square().sum(dim=-1)
        d_glob = (a - a_glob).square().sum(dim=-1)
        q_trap = -10.0 + 20.0 * torch.exp(-2.0 * d_trap)
        q_glob = -10.0 + 30.0 * torch.exp(-2.0 * d_glob)
        return torch.maximum(q_trap, q_glob)

    W_jump = make_modes(w0_bias=-0.7, exp_bias=+0.7)
    opt_jump = torch.optim.Adam([W_jump], lr=3e-3)
    first_jump_frac = None
    for step in range(250):
        a_all = layout.forward_batched(s_eval, W_jump, "proj_box")  # (K, B, A)
        q_lcb = q_lcb_bimodal(a_all.reshape(-1, act_dim)).view(k_modes, -1)
        q_lcb_det = q_lcb.detach()
        q_best, best_k = q_lcb_det.max(dim=0)
        adv_jump = (q_best - q_lcb_det[0]).clamp_min(0.0)
        jump_frac = (adv_jump > 0.0).float().mean().item()
        if first_jump_frac is None:
            first_jump_frac = jump_frac
        a_best = a_all.detach()[best_k, torch.arange(s_eval.shape[0], device=dev)]
        distill = 5.0 * (adv_jump * (a_all[0] - a_best).square().mean(dim=-1)).mean()
        loss_0 = -q_lcb[0].mean() + distill
        opt_jump.zero_grad(set_to_none=True)
        loss_0.backward()
        # Keep explorer rows pinned to isolate W_0 jump dynamics cleanly
        W_jump.grad[1:].zero_()
        opt_jump.step()

    with torch.no_grad():
        a0_final = layout.forward_single(s_eval, W_jump[0], "proj_box")
        q0_final = q_lcb_bimodal(a0_final).mean().item()
    print(f"[Test5 E2 Jump] initial_jump_frac={first_jump_frac:.3f} final_Q_LCB(W0)={q0_final:.2f}")
    assert first_jump_frac > 0.5
    assert q0_final > 18.0, f"expected W_0 to jump to +20 basin, got Q_LCB={q0_final:.2f}"

    # --- Part B: decoy explorer has lower Q_LCB (high uncertainty penalty) -> must ignore ---
    def q_lcb_decoy(a: torch.Tensor) -> torch.Tensor:
        d_trap = (a - a_trap).square().sum(dim=-1)
        q_trap = -10.0 + 20.0 * torch.exp(-2.0 * d_trap)
        # Decoy peak at +0.7 has high Q (+15) but huge epistemic uncertainty penalty (-12) -> Q_LCB = +3 < +10!
        d_dec = (a - a_glob).square().sum(dim=-1)
        q_dec_lcb = -10.0 + 13.0 * torch.exp(-2.0 * d_dec)
        return torch.maximum(q_trap, q_dec_lcb)

    W_decoy = make_modes(w0_bias=-0.7, exp_bias=+0.7)
    opt_decoy = torch.optim.Adam([W_decoy], lr=3e-3)
    max_decoy_jump = 0.0
    for _ in range(100):
        a_all = layout.forward_batched(s_eval, W_decoy, "proj_box")
        q_lcb = q_lcb_decoy(a_all.reshape(-1, act_dim)).view(k_modes, -1)
        q_lcb_det = q_lcb.detach()
        q_best, best_k = q_lcb_det.max(dim=0)
        adv_jump = (q_best - q_lcb_det[0]).clamp_min(0.0)
        max_decoy_jump = max(max_decoy_jump, (adv_jump > 0.0).float().mean().item())
        a_best = a_all.detach()[best_k, torch.arange(s_eval.shape[0], device=dev)]
        distill = 5.0 * (adv_jump * (a_all[0] - a_best).square().mean(dim=-1)).mean()
        loss_0 = -q_lcb[0].mean() + distill
        opt_decoy.zero_grad(set_to_none=True)
        loss_0.backward()
        W_decoy.grad[1:].zero_()
        opt_decoy.step()

    with torch.no_grad():
        q0_decoy = q_lcb_decoy(layout.forward_single(s_eval, W_decoy[0], "proj_box")).mean().item()
    print(f"[Test5 E2 Decoy] max_jump_frac={max_decoy_jump:.3f} final_Q_LCB(W0)={q0_decoy:.2f}")
    assert max_decoy_jump == 0.0
    assert q0_decoy >= 9.5


# ---------------------------------------------------------------------------
# 6. CUDA-graphed short runs for all 3 modes + perdim_fourier + LAP + eval + ckpt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,obs_lift",
    [
        ("bp_ctrl", "none"),
        ("e1", "none"),
        ("e2", "none"),
        ("e1", "perdim_fourier"),
    ],
)
def test_cuda_graph_and_short_runs_all_modes(tmp_path: Path, mode: str, obs_lift: str):
    run_dir = tmp_path / f"run_{mode}_{obs_lift}"
    # 4 envs x 1000 warmup = 4000 steps; add 5 rollouts of 4x32=128 -> 4640 steps total
    # Rollout 1 collects 128 >= learning_starts=64, so rollouts 1..5 all run 32 updates each (160 total!)
    args = Args(
        exp_name=f"test_{mode}_{obs_lift}",
        seed=1,
        env_id="HalfCheetah-v4",
        total_timesteps=4000 + 5 * 128,
        num_envs=4,
        num_steps=32,
        env_threads=1,
        stagger_phases=True,
        run_dir=str(run_dir),
        mode=mode,
        obs_lift=obs_lift,
        output_bound="proj_box",
        buffer_size=4096,
        batch_size=64,
        learning_starts=64,
        critic_updates_per_rollout=32,
        policy_freq=2,
        target_update_rate=64,
        graph_block_size=8,
        use_cuda_graphs=True,
        compile=False,
        eval_freq=4640,
        eval_eps=2,
        log_interval_rollouts=1,
        diag_interval_rollouts=5,
        save_model=True,
        checkpoint_interval=0,
    )

    res = train(args)
    assert res["training_steps"] == 5 * 32
    assert res["replay_size"] == 5 * 128
    assert len(res["eval_returns"]) >= 1
    eval_step, eval_ret, eval_len = res["eval_returns"][-1]
    assert math.isfinite(eval_ret) and eval_len == 1000.0

    # Verify all logged metrics & emergence diagnostics are finite
    assert res["last_logged"]
    assert res["last_diag"]
    for k, v in res["last_diag"].items():
        if k != "critic/prefit_ev":
            assert math.isfinite(v), f"nonfinite diagnostic {k}: {v}"
    assert "epinet/ood_id_ratio" in res["last_diag"]
    assert "belief/sat99_frac" in res["last_diag"]
    if mode == "e1":
        assert "belief/u_norm" in res["last_diag"]
    if mode == "e2":
        assert "belief/mode_spread" in res["last_diag"]
        assert "belief/jump_frac" in res["last_diag"]

    # Verify obs_norm has clip=None and evaluate() does not mutate obs_norm.counts
    agent: EpinetBeliefAgent = res["agent"]
    obs_norm: TrackingPooledObsNorm = res["obs_norm"]
    host_policy: SiTUGLUHostPolicy = res["host_policy"]
    assert obs_norm.clip is None
    counts_before = obs_norm.counts.copy()
    ev_envs = [make_raw_continuous_env("HalfCheetah-v4", i, False, "")() for i in range(2)]
    try:
        r2, l2 = evaluate(
            host_policy,
            obs_norm,
            ev_envs,
            obs_lift,
            np.zeros(6, dtype=np.float32),
            np.ones(6, dtype=np.float32),
            eval_seed=1001,
        )
    finally:
        for e in ev_envs:
            e.close()
    assert np.array_equal(obs_norm.counts, counts_before)
    assert abs(r2 - eval_ret) < 1e-4 and l2 == 1000.0

    # Verify active LAP: when replay transitions have td > 1, priority_floor_fraction < 1.0
    # Inject a small high-reward batch (r = +5.0 -> td > 1.0) and run one update block
    dev = _device()
    s_hi = agent.replay.storage[:64, :17].clone()
    a_hi = agent.replay.storage[:64, 17:23].clone()
    sn_hi = agent.replay.storage[:64, 23:40].clone()
    r_hi = torch.full((64,), 15.0, device=dev)
    t_hi = torch.zeros(64, device=dev)
    agent.replay.add_batch(s_hi, a_hi, sn_hi, r_hi, t_hi)
    agent.run_updates(8)
    host_policy.refresh()
    torch.cuda.synchronize()
    floor_frac = agent.metrics[4].item()
    abs_td = agent.metrics[3].item()
    assert abs_td > 1.0 and floor_frac < 1.0, f"LAP stuck on floor! td={abs_td:.3f} floor={floor_frac:.3f}"

    # Verify checkpoint save/load exact deterministic action round-trip
    ckpt_path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, res["global_step"], 5), "roundtrip")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fresh_agent = EpinetBeliefAgent(17, 6, args, dev)
    fresh_norm = TrackingPooledObsNorm(4, (17,), clip=None)
    fresh_agent.load_checkpoint_state(ckpt, fresh_norm)
    fresh_host = fresh_agent.make_host_policy(4)
    fresh_host.refresh()

    probe_raw = np.random.default_rng(123).standard_normal((16, 17)).astype(np.float32)
    obs_a = lift_obs_np(obs_norm.freeze_normalize(probe_raw), probe_raw, obs_lift)
    obs_b = lift_obs_np(fresh_norm.freeze_normalize(probe_raw), probe_raw, obs_lift)
    act_a = host_policy.forward_single(obs_a)
    act_b = fresh_host.forward_single(obs_b)
    assert np.max(np.abs(act_a - act_b)) < 1e-6


# ---------------------------------------------------------------------------
# 7. Production SPS & VRAM timing benchmark (16 envs x 128 steps, 512 upd, block 16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["bp_ctrl", "e1", "e2"])
def test_production_sps_and_vram_benchmark(mode: str):
    dev = _device()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    args = Args(
        exp_name=f"bench_{mode}",
        seed=1,
        env_id="HalfCheetah-v4",
        num_envs=16,
        num_steps=128,
        env_threads=2,
        mode=mode,
        buffer_size=1_000_000,
        batch_size=256,
        critic_updates_per_rollout=512,
        policy_freq=2,
        target_update_rate=256,
        graph_block_size=16,
        use_cuda_graphs=True,
        compile=True,
    )

    envs = make_mujoco_vector_env(args.env_id, args.num_envs, backend="native", num_threads=args.env_threads)
    rollout_step = make_rollout_step(envs)
    rng = np.random.default_rng(1)
    obs_norm = TrackingPooledObsNorm(args.num_envs, (17,), clip=None)
    t_build = time.perf_counter()
    agent = EpinetBeliefAgent(17, 6, args, dev)
    build_s = time.perf_counter() - t_build
    host = agent.make_host_policy(args.num_envs)
    host.refresh()
    host.init_episodes(rng)
    transfer = RolloutTransfer(
        args.num_steps,
        args.num_envs,
        (17,),
        dev,
        store_transition_observations=True,
        non_blocking=True,
        fields={"observations": (17,), "actions": (6,)},
    )

    try:
        raw_obs, _ = envs.reset(seed=1)
        next_obs_norm = obs_norm.normalize(raw_obs)
        raw_obs_curr = obs_norm.raw.copy()

        # Pre-fill 2,048 transitions + run 1 warm iteration so caches/allocators settle
        for it in range(4):
            timer = PhaseTimer()
            t0 = time.perf_counter()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    act = host.act_rollout(next_obs_norm, rng, args.exploration_noise)
                with timer.span("env", use_cuda=False):
                    raw_nxt, rew, terms, truncs, infos = rollout_step(act)
                with timer.span("rollout", use_cuda=False):
                    next_obs_norm, _ = obs_norm.normalize_step(raw_nxt, terms, truncs, infos)
                    transfer.push(
                        step,
                        rew,
                        terms,
                        truncs,
                        transition_observations=obs_norm.raw_transition,
                        observations=raw_obs_curr,
                        actions=act,
                    )
                    raw_obs_curr[...] = obs_norm.raw
            with timer.span("update"):
                batch = transfer.upload()
                agent.sync_obs_stats(obs_norm)
                agent.replay.add_batch(
                    batch.fields["observations"].reshape(-1, 17),
                    batch.fields["actions"].reshape(-1, 6),
                    batch.transition_observations.reshape(-1, 17),
                    batch.rewards.reshape(-1),
                    batch.terminations.reshape(-1),
                )
                agent.run_updates(args.critic_updates_per_rollout)
                host.refresh()
            stats = timer.summary()
            wall_s = time.perf_counter() - t0
            if it == 3:
                sps = (args.num_envs * args.num_steps) / wall_s
                alloc_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
                rsv_mb = torch.cuda.max_memory_reserved(dev) / (1024**2)
                print(
                    f"[Bench {mode:7s}] build={build_s:.1f}s | wall={wall_s*1000:.1f}ms SPS={sps:,.0f} | "
                    f"env={stats['env']['total_s']*1000:.1f}ms rollout={stats['rollout']['total_s']*1000:.1f}ms "
                    f"update={stats['update']['total_s']*1000:.1f}ms | VRAM alloc={alloc_mb:.0f}MB rsv={rsv_mb:.0f}MB"
                )
                assert sps > 2_000, f"unexpectedly slow SPS for {mode}: {sps:.0f}"
    finally:
        transfer.close()
        envs.close()
