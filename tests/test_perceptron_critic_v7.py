"""Comprehensive GPU unit tests for Perceptron Critic v7."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v7 import (
    ActionSpaceFisherOperatorV7,
    Args,
    HindsightTrustV7,
    PerceptronActorTrainerV7,
    PerceptronActorV7,
    RecencyLAPBufferV7,
    SALEEncoderV7,
    TrackingPooledObsNorm,
    TrajectoryWeightRolloutEngineV7,
    TwinQCriticV7,
    TwinQSALECriticTrainerV7,
    compute_paired_phase_offsets,
    exact_fp32_matmul,
    exact_gaussian_kl_fp64,
    load_checkpoint,
    run_training,
)
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import PooledRewardNorm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Perceptron Critic v7 tests")


@pytest.fixture(scope="module", autouse=True)
def _runtime_init():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)


def _make_actor(
    device: torch.device,
    *,
    state_dim: int = 17,
    action_dim: int = 6,
    hidden_dim: int = 64,
    sh: float = 0.10,
    so: float = 0.75,
    seed: int = 1,
) -> PerceptronActorV7:
    torch.manual_seed(seed)
    return PerceptronActorV7(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        init_sigma_hidden=sh,
        init_sigma_out=so,
    ).to(device)


def _set_nontrivial_weights(
    actor: PerceptronActorV7,
    *,
    w1_norm: float | None = None,
    w2_norm: float | None = None,
    w3_norm: float | None = None,
    w3_gain: float = 0.8,
    bias_scale: float = 0.05,
    theta_val: float = 0.0,
    seed: int = 7,
) -> None:
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(seed)
        h, s, a = actor.hidden_dim, actor.state_dim, actor.action_dim
        w1 = torch.empty((h, s), dtype=torch.float32)
        w2 = torch.empty((h, h), dtype=torch.float32)
        w3 = torch.empty((a, h), dtype=torch.float32)
        nn.init.orthogonal_(w1, gain=math.sqrt(2.0), generator=gen)
        nn.init.orthogonal_(w2, gain=math.sqrt(2.0), generator=gen)
        nn.init.orthogonal_(w3, gain=w3_gain, generator=gen)
        if w1_norm is not None:
            w1.mul_(w1_norm / float(w1.norm()))
        if w2_norm is not None:
            w2.mul_(w2_norm / float(w2.norm()))
        if w3_norm is not None:
            w3.mul_(w3_norm / float(w3.norm()))
        b1 = torch.randn((h,), generator=gen) * bias_scale
        b2 = torch.randn((h,), generator=gen) * bias_scale
        b3 = torch.randn((a,), generator=gen) * bias_scale
        mu = actor.pack_mu(w1, b1, w2, b2, w3, b3).to(actor.mu.device)
        actor.mu.copy_(mu)
        actor.theta.fill_(float(theta_val))


def _make_dummy_trainer(
    actor: PerceptronActorV7,
    device: torch.device,
    *,
    credit_mode: str = "pc_mean",
    sigma_credit: str = "pc_noisy",
    actor_grad_pairs: int = 4,
    stein_pairs: int = 6,
    compile_fvp: bool = False,
) -> tuple[PerceptronActorTrainerV7, TwinQSALECriticTrainerV7]:
    args = Args(
        num_envs=4,
        num_steps=32,
        critic_updates_per_rollout=16,
        num_rounds=2,
        critic_graph_block_size=8,
        critic_batch_size=32,
        credit_mode=credit_mode,
        sigma_credit=sigma_credit,
        actor_grad_pairs=actor_grad_pairs,
        stein_pairs=stein_pairs,
        compile=compile_fvp,
        staggered_starts=False,
    )
    args.batch_size = args.num_envs * args.num_steps
    enc = SALEEncoderV7(actor.state_dim, actor.action_dim, args.zs_dim, args.hidden_dim).to(device)
    crit = TwinQCriticV7(actor.state_dim, actor.action_dim, args.zs_dim, args.hidden_dim).to(device)
    buf = RecencyLAPBufferV7(2, args.num_steps, args.num_envs, 0.5, actor.state_dim, actor.action_dim, device)
    ct = TwinQSALECriticTrainerV7(actor, enc, crit, buf, args, device)
    at = PerceptronActorTrainerV7(actor, ct, args, device)
    return at, ct


def test_weight_rollout_marginal_parity():
    """1. CPU weight rollout covariance matches forward_local_reparam and linearized Sigma(x) within [0.95, 1.05]."""
    device = torch.device("cuda")
    actor = _make_actor(device, sh=0.10, so=0.75, seed=11)
    _set_nontrivial_weights(actor, w3_gain=0.8, bias_scale=0.05, seed=12)

    torch.manual_seed(13)
    x0 = torch.randn((1, actor.state_dim), device=device, dtype=torch.float32)
    x0_np = x0.cpu().numpy()

    n_draws = 4096
    batch_envs = 64
    n_reps = n_draws // batch_envs
    engine = TrajectoryWeightRolloutEngineV7(
        actor,
        num_envs=batch_envs,
        num_steps=1,
        device=device,
        seed=101,
        antithetic_episodes=False,
    )
    x_rep_np = np.repeat(x0_np, batch_envs, axis=0)
    u3_cpu_list, a_cpu_list = [], []
    for _ in range(n_reps):
        engine.reset_all_weights()
        u3_b, a_b = engine.forward_normalized_u3_and_action(x_rep_np)
        u3_cpu_list.append(u3_b)
        a_cpu_list.append(a_b)
    u3_cpu = torch.as_tensor(np.concatenate(u3_cpu_list, axis=0), device=device, dtype=torch.float64)
    a_cpu = torch.as_tensor(np.concatenate(a_cpu_list, axis=0), device=device, dtype=torch.float64)

    with torch.no_grad():
        sigma, _ = actor.sigma_and_c()
        xi = torch.randn((n_draws, actor.num_perceptrons), device=device, dtype=torch.float32)
        a_lr, (_, _, u3_lr), _, _ = actor.forward_local_reparam(x0.expand(n_draws, -1), actor.mu, sigma, xi)
        u3_lr64 = u3_lr.double()
        a_lr64 = a_lr.double()
        u3_lin, sig_lin, _ = actor.compute_induced_action_law(x0, actor.mu, sigma, kl_jitter=0.0)
        sig_lin64 = sig_lin[0].double()

    cov_cpu = torch.cov(u3_cpu.T)
    cov_lr = torch.cov(u3_lr64.T)
    var_cpu_tr = float(cov_cpu.trace())
    var_lr_tr = float(cov_lr.trace())
    var_lin_tr = float(sig_lin64.trace())

    ratio_cpu_lin = var_cpu_tr / var_lin_tr
    ratio_lr_lin = var_lr_tr / var_lin_tr
    ratio_act_var = float(a_cpu.var(dim=0).mean()) / float(a_lr64.var(dim=0).mean())
    rel_frob_cpu = float((cov_cpu - sig_lin64).norm() / sig_lin64.norm())
    mean_err = float((u3_cpu.mean(dim=0) - u3_lin[0].double()).norm())

    print(
        f"[parity] var_cpu/var_lin={ratio_cpu_lin:.4f}, var_lr/var_lin={ratio_lr_lin:.4f}, "
        f"act_var_ratio={ratio_act_var:.4f}, rel_frob={rel_frob_cpu:.4f}, mean_err={mean_err:.4f}"
    )
    assert 0.95 <= ratio_cpu_lin <= 1.05
    assert 0.95 <= ratio_lr_lin <= 1.05
    assert 0.95 <= ratio_act_var <= 1.05
    assert rel_frob_cpu < 0.08
    assert mean_err < 0.08


def test_static_antithetic_pairing():
    """2. Paired envs (2e, 2e+1) maintain exact dW_{2e+1} == -dW_{2e} and paired phase offsets."""
    device = torch.device("cuda")
    actor = _make_actor(device, seed=21)
    _set_nontrivial_weights(actor, w3_gain=0.5, seed=22)

    phases = compute_paired_phase_offsets(16, 1000, seed=1, antithetic_episodes=True)
    assert phases.shape == (16,)
    for p in range(8):
        assert phases[2 * p] == phases[2 * p + 1]
    assert len(set(phases.tolist())) == 8

    engine = TrajectoryWeightRolloutEngineV7(
        actor, num_envs=16, num_steps=4, device=device, seed=23, antithetic_episodes=True
    )

    def assert_pair_exact(p_idx: int):
        i0, i1 = 2 * p_idx, 2 * p_idx + 1
        for l in range(3):
            dw0 = engine.W[l][i0] - engine.mu_aug[l]
            dw1 = engine.W[l][i1] - engine.mu_aug[l]
            assert np.allclose(dw0, -dw1, atol=1e-6), f"layer {l} pair {p_idx} broken"

    for p in range(8):
        assert_pair_exact(p)

    # Paired reset on (2, 3) and (6, 7)
    old_w2 = engine.W[0][2].copy()
    old_w0 = engine.W[0][0].copy()
    mask = np.zeros(16, dtype=bool)
    mask[[2, 3, 6, 7]] = True
    engine.redraw_envs(mask)
    assert not np.allclose(engine.W[0][2], old_w2)
    assert np.allclose(engine.W[0][0], old_w0)
    for p in range(8):
        assert_pair_exact(p)

    # Unpaired single-env reset on env 4 must NOT corrupt other pairs or leak a pending draw
    old_w5 = engine.W[0][5].copy()
    old_w4 = engine.W[0][4].copy()
    mask_single = np.zeros(16, dtype=bool)
    mask_single[4] = True
    engine.redraw_envs(mask_single)
    assert not np.allclose(engine.W[0][4], old_w4)
    assert np.allclose(engine.W[0][5], old_w5)

    # Subsequent paired reset on (8, 9) must STILL be exact antithetic
    mask_pair = np.zeros(16, dtype=bool)
    mask_pair[[8, 9]] = True
    engine.redraw_envs(mask_pair)
    assert_pair_exact(4)

    # After syncing updated actor (mu, theta), all still-paired envs remain exact antithetic
    with torch.no_grad():
        actor.mu.add_(0.05)
        actor.theta.add_(0.7)
    engine.sync_from_actor(actor, recompute_weights=True)
    for p in (0, 1, 3, 4, 5, 6, 7):
        assert_pair_exact(p)


def test_w3_zero_iter1_safety():
    """3. At W3=0 exact init: B1=B2=0 K-FAC Cholesky succeeds, PCG < 1e-5, dW1=dW2=0, kl_full/kl_quad in [0.95, 1.05]."""
    device = torch.device("cuda")
    actor = _make_actor(device, sh=0.10, so=0.75, seed=31)
    _, _, _, _, w3, b3 = actor.split_mu()
    assert float(w3.abs().max()) == 0.0 and float(b3.abs().max()) == 0.0

    torch.manual_seed(32)
    n = 2048
    x = torch.randn((n, actor.state_dim), device=device, dtype=torch.float32)
    target_w = torch.randn((actor.state_dim, actor.action_dim), device=device) * 0.4

    def q_quad(xc: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        tgt = torch.tanh(xc @ target_w)
        return -0.5 * (a - tgt).square().sum(dim=-1)

    op = ActionSpaceFisherOperatorV7(actor, x, actor.mu, actor.theta)
    assert float(op.B1.abs().max()) == 0.0
    assert float(op.B2.abs().max()) == 0.0
    for mat in (op.L_a1, op.L_b1, op.L_a2, op.L_b2, op.L_a3, op.L_b3, op.F_maj_theta, op.damp_vec):
        assert torch.isfinite(mat).all()

    trainer, _ = _make_dummy_trainer(actor, device, credit_mode="pc_mean", sigma_credit="pc_noisy", actor_grad_pairs=4)
    g_mu, g_theta = trainer.compute_credit(x, actor.mu, actor.theta, op, None, q_fn=q_quad)
    gw1, gb1, gw2, gb2, gw3, gb3 = actor.split_mu(g_mu)
    assert float(gw1.abs().max()) == 0.0 and float(gb1.abs().max()) == 0.0
    assert float(gw2.abs().max()) == 0.0 and float(gb2.abs().max()) == 0.0
    assert float(gw3.norm()) > 1e-4

    d_mu64, pcg_iters, pcg_res = op.solve_pcg(g_mu, max_iters=80, tol=1e-6, check_interval=1)
    d_theta64, kl_quad_theta = op.solve_theta(g_theta)
    dw1, db1, dw2, db2, dw3, db3 = actor.split_mu(d_mu64)
    assert pcg_res < 1e-5
    assert float(dw1.abs().max()) < 1e-12 and float(db1.abs().max()) < 1e-12
    assert float(dw2.abs().max()) < 1e-12 and float(db2.abs().max()) < 1e-12
    assert float(dw3.norm()) > 1e-4

    kl_quad_mu = 0.5 * float(torch.dot(d_mu64, op.fvp_act(d_mu64, include_damp=False)))
    kl_quad = kl_quad_mu + kl_quad_theta
    kl_target = 0.03
    eta = math.sqrt(kl_target / kl_quad)
    mu_new = actor.mu + eta * d_mu64.float()
    theta_new = actor.theta + eta * d_theta64.float()
    sigma_new, _ = actor.sigma_and_c(theta_new)
    u3_new, sig_new, _ = actor.compute_induced_action_law(x, mu_new, sigma_new)
    kl_full, kl_m, kl_c = exact_gaussian_kl_fp64(op.u3, op.Sigma, u3_new, sig_new)
    ratio = float(kl_full) / kl_target
    print(f"[w3=0] pcg_iters={pcg_iters}, pcg_res={pcg_res:.2e}, kl_full/kl_quad={ratio:.4f} (m={float(kl_m):.4f}, c={float(kl_c):.4f})")
    assert 0.95 <= ratio <= 1.05


def test_row_space_pc_mean_kills_kl_overshoot():
    """4. On mid-training weights (||W2||~25, ||W3||~6), pc_mean + D_maj gives kl_full/kl_quad in [0.85, 1.25] & ef/eh in [3.5, 4.5]."""
    device = torch.device("cuda")
    actor = _make_actor(device, sh=0.10, so=0.75, seed=41)
    _set_nontrivial_weights(actor, w1_norm=12.0, w2_norm=25.0, w3_norm=6.0, bias_scale=0.1, theta_val=1.5, seed=42)
    _, _, w2, _, w3, _ = actor.split_mu()
    assert abs(float(w2.norm()) - 25.0) < 1e-3
    assert abs(float(w3.norm()) - 6.0) < 1e-3

    torch.manual_seed(43)
    x = torch.randn((2048, actor.state_dim), device=device, dtype=torch.float32)

    for s_mode in ("pc_noisy", "stein6d"):
        trainer, ct = _make_dummy_trainer(
            actor, device, credit_mode="pc_mean", sigma_credit=s_mode, actor_grad_pairs=2, stein_pairs=3
        )
        terms = ct.critic.precompute_state_terms(ct.fixed_encoder, x)
        op = ActionSpaceFisherOperatorV7(actor, x, actor.mu, actor.theta)
        g_mu, g_theta = trainer.compute_credit(x, actor.mu, actor.theta, op, terms)
        d_mu64, pcg_iters, pcg_res = op.solve_pcg(g_mu, max_iters=80, tol=1e-4, check_interval=8)
        d_theta64, kl_quad_theta = op.solve_theta(g_theta)
        kl_quad_mu = 0.5 * float(torch.dot(d_mu64, op.fvp_act(d_mu64, include_damp=False)))
        kl_quad = kl_quad_mu + kl_quad_theta
        kl_target = 0.03
        eta = math.sqrt(kl_target / kl_quad)

        mu_full = actor.mu + eta * d_mu64.float()
        th_full = actor.theta + eta * d_theta64.float()
        sig_f, _ = actor.sigma_and_c(th_full)
        u3_f, S_f, _ = actor.compute_induced_action_law(x, mu_full, sig_f)
        kl_full, _, _ = exact_gaussian_kl_fp64(op.u3, op.Sigma, u3_f, S_f)

        mu_half = actor.mu + 0.5 * eta * d_mu64.float()
        th_half = actor.theta + 0.5 * eta * d_theta64.float()
        sig_h, _ = actor.sigma_and_c(th_half)
        u3_h, S_h, _ = actor.compute_induced_action_law(x, mu_half, sig_h)
        kl_half, _, _ = exact_gaussian_kl_fp64(op.u3, op.Sigma, u3_h, S_h)

        ratio = float(kl_full) / kl_target
        ef_eh = float(kl_full) / float(kl_half)
        print(f"[mid {s_mode}] pcg={pcg_iters}({pcg_res:.1e}), kl_full/kl_quad={ratio:.4f}, ef/eh={ef_eh:.4f}")
        assert 0.85 <= ratio <= 1.25
        assert 3.5 <= ef_eh <= 4.5


def test_perron_frobenius_majorizer_zero_sign_flips():
    """5. Verify sum(p_node)==A, D_maj >= F_node PSD Loewner bound, zero sign flips, non-frozen mid/shrunk."""
    device = torch.device("cuda")
    actor = _make_actor(device, sh=0.10, so=0.75, seed=51)
    torch.manual_seed(52)
    x = torch.randn((2048, actor.state_dim), device=device, dtype=torch.float32)

    def q_concave(xc: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return -0.5 * a.square().sum(dim=-1)

    for regime_name, theta_val in (("init", 0.0), ("mid", 2.0), ("shrunk", 10.0)):
        _set_nontrivial_weights(actor, w3_gain=0.8, bias_scale=0.05, theta_val=theta_val, seed=53)

        # Exact sum(p_node) == A check (without kl_jitter bias -> < 1e-5; with kl_jitter -> exact trace identity)
        op_nojit = ActionSpaceFisherOperatorV7(actor, x, actor.mu, actor.theta, kl_jitter=0.0)
        p_sum_nojit = float(op_nojit.p_node.sum())
        assert abs(p_sum_nojit - float(actor.action_dim)) < 1e-5

        op = ActionSpaceFisherOperatorV7(actor, x, actor.mu, actor.theta, kl_jitter=1e-6)
        p_sum = float(op.p_node.sum())
        F_node = op.exact_node_fisher_fp64()
        D_maj = torch.diag(2.0 * op.p_node)
        diff = 0.5 * ((D_maj - F_node) + (D_maj - F_node).T)
        min_eig = float(torch.linalg.eigvalsh(diff).min())
        assert min_eig >= -1e-6, f"{regime_name}: D_maj - F_node not PSD, min_eig={min_eig}"

        # Strictly concave Q -> every single perceptron must shrink sigma (d_theta > 0, ZERO sign flips!)
        trainer, _ = _make_dummy_trainer(actor, device, credit_mode="pc_mean", sigma_credit="stein6d", stein_pairs=6)
        _, g_theta = trainer.compute_credit(x, actor.mu, actor.theta, op, None, q_fn=q_concave)
        d_theta64, kl_quad_th = op.solve_theta(g_theta)
        num_flips = int((d_theta64 <= 0.0).sum())
        assert num_flips == 0, f"{regime_name}: {num_flips} sign flips in d_theta"

        # Verify smooth non-frozen retention on all 3 layers (no box clamps!)
        eta_th = math.sqrt(0.01 / max(kl_quad_th, 1e-18))
        sig_old, _ = actor.sigma_and_c(actor.theta)
        sig_new, _ = actor.sigma_and_c(actor.theta + eta_th * d_theta64.float())
        rel_shrink = ((sig_old - sig_new) / sig_old)
        l1_sh = float(rel_shrink[actor.u1_sl].mean())
        l2_sh = float(rel_shrink[actor.u2_sl].mean())
        l3_sh = float(rel_shrink[actor.u3_sl].mean())
        print(
            f"[majorizer {regime_name}] sum(p_node)={p_sum_nojit:.6f}(jit={p_sum:.6f}), "
            f"min_eig(D-F)={min_eig:.2e}, flips={num_flips}, rel_shrink=({l1_sh:.4f},{l2_sh:.4f},{l3_sh:.4f})"
        )
        assert l1_sh > 1e-4 and l2_sh > 1e-4 and l3_sh > 1e-4
        assert (sig_new < sig_old).all()


def test_pc_mean_vs_exact_and_stein6d_parity():
    """6. pc_mean matches exact row-space g_mu (<1e-5); stein6d matches analytical dE[Q]/dtheta (>0.99); pc_noisy vs exact (>0.95)."""
    device = torch.device("cuda")
    actor = _make_actor(device, sh=0.10, so=0.75, seed=61)
    _set_nontrivial_weights(actor, w3_gain=0.8, bias_scale=0.10, theta_val=0.3, seed=62)

    torch.manual_seed(63)
    n = 2048
    x = torch.randn((n, actor.state_dim), device=device, dtype=torch.float32)

    # Part A: pc_mean g_mu vs exact row-space g_mu (bit-level mathematical equivalence!)
    trainer_pc, ct = _make_dummy_trainer(actor, device, credit_mode="pc_mean", sigma_credit="pc_noisy", actor_grad_pairs=4)
    terms = ct.critic.precompute_state_terms(ct.fixed_encoder, x)
    op = ActionSpaceFisherOperatorV7(actor, x, actor.mu, actor.theta)

    gen1 = torch.Generator(device=device).manual_seed(777)
    g_mu_pc, g_th_noisy = trainer_pc.compute_credit(
        x, actor.mu, actor.theta, op, terms, credit_mode="pc_mean", sigma_credit="pc_noisy", generator=gen1
    )
    gen2 = torch.Generator(device=device).manual_seed(777)
    g_mu_ex, g_th_ex = trainer_pc.compute_credit(
        x, actor.mu, actor.theta, op, terms, credit_mode="exact", sigma_credit="exact", generator=gen2
    )
    # Also compare pc_mean vs exact with identical pc_noisy f3_bar
    gen3 = torch.Generator(device=device).manual_seed(777)
    g_mu_ex_same, _ = trainer_pc.compute_credit(
        x, actor.mu, actor.theta, op, terms, credit_mode="exact", sigma_credit="pc_noisy", generator=gen3
    )

    rel_mu_err = float((g_mu_pc - g_mu_ex_same).norm() / g_mu_ex_same.norm().clamp_min(1e-12))
    cos_mu = float(torch.nn.functional.cosine_similarity(g_mu_pc.double(), g_mu_ex_same.double(), dim=0))
    cos_noisy_ex = float(torch.nn.functional.cosine_similarity(g_th_noisy.double(), g_th_ex.double(), dim=0))
    print(f"[parity A/C] rel_err(pc_mean, exact)={rel_mu_err:.2e}, cos_mu={cos_mu:.6f}, cos(pc_noisy, exact)={cos_noisy_ex:.5f}")
    assert rel_mu_err < 1e-5
    assert cos_noisy_ex > 0.95

    # Part B: stein6d g_theta vs exact analytical dE_{N(m, Sigma)}[Q(tanh(u3))]/dtheta on non-diagonal SPD quadratic H
    torch.manual_seed(64)
    A_rand = torch.randn((actor.action_dim, actor.action_dim), device=device)
    H_mat = (A_rand.T @ A_rand) / float(actor.action_dim) + 0.5 * torch.eye(actor.action_dim, device=device)

    def q_quad_H(xc: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return -0.5 * ((a @ H_mat) * a).sum(dim=-1)

    # Exact high-precision reference dE_{u3 ~ N(m, Sigma(theta))}[Q(tanh(u3))] / d(theta) via autograd
    theta_var = actor.theta.detach().clone().requires_grad_(True)
    with exact_fp32_matmul():
        sig_var, _ = actor.sigma_and_c(theta_var)
        u3_m, Sig_var, _ = actor.compute_induced_action_law(x, actor.mu.detach(), sig_var, kl_jitter=1e-6)
        L_var = torch.linalg.cholesky(Sig_var)
        n_ref_pairs = 16
        gen_ref = torch.Generator(device=device).manual_seed(888)
        val_acc = torch.zeros((), dtype=torch.float32, device=device)
        for _ in range(n_ref_pairs):
            eps = torch.randn((n, actor.action_dim), device=device, generator=gen_ref)
            dq = torch.bmm(L_var, eps.unsqueeze(-1)).squeeze(-1)
            val_acc = val_acc + 0.5 * (q_quad_H(x, torch.tanh(u3_m + dq)).mean() + q_quad_H(x, torch.tanh(u3_m - dq)).mean())
        val_mean = val_acc / float(n_ref_pairs)
        g_th_ref = torch.autograd.grad(val_mean, theta_var)[0].detach()

    gen_st = torch.Generator(device=device).manual_seed(999)
    trainer_st, _ = _make_dummy_trainer(actor, device, credit_mode="pc_mean", sigma_credit="stein6d", stein_pairs=6)
    _, g_th_stein = trainer_st.compute_credit(
        x, actor.mu, actor.theta, op, None, q_fn=q_quad_H, generator=gen_st
    )
    cos_stein = float(torch.nn.functional.cosine_similarity(g_th_stein.double(), g_th_ref.double(), dim=0))
    scale_stein = float(g_th_stein.double().norm() / g_th_ref.double().norm())
    sign_inversions = int((torch.sign(g_th_stein) != torch.sign(g_th_ref)).sum())
    print(f"[parity B] cos(stein6d, exact)={cos_stein:.5f}, norm_ratio={scale_stein:.4f}, sign_inversions={sign_inversions}")
    assert cos_stein > 0.99
    assert 0.92 <= scale_stein <= 1.08
    assert sign_inversions == 0


def test_twin_q_sale_critic_isolation_and_graph():
    """7. Verify encoder/critic optimizer isolation, precompute_state_terms parity (<1e-5), and CUDA graph train_round."""
    device = torch.device("cuda")
    actor = _make_actor(device, seed=71)
    _set_nontrivial_weights(actor, w3_gain=0.5, seed=72)
    args = Args(
        num_envs=4,
        num_steps=32,
        critic_updates_per_rollout=32,
        num_rounds=2,
        critic_graph_block_size=8,
        critic_batch_size=64,
        target_update_samples=65536,
        history_span=4,
        history_decay=0.50,
        compile=True,
        staggered_starts=False,
    )
    args.batch_size = args.num_envs * args.num_steps
    enc = SALEEncoderV7(actor.state_dim, actor.action_dim, args.zs_dim, args.hidden_dim).to(device)
    crit = TwinQCriticV7(actor.state_dim, actor.action_dim, args.zs_dim, args.hidden_dim).to(device)
    buf = RecencyLAPBufferV7(args.history_span, args.num_steps, args.num_envs, args.history_decay, actor.state_dim, actor.action_dim, device)
    ct = TwinQSALECriticTrainerV7(actor, enc, crit, buf, args, device)

    # 1. precompute_state_terms + forward_from_terms matches direct critic forward to <1e-5 (exact FP32) and <1e-4 (TF32)
    torch.manual_seed(73)
    x = torch.randn((128, actor.state_dim), device=device)
    a = torch.tanh(torch.randn((128, actor.action_dim), device=device))
    with torch.no_grad():
        zs_tf32 = ct.fixed_encoder.zs(x)
        zsa_tf32 = ct.fixed_encoder.zsa(zs_tf32, a)
        q_direct_tf32 = ct.critic(x, a, zsa_tf32, zs_tf32)
        terms_tf32 = ct.critic.precompute_state_terms(ct.fixed_encoder, x)
        q_terms_tf32 = ct.critic.forward_from_terms(ct.fixed_encoder, x, a, terms_tf32)
    max_diff_tf32 = float((q_direct_tf32 - q_terms_tf32).abs().max())
    assert max_diff_tf32 < 1e-4, f"TF32 forward_from_terms mismatch: {max_diff_tf32}"

    with torch.no_grad(), exact_fp32_matmul():
        zs = ct.fixed_encoder.zs(x)
        zsa = ct.fixed_encoder.zsa(zs, a)
        q_direct = ct.critic(x, a, zsa, zs)
        terms = ct.critic.precompute_state_terms(ct.fixed_encoder, x)
        q_terms = ct.critic.forward_from_terms(ct.fixed_encoder, x, a, terms)
    max_diff = float((q_direct - q_terms).abs().max())
    assert max_diff < 1e-5, f"FP32 forward_from_terms mismatch: {max_diff}"

    # 2. Strict optimizer isolation (before CUDA graph capture)
    x_next = torch.randn((64, actor.state_dim), device=device)
    x_b, a_b = x[:64], a[:64]
    crit_before = [p.detach().clone() for p in ct.critic.parameters()]
    enc_before = [p.detach().clone() for p in ct.encoder.parameters()]

    ct.encoder_optimizer.zero_grad(set_to_none=True)
    ct.critic_optimizer.zero_grad(set_to_none=True)
    eloss = ct._encoder_loss(x_b, a_b, x_next)
    eloss.backward()
    assert all(p.grad is None for p in ct.critic.parameters())
    ct.encoder_optimizer.step()
    assert any(not torch.equal(p, q) for p, q in zip(ct.encoder.parameters(), enc_before))
    assert all(torch.equal(p, q) for p, q in zip(ct.critic.parameters(), crit_before))

    enc_after_enc = [p.detach().clone() for p in ct.encoder.parameters()]
    ct.encoder_optimizer.zero_grad(set_to_none=True)
    ct.critic_optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        zs_f = ct.fixed_encoder.zs(x_b)
        zsa_f = ct.fixed_encoder.zsa(zs_f, a_b)
        targets = torch.randn((64,), device=device)
    closs, _, _ = ct._critic_loss(x_b, a_b, zsa_f, zs_f, targets)
    closs.backward()
    assert all(p.grad is None for p in ct.encoder.parameters())
    ct.critic_optimizer.step()
    assert any(not torch.equal(p, q) for p, q in zip(ct.critic.parameters(), crit_before))
    assert all(torch.equal(p, q) for p, q in zip(ct.encoder.parameters(), enc_after_enc))

    # 3. Fresh trainer for CUDA graph capture + train_round + hard target update
    enc2 = SALEEncoderV7(actor.state_dim, actor.action_dim, args.zs_dim, args.hidden_dim).to(device)
    crit2 = TwinQCriticV7(actor.state_dim, actor.action_dim, args.zs_dim, args.hidden_dim).to(device)
    buf2 = RecencyLAPBufferV7(args.history_span, args.num_steps, args.num_envs, args.history_decay, actor.state_dim, actor.action_dim, device)
    ct2 = TwinQSALECriticTrainerV7(actor, enc2, crit2, buf2, args, device)

    for _ in range(2):
        buf2.add_rollout(
            torch.randn((args.num_steps, args.num_envs, actor.state_dim), device=device),
            torch.randn((args.num_steps, args.num_envs, actor.state_dim), device=device),
            torch.tanh(torch.randn((args.num_steps, args.num_envs, actor.action_dim), device=device)),
            torch.randn((args.num_steps, args.num_envs), device=device),
            torch.zeros((args.num_steps, args.num_envs), device=device),
            torch.zeros((args.num_steps, args.num_envs), device=device),
        )

    m1, u1 = ct2.train_round(16)
    assert ct2.block_graph is not None
    assert u1 == 16 and ct2.updates == 16 and ct2.target_version == 0
    assert torch.isfinite(m1).all()

    m2, u2 = ct2.train_round(16)
    assert u2 == 16 and ct2.updates == 32 and ct2.target_version == 1
    assert torch.isfinite(m2).all()
    assert float(ct2.min_target) < float(ct2.max_target)
    k0_frac = float(buf2.k0_mass_fraction())
    assert 0.0 < k0_frac < 1.0
    print(
        f"[critic graph] max_terms_diff_fp32={max_diff:.2e}, tf32={max_diff_tf32:.2e}, "
        f"updates={ct2.updates}, target_ver={ct2.target_version}, k0_mass={k0_frac:.3f}"
    )


def test_hindsight_trust_guards():
    """Verify HindsightTrustV7 drops low-SNR probes (g_hat <= min_g_se*sem) and outlier |z| > trust_z_max."""
    device = torch.device("cuda")
    args = Args(trust_adapt=True, actor_kl_target=0.03, trust_min_g_se=2.0, trust_z_max=5.0)
    ht = HindsightTrustV7(args)
    dummy = torch.zeros((4, 17), device=device)
    mu = torch.zeros((10,), device=device)
    th = torch.zeros((10,), device=device)
    xi = torch.zeros((2, 4, 10), device=device)

    # Low SNR probe must be dropped
    ht.record(dummy, mu, th, mu, th, mu, th, e_half=0.0075, e_full=0.03, g_hat=0.01, val_sem=0.01, xi_val=xi)
    assert ht.pending is None and ht.dropped_probes == 1

    # Valid probe with huge outlier |z1| = 10.0 > 5.0 must be dropped during update without mutating radius
    ht.record(dummy, mu, th, mu, th, mu, th, e_half=0.0075, e_full=0.03, g_hat=0.10, val_sem=0.01, xi_val=xi)
    assert ht.pending is not None

    def outlier_eval(x, p0, ph, p1, xi_v):
        q0 = torch.zeros((x.shape[0],), device=device)
        qh = torch.full((x.shape[0],), 0.5, device=device)
        q1 = torch.full((x.shape[0],), 1.0, device=device)  # z1 = 1.0 / 0.1 = 10.0 > 5.0
        return q0, qh, q1

    ht.update(outlier_eval, torch.zeros((17,), device=device), torch.ones((17,), device=device), 10.0)
    assert ht.dropped_probes == 2 and ht.accepted_probes == 0 and ht.radius == pytest.approx(0.03)


@pytest.mark.parametrize(
    "credit_mode,sigma_credit,trust_adapt,staggered",
    [
        ("pc_mean", "pc_noisy", False, True),
        ("pc_mean", "stein6d", False, False),
        ("exact", "exact", True, False),
    ],
)
def test_end_to_end_short_training_all_modes(
    tmp_path: Path, credit_mode: str, sigma_credit: str, trust_adapt: bool, staggered: bool
):
    """8. Run 3 iterations end-to-end across all 3 modes (incl. staggered warmup & trust_adapt); verify checkpoints."""
    warmup_steps = 4 * 1000 if staggered else 0
    args = Args(
        exp_name=f"test_v7_{credit_mode}_{sigma_credit}",
        env_id="HalfCheetah-v4",
        env_backend="native",
        env_threads=2,
        num_envs=4,
        num_steps=64,
        total_timesteps=warmup_steps + 3 * 4 * 64,
        staggered_starts=staggered,
        num_rounds=2,
        critic_updates_per_rollout=32,
        critic_graph_block_size=8,
        critic_batch_size=64,
        history_span=4,
        history_decay=0.50,
        next_policy_samples=4,
        actor_grad_pairs=2,
        stein_pairs=3,
        actor_val_states=128,
        actor_val_pairs=2,
        credit_mode=credit_mode,
        sigma_credit=sigma_credit,
        trust_adapt=trust_adapt,
        compile=True,
        save_model=True,
        checkpoint_interval=0,
        log_interval=1,
        seed=1,
    )
    run_dir = tmp_path / f"run_{credit_mode}_{sigma_credit}"
    result = run_training(args, run_dir=run_dir)

    assert result["iterations"] == 3
    assert result["iter1_actor_skipped"] is True
    assert result["actor_updates_performed"] == 4
    assert result["critic_updates"] == 96
    assert result["target_version"] >= 2
    assert len(result["history"]) == 3
    for i, rec in enumerate(result["history"], start=1):
        for k, v in rec.items():
            if k != "critic/prefit_ev":
                assert math.isfinite(v), f"iter {i} metric {k}={v} nonfinite"
        if i == 1:
            assert "actor/kl_total" not in rec
        else:
            assert "actor/kl_total" in rec

    # Verify checkpoint save & reload fidelity
    ckpt_path = result["checkpoint_path"]
    assert ckpt_path is not None and Path(ckpt_path).exists()

    device = torch.device("cuda")
    orig_actor: PerceptronActorV7 = result["actor"]
    orig_ct: TwinQSALECriticTrainerV7 = result["critic_trainer"]
    orig_obs: TrackingPooledObsNorm = result["obs_norm"]
    orig_rew: PooledRewardNorm = result["rew_norm"]

    fresh_actor = PerceptronActorV7(
        orig_actor.state_dim, orig_actor.action_dim, args.actor_hidden_dim, args.init_sigma_hidden, args.init_sigma_out
    ).to(device)
    fresh_enc = SALEEncoderV7(orig_actor.state_dim, orig_actor.action_dim, args.zs_dim, args.hidden_dim).to(device)
    fresh_crit = TwinQCriticV7(orig_actor.state_dim, orig_actor.action_dim, args.zs_dim, args.hidden_dim).to(device)
    fresh_buf = RecencyLAPBufferV7(args.history_span, args.num_steps, args.num_envs, args.history_decay, orig_actor.state_dim, orig_actor.action_dim, device)
    fresh_ct = TwinQSALECriticTrainerV7(fresh_actor, fresh_enc, fresh_crit, fresh_buf, args, device)
    fresh_obs = TrackingPooledObsNorm(args.num_envs, (orig_actor.state_dim,), clip=args.obs_clip)
    fresh_rew = PooledRewardNorm(args.num_envs, gamma=args.gamma, clip=args.reward_clip)

    loaded_step, loaded_iter = load_checkpoint(ckpt_path, fresh_actor, fresh_ct, fresh_obs, fresh_rew, device)
    assert loaded_step == result["global_step"]
    assert loaded_iter == result["iterations"]
    assert torch.equal(fresh_actor.mu, orig_actor.mu)
    assert torch.equal(fresh_actor.theta, orig_actor.theta)
    assert fresh_ct.updates == orig_ct.updates
    assert fresh_ct.target_version == orig_ct.target_version
    assert np.allclose(fresh_obs.means, orig_obs.means)
    assert np.allclose(fresh_rew.variances, orig_rew.variances)
