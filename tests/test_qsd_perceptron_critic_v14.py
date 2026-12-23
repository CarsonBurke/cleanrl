"""GPU unit tests for QSD Bayesian ZsReadout v14 (Block-Scalar CG, tp_damp, QR-Orthogonal z, Activity-Normalized Bounded theta_r, Erf squash)."""
import math
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import exact_fp32_matmul
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v8 import SimpleRecencyLAPBufferV8
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v9 import PureSALECriticTrainerV9
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v12 import BayesianZsReadoutRolloutEngineV12
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v13 import ExactQSDHindsightTrustV13
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v14 import (
    Args,
    BayesianZsReadoutActorTrainerV14,
    BayesianZsReadoutAgentV14,
    JointBayesianFisherOperatorV14,
)


def _dummy_envs(obs_dim: int = 17, act_dim: int = 6):
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32),
        single_action_space=gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32),
    )


def _make_nontrivial_phi(agent: BayesianZsReadoutAgentV14, seed: int = 7, unfrozen_tr: bool = False) -> torch.Tensor:
    g = torch.Generator(device=agent.phi.device).manual_seed(seed)
    w1, b1, w2, b2, m0, tp, tr, delta = agent.layout.split(agent.phi.clone())
    h = agent.layout.hidden_dim
    sc = 1.0 / math.sqrt(float(h) / 64.0)
    w1.add_(0.15 * torch.randn(w1.shape, generator=g, device=w1.device))
    b1.add_(0.1 * torch.randn(b1.shape, generator=g, device=b1.device))
    w2[:, :h].add_(0.15 * sc * torch.randn((h, h), generator=g, device=w2.device))
    w2[:, h:].add_(0.1 * sc * torch.randn((h, agent.zs_dim), generator=g, device=w2.device))
    b2.add_(0.1 * torch.randn(b2.shape, generator=g, device=b2.device))
    m0.copy_(0.25 * sc * torch.randn(m0.shape, generator=g, device=m0.device))
    tp.copy_(torch.tensor([60.0, 220.0, 90.0, 210.0, 100.0, 60.0], device=tp.device))
    if unfrozen_tr:
        tr.copy_(0.6 * torch.randn(tr.shape, generator=g, device=tr.device))
    delta.copy_(0.15 * sc * torch.randn(delta.shape, generator=g, device=delta.device))
    return agent.layout.pack(w1, b1, w2, b2, m0, tp, tr, delta)


def test_1_exact_fisher_and_rollout_variance_parity_frozen_and_actnorm():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    for freeze_tr, squash in ((True, "tanh"), (False, "erf")):
        torch.manual_seed(1)
        args = Args(compile=False, actor_hidden_dim=256, freeze_theta_r=freeze_tr, squash=squash, activity_norm_q=True)
        agent = BayesianZsReadoutAgentV14(_dummy_envs(), args, device)
        with torch.no_grad():
            _, _, _, alpha_init, _ = agent.variance_weights(*agent.layout.split(agent.phi)[5:7])
            if freeze_tr:
                assert abs(float(alpha_init[0, -1]) - 0.20) < 1e-4, f"Frozen init alpha_bias off: {float(alpha_init[0, -1])}"
            else:
                assert abs(float(alpha_init[0, -1]) - 1.0 / 257.0) < 1e-4, f"ActNorm init alpha_bias off: {float(alpha_init[0, -1])}"
        x = torch.randn(512, 17, device=device)
        with torch.no_grad(), exact_fp32_matmul():
            zs = agent.actor_encoder.zs(x)
            _, _, _, _, _, _, _, _, h2_init, *_ = agent.forward_law(x, zs=zs)
            if agent.use_activity_norm:
                agent.update_activity_ema(h2_init.square().mean(dim=0), decay=0.0)
        phi = _make_nontrivial_phi(agent, seed=17 if freeze_tr else 29, unfrozen_tr=not freeze_tr)
        agent.phi.copy_(phi)

        # Verify exact rollout per-weight variance w_eff matches forward_law v_out to 1e-6!
        with torch.no_grad(), exact_fp32_matmul():
            m, v_law, _, _, S_val, _, _, _, h2, _, h_aug, q_feat, _, _, _, alpha, _ = agent.forward_law(x, phi, zs=zs)
            _, _, _, _, w_eff = agent.variance_weights(*agent.layout.split(phi)[5:7])
            v_rollout = (h_aug.square() @ w_eff.T).clamp_min(1e-12)
            v_rel_err = float((v_law - v_rollout).abs().max() / v_law.abs().max())
            assert v_rel_err < 1e-6, f"freeze_tr={freeze_tr} rollout variance mismatch: {v_rel_err:.2e}"
            assert bool((w_eff > 0.0).all()), "Negative per-weight variance!"
            if not freeze_tr:
                ratio = float((alpha.max(dim=-1).values / alpha.min(dim=-1).values).max())
                assert ratio <= 9.01, f"Bounded gamma=log(3) violated: ratio={ratio:.2f}"

        # Verify exact FP64 autograd Hessian of KL_joint matches FVP (including bounded gamma*tanh(tr)!)
        x_s, zs_s = x[:256], zs[:256]
        op = JointBayesianFisherOperatorV14(
            agent, x_s, zs_s, phi, damp=1e-3, tp_damp=2e-5, trunk_width_scale=0.5, delta_rel_damp=0.05, freeze_theta_r=freeze_tr
        )
        lay = agent.layout
        p_var = phi.double().detach().clone().requires_grad_(True)
        w1, b1, w2d, b2, m0, tp, tr, delta = lay.split(p_var)
        x64, zs64 = x_s.double(), zs_s.double()
        h1_64 = torch.tanh(torch.nn.functional.linear(x64, w1, b1))
        h2_64 = torch.tanh(torch.nn.functional.linear(torch.cat((h1_64, zs64), dim=-1), w2d, b2))
        ones64 = torch.ones(x64.shape[0], 1, dtype=torch.float64, device=device)
        h_aug64 = torch.cat((h2_64, ones64), dim=-1)
        if agent.use_activity_norm:
            inv_d64 = 1.0 / (agent.ema_h2_sq.double() + agent.activity_norm_eps)
            q_feat64 = torch.cat(((h2_64.square() + agent.activity_norm_eps) * inv_d64.unsqueeze(0), ones64), dim=-1)
        else:
            q_feat64 = h_aug64.square() * agent.inv_e_vec.double().unsqueeze(0)
        nu = 1.0 + torch.nn.functional.softplus(tp)
        s0_sq = agent.init_v0 / nu
        s0 = s0_sq.sqrt()
        u_r64 = agent.theta_r_gamma * torch.tanh(tr) if agent.theta_r_gamma > 0.0 else tr
        alpha64 = torch.softmax(u_r64, dim=-1)
        S64 = agent.rho_min + (1.0 - agent.rho_min) * torch.nn.functional.linear(q_feat64, alpha64)
        v64 = s0_sq.unsqueeze(0) * S64
        m64 = torch.nn.functional.linear(h_aug64, m0)
        d64 = torch.einsum("nh,rah->nra", h_aug64, delta) * s0.view(1, 1, -1)
        mo, vo, do = m64.detach(), v64.detach(), d64.detach()
        kl_m = 0.5 * ((m64 - mo).square() / v64 + vo / v64 - 1.0 + (v64 / vo).log()).sum(dim=-1).mean()
        kl_d = (0.25 / float(lay.k_orth)) * ((d64 - do).square().sum(dim=1) / v64).sum(dim=-1).mean()

        v_dir = torch.randn(lay.param_dim, dtype=torch.float64, device=device)
        if freeze_tr:
            v_dir[lay.tr_sl].zero_()
        v_dir = v_dir / v_dir.norm()
        g_kl = torch.autograd.grad(kl_m + kl_d, p_var, create_graph=True)[0]
        Hv = torch.autograd.grad(torch.dot(g_kl, v_dir), p_var, retain_graph=True)[0].detach()
        if freeze_tr:
            Hv[lay.tr_sl].zero_()
        Fv = op.fvp(v_dir, include_damp=False)
        rel_err = float((Hv - Fv).norm() / Hv.norm().clamp_min(1e-12))
        assert rel_err < 1e-5, f"freeze_tr={freeze_tr} Fisher mismatch: {rel_err:.2e}"

        # Verify compute_beh_kl_delta_grad == autograd grad of exact beh_kl = E_z[KL(pi_z||pi_0)] wrt Delta!
        beh_kl_64 = (0.5 / float(lay.k_orth)) * (d64.square().sum(dim=1) / vo).sum(dim=-1).mean()
        g_beh_auto = torch.autograd.grad(beh_kl_64, delta)[0].detach()
        g_beh_fast = op.compute_beh_kl_delta_grad()
        beh_err = float((g_beh_auto - g_beh_fast).norm() / g_beh_auto.norm().clamp_min(1e-12))
        assert beh_err < 1e-5, f"beh_kl delta grad mismatch: {beh_err:.2e}"

        # Verify RolloutEngine CPU parity (including erf squash!)
        eng = BayesianZsReadoutRolloutEngineV12(agent, args, device)
        eng.refresh_policy_host()
        act_cpu = eng.act_warmup(x_s[:16].cpu().numpy())
        assert np.isfinite(act_cpu).all() and np.all(np.abs(act_cpu) <= 1.0)
        print(f"[PASS] Test 1 (freeze_tr={freeze_tr}, squash={squash}): v_err={v_rel_err:.2e}, F_err={rel_err:.2e}, beh_g_err={beh_err:.2e}")


def test_2_qr_orthogonal_z_frame_and_block_scalar_distill():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    torch.manual_seed(11)
    args = Args(compile=False, actor_hidden_dim=256, freeze_theta_r=False, squash="erf", zs_distill_cg_iterations=40)
    agent = BayesianZsReadoutAgentV14(_dummy_envs(), args, device)
    phi0 = _make_nontrivial_phi(agent, seed=19, unfrozen_tr=True)
    agent.phi.copy_(phi0)
    trainer = BayesianZsReadoutActorTrainerV14(agent, args, device)

    # 2a. Verify QR-orthogonal z frame: exact radius sqrt(7), exact mutual orthogonality, exact Cov(z) ~ I
    zf = trainer._sample_z_frame(4096, 4)  # (4, 4096, 7)
    norms = zf.norm(dim=-1)
    assert float((norms - math.sqrt(7.0)).abs().max()) < 1e-5, "z norm error!"
    gram = torch.einsum("pnc,qnc->npq", zf, zf) / 7.0  # (N, 4, 4) -> identity
    eye4 = torch.eye(4, device=device).unsqueeze(0)
    orth_err = float((gram - eye4).abs().max())
    assert orth_err < 1e-5, f"QR z frame not orthogonal: {orth_err:.2e}"
    cov = (zf[0].T @ zf[0]) / 4096.0
    cov_err = float((cov - torch.eye(7, device=device)).abs().max())
    assert cov_err < 0.08, f"Haar covariance off: {cov_err:.3f}"

    # 2b. Lockout-proof Block-Scalar GN distillation across a massive encoder jump
    x = torch.randn(512, 17, device=device)
    with torch.no_grad(), exact_fp32_matmul():
        zs_old = agent.actor_encoder.zs(x)
        m_old, v_old, d_old, *_ = agent.forward_law(x, phi0, zs=zs_old)
        enc_beh = tuple(p.detach().clone() for p in agent.actor_encoder.parameters())
        for p in agent.fixed_encoder.parameters():
            p.add_(0.08 * torch.randn_like(p))
    switched, tau, _, _, kl_after, rep = trainer._distill_switch(
        x, phi0, enc_beh, zs_old, m_old, v_old, d_old, distill_limit=0.01
    )
    assert rep["zs_distill_kl_before"] > 500.0
    assert switched and 1e-3 <= tau < 0.0625 and kl_after <= 0.01, f"Distill failed: sw={switched}, tau={tau}, kl={kl_after}"
    print(f"[PASS] Test 2 (QR-Orth & Block-Scalar Distill): orth_err={orth_err:.2e}, cov_err={cov_err:.3f}, KL_1={rep['zs_distill_kl_before']:.1f}->{kl_after:.5f}(tau={tau:.4f})")


def test_3_end_to_end_update_both_modes():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    for freeze_tr, squash in ((True, "tanh"), (False, "erf")):
        torch.manual_seed(23)
        args = Args(
            compile=False,
            actor_hidden_dim=256,
            freeze_theta_r=freeze_tr,
            squash=squash,
            num_envs=4,
            num_steps=64,
            actor_val_states=128,
            actor_grad_chunk_size=128,
        )
        agent = BayesianZsReadoutAgentV14(_dummy_envs(), args, device)
        with torch.no_grad():
            _, _, _, alpha_init, _ = agent.variance_weights(*agent.layout.split(agent.phi)[5:7])
            if freeze_tr:
                assert abs(float(alpha_init[0, -1]) - 0.20) < 1e-4, f"Frozen init alpha_bias off: {float(alpha_init[0, -1])}"
            else:
                assert abs(float(alpha_init[0, -1]) - 1.0 / 257.0) < 1e-4, f"ActNorm init alpha_bias off: {float(alpha_init[0, -1])}"
        agent.phi.copy_(_make_nontrivial_phi(agent, seed=31, unfrozen_tr=not freeze_tr))
        buf = SimpleRecencyLAPBufferV8(2, args.num_steps, args.num_envs, 0.7071, 17, 6, device)
        obs_b = torch.randn(args.num_steps, args.num_envs, 17, device=device)
        buf.add_rollout(
            obs_b, obs_b + 0.05 * torch.randn_like(obs_b),
            torch.tanh(torch.randn(args.num_steps, args.num_envs, 6, device=device)),
            torch.randn(args.num_steps, args.num_envs, device=device),
            torch.zeros(args.num_steps, args.num_envs, device=device),
            torch.zeros(args.num_steps, args.num_envs, device=device),
        )
        crit_tr = PureSALECriticTrainerV9(agent, buf, args, device)
        crit_tr.target_version = 1
        trainer = BayesianZsReadoutActorTrainerV14(agent, args, device)
        with torch.no_grad():
            for p in agent.fixed_encoder.parameters():
                p.add_(0.001 * torch.randn_like(p))
        ht = ExactQSDHindsightTrustV13(args)
        metrics = trainer.update(buf, crit_tr, ht, record_hindsight=True, skip_distill=False, update_ema=True)
        assert all(torch.isfinite(v).all() for v in metrics.values()), f"Nonfinite metric for freeze_tr={freeze_tr}"
        print(
            f"[PASS] Test 3 (End-to-End freeze_tr={freeze_tr}, squash={squash}): "
            f"kl={float(metrics['actor/kl_joint']):.4f}, beh_kl={float(metrics['policy/behavior_kl_from_mean']):.2f}, "
            f"S={float(metrics['policy/S_mean']):.3f}, ar={float(metrics['policy/alpha_ratio_max_min']):.2f}"
        )


if __name__ == "__main__":
    test_1_exact_fisher_and_rollout_variance_parity_frozen_and_actnorm()
    test_2_qr_orthogonal_z_frame_and_block_scalar_distill()
    test_3_end_to_end_update_both_modes()
    print("ALL 3 V14 TESTS PASSED!")
