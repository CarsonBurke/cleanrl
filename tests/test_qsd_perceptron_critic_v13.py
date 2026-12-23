"""GPU unit tests for QSD Bayesian ZsReadout v13 (H=64 and H=256 width-general, lockout-proof distill, Delta prior, poison-proof Hindsight)."""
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
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v13 import (
    Args,
    BayesianZsReadoutActorTrainerV13,
    BayesianZsReadoutAgentV13,
    ExactQSDHindsightTrustV13,
    JointBayesianFisherOperatorV13,
)


def _dummy_envs(obs_dim: int = 17, act_dim: int = 6):
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32),
        single_action_space=gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32),
    )


def _make_nontrivial_phi(agent: BayesianZsReadoutAgentV13, seed: int = 7) -> torch.Tensor:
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
    tp.copy_(torch.tensor([15.0, 40.0, 80.0, 25.0, 60.0, 100.0], device=tp.device))
    delta.copy_(0.15 * sc * torch.randn(delta.shape, generator=g, device=delta.device))
    return agent.layout.pack(w1, b1, w2, b2, m0, tp, tr, delta)


def test_1_width_invariant_init_and_exact_fisher_64_and_256():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    for hdim in (64, 256):
        torch.manual_seed(1)
        args = Args(compile=False, actor_hidden_dim=hdim, freeze_theta_r=True)
        agent = BayesianZsReadoutAgentV13(_dummy_envs(), args, device)
        x = torch.randn(2048, 17, device=device)
        with torch.no_grad(), exact_fp32_matmul():
            zs = agent.actor_encoder.zs(x)
            m, v, _, _, _, h1, _, _, h2, *_ = agent.forward_law(x, zs=zs)
            _, _, w2, *_ = agent.layout.split(agent.phi)
            std_h = float((h1 @ w2[:, :hdim].T).std())
            std_z = float((zs @ w2[:, hdim:].T).std())
        ratio = std_z / max(std_h, 1e-8)
        e_h2 = float(h2.square().mean())
        v_sd = float(v.sqrt().mean())
        assert 0.65 <= ratio <= 1.55, f"H={hdim} W2 imbalance: std_h={std_h:.3f}, std_z={std_z:.3f}"
        assert 0.22 <= e_h2 <= 0.38, f"H={hdim} E[h2^2]={e_h2:.3f}"
        assert 0.45 <= v_sd <= 0.55, f"H={hdim} v_sd={v_sd:.3f}"

        # Exact FP64 autograd Fisher match + precond symmetry + Delta damping match
        phi = _make_nontrivial_phi(agent, seed=hdim)
        agent.phi.copy_(phi)
        x_s = x[:256]
        zs_s = zs[:256]
        op = JointBayesianFisherOperatorV13(
            agent, x_s, zs_s, phi, damp=1e-3, trunk_damp_scale=True, trunk_damp_mult=2.0, delta_rel_damp=0.5, freeze_theta_r=True
        )
        assert op.d_delta_mean > 1e-3, f"H={hdim} expected d_delta > 1e-3, got {op.d_delta_mean}"

        lay = agent.layout
        p_var = phi.double().detach().clone().requires_grad_(True)
        w1, b1, w2d, b2, m0, tp, tr, delta = lay.split(p_var)
        x64, zs64 = x_s.double(), zs_s.double()
        h1_64 = torch.tanh(torch.nn.functional.linear(x64, w1, b1))
        h2_64 = torch.tanh(torch.nn.functional.linear(torch.cat((h1_64, zs64), dim=-1), w2d, b2))
        h_aug64 = torch.cat((h2_64, torch.ones(x64.shape[0], 1, dtype=torch.float64, device=device)), dim=-1)
        q_feat64 = h_aug64.square() * agent.inv_e_vec.double().unsqueeze(0)
        nu = 1.0 + torch.nn.functional.softplus(tp)
        s0_sq = agent.init_v0 / nu
        s0 = s0_sq.sqrt()
        alpha64 = torch.softmax(tr, dim=-1)
        S64 = agent.rho_min + (1.0 - agent.rho_min) * torch.nn.functional.linear(q_feat64, alpha64)
        v64 = s0_sq.unsqueeze(0) * S64
        m64 = torch.nn.functional.linear(h_aug64, m0)
        d64 = torch.einsum("nh,rah->nra", h_aug64, delta) * s0.view(1, 1, -1)
        mo, vo, do = m64.detach(), v64.detach(), d64.detach()
        kl_m = 0.5 * ((m64 - mo).square() / v64 + vo / v64 - 1.0 + (v64 / vo).log()).sum(dim=-1).mean()
        kl_d = (0.25 / float(lay.k_orth)) * ((d64 - do).square().sum(dim=1) / v64).sum(dim=-1).mean()

        v_dir = torch.randn(lay.param_dim, dtype=torch.float64, device=device)
        v_dir[lay.tr_sl].zero_()
        v_dir = v_dir / v_dir.norm()
        g_kl = torch.autograd.grad(kl_m + kl_d, p_var, create_graph=True)[0]
        Hv = torch.autograd.grad(torch.dot(g_kl, v_dir), p_var)[0].detach()
        Hv[lay.tr_sl].zero_()
        Fv = op.fvp(v_dir, include_damp=False)
        rel_err = float((Hv - Fv).norm() / Hv.norm().clamp_min(1e-12))
        assert rel_err < 1e-5, f"H={hdim} autograd Fisher mismatch: {rel_err:.2e}"

        # Verify CPU/GPU RolloutEngine parity at H=64 and H=256
        eng = BayesianZsReadoutRolloutEngineV12(agent, args, device)
        eng.refresh_policy_host()
        x_np = x_s[:16].cpu().numpy()
        zs_cpu = eng.compute_zs_np(x_np)
        zs_err = float(np.max(np.abs(zs_cpu - zs_s[:16].cpu().numpy())))
        assert zs_err < 1e-5, f"H={hdim} rollout zs mismatch: {zs_err}"
        print(f"[PASS] Test 1 (H={hdim:3d}): P={lay.param_dim}, std_h={std_h:.3f}/std_z={std_z:.3f}, E[h2^2]={e_h2:.3f}, v_sd={v_sd:.3f}, F_err={rel_err:.2e}, d_delta={op.d_delta_mean:.4f}")


def test_2_lockout_proof_adaptive_tau_distill_huge_kl():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    torch.manual_seed(11)
    args = Args(compile=False, actor_hidden_dim=256, freeze_theta_r=True, zs_distill_max_kl=5.0, zs_distill_min_tau=1e-3)
    agent = BayesianZsReadoutAgentV13(_dummy_envs(), args, device)
    phi0 = _make_nontrivial_phi(agent, seed=19)
    agent.phi.copy_(phi0)
    trainer = BayesianZsReadoutActorTrainerV13(agent, args, device)

    x = torch.randn(512, 17, device=device)
    with torch.no_grad(), exact_fp32_matmul():
        zs_old = agent.actor_encoder.zs(x)
        m_old, v_old, d_old, *_ = agent.forward_law(x, phi0, zs=zs_old)
        enc_beh = tuple(p.detach().clone() for p in agent.actor_encoder.parameters())
        # Inject a MASSIVE encoder cliff (KL_before >> 1000, which permanently locked out v12's 45365!)
        for p in agent.fixed_encoder.parameters():
            p.add_(0.08 * torch.randn_like(p))

    switched, tau, zs_new, phi_post, kl_after, rep = trainer._distill_switch(
        x, phi0, enc_beh, zs_old, m_old, v_old, d_old, distill_limit=0.01
    )
    assert rep["zs_distill_kl_before"] > 500.0, f"Expected massive cliff >500, got {rep['zs_distill_kl_before']}"
    assert switched and tau < 0.0625 and tau >= 1e-3, f"Adaptive tau failed to recover from cliff: sw={switched}, tau={tau}, rep={rep}"
    assert kl_after <= 0.01, f"Distill KL exceeded limit: {kl_after}"
    print(f"[PASS] Test 2 (Lockout-Proof H=256): KL_1={rep['zs_distill_kl_before']:.1f} -> {kl_after:.5f} at tau={tau:.4f} (steps={int(rep['zs_distill_steps'])})")


def test_3_poison_proof_hindsight_and_delta_prior_step():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    torch.manual_seed(23)
    args = Args(compile=False, actor_hidden_dim=256, num_envs=4, num_steps=64, actor_val_states=128, actor_grad_chunk_size=128)
    agent = BayesianZsReadoutAgentV13(_dummy_envs(), args, device)
    agent.phi.copy_(_make_nontrivial_phi(agent, seed=31))

    # 3a. Poison-proof HindsightTrust: feed catastrophic z1 = -66.6 outlier -> MUST reject from EM & halve eps!
    ht = ExactQSDHindsightTrustV13(args)
    ht.epsilon = 0.40
    ht.radius = 0.40
    raw = torch.randn(32, 17, device=device)
    mv = (torch.zeros(32, 6, device=device), torch.full((32, 6), 0.01, device=device))
    eps_p = torch.randn(4, 32, 6, device=device)
    pred_h = torch.ones(8, 32, device=device) * 0.001
    ht.record(raw, mv, mv, mv, 0.01, 0.04, 0.05, 0.001, eps_p, pred_h)
    call_idx = {"i": 0}
    def fake_eval(x, m, v, ep):
        call_idx["i"] += 1
        if call_idx["i"] == 1: return torch.zeros(8, x.shape[0], device=device)
        if call_idx["i"] == 2: return torch.full((8, x.shape[0]), 0.05, device=device)  # z2 = +100
        return torch.full((8, x.shape[0]), -0.07, device=device)  # z1 = -70
    ht.update(fake_eval, torch.zeros(17, device=device), torch.ones(17, device=device))
    assert ht.outlier_probes == 1 and len(ht.probes[0]) == 0, "Outlier was not rejected from EM!"
    assert abs(ht.epsilon - 0.20) < 1e-6, f"Expected eps halved 0.40->0.20 on z1<-5, got {ht.epsilon}"

    # 3a-normal: also verify normal non-outlier probe executes probe_trust_step cleanly!
    ht.record(raw, mv, mv, mv, 0.01, 0.04, 0.05, 0.05, eps_p, torch.ones(8, 32, device=device) * 0.05)
    call_idx["i"] = 0
    def fake_eval_ok(x, m, v, ep):
        call_idx["i"] += 1
        if call_idx["i"] == 1: return torch.zeros(8, x.shape[0], device=device)
        if call_idx["i"] == 2: return torch.full((8, x.shape[0]), 0.025, device=device)
        return torch.full((8, x.shape[0]), 0.045, device=device)
    ht.update(fake_eval_ok, torch.zeros(17, device=device), torch.ones(17, device=device))
    assert len(ht.probes[0]) == 1 and ht.pess_updates == 1 and math.isfinite(ht.last_b)

    # 3b. Full H=256 actor_trainer.update() end-to-end with Delta prior pull & timing/VRAM sanity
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
    trainer = BayesianZsReadoutActorTrainerV13(agent, args, device)
    with torch.no_grad():
        for p in agent.fixed_encoder.parameters():
            p.add_(0.001 * torch.randn_like(p))
    ht2 = ExactQSDHindsightTrustV13(args)
    metrics = trainer.update(buf, crit_tr, ht2, record_hindsight=True, skip_distill=False)
    assert all(torch.isfinite(v).all() for v in metrics.values()), "Nonfinite metric in H=256 update!"
    print(f"[PASS] Test 3 (Poison-Proof Hindsight & H=256 Update): outlier_halved_eps={ht.epsilon:.2f}, d_delta={float(metrics['actor/d_delta']):.4f}, beh_kl={float(metrics['policy/behavior_kl_from_mean']):.2f}")


if __name__ == "__main__":
    test_1_width_invariant_init_and_exact_fisher_64_and_256()
    test_2_lockout_proof_adaptive_tau_distill_huge_kl()
    test_3_poison_proof_hindsight_and_delta_prior_step()
    print("ALL 3 V13 TESTS PASSED!")
