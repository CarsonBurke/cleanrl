"""GPU unit tests for QSD Bayesian ZsReadout v12 (`ppo_continuous_action_qsd_perceptron_critic_v12.py`)."""
import copy
import math
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import exact_fp32_matmul
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v8 import (
    SimpleRecencyLAPBufferV8,
    exact_joint_sphere_kl_fp64,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v9 import PureSALECriticTrainerV9
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v12 import (
    Args,
    BayesianZsReadoutActorTrainerV12,
    BayesianZsReadoutAgentV12,
    BayesianZsReadoutRolloutEngineV12,
    ExactQSDHindsightTrustV12,
    JointBayesianFisherOperatorV12,
)


def _dummy_envs(obs_dim: int = 17, act_dim: int = 6):
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32),
        single_action_space=gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32),
    )


def _make_nontrivial_phi(agent: BayesianZsReadoutAgentV12, seed: int = 42, scale_w2z: float = 1.0) -> torch.Tensor:
    g = torch.Generator(device=agent.phi.device).manual_seed(seed)
    w1, b1, w2, b2, m0, tp, tr, delta = agent.layout.split(agent.phi.clone())
    h = agent.layout.hidden_dim
    w1.add_(0.2 * torch.randn(w1.shape, generator=g, device=w1.device))
    b1.add_(0.1 * torch.randn(b1.shape, generator=g, device=b1.device))
    w2[:, :h].add_(0.2 * torch.randn((h, h), generator=g, device=w2.device))
    w2[:, h:].mul_(scale_w2z).add_(0.1 * scale_w2z * torch.randn((h, agent.zs_dim), generator=g, device=w2.device))
    b2.add_(0.1 * torch.randn(b2.shape, generator=g, device=b2.device))
    m0.copy_(0.25 * torch.randn(m0.shape, generator=g, device=m0.device))
    tp.copy_(torch.tensor([15.0, 40.0, 80.0, 25.0, 60.0, 100.0], device=tp.device))
    tr.copy_(1.5 * torch.randn(tr.shape, generator=g, device=tr.device))
    delta.copy_(0.15 * torch.randn(delta.shape, generator=g, device=delta.device))
    return agent.layout.pack(w1, b1, w2, b2, m0, tp, tr, delta)


def test_1_fvp_exact_autograd_parity_and_rank_deficient_a2():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    torch.manual_seed(1)
    args = Args(compile=False, num_envs=4, num_steps=32)
    agent = BayesianZsReadoutAgentV12(_dummy_envs(), args, device)
    phi = _make_nontrivial_phi(agent, seed=7)
    agent.phi.copy_(phi)

    n = 256
    x = torch.randn(n, 17, device=device)
    with torch.no_grad(), exact_fp32_matmul():
        zs = agent.actor_encoder.zs(x)

    op = JointBayesianFisherOperatorV12(
        agent, x, zs, phi, damp=1e-3, trunk_damp_scale=True, trunk_damp_mult=2.0, freeze_theta_r=False
    )

    # 1. Exact symmetry test
    u = torch.randn(agent.layout.param_dim, dtype=torch.float64, device=device)
    v = torch.randn(agent.layout.param_dim, dtype=torch.float64, device=device)
    Fu = op.fvp(u, include_damp=False)
    Fv = op.fvp(v, include_damp=False)
    uFv = float(torch.dot(u, Fv))
    vFu = float(torch.dot(v, Fu))
    sym_err = abs(uFv - vFu) / max(abs(uFv), 1e-12)
    assert sym_err < 1e-6, f"FVP symmetry failed: {sym_err}"

    # 2. Exact FP64 autograd Fisher match across every block
    lay = agent.layout
    p_var = phi.double().detach().clone().requires_grad_(True)
    w1, b1, w2, b2, m0, tp, tr, delta = lay.split(p_var)
    x64, zs64 = x.double(), zs.double()
    h1 = torch.tanh(torch.nn.functional.linear(x64, w1, b1))
    h2 = torch.tanh(torch.nn.functional.linear(torch.cat((h1, zs64), dim=-1), w2, b2))
    h_aug = torch.cat((h2, torch.ones(x64.shape[0], 1, dtype=torch.float64, device=device)), dim=-1)
    q_feat = h_aug.square() * agent.inv_e_vec.double().unsqueeze(0)
    nu = 1.0 + torch.nn.functional.softplus(tp)
    sigma0_sq = agent.init_v0 / nu
    sigma0 = sigma0_sq.sqrt()
    alpha = torch.softmax(tr, dim=-1)
    S_val = agent.rho_min + (1.0 - agent.rho_min) * torch.nn.functional.linear(q_feat, alpha)
    v64 = sigma0_sq.unsqueeze(0) * S_val
    m64 = torch.nn.functional.linear(h_aug, m0)
    d64 = torch.einsum("nh,rah->nra", h_aug, delta) * sigma0.view(1, 1, -1)
    mo, vo, do = m64.detach(), v64.detach(), d64.detach()
    kl_m = 0.5 * ((m64 - mo).square() / v64 + vo / v64 - 1.0 + (v64 / vo).log()).sum(dim=-1).mean()
    kl_d = (0.25 / float(lay.k_orth)) * ((d64 - do).square().sum(dim=1) / v64).sum(dim=-1).mean()
    assert abs(float((kl_m + kl_d).detach())) < 1e-12
    v64_dir = v / v.norm()
    g_kl = torch.autograd.grad(kl_m + kl_d, p_var, create_graph=True)[0]
    Hv = torch.autograd.grad(torch.dot(g_kl, v64_dir), p_var)[0].detach()
    Fv_norm = op.fvp(v64_dir, include_damp=False)
    # Also verify exact IEEE-FP32 KL(0) == 0.0 under global TF32
    with torch.no_grad(), exact_fp32_matmul():
        mc0, vc0, dc0, *_ = agent.forward_law(x, phi, zs=zs)
        kl0_fp32, _, _ = exact_joint_sphere_kl_fp64(op.m_out, op.v_out, op.d_orth, mc0, vc0, dc0, lay.k_orth)
    assert float(kl0_fp32) == 0.0, f"KL(0) non-zero under exact_fp32_matmul: {float(kl0_fp32)}"

    rel_err = float((Hv - Fv_norm).norm() / Hv.norm().clamp_min(1e-12))
    # Also check per-block accuracy
    block_errs = {}
    for name, sl in zip(agent.layout.names, agent.layout.slices):
        be = float((Hv[sl] - Fv_norm[sl]).norm() / Hv[sl].norm().clamp_min(1e-12))
        block_errs[name] = be
        assert be < 2e-5, f"Block {name} Fisher mismatch: {be:.3e}"
    assert rel_err < 1e-5, f"Global Fisher mismatch: {rel_err:.3e}"

    # 3. Verify PCG converges cleanly on rank-deficient A2 (321x321) for realistic J^T g gradient
    x_pcg = torch.randn(1024, 17, device=device)
    with torch.no_grad(), exact_fp32_matmul():
        zs_pcg = agent.actor_encoder.zs(x_pcg)
    op_pcg = JointBayesianFisherOperatorV12(
        agent, x_pcg, zs_pcg, phi, damp=1e-3, trunk_damp_scale=True, trunk_damp_mult=2.0, freeze_theta_r=False
    )
    p_g = phi.detach().clone().requires_grad_(True)
    with exact_fp32_matmul():
        mg, vg, dg, *_ = agent.forward_law(x_pcg, p_g, zs=zs_pcg)
    g_real = torch.autograd.grad(
        (mg * torch.randn_like(mg)).mean() + 0.1 * (vg.log() * torch.randn_like(vg)).mean(), p_g
    )[0].detach()
    sol, iters, res = op_pcg.solve_pcg(g_real, max_iters=80, tol=1e-5, check_interval=8)
    gd = float(torch.dot(g_real.double(), sol))
    assert torch.isfinite(sol).all() and gd > 0.0 and res < 0.05, f"PCG failed: iters={iters}, res={res}, gd={gd}"
    print(f"[PASS] Test 1: sym_err={sym_err:.2e}, autograd_rel_err={rel_err:.2e}, max_block_err={max(block_errs.values()):.2e}, pcg={iters}({res:.2e})")


def test_2_balanced_block_orthogonal_w2_init():
    device = torch.device("cuda")
    torch.manual_seed(1)
    args = Args(compile=False)
    agent = BayesianZsReadoutAgentV12(_dummy_envs(), args, device)
    x = torch.randn(4096, 17, device=device)
    with torch.no_grad(), exact_fp32_matmul():
        zs = agent.actor_encoder.zs(x)
        m, v, _, _, _, h1, _, _, h2, *_ = agent.forward_law(x, zs=zs)
        w1, b1, w2, b2, *_ = agent.layout.split(agent.phi)
        h = agent.layout.hidden_dim
        u2_h = h1 @ w2[:, :h].T
        u2_z = zs @ w2[:, h:].T
    std_h = float(u2_h.std())
    std_z = float(u2_z.std())
    ratio = std_z / max(std_h, 1e-8)
    e_h2_sq = float(h2.square().mean())
    sat99 = float((h2.abs() > 0.99).float().mean())
    v_sd = float(v.sqrt().mean())
    assert 0.65 <= ratio <= 1.55, f"W2 init h1/zs imbalance: std_h={std_h:.3f}, std_z={std_z:.3f}"
    assert 0.20 <= e_h2_sq <= 0.42, f"E[h2^2] out of balanced range: {e_h2_sq:.3f}"
    assert sat99 < 0.01, f"Init h2 saturation too high: {sat99:.4f}"
    assert 0.44 <= v_sd <= 0.56, f"Init v_sd off target ~0.50: {v_sd:.3f}"
    print(f"[PASS] Test 2: std_h={std_h:.3f}, std_z={std_z:.3f} (ratio={ratio:.2f}), E[h2^2]={e_h2_sq:.3f}, sat99={sat99:.4f}, v_sd={v_sd:.3f}")


def test_3_gn_distill_switch_and_post_distill_hindsight():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    torch.manual_seed(3)
    args = Args(compile=False, num_envs=4, num_steps=64, actor_val_states=128, actor_grad_chunk_size=128)
    agent = BayesianZsReadoutAgentV12(_dummy_envs(), args, device)
    phi0 = _make_nontrivial_phi(agent, seed=11, scale_w2z=2.5)
    agent.phi.copy_(phi0)
    trainer = BayesianZsReadoutActorTrainerV12(agent, args, device)

    x = torch.randn(256, 17, device=device)
    with torch.no_grad(), exact_fp32_matmul():
        zs_old = agent.actor_encoder.zs(x)
        m_old, v_old, d_old, *_ = agent.forward_law(x, phi0, zs=zs_old)
        _, _, sig0_old, _, _ = agent.variance_weights(*agent.layout.split(phi0)[5:7])
        enc_beh = tuple(p.detach().clone() for p in agent.actor_encoder.parameters())

    # 3a. Normal encoder shift (KL_before ~ 0.5..3.0) -> tau=1.0 succeeds, KL_after <= 0.008, sig0 stable
    with torch.no_grad():
        for p in agent.fixed_encoder.parameters():
            p.add_(0.0010 * torch.randn_like(p))
    switched, tau, zs_new, phi_post, kl_after, rep = trainer._distill_switch(
        x, phi0, enc_beh, zs_old, m_old, v_old, d_old, distill_limit=0.008
    )
    assert switched and abs(tau - 1.0) < 1e-9, f"Normal distill failed: switched={switched}, tau={tau}, rep={rep}"
    assert rep["zs_distill_kl_before"] > 0.1, f"Shift too small to test: {rep['zs_distill_kl_before']}"
    assert kl_after <= 0.008, f"KL_after exceeded budget: {kl_after}"
    with torch.no_grad():
        _, _, sig0_new, _, _ = agent.variance_weights(*agent.layout.split(phi_post)[5:7])
        sig_ratio = float((sig0_new / sig0_old).max())
    assert 0.95 <= sig_ratio <= 1.05, f"Distill distorted sigma0: ratio={sig_ratio:.4f}"

    # 3b. Huge shift (KL_before > zs_distill_max_kl=5.0) -> Polyak tau < 1.0 triggers cleanly
    with torch.no_grad():
        agent.phi.copy_(phi0)
        for p_a, p_b in zip(agent.actor_encoder.parameters(), enc_beh):
            p_a.copy_(p_b)
        for p_f, p_b in zip(agent.fixed_encoder.parameters(), enc_beh):
            p_f.copy_(p_b).add_(0.0030 * torch.randn_like(p_b))
    sw2, tau2, _, _, kl_after2, rep2 = trainer._distill_switch(
        x, phi0, enc_beh, zs_old, m_old, v_old, d_old, distill_limit=0.02
    )
    assert rep2["zs_distill_kl_before"] > 5.0, f"Expected huge KL_before > 5.0, got {rep2['zs_distill_kl_before']}"
    assert sw2 and tau2 < 1.0, f"Polyak halving should succeed at tau < 1.0: sw={sw2}, tau={tau2}, rep={rep2}"
    assert kl_after2 <= 0.02

    # 3c. Full actor_trainer.update() with switched=True AND record_hindsight=True -> ef/eh -> 4.00 (zero distill bias!)
    with torch.no_grad():
        agent.phi.copy_(phi0)
        for p_a, p_b in zip(agent.actor_encoder.parameters(), enc_beh):
            p_a.copy_(p_b)
        for p_f, p_b in zip(agent.fixed_encoder.parameters(), enc_beh):
            p_f.copy_(p_b).add_(0.0008 * torch.randn_like(p_b))
    buf = SimpleRecencyLAPBufferV8(2, args.num_steps, args.num_envs, 0.5, 17, 6, device)
    obs_b = torch.randn(args.num_steps, args.num_envs, 17, device=device)
    buf.add_rollout(
        obs_b,
        obs_b + 0.05 * torch.randn_like(obs_b),
        torch.tanh(torch.randn(args.num_steps, args.num_envs, 6, device=device)),
        torch.randn(args.num_steps, args.num_envs, device=device),
        torch.zeros(args.num_steps, args.num_envs, device=device),
        torch.zeros(args.num_steps, args.num_envs, device=device),
    )
    crit_tr = PureSALECriticTrainerV9(agent, buf, args, device)
    crit_tr.target_version = 1
    hindsight = ExactQSDHindsightTrustV12(args)
    hindsight.radius = 0.005
    hindsight.epsilon = 0.005
    metrics = trainer.update(buf, crit_tr, hindsight, record_hindsight=True, skip_distill=False)
    assert float(metrics["actor/zs_switch_accepted"]) == 1.0
    assert trainer.snapshot_exact_version == 1
    assert hindsight.pending is not None, "Hindsight probe was dropped!"
    ef_eh = hindsight.last_kl_ratio
    assert 3.85 <= ef_eh <= 4.15, f"Post-distill hindsight ef/eh biased: {ef_eh:.4f}"
    # Verify actor_encoder is NOT in enc_optimizer
    enc_opt_ids = {id(p) for g in crit_tr.enc_optimizer.param_groups for p in g["params"]}
    for p in agent.actor_encoder.parameters():
        assert id(p) not in enc_opt_ids, "actor_encoder leaked into enc_optimizer!"
    print(
        f"[PASS] Test 3: norm_distill={rep['zs_distill_kl_before']:.2f}->{kl_after:.5f}(sig_r={sig_ratio:.4f}), "
        f"polyak={rep2['zs_distill_kl_before']:.1f}->{kl_after2:.5f}(tau={tau2}), ef/eh={ef_eh:.4f}"
    )


def test_4_cpu_gpu_rollout_parity():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    torch.manual_seed(5)
    args = Args(compile=False, num_envs=16, num_steps=32)
    agent = BayesianZsReadoutAgentV12(_dummy_envs(), args, device)
    agent.phi.copy_(_make_nontrivial_phi(agent, seed=19))
    # Perturb actor_encoder to make sure refresh_policy_host picks up actor_encoder, not fixed_encoder
    with torch.no_grad():
        for p in agent.actor_encoder.parameters():
            p.add_(0.1 * torch.randn_like(p))
    engine = BayesianZsReadoutRolloutEngineV12(agent, args, device)
    engine.refresh_policy_host()

    x_np = np.random.default_rng(7).standard_normal((16, 17)).astype(np.float32)
    x_gpu = torch.from_numpy(x_np).to(device)
    zs_cpu = engine.compute_zs_np(x_np)
    with torch.no_grad(), exact_fp32_matmul():
        zs_gpu = agent.actor_encoder.zs(x_gpu).cpu().numpy()
        m_gpu, v_gpu, d_gpu, *_ = agent.forward_law(x_gpu, zs=agent.actor_encoder.zs(x_gpu))
    zs_err = float(np.max(np.abs(zs_cpu - zs_gpu)))
    assert zs_err < 1e-5, f"CPU/GPU zs mismatch: {zs_err}"

    # Check mean & variance exact parity for both z=0 and z_orth_env
    h1_c = np.tanh(x_np @ engine.w1_wt + engine.b1_np)
    joint_c = np.concatenate((h1_c, zs_cpu), axis=-1)
    h2_c = np.tanh(joint_c @ engine.w2_wt + engine.b2_np)
    h_aug_c = np.concatenate((h2_c, np.ones((16, 1), dtype=np.float32)), axis=-1)
    m0_cpu = h_aug_c @ engine.m0_np.T
    v_cpu = np.maximum((h_aug_c * h_aug_c) @ engine.w_eff_np.T, 1e-12)
    m_err = float(np.max(np.abs(m0_cpu - m_gpu.cpu().numpy())))
    v_err = float(np.max(np.abs(v_cpu - v_gpu.cpu().numpy())))
    assert m_err < 1e-5 and v_err < 1e-5, f"CPU/GPU mean/var mismatch: m={m_err}, v={v_err}"

    # Indexed behavior readout parity
    m_beh_cpu = np.einsum("eah,eh->ea", engine.m_env_np, h_aug_c)
    z_gpu = torch.from_numpy(engine.z_orth_env).to(device)
    m_beh_gpu = (m_gpu + (1.0 / math.sqrt(agent.layout.k_orth)) * torch.einsum("er,era->ea", z_gpu, d_gpu)).cpu().numpy()
    beh_err = float(np.max(np.abs(m_beh_cpu - m_beh_gpu)))
    assert beh_err < 1e-5, f"CPU/GPU indexed behavior mismatch: {beh_err}"
    print(f"[PASS] Test 4: zs_err={zs_err:.2e}, m_err={m_err:.2e}, v_err={v_err:.2e}, beh_err={beh_err:.2e}")


if __name__ == "__main__":
    test_1_fvp_exact_autograd_parity_and_rank_deficient_a2()
    test_2_balanced_block_orthogonal_w2_init()
    test_3_gn_distill_switch_and_post_distill_hindsight()
    test_4_cpu_gpu_rollout_parity()
    print("ALL 4 V12 TESTS PASSED!")
