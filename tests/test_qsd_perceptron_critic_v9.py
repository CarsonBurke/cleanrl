import gc
import math
import time
import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import exact_fp32_matmul
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v8 import (
    SimpleRecencyLAPBufferV8,
    exact_behavior_kl_from_mean_fp64,
    exact_joint_sphere_kl_fp64,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v9 import (
    Args,
    BayesianReadoutActorTrainerV9,
    BayesianReadoutAgentV9,
    BayesianReadoutRolloutEngineV9,
    ExactQSDHindsightTrustV9,
    JointBayesianFisherOperatorV9,
    PureSALECriticTrainerV9,
    _fvp_core_v9,
    lap_huber_sum_heads,
    squash_np,
    squash_torch,
)


def _make_dummy_env():
    return gym.vector.SyncVectorEnv([lambda: gym.make("HalfCheetah-v4")])


def _cleanup_cuda(*objs):
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v9_exact_fvp_vs_autograd_hessian_all_blocks():
    """Verify FVP matches exact autograd Hessian of KL_joint to < 1e-5 across ALL blocks & cross-blocks."""
    torch.manual_seed(7)
    device = torch.device("cuda")
    env = _make_dummy_env()
    try:
        args = Args(indexed=True, compile=False)
        agent = BayesianReadoutAgentV9(env, args, device)
        lay = agent.layout
        x = torch.randn(128, agent.state_dim, device=device)

        # Test BOTH (a) init M_0 = 0 and (b) populated M_0, theta_p, theta_r, Delta_orth!
        for case_name, perturb in [("init_M0_zero", False), ("populated_all_blocks", True)]:
            phi = agent.phi.clone()
            if perturb:
                with torch.no_grad():
                    phi[lay.m0_sl].normal_(0.0, 0.3)
                    phi[lay.tp_sl].uniform_(0.5, 4.0)
                    phi[lay.tr_sl].normal_(0.0, 0.8)
                    phi[lay.delta_sl].normal_(0.0, 0.25)

            op = JointBayesianFisherOperatorV9(agent, x, phi, damp=1e-3)
            with torch.no_grad():
                m_old, v_old, d_old, *_ = agent.forward_law(x, phi)
                m_old, v_old, d_old = m_old.detach(), v_old.detach(), d_old.detach()

            def kl_of_phi(p_vec: torch.Tensor) -> torch.Tensor:
                m_c, v_c, d_c, *_ = agent.forward_law(x, p_vec)
                mo, mn = m_old.double(), m_c.double()
                vo, vn = v_old.double(), v_c.double()
                kl_m = 0.5 * ((mn - mo).square() / vn + vo / vn - 1.0 + (vn / vo).log()).sum(dim=-1).mean()
                dd = (d_c - d_old).double()
                kl_d = (0.25 / float(lay.k_orth)) * (dd.square().sum(dim=1) / vn).sum(dim=-1).mean()
                return kl_m + kl_d

            def exact_hvp(v_vec: torch.Tensor) -> torch.Tensor:
                p_var = phi.double().detach().clone().requires_grad_(True)
                # Compute KL in fp64 via fp32 forward cast? Do exact fp64 forward via finite-diff of fp64 gradient!
                # Actually compute autograd Hessian-vector product on fp64 forward!
                w1, b1, w2, b2, m0, tp, tr, delta = lay.split(p_var)
                x64 = x.double()
                h1 = torch.tanh(torch.nn.functional.linear(x64, w1, b1))
                h2 = torch.tanh(torch.nn.functional.linear(h1, w2, b2))
                h_aug = torch.cat((h2, torch.ones(x64.shape[0], 1, dtype=torch.float64, device=device)), dim=-1)
                q_feat = h_aug.square() * agent.inv_e_vec.double().unsqueeze(0)
                p = 1.0 + torch.nn.functional.softplus(tp)
                sigma0 = agent.init_s0 / p
                alpha = torch.softmax(tr, dim=-1)
                S_val = agent.rho_min + (1.0 - agent.rho_min) * torch.nn.functional.linear(q_feat, alpha)
                v_c = sigma0.square().unsqueeze(0) * S_val
                m_c = torch.nn.functional.linear(h_aug, m0)
                d_c = torch.einsum("nh,rah->nra", h_aug, delta) * sigma0.view(1, 1, -1)

                mo, vo, do = m_c.detach(), v_c.detach(), d_c.detach()
                kl_m = 0.5 * ((m_c - mo).square() / v_c + vo / v_c - 1.0 + (v_c / vo).log()).sum(dim=-1).mean()
                kl_d = (0.25 / float(lay.k_orth)) * ((d_c - do).square().sum(dim=1) / v_c).sum(dim=-1).mean()
                kl_val = kl_m + kl_d
                g1 = torch.autograd.grad(kl_val, p_var, create_graph=True)[0]
                return torch.autograd.grad(torch.dot(g1, v_vec), p_var)[0].detach()

            # Test full random vector + targeted cross-block vectors (tp+delta, tp+tr, trunk+m0)!
            probe_specs = [
                ("all", None),
                ("tp_delta", [lay.tp_sl, lay.delta_sl]),
                ("tp_tr", [lay.tp_sl, lay.tr_sl]),
                ("trunk_m0", [lay.w1_sl, lay.w2_sl, lay.m0_sl]),
            ]
            for name, sls in probe_specs:
                v = torch.randn(lay.param_dim, dtype=torch.float64, device=device)
                if sls is not None:
                    mask = torch.zeros_like(v)
                    for sl in sls:
                        mask[sl] = 1.0
                    v = v * mask
                fv = op.fvp(v, include_damp=False)
                hv = exact_hvp(v)
                rel_err = float((fv - hv).norm() / hv.norm().clamp_min(1e-12))
                assert rel_err < 1e-5, f"{case_name}/{name}: FVP vs H_KL rel_err={rel_err:.2e}"
    finally:
        env.close()
        _cleanup_cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v9_compiled_fvp_symmetry_under_global_tf32():
    """Assert compiled FVP maintains < 1e-6 symmetry even when global allow_tf32 = True, and measure speed."""
    torch.manual_seed(11)
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    env = _make_dummy_env()
    try:
        args = Args(indexed=True, compile=True)
        agent = BayesianReadoutAgentV9(env, args, device)
        lay = agent.layout
        with torch.no_grad():
            agent.phi[lay.m0_sl].normal_(0.0, 0.5)
            agent.phi[lay.tp_sl].uniform_(1.0, 5.0)
            agent.phi[lay.delta_sl].normal_(0.0, 0.3)

        x = torch.randn(2048, agent.state_dim, device=device)
        compiled_fvp = graph_compile(_fvp_core_v9)
        op = JointBayesianFisherOperatorV9(agent, x, agent.phi, damp=1e-3, fvp_fn=compiled_fvp)
        op_eager = JointBayesianFisherOperatorV9(agent, x, agent.phi, damp=1e-3, fvp_fn=_fvp_core_v9)

        u = torch.randn(lay.param_dim, dtype=torch.float64, device=device)
        v = torch.randn(lay.param_dim, dtype=torch.float64, device=device)
        # Warmup compile under exact_fp32_matmul (op.fvp wraps the call in exact_fp32_matmul)
        fu = op.fvp(u, include_damp=False)
        fv = op.fvp(v, include_damp=False)
        fu_e = op_eager.fvp(u, include_damp=False)

        sym_err = abs(float(torch.dot(u, fv) - torch.dot(fu, v))) / max(float(u.norm() * fv.norm()), 1e-12)
        parity_err = float((fu - fu_e).norm() / fu_e.norm().clamp_min(1e-12))
        assert sym_err < 1e-6, f"compiled FVP symmetry error under TF32={sym_err:.2e}"
        assert parity_err < 1e-5, f"compiled vs eager FVP parity error={parity_err:.2e}"

        # Quick timing check (non-flaky, just prints speed)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            op.fvp(v, include_damp=True)
        torch.cuda.synchronize()
        ms_per_fvp = (time.perf_counter() - t0) * 1000.0 / 20.0
        print(f"compiled FVP (N=2048): {ms_per_fvp:.3f} ms/call, sym_err={sym_err:.2e}, parity={parity_err:.2e}")
    finally:
        env.close()
        _cleanup_cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v9_closed_form_kl_and_beh_kl_invariance():
    """Verify exact closed-form KL_joint & beh_kl match MC sphere draws, and beh_kl is invariant to p_j."""
    torch.manual_seed(13)
    device = torch.device("cuda")
    env = _make_dummy_env()
    try:
        args = Args(indexed=True, compile=False)
        agent = BayesianReadoutAgentV9(env, args, device)
        lay = agent.layout
        x = torch.randn(128, agent.state_dim, device=device)

        phi1 = agent.phi.clone()
        phi1[lay.m0_sl].normal_(0.0, 0.4)
        phi1[lay.tp_sl].uniform_(0.5, 3.0)
        phi1[lay.delta_sl].normal_(0.0, 0.3)

        phi2 = phi1.clone()
        phi2[lay.m0_sl].add_(torch.randn_like(phi2[lay.m0_sl]) * 0.05)
        phi2[lay.tp_sl].add_(0.3)
        phi2[lay.delta_sl].add_(torch.randn_like(phi2[lay.delta_sl]) * 0.05)

        m1, v1, d1, *_ = agent.forward_law(x, phi1)
        m2, v2, d2, *_ = agent.forward_law(x, phi2)
        kl_j, kl_m, kl_d = exact_joint_sphere_kl_fp64(m1, v1, d1, m2, v2, d2, lay.k_orth)
        beh1 = float(exact_behavior_kl_from_mean_fp64(v1, d1, lay.k_orth))

        # Check p_j invariance of beh_kl! Multiply theta_p massively (shrinking v by ~100x) holding Delta fixed!
        phi_tight = phi1.clone()
        phi_tight[lay.tp_sl].add_(15.0)
        _, v_t, d_t, *_ = agent.forward_law(x, phi_tight)
        beh_tight = float(exact_behavior_kl_from_mean_fp64(v_t, d_t, lay.k_orth))
        assert abs(beh_tight - beh1) / max(beh1, 1e-8) < 1e-5, f"beh_kl not p-invariant: {beh1} vs {beh_tight}"

        # Monte Carlo sphere integration check (2000 draws)
        k_orth = lay.k_orth
        z_raw = torch.randn(2000, k_orth, device=device)
        z_sph = z_raw * (math.sqrt(float(k_orth)) / z_raw.norm(dim=-1, keepdim=True))
        inv_sk = 1.0 / math.sqrt(float(k_orth))
        # Exact KL(z) averaged over 2000 sphere draws
        d1_z = inv_sk * torch.einsum("sr,nra->sna", z_sph, d1).double()
        d2_z = inv_sk * torch.einsum("sr,nra->sna", z_sph, d2).double()
        m1_z = m1.double().unsqueeze(0) + d1_z
        m2_z = m2.double().unsqueeze(0) + d2_z
        kl_z_mc = (
            0.5
            * (
                (m2_z - m1_z).square() / v2.double().unsqueeze(0)
                + (v1.double() / v2.double()).unsqueeze(0)
                - 1.0
                + (v2.double() / v1.double()).log().unsqueeze(0)
            )
            .sum(dim=-1)
            .mean()
        )
        kl_joint_mc = 0.5 * kl_m + 0.5 * kl_z_mc
        assert abs(float(kl_j - kl_joint_mc)) / max(float(kl_j), 1e-8) < 2e-2

        beh_mc = (0.5 * (d1_z.square() / v1.double().unsqueeze(0)).sum(dim=-1).mean()).item()
        assert abs(beh1 - beh_mc) / max(beh1, 1e-8) < 2e-2
    finally:
        env.close()
        _cleanup_cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v9_structural_floor_and_iter1_safety():
    """Verify rho_min prevents S -> 0 singularity, and iter=1 (M_0=0, damp=1e-3) has safe trunk steps."""
    torch.manual_seed(19)
    device = torch.device("cuda")
    env = _make_dummy_env()
    try:
        args = Args(indexed=True, compile=False, rho_min=0.15)
        agent = BayesianReadoutAgentV9(env, args, device)
        lay = agent.layout
        x = torch.randn(512, agent.state_dim, device=device)

        # 1. Adversarial dead-neuron / zero-crossing floor check
        phi_dead = agent.phi.clone()
        phi_dead[lay.w2_sl].zero_()
        phi_dead[lay.b2_sl].zero_()
        phi_dead[lay.tr_sl].view(agent.action_dim, -1)[:, -1].fill_(-30.0)
        _, v_dead, _, _, S_dead, _, _, _, _, _, _, _, _, sigma0_dead, _ = agent.forward_law(x, phi_dead)
        min_expected_v = args.rho_min * sigma0_dead.square()
        assert bool((S_dead >= args.rho_min - 1e-6).all()), f"S_dead fell below rho_min: {S_dead.min()}"
        assert bool((v_dead >= min_expected_v.unsqueeze(0) - 1e-7).all())
        op_dead = JointBayesianFisherOperatorV9(agent, x, phi_dead, damp=1e-3)
        r_rand = torch.randn(lay.param_dim, dtype=torch.float64, device=device)
        pr = op_dead.precond(r_rand)
        assert torch.isfinite(pr).all() and float(torch.dot(r_rand, pr)) > 0.0

        # 2. Iter-1 safety check (M_0 = 0, both normal and pure-curvature g_m0 = 0 gradients!)
        op_init = JointBayesianFisherOperatorV9(agent, x, agent.phi, damp=1e-3)
        for mode in ("normal", "pure_curvature"):
            p_v = agent.phi.clone().requires_grad_(True)
            m, v, *_ = agent.forward_law(x, p_v)
            if mode == "normal":
                j = (m * torch.randn_like(m)).mean() - 0.2 * v.mean()
            else:
                j = -0.5 * v.mean()
            g = torch.autograd.grad(j, p_v)[0].detach()
            d64, iters, res = op_init.solve_pcg(g, max_iters=60, tol=1e-5)
            Fd = op_init.fvp(d64, include_damp=False)
            kl_q = 0.5 * float(torch.dot(d64, Fd))
            assert float(torch.dot(g.double(), d64)) > 0.0
            eta = math.sqrt(0.03 / max(kl_q, 1e-30))
            assert eta * float(d64[lay.w2_sl].norm()) < 1.0, f"{mode}: dW2 exploded!"
            assert eta * float(d64[lay.w1_sl].norm()) < 1.0, f"{mode}: dW1 exploded!"
            m_n, v_n, d_n, *_ = agent.forward_law(x, agent.phi + (eta * d64).float())
            kl_ex, _, _ = exact_joint_sphere_kl_fp64(op_init.m_out, op_init.v_out, op_init.d_orth, m_n, v_n, d_n, lay.k_orth)
            assert float(kl_ex) / 0.03 < 1.20, f"{mode}: kl_ex/kl_q = {float(kl_ex)/0.03:.2f}"
    finally:
        env.close()
        _cleanup_cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v9_full_b_kfac_precond_beats_plain_cg_late():
    """Assert Full-B K-FAC + 66x66 Cholesky is strictly SPD and beats unpreconditioned CG >= 2x at late v_sd=0.05."""
    torch.manual_seed(23)
    device = torch.device("cuda")
    env = _make_dummy_env()
    try:
        args = Args(indexed=True, compile=False)
        agent = BayesianReadoutAgentV9(env, args, device)
        lay = agent.layout
        x = torch.randn(512, agent.state_dim, device=device)

        # Simulate late training (high M0, active Delta, v_sd ~ 0.05)
        phi_late = agent.phi.clone()
        phi_late[lay.m0_sl].normal_(0.0, 0.5)
        phi_late[lay.tp_sl].fill_(16.0)  # p ~ 17 -> v_sd ~ 0.05
        phi_late[lay.tr_sl].normal_(0.0, 0.5)
        phi_late[lay.delta_sl].normal_(0.0, 0.2)

        op = JointBayesianFisherOperatorV9(agent, x, phi_late, damp=1e-3)

        # SPD check on random r
        r = torch.randn(lay.param_dim, dtype=torch.float64, device=device)
        assert float(torch.dot(r, op.precond(r))) > 0.0

        # Real objective gradient
        p_v = phi_late.clone().requires_grad_(True)
        m, v, d_o, *_ = agent.forward_law(x, p_v)
        j = (m * torch.randn_like(m)).mean() - 0.5 * v.mean() + 0.1 * (d_o * torch.randn_like(d_o)).mean()
        g = torch.autograd.grad(j, p_v)[0].detach()

        _, _, res_pcg = op.solve_pcg(g, max_iters=40, tol=1e-12, check_interval=40)

        # Plain unpreconditioned CG for 40 iters
        b64 = g.double()
        bn = float(b64.norm())
        x_cg = torch.zeros_like(b64)
        rc = b64.clone()
        pc = rc.clone()
        rs = torch.dot(rc, rc)
        for _ in range(40):
            Ap = op.fvp(pc, include_damp=True)
            a_c = rs / torch.dot(pc, Ap).clamp_min(1e-30)
            x_cg.add_(pc * a_c)
            rc.sub_(Ap * a_c)
            rs_new = torch.dot(rc, rc)
            pc = rc + (rs_new / rs.clamp_min(1e-30)) * pc
            rs = rs_new
        res_cg = float(rc.norm()) / bn
        print(f"Late v_sd=0.05 @ 40 iters: PCG res={res_pcg:.2e} vs plain CG res={res_cg:.2e}")
        assert res_pcg * 2.0 < res_cg, f"PCG ({res_pcg:.2e}) did not beat plain CG ({res_cg:.2e}) by >= 2x"
    finally:
        env.close()
        _cleanup_cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v9_end_to_end_modes_warmup_and_val_sem():
    """Verify end-to-end critic+actor+hindsight across tanh/erf, indexed/no_delta, freeze_tr, and 12,288-dof val_sem."""
    torch.manual_seed(31)
    device = torch.device("cuda")
    # Also verify erf squash parity & lap_huber sum over K
    u_test = torch.linspace(-3.0, 3.0, 11)
    assert torch.allclose(squash_torch(u_test, "erf"), torch.from_numpy(squash_np(u_test.numpy(), "erf")), atol=1e-6)
    td_test = torch.full((8, 16), 2.0)
    assert abs(float(lap_huber_sum_heads(td_test, 1.0)) - 16.0) < 1e-6  # 8 heads * 2.0

    for cfg in (
        dict(indexed=True, squash="tanh", freeze_theta_r=False),
        dict(indexed=False, squash="erf", freeze_theta_r=False),
        dict(indexed=True, squash="tanh", freeze_theta_r=True),
    ):
        env = _make_dummy_env()
        agent = critic = actor = buf = eng = hind = None
        try:
            args = Args(
                num_envs=1,
                num_steps=128,
                history_span=2,
                critic_updates_per_rollout=16,
                critic_graph_block_size=8,
                num_rounds=2,
                actor_val_states=64,
                actor_val_pairs=4,
                pcg_iters=24,
                compile=False,
                **cfg,
            )
            args.batch_size = args.num_envs * args.num_steps
            agent = BayesianReadoutAgentV9(env, args, device)
            assert float(agent.critic.td_ms) == 0.0
            eng = BayesianReadoutRolloutEngineV9(agent, args, device)
            buf = SimpleRecencyLAPBufferV8(
                args.history_span, args.num_steps, args.num_envs, 0.5, agent.state_dim, agent.action_dim, device
            )
            critic = PureSALECriticTrainerV9(agent, buf, args, device)
            actor = BayesianReadoutActorTrainerV9(agent, args, device)
            hind = ExactQSDHindsightTrustV9(args)

            # Populate 2 rollouts -> iter 1 has actor_ready=False, iter 2 has actor_ready=True
            for it in range(1, 3):
                raw_obs = torch.randn(args.num_steps, args.num_envs, agent.state_dim, device=device)
                raw_next = torch.randn_like(raw_obs)
                a_unit = torch.tanh(torch.randn(args.num_steps, args.num_envs, agent.action_dim, device=device))
                rew = torch.randn(args.num_steps, args.num_envs, device=device)
                term = torch.zeros(args.num_steps, args.num_envs, device=device)
                trunc = torch.zeros(args.num_steps, args.num_envs, device=device)
                buf.add_rollout(raw_obs, raw_next, a_unit, rew, term, trunc)

                actor_ready = critic.updates > 0
                if it == 1:
                    assert not actor_ready
                else:
                    assert actor_ready
                phi_before = agent.phi.clone()
                for rnd in range(args.num_rounds):
                    critic.train_round(8)
                    last_round = rnd == (args.num_rounds - 1)
                    if last_round:
                        hind.update(actor._eval_mv_heads, critic.obs_mean, critic.obs_std)
                    if actor_ready:
                        m = actor.update(buf, critic, hind, record_hindsight=last_round)
                        assert all(torch.isfinite(v).all() for v in m.values())
                        assert float(m["actor/val_sem"]) >= 0.0
                if it == 1:
                    assert torch.equal(agent.phi, phi_before)
                else:
                    assert not torch.equal(agent.phi, phi_before)
                    if cfg["freeze_theta_r"]:
                        assert torch.equal(agent.phi[agent.layout.tr_sl], phi_before[agent.layout.tr_sl])
        finally:
            env.close()
            _cleanup_cuda(agent, critic, actor, buf, eng, hind)
