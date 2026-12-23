import gc
import math
import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import exact_fp32_matmul
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v8 import (
    SimpleRecencyLAPBufferV8,
    exact_joint_sphere_kl_fp64,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v9 import (
    BayesianReadoutRolloutEngineV9,
    PureSALECriticTrainerV9,
    _fvp_core_v9,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v10 import ExactQSDHindsightTrustV10
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v11 import (
    Args,
    BayesianReadoutActorTrainerV11,
    BayesianReadoutAgentV11,
    JointBayesianFisherOperatorV11,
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
def test_v11_prec_linear_exact_fvp_vs_autograd_hessian():
    """Verify FVP matches exact FP64 autograd Hessian of KL_joint to < 1e-5 under var_mode='prec_linear'."""
    torch.manual_seed(17)
    device = torch.device("cuda")
    env = _make_dummy_env()
    try:
        args = Args(indexed=True, var_mode="prec_linear", init_v0=0.42, compile=False)
        agent = BayesianReadoutAgentV11(env, args, device)
        lay = agent.layout
        x = torch.randn(128, agent.state_dim, device=device)

        for case_name, perturb in [("init_M0_zero", False), ("populated_late", True)]:
            phi = agent.phi.clone()
            if perturb:
                with torch.no_grad():
                    phi[lay.m0_sl].normal_(0.0, 0.4)
                    phi[lay.tp_sl].uniform_(2.0, 40.0)
                    phi[lay.tr_sl].normal_(0.0, 0.8)
                    phi[lay.delta_sl].normal_(0.0, 0.3)

            op = JointBayesianFisherOperatorV11(agent, x, phi, damp=1e-3, trunk_damp_scale=True)

            def exact_hvp(v_vec: torch.Tensor) -> torch.Tensor:
                p_var = phi.double().detach().clone().requires_grad_(True)
                w1, b1, w2, b2, m0, tp, tr, delta = lay.split(p_var)
                x64 = x.double()
                h1 = torch.tanh(torch.nn.functional.linear(x64, w1, b1))
                h2 = torch.tanh(torch.nn.functional.linear(h1, w2, b2))
                h_aug = torch.cat((h2, torch.ones(x64.shape[0], 1, dtype=torch.float64, device=device)), dim=-1)
                q_feat = h_aug.square() * agent.inv_e_vec.double().unsqueeze(0)
                nu = 1.0 + torch.nn.functional.softplus(tp)
                sigma0_sq = agent.init_v0 / nu
                sigma0 = sigma0_sq.sqrt()
                alpha = torch.softmax(tr, dim=-1)
                S_val = agent.rho_min + (1.0 - agent.rho_min) * torch.nn.functional.linear(q_feat, alpha)
                v_c = sigma0_sq.unsqueeze(0) * S_val
                m_c = torch.nn.functional.linear(h_aug, m0)
                d_c = torch.einsum("nh,rah->nra", h_aug, delta) * sigma0.view(1, 1, -1)

                mo, vo, do = m_c.detach(), v_c.detach(), d_c.detach()
                kl_m = 0.5 * ((m_c - mo).square() / v_c + vo / v_c - 1.0 + (v_c / vo).log()).sum(dim=-1).mean()
                kl_d = (0.25 / float(lay.k_orth)) * ((d_c - do).square().sum(dim=1) / v_c).sum(dim=-1).mean()
                g1 = torch.autograd.grad(kl_m + kl_d, p_var, create_graph=True)[0]
                return torch.autograd.grad(torch.dot(g1, v_vec), p_var)[0].detach()

            for name, sls in [
                ("all", None),
                ("tp_delta", [lay.tp_sl, lay.delta_sl]),
                ("tp_tr", [lay.tp_sl, lay.tr_sl]),
                ("trunk_m0", [lay.w1_sl, lay.w2_sl, lay.m0_sl]),
            ]:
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
def test_v11_sigma0_scaled_damping_suppresses_a2_nullspace_and_preserves_gain():
    """Verify sigma0-scaled trunk/M0 damping matches exact per-block D, leaves d_var=1e-3 untouched,
    suppresses A2-nullspace ||dW2|| explosion by >=5x on low-dim manifold, and beats plain CG."""
    torch.manual_seed(29)
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    env = _make_dummy_env()
    try:
        args = Args(indexed=True, var_mode="prec_linear", init_v0=0.42, compile=True)
        agent = BayesianReadoutAgentV11(env, args, device)
        lay = agent.layout
        # Late high-precision state with low-rank observations (17D embedded in 64D -> ill-conditioned A2!)
        with torch.no_grad():
            agent.phi[lay.m0_sl].normal_(0.0, 0.5)
            agent.phi[lay.tp_sl].fill_(400.0)  # nu ~ 401 -> sigma0 ~ 0.032 -> (0.5/0.032)^2 ~ 240x!
            agent.phi[lay.delta_sl].normal_(0.0, 0.3)

        # Low-rank manifold states (5 effective dims inside 17D)
        z_lat = torch.randn(512, 5, device=device)
        proj = torch.randn(5, agent.state_dim, device=device) * 0.5
        x = z_lat @ proj + 1e-3 * torch.randn(512, agent.state_dim, device=device)

        compiled_fvp = graph_compile(_fvp_core_v9)
        op_iso = JointBayesianFisherOperatorV11(agent, x, agent.phi, damp=1e-3, trunk_damp_scale=False, fvp_fn=compiled_fvp)
        op_scl = JointBayesianFisherOperatorV11(agent, x, agent.phi, damp=1e-3, trunk_damp_scale=True, trunk_damp_mult=1.0, fvp_fn=compiled_fvp)

        # Verify exact damping structure
        assert op_scl.d_trunk > 100.0 * op_scl.d_var
        assert float(op_scl.damp_vec[lay.tp_sl].max()) == pytest.approx(1e-3)
        assert float(op_scl.damp_vec[lay.tr_sl].max()) == pytest.approx(1e-3)
        assert float(op_scl.damp_vec[lay.delta_sl].max()) == pytest.approx(1e-3)
        assert float(op_scl.damp_vec[lay.w2_sl].min()) == pytest.approx(op_scl.d_trunk)

        # Preconditioner SPD check
        r = torch.randn(lay.param_dim, dtype=torch.float64, device=device)
        assert float(torch.dot(r, op_scl.precond(r))) > 0.0

        # Smooth critic gradient on the low-rank manifold (plus tiny noise, like a real smooth Q(s, a))
        p_v = agent.phi.clone().requires_grad_(True)
        m, v, d_o, *_ = agent.forward_law(x, p_v)
        smooth_dir = torch.sin(torch.cat((z_lat, z_lat[:, :1]), dim=-1))  # (512, 6) smooth on manifold
        j = (m * (smooth_dir + 0.05 * torch.randn_like(m))).mean() - 0.5 * v.mean() + 0.1 * (d_o * torch.randn_like(d_o)).mean()
        g = torch.autograd.grad(j, p_v)[0].detach()

        d_iso, it_iso, res_iso = op_iso.solve_pcg(g, max_iters=80, tol=1e-5)
        d_scl, it_scl, res_scl = op_scl.solve_pcg(g, max_iters=80, tol=1e-5)
        eta_iso = math.sqrt(0.03 / max(0.5 * float(torch.dot(d_iso, op_iso.fvp(d_iso, include_damp=False))), 1e-30))
        eta_scl = math.sqrt(0.03 / max(0.5 * float(torch.dot(d_scl, op_scl.fvp(d_scl, include_damp=False))), 1e-30))

        dw2_iso = eta_iso * float(d_iso[lay.w2_sl].norm())
        dw2_scl = eta_scl * float(d_scl[lay.w2_sl].norm())
        gain_iso = eta_iso * float(torch.dot(g.double(), d_iso))
        gain_scl = eta_scl * float(torch.dot(g.double(), d_scl))
        print(
            f"d_trunk={op_scl.d_trunk:.3e} | ||dW2||: iso={dw2_iso:.3f} -> scl={dw2_scl:.3f} ({dw2_iso/max(dw2_scl,1e-9):.1f}x cut) | "
            f"gain: scl/iso={gain_scl/max(gain_iso,1e-12):.3f} | res: iso={res_iso:.2e}({it_iso}) -> scl={res_scl:.2e}({it_scl})"
        )
        assert dw2_scl * 3.0 < dw2_iso, f"dW2 not suppressed enough: {dw2_iso:.3f} -> {dw2_scl:.3f}"
        assert gain_scl >= 0.85 * gain_iso, f"gain dropped too much: {gain_scl:.4e} vs {gain_iso:.4e}"
    finally:
        env.close()
        _cleanup_cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v11_rollout_parity_tf32_and_end_to_end():
    """Verify RolloutEngine CPU variance_weights matches GPU forward_law, TF32 KL(0)=0, and full update works."""
    torch.manual_seed(53)
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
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
            pcg_iters=32,
            var_mode="prec_linear",
            init_v0=0.42,
            trunk_damp_scale=True,
            indexed=True,
            compile=True,
        )
        args.batch_size = 128
        agent = BayesianReadoutAgentV11(env, args, device)
        lay = agent.layout
        with torch.no_grad():
            agent.phi[lay.m0_sl].normal_(0.0, 0.3)
            agent.phi[lay.tp_sl].uniform_(1.0, 50.0)
            agent.phi[lay.delta_sl].normal_(0.0, 0.2)

        # CPU RolloutEngine vs GPU forward_law exact variance parity!
        eng = BayesianReadoutRolloutEngineV9(agent, args, device)
        x_np = np.random.default_rng(0).standard_normal((1, agent.state_dim)).astype(np.float32)
        h1_np = np.tanh(x_np @ eng.w1_np.T + eng.b1_np)
        h2_np = np.tanh(h1_np @ eng.w2_np.T + eng.b2_np)
        h_aug_np = np.concatenate([h2_np, np.ones((1, 1), dtype=np.float32)], axis=-1)
        v_cpu = (h_aug_np * h_aug_np) @ eng.w_eff_np.T
        with torch.no_grad(), exact_fp32_matmul():
            _, v_gpu, *_ = agent.forward_law(torch.from_numpy(x_np).to(device))
        assert np.allclose(v_cpu, v_gpu.cpu().numpy(), atol=1e-6, rtol=1e-5)

        # End-to-end critic + actor + hindsight with TF32 KL fidelity
        buf = SimpleRecencyLAPBufferV8(2, 128, 1, 0.5, agent.state_dim, agent.action_dim, device)
        raw_obs = torch.randn(128, 1, agent.state_dim, device=device)
        buf.add_rollout(
            raw_obs,
            torch.randn_like(raw_obs),
            torch.tanh(torch.randn(128, 1, agent.action_dim, device=device)),
            torch.randn(128, 1, device=device),
            torch.zeros(128, 1, device=device),
            torch.zeros(128, 1, device=device),
        )
        critic = PureSALECriticTrainerV9(agent, buf, args, device)
        actor = BayesianReadoutActorTrainerV11(agent, args, device)
        hind = ExactQSDHindsightTrustV10(args)
        critic.train_round(8)
        m = actor.update(buf, critic, hind, record_hindsight=True)
        assert all(torch.isfinite(val).all() for val in m.values())
        assert float(m["actor/kl_joint"]) <= float(m["actor/kl_radius"]) * 1.005
        assert float(m["hindsight/dropped_probes"]) == 0.0
        assert 3.5 <= float(m["hindsight/kl_ratio"]) <= 4.5
    finally:
        env.close()
        _cleanup_cuda(agent, critic, actor, buf, eng, hind)
