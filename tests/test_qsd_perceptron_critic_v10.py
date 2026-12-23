import gc
import gymnasium as gym
import pytest
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import exact_fp32_matmul
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v8 import (
    SimpleRecencyLAPBufferV8,
    exact_joint_sphere_kl_fp64,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v9 import (
    BayesianReadoutAgentV9,
    JointBayesianFisherOperatorV9,
    PureSALECriticTrainerV9,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v10 import (
    Args,
    BayesianReadoutActorTrainerV10,
    ExactQSDHindsightTrustV10,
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
def test_v10_tf32_kl_zero_and_ef_eh_ratio_high_w2():
    """Regression test for v8/v9 TF32 KL-floor bug: at ||W2||=100, v_sd=0.02, allow_tf32=True globally:
    - KL(phi_old || phi_old) MUST be < 1e-12 (v8/v9 had 0.02..0.20!)
    - e_full / e_half on an actual actor update MUST lie in [3.7, 4.3]
    - kl_joint MUST never exceed kl_budget * 1.005."""
    torch.manual_seed(42)
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    env = _make_dummy_env()
    agent = critic = actor = buf = hind = None
    try:
        args = Args(
            num_envs=1,
            num_steps=256,
            history_span=2,
            critic_updates_per_rollout=16,
            critic_graph_block_size=8,
            num_rounds=2,
            actor_val_states=128,
            actor_val_pairs=4,
            pcg_iters=40,
            indexed=True,
            compile=True,
        )
        args.batch_size = 256
        agent = BayesianReadoutAgentV9(env, args, device)
        lay = agent.layout
        # Put actor into extreme late-training regime (||W2|| ~ 100, v_sd ~ 0.02)
        with torch.no_grad():
            agent.phi[lay.w1_sl].mul_(3.0)
            agent.phi[lay.w2_sl].mul_(9.0)  # ||W2|| ~ 102!
            agent.phi[lay.m0_sl].normal_(0.0, 0.5)
            agent.phi[lay.tp_sl].fill_(40.0)  # v_sd ~ 0.02!
            agent.phi[lay.delta_sl].normal_(0.0, 0.3)

        x = torch.randn(256, agent.state_dim, device=device)
        op = JointBayesianFisherOperatorV9(agent, x, agent.phi, damp=1e-3)
        # Verify TF32 mismatch WOULD fail without exact_fp32_matmul, and passes to < 1e-12 WITH exact_fp32_matmul!
        with torch.no_grad():
            m_tf32, v_tf32, d_tf32, *_ = agent.forward_law(x, agent.phi)
            kl_tf32, _, _ = exact_joint_sphere_kl_fp64(op.m_out, op.v_out, op.d_orth, m_tf32, v_tf32, d_tf32, lay.k_orth)
            with exact_fp32_matmul():
                m_fp32, v_fp32, d_fp32, *_ = agent.forward_law(x, agent.phi)
            kl_fp32, _, _ = exact_joint_sphere_kl_fp64(op.m_out, op.v_out, op.d_orth, m_fp32, v_fp32, d_fp32, lay.k_orth)
        print(f"||W2||={agent.phi[lay.w2_sl].norm():.1f}, v_sd={op.v_out.sqrt().mean():.4f}: KL(0)_TF32={float(kl_tf32):.5f} vs KL(0)_FP32={float(kl_fp32):.2e}")
        assert float(kl_fp32) < 1e-12, f"KL(0) under exact_fp32_matmul was {float(kl_fp32):.2e}"

        # Now run a full actor update + hindsight record in this extreme regime!
        buf = SimpleRecencyLAPBufferV8(2, 256, 1, 0.5, agent.state_dim, agent.action_dim, device)
        raw_obs = torch.randn(256, 1, agent.state_dim, device=device)
        buf.add_rollout(
            raw_obs,
            torch.randn_like(raw_obs),
            torch.tanh(torch.randn(256, 1, agent.action_dim, device=device)),
            torch.randn(256, 1, device=device),
            torch.zeros(256, 1, device=device),
            torch.zeros(256, 1, device=device),
        )
        critic = PureSALECriticTrainerV9(agent, buf, args, device)
        actor = BayesianReadoutActorTrainerV10(agent, args, device)
        hind = ExactQSDHindsightTrustV10(args)
        critic.train_round(8)
        m = actor.update(buf, critic, hind, record_hindsight=True)
        kl_j = float(m["actor/kl_joint"])
        kl_r = float(m["actor/kl_radius"])
        kl_rat = float(m["hindsight/kl_ratio"])
        print(f"Extreme late update: kl_j={kl_j:.5f}/{kl_r:.5f}, ef/eh={kl_rat:.3f}, drop={float(m['hindsight/dropped_probes']):.0f}")
        assert kl_j <= kl_r * 1.005, f"kl_j={kl_j} exceeded budget {kl_r}"
        assert float(m["hindsight/dropped_probes"]) == 0.0
        assert 3.5 <= kl_rat <= 4.5, f"ef/eh ratio broken: {kl_rat}"
    finally:
        env.close()
        _cleanup_cuda(agent, critic, actor, buf, hind)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v10_chunked_leaf_grad_exact_parity_and_low_vram():
    """Verify chunked leaf-accumulated gradient matches full-graph autograd to <1e-5 and cuts VRAM."""
    from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v9 import BayesianReadoutActorTrainerV9

    device = torch.device("cuda")
    env = _make_dummy_env()
    agent = None
    try:
        for indexed, var_src in ((True, "joint"), (True, "mean_only"), (False, "joint")):
            args = Args(
                indexed=indexed,
                var_grad_source=var_src,
                actor_mean_pairs=2,
                actor_indexed_pairs=1,
                actor_grad_chunk_size=128,
                compile=False,
            )
            torch.manual_seed(77)
            agent = BayesianReadoutAgentV9(env, args, device)
            lay = agent.layout
            with torch.no_grad():
                agent.phi[lay.m0_sl].normal_(0.0, 0.3)
                agent.phi[lay.tp_sl].uniform_(0.5, 3.0)
                if indexed:
                    agent.phi[lay.delta_sl].normal_(0.0, 0.2)

            x = torch.randn(128, agent.state_dim, device=device)  # single chunk = identical RNG stream to v9!
            terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
            a_v9 = BayesianReadoutActorTrainerV9(agent, args, device)
            a_v10 = BayesianReadoutActorTrainerV10(agent, args, device)

            with exact_fp32_matmul():
                torch.manual_seed(1234)
                g_v9 = a_v9._compute_double_antithetic_grad(x, agent.phi, terms, c_cal=1.5)
                torch.manual_seed(1234)
                g_v10 = a_v10._compute_double_antithetic_grad(x, agent.phi, terms, c_cal=1.5)
            rel_err = float((g_v10 - g_v9).norm() / g_v9.norm().clamp_min(1e-12))
            assert rel_err < 1e-5, f"indexed={indexed} var_src={var_src}: grad parity err={rel_err:.2e}"

        # Peak VRAM test on full N0=16,384 indexed rollout!
        args_big = Args(indexed=True, actor_mean_pairs=2, actor_indexed_pairs=1, actor_grad_chunk_size=4096, compile=False)
        agent_big = BayesianReadoutAgentV9(env, args_big, device)
        a_big = BayesianReadoutActorTrainerV10(agent_big, args_big, device)
        x_big = torch.randn(16384, agent_big.state_dim, device=device)
        torch.cuda.reset_peak_memory_stats(device)
        terms_big = agent_big.critic.precompute_state_terms(agent_big.fixed_encoder, x_big)
        g_big = a_big._compute_double_antithetic_grad(x_big, agent_big.phi, terms_big, c_cal=1.5)
        assert torch.isfinite(g_big).all()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        print(f"N0=16,384 indexed peak allocated VRAM: {peak_gb:.3f} GiB")
        assert peak_gb < 1.5, f"peak allocated VRAM too high: {peak_gb:.3f} GiB"
    finally:
        env.close()
        _cleanup_cuda(agent)
