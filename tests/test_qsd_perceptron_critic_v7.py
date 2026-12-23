import numpy as np
import pytest
import torch

from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v3 import make_training_env
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import (
    KalmanHindsightTrustV6,
    PerceptronAgentV6,
    PosteriorZeroSyncRolloutEngineV6,
    QSDPerceptronCriticTrainerV6,
    RobustRecencyLAPBufferV6,
    compute_induced_action_law,
    exact_gaussian_kl_fp64,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v7 import (
    Args,
    CompositeDPIActorTrainerV7,
    CompositeDPIFisherOperatorV7,
    exact_layer_kl_fp64,
    validate_args,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for v7 tests")


def _make_small_args(**overrides) -> Args:
    base = dict(
        env_id="HalfCheetah-v4",
        num_envs=4,
        num_steps=32,
        total_timesteps=2048,
        critic_batch_size=32,
        critic_updates_per_rollout=16,
        critic_graph_block_size=4,
        num_rounds=2,
        target_update_samples=256,
        history_span=2,
        actor_grad_states=64,
        actor_grad_pairs=1,
        actor_val_states=64,
        actor_val_pairs=1,
        particle_grad_states=64,
        pcg_iters=30,
        particle_cg_iters=20,
        compile=False,
        staggered_starts=False,
        save_model=False,
    )
    base.update(overrides)
    return validate_args(Args(**base))


def test_composite_dpi_fisher_hessian_symmetry_and_fast_pcg():
    torch.manual_seed(0)
    device = torch.device("cuda")
    args = _make_small_args(layer_kl_coef=0.15, layer_kfac_damp=0.0)
    envs = make_training_env(args, "test_v7_invariants")
    try:
        agent = PerceptronAgentV6(envs, args, device)
        x = torch.randn(256, agent.state_dim, device=device)
        op = CompositeDPIFisherOperatorV7(
            agent.layout,
            x,
            agent.mu,
            agent.sigma_node,
            layer_kl_coef=0.15,
            layer_kfac_damp=0.0,
            rel_damp=1e-3,
            kl_jitter=1e-6,
        )

        # 1. Exact symmetry of composite operator F_total = F_act + c_layer * F_layer
        u = torch.randn(agent.layout.param_dim, 2, dtype=torch.float64, device=device)
        v = torch.randn(agent.layout.param_dim, 2, dtype=torch.float64, device=device)
        Fv = op.fvp_batch(v, include_damp=False)
        Fu = op.fvp_batch(u, include_damp=False)
        rel_sym = ((u * Fv).sum(0) - (v * Fu).sum(0)).abs() / (u.norm(dim=0) * Fv.norm(dim=0))
        assert float(rel_sym.max()) < 1e-6

        # 2. Exact finite-difference Hessian match against KL_act + c_layer * KL_layer!
        d = torch.randn(agent.layout.param_dim, dtype=torch.float64, device=device)
        d = d / d.norm()
        eps = 1e-4
        kl_quad = 0.5 * (eps * eps) * float((d * op.fvp_batch(d.unsqueeze(1), include_damp=False)[:, 0]).sum())
        mu_p = agent.mu + (eps * d).float()
        u_p, _ = compute_induced_action_law(agent.layout, x, mu_p, agent.sigma_node, kl_jitter=1e-6)
        kl_a = float(exact_gaussian_kl_fp64(op.u3, op.sig, u_p, op.sig, jitter=0.0))
        kl_l = float(exact_layer_kl_fp64(agent.layout, x, agent.mu, agent.sigma_node, mu_p, agent.sigma_node))
        kl_fd = kl_a + 0.15 * kl_l
        rel_err = abs(kl_quad - kl_fd) / max(kl_fd, 1e-12)
        assert rel_err < 1e-3, f"Composite KL Hessian mismatch: quad={kl_quad} fd={kl_fd} rel={rel_err}"

        # 3. Full-rank fast PCG convergence EVEN ON RANDOM VECTORS (zero nullspace!)
        op_d = CompositeDPIFisherOperatorV7(
            agent.layout, x, agent.mu, agent.sigma_node, layer_kl_coef=0.15, layer_kfac_damp=0.05
        )
        g_rand = torch.randn(agent.layout.param_dim, 2, dtype=torch.float64, device=device)
        sol, iters, rel_res = op_d.solve_pcg_batch(g_rand, max_iters=30, tol=1e-4)
        true_res = float((g_rand - op_d.fvp_batch(sol, include_damp=True)).norm() / g_rand.norm())
        assert true_res < 1e-3, f"Composite PCG slow/failed: iters={iters} rel_res={rel_res} true_res={true_res}"

        # 4. Pooled8 F_ls exact sum == 12.0
        F_p8 = op_d.build_log_sigma_fisher(agent.sigma_param_index, agent.log_sigma_param.numel())
        assert F_p8.shape == (8, 8)
        assert abs(float(F_p8.sum()) - 2.0 * agent.action_dim) < 1e-2
    finally:
        envs.close()


@pytest.mark.parametrize(
    "particle_mode,trace_lambda",
    [
        ("none", 0.0),
        ("anchored", 0.0),
        ("anchored", 0.90),
        ("persistent", 0.0),
    ],
)
def test_v7_end_to_end_smoke_all_modes(particle_mode, trace_lambda):
    torch.manual_seed(3)
    np.random.seed(3)
    device = torch.device("cuda")
    args = _make_small_args(particle_mode=particle_mode, trace_lambda=trace_lambda)
    envs = make_training_env(args, f"test_v7_{particle_mode}_{trace_lambda}")
    try:
        agent = PerceptronAgentV6(envs, args, device)
        rollout = PosteriorZeroSyncRolloutEngineV6(agent, args, device)
        buf = RobustRecencyLAPBufferV6(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            agent.state_dim,
            agent.layout.act_total_dim,
            agent.action_dim,
            device,
        )
        critic = QSDPerceptronCriticTrainerV6(agent, buf, args, device)
        actor = CompositeDPIActorTrainerV7(agent, args, device)
        hindsight = KalmanHindsightTrustV6(args)

        raw_obs, _ = envs.reset(seed=args.seed)
        raw_obs = np.asarray(raw_obs, dtype=np.float32)
        prev_done = np.zeros(args.num_envs, dtype=np.float32)

        for it in range(2):
            rollout.begin_rollout()
            obs_b = np.empty((args.num_steps, args.num_envs, agent.state_dim), dtype=np.float32)
            nxt_b = np.empty_like(obs_b)
            rew_b = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
            trm_b = np.empty_like(rew_b)
            trn_b = np.empty_like(rew_b)
            for t in range(args.num_steps):
                obs_b[t] = raw_obs
                act = rollout.step_act(t, raw_obs, prev_done)
                nxt, r, trm, trn, _ = envs.step(act)
                nxt_b[t] = np.asarray(nxt, dtype=np.float32)
                rew_b[t] = np.asarray(r, dtype=np.float32)
                trm_b[t] = np.asarray(trm, dtype=np.float32)
                trn_b[t] = np.asarray(trn, dtype=np.float32)
                raw_obs = nxt_b[t]
                prev_done = np.maximum(trm_b[t], trn_b[t])
            rollout.upload_rollout()
            buf.add_rollout(
                torch.as_tensor(obs_b, device=device),
                torch.as_tensor(nxt_b, device=device),
                rollout.rollout_u_exec,
                rollout.rollout_a_unit,
                torch.as_tensor(rew_b, device=device),
                torch.as_tensor(trm_b, device=device),
                torch.as_tensor(trn_b, device=device),
            )
            cm, n_upd = critic.train_round(8)
            assert n_upd == 8 and torch.isfinite(cm).all()
            am = actor.update(
                buf, critic, hindsight, run_hindsight=(it == 1), record_hindsight=True, update_particles=True
            )
            for k, v in am.items():
                assert torch.isfinite(v).all(), f"nonfinite {k}={v}"
            assert float(am["actor/kl_true"]) <= float(am["actor/delta_kl_target"]) * 1.05
    finally:
        envs.close()
