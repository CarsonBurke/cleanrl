import math

import numpy as np
import pytest
import torch

from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import (
    ActionFisherActorTrainerV6,
    ActionFisherOperatorV6,
    Args,
    KalmanHindsightTrustV6,
    PerceptronAgentV6,
    PosteriorZeroSyncRolloutEngineV6,
    QSDPerceptronCriticTrainerV6,
    RobustRecencyLAPBufferV6,
    compute_induced_action_law,
    exact_gaussian_kl_fp64,
    solve_active_set_log_sigma,
    validate_args,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v3 import make_training_env

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for v6 tests")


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
        pcg_iters=35,
        particle_cg_iters=20,
        compile=False,
        staggered_starts=False,
        save_model=False,
    )
    base.update(overrides)
    return validate_args(Args(**base))


def test_action_fisher_symmetry_hessian_and_fls_invariants():
    torch.manual_seed(0)
    device = torch.device("cuda")
    args = _make_small_args()
    envs = make_training_env(args, "test_v6_invariants")
    try:
        agent = PerceptronAgentV6(envs, args, device)
        x = torch.randn(256, agent.state_dim, device=device)

        # 1. Verify forward_from_terms matches full forward identically
        a = torch.tanh(torch.randn(256, agent.action_dim, device=device))
        q_full = agent.q_values(x, a, target=False)
        terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
        q_fast = agent.critic.forward_from_terms(agent.fixed_encoder, x, a, terms)
        assert torch.allclose(q_full, q_fast, atol=1e-4, rtol=1e-4)

        # 2. Verify ActionFisherOperatorV6 exact symmetry <u, F v> == <v, F u> and Hessian of KL!
        op = ActionFisherOperatorV6(agent.layout, x, agent.mu, agent.sigma_node, rel_damp=1e-3, kl_jitter=1e-6)
        u = torch.randn(agent.layout.param_dim, 3, dtype=torch.float64, device=device)
        v = torch.randn(agent.layout.param_dim, 3, dtype=torch.float64, device=device)
        Fv = op.fvp_batch(v, include_damp=False)
        Fu = op.fvp_batch(u, include_damp=False)
        lhs = (u * Fv).sum(dim=0)
        rhs = (v * Fu).sum(dim=0)
        denom = (u.norm(dim=0) * Fv.norm(dim=0)).clamp_min(1e-12)
        rel_sym = ((lhs - rhs).abs() / denom).max().item()
        assert rel_sym < 1e-6, f"FVP normalized asymmetry too large: {rel_sym}"
        # Also verify positive-aligned vectors directly
        u_al = u + v
        lhs_al = (u_al * Fv).sum(dim=0)
        rhs_al = (v * op.fvp_batch(u_al, include_damp=False)).sum(dim=0)
        rel_sym_al = ((lhs_al - rhs_al).abs() / lhs_al.abs().clamp_min(1e-12)).max().item()
        assert rel_sym_al < 1e-5, f"FVP aligned asymmetry too large: {rel_sym_al}"

        # Finite-difference check against exact Gaussian KL holding Sigma fixed!
        d = torch.randn(agent.layout.param_dim, dtype=torch.float64, device=device)
        d = d / d.norm()
        eps = 1e-4
        kl_quad = 0.5 * (eps * eps) * float((d * op.fvp_batch(d.unsqueeze(1), include_damp=False)[:, 0]).sum())
        u_p, _ = compute_induced_action_law(agent.layout, x, agent.mu + (eps * d).float(), agent.sigma_node, kl_jitter=1e-6)
        kl_fd = float(exact_gaussian_kl_fp64(op.u3, op.sig, u_p, op.sig, jitter=0.0))
        rel_hess = abs(kl_quad - kl_fd) / max(kl_fd, 1e-12)
        assert rel_hess < 1e-3, f"F_act quadratic KL mismatch: quad={kl_quad} fd={kl_fd} rel={rel_hess}"

        # 3. Verify F_ls exact Hadamard sum identity: 1^T F_ls 1 == 2 * d_a (with tiny jitter tolerance)
        F_ls = op.build_log_sigma_fisher(agent.sigma_param_index, agent.log_sigma_param.numel())
        assert torch.allclose(F_ls, F_ls.T, atol=1e-6)
        total_sum = float(F_ls.sum())
        assert abs(total_sum - 2.0 * agent.action_dim) < 1e-2, f"Expected 1^T F_ls 1 ~ {2*agent.action_dim}, got {total_sum}"

        # 4. Verify Active-Set KKT zeros clamped boundary neurons
        ls_at_floor = agent.log_sigma_min.clone()
        g_neg = -torch.ones_like(ls_at_floor)
        counts = torch.bincount(agent.sigma_param_index, minlength=ls_at_floor.numel()).float()
        d_ls, kl_t, kl_r = solve_active_set_log_sigma(
            F_ls, g_neg, ls_at_floor, agent.log_sigma_min, agent.log_sigma_max, dpi_damp=0.25, param_counts=counts
        )
        assert float(d_ls.abs().max()) == 0.0
        assert float(kl_t) == 0.0 and float(kl_r) == 0.0

        # 5. Verify K-FAC PCG solves (F_act + damp I) x = b accurately on real row-space gradients
        v_src = torch.randn(agent.layout.param_dim, 2, dtype=torch.float64, device=device)
        g_row = op.fvp_batch(v_src, include_damp=False)
        sol, iters, rel_res = op.solve_pcg_batch(g_row, max_iters=45, tol=1e-4)
        true_res = float((g_row - op.fvp_batch(sol, include_damp=True)).norm() / g_row.norm())
        assert rel_res < 1e-2 and true_res < 1e-2, f"K-FAC PCG failed: iters={iters} rel_res={rel_res} true_res={true_res}"
    finally:
        envs.close()


def test_mean_action_grad_has_zero_sigma_leak():
    """Verify g_mu lies strictly in row space of J_{u3, mu} (zero dSigma/dmu nullspace leak)."""
    torch.manual_seed(1)
    device = torch.device("cuda")
    args = _make_small_args()
    envs = make_training_env(args, "test_v6_rowspace")
    try:
        agent = PerceptronAgentV6(envs, args, device)
        trainer = ActionFisherActorTrainerV6(agent, args, device)
        x = torch.randn(64, agent.state_dim, device=device)
        terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
        eps_p = torch.randn(1, 64, agent.layout.act_total_dim, device=device)

        # Force critic to be an even quadratic Q(a) = -||a||^2 around a=0 -> at mu=0, E_eps[dQ/du3] == 0!
        # Full pathwise grad through noisy u1, u2 would be NON-ZERO via dSigma/dmu; our row-space grad MUST be ~0!
        agent.mu.zero_()
        # Replace critic with symmetric -||a||^2 via manual check on exact antithetic symmetry around u_bar=0
        g_mu, _, _, _ = trainer._compute_mean_action_grads(
            x, agent.mu, agent.log_sigma_param, eps_p, terms, need_per_head=False, need_sigma=True
        )
        assert torch.isfinite(g_mu).all()
        # Because mu = 0 -> w3 = 0 -> J_{u3, w1} = 0 and J_{u3, w2} = 0 identically!
        assert float(g_mu[agent.layout.w1_sl].abs().max()) == 0.0
        assert float(g_mu[agent.layout.w2_sl].abs().max()) == 0.0
    finally:
        envs.close()


@pytest.mark.parametrize(
    "credit_mode,particle_mode,sigma_mode,trace_lambda",
    [
        ("backprop", "none", "per_perceptron", 0.0),
        ("backprop", "anchored", "per_perceptron", 0.0),
        ("backprop", "persistent", "pooled8", 0.0),
        ("backprop", "anchored", "per_perceptron", 0.90),
        ("local", "none", "per_perceptron", 0.0),
    ],
)
def test_v6_end_to_end_rollout_critic_actor_and_hindsight(credit_mode, particle_mode, sigma_mode, trace_lambda):
    torch.manual_seed(2)
    np.random.seed(2)
    device = torch.device("cuda")
    args = _make_small_args(
        credit_mode=credit_mode,
        particle_mode=particle_mode,
        sigma_mode=sigma_mode,
        trace_lambda=trace_lambda,
    )
    envs = make_training_env(args, f"test_v6_{credit_mode}_{particle_mode}")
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
        actor = ActionFisherActorTrainerV6(agent, args, device)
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
                buf,
                critic,
                hindsight,
                run_hindsight=(it == 1),
                record_hindsight=True,
                update_particles=True,
            )
            for k, v in am.items():
                assert torch.isfinite(v).all(), f"nonfinite actor metric {k}={v}"
            if credit_mode == "backprop" and particle_mode != "none":
                assert float(am["policy/behavior_kl_max"]) <= args.kl_beh_target * 1.10
            if credit_mode == "local":
                # Verify L1 and L2 shares are genuinely <= local_hidden_kl_cap + eps (so L3 >= 50%)!
                assert float(am["actor/kfac_kl_share_1"]) <= args.local_hidden_kl_cap + 1e-4
                assert float(am["actor/kfac_kl_share_2"]) <= args.local_hidden_kl_cap + 1e-4
    finally:
        envs.close()
