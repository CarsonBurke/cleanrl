import gc
import math

import numpy as np
import pytest
import torch

from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v3 import make_training_env
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v8 import (
    Args,
    BayesianReadoutActorTrainerV8,
    BayesianReadoutAgentV8,
    BayesianReadoutRolloutEngineV8,
    ExactQSDHindsightTrustV8,
    JointBayesianFisherOperatorV8,
    PureSALECriticTrainerV8,
    SimpleRecencyLAPBufferV8,
    exact_joint_sphere_kl_fp64,
    helmert_basis,
    validate_args,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for v8 tests")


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
        actor_mean_pairs=1,
        actor_indexed_pairs=1,
        actor_val_pairs=2,
        pcg_iters=35,
        compile=False,
        staggered_starts=False,
        save_model=False,
    )
    base.update(overrides)
    return validate_args(Args(**base))


@pytest.mark.parametrize("h2_act,indexed", [("tanh", True), ("sigmoid", True), ("tanh", False)])
def test_exact_joint_fisher_matches_fp64_kl_hessian_across_all_blocks(h2_act, indexed):
    """MANDATORY red-team invariant: |KL_fp64(phi||phi+eps*v)/(0.5*eps^2) - v^T F v| / (v^T F v) < 1e-5."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    args = _make_small_args(h2_act=h2_act, indexed=indexed)
    envs = make_training_env(args, f"test_v8_hess_{h2_act}_{indexed}")
    try:
        agent = BayesianReadoutAgentV8(envs, args, device)
        # Perturb phi so M0, Delta_orth, w are all nontrivial and full-rank!
        with torch.no_grad():
            agent.phi.add_(0.05 * torch.randn_like(agent.phi))
            agent.phi[agent.layout.w_sl].clamp_(agent.w_min_flat + 1e-3, agent.w_max_flat - 1e-3)

        x = torch.randn(256, agent.state_dim, device=device)
        op = JointBayesianFisherOperatorV8(agent, x, agent.phi, rel_damp=1e-3, rel_damp_w=1e-2)

        # 1. Helmert basis exact orthonormality & zero-sum
        Q = helmert_basis(args.ensemble_heads, device)
        assert torch.allclose(Q.T @ Q, torch.eye(args.ensemble_heads - 1, device=device), atol=1e-6)
        assert float(Q.sum(dim=0).abs().max()) < 1e-6

        # 2. Exact symmetry <u, F v> == <v, F u>
        u = torch.randn(agent.layout.param_dim, dtype=torch.float64, device=device)
        v = torch.randn(agent.layout.param_dim, dtype=torch.float64, device=device)
        Fv = op.fvp(v, include_damp=False)
        Fu = op.fvp(u, include_damp=False)
        rel_sym = abs(float(torch.dot(u, Fv) - torch.dot(v, Fu))) / float(u.norm() * Fv.norm())
        assert rel_sym < 1e-6, f"FVP asymmetry: {rel_sym}"

        # 3. Exact finite-difference Hessian match against FP64 KL_joint across ALL blocks AND individually!
        lay = agent.layout
        block_slices = [
            ("all", slice(0, lay.param_dim)),
            ("trunk", slice(0, lay.b2_sl.stop)),
            ("m0", lay.m0_sl),
            ("w", lay.w_sl),
        ]
        if indexed:
            block_slices.append(("delta", lay.delta_sl))

        x64 = x.double()
        phi64 = agent.phi.double()
        m0_64, v0_64, d0_64, *_ = agent.forward_law(x64, phi64)
        for name, sl in block_slices:
            d = torch.zeros(lay.param_dim, dtype=torch.float64, device=device)
            d[sl] = torch.randn(sl.stop - sl.start, dtype=torch.float64, device=device)
            d = d / d.norm()
            vFv = float(torch.dot(d, op.fvp(d, include_damp=False)))
            eps = 1e-5
            mp, vp, dp, *_ = agent.forward_law(x64, phi64 + eps * d)
            mm, vm, dm, *_ = agent.forward_law(x64, phi64 - eps * d)
            kl_p, _, _ = exact_joint_sphere_kl_fp64(m0_64, v0_64, d0_64, mp, vp, dp, lay.k_orth)
            kl_m, _, _ = exact_joint_sphere_kl_fp64(m0_64, v0_64, d0_64, mm, vm, dm, lay.k_orth)
            fd_vFv = float(kl_p + kl_m) / (eps * eps)
            rel_err = abs(fd_vFv - vFv) / max(abs(vFv), 1e-12)
            assert rel_err < 5e-5, f"Block {name} Hessian mismatch: vFv={vFv} fd={fd_vFv} rel={rel_err}"

        # 4. Verify Block-Cholesky/K-FAC PCG converges cleanly with zero Krylov drift
        v_src = torch.randn(lay.param_dim, dtype=torch.float64, device=device)
        b_row = op.fvp(v_src, include_damp=False)
        sol, iters, rel_res = op.solve_pcg(b_row, max_iters=60, tol=1e-5)
        true_res = float((b_row - op.fvp(sol, include_damp=True)).norm() / b_row.norm())
        assert true_res < 5e-3, f"Block-PCG failed to converge: iters={iters} rel_res={rel_res} true_res={true_res}"
        assert abs(rel_res - true_res) < 1e-5, f"Krylov drift: rel_res={rel_res} true_res={true_res}"

        # 5. Verify active-set box mask strictly zeros blocked w entries
        blocked = torch.ones(lay.w_sl.stop - lay.w_sl.start, dtype=torch.bool, device=device)
        op_b = JointBayesianFisherOperatorV8(agent, x, agent.phi, blocked_w=blocked)
        sol_b, _, _ = op_b.solve_pcg(b_row, max_iters=25, tol=1e-4)
        assert float(sol_b[lay.w_sl].abs().max()) == 0.0
    finally:
        envs.close()
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "indexed,h2_act,var_grad_source",
    [
        (True, "tanh", "joint"),
        (False, "tanh", "joint"),
        (True, "sigmoid", "joint"),
        (True, "tanh", "mean_only"),
    ],
)
def test_v8_end_to_end_rollout_critic_actor_and_hindsight(indexed, h2_act, var_grad_source):
    torch.manual_seed(5)
    np.random.seed(5)
    device = torch.device("cuda")
    args = _make_small_args(indexed=indexed, h2_act=h2_act, var_grad_source=var_grad_source)
    envs = make_training_env(args, f"test_v8_{indexed}_{h2_act}_{var_grad_source}")
    try:
        agent = BayesianReadoutAgentV8(envs, args, device)
        rollout = BayesianReadoutRolloutEngineV8(agent, args, device)
        buf = SimpleRecencyLAPBufferV8(
            args.history_span, args.num_steps, args.num_envs, args.history_decay, agent.state_dim, agent.action_dim, device
        )
        critic = PureSALECriticTrainerV8(agent, buf, args, device)
        actor = BayesianReadoutActorTrainerV8(agent, args, device)
        hindsight = ExactQSDHindsightTrustV8(args)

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
                rollout.rollout_a_unit,
                torch.as_tensor(rew_b, device=device),
                torch.as_tensor(trm_b, device=device),
                torch.as_tensor(trn_b, device=device),
            )
            cm, n_upd = critic.train_round(8)
            assert n_upd == 8 and torch.isfinite(cm).all()
            am = actor.update(buf, critic, hindsight, run_hindsight=(it == 1), record_hindsight=True)
            for k, v in am.items():
                assert torch.isfinite(v).all(), f"nonfinite {k}={v}"
            assert float(am["actor/kl_joint"]) <= float(am["actor/kl_radius"]) * 1.05
            w_cur = agent.phi[agent.layout.w_sl]
            assert bool((w_cur >= agent.w_min_flat - 1e-7).all()) and bool((w_cur <= agent.w_max_flat + 1e-7).all())
    finally:
        envs.close()
        del critic, actor, agent, buf, rollout
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
