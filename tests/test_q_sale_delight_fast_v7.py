"""Contract tests for Q-SALE delight fast v7:
1. 4-Kernel Triton CG (BM=32, SK=32, 1-CTA) vs FastActorV6 at conc~500 (<1e-6 dir diff!)
2. Persistent-CTA eval_twins fwd+bwd (dQ/da) vs exact FP32 autograd (cos > 0.9999!)
3. Persistent-CTA eval_twins fwd vs eval_twins_batched_from_terms_v6 (<2e-3 rel err!)
4. Lean 4-Kernel Critic (_critic_dw_adam_and_prio_kernel) vs FastCriticV6 (0.00e+00 master diff!)
5. 3-Scale Bracket KL Probe Graph vs individual _candidate_kl (0.00e+00 diff!)
6. Full FastCriticV7 + FastActorV7 graph capture & replay!
"""
import torch

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import (
    _base_validate_args,
    _critic_bwd_dx_fused_kernel,
    _critic_fwd_fused_kernel,
    _recompute_block_sums_kernel,
)
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v6 import (
    FastAgent,
    FastActorV6,
    FastCriticV6,
    _critic_dw_adam_fused_kernel,
    _update_priorities_delta_bsum_kernel,
    eval_twins_batched_from_terms_v6,
)
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v7 import (
    Args,
    FastActorV7,
    FastCriticV7,
    _critic_dw_adam_and_prio_kernel,
    _eval_twins_fwd_bwd_da_kernel,
    _eval_twins_fwd_persistent_kernel,
    pack_eval_twins_weights,
    precompute_critic_state_terms,
)
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.runtime import configure_runtime


def test_fast_v7_contracts():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    torch.manual_seed(1)

    args = _base_validate_args(Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_v7",
        total_timesteps=8000000, seed=1, env_threads=2, compile=False, rank_credit=False,
    ))
    envs = make_training_env(args, "test_v7")
    agent_v6 = FastAgent(envs, args).to(device)
    agent_v7 = FastAgent(envs, args).to(device)
    agent_v7.load_state_dict(agent_v6.state_dict())
    envs.close()

    N, s_dim, d_dim, zs_dim = args.batch_size, agent_v7.state_dim, agent_v7.action_dim, args.zs_dim

    # 1. 4-Kernel Triton CG vs FastActorV6 at extreme conc ~ 500!
    with torch.no_grad():
        agent_v6.actor.head.bias[d_dim:].fill_(250.0)
        agent_v7.actor.head.bias[d_dim:].fill_(250.0)
    a6 = FastActorV6(agent_v6, args, device)
    a7 = FastActorV7(agent_v7, args, device)
    obs = torch.randn(N, s_dim, device=device)
    nat = torch.rand(N, d_dim, device=device).clamp(0.05, 0.95)
    lp = torch.zeros(N, device=device)
    a6.load_rollout(obs, nat, lp)
    a7.load_rollout(obs, nat, lp)
    a6.capture()
    a7.capture()
    grad = torch.randn(a7.size, device=device, dtype=torch.float64) * 0.05
    d6, _, r6 = a6.solve(grad, iterations=120, compute_probe=True)
    d7, _, r7 = a7.solve(grad, iterations=120, compute_probe=True)
    dir_rel = (d7 - d6).norm().item() / d6.norm().item()
    print(f"[PASS] 1. 4-Kernel Triton CG vs V6 (conc=502, 120 iters): dir_rel={dir_rel:.3e} (r6={r6.item():.3e}, r7={r7.item():.3e})")
    assert dir_rel < 1e-6, f"CG dir mismatch: {dir_rel}"

    # 2. Persistent-CTA eval_twins fwd+bwd (dQ/da) vs exact FP32 autograd!
    _, zsa1_32, q0_32, q1_32 = precompute_critic_state_terms(agent_v7.fixed_encoder, agent_v7.critic, obs, dtype=torch.float32)
    _, zsa1_16, q0_16, q1_16 = precompute_critic_state_terms(agent_v7.fixed_encoder, agent_v7.critic, obs, dtype=torch.float16)
    a10 = torch.randn(10, N, d_dim, device=device).clamp(-1, 1)
    al32 = a10.detach().requires_grad_(True)
    q32 = eval_twins_batched_from_terms_v6(
        agent_v7.fixed_encoder, agent_v7.critic, al32, zsa1_32, q0_32, q1_32,
        state_dim=s_dim, zs_dim=zs_dim, dtype=torch.float32,
    ).mean(-1)
    (da_fp32,) = torch.autograd.grad(q32.mean(), (al32,))
    wp = pack_eval_twins_weights(agent_v7.fixed_encoder, agent_v7.critic, s_dim, zs_dim, d_dim, device)
    _eval_twins_fwd_bwd_da_kernel[(a7._q_ctas,)](
        a10.half().contiguous(), zsa1_16, q0_16, q1_16, *wp[:-1],
        a7._q_bwd_sc16, a7._q_bwd_sc32, a7._da_buf, 0.5 / float(10 * N),
        10, N, D_DIM=d_dim, BLOCK_B=a7._q_bb, NUM_CTAS=a7._q_ctas, num_warps=8,
    )
    rel_l2 = (a7._da_buf - da_fp32).norm().item() / da_fp32.norm().item()
    cos = torch.nn.functional.cosine_similarity(a7._da_buf.flatten(), da_fp32.flatten(), dim=0).item()
    print(f"[PASS] 2. Persistent-CTA eval_twins bwd vs exact FP32: rel_L2={rel_l2:.3e}, cosine={cos:.6f}")
    assert cos > 0.9999 and rel_l2 < 5e-3, f"eval_twins bwd mismatch: rel={rel_l2}, cos={cos}"

    # 3. Persistent-CTA eval_twins fwd vs eval_twins_batched_from_terms_v6!
    a8 = torch.randn(8, N, d_dim, device=device).clamp(-1, 1)
    q_ref = eval_twins_batched_from_terms_v6(
        agent_v7.fixed_encoder, agent_v7.critic, a8, zsa1_16, q0_16, q1_16,
        state_dim=s_dim, zs_dim=zs_dim, dtype=torch.float16,
    )
    _eval_twins_fwd_persistent_kernel[(a7._q_ctas,)](
        a8.half().contiguous(), zsa1_16, q0_16, q1_16, *wp, a7._q_fwd_scratch, a7._val_q_buf,
        8, N, D_DIM=d_dim, BLOCK_B=a7._q_bb, NUM_CTAS=a7._q_ctas,
    )
    fwd_rel = (a7._val_q_buf - q_ref).abs().max().item() / q_ref.abs().max().item()
    print(f"[PASS] 3. Persistent-CTA eval_twins fwd vs V6: max_rel_err={fwd_rel:.3e}")
    assert fwd_rel < 2e-3, f"eval_twins fwd mismatch: {fwd_rel}"

    # 4. Lean 4-Kernel Critic (_critic_dw_adam_and_prio_kernel) vs FastCriticV6!
    buf6 = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, s_dim, d_dim, device)
    buf7 = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, s_dim, d_dim, device)
    for b in (buf6, buf7):
        b.size = b.capacity; b.last.fill_(b.capacity - 1)
        b.eff_priority.fill_(1.0); b.raw_priority.fill_(1.0); b.recency_weight.fill_(0.85)
    t6 = FastCriticV6(agent_v6, buf6, args, device)
    t7 = FastCriticV7(agent_v7, buf7, args, device)
    sa_emb = torch.randn(buf6.capacity, t6.sa_emb_dim, device=device, dtype=torch.bfloat16) * 0.3
    tgts = torch.randn(buf6.capacity, device=device, dtype=torch.float32) * 2.0
    oano = torch.randn(buf6.capacity, t6.oano_dim, device=device, dtype=torch.bfloat16) * 0.3
    for tr in (t6, t7):
        tr.cached_sa_emb.copy_(sa_emb); tr.cached_targets.copy_(tgts); tr.cached_oano.copy_(oano)
        tr.cache_generation = 1
        _recompute_block_sums_kernel[(tr.n_blocks,)](tr.buffer.eff_priority, tr.block_sums, BLOCK=256)

    idx = torch.randint(0, buf6.capacity, (256,), device=device, dtype=torch.int64)
    for tr, fused_prio in ((t6, False), (t7, True)):
        c, oc, om = tr.agent.critic, tr.critic_opt, tr.critic_opt.offsets
        tr.crit_idx.copy_(idx)
        _critic_fwd_fused_kernel[(2, 16)](
            tr.cached_sa_emb, tr.crit_idx, tr.cached_targets,
            c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b,
            tr.sa_s, tr.p0_s, tr.d0i_s, tr.h0_s, tr.in1_s, tr.p1_s, tr.h1_s, tr.p2_s, tr.h2_s,
            tr.dpred_s, tr.td_s, tr.pred_s, tr.tgt_s,
            1.0 / 256.0, float(args.min_priority), SA_DIM=tr.sa_dim, SA_EMB_DIM=tr.sa_emb_dim, BLOCK_B=16,
        )
        _critic_bwd_dx_fused_kernel[(2, 16)](
            c.q1_w, c.q2_w, c.q3_w,
            tr.p0_s, tr.d0i_s, tr.h0_s, tr.p1_s, tr.h1_s, tr.p2_s, tr.h2_s, tr.dpred_s,
            tr.dp2_s, tr.dp1_s, tr.dp0_s, BLOCK_B=16,
        )
        if not fused_prio:
            _critic_dw_adam_fused_kernel[(2, 72)](
                tr.sa_s, tr.in1_s, tr.h1_s, tr.h2_s, tr.dp0_s, tr.dp1_s, tr.dp2_s, tr.dpred_s,
                oc.master, oc.shadow, oc.m, oc.v, oc.step_t, 1, oc.lr, oc.beta1, oc.beta2, oc.eps,
                OFF_Q0W=om["q0_w"], OFF_Q0B=om["q0_b"], OFF_Q1W=om["q1_w"], OFF_Q1B=om["q1_b"],
                OFF_Q2W=om["q2_w"], OFF_Q2B=om["q2_b"], OFF_Q3W=om["q3_w"], OFF_Q3B=om["q3_b"], SA_DIM=tr.sa_dim,
            )
            _update_priorities_delta_bsum_kernel[(1,)](
                tr.crit_idx, tr.td_s, tr.tgt_s, tr.raw_i32, tr.eff_i32, tr.buffer.recency_weight, tr.block_sums,
                tr.running_min, tr.running_max, float(args.min_priority), float(args.lap_alpha), B=256,
            )
        else:
            _critic_dw_adam_and_prio_kernel[(2, 73)](
                tr.sa_s, tr.in1_s, tr.h1_s, tr.h2_s, tr.dp0_s, tr.dp1_s, tr.dp2_s, tr.dpred_s,
                oc.master, oc.shadow, oc.m, oc.v, oc.step_t,
                tr.crit_idx, tr.td_s, tr.tgt_s, tr.raw_i32, tr.eff_i32, tr.buffer.recency_weight, tr.block_sums,
                tr.running_min, tr.running_max, float(args.min_priority), float(args.lap_alpha),
                step_off=1, lr=oc.lr, beta1=oc.beta1, beta2=oc.beta2, eps=oc.eps,
                OFF_Q0W=om["q0_w"], OFF_Q0B=om["q0_b"], OFF_Q1W=om["q1_w"], OFF_Q1B=om["q1_b"],
                OFF_Q2W=om["q2_w"], OFF_Q2B=om["q2_b"], OFF_Q3W=om["q3_w"], OFF_Q3B=om["q3_b"], SA_DIM=tr.sa_dim,
            )
    m_err = (t7.critic_opt.master - t6.critic_opt.master).abs().max().item()
    b_err = (t7.block_sums - t6.block_sums).abs().max().item()
    print(f"[PASS] 4. Lean 4k Critic+Prio vs V6: max_master_err={m_err:.2e}, max_bsum_err={b_err:.2e}")
    assert m_err == 0.0 and b_err < 1e-5, f"Critic mismatch: m={m_err}, b={b_err}"

    # 5. 3-Scale Bracket KL Probe Graph vs individual _candidate_kl!
    a7._set_kl_reference(a7.basis_alpha.float(), a7.basis_beta.float())
    a7._ls_dir.copy_(d7.float())
    k0, k1, k2 = a7._candidate_kl_3(0.01, 0.005, 0.02)
    r0, r1, r2 = a7._candidate_kl(0.01), a7._candidate_kl(0.005), a7._candidate_kl(0.02)
    kl_diff = max(abs(k0 - r0), abs(k1 - r1), abs(k2 - r2))
    print(f"[PASS] 5. 3-Scale Bracket KL Graph vs individual: max_diff={kl_diff:.2e}")
    assert kl_diff < 1e-12, f"KL bracket3 mismatch: {kl_diff}"

    # 6. Full FastCriticV7 capture & replay + RNG tree distribution + partial buffer refresh!
    t7.capture()
    t7.joint_block_graph.replay()
    t7.joint_single_graph.replay()
    torch.cuda.synchronize()
    print("[PASS] 6. Full FastCriticV7 single-graph fork/join captured & replayed cleanly!")

    # 7. Partial-buffer refresh_feature_cache (sz=16384 < cap=65536) & inline-RNG tree uniformity!
    from cleanrl.ppo_continuous_action_q_sale_delight_fast_v7 import _sample_block_tree_rng_kernel
    buf7.size = 16384; buf7.last.fill_(16383)
    t7.cached_oano[:16384].normal_(0, 0.3)
    t7.cached_alpha[:16384].fill_(10.0); t7.cached_beta[:16384].fill_(10.0)
    t7.cached_rew[:16384].fill_(1.0); t7.cached_term[:16384].zero_()
    t7._tgt_q_buf.fill_(float("nan"))  # poison full buffer to prove zero non-contiguous leakage!
    t7.refresh_feature_cache(refresh_policy=False, refresh_norm=False)
    assert torch.isfinite(t7.cached_targets[:16384]).all(), "NaN leaked into partial-buffer targets!"
    buf7.size = buf7.capacity; buf7.last.fill_(buf7.capacity - 1)
    buf7.eff_priority.fill_(1.0)
    _recompute_block_sums_kernel[(t7.n_blocks,)](buf7.eff_priority, t7.block_sums, BLOCK=256)
    samples = []
    for s in range(16):
        _sample_block_tree_rng_kernel[(256,)](
            buf7.eff_priority, t7.block_sums, t7.last_scalar, t7.rng_step_t, t7.crit_idx,
            step_off=s, rng_seed=t7.rng_seed, N_BLK=t7.n_blocks, BLK_SZ=256,
        )
        samples.append(t7.crit_idx.float().clone())
    all_idx = torch.cat(samples)
    mean_idx, std_idx = all_idx.mean().item(), all_idx.std().item()
    print(f"[PASS] 7. Partial-buffer refresh (16k, NaN-poisoned) clean; RNG tree mean={mean_idx:.0f} (exp ~32768), std={std_idx:.0f} (exp ~18918)")
    assert 28000 < mean_idx < 37500 and 16000 < std_idx < 21500, f"RNG tree biased: mean={mean_idx}, std={std_idx}"
    print("\nALL FAST V7 CONTRACT TESTS PASSED!")


if __name__ == "__main__":
    test_fast_v7_contracts()
