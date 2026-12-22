"""Contract tests for Q-SALE delight fast v6:
1. Fused dW+Adam Critic & Encoder vs separate dW + FlatFP32GradBF16ShadowAdam (< 1e-6!)
2. Delta block-sum priority updater vs full block-sum recompute over 16 random updates
3. Zero-copy eval_twins_batched_from_terms_v6 vs fast_v2 (values + action gradients!)
4. Single-graph internal dual-stream fork/join capture & replay + graphed KL probe parity
"""
import torch

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v1 import FastAgent, precompute_critic_state_terms
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v2 import eval_twins_batched_from_terms
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import (
    FastCriticV4,
    _critic_bwd_dx_fused_kernel,
    _critic_dw_db_fused_kernel,
    _critic_fwd_fused_kernel,
    _enc_bwd_dx_fused_kernel,
    _enc_dw_db_fused_kernel,
    _enc_zs_fwd_fused_kernel,
    _enc_zsa_fwd_fused_kernel,
    _recompute_block_sums_kernel,
)
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v6 import (
    Args,
    FastActorV6,
    FastCriticV6,
    _base_validate_args,
    _critic_dw_adam_fused_kernel,
    _enc_dw_adam_fused_kernel,
    _update_priorities_delta_bsum_kernel,
    eval_twins_batched_from_terms_v6,
)
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.runtime import configure_runtime


def test_fast_v6_contracts():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    torch.manual_seed(1)

    args = _base_validate_args(Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_v6",
        total_timesteps=8000000, seed=1, env_threads=2, compile=False, rank_credit=False,
    ))
    envs = make_training_env(args, "test_v6")
    agent_v4 = FastAgent(envs, args).to(device)
    agent_v6 = FastAgent(envs, args).to(device)
    agent_v6.load_state_dict(agent_v4.state_dict())
    envs.close()

    buf4 = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent_v4.state_dim, agent_v4.action_dim, device)
    buf6 = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent_v6.state_dim, agent_v6.action_dim, device)
    for b in (buf4, buf6):
        b.size = b.capacity; b.last.fill_(b.capacity - 1)
        b.eff_priority.fill_(1.0); b.raw_priority.fill_(1.0); b.recency_weight.fill_(0.85)
    t4 = FastCriticV4(agent_v4, buf4, args, device)
    t6 = FastCriticV6(agent_v6, buf6, args, device)

    # Identical cache inputs
    t4.cached_sa_emb.normal_(); t6.cached_sa_emb.copy_(t4.cached_sa_emb)
    t4.cached_oano.normal_(); t6.cached_oano.copy_(t4.cached_oano)
    t4.cached_targets.normal_().mul_(10.0); t6.cached_targets.copy_(t4.cached_targets)
    idx = torch.randint(0, buf4.capacity, (256,), device=device, dtype=torch.int64)
    t4.crit_idx.copy_(idx); t6.crit_idx.copy_(idx)

    # 1. Fused dW+Adam Critic vs FastCriticV4 (exact FP32 master match!)
    for tr in (t4, t6):
        c = tr.agent.critic
        _critic_fwd_fused_kernel[(2, 16)](
            tr.cached_sa_emb, tr.crit_idx, tr.cached_targets,
            c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b,
            tr.sa_s, tr.p0_s, tr.d0i_s, tr.h0_s, tr.in1_s, tr.p1_s, tr.h1_s, tr.p2_s, tr.h2_s,
            tr.dpred_s, tr.td_s, tr.pred_s, tr.tgt_s, 1.0 / 256.0, 1.0,
            SA_DIM=tr.sa_dim, SA_EMB_DIM=tr.sa_emb_dim, BLOCK_B=16,
        )
        _critic_bwd_dx_fused_kernel[(2, 16)](
            c.q1_w, c.q2_w, c.q3_w,
            tr.p0_s, tr.d0i_s, tr.h0_s, tr.p1_s, tr.h1_s, tr.p2_s, tr.h2_s, tr.dpred_s,
            tr.dp2_s, tr.dp1_s, tr.dp0_s, BLOCK_B=16,
        )
    gv4 = t4.critic_opt.grad_views
    _critic_dw_db_fused_kernel[(2, 72)](
        t4.sa_s, t4.in1_s, t4.h1_s, t4.h2_s, t4.dp0_s, t4.dp1_s, t4.dp2_s, t4.dpred_s,
        gv4["q0_w"], gv4["q0_b"], gv4["q1_w"], gv4["q1_b"], gv4["q2_w"], gv4["q2_b"], gv4["q3_w"], gv4["q3_b"],
        SA_DIM=t4.sa_dim,
    )
    t4.critic_opt.step_offset(1)
    oc6 = t6.critic_opt; om6 = oc6.offsets
    _critic_dw_adam_fused_kernel[(2, 72)](
        t6.sa_s, t6.in1_s, t6.h1_s, t6.h2_s, t6.dp0_s, t6.dp1_s, t6.dp2_s, t6.dpred_s,
        oc6.master, oc6.shadow, oc6.m, oc6.v, oc6.step_t, 1, oc6.lr, oc6.beta1, oc6.beta2, oc6.eps,
        OFF_Q0W=om6["q0_w"], OFF_Q0B=om6["q0_b"], OFF_Q1W=om6["q1_w"], OFF_Q1B=om6["q1_b"],
        OFF_Q2W=om6["q2_w"], OFF_Q2B=om6["q2_b"], OFF_Q3W=om6["q3_w"], OFF_Q3B=om6["q3_b"],
        SA_DIM=t6.sa_dim,
    )
    err_c = (t4.critic_opt.master - oc6.master).abs().max().item()
    assert err_c < 1e-6, f"Critic fused dW+Adam mismatch: {err_c}"
    print(f"[PASS] 1. Fused dW+Adam Critic vs FastCriticV4: max_master_err={err_c:.2e}")

    # 2. Fused dW+Adam Encoder vs FastCriticV4 (exact FP32 master match!)
    t4.enc_seg_idx[0].copy_(idx); t6.enc_seg_idx[0].copy_(idx)
    t4.enc_cursor.zero_(); t6.enc_cursor.zero_()
    for tr in (t4, t6):
        e = tr.agent.encoder
        _enc_zs_fwd_fused_kernel[(32,)](
            tr.cached_oano, tr.enc_seg_idx, tr.enc_cursor,
            e.zs1.weight, e.zs1.bias, e.zs2.weight, e.zs2.bias, e.zs3.weight, e.zs3.bias,
            tr.obs_s, tr.ep1_s, tr.eh1_s, tr.ep2_s, tr.eh2_s, tr.ep3_s, tr.edinv_s, tr.ezso_s, tr.ezain_s, tr.ezsn_s,
            STEP_OFF=0, S_DIM=tr.s_dim, A_DIM=tr.a_dim, OANO_DIM=tr.oano_dim, ZSA_IN_DIM=tr.zsa_in_dim, BLOCK_B=16,
        )
        _enc_zsa_fwd_fused_kernel[(16,)](
            tr.ezain_s, tr.ezsn_s, e.zsa1.weight, e.zsa1.bias, e.zsa2.weight, e.zsa2.bias, e.zsa3.weight, e.zsa3.bias,
            tr.ezp1_s, tr.ezh1_s, tr.ezp2_s, tr.ezh2_s, tr.edpred_s, tr.enc_loss_acc,
            LOG_LOSS=True, A_DIM=tr.a_dim, ZSA_IN_DIM=tr.zsa_in_dim, BLOCK_B=16,
        )
        _enc_bwd_dx_fused_kernel[(16,)](
            e.zsa3.weight, e.zsa2.weight, e.zsa1.weight, e.zs3.weight, e.zs2.weight,
            tr.ezp2_s, tr.ezh2_s, tr.ezp1_s, tr.ezh1_s, tr.ep3_s, tr.edinv_s, tr.ezso_s,
            tr.ep2_s, tr.eh2_s, tr.ep1_s, tr.eh1_s, tr.edpred_s,
            tr.edzp2_s, tr.edzp1_s, tr.edp3_s, tr.edp2_s, tr.edp1_s, ZSA_IN_DIM=tr.zsa_in_dim, BLOCK_B=16,
        )
    ge4 = t4.encoder_opt.grad_views
    _enc_dw_db_fused_kernel[(88,)](
        t4.obs_s, t4.eh1_s, t4.eh2_s, t4.ezain_s, t4.ezh1_s, t4.ezh2_s,
        t4.edp1_s, t4.edp2_s, t4.edp3_s, t4.edzp1_s, t4.edzp2_s, t4.edpred_s,
        ge4["zs1.weight"], ge4["zs1.bias"], ge4["zs2.weight"], ge4["zs2.bias"],
        ge4["zs3.weight"], ge4["zs3.bias"], ge4["zsa1.weight"], ge4["zsa1.bias"],
        ge4["zsa2.weight"], ge4["zsa2.bias"], ge4["zsa3.weight"], ge4["zsa3.bias"],
        S_DIM=t4.s_dim, ZSA_IN_DIM=t4.zsa_in_dim,
    )
    t4.encoder_opt.step_offset(1)
    oe6 = t6.encoder_opt; ome6 = oe6.offsets
    _enc_dw_adam_fused_kernel[(88,)](
        t6.obs_s, t6.eh1_s, t6.eh2_s, t6.ezain_s, t6.ezh1_s, t6.ezh2_s,
        t6.edp1_s, t6.edp2_s, t6.edp3_s, t6.edzp1_s, t6.edzp2_s, t6.edpred_s,
        oe6.master, oe6.shadow, oe6.m, oe6.v, oe6.step_t, 1, oe6.lr, oe6.beta1, oe6.beta2, oe6.eps,
        OFF_ZS1W=ome6["zs1.weight"], OFF_ZS1B=ome6["zs1.bias"],
        OFF_ZS2W=ome6["zs2.weight"], OFF_ZS2B=ome6["zs2.bias"],
        OFF_ZS3W=ome6["zs3.weight"], OFF_ZS3B=ome6["zs3.bias"],
        OFF_ZSA1W=ome6["zsa1.weight"], OFF_ZSA1B=ome6["zsa1.bias"],
        OFF_ZSA2W=ome6["zsa2.weight"], OFF_ZSA2B=ome6["zsa2.bias"],
        OFF_ZSA3W=ome6["zsa3.weight"], OFF_ZSA3B=ome6["zsa3.bias"],
        S_DIM=t6.s_dim, ZSA_IN_DIM=t6.zsa_in_dim,
    )
    err_e = (t4.encoder_opt.master - oe6.master).abs().max().item()
    assert err_e < 1e-6, f"Encoder fused dW+Adam mismatch: {err_e}"
    print(f"[PASS] 2. Fused dW+Adam Encoder vs FastCriticV4: max_master_err={err_e:.2e}")

    # 3. Delta block-sum priority updater vs exact block sums over 16 random updates
    _recompute_block_sums_kernel[(t6.n_blocks,)](buf6.eff_priority, t6.block_sums, BLOCK=256)
    for _ in range(16):
        i_r = torch.randint(0, buf6.capacity, (256,), device=device, dtype=torch.int64)
        td_r = torch.rand(256, 2, device=device) * 20.0
        tgt_r = torch.randn(256, device=device) * 10.0
        _update_priorities_delta_bsum_kernel[(1,)](
            i_r, td_r, tgt_r, t6.raw_i32, t6.eff_i32, buf6.recency_weight, t6.block_sums,
            t6.running_min, t6.running_max, 1.0, 0.4, B=256,
        )
    exact_bs = buf6.eff_priority.view(t6.n_blocks, 256).sum(1)
    bs_err = (t6.block_sums - exact_bs).abs().max().item()
    assert bs_err < 1e-3, f"Delta block_sums drift: {bs_err}"
    print(f"[PASS] 3. Delta block-sum priority updater (16 steps): max_err={bs_err:.2e}")

    # 4. Zero-copy eval_twins_v6 vs fast_v2 (values + action gradients!)
    obs_q = torch.randn(1024, agent_v6.state_dim, device=device)
    _, z1, qs, qz = precompute_critic_state_terms(agent_v6.fixed_encoder, agent_v6.critic, obs_q, dtype=torch.float16)
    a1 = torch.randn(4, 1024, agent_v6.action_dim, device=device).tanh().requires_grad_(True)
    a2 = a1.detach().clone().requires_grad_(True)
    q_ref = eval_twins_batched_from_terms(agent_v6.fixed_encoder, agent_v6.critic, a1, z1, qs, qz, state_dim=agent_v6.state_dim, zs_dim=args.zs_dim, dtype=torch.float16)
    q_v6 = eval_twins_batched_from_terms_v6(agent_v6.fixed_encoder, agent_v6.critic, a2, z1, qs, qz, state_dim=agent_v6.state_dim, zs_dim=args.zs_dim, dtype=torch.float16)
    g_ref = torch.autograd.grad(q_ref.mean(), a1)[0]
    g_v6 = torch.autograd.grad(q_v6.mean(), a2)[0]
    val_err = (q_v6 - q_ref).abs().max().item()
    grad_rel = ((g_v6 - g_ref).norm() / g_ref.norm()).item()
    # Verify bit-exact FP32 parity AND tight FP16 parity (splitting 512->256+256 dot only adds 1 FP16 ULP!)
    _, z1f, qsf, qzf = precompute_critic_state_terms(agent_v6.fixed_encoder, agent_v6.critic, obs_q, dtype=torch.float32)
    a1f = a1.detach().clone().requires_grad_(True)
    a2f = a1.detach().clone().requires_grad_(True)
    qf_ref = eval_twins_batched_from_terms(agent_v6.fixed_encoder, agent_v6.critic, a1f, z1f, qsf, qzf, state_dim=agent_v6.state_dim, zs_dim=args.zs_dim, dtype=torch.float32)
    qf_v6 = eval_twins_batched_from_terms_v6(agent_v6.fixed_encoder, agent_v6.critic, a2f, z1f, qsf, qzf, state_dim=agent_v6.state_dim, zs_dim=args.zs_dim, dtype=torch.float32)
    gf_ref = torch.autograd.grad(qf_ref.mean(), a1f)[0]
    gf_v6 = torch.autograd.grad(qf_v6.mean(), a2f)[0]
    assert (qf_v6 - qf_ref).abs().max().item() < 1e-5
    assert ((gf_v6 - gf_ref).norm() / gf_ref.norm()).item() < 1e-5
    assert val_err < 2e-2 and grad_rel < 2e-2, f"eval_twins_v6 FP16 mismatch: val={val_err}, grad={grad_rel}"
    print(f"[PASS] 4. Zero-copy eval_twins_v6: FP32_grad_rel={((gf_v6-gf_ref).norm()/gf_ref.norm()).item():.2e}, FP16_val={val_err:.2e}, FP16_grad={grad_rel:.2e}")

    # 5. Single-graph internal dual-stream capture & replay + Graphed KL probe
    t6.cache_generation = 1
    t6.capture()
    t6.enc_cursor.zero_()
    t6.joint_block_graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(t6.metrics_accumulator).all().item() and torch.isfinite(t6.enc_loss_acc).item()
    print("[PASS] 5. Single-graph internal dual-stream fork/join (block=32) captured & replayed cleanly!")

    actor = FastActorV6(agent_v6, args, device)
    obs = torch.randn(args.batch_size, agent_v6.state_dim, device=device)
    act = torch.rand(args.batch_size, agent_v6.action_dim, device=device).clamp(0.05, 0.95)
    logp = torch.zeros(args.batch_size, device=device)
    actor.load_rollout(obs, act, logp, obs)
    with torch.no_grad():
        oa, ob = (x.clone() for x in actor._policy())
        actor._set_kl_reference(oa, ob)
        for s, p in zip(actor.rollback_weights, actor.parameters): s.copy_(p)
    actor.capture()
    d_f32 = torch.randn(actor.size, device=device, dtype=torch.float32) * 0.01
    actor._ls_dir.copy_(d_f32)
    kl_g = actor._candidate_kl(0.5)
    actor._ls_scale_buf.fill_(0.5)
    kl_e = float(actor.eval_kl_delta_fn(d_f32, actor._ls_scale_buf).item())
    assert abs(kl_g - kl_e) < 1e-12
    print(f"[PASS] 6. Graphed KL probe parity: diff={abs(kl_g - kl_e):.2e}")
    print("ALL FAST_V6 CONTRACT TESTS PASSED!")


if __name__ == "__main__":
    test_fast_v6_contracts()
