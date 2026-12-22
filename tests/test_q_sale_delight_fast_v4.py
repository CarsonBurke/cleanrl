"""Numerical contract tests for Q-SALE delight fast v4 (Triton-fused critic, encoder, LAP tree, Adam, actor)."""
import torch
import torch.nn.functional as F

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v1 import FastAgent
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import (
    Args,
    FastActorV4,
    FastCriticV4,
    FlatFP32GradBF16ShadowAdam,
    _base_validate_args,
    _critic_bwd_dx_fused_kernel,
    _critic_dw_db_fused_kernel,
    _critic_fwd_fused_kernel,
    _enc_bwd_dx_fused_kernel,
    _enc_dw_db_fused_kernel,
    _enc_zs_fwd_fused_kernel,
    _enc_zsa_fwd_fused_kernel,
    _recompute_block_sums_kernel,
    _sample_block_tree_kernel,
    _update_priorities_and_minmax_kernel,
)
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    avg_l1_norm,
    lap_huber,
    make_training_env,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.runtime import configure_runtime


def test_fast_v4_contracts():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    torch.manual_seed(1)

    args = _base_validate_args(Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_v4",
        total_timesteps=8000000, seed=1, env_threads=2, compile=False, rank_credit=False,
    ))
    envs = make_training_env(args, "test_v4")
    agent_ref = FastAgent(envs, args).to(device)
    agent_v4 = FastAgent(envs, args).to(device)
    agent_v4.load_state_dict(agent_ref.state_dict())
    envs.close()

    # 1. 2-Level Block-Sum Tree LAP Sampler on BOTH partial (16384) and full (65536) buffers!
    cap = 65536
    for active in (16384, 49999, 65536):
        eff = torch.zeros(cap, device=device, dtype=torch.float32)
        eff[:active] = torch.rand(active, device=device) * 10.0 + 1.0
        last_t = torch.tensor(active - 1, device=device, dtype=torch.int64)
        bsums = torch.zeros(256, device=device, dtype=torch.float32)
        _recompute_block_sums_kernel[(256,)](eff, bsums, BLOCK=256)
        u = torch.rand(256, device=device)
        u[0] = 0.0
        u[1] = 0.9999999
        idx_tri = torch.empty(256, device=device, dtype=torch.int64)
        _sample_block_tree_kernel[(256,)](eff, bsums, u, last_t, idx_tri, N_BLK=256, BLK_SZ=256)
        cum64 = eff.double().cumsum(0)
        idx_ref64 = torch.minimum(torch.searchsorted(cum64, u.double() * cum64[active - 1], right=True), last_t)
        mism = int((idx_tri != idx_ref64).sum().item())
        max_d = int((idx_tri - idx_ref64).abs().max().item())
        assert max_d <= 1 and mism <= 1, f"Tree mismatch at active={active}: mism={mism}, max_d={max_d}"
    print("[PASS] 1. 2-level block-sum tree: matches FP64 cumsum+searchsorted across partial & full buffers")

    # 2. FlatFP32GradBF16ShadowAdam vs torch.optim.Adam (exact FP32 master + moments over 10 steps)
    m_ref = torch.nn.Linear(64, 32, device=device)
    m_tri = torch.nn.Linear(64, 32, device=device)
    m_tri.load_state_dict(m_ref.state_dict())
    opt_ref = torch.optim.Adam(m_ref.parameters(), lr=3e-4, betas=(0.9, 0.999), eps=1e-8)
    opt_tri = FlatFP32GradBF16ShadowAdam(m_tri, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8)
    for step in range(1, 11):
        gw = torch.randn_like(m_ref.weight)
        gb = torch.randn_like(m_ref.bias)
        m_ref.weight.grad = gw.clone()
        m_ref.bias.grad = gb.clone()
        opt_ref.step()
        opt_tri.grad_views["weight"].copy_(gw)
        opt_tri.grad_views["bias"].copy_(gb)
        opt_tri.step_offset(step)
    opt_tri.advance_step(10)
    err_w = (opt_tri.master[: m_ref.weight.numel()].view_as(m_ref.weight) - m_ref.weight).abs().max().item()
    assert err_w < 1e-6, f"Adam master mismatch: {err_w}"
    print(f"[PASS] 2. FlatFP32GradBF16ShadowAdam vs torch.optim.Adam (10 steps): max_err={err_w:.2e}")

    # 3. 7-Kernel Fused Triton Critic grads + priority + minmax vs PyTorch FP32 autograd
    buf = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent_v4.state_dim, agent_v4.action_dim, device)
    buf.size = buf.capacity; buf.last.fill_(buf.capacity - 1)
    buf.eff_priority.fill_(1.0); buf.raw_priority.fill_(1.0); buf.recency_weight.fill_(0.8)
    trainer = FastCriticV4(agent_v4, buf, args, device)
    trainer.cached_sa_emb.normal_()
    trainer.cached_oano.normal_()
    trainer.cached_targets.normal_().mul_(10.0)
    idx = torch.randint(0, cap, (256,), device=device, dtype=torch.int64)
    trainer.crit_idx.copy_(idx)

    c_ref, c_v4 = agent_ref.critic, agent_v4.critic
    with torch.no_grad():
        for pr, pv in zip(c_ref.parameters(), c_v4.parameters()):
            pr.copy_(pv.float())
    row = trainer.cached_sa_emb[idx]
    sa2 = row[:, : trainer.sa_dim].float().unsqueeze(0).expand(2, -1, -1)
    h0_r = avg_l1_norm(torch.bmm(sa2, c_ref.q0_w) + c_ref.q0_b)
    h1_r = F.elu(torch.bmm(torch.cat((h0_r, row[:, trainer.sa_dim :].float().unsqueeze(0).expand(2, -1, -1)), -1), c_ref.q1_w) + c_ref.q1_b)
    h2_r = F.elu(torch.bmm(h1_r, c_ref.q2_w) + c_ref.q2_b)
    pred_r = (torch.bmm(h2_r, c_ref.q3_w) + c_ref.q3_b).squeeze(-1).T
    loss_r = lap_huber((pred_r - trainer.cached_targets[idx, None]).abs(), 1.0)
    loss_r.backward()

    gv_c = trainer.critic_opt.grad_views
    _critic_fwd_fused_kernel[(2, 16)](
        trainer.cached_sa_emb, trainer.crit_idx, trainer.cached_targets,
        c_v4.q0_w, c_v4.q0_b, c_v4.q1_w, c_v4.q1_b, c_v4.q2_w, c_v4.q2_b, c_v4.q3_w, c_v4.q3_b,
        trainer.sa_s, trainer.p0_s, trainer.d0i_s, trainer.h0_s, trainer.in1_s,
        trainer.p1_s, trainer.h1_s, trainer.p2_s, trainer.h2_s,
        trainer.dpred_s, trainer.td_s, trainer.pred_s, trainer.tgt_s,
        1.0 / 256.0, 1.0, SA_DIM=trainer.sa_dim, SA_EMB_DIM=trainer.sa_emb_dim, BLOCK_B=16,
    )
    _critic_bwd_dx_fused_kernel[(2, 16)](
        c_v4.q1_w, c_v4.q2_w, c_v4.q3_w,
        trainer.p0_s, trainer.d0i_s, trainer.h0_s, trainer.p1_s, trainer.h1_s, trainer.p2_s, trainer.h2_s, trainer.dpred_s,
        trainer.dp2_s, trainer.dp1_s, trainer.dp0_s, BLOCK_B=16,
    )
    _critic_dw_db_fused_kernel[(2, 72)](
        trainer.sa_s, trainer.in1_s, trainer.h1_s, trainer.h2_s,
        trainer.dp0_s, trainer.dp1_s, trainer.dp2_s, trainer.dpred_s,
        gv_c["q0_w"], gv_c["q0_b"], gv_c["q1_w"], gv_c["q1_b"],
        gv_c["q2_w"], gv_c["q2_b"], gv_c["q3_w"], gv_c["q3_b"], SA_DIM=trainer.sa_dim,
    )
    max_crit_rel = 0.0
    for name, p_ref in c_ref.named_parameters():
        rel = ((gv_c[name] - p_ref.grad).norm() / p_ref.grad.norm().clamp_min(1e-12)).item()
        max_crit_rel = max(max_crit_rel, rel)
        assert rel < 1e-2, f"Critic grad mismatch on {name}: {rel}"
    _update_priorities_and_minmax_kernel[(1,)](
        trainer.crit_idx, trainer.td_s, trainer.tgt_s,
        trainer.raw_i32, trainer.eff_i32, buf.recency_weight,
        trainer.running_min, trainer.running_max, 1.0, 0.4, B=256,
    )
    assert abs(trainer.running_min.item() - trainer.tgt_s.min().item()) < 1e-6
    assert abs(trainer.running_max.item() - trainer.tgt_s.max().item()) < 1e-6
    print(f"[PASS] 3. 7-kernel Triton critic: max_rel_err={max_crit_rel:.3e}, minmax exact")

    # 4. 5-Kernel Fused Triton Encoder grads vs PyTorch FP32 autograd
    e_ref, e_v4 = agent_ref.encoder, agent_v4.encoder
    with torch.no_grad():
        for pr, pv in zip(e_ref.parameters(), e_v4.parameters()):
            pr.copy_(pv.float())
    trainer.enc_seg_idx[0].copy_(idx)
    trainer.enc_cursor.zero_()
    trainer.enc_loss_acc.zero_()
    erow = trainer.cached_oano[idx].float()
    eo, ea, eno = erow[:, :17], erow[:, 17:23], erow[:, 23:40]
    eloss_r = F.mse_loss(e_ref.zsa(e_ref.zs(eo), ea), e_ref.zs(eno).detach())
    eloss_r.backward()

    gv_e = trainer.encoder_opt.grad_views
    _enc_zs_fwd_fused_kernel[(32,)](
        trainer.cached_oano, trainer.enc_seg_idx, trainer.enc_cursor,
        e_v4.zs1.weight, e_v4.zs1.bias, e_v4.zs2.weight, e_v4.zs2.bias, e_v4.zs3.weight, e_v4.zs3.bias,
        trainer.obs_s, trainer.ep1_s, trainer.eh1_s, trainer.ep2_s, trainer.eh2_s,
        trainer.ep3_s, trainer.edinv_s, trainer.ezso_s, trainer.ezain_s, trainer.ezsn_s,
        STEP_OFF=0, S_DIM=17, A_DIM=6, OANO_DIM=40, ZSA_IN_DIM=262, BLOCK_B=16,
    )
    _enc_zsa_fwd_fused_kernel[(16,)](
        trainer.ezain_s, trainer.ezsn_s,
        e_v4.zsa1.weight, e_v4.zsa1.bias, e_v4.zsa2.weight, e_v4.zsa2.bias, e_v4.zsa3.weight, e_v4.zsa3.bias,
        trainer.ezp1_s, trainer.ezh1_s, trainer.ezp2_s, trainer.ezh2_s, trainer.edpred_s, trainer.enc_loss_acc,
        LOG_LOSS=True, A_DIM=6, ZSA_IN_DIM=262, BLOCK_B=16,
    )
    _enc_bwd_dx_fused_kernel[(16,)](
        e_v4.zsa3.weight, e_v4.zsa2.weight, e_v4.zsa1.weight, e_v4.zs3.weight, e_v4.zs2.weight,
        trainer.ezp2_s, trainer.ezh2_s, trainer.ezp1_s, trainer.ezh1_s,
        trainer.ep3_s, trainer.edinv_s, trainer.ezso_s, trainer.ep2_s, trainer.eh2_s, trainer.ep1_s, trainer.eh1_s,
        trainer.edpred_s, trainer.edzp2_s, trainer.edzp1_s, trainer.edp3_s, trainer.edp2_s, trainer.edp1_s,
        ZSA_IN_DIM=262, BLOCK_B=16,
    )
    _enc_dw_db_fused_kernel[(88,)](
        trainer.obs_s, trainer.eh1_s, trainer.eh2_s, trainer.ezain_s, trainer.ezh1_s, trainer.ezh2_s,
        trainer.edp1_s, trainer.edp2_s, trainer.edp3_s, trainer.edzp1_s, trainer.edzp2_s, trainer.edpred_s,
        gv_e["zs1.weight"], gv_e["zs1.bias"], gv_e["zs2.weight"], gv_e["zs2.bias"],
        gv_e["zs3.weight"], gv_e["zs3.bias"], gv_e["zsa1.weight"], gv_e["zsa1.bias"],
        gv_e["zsa2.weight"], gv_e["zsa2.bias"], gv_e["zsa3.weight"], gv_e["zsa3.bias"],
        S_DIM=17, ZSA_IN_DIM=262,
    )
    assert abs(trainer.enc_loss_acc.item() - eloss_r.item()) < 5e-4
    max_enc_rel = 0.0
    for name, p_ref in e_ref.named_parameters():
        rel = ((gv_e[name] - p_ref.grad).norm() / p_ref.grad.norm().clamp_min(1e-12)).item()
        max_enc_rel = max(max_enc_rel, rel)
        assert rel < 1.5e-2, f"Encoder grad mismatch on {name}: {rel}"
    print(f"[PASS] 4. 5-kernel Triton encoder: loss_err={abs(trainer.enc_loss_acc.item()-eloss_r.item()):.2e}, max_rel_err={max_enc_rel:.3e}")

    # 5. FastActorV4 solve(compute_probe=False vs True) returns bit-identical CG x!
    actor = FastActorV4(agent_v4, args, device)
    obs = torch.randn(args.batch_size, agent_v4.state_dim, device=device)
    act = torch.rand(args.batch_size, agent_v4.action_dim, device=device).clamp(0.05, 0.95)
    logp = torch.zeros(args.batch_size, device=device)
    actor.load_rollout(obs, act, logp, obs)
    actor.capture()
    g = torch.randn(actor.size, device=device, dtype=torch.float64)
    x_noprobe = actor.solve(g, 20, compute_probe=False)[0].clone()
    x_probe, _, rel = actor.solve(g, 20, compute_probe=True)
    assert torch.equal(x_noprobe, x_probe), "compute_probe=False changed CG solution!"
    assert torch.isfinite(rel).item()
    print(f"[PASS] 5. FastActorV4 CG solve (compute_probe=False exact bit-identical, rel={rel.item():.3e})")
    print("ALL FAST_V4 CONTRACT TESTS PASSED!")


if __name__ == "__main__":
    test_fast_v4_contracts()
