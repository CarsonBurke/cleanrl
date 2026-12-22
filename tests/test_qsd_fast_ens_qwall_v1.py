"""CUDA contract tests for cleanrl/ppo_continuous_action_qsd_fast_ens_qwall_v1.py."""
import copy

import gymnasium as gym
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_qsd_fast_ens_qwall_v1 import (
    Args,
    PackedQWallCritic,
    QWallActorTrainer,
    QWallAgent,
    QWallCriticTrainer,
    WeightReader,
    _avg_l1_norm_bwd,
    _elu_bwd,
    actor_forward_with_acts,
    eval_qwall_heads_from_terms,
    pack_q0_in,
    precompute_qwall_state_terms,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer


def _make_args(**overrides):
    base = dict(
        critic_input="w_act",
        w_source="hist",
        w_grad="detach",
        act_grad="detach",
        actor_width=256,
        ensemble_heads=8,
        num_envs=4,
        num_steps=64,
        history_span=4,
        critic_batch_size=256,
        fisher_chunks=2,
        compile=False,
        actor_gradient_passes=2,
        pathwise_samples=1,
        actor_validation_samples=4,
        head_draw_budget=16,
        actor_q_dtype="bf16",
    )
    base.update(overrides)
    args = Args(**base)
    args.batch_size = args.num_envs * args.num_steps
    return args


def _make_agent_and_args(**overrides):
    args = _make_args(**overrides)
    envs = gym.vector.SyncVectorEnv([lambda: gym.make("HalfCheetah-v4") for _ in range(args.num_envs)])
    try:
        device = torch.device("cuda")
        torch.manual_seed(args.seed)
        agent = QWallAgent(envs, args, device).to(device)
    finally:
        envs.close()
    return agent, args, device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_weight_reader_covers_all_params_and_zero_init_grad():
    agent, args, device = _make_agent_and_args(include_critic_weights=True, critic_weight_dim=64)
    wr = agent.weight_reader
    assert wr.actor_dim == 256
    assert wr.total_dim == 320

    # Verify exact coverage: every acting param is in exactly one group
    expected = set(id(p) for p in agent.actor.parameters()) | set(id(p) for p in agent.actor_encoder.parameters())
    grouped = [id(p) for ps in wr._acting_param_groups(agent.actor, agent.actor_encoder).values() for p in ps]
    assert len(grouped) == len(set(grouped))
    assert set(grouped) == expected

    # Zero-init layers (actor.head, actor.index.out) must produce finite, bounded gradients
    w_code = wr.encode(agent.actor, agent.actor_encoder, agent.q_critic, detach_actor=False, detach_encoder=False)
    assert w_code.shape == (320,)
    assert torch.isfinite(w_code).all()
    probe = torch.randn_like(w_code)
    loss = (w_code * probe).sum()
    grads = torch.autograd.grad(loss, list(agent.actor.parameters()))
    assert all(torch.isfinite(g).all() for g in grads)
    assert grads[4].abs().max() > 0  # head.weight gets non-zero finite gradient at exact zero init

    # Finite-difference check on one element of actor.head.weight
    p = agent.actor.head.weight
    idx = (0, 0)
    eps = 1e-3
    with torch.no_grad():
        old = p[idx].item()
        p[idx] = old + eps
        lp = (wr.encode_acting(agent.actor, agent.actor_encoder, detach_actor=True) * probe[:256]).sum().item()
        p[idx] = old - eps
        lm = (wr.encode_acting(agent.actor, agent.actor_encoder, detach_actor=True) * probe[:256]).sum().item()
        p[idx] = old
    fd = (lp - lm) / (2 * eps)
    ag = grads[4][idx].item()
    assert abs(fd - ag) < 1e-3 * (1.0 + abs(ag)), f"fd={fd} vs ag={ag}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_w_act_critic_has_no_raw_sa_and_preserves_fp32_readout():
    agent, args, device = _make_agent_and_args(critic_input="w_act", actor_width=256)
    n = 16
    s1 = torch.randn(n, agent.state_dim, device=device)
    s2 = torch.randn(n, agent.state_dim, device=device)  # completely different raw states
    zs = torch.randn(n, args.zs_dim, device=device)
    w_code = agent.weight_reader.encode_acting(agent.actor, agent.actor_encoder, detach_actor=True)
    logits, stem_h, trunk_h, _ = actor_forward_with_acts(agent.actor, s1, zs, None)
    q0 = pack_q0_in("w_act", w_code=w_code.unsqueeze(0).expand(n, -1), stem_h=stem_h, trunk_h=trunk_h, logits=logits, obs=None, action=None)

    zsa1, q1_b, q0_s = precompute_qwall_state_terms(
        agent.fixed_encoder, agent.q_critic, states=s1, zs=zs, q0_in_static=q0, mode="w_act",
        state_dim=agent.state_dim, zs_dim=args.zs_dim, dtype=torch.bfloat16,
    )
    zsa2, q1_b2, q0_s2 = precompute_qwall_state_terms(
        agent.fixed_encoder, agent.q_critic, states=s2, zs=zs, q0_in_static=q0, mode="w_act",
        state_dim=agent.state_dim, zs_dim=args.zs_dim, dtype=torch.bfloat16,
    )
    assert q0_s is None and q0_s2 is None
    assert torch.equal(q1_b, q1_b2)
    assert torch.equal(zsa1, zsa2)

    # Perturbing w_code must change Q
    q0_pert = q0.clone()
    q0_pert[:, :256] += 0.5
    _, q1_bp, _ = precompute_qwall_state_terms(
        agent.fixed_encoder, agent.q_critic, states=s1, zs=zs, q0_in_static=q0_pert, mode="w_act",
        state_dim=agent.state_dim, zs_dim=args.zs_dim, dtype=torch.bfloat16,
    )
    assert (q1_b - q1_bp).abs().max() > 1e-3

    # fp32 readout check at |Q| >= 2048
    with torch.no_grad():
        agent.q_critic.q3_b.fill_(2048.0)
    a = torch.randn(2, n, agent.action_dim, device=device).clamp(-1, 1)
    q = eval_qwall_heads_from_terms(agent.fixed_encoder, agent.q_critic, a, zsa1, q1_b, zs_dim=args.zs_dim, dtype=torch.bfloat16)
    diffs = (q[0] - q[1]).abs()
    assert q.dtype == torch.float32
    assert (diffs > 0).any() and (diffs < 0.5).any()  # sub-ULP-1 differences preserved!


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_analytical_critic_bwd_matches_autograd():
    agent, args, device = _make_agent_and_args(critic_input="w_act")
    c = agent.q_critic
    K, B = c.heads, 32
    q0_in = torch.randn(B, c.q0_in_dim, device=device, dtype=torch.float32)
    emb = torch.randn(B, 2 * args.zs_dim, device=device, dtype=torch.float32)
    tgt = torch.randn(B, device=device, dtype=torch.float32)
    min_prio = 1.0
    inv_b = 1.0 / float(B)

    # Autograd reference in fp32
    w_ref = [p.detach().float().clone().requires_grad_(True) for p in (c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b)]
    x0 = q0_in.unsqueeze(0).expand(K, -1, -1)
    p0_r = torch.bmm(x0, w_ref[0]) + w_ref[1]
    h0_r = p0_r / p0_r.abs().mean(-1, keepdim=True).clamp_min(1e-8)
    in1_r = torch.cat((h0_r, emb.unsqueeze(0).expand(K, -1, -1)), -1)
    h1_r = F.elu(torch.bmm(in1_r, w_ref[2]) + w_ref[3])
    h2_r = F.elu(torch.bmm(h1_r, w_ref[4]) + w_ref[5])
    pred_r = (torch.bmm(h2_r, w_ref[6]) + w_ref[7]).squeeze(-1).T
    diff_r = pred_r - tgt.unsqueeze(-1)
    loss_r = F.huber_loss(diff_r, torch.zeros_like(diff_r), reduction="none", delta=min_prio).sum(1).mean()
    loss_r.backward()

    # Analytical backward (same formulas as QWallCriticTrainer._critic_fwd_bwd_step, in fp32 to verify algebra exactness)
    p0 = torch.bmm(x0, w_ref[0].detach()) + w_ref[1].detach()
    d0_inv = torch.rsqrt(p0.abs().mean(-1).clamp_min(1e-8).square())
    h0 = p0 * d0_inv.unsqueeze(-1)
    in1 = torch.cat((h0, emb.unsqueeze(0).expand(K, -1, -1)), -1)
    p1 = torch.bmm(in1, w_ref[2].detach()) + w_ref[3].detach()
    h1 = F.elu(p1)
    p2 = torch.bmm(h1, w_ref[4].detach()) + w_ref[5].detach()
    h2 = F.elu(p2)
    pred = (torch.bmm(h2, w_ref[6].detach()) + w_ref[7].detach()).squeeze(-1).T
    dpred_K = ((pred - tgt.unsqueeze(-1)).clamp(-min_prio, min_prio) * inv_b).T.unsqueeze(-1)

    gq3_w = torch.bmm(h2.transpose(1, 2), dpred_K)
    gq3_b = dpred_K.sum(dim=1, keepdim=True)
    dh2 = dpred_K * w_ref[6].detach().transpose(1, 2)
    dp2 = _elu_bwd(dh2, p2, h2)
    gq2_w = torch.bmm(h1.transpose(1, 2), dp2)
    gq2_b = dp2.sum(dim=1, keepdim=True)
    dh1 = torch.bmm(dp2, w_ref[4].detach().transpose(1, 2))
    dp1 = _elu_bwd(dh1, p1, h1)
    gq1_w = torch.bmm(in1.transpose(1, 2), dp1)
    gq1_b = dp1.sum(dim=1, keepdim=True)
    dh0 = torch.bmm(dp1, w_ref[2].detach()[:, : c.hdim, :].transpose(1, 2))
    dp0 = _avg_l1_norm_bwd(dh0, p0, d0_inv)
    gq0_w = torch.bmm(x0.transpose(1, 2), dp0)
    gq0_b = dp0.sum(dim=1, keepdim=True)

    for name, g_ana, p_r in zip(
        ("q0_w", "q0_b", "q1_w", "q1_b", "q2_w", "q2_b", "q3_w", "q3_b"),
        (gq0_w, gq0_b, gq1_w, gq1_b, gq2_w, gq2_b, gq3_w, gq3_b),
        w_ref,
    ):
        rel = (g_ana - p_r.grad).abs().max() / p_r.grad.abs().max().clamp_min(1e-6)
        assert rel < 1e-4, f"{name}: rel_err={rel.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_actor_attach_vs_detach_gradients():
    # Give critic non-trivial weights so both action and w/act gradients are nonzero
    agent_a, args_a, device = _make_agent_and_args(critic_input="w_act", w_grad="attach", act_grad="attach", num_steps=16, num_envs=4)
    agent_a.q_critic.td_ms.fill_(4.0)
    with torch.no_grad():
        torch.nn.init.normal_(agent_a.q_critic.q3_w, std=0.5)
    at = QWallActorTrainer(agent_a, args_a, device)
    obs = torch.randn(at.N, agent_a.state_dim, device=device)
    native = torch.rand(at.N, agent_a.action_dim, device=device).clamp(0.05, 0.95)
    lp = torch.zeros(at.N, device=device)
    at.load_rollout(obs, native, lp, obs)
    at.state_z.zero_()
    at.row_weights.fill_(1.0 / args_a.ensemble_heads)
    torch.manual_seed(123)
    at._compute_actor_gradient()
    g_attach = at.gradient_sum.clone()
    assert at._last_direct_gnorm > 0
    assert at._last_w_gnorm > 0
    assert at._last_act_gnorm > 0
    assert at._last_action_gnorm > 0

    # Compare against direct single-pass autograd with fixed noise draws
    torch.manual_seed(123)
    agent_ref = copy.deepcopy(agent_a)
    logits, stem_h, trunk_h, _ = actor_forward_with_acts(agent_ref.actor, obs, at.actor_zs, at.state_z)
    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import beta_shapes, flat_actor
    alpha, beta = beta_shapes(logits, agent_ref.actor.beta_head)
    w_code = agent_ref.weight_reader.encode(agent_ref.actor, agent_ref.actor_encoder, agent_ref.q_critic, detach_actor=False, detach_encoder=True)
    q0 = pack_q0_in("w_act", w_code=w_code.unsqueeze(0).expand(obs.shape[0], -1), stem_h=stem_h, trunk_h=trunk_h, logits=logits, obs=None, action=None)
    zs_det = agent_ref.fixed_encoder.zs(obs).detach()
    dist = Beta(alpha, beta, validate_args=False)
    total = 0.0
    n_chunks = (args_a.actor_gradient_passes * args_a.pathwise_samples) // at.grad_chunk
    for _ in range(n_chunks):
        nat = dist.rsample((at.grad_chunk,)).clamp(1e-6, 1.0 - 1e-6)
        q = at.qw_grad_direct_fn(2.0 * nat - 1.0, q0, zs_det, at.row_weights)
        total = total + q.mean() / n_chunks
    g_ref = flat_actor(torch.autograd.grad(total, list(agent_ref.actor.parameters()))).double()
    cos = (g_attach @ g_ref) / (g_attach.norm() * g_ref.norm()).clamp_min(1e-12)
    rel = (g_attach - g_ref).norm() / g_ref.norm().clamp_min(1e-8)
    assert cos > 0.9999 and rel < 1e-3, f"cos={cos.item()} rel={rel.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_hist_slot_snapshots_and_graphed_critic_step():
    agent, args, device = _make_agent_and_args(critic_input="w_act", w_source="hist", num_envs=4, num_steps=64)
    buf = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
    trainer = QWallCriticTrainer(agent, buf, args, device)

    def push_rollout():
        fields = {
            "raw_observations": torch.randn(args.batch_size, agent.state_dim, device=device),
            "native_actions": torch.rand(args.batch_size, agent.action_dim, device=device).clamp(0.1, 0.9),
            "raw_next": torch.randn(args.batch_size, agent.state_dim, device=device),
            "raw_rewards": torch.randn(args.batch_size, 1, device=device),
            "env_ids": torch.randint(0, args.num_envs, (args.batch_size, 1), device=device).float(),
        }
        buf.add(fields, torch.zeros(args.num_steps, args.num_envs, device=device), torch.zeros(args.num_steps, args.num_envs, device=device))
        trainer.record_rollout_snapshot()

    push_rollout()
    with torch.no_grad():
        for p in agent.actor.head.parameters():
            p.add_(0.25)
    push_rollout()
    assert trainer._slot_valid[0] and trainer._slot_valid[1] and not trainer._slot_valid[2]
    assert (trainer._w_code_snaps[0] - trainer._w_code_snaps[1]).abs().max() > 0.1

    m = trainer.train_segment(32, refresh_policy=True, refresh_norm=True)
    assert torch.isfinite(m).all()
    assert trainer.updates == 32
    assert agent.q_critic.td_ms.item() > 0
