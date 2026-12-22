"""CUDA contract tests for Triton fp32-accumulated kernels in qsd_fast_ens_qwall_v2."""
import gymnasium as gym
import pytest
import torch
import torch.nn.functional as F

from cleanrl.ppo_continuous_action_qsd_fast_ens_qwall_v1 import QWallAgent
from cleanrl.ppo_continuous_action_qsd_fast_ens_qwall_v2 import (
    Args,
    QWallTritonCriticTrainer,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer


def _make_trainer(mode: str, w_source: str = "current"):
    args = Args(
        critic_input=mode,
        w_source=w_source,
        actor_width=256,
        ensemble_heads=8,
        num_envs=4,
        num_steps=64,
        history_span=4,
        critic_batch_size=256,
        compile=False,
        critic_graph_block_size=4,
    )
    args.batch_size = args.num_envs * args.num_steps
    envs = gym.vector.SyncVectorEnv([lambda: gym.make("HalfCheetah-v4") for _ in range(args.num_envs)])
    try:
        device = torch.device("cuda")
        torch.manual_seed(args.seed)
        agent = QWallAgent(envs, args, device).to(device)
    finally:
        envs.close()
    buf = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
    trainer = QWallTritonCriticTrainer(agent, buf, args, device)
    fields = {
        "raw_observations": torch.randn(args.batch_size, agent.state_dim, device=device),
        "native_actions": torch.rand(args.batch_size, agent.action_dim, device=device).clamp(0.1, 0.9),
        "raw_next": torch.randn(args.batch_size, agent.state_dim, device=device),
        "raw_rewards": torch.randn(args.batch_size, 1, device=device),
        "env_ids": torch.randint(0, args.num_envs, (args.batch_size, 1), device=device).float(),
    }
    buf.add(fields, torch.zeros(args.num_steps, args.num_envs, device=device), torch.zeros(args.num_steps, args.num_envs, device=device))
    trainer.record_rollout_snapshot()
    return agent, buf, trainer, args, device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["sa", "w_act", "act_only"])
def test_triton_fwd_bwd_adam_matches_autograd(mode):
    agent, buf, trainer, args, device = _make_trainer(mode)
    trainer.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
    # Give q3_w non-zero values and non-zero td_ms to exercise full fwd/bwd/prior paths
    c = agent.q_critic
    with torch.no_grad():
        c.td_ms.fill_(9.0)
        torch.nn.init.normal_(c.q3_w, std=0.2)
        trainer.critic_opt.master.copy_(torch.cat([p.detach().float().reshape(-1) for p in c.parameters()]))
        trainer.critic_opt.shadow.copy_(trainer.critic_opt.master.bfloat16())
        # Rebind param views to shadow
        for p, (s, e, shape) in zip(c.parameters(), trainer.critic_opt._slices):
            p.data = trainer.critic_opt.shadow[s:e].view(shape)
    from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import _recompute_block_sums_kernel
    _recompute_block_sums_kernel[(trainer.n_blocks,)](buf.eff_priority, trainer.block_sums, BLOCK=256)

    # Snapshot initial master weights & Adam state
    m0 = trainer.critic_opt.master.clone()
    mom0 = trainer.critic_opt.m.clone()
    v0 = trainer.critic_opt.v.clone()

    # Run ONE eager Triton critic step
    torch.manual_seed(7)
    trainer._crit_step_5k(1, log_metrics=False)
    trainer.critic_opt.advance_step(1)
    idx = trainer.crit_idx.clone()
    pred_tri = trainer.pred_s.clone()
    td_tri = trainer.td_s.clone()
    m_after_tri = trainer.critic_opt.master.clone()

    # Run exact FP32 autograd + Adam reference on the exact same indices & initial weights
    om = trainer.critic_opt.offsets
    def get_p(name, shape):
        s = om[name]
        return m0[s : s + int(torch.tensor(shape).prod())].view(shape).clone().requires_grad_(True)

    q0_w = get_p("q0_w", c.q0_w.shape)
    q0_b = get_p("q0_b", c.q0_b.shape)
    q1_w = get_p("q1_w", c.q1_w.shape)
    q1_b = get_p("q1_b", c.q1_b.shape)
    q2_w = get_p("q2_w", c.q2_w.shape)
    q2_b = get_p("q2_b", c.q2_b.shape)
    q3_w = get_p("q3_w", c.q3_w.shape)
    q3_b = get_p("q3_b", c.q3_b.shape)

    x0 = trainer.cached_q0_in.index_select(0, idx).float().unsqueeze(0).expand(c.heads, -1, -1)
    p0 = torch.bmm(x0, q0_w) + q0_b
    h0 = p0 / p0.abs().mean(-1, keepdim=True).clamp_min(1e-8)
    emb = trainer.cached_emb.index_select(0, idx).float().unsqueeze(0).expand(c.heads, -1, -1)
    h1 = F.elu(torch.bmm(torch.cat((h0, emb), -1), q1_w) + q1_b)
    h2 = F.elu(torch.bmm(h1, q2_w) + q2_b)
    pred_ref = (torch.bmm(h2, q3_w) + q3_b).squeeze(-1).T
    if c.prior_coef:
        pred_ref = pred_ref + (c.prior_coef * torch.sqrt(torch.tensor(9.0, device=device))) * trainer.cached_prior.index_select(0, idx)
    tgt = trainer.cached_targets.index_select(0, idx)
    diff = pred_ref - tgt.unsqueeze(-1)
    td_ref = diff.abs()
    loss = F.huber_loss(diff, torch.zeros_like(diff), reduction="none", delta=args.min_priority).sum(1).mean()
    loss.backward()

    pred_rel = (pred_tri - pred_ref).abs().max() / pred_ref.abs().max().clamp_min(1e-3)
    td_rel = (td_tri - td_ref).abs().max() / td_ref.abs().max().clamp_min(1e-3)
    assert pred_rel < 0.02, f"{mode}: pred_rel={pred_rel.item()}"
    assert td_rel < 0.02, f"{mode}: td_rel={td_rel.item()}"

    # Check Adam master update direction & magnitude match (cosine > 0.99 across all 8 tensors)
    grads_ref = torch.cat([p.grad.reshape(-1) for p in (q0_w, q0_b, q1_w, q1_b, q2_w, q2_b, q3_w, q3_b)])
    step_f = 1.0
    lr, b1, b2, eps = args.critic_lr, args.critic_adam_beta1, args.critic_adam_beta2, 1e-8
    m1 = b1 * mom0 + (1 - b1) * grads_ref
    v1 = b2 * v0 + (1 - b2) * grads_ref.square()
    m_after_ref = m0 - (lr / (1 - b1 ** step_f)) * (m1 / (torch.sqrt(v1 / (1 - b2 ** step_f)) + eps))
    d_tri = m_after_tri - m0
    d_ref = m_after_ref - m0
    cos = (d_tri @ d_ref) / (d_tri.norm() * d_ref.norm()).clamp_min(1e-12)
    assert cos > 0.995, f"{mode}: adam update cos={cos.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["sa", "w_act"])
def test_triton_graphed_segment_runs_cleanly(mode):
    agent, buf, trainer, args, device = _make_trainer(mode)
    m = trainer.train_segment(32, refresh_policy=True, refresh_norm=True)
    assert torch.isfinite(m).all()
    assert trainer.updates == 32
    assert agent.q_critic.td_ms.item() > 0
