"""Contracts for qsd_fast_ens_v9 (target-anchored action-contrast consistency on the K-head critic).

1. Target identity: when Q_k - Q_targ,k is constant in a (critic = target up to a per-head shift, same
   encoder, same prior scale) the cached contrast equals the critic's own and the contrast loss vanishes,
   whatever the on-sample TD error is.
2. The fused Triton step (512 stacked rows: fwd, bwd-dx, dW+Adam) matches a torch autograd reference of
   Huber(Q(s, a) - y) + Huber((Q(s, a') - sg Q(s, a)) - c) per head, including the stop-gradient.
3. --no-contrast-consistency reproduces the base, qsd_fast_ens_v7 (v8's defaults), bitwise.
"""
import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.runtime import configure_runtime

_ROOT = Path(__file__).resolve().parents[1] / "cleanrl"


def _load(stem):
    spec = importlib.util.spec_from_file_location(f"cleanrl.{stem}", _ROOT / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v9 = _load("ppo_continuous_action_qsd_fast_ens_v9")
v7 = _load("ppo_continuous_action_qsd_fast_ens_v7")
DEVICE = torch.device("cuda")


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)


def build(module, **overrides):
    args = module._base_validate_args(module.Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_qsd_fast_ens_v9",
        total_timesteps=8000000, seed=1, env_threads=2, rank_credit=False, **{"compile": False, **overrides},
    ))
    envs = make_training_env(args, "test_qsd_fast_ens_v9")
    try:
        torch.manual_seed(1)
        agent = module.FastEnsAgent(envs, args).to(DEVICE)
    finally:
        envs.close()
    buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, DEVICE)
    return args, agent, buffer


def fill(args, agent, buffer, slots, done_rows=()):
    gen = torch.Generator(device=DEVICE).manual_seed(5)
    T, E, S, A = args.num_steps, args.num_envs, agent.state_dim, agent.action_dim
    for slot in range(slots):
        obs = torch.randn(T, E, S, device=DEVICE, generator=gen)
        fields = {
            "raw_observations": obs,
            "native_actions": torch.rand(T, E, A, device=DEVICE, generator=gen).clamp(0.01, 0.99),
            "raw_next": obs + 0.1 * torch.randn(T, E, S, device=DEVICE, generator=gen),
            "raw_rewards": 5.0 + torch.randn(T, E, 1, device=DEVICE, generator=gen),
            "env_ids": torch.arange(E, device=DEVICE, dtype=torch.float32).view(1, E, 1).expand(T, E, 1),
        }
        flags = {"terminations": torch.zeros(T, E, device=DEVICE), "truncations": torch.zeros(T, E, device=DEVICE)}
        for s, t, e, name in done_rows:
            if s == slot:
                flags[name][t, e] = 1.0
        buffer.add(fields, flags["terminations"], flags["truncations"])


def trainer_with_live_critic(scale=4.0):
    """A cc trainer whose critic has a non-trivial action dependence (scaled weights) and a live prior."""
    args, agent, buffer = build(v9)
    fill(args, agent, buffer, 1)
    trainer = v9.FastEnsCriticV1(agent, buffer, args, DEVICE)
    oc = trainer.critic_opt
    with torch.no_grad():
        oc.master.mul_(scale)
        oc.shadow.copy_(oc.master.bfloat16())
        agent.critic.td_ms.fill_(400.0)
        agent.critic_target.td_ms.fill_(400.0)
    return args, agent, buffer, trainer


def huber(x):
    return torch.where(x.abs() < 1.0, 0.5 * x.square(), x.abs())


def test_contrast_loss_vanishes_when_offset_is_constant_in_action():
    args, agent, buffer, trainer = trainer_with_live_critic()
    oc, K = trainer.critic_opt, trainer.heads
    shift = torch.linspace(-30.0, 30.0, K, device=DEVICE)  # Q_targ,k = Q_k - shift_k: constant in a
    with torch.no_grad():
        oc.copy_master_to_module(agent.critic_target)
        agent.critic_target.q3_b.sub_(shift.view(K, 1, 1))
        agent.fixed_encoder_target.load_state_dict(agent.fixed_encoder.state_dict())
    trainer.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
    idx = torch.randint(0, buffer.size, (256,), device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(4))
    a_off = trainer.cached_off_emb[idx, trainer.s_dim : trainer.sa_dim]
    a = trainer.cached_sa_emb[idx, trainer.s_dim : trainer.sa_dim]
    assert (a_off != a).any(dim=-1).all()  # a real second action on every row
    trainer.crit_idx.copy_(idx)
    trainer._crit_step_cc(1, log_metrics=False)
    torch.cuda.synchronize()
    on_td, cc_td = trainer.td_s.clone(), trainer.cc_td_s.clone()
    # The on-sample TD is large (shifted targets, random rewards); the contrast residual is rounding only.
    assert on_td.mean() > 1.0
    contrast_scale = trainer.cached_contrast[idx].abs().mean()
    assert contrast_scale > 0.5, contrast_scale
    assert cc_td.mean() < 0.02 * contrast_scale and cc_td.max() < 0.2 * contrast_scale, (cc_td.mean(), contrast_scale)

    # Control: an offset that does depend on a (a perturbed target head) gives an O(contrast) residual.
    with torch.no_grad():
        agent.critic_target.q3_w.mul_(1.3)
    trainer.refresh_feature_cache(refresh_policy=False, refresh_norm=False)
    trainer.crit_idx.copy_(idx)
    trainer._crit_step_cc(2, log_metrics=False)
    torch.cuda.synchronize()
    assert trainer.cc_td_s.mean() > 10 * cc_td.mean()


def test_triton_cc_step_matches_torch_reference():
    args, agent, buffer, trainer = trainer_with_live_critic(scale=2.0)
    c, K = agent.critic, trainer.heads
    trainer.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
    gen = torch.Generator(device=DEVICE).manual_seed(9)
    idx = torch.randint(0, buffer.size, (256,), device=DEVICE, generator=gen)
    with torch.no_grad():  # both Huber zones on both row sets
        trainer.cached_targets[: buffer.size].add_(2.0 * torch.randn(buffer.size, device=DEVICE, generator=gen))
        trainer.cached_contrast[: buffer.size].add_(1.5 * torch.randn(buffer.size, K, device=DEVICE, generator=gen))
    oc = trainer.critic_opt
    params = {name: getattr(c, name).detach().float().clone().requires_grad_(True)
              for name in ("q0_w", "q0_b", "q1_w", "q1_b", "q2_w", "q2_b", "q3_w", "q3_b")}

    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    rb = lambda t: t + (t.bfloat16().float() - t).detach()  # noqa: E731 (kernel's bf16 storage, identity grad)
    scale = c.prior_coef * c.td_ms.sqrt()

    def heads(emb_rows, prior_rows):
        emb_rows = emb_rows.float()
        sa, emb = emb_rows[:, : trainer.sa_dim], emb_rows[:, trainer.sa_dim :]
        p0 = torch.baddbmm(params["q0_b"], sa.expand(K, -1, -1), params["q0_w"])
        h0 = rb(p0 / p0.abs().mean(-1, keepdim=True).clamp_min(1e-8))
        h1 = rb(F.elu(torch.baddbmm(params["q1_b"], torch.cat((h0, emb.expand(K, -1, -1)), -1), params["q1_w"])))
        h2 = rb(F.elu(torch.baddbmm(params["q2_b"], h1, params["q2_w"])))
        return torch.baddbmm(params["q3_b"], h2, params["q3_w"]).squeeze(-1) + scale * prior_rows.T  # [K, B]

    q_on = heads(trainer.cached_sa_emb[idx], trainer.cached_prior[idx])
    q_off = heads(trainer.cached_off_emb[idx], trainer.cached_off_prior[idx])
    td_on = q_on - trainer.cached_targets[idx]
    arg = (q_off - q_on.detach()) - trainer.cached_contrast[idx].T
    (huber(td_on).sum(0).mean() + huber(arg).sum(0).mean()).backward()
    torch.backends.cuda.matmul.allow_tf32 = tf32
    assert (td_on.abs() > 1).float().mean() > 0.05 and (arg.abs() > 1).float().mean() > 0.05
    assert (td_on.abs() < 1).float().mean() > 0.05 and (arg.abs() < 1).float().mean() > 0.05

    trainer.crit_idx.copy_(idx)
    trainer._crit_step_cc(1, log_metrics=True)
    torch.cuda.synchronize()
    for got, ref in ((trainer.td_s, td_on.abs().T), (trainer.cc_td_s, arg.abs().T), (trainer.pred_s, q_on.T)):
        err = (got.double() - ref.detach().double()).abs()
        assert err.mean() < 5e-3 and err.max() < 0.1, (err.mean().item(), err.max().item())
    for name, p in params.items():
        off = oc.offsets[name]
        g_kernel = oc.m[off : off + p.numel()].view(p.shape) / (1.0 - oc.beta1)
        err = ((g_kernel - p.grad).norm() / p.grad.norm()).item()
        assert err < 2e-2, f"{name}: rel grad err {err:.4f}"
    named = dict(zip(trainer.metric_names, trainer.metrics.tolist()))
    assert named["contrast_abs_err"] == pytest.approx(arg.abs().mean().item(), rel=1e-2)
    assert named["contrast_huber_lin_frac"] == pytest.approx((arg.abs() >= 1).float().mean().item(), abs=0.01)


def test_no_contrast_consistency_matches_base():
    runs = []
    for module, kw in ((v7, {}), (v9, {"contrast_consistency": False})):
        args, agent, buffer = build(module, **kw)
        fill(args, agent, buffer, 2, done_rows=((0, 100, 3, "terminations"), (1, 500, 7, "truncations")))
        trainer = module.FastEnsCriticV1(agent, buffer, args, DEVICE)
        torch.manual_seed(123)
        torch.cuda.manual_seed(123)
        trainer.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
        trainer._prepare_enc_segment()
        for _ in range(48):  # lock-step with exact block sums (the base's atomics are not run-to-run bitwise)
            module._recompute_block_sums_kernel[(trainer.n_blocks,)](buffer.eff_priority, trainer.block_sums, BLOCK=256)
            trainer._run_joint_steps(1)
        trainer.hard_update(refresh_policy=True, refresh_norm=True)
        torch.cuda.synchronize()
        runs.append((agent, trainer, buffer, trainer.metrics.clone()))
    (a7, t7, b7, m7), (a9, t9, b9, m9) = runs
    assert t7.metric_names == t9.metric_names
    for x7, x9 in (
        (t7.critic_opt.master, t9.critic_opt.master), (t7.encoder_opt.master, t9.encoder_opt.master),
        (t7.critic_opt.m, t9.critic_opt.m), (b7.eff_priority, b9.eff_priority),
        (t7.cached_targets, t9.cached_targets), (a7.critic.td_ms, a9.critic.td_ms), (m7, m9),
    ):
        assert torch.equal(x7, x9)
