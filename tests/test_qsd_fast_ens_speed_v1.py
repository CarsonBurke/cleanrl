"""qsd_fast_ens_speed_v1 parity with the frozen qsd_fast_ens_v7 (same math, faster on sm_120).

1. The row-parallel LAP priority kernel equals v7's single-CTA kernel: raw/eff priorities bitwise, block sums
   to atomic-order rounding, td_ms EMA and the running target min/max.
2. The Triton fp64 Beta KL equals v7's lgamma expression to ~1e-12 relative (summation order only).
3. One full actor round (distill switch, gradient, CG, line search, gain trials) from identical state gives the
   same decisions, accepted scale and direction as v7.
4. The rollout thread default never exceeds the CPUs in the affinity mask.
"""
import copy
import os

import pytest
import torch

import cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 as fast
import cleanrl.ppo_continuous_action_qsd_fast_ens_v7 as v7
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    configure_runtime(cudnn_deterministic=False, matmul_precision="highest", allow_tf32=False)


def test_rollout_threads_follow_affinity():
    cpus = len(os.sched_getaffinity(0))
    assert fast.resolve_rollout_threads(16) == min(16, cpus)
    assert fast.resolve_rollout_threads(1) == 1


def _priority_inputs(seed, heads=8, cap=256 * 64, B=256):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    raw = 1.0 + 9.0 * torch.rand(cap, device=DEVICE, generator=gen)
    rec = 0.5 + 0.5 * torch.rand(cap, device=DEVICE, generator=gen)
    eff = raw * rec
    bsum = eff.view(-1, 256).sum(1)
    steps = []
    for step in range(6):
        idx = torch.randint(0, 300, (B,), device=DEVICE, generator=gen) * 37 % cap  # heavy duplication
        idx[:8] = idx[100]
        idx[200:203] = idx[17]
        td = torch.randn(B, heads, device=DEVICE, generator=gen).abs() * (3.0 if step % 2 else 0.3)
        td[5, :2] = 0.0  # floored priority
        tgt = 10.0 * torch.randn(B, device=DEVICE, generator=gen)
        steps.append((idx, td, tgt))
    return raw, eff, rec, bsum, steps


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_priority_kernel_matches_v7(seed):
    heads = 8
    raw, eff, rec, bsum, steps = _priority_inputs(seed, heads)
    state = {
        name: [raw.clone(), eff.clone(), bsum.clone(), torch.full((), 1e8, device=DEVICE),
               torch.full((), -1e8, device=DEVICE), torch.full((), 0.5, device=DEVICE)]
        for name in ("v7", "fast")
    }
    for idx, td, tgt in steps:
        for name, s in state.items():
            r, e, b, rmin, rmax, td_ms = s
            common = (idx, td, tgt, r.view(torch.int32), e.view(torch.int32), rec, b, rmin, rmax, td_ms, 1.0, 0.4, 0.01)
            if name == "v7":
                v7._ens_update_priorities_kernel[(1,)](*common, B=256, NH=heads, NHP=heads)
            else:
                fast._ens_update_priorities_kernel[(256 // fast.PRIORITY_ROWS,)](
                    *common, B=256, NH=heads, NHP=heads, ROWS=fast.PRIORITY_ROWS, num_warps=fast.PRIORITY_WARPS
                )
        a, f = state["v7"], state["fast"]
        assert torch.equal(a[0], f[0]) and torch.equal(a[1], f[1])
        torch.testing.assert_close(f[2], a[2], rtol=1e-6, atol=1e-4)  # atomic order only
        assert torch.equal(a[3], f[3]) and torch.equal(a[4], f[4])
        torch.testing.assert_close(f[5], a[5], rtol=1e-6, atol=0)
    # the scatter_reduce reference (v6 fixes test) on the final state, so v7 and fast are not merely equal
    assert not torch.equal(state["fast"][0], raw)


def _kl_refs(n, d, gen):
    old_a = 0.5 + 6.0 * torch.rand(n, d, device=DEVICE, generator=gen, dtype=torch.float64)
    old_b = 0.5 + 6.0 * torch.rand(n, d, device=DEVICE, generator=gen, dtype=torch.float64)
    tot = old_a + old_b
    const = torch.lgamma(old_a) + torch.lgamma(old_b) - torch.lgamma(tot)
    pa = torch.digamma(old_a) - torch.digamma(tot)
    pb = torch.digamma(old_b) - torch.digamma(tot)
    return old_a, old_b, const, pa, pb


def _v7_kl(alpha, beta, old_a, old_b, const, pa, pb):
    a, b = alpha.double(), beta.double()
    log_norm = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
    return (log_norm - const + (old_a - a) * pa + (old_b - b) * pb).sum(-1).mean()


@pytest.mark.parametrize("n", [16384, 1000, 64])
def test_beta_kl_matches_v7_formula(n):
    d = 6
    gen = torch.Generator(device=DEVICE).manual_seed(n)
    refs = _kl_refs(n, d, gen)
    logits = torch.randn(n, 2 * d, device=DEVICE, generator=gen)
    alpha, beta = (1.0 + torch.nn.functional.softplus(logits)).chunk(2, -1)  # strided views, as beta_shapes
    near_a, near_b = refs[0].float() * 1.01, refs[1].float() * 0.99  # small KL: cancellation-sensitive
    partials = torch.empty(triton_cdiv(n), device=DEVICE, dtype=torch.float64)
    for a, b in ((alpha, beta), (near_a, near_b)):
        ref = _v7_kl(a, b, *refs)
        got = fast.beta_kl_mean(a, b, *refs, partials)
        assert abs(got.item() - ref.item()) <= 1e-12 * abs(ref.item()) + 1e-15, (got.item(), ref.item())


def triton_cdiv(n):
    return -(-n // fast.KL_BLOCK_ROWS)


def _make_args(module, **overrides):
    overrides.setdefault("compile", False)
    return module._base_validate_args(module.Args(
        env_id="HalfCheetah-v4", num_envs=16, num_steps=512, exp_name="test_qsd_fast_ens_speed_v1",
        total_timesteps=8000000, seed=1, env_threads=2, rank_credit=False, actor_width=256,
        history_span=8, history_decay=0.7071, critic_updates_per_rollout=2048, **overrides,
    ))


@pytest.fixture(scope="module")
def trained_state():
    args = _make_args(v7)
    envs = make_training_env(args, "test_qsd_fast_ens_speed_v1")
    try:
        torch.manual_seed(1)
        agent = v7.FastEnsAgent(envs, args).to(DEVICE)
    finally:
        envs.close()
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():  # trained-looking actor, and an actor encoder that lags the fixed encoder
        for p in agent.actor.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=gen).to(p) * (p.std() if p.numel() > 1 and p.std() > 0 else 0.3))
        for p in agent.fixed_encoder.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=gen).to(p) * (p.std() if p.numel() > 1 and p.std() > 0 else 0.1))
        agent.critic.td_ms.fill_(2.0)
    n0 = args.batch_size
    obs = torch.randn(n0, agent.state_dim, device=DEVICE)
    with torch.no_grad():
        native = torch.distributions.Beta(*agent.policy(obs)).sample().clamp(1e-4, 1 - 1e-4)
    return args, agent, obs, native


def _round(module, trained_state):
    args, agent0, obs, native = trained_state
    agent = copy.deepcopy(agent0)
    actor = module.FastEnsActorV1(agent, _make_args(module), DEVICE)
    actor.c_cal = 1.3
    torch.manual_seed(11)
    accepted = actor.train_rollout(obs, native, torch.zeros(obs.shape[0], device=DEVICE), critic_observations=obs,
                                   encoder_version=1, skip_distill=False)
    params = torch.cat([p.detach().flatten() for p in actor.parameters])
    start = torch.cat([p.detach().flatten() for p in agent0.actor.parameters()])
    return accepted, dict(actor.last_report), dict(actor.zs_report), params - start


def test_actor_round_matches_v7(trained_state):
    acc_ref, rep_ref, zs_ref, move_ref = _round(v7, trained_state)
    acc, rep, zs, move = _round(fast, trained_state)
    assert acc == acc_ref and rep["cg_iterations"] == rep_ref["cg_iterations"]
    assert zs["zs_switch_accepted"] == zs_ref["zs_switch_accepted"] and zs["zs_distill_steps"] == zs_ref["zs_distill_steps"]
    for key in ("accepted_scale", "joint_kl", "estimated_q_gain"):
        assert rep[key] == pytest.approx(rep_ref[key], rel=1e-6, abs=1e-12), key
    for key in ("zs_distill_kl_before", "zs_distill_kl_after"):
        assert zs[key] == pytest.approx(zs_ref[key], rel=1e-9, abs=1e-15), key
    if move_ref.norm() > 0:
        assert torch.nn.functional.cosine_similarity(move, move_ref, dim=0).item() > 0.9999
        torch.testing.assert_close(move.norm(), move_ref.norm(), rtol=1e-5, atol=0)
    else:
        assert move.norm() == 0


def _fv_both(module, trained_state):
    args, agent0, obs, native = trained_state
    agent = copy.deepcopy(agent0)
    actor = module.FastEnsActorV1(agent, _make_args(module), DEVICE)
    n0, k = actor.N0, args.ensemble_heads
    z = module.sample_centered_gaussian_z((n0,), k, device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(3))
    actor.state_z[n0:].copy_(z)
    rows = obs.repeat(2, 1)
    actor.load_rollout(rows, native.repeat(2, 1), torch.zeros(2 * n0, device=DEVICE), rows)
    vec = torch.randn(actor.size, device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(5), dtype=torch.float64)
    fp16 = module._indexed_fv_fp16_scaled(
        actor.w3_f32, actor.stem_w_f16, actor.obs_c, actor.joint_c, actor.hidden_f32_c, actor.stem_jac_c,
        actor.trunk_jac_f32, actor.xx_f32, actor.yy_f32, actor.xy_f32, actor.index_basis, vec, actor.base_weights, True,
    )
    return fp16, actor.exact_fv_fn(vec)


def test_fisher_products_match_v7(trained_state):
    ref16, ref32 = _fv_both(v7, trained_state)
    got16, got32 = _fv_both(fast, trained_state)
    for got, ref in ((got16, ref16), (got32, ref32)):  # chunk sums: fp32 summation order only
        assert ((got - ref).norm() / ref.norm()).item() < 1e-5
        assert torch.nn.functional.cosine_similarity(got, ref, dim=0).item() > 1 - 1e-9


def test_graphed_target_refresh_matches_eager(trained_state):
    """The captured hard-update refresh recomputes the same features (bitwise) and targets as the eager loop,
    and tracks in-place target-network updates. Near-deterministic next-policy draws (concentration 1e6) make
    the sampled targets comparable across the two RNG streams."""
    from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer

    _, agent0, _, _ = trained_state
    agent = copy.deepcopy(agent0)
    args = _make_args(fast, compile=True)
    buf = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, DEVICE)
    buf.size = 3 * args.batch_size
    gen = torch.Generator(device=DEVICE).manual_seed(4)
    trainer = fast.FastEnsCriticV1(agent, buf, args, DEVICE)
    n = buf.size
    trainer.cached_oano[:n].copy_(torch.randn(n, trainer.oano_dim, device=DEVICE, generator=gen).bfloat16())
    trainer.cached_rew[:n].copy_(torch.randn(n, 1, device=DEVICE, generator=gen))
    trainer.cached_term[:n].zero_()
    trainer.cached_alpha[:n].fill_(1e6)
    trainer.cached_beta[:n].fill_(1e6)
    trainer.min_target.fill_(-1e4)
    trainer.max_target.fill_(1e4)
    fields = ("cached_sa_emb", "cached_target_zs", "cached_targets", "cached_pess_sigma", "cached_twin_gap")
    for step in range(3):
        with torch.no_grad():
            for p in agent.critic_target.parameters():
                p.mul_(1.0 + 0.05 * step)
        trainer.target_version += 1
        trainer._refresh_body(refresh_policy=False, refresh_norm=False)
        eager = {f: getattr(trainer, f)[:n].clone() if getattr(trainer, f).dim() else getattr(trainer, f).clone() for f in fields}
        trainer.target_version += 1
        trainer.refresh_feature_cache(refresh_policy=False, refresh_norm=False)
        assert trainer._refresh_graph is not None and trainer._cached_enc_version == trainer.target_version
        for f in fields:
            got = getattr(trainer, f)[:n] if getattr(trainer, f).dim() else getattr(trainer, f)
            if f in ("cached_sa_emb", "cached_target_zs"):
                assert torch.equal(got, eager[f]), f
            else:
                torch.testing.assert_close(got, eager[f], rtol=2e-3, atol=2e-3, msg=f)
