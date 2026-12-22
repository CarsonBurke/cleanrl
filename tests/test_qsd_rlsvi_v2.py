"""qsd_rlsvi_v2: critic ablation switches, one-hot vertices + linearized tilt index objective, calibration.

1. The fused forward kernel is v1's (bitwise, random weights / per-pair targets).
2. The priority kernel keeps v1's priority rule and tracks both td_ms EMAs (unweighted, bootstrap-weighted); the
   --td-ms-mode one drives critic.td_ms. Logged critic/td_rms[_weighted] are those EMAs.
3. --no-boot-weights keeps w = 1; --prior-coef 0 runs refresh, critic step and index training cleanly.
4. Control envs are interleaved; vertex envs round-robin.
5. The index objective never builds a graph to critic / encoder weights.
6. From a zero-init output layer, one rollout's index steps reach the KL-tilt optimum of a known gbar, including
   its common (pair-shared) part; the full train() moves only index parameters and raises the objective.
7. mc_calibration matches a brute-force reference.
"""
import copy

import numpy as np
import pytest
import torch

import cleanrl.ppo_continuous_action_qsd_rlsvi_v1 as v1
import cleanrl.ppo_continuous_action_qsd_rlsvi_v2 as rl
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import _recompute_block_sums_kernel
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import beta_shapes, make_training_env
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")
M, K = 4, 8


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    configure_runtime(cudnn_deterministic=False, matmul_precision="highest", allow_tf32=False)


def make_args(**overrides):
    overrides.setdefault("compile", False)
    return rl.validate_rlsvi_args(rl._base_validate_args(rl.Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_qsd_rlsvi_v2", total_timesteps=8000000, seed=1,
        env_threads=2, **overrides,
    )))


@pytest.fixture(scope="module")
def envs():
    e = make_training_env(make_args(), "test_qsd_rlsvi_v2")
    yield e
    e.close()


def make_agent(envs, **overrides):
    torch.manual_seed(1)
    agent = rl.RlsviAgent(envs, make_args(**overrides)).to(DEVICE)
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():  # trained-looking trunk, zero-init index output (as at the first index training)
        for name, p in agent.actor.named_parameters():
            if not name.startswith("index."):
                scale = p.std() if p.numel() > 1 and p.std() > 0 else 0.3
                p.add_(0.3 * torch.randn(p.shape, generator=gen).to(p) * scale)
        agent.critic.td_ms.fill_(2.0)
        agent.critic_target.td_ms.fill_(2.0)
    return agent


@pytest.fixture(scope="module")
def agent0(envs):
    return make_agent(envs)


def make_trainer(agent, seed=1, **overrides):
    args = make_args(**overrides)
    buf = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, DEVICE)
    buf.size = buf.capacity
    buf.last.fill_(buf.capacity - 1)
    t = rl.FastRlsviCritic(agent, buf, args, DEVICE)
    g = torch.Generator(device=DEVICE).manual_seed(seed + 7)
    with torch.no_grad():
        pr = 1e-4 + 1e-2 * torch.rand(buf.capacity, device=DEVICE, generator=g)
        buf.raw_priority.copy_(pr)
        buf.recency_weight.fill_(0.85)
        buf.eff_priority.copy_(pr * 0.85)
        t.cached_sa_emb.copy_(torch.randn(t.cached_sa_emb.shape, device=DEVICE, generator=g).bfloat16())
        t.cached_sa_emb[:, t.s_dim : t.sa_dim].uniform_(-1, 1, generator=g)
        t.cached_oano.copy_(torch.randn(t.cached_oano.shape, device=DEVICE, generator=g).bfloat16())
        t.cached_targets.copy_(torch.randn(t.cached_targets.shape, device=DEVICE, generator=g) * 10.0)
        x = t.cached_sa_emb[:, : t.sa_dim].float()
        t.cached_prior.copy_(agent.critic.prior(x[:, : t.s_dim], x[:, t.s_dim :]))
    _recompute_block_sums_kernel[(t.n_blocks,)](buf.eff_priority, t.block_sums, BLOCK=256)
    t.cache_generation = 1
    return t


FWD_OUT = ("sa_s", "p0_s", "d0i_s", "h0_s", "in1_s", "p1_s", "h1_s", "p2_s", "h2_s", "dpred_s", "td_s", "pred_s")


def test_fwd_kernel_is_v1(agent0):
    t = make_trainer(copy.deepcopy(agent0))
    t.add_bootstrap(0, t.buffer.capacity)
    gen = torch.Generator(device=DEVICE).manual_seed(3)
    t.crit_idx.copy_(torch.randint(0, t.buffer.capacity, (256,), device=DEVICE, generator=gen))
    c = t.agent.critic
    outs = []
    for kernel in (v1._rlsvi_critic_fwd_kernel, rl._rlsvi_critic_fwd_kernel):
        tgt_out = torch.zeros(256, M, device=DEVICE)
        kernel[(K, 16)](
            t.cached_sa_emb, t.crit_idx, t.cached_targets, t.boot_w, t.cached_prior, c.td_ms,
            c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b,
            t.sa_s, t.p0_s, t.d0i_s, t.h0_s, t.in1_s, t.p1_s, t.h1_s, t.p2_s, t.h2_s,
            t.dpred_s, t.td_s, t.pred_s, tgt_out,
            1.0 / 256.0, float(t.args.min_priority), float(c.prior_coef),
            SA_DIM=t.sa_dim, SA_EMB_DIM=t.sa_emb_dim, BLOCK_B=16, NH=K, NM=M, HAS_PRIOR=True,
            **rl.CRITIC_KERNEL_LAUNCH["crit_fwd"],
        )
        torch.cuda.synchronize()
        outs.append([getattr(t, n).clone() for n in FWD_OUT] + [tgt_out])
    for x, y in zip(*outs):
        assert torch.equal(x, y)


@pytest.mark.parametrize("weighted", [False, True])
def test_priority_kernel_and_td_ms_forms(weighted):
    gen = torch.Generator(device=DEVICE).manual_seed(int(weighted))
    cap, B, min_p, lap_alpha, w_td = 256 * 64, 256, 1.0, 0.4, 0.01
    raw = 1.0 + 9.0 * torch.rand(cap, device=DEVICE, generator=gen)
    rec = 0.5 + 0.5 * torch.rand(cap, device=DEVICE, generator=gen)
    e = torch.empty(cap, M, device=DEVICE).exponential_(generator=gen)
    boot = M * e / e.sum(-1, keepdim=True)
    r, f = raw.clone(), raw * rec
    rr, rf = r.clone(), f.clone()
    bsum = f.view(-1, 256).sum(1)
    rmin, rmax = torch.full((), 1e8, device=DEVICE), torch.full((), -1e8, device=DEVICE)
    drive, alt = torch.full((), 0.5, device=DEVICE), torch.full((), 0.5, device=DEVICE)
    ref_u = ref_w = 0.5
    for step in range(5):
        idx = torch.randint(0, 300, (B,), device=DEVICE, generator=gen) * 37 % cap
        idx[:8] = idx[100]
        td = torch.randn(B, K, device=DEVICE, generator=gen).abs() * (3.0 if step % 2 else 0.3)
        tgt = 10.0 * torch.randn(B, M, device=DEVICE, generator=gen)
        rl._rlsvi_update_priorities_kernel[(B // rl.PRIORITY_ROWS,)](
            idx, td, tgt, boot, r.view(torch.int32), f.view(torch.int32), rec, bsum, rmin, rmax, drive, alt,
            min_p, lap_alpha, w_td, B=B, NH=K, NHP=K, NM=M, NMP=M, ROWS=rl.PRIORITY_ROWS, WEIGHTED_MS=weighted,
            num_warps=rl.PRIORITY_WARPS,
        )
        acc = (boot[idx] * td.view(B, M, 2).amax(-1)).mean(-1)
        p = torch.exp(torch.log(acc.clamp_min(min_p)) * lap_alpha)
        rr.scatter_reduce_(0, idx, p, reduce="amax", include_self=False)
        rf.scatter_reduce_(0, idx, p * rec[idx], reduce="amax", include_self=False)
        w_head = boot[idx].repeat_interleave(2, -1)
        ref_u += w_td * (td.square().mean().item() - ref_u)
        ref_w += w_td * ((w_head * td.square()).sum().item() / w_head.sum().item() - ref_w)
        torch.cuda.synchronize()
        torch.testing.assert_close(r, rr, rtol=2e-6, atol=0)
        torch.testing.assert_close(f, rf, rtol=2e-6, atol=0)
        torch.testing.assert_close(bsum, rf.view(-1, 256).sum(1), rtol=1e-5, atol=1e-4)
        exp_drive, exp_alt = (ref_w, ref_u) if weighted else (ref_u, ref_w)
        assert drive.item() == pytest.approx(exp_drive, rel=1e-5) and alt.item() == pytest.approx(exp_alt, rel=1e-5)
    assert abs(ref_u - ref_w) > 1e-3  # the two forms really differ under random weights


@pytest.mark.parametrize("mode", ["unweighted", "weighted"])
def test_logged_td_rms_forms(agent0, mode):
    t = make_trainer(copy.deepcopy(agent0), td_ms_mode=mode)
    t.add_bootstrap(0, t.buffer.capacity)
    driving = t.agent.critic.td_ms
    assert (t.td_ms_weighted is driving) == (mode == "weighted") and (t.td_ms_unweighted is driving) == (mode == "unweighted")
    torch.manual_seed(5)
    t._prepare_enc_segment()
    for i in range(3):
        t._crit_step_5k(i + 1, log_metrics=True)
    torch.cuda.synchronize()
    names = t.metric_names
    m = t.metrics
    assert torch.isfinite(m).all()
    torch.testing.assert_close(m[names.index("td_rms")], t.td_ms_unweighted.sqrt())
    torch.testing.assert_close(m[names.index("td_rms_weighted")], t.td_ms_weighted.sqrt())
    torch.testing.assert_close(m[names.index("prior_scale")], t.agent.critic.prior_coef * driving.sqrt())
    td, boot = t.td_s, t.boot_w[t.crit_idx]
    pair_sq = td.square().view(256, M, 2).mean(-1)
    for j in range(M):
        ref = ((boot[:, j] * pair_sq[:, j]).sum() / boot[:, j].sum()).sqrt()
        torch.testing.assert_close(m[names.index(f"td_rms_pair{j}")], ref, rtol=1e-5, atol=1e-6)


def test_capture_restores_td_ms_alt(agent0):
    t = make_trainer(copy.deepcopy(agent0))
    t.add_bootstrap(0, t.buffer.capacity)
    torch.manual_seed(5)
    t._prepare_enc_segment()
    drive, alt = t.agent.critic.td_ms.clone(), t.td_ms_alt.clone()
    t.capture()
    torch.cuda.synchronize()
    assert torch.equal(t.agent.critic.td_ms, drive) and torch.equal(t.td_ms_alt, alt)


def test_no_boot_weights_keeps_unit_weights(agent0):
    on = make_trainer(copy.deepcopy(agent0))
    off = make_trainer(copy.deepcopy(agent0), boot_weights=False)
    for t in (on, off):
        t.add_bootstrap(8192, 8192)
    assert torch.equal(off.boot_w, torch.ones_like(off.boot_w))
    assert not torch.equal(on.boot_w[8192:16384], torch.ones(8192, M, device=DEVICE))


def test_prior_coef_zero_runs(envs):
    agent = make_agent(envs, prior_coef=0.0)
    t = make_trainer(agent, prior_coef=0.0)
    t.add_bootstrap(0, t.buffer.capacity)
    t.target_version += 1
    t._refresh_body(refresh_policy=True, refresh_norm=False)
    assert torch.isfinite(t.cached_targets).all()
    torch.manual_seed(5)
    t._prepare_enc_segment()
    t._crit_step_5k(1, log_metrics=True)
    torch.cuda.synchronize()
    assert torch.isfinite(t.metrics).all() and t.metrics[t.metric_names.index("prior_scale")].item() == 0.0
    trainer = rl.IndexTrainer(agent, make_args(prior_coef=0.0, index_capture=False), DEVICE)
    obs = torch.randn(trainer.n, agent.state_dim, device=DEVICE)
    trainer.prepare(obs, obs)
    report = trainer.train(1.0, seed=3)
    assert all(torch.isfinite(v).all() for v in report.values())


def test_env_assignment_interleaved():
    a = rl.env_vertex_assignment(16, 4, M)
    assert list(np.flatnonzero(a < 0)) == [0, 4, 8, 12]
    vertex = a[a >= 0]
    assert list(vertex) == [m % M for m in range(12)]
    assert np.bincount(vertex, minlength=M).tolist() == [3, 3, 3, 3]
    assert (rl.env_vertex_assignment(16, 0, M) >= 0).all()
    with pytest.raises(ValueError):
        make_args(control_envs=3)
    torch.testing.assert_close(rl.pair_vertices(M, device=DEVICE), torch.eye(M, device=DEVICE))


def test_index_objective_detaches_critic(agent0):
    agent = copy.deepcopy(agent0)
    trainer = rl.IndexTrainer(agent, make_args(), DEVICE)
    obs = torch.randn(trainer.n, agent.state_dim, device=DEVICE)
    trainer.prepare(obs, obs)
    idx = torch.arange(64, device=DEVICE)
    actions = torch.rand(2, 64, M, agent.action_dim, device=DEVICE) * 2 - 1
    assert not trainer._pair_min_q(actions, idx).requires_grad  # no path to any critic / encoder weight
    q = trainer._pair_min_q(actions.requires_grad_(True), idx)
    (grad,) = torch.autograd.grad(q.sum(), actions)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    with torch.enable_grad():  # even if the weights required grad, the objective holds detached views
        w = agent.critic.q0_w.requires_grad_(True)
        try:
            q2 = trainer._pair_min_q(actions.detach(), idx)
            assert not q2.requires_grad
        finally:
            w.requires_grad_(False)
    with torch.no_grad():
        zs = agent.actor_encoder.zs(obs[:256])
        assert torch.equal(agent.actor(obs[:256], zs, torch.zeros(256, M, device=DEVICE)), agent.actor(obs[:256], zs))


@pytest.mark.parametrize("capture", [False, True])
def test_index_reaches_tilt_optimum(agent0, capture):
    """Known gbar: a pair-shared direction (the part v1's zero-sum vertices could not express) plus per-pair
    offsets, alpha set for a 0.1 sigma Gaussian optimum. One rollout's steps from the zero-init output layer must
    reach it: realized/target RMS within [0.6, 1.4] for the common and the per-pair part, direction cos > 0.9."""
    agent = copy.deepcopy(agent0)
    args = make_args(index_capture=capture)
    trainer = rl.IndexTrainer(agent, args, DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(4)
    obs = torch.randn(trainer.n, agent.state_dim, device=DEVICE, generator=gen)
    trainer.prepare(obs, obs)
    a0, b0 = beta_shapes(trainer.logits0, agent.actor.beta_head)
    mu0, std0 = rl.beta_moments(a0, b0)
    u = torch.randn(1, 1, agent.action_dim, device=DEVICE, generator=gen) + 0.5 * torch.randn(1, M, agent.action_dim, device=DEVICE, generator=gen)
    u = u.expand(trainer.n, -1, -1)  # sigma_j gbar_mj, constant over states
    alpha = u.square().mean().sqrt().item() / 0.1
    with torch.no_grad():
        trainer.mu0.copy_(mu0)
        trainer.gbar.copy_(u / std0.unsqueeze(-2))
        trainer.alpha_t.fill_(alpha)
    target = u / alpha  # Gaussian-approx optimum shift in sigma units
    before = {n: p.detach().clone() for n, p in agent.state_dict().items()}
    lin0 = trainer.objective_fn(trainer.all_idx)[0].item()
    trainer.run_steps()
    torch.cuda.synchronize()
    assert trainer.objective_fn(trainer.all_idx)[0].item() > lin0
    for name, value in before.items():
        assert (not torch.equal(value, agent.state_dict()[name])) == name.startswith("actor.index."), name
    with torch.no_grad():
        am, bm = beta_shapes(rl.vertex_logits(agent.actor, trainer.joint, trainer.logits0, trainer.vertices), agent.actor.beta_head)
        shift = (rl.beta_moments(am, bm)[0] - mu0.unsqueeze(-2)) / std0.unsqueeze(-2)
    rms = lambda x: x.square().mean().sqrt().item()  # noqa: E731
    for part in (lambda x: x.mean(-2, keepdim=True), lambda x: x - x.mean(-2, keepdim=True)):
        ratio = rms(part(shift)) / rms(part(target))
        assert 0.6 < ratio < 1.4, ratio
    cos = (shift * target).sum() / (shift.norm() * target.norm())
    assert cos.item() > 0.9


@pytest.mark.parametrize("capture", [False, True])
def test_index_train_full(agent0, capture):
    agent = copy.deepcopy(agent0)
    trainer = rl.IndexTrainer(agent, make_args(index_capture=capture), DEVICE)
    obs = torch.randn(trainer.n, agent.state_dim, device=DEVICE)
    trainer.prepare(obs, obs)
    before = {n: p.detach().clone() for n, p in agent.state_dict().items()}
    report = trainer.train(1e-3, seed=11)  # tiny alpha_t: the KL floor binds
    torch.cuda.synchronize()
    assert all(torch.isfinite(v).all() for v in report.values())
    assert report["index/lin_obj_gain_per_rollout"].item() > 0
    assert trainer.alpha_t.item() == pytest.approx(trainer.alpha_floor.item()) and trainer.alpha_t.item() > 1e-3
    for name, value in before.items():
        assert (not torch.equal(value, agent.state_dict()[name])) == name.startswith("actor.index."), name
    kl = trainer.measure("index/")["index/kl_mean"].item()
    assert 0 < kl < 3 * trainer.args.index_kl_max  # the floor keeps the realized KL near the cap


def test_mc_calibration_reference(agent0):
    T, E, H, gamma = 64, 16, 40, 0.97
    gen = torch.Generator(device=DEVICE).manual_seed(9)
    obs = torch.randn(T * E, agent0.state_dim, device=DEVICE, generator=gen)
    native = torch.rand(T * E, agent0.action_dim, device=DEVICE, generator=gen)
    rew = torch.randn(T, E, 1, device=DEVICE, generator=gen)
    term = (torch.rand(T, E, device=DEVICE, generator=gen) < 0.003).float()
    trunc = torch.zeros(T, E, device=DEVICE)
    trunc[50, 3] = 1.0
    groups = torch.as_tensor(rl.env_vertex_assignment(E, 4, M), device=DEVICE)
    out = rl.mc_calibration(agent0, obs, native, rew, term, trunc, groups, gamma=gamma, horizon=H, num_steps=T,
                            num_envs=E, zs_dim=256)
    enc, critic = agent0.fixed_encoder, agent0.critic
    with torch.no_grad():
        zs = enc.zs(obs)
        act = 2 * native - 1
        q = critic(obs, act, enc.zsa(zs, act), zs).view(T, E, M, 2).mean(-1)
    r, done = rew[..., 0].double().cpu().numpy(), ((term + trunc) > 0).cpu().numpy()
    sums, counts = {}, {}
    for e in range(E):
        g = int(groups[e])
        for t in range(T - H):
            if done[t:, e].any():
                continue
            ret = sum(gamma ** (k - t) * r[k, e] for k in range(t, T))
            qv = q[t, e].mean().item() if g < 0 else q[t, e, g].item()
            sums[g] = sums.get(g, 0.0) + qv - ret
            counts[g] = counts.get(g, 0) + 1
    assert out["calib/mc_rows"].item() == sum(counts.values())
    for g, name in [(-1, "control")] + [(m, f"pair{m}") for m in range(M)]:
        assert out[f"calib/q_minus_mc_{name}"].item() == pytest.approx(sums[g] / counts[g], rel=1e-3, abs=1e-3), name


def _synthetic_reach(agent0, *, vertices=None, **overrides):
    """Realized / target RMS of the common and per-pair parts of the tilt after one rollout's index steps."""
    agent = copy.deepcopy(agent0)
    trainer = rl.IndexTrainer(agent, make_args(index_capture=False, **overrides), DEVICE)
    if vertices is not None:
        trainer.vertices = vertices
    gen = torch.Generator(device=DEVICE).manual_seed(4)
    obs = torch.randn(trainer.n, agent.state_dim, device=DEVICE, generator=gen)
    trainer.prepare(obs, obs)
    a0, b0 = beta_shapes(trainer.logits0, agent.actor.beta_head)
    mu0, std0 = rl.beta_moments(a0, b0)
    u = torch.randn(1, 1, agent.action_dim, device=DEVICE, generator=gen) + 0.5 * torch.randn(1, M, agent.action_dim, device=DEVICE, generator=gen)
    u = u.expand(trainer.n, -1, -1)
    alpha = u.square().mean().sqrt().item() / 0.1
    with torch.no_grad():
        trainer.mu0.copy_(mu0)
        trainer.gbar.copy_(u / std0.unsqueeze(-2))
        trainer.alpha_t.fill_(alpha)
    trainer.run_steps()
    with torch.no_grad():
        am, bm = beta_shapes(rl.vertex_logits(agent.actor, trainer.joint, trainer.logits0, trainer.vertices), agent.actor.beta_head)
        shift = (rl.beta_moments(am, bm)[0] - mu0.unsqueeze(-2)) / std0.unsqueeze(-2)
    target = u / alpha
    rms = lambda x: x.square().mean().sqrt().item()  # noqa: E731
    common = lambda x: x.mean(-2, keepdim=True)  # noqa: E731
    return rms(common(shift)) / rms(common(target)), rms(shift - common(shift)) / rms(target - common(target))


def test_v1_failure_modes_isolated(agent0):
    """Same synthetic tilt, deterministic objective. Measured (pinned): v1's zero-sum simplex vertices DO carry the
    common part through the head's even nonlinearity (~0.77 of target vs ~0.84 one-hot), and v1's budget (16 steps
    at 3e-4) reaches ~0.65-0.72 in one rollout from zero init. Neither explains v1's ~20x shortfall."""
    v2_common, v2_diff = _synthetic_reach(agent0)
    v1_common, v1_diff = _synthetic_reach(agent0, vertices=v1.pair_vertices(M, device=DEVICE))
    budget_common, budget_diff = _synthetic_reach(agent0, index_steps=16, index_lr=3e-4)
    print(f"reach common/diff: v2 {v2_common:.3f}/{v2_diff:.3f}  v1-vertices {v1_common:.3f}/{v1_diff:.3f}  "
          f"v1-budget {budget_common:.3f}/{budget_diff:.3f}")
    assert v2_common > 0.6 and v1_common > 0.5  # representability was not v1's bottleneck
    assert 0.4 < budget_common < v2_common and 0.4 < budget_diff < v2_diff
