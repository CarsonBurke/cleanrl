"""qsd_rlsvi_v1: paired-twin RLSVI posterior, fixed-vertex rollout and the decoupled index head.

a. Priors are shared within twin pairs, zero-sum over pairs, and leave Qbar untouched; pair_prior is the
   per-pair-action diagonal of prior_pairs.
b. Vertex weights give Q_{z_m} = Q_m; the per-pair-action head evaluator equals the shared-action one when
   every pair gets the same action.
c. The fused forward kernel with unit weights and identical per-pair targets is speed_v1's (bitwise); with
   random weights dpred scales per pair exactly and |TD| stays unweighted; per-pair targets are gathered.
d. The LAP priority kernel matches a torch reference of mean_m w_im max(|td_2m|, |td_2m+1|) with duplicates.
e. The per-pair target refresh matches a torch reference, eager and captured; the per-vertex cached laws are
   the indexed actor at the vertices.
f. The v3 C rollout keeps fixed per-env z across resets (actions = the torch actor at that z) and in sphere
   mode is bitwise the v2 engine.
g. The index head is exactly 0 at z = 0 and odd; index Adam steps move only index parameters and raise the
   objective on a fixed batch (eager and captured).
h. One mean-row actor round runs and moves only non-index parameters.
"""
import copy
import types

import numpy as np
import pytest
import torch

import cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 as speed
import cleanrl.ppo_continuous_action_qsd_rlsvi_v1 as rl
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import _recompute_block_sums_kernel
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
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
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_qsd_rlsvi_v1", total_timesteps=8000000, seed=1,
        env_threads=2, **overrides,
    )))


@pytest.fixture(scope="module")
def envs():
    e = make_training_env(make_args(), "test_qsd_rlsvi_v1")
    yield e
    e.close()


@pytest.fixture(scope="module")
def agent0(envs):
    torch.manual_seed(1)
    agent = rl.RlsviAgent(envs, make_args()).to(DEVICE)
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():  # trained-looking actor (incl. a live index head) and a lagging actor encoder
        for name, p in agent.actor.named_parameters():
            scale = p.std() if p.numel() > 1 and p.std() > 0 else 0.3
            p.add_((0.05 if name.startswith("index.") else 0.3) * torch.randn(p.shape, generator=gen).to(p) * scale)
        for p in agent.fixed_encoder.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=gen).to(p) * (p.std() if p.numel() > 1 and p.std() > 0 else 0.1))
        agent.critic.td_ms.fill_(2.0)
        agent.critic_target.td_ms.fill_(2.0)
    return agent


# --- (a) priors --------------------------------------------------------------------------------------------
def test_priors_pair_shared_zero_sum_and_qbar_free(agent0):
    critic = agent0.critic
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    s = torch.randn(4096, agent0.state_dim, device=DEVICE, generator=gen)
    a = 2 * torch.rand(4096, agent0.action_dim, device=DEVICE, generator=gen) - 1
    p = critic.prior(s, a)
    assert p.shape == (4096, K)
    assert torch.equal(p[:, 0::2], p[:, 1::2])
    assert p[:, 0::2].sum(-1).abs().max().item() < 1e-5
    assert 0.5 < p.square().mean().sqrt().item() < 2.0  # unit RMS per pair (on the normalization probe law)
    zs = torch.randn(4096, 256, device=DEVICE, generator=gen)
    zsa = torch.randn(4096, 256, device=DEVICE, generator=gen)
    with torch.no_grad():
        q_prior = critic(s, a, zsa, zs)
        critic.td_ms.zero_()
        q_plain = critic(s, a, zsa, zs)
        critic.td_ms.fill_(2.0)
    assert (q_prior - q_plain).abs().max().item() > 1e-2  # the prior is live per head...
    torch.testing.assert_close(q_prior.mean(-1), q_plain.mean(-1), rtol=0, atol=1e-5)  # ...and cancels in Qbar
    actions_m = 2 * torch.rand(3, 4096, M, agent0.action_dim, device=DEVICE, generator=gen) - 1
    pp = critic.pair_prior(s, actions_m)
    for m in range(M):
        torch.testing.assert_close(pp[..., m], critic.prior_pairs(s, actions_m[..., m, :])[..., m], rtol=0, atol=1e-6)


# --- (b) vertices and the per-pair evaluator ----------------------------------------------------------------
def test_vertex_weights_select_pairs():
    v = rl.pair_vertices(M, device=DEVICE)
    assert v.sum(-1).abs().max().item() < 1e-6
    torch.testing.assert_close(v.norm(dim=-1), torch.full((M,), (M - 1) / M**0.5, device=DEVICE))  # |e_m - 1/M| = sqrt((M-1)/M)
    w = rl.vertex_weights(v)
    torch.testing.assert_close(w, torch.eye(M, device=DEVICE), rtol=0, atol=1e-6)
    q = torch.randn(1000, M, device=DEVICE)
    torch.testing.assert_close(q @ w.T, q, rtol=0, atol=1e-5)  # Q_{z_m} = sum_j w_j(z_m) Q_j = Q_m
    torch.testing.assert_close(rl.vertex_weights(torch.zeros(1, M, device=DEVICE)), torch.full((1, M), 0.25, device=DEVICE))


def test_pair_evaluator_matches_shared_action(agent0):
    gen = torch.Generator(device=DEVICE).manual_seed(1)
    s = torch.randn(512, agent0.state_dim, device=DEVICE, generator=gen)
    a = 2 * torch.rand(2, 512, agent0.action_dim, device=DEVICE, generator=gen) - 1
    kw = dict(state_dim=agent0.state_dim, zs_dim=256, dtype=torch.float32)
    with torch.no_grad():
        _, zsa1, q0_s, q1_zs = rl.precompute_ensemble_state_terms(agent0.fixed_encoder, agent0.critic, s, dtype=torch.float32)
        shared = rl.eval_heads_from_terms(agent0.fixed_encoder, agent0.critic, a, zsa1, q0_s, q1_zs, **kw)
        paired = rl.eval_pair_heads_from_terms(
            agent0.fixed_encoder, agent0.critic, a.unsqueeze(2).expand(-1, -1, M, -1), zsa1, q0_s, q1_zs, **kw
        )
        torch.testing.assert_close(paired, shared, rtol=1e-5, atol=1e-5)
        # distinct actions: head k follows pair k // 2's action
        am = 2 * torch.rand(2, 512, M, agent0.action_dim, device=DEVICE, generator=gen) - 1
        paired = rl.eval_pair_heads_from_terms(agent0.fixed_encoder, agent0.critic, am, zsa1, q0_s, q1_zs, **kw)
        for m in range(M):
            ref = rl.eval_heads_from_terms(agent0.fixed_encoder, agent0.critic, am[:, :, m], zsa1, q0_s, q1_zs, **kw)
            torch.testing.assert_close(paired[..., 2 * m : 2 * m + 2], ref[..., 2 * m : 2 * m + 2], rtol=1e-5, atol=1e-5)


# --- (c) forward kernel ---------------------------------------------------------------------------------------
def make_trainer(agent, *, compile=False, seed=1):
    args = make_args(compile=compile)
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


def _fwd(t, kernel, targets, boot=None, nm=None):
    c = t.agent.critic
    extra = () if boot is None else (boot,)
    tgt_out = torch.zeros(256, device=DEVICE) if nm is None else torch.zeros(256, nm, device=DEVICE)
    kernel[(K, 16)](
        t.cached_sa_emb, t.crit_idx, targets, *extra, t.cached_prior, c.td_ms,
        c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b,
        t.sa_s, t.p0_s, t.d0i_s, t.h0_s, t.in1_s, t.p1_s, t.h1_s, t.p2_s, t.h2_s,
        t.dpred_s, t.td_s, t.pred_s, tgt_out,
        1.0 / 256.0, float(t.args.min_priority), float(c.prior_coef),
        SA_DIM=t.sa_dim, SA_EMB_DIM=t.sa_emb_dim, BLOCK_B=16, NH=K, HAS_PRIOR=True,
        **({} if nm is None else {"NM": nm}), **speed.CRITIC_KERNEL_LAUNCH["crit_fwd"],
    )
    torch.cuda.synchronize()
    return {n: getattr(t, n).clone() for n in FWD_OUT}, tgt_out


def _bwd(t):
    c = t.agent.critic
    speed._critic_bwd_dx_fused_kernel[(K, 16)](
        c.q1_w, c.q2_w, c.q3_w, t.p0_s, t.d0i_s, t.h0_s, t.p1_s, t.h1_s, t.p2_s, t.h2_s, t.dpred_s,
        t.dp2_s, t.dp1_s, t.dp0_s, BLOCK_B=16, **speed.CRITIC_KERNEL_LAUNCH["crit_bwd"],
    )
    torch.cuda.synchronize()
    return [x.clone() for x in (t.dp2_s, t.dp1_s, t.dp0_s)]


def test_fwd_kernel_reduces_to_speed_v1_and_weights_scale_dpred(agent0):
    t = make_trainer(copy.deepcopy(agent0))
    gen = torch.Generator(device=DEVICE).manual_seed(3)
    idx = torch.randint(0, t.buffer.capacity, (256,), device=DEVICE, generator=gen)
    idx[:4] = idx[200]  # duplicates
    t.crit_idx.copy_(idx)
    shared = torch.randn(t.buffer.capacity, device=DEVICE, generator=gen) * 10.0
    ref, ref_tgt = _fwd(t, speed._ens_critic_fwd_fused_kernel, shared)
    ref_bwd = _bwd(t)
    ones = torch.ones(t.buffer.capacity, M, device=DEVICE)
    got, got_tgt = _fwd(t, rl._rlsvi_critic_fwd_kernel, shared[:, None].expand(-1, M).contiguous(), ones, M)
    for n in FWD_OUT:
        assert torch.equal(got[n], ref[n]), n
    assert torch.equal(got_tgt, ref_tgt[:, None].expand(-1, M))
    for x, y in zip(_bwd(t), ref_bwd):
        assert torch.equal(x, y)

    per_pair = torch.randn(t.buffer.capacity, M, device=DEVICE, generator=gen) * 10.0
    e = torch.empty(t.buffer.capacity, M, device=DEVICE).exponential_(generator=gen)
    weights = M * e / e.sum(-1, keepdim=True)
    got_w, tgt_w = _fwd(t, rl._rlsvi_critic_fwd_kernel, per_pair, weights, M)
    got_1, _ = _fwd(t, rl._rlsvi_critic_fwd_kernel, per_pair, ones, M)
    assert torch.equal(tgt_w, per_pair[idx])
    pred = got_w["pred_s"]
    y = per_pair[idx].repeat_interleave(2, -1)
    assert torch.equal(got_w["td_s"], (pred - y).abs())  # unweighted |TD| against the pair's own target
    assert torch.equal(got_w["td_s"], got_1["td_s"]) and torch.equal(pred, got_1["pred_s"])
    w_head = weights[idx].repeat_interleave(2, -1)  # [256, K]
    expected = (((pred - y).clamp(-t.args.min_priority, t.args.min_priority) * (1.0 / 256.0)) * w_head).T.bfloat16()
    assert torch.equal(got_w["dpred_s"], expected)


def test_add_bootstrap_law(agent0):
    t = make_trainer(copy.deepcopy(agent0))
    t.add_bootstrap(8192, 8192)
    w = t.boot_w[8192:16384]
    torch.testing.assert_close(w.sum(-1), torch.full((8192,), float(M), device=DEVICE))
    assert (w >= 0).all() and (w <= M).all() and abs(w.var().item() - 0.6) < 0.05  # Var(M Dir(1^M)_m) = (M-1)/(M+1) = 0.6
    assert torch.equal(t.boot_w[:8192], torch.ones(8192, M, device=DEVICE))


# --- (d) priority kernel ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_priority_kernel_matches_reference(seed):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    cap, B, min_p, lap_alpha, w_td = 256 * 64, 256, 1.0, 0.4, 0.01
    raw = 1.0 + 9.0 * torch.rand(cap, device=DEVICE, generator=gen)
    rec = 0.5 + 0.5 * torch.rand(cap, device=DEVICE, generator=gen)
    e = torch.empty(cap, M, device=DEVICE).exponential_(generator=gen)
    boot = M * e / e.sum(-1, keepdim=True)
    state = {"ref": [raw.clone(), (raw * rec).clone()], "got": [raw.clone(), (raw * rec).clone()]}
    bsum = (raw * rec).view(-1, 256).sum(1)
    rmin, rmax, td_ms = torch.full((), 1e8, device=DEVICE), torch.full((), -1e8, device=DEVICE), torch.full((), 0.5, device=DEVICE)
    ref_min, ref_max, ref_ms = 1e8, -1e8, 0.5
    for step in range(6):
        idx = torch.randint(0, 300, (B,), device=DEVICE, generator=gen) * 37 % cap
        idx[:8] = idx[100]
        idx[200:203] = idx[17]
        td = torch.randn(B, K, device=DEVICE, generator=gen).abs() * (3.0 if step % 2 else 0.3)
        td[5] = 0.0
        tgt = 10.0 * torch.randn(B, M, device=DEVICE, generator=gen)
        r, f = state["got"]
        rl._rlsvi_update_priorities_kernel[(B // rl.PRIORITY_ROWS,)](
            idx, td, tgt, boot, r.view(torch.int32), f.view(torch.int32), rec, bsum, rmin, rmax, td_ms,
            min_p, lap_alpha, w_td, B=B, NH=K, NHP=K, NM=M, NMP=M, ROWS=rl.PRIORITY_ROWS, num_warps=rl.PRIORITY_WARPS,
        )
        pair = td.view(B, M, 2).amax(-1)
        acc = torch.zeros(B, device=DEVICE)
        for m in range(M):
            acc = acc + boot[idx, m] * pair[:, m]
        p = torch.exp(torch.log((acc * (1.0 / M)).clamp_min(min_p)) * lap_alpha)
        rr, rf = state["ref"]
        rr.scatter_reduce_(0, idx, p, reduce="amax", include_self=False)
        rf.scatter_reduce_(0, idx, p * rec[idx], reduce="amax", include_self=False)
        ref_min, ref_max = min(ref_min, tgt.min().item()), max(ref_max, tgt.max().item())
        ref_ms = ref_ms + w_td * (td.square().mean().item() - ref_ms)
        torch.cuda.synchronize()
        torch.testing.assert_close(r, rr, rtol=2e-6, atol=0)
        torch.testing.assert_close(f, rf, rtol=2e-6, atol=0)
        torch.testing.assert_close(bsum, rf.view(-1, 256).sum(1), rtol=1e-5, atol=1e-4)
        assert rmin.item() == ref_min and rmax.item() == ref_max
        assert td_ms.item() == pytest.approx(ref_ms, rel=1e-5)
    assert not torch.equal(state["got"][0], raw)


def test_critic_joint_graph_runs(agent0):
    t = make_trainer(copy.deepcopy(agent0))
    t.add_bootstrap(0, t.buffer.capacity)
    torch.manual_seed(5)
    t._prepare_enc_segment()
    master0 = t.critic_opt.master.clone()
    t.capture()
    t.joint_block_graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(t.critic_opt.master).all() and not torch.equal(t.critic_opt.master, master0)
    assert torch.isfinite(t.metrics).all()
    assert t.tgt_s.shape == (256, M)


# --- (e) per-pair target refresh -----------------------------------------------------------------------------
def test_pair_target_refresh_matches_reference(agent0):
    agent = copy.deepcopy(agent0)
    args = make_args(compile=True)
    buf = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, DEVICE)
    buf.size = 3 * args.batch_size
    n = buf.size
    trainer = rl.FastRlsviCritic(agent, buf, args, DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(4)
    trainer.cached_oano[:n].copy_(torch.randn(n, trainer.oano_dim, device=DEVICE, generator=gen).bfloat16())
    trainer.cached_rew[:n].copy_(torch.randn(n, 1, device=DEVICE, generator=gen))
    trainer.cached_term[:n].copy_((torch.rand(n, 1, device=DEVICE, generator=gen) < 0.1).float())
    # near-deterministic, vertex-specific next actions (concentration 1e6) make sampled targets comparable
    means = 0.15 + 0.7 * torch.rand(n, M, agent.action_dim, device=DEVICE, generator=gen)
    trainer.cached_alpha[:n].copy_(1e6 * means)
    trainer.cached_beta[:n].copy_(1e6 * (1 - means))
    trainer.min_target.fill_(-1.0)
    trainer.max_target.fill_(1.0)  # active clipping

    def reference():
        nobs = trainer.cached_oano[:n, trainer.sa_dim :].float()
        enc_t, crit_t = agent.fixed_encoder_target, agent.critic_target
        tzs = enc_t.zs(nobs)
        ys = []
        for m in range(M):
            act = 2 * means[:, m] - 1
            q = crit_t(nobs, act, enc_t.zsa(tzs, act), tzs)[:, 2 * m : 2 * m + 2].amin(-1)
            ys.append(trainer.cached_rew[:n, 0] + args.gamma * (1 - trainer.cached_term[:n, 0]) * q.clamp(-1.0, 1.0))
        return torch.stack(ys, -1)

    for step in range(3):
        with torch.no_grad():
            for p in agent.critic_target.parameters():
                p.mul_(1.0 + 0.05 * step)
        trainer.target_version += 1
        trainer._refresh_body(refresh_policy=False, refresh_norm=False)
        eager = trainer.cached_targets[:n].clone()
        with torch.no_grad():
            ref = reference()
        scale = ref.abs().mean().item()
        assert (eager - ref).abs().mean().item() < 2e-2 * scale, step
        trainer.target_version += 1
        trainer.refresh_feature_cache(refresh_policy=False, refresh_norm=False)
        assert trainer._refresh_graph is not None and trainer._cached_enc_version == trainer.target_version
        torch.testing.assert_close(trainer.cached_targets[:n], eager, rtol=2e-3, atol=2e-3)
        assert (eager - eager.mean(-1, keepdim=True)).abs().mean().item() > 1e-3  # pairs really differ

    # refresh_policy: cached laws are the indexed actor at each vertex
    trainer._refresh_body(refresh_policy=True, refresh_norm=False)
    with torch.no_grad():
        nobs = trainer.cached_oano[:n, trainer.sa_dim :].float()
        v = rl.pair_vertices(M, device=DEVICE)
        for m in range(M):
            a, b = agent.policy(nobs, None, v[m].expand(n, M))
            torch.testing.assert_close(trainer.cached_alpha[:n, m], a, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(trainer.cached_beta[:n, m], b, rtol=1e-4, atol=1e-4)


# --- (f) C rollout v3 ----------------------------------------------------------------------------------------------
def _rollout_actor(seed=3):
    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import Encoder

    torch.manual_seed(seed)
    args = types.SimpleNamespace(actor_width=256, zs_dim=256, beta_head="mode_softplus", actor_arch="tanh",
                                 actor_blocks=3, index_width=64)
    actor = rl.PairIndexedZsActor(17, 6, args, M)
    encoder = Encoder(17, 6, 256, 256)
    with torch.no_grad():
        actor.head.weight.normal_(0.0, 0.1)
        actor.head.bias.normal_(0.0, 0.1)
        for p in actor.index.parameters():
            p.normal_(0.0, 0.1)
    return actor, encoder


def test_c_rollout_v3_fixed_and_sphere_modes():
    import test_fast_fused_rollout_indexed as v1t
    from test_fast_fused_rollout_indexed import T, _bits, _engine, _rel_err, _state, _torch_concentrations, _transfer_arrays

    from cleanrl.shared.fast_fused_rollout_indexed_v2 import FusedCheetahRolloutIndexed as V2
    from cleanrl.shared.fast_fused_rollout_indexed_v3 import FusedCheetahRolloutIndexed as V3

    actor, encoder = _rollout_actor()
    a = _engine(V2, actor, encoder, "mode_softplus", z_seed=99)
    b = _engine(V3, actor, encoder, "mode_softplus", z_seed=99)
    try:
        for rollout in range(2):
            ra, rb = a.engine.run(T), b.engine.run(T)
            assert ra[0] == rb[0] > 0
            for x, y in zip(ra[1:], rb[1:]):
                assert np.array_equal(_bits(x), _bits(y))
            for name, x in _transfer_arrays(a.transfer).items():
                assert np.array_equal(_bits(x), _bits(_transfer_arrays(b.transfer)[name])), (rollout, name)
            for name, x in _state(a).items():
                assert np.array_equal(_bits(x), _bits(_state(b)[name])), (rollout, name)
            assert np.array_equal(a.engine.step_z, b.engine.step_z)
            assert len(np.unique(b.engine.step_z.reshape(-1, M), axis=0)) > v1t.E  # sphere mode redraws z
    finally:
        for x in (a, b):
            x.engine.close()
            x.envs.close()

    assignment = rl.env_vertex_assignment(v1t.E, 4, M)
    fixed = np.zeros((v1t.E, M), np.float32)
    fixed[assignment >= 0] = rl.pair_vertices(M, device="cpu").numpy()[assignment[assignment >= 0]]
    s = _engine(V3, actor, encoder, "mode_softplus", z_seed=99, fixed_z=fixed)
    try:
        for _ in range(2):
            n_eps = s.engine.run(T)[0]
            assert n_eps > 0  # resets happened
            assert np.array_equal(s.engine.step_z, np.broadcast_to(fixed, s.engine.step_z.shape))
            assert np.array_equal(s.engine.z, fixed)
            tr = _transfer_arrays(s.transfer)
            alpha, beta = _torch_concentrations(actor, encoder, tr["observations"], s.engine.step_z)
            assert max(_rel_err(tr["behavior_alpha"], alpha), _rel_err(tr["behavior_beta"], beta)) < 1e-4
    finally:
        s.engine.close()
        s.envs.close()


# --- (g) index head and its trainer -------------------------------------------------------------------------
def test_index_head_zero_at_origin_and_odd(agent0):
    actor = agent0.actor
    gen = torch.Generator(device=DEVICE).manual_seed(2)
    obs = torch.randn(1024, agent0.state_dim, device=DEVICE, generator=gen)
    with torch.no_grad():
        zs = agent0.actor_encoder.zs(obs)
        assert torch.equal(actor(obs, zs, torch.zeros(1024, M, device=DEVICE)), actor(obs, zs))
        joint = torch.cat((actor.stem(obs), zs), -1)
        z = torch.randn(1024, M, device=DEVICE, generator=gen)
        assert actor.index(joint, z).abs().max().item() > 1e-3
        torch.testing.assert_close(actor.index(joint, -z), -actor.index(joint, z))


@pytest.mark.parametrize("capture", [False, True])
def test_index_steps_move_only_index_and_improve(agent0, capture):
    agent = copy.deepcopy(agent0)
    args = make_args(index_capture=capture, index_lr=1e-3, index_steps=24)
    trainer = rl.IndexTrainer(agent, args, DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(9)
    obs = torch.randn(args.batch_size, agent.state_dim, device=DEVICE, generator=gen)
    trainer.prepare(obs, obs)
    idx = torch.arange(args.index_batch, device=DEVICE)

    def evaluate():
        torch.manual_seed(1234)
        with torch.no_grad():
            return trainer.objective(idx, 16)[0].item()

    before = {n: p.detach().clone() for n, p in agent.state_dict().items()}
    critic_master = agent.critic.q1_w.detach().clone()
    alpha_t = 0.5
    trainer.alpha_t.fill_(alpha_t)
    start = evaluate()
    pre = trainer.measure("index/")
    trainer.train(alpha_t)
    torch.cuda.synchronize()
    end = evaluate()
    assert end > start, (start, end)
    after = agent.state_dict()
    for name, value in before.items():
        changed = not torch.equal(value, after[name])
        assert changed == name.startswith("actor.index."), name
    assert torch.equal(critic_master, agent.critic.q1_w)
    post = trainer.measure("index/")
    assert post["index/kl_mean"].item() >= 0 and torch.isfinite(torch.stack(list(post.values()))).all()
    assert post["index/shift_over_std"].item() != pre["index/shift_over_std"].item()


# --- (h) mean-row actor round ------------------------------------------------------------------------------------
def test_mean_row_round_moves_only_trunk(agent0):
    agent = copy.deepcopy(agent0)
    args = make_args()
    actor = rl.MeanRowActor(agent, args, DEVICE)
    assert actor.N == args.batch_size and actor.state_z.shape == (args.batch_size, M)
    gen = torch.Generator(device=DEVICE).manual_seed(11)
    obs = torch.randn(args.batch_size, agent.state_dim, device=DEVICE, generator=gen)
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(obs))
        native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-4, 1 - 1e-4)
        logprobs = (torch.distributions.Beta(alpha, beta).log_prob(native) - agent.log_action_scale).sum(-1)
    start = {n: p.detach().clone() for n, p in agent.actor.named_parameters()}
    torch.manual_seed(11)
    accepted = actor.train_rollout(obs, native, logprobs, critic_observations=obs, old_alpha=alpha, old_beta=beta,
                                   encoder_version=1, skip_distill=False)
    assert accepted in (0, 1) and np.isfinite(actor.last_report["joint_kl"])
    moved = {n: not torch.equal(p, start[n]) for n, p in agent.actor.named_parameters()}
    assert not any(v for n, v in moved.items() if n.startswith("index."))
    if accepted:
        assert any(v for n, v in moved.items() if not n.startswith("index."))
        assert 0 < actor.last_report["joint_kl"] <= args.actor_kl_target + 1e-9
