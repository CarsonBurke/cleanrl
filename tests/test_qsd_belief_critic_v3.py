"""qsd_belief_critic_v3's weight-belief filter against independent references.

1. One layer on a Gaussian linear model: a full-batch step at rho = 1 is the exact Bayesian posterior mean, and the
   eigenbasis std rotates back to the exact posterior covariance.
2. The curvature rows are autograd's dQ/dW factors at the drawn weights.
3. A fused critic step equals the filter update of autograd's per-row gradients of the +- draw loss (own-draw
   targets), each at the implicit Huber score for its innovation ratio, times the batch's implicit length from autograd's JVP.
4. The bootstrap target decomposes into the +- draw critics' mean and half-difference.
5. Whole segments recover a known signal from noisy targets.
6. Graph capture leaves the belief untouched and the replayed block advances it.
"""
import copy

import pytest
import torch
from torch.distributions import Beta

import cleanrl.ppo_continuous_action_qsd_belief_critic_v3 as belief
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import _recompute_block_sums_kernel
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)


def make_args(**overrides):
    return belief._base_validate_args(belief.Args(**dict(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_qsd_belief_critic_v3", total_timesteps=8000000, seed=1,
        env_threads=2, compile=False, actor_width=256, num_steps=512, history_span=8, history_decay=0.7071,
        critic_updates_per_rollout=2048,
    ) | overrides))


@pytest.fixture(scope="module")
def envs():
    env = make_training_env(make_args(), "test_qsd_belief_critic_v3")
    yield env
    env.close()


def make_trainer(envs, seed=1, **overrides):
    args = make_args(**overrides)
    torch.manual_seed(seed)
    agent = belief.FastEnsAgent(envs, args).to(DEVICE)
    buf = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, DEVICE)
    buf.size = buf.capacity
    buf.last.fill_(buf.capacity - 1)
    t = belief.BeliefCritic(agent, buf, args, DEVICE)
    with torch.no_grad():
        buf.raw_priority.uniform_(1.0, 3.0)
        buf.recency_weight.fill_(0.5)
        buf.eff_priority.copy_(buf.raw_priority * 0.5)
        t.cached_oano.normal_()
        t.cached_oano[:, t.s_dim : t.sa_dim].uniform_(-1, 1)
        t.cached_sa_emb[:, : t.sa_dim].copy_(t.cached_oano[:, : t.sa_dim])
        x = t.cached_sa_emb[:, : t.sa_dim].float()
        t.cached_prior.copy_(agent.critic.prior(x[:, : t.s_dim], x[:, t.s_dim :]))
        t.cached_rew.normal_(0.0, 3.0)
        t.cached_term.zero_()
        t.min_target.fill_(-1e6)
        t.max_target.fill_(1e6)
        agent.critic.td_ms.fill_(4.0)
        agent.critic_target.td_ms.fill_(4.0)
        if t.critic_target_minus is not None:
            t.critic_target_minus.td_ms.fill_(4.0)
        for layer in t.layers:  # move the online mean off the target mean
            layer.anchor.add_(0.02 * torch.randn_like(layer.anchor))
        t.commit()
        t._refresh_body(refresh_policy=True, refresh_norm=False, need_features=True)
        t._set_basis()
        t._refresh_body(refresh_policy=False, refresh_norm=False, need_features=True)
    _recompute_block_sums_kernel[(t.n_blocks,)](buf.eff_priority, t.block_sums, BLOCK=256)
    t._prepare_enc_segment()
    return t


def rel_err(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def test_linear_gaussian_posterior_is_exact(envs):
    t = make_trainer(envs, belief_sample=False)
    layer = t.layers[3]  # one output, so the Kronecker basis is exact
    K, d, rows = t.heads, layer.n_in + 1, 2048
    x = torch.randn(K, rows, layer.n_in, device=DEVICE) * torch.logspace(0, -2, layer.n_in, device=DEVICE)
    ones = torch.ones(K, rows, 1, device=DEVICE)
    homogeneous = torch.cat((x, ones), -1).double()
    y = torch.randn(K, rows, 1, device=DEVICE)
    s2, evidence = torch.full((K,), 0.7, device=DEVICE), torch.tensor(300.0, device=DEVICE)
    prior_mean = layer.anchor.clone().double()
    prior_mean = prior_mean + 0.05 * torch.randn_like(prior_mean)  # the prior need not sit at the current mean
    layer.prior_mean.copy_(prior_mean)
    layer.set_basis(x, ones)
    layer.curvature.copy_(layer.measure(x, ones))
    layer.set_width(s2, evidence)
    tau = 1.0 / layer.prior_var.double().flatten()
    layer.set_prior_offset()
    one = torch.ones(K, device=DEVICE)
    px, unit = layer.project(x, ones)
    layer.filter_precision(px, unit, torch.tensor(1.0, device=DEVICE), s2, one, evidence)
    residual = (homogeneous @ layer.anchor.double() - y).float()
    layer.apply(torch.bmm(px.mT, residual / rows) * layer.gain, one, one[:, None, None])
    precision = (300.0 / 0.7) * homogeneous.mT @ homogeneous / rows + tau[:, None, None] * torch.eye(d, device=DEVICE)
    rhs = (300.0 / 0.7) * homogeneous.mT @ y.double() / rows + tau[:, None, None] * prior_mean
    layer.commit()
    assert rel_err(layer.anchor, torch.linalg.solve(precision, rhs)) < 5e-3
    u = layer.u_in.double()
    covariance = u @ torch.diag_embed(layer.std.squeeze(-1).double().square()) @ u.mT
    assert rel_err(covariance, torch.linalg.inv(precision)) < 5e-3


def reference_q(t, weights, rows):
    """Heads' Q [K, n] from cached features as a function of per-layer [K, in + 1, out] weights."""
    emb = t.cached_sa_emb[rows].float()
    one = torch.ones(t.heads, emb.shape[0], 1, device=DEVICE)
    sa = emb[:, : t.sa_dim].expand(t.heads, -1, -1)
    p0 = torch.cat((sa, one), -1) @ weights[0]
    h0 = p0 / p0.abs().mean(-1, keepdim=True)
    h1 = torch.nn.functional.elu(torch.cat((h0, emb[:, t.sa_dim :].expand(t.heads, -1, -1), one), -1) @ weights[1])
    h2 = torch.nn.functional.elu(torch.cat((h1, one), -1) @ weights[2])
    return (torch.cat((h2, one), -1) @ weights[3]).squeeze(-1)


def test_curvature_rows_match_autograd(envs, monkeypatch):
    t = make_trainer(envs)
    fixed = torch.randint(0, t.buffer.capacity, (64,), device=DEVICE)
    monkeypatch.setattr(belief.torch, "searchsorted", lambda *a, **k: fixed)
    with torch.no_grad():
        inputs, grads = t._curvature_rows(64, -1.0)
    weights = [(layer.anchor - layer.noise).requires_grad_() for layer in t.layers]
    autograd = torch.autograd.grad(reference_q(t, weights, fixed).sum(), weights)
    for layer, x, g, ref in zip(t.layers, inputs, grads, autograd):
        x = torch.cat((x, torch.ones_like(x[..., :1])), -1)
        assert rel_err(x.mT @ g, ref) < 2e-3, layer.name


@pytest.mark.parametrize("sample", [True, False])
def test_critic_step_matches_autograd(envs, sample):
    t = make_trainer(envs, belief_sample=sample)
    if sample:
        assert t.cached_dev.abs().max() > 0 and all(layer.draw.abs().max() > 0 for layer in t.layers)
    recorded, belief_step = [], t._belief_step

    def record(rows):
        recorded.append(belief_step(rows))
        t.curvature_scale_used = t.curvature_scale.clone()
        return recorded[-1]

    t._belief_step = record
    for step_off in (1, 2):  # both draw signs
        sign = 1.0 - 2.0 * (step_off % 2) if sample else 0.0
        before = [layer.delta.clone() for layer in t.layers]
        td_rms = t.agent.critic.td_ms.sqrt().item()  # the step updates it after the forward
        with torch.no_grad():
            weights = [layer.anchor + layer.rotate(layer.delta + sign * layer.draw) for layer in t.layers]
            for layer, w in zip(t.layers, weights):
                assert torch.equal(layer.shadow[0], w[:, :-1].bfloat16()) or rel_err(layer.shadow[0], w[:, :-1]) < 4e-3
            t._crit_step_5k(step_off, log_metrics=False)
        rows = t.crit_idx.clone()
        weights = [w.detach().requires_grad_() for w in weights]
        q = reference_q(t, weights, rows) + t.agent.critic.prior_coef * td_rms * t.cached_prior[rows].T
        target = t.cached_targets[rows] + sign * t.cached_dev[rows].T
        assert rel_err(t.td_s.T, (q - target).abs()) < 2e-2
        # Per-row dQ/dW by autograd in a small number of rows gives J Sigma J'; the step takes clamp(td / (1 + it)).
        psi = (q - target).detach().clamp(-1.0, 1.0)
        ratio = torch.zeros_like(psi)
        for row in range(4):
            jac = torch.autograd.grad(q[:, row].sum(), weights, retain_graph=True)
            for layer, j in zip(t.layers, jac):
                ratio[:, row] += ((layer.u_in.mT @ j @ layer.u_out).square() * layer.gain).sum((1, 2)) / 256
        assert rel_err(recorded[-1][0][:, :4], ratio[:, :4]) < 5e-2
        implicit = ((q - target).detach() / (1.0 + recorded[-1][0])).clamp(-1.0, 1.0)
        scaled = (q * implicit).sum() / 256
        grads = [layer.u_in.mT @ g @ layer.u_out for layer, g in zip(t.layers, torch.autograd.grad(scaled, weights, retain_graph=True))]
        steps = [g * layer.gain for layer, g in zip(t.layers, grads)]
        # The batch scale from an autograd JVP of the joint direction.
        tangent = tuple(layer.rotate(v) for layer, v in zip(t.layers, steps))
        dq = torch.func.jvp(lambda *w: reference_q(t, w, rows), tuple(w.detach() for w in weights), tangent)[1]
        slope = sum((g * v).sum((1, 2)) for g, v in zip(grads, steps))
        bend = (dq.square() * (1.0 / (q - target).abs().detach()).clamp_max(1.0)).mean(-1)
        scale = recorded[-1][2]
        assert rel_err(scale, slope / (slope + bend)) < 2e-2
        for layer, old, v in zip(t.layers, before, steps):
            pull = layer.gain * layer.damping * t.curvature_scale_used[:, None, None]
            expected = scale[:, None, None] * (pull * (layer.prior_offset - old) - v)
            assert rel_err(layer.delta - old, expected) < 5e-2, (layer.name, step_off)


def test_target_decomposes_over_the_draw(envs):
    t = make_trainer(envs)
    n = 512
    rows = slice(0, n)
    args = (t.cached_oano[rows, t.sa_dim :], t.cached_target_zs[rows], t.cached_alpha[rows], t.cached_beta[rows],
            t.cached_rew[rows], t.cached_term[rows])
    t.pess_gate.fill_(1.0)
    with torch.no_grad():
        torch.manual_seed(5)
        targets, dev, _ = t._eval_target_chunk(*args)
        torch.manual_seed(5)
        actions = 2.0 * Beta(args[2], args[3]).sample((2,)).clamp(1e-6, 1 - 1e-6) - 1.0
        q = []
        for module in (t.agent.critic_target, t.critic_target_minus):
            per_draw = []
            for a in actions:
                enc = t.agent.fixed_encoder_target
                zs = t.cached_target_zs[rows].float()
                per_draw.append(module(args[0].float(), a, enc.zsa(zs, a), zs))
            q.append(torch.stack(per_draw).mean(0))
        mean = t.cached_rew[rows, 0] + t.args.gamma * (0.5 * (q[0] + q[1])).mean(-1)
        half = t.args.gamma * 0.5 * (q[0] - q[1])
    assert rel_err(targets, mean) < 1e-2
    assert rel_err(dev, half) < 5e-2


def test_capture_preserves_the_belief(envs):
    t = make_trainer(envs, critic_graph_block_size=8)
    names = ("anchor", "delta", "curvature", "std", "draw", "u_in", "target_mean")
    before = [[getattr(layer, n).clone() for n in names] for layer in t.layers]
    noise, shadow = t.noise_ema.clone(), t.critic_opt.shadow.clone()
    t.capture()
    for layer, values in zip(t.layers, before):
        assert all(torch.equal(getattr(layer, n), v) for n, v in zip(names, values))
    assert torch.equal(t.noise_ema, noise) and torch.equal(t.critic_opt.shadow, shadow)
    t.joint_block_graph.replay()
    torch.cuda.synchronize()
    replayed = [layer.delta.clone() for layer in t.layers]
    assert all(torch.isfinite(d).all() and d.abs().max() > 0 for d in replayed)
    assert t.critic_opt.step_t.item() == 8
    t.commit()
    anchors = [layer.anchor.clone() for layer in t.layers]
    t.commit()  # idempotent, and the shadow is the posterior mean
    for layer, anchor in zip(t.layers, anchors):
        assert torch.equal(layer.anchor, anchor)
        assert torch.equal(layer.shadow[0], anchor[:, :-1].bfloat16())


def test_gain_std_restores_the_mean(envs):
    t = make_trainer(envs)
    actor = belief.FastEnsActorV1(t.agent, t.args, DEVICE)
    n = actor.N0
    actor.critic_observations[:n].copy_(t.cached_oano[:n, : t.s_dim].float())
    actor._mean_terms = actor.state_terms(actor.critic_observations[:n])
    t.commit()
    shadow = t.critic_opt.shadow.clone()
    old = (torch.full((n, t.a_dim), 3.0, device=DEVICE), torch.full((n, t.a_dim), 3.0, device=DEVICE))
    new = (old[0] + 1.0, old[1].clone())
    actor._mean_terms = actor.state_terms(actor.critic_observations[:n])
    within, across = t.gain_std(actor, old, new, 3)
    assert torch.equal(t.critic_opt.shadow, shadow)
    assert within > 0 and across > 0


def test_modes_share_the_initial_critic(envs):
    """--no-critic-belief is speed_v1's trainer; the belief starts from the same weights."""
    t = make_trainer(envs)
    assert issubclass(belief.BeliefCritic, belief.FastEnsCriticV1)
    args = make_args()
    torch.manual_seed(1)
    agent = belief.FastEnsAgent(envs, args).to(DEVICE)
    fresh = belief.BeliefCritic(agent, copy.copy(t.buffer), args, DEVICE)
    for layer in fresh.layers:
        assert torch.equal(layer.anchor[:, :-1], layer.master[0]) and torch.equal(layer.target_mean, layer.anchor)


@pytest.mark.parametrize("sample", [True, False])
def test_segments_recover_the_signal(envs, sample):
    """A reward signal in s under iid noise: after 8 target periods the mean head recovers it, not the noise."""
    t = make_trainer(envs, belief_sample=sample)
    with torch.no_grad():
        signal = 5.0 * torch.tanh(t.cached_oano[:, 0].float())
        t.cached_rew.add_(signal[:, None])
        for _ in range(8):
            t.train_segment(256, refresh_policy=False, refresh_norm=False)
        rows = slice(0, 8192)
        q = t._forward(t.cached_sa_emb[rows].float())[-1].mean(0)
    assert torch.isfinite(t.critic_opt.master).all()
    s, q = signal[rows] - signal[rows].mean(), q - q.mean()
    slope = (q * s).mean() / s.square().mean()
    assert 0.8 < slope < 1.2
    assert (q - slope * s).std() < 0.3 * s.std()


def test_curvature_growth_within_a_period_is_stable(envs):
    """An output layer far too small for its targets must grow > 10x inside one period without overshooting."""
    t = make_trainer(envs, belief_sample=False)
    with torch.no_grad():
        q3 = t.layers[3]
        q3.anchor.mul_(0.02)
        q3.target_mean.copy_(q3.anchor)
        t.commit()
        t.cached_rew.add_(60.0 + 40.0 * torch.tanh(t.cached_oano[:, :1].float()))
        worst = []
        for _ in range(4):
            t.train_segment(256, refresh_policy=False, refresh_norm=False)
            worst.append(t.fitted_td_ms.sqrt().item())
    assert max(worst[1:]) < 40.0, worst
