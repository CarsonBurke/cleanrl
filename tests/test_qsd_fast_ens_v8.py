"""Contracts for qsd_fast_ens_v8 (HL-Gauss K-head critic, multi-step zsa dynamics loss).

1. signed-sqrt transform round-trips; the HL-Gauss projection has unit mass and mean u_y (Poisson ripple).
2. The zero-mean MaxEnt q3_b init puts Q(init) at ~0 on the asymmetric [-25, 65] support.
3. The fp32 readout Q_k = h^-1(E_p[u]) matches an explicit per-head eager reference on every path.
4. The fused Triton HL step (fwd, bwd-dx, dW+Adam) matches a torch autograd reference of the per-head CE.
5. The defaults (scalar, H = 1) reproduce the base, qsd_fast_ens_v7 (= v6's algorithm), bitwise; H = 4 masks and trains.
"""
import importlib.util
import math
from pathlib import Path

import numpy as np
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


v8 = _load("ppo_continuous_action_qsd_fast_ens_v8")
v6 = _load("ppo_continuous_action_qsd_fast_ens_v7")  # the base (= v6 + the width-generic rollout)
DEVICE = torch.device("cuda")


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)


def build(module, **overrides):
    args = module._base_validate_args(module.Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_qsd_fast_ens_v8",
        total_timesteps=8000000, seed=1, env_threads=2, rank_credit=False, **{"compile": False, **overrides},
    ))
    envs = make_training_env(args, "test_qsd_fast_ens_v8")
    try:
        torch.manual_seed(1)
        agent = module.FastEnsAgent(envs, args).to(DEVICE)
    finally:
        envs.close()
    buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, DEVICE)
    return args, agent, buffer


def fill(args, agent, buffer, slots, done_rows=()):
    """`slots` synthetic rollouts; done_rows: (slot, step, env, field) with field in {terminations, truncations}."""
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


# ---------------------------------------------------------------- transform / projection / init
def test_signed_sqrt_round_trip():
    x = torch.cat((torch.linspace(-1e4, 1e4, 200001, dtype=torch.float64), torch.tensor([0.0, -1e-9, 1e-9, 1750.25])))
    torch.testing.assert_close(v8.signed_sqrt_inv(v8.signed_sqrt(x)), x, rtol=1e-12, atol=1e-9)
    u = torch.linspace(-30, 70, 10001, dtype=torch.float64)
    torch.testing.assert_close(v8.signed_sqrt(v8.signed_sqrt_inv(u)), u, rtol=1e-12, atol=1e-12)
    assert v8.signed_sqrt(torch.tensor(1750.0)).item() == pytest.approx(math.sqrt(1751.0) - 1.0)


def test_hl_gauss_projection_mass_and_mean():
    support32 = v8.hl_support(101, -25.0, 65.0)
    support = -25.0 + 0.9 * torch.arange(101, dtype=torch.float64)  # the exact grid (fp32 rounds u_b by < 1e-5)
    assert (support32.double() - support).abs().max().item() < 1e-5
    du = (support[1] - support[0]).item()
    assert du == pytest.approx(0.9) and support[0].item() == -25.0 and support[-1].item() == pytest.approx(65.0)
    sigma = 0.75 * du
    u_y = torch.linspace(-30.0, 70.0, 20001, dtype=torch.float64)
    q = v8.hl_gauss_probs(u_y, support, sigma)
    assert (q >= 0).all()
    torch.testing.assert_close(q.sum(-1), torch.ones_like(u_y), rtol=0, atol=1e-12)
    mean = q @ support
    interior = (u_y > support[0] + 6 * sigma) & (u_y < support[-1] - 6 * sigma)
    # Poisson-summation ripple of a sigma = 0.75 du Gaussian binned on a uniform grid: <= 4.32e-6.
    assert (mean[interior] - u_y[interior]).abs().max().item() < 4.4e-6
    near = (u_y > support[0] + 3 * sigma) & (u_y < support[-1] - 3 * sigma)  # hl_clip_frac's margin
    assert (mean[near] - u_y[near]).abs().max().item() < 2e-3
    var = q @ support.square() - mean.square()
    assert var[interior].mean().item() == pytest.approx(sigma**2 + du**2 / 12, rel=1e-4)  # Sheppard
    # Outside the support the target is the clipped one (pulled inward by the truncation renormalization).
    assert torch.equal(q[u_y < -26], q[u_y < -26][:1].expand_as(q[u_y < -26]))


def test_zero_mean_maxent_init_gives_q_near_zero():
    support = v8.hl_support(101, -25.0, 65.0)
    c = v8.zero_mean_maxent_tilt(support)
    assert c == pytest.approx(0.033197167, rel=1e-6)
    assert abs((torch.softmax(-c * support.double(), 0) * support.double()).sum().item()) < 1e-12
    args, agent, _ = build(v8, critic_dist="hlgauss")
    for critic in (agent.critic, agent.critic_target):
        assert critic.q3_w.shape == (8, 256, 101) and critic.q3_b.shape == (8, 1, 101)
        torch.testing.assert_close(critic.q3_b.detach()[:, 0], (-c * support.to(DEVICE)).expand(8, -1))
    gen = torch.Generator(device=DEVICE).manual_seed(3)
    states = torch.randn(4096, agent.state_dim, device=DEVICE, generator=gen)
    actions = 2 * torch.rand(4096, agent.action_dim, device=DEVICE, generator=gen) - 1
    with torch.no_grad():
        zs = agent.encoder.zs(states)
        q = agent.critic(states, actions, agent.encoder.zsa(zs, actions), zs)
    assert abs(q.mean().item()) < 5.0, q.mean().item()
    assert q.abs().mean().item() < 20.0


# ---------------------------------------------------------------- readout
def explicit_readout(h2, w, b, support):
    """Per-head loop: logits -> softmax -> E[u] -> h^-1, written without the module helpers."""
    out = []
    for k in range(h2.shape[0]):
        p = torch.softmax(h2[k].double() @ w[k].double() + b[k].double(), -1)
        u = p @ support.double()
        out.append(torch.sign(u) * ((u.abs() + 1) ** 2 - 1))
    return torch.stack(out)


def test_readout_matches_eager_reference():
    args, agent, _ = build(v8, critic_dist="hlgauss")
    critic, encoder = agent.critic, agent.encoder
    gen = torch.Generator(device=DEVICE).manual_seed(4)
    with torch.no_grad():  # a trained-looking head: sharp, varied logits around Q ~ 1700 (u ~ 40)
        critic.q3_w.mul_(8.0)
        critic.q3_b.copy_(-0.5 * (critic.hl_support - 40.0).square().expand_as(critic.q3_b) / 4.0)
    n, d = 512, 3
    states = torch.randn(n, agent.state_dim, device=DEVICE, generator=gen)
    actions = 2 * torch.rand(d, n, agent.action_dim, device=DEVICE, generator=gen) - 1
    _, zsa1, q0_s, q1_zs = v8.precompute_ensemble_state_terms(encoder, critic, states, dtype=torch.float32)
    with torch.no_grad():
        fast = v8.eval_heads_from_terms(
            encoder, critic, actions, zsa1, q0_s, q1_zs, state_dim=agent.state_dim, zs_dim=256, dtype=torch.float32,
        )  # [D, N, K] without the prior
        for j in range(d):
            zs = encoder.zs(states)
            a = actions[j]
            k = critic.heads
            sa = torch.cat((states, a), -1).expand(k, -1, -1)
            emb = torch.cat((encoder.zsa(zs, a), zs), -1).expand(k, -1, -1)
            h0 = v8.avg_l1_norm(torch.baddbmm(critic.q0_b, sa, critic.q0_w))
            h1 = F.elu(torch.baddbmm(critic.q1_b, torch.cat((h0, emb), -1), critic.q1_w))
            h2 = F.elu(torch.baddbmm(critic.q2_b, h1, critic.q2_w))
            ref = explicit_readout(h2, critic.q3_w, critic.q3_b, critic.hl_support).T  # [N, K]
            assert 1000 < ref.mean().item() < 2500
            prior = critic.prior_scale() * critic.prior(states, a)
            torch.testing.assert_close(critic(states, a, encoder.zsa(zs, a), zs).double() - prior.double(), ref, rtol=1e-5, atol=5e-3)
            torch.testing.assert_close(fast[j].double(), ref, rtol=1e-4, atol=0.05)  # TF32 bmm chain


# ---------------------------------------------------------------- Triton HL step vs torch
def test_triton_hl_step_matches_torch_reference():
    args, agent, buffer = build(v8, critic_dist="hlgauss")
    fill(args, agent, buffer, 1)
    trainer = v8.FastEnsCriticV1(agent, buffer, args, DEVICE)
    trainer.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
    c, K, NB = agent.critic, trainer.heads, agent.critic.hl_bins
    gen = torch.Generator(device=DEVICE).manual_seed(9)
    with torch.no_grad():  # non-trivial head, targets spread over the support incl. a few beyond it, live prior
        off = trainer.critic_opt.offsets["q3_w"]
        trainer.critic_opt.master[off : off + c.q3_w.numel()].mul_(6.0)
        trainer.critic_opt.shadow.copy_(trainer.critic_opt.master.bfloat16())
        tg = torch.cat((1500 + 300 * torch.randn(buffer.size - 64, device=DEVICE, generator=gen),
                        torch.linspace(-900.0, 5000.0, 64, device=DEVICE)))
        trainer.cached_targets[: buffer.size].copy_(tg)
        c.td_ms.fill_(400.0)
    idx = torch.cat((torch.randint(0, buffer.size - 64, (192,), device=DEVICE, generator=gen),
                     torch.arange(buffer.size - 64, buffer.size, device=DEVICE)))
    params = {name: getattr(c, name).detach().float().clone().requires_grad_(True)
              for name in ("q0_w", "q0_b", "q1_w", "q1_b", "q2_w", "q2_b", "q3_w", "q3_b")}

    # Reference forward with the kernel's bf16 roundings (h0, h1, h2 stored bf16; fp32 accumulation, no TF32).
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    emb_all = trainer.cached_sa_emb[idx].float()
    sa, emb = emb_all[:, : trainer.sa_dim], emb_all[:, trainer.sa_dim :]
    rb = lambda t: t + (t.bfloat16().float() - t).detach()  # noqa: E731 (bf16-rounded value, identity gradient)
    p0 = torch.baddbmm(params["q0_b"], sa.expand(K, -1, -1), params["q0_w"])
    h0 = rb(p0 / p0.abs().mean(-1, keepdim=True).clamp_min(1e-8))
    h1 = rb(F.elu(torch.baddbmm(params["q1_b"], torch.cat((h0, emb.expand(K, -1, -1)), -1), params["q1_w"])))
    h2 = rb(F.elu(torch.baddbmm(params["q2_b"], h1, params["q2_w"])))
    logits = torch.baddbmm(params["q3_b"], h2, params["q3_w"])  # [K, B, NB]
    logp = torch.log_softmax(logits, -1)
    support = c.hl_support
    u_mean = logp.exp() @ support
    delta = (c.prior_coef * c.td_ms.sqrt() * trainer.cached_prior[idx]).T  # [K, B]
    y = trainer.cached_targets[idx]
    q_tgt = v8.hl_gauss_probs(v8.signed_sqrt(y - delta), support, c.hl_sigma)
    ce = -(q_tgt * logp).sum(-1)  # [K, B]
    ce.mean(1).sum().backward()
    pred = v8.signed_sqrt_inv(u_mean) + delta
    torch.backends.cuda.matmul.allow_tf32 = tf32

    trainer.crit_idx.copy_(idx)
    trainer._crit_step_hl(1, log_metrics=False)
    torch.cuda.synchronize()
    stat = trainer.hl_stat_s
    # bf16 storage of h0/h1/h2: an accumulation-order difference occasionally flips one rounding, which the
    # sharp head turns into a ~1e-2 u-shift on isolated (row, head) cells. Bound the bulk and the outliers.
    def close(x, ref, atol, outlier, rtol=0.0):
        ref = ref.detach().double()
        err = (x.double() - ref).abs() / (1.0 + rtol / max(atol, 1e-12) * ref.abs())
        assert (err <= atol).float().mean().item() > 0.99 and err.max().item() < outlier, err.max().item()

    close(stat[0], u_mean.T, 2e-3, 0.05)
    # Q = h^-1(u): dQ/du = 2(|u| + 1), so the u tolerance scales by up to ~2 x 66 at the support's top.
    close(trainer.pred_s / (2 * (stat[0].abs() + 1)), pred.T / (2 * (stat[0].abs() + 1)), 2e-3, 0.05)
    close(trainer.td_s / (2 * (stat[0].abs() + 1)), (pred - y).abs().T / (2 * (stat[0].abs() + 1)), 2e-3, 0.05)
    p64 = logp.detach().double().exp()
    var64 = p64 @ support.double().square() - (p64 @ support.double()).square()
    close(stat[1], var64.T, 5e-3, 0.1, rtol=5e-3)
    close(stat[2], ce.T, 5e-3, 0.1)
    u_y = v8.signed_sqrt(y - delta)
    near = (u_y < c.hl_lo + 3 * c.hl_sigma) | (u_y > c.hl_hi - 3 * c.hl_sigma)
    assert near.any() and torch.equal(stat[3].bool(), near.T)
    # Gradients: after Adam step 1, m = (1 - beta1) g.
    oc = trainer.critic_opt
    for name, p in params.items():
        off = oc.offsets[name]
        g_kernel = oc.m[off : off + p.numel()].view(p.shape) / (1.0 - oc.beta1)
        err = ((g_kernel - p.grad).norm() / p.grad.norm()).item()
        assert err < 2e-2, f"{name}: rel grad err {err:.4f}"
    # The padded bins never move and the logged metrics are finite.
    assert torch.isfinite(trainer.dlog_s).all() and (trainer.dlog_s[..., NB:] == 0).all()


# ---------------------------------------------------------------- defaults == v6, H = 4
def test_default_path_matches_base():
    assert v8.Args.critic_dist == "scalar" and v8.Args.zsa_horizon == 1
    runs = []
    for module in (v6, v8):
        args, agent, buffer = build(module)
        fill(args, agent, buffer, 2, done_rows=((0, 100, 3, "terminations"), (1, 500, 7, "truncations")))
        trainer = module.FastEnsCriticV1(agent, buffer, args, DEVICE)
        torch.manual_seed(123)
        torch.cuda.manual_seed(123)
        # Lock-step eager joint steps with exact block sums before each one: the base's priority kernel adds
        # its block-sum deltas with intra-program atomics, whose order (and so the next LAP sample) is not
        # run-to-run bitwise, even v7 vs v7. Everything else must be bitwise: sampling, fwd/bwd/Adam, encoder.
        trainer.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
        trainer._prepare_enc_segment()
        for step in range(48):
            module._recompute_block_sums_kernel[(trainer.n_blocks,)](buffer.eff_priority, trainer.block_sums, BLOCK=256)
            trainer._run_joint_steps(1)
        trainer.hard_update(refresh_policy=True, refresh_norm=True)
        metrics = trainer.metrics.clone()
        torch.cuda.synchronize()
        runs.append((agent, trainer, buffer, metrics))
    (a6, t6, b6, m6), (a8, t8, b8, m8) = runs
    assert t6.metric_names == t8.metric_names
    for x6, x8 in (
        (t6.critic_opt.master, t8.critic_opt.master), (t6.encoder_opt.master, t8.encoder_opt.master),
        (t6.critic_opt.m, t8.critic_opt.m), (t6.encoder_opt.v, t8.encoder_opt.v),
        (b6.raw_priority, b8.raw_priority), (b6.eff_priority, b8.eff_priority),
        (t6.cached_targets, t8.cached_targets), (a6.critic.td_ms, a8.critic.td_ms),
    ):
        assert torch.equal(x6, x8)
    assert torch.equal(m6, m8)
    for p6, p8 in zip(a6.critic_target.parameters(), a8.critic_target.parameters()):
        assert torch.equal(p6, p8)
    states = torch.randn(256, a6.state_dim, device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(2))
    actions = 2 * torch.rand(2, 256, a6.action_dim, device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(3)) - 1
    for dt in (torch.float16, torch.float32):
        q = []
        for module, agent in ((v6, a6), (v8, a8)):
            _, zsa1, q0_s, q1_zs = module.precompute_ensemble_state_terms(agent.fixed_encoder, agent.critic, states, dtype=dt)
            with torch.no_grad():
                q.append(module.eval_heads_from_terms(
                    agent.fixed_encoder, agent.critic, actions, zsa1, q0_s, q1_zs,
                    state_dim=agent.state_dim, zs_dim=256, dtype=dt,
                ))
        assert torch.equal(*q)


def test_multistep_mask_and_training():
    args, agent, buffer = build(v8, zsa_horizon=4)
    E = args.num_envs
    fill(args, agent, buffer, 2, done_rows=((1, 10, 2, "terminations"), (1, 20, 5, "truncations")))
    trainer = v8.FastEnsCriticV1(agent, buffer, args, DEVICE)
    trainer.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
    slot1 = args.batch_size
    rt = trainer.cached_rtilde[: buffer.size]
    assert abs(rt.mean().item()) < 1e-5 and rt.std().item() == pytest.approx(1.0, rel=1e-4)
    starts = torch.tensor([
        slot1 + 9 * E + 2,     # terminal at step 10 (h = 1 row): h <= 2 valid
        slot1 + 10 * E + 2,    # starts ON the terminal row: only h = 1
        slot1 + 18 * E + 5,    # truncation at step 20 (h = 2 row): h <= 3 valid
        slot1 + 1022 * E + 0,  # two steps before the slot end: h <= 2
        1023 * E + 4,          # last step of slot 0: only h = 1 (the next slot is another rollout)
        slot1 + 300 * E + 9,   # clean: all 4
    ], device=DEVICE)
    rows, m = trainer._ms_rows(starts)
    expected = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]], device=DEVICE)
    assert torch.equal(m, expected.float())
    assert torch.equal(rows[-1], starts[-1] + E * torch.arange(4, device=DEVICE))
    assert torch.equal(rows[-2], starts[-2].expand(4)) and torch.equal(rows[3, 2:], starts[3].expand(2))  # no next slot

    enc0 = trainer.encoder_opt.master.clone()
    out = trainer.train_segment(64)
    torch.cuda.synchronize()
    named = dict(zip(trainer.metric_names, out.tolist()))
    assert all(math.isfinite(v) for v in named.values()), named
    assert named["zsa_reward_loss"] > 0 and 0.9 < named["zsa_valid_frac"] <= 1.0 and named["encoder_loss"] > 0
    assert torch.isfinite(trainer.encoder_opt.master).all() and not torch.equal(enc0, trainer.encoder_opt.master)
    assert trainer.rhead.abs().sum().item() > 0
    torch.testing.assert_close(trainer.encoder_opt.shadow, trainer.encoder_opt.master.bfloat16(), rtol=0, atol=0)
    assert int(trainer.encoder_opt.step_t.item()) == 64


def test_fused_multistep_step_matches_autograd():
    """The 4 fused H-step kernels vs torch.func.grad of the eager _ms_loss on the same starts: mask, losses and
    the gradients of every encoder tensor and the reward head (read back as m / (1 - beta1) after Adam step 1)."""
    args, agent, buffer = build(v8, zsa_horizon=4)
    E = args.num_envs
    fill(args, agent, buffer, 2, done_rows=((1, 10, 2, "terminations"), (1, 20, 5, "truncations")))
    trainer = v8.FastEnsCriticV1(agent, buffer, args, DEVICE)
    trainer.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
    gen = torch.Generator(device=DEVICE).manual_seed(13)
    special = torch.tensor([args.batch_size + 9 * E + 2, args.batch_size + 10 * E + 2, args.batch_size + 18 * E + 5,
                            args.batch_size + 1022 * E, 1023 * E + 4], device=DEVICE)
    starts = torch.cat((special, torch.randint(0, buffer.size, (256 - len(special),), device=DEVICE, generator=gen)))
    with torch.no_grad():
        trainer.rhead.copy_(0.3 * torch.randn(trainer.rhead.shape, device=DEVICE, generator=gen))
        trainer.enc_cursor.zero_()
        trainer.enc_seg_idx[0].copy_(starts)
    oe = trainer.encoder_opt
    oe.m.zero_(), oe.v.zero_(), oe.step_t.zero_()
    trainer.rhead_m.zero_(), trainer.rhead_v.zero_()

    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    g_master, g_rhead, lat, rew, valid = trainer._ms_grad(oe.master.clone(), trainer.rhead.clone(), starts)
    torch.backends.cuda.matmul.allow_tf32 = tf32
    _, m_ref = trainer._ms_rows(starts)

    trainer.enc_loss_acc.zero_(), trainer.rew_loss_acc.zero_(), trainer.valid_acc.zero_()
    trainer._enc_step_ms(1, log_loss=True)
    torch.cuda.synchronize()
    assert torch.equal(trainer.ms_m_s.view(4, 256).T, m_ref)
    assert trainer.valid_acc.item() == pytest.approx(valid.item(), rel=1e-6)
    assert trainer.enc_loss_acc.item() == pytest.approx(lat.item(), rel=2e-2)
    assert trainer.rew_loss_acc.item() == pytest.approx(rew.item(), rel=2e-2)
    for name, off, shape in trainer.enc_layout:
        n = shape.numel()
        ref = g_master[off : off + n]
        got = oe.m[off : off + n] / (1.0 - oe.beta1)
        err = ((got - ref).norm() / ref.norm()).item()
        assert err < 3e-2, f"{name}: rel grad err {err:.4f}"
    got = trainer.rhead_m / (1.0 - oe.beta1)
    assert ((got - g_rhead).norm() / g_rhead.norm()).item() < 1e-2
    torch.testing.assert_close(oe.shadow, oe.master.bfloat16(), rtol=0, atol=0)
