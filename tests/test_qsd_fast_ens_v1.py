"""Parity tests for qsd_fast_ens_v1's K-head critic engine.

1. K=2, no prior: the head-axis kernels, target and Qbar eval reproduce fast_v6's twin path bitwise.
2. K=8 with the prior: one fused critic step (fwd, bwd-dx, dW+Adam, priorities, td_ms EMA) vs a
   plain fp32 torch reference of the ensemble step (lap_huber summed over heads).
3. K=8 init/forward parity with qsd_opt_v2's EnsembleCritic, and the ens_pess target vs reference.
"""
import copy
import importlib.util
import math
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta

import cleanrl.ppo_continuous_action_q_sale_delight_fast_v6 as v6
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v1 import FastAgent, PackedTwinCritic, precompute_critic_state_terms
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import _recompute_block_sums_kernel
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    Critic,
    avg_l1_norm,
    lap_huber,
    make_training_env,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.runtime import configure_runtime

# QSD_FAST_ENS_TRAINER repoints these contracts at a later version (e.g. qsd_fast_ens_v2).
_TRAINER = Path(os.environ.get(
    "QSD_FAST_ENS_TRAINER",
    str(Path(__file__).resolve().parents[1] / "cleanrl" / "ppo_continuous_action_qsd_fast_ens_v1.py"),
))
_spec = importlib.util.spec_from_file_location(f"cleanrl.{_TRAINER.stem}", _TRAINER)
ens = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ens)

DEVICE = torch.device("cuda")
CRITIC_PARAMS = ("q0_w", "q0_b", "q1_w", "q1_b", "q2_w", "q2_b", "q3_w", "q3_b")


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)


def make_args(module, **overrides):
    return module._base_validate_args(module.Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_qsd_fast_ens_v1",
        total_timesteps=8000000, seed=1, env_threads=2, compile=False, rank_credit=False, **overrides,
    ))


def make_buffer(args, agent, priority):
    b = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, DEVICE)
    b.size = b.capacity
    b.last.fill_(b.capacity - 1)
    b.eff_priority.fill_(priority)
    b.raw_priority.fill_(priority)
    b.recency_weight.fill_(0.85)
    return b


def fill_caches(trainers, seed=3):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    t0 = trainers[0]
    sa_emb = torch.randn(t0.cached_sa_emb.shape, device=DEVICE, generator=gen).bfloat16()
    sa_emb[:, t0.s_dim : t0.sa_dim].uniform_(-1, 1, generator=gen)
    oano = torch.randn(t0.cached_oano.shape, device=DEVICE, generator=gen).bfloat16()
    tzs = torch.randn(t0.cached_target_zs.shape, device=DEVICE, generator=gen).bfloat16()
    targets = torch.randn(t0.cached_targets.shape, device=DEVICE, generator=gen) * 10.0
    conc = 1.0 + 4.0 * torch.rand(t0.cached_alpha.shape, device=DEVICE, generator=gen)
    rew = torch.randn(t0.cached_rew.shape, device=DEVICE, generator=gen)
    term = (torch.rand(t0.cached_term.shape, device=DEVICE, generator=gen) < 0.05).float()
    for t in trainers:
        t.cached_sa_emb.copy_(sa_emb)
        t.cached_oano.copy_(oano)
        t.cached_target_zs.copy_(tzs)
        t.cached_targets.copy_(targets)
        t.cached_alpha.copy_(conc)
        t.cached_beta.copy_(conc.flip(0))
        t.cached_rew.copy_(rew)
        t.cached_term.copy_(term)
        t.min_target.fill_(-1e4)
        t.max_target.fill_(1e4)
        _recompute_block_sums_kernel[(t.n_blocks,)](t.buffer.eff_priority, t.block_sums, BLOCK=256)


@pytest.fixture(scope="module")
def env_args():
    args = make_args(v6)
    envs = make_training_env(args, "test_qsd_fast_ens_v1")
    yield envs
    envs.close()


def test_k2_reproduces_twin_path(env_args):
    envs = env_args
    args6 = make_args(v6)
    argsE = make_args(ens, ensemble_heads=2, prior_coef=0.0, target="twin_min")
    torch.manual_seed(1)
    agent6 = FastAgent(envs, args6).to(DEVICE)
    agentE = ens.FastEnsAgent(envs, argsE).to(DEVICE)
    missing, unexpected = agentE.load_state_dict(agent6.state_dict(), strict=False)
    # ens_v4+ adds the (zero-output) index head to the actor; its weights have no twin counterpart.
    assert not unexpected and all("prior" in m or "td_ms" in m or m.startswith("actor.index.") for m in missing)
    for name in CRITIC_PARAMS:
        assert torch.equal(getattr(agent6.critic, name), getattr(agentE.critic, name))

    t6 = v6.FastCriticV6(agent6, make_buffer(args6, agent6, 1e-3), args6, DEVICE)
    tE = ens.FastEnsCriticV1(agentE, make_buffer(argsE, agentE, 1e-3), argsE, DEVICE)
    fill_caches([t6, tE])

    # Critic steps (sampling, fwd, bwd-dx, dW+Adam, priorities): bitwise equal. Block sums are
    # re-synced exactly before each step: their float atomic_add order is nondeterministic in v6 too.
    # LAP overwrite (ens_v6+) equals fast_v6's atomic_max only while no sampled priority decreases: from
    # the uniform 1e-3 fill that holds for the first step, after which sampling legitimately diverges.
    fixes = getattr(ens, "PARITY_FIXES", frozenset())
    for step in range(1, 2 if "lap_overwrite" in fixes else 4):
        for t in (t6, tE):
            _recompute_block_sums_kernel[(t.n_blocks,)](t.buffer.eff_priority, t.block_sums, BLOCK=256)
            torch.manual_seed(100 + step)
            t._crit_step_5k(step, log_metrics=False)
        torch.cuda.synchronize()
        assert torch.equal(t6.crit_idx, tE.crit_idx)
    for a, b, what in (
        (t6.critic_opt.master, tE.critic_opt.master, "master"),
        (t6.critic_opt.m, tE.critic_opt.m, "adam m"),
        (t6.critic_opt.v, tE.critic_opt.v, "adam v"),
        (t6.critic_opt.shadow, tE.critic_opt.shadow, "bf16 shadow"),
        (t6.td_s, tE.td_s, "td"),
        (t6.pred_s, tE.pred_s, "pred"),
        (t6.buffer.raw_priority, tE.buffer.raw_priority, "raw priority"),
        (t6.buffer.eff_priority, tE.buffer.eff_priority, "eff priority"),
        (t6.running_min, tE.running_min, "running min"),
        (t6.running_max, tE.running_max, "running max"),
    ):
        assert torch.equal(a, b), f"K=2 {what} differs from fast_v6: {(a.float() - b.float()).abs().max().item():.3e}"
    assert torch.allclose(t6.block_sums, tE.block_sums, rtol=1e-5)

    # Target chunk: identical twin_min targets and statistics under identical Beta draws.
    agentE.critic_target.load_state_dict(agent6.critic_target.state_dict(), strict=False)
    rows = slice(0, 4096)
    inputs = lambda t: (  # noqa: E731
        t.cached_oano[rows, t.sa_dim :], t.cached_target_zs[rows], t.cached_alpha[rows],
        t.cached_beta[rows], t.cached_rew[rows], t.cached_term[rows],
    )
    with torch.no_grad():
        torch.manual_seed(7)
        tgt6, cf, rev, opt, oac = t6._eval_target_chunk(*inputs(t6))
        torch.manual_seed(7)
        tgtE, statsE = tE._eval_target_chunk(*inputs(tE))
        if "fp32_q_readout" in fixes:  # fast_v6 rounds Q to fp16 before the target min/combination
            assert torch.allclose(tgt6, tgtE, rtol=2e-3, atol=2e-3)
            assert torch.allclose(torch.stack((cf, rev, opt, oac)), statsE[:4], rtol=1e-2, atol=1e-2)
        else:
            assert torch.equal(tgt6, tgtE)
            assert torch.equal(torch.stack((cf, rev, opt, oac)), statsE[:4])
        # ens_pess with gate 0 is exactly twin_min.
        argsE.target = "ens_pess"
        tE.pess_beta.fill_(0.7)
        torch.manual_seed(7)
        tgtP, _ = tE._eval_target_chunk(*inputs(tE))
        argsE.target = "twin_min"
        assert torch.equal(tgtE, tgtP)

    # Qbar eval (values and action gradients) vs fast_v6's twin eval.
    states = torch.randn(512, agent6.state_dim, device=DEVICE)
    actions = (2 * torch.rand(10, 512, agent6.action_dim, device=DEVICE) - 1).requires_grad_(True)
    _, z6, q06, q16 = precompute_critic_state_terms(agent6.fixed_encoder, agent6.critic, states, dtype=torch.float16)
    _, zE, q0E, q1E = ens.precompute_ensemble_state_terms(agentE.fixed_encoder, agentE.critic, states, dtype=torch.float16)
    assert torch.equal(z6, zE) and torch.equal(q06, q0E) and torch.equal(q16, q1E)
    kw = dict(state_dim=agent6.state_dim, zs_dim=256, dtype=torch.float16)
    q6 = v6.eval_twins_batched_from_terms_v6(agent6.fixed_encoder, agent6.critic, actions, z6, q06, q16, **kw)
    qE = ens.eval_heads_from_terms(agentE.fixed_encoder, agentE.critic, actions, zE, q0E, q1E, **kw)
    if "fp32_q_readout" in fixes:  # fast_v6's fp16 readout: a few fp16 ULPs of the Q scale
        eps = torch.finfo(torch.float16).eps
        assert torch.allclose(q6, qE, rtol=2 * eps, atol=4 * eps * qE.detach().abs().max().item())
        # Sum, not mean: a mean's 1e-5 cotangent is subnormal in fp16 and only fast_v6 backprops it in fp16.
        g6, = torch.autograd.grad(q6.sum(), actions)
        gE, = torch.autograd.grad(qE.sum(), actions)
        assert ((g6 - gE).norm() / gE.norm()).item() < 1e-2
        return
    g6, = torch.autograd.grad(q6.mean(-1).mean(), actions)
    gE, = torch.autograd.grad(qE.mean(-1).mean(), actions)
    assert torch.equal(q6, qE)
    assert torch.equal(g6, gE)


def reference_step(critic, shadow_params, sa_emb_rows, prior_rows, td_ms, targets, args, s_dim, sa_dim):
    """Plain fp32 torch ensemble step at the kernels' bf16 weights / inputs: per-head grads."""
    params = {n: shadow_params[n].detach().float().clone().requires_grad_(True) for n in CRITIC_PARAMS}
    x = sa_emb_rows.float()
    K = params["q0_w"].shape[0]
    sa, emb = x[:, :sa_dim], x[:, sa_dim:]
    h0 = avg_l1_norm(torch.baddbmm(params["q0_b"], sa.expand(K, -1, -1), params["q0_w"]))
    h1 = F.elu(torch.baddbmm(params["q1_b"], torch.cat((h0, emb.expand(K, -1, -1)), -1), params["q1_w"]))
    h2 = F.elu(torch.baddbmm(params["q2_b"], h1, params["q2_w"]))
    q = torch.baddbmm(params["q3_b"], h2, params["q3_w"]).squeeze(-1).T
    q = q + critic.prior_coef * td_ms.sqrt() * prior_rows
    td = (q - targets[:, None]).abs()
    loss = lap_huber(td, args.min_priority)
    grads = torch.autograd.grad(loss, [params[n] for n in CRITIC_PARAMS])
    return q.detach(), td.detach(), dict(zip(CRITIC_PARAMS, grads))


def test_k8_step_matches_torch_reference(env_args):
    envs = env_args
    args = make_args(ens, ensemble_heads=8, prior_coef=0.1, target="ens_pess")
    torch.manual_seed(1)
    agent = ens.FastEnsAgent(envs, args).to(DEVICE)
    t = ens.FastEnsCriticV1(agent, make_buffer(args, agent, 1e-4), args, DEVICE)
    fill_caches([t])
    K = t.heads
    assert K == 8
    with torch.no_grad():
        x = t.cached_sa_emb[:, : t.sa_dim].float()
        t.cached_prior.copy_(agent.critic.prior(x[:, : t.s_dim], x[:, t.s_dim :]))
        assert t.cached_prior.sum(-1).abs().max() < 1e-5  # zero-sum over heads
        agent.critic.td_ms.fill_(4.0)

    c, oc = agent.critic, t.critic_opt
    shadow = {n: getattr(c, n).detach().clone() for n in CRITIC_PARAMS}
    master_before = oc.master.clone()
    td_ms_before = c.td_ms.clone()
    raw_before = t.buffer.raw_priority.clone()
    torch.manual_seed(11)
    t._crit_step_5k(1, log_metrics=True)
    torch.cuda.synchronize()
    idx = t.crit_idx.clone()

    q_ref, td_ref, g_ref = reference_step(
        c, shadow, t.cached_sa_emb[idx], t.cached_prior[idx], td_ms_before, t.cached_targets[idx], args, t.s_dim, t.sa_dim,
    )
    scale = q_ref.abs().mean()
    assert (t.pred_s - q_ref).abs().max() / scale < 2e-2, "pred mismatch"
    assert (t.td_s - td_ref).abs().max() / scale < 2e-2, "td mismatch"
    assert torch.equal(t.tgt_s, t.cached_targets[idx])

    # First Adam step from zero moments: g = m / (1 - beta1). Compare per head, per parameter.
    worst = 0.0
    for name in CRITIC_PARAMS:
        off = oc.offsets[name]
        n = getattr(c, name).numel()
        g_kernel = (oc.m[off : off + n] / (1 - oc.beta1)).view(K, -1)
        g = g_ref[name].reshape(K, -1)
        rel = (g_kernel - g).norm(dim=1) / g.norm(dim=1).clamp_min(1e-12)
        worst = max(worst, rel.max().item())
        assert rel.max() < 3e-2, f"{name} grad rel err per head {rel.tolist()}"
        v_expected = (1 - oc.beta2) * (g_kernel * g_kernel)
        assert torch.allclose(oc.v[off : off + n].view(K, -1), v_expected, rtol=1e-4, atol=1e-6 * v_expected.abs().max().item())
    bc1, bc2 = 1 - oc.beta1, 1 - oc.beta2
    step = oc.lr / bc1 * (oc.m / ((oc.v / bc2).sqrt() + oc.eps))
    assert torch.allclose(oc.master, master_before - step, rtol=0, atol=1e-6)
    assert torch.equal(oc.shadow, oc.master.bfloat16())

    # td_ms EMA over all K heads from the kernel's td.
    expected_ms = td_ms_before + (1 - args.td_rms_decay) * (t.td_s.square().mean() - td_ms_before)
    assert torch.allclose(c.td_ms, expected_ms, rtol=1e-5)
    # Priorities from heads 0 and 1 only (atomic max over duplicate indices).
    p = t.td_s[:, :2].max(1).values.clamp_min(args.min_priority).pow(args.lap_alpha)
    expected_raw = raw_before.clone().scatter_reduce_(0, idx, p, reduce="amax")
    assert torch.allclose(t.buffer.raw_priority, expected_raw, rtol=1e-6)
    print(f"[K=8] max per-head grad rel err {worst:.3e}")


def make_opt_v2_pair(heads=8, seed=1):
    v2 = pytest.importorskip("cleanrl.ppo_continuous_action_qsd_opt_v2")
    s_dim, a_dim = 17, 6
    torch.manual_seed(seed)
    twin = Critic(s_dim, a_dim, 256, 256)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 100043)
        ref = v2.EnsembleCritic(s_dim, a_dim, 256, 256, heads, 0.1, 64, twin=copy.deepcopy(twin))
    mine = ens.PackedEnsembleCritic(PackedTwinCritic(twin), s_dim, a_dim, 256, 256, heads, 0.1, 64, seed)
    return ref.to(DEVICE), mine.to(DEVICE)


def test_k8_matches_opt_v2_ensemble_critic():
    ref, mine = make_opt_v2_pair()
    for i in range(4):
        assert torch.equal(getattr(ref, f"w{i}").mT if i < 3 else ref.w3[:, :, None], getattr(mine, f"q{i}_w"))
    assert torch.equal(ref.b0[:, None], mine.q0_b) and torch.equal(ref.b3[:, None, None], mine.q3_b)
    for name in ("prior_s", "prior_a", "prior_ms", "prior_ma", "prior_readout"):
        assert torch.equal(getattr(ref, name), getattr(mine, name)), name
    ref.td_ms.fill_(2.5)
    mine.td_ms.fill_(2.5)
    n = 1024
    state, action = torch.randn(n, 17, device=DEVICE), 2 * torch.rand(n, 6, device=DEVICE) - 1
    zsa, zs = torch.randn(n, 256, device=DEVICE), torch.randn(n, 256, device=DEVICE)
    with torch.no_grad():
        q_ref = ref(state, action, zsa, zs)
        q_mine = mine(state, action, zsa, zs)
    assert torch.allclose(q_mine, q_ref, rtol=1e-4, atol=1e-4 * q_ref.abs().mean().item())


def test_k8_ens_pess_target_matches_reference(env_args):
    envs = env_args
    args = make_args(ens, ensemble_heads=8, prior_coef=0.1, target="ens_pess")
    torch.manual_seed(1)
    agent = ens.FastEnsAgent(envs, args).to(DEVICE)
    t = ens.FastEnsCriticV1(agent, make_buffer(args, agent, 1.0), args, DEVICE)
    fill_caches([t])
    crit_t, enc_t = agent.critic_target, agent.fixed_encoder_target
    crit_t.td_ms.fill_(9.0)
    t.pess_beta.fill_(0.8)
    t.pess_gate.fill_(1.0)
    rows = slice(0, 4096)
    nobs = t.cached_oano[rows, t.sa_dim :]
    tzs = t.cached_target_zs[rows]
    alpha, beta, rew, term = t.cached_alpha[rows], t.cached_beta[rows], t.cached_rew[rows], t.cached_term[rows]
    with torch.no_grad():
        torch.manual_seed(5)
        targets, stats = t._eval_target_chunk(nobs, tzs, alpha, beta, rew, term)
        torch.manual_seed(5)
        native = Beta(alpha, beta, validate_args=False).sample((2,)).clamp(1e-6, 1 - 1e-6)
        physical = 2 * native - 1
        D, N = physical.shape[:2]
        s = nobs.float()[None].expand(D, -1, -1).reshape(D * N, -1)
        zs = tzs.float()[None].expand(D, -1, -1).reshape(D * N, -1)
        zsa = enc_t.zsa(zs, physical.reshape(D * N, -1))
        q = crit_t(s, physical.reshape(D * N, -1), zsa, zs).view(D, N, -1)
        assert q.shape[-1] == 8
        sigma = q.std(-1)
        base = (q.mean(-1) - 0.8 * sigma).mean(0)
        if args.target_range:
            base = base.clamp(t.min_target, t.max_target)
        expected = (rew + args.gamma * (1 - term) * base[:, None]).squeeze(-1)
    scale = expected.abs().mean()
    assert (targets - expected).abs().max() / scale < 2e-2
    assert abs(stats[4].item() - sigma.mean().item()) / sigma.mean().item() < 2e-2
    assert math.isfinite(stats[5].item())


def test_draw_chunking():
    assert ens.draws_per_chunk(10, 2, 20) == 10
    assert ens.draws_per_chunk(10, 8, 20) == 2
    assert ens.draws_per_chunk(8, 8, 40) == 4
    assert ens.draws_per_chunk(3, 64, 20) == 1
