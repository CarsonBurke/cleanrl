"""Contracts for qsd_fast_ens_v4's indexed actor engine.

1. The functional indexed_logits equals IndexedZsActor's forward (mean rows at z = 0, indexed rows at z).
2. The analytic J'FJv (fp32 exact and the scaled fp16 trunk) over 2N rows, index head included, matches
   an fp64 torch.func jvp/vjp reference of the same logit-space Beta Fisher.
3. The weighted gradient objective: mean rows are Qbar, indexed rows sum_k w_k(z) (Q_k + prior_k) against
   the fp32 reference critic.
4. HindsightTrust's c_cal (centered gain error over the step-time head spread) and share-scaled radius.
"""
import importlib.util
import math
import os
from pathlib import Path

import pytest
import torch

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.shared.runtime import configure_runtime

_TRAINER = Path(os.environ.get(
    "QSD_FAST_ENS_TRAINER",
    str(Path(__file__).resolve().parents[1] / "cleanrl" / "ppo_continuous_action_qsd_fast_ens_v4.py"),
))
_spec = importlib.util.spec_from_file_location(f"cleanrl.{_TRAINER.stem}", _TRAINER)
ens = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ens)

DEVICE = torch.device("cuda")


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    configure_runtime(cudnn_deterministic=False, matmul_precision="highest", allow_tf32=False)


def make_args(**overrides):
    return ens._base_validate_args(ens.Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_qsd_fast_ens_v4_indexed",
        total_timesteps=8000000, seed=1, env_threads=2, compile=False, rank_credit=False, **overrides,
    ))


@pytest.fixture(scope="module")
def setup():
    args = make_args()
    envs = make_training_env(args, "test_qsd_fast_ens_v4_indexed")
    try:
        torch.manual_seed(1)
        agent = ens.FastEnsAgent(envs, args).to(DEVICE)
    finally:
        envs.close()
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():  # a trained-looking actor: non-zero head and index output
        for name, p in agent.actor.named_parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=gen).to(p) * (p.std() if p.numel() > 1 and p.std() > 0 else 0.3))
        agent.critic.td_ms.fill_(2.0)
    actor = ens.FastEnsActorV1(agent, args, DEVICE)
    n0, k = actor.N0, args.ensemble_heads
    obs = torch.randn(n0, agent.state_dim, device=DEVICE)
    z = ens.sample_centered_gaussian_z((n0,), k, device=DEVICE)
    actor.state_z[:n0].zero_()
    actor.state_z[n0:].copy_(z)
    actor.row_weights[n0:].copy_(ens.continuous_span_weights(z, 1.7))
    rows = obs.repeat(2, 1)
    native = torch.rand(2 * n0, agent.action_dim, device=DEVICE).clamp(0.01, 0.99)
    actor.load_rollout(rows, native, torch.zeros(2 * n0, device=DEVICE), rows)
    return args, agent, actor


def test_indexed_logits_match_module(setup):
    _, agent, actor = setup
    with torch.no_grad():
        ref = agent.actor(actor.observations, actor.actor_zs, actor.state_z)
        mine = ens.indexed_logits(actor.parameters, actor.observations, actor.actor_zs, actor.state_z, actor.N0)
        torch.testing.assert_close(mine, ref, rtol=1e-5, atol=1e-5)
        base = agent.actor(actor.observations[: actor.N0], actor.actor_zs[: actor.N0])
        assert torch.equal(ref[: actor.N0], base)  # z = 0 rows are exactly the base head
        assert (ref[actor.N0 :] - agent.actor(actor.observations[actor.N0 :], actor.actor_zs[actor.N0 :])).abs().mean() > 1e-3


def reference_fv(actor, vec):
    """fp64 J' F J v with F the logit-space Beta Fisher blocks the engine caches, averaged over 2N rows."""
    weights = tuple(w.double() for w in actor.base_weights)
    obs, zs, z = actor.observations.double(), actor.actor_zs.double(), actor.state_z.double()
    f = lambda *w: ens.indexed_logits(w, obs, zs, z, actor.N0)
    tangent = tuple(t.double() for t in ens.split_actor(vec, actor.base_weights))
    logits, dl = torch.func.jvp(f, weights, tangent)
    dx, dy = dl.chunk(2, -1)
    xx, yy, xy = (m.double() for m in (actor.xx_f32, actor.yy_f32, actor.xy_f32))
    n = logits.shape[0]
    g = torch.cat(((xx * dx + xy * dy) / n, (xy * dx + yy * dy) / n), -1)
    _, pullback = torch.func.vjp(f, *weights)
    return ens.flat_actor(pullback(g))


def test_fisher_products_include_index_head(setup):
    _, _, actor = setup
    gen = torch.Generator(device=DEVICE).manual_seed(3)
    vec = torch.randn(actor.size, device=DEVICE, dtype=torch.float64, generator=gen)
    ref = reference_fv(actor, vec)
    exact = ens._indexed_fv_fp32_exact(
        actor.w3_f32, actor.stem_w_f32, actor.obs_f32_c, actor.joint_f32_c, actor.hidden_f32_c,
        actor.stem_jac_f32_c, actor.trunk_jac_f32, actor.xx_f32, actor.yy_f32, actor.xy_f32,
        actor.index_basis, vec, actor.base_weights,
    )
    fast = ens._indexed_fv_fp16_scaled(
        actor.w3_f32, actor.stem_w_f16, actor.obs_c, actor.joint_c, actor.hidden_f32_c,
        actor.stem_jac_c, actor.trunk_jac_f32, actor.xx_f32, actor.yy_f32, actor.xy_f32,
        actor.index_basis, vec, actor.base_weights,
    )
    sizes = [p.numel() for p in actor.parameters]
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    for name, candidate, tol in (("fp32", exact, 1e-4), ("fp16", fast, 3e-2)):
        rel = float((candidate - ref).norm() / ref.norm())
        assert rel < tol, (name, rel)
        for i in range(6, 10):  # the index-head blocks are present and correct on their own
            block, ref_block = candidate[offsets[i] : offsets[i + 1]], ref[offsets[i] : offsets[i + 1]]
            assert ref_block.norm() > 0
            assert float((block - ref_block).norm() / ref_block.norm()) < 5 * tol, (name, i)
    # Symmetric positive: v' F v > 0 and u' (F v) = v' (F u).
    u = torch.randn(actor.size, device=DEVICE, dtype=torch.float64, generator=gen)
    fu = ens._indexed_fv_fp32_exact(
        actor.w3_f32, actor.stem_w_f32, actor.obs_f32_c, actor.joint_f32_c, actor.hidden_f32_c,
        actor.stem_jac_f32_c, actor.trunk_jac_f32, actor.xx_f32, actor.yy_f32, actor.xy_f32,
        actor.index_basis, u, actor.base_weights,
    )
    assert float(vec @ exact) > 0
    assert math.isclose(float(u @ exact), float(vec @ fu), rel_tol=1e-3)


def test_weighted_gradient_objective(setup):
    args, agent, actor = setup
    actor._pre_zsa1, actor._pre_q0_s, actor._pre_q1_zs = actor.state_terms(actor.critic_observations)
    n = 512
    rows = torch.cat((torch.arange(n), actor.N0 + torch.arange(n))).to(DEVICE)
    states = actor.critic_observations[rows]
    terms = (actor._pre_zsa1[rows], actor._pre_q0_s[:, rows], actor._pre_q1_zs[:, rows])
    actions = 2 * torch.rand(2, 2 * n, agent.action_dim, device=DEVICE) - 1
    weights = actor.row_weights[rows]
    with torch.no_grad():
        q = actor.q_grad_fn(actions, states, weights, *terms)
        enc = agent.fixed_encoder
        zs = enc.zs(states)
        ref = torch.stack([
            (agent.critic(states, a, enc.zsa(zs, a), zs) * weights).sum(-1) for a in actions
        ])
    scale = ref.abs().mean().item()
    torch.testing.assert_close(q, ref, rtol=0, atol=2e-2 * scale)
    # Indexed rows differ from Qbar by the c_cal-scaled spread; mean rows match Qbar of the heads.
    with torch.no_grad():
        qbar = torch.stack([agent.critic(states, a, enc.zsa(zs, a), zs).mean(-1) for a in actions])
    torch.testing.assert_close(q[:, :n], qbar[:, :n], rtol=0, atol=2e-2 * scale)
    assert (q[:, n:] - qbar[:, n:]).abs().mean() > 1e-3 * scale


class _FakeActor:
    def __init__(self, n, k, gen):
        self.tables = {}
        self.n, self.k, self.gen = n, k, gen

    def state_terms(self, states):
        return None

    def head_draw_means(self, states, terms, alpha, beta, seed):
        key = float(alpha.flatten()[0])
        if key not in self.tables:
            self.tables[key] = torch.randn(self.n, self.k, dtype=torch.float64, generator=self.gen) * 0.1 + 10 * key
        return self.tables[key]


class _FakeCritic:
    obs_means = obs_scales = None


def test_c_cal_and_share_radius(monkeypatch):
    monkeypatch.setattr(ens, "canonical_observation_pairs", lambda a, b, *rest: (a, b))
    monkeypatch.setattr(ens, "exact_beta_kl_dimensions", lambda a0, b0, a1, b1: (a1 - a0).abs())
    args = make_args(trust="hindsight")
    trust = ens.HindsightTrust(args)
    n, k = 256, 8
    gen = torch.Generator().manual_seed(0)
    decay, num, den = args.trust_ema, 0.0, 0.0
    shares = []
    for step in range(5):
        fake = _FakeActor(n, k, gen)
        old = (torch.zeros(n, 1, dtype=torch.float64),) * 2
        half = (torch.full((n, 1), 0.01, dtype=torch.float64),) * 2
        new = (torch.full((n, 1), 0.04, dtype=torch.float64),) * 2
        predicted = torch.randn(n, k, dtype=torch.float64, generator=gen) * 0.2 + 0.5
        g_hat, joint_div = 0.45, 0.04 / (0.3 + 0.1 * step)
        trust.record(torch.zeros(n, 17), torch.zeros(n), old, half, new, g_hat, step, predicted, joint_div)
        trust.update(fake, _FakeCritic(), torch.tensor(1.0))
        realized = (fake.tables[0.04] - fake.tables[0.0]).mean(-1)
        delta = predicted.mean(-1) - realized
        a_t = g_hat / math.sqrt(0.04)
        num = decay * num + (1 - decay) * float((delta - delta.mean()).square().mean().sqrt()) / a_t
        den = decay * den + (1 - decay) * float(predicted.var(-1, unbiased=True).mean().sqrt()) / a_t
        assert math.isclose(trust.ccal_raw, num / den, rel_tol=1e-9)
        expected_c = 1.0 if step + 1 < args.ccal_warmup_updates else min(max(num / den, 0.0), args.ccal_max)
        assert math.isclose(trust.c_cal, expected_c, rel_tol=1e-9)
        shares.append(0.04 / joint_div)
        share_ema = shares[0]
        for value in shares[1:]:
            share_ema = decay * share_ema + (1 - decay) * value
        assert math.isclose(trust.share_ema, share_ema, rel_tol=1e-12)
        radius = min(max(trust.epsilon / max(share_ema, 0.25), args.trust_min_kl), args.trust_max_kl)
        assert math.isclose(args.actor_kl_target, radius, rel_tol=1e-12)
