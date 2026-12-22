"""Contracts for qsd_fast_ens_v3's normalized-gain ens_pess beta.

1. head_draw_means keeps the head axis of draw_values: same draws, head mean == Qbar (the prior is
   zero-sum), per-head values == a direct eval_heads + prior reference; paired_gains' sigma_Delta is the
   RMS over states of the unbiased across-head std of the full move's per-head gain.
2. HindsightTrust: beta = max(0, 1 - A) / bias-corrected EMA[sigma_Delta / G_hat], A = Kalman posterior
   intercept (hindsight) or bias-corrected EMA of the two-point intercept (fixed); gate after 2 updates.
"""
import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.shared.runtime import configure_runtime

_TRAINER = Path(os.environ.get(
    "QSD_FAST_ENS_TRAINER",
    str(Path(__file__).resolve().parents[1] / "cleanrl" / "ppo_continuous_action_qsd_fast_ens_v3.py"),
))
_spec = importlib.util.spec_from_file_location(f"cleanrl.{_TRAINER.stem}", _TRAINER)
ens = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ens)

DEVICE = torch.device("cuda")


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)


def make_args(**overrides):
    return ens._base_validate_args(ens.Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_qsd_fast_ens_v3_beta",
        total_timesteps=8000000, seed=1, env_threads=2, compile=False, rank_credit=False, **overrides,
    ))


def test_head_draw_means_and_sigma_delta():
    args = make_args(ensemble_heads=8, prior_coef=0.1)
    envs = make_training_env(args, "test_qsd_fast_ens_v3_beta")
    try:
        torch.manual_seed(1)
        agent = ens.FastEnsAgent(envs, args).to(DEVICE)
        agent.critic.td_ms.fill_(3.0)
        actor = ens.FastEnsActorV1(agent, args, DEVICE)
    finally:
        envs.close()
    n, d = 512, agent.action_dim
    states = torch.randn(n, agent.state_dim, device=DEVICE)
    ref_law = tuple(1.0 + 3.0 * torch.rand(n, d, device=DEVICE) for _ in range(2))
    new_law = tuple(x * (1.0 + 0.2 * torch.rand_like(x)) for x in ref_law)
    seed = 12345
    terms = actor.state_terms(states)

    heads = actor.head_draw_means(states, terms, *ref_law, seed)
    qbar = actor.draw_values(terms, *ref_law, seed).mean(0)
    torch.testing.assert_close(heads.mean(-1), qbar, rtol=0, atol=1e-5 * qbar.abs().mean().item())

    # Direct reference on the identical draw stream.
    count = args.actor_validation_samples
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    conc = torch.stack(ref_law, -1)[None].expand(count, -1, -1, -1)
    actions = 2.0 * torch._sample_dirichlet(conc, generator=gen)[..., 0].clamp(1e-6, 1 - 1e-6) - 1.0
    q = ens.eval_heads_from_terms(
        agent.fixed_encoder, agent.critic, actions, *terms,
        state_dim=actor.s_dim, zs_dim=actor.zs_dim, dtype=actor.q_dtype,
    )
    q = q + agent.critic.prior_scale() * agent.critic.prior(states, actions)
    expected = q.double().mean(0)
    torch.testing.assert_close(heads, expected, rtol=1e-6, atol=1e-6 * expected.abs().mean().item())
    assert heads.std(-1).mean() > 0  # the heads (and prior) disagree

    gains, sigma_delta = actor.paired_gains(states, ref_law, (new_law, new_law), seed)
    delta = actor.head_draw_means(states, terms, *new_law, seed) - heads
    torch.testing.assert_close(gains[1], delta.mean(), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(sigma_delta, delta.var(-1, unbiased=True).mean().sqrt(), rtol=1e-9, atol=1e-12)


class _FakeActor:
    def __init__(self, script):
        self.script = iter(script)

    def paired_gains(self, states, reference, candidates, seed):
        g_half, g_full, sigma_delta = next(self.script)
        return torch.tensor([g_half, g_full], dtype=torch.float64), torch.tensor(sigma_delta, dtype=torch.float64)


class _FakeCritic:
    obs_means = obs_scales = None


@pytest.mark.parametrize("trust", ["hindsight", "fixed"])
def test_beta_formula(monkeypatch, trust):
    monkeypatch.setattr(ens, "canonical_observation_pairs", lambda a, b, *rest: (a, b))
    monkeypatch.setattr(ens, "exact_beta_kl_dimensions", lambda a0, b0, a1, b1: (a1 - a0).abs())
    args = make_args(ensemble_heads=8, trust=trust)
    trust_obj = ens.HindsightTrust(args)
    old = (torch.zeros(1, 1, dtype=torch.float64),) * 2
    half = (torch.full((1, 1), 0.01, dtype=torch.float64),) * 2
    new = (torch.full((1, 1), 0.04, dtype=torch.float64),) * 2  # e_half = 0.01, e_full = 0.04
    rng = np.random.default_rng(0)
    script = [(0.6 + 0.05 * rng.standard_normal(), 1.0 + 0.1 * rng.standard_normal(), 0.3 + 0.05 * rng.random()) for _ in range(6)]
    actor = _FakeActor(script)
    decay, ratios, a2s = args.trust_ema, [], []
    for step, (g_half, g_full, sigma_delta) in enumerate(script):
        g_hat = 1.5
        trust_obj.record(torch.zeros(1, 17), torch.zeros(1), old, half, new, g_hat, seed=step)
        trust_obj.update(actor, _FakeCritic(), torch.tensor(1.65))
        r1, rh = math.sqrt(0.04), math.sqrt(0.01)
        z1, z2 = g_full / g_hat, (r1 / rh) * g_half / g_hat
        ratios.append(sigma_delta / g_hat)
        a2s.append((r1 * z2 - rh * z1) / (r1 - rh))
        beta, gate = trust_obj.pessimism()
        if step < 1:
            assert (beta, gate) == (0.0, 0.0)
            continue
        weights = [(1 - decay) * decay ** (len(ratios) - 1 - i) for i in range(len(ratios))]
        ratio = sum(w * x for w, x in zip(weights, ratios)) / sum(weights)
        a = float(trust_obj.kf_state["mu"][0]) if trust == "hindsight" else sum(w * x for w, x in zip(weights, a2s)) / sum(weights)
        assert gate == 1.0
        assert math.isclose(beta, max(0.0, 1.0 - a) / ratio, rel_tol=1e-12)
        assert math.isclose(trust_obj.report["trust/one_minus_kfA"], 1.0 - a, rel_tol=1e-12, abs_tol=1e-15)
        assert math.isclose(trust_obj.report["trust/sigma_delta_ratio"], ratios[-1], rel_tol=1e-12)
