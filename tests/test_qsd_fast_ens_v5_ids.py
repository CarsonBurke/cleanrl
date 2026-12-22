"""qsd_fast_ens_v5's IDS split: payoff matrix construction and the p* rule against a direct reference."""
import importlib.util
import math
import os
from pathlib import Path

import torch

_TRAINER = Path(os.environ.get(
    "QSD_FAST_ENS_TRAINER",
    str(Path(__file__).resolve().parents[1] / "cleanrl" / "ppo_continuous_action_qsd_fast_ens_v5.py"),
))
_spec = importlib.util.spec_from_file_location(f"cleanrl.{_TRAINER.stem}", _TRAINER)
ens = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ens)

K, S = 8, 64


class _Encoder:
    def zs(self, obs):
        return obs


class _Agent:
    """policy() encodes which z it saw into alpha so the fake critic can key on the policy."""

    actor_encoder = _Encoder()

    def __init__(self):
        self.seen = []

    def policy(self, obs, zs, z):
        self.seen.append(None if z is None else z[0].clone())
        key = 0.0 if z is None else float(z[0].argmax()) + 1.0
        alpha = torch.full((obs.shape[0], 6), key, dtype=torch.float64)
        return alpha, alpha


class _Actor:
    def __init__(self, table):
        self.table, self.seeds = table, []

    def state_terms(self, states):
        return None

    def head_draw_means(self, states, terms, alpha, beta, seed):
        self.seeds.append(seed)
        k = int(alpha[0, 0])
        return self.table[:, :, k]  # [S, K heads]


def reference(V):
    regret = (V.max(1, keepdims=True).values - V).mean(0)
    info = V.var(0, unbiased=True)
    d0, de, g0, ge = float(regret[0]), float(regret[1:].mean()), float(info[0]), float(info[1:].mean())
    if not (de > d0 and ge > g0):
        return 1.0, d0, de, g0, ge
    return min(max(d0 / (de - d0) - 2 * g0 / (ge - g0), 0.0), 1.0), d0, de, g0, ge


def run(table):
    agent, actor = _Agent(), _Actor(table)
    out = ens.ids_explore_fraction(actor, agent, torch.zeros(S, 17), torch.zeros(S, 17), K, seed=11)
    return out, agent, actor


def test_directions_and_shared_draws():
    gen = torch.Generator().manual_seed(0)
    table = torch.randn(S, K, K + 1, generator=gen, dtype=torch.float64)
    _, agent, actor = run(table)
    assert agent.seen[0] is None and len(agent.seen) == K + 1
    for k, z in enumerate(agent.seen[1:]):
        assert abs(float(z.sum())) < 1e-5 and math.isclose(float(z.norm()), math.sqrt(K - 1), rel_tol=1e-5)
        assert int(z.argmax()) == k
    assert set(actor.seeds) == {11}


def test_p_star_matches_reference_and_guards():
    gen = torch.Generator().manual_seed(1)
    for trial in range(20):
        base = torch.randn(K, K + 1, generator=gen, dtype=torch.float64)
        if trial % 3 == 0:  # mean policy dominant and certain -> some exploitation
            base[:, 0] = base[:, 1:].max(1).values + 0.05 * torch.randn(K, generator=gen, dtype=torch.float64)
        table = base.unsqueeze(0).expand(S, -1, -1) + 0.0
        (p, d0, de, g0, ge), _, _ = run(table)
        ref = reference(table.mean(0))
        for a, b in zip((p, d0, de, g0, ge), ref):
            assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
        assert 0.0 <= p <= 1.0
    # Guard: if the indexed policies are no more informative than the mean, p* = 1.
    table = torch.zeros(S, K, K + 1, dtype=torch.float64)
    table[:, :, 0] = torch.randn(K, generator=gen, dtype=torch.float64)
    (p, *_), _, _ = run(table)
    assert p == 1.0
