"""qsd_fast_ens_v7 at --actor-width 256: the trainer's actor paths (indexed logits, both Fisher products
for CG, the weighted gradient objective) carry no width-64 assumption. Reuses the v4_indexed contracts on
a width-256 trainer (QSD_FAST_ENS_TRAINER selects the module; defaults to v7 here)."""
import os
from pathlib import Path

os.environ.setdefault(
    "QSD_FAST_ENS_TRAINER", str(Path(__file__).resolve().parents[1] / "cleanrl" / "ppo_continuous_action_qsd_fast_ens_v7.py")
)

import pytest  # noqa: E402
import torch  # noqa: E402

import test_qsd_fast_ens_v4_indexed as base  # noqa: E402
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env  # noqa: E402

ens, DEVICE = base.ens, base.DEVICE
runtime = base.runtime


@pytest.fixture(scope="module")
def setup():
    args = base.make_args(actor_width=256)
    envs = make_training_env(args, "test_qsd_fast_ens_v7_width")
    try:
        torch.manual_seed(1)
        agent = ens.FastEnsAgent(envs, args).to(DEVICE)
    finally:
        envs.close()
    assert agent.actor.stem[0].weight.shape[0] == 256
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in agent.actor.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=gen).to(p) * (p.std() if p.numel() > 1 and p.std() > 0 else 0.3))
        agent.critic.td_ms.fill_(2.0)
    actor = ens.FastEnsActorV1(agent, args, DEVICE)
    assert actor.w == 256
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


def test_indexed_logits_match_module_w256(setup):
    base.test_indexed_logits_match_module(setup)


def test_fisher_products_w256(setup):
    base.test_fisher_products_include_index_head(setup)


def test_weighted_gradient_objective_w256(setup):
    base.test_weighted_gradient_objective(setup)
