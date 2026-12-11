from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cleanrl.ppo_continuous_action_q_sale_stream_fast_v2 import (
    ActiveCritic,
    Args,
    LocalFit,
    PolicyBuffer,
    validate_args,
)
from cleanrl.shared.rollout_transfer import RolloutTransfer
from scripts.q_sale_wall import crossings


def test_time_to_return_ignores_unfinished_rollouts():
    rewards = (np.array([2, 4, 7, 9, 12]), np.array([2, 3, 6, 0, 100]))
    rates = (np.array([2, 4, 8, 10]), np.array([1, 1, 1.6, 1.6]))
    assert crossings(rewards, rates, [1, 4, 9], window=2) == {1: (4, 4), 4: (8, 5)}


@pytest.mark.parametrize("overlap", [False, True])
def test_local_fit_orders_transfers_and_accumulates_only_active_rows(overlap):
    args = validate_args(
        Args(
            chunks=4,
            num_steps=8,
            num_envs=2,
            actor_gradient_batch_size=8,
            overlap=overlap,
        )
    )
    agent = SimpleNamespace(state_dim=1, action_dim=1)
    b = PolicyBuffer(args, agent, "cuda")
    order = []

    def train(count):
        assert count == args.local_updates
        order.append(b.size)
        assert (b.eff_priority > 0).sum().item() == b.batch_size
        return b.data[b.size - 1, b.fields["raw_rewards"]].clone()

    trainer = SimpleNamespace(args=args, buffer=b, train_segment=train)
    metrics = torch.zeros(1, device="cuda")
    with ExitStack() as stack:
        fit = LocalFit(trainer, stack)
        pending = []
        for i in range(4):
            fields = {
                key: (1,)
                for key in b.fields
                if key not in {"terminations", "truncations"}
            }
            t = RolloutTransfer(2, 2, (1,), "cuda", non_blocking=True, fields=fields)
            stack.callback(t.close)
            for j in range(2):
                t.push(
                    j,
                    np.zeros(2),
                    np.zeros(2),
                    np.zeros(2),
                    **{k: np.full((2, 1), i) for k in fields},
                )
            pending.append(fit.submit(t))
        batches = fit.finish(pending, metrics)
        assert order == [4, 8, 12, 16]
        assert [batch.fields["raw_rewards"][0, 0, 0].item() for batch in batches] == [
            0,
            1,
            2,
            3,
        ]
        assert (
            metrics.item() == 6 * args.local_updates / args.critic_updates_per_rollout
        )


def test_cache_rebuild_after_chunk_fit():
    args = validate_args(
        Args(chunks=2, num_steps=4, num_envs=2, actor_gradient_batch_size=8)
    )
    trainer = object.__new__(ActiveCritic)
    trainer.args = args
    trainer.buffer = PolicyBuffer(
        args, SimpleNamespace(state_dim=1, action_dim=1), "cuda"
    )
    trainer.buffer.size = 8
    trainer.obs_means = torch.zeros(2, 1, device="cuda")
    trainer.obs_scales = trainer.reward_scales = torch.ones_like(trainer.obs_means)
    trainer.cache_generation = 0
    trainer.cache_feature_fn = lambda obs, actions, nxt: (obs + 1, obs + 2, nxt + 3)
    trainer.cache_policy_fn = lambda nxt: (nxt + 4, nxt + 5)
    names = [
        "cached_zs",
        "cached_zsa",
        "cached_target_zs",
        "cached_alpha",
        "cached_beta",
    ]
    for name in names:
        setattr(trainer, name, torch.zeros(8, 1, device="cuda"))
    trainer.local = True
    trainer.refresh_feature_cache(refresh_policy=True)
    for i, name in enumerate(names, 1):
        assert getattr(trainer, name).flatten().tolist() == [0] * 4 + [i] * 4
    trainer.local = False
    trainer.refresh_feature_cache(refresh_policy=True)
    for i, name in enumerate(names, 1):
        assert getattr(trainer, name).flatten().tolist() == [i] * 8


def test_centering_follows_signed_twin_error_and_restores_capture(monkeypatch):
    from cleanrl.ppo_continuous_action_q_sale_stream_centered_v3 import CenteredCritic

    critic = object.__new__(CenteredCritic)
    critic.rate = torch.tensor(1.0, device="cuda")
    critic.args = SimpleNamespace(center_lr=0.25)
    monkeypatch.setattr(ActiveCritic, "capture", lambda self: self.rate.fill_(9))
    critic.capture()
    assert critic.rate.item() == 1

    rewards = torch.tensor([[2.0], [3.0]], device="cuda")
    monkeypatch.setattr(
        ActiveCritic,
        "_sample_rows",
        lambda self, u: (u, (None, None, None, rewards, None)),
    )
    _, (_, _, _, centered, _) = critic._sample_rows(None)
    torch.testing.assert_close(centered, rewards - 1)
    monkeypatch.setattr(ActiveCritic, "_finish", lambda *a: None)
    pred = torch.tensor([[5.0, 3.0], [2.0, 0.0]], device="cuda")
    target = torch.tensor([[1.0], [2.0]], device="cuda")
    critic._finish(
        None, None, None, (pred - target).abs(), target, pred, None, None, None
    )
    assert critic.rate.item() == 0.75
