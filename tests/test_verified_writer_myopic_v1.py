"""Immediate-only arm holds cadence fixed while removing later verification."""
import torch

from cleanrl.ppo_continuous_action_verified_writer_myopic_v1 import Args, Verification
from cleanrl.ppo_continuous_action_verified_writer_v1 import Verification as Full


def test_two_writes_opposite_first_credit():
    args = Args(lifetime_writes=2)
    rewards = torch.tensor([1., 2., -1.], device="cuda")
    scores = torch.eye(2, device="cuda")
    states = [cls(torch.zeros(2, device="cuda"), args) for cls in (Verification, Full)]
    for i in range(2):
        for state in states:
            assert not state.rule.count_nonzero()
            state.record(rewards[i], scores[i])
            observed = state.observe(rewards[i+1])
            if state is states[0]:
                metrics = observed
    immediate = torch.tensor([1., -3.], device="cuda")
    full = torch.tensor([-2., -3.], device="cuda")
    for state, expected in zip(states, [immediate, full]):
        torch.testing.assert_close(state.rule, args.writer_lr * expected.sign())
        assert not state.count and not state.gradient.count_nonzero()
    torch.testing.assert_close(metrics["verification/immediate_norm"], immediate.norm())
    torch.testing.assert_close(metrics["verification/full_norm"], full.norm())
    torch.testing.assert_close(metrics["verification/delayed_norm"], (full-immediate).norm())
    torch.testing.assert_close(metrics["verification/cosine"], immediate @ full / (immediate.norm() * full.norm()))
