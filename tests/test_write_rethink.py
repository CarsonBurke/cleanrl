"""Check that the short backward path preserves the real forward sequence."""
import torch
from torch.nn import functional as F

from scripts.write_arena import rotation_v1, verify_v1
from scripts.write_arena.rethink_v1 import BIAS, D, MIX, OFFSET, initialize


def test_only_mixing_starts_neutral_and_stays_writable():
    torch.manual_seed(1)
    start = initialize("mix")
    torch.manual_seed(1)
    reference = initialize("original")
    assert (start != reference).sum() == D+2
    assert not start[MIX, :D].any() and start[OFFSET, 1] == start[BIAS, -2] == 0
    from scripts.write_arena.self_v3 import change
    delta = change(start[None], start.new_ones(1))
    assert delta[0, MIX, :D].abs().min() > 0


def test_short_replay_same_as_full():
    torch.manual_seed(1)
    start = rotation_v1.initial()
    y, draws = rotation_v1.data(32)
    with torch.no_grad():
        pred, buy, logits, _ = rotation_v1.rollout(start, y, draws, verify_v1.DELAY)
    states, actions = verify_v1.collect(start, y, draws)
    torch.testing.assert_close(actions, buy)
    x = F.pad(y*actions, (0, verify_v1.DELAY))
    replay_logits, replay_pred, _ = verify_v1.replay(start, states, x)
    torch.testing.assert_close(logits, replay_logits, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(pred, replay_pred, atol=2e-5, rtol=1e-4)
    assert not states.requires_grad
    assert torch.autograd.grad(replay_pred.square().mean(), start)[0].isfinite().all()
