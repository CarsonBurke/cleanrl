"""Exact two-action decision values including ties, offsets and label permutations."""

import torch

from cleanrl.rank_option.ppo_continuous_action_rank_option_v1 import rank_option


def test_rank_option_equals_value_of_clairvoyance():
    grid = torch.arange(-4, 5, device="cuda", dtype=torch.float32)
    q = torch.cartesian_prod(grid, grid, grid, grid).reshape(-1, 2, 2).transpose(0, 1)
    option, reversal = rank_option(q)
    informed = q.amax(0).mean(-1)
    blind = q.mean(-1).amax(0)
    torch.testing.assert_close(option, informed - blind, rtol=0, atol=0)
    torch.testing.assert_close(reversal, informed > blind)
    offset = torch.tensor([1000.0, -999.0], device=q.device)
    torch.testing.assert_close(rank_option(q + offset)[0], option, rtol=0, atol=0)
