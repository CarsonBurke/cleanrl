"""Check the finite-step estimator and the attribution of gains to earlier decisions."""

import torch

from cleanrl.rank_option.ppo_continuous_action_swap_gain_v1 import future_gain, swap_gain
from cleanrl.shared.ppo_loop import compute_gae_from_next_values


def test_swap_gain_matches_finite_policy_improvement():
    old = torch.tensor([0.97, 0.02, 0.01], device="cuda", dtype=torch.float64)
    new = torch.tensor([0.01, 0.25, 0.74], device="cuda", dtype=torch.float64)
    q = torch.tensor([-7.0, 3.0, 1.0], device="cuda", dtype=torch.float64)
    i, j = torch.cartesian_prod(torch.arange(3, device="cuda"), torch.arange(3, device="cuda")).T
    pair = torch.stack((i, j))
    ratio = (new / old).log()[pair]
    gain = swap_gain(q[pair], ratio)
    torch.testing.assert_close(gain, swap_gain(q[pair.flip(0)] + 100, ratio.flip(0)))
    torch.testing.assert_close((new[i] * old[j]) @ gain, (new - old) @ q)
    torch.testing.assert_close(swap_gain(q[pair], ratio * 0), torch.zeros_like(gain))


def test_future_gain_excludes_current_state_and_resets():
    gain = torch.tensor([[90.0, 60.0], [4.0, 2.0], [8.0, 6.0], [10.0, 8.0]], device="cuda")
    term = torch.zeros_like(gain)
    trunc = torch.zeros_like(gain)
    term[1, 0] = 1
    trunc[2, 1] = 1
    expected = torch.tensor([[2.0, 2.5], [0.0, 3.0], [5.0, 0.0], [0.0, 0.0]], device="cuda")
    result = future_gain(gain, term, trunc, 0.5, compute_gae_from_next_values)
    torch.testing.assert_close(result, expected)
