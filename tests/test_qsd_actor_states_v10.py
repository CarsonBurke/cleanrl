"""recent_rows returns whole rollouts, newest first, through ring wrap-around and while the buffer is still filling."""
import torch

from cleanrl.ppo_continuous_action_qsd_actor_states_v10 import recent_rows
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer


def test_recent_rows_order_and_wrap():
    device, steps, envs = torch.device("cuda"), 4, 2
    buffer = RecencyLAPBuffer(3, steps * envs, 0.7, 5, 2, device)
    for k in range(5):
        full = lambda n: torch.full((steps, envs, n), float(k), device=device)  # noqa: E731, B023
        fields = dict(raw_observations=full(5), native_actions=full(2), raw_next=full(5), raw_rewards=full(1), env_ids=full(1))
        buffer.add(fields, torch.zeros(steps, envs, device=device), torch.zeros(steps, envs, device=device))
        raw, native, owners = recent_rows(buffer, 3)
        stored = min(k + 1, 3)
        want = [k - j % stored for j in range(3)]
        assert raw.shape == (3 * steps * envs, 5) and native.shape[1] == 2
        assert owners.view(3, -1).unique(dim=1).squeeze(1).tolist() == want
        assert (raw[:, :1] == owners).all() and (native[:, :1] == owners).all()
