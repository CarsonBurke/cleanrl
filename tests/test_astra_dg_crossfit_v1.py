import torch

from cleanrl.ppo_continuous_action_sepclip_dg_crossfit_v1 import StateResidual
from cleanrl.shared.runtime import configure_runtime


def test_held_out_lanes_and_variance():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    head = StateResidual(1, "cuda", 1)
    obs = torch.tensor([-1., -1., 1., 1.], device="cuda").repeat(512).unsqueeze(1)
    td = 3 + obs.flatten() * 2
    residual, stats = head(obs, td)
    assert stats["td/solve_info"] == 0
    assert stats["td/heldout_r2"] > 0.99
    assert 0.99 < stats["td/state_variance_ratio"] < 1.01
    # Perturb all even-lane targets. Only odd-lane predictions should change.
    shifted = td.clone()
    shifted[::2] += 7
    other, _ = head(obs, shifted)
    torch.testing.assert_close((shifted - other)[::2], (td - residual)[::2])
    torch.testing.assert_close((shifted - other)[1::2], (td - residual)[1::2] + 7)
