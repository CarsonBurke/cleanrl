import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mw_explore_v4",
                                              ROOT / "cleanrl/meta_writer/ppo_continuous_action_mw_explore_v4.py")
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
E2E = dict(num_agents=2, num_envs=4, num_steps=256, env_threads=2, compile=False, checkpoint_interval=4,
           diagnostic_interval=3, critic_epochs=2)


def meta_for(head):
    args = MW.Args(num_agents=2, num_envs=4, head=head)
    return MW.MetaWriter(MW.Layout(17, 12, 43), args, torch.zeros(6, device="cuda")).cuda()


def test_heads_agree_at_zero_logits_and_mode_head_separates_concentration():
    y = torch.zeros(5, 12, device="cuda")
    for a, b in zip(meta_for("softplus").concentrations(y), meta_for("mode_softplus").concentrations(y)):
        torch.testing.assert_close(a, b)
    mode = meta_for("mode_softplus")
    y = torch.randn(5, 12, device="cuda")
    hotter = y.clone()
    hotter[:, 6:] += 1.0  # only the concentration logits
    a0, b0 = mode.concentrations(y)
    a1, b1 = mode.concentrations(hotter)
    torch.testing.assert_close((a1 - 1) / (a1 + b1 - 2), (a0 - 1) / (a0 + b0 - 2))  # the mode stays put
    assert ((a1 + b1) > (a0 + b0)).all()


@pytest.mark.parametrize("head", ["softplus", "mode_softplus"])
def test_host_sampler_concentrations_match_the_device_head(head):
    logits = np.random.default_rng(0).normal(size=(8, 12)).astype(np.float32)
    host = MW.beta_concentrations_host(logits, head)
    device = meta_for(head).concentrations(torch.as_tensor(logits, device="cuda"))
    for h, d in zip(host, device):
        np.testing.assert_allclose(h, d.cpu().numpy(), rtol=1e-6, atol=0)


def test_exploration_kl_share_reads_concentration_moves():
    a, b = torch.full((50, 6), 3.0, device="cuda"), torch.full((50, 6), 5.0, device="cuda")
    share = MW.exploration_kl_share(a, b, 2 * a, 2 * b)  # same mean, doubled concentration
    torch.testing.assert_close(share, torch.tensor(1.0, device="cuda"))
    assert MW.exploration_kl_share(a, b, a + 0.3, b - 0.3) < 0.01  # a mean move at fixed concentration


@pytest.mark.parametrize("head", ["softplus", "mode_softplus"])
def test_meta_training_under_each_head_recomputes_exactly_and_logs_diagnostics(tmp_path, monkeypatch, head):
    monkeypatch.chdir(tmp_path)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    args = MW.Args(exp_name="h", noise="power_spherical", head=head, lifetime_steps=8 * 4 * 256,
                   total_timesteps=12 * 4 * 256, **E2E)
    run = Path(MW.main(args))
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    scalars = {tag: [e.value for e in events.Scalars(tag)] for tag in events.Tags()["scalars"]}
    assert all(math.isfinite(v) for values in scalars.values() for v in values)
    assert max(scalars["meta/recompute_logp_error_max"]) < 1e-3 and max(scalars["meta/recompute_rejected"]) == 0
    for tag in ("write/exploration_kl_share", "write/oos_gain", "write/oos_gain_gradient_write",
                "write/in_sample_gain_ratio"):
        assert scalars[tag], tag
    assert all(0.0 <= v <= 10.0 for v in scalars["write/exploration_kl_share"])
