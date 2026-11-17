import importlib.util
from pathlib import Path

import pytest
import torch

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer/ppo_continuous_action_mw_explore_v1.py"
SPEC = importlib.util.spec_from_file_location("mw_explore_v1", MODULE_PATH)
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT = 17, 6


def angles(noise_kind, envs=2048, seed=0):
    torch.manual_seed(0)
    args = MW.Args(num_agents=1, num_envs=envs, noise=noise_kind)
    layout = MW.Layout(OBS, 2 * ACT, 43)
    state = MW.initial_state(layout, args, "cuda", [0])
    meta = MW.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    noise = meta.draw_noise(state, torch.Generator(device="cuda").manual_seed(seed))
    return {name: MW.length(meta.displacement(state, noise, name)) for name in ("narrow", "wide")}


def test_noise_seed_zero_is_the_experiment_seed():
    assert MW.noise_generator_seed(MW.Args(seed=1)) == 1
    assert MW.noise_generator_seed(MW.Args(seed=1, noise_seed=2)) == 2001


@pytest.mark.parametrize("group", ["narrow", "wide"])
def test_matched_power_spherical_has_the_tangent_gaussians_angle_law(group):
    """The premise of v1: at the matched kappa the two arms explore with the same per-row angle distribution,
    tails included, so v13's gap cannot come from the angle marginal at init."""
    q = torch.tensor([0.001, 0.05, 0.5, 0.95, 0.999], device="cuda")
    tg = torch.quantile(angles("tangent_gaussian")[group].flatten()[:2 ** 24], q)
    ps = torch.quantile(angles("power_spherical")[group].flatten()[:2 ** 24], q)
    torch.testing.assert_close(ps, tg, rtol=0.01, atol=0.0)


def test_antithetic_pairs_share_the_angle_and_mirror_the_direction():
    for kind in ("tangent_gaussian", "power_spherical"):
        torch.manual_seed(0)
        args = MW.Args(num_agents=1, num_envs=8, noise=kind)
        layout = MW.Layout(OBS, 2 * ACT, 43)
        state = MW.initial_state(layout, args, "cuda", [0])
        meta = MW.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
        noise = meta.draw_noise(state, torch.Generator(device="cuda").manual_seed(0))
        d = meta.displacement(state, noise, "wide")
        torch.testing.assert_close(d[:, :4], -d[:, 4:])
