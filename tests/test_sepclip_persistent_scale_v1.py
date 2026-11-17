"""Contracts of the persistent-peak optimizer: author parity, bound, isolation and control parity."""

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl import ppo_continuous_action_sepclip_persistent_scale_v1 as variant
from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

DEVICE = torch.device("cuda")
AUTHOR_OPTIMIZER = Path(__file__).resolve().parents[2] / "streaming-drl" / "optimizer.py"


def envs():
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1.0, 1.0, (6,), np.float32),
    )


def gradient_sequence(steps, shape=(40, 3), seed=3):
    """Heavy-tailed gradients whose scale collapses, the shape of the control's critic."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    noise = torch.randn((steps, *shape), device=DEVICE, generator=generator, dtype=torch.float64)
    spikes = torch.rand((steps, *shape), device=DEVICE, generator=generator, dtype=torch.float64) < 0.01
    decay = torch.logspace(0.0, -2.0, steps, device=DEVICE, dtype=torch.float64).reshape(-1, 1, 1)
    return noise * decay * (1.0 + 20.0 * spikes)


def replay(optimizer, parameter, gradients):
    trajectory = []
    for gradient in gradients:
        parameter.grad = gradient.clone()
        optimizer.step()
        trajectory.append(parameter.detach().clone())
    return torch.stack(trajectory)


def test_matches_the_authors_bounded_optimizer_exactly():
    if not AUTHOR_OPTIMIZER.exists():
        pytest.skip("streaming-drl checkout not present")
    spec = importlib.util.spec_from_file_location("streaming_drl_optimizer", AUTHOR_OPTIMIZER)
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    gradients = gradient_sequence(600)
    ours = torch.nn.Parameter(torch.ones(40, 3, device=DEVICE, dtype=torch.float64))
    theirs = torch.nn.Parameter(torch.ones(40, 3, device=DEVICE, dtype=torch.float64))
    ours_path = replay(variant.PersistentPeakOptimizer([ours], lr=0.0024, eps=1e-5), ours, gradients)
    theirs_path = replay(author.BoundedOptimizer([theirs], lr=0.0024, betas=(0.9, 0.999), eps=1e-5), theirs, gradients)
    assert torch.allclose(ours_path, theirs_path, rtol=1e-12, atol=1e-14)


def test_step_is_bounded_by_lr_and_peak_persists_through_a_scale_collapse():
    parameter = torch.nn.Parameter(torch.zeros(40, 3, device=DEVICE, dtype=torch.float64))
    optimizer = variant.PersistentPeakOptimizer([parameter], lr=0.01, eps=1e-5)
    path = replay(optimizer, parameter, gradient_sequence(800))
    assert (path.diff(dim=0).abs().max() <= 0.01 * (1 + 1e-12)).item()
    state = optimizer.state[parameter]
    rms = (state["shadow_v"] / (1 - 0.999**800)).sqrt()
    assert (state["peak"] > 0).all()
    assert state["peak"].median() > rms.median() * 0.2


def test_first_step_matches_adam_and_differs_afterwards():
    gradients = gradient_sequence(2)
    ours = torch.nn.Parameter(torch.ones(40, 3, device=DEVICE, dtype=torch.float64))
    adam = torch.nn.Parameter(torch.ones(40, 3, device=DEVICE, dtype=torch.float64))
    ours_path = replay(variant.PersistentPeakOptimizer([ours], lr=0.0024, eps=1e-5), ours, gradients)
    adam_path = replay(torch.optim.Adam([adam], lr=0.0024, eps=1e-5), adam, gradients)
    assert torch.allclose(ours_path[0], adam_path[0], atol=1e-15, rtol=0.0)
    assert not torch.allclose(ours_path[1], adam_path[1], atol=1e-6, rtol=0.0)


def test_shadow_second_moment_equals_adams_and_never_touches_the_update():
    gradients = gradient_sequence(300)
    ours = torch.nn.Parameter(torch.ones(40, 3, device=DEVICE, dtype=torch.float64))
    adam = torch.nn.Parameter(torch.ones(40, 3, device=DEVICE, dtype=torch.float64))
    optimizer = variant.PersistentPeakOptimizer([ours], lr=0.0024, eps=1e-5)
    reference = torch.optim.Adam([adam], lr=0.0024, eps=1e-5)
    replay(optimizer, ours, gradients)
    replay(reference, adam, gradients)
    state = optimizer.state[ours]
    assert torch.allclose(state["shadow_v"], reference.state[adam]["exp_avg_sq"], rtol=1e-10)
    assert torch.allclose(state["exp_avg"], reference.state[adam]["exp_avg"], rtol=1e-10, atol=1e-18)

    before = ours.detach().clone()
    twin = torch.nn.Parameter(before.clone())
    corrupted = variant.PersistentPeakOptimizer([twin], lr=0.0024, eps=1e-5)
    corrupted.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    corrupted.state[twin]["shadow_v"].fill_(1e9)
    ours.grad = gradients[0].clone()
    twin.grad = gradients[0].clone()
    optimizer.step()
    corrupted.step()
    assert torch.equal(ours, twin)


def test_only_the_optimizer_differs_from_the_control():
    torch.manual_seed(1)
    ours = variant.Agent(envs()).to(DEVICE)
    torch.manual_seed(1)
    reference = control.Agent(envs()).to(DEVICE)
    ours.normalize_matrices()
    reference.normalize_matrices()
    for (name, a), (other, b) in zip(ours.state_dict().items(), reference.state_dict().items()):
        assert name == other and torch.equal(a, b), name

    observations = torch.randn(256, 17, device=DEVICE)
    native = torch.rand(256, 6, device=DEVICE).clamp(1e-3, 1 - 1e-3)
    args = variant.validate_args(variant.Args(norm_adv=False, clip_vloss=False, clip_coef_upper=0.2))
    with torch.no_grad():
        alpha, beta, value = reference.get_policy_and_value(observations)
        old = reference.action_logprob(alpha, beta, native)
    batch = (observations, native, old, torch.randn(256, device=DEVICE), torch.randn(256, device=DEVICE), value.flatten())
    ours_loss, ours_metrics = variant.ppo_loss(ours, *batch, args)
    reference_loss, reference_metrics = control.ppo_loss(reference, *batch, args)
    assert ours_loss.item() == reference_loss.item()
    assert torch.equal(ours_metrics, reference_metrics)

    control_args = control.Args()
    for name in vars(control_args):
        if name != "exp_name":
            assert getattr(variant.Args(), name) == getattr(control_args, name), name


def test_scale_statistics_report_the_real_step_on_a_network():
    torch.manual_seed(1)
    parameter = torch.nn.Parameter(torch.zeros(40, 3, device=DEVICE))
    optimizer = variant.PersistentPeakOptimizer([parameter], lr=0.01, eps=1e-5)
    gradients = gradient_sequence(50).float()
    previous = None
    for gradient in gradients:
        previous = parameter.detach().clone()
        parameter.grad = gradient.clone()
        optimizer.step()
    statistics = variant.scale_statistics(optimizer, (parameter,))
    realized = (parameter.detach() - previous).abs().mean() / 0.01
    assert statistics[0].item() == pytest.approx(realized.item(), rel=1e-3)
    assert statistics[5] <= 1.0
    assert len(statistics) == len(variant.SCALE_METRICS)


def test_checkpoint_round_trips_learner_optimizer_and_rngs(tmp_path):
    torch.manual_seed(1)
    agent = variant.Agent(envs()).to(DEVICE)
    optimizer = variant.PersistentPeakOptimizer(agent.parameters(), lr=0.01, eps=1e-5)
    for parameter in agent.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    norm = SimpleNamespace(means=np.ones(3))
    sampler = np.random.default_rng(1)
    shuffle = torch.Generator(device=DEVICE).manual_seed(1)
    path = tmp_path / "step.pt"
    variant.save_checkpoint(path, agent, optimizer, norm, norm, 16, 1, {"observations": torch.ones(2, device=DEVICE)},
                            sampler, shuffle)
    loaded = torch.load(path, weights_only=False)
    assert loaded["optimizer"]["state"][0]["step"] == 1
    assert loaded["obs_norm"]["means"].tolist() == [1.0, 1.0, 1.0]
    restored = np.random.default_rng(0)
    restored.bit_generator.state = loaded["sampler_state"]
    assert restored.random() == sampler.random()
    assert torch.equal(loaded["shuffle_rng"].to(shuffle.get_state().device), shuffle.get_state())
