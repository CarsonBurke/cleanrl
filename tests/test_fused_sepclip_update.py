"""Fused Triton SepClip loss: same loss, metrics and gradients as the autograd reference."""

import types

import gymnasium as gym
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def _setup(norm_adv, clip_vloss, rows=4096, seed=0):
    from cleanrl import ppo_continuous_action_sepclip_fast_v1 as module
    from cleanrl.shared.fused_sepclip_update import FusedSepClipLoss

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    envs = types.SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (6,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32))
    agent = module.Agent(envs).cuda()
    agent.normalize_matrices()
    with torch.no_grad():  # move off the init point so heads, gains and clipping all matter
        for parameter in agent.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter) * parameter.abs().mean().clamp_min(0.1))
    args = module.Args(norm_adv=norm_adv, clip_vloss=clip_vloss)
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    obs = torch.randn(rows, 17, device="cuda", generator=g)
    native = torch.rand(rows, 6, device="cuda", generator=g).clamp(1e-3, 1 - 1e-3)
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(obs)
        old_logp = agent.action_logprob(alpha, beta, native) + 0.3 * torch.randn(rows, device="cuda", generator=g)
    data = (obs, native, old_logp, 2.0 * torch.randn(rows, device="cuda", generator=g),
            torch.randn(rows, device="cuda", generator=g),
            values.flatten() + 0.3 * torch.randn(rows, device="cuda", generator=g))
    indices = torch.randperm(rows, device="cuda", generator=g)
    fused = FusedSepClipLoss(agent, clip_coef=args.clip_coef, clip_coef_upper=args.clip_coef_upper,
                             vf_coef=args.vf_coef, norm_adv=norm_adv, clip_vloss=clip_vloss)
    return module, agent, args, data, indices, fused


@pytest.mark.parametrize("norm_adv, clip_vloss, rows",
                         [(True, True, 4096), (False, False, 4096), (True, False, 4096),
                          (True, True, 16384)])  # 16384: the trainer's full batch, largest shape used
def test_matches_autograd_reference(norm_adv, clip_vloss, rows):
    module, agent, args, data, indices, fused = _setup(norm_adv, clip_vloss, rows=rows)
    loss, metrics = module.ppo_loss(agent, *(t[indices] for t in data), args)
    agent.zero_grad(set_to_none=True)
    loss.backward()
    expected = [p.grad.clone() for p in agent.parameters()]
    clipfrac = metrics[5].item()
    assert 0.02 < clipfrac < 0.98  # both clip branches are exercised

    agent.zero_grad(set_to_none=True)
    fused_loss, fused_metrics = fused(*data, indices)
    fused_loss.backward()
    torch.testing.assert_close(fused_loss, loss, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(fused_metrics, metrics, rtol=1e-4, atol=1e-5)
    for (name, parameter), want in zip(agent.named_parameters(), expected):
        scale = want.abs().max().clamp_min(1e-6)
        error = (parameter.grad - want).abs().max() / scale
        assert error < 2e-4, f"{name}: relative max error {error:.2e}"


def test_deterministic_and_permutation_invariant_up_to_rounding():
    _, agent, _, data, indices, fused = _setup(True, True)
    first = fused.compute(*data, indices)
    again = fused.compute(*data, indices)
    for a, b in zip(first, again):
        assert torch.equal(a, b)
    ordered = fused.compute(*data, torch.arange(indices.numel(), device="cuda"))
    for a, b in zip(first, ordered):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_rejects_unsupported_configurations():
    from cleanrl.shared.fused_sepclip_update import FusedSepClipLoss

    _, agent, args, data, indices, fused = _setup(True, True, rows=64)
    with pytest.raises(ValueError, match="ent_coef"):
        FusedSepClipLoss(agent, clip_coef=0.2, clip_coef_upper=0.28, vf_coef=0.5, norm_adv=True,
                         clip_vloss=True, ent_coef=0.01)
    with pytest.raises(ValueError, match="multiple of block"):
        fused.compute(*data, indices[:40])
