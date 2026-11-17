"""Retro-write v1: the device's triangular solve is the host's write recursion."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/retro_write/ppo_continuous_action_retro_write_v1.py"
SPEC = importlib.util.spec_from_file_location("retro_write_v1", MODULE_PATH)
RW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RW)

# The fused stage mirrors read CUDA parameters.
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="retro-write requires CUDA")]

OBS, ACT, ENVS, STEPS, WINDOW = 17, 6, 3, 48, 5


def make_actor(sites=RW.PLASTIC_SITES, seed=0):
    torch.manual_seed(seed)
    return RW.PlasticActor(OBS, 2 * ACT, 0.01, sites, ACT + 1, 8, WINDOW).cuda()


def perturb_heads(actor, seed=0):
    """Nonzero outcomes, slow matrices and delay biases: the untrained sites write nothing."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for site in actor.sites.values():
            for parameter, scale in ((site.outcome[2].weight, 0.5), (site.outcome[2].bias, 0.5),
                                     (site.slow, 0.3), (site.delay_bias, 1.0), (site.rate.weight, 2.0)):
                parameter.copy_(scale * torch.randn(parameter.shape, device="cuda", generator=generator))


def rollout(seed=0, done_rate=0.08):
    rng = np.random.default_rng(seed)
    # A random walk, so neighbouring contexts overlap as they do in a real stream.
    observations = np.cumsum(0.3 * rng.standard_normal((STEPS, ENVS, OBS)), axis=0).astype(np.float32)
    native = rng.uniform(0.01, 0.99, (STEPS, ENVS, ACT)).astype(np.float32)
    rewards = rng.standard_normal((STEPS, ENVS)).astype(np.float32)
    dones = rng.random((STEPS, ENVS)) < done_rate
    return observations, native, rewards, dones


def host_rollout(actor, observations, native, rewards, dones, fast):
    mirror = RW.PlasticHostMirror(actor, ENVS, ACT)
    for name, start in fast.items():
        mirror.sites[name].fast[:] = start
    mirror.begin_rollout()
    logits = []
    for step in range(STEPS):
        logits.append(mirror(np.ascontiguousarray(observations[step])).copy())
        mirror.observe(native[step], rewards[step], dones[step])
    return np.stack(logits), {name: site.fast.copy() for name, site in mirror.sites.items()}


def context(native, rewards, dones):
    dones = torch.from_numpy(dones).float().cuda()
    return RW.stream_context(torch.from_numpy(native).cuda(), torch.from_numpy(rewards).cuda(),
                             dones, torch.zeros_like(dones), WINDOW)


def device_rollout(actor, observations, native, rewards, dones, fast, **kwargs):
    features, pending, delay = context(native, rewards, dones)
    fast = {name: torch.from_numpy(start).cuda() for name, start in fast.items()}
    return actor.stream(torch.from_numpy(observations).cuda().transpose(0, 1), features, pending, delay, fast, **kwargs)


def random_fast(actor, seed=0):
    rng = np.random.default_rng(seed)
    return {name: (0.2 * rng.standard_normal((ENVS,) + tuple(site.slow.shape))).astype(np.float32)
            for name, site in actor.sites.items()}


@pytest.mark.parametrize("sites", [("head",), ("second",), RW.PLASTIC_SITES])
def test_stream_solve_matches_host_recursion(sites):
    actor = make_actor(sites)
    perturb_heads(actor)
    data, fast = rollout(), random_fast(actor)
    host_logits, host_fast = host_rollout(actor, *data, fast)
    with torch.no_grad():
        logits, collected = device_rollout(actor, *data, fast, write=True, stats=True)
    np.testing.assert_allclose(logits.transpose(0, 1).cpu().numpy(), host_logits, atol=2e-4)
    for name in sites:
        written = collected[name][1].cpu().numpy()
        assert np.abs(written).max() > 0.05
        np.testing.assert_allclose(written, host_fast[name] - fast[name], atol=2e-4)


def test_untrained_sites_are_the_control():
    actor = make_actor()
    observations, *rest = rollout()
    zero = {name: np.zeros((ENVS,) + tuple(site.slow.shape), np.float32) for name, site in actor.sites.items()}
    with torch.no_grad():
        logits = device_rollout(actor, observations, *rest, zero, write=True)
        control = RW.ResidualMLP.forward(actor, torch.from_numpy(observations).cuda().transpose(0, 1))
    assert torch.equal(logits, control)
    host_logits, host_fast = host_rollout(actor, observations, *rest, zero)
    np.testing.assert_allclose(host_logits, control.transpose(0, 1).cpu().numpy(), atol=1e-5)
    assert all(not fast.any() for fast in host_fast.values())


def test_frozen_fast_weights_do_not_write():
    actor = make_actor()
    perturb_heads(actor)
    data, fast = rollout(), random_fast(actor)
    with torch.no_grad():
        carried = device_rollout(actor, *data, fast, write=False)
        written = device_rollout(actor, *data, fast, write=True)
    # Nothing is pending on a rollout's first step, so both act from W_0 there.
    torch.testing.assert_close(carried[:, 0], written[:, 0])
    assert (carried[:, 1:] - written[:, 1:]).abs().max() > 1e-2


def test_commits_resolve_only_later_in_their_episode_and_window():
    _, native, rewards, dones = rollout()
    features, pending, delay = (tensor.cpu() for tensor in context(native, rewards, dones))
    episode = np.concatenate((np.zeros((1, ENVS), int), np.cumsum(dones, axis=0)[:-1])).T
    for env in range(ENVS):
        for resolver in range(STEPS):
            for commit in range(STEPS):
                expected = (0 < resolver - commit <= WINDOW
                            and episode[env, resolver] == episode[env, commit])
                assert bool(pending[env, resolver, commit]) == expected
                if expected:
                    assert int(delay[resolver, commit]) == resolver - commit - 1
    first = np.concatenate((np.ones((1, ENVS), bool), dones[:-1])).T
    assert not features[torch.from_numpy(first)].any()
    later = ~first[:, 1:]
    np.testing.assert_allclose(features[:, 1:, :ACT].numpy()[later], (2 * native[:-1] - 1).transpose(1, 0, 2)[later], atol=1e-6)
    np.testing.assert_allclose(features[:, 1:, ACT].numpy()[later], rewards[:-1].T[later])


def test_outer_gradient_reaches_the_outcome_head_through_writes():
    actor = make_actor(("head",))
    data = rollout(done_rate=0.0)
    zero = {"head": np.zeros((ENVS, 2 * ACT, 64), np.float32)}
    logits = device_rollout(actor, *data, zero, write=True)
    logits[:, -1].sum().backward()
    site = actor.sites["head"]
    # The last step's logits depend on the outcomes of earlier resolvers only through W.
    assert site.outcome[2].weight.grad.abs().max() > 0
    # With zero outcomes and predictions every error is zero, so routing has no gradient yet.
    assert not site.key.weight.grad.any() and not site.rate.weight.grad.any()


def test_fold_moves_the_mean_fast_weights_into_the_slow_matrix():
    actor = make_actor(("head",))
    mirror = RW.PlasticHostMirror(actor, ENVS, ACT)
    fast = random_fast(actor)["head"]
    mirror.sites["head"].fast[:] = fast
    mirror.fold()
    np.testing.assert_allclose(actor.sites["head"].slow.detach().cpu().numpy(), fast.mean(axis=0), atol=1e-7)
    assert not mirror.sites["head"].fast.any()
