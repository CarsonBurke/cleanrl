"""Retro-write v2: the device's triangular solve is the host's write recursion."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/retro_write/ppo_continuous_action_retro_write_v2.py"
SPEC = importlib.util.spec_from_file_location("retro_write_v2", MODULE_PATH)
RW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RW)

# The fused stage mirrors read CUDA parameters.
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="retro-write requires CUDA")]

OBS, ACT, ENVS, STEPS, WINDOW = 17, 6, 3, 48, 5


def make_actor(sites=RW.PLASTIC_SITES, seed=0):
    torch.manual_seed(seed)
    return RW.PlasticActor(OBS, 2 * ACT, 0.01, sites, ACT, 8, WINDOW).cuda()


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


def host_rollout(actor, observations, native, rewards, dones, fast, write=True):
    mirror = RW.PlasticHostMirror(actor, ENVS, ACT, write)
    for name, start in fast.items():
        mirror.sites[name].fast[:] = start
    mirror.begin_rollout(reset_fast=False)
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
    fast = {name: torch.from_numpy(start).cuda() for name, start in fast.items()}
    return actor.stream(torch.from_numpy(observations).cuda().transpose(0, 1),
                        *context(native, rewards, dones), fast, **kwargs)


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
    actions, collected, pending, delay = (tensor.cpu() for tensor in context(native, rewards, dones))
    episode = np.concatenate((np.zeros((1, ENVS), int), np.cumsum(dones, axis=0)[:-1])).T
    for env in range(ENVS):
        for resolver in range(STEPS):
            for commit in range(STEPS):
                expected = (0 < resolver - commit <= WINDOW
                            and episode[env, resolver] == episode[env, commit])
                assert bool(pending[env, resolver, commit]) == expected
                if expected:
                    assert int(delay[resolver, commit]) == resolver - commit - 1
    np.testing.assert_allclose(actions.numpy(), (2 * native - 1).transpose(1, 0, 2), atol=1e-6)
    # A resolver reads the reward between a commit and itself as a difference of these,
    # which restart with each episode as the host's running sum does.
    expected = np.zeros((ENVS, STEPS), np.float32)
    for step in range(1, STEPS):
        expected[:, step] = np.where(dones[step - 1], 0.0, expected[:, step - 1] + rewards[step - 1])
    np.testing.assert_allclose(collected.numpy(), expected, atol=1e-4)


def test_resolver_reads_its_commits():
    """One commit attended alone: the outcome head sees that commit's context, action and reward since."""
    actor = make_actor(("head",))
    site = actor.sites["head"]
    captured = []
    site.outcome.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0]))
    lag = 3
    with torch.no_grad():
        # Put all attention on the commit made `lag` steps before.
        site.query.weight.zero_(), site.query.bias.zero_()
        site.delay_bias.fill_(-50.0)
        site.delay_bias[lag - 1] = 50.0
    observations, native, rewards, dones = rollout(done_rate=0.0)
    zero = {"head": np.zeros((ENVS, 2 * ACT, 64), np.float32)}
    with torch.no_grad():
        device_rollout(actor, observations, native, rewards, dones, zero, write=True)
    read = captured[0].cpu().numpy()[:, lag:]
    contexts = captured[0].cpu().numpy()[:, :, :64]
    np.testing.assert_allclose(read[:, :, 64:128], contexts[:, :-lag], atol=1e-5)
    np.testing.assert_allclose(read[:, :, 128:128 + ACT], (2 * native[:-lag] - 1).transpose(1, 0, 2), atol=1e-5)
    since = np.stack([rewards[step - lag:step].sum(axis=0) for step in range(lag, STEPS)], axis=1)
    np.testing.assert_allclose(read[:, :, -1], since, atol=1e-4)


def test_writes_contract_the_error_they_resolve():
    """A write of gain m leaves (1 - m) of its error at the address it wrote to."""
    torch.manual_seed(0)
    site = RW.PlasticSite(64, 2 * ACT, ACT, 8, WINDOW).cuda()
    host = RW.PlasticSiteHost(site, ENVS, ACT)
    rng = np.random.default_rng(0)
    with torch.no_grad():
        site.outcome[2].bias.copy_(torch.randn(2 * ACT, device="cuda"))
        site.rate.bias.fill_(1.0)
    host.refresh()
    target = host.outcome_bias
    context = rng.standard_normal((ENVS, 64)).astype(np.float32)
    context /= np.linalg.norm(context, axis=1, keepdims=True)
    collected = np.zeros(ENVS, np.float32)
    host.step(context, collected, True)
    host.record_action(np.zeros((ENVS, ACT), np.float32))
    # A constant context: every resolver pools that context and writes at it.
    errors = []
    for _ in range(40):
        prediction = host.step(context, collected, True)
        host.record_action(np.zeros((ENVS, ACT), np.float32))
        errors.append(np.abs(prediction - target).max())
    assert all(later <= earlier + 1e-6 for earlier, later in zip(errors, errors[1:]))
    assert errors[-1] < 0.05 * errors[0]


def test_without_writes_the_sites_are_their_slow_matrices():
    actor = make_actor()
    perturb_heads(actor)
    data = rollout()
    zero = {name: np.zeros((ENVS,) + tuple(site.slow.shape), np.float32) for name, site in actor.sites.items()}
    host_logits, host_fast = host_rollout(actor, *data, zero, write=False)
    with torch.no_grad():
        logits = device_rollout(actor, *data, zero, write=False)
    np.testing.assert_allclose(logits.transpose(0, 1).cpu().numpy(), host_logits, atol=2e-4)
    assert all(not fast.any() for fast in host_fast.values())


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
    mirror = RW.PlasticHostMirror(actor, ENVS, ACT, True)
    fast = random_fast(actor)["head"]
    mirror.sites["head"].fast[:] = fast
    mirror.fold()
    np.testing.assert_allclose(actor.sites["head"].slow.detach().cpu().numpy(), fast.mean(axis=0), atol=1e-7)
    assert not mirror.sites["head"].fast.any()


@pytest.mark.parametrize("reset_fast", [False, True])
def test_consecutive_rollouts_restart_pending_commits_mid_episode(reset_fast):
    actor = make_actor()
    perturb_heads(actor)
    mirror = RW.PlasticHostMirror(actor, ENVS, ACT, True)
    for name, start in random_fast(actor).items():
        mirror.sites[name].fast[:] = start
    for seed in range(2):
        observations, native, rewards, dones = rollout(seed)
        truncations = dones & (np.arange(STEPS)[:, None] % 2 == 0)
        mirror.begin_rollout(reset_fast)
        fast = {name: site.fast.copy() for name, site in mirror.sites.items()}
        assert reset_fast == all(not start.any() for start in fast.values())
        host_logits = []
        for step in range(STEPS):
            host_logits.append(mirror(np.ascontiguousarray(observations[step])).copy())
            mirror.observe(native[step], rewards[step], dones[step])
        stream = RW.stream_context(
            torch.from_numpy(native).cuda(), torch.from_numpy(rewards).cuda(),
            torch.from_numpy(dones & ~truncations).float().cuda(), torch.from_numpy(truncations).float().cuda(), WINDOW)
        with torch.no_grad():
            logits = actor.stream(torch.from_numpy(observations).cuda().transpose(0, 1), *stream,
                                  {name: torch.from_numpy(start).cuda() for name, start in fast.items()}, write=True)
        np.testing.assert_allclose(logits.transpose(0, 1).cpu().numpy(), np.stack(host_logits), atol=2e-4)


def unrolled_site(site, context, actions, collected, pending, delay, fast):
    """`PlasticSite.forward` as the recursion it solves, one write at a time."""
    predictions = []
    for env in range(context.shape[0]):
        weights = site.slow + fast[env]
        for step in range(context.shape[1]):
            commits = pending[env, step].nonzero().squeeze(-1)
            if commits.numel():
                here, there = context[env, step], context[env, commits]
                logits = site.key(there) @ site.query(here) + site.delay_bias[delay[step, commits]]
                attention = torch.cat((logits, logits.new_zeros(1))).softmax(0)[:-1]
                pooled = attention @ there
                since = attention @ (collected[env, step] - collected[env, commits])
                outcome = site.outcome(torch.cat((here, pooled, attention @ actions[env, commits], since[None])))
                gain = attention @ torch.sigmoid(site.rate(there)).squeeze(-1)
                address = pooled / torch.linalg.vector_norm(pooled)
                weights = weights + gain * torch.outer(outcome - weights @ address, address)
            predictions.append(weights @ context[env, step])
    return torch.stack(predictions).view(context.shape[0], context.shape[1], -1)


def test_stream_gradient_is_the_recursion_gradient():
    torch.manual_seed(0)
    site = RW.PlasticSite(64, 2 * ACT, ACT, 8, WINDOW).cuda()
    with torch.no_grad():
        for parameter in site.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    site.double()
    observations, native, rewards, dones = rollout()
    actions, collected, pending, delay = context(native, rewards, dones)
    contexts = torch.nn.functional.normalize(
        torch.from_numpy(observations).cuda().transpose(0, 1).double() @ torch.randn(OBS, 64, device="cuda").double(), dim=-1)
    inputs = (contexts, actions.double(), collected.double(), pending, delay,
              0.2 * torch.randn(ENVS, 2 * ACT, 64, device="cuda").double())
    probe = torch.randn(ENVS, STEPS, 2 * ACT, device="cuda").double()
    solved = site(*inputs, write=True)
    reference = unrolled_site(site, *inputs)
    torch.testing.assert_close(solved, reference, atol=1e-9, rtol=0)
    parameters = tuple(site.parameters())
    for ours, theirs in zip(torch.autograd.grad((solved * probe).sum(), parameters),
                            torch.autograd.grad((reference * probe).sum(), parameters)):
        assert theirs.abs().max() > 1e-6
        torch.testing.assert_close(ours, theirs, atol=1e-8, rtol=1e-6)
