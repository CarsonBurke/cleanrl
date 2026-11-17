"""Retro-write v3: the device's masked product is the host's credit recursion."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/retro_write/ppo_continuous_action_retro_write_v3.py"
SPEC = importlib.util.spec_from_file_location("retro_write_v3", MODULE_PATH)
RW = importlib.util.module_from_spec(SPEC)
# The compiler resolves traced functions through their module's name.
sys.modules[SPEC.name] = RW
SPEC.loader.exec_module(RW)

# The fused stage mirrors read CUDA parameters.
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="retro-write requires CUDA")]

OBS, ACT, ENVS, STEPS, WINDOW, GAMMA = 17, 6, 3, 48, 5, 0.9


def make_agent(plastic=True, seed=0):
    torch.manual_seed(seed)
    actor = RW.CreditActor(OBS, 2 * ACT, 0.01, plastic, 2 * ACT, WINDOW, 0.8).cuda()
    return SimpleNamespace(actor=actor, critic=RW.ResidualMLP(OBS, 1, 1.0).cuda(), action_dim=ACT)


def perturb_site(agent, seed=0):
    """Nonzero steps, slow matrix and rates: the untrained site writes nothing."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    site = agent.actor.site
    with torch.no_grad():
        for parameter, scale in ((site.step, 0.3), (site.step_context.weight, 0.3),
                                 (site.slow, 0.3), (site.rate.weight, 2.0)):
            parameter.copy_(scale * torch.randn(parameter.shape, device="cuda", generator=generator))


def rollout(seed=0, done_rate=0.08):
    rng = np.random.default_rng(seed)
    # A random walk, so neighbouring contexts overlap as they do in a real stream.
    observations = np.cumsum(0.3 * rng.standard_normal((STEPS, ENVS, OBS)), axis=0).astype(np.float32)
    uniform = rng.uniform(0.01, 0.99, (STEPS, ENVS, ACT)).astype(np.float32)
    rewards = rng.standard_normal((STEPS, ENVS)).astype(np.float32)
    dones = rng.random((STEPS, ENVS)) < done_rate
    return observations, uniform, rewards, dones


def host_rollout(agent, observations, native, rewards, dones, write=True, shuffle=False):
    mirror = RW.CreditHostMirror(agent, ENVS, write, GAMMA, shuffle)
    mirror.begin_rollout()
    logits = []
    for step in range(STEPS):
        logits.append(mirror(np.ascontiguousarray(observations[step])).copy())
        mirror.observe(native[step], logits[-1], rewards[step], dones[step])
    return np.stack(logits), None if mirror.site is None else mirror.site.fast.copy()


def context(agent, observations, native, logits, rewards, dones, shuffle=False):
    with torch.no_grad():
        values = agent.critic(torch.from_numpy(observations).cuda().transpose(0, 1)).squeeze(-1)
    dones = torch.from_numpy(dones).float().cuda()
    return RW.stream_context(torch.from_numpy(native).cuda(), torch.from_numpy(logits).cuda(),
                             torch.from_numpy(rewards).cuda(), values, dones, torch.zeros_like(dones),
                             WINDOW, GAMMA, shuffle)


def device_rollout(agent, observations, native, logits, rewards, dones, shuffle=False, **kwargs):
    return agent.actor.stream(torch.from_numpy(observations).cuda().transpose(0, 1),
                              *context(agent, observations, native, logits, rewards, dones, shuffle), **kwargs)


@pytest.mark.parametrize("shuffle", [False, True])
def test_stream_matches_host_recursion(shuffle):
    agent = make_agent()
    perturb_site(agent)
    observations, native, rewards, dones = rollout()
    host_logits, host_fast = host_rollout(agent, observations, native, rewards, dones, shuffle=shuffle)
    with torch.no_grad():
        slow, written, _, fast = device_rollout(agent, observations, native, host_logits, rewards, dones,
                                                shuffle, write=True, stats=True)
    assert (written - slow).abs().max() > 0.05
    np.testing.assert_allclose(written.cpu().numpy().transpose(1, 0, 2), host_logits, atol=2e-4)
    np.testing.assert_allclose(fast.cpu().numpy(), host_fast, atol=2e-4)


def test_shuffled_credit_changes_the_writes():
    agent = make_agent()
    perturb_site(agent)
    observations, native, rewards, dones = rollout()
    own, _ = host_rollout(agent, observations, native, rewards, dones)
    other, _ = host_rollout(agent, observations, native, rewards, dones, shuffle=True)
    assert np.abs(own - other).max() > 0.01


def test_untrained_site_is_the_control():
    agent, control = make_agent(), make_agent(plastic=False)
    observations, native, rewards, dones = rollout()
    host_logits, host_fast = host_rollout(agent, observations, native, rewards, dones)
    control_logits, _ = host_rollout(control, observations, native, rewards, dones)
    np.testing.assert_array_equal(host_logits, control_logits)
    assert not host_fast.any()
    with torch.no_grad():
        slow, written = device_rollout(agent, observations, native, host_logits, rewards, dones, write=True)
        reference = control.actor(torch.from_numpy(observations).cuda().transpose(0, 1))
    np.testing.assert_array_equal(written.cpu().numpy(), reference.cpu().numpy())
    np.testing.assert_array_equal(slow.cpu().numpy(), reference.cpu().numpy())


def test_commits_receive_the_advantage_since_from_later_steps_of_their_episode():
    agent = make_agent()
    observations, native, rewards, dones = rollout()
    logits = np.zeros((STEPS, ENVS, 2 * ACT), np.float32)
    _, advantage, pending, delay = (tensor.cpu().numpy() for tensor in
                                    context(agent, observations, native, logits, rewards, dones))
    with torch.no_grad():
        values = agent.critic(torch.from_numpy(observations).cuda()).squeeze(-1).cpu().numpy()
    episode = np.concatenate((np.zeros((1, ENVS), int), np.cumsum(dones, axis=0)[:-1])).T
    for env in range(ENVS):
        for resolver in range(STEPS):
            for commit in range(STEPS):
                expected = (0 < resolver - commit <= WINDOW
                            and episode[env, resolver] == episode[env, commit])
                assert bool(pending[env, resolver, commit]) == expected
                if not expected:
                    assert advantage[env, resolver, commit] == 0.0
                    continue
                assert int(delay[resolver, commit]) == resolver - commit - 1
                since = sum(GAMMA ** k * rewards[commit + k, env] for k in range(resolver - commit))
                target = since + GAMMA ** (resolver - commit) * values[resolver, env] - values[commit, env]
                np.testing.assert_allclose(advantage[env, resolver, commit], target, atol=1e-4)


def test_deviation_features_standardize_the_action():
    torch.manual_seed(0)
    logits = torch.randn(4096, 2 * ACT)
    alpha, beta = (torch.nn.functional.softplus(logits) + 1.0).chunk(2, dim=-1)
    psi = RW.deviation_features(logits, torch.distributions.Beta(alpha, beta).sample())
    z = psi[:, :ACT]
    np.testing.assert_allclose(psi[:, ACT:].numpy(), (z * z - 1.0).numpy(), atol=1e-6)
    assert abs(float(z.mean())) < 0.03 and abs(float(z.square().mean()) - 1.0) < 0.05


def test_no_credit_writes_nothing():
    """Zero advantages leave the policy at its slow matrix, whatever the heads say."""
    agent = make_agent()
    perturb_site(agent)
    observations, native, rewards, dones = rollout()
    psi, advantage, pending, delay = context(agent, observations, native,
                                             np.zeros((STEPS, ENVS, 2 * ACT), np.float32), rewards, dones)
    with torch.no_grad():
        slow, written = agent.actor.stream(torch.from_numpy(observations).cuda().transpose(0, 1),
                                           psi, torch.zeros_like(advantage), pending, delay, write=True)
        frozen, same = agent.actor.stream(torch.from_numpy(observations).cuda().transpose(0, 1),
                                          psi, advantage, pending, delay, write=False)
    np.testing.assert_array_equal(written.cpu().numpy(), slow.cpu().numpy())
    assert same is frozen
    np.testing.assert_array_equal(frozen.cpu().numpy(), slow.cpu().numpy())


def test_a_write_reaches_only_later_steps():
    """Step s's features move the logits after s, never at or before it."""
    agent = make_agent()
    perturb_site(agent)
    observations, native, rewards, dones = rollout(done_rate=0.0)
    psi, advantage, pending, delay = context(agent, observations, native,
                                             np.zeros((STEPS, ENVS, 2 * ACT), np.float32), rewards, dones)
    x = torch.from_numpy(observations).cuda().transpose(0, 1)
    moved = psi.clone()
    moved[:, 20] += 1.0
    with torch.no_grad():
        _, before = agent.actor.stream(x, psi, advantage, pending, delay, write=True)
        _, after = agent.actor.stream(x, moved, advantage, pending, delay, write=True)
    change = (after - before).abs().amax(dim=(0, 2)).cpu().numpy()
    assert not change[:21].any()
    assert change[21:].min() > 0


def test_outer_gradient_starts_at_the_step_maps():
    """At zero steps the loss moves the maps first; rate and decay follow once they are nonzero."""
    agent = make_agent()
    observations, native, rewards, dones = rollout()
    site = agent.actor.site

    def gradients():
        agent.actor.zero_grad()
        _, written = device_rollout(agent, observations, native, np.zeros((STEPS, ENVS, 2 * ACT), np.float32),
                                    rewards, dones, write=True)
        written.square().sum().backward()
        return {name: float(parameter.grad.abs().max()) for name, parameter in site.named_parameters()}

    with torch.no_grad():
        site.slow.normal_(0.0, 0.3)
    first = gradients()
    assert first["step"] > 0 and first["step_context.weight"] > 0
    assert first["rate.weight"] == 0 and first["decay"] == 0
    perturb_site(agent)
    assert min(gradients().values()) > 0


def test_write_drift_is_the_kl_the_writes_add():
    agent = make_agent()
    perturb_site(agent)
    observations, native, rewards, dones = rollout()
    host_logits, _ = host_rollout(agent, observations, native, rewards, dones)

    def distributions(write):
        slow, written = device_rollout(agent, observations, native, host_logits, rewards, dones, write=write)
        return [torch.distributions.Beta(*(torch.nn.functional.softplus(logits) + 1.0).chunk(2, dim=-1))
                for logits in (slow, written)]

    with torch.no_grad():
        assert abs(float(RW.write_drift(*distributions(False)))) < 1e-6
    drift = RW.write_drift(*distributions(True))
    assert float(drift.detach()) > 0
    drift.backward()
    assert agent.actor.site.step.grad.abs().max() > 0


def test_fold_adds_the_mean_fast_weights_to_the_slow_matrix():
    agent = make_agent()
    perturb_site(agent)
    observations, native, rewards, dones = rollout()
    mirror = RW.CreditHostMirror(agent, ENVS, True, GAMMA, False)
    mirror.begin_rollout()
    for step in range(STEPS):
        logits = mirror(np.ascontiguousarray(observations[step])).copy()
        mirror.observe(native[step], logits, rewards[step], dones[step])
    before = agent.actor.site.slow.detach().cpu().numpy().copy()
    mirror.fold()
    np.testing.assert_allclose(agent.actor.site.slow.detach().cpu().numpy(),
                               before + mirror.site.fast.mean(axis=0), atol=1e-6)
    mirror.begin_rollout()
    assert not mirror.site.fast.any() and not mirror.site.pending.any()


def test_write_drift_is_the_beta_kl_and_traces():
    torch.manual_seed(0)
    Beta = torch.distributions.Beta
    slow = Beta(1.0 + 30.0 * torch.rand(64, ACT, device="cuda"), 1.0 + 30.0 * torch.rand(64, ACT, device="cuda"))
    written = Beta(1.0 + 30.0 * torch.rand(64, ACT, device="cuda"), 1.0 + 30.0 * torch.rand(64, ACT, device="cuda"))
    expected = torch.distributions.kl_divergence(written, slow).sum(-1).mean()
    np.testing.assert_allclose(float(RW.write_drift(slow, written)), float(expected), rtol=1e-4)
    compiled = torch.compile(lambda a, b, c, d: RW.write_drift(Beta(a, b, validate_args=False),
                                                               Beta(c, d, validate_args=False)), fullgraph=True)
    traced = compiled(slow.concentration1, slow.concentration0, written.concentration1, written.concentration0)
    np.testing.assert_allclose(float(traced), float(expected), rtol=1e-4)
