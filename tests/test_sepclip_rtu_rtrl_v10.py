"""RTU-RTRL derivative and rollout contracts; run through mlq, never as bare ML."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl import ppo_continuous_action_sepclip_rtu_rtrl_v10 as trial
from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.vector_norm import VectorObsNorm
from cleanrl.shared.runtime import configure_runtime

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
T, N, D, UNITS, INPUT = 37, 3, 17, 5, 4
# The default env is HalfCheetah: D = 17 with positions [0:8) and the masked velocity slots [8:16).
P = trial.POSITION_DIMS["HalfCheetah-v4"]
PREDICTIVE = dict(mask_velocities=True, memory_readout="predictive")


@pytest.fixture(autouse=True)
def runtime():
    # Every trainer run compiles fresh modules; without a reset the suite, not any one run, hits dynamo's recompile limit.
    torch._dynamo.reset()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(7)


def spaces():
    return SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                           single_action_space=gym.spaces.Box(-1.0, 1.0, (6,)))


def make_args(**overrides):
    fields = dict(num_steps=T, num_envs=N, rtu_units=UNITS, rtu_input_dim=INPUT, compile=False)
    return trial.validate_args(trial.Args(**(fields | overrides)))


def make_agent(**overrides):
    agent = trial.Agent(spaces(), make_args(**overrides)).cuda().double()
    agent.normalize_matrices()
    return agent


def links(steps=T, seed=3):
    generator = torch.Generator().manual_seed(seed)
    return (torch.rand((steps, N), generator=generator) > 0.08).double().cuda()


@torch.no_grad()
def plant_readout(rtu):
    """A nonzero readout, as a refit would leave it, so c actually depends on z."""
    rtu.readout_weight.copy_(torch.randn_like(rtu.readout_weight))
    rtu.readout_scale.copy_(0.5 + torch.rand_like(rtu.readout_scale))


def unrolled(rtu, x, live, start_re, start_im):
    """Reference: the same recurrence as an explicit Python loop, differentiable through time."""
    a, b, gamma, *_ = trial.polar(rtu.nu_log, rtu.omega_log)
    re, im = start_re, start_im
    states = []
    for t in range(x.shape[0]):
        input_re, input_im = rtu.split(rtu.inject(x[t]))
        link = live[t, :, None]
        re, im = (a * link * re - b * link * im + gamma * input_re,
                  a * link * im + b * link * re + gamma * input_im)
        states.append((re, im))
    return torch.stack([s[0] for s in states]), torch.stack([s[1] for s in states])


def bptt_gradients(rtu, x, live, start_re, start_im, weights_re, weights_im):
    params = (rtu.nu_log, rtu.omega_log, rtu.inject[0].weight)
    re, im = unrolled(rtu, x, live, start_re, start_im)
    objective = (weights_re * re).sum() + (weights_im * im).sum()
    return torch.autograd.grad(objective, params), (re.detach(), im.detach())


def rtrl_gradients(rtu, observations, weights_re, weights_im):
    params = (rtu.nu_log, rtu.omega_log, rtu.inject[0].weight)
    re, im = rtu.rollout_state(observations.flatten(0, 1))
    objective = (weights_re.flatten(0, 1) * re).sum() + (weights_im.flatten(0, 1) * im).sum()
    return torch.autograd.grad(objective, params, retain_graph=True)


def test_scan_matches_time_loop_with_resets():
    agent = make_agent()
    rtu = agent.actor.rtu
    a, b, *_ = trial.polar(rtu.nu_log, rtu.omega_log)
    live = links()
    masks = trial.link_masks(live)
    inj_re, inj_im = torch.randn(T, N, UNITS).cuda().double(), torch.randn(T, N, UNITS).cuda().double()
    re, im = trial.causal_scan(inj_re, inj_im, a, b, masks)
    y_re, y_im = torch.zeros(N, UNITS).cuda().double(), torch.zeros(N, UNITS).cuda().double()
    for t in range(T):
        link = live[t, :, None]
        y_re, y_im = (inj_re[t] + link * (a * y_re - b * y_im), inj_im[t] + link * (a * y_im + b * y_re))
        assert torch.allclose(re[t], y_re, atol=1e-11) and torch.allclose(im[t], y_im, atol=1e-11)


def test_rtrl_matches_bptt_within_and_across_rollouts():
    """Exact RTRL: frozen-parameter gradients equal an unrolled reference for the whole history."""
    agent = make_agent()
    rtu = agent.actor.rtu
    observations = torch.randn(2 * T, N, D).cuda().double()
    live = links(2 * T)
    live[T, 0] = 0.0  # a reset exactly on the rollout boundary must clear the carried traces
    live[T, 1] = 1.0  # and a live boundary must carry them
    x = rtu.project(observations).detach()
    weights_re, weights_im = torch.randn(2 * T, N, UNITS).cuda().double(), torch.randn(2 * T, N, UNITS).cuda().double()
    zero = torch.zeros(N, UNITS).cuda().double()
    tail = rtu.track(observations[:T], live[:T], zero, zero)
    tail = rtu.track(observations[T:], live[T:], *tail)
    # The second rollout's credit must reach through the boundary into the first rollout.
    reference, (z_re, z_im) = bptt_gradients(rtu, x, live, zero, zero, weights_re * (torch.arange(2 * T).cuda() >= T)[:, None, None],
                                             weights_im * (torch.arange(2 * T).cuda() >= T)[:, None, None])
    assert torch.allclose(rtu.z_re, z_re[T:], atol=1e-10) and torch.allclose(rtu.z_im, z_im[T:], atol=1e-10)
    for ours, theirs in zip(rtrl_gradients(rtu, observations[T:], weights_re[T:], weights_im[T:]), reference):
        assert torch.allclose(ours, theirs, rtol=1e-8, atol=1e-8)


def test_onestep_credit_differs_and_is_truncated():
    exact, onestep = make_agent(), make_agent(history="onestep")
    onestep.load_state_dict(exact.state_dict())
    observations = torch.randn(T, N, D).cuda().double()
    live, zero = torch.ones(T, N).cuda().double(), torch.zeros(N, UNITS).cuda().double()
    weights = torch.randn(T, N, UNITS).cuda().double()
    exact.actor.rtu.track(observations, live, zero, zero)
    onestep.actor.rtu.track(observations, live, zero, zero)
    # z itself stays exact; only the credit path is truncated.
    assert torch.equal(exact.actor.rtu.z_re, onestep.actor.rtu.z_re)
    first = rtrl_gradients(exact.actor.rtu, observations, weights, weights)[2]
    second = rtrl_gradients(onestep.actor.rtu, observations, weights, weights)[2]
    assert (first - second).norm() > 0.1 * first.norm()


@pytest.mark.parametrize("state", ["linearized", "refreshed"])
def test_epoch_state_tracks_parameter_moves(state):
    agent = make_agent(epoch_state=state)
    rtu = agent.actor.rtu
    observations = torch.randn(T, N, D).cuda().double()
    live, zero = links(), torch.zeros(N, UNITS).cuda().double()
    rtu.track(observations, live, zero, zero)
    exact_error = []
    for scale in (1e-3, 1e-4):
        anchor = [p.detach().clone() for p in (rtu.nu_log, rtu.omega_log, rtu.inject[0].weight)]
        with torch.no_grad():
            for p in (rtu.nu_log, rtu.omega_log, rtu.inject[0].weight):
                p.add_(scale * torch.randn_like(p))
            re, im = rtu.rollout_state(observations.flatten(0, 1))
            exact = unrolled(rtu, rtu.project(observations), live, zero, zero)
            exact_error.append(float((re.view_as(exact[0]) - exact[0]).norm() + (im.view_as(exact[1]) - exact[1]).norm()))
            for p, value in zip((rtu.nu_log, rtu.omega_log, rtu.inject[0].weight), anchor):
                p.copy_(value)
    if state == "refreshed":
        assert max(exact_error) < 1e-10
    else:
        # Second-order residual: a tenfold smaller move leaves about a hundredfold smaller error.
        assert exact_error[1] < exact_error[0] / 30.0


def fused_gradients(trunk, observations, live, start, weights, params):
    """Reference: unroll the fused trunk's whole history and backpropagate through time."""
    rtu = trunk.rtu
    re, im = unrolled(rtu, rtu.project(observations), live, start, start)
    output = trunk._output(trunk.hidden(observations[T:], re[T:], im[T:]))
    return torch.autograd.grad((weights * output).sum(), params)


@pytest.mark.parametrize("readout", ["fused", "predictive"])
@pytest.mark.parametrize("state", ["linearized", "refreshed"])
def test_rtrl_through_the_fused_input_matches_bptt_across_a_forced_reset(state, readout):
    """A predictive readout is linear in z, so the same phantom credit must reach the cell through c."""
    agent = make_agent(epoch_state=state, **(PREDICTIVE if readout == "predictive" else {}))
    trunk, rtu = agent.actor, agent.actor.rtu
    if readout == "predictive":
        plant_readout(rtu)
    observations = torch.randn(2 * T, N, D).cuda().double()
    live = links(2 * T)
    live[T, 0] = 0.0  # a forced reset on the boundary clears the carried traces
    live[T, 1] = 1.0  # and a live boundary carries them
    zero = torch.zeros(N, UNITS).cuda().double()
    tail = rtu.track(observations[:T], live[:T], zero, zero)
    rtu.track(observations[T:], live[T:], *tail)
    weights = torch.randn(T, N, 12).cuda().double()
    first = trunk.first[0]
    params = (rtu.nu_log, rtu.omega_log, rtu.inject[0].weight, first.gate.weight, first.up.weight, first.down.weight,
              trunk.second[0].up.weight, trunk.head[0].weight)
    ours = torch.autograd.grad((weights.flatten(0, 1) * trunk(observations[T:].flatten(0, 1))).sum(), params)
    # Project's credit is one-step by design and tested below; everything here carries the whole history.
    reference = fused_gradients(trunk, observations, live, zero, weights, params)
    for mine, theirs in zip(ours, reference):
        assert theirs.norm() > 0
        assert torch.allclose(mine, theirs, rtol=1e-7, atol=1e-8)
    # The match has teeth: dropping credit from before the boundary changes the psi gradient.
    severed = live.clone()
    severed[T] = 0.0
    without = fused_gradients(trunk, observations, severed, zero, weights, params)
    assert (without[1] - reference[1]).norm() > 1e-3 * reference[1].norm()


def test_project_gets_one_step_credit():
    """With links cut z_t = gamma W x_t, so one-step credit is exact; with memory it truncates BPTT."""
    agent = make_agent()
    trunk, rtu = agent.actor, agent.actor.rtu
    observations = torch.randn(2 * T, N, D).cuda().double()
    zero = torch.zeros(N, UNITS).cuda().double()
    weights = torch.randn(T, N, 12).cuda().double()
    params = (rtu.project[0].weight,)
    results = {}
    for name, live in (("cut", torch.zeros(2 * T, N).cuda().double()), ("live", torch.ones(2 * T, N).cuda().double())):
        tail = rtu.track(observations[:T], live[:T], zero, zero)
        rtu.track(observations[T:], live[T:], *tail)
        ours = torch.autograd.grad((weights.flatten(0, 1) * trunk(observations[T:].flatten(0, 1))).sum(), params)[0]
        results[name] = ours, fused_gradients(trunk, observations, live, zero, weights, params)[0]
    assert results["cut"][0].norm() > 0
    assert torch.allclose(*results["cut"], rtol=1e-7, atol=1e-8)
    assert (results["live"][0] - results["live"][1]).norm() > 1e-3 * results["live"][1].norm()


def test_fused_input_width_follows_the_recurrent_heads():
    both, critic = make_agent(), make_agent(recurrent_heads="critic")
    off = make_agent(history="off")
    assert both.actor.first[0].gate.in_features == both.critic.first[0].gate.in_features == D + 2 * UNITS
    assert critic.actor.rtu is None and critic.critic.rtu is not None
    assert critic.actor.first[0].gate.in_features == D and critic.critic.first[0].gate.in_features == D + 2 * UNITS
    assert off.actor.rtu is None and off.critic.rtu is None and off.actor.first[0].gate.in_features == D


def test_z_is_linear_in_observations_at_fixed_parameters():
    agent = make_agent()
    rtu = agent.actor.rtu
    one, two = torch.randn(T, N, D).cuda().double(), torch.randn(T, N, D).cuda().double()
    live, zero = links(), torch.zeros(N, UNITS).cuda().double()

    def z_of(observations):
        rtu.track(observations, live, zero, zero)
        return rtu.z_re.clone(), rtu.z_im.clone()

    re, im = z_of(one)
    assert re.abs().max() > 1e-3 and im.abs().max() > 1e-3
    doubled, joint = z_of(2.0 * one), z_of(one + two)
    other = z_of(two)
    assert torch.allclose(doubled[0], 2.0 * re, atol=1e-11) and torch.allclose(doubled[1], 2.0 * im, atol=1e-11)
    assert torch.allclose(joint[0], re + other[0], atol=1e-11) and torch.allclose(joint[1], im + other[1], atol=1e-11)


def test_host_z_is_linear_in_observations():
    agent = trial.Agent(spaces(), make_args()).cuda()
    agent.normalize_matrices()
    single, double = trial.ResidualHostMirror(agent.actor, N), trial.ResidualHostMirror(agent.actor, N)
    for observation in torch.randn(T, N, D).numpy():
        single(observation)
        double(2.0 * observation)
    assert np.abs(single.z).max() > 1e-3
    np.testing.assert_allclose(double.z, 2.0 * single.z, rtol=1e-3, atol=1e-4)


def test_one_step_difference_is_linearly_recoverable_from_z():
    """Slow positions hide their change from the current frame; z holds it, and memory is why."""
    steps, envs, dim, units = 1000, 8, 4, 32
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn((steps, envs, dim), generator=generator, dtype=torch.float64).cuda()
    positions = [noise[0]]
    for t in range(1, steps):
        positions.append(0.9 * positions[-1] + noise[t])
    positions = torch.stack(positions)
    targets = positions[1:] - positions[:-1]
    rtu = trial.RecurrentTraceUnit(dim, units, dim, steps, envs, history="rtrl", epoch_state="linearized").cuda().double()
    zero = torch.zeros(envs, units).cuda().double()

    def recovered(live):
        rtu.track(positions, live, zero, zero)
        return trial.heldout_r2(torch.cat((rtu.z_re, rtu.z_im), dim=-1)[1:], targets)

    assert (recovered(torch.ones(steps, envs).cuda().double()) > 0.9).all()
    assert (recovered(torch.zeros(steps, envs).cuda().double()) < 0.2).all()
    assert (trial.heldout_r2(positions[1:], targets) < 0.2).all()


def device_outputs(agent, observations, live, start_re, start_im):
    rtu = agent.actor.rtu
    with torch.no_grad():
        tail = rtu.track(observations, live, start_re, start_im)
        output = agent.actor(observations.flatten(0, 1)).unflatten(0, observations.shape[:2])
    return output.cpu().numpy(), tail


def test_host_mirror_matches_device_across_resets_and_refreshes():
    agent = trial.Agent(spaces(), make_args()).cuda()
    agent.normalize_matrices()
    host = trial.ResidualHostMirror(agent.actor, N)
    assert np.shares_memory(host.z, host.fused)
    start = (torch.zeros(N, UNITS).cuda(),) * 2
    previous = torch.zeros(N).cuda()
    for rollout in range(2):
        observations = torch.randn(T, N, D)
        ended = torch.rand(T, N) < 0.08
        ended[-1, 0] = True  # a reset exactly on the rollout boundary
        outputs = []
        for t in range(T):
            outputs.append(host(observations[t].numpy()).copy())
            host.observe_done(ended[t].numpy())
        device_ended = ended.float().cuda()
        device, start = device_outputs(agent, observations.cuda(), trial.link_flags(previous, device_ended, True), *start)
        previous = device_ended[-1]
        np.testing.assert_allclose(np.stack(outputs), device, atol=2e-4, rtol=2e-4)
        np.testing.assert_allclose(host.z, torch.cat(start, dim=-1).cpu().numpy(), atol=2e-4, rtol=2e-4)
        with torch.no_grad():
            memoryless = agent.actor._output(agent.actor.hidden(
                observations.cuda(), torch.zeros(T, N, UNITS).cuda(), torch.zeros(T, N, UNITS).cuda())).cpu().numpy()
        assert np.abs(memoryless - device).max() > 1e-3  # the agreement above depends on z
        # The next rollout continues host and device state under new parameters.
        with torch.no_grad():
            for parameter in agent.actor.parameters():
                if parameter.requires_grad:
                    parameter.add_(0.01 * torch.randn_like(parameter))
        agent.normalize_matrices()
        host.refresh()


def test_bootstrap_step_continues_stored_state():
    """A truncated transition's final observation continues z; a live tail link cuts at resets."""
    agent = make_agent()
    rtu = agent.critic.rtu
    observations = torch.randn(T, N, D).cuda().double()
    zero = torch.zeros(N, UNITS).cuda().double()
    live = torch.ones(T, N).cuda().double()
    rtu.track(observations, live, zero, zero)
    with torch.no_grad():
        continued = rtu.advance(observations[10], rtu.z_re[9], rtu.z_im[9], torch.ones(N, 1).cuda().double())
        assert torch.allclose(continued[0], rtu.z_re[10]) and torch.allclose(continued[1], rtu.z_im[10])
        cut = rtu.advance(observations[10], rtu.z_re[9], rtu.z_im[9], torch.zeros(N, 1).cuda().double())
        fresh = rtu.advance(observations[10], zero, zero, torch.ones(N, 1).cuda().double())
        assert torch.equal(cut[0], fresh[0]) and not torch.equal(cut[0], continued[0])
        # The whole trunk's bootstrap step agrees with its rollout forward at the same transition.
        stepped = agent.critic.forward_step(observations[10], rtu.z_re[9], rtu.z_im[9], torch.ones(N, 1).cuda().double())
        rollout = agent.critic(observations.flatten(0, 1)).unflatten(0, (T, N))[10]
        assert torch.allclose(stepped, rollout, atol=1e-11)


@pytest.mark.parametrize("state", ["linearized", "refreshed"])
def test_compiled_replays_see_retracked_traces(state):
    args = make_args(compile=True, epoch_state=state)
    args.norm_adv, args.clip_vloss = False, False
    agent = trial.Agent(spaces(), args).cuda()
    agent.normalize_matrices()
    assert agent.actor.rtu.q_re.shape == (T, N, UNITS, INPUT)
    native = torch.rand(T * N, 6).cuda().clamp(1e-3, 1 - 1e-3)
    advantages, zeros = torch.randn(T * N).cuda(), torch.zeros(T * N).cuda()
    compiled = torch.compile(lambda *batch: trial.ppo_loss(agent, *batch, args), mode="reduce-overhead", fullgraph=True)
    start = torch.zeros(N, UNITS).cuda()

    def gradient(function, observations):
        loss, _ = function(observations, native, zeros, advantages, zeros, zeros)
        agent.zero_grad(set_to_none=True)
        loss.backward()
        return loss.detach().clone(), agent.actor.rtu.inject[0].weight.grad.clone(), agent.actor.rtu.omega_log.grad.clone()

    for _ in range(3):  # new traces between replays must reach the static graph inputs
        observations = torch.randn(T * N, D).cuda()
        with torch.no_grad():
            for trunk in (agent.actor, agent.critic):
                trunk.rtu.track(observations.unflatten(0, (T, N)), links().float(), start, start)
        torch.compiler.cudagraph_mark_step_begin()
        compiled_result = gradient(compiled, observations)
        eager_result = gradient(lambda *batch: trial.ppo_loss(agent, *batch, args), observations)
        assert all(value.abs().max() > 0 for value in eager_result)
        for ours, theirs in zip(compiled_result, eager_result):
            torch.testing.assert_close(ours, theirs, atol=2e-4, rtol=2e-3)


def scalars(path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    run = next(path.glob("runs/*"))
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    return {tag: [item.value for item in events.Scalars(tag)] for tag in events.Tags()["scalars"]}


def run_main(module, monkeypatch, directory, *flags):
    directory.mkdir()
    monkeypatch.chdir(directory)
    # 1024 steps over 2 rollouts crosses HalfCheetah's 1000-step truncation on the real backend.
    monkeypatch.setattr("sys.argv", ["trainer", "--num-envs", "2", "--num-steps", "768", "--total-timesteps", "3072",
                                     "--update-epochs", "2", "--no-staggered-starts", "--no-norm-adv",
                                     "--no-clip-vloss", "--clip-coef-upper", "0.2", *flags])
    module.main()
    return scalars(directory)


def test_off_is_bitwise_control(monkeypatch, tmp_path):
    ours = run_main(trial, monkeypatch, tmp_path / "ours", "--history", "off", "--no-compile")
    base = run_main(control, monkeypatch, tmp_path / "base", "--no-compile")
    for tag in ("losses/policy_loss", "losses/value_loss", "losses/approx_kl", "grad/actor_preclip_norm",
                "grad/critic_preclip_norm"):
        assert ours[tag] == base[tag], tag


@pytest.mark.parametrize(("flags", "labels"), [
    (("--history", "rtrl"), ("actor", "critic")),
    (("--history", "rtrl", "--epoch-state", "refreshed"), ("actor", "critic")),
    (("--history", "onestep"), ("actor", "critic")),
    (("--history", "rtrl", "--no-memory"), ("actor", "critic")),
    (("--history", "rtrl", "--mask-velocities", "--probe-interval", "1"), ("actor", "critic")),
    (("--history", "rtrl", "--mask-velocities", "--position-differences"), ("actor", "critic")),
    (("--history", "rtrl", "--recurrent-heads", "critic"), ("critic",)),
    (("--history", "rtrl", "--recurrent-heads", "actor"), ("actor",)),
])
def test_trainer_runs_through_truncation_and_boundaries(monkeypatch, tmp_path, flags, labels):
    metrics = run_main(trial, monkeypatch, tmp_path / "run", *flags)
    assert len(metrics["losses/policy_loss"]) == 2
    assert all(np.isfinite(values).all() for name, values in metrics.items() if name != "losses/explained_variance")
    assert metrics["charts/episodic_length"]  # an episode truncated inside the run
    for label in labels:
        assert metrics[f"rtu/{label}_state_norm"][0] > 0
        assert metrics[f"grad/{label}_rtu_preclip_norm"][1] > 0
        assert 0 < metrics[f"rtu/{label}_z_weight_share"][1] < 1
    assert not any(tag.startswith(f"rtu/{label}") for label in {"actor", "critic"} - set(labels) for tag in metrics)
    if "--probe-interval" in flags:
        for tag in ("two_frames", "actor_z", "actor_hidden", "critic_z"):
            assert len(metrics[f"probe/{tag}_forward_r2"]) == 2


def test_masked_memoryless_reference_runs(monkeypatch, tmp_path):
    metrics = run_main(trial, monkeypatch, tmp_path / "run", "--history", "off", "--mask-velocities", "--position-differences")
    assert np.isfinite(metrics["losses/policy_loss"]).all() and not any(tag.startswith("rtu/") for tag in metrics)


def test_link_flags_cut_at_episode_ends_or_everywhere_without_memory():
    ended = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    previous = torch.tensor([1.0, 0.0])
    expected = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert torch.equal(trial.link_flags(previous, ended, True), expected)
    assert torch.equal(trial.link_flags(previous, ended, False), torch.zeros_like(expected))


def test_no_memory_state_is_a_function_of_the_current_input():
    agent = make_agent()
    rtu = agent.critic.rtu
    x = torch.randn((T, N, D)).cuda().double()
    start = torch.randn((N, UNITS)).cuda().double()
    rtu.track(x, torch.zeros((T, N)).cuda().double(), start, start)
    a, b, gamma, *_ = trial.polar(rtu.nu_log, rtu.omega_log)
    input_re, _ = rtu.split(rtu.inject(rtu.project(x)))
    assert torch.allclose(rtu.z_re, gamma * input_re)


def test_velocity_mask_differences_and_episode_boundaries():
    mask = trial.VelocityMask(2, True)
    first = np.array([[1.0, 2.0, 9.0, 9.0, 9.0], [0.0, 0.0, 9.0, 9.0, 9.0]], dtype=np.float32)
    mask(first)
    np.testing.assert_array_equal(first[:, 2:], 0.0)
    transition = np.array([[2.0, 2.0, 9.0, 9.0, 9.0], [1.0, 1.0, 9.0, 9.0, 9.0]], dtype=np.float32)
    following = transition.copy()
    following[1] = [5.0, 5.0, 9.0, 9.0, 9.0]
    mask.step(following, transition, np.array([False, True]))
    np.testing.assert_array_equal(following[0], transition[0])
    assert transition[0, 2] > 0 and transition[0, 3] == 0 and transition[1, 2] > 0
    np.testing.assert_array_equal(following[1, 2:], 0.0)
    np.testing.assert_array_equal(transition[:, 4], 0.0)
    assert mask.previous[1, 0] == 5.0


def test_heldout_r2_separates_signal_from_noise():
    generator = torch.Generator().manual_seed(0)
    features = torch.randn((400, 8, 6), generator=generator)
    signal = features[..., :2] @ torch.tensor([[1.0, 2.0], [3.0, -1.0]])
    assert (trial.heldout_r2(features, signal) > 0.99).all()
    assert (trial.heldout_r2(features, torch.randn((400, 8, 2), generator=generator)) < 0.05).all()


def test_frozen_cell_is_the_rtrl_cell_at_init_and_takes_no_credit():
    torch.manual_seed(11)
    trained = make_agent()
    torch.manual_seed(11)
    frozen = make_agent(history="frozen")
    assert torch.equal(trained.actor.rtu.inject[0].weight, frozen.actor.rtu.inject[0].weight)
    assert not any(p.requires_grad for p in frozen.actor.rtu.parameters())
    assert frozen.actor.recurrent_parameters() == () and frozen.actor.rtu.q_re.numel() == 0
    observations = torch.randn(T, N, D).cuda().double()
    live, zero = links(), torch.zeros(N, UNITS).cuda().double()
    for agent in (trained, frozen):
        agent.actor.rtu.track(observations, live, zero, zero)
    assert torch.equal(trained.actor.rtu.z_re, frozen.actor.rtu.z_re)
    output = frozen.actor(observations.flatten(0, 1))
    output.square().sum().backward()
    # z still reaches the policy as an input: the first stage learns from it, the cell does not.
    assert frozen.actor.first[0].up.weight.grad[:, D:].abs().max() > 0
    assert all(p.grad is None for p in frozen.actor.rtu.parameters())
    torch.testing.assert_close(output, trained.actor(observations.flatten(0, 1)), rtol=0, atol=0)


def test_frozen_rejects_a_rescan():
    with pytest.raises(ValueError, match="frozen"):
        make_args(history="frozen", epoch_state="refreshed")


def test_frozen_trainer_runs_masked(monkeypatch, tmp_path):
    metrics = run_main(trial, monkeypatch, tmp_path / "run", "--history", "frozen", "--mask-velocities", "--probe-interval", "1")
    assert all(np.isfinite(values).all() for name, values in metrics.items() if name != "losses/explained_variance")
    assert metrics["charts/episodic_length"]
    for label in ("actor", "critic"):
        assert f"grad/{label}_rtu_preclip_norm" not in metrics and f"rtu/{label}_q_norm" not in metrics
        assert metrics[f"rtu/{label}_state_norm"][0] > 0 and max(metrics[f"rtu/{label}_state_shift"]) < 1e-5
    assert len(metrics["probe/actor_z_forward_r2"]) == 2


def test_fused_default_is_v5():
    # v5 is an untracked sibling: a checkout without it skips this comparison instead of failing collection.
    previous = pytest.importorskip("cleanrl.ppo_continuous_action_sepclip_rtu_rtrl_v5")
    fields = dict(num_steps=T, num_envs=N, rtu_units=UNITS, rtu_input_dim=INPUT, compile=False)
    torch.manual_seed(5)
    ours = trial.Agent(spaces(), make_args()).cuda().double()
    torch.manual_seed(5)
    theirs = previous.Agent(spaces(), previous.validate_args(previous.Args(**fields))).cuda().double()
    ours_state, theirs_state = ours.state_dict(), theirs.state_dict()
    assert list(ours_state) == list(theirs_state)
    for name, value in ours_state.items():
        assert torch.equal(value, theirs_state[name]), name
    observations = torch.randn(T, N, D).cuda().double()
    live, zero = links(), torch.zeros(N, UNITS).cuda().double()
    for agent in (ours, theirs):
        agent.actor.rtu.track(observations, live, zero, zero)
    torch.testing.assert_close(ours.actor(observations.flatten(0, 1)), theirs.actor(observations.flatten(0, 1)),
                               rtol=0, atol=0)


def test_predictive_readout_fills_the_velocity_slots_at_observation_width():
    agent = make_agent(**PREDICTIVE)
    for trunk in (agent.actor, agent.critic):
        assert trunk.first[0].gate.in_features == trunk.first[0].up.in_features == D
        assert trunk.rtu.readout_weight.shape == (P, 2 * UNITS + 1) and trunk.rtu.readout_scale.shape == (P,)
        assert not trunk.rtu.readout_weight.requires_grad and not trunk.rtu.readout_scale.requires_grad
    trunk, rtu = agent.actor, agent.actor.rtu
    observations = torch.randn(T, N, D).cuda().double()
    observations[..., P:] = 0.0  # as VelocityMask leaves them
    live, zero = links(), torch.zeros(N, UNITS).cuda().double()
    rtu.track(observations, live, zero, zero)
    flat = observations.flatten(0, 1)
    with torch.no_grad():
        # The zero readout makes the first rollout memoryless input-wise.
        raw = trunk._output(F.normalize(trunk.first(flat), p=2, dim=-1))
        torch.testing.assert_close(trunk(flat), raw, rtol=0, atol=1e-12)
        plant_readout(rtu)
        re, im = rtu.z_re.flatten(0, 1), rtu.z_im.flatten(0, 1)
        # The slots carry c alone, whatever the observation held there.
        noisy = flat.clone()
        noisy[:, P:2 * P] = torch.randn_like(noisy[:, P:2 * P])
        torch.testing.assert_close(trunk.hidden(noisy, re, im), trunk.hidden(flat, re, im), rtol=0, atol=0)
        assert (trunk(flat) - raw).abs().max() > 1e-3
        # Bootstrap steps take the same readout path as the rollout forward.
        stepped = trunk.forward_step(observations[10], rtu.z_re[9], rtu.z_im[9], live[10, :, None])
        torch.testing.assert_close(stepped, trunk(flat).unflatten(0, (T, N))[10], rtol=0, atol=1e-11)


def test_fit_recovers_a_planted_readout_and_skips_cut_links():
    agent = make_agent(history="frozen", **PREDICTIVE)
    rtu = agent.actor.rtu
    live, zero = links(), torch.zeros(N, UNITS).cuda().double()
    assert (live[1:] == 0).any()
    rtu.track(torch.randn(T, N, D).cuda().double(), live, zero, zero)
    z = torch.cat((rtu.z_re, rtu.z_im), dim=-1)
    weight, bias = torch.randn(P, 2 * UNITS).cuda().double(), torch.randn(P).cuda().double()
    steps = z @ weight.T + bias
    positions = [torch.randn(N, P).cuda().double()]
    for t in range(T - 1):
        # Across a cut link the next frame is unrelated: a fit that counted it could not be exact.
        positions.append(torch.where(live[t + 1, :, None] > 0, positions[-1] + steps[t],
                                     50.0 * torch.randn(N, P).cuda().double()))
    observations = torch.randn(T, N, D).cuda().double()
    observations[..., :P] = torch.stack(positions)
    observations[..., P:2 * P] = 0.0
    r2 = trial.fit_predictive_readout(rtu, observations, live, P, ridge=0.0)
    torch.testing.assert_close(rtu.readout_weight, torch.cat((weight, bias[:, None]), dim=-1), rtol=0, atol=1e-6)
    assert abs(float(r2) - 1.0) < 1e-9
    # c has unit second moment per dimension over the fit pairs.
    c, fit = rtu.readout(rtu.z_re, rtu.z_im)[:-1], live[1:, :, None]
    torch.testing.assert_close((fit * c.square()).sum((0, 1)) / fit.sum(), torch.ones(P).cuda().double())
    # The default ridge barely shrinks a well-determined fit; counting the cut links breaks it.
    assert float(trial.fit_predictive_readout(rtu, observations, live, P)) > 0.98
    trial.fit_predictive_readout(rtu, observations, torch.ones_like(live), P, ridge=0.0)
    assert (rtu.readout_weight[:, :-1] - weight).abs().max() > 1e-2


def test_predictive_host_mirror_matches_device_across_resets_and_a_refit():
    agent = trial.Agent(spaces(), make_args(**PREDICTIVE)).cuda()
    agent.normalize_matrices()
    rtu = agent.actor.rtu
    host = trial.ResidualHostMirror(agent.actor, N)
    assert host.source.shape == (N, D) and np.shares_memory(host.z, host.fused)
    start = (torch.zeros(N, UNITS).cuda(),) * 2
    previous_ended = torch.zeros(N).cuda()
    for rollout in range(2):
        observations = torch.randn(T, N, D)
        observations[..., P:] = 0.0
        ended = torch.rand(T, N) < 0.08
        ended[-1, 0] = True  # a reset exactly on the rollout boundary
        outputs = []
        for t in range(T):
            outputs.append(host(observations[t].numpy()).copy())
            host.observe_done(ended[t].numpy())
        device_ended = ended.float().cuda()
        live = trial.link_flags(previous_ended, device_ended, True)
        device, start = device_outputs(agent, observations.cuda(), live, *start)
        previous_ended = device_ended[-1]
        np.testing.assert_allclose(np.stack(outputs), device, atol=2e-4, rtol=2e-4)
        np.testing.assert_allclose(host.z, torch.cat(start, dim=-1).cpu().numpy(), atol=2e-4, rtol=2e-4)
        with torch.no_grad():
            raw = agent.actor._output(F.normalize(agent.actor.first(observations.cuda()), p=2, dim=-1)).cpu().numpy()
        if rollout:
            assert np.abs(raw - device).max() > 1e-3  # the agreement above depends on the refit readout
        else:
            np.testing.assert_allclose(device, raw, atol=1e-6, rtol=0)
        # The next rollout continues host and device state under new parameters and a refit readout.
        with torch.no_grad():
            for parameter in agent.actor.parameters():
                if parameter.requires_grad:
                    parameter.add_(0.01 * torch.randn_like(parameter))
        agent.normalize_matrices()
        trial.fit_predictive_readout(rtu, observations.cuda(), live, P)
        assert rtu.readout_weight.abs().max() > 0
        host.refresh()


def test_predictive_frozen_cell_takes_no_credit_through_the_readout():
    agent = make_agent(history="frozen", **PREDICTIVE)
    trunk, rtu = agent.actor, agent.actor.rtu
    plant_readout(rtu)
    assert trunk.recurrent_parameters() == ()
    observations = torch.randn(T, N, D).cuda().double()
    live, zero = links(), torch.zeros(N, UNITS).cuda().double()
    rtu.track(observations, live, zero, zero)
    trunk(observations.flatten(0, 1)).square().sum().backward()
    # c reaches the policy as an input: the first stage learns from its slots, the cell and readout do not.
    assert trunk.first[0].up.weight.grad[:, P:2 * P].abs().max() > 0
    assert all(p.grad is None for p in rtu.parameters())


@pytest.mark.parametrize("history", ["frozen", "rtrl"])
def test_predictive_trainer_runs_masked(monkeypatch, tmp_path, history):
    metrics = run_main(trial, monkeypatch, tmp_path / "run", "--history", history, "--mask-velocities",
                       "--memory-readout", "predictive", "--probe-interval", "1")
    assert all(np.isfinite(values).all() for name, values in metrics.items() if name != "losses/explained_variance")
    assert metrics["charts/episodic_length"]
    for label in ("actor", "critic"):
        # The first fit is the readout the second rollout acts on; an in-sample ridge R^2 is positive when nonzero.
        assert len(metrics[f"rtu/{label}_readout_r2"]) == 2 and min(metrics[f"rtu/{label}_readout_r2"]) > 0
        assert 0 < metrics[f"rtu/{label}_slot_weight_share"][1] < 1 and f"rtu/{label}_z_weight_share" not in metrics
        assert len(metrics[f"probe/{label}_readout_forward_r2"]) == 2
        if history == "rtrl":
            assert metrics[f"grad/{label}_rtu_preclip_norm"][1] > 0
        else:
            assert f"grad/{label}_rtu_preclip_norm" not in metrics


@pytest.mark.parametrize(("overrides", "match"), [
    (dict(memory_readout="predictive"), "mask-velocities"),
    (dict(PREDICTIVE, position_differences=True), "position differences"),
    (dict(PREDICTIVE, history="off"), "history cannot be off"),
    (dict(memory_readout="latent"), "invalid memory readout"),
])
def test_predictive_readout_validation(overrides, match):
    with pytest.raises(ValueError, match=match):
        make_args(**overrides)


def test_readout_stops_refitting_after_its_fit_iterations(monkeypatch, tmp_path):
    metrics = run_main(trial, monkeypatch, tmp_path / "run", "--history", "frozen", "--mask-velocities",
                       "--memory-readout", "predictive", "--readout-fit-iterations", "1")
    # Fitted after the first update only: one R^2 entry, and the second rollout still trains finitely on it.
    assert len(metrics["rtu/actor_readout_r2"]) == 1 and len(metrics["losses/policy_loss"]) == 2
    assert all(np.isfinite(values).all() for name, values in metrics.items() if name != "losses/explained_variance")


def test_fit_iterations_need_a_predictive_readout():
    with pytest.raises(ValueError, match="predictive"):
        make_args(readout_fit_iterations=3)


def test_backward_fit_recovers_a_planted_readout_of_the_change_just_made():
    agent = make_agent(history="frozen", **PREDICTIVE)
    rtu = agent.actor.rtu
    live, zero = links(), torch.zeros(N, UNITS).cuda().double()
    rtu.track(torch.randn(T, N, D).cuda().double(), live, zero, zero)
    z = torch.cat((rtu.z_re, rtu.z_im), dim=-1)
    weight, bias = torch.randn(P, 2 * UNITS).cuda().double(), torch.randn(P).cuda().double()
    steps = z @ weight.T + bias
    positions = [torch.randn(N, P).cuda().double()]
    for t in range(1, T):
        # p_t - p_{t-1} is read from z_t; across a cut link the frame is unrelated.
        positions.append(torch.where(live[t, :, None] > 0, positions[-1] + steps[t], 50.0 * torch.randn(N, P).cuda().double()))
    observations = torch.randn(T, N, D).cuda().double()
    observations[..., :P] = torch.stack(positions)
    observations[..., P:2 * P] = 0.0
    r2 = trial.fit_predictive_readout(rtu, observations, live, P, ridge=0.0, target="backward")
    torch.testing.assert_close(rtu.readout_weight, torch.cat((weight, bias[:, None]), dim=-1), rtol=0, atol=1e-6)
    assert abs(float(r2) - 1.0) < 1e-9
    # The forward reading of the same data is not exact.
    assert float(trial.fit_predictive_readout(rtu, observations, live, P, ridge=0.0)) < 0.99


def test_backward_target_trainer_runs_and_needs_a_predictive_readout(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="target"):
        make_args(readout_target="backward")
    metrics = run_main(trial, monkeypatch, tmp_path / "run", "--history", "frozen", "--mask-velocities",
                       "--memory-readout", "predictive", "--readout-target", "backward")
    assert len(metrics["rtu/actor_readout_r2"]) == 2
    assert all(np.isfinite(values).all() for name, values in metrics.items() if name != "losses/explained_variance")


OBSERVED = dict(PREDICTIVE, readout_observed=True)


def test_observed_backward_fit_recovers_the_exact_difference_across_cut_links():
    """With both frames as features the target is exactly I p_t - I p_{t-1}, whatever z holds."""
    agent = make_agent(history="frozen", **OBSERVED)
    rtu = agent.actor.rtu
    assert rtu.readout_weight.shape == (P, 2 * UNITS + 2 * P + 1)
    live, zero = links(), torch.zeros(N, UNITS).cuda().double()
    assert (live[1:] == 0).any()
    observations = torch.randn(T, N, D).cuda().double()
    positions = [torch.randn(N, P).cuda().double()]
    for t in range(1, T):
        # An arbitrary walk whose cut links jump to unrelated frames.
        positions.append(torch.where(live[t, :, None] > 0, positions[-1] + torch.randn(N, P).cuda().double(),
                                     50.0 * torch.randn(N, P).cuda().double()))
    observations[..., :P] = torch.stack(positions)
    observations[..., P:2 * P] = 0.0
    rtu.track(observations, live, zero, zero)
    r2 = trial.fit_predictive_readout(rtu, observations, live, P, ridge=0.0, target="backward")
    eye = torch.eye(P).cuda().double()
    expected = torch.cat((torch.zeros(P, 2 * UNITS).cuda().double(), eye, -eye, torch.zeros(P, 1).cuda().double()), dim=-1)
    torch.testing.assert_close(rtu.readout_weight, expected, rtol=0, atol=1e-6)
    assert abs(float(r2) - 1.0) < 1e-9
    # Delivered through the stored previous frames, c is the scaled difference on every continuing link.
    rtu.track_previous(observations[..., :P], live)
    c = rtu.readout(rtu.z_re, rtu.z_im, observations[..., :P], rtu.previous_positions)
    step = (observations[1:, :, :P] - observations[:-1, :, :P]) / rtu.readout_scale
    continuing = live[1:, :, None] > 0
    torch.testing.assert_close(c[1:][continuing.expand_as(step)], step[continuing.expand_as(step)], rtol=0, atol=1e-6)


def observed_device_outputs(agent, observations, live, start_re, start_im):
    rtu = agent.actor.rtu
    with torch.no_grad():
        tail = rtu.track(observations, live, start_re, start_im)
        rtu.track_previous(observations[..., :P], live)
        output = agent.actor(observations.flatten(0, 1)).unflatten(0, observations.shape[:2])
        # The same forward with no previous frames: the agreement below must depend on them.
        flat = observations.flatten(0, 1)
        blind = agent.actor._output(agent.actor.hidden(flat, rtu.z_re.flatten(0, 1), rtu.z_im.flatten(0, 1),
                                                       torch.zeros_like(flat[:, :P])))
    return output.cpu().numpy(), blind.unflatten(0, observations.shape[:2]).cpu().numpy(), tail


def test_observed_host_mirror_matches_device_across_resets_a_boundary_and_a_refit():
    agent = trial.Agent(spaces(), make_args(**OBSERVED)).cuda()
    agent.normalize_matrices()
    rtu = agent.actor.rtu
    plant_readout(rtu)  # nonzero from the start, so the first rollout already reads both frames
    host = trial.ResidualHostMirror(agent.actor, N)
    assert host.frames.shape == (N, 2 * P) and np.shares_memory(host.live_column, host.live)
    start = (torch.zeros(N, UNITS).cuda(),) * 2
    previous_ended = torch.zeros(N).cuda()
    for rollout in range(2):
        observations = torch.randn(T, N, D)
        observations[..., P:] = 0.0
        ended = torch.rand(T, N) < 0.08
        ended[-1, 0] = True  # a reset exactly on the rollout boundary
        ended[-1, 1] = False  # and a live one, whose previous frame crosses it
        outputs = []
        for t in range(T):
            outputs.append(host(observations[t].numpy()).copy())
            host.observe_done(ended[t].numpy())
        device_ended = ended.float().cuda()
        live = trial.link_flags(previous_ended, device_ended, True)
        device, blind, start = observed_device_outputs(agent, observations.cuda(), live, *start)
        previous_ended = device_ended[-1]
        np.testing.assert_allclose(np.stack(outputs), device, atol=2e-4, rtol=2e-4)
        np.testing.assert_allclose(host.previous, observations[-1, :, :P].numpy(), rtol=0, atol=0)
        assert np.abs(blind - device).max() > 1e-3
        if rollout:
            # Env 1's first step reads the last frame of the previous rollout; env 0's reads zeros.
            torch.testing.assert_close(rtu.previous_positions[0, 1], first_rollout_tail[1].cuda(), rtol=0, atol=0)
            assert not rtu.previous_positions[0, 0].any()
        first_rollout_tail = observations[-1, :, :P]
        # The next rollout continues host and device state under new parameters and a refit readout.
        with torch.no_grad():
            for parameter in agent.actor.parameters():
                if parameter.requires_grad:
                    parameter.add_(0.01 * torch.randn_like(parameter))
        agent.normalize_matrices()
        trial.fit_predictive_readout(rtu, observations.cuda(), live, P, target="backward")
        host.refresh()


def test_observed_bootstrap_step_takes_the_rollout_readout_path():
    agent = make_agent(**OBSERVED)
    trunk, rtu = agent.critic, agent.critic.rtu
    plant_readout(rtu)
    observations = torch.randn(T, N, D).cuda().double()
    observations[..., P:] = 0.0
    live, zero = links(), torch.zeros(N, UNITS).cuda().double()
    rtu.track(observations, live, zero, zero)
    rtu.track_previous(observations[..., :P], live)
    with torch.no_grad():
        rollout = trunk(observations.flatten(0, 1)).unflatten(0, (T, N))[10]
        stepped = trunk.forward_step(observations[10], rtu.z_re[9], rtu.z_im[9], live[10, :, None],
                                     live[10, :, None] * observations[9, :, :P])
        torch.testing.assert_close(stepped, rollout, rtol=0, atol=1e-11)
        blind = trunk.forward_step(observations[10], rtu.z_re[9], rtu.z_im[9], live[10, :, None],
                                   torch.zeros_like(observations[9, :, :P]))
        assert (blind - rollout).abs().max() > 1e-3


def test_observed_readout_trainer_runs_masked(monkeypatch, tmp_path):
    metrics = run_main(trial, monkeypatch, tmp_path / "run", "--history", "frozen", "--mask-velocities",
                       "--memory-readout", "predictive", "--readout-target", "backward", "--readout-observed",
                       "--probe-interval", "1")
    assert all(np.isfinite(values).all() for name, values in metrics.items() if name != "losses/explained_variance")
    assert metrics["charts/episodic_length"]
    for label in ("actor", "critic"):
        assert len(metrics[f"rtu/{label}_readout_r2"]) == 2
        assert len(metrics[f"probe/{label}_readout_forward_r2"]) == 2


@pytest.mark.parametrize(("overrides", "match"), [
    (dict(readout_observed=True), "predictive"),
    (dict(OBSERVED, memory=False), "no-memory"),
])
def test_observed_readout_validation(overrides, match):
    with pytest.raises(ValueError, match=match):
        make_args(**overrides)


def test_observed_off_keeps_the_v8_readout():
    agent = make_agent(**PREDICTIVE)
    assert not agent.actor.rtu.observed and not hasattr(agent.actor.rtu, "previous_positions")
    assert agent.actor.rtu.readout_weight.shape == (P, 2 * UNITS + 1)


def test_forward_velocity_fills_the_spare_slot_and_clears_at_resets():
    norm, reference = VectorObsNorm(2, (1,)), VectorObsNorm(2, (1,))
    mask = trial.VelocityMask(2, True, forward=norm)
    first = np.array([[1.0, 2.0, 9.0, 9.0, 9.0], [0.0, 0.0, 9.0, 9.0, 9.0]], dtype=np.float32)
    mask(first)
    np.testing.assert_array_equal(first[:, 2:], 0.0)
    transition = np.array([[2.0, 2.0, 9.0, 9.0, 9.0], [1.0, 1.0, 9.0, 9.0, 9.0]], dtype=np.float32)
    following = transition.copy()
    following[1] = [5.0, 5.0, 9.0, 9.0, 9.0]
    velocity = np.array([3.0, -1.0])
    mask.step(following, transition, np.array([False, True]), velocity)
    np.testing.assert_array_equal(transition[:, 4], reference.normalize(velocity[:, None])[:, 0])
    # The finished env's final observation keeps its velocity for the bootstrap; its reset observation took no step.
    assert transition[1, 4] != 0.0
    assert following[0, 4] == transition[0, 4] and following[1, 4] == 0.0
    assert transition[0, 2] > 0 and transition[0, 3] == 0


def test_forward_velocity_slot_is_centered_like_the_observation_it_replaces():
    mask = trial.VelocityMask(2, False, forward=VectorObsNorm(1, (1,)))
    generator = np.random.default_rng(0)
    slots = []
    for speed in generator.normal(8.0, 0.5, 4000):
        observation = np.zeros((1, 5), dtype=np.float32)
        mask.step(observation, observation, np.array([False]), np.array([speed]))
        slots.append(observation[0, 4])
    # A scale alone would leave this near a constant 1, with the signal in its small variation.
    assert abs(np.mean(slots[1000:])) < 0.1 and 0.9 < np.std(slots[1000:]) < 1.1


def test_forward_velocities_read_the_live_column_and_final_infos():
    done = np.array([False, True, False])
    infos = {"x_velocity": np.array([1.5, 0.0, -2.0]), "_x_velocity": ~done,
             "final_info": np.array([None, {"x_velocity": 7.0}, None], dtype=object)}
    np.testing.assert_array_equal(trial.forward_velocities(infos, done), [1.5, 7.0, -2.0])
    # Every env ending together leaves no top-level column at all.
    every = np.array([True, True])
    infos = {"final_info": np.array([{"x_velocity": 1.0}, {"x_velocity": 2.0}], dtype=object)}
    np.testing.assert_array_equal(trial.forward_velocities(infos, every), [1.0, 2.0])


@pytest.mark.parametrize(("infos", "done", "match"), [
    ({}, [False, False], "live environment"),
    ({"x_velocity": np.zeros(2), "_x_velocity": np.array([True, False])}, [False, False], "live environment"),
    ({"x_velocity": np.zeros(2)}, [False, False], "live environment"),
    ({"x_velocity": np.zeros(2), "_x_velocity": np.array([True, False])}, [False, True], "final_info"),
    ({"x_velocity": np.zeros(2), "_x_velocity": np.array([True, False]),
      "final_info": np.array([None, {"episode": {}}], dtype=object)}, [False, True], "no x_velocity"),
    ({"x_velocity": np.zeros(2), "_x_velocity": np.array([True, False]),
      "final_info": np.array([None, None], dtype=object)}, [False, True], "no x_velocity"),
])
def test_forward_velocities_fail_loudly_on_a_missing_signal(infos, done, match):
    with pytest.raises(RuntimeError, match=match):
        trial.forward_velocities(infos, np.array(done))


@pytest.mark.parametrize("backend", ["native", "threaded", "sync"])
@pytest.mark.parametrize("stagger", [None, 300], ids=["all_end_together", "one_ends_alone"])
def test_forward_velocities_match_the_real_envs_rewards_at_every_step(backend, stagger):
    """HalfCheetah's reward is velocity minus 0.1 * |a|^2, an independent reference that ignores the info columns."""
    envs = make_mujoco_vector_env("HalfCheetah-v4", 3, backend=backend, num_threads=2)
    envs.reset(seed=1)
    generator = np.random.default_rng(1)
    crossings = set()
    for step in range(1, 1400):
        if step == stagger:
            envs.envs[1].reset()
        action = generator.uniform(-1.0, 1.0, (3, 6)).astype(np.float32)
        _, reward, terminated, truncated, infos = envs.step(action)
        done = terminated | truncated
        velocity = trial.forward_velocities(infos, done)
        np.testing.assert_allclose(velocity, reward + 0.1 * np.square(action).sum(1), rtol=1e-3, atol=1e-3)
        if done.any():
            assert (velocity[done] != 0.0).all()
            crossings.add("all" if done.all() else "partial")
            assert ("x_velocity" in infos) == (not done.all())
    envs.close()
    assert crossings == ({"all"} if stagger is None else {"partial"})


@pytest.mark.parametrize("flags", [(), ("--staggered-starts", "--total-timesteps", "5072")],
                         ids=["all_end_together", "production_stagger"])
def test_forward_velocity_reference_runs(monkeypatch, tmp_path, flags):
    with pytest.raises(ValueError, match="masked slot"):
        make_args(forward_velocity=True)
    seen = []
    read = trial.forward_velocities

    def recording(infos, done):
        velocity = read(infos, done)
        seen.append((done.copy(), velocity))
        return velocity

    monkeypatch.setattr(trial, "forward_velocities", recording)
    metrics = run_main(trial, monkeypatch, tmp_path / "run", "--history", "off", "--mask-velocities",
                       "--position-differences", "--forward-velocity", *flags)
    assert np.isfinite(metrics["losses/policy_loss"]).all() and metrics["charts/episodic_length"]
    assert any(done.any() for done, _ in seen)
    assert all((velocity[done] != 0.0).all() for done, velocity in seen)
    assert all(f"probe/{source}_forward_r2" in metrics
               for source in ("forward_slot", "position", "two_frames", "history_8", "history_32"))
    assert not any(tag.startswith("rtu/") for tag in metrics)


def test_trainer_acts_on_the_previous_steps_velocity(monkeypatch, tmp_path):
    steps, slots = [], []
    read, call = trial.forward_velocities, trial.ResidualHostMirror.__call__

    def reading(infos, done):
        velocity = read(infos, done)
        steps.append((done.copy(), velocity.copy()))
        return velocity

    def acting(self, observations):
        slots.append(observations[:, 2 * P].copy())
        return call(self, observations)

    monkeypatch.setattr(trial, "forward_velocities", reading)
    monkeypatch.setattr(trial.ResidualHostMirror, "__call__", acting)
    run_main(trial, monkeypatch, tmp_path / "run", "--history", "off", "--mask-velocities", "--position-differences",
             "--forward-velocity", "--no-compile")
    assert len(slots) == len(steps) and any(done.any() for done, _ in steps)
    np.testing.assert_array_equal(slots[0], 0.0)
    reference = VectorObsNorm(2, (1,))
    for t, (done, velocity) in enumerate(steps[:-1]):
        expected = reference.normalize(velocity[:, None])[:, 0]
        expected[done] = 0.0  # The next action comes from a reset observation.
        np.testing.assert_array_equal(slots[t + 1], expected)


def test_velocity_probe_keeps_the_oracle_slot_out_of_the_position_windows():
    agent = make_agent(history="off", mask_velocities=True, forward_velocity=True)
    observations = torch.randn((400, 8, D)).cuda().double()
    velocities = torch.randn((400, 8, D - P)).cuda().double()
    velocities[..., 0] = observations[..., 2 * P]
    live = torch.ones((400, 8)).cuda().double()
    probe = trial.velocity_probe(agent, observations, velocities, P, live, forward_slot=True)
    assert probe["probe/forward_slot_forward_r2"] > 0.99
    for source in ("position", "two_frames", "history_8", "history_32"):
        assert probe[f"probe/{source}_forward_r2"] < 0.1, source
    # The positive control means something only if an empty slot fails it.
    observations[..., 2 * P] = 0.0
    probe = trial.velocity_probe(agent, observations, velocities, P, live, forward_slot=True)
    assert probe["probe/forward_slot_forward_r2"] < 0.05


def test_forward_velocity_needs_a_memoryless_arm_and_valid_heads():
    with pytest.raises(ValueError, match="history must be off"):
        make_args(forward_velocity=True, mask_velocities=True, history="frozen")
    with pytest.raises(ValueError, match="invalid forward velocity heads"):
        make_args(forward_velocity=True, mask_velocities=True, history="off", forward_velocity_heads="neither")
    with pytest.raises(ValueError, match="need --forward-velocity"):
        make_args(mask_velocities=True, forward_velocity_heads="critic")


@pytest.mark.parametrize(("heads", "actor_reads", "critic_reads"), [
    ("both", True, True), ("actor", True, False), ("critic", False, True),
])
def test_forward_velocity_heads_choose_who_reads_the_slot(heads, actor_reads, critic_reads):
    agent = make_agent(history="off", mask_velocities=True, forward_velocity=True, forward_velocity_heads=heads)
    observations = torch.randn((N, D)).cuda().double()
    changed = observations.clone()
    changed[:, 2 * P] += 1.0
    alpha, beta, value = agent.get_policy_and_value(observations)
    other_alpha, other_beta, other_value = agent.get_policy_and_value(changed)
    assert (not torch.equal(alpha, other_alpha) or not torch.equal(beta, other_beta)) == actor_reads
    assert (not torch.equal(value, other_value)) == critic_reads
    assert (not torch.equal(agent.get_value(observations), agent.get_value(changed))) == critic_reads
    # Every other slot still reaches both networks.
    changed = observations.clone()
    changed[:, 0] += 1.0
    assert not torch.equal(agent.get_policy_and_value(changed)[0], alpha)
    assert not torch.equal(agent.get_value(changed), agent.get_value(observations))


@pytest.mark.parametrize(("heads", "acts_on_slot"), [("actor", True), ("critic", False)])
def test_forward_velocity_heads_host_acts_on_the_actors_view(monkeypatch, tmp_path, heads, acts_on_slot):
    slots, stored = [], []
    call, push = trial.ResidualHostMirror.__call__, trial.RolloutTransfer.push

    def recording(self, observations):
        slots.append(observations[:, 2 * P].copy())
        return call(self, observations)

    def storing(self, *args, **fields):
        stored.append(fields["observations"][:, 2 * P].copy())
        return push(self, *args, **fields)

    monkeypatch.setattr(trial.ResidualHostMirror, "__call__", recording)
    monkeypatch.setattr(trial.RolloutTransfer, "push", storing)
    metrics = run_main(trial, monkeypatch, tmp_path / "run", "--history", "off", "--mask-velocities",
                       "--position-differences", "--forward-velocity", "--forward-velocity-heads", heads)
    assert np.isfinite(metrics["losses/policy_loss"]).all()
    assert bool(np.any(slots)) == acts_on_slot
    # Storage keeps the slot whichever head reads it, or the device could not give it to the critic.
    assert np.any(stored)


def test_probe_does_not_perturb_the_forward_velocity_arm(monkeypatch, tmp_path):
    flags = ("--history", "off", "--mask-velocities", "--position-differences", "--forward-velocity", "--no-compile")
    probed = run_main(trial, monkeypatch, tmp_path / "probed", *flags)
    plain = run_main(trial, monkeypatch, tmp_path / "plain", *flags, "--probe-interval", "0")
    assert not any(tag.startswith("probe/") for tag in plain)
    for tag in ("losses/policy_loss", "losses/value_loss", "grad/actor_preclip_norm", "grad/critic_preclip_norm"):
        assert probed[tag] == plain[tag], tag


def test_reused_control_is_this_trainer_without_the_oracle(monkeypatch, tmp_path):
    """The comparison reuses job 16771 (v8), so v10's control path must be v8's bit for bit, and the flag must bite."""
    v8 = pytest.importorskip("cleanrl.ppo_continuous_action_sepclip_rtu_rtrl_v8")
    flags = ("--history", "off", "--mask-velocities", "--position-differences", "--no-compile")
    ours = run_main(trial, monkeypatch, tmp_path / "ours", *flags)
    reference = run_main(v8, monkeypatch, tmp_path / "reference", *flags)
    oracle = run_main(trial, monkeypatch, tmp_path / "oracle", *flags, "--forward-velocity")
    assert not any(tag.startswith("probe/") for tag in ours)
    for tag in ("losses/policy_loss", "losses/value_loss", "losses/approx_kl", "grad/actor_preclip_norm",
                "grad/critic_preclip_norm", "charts/episodic_return"):
        assert ours[tag] == reference[tag], tag
    assert oracle["losses/value_loss"] != ours["losses/value_loss"]


def test_history_window_stacks_lags_and_stops_at_cut_links():
    positions = torch.arange(1.0, 7.0)[:, None, None]
    live = torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0])[:, None]
    window = trial.history_window(positions, live, 3)
    assert window[..., 0, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    # The link into t=3 is cut, so t=3 sees nothing before itself and t=4 reaches back only to t=3.
    assert window[..., 0, 1].tolist() == [0.0, 1.0, 2.0, 0.0, 4.0, 5.0]
    assert window[..., 0, 2].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 4.0]
