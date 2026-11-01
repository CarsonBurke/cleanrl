"""RTU-RTRL derivative and rollout contracts; run through mlq, never as bare ML."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl import ppo_continuous_action_sepclip_rtu_rtrl_v2 as trial
from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control
from cleanrl.shared.runtime import configure_runtime

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
T, N, D, UNITS, INPUT = 37, 3, 17, 5, 4


@pytest.fixture(autouse=True)
def runtime():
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


def rtrl_gradients(rtu, hidden, weights_re, weights_im):
    params = (rtu.nu_log, rtu.omega_log, rtu.inject[0].weight)
    re, im = rtu.rollout_state(hidden.flatten(0, 1))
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
    hidden = torch.nn.functional.normalize(torch.randn(2 * T, N, 64).cuda().double(), dim=-1)
    live = links(2 * T)
    live[T, 0] = 0.0  # a reset exactly on the rollout boundary must clear the carried traces
    live[T, 1] = 1.0  # and a live boundary must carry them
    x = rtu.encode(hidden).detach()
    weights_re, weights_im = torch.randn(2 * T, N, UNITS).cuda().double(), torch.randn(2 * T, N, UNITS).cuda().double()
    zero = torch.zeros(N, UNITS).cuda().double()
    tail = rtu.track(hidden[:T], live[:T], zero, zero)
    tail = rtu.track(hidden[T:], live[T:], *tail)
    # The second rollout's credit must reach through the boundary into the first rollout.
    reference, (z_re, z_im) = bptt_gradients(rtu, x, live, zero, zero, weights_re * (torch.arange(2 * T).cuda() >= T)[:, None, None],
                                             weights_im * (torch.arange(2 * T).cuda() >= T)[:, None, None])
    assert torch.allclose(rtu.z_re, z_re[T:], atol=1e-10) and torch.allclose(rtu.z_im, z_im[T:], atol=1e-10)
    for ours, theirs in zip(rtrl_gradients(rtu, hidden[T:], weights_re[T:], weights_im[T:]), reference):
        assert torch.allclose(ours, theirs, rtol=1e-8, atol=1e-8)


def test_onestep_credit_differs_and_is_truncated():
    exact, onestep = make_agent(), make_agent(history="onestep")
    onestep.load_state_dict(exact.state_dict())
    hidden = torch.nn.functional.normalize(torch.randn(T, N, 64).cuda().double(), dim=-1)
    live, zero = torch.ones(T, N).cuda().double(), torch.zeros(N, UNITS).cuda().double()
    weights = torch.randn(T, N, UNITS).cuda().double()
    exact.actor.rtu.track(hidden, live, zero, zero)
    onestep.actor.rtu.track(hidden, live, zero, zero)
    # z itself stays exact; only the credit path is truncated.
    assert torch.equal(exact.actor.rtu.z_re, onestep.actor.rtu.z_re)
    first = rtrl_gradients(exact.actor.rtu, hidden, weights, weights)[2]
    second = rtrl_gradients(onestep.actor.rtu, hidden, weights, weights)[2]
    assert (first - second).norm() > 0.1 * first.norm()


@pytest.mark.parametrize("state", ["linearized", "refreshed"])
def test_epoch_state_tracks_parameter_moves(state):
    agent = make_agent(epoch_state=state)
    rtu = agent.actor.rtu
    hidden = torch.nn.functional.normalize(torch.randn(T, N, 64).cuda().double(), dim=-1)
    live, zero = links(), torch.zeros(N, UNITS).cuda().double()
    rtu.track(hidden, live, zero, zero)
    exact_error = []
    for scale in (1e-3, 1e-4):
        anchor = [p.detach().clone() for p in (rtu.nu_log, rtu.omega_log, rtu.inject[0].weight)]
        with torch.no_grad():
            for p in (rtu.nu_log, rtu.omega_log, rtu.inject[0].weight):
                p.add_(scale * torch.randn_like(p))
            re, im = rtu.rollout_state(hidden.flatten(0, 1))
            exact = unrolled(rtu, rtu.encode(hidden), live, zero, zero)
            exact_error.append(float((re.view_as(exact[0]) - exact[0]).norm() + (im.view_as(exact[1]) - exact[1]).norm()))
            for p, value in zip((rtu.nu_log, rtu.omega_log, rtu.inject[0].weight), anchor):
                p.copy_(value)
    if state == "refreshed":
        assert max(exact_error) < 1e-10
    else:
        # Second-order residual: a tenfold smaller move leaves about a hundredfold smaller error.
        assert exact_error[1] < exact_error[0] / 30.0


def test_zero_gate_policy_and_gradients_equal_control():
    torch.manual_seed(11)
    base = control.Agent(spaces()).cuda().double()
    torch.manual_seed(11)
    ours = trial.Agent(spaces(), make_args()).cuda().double()
    base.normalize_matrices()
    ours.normalize_matrices()
    observations = torch.randn(T * N, D).cuda().double()
    zero = torch.zeros(N, UNITS).cuda().double()
    ours.actor.rtu.track(ours.actor.hidden(observations).unflatten(0, (T, N)), torch.ones(T, N).cuda().double(), zero, zero)
    assert torch.equal(base.actor(observations), ours.actor(observations))
    base.actor(observations).sum().backward()
    ours.actor(observations).sum().backward()
    for ours_p, base_p in zip(ours.actor.trunk_parameters(), base.actor.parameters()):
        assert torch.equal(ours_p.grad, base_p.grad)
    assert ours.actor.rtu.gate.grad.abs() > 0
    assert ours.actor.rtu.inject[0].weight.grad is None or ours.actor.rtu.inject[0].weight.grad.norm() == 0


def test_host_mirror_matches_device_across_resets():
    agent = trial.Agent(spaces(), make_args()).cuda()
    agent.normalize_matrices()
    with torch.no_grad():
        agent.actor.rtu.gate.fill_(0.7)
    host = trial.ResidualHostMirror(agent.actor, N)
    observations = torch.randn(T, N, D)
    ended = torch.rand(T, N) < 0.08
    outputs = []
    for t in range(T):
        outputs.append(host(observations[t].numpy().copy()).copy())
        host.observe_done(ended[t].numpy())
    live = 1.0 - torch.cat((torch.zeros(1, N), ended[:-1].float())).cuda()
    zero = torch.zeros(N, UNITS).cuda()
    flat = observations.cuda().flatten(0, 1)
    with torch.no_grad():
        agent.actor.rtu.track(agent.actor.hidden(flat).unflatten(0, (T, N)), live, zero, zero)
        device = agent.actor(flat).cpu().numpy().reshape(T, N, -1)
    np.testing.assert_allclose(np.stack(outputs), device, atol=2e-4, rtol=2e-4)


def test_bootstrap_step_continues_stored_state():
    """A truncated transition's final observation continues z; a live tail link cuts at resets."""
    agent = make_agent()
    rtu = agent.critic.rtu
    observations = torch.randn(T, N, D).cuda().double()
    zero = torch.zeros(N, UNITS).cuda().double()
    live = torch.ones(T, N).cuda().double()
    hidden = agent.critic.hidden(observations.flatten(0, 1)).unflatten(0, (T, N))
    rtu.track(hidden, live, zero, zero)
    with torch.no_grad():
        continued = rtu.advance(hidden[10], rtu.z_re[9], rtu.z_im[9], torch.ones(N, 1).cuda().double())
        assert torch.allclose(continued[0], rtu.z_re[10]) and torch.allclose(continued[1], rtu.z_im[10])
        cut = rtu.advance(hidden[10], rtu.z_re[9], rtu.z_im[9], torch.zeros(N, 1).cuda().double())
        fresh = rtu.advance(hidden[10], zero, zero, torch.ones(N, 1).cuda().double())
        assert torch.equal(cut[0], fresh[0])


@pytest.mark.parametrize("state", ["linearized", "refreshed"])
def test_compiled_replays_see_retracked_traces(state):
    args = make_args(compile=True, epoch_state=state)
    args.norm_adv, args.clip_vloss = False, False
    agent = trial.Agent(spaces(), args).cuda()
    agent.normalize_matrices()
    with torch.no_grad():
        agent.actor.rtu.gate.fill_(0.5)
        agent.critic.rtu.gate.fill_(0.5)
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
                trunk.rtu.track(trunk.hidden(observations).unflatten(0, (T, N)), links().float(), start, start)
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


@pytest.mark.parametrize("flags", [("--history", "rtrl"), ("--history", "rtrl", "--epoch-state", "refreshed"),
                                   ("--history", "onestep"), ("--topology", "insert"),
                                   ("--mask-velocities",)])
def test_trainer_runs_through_truncation_and_boundaries(monkeypatch, tmp_path, flags):
    metrics = run_main(trial, monkeypatch, tmp_path / "run", *flags)
    assert len(metrics["losses/policy_loss"]) == 2
    assert all(np.isfinite(values).all() for name, values in metrics.items() if name != "losses/explained_variance")
    assert metrics["rtu/actor_state_norm"][0] > 0
    assert metrics["grad/actor_rtu_preclip_norm"][1] > 0


def test_link_flags_cut_at_episode_ends_or_everywhere_without_memory():
    ended = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    previous = torch.tensor([1.0, 0.0])
    expected = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert torch.equal(trial.link_flags(previous, ended, True), expected)
    assert torch.equal(trial.link_flags(previous, ended, False), torch.zeros_like(expected))


def test_no_memory_state_is_a_function_of_the_current_input():
    agent = make_agent()
    rtu = agent.critic.rtu
    x = torch.randn((T, N, 64)).cuda().double()
    start = torch.randn((N, UNITS)).cuda().double()
    rtu.track(x, torch.zeros((T, N)).cuda().double(), start, start)
    a, b, gamma, *_ = trial.polar(rtu.nu_log, rtu.omega_log)
    input_re, _ = rtu.split(rtu.inject(rtu.encode(x)))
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


def test_critic_heads_keep_the_actor_markov():
    agent = make_agent(recurrent_heads="critic")
    assert agent.actor.rtu is None and agent.critic.rtu is not None


@pytest.mark.parametrize("flags", [
    ("--history", "rtrl", "--recurrent-heads", "critic"),
    ("--history", "rtrl", "--recurrent-heads", "actor"),
    ("--history", "rtrl", "--mask-velocities", "--probe-interval", "1"),
    ("--history", "off", "--mask-velocities", "--position-differences"),
    ("--history", "rtrl", "--no-memory"),
])
def test_v2_arms_run_through_boundaries(monkeypatch, tmp_path, flags):
    run_main(trial, monkeypatch, tmp_path / "run", *flags)
