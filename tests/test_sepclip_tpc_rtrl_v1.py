"""tPC-RTRL credit contracts; run through mlq, never as bare ML."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl import ppo_continuous_action_sepclip_tpc_rtrl_v1 as trial
from cleanrl.shared.runtime import configure_runtime

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
T, N, D, UNITS, INPUT = 37, 3, 17, 5, 4


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(7)


def build(history="rtrl", **overrides):
    fields = dict(num_steps=T, num_envs=N, rtu_units=UNITS, rtu_input_dim=INPUT, compile=False, history=history,
                  norm_adv=False, clip_vloss=False, clip_coef_upper=0.2, ent_coef=0.01, pc_nudge=1e-7)
    args = trial.validate_args(trial.Args(**(fields | overrides)))
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                             single_action_space=gym.spaces.Box(-1.0, 1.0, (6,)))
    agent = trial.Agent(spaces, args).cuda().double()
    agent.normalize_matrices()
    observations = torch.randn(T * N, D).cuda().double()
    if history != "off":
        with torch.no_grad():
            agent.actor.rtu.gate.fill_(0.4)
            agent.critic.rtu.gate.fill_(0.3)
            start = torch.zeros(N, UNITS).cuda().double()
            live = torch.ones(T, N).cuda().double()
            for trunk in (agent.actor, agent.critic):
                trunk.rtu.track(trunk.hidden(observations).unflatten(0, (T, N)), live, start, start)
    native = torch.rand(T * N, 6).cuda().double().clamp(1e-3, 1 - 1e-3)
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(observations)
        old_logprobs = agent.action_logprob(alpha, beta, native) - 0.05 * torch.randn(T * N).cuda().double()
    batch = (observations, native, old_logprobs, torch.randn(T * N).cuda().double(),
             torch.randn(T * N).cuda().double(), values.flatten())
    return agent, args, batch


def gradient_pair(agent, args, batch):
    parameters = [(name, p) for name, p in agent.named_parameters() if p.requires_grad]
    tensors = [p for _, p in parameters]
    bp = torch.autograd.grad(trial.ppo_loss(agent, *batch, args)[0], tensors, allow_unused=True)
    pc = torch.autograd.grad(trial.pc_loss(agent, *batch, args)[0], tensors, allow_unused=True)
    zero = lambda g, p: torch.zeros_like(p) if g is None else g  # noqa: E731
    return {name: (zero(a, p), zero(b, p)) for (name, p), a, b in zip(parameters, pc, bp)}


@pytest.mark.parametrize("history", ["off", "rtrl", "onestep"])
def test_small_nudge_recovers_every_reverse_pass_gradient(history):
    """Proposition 1's limit: all parameters, direction and scale, at the graph's depth of iterations."""
    agent, args, batch = build(history)
    for name, (pc, bp) in gradient_pair(agent, args, batch).items():
        if bp.norm() == 0:
            assert pc.norm() < 1e-6, name
            continue
        assert F.cosine_similarity(pc.flatten(), bp.flatten(), dim=0) > 0.999, name
        assert 0.99 < pc.norm() / bp.norm() < 1.01, name


@pytest.mark.parametrize("history", ["off", "rtrl", "onestep"])
def test_fixed_prediction_is_exact_at_any_nudge(history):
    """Proposition 1 itself: fixed predictions and converged inference, with no small-nudge help."""
    agent, args, batch = build(history, pc_fixed_prediction=True, pc_nudge=1.0, pc_iterations=8)
    for name, (pc, bp) in gradient_pair(agent, args, batch).items():
        torch.testing.assert_close(pc, bp, rtol=1e-7, atol=1e-10, msg=name)
    # Later epochs of a rollout: parameters have left the anchor, as they have after the first Adam step.
    with torch.no_grad():
        for parameter in agent.parameters():
            if parameter.requires_grad:
                parameter.add_(1e-3 * torch.randn_like(parameter))
    for name, (pc, bp) in gradient_pair(agent, args, batch).items():
        torch.testing.assert_close(pc, bp, rtol=1e-7, atol=1e-10, msg=f"displaced {name}")


def test_too_few_iterations_starve_the_recurrent_unit():
    agent, args, batch = build(pc_iterations=1)
    pairs = gradient_pair(agent, args, batch)
    for name in ("actor.rtu.nu_log", "actor.rtu.inject.0.weight", "actor.first.0.gate.weight"):
        assert pairs[name][0].abs().max() == 0, name
    assert pairs["actor.second.0.up.weight"][0].abs().max() > 0
    assert pairs["actor.rtu.readout.0.up.weight"][0].abs().max() > 0


def test_large_nudge_leaves_the_bp_limit_but_output_layer_stays_exact():
    """The head reads the true loss at feedforward values whatever the nudge; the rest moves."""
    agent, args, batch = build(pc_nudge=1.0)
    pairs = gradient_pair(agent, args, batch)
    for name in ("actor.head.0.weight", "critic.head.0.weight", "actor.readout_gain"):
        torch.testing.assert_close(*pairs[name], rtol=1e-9, atol=1e-12)
    cosine = F.cosine_similarity(pairs["actor.first.0.gate.weight"][0].flatten(),
                                 pairs["actor.first.0.gate.weight"][1].flatten(), dim=0)
    assert cosine < 0.999


def test_metrics_match_ppo_loss_with_clipped_terms():
    agent, args, batch = build()
    _, reference = trial.ppo_loss(agent, *batch, args)
    _, ours = trial.pc_loss(agent, *batch, args)
    torch.testing.assert_close(ours, reference, rtol=1e-9, atol=1e-12)


def test_cuda_graph_replays_track_fresh_inputs_and_parameters():
    """The training step's capture must see new data and new parameters on every replay."""
    agent, args, batch = build()
    agent = agent.float()
    # Rebuild in float32 as the trainer runs it, with the same static-input arrangement.
    agent.actor.rtu.gate.data.fill_(0.4)
    inputs = tuple(tensor.float().clone() for tensor in batch)
    trainable = tuple(p for p in agent.parameters() if p.requires_grad)
    for parameter in trainable:
        parameter.grad = torch.zeros_like(parameter)

    def step():
        for parameter in trainable:
            parameter.grad.zero_()
        trial.pc_loss(agent, *inputs, args)[0].backward()

    for _ in range(3):
        step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    with torch.no_grad():
        inputs[3].copy_(torch.randn_like(inputs[3]))
        agent.actor.head[0].weight.mul_(1.25)
    graph.replay()
    torch.cuda.synchronize()
    replayed = [p.grad.clone() for p in trainable]
    step()
    for ours, theirs in zip(replayed, (p.grad for p in trainable)):
        torch.testing.assert_close(ours, theirs, rtol=1e-4, atol=1e-5)


def scalars(path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    run = next(path.glob("runs/*"))
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    return {tag: [item.value for item in events.Scalars(tag)] for tag in events.Tags()["scalars"]}


@pytest.mark.parametrize("flags", [("--history", "off"), ("--history", "rtrl"), ("--history", "onestep"),
                                   ("--history", "rtrl", "--recurrent-heads", "critic"),
                                   ("--history", "rtrl", "--mask-velocities")])
def test_trainer_runs_compiled_through_truncation(monkeypatch, tmp_path, flags):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["trainer", "--num-envs", "2", "--num-steps", "768", "--total-timesteps", "3072",
                                     "--update-epochs", "2", "--no-staggered-starts", "--no-norm-adv",
                                     "--no-clip-vloss", "--clip-coef-upper", "0.2", "--pc-audit-interval", "1",
                                     "--credit", "pc", "--pc-nudge", "1e-3", *flags])
    trial.main()
    metrics = scalars(tmp_path)
    assert len(metrics["losses/policy_loss"]) == 2
    assert all(np.isfinite(values).all() for name, values in metrics.items() if name != "losses/explained_variance")
    assert all(value > 0.9 for value in metrics["pc/cos_bp_critic"])
