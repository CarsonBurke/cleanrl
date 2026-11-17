"""Scheduled tPC contracts on the RG-LRU trunk; run through mlq, never as bare ML."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl import ppo_continuous_action_sepclip_rglru_tpc_v2 as trial
from cleanrl.shared.runtime import configure_runtime

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
T, N, D, UNITS = 37, 3, 17, 5
TEMPORAL = {"Lambda", "b_a", "b_z", "b_in", "W_a", "W_z", "W_in"}


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(7)


def build(history="rtrl", dtype=torch.float64, **overrides):
    fields = dict(num_steps=T, num_envs=N, cell_units=UNITS, compile=False, history=history, norm_adv=False,
                  clip_vloss=False, clip_coef_upper=0.2, ent_coef=0.01, pc_nudge=1.0)
    args = trial.validate_args(trial.Args(**(fields | overrides)))
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                             single_action_space=gym.spaces.Box(-1.0, 1.0, (6,)))
    agent = trial.Agent(spaces, args).cuda().to(dtype=dtype)
    agent.normalize_matrices()
    observations = torch.randn(T * N, D).cuda().to(dtype=dtype)
    if history != "off":
        with torch.no_grad():
            agent.actor.cell.gate.fill_(0.4)
            agent.critic.cell.gate.fill_(0.3)
            start = torch.zeros(N, UNITS).cuda().to(dtype=dtype)
            live = torch.ones(T, N).cuda().to(dtype=dtype)
            live[11, 1] = 0.0
            for trunk in (agent.actor, agent.critic):
                trunk.cell.track(observations.unflatten(0, (T, N)), live, start)
    native = torch.rand(T * N, 6).cuda().to(dtype=dtype).clamp(1e-3, 1 - 1e-3)
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(observations)
        old_logprobs = agent.action_logprob(alpha, beta, native) - 0.05 * torch.randn_like(native[:, 0])
    batch = (observations, native, old_logprobs, torch.randn_like(values.flatten()),
             torch.randn_like(values.flatten()), values.flatten())
    return agent, args, batch


def gradient_pair(agent, args, batch):
    parameters = [(name, p) for name, p in agent.named_parameters() if p.requires_grad]
    tensors = [p for _, p in parameters]
    bp = torch.autograd.grad(trial.ppo_loss(agent, *batch, args)[0], tensors, allow_unused=True)
    for parameter in tensors:
        parameter.grad = torch.zeros_like(parameter)
    trial.pc_gradients_into(agent, *batch, args)
    return {name: (p.grad.clone(), torch.zeros_like(p) if g is None else g) for (name, p), g in zip(parameters, bp)}


@pytest.mark.parametrize("nudge", [1e-3, 1.0, 30.0])
@pytest.mark.parametrize("history", ["off", "rtrl", "onestep"])
def test_frozen_energy_is_exact_at_any_nudge(history, nudge):
    agent, args, batch = build(history, pc_frozen_energy=True, pc_nudge=nudge)
    for name, (pc, bp) in gradient_pair(agent, args, batch).items():
        torch.testing.assert_close(pc, bp, rtol=1e-9, atol=1e-12, msg=name)


@pytest.mark.parametrize("history", ["off", "rtrl", "onestep"])
def test_small_nudge_recovers_every_parameter(history):
    """Whole-parameter norm: h's direct force moves with the nudge, so its error must shrink linearly with it."""
    def gaps(nudge):
        agent, args, batch = build(history, pc_nudge=nudge)
        return {name: (torch.linalg.vector_norm(pc - bp) / torch.linalg.vector_norm(bp).clamp_min(1e-300)).item()
                for name, (pc, bp) in gradient_pair(agent, args, batch).items()}

    coarse, fine = gaps(1e-3), gaps(1e-5)
    print({name: (coarse[name], fine[name]) for name in fine if ".first." in name})
    for name, gap in fine.items():
        assert gap < 1e-2, (name, gap, coarse[name])
        if ".first." in name and history != "off" and coarse[name] > 1e-6:
            assert gap < coarse[name] / 10, (name, gap, coarse[name])


def test_finite_nudge_changes_only_the_first_stage():
    """No moved-parent term: the only finite-nudge effect is h's direct force at moved b and r."""
    agent, args, batch = build()
    changed = set()
    for name, (pc, bp) in gradient_pair(agent, args, batch).items():
        if name.split(".")[1] == "first":
            changed.add(name)
            continue
        torch.testing.assert_close(pc, bp, rtol=1e-9, atol=1e-12, msg=name)
    pairs = gradient_pair(agent, args, batch)
    assert any((pairs[name][0] - pairs[name][1]).abs().max() > 1e-9 for name in changed)


def test_every_parameter_has_declared_credit():
    """Temporal credit covers exactly the traced cell parameters, and no trainable parameter goes unreached."""
    agent, args, batch = build()
    for trunk in (agent.actor, agent.critic):
        credited = {id(p) for p in trunk.cell.recurrent_credit_parameters()}
        names = {name for name, p in trunk.cell.named_parameters() if id(p) in credited}
        assert names == TEMPORAL
    for name, (pc, _) in gradient_pair(agent, args, batch).items():
        assert pc.abs().max() > 0, name


def test_temporal_credit_uses_history():
    """rtrl and onestep differ on the cell's parameters, and only there or downstream of them."""
    agent, args, batch = build("rtrl", pc_frozen_energy=True)
    rtrl = gradient_pair(agent, args, batch)
    torch.manual_seed(7)
    agent, args, batch = build("onestep", pc_frozen_energy=True)
    onestep = gradient_pair(agent, args, batch)
    assert not torch.allclose(rtrl["actor.cell.Lambda"][0], onestep["actor.cell.Lambda"][0])


def test_metrics_match_ppo_loss():
    agent, args, batch = build()
    _, reference = trial.ppo_loss(agent, *batch, args)
    for parameter in agent.parameters():
        parameter.grad = torch.zeros_like(parameter)
    ours, *_ = trial.pc_gradients_into(agent, *batch, args)
    torch.testing.assert_close(ours, reference, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("frozen", [False, True])
def test_cuda_graph_replays_track_fresh_rollouts_and_steps(frozen):
    agent, args, batch = build(dtype=torch.float32, pc_frozen_energy=frozen)
    inputs = tuple(tensor.clone() for tensor in batch)
    trainable = tuple(p for p in agent.parameters() if p.requires_grad)
    for parameter in trainable:
        parameter.grad = torch.zeros_like(parameter)

    def step():
        for parameter in trainable:
            parameter.grad.zero_()
        trial.pc_gradients_into(agent, *inputs, args)

    for _ in range(3):
        step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    with torch.no_grad():
        inputs[3].copy_(torch.randn_like(inputs[3]))
        agent.actor.head[0].weight.mul_(1.25)
        agent.actor.cell.W_in.add_(1e-3)
    graph.replay()
    torch.cuda.synchronize()
    replayed = [p.grad.clone() for p in trainable]
    step()
    for ours, theirs in zip(replayed, (p.grad for p in trainable)):
        torch.testing.assert_close(ours, theirs, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("flags", [("--credit", "pc", "--parity-shadow"), ("--credit", "bp")])
def test_trainer_runs_compiled_through_truncation(monkeypatch, tmp_path, flags):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["trainer", "--num-envs", "2", "--num-steps", "768", "--total-timesteps", "3072",
                                     "--update-epochs", "2", "--no-staggered-starts", "--pc-audit-interval", "1",
                                     "--history", "rtrl", *flags])
    trial.main()
