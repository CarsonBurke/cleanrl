"""RG-LRU exact-RTRL and tPC contracts; run through mlq, never as bare ML."""
from dataclasses import replace
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl import ppo_continuous_action_sepclip_rglru_tpc_v1 as trial
from cleanrl.shared.runtime import configure_runtime

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
T, N, D, UNITS = 37, 3, 17, 5
RECURRENT = ("Lambda", "b_a", "b_z", "b_in", "W_a", "W_z", "W_in")


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(7)


def build(history="rtrl", **overrides):
    fields = dict(num_steps=T, num_envs=N, cell_units=UNITS, compile=False, history=history, norm_adv=False,
                  clip_vloss=False, clip_coef_upper=0.2, ent_coef=0.01, pc_nudge=1e-7, pc_iterations=3, pc_momentum=0.0)
    args = trial.validate_args(trial.Args(**(fields | overrides)))
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                             single_action_space=gym.spaces.Box(-1.0, 1.0, (6,)))
    agent = trial.Agent(spaces, args).cuda().double()
    agent.normalize_matrices()
    observations = torch.randn(T * N, D).cuda().double()
    if history != "off":
        with torch.no_grad():
            agent.actor.cell.gate.fill_(0.4)
            agent.critic.cell.gate.fill_(0.3)
            start = torch.zeros(N, UNITS).cuda().double()
            live = torch.ones(T, N).cuda().double()
            for trunk in (agent.actor, agent.critic):
                trunk.cell.track(observations.unflatten(0, (T, N)), live, start)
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


def cell_fixture():
    cell = trial.RGLRU(D, UNITS, 64, T, N, history="rtrl", c=1.0).cuda().double()
    u = torch.randn(T, N, D).cuda().double()
    live = torch.ones(T, N).cuda().double()
    live[11, 1] = 0.0
    start = torch.randn(N, UNITS).cuda().double()
    return cell, u, live, start


@pytest.mark.parametrize("name", RECURRENT)
def test_traces_match_finite_differences_through_time(name):
    """Eq. 27 against the state itself, including the input projection and across a reset."""
    cell, u, live, start = cell_fixture()
    cell.track(u, live, start)
    parameter = getattr(cell, name)
    trace = getattr(cell, f"trace_{name}")
    for index in ((0,), (3,)) if parameter.dim() == 1 else ((0, 0), (3, 9)):
        original = parameter.data[index].item()
        parameter.data[index] = original + 1e-6
        above = cell.scan_state(u, live, start)[0]
        parameter.data[index] = original - 1e-6
        below = cell.scan_state(u, live, start)[0]
        parameter.data[index] = original
        numeric = (above - below) / 2e-6
        unit = index[0]
        stored = trace[..., unit, index[1]] if parameter.dim() == 2 else trace[..., unit]
        torch.testing.assert_close(stored, numeric[..., unit], rtol=1e-5, atol=1e-7)


def test_state_depends_on_start_state_through_the_decay_product():
    cell, u, live, start = cell_fixture()
    z = cell.scan_state(u, live, start)[0]
    moved = cell.scan_state(u, live, start + 1.0)[0]
    a = cell.terms(u)[2]
    torch.testing.assert_close(moved[10, 0] - z[10, 0], a[:11, 0].prod(0), rtol=1e-9, atol=1e-12)
    # Env 1's link into t=11 is cut, so the start state no longer reaches it.
    torch.testing.assert_close(moved[11, 1], z[11, 1], rtol=1e-12, atol=1e-12)


def test_chunks_carry_state_and_influence_exactly():
    cell, u, live, start = cell_fixture()
    whole = trial.RGLRU(D, UNITS, 64, T, N, history="rtrl", c=1.0).cuda().double()
    whole.load_state_dict(cell.state_dict())
    whole.track(u, live, start)
    first = trial.RGLRU(D, UNITS, 64, 20, N, history="rtrl", c=1.0).cuda().double()
    second = trial.RGLRU(D, UNITS, 64, T - 20, N, history="rtrl", c=1.0).cuda().double()
    for chunk in (first, second):
        chunk.load_state_dict({k: v for k, v in cell.state_dict().items()
                               if not k.startswith(("z", "trace_"))}, strict=False)
    state = first.track(u[:20], live[:20], start)
    for name in RECURRENT:
        getattr(second, f"carry_{name}").data.copy_(getattr(first, f"carry_{name}"))
    second.track(u[20:], live[20:], state)
    torch.testing.assert_close(second.z, whole.z[20:], rtol=1e-10, atol=1e-12)
    for name in RECURRENT:
        torch.testing.assert_close(getattr(second, f"trace_{name}"), getattr(whole, f"trace_{name}")[20:],
                                   rtol=1e-10, atol=1e-12)


def test_reset_clears_state_and_influence():
    cell, u, live, start = cell_fixture()
    cell.track(u, live, start)
    other = start + 1.0
    fresh = trial.RGLRU(D, UNITS, 64, T, N, history="rtrl", c=1.0).cuda().double()
    fresh.load_state_dict(cell.state_dict())
    fresh.carry_Lambda.data.fill_(3.0)
    fresh.track(u, live, other)
    torch.testing.assert_close(fresh.z[11:, 1], cell.z[11:, 1], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(fresh.trace_Lambda[11:, 1], cell.trace_Lambda[11:, 1], rtol=1e-12, atol=1e-14)


def test_parameter_refresh_reanchors_with_a_zero_phantom():
    cell, u, live, start = cell_fixture()
    cell.track(u, live, start)
    with torch.no_grad():
        for name in RECURRENT:
            getattr(cell, name).add_(1e-3 * torch.randn_like(getattr(cell, name)))
    assert (cell.rollout_state() - cell.z.flatten(0, 1)).abs().max() > 0
    cell.track(u, live, start)
    torch.testing.assert_close(cell.rollout_state(), cell.z.flatten(0, 1), rtol=0, atol=0)
    torch.testing.assert_close(cell.z, cell.scan_state(u, live, start)[0], rtol=0, atol=0)


def test_host_mirror_reproduces_the_scanned_state_and_policy():
    args = trial.validate_args(trial.Args(num_steps=T, num_envs=N, cell_units=UNITS, compile=False))
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                             single_action_space=gym.spaces.Box(-1.0, 1.0, (6,)))
    agent = trial.Agent(spaces, args).cuda()
    agent.normalize_matrices()
    agent.actor.cell.gate.data.fill_(0.4)
    host = trial.ResidualHostMirror(agent.actor, N)
    u = torch.randn(T, N, D)
    live = torch.ones(T, N)
    live[11, 1] = 0.0
    outputs = []
    for t in range(T):
        host.observe_done((1.0 - live[t]).numpy().astype(bool))
        outputs.append(torch.as_tensor(host(u[t].numpy()).copy()))
    start = torch.zeros(N, UNITS).cuda()
    with torch.no_grad():
        agent.actor.cell.track(u.cuda(), live.cuda(), start)
        expected = agent.actor(u.flatten(0, 1).cuda()).cpu()
    torch.testing.assert_close(torch.stack(outputs).flatten(0, 1), expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("iterations", [2, 8])
@pytest.mark.parametrize("history", ["off", "rtrl", "onestep"])
def test_fixed_prediction_is_exact_at_any_nudge(history, iterations):
    """Proposition 1 itself, every layer, sign and scale, at the anchor and away from it."""
    agent, args, batch = build(history, pc_fixed_prediction=True, pc_nudge=1.0, pc_iterations=iterations)
    for name, (pc, bp) in gradient_pair(agent, args, batch).items():
        torch.testing.assert_close(pc, bp, rtol=1e-7, atol=1e-10, msg=name)
    with torch.no_grad():
        for parameter in agent.parameters():
            if parameter.requires_grad:
                parameter.add_(1e-3 * torch.randn_like(parameter))
    for name, (pc, bp) in gradient_pair(agent, args, batch).items():
        torch.testing.assert_close(pc, bp, rtol=1e-7, atol=1e-10, msg=f"displaced {name}")


def exact_block(name):
    """Blocks whose parents do not move before they do at K=2, so the small-nudge limit is BP."""
    return ".cell." in name or ".head." in name or "readout_gain" in name


@pytest.mark.parametrize("history", ["rtrl", "onestep"])
def test_small_nudge_at_two_steps_is_bp_on_blocks_with_still_parents(history):
    agent, args, batch = build(history, pc_iterations=2)
    for name, (pc, bp) in gradient_pair(agent, args, batch).items():
        if exact_block(name) and bp.norm() > 0:
            assert F.cosine_similarity(pc.flatten(), bp.flatten(), dim=0) > 0.999, name
            assert 0.99 < pc.norm() / bp.norm() < 1.01, name


def test_finite_inference_adds_the_moved_parent_term_to_the_branch():
    """h moves on step one, so at the M-step b's error holds dE/db + J dE/dh: not BP, whatever the nudge."""
    agent, args, batch = build("off", pc_iterations=2)
    observations, _, _, _, returns, old_values = batch
    trunk = agent.critic
    with torch.no_grad():
        h0 = trunk.hidden(observations)
        b0 = trunk.branch(h0)
    h, b = h0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
    d_h, d_b = torch.autograd.grad(trial.value_energy(trunk.combine(h, b), returns, old_values, args)[0].sum(), (h, b))
    with torch.no_grad():
        tangent = (trunk.branch(h0 + 1e-4 * d_h) - trunk.branch(h0 - 1e-4 * d_h)) / 2e-4
    names = [name for name, _ in agent.named_parameters() if name.startswith("critic.second")]
    tensors = [dict(agent.named_parameters())[name] for name in names]
    expected = torch.autograd.grad((trunk.branch(h0) * (d_b + tangent)).sum(-1).mean(), tensors)
    pairs = gradient_pair(agent, args, batch)
    for name, grad in zip(names, expected):
        assert F.cosine_similarity(pairs[name][0].flatten(), grad.flatten(), dim=0) > 0.999, name
        assert 0.99 < pairs[name][0].norm() / grad.norm() < 1.01, name


def test_paper_momentum_at_two_steps_scales_blocks_unevenly():
    """K=2, beta=0.9 moves a directly nudged node 1.9 times its error; the relayed cell keeps scale 1."""
    agent, args, batch = build(pc_iterations=2, pc_momentum=0.9)
    pairs = gradient_pair(agent, args, batch)
    ratio = lambda name: pairs[name][0].norm() / pairs[name][1].norm()  # noqa: E731
    assert abs(ratio("actor.cell.readout.0.up.weight") - 1.9) < 0.02
    assert abs(ratio("actor.cell.W_in") - 1.0) < 0.02


def test_e_step_reevaluates_and_m_step_anchors_without_differentiating_inference():
    """Appendix B, written out by hand: moved-latent predictions in inference, then detached errors at feedforward."""
    agent, args, batch = build(pc_iterations=2, pc_momentum=0.9, pc_nudge=0.5)
    observations, _, _, _, returns, old_values = batch
    trunk = agent.critic
    cell = trunk.cell

    def energy(output):
        return trial.value_energy(output, returns, old_values, args)[0].sum()

    with torch.no_grad():
        h0 = trunk.hidden(observations)
        b0, z0 = trunk.branch(h0), cell.rollout_state()
        r0 = cell.read(z0)
    latents, velocity = [h0, b0, z0, r0], [0.0, 0.0, 0.0, 0.0]
    for _ in range(2):
        latents = [latent.detach().requires_grad_(True) for latent in latents]
        h, b, z, r = latents
        free = (0.5 * (h - h0).square().sum() + 0.5 * (b - trunk.branch(h)).square().sum()
                + 0.5 * (z - z0).square().sum() + 0.5 * (r - cell.read(z)).square().sum()
                + 0.5 * energy(trunk.combine(h, b, r)))
        grads = torch.autograd.grad(free, latents)
        velocity = [0.9 * v + g for v, g in zip(velocity, grads)]
        latents = [(latent - v).detach() for latent, v in zip(latents, velocity)]
    expected = {
        "first": 0.5 * (latents[0] - trunk.hidden(observations)).square().sum(-1).mean() / 0.5,
        "second": 0.5 * (latents[1] - trunk.branch(h0)).square().sum(-1).mean() / 0.5,
        "cell.W_in": 0.5 * (latents[2] - cell.rollout_state()).square().sum(-1).mean() / 0.5,
        "cell.readout": 0.5 * (latents[3] - cell.read(z0)).square().sum(-1).mean() / 0.5,
    }
    pairs = gradient_pair(agent, args, batch)
    for prefix, loss in expected.items():
        names = [name for name in pairs if name.startswith(f"critic.{prefix}")]
        tensors = [dict(agent.named_parameters())[name] for name in names]
        for name, grad in zip(names, torch.autograd.grad(loss, tensors, retain_graph=True)):
            torch.testing.assert_close(pairs[name][0], grad, rtol=1e-9, atol=1e-12, msg=name)


def test_inference_is_not_the_fixed_prediction_rule_at_large_nudge():
    agent, args, batch = build(pc_iterations=3, pc_nudge=1.0)
    live = gradient_pair(agent, args, batch)
    frozen = gradient_pair(agent, trial.validate_args(replace(args, pc_fixed_prediction=True)), batch)
    assert not torch.allclose(live["actor.cell.W_in"][0], frozen["actor.cell.W_in"][0], rtol=1e-6)


def test_audit_reports_every_block_and_exposes_starved_ones():
    agent, args, batch = build(pc_iterations=1)
    trainable = tuple(p for p in agent.parameters() if p.requires_grad)
    trial.pc_loss(agent, *batch, args)[0].backward()
    audit = trial.pc_audit(agent, trainable, batch, args)
    blocks = ("first", "second", "head", "readout", "gate", "decay_scale", "decay_gate", "input_gate", "input")
    assert {f"pc/cos_bp_{label}_{block}" for label in ("actor", "critic") for block in blocks} <= set(audit)
    for block in ("decay_scale", "decay_gate", "input_gate", "input"):
        assert audit[f"pc/norm_ratio_actor_{block}"] == 0, block
    assert audit["pc/cos_bp_actor_readout"] > 0.999


def test_one_iteration_starves_only_the_cell():
    agent, args, batch = build(pc_iterations=1)
    pairs = gradient_pair(agent, args, batch)
    for name in ("actor.cell.Lambda", "actor.cell.W_in"):
        assert pairs[name][0].abs().max() == 0, name
    for name in ("actor.first.0.gate.weight", "actor.second.0.up.weight", "actor.cell.readout.0.up.weight"):
        assert pairs[name][0].abs().max() > 0, name


@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_actual_adam_steps_track_the_reverse_pass(momentum):
    """Two trajectories from one state: what Adam does with the gradients, not only their cosine."""
    agent, args, batch = build(pc_iterations=2, pc_momentum=momentum)
    initial = {k: v.clone() for k, v in agent.state_dict().items()}
    trainable = [p for p in agent.parameters() if p.requires_grad]

    def trajectory(rule, steps):
        agent.load_state_dict(initial)
        optimizer = torch.optim.Adam(trainable, lr=1e-4, eps=1e-5)
        for _ in range(steps):
            optimizer.zero_grad()
            rule(agent, *batch, args)[0].backward()
            optimizer.step()
        return {name: p.detach() - initial[name] for name, p in agent.named_parameters() if p.requires_grad}

    pc, bp = trajectory(trial.pc_loss, 1), trajectory(trial.ppo_loss, 1)
    for name in pc:
        if exact_block(name) and bp[name].norm() > 0:
            assert F.cosine_similarity(pc[name].flatten(), bp[name].flatten(), dim=0) > 0.98, name
    # Later steps read parameters that `first` and `second` have already moved differently, so only report them.
    pc, bp = trajectory(trial.pc_loss, 5), trajectory(trial.ppo_loss, 5)
    for name in pc:
        if bp[name].norm() > 0:
            print(f"adam5 momentum={momentum} {name} "
                  f"{F.cosine_similarity(pc[name].flatten(), bp[name].flatten(), dim=0).item():+.4f}")


def test_metrics_match_ppo_loss_with_clipped_terms():
    agent, args, batch = build(clip_coef=0.01, clip_coef_upper=0.01)
    assert trial.ppo_loss(agent, *batch, args)[1][5] > 0.5
    torch.testing.assert_close(trial.pc_loss(agent, *batch, args)[1], trial.ppo_loss(agent, *batch, args)[1],
                               rtol=1e-9, atol=1e-12)


def test_cuda_graph_replays_track_fresh_rollouts_and_adam_steps():
    """The captured gradient, in float32 as trained, after new traces, new inputs and real optimizer steps."""
    agent, args, batch = build(pc_nudge=1e-3, pc_iterations=2, pc_momentum=0.9)
    agent = agent.float()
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
    optimizer = torch.optim.Adam(trainable, lr=1e-3, eps=1e-5, fused=True)
    optimizer.step()
    with torch.no_grad():
        inputs[0].copy_(torch.randn_like(inputs[0]))
        inputs[3].copy_(torch.randn_like(inputs[3]))
        start, live = torch.zeros(N, UNITS).cuda(), torch.ones(T, N).cuda()
        for trunk in (agent.actor, agent.critic):
            trunk.cell.track(inputs[0].unflatten(0, (T, N)), live, start)
    optimizer.step()
    graph.replay()
    torch.cuda.synchronize()
    replayed = [p.grad.clone() for p in trainable]
    step()
    for ours, theirs in zip(replayed, (p.grad for p in trainable)):
        torch.testing.assert_close(ours, theirs, rtol=1e-3, atol=1e-5)


def test_driver_memory_reports_this_process():
    torch.zeros(1).cuda()
    assert trial.driver_memory_mib() > 0


def scalars(path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    run = next(path.glob("runs/*"))
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    return {tag: [item.value for item in events.Scalars(tag)] for tag in events.Tags()["scalars"]}


@pytest.mark.parametrize("flags", [("--credit", "bp", "--history", "rtrl"), ("--credit", "bp", "--history", "onestep"),
                                   ("--credit", "pc", "--history", "rtrl"), ("--credit", "pc", "--history", "onestep"),
                                   ("--credit", "pc", "--pc-iterations", "1"), ("--credit", "pc", "--pc-iterations", "3")])
def test_trainer_runs_compiled_through_truncation(monkeypatch, tmp_path, flags):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["trainer", "--num-envs", "2", "--num-steps", "768", "--total-timesteps", "3072",
                                     "--update-epochs", "2", "--no-staggered-starts", "--pc-audit-interval", "1",
                                     "--pc-nudge", "1e-3", *flags])
    trial.main()
    metrics = scalars(tmp_path)
    assert len(metrics["losses/policy_loss"]) == 2
    assert all(np.isfinite(values).all() for name, values in metrics.items() if name != "losses/explained_variance")
