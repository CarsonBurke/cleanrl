"""RTU-RTRL v4 minibatch, diagnostic and ablation contracts; run through mlq, never as bare ML."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl import ppo_continuous_action_sepclip_rtu_rtrl_v4 as trial
from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control
from cleanrl.shared.runtime import configure_runtime

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
T, N, D, UNITS, INPUT = 32, 4, 17, 5, 4


@pytest.fixture(autouse=True)
def seeded():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(5)
    np.random.seed(5)


def spaces():
    return SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                           single_action_space=gym.spaces.Box(-1.0, 1.0, (6,)))


def make_args(**overrides):
    fields = dict(num_steps=T, num_envs=N, rtu_units=UNITS, rtu_input_dim=INPUT, compile=False, norm_adv=False,
                  clip_vloss=False)
    return trial.validate_args(trial.Args(**(fields | overrides)))


def tracked_agent(**overrides):
    args = make_args(**overrides)
    agent = trial.Agent(spaces(), args).cuda()
    agent.normalize_matrices()
    observations = torch.randn(T * N, D).cuda()
    zero = torch.zeros(N, UNITS).cuda()
    live = torch.ones(T, N).cuda()
    for trunk in (agent.actor, agent.critic):
        trunk.rtu.track(trunk.hidden(observations).unflatten(0, (T, N)), live, zero, zero)
    return agent, args, observations


def perturb(agent, scale=1e-3):
    with torch.no_grad():
        for parameter in agent.parameters():
            if parameter.requires_grad:
                parameter.add_(scale * torch.randn_like(parameter))
        agent.actor.rtu.gate.fill_(0.3)
        agent.critic.rtu.gate.fill_(0.3)
    agent.normalize_matrices()


def test_minibatch_state_is_the_full_rollout_state_at_those_transitions():
    agent, _, observations = tracked_agent()
    perturb(agent)
    trunk = agent.actor
    indices = torch.randperm(T * N, device="cuda")[:17]
    hidden = trunk.hidden(observations)
    with torch.no_grad():
        full_re, full_im = trunk.rtu.rollout_state(hidden)
        part_re, part_im = trunk.rtu.rollout_state(hidden[indices], indices)
    torch.testing.assert_close(part_re, full_re[indices])
    torch.testing.assert_close(part_im, full_im[indices])


def test_partitioned_minibatch_gradients_average_to_the_full_gradient():
    agent, args, observations = tracked_agent()
    perturb(agent)
    native = torch.rand(T * N, 6).cuda().clamp(1e-3, 1 - 1e-3)
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(observations)
        logprobs = agent.action_logprob(alpha, beta, native)
    batch = (observations, native, logprobs, torch.randn(T * N).cuda(), torch.randn(T * N).cuda(), values.flatten())
    diagnostics = trial.MechanismDiagnostics(agent, torch.optim.Adam(agent.parameters()), args, torch.device("cuda"))
    full = diagnostics.gradients(batch)
    parts = [diagnostics.gradients(batch, chunk) for chunk in torch.randperm(T * N, device="cuda").split(T * N // 4)]
    for name, gradient in full.items():
        torch.testing.assert_close(sum(part[name] for part in parts) / 4, gradient, atol=2e-5, rtol=2e-3)


def test_diagnostics_leave_parameters_gradients_and_stored_state_untouched():
    agent, args, observations = tracked_agent()
    perturb(agent)
    optimizer = torch.optim.Adam((p for p in agent.parameters() if p.requires_grad), lr=1e-3, eps=1e-5)
    native = torch.rand(T * N, 6).cuda().clamp(1e-3, 1 - 1e-3)
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(observations)
        logprobs = agent.action_logprob(alpha, beta, native)
    batch = (observations, native, logprobs, torch.randn(T * N).cuda(), torch.randn(T * N).cuda(), values.flatten())
    diagnostics = trial.MechanismDiagnostics(agent, optimizer, args, torch.device("cuda"))
    named = diagnostics.before_update(batch)
    named.update(diagnostics.first_stage_paths(batch))
    loss, _ = trial.ppo_loss(agent, *batch, args)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    agent.normalize_matrices()
    before = {name: value.clone() for name, value in agent.state_dict().items()}
    grads = {id(p): p.grad.clone() for p in agent.parameters() if p.grad is not None}
    named.update(diagnostics.after_update(batch, 1, 1e-3))
    for name, value in agent.state_dict().items():
        assert torch.equal(value, before[name]), name
    for parameter in agent.parameters():
        if parameter.grad is not None:
            assert torch.equal(parameter.grad, grads[id(parameter)])
    assert agent.actor.rtu.epoch_state == "linearized" and not agent.actor.detach_recurrent_input
    assert all(torch.isfinite(value).all() for value in named.values())
    assert named["diag_kl/actor_full"] > 0
    assert named["diag_stale/actor_kl"] >= 0


def test_first_stage_paths_flag_cuts_only_the_branch_input():
    agent, args, observations = tracked_agent()
    perturb(agent)
    diagnostics = trial.MechanismDiagnostics(agent, torch.optim.Adam(agent.parameters()), args, torch.device("cuda"))
    native = torch.rand(T * N, 6).cuda().clamp(1e-3, 1 - 1e-3)
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(observations)
        logprobs = agent.action_logprob(alpha, beta, native)
    batch = (observations, native, logprobs, torch.randn(T * N).cuda(), torch.randn(T * N).cuda(), values.flatten())
    named = diagnostics.first_stage_paths(batch)
    assert named["diag_paths/first_branch_over_direct"] > 0
    assert not agent.actor.detach_recurrent_input


def test_exact_mode_matches_trace_credit_at_the_anchor_for_recurrence_parameters():
    agent, args, observations = tracked_agent()
    with torch.no_grad():
        agent.actor.rtu.gate.fill_(0.3)
        agent.critic.rtu.gate.fill_(0.3)
    native = torch.rand(T * N, 6).cuda().clamp(1e-3, 1 - 1e-3)
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(observations)
        logprobs = agent.action_logprob(alpha, beta, native)
    batch = (observations, native, logprobs, torch.randn(T * N).cuda(), torch.randn(T * N).cuda(), values.flatten())
    diagnostics = trial.MechanismDiagnostics(agent, torch.optim.Adam(agent.parameters()), args, torch.device("cuda"))
    named = diagnostics.credit(batch)
    for block in ("nu", "omega", "inject"):
        assert named[f"diag_credit/actor_rtu_{block}_onestep_vs_bptt_cos"] > 0.999, block
    assert named["diag_credit/actor_head_onestep_vs_bptt_cos"] > 0.999
    # Encoder credit is the part the paper's one-step rule truncates.
    assert named["diag_credit/actor_rtu_project_onestep_vs_bptt_cos"] < 0.9999


def test_refreshed_minibatch_state_is_the_refreshed_full_state_at_those_transitions():
    args = make_args(epoch_state="refreshed")
    agent = trial.Agent(spaces(), args).cuda()
    agent.normalize_matrices()
    observations = torch.randn(T * N, D).cuda()
    zero, live = torch.zeros(N, UNITS).cuda(), torch.ones(T, N).cuda()
    trunk = agent.actor
    trunk.rtu.track(trunk.hidden(observations).unflatten(0, (T, N)), live, zero, zero)
    trunk.rtu.rollout_observations.copy_(observations)
    with torch.no_grad():
        agent.actor.rtu.gate.fill_(0.3)
        for parameter in trunk.parameters():
            if parameter.requires_grad:
                parameter.add_(1e-3 * torch.randn_like(parameter))
    indices = torch.randperm(T * N, device="cuda")[:17]
    with torch.no_grad():
        full = trunk(observations)
        part = trunk(observations[indices], indices)
    torch.testing.assert_close(part, full[indices], atol=1e-5, rtol=1e-5)


def test_epoch_minibatches_are_equal_and_contiguous_blocks_span_time():
    args = make_args(num_minibatches=3, minibatch_order="contiguous")
    generator = torch.Generator(device="cuda").manual_seed(1)
    rows = trial.epoch_minibatches(args, torch.device("cuda"), generator)
    size = T * N // 3
    assert len(rows) == 3 and all(row.numel() == size for row in rows)
    assert all(torch.equal(row, row[0] + torch.arange(size, device="cuda")) for row in rows)
    assert sorted(int(row[0]) // size for row in rows) == [0, 1, 2]
    args = make_args(num_minibatches=3)
    rows = trial.epoch_minibatches(args, torch.device("cuda"), generator)
    assert len(rows) == 3 and all(row.numel() == size for row in rows)
    assert torch.unique(torch.cat(rows)).numel() == 3 * size


BLOCKS = ("rtu_nu", "rtu_omega", "rtu_inject", "rtu_project", "rtu_readout", "rtu_gate", "first", "second", "head")


def double_agent(state="linearized"):
    """A tracked FP64 actor with a large gate, so branch credit is not hidden behind the direct path."""
    args = make_args(epoch_state=state)
    agent = trial.Agent(spaces(), args).cuda().double()
    agent.normalize_matrices()
    observations = torch.randn(T * N, D).cuda().double()
    zero, live = torch.zeros(N, UNITS).cuda().double(), trial.link_flags(
        torch.zeros(N).cuda().double(), (torch.rand(T, N) < 0.05).cuda().double(), True)
    trunk = agent.actor
    trunk.rtu.track(trunk.hidden(observations).unflatten(0, (T, N)), live, zero, zero)
    if state == "refreshed":
        trunk.rtu.rollout_observations.copy_(observations)
    with torch.no_grad():
        trunk.rtu.gate.fill_(1.0)
    return agent, observations


def block_errors(agent, observations, mode):
    """Per-block relative error of `mode`'s autograd gradient against central differences of the true network.

    The reference is the real objective: every parameter, including project and encoder, changes
    the state through a full re-scan. Nothing is detached or excluded.
    """
    trunk, rtu = agent.actor, agent.actor.rtu
    groups = trial.parameter_groups(agent)
    weights = torch.randn(T * N, 12, generator=torch.Generator().manual_seed(9)).cuda().double()
    trained = rtu.epoch_state

    def true_objective():
        rtu.epoch_state = "exact"
        try:
            return (weights * trunk(observations)).sum()
        finally:
            rtu.epoch_state = trained

    objective = (weights * trunk(observations)).sum()
    gradients = torch.autograd.grad(objective, [p for block in BLOCKS for p in groups[f"actor_{block}"]], allow_unused=True)
    gradients = iter(gradients)
    errors = {}
    generator = torch.Generator().manual_seed(11)
    for block in BLOCKS:
        parameters = groups[f"actor_{block}"]
        grads = [next(gradients) for _ in parameters]
        predicted, measured = [], []
        for _ in range(6):
            directions = [torch.randn(p.shape, generator=generator, dtype=p.dtype).cuda() for p in parameters]
            epsilon = 1e-6
            with torch.no_grad():
                for p, d in zip(parameters, directions):
                    p.add_(epsilon * d)
                upper = true_objective()
                for p, d in zip(parameters, directions):
                    p.sub_(2 * epsilon * d)
                lower = true_objective()
                for p, d in zip(parameters, directions):
                    p.add_(epsilon * d)
            measured.append((upper - lower) / (2 * epsilon))
            predicted.append(sum((g * d).sum() for g, d in zip(grads, directions) if g is not None))
        predicted, measured = torch.stack([torch.as_tensor(v).double() for v in predicted]), torch.stack(measured)
        errors[block] = float((predicted - measured).norm() / measured.norm().clamp_min(1e-30))
    return errors


def test_whole_network_derivatives_against_finite_differences(capsys):
    agent, observations = double_agent()
    onestep = block_errors(agent, observations, "linearized")
    agent.actor.rtu.epoch_state = "exact"
    bptt = block_errors(agent, observations, "exact")
    with capsys.disabled():
        print("\nblock relative error at the anchor (linearized, BPTT):")
        for block in BLOCKS:
            print(f"  {block:12s} {onestep[block]:.3e} {bptt[block]:.3e}")
    # The differentiated scan is the reference's derivative, so every block must agree: this validates the harness.
    assert max(bptt.values()) < 1e-5, bptt
    # Recurrence parameters and everything downstream of z are exact at the anchor.
    for block in ("rtu_nu", "rtu_omega", "rtu_inject", "rtu_readout", "rtu_gate", "second", "head"):
        assert onestep[block] < 1e-5, (block, onestep[block])
    # project and encoder credit is truncated: history is really missing.
    assert onestep["rtu_project"] > 1e-3
    assert onestep["first"] > bptt["first"]


def test_refreshed_derivatives_are_inexact_only_through_stale_traces(capsys):
    agent, observations = double_agent("refreshed")
    at_anchor = block_errors(agent, observations, "refreshed")
    with torch.no_grad():
        generator = torch.Generator().manual_seed(13)
        for parameter in trial.parameter_groups(agent)["actor_rtu_nu"] + trial.parameter_groups(agent)["actor_rtu_omega"]:
            parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype).cuda())
    moved = block_errors(agent, observations, "refreshed")
    with capsys.disabled():
        print("\nrefreshed-mode block relative error (at anchor, after psi moved 5%):")
        for block in BLOCKS:
            print(f"  {block:12s} {at_anchor[block]:.3e} {moved[block]:.3e}")
    # The forward value is the fresh state, so downstream blocks stay exact however stale the traces are.
    for block in ("rtu_readout", "rtu_gate", "second", "head"):
        assert moved[block] < 1e-5, (block, moved[block])
    for block in ("rtu_nu", "rtu_omega", "rtu_inject"):
        assert at_anchor[block] < 1e-5, (block, at_anchor[block])
        assert moved[block] > 10 * at_anchor[block], block


def test_mirror_ablations_match_their_device_definitions():
    args = make_args()
    agent = trial.Agent(spaces(), args).cuda()
    agent.normalize_matrices()
    with torch.no_grad():
        agent.actor.rtu.gate.fill_(0.4)
    mirror = trial.ResidualHostMirror(agent.actor, N)
    observations = np.random.standard_normal((N, D)).astype(np.float32)
    base = mirror(observations).copy()
    recurrent = mirror.recurrent.copy()

    def direction_output(replacement):
        h = agent.actor.hidden(torch.as_tensor(observations).cuda())
        direct = h + F.normalize(agent.actor.second(8.0 * h), p=2, dim=-1)
        mix = direct + agent.actor.rtu.gate * torch.as_tensor(replacement).cuda()
        return (agent.actor.readout_gain * agent.actor.head(8.0 * F.normalize(mix, p=2, dim=-1))).detach().cpu().numpy()

    assert not np.allclose(base, direction_output(np.zeros_like(recurrent)), atol=1e-4)
    for mode, replacement in (("zero", np.zeros_like(recurrent)), ("constant", recurrent.mean(0, keepdims=True)),
                              ("other_env", None)):
        mirror.reset_state()
        mirror.ablation = None
        mirror(observations)
        current = mirror.recurrent.copy()
        mirror.reset_state()
        mirror.ablation = mode
        mirror.constant = recurrent.mean(0, keepdims=True)
        output = mirror(observations).copy()
        expected = np.roll(current, 1, axis=0) if mode == "other_env" else replacement
        np.testing.assert_allclose(output, direction_output(expected), atol=5e-4)
    mirror.ablation = None


def scalars(path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    run = next(path.glob("runs/*"))
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    return {tag: [item.value for item in events.Scalars(tag)] for tag in events.Tags()["scalars"]}


def run_main(module, monkeypatch, directory, *flags):
    directory.mkdir()
    monkeypatch.chdir(directory)
    monkeypatch.setattr("sys.argv", ["trainer", "--num-envs", "2", "--num-steps", "768", "--total-timesteps", "3072",
                                     "--update-epochs", "2", "--no-staggered-starts", "--no-norm-adv",
                                     "--no-clip-vloss", "--clip-coef-upper", "0.2", *flags])
    module.main()
    return scalars(directory)


TRAJECTORY_TAGS = ("losses/policy_loss", "losses/value_loss", "losses/approx_kl", "grad/actor_preclip_norm",
                   "grad/critic_preclip_norm")


def test_off_with_diagnostics_is_bitwise_control(monkeypatch, tmp_path):
    ours = run_main(trial, monkeypatch, tmp_path / "ours", "--history", "off", "--no-compile", "--no-ablation-eval",
                    "--num-minibatches", "4", "--diag-interval-steps", "1")
    base = run_main(control, monkeypatch, tmp_path / "base", "--no-compile", "--num-minibatches", "4")
    for tag in TRAJECTORY_TAGS:
        assert ours[tag] == base[tag], tag
    assert "diag_snr/actor_first_cos_half" in ours and "diag_kl/actor_trunk_only" in ours


@pytest.mark.parametrize("flags", [(), ("--no-memory",), ("--num-minibatches", "4"),
                                   ("--num-minibatches", "2", "--minibatch-order", "contiguous"),
                                   ("--epoch-state", "refreshed", "--num-minibatches", "2")])
def test_diagnostics_do_not_change_a_recurrent_trajectory(monkeypatch, tmp_path, flags):
    measured = run_main(trial, monkeypatch, tmp_path / "measured", "--no-compile", "--no-ablation-eval", *flags,
                        "--diag-interval-steps", "1")
    plain = run_main(trial, monkeypatch, tmp_path / "plain", "--no-compile", "--no-ablation-eval", *flags,
                     "--diag-interval-steps", "0")
    for tag in TRAJECTORY_TAGS:
        assert measured[tag] == plain[tag], tag
    assert "diag_stale/actor_kl" in measured and "diag_stale/actor_kl" not in plain


def test_per_block_recurrent_gradient_parity_is_logged(monkeypatch, tmp_path):
    metrics = run_main(trial, monkeypatch, tmp_path / "run", "--no-compile", "--no-ablation-eval", "--diag-interval-steps", "1")
    for block in ("nu", "omega", "inject", "project", "readout"):
        assert f"diag_credit/actor_rtu_{block}_onestep_vs_bptt_cos" in metrics, block
        assert f"diag_stale/actor_rtu_{block}_stale_vs_bptt_cos" in metrics, block


def test_compiled_minibatches_finish_and_report_every_ablation(monkeypatch, tmp_path):
    metrics = run_main(trial, monkeypatch, tmp_path / "run", "--compile", "--compile-mode", "reduce-overhead",
                       "--num-minibatches", "4")
    # Each rollout's two epochs make eight updates with a live trace store.
    assert len(metrics["losses/policy_loss"]) == 2
    assert metrics["rtu/actor_state_norm"][0] > 0
    for mode in ("full", "zero", "constant", "other_env", "cut_links"):
        assert metrics[f"ablation/{mode}_episodes"] == [2.0], mode
        assert np.isfinite(metrics[f"ablation/{mode}_return_mean"][0])
