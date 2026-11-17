"""Contract tests for SepClip Stream AC v1 (design section 7, numbered as there); run through mlq, never as bare ML."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_sepclip_rtu_rtrl_v4 as v4
from cleanrl import ppo_continuous_action_sepclip_stream_ac_v1 as trial
from cleanrl.shared.ppo_loop import get_gae_fn
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler, sample_beta_actions_host
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
D, A, UNITS, INPUT = 17, 6, 5, 4
DEVICE = "cuda"
ARMS = ("off", "rtrl")


@pytest.fixture(autouse=True)
def seeded():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(5)
    np.random.seed(5)


def spaces():
    return SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                           single_action_space=gym.spaces.Box(-1.0, 1.0, (A,)))


def trial_args(history="off", **overrides):
    return trial.validate_args(trial.Args(**(dict(history=history, rtu_units=UNITS, rtu_input_dim=INPUT,
                                                  compile=False) | overrides)))


def v4_args(history="off", **overrides):
    return v4.Args(**(dict(history=history, rtu_units=UNITS, rtu_input_dim=INPUT, num_steps=8, num_envs=1,
                           compile=False) | overrides))


def built(history="off", dtype=torch.float64, seed=1, **overrides):
    torch.manual_seed(seed)
    args = trial_args(history, **overrides)
    agent = trial.Agent(spaces(), args).to(DEVICE, dtype=dtype)
    agent.normalize_matrices()
    return agent, args


def v4_twin(agent, history, num_steps, dtype=torch.float64):
    """A V4 agent holding the trial agent's exact parameters, so V4's own code is the reference."""
    twin = v4.Agent(spaces(), v4_args(history, num_steps=num_steps)).to(DEVICE, dtype=dtype)
    own = dict(agent.named_parameters())
    with torch.no_grad():
        for name, parameter in twin.named_parameters():
            if parameter.requires_grad:
                parameter.copy_(own[name])
    return twin


def perturb(agent, scale=2e-2, gate=0.4):
    """Move away from init, so that the gate, the head and every block carry credit."""
    with torch.no_grad():
        for parameter in agent.parameters():
            parameter.add_(scale * torch.randn_like(parameter))
        for net in (agent.actor, agent.critic):
            if net.rtu is not None:
                net.rtu.gate.fill_(gate)
    agent.normalize_matrices()


def observations(count, dtype=torch.float64):
    return torch.randn(count, D, device=DEVICE, dtype=dtype)


def natives(count, dtype=torch.float64):
    return torch.rand(count, A, device=DEVICE, dtype=dtype).clamp(1e-6, 1.0 - 1e-6)


def by_name(net, values):
    return {name: value for (name, *_), value in zip(net.blocks(), values)}


def assert_close(left, right, tolerance=1e-9):
    assert torch.allclose(left, right, atol=tolerance, rtol=tolerance), (left - right).abs().max().item()


# --- 1. Init ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("history", ARMS)
def test_01_init_is_bit_identical_to_v4_at_seed_1(history):
    torch.manual_seed(1)
    reference = v4.Agent(spaces(), v4.Args(history=history, num_steps=8, num_envs=1)).to(DEVICE)
    reference.normalize_matrices()
    torch.manual_seed(1)
    agent = trial.Agent(spaces(), trial.Args(history=history)).to(DEVICE)
    agent.normalize_matrices()
    own = dict(agent.named_parameters())
    theirs = {name: p for name, p in reference.named_parameters() if p.requires_grad}
    assert set(own) == set(theirs)
    for name, parameter in own.items():
        assert torch.equal(parameter, theirs[name]), name


def test_01_init_is_bit_identical_to_v4_under_compiled_retraction():
    """Both trainers run their first retraction compiled in production."""
    torch.manual_seed(1)
    reference = v4.Agent(spaces(), v4.Args(history="off", num_steps=8, num_envs=1)).to(DEVICE)
    torch.compile(reference.normalize_matrices, fullgraph=True, options={"triton.cudagraphs": False})()
    torch.manual_seed(1)
    agent = trial.Agent(spaces(), trial.Args(history="off")).to(DEVICE)
    torch.compile(agent.normalize_matrices, fullgraph=True, options={"triton.cudagraphs": False})()
    theirs = dict(reference.named_parameters())
    for name, parameter in agent.named_parameters():
        assert torch.equal(parameter, theirs[name]), name


def test_01_contract_shapes_of_the_network():
    agent, _ = built("off", dtype=torch.float32)
    for net in (agent.actor, agent.critic):
        assert net.first[0].gate.out_features == 43 and net.first[0].down.out_features == 64
        assert net.second[0].in_dim == 64 and net.head[0].in_features == 64
    assert sum(p.numel() for p in agent.actor.parameters()) == 13262
    assert sum(p.numel() for p in agent.critic.parameters()) == 12536


# --- 2. Forward ------------------------------------------------------------------------------------------------------
def test_02_feedforward_output_is_bit_identical_to_v4():
    agent, _ = built("off", dtype=torch.float32)
    twin = v4_twin(agent, "off", 8, dtype=torch.float32)
    x = observations(32, torch.float32)
    for mine, theirs in ((agent.actor, twin.actor), (agent.critic, twin.critic)):
        for row in x:
            assert torch.equal(mine.tape(row[None])["y"], theirs(row[None]))


def test_02_recurrent_output_matches_v4_forward_step_across_a_sequence_with_resets():
    agent, _ = built("rtrl", dtype=torch.float32)
    perturb(agent)
    twin = v4_twin(agent, "rtrl", 8, dtype=torch.float32)
    x = observations(40, torch.float32)
    for mine, theirs in ((agent.actor, twin.actor), (agent.critic, twin.critic)):
        z_re, z_im = torch.zeros(1, UNITS, device=DEVICE), torch.zeros(1, UNITS, device=DEVICE)
        for t, row in enumerate(x):
            live = torch.full((1, 1), float(t % 13 != 0), device=DEVICE)
            tape = mine.tape(row[None], z_re, z_im, live)
            assert torch.allclose(tape["y"], theirs.forward_step(row[None], z_re, z_im, live), atol=1e-6, rtol=1e-6)
            z_re, z_im = tape["z_re"], tape["z_im"]


def test_02_gate_zero_rtu_arm_equals_off_arm():
    """Test 14's last clause: at gate 0 the first output is the off arm's, exactly."""
    off, _ = built("off", dtype=torch.float32)
    rtu, _ = built("rtrl", dtype=torch.float32)
    x = observations(16, torch.float32)
    zero = torch.zeros(1, UNITS, device=DEVICE)
    one = torch.ones(1, 1, device=DEVICE)
    for mine, other in ((rtu.actor, off.actor), (rtu.critic, off.critic)):
        for row in x:
            assert torch.equal(mine.tape(row[None], zero, zero, one)["y"], other.tape(row[None])["y"])


# --- 3. VJP ----------------------------------------------------------------------------------------------------------
def autograd_blocks(net, y, q):
    grads = torch.autograd.grad((y * q).sum(), [p for _, p, _ in net.blocks()], allow_unused=True)
    return {name: torch.zeros_like(p) if g is None else g for (name, p, _), g in zip(net.blocks(), grads)}


@pytest.mark.parametrize("scale", (1.0, 1e-4, 1e-7, 40.0, 3000.0), ids=("usual", "tiny_a", "tiny_b", "caps", "deep_caps"))
@pytest.mark.parametrize("label", ("critic", "actor"))
def test_03_hand_vjp_matches_autograd_per_block(label, scale):
    agent, _ = built("off")
    perturb(agent)
    net = getattr(agent, label)
    for _ in range(4):
        x = scale * observations(1)
        tape = net.tape(x)
        q = torch.randn_like(tape["y"])
        with torch.no_grad():
            hand = by_name(net, net.vjp(tape, (), q))
        reference = autograd_blocks(net, tape["y"], q)
        for name, value in hand.items():
            big = max(1.0, reference[name].abs().max().item())
            assert (value - reference[name]).abs().max().item() <= 1e-8 * big, name


def test_03_tiny_first_stage_is_actually_tiny_and_caps_actually_saturate():
    """Guards the varied-x parametrization above against quietly testing the usual regime."""
    agent, _ = built("off")
    assert agent.critic.tape(1e-7 * observations(1))["first_norm"].item() < 1e-9
    assert torch.tanh(agent.critic.first[0].up(3000.0 * observations(1)) / 25.0).abs().max().item() > 0.999


# --- 4. Score and digamma --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("edge", (None, 1e-6, 1.0 - 1e-6), ids=("interior", "clamped_low", "clamped_high"))
def test_04_beta_score_matches_autograd_through_v4_action_logprob(edge):
    twin = v4.Agent(spaces(), v4_args("off")).to(DEVICE, dtype=torch.float64)
    y = (6.0 * torch.randn(8, 2 * A, device=DEVICE, dtype=torch.float64)).requires_grad_()
    native = natives(8) if edge is None else torch.full((8, A), edge, device=DEVICE, dtype=torch.float64)
    alpha, beta = (F.softplus(y) + 1.0).chunk(2, dim=-1)
    reference, = torch.autograd.grad(twin.action_logprob(alpha, beta, native).sum(), y)
    hand = trial.actor_cotangent(y.detach(), native, 0.0, torch.zeros(()).to(y))
    assert_close(hand, reference)


@pytest.mark.parametrize("dtype, tolerance", ((torch.float64, 1e-9), (torch.float32, 3e-5)))
def test_04_graph_digamma_matches_torch(dtype, tolerance):
    x = torch.logspace(0.0, 4.0, 4001, dtype=dtype, device=DEVICE)
    reference = torch.digamma(x.double())
    assert (trial.digamma_shifted(x).double() - reference).abs().max().item() <= tolerance * max(1.0, reference.abs().max().item())


# --- 5. Sampler ------------------------------------------------------------------------------------------------------
def test_05_one_env_fused_head_matches_the_numpy_reference_and_stays_in_bounds():
    low, high = -np.ones(A, dtype=np.float32), np.ones(A, dtype=np.float32)
    head = make_beta_sampler(1, A, low, high)
    assert head.fused
    rng_one, rng_two = np.random.default_rng(1), np.random.default_rng(1)
    logits = np.random.default_rng(3).normal(0.0, 8.0, (64, 1, 2 * A)).astype(np.float32)
    for row in logits:
        native, action = (array.copy() for array in head(row, rng_one))
        native_two, action_two = sample_beta_actions_host(row, low, high, rng_two)
        assert np.array_equal(native, native_two) and np.array_equal(action, action_two)
        assert (action >= low).all() and (action <= high).all()
        assert (native >= np.float32(1e-6)).all() and (native <= np.float32(1.0 - 1e-6)).all()


def test_05_learner_logits_drive_the_sampler_as_alpha_then_beta():
    """Logit order is the host sampler's contract: alpha then beta, so large alpha means actions near high."""
    head = make_beta_sampler(1, A, -np.ones(A, dtype=np.float32), np.ones(A, dtype=np.float32))
    logits = np.concatenate((np.full((1, A), 40.0), np.full((1, A), -40.0)), axis=1).astype(np.float32)
    _, action = head(logits, np.random.default_rng(1))
    assert (action > 0.5).all()


# --- 6. Retraction ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("history", ARMS)
def test_06_retraction_is_bit_identical_to_v4(history):
    agent, _ = built(history, dtype=torch.float32)
    twin = v4_twin(agent, history, 8, dtype=torch.float32)
    with torch.no_grad():
        twin_named = dict(twin.named_parameters())
        for name, parameter in agent.named_parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
            twin_named[name].copy_(parameter)
    agent.normalize_matrices()
    twin.normalize_matrices()
    for name, parameter in agent.named_parameters():
        assert torch.equal(parameter, twin_named[name]), name


@pytest.mark.parametrize("history", ARMS)
def test_06_every_update_retracts(history):
    agent, args = built(history)
    learner = trial.StreamLearner(agent, args)
    learner.begin(observations(1))
    for _ in range(3):
        x = observations(1)
        learner.step(x, x, natives(1), torch.ones((), device=DEVICE, dtype=x.dtype),
                     torch.zeros_like(x[0, 0]), torch.zeros_like(x[0, 0]))
        for net in (agent.actor, agent.critic):
            for name, parameter, axis in net.blocks():
                if axis in ("row", "column"):
                    norms = torch.linalg.vector_norm(parameter, dim=1 if axis == "row" else 0)
                    assert_close(norms, torch.ones_like(norms), 1e-12)
                elif axis == "complex":
                    n = parameter.shape[0] // 2
                    norms = (parameter[:n].square().sum(1) + parameter[n:].square().sum(1)).sqrt()
                    assert_close(norms, torch.ones_like(norms), 1e-12)


# --- 7. ObGD ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("delta_value, kappa", ((0.5, 3.0), (4.0, 2.0)))
def test_07_clipped_branch_budget_is_l1_and_exact(delta_value, kappa):
    traces = (torch.tensor([3.0, -4.0], dtype=torch.float64), torch.tensor([[1.0, 2.0]], dtype=torch.float64))
    delta = torch.tensor(delta_value, dtype=torch.float64)
    step, l1 = trial.obgd_step(delta, traces, 1.0, kappa)
    assert l1.item() == 10.0  # L1, where L2 would give sqrt(30).
    raw = sum((step * delta * trace).abs().sum() for trace in traces).item()
    assert raw == pytest.approx(abs(delta_value) / (kappa * max(abs(delta_value), 1.0)))


def test_07_unclipped_branch_takes_alpha():
    traces = (torch.tensor([1e-3, -1e-3], dtype=torch.float64),)
    step, _ = trial.obgd_step(torch.tensor(0.2, dtype=torch.float64), traces, 1.0, 2.0)
    assert step.item() == 1.0


@pytest.mark.parametrize("history", ARMS)
def test_07_real_step_obeys_budget_and_traces_hold_unprojected_gradients(history):
    agent, args = built(history)
    perturb(agent)
    learner = trial.StreamLearner(agent, args)
    learner.begin(observations(1))
    for _ in range(6):
        previous = {label: [z.clone() for z in learner.traces[label]] for label in trial.LABELS}
        x = observations(1)
        native = natives(1)
        reward = 0.5 * torch.randn((), device=DEVICE, dtype=x.dtype)
        zero = torch.zeros_like(reward)
        with torch.no_grad():
            delta = learner.td_error(x, reward, zero)
            gradients = learner.gradients(delta, native)
        seen = {}

        def observer(delta_, steps, traces):
            seen.update(delta=delta_.clone(), steps=dict(steps),
                        traces={label: [z.clone() for z in traces[label]] for label in trial.LABELS})

        before = {label: [p.clone() for p in learner.params[label]] for label in trial.LABELS}
        learner.step(x, x, native, reward, zero, zero, observer=observer)
        assert_close(seen["delta"], delta, 1e-12)
        for label, kappa in (("critic", args.kappa_value), ("actor", args.kappa_policy)):
            for z, old, g in zip(seen["traces"][label], previous[label], gradients[label]):
                assert_close(z, learner.decay * old + g, 1e-12)
            raw = sum((seen["steps"][label] * delta * z).abs().sum() for z in seen["traces"][label]).item()
            assert raw <= abs(delta.item()) / (kappa * max(abs(delta.item()), 1.0)) + 1e-12
            assert any(not torch.equal(p, q) for p, q in zip(learner.params[label], before[label]))


# --- 8. Temporal credit ----------------------------------------------------------------------------------------------
def recorded_sequence(length=40, truncate_at=13, terminate_at=27):
    """Transitions with both boundary kinds: x_transition differs from x_next exactly at the boundaries."""
    x = observations(length + 1)
    finals = observations(length)
    native, rewards = natives(length), torch.randn(length, device=DEVICE, dtype=x.dtype)
    terms, truncs = torch.zeros(length, device=DEVICE, dtype=x.dtype), torch.zeros(length, device=DEVICE, dtype=x.dtype)
    truncs[truncate_at], terms[terminate_at] = 1.0, 1.0
    return SimpleNamespace(x=x, finals=finals, native=native, rewards=rewards, terms=terms, truncs=truncs, length=length)


def transition_obs(seq, t):
    return (seq.finals[t] if seq.terms[t] or seq.truncs[t] else seq.x[t + 1])[None]


def frozen_reference(agent, seq, history):
    """Per-step autograd gradients of V and log pi, per-step values and bootstraps, from V4's own code at frozen weights."""
    length = seq.length
    twin = v4_twin(agent, history, length) if history != "off" else None
    critic_grads, actor_grads, values, next_values = [], [], [], []
    live = torch.ones(length, 1, device=DEVICE, dtype=seq.x.dtype)
    ended = torch.maximum(seq.terms, seq.truncs)
    live[1:, 0] = 1.0 - ended[:-1]
    zero = torch.zeros(1, UNITS, device=DEVICE, dtype=seq.x.dtype)
    if twin is not None:
        for trunk in (twin.actor, twin.critic):
            with torch.no_grad():
                trunk.rtu.track(trunk.hidden(seq.x[:length])[:, None], live, zero, zero)

    def forward(label, t):
        if twin is None:
            return getattr(agent, label).tape(seq.x[t][None])["y"]
        indices = torch.as_tensor([t], device=DEVICE)
        return getattr(twin, label)(seq.x[t][None], indices)

    for t in range(length):
        value = forward("critic", t)
        target = agent.critic if twin is None else twin.critic
        names = [name for name, *_ in agent.critic.blocks()]
        lookup = dict(target.named_parameters())
        grads = torch.autograd.grad(value.sum(), [lookup[n] for n in names], allow_unused=True)
        critic_grads.append(dict(zip(names, grads)))
        y = forward("actor", t)
        alpha, beta = (F.softplus(y) + 1.0).chunk(2, dim=-1)
        logprob = Beta(alpha, beta, validate_args=False).log_prob(seq.native[t][None]).sum()
        target = agent.actor if twin is None else twin.actor
        names = [name for name, *_ in agent.actor.blocks()]
        lookup = dict(target.named_parameters())
        grads = torch.autograd.grad(logprob, [lookup[n] for n in names], allow_unused=True)
        actor_grads.append(dict(zip(names, grads)))
        values.append(value.detach().sum())
        with torch.no_grad():
            if twin is None:
                next_values.append(agent.critic.tape(transition_obs(seq, t))["y"].sum())
            else:
                z_re, z_im = twin.critic.rtu.z_re[t], twin.critic.rtu.z_im[t]
                one = torch.ones(1, 1, device=DEVICE, dtype=seq.x.dtype)
                next_values.append(twin.critic.forward_step(transition_obs(seq, t), z_re, z_im, one).sum())
    return SimpleNamespace(critic=critic_grads, actor=actor_grads, values=torch.stack(values), next_values=torch.stack(next_values))


def replay_frozen(learner, seq, on_step):
    """Run the sequence with no weight change: traces, tapes and influence advance as they do in training."""
    learner.begin(seq.x[0][None])
    for t in range(seq.length):
        done = torch.maximum(seq.terms[t], seq.truncs[t])
        on_step(t, transition_obs(seq, t), seq.x[t + 1][None], seq.native[t][None], seq.rewards[t], seq.terms[t], done)


def weighted_reference(gradients, labels, coefficients):
    total = {}
    for t, gradient in enumerate(gradients):
        for name in labels:
            value = torch.zeros(()) if gradient[name] is None else gradient[name]
            total[name] = total.get(name, 0.0) + coefficients[t] * value.to(coefficients.device, dtype=coefficients.dtype)
    return total


@pytest.mark.parametrize("history", ARMS)
def test_08a_constant_step_credit_equals_v4_gae_gradients_on_a_dedicated_path(history):
    agent, args = built(history, entropy_tau=0.0)
    perturb(agent)
    seq = recorded_sequence()
    learner = trial.StreamLearner(agent, args)
    frozen = {label: [p.clone() for p in learner.params[label]] for label in trial.LABELS}
    update = {label: [torch.zeros_like(p) for p in learner.params[label]] for label in trial.LABELS}
    deltas = []

    @torch.no_grad()
    def constant_step(t, x_transition, x_next, native, reward, terminated, done):
        delta = learner.td_error(x_transition, reward, terminated)
        learner.accumulate(learner.gradients(delta, native))
        for label in trial.LABELS:
            for total, z in zip(update[label], learner.traces[label]):
                total.add_(delta * z)
        deltas.append(delta)
        learner.advance(x_next, done)

    replay_frozen(learner, seq, constant_step)
    for label in trial.LABELS:
        for p, old in zip(learner.params[label], frozen[label]):
            assert torch.equal(p, old)
    reference = frozen_reference(agent, seq, history)
    values = reference.values[:, None]
    truncation_values = torch.where(seq.truncs.bool(), reference.next_values, torch.zeros_like(reference.next_values))
    gae = get_gae_fn(compiled=False)
    advantages, _ = gae(seq.rewards[:, None], values, seq.terms[:, None], seq.truncs[:, None],
                        truncation_values[:, None], reference.next_values[-1:], args.gamma, args.trace_lambda)
    advantages = advantages.flatten()
    for label, gradients in (("critic", reference.critic), ("actor", reference.actor)):
        names = [name for name, *_ in learner.nets[label].blocks()]
        expected = weighted_reference(gradients, names, advantages)
        for name, value in zip(names, update[label]):
            assert_close(value, expected[name], 1e-8)


@pytest.mark.parametrize("history", ARMS)
def test_08b_obgd_coefficient_is_the_reweighted_advantage_on_the_real_step(history):
    agent, args = built(history, entropy_tau=0.0)
    perturb(agent)
    seq = recorded_sequence()
    learner = trial.StreamLearner(agent, args)
    update = {label: [torch.zeros_like(p) for p in learner.params[label]] for label in trial.LABELS}
    deltas, steps = [], {label: [] for label in trial.LABELS}

    def on_step(t, x_transition, x_next, native, reward, terminated, done):
        def observer(delta, step, traces):
            deltas.append(delta.clone())
            for label in trial.LABELS:
                steps[label].append(step[label].clone())
                for total, z in zip(update[label], traces[label]):
                    total.add_(step[label] * delta * z)

        learner.step(x_next, x_transition, native, reward, terminated, done, apply_updates=False, observer=observer)

    replay_frozen(learner, seq, on_step)
    reference = frozen_reference(agent, seq, history)
    delta = torch.stack(deltas)
    ended = torch.maximum(seq.terms, seq.truncs)
    decay = args.gamma * args.trace_lambda
    for label, gradients in (("critic", reference.critic), ("actor", reference.actor)):
        step = torch.stack(steps[label])
        assert step.max().item() < 1.0, "the clipped branch is the one under test"
        coefficient = torch.zeros_like(delta)
        running = torch.zeros_like(delta[0])
        for k in range(seq.length - 1, -1, -1):
            running = step[k] * delta[k] + decay * (1.0 - ended[k]) * running
            coefficient[k] = running
        names = [name for name, *_ in learner.nets[label].blocks()]
        expected = weighted_reference(gradients, names, coefficient)
        for name, value in zip(names, update[label]):
            assert_close(value, expected[name], 1e-8)


# --- 9. Boundaries ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("history", ARMS)
def test_09_termination_does_not_bootstrap_and_truncation_uses_the_final_observation(history):
    agent, args = built(history)
    learner = trial.StreamLearner(agent, args)
    learner.begin(observations(1))
    value = learner.tapes["critic"]["y"].sum().clone()
    final, reset = observations(1), observations(1)
    reward = torch.tensor(0.3, device=DEVICE, dtype=final.dtype)
    one, zero = torch.ones_like(reward), torch.zeros_like(reward)
    with torch.no_grad():
        assert_close(learner.td_error(final, reward, one), reward - value, 1e-14)
        state = learner.committed("critic")
        live = torch.ones(1, 1, device=DEVICE, dtype=final.dtype)
        bootstrap = learner._forward(agent.critic, final, state, live)["y"].sum()
        wrong = learner._forward(agent.critic, reset, state, live)["y"].sum()
        truncated = learner.td_error(final, reward, zero)
    assert_close(truncated, reward + args.gamma * bootstrap - value, 1e-14)
    assert abs((bootstrap - wrong).item()) > 1e-9


@pytest.mark.parametrize("history", ARMS)
@pytest.mark.parametrize("terminated", (0.0, 1.0), ids=("truncated", "terminated"))
def test_09_trace_state_and_influence_clear_after_that_steps_update_not_before(history, terminated):
    agent, args = built(history)
    perturb(agent)
    learner = trial.StreamLearner(agent, args)
    learner.begin(observations(1))
    zero = torch.zeros((), device=DEVICE, dtype=torch.float64)
    reward = torch.tensor(0.5, device=DEVICE, dtype=torch.float64)
    for _ in range(3):
        x = observations(1)
        learner.step(x, x, natives(1), reward, zero, zero)
    x_final, x_reset = observations(1), observations(1)
    seen = {}

    def observer(delta, steps, traces):
        seen["l1"] = sum(z.abs().sum() for z in traces["critic"]).item()

    before = [p.clone() for p in learner.params["critic"]]
    term = torch.tensor(terminated, device=DEVICE, dtype=torch.float64)
    learner.step(x_reset, x_final, natives(1), reward, term, torch.ones_like(term), observer=observer)
    assert seen["l1"] > 0.0, "the update at the boundary used its trace"
    assert any(not torch.equal(p, q) for p, q in zip(learner.params["critic"], before))
    for label in trial.LABELS:
        assert all(torch.count_nonzero(z).item() == 0 for z in learner.traces[label])
    if history == "rtrl":
        for label, net in learner.nets.items():
            with torch.no_grad():
                zeros = net.zero_influence(x_reset)
                one = torch.ones(1, 1, device=DEVICE, dtype=x_reset.dtype)
                fresh = net.tape(x_reset, zeros[2], zeros[3], one)
                expected = trial.advance_influence(net.rtu, fresh, zeros, one)
            assert torch.equal(learner.tapes[label]["z_re"], fresh["z_re"])
            for stored, value in zip(learner.influence[label], expected):
                assert torch.equal(stored, value)


def test_09_reward_norm_is_keyed_on_terminated_only():
    truncated, terminated = VectorRewardNorm(1, 0.99), VectorRewardNorm(1, 0.99)
    obs_norm = VectorObsNorm(1, (D,))
    for norm, terms in ((truncated, False), (terminated, True)):
        raw = np.zeros((1, D))
        infos = {"final_observation": np.array([raw[0]]), "_final_observation": np.array([True])}
        trial.normalize_transition(obs_norm, norm, raw, np.array([2.0]), np.array([False]), np.array([False]), {})
        trial.normalize_transition(obs_norm, norm, raw, np.array([1.0]), np.array([terms]), np.array([not terms]), infos)
    assert truncated.returns[0] == pytest.approx(0.99 * 2.0 + 1.0)
    assert terminated.returns[0] == pytest.approx(1.0)


def test_09_final_observation_is_normalized_before_the_reset_observation():
    obs_norm, reference = VectorObsNorm(1, (D,)), VectorObsNorm(1, (D,))
    rew_norm = VectorRewardNorm(1, 0.99)
    final, reset = np.full((1, D), 3.0), np.full((1, D), -7.0)
    infos = {"final_observation": np.array([final[0]]), "_final_observation": np.array([True])}
    _, next_obs, transition = trial.normalize_transition(obs_norm, rew_norm, reset, np.array([1.0]), np.array([False]),
                                                         np.array([True]), infos)
    first = reference._normalize_numpy(final, None, np.float32)
    second = reference._normalize_numpy(reset, None, np.float32)
    assert np.array_equal(transition, first) and np.array_equal(next_obs, second)


# --- 10. Normalizers -------------------------------------------------------------------------------------------------
def test_10_one_row_normalizers_match_the_reference_order_on_a_recorded_trace():
    rng = np.random.default_rng(1)
    obs_norm, rew_norm = VectorObsNorm(1, (D,)), VectorRewardNorm(1, 0.99)
    reference_obs, reference_rew = VectorObsNorm(1, (D,)), VectorRewardNorm(1, 0.99)
    for t in range(200):
        raw_obs = rng.normal(2.0, 5.0, (1, D))
        raw_reward = rng.normal(1.0, 3.0, 1)
        terms = np.array([t % 50 == 49])
        truncs = np.array([t % 70 == 69 and not terms[0]])
        infos = {}
        final = None
        if terms[0] or truncs[0]:
            final = rng.normal(2.0, 5.0, (1, D))
            infos = {"final_observation": np.array([final[0]]), "_final_observation": np.array([True])}
        reward, next_obs, transition = trial.normalize_transition(obs_norm, rew_norm, raw_obs, raw_reward, terms, truncs, infos)
        expected_reward = reference_rew._normalize_numpy(raw_reward, terms, np.float32)
        if final is None:
            expected_next = expected_transition = reference_obs._normalize_numpy(raw_obs, None, np.float32)
        else:
            expected_transition = reference_obs._normalize_numpy(final, None, np.float32)
            expected_next = reference_obs._normalize_numpy(raw_obs, None, np.float32)
        assert np.array_equal(reward, expected_reward)
        assert np.array_equal(transition, expected_transition) and np.array_equal(next_obs, expected_next)


# --- 11. Bound diagnostics -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("history", ARMS)
def test_11_first_order_xi_matches_measured_as_the_step_shrinks(history):
    agent, args = built(history)
    perturb(agent)
    learner = trial.StreamLearner(agent, args)
    learner.begin(observations(1))
    zero = torch.zeros((), device=DEVICE, dtype=torch.float64)
    reward = torch.tensor(0.7, device=DEVICE, dtype=torch.float64)
    for _ in range(4):
        x = observations(1)
        learner.step(x, x, natives(1), reward, zero, zero)
    diagnostics = trial.BoundDiagnostics(learner)
    x = observations(1)
    native = natives(1)
    before = [t.clone() for t in learner.state_tensors()]
    with torch.no_grad():
        first = diagnostics.first_order(x, native, reward, zero)
        delta = first["delta"]
        errors = []
        for factor in (1e-1, 1e-2, 1e-3):
            step = first["step"] * factor
            after = diagnostics.measured_delta(first, x, reward, zero, step=step)
            measured = (delta - after) / delta
            errors.append(abs((measured - first["xi"] * factor).item()) / factor)
    assert errors[-1] < 0.1 * max(1e-6, abs(first["xi"].item())) + 1e-5, errors
    assert errors[-1] <= errors[0] + 1e-9, errors
    for tensor, old in zip(learner.state_tensors(), before):
        assert torch.equal(tensor, old)


def test_11_logged_e_matches_direct_computation():
    agent, args = built("off")
    perturb(agent)
    learner = trial.StreamLearner(agent, args)
    x_t, x_next = observations(1), observations(1)
    learner.begin(x_t)
    diagnostics = trial.BoundDiagnostics(learner)
    zero = torch.zeros((), device=DEVICE, dtype=torch.float64)
    with torch.no_grad():
        first = diagnostics.first_order(x_next, natives(1), zero, zero)
    params = [p for _, p, _ in agent.critic.blocks()]
    here = torch.autograd.grad(agent.critic.tape(x_t)["y"].sum(), params)
    there = torch.autograd.grad(agent.critic.tape(x_next)["y"].sum(), params)
    largest = 0.0
    for (_, p, axis), g, g_next in zip(agent.critic.blocks(), here, there):
        v = g - args.gamma * g_next
        if axis == "row":
            v = v - (v * p).sum(1, keepdim=True) * p
        elif axis == "column":
            v = v - (v * p).sum(0, keepdim=True) * p
        largest = max(largest, v.abs().max().item())
    assert first["e_value"].item() == pytest.approx(largest, rel=1e-8)


def test_11_tangent_is_orthogonal_to_complex_rows():
    agent, _ = built("rtrl")
    blocks = [block for block in agent.critic.blocks() if block[2] == "complex"]
    p = blocks[0][1]
    projected = trial.tangent(blocks, [torch.randn_like(p)])[0]
    n = p.shape[0] // 2
    inner = (projected[:n] * p[:n]).sum(1) + (projected[n:] * p[n:]).sum(1)
    assert inner.abs().max().item() < 1e-12


def test_11_policy_change_equals_the_real_update_on_the_off_arm():
    """Exact there: the same step, moved for real, gives the same d log pi and KL as the save-and-restore measure."""
    agent, args = built("off")
    perturb(agent)
    learner = trial.StreamLearner(agent, args)
    x_t = observations(1)
    learner.begin(x_t)
    diagnostics = trial.BoundDiagnostics(learner)
    x_next, native = observations(1), natives(1)
    reward = torch.tensor(0.4, device=DEVICE, dtype=x_t.dtype)
    zero = torch.zeros_like(reward)
    with torch.no_grad():
        delta = learner.td_error(x_next, reward, zero)
        traces = [learner.decay * z + g for z, g in zip(learner.traces["actor"], learner.gradients(delta, native)["actor"])]
        d_logpi, kl = diagnostics.policy_change(delta, native, traces)
    y_old = agent.actor.tape(x_t)["y"].detach()
    learner.step(x_next, x_next, native, reward, zero, zero)
    y_new = agent.actor.tape(x_t)["y"].detach()
    old = Beta(*(F.softplus(y_old) + 1.0).chunk(2, dim=-1), validate_args=False)
    new = Beta(*(F.softplus(y_new) + 1.0).chunk(2, dim=-1), validate_args=False)
    assert_close(d_logpi, (new.log_prob(native) - old.log_prob(native)).sum(), 1e-10)
    assert_close(kl, torch.distributions.kl_divergence(old, new).sum(), 1e-10)
    assert d_logpi.abs().item() > 0.0 and kl.item() > 0.0


# --- 12. No side effects ---------------------------------------------------------------------------------------------
def fixed_transitions(count, dtype=torch.float64):
    torch.manual_seed(11)
    return [SimpleNamespace(x_next=observations(1, dtype), x_transition=observations(1, dtype), native=natives(1, dtype),
                            reward=0.3 * torch.randn((), device=DEVICE, dtype=dtype),
                            terminated=torch.tensor(float(t == 17), device=DEVICE, dtype=dtype),
                            done=torch.tensor(float(t in (9, 17)), device=DEVICE, dtype=dtype)) for t in range(count)]


@pytest.mark.parametrize("history", ARMS)
def test_12_diagnostics_leave_the_trajectory_bitwise_identical(history):
    states = []
    for diagnosing in (False, True):
        agent, args = built(history, dtype=torch.float32)
        learner = trial.StreamLearner(agent, args)
        transitions = fixed_transitions(30, torch.float32)
        torch.manual_seed(77)
        learner.begin(observations(1, torch.float32))
        diagnostics = trial.BoundDiagnostics(learner)
        rng_before = torch.cuda.get_rng_state()
        for item in transitions:
            if diagnosing:
                diagnostics.measure(item.x_transition, item.native, item.reward, item.terminated)
            learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done)
        assert torch.equal(rng_before, torch.cuda.get_rng_state())
        if diagnosing:
            assert all(torch.isfinite(value) for value in diagnostics.flush().values())
        states.append([t.clone() for t in learner.state_tensors()])
    for left, right in zip(*states):
        assert torch.equal(left, right)


@pytest.mark.parametrize("history", ARMS)
def test_12_diagnostics_leave_the_captured_production_path_bitwise_identical(history):
    states = []
    for diagnosing in (False, True):
        agent, args = built(history, dtype=torch.float32)
        learner = trial.StreamLearner(agent, args)
        runner = trial.StepRunner(learner, "captured", 64)
        transitions = fixed_transitions(30, torch.float32)
        torch.manual_seed(77)
        runner.begin(observations(1, torch.float32).cpu().numpy())
        diagnostics = trial.BoundDiagnostics(learner)
        for item in transitions:
            staged(runner, item)
            if diagnosing:
                diagnostics.measure(item.x_transition, item.native, item.reward, item.terminated)
            runner.step()
        states.append([t.clone() for t in learner.state_tensors()])
    for left, right in zip(*states):
        assert torch.equal(left, right)


# --- 13. Compile -----------------------------------------------------------------------------------------------------
def staged(runner, item):
    runner.stage(item.x_next[0].cpu().numpy(), item.x_transition[0].cpu().numpy(), item.native[0].cpu().numpy(),
                 item.reward.item(), item.terminated.item(), item.done.item())


@pytest.mark.parametrize("history", ARMS)
def test_13_captured_graph_agrees_with_eager_in_fp64(history):
    results = []
    logits = []
    for mode in ("eager", "captured"):
        agent, args = built(history)
        learner = trial.StreamLearner(agent, args)
        runner = trial.StepRunner(learner, mode, 64)
        transitions = fixed_transitions(30)
        torch.manual_seed(77)
        runner.begin(observations(1).cpu().numpy())
        seen = []
        for item in transitions:
            staged(runner, item)
            seen.append(runner.step().copy())
        results.append([t.clone() for t in learner.state_tensors()])
        logits.append(np.concatenate(seen))
        assert runner.ring_index.item() == 30
    for left, right in zip(*results):
        assert_close(left, right, 1e-9)
    assert np.abs(logits[0] - logits[1]).max() < 1e-9


@pytest.mark.parametrize("mode", ("eager", "captured"))
@pytest.mark.parametrize("history", ARMS)
def test_13_ring_rows_equal_independently_recorded_values(history, mode):
    """Every ring column, against the eager learner's own quantities at that step: an all-zero ring cannot pass."""
    transitions = fixed_transitions(30)
    agent, args = built(history)
    learner = trial.StreamLearner(agent, args)
    torch.manual_seed(77)
    start = observations(1)
    learner.begin(start)
    expected = []
    for item in transitions:
        seen = {}

        def observer(delta, steps, traces):
            seen.update(delta=delta.clone(), critic=steps["critic"].clone(), actor=steps["actor"].clone(),
                        l1_critic=sum(z.abs().sum() for z in traces["critic"]),
                        l1_actor=sum(z.abs().sum() for z in traces["actor"]))

        value = learner.tapes["critic"]["y"].sum().clone()
        logits, _ = learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done,
                                 observer=observer)
        shares = []
        for label in ("critic", "actor"):
            tape, net = learner.tapes[label], learner.nets[label]
            shares.append(torch.zeros(()).to(value) if net.rtu is None
                          else (net.rtu.gate.abs() * tape["read_unit"].norm() / tape["direction_norm"]).sum())
        expected.append(torch.cat((torch.stack((seen["delta"], item.reward, seen["critic"], seen["actor"], seen["l1_critic"],
                                                seen["l1_actor"], shares[0], shares[1], value)), logits.flatten())))
    expected = torch.stack(expected)
    agent, args = built(history)
    runner = trial.StepRunner(trial.StreamLearner(agent, args), mode, 64)
    runner.begin(start.cpu().numpy())
    for item in transitions:
        staged(runner, item)
        runner.step()
    assert_close(runner.ring[:30], expected, 1e-9)
    assert torch.count_nonzero(runner.ring[30:]).item() == 0
    assert expected[:, 0].unique().numel() == 30, "deltas must be distinct or row order is untested"


@pytest.mark.parametrize("history", ARMS)
def test_13_value_column_does_not_change_the_trajectory(history):
    """The step without any metric row, composed from its parts, against the real step: bitwise."""
    states = []
    transitions = fixed_transitions(30, torch.float32)
    for bare in (True, False):
        agent, args = built(history, dtype=torch.float32)
        learner = trial.StreamLearner(agent, args)
        torch.manual_seed(77)
        learner.begin(observations(1, torch.float32))
        for item in transitions:
            if bare:
                with torch.no_grad():
                    delta = learner.td_error(item.x_transition, item.reward, item.terminated)
                    learner.accumulate(learner.gradients(delta, item.native))
                    steps = {label: trial.obgd_step(delta, learner.traces[label], args.alpha, learner.kappa[label])[0]
                             for label in trial.LABELS}
                    learner.apply(delta, steps)
                    learner.advance(item.x_next, item.done)
            else:
                learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done)
        states.append([t.clone() for t in learner.state_tensors()])
    for left, right in zip(*states):
        assert torch.equal(left, right)


@pytest.mark.parametrize("history", ARMS)
def test_13_staged_fields_reach_the_learner_in_order(history):
    """The pinned packing against a direct call: eager FP64, bitwise, with every field distinct at a boundary."""
    states = []
    transitions = fixed_transitions(30)
    for direct in (True, False):
        agent, args = built(history)
        learner = trial.StreamLearner(agent, args)
        torch.manual_seed(77)
        start = observations(1)
        if direct:
            learner.begin(start)
            for item in transitions:
                learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done)
        else:
            runner = trial.StepRunner(learner, "eager", 64)
            runner.begin(start.cpu().numpy())
            for item in transitions:
                staged(runner, item)
                runner.step()
        states.append([t.clone() for t in learner.state_tensors()])
    for left, right in zip(*states):
        assert torch.equal(left, right)


def test_13_captured_mode_really_replays_a_graph():
    agent, args = built("off", dtype=torch.float32)
    runner = trial.StepRunner(trial.StreamLearner(agent, args), "captured", 8)
    assert runner._graph is not None
    assert trial.StepRunner(trial.StreamLearner(agent, args), "eager", 8)._graph is None


@pytest.mark.parametrize("history", ARMS)
def test_13_capture_leaves_no_trace_in_learner_state(history):
    agent, args = built(history, dtype=torch.float32)
    learner = trial.StreamLearner(agent, args)
    before = [t.clone() for t in learner.state_tensors()]
    trial.StepRunner(learner, "captured", 8)
    for tensor, old in zip(learner.state_tensors(), before):
        assert torch.equal(tensor, old)


# --- 14. RTU credit --------------------------------------------------------------------------------------------------
def run_recurrence(net, encoded_hidden, live_flags):
    """z and influence over a sequence at frozen parameters, through the trainer's own step functions."""
    like = encoded_hidden
    influence = net.zero_influence(like)
    z_re, z_im = like.new_zeros((1, UNITS)), like.new_zeros((1, UNITS))
    for t, row in enumerate(encoded_hidden):
        live = like.new_full((1, 1), live_flags[t])
        tape = net.tape(row[None], z_re, z_im, live)
        influence = trial.advance_influence(net.rtu, tape, influence, live)
        z_re, z_im = tape["z_re"], tape["z_im"]
    return z_re, z_im, influence


LIVE = (1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)


def test_14_influence_matches_finite_differences_through_time_across_a_reset():
    agent, _ = built("rtrl")
    perturb(agent)
    net = agent.critic
    x = observations(len(LIVE))
    eps = 1e-6
    with torch.no_grad():
        _, _, influence = run_recurrence(net, x, LIVE)
        q_re, q_im, nu_re, nu_im, omega_re, omega_im = influence

        def difference(parameter, index):
            original = parameter[index].clone()
            parameter[index] = original + eps
            plus_re, plus_im, _ = run_recurrence(net, x, LIVE)
            parameter[index] = original - eps
            minus_re, minus_im, _ = run_recurrence(net, x, LIVE)
            parameter[index] = original
            return (plus_re - minus_re) / (2 * eps), (plus_im - minus_im) / (2 * eps)

        rtu = net.rtu
        for unit in range(UNITS):
            d_re, d_im = difference(rtu.nu_log, unit)
            assert abs(d_re[0, unit].item() - nu_re[0, unit].item()) < 1e-6
            assert abs(d_im[0, unit].item() - nu_im[0, unit].item()) < 1e-6
            d_re, d_im = difference(rtu.omega_log, unit)
            assert abs(d_re[0, unit].item() - omega_re[0, unit].item()) < 1e-6
            assert abs(d_im[0, unit].item() - omega_im[0, unit].item()) < 1e-6
            for column in range(INPUT):
                d_re, d_im = difference(rtu.inject[0].weight, (unit, column))
                assert abs(d_re[0, unit].item() - q_re[0, unit, column].item()) < 1e-6
                assert abs(d_im[0, unit].item() - q_im[0, unit, column].item()) < 1e-6
                d_re, d_im = difference(rtu.inject[0].weight, (UNITS + unit, column))
                assert abs(d_re[0, unit].item() + q_im[0, unit, column].item()) < 1e-6
                assert abs(d_im[0, unit].item() - q_re[0, unit, column].item()) < 1e-6


def test_14_influence_is_not_blind_to_the_reset():
    """Guards the above: a cut at step 4 of 12 must remove history that a live run keeps."""
    agent, _ = built("rtrl")
    perturb(agent)
    x = observations(len(LIVE))
    with torch.no_grad():
        _, _, cut = run_recurrence(agent.critic, x, LIVE)
        _, _, whole = run_recurrence(agent.critic, x, (1.0,) * len(LIVE))
    assert (cut[0] - whole[0]).abs().max().item() > 0.0


def test_14_influence_matches_v4_track_at_frozen_parameters():
    agent, _ = built("rtrl")
    perturb(agent)
    length = len(LIVE)
    twin = v4_twin(agent, "rtrl", length)
    x = observations(length)
    live = torch.tensor(LIVE, device=DEVICE, dtype=x.dtype)[:, None]
    zero = torch.zeros(1, UNITS, device=DEVICE, dtype=x.dtype)
    with torch.no_grad():
        for label in ("critic", "actor"):
            trunk = getattr(twin, label)
            net = getattr(agent, label)
            trunk.rtu.track(trunk.hidden(x)[:, None], live, zero, zero)
            influence = net.zero_influence(x)
            z_re, z_im = zero, zero
            for t in range(length):
                step_live = live[t][None]
                tape = net.tape(x[t][None], z_re, z_im, step_live)
                influence = trial.advance_influence(net.rtu, tape, influence, step_live)
                z_re, z_im = tape["z_re"], tape["z_im"]
                rtu = trunk.rtu
                assert_close(z_re, rtu.z_re[t], 1e-10)
                assert_close(z_im, rtu.z_im[t], 1e-10)
                for mine, theirs in zip(influence, (rtu.q_re, rtu.q_im, rtu.nu_re, rtu.nu_im, rtu.omega_re, rtu.omega_im)):
                    assert_close(mine, theirs[t], 1e-10)


@pytest.mark.parametrize("label", ("critic", "actor"))
def test_14_recurrent_vjp_matches_autograd_through_v4s_credit(label):
    """Including `project` and `first` one-step: V4's phantom gives the autograd, the trial's tape the hand result."""
    agent, _ = built("rtrl")
    perturb(agent)
    length = len(LIVE)
    twin = v4_twin(agent, "rtrl", length)
    x = observations(length)
    live = torch.tensor(LIVE, device=DEVICE, dtype=x.dtype)[:, None]
    zero = torch.zeros(1, UNITS, device=DEVICE, dtype=x.dtype)
    trunk, net = getattr(twin, label), getattr(agent, label)
    with torch.no_grad():
        trunk.rtu.track(trunk.hidden(x)[:, None], live, zero, zero)
    influence = net.zero_influence(x)
    z_re, z_im = zero, zero
    names = [name for name, *_ in net.blocks()]
    lookup = dict(trunk.named_parameters())
    for t in range(length):
        step_live = live[t][None]
        with torch.no_grad():
            tape = net.tape(x[t][None], z_re, z_im, step_live)
            influence = trial.advance_influence(net.rtu, tape, influence, step_live)
            z_re, z_im = tape["z_re"], tape["z_im"]
            q = torch.randn_like(tape["y"])
            hand = by_name(net, net.vjp(tape, influence, q))
        y = trunk(x[t][None], torch.as_tensor([t], device=DEVICE))
        grads = torch.autograd.grad((y * q).sum(), [lookup[n] for n in names], allow_unused=True)
        for name, reference in zip(names, grads):
            reference = torch.zeros_like(hand[name]) if reference is None else reference
            assert_close(hand[name], reference, 1e-9)


def test_14_one_step_project_credit_ignores_history():
    """`project` credit depends on the current state's cotangent only: clearing the influence leaves it unchanged."""
    agent, _ = built("rtrl")
    perturb(agent)
    net = agent.critic
    x = observations(6)
    with torch.no_grad():
        _, _, influence = run_recurrence(net, x[:5], (1.0,) * 5)
        zero = x.new_zeros((1, UNITS))
        one = x.new_ones((1, 1))
        tape = net.tape(x[5][None], zero, zero, one)
        q = torch.ones_like(tape["y"])
        carried = by_name(net, net.vjp(tape, influence, q))
        cleared = by_name(net, net.vjp(tape, net.zero_influence(x), q))
    assert torch.equal(carried["rtu.project.0.weight"], cleared["rtu.project.0.weight"])
    assert not torch.equal(carried["rtu.inject.0.weight"], cleared["rtu.inject.0.weight"])


# --- 15. Configuration -----------------------------------------------------------------------------------------------
def test_15_defaults_pin_the_papers_constants_and_the_contract():
    args = trial.Args()
    assert (args.trace_lambda, args.entropy_tau, args.kappa_value, args.kappa_policy) == (0.8, 0.01, 2.0, 3.0)
    assert (args.alpha, args.gamma, args.seed, args.env_id) == (1.0, 0.99, 1, "HalfCheetah-v4")
    assert args.num_envs == 1 and args.compile and args.compile_mode == "reduce-overhead" and args.env_threads == 2
    obs_norm, rew_norm = VectorObsNorm(1, (D,)), VectorRewardNorm(1, args.gamma)
    assert (obs_norm.clip, obs_norm.epsilon, rew_norm.clip, rew_norm.epsilon) == (10.0, 1e-8, 10.0, 1e-8)
    gate, up = torch.tensor([-3.0, 0.5, 9.0]), torch.tensor([-40.0, 2.0, 70.0])
    phi, _, _ = trial.situ_glu_partials(gate, up)
    expected = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate) * 25.0 * torch.tanh(up / 25.0)
    assert torch.allclose(phi, expected)


@pytest.mark.parametrize("change", (dict(num_envs=16), dict(num_envs=2), dict(history="onestep"),
                                    dict(recurrent_heads="neither"), dict(compile_mode="max-autotune"), dict(cuda=False)))
def test_15_invalid_configurations_are_rejected(change):
    with pytest.raises(ValueError):
        trial.validate_args(trial.Args(**change))


def test_15_nonfinite_parameters_raise():
    agent, _ = built("off", dtype=torch.float32)
    trial.assert_finite_parameters(agent)
    with torch.no_grad():
        agent.critic.head[0].bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        trial.assert_finite_parameters(agent)


def scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    accumulator = EventAccumulator(str(run_dir))
    accumulator.Reload()
    return accumulator.Tags()["scalars"], accumulator


@pytest.mark.parametrize("history, compile_flag, limit", (("off", True, 0.0), ("rtrl", True, 0.0), ("off", False, 4.0)),
                         ids=("off_captured", "rtrl_captured", "off_eager_mid_run"))
def test_15_wall_limit_exits_cleanly_with_logs_flushed(history, compile_flag, limit, tmp_path, monkeypatch):
    """The production path, FP32 and all, stopped by the limit; logs go to a throwaway directory, not `runs/`."""
    monkeypatch.chdir(tmp_path)
    args = trial.Args(history=history, compile=compile_flag, exp_name="wall", total_timesteps=10 ** 9,
                      wall_limit_s=limit, log_interval_steps=64,
                      diag_interval_steps=64, diag_window=4, rtu_units=UNITS, rtu_input_dim=INPUT)
    trial.main(args)  # Returning is the exit-0 path: no raise, no sys.exit.
    runs = list((tmp_path / "runs").iterdir())
    assert len(runs) == 1
    tags, _ = scalars(runs[0])
    assert "timing/setup_s" in tags and "timing/compile_s" in tags
    assert (runs[0] / "final_state.pt").exists(), "the wall-limit exit saves too"
    if limit:
        assert "charts/SPS" in tags, "the partial interval reached the log before exit"


def test_15_short_run_logs_the_design_metrics(tmp_path, monkeypatch):
    """Every section 2.5 metric appears in the production captured path, and two intervals each hold a diagnostic window."""
    monkeypatch.chdir(tmp_path)
    args = trial.Args(history="rtrl", exp_name="metrics", total_timesteps=256, log_interval_steps=128,
                      diag_interval_steps=128, diag_window=8, rtu_units=UNITS, rtu_input_dim=INPUT)
    trial.main(args)
    tags, accumulator = scalars(next((tmp_path / "runs").iterdir()))
    for name in ("stream/delta_abs_p50", "stream/delta_mean", "stream/value_mean", "stream/value_max",
                 "bound/policy_dlogpi_abs_p50", "bound/policy_kl_p99", "bound/policy_dlogpi_along_delta_mean",
                 "timing/compile_s", "stream/reward_std", "stream/reward_norm_std", "stream/unclipped_frac_critic",
                 "stream/unclipped_frac_actor", "bound/xi_first_order_p50", "bound/xi_measured_p99", "bound/e_value_max",
                 "bound/e_policy_p50", "bound/delta_sign_flip_frac", "scale/critic_gain_mean", "scale/actor_bias_abs_mean",
                 "policy/alpha_p50", "policy/beta_p90", "losses/entropy", "budget/critic_head_share", "budget/actor_radial_share",
                 "rtu/critic_gate", "rtu/actor_branch_share", "timing/env_s", "timing/rollout_s", "timing/update_s",
                 "charts/SPS"):
        assert name in tags, name
    assert accumulator.Scalars("charts/SPS")[-1].step == 256


def test_15_real_time_limit_truncation_passes_through_the_production_path(tmp_path, monkeypatch):
    """One HalfCheetah episode end in the captured FP32 path: the return is logged at the 1000-step truncation."""
    monkeypatch.chdir(tmp_path)
    trial.main(trial.Args(exp_name="episode", total_timesteps=1024, log_interval_steps=512, diag_interval_steps=0))
    _, accumulator = scalars(next((tmp_path / "runs").iterdir()))
    assert [event.step for event in accumulator.Scalars("charts/episodic_length")] == [1000]


class ScriptedEnv:
    """Scripted vector env: distinct raw values each step, a truncation and a termination whose final obs differ."""

    def __init__(self, truncate_at=5, terminate_at=11):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (D,))
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (A,))
        self.truncate_at, self.terminate_at = truncate_at, terminate_at
        self.t, self.actions, self.reset_seeds, self.script = 0, [], [], []
        self.rng = np.random.default_rng(9)

    def _obs(self):
        return self.rng.normal(1.0, 3.0, (1, D))

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        self.first = self._obs()
        return self.first.copy(), {}

    def step(self, action):
        self.actions.append(np.array(action, copy=True))
        t, self.t = self.t, self.t + 1
        obs, reward = self._obs(), self.rng.normal(0.5, 2.0, 1)
        terms, truncs = np.array([t == self.terminate_at]), np.array([t == self.truncate_at])
        infos, final = {}, None
        if terms[0] or truncs[0]:
            final = self._obs()
            infos = {"final_observation": np.array([final[0]]), "_final_observation": np.array([True]),
                     "final_info": [{"episode": {"r": np.array([float(t)]), "l": np.array([t + 1])}}]}
        self.script.append((obs.copy(), reward.copy(), terms.copy(), truncs.copy(), None if final is None else final.copy()))
        return obs, reward, terms, truncs, infos

    def close(self):
        pass


@pytest.mark.parametrize("history, compile_flag", (("off", False), ("rtrl", True)), ids=("off_eager", "rtrl_captured"))
def test_15_main_stages_the_scripted_values(history, compile_flag, tmp_path, monkeypatch):
    """What main() passes to `stage`, field by field, against normalizers replayed on the script through their reference path."""
    monkeypatch.chdir(tmp_path)
    env = ScriptedEnv()
    monkeypatch.setattr(trial, "make_training_env", lambda args, run_name: env)
    staged_values, sampled = [], []
    original_stage = trial.StepRunner.stage

    def record_stage(self, *fields):
        staged_values.append([np.array(field, copy=True) for field in fields])
        original_stage(self, *fields)

    monkeypatch.setattr(trial.StepRunner, "stage", record_stage)
    original_sampler = trial.make_beta_sampler

    def recording_sampler(*a, **k):
        head = original_sampler(*a, **k)

        def sample(logits, rng):
            native, action = head(logits, rng)
            sampled.append((logits.copy(), native.copy(), action.copy()))
            return native, action

        return sample

    monkeypatch.setattr(trial, "make_beta_sampler", recording_sampler)
    steps = 16
    trial.main(trial.Args(history=history, compile=compile_flag, exp_name="scripted", total_timesteps=steps,
                          log_interval_steps=8, diag_interval_steps=8, diag_window=2, rtu_units=UNITS, rtu_input_dim=INPUT))
    assert len(staged_values) == steps and env.reset_seeds == [1]

    obs_norm, rew_norm = VectorObsNorm(1, (D,)), VectorRewardNorm(1, 0.99)
    obs_norm._normalize_numpy(env.first, None, np.float32)
    for t, (fields, script) in enumerate(zip(staged_values, env.script)):
        x_next, x_transition, native, reward, terminated, done = fields
        raw_obs, raw_reward, terms, truncs, final = script
        expected_reward = rew_norm._normalize_numpy(raw_reward, terms, np.float32)
        expected_transition = obs_norm._normalize_numpy(raw_obs if final is None else final, None, np.float32)
        expected_next = expected_transition if final is None else obs_norm._normalize_numpy(raw_obs, None, np.float32)
        assert np.array_equal(x_next, expected_next[0]), t
        assert np.array_equal(x_transition, expected_transition[0]), t
        assert reward == expected_reward[0], t
        assert float(terminated) == float(terms[0]), t
        assert float(done) == float(terms[0] or truncs[0]), t
        assert np.array_equal(native, sampled[t][1][0]), t
        assert np.array_equal(env.actions[t].reshape(1, A), sampled[t][2]), t
    # The scripted boundaries really separate the fields a swap would confuse.
    assert float(staged_values[5][4]) == 0.0 and float(staged_values[5][5]) == 1.0
    assert float(staged_values[11][4]) == 1.0 and float(staged_values[11][5]) == 1.0
    assert not np.array_equal(staged_values[5][0], staged_values[5][1])
    # The stream is default_rng(seed), and consecutive logits come from a learning actor.
    replay = original_sampler(1, A, -np.ones(A, dtype=np.float32), np.ones(A, dtype=np.float32))
    rng = np.random.default_rng(1)
    for logits, native, action in sampled:
        replay_native, replay_action = replay(logits, rng)
        assert np.array_equal(replay_native, native) and np.array_equal(replay_action, action)
    assert not np.array_equal(sampled[0][0], sampled[1][0])

    # Saved state: what the run ended with, on the fake env's exact step count.
    saved = torch.load(next((tmp_path / "runs").iterdir()) / "final_state.pt", weights_only=False)
    assert saved["global_step"] == steps
    assert np.array_equal(saved["obs_norm"]["means"], obs_norm.means)
    assert np.array_equal(saved["obs_norm"]["counts"], obs_norm.counts)
    assert np.array_equal(saved["reward_norm"]["variances"], rew_norm.variances)
    assert np.array_equal(saved["reward_norm"]["returns"], rew_norm.returns)
    fresh = trial.Agent(spaces(), trial_args(history))
    fresh.actor.load_state_dict(saved["actor"])
    fresh.critic.load_state_dict(saved["critic"])
    final_y = fresh.actor.to(DEVICE).tape(torch.as_tensor(staged_values[-1][0][None], device=DEVICE),
                                          *((torch.zeros(1, UNITS, device=DEVICE),) * 2 + (torch.ones(1, 1, device=DEVICE),)
                                            if history == "rtrl" else ()))["y"]
    assert torch.isfinite(final_y).all()
    moved = not torch.equal(saved["actor"]["head.0.bias"], torch.zeros_like(saved["actor"]["head.0.bias"]))
    assert moved, "the saved weights are trained ones"


def test_15_diag_default_is_the_reviewed_cadence():
    assert trial.Args().diag_interval_steps == 131072


# --- 16. Entropy -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_16_hand_entropy_term_matches_autograd_of_beta_entropy(sign):
    y = (6.0 * torch.randn(16, 2 * A, device=DEVICE, dtype=torch.float64)).requires_grad_()
    native = natives(16)
    alpha, beta = (F.softplus(y) + 1.0).chunk(2, dim=-1)
    distribution = Beta(alpha, beta, validate_args=False)
    objective = (distribution.log_prob(native) + 0.01 * sign * distribution.entropy()).sum()
    reference, = torch.autograd.grad(objective, y)
    hand = trial.actor_cotangent(y.detach(), native, 0.01, torch.tensor(sign).to(y))
    assert_close(hand, reference)


@pytest.mark.parametrize("dtype, tolerance", ((torch.float64, 1e-9), (torch.float32, 3e-5)))
def test_16_graph_trigamma_matches_torch(dtype, tolerance):
    x = torch.logspace(0.0, 4.0, 4001, dtype=dtype, device=DEVICE)
    reference = torch.polygamma(1, x.double())
    assert (trial.trigamma_shifted(x).double() - reference).abs().max().item() <= tolerance


def test_16_trace_uses_sign_of_this_steps_delta():
    """The actor's first trace carries tau sign(delta_t) H, with delta from the step that adds it."""
    agent, args = built("off")
    perturb(agent)
    for reward_value in (-50.0, 50.0):
        learner = trial.StreamLearner(agent, args)
        x_t, x_next = observations(1), observations(1)
        learner.begin(x_t)
        native = natives(1)
        reward = torch.tensor(reward_value, device=DEVICE, dtype=x_t.dtype)
        zero = torch.zeros_like(reward)
        seen = {}

        def observer(delta, steps, traces):
            seen["delta"] = delta.clone()
            seen["trace"] = [z.clone() for z in traces["actor"]]

        learner.step(x_next, x_next, native, reward, zero, zero, apply_updates=False, observer=observer)
        assert np.sign(seen["delta"].item()) == np.sign(reward_value)
        y = agent.actor.tape(x_t)["y"]
        alpha, beta = (F.softplus(y) + 1.0).chunk(2, dim=-1)
        distribution = Beta(alpha, beta, validate_args=False)
        objective = (distribution.log_prob(native) + args.entropy_tau * np.sign(reward_value) * distribution.entropy()).sum()
        reference = torch.autograd.grad(objective, [p for _, p, _ in agent.actor.blocks()])
        for value, expected in zip(seen["trace"], reference):
            assert_close(value, expected)


# --- 17. Trainer order -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("history", ARMS)
def test_17_delta_uses_old_weights_next_tape_and_logits_use_new_weights(history):
    agent, args = built(history)
    perturb(agent)
    reference, _ = built(history)
    with torch.no_grad():
        own = dict(agent.named_parameters())
        for name, parameter in reference.named_parameters():
            parameter.copy_(own[name])
    learner = trial.StreamLearner(agent, args)
    x_t = observations(1)
    learner.begin(x_t)
    z_critic = learner.committed("critic")
    z_actor = learner.committed("actor")
    one = x_t.new_ones((1, 1))

    def evaluate(net, x, state, live=one):
        return net.tape(x) if net.rtu is None else net.tape(x, state[0], state[1], live)

    for item in fixed_transitions(12):
        z_critic = None if z_critic is None else (z_critic[0].clone(), z_critic[1].clone())
        z_actor = None if z_actor is None else (z_actor[0].clone(), z_actor[1].clone())
        with torch.no_grad():
            value_here = learner.tapes["critic"]["y"].sum().clone()
            # Forward at x_t under w_t, independently of the tape.
            if history == "off":
                assert_close(evaluate(reference.critic, x_t, None)["y"].sum(), value_here, 1e-12)
            value_next = evaluate(reference.critic, item.x_transition, z_critic)["y"].sum()
        seen = {}

        def observer(delta, steps, traces):
            seen["delta"] = delta.clone()

        learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done, observer=observer)
        expected = item.reward + args.gamma * (1.0 - item.terminated) * value_next - value_here
        assert_close(seen["delta"], expected, 1e-12)
        live = (1.0 - item.done).reshape(1, 1)
        with torch.no_grad():
            before = dict(reference.named_parameters())
            assert any(not torch.equal(parameter, before[name]) for name, parameter in agent.named_parameters())
            value_new = evaluate(agent.critic, item.x_next, z_critic, live)
            actor_new = evaluate(agent.actor, item.x_next, z_actor, live)
            # The next tape was made under updated weights, and the sampler reads the updated actor's logits.
            assert_close(learner.tapes["critic"]["y"], value_new["y"], 1e-12)
            assert_close(learner.tapes["actor"]["y"], actor_new["y"], 1e-12)
            own = dict(agent.named_parameters())
            for name, parameter in reference.named_parameters():
                parameter.copy_(own[name])
        z_critic, z_actor = learner.committed("critic"), learner.committed("actor")
        x_t = item.x_next
