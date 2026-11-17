"""Contract tests for the SepClip stream ablations: S0 parity, lambda 0, constant-step SGD, boundaries, divergence."""
import importlib
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_sepclip_stream_ablate_v1 as trial
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
D, A = 17, 6
DEVICE = "cuda"
LABELS = ("critic", "actor")
ARMS = {"s0": dict(), "noelig": dict(trace_lambda=0.0), "noobgd": dict(step_rule="sgd"),
        "neither": dict(trace_lambda=0.0, step_rule="sgd")}
ABLATIONS = ("noelig", "noobgd", "neither")
NO_TRACE = ("noelig", "neither")
SGD = ("noobgd", "neither")


@pytest.fixture(autouse=True)
def seeded():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(5)
    np.random.seed(5)


def spaces():
    return SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                           single_action_space=gym.spaces.Box(-1.0, 1.0, (A,)))


def built(arm="s0", dtype=torch.float64, seed=1, move=True):
    torch.manual_seed(seed)
    args = trial.validate_args(trial.Args(compile=False, **ARMS[arm]))
    agent = trial.Agent(spaces()).to(DEVICE, dtype=dtype)
    agent.normalize_matrices()
    if move:  # Away from init, so that the gate, the head and every block carry credit.
        with torch.no_grad():
            for parameter in agent.parameters():
                if parameter.requires_grad:
                    parameter.add_(2e-2 * torch.randn_like(parameter))
        agent.normalize_matrices()
    return agent, args, trial.StreamLearner(agent, args)


def observation(dtype=torch.float64):
    return torch.randn(1, D, device=DEVICE, dtype=dtype)


def native_action(dtype=torch.float64):
    return torch.rand(1, A, device=DEVICE, dtype=dtype) * 0.8 + 0.1


def scalar(value, like):
    return torch.as_tensor(value, device=DEVICE, dtype=like.dtype)


def transitions(count, dtype=torch.float64, boundaries=(9, 17)):
    torch.manual_seed(11)
    return [SimpleNamespace(x_next=observation(dtype), x_transition=observation(dtype), native=native_action(dtype),
                            reward=0.3 * torch.randn((), device=DEVICE, dtype=dtype),
                            terminated=torch.tensor(float(t == boundaries[1]), device=DEVICE, dtype=dtype),
                            done=torch.tensor(float(t in boundaries), device=DEVICE, dtype=dtype))
            for t in range(count)]


def advance(learner, item, **kwargs):
    return learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done, **kwargs)


def staged(runner, item):
    runner.stage(item.x_next[0].cpu().numpy(), item.x_transition[0].cpu().numpy(), item.native[0].cpu().numpy(),
                 item.reward.item(), item.terminated.item(), item.done.item())


def reference_gradients(learner, x, native, delta, tau):
    """Autograd, on the forward alone: V(x) for the critic; log pi + tau sign(delta) H for the actor."""
    with torch.enable_grad():
        critic = learner.nets["critic"].tape(x)["y"].sum()
        grad_critic = torch.autograd.grad(critic, learner.params["critic"])
        alpha, beta = trial.beta_concentrations(learner.nets["actor"].tape(x)["y"])
        dist = Beta(alpha, beta, validate_args=False)
        actor = dist.log_prob(native).sum() + tau * torch.sign(delta) * dist.entropy().sum()
        grad_actor = torch.autograd.grad(actor, learner.params["actor"])
    return {"critic": grad_critic, "actor": grad_actor}


def retracted(net, moved):
    """Independent of `retract`: unit L2 per row or column, by the block's declared axis."""
    out = []
    for (_, _, axis), value in zip(net.blocks(), moved):
        if axis is None:
            out.append(value)
        else:
            out.append(value / torch.linalg.vector_norm(value, dim=1 if axis == "row" else 0, keepdim=True))
    return out


def assert_tuple_close(left, right, tolerance=1e-10):
    for a, b in zip(left, right, strict=True):
        assert (a - b).abs().max().item() <= tolerance * max(1.0, b.abs().max().item())


# --- Flags ------------------------------------------------------------------------------------------------------------
def test_defaults_are_s0_and_the_prechosen_constants():
    args = trial.Args()
    assert (args.step_rule, args.trace_lambda, args.entropy_tau, args.alpha) == ("obgd", 0.8, 0.01, 1.0)
    assert (args.sgd_alpha_value, args.sgd_alpha_policy) == (0.00073, 0.00018)
    assert (args.kappa_value, args.kappa_policy, args.gamma, args.num_envs) == (2.0, 3.0, 0.99, 1)
    assert args.history == "off" and args.env_id == "HalfCheetah-v4"


@pytest.mark.parametrize("bad", (dict(history="rtrl"), dict(step_rule="adam"), dict(trace_lambda=-0.1),
                                 dict(trace_lambda=1.1), dict(sgd_alpha_value=0.0), dict(sgd_alpha_policy=-1.0)))
def test_invalid_configurations_are_rejected(bad):
    with pytest.raises(ValueError):
        trial.validate_args(trial.Args(**bad))


def test_recurrent_path_is_gone():
    assert not hasattr(trial, "RecurrentTraceUnit")
    assert not hasattr(trial.Args(), "recurrent_heads")


# --- Parity with stream v1 --------------------------------------------------------------------------------------------
def run_production_path(module, args, agent, steps=1500):
    """Compiled init, captured FP32, one sampler stream, boundaries at both kinds; returns the whole visible state."""
    torch.compile(agent.normalize_matrices, fullgraph=True, options={"triton.cudagraphs": False})()
    learner = module.StreamLearner(agent, args)
    runner = module.StepRunner(learner, "captured", 2048)
    rng, stream = np.random.default_rng(3), np.random.default_rng(1)
    x = np.zeros((1, D), dtype=np.float32)
    logits = runner.begin(x)
    head = module.make_beta_sampler(1, A, -np.ones(A, dtype=np.float32), np.ones(A, dtype=np.float32))
    seen = []
    for t in range(steps):
        native, _ = head(logits, stream)
        x = (0.95 * x + 0.3 * rng.standard_normal((1, D))).astype(np.float32)
        final = (x + 0.1).astype(np.float32)
        truncated, terminated = t % 400 == 399, t % 700 == 699
        done = truncated or terminated
        runner.stage(x[0], (final if truncated else x)[0], native[0], float(0.02 * rng.standard_normal()),
                     float(terminated), float(done))
        logits = runner.step()
        seen.append(logits.copy())
    return learner, np.concatenate(seen)


def test_obgd_at_lambda_08_is_bitwise_identical_to_stream_v1_off():
    v1 = importlib.import_module("cleanrl.ppo_continuous_action_sepclip_stream_ac_v1")
    torch.manual_seed(1)
    args_v1 = v1.Args(history="off")
    agent_v1 = v1.Agent(spaces(), args_v1).cuda()
    frozen, logits_v1 = run_production_path(v1, args_v1, agent_v1)
    torch.manual_seed(1)
    args = trial.validate_args(trial.Args())
    ablate, logits = run_production_path(trial, args, trial.Agent(spaces()).cuda())
    assert np.array_equal(logits, logits_v1) and np.isfinite(logits).all()
    for label in LABELS:
        for name, ours, theirs in zip([n for n, *_ in ablate.nets[label].blocks()], ablate.params[label],
                                      frozen.params[label], strict=True):
            assert torch.equal(ours, theirs), name
        for ours, theirs in zip(ablate.traces[label], frozen.traces[label], strict=True):
            assert torch.equal(ours, theirs)
        assert ablate.tapes[label].keys() == frozen.tapes[label].keys()
        for key, value in ablate.tapes[label].items():
            assert torch.equal(value, frozen.tapes[label][key]), key
    assert any(not torch.equal(p, q) for p, q in zip(ablate.params["actor"], trial.Agent(spaces()).cuda().parameters()))


# --- Lambda ----------------------------------------------------------------------------------------------------------
def traced_steps(arm, count=12):
    agent, args, learner = built(arm)
    x = observation()
    learner.begin(x)
    records = []
    for item in transitions(count, boundaries=(10**6, 10**6)):
        record = {}

        def observer(delta, steps, traces):
            record.update(delta=delta.clone(), traces={k: [z.clone() for z in traces[k]] for k in LABELS},
                          reference=reference_gradients(learner, x, item.native, delta, args.entropy_tau))

        advance(learner, item, observer=observer)
        records.append(record)
        x = item.x_next
    return records, learner, args


@pytest.mark.parametrize("arm", NO_TRACE)
def test_lambda_zero_trace_is_the_current_gradient_on_both_heads(arm):
    records, _, _ = traced_steps(arm)
    for t, record in enumerate(records):
        assert record["delta"].abs().item() > 0.0
        for label in LABELS:
            assert_tuple_close(record["traces"][label], record["reference"][label])
            assert any(g.abs().max().item() > 0.0 for g in record["reference"][label])
            if t:  # Nothing of the last nonzero step survives: its own gradient differs and is absent here.
                gap = sum((a - b).abs().sum().item() for a, b in
                          zip(record["traces"][label], records[t - 1]["traces"][label]))
                assert gap > 1e-6


@pytest.mark.parametrize("arm, decay", (("s0", 0.99 * 0.8), ("noobgd", 0.99 * 0.8)))
def test_positive_lambda_carries_exactly_the_decayed_trace(arm, decay):
    """The same reference, so the lambda-0 test above is not passing for a blind reason."""
    records, _, _ = traced_steps(arm)
    for previous, record in zip(records, records[1:]):
        for label in LABELS:
            expected = [decay * z + g for z, g in zip(previous["traces"][label], record["reference"][label])]
            assert_tuple_close(record["traces"][label], expected)
            assert sum((a - b).abs().sum().item() for a, b in
                       zip(record["traces"][label], record["reference"][label])) > 1e-6


def test_entropy_term_takes_the_sign_of_delta_at_lambda_zero():
    records, *_ = traced_steps("noelig", count=30)
    assert {torch.sign(r["delta"]).item() for r in records} == {-1.0, 1.0}


# --- SGD -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", SGD)
def test_sgd_change_is_alpha_delta_z_then_retraction_on_both_heads(arm):
    agent, args, learner = built(arm)
    learner.begin(observation())
    alphas = {"critic": 0.00073, "actor": 0.00018}
    for item in transitions(8, boundaries=(10**6, 10**6)):
        before = {k: [p.clone() for p in learner.params[k]] for k in LABELS}
        record = {}

        def observer(delta, steps, traces):
            record.update(delta=delta.clone(), steps=dict(steps), traces={k: [z.clone() for z in traces[k]] for k in LABELS})

        advance(learner, item, observer=observer)
        for label in LABELS:
            assert record["steps"][label].item() == alphas[label]
            moved = [p + alphas[label] * record["delta"] * z for p, z in zip(before[label], record["traces"][label])]
            assert_tuple_close(learner.params[label], retracted(learner.nets[label], moved), 1e-13)
            assert any((p - q).abs().max().item() > 0.0 for p, q in zip(learner.params[label], before[label]))


@pytest.mark.parametrize("arm", SGD)
def test_obgd_bound_is_not_applied_under_sgd(arm):
    agent, args, learner = built(arm)
    learner.begin(observation())
    item = transitions(1, boundaries=(10**6, 10**6))[0]
    item.reward = scalar(1000.0, item.reward)
    before = {k: [p.clone() for p in learner.params[k]] for k in LABELS}
    record = {}

    def observer(delta, steps, traces):
        record.update(delta=delta.clone(), traces={k: [z.clone() for z in traces[k]] for k in LABELS})

    advance(learner, item, observer=observer)
    assert record["delta"].abs().item() > 500.0
    alphas = {"critic": 0.00073, "actor": 0.00018}
    for label, kappa in (("critic", 2.0), ("actor", 3.0)):
        bounded, _ = trial.obgd_step(record["delta"], record["traces"][label], 1.0, kappa)
        assert bounded.item() < alphas[label] / 2.0, "this case must be one the bound would have clipped"
        for (name, _, axis), p, q, z in zip(learner.nets[label].blocks(), learner.params[label], before[label],
                                            record["traces"][label]):
            if axis is None:  # The blocks retraction leaves alone show the raw update.
                assert_tuple_close([p - q], [alphas[label] * record["delta"] * z], 1e-12)


@pytest.mark.parametrize("arm", ("s0", "noelig"))
def test_obgd_arms_still_take_the_bounded_step(arm):
    agent, args, learner = built(arm)
    learner.begin(observation())
    item = transitions(1, boundaries=(10**6, 10**6))[0]
    item.reward = scalar(1000.0, item.reward)
    record = {}

    def observer(delta, steps, traces):
        record.update({label: (steps[label].item(), trace_budget(delta, traces[label], kappa))
                       for label, kappa in (("critic", 2.0), ("actor", 3.0))})

    def trace_budget(delta, traces, kappa):
        l1 = sum(z.abs().sum() for z in traces)
        return (1.0 / torch.clamp_min(kappa * delta.abs().clamp_min(1.0) * l1, 1.0)).item()

    advance(learner, item, observer=observer)
    for label in LABELS:
        assert record[label][0] == pytest.approx(record[label][1], rel=1e-12) and record[label][0] < 0.01


# --- Diagnostics use the rule in force --------------------------------------------------------------------------------
@torch.no_grad()
@pytest.mark.parametrize("arm", tuple(ARMS))
def test_diagnostics_step_equals_the_applied_step_under_each_rule(arm):
    agent, args, learner = built(arm)
    x = observation()
    learner.begin(x)
    diagnostics = trial.BoundDiagnostics(learner)
    for item in transitions(6, boundaries=(10**6, 10**6)):
        item.reward = item.reward * 10.0  # Both branches of the bound get exercised across the arms.
        first = diagnostics.first_order(item.x_transition, item.native, item.reward, item.terminated)
        predicted_delta = diagnostics.measured_delta(first, item.x_transition, item.reward, item.terminated)
        gradient = learner.gradients(first["delta"], item.native)
        actor_traces = [learner.decay * z + g for z, g in zip(learner.traces["actor"], gradient["actor"])]
        d_logpi, kl = diagnostics.policy_change(first["delta"], item.native, actor_traces)
        old = Beta(*trial.beta_concentrations(learner.tapes["actor"]["y"]), validate_args=False)
        applied = {}

        def observer(delta, steps, traces):
            applied.update(steps)

        advance(learner, item, observer=observer)
        assert first["step"].item() == applied["critic"].item()
        new = Beta(*trial.beta_concentrations(agent.actor.tape(x)["y"]), validate_args=False)
        real_change = (new.log_prob(item.native) - old.log_prob(item.native)).sum()
        assert d_logpi.item() == pytest.approx(real_change.item(), rel=1e-9, abs=1e-12)  # Pins the actor's step.
        moved_value = agent.critic.tape(x)["y"].sum()
        real_after = item.reward + 0.99 * agent.critic.tape(item.x_transition)["y"].sum() - moved_value
        assert predicted_delta.item() == pytest.approx(real_after.item(), rel=1e-9, abs=1e-12)  # And the critic's.
        x = item.x_next


# --- Logged update magnitude ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", tuple(ARMS))
def test_ring_update_l1_is_the_actual_change_before_retraction(arm):
    agent, args, learner = built(arm)
    learner.begin(observation())
    original = agent.normalize_matrices
    for item in transitions(6, boundaries=(10**6, 10**6)):
        before = {k: [p.clone() for p in learner.params[k]] for k in LABELS}
        moved = {}

        def spy():
            moved.update({k: sum((p - q).abs().sum().item() for p, q in zip(learner.params[k], before[k])) for k in LABELS})
            original()

        agent.normalize_matrices = spy
        _, row = advance(learner, item)
        for label in LABELS:
            assert trial.update_l1(row, label).item() == pytest.approx(moved[label], rel=1e-9)
            assert moved[label] > 0.0


@pytest.mark.parametrize("arm", tuple(ARMS))
def test_interval_tags_mean_what_they_say_under_each_rule(arm):
    agent, args, learner = built(arm)
    learner.begin(observation())
    rows = torch.stack([advance(learner, item)[1] for item in transitions(40)])
    named = trial.interval_metrics(agent, rows, args)
    column = {name: rows[:, slot] for slot, name in enumerate(trial.RING_COLUMNS)}
    alphas = {"critic": args.sgd_alpha_value, "actor": args.sgd_alpha_policy}
    for label, kappa in (("critic", 2.0), ("actor", 3.0)):
        assert named[f"stream/update_l1_{label}_max"] == trial.update_l1(rows, label).max()
        assert named[f"stream/trace_l1_{label}"] == column[f"l1_{label}"].mean()
        if args.step_rule == "sgd":
            assert f"stream/unclipped_frac_{label}" not in named
            assert named[f"stream/step_{label}_mean"].item() == pytest.approx(alphas[label], rel=1e-12)
            expected = (1.0 / (kappa * column["delta"].abs().clamp_min(1.0) * column[f"l1_{label}"]).clamp_min(1.0)).mean()
            assert named[f"stream/obgd_equivalent_step_{label}_mean"].item() == pytest.approx(expected.item())
        else:
            assert f"stream/obgd_equivalent_step_{label}_mean" not in named
            assert 0.0 <= named[f"stream/unclipped_frac_{label}"].item() <= 1.0


# --- Graph -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", tuple(ARMS))
def test_captured_graph_agrees_with_eager_in_fp64(arm):
    results, logits = [], []
    for mode in ("eager", "captured"):
        agent, args, learner = built(arm)
        runner = trial.StepRunner(learner, mode, 64)
        items = transitions(30)
        torch.manual_seed(77)
        runner.begin(observation().cpu().numpy())
        seen = []
        for item in items:
            staged(runner, item)
            seen.append(runner.step().copy())
        results.append([t.clone() for t in learner.state_tensors()] + [runner.ring.clone()])
        logits.append(np.concatenate(seen))
        assert runner.ring_index.item() == 30
    assert_tuple_close(results[0], results[1], 1e-9)
    assert np.abs(logits[0] - logits[1]).max() < 1e-9


@pytest.mark.parametrize("arm", tuple(ARMS))
def test_capture_restores_state(arm):
    agent, args, learner = built(arm, dtype=torch.float32)
    before = [t.clone() for t in learner.state_tensors()]
    runner = trial.StepRunner(learner, "captured", 8)
    for tensor, old in zip(learner.state_tensors(), before, strict=True):
        assert torch.equal(tensor, old)
    assert runner.ring_index.item() == 0 and not runner.ring.any()


@pytest.mark.parametrize("arm", ABLATIONS)
def test_arms_really_differ_from_s0_on_the_graph(arm):
    """A captured graph that baked in the default rule would pass parity only if eager did too; this checks the flags reach it."""
    finals = {}
    for name in ("s0", arm):
        agent, args, learner = built(name, dtype=torch.float32)
        runner = trial.StepRunner(learner, "captured", 32)
        items = transitions(20, dtype=torch.float32)
        runner.begin(observation(torch.float32).cpu().numpy())
        for item in items:
            staged(runner, item)
            runner.step()
        finals[name] = [p.clone() for p in learner.params["critic"]]
    assert any(not torch.equal(a, b) for a, b in zip(finals["s0"], finals[arm]))


# --- Boundaries ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", tuple(ARMS))
@pytest.mark.parametrize("kind", ("truncated", "terminated"))
def test_boundary_bootstraps_clears_and_restarts_under_each_arm(arm, kind):
    agent, args, learner = built(arm)
    x = observation()
    learner.begin(x)
    items = transitions(3, boundaries=(10**6, 10**6))
    advance(learner, items[0])
    x = items[0].x_next
    boundary = items[1]
    boundary.done = scalar(1.0, boundary.done)
    boundary.terminated = scalar(float(kind == "terminated"), boundary.terminated)
    value = agent.critic.tape(x)["y"].sum()
    next_value = agent.critic.tape(boundary.x_transition)["y"].sum()
    wrong = agent.critic.tape(boundary.x_next)["y"].sum()
    bootstrap = 0.0 if kind == "terminated" else 0.99 * next_value
    expected = boundary.reward + bootstrap - value
    assert (next_value - wrong).abs().item() > 1e-6
    record = {}

    def observer(delta, steps, traces):
        record.update(delta=delta.clone(), l1=sum(z.abs().sum().item() for k in LABELS for z in traces[k]))

    advance(learner, boundary, observer=observer)
    assert record["delta"].item() == pytest.approx(expected.item(), rel=1e-12)
    assert record["l1"] > 0.0  # That step's update used its trace; only then is it cleared.
    for label in LABELS:
        assert all(not z.any() for z in learner.traces[label])
        assert torch.equal(learner.tapes[label]["y"], agent.critic.tape(boundary.x_next)["y"] if label == "critic"
                           else agent.actor.tape(boundary.x_next)["y"])
    # The first step of the new episode has its own gradient and nothing else, whatever lambda is.
    restart = items[2]
    after = {}

    def next_observer(delta, steps, traces):
        after.update(traces={k: [z.clone() for z in traces[k]] for k in LABELS},
                     reference=reference_gradients(learner, boundary.x_next, restart.native, delta, args.entropy_tau))

    advance(learner, restart, observer=next_observer)
    for label in LABELS:
        assert_tuple_close(after["traces"][label], after["reference"][label])


class ScriptedEnv:
    """Distinct raw values each step, a truncation and a termination with distinct final observations, optional NaN reward."""

    def __init__(self, truncate_at=5, terminate_at=11, poison_at=None):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (D,))
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (A,))
        self.truncate_at, self.terminate_at, self.poison_at = truncate_at, terminate_at, poison_at
        self.t, self.actions, self.script, self.closed = 0, [], [], False
        self.rng = np.random.default_rng(9)

    def _obs(self):
        return self.rng.normal(1.0, 3.0, (1, D))

    def reset(self, seed=None):
        self.first = self._obs()
        return self.first.copy(), {}

    def step(self, action):
        self.actions.append(np.array(action, copy=True))
        t, self.t = self.t, self.t + 1
        obs, reward = self._obs(), self.rng.normal(0.5, 2.0, 1)
        if t == self.poison_at:
            reward = np.array([np.nan])
        terms, truncs = np.array([t == self.terminate_at]), np.array([t == self.truncate_at])
        infos, final = {}, None
        if terms[0] or truncs[0]:
            final = self._obs()
            infos = {"final_observation": np.array([final[0]]), "_final_observation": np.array([True]),
                     "final_info": [{"episode": {"r": np.array([float(t)]), "l": np.array([t + 1])}}]}
        self.script.append((obs.copy(), reward.copy(), terms.copy(), truncs.copy(), None if final is None else final.copy()))
        return obs, reward, terms, truncs, infos

    def close(self):
        self.closed = True


@pytest.mark.parametrize("compile_flag", (False, True), ids=("eager", "captured"))
def test_main_stages_the_scripted_values_on_the_neither_arm(compile_flag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = ScriptedEnv()
    monkeypatch.setattr(trial, "make_training_env", lambda args, run_name: env)
    staged_values = []
    original_stage = trial.StepRunner.stage

    def record_stage(self, *fields):
        staged_values.append([np.array(field, copy=True) for field in fields])
        original_stage(self, *fields)

    monkeypatch.setattr(trial.StepRunner, "stage", record_stage)
    steps = 16
    trial.main(trial.Args(compile=compile_flag, exp_name="scripted", total_timesteps=steps, log_interval_steps=8,
                          diag_interval_steps=8, diag_window=2, step_rule="sgd", trace_lambda=0.0))
    assert len(staged_values) == steps
    obs_norm, rew_norm = VectorObsNorm(1, (D,)), VectorRewardNorm(1, 0.99)
    obs_norm._normalize_numpy(env.first, None, np.float32)
    for t, (fields, script) in enumerate(zip(staged_values, env.script)):
        x_next, x_transition, _, reward, terminated, done = fields
        raw_obs, raw_reward, terms, truncs, final = script
        expected_reward = rew_norm._normalize_numpy(raw_reward, terms, np.float32)
        expected_transition = obs_norm._normalize_numpy(raw_obs if final is None else final, None, np.float32)
        expected_next = expected_transition if final is None else obs_norm._normalize_numpy(raw_obs, None, np.float32)
        assert np.array_equal(x_next, expected_next[0]), t
        assert np.array_equal(x_transition, expected_transition[0]), t
        assert reward == expected_reward[0], t
        assert float(terminated) == float(terms[0]), t
        assert float(done) == float(terms[0] or truncs[0]), t
    assert float(staged_values[5][4]) == 0.0 and float(staged_values[5][5]) == 1.0
    assert float(staged_values[11][4]) == 1.0 and float(staged_values[11][5]) == 1.0
    assert not np.array_equal(staged_values[5][0], staged_values[5][1])
    run = next((tmp_path / "runs").iterdir())
    saved = torch.load(run / "final_state.pt", weights_only=False)
    assert saved["global_step"] == steps and saved["diverged"] is None
    assert saved["args"]["step_rule"] == "sgd" and saved["args"]["trace_lambda"] == 0.0
    assert env.closed
    tags = EventAccumulator(str(run)).Reload().Tags()["scalars"]
    for label in LABELS:
        assert {f"stream/update_l1_{label}_max", f"stream/update_l1_{label}_mean", f"stream/step_{label}_mean",
                f"stream/trace_l1_{label}", f"stream/obgd_equivalent_step_{label}_mean"} <= set(tags)
        assert f"stream/unclipped_frac_{label}" not in tags
    assert {"bound/xi_measured_p50", "bound/policy_kl_p50", "budget/critic_radial_share",
            "timing/update_s", "timing/env_s"} <= set(tags)


# --- Divergence ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm, compile_flag", (("neither", False), ("neither", True), ("s0", True)),
                         ids=("neither_eager", "neither_captured", "s0_captured"))
def test_nonfinite_ends_the_run_cleanly_with_logs_closed(arm, compile_flag, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    env = ScriptedEnv(poison_at=20)
    monkeypatch.setattr(trial, "make_training_env", lambda args, run_name: env)
    closes = []
    original_close = trial.SummaryWriter.close
    monkeypatch.setattr(trial.SummaryWriter, "close", lambda self: (closes.append(1), original_close(self))[1])
    trial.main(trial.Args(compile=compile_flag, exp_name="poisoned", total_timesteps=64, log_interval_steps=8,
                          diag_interval_steps=8, diag_window=2, **ARMS[arm]))
    assert env.t <= 23, "the run must stop at the blowup, not silently continue"
    assert env.closed and closes
    assert "diverged at global_step=" in capsys.readouterr().out
    run = next((tmp_path / "runs").iterdir())
    saved = torch.load(run / "final_state.pt", weights_only=False)
    assert saved["diverged"].startswith("diverged at global_step=") and saved["global_step"] == env.t
    events = EventAccumulator(str(run)).Reload()
    assert events.Scalars("stream/diverged_at_step")[0].value == env.t
    assert all(np.isfinite(event.value) for event in events.Scalars("stream/delta_abs_max"))
    assert events.Scalars("stream/update_l1_critic_max")[-1].step >= 16  # Measurements before the blowup survive.


def test_finite_run_is_not_marked_diverged(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trial, "make_training_env", lambda args, run_name: ScriptedEnv())
    trial.main(trial.Args(compile=False, exp_name="fine", total_timesteps=16, log_interval_steps=8, diag_interval_steps=0))
    assert "diverged" not in capsys.readouterr().out
