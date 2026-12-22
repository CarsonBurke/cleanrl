"""Contract tests for SepClip Stream Lesson Credit v7; run through mlq. CUDA is required: absence fails, it does not skip."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_v3 as v3
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_lesson_credit_v7 as trial
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_update_credit_v6 as v6
from scripts._runs import parse_run_name

pytestmark = pytest.mark.cuda
D, A = 17, 6
DEVICE = "cuda"
BETAS, MODES, PARTS = (0.0, 1.0, 1.0), ("contrast", "contrast", "agreement"), (1, 0, 1)
H, L = 6, 2


@pytest.fixture(autouse=True)
def seeded():
    assert torch.cuda.is_available(), "these tests must really run on CUDA"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(5)


def spaces():
    return SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                           single_action_space=gym.spaces.Box(-1.0, 1.0, (A,)))


def transitions(count, seed=11, done_at=(9, 17, 30, 41), term_at=17, dtype=torch.float64):
    """v3's test stream for seed 11; other seeds give other replicas their own data and boundaries."""
    torch.manual_seed(seed)
    return [SimpleNamespace(x_next=torch.randn(1, D, device=DEVICE, dtype=dtype),
                            x_transition=torch.randn(1, D, device=DEVICE, dtype=dtype),
                            native=torch.rand(1, A, device=DEVICE, dtype=dtype).clamp(1e-6, 1 - 1e-6),
                            reward=0.3 * torch.randn((), device=DEVICE, dtype=dtype),
                            terminated=torch.tensor(float(t == term_at), device=DEVICE, dtype=dtype),
                            done=torch.tensor(float(t in done_at), device=DEVICE, dtype=dtype)) for t in range(count)]


def replica_streams(count, seeds=(11, 23, 37)):
    dones = ((9, 17, 30, 41), (5, 22, 33), (14, 27))
    terms = (17, 22, 99)
    return [transitions(count, seed, dones[i % 3], terms[i % 3]) for i, seed in enumerate(seeds)]


def stacked(streams, t):
    items = [stream[t] for stream in streams]
    return SimpleNamespace(**{name: torch.stack([getattr(item, name) for item in items])
                              for name in ("x_next", "x_transition", "native")},
                           **{name: torch.stack([getattr(item, name) for item in items])
                              for name in ("reward", "terminated", "done")})


def built(betas=BETAS, modes=MODES, parts=PARTS, horizon=H, gap=L, seeds=None, cap=0.1):
    """cap 0.1 is the default; tests that need a visible delayed step raise it to 1."""
    seeds = tuple(range(1, len(betas) + 1)) if seeds is None else seeds
    args = trial.validate_args(trial.Args(compile=False, replicas=len(betas), seed_groups=len(betas), lesson_betas=betas,
                                          lesson_modes=modes, critic_parts=parts, lesson_horizon=horizon, lesson_gap=gap,
                                          lesson_cap=cap))
    return trial.build_agent(spaces(), seeds, DEVICE, torch.float64), args


def run_eager(streams, observer=None, learner_hook=None, **kwargs):
    agent, args = built(**kwargs)
    learner = trial.StreamLearner(agent, args)
    if learner_hook is not None:
        learner_hook(learner)
    learner.begin(torch.cat([stream[0].x_next for stream in streams]))
    for t in range(len(streams[0])):
        item = stacked(streams, t)
        learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done, observer)
    return agent, learner


def run_runner(streams, mode, **kwargs):
    agent, args = built(**kwargs)
    learner = trial.StreamLearner(agent, args)
    runner = trial.StepRunner(learner, mode, 64)
    runner.begin(torch.cat([stream[0].x_next for stream in streams]).cpu().numpy())
    for t in range(len(streams[0])):
        item = stacked(streams, t)
        runner.stage(item.x_next[:, 0].cpu().numpy(), item.x_transition[:, 0].cpu().numpy(), item.native[:, 0].cpu().numpy(),
                     item.reward.cpu().numpy(), item.terminated.cpu().numpy(), item.done.cpu().numpy())
        runner.step()
    return agent, learner, runner


def v6_run(streams, mode):
    """v6 at beta = 0 on every replica, seeds 1..K: v3's rule."""
    K = len(streams)
    args = v6.validate_args(v6.Args(compile=False, replicas=K, credit_betas=(0.0,) * K, credit_rhos=(0.99,) * K))
    agent = v6.build_agent(spaces(), tuple(range(1, K + 1)), DEVICE, torch.float64)
    learner = v6.StreamLearner(agent, args)
    if mode == "eager":
        learner.begin(torch.cat([stream[0].x_next for stream in streams]))
        for t in range(len(streams[0])):
            item = stacked(streams, t)
            learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done)
        return agent, learner
    runner = v6.StepRunner(learner, mode, 64)
    runner.begin(torch.cat([stream[0].x_next for stream in streams]).cpu().numpy())
    for t in range(len(streams[0])):
        item = stacked(streams, t)
        runner.stage(item.x_next[:, 0].cpu().numpy(), item.x_transition[:, 0].cpu().numpy(), item.native[:, 0].cpu().numpy(),
                     item.reward.cpu().numpy(), item.terminated.cpu().numpy(), item.done.cpu().numpy())
        runner.step()
    return agent, learner


def assert_replica_matches(agent6, learner6, agent7, learner7, index, tol=1e-10):
    for label in trial.LABELS:
        for (name, p6, _), (_, p7, _) in zip(getattr(agent6, label).blocks(), getattr(agent7, label).blocks()):
            assert torch.allclose(p6[index], p7[index], atol=tol, rtol=tol), (label, name, (p6[index] - p7[index]).abs().max())
        for name in trial.IntentionalHead.STATE:
            left, right = getattr(learner6.heads[label], name)[index], getattr(learner7.heads[label], name)[index]
            assert torch.allclose(left.double(), right.double(), atol=tol, rtol=tol), (label, name)
        for name, value in learner6.tapes[label].items():
            assert torch.allclose(value[index], learner7.tapes[label][name][index], atol=tol, rtol=tol), (label, name)


@pytest.mark.parametrize("mode", ["eager", "captured"])
def test_beta_zero_replica_reproduces_v6_at_beta_zero(mode):
    """Replica 0 (beta 0, critic part on) is v6-with-beta-0 in FP64 while replicas 1, 2 take delayed steps for most of the run."""
    streams = replica_streams(50)
    a6, l6 = v6_run(streams, mode)
    if mode == "eager":
        a7, l7 = run_eager(streams, cap=1.0)
    else:
        a7, l7, _ = run_runner(streams, "captured", cap=1.0)
    assert_replica_matches(a6, l6, a7, l7, index=0)
    for index in (1, 2):
        assert not torch.allclose(a6.actor.params[0][index], a7.actor.params[0][index], atol=1e-6)
    assert int(l7.lesson.count[0]) == 50 - H


def brute_force_credits(gs, us, units, horizon, gap):
    """{t: (agreement, contrast)} by the definitions, from per-step g_k, committed u_t and realized unit uhat_t."""
    out = {}
    for t in range(len(gs) - horizon):
        future = range(t + 1, t + horizon + 1)
        agree = sum(trial.rdot(gs[k], us[t]) for k in future)
        late = sum(gs[k] for k in range(t + gap, t + horizon + 1))
        early = [gs[k] for k in range(max(0, t - horizon), t - gap + 1)]
        window = late - (sum(early) if early else torch.zeros_like(late))
        out[t + horizon] = (agree, trial.rdot(units[t], window))
    return out


def test_ring_credit_equals_the_brute_force_sum_for_actor_and_critic():
    count = 45
    streams = replica_streams(count)
    records = {label: dict(g=[], u=[], unit=[]) for label in trial.LABELS}
    credits = {label: [] for label in trial.LABELS}

    def observer(_, plans, lesson):
        for label in trial.LABELS:
            records[label]["g"].append(lesson["observed"][label]["g"].clone())
            records[label]["u"].append(plans[label]["update"].clone())
            records[label]["unit"].append(lesson["realized"][label].clone())
            credits[label].append(lesson["observed"][label]["credit"].clone())

    run_eager(streams, observer, cap=1.0)
    for label in trial.LABELS:
        expected = brute_force_credits(records[label]["g"], records[label]["u"], records[label]["unit"], H, L)
        assert len(expected) == count - H
        for k, (agree, contrast) in expected.items():
            got = credits[label][k]
            scale = 1e-9 * (1.0 + agree.abs().max() + contrast.abs().max())
            assert torch.allclose(got[:, 0], agree, atol=float(scale), rtol=1e-9), (label, k)
            assert torch.allclose(got[:, 1], contrast, atol=float(scale), rtol=1e-9), (label, k)
        assert any(float(c.abs().max()) > 0 for c in credits[label][H:])
        assert all(float(c.abs().max()) == 0 for c in credits[label][:H])  # nothing completes before age H


def log_prob_at(net, params, x, a, k):
    saved, net.w = net.w, dict(zip(net.names, params))
    try:
        return trial.beta_log_prob(net.tape(x)["y"], a, k)[:, 0]
    finally:
        net.w = saved


def autograd_score(net, params, x, a, k):
    """d log pi(a | x) / d params by torch autograd through the network and torch's Beta, independent of the hand VJP."""
    leaves = [p.detach().clone().requires_grad_(True) for p in params]
    saved, net.w = net.w, dict(zip(net.names, leaves))
    try:
        with torch.enable_grad():
            log_prob = trial.beta_log_prob(net.tape(x)["y"], a, k).sum()
            return torch.cat([g.reshape(g.shape[0], -1) for g in torch.autograd.grad(log_prob, leaves)], dim=1)
    finally:
        net.w = saved


def test_delayed_step_uses_current_weights_and_the_stored_sample():
    count = 30
    streams = replica_streams(count)
    calls = []

    def hook(learner):
        original = learner.lesson.delayed_step

        def spy(net, normalized, rms, k):
            out = original(net, normalized, rms, k)
            calls.append(dict(weights=[p.clone() for p in net.params], rms=rms.clone(), out=out,
                              valid=bool(normalized["valid"]), c_hat=normalized["c_hat"].clone()))
            return out

        learner.lesson.delayed_step = spy

    before, after, plans_seen = [], [], []

    def observer(_, plans, lesson):
        plans_seen.append(plans["actor"]["update"].clone())

    agent, args = built(cap=1.0)
    learner = trial.StreamLearner(agent, args)
    hook(learner)
    learner.begin(torch.cat([stream[0].x_next for stream in streams]))
    inputs = []
    for t in range(count):
        item = stacked(streams, t)
        inputs.append((learner.tapes["actor"]["first_in"].clone(), item.native.clone()))
        before.append([p.clone() for p in agent.actor.params])
        learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done, observer)
        after.append([p.clone() for p in agent.actor.params])
    head, net = learner.heads["actor"], agent.actor
    sigma = torch.zeros(3, dtype=torch.float64, device=DEVICE)
    moved = 0
    for k in range(count):
        call = calls[k]
        # "Current" weights: v3's commit and retraction of this step's main update, before the delayed step.
        main = [p + part.reshape(p.shape) for p, part in zip(before[k], plans_seen[k].split(head.sizes, dim=1))]
        for (name, weight, axis), value, seen in zip(net.blocks(), main, call["weights"]):
            if axis is not None:
                value = value / torch.linalg.vector_norm(value, dim=-1 if axis == "row" else -2, keepdim=True)
            assert torch.allclose(seen, value, atol=1e-12), (k, name)
        if k < H:
            assert not call["valid"] and float(call["out"]["update"].abs().max()) == 0.0
            continue
        x_old, a_old = inputs[k - H]
        gradient = autograd_score(net, call["weights"], x_old, a_old, args.concentration_k)
        direction = gradient / call["rms"]
        energy = (gradient * direction).sum(1)
        sigma = sigma + (1 - trial.GAMMA * trial.TRACE_LAMBDA) * (energy - sigma)
        sigma_hat = sigma / (1 - (trial.GAMMA * trial.TRACE_LAMBDA) ** (k - H + 1))
        out = call["out"]
        # The ratio is pi_now / pi_t of the stored action, pi_t being the policy that sampled it (weights before step k - H).
        ratio = torch.exp(log_prob_at(net, call["weights"], x_old, a_old, args.concentration_k)
                          - log_prob_at(net, before[k - H], x_old, a_old, args.concentration_k))
        assert torch.allclose(out["ratio"], ratio, atol=1e-12, rtol=1e-10), k
        beta = torch.tensor(args.lesson_betas, dtype=torch.float64, device=DEVICE)
        coef = beta * args.lesson_cap * args.eta_actor * torch.tanh(call["c_hat"]) * (1.0 - out["gated"])
        assert torch.allclose(out["coef"], coef, atol=1e-14)
        expected = (coef / (sigma_hat * energy).sqrt())[:, None] * direction
        assert torch.allclose(out["update"], expected, atol=1e-12, rtol=1e-8), k
        # Stale weights (those that saw the sample) give a different step: the step really is taken at the current weights.
        stale = autograd_score(net, before[k - H], x_old, a_old, args.concentration_k)
        assert not torch.allclose(stale[1:], gradient[1:], atol=1e-8)
        # The committed result is the delayed step on top of the current weights, retracted only where it moved.
        for (name, _, axis), seen, part, final in zip(net.blocks(), call["weights"], out["update"].split(head.sizes, dim=1),
                                                      after[k]):
            value = seen + part.reshape(seen.shape)
            if axis is not None:
                value = value / torch.linalg.vector_norm(value, dim=-1 if axis == "row" else -2, keepdim=True)
            value = torch.where(out["active"].view(-1, *([1] * (seen.dim() - 1))), value, seen)
            assert torch.allclose(final, value, atol=1e-12), (k, name)
        assert float(out["update"][0].abs().max()) == 0.0  # replica 0 is the control
        moved += int(out["active"][1:].sum())
    assert moved > 0


def test_ratio_gate_is_ppos_clip_on_the_pushing_side():
    """Forced ratios: e^{+-1} lies outside [0.8, 1.25]; the gate zeroes only the step that would push further out."""
    streams = replica_streams(H + 3)
    _, learner = run_eager(streams, cap=1.0)
    lesson, net = learner.lesson, learner.nets["actor"]
    slot = int(lesson.clock) % H
    x_old, a_old = lesson.x_ring[:, slot][:, None], lesson.a_ring[:, slot][:, None]
    now = trial.beta_log_prob(net.tape(x_old)["y"], a_old, learner.k)[:, 0]
    rms = torch.ones_like(lesson.window_main)
    base = lesson.normalize({"actor": dict(credit=torch.zeros((3, 2), dtype=torch.float64, device=DEVICE))})
    for shift, sign, gated in ((-1.0, 1.0, True), (-1.0, -1.0, False), (1.0, -1.0, True), (1.0, 1.0, False)):
        lesson.logp_ring[:, slot] = now + shift  # ratio = e^{-shift}
        normalized = dict(base, valid=torch.tensor(True, device=DEVICE),
                          c_hat=torch.full((3,), sign, dtype=torch.float64, device=DEVICE))
        out = lesson.delayed_step(net, normalized, rms, learner.k)
        assert torch.allclose(out["ratio"], torch.full_like(out["ratio"], np.exp(-shift)), rtol=1e-10)
        assert bool((out["gated"] == float(gated)).all()), (shift, sign)
        assert bool((out["coef"][1:] == 0).all()) == gated
        assert float(out["coef"][0]) == 0.0  # the control
        if not gated:
            assert torch.allclose(out["coef"][1:], sign * args_eta() * np.tanh(1.0) * torch.ones(2, dtype=torch.float64,
                                                                                             device=DEVICE))


def args_eta():
    return trial.Args().eta_actor  # cap 1 and beta 1: |coef| = eta tanh(1)


def test_captured_agrees_with_eager_in_fp64():
    streams = replica_streams(40)
    _, eager = run_eager(streams, cap=1.0)
    _, captured, runner = run_runner(streams, "captured", cap=1.0)
    for left, right in zip(eager.state_tensors(), captured.state_tensors()):
        assert torch.allclose(left.double(), right.double(), atol=1e-9, rtol=1e-9)
    assert torch.isfinite(runner.ring[:40]).all()
    assert float(runner.ring[H:40, 1:, trial.RING_COLUMNS.index("lesson_l2")].abs().max()) > 0


@pytest.mark.parametrize("mode", ["eager", "captured"])
def test_replicas_are_independent(mode):
    streams = replica_streams(40)
    perturbed = [streams[0], streams[1], transitions(40, seed=99, done_at=(3, 7), term_at=3)]
    states = []
    for data in (streams, perturbed):
        learner = run_eager(data, cap=1.0)[1] if mode == "eager" else run_runner(data, mode, cap=1.0)[1]
        states.append([tensor.clone() for tensor in learner.state_tensors()])
    for left, right in zip(*states):
        if left.dim() and left.shape[0] == 3:
            assert torch.equal(left[:2], right[:2])
    assert any(left.dim() and not torch.equal(left[2], right[2]) for left, right in zip(*states))


@pytest.mark.parametrize("mode", ["eager", "captured"])
def test_a_nonfinite_replica_cannot_contaminate_the_others(mode):
    streams = replica_streams(30)
    poisoned = [streams[0], streams[1], [SimpleNamespace(**dict(vars(item), reward=item.reward * float("nan")))
                                         for item in streams[2]]]
    states = []
    for data in (streams, poisoned):
        learner = run_eager(data, cap=1.0)[1] if mode == "eager" else run_runner(data, mode, cap=1.0)[1]
        states.append([tensor.clone() for tensor in learner.state_tensors()])
    for left, right in zip(*states):
        if left.dim() and left.shape[0] == 3:
            assert torch.equal(left[:2], right[:2])
    assert not torch.isfinite(states[1][0][2]).all()


def test_diagnostics_match_v3_for_the_beta_zero_replica():
    count = 14
    streams = replica_streams(count)
    torch.manual_seed(1)
    a3 = v3.Agent(spaces()).to(DEVICE, dtype=torch.float64)
    a3.normalize_matrices()
    l3 = v3.StreamLearner(a3, v3.Args(compile=False))
    d3 = v3.BoundDiagnostics(l3)
    a7, args7 = built()
    l7 = trial.StreamLearner(a7, args7)
    d7 = trial.BoundDiagnostics(l7)
    l3.begin(streams[0][0].x_next)
    l7.begin(torch.cat([stream[0].x_next for stream in streams]))
    for t in range(count):
        item, both = streams[0][t], stacked(streams, t)
        saved = [tensor.clone() for tensor in l7.state_tensors()]
        d3.measure(item.x_transition, item.native, item.reward, item.terminated, bool(item.done))
        d7.measure(both.x_transition, both.native, both.reward, both.terminated, both.done.bool())
        assert all(torch.equal(a, b) for a, b in zip(saved, l7.state_tensors()))
        l3.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done)
        l7.step(both.x_next, both.x_transition, both.native, both.reward, both.terminated, both.done)
    left, right = d3.flush(), d7.flush()
    assert set(left) == set(right)
    for name, value in left.items():
        assert torch.allclose(value.double(), right[name][0].double(), atol=1e-8, rtol=1e-7), name


def test_interval_metrics_are_per_replica_and_finite():
    streams = replica_streams(30)
    agent, learner, runner = run_runner(streams, "eager", cap=1.0)
    named = trial.interval_metrics(agent, learner, runner.ring[:30])
    for name, value in named.items():
        assert value.shape == (3,), name
        assert torch.isfinite(value).all(), name
    assert torch.allclose(named["lesson/valid_frac"], torch.full_like(named["lesson/valid_frac"], (30 - H) / 30))
    for name in ("agreement_corr_delta", "contrast_corr_conc_score", "window_cos_delayed_main"):
        assert named[f"lesson/{name}"].abs().max() <= 1.0 + 1e-9, name
    assert float(named["lesson/step_over_main_l2"][0]) == 0.0 and (named["lesson/step_over_main_l2"][1:] > 0).all()


def test_replica_sampler_streams_are_v3s_per_seed():
    rng = np.random.default_rng(0)
    low, high = -np.ones(A, np.float32), np.ones(A, np.float32)
    seeds = (4, 9)
    sampler = trial.ReplicaBetaSampler(A, low, high, seeds)
    singles = [(make_beta_sampler(1, A, low, high), np.random.default_rng(seed)) for seed in seeds]
    logits = np.zeros((2, 2 * A), np.float32)
    for _ in range(5):
        logits[...] = rng.normal(size=logits.shape).astype(np.float32)
        native, action = (array.copy() for array in sampler(logits))
        for index, (single, generator) in enumerate(singles):
            n, a = single(np.ascontiguousarray(logits[index:index + 1]), generator)
            assert np.array_equal(n[0], native[index]) and np.array_equal(a[0], action[index])


def test_args_seeds_and_run_names():
    with pytest.raises(ValueError):
        trial.validate_args(trial.Args(replicas=3))
    with pytest.raises(ValueError):  # two control replicas on one seed would share a run dir
        trial.validate_args(trial.Args(replicas=2, seed_groups=1, lesson_betas=(0, 0), lesson_modes=("contrast",) * 2,
                                       critic_parts=(0, 0)))
    default = trial.validate_args(trial.Args(exp_name="x_v7"))
    assert default.replicas == 6
    assert [trial.replica_seed(default, i) for i in range(6)] == [1, 2] * 3
    assert [trial.arm_tag(default, i) for i in range(6)] == ["control"] * 2 + ["contrast_b1"] * 2 + ["agreement_b1"] * 2
    name = trial.replica_run_name(default, 3, 1700000000)
    assert name == "HalfCheetah-v4__x_v7_contrast_b1__2__1700000000"
    assert parse_run_name(name) == ("HalfCheetah-v4", "x_v7_contrast_b1")
    assert default.lesson_horizon == 512 and default.lesson_gap == 25 and default.lesson_cap == 0.1
