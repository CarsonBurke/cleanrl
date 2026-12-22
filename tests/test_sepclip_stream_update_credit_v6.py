"""Contract tests for SepClip Stream Update Credit v6; run through mlq. CUDA is required: absence fails, it does not skip."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_v3 as v3
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_update_credit_v6 as trial
from scripts._runs import parse_run_name

pytestmark = pytest.mark.cuda
D, A = 17, 6
DEVICE = "cuda"
BETAS, RHOS = (0.0, 1.0, 0.5), (0.99, 0.9, 0.999)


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


def built(betas=BETAS, rhos=RHOS, seeds=None):
    seeds = tuple(range(1, len(betas) + 1)) if seeds is None else seeds
    args = trial.validate_args(trial.Args(compile=False, replicas=len(betas), credit_betas=betas, credit_rhos=rhos))
    return trial.build_agent(spaces(), seeds, DEVICE, torch.float64), args


def run_eager(streams, observer=None, **kwargs):
    agent, args = built(**kwargs)
    learner = trial.StreamLearner(agent, args)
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


def v3_built():
    torch.manual_seed(1)
    agent = v3.Agent(spaces()).to(DEVICE, dtype=torch.float64)
    agent.normalize_matrices()
    return agent, v3.Args(compile=False)


def v3_run(items, mode=None):
    agent, args = v3_built()
    learner = v3.StreamLearner(agent, args)
    if mode is None:
        learner.begin(items[0].x_next)
        for item in items:
            learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done)
        return agent, learner
    runner = v3.StepRunner(learner, mode, 64)
    runner.begin(items[0].x_next.cpu().numpy())
    for item in items:
        runner.stage(item.x_next[0].cpu().numpy(), item.x_transition[0].cpu().numpy(), item.native[0].cpu().numpy(),
                     float(item.reward), float(item.terminated), float(item.done))
        runner.step()
    return agent, learner


def assert_replica_matches_v3(agent3, learner3, agent6, learner6, index=0, tol=1e-10):
    for label in trial.LABELS:
        for (name, p3, _), (_, p6, _) in zip(getattr(agent3, label).blocks(), getattr(agent6, label).blocks()):
            assert torch.allclose(p3, p6[index], atol=tol, rtol=tol), (label, name, (p3 - p6[index]).abs().max())
        for name in v3.IntentionalHead.STATE:
            left, right = getattr(learner3.heads[label], name), getattr(learner6.heads[label], name)[index]
            assert torch.allclose(left.double(), right.double(), atol=tol, rtol=tol), (label, name)
        for name, value in learner3.tapes[label].items():
            assert torch.allclose(value, learner6.tapes[label][name][index], atol=tol, rtol=tol), (label, name)


@pytest.mark.parametrize("mode", ["eager", "captured"])
def test_beta_zero_replica_reproduces_v3(mode):
    streams = replica_streams(50)
    if mode == "eager":
        a3, l3 = v3_run(streams[0])
        a6, l6 = run_eager(streams)
    else:
        a3, l3 = v3_run(streams[0], "captured")
        a6, l6, _ = run_runner(streams, "captured")
    assert_replica_matches_v3(a3, l3, a6, l6)
    # The credited replicas really departed from v3.
    assert not torch.allclose(a6.actor.params[0][1], a6.actor.params[0][0])
    assert float(l6.heads["actor"].e_upd[1].norm()) > 0.0


@pytest.mark.parametrize("mode", ["eager", "captured"])
def test_replicas_are_independent(mode):
    streams = replica_streams(40)
    perturbed = [streams[0], streams[1], transitions(40, seed=99, done_at=(3, 7), term_at=3)]
    states = []
    for data in (streams, perturbed):
        learner = run_eager(data)[1] if mode == "eager" else run_runner(data, mode)[1]
        states.append([tensor.clone() for tensor in learner.state_tensors()])
    for left, right in zip(*states):
        assert torch.equal(left[:2], right[:2])
    assert any(not torch.equal(left[2], right[2]) for left, right in zip(*states))


@pytest.mark.parametrize("mode", ["eager", "captured"])
def test_a_nonfinite_replica_cannot_contaminate_the_others(mode):
    """The trainer retires a diverged replica but keeps stepping it; its NaNs must stay in its own rows."""
    streams = replica_streams(30)
    poisoned = [streams[0], streams[1], [SimpleNamespace(**dict(vars(item), reward=item.reward * float("nan")))
                                         for item in streams[2]]]
    states = []
    for data in (streams, poisoned):
        learner = run_eager(data)[1] if mode == "eager" else run_runner(data, mode)[1]
        states.append([tensor.clone() for tensor in learner.state_tensors()])
    for left, right in zip(*states):
        assert torch.equal(left[:2], right[:2])
    assert not torch.isfinite(states[1][0][2]).all()


def test_credit_against_a_hand_reference_across_dones():
    betas, rhos = (0.5, 2.0), (0.9, 0.99)
    streams = replica_streams(45, seeds=(11, 23))
    agent, args = built(betas, rhos)
    learner = trial.StreamLearner(agent, args)
    head = learner.heads["actor"]
    learner.begin(torch.cat([stream[0].x_next for stream in streams]))
    rho = torch.tensor(rhos, dtype=torch.float64, device=DEVICE)[:, None]
    beta = torch.tensor(betas, dtype=torch.float64, device=DEVICE)
    updates, recorded = [], {}
    rms_ema, trace = torch.zeros_like(head.trace), torch.zeros_like(head.trace)
    s_ema_sq = torch.zeros(2, dtype=torch.float64, device=DEVICE)
    crossed_done = False
    for t in range(45):
        item = stacked(streams, t)
        e_ref = sum((rho ** (t - 1 - k)) * u for k, u in enumerate(updates)) if updates else torch.zeros_like(trace)
        assert torch.allclose(head.e_upd, e_ref, atol=1e-12, rtol=1e-10), t
        if crossed_done:
            assert float(head.e_upd.norm(dim=1).min()) > 0.0  # never reset by an episode end
        delta = learner.td_error(item.x_transition, item.reward, item.terminated)
        gradient = head.flatten(learner.gradients(delta, item.native)["actor"])
        rms_ema = trial.RMS_BETA * rms_ema + (1 - trial.RMS_BETA) * gradient.square()
        trace = trial.GAMMA * trial.TRACE_LAMBDA * trace + gradient
        direction = trace / ((rms_ema / (1 - trial.RMS_BETA ** (t + 1))).sqrt() + trial.RMS_EPS)
        delta_hat = head.process_delta(delta)["processed_delta"]
        s = delta_hat * (direction * e_ref).sum(1)
        s_ema_sq = trial.RMS_BETA * s_ema_sq + (1 - trial.RMS_BETA) * s.square()
        s_rms = (s_ema_sq / (1 - trial.RMS_BETA ** (t + 1))).sqrt()
        s_hat = torch.clamp(s, -trial.CLIP_MULT * s_rms, trial.CLIP_MULT * s_rms) / s_rms.clamp_min(trial.NORM_FLOOR)
        before = [p.clone() for p in agent.actor.params]
        learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done,
                     observer=lambda _, plans: recorded.update(plans["actor"]))
        assert torch.allclose(recorded["s"], s, atol=1e-12, rtol=1e-9), t
        assert torch.allclose(recorded["s_hat"], s_hat, atol=1e-10, rtol=1e-9), t
        applied = delta_hat + beta * s_hat
        assert torch.allclose(recorded["processed_delta"], applied, atol=1e-10, rtol=1e-9), t
        update = recorded["update"]
        assert torch.allclose(update, (recorded["step"] * applied)[:, None] * direction, atol=1e-12, rtol=1e-9), t
        # Delta_theta_t is what was committed, before the retraction.
        moved = [p + part.reshape(p.shape) for p, part in zip(before, update.split(head.sizes, dim=1))]
        for (name, after, axis), value in zip(agent.actor.blocks(), moved):
            if axis is not None:
                value = value / torch.linalg.vector_norm(value, dim=-1 if axis == "row" else -2, keepdim=True)
            assert torch.allclose(after, value, atol=1e-12), (t, name)
        updates.append(update.clone())
        trace = trace * (1.0 - item.done)[:, None]
        crossed_done = crossed_done or bool(item.done.any())
    assert crossed_done
    assert torch.allclose(head.trace, trace, atol=1e-10)
    assert int(head.s_t[0]) == 45


def test_captured_agrees_with_eager_in_fp64():
    streams = replica_streams(40)
    kwargs = dict(betas=(0.0, 1.0, 2.0), rhos=(0.99, 0.9, 0.9999))
    _, eager = run_eager(streams, **kwargs)
    _, captured, runner = run_runner(streams, "captured", **kwargs)
    for left, right in zip(eager.state_tensors(), captured.state_tensors()):
        assert torch.allclose(left.double(), right.double(), atol=1e-9, rtol=1e-9)
    assert torch.isfinite(runner.ring[:40]).all()


def test_diagnostics_match_v3_for_the_beta_zero_replica():
    count = 14
    streams = replica_streams(count)
    a3, args3 = v3_built()
    l3 = v3.StreamLearner(a3, args3)
    d3 = v3.BoundDiagnostics(l3)
    a6, args6 = built()
    l6 = trial.StreamLearner(a6, args6)
    d6 = trial.BoundDiagnostics(l6)
    l3.begin(streams[0][0].x_next)
    l6.begin(torch.cat([stream[0].x_next for stream in streams]))
    for t in range(count):
        item, both = streams[0][t], stacked(streams, t)
        saved = [tensor.clone() for tensor in l6.state_tensors()]
        d3.measure(item.x_transition, item.native, item.reward, item.terminated, bool(item.done))
        d6.measure(both.x_transition, both.native, both.reward, both.terminated, both.done.bool())
        assert all(torch.equal(a, b) for a, b in zip(saved, l6.state_tensors()))
        l3.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done)
        l6.step(both.x_next, both.x_transition, both.native, both.reward, both.terminated, both.done)
    left, right = d3.flush(), d6.flush()
    assert set(left) == set(right)
    for name, value in left.items():
        assert torch.allclose(value.double(), right[name][0].double(), atol=1e-8, rtol=1e-7), name
        assert torch.isfinite(right[name]).all(), name


def test_interval_metrics_are_per_replica_and_finite():
    streams = replica_streams(30)
    agent, learner, runner = run_runner(streams, "eager")
    named = trial.interval_metrics(agent, learner, runner.ring[:30])
    for name, value in named.items():
        assert value.shape == (3,), name
        assert torch.isfinite(value).all(), name
    assert (named["credit/s_rms"] > 0).all() and named["credit/corr_delta_s"].abs().max() <= 1.0 + 1e-9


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


def test_args_and_run_names():
    with pytest.raises(ValueError):
        trial.validate_args(trial.Args(replicas=3))
    args = trial.validate_args(trial.Args(replicas=2, credit_betas=(0, 0.5), credit_rhos=(0.99, 0.9999), exp_name="x_v6"))
    name = trial.replica_run_name(args, 1, 1700000000)
    assert name == "HalfCheetah-v4__x_v6_r1_b0.5_rho0.9999__2__1700000000"
    assert parse_run_name(name) == ("HalfCheetah-v4", "x_v6_r1_b0.5_rho0.9999")
    default = trial.validate_args(trial.Args())
    assert len(default.credit_betas) == len(default.credit_rhos) == default.replicas == 8
