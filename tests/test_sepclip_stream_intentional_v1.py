"""Contract tests for SepClip Stream Intentional v1; run through mlq. CUDA is required: absence fails, it does not skip."""
import copy
import math
import os
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta, kl_divergence
from torch.utils._python_dispatch import TorchDispatchMode

from cleanrl import ppo_continuous_action_sepclip_stream_ac_v1 as s0
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_v1 as trial
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.cuda
D, A = 17, 6
DEVICE = "cuda"
TRIAL_PATH = Path(trial.__file__)
DECAY = 0.99 * 0.8


@pytest.fixture(autouse=True)
def seeded():
    assert torch.cuda.is_available(), "these tests must really run on CUDA"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(5)
    np.random.seed(5)


def spaces():
    return SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                           single_action_space=gym.spaces.Box(-1.0, 1.0, (A,)))


def built(dtype=torch.float64, seed=1, module=trial):
    torch.manual_seed(seed)
    agent = module.Agent(spaces()).to(DEVICE, dtype=dtype)
    agent.normalize_matrices()
    return agent, module.Args(compile=False)


def observations(count, dtype=torch.float64):
    return torch.randn(count, D, device=DEVICE, dtype=dtype)


def natives(count, dtype=torch.float64):
    return torch.rand(count, A, device=DEVICE, dtype=dtype).clamp(1e-6, 1.0 - 1e-6)


def fixed_transitions(count, dtype=torch.float64):
    torch.manual_seed(11)
    return [SimpleNamespace(x_next=observations(1, dtype), x_transition=observations(1, dtype), native=natives(1, dtype),
                            reward=0.3 * torch.randn((), device=DEVICE, dtype=dtype),
                            terminated=torch.tensor(float(t == 17), device=DEVICE, dtype=dtype),
                            done=torch.tensor(float(t in (9, 17)), device=DEVICE, dtype=dtype)) for t in range(count)]


def step_with(learner, item, **kwargs):
    return learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done, **kwargs)


def assert_close(left, right, tolerance=1e-9):
    assert torch.allclose(left.double(), right.double(), atol=tolerance, rtol=tolerance), (left - right).abs().max().item()


# --- Independent reference, written from optimizer.py's formulas; shares no code with the trainer. ---------------------
class SourceReference:
    """optimizer.py l53-136 in Python floats and NumPy, on per-block arrays, with its own order of operations."""

    def __init__(self, shapes, eta, normalize_delta, gamma=0.99, lamda=0.8):
        self.gl, self.eta, self.normalize_delta = gamma * lamda, eta, normalize_delta
        self.v = [np.zeros(s) for s in shapes]
        self.e = [np.zeros(s) for s in shapes]
        self.sigma, self.t_step, self.clip_t, self.clip_ema_sq, self.norm_t, self.delta_abs_ema = 0.0, 0, 0, 0.0, 0, 0.0

    def step(self, grads, delta, params, reset=False):
        self.t_step += 1
        v_hats, norm_grad = [], 0.0
        for i, g in enumerate(grads):
            self.v[i] = 0.999 * self.v[i] + (1.0 - 0.999) * g * g
            v_hat = np.sqrt(self.v[i] / (1.0 - 0.999 ** self.t_step)) + 1e-8
            v_hats.append(v_hat)
            norm_grad += float((g * g / v_hat).sum())
        z_sum = 0.0
        for i, g in enumerate(grads):
            self.e[i] = self.gl * self.e[i] + g
            z_sum += float((self.e[i] * self.e[i] / v_hats[i]).sum())
        self.sigma += (1 - self.gl) * (norm_grad - self.sigma)
        sigma_bc = self.sigma / (1 - self.gl ** self.t_step)
        step_size = self.eta / max(math.sqrt(sigma_bc * z_sum), 1e-8)
        self.clip_t += 1
        self.clip_ema_sq = 0.9998 * self.clip_ema_sq + (1.0 - 0.9998) * delta * delta
        cap = 20.0 * math.sqrt(self.clip_ema_sq / (1.0 - 0.9998 ** self.clip_t))
        safe = math.copysign(min(abs(delta), cap), delta)
        clipped = abs(delta) > cap
        if self.normalize_delta:
            self.norm_t += 1
            self.delta_abs_ema = 0.9998 * self.delta_abs_ema + (1.0 - 0.9998) * abs(safe)
            safe = safe / max(self.delta_abs_ema / (1.0 - 0.9998 ** self.norm_t), 1e-12)
        for i in range(len(params)):
            params[i] = params[i] + safe * step_size * self.e[i] / v_hats[i]
            if reset:
                self.e[i] = np.zeros_like(self.e[i])
        return dict(step=step_size, processed=safe, sigma_hat=sigma_bc, A=norm_grad, B=z_sum, clipped=clipped)


def toy_script(steps=620, seed=3):
    """Deltas and three gradient blocks of very different scales, with a zero first gradient, ends and one outlier."""
    rng = np.random.default_rng(seed)
    script = []
    for t in range(steps):
        scale = 0.0 if t == 0 else 1.0
        grads = [scale * rng.normal(size=(4, 3)), scale * 1e-7 * rng.normal(size=(5,)), scale * np.array(rng.normal())]
        delta = 1e-14 if t == 0 else float(rng.normal(0.0, 0.5))
        if t == 500:
            delta = -5000.0
        script.append((grads, delta, t in (40, 301, 520)))
    return script


def toy_agrees(module, normalize_delta, eta=0.05, steps=620):
    """True if the module's head follows the reference at each step and in all final state."""
    script = toy_script(steps)
    shapes = [g.shape for g in script[0][0]]
    rng = np.random.default_rng(9)
    starts = [rng.normal(size=s) for s in shapes]
    params = [torch.as_tensor(s, device=DEVICE, dtype=torch.float64).clone() for s in starts]
    ref_params = list(starts)
    reference = SourceReference(shapes, eta, normalize_delta)
    head = module.IntentionalHead(params, eta, normalize_delta, decay=DECAY)
    for grads, delta, done in script:
        expected = reference.step(grads, delta, ref_params, reset=done)
        flat = head.flatten([torch.as_tensor(g, device=DEVICE, dtype=torch.float64) for g in grads])
        plan = head.plan(flat, torch.tensor(delta, device=DEVICE, dtype=torch.float64))
        head.commit(plan)
        head.clear(torch.tensor(0.0 if done else 1.0, device=DEVICE, dtype=torch.float64))
        for name, value in (("step", expected["step"]), ("processed_delta", expected["processed"]),
                            ("sigma_hat", expected["sigma_hat"]), ("grad_energy", expected["A"]),
                            ("trace_energy", expected["B"])):
            if not math.isclose(plan[name].item(), value, rel_tol=1e-10, abs_tol=1e-300):
                return False
        if bool(plan["delta_clipped"].item()) != expected["clipped"]:
            return False
    tensors = [(p, r) for p, r in zip(params, ref_params)] + [
        (block, r) for block, r in zip(head.unflatten(head.rms_ema), reference.v)] + [
        (block, r) for block, r in zip(head.unflatten(head.trace), reference.e)]
    for tensor, array in tensors:
        if not np.allclose(tensor.cpu().numpy(), array, rtol=1e-10, atol=1e-14):
            return False
    scalars = ((head.sigma, reference.sigma), (head.clip_ema_sq, reference.clip_ema_sq),
               (head.delta_abs_ema, reference.delta_abs_ema), (head.t_step, reference.t_step),
               (head.clip_t, reference.clip_t), (head.norm_t, reference.norm_t))
    return all(math.isclose(tensor.item(), value, rel_tol=1e-10, abs_tol=1e-300) for tensor, value in scalars)


def hand_retract(net):
    with torch.no_grad():
        for branch in (net.first[0], net.second[0]):
            for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                weight.copy_(weight / weight.norm(dim=dim, keepdim=True))
        net.head[0].weight.copy_(F.normalize(net.head[0].weight, dim=1))


def learner_agrees(module, steps=30, tolerance=1e-6):
    """A real network: autograd gradients, the reference optimizer and a hand retraction, against the learner."""
    agent, args = built(module=module)
    twin = copy.deepcopy(agent)
    learner = module.StreamLearner(agent, args)
    params = {label: [p for _, p, _ in getattr(twin, label).blocks()] for label in ("critic", "actor")}
    refs = {"critic": SourceReference([tuple(p.shape) for p in params["critic"]], 0.5, False),
            "actor": SourceReference([tuple(p.shape) for p in params["actor"]], 0.05, True)}
    torch.manual_seed(77)
    x = observations(1)
    learner.begin(x)
    for item in fixed_transitions(steps):
        value = twin.critic.tape(x)["y"].sum()
        with torch.no_grad():
            target = twin.critic.tape(item.x_transition)["y"].sum()
        delta = (item.reward + 0.99 * (1.0 - item.terminated) * target - value).item()
        y = twin.actor.tape(x)["y"]
        a, b = (F.softplus(y) + 1.0).chunk(2, dim=-1)
        dist = Beta(a, b)
        objective = dist.log_prob(item.native).sum() + 0.01 * dist.entropy().sum() * math.copysign(1.0, delta)
        grads = {"critic": torch.autograd.grad(value, params["critic"]), "actor": torch.autograd.grad(objective, params["actor"])}
        for label in ("critic", "actor"):
            arrays = [p.detach().cpu().numpy() for p in params[label]]
            refs[label].step([g.cpu().numpy() for g in grads[label]], delta, arrays, reset=bool(item.done.item()))
            with torch.no_grad():
                for p, array in zip(params[label], arrays):
                    p.copy_(torch.as_tensor(array, device=DEVICE))
            hand_retract(getattr(twin, label))
        step_with(learner, item)
        x = item.x_next
    for mine, theirs in zip(agent.parameters(), twin.parameters()):
        if not torch.allclose(mine, theirs, rtol=tolerance, atol=tolerance):
            return False
    return True


@pytest.mark.parametrize("normalize_delta, eta", ((False, 0.5), (True, 0.05)), ids=("value", "policy"))
def test_head_follows_the_independent_reference_on_a_toy(normalize_delta, eta):
    assert toy_agrees(trial, normalize_delta, eta)


def test_toy_script_reaches_the_clip_the_floors_and_episode_ends():
    script = toy_script()
    reference = SourceReference([g.shape for g in script[0][0]], 0.05, True)
    params = [np.zeros(g.shape) for g in script[0][0]]
    records = [reference.step(g, d, params, reset=r) for g, d, r in script]
    assert records[500]["clipped"] and sum(r["clipped"] for r in records) == 1
    assert records[0]["step"] == 0.05 / 1e-8, "the step floor is active at the zero gradient"
    assert math.isclose(records[0]["processed"], 1e-14 / 1e-12), "the delta scale floor is active"


def test_learner_follows_the_reference_on_the_real_network_with_autograd():
    assert learner_agrees(trial)


HEAD_MUTATIONS = {
    "rms_beta": ("RMS_BETA = 0.999", "RMS_BETA = 0.99"),
    "rms_eps": ("RMS_EPS = 1e-8", "RMS_EPS = 1e-6"),
    "step_floor": ("STEP_FLOOR = 1e-8", "STEP_FLOOR = 1e-6"),
    "clip_mult": ("CLIP_MULT = 20.0", "CLIP_MULT = 10.0"),
    "clip_beta": ("CLIP_BETA = 0.9998", "CLIP_BETA = 0.999"),
    "norm_beta": ("NORM_BETA = 0.9998", "NORM_BETA = 0.999"),
    "norm_floor": ("NORM_FLOOR = 1e-12", "NORM_FLOOR = 1e-16"),
    "rms_no_bias": ("(rms_ema / bias_correction(t_step, RMS_BETA).to(dtype)).sqrt()", "rms_ema.sqrt()"),
    "rms_no_sqrt": ("(rms_ema / bias_correction(t_step, RMS_BETA).to(dtype)).sqrt()", "(rms_ema / bias_correction(t_step, RMS_BETA).to(dtype))"),
    "a_uses_trace": ("grad_energy = (squared / rms).sum().double()", "grad_energy = (trace * direction).sum().double()"),
    "b_uses_gradient": ("trace_energy = (trace * direction).sum().double()", "trace_energy = (squared / rms).sum().double()"),
    "sigma_rate": ("(1.0 - self.decay) * (grad_energy - self.sigma)", "(1.0 - RMS_BETA) * (grad_energy - self.sigma)"),
    "sigma_no_bias": ("sigma_hat = sigma / bias_correction(t_step, self.decay)", "sigma_hat = sigma"),
    "sigma_literal_eq11": ("sigma_hat = sigma / bias_correction(t_step, self.decay)", "sigma_hat = sigma / (1.0 - self.decay)"),
    "step_no_sqrt": ("step = self.eta / (sigma_hat * trace_energy).sqrt()", "step = self.eta / (sigma_hat * trace_energy)"),
    "direction_no_rms": ("direction = trace / rms", "direction = trace"),
    "no_trace": ("trace = self.decay * self.trace + gradient", "trace = gradient"),
    "clip_before_ema": ("delta_rms = (clip_ema_sq / bias", "delta_rms = (self.clip_ema_sq / bias"),
    "clip_no_bias": ("delta_rms = (clip_ema_sq / bias_correction(clip_t, CLIP_BETA)).sqrt()", "delta_rms = clip_ema_sq.sqrt()"),
    "abs_ema_of_raw": ("(1.0 - NORM_BETA) * clipped.abs()", "(1.0 - NORM_BETA) * delta.abs()"),
    "abs_no_bias": ("delta_abs_hat = delta_abs_ema / bias_correction(norm_t, NORM_BETA)", "delta_abs_hat = delta_abs_ema"),
    "no_delta_scale": ("processed_delta=clipped / delta_abs_hat.clamp_min(NORM_FLOOR)", "processed_delta=clipped"),
    "no_trace_clear": ("self.trace.mul_(live)", "pass"),
    "episode_clears_sigma": ("self.trace.mul_(live)", "self.trace.mul_(live); self.sigma.mul_(live)"),
    "episode_clears_rms": ("self.trace.mul_(live)", "self.trace.mul_(live); self.rms_ema.mul_(live)"),
    "episode_clears_counter": ("self.trace.mul_(live)", "self.trace.mul_(live); self.t_step.mul_(live.long())"),
    "episode_clears_clip": ("self.trace.mul_(live)", "self.trace.mul_(live); self.clip_ema_sq.mul_(live)"),
    "episode_clears_abs": ("self.trace.mul_(live)", "self.trace.mul_(live); self.delta_abs_ema.mul_(live)"),
}
LEARNER_MUTATIONS = {
    "value_eta_is_actor_eta": ('IntentionalHead(self.params["critic"], args.eta_value,', 'IntentionalHead(self.params["critic"], args.eta_actor,'),
    "critic_scales_delta": ('args.eta_value, normalize_delta=False)', 'args.eta_value, normalize_delta=True)'),
    "actor_keeps_delta": ('args.eta_actor, normalize_delta=True)', 'args.eta_actor, normalize_delta=False)'),
    "no_entropy": ("ENTROPY_TAU = 0.01", "ENTROPY_TAU = 0.0"),
    "entropy_ignores_sign": ("self.tau, torch.sign(delta))", "self.tau, torch.ones_like(delta))"),
    "lambda": ("TRACE_LAMBDA = 0.8", "TRACE_LAMBDA = 0.9"),
    "no_retraction": ("        self.agent.normalize_matrices()\n        self.advance", "        self.advance"),
    "bootstrap_termination": ('self.gamma * (1.0 - terminated) * peek["y"].sum() - self.tapes', 'self.gamma * peek["y"].sum() - self.tapes'),
}


def load_mutant(old, new):
    text = TRIAL_PATH.read_text()
    assert text.count(old) == 1, old
    name = f"_mutant_{abs(hash((old, new)))}"
    module = types.ModuleType(name)
    module.__file__ = str(TRIAL_PATH)
    sys.modules[name] = module
    exec(compile(text.replace(old, new), str(TRIAL_PATH), "exec"), module.__dict__)
    return module


@pytest.mark.parametrize("name", HEAD_MUTATIONS)
def test_reference_catches_head_mutation(name):
    module = load_mutant(*HEAD_MUTATIONS[name])
    assert not (toy_agrees(module, True) and toy_agrees(module, False, 0.5)), name


@pytest.mark.parametrize("name", LEARNER_MUTATIONS)
def test_reference_catches_learner_mutation(name):
    assert not learner_agrees(load_mutant(*LEARNER_MUTATIONS[name])), name


# --- Formula pieces stated directly. ------------------------------------------------------------------------------------
def scalar(value):
    return torch.tensor(value, device=DEVICE, dtype=torch.float64)


def small_head(normalize_delta=False, eta=0.5):
    return trial.IntentionalHead([torch.zeros(3, device=DEVICE, dtype=torch.float64)], eta, normalize_delta)


def test_first_step_is_fully_bias_corrected():
    head = small_head()
    g = torch.tensor([3.0, -4.0, 0.0], device=DEVICE, dtype=torch.float64)
    plan = head.plan(g, scalar(0.25))
    assert_close(plan["rms"], g.abs() + 1e-8, 1e-12)
    grad_energy = (g.square() / (g.abs() + 1e-8)).sum()
    assert_close(plan["sigma_hat"], grad_energy, 1e-12)
    assert_close(plan["step"], 0.5 / grad_energy, 1e-12)
    assert_close(plan["processed_delta"], scalar(0.25), 1e-15)


def test_bias_correction_uses_the_step_count_on_a_constant_stream():
    head = small_head()
    g = torch.tensor([2.0, -1.0, 0.5], device=DEVICE, dtype=torch.float64)
    for _ in range(25):
        plan = head.plan(g, scalar(1.0))
        head.commit(plan)
        assert_close(plan["rms"], g.abs() + 1e-8, 1e-10)  # A constant stream's corrected EMA is the constant.
    assert head.t_step.item() == 25
    assert_close(head.sigma / (1.0 - DECAY ** 25), plan["grad_energy"], 1e-10)


def test_delta_clip_and_ema_abs_by_hand():
    head = small_head(normalize_delta=True)
    g = torch.ones(3, device=DEVICE, dtype=torch.float64)
    ema, absolute = 0.0, 0.0
    for t in range(1, 1001):
        delta = 1.0 if t < 1000 else 1000.0
        plan = head.plan(g, scalar(delta))
        head.commit(plan)
        ema = 0.9998 * ema + 0.0002 * delta * delta
    rms = math.sqrt(ema / (1.0 - 0.9998 ** 1000))
    cap = 20.0 * rms
    assert cap < 1000.0 and plan["delta_clipped"].item() == 1.0
    assert_close(plan["delta_rms"], scalar(rms), 1e-9)
    for t in range(1, 1001):
        absolute = 0.9998 * absolute + 0.0002 * (1.0 if t < 1000 else cap)
    hat = absolute / (1.0 - 0.9998 ** 1000)
    assert_close(plan["delta_abs_hat"], scalar(hat), 1e-9)
    assert_close(plan["processed_delta"], scalar(cap / hat), 1e-9)


def test_value_head_clips_without_scaling_and_leaves_scale_state_alone():
    head = small_head(normalize_delta=False)
    plan = head.plan(torch.ones(3, device=DEVICE, dtype=torch.float64), scalar(-0.3))
    head.commit(plan)
    assert plan["processed_delta"].item() == -0.3
    assert head.norm_t.item() == 0 and head.delta_abs_ema.item() == 0.0


def test_trace_recursion_clear_comes_after_the_update_and_only_clears_the_trace():
    agent, args = built()
    learner = trial.StreamLearner(agent, args)
    learner.begin(observations(1))
    transitions = fixed_transitions(11)
    for item in transitions[:9]:
        step_with(learner, item)
    before = learner.heads["critic"].trace.clone()
    seen = {}

    def observer(delta, plans):
        seen["plan"] = plans["critic"]
        seen["gradient"] = learner.heads["critic"].flatten(learner.gradients(delta, transitions[9].native)["critic"])

    params = [p.clone() for p in learner.params["critic"]]
    step_with(learner, transitions[9], observer=observer)  # done=1
    assert_close(seen["plan"]["trace"], DECAY * before + seen["gradient"], 1e-12)
    assert torch.count_nonzero(before).item() > 0, "the done step's update uses the full trace"
    assert any(not torch.equal(p, q) for p, q in zip(params, learner.params["critic"]))
    assert torch.count_nonzero(learner.heads["critic"].trace).item() == 0

    def observer_after(delta, plans):
        seen["after"] = plans["critic"]
        seen["gradient_after"] = learner.heads["critic"].flatten(learner.gradients(delta, transitions[10].native)["critic"])

    step_with(learner, transitions[10], observer=observer_after)
    assert_close(seen["after"]["trace"], seen["gradient_after"], 1e-15)


def test_statistics_persist_across_episode_boundaries():
    """The same gradients and deltas with and without ends: every statistic matches and only the trace differs."""
    runs = []
    for ends in (False, True):
        head = small_head(normalize_delta=True)
        torch.manual_seed(3)
        for t in range(40):
            plan = head.plan(torch.randn(3, device=DEVICE, dtype=torch.float64), scalar(0.5 + 0.01 * t))
            head.commit(plan)
            head.clear(scalar(0.0 if ends and t % 7 == 6 else 1.0))
        runs.append(head)
    plain, ended = runs
    for name in ("rms_ema", "t_step", "clip_t", "norm_t", "clip_ema_sq", "delta_abs_ema"):
        assert torch.equal(getattr(plain, name), getattr(ended, name)), name
    # sigma depends only on g and rms, so it survives too; the trace must not match.
    assert_close(plain.sigma, ended.sigma, 1e-14)
    assert not torch.equal(plain.trace, ended.trace)
    assert plain.t_step.item() == 40 and plain.sigma.item() > 0.0


def test_begin_of_a_stream_keeps_optimizer_statistics():
    agent, args = built()
    learner = trial.StreamLearner(agent, args)
    learner.begin(observations(1))
    for item in fixed_transitions(4):
        step_with(learner, item)
    sigma = learner.heads["actor"].sigma.clone()
    learner.begin(observations(1))
    assert torch.equal(sigma, learner.heads["actor"].sigma) and learner.heads["actor"].t_step.item() == 4


def test_algorithm_and_literal_eq11_are_distinct_and_labelled():
    """The applied step uses the Algorithm's EMA; Eq. 11's sum gives the smaller logged step, by 2.19 at steady state."""
    head = small_head()
    torch.manual_seed(4)
    discounted = 0.0
    ratios = []
    for _ in range(60):
        plan = head.plan(torch.randn(3, device=DEVICE, dtype=torch.float64), scalar(0.5))
        head.commit(plan)
        discounted = DECAY * discounted + plan["grad_energy"].item()
        literal = 0.5 / math.sqrt(discounted * plan["trace_energy"].item())
        assert math.isclose(plan["step_literal_eq11"].item(), literal, rel_tol=1e-10)
        ratios.append(plan["step"].item() / literal)
    assert math.isclose(ratios[0], 1.0, rel_tol=1e-10)
    assert math.isclose(ratios[-1], math.sqrt(1.0 / (1.0 - DECAY)), rel_tol=1e-6)
    assert 2.19 < ratios[-1] < 2.20


def saved_copy(learner):
    return {label: learner.heads[label].state_dict() for label in trial.LABELS}


def test_serialization_roundtrip_continues_bitwise_and_holds_every_attribute(tmp_path):
    agent, args = built()
    learner = trial.StreamLearner(agent, args)
    learner.begin(observations(1))
    transitions = fixed_transitions(16)
    for item in transitions[:8]:
        step_with(learner, item)
    path = tmp_path / "state.pt"
    obs_norm, rew_norm = trial.VectorObsNorm(1, (D,)), trial.VectorRewardNorm(1, 0.99)
    trial.save_final_state(path, agent, learner, obs_norm, rew_norm, 8, args)
    saved = torch.load(path, weights_only=False)
    assert saved["sigma_form"] == "algorithm_ema_not_literal_eq11" and saved["source_commit"].startswith("e86e26fd")
    for label, optimizer in saved["optimizer"].items():
        assert set(optimizer) == {"rms_ema", "trace", "sigma", "clip_ema_sq", "delta_abs_ema", "t_step", "clip_t", "norm_t"}
        assert optimizer["t_step"].item() == 8 and optimizer["clip_t"].item() == 8
        assert optimizer["sigma"].item() > 0.0 and optimizer["clip_ema_sq"].item() > 0.0
        assert optimizer["sigma"].dtype == torch.float64
    assert saved["optimizer"]["actor"]["norm_t"].item() == 8 and saved["optimizer"]["actor"]["delta_abs_ema"].item() > 0.0
    assert saved["optimizer"]["critic"]["norm_t"].item() == 0

    fresh_agent, _ = built(seed=99)
    fresh_agent.actor.load_state_dict(saved["actor"])
    fresh_agent.critic.load_state_dict(saved["critic"])
    fresh = trial.StreamLearner(fresh_agent, args)
    for label in trial.LABELS:
        fresh.heads[label].load_state_dict(saved["optimizer"][label])
        fresh.tapes[label] = {k: v.clone() for k, v in learner.tapes[label].items()}
    for item in transitions[8:]:
        step_with(learner, item)
        step_with(fresh, item)
    for left, right in zip(learner.state_tensors(), fresh.state_tensors()):
        assert torch.equal(left, right)


def test_scalars_are_fp64_and_entrywise_state_takes_the_parameter_dtype():
    agent, args = built(dtype=torch.float32)
    head = trial.StreamLearner(agent, args).heads["actor"]
    assert head.sigma.dtype == head.clip_ema_sq.dtype == head.delta_abs_ema.dtype == torch.float64
    assert head.rms_ema.dtype == head.trace.dtype == torch.float32


# --- Beta score and gradients. ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("edge", (None, 1e-6, 1.0 - 1e-6), ids=("interior", "clamped_low", "clamped_high"))
@pytest.mark.parametrize("tau, sign", ((0.0, 0.0), (0.01, 1.0), (0.01, -1.0)), ids=("score", "entropy_up", "entropy_down"))
def test_beta_score_and_entropy_gradient_match_autograd_per_block(edge, tau, sign):
    agent, _ = built()
    net = agent.actor
    x, native = observations(1), natives(1)
    if edge is not None:
        native[..., 0] = edge
    with torch.no_grad():
        tape = net.tape(x)
        hand = net.vjp(tape, trial.actor_cotangent(tape["y"], native, tau, torch.tensor(sign, device=DEVICE, dtype=x.dtype)))
    y = net.tape(x)["y"]
    a, b = (F.softplus(y) + 1.0).chunk(2, dim=-1)
    dist = Beta(a, b)
    objective = dist.log_prob(native).sum() + tau * sign * dist.entropy().sum()
    auto = torch.autograd.grad(objective, [p for _, p, _ in net.blocks()])
    for left, right in zip(hand, auto):
        assert_close(left, right, 1e-8)


def test_critic_hand_gradient_matches_autograd_per_block():
    agent, _ = built()
    x = observations(1)
    with torch.no_grad():
        tape = agent.critic.tape(x)
        hand = agent.critic.vjp(tape, torch.ones_like(tape["y"]))
    auto = torch.autograd.grad(agent.critic.tape(x)["y"].sum(), [p for _, p, _ in agent.critic.blocks()])
    for left, right in zip(hand, auto):
        assert_close(left, right, 1e-11)


# --- First-step parity with S0: everything unrelated to the optimizer. --------------------------------------------------
def s0_learner(dtype=torch.float32):
    torch.manual_seed(1)
    args = s0.Args(compile=False)
    agent = s0.Agent(spaces(), args).to(DEVICE, dtype=dtype)
    agent.normalize_matrices()
    return agent, s0.StreamLearner(agent, args)


def test_first_step_parity_with_s0_is_bitwise_outside_the_optimizer():
    other_agent, other = s0_learner()
    agent, args = built(dtype=torch.float32)
    learner = trial.StreamLearner(agent, args)
    for label in trial.LABELS:
        mine, theirs = getattr(agent, label).state_dict(), getattr(other_agent, label).state_dict()
        assert list(mine) == list(theirs)
        for name in mine:
            assert torch.equal(mine[name], theirs[name]), name
    torch.manual_seed(77)
    x, item = observations(1, torch.float32), fixed_transitions(1, torch.float32)[0]
    with torch.no_grad():
        assert torch.equal(learner.begin(x), other.begin(x))
        for label in trial.LABELS:
            for name, value in learner.tapes[label].items():
                assert torch.equal(value, other.tapes[label][name]), name
        delta = learner.td_error(item.x_transition, item.reward, item.terminated)
        assert torch.equal(delta, other.td_error(item.x_transition, item.reward, item.terminated))
        mine, theirs = learner.gradients(delta, item.native), other.gradients(delta, item.native)
    for label in trial.LABELS:
        assert [n for n, *_ in getattr(agent, label).blocks()] == [n for n, *_ in getattr(other_agent, label).blocks()]
        for left, right in zip(mine[label], theirs[label]):
            assert torch.equal(left, right)
    # The retraction, on the same unnormalized weights.
    with torch.no_grad():
        for left, right in zip(agent.parameters(), other_agent.parameters()):
            noise = 0.01 * torch.randn_like(left)
            left.add_(noise)
            right.add_(noise)
        agent.normalize_matrices()
        other_agent.normalize_matrices()
    for left, right in zip(agent.parameters(), other_agent.parameters()):
        assert torch.equal(left, right)
    # Shared contract objects are S0's own.
    assert trial.make_beta_sampler is s0.make_beta_sampler and trial.VectorObsNorm is s0.VectorObsNorm
    assert trial.VectorRewardNorm is s0.VectorRewardNorm and trial.make_mujoco_vector_env is s0.make_mujoco_vector_env


class ScriptedEnv:
    """Distinct raw values each step, a truncation and a termination whose final obs differ."""

    def __init__(self, truncate_at=2, terminate_at=4):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (D,))
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (A,))
        self.truncate_at, self.terminate_at = truncate_at, terminate_at
        self.t, self.actions = 0, []
        self.rng = np.random.default_rng(9)

    def _obs(self):
        return self.rng.normal(1.0, 3.0, (1, D))

    def reset(self, seed=None):
        return self._obs(), {}

    def step(self, action):
        self.actions.append(np.array(action, copy=True))
        t, self.t = self.t, self.t + 1
        obs, reward = self._obs(), self.rng.normal(0.5, 2.0, 1)
        terms, truncs = np.array([t == self.terminate_at]), np.array([t == self.truncate_at])
        infos = {}
        if terms[0] or truncs[0]:
            infos = {"final_observation": np.array([self._obs()[0]]), "_final_observation": np.array([True]),
                     "final_info": [{"episode": {"r": np.array([float(t)]), "l": np.array([t + 1])}}]}
        return obs, reward, terms, truncs, infos

    def close(self):
        pass


def run_scripted(module, monkeypatch, directory, compile_flag, steps=6):
    env = ScriptedEnv()
    monkeypatch.chdir(directory)
    monkeypatch.setattr(module, "make_training_env", lambda args, run_name: env)
    staged = []
    original = module.StepRunner.stage

    def record(self, *fields):
        staged.append([np.array(field, copy=True) for field in fields])
        original(self, *fields)

    monkeypatch.setattr(module.StepRunner, "stage", record)
    module.main(module.Args(compile=compile_flag, exp_name="scripted", total_timesteps=steps, log_interval_steps=3,
                            diag_interval_steps=3, diag_window=1))
    return env, staged, next((Path(directory) / "runs").iterdir())


@pytest.mark.parametrize("compile_flag", (False, True), ids=("eager", "captured"))
def test_main_first_step_matches_s0_and_later_steps_do_not(compile_flag, tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    env_a, staged_a, _ = run_scripted(s0, monkeypatch, tmp_path / "a", compile_flag)
    env_b, staged_b, run_b = run_scripted(trial, monkeypatch, tmp_path / "b", compile_flag)
    assert np.array_equal(env_a.actions[0], env_b.actions[0]), "the first action comes from identical init and sampler"
    for left, right in zip(staged_a[0], staged_b[0]):
        assert np.array_equal(left, right)
    assert not np.array_equal(env_a.actions[1], env_b.actions[1]), "the optimizers do differ after the first update"
    saved = torch.load(run_b / "final_state.pt", weights_only=False)
    assert saved["optimizer"]["actor"]["t_step"].item() == 6
    assert saved["optimizer"]["critic"]["t_step"].item() == 6


# --- Retraction-aware functional change, on real updates. ---------------------------------------------------------------
def advanced_learner(steps=6, dtype=torch.float64):
    agent, args = built(dtype=dtype)
    learner = trial.StreamLearner(agent, args)
    torch.manual_seed(77)
    learner.begin(observations(1, dtype))
    transitions = fixed_transitions(steps + 3, dtype)
    for item in transitions[:steps]:
        step_with(learner, item)
    return agent, learner, transitions[steps:]


def test_functional_diagnostics_equal_the_real_update_on_the_same_transition():
    agent, learner, (item, *_) = advanced_learner()
    diagnostics = trial.BoundDiagnostics(learner)
    x_t = learner.tapes["critic"]["first_in"].clone()
    y_critic, y_actor = learner.tapes["critic"]["y"].clone(), learner.tapes["actor"]["y"].clone()
    row = diagnostics.evaluate(item.x_transition, item.native, item.reward, item.terminated)
    next_old = agent.critic.tape(item.x_transition)["y"].sum()
    delta_old = item.reward + 0.99 * (1.0 - item.terminated) * next_old - y_critic.sum()
    params_old = {label: [p.clone() for p in learner.params[label]] for label in trial.LABELS}
    recorded = {}
    step_with(learner, item, observer=lambda delta, plans: recorded.update(plans))

    with torch.no_grad():
        value_new = agent.critic.tape(x_t)["y"].sum()
        next_new = agent.critic.tape(item.x_transition)["y"].sum()
        y_new = agent.actor.tape(x_t)["y"]
    delta_new = item.reward + 0.99 * (1.0 - item.terminated) * next_new - value_new
    assert_close(row["functional/critic_change"], value_new - y_critic.sum(), 1e-12)
    assert_close(row["bound/xi_measured"], (delta_old - delta_new) / delta_old, 1e-10)
    assert_close(row["bound/delta_sign_flip_frac"], (delta_old * delta_new < 0).double(), 0.0)
    old = Beta(*(F.softplus(y_actor) + 1.0).chunk(2, dim=-1))
    new = Beta(*(F.softplus(y_new) + 1.0).chunk(2, dim=-1))
    log_change = (new.log_prob(item.native) - old.log_prob(item.native)).sum()
    assert_close(row["functional/actor_change"], log_change, 1e-10)
    assert_close(row["bound/policy_kl"], kl_divergence(old, new).sum(), 1e-10)
    intended = 0.05 * recorded["actor"]["processed_delta"]
    assert_close(row["functional/actor_over_intended"], log_change / intended, 1e-9)
    for label in trial.LABELS:
        actual = sum((new_p - old_p).abs().sum() for new_p, old_p in zip(learner.params[label], params_old[label]))
        assert_close(row[f"functional/{label}_update_l1_actual"], actual, 1e-10)
        assert_close(row[f"functional/{label}_update_l1_raw"], recorded[label]["update_l1"], 1e-10)
        assert row[f"functional/{label}_update_l1_actual"].item() != row[f"functional/{label}_update_l1_raw"].item()


@pytest.mark.parametrize("label", trial.LABELS)
def test_projected_direction_predicts_small_updates_and_the_preretraction_proxy_does_not(label):
    agent, learner, (item, *_) = advanced_learner()
    diagnostics = trial.BoundDiagnostics(learner)
    name = f"functional/{label}"
    errors, row = [], None
    for scale in (1e-2, 1e-3, 1e-4, 1e-5):
        row = diagnostics.evaluate(item.x_transition, item.native, item.reward, item.terminated, scale=scale)
        errors.append((row[f"{name}_projected_over_intended"] - row[f"{name}_over_intended"]).abs().item())
    assert errors[-1] < 0.02 * errors[0], errors
    assert errors[-1] < 1e-3, errors
    assert row[f"{name}_projected_actual_cos"].item() > 1.0 - 1e-5
    # In the same limit the actual change settles on the projected value, away from the pre-retraction proxy.
    gap = (row[f"{name}_preretraction_over_intended"] - row[f"{name}_over_intended"]).abs().item()
    assert gap > 50 * errors[-1], (gap, errors[-1])


def test_radial_proxy_is_not_a_bound_under_the_projection():
    """Hand toy: |<g, P rho g>| exceeds <g, rho g>, so sigma's Cauchy-Schwarz term need not bound the retracted change."""
    w = torch.nn.Parameter(torch.tensor([[1.0, 1.0]], device=DEVICE, dtype=torch.float64) / math.sqrt(2.0))
    g = torch.tensor([[1.0, -2.0]], device=DEVICE, dtype=torch.float64)
    rho = torch.tensor([[1.0, 0.1]], device=DEVICE, dtype=torch.float64)
    projected = trial.tangent([("w", w, "row")], [rho * g])[0]
    actual = (g * projected).sum().abs().item()
    proxy = (rho * g * g).sum().item()  # z = g, so sqrt(sigma B) is this.
    assert math.isclose(actual, 1.8, rel_tol=1e-12) and math.isclose(proxy, 1.4, rel_tol=1e-12)
    assert actual > proxy


def test_aggregate_is_the_sampled_eq9_over_past_states_and_ends_with_the_episode():
    agent, learner, items = advanced_learner()
    diagnostics = trial.BoundDiagnostics(learner)
    first, second, third = items
    zero = torch.zeros_like(first.done)
    x_first = learner.tapes["critic"]["first_in"].clone()
    diagnostics.measure(first.x_transition, first.native, first.reward, first.terminated, False)
    step_with(learner, SimpleNamespace(**{**vars(first), "done": zero, "terminated": zero}))
    x_second = learner.tapes["critic"]["first_in"].clone()
    row = diagnostics.evaluate(second.x_transition, second.native, second.reward, second.terminated)
    with torch.no_grad():
        old = [agent.critic.tape(x)["y"].sum() for x in (x_first, x_second)]
        log_old = [trial.beta_log_prob(agent.actor.tape(x)["y"], n).sum() for x, n in ((x_first, first.native), (x_second, second.native))]
    recorded = {}
    step_with(learner, second, observer=lambda delta, plans: recorded.update(plans))
    with torch.no_grad():
        new = [agent.critic.tape(x)["y"].sum() for x in (x_first, x_second)]
        log_new = [trial.beta_log_prob(agent.actor.tape(x)["y"], n).sum() for x, n in ((x_first, first.native), (x_second, second.native))]
    critic = (DECAY * (new[0] - old[0]).square() + (new[1] - old[1]).square()).sqrt()
    assert_close(row["functional/critic_aggregate_over_intended"], critic / (0.5 * recorded["critic"]["processed_delta"].abs()), 1e-9)
    actor = (DECAY * (log_new[0] - log_old[0]).square() + (log_new[1] - log_old[1]).square()).sqrt()
    assert_close(row["functional/actor_aggregate_over_intended"], actor / (0.05 * recorded["actor"]["processed_delta"].abs()), 1e-8)
    assert len(diagnostics.history) == 1
    diagnostics.measure(third.x_transition, third.native, third.reward, third.terminated, True)
    assert len(diagnostics.history) == 0
    assert all(torch.isfinite(value) for value in diagnostics.flush().values())


def test_diagnostics_leave_the_trajectory_bitwise_identical_eager():
    states = []
    for diagnosing in (False, True):
        agent, args = built(dtype=torch.float32)
        learner = trial.StreamLearner(agent, args)
        transitions = fixed_transitions(30, torch.float32)  # Reseeds, so it comes before the RNG snapshot.
        torch.manual_seed(77)
        learner.begin(observations(1, torch.float32))
        diagnostics = trial.BoundDiagnostics(learner)
        rng_before = torch.cuda.get_rng_state()
        for item in transitions:
            if diagnosing:
                diagnostics.measure(item.x_transition, item.native, item.reward, item.terminated, bool(item.done.item()))
            step_with(learner, item)
        assert torch.equal(rng_before, torch.cuda.get_rng_state())
        states.append([t.clone() for t in learner.state_tensors()])
    for left, right in zip(*states):
        assert torch.equal(left, right)


# --- Capture. -----------------------------------------------------------------------------------------------------------
def staged(runner, item):
    runner.stage(item.x_next[0].cpu().numpy(), item.x_transition[0].cpu().numpy(), item.native[0].cpu().numpy(),
                 item.reward.item(), item.terminated.item(), item.done.item())


def test_captured_graph_agrees_with_eager_in_fp64_on_all_state_and_ring_rows():
    results, logits, rings = [], [], []
    for mode in ("eager", "captured"):
        agent, args = built()
        learner = trial.StreamLearner(agent, args)
        runner = trial.StepRunner(learner, mode, 64)
        assert (runner._graph is not None) == (mode == "captured")
        transitions = fixed_transitions(30)
        torch.manual_seed(77)
        runner.begin(observations(1).cpu().numpy())
        seen = []
        for item in transitions:
            staged(runner, item)
            seen.append(runner.step().copy())
        results.append([t.clone() for t in learner.state_tensors()])
        logits.append(np.concatenate(seen))
        rings.append(runner.ring.clone())
        assert runner.ring_index.item() == 30
        assert learner.heads["actor"].t_step.item() == learner.heads["actor"].norm_t.item() == 30
        assert learner.heads["critic"].norm_t.item() == 0
    for left, right in zip(*results):
        if left.is_floating_point():
            assert_close(left, right, 1e-9)
        else:
            assert torch.equal(left, right)
    assert np.abs(logits[0] - logits[1]).max() < 1e-9
    assert_close(rings[0], rings[1], 1e-9)


def test_ring_columns_equal_the_plans_they_name():
    agent, args = built()
    learner = trial.StreamLearner(agent, args)
    torch.manual_seed(77)
    learner.begin(observations(1))
    for item in fixed_transitions(5):
        seen = {}
        value = learner.tapes["critic"]["y"].sum().clone()
        _, row = step_with(learner, item, observer=lambda delta, plans: seen.update(delta=delta, plans=plans))
        column = dict(zip(trial.RING_COLUMNS, row))
        assert_close(column["delta"], seen["delta"], 0.0)
        assert_close(column["reward"], item.reward, 0.0)
        assert_close(column["value"], value, 0.0)
        assert_close(column["delta_abs_ema"], seen["plans"]["actor"]["delta_abs_hat"], 0.0)
        for label in trial.LABELS:
            for name in trial.PER_HEAD:
                assert_close(column[f"{name}_{label}"], seen["plans"][label][name], 0.0)
    assert len(row) == len(trial.RING_COLUMNS) + 2 * A


def test_capture_leaves_no_trace_in_learner_state():
    agent, args = built(dtype=torch.float32)
    learner = trial.StreamLearner(agent, args)
    before = [t.clone() for t in learner.state_tensors()]
    runner = trial.StepRunner(learner, "captured", 8)
    for tensor, old in zip(learner.state_tensors(), before):
        assert torch.equal(tensor, old)
    assert runner.ring_index.item() == 0 and torch.count_nonzero(runner.ring).item() == 0
    head = learner.heads["actor"]
    assert head.t_step.item() == head.clip_t.item() == head.norm_t.item() == 0 and head.sigma.item() == 0.0


def test_diagnostics_leave_the_captured_path_bitwise_identical():
    states = []
    for diagnosing in (False, True):
        agent, args = built(dtype=torch.float32)
        learner = trial.StreamLearner(agent, args)
        runner = trial.StepRunner(learner, "captured", 64)
        torch.manual_seed(77)
        runner.begin(observations(1, torch.float32).cpu().numpy())
        diagnostics = trial.BoundDiagnostics(learner)
        for item in fixed_transitions(30, torch.float32):
            staged(runner, item)
            if diagnosing:
                diagnostics.measure(item.x_transition, item.native, item.reward, item.terminated, bool(item.done.item()))
            runner.step()
        states.append([t.clone() for t in learner.state_tensors()])
    for left, right in zip(*states):
        assert torch.equal(left, right)


# --- Per-step cost structure. -------------------------------------------------------------------------------------------
class OpCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(func.name())
        return func(*args, **(kwargs or {}))


def count_forwards(module, net_class, learner, item, monkeypatch):
    calls = []
    original = net_class.tape

    def counted(self, *a, **k):
        calls.append(self.head[0].out_features)
        return original(self, *a, **k)

    monkeypatch.setattr(net_class, "tape", counted)
    learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done)
    monkeypatch.undo()
    return calls


def test_no_extra_forward_per_step_against_s0(monkeypatch):
    agent, learner, (item, *_) = advanced_learner(dtype=torch.float32)
    mine = count_forwards(trial, trial.ResidualMLP, learner, item, monkeypatch)
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    _, other = s0_learner()
    other.begin(observations(1, torch.float32))
    theirs = count_forwards(s0, s0.ResidualMLP, other, item, monkeypatch)
    assert sorted(mine) == sorted(theirs) == sorted([1, 1, 2 * A]), (mine, theirs)


def test_optimizer_path_has_four_reductions_per_head_and_no_host_reads():
    agent, learner, (item, *_) = advanced_learner(dtype=torch.float32)
    delta = torch.tensor(0.1, device=DEVICE, dtype=torch.float32)
    gradient = learner.heads["critic"].flatten(learner.gradients(delta, item.native)["critic"])
    with OpCounter() as counter:
        learner.heads["critic"].plan(gradient, delta)
    reductions = [name for name in counter.names if name.split("::")[-1].startswith("sum")]
    assert len(reductions) == 4, reductions
    with OpCounter() as whole:
        step_with(learner, item)
    assert not [name for name in whole.names if "_local_scalar_dense" in name or "item" in name]


# --- Configuration. -----------------------------------------------------------------------------------------------------
def test_defaults_pin_the_sources_constants_and_there_are_no_other_rule_flags():
    args = trial.Args()
    assert (args.eta_actor, args.eta_value) == (0.05, 0.5)
    assert (trial.GAMMA, trial.TRACE_LAMBDA, trial.ENTROPY_TAU) == (0.99, 0.8, 0.01)
    assert (trial.RMS_BETA, trial.RMS_EPS, trial.STEP_FLOOR) == (0.999, 1e-8, 1e-8)
    assert (trial.CLIP_MULT, trial.CLIP_BETA, trial.NORM_BETA, trial.NORM_FLOOR) == (20.0, 0.9998, 0.9998, 1e-12)
    assert args.num_envs == 1 and args.compile and args.compile_mode == "reduce-overhead" and args.env_threads == 2
    assert args.env_id == "HalfCheetah-v4" and args.seed == 1 and args.diag_interval_steps == 131072
    for gone in ("gamma", "trace_lambda", "entropy_tau", "alpha", "kappa_value", "kappa_policy", "history"):
        assert not hasattr(args, gone), gone


@pytest.mark.parametrize("change", (dict(num_envs=16), dict(compile_mode="max-autotune"), dict(cuda=False), dict(eta_actor=0.0)))
def test_invalid_configurations_are_rejected(change):
    with pytest.raises(ValueError):
        trial.validate_args(trial.Args(**change))


def test_thread_caps_are_effective(monkeypatch):
    assert os.environ.get("OMP_NUM_THREADS") == "1" and os.environ.get("MKL_NUM_THREADS") == "1"
    assert torch.get_num_threads() == 1
    recorded = {}

    def record(env_id, num_envs, **kwargs):
        recorded.update(kwargs)
        return "env"

    monkeypatch.setattr(trial, "make_mujoco_vector_env", record)
    assert trial.make_training_env(trial.Args(env_threads=2), "name") == "env"
    assert recorded["num_threads"] == 1
    assert "CLEANRL_ENV_SPIN" not in os.environ


def scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    accumulator = EventAccumulator(str(run_dir))
    accumulator.Reload()
    return accumulator.Tags()["scalars"], accumulator


def test_wall_limit_exits_cleanly_with_logs_flushed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trial.main(trial.Args(exp_name="wall", total_timesteps=10 ** 9, wall_limit_s=0.0, log_interval_steps=64,
                          diag_interval_steps=64, diag_window=4))
    run = next((tmp_path / "runs").iterdir())
    tags, _ = scalars(run)
    assert "timing/compile_s" in tags and (run / "final_state.pt").exists()


def test_production_path_logs_every_tag_and_saves_state_on_a_real_truncation(tmp_path, monkeypatch):
    """HalfCheetah, captured FP32: one 1000-step truncation, diagnostics inside two log intervals."""
    monkeypatch.chdir(tmp_path)
    trial.main(trial.Args(exp_name="metrics", total_timesteps=1024, log_interval_steps=512, diag_interval_steps=512, diag_window=8))
    run = next((tmp_path / "runs").iterdir())
    tags, accumulator = scalars(run)
    expected = ["stream/delta_abs_p50", "stream/delta_mean", "stream/value_mean", "stream/reward_std", "stream/reward_norm_std",
                "stream/step_critic_mean", "stream/trace_l1_actor", "bound/xi_first_order_p50", "bound/xi_measured_p99",
                "bound/delta_sign_flip_frac", "bound/e_value_max", "bound/e_policy_p50", "bound/policy_dlogpi_abs_p50",
                "bound/policy_kl_p99", "bound/policy_dlogpi_along_delta_mean", "budget/critic_head_share",
                "budget/actor_radial_share", "scale/critic_gain_mean", "policy/alpha_p50", "losses/entropy", "charts/SPS",
                "timing/compile_s", "timing/env_s", "timing/update_s", "timing/rollout_s",
                "intentional/delta_abs_ema"]
    for label in trial.LABELS:
        expected += [f"stream/update_l1_{label}_mean", f"stream/update_l1_{label}_p50", f"stream/update_l1_{label}_max",
                     f"intentional/{label}_step_algorithm_mean", f"intentional/{label}_step_literal_eq11_unapplied_mean",
                     f"intentional/{label}_sigma_hat", f"intentional/{label}_grad_energy", f"intentional/{label}_trace_energy",
                     f"intentional/{label}_delta_rms", f"intentional/{label}_delta_clipped_frac",
                     f"intentional/{label}_processed_delta_abs", f"intentional/{label}_rms_p50",
                     f"functional/{label}_change_p50", f"functional/{label}_over_intended_p50",
                     f"functional/{label}_preretraction_over_intended_p50", f"functional/{label}_projected_over_intended_p99",
                     f"functional/{label}_aggregate_over_intended_max", f"functional/{label}_projected_actual_cos_p50",
                     f"functional/{label}_update_l1_raw_p50", f"functional/{label}_update_l1_actual_p50"]
    for name in expected:
        assert name in tags, name
    assert [event.step for event in accumulator.Scalars("charts/episodic_length")] == [1000]
    saved = torch.load(run / "final_state.pt", weights_only=False)
    assert saved["optimizer"]["actor"]["t_step"].item() == 1024 and saved["optimizer"]["actor"]["sigma"].dtype == torch.float64
    for head in saved["optimizer"].values():
        assert torch.isfinite(head["rms_ema"]).all() and torch.isfinite(head["sigma"])


def test_report_synthetic_cost_and_first_step_fidelity(capsys):
    """No assertion on values: prints replay time on synthetic data and fidelity at init, labelled as such, to the job log."""
    results = {}
    transitions = fixed_transitions(32, torch.float32)
    for name, make in (("s0", lambda: s0_learner()[1]),
                       ("intentional", lambda: trial.StreamLearner(built(dtype=torch.float32)[0], trial.Args(compile=False)))):
        learner = make()
        runner = (s0 if name == "s0" else trial).StepRunner(learner, "captured", 64)
        runner.begin(observations(1, torch.float32).cpu().numpy())
        for t in range(600):
            staged(runner, transitions[t % 32])
            if t == 100:
                start = time.perf_counter()
            runner.step()
        results[name] = (time.perf_counter() - start) / 499 * 1e6
    agent, learner, (item, *_) = advanced_learner(dtype=torch.float64)
    row = trial.BoundDiagnostics(learner).evaluate(item.x_transition, item.native, item.reward, item.terminated)
    keys = [f"functional/{label}_{suffix}" for label in trial.LABELS for suffix in
            ("over_intended", "preretraction_over_intended", "projected_over_intended", "projected_actual_cos",
             "update_l1_raw", "update_l1_actual")] + ["bound/xi_measured", "bound/policy_kl"]
    with capsys.disabled():
        print(f"\n[synthetic, untrained, load-dependent] replay us per step: {results}")
        print("[synthetic, 7th update at init] " + ", ".join(f"{key}={row[key].item():.4g}" for key in keys))
    assert all(value > 0.0 for value in results.values())
